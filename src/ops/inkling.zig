//! The pure math of the Inkling-2 family: the depth mix, the loop control, the short convolution,
//! the norm clip, the log scale, the bias table, the attention with a relative bias and a sink,
//! and the softcap. The functions keep no state and allocate nothing. The runner owns the
//! weights, the KV rows, the conv state, and the scratch, and it calls the linears.
//!
//! Notation. `rms(x) = x * r` with `r = 1 / sqrt(mean(x^2) + eps)`, the formula of the naive
//! `rmsnorm`. So a weightless norm here gives the bits of `rmsnorm` with a weight of ones.
//!
//! Depth mix. `depthMix` is attention over depth. Each state `S_i` is `rms(state_i)` with the
//! literal eps `1e-6`. Query `m` scores `S_i . q_m / sqrt(dim)`, a softmax over `i` gives `a_i`,
//! and output `m` is `sum_i a_i * S_i`. The output mixes the normalized states, not the raw ones.
//!
//! Loop control. `loopGate` writes `concat(rms(cur), rms(msg))`. The runner projects it to the
//! gain and forget logits. `loopControl` then writes `cur - tanh(f) * cur + tanh(g) * msg`.
//!
//! Short convolution. The op takes 4 taps, and the card check refuses a file with another
//! count. A stream of width C keeps the 3 inputs before the current token, lag-major
//! and oldest first: `state[j * C + c]` holds `x[t - 3 + j][c]`. The weight `w[c * 4 + k]` holds
//! tap k of channel c, and tap 3 multiplies the current input. Output channel c of token t is
//!
//!   ( x[t][c] + sum_k w[k] * x[t-3+k][c] + sum_lag dyn[lag] * x[t-lag][c] ) / sqrt(n)
//!
//! The dynamic sum exists only with dynamic taps. Then `dyn[lag]` is
//! `taps[t * heads * 4 + (c / head_dim) * 4 + lag]` and n = 9, else n = 5. The terms add in the
//! order of the formula. A sequence reads `[state | xs]` as one history, so each token reads the
//! same values as in a call of one token, and the outputs match bit for bit.
//!
//! Norm clip. `normClip` writes `y * t / max(|y|, t)` with `y = x * s`. A vector whose f32 norm
//! is at most t keeps its bits, because the factor is `t / t = 1` exactly.
//!
//! Bias table. Head h holds `extent + 1` entries at `table[h * (extent + 1) + d]`:
//! `sum_r rel_bias[d * rank + r] * r_h[r] - t_h` for `d < extent`, and the pad entry `-t_h`.
//! The relative bias tensor has the rank as its inner dimension, as the file stores it.
//!
//! Attention. For query head h, KV head `g = h / (n_heads / n_kv_heads)`, and positions `j` in
//! `[first, pos]`, the score is `q_h . k_g,j / sqrt(head_dim) + table[h][idx]` with
//! `idx = min(pos - j, extent)`. The sink logit `t_h` joins the softmax and carries no value:
//! `o_h = sum_j exp(s_j) v_g,j / (exp(t_h) + sum_j exp(s_j))`. A table with `-t_h` folded in and
//! a zero sink gives the same result in exact arithmetic. The KV row of position j is row
//! `j mod ring_rows`, so a global visit and a window ring share the kernel. The kernel takes the
//! maximum first, then the exponentials, positions ascending. So the ring length moves no bit.

const std = @import("std");
const limits = @import("../core/limits.zig");

const assert = std.debug.assert;

// -- constants --------------------------------------------------------------

/// The eps of the weightless norms of the depth mix and the loop gate. The model fixes this
/// value in its graph. No card key holds it.
pub const depth_eps: f32 = 1e-6;

/// The most states of one depth mix. The block rule adds at most one state per layer, and the
/// mix adds the current state.
const depth_states_max: usize = limits.max_layers + 1;

/// The taps of the short convolution. The card check refuses a file with another count.
pub const conv_taps: usize = 4;

/// The inputs before the current token that the state of a stream keeps.
const conv_lags: usize = conv_taps - 1;

// -- types ------------------------------------------------------------------

/// The per-token dynamic taps of a global K or V stream: 4 lags per head of `head_dim` channels.
pub const ConvTaps = struct {
    taps: []const f32,
    head_dim: u32,
};

/// The head geometry of one attention row and the extent of its bias table.
pub const RelBiasShape = struct {
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    extent: u32,

    pub fn tableLen(self: RelBiasShape) usize {
        return @as(usize, self.n_heads) * (self.extent + 1);
    }
};

/// The history `[state | xs]` of a short convolution, one entry per token.
const History = struct {
    state: []const f32,
    xs: []const f32,
    width: usize,

    fn at(self: History, entry: usize, channel: usize) f32 {
        if (entry < conv_lags) return self.state[entry * self.width + channel];
        return self.xs[(entry - conv_lags) * self.width + channel];
    }
};

// -- api --------------------------------------------------------------------

/// Mix the weightless norms of `states` with each query of `queries` (query m at `m * dim`).
/// Output m goes to `out[m * dim ..]`. The states keep the order of the plan.
pub fn depthMix(states: []const []const f32, queries: []const f32, out: []f32) void {
    assert(states.len >= 1);
    assert(states.len <= depth_states_max);
    const dim = states[0].len;
    assert(dim >= 1);
    assert(queries.len % dim == 0);
    assert(queries.len >= dim);
    assert(out.len == queries.len);
    assert(disjoint(queries, out));
    for (states) |s| {
        assert(disjoint(s, out));
    }

    var inv_rms: [depth_states_max]f32 = undefined;
    for (states, inv_rms[0..states.len]) |s, *r| {
        assert(s.len == dim);
        r.* = invRms(s, depth_eps);
    }

    const score_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(dim)));
    var weights: [depth_states_max]f32 = undefined;
    const n_queries = queries.len / dim;
    for (0..n_queries) |m| {
        const query = queries[m * dim ..][0..dim];
        var max_score = -std.math.inf(f32);
        for (states, inv_rms[0..states.len], weights[0..states.len]) |s, r, *w| {
            var dot: f32 = 0;
            for (s, query) |v, qv| {
                dot += (v * r) * qv;
            }

            w.* = dot * score_scale;
            max_score = @max(max_score, w.*);
        }

        var sum: f32 = 0;
        for (weights[0..states.len]) |*w| {
            w.* = @exp(w.* - max_score);
            sum += w.*;
        }

        assert(sum >= 1);
        const inv_sum = 1.0 / sum;
        const dst = out[m * dim ..][0..dim];
        for (dst, 0..) |*d, j| {
            var acc: f32 = 0;
            for (states, inv_rms[0..states.len], weights[0..states.len]) |s, r, w| {
                acc += w * (s[j] * r);
            }

            d.* = acc * inv_sum;
        }
    }

    assertFinite(out);
}

/// Write `concat(rms(cur), rms(msg))` into `gate`, the input of the controller down projection.
pub fn loopGate(cur: []const f32, msg: []const f32, gate: []f32) void {
    assert(cur.len >= 1);
    assert(msg.len == cur.len);
    assert(gate.len == 2 * cur.len);
    assert(disjoint(cur, gate));
    assert(disjoint(msg, gate));

    const r_cur = invRms(cur, depth_eps);
    const r_msg = invRms(msg, depth_eps);
    for (cur, gate[0..cur.len]) |v, *g| {
        g.* = v * r_cur;
    }

    for (msg, gate[cur.len..]) |v, *g| {
        g.* = v * r_msg;
    }

    assertFinite(gate);
}

/// Replace `cur` with `cur - tanh(forget) * cur + tanh(gain) * msg`. The message enters raw.
pub fn loopControl(cur: []f32, msg: []const f32, gain: []const f32, forget: []const f32) void {
    assert(cur.len >= 1);
    assert(msg.len == cur.len);
    assert(gain.len == cur.len);
    assert(forget.len == cur.len);

    for (cur, msg, gain, forget) |*c, m, g, f| {
        c.* = (c.* - std.math.tanh(f) * c.*) + std.math.tanh(g) * m;
    }

    assertFinite(cur);
}

/// Convolve the tokens of `xs` (token t at `t * C`) with the 4 taps per channel of `weight` and
/// the history in `state`, write `out`, and keep the last 3 inputs in `state`.
pub fn shortConv(
    xs: []const f32,
    state: []f32,
    weight: []const f32,
    dynamic: ?ConvTaps,
    out: []f32,
) void {
    // The weight carries the tap count. A count other than 4 stops at the card check.
    comptime assert(conv_taps == 4);
    assert(weight.len % conv_taps == 0);
    const width = weight.len / conv_taps;
    assert(width >= 1);
    assert(xs.len % width == 0);
    assert(xs.len >= width);
    assert(state.len == conv_lags * width);
    assert(out.len == xs.len);
    assert(disjoint(xs, out));
    assert(disjoint(state, out));
    const tokens = xs.len / width;
    if (dynamic) |d| {
        assert(d.head_dim >= 1);
        assert(width % d.head_dim == 0);
        assert(d.taps.len == tokens * (width / d.head_dim) * conv_taps);
    }

    const terms: f32 = if (dynamic == null) 5 else 9;
    const scale: f32 = 1.0 / @sqrt(terms);
    const history: History = .{ .state = state, .xs = xs, .width = width };
    for (0..tokens) |t| {
        const dst = out[t * width ..][0..width];
        for (dst, 0..) |*o, c| {
            // Entry t + 3 of the history is the current input of token t.
            var acc: f32 = history.at(t + conv_lags, c);
            for (0..conv_taps) |k| {
                acc += weight[c * conv_taps + k] * history.at(t + k, c);
            }

            if (dynamic) |d| {
                const heads = width / d.head_dim;
                const lags = d.taps[(t * heads + c / d.head_dim) * conv_taps ..][0..conv_taps];
                for (lags, 0..) |lag_tap, lag| {
                    acc += lag_tap * history.at(t + conv_lags - lag, c);
                }
            }

            o.* = acc * scale;
        }
    }

    // The new state is history entries `tokens .. tokens + 3`. A short sequence moves the old
    // state down first. The copy reads ahead of its writes, so it runs forward in place.
    if (tokens < conv_lags) {
        const keep = (conv_lags - tokens) * width;
        std.mem.copyForwards(f32, state[0..keep], state[tokens * width ..]);
        @memcpy(state[keep..], xs);
    } else {
        @memcpy(state, xs[(tokens - conv_lags) * width ..]);
    }

    assertFinite(out);
}

/// Scale one head `x` by `scale` (the slice of that head) when given, then clip its L2 norm to
/// `threshold`, in place. A head holds `head_dim` values for Q and K, and `rank` for R.
pub fn normClip(x: []f32, scale: ?[]const f32, threshold: f32) void {
    assert(x.len >= 1);
    assert(threshold > 0);
    assert(std.math.isFinite(threshold));
    if (scale) |s| {
        assert(s.len == x.len);
        for (x, s) |*v, sv| {
            v.* *= sv;
        }
    }

    var sum_sq: f32 = 0;
    for (x) |v| {
        sum_sq += v * v;
    }

    const factor = threshold / @max(@sqrt(sum_sq), threshold);
    assert(factor <= 1);
    for (x) |*v| {
        v.* *= factor;
    }

    assertFinite(x);
}

/// The query factor of a global visit at position `pos`: `1 + alpha * ln(max(1, (pos + 1) /
/// floor))`. It equals 1 below position `floor - 1`.
pub fn logScale(pos: u32, floor: f32, alpha: f32) f32 {
    assert(pos < limits.max_model_ctx);
    assert(floor >= 1);
    assert(std.math.isFinite(alpha));

    const ratio = @as(f32, @floatFromInt(pos + 1)) / floor;
    const tau = 1 + alpha * @log(@max(1, ratio));
    assert(std.math.isFinite(tau));
    if (ratio <= 1) assert(tau == 1);
    return tau;
}

/// Write the bias table of every head: the relative bias against `r_proj` (head h at
/// `h * rank`) minus the sink logit of the head, and the pad entry `-sink[h]` last.
pub fn biasTable(
    rel_bias: []const f32,
    r_proj: []const f32,
    sink: []const f32,
    rank: u32,
    table: []f32,
) void {
    assert(rank >= 1);
    assert(rel_bias.len % rank == 0);
    const extent = rel_bias.len / rank;
    assert(extent >= 1);
    const n_heads = sink.len;
    assert(n_heads >= 1);
    assert(r_proj.len == n_heads * rank);
    assert(table.len == n_heads * (extent + 1));

    for (0..n_heads) |h| {
        const r_h = r_proj[h * rank ..][0..rank];
        const dst = table[h * (extent + 1) ..][0 .. extent + 1];
        for (dst[0..extent], 0..) |*e, d| {
            var acc: f32 = 0;
            for (rel_bias[d * rank ..][0..rank], r_h) |b, rv| {
                acc += b * rv;
            }

            e.* = acc - sink[h];
        }

        dst[extent] = -sink[h];
    }

    assertFinite(table);
}

/// One attention row at `pos` over the positions `[first, pos]`. The KV rows hold
/// `n_kv_heads * head_dim` elements, and position j sits at row `j mod ring_rows`. `scores`
/// holds `pos - first + 1` entries of scratch.
pub fn relBiasAttention(
    comptime E: type,
    q: []const f32,
    k_rows: []const E,
    v_rows: []const E,
    ring_rows: u32,
    first: u32,
    pos: u32,
    table: []const f32,
    sink: []const f32,
    shape: RelBiasShape,
    scores: []f32,
    out: []f32,
) void {
    comptime assert(E == f32 or E == f16);
    assert(shape.n_kv_heads >= 1);
    assert(shape.n_heads % shape.n_kv_heads == 0);
    assert(shape.head_dim >= 1);
    assert(shape.extent >= 1);
    assert(first <= pos);
    // Distinct positions of one row need distinct KV rows.
    assert(pos - first < ring_rows);
    const kv_stride = @as(usize, shape.n_kv_heads) * shape.head_dim;
    assert(k_rows.len >= @as(usize, ring_rows) * kv_stride);
    assert(v_rows.len >= @as(usize, ring_rows) * kv_stride);
    assert(q.len == @as(usize, shape.n_heads) * shape.head_dim);
    assert(out.len == q.len);
    assert(table.len == shape.tableLen());
    assert(sink.len == shape.n_heads);
    const n_pos: usize = pos - first + 1;
    assert(scores.len >= n_pos);

    const head_dim: usize = shape.head_dim;
    const group = shape.n_heads / shape.n_kv_heads;
    const score_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));
    for (0..shape.n_heads) |h| {
        const q_h = q[h * head_dim ..][0..head_dim];
        const kv_off = (h / group) * head_dim;
        const bias = table[h * (shape.extent + 1) ..][0 .. shape.extent + 1];
        var max_score = sink[h];
        for (scores[0..n_pos], 0..) |*s, i| {
            const j: u32 = first + @as(u32, @intCast(i));
            const k_j = k_rows[(j % ring_rows) * kv_stride + kv_off ..][0..head_dim];
            var dot: f32 = 0;
            for (q_h, k_j) |qv, kv| {
                dot += qv * widen(E, kv);
            }

            s.* = dot * score_scale + bias[@min(pos - j, shape.extent)];
            max_score = @max(max_score, s.*);
        }

        // The sink adds its weight to the sum and nothing to the values.
        var sum: f32 = @exp(sink[h] - max_score);
        for (scores[0..n_pos]) |*s| {
            s.* = @exp(s.* - max_score);
            sum += s.*;
        }

        assert(sum >= 1);
        const inv_sum = 1.0 / sum;
        const dst = out[h * head_dim ..][0..head_dim];
        @memset(dst, 0);
        for (scores[0..n_pos], 0..) |e, i| {
            const j: u32 = first + @as(u32, @intCast(i));
            const v_j = v_rows[(j % ring_rows) * kv_stride + kv_off ..][0..head_dim];
            for (dst, v_j) |*d, vv| {
                d.* += e * widen(E, vv);
            }
        }

        for (dst) |*d| {
            d.* *= inv_sum;
        }
    }

    assertFinite(out);
}

/// Replace each logit with `cap * tanh(logit / cap)`.
pub fn softcap(x: []f32, cap: f32) void {
    assert(cap > 0);
    assert(std.math.isFinite(cap));

    for (x) |*v| {
        v.* = cap * std.math.tanh(v.* / cap);
    }

    if (std.debug.runtime_safety) {
        for (x) |v| {
            assert(@abs(v) <= cap);
        }
    }
}

// -- helpers ----------------------------------------------------------------

/// `1 / sqrt(mean(x^2) + eps)`, summed in ascending order as the naive `rmsnorm` sums it.
fn invRms(x: []const f32, eps: f32) f32 {
    var sum_sq: f32 = 0;
    for (x) |v| {
        sum_sq += v * v;
    }

    const r = 1.0 / @sqrt(sum_sq / @as(f32, @floatFromInt(x.len)) + eps);
    assert(r > 0);
    return r;
}

fn widen(comptime E: type, v: E) f32 {
    return if (E == f32) v else @floatCast(v);
}

fn disjoint(a: []const f32, b: []const f32) bool {
    const a_lo = @intFromPtr(a.ptr);
    const b_lo = @intFromPtr(b.ptr);
    return a_lo + a.len * @sizeOf(f32) <= b_lo or b_lo + b.len * @sizeOf(f32) <= a_lo;
}

fn assertFinite(x: []const f32) void {
    if (!std.debug.runtime_safety) return;
    for (x) |v| {
        assert(std.math.isFinite(v));
    }
}

// -- tests ------------------------------------------------------------------

const testing = std.testing;
const prop = @import("../core/utils/prop.zig");

/// The unit roundoff of f32.
const unit_roundoff: f64 = std.math.pow(f64, 2, -24);

/// The model width, the widest mix of a case.
const test_dim_max = 2304;

/// The sizes of the random cases. A case stays small, so a Debug run takes milliseconds.
const test_small_dim_max = 96;
const test_states_max = 6;
const test_queries_max = 4;
const test_heads_max = 6;
const test_head_dim_max = 32;
const test_positions_max = 48;
const test_extent_max = 16;
const test_rank_max = 8;
const test_tokens_max = 7;

fn fillUniform(r: std.Random, x: []f32, amp: f32) void {
    for (x) |*v| {
        v.* = (r.float(f32) * 2 - 1) * amp;
    }
}

fn expectBits(want: []const f32, got: []const f32) !void {
    try testing.expectEqual(want.len, got.len);
    for (want, got) |a, b| {
        try testing.expectEqual(@as(u32, @bitCast(a)), @as(u32, @bitCast(b)));
    }
}

/// The f64 weightless norm of `x` with the f32 eps.
fn refRms(x: []const f32, out: []f64) void {
    var sum_sq: f64 = 0;
    for (x) |v| {
        sum_sq += @as(f64, v) * v;
    }

    const r = 1.0 / @sqrt(sum_sq / @as(f64, @floatFromInt(x.len)) + depth_eps);
    for (x, out) |v, *o| {
        o.* = v * r;
    }
}

/// The largest normwise error `max|got - want| / max|want|` that the mix test saw in a run.
var depth_mix_worst: f64 = 0;

/// `depthMix` against the f64 math, with the bound `(2 delta + (dim + n + 12) u) max|S|`.
/// delta is `(1.5 dim + 8) u A` with A the largest `sum_j |S_ij q_mj| / sqrt(dim)`: the norm,
/// the dot, and the scale errors of a score. The softmax doubles it.
fn expectDepthMix(r: std.Random, dim: usize, n_states: usize, n_queries: usize) !void {
    var state_buf: [test_states_max][test_dim_max]f32 = undefined;
    var states: [test_states_max][]const f32 = undefined;
    for (0..n_states) |i| {
        // A spread of scales shows that the mix reads the normalized states.
        const amp = std.math.ldexp(@as(f32, 1), r.intRangeAtMost(i32, -4, 4));
        fillUniform(r, state_buf[i][0..dim], amp);
        states[i] = state_buf[i][0..dim];
    }

    var query_buf: [test_queries_max * test_dim_max]f32 = undefined;
    var out_buf: [test_queries_max * test_dim_max]f32 = undefined;
    const queries = query_buf[0 .. n_queries * dim];
    const out = out_buf[0 .. n_queries * dim];
    fillUniform(r, queries, 2);
    depthMix(states[0..n_states], queries, out);

    var norm_buf: [test_states_max][test_dim_max]f64 = undefined;
    var max_norm: f64 = 0;
    for (0..n_states) |i| {
        refRms(states[i], norm_buf[i][0..dim]);
        for (norm_buf[i][0..dim]) |v| {
            max_norm = @max(max_norm, @abs(v));
        }
    }

    const inv_sqrt_dim = 1.0 / @sqrt(@as(f64, @floatFromInt(dim)));
    const n_f: f64 = @floatFromInt(n_states);
    const dim_f: f64 = @floatFromInt(dim);
    for (0..n_queries) |m| {
        const query = queries[m * dim ..][0..dim];
        var scores: [test_states_max]f64 = undefined;
        var abs_score: f64 = 0;
        var max_score = -std.math.inf(f64);
        for (0..n_states) |i| {
            var dot: f64 = 0;
            var abs_dot: f64 = 0;
            for (norm_buf[i][0..dim], query) |v, qv| {
                dot += v * qv;
                abs_dot += @abs(v * qv);
            }

            scores[i] = dot * inv_sqrt_dim;
            abs_score = @max(abs_score, abs_dot * inv_sqrt_dim);
            max_score = @max(max_score, scores[i]);
        }

        var sum: f64 = 0;
        for (scores[0..n_states]) |*s| {
            s.* = @exp(s.* - max_score);
            sum += s.*;
        }

        const delta = (1.5 * dim_f + 8) * unit_roundoff * abs_score;
        const bound = (2 * delta + (dim_f + n_f + 12) * unit_roundoff) * max_norm;
        var err: f64 = 0;
        var ref_max: f64 = 0;
        for (0..dim) |j| {
            var want: f64 = 0;
            for (0..n_states) |i| {
                want += scores[i] / sum * norm_buf[i][j];
            }

            const got: f64 = out[m * dim + j];
            err = @max(err, @abs(got - want));
            ref_max = @max(ref_max, @abs(want));
        }

        try testing.expect(err <= bound);
        if (ref_max > 0) {
            depth_mix_worst = @max(depth_mix_worst, err / ref_max);
        }
    }
}

fn checkDepthMix(_: void, seed: u64) anyerror!void {
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    const dim = r.intRangeAtMost(usize, 1, test_small_dim_max);
    const n_states = r.intRangeAtMost(usize, 1, test_states_max);
    const n_queries = r.intRangeAtMost(usize, 1, test_queries_max);
    try expectDepthMix(r, dim, n_states, n_queries);
}

test "property: depthMix equals the f64 softmax mix of the normalized states" {
    depth_mix_worst = 0;
    try prop.forAll(
        .{ .site = 0x1A7C_0001, .cases = 128 },
        {},
        u64,
        prop.genSeed(void),
        checkDepthMix,
    );
    // The measured normwise error stays far under the bound that the doc of the check derives.
    try testing.expect(depth_mix_worst <= 64 * unit_roundoff);
}

test "depthMix: the f64 mix at the model width, 5 states and 4 queries" {
    depth_mix_worst = 0;
    var prng = std.Random.DefaultPrng.init(0x1A7C_0009);
    for (0..4) |_| {
        try expectDepthMix(prng.random(), test_dim_max, 5, 4);
    }

    try testing.expect(depth_mix_worst <= 64 * unit_roundoff);
}

/// The loop gate and the loop control against the f64 math. Each gate entry has a relative
/// error of at most `(dim / 2 + 5) u`. Each control term has a relative error of at most `6 u`.
fn checkLoopControl(_: void, seed: u64) anyerror!void {
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    const dim = r.intRangeAtMost(usize, 1, test_dim_max);

    var cur_buf: [test_dim_max]f32 = undefined;
    var msg_buf: [test_dim_max]f32 = undefined;
    var gain_buf: [test_dim_max]f32 = undefined;
    var forget_buf: [test_dim_max]f32 = undefined;
    var gate_buf: [2 * test_dim_max]f32 = undefined;
    const cur = cur_buf[0..dim];
    const msg = msg_buf[0..dim];
    const gain = gain_buf[0..dim];
    const forget = forget_buf[0..dim];
    const gate = gate_buf[0 .. 2 * dim];
    fillUniform(r, cur, 8);
    fillUniform(r, msg, 0.5);
    fillUniform(r, gain, 4);
    fillUniform(r, forget, 4);

    loopGate(cur, msg, gate);
    var norm: [2 * test_dim_max]f64 = undefined;
    refRms(cur, norm[0..dim]);
    refRms(msg, norm[dim .. 2 * dim]);
    const gate_tol = (@as(f64, @floatFromInt(dim)) / 2 + 5) * unit_roundoff;
    for (gate, norm[0 .. 2 * dim]) |got, want| {
        try testing.expect(@abs(got - want) <= gate_tol * @abs(want));
    }

    var want: [test_dim_max]f64 = undefined;
    var scale: [test_dim_max]f64 = undefined;
    for (cur, msg, gain, forget, want[0..dim], scale[0..dim]) |c, m, g, f, *w, *s| {
        const tf = std.math.tanh(@as(f64, f));
        const tg = std.math.tanh(@as(f64, g));
        w.* = c - tf * c + tg * m;
        s.* = @abs(@as(f64, c)) + @abs(tf * c) + @abs(tg * m);
    }

    loopControl(cur, msg, gain, forget);
    for (cur, want[0..dim], scale[0..dim]) |got, w, s| {
        try testing.expect(@abs(got - w) <= 6 * unit_roundoff * s);
    }
}

test "property: loopGate and loopControl equal the f64 controller math" {
    try prop.forAll(
        .{ .site = 0x1A7C_0002, .cases = 128 },
        {},
        u64,
        prop.genSeed(void),
        checkLoopControl,
    );
}

const ConvCase = struct {
    width: usize,
    tokens: usize,
    head_dim: u32,
    dynamic: bool,
};

fn randomConvCase(r: std.Random) ConvCase {
    const head_dim: u32 = r.intRangeAtMost(u32, 1, 8);
    const heads = r.intRangeAtMost(usize, 1, 4);
    return .{
        .width = heads * head_dim,
        .tokens = r.intRangeAtMost(usize, 1, test_tokens_max),
        .head_dim = head_dim,
        .dynamic = r.boolean(),
    };
}

/// `shortConv` over a sequence equals one call per token bit for bit, in the outputs and the
/// state. Each output equals the f64 formula within `11 u` times the sum of its absolute terms.
fn checkShortConv(_: void, seed: u64) anyerror!void {
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    const case = randomConvCase(r);
    const width = case.width;
    const max_width = 4 * 8;
    const heads = width / case.head_dim;

    var xs_buf: [test_tokens_max * max_width]f32 = undefined;
    var weight_buf: [conv_taps * max_width]f32 = undefined;
    var taps_buf: [test_tokens_max * 4 * conv_taps]f32 = undefined;
    var state_seq_buf: [conv_lags * max_width]f32 = undefined;
    var state_tok_buf: [conv_lags * max_width]f32 = undefined;
    var out_seq_buf: [test_tokens_max * max_width]f32 = undefined;
    var out_tok_buf: [test_tokens_max * max_width]f32 = undefined;
    const xs = xs_buf[0 .. case.tokens * width];
    const weight = weight_buf[0 .. conv_taps * width];
    const taps = taps_buf[0 .. case.tokens * heads * conv_taps];
    const state_seq = state_seq_buf[0 .. conv_lags * width];
    const state_tok = state_tok_buf[0 .. conv_lags * width];
    const out_seq = out_seq_buf[0 .. case.tokens * width];
    const out_tok = out_tok_buf[0 .. case.tokens * width];
    fillUniform(r, xs, 2);
    fillUniform(r, weight, 1);
    fillUniform(r, taps, 1);
    fillUniform(r, state_seq, 2);
    @memcpy(state_tok, state_seq);

    var history: [(conv_lags + test_tokens_max) * max_width]f32 = undefined;
    @memcpy(history[0..state_seq.len], state_seq);
    @memcpy(history[state_seq.len..][0..xs.len], xs);

    const dyn_seq: ?ConvTaps = if (case.dynamic)
        .{ .taps = taps, .head_dim = case.head_dim }
    else
        null;
    shortConv(xs, state_seq, weight, dyn_seq, out_seq);
    for (0..case.tokens) |t| {
        const dyn_tok: ?ConvTaps = if (case.dynamic) .{
            .taps = taps[t * heads * conv_taps ..][0 .. heads * conv_taps],
            .head_dim = case.head_dim,
        } else null;
        const x_t = xs[t * width ..][0..width];
        shortConv(x_t, state_tok, weight, dyn_tok, out_tok[t * width ..][0..width]);
    }

    try expectBits(out_seq, out_tok);
    try expectBits(state_seq, state_tok);
    try expectBits(state_seq, history[case.tokens * width ..][0..state_seq.len]);

    const terms: f64 = if (case.dynamic) 9 else 5;
    for (0..case.tokens) |t| {
        for (0..width) |c| {
            var want: f64 = historyEntry(&history, width, t + conv_lags, c);
            var abs_sum: f64 = @abs(want);
            for (0..conv_taps) |k| {
                const term = weight[c * conv_taps + k] * historyEntry(&history, width, t + k, c);
                want += term;
                abs_sum += @abs(term);
            }

            if (case.dynamic) {
                for (0..conv_taps) |lag| {
                    const tap: f64 = taps[(t * heads + c / case.head_dim) * conv_taps + lag];
                    const term = tap * historyEntry(&history, width, t + conv_lags - lag, c);
                    want += term;
                    abs_sum += @abs(term);
                }
            }

            want /= @sqrt(terms);
            const got: f64 = out_seq[t * width + c];
            try testing.expect(@abs(got - want) <= 11 * unit_roundoff * abs_sum / @sqrt(terms));
        }
    }
}

fn historyEntry(history: []const f32, width: usize, entry: usize, channel: usize) f64 {
    return history[entry * width + channel];
}

test "property: shortConv over a sequence equals the per-token form bit for bit" {
    try prop.forAll(
        .{ .site = 0x1A7C_0003, .cases = 160 },
        {},
        u64,
        prop.genSeed(void),
        checkShortConv,
    );
}

/// The clipped norm stays at most `t (1 + (n + 6) u)`. A vector inside the ball keeps its bits,
/// and a clipped one keeps its direction within `(n + 6) u` per entry.
fn checkNormClip(_: void, seed: u64) anyerror!void {
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    const n = r.intRangeAtMost(usize, 1, test_dim_max);
    const threshold = r.float(f32) * 30 + 0.5;
    const with_scale = r.boolean();

    var x_buf: [test_dim_max]f32 = undefined;
    var s_buf: [test_dim_max]f32 = undefined;
    var y_buf: [test_dim_max]f32 = undefined;
    const x = x_buf[0..n];
    const s = s_buf[0..n];
    const y = y_buf[0..n];
    fillUniform(r, x, r.float(f32) * 12);
    fillUniform(r, s, 3);
    for (x, s, y) |xv, sv, *yv| {
        yv.* = if (with_scale) xv * sv else xv;
    }

    var y_norm: f64 = 0;
    for (y) |v| {
        y_norm += @as(f64, v) * v;
    }

    y_norm = @sqrt(y_norm);
    normClip(x, if (with_scale) s else null, threshold);
    var out_norm: f64 = 0;
    for (x) |v| {
        out_norm += @as(f64, v) * v;
    }

    out_norm = @sqrt(out_norm);
    const n_f: f64 = @floatFromInt(n);
    try testing.expect(out_norm <= threshold * (1 + (n_f + 6) * unit_roundoff));
    // A norm this far inside the ball keeps the f32 norm under the threshold as well.
    if (y_norm <= threshold * (1 - (n_f + 6) * unit_roundoff)) {
        try expectBits(y, x);
        return;
    }

    const factor = threshold / @max(y_norm, threshold);
    for (x, y) |got, yv| {
        const want = yv * factor;
        try testing.expect(@abs(got - want) <= (n_f + 6) * unit_roundoff * @abs(want));
    }
}

test "property: normClip keeps the norm at most the threshold" {
    try prop.forAll(
        .{ .site = 0x1A7C_0004, .cases = 192 },
        {},
        u64,
        prop.genSeed(void),
        checkNormClip,
    );
}

test "logScale: 1 below the floor, the f64 formula past it" {
    const floor: f32 = 8192;
    const alpha: f32 = 0.1;
    try testing.expectEqual(@as(f32, 1), logScale(0, floor, alpha));
    try testing.expectEqual(@as(f32, 1), logScale(8190, floor, alpha));
    try testing.expectEqual(@as(f32, 1), logScale(8191, floor, alpha));
    for ([_]u32{ 8190, 8191, 8192, 65535, limits.max_model_ctx - 1 }) |pos| {
        const ratio = (@as(f64, @floatFromInt(pos)) + 1) / floor;
        const want = 1 + @as(f64, alpha) * @log(@max(1, ratio));
        const got: f64 = logScale(pos, floor, alpha);
        try testing.expect(@abs(got - want) <= 4 * unit_roundoff * want);
    }

    try testing.expect(logScale(65535, floor, alpha) > 1.2);
}

const AttnCase = struct {
    shape: RelBiasShape,
    rank: u32,
    pos: u32,
    first: u32,
    ring_rows: u32,
};

fn randomAttnCase(r: std.Random) AttnCase {
    const n_kv_heads = r.intRangeAtMost(u32, 1, 3);
    const group = r.intRangeAtMost(u32, 1, test_heads_max / n_kv_heads);
    const pos = r.intRangeAtMost(u32, 0, 3 * test_positions_max);
    const span = r.intRangeAtMost(u32, 1, @min(pos + 1, test_positions_max));
    return .{
        .shape = .{
            .n_heads = n_kv_heads * group,
            .n_kv_heads = n_kv_heads,
            .head_dim = r.intRangeAtMost(u32, 1, test_head_dim_max),
            .extent = r.intRangeAtMost(u32, 1, test_extent_max),
        },
        .rank = r.intRangeAtMost(u32, 1, test_rank_max),
        .pos = pos,
        .first = pos + 1 - span,
        .ring_rows = span + r.intRangeAtMost(u32, 0, 5),
    };
}

const attn_kv_max = (test_positions_max + 5) * 3 * test_head_dim_max;
const attn_q_max = test_heads_max * test_head_dim_max;

/// The inputs of one attention case, filled at random. Each K and V value is an f16 value,
/// so the f32 and the f16 KV rows of a case hold the same numbers.
const AttnInputs = struct {
    q: [attn_q_max]f32,
    k: [attn_kv_max]f32,
    v: [attn_kv_max]f32,
    rel_bias: [test_extent_max * test_rank_max]f32,
    r_proj: [test_heads_max * test_rank_max]f32,
    sink: [test_heads_max]f32,

    fn fill(self: *AttnInputs, r: std.Random) void {
        fillUniform(r, &self.q, 3);
        for (&self.k, &self.v) |*kv, *vv| {
            kv.* = @as(f16, @floatCast((r.float(f32) * 2 - 1) * 3));
            vv.* = @as(f16, @floatCast((r.float(f32) * 2 - 1) * 2));
        }

        fillUniform(r, &self.rel_bias, 1);
        fillUniform(r, &self.r_proj, 2);
        fillUniform(r, &self.sink, 4);
    }
};

/// The f64 sink form of one head: the softmax over the scores plus the sink logit, which takes
/// no value. The bias comes from the f64 relative bias, without the sink. `bound` gets the
/// error bound of the f32 kernel: `(2.2 delta + (2 n + 12) u) max|v|`, with delta the score bound.
fn refSinkHead(
    in: *const AttnInputs,
    case: AttnCase,
    h: usize,
    want: []f64,
    bound: *f64,
) void {
    const shape = case.shape;
    const head_dim: usize = shape.head_dim;
    const kv_stride: usize = @as(usize, shape.n_kv_heads) * head_dim;
    const kv_off = (h / (shape.n_heads / shape.n_kv_heads)) * head_dim;
    const scale = 1.0 / @sqrt(@as(f64, @floatFromInt(head_dim)));
    const n_pos: usize = case.pos - case.first + 1;
    const sink: f64 = in.sink[h];

    var scores: [test_positions_max]f64 = undefined;
    var max_score = sink;
    var delta: f64 = 0;
    const rank_f: f64 = @floatFromInt(case.rank);
    const hd_f: f64 = @floatFromInt(head_dim);
    for (scores[0..n_pos], 0..) |*s, i| {
        const j = case.first + i;
        const row = (j % case.ring_rows) * kv_stride + kv_off;
        var dot: f64 = 0;
        var abs_dot: f64 = 0;
        for (0..head_dim) |d| {
            const term = @as(f64, in.q[h * head_dim + d]) * @as(f64, in.k[row + d]);
            dot += term;
            abs_dot += @abs(term);
        }

        var bias: f64 = 0;
        var abs_bias: f64 = @abs(sink);
        const dist = case.pos - j;
        if (dist < shape.extent) {
            for (0..case.rank) |rr| {
                const term = @as(f64, in.rel_bias[dist * case.rank + rr]) *
                    in.r_proj[h * case.rank + rr];
                bias += term;
                abs_bias += @abs(term);
            }
        }

        s.* = dot * scale + bias;
        max_score = @max(max_score, s.*);
        const d_j = (hd_f + 4) * unit_roundoff * abs_dot * scale +
            (rank_f + 4) * unit_roundoff * abs_bias;
        delta = @max(delta, d_j);
    }

    var sum = @exp(sink - max_score);
    for (scores[0..n_pos]) |*s| {
        s.* = @exp(s.* - max_score);
        sum += s.*;
    }

    var max_v: f64 = 0;
    @memset(want, 0);
    for (scores[0..n_pos], 0..) |e, i| {
        const j = case.first + i;
        const row = (j % case.ring_rows) * kv_stride + kv_off;
        for (want, 0..) |*w, d| {
            const vv: f64 = in.v[row + d];
            w.* += e / sum * vv;
            max_v = @max(max_v, @abs(vv));
        }
    }

    const n_f: f64 = @floatFromInt(n_pos);
    bound.* = (2.2 * delta + (2 * n_f + 12) * unit_roundoff) * max_v;
}

/// Run `biasTable` and `relBiasAttention` in both sink forms, and compare each with the f64
/// sink form: the folded table with a zero sink, and the plain table with the sink logits.
fn checkAttentionTyped(comptime E: type, seed: u64) anyerror!void {
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    const case = randomAttnCase(r);
    const shape = case.shape;
    var in: AttnInputs = undefined;
    in.fill(r);

    const n_heads: usize = shape.n_heads;
    const rel_bias = in.rel_bias[0 .. shape.extent * case.rank];
    const r_proj = in.r_proj[0 .. n_heads * case.rank];
    const sink = in.sink[0..n_heads];
    const zeros = [_]f32{0} ** test_heads_max;

    var folded: [test_heads_max * (test_extent_max + 1)]f32 = undefined;
    var plain: [test_heads_max * (test_extent_max + 1)]f32 = undefined;
    biasTable(rel_bias, r_proj, sink, case.rank, folded[0..shape.tableLen()]);
    biasTable(rel_bias, r_proj, zeros[0..n_heads], case.rank, plain[0..shape.tableLen()]);
    for (0..n_heads) |h| {
        try testing.expectEqual(-sink[h], folded[h * (shape.extent + 1) + shape.extent]);
        try testing.expectEqual(@as(f32, 0), plain[h * (shape.extent + 1) + shape.extent]);
    }

    const q_len = n_heads * shape.head_dim;
    var scores: [test_positions_max]f32 = undefined;
    var out_folded: [attn_q_max]f32 = undefined;
    var out_plain: [attn_q_max]f32 = undefined;
    const kv_len = @as(usize, case.ring_rows) * shape.n_kv_heads * shape.head_dim;
    var k_buf: [attn_kv_max]E = undefined;
    var v_buf: [attn_kv_max]E = undefined;
    for (k_buf[0..kv_len], v_buf[0..kv_len], in.k[0..kv_len], in.v[0..kv_len]) |*ke, *ve, kv, vv| {
        ke.* = @floatCast(kv);
        ve.* = @floatCast(vv);
    }

    const k = k_buf[0..kv_len];
    const v = v_buf[0..kv_len];
    const q = in.q[0..q_len];
    relBiasAttention(
        E,
        q,
        k,
        v,
        case.ring_rows,
        case.first,
        case.pos,
        folded[0..shape.tableLen()],
        zeros[0..n_heads],
        shape,
        &scores,
        out_folded[0..q_len],
    );
    relBiasAttention(
        E,
        q,
        k,
        v,
        case.ring_rows,
        case.first,
        case.pos,
        plain[0..shape.tableLen()],
        sink,
        shape,
        &scores,
        out_plain[0..q_len],
    );

    var want: [test_head_dim_max]f64 = undefined;
    for (0..n_heads) |h| {
        var bound: f64 = 0;
        const head_dim: usize = shape.head_dim;
        refSinkHead(&in, case, h, want[0..head_dim], &bound);
        for (want[0..head_dim], 0..) |w, d| {
            try testing.expect(@abs(out_folded[h * head_dim + d] - w) <= bound);
            try testing.expect(@abs(out_plain[h * head_dim + d] - w) <= bound);
        }
    }
}

fn checkAttention(_: void, seed: u64) anyerror!void {
    try checkAttentionTyped(f32, seed);
    try checkAttentionTyped(f16, seed);
}

test "property: the sink attention equals the softmax over the scores plus a value-less logit" {
    try prop.forAll(
        .{ .site = 0x1A7C_0005, .cases = 160 },
        {},
        u64,
        prop.genSeed(void),
        checkAttention,
    );
}

test "relBiasAttention: a ring that wraps gives the bits of a ring that never wraps" {
    var prng = std.Random.DefaultPrng.init(0x1A7C_0006);
    const r = prng.random();
    const shape: RelBiasShape = .{ .n_heads = 4, .n_kv_heads = 2, .head_dim = 8, .extent = 6 };
    const window: u32 = 9;
    const ring_small: u32 = window + 3;
    const ring_large: u32 = 64;
    const kv_stride: usize = 2 * 8;

    var q: [32]f32 = undefined;
    var table: [4 * 7]f32 = undefined;
    var sink: [4]f32 = undefined;
    var k_small: [ring_small * kv_stride]f32 = undefined;
    var v_small: [ring_small * kv_stride]f32 = undefined;
    var k_large: [ring_large * kv_stride]f32 = undefined;
    var v_large: [ring_large * kv_stride]f32 = undefined;
    fillUniform(r, &table, 2);
    fillUniform(r, &sink, 2);
    var scores: [window]f32 = undefined;
    var out_small: [32]f32 = undefined;
    var out_large: [32]f32 = undefined;
    for (0..ring_large) |pos_usize| {
        const pos: u32 = @intCast(pos_usize);
        const row_k = k_large[pos * kv_stride ..][0..kv_stride];
        const row_v = v_large[pos * kv_stride ..][0..kv_stride];
        fillUniform(r, row_k, 2);
        fillUniform(r, row_v, 2);
        @memcpy(k_small[(pos % ring_small) * kv_stride ..][0..kv_stride], row_k);
        @memcpy(v_small[(pos % ring_small) * kv_stride ..][0..kv_stride], row_v);
        fillUniform(r, &q, 2);

        const first = (pos + 1) -| window;
        relBiasAttention(
            f32,
            &q,
            &k_small,
            &v_small,
            ring_small,
            first,
            pos,
            &table,
            &sink,
            shape,
            &scores,
            &out_small,
        );
        relBiasAttention(
            f32,
            &q,
            &k_large,
            &v_large,
            ring_large,
            first,
            pos,
            &table,
            &sink,
            shape,
            &scores,
            &out_large,
        );
        try expectBits(&out_large, &out_small);
    }
}

test "biasTable: each entry equals the f64 sum, and the pad entry equals minus the sink" {
    var prng = std.Random.DefaultPrng.init(0x1A7C_0007);
    const r = prng.random();
    const rank = 16;
    const extent = 24;
    const n_heads = 3;
    var rel_bias: [extent * rank]f32 = undefined;
    var r_proj: [n_heads * rank]f32 = undefined;
    var sink: [n_heads]f32 = undefined;
    var table: [n_heads * (extent + 1)]f32 = undefined;
    fillUniform(r, &rel_bias, 1);
    fillUniform(r, &r_proj, 8);
    fillUniform(r, &sink, 5);
    biasTable(&rel_bias, &r_proj, &sink, rank, &table);

    for (0..n_heads) |h| {
        try testing.expectEqual(-sink[h], table[h * (extent + 1) + extent]);
        for (0..extent) |d| {
            var want: f64 = -@as(f64, sink[h]);
            var abs_sum: f64 = @abs(@as(f64, sink[h]));
            for (0..rank) |rr| {
                const term = @as(f64, rel_bias[d * rank + rr]) * r_proj[h * rank + rr];
                want += term;
                abs_sum += @abs(term);
            }

            const got: f64 = table[h * (extent + 1) + d];
            try testing.expect(@abs(got - want) <= (rank + 2) * unit_roundoff * abs_sum);
        }
    }
}

test "softcap: the f64 formula, and the cap bounds every logit" {
    var prng = std.Random.DefaultPrng.init(0x1A7C_0008);
    const r = prng.random();
    var x: [256]f32 = undefined;
    fillUniform(r, &x, 200);
    x[0] = 1e30;
    x[1] = -1e30;
    x[2] = 0;
    var src: [256]f32 = undefined;
    @memcpy(&src, &x);
    softcap(&x, 30);
    for (src, x) |s, got| {
        const want = 30 * std.math.tanh(@as(f64, s) / 30);
        try testing.expect(@abs(got - want) <= 6 * unit_roundoff * @abs(want));
    }

    try testing.expectEqual(@as(f32, 0), x[2]);
}

test "shortConv: the terms add in the order of the formula" {
    // One channel. The terms in order are x[t] = 1, then w0 * 1e8, w1 * 1, w2 * -1e8, and
    // w3 * x[t] = 0.5. The f32 ulp at 1e8 is 8, so 1 + 1e8 = 1e8, plus 1 stays 1e8, minus
    // 1e8 gives 0, and plus 0.5 gives 0.5. The scale is fl(1 / fl(sqrt(5))) = 0x3EE4F92E, and
    // the product with 0.5 is exact: 0x3E64F92E. A reversed tap loop gives 0.
    var state = [_]f32{ 1e8, 1, -1e8 };
    const weight = [_]f32{ 1, 1, 1, 0.5 };
    const xs = [_]f32{1};
    var out: [1]f32 = undefined;
    shortConv(&xs, &state, &weight, null, &out);
    try testing.expectEqual(@as(u32, 0x3E64F92E), @as(u32, @bitCast(out[0])));
}

test "shortConv: one-hot inputs read the weight of channel c and tap k at c * 4 + k" {
    // Two channels, weight `10 c + k + 1`. Channel 0 holds 1 at x[t-2] (tap 1), channel 1
    // holds 1 at x[t-1] (tap 2). The spec layout gives 2 / sqrt(5) and 13 / sqrt(5). The
    // layout `w[k * C + c]` gives 3 / sqrt(5) and 12 / sqrt(5).
    const weight = [_]f32{ 1, 2, 3, 4, 11, 12, 13, 14 };
    var state = [_]f32{ 0, 0, 1, 0, 0, 1 };
    const xs = [_]f32{ 0, 0 };
    var out: [2]f32 = undefined;
    shortConv(&xs, &state, &weight, null, &out);
    const want = [_]f64{ 0.8944271909999159, 5.813776741499453 };
    for (want, out) |w, got| {
        try testing.expect(@abs(got - w) <= 4 * unit_roundoff * w);
    }

    try testing.expectEqualSlices(f32, &.{ 1, 0, 0, 1, 0, 0 }, &state);
}

test "logScale: golden values of the spec formula at two positions" {
    // tau(p) = 1 + 0.1 * ln(max(1, (p + 1) / 8192)). At p = 16383 the ratio is 2, so tau is
    // 1 + 0.1 ln 2. At p = 65535 the ratio is 8, so tau is 1 + 0.1 ln 8. A form that reads p
    // in place of p + 1 is 6e-6 lower at p = 16383, which is about 50 ulp.
    const cases = [_]struct { pos: u32, want: f64 }{
        .{ .pos = 16383, .want = 1.0693147180559945 },
        .{ .pos = 65535, .want = 1.2079441541679836 },
    };
    for (cases) |case| {
        const got: f64 = logScale(case.pos, 8192, 0.1);
        try testing.expect(@abs(got - case.want) <= 4 * unit_roundoff * case.want);
    }
}
