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
//! `j mod ring_rows`, so a global visit and a window ring share the kernel.
//!
//! Tiles. The kernel folds the positions in tiles of `limits.attn_cpu_tile`, ascending, with the
//! online softmax. The fold starts from the sink: running maximum `m = t_h`, running sum `l = 1`.
//! A tile takes its maximum `m_t`. If `m_t > m`, the factor `c = exp(m - m_t)` scales `l` and the
//! value sums, and `m` becomes `m_t`. Each position then adds `e_j = exp(s_j - m)` to `l` and
//! `e_j * v_j` to the value sums. The output is the value sums times `1 / l`. A row of one tile
//! takes the maximum over the sink and all scores, then the exponentials, as the softmax of the
//! formula does. A row of more tiles adds one rounded factor per rise of the maximum. The ring
//! length moves no bit, because the tiles start at `first` and the positions keep their order.
//! Each head folds alone, so a call over a head range gives the bits of a call over all heads.
//!
//! Vector form. `relBiasAttentionVec` runs the same fold in `@Vector(8, f32)` lanes for the SIMD
//! backends. Its bits differ from the scalar form, and these rules fix them:
//! 1. A score dot adds the products in the order of `lane_tree_simd.dot`, one fused
//!    multiply-add per vector, then the lane tree.
//! 2. The exponentials take `exp_simd.expNeg`. The sum of a tile adds its chunks lane by lane in
//!    order, then the lane tree adds the lanes. A pad lane of the last chunk adds exactly 0.
//! 3. Lane d of a value sum adds the weighted V rows in ascending position order, one fused
//!    multiply-add each.
//! So the bits of a head depend on its query, its KV rows, and its table alone.
//!
//! Comptime. `RelBiasRow(E)` holds the inputs of one row for the KV element type `E`, so the
//! forms take a short parameter list.

const std = @import("std");
const limits = @import("../core/limits.zig");
const exp_simd = @import("exp_simd.zig");
const lane_tree_simd = @import("lane_tree_simd.zig");

const assert = std.debug.assert;
const expNeg = exp_simd.expNeg;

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

/// The positions of one attention tile. The tile bounds the score row on the stack, so no buffer
/// of the attention grows with the window.
const attn_tile: u32 = limits.attn_cpu_tile;

/// The f32 lanes of the vector form.
const lanes = exp_simd.lanes;

/// The accumulators of a vector dot, the count of `lane_tree_simd.dot`.
const dot_accs = 4;

// -- types ------------------------------------------------------------------

const Vec = exp_simd.Vec;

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

/// The query heads `[lo, hi)` of one attention call.
pub const HeadRange = struct {
    lo: u32,
    hi: u32,

    pub fn all(shape: RelBiasShape) HeadRange {
        return .{ .lo = 0, .hi = shape.n_heads };
    }
};

/// The inputs of one attention row at `pos` over the positions `[first, pos]`. A KV row holds
/// `n_kv_heads * head_dim` elements, and position j sits at row `j mod ring_rows`.
pub fn RelBiasRow(comptime E: type) type {
    comptime assert(E == f32 or E == f16);
    return struct {
        q: []const f32,
        k_rows: []const E,
        v_rows: []const E,
        ring_rows: u32,
        first: u32,
        pos: u32,
        /// The bias table of every head, `shape.tableLen()` entries.
        table: []const f32,
        /// The sink logit of every head.
        sink: []const f32,
        shape: RelBiasShape,

        fn check(self: @This(), heads: HeadRange, out: []const f32) void {
            const shape = self.shape;
            assert(shape.n_kv_heads >= 1);
            assert(shape.n_heads % shape.n_kv_heads == 0);
            assert(shape.head_dim >= 1);
            assert(shape.extent >= 1);
            assert(heads.lo < heads.hi);
            assert(heads.hi <= shape.n_heads);
            assert(self.first <= self.pos);
            assert(self.pos < limits.max_model_ctx);
            // Distinct positions of one row need distinct KV rows.
            assert(self.pos - self.first < self.ring_rows);
            const kv_stride = @as(usize, shape.n_kv_heads) * shape.head_dim;
            assert(self.k_rows.len >= @as(usize, self.ring_rows) * kv_stride);
            assert(self.v_rows.len >= @as(usize, self.ring_rows) * kv_stride);
            assert(self.q.len == @as(usize, shape.n_heads) * shape.head_dim);
            assert(out.len == self.q.len);
            assert(self.table.len == shape.tableLen());
            assert(self.sink.len == shape.n_heads);
        }
    };
}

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

/// The attention of the heads `heads` of one row, in the scalar form. A head writes its own slice
/// of `out` and reads no state of another head.
pub fn relBiasAttention(comptime E: type, row: RelBiasRow(E), heads: HeadRange, out: []f32) void {
    foldScalar(E, attn_tile, row, heads, out);
}

/// The vector form of `relBiasAttention`, for the SIMD backends. A head width that is not a
/// multiple of 8 takes the scalar form.
pub fn relBiasAttentionVec(
    comptime E: type,
    row: RelBiasRow(E),
    heads: HeadRange,
    out: []f32,
) void {
    if (row.shape.head_dim % lanes != 0) return foldScalar(E, attn_tile, row, heads, out);
    foldVec(E, attn_tile, row, heads, out);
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

/// The scalar fold of the heads `heads` in tiles of `tile` positions. The tests run short tiles,
/// so a short case crosses many tiles.
fn foldScalar(
    comptime E: type,
    comptime tile: u32,
    row: RelBiasRow(E),
    heads: HeadRange,
    out: []f32,
) void {
    comptime assert(tile >= 1);
    comptime assert(tile <= attn_tile);
    row.check(heads, out);

    const shape = row.shape;
    const head_dim: usize = shape.head_dim;
    const kv_stride = @as(usize, shape.n_kv_heads) * head_dim;
    const group = shape.n_heads / shape.n_kv_heads;
    const score_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));
    var scores: [tile]f32 = undefined;
    for (heads.lo..heads.hi) |h| {
        const q_h = row.q[h * head_dim ..][0..head_dim];
        const kv_off = (h / group) * head_dim;
        const bias = row.table[h * (shape.extent + 1) ..][0 .. shape.extent + 1];
        const dst = out[h * head_dim ..][0..head_dim];
        @memset(dst, 0);
        // The fold starts from the sink alone: its logit is the maximum, and its weight is 1.
        var m_run = row.sink[h];
        var l_run: f32 = 1;
        // The loop runs `ceil((pos - first + 1) / tile)` times.
        var lo = row.first;
        while (lo <= row.pos) {
            const tile_n: u32 = @min(row.pos - lo + 1, tile);
            const e_row = scores[0..tile_n];
            var m_tile = -std.math.inf(f32);
            for (e_row, lo..) |*s, j| {
                const k_j = row.k_rows[(j % row.ring_rows) * kv_stride + kv_off ..][0..head_dim];
                var dot: f32 = 0;
                for (q_h, k_j) |qv, kv| {
                    dot += qv * widen(E, kv);
                }

                s.* = dot * score_scale + bias[@min(row.pos - j, shape.extent)];
                m_tile = @max(m_tile, s.*);
            }

            // A higher maximum rescales the sum and the value sums of the earlier tiles.
            if (m_tile > m_run) {
                const c = @exp(m_run - m_tile);
                l_run *= c;
                for (dst) |*d| {
                    d.* *= c;
                }

                m_run = m_tile;
            }

            for (e_row) |*s| {
                s.* = @exp(s.* - m_run);
                l_run += s.*;
            }

            for (e_row, lo..) |e, j| {
                const v_j = row.v_rows[(j % row.ring_rows) * kv_stride + kv_off ..][0..head_dim];
                for (dst, v_j) |*d, vv| {
                    d.* += e * widen(E, vv);
                }
            }

            lo += tile_n;
        }

        // The term at the maximum adds exp(0) = 1 after the last rescale, and no term is negative.
        assert(l_run >= 1);
        const inv_sum = 1.0 / l_run;
        for (dst) |*d| {
            d.* *= inv_sum;
        }
    }

    assertFinite(out[heads.lo * head_dim .. heads.hi * head_dim]);
}

/// The vector fold of the heads `heads` in tiles of `tile` positions: the fold of `foldScalar`
/// with the bit rules of the header. The head width is a multiple of 8.
fn foldVec(
    comptime E: type,
    comptime tile: u32,
    row: RelBiasRow(E),
    heads: HeadRange,
    out: []f32,
) void {
    comptime assert(tile >= 1);
    comptime assert(tile <= attn_tile);
    row.check(heads, out);
    assert(row.shape.head_dim % lanes == 0);

    const shape = row.shape;
    const head_dim: usize = shape.head_dim;
    const kv_stride = @as(usize, shape.n_kv_heads) * head_dim;
    const group = shape.n_heads / shape.n_kv_heads;
    const score_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));
    var scores: [tile]f32 = undefined;
    for (heads.lo..heads.hi) |h| {
        const q_h = row.q[h * head_dim ..][0..head_dim];
        const kv_off = (h / group) * head_dim;
        const bias = row.table[h * (shape.extent + 1) ..][0 .. shape.extent + 1];
        const dst = out[h * head_dim ..][0..head_dim];
        @memset(dst, 0);
        var m_run = row.sink[h];
        var l_run: f32 = 1;
        var lo = row.first;
        while (lo <= row.pos) {
            const tile_n: u32 = @min(row.pos - lo + 1, tile);
            const e_row = scores[0..tile_n];
            var m_tile = -std.math.inf(f32);
            for (e_row, lo..) |*s, j| {
                const k_j = row.k_rows[(j % row.ring_rows) * kv_stride + kv_off ..][0..head_dim];
                s.* = dotVec(E, q_h, k_j) * score_scale + bias[@min(row.pos - j, shape.extent)];
                m_tile = @max(m_tile, s.*);
            }

            if (m_tile > m_run) {
                const c = expNeg(@splat(m_run - m_tile))[0];
                l_run *= c;
                scaleVec(dst, c);
                m_run = m_tile;
            }

            l_run += expRow(e_row, m_run);
            for (e_row, lo..) |e, j| {
                const v_j = row.v_rows[(j % row.ring_rows) * kv_stride + kv_off ..][0..head_dim];
                addScaled(E, dst, e, v_j);
            }

            lo += tile_n;
        }

        assert(l_run >= 1);
        scaleVec(dst, 1.0 / l_run);
    }

    assertFinite(out[heads.lo * head_dim .. heads.hi * head_dim]);
}

/// Load 8 elements of `x` from `i` as f32 lanes. An f16 lane widens exactly.
inline fn loadVec(comptime E: type, x: []const E, i: usize) Vec {
    if (E == f32) return x[i..][0..lanes].*;
    const half: @Vector(lanes, E) = x[i..][0..lanes].*;
    return @floatCast(half);
}

/// The dot of `q` and `k` in the order of `lane_tree_simd.dot`.
inline fn dotVec(comptime E: type, q: []const f32, k: []const E) f32 {
    assert(k.len == q.len);
    assert(q.len % lanes == 0);
    const stride = dot_accs * lanes;
    var acc = [_]Vec{@splat(0)} ** dot_accs;
    var i: usize = 0;
    while (i + stride <= q.len) : (i += stride) {
        inline for (0..dot_accs) |r| {
            const qv: Vec = q[i + r * lanes ..][0..lanes].*;
            acc[r] = @mulAdd(Vec, qv, loadVec(E, k, i + r * lanes), acc[r]);
        }
    }

    // The tail holds fewer than `dot_accs` vectors.
    var r: usize = 0;
    while (i < q.len) : ({
        i += lanes;
        r += 1;
    }) {
        const qv: Vec = q[i..][0..lanes].*;
        acc[r] = @mulAdd(Vec, qv, loadVec(E, k, i), acc[r]);
    }

    return lane_tree_simd.laneSum((acc[0] + acc[1]) + (acc[2] + acc[3]));
}

/// Replace each score `s` of `e_row` with `exp(s - m)`, and return the sum of the exponentials.
/// Lane j adds its chunks in order, then the lane tree adds the lanes.
inline fn expRow(e_row: []f32, m: f32) f32 {
    assert(e_row.len >= 1);
    const m_v: Vec = @splat(m);
    var acc: Vec = @splat(0);
    var i: usize = 0;
    while (i + lanes <= e_row.len) : (i += lanes) {
        const e = expNeg(@as(Vec, e_row[i..][0..lanes].*) - m_v);
        e_row[i..][0..lanes].* = e;
        acc += e;
    }

    if (i < e_row.len) {
        // A pad lane holds minus infinity, and its exponential adds exactly 0.
        const rest = e_row.len - i;
        var pad: [lanes]f32 = @splat(-std.math.inf(f32));
        @memcpy(pad[0..rest], e_row[i..]);
        const e = expNeg(@as(Vec, pad) - m_v);
        const e_lanes: [lanes]f32 = e;
        @memcpy(e_row[i..], e_lanes[0..rest]);
        acc += e;
    }

    return lane_tree_simd.laneSum(acc);
}

/// Add `e * v` to `dst`, one fused multiply-add per lane.
inline fn addScaled(comptime E: type, dst: []f32, e: f32, v: []const E) void {
    assert(v.len == dst.len);
    const e_v: Vec = @splat(e);
    var i: usize = 0;
    while (i < dst.len) : (i += lanes) {
        dst[i..][0..lanes].* = @mulAdd(Vec, e_v, loadVec(E, v, i), dst[i..][0..lanes].*);
    }
}

inline fn scaleVec(dst: []f32, c: f32) void {
    const c_v: Vec = @splat(c);
    var i: usize = 0;
    while (i < dst.len) : (i += lanes) {
        dst[i..][0..lanes].* = @as(Vec, dst[i..][0..lanes].*) * c_v;
    }
}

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

// The bounds of the attention folds. Two forms read the same f32 scores. Against the exact
// softmax of these scores, weight j holds a relative error `eps_j <= u (M - s_j) + 2.05 u`: the
// rounded exponent, and an exponential within 1.02 ulps. With p the softmax, the sum of
// `p_j (M - s_j)` is at most `ln(n + 1)`, because the shifted exponentials sum to at least 1.

// So the weighted mean errs by at most `(2 ln(n + 1) + 4.1) u max|v|`, and the two sums add
// `(2 n + 4) u max|v|`. One form takes `(2 ln(n + 1) + 2 n + 8.1) u max|v|`. Two forms are at most
// the sum apart: `4 ln(n + 1) + 4 n + 16.2`, rounded up to 17, in units of `u max|v|`.

// A rescale factor holds the error of one exponential, 2.05 u, and its product adds u. So each
// weight of an earlier tile gains at most 3.05 u per rescale, and the weighted mean twice that.
// The product of the factor with the sum and with the value sums adds u to each. That is `8.1 R`,
// rounded up to `9 R`. The factor 1.01 of `tiledBound` covers the terms of second order.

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
/// A short tile, so a case of `test_positions_max` positions crosses up to 12 tiles.
const test_tile = 4;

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
/// no value. `bound` gets the error bound of either fold: `(2.2 delta + (2 n + 12 + rescaleTerm(R))
/// u) max|v|`, with delta the score bound and R the rescales.
fn refSinkHead(
    in: *const AttnInputs,
    case: AttnCase,
    h: usize,
    rescales: u32,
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
    bound.* = (2.2 * delta + (2 * n_f + 12 + rescaleTerm(rescales)) * unit_roundoff) * max_v;
}

/// The rescales of a fold over `n_pos` positions in tiles of `tile`: at most one per tile past
/// the first.
fn rescalesOf(n_pos: usize, tile: u32) u32 {
    return @intCast((n_pos - 1) / tile);
}

/// The error of R rescales in units of `u max|v|`: `9 R`.
fn rescaleTerm(rescales: u32) f64 {
    return 9 * @as(f64, @floatFromInt(rescales));
}

/// The fold of `relBiasAttention` (scalar) or of `relBiasAttentionVec` (vector) at `tile`.
fn foldAt(
    comptime E: type,
    comptime tile: u32,
    comptime vector: bool,
    row: RelBiasRow(E),
    heads: HeadRange,
    out: []f32,
) void {
    if (vector) {
        foldVec(E, tile, row, heads, out);
    } else {
        foldScalar(E, tile, row, heads, out);
    }
}

/// Run `biasTable` and one fold in both sink forms, and compare each with the f64 sink form: the
/// folded table with a zero sink, and the plain table with the sink logits.
fn checkAttentionTyped(
    comptime E: type,
    comptime tile: u32,
    comptime vector: bool,
    seed: u64,
) anyerror!void {
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    var case = randomAttnCase(r);
    // The vector form reads whole chunks of 8 lanes.
    if (vector) {
        case.shape.head_dim = lanes * r.intRangeAtMost(u32, 1, test_head_dim_max / lanes);
    }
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
    var out_folded: [attn_q_max]f32 = undefined;
    var out_plain: [attn_q_max]f32 = undefined;
    var out_split: [attn_q_max]f32 = undefined;
    const kv_len = @as(usize, case.ring_rows) * shape.n_kv_heads * shape.head_dim;
    var k_buf: [attn_kv_max]E = undefined;
    var v_buf: [attn_kv_max]E = undefined;
    for (k_buf[0..kv_len], v_buf[0..kv_len], in.k[0..kv_len], in.v[0..kv_len]) |*ke, *ve, kv, vv| {
        ke.* = @floatCast(kv);
        ve.* = @floatCast(vv);
    }

    var row: RelBiasRow(E) = .{
        .q = in.q[0..q_len],
        .k_rows = k_buf[0..kv_len],
        .v_rows = v_buf[0..kv_len],
        .ring_rows = case.ring_rows,
        .first = case.first,
        .pos = case.pos,
        .table = folded[0..shape.tableLen()],
        .sink = zeros[0..n_heads],
        .shape = shape,
    };
    const all: HeadRange = .all(shape);
    foldAt(E, tile, vector, row, all, out_folded[0..q_len]);
    // Two head ranges give the bits of one range over all heads.
    const cut = r.intRangeAtMost(u32, 1, shape.n_heads);
    foldAt(E, tile, vector, row, .{ .lo = 0, .hi = cut }, out_split[0..q_len]);
    if (cut < shape.n_heads) {
        foldAt(E, tile, vector, row, .{ .lo = cut, .hi = shape.n_heads }, out_split[0..q_len]);
    }

    try expectBits(out_folded[0..q_len], out_split[0..q_len]);
    row.table = plain[0..shape.tableLen()];
    row.sink = sink;
    foldAt(E, tile, vector, row, all, out_plain[0..q_len]);

    var want: [test_head_dim_max]f64 = undefined;
    for (0..n_heads) |h| {
        var bound: f64 = 0;
        const head_dim: usize = shape.head_dim;
        const rescales = rescalesOf(case.pos - case.first + 1, tile);
        refSinkHead(&in, case, h, rescales, want[0..head_dim], &bound);
        for (want[0..head_dim], 0..) |w, d| {
            try testing.expect(@abs(out_folded[h * head_dim + d] - w) <= bound);
            try testing.expect(@abs(out_plain[h * head_dim + d] - w) <= bound);
        }
    }
}

fn checkAttention(_: void, seed: u64) anyerror!void {
    inline for (.{ false, true }) |vector| {
        try checkAttentionTyped(f32, attn_tile, vector, seed);
        try checkAttentionTyped(f16, attn_tile, vector, seed);
        try checkAttentionTyped(f32, test_tile, vector, seed);
        try checkAttentionTyped(f16, test_tile, vector, seed);
    }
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

        var row: RelBiasRow(f32) = .{
            .q = &q,
            .k_rows = &k_small,
            .v_rows = &v_small,
            .ring_rows = ring_small,
            .first = (pos + 1) -| window,
            .pos = pos,
            .table = &table,
            .sink = &sink,
            .shape = shape,
        };
        inline for (.{ attn_tile, test_tile }) |tile| {
            inline for (.{ false, true }) |vector| {
                row.k_rows = &k_small;
                row.v_rows = &v_small;
                row.ring_rows = ring_small;
                foldAt(f32, tile, vector, row, .all(shape), &out_small);
                row.k_rows = &k_large;
                row.v_rows = &v_large;
                row.ring_rows = ring_large;
                foldAt(f32, tile, vector, row, .all(shape), &out_large);
                try expectBits(&out_large, &out_small);
            }
        }
    }
}

/// The attention of one row as one softmax over all its positions: the maximum over the sink and
/// every score, then the exponentials, then the value sums. The fold equals it in one tile.
fn relBiasWhole(row: RelBiasRow(f32), scores: []f32, out: []f32) void {
    const shape = row.shape;
    const n_pos: usize = row.pos - row.first + 1;
    const head_dim: usize = shape.head_dim;
    const kv_stride = @as(usize, shape.n_kv_heads) * head_dim;
    const group = shape.n_heads / shape.n_kv_heads;
    const score_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));
    assert(scores.len >= n_pos);
    assert(row.ring_rows > row.pos);
    for (0..shape.n_heads) |h| {
        const q_h = row.q[h * head_dim ..][0..head_dim];
        const kv_off = (h / group) * head_dim;
        const bias = row.table[h * (shape.extent + 1) ..][0 .. shape.extent + 1];
        var max_score = row.sink[h];
        for (scores[0..n_pos], row.first..) |*s, j| {
            const k_j = row.k_rows[j * kv_stride + kv_off ..][0..head_dim];
            var dot: f32 = 0;
            for (q_h, k_j) |qv, kv| {
                dot += qv * kv;
            }

            s.* = dot * score_scale + bias[@min(row.pos - j, shape.extent)];
            max_score = @max(max_score, s.*);
        }

        var sum: f32 = @exp(row.sink[h] - max_score);
        for (scores[0..n_pos]) |*s| {
            s.* = @exp(s.* - max_score);
            sum += s.*;
        }

        const inv_sum = 1.0 / sum;
        const dst = out[h * head_dim ..][0..head_dim];
        @memset(dst, 0);
        for (scores[0..n_pos], row.first..) |e, j| {
            const v_j = row.v_rows[j * kv_stride + kv_off ..][0..head_dim];
            for (dst, v_j) |*d, vv| {
                d.* += e * vv;
            }
        }

        for (dst) |*d| {
            d.* *= inv_sum;
        }
    }
}

/// The bound of `|fold - whole|` for one output over n positions and R rescales, in units of
/// `u max|v|`: `1.01 (4 ln(n + 1) + 4 n + 17 + rescaleTerm(R))`.
fn tiledBound(n_pos: usize, rescales: u32, max_v: f64) f64 {
    const n: f64 = @floatFromInt(n_pos);
    const first_order = 4 * @log(n + 1) + 4 * n + 17 + rescaleTerm(rescales);
    return 1.01 * first_order * unit_roundoff * max_v;
}

/// Run the whole form and the scalar fold at `tile` on one case of `n_pos` positions. In one tile
/// the two give the same bits. Past one tile they agree within `tiledBound`.
fn expectTiledFold(
    comptime tile: u32,
    r: std.Random,
    shape: RelBiasShape,
    n_pos: u32,
    rise: f32,
    gpa: std.mem.Allocator,
) !void {
    const head_dim: usize = shape.head_dim;
    const kv_stride = @as(usize, shape.n_kv_heads) * head_dim;
    const q_len = @as(usize, shape.n_heads) * head_dim;
    const k = try gpa.alloc(f32, n_pos * kv_stride);
    defer gpa.free(k);
    const v = try gpa.alloc(f32, n_pos * kv_stride);
    defer gpa.free(v);
    const scores = try gpa.alloc(f32, n_pos);
    defer gpa.free(scores);
    var q: [attn_q_max]f32 = undefined;
    var table: [test_heads_max * (test_extent_max + 1)]f32 = undefined;
    var sink: [test_heads_max]f32 = undefined;
    fillUniform(r, q[0..q_len], 2);
    fillUniform(r, v, 2);
    fillUniform(r, sink[0..shape.n_heads], 3);
    fillUniform(r, table[0..shape.tableLen()], 1);
    // A K row that grows with the position raises the scores tile after tile, so the fold
    // rescales.
    for (0..n_pos) |j| {
        const ramp = rise * @as(f32, @floatFromInt(j)) / @as(f32, @floatFromInt(n_pos));
        for (k[j * kv_stride ..][0..kv_stride], q[0..kv_stride]) |*kv, qv| {
            kv.* = (r.float(f32) * 2 - 1) + ramp * std.math.sign(qv);
        }
    }

    const row: RelBiasRow(f32) = .{
        .q = q[0..q_len],
        .k_rows = k,
        .v_rows = v,
        .ring_rows = n_pos,
        .first = 0,
        .pos = n_pos - 1,
        .table = table[0..shape.tableLen()],
        .sink = sink[0..shape.n_heads],
        .shape = shape,
    };
    var whole: [attn_q_max]f32 = undefined;
    var tiled: [attn_q_max]f32 = undefined;
    relBiasWhole(row, scores, whole[0..q_len]);
    foldScalar(f32, tile, row, .all(shape), tiled[0..q_len]);
    if (n_pos <= tile) return expectBits(whole[0..q_len], tiled[0..q_len]);

    var max_v: f64 = 0;
    for (v) |x| {
        max_v = @max(max_v, @abs(@as(f64, x)));
    }

    const bound = tiledBound(n_pos, rescalesOf(n_pos, tile), max_v);
    for (whole[0..q_len], tiled[0..q_len]) |a, b| {
        try testing.expect(@abs(@as(f64, a) - b) <= bound);
    }
}

test "relBiasAttention: the fold gives the bits of one softmax in one tile, and the bound past it" {
    var prng = std.Random.DefaultPrng.init(0x1A7C_0009);
    const r = prng.random();
    const gpa = testing.allocator;
    const shape: RelBiasShape = .{ .n_heads = 4, .n_kv_heads = 2, .head_dim = 8, .extent = 6 };
    // One tile, and up to 12 short tiles.
    for (0..48) |case| {
        const n_pos: u32 = r.intRangeAtMost(u32, 1, test_positions_max);
        const rise: f32 = if (case % 2 == 0) 0 else 12;
        try expectTiledFold(attn_tile, r, shape, n_pos, rise, gpa);
        try expectTiledFold(test_tile, r, shape, n_pos, rise, gpa);
    }

    try expectTiledFold(attn_tile, r, shape, attn_tile, 12, gpa);
    // Two and a half tiles of the product length, so the fold rescales at the tile of the kernel.
    const long: u32 = attn_tile * 5 / 2;
    try expectTiledFold(attn_tile, r, shape, long, 12, gpa);
    try expectTiledFold(attn_tile, r, shape, long, 0, gpa);
}

test "relBiasAttentionVec: a head width that is not a multiple of 8 gives the scalar bits" {
    var prng = std.Random.DefaultPrng.init(0x1A7C_000A);
    const r = prng.random();
    const shape: RelBiasShape = .{ .n_heads = 4, .n_kv_heads = 2, .head_dim = 12, .extent = 6 };
    const n_pos: u32 = 20;
    const head_dim: usize = shape.head_dim;
    const q_len = @as(usize, shape.n_heads) * head_dim;
    var k: [n_pos * 2 * 12]f32 = undefined;
    var v: [n_pos * 2 * 12]f32 = undefined;
    var q: [attn_q_max]f32 = undefined;
    var table: [test_heads_max * (test_extent_max + 1)]f32 = undefined;
    var sink: [test_heads_max]f32 = undefined;
    fillUniform(r, &k, 2);
    fillUniform(r, &v, 2);
    fillUniform(r, q[0..q_len], 2);
    fillUniform(r, sink[0..shape.n_heads], 3);
    fillUniform(r, table[0..shape.tableLen()], 1);

    const row: RelBiasRow(f32) = .{
        .q = q[0..q_len],
        .k_rows = &k,
        .v_rows = &v,
        .ring_rows = n_pos,
        .first = 0,
        .pos = n_pos - 1,
        .table = table[0..shape.tableLen()],
        .sink = sink[0..shape.n_heads],
        .shape = shape,
    };
    var want: [attn_q_max]f32 = undefined;
    var got: [attn_q_max]f32 = undefined;
    relBiasAttention(f32, row, .all(shape), want[0..q_len]);
    relBiasAttentionVec(f32, row, .all(shape), got[0..q_len]);
    try expectBits(want[0..q_len], got[0..q_len]);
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
