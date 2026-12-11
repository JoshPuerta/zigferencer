//! Role. The definition check of `Qwen4Runner`: an independent f64 forward pass of the tiny Qwen4
//! file, written from the equations of the model (the gated residual, the GDN variant, the gated
//! attention with its indexer, the MoE with its shared expert, the engram, and the output mix),
//! against the residual state of every layer and the logits of the runner. One check runs two
//! tokens in a dense window. Two checks run past the dense bound, where the indexer selects the
//! positions: one with the scores of the file, and one with zero index keys, where every score
//! ties and the tie rule decides.
//!
//! Independence. This file calls no op of the runner. It reads the weights of the file and
//! decodes the quant formats with the format decoders of `ops/naive.zig` and
//! `ops/quant_decode.zig`. Every product, sum, norm, gate, and hash below is its own f64 code.
//!
//! Tolerance. The runner adds in f32. A relative error of 1e-4 of the largest value of each
//! compared vector holds for four layers of sums over at most 64 terms with f32 rounding of about
//! 6e-8 a step. The top-k picks must agree, so the check also requires a margin between the last
//! pick and the next expert of each route, and between the last picked group and the next group
//! of each selection. An exact tie at score zero needs no margin, because the ReLU gives the
//! exact zero in both forms.

const std = @import("std");
const kv_budget = @import("../../core/kv_budget.zig");
const Tensor = @import("../../core/tensor.zig").Tensor;
const loader = @import("../../io/gguf/loader.zig");
const parser = @import("../../io/gguf/parser.zig");
const naive = @import("../../ops/naive.zig");
const Pool = @import("../pool.zig").Pool;
const step_row = @import("../step_row.zig");
const tensor_lookup = @import("../tensor_lookup.zig");
const test_gguf = @import("../testing/test_gguf.zig");
const weights_mod = @import("weights.zig");
const Qwen4Runner = @import("runner.zig").Qwen4Runner;

const testing = std.testing;
const Allocator = std.mem.Allocator;
const StepRow = step_row.StepRow;
const assert = std.debug.assert;

// -- constants --------------------------------------------------------------

/// The two tokens of the dense check. Token 4 is not the engram eos id, so the n-grams hold real
/// ids.
const tokens = [_]u32{ 3, 4 };

/// The positions of the checks past the dense bound of 11 positions.
const long_len = 28;

const tolerance = 1e-4;

/// The smallest gap between the K-th and the next probability of a route.
const pick_margin = 1e-5;

/// The smallest relative gap between the score of the last picked group and the next score.
const group_margin = 1e-4;

// -- types ------------------------------------------------------------------

/// The values that the runner hands its probe, keyed by position, layer, and checkpoint.
const Captured = struct {
    const Key = struct { pos: u32, layer: u32, cp: Qwen4Runner.Checkpoint };

    arena: Allocator,
    map: std.AutoHashMap(Key, []const f32),
};

const CaptureProbe = struct {
    pub const active = true;

    const Checkpoint = Qwen4Runner.Checkpoint;

    into: *Captured,

    pub fn floats(
        self: CaptureProbe,
        cp: Checkpoint,
        v: ?u32,
        r: StepRow,
        part: u32,
        x: []const f32,
    ) void {
        if (part != 0) return;
        const copy = self.into.arena.dupe(f32, x) catch @panic("test probe: out of memory");
        const key: Captured.Key = .{ .pos = r.pos, .layer = v orelse 999, .cp = cp };
        self.into.map.put(key, copy) catch @panic("test probe: out of memory");
    }

    pub fn ids(_: CaptureProbe, _: Checkpoint, _: ?u32, _: StepRow, _: u32, _: []const u32) void {}
};

/// The f64 model of the tiny file and the state of one sequence.
const Model = struct {
    arena: Allocator,
    card: loader.ModelCard,
    refs: []const loader.TensorRef,
    d: usize,
    streams: usize,
    rank: usize,
    eps: f64,
    /// The GDN state of each layer: one D x D matrix per value head, `S[i * D + c]`.
    gdn_state: [][]f64,
    /// The conv inputs of each GDN layer, oldest first: 3 rows of the conv channels.
    gdn_hist: [][]f64,
    /// The positions of the check, and whether the window passes the dense bound.
    len: usize,
    index_on: bool,
    /// The K and V rows of each attention layer, one per position.
    keys: [][]f64,
    values: [][]f64,
    /// The index key of each position and the key of each complete group, by attention layer.
    index_keys: [][]f64,
    group_keys: [][]f64,
    /// The engram history (oldest first) and the normed engram inputs of every position.
    history: [2]u32,
    engram_inputs: [][]f64,

    fn init(
        arena: Allocator,
        card: loader.ModelCard,
        refs: []const loader.TensorRef,
        len: usize,
    ) !Model {
        const g = card.gdn.?;
        const q = card.qwen4.?;
        const n = card.n_layers;
        const bound = q.indexer.budget + q.indexer.group - 1;
        const conv_dim = 2 * g.group_count * g.state_size + g.inner_size;
        const m: Model = .{
            .arena = arena,
            .card = card,
            .refs = refs,
            .d = card.embedding_length,
            .streams = q.streams,
            .rank = q.mix_rank,
            .eps = card.rms_norm_eps,
            .gdn_state = try arena.alloc([]f64, n),
            .gdn_hist = try arena.alloc([]f64, n),
            .len = len,
            .index_on = len > bound,
            .keys = try arena.alloc([]f64, n * len),
            .values = try arena.alloc([]f64, n * len),
            .index_keys = try arena.alloc([]f64, n * len),
            .group_keys = try arena.alloc([]f64, n * len),
            .history = .{ q.engram.eos_id, q.engram.eos_id },
            .engram_inputs = try arena.alloc([]f64, len),
        };
        for (m.gdn_state, m.gdn_hist) |*s, *h| {
            s.* = try zeros(arena, g.time_step_rank * g.state_size * g.state_size);
            h.* = try zeros(arena, (g.conv_kernel - 1) * conv_dim);
        }

        return m;
    }

    /// The values of tensor `name` as f64.
    fn tensor(self: *const Model, name: []const u8) ![]const f64 {
        const t = tensor_lookup.find(self.refs, name).?;
        return decode(self.arena, t.*);
    }

    fn layerTensor(self: *const Model, role: weights_mod.Role, layer: u32) ![]const f64 {
        var buf: [tensor_lookup.role_name_bytes_max]u8 = undefined;
        return self.tensor(weights_mod.roleName(&buf, role, layer));
    }

    /// One token at `pos`: the residual state after each layer and the logits.
    fn forward(self: *Model, token: u32, pos: usize, states: [][]f64) ![]f64 {
        const d = self.d;
        const embed = try self.tensor(loader.embed_tensor);
        const h = try self.arena.alloc(f64, self.streams * d);
        for (0..self.streams) |s| {
            @memcpy(h[s * d ..][0..d], embed[token * d ..][0..d]);
        }

        const q = self.card.qwen4.?;
        var layer: u32 = 0;
        while (layer < self.card.n_layers) : (layer += 1) {
            if (q.engram.layers.isSet(layer)) {
                try self.engram(h, token, pos, layer);
            }

            var mix = try self.streamMix(h, .attn, layer);
            const a = if (q.isAttention(layer))
                try self.attention(mix.u, pos, layer)
            else
                try self.gdn(mix.u, layer);
            writeBack(h, a, mix.w);

            mix = try self.streamMix(h, .ffn, layer);
            writeBack(h, try self.moe(mix.u, layer), mix.w);
            states[layer] = try self.arena.dupe(f64, h);
        }

        // The output mix: the prologue with no inject, then the head.
        const u = try self.mixOf(
            h,
            try self.tensor(weights_mod.output_mix_norm_tensor),
            try self.tensor(weights_mod.output_mix_down_tensor),
            try self.tensor(weights_mod.output_mix_up_tensor),
            false,
        );
        return matVec(self.arena, try self.tensor(loader.head_tensor), u.u, self.card.vocab_size);
    }

    const Mix = struct { u: []f64, w: []f64 };

    fn streamMix(self: *const Model, h: []const f64, unit: enum { attn, ffn }, layer: u32) !Mix {
        const roles: [3]weights_mod.Role = switch (unit) {
            .attn => .{ .hc_attn_norm, .hc_attn_down_inject, .hc_attn_up },
            .ffn => .{ .hc_ffn_norm, .hc_ffn_down_inject, .hc_ffn_up },
        };
        return self.mixOf(
            h,
            try self.layerTensor(roles[0], layer),
            try self.layerTensor(roles[1], layer),
            try self.layerTensor(roles[2], layer),
            true,
        );
    }

    /// Steps 2 to 7 of the gated residual.
    fn mixOf(
        self: *const Model,
        h: []const f64,
        norm: []const f64,
        down: []const f64,
        up: []const f64,
        inject: bool,
    ) !Mix {
        const d = self.d;
        const sc: f64 = @floatFromInt(self.streams);
        const hn = try self.arena.alloc(f64, h.len);
        for (0..self.streams) |s| {
            rms(h[s * d ..][0..d], norm[s * d ..][0..d], self.eps, hn[s * d ..][0..d]);
        }

        const n_down = self.rank + if (inject) self.streams else 0;
        const p = try matVec(self.arena, down, hn, n_down);
        const r = try self.arena.alloc(f64, self.rank);
        for (r, p[0..self.rank]) |*x, v| {
            x.* = silu(v / sc);
        }

        const g = try matVec(self.arena, up, r, h.len);
        const u = try self.arena.alloc(f64, d);
        for (u, 0..) |*x, j| {
            var sum: f64 = 0;
            for (0..self.streams) |s| {
                sum += sigmoid(g[s * d + j]) * hn[s * d + j];
            }

            x.* = sum / sc;
        }

        const w = try self.arena.alloc(f64, self.streams);
        for (w, 0..) |*x, s| {
            x.* = if (inject) 2 * sigmoid(p[self.rank + s] / sc) else 0;
        }

        return .{ .u = u, .w = w };
    }

    /// The GDN token mixer, with the sigmoid output gate and the tiled value heads.
    fn gdn(self: *Model, u: []const f64, layer: u32) ![]f64 {
        const g = self.card.gdn.?;
        const n_k = g.group_count;
        const n_v = g.time_step_rank;
        const dd = g.state_size;
        const key = n_k * dd;
        const value = n_v * dd;
        const conv_dim = 2 * key + value;
        const kernel = g.conv_kernel;

        const qkv_gate = try self.layerTensor(.attn_qkv_gate, layer);
        const proj = try matVec(self.arena, qkv_gate, u, conv_dim + value);
        const ba = try matVec(self.arena, try self.layerTensor(.ssm_beta_alpha, layer), u, 2 * n_v);
        const conv_w = try self.layerTensor(.ssm_conv1d, layer);
        const ssm_a = try self.layerTensor(.ssm_a, layer);
        const dt_bias = try self.layerTensor(.ssm_dt_bias, layer);
        const ssm_norm = try self.layerTensor(.ssm_norm, layer);

        // The causal conv over the history and the current input, then SiLU.
        const hist = self.gdn_hist[layer];
        const x = try self.arena.alloc(f64, conv_dim);
        for (x, 0..) |*out, c| {
            var acc: f64 = 0;
            for (0..kernel - 1) |t| {
                acc += conv_w[c * kernel + t] * hist[t * conv_dim + c];
            }

            acc += conv_w[c * kernel + kernel - 1] * proj[c];
            out.* = silu(acc);
        }

        for (0..kernel - 2) |t| {
            @memcpy(hist[t * conv_dim ..][0..conv_dim], hist[(t + 1) * conv_dim ..][0..conv_dim]);
        }
        @memcpy(hist[(kernel - 2) * conv_dim ..][0..conv_dim], proj[0..conv_dim]);

        // The L2 norm of q and k per key head, and the scale of q.
        const qs = x[0..key];
        const ks = x[key .. 2 * key];
        const vs = x[2 * key .. 2 * key + value];
        for (0..n_k) |h| {
            l2(qs[h * dd ..][0..dd]);
            l2(ks[h * dd ..][0..dd]);
            for (qs[h * dd ..][0..dd]) |*v| {
                v.* /= @sqrt(@as(f64, @floatFromInt(dd)));
            }
        }

        const o = try self.arena.alloc(f64, value);
        const kv = try self.arena.alloc(f64, dd);
        for (0..n_v) |j| {
            const kh = j % n_k;
            const k_h = ks[kh * dd ..][0..dd];
            const q_h = qs[kh * dd ..][0..dd];
            const v_j = vs[j * dd ..][0..dd];
            const decay = ssm_a[j] * softplus(ba[n_v + j] + dt_bias[j]);
            const beta = sigmoid(ba[j]);
            const s = self.gdn_state[layer][j * dd * dd ..][0 .. dd * dd];
            for (s) |*v| {
                v.* *= @exp(decay);
            }

            for (kv, 0..) |*out, c| {
                var sum: f64 = 0;
                for (0..dd) |i| {
                    sum += s[i * dd + c] * k_h[i];
                }
                out.* = sum;
            }

            for (0..dd) |c| {
                const delta = (v_j[c] - kv[c]) * beta;
                for (0..dd) |i| {
                    s[i * dd + c] += k_h[i] * delta;
                }
            }

            const o_j = o[j * dd ..][0..dd];
            for (o_j, 0..) |*out, c| {
                var sum: f64 = 0;
                for (0..dd) |i| {
                    sum += s[i * dd + c] * q_h[i];
                }
                out.* = sum;
            }

            var ss: f64 = 0;
            for (o_j) |v| {
                ss += v * v;
            }
            const r = 1 / @sqrt(ss / @as(f64, @floatFromInt(dd)) + self.eps);
            const z = proj[conv_dim + j * dd ..][0..dd];
            for (o_j, 0..) |*v, c| {
                v.* = v.* * r * ssm_norm[c] * sigmoid(z[c]);
            }
        }

        return matVec(self.arena, try self.layerTensor(.ssm_out, layer), o, self.d);
    }

    /// The dense gated attention with QK norms, partial RoPE, and the sigmoid gate.
    fn attention(self: *Model, u: []const f64, pos: usize, layer: u32) ![]f64 {
        const c = self.card;
        const hd = c.head_dim;
        const n_h = c.n_heads;
        const n_kv = c.n_kv_heads;
        const rd = c.rope_dim_count;
        const qg = try matVec(self.arena, try self.layerTensor(.attn_q, layer), u, 2 * n_h * hd);
        const k = try matVec(self.arena, try self.layerTensor(.attn_k, layer), u, n_kv * hd);
        const v = try matVec(self.arena, try self.layerTensor(.attn_v, layer), u, n_kv * hd);
        const q_norm = try self.layerTensor(.attn_q_norm, layer);
        const k_norm = try self.layerTensor(.attn_k_norm, layer);

        const q = try self.arena.alloc(f64, n_h * hd);
        for (0..n_h) |h| {
            rms(qg[h * 2 * hd ..][0..hd], q_norm, self.eps, q[h * hd ..][0..hd]);
            rope(q[h * hd ..][0..hd], rd, c.rope_freq_base, pos);
        }

        const kn = try self.arena.alloc(f64, n_kv * hd);
        for (0..n_kv) |g| {
            rms(k[g * hd ..][0..hd], k_norm, self.eps, kn[g * hd ..][0..hd]);
            rope(kn[g * hd ..][0..hd], rd, c.rope_freq_base, pos);
        }

        self.keys[layer * self.len + pos] = kn;
        self.values[layer * self.len + pos] = v;
        const positions = try self.selection(u, pos, layer);

        const o = try self.arena.alloc(f64, n_h * hd);
        const scores = try self.arena.alloc(f64, positions.len);
        for (0..n_h) |h| {
            const g = h / (n_h / n_kv);
            const q_h = q[h * hd ..][0..hd];
            var max: f64 = -std.math.inf(f64);
            for (scores, positions) |*s, tau| {
                const k_t = self.keys[layer * self.len + tau][g * hd ..][0..hd];
                var sum: f64 = 0;
                for (q_h, k_t) |a, b| {
                    sum += a * b;
                }
                s.* = sum / @sqrt(@as(f64, @floatFromInt(hd)));
                max = @max(max, s.*);
            }

            var total: f64 = 0;
            for (scores) |*s| {
                s.* = @exp(s.* - max);
                total += s.*;
            }

            const o_h = o[h * hd ..][0..hd];
            @memset(o_h, 0);
            for (scores, positions) |s, tau| {
                const v_t = self.values[layer * self.len + tau][g * hd ..][0..hd];
                for (o_h, v_t) |*out, x| {
                    out.* += s / total * x;
                }
            }

            const z = qg[h * 2 * hd + hd ..][0..hd];
            for (o_h, z) |*out, x| {
                out.* *= sigmoid(x);
            }
        }

        return matVec(self.arena, try self.layerTensor(.attn_output, layer), o, self.d);
    }

    /// The index key of the row, the key of a group that it closes, and the positions that the
    /// row attends to: every position up to the dense bound, else the picked groups in ascending
    /// order and the open group. The picks follow the score, then the lower group on a tie.
    fn selection(self: *Model, u: []const f64, pos: usize, layer: u32) ![]usize {
        const c = self.card;
        const ix = c.qwen4.?.indexer;
        const group = ix.group;
        const kw = ix.key_width;
        const count = pos + 1;
        if (self.index_on) {
            const k_proj = try self.layerTensor(.indexer_k_proj, layer);
            self.index_keys[layer * self.len + pos] = try matVec(self.arena, k_proj, u, kw);
            if (count % group == 0) {
                const g = pos / group;
                const mean = try zeros(self.arena, kw);
                for (0..group) |i| {
                    for (mean, self.index_keys[layer * self.len + group * g + i]) |*m, x| {
                        m.* += x / @as(f64, @floatFromInt(group));
                    }
                }

                const key = try self.arena.alloc(f64, kw);
                rms(mean, try self.layerTensor(.indexer_k_norm, layer), self.eps, key);
                rope(key, c.rope_dim_count, c.rope_freq_base, group * g);
                self.group_keys[layer * self.len + g] = key;
            }
        }

        const out = try self.arena.alloc(usize, count);
        if (count <= ix.budget + group - 1) {
            for (out, 0..) |*p, i| {
                p.* = i;
            }
            return out;
        }

        // The index query: the norm and the RoPE of each head.
        assert(self.index_on);
        const heads = ix.heads;
        const q_proj = try self.layerTensor(.indexer_q_proj, layer);
        const raw = try matVec(self.arena, q_proj, u, heads * kw);
        const q_norm = try self.layerTensor(.indexer_q_norm, layer);
        const iq = try self.arena.alloc(f64, heads * kw);
        for (0..heads) |h| {
            rms(raw[h * kw ..][0..kw], q_norm, self.eps, iq[h * kw ..][0..kw]);
            rope(iq[h * kw ..][0..kw], c.rope_dim_count, c.rope_freq_base, pos);
        }

        // The score of each complete group, and the rank order.
        const n = count / group;
        const scores = try self.arena.alloc(f64, n);
        const order = try self.arena.alloc(usize, n);
        for (scores, order, 0..) |*sc, *o, g| {
            o.* = g;
            sc.* = 0;
            const key = self.group_keys[layer * self.len + g];
            for (0..heads) |h| {
                var dot: f64 = 0;
                for (iq[h * kw ..][0..kw], key) |a, b| {
                    dot += a * b;
                }
                sc.* += @max(dot, 0);
            }
        }

        std.sort.pdq(usize, order, scores, rankBefore);
        const picked = @min(n, ix.budget / group);
        if (picked < n) {
            const last = scores[order[picked - 1]];
            const next = scores[order[picked]];
            const tie_at_zero = last == 0 and next == 0;
            try testing.expect(tie_at_zero or last - next > group_margin * last);
        }

        std.sort.pdq(usize, order[0..picked], {}, std.sort.asc(usize));
        var len: usize = 0;
        for (order[0..picked]) |g| {
            for (0..group) |i| {
                out[len] = group * g + i;
                len += 1;
            }
        }
        for (group * n..count) |p| {
            out[len] = p;
            len += 1;
        }

        return out[0..len];
    }

    /// The MoE: softmax routing, top-k by probability with the lower id first on a tie, the
    /// renormalized weights, the experts, and the gated shared expert.
    fn moe(self: *const Model, u: []const f64, layer: u32) ![]f64 {
        const m = self.card.moe.?;
        const d = self.d;
        const router = try self.layerTensor(.ffn_gate_inp, layer);
        const logits = try matVec(self.arena, router, u, m.experts);
        var max: f64 = -std.math.inf(f64);
        for (logits) |z| {
            max = @max(max, z);
        }
        var total: f64 = 0;
        for (logits) |*z| {
            z.* = @exp(z.* - max);
            total += z.*;
        }
        for (logits) |*z| {
            z.* /= total;
        }

        // The picks in rank order.
        const picked = try self.arena.alloc(bool, m.experts);
        @memset(picked, false);
        const ids = try self.arena.alloc(usize, m.experts_used);
        for (ids) |*id| {
            var best: ?usize = null;
            for (logits, 0..) |p, e| {
                if (picked[e]) {
                    continue;
                }
                if (best == null or p > logits[best.?]) {
                    best = e;
                }
            }
            id.* = best.?;
            picked[best.?] = true;
        }

        var next: f64 = 0;
        for (logits, picked) |p, was| {
            if (!was) {
                next = @max(next, p);
            }
        }
        try testing.expect(logits[ids[ids.len - 1]] - next > pick_margin);

        var sum: f64 = 0;
        for (ids) |e| {
            sum += logits[e];
        }

        const gate = try self.layerTensor(.ffn_gate_exps, layer);
        const up = try self.layerTensor(.ffn_up_exps, layer);
        const down = try self.layerTensor(.ffn_down_exps, layer);
        const f = m.expert_ffn;
        const out = try zeros(self.arena, d);
        for (ids) |e| {
            const y = try self.ffn(
                u,
                gate[e * d * f ..][0 .. d * f],
                up[e * d * f ..][0 .. d * f],
                down[e * f * d ..][0 .. f * d],
                f,
            );
            for (out, y) |*o, x| {
                o.* += logits[e] / sum * x;
            }
        }

        const shared = try self.ffn(
            u,
            try self.layerTensor(.ffn_gate_shexp, layer),
            try self.layerTensor(.ffn_up_shexp, layer),
            try self.layerTensor(.ffn_down_shexp, layer),
            m.shared_ffn,
        );
        const shared_gate = try self.layerTensor(.ffn_gate_inp_shexp, layer);
        var g: f64 = 0;
        for (shared_gate, u) |a, b| {
            g += a * b;
        }
        for (out, shared) |*o, y| {
            o.* += sigmoid(g) * y;
        }
        return out;
    }

    fn ffn(
        self: *const Model,
        u: []const f64,
        gate: []const f64,
        up: []const f64,
        down: []const f64,
        f: usize,
    ) ![]f64 {
        const a = try matVec(self.arena, gate, u, f);
        const b = try matVec(self.arena, up, u, f);
        for (a, b) |*x, y| {
            x.* = silu(x.*) * y;
        }
        return matVec(self.arena, down, a, self.d);
    }

    /// The engram of one position: the n-grams, the hash, the entries, the gate, the dilated conv
    /// over the normed inputs of the earlier positions, and the add to every stream.
    fn engram(self: *Model, h: []f64, token: u32, pos: usize, layer: u32) !void {
        const e = self.card.qwen4.?.engram;
        const d = self.d;
        const sd = h.len;
        const eos = e.eos_id;

        const s1 = self.history[1];
        const s2 = if (s1 == eos) eos else self.history[0];
        const grams = [_]u32{ token, s1, s2 };
        self.history = .{ self.history[1], token };

        const table = tensor_lookup.find(self.refs, weights_mod.engram_table_tensor).?;
        const all = try decode(self.arena, table.*);
        const width = e.entry_width;
        const entries = try self.arena.alloc(f64, e.heads() * width);
        for (2..e.ngram_size + 1) |g| {
            var mixed: i64 = 0;
            for (0..g) |j| {
                mixed ^= @as(i64, grams[j]) *% @as(i64, @intCast(e.multipliers[j]));
            }

            for (0..e.heads_per_ngram) |hh| {
                const k = (g - 2) * e.heads_per_ngram + hh;
                const size: i64 = @intCast(e.head_rows[k]);
                const offset: i64 = @intCast(e.head_offsets[k]);
                const index: usize = @intCast(offset + @mod(mixed, size));
                @memcpy(entries[k * width ..][0..width], all[index * width ..][0..width]);
            }
        }

        const key = try matVec(self.arena, try self.layerTensor(.ple_key, layer), entries, sd);
        const value = try matVec(self.arena, try self.layerTensor(.ple_value, layer), entries, d);
        const norm_key = try self.layerTensor(.ple_norm_key, layer);
        const norm_query = try self.layerTensor(.ple_norm_query, layer);
        const norm_conv = try self.layerTensor(.ple_norm_conv, layer);
        const gated = try self.arena.alloc(f64, sd);
        const normed = try self.arena.alloc(f64, sd);
        const kn = try self.arena.alloc(f64, d);
        const qn = try self.arena.alloc(f64, d);
        for (0..self.streams) |s| {
            rms(key[s * d ..][0..d], norm_key[s * d ..][0..d], self.eps, kn);
            rms(h[s * d ..][0..d], norm_query[s * d ..][0..d], self.eps, qn);
            var dot: f64 = 0;
            for (kn, qn) |a, b| {
                dot += a * b;
            }
            const g0 = dot / @sqrt(@as(f64, @floatFromInt(d)));
            const g1 = std.math.sign(g0) * @sqrt(@max(@abs(g0), 1e-6));
            for (gated[s * d ..][0..d], value) |*o, v| {
                o.* = sigmoid(g1) * v;
            }
            rms(gated[s * d ..][0..d], norm_conv[s * d ..][0..d], self.eps, normed[s * d ..][0..d]);
        }

        self.engram_inputs[pos] = normed;
        const conv_w = try self.layerTensor(.ple_conv1d, layer);
        const kernel = e.conv_kernel;
        const dil = e.convDilation();
        for (h, 0..) |*out, i| {
            var c: f64 = 0;
            for (0..kernel) |k| {
                const back = dil * (kernel - 1 - k);
                if (back > pos) {
                    continue;
                }
                c += conv_w[i * kernel + k] * self.engram_inputs[pos - back][i];
            }

            out.* += gated[i] + silu(c);
        }
    }
};

// -- helpers ----------------------------------------------------------------

fn writeBack(h: []f64, a: []const f64, w: []const f64) void {
    const d = a.len;
    for (w, 0..) |ws, s| {
        for (h[s * d ..][0..d], a) |*x, y| {
            x.* += y * ws;
        }
    }
}

/// Group a comes before group b at a higher score, or at an equal score and a lower group.
fn rankBefore(scores: []const f64, a: usize, b: usize) bool {
    if (scores[a] != scores[b]) return scores[a] > scores[b];
    return a < b;
}

/// `y[o] = sum_i W[o * in + i] x[i]`: the file lists the input dim first.
fn matVec(arena: Allocator, w: []const f64, x: []const f64, outs: usize) ![]f64 {
    assert(w.len == outs * x.len);
    const y = try arena.alloc(f64, outs);
    for (y, 0..) |*out, o| {
        var sum: f64 = 0;
        for (w[o * x.len ..][0..x.len], x) |a, b| {
            sum += a * b;
        }
        out.* = sum;
    }

    return y;
}

fn rms(x: []const f64, w: []const f64, eps: f64, out: []f64) void {
    var ss: f64 = 0;
    for (x) |v| {
        ss += v * v;
    }
    const r = 1 / @sqrt(ss / @as(f64, @floatFromInt(x.len)) + eps);
    for (out, x, w) |*o, v, g| {
        o.* = v * r * g;
    }
}

fn l2(x: []f64) void {
    var ss: f64 = 0;
    for (x) |v| {
        ss += v * v;
    }
    const r = 1 / @sqrt(ss + 1e-6);
    for (x) |*v| {
        v.* *= r;
    }
}

/// Half-split RoPE of the first `rd` lanes of one head at position `pos`.
fn rope(x: []f64, rd: usize, base: f64, pos: usize) void {
    const half = rd / 2;
    for (0..half) |i| {
        const exponent = -2 * @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(rd));
        const theta = std.math.pow(f64, base, exponent);
        const angle = @as(f64, @floatFromInt(pos)) * theta;
        const a = x[i];
        const b = x[i + half];
        x[i] = a * @cos(angle) - b * @sin(angle);
        x[i + half] = a * @sin(angle) + b * @cos(angle);
    }
}

fn sigmoid(x: f64) f64 {
    return 1 / (1 + @exp(-x));
}

fn silu(x: f64) f64 {
    return x * sigmoid(x);
}

fn softplus(x: f64) f64 {
    return @log(1 + @exp(x));
}

fn zeros(arena: Allocator, n: usize) ![]f64 {
    const out = try arena.alloc(f64, n);
    @memset(out, 0);
    return out;
}

/// The values of `t` as f64, through the format decoder of its dtype.
fn decode(arena: Allocator, t: Tensor) ![]f64 {
    const n = t.numel();
    const out = try arena.alloc(f64, n);
    switch (t.dtype) {
        .f32 => for (out, tensor_lookup.fp32View(t)) |*o, v| {
            o.* = v;
        },
        .bf16 => for (out, 0..) |*o, i| {
            const bits = std.mem.readInt(u16, t.data[2 * i ..][0..2], .little);
            o.* = @as(f32, @bitCast(@as(u32, bits) << 16));
        },
        .f16 => for (out, 0..) |*o, i| {
            o.* = @as(f16, @bitCast(std.mem.readInt(u16, t.data[2 * i ..][0..2], .little)));
        },
        .q8_0, .iq4_nl => {
            const values = try arena.alloc(f32, n);
            if (t.dtype == .q8_0) {
                naive.dequantQ80(t.data, values);
            } else {
                naive.dequantIq4Nl(t.data, values);
            }

            for (out, values) |*o, v| {
                o.* = v;
            }
        },
        else => unreachable, // The tiny file holds the five types above.
    }

    return out;
}

/// Each entry of `got` lies within `tolerance` of the largest value of `want`.
fn expectClose(want: []const f64, got: []const f32) !void {
    try testing.expectEqual(want.len, got.len);
    var scale: f64 = 0;
    for (want) |v| {
        scale = @max(scale, @abs(v));
    }
    try testing.expect(scale > 0);
    for (want, got) |a, b| {
        if (@abs(a - b) > tolerance * scale) return error.TestExpectedApproxEqRel;
    }
}

// -- tests ------------------------------------------------------------------

/// The runner and the definition over `sequence` in a window of its length, one step a token:
/// the residual state of every layer and the logits of every position.
fn expectDefinition(options: test_gguf.Qwen4Options, sequence: []const u32) !void {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const built = try test_gguf.buildQwen4(arena, options);
    const parsed = try parser.parse(arena, built[0].bytes);
    const card = try loader.cardFromParsed(parsed, "qwen4.gguf", .debug);
    const refs = try loader.bindTensors(arena, parsed, built[0].bytes, "qwen4.gguf", .debug);
    const loaded: loader.Loaded = .{
        .shards = &.{},
        .parsed = parsed,
        .card = card,
        .tensors = refs,
    };

    // The runner over the tokens, one step each, with a probe that keeps the values.
    var pool: Pool = undefined;
    try pool.init(testing.io, 1, 0);
    defer pool.deinit();
    const len: u32 = @intCast(sequence.len);
    var runner: Qwen4Runner = try .init(arena, &loaded, .{
        .plan = kv_budget.pinned(1, len),
        .max_rows = 1,
        .pool = &pool,
        .policy = .{},
        .kv_dtype = .f32,
    });
    var captured: Captured = .{ .arena = arena, .map = .init(arena) };
    for (sequence, 0..) |token, pos| {
        const at: u32 = @intCast(pos);
        const row: StepRow = .{ .slot = 0, .token = token, .pos = at, .want_logits = true };
        try runner.stepBatchProbed(&.{row}, CaptureProbe{ .into = &captured });
    }

    // The definition over the same tokens.
    var model: Model = try .init(arena, card, refs, sequence.len);
    try testing.expectEqual(runner.index_on, model.index_on);
    for (sequence, 0..) |token, pos| {
        const states = try arena.alloc([]f64, card.n_layers);
        const logits = try model.forward(token, pos, states);
        const p: u32 = @intCast(pos);
        for (states, 0..) |want, layer| {
            const key: Captured.Key = .{ .pos = p, .layer = @intCast(layer), .cp = .ffn_residual };
            const got = captured.map.get(key).?;
            try expectClose(want, got);
        }

        try expectClose(logits, captured.map.get(.{ .pos = p, .layer = 999, .cp = .logits }).?);
    }
}

/// The tokens of the checks past the dense bound.
fn longSequence() [long_len]u32 {
    var out: [long_len]u32 = undefined;
    for (&out, 0..) |*token, i| {
        token.* = @intCast((i * 3 + 1 + i / 5) % test_gguf.tokens.len);
    }

    return out;
}

test "Qwen4Runner: every layer and the logits of two tokens match the f64 definition" {
    try expectDefinition(.{ .shards = 1 }, &tokens);
}

test "Qwen4Runner: past the dense bound, every layer and the logits match the f64 definition" {
    const sequence = longSequence();
    try expectDefinition(.{ .shards = 1 }, &sequence);
}

test "Qwen4Runner: past the dense bound with tied scores, the lower groups win as defined" {
    const sequence = longSequence();
    try expectDefinition(.{ .shards = 1, .index_keys_zero = true }, &sequence);
}
