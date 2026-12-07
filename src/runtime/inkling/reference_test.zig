//! An f64 reference forward of the tiny Inkling-2 file, and the test that holds the logits of
//! `InklingRunner` inside a stated bound of it.
//!
//! Independence. The reference follows the forward graph of the model, not the runner. It walks
//! the layers with one push list of block values, a copy of the prelude list at each lap start,
//! and the messages of a lap from the bank of the lap before. It keeps a KV list and a conv
//! history for each cache slot. The slot of a prelude or coda layer, and of a core layer in lap 0,
//! is the layer. The slot of a core layer in lap P >= 1 is `n_layers + (P - 1) * core + (layer -
//! start)`. It reads each weight by its name in the file, decodes it once to f64, and computes
//! every sum in f64. It shares only the block decoders of the quant formats with the runner.
//!
//! Bound. A CPU backend multiplies f32 inputs by the decoded weights. Each f32 sum of n terms, in
//! any order of the adds, adds at most n u of relative error, with u = 2^-24. The norms, the
//! clips, and the mixes rescale their inputs, so the relative errors of a path add. The bound sums
//! the dot lengths of the longest path through the visits and the head, and takes four times that
//! sum in u of the largest logit. The selection of the experts is discrete. A near tie of two
//! expert scores can give the runner another expert set, and then the logits leave the bound. So a
//! near tie can fail the test, and it cannot pass a wrong runner.

const std = @import("std");
const dtype = @import("../../core/dtype.zig");
const kv_budget = @import("../../core/kv_budget.zig");
const loader = @import("../../io/gguf/loader.zig");
const parser = @import("../../io/gguf/parser.zig");
const naive = @import("../../ops/naive.zig");
const linear_dispatch = @import("../linear_dispatch.zig");
const Pool = @import("../pool.zig").Pool;
const test_gguf = @import("../testing/test_gguf.zig");
const InklingRunner = @import("runner.zig").InklingRunner;

const Allocator = std.mem.Allocator;
const assert = std.debug.assert;
const testing = std.testing;

// -- constants --------------------------------------------------------------

/// The tokens of the test: past the window of 8, the relative extent of 6, and the log scale
/// floor of 4, so the clamp, the pad entry, and the log scale all act.
const sequence = [_]u32{ 2, 5, 1, 7, 0, 3, 6, 4, 4, 1, 7, 2, 5, 0, 6, 3, 1, 1, 7, 4 };

const vocab = test_gguf.tokens.len;

/// The mix and the controller norms take this eps, not the eps of the card.
const mix_eps: f64 = 1e-6;

/// The conv streams of a cache slot: the K and V projections, the attention output, the MoE output.
const stream_count = 4;

/// The inputs of a conv tap before the current one.
const lags = 3;

/// The runner of the test has a window of 40 positions.
const test_window: u32 = 40;

// -- types ------------------------------------------------------------------

/// The state of one cache slot: the K and V rows of each position, and the conv history of each
/// stream, oldest first.
const Slot = struct {
    keys: std.ArrayList([]const f64) = .empty,
    values: std.ArrayList([]const f64) = .empty,
    history: [stream_count][lags][]f64,
};

/// The four messages of a looped layer: Q, K, V, FFN.
const Messages = [4][]const f64;

const Reference = struct {
    arena: Allocator,
    card: loader.ModelCard,
    k: loader.InklingParams,
    tensors: []const loader.TensorRef,
    decoded: std.StringHashMapUnmanaged([]const f64) = .empty,
    slots: []Slot,

    fn init(arena: Allocator, loaded: *const loader.Loaded) !Reference {
        const card = loaded.card;
        const k = card.inkling.?;
        const core = k.loop.stop - k.loop.start;
        const n_slots = card.n_layers + (k.loop.laps - 1) * core;
        const kv = card.n_kv_heads * card.head_dim;
        const widths = [stream_count]u32{ kv, kv, card.embedding_length, card.embedding_length };
        const slots = try arena.alloc(Slot, n_slots);
        for (slots) |*slot| {
            slot.* = .{ .history = undefined };
            for (&slot.history, widths) |*stream, width| {
                for (stream) |*column| {
                    column.* = try arena.alloc(f64, width);
                    @memset(column.*, 0);
                }
            }
        }

        return .{ .arena = arena, .card = card, .k = k, .tensors = loaded.tensors, .slots = slots };
    }

    /// The f64 values of the tensor `name`, decoded on the first read.
    fn weight(self: *Reference, name: []const u8) ![]const f64 {
        if (self.decoded.get(name)) |values| return values;

        const t = for (self.tensors) |r| {
            if (std.mem.eql(u8, r.name, name)) break r.tensor;
        } else return error.MissingTensor;
        const numel = t.numel();
        const bytes = t.data[0..dtype.bytesForNumel(t.dtype, numel)];
        const wide = try self.arena.alloc(f32, numel);
        switch (t.dtype) {
            .f32 => @memcpy(wide, std.mem.bytesAsSlice(f32, bytes)),
            .q8_0 => naive.dequantQ80(bytes, wide),
            .q2_0 => naive.dequantQ20(bytes, wide),
            .q4_k => naive.dequantQ4K(bytes, wide),
            .q6_k => naive.dequantQ6K(bytes, wide),
            .iq2_xxs => naive.dequantIq2Xxs(bytes, wide),
            .iq4_nl => naive.dequantIq4Nl(bytes, wide),
            else => return error.UnsupportedWeightDtype,
        }

        const values = try self.arena.alloc(f64, numel);
        for (values, wide) |*v, w| {
            v.* = w;
        }

        try self.decoded.put(self.arena, try self.arena.dupe(u8, name), values);
        return values;
    }

    fn layerWeight(self: *Reference, ip: u32, comptime role: []const u8) ![]const f64 {
        var buf: [64]u8 = undefined;
        const name = try std.fmt.bufPrint(&buf, "blk.{d}." ++ role, .{ip});
        return self.weight(name);
    }

    fn hasLayerWeight(self: *Reference, ip: u32, comptime role: []const u8) bool {
        var buf: [64]u8 = undefined;
        const name = std.fmt.bufPrint(&buf, "blk.{d}." ++ role, .{ip}) catch unreachable;
        for (self.tensors) |r| {
            if (std.mem.eql(u8, r.name, name)) return true;
        }

        return false;
    }

    fn vec(self: *Reference, n: usize) ![]f64 {
        return self.arena.alloc(f64, n);
    }

    /// The logits of `token` at position `p`, after every earlier position ran.
    fn forward(self: *Reference, token: u32, p: u32, logits: []f64) !void {
        const c = self.card;
        const d = c.embedding_length;
        const l = self.k.loop;
        assert(logits.len == c.vocab_size);

        const table = try self.weight(loader.embed_tensor);
        const h0 = try self.vec(d);
        const embd_norm = try self.weight("token_embd_norm.weight");
        rmsw(table[token * d ..][0..d], embd_norm, c.rms_norm_eps, h0);

        var blocks: std.ArrayList([]const f64) = .empty;
        var cur: []const f64 = h0;
        var il: u32 = 0;
        while (il < l.start) : (il += 1) {
            cur = try self.layer(il, il, p, cur, &blocks, null);
        }

        const prelude = cur;
        const prelude_blocks = try self.arena.dupe([]const f64, blocks.items);
        const core = l.stop - l.start;
        var pass: u32 = 0;
        while (pass < l.laps) : (pass += 1) {
            var bank: []const []const f64 = &.{};
            var bank_out: []const f64 = &.{};
            if (pass > 0) {
                bank = try self.arena.dupe([]const f64, blocks.items[prelude_blocks.len + 1 ..]);
                bank_out = cur;
                cur = prelude;
                blocks.clearRetainingCapacity();
                try blocks.appendSlice(self.arena, prelude_blocks);
            }

            var ip = l.start;
            while (ip < l.stop) : (ip += 1) {
                if (pass == 0) {
                    cur = try self.layer(ip, ip, p, cur, &blocks, null);
                    continue;
                }

                const slot = c.n_layers + (pass - 1) * core + (ip - l.start);
                var msgs: Messages = undefined;
                var outs: [4][]f64 = undefined;
                for (&outs, &msgs) |*o, *m| {
                    o.* = try self.vec(d);
                    m.* = o.*;
                }

                const query = try self.layerWeight(ip, "loop_msg_query.weight");
                try self.mix(bank, bank_out, query, &outs);
                cur = try self.layer(slot, ip, p, cur, &blocks, &msgs);
            }
        }

        il = l.stop;
        while (il < c.n_layers) : (il += 1) {
            cur = try self.layer(il, il, p, cur, &blocks, null);
        }

        // The output: mix, norm, the first `vocab_size` rows of the head, softcap.
        const mixed = try self.vec(d);
        try self.mix(blocks.items, cur, try self.weight("output_res_query.weight"), &.{mixed});
        const normed = try self.vec(d);
        rmsw(mixed, try self.weight("output_norm.weight"), c.rms_norm_eps, normed);
        matvec(try self.weight(loader.head_tensor), normed, logits);
        const cap: f64 = self.k.softcap;
        for (logits) |*x| {
            x.* = cap * std.math.tanh(x.* / cap);
        }
    }

    /// One layer on cache slot `il` with the weights of layer `ip`.
    fn layer(
        self: *Reference,
        il: u32,
        ip: u32,
        p: u32,
        cur: []const f64,
        blocks: *std.ArrayList([]const f64),
        msgs: ?*const Messages,
    ) ![]const f64 {
        const c = self.card;
        const k = self.k;
        const d = c.embedding_length;
        const hd = c.head_dim;
        const heads = c.n_heads;
        const kv_heads = c.n_kv_heads;
        const kv = kv_heads * hd;
        const rank = k.rel_rank;
        const global = k.isGlobal(ip);
        const eps = c.rms_norm_eps;
        const slot = &self.slots[il];

        // Attention inputs.
        const inp_sa = cur;
        var inputs = [3][]const f64{ cur, cur, cur };
        if (self.hasLayerWeight(ip, "attn_res_query.weight")) {
            const n_q: usize = if (global) 3 else 1;
            var outs: [3][]f64 = undefined;
            for (outs[0..n_q]) |*o| {
                o.* = try self.vec(d);
            }

            const query = try self.layerWeight(ip, "attn_res_query.weight");
            try self.mix(blocks.items, cur, query, outs[0..n_q]);
            for (&inputs, 0..) |*in, j| {
                in.* = outs[if (global) j else 0];
            }
        }

        if (msgs) |m| {
            const roles = .{ "q", "k", "v" };
            inline for (0..3) |j| {
                inputs[j] = try self.control(ip, roles[j], inputs[j], m[j]);
            }
        }

        var x: [3][]f64 = undefined;
        for (&x) |*v| {
            v.* = try self.vec(d);
        }

        if (!global and msgs != null) {
            const w = try self.layerWeight(ip, "attn_norm.weight");
            for (inputs, x) |in, out| {
                rmsw(in, w, eps, out);
            }
        } else if (!global) {
            rmsw(inputs[0], try self.layerWeight(ip, "attn_norm.weight"), eps, x[0]);
            @memcpy(x[1], x[0]);
            @memcpy(x[2], x[0]);
        } else {
            rmsw(inputs[0], try self.layerWeight(ip, "attn_q_inp_norm.weight"), eps, x[0]);
            rmsw(inputs[1], try self.layerWeight(ip, "attn_k_inp_norm.weight"), eps, x[1]);
            rmsw(inputs[2], try self.layerWeight(ip, "attn_v_inp_norm.weight"), eps, x[2]);
        }

        // Projections, convolutions, clips.
        const q = try self.vec(heads * hd);
        const kl = try self.vec(kv);
        const vl = try self.vec(kv);
        const r = try self.vec(heads * rank);
        matvec(try self.layerWeight(ip, "attn_q.weight"), x[0], q);
        matvec(try self.layerWeight(ip, "attn_k.weight"), x[1], kl);
        matvec(try self.layerWeight(ip, "attn_v.weight"), x[2], vl);
        matvec(try self.layerWeight(ip, "attn_rel.weight"), x[0], r);
        var dk: ?[]f64 = null;
        var dv: ?[]f64 = null;
        if (global) {
            dk = try self.vec(4 * kv_heads);
            dv = try self.vec(4 * kv_heads);
            matvec(try self.layerWeight(ip, "attn_k_conv_proj.weight"), x[1], dk.?);
            matvec(try self.layerWeight(ip, "attn_v_conv_proj.weight"), x[2], dv.?);
        }

        const key = try self.vec(kv);
        const value = try self.vec(kv);
        convolve(slot, 0, kl, try self.layerWeight(ip, "attn_k_conv.weight"), dk, key);
        convolve(slot, 1, vl, try self.layerWeight(ip, "attn_v_conv.weight"), dv, value);

        const q_scale = try self.layerWeight(ip, "attn_q_clip.weight");
        const r_scale = try self.layerWeight(ip, "attn_rel_clip.weight");
        for (0..heads) |h| {
            clip(q[h * hd ..][0..hd], q_scale[h * hd ..][0..hd], k.qk_clip);
            clip(r[h * rank ..][0..rank], r_scale[h * rank ..][0..rank], k.rel_clip);
        }

        for (0..kv_heads) |g| {
            clip(key[g * hd ..][0..hd], null, k.qk_clip);
            const v = value[g * hd ..][0..hd];
            const scale = 1.0 / @sqrt(meanSquare(v) + eps);
            for (v) |*e| {
                e.* *= scale;
            }
        }

        if (global) {
            const floor: f64 = @floatFromInt(k.log_scale_floor);
            const ratio = @as(f64, @floatFromInt(p + 1)) / floor;
            const tau = 1.0 + @as(f64, k.log_scale_alpha) * @log(@max(1.0, ratio));
            for (q) |*e| {
                e.* *= tau;
            }

            for (r) |*e| {
                e.* *= tau;
            }
        }

        const sinks = try self.vec(heads);
        matvec(try self.layerWeight(ip, "attn_sink_proj.weight"), x[0], sinks);

        // Store K and V at position p, then attend with the relative bias and the sink.
        assert(slot.keys.items.len == p);
        try slot.keys.append(self.arena, key);
        try slot.values.append(self.arena, value);
        const bias = try self.layerWeight(ip, "attn_rel_bias.weight");
        const extent: u32 = if (global) k.rel_extent else k.sliding_window;
        assert(bias.len == rank * extent);
        const o = try self.vec(heads * hd);
        @memset(o, 0);
        const scores = try self.vec(p + 1);
        const group = heads / kv_heads;
        const inv_sqrt_hd = 1.0 / @sqrt(@as(f64, @floatFromInt(hd)));
        for (0..heads) |h| {
            const g = h / group;
            const qh = q[h * hd ..][0..hd];
            const rh = r[h * rank ..][0..rank];
            var top: f64 = 0;
            for (scores, 0..) |*s, j| {
                const dist = p - @as(u32, @intCast(j));
                if (!global and dist >= k.sliding_window) {
                    s.* = -std.math.inf(f64);
                    continue;
                }

                var t: f64 = -sinks[h];
                if (dist < extent) {
                    t += dot(bias[dist * rank ..][0..rank], rh);
                }

                s.* = dot(qh, slot.keys.items[j][g * hd ..][0..hd]) * inv_sqrt_hd + t;
                top = @max(top, s.*);
            }

            var sum: f64 = @exp(-top);
            for (scores) |s| {
                sum += @exp(s - top);
            }

            const oh = o[h * hd ..][0..hd];
            for (scores, 0..) |s, j| {
                const a = @exp(s - top) / sum;
                for (oh, slot.values.items[j][g * hd ..][0..hd]) |*e, vv| {
                    e.* += a * vv;
                }
            }
        }

        const gate = try self.vec(heads * hd);
        matvec(try self.layerWeight(ip, "attn_gate.weight"), x[0], gate);
        for (o, gate) |*e, gv| {
            e.* *= sigmoid(gv);
        }

        const proj = try self.vec(d);
        matvec(try self.layerWeight(ip, "attn_output.weight"), o, proj);
        const attn = try self.vec(d);
        convolve(slot, 2, proj, try self.layerWeight(ip, "attn_post_conv.weight"), null, attn);

        // The block rule on the physical layer.
        const ffn_inp = try self.vec(d);
        if (ip % k.loop.block == 0) {
            try blocks.append(self.arena, inp_sa);
            @memcpy(ffn_inp, attn);
        } else {
            for (ffn_inp, inp_sa, attn) |*e, a, b| {
                e.* = a + b;
            }
        }

        // The FFN input: mix, message, norm.
        const mixed = try self.vec(d);
        const ffn_query = try self.layerWeight(ip, "ffn_res_query.weight");
        try self.mix(blocks.items, ffn_inp, ffn_query, &.{mixed});
        var f: []const f64 = mixed;
        if (msgs) |m| {
            f = try self.control(ip, "ffn", f, m[3]);
        }

        const fn_normed = try self.vec(d);
        rmsw(f, try self.layerWeight(ip, "ffn_norm.weight"), eps, fn_normed);

        const moe = try self.experts(ip, fn_normed);
        const y = try self.vec(d);
        convolve(slot, 3, moe, try self.layerWeight(ip, "ffn_post_conv.weight"), null, y);
        const out = try self.vec(d);
        for (out, ffn_inp, y) |*e, a, b| {
            e.* = a + b;
        }

        return out;
    }

    /// The sigmoid router with the selection bias, the top-k, and the weighted sum of the SiTU
    /// experts.
    fn experts(self: *Reference, ip: u32, f: []const f64) ![]f64 {
        const c = self.card;
        const m = self.k.moe;
        const d = c.embedding_length;
        const n = m.experts;
        const ffn = m.expert_ffn;
        const z = try self.vec(n);
        matvec(try self.layerWeight(ip, "ffn_gate_inp.weight"), f, z);
        const probs = try self.vec(n);
        const select = try self.vec(n);
        const has_bias = self.hasLayerWeight(ip, "exp_probs_b.bias");
        const bias: []const f64 = if (has_bias)
            try self.layerWeight(ip, "exp_probs_b.bias")
        else
            &.{};
        for (probs, select, z, 0..) |*pr, *u, zz, e| {
            pr.* = sigmoid(zz);
            u.* = pr.* + if (has_bias) bias[e] else 0;
        }

        // Selection sort by score, highest first.
        var order: [64]u32 = undefined;
        assert(n <= order.len);
        for (order[0..n], 0..) |*o, e| {
            o.* = @intCast(e);
        }

        for (0..m.experts_used) |i| {
            var best = i;
            for (i + 1..n) |j| {
                if (select[order[j]] > select[order[best]]) {
                    best = j;
                }
            }

            std.mem.swap(u32, &order[i], &order[best]);
        }

        const used = m.experts_used;

        var total: f64 = 0;
        for (order[0..used]) |e| {
            total += probs[e];
        }

        const gate_up = try self.layerWeight(ip, "ffn_gate_up_exps.weight");
        const down = try self.layerWeight(ip, "ffn_down_exps.weight");
        const out = try self.vec(d);
        @memset(out, 0);
        const gu = try self.vec(2 * ffn);
        const act = try self.vec(ffn);
        const de = try self.vec(d);
        const beta: f64 = m.situ_beta;
        const lb: f64 = m.situ_linear_beta;
        for (order[0..used]) |e| {
            const w = m.weights_scale * probs[e] / (total + 1e-20);
            matvec(gate_up[e * 2 * ffn * d ..][0 .. 2 * ffn * d], f, gu);
            for (act, gu[0..ffn], gu[ffn..]) |*a, g, u| {
                a.* = beta * std.math.tanh(g / beta) * sigmoid(g) * lb * std.math.tanh(u / lb);
            }

            matvec(down[e * d * ffn ..][0 .. d * ffn], act, de);
            for (out, de) |*o, v| {
                o.* += w * v;
            }
        }

        return out;
    }

    /// `cur - forget * cur + gain * message`, with the gates from the normed pair.
    fn control(
        self: *Reference,
        ip: u32,
        comptime which: []const u8,
        cur: []const f64,
        message: []const f64,
    ) ![]f64 {
        const d = self.card.embedding_length;
        const gr = self.k.loop.gate_rank;
        const pair = try self.vec(2 * d);
        rmsw(cur, null, mix_eps, pair[0..d]);
        rmsw(message, null, mix_eps, pair[d..]);
        const low = try self.vec(gr);
        matvec(try self.layerWeight(ip, "loop_" ++ which ++ "_ctrl_down.weight"), pair, low);
        const gain = try self.vec(d);
        const forget = try self.vec(d);
        matvec(try self.layerWeight(ip, "loop_" ++ which ++ "_ctrl_gain.weight"), low, gain);
        matvec(try self.layerWeight(ip, "loop_" ++ which ++ "_ctrl_forget.weight"), low, forget);
        const out = try self.vec(d);
        for (out, cur, message, gain, forget) |*o, x, msg, g, fg| {
            o.* = x - std.math.tanh(fg) * x + std.math.tanh(g) * msg;
        }

        return out;
    }

    /// Attention over depth: the normed blocks and the normed `cur`, one output per query.
    fn mix(
        self: *Reference,
        blocks: []const []const f64,
        cur: []const f64,
        queries: []const f64,
        outs: []const []f64,
    ) !void {
        const d = self.card.embedding_length;
        assert(queries.len == outs.len * d);
        const states = try self.arena.alloc([]f64, blocks.len + 1);
        for (states, 0..) |*s, i| {
            s.* = try self.vec(d);
            rmsw(if (i < blocks.len) blocks[i] else cur, null, mix_eps, s.*);
        }

        const scores = try self.vec(states.len);
        const inv_sqrt_d = 1.0 / @sqrt(@as(f64, @floatFromInt(d)));
        for (outs, 0..) |out, m| {
            var top = -std.math.inf(f64);
            for (scores, states) |*sc, s| {
                sc.* = dot(s, queries[m * d ..][0..d]) * inv_sqrt_d;
                top = @max(top, sc.*);
            }

            var sum: f64 = 0;
            for (scores) |sc| {
                sum += @exp(sc - top);
            }

            @memset(out, 0);
            for (scores, states) |sc, s| {
                const a = @exp(sc - top) / sum;
                for (out, s) |*o, v| {
                    o.* += a * v;
                }
            }
        }
    }
};

// -- helpers ----------------------------------------------------------------

/// `out[j] = sum_i w[j * in + i] * x[i]`: the layout `[in, out]` of the file.
fn matvec(w: []const f64, x: []const f64, out: []f64) void {
    assert(w.len >= x.len * out.len);
    for (out, 0..) |*o, j| {
        o.* = dot(w[j * x.len ..][0..x.len], x);
    }
}

fn dot(a: []const f64, b: []const f64) f64 {
    assert(a.len == b.len);
    var sum: f64 = 0;
    for (a, b) |x, y| {
        sum += x * y;
    }

    return sum;
}

fn meanSquare(x: []const f64) f64 {
    return dot(x, x) / @as(f64, @floatFromInt(x.len));
}

/// `x / sqrt(mean(x^2) + eps)`, times `w` when present.
fn rmsw(x: []const f64, w: ?[]const f64, eps: f64, out: []f64) void {
    assert(x.len == out.len);
    const scale = 1.0 / @sqrt(meanSquare(x) + eps);
    for (out, x, 0..) |*o, v, i| {
        o.* = v * scale * if (w) |ww| ww[i] else 1.0;
    }
}

/// `t * y / max(|y|, t)` with `y = x * s`.
fn clip(x: []f64, s: ?[]const f64, t: f64) void {
    if (s) |scale| {
        for (x, scale) |*e, sc| {
            e.* *= sc;
        }
    }

    const norm = @sqrt(dot(x, x));
    const factor = t / @max(norm, t);
    for (x) |*e| {
        e.* *= factor;
    }
}

fn sigmoid(x: f64) f64 {
    return 1.0 / (1.0 + @exp(-x));
}

/// The short conv of one stream of `slot`: the 4 static taps over the 3 kept inputs and `x`, the
/// residual, the dynamic taps per head when present, and the scale. Then `x` joins the history.
fn convolve(
    slot: *Slot,
    stream: usize,
    x: []const f64,
    w: []const f64,
    dyn: ?[]const f64,
    out: []f64,
) void {
    const hist = &slot.history[stream];
    const taps = lags + 1;
    assert(w.len == taps * x.len);
    for (out, 0..) |*o, ch| {
        var sum = x[ch];
        for (0..taps) |t| {
            const in = if (t < lags) hist[t][ch] else x[ch];
            sum += w[ch * taps + t] * in;
        }

        o.* = sum;
    }

    if (dyn) |taps_of| {
        const n_heads = taps_of.len / taps;
        const width = x.len / n_heads;
        for (out, 0..) |*o, ch| {
            for (0..taps) |lag| {
                const in = if (lag == 0) x[ch] else hist[lags - lag][ch];
                o.* += taps_of[(ch / width) * taps + lag] * in;
            }
        }
    }

    const terms: f64 = @floatFromInt((if (dyn != null) @as(u32, 2) else 1) * taps + 1);
    for (out) |*o| {
        o.* /= @sqrt(terms);
    }

    const oldest = hist[0];
    hist[0] = hist[1];
    hist[1] = hist[2];
    hist[2] = oldest;
    @memcpy(hist[2], x);
}

/// The sum of the dot lengths of the longest path of one token: per visit the attention mix,
/// the Q/K/V controller, a projection, the scores, the value sum, the output projection, the FFN
/// mix, the FFN controller, the router, the expert matrices, and the convs, then the head.
fn pathLength(card: *const loader.ModelCard, n_visits: u32, positions: u32) u64 {
    const k = card.inkling.?;
    const d: u64 = card.embedding_length;
    const mix_states: u64 = card.n_layers / k.loop.block + 1;
    const mix = d + mix_states;
    const controller = 2 * d + k.loop.gate_rank;
    const attention = d + card.head_dim + positions + card.n_heads * card.head_dim;
    const ffn = d + d + k.moe.expert_ffn + k.moe.experts_used;
    const convs = 3 * (2 * (lags + 1) + 1);
    const visit = 2 * mix + 2 * controller + attention + ffn + convs;
    return n_visits * visit + mix + d;
}

// -- tests ------------------------------------------------------------------

test "InklingRunner: the logits of each position stay inside a stated bound of the f64 forward" {
    const reads_file = linear_dispatch.linearHasKernel(.iq2_xxs) and
        linear_dispatch.embedHasKernel(.q4_k);
    if (!reads_file) return error.SkipZigTest;

    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();

    const arena = arena_state.allocator();
    const built = try test_gguf.buildInkling(arena);
    const parsed = try parser.parse(arena, built.bytes);
    const card = try loader.cardFromParsed(parsed, "inkling.gguf", .debug);
    const refs = try loader.bindTensors(arena, parsed, built.bytes, "inkling.gguf", .debug);
    const loaded: loader.Loaded = .{
        .map = undefined,
        .parsed = parsed,
        .card = card,
        .tensors = refs,
    };

    var pool: Pool = undefined;
    try pool.init(testing.io, 1, 0);
    defer pool.deinit();
    var runner: InklingRunner = try .init(arena, &loaded, .{
        .plan = kv_budget.pinned(1, test_window),
        .max_rows = 8,
        .pool = &pool,
        .policy = .{ .n_threads = 1, .min_parallel_flops = 0 },
        .kv_dtype = .f32,
    });
    var reference: Reference = try .init(arena, &loaded);

    const k = card.inkling.?;
    const n_visits = k.loop.visits(card.n_layers);
    const path = pathLength(&card, n_visits, sequence.len);
    const u: f64 = std.math.pow(f64, 2, -24);
    for (sequence, 0..) |token, pos| {
        const at: u32 = @intCast(pos);
        const got = try runner.step(token, at);
        var want: [vocab]f64 = undefined;
        try reference.forward(token, at, &want);
        var scale: f64 = 0;
        for (want) |w| {
            scale = @max(scale, @abs(w));
        }

        try testing.expect(scale > 0);
        const bound = 4 * @as(f64, @floatFromInt(path)) * u * scale;
        for (want, got) |w, g| {
            try testing.expect(@abs(w - g) <= bound);
        }
    }
}
