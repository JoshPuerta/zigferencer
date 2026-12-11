//! The gated attention of the Qwen families: causal attention with QK norms, RoPE on the first
//! `rope_dim` lanes of a head, and a sigmoid gate on the output. Every step is an existing op of
//! `naive.zig`. This file holds the parameter set, the split of the fused q projection, and the
//! prologue that runs the split, the norms, and the RoPE. The functions keep no state and
//! allocate nothing. The runner owns the KV, runs the linears, and stores K and V.
//!
//! One row at position t, with `rms` the formula of `naive.rmsnorm`:
//!
//!   1. QG = attn_q . u, K = attn_k . u, V = attn_v . u                     (caller linears)
//!   2. q_h = QG[h*2D ..][0..D], z_h = QG[h*2D + D ..][0..D]                `splitQGate`
//!   3. q_h = rms(q_h, q_norm), k_g = rms(k_g, k_norm)                      `prologue`
//!   4. RoPE of pairs (i, i + rope_dim/2), i < rope_dim/2, on q_h and k_g   `prologue`
//!   5. store k_g and v_g at position t                                     (caller)
//!   6. o_h = softmax_tau(q_h . k_g(tau) / sqrt(D)) . v_g, g = kvHead(h)    `attentionRowTyped`
//!   7. o_h = o_h * sigmoid(z_h)                                            `sigmoidGate`
//!   8. a = attn_output . o                                                 (caller linear)
//!
//! Head map. Query head h reads KV head `h / (n_heads / n_kv_heads)`, the map of
//! `attentionPartTyped`. Each KV head serves a run of consecutive query heads.
//!
//! RoPE. The pairs are half-split (`RopeStyle.neox`) inside the first `rope_dim` lanes, and the
//! lanes `[rope_dim, D)` keep their values. Pair i turns by `t * base^(-2i / rope_dim)`.
//!
//! Dense and sparse. A Qwen4 attention layer selects positions with an indexer: the complete
//! groups of `group` positions with the best scores, up to a budget of `token_budget` positions,
//! plus the open group. Up to `denseMaxPositions` positions the selection holds every causal
//! position, so dense causal attention gives the result of the definition. Above it the
//! selection of `indexer.zig` decides the positions.

const std = @import("std");
const naive = @import("naive.zig");

const assert = std.debug.assert;

// -- types ------------------------------------------------------------------

/// The shape of one gated attention layer.
pub const Dims = struct {
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    /// The rotated lanes at the start of each head, even, at most `head_dim`.
    rope_dim: usize,

    pub fn kvHead(self: Dims, h: usize) usize {
        assert(self.n_kv_heads >= 1);
        assert(self.n_heads % self.n_kv_heads == 0);
        assert(h < self.n_heads);
        const g = h / (self.n_heads / self.n_kv_heads);
        assert(g < self.n_kv_heads);
        return g;
    }

    pub fn qDim(self: Dims) usize {
        return self.n_heads * self.head_dim;
    }

    pub fn kvDim(self: Dims) usize {
        return self.n_kv_heads * self.head_dim;
    }
};

// -- api --------------------------------------------------------------------

/// The largest position count at which the indexer selects every causal position: the complete
/// groups fill at most `token_budget` positions, and the open group adds up to `group - 1`.
pub fn denseMaxPositions(token_budget: u32, group: u32) u32 {
    assert(group >= 1);
    assert(token_budget % group == 0);
    return token_budget + group - 1;
}

/// Step 2: copy the query and the gate of each head out of the fused output `q_gate`, where each
/// head holds its query, then its gate.
pub fn splitQGate(d: Dims, q_gate: []const f32, q: []f32, gate: []f32) void {
    const hd = d.head_dim;
    assert(hd >= 1);
    assert(q_gate.len == 2 * d.qDim());
    assert(q.len == d.qDim());
    assert(gate.len == d.qDim());

    for (0..d.n_heads) |h| {
        @memcpy(q[h * hd ..][0..hd], q_gate[h * 2 * hd ..][0..hd]);
        @memcpy(gate[h * hd ..][0..hd], q_gate[h * 2 * hd + hd ..][0..hd]);
    }
}

/// Steps 2 to 4 for one row at `pos`: the split, the norm of each head of q and of `k` in place,
/// and the RoPE of both. `thetas` holds `rope_dim / 2` base angles (`naive.fillRopeThetas`).
pub fn prologue(
    d: Dims,
    q_gate: []const f32,
    k: []f32,
    q_norm: []const f32,
    k_norm: []const f32,
    eps: f32,
    thetas: []const f32,
    pos: u32,
    q: []f32,
    gate: []f32,
) void {
    const hd = d.head_dim;
    assert(k.len == d.kvDim());
    assert(q_norm.len == hd);
    assert(k_norm.len == hd);
    assert(d.rope_dim >= 2);
    assert(d.rope_dim <= hd);
    assert(thetas.len * 2 == d.rope_dim);

    splitQGate(d, q_gate, q, gate);
    for (0..d.n_heads) |h| {
        const qh = q[h * hd ..][0..hd];
        naive.rmsnorm(qh, q_norm, eps, qh);
    }

    for (0..d.n_kv_heads) |g| {
        const kh = k[g * hd ..][0..hd];
        naive.rmsnorm(kh, k_norm, eps, kh);
    }

    naive.ropeHeads(q, k, hd, pos, .{ .thetas = thetas, .factors = null }, .neox);
}

// -- tests ------------------------------------------------------------------

const testing = std.testing;
const attn_cpu = @import("../core/attn_cpu.zig");

test "splitQGate: each head holds its query, then its gate" {
    const d: Dims = .{ .n_heads = 2, .n_kv_heads = 1, .head_dim = 3, .rope_dim = 2 };
    const q_gate = [_]f32{ 1, 2, 3, -1, -2, -3, 4, 5, 6, -4, -5, -6 };
    var q: [6]f32 = undefined;
    var gate: [6]f32 = undefined;
    splitQGate(d, &q_gate, &q, &gate);
    try testing.expectEqualSlices(f32, &.{ 1, 2, 3, 4, 5, 6 }, &q);
    try testing.expectEqualSlices(f32, &.{ -1, -2, -3, -4, -5, -6 }, &gate);
}

test "the Qwen4 head map: 8 query heads per KV head, onto every pair" {
    const d: Dims = .{ .n_heads = 16, .n_kv_heads = 2, .head_dim = 256, .rope_dim = 64 };
    var served = [_]usize{0} ** 2;
    for (0..16) |h| {
        const g = d.kvHead(h);
        try testing.expectEqual(h / 8, g);
        served[g] += 1;
    }

    try testing.expectEqualSlices(usize, &.{ 8, 8 }, &served);
}

/// A test layer with its weights and its KV, and the definition of the reference in f64.
const TestLayer = struct {
    const n_heads = 4;
    const n_kv_heads = 2;
    const hd = 8;
    const positions = 6;
    const dims: Dims = .{
        .n_heads = n_heads,
        .n_kv_heads = n_kv_heads,
        .head_dim = hd,
        .rope_dim = 4,
    };
    const kv_dim = n_kv_heads * hd;

    q_norm: [hd]f32,
    k_norm: [hd]f32,
    /// The fused q output, K, and V of each position, before the prologue.
    q_gate: [positions][2 * n_heads * hd]f32,
    k: [positions][kv_dim]f32,
    v: [positions][kv_dim]f32,

    fn fill(self: *TestLayer, r: std.Random) void {
        for (&self.q_norm, &self.k_norm) |*a, *b| {
            a.* = 1 + (r.float(f32) * 2 - 1) * 0.5;
            b.* = 1 + (r.float(f32) * 2 - 1) * 0.5;
        }

        for (0..positions) |t| {
            for (&self.q_gate[t]) |*x| {
                x.* = (r.float(f32) * 2 - 1) * 2;
            }

            for (&self.k[t], &self.v[t]) |*a, *b| {
                a.* = (r.float(f32) * 2 - 1) * 2;
                b.* = (r.float(f32) * 2 - 1) * 2;
            }
        }
    }

    /// The row of the last position through the ops of the tree.
    fn run(self: *const TestLayer, base: f32, out: []f32) void {
        var thetas: [dims.rope_dim / 2]f32 = undefined;
        naive.fillRopeThetas(&thetas, base);
        var k_cache: [positions * kv_dim]f32 = undefined;
        const v_cache: [positions * kv_dim]f32 = @bitCast(self.v);
        var q: [n_heads * hd]f32 = undefined;
        var gate: [n_heads * hd]f32 = undefined;
        for (0..positions) |t| {
            const k = k_cache[t * kv_dim ..][0..kv_dim];
            k.* = self.k[t];
            const pos: u32 = @intCast(t);
            const qg = &self.q_gate[t];
            prologue(dims, qg, k, &self.q_norm, &self.k_norm, 1e-6, &thetas, pos, &q, &gate);
        }

        var parts: [attn_cpu.partialLen(n_heads, hd)]f32 = undefined;
        const ks = &k_cache;
        const vs = &v_cache;
        naive.attentionRowTyped(f32, &q, n_heads, hd, ks, vs, n_kv_heads, positions, &parts, out);
        naive.sigmoidGate(&gate, out);
    }

    /// The reference attention layer in f64: the chunk of `q_proj`, the norms, `rotate_half`,
    /// `repeat_kv`, the softmax, and the gate.
    fn definition(self: *const TestLayer, base: f64, out: []f64) void {
        const half = dims.rope_dim / 2;
        var keys: [positions][kv_dim]f64 = undefined;
        var q: [n_heads][hd]f64 = undefined;
        var z: [n_heads][hd]f64 = undefined;
        for (0..positions) |t| {
            const pos: f64 = @floatFromInt(t);
            for (0..n_kv_heads) |g| {
                var x: [hd]f64 = undefined;
                normInto(self.k[t][g * hd ..][0..hd], &self.k_norm, &x);
                rotateInto(&x, half, pos, base);
                @memcpy(keys[t][g * hd ..][0..hd], &x);
            }

            if (t != positions - 1) continue;
            for (0..n_heads) |h| {
                normInto(self.q_gate[t][h * 2 * hd ..][0..hd], &self.q_norm, &q[h]);
                rotateInto(&q[h], half, pos, base);
                for (&z[h], self.q_gate[t][h * 2 * hd + hd ..][0..hd]) |*zz, x| {
                    zz.* = x;
                }
            }
        }

        for (0..n_heads) |h| {
            const g = h / (n_heads / n_kv_heads);
            var scores: [positions]f64 = undefined;
            var m: f64 = -std.math.inf(f64);
            for (&scores, 0..) |*s, t| {
                s.* = 0;
                for (0..hd) |c| {
                    s.* += q[h][c] * keys[t][g * hd + c];
                }

                s.* /= @sqrt(@as(f64, hd));
                m = @max(m, s.*);
            }

            var sum: f64 = 0;
            for (&scores) |*s| {
                s.* = @exp(s.* - m);
                sum += s.*;
            }

            for (0..hd) |c| {
                var o: f64 = 0;
                for (scores, 0..) |s, t| {
                    o += s / sum * self.v[t][g * hd + c];
                }

                out[h * hd + c] = o / (1 + @exp(-z[h][c]));
            }
        }
    }

    fn normInto(x: []const f32, w: []const f32, out: []f64) void {
        var ss: f64 = 0;
        for (x) |v| {
            ss += @as(f64, v) * v;
        }

        const inv = 1 / @sqrt(ss / @as(f64, @floatFromInt(x.len)) + 1e-6);
        for (out, x, w) |*o, v, wv| {
            o.* = v * inv * wv;
        }
    }

    fn rotateInto(x: []f64, half: usize, pos: f64, base: f64) void {
        for (0..half) |i| {
            const exponent = -2 * @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(2 * half));
            const angle = pos * std.math.pow(f64, base, exponent);
            const a = x[i];
            const b = x[i + half];
            x[i] = a * @cos(angle) - b * @sin(angle);
            x[i + half] = b * @cos(angle) + a * @sin(angle);
        }
    }
};

test "a gated attention row of the ops equals the reference definition in f64" {
    var prng = std.Random.DefaultPrng.init(0x6A77_0001);
    const r = prng.random();
    for (0..8) |_| {
        var layer: TestLayer = undefined;
        layer.fill(r);
        var got: [TestLayer.n_heads * TestLayer.hd]f32 = undefined;
        var want: [TestLayer.n_heads * TestLayer.hd]f64 = undefined;
        layer.run(10000, &got);
        layer.definition(10000, &want);
        for (got, want) |g, w| {
            try testing.expectApproxEqAbs(w, @as(f64, g), 2e-5);
        }
    }
}

test "an open gate and a full rotation reduce to the plain attention row, bit for bit" {
    var prng = std.Random.DefaultPrng.init(0x6A77_0002);
    const r = prng.random();
    const hd = 8;
    const d: Dims = .{ .n_heads = 4, .n_kv_heads = 2, .head_dim = hd, .rope_dim = hd };
    var q_gate: [2 * 4 * hd]f32 = undefined;
    for (&q_gate) |*x| {
        x.* = (r.float(f32) * 2 - 1) * 2;
    }

    // exp(-104) is below half an ulp of 1, so sigmoid(200) rounds to 1.
    for (0..4) |h| {
        @memset(q_gate[h * 2 * hd + hd ..][0..hd], 200);
    }

    var k: [2 * hd]f32 = undefined;
    for (&k) |*x| {
        x.* = (r.float(f32) * 2 - 1) * 2;
    }

    const norm = [_]f32{1.25} ** hd;
    var thetas: [hd / 2]f32 = undefined;
    naive.fillRopeThetas(&thetas, 10000);

    var q: [4 * hd]f32 = undefined;
    var gate: [4 * hd]f32 = undefined;
    var k_rot = k;
    prologue(d, &q_gate, &k_rot, &norm, &norm, 1e-6, &thetas, 7, &q, &gate);

    // The same steps through the single-vector ops of the tree.
    var q_plain: [4 * hd]f32 = undefined;
    var k_plain = k;
    for (0..4) |h| {
        const qh = q_plain[h * hd ..][0..hd];
        naive.rmsnorm(q_gate[h * 2 * hd ..][0..hd], &norm, 1e-6, qh);
        naive.ropeInplace(qh, 7, hd, 10000, .neox, null);
    }

    for (0..2) |g| {
        const kh = k_plain[g * hd ..][0..hd];
        naive.rmsnorm(kh, &norm, 1e-6, kh);
        naive.ropeInplace(kh, 7, hd, 10000, .neox, null);
    }

    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&q_plain), std.mem.sliceAsBytes(&q));
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&k_plain), std.mem.sliceAsBytes(&k_rot));

    var v: [2 * hd]f32 = undefined;
    for (&v) |*x| {
        x.* = (r.float(f32) * 2 - 1) * 2;
    }

    var parts: [attn_cpu.partialLen(4, hd)]f32 = undefined;
    var plain: [4 * hd]f32 = undefined;
    naive.attentionRowTyped(f32, &q, 4, hd, &k_rot, &v, 2, 1, &parts, &plain);
    var gated = plain;
    naive.sigmoidGate(&gate, &gated);
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&plain), std.mem.sliceAsBytes(&gated));
}

test "each KV head serves its group of 8 query heads" {
    var prng = std.Random.DefaultPrng.init(0x6A77_0003);
    const r = prng.random();
    const d: Dims = .{ .n_heads = 16, .n_kv_heads = 2, .head_dim = 8, .rope_dim = 4 };
    const hd = d.head_dim;
    const positions = 5;
    var q: [16 * 8]f32 = undefined;
    var k: [positions * 16]f32 = undefined;
    var v: [positions * 16]f32 = undefined;
    for (&q) |*x| {
        x.* = (r.float(f32) * 2 - 1) * 2;
    }

    for (&k, &v) |*a, *b| {
        a.* = (r.float(f32) * 2 - 1) * 2;
        b.* = (r.float(f32) * 2 - 1) * 2;
    }

    var parts: [attn_cpu.partialLen(16, 8)]f32 = undefined;
    var out: [16 * 8]f32 = undefined;
    naive.attentionRowTyped(f32, &q, 16, hd, &k, &v, 2, positions, &parts, &out);

    // One query head over the K and V of one KV head alone.
    for (0..16) |h| {
        const g = d.kvHead(h);
        var k1: [positions * 8]f32 = undefined;
        var v1: [positions * 8]f32 = undefined;
        for (0..positions) |t| {
            @memcpy(k1[t * hd ..][0..hd], k[t * 16 + g * hd ..][0..hd]);
            @memcpy(v1[t * hd ..][0..hd], v[t * 16 + g * hd ..][0..hd]);
        }

        var parts1: [attn_cpu.partialLen(1, 8)]f32 = undefined;
        var one: [8]f32 = undefined;
        const qh = q[h * hd ..][0..hd];
        naive.attentionRowTyped(f32, qh, 1, hd, &k1, &v1, 1, positions, &parts1, &one);
        const want = std.mem.sliceAsBytes(&one);
        try testing.expectEqualSlices(u8, want, std.mem.sliceAsBytes(out[h * hd ..][0..hd]));
    }
}

test "the Qwen4 RoPE turns lanes i and i + 32 of the first 64 and keeps the other 192" {
    const d: Dims = .{ .n_heads = 1, .n_kv_heads = 1, .head_dim = 256, .rope_dim = 64 };
    var thetas: [32]f32 = undefined;
    naive.fillRopeThetas(&thetas, 1e7);
    const ones = [_]f32{1} ** 256;
    for ([_]usize{ 0, 5, 31, 32, 63, 64, 200, 255 }) |lane| {
        // A one-hot vector of 256 lanes norms to 16 on its lane, a power of 2.
        var q_gate = [_]f32{0} ** 512;
        q_gate[lane] = 16;
        var k = [_]f32{0} ** 256;
        k[lane] = 16;
        var q: [256]f32 = undefined;
        var gate: [256]f32 = undefined;
        prologue(d, &q_gate, &k, &ones, &ones, 0, &thetas, 9, &q, &gate);
        try testing.expectEqualSlices(f32, &q, &k);

        const pair: usize = if (lane < 32) lane + 32 else if (lane < 64) lane - 32 else lane;
        const i = lane % 32;
        const angle = 9 * thetas[i];
        for (q, 0..) |x, c| {
            if (lane >= 64) {
                try testing.expectEqual(@as(f32, if (c == lane) 16 else 0), x);
            } else if (c == lane) {
                try testing.expectEqual(16 * @cos(angle), x);
            } else if (c == pair) {
                try testing.expectEqual(16 * if (lane < 32) @sin(angle) else -@sin(angle), x);
            } else {
                try testing.expectEqual(@as(f32, 0), x);
            }
        }
    }
}

/// The selection of the reference indexer for a query that counts `c` positions: every complete
/// group with the top `budget / group` scores, then the open group. It returns true when every
/// causal position is selected, for scores that are finite and not negative.
fn selectsAll(c: u32, budget: u32, group: u32) bool {
    const complete = c / group;
    const picked = @min(complete, budget / group);
    const tail = c - complete * group;
    return picked * group + tail == c;
}

test "dense equals the indexer selection up to 2051 positions and not above" {
    try testing.expectEqual(@as(u32, 2051), denseMaxPositions(2048, 4));
    var c: u32 = 1;
    while (c <= 4100) : (c += 1) {
        try testing.expectEqual(c <= denseMaxPositions(2048, 4), selectsAll(c, 2048, 4));
    }
}
