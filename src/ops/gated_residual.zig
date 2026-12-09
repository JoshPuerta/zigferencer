//! The gated residual of the Qwen4 family: the state of a row is `S` residual streams of `d`
//! values, and each unit of a layer (the token mixer and the MoE) reads a learned mix of the
//! streams and writes its output back into each stream with a learned weight. The functions keep
//! no state and allocate nothing. The runner owns the state `H`, runs the norm and the linears,
//! and calls these ops between them.
//!
//! Index map. Entry `j` of stream `s` is `H[s * d + j]`, and the normed state `Hn` and the up
//! output `G` take the same map. The first layer reads `H = (x, x, ..., x)`.
//!
//! Prologue of a unit, with `rms` the formula of `naive.rmsnorm`:
//!
//!   1. Hn[s] = rms(H[s], n[s]) per stream, n = `hc_*_norm`                (caller, rmsnorm)
//!   2. P = down_inject . Hn, R + S outputs                                  (caller linear)
//!   3. r[i] = silu(P[i] / S) for i < R                                      `mixRank`
//!   4. G = up . r, S * d outputs                                            (caller linear)
//!   5. u[j] = ( sum_s sigmoid(G[s*d + j]) * Hn[s*d + j] ) / S               `mixStreams`
//!   6. w[s] = 2 * sigmoid(P[R + s] / S)                                     `injectWeights`
//!
//! The unit then reads `u` and gives `a`. The epilogue is `writeBack`:
//! `H[s*d + j] = H[s*d + j] + a[j] * w[s]`. It adds to the state before the norm, not to `Hn`.
//! The output mix of the model runs steps 1 to 5 with `output_hc_*` and has no step 6.
//!
//! The file stores the norm weight as `1 + w`, so step 1 is `rmsnorm` with the stored weight.
//! `hc_*_down_inject` holds the R down outputs first, then the S inject outputs
//! (`splitDownInject`).
//!
//! Order. Step 5 adds the streams in ascending s from zero, then divides by S. Steps 3 and 6
//! divide by S. Each entry of `writeBack` is one product and one add. `silu` and `sigmoid` take
//! the forms of `naive.swiglu` and `naive.sigmoidGate`.
//!
//! Identity. A zero inject output gives `w[s] = 2 * 0.5 = 1` exactly, so `writeBack` gives the
//! bits of `naive.residualAdd` on each stream.

const std = @import("std");

const assert = std.debug.assert;

// -- types ------------------------------------------------------------------

/// The down and the inject outputs of one `hc_*_down_inject` linear.
pub const DownInject = struct {
    down: []const f32,
    inject: []const f32,
};

// -- api --------------------------------------------------------------------

/// Cut the output of the fused `hc_*_down_inject` linear: outputs `[0, rank)` are down, and the
/// next `n_streams` outputs are inject.
pub fn splitDownInject(proj: []const f32, rank: usize, n_streams: usize) DownInject {
    assert(rank >= 1);
    assert(n_streams >= 2);
    assert(proj.len == rank + n_streams);
    const out: DownInject = .{ .down = proj[0..rank], .inject = proj[rank..] };
    assert(out.inject.len == n_streams);
    return out;
}

/// Step 3: `r[i] = silu(down[i] / n_streams)`.
pub fn mixRank(down: []const f32, n_streams: usize, r: []f32) void {
    assert(down.len >= 1);
    assert(r.len == down.len);
    assert(n_streams >= 2);

    const streams: f32 = @floatFromInt(n_streams);
    for (down, r) |p, *out| {
        assert(std.math.isFinite(p));
        const x = p / streams;
        out.* = x / (1.0 + @exp(-x));
    }

    assertFinite(r);
}

/// Step 5: `u[j] = (sum_s sigmoid(up[s*d + j]) * hn[s*d + j]) / S`, with `d = u.len` and
/// `S = hn.len / d`. The sum adds the streams in ascending s from zero.
pub fn mixStreams(up: []const f32, hn: []const f32, u: []f32) void {
    const d = u.len;
    assert(d >= 1);
    assert(hn.len % d == 0);
    assert(up.len == hn.len);
    const n_streams = hn.len / d;
    assert(n_streams >= 2);

    const streams: f32 = @floatFromInt(n_streams);
    for (u, 0..) |*out, j| {
        var sum: f32 = 0;
        for (0..n_streams) |s| {
            const g = 1.0 / (1.0 + @exp(-up[s * d + j]));
            sum += g * hn[s * d + j];
        }

        out.* = sum / streams;
    }

    assertFinite(u);
}

/// Step 6: `w[s] = 2 * sigmoid(inject[s] / S)`, with `S = w.len`.
pub fn injectWeights(inject: []const f32, w: []f32) void {
    assert(w.len >= 2);
    assert(inject.len == w.len);

    const streams: f32 = @floatFromInt(w.len);
    for (inject, w) |p, *out| {
        assert(std.math.isFinite(p));
        out.* = 2.0 * (1.0 / (1.0 + @exp(-(p / streams))));
        assert(out.* >= 0);
        assert(out.* <= 2);
    }
}

/// The epilogue: `h[s*d + j] = h[s*d + j] + a[j] * w[s]` for each stream s, with `d = a.len`.
pub fn writeBack(a: []const f32, w: []const f32, h: []f32) void {
    const d = a.len;
    assert(d >= 1);
    assert(w.len >= 2);
    assert(h.len == w.len * d);

    for (w, 0..) |ws, s| {
        for (h[s * d ..][0..d], a) |*hv, av| {
            hv.* = hv.* + av * ws;
        }
    }

    assertFinite(h);
}

// -- helpers ----------------------------------------------------------------

fn assertFinite(x: []const f32) void {
    if (!std.debug.runtime_safety) return;
    for (x) |v| {
        assert(std.math.isFinite(v));
    }
}

// -- tests ------------------------------------------------------------------

const testing = std.testing;
const naive = @import("naive.zig");
const Tensor = @import("../core/tensor.zig").Tensor;

/// The unit roundoff of f32.
const unit_roundoff: f64 = std.math.pow(f64, 2, -24);

test "2 streams of 4 by hand: the mix, the inject weights, and the write back" {
    // Stream 0 is (1, -1, 1, -1) with rms 1. Stream 1 is (2, 2, 2, 2) with rms 2 and the weight
    // 0.5. With eps 0 the norm is exact: Hn = (1, -1, 1, -1, 0.5, 0.5, 0.5, 0.5).
    var h = [_]f32{ 1, -1, 1, -1, 2, 2, 2, 2 };
    const norm = [_]f32{ 1, 1, 1, 1, 0.5, 0.5, 0.5, 0.5 };
    var hn: [8]f32 = undefined;
    for (0..2) |s| {
        naive.rmsnorm(h[s * 4 ..][0..4], norm[s * 4 ..][0..4], 0, hn[s * 4 ..][0..4]);
    }

    try testing.expectEqualSlices(f32, &.{ 1, -1, 1, -1, 0.5, 0.5, 0.5, 0.5 }, &hn);

    // A zero up output gives sigmoid 0.5 on each entry: u = (0.5 * 1 + 0.5 * 0.5) / 2 = 0.375
    // and (0.5 * -1 + 0.5 * 0.5) / 2 = -0.125, both exact.
    var u: [4]f32 = undefined;
    mixStreams(&([_]f32{0} ** 8), &hn, &u);
    try testing.expectEqualSlices(f32, &.{ 0.375, -0.125, 0.375, -0.125 }, &u);

    // Stream 1 of the up output at 200 gives sigmoid 1, so u = (0.5 * hn0 + hn1) / 2.
    var up = [_]f32{0} ** 8;
    @memset(up[4..], 200);
    mixStreams(&up, &hn, &u);
    try testing.expectEqualSlices(f32, &.{ 0.5, 0, 0.5, 0 }, &u);

    // P = (0, 2, -2 | 0, 2 ln 3): r = (silu(0), silu(1), silu(-1)), w = (1, 2 * 0.75).
    const proj = [_]f32{ 0, 2, -2, 0, 2 * @log(@as(f32, 3)) };
    const parts = splitDownInject(&proj, 3, 2);
    var r: [3]f32 = undefined;
    mixRank(parts.down, 2, &r);
    try testing.expectEqual(@as(f32, 0), r[0]);
    const silu1: f64 = 1 / (1 + @exp(@as(f64, -1)));
    try testing.expect(@abs(r[1] - silu1) <= 4 * unit_roundoff * silu1);
    try testing.expect(@abs(r[2] + silu1 * @exp(@as(f64, -1))) <= 4 * unit_roundoff);

    var w: [2]f32 = undefined;
    injectWeights(parts.inject, &w);
    try testing.expectEqual(@as(f32, 1), w[0]);
    try testing.expectApproxEqAbs(@as(f32, 1.5), w[1], 4e-7);

    // a = (1, 2, 3, 4): stream 0 gains a * 1, stream 1 gains a * w[1].
    const a = [_]f32{ 1, 2, 3, 4 };
    writeBack(&a, &w, &h);
    try testing.expectEqualSlices(f32, &.{ 2, 1, 4, 3 }, h[0..4]);
    for (h[4..], a) |got, av| {
        try testing.expectEqual(2 + av * w[1], got);
    }
}

test "the identity setting reduces to rmsnorm and a plain residual add, bit for bit" {
    var prng = std.Random.DefaultPrng.init(0x6A7E_0001);
    const r = prng.random();
    const d = 64;
    var x: [d]f32 = undefined;
    var weight: [d]f32 = undefined;
    for (&x, &weight) |*v, *wv| {
        v.* = (r.float(f32) * 2 - 1) * 3;
        wv.* = 1 + (r.float(f32) * 2 - 1) * 0.5;
    }

    // Two equal streams with one norm weight: Hn + Hn is exact and the division by 2 too.
    var h: [2 * d]f32 = undefined;
    var norm: [2 * d]f32 = undefined;
    var hn: [2 * d]f32 = undefined;
    for (0..2) |s| {
        @memcpy(h[s * d ..][0..d], &x);
        @memcpy(norm[s * d ..][0..d], &weight);
        naive.rmsnorm(h[s * d ..][0..d], norm[s * d ..][0..d], 1e-6, hn[s * d ..][0..d]);
    }

    // exp(-17) is below half an ulp of 1, so sigmoid(17) rounds to 1.
    var u: [d]f32 = undefined;
    mixStreams(&([_]f32{17} ** (2 * d)), &hn, &u);
    var plain: [d]f32 = undefined;
    naive.rmsnorm(&x, &weight, 1e-6, &plain);
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&plain), std.mem.sliceAsBytes(&u));

    var w: [4]f32 = undefined;
    injectWeights(&.{ 0, 0, 0, 0 }, &w);
    try testing.expectEqualSlices(f32, &.{ 1, 1, 1, 1 }, &w);

    var a: [d]f32 = undefined;
    for (&a) |*v| {
        v.* = (r.float(f32) * 2 - 1) * 5;
    }

    var state: [4 * d]f32 = undefined;
    for (&state) |*v| {
        v.* = (r.float(f32) * 2 - 1) * 7;
    }

    var want = state;
    for (0..4) |s| {
        naive.residualAdd(&a, want[s * d ..][0..d]);
    }

    writeBack(&a, &w, &state);
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&want), std.mem.sliceAsBytes(&state));
}

/// One gated residual unit with F32 matrices: 4 streams of 8, rank 3.
const TestUnit = struct {
    const d = 8;
    const streams = 4;
    const rank = 3;

    norm: [streams * d]f32,
    down_inject: [(rank + streams) * streams * d]f32,
    up: [streams * d * rank]f32,

    fn matrix(data: []const f32, in: u32, out: u32) Tensor {
        return .{
            .dtype = .f32,
            .n_dims = 2,
            .shape = .{ in, out, 0, 0 },
            .byte_stride = .{ in * 4, 4, 0, 0 },
            .data = std.mem.sliceAsBytes(data),
        };
    }

    /// The prologue through the ops of this file and the naive linears, then `writeBack` of `a`.
    fn run(self: *const TestUnit, h: []f32, a: []const f32, u: []f32) void {
        var hn: [streams * d]f32 = undefined;
        for (0..streams) |s| {
            naive.rmsnorm(h[s * d ..][0..d], self.norm[s * d ..][0..d], 1e-6, hn[s * d ..][0..d]);
        }

        var proj: [rank + streams]f32 = undefined;
        naive.linearF32(&hn, matrix(&self.down_inject, streams * d, rank + streams), &proj);
        const parts = splitDownInject(&proj, rank, streams);
        var r: [rank]f32 = undefined;
        mixRank(parts.down, streams, &r);
        var g: [streams * d]f32 = undefined;
        naive.linearF32(&r, matrix(&self.up, rank, streams * d), &g);
        mixStreams(&g, &hn, u);
        var w: [streams]f32 = undefined;
        injectWeights(parts.inject, &w);
        writeBack(a, &w, h);
    }

    /// The definition in f64, from the reference `GatedResidual` and the decoder layer.
    fn definition(self: *const TestUnit, h: []f64, a: []const f32, u: []f64) void {
        var hn: [streams * d]f64 = undefined;
        for (0..streams) |s| {
            var ss: f64 = 0;
            for (h[s * d ..][0..d]) |v| {
                ss += v * v;
            }

            const inv = 1 / @sqrt(ss / d + 1e-6);
            for (0..d) |j| {
                hn[s * d + j] = h[s * d + j] * inv * self.norm[s * d + j];
            }
        }

        var proj: [rank + streams]f64 = undefined;
        for (&proj, 0..) |*p, o| {
            p.* = 0;
            for (hn, 0..) |v, i| {
                p.* += @as(f64, self.down_inject[o * streams * d + i]) * v;
            }
        }

        var r: [rank]f64 = undefined;
        for (&r, 0..) |*v, i| {
            const x = proj[i] / streams;
            v.* = x / (1 + @exp(-x));
        }

        for (0..d) |j| {
            var sum: f64 = 0;
            for (0..streams) |s| {
                var g: f64 = 0;
                for (r, 0..) |rv, i| {
                    g += @as(f64, self.up[(s * d + j) * rank + i]) * rv;
                }

                sum += hn[s * d + j] / (1 + @exp(-g));
            }

            u[j] = sum / streams;
        }

        for (0..streams) |s| {
            const w = 2 / (1 + @exp(-proj[rank + s] / streams));
            for (0..d) |j| {
                h[s * d + j] += a[j] * w;
            }
        }
    }
};

test "a gated residual unit of the ops equals the definition in f64" {
    var prng = std.Random.DefaultPrng.init(0x6A7E_0002);
    const r = prng.random();
    var unit: TestUnit = undefined;
    for (&unit.norm) |*v| {
        v.* = 1 + (r.float(f32) * 2 - 1) * 0.5;
    }

    for (&unit.down_inject) |*v| {
        v.* = (r.float(f32) * 2 - 1) * 0.3;
    }

    for (&unit.up) |*v| {
        v.* = (r.float(f32) * 2 - 1) * 2;
    }

    for (0..16) |_| {
        var h: [TestUnit.streams * TestUnit.d]f32 = undefined;
        var h64: [TestUnit.streams * TestUnit.d]f64 = undefined;
        for (&h, &h64) |*v, *v64| {
            v.* = (r.float(f32) * 2 - 1) * 4;
            v64.* = v.*;
        }

        var a: [TestUnit.d]f32 = undefined;
        for (&a) |*v| {
            v.* = (r.float(f32) * 2 - 1) * 3;
        }

        var u: [TestUnit.d]f32 = undefined;
        var u64_: [TestUnit.d]f64 = undefined;
        unit.run(&h, &a, &u);
        unit.definition(&h64, &a, &u64_);
        for (u, u64_) |got, want| {
            try testing.expectApproxEqAbs(want, @as(f64, got), 1e-5);
        }

        for (h, h64) |got, want| {
            try testing.expectApproxEqAbs(want, @as(f64, got), 1e-5);
        }
    }
}

/// Entries 0..15 of `blk.0.hc_attn_norm.weight` (F32) of the Qwen4-35B-A3B UD-Q4_K_XL file, and
/// entries 0..15 of `layers.0.attn_hyper_connection.hc_norm.weight` (BF16) of the checkpoint
/// `Qwen/Qwen4-35B-A3B`. Both give the Apache-2.0 license.
const qwen4_file_hc_norm = [16]u32{
    0x3f1f8000, 0x3f53c000, 0x3f370000, 0x3f928000, 0x3f2e0000, 0x3f7ba000,
    0x3ee20000, 0x3f534000, 0x3f93a000, 0x40090000, 0x3f438000, 0x3f2f8000,
    0x3f514000, 0x3edc0000, 0x3f528000, 0x3f2a0000,
};
const qwen4_reference_hc_norm = [16]u16{
    0xbec1, 0xbe31, 0xbe92, 0x3e14, 0xbea4, 0xbc8c, 0xbf0f, 0xbe33,
    0x3e1d, 0x3f92, 0xbe72, 0xbea1, 0xbe3b, 0xbf12, 0xbe36, 0xbeac,
};

test "the Qwen4 file stores the norm weight as 1 + w, so rmsnorm takes it as it is" {
    for (qwen4_file_hc_norm, qwen4_reference_hc_norm) |file_bits, ref_bits| {
        const file: f32 = @bitCast(file_bits);
        const w: f32 = @bitCast(@as(u32, ref_bits) << 16);
        try testing.expectEqual(1 + w, file);
        try testing.expect(file != w);
    }
}
