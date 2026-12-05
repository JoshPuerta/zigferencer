//! The Hadamard rotation of `hadamard.zig` over `@Vector(8, f32)` lanes, for the SIMD backends.
//! It gives the bits of the scalar functions, and `hadamard.zig` stays the reference.
//!
//! Bit rule. Each value takes the operations of the scalar form on the same operands in the same
//! order: the sign, the scale, then one butterfly `(u + v, u - v)` for each pass, in ascending
//! order of the pass length. A pass reads only the pairs of its own length. So a schedule that
//! runs the first passes of one sub-block before the next sub-block starts gives the same values.
//!
//! Sweeps. A block of n values holds n / 8 vectors, and one sweep loads and stores each vector
//! once. The first sweep runs passes 1, 2, and 4 inside each vector (`laneButterfly`), then passes
//! 8, 16, and 32 across 8 adjacent vectors. Each later sweep runs the next three passes across 8
//! vectors at 8 times the stride of the sweep before it. For n = 1024: passes 64, 128, and 256 at
//! a stride of 8 vectors, then pass 512 at a stride of 64.

const std = @import("std");
const exp_simd = @import("exp_simd.zig");
const hadamard = @import("hadamard.zig");
const prop = @import("../core/utils/prop.zig");

const assert = std.debug.assert;

// -- constants --------------------------------------------------------------

const lanes = exp_simd.lanes;

/// The most vectors that one sweep holds in registers: three passes.
const sweep_vectors = 8;

/// The weight of one rotated element in FLOPs of the `simd_pf` Q8_0 matmul, the op of the floor
/// sweep of `parallel`, at block 1024. The value is the mean rate of the `linearF32Q80` `simd_pf`
/// lines over the mean rate of the serial `rotate` `simd_pf` lines of one ReleaseFast
/// `zig build bench`, rounded to an integer.
pub const flops_per_element: u64 = 10;

// -- types ------------------------------------------------------------------

const Vec = exp_simd.Vec;
const SignVec = @Vector(lanes, i32);

// -- api --------------------------------------------------------------------

/// The vector form of `hadamard.fwhtBlocks`, with the same bits. The tests compare it with the
/// oracle, so a fault in the transform alone shows apart from the signs.
pub fn fwhtBlocks(x: []f32, block: u32) void {
    assert(std.math.isPowerOfTwo(block));
    assert(x.len % block == 0);

    if (block < lanes) return hadamard.fwhtBlocks(x, block);

    var base: usize = 0;
    while (base < x.len) : (base += block) {
        const b = x[base..][0..block];
        transformBlock(b, b, null);
    }
}

/// The vector form of `hadamard.rotateBlocks`, with the same bits. `src` and `dst` are the same
/// slice or disjoint.
pub fn rotateBlocks(src: []const f32, dst: []f32, signs: []const i32, block: u32) void {
    assert(src.len == dst.len);
    assert(signs.len == dst.len);
    assert(std.math.isPowerOfTwo(block));
    assert(dst.len % block == 0);
    assert(src.ptr == dst.ptr or disjoint(src, dst));

    if (block < lanes) return hadamard.rotateBlocks(src, dst, signs, block);

    var base: usize = 0;
    while (base < dst.len) : (base += block) {
        transformBlock(src[base..][0..block], dst[base..][0..block], signs[base..][0..block]);
    }
}

/// The vector form of `hadamard.rotateInput`, with the same bits. The tests compare it with the
/// oracle on whole rows, with and without the regroup.
pub fn rotateInput(
    src: []const f32,
    dst: []f32,
    signs: []const i32,
    block: u32,
    regroup: ?hadamard.HeadRegroup,
) void {
    assert(src.len == dst.len);

    if (regroup) |r| {
        hadamard.regroupHeads(src, dst, r);
        rotateBlocks(dst, dst, signs, block);
    } else {
        rotateBlocks(src, dst, signs, block);
    }
}

/// The vector form of `hadamard.unrotateEmbedding`, with the same bits: H first, then the signs.
pub fn unrotateEmbedding(x: []f32, signs: []const i32, block: u32) void {
    assert(signs.len == x.len);
    assert(std.math.isPowerOfTwo(block));
    assert(x.len % block == 0);

    if (block < lanes) return hadamard.unrotateEmbedding(x, signs, block);

    var base: usize = 0;
    while (base < x.len) : (base += block) {
        const b = x[base..][0..block];
        const s = signs[base..][0..block];
        transformBlock(b, b, null);
        var i: usize = 0;
        while (i < block) : (i += lanes) {
            store(b, i, load(b, i) * signVec(s, i));
        }
    }
}

// -- helpers ----------------------------------------------------------------

/// Run the signs, the scale, and every pass on one block of `src` into `dst`. Null signs: the
/// plain transform.
fn transformBlock(src: []const f32, dst: []f32, signs: ?[]const i32) void {
    assert(src.len == dst.len);
    assert(dst.len >= lanes);
    assert(std.math.isPowerOfTwo(dst.len));

    // The scalar form computes the scale with this expression in f32.
    const block: u32 = @intCast(dst.len);
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(block)));
    const vectors = dst.len / lanes;
    switch (@min(vectors, sweep_vectors)) {
        inline 1, 2, 4, 8 => |m| firstSweep(m, src, dst, signs, scale),
        else => unreachable,
    }

    // Each sweep multiplies the stride by 8, so the loop runs log8(vectors) times.
    var stride: usize = sweep_vectors;
    while (stride < vectors) : (stride *= sweep_vectors) {
        switch (@min(vectors / stride, sweep_vectors)) {
            inline 2, 4, 8 => |m| stridedSweep(m, dst, stride),
            else => unreachable,
        }
    }
}

/// Load each group of `m` adjacent vectors, apply the signs and the scale, and run passes 1 to
/// `4 * m` on it.
fn firstSweep(
    comptime m: usize,
    src: []const f32,
    dst: []f32,
    signs: ?[]const i32,
    scale: f32,
) void {
    const span = m * lanes;
    assert(dst.len % span == 0);

    const scale_vec: Vec = @splat(scale);
    var base: usize = 0;
    while (base < dst.len) : (base += span) {
        var v: [m]Vec = undefined;
        inline for (&v, 0..) |*w, j| {
            const i = base + j * lanes;
            var x = load(src, i);
            if (signs) |s| {
                x *= signVec(s, i);
            }

            x *= scale_vec;
            x = laneButterfly(x, 1);
            x = laneButterfly(x, 2);
            w.* = laneButterfly(x, 4);
        }

        crossPasses(m, &v);
        inline for (v, 0..) |w, j| {
            store(dst, base + j * lanes, w);
        }
    }
}

/// Run the three passes at vector distances `stride`, `2 * stride`, and `4 * stride` (those
/// under `m * stride`), on the vectors `j + t * stride` of each group of `m * stride` vectors.
fn stridedSweep(comptime m: usize, x: []f32, stride: usize) void {
    const group = m * stride * lanes;
    assert(x.len % group == 0);

    var base: usize = 0;
    while (base < x.len) : (base += group) {
        for (0..stride) |j| {
            const first = base + j * lanes;
            var v: [m]Vec = undefined;
            inline for (&v, 0..) |*w, t| {
                w.* = load(x, first + t * stride * lanes);
            }

            crossPasses(m, &v);
            inline for (v, 0..) |w, t| {
                store(x, first + t * stride * lanes, w);
            }
        }
    }
}

/// The passes of distance 1, 2, and 4 (those under `m`) across the vectors of `v`, in that order.
fn crossPasses(comptime m: usize, v: *[m]Vec) void {
    comptime var len: usize = 1;
    inline while (len < m) : (len *= 2) {
        inline for (0..m) |i| {
            if (i & len == 0) {
                const a = v[i];
                const b = v[i + len];
                v[i] = a + b;
                v[i + len] = a - b;
            }
        }
    }
}

/// One pass of length `len` inside a vector. Lane i pairs with lane `i ^ len` and gets
/// `x[i] * (+1 or -1) + x[i ^ len]`, which is `u + v` or `u - v`. The product is exact, so the one
/// rounding of the multiply-add gives the bits of the add or the subtract.
inline fn laneButterfly(x: Vec, comptime len: usize) Vec {
    comptime assert(len == 1 or len == 2 or len == 4);

    const partner = comptime blk: {
        var p: [lanes]i32 = undefined;
        for (&p, 0..) |*e, i| {
            e.* = @intCast(i ^ len);
        }

        break :blk p;
    };
    const sign = comptime blk: {
        var s: [lanes]f32 = undefined;
        for (&s, 0..) |*e, i| {
            e.* = if (i & len == 0) 1 else -1;
        }

        break :blk s;
    };
    const swapped = @shuffle(f32, x, undefined, partner);
    return @mulAdd(Vec, x, sign, swapped);
}

fn disjoint(a: []const f32, b: []const f32) bool {
    const a_lo = @intFromPtr(a.ptr);
    const b_lo = @intFromPtr(b.ptr);
    return a_lo + a.len * @sizeOf(f32) <= b_lo or b_lo + b.len * @sizeOf(f32) <= a_lo;
}

inline fn load(x: []const f32, i: usize) Vec {
    return x[i..][0..lanes].*;
}

inline fn store(x: []f32, i: usize, v: Vec) void {
    x[i..][0..lanes].* = v;
}

/// A sign is +1 or -1, so the product with it is exact.
inline fn signVec(signs: []const i32, i: usize) Vec {
    const s: SignVec = signs[i..][0..lanes].*;
    assert(@reduce(.And, @abs(s) == @as(@Vector(lanes, u32), @splat(1))));
    return @floatFromInt(s);
}

// -- tests ------------------------------------------------------------------

const testing = std.testing;

/// The largest block and the most blocks of one case of the property test.
const test_block_log2_max = 10;
const test_blocks_max = 3;
const test_width_max = test_blocks_max << test_block_log2_max;

/// A random value over many binades, with a signed zero now and then, so the test sees every
/// rounding case and the zero signs.
fn randomValue(r: std.Random) f32 {
    return switch (r.uintLessThan(u8, 32)) {
        0 => 0.0,
        1 => -0.0,
        else => blk: {
            const binade = std.math.ldexp(@as(f32, 1), r.intRangeAtMost(i32, -40, 40));
            break :blk (r.float(f32) * 2 - 1) * binade;
        },
    };
}

fn randomFill(r: std.Random, x: []f32, signs: []i32) void {
    for (x, signs) |*v, *s| {
        v.* = randomValue(r);
        s.* = if (r.boolean()) 1 else -1;
    }
}

fn expectSameBits(want: []const f32, got: []const f32) !void {
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(want), std.mem.sliceAsBytes(got));
}

/// The scalar and the vector form of each function over one row and one block order.
fn expectSameRotation(
    src: []const f32,
    signs: []const i32,
    block: u32,
    regroup: ?hadamard.HeadRegroup,
    want: []f32,
    got: []f32,
) !void {
    hadamard.rotateInput(src, want, signs, block, regroup);
    rotateInput(src, got, signs, block, regroup);
    try expectSameBits(want, got);

    hadamard.unrotateEmbedding(want, signs, block);
    unrotateEmbedding(got, signs, block);
    try expectSameBits(want, got);

    @memcpy(want, src);
    @memcpy(got, src);
    hadamard.fwhtBlocks(want, block);
    fwhtBlocks(got, block);
    try expectSameBits(want, got);
}

/// A random block order from 2 to 1024, one to three blocks, and half the time a regroup of a
/// random head shape that tiles the row.
fn checkSameBits(_: void, seed: u64) anyerror!void {
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    const log2_block = r.intRangeAtMost(u5, 1, test_block_log2_max);
    const block = @as(u32, 1) << log2_block;
    const width = r.intRangeAtMost(usize, 1, test_blocks_max) * block;

    var src: [test_width_max]f32 = undefined;
    var signs: [test_width_max]i32 = undefined;
    var want: [test_width_max]f32 = undefined;
    var got: [test_width_max]f32 = undefined;
    randomFill(r, src[0..width], signs[0..width]);

    var regroup: ?hadamard.HeadRegroup = null;
    if (r.boolean()) {
        const log2_hd = r.intRangeAtMost(u5, 0, log2_block);
        const log2_rep = r.intRangeAtMost(u5, 0, log2_block - log2_hd);
        const head_dim = @as(u32, 1) << log2_hd;
        const repeat = @as(u32, 1) << log2_rep;
        const key_heads: u32 = @intCast(width / (head_dim * repeat));
        regroup = .{ .head_dim = head_dim, .key_heads = key_heads, .repeat = repeat };
    }

    try expectSameRotation(
        src[0..width],
        signs[0..width],
        block,
        regroup,
        want[0..width],
        got[0..width],
    );
}

test "property: the vector rotation gives the bits of the scalar rotation" {
    try prop.forAll(
        .{ .site = 0x4AD5_0001, .cases = 128 },
        {},
        u64,
        prop.genSeed(void),
        checkSameBits,
    );
}

test "the vector rotation gives the scalar bits on the model widths at block 1024" {
    const gpa = testing.allocator;
    const cases = [_]struct { width: usize, regroup: ?hadamard.HeadRegroup }{
        .{ .width = 5120, .regroup = null },
        .{ .width = 6144, .regroup = null },
        .{ .width = 6144, .regroup = .{ .head_dim = 128, .key_heads = 16, .repeat = 3 } },
        .{ .width = 17408, .regroup = null },
    };
    var prng = std.Random.DefaultPrng.init(0x4AD5);
    const r = prng.random();
    for (cases) |c| {
        const src = try gpa.alloc(f32, c.width);
        defer gpa.free(src);

        const signs = try gpa.alloc(i32, c.width);
        defer gpa.free(signs);

        const want = try gpa.alloc(f32, c.width);
        defer gpa.free(want);

        const got = try gpa.alloc(f32, c.width);
        defer gpa.free(got);

        randomFill(r, src, signs);
        try expectSameRotation(src, signs, 1024, c.regroup, want, got);
    }
}

test "rotateBlocks: in place and disjoint give the bits of the scalar rotateBlocks" {
    const gpa = testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x4AD5_0002);
    const r = prng.random();
    for ([_]u32{ 8, 64, 2048 }) |block| {
        const n = 2 * @as(usize, block);
        const src = try gpa.alloc(f32, n);
        defer gpa.free(src);

        const signs = try gpa.alloc(i32, n);
        defer gpa.free(signs);

        const want = try gpa.alloc(f32, n);
        defer gpa.free(want);

        const got = try gpa.alloc(f32, n);
        defer gpa.free(got);

        randomFill(r, src, signs);
        hadamard.rotateBlocks(src, want, signs, block);
        rotateBlocks(src, got, signs, block);
        try expectSameBits(want, got);

        @memcpy(got, src);
        rotateBlocks(got, got, signs, block);
        try expectSameBits(want, got);
    }
}
