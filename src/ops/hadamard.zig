//! The Hadamard input rotation of a folded weight, and its inverse for a latent embedding row. The
//! functions are pure f32 transforms: they keep no state and allocate nothing.
//!
//! Model. A folded weight is `W_f = W * D * H`. D is the diagonal of one sign vector, and H is the
//! block diagonal Sylvester Hadamard matrix, `H[r][c] = (-1)^popcount(r & c) / sqrt(block)` in each
//! block. H * H = I and D * D = I, so `W * x = W_f * (H * (D * x))`. A latent embedding row z gives
//! the primal row `D * (H * z)`.
//!
//! Regroup. A folded GDN output weight reads the value heads in the grouped order, and the GDN
//! writes them in the tiled order. `regroupHeads` moves the heads, and `rotateInput` runs it first.

const std = @import("std");
const prop = @import("../core/utils/prop.zig");

const assert = std.debug.assert;

// -- types ------------------------------------------------------------------

/// The head order of a GDN value vector that its folded weight expects. The input holds `repeat`
/// tiles of `key_heads` heads, and the weight reads `key_heads` groups of `repeat` heads.
pub const HeadRegroup = struct {
    head_dim: u32,
    key_heads: u32,
    repeat: u32,

    pub fn width(self: HeadRegroup) usize {
        return @as(usize, self.head_dim) * self.key_heads * self.repeat;
    }
};

// -- api --------------------------------------------------------------------

/// Multiply each block of `x` by the normalized Sylvester Hadamard matrix of order `block`, in
/// place: the scale first, then the butterflies.
pub fn fwhtBlocks(x: []f32, block: u32) void {
    assert(std.math.isPowerOfTwo(block));
    assert(x.len % block == 0);

    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(block)));
    for (x) |*v| {
        v.* *= scale;
    }

    // The loops run x.len / block blocks of log2(block) passes, each over block / 2 pairs.
    // After the pass with `len = 2^s`, each aligned segment of `2^(s+1)` values holds the
    // unnormalized Sylvester transform of that segment of the scaled input.
    var base: usize = 0;
    while (base < x.len) : (base += block) {
        const b = x[base..][0..block];
        var len: usize = 1;
        while (len < block) : (len *= 2) {
            var i: usize = 0;
            while (i < block) : (i += 2 * len) {
                for (b[i..][0..len], b[i + len ..][0..len]) |*u, *v| {
                    const a = u.*;
                    const c = v.*;
                    u.* = a + c;
                    v.* = a - c;
                }
            }
        }
    }
}

/// Write `H * (D * x)` of the input row `src` into `dst`, where D holds `signs`. With `regroup`,
/// the heads of `src` move into the grouped order first.
pub fn rotateInput(
    src: []const f32,
    dst: []f32,
    signs: []const i32,
    block: u32,
    regroup: ?HeadRegroup,
) void {
    assert(src.len == dst.len);
    assert(signs.len == src.len);
    assert(std.math.isPowerOfTwo(block));
    assert(src.len % block == 0);
    assert(disjoint(src, dst));

    if (regroup) |r| {
        regroupHeads(src, dst, r);
    } else {
        @memcpy(dst, src);
    }

    rotateBlocks(dst, dst, signs, block);
}

/// Write `H * (D * src)` into `dst`, where D holds `signs`. `src` and `dst` are the same slice or
/// disjoint, so a unit of a batch rotation can gather its block into `dst` first.
pub fn rotateBlocks(src: []const f32, dst: []f32, signs: []const i32, block: u32) void {
    assert(src.len == dst.len);
    assert(signs.len == dst.len);
    assert(src.ptr == dst.ptr or disjoint(src, dst));

    if (src.ptr != dst.ptr) {
        @memcpy(dst, src);
    }

    applySigns(dst, signs);
    fwhtBlocks(dst, block);
}

/// Turn the latent embedding row `x` into the primal row `D * (H * x)`, in place: H first, then
/// the signs.
pub fn unrotateEmbedding(x: []f32, signs: []const i32, block: u32) void {
    assert(signs.len == x.len);
    assert(std.math.isPowerOfTwo(block));
    assert(x.len % block == 0);

    fwhtBlocks(x, block);
    applySigns(x, signs);
}

/// Move the heads of the tiled row `src` into the grouped order of `dst`:
/// `dst[d + hd * (rep * k + r)] = src[d + hd * (k + nk * r)]`.
pub fn regroupHeads(src: []const f32, dst: []f32, shape: HeadRegroup) void {
    assert(shape.head_dim >= 1);
    assert(shape.key_heads >= 1);
    assert(shape.repeat >= 1);
    assert(src.len == shape.width());
    assert(dst.len == shape.width());
    assert(disjoint(src, dst));

    const hd: usize = shape.head_dim;
    const nk: usize = shape.key_heads;
    const rep: usize = shape.repeat;
    for (0..nk) |k| {
        for (0..rep) |r| {
            @memcpy(dst[hd * (rep * k + r) ..][0..hd], src[hd * (k + nk * r) ..][0..hd]);
        }
    }
}

/// Write the values `first .. first + dst.len` of the grouped order of the tiled row `src` into
/// `dst`, by the map of `regroupHeads`. A unit of a batch rotation gathers its own block with it.
pub fn regroupRange(src: []const f32, dst: []f32, shape: HeadRegroup, first: usize) void {
    assert(shape.head_dim >= 1);
    assert(shape.key_heads >= 1);
    assert(shape.repeat >= 1);
    assert(src.len == shape.width());
    assert(first + dst.len <= shape.width());
    assert(disjoint(src, dst));

    const hd: usize = shape.head_dim;
    const nk: usize = shape.key_heads;
    const rep: usize = shape.repeat;
    // Each pass copies the rest of one grouped head, so the loop runs at most
    // `dst.len / hd + 2` times.
    var done: usize = 0;
    while (done < dst.len) {
        const head = (first + done) / hd;
        const d = (first + done) % hd;
        const k = head / rep;
        const r = head % rep;
        const n = @min(hd - d, dst.len - done);
        @memcpy(dst[done..][0..n], src[d + hd * (k + nk * r) ..][0..n]);
        done += n;
    }
}

// -- helpers ----------------------------------------------------------------

/// A sign is +1 or -1, so the product is exact.
fn applySigns(x: []f32, signs: []const i32) void {
    assert(x.len == signs.len);

    for (x, signs) |*v, s| {
        assert(s == 1 or s == -1);
        v.* *= @as(f32, @floatFromInt(s));
    }
}

fn disjoint(a: []const f32, b: []const f32) bool {
    const a_lo = @intFromPtr(a.ptr);
    const b_lo = @intFromPtr(b.ptr);
    return a_lo + a.len * @sizeOf(f32) <= b_lo or b_lo + b.len * @sizeOf(f32) <= a_lo;
}

// -- tests ------------------------------------------------------------------

const testing = std.testing;

/// The largest block and the most blocks of one case of the property tests.
const test_block_log2_max = 10;
const test_blocks_max = 3;
const test_width_max = test_blocks_max << test_block_log2_max;

/// The unit roundoff of f32.
const unit_roundoff: f64 = std.math.pow(f64, 2, -24);

fn randomRow(r: std.Random, x: []f32) void {
    for (x) |*v| {
        v.* = r.float(f32) * 2 - 1;
    }
}

fn randomSigns(r: std.Random, s: []i32) void {
    for (s) |*v| {
        v.* = if (r.boolean()) 1 else -1;
    }
}

/// One random block order and block count of a case.
const Shape = struct { block: u32, width: usize };

fn randomShape(r: std.Random) Shape {
    const block = @as(u32, 1) << r.intRangeAtMost(u5, 1, test_block_log2_max);
    const blocks = r.intRangeAtMost(usize, 1, test_blocks_max);
    return .{ .block = block, .width = blocks * block };
}

/// Each block of the transform equals the dense product with `H[r][c] = (-1)^popcount(r & c) /
/// sqrt(n)`, computed in f64. Each output is a tree sum of depth log2(n) over the scaled inputs,
/// and the scale adds two roundings, so the error is at most `(log2(n) + 3) u sum|x| / sqrt(n)`.
fn checkFwhtDense(_: void, seed: u64) anyerror!void {
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    const shape = randomShape(r);
    const n = shape.block;

    var buf: [test_width_max]f32 = undefined;
    var src: [test_width_max]f32 = undefined;
    const x = buf[0..shape.width];
    randomRow(r, src[0..shape.width]);
    @memcpy(x, src[0..shape.width]);
    fwhtBlocks(x, n);

    const inv_sqrt_n = 1.0 / @sqrt(@as(f64, @floatFromInt(n)));
    const log2_n: f64 = @floatFromInt(std.math.log2_int(u32, n));
    var base: usize = 0;
    while (base < shape.width) : (base += n) {
        const in = src[base..][0..n];
        var abs_sum: f64 = 0;
        for (in) |v| {
            abs_sum += @abs(@as(f64, v));
        }

        const bound = (log2_n + 3) * unit_roundoff * abs_sum * inv_sqrt_n;
        for (0..n) |out_i| {
            var want: f64 = 0;
            for (in, 0..) |v, col| {
                const odd = @popCount(out_i & col) % 2 == 1;
                want += if (odd) -@as(f64, v) else @as(f64, v);
            }

            want *= inv_sqrt_n;
            const got: f64 = x[base + out_i];
            try testing.expect(@abs(got - want) <= bound);
        }
    }
}

test "property: fwhtBlocks equals the dense normalized Sylvester product on each block" {
    try prop.forAll(
        .{ .site = 0x4AD4_0001, .cases = 96 },
        {},
        u64,
        prop.genSeed(void),
        checkFwhtDense,
    );
}

/// `unrotateEmbedding` after `rotateInput` is `D H H D x = x`. Each pass adds an L2 error of
/// `u |x|`, and H is orthogonal, so the round trip error is at most `2 (log2(n) + 3) u |x|`.
fn checkRoundTrip(_: void, seed: u64) anyerror!void {
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    const shape = randomShape(r);

    var src_buf: [test_width_max]f32 = undefined;
    var dst_buf: [test_width_max]f32 = undefined;
    var sign_buf: [test_width_max]i32 = undefined;
    const src = src_buf[0..shape.width];
    const dst = dst_buf[0..shape.width];
    const signs = sign_buf[0..shape.width];
    randomRow(r, src);
    randomSigns(r, signs);

    rotateInput(src, dst, signs, shape.block, null);
    unrotateEmbedding(dst, signs, shape.block);

    var err_sq: f64 = 0;
    var norm_sq: f64 = 0;
    for (src, dst) |a, b| {
        const d = @as(f64, b) - @as(f64, a);
        err_sq += d * d;
        norm_sq += @as(f64, a) * @as(f64, a);
    }

    const log2_n: f64 = @floatFromInt(std.math.log2_int(u32, shape.block));
    const bound = 2 * (log2_n + 3) * unit_roundoff * @sqrt(norm_sq);
    try testing.expect(@sqrt(err_sq) <= bound);
}

test "property: unrotateEmbedding after rotateInput returns the input" {
    try prop.forAll(
        .{ .site = 0x4AD4_0002, .cases = 96 },
        {},
        u64,
        prop.genSeed(void),
        checkRoundTrip,
    );
}

/// Every output index of the regroup takes exactly one input index, by the formula.
fn expectRegroup(shape: HeadRegroup) !void {
    const n = shape.width();
    const src = try testing.allocator.alloc(f32, n);
    defer testing.allocator.free(src);
    const dst = try testing.allocator.alloc(f32, n);
    defer testing.allocator.free(dst);
    const seen = try testing.allocator.alloc(bool, n);
    defer testing.allocator.free(seen);

    // Each input holds its own index, and every index of the shape is exact in f32.
    for (src, 0..) |*v, i| {
        v.* = @floatFromInt(i);
    }

    @memset(seen, false);
    regroupHeads(src, dst, shape);
    for (dst) |v| {
        const i: usize = @intFromFloat(v);
        try testing.expect(!seen[i]);
        seen[i] = true;
    }

    const hd: usize = shape.head_dim;
    const nk: usize = shape.key_heads;
    const rep: usize = shape.repeat;
    for (0..hd) |d| {
        for (0..nk) |k| {
            for (0..rep) |r| {
                try testing.expectEqual(src[d + hd * (k + nk * r)], dst[d + hd * (rep * k + r)]);
            }
        }
    }
}

test "regroupHeads: a bijection that follows its formula" {
    try expectRegroup(.{ .head_dim = 128, .key_heads = 16, .repeat = 3 });
    try expectRegroup(.{ .head_dim = 2, .key_heads = 3, .repeat = 4 });
    try expectRegroup(.{ .head_dim = 4, .key_heads = 5, .repeat = 1 });
}

test "regroupRange: every range equals the same range of regroupHeads" {
    const shape: HeadRegroup = .{ .head_dim = 4, .key_heads = 3, .repeat = 2 };
    var src: [24]f32 = undefined;
    for (&src, 0..) |*v, i| {
        v.* = @floatFromInt(i);
    }

    var whole: [24]f32 = undefined;
    regroupHeads(&src, &whole, shape);
    for (0..src.len) |first| {
        for (0..src.len - first + 1) |len| {
            var part: [24]f32 = undefined;
            regroupRange(&src, part[0..len], shape, first);
            try testing.expectEqualSlices(f32, whole[first..][0..len], part[0..len]);
        }
    }
}

test "rotateInput: the regroup comes before the signs and the transform" {
    const shape: HeadRegroup = .{ .head_dim = 4, .key_heads = 2, .repeat = 2 };
    var prng = std.Random.DefaultPrng.init(0x4AD4);
    const r = prng.random();
    var src: [16]f32 = undefined;
    var signs: [16]i32 = undefined;
    randomRow(r, &src);
    randomSigns(r, &signs);

    var grouped: [16]f32 = undefined;
    var want: [16]f32 = undefined;
    var got: [16]f32 = undefined;
    regroupHeads(&src, &grouped, shape);
    rotateInput(&grouped, &want, &signs, 8, null);
    rotateInput(&src, &got, &signs, 8, shape);
    try testing.expectEqualSlices(f32, &want, &got);
}
