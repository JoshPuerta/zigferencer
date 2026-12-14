//! Role. Widen the BF16 and F16 tensors of a loaded model to f32 copies, so an op reads every
//! weight of such a family as f32. The loader maps the file and copies nothing, so the widen is a
//! separate call: a runner calls it at init, and `inspect` never calls it, because the widen reads
//! the bytes of every half tensor.
//!
//! Exactness. Every BF16 and F16 value has one f32 value with the same sign and magnitude.
//! BF16 is the upper 16 bits of an f32, so the widen is a 16-bit left shift of the bit pattern.
//! It keeps a NaN payload, an infinity, and a subnormal. F16 has 5 exponent bits and 10 fraction
//! bits, and f32 has 8 and 23, so a float cast of the value is exact. An F16 NaN keeps its sign
//! and its payload in the upper fraction bits, and the cast sets the quiet bit.

const std = @import("std");
const dtype = @import("../../core/dtype.zig");
const Tensor = @import("../../core/tensor.zig").Tensor;
const loader = @import("loader.zig");

const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

// -- api --------------------------------------------------------------------

/// Widen `src`, the little-endian BF16 values, into `dst`.
pub fn widenBf16(src: []const u8, dst: []f32) void {
    assert(src.len == 2 * dst.len);

    for (dst, 0..) |*out, i| {
        const bits = std.mem.readInt(u16, src[2 * i ..][0..2], .little);
        out.* = @bitCast(@as(u32, bits) << 16);
    }
}

/// Widen `src`, the little-endian F16 values, into `dst`.
pub fn widenF16(src: []const u8, dst: []f32) void {
    assert(src.len == 2 * dst.len);

    for (dst, 0..) |*out, i| {
        const value: f16 = @bitCast(std.mem.readInt(u16, src[2 * i ..][0..2], .little));
        out.* = value;
    }
}

/// Replace each BF16 and F16 tensor of `refs` with an f32 copy that `arena` owns. The other
/// tensors keep their views of the file. The call reads the bytes of every half tensor.
pub fn widenHalfTensors(arena: Allocator, refs: []loader.TensorRef) Allocator.Error!void {
    for (refs) |*r| {
        const t = &r.tensor;
        if (t.dtype != .bf16 and t.dtype != .f16) continue;

        const numel = t.numel();
        assert(t.data.len == 2 * numel);
        // The loader refuses a half tensor whose f32 stride passes 32 bits.
        assert(t.shape[0] <= std.math.maxInt(u32) / @sizeOf(f32));
        const values = try arena.alloc(f32, numel);
        if (t.dtype == .bf16) {
            widenBf16(t.data, values);
        } else {
            widenF16(t.data, values);
        }

        t.* = .{
            .dtype = .f32,
            .n_dims = t.n_dims,
            .shape = t.shape,
            .byte_stride = .{ t.shape[0] * @sizeOf(f32), 0, 0, 0 },
            .data = std.mem.sliceAsBytes(values),
            .input_rotation = t.input_rotation,
        };
        t.assertValid();
        assert(t.data.len == t.bytesRequired());
    }
}

// -- tests ------------------------------------------------------------------

test "widenBf16: a 16-bit shift of the bit pattern, NaN payloads, infinities, and subnormals" {
    const cases = [_]struct { half: u16, want: u32 }{
        .{ .half = 0x0000, .want = 0x0000_0000 },
        .{ .half = 0x8000, .want = 0x8000_0000 },
        .{ .half = 0x3f80, .want = 0x3f80_0000 },
        .{ .half = 0xc049, .want = 0xc049_0000 },
        .{ .half = 0x7f80, .want = 0x7f80_0000 },
        .{ .half = 0xff80, .want = 0xff80_0000 },
        // A quiet NaN and a signaling NaN keep their payloads.
        .{ .half = 0x7fc1, .want = 0x7fc1_0000 },
        .{ .half = 0x7f81, .want = 0x7f81_0000 },
        .{ .half = 0xffff, .want = 0xffff_0000 },
        // The smallest and the largest subnormal, and the largest finite value.
        .{ .half = 0x0001, .want = 0x0001_0000 },
        .{ .half = 0x007f, .want = 0x007f_0000 },
        .{ .half = 0x7f7f, .want = 0x7f7f_0000 },
    };
    var src: [2 * cases.len]u8 = undefined;
    for (cases, 0..) |c, i| {
        std.mem.writeInt(u16, src[2 * i ..][0..2], c.half, .little);
    }

    var dst: [cases.len]f32 = undefined;
    widenBf16(&src, &dst);
    for (cases, dst) |c, got| {
        try std.testing.expectEqual(c.want, @as(u32, @bitCast(got)));
    }
}

test "widenF16: the exact value, the infinities, the subnormals, and the NaN payloads" {
    const cases = [_]struct { half: u16, want: u32 }{
        .{ .half = 0x0000, .want = 0x0000_0000 },
        .{ .half = 0x8000, .want = 0x8000_0000 },
        .{ .half = 0x3c00, .want = 0x3f80_0000 },
        .{ .half = 0xc248, .want = 0xc049_0000 },
        .{ .half = 0x7bff, .want = 0x477f_e000 },
        .{ .half = 0x7c00, .want = 0x7f80_0000 },
        .{ .half = 0xfc00, .want = 0xff80_0000 },
        // The smallest subnormal is 2^-24, and the largest is 1023 * 2^-24. Both are normal f32.
        .{ .half = 0x0001, .want = 0x3380_0000 },
        .{ .half = 0x83ff, .want = 0xb87f_c000 },
        // A quiet NaN keeps its sign and its payload in the upper fraction bits.
        .{ .half = 0x7e01, .want = 0x7fc0_2000 },
        .{ .half = 0xfe55, .want = 0xffca_a000 },
    };
    var src: [2 * cases.len]u8 = undefined;
    for (cases, 0..) |c, i| {
        std.mem.writeInt(u16, src[2 * i ..][0..2], c.half, .little);
    }

    var dst: [cases.len]f32 = undefined;
    widenF16(&src, &dst);
    for (cases, dst) |c, got| {
        try std.testing.expectEqual(c.want, @as(u32, @bitCast(got)));
    }

    // A signaling NaN stays a NaN with its sign and the low bits of its payload.
    std.mem.writeInt(u16, src[0..2], 0xfc01, .little);
    widenF16(src[0..2], dst[0..1]);
    const bits: u32 = @bitCast(dst[0]);
    try std.testing.expect(std.math.isNan(dst[0]));
    try std.testing.expectEqual(@as(u32, 0xff80_2000), bits & 0xffbf_ffff);
}

test "widenHalfTensors: each half tensor becomes an exact f32 copy, and the others stay" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const bf16_bytes = [_]u8{ 0x80, 0x3f, 0x00, 0xc0, 0x80, 0x7f, 0x01, 0x00 };
    const f16_bytes = [_]u8{ 0x00, 0x3c, 0x00, 0xc0 };
    const f32_values align(4) = [_]f32{ 1.5, -2.5 };
    var refs = [_]loader.TensorRef{
        .{ .name = "a", .tensor = testTensor(.bf16, &bf16_bytes, .{ 2, 2 }) },
        .{ .name = "b", .tensor = testTensor(.f16, &f16_bytes, .{ 2, 1 }) },
        .{ .name = "c", .tensor = testTensor(.f32, std.mem.sliceAsBytes(&f32_values), .{ 2, 1 }) },
    };
    try widenHalfTensors(arena, &refs);

    for (refs) |r| {
        try std.testing.expectEqual(dtype.GgmlType.f32, r.tensor.dtype);
    }

    const a = std.mem.bytesAsSlice(f32, refs[0].tensor.data);
    const want_a = [_]u32{ 0x3f80_0000, 0xc000_0000, 0x7f80_0000, 0x0001_0000 };
    for (a, want_a) |got, want| {
        try std.testing.expectEqual(want, @as(u32, @bitCast(got)));
    }

    try std.testing.expectEqual(@as(u32, 8), refs[0].tensor.byte_stride[0]);
    const b = std.mem.bytesAsSlice(f32, refs[1].tensor.data);
    try std.testing.expectEqual(@as(f32, 1.0), b[0]);
    try std.testing.expectEqual(@as(f32, -2.0), b[1]);
    try std.testing.expectEqual(@intFromPtr(&f32_values), @intFromPtr(refs[2].tensor.data.ptr));
}

/// A test tensor of 2-byte or 4-byte values over `bytes`, with `shape` as its first two dims.
fn testTensor(t: dtype.GgmlType, bytes: []const u8, shape: [2]u32) Tensor {
    const width = dtype.bytesPerBlock(t);
    return .{
        .dtype = t,
        .n_dims = 2,
        .shape = .{ shape[0], shape[1], 0, 0 },
        .byte_stride = .{ @intCast(shape[0] * width), 0, 0, 0 },
        .data = bytes,
    };
}
