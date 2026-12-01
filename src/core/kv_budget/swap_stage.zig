//! The swap stage arithmetic: the bytes one stage holds, the chunk walk over a blob, and the
//! copy clip that cuts the copies of one whole blob down to one chunk.
//!
//! Own file. The slot plan never reads this arithmetic. The layer split sizes its stage RAM with
//! it, and the swap and weight upload paths walk their blobs with it.

const std = @import("std");
const limits = @import("../limits.zig");

// -- types ------------------------------------------------------------------

/// One piece of a chunk walk: `len` bytes at byte `offset` of the walked blob.
pub const Chunk = struct {
    offset: u64,
    len: u64,
};

/// The walk over `total` bytes in chunks of at most `chunk` bytes, in order.
/// The chunks tile the blob once, so a copy through one stage of `chunk` bytes
/// moves every byte exactly once. The walk takes `count(total, chunk)` steps.
pub const ChunkWalk = struct {
    total: u64,
    chunk: u64,
    offset: u64 = 0,

    pub fn init(total: u64, chunk: u64) ChunkWalk {
        std.debug.assert(chunk >= 1);

        return .{ .total = total, .chunk = chunk };
    }

    /// The steps a walk takes: `total / chunk`, rounded up.
    pub fn count(total: u64, chunk: u64) u64 {
        std.debug.assert(chunk >= 1);

        return std.math.divCeil(u64, total, chunk) catch unreachable;
    }

    pub fn next(self: *ChunkWalk) ?Chunk {
        std.debug.assert(self.offset <= self.total);

        if (self.offset == self.total) return null;

        const len = @min(self.chunk, self.total - self.offset);
        const piece: Chunk = .{ .offset = self.offset, .len = len };
        self.offset += len;
        std.debug.assert(piece.len >= 1);
        std.debug.assert(piece.len <= self.chunk);
        return piece;
    }
};

// -- api --------------------------------------------------------------------

/// Bytes one swap stage holds for a device span of `span` bytes: one chunk, or
/// the whole span when the span is smaller. A swap walks the span in chunks,
/// so the stage never grows with the window.
pub fn stageBytes(span: u64) u64 {
    return stageBytesAt(limits.swap_stage_chunk_bytes, span);
}

/// The cap every swap stage holds to after each grow: one chunk, or the whole
/// span when the span is smaller, so its RAM never grows with the window. The
/// three runners that grow a stage share this one check.
pub fn assertStageCap(capacity: u64, chunk: u64, span: u64) void {
    std.debug.assert(chunk >= 1);
    std.debug.assert(capacity <= @min(chunk, span));
}

/// Clip `full`, the copies of one whole blob in blob order, to the blob byte range
/// `[offset, offset + len)`. The pieces tile the range once. `to_host` is true for a save.
/// `CopyT` is any record with `src_offset`, `dst_offset`, and `size`.
pub fn clipCopies(
    comptime CopyT: type,
    full: []const CopyT,
    to_host: bool,
    offset: u64,
    len: u64,
    out: []CopyT,
) []CopyT {
    std.debug.assert(len >= 1);
    std.debug.assert(out.len >= full.len);

    // Clip each copy to the range.
    const end = offset + len;
    var at: u64 = 0;
    var c: usize = 0;
    var clipped: u64 = 0;
    for (full) |copy| {
        const host_offset = if (to_host) copy.dst_offset else copy.src_offset;
        // Each copy starts where the last one ended.
        std.debug.assert(host_offset == at);
        const lo = @max(at, offset);
        const hi = @min(at + copy.size, end);
        if (lo < hi) {
            var piece = copy;
            piece.size = hi - lo;
            if (to_host) {
                piece.src_offset = copy.src_offset + (lo - at);
                piece.dst_offset = lo - offset;
            } else {
                piece.src_offset = lo - offset;
                piece.dst_offset = copy.dst_offset + (lo - at);
            }

            out[c] = piece;
            c += 1;
            clipped += piece.size;
        }

        at += copy.size;
    }

    // Check that the range lies inside the blob and the pieces cover it.
    std.debug.assert(end <= at);
    std.debug.assert(clipped == len);
    return out[0..c];
}

/// One stage at an explicit chunk: the chunk, or the whole span when the span
/// is smaller.
pub fn stageBytesAt(chunk: u64, span: u64) u64 {
    std.debug.assert(chunk >= 1);

    const stage = @min(chunk, span);
    std.debug.assert(stage <= span);
    std.debug.assert(stage <= chunk);
    return stage;
}

// -- tests ------------------------------------------------------------------

test "ChunkWalk: the worked example, three chunks and a short tail" {
    const expect = [_]Chunk{
        .{ .offset = 0, .len = 4 },
        .{ .offset = 4, .len = 4 },
        .{ .offset = 8, .len = 2 },
    };
    var walk = ChunkWalk.init(10, 4);
    for (expect) |want| {
        try std.testing.expectEqual(want, walk.next().?);
    }

    try std.testing.expectEqual(@as(?Chunk, null), walk.next());
    try std.testing.expectEqual(@as(u64, 3), ChunkWalk.count(10, 4));

    var even = ChunkWalk.init(192, 64);
    var i: u64 = 0;
    while (even.next()) |c| : (i += 1) {
        try std.testing.expectEqual(Chunk{ .offset = 64 * i, .len = 64 }, c);
    }

    try std.testing.expectEqual(@as(u64, 3), i);
    // An empty blob walks nothing.
    var empty = ChunkWalk.init(0, 64);
    try std.testing.expectEqual(@as(?Chunk, null), empty.next());
    try std.testing.expectEqual(@as(u64, 0), ChunkWalk.count(0, 64));
}

/// A copy record with the fields `clipCopies` reads. The two handles name a
/// device region and the stage.
const TestCopy = struct {
    src: u32,
    dst: u32,
    size: u64,
    src_offset: u64 = 0,
    dst_offset: u64 = 0,
};

const test_stage_handle: u32 = 99;
const test_region_bytes: usize = 1024;

/// The whole-blob copy list over `sizes`, one region per size, in blob order.
/// Each region starts at a distinct device offset, so a wrong device offset
/// moves the wrong bytes.
fn testFullCopies(sizes: []const u64, to_host: bool, out: []TestCopy) []TestCopy {
    var at: u64 = 0;
    for (sizes, 0..) |size, i| {
        const region: u32 = @intCast(i);
        const dev: u64 = 3 + i;
        out[i] = if (to_host)
            .{
                .src = region,
                .src_offset = dev,
                .dst = test_stage_handle,
                .dst_offset = at,
                .size = size,
            }
        else
            .{
                .src = test_stage_handle,
                .src_offset = at,
                .dst = region,
                .dst_offset = dev,
                .size = size,
            };
        at += size;
    }

    return out[0..sizes.len];
}

/// Save `device` into a blob through a stage of `chunk` bytes, then restore the
/// blob into a fresh device, and check both against the whole-blob copy.
fn testChunkedSwap(sizes: []const u64, chunk: u64) !void {
    var total: u64 = 0;
    for (sizes) |size| {
        total += size;
    }

    var device: [16][test_region_bytes]u8 = undefined;
    for (&device, 0..) |*region, r| {
        for (region, 0..) |*b, j| {
            b.* = @truncate(r * 131 + j * 7 + 1);
        }
    }

    // The whole-blob save is the oracle.
    var full_buf: [16]TestCopy = undefined;
    var whole: [4096]u8 = undefined;
    for (testFullCopies(sizes, true, &full_buf)) |c| {
        @memcpy(whole[c.dst_offset..][0..c.size], device[c.src][c.src_offset..][0..c.size]);
    }

    // The chunked save: each chunk lands in the stage at offset zero, then
    // moves to its offset of the blob.
    var blob: [4096]u8 = @splat(0);
    var stage: [4096]u8 = undefined;
    var clipped_buf: [16]TestCopy = undefined;
    var covered: u64 = 0;
    var walk = ChunkWalk.init(total, chunk);
    while (walk.next()) |piece| {
        try std.testing.expectEqual(covered, piece.offset);
        const pieces = clipCopies(
            TestCopy,
            testFullCopies(sizes, true, &full_buf),
            true,
            piece.offset,
            piece.len,
            &clipped_buf,
        );
        var stage_at: u64 = 0;
        for (pieces) |c| {
            try std.testing.expectEqual(test_stage_handle, c.dst);
            try std.testing.expectEqual(stage_at, c.dst_offset);
            try std.testing.expect(c.dst_offset + c.size <= chunk);
            @memcpy(stage[c.dst_offset..][0..c.size], device[c.src][c.src_offset..][0..c.size]);
            stage_at += c.size;
        }

        try std.testing.expectEqual(piece.len, stage_at);
        @memcpy(blob[piece.offset..][0..piece.len], stage[0..piece.len]);
        covered += piece.len;
    }

    try std.testing.expectEqual(total, covered);
    try std.testing.expectEqualSlices(u8, whole[0..total], blob[0..total]);

    // The chunked restore writes every region byte back where it came from.
    var restored: [16][test_region_bytes]u8 = @splat(@splat(0));
    walk = ChunkWalk.init(total, chunk);
    while (walk.next()) |piece| {
        @memcpy(stage[0..piece.len], blob[piece.offset..][0..piece.len]);
        const pieces = clipCopies(
            TestCopy,
            testFullCopies(sizes, false, &full_buf),
            false,
            piece.offset,
            piece.len,
            &clipped_buf,
        );
        for (pieces) |c| {
            try std.testing.expectEqual(test_stage_handle, c.src);
            @memcpy(restored[c.dst][c.dst_offset..][0..c.size], stage[c.src_offset..][0..c.size]);
        }
    }

    for (sizes, 0..) |size, r| {
        const dev = 3 + r;
        try std.testing.expectEqualSlices(
            u8,
            device[r][dev..][0..size],
            restored[r][dev..][0..size],
        );
    }
}

test "clipCopies: chunks tile the blob once, in order, on Llama rows and on the Qwen GDN regions" {
    // A Llama slot: four layers of K and V rows, 72 bytes a region.
    const llama = [_]u64{72} ** 8;
    // A Qwen slot: three GDN layers of a state and a conv region, then one
    // full-attention layer of K and V rows, twice over.
    const qwen = [_]u64{ 300, 40, 300, 40, 300, 40, 72, 72, 300, 40, 300, 40, 300, 40, 72, 72 };
    const chunks = [_]u64{ 1, 7, 64, 72, 100, 1000, 4096 };
    for (chunks) |chunk| {
        try testChunkedSwap(&llama, chunk);
        try testChunkedSwap(&qwen, chunk);
    }
}
