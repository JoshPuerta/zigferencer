//! The device weights of the grouped expert linears and of the Q6_K head, in planes or in whole
//! blocks.
//!
//! Planes. The upload splits each block field into its own array, a plane, and keeps every byte.
//! A plane holds the field of every block in block order, so the field of block b of row j sits
//! at `(j * blocks + b) * field_bytes`. A lane of the span map then reads one field of one block
//! with a plain index, and adjacent lanes read adjacent bytes.
//!
//!   IQ2_XXS  66 bytes per 256 values: d plane 2, index plane 32, sign plane 32
//!            group g of a block (8 bytes at 2 + 8g): bytes 0..3 to the index plane at 4g,
//!            bytes 4..7 (the sign word) to the sign plane at 4g
//!   IQ4_NL   18 bytes per 32 values: d plane 2, code plane 16
//!   Q6_K     210 bytes per 256 values: d plane 2 (block bytes 208..209), ql plane 128 (bytes
//!            0..127), qh plane 64 (bytes 128..191), scale plane 16 (bytes 192..207)
//!
//! Whole blocks. A block whose byte count is a multiple of 4 stays whole: the form has one part,
//! and the part holds the file bytes unchanged. Each field of such a block starts at a word, so a
//! lane reads it with a `uint` index, and the boot needs no split pass. Any other block splits
//! into planes, because its `uint` reads cannot stay aligned in a run of blocks.
//!
//!   Q4_K     144 bytes per 256 values, 36 words: one part
//!   Q5_K     176 bytes per 256 values, 44 words: one part
//!
//! Each plane of a tensor is one view. A view starts at a multiple of the storage offset
//! alignment, so a plane keeps the 4-byte alignment that its `uint` reads need.

const std = @import("std");
const vk = @import("vulkan");
const kv_budget = @import("../../core/kv_budget.zig");
const vulkan_ctx = @import("../vulkan_ctx.zig");

const HostBuffer = @import("memory.zig").HostBuffer;
const DeviceBuffer = @import("memory.zig").DeviceBuffer;
const VramArena = @import("memory.zig").VramArena;
const Copy = @import("submit.zig").Copy;
const SubmitError = @import("submit.zig").SubmitError;
const runStagingCopies = @import("submit.zig").runStagingCopies;
const UploadStage = @import("weights.zig").UploadStage;

// -- constants --------------------------------------------------------------

/// The most planes of one form.
pub const planes_max = 4;

// -- types ------------------------------------------------------------------

/// The block form of a plane weight.
pub const PlaneForm = enum {
    iq2_xxs,
    iq4_nl,
    q6_k,
    q4_k,
    q5_k,

    /// The values of one block.
    pub fn blockValues(form: PlaneForm) usize {
        return switch (form) {
            .iq2_xxs, .q6_k, .q4_k, .q5_k => 256,
            .iq4_nl => 32,
        };
    }

    /// The bytes of one block in the file.
    pub fn blockBytes(form: PlaneForm) usize {
        return switch (form) {
            .iq2_xxs => 66,
            .iq4_nl => 18,
            .q6_k => 210,
            .q4_k => 144,
            .q5_k => 176,
        };
    }

    /// Whether a block of the form stays whole: its bytes are a whole number of words.
    pub fn isWhole(form: PlaneForm) bool {
        return form.blockBytes() % 4 == 0;
    }

    /// The bytes of each part for one block: the planes, d plane first, or the one whole block.
    /// The sum is the block size.
    pub fn planeBytes(form: PlaneForm) []const usize {
        return switch (form) {
            .iq2_xxs => &.{ 2, 32, 32 },
            .iq4_nl => &.{ 2, 16 },
            .q6_k => &.{ 2, 128, 64, 16 },
            .q4_k => &.{144},
            .q5_k => &.{176},
        };
    }

    /// The offset of the d field in a block of the file. A whole form has no d plane.
    fn dOffset(form: PlaneForm) usize {
        std.debug.assert(!form.isWhole());
        return switch (form) {
            .iq2_xxs, .iq4_nl => 0,
            .q6_k => 208,
            .q4_k, .q5_k => unreachable,
        };
    }
};

comptime {
    for (std.enums.values(PlaneForm)) |form| {
        var sum: usize = 0;
        for (form.planeBytes()) |bytes| {
            sum += bytes;
        }
        std.debug.assert(sum == form.blockBytes());
        std.debug.assert(form.planeBytes().len <= planes_max);
        if (form.isWhole()) {
            std.debug.assert(form.planeBytes().len == 1);
        } else {
            std.debug.assert(form.planeBytes().len >= 2);
            std.debug.assert(form.planeBytes()[0] == 2);
        }
    }
}

/// A GPU-resident plane weight: `rows` rows of `in_features` values, with `rows` the outputs of
/// every expert of a tensor, expert-major. A grouped linear reads row `expert * n + j`.
pub const PlaneWeight = struct {
    ctx: *const vulkan_ctx.Context,
    form: PlaneForm,
    /// One view per plane, d plane first. The entries past the form hold no buffer.
    planes: [planes_max]vk.DescriptorBufferInfo,
    in_features: u32,
    rows: u32,
    /// The memory of `initOwned`. Null means that the caller's arenas own the views.
    owned: ?[planes_max]vk.DeviceMemory = null,

    pub const InitError = error{
        InFeaturesNotWholeBlocks,
        WeightSizeMismatch,
        NoSuitableMemoryType,
    } ||
        vk.DeviceWrapper.CreateBufferError ||
        vk.DeviceWrapper.AllocateMemoryError ||
        vk.DeviceWrapper.BindBufferMemoryError ||
        vk.DeviceWrapper.MapMemoryError ||
        SubmitError;

    /// Build a weight with its own device memory, one buffer per plane, for the per-op tests.
    pub fn initOwned(
        ctx: *const vulkan_ctx.Context,
        form: PlaneForm,
        weight_bytes: []const u8,
        in_features: usize,
        rows: usize,
    ) InitError!PlaneWeight {
        try check(form, weight_bytes, in_features, rows);
        const blocks = rows * (in_features / form.blockValues());
        const sizes = form.planeBytes();

        var staging: [planes_max]HostBuffer = @splat(.{ .ctx = ctx });
        defer for (&staging) |*s| {
            s.deinit();
        };

        var outs: [planes_max][]u8 = @splat(&.{});
        for (sizes, 0..) |bytes, i| {
            try staging[i].ensure(blocks * bytes);
            outs[i] = staging[i].sliceTyped(u8, blocks * bytes);
        }
        splitPlanes(form, weight_bytes[0 .. blocks * form.blockBytes()], outs[0..sizes.len]);

        var device: [planes_max]DeviceBuffer = @splat(.{ .ctx = ctx });
        errdefer for (&device) |*d| {
            d.deinit();
        };

        var copies: [planes_max]Copy = undefined; // entries 0..sizes.len written by the loop
        for (sizes, 0..) |bytes, i| {
            try device[i].ensure(blocks * bytes);
            copies[i] = .{
                .src = staging[i].buffer,
                .dst = device[i].buffer,
                .size = blocks * bytes,
            };
        }
        try runStagingCopies(ctx, copies[0..sizes.len]);

        var weight: PlaneWeight = .{
            .ctx = ctx,
            .form = form,
            .planes = @splat(.{ .buffer = .null_handle, .offset = 0, .range = 0 }),
            .in_features = @intCast(in_features),
            .rows = @intCast(rows),
            .owned = @splat(.null_handle),
        };
        for (sizes, 0..) |bytes, i| {
            weight.planes[i] = .{
                .buffer = device[i].buffer,
                .offset = 0,
                .range = blocks * bytes,
            };
            weight.owned.?[i] = device[i].memory;
        }

        return weight;
    }

    /// Reserve the views in two caller-managed arenas, the d plane in `small_arena` and the other
    /// planes in `quants_arena`, and upload through `stage` in passes of whole rows. The arenas
    /// own the memory, so `deinit` frees nothing.
    pub fn initInArenas(
        ctx: *const vulkan_ctx.Context,
        stage: *UploadStage,
        small_arena: *VramArena,
        quants_arena: *VramArena,
        form: PlaneForm,
        weight_bytes: []const u8,
        in_features: usize,
        rows: usize,
    ) (InitError || VramArena.AllocError)!PlaneWeight {
        try check(form, weight_bytes, in_features, rows);
        const row_blocks = in_features / form.blockValues();
        const sizes = form.planeBytes();

        var weight: PlaneWeight = .{
            .ctx = ctx,
            .form = form,
            .planes = @splat(.{ .buffer = .null_handle, .offset = 0, .range = 0 }),
            .in_features = @intCast(in_features),
            .rows = @intCast(rows),
        };
        for (sizes, 0..) |bytes, i| {
            const arena = if (i == 0) small_arena else quants_arena;
            weight.planes[i] = try arena.alloc(rows * row_blocks * bytes);
        }

        // The d plane goes through `small`, and the other planes share `quants` in plane order.
        var quant_row_bytes: usize = 0;
        for (sizes[1..]) |bytes| {
            quant_row_bytes += row_blocks * bytes;
        }
        // A whole form has no part after the first, so the quants stage takes no bytes.
        const small_rows = stage.small.capacity / (row_blocks * sizes[0]);
        const rows_max = if (quant_row_bytes == 0)
            small_rows
        else
            @min(small_rows, stage.quants.capacity / quant_row_bytes);
        std.debug.assert(rows_max >= 1);

        var walk = kv_budget.ChunkWalk.init(rows, rows_max);
        var passes: u64 = 0;
        while (walk.next()) |chunk| : (passes += 1) {
            const first: usize = @intCast(chunk.offset);
            const n: usize = @intCast(chunk.len);
            const blocks = n * row_blocks;
            var outs: [planes_max][]u8 = @splat(&.{});
            outs[0] = stage.small.sliceTyped(u8, blocks * sizes[0]);
            const quants = stage.quants.sliceTyped(u8, n * quant_row_bytes);
            var at: usize = 0;
            for (sizes[1..], 1..) |bytes, i| {
                outs[i] = quants[at..][0 .. blocks * bytes];
                at += blocks * bytes;
            }

            const src = weight_bytes[first * row_blocks * form.blockBytes() ..];
            splitPlanes(form, src[0 .. blocks * form.blockBytes()], outs[0..sizes.len]);

            var copies: [planes_max]Copy = undefined; // entries 0..sizes.len written below
            var src_at: usize = 0;
            for (sizes, 0..) |bytes, i| {
                const host = if (i == 0) stage.small.buffer else stage.quants.buffer;
                copies[i] = .{
                    .src = host,
                    .dst = weight.planes[i].buffer,
                    .size = blocks * bytes,
                    .src_offset = if (i == 0) 0 else src_at,
                    .dst_offset = weight.planes[i].offset + first * row_blocks * bytes,
                };
                if (i > 0) {
                    src_at += blocks * bytes;
                }
            }
            try runStagingCopies(ctx, copies[0..sizes.len]);
        }

        std.debug.assert(passes == kv_budget.ChunkWalk.count(rows, rows_max));
        return weight;
    }

    pub fn deinit(self: *PlaneWeight) void {
        const memory = self.owned orelse return;
        for (self.form.planeBytes(), 0..) |_, i| {
            self.ctx.vkd.destroyBuffer(self.ctx.device, self.planes[i].buffer, null);
            self.ctx.vkd.freeMemory(self.ctx.device, memory[i], null);
        }
        self.owned = null;
    }

    /// The view of plane `i`.
    pub fn plane(self: *const PlaneWeight, i: usize) vk.DescriptorBufferInfo {
        std.debug.assert(i < self.form.planeBytes().len);
        std.debug.assert(self.planes[i].range >= 1);
        return self.planes[i];
    }

    /// Refuse a row that does not fill whole blocks, or a tensor smaller than its shape.
    fn check(
        form: PlaneForm,
        weight_bytes: []const u8,
        in_features: usize,
        rows: usize,
    ) error{ InFeaturesNotWholeBlocks, WeightSizeMismatch }!void {
        std.debug.assert(rows >= 1);
        if (in_features == 0 or in_features % form.blockValues() != 0) {
            return error.InFeaturesNotWholeBlocks;
        }

        const row_bytes = in_features / form.blockValues() * form.blockBytes();
        if (weight_bytes.len < rows * row_bytes) return error.WeightSizeMismatch;
    }
};

// -- api --------------------------------------------------------------------

/// Split the blocks of `src` into the planes `outs`, d plane first. Block b puts field i at
/// `outs[i][b * planeBytes()[i] ..]`. Every byte of `src` lands in one plane once. A whole form
/// copies `src` into its one part.
pub fn splitPlanes(form: PlaneForm, src: []const u8, outs: []const []u8) void {
    const sizes = form.planeBytes();
    std.debug.assert(outs.len == sizes.len);
    std.debug.assert(src.len % form.blockBytes() == 0);
    const blocks = src.len / form.blockBytes();
    for (outs, sizes) |out, bytes| {
        std.debug.assert(out.len == blocks * bytes);
    }

    if (form.isWhole()) {
        @memcpy(outs[0], src);
        return;
    }

    for (0..blocks) |b| {
        const block = src[b * form.blockBytes() ..][0..form.blockBytes()];
        outs[0][b * 2 ..][0..2].* = block[form.dOffset()..][0..2].*;
        switch (form) {
            .iq2_xxs => for (0..8) |g| {
                const group = block[2 + 8 * g ..][0..8];
                outs[1][b * 32 + 4 * g ..][0..4].* = group[0..4].*;
                outs[2][b * 32 + 4 * g ..][0..4].* = group[4..8].*;
            },
            .iq4_nl => outs[1][b * 16 ..][0..16].* = block[2..18].*,
            .q6_k => {
                outs[1][b * 128 ..][0..128].* = block[0..128].*;
                outs[2][b * 64 ..][0..64].* = block[128..192].*;
                outs[3][b * 16 ..][0..16].* = block[192..208].*;
            },
            .q4_k, .q5_k => unreachable,
        }
    }
}

/// The source byte of byte `at` of plane `i` of a split: the block and the offset in the block.
/// It is the inverse of `splitPlanes`, and the tests read it.
pub fn planeSource(form: PlaneForm, i: usize, at: usize) struct { block: usize, offset: usize } {
    const sizes = form.planeBytes();
    std.debug.assert(i < sizes.len);
    const block = at / sizes[i];
    const within = at % sizes[i];
    if (form.isWhole()) return .{ .block = block, .offset = within };

    const offset = switch (i) {
        0 => form.dOffset() + within,
        else => switch (form) {
            .iq2_xxs => 2 + 8 * (within / 4) + 4 * (i - 1) + within % 4,
            .iq4_nl => 2 + within,
            .q6_k => @as(usize, switch (i) {
                1 => 0,
                2 => 128,
                else => 192,
            }) + within,
            .q4_k, .q5_k => unreachable,
        },
    };
    std.debug.assert(offset < form.blockBytes());
    return .{ .block = block, .offset = offset };
}

// -- tests ------------------------------------------------------------------

test "splitPlanes: every byte of a block lands in one plane once, at planeSource" {
    inline for (comptime std.enums.values(PlaneForm)) |form| {
        const blocks = 3;
        var src: [blocks * form.blockBytes()]u8 = undefined;
        // Each byte holds its own index, so a plane byte names its source.
        for (&src, 0..) |*byte, i| {
            byte.* = @truncate(i * 7 + 1);
        }

        const sizes = comptime form.planeBytes();
        var storage: [blocks * form.blockBytes()]u8 = undefined;
        var outs: [sizes.len][]u8 = undefined;
        var at: usize = 0;
        for (sizes, 0..) |bytes, i| {
            outs[i] = storage[at..][0 .. blocks * bytes];
            at += blocks * bytes;
        }
        splitPlanes(form, &src, &outs);

        var seen: [src.len]bool = @splat(false);
        for (outs, 0..) |out, i| {
            for (out, 0..) |byte, j| {
                const source = planeSource(form, i, j);
                const index = source.block * form.blockBytes() + source.offset;
                try std.testing.expect(!seen[index]);
                seen[index] = true;
                try std.testing.expectEqual(src[index], byte);
            }
        }
        try std.testing.expect(std.mem.allEqual(bool, &seen, true));
    }
}
