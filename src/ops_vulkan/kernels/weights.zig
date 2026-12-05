//! The resident Q8_0, Q4_0, Q2_0, and F32 weights of the Vulkan backend, and the bulk upload that
//! fills them.
//!
//! Resident weights. Each weight becomes one `Q80Weight` at model-load time and stays in VRAM for
//! the life of the model. A per-call re-upload costs too much: the lm_head alone is about 27 MB.
//! Every quant kernel reads the same scales-plus-quants layout. The repack turns each GGUF
//! block (a 2-byte f16 scale and the packed values of 32 or 64 weights) into two flat arrays:
//! scales by `(j, blk)` and quants by `(j, p)`. The copy keeps every bit pattern, which the
//! bit-exact match against the CPU kernel needs, so never reorder bytes. An F32 weight holds its
//! values in the scales view and needs no repack.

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

// -- constants --------------------------------------------------------------

/// Q8_0, Q4_0, and Q2_0 block layout, in lockstep with `src/core/dtype.zig` and the CPU decoder in
/// `ops/naive.zig`.
pub const q8_0_block_elems: usize = 32;

pub const q8_0_block_bytes: usize = 2 + q8_0_block_elems; // f16 scale + 32 i8 quants

const q4_0_block_elems: usize = 32;

const q4_0_packed_bytes: usize = 16; // 32 weights at 4 bits = 16 bytes

pub const q4_0_block_bytes: usize = 2 + q4_0_packed_bytes; // f16 scale + 16 packed

pub const q2_0_block_elems: usize = 64;

const q2_0_packed_bytes: usize = 16; // 64 weights at 2 bits = 16 bytes

pub const q2_0_block_bytes: usize = 2 + q2_0_packed_bytes; // f16 scale + 16 code bytes

// -- types ------------------------------------------------------------------

/// A GPU-resident Q8_0 weight matrix: the f16 scales, the packed quants, and the dimensions. A
/// caller builds it once from a CPU-side weight blob, and the matmul kernels read it many times.
pub const Q80Weight = struct {
    ctx: *const vulkan_ctx.Context,
    /// Device-local view in the shape of a descriptor write, in an arena or in the buffers of
    /// `owned`.
    scales: vk.DescriptorBufferInfo,
    quants: vk.DescriptorBufferInfo,
    in_features: u32,
    out_features: u32,
    /// The memory that `init` allocated and that `deinit` frees. Null means that the caller's
    /// arenas own it.
    owned: ?Owned = null,

    pub const Owned = struct {
        scales_memory: vk.DeviceMemory,
        quants_memory: vk.DeviceMemory,
    };

    pub const InitError = error{
        InFeaturesNotMultipleOf32,
        InFeaturesNotMultipleOf64,
        WeightSizeMismatch,
        NoSuitableMemoryType,
    } ||
        vk.DeviceWrapper.CreateBufferError ||
        vk.DeviceWrapper.AllocateMemoryError ||
        vk.DeviceWrapper.BindBufferMemoryError ||
        vk.DeviceWrapper.MapMemoryError ||
        vk.DeviceWrapper.AllocateCommandBuffersError ||
        vk.DeviceWrapper.BeginCommandBufferError ||
        vk.DeviceWrapper.EndCommandBufferError ||
        vk.DeviceWrapper.QueueSubmitError ||
        SubmitError;

    /// Build a weight with its own device memory: 2 buffers and 2 memory objects. Use it for
    /// one-off uses: the bench and the per-op tests. A bulk upload takes
    /// `initInArenas`, about 10 device allocations in total.
    pub fn init(
        ctx: *const vulkan_ctx.Context,
        weight_bytes: []const u8,
        in_features: usize,
        out_features: usize,
    ) InitError!Q80Weight {
        return initOwned(ctx, .q8_0, weight_bytes, in_features, out_features);
    }

    /// The Q4_0 form of `init`. The quants buffer holds 16 bytes of 4-bit nibbles per block, half
    /// the Q8_0 size. `weight_bytes` is a Q4_0 tensor, and the Q4_0 forms of `LinearReduce` and
    /// `LinearBatch` extract the nibbles.
    pub fn initQ40(
        ctx: *const vulkan_ctx.Context,
        weight_bytes: []const u8,
        in_features: usize,
        out_features: usize,
    ) InitError!Q80Weight {
        return initOwned(ctx, .q4_0, weight_bytes, in_features, out_features);
    }

    /// The Q2_0 form of `init`. The quants buffer holds the 16 code bytes of each 64-weight block,
    /// which the Q2_0 kernels read as 4 code words.
    pub fn initQ20(
        ctx: *const vulkan_ctx.Context,
        weight_bytes: []const u8,
        in_features: usize,
        out_features: usize,
    ) InitError!Q80Weight {
        return initOwned(ctx, .q2_0, weight_bytes, in_features, out_features);
    }

    /// A row-major f32 weight with its own device memory, for the F32 reduce of the per-op tests.
    /// The weight sits in `scales`, and `quants` views the same buffer, because the F32 kernel
    /// reads no quants and the set layout needs a valid buffer there.
    pub fn initF32(
        ctx: *const vulkan_ctx.Context,
        weight: []const f32,
        in_features: usize,
        out_features: usize,
    ) InitError!Q80Weight {
        if (weight.len != in_features * out_features) return error.WeightSizeMismatch;
        std.debug.assert(weight.len >= 1);

        const bytes: vk.DeviceSize = @intCast(weight.len * @sizeOf(f32));
        var staging: HostBuffer = .{ .ctx = ctx };
        defer staging.deinit();

        try staging.ensure(bytes);
        @memcpy(staging.sliceTyped(f32, weight.len), weight);

        var db: DeviceBuffer = .{ .ctx = ctx };
        errdefer db.deinit();

        try db.ensure(bytes);
        const copies = [_]Copy{.{ .src = staging.buffer, .dst = db.buffer, .size = bytes }};
        try runStagingCopies(ctx, &copies);

        const view: vk.DescriptorBufferInfo = .{ .buffer = db.buffer, .offset = 0, .range = bytes };
        return .{
            .ctx = ctx,
            .scales = view,
            .quants = view,
            .in_features = @intCast(in_features),
            .out_features = @intCast(out_features),
            .owned = .{ .scales_memory = db.memory, .quants_memory = .null_handle },
        };
    }

    /// Sub-allocate scales and quants from two caller-managed arenas and upload through `stage`.
    /// This weight stores views only, so `deinit` frees nothing for it. The arenas free everything
    /// at their own `deinit`.
    pub fn initInArenas(
        ctx: *const vulkan_ctx.Context,
        stage: *UploadStage,
        scales_arena: *VramArena,
        quants_arena: *VramArena,
        weight_bytes: []const u8,
        in_features: usize,
        out_features: usize,
    ) (InitError || VramArena.AllocError)!Q80Weight {
        const arenas: Arenas = .{ .scales = scales_arena, .quants = quants_arena };
        return initArenas(ctx, stage, arenas, .q8_0, weight_bytes, in_features, out_features);
    }

    /// The Q4_0 form of `initInArenas`, the arena upload of a fused runner. The quants buffer
    /// holds 16 bytes of 4-bit nibbles per block. `weight_bytes` is a Q4_0 tensor.
    pub fn initInArenasQ40(
        ctx: *const vulkan_ctx.Context,
        stage: *UploadStage,
        scales_arena: *VramArena,
        quants_arena: *VramArena,
        weight_bytes: []const u8,
        in_features: usize,
        out_features: usize,
    ) (InitError || VramArena.AllocError)!Q80Weight {
        const arenas: Arenas = .{ .scales = scales_arena, .quants = quants_arena };
        return initArenas(ctx, stage, arenas, .q4_0, weight_bytes, in_features, out_features);
    }

    /// The Q2_0 form of `initInArenas`. The quants buffer holds the 16 code bytes of each block.
    pub fn initInArenasQ20(
        ctx: *const vulkan_ctx.Context,
        stage: *UploadStage,
        scales_arena: *VramArena,
        quants_arena: *VramArena,
        weight_bytes: []const u8,
        in_features: usize,
        out_features: usize,
    ) (InitError || VramArena.AllocError)!Q80Weight {
        const arenas: Arenas = .{ .scales = scales_arena, .quants = quants_arena };
        return initArenas(ctx, stage, arenas, .q2_0, weight_bytes, in_features, out_features);
    }

    /// The two arenas of `initArenas`.
    const Arenas = struct {
        scales: *VramArena,
        quants: *VramArena,
    };

    /// The owned weight of `form`: repack into host staging, then copy to two device buffers.
    fn initOwned(
        ctx: *const vulkan_ctx.Context,
        comptime form: UploadStage.Form,
        weight_bytes: []const u8,
        in_features: usize,
        out_features: usize,
    ) InitError!Q80Weight {
        try form.check(weight_bytes, in_features, out_features);

        // Repack the weight into host staging.
        const scales_bytes: vk.DeviceSize = @intCast(out_features * form.scaleBytes(in_features));
        const quants_bytes: vk.DeviceSize = @intCast(out_features * form.quantBytes(in_features));

        var staging_scales: HostBuffer = .{ .ctx = ctx };
        defer staging_scales.deinit();

        var staging_quants: HostBuffer = .{ .ctx = ctx };
        defer staging_quants.deinit();

        try staging_scales.ensure(scales_bytes);
        try staging_quants.ensure(quants_bytes);
        form.repack()(
            weight_bytes,
            in_features,
            out_features,
            staging_scales.sliceTyped(u8, @intCast(scales_bytes)),
            staging_quants.sliceTyped(u8, @intCast(quants_bytes)),
        );

        // Allocate the device buffers.
        var scales_db: DeviceBuffer = .{ .ctx = ctx };
        errdefer scales_db.deinit();

        var quants_db: DeviceBuffer = .{ .ctx = ctx };
        errdefer quants_db.deinit();

        try scales_db.ensure(scales_bytes);
        try quants_db.ensure(quants_bytes);

        // Upload the repacked bytes.
        const copies = [_]Copy{
            .{ .src = staging_scales.buffer, .dst = scales_db.buffer, .size = scales_bytes },
            .{ .src = staging_quants.buffer, .dst = quants_db.buffer, .size = quants_bytes },
        };
        try runStagingCopies(ctx, &copies);

        return .{
            .ctx = ctx,
            .scales = .{ .buffer = scales_db.buffer, .offset = 0, .range = scales_bytes },
            .quants = .{ .buffer = quants_db.buffer, .offset = 0, .range = quants_bytes },
            .in_features = @intCast(in_features),
            .out_features = @intCast(out_features),
            .owned = .{
                .scales_memory = scales_db.memory,
                .quants_memory = quants_db.memory,
            },
        };
    }

    /// The arena weight of `form`: reserve the views, then repack and upload the weights of each
    /// output into them.
    fn initArenas(
        ctx: *const vulkan_ctx.Context,
        stage: *UploadStage,
        arenas: Arenas,
        comptime form: UploadStage.Form,
        weight_bytes: []const u8,
        in_features: usize,
        out_features: usize,
    ) (InitError || VramArena.AllocError)!Q80Weight {
        try form.check(weight_bytes, in_features, out_features);

        const scales_bytes: vk.DeviceSize = @intCast(out_features * form.scaleBytes(in_features));
        const quants_bytes: vk.DeviceSize = @intCast(out_features * form.quantBytes(in_features));
        const scales_view = try arenas.scales.alloc(scales_bytes);
        const quants_view = try arenas.quants.alloc(quants_bytes);
        const views: UploadStage.Views = .{ .scales = scales_view, .quants = quants_view };
        try stage.uploadOutputs(ctx, form, weight_bytes, in_features, out_features, views);

        return .{
            .ctx = ctx,
            .scales = scales_view,
            .quants = quants_view,
            .in_features = @intCast(in_features),
            .out_features = @intCast(out_features),
            // The arenas own the memory, so `owned` stays null.
        };
    }

    pub fn deinit(self: *Q80Weight) void {
        if (self.owned) |o| {
            self.ctx.vkd.destroyBuffer(self.ctx.device, self.scales.buffer, null);
            self.ctx.vkd.freeMemory(self.ctx.device, o.scales_memory, null);
            // An F32 weight views one buffer twice and owns no quants memory.
            if (o.quants_memory != .null_handle) {
                self.ctx.vkd.destroyBuffer(self.ctx.device, self.quants.buffer, null);
                self.ctx.vkd.freeMemory(self.ctx.device, o.quants_memory, null);
            }
            self.owned = null;
        }
    }
};

/// The one host buffer pair of a bulk weight upload. `small` stages the f16 scales and the f32
/// vectors, and `quants` stages the quants. The caller sizes the pair once and frees it after the
/// last weight. A matrix past the pair uploads in passes over the weights of whole outputs.
pub const UploadStage = struct {
    small: HostBuffer,
    quants: HostBuffer,

    /// The two arena views of one matrix.
    const Views = struct {
        scales: VramArena.View,
        quants: VramArena.View,
    };

    /// The block form of a repacked matrix.
    const Form = enum {
        q8_0,
        q4_0,
        q2_0,

        /// The weights of one block.
        fn blockValues(form: Form) usize {
            return switch (form) {
                .q8_0 => q8_0_block_elems,
                .q4_0 => q4_0_block_elems,
                .q2_0 => q2_0_block_elems,
            };
        }

        /// The quant bytes of one block, after its 2-byte scale.
        fn packedBytes(form: Form) usize {
            return switch (form) {
                .q8_0 => q8_0_block_elems,
                .q4_0 => q4_0_packed_bytes,
                .q2_0 => q2_0_packed_bytes,
            };
        }

        /// The scale bytes of one output of `in_features` weights.
        fn scaleBytes(form: Form, in_features: usize) usize {
            return in_features / form.blockValues() * 2;
        }

        /// The quant bytes of one output of `in_features` weights.
        fn quantBytes(form: Form, in_features: usize) usize {
            return in_features / form.blockValues() * form.packedBytes();
        }

        /// Refuse a weight that does not fill whole blocks, or a tensor smaller than its shape.
        fn check(
            form: Form,
            weight_bytes: []const u8,
            in_features: usize,
            out_features: usize,
        ) error{ InFeaturesNotMultipleOf32, InFeaturesNotMultipleOf64, WeightSizeMismatch }!void {
            if (in_features % form.blockValues() != 0) {
                return if (form.blockValues() == 64)
                    error.InFeaturesNotMultipleOf64
                else
                    error.InFeaturesNotMultipleOf32;
            }

            const output_bytes = in_features / form.blockValues() * (2 + form.packedBytes());
            if (weight_bytes.len < out_features * output_bytes) return error.WeightSizeMismatch;
        }

        fn repack(comptime form: Form) fn ([]const u8, usize, usize, []u8, []u8) void {
            return switch (form) {
                .q8_0 => repackQ80ToScalesQuants,
                .q4_0 => repackQ40ToScalesQuants,
                .q2_0 => repackQ20ToScalesQuants,
            };
        }
    };

    pub fn init(ctx: *const vulkan_ctx.Context) UploadStage {
        return .{ .small = .{ .ctx = ctx }, .quants = .{ .ctx = ctx } };
    }

    pub fn deinit(self: *UploadStage) void {
        self.quants.deinit();
        self.small.deinit();
    }

    /// Create both buffers. A failure leaves `deinit` to free what it created.
    pub fn ensure(self: *UploadStage, small_bytes: u64, quants_bytes: u64) !void {
        std.debug.assert(small_bytes >= 1);
        std.debug.assert(quants_bytes >= 1);

        try self.small.ensure(small_bytes);
        try self.quants.ensure(quants_bytes);
    }

    /// Repack the weights of the outputs of one matrix into the pair and copy them to `views`, one
    /// submit per pass. Output r starts at r times its byte size in each view. A pass of outputs
    /// thus lands at the offset of its first output, and the views get the bytes of a single pass.
    fn uploadOutputs(
        self: *UploadStage,
        ctx: *const vulkan_ctx.Context,
        comptime form: Form,
        weight_bytes: []const u8,
        in_features: usize,
        out_features: usize,
        views: Views,
    ) SubmitError!void {
        const repack = comptime form.repack();
        std.debug.assert(in_features % form.blockValues() == 0);
        const quant_bytes_per_output = form.quantBytes(in_features);
        const scale_bytes_per_output = form.scaleBytes(in_features);
        const src_bytes_per_output = scale_bytes_per_output + quant_bytes_per_output;
        std.debug.assert(views.scales.range == out_features * scale_bytes_per_output);
        std.debug.assert(views.quants.range == out_features * quant_bytes_per_output);

        // A pass holds the most whole outputs that both buffers fit.
        const outputs_max = @min(
            self.small.capacity / scale_bytes_per_output,
            self.quants.capacity / quant_bytes_per_output,
        );
        std.debug.assert(outputs_max >= 1);

        var walk = kv_budget.ChunkWalk.init(out_features, outputs_max);
        var passes: u64 = 0;
        while (walk.next()) |chunk| : (passes += 1) {
            const first: usize = @intCast(chunk.offset);
            const n: usize = @intCast(chunk.len);
            repack(
                weight_bytes[first * src_bytes_per_output ..][0 .. n * src_bytes_per_output],
                in_features,
                n,
                self.small.sliceTyped(u8, n * scale_bytes_per_output),
                self.quants.sliceTyped(u8, n * quant_bytes_per_output),
            );
            const copies = [_]Copy{
                .{
                    .src = self.small.buffer,
                    .dst = views.scales.buffer,
                    .size = n * scale_bytes_per_output,
                    .dst_offset = views.scales.offset + first * scale_bytes_per_output,
                },
                .{
                    .src = self.quants.buffer,
                    .dst = views.quants.buffer,
                    .size = n * quant_bytes_per_output,
                    .dst_offset = views.quants.offset + first * quant_bytes_per_output,
                },
            };
            try runStagingCopies(ctx, &copies);
        }

        std.debug.assert(passes == kv_budget.ChunkWalk.count(out_features, outputs_max));
    }
};

// -- helpers ----------------------------------------------------------------

/// Repack a Q8_0 weight matrix from the interleaved GGUF layout into two flat arrays. See
/// "Resident weights" in the header. Do not reorder bytes here.
fn repackQ80ToScalesQuants(
    weight_data: []const u8,
    in_features: usize,
    out_features: usize,
    scales_out: []u8,
    quants_out: []u8,
) void {
    const blocks_per_output = in_features / q8_0_block_elems;
    const output_bytes = blocks_per_output * q8_0_block_bytes;
    std.debug.assert(scales_out.len >= out_features * blocks_per_output * 2);
    std.debug.assert(quants_out.len >= out_features * in_features);
    for (0..out_features) |j| {
        const output_off = j * output_bytes;
        for (0..blocks_per_output) |blk| {
            const blk_off = output_off + blk * q8_0_block_bytes;
            // 2 bytes of f16 scale -> scales_out at j * blocks_per_output + blk.
            const scales_idx = (j * blocks_per_output + blk) * 2;
            scales_out[scales_idx + 0] = weight_data[blk_off + 0];
            scales_out[scales_idx + 1] = weight_data[blk_off + 1];
            // 32 bytes of i8 quants -> quants_out at j * in_features + blk * 32.
            const quants_idx = j * in_features + blk * q8_0_block_elems;
            @memcpy(
                quants_out[quants_idx..][0..q8_0_block_elems],
                weight_data[blk_off + 2 ..][0..q8_0_block_elems],
            );
        }
    }
}

/// The Q4_0 form of `repackQ80ToScalesQuants`. An output holds `in/32` blocks of a 2-byte f16
/// scale plus 16 packed bytes. The packed bytes keep every bit pattern, and the shader extracts the
/// nibbles in the layout of the CPU kernel.
fn repackQ40ToScalesQuants(
    weight_data: []const u8,
    in_features: usize,
    out_features: usize,
    scales_out: []u8,
    quants_out: []u8,
) void {
    const blocks_per_output = in_features / q4_0_block_elems;
    const output_bytes = blocks_per_output * q4_0_block_bytes;
    std.debug.assert(scales_out.len >= out_features * blocks_per_output * 2);
    std.debug.assert(quants_out.len >= out_features * (in_features / 2));
    for (0..out_features) |j| {
        const output_off = j * output_bytes;
        for (0..blocks_per_output) |blk| {
            const blk_off = output_off + blk * q4_0_block_bytes;
            const scales_idx = (j * blocks_per_output + blk) * 2;
            scales_out[scales_idx + 0] = weight_data[blk_off + 0];
            scales_out[scales_idx + 1] = weight_data[blk_off + 1];
            // 16 packed bytes -> quants_out at j * (in/2) + blk * 16.
            const quants_idx = j * (in_features / 2) + blk * q4_0_packed_bytes;
            @memcpy(
                quants_out[quants_idx..][0..q4_0_packed_bytes],
                weight_data[blk_off + 2 ..][0..q4_0_packed_bytes],
            );
        }
    }
}

/// The Q2_0 form of `repackQ40ToScalesQuants`. An output holds `in/64` blocks of a 2-byte f16 scale
/// plus 16 code bytes. A kernel reads the code bytes of a block as 4 little-endian words, so code
/// 16w + c of the block sits at bits 2c and 2c + 1 of word w.
fn repackQ20ToScalesQuants(
    weight_data: []const u8,
    in_features: usize,
    out_features: usize,
    scales_out: []u8,
    quants_out: []u8,
) void {
    std.debug.assert(in_features % q2_0_block_elems == 0);
    const blocks_per_output = in_features / q2_0_block_elems;
    const output_bytes = blocks_per_output * q2_0_block_bytes;
    const quant_bytes = blocks_per_output * q2_0_packed_bytes;
    std.debug.assert(scales_out.len >= out_features * blocks_per_output * 2);
    std.debug.assert(quants_out.len >= out_features * quant_bytes);
    for (0..out_features) |j| {
        const output_off = j * output_bytes;
        for (0..blocks_per_output) |blk| {
            const blk_off = output_off + blk * q2_0_block_bytes;
            const scales_idx = (j * blocks_per_output + blk) * 2;
            scales_out[scales_idx + 0] = weight_data[blk_off + 0];
            scales_out[scales_idx + 1] = weight_data[blk_off + 1];
            const quants_idx = j * quant_bytes + blk * q2_0_packed_bytes;
            @memcpy(
                quants_out[quants_idx..][0..q2_0_packed_bytes],
                weight_data[blk_off + 2 ..][0..q2_0_packed_bytes],
            );
        }
    }
}

// -- tests ------------------------------------------------------------------

test "repackQ20ToScalesQuants: each code word holds the codes of the file bytes in order" {
    // The GDN gate shape of Bonsai-27B is too wide for a quick test, so 3 outputs of 5 blocks
    // keep an odd block count and a row stride that is no power of two.
    const k = 5 * q2_0_block_elems;
    const n = 3;
    var file: [n * (k / q2_0_block_elems) * q2_0_block_bytes]u8 = undefined;
    var prng: std.Random.DefaultPrng = .init(0x9200);
    prng.random().bytes(&file);

    var scales: [n * (k / q2_0_block_elems) * 2]u8 = undefined;
    var quants: [n * k / 4]u8 = undefined;
    repackQ20ToScalesQuants(&file, k, n, &scales, &quants);

    const words: [*]align(1) const u32 = @ptrCast(&quants);
    for (0..n) |j| {
        for (0..k / q2_0_block_elems) |blk| {
            const block = file[(j * (k / q2_0_block_elems) + blk) * q2_0_block_bytes ..];
            const at = (j * (k / q2_0_block_elems) + blk) * 2;
            try std.testing.expectEqualSlices(u8, block[0..2], scales[at..][0..2]);

            // Code i of the block, as the CPU reads it from the file and as a shader reads it
            // from the plane.
            for (0..q2_0_block_elems) |i| {
                const file_code: u2 = @truncate(block[2 + i / 4] >> @intCast(2 * (i % 4)));
                const w = std.mem.littleToNative(u32, words[(j * k + blk * 64 + i) / 16]);
                const plane_code: u2 = @truncate(w >> @intCast(2 * (i % 16)));
                try std.testing.expectEqual(file_code, plane_code);
            }
        }
    }
}
