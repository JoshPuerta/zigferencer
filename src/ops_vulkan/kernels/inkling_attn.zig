//! The attention of the Inkling-2 family on the device: the REL_BIAS split pass of
//! `attention_split.comp` and the REL_BIAS merge of `attention_merge.comp`, over every row of a
//! visit in one dispatch each. The two passes compute `inkling.relBiasAttention` with the bias
//! table on the fly and the output gate of the runner, `o * sigmoid(gate)`.
//!
//! Rows. Each row reads (slot, pos) from the row table of the step, the same `StepRowRecord`
//! table as the prep. Its span, its split count (`attn_split.relSplitCount`), and its tiles depend
//! on its position and the window alone. So row i of a dispatch gets the bits of a dispatch of row
//! i alone, and a ring that wraps gives the bits of a ring that never wraps.
//!
//! Bounds. The shaders trust the push constants and the table, and they drive the record writes.
//! `check` verifies every index that a shader forms against the element count of its buffer and
//! against 31 bits, before each record, and returns an error for the first rule that breaks. The
//! caller passes the host copy of the table and the element counts of the bound buffers. The
//! device table must be that host copy, and nothing must edit it after `check`.
//!
//! Barriers. The runner records a shader barrier between the KV write of the prep and the split
//! pass, and between the split pass and the merge, as for the other record forms. `run` records
//! both passes and the barrier between them for a one-shot test.

const std = @import("std");
const vk = @import("vulkan");
const limits = @import("../../core/limits.zig");
const op_requires = @import("../../core/op_requires.zig");
const attn_split = @import("../../core/attn_split.zig");
const vulkan_ctx = @import("../vulkan_ctx.zig");

const spirv = @import("spirv.zig");
const max_workgroups_x = @import("pipeline.zig").max_workgroups_x;
const Pipeline = @import("pipeline.zig").Pipeline;
const updateStorageBindings = @import("pipeline.zig").updateStorageBindings;
const HostBuffer = @import("memory.zig").HostBuffer;
const OneShot = @import("submit.zig").OneShot;
const StepRowRecord = @import("inkling.zig").StepRowRecord;
const VecAdd = @import("elementwise.zig").VecAdd;

const assert = std.debug.assert;
const log = std.log.scoped(.gpu);

// -- constants --------------------------------------------------------------

/// Lanes of a merge workgroup, the `local_size_x` of `attention_merge.comp`.
const merge_lanes: u32 = 64;

/// The staged buffers of a one-shot run: the 8 split bindings, then the output and the gate.
const staged_max = 10;

// -- types ------------------------------------------------------------------

/// The refusals of `check` and `guardHeads`. Each names the rule that a caller broke.
pub const CheckError = error{
    AttentionHeadDimUnsupported,
    AttentionHeadsUnsupported,
    AttentionShape,
    AttentionRowTable,
    AttentionView,
    AttentionBufferShort,
    AttentionIndexOverflow,
};

/// The split and merge passes of the Inkling attention, for one KV element type.
pub const InklingAttention = struct {
    ctx: *const vulkan_ctx.Context,
    kv: Kv,
    split: Pipeline,
    merge: Pipeline,
    split_shot: OneShot,
    merge_shot: OneShot,
    bufs: [staged_max]HostBuffer,

    /// Bindings of a split set: q, K, V, the records, the rows, r, the sinks, the bias tensor.
    pub const split_bindings: u32 = 8;
    /// Bindings of a merge set: the records, the output, the rows, the gate.
    pub const merge_bindings: u32 = 4;

    pub const requires: op_requires.OpRequires = .{
        .arch = .any,
        .runtime = .vulkan,
        // The test file holds each output within the derived bound of the fold, and the worst
        // error stays under this share of the largest output.
        .tolerance = .{ .relative = 1e-3 },
    };

    /// The KV element type of the regions, one split blob each.
    pub const Kv = enum { f32, f16 };

    /// Must match the REL_BIAS `Params` block of `attention_split.comp`.
    pub const SplitPush = extern struct {
        n_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        rank: u32,
        extent: u32,
        window: u32,
        slot_rows: u32,
        q_off: u32,
        q_rstride: u32,
        r_off: u32,
        r_rstride: u32,
        sink_off: u32,
        sink_rstride: u32,
        max_splits: u32,
        score_scale: f32,
    };

    /// Must match the REL_BIAS `Params` block of `attention_merge.comp`.
    pub const MergePush = extern struct {
        n_heads: u32,
        head_dim: u32,
        window: u32,
        max_splits: u32,
        out_off: u32,
        out_rstride: u32,
        gate_off: u32,
        gate_rstride: u32,
    };

    /// The head geometry of a visit and its KV regions. `window` is 0 on a global visit.
    /// `max_splits` is the record stride of a row and head, at least the split count of each row.
    pub const Shape = struct {
        n_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        rank: u32,
        extent: u32,
        window: u32,
        slot_rows: u32,
        max_splits: u32 = limits.attn_rel_splits_max,
    };

    /// The element offset and the row stride of each row view. Row z of the step reads its q, r,
    /// sink, and gate rows, and writes its output row, at `off + z * rstride`.
    pub const Views = struct {
        q_off: u32 = 0,
        q_rstride: u32,
        r_off: u32 = 0,
        r_rstride: u32,
        sink_off: u32 = 0,
        sink_rstride: u32,
        gate_off: u32 = 0,
        gate_rstride: u32,
        out_off: u32 = 0,
        out_rstride: u32,
    };

    /// The element counts of the bound buffers. `kv_k` and `kv_v` count the KV elements of the K
    /// and of the V region. The K binding must also start on a 16-byte boundary, which the caller
    /// asserts with `AttentionSplit.assertKBinding`.
    pub const Lengths = struct {
        q: u64,
        kv_k: u64,
        kv_v: u64,
        partials: u64,
        rows: u64,
        r: u64,
        sink: u64,
        rel: u64,
        gate: u64,
        out: u64,
    };

    /// The host inputs of a one-shot run. The KV regions hold `Kv` elements as bytes.
    pub const RunInputs = struct {
        shape: Shape,
        views: Views,
        records: []const StepRowRecord,
        q: []const f32,
        k: []const u8,
        v: []const u8,
        r: []const f32,
        sink: []const f32,
        rel: []const f32,
        gate: []const f32,
        out: []f32,
    };

    pub const InitError = Pipeline.InitError || OneShot.InitError;

    pub const RunError = VecAdd.RunError || CheckError;

    pub fn init(ctx: *const vulkan_ctx.Context, kv: Kv) InitError!InklingAttention {
        const split_spv: []align(@alignOf(u32)) const u8 = switch (kv) {
            .f32 => &spirv.attention_split_rel_spv,
            .f16 => &spirv.attention_split_rel_f16_spv,
        };
        const split = try Pipeline.init(ctx, split_spv, split_bindings, @sizeOf(SplitPush));
        errdefer split.deinit(ctx);

        const merge = try Pipeline.init(
            ctx,
            &spirv.attention_merge_rel_spv,
            merge_bindings,
            @sizeOf(MergePush),
        );
        errdefer merge.deinit(ctx);

        const split_shot = try OneShot.init(ctx, split.set_layout, split_bindings);
        errdefer split_shot.deinit(ctx);

        const merge_shot = try OneShot.init(ctx, merge.set_layout, merge_bindings);
        return .{
            .ctx = ctx,
            .kv = kv,
            .split = split,
            .merge = merge,
            .split_shot = split_shot,
            .merge_shot = merge_shot,
            .bufs = @splat(.{ .ctx = ctx }),
        };
    }

    pub fn deinit(self: *InklingAttention) void {
        for (&self.bufs) |*b| {
            b.deinit();
        }

        self.merge_shot.deinit(self.ctx);
        self.split_shot.deinit(self.ctx);
        self.merge.deinit(self.ctx);
        self.split.deinit(self.ctx);
    }

    /// The score scale of the CPU op, `1 / sqrt(head_dim)` in f32, so each score keeps its bits.
    pub fn scoreScale(head_dim: u32) f32 {
        assert(head_dim >= 1);
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));
        assert(scale > 0);
        return scale;
    }

    /// Record the split pass over the rows of `records`. The caller binds `set` with q, K, V, the
    /// records, the row table, r, the sinks, and the bias tensor.
    pub fn recordSplit(
        self: *const InklingAttention,
        cb: vk.CommandBuffer,
        set: vk.DescriptorSet,
        shape: Shape,
        views: Views,
        records: []const StepRowRecord,
        lens: Lengths,
    ) CheckError!void {
        try check(shape, views, records, lens);
        const push = splitPush(shape, views);
        const group = shape.n_heads / shape.n_kv_heads;
        const groups_x = shape.n_kv_heads * attn_split.queryGroups(group);
        const grid = [3]u32{ groups_x, maxSplitCount(shape, records), @intCast(records.len) };
        recordPass(self.ctx, &self.split, cb, set, std.mem.asBytes(&push), grid);
    }

    /// Record the merge pass over the rows of `records`. The caller binds `set` with the records,
    /// the output, the row table, and the gate, after a barrier behind the split pass.
    pub fn recordMerge(
        self: *const InklingAttention,
        cb: vk.CommandBuffer,
        set: vk.DescriptorSet,
        shape: Shape,
        views: Views,
        records: []const StepRowRecord,
        lens: Lengths,
    ) CheckError!void {
        try check(shape, views, records, lens);
        const push = mergePush(shape, views);
        const chunks = std.math.divCeil(u32, shape.head_dim, merge_lanes) catch unreachable;
        const grid = [3]u32{ shape.n_heads, chunks, @intCast(records.len) };
        recordPass(self.ctx, &self.merge, cb, set, std.mem.asBytes(&push), grid);
    }

    /// Stage every input, record both passes with a barrier between them, submit, wait, and copy
    /// the output back.
    pub fn run(self: *InklingAttention, in: RunInputs) RunError!void {
        const kv_bytes: u64 = if (self.kv == .f16) 2 else 4;
        if (in.k.len != in.v.len or in.k.len % kv_bytes != 0) return error.BuffersLengthMismatch;

        const n_rows: u64 = in.records.len;
        const partials = n_rows * in.shape.n_heads * in.shape.max_splits *
            (@as(u64, in.shape.head_dim) + 2);
        const lens: Lengths = .{
            .q = in.q.len,
            .kv_k = in.k.len / kv_bytes,
            .kv_v = in.v.len / kv_bytes,
            .partials = partials,
            .rows = n_rows,
            .r = in.r.len,
            .sink = in.sink.len,
            .rel = in.rel.len,
            .gate = in.gate.len,
            .out = in.out.len,
        };
        try check(in.shape, in.views, in.records, lens);

        const sources = [staged_max][]const u8{
            std.mem.sliceAsBytes(in.q),
            in.k,
            in.v,
            &.{},
            std.mem.sliceAsBytes(in.records),
            std.mem.sliceAsBytes(in.r),
            std.mem.sliceAsBytes(in.sink),
            std.mem.sliceAsBytes(in.rel),
            &.{},
            std.mem.sliceAsBytes(in.gate),
        };
        const sizes = [staged_max]u64{
            sources[0].len, sources[1].len, sources[2].len, 4 * partials,   sources[4].len,
            sources[5].len, sources[6].len, sources[7].len, 4 * in.out.len, sources[9].len,
        };
        var infos: [staged_max]vk.DescriptorBufferInfo = undefined;
        for (&self.bufs, sources, sizes, &infos) |*buf, src, size, *info| {
            if (size == 0) return error.BuffersLengthMismatch;
            try buf.ensure(size);
            if (src.len > 0) {
                @memcpy(buf.sliceTyped(u8, src.len), src);
            }

            info.* = .{ .buffer = buf.buffer, .offset = 0, .range = size };
        }

        const merge_infos = [merge_bindings]vk.DescriptorBufferInfo{
            infos[3],
            infos[8],
            infos[4],
            infos[9],
        };
        updateStorageBindings(self.ctx, self.split_shot.desc_set, infos[0..split_bindings]);
        updateStorageBindings(self.ctx, self.merge_shot.desc_set, &merge_infos);

        const cb = self.split_shot.cmd_buffer;
        const vkd = self.ctx.vkd;
        try vkd.resetCommandBuffer(cb, .{});
        const begin: vk.CommandBufferBeginInfo = .{ .flags = .{ .one_time_submit_bit = true } };
        try vkd.beginCommandBuffer(cb, &begin);
        try self.recordSplit(cb, self.split_shot.desc_set, in.shape, in.views, in.records, lens);
        // The merge reads the records that the split pass wrote.
        const records_ready = [_]vk.MemoryBarrier{.{
            .src_access_mask = .{ .shader_write_bit = true },
            .dst_access_mask = .{ .shader_read_bit = true },
        }};
        const stage: vk.PipelineStageFlags = .{ .compute_shader_bit = true };
        vkd.cmdPipelineBarrier(cb, stage, stage, .{}, &records_ready, null, null);
        try self.recordMerge(cb, self.merge_shot.desc_set, in.shape, in.views, in.records, lens);
        try vkd.endCommandBuffer(cb);

        const cmds = [_]vk.CommandBuffer{cb};
        const submits = [_]vk.SubmitInfo{
            .{ .command_buffer_count = 1, .p_command_buffers = &cmds },
        };
        try vkd.queueSubmit(self.ctx.queue, &submits, .null_handle);
        try vkd.queueWaitIdle(self.ctx.queue);

        @memcpy(in.out, self.bufs[8].sliceTyped(f32, in.out.len));
    }
};

// -- api --------------------------------------------------------------------

/// The split push of a visit.
pub fn splitPush(
    shape: InklingAttention.Shape,
    views: InklingAttention.Views,
) InklingAttention.SplitPush {
    return .{
        .n_heads = shape.n_heads,
        .n_kv_heads = shape.n_kv_heads,
        .head_dim = shape.head_dim,
        .rank = shape.rank,
        .extent = shape.extent,
        .window = shape.window,
        .slot_rows = shape.slot_rows,
        .q_off = views.q_off,
        .q_rstride = views.q_rstride,
        .r_off = views.r_off,
        .r_rstride = views.r_rstride,
        .sink_off = views.sink_off,
        .sink_rstride = views.sink_rstride,
        .max_splits = shape.max_splits,
        .score_scale = InklingAttention.scoreScale(shape.head_dim),
    };
}

/// The merge push of a visit.
pub fn mergePush(
    shape: InklingAttention.Shape,
    views: InklingAttention.Views,
) InklingAttention.MergePush {
    return .{
        .n_heads = shape.n_heads,
        .head_dim = shape.head_dim,
        .window = shape.window,
        .max_splits = shape.max_splits,
        .out_off = views.out_off,
        .out_rstride = views.out_rstride,
        .gate_off = views.gate_off,
        .gate_rstride = views.gate_rstride,
    };
}

/// The refusals of a head geometry that the split pass cannot take. This function logs nothing,
/// so a test can call it with each bad value.
pub fn headsVerdict(
    head_dim: u32,
    n_heads: u32,
    n_kv_heads: u32,
) error{ AttentionHeadDimUnsupported, AttentionHeadsUnsupported }!void {
    if (!attn_split.headDimFits(head_dim)) return error.AttentionHeadDimUnsupported;
    if (n_kv_heads < 1 or n_heads < n_kv_heads or n_heads % n_kv_heads != 0) {
        return error.AttentionHeadsUnsupported;
    }

    const groups_x = @as(u64, n_kv_heads) * attn_split.queryGroups(n_heads / n_kv_heads);
    if (n_heads > max_workgroups_x or groups_x > max_workgroups_x) {
        return error.AttentionHeadsUnsupported;
    }
}

/// Refuse a model whose heads the split pass cannot take, before the first allocation. A GGUF
/// file is untrusted input, and a ReleaseFast build compiles the asserts out. The Inkling GPU
/// runner must call this with the card values in its `fusedGuard`, before it builds a pipeline.
pub fn guardHeads(
    head_dim: u32,
    n_heads: u32,
    n_kv_heads: u32,
) error{ AttentionHeadDimUnsupported, AttentionHeadsUnsupported }!void {
    headsVerdict(head_dim, n_heads, n_kv_heads) catch |err| {
        log.err(
            "The model has head_dim {d}, {d} heads, and {d} KV heads. GPU attention takes a " ++
                "head_dim that is a multiple of {d} and at most {d}, and a head count that " ++
                "is a multiple of the KV head count and fits the grid. Run this model on a " ++
                "CPU build",
            .{
                head_dim,                     n_heads,                  n_kv_heads,
                limits.attn_head_dim_granule, limits.attn_max_head_dim,
            },
        );
        return err;
    };
}

/// Verify every push constant, every record of the table, and every index that the two shaders
/// form against the buffer lengths and against 31 bits. A caller that gets an error must not
/// record the passes.
pub fn check(
    shape: InklingAttention.Shape,
    views: InklingAttention.Views,
    records: []const StepRowRecord,
    lens: InklingAttention.Lengths,
) CheckError!void {
    try checkShape(shape);
    if (records.len < 1 or records.len > limits.step_rows_max) return error.AttentionRowTable;
    if (records.len > max_workgroups_x or lens.rows < records.len) return error.AttentionRowTable;

    const n_rows: u64 = records.len;
    const kv: u64 = @as(u64, shape.n_kv_heads) * shape.head_dim;
    const q_w: u64 = @as(u64, shape.n_heads) * shape.head_dim;
    // The shaders form each index as a 32-bit product, so each buffer end must stay in 31 bits.
    const index_max = limits.max_kv_index_elems;

    // A slot is a whole region of `slot_rows` KV rows inside the bound K and V buffers.
    const slots = @min(lens.kv_k, lens.kv_v) / (@as(u64, shape.slot_rows) * kv);
    if (slots < 1) return error.AttentionBufferShort;
    if (slots * shape.slot_rows * kv > index_max) return error.AttentionIndexOverflow;
    for (records, 0..) |rec, i| {
        if (rec.slot >= slots or rec.pos >= limits.max_model_ctx) return error.AttentionRowTable;
        const span = attn_split.relSpan(rec.pos, shape.window);
        // Distinct positions of a row need distinct KV rows, and a global region holds `pos`.
        if (span > shape.slot_rows) return error.AttentionRowTable;
        if (shape.window == 0 and rec.pos >= shape.slot_rows) return error.AttentionRowTable;
        if (attn_split.relSplitCount(span) > shape.max_splits) return error.AttentionRowTable;
        // The ring rule: no row of the step reads a ring row that a later row of its slot wrote.
        for (records[0..i]) |before| {
            if (before.slot != rec.slot) continue;
            const lo = @min(before.pos, rec.pos);
            const hi = @max(before.pos, rec.pos);
            if (lo == hi) return error.AttentionRowTable;
            const first_lo = lo + 1 - attn_split.relSpan(lo, shape.window);
            if (hi - first_lo >= shape.slot_rows) return error.AttentionRowTable;
        }
    }

    try checkRowView(n_rows, views.q_off, views.q_rstride, q_w, lens.q);
    const r_w = @as(u64, shape.n_heads) * shape.rank;
    try checkRowView(n_rows, views.r_off, views.r_rstride, r_w, lens.r);
    try checkRowView(n_rows, views.sink_off, views.sink_rstride, shape.n_heads, lens.sink);
    try checkRowView(n_rows, views.gate_off, views.gate_rstride, q_w, lens.gate);
    try checkRowView(n_rows, views.out_off, views.out_rstride, q_w, lens.out);
    const rel_elems = @as(u64, shape.extent) * shape.rank;
    if (rel_elems > lens.rel) return error.AttentionBufferShort;
    if (rel_elems > index_max) return error.AttentionIndexOverflow;

    const records_end = n_rows * shape.n_heads * shape.max_splits * (@as(u64, shape.head_dim) + 2);
    if (records_end > lens.partials) return error.AttentionBufferShort;
    if (records_end > index_max) return error.AttentionIndexOverflow;
}

// -- helpers ----------------------------------------------------------------

fn checkShape(shape: InklingAttention.Shape) CheckError!void {
    try headsVerdict(shape.head_dim, shape.n_heads, shape.n_kv_heads);
    // The split pass stages q in LDS of `attn_max_head_dim` floats and reads K in 16-byte loads.
    const in_range = shape.rank >= 1 and shape.rank <= limits.rel_bias_rank_max and
        shape.extent >= 1 and shape.extent <= limits.max_model_ctx and
        shape.window <= limits.max_model_ctx and
        shape.slot_rows >= 1 and shape.slot_rows <= limits.max_model_ctx and
        shape.max_splits >= 1 and shape.max_splits <= limits.attn_rel_splits_max;
    if (!in_range) return error.AttentionShape;
}

/// Rows `[0, n_rows)` of width `width` at `off + z * rstride` must fit in `len` elements and in
/// 31 bits, and must not overlap when the shader writes them.
fn checkRowView(n_rows: u64, off: u32, rstride: u32, width: u64, len: u64) CheckError!void {
    assert(n_rows >= 1);
    if (width < 1) return error.AttentionShape;
    if (n_rows > 1 and rstride < width) return error.AttentionView;
    const end = @as(u64, off) + (n_rows - 1) * rstride + width;
    if (end > len) return error.AttentionBufferShort;
    if (end > limits.max_kv_index_elems) return error.AttentionIndexOverflow;
}

/// The largest split count of the rows of a step: the y extent of the split grid.
fn maxSplitCount(shape: InklingAttention.Shape, records: []const StepRowRecord) u32 {
    var most: u32 = 1;
    for (records) |rec| {
        most = @max(most, attn_split.relSplitCount(attn_split.relSpan(rec.pos, shape.window)));
    }

    assert(most <= shape.max_splits);
    return most;
}

fn recordPass(
    ctx: *const vulkan_ctx.Context,
    pipeline: *const Pipeline,
    cb: vk.CommandBuffer,
    set: vk.DescriptorSet,
    push: []const u8,
    grid: [3]u32,
) void {
    for (grid) |g| {
        assert(g >= 1);
        assert(g <= max_workgroups_x);
    }
    // The Vulkan minimum of `maxPushConstantsSize` is 128 bytes.
    assert(push.len <= 128);

    const vkd = ctx.vkd;
    vkd.cmdBindPipeline(cb, .compute, pipeline.handle);
    const sets = [_]vk.DescriptorSet{set};
    vkd.cmdBindDescriptorSets(cb, .compute, pipeline.pipeline_layout, 0, &sets, null);
    const len: u32 = @intCast(push.len);
    vkd.cmdPushConstants(cb, pipeline.pipeline_layout, .{ .compute_bit = true }, 0, len, push.ptr);
    vkd.cmdDispatch(cb, grid[0], grid[1], grid[2]);
}

// -- tests ------------------------------------------------------------------

test "push blocks keep the field count of the shader blocks" {
    try std.testing.expectEqual(@as(usize, 15 * 4), @sizeOf(InklingAttention.SplitPush));
    try std.testing.expectEqual(@as(usize, 8 * 4), @sizeOf(InklingAttention.MergePush));
}

/// The Mini window step of four rows in one slot, with lengths that fit it exactly.
const sample = struct {
    const shape: InklingAttention.Shape = .{
        .n_heads = 24,
        .n_kv_heads = 8,
        .head_dim = 128,
        .rank = 16,
        .extent = 1024,
        .window = 1024,
        .slot_rows = 1024 - 1 + 4,
    };
    const views: InklingAttention.Views = .{
        .q_rstride = 24 * 128,
        .r_rstride = 24 * 16,
        .sink_rstride = 24,
        .gate_rstride = 24 * 128,
        .out_rstride = 24 * 128,
    };
    const records = [_]StepRowRecord{
        .{ .slot = 0, .pos = 3000, .tau = 1 },
        .{ .slot = 0, .pos = 3001, .tau = 1 },
        .{ .slot = 0, .pos = 3002, .tau = 1 },
        .{ .slot = 0, .pos = 3003, .tau = 1 },
    };
    const q_len = 4 * 24 * 128;
    const lens: InklingAttention.Lengths = .{
        .q = q_len,
        .kv_k = shape.slot_rows * 8 * 128,
        .kv_v = shape.slot_rows * 8 * 128,
        .partials = 4 * 24 * 32 * 130,
        .rows = 4,
        .r = 4 * 24 * 16,
        .sink = 4 * 24,
        .rel = 1024 * 16,
        .gate = q_len,
        .out = q_len,
    };
};

fn expectRefusal(
    want: CheckError,
    shape: InklingAttention.Shape,
    views: InklingAttention.Views,
    records: []const StepRowRecord,
    lens: InklingAttention.Lengths,
) !void {
    try std.testing.expectError(want, check(shape, views, records, lens));
}

test "check accepts a window step of one slot under the ring rule" {
    try check(sample.shape, sample.views, &sample.records, sample.lens);
    try std.testing.expectEqual(@as(u32, 16), maxSplitCount(sample.shape, &sample.records));
}

test "check refuses each broken rule with its own error" {
    const E = CheckError;
    const recs = &sample.records;
    const bad_dims = [_]u32{ 0, 4, 129, 264, 512 };
    for (bad_dims) |hd| {
        var shape = sample.shape;
        shape.head_dim = hd;
        try std.testing.expectError(
            E.AttentionHeadDimUnsupported,
            check(shape, sample.views, recs, sample.lens),
        );
    }

    // A group count of 7 is not a divisor, and 65536 KV heads exceed the grid.
    try std.testing.expectError(E.AttentionHeadsUnsupported, headsVerdict(128, 24, 7));
    try std.testing.expectError(E.AttentionHeadsUnsupported, headsVerdict(128, 24, 0));
    try std.testing.expectError(E.AttentionHeadsUnsupported, headsVerdict(128, 4, 8));
    try std.testing.expectError(E.AttentionHeadsUnsupported, headsVerdict(128, 1 << 17, 1 << 16));
    try headsVerdict(128, 24, 8);
    try headsVerdict(256, 8, 8);

    var shape = sample.shape;
    shape.rank = limits.rel_bias_rank_max + 1;
    try expectRefusal(E.AttentionShape, shape, sample.views, recs, sample.lens);
    shape = sample.shape;
    shape.max_splits = limits.attn_rel_splits_max + 1;
    try expectRefusal(E.AttentionShape, shape, sample.views, recs, sample.lens);

    // The 31-bit sums: a KV region of 2^31 elements and a table of 2^31 partial floats.
    var lens = sample.lens;
    lens.kv_k = limits.max_kv_index_elems + sample.shape.slot_rows * 8 * 128;
    lens.kv_v = lens.kv_k;
    try expectRefusal(E.AttentionIndexOverflow, sample.shape, sample.views, recs, lens);
    lens = sample.lens;
    var views = sample.views;
    views.q_off = @intCast(limits.max_kv_index_elems - 1);
    lens.q = limits.max_kv_index_elems + sample.q_len;
    try expectRefusal(E.AttentionIndexOverflow, sample.shape, views, recs, lens);

    // Short buffers: V shorter than K, a partials table of one element less.
    lens = sample.lens;
    lens.kv_v -= 8 * 128;
    try expectRefusal(E.AttentionBufferShort, sample.shape, sample.views, recs, lens);
    lens = sample.lens;
    lens.partials -= 1;
    try expectRefusal(E.AttentionBufferShort, sample.shape, sample.views, recs, lens);

    // Row table and views.
    const dup = [_]StepRowRecord{ sample.records[0], sample.records[0] };
    try expectRefusal(E.AttentionRowTable, sample.shape, sample.views, &dup, sample.lens);
    const far = [_]StepRowRecord{.{ .slot = 9, .pos = 5, .tau = 1 }};
    try expectRefusal(E.AttentionRowTable, sample.shape, sample.views, &far, sample.lens);
    views = sample.views;
    views.out_rstride = 24 * 128 - 1;
    try expectRefusal(E.AttentionView, sample.shape, views, recs, sample.lens);
}
