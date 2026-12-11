//! The wrappers of the indexer kernels of the Qwen4 sparse attention: the radix selection of
//! `index_select.comp` (the blobs `index_score`, `index_digit`, and `index_list`), and the norm of
//! `index_norm.comp`. The shader headers own the math, the schedule, and the bound against the CPU
//! functions of `ops/indexer.zig`.
//!
//! Selection. One selection is 5 stages: the score, the digit stage at pass 1, 2, and 3, then the
//! list. Each stage is one dispatch over the grid `(chunks, 1, rows)`, and a barrier follows each
//! stage. The stages share one descriptor set of 7 buffers, because the three kernels declare the
//! same bindings. The words equal `indexer.scoreWords` and the list equals `indexer.selectList`
//! bit for bit, so every backend picks the same groups from the same group keys.
//!
//! Shape. The kernels take the indexer of the Qwen4 card: 4 heads of 128. `guardShape` refuses
//! another card with one line before the first allocation.

const std = @import("std");
const vk = @import("vulkan");
const op_requires = @import("../../core/op_requires.zig");
const indexer = @import("../../ops/indexer.zig");
const vulkan_ctx = @import("../vulkan_ctx.zig");
const table_gated = @import("../shaders/table_gated.zig");

const spirv = @import("spirv.zig");
const gated_residual = @import("gated_residual.zig");
const max_workgroups_x = @import("pipeline.zig").max_workgroups_x;
const Pipeline = @import("pipeline.zig").Pipeline;
const updateStorageBindings = @import("pipeline.zig").updateStorageBindings;
const HostBuffer = @import("memory.zig").HostBuffer;
const OneShot = @import("submit.zig").OneShot;

const Core = gated_residual.Core;
const assert = std.debug.assert;
const log = std.log.scoped(.gpu);

// -- constants --------------------------------------------------------------

/// The heads and the width that the blobs take as defines.
pub const heads: u32 = table_gated.index_heads;
pub const key_width: u32 = table_gated.index_key_width;
/// The groups of one chunk, `CHUNK` of `index_select.comp`: one workgroup of 64 lanes.
pub const chunk: u32 = 256;
/// The stages of one selection: the score, 3 digit stages, and the list.
pub const stages: u32 = 5;

/// The digits of a score word, `DIGITS` of `index_select.comp`.
const digits: u32 = 4;
/// The Vulkan minimum of `maxComputeWorkGroupCount[2]`: the rows of one dispatch.
const rows_max: u32 = 65535;

comptime {
    assert(indexer.digit_bins == 256);
    assert(key_width % indexer.dot_lanes == 0);
    assert(chunk % 4 == 0);
}

// -- types ------------------------------------------------------------------

pub const Stage = gated_residual.Stage;

pub const InitError = Pipeline.InitError || OneShot.InitError;

pub const RunError = gated_residual.RunError;

/// One row of the rows buffer (binding 5): the candidates, the groups to pick, the first group
/// key of the row in the keys buffer, and 1 when the row has an open group.
pub const RowInfo = extern struct {
    n: u32,
    picked: u32,
    key_base: u32,
    open: u32,
};

/// The radix selection of a step (`index_select.comp`).
pub const IndexSelect = struct {
    ctx: *const vulkan_ctx.Context,
    pipelines: [3]Pipeline,
    oneshot: OneShot,
    bufs: [bindings]HostBuffer,

    pub const bindings = 7;

    /// The buffers in binding order.
    pub const Binding = enum(u32) { keys, queries, words, bins, list, rows, state };

    /// Must match the `Params` block of `index_select.comp`.
    pub const Push = extern struct {
        /// The words of one row in the words buffer, at least the candidates of every row.
        word_stride: u32,
        /// The chunks of one row and digit in the bins buffer, at least the grid width.
        chunk_stride: u32,
        /// The entries of one row in the list buffer, at least `Shape.listMax`.
        list_stride: u32,
        /// The digit stage, 1 to 3. The score and the list ignore it.
        pass: u32 = 0,
    };

    /// One selection over `rows` rows. `n_max` is the most candidates of a row.
    pub const Run = struct {
        rows: u32,
        n_max: u32,
        push: Push,

        /// The workgroups of a row: the chunks of the row with the most candidates.
        pub fn grid(self: Run) u32 {
            return std.math.divCeil(u32, self.n_max, chunk) catch unreachable;
        }

        /// The bytes of each buffer of binding 2 to 6, and the least bytes of binding 0 and 1.
        pub fn bytes(self: Run, keys_groups: u32) [bindings]u64 {
            const rows: u64 = self.rows;
            return .{
                @as(u64, keys_groups) * key_width * 4,
                rows * heads * key_width * 4,
                rows * self.push.word_stride * 4,
                rows * digits * self.push.chunk_stride * indexer.digit_bins * 4,
                rows * self.push.list_stride * 4,
                rows * @sizeOf(RowInfo),
                rows * digits * 8,
            };
        }
    };

    pub fn init(ctx: *const vulkan_ctx.Context) InitError!IndexSelect {
        const blobs = [3][]align(@alignOf(u32)) const u8{
            &spirv.gated.index_score_spv,
            &spirv.gated.index_digit_spv,
            &spirv.gated.index_list_spv,
        };
        var pipelines: [3]Pipeline = undefined;
        var made: usize = 0;
        errdefer for (pipelines[0..made]) |p| {
            p.deinit(ctx);
        };
        for (&pipelines, blobs) |*p, blob| {
            p.* = try Pipeline.init(ctx, blob, bindings, @sizeOf(Push));
            made += 1;
        }

        const oneshot = try OneShot.init(ctx, pipelines[0].set_layout, bindings);
        return .{
            .ctx = ctx,
            .pipelines = pipelines,
            .oneshot = oneshot,
            .bufs = @splat(.{ .ctx = ctx }),
        };
    }

    pub fn deinit(self: *IndexSelect) void {
        for (&self.bufs) |*b| {
            b.deinit();
        }

        self.oneshot.deinit(self.ctx);
        for (self.pipelines) |p| {
            p.deinit(self.ctx);
        }
    }

    /// The pipeline layout that a descriptor set of the 7 buffers takes. The three kernels
    /// declare the same bindings, so one set serves every stage.
    pub fn setLayout(self: *const IndexSelect) vk.DescriptorSetLayout {
        return self.pipelines[0].set_layout;
    }

    /// Record the 5 stages of `run`, each one followed by a shader barrier. The caller binds the
    /// 7 buffers in `desc_set` in the order of `Binding`.
    pub fn record(
        self: *const IndexSelect,
        cb: vk.CommandBuffer,
        desc_set: vk.DescriptorSet,
        run: Run,
    ) void {
        for (0..stages) |stage| {
            self.recordStage(cb, desc_set, run, @intCast(stage));
            self.recordBarrier(cb);
        }
    }

    /// Record stage `stage` of `run` alone: 0 the score, 1 to 3 the digit passes, 4 the list.
    /// Each stage reads what the stages before it wrote, so the caller records a barrier between
    /// two stages.
    pub fn recordStage(
        self: *const IndexSelect,
        cb: vk.CommandBuffer,
        desc_set: vk.DescriptorSet,
        run: Run,
        stage: u32,
    ) void {
        check(run);
        assert(stage < stages);
        const at: usize = switch (stage) {
            0 => 0,
            1, 2, 3 => 1,
            else => 2,
        };
        var push = run.push;
        push.pass = if (at == 1) stage else 0;

        const vkd = self.ctx.vkd;
        const p = &self.pipelines[at];
        vkd.cmdBindPipeline(cb, .compute, p.handle);
        const sets = [_]vk.DescriptorSet{desc_set};
        vkd.cmdBindDescriptorSets(cb, .compute, p.pipeline_layout, 0, &sets, null);
        const push_bytes = std.mem.asBytes(&push);
        const flags: vk.ShaderStageFlags = .{ .compute_bit = true };
        vkd.cmdPushConstants(cb, p.pipeline_layout, flags, 0, push_bytes.len, push_bytes);
        vkd.cmdDispatch(cb, run.grid(), 1, run.rows);
    }

    /// A shader read or write waits for the shader writes before it.
    pub fn recordBarrier(self: *const IndexSelect, cb: vk.CommandBuffer) void {
        const mb = [_]vk.MemoryBarrier{.{
            .src_access_mask = .{ .shader_write_bit = true },
            .dst_access_mask = .{ .shader_read_bit = true, .shader_write_bit = true },
        }};
        const stage: vk.PipelineStageFlags = .{ .compute_shader_bit = true };
        self.ctx.vkd.cmdPipelineBarrier(cb, stage, stage, .{}, &mb, null, null);
    }

    /// Stage the 7 buffers in binding order, record one selection, submit, wait, and copy the
    /// read-back buffers out.
    pub fn runOnce(self: *IndexSelect, bufs: *const [bindings]Stage, run: Run) RunError!void {
        check(run);
        const want = run.bytes(0);
        var infos: [bindings]vk.DescriptorBufferInfo = undefined;
        for (bufs, &self.bufs, &infos, want) |stage, *buf, *info, need| {
            if (stage.bytes.len == 0 or stage.bytes.len < need) return error.BuffersLengthMismatch;
            const size: vk.DeviceSize = @intCast(stage.bytes.len);
            try buf.ensure(size);
            @memcpy(buf.sliceTyped(u8, stage.bytes.len), stage.bytes);
            info.* = .{ .buffer = buf.buffer, .offset = 0, .range = size };
        }

        const cb = self.oneshot.cmd_buffer;
        updateStorageBindings(self.ctx, self.oneshot.desc_set, &infos);
        try self.ctx.vkd.resetCommandBuffer(cb, .{});
        const begin: vk.CommandBufferBeginInfo = .{ .flags = .{ .one_time_submit_bit = true } };
        try self.ctx.vkd.beginCommandBuffer(cb, &begin);
        self.record(cb, self.oneshot.desc_set, run);
        try self.ctx.vkd.endCommandBuffer(cb);

        const cmds = [_]vk.CommandBuffer{cb};
        const submits = [_]vk.SubmitInfo{
            .{ .command_buffer_count = 1, .p_command_buffers = &cmds },
        };
        try self.ctx.vkd.queueSubmit(self.ctx.queue, &submits, .null_handle);
        try self.ctx.vkd.queueWaitIdle(self.ctx.queue);

        for (bufs, &self.bufs) |stage, *buf| {
            if (!stage.read_back) continue;
            @memcpy(stage.bytes, buf.sliceTyped(u8, stage.bytes.len));
        }
    }

    fn check(run: Run) void {
        assert(run.rows >= 1);
        assert(run.rows <= rows_max);
        assert(run.n_max >= 1);
        assert(run.n_max <= run.push.word_stride);
        assert(run.grid() <= run.push.chunk_stride);
        assert(run.grid() <= max_workgroups_x);
        assert(run.push.list_stride >= 1);
        assert(run.push.pass == 0);
        const word_end = @as(u64, run.rows) * run.push.word_stride;
        assert(word_end <= std.math.maxInt(u32));
        const bin_end = @as(u64, run.rows) * digits * run.push.chunk_stride * indexer.digit_bins;
        assert(bin_end <= std.math.maxInt(u32));
    }
};

/// The norm of the index query heads or of the closing group keys (`index_norm.comp`).
pub const IndexNorm = struct {
    core: Core,

    pub const bindings = 3;

    pub const requires: op_requires.OpRequires = .{
        .arch = .any,
        .runtime = .vulkan,
        .tolerance = .{ .relative = 1e-6 },
    };

    /// Must match the `Params` block of `index_norm.comp`.
    pub const Push = extern struct {
        /// The element offset of the first input vector.
        in_off: u32,
        /// The element offset of the first output vector.
        out_off: u32,
        /// The input vectors of one item: 1 for a query head, G for a group key.
        group: u32,
        /// The f32 nearest to `1 / group`, as `indexer.groupKey` forms it.
        inv_group: f32,
        eps: f32,
    };

    pub fn init(ctx: *const vulkan_ctx.Context) InitError!IndexNorm {
        const spv = &spirv.gated.index_norm_spv;
        return .{ .core = try .init(ctx, spv, bindings, @sizeOf(Push)) };
    }

    pub fn deinit(self: *IndexNorm) void {
        self.core.deinit();
    }

    /// The push block of `items` items of `group` vectors each.
    pub fn pushOf(group: u32, eps: f32, in_off: u32, out_off: u32) Push {
        assert(group >= 1);
        return .{
            .in_off = in_off,
            .out_off = out_off,
            .group = group,
            .inv_group = 1.0 / @as(f32, @floatFromInt(group)),
            .eps = eps,
        };
    }

    /// Record one dispatch of `items` items. The caller binds the 3 buffers in `desc_set`.
    pub fn record(
        self: *const IndexNorm,
        cb: vk.CommandBuffer,
        desc_set: vk.DescriptorSet,
        push: Push,
        items: u32,
    ) void {
        check(push, items);
        self.core.record(cb, desc_set, std.mem.asBytes(&push), .{ items, 1, 1 });
    }

    /// Stage the buffers in binding order, run `record` once, and wait.
    pub fn run(
        self: *IndexNorm,
        bufs: *const [bindings]Stage,
        push: Push,
        items: u32,
    ) RunError!void {
        check(push, items);
        const want = [bindings]u64{
            4 * (@as(u64, push.in_off) + @as(u64, items) * push.group * key_width),
            4 * key_width,
            4 * (@as(u64, push.out_off) + @as(u64, items) * key_width),
        };
        for (bufs, want) |stage, need| {
            if (stage.bytes.len < need) return error.BuffersLengthMismatch;
        }

        try self.core.run(bufs, std.mem.asBytes(&push), .{ items, 1, 1 });
    }

    fn check(push: Push, items: u32) void {
        assert(items >= 1);
        assert(items <= max_workgroups_x);
        assert(push.group >= 1);
        assert(push.inv_group == 1.0 / @as(f32, @floatFromInt(push.group)));
        assert(std.math.isFinite(push.eps));
        assert(push.eps >= 0);
        const in_end = @as(u64, push.in_off) + @as(u64, items) * push.group * key_width;
        assert(in_end <= std.math.maxInt(u32));
    }
};

// -- api --------------------------------------------------------------------

/// Whether the blobs take the indexer `shape`.
pub fn shapeFits(shape: indexer.Shape) bool {
    return shape.heads == heads and shape.key_width == key_width;
}

/// Refuse a card whose indexer the blobs cannot take, before the first allocation. A GGUF file
/// is untrusted input, and a ReleaseFast build compiles the asserts of the wrappers out.
pub fn guardShape(shape: indexer.Shape) error{IndexerShapeUnsupported}!void {
    if (shapeFits(shape)) return;

    log.err(
        "The model has an indexer of {d} heads of {d} values. The GPU indexer takes {d} heads " ++
            "of {d}. Run this model on a CPU build",
        .{ shape.heads, shape.key_width, heads, key_width },
    );
    return error.IndexerShapeUnsupported;
}

// -- tests ------------------------------------------------------------------

test "guardShape takes the Qwen4 indexer and refuses another card" {
    const qwen4: indexer.Shape = .{ .heads = 4, .key_width = 128, .budget = 2048, .group = 4 };
    try guardShape(qwen4);
    var other = qwen4;
    other.heads = 8;
    try std.testing.expect(!shapeFits(other));
    other = qwen4;
    other.key_width = 256;
    try std.testing.expect(!shapeFits(other));
}
