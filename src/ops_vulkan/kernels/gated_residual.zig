//! The wrappers of the gated residual kernels: the epilogue of a unit, the rank mix, and the
//! stream mix of `ops/gated_residual.zig` on the device. Each one mirrors the ops of that file,
//! and its shader header owns the math, the schedule, and the bound against them.
//!
//! Shape. The kernels take the lane map of the Qwen4 card: S = 4 streams, a mix rank R = 256,
//! and a stream width d that is a multiple of 256. So the 4 streams of 8 Q8_0 blocks of the up
//! linear fill the 32 lanes of the mix. `guardShape` refuses another card with one line before
//! the first allocation, and each `init` asserts the shape.
//!
//! Views. A push constant names the rows of a buffer by offsets and strides where the runner
//! needs them. A wrapper asserts the push block against its shape, and the runner owns the
//! barriers.
//!
//! Batch invariance. No kernel here takes a count or an order from the rows of the step, so row
//! i of a dispatch gets the bits of a dispatch of row i alone. Every add and multiply is
//! `precise`, so a blob that holds no `exp` gives the bits of its order on every device.

const std = @import("std");
const vk = @import("vulkan");
const op_requires = @import("../../core/op_requires.zig");
const vulkan_ctx = @import("../vulkan_ctx.zig");

const spirv = @import("spirv.zig");
const max_workgroups_x = @import("pipeline.zig").max_workgroups_x;
const Pipeline = @import("pipeline.zig").Pipeline;
const updateStorageBindings = @import("pipeline.zig").updateStorageBindings;
const HostBuffer = @import("memory.zig").HostBuffer;
const OneShot = @import("submit.zig").OneShot;
const VecAdd = @import("elementwise.zig").VecAdd;

const assert = std.debug.assert;
const log = std.log.scoped(.gpu);

// -- constants --------------------------------------------------------------

/// The streams of a row that the lane maps take: the mix gives 8 lanes to each stream.
pub const streams: u32 = 4;
/// The mix rank that the lane maps take: 8 Q8_0 blocks of 32 values an up output.
pub const rank: u32 = 256;
/// The lanes of the epilogue and of the engram gate. The stream width must be a multiple of it.
pub const lanes: u32 = 256;
/// The trips of a lane that the hold path of the epilogue holds, `HOLD_TRIPS` of its source. The
/// Qwen4 card has d = 2048, so 8 trips of 256 lanes.
pub const hold_trips_max: u32 = 8;
/// The picks that the hold path of the FFN epilogue holds, `HOLD_PICKS` of its source.
pub const hold_picks_max: u32 = 8;

/// The most bindings of one kernel here and in `engram.zig`.
const bindings_max = 8;

comptime {
    assert(streams * (rank / 32) == 32);
    assert(rank % 32 == 0);
}

// -- types ------------------------------------------------------------------

/// The widths of a gated residual card.
pub const Shape = struct {
    /// The width of one stream, the embedding length.
    d: u32,
    streams: u32,
    rank: u32,

    /// The values of one row of the state.
    pub fn state(self: Shape) u32 {
        return self.streams * self.d;
    }
};

/// One buffer of a one-shot run: the bytes to stage, and whether the run copies them back.
pub const Stage = @import("inkling.zig").Stage;

pub const InitError = Pipeline.InitError || OneShot.InitError;

pub const RunError = VecAdd.RunError;

/// The write back of a unit into the streams of each row, then the norm of the next prologue
/// (`gated_residual_epilogue.comp`). The FFN form first sums the experts in rank order and adds
/// the gated shared expert.
pub const GatedResidualEpilogue = struct {
    core: Core,
    shape: Shape,
    form: Form,

    /// The bindings of the plain blob and of the FFN blob.
    pub const bindings = 5;
    pub const bindings_ffn = 8;

    pub const requires: op_requires.OpRequires = .{
        .arch = .any,
        .runtime = .vulkan,
        .tolerance = .{ .relative = 1e-4 },
    };

    /// The unit value of the blob: the `a` buffer, or the expert sum of `FFN_SUM`. The two
    /// reload forms take the reload path for every push. Only the tests run them, as the order
    /// reference of the hold path.
    pub const Form = enum {
        plain,
        ffn_sum,
        plain_reload,
        ffn_sum_reload,

        /// Whether the blob forms the unit value from the picks and the shared expert.
        pub fn sums(form: Form) bool {
            return form == .ffn_sum or form == .ffn_sum_reload;
        }
    };

    /// What a dispatch writes into the state before the norm.
    pub const Source = enum(u32) {
        /// Broadcast the `a` row into every stream, the embedding of the first layer.
        embed = 0,
        /// Add `a` with the inject weight of each stream, `gated_residual.writeBack`.
        unit = 1,
        /// Leave the state as it is, the norm alone after the engram.
        none = 2,
    };

    /// Must match the `Params` block of `gated_residual_epilogue.comp`.
    pub const Push = extern struct {
        d: u32,
        streams: u32,
        rank: u32,
        source: Source,
        /// 1 writes the normed state, 0 writes no `hn`.
        norm: u32,
        a_off: u32,
        a_rstride: u32,
        /// The row stride of the down-inject outputs, at least R + S.
        p_rstride: u32,
        /// The picks of a row, under `FFN_SUM`.
        used: u32 = 0,
        router_rstride: u32 = 0,
        /// The router output that holds the shared gate logit.
        router_col: u32 = 0,
        eps: f32,
    };

    pub fn init(
        ctx: *const vulkan_ctx.Context,
        shape: Shape,
        form: Form,
    ) InitError!GatedResidualEpilogue {
        assert(shapeFits(shape));
        const spv: []align(@alignOf(u32)) const u8 = switch (form) {
            .plain => &spirv.gated.gated_residual_epilogue_spv,
            .ffn_sum => &spirv.gated.gated_residual_epilogue_ffn_spv,
            .plain_reload => &spirv.gated.gated_residual_epilogue_reload_spv,
            .ffn_sum_reload => &spirv.gated.gated_residual_epilogue_ffn_reload_spv,
        };
        const n: u32 = if (form.sums()) bindings_ffn else bindings;
        return .{ .core = try .init(ctx, spv, n, @sizeOf(Push)), .shape = shape, .form = form };
    }

    pub fn deinit(self: *GatedResidualEpilogue) void {
        self.core.deinit();
    }

    /// Record one dispatch over `rows` rows. The caller binds the buffers of the form.
    pub fn record(
        self: *const GatedResidualEpilogue,
        cb: vk.CommandBuffer,
        desc_set: vk.DescriptorSet,
        push: Push,
        rows: u32,
    ) void {
        self.check(push, rows);
        self.core.record(cb, desc_set, std.mem.asBytes(&push), .{ rows, 1, 1 });
    }

    /// Stage the buffers in binding order, run `record` once, and wait. The plain form takes 5
    /// stages and the FFN form 8.
    pub fn run(
        self: *GatedResidualEpilogue,
        stages: []const Stage,
        push: Push,
        rows: u32,
    ) RunError!void {
        self.check(push, rows);
        assert(stages.len == self.core.n_bindings);
        const state: u64 = @as(u64, rows) * self.shape.state();
        const tail = stages.len - 3;
        if (stages[tail].bytes.len < 4 * @as(u64, self.shape.state())) {
            return error.BuffersLengthMismatch;
        }
        if (stages[tail + 1].bytes.len < 4 * state) return error.BuffersLengthMismatch;
        if (stages[tail + 2].bytes.len < 4 * state) return error.BuffersLengthMismatch;
        if (stages[tail - 1].bytes.len < 4 * @as(u64, rows) * push.p_rstride and
            push.source == .unit)
        {
            return error.BuffersLengthMismatch;
        }

        try self.core.run(stages, std.mem.asBytes(&push), .{ rows, 1, 1 });
    }

    /// Whether a dispatch of `push` takes the hold path of the blob, for the tests.
    pub fn holds(self: *const GatedResidualEpilogue, push: Push) bool {
        self.check(push, 1);
        if (self.form == .plain_reload or self.form == .ffn_sum_reload) return false;
        if (push.d > hold_trips_max * lanes) return false;
        if (self.form.sums() and push.used > hold_picks_max) return false;
        return true;
    }

    fn check(self: *const GatedResidualEpilogue, push: Push, rows: u32) void {
        assert(rows >= 1);
        assert(rows <= max_workgroups_x);
        assert(push.d == self.shape.d);
        assert(push.streams == self.shape.streams);
        assert(push.rank == self.shape.rank);
        assert(push.norm <= 1);
        assert(std.math.isFinite(push.eps));
        assert(push.eps >= 0);
        if (push.source == .unit) assert(push.p_rstride >= push.rank + push.streams);
        if (self.form.sums()) {
            assert(push.source == .unit);
            assert(push.used >= 1);
            assert(push.router_col < push.router_rstride);
        } else {
            if (push.source != .none) assert(push.a_rstride >= push.d);
        }
    }
};

/// The rank mix `gated_residual.mixRank` of each row (`gated_residual_rank.comp`).
pub const GatedResidualRank = struct {
    core: Core,
    shape: Shape,

    pub const bindings = 2;

    pub const requires: op_requires.OpRequires = .{
        .arch = .any,
        .runtime = .vulkan,
        .tolerance = .{ .relative = 1e-5 },
    };

    /// Must match the `Params` block of `gated_residual_rank.comp`.
    pub const Push = extern struct {
        rank: u32,
        streams: u32,
        /// The row stride of the down outputs: R + S after a down-inject linear, R after the
        /// down linear of the output mix.
        p_rstride: u32,
    };

    pub fn init(ctx: *const vulkan_ctx.Context, shape: Shape) InitError!GatedResidualRank {
        assert(shapeFits(shape));
        const spv = &spirv.gated.gated_residual_rank_spv;
        return .{ .core = try .init(ctx, spv, bindings, @sizeOf(Push)), .shape = shape };
    }

    pub fn deinit(self: *GatedResidualRank) void {
        self.core.deinit();
    }

    /// Record one dispatch over `rows` rows. The caller binds the 2 buffers in `desc_set`.
    pub fn record(
        self: *const GatedResidualRank,
        cb: vk.CommandBuffer,
        desc_set: vk.DescriptorSet,
        push: Push,
        rows: u32,
    ) void {
        self.check(push, rows);
        self.core.record(cb, desc_set, std.mem.asBytes(&push), .{ rows, 1, 1 });
    }

    pub fn run(
        self: *GatedResidualRank,
        stages: *const [bindings]Stage,
        push: Push,
        rows: u32,
    ) RunError!void {
        self.check(push, rows);
        if (stages[0].bytes.len < 4 * @as(u64, rows) * push.p_rstride) {
            return error.BuffersLengthMismatch;
        }
        if (stages[1].bytes.len < 4 * @as(u64, rows) * push.rank) {
            return error.BuffersLengthMismatch;
        }

        try self.core.run(stages, std.mem.asBytes(&push), .{ rows, 1, 1 });
    }

    fn check(self: *const GatedResidualRank, push: Push, rows: u32) void {
        assert(rows >= 1);
        assert(rows <= max_workgroups_x);
        assert(push.rank == self.shape.rank);
        assert(push.streams == self.shape.streams);
        assert(push.p_rstride >= push.rank);
    }
};

/// The up linear over Q8_0 blocks with `gated_residual.mixStreams` in the store
/// (`gated_residual_mix.comp`).
pub const GatedResidualMix = struct {
    core: Core,
    shape: Shape,

    pub const bindings = 5;

    pub const requires: op_requires.OpRequires = .{
        .arch = .any,
        .runtime = .vulkan,
        .tolerance = .{ .relative = 2e-4 },
    };

    /// Must match the `Params` block of `gated_residual_mix.comp`.
    pub const Push = extern struct {
        d: u32,
    };

    pub fn init(ctx: *const vulkan_ctx.Context, shape: Shape) InitError!GatedResidualMix {
        assert(shapeFits(shape));
        const spv = &spirv.gated.gated_residual_mix_spv;
        return .{ .core = try .init(ctx, spv, bindings, @sizeOf(Push)), .shape = shape };
    }

    pub fn deinit(self: *GatedResidualMix) void {
        self.core.deinit();
    }

    /// Record one dispatch over `rows` rows: one workgroup an entry of a row. The caller binds
    /// r, the scales and the quants of the up weight, Hn, and u.
    pub fn record(
        self: *const GatedResidualMix,
        cb: vk.CommandBuffer,
        desc_set: vk.DescriptorSet,
        rows: u32,
    ) void {
        const push = self.check(rows);
        self.core.record(cb, desc_set, std.mem.asBytes(&push), .{ self.shape.d, rows, 1 });
    }

    pub fn run(self: *GatedResidualMix, stages: *const [bindings]Stage, rows: u32) RunError!void {
        const push = self.check(rows);
        const outputs: u64 = self.shape.state();
        const row_count: u64 = rows;
        const want = [bindings]u64{
            4 * row_count * rank,
            2 * outputs * (rank / 32),
            outputs * rank,
            4 * row_count * outputs,
            4 * row_count * self.shape.d,
        };
        for (stages, want) |stage, bytes| {
            if (stage.bytes.len < bytes) return error.BuffersLengthMismatch;
        }

        try self.core.run(stages, std.mem.asBytes(&push), .{ self.shape.d, rows, 1 });
    }

    fn check(self: *const GatedResidualMix, rows: u32) Push {
        assert(rows >= 1);
        assert(rows <= max_workgroups_x);
        assert(self.shape.d <= max_workgroups_x);
        return .{ .d = self.shape.d };
    }
};

/// The one-shot pipeline of a kernel of this file or of `engram.zig`: a pipeline, a set, and the
/// staging buffers of a standalone run.
pub const Core = struct {
    ctx: *const vulkan_ctx.Context,
    pipeline: Pipeline,
    oneshot: OneShot,
    n_bindings: u32,
    bufs: [bindings_max]HostBuffer,

    pub fn init(
        ctx: *const vulkan_ctx.Context,
        spv: []align(@alignOf(u32)) const u8,
        n_bindings: u32,
        push_size: u32,
    ) InitError!Core {
        assert(n_bindings >= 1);
        assert(n_bindings <= bindings_max);
        // The Vulkan minimum of `maxPushConstantsSize` is 128 bytes.
        assert(push_size <= 128);

        const pipeline = try Pipeline.init(ctx, spv, n_bindings, push_size);
        errdefer pipeline.deinit(ctx);

        const oneshot = try OneShot.init(ctx, pipeline.set_layout, n_bindings);
        return .{
            .ctx = ctx,
            .pipeline = pipeline,
            .oneshot = oneshot,
            .n_bindings = n_bindings,
            .bufs = @splat(.{ .ctx = ctx }),
        };
    }

    pub fn deinit(self: *Core) void {
        for (&self.bufs) |*b| {
            b.deinit();
        }

        self.oneshot.deinit(self.ctx);
        self.pipeline.deinit(self.ctx);
    }

    pub fn record(
        self: *const Core,
        cb: vk.CommandBuffer,
        desc_set: vk.DescriptorSet,
        push: []const u8,
        grid: [3]u32,
    ) void {
        for (grid) |g| {
            assert(g >= 1);
            assert(g <= max_workgroups_x);
        }

        const vkd = self.ctx.vkd;
        vkd.cmdBindPipeline(cb, .compute, self.pipeline.handle);
        const sets = [_]vk.DescriptorSet{desc_set};
        vkd.cmdBindDescriptorSets(cb, .compute, self.pipeline.pipeline_layout, 0, &sets, null);
        const layout = self.pipeline.pipeline_layout;
        const len: u32 = @intCast(push.len);
        vkd.cmdPushConstants(cb, layout, .{ .compute_bit = true }, 0, len, push.ptr);
        vkd.cmdDispatch(cb, grid[0], grid[1], grid[2]);
    }

    /// Stage every buffer, record the dispatch on the one-shot set, submit, wait, and copy the
    /// read-back buffers out.
    pub fn run(self: *Core, stages: []const Stage, push: []const u8, grid: [3]u32) RunError!void {
        assert(stages.len == self.n_bindings);

        var infos: [bindings_max]vk.DescriptorBufferInfo = undefined;
        for (stages, self.bufs[0..stages.len], infos[0..stages.len]) |stage, *buf, *info| {
            if (stage.bytes.len == 0) return error.BuffersLengthMismatch;
            const bytes: vk.DeviceSize = @intCast(stage.bytes.len);
            try buf.ensure(bytes);
            @memcpy(buf.sliceTyped(u8, stage.bytes.len), stage.bytes);
            info.* = .{ .buffer = buf.buffer, .offset = 0, .range = bytes };
        }

        const cb = self.oneshot.cmd_buffer;
        updateStorageBindings(self.ctx, self.oneshot.desc_set, infos[0..stages.len]);
        try self.ctx.vkd.resetCommandBuffer(cb, .{});
        const begin: vk.CommandBufferBeginInfo = .{ .flags = .{ .one_time_submit_bit = true } };
        try self.ctx.vkd.beginCommandBuffer(cb, &begin);
        self.record(cb, self.oneshot.desc_set, push, grid);
        try self.ctx.vkd.endCommandBuffer(cb);

        const cmds = [_]vk.CommandBuffer{cb};
        const submits = [_]vk.SubmitInfo{
            .{ .command_buffer_count = 1, .p_command_buffers = &cmds },
        };
        try self.ctx.vkd.queueSubmit(self.ctx.queue, &submits, .null_handle);
        try self.ctx.vkd.queueWaitIdle(self.ctx.queue);

        for (stages, self.bufs[0..stages.len]) |stage, *buf| {
            if (!stage.read_back) continue;
            @memcpy(stage.bytes, buf.sliceTyped(u8, stage.bytes.len));
        }
    }
};

// -- api --------------------------------------------------------------------

/// Whether the lane maps of the kernels take `shape`.
pub fn shapeFits(shape: Shape) bool {
    if (shape.streams != streams or shape.rank != rank) return false;
    if (shape.d < lanes or shape.d % lanes != 0) return false;

    return shape.d <= max_workgroups_x;
}

/// Refuse a card whose widths the lane maps cannot take, before the first allocation. A GGUF
/// file is untrusted input, and a ReleaseFast build compiles the asserts of `init` out.
pub fn guardShape(shape: Shape) error{GatedResidualShapeUnsupported}!void {
    if (shapeFits(shape)) return;

    log.err(
        "The model has {d} residual streams of {d} values and a mix rank of {d}. The GPU " ++
            "gated residual takes {d} streams, a rank of {d}, and a stream width that is a " ++
            "multiple of {d} and at most {d}. Run this model on a CPU build",
        .{ shape.streams, shape.d, shape.rank, streams, rank, lanes, max_workgroups_x },
    );
    return error.GatedResidualShapeUnsupported;
}

// -- tests ------------------------------------------------------------------

test "guardShape takes the Qwen4 widths and refuses another card" {
    try guardShape(.{ .d = 2048, .streams = 4, .rank = 256 });
    try guardShape(.{ .d = 256, .streams = 4, .rank = 256 });
    try std.testing.expect(!shapeFits(.{ .d = 2048, .streams = 2, .rank = 256 }));
    try std.testing.expect(!shapeFits(.{ .d = 2048, .streams = 4, .rank = 128 }));
    try std.testing.expect(!shapeFits(.{ .d = 2100, .streams = 4, .rank = 256 }));
    try std.testing.expect(!shapeFits(.{ .d = 0, .streams = 4, .rank = 256 }));
}
