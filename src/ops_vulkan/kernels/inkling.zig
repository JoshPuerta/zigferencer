//! The row kernels of the Inkling-2 family: the depth mix, the loop gate, the loop control, the
//! attention prep, the post conv with the block rule, and the expert sum with its post conv. Each
//! one mirrors an op of `ops/inkling.zig` or `ops/moe.zig`, and its shader header owns the math,
//! the schedule, and the bound against that op.
//!
//! Views. A push constant names each row of a buffer by an element offset and strides, so the
//! runner keeps its own scratch layout. A wrapper asserts the shape of the push block, and the
//! runner owns the barriers, as for the other record forms.
//!
//! Rows. The conv kernels and the prep read a table of `StepRowRecord`, one per row of the step,
//! in step order. The rows of one slot ascend in position. The rows of one slot need not be
//! adjacent: a kernel stores the history of a slot when the slot changes and loads it when the
//! slot comes back. The host computes the log scale of each row, so the device reads the f32 of
//! the naive op.
//!
//! Table duty. The shaders trust the table, and it drives writes. The caller of `record` must
//! call `checkRecords` (the conv kernels) or `checkPrepRecords` (the prep) where it builds the
//! table. Each `run` calls them on its own buffers.
//!
//! Batch invariance. No kernel here takes a count or an order from the rows of the step, so row
//! i of a dispatch gets the bits of a dispatch of row i alone. The tests prove the bits on the
//! software device, where `precise` keeps every multiply and add apart. Row invariance holds on
//! any device, because each row runs the same code. Bit parity with the CPU on a hardware
//! device needs a run on that device, because a compiler can fuse a multiply and an add.
//!
//! q8 epilogue. In a `-Dmatmul-input=q8` build the mix and the control have a second blob each
//! that also writes the q8 form of its output row (`q8_quantize.glsl`) to one more binding. The
//! runner binds it where the kernel writes the input of the expert gate-up.

const std = @import("std");
const vk = @import("vulkan");
const limits = @import("../../core/limits.zig");
const op_requires = @import("../../core/op_requires.zig");
const q8_input = @import("../../ops/q8_input.zig");
const vulkan_ctx = @import("../vulkan_ctx.zig");

const spirv = @import("spirv.zig");
const max_workgroups_x = @import("pipeline.zig").max_workgroups_x;
const Pipeline = @import("pipeline.zig").Pipeline;
const updateStorageBindings = @import("pipeline.zig").updateStorageBindings;
const HostBuffer = @import("memory.zig").HostBuffer;
const OneShot = @import("submit.zig").OneShot;
const VecAdd = @import("elementwise.zig").VecAdd;

const assert = std.debug.assert;

// -- constants --------------------------------------------------------------

/// The most bindings of one kernel here, those of `inkling_prep.comp`.
const bindings_max = 11;

/// The lanes of a conv kernel, one channel each, as `inkling_conv_res.comp` declares.
const conv_lanes: u32 = 64;

/// The controllers of one visit: Q, K, V, and the FFN.
const controllers_max: u32 = 4;

// -- types ------------------------------------------------------------------

/// The record of one row of a step, as the shaders read it: a `uvec4`.
pub const StepRowRecord = extern struct {
    slot: u32,
    pos: u32,
    /// The log scale of the position. A window visit does not read it.
    tau: f32,
    pad: u32 = 0,
};

/// One buffer of a one-shot run: the bytes to stage, and whether the run copies them back.
pub const Stage = struct {
    bytes: []u8,
    read_back: bool,
};

pub const InitError = Pipeline.InitError || OneShot.InitError;

pub const RunError = VecAdd.RunError;

/// The depth mix of `inkling.depthMix` on each row, with an optional RMS-norm epilogue per
/// output (`inkling_mix.comp`).
pub const InklingMix = struct {
    core: Core,

    pub const lanes: u32 = 256;
    pub const states_max: u32 = 16;
    pub const queries_max: u32 = 4;
    pub const bindings = 5;

    pub const requires: op_requires.OpRequires = .{
        .arch = .any,
        .runtime = .vulkan,
        .tolerance = .{ .relative = 1e-4 },
    };

    /// Must match the `Params` block of `inkling_mix.comp`.
    pub const Push = extern struct {
        /// The depth buffer of state k in byte k % 4 of word k / 4.
        blocks: [4]u32,
        d: u32,
        n_blocks: u32,
        n_queries: u32,
        depth_rstride: u32,
        last_off: u32,
        last_rstride: u32,
        out_rstride: u32,
        out_ostride: u32,
        norm: u32,
        norm_ostride: u32,
        mix_eps: f32,
        norm_eps: f32,
        score_scale: f32,
    };

    /// `HOLD_STATES` and `LANES * HOLD_STEPS` of `inkling_mix.comp`.
    pub const hold_states_max: u32 = 8;
    pub const hold_d_max: u32 = lanes * 9;

    comptime {
        assert(hold_states_max <= states_max);
        assert(hold_d_max % lanes == 0);
    }

    pub fn init(ctx: *const vulkan_ctx.Context) InitError!InklingMix {
        return .{ .core = try .init(ctx, &spirv.inkling_mix_spv, bindings, @sizeOf(Push)) };
    }

    /// Whether the kernel runs `push` from its registers, as `held_form` of the shader decides.
    pub fn holds(push: Push) bool {
        assert(push.n_blocks < states_max);
        return push.n_blocks + 1 <= hold_states_max and push.d <= hold_d_max;
    }

    /// The bindings of the q8 blob: the q8 rows follow `out`.
    pub const bindings_q8 = bindings + 1;

    /// The widest row of the q8 epilogue: its copy fills `lds_sum`.
    pub const q8_d_max: u32 = states_max * lanes;

    /// The blob with the q8 epilogue. Only a q8 build has it.
    pub fn initQ8(ctx: *const vulkan_ctx.Context) InitError!InklingMix {
        comptime assert(q8_input.build_form == .q8);
        const spv = &spirv.q8.inkling_mix_q8_spv;
        return .{ .core = try .init(ctx, spv, bindings_q8, @sizeOf(Push)) };
    }

    /// `record` of a q8 blob. The caller binds the 6 buffers in `desc_set`.
    pub fn recordQ8(
        self: *const InklingMix,
        cb: vk.CommandBuffer,
        desc_set: vk.DescriptorSet,
        push: Push,
        rows: u32,
    ) void {
        assert(self.core.n_bindings == bindings_q8);
        checkMix(push, rows);
        checkMixQ8(push);
        self.core.record(cb, desc_set, std.mem.asBytes(&push), .{ rows, 1, 1 });
    }

    /// `run` of a q8 blob: stage 5 receives the q8 rows.
    pub fn runQ8(
        self: *InklingMix,
        stages: *const [bindings_q8]Stage,
        push: Push,
        rows: u32,
    ) RunError!void {
        assert(self.core.n_bindings == bindings_q8);
        checkMix(push, rows);
        checkMixQ8(push);
        checkMixBuffers(stages[0..bindings], push, rows);
        assert(stages[bindings].bytes.len >= 4 * @as(u64, rows) * q8_input.rowWords(push.d));
        try self.core.run(stages, std.mem.asBytes(&push), .{ rows, 1, 1 });
    }

    pub fn deinit(self: *InklingMix) void {
        self.core.deinit();
    }

    /// Pack the depth buffers of the mix states, in plan order, into `Push.blocks`.
    pub fn packBlocks(indices: []const u32) [4]u32 {
        assert(indices.len < states_max);
        var words: [4]u32 = @splat(0);
        for (indices, 0..) |b, k| {
            assert(b <= std.math.maxInt(u8));
            words[k / 4] |= b << @intCast(8 * (k % 4));
        }

        return words;
    }

    /// The depth buffer of state `k`, the inverse of `packBlocks`.
    pub fn blockAt(blocks: [4]u32, k: u32) u32 {
        assert(k < states_max);
        return (blocks[k / 4] >> @intCast(8 * (k % 4))) & 255;
    }

    /// The score scale of the naive op, `1 / sqrt(d)` in f32.
    pub fn scoreScale(d: u32) f32 {
        assert(d >= 1);
        return 1.0 / @sqrt(@as(f32, @floatFromInt(d)));
    }

    /// Record one dispatch over `rows` rows. The caller binds the 5 buffers in `desc_set`.
    pub fn record(
        self: *const InklingMix,
        cb: vk.CommandBuffer,
        desc_set: vk.DescriptorSet,
        push: Push,
        rows: u32,
    ) void {
        checkMix(push, rows);
        self.core.record(cb, desc_set, std.mem.asBytes(&push), .{ rows, 1, 1 });
    }

    /// Stage the buffers, run `record` once, and wait.
    pub fn run(
        self: *InklingMix,
        stages: *const [bindings]Stage,
        push: Push,
        rows: u32,
    ) RunError!void {
        checkMix(push, rows);
        checkMixBuffers(stages, push, rows);
        try self.core.run(stages, std.mem.asBytes(&push), .{ rows, 1, 1 });
    }
};

/// The loop gate of `inkling.loopGate` for each row and controller (`inkling_gate.comp`).
pub const InklingGate = struct {
    core: Core,

    pub const lanes: u32 = 256;
    pub const bindings = 3;

    pub const requires: op_requires.OpRequires = .{
        .arch = .any,
        .runtime = .vulkan,
        .tolerance = .{ .relative = 1e-5 },
    };

    /// Must match the `Params` block of `inkling_gate.comp`.
    pub const Push = extern struct {
        d: u32,
        x_off: u32,
        x_rstride: u32,
        x_cstride: u32,
        msg_off: u32,
        msg_rstride: u32,
        msg_cstride: u32,
        out_rstride: u32,
        out_cstride: u32,
        eps: f32,
    };

    pub fn init(ctx: *const vulkan_ctx.Context) InitError!InklingGate {
        return .{ .core = try .init(ctx, &spirv.inkling_gate_spv, bindings, @sizeOf(Push)) };
    }

    pub fn deinit(self: *InklingGate) void {
        self.core.deinit();
    }

    /// Record one dispatch over `rows` rows of `ctrls` controllers.
    pub fn record(
        self: *const InklingGate,
        cb: vk.CommandBuffer,
        desc_set: vk.DescriptorSet,
        push: Push,
        rows: u32,
        ctrls: u32,
    ) void {
        checkGate(push, rows, ctrls);
        self.core.record(cb, desc_set, std.mem.asBytes(&push), .{ rows, ctrls, 1 });
    }

    pub fn run(
        self: *InklingGate,
        stages: *const [bindings]Stage,
        push: Push,
        rows: u32,
        ctrls: u32,
    ) RunError!void {
        checkGate(push, rows, ctrls);
        try self.core.run(stages, std.mem.asBytes(&push), .{ rows, ctrls, 1 });
    }
};

/// The loop control of `inkling.loopControl` with the RMS norm of the result, for each row and
/// controller (`inkling_control.comp`).
pub const InklingControl = struct {
    core: Core,

    pub const lanes: u32 = 256;
    pub const bindings = 5;

    pub const requires: op_requires.OpRequires = .{
        .arch = .any,
        .runtime = .vulkan,
        .tolerance = .{ .relative = 1e-4 },
    };

    /// Must match the `Params` block of `inkling_control.comp`.
    pub const Push = extern struct {
        d: u32,
        x_off: u32,
        x_rstride: u32,
        x_cstride: u32,
        msg_off: u32,
        msg_rstride: u32,
        msg_cstride: u32,
        gf_off: u32,
        gf_rstride: u32,
        gf_cstride: u32,
        forget_off: u32,
        norm_cstride: u32,
        out_rstride: u32,
        out_cstride: u32,
        eps: f32,
    };

    pub fn init(ctx: *const vulkan_ctx.Context) InitError!InklingControl {
        return .{ .core = try .init(ctx, &spirv.inkling_control_spv, bindings, @sizeOf(Push)) };
    }

    /// The bindings of the q8 blob: the q8 rows follow `out`.
    pub const bindings_q8 = bindings + 1;

    /// `Q8_D_MAX` of `inkling_control.comp`: the widest row of the q8 epilogue.
    pub const q8_d_max: u32 = 4096;

    /// The blob with the q8 epilogue. Only a q8 build has it.
    pub fn initQ8(ctx: *const vulkan_ctx.Context) InitError!InklingControl {
        comptime assert(q8_input.build_form == .q8);
        const spv = &spirv.q8.inkling_control_q8_spv;
        return .{ .core = try .init(ctx, spv, bindings_q8, @sizeOf(Push)) };
    }

    /// `record` of the q8 blob: one controller, whose rows go to the q8 binding.
    pub fn recordQ8(
        self: *const InklingControl,
        cb: vk.CommandBuffer,
        desc_set: vk.DescriptorSet,
        push: Push,
        rows: u32,
    ) void {
        assert(self.core.n_bindings == bindings_q8);
        checkControl(push, rows, 1);
        checkControlQ8(push);
        self.core.record(cb, desc_set, std.mem.asBytes(&push), .{ rows, 1, 1 });
    }

    /// `run` of the q8 blob: stage 5 receives the q8 rows.
    pub fn runQ8(
        self: *InklingControl,
        stages: *const [bindings_q8]Stage,
        push: Push,
        rows: u32,
    ) RunError!void {
        assert(self.core.n_bindings == bindings_q8);
        checkControl(push, rows, 1);
        checkControlQ8(push);
        assert(stages[bindings].bytes.len >= 4 * @as(u64, rows) * q8_input.rowWords(push.d));
        try self.core.run(stages, std.mem.asBytes(&push), .{ rows, 1, 1 });
    }

    pub fn deinit(self: *InklingControl) void {
        self.core.deinit();
    }

    /// Record one dispatch over `rows` rows of `ctrls` controllers.
    pub fn record(
        self: *const InklingControl,
        cb: vk.CommandBuffer,
        desc_set: vk.DescriptorSet,
        push: Push,
        rows: u32,
        ctrls: u32,
    ) void {
        checkControl(push, rows, ctrls);
        self.core.record(cb, desc_set, std.mem.asBytes(&push), .{ rows, ctrls, 1 });
    }

    pub fn run(
        self: *InklingControl,
        stages: *const [bindings]Stage,
        push: Push,
        rows: u32,
        ctrls: u32,
    ) RunError!void {
        checkControl(push, rows, ctrls);
        try self.core.run(stages, std.mem.asBytes(&push), .{ rows, ctrls, 1 });
    }
};

/// The K and V convs, the clips, the V norm, the log scale, and the KV write of one visit
/// (`inkling_prep.comp`).
pub const InklingPrep = struct {
    core: Core,
    kv: Kv,

    pub const lanes: u32 = 128;
    pub const bindings = 11;

    pub const requires: op_requires.OpRequires = .{
        .arch = .any,
        .runtime = .vulkan,
        .tolerance = .{ .relative = 1e-4 },
    };

    /// The KV element type of the region, one blob each.
    pub const Kv = enum { f32, f16 };

    /// Must match the `Params` block of `inkling_prep.comp`.
    pub const Push = extern struct {
        n_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        rank: u32,
        n_rows: u32,
        q_off: u32,
        q_rstride: u32,
        r_off: u32,
        r_rstride: u32,
        k_off: u32,
        k_rstride: u32,
        v_off: u32,
        v_rstride: u32,
        kt_off: u32,
        vt_off: u32,
        taps_rstride: u32,
        dynamic: u32,
        state_stride: u32,
        k_state_off: u32,
        v_state_off: u32,
        slot_rows: u32,
        wrap: u32,
        global: u32,
        qk_clip: f32,
        rel_clip: f32,
        eps: f32,
        conv_scale: f32,
    };

    pub fn init(ctx: *const vulkan_ctx.Context, kv: Kv) InitError!InklingPrep {
        const spv: []align(@alignOf(u32)) const u8 = switch (kv) {
            .f32 => &spirv.inkling_prep_spv,
            .f16 => &spirv.inkling_prep_f16_spv,
        };
        return .{ .core = try .init(ctx, spv, bindings, @sizeOf(Push)), .kv = kv };
    }

    pub fn deinit(self: *InklingPrep) void {
        self.core.deinit();
    }

    /// Record one dispatch over the `push.n_rows` rows of a step.
    pub fn record(
        self: *const InklingPrep,
        cb: vk.CommandBuffer,
        desc_set: vk.DescriptorSet,
        push: Push,
    ) void {
        checkPrep(push);
        self.core.record(cb, desc_set, std.mem.asBytes(&push), prepGrid(push));
    }

    pub fn run(self: *InklingPrep, stages: *const [bindings]Stage, push: Push) RunError!void {
        checkPrep(push);
        const row_bytes: u64 = @as(u64, push.slot_rows) * push.n_kv_heads * push.head_dim *
            (if (self.kv == .f16) @as(u64, 2) else 4);
        const slots = @min(
            @as(u64, stages[8].bytes.len) / 4 / push.state_stride,
            @min(stages[9].bytes.len / row_bytes, stages[10].bytes.len / row_bytes),
        );
        checkPrepRecords(rowTable(stages[0].bytes, push.n_rows), push, @intCast(slots));
        try self.core.run(stages, std.mem.asBytes(&push), prepGrid(push));
    }
};

/// The post conv of the attention output and the block rule (`inkling_conv_res.comp`).
pub const InklingConvRes = struct {
    core: Core,

    pub const bindings = 7;

    pub const requires: op_requires.OpRequires = .{
        .arch = .any,
        .runtime = .vulkan,
        .tolerance = .bit_exact,
    };

    /// Must match the `Params` block of `inkling_conv_res.comp`.
    pub const Push = extern struct {
        d: u32,
        n_rows: u32,
        x_rstride: u32,
        state_stride: u32,
        state_off: u32,
        block_start: u32,
        scale: f32,
    };

    pub fn init(ctx: *const vulkan_ctx.Context) InitError!InklingConvRes {
        return .{ .core = try .init(ctx, &spirv.inkling_conv_res_spv, bindings, @sizeOf(Push)) };
    }

    pub fn deinit(self: *InklingConvRes) void {
        self.core.deinit();
    }

    /// Record one dispatch over the `push.n_rows` rows of a step.
    pub fn record(
        self: *const InklingConvRes,
        cb: vk.CommandBuffer,
        desc_set: vk.DescriptorSet,
        push: Push,
    ) void {
        checkConvRes(push);
        self.core.record(cb, desc_set, std.mem.asBytes(&push), convGrid(push.d));
    }

    pub fn run(self: *InklingConvRes, stages: *const [bindings]Stage, push: Push) RunError!void {
        checkConvRes(push);
        const slots = stages[3].bytes.len / 4 / push.state_stride;
        const records = rowTable(stages[0].bytes, push.n_rows);
        checkStateRecords(records, push.state_stride, @intCast(slots));
        try self.core.run(stages, std.mem.asBytes(&push), convGrid(push.d));
    }
};

/// The expert sum, its post conv, the residual, and the keep (`moe_sum_conv.comp`).
pub const MoeSumConv = struct {
    core: Core,

    pub const bindings = 8;

    pub const requires: op_requires.OpRequires = .{
        .arch = .any,
        .runtime = .vulkan,
        .tolerance = .bit_exact,
    };

    /// Must match the `Params` block of `moe_sum_conv.comp`.
    pub const Push = extern struct {
        d: u32,
        n_rows: u32,
        used: u32,
        state_stride: u32,
        state_off: u32,
        keep: u32,
        keep_off: u32,
        keep_rstride: u32,
        scale: f32,
    };

    pub fn init(ctx: *const vulkan_ctx.Context) InitError!MoeSumConv {
        return .{ .core = try .init(ctx, &spirv.moe_sum_conv_spv, bindings, @sizeOf(Push)) };
    }

    pub fn deinit(self: *MoeSumConv) void {
        self.core.deinit();
    }

    /// Record one dispatch over the `push.n_rows` rows of a step.
    pub fn record(
        self: *const MoeSumConv,
        cb: vk.CommandBuffer,
        desc_set: vk.DescriptorSet,
        push: Push,
    ) void {
        checkMoeSum(push);
        self.core.record(cb, desc_set, std.mem.asBytes(&push), convGrid(push.d));
    }

    pub fn run(self: *MoeSumConv, stages: *const [bindings]Stage, push: Push) RunError!void {
        checkMoeSum(push);
        const slots = stages[4].bytes.len / 4 / push.state_stride;
        const records = rowTable(stages[0].bytes, push.n_rows);
        checkStateRecords(records, push.state_stride, @intCast(slots));
        try self.core.run(stages, std.mem.asBytes(&push), convGrid(push.d));
    }
};

/// The pipeline of one kernel, and the set and host buffers of its one-shot run.
const Core = struct {
    ctx: *const vulkan_ctx.Context,
    pipeline: Pipeline,
    oneshot: OneShot,
    n_bindings: u32,
    bufs: [bindings_max]HostBuffer,

    fn init(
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

    fn deinit(self: *Core) void {
        for (&self.bufs) |*b| {
            b.deinit();
        }

        self.oneshot.deinit(self.ctx);
        self.pipeline.deinit(self.ctx);
    }

    fn record(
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
    fn run(self: *Core, stages: []const Stage, push: []const u8, grid: [3]u32) RunError!void {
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

/// The scale of the short conv of the naive op: `1 / sqrt(n)`, with n = 9 terms on dynamic taps
/// and 5 without, in f32.
pub fn convScale(dynamic: bool) f32 {
    const terms: f32 = if (dynamic) 9 else 5;
    const scale: f32 = 1.0 / @sqrt(terms);
    assert(scale > 0);
    return scale;
}

/// The value of `pos_limit` for a table whose positions have no bound here.
pub const no_pos_limit: u32 = std.math.maxInt(u32);

/// Bound every record of a row table against the buffers of a dispatch. A slot must name a state
/// slot, and a position must stay under `pos_limit`: `slot_rows` for a global KV region, else
/// `no_pos_limit` (a ring index is `pos % slot_rows`). The rows of a slot must ascend.
pub fn checkRecords(records: []align(1) const StepRowRecord, slots: u32, pos_limit: u32) void {
    assert(records.len <= limits.step_rows_max);
    assert(slots >= 1);
    for (records, 0..) |rec, i| {
        assert(rec.slot < slots);
        assert(rec.pos < pos_limit);
        for (records[0..i]) |before| {
            if (before.slot == rec.slot) assert(before.pos < rec.pos);
        }
    }
}

/// `checkRecords` for the conv kernels, with the 32-bit state index of the shader.
pub fn checkStateRecords(
    records: []align(1) const StepRowRecord,
    state_stride: u32,
    slots: u32,
) void {
    assert(@as(u64, slots) * state_stride <= std.math.maxInt(u32));
    checkRecords(records, slots, no_pos_limit);
}

/// `checkRecords` for the prep, with the 32-bit state and KV indexes of the shader.
pub fn checkPrepRecords(
    records: []align(1) const StepRowRecord,
    push: InklingPrep.Push,
    slots: u32,
) void {
    const kv: u64 = @as(u64, push.n_kv_heads) * push.head_dim;
    assert(@as(u64, slots) * push.slot_rows * kv <= std.math.maxInt(u32));
    assert(@as(u64, slots) * push.state_stride <= std.math.maxInt(u32));
    checkRecords(records, slots, if (push.wrap == 1) no_pos_limit else push.slot_rows);
}

/// The q and r ranges of a prep must not overlap when the caller binds one buffer to both. The
/// rows of the two ranges must also tile with one stride. `checkPrep` cannot see the aliasing,
/// because the push names no buffers.
pub fn checkPrepQrShared(push: InklingPrep.Push) void {
    const q_w = push.n_heads * push.head_dim;
    const r_w = push.n_heads * push.rank;
    const q_end = @as(u64, push.q_off) + q_w;
    const r_end = @as(u64, push.r_off) + r_w;
    assert(q_end <= push.r_off or r_end <= push.q_off);
    if (push.n_rows > 1) {
        assert(push.q_rstride == push.r_rstride);
        const lo = @min(push.q_off, push.r_off);
        assert(@max(q_end, r_end) - lo <= push.q_rstride);
    }
}

// -- helpers ----------------------------------------------------------------

/// The records of the first `n_rows` rows of a staged table.
fn rowTable(bytes: []u8, n_rows: u32) []align(1) const StepRowRecord {
    assert(bytes.len >= @as(usize, n_rows) * @sizeOf(StepRowRecord));
    const all = std.mem.bytesAsSlice(StepRowRecord, bytes[0 .. n_rows * @sizeOf(StepRowRecord)]);
    return all;
}

/// The 2-D write layout of `rows` x `cols` blocks of `w` floats must not overlap: each block
/// stride holds a block, and one axis nests inside the other.
fn checkTiling(rows: u32, rstride: u32, cols: u32, cstride: u32, w: u32) void {
    assert(w >= 1);
    if (rows > 1) assert(rstride >= w);
    if (cols > 1) assert(cstride >= w);
    if (rows > 1 and cols > 1) {
        const r: u64 = rstride;
        const c: u64 = cstride;
        assert(c >= rows * r or r >= cols * c);
    }
}

fn checkRows(rows: u32) void {
    assert(rows >= 1);
    assert(rows <= limits.step_rows_max);
}

fn checkMix(push: InklingMix.Push, rows: u32) void {
    checkRows(rows);
    assert(push.d >= 1);
    assert(push.n_blocks < InklingMix.states_max);
    assert(push.n_queries <= InklingMix.queries_max);
    assert(push.norm <= 1);
    assert(push.mix_eps > 0);
    if (push.norm == 1) assert(push.norm_eps > 0);
    if (push.n_blocks > 0) {
        // The shader reads depth row `blockAt(k)` of the row at `blockAt(k) * d`.
        var max_block: u32 = 0;
        for (0..push.n_blocks) |k| {
            max_block = @max(max_block, InklingMix.blockAt(push.blocks, @intCast(k)));
        }

        assert((@as(u64, max_block) + 1) * push.d <= push.depth_rstride);
    }

    checkTiling(rows, push.out_rstride, @max(push.n_queries, 1), push.out_ostride, push.d);
}

/// The staged buffers must hold the largest index that the push reaches.
fn checkMixBuffers(
    stages: *const [InklingMix.bindings]Stage,
    push: InklingMix.Push,
    rows: u32,
) void {
    const n_out: u64 = @max(push.n_queries, 1);
    const out_floats = (n_out - 1) * push.out_ostride + (@as(u64, rows) - 1) * push.out_rstride +
        push.d;
    assert(stages[4].bytes.len >= 4 * out_floats);
    if (push.n_blocks == 0) return;

    var max_block: u32 = 0;
    for (0..push.n_blocks) |k| {
        max_block = @max(max_block, InklingMix.blockAt(push.blocks, @intCast(k)));
    }

    const depth_floats = (@as(u64, rows) - 1) * push.depth_rstride +
        (@as(u64, max_block) + 1) * push.d;
    assert(stages[0].bytes.len >= 4 * depth_floats);
}

/// The q8 epilogue quantizes the row of one query in blocks of 32 from its copy in `lds_sum`.
fn checkMixQ8(push: InklingMix.Push) void {
    assert(push.n_queries <= 1);
    assert(push.d % q8_input.block_values == 0);
    assert(push.d <= InklingMix.q8_d_max);
}

/// The q8 epilogue quantizes the row in blocks of 32 from its copy in `lds_row`.
fn checkControlQ8(push: InklingControl.Push) void {
    assert(push.d % q8_input.block_values == 0);
    assert(push.d <= InklingControl.q8_d_max);
}

fn checkGate(push: InklingGate.Push, rows: u32, ctrls: u32) void {
    checkRows(rows);
    assert(ctrls >= 1);
    assert(ctrls <= controllers_max);
    assert(push.d >= 1);
    assert(push.eps > 0);
    checkTiling(rows, push.out_rstride, ctrls, push.out_cstride, 2 * push.d);
}

fn checkControl(push: InklingControl.Push, rows: u32, ctrls: u32) void {
    checkRows(rows);
    assert(ctrls >= 1);
    assert(ctrls <= controllers_max);
    assert(push.d >= 1);
    assert(push.eps > 0);
    // The gain and the forget logits of a row must not overlap.
    assert(push.forget_off >= push.d);
    checkTiling(rows, push.out_rstride, ctrls, push.out_cstride, push.d);
}

fn checkPrep(push: InklingPrep.Push) void {
    checkRows(push.n_rows);
    assert(push.n_kv_heads >= 1);
    assert(push.n_heads % push.n_kv_heads == 0);
    assert(push.head_dim >= 1);
    assert(push.head_dim <= InklingPrep.lanes);
    assert(push.rank >= 1);
    assert(push.rank <= InklingPrep.lanes);
    assert(push.dynamic <= 1);
    assert(push.wrap <= 1);
    assert(push.global <= 1);
    assert(push.slot_rows >= 1);
    assert(push.qk_clip > 0);
    assert(push.rel_clip > 0);
    assert(push.eps > 0);
    assert(push.conv_scale == convScale(push.dynamic == 1));
    const kv = push.n_kv_heads * push.head_dim;
    // The K and V histories of a slot must not overlap, and both must sit inside the slot.
    const k_end = @as(u64, push.k_state_off) + 3 * kv;
    const v_end = @as(u64, push.v_state_off) + 3 * kv;
    assert(k_end <= push.v_state_off or v_end <= push.k_state_off);
    assert(@max(k_end, v_end) <= push.state_stride);
    // The q and r rows are read and written in place, so the rows must not overlap. The proj
    // binding is read only, and its strides only need to hold a row.
    if (push.n_rows > 1) {
        assert(push.q_rstride >= push.n_heads * push.head_dim);
        assert(push.r_rstride >= push.n_heads * push.rank);
        assert(push.k_rstride >= kv);
        assert(push.v_rstride >= kv);
        if (push.dynamic == 1) assert(push.taps_rstride >= 4 * push.n_kv_heads);
    }
}

fn checkConvRes(push: InklingConvRes.Push) void {
    checkRows(push.n_rows);
    assert(push.d >= 1);
    assert(push.x_rstride >= push.d);
    assert(push.block_start <= 1);
    assert(@as(u64, push.state_off) + 3 * push.d <= push.state_stride);
    assert(push.scale == convScale(false));
}

fn checkMoeSum(push: MoeSumConv.Push) void {
    checkRows(push.n_rows);
    assert(push.d >= 1);
    assert(push.used >= 1);
    assert(push.used <= limits.moe_used_max);
    assert(push.keep <= 1);
    if (push.keep == 1) assert(push.keep_rstride >= push.d);
    assert(@as(u64, push.state_off) + 3 * push.d <= push.state_stride);
    assert(push.scale == convScale(false));
}

fn prepGrid(push: InklingPrep.Push) [3]u32 {
    return .{ push.n_kv_heads + push.n_heads, push.n_rows, 1 };
}

fn convGrid(d: u32) [3]u32 {
    assert(d >= 1);
    return .{ std.math.divCeil(u32, d, conv_lanes) catch unreachable, 1, 1 };
}

// -- tests ------------------------------------------------------------------

test "packBlocks: state k reads byte k % 4 of word k / 4" {
    const words = InklingMix.packBlocks(&.{ 1, 2, 3, 4, 5, 7 });
    try std.testing.expectEqual(@as(u32, 0x04030201), words[0]);
    try std.testing.expectEqual(@as(u32, 0x00000705), words[1]);
    try std.testing.expectEqual(@as(u32, 0), words[2]);
}

test "push blocks fit the 128-byte guarantee and keep the shader layout" {
    try std.testing.expect(@sizeOf(InklingMix.Push) <= 128);
    try std.testing.expect(@sizeOf(InklingPrep.Push) <= 128);
    try std.testing.expectEqual(@as(usize, 27 * 4), @sizeOf(InklingPrep.Push));
    // The `uvec4` of the mix shader sits at offset 0 under std430.
    try std.testing.expectEqual(@as(usize, 0), @offsetOf(InklingMix.Push, "blocks"));
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(StepRowRecord));
}

test "blockAt inverts packBlocks for 15 states" {
    var indices: [15]u32 = undefined;
    for (&indices, 0..) |*b, k| {
        b.* = @intCast(255 - 7 * k);
    }

    const words = InklingMix.packBlocks(&indices);
    for (indices, 0..) |b, k| {
        try std.testing.expectEqual(b, InklingMix.blockAt(words, @intCast(k)));
    }
}

test "checkRecords accepts ascending rows of a slot that are not adjacent" {
    const rows = [_]StepRowRecord{
        .{ .slot = 2, .pos = 4, .tau = 1 },
        .{ .slot = 0, .pos = 0, .tau = 1 },
        .{ .slot = 2, .pos = 5, .tau = 1 },
    };
    checkRecords(&rows, 3, 6);
    checkRecords(&rows, 3, no_pos_limit);
}

test "checkPrepQrShared accepts q and r side by side in one row" {
    var push = std.mem.zeroes(InklingPrep.Push);
    push.n_heads = 2;
    push.head_dim = 4;
    push.rank = 2;
    push.n_rows = 3;
    push.q_off = 0;
    push.r_off = 8;
    push.q_rstride = 12;
    push.r_rstride = 12;
    checkPrepQrShared(push);
}
