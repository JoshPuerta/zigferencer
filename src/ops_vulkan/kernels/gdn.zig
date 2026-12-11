//! The Gated DeltaNet kernel wrappers of the Qwen3.5 and Qwen4 linear-attention layers: the decode
//! step and the chunk-parallel prefill.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;
const vk = @import("vulkan");
const limits = @import("../../core/limits.zig");
const gdn = @import("../../ops/gdn.zig");
const op_requires = @import("../../core/op_requires.zig");
const vulkan_ctx = @import("../vulkan_ctx.zig");

const spirv = @import("spirv.zig");
const max_workgroups_x = @import("pipeline.zig").max_workgroups_x;
const Pipeline = @import("pipeline.zig").Pipeline;
const allocateOnePrimaryCmdBuffer = @import("pipeline.zig").allocateOnePrimaryCmdBuffer;
const updateStorageBindings = @import("pipeline.zig").updateStorageBindings;
const createComputePipeline = @import("pipeline.zig").createComputePipeline;
const allocateOneSet = @import("pipeline.zig").allocateOneSet;
const HostBuffer = @import("memory.zig").HostBuffer;
const OneShot = @import("submit.zig").OneShot;

const log = std.log.scoped(.gpu);

// -- constants --------------------------------------------------------------

/// Two tokens make the run loop of a lanes blob take its back edge.
const boot_tokens: u32 = 2;
const boot_eps: f32 = 1e-6;
const boot_seed: u64 = 0x6744_6e42_6f6f_7431;

// -- types ------------------------------------------------------------------

/// The inputs of the boot check in the split layout, one row for each token.
const BootInputs = struct {
    qkv: []f32,
    z: []f32,
    alpha: []f32,
    beta: []f32,
    conv_w: []f32,
    ssm_a: []f32,
    dt_bias: []f32,
    ssm_norm: []f32,
    state: []f32,
    conv: []f32,

    /// Values from a fixed seed. A rate of -0.5 to -1.5 and a softplus input of at least -0.5
    /// hold the decay under 0.8, so a state word that the step skips moves the state by 20
    /// percent or more. A small tap keeps the conv output near its input.
    fn init(arena: Allocator, d: gdn.Dims) Allocator.Error!BootInputs {
        assert(d.n_k_heads == 1);
        assert(d.conv_kernel == limits.gdn_conv_taps);
        var prng: std.Random.DefaultPrng = .init(boot_seed);
        const r = prng.random();
        const t: usize = boot_tokens;
        const self: BootInputs = .{
            .qkv = try uniform(arena, r, t * d.convDim()),
            .z = try uniform(arena, r, t * d.valueDim()),
            .alpha = try uniform(arena, r, t * d.n_v_heads),
            .beta = try uniform(arena, r, t * d.n_v_heads),
            .conv_w = try uniform(arena, r, d.conv_kernel * d.convDim()),
            .ssm_a = try uniform(arena, r, d.n_v_heads),
            .dt_bias = try uniform(arena, r, d.n_v_heads),
            .ssm_norm = try uniform(arena, r, d.head_dim),
            .state = try uniform(arena, r, d.stateLen()),
            .conv = try uniform(arena, r, d.convStateLen()),
        };
        for (self.conv_w) |*v| {
            v.* *= 0.25;
        }
        for (self.ssm_a) |*v| {
            v.* = -(r.float(f32) + 0.5);
        }
        for (self.dt_bias) |*v| {
            v.* = 0.5 + r.float(f32) * 0.5;
        }
        return self;
    }
};

/// The readout of every token, and the state and the conv ring after the last one.
const BootOutputs = struct {
    o: []f32,
    state: []f32,
    conv: []f32,
};

/// The order of the value heads in the output of a GDN kernel. The tiled order holds head
/// `k + n_k * r`, and the grouped order holds head `v_per_k * k + r`, for key head `k` and repeat
/// `r`. A folded `ssm_out` with a head regroup reads the grouped order. Every input keeps the
/// tiled order.
pub const GdnHeadOrder = enum { tiled, grouped };

/// Gated-DeltaNet decode kernel for one Qwen3.5 GDN layer. It mirrors `step()` in
/// `src/ops/gdn.zig`, and `run` is the standalone form of the self-test. `head_dim` must be
/// `limits.gdn_head_dim`, and `n_v_heads` must be at most `limits.gdn_max_v_per_k` whole multiples
/// of `n_k_heads`.
pub const GdnDecode = struct {
    ctx: *const vulkan_ctx.Context,
    pipeline: Pipeline,
    oneshot: OneShot,
    bufs: [11]HostBuffer,
    form: Form = .split_silu,
    /// The schedule of the bound blob. A lanes blob takes one value head count alone.
    schedule: Schedule = .memory,
    /// The SPIR-V of the bound blob, so a test can read the workgroup that it declares.
    code: []align(@alignOf(u32)) const u8,

    pub const n_bindings = 11;

    /// The two schedules of `gdn_decode.comp`. Both give equal bits.
    pub const Schedule = union(enum) {
        /// 128 lanes a key head walk its value heads in turn. It serves every shape.
        memory,
        /// 128 lanes for each value head of a key head, the state held for the run. The payload
        /// is the value heads of a key head.
        lanes: u32,

        /// The lanes of one workgroup.
        pub fn workgroupLanes(self: Schedule) u32 {
            return switch (self) {
                .memory => limits.gdn_head_dim,
                .lanes => |v_per_k| limits.gdn_head_dim * v_per_k,
            };
        }

        /// The LDS bytes of one workgroup: q, k, and one readout row for each lane group.
        pub fn sharedBytes(self: Schedule) u32 {
            const groups: u32 = switch (self) {
                .memory => 1,
                .lanes => |v_per_k| v_per_k,
            };
            return @sizeOf(f32) * limits.gdn_head_dim * (2 + groups);
        }

        /// The smallest limits that hold this workgroup.
        pub fn fitExact(self: Schedule) Fit {
            const lanes = self.workgroupLanes();
            return .{ .invocations = lanes, .size_x = lanes, .shared_bytes = self.sharedBytes() };
        }
    };

    /// The GDN shape of a card that picks the schedule.
    pub const Heads = struct {
        /// The value heads of a key head.
        v_per_k: u32,
        conv_taps: u32,
    };

    /// The compute limits of a device that a workgroup must fit.
    pub const Fit = struct {
        invocations: u32,
        size_x: u32,
        shared_bytes: u32,

        pub fn of(l: vk.PhysicalDeviceLimits) Fit {
            return .{
                .invocations = l.max_compute_work_group_invocations,
                .size_x = l.max_compute_work_group_size[0],
                .shared_bytes = l.max_compute_shared_memory_size,
            };
        }

        pub fn holds(self: Fit, schedule: Schedule) bool {
            const lanes = schedule.workgroupLanes();
            if (lanes > self.invocations or lanes > self.size_x) return false;
            return schedule.sharedBytes() <= self.shared_bytes;
        }
    };

    /// The bindings of the `fused_sigmoid` form: q | k | v | z, beta_in | alpha, conv_w, ssm_a,
    /// dt_bias, ssm_norm, state, conv_state, o_out.
    pub const n_bindings_fused = 9;

    /// The input layout and the gate of the gated norm.
    pub const Form = enum {
        /// Qwen3.5: q | k | v, z, alpha, and beta_in in their own buffers, and the SiLU gate.
        split_silu,
        /// Qwen4: the outputs of the fused `attn_qkv_gate` and `ssm_beta_alpha` linears as they
        /// are, and the sigmoid gate (`gdn.OutputGate.sigmoid`). The output holds the tiled order.
        fused_sigmoid,
    };

    pub const requires: op_requires.OpRequires = .{
        .arch = .any,
        .runtime = .vulkan,
        // The GPU `exp`, `sigmoid`, `silu`, and `inversesqrt` round differently
        // from the CPU intrinsics.
        .tolerance = .{ .relative = 1e-4 },
    };

    pub const Push = extern struct {
        d: u32,
        k: u32,
        n_k: u32,
        n_v: u32,
        eps: f32,
        n_tokens: u32 = 1,
        // The multi-slot form: the first batched row, and the element offsets of the slot region in
        // the state and conv buffers. All zero reproduces the single-slot dispatch bit for bit.
        row0: u32 = 0,
        state_off: u32 = 0,
        conv_off: u32 = 0,
    };

    pub const InitError = error{NoSuitableMemoryType} ||
        Pipeline.InitError || OneShot.InitError;

    /// The memory form of the `split_silu` form in the tiled order.
    pub fn init(ctx: *const vulkan_ctx.Context) InitError!GdnDecode {
        return initBlob(ctx, .split_silu, .tiled, .memory);
    }

    /// The kernel of `form` for a card of `heads`. The `split_silu` form writes the tiled order.
    pub fn initForm(ctx: *const vulkan_ctx.Context, form: Form, heads: Heads) InitError!GdnDecode {
        return initBlob(ctx, form, .tiled, pick(ctx, form, .tiled, heads));
    }

    /// The `split_silu` kernel for a card of `heads` that writes its output in `order`.
    pub fn initWith(
        ctx: *const vulkan_ctx.Context,
        order: GdnHeadOrder,
        heads: Heads,
    ) InitError!GdnDecode {
        return initBlob(ctx, .split_silu, order, pick(ctx, .split_silu, order, heads));
    }

    /// The blob of `form`, `order`, and `schedule`. A lanes schedule must name a blob of
    /// `lanesSpv` that the device fits. The tests bind the memory form here as the order oracle.
    pub fn initBlob(
        ctx: *const vulkan_ctx.Context,
        form: Form,
        order: GdnHeadOrder,
        schedule: Schedule,
    ) InitError!GdnDecode {
        // The fused form writes the tiled order alone.
        assert(form == .split_silu or order == .tiled);
        assert(Fit.of(ctx.physical_device_props.limits).holds(schedule));
        const spv = blobSpv(form, order, schedule).?;
        const bindings: u32 = switch (form) {
            .split_silu => n_bindings,
            .fused_sigmoid => n_bindings_fused,
        };
        const pipeline = try Pipeline.init(ctx, spv, bindings, @sizeOf(Push));
        errdefer pipeline.deinit(ctx);

        const oneshot = try OneShot.init(ctx, pipeline.set_layout, bindings);
        return .{
            .ctx = ctx,
            .pipeline = pipeline,
            .oneshot = oneshot,
            .bufs = @splat(.{ .ctx = ctx }),
            .form = form,
            .schedule = schedule,
            .code = spv,
        };
    }

    /// The schedule of a card: the lanes blob of its value heads when one exists, the card has
    /// `limits.gdn_conv_taps` taps, and the device fits the workgroup. Else the memory form, with
    /// one log line when the device alone refuses the lanes blob.
    pub fn pick(
        ctx: *const vulkan_ctx.Context,
        form: Form,
        order: GdnHeadOrder,
        heads: Heads,
    ) Schedule {
        const fit = Fit.of(ctx.physical_device_props.limits);
        const schedule = pickFor(form, order, heads, fit);
        const lanes: Schedule = .{ .lanes = heads.v_per_k };
        if (schedule == .memory and pickFor(form, order, heads, lanes.fitExact()) != .memory) {
            log.info("the device takes {d} lanes and {d} LDS bytes in a workgroup, and the GDN " ++
                "lanes blob takes {d} and {d}: the GDN step runs the memory form", .{
                @min(fit.invocations, fit.size_x),
                fit.shared_bytes,
                lanes.workgroupLanes(),
                lanes.sharedBytes(),
            });
        }
        return schedule;
    }

    /// `pick` on the limits `fit`, with no log.
    pub fn pickFor(form: Form, order: GdnHeadOrder, heads: Heads, fit: Fit) Schedule {
        if (heads.conv_taps != limits.gdn_conv_taps) return .memory;
        if (lanesSpv(form, order, heads.v_per_k) == null) return .memory;
        const lanes: Schedule = .{ .lanes = heads.v_per_k };
        return if (fit.holds(lanes)) lanes else .memory;
    }

    /// The blob of `form`, `order`, and `schedule`. Null: the build holds no such lanes blob.
    pub fn blobSpv(
        form: Form,
        order: GdnHeadOrder,
        schedule: Schedule,
    ) ?[]align(@alignOf(u32)) const u8 {
        return switch (schedule) {
            .memory => memorySpv(form, order),
            .lanes => |v_per_k| lanesSpv(form, order, v_per_k),
        };
    }

    fn memorySpv(form: Form, order: GdnHeadOrder) []align(@alignOf(u32)) const u8 {
        return switch (form) {
            .fused_sigmoid => &spirv.gated.gdn_decode_fused_sigmoid_spv,
            .split_silu => switch (order) {
                .tiled => &spirv.gdn_decode_spv,
                .grouped => &spirv.gdn_decode_grouped_spv,
            },
        };
    }

    /// The lanes blob of `form`, `order`, and `v_per_k` value heads a key head. Null: no model on
    /// record has the shape, so the build holds no blob for it.
    pub fn lanesSpv(
        form: Form,
        order: GdnHeadOrder,
        v_per_k: u32,
    ) ?[]align(@alignOf(u32)) const u8 {
        return switch (form) {
            .fused_sigmoid => switch (v_per_k) {
                2 => &spirv.gated.gdn_decode_fused_sigmoid_heads2_spv,
                else => null,
            },
            .split_silu => switch (order) {
                .tiled => switch (v_per_k) {
                    1 => &spirv.gdn_decode_heads1_spv,
                    2 => &spirv.gdn_decode_heads2_spv,
                    else => null,
                },
                .grouped => switch (v_per_k) {
                    3 => &spirv.gdn_decode_grouped_heads3_spv,
                    else => null,
                },
            },
        };
    }

    pub fn deinit(self: *GdnDecode) void {
        for (&self.bufs) |*b| {
            b.deinit();
        }

        self.oneshot.deinit(self.ctx);
        self.pipeline.deinit(self.ctx);
    }

    /// Record one single-token GDN decode dispatch, the fused-runner form. The caller owns the
    /// command buffer, and its set holds the 11 bindings of gdn_decode.comp on persistent device
    /// buffers.
    pub fn recordInto(
        self: *const GdnDecode,
        cb: vk.CommandBuffer,
        desc_set: vk.DescriptorSet,
        n_k_heads: u32,
        n_v_heads: u32,
        head_dim: u32,
        conv_kernel: u32,
        eps: f32,
    ) void {
        self.recordChunk(cb, desc_set, n_k_heads, n_v_heads, head_dim, conv_kernel, eps, 1);
    }

    /// Record the GDN recurrence of a whole prefill chunk as one dispatch. The result is
    /// bit-identical to `n_tokens` per-token dispatches, and it runs the host dispatch and
    /// pipeline-barrier cost once. That is the prefill win.
    pub fn recordChunk(
        self: *const GdnDecode,
        cb: vk.CommandBuffer,
        desc_set: vk.DescriptorSet,
        n_k_heads: u32,
        n_v_heads: u32,
        head_dim: u32,
        conv_kernel: u32,
        eps: f32,
        n_tokens: u32,
    ) void {
        self.recordRun(
            cb,
            desc_set,
            n_k_heads,
            n_v_heads,
            head_dim,
            conv_kernel,
            eps,
            n_tokens,
            0,
            0,
            0,
        );
    }

    /// Record one slot run of a mixed batch: `n_tokens` rows from batched row `row0`, on the state
    /// and conv regions of that slot at the given element offsets. Runs of different slots touch
    /// disjoint state and rows, so they need no barrier.
    pub fn recordRun(
        self: *const GdnDecode,
        cb: vk.CommandBuffer,
        desc_set: vk.DescriptorSet,
        n_k_heads: u32,
        n_v_heads: u32,
        head_dim: u32,
        conv_kernel: u32,
        eps: f32,
        n_tokens: u32,
        row0: u32,
        state_off: u32,
        conv_off: u32,
    ) void {
        // Check the head shape: `vconv` of the shader holds one float per value head of a key head.
        std.debug.assert(head_dim == limits.gdn_head_dim);
        std.debug.assert(n_k_heads >= 1);
        std.debug.assert(n_v_heads % n_k_heads == 0);
        std.debug.assert(n_v_heads / n_k_heads <= limits.gdn_max_v_per_k);
        std.debug.assert(n_tokens >= 1);
        // A lanes blob takes its lane groups from its build, not from the push.
        if (self.schedule == .lanes) {
            assert(n_v_heads / n_k_heads == self.schedule.lanes);
            assert(conv_kernel == limits.gdn_conv_taps);
        }

        // Bind the pipeline and the descriptor set.
        self.ctx.vkd.cmdBindPipeline(cb, .compute, self.pipeline.handle);
        const sets = [_]vk.DescriptorSet{desc_set};
        self.ctx.vkd.cmdBindDescriptorSets(
            cb,
            .compute,
            self.pipeline.pipeline_layout,
            0,
            &sets,
            null,
        );

        // Push the run and dispatch one workgroup per key head. The lane groups of a workgroup
        // own the value heads of its key head.
        const groups = n_k_heads;
        assert(groups <= max_workgroups_x);
        const push: Push = .{
            .d = head_dim,
            .k = conv_kernel,
            .n_k = n_k_heads,
            .n_v = n_v_heads,
            .eps = eps,
            .n_tokens = n_tokens,
            .row0 = row0,
            .state_off = state_off,
            .conv_off = conv_off,
        };
        self.ctx.vkd.cmdPushConstants(
            cb,
            self.pipeline.pipeline_layout,
            .{ .compute_bit = true },
            0,
            @sizeOf(Push),
            @ptrCast(&push),
        );
        self.ctx.vkd.cmdDispatch(cb, groups, 1, 1);
    }

    /// Whether the bound blob takes a card of these heads and taps. The memory form takes every
    /// card that `recordRun` takes.
    pub fn takes(self: *const GdnDecode, n_k_heads: u32, n_v_heads: u32, conv_kernel: u32) bool {
        return switch (self.schedule) {
            .memory => true,
            .lanes => |v_per_k| n_v_heads == v_per_k * n_k_heads and
                conv_kernel == limits.gdn_conv_taps,
        };
    }

    pub const RunError = error{ DimMismatch, NoSuitableMemoryType } ||
        vk.DeviceWrapper.CreateBufferError ||
        vk.DeviceWrapper.AllocateMemoryError ||
        vk.DeviceWrapper.BindBufferMemoryError ||
        vk.DeviceWrapper.MapMemoryError ||
        vk.DeviceWrapper.BeginCommandBufferError ||
        vk.DeviceWrapper.EndCommandBufferError ||
        vk.DeviceWrapper.QueueSubmitError ||
        vk.DeviceWrapper.QueueWaitIdleError ||
        vk.DeviceWrapper.ResetCommandBufferError;

    /// Run one GDN decode step. `state` and `conv_state` are read in and
    /// written back. `o_out` takes the readout. The shapes and the tolerance
    /// match `gdn.step` in `src/ops/gdn.zig`.
    pub fn run(
        self: *GdnDecode,
        n_k_heads: u32,
        n_v_heads: u32,
        head_dim: u32,
        conv_kernel: u32,
        qkv: []const f32,
        z: []const f32,
        alpha: []const f32,
        beta_in: []const f32,
        conv_w: []const f32,
        ssm_a: []const f32,
        dt_bias: []const f32,
        ssm_norm: []const f32,
        eps: f32,
        state: []f32,
        conv_state: []f32,
        o_out: []f32,
    ) RunError!void {
        std.debug.assert(self.form == .split_silu);

        // Check every slice against the head shape.
        const key_dim: usize = @as(usize, n_k_heads) * head_dim;
        const value_dim: usize = @as(usize, n_v_heads) * head_dim;
        const conv_dim: usize = 2 * key_dim + value_dim;
        if (head_dim != limits.gdn_head_dim or n_v_heads % n_k_heads != 0) return error.DimMismatch;
        if (n_v_heads / n_k_heads > limits.gdn_max_v_per_k) return error.DimMismatch;
        if (!self.takes(n_k_heads, n_v_heads, conv_kernel)) return error.DimMismatch;
        if (qkv.len != conv_dim or z.len != value_dim or o_out.len != value_dim) {
            return error.DimMismatch;
        }
        if (alpha.len != n_v_heads or beta_in.len != n_v_heads or ssm_a.len != n_v_heads or
            dt_bias.len != n_v_heads)
        {
            return error.DimMismatch;
        }
        if (conv_w.len != @as(usize, conv_kernel) * conv_dim) return error.DimMismatch;
        if (ssm_norm.len != head_dim) return error.DimMismatch;
        if (state.len != @as(usize, n_v_heads) * head_dim * head_dim) return error.DimMismatch;
        if (conv_state.len != @as(usize, conv_kernel - 1) * conv_dim) return error.DimMismatch;

        // Upload all inputs (bindings 0..10). state/conv_state are in/out.
        const inputs = [n_bindings][]const f32{
            qkv,
            z,
            alpha,
            beta_in,
            conv_w,
            ssm_a,
            dt_bias,
            ssm_norm,
            state,
            conv_state,
            o_out,
        };
        var infos: [n_bindings]vk.DescriptorBufferInfo = undefined;
        for (&self.bufs, inputs, 0..) |*buf, src, i| {
            const bytes: vk.DeviceSize = @intCast(src.len * @sizeOf(f32));
            try buf.ensure(bytes);
            if (i != 10) {
                @memcpy(buf.sliceTyped(f32, src.len), src); // o_out is write-only
            }

            infos[i] = .{ .buffer = buf.buffer, .offset = 0, .range = bytes };
        }

        updateStorageBindings(self.ctx, self.oneshot.desc_set, &infos);

        // Record one dispatch at the single-slot push defaults.
        try self.ctx.vkd.resetCommandBuffer(self.oneshot.cmd_buffer, .{});
        const begin: vk.CommandBufferBeginInfo = .{ .flags = .{ .one_time_submit_bit = true } };
        try self.ctx.vkd.beginCommandBuffer(self.oneshot.cmd_buffer, &begin);
        self.recordInto(
            self.oneshot.cmd_buffer,
            self.oneshot.desc_set,
            n_k_heads,
            n_v_heads,
            head_dim,
            conv_kernel,
            eps,
        );
        try self.ctx.vkd.endCommandBuffer(self.oneshot.cmd_buffer);

        // Submit, wait, and read the state, the ring, and the readout back.
        const cmds = [_]vk.CommandBuffer{self.oneshot.cmd_buffer};
        const submits = [_]vk.SubmitInfo{
            .{ .command_buffer_count = 1, .p_command_buffers = &cmds },
        };
        try self.ctx.vkd.queueSubmit(self.ctx.queue, &submits, .null_handle);
        try self.ctx.vkd.queueWaitIdle(self.ctx.queue);

        @memcpy(state, self.bufs[8].sliceTyped(f32, state.len));
        @memcpy(conv_state, self.bufs[9].sliceTyped(f32, conv_state.len));
        @memcpy(o_out, self.bufs[10].sliceTyped(f32, o_out.len));
    }

    /// Run `n_tokens` tokens through one `recordChunk` dispatch. The batched buffers (qkv, z,
    /// alpha, beta_in, o_out) hold n_tokens rows each, and the weights, the state, and conv_state
    /// hold one. The self-test compares it with n_tokens CPU `gdn.step` calls.
    pub fn runChunk(
        self: *GdnDecode,
        n_tokens: u32,
        n_k_heads: u32,
        n_v_heads: u32,
        head_dim: u32,
        conv_kernel: u32,
        qkv: []const f32, // [n_tokens*conv_dim]
        z: []const f32, // [n_tokens*value_dim]
        alpha: []const f32, // [n_tokens*n_v]
        beta_in: []const f32, // [n_tokens*n_v]
        conv_w: []const f32,
        ssm_a: []const f32,
        dt_bias: []const f32,
        ssm_norm: []const f32,
        eps: f32,
        state: []f32,
        conv_state: []f32,
        o_out: []f32, // [n_tokens*value_dim]
    ) RunError!void {
        std.debug.assert(self.form == .split_silu);

        // Check every slice against the head shape.
        const t: usize = n_tokens;
        const key_dim: usize = @as(usize, n_k_heads) * head_dim;
        const value_dim: usize = @as(usize, n_v_heads) * head_dim;
        const conv_dim: usize = 2 * key_dim + value_dim;
        if (head_dim != limits.gdn_head_dim or n_v_heads % n_k_heads != 0) return error.DimMismatch;
        if (n_v_heads / n_k_heads > limits.gdn_max_v_per_k) return error.DimMismatch;
        if (!self.takes(n_k_heads, n_v_heads, conv_kernel)) return error.DimMismatch;
        if (qkv.len != t * conv_dim or z.len != t * value_dim or o_out.len != t * value_dim) {
            return error.DimMismatch;
        }
        if (alpha.len != t * n_v_heads or beta_in.len != t * n_v_heads) return error.DimMismatch;
        if (ssm_a.len != n_v_heads or dt_bias.len != n_v_heads) return error.DimMismatch;
        if (conv_w.len != @as(usize, conv_kernel) * conv_dim) return error.DimMismatch;
        if (ssm_norm.len != head_dim) return error.DimMismatch;
        if (state.len != value_dim * head_dim) return error.DimMismatch;
        if (conv_state.len != @as(usize, conv_kernel - 1) * conv_dim) return error.DimMismatch;

        // Upload the inputs, as in `run`.
        const inputs = [n_bindings][]const f32{
            qkv,
            z,
            alpha,
            beta_in,
            conv_w,
            ssm_a,
            dt_bias,
            ssm_norm,
            state,
            conv_state,
            o_out,
        };
        var infos: [n_bindings]vk.DescriptorBufferInfo = undefined;
        for (&self.bufs, inputs, 0..) |*buf, src, i| {
            const bytes: vk.DeviceSize = @intCast(src.len * @sizeOf(f32));
            try buf.ensure(bytes);
            if (i != 10) {
                @memcpy(buf.sliceTyped(f32, src.len), src); // o_out is write-only
            }

            infos[i] = .{ .buffer = buf.buffer, .offset = 0, .range = bytes };
        }

        updateStorageBindings(self.ctx, self.oneshot.desc_set, &infos);

        // Record one dispatch over the whole chunk.
        try self.ctx.vkd.resetCommandBuffer(self.oneshot.cmd_buffer, .{});
        const begin: vk.CommandBufferBeginInfo = .{ .flags = .{ .one_time_submit_bit = true } };
        try self.ctx.vkd.beginCommandBuffer(self.oneshot.cmd_buffer, &begin);
        self.recordChunk(
            self.oneshot.cmd_buffer,
            self.oneshot.desc_set,
            n_k_heads,
            n_v_heads,
            head_dim,
            conv_kernel,
            eps,
            n_tokens,
        );
        try self.ctx.vkd.endCommandBuffer(self.oneshot.cmd_buffer);

        // Submit, wait, and read the state, the ring, and the readout back.
        const cmds = [_]vk.CommandBuffer{self.oneshot.cmd_buffer};
        const submits = [_]vk.SubmitInfo{
            .{ .command_buffer_count = 1, .p_command_buffers = &cmds },
        };
        try self.ctx.vkd.queueSubmit(self.ctx.queue, &submits, .null_handle);
        try self.ctx.vkd.queueWaitIdle(self.ctx.queue);

        @memcpy(state, self.bufs[8].sliceTyped(f32, state.len));
        @memcpy(conv_state, self.bufs[9].sliceTyped(f32, conv_state.len));
        @memcpy(o_out, self.bufs[10].sliceTyped(f32, o_out.len));
    }

    /// Run `n_tokens` tokens of the `fused_sigmoid` form through one `recordChunk` dispatch.
    /// `qkv_gate` holds rows of `convDim + valueDim` and `beta_alpha` rows of `2 * n_v`, the
    /// outputs of the fused linears, as `gdn.splitQkvGate` and `gdn.splitBetaAlpha` cut them.
    pub fn runFused(
        self: *GdnDecode,
        n_tokens: u32,
        n_k_heads: u32,
        n_v_heads: u32,
        head_dim: u32,
        conv_kernel: u32,
        qkv_gate: []const f32,
        beta_alpha: []const f32,
        conv_w: []const f32,
        ssm_a: []const f32,
        dt_bias: []const f32,
        ssm_norm: []const f32,
        eps: f32,
        state: []f32,
        conv_state: []f32,
        o_out: []f32,
    ) RunError!void {
        std.debug.assert(self.form == .fused_sigmoid);
        std.debug.assert(n_tokens >= 1);

        // Check every slice against the head shape.
        const t: usize = n_tokens;
        const key_dim: usize = @as(usize, n_k_heads) * head_dim;
        const value_dim: usize = @as(usize, n_v_heads) * head_dim;
        const conv_dim: usize = 2 * key_dim + value_dim;
        if (head_dim != limits.gdn_head_dim or n_v_heads % n_k_heads != 0) return error.DimMismatch;
        if (n_v_heads / n_k_heads > limits.gdn_max_v_per_k) return error.DimMismatch;
        if (!self.takes(n_k_heads, n_v_heads, conv_kernel)) return error.DimMismatch;
        if (qkv_gate.len != t * (conv_dim + value_dim) or o_out.len != t * value_dim) {
            return error.DimMismatch;
        }
        if (beta_alpha.len != t * 2 * n_v_heads) return error.DimMismatch;
        if (ssm_a.len != n_v_heads or dt_bias.len != n_v_heads) return error.DimMismatch;
        if (conv_w.len != @as(usize, conv_kernel) * conv_dim) return error.DimMismatch;
        if (ssm_norm.len != head_dim) return error.DimMismatch;
        if (state.len != value_dim * head_dim) return error.DimMismatch;
        if (conv_state.len != @as(usize, conv_kernel - 1) * conv_dim) return error.DimMismatch;

        // Upload the inputs. The state and the ring go in and come back, and o_out comes back.
        const inputs = [n_bindings_fused][]const f32{
            qkv_gate, beta_alpha, conv_w, ssm_a, dt_bias, ssm_norm, state, conv_state, o_out,
        };
        var infos: [n_bindings_fused]vk.DescriptorBufferInfo = undefined;
        for (self.bufs[0..n_bindings_fused], inputs, &infos) |*buf, src, *info| {
            const bytes: vk.DeviceSize = @intCast(src.len * @sizeOf(f32));
            try buf.ensure(bytes);
            @memcpy(buf.sliceTyped(f32, src.len), src);
            info.* = .{ .buffer = buf.buffer, .offset = 0, .range = bytes };
        }

        updateStorageBindings(self.ctx, self.oneshot.desc_set, &infos);

        // Record one dispatch over the whole run.
        try self.ctx.vkd.resetCommandBuffer(self.oneshot.cmd_buffer, .{});
        const begin: vk.CommandBufferBeginInfo = .{ .flags = .{ .one_time_submit_bit = true } };
        try self.ctx.vkd.beginCommandBuffer(self.oneshot.cmd_buffer, &begin);
        self.recordChunk(
            self.oneshot.cmd_buffer,
            self.oneshot.desc_set,
            n_k_heads,
            n_v_heads,
            head_dim,
            conv_kernel,
            eps,
            n_tokens,
        );
        try self.ctx.vkd.endCommandBuffer(self.oneshot.cmd_buffer);

        const cmds = [_]vk.CommandBuffer{self.oneshot.cmd_buffer};
        const submits = [_]vk.SubmitInfo{
            .{ .command_buffer_count = 1, .p_command_buffers = &cmds },
        };
        try self.ctx.vkd.queueSubmit(self.ctx.queue, &submits, .null_handle);
        try self.ctx.vkd.queueWaitIdle(self.ctx.queue);

        @memcpy(state, self.bufs[6].sliceTyped(f32, state.len));
        @memcpy(conv_state, self.bufs[7].sliceTyped(f32, conv_state.len));
        @memcpy(o_out, self.bufs[8].sliceTyped(f32, o_out.len));
    }

    /// What the boot check measured against `gdn.step`: the relative error of the readout and of
    /// the state, and whether the conv ring kept the bits of the reference.
    pub const BootCheck = struct {
        o_err: f64,
        state_err: f64,
        ring_equal: bool,

        /// The tolerance of `requires` on the readout and the state, and the ring bit for bit.
        pub fn passed(self: BootCheck) bool {
            const tolerance = requires.tolerance.relative;
            if (!self.ring_equal) return false;
            return self.o_err <= tolerance and self.state_err <= tolerance;
        }
    };

    /// A wrong input on the device side of the boot check. A test names `state_word`, so that it
    /// can see the fall back on a device that computes right. Every runner names `none`.
    pub const BootFault = enum { none, state_word };

    pub const CheckError = RunError || Allocator.Error;

    /// The kernel of `form` and `order` that `pick` chooses for a card of `heads`, after the boot
    /// check of a lanes blob. A device compiler can miscompile a blob that holds many registers.
    /// So a lanes blob that fails the check gives its place to the memory form, with the same bits.
    pub fn initChecked(
        ctx: *const vulkan_ctx.Context,
        gpa: Allocator,
        form: Form,
        order: GdnHeadOrder,
        heads: Heads,
    ) (InitError || CheckError)!GdnDecode {
        return initCheckedFault(.none, ctx, gpa, form, order, heads);
    }

    /// `initChecked` with the wrong input `fault`. The line of a fall back goes to the error level
    /// in a runner alone, because the test runner fails a test that logs an error.
    pub fn initCheckedFault(
        comptime fault: BootFault,
        ctx: *const vulkan_ctx.Context,
        gpa: Allocator,
        form: Form,
        order: GdnHeadOrder,
        heads: Heads,
    ) (InitError || CheckError)!GdnDecode {
        var kernel = try initBlob(ctx, form, order, pick(ctx, form, order, heads));
        if (kernel.schedule == .memory) return kernel;

        const check = kernel.checkBoot(fault, gpa) catch |err| {
            kernel.deinit();
            return err;
        };
        const v_per_k = kernel.schedule.lanes;
        if (check.passed()) {
            log.debug("GDN boot check: the lanes blob of form {t}, order {t}, and {d} value " ++
                "heads a key head passes: readout error {e}, state error {e}", .{
                form,
                order,
                v_per_k,
                check.o_err,
                check.state_err,
            });
            return kernel;
        }

        kernel.deinit();
        const props = &ctx.physical_device_props;
        const line = "GDN boot check: the lanes blob of form {t}, order {t}, and {d} value " ++
            "heads a key head fails on {s} (driver {t}, version 0x{x}): readout error {e}, " ++
            "state error {e}, conv ring equal {}. The GDN step runs the memory form.";
        const args = .{
            form,
            order,
            v_per_k,
            std.mem.sliceTo(&props.device_name, 0),
            ctx.driver,
            props.driver_version,
            check.o_err,
            check.state_err,
            check.ring_equal,
        };
        if (fault == .none) {
            log.err(line, args);
        } else {
            log.info(line, args);
        }
        const memory = try initBlob(ctx, form, order, .memory);
        assert(memory.schedule == .memory);
        return memory;
    }

    /// Run the lanes blob on one key head and two tokens against two `gdn.step` calls, and free
    /// the host buffers. The ISA of a pipeline does not depend on the push constants, so one key
    /// head runs the code of every key head count.
    pub fn checkBoot(
        self: *GdnDecode,
        comptime fault: BootFault,
        gpa: Allocator,
    ) CheckError!BootCheck {
        assert(self.schedule == .lanes);
        assert(self.schedule.lanes <= limits.gdn_max_v_per_k);
        defer for (&self.bufs) |*b| {
            b.deinit();
        };

        var arena_state: std.heap.ArenaAllocator = .init(gpa);
        defer arena_state.deinit();
        const arena = arena_state.allocator();
        const d: gdn.Dims = .{
            .n_k_heads = 1,
            .n_v_heads = self.schedule.lanes,
            .head_dim = limits.gdn_head_dim,
            .conv_kernel = limits.gdn_conv_taps,
            .output_gate = switch (self.form) {
                .split_silu => .silu,
                .fused_sigmoid => .sigmoid,
            },
        };
        const in = try BootInputs.init(arena, d);

        // One key head puts the tiled and the grouped order on the same heads.
        const device: BootOutputs = .{
            .o = try arena.alloc(f32, boot_tokens * d.valueDim()),
            .state = try arena.dupe(f32, in.state),
            .conv = try arena.dupe(f32, in.conv),
        };
        if (fault == .state_word) {
            device.state[0] += 1;
        }
        try self.runBoot(arena, d, &in, device);

        const host: BootOutputs = .{
            .o = try arena.alloc(f32, boot_tokens * d.valueDim()),
            .state = try arena.dupe(f32, in.state),
            .conv = try arena.dupe(f32, in.conv),
        };
        const vd = d.valueDim();
        const cd = d.convDim();
        const nv = d.n_v_heads;
        for (0..boot_tokens) |t| {
            const qkv = try arena.dupe(f32, in.qkv[t * cd ..][0..cd]);
            gdn.step(
                d,
                qkv,
                in.z[t * vd ..][0..vd],
                in.alpha[t * nv ..][0..nv],
                in.beta[t * nv ..][0..nv],
                in.conv_w,
                in.ssm_a,
                in.dt_bias,
                in.ssm_norm,
                boot_eps,
                host.state,
                host.conv,
                host.o[t * vd ..][0..vd],
            );
        }

        const bytes = std.mem.sliceAsBytes;
        return .{
            .o_err = relErr(device.o, host.o),
            .state_err = relErr(device.state, host.state),
            .ring_equal = std.mem.eql(u8, bytes(device.conv), bytes(host.conv)),
        };
    }

    /// The device run of the boot check, in the input layout of the bound form.
    fn runBoot(
        self: *GdnDecode,
        arena: Allocator,
        d: gdn.Dims,
        in: *const BootInputs,
        out: BootOutputs,
    ) CheckError!void {
        const nv: u32 = @intCast(d.n_v_heads);
        const hd: u32 = @intCast(d.head_dim);
        const taps: u32 = @intCast(d.conv_kernel);
        switch (self.form) {
            .split_silu => try self.runChunk(
                boot_tokens,
                1,
                nv,
                hd,
                taps,
                in.qkv,
                in.z,
                in.alpha,
                in.beta,
                in.conv_w,
                in.ssm_a,
                in.dt_bias,
                in.ssm_norm,
                boot_eps,
                out.state,
                out.conv,
                out.o,
            ),
            .fused_sigmoid => {
                // Pack the rows as the fused linears write them: q|k|v then z, and beta then
                // alpha.
                const cd = d.convDim();
                const vd = d.valueDim();
                const qkv_gate = try arena.alloc(f32, boot_tokens * (cd + vd));
                const beta_alpha = try arena.alloc(f32, boot_tokens * 2 * nv);
                for (0..boot_tokens) |t| {
                    const row = qkv_gate[t * (cd + vd) ..][0 .. cd + vd];
                    @memcpy(row[0..cd], in.qkv[t * cd ..][0..cd]);
                    @memcpy(row[cd..], in.z[t * vd ..][0..vd]);
                    const ba = beta_alpha[t * 2 * nv ..][0 .. 2 * nv];
                    @memcpy(ba[0..nv], in.beta[t * nv ..][0..nv]);
                    @memcpy(ba[nv..], in.alpha[t * nv ..][0..nv]);
                }
                try self.runFused(
                    boot_tokens,
                    1,
                    nv,
                    hd,
                    taps,
                    qkv_gate,
                    beta_alpha,
                    in.conv_w,
                    in.ssm_a,
                    in.dt_bias,
                    in.ssm_norm,
                    boot_eps,
                    out.state,
                    out.conv,
                    out.o,
                );
            },
        }
    }
};

/// Chunked-parallel GDN prefill in three passes: conv, scan, and norm. `head_dim` must be
/// `limits.gdn_head_dim`. It replaces the serial-over-tokens `GdnDecode.recordChunk`, at a
/// tolerance, because the scan reorders the sums.
pub const GdnChunkParallel = struct {
    ctx: *const vulkan_ctx.Context,
    pipeline_conv: Pipeline,
    pipeline_scan: Pipeline,
    // The norm pass shares the layout of the scan pass, so one descriptor set
    // serves both dispatches.
    norm_module: vk.ShaderModule,
    pipeline_norm: vk.Pipeline,
    // Resources for the standalone gate path only.
    desc_pool: vk.DescriptorPool,
    conv_set: vk.DescriptorSet,
    scan_set: vk.DescriptorSet,
    cmd_buffer: vk.CommandBuffer,
    bufs: [n_bufs]HostBuffer,

    // Host-buffer indices (gate path): conv reads 0..2 + writes 3..5. Scan reads
    // 3..11 + state(12) in/out + writes o_out(13).
    const n_bufs = 14;
    const conv_bindings = 6;
    const scan_bindings = 11;

    pub const requires: op_requires.OpRequires = .{
        .arch = .any,
        .runtime = .vulkan,
        .tolerance = .{ .relative = 1e-4 },
    };

    const ConvPush = extern struct { d: u32, n_k: u32, n_v: u32, k: u32, n_tokens: u32, eps: f32 };
    const ScanPush = extern struct { d: u32, n_k: u32, n_v: u32, n_tokens: u32, eps: f32 };

    pub const InitError = GdnDecode.InitError;

    pub fn init(ctx: *const vulkan_ctx.Context) InitError!GdnChunkParallel {
        return initWith(ctx, .tiled);
    }

    /// The kernels whose scan and norm hold the output in `order`.
    pub fn initWith(
        ctx: *const vulkan_ctx.Context,
        order: GdnHeadOrder,
    ) InitError!GdnChunkParallel {
        const scan_spv: []align(@alignOf(u32)) const u8 = switch (order) {
            .tiled => &spirv.gdn_chunk_scan_spv,
            .grouped => &spirv.gdn_chunk_scan_grouped_spv,
        };
        const norm_spv: []align(@alignOf(u32)) const u8 = switch (order) {
            .tiled => &spirv.gdn_chunk_norm_spv,
            .grouped => &spirv.gdn_chunk_norm_grouped_spv,
        };

        // Build the conv and scan pipelines.
        const pipeline_conv = try Pipeline.init(
            ctx,
            &spirv.gdn_chunk_conv_spv,
            conv_bindings,
            @sizeOf(ConvPush),
        );
        errdefer pipeline_conv.deinit(ctx);

        const pipeline_scan = try Pipeline.init(
            ctx,
            scan_spv,
            scan_bindings,
            @sizeOf(ScanPush),
        );
        errdefer pipeline_scan.deinit(ctx);

        // Build the norm pipeline on the scan layout.
        const norm_info: vk.ShaderModuleCreateInfo = .{
            .code_size = norm_spv.len,
            .p_code = @ptrCast(norm_spv.ptr),
        };
        const norm_module = try ctx.vkd.createShaderModule(ctx.device, &norm_info, null);
        errdefer ctx.vkd.destroyShaderModule(ctx.device, norm_module, null);

        const pipeline_norm = try createComputePipeline(
            ctx,
            norm_module,
            pipeline_scan.pipeline_layout,
            .{},
        );
        errdefer ctx.vkd.destroyPipeline(ctx.device, pipeline_norm, null);

        // Pool for the two standalone (gate) sets.
        const pool_sizes = [_]vk.DescriptorPoolSize{
            .{ .type = .storage_buffer, .descriptor_count = conv_bindings + scan_bindings },
        };
        const pool_info: vk.DescriptorPoolCreateInfo = .{
            .max_sets = 2,
            .pool_size_count = 1,
            .p_pool_sizes = &pool_sizes,
        };
        const desc_pool = try ctx.vkd.createDescriptorPool(ctx.device, &pool_info, null);
        errdefer ctx.vkd.destroyDescriptorPool(ctx.device, desc_pool, null);

        // Allocate the gate sets, the gate command buffer, and the empty host buffers.
        const conv_set = try allocateOneSet(ctx, desc_pool, pipeline_conv.set_layout);
        const scan_set = try allocateOneSet(ctx, desc_pool, pipeline_scan.set_layout);
        const cmd_buffer = try allocateOnePrimaryCmdBuffer(ctx);

        var bufs: [n_bufs]HostBuffer = undefined;
        for (&bufs) |*b| {
            b.* = .{ .ctx = ctx };
        }

        return .{
            .ctx = ctx,
            .pipeline_conv = pipeline_conv,
            .pipeline_scan = pipeline_scan,
            .norm_module = norm_module,
            .pipeline_norm = pipeline_norm,
            .desc_pool = desc_pool,
            .conv_set = conv_set,
            .scan_set = scan_set,
            .cmd_buffer = cmd_buffer,
            .bufs = bufs,
        };
    }

    pub fn deinit(self: *GdnChunkParallel) void {
        for (&self.bufs) |*b| {
            b.deinit();
        }

        const cmds = [_]vk.CommandBuffer{self.cmd_buffer};
        self.ctx.vkd.freeCommandBuffers(self.ctx.device, self.ctx.command_pool, &cmds);
        self.ctx.vkd.destroyDescriptorPool(self.ctx.device, self.desc_pool, null);
        self.ctx.vkd.destroyPipeline(self.ctx.device, self.pipeline_norm, null);
        self.ctx.vkd.destroyShaderModule(self.ctx.device, self.norm_module, null);
        self.pipeline_scan.deinit(self.ctx);
        self.pipeline_conv.deinit(self.ctx);
    }

    /// Record the conv pass, one workgroup per KEY head. The caller binds `set`
    /// with 6 bindings: qkv, conv_w, conv_state (in and out), q_n, k_n, v_conv.
    pub fn recordConv(
        self: *const GdnChunkParallel,
        cb: vk.CommandBuffer,
        set: vk.DescriptorSet,
        n_k_heads: u32,
        n_v_heads: u32,
        head_dim: u32,
        conv_kernel: u32,
        n_tokens: u32,
        eps: f32,
    ) void {
        // Check the head counts.
        std.debug.assert(head_dim == limits.gdn_head_dim);
        std.debug.assert(n_k_heads >= 1);
        std.debug.assert(n_v_heads % n_k_heads == 0);

        // Bind the pipeline and the descriptors.
        self.ctx.vkd.cmdBindPipeline(cb, .compute, self.pipeline_conv.handle);
        const sets = [_]vk.DescriptorSet{set};
        self.ctx.vkd.cmdBindDescriptorSets(
            cb,
            .compute,
            self.pipeline_conv.pipeline_layout,
            0,
            &sets,
            null,
        );

        // Push the constants and dispatch.
        const push: ConvPush = .{
            .d = head_dim,
            .n_k = n_k_heads,
            .n_v = n_v_heads,
            .k = conv_kernel,
            .n_tokens = n_tokens,
            .eps = eps,
        };
        self.ctx.vkd.cmdPushConstants(
            cb,
            self.pipeline_conv.pipeline_layout,
            .{ .compute_bit = true },
            0,
            @sizeOf(ConvPush),
            @ptrCast(&push),
        );
        self.ctx.vkd.cmdDispatch(cb, n_k_heads, 1, 1);
    }

    /// Record the scan pass, a barrier, and the norm pass. The caller binds `set` with the 11
    /// bindings of gdn_chunk_scan.comp. It also records the barrier between `recordConv` and this
    /// call, and the barrier after this call.
    pub fn recordScan(
        self: *const GdnChunkParallel,
        cb: vk.CommandBuffer,
        set: vk.DescriptorSet,
        n_k_heads: u32,
        n_v_heads: u32,
        head_dim: u32,
        n_tokens: u32,
        eps: f32,
    ) void {
        // Check the head shape and the grid.
        std.debug.assert(head_dim == limits.gdn_head_dim);
        std.debug.assert(n_k_heads >= 1);
        std.debug.assert(n_v_heads % n_k_heads == 0);
        std.debug.assert(n_tokens >= 1);
        // Vulkan guarantees `max_workgroups_x` on the y axis too, where the
        // norm pass puts the token.
        std.debug.assert(n_tokens <= max_workgroups_x);

        const groups = limits.gdnScanGroups(n_v_heads);
        std.debug.assert(groups <= max_workgroups_x);
        std.debug.assert(
            limits.gdnScanLdsBytes() <=
                self.ctx.physical_device_props.limits.max_compute_shared_memory_size,
        );
        // The last lane of the last workgroup owns the last column of the last head.
        const last = limits.gdnScanCell(groups - 1, limits.gdn_scan_cols - 1);
        std.debug.assert(last.head == n_v_heads - 1);
        std.debug.assert(last.column == head_dim - 1);

        // Bind the scan pipeline and the descriptor set.
        self.ctx.vkd.cmdBindPipeline(cb, .compute, self.pipeline_scan.handle);
        const sets = [_]vk.DescriptorSet{set};
        self.ctx.vkd.cmdBindDescriptorSets(
            cb,
            .compute,
            self.pipeline_scan.pipeline_layout,
            0,
            &sets,
            null,
        );

        // Push the chunk shape and dispatch the scan.
        const push: ScanPush = .{
            .d = head_dim,
            .n_k = n_k_heads,
            .n_v = n_v_heads,
            .n_tokens = n_tokens,
            .eps = eps,
        };
        self.ctx.vkd.cmdPushConstants(
            cb,
            self.pipeline_scan.pipeline_layout,
            .{ .compute_bit = true },
            0,
            @sizeOf(ScanPush),
            @ptrCast(&push),
        );
        self.ctx.vkd.cmdDispatch(cb, groups, 1, 1);

        // The norm pass reads the raw readout of every column of a head, and
        // it then writes the same elements in place.
        const mb = [_]vk.MemoryBarrier{.{
            .src_access_mask = .{ .shader_write_bit = true },
            .dst_access_mask = .{ .shader_read_bit = true, .shader_write_bit = true },
        }};
        self.ctx.vkd.cmdPipelineBarrier(
            cb,
            .{ .compute_shader_bit = true },
            .{ .compute_shader_bit = true },
            .{},
            &mb,
            null,
            null,
        );

        // The norm pipeline uses the scan layout, so the set and the push
        // constants stay bound across the pipeline change.
        self.ctx.vkd.cmdBindPipeline(cb, .compute, self.pipeline_norm);
        self.ctx.vkd.cmdDispatch(cb, n_v_heads, n_tokens, 1);
    }

    pub const RunError = GdnDecode.RunError;

    /// Run the whole chunked prefill over `n_tokens`, and read state, conv_state, and o_out back.
    /// It takes the inputs and writes the outputs of `GdnDecode.runChunk`, so the self-test
    /// compares both against the CPU `step` run n_tokens times.
    pub fn runChunkParallel(
        self: *GdnChunkParallel,
        n_tokens: u32,
        n_k_heads: u32,
        n_v_heads: u32,
        head_dim: u32,
        conv_kernel: u32,
        qkv: []const f32,
        z: []const f32,
        alpha: []const f32,
        beta_in: []const f32,
        conv_w: []const f32,
        ssm_a: []const f32,
        dt_bias: []const f32,
        ssm_norm: []const f32,
        eps: f32,
        state: []f32,
        conv_state: []f32,
        o_out: []f32,
    ) RunError!void {
        // Check every slice against the head shape.
        const t: usize = n_tokens;
        const key_dim: usize = @as(usize, n_k_heads) * head_dim;
        const value_dim: usize = @as(usize, n_v_heads) * head_dim;
        const conv_dim: usize = 2 * key_dim + value_dim;
        if (head_dim != limits.gdn_head_dim or n_v_heads % n_k_heads != 0) return error.DimMismatch;
        if (n_tokens == 0 or n_tokens > max_workgroups_x) return error.DimMismatch;
        if (qkv.len != t * conv_dim or z.len != t * value_dim or o_out.len != t * value_dim) {
            return error.DimMismatch;
        }
        if (alpha.len != t * n_v_heads or beta_in.len != t * n_v_heads) return error.DimMismatch;
        if (ssm_a.len != n_v_heads or dt_bias.len != n_v_heads) return error.DimMismatch;
        if (conv_w.len != @as(usize, conv_kernel) * conv_dim) return error.DimMismatch;
        if (ssm_norm.len != head_dim) return error.DimMismatch;
        if (state.len != value_dim * head_dim) return error.DimMismatch;
        if (conv_state.len != @as(usize, conv_kernel - 1) * conv_dim) return error.DimMismatch;

        // Buffer sizes by index (q_n/k_n/v_conv intermediate, o_out write-only).
        const lens = [n_bufs]usize{
            qkv.len,
            conv_w.len,
            conv_state.len,
            t * key_dim,
            t * key_dim,
            t * value_dim,
            alpha.len,
            beta_in.len,
            ssm_a.len,
            dt_bias.len,
            ssm_norm.len,
            z.len,
            state.len,
            o_out.len,
        };

        const uploads = [n_bufs]?[]const f32{
            qkv,
            conv_w,
            conv_state,
            null,
            null,
            null,
            alpha,
            beta_in,
            ssm_a,
            dt_bias,
            ssm_norm,
            z,
            state,
            null,
        };

        // Size each buffer and upload the inputs.
        var infos: [n_bufs]vk.DescriptorBufferInfo = undefined;
        for (&self.bufs, lens, uploads, 0..) |*buf, len, up, i| {
            const bytes: vk.DeviceSize = @intCast(len * @sizeOf(f32));
            try buf.ensure(bytes);
            if (up) |src| {
                @memcpy(buf.sliceTyped(f32, len), src);
            }

            infos[i] = .{ .buffer = buf.buffer, .offset = 0, .range = bytes };
        }

        // Bind the conv set: qkv(0), conv_w(1), conv_state(2), q_n(3), k_n(4), v_conv(5).
        updateStorageBindings(self.ctx, self.conv_set, infos[0..6]);

        // Bind the scan set: q_n(3), k_n(4), v_conv(5), alpha(6), beta(7), ssm_a(8), dt_bias(9),
        // ssm_norm(10), z(11), state(12), o_out(13).
        const scan_infos = [scan_bindings]vk.DescriptorBufferInfo{
            infos[3],
            infos[4],
            infos[5],
            infos[6],
            infos[7],
            infos[8],
            infos[9],
            infos[10],
            infos[11],
            infos[12],
            infos[13],
        };
        updateStorageBindings(self.ctx, self.scan_set, &scan_infos);

        // Record the conv pass, a barrier, and the scan and norm passes.
        try self.ctx.vkd.resetCommandBuffer(self.cmd_buffer, .{});
        try self.ctx.vkd.beginCommandBuffer(
            self.cmd_buffer,
            &.{ .flags = .{ .one_time_submit_bit = true } },
        );
        self.recordConv(
            self.cmd_buffer,
            self.conv_set,
            n_k_heads,
            n_v_heads,
            head_dim,
            conv_kernel,
            n_tokens,
            eps,
        );

        const mb = [_]vk.MemoryBarrier{.{
            .src_access_mask = .{ .shader_write_bit = true },
            .dst_access_mask = .{ .shader_read_bit = true },
        }};
        self.ctx.vkd.cmdPipelineBarrier(
            self.cmd_buffer,
            .{ .compute_shader_bit = true },
            .{ .compute_shader_bit = true },
            .{},
            &mb,
            null,
            null,
        );

        self.recordScan(
            self.cmd_buffer,
            self.scan_set,
            n_k_heads,
            n_v_heads,
            head_dim,
            n_tokens,
            eps,
        );
        try self.ctx.vkd.endCommandBuffer(self.cmd_buffer);

        // Submit, wait, and read the state, the ring, and the readout back.
        const cmds = [_]vk.CommandBuffer{self.cmd_buffer};
        try self.ctx.vkd.queueSubmit(
            self.ctx.queue,
            &[_]vk.SubmitInfo{.{ .command_buffer_count = 1, .p_command_buffers = &cmds }},
            .null_handle,
        );
        try self.ctx.vkd.queueWaitIdle(self.ctx.queue);

        @memcpy(conv_state, self.bufs[2].sliceTyped(f32, conv_state.len));
        @memcpy(state, self.bufs[12].sliceTyped(f32, state.len));
        @memcpy(o_out, self.bufs[13].sliceTyped(f32, o_out.len));
    }
};

// -- helpers ----------------------------------------------------------------

fn uniform(arena: Allocator, r: std.Random, len: usize) Allocator.Error![]f32 {
    const values = try arena.alloc(f32, len);
    for (values) |*v| {
        v.* = r.float(f32) * 2 - 1;
    }
    return values;
}

/// The largest error over `got` against the largest magnitude of `want`. A value that is not
/// finite gives an infinite error, because `@max` drops a NaN operand.
fn relErr(got: []const f32, want: []const f32) f64 {
    assert(got.len == want.len);
    assert(got.len >= 1);
    var err: f64 = 0;
    var top: f64 = 0;
    for (got, want) |g, w| {
        if (!std.math.isFinite(g)) return std.math.inf(f64);
        err = @max(err, @abs(@as(f64, g) - w));
        top = @max(top, @abs(@as(f64, w)));
    }
    return if (top > 0) err / top else err;
}
