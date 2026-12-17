//! The mixture-of-experts kernels of the fused runner: the router top k and the expert groups of
//! a step, and the staged one-shot dispatch that the per-op tests of the MoE kernels share.
//!
//! Route data. `MoeTopK` writes the picks of each row (`ids`, rank order) and their weights.
//! `MoeGroups` sorts the pairs `p = row * used + rank` by expert and writes the used list:
//! entry 0 holds the count, and entry 1 + s holds the expert of group slot s. The grouped span
//! linears of `linear_group.zig` read the offsets, the order, and the used list. A step of one
//! row takes the group arrays from the softmax form of `MoeTopK` with `write_groups`, and a
//! wider step takes them from `MoeGroups`. Both write the same words.

const std = @import("std");
const vk = @import("vulkan");
const limits = @import("../../core/limits.zig");
const op_requires = @import("../../core/op_requires.zig");
const vulkan_ctx = @import("../vulkan_ctx.zig");

const spirv = @import("spirv.zig");
const pipeline_mod = @import("pipeline.zig");
const Pipeline = pipeline_mod.Pipeline;
const updateStorageBindings = pipeline_mod.updateStorageBindings;
const HostBuffer = @import("memory.zig").HostBuffer;
const submit = @import("submit.zig");
const Recorded = submit.Recorded;

// -- constants --------------------------------------------------------------

/// The most bindings of one staged dispatch: the frame form of the Q6_K grouped linear.
pub const staged_bindings_max = 14;

// -- types ------------------------------------------------------------------

/// The router top k of each row of a step, with the weights of the picks, as `moe.routeTopK` and
/// `moe.routeWeights`, or as `moe.routeTopKSoftmax` under the softmax form. One workgroup owns
/// one row.
pub const MoeTopK = struct {
    ctx: *const vulkan_ctx.Context,
    form: Form,
    pipeline: Pipeline,

    /// The router of the model: the keys and the weights.
    pub const Form = enum {
        /// `sigmoid(z) + bias` ranks the experts. The weights come from the sigmoid alone.
        sigmoid,
        /// The logits rank the experts, with no bias. The weights are `exp(z_i - z_top)` over
        /// their sum, in rank order: the picks alone, with no full softmax.
        softmax,

        /// The bound of the weights against `routeWeights`, as a share of the largest weight
        /// of the row. The softmax form takes the device `exp` of the logit gaps. The worst of
        /// its lavapipe test rows is 3.0e-7, so its bound leaves a factor of 3.
        pub fn tolerance(form: Form) op_requires.Tolerance {
            return switch (form) {
                .sigmoid => requires.tolerance,
                .softmax => .{ .relative = 1e-6 },
            };
        }

        fn spv(form: Form) []align(@alignOf(u32)) const u8 {
            return switch (form) {
                .sigmoid => &spirv.moe_topk_spv,
                .softmax => &spirv.experts.moe_topk_softmax_spv,
            };
        }
    };

    /// The target needs of the sigmoid form.
    pub const requires: op_requires.OpRequires = .{
        .arch = .any,
        .runtime = .vulkan,
        // The device `exp` differs from the CPU `@exp` by some ulp, so the weights differ by the
        // same order. The tests hold each weight within this share of the largest of its row.
        .tolerance = .{ .relative = 1e-6 },
    };

    /// The bindings of the sigmoid form: logits, bias, ids, weights.
    pub const bindings = 4;
    /// The bindings of the softmax form: also the offsets, the order, and the used list.
    pub const bindings_softmax = 7;

    pub fn bindingsOf(form: Form) u32 {
        return switch (form) {
            .sigmoid => bindings,
            .softmax => bindings_softmax,
        };
    }

    /// The shape of one dispatch. The offsets count elements of the bound buffers.
    pub const Shape = struct {
        rows: u32,
        experts: u32,
        used: u32,
        scale: f32,
        logits_off: u32 = 0,
        ids_off: u32 = 0,
        weights_off: u32 = 0,
        /// The logits of one row and the outputs after them. Null takes `experts`. The softmax
        /// form reads it: a router row can hold more outputs than the experts.
        logits_stride: ?u32 = null,
        /// The softmax form of one row also writes the group arrays of `MoeGroups`.
        write_groups: bool = false,

        fn stride(shape: Shape) u32 {
            return shape.logits_stride orelse shape.experts;
        }
    };

    /// Must match the `Params` block of `moe_topk.comp`.
    const PushConsts = extern struct {
        experts: u32,
        used: u32,
        scale: f32,
        logits_off: u32,
        ids_off: u32,
        weights_off: u32,
        logits_stride: u32,
        write_groups: u32,
    };

    pub const InitError = Pipeline.InitError;

    /// The sigmoid form.
    pub fn init(ctx: *const vulkan_ctx.Context) InitError!MoeTopK {
        return initForm(ctx, .sigmoid);
    }

    pub fn initForm(ctx: *const vulkan_ctx.Context, form: Form) InitError!MoeTopK {
        const p = try Pipeline.init(ctx, form.spv(), bindingsOf(form), @sizeOf(PushConsts));
        return .{ .ctx = ctx, .form = form, .pipeline = p };
    }

    pub fn deinit(self: *MoeTopK) void {
        self.pipeline.deinit(self.ctx);
    }

    /// Record one dispatch over the rows of `shape`. The caller binds the set and the barriers.
    pub fn recordInto(
        self: *const MoeTopK,
        cb: vk.CommandBuffer,
        set: vk.DescriptorSet,
        shape: Shape,
    ) void {
        std.debug.assert(shape.rows >= 1);
        std.debug.assert(shape.rows <= limits.max_workgroups);
        std.debug.assert(shape.experts >= 1);
        std.debug.assert(shape.experts <= limits.moe_experts_max);
        std.debug.assert(shape.used >= 1);
        std.debug.assert(shape.used <= @min(shape.experts, limits.moe_used_max));
        std.debug.assert(std.math.isFinite(shape.scale));
        std.debug.assert(shape.stride() >= shape.experts);
        // The sigmoid form reads rows of `experts` logits.
        if (self.form == .sigmoid) std.debug.assert(shape.stride() == shape.experts);
        // The kernel writes the group arrays of one row of distinct picks, with no scan.
        if (shape.write_groups) std.debug.assert(self.form == .softmax);
        if (shape.write_groups) std.debug.assert(shape.rows == 1);
        const logits_end = @as(u64, shape.logits_off) + @as(u64, shape.rows) * shape.stride();
        std.debug.assert(logits_end <= limits.max_kv_index_elems);

        const pc: PushConsts = .{
            .experts = shape.experts,
            .used = shape.used,
            .scale = shape.scale,
            .logits_off = shape.logits_off,
            .ids_off = shape.ids_off,
            .weights_off = shape.weights_off,
            .logits_stride = shape.stride(),
            .write_groups = @intFromBool(shape.write_groups),
        };
        recordPipeline(self.ctx, cb, &self.pipeline, set, std.mem.asBytes(&pc));
        self.ctx.vkd.cmdDispatch(cb, shape.rows, 1, 1);
    }

    /// Run one dispatch on host data and wait: the picks of each row into `ids` and their weights
    /// into `weights`, `used` per row. The softmax form reads no bias, so `bias` is empty there.
    /// For the per-op tests.
    pub fn runOneShot(
        self: *const MoeTopK,
        logits: []const f32,
        bias: []const f32,
        shape: Shape,
        ids: []u32,
        weights: []f32,
    ) !void {
        std.debug.assert(shape.logits_off == 0);
        std.debug.assert(shape.ids_off == 0);
        std.debug.assert(shape.weights_off == 0);
        std.debug.assert(!shape.write_groups);
        if (logits.len != shape.rows * shape.stride()) return error.InputShapeMismatch;
        const bias_len: usize = if (self.form == .sigmoid) shape.experts else 0;
        if (bias.len != bias_len) return error.InputShapeMismatch;
        if (ids.len != shape.rows * shape.used) return error.OutputShapeMismatch;
        if (weights.len != ids.len) return error.OutputShapeMismatch;

        // The softmax form binds one-word buffers for the group arrays that it does not write.
        const staged = [bindings_softmax]Staged{
            .{ .host = .{ .in = std.mem.sliceAsBytes(logits) } },
            .{ .host = .{ .in = std.mem.sliceAsBytes(bias) } },
            .{ .host = .{ .in = std.mem.sliceAsBytes(ids), .out = std.mem.sliceAsBytes(ids) } },
            .{ .host = .{
                .in = std.mem.sliceAsBytes(weights),
                .out = std.mem.sliceAsBytes(weights),
            } },
            .{ .host = .{ .in = &.{} } },
            .{ .host = .{ .in = &.{} } },
            .{ .host = .{ .in = &.{} } },
        };
        const n = bindingsOf(self.form);
        try dispatchStaged(self.ctx, &self.pipeline, staged[0..n], self, shape);
    }

    /// Run the softmax form on one row with `write_groups`, and wait. The group arrays take the
    /// form of `MoeGroups.runOneShot`, and `order` can hold more words. Each array goes in with
    /// its words, so a test can stage an earlier step. For the per-op tests.
    pub fn runOneShotGroups(
        self: *const MoeTopK,
        logits: []const f32,
        shape: Shape,
        ids: []u32,
        weights: []f32,
        offsets: []u32,
        order: []u32,
        used: []u32,
    ) !void {
        std.debug.assert(self.form == .softmax);
        std.debug.assert(shape.rows == 1);
        std.debug.assert(shape.write_groups);
        std.debug.assert(shape.logits_off == 0);
        std.debug.assert(shape.ids_off == 0);
        std.debug.assert(shape.weights_off == 0);
        if (logits.len != shape.stride()) return error.InputShapeMismatch;
        if (ids.len != shape.used) return error.OutputShapeMismatch;
        if (weights.len != ids.len) return error.OutputShapeMismatch;
        if (offsets.len != shape.experts + 1) return error.OutputShapeMismatch;
        if (order.len < ids.len) return error.OutputShapeMismatch;
        if (used.len != shape.experts + 1) return error.OutputShapeMismatch;

        const staged = [bindings_softmax]Staged{
            .{ .host = .{ .in = std.mem.sliceAsBytes(logits) } },
            .{ .host = .{ .in = std.mem.sliceAsBytes(logits) } },
            .{ .host = .{ .in = std.mem.sliceAsBytes(ids), .out = std.mem.sliceAsBytes(ids) } },
            .{ .host = .{
                .in = std.mem.sliceAsBytes(weights),
                .out = std.mem.sliceAsBytes(weights),
            } },
            .{ .host = .{
                .in = std.mem.sliceAsBytes(offsets),
                .out = std.mem.sliceAsBytes(offsets),
            } },
            .{ .host = .{ .in = std.mem.sliceAsBytes(order), .out = std.mem.sliceAsBytes(order) } },
            .{ .host = .{ .in = std.mem.sliceAsBytes(used), .out = std.mem.sliceAsBytes(used) } },
        };
        try dispatchStaged(self.ctx, &self.pipeline, &staged, self, shape);
    }
};

/// The expert groups of a step, as `moe.ExpertGroups.init`, and the used list. One workgroup owns
/// the step.
pub const MoeGroups = struct {
    ctx: *const vulkan_ctx.Context,
    pipeline: Pipeline,

    /// The kernel moves integers only, so the output equals the CPU arrays bit for bit.
    pub const requires: op_requires.OpRequires = .{
        .arch = .any,
        .runtime = .vulkan,
        .tolerance = .bit_exact,
    };

    /// The bindings: ids, offsets, order, used.
    pub const bindings = 4;

    pub const Shape = struct {
        pairs: u32,
        experts: u32,
        ids_off: u32 = 0,
    };

    /// Must match the `Params` block of `moe_groups.comp`.
    const PushConsts = extern struct { pairs: u32, experts: u32, ids_off: u32 };

    pub const InitError = Pipeline.InitError;

    pub fn init(ctx: *const vulkan_ctx.Context) InitError!MoeGroups {
        const p = try Pipeline.init(ctx, &spirv.moe_groups_spv, bindings, @sizeOf(PushConsts));
        return .{ .ctx = ctx, .pipeline = p };
    }

    pub fn deinit(self: *MoeGroups) void {
        self.pipeline.deinit(self.ctx);
    }

    /// Record the one workgroup of a step. Every id must be below `experts`.
    pub fn recordInto(
        self: *const MoeGroups,
        cb: vk.CommandBuffer,
        set: vk.DescriptorSet,
        shape: Shape,
    ) void {
        std.debug.assert(shape.pairs >= 1);
        std.debug.assert(shape.pairs <= limits.moe_group_pairs_max);
        std.debug.assert(shape.experts >= 1);
        std.debug.assert(shape.experts <= limits.moe_experts_max);

        const pc: PushConsts = .{
            .pairs = shape.pairs,
            .experts = shape.experts,
            .ids_off = shape.ids_off,
        };
        recordPipeline(self.ctx, cb, &self.pipeline, set, std.mem.asBytes(&pc));
        self.ctx.vkd.cmdDispatch(cb, 1, 1, 1);
    }

    /// Run one dispatch on host data and wait. `offsets` holds `experts + 1` entries, `order`
    /// holds `ids.len`, and `used` holds `1 + experts`. For the per-op tests.
    pub fn runOneShot(
        self: *const MoeGroups,
        ids: []const u32,
        experts: u32,
        offsets: []u32,
        order: []u32,
        used: []u32,
    ) !void {
        if (ids.len == 0 or ids.len > limits.moe_group_pairs_max) return error.InputShapeMismatch;
        for (ids) |e| {
            if (e >= experts) return error.InputShapeMismatch;
        }
        if (offsets.len != experts + 1) return error.OutputShapeMismatch;
        if (order.len != ids.len) return error.OutputShapeMismatch;
        if (used.len != experts + 1) return error.OutputShapeMismatch;

        const staged = [bindings]Staged{
            .{ .host = .{ .in = std.mem.sliceAsBytes(ids) } },
            .{ .host = .{
                .in = std.mem.sliceAsBytes(offsets),
                .out = std.mem.sliceAsBytes(offsets),
            } },
            .{ .host = .{ .in = std.mem.sliceAsBytes(order), .out = std.mem.sliceAsBytes(order) } },
            .{ .host = .{ .in = std.mem.sliceAsBytes(used), .out = std.mem.sliceAsBytes(used) } },
        };
        const shape: Shape = .{ .pairs = @intCast(ids.len), .experts = experts };
        try dispatchStaged(self.ctx, &self.pipeline, &staged, self, shape);
    }
};

/// One binding of a staged dispatch: host bytes that go to a host buffer, with an optional
/// slice that gets the bytes back after the dispatch, or a resident device view.
pub const Staged = union(enum) {
    host: struct { in: []const u8, out: ?[]u8 = null },
    device: vk.DescriptorBufferInfo,
};

// -- api --------------------------------------------------------------------

/// Bind `pipeline`, its set, and the push bytes on `cb`.
pub fn recordPipeline(
    ctx: *const vulkan_ctx.Context,
    cb: vk.CommandBuffer,
    pipeline: *const Pipeline,
    set: vk.DescriptorSet,
    push: []const u8,
) void {
    std.debug.assert(push.len >= 4);
    std.debug.assert(push.len % 4 == 0);

    ctx.vkd.cmdBindPipeline(cb, .compute, pipeline.handle);
    const sets = [_]vk.DescriptorSet{set};
    ctx.vkd.cmdBindDescriptorSets(cb, .compute, pipeline.pipeline_layout, 0, &sets, null);
    ctx.vkd.cmdPushConstants(
        cb,
        pipeline.pipeline_layout,
        .{ .compute_bit = true },
        0,
        @intCast(push.len),
        push.ptr,
    );
}

/// Stage the host bindings, bind them with the device views in a throwaway set, record
/// `kernel.recordInto(cb, set, shape)`, submit, wait, and copy the outputs back. For the per-op
/// tests: every call creates and frees its buffers.
pub fn dispatchStaged(
    ctx: *const vulkan_ctx.Context,
    pipeline: *const Pipeline,
    staged: []const Staged,
    kernel: anytype,
    shape: anytype,
) !void {
    std.debug.assert(staged.len >= 1);
    std.debug.assert(staged.len <= staged_bindings_max);

    var buffers: [staged_bindings_max]HostBuffer = @splat(.{ .ctx = ctx });
    defer if (submit.drainStaging(ctx)) for (&buffers) |*b| {
        b.deinit();
    };

    var infos: [staged_bindings_max]vk.DescriptorBufferInfo = undefined; // written below
    for (staged, 0..) |s, i| {
        switch (s) {
            .device => |view| infos[i] = view,
            .host => |h| {
                // A buffer of zero bytes is not valid, so an empty binding takes one word.
                const bytes = @max(h.in.len, 4);
                try buffers[i].ensure(bytes);
                @memcpy(buffers[i].sliceTyped(u8, h.in.len), h.in);
                infos[i] = .{ .buffer = buffers[i].buffer, .offset = 0, .range = bytes };
            },
        }
    }

    const pool = try pipeline_mod.createSingleSetPool(ctx, @intCast(staged.len));
    defer if (submit.drainStaging(ctx)) ctx.vkd.destroyDescriptorPool(ctx.device, pool, null);

    const set = try pipeline_mod.allocateOneSet(ctx, pool, pipeline.set_layout);
    updateStorageBindings(ctx, set, infos[0..staged.len]);

    const Rec = struct {
        kernel: @TypeOf(kernel),
        set: vk.DescriptorSet,
        shape: @TypeOf(shape),

        pub fn record(r: @This(), cb: vk.CommandBuffer) Recorded {
            r.kernel.recordInto(cb, r.set, r.shape);
            return .{};
        }
    };
    try submit.submitOnce(ctx, .dispatch, Rec{ .kernel = kernel, .set = set, .shape = shape });

    for (staged, 0..) |s, i| {
        switch (s) {
            .device => {},
            .host => |h| if (h.out) |out| {
                @memcpy(out, buffers[i].sliceTyped(u8, out.len));
            },
        }
    }
}
