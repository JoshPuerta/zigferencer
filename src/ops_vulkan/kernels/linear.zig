//! The linear kernel wrappers over the resident Q8_0, Q4_0, Q2_0, and F32 weights: the decode
//! forms of one input row and the batch forms of a prefill chunk.
//!
//! Forms. The fused runners record four forms: `LinearReduce`, `LinearSpan`, `LinearBatch`, and
//! `LinearGemm`. The quants of one form share its bindings and its push constants, so a quant is a
//! `Quant` entry of the form, with its SPIR-V and its measured tolerance, and not a type of its
//! own.
//!
//! Span. `LinearSpan` is the decode matvec of the Q2_0 weights. One dispatch takes the 1 to 8 rows
//! of a step, and each row gets the bits of a one-row dispatch.
//!
//! F32. The F32 reduce reads the small GDN gate matrices that a quantized file keeps in f32. It
//! records every row of a step in one dispatch, so it has no batch and no GEMM form. A lane keeps
//! the loads of 8 steps in flight before it adds them, and the adds keep the lane order.

const std = @import("std");
const vk = @import("vulkan");
const limits = @import("../../core/limits.zig");
const core_log = @import("../../core/utils/log.zig");
const time = @import("../../core/utils/time.zig");
const op_requires = @import("../../core/op_requires.zig");
const GgmlType = @import("../../core/dtype.zig").GgmlType;
const blockSize = @import("../../core/dtype.zig").blockSize;
const vulkan_ctx = @import("../vulkan_ctx.zig");

const spirv = @import("spirv.zig");
const max_workgroups_x = @import("pipeline.zig").max_workgroups_x;
const Pipeline = @import("pipeline.zig").Pipeline;
const updateStorageBindings = @import("pipeline.zig").updateStorageBindings;
const HostBuffer = @import("memory.zig").HostBuffer;
const OneShot = @import("submit.zig").OneShot;
const Recorded = @import("submit.zig").Recorded;
const submitOnce = @import("submit.zig").submitOnce;
const drainStaging = @import("submit.zig").drainStaging;
const weights = @import("weights.zig");
const Q80Weight = weights.Q80Weight;
const q80_block_values = weights.q8_0_block_elems;
const q80_block_bytes = weights.q8_0_block_bytes;
const VecAdd = @import("elementwise.zig").VecAdd;

// -- constants --------------------------------------------------------------

/// The lanes of one reduce workgroup, the `local_size_x` of `linear_q8_0_reduce.comp`.
const reduce_lanes = 32;

// -- types ------------------------------------------------------------------

/// Bit-exact Q8_0 matvec `out = input @ weight^T`, the shape of the CPU `linearF32Q80` op. `input`
/// is `[k]f32` and `out` is `[n]f32`, with `k` a multiple of 32. The caller builds a `Q80Weight`
/// once and passes it to `dispatch`.
pub const LinearQ80 = struct {
    ctx: *const vulkan_ctx.Context,
    pipeline: Pipeline,
    oneshot: OneShot,
    buf_in: HostBuffer,
    buf_out: HostBuffer,

    pub const requires: op_requires.OpRequires = .{
        .arch = .any,
        .runtime = .vulkan,
        // `tests/vulkan_linear_q8_0_test.zig` holds the bit-identity check.
        .tolerance = .bit_exact,
    };

    /// Must match the `Params` block of `linear_q8_0.comp`.
    const PushConsts = extern struct { k: u32, n: u32 };

    pub const InitError = VecAdd.InitError;

    pub fn init(ctx: *const vulkan_ctx.Context) InitError!LinearQ80 {
        const pipeline = try Pipeline.init(ctx, &spirv.linear_q8_0_spv, 4, @sizeOf(PushConsts));
        errdefer pipeline.deinit(ctx);

        const oneshot = try OneShot.init(ctx, pipeline.set_layout, 4);

        return .{
            .ctx = ctx,
            .pipeline = pipeline,
            .oneshot = oneshot,
            .buf_in = .{ .ctx = ctx },
            .buf_out = .{ .ctx = ctx },
        };
    }

    pub fn deinit(self: *LinearQ80) void {
        self.buf_in.deinit();
        self.buf_out.deinit();
        self.oneshot.deinit(self.ctx);
        self.pipeline.deinit(self.ctx);
    }

    pub const DispatchError = VecAdd.RunError || error{
        InputShapeMismatch,
        OutputShapeMismatch,
    };

    pub const RunOneShotError = DispatchError || Q80Weight.InitError;

    /// `out = input @ weight^T` with the weight resident in VRAM. `input.len` must equal
    /// `weight.in_features`, and `out.len` must equal `weight.out_features`. The per-call cost is
    /// the kilobyte-scale copies, a descriptor update, and the dispatch.
    pub fn dispatch(
        self: *LinearQ80,
        weight: *const Q80Weight,
        input: []const f32,
        out: []f32,
    ) DispatchError!void {
        if (input.len != weight.in_features) return error.InputShapeMismatch;
        if (out.len != weight.out_features) return error.OutputShapeMismatch;

        // Stage the inputs in host-visible memory.
        const in_bytes: vk.DeviceSize = @intCast(input.len * @sizeOf(f32));
        const out_bytes: vk.DeviceSize = @intCast(out.len * @sizeOf(f32));

        try self.buf_in.ensure(in_bytes);
        try self.buf_out.ensure(out_bytes);

        @memcpy(self.buf_in.sliceTyped(f32, input.len), input);

        // Bind the input, the weight, and the output.
        const buf_infos = [_]vk.DescriptorBufferInfo{
            .{ .buffer = self.buf_in.buffer, .offset = 0, .range = in_bytes },
            weight.scales,
            weight.quants,
            .{ .buffer = self.buf_out.buffer, .offset = 0, .range = out_bytes },
        };
        updateStorageBindings(self.ctx, self.oneshot.desc_set, &buf_infos);

        // Record the dispatch.
        try self.ctx.vkd.resetCommandBuffer(self.oneshot.cmd_buffer, .{});
        const begin: vk.CommandBufferBeginInfo = .{ .flags = .{ .one_time_submit_bit = true } };
        try self.ctx.vkd.beginCommandBuffer(self.oneshot.cmd_buffer, &begin);
        self.ctx.vkd.cmdBindPipeline(self.oneshot.cmd_buffer, .compute, self.pipeline.handle);
        const desc_sets = [_]vk.DescriptorSet{self.oneshot.desc_set};
        self.ctx.vkd.cmdBindDescriptorSets(
            self.oneshot.cmd_buffer,
            .compute,
            self.pipeline.pipeline_layout,
            0,
            &desc_sets,
            null,
        );

        const pc: PushConsts = .{ .k = weight.in_features, .n = weight.out_features };
        self.ctx.vkd.cmdPushConstants(
            self.oneshot.cmd_buffer,
            self.pipeline.pipeline_layout,
            .{ .compute_bit = true },
            0,
            @sizeOf(PushConsts),
            @ptrCast(&pc),
        );
        const group_count_x: u32 = (weight.out_features + 31) / 32;
        std.debug.assert(group_count_x <= max_workgroups_x);
        self.ctx.vkd.cmdDispatch(self.oneshot.cmd_buffer, group_count_x, 1, 1);
        try self.ctx.vkd.endCommandBuffer(self.oneshot.cmd_buffer);

        // Submit, wait, and read the result back.
        const cmds = [_]vk.CommandBuffer{self.oneshot.cmd_buffer};
        const submits = [_]vk.SubmitInfo{
            .{ .command_buffer_count = 1, .p_command_buffers = &cmds },
        };
        try self.ctx.vkd.queueSubmit(self.ctx.queue, &submits, .null_handle);
        try self.ctx.vkd.queueWaitIdle(self.ctx.queue);

        @memcpy(out, self.buf_out.sliceTyped(f32, out.len));
    }

    /// Build a `Q80Weight`, dispatch against it, and free it. For tests and the
    /// CLI. Never call it inside a per-token loop.
    pub fn runOneShot(
        self: *LinearQ80,
        input: []const f32,
        weight_bytes: []const u8,
        in_features: usize,
        out_features: usize,
        out: []f32,
    ) RunOneShotError!void {
        var w = try Q80Weight.init(self.ctx, weight_bytes, in_features, out_features);
        defer w.deinit();

        try self.dispatch(&w, input, out);
    }
};

/// Workgroup-cooperative matvec over a resident weight, with the shape and the storage layout of
/// `LinearQ80`. The caller builds the weight once, and `k` must fill whole blocks of the quant.
/// One workgroup owns one output. The Q8_0 and F32 forms give the bits of `laneOrderOutput` and
/// `laneOrderOutputF32`. The Q2_0 weights take `LinearSpan`.
pub const LinearReduce = struct {
    ctx: *const vulkan_ctx.Context,
    pipeline: Pipeline,
    quant: Quant,
    /// Always `workgroup_outputs`. The grid divides `n` by it.
    outputs: u32,
    oneshot: OneShot,
    buf_in: HostBuffer,
    buf_out: HostBuffer,

    /// The SPIR-V of one weight quant of the reduce form, and the bound it keeps against the CPU
    /// reference of its quant.
    pub const Quant = struct {
        /// The weight dtype that the SPIR-V reads.
        dtype: GgmlType,
        spv: []align(@alignOf(u32)) const u8,
        tolerance: op_requires.Tolerance,
        /// One dispatch takes every row of a step on the z axis of the grid. False: one dispatch
        /// per row at the offsets of that row.
        rows_on_z: bool = false,

        pub const q8_0: Quant = .{
            .dtype = .q8_0,
            .spv = &spirv.linear_q8_0_reduce_spv,
            // The drift grows with k: 8.5e-5 at k=576 and about 1e-4 at k=14336. 2e-4 leaves
            // headroom through the widest Llama-8B shape, ffn_down at k=14336.
            .tolerance = .{ .relative = 2e-4 },
        };

        pub const q4_0: Quant = .{
            .dtype = .q4_0,
            .spv = &spirv.linear_q4_0_reduce_spv,
            // The Q4 quantization error belongs to the data. The bench measures against the Q4_0
            // CPU reference, so the cross-lane reduce drift is the only error the kernel adds.
            .tolerance = .{ .relative = 2e-4 },
        };

        pub const @"f32": Quant = .{
            .dtype = .f32,
            .spv = &spirv.linear_f32_reduce_spv,
            // The bits equal `laneOrderOutputF32`. The CPU drift test of that twin at k = 5120,
            // the width of the GDN gate matrices, holds the bound.
            .tolerance = .{ .relative = 1e-5 },
            .rows_on_z = true,
        };
    };

    /// The OUTPUTS of `linear_q8_0_reduce.comp`. A form of 2 outputs gave the same bits, and it
    /// was not faster on any driver that the project measured, so the shader keeps 1.
    pub const workgroup_outputs: u32 = 1;

    comptime {
        std.debug.assert(workgroup_outputs == limits.reduce_workgroup_outputs);
        // `linear_q4_0_reduce.comp` gives each workgroup one output, and `groups` sizes the grid of
        // every quant from this one value.
        std.debug.assert(workgroup_outputs == 1);
    }

    const PushConsts = extern struct { k: u32, n: u32, in_off: u32, out_off: u32 };

    pub const InitError = LinearQ80.InitError;

    /// The target needs of the form at `quant`.
    pub fn requires(quant: Quant) op_requires.OpRequires {
        return .{ .arch = .any, .runtime = .vulkan, .tolerance = quant.tolerance };
    }

    pub fn init(ctx: *const vulkan_ctx.Context, quant: Quant) InitError!LinearReduce {
        return initFlags(ctx, quant, .{});
    }

    /// The kernel with the pipeline create `flags`, which a statistics read of the pipeline needs.
    pub fn initFlags(
        ctx: *const vulkan_ctx.Context,
        quant: Quant,
        flags: vk.PipelineCreateFlags,
    ) InitError!LinearReduce {
        const pipeline = try Pipeline.initFlags(ctx, quant.spv, 4, @sizeOf(PushConsts), flags);
        errdefer pipeline.deinit(ctx);

        const oneshot = try OneShot.init(ctx, pipeline.set_layout, 4);

        return .{
            .ctx = ctx,
            .pipeline = pipeline,
            .quant = quant,
            .outputs = workgroup_outputs,
            .oneshot = oneshot,
            .buf_in = .{ .ctx = ctx },
            .buf_out = .{ .ctx = ctx },
        };
    }

    pub fn deinit(self: *LinearReduce) void {
        self.buf_in.deinit();
        self.buf_out.deinit();
        self.oneshot.deinit(self.ctx);
        self.pipeline.deinit(self.ctx);
    }

    /// Output `j` of a GGUF Q8_0 image over `input`, in the f32 order of the shader: lane L sums
    /// the blocks L, L + 32, ... with i ascending, then the 32 lane partials add in lane order. No
    /// multiply and add fuse, so a device that keeps the NoContraction marks gives these bits.
    pub fn laneOrderOutput(gguf: []const u8, input: []const f32, j: u32) f32 {
        std.debug.assert(input.len % q80_block_values == 0);
        const blocks = input.len / q80_block_values;
        const output_bytes = blocks * q80_block_bytes;
        std.debug.assert(gguf.len >= (@as(usize, j) + 1) * output_bytes);

        const weight = gguf[@as(usize, j) * output_bytes ..][0..output_bytes];
        var sum: f32 = 0.0;
        for (0..reduce_lanes) |lane| {
            var partial: f32 = 0.0;
            var blk = lane;
            while (blk < blocks) : (blk += reduce_lanes) {
                const block = weight[blk * q80_block_bytes ..][0..q80_block_bytes];
                const scale: f32 = @as(f16, @bitCast(std.mem.readInt(u16, block[0..2], .little)));
                for (block[2..], input[blk * q80_block_values ..][0..q80_block_values]) |b, x| {
                    const q: f32 = @floatFromInt(@as(i8, @bitCast(b)));
                    partial += x * scale * q;
                }
            }
            sum += partial;
        }

        return sum;
    }

    /// Output `j` of a row-major f32 weight over `input`, in the f32 order of
    /// `linear_f32_reduce.comp`: lane L sums the elements L, L + 32, ... ascending, then the 32
    /// lane partials add in lane order.
    pub fn laneOrderOutputF32(weight: []const f32, input: []const f32, j: u32) f32 {
        const k = input.len;
        std.debug.assert(k >= 1);
        std.debug.assert(weight.len >= (@as(usize, j) + 1) * k);

        const w = weight[@as(usize, j) * k ..][0..k];
        var sum: f32 = 0.0;
        for (0..reduce_lanes) |lane| {
            var partial: f32 = 0.0;
            var i = lane;
            while (i < k) : (i += reduce_lanes) {
                partial += input[i] * w[i];
            }
            sum += partial;
        }

        return sum;
    }

    /// The workgroups of a matvec over `n` outputs, before `limits.reduceGrid` folds them.
    pub fn groups(outputs: u32, n: u32) u32 {
        std.debug.assert(outputs >= 1);
        std.debug.assert(n >= 1);
        return std.math.divCeil(u32, n, outputs) catch unreachable;
    }

    pub const DispatchError = LinearQ80.DispatchError;

    /// Record one matmul into a command buffer the caller owns. Before the submit, the caller
    /// points `desc_set` at (input, scales, quants, output), and it inserts the barriers. The fused
    /// runners chain many such dispatches, and they run the submit and wait-idle once.
    pub fn recordInto(
        self: *LinearReduce,
        cb: vk.CommandBuffer,
        desc_set: vk.DescriptorSet,
        k: u32,
        n: u32,
    ) void {
        self.recordRows(cb, desc_set, k, n, 1);
    }

    /// Record one matvec for each of `rows` rows. Row i reads input[i*k ..] and writes out[i*n ..].
    /// The bound buffers hold `rows` rows of each width, and the input and the output are different
    /// buffers, because no barrier sits between the rows.
    pub fn recordRows(
        self: *LinearReduce,
        cb: vk.CommandBuffer,
        desc_set: vk.DescriptorSet,
        k: u32,
        n: u32,
        rows: u32,
    ) void {
        std.debug.assert(rows >= 1);
        // This is the rows of one step, not the per-row bound, because the caller picks the kernel.
        std.debug.assert(rows <= limits.step_rows_max);
        std.debug.assert(k >= 1);
        std.debug.assert(k % blockSize(self.quant.dtype) == 0);
        std.debug.assert(n >= 1);
        assertRowIndexBelow(rows, k, n);

        self.ctx.vkd.cmdBindPipeline(cb, .compute, self.pipeline.handle);
        const desc_sets = [_]vk.DescriptorSet{desc_set};
        self.ctx.vkd.cmdBindDescriptorSets(
            cb,
            .compute,
            self.pipeline.pipeline_layout,
            0,
            &desc_sets,
            null,
        );

        // The rows write disjoint outputs and read one input, so no barrier sits between them.
        if (self.quant.rows_on_z) {
            self.recordGrid(cb, k, n, rows);
            return;
        }

        var row: u32 = 0;
        while (row < rows) : (row += 1) {
            self.recordRow(cb, k, n, row);
        }
    }

    /// Push the offsets of `row` and record its grid. The caller bound the pipeline and the set.
    fn recordRow(self: *LinearReduce, cb: vk.CommandBuffer, k: u32, n: u32, row: u32) void {
        const pc: PushConsts = .{ .k = k, .n = n, .in_off = row * k, .out_off = row * n };
        self.ctx.vkd.cmdPushConstants(
            cb,
            self.pipeline.pipeline_layout,
            .{ .compute_bit = true },
            0,
            @sizeOf(PushConsts),
            @ptrCast(&pc),
        );
        recordReduceGrid(self.ctx, cb, groups(self.outputs, n), 1);
    }

    /// Record every row of a step in one grid, with the rows on the z axis. The caller bound the
    /// pipeline and the set.
    fn recordGrid(self: *LinearReduce, cb: vk.CommandBuffer, k: u32, n: u32, rows: u32) void {
        std.debug.assert(self.quant.rows_on_z);
        const pc: PushConsts = .{ .k = k, .n = n, .in_off = 0, .out_off = 0 };
        self.ctx.vkd.cmdPushConstants(
            cb,
            self.pipeline.pipeline_layout,
            .{ .compute_bit = true },
            0,
            @sizeOf(PushConsts),
            @ptrCast(&pc),
        );
        recordReduceGrid(self.ctx, cb, groups(self.outputs, n), rows);
    }

    pub fn dispatch(
        self: *LinearReduce,
        weight: *const Q80Weight,
        input: []const f32,
        out: []f32,
    ) DispatchError!void {
        if (out.len != weight.out_features) return error.OutputShapeMismatch;
        try self.dispatchRows(weight, input, 1, out);
    }

    /// Run `recordRows` over `rows` input rows once and wait. `out` holds at least `rows` output
    /// rows. Only the tail past those rows goes to the stage, so the tail keeps its values.
    pub fn dispatchRows(
        self: *LinearReduce,
        weight: *const Q80Weight,
        input: []const f32,
        rows: u32,
        out: []f32,
    ) DispatchError!void {
        return dispatchRowsStaged(self, weight, input, rows, out);
    }
};

/// The Q2_0 decode matvec over a resident weight, with the span lane map of
/// `linear_q2_0_span.comp`. One dispatch takes the 1 to `rows_max` rows of a step, and each row
/// gets the bits of a one-row dispatch, because the k segments of a shape do not depend on the
/// rows and every operation is `precise`.
pub const LinearSpan = struct {
    ctx: *const vulkan_ctx.Context,
    /// The pipeline of each row count, one row first. Each one holds the shader at one ROWS.
    pipelines: [rows_max]Pipeline,
    /// The build time of each pipeline in nanoseconds, one row first. The runner logs them,
    /// because the driver compiles each row count apart at boot.
    build_ns: [rows_max]u64,
    quant: Quant,
    oneshot: OneShot,
    buf_in: HostBuffer,
    buf_out: HostBuffer,

    pub const rows_max: u32 = limits.span_rows_max;

    /// The SPIR-V of one weight quant at each row count, and the bound it keeps against the CPU
    /// reference of its quant.
    pub const Quant = struct {
        /// The weight dtype that the SPIR-V reads.
        dtype: GgmlType,
        /// The blob of each row count, one row first.
        spvs: [rows_max][]align(@alignOf(u32)) const u8,
        tolerance: op_requires.Tolerance,

        pub const q2_0: Quant = .{
            .dtype = .q2_0,
            .spvs = .{
                &spirv.linear_q2_0_span_rows1_spv,
                &spirv.linear_q2_0_span_rows2_spv,
                &spirv.linear_q2_0_span_rows3_spv,
                &spirv.linear_q2_0_span_rows4_spv,
                &spirv.linear_q2_0_span_rows5_spv,
                &spirv.linear_q2_0_span_rows6_spv,
                &spirv.linear_q2_0_span_rows7_spv,
                &spirv.linear_q2_0_span_rows8_spv,
            },
            // The kernel adds in its own order, which differs from the CPU sum. The tests hold
            // each output within this share of the largest output of the f64 sum, at k = 17408,
            // on the tails, and on inputs with a common offset and an outlier channel.
            .tolerance = .{ .relative = 1e-5 },
        };
    };

    /// Must match the `Params` block of `linear_q2_0_span.comp`.
    const PushConsts = extern struct { k: u32, n: u32, segments: u32 };

    pub const InitError = LinearQ80.InitError;

    /// The target needs of the form at `quant`.
    pub fn requires(quant: Quant) op_requires.OpRequires {
        return .{ .arch = .any, .runtime = .vulkan, .tolerance = quant.tolerance };
    }

    pub fn init(ctx: *const vulkan_ctx.Context, quant: Quant) InitError!LinearSpan {
        var pipelines: [rows_max]Pipeline = undefined; // each entry written by the loop below
        var build_ns: [rows_max]u64 = undefined; // each entry written by the loop below
        var built: u32 = 0;
        errdefer for (pipelines[0..built]) |*p| {
            p.deinit(ctx);
        };
        while (built < rows_max) : (built += 1) {
            const t0 = core_log.now();
            pipelines[built] = try Pipeline.init(ctx, quant.spvs[built], 4, @sizeOf(PushConsts));
            build_ns[built] = time.rawElapsedNs(t0, core_log.now());
        }

        // Every pipeline declares the same four bindings, so one set serves each row count.
        const oneshot = try OneShot.init(ctx, pipelines[0].set_layout, 4);

        return .{
            .ctx = ctx,
            .pipelines = pipelines,
            .build_ns = build_ns,
            .quant = quant,
            .oneshot = oneshot,
            .buf_in = .{ .ctx = ctx },
            .buf_out = .{ .ctx = ctx },
        };
    }

    pub fn deinit(self: *LinearSpan) void {
        self.buf_in.deinit();
        self.buf_out.deinit();
        self.oneshot.deinit(self.ctx);
        for (&self.pipelines) |*p| {
            p.deinit(self.ctx);
        }
    }

    /// The set layout that each pipeline of the kernel shares.
    pub fn setLayout(self: *const LinearSpan) vk.DescriptorSetLayout {
        return self.pipelines[0].set_layout;
    }

    /// Record one dispatch for the `rows` rows of a step. Row i reads input[i * k ..] and writes
    /// out[i * n ..]. The caller binds the set and inserts the barriers as for `LinearReduce`,
    /// and the input and the output are different buffers of `rows` rows each.
    pub fn recordRows(
        self: *LinearSpan,
        cb: vk.CommandBuffer,
        desc_set: vk.DescriptorSet,
        k: u32,
        n: u32,
        rows: u32,
    ) void {
        std.debug.assert(rows >= 1);
        std.debug.assert(rows <= rows_max);
        std.debug.assert(k >= 1);
        std.debug.assert(k % blockSize(self.quant.dtype) == 0);
        std.debug.assert(n >= 1);
        assertRowIndexBelow(rows, k, n);
        // The last code word must also stay below 2^31.
        std.debug.assert(@as(u64, n) * (k / 16) <= limits.max_kv_index_elems);

        const pipeline = &self.pipelines[rows - 1];
        self.ctx.vkd.cmdBindPipeline(cb, .compute, pipeline.handle);
        const desc_sets = [_]vk.DescriptorSet{desc_set};
        self.ctx.vkd.cmdBindDescriptorSets(
            cb,
            .compute,
            pipeline.pipeline_layout,
            0,
            &desc_sets,
            null,
        );

        const segments = limits.spanSegments(k, n);
        const pc: PushConsts = .{ .k = k, .n = n, .segments = segments };
        self.ctx.vkd.cmdPushConstants(
            cb,
            pipeline.pipeline_layout,
            .{ .compute_bit = true },
            0,
            @sizeOf(PushConsts),
            @ptrCast(&pc),
        );
        // A workgroup owns outputs of every row, so the grid does not grow with the rows.
        recordReduceGrid(self.ctx, cb, limits.spanGroups(n, segments), 1);
    }

    pub const DispatchError = LinearQ80.DispatchError;

    /// Run `recordRows` over `rows` input rows once and wait. `out` holds at least `rows` output
    /// rows. Only the tail past those rows goes to the stage, so the tail keeps its values.
    pub fn dispatchRows(
        self: *LinearSpan,
        weight: *const Q80Weight,
        input: []const f32,
        rows: u32,
        out: []f32,
    ) DispatchError!void {
        if (rows > rows_max) return error.InputShapeMismatch;
        return dispatchRowsStaged(self, weight, input, rows, out);
    }

    /// `dispatchRows` over one row, with `out` of exactly one output row.
    pub fn dispatch(
        self: *LinearSpan,
        weight: *const Q80Weight,
        input: []const f32,
        out: []f32,
    ) DispatchError!void {
        if (out.len != weight.out_features) return error.OutputShapeMismatch;
        try self.dispatchRows(weight, input, 1, out);
    }
};

/// Q8_0 matvec with staged input and a `subgroupAdd` reduction, with the shape of
/// `LinearReduce`. `weight.in_features` must be at most `lds_capacity`, and `dispatch` refuses a
/// wider weight.
pub const LinearQ80Subgroup = struct {
    ctx: *const vulkan_ctx.Context,
    pipeline: Pipeline,
    oneshot: OneShot,
    buf_in: HostBuffer,
    buf_out: HostBuffer,

    pub const requires: op_requires.OpRequires = .{
        .arch = .any,
        .runtime = .vulkan,
        .tolerance = .{ .relative = 2e-4 },
    };

    const PushConsts = extern struct { k: u32, n: u32 };

    pub const InitError = LinearQ80.InitError;

    pub fn init(ctx: *const vulkan_ctx.Context) InitError!LinearQ80Subgroup {
        const pipeline = try Pipeline.init(
            ctx,
            &spirv.linear_q8_0_subgroup_spv,
            4,
            @sizeOf(PushConsts),
        );
        errdefer pipeline.deinit(ctx);

        const oneshot = try OneShot.init(ctx, pipeline.set_layout, 4);

        return .{
            .ctx = ctx,
            .pipeline = pipeline,
            .oneshot = oneshot,
            .buf_in = .{ .ctx = ctx },
            .buf_out = .{ .ctx = ctx },
        };
    }

    pub fn deinit(self: *LinearQ80Subgroup) void {
        self.buf_in.deinit();
        self.buf_out.deinit();
        self.oneshot.deinit(self.ctx);
        self.pipeline.deinit(self.ctx);
    }

    pub const DispatchError = LinearQ80.DispatchError || error{InFeaturesTooLargeForLdsKernel};

    /// The LDS_CAPACITY define of `linear_q8_0_subgroup.comp`, the length of `input_lds`.
    const lds_capacity: u32 = limits.subgroup_lds_capacity;

    pub fn dispatch(
        self: *LinearQ80Subgroup,
        weight: *const Q80Weight,
        input: []const f32,
        out: []f32,
    ) DispatchError!void {
        if (input.len != weight.in_features) return error.InputShapeMismatch;
        if (out.len != weight.out_features) return error.OutputShapeMismatch;
        // The shader holds the whole input vector in shared memory. Return an
        // error rather than corrupt memory when it does not fit.
        if (weight.in_features > lds_capacity) return error.InFeaturesTooLargeForLdsKernel;

        // Stage the inputs in host-visible memory.
        const in_bytes: vk.DeviceSize = @intCast(input.len * @sizeOf(f32));
        const out_bytes: vk.DeviceSize = @intCast(out.len * @sizeOf(f32));

        try self.buf_in.ensure(in_bytes);
        try self.buf_out.ensure(out_bytes);

        @memcpy(self.buf_in.sliceTyped(f32, input.len), input);

        // Bind the input, the weight, and the output.
        const buf_infos = [_]vk.DescriptorBufferInfo{
            .{ .buffer = self.buf_in.buffer, .offset = 0, .range = in_bytes },
            weight.scales,
            weight.quants,
            .{ .buffer = self.buf_out.buffer, .offset = 0, .range = out_bytes },
        };
        updateStorageBindings(self.ctx, self.oneshot.desc_set, &buf_infos);

        // Record the dispatch.
        try self.ctx.vkd.resetCommandBuffer(self.oneshot.cmd_buffer, .{});
        const begin: vk.CommandBufferBeginInfo = .{ .flags = .{ .one_time_submit_bit = true } };
        try self.ctx.vkd.beginCommandBuffer(self.oneshot.cmd_buffer, &begin);
        self.ctx.vkd.cmdBindPipeline(self.oneshot.cmd_buffer, .compute, self.pipeline.handle);
        const desc_sets = [_]vk.DescriptorSet{self.oneshot.desc_set};
        self.ctx.vkd.cmdBindDescriptorSets(
            self.oneshot.cmd_buffer,
            .compute,
            self.pipeline.pipeline_layout,
            0,
            &desc_sets,
            null,
        );

        const pc: PushConsts = .{ .k = weight.in_features, .n = weight.out_features };
        self.ctx.vkd.cmdPushConstants(
            self.oneshot.cmd_buffer,
            self.pipeline.pipeline_layout,
            .{ .compute_bit = true },
            0,
            @sizeOf(PushConsts),
            @ptrCast(&pc),
        );
        recordReduceGrid(self.ctx, self.oneshot.cmd_buffer, weight.out_features, 1);
        try self.ctx.vkd.endCommandBuffer(self.oneshot.cmd_buffer);

        // Submit, wait, and read the result back.
        const cmds = [_]vk.CommandBuffer{self.oneshot.cmd_buffer};
        const submits = [_]vk.SubmitInfo{
            .{ .command_buffer_count = 1, .p_command_buffers = &cmds },
        };
        try self.ctx.vkd.queueSubmit(self.ctx.queue, &submits, .null_handle);
        try self.ctx.vkd.queueWaitIdle(self.ctx.queue);

        @memcpy(out, self.buf_out.sliceTyped(f32, out.len));
    }
};

/// Batched matmul over a resident quant weight, a `(B, K)` input against an `(N, K)` weight into a
/// `(B, N)` output. `k` must be a multiple of 32. This is the prefill kernel, where B is large.
/// Decode keeps `LinearReduce`, because per-call overhead dominates at B = 1.
pub const LinearBatch = struct {
    ctx: *const vulkan_ctx.Context,
    pipeline: Pipeline,
    quant: Quant,

    /// The SPIR-V of one weight quant of the batch form, its B_TILE and N_TILE defines, and the
    /// bound it keeps against the CPU reference of its quant.
    pub const Quant = struct {
        /// The weight dtype that the SPIR-V reads.
        dtype: GgmlType,
        spv: []align(@alignOf(u32)) const u8,
        batch_tile: u32,
        output_tile: u32,
        tolerance: op_requires.Tolerance,

        pub const q8_0: Quant = .{
            .dtype = .q8_0,
            .spv = &spirv.linear_q8_0_batch_spv,
            .batch_tile = limits.q8_batch_b_tile,
            .output_tile = limits.q8_batch_n_tile,
            .tolerance = .{ .relative = 2e-4 },
        };

        pub const q4_0: Quant = .{
            .dtype = .q4_0,
            .spv = &spirv.linear_q4_0_batch_spv,
            .batch_tile = limits.q4_batch_b_tile,
            .output_tile = limits.q4_batch_n_tile,
            .tolerance = .{ .relative = 2e-4 },
        };

        // The Q2_0 batch shader indexes its input tile with the output lane, so the output tile
        // must equal its K tile of half a block.
        comptime {
            std.debug.assert(limits.q2_batch_n_tile == 32);
        }

        pub const q2_0: Quant = .{
            .dtype = .q2_0,
            .spv = &spirv.linear_q2_0_batch_spv,
            .batch_tile = limits.q2_batch_b_tile,
            .output_tile = limits.q2_batch_n_tile,
            // The bound of the Q8_0 and Q4_0 batch: a GPU driver can fuse a multiply and an add,
            // which the software device of the Q2_0 batch test does not do.
            .tolerance = .{ .relative = 2e-4 },
        };
    };

    const PushConsts = extern struct { b: u32, k: u32, n: u32 };
    pub const InitError = LinearQ80.InitError;

    /// The target needs of the form at `quant`.
    pub fn requires(quant: Quant) op_requires.OpRequires {
        return .{ .arch = .any, .runtime = .vulkan, .tolerance = quant.tolerance };
    }

    pub fn init(ctx: *const vulkan_ctx.Context, quant: Quant) InitError!LinearBatch {
        const pipeline = try Pipeline.init(ctx, quant.spv, 4, @sizeOf(PushConsts));

        return .{
            .ctx = ctx,
            .pipeline = pipeline,
            .quant = quant,
        };
    }

    pub fn deinit(self: *LinearBatch) void {
        self.pipeline.deinit(self.ctx);
    }

    /// Record one batched matmul. The caller binds the set (input, scales, quants, output). `b` is
    /// the batch size of this dispatch, and the kernel covers a tail tile.
    pub fn recordInto(
        self: *LinearBatch,
        cb: vk.CommandBuffer,
        desc_set: vk.DescriptorSet,
        b: u32,
        k: u32,
        n: u32,
    ) void {
        std.debug.assert(k % blockSize(self.quant.dtype) == 0);
        self.ctx.vkd.cmdBindPipeline(cb, .compute, self.pipeline.handle);
        const desc_sets = [_]vk.DescriptorSet{desc_set};
        self.ctx.vkd.cmdBindDescriptorSets(
            cb,
            .compute,
            self.pipeline.pipeline_layout,
            0,
            &desc_sets,
            null,
        );

        const pc: PushConsts = .{ .b = b, .k = k, .n = n };
        self.ctx.vkd.cmdPushConstants(
            cb,
            self.pipeline.pipeline_layout,
            .{ .compute_bit = true },
            0,
            @sizeOf(PushConsts),
            @ptrCast(&pc),
        );
        const output_tile = self.quant.output_tile;
        const batch_tile = self.quant.batch_tile;
        const wg_n: u32 = (n + output_tile - 1) / output_tile;
        const wg_b: u32 = (b + batch_tile - 1) / batch_tile;
        std.debug.assert(wg_n <= max_workgroups_x);
        std.debug.assert(wg_b <= max_workgroups_x);
        self.ctx.vkd.cmdDispatch(cb, wg_n, wg_b, 1);
    }

    /// One-shot batched matmul over a Q8_0 or Q2_0 image for the correctness gate and the bench,
    /// through `matmulOneShot`. `input` is `[b, in_features]` row-major and `out` is
    /// `[b, out_features]`.
    pub fn runOneShot(
        self: *LinearBatch,
        input: []const f32,
        weight_bytes: []const u8,
        b: usize,
        in_features: usize,
        out_features: usize,
        out: []f32,
    ) !void {
        return matmulOneShot(self, input, weight_bytes, b, in_features, out_features, out);
    }
};

/// Register-blocked, LDS-staged GEMM, the wide prefill matmul. It takes the bindings and the push
/// constants of `LinearBatch`, so the runner swaps one for the other at `recordInto`. `k` must be
/// a multiple of 32.
pub const LinearGemm = struct {
    /// The BM and BN defines of `linear_q8_0_gemm.comp`.
    const tile_m: u32 = limits.gemm_m_tile;
    const tile_n: u32 = limits.gemm_n_tile;

    ctx: *const vulkan_ctx.Context,
    pipeline: Pipeline,
    quant: Quant,

    /// The SPIR-V of one weight quant of the GEMM form, and the bound it keeps against the CPU
    /// reference of its quant.
    pub const Quant = struct {
        /// The weight dtype that the SPIR-V reads.
        dtype: GgmlType,
        spv: []align(@alignOf(u32)) const u8,
        tolerance: op_requires.Tolerance,

        pub const q8_0: Quant = .{
            .dtype = .q8_0,
            .spv = &spirv.linear_q8_0_gemm_spv,
            .tolerance = .{ .relative = 2e-4 },
        };

        pub const q2_0: Quant = .{
            .dtype = .q2_0,
            .spv = &spirv.linear_q2_0_gemm_spv,
            // A GPU driver can fuse a multiply and an add, so the bound takes the Q2_0 batch value.
            .tolerance = .{ .relative = 2e-4 },
        };
    };

    const PushConsts = extern struct { b: u32, k: u32, n: u32 };
    pub const InitError = LinearQ80.InitError;

    /// The target needs of the form at `quant`.
    pub fn requires(quant: Quant) op_requires.OpRequires {
        return .{ .arch = .any, .runtime = .vulkan, .tolerance = quant.tolerance };
    }

    pub fn init(ctx: *const vulkan_ctx.Context, quant: Quant) InitError!LinearGemm {
        const pipeline = try Pipeline.init(ctx, quant.spv, 4, @sizeOf(PushConsts));

        return .{
            .ctx = ctx,
            .pipeline = pipeline,
            .quant = quant,
        };
    }

    pub fn deinit(self: *LinearGemm) void {
        self.pipeline.deinit(self.ctx);
    }

    /// Record one tiled matmul. The caller binds the descriptor set (input, scales, quants,
    /// output). `b` is the batch size of this dispatch. The kernel zero-fills or skips a partial
    /// tile.
    pub fn recordInto(
        self: *LinearGemm,
        cb: vk.CommandBuffer,
        desc_set: vk.DescriptorSet,
        b: u32,
        k: u32,
        n: u32,
    ) void {
        std.debug.assert(k % blockSize(self.quant.dtype) == 0);
        self.ctx.vkd.cmdBindPipeline(cb, .compute, self.pipeline.handle);
        const desc_sets = [_]vk.DescriptorSet{desc_set};
        self.ctx.vkd.cmdBindDescriptorSets(
            cb,
            .compute,
            self.pipeline.pipeline_layout,
            0,
            &desc_sets,
            null,
        );

        const pc: PushConsts = .{ .b = b, .k = k, .n = n };
        self.ctx.vkd.cmdPushConstants(
            cb,
            self.pipeline.pipeline_layout,
            .{ .compute_bit = true },
            0,
            @sizeOf(PushConsts),
            @ptrCast(&pc),
        );
        const wg_n: u32 = limits.gemmTileCount(n, tile_n);
        const wg_m: u32 = limits.gemmTileCount(b, tile_m);
        std.debug.assert(wg_n <= max_workgroups_x);
        std.debug.assert(wg_m <= max_workgroups_x);
        self.ctx.vkd.cmdDispatch(cb, wg_n, wg_m, 1);
    }

    /// One-shot GEMM over a Q8_0 or Q2_0 image for the correctness gate and the bench, through
    /// `matmulOneShot`.
    pub fn runOneShot(
        self: *LinearGemm,
        input: []const f32,
        weight_bytes: []const u8,
        b: usize,
        in_features: usize,
        out_features: usize,
        out: []f32,
    ) !void {
        return matmulOneShot(self, input, weight_bytes, b, in_features, out_features, out);
    }
};

/// The k-split form of the Q8_0 GEMM, for a plain grid of few tiles. Workgroup z of the GEMM sums
/// k segment z of its tile into plane z + 1 of the output binding. The sum pass then adds the
/// planes in segment order into plane 0. Both passes bind the one set of the `LinearGemm` layout.
pub const LinearGemmSplit = struct {
    pub const segments: u32 = limits.gemm_split_segments;
    /// The planes of the output binding: the sum, then one partial plane for each segment.
    pub const out_planes: u32 = 1 + segments;
    /// The lanes of one sum workgroup, the `local_size_x` of `linear_gemm_split_sum.comp`.
    const sum_lanes: u32 = 64;
    const tile_m: u32 = limits.gemm_m_tile;
    const tile_n: u32 = limits.gemm_n_tile;
    const tile_k: u32 = limits.gemm_k_tile;

    ctx: *const vulkan_ctx.Context,
    pipeline: Pipeline,
    sum: Pipeline,
    quant: LinearGemm.Quant,

    /// The split form keeps the bound of the plain Q8_0 GEMM against the CPU reference.
    pub const q8_0: LinearGemm.Quant = .{
        .dtype = .q8_0,
        .spv = &spirv.gated.linear_q8_0_gemm_split_spv,
        .tolerance = .{ .relative = 2e-4 },
    };

    const PushConsts = extern struct { b: u32, k: u32, n: u32 };
    pub const InitError = LinearQ80.InitError;

    pub fn init(ctx: *const vulkan_ctx.Context) InitError!LinearGemmSplit {
        var pipeline = try Pipeline.init(ctx, q8_0.spv, 4, @sizeOf(PushConsts));
        errdefer pipeline.deinit(ctx);
        const sum_spv = &spirv.gated.linear_gemm_split_sum_spv;
        const sum = try Pipeline.init(ctx, sum_spv, 4, @sizeOf(PushConsts));
        return .{ .ctx = ctx, .pipeline = pipeline, .sum = sum, .quant = q8_0 };
    }

    pub fn deinit(self: *LinearGemmSplit) void {
        self.sum.deinit(self.ctx);
        self.pipeline.deinit(self.ctx);
    }

    /// Record the segments, a barrier, and the ordered sum. The caller binds a set of the
    /// `LinearGemm` layout whose binding 3 holds `out_planes` planes of `b * n` floats.
    pub fn recordInto(
        self: *LinearGemmSplit,
        cb: vk.CommandBuffer,
        desc_set: vk.DescriptorSet,
        b: u32,
        k: u32,
        n: u32,
    ) void {
        std.debug.assert(k % tile_k == 0);
        std.debug.assert(b >= 1);
        std.debug.assert(n >= 1);
        assertRowIndexBelow(b * out_planes, k, n);
        const wg_n: u32 = limits.gemmTileCount(n, tile_n);
        const wg_m: u32 = limits.gemmTileCount(b, tile_m);
        const wg_sum: u32 = limits.gemmTileCount(b * n, sum_lanes);
        std.debug.assert(wg_n <= max_workgroups_x);
        std.debug.assert(wg_m <= max_workgroups_x);
        std.debug.assert(wg_sum <= max_workgroups_x);

        const vkd = self.ctx.vkd;
        const pc: PushConsts = .{ .b = b, .k = k, .n = n };
        const desc_sets = [_]vk.DescriptorSet{desc_set};
        const stages: vk.ShaderStageFlags = .{ .compute_bit = true };
        for ([_]*const Pipeline{ &self.pipeline, &self.sum }, 0..) |pipe, pass| {
            vkd.cmdBindPipeline(cb, .compute, pipe.handle);
            vkd.cmdBindDescriptorSets(cb, .compute, pipe.pipeline_layout, 0, &desc_sets, null);
            vkd.cmdPushConstants(cb, pipe.pipeline_layout, stages, 0, @sizeOf(PushConsts), &pc);
            if (pass == 1) {
                vkd.cmdDispatch(cb, wg_sum, 1, 1);
                continue;
            }

            vkd.cmdDispatch(cb, wg_n, wg_m, segments);
            // The sum reads the planes that every segment workgroup writes.
            const mb = [_]vk.MemoryBarrier{.{
                .src_access_mask = .{ .shader_write_bit = true },
                .dst_access_mask = .{ .shader_read_bit = true },
            }};
            const stage: vk.PipelineStageFlags = .{ .compute_shader_bit = true };
            vkd.cmdPipelineBarrier(cb, stage, stage, .{}, &mb, null, null);
        }
    }

    /// One-shot split GEMM for the tests and the bench, through `matmulOneShot`. `out` holds
    /// `out_planes` planes of `b * out_features`, and plane 0 holds the result.
    pub fn runOneShot(
        self: *LinearGemmSplit,
        input: []const f32,
        weight_bytes: []const u8,
        b: usize,
        in_features: usize,
        out_features: usize,
        out: []f32,
    ) !void {
        std.debug.assert(out.len == out_planes * b * out_features);
        return matmulOneShot(self, input, weight_bytes, b, in_features, out_features, out);
    }

    /// Output (`row`, `col`) of the split form on the CPU, in the order of the two shaders. Each
    /// segment sums its k-tiles from +0.0 as `acc + a * (scale * q)`, one rounding for each op.
    /// Then the segments add in index order. `weight` is a Q8_0 image of rows of `k` values.
    pub fn orderedOutput(input: []const f32, weight: []const u8, k: u32, row: u32, col: u32) f32 {
        std.debug.assert(k % tile_k == 0);
        std.debug.assert(input.len >= (@as(usize, row) + 1) * k);
        const blocks: usize = k / tile_k;
        const block_bytes: usize = q80_block_bytes;
        const output = weight[col * blocks * block_bytes ..][0 .. blocks * block_bytes];
        const a = input[@as(usize, row) * k ..][0..k];
        const seg_tiles = (blocks + segments - 1) / segments;

        var sum: f32 = 0;
        for (0..segments) |s| {
            const first = @min(s * seg_tiles, blocks);
            const end = @min(first + seg_tiles, blocks);
            var acc: f32 = 0;
            for (first..end) |kt| {
                const block = output[kt * block_bytes ..][0..block_bytes];
                const scale_bits = std.mem.readInt(u16, block[0..2], .little);
                const scale: f32 = @floatCast(@as(f16, @bitCast(scale_bits)));
                for (0..tile_k) |kk| {
                    const q: i8 = @bitCast(block[2 + kk]);
                    const value = scale * @as(f32, @floatFromInt(q));
                    acc = acc + a[kt * tile_k + kk] * value;
                }
            }

            sum = if (s == 0) acc else sum + acc;
        }

        return sum;
    }
};

// -- helpers ----------------------------------------------------------------

/// The shader reads a 32-bit index as signed, so the last element of each of `rows` rows of the
/// input (width `k`) and of the output (width `n`) must stay below 2^31.
fn assertRowIndexBelow(rows: u32, k: u32, n: u32) void {
    std.debug.assert(@as(u64, rows) * k <= limits.max_kv_index_elems);
    std.debug.assert(@as(u64, rows) * n <= limits.max_kv_index_elems);
}

/// Record the grid of a reduce matvec over `groups` workgroups for each of `rows` rows on z. The
/// shaders read the same width through their GRID_X define.
fn recordReduceGrid(
    ctx: *const vulkan_ctx.Context,
    cb: vk.CommandBuffer,
    groups: u32,
    rows: u32,
) void {
    const grid = limits.reduceGrid(groups);
    // Vulkan guarantees the same minimum workgroup count on all three axes, so the x limit also
    // bounds y and the rows on z.
    std.debug.assert(grid.x <= max_workgroups_x);
    std.debug.assert(grid.y <= max_workgroups_x);
    std.debug.assert(rows >= 1);
    std.debug.assert(rows <= max_workgroups_x);
    ctx.vkd.cmdDispatch(cb, grid.x, grid.y, rows);
}

/// The shared `dispatchRows` of `LinearReduce` and `LinearSpan`, for tests and the bench.
/// `kernel` points at a kernel that exposes `.ctx`, `.oneshot`, `.buf_in`, `.buf_out`, and
/// `recordRows(cb, set, k, n, rows)`.
fn dispatchRowsStaged(
    kernel: anytype,
    weight: *const Q80Weight,
    input: []const f32,
    rows: u32,
    out: []f32,
) LinearQ80.DispatchError!void {
    if (rows == 0) return error.InputShapeMismatch;
    if (input.len != @as(usize, rows) * weight.in_features) return error.InputShapeMismatch;
    if (out.len < @as(usize, rows) * weight.out_features) return error.OutputShapeMismatch;

    // Stage the input and the whole output in host-visible memory.
    const in_bytes: vk.DeviceSize = @intCast(input.len * @sizeOf(f32));
    const out_bytes: vk.DeviceSize = @intCast(out.len * @sizeOf(f32));

    try kernel.buf_in.ensure(in_bytes);
    try kernel.buf_out.ensure(out_bytes);

    @memcpy(kernel.buf_in.sliceTyped(f32, input.len), input);
    const written = @as(usize, rows) * weight.out_features;
    @memcpy(kernel.buf_out.sliceTyped(f32, out.len)[written..], out[written..]);

    // Bind the input, the weight, and the output.
    const buf_infos = [_]vk.DescriptorBufferInfo{
        .{ .buffer = kernel.buf_in.buffer, .offset = 0, .range = in_bytes },
        weight.scales,
        weight.quants,
        .{ .buffer = kernel.buf_out.buffer, .offset = 0, .range = out_bytes },
    };
    updateStorageBindings(kernel.ctx, kernel.oneshot.desc_set, &buf_infos);

    // Record the dispatches.
    try kernel.ctx.vkd.resetCommandBuffer(kernel.oneshot.cmd_buffer, .{});
    const begin: vk.CommandBufferBeginInfo = .{ .flags = .{ .one_time_submit_bit = true } };
    try kernel.ctx.vkd.beginCommandBuffer(kernel.oneshot.cmd_buffer, &begin);
    const k = weight.in_features;
    const n = weight.out_features;
    kernel.recordRows(kernel.oneshot.cmd_buffer, kernel.oneshot.desc_set, k, n, rows);
    try kernel.ctx.vkd.endCommandBuffer(kernel.oneshot.cmd_buffer);

    // Submit, wait, and read the result back.
    const cmds = [_]vk.CommandBuffer{kernel.oneshot.cmd_buffer};
    const submits = [_]vk.SubmitInfo{
        .{ .command_buffer_count = 1, .p_command_buffers = &cmds },
    };
    try kernel.ctx.vkd.queueSubmit(kernel.ctx.queue, &submits, .null_handle);
    try kernel.ctx.vkd.queueWaitIdle(kernel.ctx.queue);

    @memcpy(out, kernel.buf_out.sliceTyped(f32, out.len));
}

/// The shared one-shot driver of `LinearBatch` and `LinearGemm`, for tests and the bench.
/// `kernel` points at a kernel that exposes `.ctx`, `.pipeline`, `.quant`, and `recordInto(cb,
/// set, b, k, n)`. The weight bytes are an image of the quant of the kernel, Q8_0 or Q2_0.
fn matmulOneShot(
    kernel: anytype,
    input: []const f32,
    weight_bytes: []const u8,
    b: usize,
    in_features: usize,
    out_features: usize,
    out: []f32,
) !void {
    std.debug.assert(input.len == b * in_features);
    // The split GEMM writes its segment planes after the output plane.
    std.debug.assert(out.len >= b * out_features);
    std.debug.assert(out.len % (b * out_features) == 0);

    // Build the weight of this call.
    const ctx = kernel.ctx;
    // A failed wait can leave the dispatch pending, so every object of the call goes only after a
    // drain. An empty buffer frees nothing.
    var w = switch (kernel.quant.dtype) {
        .q8_0 => try Q80Weight.init(ctx, weight_bytes, in_features, out_features),
        .q2_0 => try Q80Weight.initQ20(ctx, weight_bytes, in_features, out_features),
        else => unreachable, // The one-shot callers run the Q8_0 and Q2_0 forms alone.
    };
    defer if (drainStaging(ctx)) w.deinit();

    // Stage the input and size the output.
    const F = @sizeOf(f32);
    var buf_in: HostBuffer = .{ .ctx = ctx };
    var buf_out: HostBuffer = .{ .ctx = ctx };
    defer if (drainStaging(ctx)) {
        buf_out.deinit();
        buf_in.deinit();
    };

    try buf_in.ensure(@intCast(input.len * F));
    try buf_out.ensure(@intCast(out.len * F));
    @memcpy(buf_in.sliceTyped(f32, input.len), input);

    // Build a throwaway pool and set, and bind the four buffers.
    const pool_sizes = [_]vk.DescriptorPoolSize{
        .{ .type = .storage_buffer, .descriptor_count = 4 },
    };
    const pool_info: vk.DescriptorPoolCreateInfo = .{
        .max_sets = 1,
        .pool_size_count = 1,
        .p_pool_sizes = &pool_sizes,
    };
    const pool = try ctx.vkd.createDescriptorPool(ctx.device, &pool_info, null);
    defer if (drainStaging(ctx)) ctx.vkd.destroyDescriptorPool(ctx.device, pool, null);

    const layouts = [_]vk.DescriptorSetLayout{kernel.pipeline.set_layout};
    const ai: vk.DescriptorSetAllocateInfo = .{
        .descriptor_pool = pool,
        .descriptor_set_count = 1,
        .p_set_layouts = &layouts,
    };
    var set: vk.DescriptorSet = .null_handle;
    try ctx.vkd.allocateDescriptorSets(ctx.device, &ai, @ptrCast(&set));

    const infos = [_]vk.DescriptorBufferInfo{
        .{ .buffer = buf_in.buffer, .offset = 0, .range = buf_in.capacity },
        w.scales,
        w.quants,
        .{ .buffer = buf_out.buffer, .offset = 0, .range = buf_out.capacity },
    };
    updateStorageBindings(ctx, set, &infos);

    // Dispatch through `recordInto`, then read the result back.
    const Rec = struct {
        kernel: @TypeOf(kernel),
        set: vk.DescriptorSet,
        b: u32,
        k: u32,
        n: u32,

        pub fn record(r: @This(), cb: vk.CommandBuffer) Recorded {
            r.kernel.recordInto(cb, r.set, r.b, r.k, r.n);
            return .{};
        }
    };
    try submitOnce(
        ctx,
        .dispatch,
        Rec{
            .kernel = kernel,
            .set = set,
            .b = @intCast(b),
            .k = @intCast(in_features),
            .n = @intCast(out_features),
        },
    );
    @memcpy(out, buf_out.sliceTyped(f32, out.len));
}
