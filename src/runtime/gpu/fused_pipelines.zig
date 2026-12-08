//! The kernels of a fused runner, each with its pipeline and its set layout.
//!
//! Holds. `Pipelines` builds and frees the matmul, norm, rope, elementwise, attention, and KV
//! narrowing kernels of one runner. It builds them in a fixed order, so the order of the pipeline
//! creation does not change between runs.
//!
//! Kernels. A kernel exists only where the family can record it: the matmul kernels of each quant
//! in `fused_quants`, the GEMM by `fused_gemm`, and the narrowing at a narrow KV dtype. The
//! `OpResources` of the layer kernel set build the kernels of the ops that a family can lack, and
//! `Family.fusedGuard` refuses a shape past their shader arrays.
//!
//! Matmul. `MatmulKernels` holds the matvec (the reduce kernel or the span kernel), the batch, and
//! the GEMM kernel of one quant, and the `Forms` that `matmulKernel` reads. Every linear pipeline
//! binds the same four storage buffers, so one set serves each kernel of each quant.
//!
//! Comptime. A build gate refuses non-Vulkan builds, and the quants are comptime so that a family
//! without a quant builds no code for it.

const std = @import("std");
const build_options = @import("build_options");
const vk = @import("vulkan");

const vulkan_ctx = @import("../../ops_vulkan/vulkan_ctx.zig");
const kernels = @import("../../ops_vulkan/kernels.zig");
const dtype = @import("../../core/dtype.zig");
const limits = @import("../../core/limits.zig");
const gpu_profile = @import("../../ops_vulkan/gpu_profile.zig");
const layer_kernels = @import("../layer_kernels.zig");
const matmul_kernel = @import("matmul_kernel.zig");

const WeightQuant = layer_kernels.WeightQuant;
const assert = std.debug.assert;

comptime {
    if (!build_options.use_vulkan) {
        @compileError("runtime/gpu/fused_pipelines.zig was included in a non-vulkan build.");
    }
}

// -- types ------------------------------------------------------------------

/// The matmul kernels of one quant, and what they record on the device of the runner.
pub const MatmulKernels = struct {
    /// Null: the quant takes the span matvec.
    reduce: ?kernels.LinearReduce,
    /// Null: the quant takes the reduce kernel.
    span: ?kernels.LinearSpan,
    /// Null: the quant has no batch form, so its reduce kernel takes every row of a step.
    batch: ?kernels.LinearBatch,
    /// Null: the family records no GEMM, or the quant has no GEMM form.
    gemm: ?kernels.LinearGemm,
    forms: Forms,

    pub const Forms = matmul_kernel.Forms;

    /// The kernels of `quant` with `forms`.
    pub fn init(
        ctx: *const vulkan_ctx.Context,
        quant: WeightQuant,
        forms: Forms,
    ) kernels.LinearReduce.InitError!MatmulKernels {
        const Reduce = kernels.LinearReduce.Quant;
        const Span = kernels.LinearSpan.Quant;
        const Batch = kernels.LinearBatch.Quant;
        const Gemm = kernels.LinearGemm.Quant;
        const Sources = struct {
            reduce: ?Reduce = null,
            span: ?Span = null,
            batch: ?Batch,
            gemm: ?Gemm,
        };
        const sources: Sources = switch (quant) {
            .q8_0 => .{ .reduce = .q8_0, .batch = Batch.q8_0, .gemm = Gemm.q8_0 },
            .q4_0 => .{ .reduce = .q4_0, .batch = Batch.q4_0, .gemm = null },
            .q2_0 => .{ .span = Span.q2_0, .batch = Batch.q2_0, .gemm = Gemm.q2_0 },
            .f32 => .{ .reduce = Reduce.f32, .batch = null, .gemm = null },
        };
        // A quant holds one matvec, and its forms name it. A quant with no GEMM form has no GEMM
        // in its forms, and a quant with no batch form takes the reduce kernel for every row.
        assert((sources.reduce == null) != (sources.span == null));
        assert(forms.span == (sources.span != null));
        if (forms.gemm) assert(sources.gemm != null);
        if (sources.batch == null) assert(forms.reduce_rows_max >= limits.step_rows_max);
        if (sources.batch == null) assert(sources.reduce.?.rows_on_z);

        var reduce: ?kernels.LinearReduce = null;
        if (sources.reduce) |r| {
            reduce = try kernels.LinearReduce.init(ctx, r);
        }
        errdefer if (reduce) |*r| r.deinit();

        var span: ?kernels.LinearSpan = null;
        if (sources.span) |sp| {
            span = try kernels.LinearSpan.init(ctx, sp);
        }
        errdefer if (span) |*sp| sp.deinit();

        var batch: ?kernels.LinearBatch = null;
        if (sources.batch) |b| {
            batch = try kernels.LinearBatch.init(ctx, b);
        }
        errdefer if (batch) |*b| b.deinit();

        var gemm: ?kernels.LinearGemm = null;
        if (forms.gemm) {
            gemm = try kernels.LinearGemm.init(ctx, sources.gemm.?);
        }
        return .{
            .reduce = reduce,
            .span = span,
            .batch = batch,
            .gemm = gemm,
            .forms = forms,
        };
    }

    /// The set layout of the matvec of the quant, which every linear pipeline shares.
    pub fn setLayout(self: *const MatmulKernels) vk.DescriptorSetLayout {
        if (self.reduce) |*r| return r.pipeline.set_layout;
        return self.span.?.setLayout();
    }

    pub fn deinit(self: *MatmulKernels) void {
        if (self.gemm) |*k| {
            k.deinit();
        }

        if (self.batch) |*k| {
            k.deinit();
        }

        if (self.span) |*k| {
            k.deinit();
        }

        if (self.reduce) |*k| {
            k.deinit();
        }
    }
};

/// The kernels of a runner, each with its pipeline and its set layout. Null: the family records no
/// such kernel, or the KV dtype needs no narrowing.
pub const Pipelines = struct {
    /// The matmul kernels of each quant. Null: the family reads no such quant.
    linear: std.EnumArray(WeightQuant, ?MatmulKernels),
    rmsnorm: kernels.Rmsnorm,
    rmsnorm_batch: kernels.RmsnormBatch,
    rope: kernels.RopeMulti,
    rope_batch: kernels.RopeMultiBatch,
    swiglu: kernels.Swiglu,
    residual: kernels.ResidualAdd,
    attention: kernels.Attention,
    attention_batch: kernels.AttentionBatch,
    attention_multi: kernels.AttentionMultiStream,
    attention_split: kernels.AttentionSplit,
    kv_commit: ?kernels.KvCommitF16,

    /// Free every kernel, in reverse construction order.
    pub fn deinit(self: *Pipelines) void {
        if (self.kv_commit) |*k| {
            k.deinit();
        }

        self.attention_split.deinit();
        self.attention_multi.deinit();
        self.attention_batch.deinit();
        self.attention.deinit();
        self.residual.deinit();
        self.swiglu.deinit();
        self.rope_batch.deinit();
        self.rope.deinit();
        self.rmsnorm_batch.deinit();
        self.rmsnorm.deinit();
        deinitLinear(&self.linear);
    }

    /// The matmul kernels to build: the quants that the weights of a runner hold, out of the
    /// quants of its family.
    pub const Linear = struct {
        family_quants: []const WeightQuant,
        /// The quants of the next-token block of the family.
        block_quants: []const WeightQuant = &.{},
        /// At least one quant, and no quant outside `family_quants` and `block_quants`.
        used: std.EnumSet(WeightQuant),
        /// True when the family records the GEMM form.
        gemm: bool,
        /// The most rows of one step that take one reduce dispatch per row.
        row_matvec_max: u32,
    };

    /// The set layout that every linear pipeline shares: the layout of the first matvec.
    pub fn linearSetLayout(self: *const Pipelines) vk.DescriptorSetLayout {
        for (&self.linear.values) |*entry| {
            if (entry.*) |*m| return m.setLayout();
        }

        unreachable; // `init` builds the kernels of at least one quant.
    }

    /// The attention kernel set over the attention pipelines. It marks its passes in `prof`, and
    /// the bind pass, which records nothing, passes null.
    pub fn attnKernels(self: *Pipelines, prof: ?*gpu_profile.GpuProfile) kernels.AttnKernels {
        return .{
            .single = &self.attention,
            .multi = &self.attention_multi,
            .passes = &self.attention_split,
            .batch = &self.attention_batch,
            .prof = prof,
        };
    }

    pub const InitError = kernels.LinearReduce.InitError || kernels.Attention.InitError ||
        kernels.KvCommitF16.InitError;

    /// Build the kernels. The matmul kernels follow `linear`: one set for each quant that a
    /// weight of the runner holds. The narrowing follows `kv_dtype`.
    pub fn init(
        ctx: *const vulkan_ctx.Context,
        kv_dtype: dtype.KvDtype,
        linear: Linear,
    ) InitError!Pipelines {
        assert(linear.used.count() >= 1);
        var p: Pipelines = undefined;

        // Build the matmul kernels of each used quant, in the order of the enum.
        p.linear = .initFill(null);
        errdefer deinitLinear(&p.linear);

        for (std.enums.values(WeightQuant)) |quant| {
            if (!linear.used.contains(quant)) continue;

            // The weight check of the runner accepts a quant of the family only.
            const trunk = std.mem.indexOfScalar(WeightQuant, linear.family_quants, quant);
            const block = std.mem.indexOfScalar(WeightQuant, linear.block_quants, quant);
            assert(trunk != null or block != null);
            const forms = matmul_kernel.quantForms(quant, linear.row_matvec_max, linear.gemm);
            p.linear.set(quant, try MatmulKernels.init(ctx, quant, forms));
        }

        // Build the norm, rope, and elementwise kernels.
        p.rmsnorm = try kernels.Rmsnorm.init(ctx);
        errdefer p.rmsnorm.deinit();

        p.rmsnorm_batch = try kernels.RmsnormBatch.init(ctx);
        errdefer p.rmsnorm_batch.deinit();

        p.rope = try kernels.RopeMulti.init(ctx);
        errdefer p.rope.deinit();

        p.rope_batch = try kernels.RopeMultiBatch.init(ctx);
        errdefer p.rope_batch.deinit();

        p.swiglu = try kernels.Swiglu.init(ctx);
        errdefer p.swiglu.deinit();

        p.residual = try kernels.ResidualAdd.init(ctx);
        errdefer p.residual.deinit();

        // Build the four attention kernels, which read the KV regions at the storage element.
        p.attention = try kernels.Attention.initKv(ctx, kv_dtype);
        errdefer p.attention.deinit();

        p.attention_batch = try kernels.AttentionBatch.initKv(ctx, kv_dtype);
        errdefer p.attention_batch.deinit();

        p.attention_multi = try kernels.AttentionMultiStream.initKv(ctx, kv_dtype);
        errdefer p.attention_multi.deinit();

        p.attention_split = try kernels.AttentionSplit.initKv(ctx, kv_dtype);
        errdefer p.attention_split.deinit();

        // Build the narrowing of a narrow KV dtype.
        p.kv_commit = if (kv_dtype != .f32) try kernels.KvCommitF16.init(ctx) else null;
        return p;
    }
};

// -- helpers ----------------------------------------------------------------

/// Free the matmul kernels of each quant, in reverse enum order.
fn deinitLinear(linear: *std.EnumArray(WeightQuant, ?MatmulKernels)) void {
    var i = linear.values.len;
    while (i > 0) {
        i -= 1;
        if (linear.values[i]) |*m| {
            m.deinit();
        }

        linear.values[i] = null;
    }
}
