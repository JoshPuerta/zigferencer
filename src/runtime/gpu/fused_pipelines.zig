//! The kernels of a fused runner, each with its pipeline and its set layout.
//!
//! Holds. `Pipelines` builds and frees the matmul, norm, rope, elementwise, attention, and KV
//! narrowing kernels of one runner. It builds them in a fixed order, so the order of the pipeline
//! creation does not change between runs.
//!
//! Kernels. A kernel exists only where the family can record it: the Q4_0 kernels for a family
//! with Q4_0 weights, the GEMM by `fused_gemm`, and the narrowing at a narrow KV dtype. The
//! `OpResources` of the layer kernel set build the kernels of the ops that a family can lack, and
//! `Family.fusedGuard` refuses a shape past their shader arrays.
//!
//! Comptime. A build gate refuses non-Vulkan builds, and `optional` is comptime so that a family
//! without a kernel builds no code for it.

const build_options = @import("build_options");

const vulkan_ctx = @import("../../ops_vulkan/vulkan_ctx.zig");
const kernels = @import("../../ops_vulkan/kernels.zig");
const dtype = @import("../../core/dtype.zig");
const gpu_profile = @import("../../ops_vulkan/gpu_profile.zig");

comptime {
    if (!build_options.use_vulkan) {
        @compileError("runtime/gpu/fused_pipelines.zig was included in a non-vulkan build.");
    }
}

// -- types ------------------------------------------------------------------

/// Which optional kernels a family records.
pub const OptionalKernels = struct { q4: bool, gemm: bool };

/// The kernels of a runner, each with its pipeline and its set layout. Null: the family records no
/// such kernel, or the KV dtype needs no narrowing.
pub const Pipelines = struct {
    linear: kernels.LinearReduce,
    linear_batch: kernels.LinearBatch,
    linear_q4: ?kernels.LinearReduce,
    linear_batch_q4: ?kernels.LinearBatch,
    linear_gemm: ?kernels.LinearGemm,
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
        if (self.linear_gemm) |*k| {
            k.deinit();
        }

        if (self.linear_batch_q4) |*k| {
            k.deinit();
        }

        if (self.linear_q4) |*k| {
            k.deinit();
        }

        self.linear_batch.deinit();
        self.linear.deinit();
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

    /// Build the kernels. The two optional kernel sets follow `optional`, and the narrowing follows
    /// `kv_dtype`.
    pub fn init(
        ctx: *const vulkan_ctx.Context,
        kv_dtype: dtype.KvDtype,
        comptime optional: OptionalKernels,
    ) InitError!Pipelines {
        var p: Pipelines = undefined;

        // Build the matmul kernels.
        p.linear = try kernels.LinearReduce.init(ctx, .q8_0);
        errdefer p.linear.deinit();

        p.linear_batch = try kernels.LinearBatch.init(ctx, .q8_0);
        errdefer p.linear_batch.deinit();

        p.linear_q4 = if (optional.q4) try kernels.LinearReduce.init(ctx, .q4_0) else null;
        errdefer if (p.linear_q4) |*k| k.deinit();

        p.linear_batch_q4 = if (optional.q4) try kernels.LinearBatch.init(ctx, .q4_0) else null;
        errdefer if (p.linear_batch_q4) |*k| k.deinit();

        p.linear_gemm = if (optional.gemm) try kernels.LinearGemm.init(ctx, .q8_0) else null;
        errdefer if (p.linear_gemm) |*k| k.deinit();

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
