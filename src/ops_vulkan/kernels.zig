//! Compute-kernel wrappers for the Vulkan op backend, one struct per shader. This file is the
//! table of contents: it re-exports the names of `kernels/` that callers outside it use.
//!
//! Ownership. Each wrapper owns its shader module, descriptor set layout, pipeline layout, and
//! compute pipeline, but not the buffers. A caller hands it data, and the wrapper records the
//! dispatch. Each kernel struct declares its own `requires`, because the variants span more than
//! one tolerance class.
//!
//! Shader headers. The header of each file in `shaders/` owns the math, the schedule, the memory
//! table, and the bindings of its kernel. A wrapper here states what the host must supply: a
//! precondition or a tolerance. `Pipeline` pins every pipeline to a subgroup size of 32.
//!
//! Two paths. The per-op set of the Runner serves the benches and the GPU tests. It uses
//! host-visible coherent memory, one descriptor set per kernel, and queue-wait-idle as the only
//! synchronization. The fused runners hold device-local weights,
//! pre-bound descriptor sets, and one submit per token, and they call the record-only forms. The
//! driver holds a descriptor update until the next submit of a command buffer that reads the set.

const build_options = @import("build_options");
const spirv = @import("kernels/spirv.zig");
const pipeline = @import("kernels/pipeline.zig");
const memory = @import("kernels/memory.zig");
const submit = @import("kernels/submit.zig");
const weights = @import("kernels/weights.zig");
const elementwise = @import("kernels/elementwise.zig");
const rope = @import("kernels/rope.zig");
const attention = @import("kernels/attention.zig");
const linear = @import("kernels/linear.zig");
const gdn = @import("kernels/gdn.zig");
const inkling = @import("kernels/inkling.zig");
const moe = @import("kernels/moe.zig");
const planes = @import("kernels/planes.zig");
const linear_group = @import("kernels/linear_group.zig");
const linear_head = @import("kernels/linear_head.zig");
const inkling_attn = @import("kernels/inkling_attn.zig");
const memory_roof = @import("kernels/memory_roof.zig");
const pipeline_stats_mod = @import("kernels/pipeline_stats.zig");
const gated_residual_mod = @import("kernels/gated_residual.zig");
const engram_mod = @import("kernels/engram.zig");
const indexer_mod = @import("kernels/indexer.zig");

comptime {
    if (!build_options.use_vulkan) {
        @compileError("ops_vulkan/kernels.zig was included in a non-vulkan build. " ++
            "Either build with -Druntime=vulkan, " ++
            "or fix the caller to gate on build_options.use_vulkan.");
    }
}

// -- api --------------------------------------------------------------------

// The shader blobs and their names.
pub const spv_names = spirv.spv_names;
pub const SpvName = spirv.SpvName;
pub const spirv_experts = spirv.experts;
pub const spirv_gated = spirv.gated;
pub const gdn_decode_spv: []align(@alignOf(u32)) const u8 = &spirv.gdn_decode_spv;
pub const study_q2_down_spvs = spirv.study_q2_down_spvs;
pub const moe_groups_spv: []align(@alignOf(u32)) const u8 = &spirv.moe_groups_spv;
pub const study_kq_spvs = spirv.study_kq_spvs;
pub const study_gdn_spvs = spirv.study_gdn_spvs;
pub const study_e0 = spirv.study_e0;
pub const study_index = spirv.study_index;

// The pipeline chain and the descriptor helpers.
pub const Pipeline = pipeline.Pipeline;
pub const createStorageBufferLayout = pipeline.createStorageBufferLayout;
pub const allocateOnePrimaryCmdBuffer = pipeline.allocateOnePrimaryCmdBuffer;
pub const updateStorageBindings = pipeline.updateStorageBindings;
pub const createSingleSetPool = pipeline.createSingleSetPool;
pub const allocateOneSet = pipeline.allocateOneSet;

// The host buffers, the device buffers, the KV store, the VRAM arena, and the host arena.
pub const HostBuffer = memory.HostBuffer;
pub const DeviceBuffer = memory.DeviceBuffer;
pub const KvStore = memory.KvStore;
pub const GroupKeyStore = memory.GroupKeyStore;
pub const VramArena = memory.VramArena;
pub const HostArena = memory.HostArena;
pub const hostBufferCount = memory.hostBufferCount;

// The one-shot submits and the staged swaps.
pub const OneShot = submit.OneShot;
pub const Copy = submit.Copy;
pub const SubmitPhase = submit.SubmitPhase;
pub const SubmitLabel = submit.SubmitLabel;
pub const Recorded = submit.Recorded;
pub const SubmitError = submit.SubmitError;
pub const CopyRecorder = submit.CopyRecorder;
pub const SwapSplit = submit.SwapSplit;
pub const StageSide = submit.StageSide;
pub const stagingSubmitCount = submit.stagingSubmitCount;
pub const stagingWaitCheck = submit.stagingWaitCheck;
pub const drainStaging = submit.drainStaging;
pub const submitOnce = submit.submitOnce;
pub const runStagingCopies = submit.runStagingCopies;
pub const walkStage = submit.walkStage;

// The resident weights and their upload.
pub const q4_0_block_bytes = weights.q4_0_block_bytes;
pub const q2_0_block_bytes = weights.q2_0_block_bytes;
pub const q2_0_block_elems = weights.q2_0_block_elems;
pub const q8_0_block_elems = weights.q8_0_block_elems;
pub const q8_0_block_bytes = weights.q8_0_block_bytes;
pub const Q80Weight = weights.Q80Weight;
pub const UploadStage = weights.UploadStage;
pub const splitQ20 = weights.splitQ20;

// The element-wise and per-row kernels.
pub const VecAdd = elementwise.VecAdd;
pub const ResidualAdd = elementwise.ResidualAdd;
pub const SigmoidGate = elementwise.SigmoidGate;
pub const Rmsnorm = elementwise.Rmsnorm;
pub const Swiglu = elementwise.Swiglu;
pub const RmsnormBatch = elementwise.RmsnormBatch;
pub const QwenQkNorm = elementwise.QwenQkNorm;
pub const NextnPair = elementwise.NextnPair;
pub const HadamardRotate = elementwise.HadamardRotate;
pub const hadamardRotateOneShot = elementwise.hadamardRotateOneShot;

// The rotary position kernels.
pub const Rope = rope.Rope;
pub const RopeMulti = rope.RopeMulti;
pub const RopeMultiBatch = rope.RopeMultiBatch;

// The attention kernels, the attention kernel set, and the KV commit.
pub const Attention = attention.Attention;
pub const AttentionSplit = attention.AttentionSplit;
pub const AttentionSelect = attention.AttentionSelect;
pub const AttnOrderClass = attention.AttnOrderClass;
pub const AttnShape = attention.AttnShape;
pub const SplitAttnKernels = attention.SplitAttnKernels;
pub const AttnKernels = attention.AttnKernels;
pub const AttentionBatch = attention.AttentionBatch;
pub const AttentionMultiStream = attention.AttentionMultiStream;
pub const KvCommitF16 = attention.KvCommitF16;
pub const kvCommitF16OneShot = attention.kvCommitF16OneShot;

// The linear kernels.
pub const LinearQ80 = linear.LinearQ80;
pub const LinearReduce = linear.LinearReduce;
pub const LinearSpan = linear.LinearSpan;
pub const LinearQ80Subgroup = linear.LinearQ80Subgroup;
pub const LinearBatch = linear.LinearBatch;
pub const LinearGemm = linear.LinearGemm;
pub const LinearGemmSplit = linear.LinearGemmSplit;

// The MoE kernels: the router top k, the expert groups, and the grouped expert linears over
// their plane weights.
pub const MoeTopK = moe.MoeTopK;
pub const MoeGroups = moe.MoeGroups;
pub const LinearGroup = linear_group.LinearGroup;
pub const checkGroupArrays = linear_group.checkGroupArrays;
pub const PlaneWeight = planes.PlaneWeight;
pub const PlaneForm = planes.PlaneForm;
pub const planes_max = planes.planes_max;
pub const splitPlanes = planes.splitPlanes;

// The Gated DeltaNet kernels.
pub const GdnHeadOrder = gdn.GdnHeadOrder;
pub const GdnDecode = gdn.GdnDecode;
pub const GdnChunkParallel = gdn.GdnChunkParallel;

// The row kernels of Inkling-2.
pub const StepRowRecord = inkling.StepRowRecord;
pub const InklingStage = inkling.Stage;
pub const InklingMix = inkling.InklingMix;
pub const InklingGate = inkling.InklingGate;
pub const InklingControl = inkling.InklingControl;
pub const InklingPrep = inkling.InklingPrep;
pub const InklingConvRes = inkling.InklingConvRes;
pub const MoeSumConv = inkling.MoeSumConv;
pub const LinearHead = linear_head.LinearHead;
pub const inklingConvScale = inkling.convScale;
pub const checkInklingStateRecords = inkling.checkStateRecords;
pub const checkInklingPrepRecords = inkling.checkPrepRecords;
pub const checkInklingPrepQrShared = inkling.checkPrepQrShared;
pub const InklingAttention = inkling_attn.InklingAttention;
pub const checkInklingAttention = inkling_attn.check;
pub const guardInklingHeads = inkling_attn.guardHeads;

// The gated residual kernels and the engram gate of the Qwen4 family, by file.
pub const gated_residual = gated_residual_mod;
pub const engram = engram_mod;

// The indexer kernels of the Qwen4 sparse attention.
pub const indexer = indexer_mod;

// The device timestamps, the memory roof probe, and the pipeline statistics.
pub const GpuProfile = @import("gpu_profile.zig").GpuProfile;
pub const MemoryRoof = memory_roof.MemoryRoof;
pub const pipeline_stats = pipeline_stats_mod;

// -- tests ------------------------------------------------------------------

test {
    _ = spirv;
    _ = pipeline;
    _ = memory;
    _ = submit;
    _ = weights;
    _ = elementwise;
    _ = moe;
    _ = planes;
    _ = linear_group;
    _ = linear_head;
    _ = rope;
    _ = attention;
    _ = linear;
    _ = gdn;
    _ = inkling;
    _ = inkling_attn;
    _ = memory_roof;
    _ = pipeline_stats_mod;
    _ = spirv_experts;
    _ = spirv_gated;
    _ = gated_residual_mod;
    _ = engram_mod;
    _ = indexer_mod;
}
