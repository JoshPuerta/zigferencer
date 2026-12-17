# Vulkan ops

This directory holds the GPU op backend. It has one Zig wrapper per compute shader and the buffer
helpers that move bytes to the device. The whole directory compiles only under `-Druntime=vulkan`. Values cross its edges: a `Tensor` or a
plain slice goes in, a caller-owned `[]f32` comes out, and no device handle escapes.

## Files

| File | Holds |
| --- | --- |
| `kernels.zig` | The table of contents of `kernels/`: it re-exports the names that callers outside `kernels/` use. |
| `kernels/spirv.zig` | The SPIR-V blob of each row of `vulkan_shaders` in `build.zig`, and `spv_names`, which joins the names of every blob file. |
| `kernels/spirv_q8.zig` | The blobs of the `q8_shaders` table of `build.zig`: the q8 input form. |
| `kernels/spirv_experts.zig` | The blobs of `shaders/table_experts.zig`: the expert kernels. |
| `kernels/spirv_gated.zig` | The blobs of `shaders/table_gated.zig`: the gated residual kernels. |
| `kernels/spirv_local.zig` | The test helper that finds a blob that reads a local array at a run-time index, because such a read can spill to scratch memory. |
| `kernels/pipeline.zig` | `Pipeline`, and the descriptor and command-buffer helpers. |
| `kernels/memory.zig` | `HostBuffer`, `DeviceBuffer`, `KvStore`, `VramArena`, and `HostArena`. |
| `kernels/submit.zig` | `OneShot`, `submitOnce`, the staging copies, and `walkStage`. |
| `kernels/weights.zig` | `Q80Weight`, `UploadStage`, and the repack of the GGUF blocks into planes and interleaved Q2_0 code words. |
| `kernels/elementwise.zig` | The adds, the output gate, the RMS norms, SwiGLU, `QwenQkNorm`, and `HadamardRotate`. |
| `kernels/rope.zig` | `Rope`, `RopeMulti`, and `RopeMultiBatch`. |
| `kernels/attention.zig` | The attention kernels, `SplitAttnKernels`, and `KvCommitF16`. |
| `kernels/linear.zig` | The Q8_0, Q4_0, Q2_0, and F32 linear kernels: `LinearReduce`, `LinearSpan`, `LinearBatch`, and `LinearGemm`, with a `Quant` entry for each quant. |
| `kernels/planes.zig` | `PlaneForm` and `PlaneWeight`: the split of IQ2_XXS, IQ4_NL, and Q6_K blocks into planes at upload. |
| `kernels/linear_head.zig` | `LinearHead`: the Q6_K head over the planes of `kernels/planes.zig`, with the softcap. |
| `kernels/linear_group.zig` | `LinearGroup`: the grouped expert linears of a step over the group slots of `kernels/moe.zig`: Q2_0, IQ4_NL, IQ2_XXS, and IQ2_XXS with SiTU, and the frame forms of Q4_K, Q5_K, and Q6_K. A frame quant finds each expert through the frame table of its layer. |
| `kernels/moe.zig` | `MoeTopK` and `MoeGroups`: the router top k of each row, and the pairs of a step sorted by expert. |
| `kernels/inkling.zig` | The Inkling-2 row kernels: `InklingMix`, `InklingGate`, `InklingControl`, `InklingPrep`, `InklingConvRes`, and `MoeSumConv`, and the `StepRowRecord` table of the rows of a step. |
| `kernels/inkling_attn.zig` | `InklingAttention`: the split pass and the merge pass of the attention with a relative bias and a sink, with the checks of every index the shaders form. |
| `kernels/gated_residual.zig` | The gated residual of Qwen4: `GatedResidualRank`, `GatedResidualMix`, and `GatedResidualEpilogue`. |
| `kernels/engram.zig` | `EngramGate`: the norms, the gated values, the short convolution, and the add into the streams of a Qwen4 engram layer, after its key and value linears. |
| `kernels/indexer.zig` | The indexer of the Qwen4 sparse attention: `IndexNorm` and the radix selection `IndexSelect`. |
| `kernels/gdn.zig` | `GdnDecode` and `GdnChunkParallel`. |
| `kernels/memory_roof.zig` | `MemoryRoof`: the copy and read runs of the device memory roof. |
| `kernels/pipeline_stats.zig` | The statistics and the internal representations of a compute pipeline, such as the ISA text. |
| `vulkan_ctx.zig` | `Context`, the owning handle of the Vulkan device. |
| `vulkan_loader_library.zig` | `open`, which opens the Vulkan loader at run time and returns its `vkGetInstanceProcAddr`. |
| `vulkan_runner.zig` | `Runner`, the `Context` and the per-op kernel bundle of the benches and the GPU tests. |
| `gpu_profile.zig` | `GpuProfile`, the timestamps of one command buffer. |
| `dispatch_list.zig` | `DispatchList`, the command lists and the device loader of a trace build. |
| [`shaders/`](./shaders/README.md) | The GLSL compute sources. |

## How the pieces fit

The fused runners of `runtime/` drive the kernel structs directly. The benches and the GPU tests
drive them through a `Runner`. Both sit on a `Context`.

| Value | File | Holds | Made by | Read by |
| --- | --- | --- | --- | --- |
| `Context` | `vulkan_ctx` | The device, the queue, the command pool, and the staging buffer | `vulkan_runner`, `cli/boot/boot_resources` | Every kernel |
| `Runner` | `vulkan_runner` | A `Context` and the per-op kernel structs | The benches and the GPU tests | The same callers |
| `Pipeline` | `kernels/pipeline.zig` | The shader module, the set layout, the pipeline layout, and the handle | Each kernel `init` | The same kernel |
| Kernel struct | `kernels/` | A `Pipeline` and a `record` or `run` method, such as `LinearQ80` or `Attention` | `Runner`, the fused runners | `runtime/gpu/attn_record`, the fused runners, the benches |
| `KvStore` | `kernels/memory.zig` | The device KV regions, one per layer and tensor | `FusedRunner` | The same runner |
| `VramArena` | `kernels/memory.zig` | Aligned views of a few device allocations for the weights | `FusedRunner` | The same runner |
| `HostArena` | `kernels/memory.zig` | Aligned views of a few mapped host-visible allocations for the host frames | `runtime/gpu/frame_store` | The same store |

The fused path records a whole token into one command buffer instead.

```
  FusedRunner(Family)                           (runtime/)
      |  KvStore + VramArena bind the weights and the KV
      |  attn_record walks an attn_split.AttnPlan through kernels.AttnKernels
      v
  kernel structs record cmdBindPipeline + cmdDispatch into the DecodeRing buffer
      v
  one submit per token, with the fence of the DecodeRing
```

`KvStore` puts the KV regions of `core/kv_index.zig` in device allocations. `VramArena` hands out
aligned views and never frees one. A plan from a dry run of the upload sizes each allocation to its
views. A one-shot submit, such as an upload or a slot fill, goes through `submitOnce` on the staging
command buffer of the `Context`.

## Rules

- **No path here tracks a submission.** Every path in this directory submits with a null fence and
  blocks on `queueWaitIdle`. The decode ring in `runtime/gpu/decode_ring.zig` waits on a fence of its
  own.
- **A shader header owns its kernel.** The header of each shader holds the math, the schedule, the
  memory table, and the bindings. A wrapper states what the host must supply: a precondition or a
  tolerance.
- **Build guard.** `kernels.zig` and `dispatch_list.zig` raise
  `@compileError` when `build_options.use_vulkan` is false. The files of `kernels/` load only
  through `kernels.zig`. The backend is unreachable outside `-Druntime=vulkan`.
- **The split length bounds the resident attention kernels.** `Attention`, `AttentionMultiStream`,
  and `AttentionBatch` hold every score of a row in shared memory of `limits.attn_split_len`
  positions. A decode row or a prefill row past that length runs the split pass and the merge pass
  of `AttentionSplit`. A prefill chunk runs its resident prefix as one `AttentionBatch` dispatch,
  and `AttentionBatch.recordInto` asserts that the prefix ends at or before the split length.
- **One attention kernel set per build.** `AttnKernels` is the set that `-Dattn-kernel` selects.
  `SplitAttnKernels` is the only one. A kernel set has the method set `recordResident`,
  `recordResidentRun`, `recordSplit`, `recordMerge`, `recordBarrier`, and `recordMark`, and it
  declares its summation order class and its tolerance. The fused and hybrid runners record each attention layer
  through `runtime/gpu/attn_record.zig`, which walks an `attn_split.AttnPlan`. A new kernel is one
  kernel set struct and one entry in the build enum.
- **A kernel needs a stable `Context` address.** Every kernel captures `*const Context` at `init`.
  `vulkan_runner.Runner.init` heap-allocates the bundle, so `&self.ctx` holds for the life
  of the kernels. Never hand a kernel a `Context` that lives on a stack or that a function returns
  by value.
- **Kernels own pipelines, not data.** A kernel struct owns its `Pipeline`, its `OneShot`, and its
  grow-on-demand staging buffers. Activations and weights cross the edge as slices and `Tensor`
  values the caller keeps.
- **Declared tolerance, never a guessed one.** `VecAdd`, `ResidualAdd`, `LinearQ80`,
  `KvCommitF16`, `HadamardRotate`, `InklingConvRes`, `MoeSumConv`, `MoeGroups`, and the raw q8
  gate-up of `LinearGroup` declare `.bit_exact`. The rest declare a measured `.relative` value that
  the kernel tests and `gpu-selftest` check. `QwenQkNorm` is the one kernel struct with no `requires`, and
  the token-hash gates cover it.
- **`Pipeline.init` asserts its inputs.** The SPIR-V length must be a multiple of four. The binding
  count must be at least one. The push-constant size must be a multiple of four and at least four. A
  misaligned blob returns `error.SpirVMisaligned`.
