# Zigferencer Architecture

**Contents**

1. [Overview: From a Prompt to Text](#1-overview-from-a-prompt-to-text)
2. [Design Philosophy and Code Layout](#2-design-philosophy-and-code-layout)
3. [Build Configuration and Compile-Time Specialization](#3-build-configuration-and-compile-time-specialization)
4. [The Forward Pass: Models, Kernels, and Placements](#4-the-forward-pass-models-kernels-and-placements)
5. [CPU Execution and Threading](#5-cpu-execution-and-threading)
6. [Memory Architecture, Expert Frames, and Boot Planning](#6-memory-architecture-expert-frames-and-boot-planning)
7. [Multi-Session Serving, Reasoning, and Tool Calls](#7-multi-session-serving-reasoning-and-tool-calls)
8. [Correctness, Determinism, and Verification](#8-correctness-determinism-and-verification)
9. [What Goes Where](#9-what-goes-where)
10. [Operating Notes](#10-operating-notes)
11. [Appendix: Glossary](#appendix-glossary)

---

## 1. Overview: From a Prompt to Text

Every text-generating command in Zigferencer drives the same pipeline: map the GGUF weights, encode prompt text into token IDs, prefill the prompt in chunks, and decode one token at a time until an end token or budget limit stops generation.

```text
   GGUF model file(s)                        Prompt text
          │                                       │
          v                                       v
   ┌──────────────┐                        ┌──────────────┐
   │    Loader    │                        │  Tokenizer   │
   │ (mmap+parse) │                        │  (byte BPE)  │
   └──────┬───────┘                        └──────┬───────┘
          │ weights, ModelCard                    │ token IDs
          └───────────────────┬───────────────────┘
                              v
   ┌────────────────────────────────────────────────────────┐
   │                        Runner                          │
   │  1. Prefill: process the prompt in chunks              │
   │  2. Decode:  step > logits > sample > feed token back  │
   └──────────────────────────┬─────────────────────────────┘
                              │ generated token IDs
                              v
                        Detokenizer ──> Output text
```

Generation has two regimes:

- **Prefill** processes all tokens of the prompt together. Many rows multiply against the same weight matrix at once, so prefill reuses each weight load across the chunk and is mostly compute-bound.
- **Decode** generates one new token per active conversation per step. Each step reads gigabytes of weights and does two floating-point operations per weight, so memory bandwidth limits decode.

To avoid recomputing earlier positions on every decode step, full-attention layers append keys and values to a **KV cache** (or sliding-window ring), while linear-attention and convolutional mixers update fixed-size recurrent state buffers.

### One Engine, Two Execution Modes

Three user commands drive the same runners:

| Aspect | `run` | `serve` and `serve-openai` |
| --- | --- | --- |
| **Purpose** | Single-prompt generation that exits when done. Acts as the deterministic baseline for correctness gates and benchmarks. | Long-lived server that loads a model once and multiplexes concurrent conversations. |
| **Conversations** | 1 session. | Up to `--max-sessions` concurrent sessions, retaining KV state across turns on `serve` and reusing shared prefixes via the prefix cache. |
| **Batching** | 1 row per decode step (or small verify batches during speculative draft rounds). | **Continuous batching:** combines active decode rows and a waiting prompt's prefill chunk into a single `stepBatch` forward pass. |
| **Sampling** | Greedy (`argmax`), giving deterministic output across runs. | Per-session seeded sampling: temperature, top-k, top-p, min-p, presence and repetition penalties, and thinking budgets. `serve-openai` adds stop strings. |
| **Transport** | Standard output (`stdout`). | `serve`: versioned binary frames (v4) over ZMTP 3.1 (ZeroMQ `DEALER`-compatible). `serve-openai`: HTTP JSON and SSE matching `/v1/chat/completions`, including reasoning fields and `tools` / `tool_calls`. |

---

## 2. Design Philosophy and Code Layout

### Control vs. Datapath

Zigferencer separates stateless computation from stateful orchestration, a split borrowed from hardware design:

- **Datapath modules** implement pure transformations: bytes into parsed GGUF records, input activations into output activations, or host resource numbers into memory plans. They own no long-lived state and perform no I/O, so a test calls them directly. Datapath code lives in `src/ops/`, `src/ops_vulkan/shaders/`, `src/io/gguf/parser.zig`, `src/resolve/`, and most of `src/core/`.
- **Control modules** own mutable state and sequence calls to the datapath: KV slabs, recurrent states, expert frame tables, GPU command buffers, thread pools, and active sessions. Control lives in `src/runtime/` and `src/serve/`.

Two process-wide services in `src/core/` hold state on purpose: the log filter (`core/utils/log.zig`) and the span recorder (`core/span.zig`).

### Layered Dependency Graph

Module imports follow a strict downward hierarchy enforced mechanically by `tests/tidy_test.zig` during `zig build test`:

```mermaid
graph BT
    os["os/"]
    core["core/"]
    io["io/"]
    ops["ops/"]
    ops_vulkan["ops_vulkan/"]
    runtime["runtime/"]
    resolve["resolve/"]
    serve["serve/"]
    cli["cli/"]
    dev["dev/"]
    main["main.zig"]
    os --> core
    io -.->|"vocab.zig reads GGUF parser"| core
    os --> io
    core --> io
    core --> ops
    os --> ops_vulkan
    core --> ops_vulkan
    ops --> ops_vulkan
    os --> runtime
    core --> runtime
    io --> runtime
    ops --> runtime
    ops_vulkan --> runtime
    core --> resolve
    io --> resolve
    runtime --> resolve
    os --> serve
    core --> serve
    runtime --> serve
    os --> cli
    core --> cli
    io --> cli
    ops --> cli
    ops_vulkan --> cli
    runtime --> cli
    resolve --> cli
    serve --> cli
    os --> main
    core --> main
    io --> main
    ops --> main
    ops_vulkan --> main
    runtime --> main
    resolve --> main
    serve --> main
    cli --> main
```

Run `make deps ARGS=dirs` to inspect the live import graph with edge counts, or `make deps ARGS=cycles` to audit directory and file cycles.

Rules to keep subsystems decoupled:

1. Downward layer order: imports only reach the same directory or a lower one in `os/ -> core/ -> io/ -> ops/ -> ops_vulkan/ -> runtime/ -> resolve/ -> serve/ -> cli/` (`dev/` and root entry files sit on top). `src/os/` imports only `std`, `builtin`, and `src/os/`. The single listed exception is `core/tokenizer/vocab.zig` importing `io/gguf/parser.zig`.
2. Only `src/os/` (plus `build.zig`, test blocks, and listed test/demo files) touches OS-specific APIs.
3. Library independence: Engine directories never import `src/cli/` or `src/dev/`, never read CLI flags or environment variables directly, and never call `std.process.exit`. Only three engine files write to standard streams: `core/utils/log.zig` and `io/download.zig` (`stderr`), and `ops_vulkan/gpu_profile.zig` (`stdout`).
4. Shared CLI helpers (`args.zig`, `context.zig`, `flag_groups.zig`, `prompt.zig`, `select.zig`, `style.zig`, `boot/`) never import command handlers or `client/`, and commands never import one another.
5. Nothing outside `src/dev/` imports `src/dev/`.
6. Every socket read and write in `src/serve/` and `src/cli/` passes through `serve/timed_stream.zig`, so deadlines and cancellation behave the same on Linux and Windows.

### Directory Map

| Directory | Responsibility | Starting Files |
| --- | --- | --- |
| `src/` | Package entry point, module re-exports, and CLI boundary for `dev/`. | `main.zig`, `cli.zig` |
| `src/os/` | Platform abstractions for Linux, Windows, and portable fallbacks. | `file_map.zig`, `host_memory.zig`, `socket_wait.zig`, `threads.zig` |
| `src/core/` | Tensors, quant geometry, static limits, KV/frame planning, model registry, tokenizer, chat & tool formats, tracing. | `tensor.zig`, `dtype.zig`, `limits.zig`, `kv_budget.zig`, `expert_frames.zig`, `registry.zig`, `chat.zig`, `tool_form.zig` |
| `src/io/` | Memory-mapped files, single- and multi-shard GGUF parsing/loading, HTTPS downloads. | `gguf/parser.zig`, `gguf/loader.zig`, `gguf/metadata.zig`, `gguf/card/`, `mmap.zig`, `download.zig` |
| `src/resolve/` | Pure boot-time decision logic turning flags and measured resources into a `BootPlan` or `Refusal`. | `resolve.zig`, `device_placement.zig`, `family.zig`, `flags.zig` |
| `src/ops/` | Stateless CPU numerical kernels (scalar reference plus AVX2+FMA / NEON SIMD). | `naive.zig`, `simd.zig`, `simd_pf.zig`, `linear_simd.zig`, `gdn.zig`, `moe.zig`, `inkling.zig`, `indexer.zig` |
| `src/ops_vulkan/` | GLSL compute shaders, SPIR-V embeds, Vulkan device context, and pipeline wrappers. | `shaders/*.comp`, `kernels.zig`, `kernels/*.zig`, `vulkan_ctx.zig` |
| `src/runtime/` | Forward-pass runners, layer topologies, fork-join thread pool, sampler, prompt cache, draft loop. | `cpu_runner.zig`, `gpu/fused_runner.zig`, `hybrid_runner.zig`, `inkling/`, `qwen4/`, `pool.zig`, `sampler.zig` |
| `src/serve/` | Multi-session scheduler, transport-agnostic engine, binary wire over ZMTP, OpenAI HTTP API, reply scanning/folding, KV residency. | `engine.zig`, `scheduler.zig`, `reply_scan.zig`, `protocol.zig`, `openai/http_server.zig`, `openai/reply_fold.zig`, `residency.zig` |
| `src/cli/` | User-facing commands (`run`, `serve`, `serve-openai`, `client`, `fetch`, `list`, `inspect`, `info`). | `command.zig`, `run_cmd.zig`, `boot/serve_boot.zig` |
| `src/dev/` | Developer commands compiled only into `zigferencer-dev`. | `dev_command.zig`, `bench_model/`, `gpu_selftest/`, `dump/` |
| `tests/` | End-to-end GGUF integration tests, Vulkan kernel/runner equivalence tests, and `tidy_test.zig`. | `snapshot_smollm2_test.zig`, `*_equivalence_test.zig`, `vulkan_*_test.zig`, `tidy_test.zig` |
| `tools/` | Op micro-benchmarks, token-hash gates, perf profiler scripts, dependency grapher, shader linter. | `bench.zig`, `gate.py`, `deps.py`, `shader_lint.zig`, `simd_probe.zig` |

### Core Data Types

| Type | Location | Role |
| --- | --- | --- |
| `Tensor` | `core/tensor.zig` | Non-owning view over tensor bytes (it usually borrows from the mapped GGUF): dtype, rank, shape, strides, and optional Hadamard `input_rotation` tag. |
| `ModelCard` | `io/gguf/loader.zig` | Validated architectural metadata from GGUF: family (`Arch`), layer/head dimensions, context length, RoPE settings, EOS ID, optional next-token block count, and family-specific parameter structs from `io/gguf/card/` (`GdnParams`, `HadamardRotation`, `MoeParams`, `InklingParams`, `Qwen4Params`). |
| `Vocab` | `core/tokenizer/vocab.zig` | Immutable token table, BPE merge ranks, special tokens, and byte-level lookup tables built once at load. |
| `EngineFlags` | `resolve/flags.zig` | Common runtime flags shared across commands (`--kv-dtype`, `--max-seq`, `--gpu-layers`, `--threads`, `--thinking`). |
| `Resources`, `BootPlan`, `Refusal` | `resolve/resolve.zig` | Measured host/device figures (`Resources`) and the pure planning outcome: either a complete `BootPlan` or a typed `Refusal` before runner allocation. |
| `KvPlan`, `LayerSplit` | `core/kv_budget.zig` (`kv_budget/*.zig`) | Slot count, context window, and exact RAM/VRAM byte reservations; `LayerSplit` adds the CPU/GPU layer cut for hybrid placements. |
| `StepRow` | `runtime/step_row.zig` | One token position in a forward batch: `(slot, token, pos, want_logits, draft)`. Every runner executes `[]const StepRow`. |
| `Request`, `OutEvent` | `serve/event.zig` | Wire-independent messages exchanged between transport adapters and the serving scheduler. |

---

## 3. Build Configuration and Compile-Time Specialization

`build.zig` produces two executables from the same engine module (`src/main.zig`):

- `zigferencer` (`zig build`): release CLI with the user commands (`list`, `fetch`, `inspect`, `info`, `run`, `serve`, `serve-openai`, `client`).
- `zigferencer-dev` (`zig build dev` or `zig build install dev`): adds developer commands (`bench-model`, `bench-serve`, `bench-swap`, `bench-decode-host`, `gpu-selftest`, `tokens`, `serve-demo`, `dispatch-list`, `compare-logits`, `dump`). Both binaries compile the engine with the same target and mode, so benchmark timings reflect release code.

External Zig packages can consume the engine module via `dep.module("zigferencer")`.

### `-Druntime`, `-Dops-backend`, and `-Dmatmul-input`

Kernel specialization is resolved at compile time so the hot decode loop never branches on the active backend:

1. `-Druntime=cpu|vulkan` controls external build/runtime dependencies:
   - `cpu` links no `libc` and requires only Zig 0.16, producing a static binary.
   - `vulkan` fetches the lazy `vulkan-zig` binding generator, compiles GLSL shaders (`src/ops_vulkan/shaders/*.comp`) to SPIR-V via `glslc`, and embeds them with `@embedFile`. The binary never links `libvulkan` at build time; it opens the system Vulkan loader dynamically at runtime (`ops_vulkan/vulkan_loader_library.zig`), enabling Linux-to-Windows GPU cross-builds. (Linux Vulkan builds link `libc` because `dlopen` and Vulkan drivers require C TLS initialization.)
2. `-Dops-backend=auto|naive|simd|simd_pf|vulkan_fused` selects the kernel implementation:
   - `naive`: scalar `f32` reference kernels used to validate every other backend.
   - `simd` / `simd_pf`: 8-lane `@Vector` kernels for `x86_64` (AVX2+FMA) and `aarch64` (NEON); `simd_pf` adds software prefetching and is the `auto` default on supported CPUs.
   - `vulkan_fused`: records an entire forward step into a single Vulkan command buffer with weights, KV cache, and scratch buffers in VRAM.
3. `-Dmatmul-input=f32|q8` selects activation quantization for quantized matmuls (`f32` default):
   - Under `q8`, a matmul that has a q8 kernel reads its input as 8-bit values in blocks of 32 with one `f32` scale (`src/ops/q8_input.zig`). The kernel before it writes that form, and the matmul uses integer dot products (`VK_KHR_shader_integer_dot_product`). One matmul has such a kernel: the `IQ2_XXS` expert gate-up of `InklingFusedRunner`. Every other matmul and the CPU runners keep `f32` for now.
   - A q8 GPU build needs a device with the integer dot product, and it refuses `--expert-frames` on Inkling-2. `run` logs the input form at boot, and `info` prints it.

GPU builds also compile a companion CPU backend (`simd_pf` when supported by the target, else `naive`) to run hybrid CPU+GPU layer splits (`--gpu-layers N`) and `--gpu-layers 0` fallbacks.

```text
  -Dops-backend / -Druntime  ──>  build.zig (resolveOpsBackend)
                                         │
                                         v
                                   build_options
                                         │
            ┌────────────────────────────┴────────────────────────────┐
            v                                                         v
   CPU Runners (runtime/cpu_ops.zig)                         Fused GPU Runners
   imports one backend surface:                              embed SPIR-V blobs
   naive.zig | simd.zig | simd_pf.zig                        via @embedFile
```

Each CPU backend declares its target requirements in `pub const requires: OpRequires` (`core/op_requires.zig`), mirrored by `build.zig`, so an unsupported target fails at build time and not with `SIGILL` at runtime. Every build also type-checks all three CPU backends against `backend_surface` (`runtime/cpu_ops.zig`; documented in [`docs/extending.md`](extending.md)).

### Shared Host/Shader Geometry

All tile dimensions and workgroup limits live in a single source of truth: `src/core/limits.zig`. `build.zig` passes them to `glslc` as `-D` defines (`ATTN_SPLIT`, `ATTN_D_MAX`, `ATTN_QUERIES`, `BM`, `BN`, `BK`, `B_TILE`, `N_TILE`, `GRID_X`, `CSUB`, `W`, `DH`, `OUTPUTS`, `HADAMARD_BLOCK`, `EXPERTS_MAX`, etc.), and host dispatch wrappers read the same Zig constants. A shader fails to compile when a required define is missing, most through `#error`. The attention shaders that read the KV cache compile twice from one source, for `f32` and with `-DKV_F16`, so both precisions share one arithmetic structure.

### Additional Build Flags

- `-Doptimize=Debug|ReleaseSafe|ReleaseFast`: `make test` runs under `ReleaseSafe` to keep all assertions active at reasonable speed; `make build` and benchmarks use `ReleaseFast`.
- `-Dtrace=true`: compiles in the Perfetto trace spans, the per-op CPU timers, and the hot log scopes (`layer`, `dispatch`, `token`). Off by default, so a release build pays no instrumentation cost.
- `-Dllvm=true`: selects the LLVM code generator so `lldb` and `gdb` can inspect local variables in `Debug` builds (`make debug`).

---

## 4. The Forward Pass: Models, Kernels, and Placements

### Supported Model Families

The GGUF header identifies the model architecture (`loader.Arch`) at load time, allowing a single binary to run all four model families:

1. **Llama 3 family (`runtime/llama_layer.zig`, arch `llama`)**, for example `SmolLM2-135M`, `Meta-Llama-3.1-8B`:
   - Grouped-Query Attention (GQA): RMSNorm -> Q, K, V projections -> adjacent-pair RoPE (with optional Llama 3.1 frequency scaling) -> KV cache commit -> causal attention -> output projection -> residual add.
   - Feed-Forward Network (FFN): RMSNorm -> Gate & Up projections -> SwiGLU -> Down projection -> residual add.
2. **Qwen3.5 hybrid family (`runtime/qwen_layer.zig`, arch `qwen35`)**, for example `Qwen3.5-2B`, `Qwen3.5-9B`, and `Ternary-Bonsai-2.5-27B`:
   - Gated DeltaNet (GDN) layers: most layers replace full attention with a linear-attention recurrence maintaining a fixed-size `D x D` matrix per value head plus a short ring of the last `conv_kernel - 1` convolution inputs. The state never grows with the context.
   - Full-attention layers: inserted every `full_attention_interval` layers (every 4th layer in Qwen3.5-2B: 18 GDN + 6 full-attention), adding per-head Q/K RMSNorm, half-split (`neox`) RoPE, and a learned sigmoid output gate before `attn_o`.
   - Optional features: Hadamard input rotations (`prism.hadamard.*` GGUF metadata) for folded ternary `Q2_0` checkpoints, and trailing multi-token prediction (`nextn`) blocks used for speculative [draft rounds](#draft-rounds).
3. **Inkling-2 looped MoE family (`runtime/inkling/`, arch `inkling2_loop`)**, for example `Inkling-2-Mini`:
   - Looped visits: runs prologue layers once, core layers for `LoopParams.laps` laps, and epilogue layers once. Each execution of a physical layer is a visit (24 physical layers execute as 48 visits in Inkling-2-Mini) driven by a precomputed `VisitPlan` (`runtime/inkling/visits.zig`).
   - Windowed relative-bias attention: no RoPE, as it uses a relative distance bias with a sink logit (`ops/inkling.zig`) and 4-tap K/V short convolutions. Sliding-window visits attend over a ring buffer while global visits attend over all positions.
   - Depth mixing & MoE: attention, FFN, and head inputs mix outputs from earlier visits via learned queries (`depthMix`) plus cross-lap control gates (`loopGate`, `loopControl`). A biased sigmoid router picks top-`k` experts (`routeTopK`), each running a fused gate-up projection, SiTU activation, and down projection.
4. **Qwen4 multi-stream MoE family (`runtime/qwen4/`, arch `qwen4exp`)**, for example `Qwen4-35B-A3B` (loaded across split GGUF shards):
   - Multi-stream gated residual: each token carries `streams` parallel residual streams (4 streams of model width). Instead of plain residual adds, each unit (mixer or MoE) runs a stream-mixing prologue (down-inject linear -> rank mix -> up linear with stream mix) and writes its output back into every stream with learned per-stream weights (`ops/gated_residual.zig`).
   - Engram lookup: designated layers hash the last tokens of a slot on the host into rows of a mapped table (`per_layer_token_embd.weight`). The layer adds the gated values, after a short dilated convolution, to every stream (`ops/engram.zig`).
   - Sparse indexer attention: up to `denseMaxPositions` (2,051 positions in Qwen4-35B-A3B), dense causal attention matches the model exactly. Beyond that threshold, an indexer (`ops/indexer.zig`) scores candidate KV groups and selects the top positions of each row. The CPU runner gathers the selected KV rows. The GPU runner selects on the device and reads the KV rows through the selection list (`AttentionSelect`).
   - Softmax MoE + shared expert: a softmax router (`routeTopKSoftmax`) selects the top-`k` K-quant experts (on Vulkan each one lives in an [expert frame](#expert-frames)) and adds a sigmoid-gated shared expert.

### Layer Kernel Sets vs. Standalone Family Runners

Sequential single-stream families (**Llama 3** and **Qwen3.5**) share one generic CPU runner (`CpuRunner(Family)`) and one generic GPU runner (`FusedRunner(Family)`). Each family writes its layer topology once as `forward(comptime Kernels: type, kernels: *Kernels, layer: u32)` against a 10-method compile-time interface (`layer_kernels.assertLayerKernels`):

```text
                llama_layer.forward / qwen_layer.forward
                                   │
               ┌───────────────────┼───────────────────┐
               v                   v                   v
       CpuLayerKernels     FusedLayerKernels      LogKernels
    (executes ops.<fn>    (records dispatches    (dry-run: enumerates
     on CPU / thread       + barriers into one    called ops & tests
     pool)                 Vulkan cmd buffer)     layer topology)
```

Dry-running `Family.forward` with `LogKernels` lets runners instantiate only the pipelines a family actually uses and lets unit tests verify layer op ordering without a GPU. A matching bind kernel set (`runtime/gpu/fused_layer_bind.zig`) walks the same `forward` at init to pre-allocate and bind every Vulkan descriptor set once.

| Method | Layer Op(s) | Llama | Qwen3.5 Attn | Qwen3.5 GDN | CPU (`CpuLayerKernels`) | Fused GPU (`FusedLayerKernels`) |
| --- | --- | :---: | :---: | :---: | --- | --- |
| `norm` | `attn_norm`, `ffn_norm` | yes | yes | yes | `ops.rmsnorm` | `rmsnorm` (`step`, one position) / `rmsnorm_batch` (`stepBatch` and prefill) |
| `project` | `attn_proj`, `o_proj`, `gdn_proj`, `gdn_out`, `gate_up_proj`, `down_proj` | yes | yes | yes | `linear_dispatch` across thread pool (with pre-rotation for Hadamard weights) | Per-weight quant kernel selected by row count (see dispatch rules below) |
| `qkNorm` | `qk_norm` | no | yes | no | Per-head `ops.rmsnorm` | `qwen_qk_norm` |
| `rope` | `rope` | yes (adj.) | yes (neox) | no | `ops.ropeHeads` | `rope_multi` (`step`) / `rope_multi_batch` (`stepBatch` and prefill) |
| `kvCommit` | `kv_commit` | yes | yes | no | Copy to slot, narrowing to `kv_dtype` | Optional `kv_commit_f16` + `vkCmdCopyBuffer` |
| `attention` | `attention` | yes | yes | no | `parallel.attentionRowsTyped` + `attentionMerge` | Resident `attention*` up to `attn_split_len`; `attention_split` + `attention_merge` beyond it |
| `gate` | `attn_gate` | no | yes | no | `ops.sigmoidGate` | `sigmoid_gate` |
| `gdn` | `gdn` | no | no | yes | `ops.gdnStepKeyHead` on thread pool | `gdn_decode` (decode); `gdn_chunk_conv` -> `scan` -> `norm` (prefill) |
| `swiglu` | `swiglu` | yes | yes | yes | `parallel.swiglu` on thread pool | `swiglu` |
| `residual` | `mixer_residual`, `ffn_residual` | yes | yes | yes | `ops.residualAdd` | `residual_add` |

*(For Qwen3.5 next-token blocks, `qwen_layer.forwardNextToken` adds an 11th method `pair` / op `nextn_pair` to norm and concatenate the token embedding and trunk hidden state.)*

**The GPU matmul by row count (`runtime/gpu/matmul_kernel.zig`):**

| Rows | `Q8_0` | `Q2_0` | `Q4_0` (Llama) |
| --- | --- | --- | --- |
| 1 | `linear_q8_0_reduce` | `linear_q2_0_span` | `linear_q4_0_reduce` |
| 2 to `limits.max_batch` (8) | `linear_q8_0_reduce`, one dispatch per row | `linear_q2_0_span`, one dispatch for all rows | `linear_q4_0_batch` |
| 9 to 63 | `linear_q8_0_batch` | `linear_q2_0_batch` | `linear_q4_0_batch` |
| 64 or more | `linear_q8_0_gemm` | `linear_q2_0_gemm` | `linear_q4_0_batch` |

- The small `F32` GDN gates take `linear_f32_reduce` for every row count, with all rows in one dispatch.
- The reduce and span kernels give a row the bits of a one-row step. [`gpu-rdna2.md`](gpu-rdna2.md) section 7 explains the span kernel.
- Folded weights (`Ternary-Bonsai`): the host turns each embedding row into the primal basis at lookup. The fused runner adds one `hadamard_rotate` pass after each op that writes the input of a folded weight: the norms, the SwiGLU, the attention gate, the GDN, and the final norm before `lm_head`. `runtime/gpu/rotation_plan.zig` names those ops from the `forward` of the family, and it refuses a rotation that the kernels cannot apply.

Standalone runners for non-sequential topologies (`Inkling-2` and `Qwen4`):
An Inkling-2 token visits its layers more than once and mixes the outputs of earlier visits. A Qwen4 unit reads and writes four residual streams. Neither fits the 10 methods of the kernel set, so each family has its own runners:
- `InklingRunner` and `InklingFusedRunner` (`runtime/inkling/`) walk the visit plan, a table that `visitPlan` builds once from the card. `fused_visit.zig` records the 48 visits of a step into one command buffer.
- `Qwen4Runner` and `Qwen4FusedRunner` (`runtime/qwen4/`) run the units in the order of the model. `fused_layers.zig` records four steps around each mixer or MoE: the down-inject matmul, the rank mix, the up matmul with the stream mix, and one epilogue that writes the streams back and norms them for the next unit. The GDN step and the engram gate carry a state from row to row, so each takes one dispatch for each run of rows of one slot.

`zigferencer-dev dump` writes the checkpoints of a step to files, to compare two runners. It runs the CPU runner of any family. `--backend gpu` runs the GPU runner of an Inkling-2 or Qwen4 file, and `--routes-out` writes the router picks of those two families.

### Placements and Supported Formats

A placement says where the layers run. On a `vulkan_fused` build, `--gpu-layers` picks it:

| Placement | Runners | Weights | KV and recurrent state |
| --- | --- | --- | --- |
| CPU (`--gpu-layers 0`, or a CPU build) | `CpuRunner(Family)`, `InklingRunner`, `Qwen4Runner` | The mapped GGUF file | Host RAM |
| Fused GPU (no flag) | `FusedRunner(Family)`, `InklingFusedRunner`, `Qwen4FusedRunner` | VRAM, and host frames for a part of the experts | VRAM |
| Hybrid (`--gpu-layers N` or `auto`) | `HybridRunner(Family)` | The first layers stay in the mapped file. The last `N` layers, the final norm, and `lm_head` go to VRAM | Each tier holds the state of its own layers |

- `0` never opens Vulkan. `auto` puts as many of the last layers on the GPU as the free VRAM permits.
- Inkling-2 and Qwen4 have no hybrid runner. `auto`, or a count of all the layers, runs the whole model on the GPU, and a count between refuses with `SplitUnsupported`. Their `auto` does not fall back to the CPU: a plan that does not fit refuses at the preflight.
- A file with folded weights runs on one tier. A fixed split of it refuses, and `auto` runs it on the CPU when the whole model does not fit the VRAM.

| Family | CPU formats | Fused GPU formats | Slot swap and prefix cache in `serve` |
| --- | --- | --- | --- |
| Llama 3 (`llama`) | `F32`, `Q8_0`, `Q4_0`, `Q4_1`, `Q2_0`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ2_XXS`, `IQ4_NL` | `Q8_0`, `Q4_0`, and a `Q6_K` head next to `Q4_0` layers (converted to `Q4_0` at upload) | Yes |
| Qwen3.5 (`qwen35`) | As Llama, and folded `Q2_0` | `Q8_0`, `Q2_0`, folded `Q2_0`, and `F32` for `ssm_alpha` and `ssm_beta` | Yes |
| Inkling-2 (`inkling2_loop`) | As Llama | `Q8_0` projections, `F32` router, `IQ2_XXS` expert gate-up, `IQ4_NL` or `Q2_0` expert down, `Q6_K` head | No, on either placement |
| Qwen4 (`qwen4exp`) | `F32`, `BF16`, `F16`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, and `IQ4_NL` for the tables | `Q8_0` projections, `F32`, `BF16`, or `F16` vectors, `Q4_K` or `Q5_K` expert gate and up, `Q5_K` or `Q6_K` expert down, `Q6_K` head | On the CPU only |

- The CPU column lists the linears. A token table cannot be `Q5_K`, `Q6_K`, or `IQ2_XXS` there. `Q4_1` has no vector kernel and runs the scalar one.
- A model can mix the formats of its family, because each matrix picks its own kernel.
- The KV cache is `f32` or `f16` (`--kv-dtype`) in every family. The activations, the GDN states, the convolution states, and the indexer keys of Qwen4 are always `f32`.

```text
  Hybrid placement (Llama / plain Qwen3.5, example: host_layers = 10 of 24)

  token ID ─> [ Layers 0..9 on CPU ] ──residual rows──> [ Layers 10..23 + final norm + lm_head on GPU ] ─> logits
                                      (1 host->device copy
                                           per step)
```

### Steps and Rows

Every runner exposes one primary entry point: `stepBatch(rows: []const StepRow)`. Each row holds the `slot`, the `token`, the `pos`, and two marks: `want_logits`, and `draft` for the draft rounds below. Two ordering rules hold for all callers:
1. The rows of one `slot` are adjacent and in ascending `pos` order, so the recurrent updates and the KV writes happen in time order.
2. The rows with `want_logits == true` form a contiguous suffix, so `lm_head` computes logits for those rows alone (`logits[0..n_logits * vocab_size]`).

- Prefill feeds a prompt as consecutive rows of one slot, in chunks of at most 64 rows on the CPU (`limits.cpu_prefill_chunk`), 256 on the fused Llama runner, and 128 on the fused Qwen3.5 runner. A chunk that another chunk follows skips the final norm, `lm_head`, and the logits readback (`prefillBatchNoLogits`).
- Decode feeds one row per active session.
- `serve` puts the rows of one prompt chunk and the active decode rows in one step, so each weight matrix streams from memory once for both.

On the CPU, a row in any batch gets the bits of that row alone. On the GPU, a row keeps the bits of a one-row step in a step of at most `limits.max_batch` (8) rows, except on `Q4_0` matrices. A wider GPU step takes the batch or GEMM kernels, which add in another order and stay inside their declared tolerance.

### Single-Submit Execution and the Decode Ring

A fused runner records the whole step into one Vulkan command buffer: the input copy, the dispatches and barriers of all layers, the final norm, `lm_head`, and the logits copy. It submits once and waits once. It binds the descriptor sets once at init, and it reads the embedding rows on the host from the mapped file.

For decode in `run` and `bench-model`, the CPU records ahead with a two-buffer decode ring (`runtime/gpu/decode_ring.zig`, state machine in `core/record_ring.zig`). The embedding goes into a fixed staging buffer and the descriptor sets never change, so a recorded buffer depends only on the position and the GPU timestamp level. While the GPU runs position `p`, the CPU records position `p + 1` into the other buffer. The next step submits that buffer at once when its key matches. Any other submit, or another key, drops the recorded buffer.

### Draft Rounds

A Qwen3.5 file with a next-token block, such as `Ternary-Bonsai-2.5-27B-Q2_0-mtp`, can decode in draft rounds in `run` and `bench-model` (`runtime/draft_round.zig`). The block proposes the next tokens, and the trunk checks them all in one step:

1. Plan: `draftCount` takes the smallest of `--draft-max`, the room left in the window, and the room left under the token cap.
2. Draft: `draftStep` runs the block and the shared `lm_head` for one row, once per draft. Each draft is the token with the highest logit.
3. Verify: one `stepBatch` runs the pending token and all drafts, each with logits.
4. Match and commit: the loop compares the picks in order until the first mismatch. `commitDrafts(slot, matched)` then keeps the pending row and the matched drafts.

The draft rows never write the recurrent state of the slot. They step a second GDN state (`gdn_draft_state`, `gdn_draft_conv`), and the step keeps their GDN inputs. On a full match the commit takes the second state: the CPU swaps the slices, and the GPU copies the region. On a partial match it runs the kept inputs of the matched rows again on the state of the slot. The KV rows of an unmatched draft lie above the position of the slot, and the next step overwrites them.

A verify run holds at most `limits.max_batch` rows, so each row keeps the bits of a one-row step, and a run with drafts gives the tokens and the logits of `--draft-max 0` bit for bit. `tests/qwen_draft_round_test.zig` and `tests/qwen_vulkan_draft_round_test.zig` check that.

`--draft-max` goes from 0 to `limits.max_draft_rows` (7). With no flag it is 2 on the CPU and 1 on the fused GPU runner for a file with a block, and 0 for any other file. A positive value on a file with no block refuses at boot. Hybrid placements, `serve`, and a fused run with `--prompt-cache` decode plain, because their session state holds no drafts.

---

## 5. CPU Execution and Threading

### The Fork-Join Thread Pool

`runtime/pool.zig` runs a persistent, lock-free fork-join worker pool where the calling thread participates as worker `0`:

```text
  Owner (participant 0)                     Workers 1 .. N-1
  ─────────────────────                     ────────────────
  1. Write job descriptor                   Spin on `ctl` for `spin_ns`,
  2. Set `claim = parts`, `pending = N-1`   then increment `sleepers` (seq_cst),
  3. Store new epoch word `ctl` (seq_cst)   re-read `ctl` (seq_cst), and
  4. If `sleepers` (seq_cst) > 0,           futex-wait on old `ctl`.
     futex-wake waiters
  5. Run unit 0, then atomically claim      Run unit `w`, then atomically claim
     remaining units until counter >= total remaining units; decrement `pending` (release).
  6. Wait until `pending == 0` (acquire)
```

Each atomic counter (`ctl`, `claim`, `pending`, `sleepers`) sits on its own cache line to prevent false sharing, and the symmetric `seq_cst` store/load handshake between `ctl` and `sleepers` prevents lost wake-ups.

### Threading Policy and Bitwise Determinism

Three flags configure the pool (`runtime/thread_policy.zig`):
- **`--threads N`**: defaults (`0`) to physical core count capped at `8` (up to `limits.max_threads = 64` when specified; `1` on pure GPU runs).
- **`--min-parallel-flops F`**: runs small ops inline on the caller below `F` FLOPs to avoid fork-join overhead.
- **`--spin-us N`**: short worker spin window before sleeping on a futex, keeping back-to-back ops hot while dropping idle servers to 0% CPU.

The split of the work never changes the order of a float sum:
- **Matrix products** split the outputs into chunks of a multiple of 4.
- **CPU attention** cuts the positions into tiles of 2,048 (`limits.attn_cpu_tile`) and groups the tiles into at most 16 parts. Each part writes one record per head, and the merge adds the records in part order.
- **GDN recurrence** partitions across independent key-head groups in ascending time order.

So `--threads`, `--min-parallel-flops`, and `--spin-us` never change the bits of a CPU run.

---

## 6. Memory Architecture, Expert Frames, and Boot Planning

Zigferencer plans all its RAM and VRAM before it allocates runner buffers or uploads weights. A configuration that cannot fit refuses at boot, with the numbers and the flags that change them.

### Boot Sequence and Planning Pipeline

Every model-running command boots through the same sequence (`cli/boot/boot_resources.zig` + `resolve/`):

1. Early checks (`resolve.early`): validate flags that require no GGUF file (e.g., refusing `--thinking on` for a non-thinking model entry).
2. Map and validate GGUF (`loader.load` + `checkWeights`): memory-map all shards (prefaulted by default, lazy-mapped for larger-than-RAM MoE models like `Qwen4-35B-A3B`) and verify every tensor's shape and dtype against `ModelCard`.
3. Host resolution (`resolve.resolve`): size context window, KV precision, CPU threads, and host RAM budget against measured free RAM.
4. Device resolution (GPU builds): open Vulkan, query live `VK_EXT_memory_budget`, driver ID, buffer limits, and host-visible heap capacity, then resolve layer placement (`fused` / `hybrid` / `cpu`) and expert-frame counts.
5. Runner init: allocate fixed KV/recurrent slots and upload resident weights and initial expert frames.

```text
  ModelCard + --kv-dtype ──> KV bytes/token + fixed recurrent/conv bytes/slot
                                          │
  Session budget (2 GiB run / 128 MiB serve, or registry placement default)
     ──> default window (shrunk only for device buffer/VRAM limits)
     <── --max-seq (explicit request: honored exactly or refused with max fitting window)
                                          │
           ┌──────────────────────────────┴──────────────────────────────┐
           v                                                             v
  Per-Region Vulkan Buffer Check                                VRAM & Host RAM Preflight
  (each layer's K/V region <=                                   (weights + frames + KV + scratch
   maxStorageBufferRange, maxAlloc, 2^31 elems)                  <= 7/8 free VRAM [3/4 on D3D12];
                                                                 host KV + frames + blobs + prefix
                                                                 <= 7/8 available host RAM)
```

The window follows two rules:

- The default window adapts. With no `--max-seq`, the planner divides a session budget by the KV bytes of a token: `limits.run_session_kv_bytes` (2 GiB) for `run` and `limits.serve_session_kv_bytes` (128 MiB) for the servers. It rounds down to a multiple of 256, with a minimum of 128 and the model ceiling as the maximum. A registry entry can state the default in its place: Qwen4 takes 16,384 positions. When a buffer limit or, on the fused placement, the free VRAM holds less, the planner takes the widest window that fits.
- `--max-seq` is a request. The engine honors it or refuses at boot with the largest window that fits. A window that shrinks in silence would break a client that sizes its prompts against it. With `--vram-slots`, `--max-seq` caps the window that the VRAM gives, and the boot warns when the VRAM holds less.

A run that drafts needs more state: the block KV, the second GDN state, and the kept inputs. `kv_cost.draftCost` sizes it on the CPU, and `fused_drafts.vram` sizes it on the GPU. When it does not fit beside the plan on the GPU, the run decodes plain and logs one line.

### The KV Cache Layout

On Vulkan, dense full-attention KV storage uses six logical axes (`core/kv_index.zig`):

```text
  KV [K or V] [layer] [slot] [position] [KV head] [dimension]
     └──────┬───────┘ └──────────────────┬──────────────────┘
     One binding range             Shader linear index:
     ("region") per K/V      ((slot * window + pos) * n_kv_heads + kv_head) * head_dim + d
```

Each axis has a reason for its place:

1. K/V and layer first (regions): a device buffer limit then applies to the K or the V of one layer, not to the whole cache. Vulkan guarantees a storage range of only 128 MiB, and the KV cache can hold many gigabytes.
2. Slot before position: one session is one contiguous stripe per region, so an eviction or a prefix snapshot copies one range per region.
3. Position before KV head: a token appends one contiguous KV row per layer, and attention scans the positions in order.
4. KV head before dimension: grouped-query attention reads one KV head at a time.

The CPU has no buffer limit, so `CpuRunner` puts `slot` outermost (one `KvCache` per slot) and keeps the same inner order.

Inkling-2 (`KvShape.Windowed`) holds its state per visit (48 visits), not per layer:
- Global visits allocate `window` KV rows per slot.
- Sliding-window visits allocate a circular ring of `W - 1 + limits.step_rows_max` rows (`pos mod ring_rows`), so no write of a step lands on a row that the same step still reads.
- Short-conv states store 3 trailing `f32` inputs across 4 streams per visit. The rings and the conv states overwrite their history, so a slot steps only at its next position (`error.PositionNotNext`), and the family has no prefix cache.

### Expert Frames

A mixture-of-experts model can hold more expert bytes than the card holds, although a token reads only a few experts: 8 of 256 per layer in Qwen4-35B-A3B. Expert frames keep each expert of a layer in one frame. A **device frame** is in device memory, and a **host frame** is in host-visible memory. The expert kernels find each expert through a table of its layer and read it from either memory, so the logits do not depend on the frame counts.

`core/expert_frames.zig` holds the frame table and `planFrames`, which gives the frame counts from two byte budgets. `runtime/gpu/frame_store.zig` holds the bytes, and `runtime/gpu/frame_plans.zig` queues the exchanges. The boot plans from byte counts and never probes a capacity with an allocation, because a failed host-visible allocation can remove the device on Vulkan on D3D12.

| `--expert-frames` | Device frames | Host frames | Refusal |
| --- | --- | --- | --- |
| `all` (default of `run`, `bench-model`, `dump`) | Every expert, plus the spare frames | None | The model does not fit the plan line |
| `auto` (default of `serve`, `serve-openai`) | What the plan line leaves after the KV, the scratch, and the resident weights, less one frame of each layer | Every other expert | The host budget, or the KV of the slots, leaves too little room. The line names the flags that help |
| `N` | `N` per layer, plus the spare frames | Every other expert | `N` is past the experts of a layer |

The host budget is the lower of 7/8 of the free RAM less the RAM plan of the boot, and 7/8 of the free bytes of the host frame heap. On the `vulkan_on_d3d12` driver entry it is at most 7 GiB (`limits.host_frames_max`).

The Qwen4 GPU runner keeps every expert in a frame, also when all of them fit the device. It holds at most `limits.max_batch` (8) slots. The Inkling-2 GPU runner plans its own frames: it takes a count, refuses `auto`, and keeps every expert on the device with no flag, also in `serve`.

Exchanges. After a step the host reads the expert ids of each layer and updates an aged count: one count for each pick, and every count halves after `half_life` steps. A host expert takes the frame of the device expert with the lowest count when its own count is above `margin` times that count. A later step records the copies before its first dispatch, at most `spare_frames` pairs per layer.

| Family | `half_life` | `margin` | `spare_frames` |
| --- | --- | --- | --- |
| Qwen4 | 128 | 6 | 8 |
| Inkling-2 | 64 | 2 | 8 |

The Qwen4 values come from a replay of the routes of a prose, a code, and a chat text against two measured prices. On an RX 6800 XT with the AMD driver under Windows, Qwen4-35B-A3B UD-Q4_K_XL, and 134 device frames per layer, a host read of one frame costs 58.7 us, and an exchange costs 191.6 us. Inkling-2 keeps the defaults.

To see the frames at work: the boot prints `expert frames: device_frames= host_frames= device= host=`, `bench-model` and `dump` print the counters at the end, `ZIGFERENCER_LOG=info,frames=debug` logs each step, and `bench-model --expert-exchanges off` keeps the frames of the boot fill. [`extending.md`](extending.md) states what a runner declares to get frames.

### Why Fixed Slots

Each slot reserves its full `window`, also for a short conversation. A paged KV cache would map small blocks through a table per session. The engine keeps contiguous slots for three reasons:

1. Every CPU and GPU attention kernel reads contiguous KV rows, with no block table.
2. The order of the split and the merge of attention depends on the sequence length alone.
3. The eviction of whole slots (`serve/residency.zig`) and the prefix cache (`runtime/prompt_cache.zig`) give more sessions than slots and prefix reuse, with no change to a kernel.

The cost: a short session reserves the memory of a full slot, and two sessions with one prefix hold two copies in VRAM.

### Worked Memory Example: Qwen3.5-2B (`Q8_0`, `f16` KV)

Measured on a Ryzen 9 5950X (32 GB RAM) + Radeon RX 6800 XT (16 GB VRAM) through Vulkan on D3D12 under WSL2. Only the GPU `run` window depends on that driver. Model geometry: 24 layers = 6 full-attention layers (`2` KV heads x `256` dim) + 18 GDN layers (`16` heads x `128x128` state + `3x6,144` conv ring), tied embeddings/`lm_head` (515 MiB), model ceiling 262,144 tokens:

| Quantity | Value | Derivation |
| --- | --- | --- |
| Weights | 1,908 MiB | 1,393 MiB layers + 515 MiB shared embedding/`lm_head` (1,919 MiB file with metadata). |
| KV bytes / token | 12,288 B | `6` attn layers x `2` (K,V) x `2` heads x `256` dim x `2` B (`f16`). GDN layers add 0 B/token. |
| GDN state / slot | 19.27 MiB | `18` GDN layers x `(16*128*128 + 3*6144)` x `4` B (`f32`), constant across window sizes. |
| `run` window (CPU) | 174,592 | `2 GiB / 12,288 B` rounded down to a multiple of 256 -> 2,065 MiB RAM slot. |
| `run` window (WSL2 GPU) | 131,072 | The driver reports a `maxStorageBufferRange` of 128 MiB (`128 MiB / 1,024 B per layer row`). Native drivers (4 GiB range) or `$ZIGFERENCER_VK_STORAGE_RANGE` restore 174,592. |
| `run` VRAM plan (GPU) | 3,519 MiB | 1,908 MiB weights + 1,536 MiB KV + 19 MiB GDN + 55 MiB scratch + 1 MiB logits. |
| `serve` default (4 slots) | 10,752 window | `128 MiB / 12,288 B` -> 581 MiB across 4 VRAM slots; 1,314 MiB host RAM (2 x 145 MiB swap stages + 1,024 MiB prefix cache). |

For comparison, Llama-3.1-8B with `f32` KV has 32 full-attention layers and costs 262,144 B per token, 21 times more. The same budgets give it a window of 8,192 in `run` and 512 in `serve`.

When the sessions outnumber the slots (`--max-sessions` above `--vram-slots`, or a `--kv-vram` budget), an idle session moves to a blob in host RAM and back. `--kv-ram` bounds the blobs. A blob is the only copy of its conversation, so the server never drops one. The Inkling-2 runners and the Qwen4 GPU runner cannot evict a session, so `serve` refuses fewer slots than sessions on them.

---

## 7. Multi-Session Serving, Reasoning, and Tool Calls

`serve` and `serve-openai` wrap any runner in a single-owner, non-blocking serving engine (`src/serve/engine.zig`).

### Threading Model and Per-Session Backpressure

```text
  Client                   Frontend Adapter                Engine Thread (single owner)
  ──────                   ────────────────                ────────────────────────────
  ZMTP / HTTP  ──>  Reader task(s) ──Request──>  request_queue  ──>  scheduler.handle()
                                                   (cap: 64)         scheduler.tick()
                                                                           │
                                                                           v  runner.stepBatch()
  ZMTP / SSE   <──  Writer task(s) <─OutEvent──  out_queue[conn] <─── non-blocking emit
                                                   (cap: 256)        (parks in pending_event
                                                                      cell if full)
```

- Single runner owner: Only the engine thread touches the scheduler, the session pool, the residency manager, and the runner. The connection tasks translate wire bytes into `Request` values, and `OutEvent` values back into wire bytes.
- Isolated backpressure: If a slow client fills its connection's `out_queue`, the next event parks in that session's single `pending_event` slot and pauses *only* that session while all other sessions continue decoding at full speed.
- Two `Adapter` frontends on one `ServeEngine`:
  - Binary (`serve`, `serve/server.zig`): ZMTP 3.1 `ROUTER`/`DEALER` framing (`serve/zmtp.zig`) carrying protocol version 4 binary frames (`serve/protocol.zig`, 20-byte header + up to 64 KiB payload), with a reader task and a writer task per connection. Supports multiplexing sessions per connection, bearer-token session leases (`--resume-ttl`) across disconnects, cloning, and transcript compaction (`session_append`).
  - OpenAI HTTP (`serve-openai`, `serve/openai/http_server.zig`): Strict HTTP/1.1 & HTTP/1.0 framing (`openai/body.zig`) serving `POST /v1/chat/completions` (buffered JSON or SSE streaming with UTF-8 codepoint holding, `stop` prefix matching, and `stream_options.include_usage`), `GET /v1/models`, and `GET /healthz`. Each connection has one task, and each request opens a session, runs one turn, and closes it.

When ready to accept traffic, both servers print a machine-readable line to `stdout`: `READY tcp <address>` or `READY unix <path>`.

### Session Lifecycle and Composed Scheduler Ticks

```text
                   open / clone                     generate / opening / append
       free  ───────────────────────>  idle  ────────────────────────────────────>  prefill
         ^                             ^  ^                                            │
         │                             │  └─────── opening / append finished ──────────┤
         │                             │                                               │ last chunk
         │                             │                                               v of turn
         │                             └────────── stop (EOS / max / window / cancel) ─ decode
         │
         └──── close, drop without lease, lease expiry, or lease yield (from any phase)
```

Each `scheduler.tick` (`serve/scheduler.zig`):
1. Expires detached session leases past their TTL and retries parked events.
2. Emits `done` for finished turns.
3. Admits up to `--max-batch` (max `8`) ready `decode` sessions in round-robin order.
4. Admits at most one waiting `prefill` session (oldest first) and sizes its chunk (`serve/prefill_chunk.zig`). With no `--prefill-chunk`, the chunk takes the full prefill width of the runner when no session decodes, and the spare decode rows when one does. `0` always takes the spare rows, and `N` takes `N` rows. A waiting prompt gets at least 1 row in every case.
5. Swaps evicted sessions back into VRAM if needed (`serve/residency.zig`) and runs `runner.stepBatch([prompt_chunk | decode_rows])`.
6. Samples each `want_logits` row (`runtime/sampler.zig`: the penalties, top-k, temperature, min-p, top-p, then a seeded draw), scans the tokens for reasoning and tool tags, enforces `--thinking-budget`, and emits events.

With no row to run, the engine thread sleeps on the request queue.

The engine is a stack of generic types: `ServeEngine` over `Scheduler`, over `Residency`, over `Sessions`, over the runner. Each type calls the one below it by member name, and the build stops when a member is missing. `runtime/runner_surface.zig` lists the members of a runner.

### State That Outlives a Turn

- **Prefix Cache (`serve/prefix_manager.zig` + `runtime/prompt_cache.zig`):** Turns starting at position 0 look up the longest cached token prefix. A hit restores KV and GDN state (and stored logits on an exact match, skipping prefill completely). Cold prefills at position 0 insert into an LRU RAM tier when prefill took more than 2x the restore time; `--prefix-disk` adds persistent disk backing (`$ZIGFERENCER_CACHE_DIR`), and `--preload FILE` warms the cache at boot. A runner that cannot copy a session out of its slot (the Inkling-2 runners and the Qwen4 GPU runner) keeps no prefix cache. The boot says so in one line, books no prefix bytes, and warns when `--kv-ram`, `--prefix-disk`, or `--preload` is set.
- **KV Tiers (`serve/residency.zig`):** Decouples logical sessions (up to `limits.max_logical_sessions = 128`) from physical VRAM slots (up to `limits.max_vram_slots = 128`) by swapping whole-slot blobs to and from host RAM.
- **Session Leases:** With `--resume-ttl > 0` (up to 1 hour), a binary client can attach a bearer lease (`session_keep`) so a session survives connection drops and can be reclaimed with `session_resume` (rotating the token). Under pressure, a new `open` with no free entry reclaims the detached lease with the earliest deadline.

### Prompt Protection, Reply Scanning, Reasoning Folding, and Tool Calling

1. Plain-text boundary protection (`PlainRange`): Chat templates (`core/chat.zig`, `core/tool_form.zig`) record exact byte ranges originating from client input. `bpe.encodePromptAlloc` only matches special/control tokens *outside* those ranges, preventing user messages or tool arguments containing strings like `<|im_end|>` or `<tool_call>` from injecting control tokens.
2. Token channel scanning (`serve/reply_scan.zig`): As tokens are accepted, `ReplyTurn` tracks whether generation is in `out`, `reasoning`, `text`, or `call` regions and tags every outgoing token event with a wire v4 channel (`content`, `reasoning`, `open_tag`, `close_tag`, `call_tag`, `call`, or `markup`). When a turn hits its `thinking_token_budget`, the scanner forces the family's closing think sequence into the token stream.
3. OpenAI reply folding & multi-family tool calls (`serve/openai/reply_fold.zig`, `core/tool_form.zig`):
   - Reasoning tokens fold into `reasoning_content` and `reasoning` (with `completion_tokens_details.reasoning_tokens` usage accounting, and `reasoning_effort` / `enable_thinking` controls).
   - Tool definitions (`tools`) and historical `tool_calls` / `role: "tool"` results render into each family's native template format (`qwen35_xml`, `bonsai_xml`, `qwen4_xml`, `llama_json`, `inkling_json`). On reply, `ReplyFold` buffers call bodies (or leading-`{` JSON replies on Llama 3.1), validates and normalizes arguments against declared tool schemas, and emits structured `tool_calls` with `finish_reason: "tool_calls"` (falling back cleanly to plain `content` if a model emits malformed call syntax).

### End-to-End Request Flow

```mermaid
sequenceDiagram
    participant C as Client (ZMTP / HTTP)
    participant A as Frontend Adapter
    participant E as ServeEngine + Scheduler
    participant R as Residency / Runner

    C->>A: generate frame / POST /v1/chat/completions
    A->>E: enqueue Request (bounded queue, cap 64)
    E->>E: tokenize with PlainRange protection
    E->>E: prefix cache lookup (RAM / .zkv disk tier)
    loop Each Scheduler Tick (until EOS / max_tokens / stop / cancel)
        E->>R: stepBatch([prompt chunk | active decode rows])
        Note over R: Swap VRAM slots or exchange expert frames if queued
        R-->>E: compacted logits for want_logits rows
        E->>E: sample token -> ReplyTurn channel scan & think budget
        E-->>A: non-blocking emit OutEvent (or park in session cell)
        A-->>C: ZMTP channelled token / folded SSE delta
    end
    E-->>A: done event
    A-->>C: done frame / tool_calls + [DONE] SSE
```

---

## 8. Correctness, Determinism, and Verification

Every kernel, runner, and protocol path is gated by layered checks:

- Scalar reference & op benchmarks (`zig build bench`): Every SIMD backend and Vulkan kernel wrapper declares its numerical tolerance (`bit_exact` or measured `relative`) against `ops/naive.zig` in `OpRequires`.
- SPIR-V static verification (`ops_vulkan/kernels/spirv*.zig` & `tools/shader_lint.zig`): Unit tests parse embedded SPIR-V binaries to check that each shader with a bit rule marks every float add and multiply `NoContraction`, and that the listed shaders read no local array at a run-time index, which can spill to scratch memory. `zig build lint-shaders` checks shader header specs and GLSL conventions.
- GPU kernel self-tests (`zigferencer-dev gpu-selftest`): Checks individual Vulkan kernel families (`gdn`, `attn`, `matmul`, `roof`, `span`, `moe`, `kqchunk`, `gated`, `indexer`) against CPU references and measures achieved bandwidth/chain latency. Setting `ZIGFERENCER_VK_SOFTWARE=1` runs Vulkan tests on CPU software rasterizers (e.g. Mesa lavapipe).
- Independent `f64` model references & token-hash gates (`tools/gate.py`): Synthetic tiny GGUF fixtures (`runtime/testing/test_gguf.zig`) hold the logits of `InklingRunner` and `Qwen4Runner` inside a bound of an `f64` forward pass that does not share their code. On real models, `make gate` verifies matching greedy FNV-1a token hashes across `backends` (`naive`/`simd`/`simd_pf`), `threads` (`1`/`2`/`4`/`8`), `hybrid` CPU/GPU layer cuts, and `deep` long-context split attention.
- Real-model tests (`tests/`): `snapshot_smollm2_test.zig` fixes the exact greedy output of a real GGUF file. The `*_equivalence_test.zig`, `serve_integration_test.zig`, and `openai_integration_test.zig` files check that a session in a batch of many sessions gives the tokens of the same session alone.
- The q8 input form: the q8 kernels equal the scalar definition of `src/ops/q8_input.zig` bit for bit (`tests/vulkan_q8_input_test.zig`). Against an `f32` build, the tests hold the logits inside a bound that adds the 8-bit rounding.
- Assertions and untrusted input: internal invariants use `std.debug.assert`, which runs in `Debug` and `ReleaseSafe`. External input (CLI flags, GGUF files, wire frames, HTTP and JSON bodies, and the tool calls that a model writes) returns a typed error in every build mode. The boot checks the shape and the dtype of each weight, but no check scans the values. A NaN or infinite weight stops a `ReleaseSafe` build at an assertion, or it reaches the logits and the sampler returns `error.NonFiniteLogits`.
- Repository tidy rules (`tests/tidy_test.zig`): Enforces downward imports, OS/socket/stream isolation, deterministic clock-pinned tests (no `sleep` calls), and the match of `backend_surface` and [`extending.md`](extending.md). A separate build step runs `zig fmt --check`, and `zig build test` runs both.

---

## 9. What Goes Where

[`extending.md`](extending.md) has the full steps for a CPU weight format, a CPU backend, and a GPU shader. This index names the files of each kind of change:

- Register a new model of an existing family: add an entry to `models` in `src/core/registry.zig`.
- Add a new model family: add an `Arch` tag in `src/io/gguf/metadata.zig`, card parameter parsing/checks in `src/io/gguf/card/`, a row in `card_params` of `src/io/gguf/loader.zig`, a layer file or a directory of its own runners under `src/runtime/`, an entry in `family.Of` (`src/resolve/family.zig`, with `Fused` and `Hybrid` set to `void` when it has no such runner), and a row in `src/cli/info/arch_matrix.zig`.
- Add a layer-kernel-set op: add its tag in `LayerOp` (`src/core/layer_op.zig`), implement the method on `CpuLayerKernels`, `FusedLayerKernels`, `LogKernels`, and `fused_layer_bind.zig`.
- Add a weight quantization format: add block geometry in `src/core/dtype.zig`, scalar dequant/matvec/batch in `src/ops/naive.zig` (or `quant_decode.zig`), SIMD kernels in `src/ops/linear_simd.zig`, surface entries in `src/runtime/cpu_ops.zig` + `docs/extending.md`, and dispatch in `src/runtime/linear_dispatch.zig`. For fused Vulkan, wire `WeightQuant`, `matmul_kernel.zig`, `ops_vulkan/kernels/linear*.zig` (or `planes.zig`), `fused_pipelines.zig`, and `fused_weights.zig`.
- Add a Vulkan shader: place `.comp` in `src/ops_vulkan/shaders/`, add its row to the shader table of its group, embed the blob in the blob file of that table (`vulkan_shaders` of `build.zig` with `spirv.zig`, `q8_shaders` of `build.zig` with `spirv_q8.zig`, `table_experts.zig` with `spirv_experts.zig`, `table_gated.zig` with `spirv_gated.zig`), and wrap it in `src/ops_vulkan/kernels/`.
- Add a tokenizer pre-tokenizer or chat/tool format: add `PreType` in `src/core/tokenizer/vocab.zig` + split rules in `bpe.zig`; update `src/core/chat.zig`, `src/core/chat_format.zig`, and `src/core/tool_form.zig`.
- Add a boot rule or CLI flag: keep decision logic pure in `src/resolve/` with user-facing messages in `src/cli/boot/boot_lines.zig`; add shared flags to `EngineFlags` (`src/resolve/flags.zig`) or command-local `Flags` structs, and register any new user-facing error in `isUserError` (`src/main.zig`).
- Add a command: add one entry in `src/cli/command.zig`, or in `src/dev/dev_command.zig` for a developer command.
- Add a serve verb or OpenAI field: update `src/serve/protocol.zig`, `src/serve/event.zig`, and `Scheduler.handle` (`src/serve/scheduler.zig`); map HTTP JSON fields in `src/serve/openai/map.zig`.

---

## 10. Operating Notes

- **Always benchmark `ReleaseFast`:** a bare `zig build` compiles `Debug`, which is much slower. `make build`, `make run`, and `make bench` default to `ReleaseFast`; `make test` uses `ReleaseSafe`.
- **Compile-checking GPU code without a GPU:** `make ci-gpu` compiles every GPU path for Linux and for Windows and runs none of it.
- **Running GPU tests one at a time or in software:** pass `-Dtest-filter="<substring>"` so filtered-out tests never open Vulkan, or set `ZIGFERENCER_VK_SOFTWARE=1` to run against a CPU Vulkan implementation such as lavapipe.
- **Debugging:** `make debug` and `make debug-test` build with `-Dllvm=true` for `lldb` and `gdb` (see [`debugging.md`](debugging.md)).
- **Environment variables:**
  - `$ZIGFERENCER_LOG`: runtime per-scope log filter without rebuilding (e.g. `info,runner=debug,frames=debug`, `warn`, `off`; grammar in `src/core/utils/log.zig`).
  - `$ZIGFERENCER_MODELS_DIR`: secondary model directory (commands check local `./models/` first, then this path; `fetch` downloads here when set).
  - `$ZIGFERENCER_CACHE_DIR`: directory for `--prefix-disk` and `--prompt-cache` `.zkv` snapshots (default `.prompt_cache`).
  - `$ZIGFERENCER_VK_STORAGE_RANGE`: overrides a driver's conservative `maxStorageBufferRange` report once larger bindings are verified on that driver.
  - `$ZIGFERENCER_VK_SOFTWARE`: when `1`, selects a CPU Vulkan device for headless shader verification.
  - `$ZIGFERENCER_TRACE_OUT` / `$ZIGFERENCER_TRACE_SECONDS` / `$ZIGFERENCER_TRACE_GPU` / `$ZIGFERENCER_TRACE_SPANS`: Perfetto trace controls for `-Dtrace=true` builds (see [`docs/profiling.md`](profiling.md)).

---

## Appendix: Glossary

| Term | Definition |
| --- | --- |
| **Adapter** | Comptime transport interface in `serve/engine.zig` implemented by the ZMTP binary server (`serve/server.zig`) and OpenAI HTTP server (`serve/openai/http_server.zig`). |
| **Backend** | Compile-time kernel implementation selected via `-Dops-backend` (`naive`, `simd`, `simd_pf`, `vulkan_fused`). |
| **Blob** | Serialized host-RAM snapshot of an evicted session's KV rows and recurrent state. |
| **Continuous batching** | Combining active decode rows with a waiting session's prefill chunk in a single `stepBatch` forward pass. |
| **Decode ring** | Two alternating Vulkan command buffers (`runtime/gpu/decode_ring.zig`) that record step `p + 1` on the CPU while the GPU executes step `p`. |
| **Draft round** | Speculative decoding cycle using a trailing next-token (`nextn`) block to propose up to `--draft-max` tokens and verify them in one trunk batch (`runtime/draft_round.zig`). |
| **Engram** | Gated n-gram table lookup + dilated short convolution that adds to the Qwen4 residual streams from a table of the model file (`ops/engram.zig`). |
| **Expert frame** | One expert's weight slot in either device-local VRAM (**device frame**) or host-visible RAM (**host frame**), managed by an aging-counter swap policy (`core/expert_frames.zig`). |
| **Gated DeltaNet (GDN)** | Linear-attention mixer used in Qwen3.5 and Qwen4 that updates a fixed-size `D x D` state matrix per value head plus a short convolution ring. |
| **GGUF** | Self-contained binary model format storing metadata, tokenizer tables, and quantized weight tensors (in one file or numbered shards). |
| **Layer kernel set** | The 10-method compile-time interface (`norm`, `project`, `qkNorm`, `rope`, `kvCommit`, `attention`, `gate`, `gdn`, `swiglu`, `residual`) shared by `llama_layer` and `qwen_layer`. |
| **Model ceiling** | Maximum context length permitted for a model on a given placement (`min(gguf_ctx, limits.max_model_ctx, registry_window_ceiling)`). |
| **Placement** | Where layers execute: `cpu`, `fused` (whole-model GPU), or `hybrid` (CPU prefix + GPU suffix). |
| **Plain range** | Byte span of a rendered prompt originating from untrusted client text, inside which `bpe.encodePromptAlloc` refuses to match special control tokens. |
| **Prefix cache** | Two-tier (RAM + optional `.zkv` disk) LRU cache storing post-prefill state keyed by token prefix (`runtime/prompt_cache.zig`). |
| **Region** | Single Vulkan storage-buffer binding range holding K or V for one layer (or visit) across all slots. |
| **Runner** | Stateful forward-pass controller (`CpuRunner`, `FusedRunner`, `HybridRunner`, `InklingRunner`, `InklingFusedRunner`, `Qwen4Runner`, `Qwen4FusedRunner`) executing `stepBatch`. |
| **Slot** | Pre-allocated KV and recurrent state capacity for one resident conversation up to `window` tokens. |
| **Sparse indexer** | Qwen4 module (`ops/indexer.zig`) that scores KV groups and selects top-budget positions once context length exceeds the dense attention bound. |
| **Token hash** | FNV-1a hash of greedy-decoded token IDs used by `tools/gate.py` to check cross-backend, cross-thread, and hybrid equivalence. |
| **Visit** | One execution of a physical decoder layer within a lap of an Inkling-2 looped forward pass (`runtime/inkling/visits.zig`). |
| **Window** | Maximum sequence positions allocated per slot (`--max-seq` or derived from the session KV budget / registry placement default). |
