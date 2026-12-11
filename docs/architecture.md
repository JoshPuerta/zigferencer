# Zigferencer Architecture

This document explains how Zigferencer turns a model file and a text prompt into generated tokens (on a CPU, on a Vulkan GPU, or split across both) and how it serves many concurrent conversations from a single process.

It is written for two audiences: developers who already know LLM inference internals and want to see Zigferencer's design choices and trade-offs, and developers who are newer to inference engines and want clear mental models before reading the code. Unfamiliar terms are defined and collected in the [Appendix: Glossary](#appendix-glossary).

**Contents**

1. [Overview: From a Prompt to Text](#1-overview-from-a-prompt-to-text)
2. [Design Philosophy and Code Layout](#2-design-philosophy-and-code-layout)
3. [Build Configuration and Compile-Time Specialization](#3-build-configuration-and-compile-time-specialization)
4. [The Forward Pass: Models, Kernels, and Placements](#4-the-forward-pass-models-kernels-and-placements)
5. [CPU Execution and Threading](#5-cpu-execution-and-threading)
6. [Memory Architecture and Upfront Planning](#6-memory-architecture-and-upfront-planning)
7. [Multi-Session Serving](#7-multi-session-serving)
8. [Correctness, Determinism, and Verification](#8-correctness-determinism-and-verification)
9. [What calls what](#9-what-calls-what)
10. [Operating Notes](#10-operating-notes)
11. [Appendix: Glossary](#appendix-glossary)

---

## 1. Overview: From a Prompt to Text

Running a large language model (LLM) means taking a sequence of text, turning it into integer token IDs, running those tokens through a stack of neural-network layers to produce a score (logit) for every word or subword in the model's vocabulary, picking the next token from those scores, and repeating until the model stops.

Every text-generating command in Zigferencer drives the same core pipeline:

```text
   GGUF model file                           Prompt text
         │                                        │
         v                                        v
  ┌──────────────┐                         ┌──────────────┐
  │    Loader    │                         │  Tokenizer   │
  │ (mmap+parse) │                         │ (byte BPE)   │
  └──────┬───────┘                         └──────┬───────┘
         │ weights, ModelCard                     │ token IDs
         └───────────────────┬────────────────────┘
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

Two properties of autoregressive generation shape the entire engine:

- **Prefill** processes all tokens of the user's prompt at once. Because every token multiplies against the same weight matrices, prefill can load each weight matrix once and reuse it across many tokens. Prefill is mostly limited by arithmetic throughput.
- **Decode** generates one new token at a time, feeding each generated token back into the model to predict the next. Because each step processes only one token per conversation, the hardware reads gigabytes of model weights from memory only to perform a tiny amount of math per byte. Decode is strictly limited by memory bandwidth.

To avoid recomputing earlier prompt and response tokens on every decode step, transformer layers store previously computed keys and values in a **KV cache** (and linear-attention layers keep a fixed-size recurrent state).

### One Engine, Two Execution Modes

Zigferencer exposes three generation commands built on the same runners:

| Aspect | `run` | `serve` and `serve-openai` |
| --- | --- | --- |
| **Purpose** | Shortest path from one prompt to text; exits when done. Acts as the clean baseline for correctness checks and benchmarks. | Long-lived server that loads a model once and runs many conversations concurrently. |
| **Conversations** | 1 session. | Up to `--max-sessions` concurrent sessions, keeping KV state between turns so follow-ups only prefill new text. |
| **Batching** | 1 row per decode step. | Advances active sessions together in one batched step so model weights are read once for all of them (**continuous batching**). |
| **Sampling** | Always greedy (picks the highest logit), so repeated runs are deterministic. | Per-session sampling: temperature, top-k, top-p, min-p, presence and repetition penalties, and explicit RNG seeds. |
| **Transport** | Standard output (`stdout`). | `serve`: compact binary framing over ZMTP 3.1 (compatible with ZeroMQ `DEALER` clients). `serve-openai`: HTTP JSON and Server-Sent Events (SSE) matching the OpenAI Chat Completions API. |

---

## 2. Design Philosophy and Code Layout

### Control and Datapath

Zigferencer borrows an organizational principle from hardware design (specifically VHDL): separating the datapath from control.

- **Datapath modules** contain pure, stateless transformations: bytes into parsed metadata, input activations into output activations, host metrics into memory plans. They own no long-lived state and perform no I/O, so they can be tested directly without test gimmicks or hardware setup. The datapath lives in `src/ops/`, `src/ops_vulkan/shaders/`, `src/io/gguf/parser.zig`, `src/resolve/`, and most of `src/core/`.
- **Control modules** own mutable state and sequence calls to the datapath: KV caches, recurrent states, scratch buffers, GPU command buffers, thread pools, and active sessions. Control lives in `src/runtime/` and `src/serve/`.

A small set of process-wide services in `src/core/` hold state on purpose: logging (`core/utils/log.zig`), span tracing (`core/span.zig`), and hardware probing (`core/utils/hwinfo.zig`).

### Layered Dependency Graph

The codebase tries to enforce a strict one-way dependency hierarchy. Rather than relying on convention alone, `tests/tidy_test.zig` verifies these boundaries during `zig build test`:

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
    io -.->|"tokenizer reads the GGUF parser"| core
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

- `os/` holds every OS condition.
- `core/` holds tensors, dtypes, the limits, the KV plans, the model table, and
  the tokenizer.
- `io/` holds the GGUF parser and loader, the memory map, and the download.
- `ops/` holds the CPU kernels.
- `ops_vulkan/` holds the GPU kernels, the shaders, and the Vulkan device.
- `runtime/` holds the runners, the sessions, the CPU thread pool, and the GPU command recording.
- `resolve/` turns the flags and the host resources into a setup or a refusal. It holds the family table.
- `serve/` holds the scheduler, the engine, the KV residency pool, and the binary and OpenAI
  frontends.
- `cli/` holds the commands and the boot code that measures the host.
- `main.zig` is the release entry, and `dev/` holds the developer commands.

`make deps ARGS=dirs` prints the live directory graph with its import counts. `make deps ARGS=cycles` lists the directory and file cycles.

These rules hold across the repository:

1. Layer order: A production import reaches the same directory or a lower one, in the order `os/`, `core/`, `io/`, `ops/`, `ops_vulkan/`, `runtime/`, `resolve/`, `serve/`, `cli/`. `dev/` and the root files sit above all of them. `src/os/` reads only `std`, `builtin`, and its own files. Test code is exempt, and one import is a listed exception: the tokenizer reads the GGUF parser.
2. OS isolation: Only `src/os/` (plus `build.zig`, test blocks, and three explicit test/demo exceptions in `tests/tidy_test.zig`) branches on operating-system APIs (`std.os.linux`, `std.os.windows`, `std.posix`, `builtin.os.tag`, `builtin.target.os`).
3. Library independence: Engine directories never import `src/cli/` or `src/dev/`, never read CLI flags or environment variables, and never set process exit codes. Only three engine files write directly to standard streams: `core/utils/log.zig` and `io/download.zig` (`stderr`), and `ops_vulkan/gpu_profile.zig` (`stdout`).
4. Command isolation: Shared CLI building blocks (`args.zig`, `context.zig`, `flag_groups.zig`, `prompt.zig`, `select.zig`, `style.zig`, `boot/`) never import individual command handlers or `client/`, and commands never import each other.
5. Dev isolation: Nothing outside `src/dev/` imports files from `src/dev/`.
6. Socket isolation: In `src/serve/` and `src/cli/`, all socket reads and writes pass through `serve/timed_stream.zig` so timeouts and cancellation behave identically on Linux and Windows.

### Directory Map

| Directory | Responsibility | Starting Files |
| --- | --- | --- |
| `src/` | Package entry point, library re-exports, and CLI surface for `dev/`. | `main.zig`, `cli.zig` |
| `src/os/` | Platform abstractions for Linux and Windows. | `file_map.zig`, `host_memory.zig`, `socket_wait.zig`, `threads.zig` |
| `src/core/` | Shared data structures, limits, KV planning, model registry, tokenizer, tracing. | `tensor.zig`, `dtype.zig`, `limits.zig`, `kv_budget.zig`, `registry.zig`, `tokenizer/bpe.zig` |
| `src/io/` | Memory-mapped file I/O, GGUF parsing/loading, HTTPS model downloads. | `gguf/parser.zig`, `gguf/loader.zig`, `gguf/metadata.zig`, `gguf/card/`, `mmap.zig`, `download.zig` |
| `src/resolve/` | Pure boot-time decision logic: validates flags and host resources into a concrete plan or an early refusal. | `resolve.zig`, `device_placement.zig`, `family.zig`, `flags.zig` |
| `src/ops/` | CPU numerical kernels (scalar reference, and SIMD for AVX2 or NEON). | `naive.zig`, `simd.zig`, `simd_pf.zig`, `linear_simd.zig`, `attention_simd.zig`, `gdn.zig` |
| `src/ops_vulkan/` | GLSL compute shaders and Vulkan pipeline wrappers. | `shaders/*.comp`, `kernels.zig`, `kernels/*.zig` |
| `src/runtime/` | Forward-pass runners, decoder layer definitions, thread pool, sampler, prompt cache. | `cpu_runner.zig`, `gpu/fused_runner.zig`, `hybrid_runner.zig`, `llama_layer.zig`, `qwen_layer.zig`, `pool.zig`, `sampler.zig` |
| `src/serve/` | Multi-session scheduler, transport-agnostic engine, ZMTP binary wire, OpenAI HTTP API, KV residency. | `engine.zig`, `scheduler.zig`, `protocol.zig`, `zmtp.zig`, `openai/http_server.zig`, `residency.zig`, `prefix_manager.zig` |
| `src/cli/` | User-facing commands (`run`, `serve`, `serve-openai`, `client`, `fetch`, `list`, `inspect`, `info`). | `command.zig`, `run_cmd.zig`, `boot/serve_boot.zig` |
| `src/dev/` | Developer commands compiled into `zigferencer-dev` only. | `dev_command.zig`, `bench_model/bench_model_cmd.zig`, `gpu_selftest/gpu_selftest_cmd.zig` |
| `tests/` | Integration tests against real GGUF files plus repo-wide lint tests. | `snapshot_smollm2_test.zig`, `*_equivalence_test.zig`, `tidy_test.zig` |
| `tools/` | Micro-benchmarks, correctness gates, profiler helpers, shader style linter. | `bench.zig`, `gate.py`, `shader_lint.zig`, `simd_probe.zig` |

### Core Data Types

Understanding a handful of central types makes most of the codebase immediately readable:

| Type | Location | Role |
| --- | --- | --- |
| `Tensor` | `core/tensor.zig` | Non-owning view over a tensor: dtype, rank, shape, byte strides, a byte slice pointing directly into the memory-mapped GGUF file, and the `input_rotation` mark of a folded matrix. |
| `ModelCard` | `io/gguf/loader.zig` | Architectural metadata parsed from GGUF: model family, layer/head dimensions, context length, RoPE settings, EOS token, optional GDN parameters, the count of next-token blocks after the trunk, the optional Hadamard rotation of a folded file, the optional mixture-of-experts parameters (`MoeParams`), and the optional Inkling-2 parameters (`InklingParams`: the loop, the window layers, and the relative bias). Each params type lives in a file of `io/gguf/card/`. |
| `Vocab` | `core/tokenizer/vocab.zig` | Immutable token strings, BPE merge ranks, special tokens, and byte tables built once at load time. |
| `EngineFlags` | `resolve/flags.zig` | Shared runtime flags (`--kv-dtype`, `--max-seq`, `--gpu-layers`, `--threads`, `--thinking`). |
| `Resources`, `BootPlan`, `Refusal` | `resolve/resolve.zig` | Host measurements collected once at boot (`Resources`), and the pure decision result: either a validated boot plan (`BootPlan`) or a structured refusal before large allocations occur. |
| `KvPlan`, `LayerSplit` | `core/kv_budget.zig` (defined in `kv_budget/kv_plan.zig` and `kv_budget/layer_split.zig`) | Exact slot count, sequence window, and byte reservations in VRAM and host RAM; `LayerSplit` adds the CPU/GPU layer boundary for hybrid runs. |
| `StepRow` | `runtime/step_row.zig` | One unit of forward-pass work: `(slot, token, position, want_logits, draft)`. Every runner executes slices of `StepRow`. |
| `Request`, `OutEvent` | `serve/event.zig` | Transport-independent messages passed between protocol adapters and the serve scheduler. |

---

## 3. Build Configuration and Compile-Time Specialization

Zigferencer uses Zig's build system (`build.zig`) to produce two executables from the same engine module (`src/main.zig`):

- `zigferencer` (`zig build`): the release binary containing the 8 user commands (`list`, `fetch`, `inspect`, `info`, `run`, `serve`, `serve-openai`, `client`).
- `zigferencer-dev` (`zig build dev` or `zig build install dev`): adds developer commands (`bench-model`, `bench-serve`, `bench-swap`, `bench-decode-host`, `gpu-selftest`, `tokens`, `serve-demo`, `dispatch-list`, `compare-logits`, `dump`). Because both binaries compile the same engine module with the same target and optimization mode, benchmark numbers match release execution.

External Zig packages can also import the engine library via `dep.module("zigferencer")`.

### `-Druntime` and `-Dops-backend`

Kernel selection happens at compile time along two options:

1. `-Druntime=cpu|vulkan` controls what the binary depends on and compiles:
   - `cpu` links no libc and needs only the Zig 0.16 toolchain, producing a static binary.
   - `vulkan` pulls the lazy `vulkan-zig` binding generator, compiles `src/ops_vulkan/shaders/*.comp` with `glslc`, and embeds the resulting SPIR-V blobs directly into the executable via `@embedFile`. The binary never links `libvulkan` at build time. It opens the system Vulkan loader dynamically at runtime (`ops_vulkan/vulkan_loader_library.zig`), allowing Linux hosts to cross-compile Windows GPU binaries. (On Linux, `-Druntime=vulkan` links `libc` because the Vulkan loader uses `dlopen` and C thread-local storage.)
2. `-Dops-backend=auto|naive|simd|simd_pf|vulkan_fused` selects the active kernel implementation:
   - `naive`: scalar Zig reference kernels. Every other backend is validated against it.
   - `simd` / `simd_pf`: vector kernels for AVX2 + FMA or NEON (`simd_pf` adds software prefetching). `auto` selects `simd_pf` on `x86_64` targets with AVX2 and FMA and on `aarch64` targets with NEON, and `naive` otherwise.
   - `vulkan_fused`: records an entire forward step into a single Vulkan command buffer, keeping weights, KV cache, and scratch buffers resident in VRAM.

A third option, `-Dmatmul-input=f32|q8`, names the input form of the quantized matmuls and is orthogonal to the backend. `f32` is the default. Under `q8`, a matmul with a q8 kernel in the build reads its input as 8-bit values in blocks of 32 with one f32 scale each (`src/ops/q8_input.zig` holds the definition), and every other matmul keeps f32. One matmul has a q8 kernel: the IQ2_XXS expert gate-up of the Inkling-2 runner on `vulkan_fused`. The router, the expert downs, and the CPU runners keep f32. A q8 GPU build needs a device with the integer dot product, and it refuses expert frames. `run` logs the form at boot, and `info` prints it.

A GPU binary still needs CPU kernels: for hybrid CPU+GPU execution (`--gpu-layers N`) or fallback to CPU placement (`--gpu-layers 0`). Therefore, a GPU build resolves a companion CPU backend (`simd_pf` if supported by the target, otherwise `naive`).

```text
  -Dops-backend / -Druntime  ──>  build.zig (resolveOpsBackend)
                                         │
                                         v
                                   build_options
                                         │
            ┌────────────────────────────┴────────────────────────────┐
            v                                                         v
   CpuRunner / CpuLayerKernels                              FusedRunner (vulkan_fused)
   imports exactly one ops module:                          embeds SPIR-V directly
   naive.zig | simd.zig | simd_pf.zig                       via @embedFile
```

Because each op module declares its hardware requirements (`pub const requires: OpRequires` in `core/op_requires.zig`) and `build.zig` checks a hand-kept mirror of them against the compilation target, an unsupported backend fails at compile time instead of crashing with `SIGILL` at runtime.

### Shared Host/Shader Geometry

A common source of GPU bugs is mismatching tile sizes between host dispatch grids and shader code. Zigferencer keeps all tile values in one place: `src/core/limits.zig`. `build.zig` passes these constants to `glslc` as `-D` preprocessor defines (`ATTN_SPLIT`, `ATTN_D_MAX`, `ATTN_QUERIES`, `BM`, `BN`, `B_TILE`, `N_TILE`, `GRID_X`, `CSUB`, `W`, `DH`, `LDS_CAPACITY`, `OUTPUTS`, `HADAMARD_BLOCK`), and the host kernel wrappers read the exact same Zig constants. A shader fails compilation if a required define is missing (most through `#error`). Attention shaders that read KV cache compile twice from one source file (once for `f32` and once with `-DKV_F16`), so both precisions share identical arithmetic structure.

### Additional Build Flags

- `-Doptimize=Debug|ReleaseSafe|ReleaseFast`: `ReleaseSafe` keeps every `std.debug.assert` active and is used by `make test`; `ReleaseFast` strips assertions for measurements.
- `-Dtrace=true`: compiles in zero-overhead trace spans, per-op CPU timers, and hot log scopes (`layer`, `dispatch`, `token`). Disabled by default so normal builds pay zero instrumentation cost.
- `-Dllvm=true`: forces the LLVM backend so `lldb`/`gdb` can inspect local variables in `Debug` builds.

---

## 4. The Forward Pass: Models, Kernels, and Placements

### Supported Model Families

The GGUF header identifies the model architecture at load time, so one binary handles all three families without recompilation:

1. **Llama 3 family (`runtime/llama_layer.zig`)**: Runs models such as SmolLM2-135M and Llama-3.1-8B. Every decoder layer has two residual blocks:
   - **Grouped-Query Attention (GQA):** RMSNorm -> Q, K, V projections -> adjacent-pair RoPE (with optional Llama 3.1 frequency scaling factors) -> KV cache write -> causal attention -> output projection -> residual add.
   - **Feed-Forward Network (FFN):** RMSNorm -> Gate and Up projections -> SwiGLU activation -> Down projection -> residual add.
2. **Qwen3.5 hybrid family (`runtime/qwen_layer.zig`)**: Runs models such as Qwen3.5-2B and Qwen3.5-9B. Instead of using full attention in every layer, Qwen3.5 uses **Gated DeltaNet (GDN)** linear-attention layers for most of the stack, inserting a full-attention layer every `N` layers (`qwen35.full_attention_interval`, which is `4` in Qwen3.5-2B: 18 GDN layers and 6 full-attention layers).
   - **GDN layers** maintain a **fixed-size recurrent state** (`D x D` matrix per value head plus a short depthwise convolution ring of `conv_kernel - 1` inputs) that never grows with sequence length.
   - **Full-attention layers** add per-head Q/K RMSNorm, half-split (`neox`-style) RoPE, and a learned sigmoid output gate applied before `attn_o`.
   - **Next-token blocks:** a file can hold full-attention blocks after the trunk (`ModelCard.nextn_layers`). The CPU runner and the fused GPU runner run the first block to propose drafts (see [Draft Rounds](#draft-rounds)).
3. **Inkling-2 looped family (`runtime/inkling/`)**: Runs Inkling-2-Mini (`inkling2_loop`) on the CPU backends `naive`, `simd`, and `simd_pf`, and on the fused GPU runner (`InklingFusedRunner`). A token runs the prologue layers once, the core layers for `LoopParams.laps` laps, and the epilogue layers once. Each run of one layer is a **visit**, and Inkling-2-Mini runs its 24 layers as 48 visits.
   - **Attention:** no RoPE. A relative bias table with a sink logit (`ops/inkling.zig`, `biasTable` and `relBiasAttention`). K and V pass a short convolution of 4 taps. A window layer attends to the last `sliding_window` positions, and a global layer attends to all of them.
   - **Depth mix:** the inputs of the attention, of the FFN, and of the head mix earlier visit outputs with learned queries (`depthMix`). A lap past the first also reads messages from the lap before (`loopGate`, `loopControl`).
   - **Mixture of experts:** a sigmoid router with a selection bias picks the top `experts_used` of `experts` experts (`ops/moe.zig`, `routeTopK`). Each expert runs a fused gate-up matrix, the SiTU activation, and a down matrix.
4. **Qwen4 gated residual family (`runtime/qwen4/`)**: Runs Qwen4-35B-A3B (`qwen4exp`) on the CPU backends `naive`, `simd`, and `simd_pf` (`Qwen4Runner`), and on the fused GPU runner (`Qwen4FusedRunner`). A layer holds two units: the token mixer (a GDN layer or a full-attention layer) and a mixture of experts.
   - **Gated residual:** a row carries `streams` residual streams of the model width. Each unit reads a mix of the normed streams (the prologue: a down-inject linear, the rank mix, and an up linear with the stream mix) and writes its output back into each stream with its own inject weight (the epilogue). No plain residual add exists (`ops/gated_residual.zig`).
   - **Engram:** one layer adds a gated n-gram value to every stream before its first prologue. The host hashes the last tokens of a slot into the rows of a table (`ops/engram.zig`).
   - **Attention:** the gated attention. Up to `gated_attention.denseMaxPositions` positions the dense form equals the sparse form of the model. Past that bound each runner selects the positions of each row with the indexer (`ops/indexer.zig`). The CPU runner runs the dense kernels over the selected rows. The fused GPU runner selects on the device and reads the KV rows through the selection list.
   - **Mixture of experts:** a softmax router picks the top `experts_used` experts (`ops/moe.zig`, `routeTopKSoftmax`). Each expert runs K-quant gate, up, and down matrices, and a gated shared expert adds to the expert sum.

### The Layer Kernel Set Abstraction

Writing separate CPU and Vulkan forward loops for every model family would duplicate model topology across every backend. Instead, each model family writes its decoder layer once as `forward(comptime Kernels: type, kernels: *Kernels, layer: u32)`, calling a fixed set of 10 methods verified at compile time (`layer_kernels.assertLayerKernels`):

```text
                llama_layer.forward / qwen_layer.forward
                                   │
               ┌───────────────────┼───────────────────┐
               v                   v                   v
       CpuLayerKernels     FusedLayerKernels      LogKernels
    (executes ops.<fn>    (records dispatches    (dry-run: lists
     on CPU / thread       + barriers into one    the called ops
     pool)                 Vulkan cmd buffer)     and tests topology)
```

Using `LogKernels` to execute `Family.forward` lists the ops that a family calls, so a runner builds only the kernels of those ops, and lets unit tests verify every layer's op order, weight roles, and activation buffers with no GPU present. At `FusedRunner` initialization, a private kernel set of the bind pass runs the same `forward` to count the exact number of Vulkan descriptor sets each layer requires and bind them once at startup.

| Method | Layer Op(s) | Llama | Qwen3.5 Full Attn | Qwen3.5 GDN | CPU Execution (`CpuLayerKernels`) | Fused GPU Shaders (`FusedLayerKernels`) |
| --- | --- | :---: | :---: | :---: | --- | --- |
| `norm` | `attn_norm`, `ffn_norm` | yes | yes | yes | `ops.rmsnorm` | `rmsnorm` (`step`), `rmsnorm_batch` (other steps) |
| `project` | `attn_proj`, `o_proj`, `gdn_proj`, `gdn_out`, `gate_up_proj`, `down_proj` | yes | yes | yes | `linear_dispatch` on thread pool; first rotates the input once when a weight of the call carries an `input_rotation` (a Hadamard-folded file) | The kernels of the quant of each weight: `linear_<quant>_reduce` (1 row; Q8_0 also once per row up to `limits.max_batch` rows), `linear_q2_0_span` (Q2_0, 1 to `limits.max_batch` rows in one dispatch), `linear_<quant>_batch`, and `linear_<quant>_gemm` (Q8_0 and Q2_0, 64 rows or more), for Q8_0, Q2_0, and Llama Q4_0; `linear_f32_reduce` (every row in one dispatch, 8 load pairs in flight in each lane step) for the F32 GDN gates `ssm_alpha` and `ssm_beta`. A folded weight reads `x_norm_rotated` or an output that its producer rotated in place |
| `qkNorm` | `qk_norm` | no | yes | no | `ops.rmsnorm` per head | `qwen_qk_norm` |
| `rope` | `rope` | yes (adjacent) | yes (half-split) | no | `ops.ropeHeads` with precomputed base angles | `rope_multi` (`step`), `rope_multi_batch` (other steps) |
| `kvCommit` | `kv_commit` | yes | yes | no | Copy into slot, narrowing to `kv_dtype` | Optional `kv_commit_f16` narrow + `vkCmdCopyBuffer` |
| `attention` | `attention` | yes | yes | no | `parallel.attentionRowsTyped` + `attentionMerge` | `attention` / `attention_multi_stream` / `attention_batch`; a row past `attn_split_len` positions adds `attention_split` + `attention_merge` |
| `gate` | `attn_gate` | no | yes | no | `ops.sigmoidGate` | `sigmoid_gate` |
| `gdn` | `gdn` | no | no | yes | `ops.gdnStepKeyHead` on thread pool | `gdn_decode` (step/batch); prefill chunks run `gdn_chunk_conv` -> `gdn_chunk_scan` -> `gdn_chunk_norm` |
| `swiglu` | `swiglu` | yes | yes | yes | `parallel.swiglu` on thread pool | `swiglu` |
| `residual` | `mixer_residual`, `ffn_residual` | yes | yes | yes | `ops.residualAdd` | `residual_add` |

`qwen_layer.forwardNextToken` runs the next-token block on the same methods plus `pair` (op `nextn_pair`). `pair` norms the token embedding and the hidden row of the trunk into the two halves of the block input. `CpuLayerKernels` and `LogKernels` have it, and `FusedLayerKernels` does not.

The Inkling-2 family does not use the kernel set. A family `forward` calls each op of a layer once through the kernel set, and a layer reads only the residual of the layer before. An Inkling-2 token visits its layers more than once and mixes the outputs of earlier visits. So `InklingRunner` (`runtime/inkling/runner.zig`) calls the ops of `ops/inkling.zig` and `ops/moe.zig` and the linears itself, in the order of a visit plan (`runtime/inkling/visits.zig`). The plan is a table that `visitPlan` builds once from the card. For each visit it names the layer, the lap, the KV region, and every source of each depth mix, so the step keeps no list state across laps.

`InklingFusedRunner` (`runtime/inkling/fused_runner.zig`) is a runner beside `FusedRunner`, not a kernel set of it, because it walks the same visit plan. `fused_visit.zig` records the 48 visits into one command buffer, and every op runs over all the rows of the step. `fused_upload.zig` walks the device weights once, and the planner, the arena dry run, and the upload read that one walk. The dev command `dump` runs either runner: `--backend cpu` (the default) or `--backend gpu` on a fused build. On a file of a layer family, `dump` runs `CpuRunner` and writes `embed`, the two residuals of each layer (`attn_residual` or `mixer_residual`, then `ffn_residual`), `final_norm`, and `logits`. `--routes-out FILE` writes the router logits and the chosen experts of every row of every step, on either backend.

The Qwen4 family does not use the kernel set either, because a unit reads and writes every residual stream. `Qwen4Runner` (`runtime/qwen4/runner.zig`) is the definition of the family: it calls the ops in the order of the model. `Qwen4FusedRunner` (`runtime/qwen4/fused_runner.zig`) is a runner beside `FusedRunner` in the shape of the Inkling-2 one. `fused_layers.zig` records the layers into one command buffer in the order of the CPU runner. A unit is five dispatches around its token mixer or its experts: the down-inject matmul, the rank mix, the stream mix, and one epilogue that writes the unit output back and norms the streams for the next unit. The GDN step and the engram gate carry a state from row to row of a slot, so each takes one dispatch for each run of rows of one slot. The host writes the input row of each step row: the embedding, then the engram entries. `fused_upload.zig` walks the device weights once, and the boot figures, the arena dry run, and the upload read that one walk. Every routed expert lives in an expert frame (see [Expert Frames](#expert-frames)). `dump --backend gpu` runs this runner with the checkpoints of the CPU runner.

For a Hadamard-folded file, both runners also turn each embedding row into the primal basis on the host and rotate the input of `lm_head`. The fused runner rotates on the device, in the op that writes the input of a folded weight: one `hadamard_rotate` pass after the op. A norm rotates `x_norm` into `x_norm_rotated`, because the unfolded GDN gates read `x_norm`. The SwiGLU, the attention gate, and the GDN rotate their output in place, and the GDN then writes its value heads in the grouped order of the folded `ssm_out`. `runtime/gpu/rotation_plan.zig` names the rotating ops of each layer from the `forward` of the family and refuses a rotation that these kernels cannot apply.

### Steps and Rows

Every runner exposes one primary execution entry point: `stepBatch(rows: []const StepRow)`. Each `StepRow` specifies:

- `slot`: which KV/GDN session slot owns this token,
- `token`: input token ID,
- `pos`: sequence position in that slot, and
- `want_logits`: whether the caller needs output vocabulary scores for this row, and
- `draft`: whether the token is a draft of a draft round (default `false`).

Two ordering invariants keep execution simple and deterministic: rows belonging to the same slot appear adjacently in ascending position order (so GDN recurrence and KV commits happen in time order), and rows with `want_logits == true` form a contiguous suffix (so `lm_head` only computes logits for rows that need them, compacting results to `logits[0..n_logits * vocab_size]`).

- **Prefill** feeds a prompt as consecutive rows of one slot in chunks (`limits.cpu_prefill_chunk = 64` on CPU; up to `256` on Llama fused and `128` on Qwen fused). Only the final prompt row needs logits. Every runner skips the final norm, `lm_head`, and the logits readback on a chunk that a later chunk follows (`prefillBatchNoLogits`), and `stepBatch` skips them whenever no row asks for logits.
- **Decode** feeds one row per active session, each with `want_logits = true`.
- **Composed ticks in `serve`** place `[prompt chunk rows | active decode rows]` in a single `stepBatch` call so every weight matrix streams from memory once for both prefill and decode.

A core correctness invariant holds across all runners: **a row computed inside a batch receives the exact same inputs and produces the same output as that row computed alone.**

### Draft Rounds

A Qwen3.5 file with a next-token block, such as `Ternary-Bonsai-2.5-27B-Q2_0-mtp`, can decode in draft rounds on the CPU runner and on the fused GPU runner. The block proposes the next tokens, the drafts. The trunk then checks the pending token and all drafts in one `stepBatch`, and the loop keeps each token that the trunk picks itself. `generate.decode` takes the draft loop (`decodeDrafts`) when the runner declares `draftStep` and `commitDrafts` and its `draft_rows_max` is above 0. One draft round runs in four parts:

1. **Plan:** `draft_round.draftCount` takes the smallest of `--draft-max`, the room left in the window, and the room left under the token cap.
2. **Draft:** `draftStep` runs the block for one row, and the shared `lm_head` gives the draft logits. The host takes the argmax. The next draft step reads the output row of the previous one.
3. **Verify:** one `stepBatch` steps a verify run: the pending row, then one row with `draft = true` for each draft, all of one slot and all with logits. A step holds at most one verify run (`step_row.verifyRun`).
4. **Match and commit:** the loop picks a token from the logits of each row in order and emits it. It goes on to the next row only while the pick equals the draft of that row (`draft_round.onToken`). `commitDrafts(slot, matched)` then keeps the pending row and the matched drafts.

The draft rows never write the recurrent state of the slot. They step a second set of GDN slabs that the runner owns (`gdn_draft_state`, `gdn_draft_conv`), and the step keeps their GDN inputs (`gdn_draft_inputs`). For a partial match, the commit steps the kept inputs of the matched rows again on the slot slabs with the same GDN kernel. When all drafts match, it swaps the slab slices of the slot with those of the draft rows.

The fused GPU runner has the same form with device buffers. Each recurrent layer holds one more region after the last slot in its GDN state buffer and its conv buffer, and one device buffer keeps the GDN inputs of the draft rows. `draftStep` is one submit. On a partial match, `commitDrafts` is one submit that replays the kept inputs through the GDN kernel on the slot region. On a full match, it is one submit that copies the draft region into the slot region. A verify run holds at most `row_matvec_max` rows, so each row keeps the bits of a one-row step. A longer run returns `error.TooManyRows`. The KV rows of an unmatched draft lie above the position of the slot, and the next step writes them again before attention reads them. So the slot never rolls back, and between two draft rounds it holds the state of plain decode.

The CPU kernels give each row of a verify run the bits of its one-row step (`tests/qwen_draft_round_test.zig`). The fused kernels do the same through the span matvec (`tests/qwen_vulkan_draft_round_test.zig`). So a run with drafts emits the tokens and the logits of the same run with `--draft-max 0`, bit for bit. The drafts change only the count of trunk steps.

`--draft-max N` sets the drafts of each draft round on `run` and `bench-model`, from 0 to `limits.max_draft_rows`. The default on a file with a next-token block is `limits.draft_rows_default` (2) on the CPU runner and `limits.draft_rows_default_fused` (1) on the fused GPU runner. The default on any other file is 0. `--draft-max` sets either runner. A positive value on a file with no block refuses at boot. With drafting on, every trunk step also runs the block up to its KV commit, so each stepped position gets its block KV row. The hybrid runner refuses a draft row, so a hybrid boot decodes plain and logs one line. `serve` decodes plain on every runner, because a session blob holds no draft state. A run with `--prompt-cache` on the fused runner also decodes plain, with one line. A runner with drafting on refuses `evictSlot`, `restoreSlot`, `cloneSlotState`, and the other blob entries (`error.DraftingOn`).

### Placements: CPU, Fused GPU, and Hybrid

Combining the Llama and Qwen3.5 families with three execution placements yields six runner instantiations. The Inkling-2 family adds two runners, `InklingRunner` on the CPU placement and `InklingFusedRunner` on the whole-model GPU placement:

| Placement | Runner Type | Where Weights Live | Where KV / GDN State Lives |
| --- | --- | --- | --- |
| **CPU** | `CpuRunner(Family)` | Memory-mapped GGUF file | Host RAM (`KvCache` per slot) |
| **Fused GPU** | `FusedRunner(Family)` | Device-local VRAM arenas | VRAM regions (`KvStore`) + VRAM GDN slabs |
| **Hybrid** | `HybridRunner(Family)` | Layers `0..host_layers-1` mmap'd on host; layers `host_layers..L-1` + head in VRAM | Each tier stores KV/GDN state for its own layers |
| **CPU, Inkling-2** | `InklingRunner` | Memory-mapped GGUF file, with one 2-D view per expert matrix and no copy | Host RAM (two `KvCache` per slot: global regions and window rings) + one conv state per visit |
| **Fused GPU, Inkling-2** | `InklingFusedRunner` | Device-local VRAM arenas. The expert and head weights are split into planes at upload, and the Q8_0 projections of a visit are stacked into one matrix | VRAM: the global KV regions, the window rings, and one conv state per visit |

On a `vulkan_fused` build, `--gpu-layers` selects the placement: omitted runs all layers on the GPU (`FusedRunner`), `0` runs purely on the CPU without opening Vulkan, `N` puts the last `N` layers (plus final norm and `lm_head`) on the GPU, and `auto` places as many top layers on the GPU as free VRAM permits. A model with a Hadamard rotation runs on one tier only, because the GPU layers of a hybrid apply no rotation: a pinned split refuses at boot, and an `auto` split that does not hold the whole model on the GPU runs every layer on the CPU and logs one line. The Inkling-2 family has a GPU runner but no hybrid runner (`family.hasHybridRunner`), so `--gpu-layers` takes the whole model or none of it. `0` runs on the CPU. `auto` and a count of all the layers run the whole model on the GPU. A count between refuses with `SplitUnsupported` before a device opens. `auto` does not fall back to the CPU: a plan that does not fit the VRAM refuses at the preflight.

```text
  Hybrid placement (example: host_layers = 10 of 24)

  token ID ─> [ Layers 0..9 on CPU ] ──residual rows──> [ Layers 10..23 + final norm + lm_head on GPU ] ─> logits
                                      (1 host->device copy
                                           per step)
```

### The Q2_0 Span Matvec

A Q2_0 matrix on the GPU takes the span matvec (`linear_q2_0_span`) for 1 to `limits.max_batch` rows. The load interleaves the code words of each output in groups of 32 words, so the 32 lanes of a wave read 32 adjacent input vec4s with one load. Each wave owns 4 outputs and reads each input vec4 once for all 4. A matrix that has few outputs splits k into 1, 2, or 4 segments (`limits.spanSegments`) so that enough workgroups run, and an LDS tree adds the segments. The tree has a fixed shape for each segment count, so each row of a step has the bits of its one-row step. The shared skeleton is `span_body.glsl` (see `docs/gpu-rdna2.md`, section 7).

### Single-Submit Execution and the Decode Ring

A single decode step executes shader dispatches for every op of every layer. Submitting and waiting on each op individually adds one host synchronization per op to every token. `FusedRunner` instead records the entire step (host-to-device input copy, all layer dispatches and barriers, final norm, `lm_head`, and device-to-host logits copy) into one Vulkan command buffer, submits once, and waits once. Descriptor sets are bound once at runner initialization, and embedding lookup runs on the host directly from the memory-mapped GGUF file.

Recording every command of a step on the CPU still leaves the GPU idle if recording happens synchronously before each submit. For single-row decode (`run` and `bench-model`), `FusedRunner` uses a two-buffer **Decode Ring** (`runtime/gpu/decode_ring.zig`, state machine in `core/record_ring.zig`). Because the token embedding is written into a fixed host staging buffer and descriptor sets never change, a recorded command buffer depends only on `(pos, gpu_timestamp_level)`. While the GPU executes position `p`, the CPU speculatively records position `p + 1` into the second command buffer. When the next step arrives with a matching key, it submits immediately without recording. Any non-decode submission (or a key mismatch) invalidates the speculative buffer.

### Supported Matrix by Path

| Execution Path | Families | Supported Weight Quantizations | KV Cache Dtypes |
| --- | --- | --- | --- |
| CPU (`naive`, `simd`, `simd_pf`) | Llama 3, Qwen3.5 | `Q8_0`, `Q4_0`, `Q4_1`, `Q6_K`, `Q2_0` *(note: `simd`/`simd_pf` accelerate `Q8_0`, `Q4_0`, `Q2_0`, `Q6_K`, and `f32`. `Q4_1` falls back to the `naive` kernel parallelized across outputs)*. A file with a Hadamard rotation (`prism.hadamard.*` keys) runs here and on the fused GPU path | `f32`, `f16` |
| Fused GPU & Hybrid (`vulkan_fused`) | Llama 3, Qwen3.5 | Llama: `Q8_0`, `Q4_0`. Qwen3.5: `Q8_0`, `Q2_0`, and `f32` for `ssm_alpha` and `ssm_beta` only. The runner detects the quant of each matrix, so one model can mix the quants of its family. A Qwen3.5 file with a Hadamard rotation runs on the fused runner. A hybrid split of such a file refuses, and `--gpu-layers auto` runs it on the CPU when the whole model does not fit the VRAM | `f32`, `f16` |
| Fused GPU (`vulkan_fused`) | Inkling-2 | `Q8_0` (projections), `F32` (router), `Q2_0` (expert down), `IQ2_XXS` (expert gate-up), `IQ4_NL` (expert down), `Q6_K` (head) *(note: `kernels/planes.zig` splits the IQ2_XXS, IQ4_NL, and Q6_K blocks into planes at upload)* | `f32`, `f16` |
| CPU (`naive`, `simd`, `simd_pf`) | Inkling-2 | `F32`, `Q8_0`, `Q6_K`, `Q2_0`, `IQ2_XXS`, `IQ4_NL`, and `Q4_K` for the token table only *(note: `ops/quant_decode.zig` holds the IQ2_XXS, IQ4_NL, and Q4_K decodes. `ops/linear_simd.zig` holds the vector IQ2_XXS, IQ4_NL, and Q6_K linears. The Q4_K token table takes the scalar decode in every CPU build)* | `f32`, `f16` |

Activations are `f32` across all paths, and GDN recurrent states and Inkling-2 conv states remain `f32` regardless of `--kv-dtype`.

---

## 5. CPU Execution and Threading

### The Persistent Fork-Join Pool

Spawning threads or acquiring mutexes per matrix multiplication would dominate runtime on small models. `runtime/pool.zig` implements a persistent, allocation-free, lock-free fork-join thread pool where the calling thread always participates as worker `0`:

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

Each shared atomic counter (`ctl`, `claim`, `pending`, `sleepers`) occupies its own cache line (`align(std.atomic.cache_line)`) to prevent false sharing. The symmetric `seq_cst` store/load handshake between `ctl` and `sleepers` guarantees no worker can miss a wake-up between checking the epoch and entering `futexWait`.

### Threading Policy and Determinism

Three flags tune the pool (`runtime/thread_policy.zig`):

- **`--threads N`**: Defaults (`0`) to physical core count from OS topology capped at 8 (on dual-channel desktop RAM, decode saturates memory bandwidth around 4 to 8 threads, and prefill keeps gaining up to 8; a named value can go up to `limits.max_threads = 64`). A pure GPU placement gets 1 thread.
- **`--min-parallel-flops F`**: Operations below `F` FLOPs run inline on the caller without touching the pool, avoiding dispatch overhead on tiny layers.
- **`--spin-us N`**: How long workers spin before sleeping on a futex. Short spins let back-to-back ops in a decode step start immediately while letting idle servers sleep at 0% CPU.

Crucially, work-unit outputs never depend on which thread claims them or in what order:

- **Matrix products** partition output features into independent chunks (multiples of 4).
- **CPU Attention** divides a sequence into contiguous tiles (`limits.attn_cpu_tile = 2048`, up to `limits.attn_cpu_parts = 16` parts). Each worker computes one `(KV head group, part)` record; the caller merges parts in fixed ascending part order.
- **GDN** partitions by key head (along with its paired value heads), processing step rows in ascending time order per head.

As a result, changing `--threads`, `--min-parallel-flops`, or `--spin-us` produces bit-identical outputs on the CPU.

---

## 6. Memory Architecture and Upfront Planning

Inference engines fail badly when they allocate optimistically and hit out-of-memory halfway through loading gigabytes of weights or mid-conversation. Zigferencer computes a complete memory plan before allocating any runner buffers and refuses invalid configurations upfront with actionable diagnostics.

### The Planning Pipeline

Boot resolution (`src/resolve/` + `src/core/kv_budget.zig` and its files under `src/core/kv_budget/`) runs as a pure calculation over the parsed `ModelCard`, user flags, and host-measured free RAM/VRAM:

```text
  ModelCard (KV layers, heads, head_dim) + --kv-dtype ──> KV bytes per token
                                                                 │
  Default session budget (2 GiB run / 128 MiB serve)             │
     / KV bytes per token (rounded down to 256,                  v
       min 128, capped at model ceiling) ──> window  <── --max-seq (exact request, never silently shrunk)
                                                │
                 slot_bytes = window x kv_bytes_per_token + gdn_state_bytes
                                                │
           ┌────────────────────────────────────┴────────────────────────────────────┐
           v                                                                         v
  GPU Region Check (per-layer K/V buffer                                   VRAM & Host RAM Preflight
  <= maxStorageBufferRange, maxAlloc, 2^31 elems)                          (weights + KV + scratch + logits
                                                                           <= driver share of free VRAM;
                                                                            host KV + stages + blobs + prefix
                                                                           <= 7/8 of available RAM)
```

Two rules govern window sizing:

- **Default windows adapt:** When `--max-seq` is omitted, the planner derives a window from `limits.run_session_kv_bytes` (2 GiB) or `limits.serve_session_kv_bytes` (128 MiB). A registry entry can name the default window of a placement in its place: Qwen4 takes 16384 positions on the CPU runner. If a GPU buffer limit is tighter than the default, the planner shrinks the default window automatically to the widest multiple of 256 that fits. On the whole-model fused placement, a tighter VRAM budget also shrinks it to the widest window that fits.
- **Explicit `--max-seq` is a request:** If the user names `--max-seq`, the engine either honors it or refuses at boot and prints the largest window that would fit. Silently clamping a requested window would break clients sizing prompts against it. (When `--vram-slots` is also set, `--max-seq` acts as a cap on the VRAM-derived window, logging a warning if VRAM holds less.)

VRAM preflight reserves headroom for driver overhead, fragmentation, and staging buffers using `limits.vram_shares`: **7/8** of free VRAM (`VK_EXT_memory_budget`) on every driver but one, and **3/4**, a heuristic from one measured setup, on the WSL2 Vulkan-on-D3D12 (Mesa Dozen) translation layer. Host RAM preflight (`kv_budget.planRam`) checks against **7/8** of available host RAM.

### The 6-Axis KV Cache Layout

On the GPU, the KV cache is organized across six axes (`core/kv_index.zig`):

```text
  KV [K or V] [layer] [slot] [position] [KV head] [dimension]
     └──────┬───────┘ └──────────────────┬──────────────────┘
     One binding range             Indexed inside a shader as:
     ("region") per K/V      ((slot x window + pos) x n_kv_heads + kv_head) x head_dim + d
     of each attn layer
```

Visualized across layers and sessions:

```text
              K (layer 3)       K (layer 7)             V (layer 23)
            ┌─────────────┐   ┌─────────────┐         ┌─────────────┐
   slot 0   │             │   │             │         │             │
   slot 1   │             │   │             │   ...   │             │
   slot 2   │#############│   │#############│         │#############│  <── One session = one contiguous
   slot 3   │             │   │             │         │             │      stripe per attention layer
            └─────────────┘   └─────────────┘         └─────────────┘
             pos 0 ──> window-1
```

Each axis placement serves a concrete hardware constraint:

1. **K/V and layer outermost (regions):** A full KV cache can easily exceed a single Vulkan buffer limit (for example, Llama-3.1-8B at 131,072 positions holds 16 GiB of f16 KV). Splitting by `(K/V, layer)` means device buffer limits apply to one layer's K or V buffer rather than the entire cache.
2. **Slot before position:** Keeping one session's positions contiguous allows evicting a session to RAM or snapshotting a prefix cache entry with one range copy per region.
3. **Position before KV head:** Each token appends one contiguous KV row per layer, and attention scans positions sequentially.
4. **KV head before dimension:** Grouped-query attention reads one KV head at a time, walking contiguous dimensions in cache-line order.

On the CPU, Vulkan buffer limits do not apply, so `CpuRunner` places `slot` outermost (`KvCache` per slot) while preserving the same inner layout.

### Windowed KV of Inkling-2

An Inkling-2 slot holds one KV region and one conv state for each visit, not for each layer. The planner sizes it with the third KV shape, `kv_budget.KvShape.Windowed`, and `kv_cost.inklingCostVector` gives each layer the cost of its visits:

- A **global visit** keeps one KV row per position of the window, as the other families do.
- A **window visit** keeps a ring of `ring_rows` KV rows, and position `p` sits at row `p mod ring_rows`. The default ring is `KvShape.Windowed.ringRows(W) = W - 1 + limits.step_rows_max` rows for a window of `W`. A step of `B` rows of one slot writes `B` positions and reads down to `W - 1` positions below its first row, so with `ring_rows >= W - 1 + B` no write of a step lands on a row that the same step reads. The ring keeps its size at every window of the plan.
- A **conv state** keeps, for each of its 4 streams (K, V, the attention output, the MoE output), the 3 inputs before the current token in `f32`. The plan counts it as fixed bytes per visit.

On the GPU, `InklingFusedRunner` holds the same regions in VRAM. The global regions, the window rings, and the conv states are device buffers, and `kv_budget` plans them with the same cost vector. The weights are device-local too. The IQ2_XXS and IQ4_NL expert planes and the Q6_K head planes go through `kernels/planes.zig`, and the Q8_0 projections of a visit upload as one stacked matrix. The scratch of a step holds 128 rows (`rows_max`), 26 buffers in all. The preflight counts the global regions as KV and the rings and conv states as recurrent state. It refuses a plan past the live device-local budget before the first device allocation. A weight view past the reported storage range logs one line at upload.

A window ring has no position axis that a rewind can restore, and a conv state has none either. So `InklingRunner` and `InklingFusedRunner` step a slot only at its next position, and any other first position, a rewind included, returns `error.PositionNotNext`. The family entry sets `prompt_cache = false`.

A CPU runner that drafts holds more state: the draft GDN slabs, the kept GDN inputs, the hidden rows, the extra logits rows, and the KV region of the next-token block. `kv_cost.draftCost` sizes it, and the RAM plan counts it as `kv_budget.DraftCost`.

A fused runner that drafts holds the same kinds of state on the device: the block weights, the block KV, the draft region of each recurrent layer, the kept GDN inputs, the hidden rows, and the extra logits rows. `fused_drafts.vram` sizes it. The draft state is a term of the VRAM preflight and of its boot line. It is not a reservation of `KvPlan`, so the plan sizes the window without it. When the draft state does not fit beside the plan, the run decodes plain and logs one line that says so.

### Expert Frames

A mixture-of-experts model can hold more expert bytes than the card holds. Expert frames keep each expert of a layer in one frame. A frame in device memory is a device frame, and a frame in host-visible memory is a host frame. A kernel reads an expert from either tier, so the logits do not depend on the frame counts. `core/expert_frames.zig` holds the frame table of each layer and the pure function `planFrames`, which gives the frame counts from two byte budgets. `runtime/gpu/frame_store.zig` holds the bytes. No path learns a capacity from a failed allocation, because a failed host-visible allocation can remove the device.

A fused runner that declares the two static functions `residentVramBytes` and `frameNeeds` gets a frame preflight at boot. `residentVramBytes` gives the device bytes outside the frames. `frameNeeds` gives a `FrameNeeds` value: the bytes of one frame of each layer, the experts, the picks of one row, and the spare frames of each size class. The boot reads both before it opens a device, and `framesPreflight` of `resolve/device_placement.zig` runs on byte figures alone:

| `--expert-frames` | Device budget of the frames | Host budget | Refusal |
| --- | --- | --- | --- |
| `all`, or none on `run`, `bench-model`, and `dump` | every expert, plus the spare frames | none | `expert_frames_needed` when the need is past the plan line |
| `auto`, or none on `serve` | the plan line less the KV, the logits, the scratch, the resident weights, the tables, and one frame row | the host budget below | `expert_frames_short` for a short host budget, with a line that names the bound of the host budget. `expert_frames_kv` for a short device budget, with a line that names the KV of the slots and the flags that shrink it |
| `N` | `N` device frames per layer, plus the spare frames | a host frame for each other expert | `expert_frames_past_experts` for `N` past the experts |

`auto` keeps one frame row of the plan line free, because the runner checks its bytes against a second reading of the live budget. The refusal of a model that does not fit is one line before any allocation. It names the need with every expert on the device, the plan line, and `--expert-frames auto`. A plan prints the line `expert frames: device_frames= host_frames= device= host=`. `run`, `bench-model`, `dump`, `serve`, and `serve-openai` take `--expert-frames`. `bench-model` and `dump` also take the developer byte budgets `--expert-device-mib` and `--expert-host-mib`. On `serve` and `serve-openai` no flag is `auto`. The KV of every slot comes before the frames, so each slot takes device frames, and the plan line of a server also names the KV of its slots and the frames of one slot.

The host budget of the frames depends on the driver entry (`limits.host_frames_max`):

| Driver entry | Host budget |
| --- | --- |
| `other` | the lower of 7/8 of the free RAM (`limits.ramUsable`) less the RAM plan of the boot, and 7/8 of the free bytes of the host frame heap |
| `vulkan_on_d3d12` | the lower of those figures and `limits.host_frames_max_vulkan_on_d3d12` (7 GiB) |

The Inkling-2 fused runner declares no frame needs. It takes `--expert-frames N` and the byte budgets, plans its own frames at init, and refuses `auto`.

The Qwen4 fused runner declares its frame needs, and its expert kernels have the frame form alone. A file that fits the plan line gets a device frame for each expert. A frame holds the gate bytes and then the up bytes of its expert in one part, and the down bytes in the parts after it: a K-quant block of whole 32-bit words stays whole, and a Q6_K block splits into its planes. `runtime/gpu/frame_plans.zig` holds the sequence of the pending plans for both runners with experts: a step records the exchanges of the queued plans before its first dispatch, copies the route ids of each layer to a host stage at its end, and the host then queues the plan of each layer. After the fill the boot prints `expert frames: boot fill bytes= seconds=`. The runner holds at most `limits.max_batch` slots.

The counters of the frames count the rows, the picks, the host reads, the exchanges, the deferred host picks, and the refused and dropped plans. One exchange is one load and one eviction: a host expert moves into a device frame, and its victim moves into the host frame. `bench-model` and `dump` print the sums at the end. A GPU profile of `bench-model` times the exchanges of a step on the line `frame_exchange` and prints the counters of that step on the line `expert frames step:`. With `ZIGFERENCER_LOG=info,frames=debug`, each step logs one line of its counters. `bench-model --expert-exchanges off` keeps the frames of the boot fill, so two runs of one text give the value of the exchanges.

The policy of a table picks the host experts that take a device frame. The key of an expert is an aged count: one count for each pick, and every count halves after `half_life` steps. A host pick takes the frame of the device expert with the least key when its key is above `margin` times that key. A plan holds at most `spare_frames` pairs in each layer. A runner gives the policy of its family to `framesSetup`. The Qwen4 constants make the frames time of a decode token small: the host reads times the price of a host read, plus the exchanges times the price of an exchange. The fit replayed the routes of a prose, a code, and a chat text of Qwen4-35B-A3B through a copy of the control unit. Inkling-2 keeps the defaults of the control unit, because the fit read Qwen4 routes alone.

| Family | `half_life` | `margin` | `spare_frames` |
| --- | --- | --- | --- |
| Qwen4 | 128 | 6 | 8 |
| Inkling-2 | 64 | 2 | 8 |

The prices of the device of record: an RX 6800 XT on the AMD driver under Windows, Qwen4-35B-A3B UD-Q4_K_XL, `--expert-frames auto` with 134 device frames, decode steps.

| Price | Value | Source |
| --- | --- | --- |
| Host read of one frame | 58.7 us | the warm runs of one text with the exchanges on and off |
| Exchange of one pair | 191.6 us | four GPU profiles of one decode step, `frame_exchange` over 11 exchanges |
| Ratio of an exchange to a host read | 3.3 | |

### Why Fixed Slots (No Paged Attention Yet)

Each slot reserves its full `window` upfront, even for short conversations. Production engines like vLLM use **PagedAttention** (fixed-size memory blocks mapped through a per-session block table) to eliminate internal fragmentation and share prefix blocks across sessions without copying.

Zigferencer keeps contiguous fixed slots for now for three reasons:
1. Every CPU and GPU attention kernel assumes contiguous KV rows with no block-table indirection.
2. Deterministic split-and-merge reduction orders depend solely on sequence length, independent of block placement.
3. Whole-slot VRAM<->RAM eviction (`serve/residency.zig`) and prefix cache snapshots (`runtime/prompt_cache.zig`) provide multi-session scaling and prefix reuse with zero changes to attention kernels.

The cost is real: short sessions reserve a full slot's memory, and two sessions sharing a prefix hold separate copies in VRAM. Paged attention remains future work if whole-slot tiering proves insufficient.

### Concrete Worked Example: Qwen3.5-2B (`Q8_0`, `f16` KV)

The host has an AMD Ryzen 9 5950X with 32 GB of DDR4 and an AMD Radeon RX 6800 XT.
The GPU runs through Vulkan on D3D12 under WSL2.
Only the GPU `run` window depends on that driver. Totals round down, as the boot log prints them. Parts round to the nearest MiB.

Model geometry: 24 layers = 6 full-attention layers (2 KV heads x 256 dim) + 18 GDN layers (16 heads x 128x128 state + 3x6,144 conv ring). Tied embeddings/`lm_head` (515 MiB). Model ceiling: 262,144 tokens.

| Quantity | Value | How It Is Derived |
| --- | --- | --- |
| **Weights** | 1,908 MiB | 1,393 MiB layers + 515 MiB shared embedding/`lm_head` (file is 1,919 MiB with tokenizer metadata). |
| **KV bytes / token** | 12,288 B | 6 full-attn layers x 2 (K,V) x 2 KV heads x 256 dim x 2 B (`f16`). GDN layers store no KV. |
| **GDN state / slot** | 19.27 MiB | 18 GDN layers x (16 x 128 x 128 + 3 x 6,144) x 4 B (`f32`). Constant regardless of window length. |
| **`run` window (CPU)** | 174,592 | 2 GiB / 12,288 B = 174,762 -> rounded down to multiple of 256. Host RAM slot = 2,065 MiB (KV + GDN). |
| **`run` window (WSL2 GPU)** | 131,072 | Mesa Dozen reports `maxStorageBufferRange` = 128 MiB. One KV row is 2 x 256 x 2 B = 1,024 B, capping a region at 128 MiB / 1,024 B = 131,072 positions. Setting `$ZIGFERENCER_VK_STORAGE_RANGE` (or running on a native driver reporting 4 GiB) restores 174,592. |
| **`run` VRAM plan (GPU)** | 3,519 MiB | 1,908 MiB weights + 1,536 MiB KV (at 131,072) + 19 MiB GDN + 55 MiB scratch (23 MiB work buffers for 128 rows + 32 MiB split-attention scratch) + 1 MiB logits. |
| **`serve` default (4 slots)** | 10,752 window | 128 MiB / 12,288 B -> 10,752. 4 VRAM slots = 581 MiB; host RAM plan = 1,314 MiB (2 x 145 MiB swap stages + 1,024 MiB default prefix cache). |

By contrast, **Llama-3.1-8B** with `f32` KV has 32 full-attention layers (32 x 8 KV heads x 128 dim x 2 x 4 B = **262,144 B/token**, 21x more than Qwen3.5-2B `f16`), so the exact same budgets yield a `run` window of 8,192 and a `serve` window of 512.

When serving more conversations than fit in VRAM (`--max-sessions` > `--vram-slots`, or sized via `--kv-vram`), inactive sessions evict their written KV rows and GDN state to host RAM blobs via chunked staging buffers (`limits.swap_stage_chunk_bytes`). Host RAM is bounded by `--kv-ram`, and because an evicted blob is the sole copy of its conversation, the server never silently discards one. The Inkling-2 and Qwen4 GPU runners cannot evict a session, so `serve` refuses fewer slots than sessions on them at boot. (See `docs/gpu-rdna2.md` for native Windows vs. WSL2 Dozen driver limits.)

---

## 7. Multi-Session Serving

`serve` and `serve-openai` wrap the runner in a single-owner, non-blocking serving engine (`src/serve/engine.zig`).

### Threading Model and Backpressure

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

- One engine thread owns the scheduler, session table, residency manager, and runner. Frontend tasks never touch the runner; they only translate wire bytes into `Request` values and `OutEvent` values back into wire bytes.
- Non-blocking emission: The engine thread never blocks waiting for a slow client. If a connection's `out_queue` is full, the event parks in that session's single `pending_event` slot, and that session pauses until its writer drains and wakes the engine. All other active sessions keep decoding at full speed.
- Two comptime `Adapter` frontends share the same `ServeEngine`:
  - **Binary (`serve`, `serve/server.zig`):** ZMTP 3.1 (`ROUTER`/`DEALER` framing in `serve/zmtp.zig`) carrying versioned binary frames (`serve/protocol.zig`, 20-byte header + up to 64 KiB payload). Uses two tasks per connection (reader + writer) and allows one client connection to multiplex multiple long-lived sessions.
  - **OpenAI HTTP (`serve-openai`, `serve/openai/http_server.zig`):** Exposes `POST /v1/chat/completions` (buffered JSON or SSE streaming with UTF-8 split-codepoint holding and stop-string prefix buffering), `GET /v1/models`, and `GET /healthz`. Uses one task per connection; each request opens an ephemeral session, runs one turn, and closes it.

When ready, both servers print a machine-readable line to `stdout`: `READY tcp <address>` or `READY unix <path>`.

### Session Lifecycle and Continuous Batching

Each logical session in `serve/scheduler.zig` moves through four phases:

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

On every tick of the engine loop, `scheduler.tick`:

1. Expires any detached session leases past their deadline and retries parked events.
2. Finalizes stopped turns (emitting `done`).
3. Selects up to `--max-batch` (ceiling `limits.max_batch = 8`) ready `decode` sessions in round-robin order so no session starves when active sessions exceed batch width.
4. Selects at most one waiting `prefill` turn (oldest first) and sizes its chunk via `serve/prefill_chunk.zig`:
   - Default (unset `--prefill-chunk`): uses the runner's full prefill capacity when no session is decoding, or the spare decode slots (`--max-batch - n_decode`) when sessions are decoding, always granting at least 1 prompt row so continuous decode never starves a waiting prompt.
   - `0`: always spare rows. `N`: fixed `N` rows capped at runner capacity.
5. Calls `Residency.advance` -> `Sessions.advance` -> `runner.stepBatch([prompt chunk | decode rows])`. If a scheduled session is currently evicted to host RAM, `Residency` swaps an LRU resident slot out and restores it before the step (parking the row cleanly if RAM budget refuses eviction).
6. Samples each row with `want_logits` using its session's sampler state (penalties -> top-k -> temperature -> min-p -> top-p -> seeded draw, with exact radix-histogram full-vocab `top_p` when `top_k == 0` in `runtime/sampler.zig`).
7. Accepts tokens, enforces thinking budgets (`--thinking`, `--thinking-budget`: forces closing think tags into the session when budget expires), and emits events.

If a tick has no runnable rows, the engine thread sleeps on the request queue until a new request or wake-up arrives.

### State That Outlives a Turn

- **Prefix Cache (`serve/prefix_manager.zig` + `runtime/prompt_cache.zig`):** Turns starting at position 0 look up the longest cached token prefix. A hit restores KV and GDN state (and stored logits on an exact match, skipping prefill completely). Cold prefills at position 0 insert into an LRU RAM tier when prefill took more than 2x the restore time; `--prefix-disk` adds persistent disk backing (`$ZIGFERENCER_CACHE_DIR`), and `--preload FILE` warms the cache at boot. A runner that cannot copy a session out of its slot (the Inkling-2 runners and the Qwen4 GPU runner) keeps no prefix cache. The boot says so in one line, books no prefix bytes, and warns when `--kv-ram`, `--prefix-disk`, or `--preload` is set.
- **KV Tiers (`serve/residency.zig`):** Decouples logical sessions (up to `limits.max_logical_sessions = 128`) from physical VRAM slots (up to `limits.max_vram_slots = 128`) by swapping whole-slot blobs to and from host RAM.
- **Session Leases:** With `--resume-ttl > 0` (up to 1 hour), a binary client can attach a bearer lease (`session_keep`) so a session survives connection drops and can be reclaimed with `session_resume` (rotating the token). Under pressure, a new `open` with no free entry reclaims the detached lease with the earliest deadline.

### End-to-End Request Flows

```mermaid
sequenceDiagram
    participant C as Client (ZMTP / HTTP)
    participant A as Frontend Adapter
    participant E as ServeEngine + Scheduler
    participant R as Residency / Runner

    C->>A: generate frame / POST /v1/chat/completions
    A->>E: enqueue Request (bounded queue, cap 64)
    E->>E: tokenize (plain-text ranges protect special tokens)
    E->>E: prefix cache lookup (RAM / disk)
    loop Each Scheduler Tick (until EOS / max_tokens / cancel)
        E->>R: stepBatch([prompt chunk | active decode rows])
        Note over R: Evict/restore VRAM slots if needed
        R-->>E: compacted logits for want_logits rows
        E->>E: sample token + check think budget / stop rules
        E-->>A: non-blocking emit OutEvent (or park in cell)
        A-->>C: ZMTP token frame / SSE delta chunk
    end
    E-->>A: done event
    A-->>C: done frame / [DONE] SSE
```

---

## 8. Correctness, Determinism, and Verification

Every optimization in Zigferencer is gated by a layered verification suite:

- **Scalar reference (`naive`):** The SIMD backends and each GPU kernel struct declare their numerical tolerance relative to `naive` in `OpRequires`. `zig build bench` checks relative error on every kernel and flags failures.
- **Input forms:** A `-Dmatmul-input=q8` build keeps the bit rules inside the build: a row has the bits of that row alone, and a run repeats its bits. Its q8 kernels equal the scalar definition of `src/ops/q8_input.zig` bit for bit on the software device (`tests/vulkan_q8_input_test.zig`). Against an f32 build, the tests hold the logits inside a bound that adds the 8-bit rounding of each gate-up input to the f32 bound.
- **Per-kernel GPU checks (`zigferencer-dev gpu-selftest`):** Validates individual Vulkan shaders against CPU reference implementations on randomized shapes and inputs.
- **Cross-backend and thread-count token hashes (`tools/gate.py`):** `bench-model` computes an FNV-1a hash of the generated greedy token IDs. `gate.py` verifies matching hashes across:
  - `backends`: `naive`, `simd`, and `simd_pf`;
  - `threads`: `--threads` 1, 2, 4, and 8;
  - `hybrid`: CPU, fused GPU, and multiple hybrid `--gpu-layers` splits;
  - `deep`: long-context prompts exercising split attention.
- **Real-model snapshot and equivalence tests (`tests/`):** `snapshot_smollm2_test.zig` pins exact greedy output on a real GGUF file. The `*_equivalence_test.zig`, `serve_integration_test.zig`, and `openai_integration_test.zig` suites assert that a session decoded inside a multi-session batch produces the exact same tokens as when run alone.
- **Assertions vs. untrusted-input boundaries:** Internal invariants use `std.debug.assert` (checked in `Debug` and `ReleaseSafe`, stripped in `ReleaseFast`). External inputs (CLI flags, GGUF files, wire frames, HTTP/JSON bodies) always return typed errors in every build mode. Weight tensor shapes and vector dtypes are validated upfront (`runtime/weight_check.zig`), but no check scans weight values. A NaN or infinite weight that a CPU kernel reads stops a `ReleaseSafe` build at an assertion. In every other case the value reaches the logits, and the sampler returns `error.NonFiniteLogits`, as it does for a row that is all `-inf`.
- **Repo-wide structural tests (`tests/tidy_test.zig` & `tools/shader_lint.zig`):** Mechanically enforce layer import rules, OS/socket isolation, deterministic clock-pinned tests (no `sleep` calls in tests), and GLSL shader conventions. A separate build step checks the formatting (`zig fmt --check`), and `zig build test` runs it.

---

## 9. What calls what

This section follows one prompt through `run` and many prompts through `serve`.

### The parts


| Role | Part here | Directory |
| --- | --- | --- |
| Read the model file | `loader.load` maps the GGUF file and returns a `Loaded`: the `ModelCard` and the tensor table | `io/gguf/` |
| Turn text into tokens and back | the BPE tokenizer and the chat templates | `core/tokenizer/`, `core/chat.zig` |
| Plan the run | `resolve` picks the window, the KV type, the threads, and where the layers run | `resolve/` |
| Run the model | a runner: `CpuRunner`, `FusedRunner`, `HybridRunner`, or an own runner of the Inkling-2 or Qwen4 family | `runtime/`, `runtime/gpu/`, `runtime/inkling/`, `runtime/qwen4/` |
| Compute one op | the kernels | `ops/` (CPU), `ops_vulkan/` (GPU) |
| Hold the KV cache | the runner. Each session gets one fixed slot (section 6). A Qwen3.5 GDN layer keeps a fixed state matrix in place of KV rows. An Inkling-2 window visit keeps a ring of KV rows. | `runtime/` |
| Pick the next token | the sampler | `runtime/sampler.zig` |
| Batch many sessions | `Sessions` over the runner, and the scheduler over `Sessions` | `runtime/session.zig`, `serve/` |
| Talk to clients | `ServeEngine`, with a binary frontend or an OpenAI HTTP frontend | `serve/` |

### Backends and runners

The build option `-Dops-backend` and the flag `--gpu-layers` select the runner.

| Build and flag | Runner | One step |
| --- | --- | --- |
| `naive`, `simd`, `simd_pf` | `CpuRunner` | The CPU runs each op of each layer. A thread pool splits each large matmul by output (section 5). The KV cache is in RAM. |
| `naive`, `simd`, `simd_pf` and an Inkling-2 file | `InklingRunner` | The CPU runs each op of each visit over all rows of the step. The experts of the step run once each over the rows that select them. The KV rings and the conv states are in RAM. |
| `vulkan_fused` | `FusedRunner` | The runner records all the layers of the step into one Vulkan command buffer and submits it once. The weights and the KV cache stay in VRAM. The token ids go in, and the logits come back. |
| `vulkan_fused` and an Inkling-2 file | `InklingFusedRunner` | The runner records the 48 visits of the step into one command buffer. Every op runs over all rows of the step. The weights, the KV regions, the rings, and the conv states stay in VRAM. `--gpu-layers 0` takes `InklingRunner`, and a split refuses. |
| `vulkan_fused` and `--gpu-layers N` | `HybridRunner` | The CPU runs the first layers, and the GPU runs the last `N`. The hidden values of each row cross to the GPU once in each step. |

The model family (Llama or Qwen3.5) sets the layer code. One layer file runs on the CPU kernels and
on the GPU kernels (section 4). The Inkling-2 family has its own runners and visit plan in
`runtime/inkling/`, and the Qwen4 family has its own runners in `runtime/qwen4/`.

### The boot

Both commands boot the same way. `boot_resources.openModel` does steps 1 to 4.

1. Read the flags, and find the model in the registry.
2. Refuse a request that needs no file, for example `--thinking on` for a model with no think block.
3. Map the GGUF file. Check each weight against the model card.
4. Plan the window, the KV type, and the CPU threads from the free RAM.
5. On a GPU build, open the Vulkan device and plan again from the free VRAM, the driver, and the
   buffer limits.
6. Build the runner for the family and the placement. The runner allocates the KV slots. A GPU
   runner uploads the weights.

### `run`: one prompt

```
prompt text
  -> the chat template (with --chat) -> token ids
  -> prefill: one runner step for each chunk of prompt tokens
       the KV cache holds the prompt, and the step returns the logits of the last token
  -> decode: pick the token with the highest logit -> print its text
       -> one runner step with that token -> pick the next token ...
       until the end token or --max-tokens
```

`run` picks each token greedily. What changes with the backend:

- CPU: each step runs the layers on the thread pool. A prefill chunk is a batch of rows, so the
  weights stream once for the whole chunk.
- Fused GPU: a decode step uses two command buffers in turn. While the GPU runs one step, the CPU
  records the next one, so the record adds almost no time to a token. A Q8_0 or Q2_0 prefill chunk
  of 64 rows or more uses a tiled GEMM, and a shorter chunk uses the batch matvec. On the fused
  Qwen3.5 path, `--prompt-cache` restores the saved state of a known prompt prefix and skips its
  prefill.
- Hybrid: each step runs the host layers on the CPU, then the GPU layers.
- Drafts: on a file with a next-token block, the CPU runner and the fused GPU runner decode in draft rounds (section 4). The hybrid runner and `serve` decode plain.
  One verify step checks the drafts of the block, and the text equals that of `--draft-max 0`.

### `serve`: many sessions

```
client --request--> frontend tasks (one or two for each connection) --> request queue
                                                                        |
                                     engine thread: one scheduler tick
                                       take the new requests
                                       build one step: one decode row for each active session,
                                         and one prefill chunk of a waiting turn
                                       put each session of the step into a KV slot
                                       one runner step for all rows, then sample per session
                                                                        |
client <--tokens--- frontend task <------------ queue of the connection
```

- Each tick runs one runner step for all active sessions together. This is continuous batching.
  `limits.max_batch` caps the decode rows of a step, and `--prefill-chunk` sets the prefill rows.
- A session can outlive its KV slot. When the sessions outnumber the slots, `Residency` can move an
  idle session to a blob in RAM and back.
- A turn that starts with a known prefix restores the saved state of that prefix and skips its
  prefill.
- Each request brings its own sampling settings and seed.
- `serve` uses a binary protocol, and `serve-openai` uses the OpenAI chat API over HTTP. Both run
  the same engine. Only the frontend tasks differ.
- On the fused GPU path, each step records and submits its own command buffer. Two to
  `limits.max_batch` decode rows take the one-row kernel of a Q8_0 or Q2_0 matrix once per row, so
  each row keeps the bits of a one-row step. A Q8_0 or Q2_0 chunk of 64 rows or more uses the GEMM.

The engine is a stack of generic types: `ServeEngine` over a `Scheduler`, over `Residency`, over
`Sessions`, over the runner. Each type uses the members of the type below it by name, and the
build stops when a member is missing. `runtime/runner_surface.zig` lists the members that a runner
must have.

### `bench-model`

`bench-model` boots like `run`, runs the same prefill and decode with a fixed prompt, and prints the
time to the first token, the time between tokens, and a hash of the tokens. `--runs` repeats the
turn on one runner. With drafts it also prints the match rate, the tokens for each draft round, and
the time of the draft steps.

### What goes where

- A new model of a known family: one entry in the `models` table of `core/registry.zig`.
- A new model family: an `Arch` tag in `io/gguf/metadata.zig` and its row in `card_params` of
  `io/gguf/loader.zig`. Params of its own go in a card file in `io/gguf/card/`, with its key read
  and its checks. It also needs a layer file in `runtime/` such as
  `llama_layer.zig`, and one entry in `family.Of` of `resolve/family.zig`. A family that the
  kernel set cannot express gets a runner of its own, as `runtime/inkling/` and `runtime/qwen4/`
  do, and its entry sets `Fused` and `Hybrid` to `void` when it has no GPU runner.
- A new op in a layer: its name in `LayerOp` of `core/layer_op.zig`, and its call in
  `runtime/cpu_layer_kernels.zig` and `runtime/gpu/fused_layer_kernels.zig`, and its bind method in
  `runtime/gpu/fused_layer_bind.zig`.
- A new weight type: its tag and block geometry in `core/dtype.zig`, and its naive dequant, matvec,
  batch, and embedding case in `ops/naive.zig`. Its cases go in `runtime/linear_dispatch.zig`. On
  the fused GPU path it is one quant: a `WeightQuant` entry in `runtime/layer_kernels.zig`, its
  cases in `weightQuant` and `quantForms` of `runtime/gpu/matmul_kernel.zig`, a `Quant` entry in
  the `Quant` tables of `LinearReduce`, `LinearBatch`, and `LinearGemm` in
  `ops_vulkan/kernels/linear.zig` for each form that it has, its kernels in `MatmulKernels` of
  `runtime/gpu/fused_pipelines.zig`, and its upload in `runtime/gpu/fused_weights.zig`. A family
  reads it when its `fused_quants` names it, and the fused runner refuses it in any other family.
- A new tokenizer pre-split: a `PreType` tag and its table row in `core/tokenizer/vocab.zig`, and
  its split in `core/tokenizer/bpe.zig`. A name that the table does not hold refuses the file.
- A new CPU kernel: the scalar reference in `ops/naive.zig`. A SIMD form of the same name goes in
  `ops/simd.zig` and `ops/simd_pf.zig`.
- A new GPU kernel: the shader in `ops_vulkan/shaders/`, one row in a shader table, the embed
  and the name of its blob in the blob file of that table, a kernel struct in
  `ops_vulkan/kernels/`, and its pipeline in `runtime/gpu/fused_pipelines.zig`. The tables are
  `vulkan_shaders` of `build.zig` with the blob file `ops_vulkan/kernels/spirv.zig`,
  `q8_shaders` of `build.zig` with `ops_vulkan/kernels/spirv_q8.zig` for the q8 input form,
  `ops_vulkan/shaders/table_experts.zig` with `ops_vulkan/kernels/spirv_experts.zig` for the
  expert kernels, and `ops_vulkan/shaders/table_gated.zig` with
  `ops_vulkan/kernels/spirv_gated.zig` for the gated residual kernels. `build.zig` reads every
  table.
- A new boot decision or refusal: a function in `resolve/`, and its message in
  `cli/boot/boot_lines.zig`.
- A new flag: a field in the flag struct of the command. A flag of every boot goes in
  `EngineFlags` of `resolve/flags.zig`.
- A new command: one entry in `cli/command.zig`, or in `dev/dev_command.zig` for a developer
  command.
- A new serve request: a message in `serve/protocol.zig`, a case in `serve/event.zig`, and its
  case in `Scheduler.handle`. The OpenAI frontend maps its HTTP fields in `serve/openai/map.zig`.


---

## 10. Operating Notes

- **Always benchmark `ReleaseFast`:** A bare `zig build` produces a `Debug` build, which is much slower on the CPU. `make build`, `make run`, and `make bench` default to `ReleaseFast`; `make test` uses `ReleaseSafe`.
- **Compile-checking GPU code without a GPU:** Run `zig build check test-build bench-build -Druntime=vulkan -Dops-backend=vulkan_fused` (or `make ci-gpu`) to compile all shaders and GPU tests without executing them.
- **Filtering GPU tests:** Use `-Dtest-filter="<substring>"` to run one GPU test at a time; filtered tests never open a Vulkan device.
- **Environment variables:**
  - `$ZIGFERENCER_LOG`: runtime log filter without rebuilding (e.g., `info,runner=debug`, `warn`, `off`; grammar in `src/core/utils/log.zig`).
  - `$ZIGFERENCER_MODELS_DIR`: secondary model store (commands check local `models/` first, then this directory; `fetch` writes here when set).
  - `$ZIGFERENCER_CACHE_DIR`: disk directory for `--prefix-disk` (default `.prompt_cache`).
  - `$ZIGFERENCER_VK_STORAGE_RANGE`: overrides a driver's conservative 128 MiB `maxStorageBufferRange` when you have verified larger bindings work on that driver.
  - `$ZIGFERENCER_TRACE_OUT` / `$ZIGFERENCER_TRACE_SPANS`: Perfetto trace output when built with `-Dtrace=true` (see `docs/profiling.md`).
- **Debugging:** `make debug` and `make debug-test` build with `-Dllvm=true` for `lldb` and `gdb` (see `docs/debugging.md`).

---

## Appendix: Glossary

| Term | Definition |
| --- | --- |
| **Adapter** | Comptime transport interface in `serve/engine.zig` implemented by the ZMTP binary server (`serve/server.zig`) and OpenAI HTTP server (`serve/openai/http_server.zig`). |
| **Backend** | Compile-time kernel implementation selected by `-Dops-backend` (`naive`, `simd`, `simd_pf`, `vulkan_fused`). |
| **Blob** | Serialized host-RAM copy of one evicted session's KV rows (and GDN state on Qwen3.5). |
| **Continuous batching** | Combining decode rows of active sessions with a prompt chunk of a waiting session into a single forward pass (`stepBatch`). |
| **Decode** | Autoregressive generation phase: produces one new token per active session per step (memory-bandwidth bound). |
| **Decode ring** | Two alternating Vulkan command buffers in `FusedRunner` (`runtime/gpu/decode_ring.zig`) that overlap recording step `p + 1` with executing step `p`. |
| **Draft round** | One turn of the draft loop on the CPU runner or the fused GPU runner: the next-token block proposes up to `--draft-max` tokens, one verify step checks them, and `commitDrafts` keeps the pending row and the matched drafts (`runtime/draft_round.zig`). |
| **Forward pass** | Running a batch of input rows through all decoder layers, final norm, and `lm_head` to produce logits. |
| **Gated DeltaNet (GDN)** | Linear-attention mixer used in most layers of Qwen3.5; maintains a fixed-size `D x D` recurrent state per value head and a short convolution ring instead of a growing KV cache. |
| **GGUF** | Binary model format bundling metadata, tokenizer vocabulary, and quantized weight tensors in one file. |
| **KV cache** | Stored key and value vectors from earlier positions so attention layers avoid recomputing them during decode. |
| **Layer kernel set** | The 10-method interface (`norm`, `project`, `qkNorm`, `rope`, `kvCommit`, `attention`, `gate`, `residual`, `swiglu`, `gdn`) called by `llama_layer` and `qwen_layer`. |
| **Logits** | Raw unnormalized vocabulary scores emitted by `lm_head` before sampling. |
| **Model ceiling** | Maximum sequence length allowed for a model: its GGUF context length capped by `limits.max_model_ctx` (262,144) and the ceiling that the registry window rule names for the placement: the CPU runner, or the fused GPU runner. |
| **Next-token block** | A full-attention layer after the trunk of a Qwen3.5 file that predicts a next token from a token and the hidden row of the trunk at the position before it. The CPU runner and the fused GPU runner run it to propose the drafts of a draft round. |
| **Placement** | Where a model's layers execute: `cpu`, `fused` (all GPU), or `hybrid` (CPU prefix + GPU suffix). |
| **Prefill** | Initial prompt-processing phase, executed in chunks of tokens (compute/throughput bound). |
| **Prefix cache** | LRU cache storing KV/GDN state after a prompt prefix so repeated system prompts skip cold prefill. |
| **Region** | One storage-buffer binding range holding either K or V of one full-attention layer for all slots. Regions pack into a few buffers. |
| **Row (`StepRow`)** | One `(slot, token, position, want_logits, draft)` item inside a forward-pass batch. |
| **Runner** | Stateful controller (`CpuRunner`, `FusedRunner`, `HybridRunner`, `InklingRunner`, or `InklingFusedRunner`) that executes `stepBatch` for one model family on one placement. |
| **Slot** | Pre-allocated KV storage (plus GDN state on Qwen3.5, and conv states on Inkling-2) for one resident session up to `window` positions. |
| **Token hash** | FNV-1a hash of generated greedy token IDs used by `tools/gate.py` to verify cross-backend and cross-thread parity. |
| **Visit** | One run of one physical layer in one lap of an Inkling-2 token. Each visit owns its KV region and its conv state (`runtime/inkling/visits.zig`). |
| **Window** | Maximum sequence length allocated per slot (`--max-seq` or derived from the session KV byte budget). |
