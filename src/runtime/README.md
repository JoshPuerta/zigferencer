# Runtime

This directory holds the control units of the engine. Each module owns mutable state or sequences
the pure ops of `ops/` and `core/`: the KV slabs, the recurrent slabs, the scratch buffers, and the
GPU command-buffer recording. The values that cross its edges carry no storage. A `Loaded` model
comes in, and token ids go out.

## Files

### The forward pass

| File | Holds |
| --- | --- |
| `llama_layer.zig` | The Llama decoder layer: `forward` over a kernel set, and the rules of the family. |
| `qwen_layer.zig` | The Qwen3.5 decoder layer, with its GDN and full-attention layers, and the rules of the family. |
| `layer_kernels.zig` | The vocabulary of a layer kernel set, and the build-time check of its methods. |
| `cpu_layer_kernels.zig` | `CpuLayerKernels`, the kernel set that computes each layer op on the CPU. |
| `cpu_runner.zig` | `CpuRunner(Family)`, the CPU forward pass of one family, and the coherence reference. |
| `hybrid_runner.zig` | `HybridRunner(Family)`, the CPU runner of a family over the host layers and its fused runner over the GPU layers. |
| `step_row.zig` | `StepRow`, the batch row every runner steps. |
| `probe.zig` | The comptime dump hook of a runner step. Every product build takes `NoProbe`. |
| `kv_cache.zig` | `KvCache`, the static KV slab of a CPU runner. |

### The Inkling-2 runner

| File | Holds |
| --- | --- |
| `inkling/runner.zig` | `InklingRunner`, the CPU forward pass of an Inkling-2 file: the visits, the KV regions and rings, the conv states, the experts, and the head. |
| `inkling/visits.zig` | `visitPlan`, the table of the visits of a card that the step walks, with the depth sources of each mix. |
| `inkling/weights.zig` | The check of the weights against the card, the binding, and the zero-copy expert views. |
| `inkling/checkpoint.zig` | `Checkpoint`, the checkpoints of the Inkling-2 step on the CPU and on the GPU. |
| `inkling/fused_runner.zig` | `InklingFusedRunner`, the GPU forward pass of an Inkling-2 file: the device weights, the KV regions, rings, and conv states, and one command buffer per step. A runner beside `FusedRunner`, because it walks the visit plan. |
| `inkling/fused_visit.zig` | The device step: the scratch, the descriptor sets of each visit, and `recordStep`, which records the 48 visits in the order of the plan. |
| `inkling/fused_upload.zig` | The walk over the device weights. The byte sum of the planner, the arena dry run, and the upload read the one walk. With the expert home `on_demand`, the expert matrices fill the frame store. |

### The Qwen4 runner

| File | Holds |
| --- | --- |
| `qwen4/runner.zig` | `Qwen4Runner`, the CPU forward pass of a Qwen4 file on each CPU backend: the residual streams, the KV regions, the GDN and engram states, the experts, and the head. |
| `qwen4/weights.zig` | The weight table of a Qwen4 file: the roles, the layers that hold them, their dims and dtypes, and the check against the card. |
| `qwen4/checkpoint.zig` | `Checkpoint`, the checkpoints of the Qwen4 step on the CPU and on the GPU. |
| `qwen4/fused_runner.zig` | `Qwen4FusedRunner`, the GPU forward pass of a Qwen4 file: the device weights, the expert frames, the KV regions, the GDN and engram states, and one command buffer per step. A runner beside `FusedRunner`, with no layer range. |
| `qwen4/fused_layers.zig` | The device step: the scratch, the kernels, the descriptor sets of each layer, and `recordStep`, which records the layers in the order of the CPU runner. |
| `qwen4/fused_upload.zig` | The walk over the device weights. The byte sums of the boot, the frame shape of each layer, the arena dry run, and the upload read the one walk. Every routed expert fills the frame store. |

### CPU threads

| File | Holds |
| --- | --- |
| `pool.zig` | `Pool`, the fork-join pool of the CPU ops, and the spans of its work. |
| `parallel.zig` | The output-parallel matmul and the CPU attention dispatch on the pool. |
| `thread_policy.zig` | The threading `Policy` of a process: the host defaults and the thread flags of a command. |
| `cpu_ops.zig` | `ops`, the op backend module that `cpu_runner`, `cpu_layer_kernels`, and `linear_dispatch` read. |
| `linear_dispatch.zig` | `linearBatchDispatch`, the batched linear by weight dtype. |
| `cpu_profile.zig` | The per-op CPU decode profile, summed from the op spans. |

### GPU recording

| File | Holds |
| --- | --- |
| `gpu/fused_runner.zig` | `FusedRunner(Family)`, the GPU runner of one family: one command buffer per step. |
| `gpu/fused_layer_kernels.zig` | `FusedLayerKernels`, the kernel set that records each layer op into a command buffer. |
| `gpu/fused_layer_bind.zig` | The bind pass: it makes the descriptor sets of every layer op at init. Each bind method pairs with the record method of the same name in `gpu/fused_layer_kernels.zig`. |
| `gpu/fused_commands.zig` | `FusedCommands`, the command buffers, stages, and barriers of a fused runner. |
| `gpu/fused_weights.zig` | `WeightMemory`, the weight arenas of a fused runner and their upload through one host stage. |
| `gpu/frame_plans.zig` | `FramePlans`, the pending plans of the frame tables between the steps of a fused runner with expert frames, the route stage, and the counters. Both runners with experts call it. |
| `gpu/fused_head.zig` | `recordPlaneHead`, the plane head of a fused runner in chunks of rows. |
| `gpu/frame_store.zig` | `FrameStore`, the bytes of the expert frames of `core/expert_frames.zig`: the device frames, the host frames, the spare frames, the frame tables, the boot fill, and the record of the exchanges of a step. |
| `gpu/fused_pipelines.zig` | `Pipelines`, the kernels of a fused runner with their pipelines. |
| `gpu/decode_ring.zig` | `DecodeRing`, the two decode command buffers of a GPU runner. |
| `gpu/attn_record.zig` | The attention recorder of the fused and hybrid runners. |
| `gpu/dispatch_guard.zig` | The gate of the head counts that a fused kernel dispatches. |
| `gpu/qwen_gpu_guard.zig` | The load gate of the Qwen3.5 GPU kernels. |
| `gpu/matmul_kernel.zig` | The matmul rules of the fused runners: the quant of each weight, the forms of each quant, and the kernel of each matmul. |
| `gpu/fused_drafts.zig` | The draft state of a fused runner as pure sizes: the kept GDN inputs of a verify run, the hidden rows, and the device bytes. |
| `gpu/rotation_plan.zig` | The rotation plan of a model with folded weights: the ops of each layer that rotate their output, and the load gate of the rotation. |

### Conversation

| File | Holds |
| --- | --- |
| `session.zig` | `Sessions(RunnerT)`, the conversation slots over the KV slots of a runner. |
| `sampler.zig` | The greedy and the seeded sampling of one logits row. |
| `sampler_cut.zig` | The exact top_p cut over the full-vocab weights: the radix select and the zero pass. |
| `prompt_cache.zig` | `PromptCache`, the two-tier store of state snapshots. |
| `prompt_cache_disk.zig` | `DiskTier`, the disk tier of the prompt cache: the `.zkv` format, the namespace budget, and the prefix index. |
| `generate.zig` | The single-sequence decode loop, its draft loop, its `sink` boundary, and the prefill loop. |
| `draft_round.zig` | The control unit of a draft round: `draftCount` and `onToken`, pure functions with no state. |

### Boot checks

| File | Holds |
| --- | --- |
| `weight_check.zig` | `checkWeights`, the check of every weight against the card. |
| `tensor_lookup.zig` | The lookup of a weight by name over a `TensorRef` list. |
| `kv_cost.zig` | `costVector`, the per-layer KV size of a model card, and `draftCost`, the size of the draft state. |
| `runner_surface.zig` | `requireSurface`, the build-time check of the functions and fields of a runner. |

### Test support

| File | Holds |
| --- | --- |
| [`testing/`](./testing) | `test_fakes.zig`, the shared test windows, the canned-logits fakes, and `CannedLogitsRunner`, the minimal runner. `test_gguf.zig`, a tiny valid GGUF file of each family, written in memory for the tests. |
| `next_token_test.zig` | The tests of the next-token block on the CPU runner. |
| `inkling/reference_test.zig` | The f64 reference logits of the tiny Inkling-2 file, and the bound of the runner logits against them. |
| `qwen4/reference_test.zig` | An independent f64 forward pass of the tiny Qwen4 file, and the bound of the runner state and logits against it. |
| `qwen4/runner_test.zig` | The invariants of `Qwen4Runner` on the tiny Qwen4 file: batch rows, prefill chunks, threads, clones, resets, blob restores, and the window bound. |
| `qwen4/load_test.zig` | The tests of a Qwen4 model in shard files: one table over two shards, each split refusal, and the weight table. |

## How the pieces fit

A loaded model becomes a runner, a runner becomes a session pool, and the serving layer sits on top.
The runtime owns the middle of that chain.

| Value | File | Holds | Made by | Read by |
| --- | --- | --- | --- | --- |
| `Loaded` | `io/gguf/loader` | A `ModelCard`, a `TensorRef` list, and the mapped file | `loader.load` | Every runner, `resolve/family` |
| `KvPlan`, `LayerSplit` | `core/kv_budget` | The slots, the window, and the layer split | `resolve/resolve` | Every runner `init` |
| `StepRow` | `step_row.zig` | One `(slot, token, pos)` row of a batch | `Sessions`, `generate` | Every runner `stepBatch` |
| Decoder layer | `llama_layer.zig`, `qwen_layer.zig` | `forward`, which calls the ops of one layer on a kernel set, and the weight roles of the family | The files, as the `Family` of a runner | `CpuRunner`, `FusedRunner`, and their kernel sets |
| Layer kernel set | `cpu_layer_kernels.zig`, `gpu/fused_layer_kernels.zig` | One method for each kind of layer op, over the step rows | `CpuRunner`, once per step. `FusedRunner`, once per record call | `forward` of the decoder layer |
| `CpuRunner(Family)` | `cpu_runner.zig` | The weights, the KV slots, the recurrent slabs, and the scratch of the CPU | The `resolve/family` entry | `Sessions`, `HybridRunner`, `dev/dump` |
| `FusedRunner(Family)` | `gpu/fused_runner.zig` | The pipelines, the device buffers, the descriptor sets, and a `FusedCommands` | The `resolve/family` entry | `Sessions`, `HybridRunner` |
| `HybridRunner(Family)` | `hybrid_runner.zig` | A CPU prefix runner and a fused suffix runner | The `resolve/family` entry | `Sessions` |
| `InklingRunner` | `inkling/runner.zig` | The bound weights, the visit plan, the KV regions, the conv states, and the scratch | The `resolve/family` entry | `Sessions`, `generate`, `dev/dump` |
| `InklingFusedRunner` | `inkling/fused_runner.zig` | The device weights, the KV regions, the rings, the conv states, and the scratch of every visit | The `resolve/family` entry | `Sessions`, `generate`, `dev/dump` |
| `Qwen4Runner` | `qwen4/runner.zig` | The bound weights, the residual streams, the KV regions, the GDN and engram states, and the scratch | The `resolve/family` entry | `Sessions`, `generate`, `dev/dump` |
| `Qwen4FusedRunner` | `qwen4/fused_runner.zig` | The device weights, the expert frames and their tables, the KV regions, the GDN and engram states, the engram history, and the scratch of a step | The `resolve/family` entry | `generate`, `dev/dump` |
| `VisitPlan` | `inkling/visits.zig` | For each visit: the layer, the lap, the KV region, and the depth sources of each mix | `visitPlan`, once at init | `InklingRunner` |
| `KvCache` | `kv_cache.zig` | One flat K and V slab per slot | `CpuRunner` | `CpuLayerKernels` |
| `Sessions` | `session.zig` | The slots, the positions, the RNG, and the sampling params | `cli/boot/serve_boot`, `dev/` tools | `serve/residency`, `serve/scheduler` |
| `PromptCache` | `prompt_cache.zig` | State snapshots keyed by token prefix | `cli/run_cmd`, `serve/prefix_manager` | The same two |
| `DiskTier` | `prompt_cache_disk.zig` | One cache directory, one namespace budget, and the prefix index | `PromptCache.enableDisk` | `PromptCache` |
| `Pool` | `pool.zig` | The workers of the CPU ops | `cli/run_cmd`, `cli/boot/serve_boot` | `parallel`, the CPU runners |
| `Context` | `ops_vulkan/vulkan_ctx.zig` | The Vulkan device, queue, and command pool | `vulkan_runner.Runner`, `cli/boot/boot_resources` | Every GPU kernel |

The runners form a grid of three placements for two families. `resolve/family` names the six, and
two more for each family with an own runner: `InklingRunner` and `Qwen4Runner` on the CPU, and
`InklingFusedRunner` and `Qwen4FusedRunner` on the GPU. These families have no hybrid runner, and
`--gpu-layers` takes the whole model or none of it.

| Placement | Llama | Qwen3.5 |
| --- | --- | --- |
| CPU | `CpuRunner(llama_layer)` | `CpuRunner(qwen_layer)` |
| GPU, whole model | `FusedRunner(llama_layer)` | `FusedRunner(qwen_layer)` |
| CPU host layers, GPU layers | `HybridRunner(Llama)` | `HybridRunner(Qwen)` |

A decoder layer is written once and runs on both kernel sets. The runner supplies the state.

```
  llama_layer.forward(Kernels, kernels, layer)     the order of the layer ops
          |
          +--> CpuLayerKernels    CpuRunner(Family): computes each op over the step rows
          |
          +--> FusedLayerKernels  FusedRunner(Family): records each op into the command buffer

  HybridRunner(Family) = CpuRunner.initPrefix (host layers) + FusedRunner.initSuffix (GPU layers)
```

An entry of `resolve/family.zig` binds a family to its layer file and its three runners. A command
selects the entry with `family.Of(arch)` and stays generic below that point.

A model file reaches the serving layer through this chain.

```
  io/gguf/loader.Loaded  +  core/kv_budget.KvPlan (LayerSplit for a hybrid)
          |
          v
  runner.init            CpuRunner | *FusedRunner | *HybridRunner | an own runner of the Inkling-2 or Qwen4 family
          |   owns the KV and the recurrent state, takes StepRow rows in stepBatch
          v
  Sessions(Runner)       the conversations, the RNG, the sampling
          |
          +--> serve/residency.Residency   logical sessions over the physical slots
          |            |
          |            v
          |    serve/scheduler             one composed tick
          +--> generate.decode             the single-sequence CLI path
```

A snapshot leaves the runner as bytes and returns the same way.

```
  runner.evictSlot / snapshotPrefix --blob--> Residency (RAM ledger)
                                        \---> PromptCache (RAM tier, disk tier)
  runner.restoreSlot / restorePrefix <--blob-- the same two
```

On a GPU build, `Context` heads the stack. `cli/boot/boot_resources.openDevice` allocates the
`Context` of a fused runner in the arena, and the fused runner builds its kernels on it.
`ops_vulkan/vulkan_runner.Runner` allocates the `Context` of the per-op kernels. The per-op
pipelines of the `Runner` serve the benches and the GPU tests, and they do not run in fused
inference. A fused runner records a whole token through `attn_record` into the
buffers of its `DecodeRing`, and each buffer holds one `GpuProfile`. A hybrid composes the CPU
runner of a family with that path through the hidden-row entry points of the fused runner.

`parallel` and `pool` serve the CPU runners and the CPU half of a hybrid. `step_row` gives every
runner one batch value. The edge to `serve/` is one-way: `runtime/` imports nothing from `serve/`.
`serve/scheduler.zig` and `serve/residency.zig` import the `session` and `sampler` types, and
`serve/prefix_manager.zig` imports `prompt_cache`. The scheduler never calls a runner. It calls a
`Sessions` or `Residency` pool.

## The runner surface

`Sessions(RunnerT)` names no interface type. It reaches a runner through a duck-typed surface, and
`serve/residency.zig` reaches the swap hooks through `Sessions`. The table is that surface. Every
entry comes from a call site. A runner that satisfies the table composes with the session pool, the
serve residency, and the CLI decode loop with no further work.

| Declaration | Shape | The consumer that reads it | Carried by |
| --- | --- | --- | --- |
| `stepBatch` | `fn (*Self, []const StepRow) !void` | `session.advance`, the one row-assembly path under `feed` and `decodeBatch` | every runner |
| `step` | `fn (*Self, u32, u32) ![]f32` | `generate.decode` | every runner |
| `prefillBatch` | `fn (*Self, []const u32, u32) ![]f32` | `generate.prefillChunks` for `run` and `bench-model`, for the last chunk of the prompt. It passes chunks of slot 0 at consecutive positions. In `run`, the Qwen family entry takes the prompt cache loop | every runner |
| `prefillBatchNoLogits` | `fn (*Self, []const u32, u32) !void` | `generate.prefillChunks`, for every chunk but the last. It returns no logits | every runner. It skips the final norm, the `lm_head`, and the logits readback |
| `prefill_batch_max` | `u32` | the same loop, which cuts the prompt into chunks of at most this many rows | every runner |
| `maxStepRows` | `fn (*const Self) u32` | `Sessions.init` sizes the row scratch with it. `cli/boot/serve_boot` clamps the prefill chunk to it | every runner |
| `logits` | `[]f32` | `Sessions.init` derives the vocab stride from its length. `advance` and `copyFinalLogits` read the compact rows | every runner |
| `n_slots` | `u32` | `Sessions.init` sizes the session table. `Residency.init` reads it as the physical slot count | every runner |
| `max_seq` | `u32` | `feed`, `advance`, and `Residency.capacityRemaining` gate the window on it | every runner |
| `logitRowsMax` | `fn (*const Self) u32` | `Sessions.logitRows` | a runner that holds fewer compact logits rows than KV slots. Absent, the pool reads one row per slot |
| `has_recurrent_state` | `bool` | the compile-time check in `runner_surface.zig` | every runner, with the value of its family. True makes the two hooks below required by name. The hybrid copies the value of its CPU runner |
| `resetSlotState` | `fn (*Self, u32) void` | `Sessions.create`, `Residency.bringResident` | every runner. KV needs no scrub on reuse, a recurrent slab does, so the hook does nothing for a family without recurrent state |
| `cloneSlotState` | `fn (*Self, u32, u32, u32) void` | `Sessions.clone`, `Residency.clone` | a runner that forks a conversation. Its presence lights `can_clone` |
| `evictSlotBytesFor` | `fn (*const Self, u32) u64` | `Sessions.snapshotBytesFor`, `Residency.evictEntry`, the RAM ledger | a runner that serves |
| `evictSlot` | `fn (*Self, u32, u32, []u8) !void` | `Residency.evictEntry`, `Sessions.snapshotPrefix` | a runner that serves. Its presence alone lights `can_snapshot` |
| `restoreSlot` | `fn (*Self, u32, u32, []const u8) !void` | `Residency.bringResident`, `Sessions.restorePrefix` | a runner that serves |
| `commitDrafts` | `fn (*Self, u32, u32) !void` | the draft loop of `generate.decode`, after each verify run | a runner that takes draft rows. It brings `draft_rows_max` with it |
| `draftStep` | `fn (*Self, u32, u32, u32, DraftFrom) ![]f32` | the draft loop of `generate.decode`, once for each draft of a draft round | a runner that takes draft rows. Its presence and `commitDrafts` select the draft loop. A file with no next-token block gives a typed error |
| `draft_rows_max` | `u32` | the draft loop of `generate.decode`, as the most drafts of one draft round. Zero selects the plain loop | a runner that takes draft rows |
| `Checkpoint` | an exhaustive enum | the dev command `dump`, as the names of a dump | a runner with the probe entry: `CpuRunner`, `InklingRunner`, `Qwen4Runner`, `Qwen4FusedRunner` |
| `stepBatchProbed` | `fn (*Self, []const StepRow, probe: anytype) !void` | the dev command `dump`, with a file probe of `Checkpoint` | a runner with the probe entry. `stepBatch` is this step with `NoProbe(Checkpoint)` |

`Self` is the runner's own type, and every method takes a pointer to it. Each runner family declares
its own error set, so the table states the payload a method yields and never the set. The three
swap entries `evictSlotBytesFor`, `evictSlot`, and `restoreSlot` are one unit: the pools test for
`evictSlot` alone, so the sizing hook and the restore hook must arrive with it. The three draft
entries are one unit too: a runner that declares `draftStep` or `commitDrafts` must declare both
and `draft_rows_max` (`runner_surface.requireDraftHooks`). The two probe entries are one unit too:
`hasProbeEntry` needs both, and a `Checkpoint` without `stepBatchProbed` fails the build. The check
calls `stepBatchProbed` with `NoProbe(Checkpoint)`, because the probe argument is generic.
`InklingFusedRunner` declares `stepBatchProbed` with the Inkling-2 checkpoints and no `Checkpoint`.
So it is not a runner with the probe entry. `dump --backend gpu` names the GPU runner of an
Inkling-2 or a Qwen4 file directly.

`Sessions(RunnerT)` checks the entries it reads when a pool type is built. Every build that names a
pool, test fakes included, fails to compile on a drifted runner. Each entry of `resolve/family.zig`
calls `runner_surface.requireSurface` for its runners, `step` included. It checks every entry of the
table against the CPU runner of each family always, and against the fused and the hybrid runner of
each family on a `vulkan_fused` build. It checks that the fused and CPU runners read a `KvPlan` and
that the hybrids read a `LayerSplit`. It checks the recurrent-state marker on the Qwen runners and
on the Inkling-2 and Qwen4 runners, and its false value on the Llama family. A drifting runner therefore fails to
compile, not to serve.

## Rules

- **Static allocation after init.** The runtime sizes the KV slab, the recurrent state, the scratch,
  and the device buffers once. It reads the `ModelCard` dims and the plan value. Nothing grows per
  step. The ceilings live in `core/limits.zig`, and the loader rejects a model that exceeds one. The
  context is the exception: the loader caps it at the engine bound and logs it.
- **A runner takes its plan as a value.** `KvPlan` carries the slot count, the window, and the named
  byte reservations. `init` reads them and derives no shape of its own. The hybrid takes a
  `LayerSplit` in its place, which names the layer split and gives each tier its own KV reservation.
  A runner cannot outgrow the plan it was built with.
- **Batched output equals solo output, bit for bit on the CPU.** A `stepBatch` row sees exactly the
  inputs of its single-row call. The runner writes every row's K and V before any row
  attends. Same-slot rows arrive adjacent and ascending, so batch order is time order. The serve
  equivalence tests pin this.
- **Causality holds by construction.** Row `i` attends over `0..=pos_i`. No mask is patched in
  afterward.
- **Greedy tokens are equal across backends.** `sampler.greedy` is pure argmax, so the `bench-model`
  token hash gates every backend. The sampled path makes no bit-identity promise, because it goes
  through f32 `exp`. The gate stays greedy.
- **The decode stop is asymmetric, and the asymmetry is a value.** EOS and a full cache stop before
  the final step. A token-budget stop commits that token and surfaces it as pending, so the next
  turn prepends it. The rule lives once in `generate.decode` and once as the pending-token rule of
  `session.zig`.
- A GPU kernel needs a stable `Context` address. `boot_resources.openDevice` places the
  `Context` of a fused runner in the arena. `ops_vulkan/vulkan_runner.Runner` places the per-op
  bundle on the heap. The address never moves, and the fused runners rely on it.
- **The state crosses as bytes, never as a handle.** The snapshot `blob` a runner writes is opaque
  to `prompt_cache` and to the serve residency. A hybrid blob is one walk in whole-model order. The
  host prefix comes first and the device suffix after, so the byte order matches what a single-tier
  runner writes.
