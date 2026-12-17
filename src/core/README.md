# Core

This directory holds the values and the pure helpers that the other directories share: the tensor
view, the quant geometry, the static limits, the two memory planners, the expert frame planner, the
device KV layout, the split geometry of attention, what each backend needs from the target, the
model table, the chat wraps, the tool-call forms, and the trace spans. No module here owns engine
state, and what crosses its edges is a plain immutable struct. Four files touch the outside and
take an `Io` for it. `utils/log.zig` writes the diagnostics to stderr, `span.zig` writes the trace
file, `utils/hwinfo.zig` reads the host details through `src/os/`, and `registry.locate` checks a
path on disk.

## Files

| File | Holds |
| --- | --- |
| `tensor.zig` | `Tensor`, the byte view that crosses every op boundary. |
| `dtype.zig` | The GGUF types, their block geometry, and the KV element types. |
| `limits.zig` | The static engine limits. |
| `kv_budget.zig` | The two memory planners. |
| `kv_budget/slot_cost.zig` | What one KV slot costs, for the whole model and per layer. |
| `kv_budget/kv_plan.zig` | The slot plan, its caps, and its windows. |
| `kv_budget/layer_split.zig` | The layer split planner and the host RAM plan. |
| `kv_budget/swap_stage.zig` | The swap stage size, the chunk walk, and the copy clip. |
| `kv_budget/plan_text.zig` | The printed text of plans and refusals. |
| `kv_budget/test_anchors.zig` | The test fixtures that the planner files share. |
| `kv_index.zig` | The index algebra of the device KV cache. |
| `attn_split.zig` | The split geometry of GPU attention. |
| `attn_cpu.zig` | The part geometry of CPU attention. |
| `op_requires.zig` | What a backend needs from the target, and its tolerance. |
| `surface.zig` | The compile-time check of a declaration surface, and its text form for `docs/extending.md`. |
| `expert_frames.zig` | The frame table of one expert layer, the key that orders its experts, the exchange plans, and `planFrames`, the pure byte budget. |
| `registry.zig` | The table of known models and the paths of the model store. |
| `chat.zig` | The chat wrap of each model family, as a `Prompt` with its plain ranges. |
| `chat_format.zig` | The reply tags, the thinking rules, and the tool-call format of each chat family. |
| `tool_form.zig` | The text of the tool list and of the tool calls for each chat family, and the parse of the calls of a reply. |
| `chat_tools_test.zig` | The tests of the chat wrap with tools, calls, and results. |
| `tool_form_test.zig` | The tests of `tool_form.zig` over each call format. |
| `span.zig` | The trace sites, the per-thread span logs, and the flush. |
| `trace_file.zig` | The layout of the trace: names, tracks, slices, flows, and args. |
| `gpu_record.zig` | The GPU record and the host-clock mapping of its ticks. |
| `layer_op.zig` | The one list of op names, and the keys that a span and a GPU mark time. |
| `step_stats.zig` | The timers of a decode step. |
| `record_ring.zig` | The state of the decode record ring. |
| `test_fixtures.zig` | The path of a test model. |
| [`tokenizer/`](./tokenizer/README.md) | The BPE encoder and decoder. |
| [`utils/`](./utils/README.md) | The general services: time, log, host probe, Perfetto, property tests. |

## How the pieces fit

Most files here define a value that the other layers read, so the traffic flows outward. These are
the major values:

| Value | File | Holds | Made by | Read by |
| --- | --- | --- | --- | --- |
| `Tensor` | `tensor.zig` | A `GgmlType`, a shape, and a borrowed byte view | `io/gguf/loader` | `ops/`, `ops_vulkan/`, `runtime/` |
| `Model` | `registry.zig` | The paths, a `chat.Kind`, and the default `KvDtype` | The static table | `cli/`, `io/` |
| `KvPlan` | `kv_budget.zig` | The slots, the window, and the VRAM and RAM bytes | `kvPlan` | `resolve/`, `runtime/`, `cli/` |
| `LayerSplit` | `kv_budget.zig` | A layer split and the bytes of each side | `planLayerSplit` | `resolve/`, the hybrid runners |
| `Layout` | `kv_index.zig` | The shape of the KV regions | The GPU runners | `runtime/`, `ops_vulkan/` |
| `AttnPlan` | `attn_split.zig` | The split rows of one step | `attn_split` | `runtime/gpu/attn_record` |
| `OpRequires` | `op_requires.zig` | A target and a `Tolerance` | Each backend | `cli/info` |
| `HwCard` | `utils/hwinfo.zig` | The CPU, RAM, SIMD, and GPU of the host | `hwinfo` | `op_requires`, `cli/info` |

A model file becomes tensors:

```
  registry.Model --path--> io/gguf/loader --> Tensor per weight --> ops/, ops_vulkan/, runtime/
        |
        +--chat.Kind--> chat.zig wraps the prompt
```

A byte budget becomes the shape of the KV cache:

```
  resolve/resolve      the byte budgets
  runtime/kv_cost      KvCostVector         --> kv_budget --> KvPlan, LayerSplit
  limits, dtype        the ceilings, KvDtype                       |
                                                                   v
                       limits.BufferLimits  --> kv_index.Layout, attn_split.AttnPlan
                                                                   |
                                                                   v
                                                 the GPU runners, ops_vulkan/kernels
```

Inside the directory, `Tensor` reads `dtype` and `limits`, `Model` reads `chat` and `dtype`, and
`OpRequires` reads `hwinfo`. `record_ring` faces one consumer, `runtime/gpu/decode_ring`. `span` reads `trace_file` and `gpu_record`, and
`trace_file` reads `perfetto` and `gpu_record`. `span`, `trace_file`, and `gpu_record` read the op names of `layer_op`.

## Rules

- `Tensor` owns nothing and frees nothing. The storage, the map, the arena, the
  scratch and KV slabs, lives in the control layer.
- `dtype.hasBlockGeometry` names the wire types the two geometry functions can
  size. The loader asks it first and refuses the rest with a typed error. A file the engine
  cannot read fails at the trust boundary and never returns a wrong size in silence.
  `blockSize` and `bytesPerBlock` panic past that gate, which is a caller mistake, not
  untrusted input.
- The loader raises a typed error on a `limits` breach and never truncates in
  silence. The context is the one bound it caps: a file that declares more than
  `max_model_ctx` loads at that bound, and the log names both numbers. A
  relaxation is one edit here, and every site reads the same constant.
- A named window never shrinks. `kvPlan` refuses a named window past the model
  ceiling with `error.WindowExceedsCeiling`. Only a default window shrinks to fit
  the device, and the caller logs each cut with both numbers.
- Both planners are pure: no allocation, no device query, no I/O. One arithmetic
  therefore serves the plan and the preflight, and a test can replay it.
- `kvPlan` refuses a budget that cannot host one decode row with
  `error.KvVramBudgetTooSmall`. Where the slot ceiling cuts the count the budget
  holds, `KvPlan.slots_clamped` carries the witness, so the caller names the
  clamp instead of hiding it.
- `OpRequires.tolerance` is the numeric agreement against `naive`. `.bit_exact`
  means the output bytes match. `.relative = eps` means the largest per-element
  relative error stays at or under `eps`. `toleranceSatisfied` is the single
  decision function, and a claim tighter than the variant delivers fails the gate.
- A non-null `registry.locate` result is a guarantee that the file exists at that
  path, not a guess. The repository-local `models/` directory wins over the
  `$ZIGFERENCER_MODELS_DIR` store.
- The chat wraps are hand-coded per family, with no template interpreter and no
  dependency. They pair-validate against the special tokens the BPE encoder
  matches greedily.
