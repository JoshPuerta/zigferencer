# Tests

This directory holds the cross-module integration tests. A host without the model or without a
GPU skips the test, and the suite stays green.

## Files

| File | Holds |
| --- | --- |
| `snapshot_smollm2_test.zig` | The first greedy token ids of a fixed prompt on SmolLM2, Q8_0 and Q4_0. |
| `tokenizer_llama3_test.zig` | The `llama-bpe` ids against `llama-tokenize`. |
| `tokenizer_qwen_test.zig` | The `qwen35` ids and the added tokens against `llama-tokenize`. |
| `tokenizer_inkling_test.zig` | The `inkling2` ids and the `inkling` chat wraps against `llama-tokenize`. |
| `tokenizer_qwen4_test.zig` | The `qwen4` whole-token ids and the `chatml_qwen4` wrap on the Qwen4 vocab. |
| `gguf_smollm2_test.zig` | The `ModelCard` that `mmap`, the parser, and the loader build from SmolLM2. |
| `tokenizer_smollm2_test.zig` | The encode and decode round trip on the SmolLM2 vocab. |
| `chat_prompt_test.zig` | Request text that holds control strings, on the vocab of each chat family. |
| `chat_format_test.zig` | The render of each chat family against its template, and the reply tags against the vocab of each family. |
| `llama_prefix_runner_test.zig` | A Llama runner over a layer span against the whole-model runner. |
| `qwen_prefix_runner_test.zig` | The same for the Qwen runner, plus the blob of a prefix. |
| `llama_hybrid_residency_test.zig` | The swap blob of the Llama hybrid across two tiers. |
| `llama_session_equivalence_test.zig` | Batched decode against solo decode on the CPU Llama runner. |
| `qwen_session_equivalence_test.zig` | The same on the CPU Qwen runner, with the GDN state. |
| `qwen_draft_round_test.zig` | A verify run and its commit against plain steps on the CPU Qwen runner, byte for byte. |
| `draft_rig.zig` | The shared harness of the two draft round tests. Not a test. |
| `cpu_prefill_chunk_test.zig` | Chunked prefill against token by token, on both CPU runners. |
| `llama_vulkan_serve_equivalence_test.zig` | Batched fused Llama streams against solo CPU streams. |
| `qwen_vulkan_serve_equivalence_test.zig` | The same for the fused Qwen runner and its slot copy, and same-slot runs with logits on every row against single steps. |
| `llama_hybrid_serve_test.zig` | The serve stack over a mid split of the Llama hybrid. |
| `serve_integration_test.zig` | The binary wire against a live server: every client method. |
| `serve_resume_test.zig` | Session resumption over real sockets. |
| `client_compaction_test.zig` | A conversation past a small window, compacted and continued. |
| `zmq_interop_test.zig` | The serve wire against the system libzmq. |
| `openai_integration_test.zig` | The HTTP frontend over real sockets. |
| `serve_harness.zig` | The shared boot of the serve tests. Not a test. |
| `test_policy.zig` | The thread policy of the runner tests. Not a test. |
| `vulkan_device.zig` | The context of a Vulkan test, on the software device on request. Not a test. |
| `tidy_test.zig` | The source and script rules of the whole repository. |
| `vulkan_vec_add_test.zig` | `vec_add` on the GPU against the CPU. |
| `vulkan_linear_q8_0_test.zig` | The Q8_0, Q4_0, Q2_0, and F32 matmul kernels on the GPU against `naive` or a lane-order twin. |
| `vulkan_kv_commit_f16_test.zig` | The f16 rounding of the KV commit. |
| `vulkan_hadamard_rotate_test.zig` | The Hadamard rotation on the GPU against the CPU rotation, bit for bit. |
| `vulkan_gdn_head_order_test.zig` | The grouped head order of the GPU GDN kernels against the tiled order. |
| `qwen_vulkan_rotation_test.zig` | A Qwen file with folded weights on the fused runner against the CPU runner. |
| `qwen_vulkan_draft_round_test.zig` | A verify run and its commit against plain steps on the fused Qwen runner, byte for byte, and its picks against the CPU runner. |
| `vulkan_attention_test.zig` | GPU attention against the CPU reference, with the select form of the split attention. |
| `vulkan_prefill_kernels_test.zig` | The batched-prefill kernels at the Qwen shapes. |
| `vulkan_gdn_forms_test.zig` | The lanes form of the GDN decode kernel (`HEAD_LANES`) against the memory form, bit for bit. |
| `vulkan_moe_test.zig` | The router top k, the expert groups, and the grouped Q2_0, IQ4_NL, and IQ2_XXS expert linears against the CPU math and the f64 sums of the weights. |
| `vulkan_kquant_group_test.zig` | The grouped Q4_K, Q5_K, and Q6_K expert kernels over expert frames, at 1 row, at 2 to 7 rows, and in chunks of 8, against the f64 sums of the file weights, and the softmax router against the CPU router. |
| `vulkan_q6_k_head_test.zig` | The Q6_K head, with and without the softcap, against the f64 sums of the file weights. |
| `vulkan_q8_input_test.zig` | The q8 input form of `-Dmatmul-input=q8`: the epilogues and the IQ2_XXS linear against `ops/q8_input.zig`. |
| `vulkan_inkling_kernels_test.zig` | The Inkling-2 row kernels against `ops/inkling.zig`. |
| `vulkan_inkling_attention_test.zig` | The split and the merge of the Inkling-2 attention against `ops/inkling.zig`. |
| `vulkan_gated_residual_test.zig` | The gated residual kernels and the engram gate against `ops/gated_residual.zig` and `ops/engram.zig`. |
| `vulkan_indexer_test.zig` | The norm and the radix selection of the Qwen4 indexer against `ops/indexer.zig`. |
| `vulkan_expert_frames_test.zig` | The frame store: the device and the host frames, the exchanges, and the grouped kernels that read them. |
| `inkling_vulkan_runner_test.zig` | `InklingFusedRunner` on a tiny file of `test_gguf`: the logits inside the f64 bound, the picks against the CPU runner, and chunked prefill and a ring wrap bit for bit. |
| `inkling_vulkan_frames_test.zig` | `InklingFusedRunner` with expert frames against the same runner with every expert on the device. |
| `qwen4_vulkan_runner_test.zig` | `Qwen4FusedRunner` against `Qwen4Runner`, under and past the dense bound: the logits inside a bound, with equal picks and routes. |
| `qwen4_vulkan_frames_test.zig` | `Qwen4FusedRunner` with device and host frames and their exchanges against a device frame for every expert. |

## How the pieces fit

The files group by the invariant each one pins.

| Group | Files | Exercises | Needs |
| --- | --- | --- | --- |
| Load | `gguf_smollm2`, `tokenizer_smollm2` | `mmap`, the parser, the loader, `Vocab`, `bpe` | SmolLM2 |
| Golden ids | `tokenizer_llama3`, `tokenizer_qwen`, `tokenizer_inkling`, `tokenizer_qwen4` | `bpe` against llama.cpp, or against the merges of the file | Llama-3.1-8B, Qwen3.5-2B, Inkling-2-Mini, Qwen4-35B-A3B |
| Snapshot | `snapshot_smollm2` | The whole stack, as a short list of token ids | SmolLM2 |
| Runner boundary | `llama_prefix_runner`, `qwen_prefix_runner` | The runner over a layer span | the model of the runner |
| Batched is solo, CPU | `llama_session_equivalence`, `qwen_session_equivalence`, `cpu_prefill_chunk` | `Sessions` over a CPU runner | the model of the runner |
| Draft rounds | `qwen_draft_round` | `stepBatch` with a verify run, `commitDrafts`, and the draft loop of `generate.decode` | the tiny files of `test_gguf`, Qwen3.5-2B |
| Batched is solo, GPU | `llama_vulkan_serve_equivalence`, `qwen_vulkan_serve_equivalence`, `llama_hybrid_serve`, `llama_hybrid_residency`, `inkling_vulkan_runner`, `qwen4_vulkan_runner` | The fused and hybrid runners | a GPU, and the model or a synthetic file |
| Expert frames, GPU | `vulkan_expert_frames`, `inkling_vulkan_frames`, `qwen4_vulkan_frames` | The device frames, the host frames, and the exchanges | a GPU, no GGUF |
| Serve | `serve_integration`, `serve_resume`, `client_compaction`, `zmq_interop`, `openai_integration` | `Server`, `Client`, and the HTTP adapter | SmolLM2 or Qwen3.5-2B |
| Kernel gates | the other `vulkan_*` files | One `ops_vulkan` kernel family against its CPU reference, or one form of a kernel against another | a GPU, no GGUF |
| Rotation | `qwen_vulkan_rotation` | The fused runner on a synthetic file with folded weights against the CPU runner | a GPU, no GGUF |
| Draft rounds, GPU | `qwen_vulkan_draft_round` | `stepBatch` with a verify run, `commitDrafts`, `draftStep`, and the draft loop of `generate.decode` on the fused runner | a GPU, no GGUF |
| Repo rules | `tidy_test` | The source tree, the scripts, and the `Makefile` | none |

Four build arrays register the files, and the fixture is the shared dependency. The CPU files
reach the model through one load chain. The GPU files add a device probe in front. The kernel
gates skip the model and build synthetic inputs.

```
  build.zig: cpu_, vulkan_, fused_, q8_integration_tests[]   one addTest per file
                              |
                              v
                     zigferencer module
                              ^
  core/test_fixtures.path --> loader.load --> Loaded         miss: skip, or fail when the
                              |                              model store is set
      load, tokenizer:        +--> ModelCard, Vocab --> bpe
      snapshot, runners:      +--> family.Of(arch).Cpu | Sessions --> sampler
      serve:                  +--> Server(Sessions(Cpu)) <-- Client | libzmq | http client
      GPU runners:            device probe --> fused or hybrid runner against the CPU runner
      kernel gates:           device probe --> one kernel against its CPU op, with no GGUF
```

## Rules

- **A missing model skips the test.** Every model test takes its file from
  `test_fixtures.path` with the registry name of the model. That function finds the file
  under `models/` first, then under `$ZIGFERENCER_MODELS_DIR`. When neither holds the file
  and the variable is unset, the test returns `error.SkipZigTest`. When the variable is set, the
  test fails with `error.FixtureMissing` and names the two paths it searched.
  A machine that says where its models are must run every model test.
  A GPU test also skips when the device probe returns `NoVulkanDevice`,
  `InitializationFailed`, `IncompatibleDriver`, or `FeatureNotPresent`, and a
  fused or hybrid test also skips on `error.VramBudgetExceeded`. A test that opens its device
  through `vulkan_device.zig` takes the software device when `ZIGFERENCER_VK_SOFTWARE` is 1.
- **Run the Qwen tests in ReleaseSafe.** The Qwen3.5-2B fixture is about 2 GB.
  When the file is present, a Debug `zig build test` runs the Qwen runner tests
  for minutes. The gate runs the suite with `-Doptimize=ReleaseSafe`.
- **Tests run at fixed windows.** A test that sizes a KV window from a real model
  takes `test_fakes.test_window`, 8192 positions. A test that plans several slots
  takes `test_fakes.test_serve_window`, 512 positions. A test never takes the
  default rule, which reads the model cost and the free VRAM. A test therefore
  runs the same shape on any machine.
- **Each gate declares its tolerance.** Some gates are bit-exact. The code keeps the
  reduction order there: `snapshot`, `llama_session_equivalence`,
  `qwen_session_equivalence`, `qwen_draft_round`, both prefix boundaries, `vulkan_linear_q8_0`,
  `vec_add`, `kv_commit_f16`, `vulkan_hadamard_rotate`, and `vulkan_gdn_head_order`. Some gates are greedy-tokens-exact across backends.
  The per-op numerics there live under the declared tolerance of each kernel:
  `llama_vulkan_serve`, `qwen_vulkan_serve`, and `llama_hybrid_serve`. Two gates state a
  tolerance of their own. `vulkan_attention` states a relative `2e-3`, the same value the bench
  uses. `qwen_vulkan_rotation` bounds the logits distance at `1e-2` of the largest logit.
- **Bytes are compared within one backend, tokens across two.** The equivalence
  files hash the raw logits rows with FNV-1a. They compare the hashes where both sides
  ran on the same backend. Across backends the KV bits differ, because a GPU
  reduce kernel sums in a different order. Those gates compare greedy tokens
  instead.
- **The values that cross in carry no hidden state.** A `ModelCard` and a `[]TensorRef` come from
  the loader. A `Vocab` goes into `bpe`, and token ids come back out. The serve tests exchange
  framed wire messages between `Client` and `Server`.
- **Registration is a build-graph rule.** A new `*_test.zig` file under `tests/` must join
  `cpu_integration_tests`, `vulkan_integration_tests`, `fused_integration_tests`, or
  `q8_integration_tests` in `build.zig`. The build fails with a message that names a
  file in no array. Each entry becomes its own
  `addTest` target that imports the `zigferencer` module. The Vulkan entries
  compile only under `-Druntime=vulkan`, because they reference the Vulkan
  modules and the embedded SPIR-V. The fused entries name a fused or a hybrid
  runner. `src/main.zig` re-exports the hybrid runner alone, and only under
  `-Dops-backend=vulkan_fused`, so the build appends that list for that backend alone. A
  helper such as `serve_harness.zig` joins no array, because the test file that imports it
  compiles it into its own binary. The `zmq_interop_test.zig` module is the one
  test module that links libc, and `build.zig` says why.
- **Traces inside a test.** The test runner owns `std_options`, so
  `$ZIGFERENCER_LOG` applies to the binaries alone. To see engine traces while a
  test runs, set `std.testing.log_level = .debug;` in the test body.
- **Investigate before you regenerate.** On a snapshot or golden divergence, walk
  the stack first. The expected values are the record of a verified run.
- **Step through one test in a debugger.** `make debug-test TEST=<file stem>
  FILTER="<test name>"` installs the test binary at `zig-out/test/<file stem>`.
  [../docs/debugging.md](../docs/debugging.md) has the commands.
