# Developer commands

`zigferencer-dev` is the release binary plus the commands of this directory: the benches, the kernel
checks, the demo, the tokenizer dump, and the checkpoint dump. `dev_main.zig` roots a module of its
own, and `build.zig` gives that module the `zigferencer` module as an import. The `zigferencer`
module holds no path back, so the release binary cannot hold a file of this directory.

## Files

| File | Holds |
| --- | --- |
| `dev_main.zig` | The root of the module and the `test {}` block of the `dev_unit` binary. |
| `dev_command.zig` | The table of developer commands and the dispatch over both tables. |
| `tokens_cmd.zig` | `tokens`: the token ids of a prompt. |
| `serve_demo_cmd.zig` | `serve-demo`: a scripted conversation against a server. |
| `bench_serve_cmd.zig` | `bench-serve`: concurrent sessions over loopback. |
| `bench_swap_cmd.zig` | `bench-swap`: the cost of a KV eviction and restore. |
| `bench_decode_host_cmd.zig` | `bench-decode-host`: the host steps of one decode step. |
| `dispatch_list_cmd.zig` | `dispatch-list`: the Vulkan commands of seven runner sections. |
| `compare_logits_cmd.zig` | `compare-logits REF CAND`: the entry-by-entry distance of the logits files of a reference run and a candidate run. |
| `dump/dump_cmd.zig` | `dump`: the flags, the step plan, and the run of a runner with a file probe. The default is the CPU runner of the architecture of the file. `--backend gpu` runs the Inkling-2 or the Qwen4 GPU runner. |
| `dump/dump_probe.zig` | The file probe and the selection of `--checkpoints` and `--visits` for the checkpoint enum of a runner, the dump files `data.bin` and `index.tsv`, and the routes file. |
| `expert_frames_flags.zig` | The flags `--expert-frames`, `--expert-device-mib`, and `--expert-host-mib` of the dev commands. |
| `bench_model/bench_model_cmd.zig` | `bench-model`: the flags, the load, and the choice of path. |
| `bench_model/bench_model_common.zig` | `Options`, `Bench`, `loadAndRun`, and the other shared values. |
| `bench_model/bench_model_host.zig` | The path of the CPU backends. |
| `bench_model/bench_model_fused.zig` | The path of the whole model on the GPU. |
| `bench_model/bench_model_hybrid.zig` | The path of a CPU and GPU split. |
| `bench_model/bench_model_exec.zig` | The run body of the three paths. |
| `bench_model/bench_model_logits.zig` | The logits file and its runner wrapper, `LogitsRecorder`. |
| `bench_model/bench_model_profile.zig` | `--profile-cpu-decode`: the per-op timer. |
| `bench_model/bench_model_report.zig` | The result table and the JSON. |
| `gpu_selftest/gpu_selftest_cmd.zig` | `gpu-selftest`: the choice of kernel family. |
| `gpu_selftest/gpu_selftest_attn.zig` | The attention checks. |
| `gpu_selftest/gpu_selftest_matmul.zig` | The matmul check. |
| `gpu_selftest/gpu_selftest_gdn.zig` | The Gated DeltaNet checks, each on the blob that a runner binds for its shape. `--chain N` adds the chain line and the run line of the fused sigmoid blob of Qwen4, and a chain line over the state regions of 30 GDN layers. `--dump-isa DIR` writes the driver ISA of each production blob to `DIR/gdn-<blob>.txt`. |
| `gpu_selftest/gpu_selftest_roof.zig` | The memory roof: the copy, read, and Q8_0 matvec rates of device memory, and its memory types. `--dump-isa DIR` writes the driver ISA of its kernels. The other checks read its `dumpKernel`. |
| `gpu_selftest/gpu_selftest_span.zig` | The span check: the Q2_0 span matvec of 1 to 8 rows against the f64 sum and a one-row dispatch, and its rates. |
| `gpu_selftest/gpu_selftest_moe.zig` | The MoE check: the grouped expert linears at a decode step and a prefill chunk, the router forms, the router picks, and their rates. `--dump-isa DIR` writes the driver ISA of the production blobs of the K-quant linears, the GDN step, the epilogues, and the expert groups. `--chain N` adds the chain fields to each line of 1 row. |
| `gpu_selftest/gpu_selftest_kq_chunk.zig` | `gpu-selftest kqchunk`: the production 8-row chunk blobs of the K-quant expert linears of Qwen4, at a 128-row step and at a step whose slots hold 1 to 8 pairs, with the bits against a step of each row alone. |
| `gpu_selftest/gpu_selftest_gated.zig` | The gated residual epilogues: chain lines of the plain blob and the FFN blob at 1 row and at 128 rows, against the CPU epilogue. |
| `gpu_selftest/gpu_selftest_indexer.zig` | `gpu-selftest indexer`: the norm and the radix selection of the Qwen4 indexer against `ops/indexer.zig`, and their times. |
| `gpu_selftest/gpu_selftest_rate.zig` | The rate harness: the median, best, and hot rates of one kernel over rotated weight copies, the time of one dispatch in a chain, and the bit compare of its output. |
| `gpu_selftest/gpu_selftest_common.zig` | The fill and compare helpers of the checks. |

## How the pieces fit

Every file here is a command or a part of one. A command takes the process `Context`, parses its
flags with `args`, picks a model with `select`, and reads the engine through the `zigferencer`
module. The CLI blocks come through `src/cli.zig`, which lists the whole boundary between the two
binaries.

| Block | Module | Holds | Read by |
| --- | --- | --- | --- |
| `command` | `cli/command.zig` | The release table and `dev_names` | `dev_command` |
| `Context` | `cli/context.zig` | The `Io`, the allocators, and the stdout writer | every command |
| `args` | `cli/args.zig` | The flag parser, one flag struct per command | every command |
| `select` | `cli/select.zig` | The model picker over the registry | the model commands |
| `boot_resources` | `cli/boot/boot_resources.zig` | The host and device measure, then `resolve` | the benches |
| `boot_lines` | `cli/boot/boot_lines.zig` | The boot lines of a resolved plan | the benches |
| `flag_groups` | `cli/flag_groups.zig` | The shared flag groups | `bench-model`, `bench-serve` |
| `style` | `cli/style.zig` | The terminal palette | `bench-decode-host`, `serve-demo` |

The dispatch runs from the root to one command:

```
  dev_main --> zigferencer.entry(dev_command.dispatch)
                       |
                       v
  dev_command --> command entries --> <name>_cmd.run(Context)
   (dev table + release table)
```

A model command boots like this:

```
  args, select --> registry.Model --> loader.load --> Loaded
                                                                     |
  boot_resources --> resolve/resolve --> BootPlan --> boot_lines     |
                                            |                        |
                                            v                        v
                                      family.Of(arch) --> runner --> measured lines
```

`bench-model` has one file for each placement, and they share one run body:

```
  bench_model_cmd --> bench_model_common (Options, Bench, RunResult)
      |
      +--> bench_model_host ------> bench_model_profile --> cpu_profile
      +--> bench_model_fused -----+
      +--> bench_model_hybrid ----+--> bench_model_exec --> bench_model_report
                                           |
                                           +--> generate
```

`gpu-selftest` follows the same shape. `gpu_selftest_cmd` picks one of the check files, and the
`attn`, `gdn`, `gated`, and `matmul` checks share `gpu_selftest_common`. A check runs the kernels of
one family against a reference, and `roof` measures the memory rates alone. `tokens` and
`serve-demo` skip the boot: `tokens` calls `bpe` on a `Vocab`, and `serve-demo` drives
`serve_client` over the binary wire, against a server that it spawns or that already runs.

## Rules

- A file here reads the engine with `const zigferencer = @import("zigferencer");` and the CLI
  through `zigferencer.cli`. A relative import out of this directory puts one file into two
  modules, and Zig rejects that.
- A command with one file sits in this directory. A command with more than one file gets a
  directory with its name.
- `command.dev_names` repeats the names of the dev table, in order. The release binary prints a
  hint for a developer command and cannot read this directory. A comptime check in
  `dev_command.zig` fails the build when the two lists differ.
- A test here runs in the `dev_unit` binary, not in `unit`. Add a test-bearing file to the
  `test {}` block of `dev_main.zig`.
- When a file here needs another engine module, add one `pub const` line to `main.zig`.
- When a file here needs another CLI building block, add one line to `src/cli.zig`.
