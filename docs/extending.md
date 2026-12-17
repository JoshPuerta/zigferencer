# Extending zigferencer

This page shows how to add kernels to the engine:

1. A CPU kernel for a new weight format.
2. A new CPU backend.
3. A GPU kernel, from the shader to its Zig wrapper.
4. The two functions that a GPU runner with expert frames gives the boot.

It also states the surface of a CPU backend that the engine promises to keep. A surface is the set
of declarations that a backend must or can provide, with their exact types. The build checks every
backend against it, and `tests/tidy_test.zig` checks this page. Read sections 3, 4, and 8 of
[`architecture.md`](architecture.md) first.

## What a CPU backend is

A model runs as a sequence of ops: a matrix product, a norm, attention. A kernel is one
implementation of an op. A backend is one set of kernels that computes every op of the model. The
CPU has three backends:

| Backend | File | What it is |
| --- | --- | --- |
| `naive` | `src/ops/naive.zig` | Scalar code, and the reference for the other backends. |
| `simd` | `src/ops/simd.zig` | Vector code for AVX2 and FMA or NEON. |
| `simd_pf` | `src/ops/simd_pf.zig` | The `simd` kernels with software prefetch, the default. |

The build picks one backend at compile time, with the build option `-Dops-backend`. The engine
reads the picked file through one constant, `ops` in `src/runtime/cpu_ops.zig`. So the decode loop
never branches on the backend.

A backend file holds few kernels of its own. `simd.zig` re-exports each op that it does not make
faster from `naive.zig`. For example, `simd.zig` has no vector kernel for Q4_1 weights, so it
declares `pub const linearF32Q41 = naive.linearF32Q41;`. A missing vector kernel is then slow, but
it is never absent.

## The files to read, in order

1. `src/ops/README.md`. It lists every file of `src/ops/` and the values that each file holds.
2. `src/ops/naive.zig`. It holds the scalar form of each op, and its tests.
3. `src/ops/simd.zig`. It shows how a backend takes some kernels from shared files and the rest
   from `naive.zig`.
4. `src/runtime/cpu_ops.zig`. It picks the backend, and it holds the table of the surface.
5. `src/runtime/linear_dispatch.zig`. It calls the linear of each weight format.
6. `src/runtime/parallel.zig`. It splits a kernel call into units for the thread pool.
7. The header of `src/ops/linear_simd.zig`. It states the bit rule of the vector linears.

## The bit rule

Greedy decoding picks the most likely token at each step. A small change of one logit can change
the token, and then every token after it. So the engine fixes the order of each sum, and the tests
compare bits, not only values. These rules apply to every CPU kernel:

- One backend gives the same bits at any thread count. `parallel.zig` splits a linear into units
  of outputs, so the bits of one output must not depend on the unit that holds it.
- One backend gives the same bits at any batch size. The batch form of a linear must give the bits
  of one single-row call for each batch row.
- A backend stays inside the tolerance of its `requires` against `naive`. The default tolerance is
  a relative error of 1e-3 (`Tolerance` in `src/core/op_requires.zig`).
- The three backends emit one token stream on the `backends` gate of `tools/gate.py`.

The vector linears show the rule at work. Lane `j` of an accumulator adds the products of the dims
`j`, `j + 8`, `j + 16`, and so on, in ascending order. The 8 lanes then add in one fixed order, the
lane tree of `src/ops/lane_tree_simd.zig`. So the bits of an output do not depend on the batch size
or on the prefetch.

## Add a kernel for a new weight format

A weight format is a block layout of quantized weights, such as Q8_0 or IQ4_NL. A backend gives
each format two linears: a single-row form and a batch form. The engine calls only the batch form.
The tests of a backend compare the batch form with the single-row form. This section covers the
CPU only. A format on the GPU needs the steps of section 9 of `architecture.md`.

Derive each kernel from the definition of the format. Write the index map first: for each weight
of a block, the byte, the shift, and the scale that hold it. `q6kPlace` in `naive.zig` is an
example.

1. Add the tag and the block size of the format in `src/core/dtype.zig`.
2. Write the dequant of the format in `src/ops/naive.zig` or in `src/ops/quant_decode.zig`.
3. Write the scalar single-row linear and its batch form next to the dequant.
4. If the kernels are in `quant_decode.zig`, re-export them from `naive.zig`.
5. In `src/ops/simd.zig` and in `src/ops/simd_pf.zig`, re-export the two linears of `naive.zig`.
6. Add the two entries to `backend_surface` in `src/runtime/cpu_ops.zig`.
7. Add the format to `linearIn` and to `linearBatchDispatch` in `src/runtime/linear_dispatch.zig`.
8. If a model stores its embedding table in the format, add a case to `embedLookup` in `naive.zig`.
9. Run `zig build check`.
10. Run `zig build test-install -Dtest-bin=tidy_test`.
11. Run `zig-out/test/tidy_test` from the root of the repository.
12. Copy the lines that the tidy test prints into the blocks at the end of this page.
13. Write the vector kernels in `src/ops/linear_simd.zig` under the bit rule.
14. Export the vector kernels from `simd.zig` and from `simd_pf.zig` in place of the `naive` ones.

The IQ4_NL format is a worked example. Its tag is `iq4_nl` in `dtype.zig`. Its dequant and its two
scalar linears are `dequantIq4Nl`, `linearF32Iq4Nl`, and `linearF32Iq4NlBatch` in
`quant_decode.zig`, and `naive.zig` re-exports them. Its vector kernels are in the `plain` and
`prefetched` sets of `linear_simd.zig`. `simd.zig` exports the `plain` set, and `simd_pf.zig`
exports the `prefetched` set. `linearBatchDispatch` holds its case `.iq4_nl`.

## Add a CPU backend

A new backend is a new file in `src/ops/` that repeats the surface. Start from the re-exports of
`naive.zig`, and replace one kernel at a time. Each replaced kernel must keep the bit rule.

1. Make the file `src/ops/<name>.zig`.
2. Declare each required entry of the surface. Start with a re-export from `naive.zig`.
3. Declare `requires`: the target that the backend needs, and its tolerance against `naive`.
4. Add the file to `backends` and to the pick of `ops` in `src/runtime/cpu_ops.zig`.
5. Add the name to `tag_suffix` in `cpu_ops.zig`, because a cache blob records its backend.
6. Add the option value to `build.zig`: `OpsBackendOption`, `OpsBackendResolved`,
   `resolveOpsBackend`, `cpuOpsBackend`, and a `cpu_ops_<name>` build option.
7. Add the name to `ops_backend_names` in `src/core/op_requires.zig`.
8. Add the backend to `all_backends` in `src/cli/info/info_cmd.zig`.
9. Add the backend to the support matrix in `src/cli/info/arch_matrix.zig`.
10. Add a case for the backend to the `backends` gate in `tools/gate.py`.
11. Run `zig build check` with `-Dops-backend=<name>`.

`simd_pf.zig` is a worked example. It differs from `simd.zig` only in the sets that it takes from
the shared files: `linear_simd.prefetched` and `attention_simd.prefetched` in place of the `plain`
sets.

## The tests that prove a kernel

Each test below checks one rule of a kernel. To run the unit tests of one file, give a filter,
for example `zig build test-unit -Dtest-filter="Q6_K"`.

- The tests of `naive.zig` and `quant_decode.zig` check the scalar kernels. The index map gives
  each weight one place. The linear equals the dequant and then the dot. The batch form equals
  the single-row calls, bit for bit.
- The tests of `linear_simd.zig` check that the vector kernels follow the bit rule. The `plain`
  and `prefetched` sets give the same bits at every batch size.
- The tests of `src/runtime/parallel.zig` check that a split over 1 to 16 threads gives the bits
  of the serial call.
- The test "every CPU backend compiles each kernel of its surface" in `cpu_ops.zig` compiles the
  kernels of all three backends in one test build.
- `zig build bench -Doptimize=ReleaseFast` marks each kernel that it measures `ok` or `FAIL`
  against the tolerance of its backend.
- `make gate ARGS=backends` checks that the three backends emit one token stream on a real model.
- The tidy test checks that this page lists the surface that `cpu_ops.zig` states.

## Register a GPU kernel

A GPU kernel is a compute shader and a Zig wrapper. The build compiles each shader to a SPIR-V
blob, and the wrapper embeds the blob. A shader table lists the blobs. Each row of a table names a
blob, its source file, its defines, and the files that the source includes. One source can give
several blobs with different defines.

The engine has four shader tables. Each table has one blob file:

| Shader table | Blob file | Kernels |
| --- | --- | --- |
| `vulkan_shaders` in `build.zig` | `src/ops_vulkan/kernels/spirv.zig` | most kernels |
| `q8_shaders` in `build.zig` | `src/ops_vulkan/kernels/spirv_q8.zig` | the q8 input form |
| `src/ops_vulkan/shaders/table_experts.zig` | `src/ops_vulkan/kernels/spirv_experts.zig` | the expert kernels |
| `src/ops_vulkan/shaders/table_gated.zig` | `src/ops_vulkan/kernels/spirv_gated.zig` | the gated residual kernels |

To register a kernel:

1. Put the shader in `src/ops_vulkan/shaders/<source>.comp`.
2. Add a row to the table of its group. A row of a table file is a `ShaderRow` value of
   `src/ops_vulkan/shaders/shader_rows.zig`.
3. In the blob file of that table, add a `pub` embed of the blob and its entry in
   `spv_name_list`.
4. If the bits of the kernel depend on the order of its float sums, add the blob name to
   `ordered_blobs` of the blob file.
5. Write the wrapper in `src/ops_vulkan/kernels/`.
6. Run `zig build check -Druntime=vulkan -Dops-backend=vulkan_fused`.
7. Run `zig build lint-shaders -Druntime=vulkan`.

A blob name must be unique over all tables, because the build imports each blob by its name. The
test "spv_names holds an entry for every SPIR-V blob of this file" of each blob file fails when an
embed has no entry. The GPU kernels are not part of the promise of this page.

## GPU runners with expert frames

A mixture-of-experts model can hold more expert bytes than the card holds. Expert frames keep the
hot experts in device memory (device frames) and the other experts in host-visible memory (host
frames). The expert kernels read from either memory. Section 6 of
[`architecture.md`](architecture.md) explains the frames.

To let the boot plan the frames, a fused runner declares two static functions beside
`weightsVramBytes`:

- `residentVramBytes(loaded)` gives the device bytes of the weights outside the frames.
- `frameNeeds(loaded)` gives a `FrameNeeds` value of `src/core/expert_frames.zig`: the bytes of
  one frame of each layer, the experts of a layer, the picks of one row, and the spare frames of
  each size class.

`hasFrameNeeds` in `src/cli/boot/boot_resources.zig` finds the two functions. `framesPreflight` in
`src/resolve/device_placement.zig` then plans the frames from byte counts alone, before the runner
allocates device memory. The flag `--expert-frames` picks the rule:

| `--expert-frames` | Placement |
| --- | --- |
| `all` (default of `run`) | Every expert stays in device memory. The boot refuses a model that does not fit. |
| `auto` (default of `serve`) | The device frames take the VRAM that the rest of the plan leaves, less the bytes of one frame of each layer. The other experts get host frames. |
| `N` | Each layer gets exactly `N` device frames. The other experts get host frames. |

The host frames must fit a budget, the lowest of these figures:

- 7/8 of the free RAM, less the RAM plan of the boot.
- 7/8 of the free bytes of the host frame heap.
- 7 GiB on the `vulkan_on_d3d12` driver entry, because a failed allocation of host-visible memory
  removes the device there.

The runner gets the plan as its frames option, so it allocates the planned bytes and no more. It
passes the policy of its family to `framesSetup` in `src/runtime/gpu/frame_plans.zig`: the
half-life of the key and the margin of an exchange. A frames option can replace that policy.

## The promise

The surface of a CPU backend is the list at the end of this page. The list holds each declaration
that the engine reads from a backend, with its exact type. It does not hold the helpers that other
files read from `naive.zig` by name, such as `fillRopeThetas`.

Two checks keep the list true:

- Every build checks all three backend files against the table `backend_surface` in
  `src/runtime/cpu_ops.zig`. A build that picks `naive` also checks `simd.zig` and `simd_pf.zig`.
  The check reads the signatures only, so it adds no kernel to the binary.
- The tidy test compares the table with the blocks of this page. On a difference it prints the
  lines of the table, so you can copy them into the page.

The engine keeps these rules for the surface:

1. A change of an entry comes with an edit of this page, in the same change set.
2. A removal, a rename, or a type change of an entry is a break. A new required entry is a break
   too, because a backend outside this tree does not have it.
3. A release with a break moves the package version from 0.x to 0.y (`build.zig.zon`). Its release
   notes give one line for each break, with the old form and the new form.

The engine does not promise:

- The fields of the types that an entry names, such as `Tensor` or `RopeTable`.
- The bits of a kernel, past the bit rule, and its speed.
- The files that hold the shared kernels, such as `linear_simd.zig`.
- The declarations of a backend that the list does not hold.
- The library API of `src/main.zig`, the GPU backend, and the model families.

## The surface of a CPU backend

Each line is `name: type`. A named type shows its name without its module path. The attention
kernels take the element type of the KV cache as their first argument (`comptime type`). Their KV
arguments depend on that type, so the line shows them as `anytype`.

A backend must declare each of these entries:

```text cpu-backend-required
requires: OpRequires
swiglu_flops_per_element: u64
hadamard_flops_per_element: u64
embedLookup: fn (Tensor, u32, usize, []f32) void
rmsnorm: fn ([]const f32, []const f32, f32, []f32) void
residualAdd: fn ([]const f32, []f32) void
swiglu: fn ([]const f32, []const f32, []f32) void
sigmoidGate: fn ([]const f32, []f32) void
ropeHeads: fn ([]f32, []f32, usize, u32, RopeTable, RopeStyle) void
gdnStepKeyHead: fn (Dims, []f32, []const f32, []f32, Heads, usize) void
hadamardRotateBlocks: fn ([]const f32, []f32, []const i32, u32) void
hadamardUnrotateEmbedding: fn ([]f32, []const i32, u32) void
attentionPartTyped: fn (
    comptime type,
    []const f32,
    usize,
    usize,
    usize,
    usize,
    anytype,
    anytype,
    usize,
    usize,
    usize,
    []f32,
    usize,
) void
attentionMerge: fn ([]const f32, usize, usize, usize, []f32) void
attentionRowTyped: fn (
    comptime type,
    []const f32,
    usize,
    usize,
    anytype,
    anytype,
    usize,
    usize,
    []f32,
    []f32,
) void
relBiasAttention: fn (comptime type, anytype, HeadRange, []f32) void
linearF32Batch: fn ([]const f32, Tensor, []f32, usize, usize) void
linearF32Q80Batch: fn ([]const f32, Tensor, []f32, usize, usize) void
linearF32Q40Batch: fn ([]const f32, Tensor, []f32, usize, usize) void
linearF32Q41Batch: fn ([]const f32, Tensor, []f32, usize, usize) void
linearF32Q20Batch: fn ([]const f32, Tensor, []f32, usize, usize) void
linearF32Q4KBatch: fn ([]const f32, Tensor, []f32, usize, usize) void
linearF32Q5KBatch: fn ([]const f32, Tensor, []f32, usize, usize) void
linearF32Q6KBatch: fn ([]const f32, Tensor, []f32, usize, usize) void
linearF32Iq2XxsBatch: fn ([]const f32, Tensor, []f32, usize, usize) void
linearF32Iq4NlBatch: fn ([]const f32, Tensor, []f32, usize, usize) void
```

A backend can omit each of these entries. An entry that a backend declares must have this type:

```text cpu-backend-optional
linearF32: fn ([]const f32, Tensor, []f32) void
linearF32Q80: fn ([]const f32, Tensor, []f32) void
linearF32Q40: fn ([]const f32, Tensor, []f32) void
linearF32Q41: fn ([]const f32, Tensor, []f32) void
linearF32Q20: fn ([]const f32, Tensor, []f32) void
linearF32Q4K: fn ([]const f32, Tensor, []f32) void
linearF32Q5K: fn ([]const f32, Tensor, []f32) void
linearF32Q6K: fn ([]const f32, Tensor, []f32) void
linearF32Iq2Xxs: fn ([]const f32, Tensor, []f32) void
linearF32Iq4Nl: fn ([]const f32, Tensor, []f32) void
```
