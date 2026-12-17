# The target GPU: AMD RDNA2

The GPU kernels of zigferencer target the AMD Radeon RX 6800 XT
(Navi 21, `gfx1030`, RDNA2), through Vulkan compute. This page introduces the parts
of that GPU that decide how fast a kernel runs. The header of each shader in `src/ops_vulkan/shaders/` and
of each file in `src/ops_vulkan/kernels/` holds the details. Another RDNA2 or RDNA3 card
changes the numbers, but ideally not the method.

Take this as condensed material from investigations while writing the kernels.

## 1. Words: CUDA, Vulkan, and AMD

| CUDA | Vulkan (GLSL) | AMD hardware |
| --- | --- | --- |
| thread | invocation | lane |
| warp (32 threads) | subgroup | wave: 32 lanes (wave32) or 64 lanes (wave64) |
| block | workgroup | runs on one compute unit (CU) or one workgroup processor (WGP) |
| grid | dispatch | |
| shared memory | `shared` variables | LDS (local data share) |
| SM (streaming multiprocessor) | | CU. RDNA pairs two CUs into one WGP |
| constant memory | push constants, uniform buffers | |

## 2. The reference setup: WSL2 and Vulkan on D3D12

The project set out to use one desktop card, an RX 6800 XT, from Linux under WSL2
on Windows. On that setup the only Vulkan driver is Mesa Dozen. Dozen translates
Vulkan to Direct3D 12, and the Windows AMD driver then runs the work. RADV needs a
DRM device that WSL2 does not expose for AMD cards, and ROCm does not support RDNA2
under WSL2.

The tested software is Ubuntu 24.04 with Mesa 26.1 from the kisak PPA, which builds
Dozen. `glslc` and the Vulkan loader come from the LunarG Vulkan SDK 1.4.313. The stock
Mesa of Ubuntu 24.04 has no Dozen. The stock `glslc` 2023.8 and `libvulkan-dev`
1.3.275 also build the GPU path, but their SPIR-V differs byte for byte from the SDK
output.

This driver path sets most of the limits that the kernels and the planners respect:

| Limit of the setup | How the engine handles it |
| --- | --- |
| Vulkan 1.2, no 8-bit storage, no 8-bit integers in shaders | The upload splits a Q8_0, Q4_0, or Q2_0 matrix into an f16 scale array and packed quants that a shader reads as 32-bit words (section 9). |
| 32 KiB of shared memory for each workgroup | Each kernel sizes its LDS for 32 KiB. Compile-time asserts in `core/limits.zig` check the largest layouts (section 10). |
| A storage-buffer range of 128 MiB, the Vulkan minimum | The KV cache uses one region for each layer, a default window shrinks to fit, and `$ZIGFERENCER_VK_STORAGE_RANGE` states a checked range ([architecture.md](architecture.md), section 6). |
| An allocation overhead that runs out of memory before the 16 GB card is full | On this driver the VRAM preflight keeps 1/4 of the free VRAM in reserve, against 1/8 on other drivers (`limits.vram_shares`). The 1/4 is a heuristic from this setup. The preflight refuses a plan that cannot fit. A plan under the line can still fail on a driver whose budget does not show its host-visible staging or its residency. |
| A device loss under memory pressure, which stays until the virtual machine restarts | Run one large GPU job at a time, with time between runs. `pkill -x 'zigferencer\|zigferencer-dev'` ends a process that stays, and `wsl --shutdown` restarts the virtual machine. |
| Windows stops a GPU submit that runs longer than its timeout (2 s by default) | A large-model prefill needs a longer `TdrDelay` in the Windows registry. |
| A GPU timestamp counter that is not a stable clock across submits | The trace maps each GPU record by its own host window ([profiling.md](profiling.md)). |
| Host-visible memory at about 30 GB/s over the bus of the virtual machine | The weights, the KV, and the scratch live in device-local memory. Only the host frames of the expert frames live in host-visible memory. |
| A failed allocation of host-visible memory removes the device | The host frames of this driver stay under a fixed cap (next section). |
| No view of the shader ISA, the registers, or the occupancy, and no hardware counters | Tuning under this driver uses measured time only. A native driver can give the ISA and the pipeline statistics (`gpu-selftest --dump-isa DIR`). |

### Device loss during the weight upload

Two failures set the line and the messages of this driver.

- A Llama-8B plan of 13524 MiB (9086 MiB of weights and 4438 MiB of KV) passed the 7/8
  line and lost the device during the weight upload. A plan of about 11.1 GB then ran in
  the same virtual machine. The usual budget of the card is 15568 MiB, and 3/4 of it is
  11676 MiB, between the two plans. So the Vulkan-on-D3D12 entry of `limits.vram_shares` is
  3/4. This entry is a heuristic from this one setup. Another setup, for example a native
  Linux driver, uses the default entry of 7/8 and can plan more of the card.
- A Llama-8B Q8_0 fused run at a plan of 9737 MiB loses the device during the weight
  upload in some runs. The same command passes in other runs of the same build, and the
  cause is not proven. This plan is under both lines, so the 3/4 entry does not explain it.

What changed after these failures:

- The weight upload creates one host buffer pair for all tensors, not a pair for each
  tensor. The pair holds one swap chunk at most, and a larger tensor goes in passes.
- `ZIGFERENCER_LOG=runner` prints the budget and the usage of each memory heap before
  and after the weight upload.
- A device loss or a refused allocation during the init of a fused runner stops with a
  message that asks for enough free device memory and a retry. Under WSL2, restart the
  virtual machine first (`wsl --shutdown`) when the log shows a device removal.

The second failure occurred again after these changes, so they do not remove it.

A native Linux driver such as RADV removes most of these limits. It reports 64 KiB
of shared memory and the real storage range, and the vendor profilers work with it.
The engine reads each limit from the driver at start, except the 32 KiB of shared
memory. That bound is a constant in `core/limits.zig`, and every AMD driver allows
at least 32 KiB.

### Host-visible memory of the expert frames

Expert frames keep a part of the experts of a mixture-of-experts model in host-visible memory
([architecture.md](architecture.md), section 6). On this driver a probe placed 7936 MiB of
host-visible memory, and its allocation at 8192 MiB removed the device. So the boot does not
probe for the capacity. `--expert-frames auto` plans the host frames under a fixed cap,
`limits.host_frames_max_vulkan_on_d3d12` of 7 GiB, under 7/8 of the free RAM less the RAM plan
of the boot, and under 7/8 of the free bytes of the host heap. A plan past the lowest figure
refuses with the need and the budget before any allocation. The cap is part of the Vulkan-on-D3D12
entry of `limits.host_frames_max`. The default entry has no cap of its own, so the free RAM and
the host heap set its budget.

### Native Windows driver

A Windows build opens `vulkan-1.dll` at run time and uses the AMD driver with no
translation layer and no virtual machine. The table gives what the two drivers report
for the same card. The native driver is AMD driver 26.9.2 on Windows 10 22H2. The
other one is Dozen of Mesa 26.1 under WSL2. `ZIGFERENCER_LOG=info,gpu=debug` prints
these lines at start.

| Value | Native Windows driver | Vulkan on D3D12 under WSL2 |
| --- | --- | --- |
| Storage-buffer range | 4 GiB minus 1 byte | 128 MiB |
| Largest allocation | 2 GiB | 2 GiB |
| Offset alignment of a storage buffer | 4 bytes | 16 bytes |
| Subgroup sizes, with the compute stage | 32 to 64 | 32 to 64 |
| Timestamp bits of the compute queue | 64 | 64 |
| Workgroup count in x | 4294967295 | 65535 |
| Device extensions | 198 | 47 |
| Device-local heaps | 16112 MiB and 256 MiB | 16338 MiB |
| Host heap | 16356 MiB | 16356 MiB |

The native driver has two device-local heaps. The small one is also host-visible.
The VRAM budget reads the heap of the first device-local memory type, which is the heap
that the kernels allocate from.

The engine pins a subgroup size of 32 on every compute pipeline. At start it checks
that the device allows 32 for the compute stage, and it stops with a message when the
device does not.

The native driver maps to the default entry of `limits.vram_shares`, so the VRAM
preflight keeps 1/8 of the free VRAM in reserve. The token hashes of SmolLM2-135M and
Qwen3.5-2B on this driver equal the CPU reference, on the fused backend and on a
hybrid placement.

## 3. The card in numbers

| Part | RX 6800 XT |
| --- | --- |
| Compute units | 72 CUs in 36 WGPs. Each CU has two SIMD32 units. |
| Layout | 4 shader engines with 2 shader arrays each. Each array has its own graphics L1. |
| Clock | Boost clock up to 2250 MHz. |
| Arithmetic peak | 20.7 TFLOPS at f32 (4608 lanes x 2 operations x 2.25 GHz), 41.5 TFLOPS at packed f16. |
| VRAM | 16 GB of GDDR6 on a 256-bit bus at 16 Gbps: 512 GB/s. |
| Infinity Cache | 128 MB between the L2 and the VRAM, about 2 TB/s at peak. |
| L2 cache | 4 MB. |
| Graphics L1 cache | 128 KB for each shader array. |
| In each WGP | 128 KB of LDS, a 32 KB instruction cache, and a 16 KB scalar cache. |
| In each CU | A 16 KB L0 vector cache. |
| In each SIMD32 | A register file of 128 KB: 1024 vector registers (VGPRs) of 32 lanes. One wave can address up to 256 VGPRs. Up to 16 waves are resident. |
| Integer dot products | 8-bit and 4-bit dot-product instructions, for example `V_DOT4_I32_I8`. |

## 4. Decode is a bandwidth problem

The weights go to VRAM once, when the runner starts, and they stay there. The cost
in this section is not that upload. A decode step reads every weight matrix once,
from VRAM into the registers of the kernels. It uses each weight for one multiply and
one add. The matrices are far larger than the caches, so the memory bus moves
those bytes again for each token.

A Q8_0 block stores 32 weights in 34 bytes, which is 1.0625 bytes for each weight.
The bytes that one step reads, over the memory bandwidth, give the shortest possible
step. The byte counts come from the tensors of
the Q8_0 files:

| Model | Tensor bytes in the file | Bytes one decode step reads | Shortest step at 512 GB/s | Most tokens per second |
| --- | --- | --- | --- | --- |
| Qwen3.5-2B | 2.00 GB | 2.00 GB | 3.9 ms | 256 |
| Llama-3.1-8B | 8.53 GB | 7.97 GB | 15.6 ms | 64 |

A step reads only the embedding of one token from the embedding table. Llama-3.1-8B has a separate
lm_head, so a step skips the rest of its 0.56 GB table. Qwen3.5-2B ties its lm_head
to the embedding table, so its lm_head reads the whole table on each step. These
limits leave out the KV reads, which grow with the context.

The roofline shows why. The card does 20.7 TFLOPS against 512 GB/s, so a kernel
needs about 40 operations for each byte to use all its arithmetic. A decode
matrix-vector product does 2 operations for each 1.0625 bytes, about 1.9 operations
for each byte, more than 20 times too few. Its speed therefore depends only on how
fast it reads memory. The Infinity Cache does not change this. It holds 1.7 % of
the bytes of an 8B step and 6.7 % of the bytes of a 2B step. A stream that reads
each byte once for each token gets almost no reuse from a cache.

How the kernels use this:

- The matrix-vector kernels read the weights in coalesced loads and do little
  else. On a Qwen3.5-9B decode the matrix time measured 18.7 ms against a floor of
  18.6 ms (9.5 GB at 512 GB/s).
- Fewer bytes for each weight raise the limit. A Q4_0 block stores 32 weights in 18
  bytes, about half of Q8_0. A Q2_0 block stores 64 weights in 18 bytes, 0.28 bytes for
  each weight, about a quarter of Q8_0.
- One submission for each step removes the host gaps between kernels (section 11).
- The prefill kernels feed many rows through one read of the weights, so they move
  toward the arithmetic limit (section 8).

## 5. Waves: wave32 and the pin

An RDNA SIMD unit runs a wave of 32 lanes natively. A wave64 instruction issues
twice, once for each half of the wave. A driver can still compile a compute shader
for wave64, and RADV, the Mesa driver, does so by default. The engine therefore pins every compute pipeline to a subgroup
size of 32 through `VK_EXT_subgroup_size_control` (`kernels/pipeline.zig`,
`ops_vulkan/vulkan_ctx.zig`). On a SmolLM2 decode the pin cut the inter-token latency by
31 % and its standard deviation by a factor of 4.

Every workgroup size is a multiple of 32, and each size has a reason:

| Workgroup | Waves | Kernels | Why |
| --- | --- | --- | --- |
| 32 lanes | 1 | the decode matrix-vector kernels, the prefill batch kernels, the Gated-DeltaNet scan | All lanes are in one wave, so a barrier costs nothing and no wave waits for another. |
| 64 lanes | 2 | attention, RoPE, the KV commit | Two resident waves hide the memory latency of the KV reads. |
| 128 lanes | 4 | the Gated-DeltaNet decode step, convolution, and norm | One lane for each of the 128 dimensions of a head. |
| 256 lanes | 8 | elementwise ops, norms, the prefill GEMM, the Hadamard rotation | For the elementwise ops, eight waves keep a WGP busy without so many registers that fewer waves fit. The GEMM is a 16 x 16 grid of lanes, one 4 x 4 output block for each lane. The rotation gives each lane 4 of the 1024 values of a block. |

## 6. Occupancy: registers and LDS

A CU keeps several waves resident and switches to another wave while one waits for
memory. This switch hides the memory latency. Two budgets limit how many waves fit:
the vector registers (VGPRs) of each wave, and the LDS of each workgroup. A kernel
that uses more of either keeps fewer waves resident.

A SIMD32 has 1024 VGPRs, allocated in steps of 16, and holds at most 16 waves:

| VGPRs for each wave (wave32) | 64 or fewer | 80 | 96 | 128 | 160 | 192 | 256 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Waves on one SIMD32 | 16 | 12 | 10 | 8 | 6 | 5 | 4 |

The LDS decides next. A WGP has 128 KB of LDS. In CU mode each CU uses one half of
64 KB, and one workgroup can take at most 64 KB.

How the kernels use this:

- The subgroup matrix-vector kernel stages its input vector in 16 KB of LDS, so four
  workgroups still fit on one CU.
- The prefill kernel `linear_q8_0_batch` works on a tile of 16 rows. A larger tile
  needs more registers for each lane and fits fewer waves, and the achieved
  bandwidth falls. A sweep on a 9B prefill measured 16 as the knee
  (`limits.zig`).
- Split attention runs up to 4 query heads in one workgroup. A sweep of 8, 4, and 2
  picked 4: at 8, the LDS of one workgroup halves the workgroups that fit
  (`limits.attn_split_queries`).
- A per-lane array with an index that changes at run time goes to scratch memory,
  which is slow. The Gated-DeltaNet scan therefore fixes its head size at 128 and
  unrolls the loop, so every index is a constant. The Hadamard rotation keeps the 4
  values of a lane in named scalars for the same reason.
- The depth mix (`inkling_mix`) loads the elements of each state that a lane owns once, into
  an array of 8 x 9 floats, and every pass reads that array. Macros unroll each loop over it in
  the source, so every index is a constant. The source does not unroll a loop of float
  operations with `[[unroll]]`, because the `spirv-opt` unroller drops NoContraction from its
  copies. A call past 8 states or a width past 2304 reads the states from memory in each pass.
- The native driver can keep a loop of float terms with a large body, and then a per-lane array
  that the loop indexes goes to scratch memory. The Q2_0 span kernels held
  `partial[ROWS][OUTPUTS]` across a row loop of 16 dot products a row. At 8 rows that blob used
  768 bytes of scratch and took 8163 us natively against 2853 us on Dozen. Macros now write out
  the row, output, and slot loops of pass 1, so pass 1 indexes no array at run time. That form
  took 2869 us natively and 2853 us on Dozen, with the same bits and no scratch, at a step of
  128 rows. A unit test of `spirv.zig` holds the rule for
  every Q2_0 span blob.
- The epilogue of a Qwen4 unit (`gated_residual_epilogue`) loads each value of a lane once,
  before its first store: the state of 4 streams and 8 trips, the unit output or the downs of 8
  picks, then the norm weights. Macros unroll each loop over them, so every index is a constant,
  and pass 3 reads the held state. A width past 2048 or more than 8 picks reads the state from
  memory in each pass.
- The lanes form of the GDN step (`gdn_decode.comp` with `HEAD_LANES`) holds the 128 state words
  of one column in each lane for a whole run, with the same macro lists. The memory form serves
  the other shapes, and a shape whose lanes blob fails the GDN check at boot: it stores each
  state word before it loads the next one.
- The Hadamard rotation runs 10 butterfly passes on a block of 1024 values in 5
  register stages of 2 passes. In each stage, the 4 values of a lane are the 4 values
  that the 2 passes pair, so a stage needs no other lane. Between two stages the block
  goes through 4 KiB of LDS and one barrier.

## 7. Coalescing: adjacent lanes, adjacent bytes

A wave sends one memory request for each cache line that its lanes touch. When the
32 lanes read 32 adjacent words, one request serves the whole wave. When each lane
reads a different line, the wave sends 32 requests for the same work.

How the kernels use this:

- The elementwise kernels give lane `i` element `i`.
- The decode matrix-vector kernel `linear_q8_0_reduce` gives one workgroup to one
  output. Lane `L` reads the quant blocks `L`, `L + 32`, `L + 64`, and so on, so the
  lanes of the wave read adjacent blocks. Lane 0 then adds the 32 partial sums in LDS.
  A form with 2 outputs for each workgroup gave the same bits and was slower on both
  drivers. A decode step took 26.13 ms against 26.54 ms for Qwen3.5-9B and 7.64 ms
  against 7.75 ms for Qwen3.5-2B on the native driver. On Dozen the one-output form was
  faster by 5 percent on both models. The Dozen times are WSL host times, which read 3 to 9
  percent short, so they do not compare with the native times. Vulkan guarantees only 65535
  workgroups on each grid axis, and an lm_head of a registered model has up to 248320
  outputs. The loader takes up to `limits.max_vocab` (262144). So the groups past
  `limits.reduce_grid_x` (32768) fold onto the y axis of the grid.
- `linear_q2_0_span` gives lane `L` of a wave the code words `L`, `L + 32`, and so on, of
  each of the 4 outputs of the wave. So a wave reads 512 adjacent input bytes of a row and
  128 adjacent code bytes of an output at each step, and each input load serves the 4
  outputs. The load interleaves the code words of an output in groups of 32: slot `s` of
  word `L` holds the 4 codes of input vec4 `32s + L` of a full group. So each of the 4
  input loads of a wave reads 32 adjacent vec4s, and the 4 codes of one vec4 come out with
  one shift and one mask. Each slot has its own block scale. One dispatch takes the 1 to 8
  rows of a step, and a lane decodes each word once for all the rows.
- `span_body.glsl` holds this lane map for every span kernel. A kernel gives the body its decode
  as four macro hooks, and the body owns the k segments, the partials of the rows, the LDS tree
  of pass 2, and the line store. The tree has a fixed shape for each segment count, so a row has
  the same bits at every row count. The kernels on the body are `linear_q2_0_span`,
  `linear_q6_k_span` (the head of Inkling-2, with an optional softcap in the store), and the
  grouped linears. With `GROUPED`, the grid y axis is the slot of a used expert, and a chunk
  loop walks the pairs of that expert, so one dispatch serves all the experts of a step.
  `linear_iq2_xxs_group` keeps the 512 vec4 level grid in 8 KiB of LDS. `linear_iq4_nl_group`
  keeps its 16 levels in 64 bytes of LDS.
- The expert linears of Qwen4 are grouped K-quant kernels on the same body, in the frame form
  alone. A Q4_K block (144 bytes) and a Q5_K block (176 bytes) are whole 32-bit words, so the
  block stays whole on the device, and a lane decodes a vec4 from one code word of its output.
  The one-row blob of a Q4_K or Q5_K kernel steps a block unit instead: the vec4s `L` and
  `L + 32` of one block, which share the head word, the 3 scale words, and the Q5_K qh word.
  Their scales and mins come from byte `L / 8` of each scale word, with no branch and no local
  vector at a run-time index. `block_unit_body.glsl` writes out each output and the one row
  with macros, so the blob holds no local array. On the native driver, a chain of one-row steps
  measured this form of the Q4_K gate-up at 30.1 us against
  185.3 us for the vec4 form, with 112 VGPRs against 232 and no scratch memory against 976
  bytes. The chunk blob of 8 rows steps block units too, and a guard skips the row trips past
  the pairs of a chunk (`block_unit_chunk_body.glsl`). On the native driver, a chain of the Q4_K
  gate-up at a 128-row step measured this form at 2454.3 us against 4468.4 us for the vec4 form.
  The chunk blobs of 2 to 7 rows keep the vec4
  step, and a row has the same bits in each blob. When the k segments split a block, a one-row
  step runs the blob of 2 rows, and a step of 8 or more rows runs the blob of 7 rows. A Q6_K
  block splits into its planes, as for the head. `linear_q4_k_group` and
  `linear_q5_k_group` read the gate rows and then the up rows of an expert as one matrix and
  store `silu(gate) * up`, so the routed experts need no SwiGLU dispatch.
- `linear_iq2_xxs_q8`, the gate-up of `-Dmatmul-input=q8`, gives lane `L` the grid entries `L`,
  `L + 32`, and so on, of an output row at one segment. So a wave reads 256 adjacent bytes of
  8-bit input, a quarter of the bytes of the f32 form. The grid sits in 2 KiB of LDS as 8
  magnitude bytes for each entry. An xor and an add flip the signs of 4 bytes with no carry, and
  two packed 4 x 8-bit dot products (`VK_KHR_shader_integer_dot_product`) give the exact integer
  sum of the 8 products. Dozen has no 8-bit storage, so the input packs 4 values in each `uint`.
  The quantize runs in the epilogue of the kernel that writes the input row, so it adds no
  dispatch.
- `moe_topk` gives one workgroup of 128 lanes to a row, with 2 experts to a lane, and ranks
  each key by counting the keys before it. Each key becomes one 32-bit word whose integer order
  is the rank order, so a lane reads 4 words in one LDS read and walks them once for both of its
  experts. `moe_groups` gives one workgroup to the step, and a scan of the lane totals places
  each pair next to the pairs of its expert. At one row the softmax form of `moe_topk` writes
  the same arrays itself, so that step records no `moe_groups` dispatch.
  `linear_f32_reduce` gives lane `L` the elements `L`, `L + 32`, and so on, so a wave
  reads 128 adjacent bytes of the weight and of the input at each step.
- The Hadamard rotation gives lane `t` the values `4t` to `4t + 3` of a block and their
  signs, so a wave reads 128 adjacent values and 128 adjacent signs.
- Split attention loads K in 16-byte vectors, eight loads for each 128-byte line.
- The attention of Inkling-2 is the split pass with `REL_BIAS`. One dispatch serves every row
  of a visit. Each row reads its slot and position from a table in the step, and it computes the
  bias of each distance on the fly, so the step builds no bias table. A split walks tiles of
  `ATTN_SPLIT` positions with a running maximum, and the merge starts from the sink.
- The row kernels of an Inkling-2 visit (`inkling_mix`, `inkling_gate`, `inkling_control`,
  `inkling_prep`, `inkling_conv_res`, and `moe_sum_conv`) give one workgroup to a row, or to a
  row and a head. They take every row of a step in one dispatch, and no kernel reads the order
  or the count of the rows.
- The row kernels of a Qwen4 unit give one workgroup of 256 lanes to a row, and lane `L` owns
  the entries `L`, `L + 256`, and so on, of each residual stream. `gated_residual_epilogue`
  writes the unit output back into the streams and norms them for the next unit in one
  dispatch. With `FFN_SUM` it first sums the experts and adds the gated shared expert.
  `gated_residual_rank` mixes the down outputs of the streams. `gated_residual_mix` gives one
  workgroup to an output of the up linear: 4 streams of 8 Q8_0 blocks fill its 32 lanes, and the
  store adds the streams. `engram_gate` gives one workgroup to a stream and runs the rows of one
  slot in order, because its conv state steps once a row.
- One counter-example stays on purpose. The resident decode attention gives each
  lane its own K row, so the K reads do not coalesce across the wave. Its V pass
  gives each lane one dimension, and those reads do coalesce.

## 8. Reuse and tiling

A tile stages data in LDS, so that many lanes read it from LDS and not from VRAM.
A tile helps only when the same bytes feed more than one output.

- **Decode.** A matrix-vector product uses each weight byte for one row only. There
  is no reuse, so the decode kernels do not tile. They read the weights once.
- **Prefill.** A chunk of rows multiplies the same weights. `linear_q8_0_batch`
  holds an input tile of 16 rows in LDS. Each lane keeps the quant block of one
  weight column in its registers and applies it to all 16 rows. Each weight byte
  therefore serves 16 rows. `linear_q8_0_gemm` computes a 64 x 64 output tile. Both
  inputs sit in 16640 bytes of LDS, two 64 x 32 tiles with one pad word per k, and
  each lane keeps 4 x 4 outputs in its registers.
- LDS has 32 banks of 4 bytes, so the word at index i sits in bank i % 32 (AMD
  GPUOpen, *RDNA Performance Guide*). The pad word after each k of a GEMM tile
  spreads the staging stores of a wave over all 32 banks.
- The fused runners select the kernel by the row count of a step (`matmulKernel`).
  One row takes the matrix-vector kernel. A Q8_0 matmul of 2 to
  `limits.rowMatvecMax` rows (`limits.max_batch` on both drivers) records the
  matrix-vector kernel once for each row. At these widths the batch kernel reads the
  weights at a fraction of the matrix-vector rate. Each row of a serve step then also
  gets the bits of a one-row step. The other counts below 64 take the batch kernel,
  and 64 rows or more take the GEMM where the family has one. The lm_head follows the
  same rule by its logits rows. On a 9B prefill the GEMM cut the matrix time from
  564 ms to 379 ms.
- The quant of each weight picks its kernels (`quantForms`), so one model can hold
  matrices of more than one quant. Q2_0 follows the rule of Q8_0. Its batch kernel
  steps K in tiles of 32, half a block, and its GEMM is the Q8_0 GEMM source compiled
  with `W_Q2_0`. In a full group of interleaved code words, 4 tiles read the 4 slots of
  the same 8 words. Both kernels visit these 4 tiles in sequence and keep the words in
  registers. So they read 2 code words and one scale for 32 weights. Q4_0 takes the
  matrix-vector kernel for one row only and has no GEMM. The F32 matrix-vector kernel
  serves the small GDN gate matrices. It puts the rows of
  a step on the z axis of the grid, so one dispatch serves every row, and it has no
  batch or GEMM form. A lane issues the loads of 8 steps before it adds them, so it does not wait
  one memory latency for each 32 values of K. The adds keep their order, so the bits stay the
  bits of the lane order.

## 9. Quantized weights without 8-bit storage

A Q8_0 block holds 32 signed 8-bit values and one f16 scale, 34 bytes in all. The
driver class of the reference setup is Vulkan on D3D12. It exposes 16-bit storage
and f16 arithmetic, but no 8-bit storage and no 8-bit integer type in shaders. At
load the engine therefore splits the blocks of each weight into two arrays. One
array holds the f16 scales, and one holds the 8-bit values (`kernels/weights.zig`). A shader reads the 8-bit array
as 32-bit words and takes each value out with `bitfieldExtract(int(word), (i & 3) *
8, 8)`. A Q4_0 shader takes its two 4-bit values out of each byte with a shift and a
mask. A Q2_0 block holds 64 2-bit codes and one f16 scale, 18 bytes in all. Its 16 code
bytes go to the second array, where a shader reads them as 4 words. Code `i` of a block
is the 2 bits at `2 * (i % 16)` of word `i / 16`, and the weight is `scale * (code - 1)`.
The Q2_0 code words of the Qwen path are interleaved at load (section 7).

The IQ2_XXS, IQ4_NL, and Q6_K weights of Inkling-2 take the same route to the same end. At load
`kernels/planes.zig` splits each block into one array for each field: the f16 `d`, the codes or
indices, the signs, and the scales. A Q6_K block, for example, becomes 4 arrays: `d`, `ql`, `qh`,
and the int8 scales. The span kernels then read each array with adjacent lanes on adjacent bytes.

The split also helps the reads: each array is contiguous, so a wave reads the scales
and the values with coalesced loads.

RDNA2 also has 8-bit dot-product instructions. A native driver exposes them to
SPIR-V through `VK_KHR_shader_integer_dot_product`. The kernels of the default build do not
use them: they convert each value to f32 and multiply in f32. A build with `-Dmatmul-input=q8`
uses them in `linear_iq2_xxs_q8`, with two packed dot products of 4 x 8-bit values for each
grid entry (section 7).

## 10. Driver limits

The kernels respect these limits of the driver:

- **Shared memory of one workgroup.** Vulkan on D3D12 and the AMD drivers allow
  32 KiB. RADV allows 64 KiB. The kernels assume 32 KiB, and a compile-time assert
  checks each layout against it (`core/limits.zig`).
- **Storage-buffer range.** Some drivers report the minimum range of the Vulkan
  specification, 128 MiB. The KV cache uses one region for each layer and
  tensor, so the limit applies to one region and not to the whole cache.
- **Two kinds of memory.** A shader reads device-local memory at about 500 GB/s. It
  reads host-visible memory over the bus to the host at about 30 GB/s. The
  weights, the KV, and the scratch therefore live in device-local memory, and uploads
  pass through a host-visible staging buffer. The host frames of the expert frames are
  the one exception: a kernel reads such an expert from host-visible memory.

## 11. One command buffer for each token

A decode step has hundreds of ops. On Llama-3.1-8B it has about 450, and one host
round trip costs about 0.27 ms, so a submit per op takes about 120 ms a token on
synchronization alone. The fused runners record the whole step instead:

```
  per op:  [record op 1][submit][wait] [record op 2][submit][wait] ... hundreds of times
  fused:   [record every dispatch, a barrier between dependent ones][submit][wait]
```

- The weights, the KV, and the scratch stay in VRAM, and each descriptor set is
  bound once, when the runner starts.
- A barrier sits between two dispatches only when the second reads what the first
  wrote.
- `InklingFusedRunner` records an Inkling-2 step the same way. It walks the 48 visits of the
  visit plan in one command buffer, and every op runs over all the rows of the step. The KV
  regions, the window rings, and the conv states stay in VRAM.
- `Qwen4FusedRunner` records a Qwen4 step the same way, in the layer order of its CPU runner. A
  unit of a layer is three dispatches before its token mixer or its experts and one after them.
  The GDN step and the engram gate take one dispatch for each run of rows of one slot. The KV
  regions, the GDN states, the engram conv states, and the device frames of the experts stay in
  VRAM. The host frames stay in host-visible memory, and a kernel reads an expert from the tier
  that the frame table of its layer names. The step ends with one copy of the route ids to a
  host stage, which the host reads after the fence.
- The decode ring (`runtime/gpu/decode_ring.zig`) holds two command buffers. While the
  GPU runs step N, the host records the predicted step N + 1 into the other buffer.
  When the prediction misses, the next step records its own buffer before it submits.
- A model with folded weights reads some matmul inputs in the rotated basis of its file.
  The step then records one `hadamard_rotate` pass after each op that writes such an
  input, in the same command buffer. A layer of a Qwen3.5 model with folded weights
  records 4 passes: after the two norms, after the SwiGLU, and after the attention gate
  or the GDN. The head records 1 more. The rotation of one block lives in
  `hadamard_block.glsl`, an include file of the shaders, so one source fixes the
  order of its operations. That order is the order of the CPU rotation, so the pass
  gives the CPU bits for zero and normal values.

## 12. Why Vulkan?

Vulkan compute runs on AMD, NVIDIA, and Intel GPUs, and on other platforms through a
translation layer, with no vendor toolkit. SYCL, HIP, Kokkos, RAJA, and OpenMP target
each need a C or C++ toolchain. The CPU build has no dependency outside the Zig
standard library, and the GPU build adds only the Vulkan bindings.

## 13. References

- Wen-mei W. Hwu, David B. Kirk, and Izzat El Hajj. *Programming Massively Parallel
  Processors: A Hands-on Approach*, 4th edition. Elsevier, 2022. The textbook for
  the hierarchy, tiling, coalescing, and reductions. Read it for the model, not for
  the CUDA syntax.
- AMD. *"RDNA 2" Instruction Set Architecture: Reference Guide*. 2020.
  <https://docs.amd.com/v/u/en-US/rdna2-shader-instruction-set-architecture>. What
  the hardware runs: waves, registers, LDS, and the dot-product instructions.
- AMD. *RDNA Architecture* (white paper). 2019. <https://gpuopen.com/rdna/>. The
  WGP, the cache hierarchy, and wave32.
- Andrew Pomianowski. *AMD RDNA 2 Gaming Architecture*. Hot Chips 33, 2021.
  <https://hc33.hotchips.org/assets/program/conference/day2/2021%20Hot%20Chips%20RDNA2%20Pomianowski%20Final%2020210820.pdf>.
  The layout of Navi 21, the cache sizes and bandwidths, and the Infinity Cache.
- AMD GPUOpen. *RDNA Performance Guide*. <https://gpuopen.com/learn/rdna-performance-guide/>.
- AMD GPUOpen. *Occupancy explained*. <https://gpuopen.com/learn/occupancy-explained/>.
  How registers and LDS limit the resident waves.
- LLVM. *User Guide for AMDGPU Backend*. <https://llvm.org/docs/AMDGPUUsage.html>,
  with the source in `llvm/lib/Target/AMDGPU`. The occupancy formulas and the
  target features of `gfx1030`.
- Mesa: RADV in `src/amd/vulkan` and its compiler ACO in `src/amd/compiler`.
  <https://gitlab.freedesktop.org/mesa/mesa>. Production Vulkan on AMD, and the
  source of each limit that RADV reports.
- Khronos. The reference pages of `VK_EXT_subgroup_size_control` and
  `VK_KHR_shader_integer_dot_product`. <https://docs.vulkan.org/refpages/latest/>.
- vulkan.gpuinfo.org. The features and limits that each driver reports for a card.
- llama.cpp, the Vulkan backend in `ggml/src/ggml-vulkan`.
  <https://github.com/ggml-org/llama.cpp>. Prior art for the kernels, and the f32
  reference for the numbers.
- zinc. <https://github.com/zolotukhin/zinc>. A Zig inference engine on Vulkan and
  Metal. Its README lists RDNA3 and RDNA4 for AMD.
- Khronos Vulkan-Samples, `samples/api/compute_nbody`.
  <https://github.com/KhronosGroup/Vulkan-Samples>. A small compute sample with
  shared memory.
