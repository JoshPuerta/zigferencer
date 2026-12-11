# Shaders

This directory holds the GLSL compute sources. Each one transforms activation and weight buffers and
holds no host state. Each mirrors a scalar op in `ops/naive.zig`, `ops/gdn.zig`, or
`ops/hadamard.zig`, and none calls another. The build compiles each `.comp` source to a SPIR-V blob
with `glslc` and embeds it with `@embedFile`. A `Pipeline` in
[`../kernels/pipeline.zig`](../kernels/pipeline.zig) wraps each blob. A `.glsl` file holds a body
that kernels include.

## Files

| File | Holds |
| --- | --- |
| `vec_add.comp` | The proof-of-life kernel, `out = a + b`. |
| `residual_add.comp` | The residual add, in place. |
| `rmsnorm.comp` | RMSNorm of one row. |
| `rmsnorm_batch.comp` | RMSNorm of each row of a batch. |
| `qwen_qk_norm.comp` | The per-head Q and K norm of Qwen3.5 full attention. |
| `nextn_pair.comp` | One half of the pair of a next-token block: the RMSNorm of each row into a row of twice the width. |
| `rope.comp` | RoPE of one head at one position. |
| `rope_multi.comp` | RoPE of every head of one token. |
| `rope_multi_batch.comp` | RoPE of every head of a batch of tokens. |
| `swiglu.comp` | The FFN activation, `silu(gate) * up`. |
| `sigmoid_gate.comp` | The output gate of Qwen3.5 full attention. |
| `linear_q8_0.comp` | The bit-exact Q8_0 matvec. |
| `linear_q8_0_reduce.comp` | The Q8_0 matvec with one workgroup per output. |
| `linear_q8_0_subgroup.comp` | The reduce matvec with a subgroup sum. |
| `linear_q8_0_batch.comp` | The Q8_0 batched matmul for prefill. |
| `linear_q8_0_gemm.comp` | The tiled Q8_0 GEMM for prefill. |
| `linear_gemm_split_sum.comp` | The ordered sum of the k-segment planes of the split Q8_0 GEMM, which compiles `linear_q8_0_gemm.comp` with `K_SPLIT`. |
| `linear_q4_0_reduce.comp` | The Q4_0 matvec with one workgroup per output. |
| `linear_q4_0_batch.comp` | The Q4_0 batched matmul. |
| `linear_q2_0_span.comp` | The Q2_0 matvec of 1 to 8 rows in one dispatch: each wave owns 4 outputs over a span of code words. |
| `span_body.glsl` | The include file with the shared main of the span kernels: the lane map, the k segments, the rows, and the tree. With `GROUPED`, the group slots of a step. With `FRAMES`, the frame lookup of a group slot and one pass 1 loop for each tier. |
| `block_unit_body.glsl` | The include file with the main of the one-row blob of `linear_q4_k_group` and `linear_q5_k_group`. Its decode steps a block unit, the vec4s `L` and `L + 32` of one block, and macros write out each output, so the blob holds no local array. A row has the bits of the chunk blobs, which include `span_body.glsl`. The host runs it only when each k segment holds whole blocks. |
| `block_unit_chunk_body.glsl` | The include file with the main of the blob of 8 rows of `linear_q4_k_group` and `linear_q5_k_group`. Its decode steps block units as `block_unit_body.glsl` does, and a guard skips the row trips past the pairs of a chunk. The chunk loads the input row of each chunk row once. A row has the bits of the one-row blob. The host runs it only when each k segment holds whole blocks. |
| `linear_iq2_xxs_group.comp` | The IQ2_XXS expert gate-up over the pairs of a step, grouped by expert. With `SITU`, SiTU in the store. |
| `linear_iq2_xxs_q8.comp` | The expert gate-up of `-Dmatmul-input=q8`: the input of each row as 8-bit values with one scale per 32, and two packed 4 x 8-bit dot products for each grid entry. Its raw outputs equal `linearIq2XxsQ8` of `src/ops/q8_input.zig` bit for bit. With `SITU`, SiTU in the store. |
| `q8_quantize.glsl` | The include file with the q8 epilogue: a kernel copies its output row to shared memory, and the file writes the 8-bit values and the scale of each block of 32. `inkling_mix` and `inkling_control` include it with `Q8` in a q8 build. |
| `linear_iq4_nl_group.comp` | The IQ4_NL expert down over the pairs of a step, grouped by expert. The Q2_0 form compiles `linear_q2_0_span.comp` with `GROUPED`. With `FRAMES`, each grouped kernel reads the device part or the host part of the frame of its expert. |
| `study_q2_down.comp` | Four forms of the grouped Q2_0 expert down at 8 rows, each with the bits of the production blob. Only `gpu-selftest moe --study q2down` runs them. |
| `study_kq.comp`, `study_kq_body.glsl` | Four forms of the Q4_K expert gate-up at one row: the byte column decode, the block unit, the segment walk, and both. Each form has the bits of the production blob. Only `gpu-selftest moe --study kq` runs them. |
| `study_gdn_memory.comp` | The GDN step of Qwen4 with every float operation `precise` and no other change. Only `gpu-selftest gdn --study g1` runs it. |
| `study_gdn_hold.comp` | The GDN step of Qwen4 with the state of a value head in registers: the hold form, and with `HEAD_LANES` the lanes form. Under `PRECISE` each form gives the bits of `study_gdn_memory.comp`. Only `gpu-selftest gdn --study g1` runs them. |
| `study_gdn_parts.comp` | The lanes form of the Qwen4 GDN step with each state column split over 2 or 4 lanes, and each sum passed from lane to lane in key order. Only `gpu-selftest gdn --study g1` runs it. |
| `study_topk_word.comp` | The word form of the softmax top k, with the ids, the weights, and the one-row group arrays of the production blobs. Only `gpu-selftest gated --study e0` runs it. |
| `study_index.comp` | The kernels of the Qwen4 indexer: the score words of the candidate groups, the digit counts of the radix selection, and the selection list, each with the bits of the CPU functions of `src/ops/indexer.zig`. Only `gpu-selftest indexer` runs them. |
| `linear_q6_k_span.comp` | The Q6_K head of 1 to 8 rows over the span map. With `SOFTCAP`, the softcap of the file in the store. |
| `moe_topk.comp` | The router top k of each row and the route weights of its picks. At one row the softmax form also writes the arrays of `moe_groups.comp`. |
| `moe_groups.comp` | The pairs of a step sorted by expert, and the list of the used experts. |
| `moe_sum_conv.comp` | The expert sum in rank order, the post conv, the residual into the stream, and the keep rule of one visit. |
| `inkling_mix.comp` | The depth mix of an Inkling-2 visit (0 to 4 queries over up to 16 states), with an optional RMS norm of each output. A lane loads its elements of each state once into registers, and every pass reads them there. |
| `inkling_gate.comp` | The loop gate of each row and controller. |
| `inkling_control.comp` | The loop control of each row, with its RMS norm. |
| `inkling_prep.comp` | The K and V short convs, the clips of Q, K, and R, the norm of V, the log scale, and the KV write of each row. Its `KV_F16` form stores f16 rows. |
| `inkling_conv_res.comp` | The post conv of the attention output and the block rule into the FFN input. |
| `linear_q2_0_batch.comp` | The Q2_0 batched matmul. The Q2_0 GEMM compiles `linear_q8_0_gemm.comp` with `W_Q2_0`. |
| `linear_f32_reduce.comp` | The F32 matvec of small matrices, with the rows of a step on the grid z axis. |
| `attention.comp` | Decode attention for a row that fits the split length. |
| `attention_batch.comp` | Causal prefill attention over the resident prefix of a chunk. |
| `attention_multi_stream.comp` | Decode attention over independent K and V slabs. |
| `attention_split.comp` | The first pass of attention for a row past the split length. With `REL_BIAS`, the pass of an Inkling-2 visit: every row in one dispatch, the bias of a distance on the fly, and a tiled fold with a rescale. |
| `attention_split_body.glsl` | The include file with the shared main of `attention_split.comp`, so the plain blobs and the `REL_BIAS` blobs share one source. |
| `attention_merge.comp` | The second pass: the ordered merge of the split records. With `REL_BIAS`, the merge starts from the sink record and ends with the output gate. |
| `kv_commit_f16.comp` | The f32 to f16 narrowing of the KV commit scratch. |
| `gdn_decode.comp` | The Gated-DeltaNet step of one token or of a run of rows of one slot. The memory form serves every shape. With `HEAD_LANES`, the lanes form gives each value head 128 lanes and holds the state in registers for the run. Every float operation is `precise`, so both forms give equal bits. |
| `gdn_chunk_conv.comp` | The conv and norm frontend of chunked GDN prefill. |
| `gdn_chunk_scan.comp` | The chunked delta-rule scan. |
| `gdn_chunk_norm.comp` | The gated RMSNorm of chunked GDN prefill. |
| `index_select.comp` | The radix selection of the Qwen4 indexer: the score words of the candidate groups (`index_score`), one digit of the threshold a stage (`index_digit`), and the selection list (`index_list`), each with the bits of the CPU functions of `src/ops/indexer.zig`. |
| `index_norm.comp` | The RMS norm of the index query heads and of the mean of each closing group of index keys, before the RoPE. |
| `memory_roof_read.comp` | The read roof: a read of a whole buffer, one word per lane per step. |
| `hadamard_rotate.comp` | The Hadamard rotation of a matmul input, into a second buffer or in place. |
| `hadamard_block.glsl` | The include file with the rotation of one block of 1024 values. |

## How the pieces fit

Each shader is self-contained: set-0 storage buffers in, shape in push constants, one result buffer
out. The recording side binds the buffers and sequences the dispatches. The shaders form families
that a runner swaps by shape.

| Value | File | Holds | Made by | Read by |
| --- | --- | --- | --- | --- |
| Matvec family | `linear_q8_0.comp`, `_reduce`, `_subgroup`, `linear_q4_0_reduce.comp`, `linear_q2_0_span.comp`, `linear_q6_k_span.comp`, `linear_f32_reduce.comp` | One matmul over one storage-buffer surface | `build.zig` | `LinearQ80`, `LinearReduce`, `LinearSpan`, `LinearHead`, `LinearQ80Subgroup` |
| Grouped expert family | `linear_iq2_xxs_group.comp`, `linear_iq4_nl_group.comp`, `linear_q2_0_span.comp` with `GROUPED` | The expert linears over the pairs of a step, one group slot on the grid y axis | `build.zig` | `LinearGroup` |
| MoE routing | `moe_topk.comp`, `moe_groups.comp` | The picks of each row, and the pairs sorted by expert | `build.zig` | `MoeTopK`, `MoeGroups` |
| Inkling-2 row kernels | `inkling_*.comp`, `moe_sum_conv.comp` | The ops of a visit around the matmuls, over every row of a step | `build.zig` | `InklingMix`, `InklingGate`, `InklingControl`, `InklingPrep`, `InklingConvRes`, `MoeSumConv` |
| Batch matmul family | `linear_q8_0_batch.comp`, `linear_q8_0_gemm.comp`, `linear_gemm_split_sum.comp`, `linear_q4_0_batch.comp`, `linear_q2_0_batch.comp` | The same matmul with a row count `b` | `build.zig`, `table_gated.zig` | `LinearBatch`, `LinearGemm`, `LinearGemmSplit` |
| Attention family | `attention*.comp` | A resident pass, or a split pass and a merge | `build.zig` | `Attention`, `AttentionBatch`, `AttentionMultiStream`, `AttentionSplit`, `InklingAttention` |
| GDN family | `gdn_*.comp` | The decode step, or the three chunked prefill passes | `build.zig` | `GdnDecode`, `GdnChunkParallel` |
| Rotation | `hadamard_rotate.comp`, `hadamard_block.glsl` | One pass after the op that writes the input of a folded weight | `build.zig` | `HadamardRotate` |

A decode layer composes the families in this order.

```
  rmsnorm --> linear_q8_0* (Q, K, V) --> rope[_multi] --> attention
                                                              |
        (a Qwen3.5 GDN layer swaps gdn_decode in for this     |
         block, and a full-attention layer adds               |
         qwen_qk_norm and sigmoid_gate)                       v
  residual_add <-- linear_q8_0* (out proj) <------------ attention output
      |
      v
  rmsnorm --> linear_q8_0* (gate, up) --> swiglu --> linear_q8_0* (down) --> residual_add
```

A deeper row takes the split path, and a GDN prefill takes three passes.

```
  attention.comp                     a row of at most limits.attn_split_len positions
  attention_split --> attention_merge    a deeper decode or prefill row
  gdn_decode                         one token
  gdn_chunk_conv --> gdn_chunk_scan --> gdn_chunk_norm    a prefill chunk
```

The variants of a family hide behind one shape. Every `linear_*` kernel uses the same four
bindings. The F32 reduce reads no quants binding, and the host binds its weight there too. The
batch and GEMM forms add the row count `b` to the push constants. A runner picks `_reduce` for a
`B = 1` decode and `_batch` or `_gemm` for prefill, and no caller changes. In `attention_batch` the
rows share one cache and differ by causal `t_len`. In `attention_multi_stream` the rows share
`t_len` and differ by K and V slab.

## Rules

- **One source can compile more than once.** The `defines` column of the `vulkan_shaders` table in
  `build.zig` reaches `glslc` as `-D<name>`. The attention shaders `attention`, `attention_batch`,
  `attention_multi_stream`, and `attention_split` use it to produce a KV-f32 blob and a KV-f16 blob
  each. `attention_merge` reads only f32 records, so it compiles once. `gdn_decode`,
  `gdn_chunk_scan`, and `gdn_chunk_norm` compile a second time with `GROUPED_HEADS`, for a model
  whose folded `ssm_out` reads the value heads in the grouped order.
- **The q8 input form has a table of its own.** The `q8_shaders` table of `build.zig` holds the q8
  gate-up and the `Q8` forms of the mix and the control. Only `-Dmatmul-input=q8` embeds them, and
  `lint-shaders` compiles them in every build. Their blobs live in `../kernels/spirv_q8.zig`.
- **Two kernel groups have table files.** `table_experts.zig` holds the rows of the expert
  kernels, and `table_gated.zig` holds the rows of the gated residual kernels. Each file holds a
  `rows` list of `ShaderRow` values (`shader_rows.zig`), and `build.zig` appends both lists to
  `vulkan_shaders`. The blobs of each file live in its own blob file,
  `../kernels/spirv_experts.zig` and `../kernels/spirv_gated.zig`, each with its own
  `ordered_blobs` list. A blob name must be unique over the three tables, because it is the
  import name of the blob. So a new kernel gets one row in the table of its group and one embed
  and name in the blob file of that table.
- **A loop of float operations unrolls in the source.** The `spirv-opt` loop unroller of `glslc -O`
  drops NoContraction from the copies that it makes of an `[[unroll]]` loop. So a kernel whose bits
  follow from the add order unrolls such a loop with a macro that calls `precise` helpers, as
  `linear_q8_0_reduce` and `inkling_mix` do. A loop that holds only loads can keep
  `[[unroll]]`. The `ordered_blobs` list of each blob file names the blobs that must mark every
  float add, subtract, and multiply, and its test fails on a blob with an open one. A per-lane
  array that a kept loop indexes goes to scratch memory on the native driver. So
  `linear_q2_0_span` writes out the loops of pass 1, and the `local_read_prefixes` test of
  `spirv.zig` fails on a blob of those families that reads a local array at a run-time index.
- **An include file holds a body that kernels share.** `hadamard_block.glsl` is the rotation of one
  block, so one source fixes the order of its operations. `span_body.glsl` is the span skeleton of
  the Q2_0, Q6_K, and grouped linears. A kernel gives it four hooks, `SPAN_SETUP`, `SPAN_UNITS`,
  `SPAN_UNIT(u)`, and `SPAN_STORE(g, r, o)`, as macros, so the kernel keeps the token stream of its
  own `main`. `block_unit_body.glsl` and `block_unit_chunk_body.glsl` take the same hooks for the blobs
  of one row and of 8 rows of the Q4_K and Q5_K kernels. `attention_split_body.glsl` is the main of the split pass. The `includes` column of the
  `vulkan_shaders` table names the files that an entry includes, and the build compiles the entry
  again when one of them changes. `tools/shader_lint.zig` reads a `.glsl` file with the rules of a
  kernel.
- **Bit-exact or a measured tolerance, and nothing between.** A bit-exact kernel keeps the CPU
  reduction order and marks every accumulator `precise`. Then the device compiler cannot fuse `a*b +
  c` into an `fma`. The bit-exact kernels are `vec_add`, `residual_add`, `linear_q8_0`,
  `kv_commit_f16`, `hadamard_rotate`, `inkling_conv_res`, and `moe_sum_conv`. A kernel that reorders a reduction, or that reads a GPU
  transcendental, declares a measured `.relative` value on its `Pipeline` wrapper in `../kernels/`.
  The `Numerics` section of each header names the value its wrapper declares. `tools/bench.zig`
  prints the relative error per variant and fails the line on drift. `qwen_qk_norm.comp` is the one
  kernel whose wrapper declares no tolerance, and the token-hash gates cover it.
- **The split length bounds the resident attention shaders.** `attention.comp`,
  `attention_multi_stream.comp`, and `attention_batch.comp` hold every score of a row in shared
  memory. The row has `limits.attn_split_len` positions. That limit reaches `glslc` as `ATTN_SPLIT`.
  The host dispatches them only for a row that fits. A deeper decode or prefill row takes
  `attention_split.comp`, one workgroup per split and run of query heads, then
  `attention_merge.comp`. The merge combines the splits in ascending split order, so one depth gives
  one result bit for bit. The resident decode shaders hold no per-lane register array, so they carry
  no `head_dim` bound. The split pass stages the q row of a head in shared memory of
  `limits.attn_max_head_dim` floats. That limit reaches `glslc` as `ATTN_D_MAX`. Each GPU runner
  refuses at boot a model whose `head_dim` is past that width or not a multiple of 8. Each dispatch
  asserts both rules.
- **Storage packing follows the device, not taste.** The target driver exposes 16-bit storage and
  fp16 arithmetic, so scales are `float16_t`. It exposes neither 8-bit storage nor `shaderInt8`, so
  the host packs four i8 quants per `uint`, little-endian. The kernels decode with
  `bitfieldExtract(int, off, 8)`, which sign-extends the way `@as(i8, @bitCast(byte))` does on the
  CPU. The Q4_0 kernels unpack a nibble as `(nibble - 8) * scale`. The Q2_0 kernels read the 16
  code bytes of a block as 4 words and unpack a 2-bit code as `(code - 1) * scale`. The load
  interleaves the code words of an output in groups of 32. Word `w` holds the codes of 4 input
  vec4s, one per slot `s`, and code `b` of slot `s` sits at bits `8b + 2s`. The IQ2_XXS, IQ4_NL,
  and Q6_K kernels read planes: the upload splits each block into arrays of one field each (`d`,
  the codes, the signs, the scales), so the lanes of a wave read adjacent bytes of each array.
- **The f16 narrowing pins its rounding rule.** `kv_commit_f16.comp` declares the SPIR-V
  `RoundingModeRTE` execution mode at width 16 through `GL_EXT_spirv_intrinsics`. The device then
  rounds to nearest even by declaration and not by default. `tests/vulkan_kv_commit_f16_test.zig`
  compares raw f16 bit patterns, never widened values.
- **Every workgroup size is a multiple of RDNA2 wave32.** The matvec and batch matmuls run 32 lanes,
  one wave. The Q2_0 span matvec runs 128 lanes, four waves. The attention, narrowing, and RoPE
  kernels run 64 lanes, two waves. The GDN decode, conv, and norm kernels run 128 lanes, one per
  head-dim index. The GDN scan runs 32 lanes, one per state column of its block. The elementwise
  kernels, the norms, the GEMM, and the Hadamard rotation run 256 threads, eight waves. In a kernel with a `barrier()`, a tail lane masks its write and
  never returns early. The whole wave must reach every cooperative load and every `barrier()`.
- **The f32 attention blobs are unchanged by the KV variants.** One source compiles twice. Only the
  storage type of the K and V bindings moves. The loads widen to `float` at the read, the score
  buffer stays `shared float`, the accumulators stay `precise float`, and the element indexing is
  unchanged.
- **Every kernel has a named CPU reference.** `gpu-selftest` checks the matmul, the attention, and
  the GDN kernels against `ops/naive.zig` and `ops/gdn.zig` on random inputs. Each kernel must stay
  within its declared tolerance. On the Zig side an assert holds the Q8_0 and Q4_0 block geometry
  equal to `core/dtype.zig`.

## The form of a shader

The header comment of each shader is its specification. It holds labeled sections in this order:
`What`, `Math`, `Schedule`, `Memory`, `Hardware`, `Numerics`, `Bindings`, and `Defines`. A tiny
kernel keeps `What`, `Hardware`, `Numerics`, and `Bindings`. Inside `main`, `// Pass N:` labels
match the pass entries of `Schedule`.
