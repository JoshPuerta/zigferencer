//! Scalar f32 reference ops, the full set a Llama or Qwen3.5 forward pass needs. That set is
//! matmul, embed lookup, RMSNorm, SwiGLU/SiLU, residual add, RoPE, decode attention as row parts
//! with an ordered merge, the key-head unit of the GDN step, and the Hadamard rotation. Every other
//! backend re-exports the remaining ops from here. It overrides the linear kernels, and the SIMD
//! backends also override the attention part kernel, the serial row, the elementwise ops, the GDN
//! key-head unit, and the Hadamard rotation.
//!
//! Reference. This file is the correctness reference. Every other variant must match its output
//! inside a stated tolerance. No fusion, no shortcuts. Each op asserts its shape preconditions and,
//! under runtime safety, a finiteness postcondition. Boundary inputs are `Tensor`, and inner
//! slices are raw `[]f32` the caller owns.
//!
//! Linear layout. `out = input @ W.T` with `W` in `[out, in]` row-major, the PyTorch layout that
//! GGUF stores. GGUF's `weight.shape = [in, out]` is the reversed shape. The embed table is
//! PyTorch `[vocab, embed_dim]`, so GGUF `shape[0]` is `embed_dim` and `shape[1]` is the vocab.
//!
//! Quant blocks. The weights of one output take `in / 32` blocks, except Q6_K and Q2_0.
//! - Q8_0: 34 bytes, an f16 scale and 32 i8 values.
//! - Q4_0: 18 bytes, an f16 scale and 16 packed bytes. Weight `i` (i < 16) is the LOW nibble of
//!   byte `i`, and weight `i + 16` is the HIGH nibble. A nibble in [0, 15] dequantizes as
//!   `(nibble - 8) * scale`.
//! - Q4_1: 20 bytes, an f16 scale `d`, an f16 min `m`, and 16 packed bytes in the Q4_0 order. A
//!   nibble dequantizes as `nibble * d + m`, with no -8 bias. The `m` term carries that bias.
//! - Q6_K: a superblock of 256 values in 210 bytes, `ql[128]` (low 4 bits) | `qh[64]` (high 2
//!   bits) | `scales[16]` (i8) | `d` (f16). Each value is `d * scale * (q6 - 32)`, where the
//!   6-bit `q6` comes from one ql nibble plus two qh bits. This is the GGUF `block_q6_K`. The
//!   linear op dequantizes one superblock at a time into a 256-element stack buffer, so the
//!   caller needs no scratch. A Q4_0 GGUF file keeps its logit head in Q6_K.
//! - Q2_0: a block of 64 values in 18 bytes, an f16 scale `d` and `qs[16]`. Weight `j` is the
//!   2-bit code `(qs[j / 4] >> 2 * (j % 4)) & 3`, and it dequantizes as `(code - 1) * d`. Code 3
//!   gives +2. The format allows it, so a kernel must decode it.
//! - Q4_K, Q5_K, IQ2_XXS, and IQ4_NL: `quant_decode.zig` holds their index maps, their dequants,
//!   and their linears. This file re-exports them, and a Q4_K or an IQ4_NL table can embed.
//! - BF16 and F16: a table of either widens each value of the row to f32 with the exact widen of
//!   `io/gguf/widen.zig`.
//!
//! Batch. A batched linear runs `batch` input rows against one weight. Row b reads
//! `inputs[b * in ..][0..in]` and writes `outs[b * out_stride ..][0..out]`. `out_stride` lets a
//! caller slice the outputs of the weight and still write into full-width rows, as
//! `parallel.linearBatch` does. The j-outer and b-inner nest streams the weights of each output
//! once for all inputs. For one (row, output) pair the reduction order is exactly the B=1 order,
//! so each row is bit-identical to a B=1 call. The engine batch tests pin that.
//!
//! RoPE. `RopeStyle` must match the layout of the GGUF Q and K weights. The llama family uses
//! `norm`, and the qwen family uses `neox`. The wrong style scrambles attention geometry, and
//! greedy decode degenerates into loops. `freq_factors` is the per-pair frequency divisor from a
//! `rope_freqs.weight` tensor (Llama-3.1 long-context scaling). Pair i rotates by
//! `pos * base^(-2i/D) / freq_factors[i]`. Null is classic RoPE.
//!
//! Attention. The part kernel, the merge, and the serial row live in
//! `attention_naive.zig`, and this file re-exports their names. The relative-bias attention of
//! Inkling-2 is the scalar form of `inkling.zig`.

const std = @import("std");
const attention_naive = @import("attention_naive.zig");
const dtype = @import("../core/dtype.zig");
const gdn = @import("gdn.zig");
const hadamard = @import("hadamard.zig");
const inkling = @import("inkling.zig");
const limits = @import("../core/limits.zig");
const op_requires = @import("../core/op_requires.zig");
const quant_decode = @import("quant_decode.zig");
const Tensor = @import("../core/tensor.zig").Tensor;
const widen = @import("../io/gguf/widen.zig");

// -- constants --------------------------------------------------------------

/// The pairs per block of `ropeHeads`. A wider rope runs in several blocks, and the cosine and
/// sine tables take this size on the stack.
const rope_block_pairs: usize = limits.attn_max_head_dim / 2;

/// The naive variant runs anywhere.
pub const requires: op_requires.OpRequires = .{ .arch = .any };

/// The weight of one `swiglu` element in FLOPs of the `simd_pf` Q8_0 matmul, the op of the floor
/// sweep. One scalar element takes as long as this many FLOPs of that matmul. The `linearF32Q80`
/// and `swiglu` lines of `zig build bench` give both rates.
pub const swiglu_flops_per_element: u64 = 176;

/// The weight of one rotated element at block 1024 in FLOPs of the `simd_pf` Q8_0 matmul. The
/// `linearF32Q80` and `rotate` lines of `zig build bench` give both rates.
pub const hadamard_flops_per_element: u64 = 70;

// -- types ------------------------------------------------------------------

/// Which lanes form a RoPE rotation pair. The angle for pair i is the same either way.
/// Only the memory layout differs.
pub const RopeStyle = enum {
    /// Adjacent pairs (x[2i], x[2i+1]).
    norm,
    /// Half-split pairs (x[i], x[i + rope_dim/2]).
    neox,
};

/// The rope values of one model. `thetas` holds the base angle of each rotated pair, so the
/// rotated width is `2 * thetas.len`. `factors` is the frequency divisor of each pair, or null
/// for the plain frequencies.
pub const RopeTable = struct {
    thetas: []const f32,
    factors: ?[]const f32,
};

/// Where element `k` of a Q6_K superblock keeps its bits. With `h = k / 128`, `c = k % 128 / 32`,
/// and `l = k % 32`, the low 4 bits are nibble `c / 2` of `ql[64h + 32(c % 2) + l]`. The high 2
/// bits sit at shift `2c` of `qh[32h + l]`, and the scale is `scales[8h + 2c + l / 16]`.
const Q6KPlace = struct {
    ql_byte: u7,
    ql_nibble: u1,
    qh_byte: u6,
    qh_shift: u3,
    scale: u4,
};

// -- api: gdn -----------------------------------------------------------------

/// The key-head unit of the GDN step, the scalar reference of `gdn.zig`.
pub const gdnStepKeyHead = gdn.stepKeyHead;

// -- api: hadamard ------------------------------------------------------------

/// The input rotation of a folded weight and its inverse for an embedding row, the scalar
/// reference of `hadamard.zig`.
pub const hadamardRotateBlocks = hadamard.rotateBlocks;
pub const hadamardUnrotateEmbedding = hadamard.unrotateEmbedding;

// -- api: linear --------------------------------------------------------------

/// Linear layer: `out = input @ W.T`.
pub fn linearF32(input: []const f32, weight: Tensor, out: []f32) void {
    std.debug.assert(weight.dtype == .f32);
    std.debug.assert(weight.n_dims == 2);

    const in_features: usize = @intCast(weight.shape[0]);
    const out_features: usize = @intCast(weight.shape[1]);
    std.debug.assert(input.len == in_features);
    std.debug.assert(out.len >= out_features);

    const w = std.mem.bytesAsSlice(f32, weight.data);
    var j: usize = 0;
    while (j < out_features) : (j += 1) {
        var sum: f32 = 0;
        var k: usize = 0;
        while (k < in_features) : (k += 1) {
            sum += input[k] * w[j * in_features + k];
        }

        out[j] = sum;
    }

    if (std.debug.runtime_safety) {
        for (out[0..out_features]) |x| {
            std.debug.assert(std.math.isFinite(x));
        }
    }
}

/// Linear layer with Q8_0 weights.
pub fn linearF32Q80(input: []const f32, weight: Tensor, out: []f32) void {
    std.debug.assert(weight.dtype == .q8_0);
    std.debug.assert(weight.n_dims == 2);

    const in_features: usize = @intCast(weight.shape[0]);
    const out_features: usize = @intCast(weight.shape[1]);
    std.debug.assert(input.len == in_features);
    std.debug.assert(out.len >= out_features);
    std.debug.assert(in_features % 32 == 0);

    const output_bytes = (in_features / 32) * 34;
    var j: usize = 0;
    while (j < out_features) : (j += 1) {
        const output_off = j * output_bytes;
        var sum: f32 = 0;
        var blk: usize = 0;
        while (blk < in_features / 32) : (blk += 1) {
            const blk_off = output_off + blk * 34;
            const scale = f16BitsToF32(std.mem.readInt(u16, weight.data[blk_off..][0..2], .little));
            var i: usize = 0;
            while (i < 32) : (i += 1) {
                const v: i8 = @bitCast(weight.data[blk_off + 2 + i]);
                sum += input[blk * 32 + i] * scale * @as(f32, @floatFromInt(v));
            }
        }

        out[j] = sum;
    }

    if (std.debug.runtime_safety) {
        for (out[0..out_features]) |x| {
            std.debug.assert(std.math.isFinite(x));
        }
    }
}

/// Batched linear: `batch` input rows against one f32 weight.
/// Each row is bit-identical to a B=1 `linearF32` call.
pub fn linearF32Batch(
    inputs: []const f32,
    weight: Tensor,
    outs: []f32,
    batch: usize,
    out_stride: usize,
) void {
    // Check the shapes.
    std.debug.assert(weight.dtype == .f32);
    std.debug.assert(weight.n_dims == 2);
    std.debug.assert(batch > 0);

    const in_features: usize = @intCast(weight.shape[0]);
    const out_features: usize = @intCast(weight.shape[1]);
    std.debug.assert(inputs.len == batch * in_features);
    std.debug.assert(out_stride >= out_features);
    std.debug.assert(outs.len >= (batch - 1) * out_stride + out_features);

    // Dot each batch row with the weights of each output.
    const w = std.mem.bytesAsSlice(f32, weight.data);
    var j: usize = 0;
    while (j < out_features) : (j += 1) {
        var b: usize = 0;
        while (b < batch) : (b += 1) {
            const input = inputs[b * in_features ..][0..in_features];
            var sum: f32 = 0;
            var k: usize = 0;
            while (k < in_features) : (k += 1) {
                sum += input[k] * w[j * in_features + k];
            }

            outs[b * out_stride + j] = sum;
        }
    }

    // Check that the outputs are finite.
    if (std.debug.runtime_safety) {
        var b: usize = 0;
        while (b < batch) : (b += 1) {
            for (outs[b * out_stride ..][0..out_features]) |x| {
                std.debug.assert(std.math.isFinite(x));
            }
        }
    }
}

/// Batched linear with Q8_0 weights.
/// The block walk and accumulation order are those of `linearF32Q80`.
pub fn linearF32Q80Batch(
    inputs: []const f32,
    weight: Tensor,
    outs: []f32,
    batch: usize,
    out_stride: usize,
) void {
    std.debug.assert(weight.dtype == .q8_0);
    std.debug.assert(weight.n_dims == 2);
    std.debug.assert(batch > 0);

    const in_features: usize = @intCast(weight.shape[0]);
    const out_features: usize = @intCast(weight.shape[1]);
    std.debug.assert(inputs.len == batch * in_features);
    std.debug.assert(out_stride >= out_features);
    std.debug.assert(outs.len >= (batch - 1) * out_stride + out_features);
    std.debug.assert(in_features % 32 == 0);

    // Walk the outputs of the weight once, and every batch row against each.
    const output_bytes = (in_features / 32) * 34;
    var j: usize = 0;
    while (j < out_features) : (j += 1) {
        const output_off = j * output_bytes;
        var b: usize = 0;
        while (b < batch) : (b += 1) {
            const input = inputs[b * in_features ..][0..in_features];
            var sum: f32 = 0;
            var blk: usize = 0;
            while (blk < in_features / 32) : (blk += 1) {
                const blk_off = output_off + blk * 34;
                const scale = f16BitsToF32(
                    std.mem.readInt(u16, weight.data[blk_off..][0..2], .little),
                );
                var i: usize = 0;
                while (i < 32) : (i += 1) {
                    const v: i8 = @bitCast(weight.data[blk_off + 2 + i]);
                    sum += input[blk * 32 + i] * scale * @as(f32, @floatFromInt(v));
                }
            }

            outs[b * out_stride + j] = sum;
        }
    }

    // Check that every output is finite.
    if (std.debug.runtime_safety) {
        var b: usize = 0;
        while (b < batch) : (b += 1) {
            for (outs[b * out_stride ..][0..out_features]) |x| {
                std.debug.assert(std.math.isFinite(x));
            }
        }
    }
}

/// Per-row batch fallback over any B=1 linear kernel, bit-identical to one call per row.
/// A variant without a batched microkernel exports it over its own kernels.
pub fn linearBatchPerRow(
    comptime kernel: fn ([]const f32, Tensor, []f32) void,
    inputs: []const f32,
    weight: Tensor,
    outs: []f32,
    batch: usize,
    out_stride: usize,
) void {
    std.debug.assert(weight.n_dims == 2);
    std.debug.assert(batch > 0);

    const in_features: usize = @intCast(weight.shape[0]);
    const out_features: usize = @intCast(weight.shape[1]);
    std.debug.assert(inputs.len == batch * in_features);
    std.debug.assert(out_stride >= out_features);
    std.debug.assert(outs.len >= (batch - 1) * out_stride + out_features);

    var b: usize = 0;
    while (b < batch) : (b += 1) {
        kernel(
            inputs[b * in_features ..][0..in_features],
            weight,
            outs[b * out_stride ..][0..out_features],
        );
    }
}

/// Linear layer with Q4_0 weights.
pub fn linearF32Q40(input: []const f32, weight: Tensor, out: []f32) void {
    std.debug.assert(weight.dtype == .q4_0);
    std.debug.assert(weight.n_dims == 2);

    const in_features: usize = @intCast(weight.shape[0]);
    const out_features: usize = @intCast(weight.shape[1]);
    std.debug.assert(input.len == in_features);
    std.debug.assert(out.len >= out_features);
    std.debug.assert(in_features % 32 == 0);

    const output_bytes = (in_features / 32) * 18;
    var j: usize = 0;
    while (j < out_features) : (j += 1) {
        const output_off = j * output_bytes;
        var sum: f32 = 0;
        var blk: usize = 0;
        while (blk < in_features / 32) : (blk += 1) {
            const blk_off = output_off + blk * 18;
            const scale = f16BitsToF32(std.mem.readInt(u16, weight.data[blk_off..][0..2], .little));
            var i: usize = 0;
            while (i < 16) : (i += 1) {
                const byte = weight.data[blk_off + 2 + i];
                const lo: i32 = @as(i32, @intCast(byte & 0x0F)) - 8;
                const hi: i32 = @as(i32, @intCast(byte >> 4)) - 8;
                sum += input[blk * 32 + i] * scale * @as(f32, @floatFromInt(lo));
                sum += input[blk * 32 + 16 + i] * scale * @as(f32, @floatFromInt(hi));
            }
        }

        out[j] = sum;
    }

    if (std.debug.runtime_safety) {
        for (out[0..out_features]) |x| {
            std.debug.assert(std.math.isFinite(x));
        }
    }
}

/// Batched Q4_0 linear through the per-row fallback, bit-identical to `linearF32Q40`.
pub fn linearF32Q40Batch(
    inputs: []const f32,
    weight: Tensor,
    outs: []f32,
    batch: usize,
    out_stride: usize,
) void {
    std.debug.assert(weight.dtype == .q4_0);

    linearBatchPerRow(linearF32Q40, inputs, weight, outs, batch, out_stride);
}

/// Linear layer with Q4_1 weights.
pub fn linearF32Q41(input: []const f32, weight: Tensor, out: []f32) void {
    // Check the shapes.
    std.debug.assert(weight.dtype == .q4_1);
    std.debug.assert(weight.n_dims == 2);

    const in_features: usize = @intCast(weight.shape[0]);
    const out_features: usize = @intCast(weight.shape[1]);
    std.debug.assert(input.len == in_features);
    std.debug.assert(out.len >= out_features);
    std.debug.assert(in_features % 32 == 0);

    // Dot the weights of each output, one block at a time.
    const output_bytes = (in_features / 32) * 20;
    var j: usize = 0;
    while (j < out_features) : (j += 1) {
        const output_off = j * output_bytes;
        var sum: f32 = 0;
        var blk: usize = 0;
        while (blk < in_features / 32) : (blk += 1) {
            const blk_off = output_off + blk * 20;
            const d = f16BitsToF32(std.mem.readInt(u16, weight.data[blk_off..][0..2], .little));
            const m = f16BitsToF32(
                std.mem.readInt(u16, weight.data[blk_off + 2 ..][0..2], .little),
            );
            var i: usize = 0;
            while (i < 16) : (i += 1) {
                const byte = weight.data[blk_off + 4 + i];
                const lo: f32 = @floatFromInt(byte & 0x0F);
                const hi: f32 = @floatFromInt(byte >> 4);
                sum += input[blk * 32 + i] * (lo * d + m);
                sum += input[blk * 32 + 16 + i] * (hi * d + m);
            }
        }

        out[j] = sum;
    }

    // Check that the outputs are finite.
    if (std.debug.runtime_safety) {
        for (out[0..out_features]) |x| {
            std.debug.assert(std.math.isFinite(x));
        }
    }
}

/// Batched Q4_1 linear via the per-row fallback.
pub fn linearF32Q41Batch(
    inputs: []const f32,
    weight: Tensor,
    outs: []f32,
    batch: usize,
    out_stride: usize,
) void {
    std.debug.assert(weight.dtype == .q4_1);

    linearBatchPerRow(linearF32Q41, inputs, weight, outs, batch, out_stride);
}

/// Linear layer with Q6_K weights, with `in / 256` superblocks per output. It allocates nothing.
pub fn linearF32Q6K(input: []const f32, weight: Tensor, out: []f32) void {
    std.debug.assert(weight.dtype == .q6_k);
    std.debug.assert(weight.n_dims == 2);

    const in_features: usize = @intCast(weight.shape[0]);
    const out_features: usize = @intCast(weight.shape[1]);
    std.debug.assert(input.len == in_features);
    std.debug.assert(out.len >= out_features);
    std.debug.assert(in_features % 256 == 0);

    const n_super = in_features / 256;
    const output_bytes = n_super * 210;
    var j: usize = 0;
    while (j < out_features) : (j += 1) {
        const output_off = j * output_bytes;
        var sum: f32 = 0;
        var sb: usize = 0;
        while (sb < n_super) : (sb += 1) {
            var tmp: [256]f32 = undefined;
            dequantQ6K(weight.data[output_off + sb * 210 ..][0..210], &tmp);
            for (0..256) |i| {
                sum += input[sb * 256 + i] * tmp[i];
            }
        }

        out[j] = sum;
    }

    if (std.debug.runtime_safety) {
        for (out[0..out_features]) |x| {
            std.debug.assert(std.math.isFinite(x));
        }
    }
}

/// The Q6_K index map. The vector kernel of `linear_simd` places each weight by it.
pub const q6kPlaceOf = q6kPlace;

/// Batched Q6_K linear via the per-row fallback.
pub fn linearF32Q6KBatch(
    inputs: []const f32,
    weight: Tensor,
    outs: []f32,
    batch: usize,
    out_stride: usize,
) void {
    std.debug.assert(weight.dtype == .q6_k);

    linearBatchPerRow(linearF32Q6K, inputs, weight, outs, batch, out_stride);
}

/// Linear layer with Q2_0 weights, with `in / 64` blocks per output.
/// The float order is `sum += input[k] * value[k]` for k ascending, `value` as `dequantQ20`.
pub fn linearF32Q20(input: []const f32, weight: Tensor, out: []f32) void {
    std.debug.assert(weight.dtype == .q2_0);
    std.debug.assert(weight.n_dims == 2);

    const in_features: usize = @intCast(weight.shape[0]);
    const out_features: usize = @intCast(weight.shape[1]);
    std.debug.assert(input.len == in_features);
    std.debug.assert(out.len >= out_features);
    std.debug.assert(in_features % 64 == 0);

    const output_bytes = (in_features / 64) * 18;
    std.debug.assert(weight.data.len >= out_features * output_bytes);
    var j: usize = 0;
    while (j < out_features) : (j += 1) {
        out[j] = dotQ20(input, weight.data[j * output_bytes ..][0..output_bytes]);
    }

    if (std.debug.runtime_safety) {
        for (out[0..out_features]) |x| {
            std.debug.assert(std.math.isFinite(x));
        }
    }
}

/// Batched linear with Q2_0 weights. It walks the outputs of the weight once, and every batch row
/// against each, so each row is bit-identical to a `linearF32Q20` call.
pub fn linearF32Q20Batch(
    inputs: []const f32,
    weight: Tensor,
    outs: []f32,
    batch: usize,
    out_stride: usize,
) void {
    std.debug.assert(weight.dtype == .q2_0);
    std.debug.assert(weight.n_dims == 2);
    std.debug.assert(batch > 0);

    const in_features: usize = @intCast(weight.shape[0]);
    const out_features: usize = @intCast(weight.shape[1]);
    std.debug.assert(inputs.len == batch * in_features);
    std.debug.assert(out_stride >= out_features);
    std.debug.assert(outs.len >= (batch - 1) * out_stride + out_features);
    std.debug.assert(in_features % 64 == 0);

    const output_bytes = (in_features / 64) * 18;
    std.debug.assert(weight.data.len >= out_features * output_bytes);
    var j: usize = 0;
    while (j < out_features) : (j += 1) {
        const output = weight.data[j * output_bytes ..][0..output_bytes];
        var b: usize = 0;
        while (b < batch) : (b += 1) {
            const input = inputs[b * in_features ..][0..in_features];
            outs[b * out_stride + j] = dotQ20(input, output);
        }
    }

    if (std.debug.runtime_safety) {
        var b: usize = 0;
        while (b < batch) : (b += 1) {
            for (outs[b * out_stride ..][0..out_features]) |x| {
                std.debug.assert(std.math.isFinite(x));
            }
        }
    }
}

/// The scalar Q4_K, Q5_K, IQ2_XXS, and IQ4_NL linears of `quant_decode`. The SIMD backends take
/// the vector kernels of `linear_simd`.
pub const linearF32Q4K = quant_decode.linearF32Q4K;
pub const linearF32Q4KBatch = quant_decode.linearF32Q4KBatch;
pub const linearF32Q5K = quant_decode.linearF32Q5K;
pub const linearF32Q5KBatch = quant_decode.linearF32Q5KBatch;
pub const linearF32Iq2Xxs = quant_decode.linearF32Iq2Xxs;
pub const linearF32Iq2XxsBatch = quant_decode.linearF32Iq2XxsBatch;
pub const linearF32Iq4Nl = quant_decode.linearF32Iq4Nl;
pub const linearF32Iq4NlBatch = quant_decode.linearF32Iq4NlBatch;

// -- api: dequant and quant ---------------------------------------------------

pub const dequantQ4K = quant_decode.dequantQ4K;
pub const dequantQ5K = quant_decode.dequantQ5K;
pub const dequantIq2Xxs = quant_decode.dequantIq2Xxs;
pub const dequantIq4Nl = quant_decode.dequantIq4Nl;

/// Dequantize a Q8_0 buffer (`src.len % 34 == 0`) into f32 (`dst.len == (src.len/34)*32`).
pub fn dequantQ80(src: []const u8, dst: []f32) void {
    std.debug.assert(src.len % 34 == 0);

    const n_blocks = src.len / 34;
    std.debug.assert(dst.len == n_blocks * 32);
    var b: usize = 0;
    while (b < n_blocks) : (b += 1) {
        const block_off = b * 34;
        const scale_bits = std.mem.readInt(u16, src[block_off..][0..2], .little);
        const scale = f16BitsToF32(scale_bits);
        var i: usize = 0;
        while (i < 32) : (i += 1) {
            const v: i8 = @bitCast(src[block_off + 2 + i]);
            dst[b * 32 + i] = scale * @as(f32, @floatFromInt(v));
        }
    }

    if (std.debug.runtime_safety) {
        for (dst) |v| {
            std.debug.assert(std.math.isFinite(v));
        }
    }
}

pub fn f16BitsToF32(bits: u16) f32 {
    const half: f16 = @bitCast(bits);
    return @floatCast(half);
}

/// Dequantize a Q4_0 buffer (`src.len % 18 == 0`) into f32 (`dst.len == (src.len/18)*32`).
/// The nibble order matches `linearF32Q40`.
pub fn dequantQ40(src: []const u8, dst: []f32) void {
    std.debug.assert(src.len % 18 == 0);

    const n_blocks = src.len / 18;
    std.debug.assert(dst.len == n_blocks * 32);
    var b: usize = 0;
    while (b < n_blocks) : (b += 1) {
        const off = b * 18;
        const scale = f16BitsToF32(std.mem.readInt(u16, src[off..][0..2], .little));
        var i: usize = 0;
        while (i < 16) : (i += 1) {
            const byte = src[off + 2 + i];
            const lo: i32 = @as(i32, @intCast(byte & 0x0F)) - 8;
            const hi: i32 = @as(i32, @intCast(byte >> 4)) - 8;
            dst[b * 32 + i] = scale * @as(f32, @floatFromInt(lo));
            dst[b * 32 + 16 + i] = scale * @as(f32, @floatFromInt(hi));
        }
    }

    if (std.debug.runtime_safety) {
        for (dst) |v| {
            std.debug.assert(std.math.isFinite(v));
        }
    }
}

/// Dequantize a Q4_1 buffer (`src.len % 20 == 0`) into f32 (`dst.len == (src.len/20)*32`).
/// The nibble order matches `linearF32Q41`.
pub fn dequantQ41(src: []const u8, dst: []f32) void {
    std.debug.assert(src.len % 20 == 0);

    const n_blocks = src.len / 20;
    std.debug.assert(dst.len == n_blocks * 32);
    var b: usize = 0;
    while (b < n_blocks) : (b += 1) {
        const off = b * 20;
        const d = f16BitsToF32(std.mem.readInt(u16, src[off..][0..2], .little));
        const m = f16BitsToF32(std.mem.readInt(u16, src[off + 2 ..][0..2], .little));
        var i: usize = 0;
        while (i < 16) : (i += 1) {
            const byte = src[off + 4 + i];
            dst[b * 32 + i] = @as(f32, @floatFromInt(byte & 0x0F)) * d + m;
            dst[b * 32 + 16 + i] = @as(f32, @floatFromInt(byte >> 4)) * d + m;
        }
    }

    if (std.debug.runtime_safety) {
        for (dst) |v| {
            std.debug.assert(std.math.isFinite(v));
        }
    }
}

/// Dequantize a Q2_0 buffer (`src.len % 18 == 0`) into f32 (`dst.len == (src.len/18)*64`).
pub fn dequantQ20(src: []const u8, dst: []f32) void {
    std.debug.assert(src.len % 18 == 0);

    const n_blocks = src.len / 18;
    std.debug.assert(dst.len == n_blocks * 64);
    var b: usize = 0;
    while (b < n_blocks) : (b += 1) {
        const block = src[b * 18 ..][0..18];
        const d = f16BitsToF32(std.mem.readInt(u16, block[0..2], .little));
        var j: usize = 0;
        while (j < 64) : (j += 1) {
            dst[b * 64 + j] = q20Value(block, d, j);
        }
    }

    if (std.debug.runtime_safety) {
        for (dst) |v| {
            std.debug.assert(std.math.isFinite(v));
        }
    }
}

/// Quantize f32 to Q4_0 (`src.len % 32 == 0`, `dst.len == (src.len/32)*18`), as ggml
/// `quantize_row_q4_0_ref`: `d = max_signed_abs / -8`, value `clamp(floor(x / d + 8.5), 0, 15)`.
/// Load uses it only to requantize the Q6_K lm_head that QuantFactory ships, to keep GPU Q4_0.
pub fn quantizeQ40(src: []const f32, dst: []u8) void {
    std.debug.assert(src.len % 32 == 0);

    const n_blocks = src.len / 32;
    std.debug.assert(dst.len == n_blocks * 18);
    var b: usize = 0;
    while (b < n_blocks) : (b += 1) {
        const base = b * 32;
        var amax: f32 = 0;
        var maxv: f32 = 0;
        var i: usize = 0;
        while (i < 32) : (i += 1) {
            const v = src[base + i];
            if (@abs(v) > amax) {
                amax = @abs(v);
                maxv = v;
            }
        }

        const d: f32 = maxv / -8.0;
        const id: f32 = if (d != 0) 1.0 / d else 0.0;
        const off = b * 18;
        const d16: f16 = @floatCast(d);
        std.mem.writeInt(u16, dst[off..][0..2], @bitCast(d16), .little);
        var j: usize = 0;
        while (j < 16) : (j += 1) {
            const x0 = src[base + j] * id;
            const x1 = src[base + 16 + j] * id;
            const xi0: u8 = @intFromFloat(std.math.clamp(@floor(x0 + 8.5), 0.0, 15.0));
            const xi1: u8 = @intFromFloat(std.math.clamp(@floor(x1 + 8.5), 0.0, 15.0));
            dst[off + 2 + j] = xi0 | (xi1 << 4);
        }
    }
}

/// Dequantize a Q6_K buffer into f32 (`src.len % 210 == 0`, `dst.len == (src.len/210)*256`).
/// It decodes the GGUF `block_q6_K` layout in runs of 16 elements from the index map `q6kPlace`.
pub fn dequantQ6K(src: []const u8, dst: []f32) void {
    std.debug.assert(src.len % 210 == 0);

    const n_super = src.len / 210;
    std.debug.assert(dst.len == n_super * 256);
    var sb: usize = 0;
    while (sb < n_super) : (sb += 1) {
        const blk = src[sb * 210 ..][0..210];
        const ql = blk[0..128];
        const qh = blk[128..192];
        const scales = blk[192..208];
        const d = f16BitsToF32(std.mem.readInt(u16, blk[208..][0..2], .little));
        // Element `16 * run + i` sits at the place of element `16 * run` moved by `i` bytes in
        // `ql` and `qh`, with the same scale. So each run is one loop over contiguous bytes.
        for (0..16) |run| {
            const first = q6kPlace(16 * run);
            const ql_shift = @as(u3, first.ql_nibble) * 4;
            const s: f32 = @floatFromInt(@as(i8, @bitCast(scales[first.scale])));
            for (
                dst[sb * 256 + 16 * run ..][0..16],
                ql[first.ql_byte..][0..16],
                qh[first.qh_byte..][0..16],
            ) |*y, ql_byte, qh_byte| {
                const low: u8 = (ql_byte >> ql_shift) & 0x0F;
                const high: u8 = (qh_byte >> first.qh_shift) & 3;
                const q: f32 = @floatFromInt(@as(i32, low | (high << 4)) - 32);
                y.* = d * s * q;
            }
        }
    }

    if (std.debug.runtime_safety) {
        for (dst) |v| {
            std.debug.assert(std.math.isFinite(v));
        }
    }
}

// -- api: elementwise ---------------------------------------------------------

/// Look up `weight[token_id, :]` (length `dim`) into `dst`. A quantized table dequantizes.
/// `shape[0] = dim` and `shape[1] = vocab`.
pub fn embedLookup(weight: Tensor, token_id: u32, dim: usize, dst: []f32) void {
    // Check the shapes.
    std.debug.assert(weight.n_dims == 2);
    std.debug.assert(weight.shape[0] == dim);
    std.debug.assert(token_id < weight.shape[1]);
    std.debug.assert(dst.len >= dim);

    // Copy or dequantize the embedding of the token.
    switch (weight.dtype) {
        .f32 => {
            const view = std.mem.bytesAsSlice(f32, weight.data);
            const src_start = @as(usize, token_id) * dim;
            @memcpy(dst[0..dim], view[src_start..][0..dim]);
        },
        .q8_0 => {
            std.debug.assert(dim % 32 == 0);

            const embedding_bytes = (dim / 32) * 34;
            const embedding_start = @as(usize, token_id) * embedding_bytes;
            dequantQ80(weight.data[embedding_start..][0..embedding_bytes], dst[0..dim]);
        },
        .q4_0 => {
            std.debug.assert(dim % 32 == 0);

            const embedding_bytes = (dim / 32) * 18;
            const embedding_start = @as(usize, token_id) * embedding_bytes;
            dequantQ40(weight.data[embedding_start..][0..embedding_bytes], dst[0..dim]);
        },
        .q4_1 => {
            std.debug.assert(dim % 32 == 0);

            const embedding_bytes = (dim / 32) * 20;
            const embedding_start = @as(usize, token_id) * embedding_bytes;
            dequantQ41(weight.data[embedding_start..][0..embedding_bytes], dst[0..dim]);
        },
        .q2_0 => {
            std.debug.assert(dim % 64 == 0);

            const embedding_bytes = (dim / 64) * 18;
            const embedding_start = @as(usize, token_id) * embedding_bytes;
            dequantQ20(weight.data[embedding_start..][0..embedding_bytes], dst[0..dim]);
        },
        .q4_k => {
            const block = dtype.blockSize(.q4_k);
            std.debug.assert(dim % block == 0);

            const embedding_bytes = (dim / block) * dtype.bytesPerBlock(.q4_k);
            const embedding_start = @as(usize, token_id) * embedding_bytes;
            dequantQ4K(weight.data[embedding_start..][0..embedding_bytes], dst[0..dim]);
        },
        .iq4_nl => {
            const block = dtype.blockSize(.iq4_nl);
            std.debug.assert(dim % block == 0);

            const embedding_bytes = (dim / block) * dtype.bytesPerBlock(.iq4_nl);
            const embedding_start = @as(usize, token_id) * embedding_bytes;
            dequantIq4Nl(weight.data[embedding_start..][0..embedding_bytes], dst[0..dim]);
        },
        .bf16, .f16 => {
            const embedding_bytes = dim * dtype.bytesPerBlock(weight.dtype);
            const embedding_start = @as(usize, token_id) * embedding_bytes;
            const src = weight.data[embedding_start..][0..embedding_bytes];
            if (weight.dtype == .bf16) {
                widen.widenBf16(src, dst[0..dim]);
            } else {
                widen.widenF16(src, dst[0..dim]);
            }
        },
        else => unreachable, // `requireWeights` refuses any other dtype at runner init
    }

    // Check that the embedding is finite.
    if (std.debug.runtime_safety) {
        for (dst[0..dim]) |v| {
            std.debug.assert(std.math.isFinite(v));
        }
    }
}

/// y[i] = (x[i] / rms(x)) * w[i],  rms(x) = sqrt(mean(x^2) + eps)
pub fn rmsnorm(x: []const f32, w: []const f32, eps: f32, dst: []f32) void {
    std.debug.assert(x.len == w.len);
    std.debug.assert(dst.len >= x.len);

    var sum_sq: f32 = 0.0;
    for (x) |v| {
        sum_sq += v * v;
    }

    const inv_rms = 1.0 / @sqrt(sum_sq / @as(f32, @floatFromInt(x.len)) + eps);
    for (x, w, dst[0..x.len]) |v, wv, *d| {
        d.* = v * inv_rms * wv;
    }

    if (std.debug.runtime_safety) {
        for (dst[0..x.len]) |v| {
            std.debug.assert(std.math.isFinite(v));
        }
    }
}

/// dst[i] = silu(gate[i]) * up[i]
pub fn swiglu(gate: []const f32, up: []const f32, dst: []f32) void {
    std.debug.assert(gate.len == up.len);
    std.debug.assert(dst.len >= gate.len);

    for (gate, up, dst[0..gate.len]) |g, u, *d| {
        const e = std.math.exp(-g);
        d.* = (g / (1.0 + e)) * u;
    }

    if (std.debug.runtime_safety) {
        for (dst[0..gate.len]) |v| {
            std.debug.assert(std.math.isFinite(v));
        }
    }
}

/// out[i] *= sigmoid(gate[i]), the attention gate of the Qwen full-attention layers.
pub fn sigmoidGate(gate: []const f32, out: []f32) void {
    std.debug.assert(gate.len == out.len);

    for (out, gate) |*o, gv| {
        o.* *= 1.0 / (1.0 + @exp(-gv));
    }

    if (std.debug.runtime_safety) {
        for (out) |v| {
            std.debug.assert(std.math.isFinite(v));
        }
    }
}

/// dst[i] += x[i]
pub fn residualAdd(x: []const f32, dst: []f32) void {
    std.debug.assert(x.len <= dst.len);

    for (x, dst[0..x.len]) |v, *d| {
        d.* += v;
    }

    if (std.debug.runtime_safety) {
        for (dst[0..x.len]) |v| {
            std.debug.assert(std.math.isFinite(v));
        }
    }
}

// -- api: rope ----------------------------------------------------------------

/// In-place RoPE on one head_dim vector at position `pos`. Dims beyond `rope_dim` stay untouched.
/// `freq_factors` is null for classic RoPE.
pub fn ropeInplace(
    x: []f32,
    pos: u32,
    rope_dim: usize,
    freq_base: f32,
    style: RopeStyle,
    freq_factors: ?[]const f32,
) void {
    std.debug.assert(rope_dim <= x.len);
    std.debug.assert(rope_dim % 2 == 0);

    if (freq_factors) |ff| std.debug.assert(ff.len >= rope_dim / 2);

    const half = rope_dim / 2;
    const inv_dim_f: f32 = 1.0 / @as(f32, @floatFromInt(rope_dim));
    const pos_f: f32 = @floatFromInt(pos);
    var i: usize = 0;
    while (i < half) : (i += 1) {
        const exp_v = -2.0 * @as(f32, @floatFromInt(i)) * inv_dim_f;
        const theta = std.math.pow(f32, freq_base, exp_v);
        const ff_v: f32 = if (freq_factors) |ff| ff[i] else 1.0;
        const angle = pos_f * theta / ff_v;
        const cos_v = @cos(angle);
        const sin_v = @sin(angle);
        const ia: usize = if (style == .norm) 2 * i else i;
        const ib: usize = if (style == .norm) 2 * i + 1 else i + half;
        const a = x[ia];
        const b = x[ib];
        x[ia] = a * cos_v - b * sin_v;
        x[ib] = a * sin_v + b * cos_v;
    }

    if (std.debug.runtime_safety) {
        for (x[0..rope_dim]) |v| {
            std.debug.assert(std.math.isFinite(v));
        }
    }
}

/// Fill the base angle of each rotated pair, `freq_base^(-2i/D)` with `D = 2 * thetas.len`. Each
/// entry holds the value that `ropeInplace` computes for the same pair.
pub fn fillRopeThetas(thetas: []f32, freq_base: f32) void {
    std.debug.assert(thetas.len >= 1);

    const inv_dim_f: f32 = 1.0 / @as(f32, @floatFromInt(2 * thetas.len));
    for (thetas, 0..) |*t, i| {
        const exp_v = -2.0 * @as(f32, @floatFromInt(i)) * inv_dim_f;
        t.* = std.math.pow(f32, freq_base, exp_v);
    }

    if (std.debug.runtime_safety) {
        for (thetas) |t| {
            std.debug.assert(std.math.isFinite(t));
        }
    }
}

/// The RoPE of every head of `q` and `k` for one row at `pos`. It computes the cosine and the sine
/// of each pair once, because the angle does not depend on the head. Each element gets the
/// operations of `ropeInplace`.
pub fn ropeHeads(
    q: []f32,
    k: []f32,
    head_dim: usize,
    pos: u32,
    table: RopeTable,
    style: RopeStyle,
) void {
    // Check the arguments.
    const half = table.thetas.len;
    std.debug.assert(half >= 1);
    std.debug.assert(2 * half <= head_dim);
    std.debug.assert(q.len >= head_dim);
    std.debug.assert(q.len % head_dim == 0);
    std.debug.assert(k.len % head_dim == 0);

    if (table.factors) |ff| std.debug.assert(ff.len >= half);

    // A block of pairs shares its angles across heads, so the tables hold each angle once.
    var cos_tab: [rope_block_pairs]f32 = undefined;
    var sin_tab: [rope_block_pairs]f32 = undefined;
    const pos_f: f32 = @floatFromInt(pos);
    var lo: usize = 0;
    while (lo < half) : (lo += rope_block_pairs) {
        const n = @min(rope_block_pairs, half - lo);
        for (0..n) |j| {
            const ff_v: f32 = if (table.factors) |ff| ff[lo + j] else 1.0;
            const angle = pos_f * table.thetas[lo + j] / ff_v;
            cos_tab[j] = @cos(angle);
            sin_tab[j] = @sin(angle);
        }

        // Rotate the block in every head of q, then of k.
        for ([_][]f32{ q, k }) |xs| {
            var base: usize = 0;
            while (base < xs.len) : (base += head_dim) {
                const x = xs[base..][0..head_dim];
                for (cos_tab[0..n], sin_tab[0..n], lo..) |cos_v, sin_v, i| {
                    const ia: usize = if (style == .norm) 2 * i else i;
                    const ib: usize = if (style == .norm) 2 * i + 1 else i + half;
                    const a = x[ia];
                    const b = x[ib];
                    x[ia] = a * cos_v - b * sin_v;
                    x[ib] = a * sin_v + b * cos_v;
                }
            }
        }
    }

    if (std.debug.runtime_safety) {
        for ([_][]f32{ q, k }) |xs| {
            var base: usize = 0;
            while (base < xs.len) : (base += head_dim) {
                for (xs[base..][0 .. 2 * half]) |v| {
                    std.debug.assert(std.math.isFinite(v));
                }
            }
        }
    }
}

// -- api: attention -----------------------------------------------------------

pub const attentionPartTyped = attention_naive.attentionPartTyped;
pub const attentionMerge = attention_naive.attentionMerge;
pub const attentionRowTyped = attention_naive.attentionRowTyped;
pub const attentionRowWith = attention_naive.attentionRowWith;
pub const relBiasAttention = inkling.relBiasAttention;

// -- helpers ----------------------------------------------------------------

/// The index map of `Q6KPlace`. The narrow field types hold the range of each index.
fn q6kPlace(k: usize) Q6KPlace {
    std.debug.assert(k < 256);

    const h = k / 128;
    const c = k % 128 / 32;
    const l = k % 32;
    return .{
        .ql_byte = @intCast(64 * h + 32 * (c % 2) + l),
        .ql_nibble = @intCast(c / 2),
        .qh_byte = @intCast(32 * h + l),
        .qh_shift = @intCast(2 * c),
        .scale = @intCast(8 * h + 2 * c + l / 16),
    };
}

/// The value of weight `j` of one Q2_0 block with scale `d`. An f16 scale times an integer in
/// [-1, 2] is exact in f32, so the matvec and the dequant read the same bits.
fn q20Value(block: *const [18]u8, d: f32, j: usize) f32 {
    std.debug.assert(j < 64);

    const shift: u3 = @intCast(2 * (j % 4));
    const code: u2 = @truncate(block[2 + j / 4] >> shift);
    const level: i32 = @as(i32, code) - 1;
    std.debug.assert(level >= -1 and level <= 2);
    return d * @as(f32, @floatFromInt(level));
}

/// The dot of `input` with the Q2_0 weights of one output, `sum += input[k] * value[k]` for k
/// ascending.
fn dotQ20(input: []const f32, output: []const u8) f32 {
    std.debug.assert(output.len % 18 == 0);
    std.debug.assert(input.len == (output.len / 18) * 64);

    var sum: f32 = 0;
    var blk: usize = 0;
    while (blk < output.len / 18) : (blk += 1) {
        const block = output[blk * 18 ..][0..18];
        const d = f16BitsToF32(std.mem.readInt(u16, block[0..2], .little));
        var j: usize = 0;
        while (j < 64) : (j += 1) {
            sum += input[blk * 64 + j] * q20Value(block, d, j);
        }
    }

    return sum;
}

// -- tests ------------------------------------------------------------------

// Build a synthetic Q8_0 weight with scale 1.0. The i8 ramp varies per (output, element).
fn fillTestQ80(w_data: []u8, in_features: usize, out_features: usize) void {
    const output_bytes = (in_features / 32) * 34;
    for (0..out_features) |j| {
        const off = j * output_bytes;
        var blk: usize = 0;
        while (blk < in_features / 32) : (blk += 1) {
            const blk_off = off + blk * 34;
            std.mem.writeInt(u16, w_data[blk_off..][0..2], 0x3c00, .little);
            var i: usize = 0;
            while (i < 32) : (i += 1) {
                const v: i8 = @intCast(@as(i32, @intCast((j + blk * 32 + i) % 13)) - 6);
                w_data[blk_off + 2 + i] = @bitCast(v);
            }
        }
    }
}

test "dequant Q8_0 single block, scale 1.0" {
    // One block: scale = 1.0 (f16 bits = 0x3c00), values 0..31.
    var src: [34]u8 = undefined;
    std.mem.writeInt(u16, src[0..2], 0x3c00, .little);
    var i: usize = 0;
    while (i < 32) : (i += 1) {
        src[2 + i] = @intCast(i);
    }

    var dst: [32]f32 = undefined;
    dequantQ80(&src, &dst);
    for (0..32) |k| {
        try std.testing.expectEqual(@as(f32, @floatFromInt(k)), dst[k]);
    }
}

test "Q4_0 round-trip: integer ramp in [-8,7] is exact" {
    // maxabs = 8 (the -8) -> d = -8/-8 = 1.0, so every integer in [-8,7]
    // lands on a nibble boundary and round-trips exactly.
    var src: [32]f32 = undefined;
    for (0..32) |i| {
        src[i] = @as(f32, @floatFromInt(@as(i32, @intCast(i % 16)) - 8));
    }

    var packed_bytes: [18]u8 = undefined;
    quantizeQ40(&src, &packed_bytes);
    var dst: [32]f32 = undefined;
    dequantQ40(&packed_bytes, &dst);
    for (0..32) |k| {
        try std.testing.expectEqual(src[k], dst[k]);
    }
}

test "Q4_1 dequant: nibble*d + m, low/high nibble split" {
    // d = 1.0, m = 2.0. Byte 0 packs low nibble 3 (element 0) and high nibble 5
    // (element 16). The remaining nibbles are 0, decoding to m exactly.
    var src = [_]u8{0} ** 20;
    std.mem.writeInt(u16, src[0..2], 0x3c00, .little); // d = 1.0
    std.mem.writeInt(u16, src[2..4], 0x4000, .little); // m = 2.0
    src[4] = 0x53; // low nibble 3, high nibble 5
    var dst: [32]f32 = undefined;
    dequantQ41(&src, &dst);
    try std.testing.expectEqual(@as(f32, 5), dst[0]); // 3*1 + 2
    try std.testing.expectEqual(@as(f32, 7), dst[16]); // 5*1 + 2
    try std.testing.expectEqual(@as(f32, 2), dst[1]); // 0*1 + 2
    try std.testing.expectEqual(@as(f32, 2), dst[17]); // 0*1 + 2
}

test "linearF32Q41 matches dequantize-then-dot" {
    const gpa = std.testing.allocator;
    const in_features: usize = 64; // two blocks per output
    const out_features: usize = 3;
    const output_bytes = (in_features / 32) * 20;

    const w_data = try gpa.alignedAlloc(u8, .@"32", out_features * output_bytes);
    defer gpa.free(w_data);

    for (0..out_features) |j| {
        for (0..in_features / 32) |blk| {
            const off = j * output_bytes + blk * 20;
            std.mem.writeInt(u16, w_data[off..][0..2], 0x3800, .little); // d = 0.5
            std.mem.writeInt(u16, w_data[off + 2 ..][0..2], 0xbc00, .little); // m = -1.0
            for (0..16) |i| {
                const lo: u8 = @intCast((i + j + blk) % 16);
                const hi: u8 = @intCast((2 * i + j) % 16);
                w_data[off + 4 + i] = lo | (hi << 4);
            }
        }
    }

    const w: Tensor = .{
        .dtype = .q4_1,
        .n_dims = 2,
        .shape = .{ @intCast(in_features), @intCast(out_features), 0, 0 },
        .byte_stride = .{ @intCast(output_bytes), 0, 0, 0 },
        .data = w_data,
    };

    const input = try gpa.alloc(f32, in_features);
    defer gpa.free(input);

    for (input, 0..) |*x, i| {
        x.* = @sin(@as(f32, @floatFromInt(i)) * 0.1);
    }

    var got: [out_features]f32 = undefined;
    linearF32Q41(input, w, &got);

    var output_f32: [in_features]f32 = undefined;
    for (0..out_features) |j| {
        dequantQ41(w_data[j * output_bytes ..][0..output_bytes], &output_f32);
        var sum: f32 = 0;
        for (0..in_features) |i| {
            sum += input[i] * output_f32[i];
        }

        try std.testing.expectApproxEqAbs(sum, got[j], 1e-5);
    }
}

test "Q6_K dequant: bit assembly, -32 bias, and per-group scale" {
    // One superblock, d = 1.0. All zero except scales[0]=2 and the first
    // ql/qh bytes, so a handful of decoded values is predictable by hand.
    var src = [_]u8{0} ** 210;
    std.mem.writeInt(u16, src[208..210], 0x3c00, .little); // d = 1.0
    for (192..208) |i| {
        src[i] = 1; // scales all 1...
    }

    src[192] = 2; //              ...except scales[0] = 2
    src[0] = 0x05; // ql[0]: low nibble 5
    src[128] = 0x03; // qh[0]: low 2 bits = 3 -> high bits of element 0
    var dst: [256]f32 = undefined;
    dequantQ6K(&src, &dst);
    // element 0: n1 = 5 | (3<<4) = 53 -> q = 21. Scale group 0 (=2) -> 42.
    try std.testing.expectEqual(@as(f32, 42), dst[0]);
    // element 1: all-zero nibbles -> q = -32. Same scale group 0 (=2) -> -64.
    try std.testing.expectEqual(@as(f32, -64), dst[1]);
    // element 32 (n2 slot), 64 (n3 slot): zero nibbles, scale 1 -> -32.
    try std.testing.expectEqual(@as(f32, -32), dst[32]);
    try std.testing.expectEqual(@as(f32, -32), dst[64]);
    // second 128-element half is untouched -> -32.
    try std.testing.expectEqual(@as(f32, -32), dst[128]);
}

/// Superblocks 0 and 123457 of `output.weight` (Q6_K) of the Inkling-2-Mini IQ2_M file. The scale
/// d of block 0 is negative, and both blocks hold negative sub-block scales. The file gives the
/// Apache-2.0 license in its `general.license` key.
const q6k_fixture = [420]u8{
    0x81, 0xe7, 0xf6, 0x90, 0x43, 0x56, 0x16, 0x14, 0x2e, 0x7e, 0x98, 0x1f,
    0x33, 0x0a, 0xfc, 0x1c, 0x04, 0x20, 0x77, 0x30, 0xfd, 0xd1, 0x13, 0x05,
    0x97, 0x86, 0x0c, 0x53, 0x7e, 0xa9, 0x4b, 0xba, 0x00, 0xfe, 0x85, 0xfc,
    0x80, 0xa8, 0xd0, 0x67, 0x2f, 0x72, 0x06, 0x5f, 0xa9, 0x25, 0x96, 0x22,
    0xa3, 0x0e, 0x0f, 0x3b, 0x0e, 0xcb, 0x1d, 0xca, 0x07, 0x10, 0xda, 0x5e,
    0x55, 0xf1, 0xcd, 0xe3, 0x48, 0xea, 0x6d, 0xef, 0xcf, 0x62, 0xff, 0x73,
    0xed, 0x45, 0x18, 0xf4, 0x94, 0xe4, 0xe1, 0xa4, 0x0f, 0xaf, 0xc7, 0x17,
    0x31, 0x57, 0x8b, 0x5b, 0xfc, 0x57, 0xf8, 0xe0, 0x45, 0xc2, 0x75, 0xb7,
    0x22, 0x22, 0x73, 0xc8, 0x84, 0x68, 0x26, 0x4f, 0x4a, 0x1c, 0xbb, 0xf0,
    0xfd, 0x45, 0x3a, 0x6b, 0x31, 0x1e, 0x75, 0x0c, 0x55, 0x0d, 0xe4, 0x30,
    0x1d, 0xf0, 0x62, 0xa2, 0x13, 0xcb, 0x4d, 0x91, 0x12, 0x95, 0x51, 0x04,
    0xd9, 0x96, 0xb9, 0x67, 0x55, 0x6a, 0xdd, 0x85, 0x2b, 0xfd, 0x49, 0xed,
    0x8a, 0xae, 0x95, 0x90, 0x8f, 0x49, 0x2b, 0xb4, 0xbd, 0xd1, 0x59, 0x67,
    0x89, 0xa7, 0x76, 0x5b, 0x9a, 0xca, 0xaf, 0x29, 0x1b, 0x8b, 0x9b, 0xa4,
    0xc0, 0x2a, 0x8b, 0x11, 0xa6, 0x99, 0xa8, 0x89, 0x89, 0x5c, 0xb6, 0x31,
    0x6c, 0x7a, 0x5a, 0xa3, 0xf5, 0x19, 0x95, 0x5e, 0xea, 0x62, 0x68, 0xac,
    0x8f, 0xba, 0x50, 0x65, 0x97, 0x44, 0xd0, 0x80, 0x3b, 0xaf, 0x8b, 0x41,
    0x3c, 0x4c, 0xab, 0x51, 0x09, 0x81, 0xe7, 0xf0, 0xe3, 0x18, 0x54, 0x63,
    0xc6, 0xc7, 0x31, 0x6b, 0x41, 0x93, 0xb2, 0x85, 0xf6, 0x49, 0x85, 0x8f,
    0x7a, 0x15, 0x3a, 0x31, 0xa0, 0x89, 0x25, 0xe1, 0x04, 0x0f, 0x06, 0x40,
    0x52, 0x8d, 0x76, 0xf1, 0xf2, 0xaf, 0xac, 0x29, 0x70, 0x50, 0x7c, 0xe4,
    0x0d, 0x26, 0xf6, 0xc4, 0xd1, 0x15, 0x1e, 0x4f, 0xa0, 0x9c, 0x2b, 0x5f,
    0x63, 0x98, 0xe1, 0xb9, 0x07, 0x09, 0x2b, 0xc3, 0x57, 0x72, 0xff, 0x03,
    0x6d, 0x56, 0x35, 0xa3, 0xe5, 0xd9, 0x51, 0x12, 0xbf, 0xb1, 0x7a, 0xa9,
    0xe6, 0x0b, 0x7e, 0xeb, 0x63, 0x45, 0xaf, 0x28, 0xea, 0xde, 0x7d, 0x8c,
    0x70, 0x17, 0x5b, 0xfd, 0x1b, 0x54, 0x3a, 0x00, 0x76, 0x19, 0x4f, 0xe8,
    0x6c, 0x40, 0xe7, 0xe7, 0x08, 0x5a, 0xe8, 0x0a, 0x69, 0xc7, 0xef, 0xa5,
    0x80, 0x60, 0x1d, 0x8d, 0xfb, 0x4e, 0xda, 0x42, 0xcf, 0x46, 0xaa, 0xfc,
    0xc2, 0x44, 0x88, 0x6b, 0x7b, 0x86, 0x92, 0x97, 0x45, 0xa2, 0x56, 0x69,
    0x24, 0xb5, 0x73, 0x65, 0x8e, 0xf5, 0xa6, 0x66, 0x51, 0x6a, 0xa5, 0xa6,
    0xd5, 0x5c, 0x6a, 0x24, 0x16, 0xa5, 0x85, 0x66, 0xea, 0xa5, 0x51, 0xa1,
    0xd6, 0x29, 0x9f, 0x20, 0x92, 0xae, 0x54, 0x45, 0x95, 0x9f, 0x5b, 0xf7,
    0x5d, 0x32, 0x05, 0x48, 0x27, 0x90, 0x05, 0x6e, 0x35, 0x9a, 0x63, 0xbe,
    0x5c, 0x68, 0xb6, 0x69, 0x48, 0x8b, 0x4b, 0x57, 0xa7, 0x80, 0x37, 0xaf,
    0x8c, 0xa0, 0xc8, 0x3b, 0xc8, 0xc3, 0x4c, 0xba, 0x41, 0x4b, 0x20, 0x01,
};

/// The f32 bits of the decode of `q6k_fixture`. A second decode in the two-half loop form gave
/// them once, outside this test. A value is d times a scale times a code. It holds at most 23
/// significant bits, so it is exact in f32 in any order of the two products.
const q6k_fixture_bits = [512]u32{
    0x3ae9f200, 0xbc839820, 0xbc923740, 0xbd69f200, 0xbcbe14a0, 0x3c2f7580, 0xbc923740, 0x3d123740,
    0xbb69f200, 0x3cccb3c0, 0xbc69f200, 0xbae9f200, 0x3d0ae7b0, 0xbc2f7580, 0xbbe9f200, 0xbbe9f200,
    0x3b90ec00, 0x00000000, 0xbc230980, 0xbd10ec00, 0x3d0355e0, 0xbc87dd40, 0x3cac1840, 0xbcf48e40,
    0xbc230980, 0xbc352700, 0xbb90ec00, 0x3cac1840, 0xbb10ec00, 0x3ce270c0, 0x3c474480, 0x3ceb7f80,
    0x3d25a000, 0x3b25a000, 0x3d0bbf00, 0x3ba5a000, 0x80000000, 0x3c25a000, 0x80000000, 0x3c3a5400,
    0x3aa5a000, 0xbb25a000, 0xbce3bc00, 0x3aa5a000, 0xbc3a5400, 0xbcd96200, 0xbbf87000, 0xbcba5400,
    0xbb9cd380, 0xbd440860, 0x3ad11a00, 0x3d093910, 0xbd440860, 0xbc8fc1e0, 0xbca9e520, 0x3c1cd380,
    0xbd164ab0, 0x3d511a00, 0xbc82b040, 0x3b511a00, 0xbc02b040, 0x3cc40860, 0x3b9cd380, 0xbb9cd380,
    0xbc596200, 0xbb596200, 0xbad96200, 0xbd1c3e70, 0xbca30980, 0xbc957360, 0x3ce6f820, 0x3ad96200,
    0xbcbe35c0, 0x3c3e35c0, 0xbc3e35c0, 0xbd5296f0, 0x3ba30980, 0x3cd96200, 0xbce6f820, 0x3ad96200,
    0x3d0cc800, 0xbb0cc800, 0x3c1e6100, 0x3c64c500, 0x3c959480, 0x3ca72d80, 0xba8cc800, 0xbc8cc800,
    0xbcdbf880, 0x3c0cc800, 0x3c8cc800, 0xbbaffa00, 0x3cdbf880, 0xbc2ffa00, 0xbcaffa00, 0x3baffa00,
    0xbcc6c000, 0x3c3a5400, 0xbbc6c000, 0xbc532c00, 0x3c951000, 0x3bf87000, 0x3c217c00, 0xbbf87000,
    0xbc2de800, 0xbbdf9800, 0x3c46c000, 0x3b787000, 0xbc88a400, 0x3c5f9800, 0xbbade800, 0x3c5f9800,
    0x3ca5a000, 0x00000000, 0x00000000, 0x3bc6c000, 0x00000000, 0xbc048000, 0xbd805c00, 0x3cc6c000,
    0x00000000, 0x3d0cc800, 0xbbc6c000, 0xbcb63000, 0x3c25a000, 0x3cf87000, 0xbc048000, 0xbb848000,
    0xbbf44c00, 0xbc18af80, 0xbcdd64e0, 0x3a744c00, 0xbceca9a0, 0xbc896ac0, 0xbceca9a0, 0x3cdd64e0,
    0x3c910d20, 0xbb98af80, 0xbcb73900, 0x3c373900, 0xbb744c00, 0x3c373900, 0x3ceca9a0, 0x3c373900,
    0xbaa7b200, 0xbcb22d20, 0x3c12bbc0, 0xbc3ca840, 0xbd227470, 0x3c12bbc0, 0x3c6694c0, 0x3d0d7e30,
    0xbba7b200, 0xbc3ca840, 0xbc27b200, 0x00000000, 0x3bd19e80, 0x3b27b200, 0xbd0d7e30, 0xbd030310,
    0x3b723a00, 0x3b723a00, 0x3d0fd270, 0x3c723a00, 0x3bf23a00, 0x3c723a00, 0x3c35ab80, 0xbaf23a00,
    0xbd2687e0, 0x3cb5ab80, 0x3ca687e0, 0xbd723a00, 0xbbb5ab80, 0x3c176440, 0x3c976440, 0x3ca687e0,
    0xba869200, 0xbcfc51c0, 0x3c3908c0, 0x3ca83680, 0xbcb09fa0, 0xbc5aad40, 0xbb869200, 0x3d069200,
    0x3b49db00, 0x80000000, 0x3c6b7f80, 0xbc976440, 0xbb49db00, 0x3cb09fa0, 0xbc5aad40, 0xbc8efb20,
    0x3c3a5400, 0x3c8bbf00, 0xbbba5400, 0xbc596200, 0x3b787000, 0x3cc9db00, 0x3a787000, 0xbbd96200,
    0x3c8bbf00, 0xbb787000, 0x3cf0ac80, 0x3a787000, 0xbc0bbf00, 0x3af87000, 0xbc596200, 0x3caacd00,
    0x3d1d5800, 0x3bec0400, 0xbd09ad00, 0xbca72d80, 0xbb6c0400, 0xbcce8380, 0x3c1d5800, 0xbbc4ae00,
    0xbd186d40, 0x3c585900, 0x3a9d5800, 0x3b1d5800, 0xbb9d5800, 0xbc6c0400, 0xbc09ad00, 0xbc585900,
    0x3b2ffa00, 0x3cc5f940, 0x3c19fac0, 0xbcdbf880, 0xbd03fb80, 0x3c03fb80, 0x3b2ffa00, 0x3baffa00,
    0x3cdbf880, 0xbd2a7a30, 0x3c71f7c0, 0xbcbaf9a0, 0x3ca4fa60, 0x3baffa00, 0x3b83fb80, 0x3c03fb80,
    0xbb7b8b00, 0x3c9d36e0, 0xbc12bbc0, 0x3d27b200, 0x3c6694c0, 0x3ca7b200, 0x3b27b200, 0xbb7b8b00,
    0xbcb22d20, 0x3cb22d20, 0xbbfb8b00, 0x3bfb8b00, 0xbcb22d20, 0x3ba7b200, 0x3c7b8b00, 0xbc3ca840,
    0xbd03d600, 0x3ca8c000, 0x3cc86400, 0x3c28c000, 0x3ba8c000, 0x3cc86400, 0xbc52f000, 0x3c13a800,
    0x3aa8c000, 0xbbd2f000, 0xbd237a00, 0xbc891c00, 0x3cbdd800, 0xbc680800, 0x3bfd2000, 0xbc13a800,
    0x3bf4b000, 0x3cb78400, 0xbc12d000, 0x3bf4b000, 0xbc12d000, 0x3ac3c000, 0xbcc3c000, 0xbd0cb200,
    0x3bf4b000, 0xbd3da200, 0x3bc3c000, 0xbac3c000, 0xbc74b000, 0x00000000, 0x3b43c000, 0xbb92d000,
    0xbc163000, 0xbac84000, 0xbb484000, 0x3ac84000, 0x3cfa5000, 0x3c2f3800, 0x3cc84000, 0x3d484000,
    0x3bc84000, 0xbbc84000, 0x3b963000, 0x3c7a5000, 0x3d22b400, 0x3c963000, 0xbcd4c400, 0x3c89ac00,
    0x3b900000, 0x3b100000, 0x3d900000, 0xbcd80000, 0x3c340000, 0x3b100000, 0x3cea0000, 0xbd580000,
    0xbb100000, 0x3c7c0000, 0x3ca20000, 0x3c7c0000, 0x3c340000, 0x3cea0000, 0xbc7c0000, 0x3cfc0000,
    0xbc8b3800, 0x3c680800, 0x3ce80800, 0xbcefc400, 0xbc2a2800, 0xbc1ab000, 0xbc9ab000, 0x3c39a000,
    0xbc491800, 0x3bb9a000, 0x3b778000, 0x3cc15c00, 0x3cd0d400, 0x3bf78000, 0xbc837c00, 0x3c9ab000,
    0xbc364000, 0xbc364000, 0x3c4d0800, 0xbab64000, 0xbb88b000, 0xbb88b000, 0x3c08b000, 0x3c364000,
    0xbb364000, 0xbc9f7800, 0x3cb64000, 0x80000000, 0x3d364000, 0xbbb64000, 0xbbe3d000, 0xbc364000,
    0xbc646000, 0x3b028000, 0x3b028000, 0xbca32000, 0xbca32000, 0xbb828000, 0x3c92d000, 0xbc232000,
    0x3c92d000, 0x3b828000, 0x3d828000, 0xbb828000, 0x3b028000, 0x3c028000, 0xbcd41000, 0xbd0aa800,
    0xbad80000, 0x3ca20000, 0x3c220000, 0x3c3d0000, 0xbb580000, 0xbc070000, 0xbd148000, 0x3c3d0000,
    0x3b580000, 0x3d0dc000, 0x3d580000, 0x80000000, 0xbb580000, 0x3bd80000, 0xbd0dc000, 0xbc3d0000,
    0x3a7c0000, 0x3c4cc000, 0xbc4cc000, 0x3c1d8000, 0xbca56000, 0x3ce46000, 0xbb9d8000, 0xbc0dc000,
    0x3cf42000, 0x3c5c8000, 0x3a7c0000, 0xbc85e000, 0xbcccc000, 0xbcc4e000, 0x3c1d8000, 0xbc2d4000,
    0xbb04c000, 0xbcae3c00, 0x3c9da400, 0xbce00400, 0xba84c000, 0x3c04c000, 0xbbc72000, 0x3c685000,
    0x3cf09c00, 0x3c472000, 0xbd04c000, 0xbccf6c00, 0x3c368800, 0xbb472000, 0xbcae3c00, 0x3ca5f000,
    0x3cad4000, 0x3cfc0000, 0x3c1d8000, 0xbc0dc000, 0xbcf42000, 0x3cbd0000, 0x3c9d8000, 0xbc7c0000,
    0x3c0dc000, 0x3c0dc000, 0x3bfc0000, 0xbcccc000, 0xbbfc0000, 0x3bbd0000, 0xbcc4e000, 0x3cc4e000,
    0x3a894000, 0xbbab9000, 0x3c894000, 0x3d094000, 0x3b4de000, 0xbcf8c400, 0x3bab9000, 0xbc703000,
    0x3cbcb800, 0xbc9a6800, 0xbd04f600, 0xbbcde000, 0x3bcde000, 0xbc4de000, 0xbb094000, 0xbb894000,
    0xbaab0000, 0x00000000, 0xbc55c000, 0x3bd5c000, 0xbc8af000, 0x3c55c000, 0xbb2b0000, 0x3c8af000,
    0xbc6b2000, 0xbd25a800, 0xbbd5c000, 0xbbd5c000, 0xbc406000, 0x3d0af000, 0xbb2b0000, 0x3cab0000,
    0x3cf61800, 0x3cb13000, 0xbbec4000, 0x3c6c4000, 0x3cd89000, 0xbb1d8000, 0xbd13a800, 0x3b6c4000,
    0xbc09d000, 0xbcec4000, 0x3c313000, 0xba9d8000, 0xbcceb800, 0xbc93a800, 0x3d189400, 0x3d04e400,
    0xbc6da800, 0x00000000, 0x3cd23c00, 0xbd0dae00, 0x3b924000, 0xbca48800, 0x3bdb6000, 0x3b924000,
    0xbb124000, 0xbb124000, 0x00000000, 0x3bb6d000, 0xbb124000, 0x3c924000, 0xbc36d000, 0xbcb6d000,
    0xbcbdd800, 0xbbfd2000, 0xbcfd2000, 0x3bfd2000, 0xbd237a00, 0xbc28c000, 0xbcb34c00, 0x3ba8c000,
    0xbb7d2000, 0x3ba8c000, 0xbba8c000, 0xbc7d2000, 0x3c52f000, 0xbaa8c000, 0xbba8c000, 0x3ba8c000,
};

test "Q6_K dequant of real blocks gives the stored bits of each element" {
    var got: [512]f32 = undefined;
    dequantQ6K(&q6k_fixture, &got);
    for (q6k_fixture_bits, got) |want, g| {
        try std.testing.expectEqual(want, @as(u32, @bitCast(g)));
    }
}

test "Q6_K index map: each low nibble and each pair of high bits has one element" {
    var ql_seen = [_]bool{false} ** 256;
    var qh_seen = [_]bool{false} ** 256;
    var scale_count = [_]u32{0} ** 16;
    for (0..256) |k| {
        const place = q6kPlace(k);
        const ql_slot = @as(usize, place.ql_byte) * 2 + place.ql_nibble;
        const qh_slot = @as(usize, place.qh_byte) * 4 + place.qh_shift / 2;
        try std.testing.expect(place.qh_shift % 2 == 0);
        try std.testing.expect(!ql_seen[ql_slot]);
        try std.testing.expect(!qh_seen[qh_slot]);
        ql_seen[ql_slot] = true;
        qh_seen[qh_slot] = true;
        scale_count[place.scale] += 1;
    }

    for (scale_count) |count| {
        try std.testing.expectEqual(@as(u32, 16), count);
    }
}

test "Q6_K index map: a run of 16 elements moves by one byte at one shift and one scale" {
    for (0..256) |k| {
        const place = q6kPlace(k);
        const first = q6kPlace(k - k % 16);
        try std.testing.expectEqual(@as(usize, first.ql_byte) + k % 16, place.ql_byte);
        try std.testing.expectEqual(@as(usize, first.qh_byte) + k % 16, place.qh_byte);
        try std.testing.expectEqual(first.ql_nibble, place.ql_nibble);
        try std.testing.expectEqual(first.qh_shift, place.qh_shift);
        try std.testing.expectEqual(first.scale, place.scale);
    }
}

test "linearF32Q6K matches dequantize-then-dot" {
    const gpa = std.testing.allocator;
    const in_features: usize = 256; // one superblock per output
    const out_features: usize = 3;
    const output_bytes = (in_features / 256) * 210;

    const w_data = try gpa.alignedAlloc(u8, .@"32", out_features * output_bytes);
    defer gpa.free(w_data);

    for (0..out_features) |j| {
        const off = j * output_bytes;
        for (0..210) |b| {
            w_data[off + b] = @intCast((b * 7 + j * 13) % 251);
        }

        std.mem.writeInt(u16, w_data[off + 208 ..][0..2], 0x3000, .little); // d = 0.125
    }

    const w: Tensor = .{
        .dtype = .q6_k,
        .n_dims = 2,
        .shape = .{ @intCast(in_features), @intCast(out_features), 0, 0 },
        .byte_stride = .{ @intCast(output_bytes), 0, 0, 0 },
        .data = w_data,
    };

    const input = try gpa.alloc(f32, in_features);
    defer gpa.free(input);

    for (input, 0..) |*x, i| {
        x.* = @sin(@as(f32, @floatFromInt(i)) * 0.03);
    }

    var got: [out_features]f32 = undefined;
    linearF32Q6K(input, w, &got);

    var output_f32: [in_features]f32 = undefined;
    for (0..out_features) |j| {
        dequantQ6K(w_data[j * output_bytes ..][0..output_bytes], &output_f32);
        var sum: f32 = 0;
        for (0..in_features) |i| {
            sum += input[i] * output_f32[i];
        }

        try std.testing.expectApproxEqAbs(sum, got[j], 1e-4);
    }
}

test "rmsnorm: identity weight, zero eps recovers unit-norm scaling" {
    const x = [_]f32{ 1, 2, 3, 4 };
    const w = [_]f32{ 1, 1, 1, 1 };
    var out: [4]f32 = undefined;
    rmsnorm(&x, &w, 0.0, &out);
    // mean(x^2) = (1+4+9+16)/4 = 7.5. rms = sqrt(7.5)
    const rms = @sqrt(@as(f32, 7.5));
    try std.testing.expectApproxEqAbs(@as(f32, 1.0) / rms, out[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0) / rms, out[1], 1e-6);
}

test "swiglu carries silu: silu(0) = 0 and silu(1) ~ 0.7311" {
    const gate = [_]f32{ 0.0, 1.0 };
    const up = [_]f32{ 1.0, 1.0 };
    var dst: [2]f32 = undefined;
    swiglu(&gate, &up, &dst);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), dst[0], 1e-7);
    try std.testing.expectApproxEqAbs(@as(f32, 0.7310586), dst[1], 1e-5);
}

test "rope pos=0 is identity" {
    var x = [_]f32{ 1, 2, 3, 4 };
    const orig = x;
    ropeInplace(&x, 0, 4, 10000.0, .neox, null);
    for (x, orig) |a, b| {
        try std.testing.expectApproxEqAbs(b, a, 1e-6);
    }

    ropeInplace(&x, 0, 4, 10000.0, .norm, null);
    for (x, orig) |a, b| {
        try std.testing.expectApproxEqAbs(b, a, 1e-6);
    }
}

test "rope styles rotate the documented pairs" {
    // At pos=1 and rope_dim=4, pair 0 turns by 1.0. A one-hot input shows which lane moves.
    // The norm pairs are (x0,x1) and (x2,x3). The neox pairs are (x0,x2) and (x1,x3).
    var x_norm = [_]f32{ 1, 0, 0, 0 };
    ropeInplace(&x_norm, 1, 4, 10000.0, .norm, null);
    try std.testing.expectApproxEqAbs(@cos(@as(f32, 1.0)), x_norm[0], 1e-6);
    try std.testing.expectApproxEqAbs(@sin(@as(f32, 1.0)), x_norm[1], 1e-6);
    try std.testing.expectEqual(@as(f32, 0), x_norm[2]);

    var x_neox = [_]f32{ 1, 0, 0, 0 };
    ropeInplace(&x_neox, 1, 4, 10000.0, .neox, null);
    try std.testing.expectApproxEqAbs(@cos(@as(f32, 1.0)), x_neox[0], 1e-6);
    try std.testing.expectEqual(@as(f32, 0), x_neox[1]);
    try std.testing.expectApproxEqAbs(@sin(@as(f32, 1.0)), x_neox[2], 1e-6);
}

test "rope freq_factors divide the rotation angle" {
    // factor 2 on pair 0 halves the angle: cos/sin(0.5) instead of (1.0).
    var x = [_]f32{ 1, 0, 0, 0 };
    const ff = [_]f32{ 2.0, 1.0 };
    ropeInplace(&x, 1, 4, 10000.0, .norm, &ff);
    try std.testing.expectApproxEqAbs(@cos(@as(f32, 0.5)), x[0], 1e-6);
    try std.testing.expectApproxEqAbs(@sin(@as(f32, 0.5)), x[1], 1e-6);
}

/// One case of `expectRopeHeadsMatch`. The check rotates seeded random heads with `ropeHeads` and
/// with `ropeInplace` per head, then compares bits.
const RopeCase = struct {
    head_dim: usize,
    n_q: usize,
    n_k: usize,
    pos: u32,
    table: RopeTable,
    freq_base: f32,
    style: RopeStyle,
};

fn expectRopeHeadsMatch(rc: RopeCase, rng: std.Random) !void {
    const head_dim = rc.head_dim;
    const n_q = rc.n_q;
    const n_k = rc.n_k;
    const pos = rc.pos;
    const table = rc.table;
    const freq_base = rc.freq_base;
    const style = rc.style;
    var q: [9 * 256]f32 = undefined;
    var k: [3 * 256]f32 = undefined;
    var q_ref: [9 * 256]f32 = undefined;
    var k_ref: [3 * 256]f32 = undefined;
    for (q[0 .. n_q * head_dim]) |*v| {
        v.* = rng.float(f32) * 4.0 - 2.0;
    }

    for (k[0 .. n_k * head_dim]) |*v| {
        v.* = rng.float(f32) * 4.0 - 2.0;
    }

    @memcpy(q_ref[0 .. n_q * head_dim], q[0 .. n_q * head_dim]);
    @memcpy(k_ref[0 .. n_k * head_dim], k[0 .. n_k * head_dim]);
    const rope_dim = 2 * table.thetas.len;
    for (0..n_q) |h| {
        const x = q_ref[h * head_dim ..][0..head_dim];
        ropeInplace(x, pos, rope_dim, freq_base, style, table.factors);
    }

    for (0..n_k) |h| {
        const x = k_ref[h * head_dim ..][0..head_dim];
        ropeInplace(x, pos, rope_dim, freq_base, style, table.factors);
    }

    ropeHeads(q[0 .. n_q * head_dim], k[0 .. n_k * head_dim], head_dim, pos, table, style);
    for (q[0 .. n_q * head_dim], q_ref[0 .. n_q * head_dim]) |a, b| {
        try std.testing.expectEqual(@as(u32, @bitCast(b)), @as(u32, @bitCast(a)));
    }

    for (k[0 .. n_k * head_dim], k_ref[0 .. n_k * head_dim]) |a, b| {
        try std.testing.expectEqual(@as(u32, @bitCast(b)), @as(u32, @bitCast(a)));
    }
}

test "ropeHeads is bit-identical to ropeInplace per head" {
    const Case = struct { head_dim: usize, rope_dim: usize, n_q: usize, n_k: usize };
    const cases = [_]Case{
        .{ .head_dim = 64, .rope_dim = 64, .n_q = 9, .n_k = 3 },
        .{ .head_dim = 256, .rope_dim = 64, .n_q = 8, .n_k = 2 },
        .{ .head_dim = 640, .rope_dim = 576, .n_q = 2, .n_k = 1 },
    };
    const positions = [_]u32{ 0, 1, 37, 8191, 100000 };
    const bases = [_]f32{ 10000.0, 1000000.0 };
    var prng = std.Random.DefaultPrng.init(0x5eed);
    const widest_rope_pairs = 288;
    var thetas: [widest_rope_pairs]f32 = undefined;
    var factors: [widest_rope_pairs]f32 = undefined;
    for (&factors, 0..) |*f, i| {
        f.* = 1.0 + @as(f32, @floatFromInt(i)) / 7.0;
    }

    for (cases) |cs| {
        const pairs = cs.rope_dim / 2;
        for (bases) |base| {
            fillRopeThetas(thetas[0..pairs], base);
            for ([_]?[]const f32{ null, factors[0..pairs] }) |ff| {
                const table: RopeTable = .{ .thetas = thetas[0..pairs], .factors = ff };
                for ([_]RopeStyle{ .norm, .neox }) |style| {
                    for (positions) |pos| {
                        try expectRopeHeadsMatch(.{
                            .head_dim = cs.head_dim,
                            .n_q = cs.n_q,
                            .n_k = cs.n_k,
                            .pos = pos,
                            .table = table,
                            .freq_base = base,
                            .style = style,
                        }, prng.random());
                    }
                }
            }
        }
    }
}

test "linearF32Batch is bit-identical to per-row linearF32 (strided outs)" {
    const gpa = std.testing.allocator;
    const in_features: usize = 64;
    const out_features: usize = 7;
    const batch: usize = 3;
    const out_stride: usize = 9; // > out_features: exercise the stride path

    const inputs = try gpa.alloc(f32, batch * in_features);
    defer gpa.free(inputs);

    const w_data = try gpa.alignedAlloc(u8, .@"32", in_features * out_features * @sizeOf(f32));
    defer gpa.free(w_data);

    const outs_batch = try gpa.alloc(f32, (batch - 1) * out_stride + out_features);
    defer gpa.free(outs_batch);

    const out_single = try gpa.alloc(f32, out_features);
    defer gpa.free(out_single);

    for (inputs, 0..) |*x, i| {
        x.* = @sin(@as(f32, @floatFromInt(i)) * 0.05);
    }

    const w_f32: []f32 = @alignCast(std.mem.bytesAsSlice(f32, w_data));
    for (w_f32, 0..) |*x, i| {
        x.* = @cos(@as(f32, @floatFromInt(i)) * 0.003);
    }

    const w: Tensor = .{
        .dtype = .f32,
        .n_dims = 2,
        .shape = .{ @intCast(in_features), @intCast(out_features), 0, 0 },
        .byte_stride = .{ @intCast(in_features * @sizeOf(f32)), 4, 0, 0 },
        .data = w_data,
    };

    linearF32Batch(inputs, w, outs_batch, batch, out_stride);
    for (0..batch) |b| {
        linearF32(inputs[b * in_features ..][0..in_features], w, out_single);
        for (out_single, outs_batch[b * out_stride ..][0..out_features]) |s, g| {
            try std.testing.expectEqual(@as(u32, @bitCast(s)), @as(u32, @bitCast(g)));
        }
    }
}

test "linearF32Q80Batch is bit-identical to per-row linearF32Q80 (strided outs)" {
    const gpa = std.testing.allocator;
    const in_features: usize = 96;
    const out_features: usize = 11;
    const batch: usize = 4;
    const out_stride: usize = 13;
    const output_bytes = (in_features / 32) * 34;

    const inputs = try gpa.alloc(f32, batch * in_features);
    defer gpa.free(inputs);

    const w_data = try gpa.alignedAlloc(u8, .@"32", out_features * output_bytes);
    defer gpa.free(w_data);

    const outs_batch = try gpa.alloc(f32, (batch - 1) * out_stride + out_features);
    defer gpa.free(outs_batch);

    const out_single = try gpa.alloc(f32, out_features);
    defer gpa.free(out_single);

    for (inputs, 0..) |*x, i| {
        x.* = @sin(@as(f32, @floatFromInt(i)) * 0.05);
    }

    fillTestQ80(w_data, in_features, out_features);
    const w: Tensor = .{
        .dtype = .q8_0,
        .n_dims = 2,
        .shape = .{ @intCast(in_features), @intCast(out_features), 0, 0 },
        .byte_stride = .{ @intCast(output_bytes), 0, 0, 0 },
        .data = w_data,
    };

    linearF32Q80Batch(inputs, w, outs_batch, batch, out_stride);
    for (0..batch) |b| {
        linearF32Q80(inputs[b * in_features ..][0..in_features], w, out_single);
        for (out_single, outs_batch[b * out_stride ..][0..out_features]) |s, g| {
            try std.testing.expectEqual(@as(u32, @bitCast(s)), @as(u32, @bitCast(g)));
        }
    }
}

/// Four blocks of `output.weight` of a ternary Q2_0 file: the first 72 bytes of its data, at
/// offset 0 of the tensor table. The pairs (0, 1) and (2, 3) share a scale, as the g128 groups of
/// that file do.
const q20_fixture = [72]u8{
    0x5c, 0x24, 0xa0, 0x80, 0x25, 0xaa, 0x06, 0x0a, 0x94, 0x16, 0x49, 0x65, 0xa8, 0x51, 0xaa, 0x20,
    0x40, 0x50, 0x5c, 0x24, 0x4a, 0x60, 0x59, 0x24, 0x12, 0x80, 0x86, 0xa9, 0x50, 0x41, 0x99, 0x46,
    0x64, 0x49, 0x62, 0x49, 0x4b, 0x24, 0x11, 0xa2, 0x00, 0x10, 0x65, 0xa0, 0x82, 0x42, 0x66, 0x00,
    0x09, 0x96, 0x68, 0x55, 0x60, 0x84, 0x4b, 0x24, 0x84, 0x64, 0x24, 0x94, 0x10, 0x25, 0x51, 0x08,
    0x54, 0x98, 0x4a, 0x0a, 0x62, 0x86, 0x09, 0x05,
};

test "Q2_0 dequant of real blocks matches the reference decode" {
    // The reference decode loop gave these codes and scales from the same bytes, outside this
    // test: code `(qs[j / 4] >> 2 * (j % 4)) & 3`, value `(code - 1) * d`. The f16 scale 0x245c is
    // 0.01702880859375, and 0x244b is 0.0167694091796875. Each value is exact in f32, so the check
    // is bitwise.
    const scale_a: f32 = 0.01702880859375;
    const scale_b: f32 = 0.0167694091796875;
    const scales = [4]f32{ scale_a, scale_a, scale_b, scale_b };
    const codes = [4]*const [64]u8{
        "0022000211202222210022000112211012011121022210112222002000010011",
        "2201002112110120201000022102122200111001121221010121120120211201",
        "1010202200000010112100222002200121210000120021120221111100210102",
        "0102012101200112001011201011020001110212220122002021210212001100",
    };
    var want: [256]f32 = undefined;
    for (0..4) |b| {
        for (0..64) |j| {
            const level: f32 = @floatFromInt(@as(i32, codes[b][j] - '0') - 1);
            want[b * 64 + j] = level * scales[b];
        }
    }

    var got: [256]f32 = undefined;
    dequantQ20(&q20_fixture, &got);
    for (want, got) |w, g| {
        try std.testing.expectEqual(@as(u32, @bitCast(w)), @as(u32, @bitCast(g)));
    }

    // The embedding lookup of a 128-wide table of two tokens reads the same values.
    const table: Tensor = .{
        .dtype = .q2_0,
        .n_dims = 2,
        .shape = .{ 128, 2, 0, 0 },
        .byte_stride = .{ 36, 0, 0, 0 },
        .data = &q20_fixture,
    };
    var embedding: [128]f32 = undefined;
    embedLookup(table, 1, 128, &embedding);
    try std.testing.expectEqualSlices(f32, want[128..256], &embedding);
}

test "a BF16 and an F16 table embed the bits of an f32 table of the same values" {
    // Row 1 holds 1, -3.140625, -0, and the smallest subnormal of each half type. Row 0 is
    // filler, so a lookup must skip one row.
    const want = [4]u32{ 0x3f80_0000, 0xc049_0000, 0x8000_0000, 0x0001_0000 };
    const halves = [2][4]u16{
        .{ 0x3f80, 0xc049, 0x8000, 0x0001 },
        .{ 0x3c00, 0xc248, 0x8000, 0x0001 },
    };
    const want_f16_tiny: u32 = 0x3380_0000;
    for ([2]dtype.GgmlType{ .bf16, .f16 }, halves) |t, row| {
        var bytes = [_]u8{0x55} ** 16;
        for (row, 0..) |bits, i| {
            std.mem.writeInt(u16, bytes[8 + 2 * i ..][0..2], bits, .little);
        }

        var values: [8]f32 = .{0} ** 8;
        for (values[4..], want, 0..) |*v, bits, i| {
            v.* = @bitCast(if (t == .f16 and i == 3) want_f16_tiny else bits);
        }

        const half: Tensor = .{
            .dtype = t,
            .n_dims = 2,
            .shape = .{ 4, 2, 0, 0 },
            .byte_stride = .{ 8, 0, 0, 0 },
            .data = &bytes,
        };
        const full: Tensor = .{
            .dtype = .f32,
            .n_dims = 2,
            .shape = .{ 4, 2, 0, 0 },
            .byte_stride = .{ 16, 0, 0, 0 },
            .data = std.mem.sliceAsBytes(&values),
        };
        var got: [4]f32 = undefined;
        embedLookup(half, 1, 4, &got);
        var reference: [4]f32 = undefined;
        embedLookup(full, 1, 4, &reference);
        const want_bytes = std.mem.sliceAsBytes(&reference);
        try std.testing.expectEqualSlices(u8, want_bytes, std.mem.sliceAsBytes(&got));
    }
}

test "Q2_0 decodes the codes 0, 1, 2, 3 as -1, 0, +1, +2 times the scale" {
    // The scale 0.5 is f16 0x3800. The first byte holds the codes 0, 1, 2, 3 from the low bits up,
    // the second byte holds them in reverse, and the zero bytes hold code 0.
    var block = [_]u8{0} ** 18;
    std.mem.writeInt(u16, block[0..2], 0x3800, .little);
    block[2] = 0b11_10_01_00;
    block[3] = 0b00_01_10_11;

    var got: [64]f32 = undefined;
    dequantQ20(&block, &got);
    const head = [8]f32{ -0.5, 0.0, 0.5, 1.0, 1.0, 0.5, 0.0, -0.5 };
    try std.testing.expectEqualSlices(f32, &head, got[0..8]);
    for (got[8..]) |v| {
        try std.testing.expectEqual(@as(f32, -0.5), v);
    }

    // The input weights the first four values by 1, 2, 4, 8: -0.5 + 0 + 2 + 8 = 9.5.
    var input = [_]f32{0} ** 64;
    input[0..4].* = .{ 1, 2, 4, 8 };
    const w: Tensor = .{
        .dtype = .q2_0,
        .n_dims = 2,
        .shape = .{ 64, 1, 0, 0 },
        .byte_stride = .{ 18, 0, 0, 0 },
        .data = &block,
    };
    var out: [1]f32 = undefined;
    linearF32Q20(&input, w, &out);
    try std.testing.expectEqual(@as(f32, 9.5), out[0]);
}

test "Q2_0 linear equals dequant then dot, and the batch equals per-row calls bitwise" {
    // The kernel and this oracle form each value with the same exact product and add the terms
    // in the same order, so the stated bound is zero: the results are bit-identical.
    const gpa = std.testing.allocator;
    var prng: std.Random.DefaultPrng = .init(0x5eed_0020);
    const rng = prng.random();
    var codes_seen = [_]bool{false} ** 4;
    for (0..24) |_| {
        const in_features = 64 * rng.intRangeAtMost(usize, 1, 6);
        const out_features = rng.intRangeAtMost(usize, 1, 9);
        const batch = rng.intRangeAtMost(usize, 1, 5);
        const out_stride = out_features + rng.intRangeAtMost(usize, 0, 3);
        const output_bytes = (in_features / 64) * 18;

        const w_data = try gpa.alloc(u8, out_features * output_bytes);
        defer gpa.free(w_data);

        const inputs = try gpa.alloc(f32, batch * in_features);
        defer gpa.free(inputs);

        const outs = try gpa.alloc(f32, (batch - 1) * out_stride + out_features);
        defer gpa.free(outs);

        const single = try gpa.alloc(f32, out_features);
        defer gpa.free(single);

        const values = try gpa.alloc(f32, in_features);
        defer gpa.free(values);

        // Random codes in every byte, and a random signed scale per block.
        rng.bytes(w_data);
        for (0..out_features * in_features / 64) |blk| {
            const d: f16 = @floatCast((rng.float(f32) * 2 - 1) * 4);
            std.mem.writeInt(u16, w_data[blk * 18 ..][0..2], @bitCast(d), .little);
            for (w_data[blk * 18 + 2 ..][0..16]) |byte| {
                for (0..4) |q| {
                    codes_seen[(byte >> @intCast(2 * q)) & 3] = true;
                }
            }
        }

        for (inputs) |*x| {
            x.* = rng.float(f32) * 2 - 1;
        }

        const w: Tensor = .{
            .dtype = .q2_0,
            .n_dims = 2,
            .shape = .{ @intCast(in_features), @intCast(out_features), 0, 0 },
            .byte_stride = .{ @intCast(output_bytes), 0, 0, 0 },
            .data = w_data,
        };

        linearF32Q20Batch(inputs, w, outs, batch, out_stride);
        for (0..batch) |b| {
            const input = inputs[b * in_features ..][0..in_features];
            linearF32Q20(input, w, single);
            for (0..out_features) |j| {
                dequantQ20(w_data[j * output_bytes ..][0..output_bytes], values);
                var sum: f32 = 0;
                for (input, values) |x, v| {
                    sum += x * v;
                }

                try std.testing.expectEqual(@as(u32, @bitCast(sum)), @as(u32, @bitCast(single[j])));
                const got = outs[b * out_stride + j];
                try std.testing.expectEqual(@as(u32, @bitCast(single[j])), @as(u32, @bitCast(got)));
            }
        }
    }

    // The random bytes reach every code, so the kernel and the dequant agree on each code.
    for (codes_seen) |seen| {
        try std.testing.expect(seen);
    }
}

test "linearBatchPerRow over linearF32Q80 is bit-identical to per-row calls" {
    const gpa = std.testing.allocator;
    const in_features: usize = 64;
    const out_features: usize = 5;
    const batch: usize = 2;
    const output_bytes = (in_features / 32) * 34;

    const inputs = try gpa.alloc(f32, batch * in_features);
    defer gpa.free(inputs);

    const w_data = try gpa.alignedAlloc(u8, .@"32", out_features * output_bytes);
    defer gpa.free(w_data);

    const outs = try gpa.alloc(f32, batch * out_features);
    defer gpa.free(outs);

    const out_single = try gpa.alloc(f32, out_features);
    defer gpa.free(out_single);

    for (inputs, 0..) |*x, i| {
        x.* = @cos(@as(f32, @floatFromInt(i)) * 0.02);
    }

    fillTestQ80(w_data, in_features, out_features);
    const w: Tensor = .{
        .dtype = .q8_0,
        .n_dims = 2,
        .shape = .{ @intCast(in_features), @intCast(out_features), 0, 0 },
        .byte_stride = .{ @intCast(output_bytes), 0, 0, 0 },
        .data = w_data,
    };

    linearBatchPerRow(linearF32Q80, inputs, w, outs, batch, out_features);
    for (0..batch) |b| {
        linearF32Q80(inputs[b * in_features ..][0..in_features], w, out_single);
        for (out_single, outs[b * out_features ..][0..out_features]) |s, g| {
            try std.testing.expectEqual(@as(u32, @bitCast(s)), @as(u32, @bitCast(g)));
        }
    }
}

test {
    _ = attention_naive;
    _ = quant_decode;
}
