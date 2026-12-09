//! The `@Vector(8, f32)` variant of `ops/naive.zig`. The public signatures match naive exactly,
//! so the runner selects this backend by swapping one import. It takes the f32 linears from
//! `linear_simd` and the Q8_0, Q4_0, Q2_0, IQ2_XXS, IQ4_NL, Q4_K, Q5_K, and Q6_K linears from
//! `linear_simd.plain`, the attention part kernel and the serial row from `attention_simd.zig`,
//! the vector form of the relative-bias attention from `inkling.zig`, `residualAdd`, `rmsnorm`,
//! `swiglu`, and `sigmoidGate` from `elementwise_simd.zig`, the GDN key-head unit from
//! `gdn_simd.zig`, and the Hadamard rotation from `hadamard_simd.zig`. It re-exports every other
//! op from naive unchanged.
//!
//! Width. Width 8 matches the 256-bit AVX2 ymm register, and Zig lowers it to a NEON 4+4 pair.
//!
//! Reduction order. A vector reduction sums in a different order than a scalar loop, and the
//! elementwise ops take the vector sigmoid. The f32 and the quantized vector linears add each
//! product with one fused multiply-add and add the lanes in the lane tree order of
//! `lane_tree_simd`. The GDN step takes the readout form and the lane arithmetic of `gdn_simd`. So
//! the output differs bit for bit from naive but stays inside the declared tolerance. naive stays
//! the reference. The Hadamard rotation keeps the order of the scalar form, so it gives the bits of
//! naive.
//!
//! Requirements. Every AVX2 target also carries F16C. Without F16C the f16 widening stays
//! correct and runs scalar, so `requires` does not list it.
//!
//! Q4_1. No vector kernel exists for this weight type, so it runs the scalar dequant-and-dot of
//! naive. The runner still parallelizes it across outputs. Q4_0, Q2_0, IQ2_XXS, IQ4_NL, Q4_K, Q5_K,
//! and Q6_K have a vector kernel in `linear_simd` under the bit rule of the Q8_0 kernel. A Q4_K
//! embedding table takes the naive row decode.
//!
//! Batch. The batch forms of the quantized vector linears are the panel path of `linear_simd`,
//! bit-identical to per-row calls. The f32 batch form runs one B = 1 call per row, so it matches
//! the single-row call bit for bit.

const std = @import("std");
const attention_simd = @import("attention_simd.zig");
const elementwise_simd = @import("elementwise_simd.zig");
const gdn_simd = @import("gdn_simd.zig");
const hadamard_simd = @import("hadamard_simd.zig");
const inkling = @import("inkling.zig");
const linear_simd = @import("linear_simd.zig");
const naive = @import("naive.zig");
const op_requires = @import("../core/op_requires.zig");
const Tensor = @import("../core/tensor.zig").Tensor;

// -- constants --------------------------------------------------------------

/// AVX2 and FMA on x86_64, or NEON on aarch64. The build system rejects
/// `-Dops-backend=simd` on a lesser target.
pub const requires: op_requires.OpRequires = .{
    .arch = .x86_64,
    .min_simd = .avx2,
    .needs_fma = true,
    .alternative = .{ .arch = .aarch64, .min_simd = .neon, .needs_fma = true },
};

pub const swiglu_flops_per_element = elementwise_simd.swiglu_flops_per_element;
pub const hadamard_flops_per_element = hadamard_simd.flops_per_element;

// -- api --------------------------------------------------------------------

pub const dequantQ80 = naive.dequantQ80;
pub const embedLookup = naive.embedLookup;
/// The Q4_K lookup decodes one row of the table for each token, so the naive decode serves it.
pub const dequantQ4K = naive.dequantQ4K;

pub const residualAdd = elementwise_simd.residualAdd;
pub const rmsnorm = elementwise_simd.rmsnorm;
pub const swiglu = elementwise_simd.swiglu;
pub const sigmoidGate = elementwise_simd.sigmoidGate;
pub const ropeInplace = naive.ropeInplace;
pub const ropeHeads = naive.ropeHeads;
pub const RopeTable = naive.RopeTable;
pub const attentionPartTyped = attention_simd.plain.attentionPartTyped;
pub const attentionMerge = attention_simd.plain.attentionMerge;
pub const attentionRowTyped = attention_simd.plain.attentionRowTyped;
/// The vector form serves both SIMD backends. A row of it reads the KV rows of a KV head once per
/// query head and prefetches nothing.
pub const relBiasAttention = inkling.relBiasAttentionVec;
pub const gdnStepKeyHead = gdn_simd.kernels.stepKeyHead;
pub const hadamardRotateBlocks = hadamard_simd.rotateBlocks;
pub const hadamardUnrotateEmbedding = hadamard_simd.unrotateEmbedding;

pub const linearF32Q40 = linear_simd.plain.linearF32Q40;
pub const linearF32Q40Batch = linear_simd.plain.linearF32Q40Batch;
pub const linearF32Q41 = naive.linearF32Q41;
pub const linearF32Q41Batch = naive.linearF32Q41Batch;
pub const linearF32Q4K = linear_simd.plain.linearF32Q4K;
pub const linearF32Q4KBatch = linear_simd.plain.linearF32Q4KBatch;
pub const linearF32Q5K = linear_simd.plain.linearF32Q5K;
pub const linearF32Q5KBatch = linear_simd.plain.linearF32Q5KBatch;
pub const linearF32Q6K = linear_simd.plain.linearF32Q6K;
pub const linearF32Q6KBatch = linear_simd.plain.linearF32Q6KBatch;
pub const linearF32Q20 = linear_simd.plain.linearF32Q20;
pub const linearF32Q20Batch = linear_simd.plain.linearF32Q20Batch;
pub const linearF32Iq2Xxs = linear_simd.plain.linearF32Iq2Xxs;
pub const linearF32Iq2XxsBatch = linear_simd.plain.linearF32Iq2XxsBatch;
pub const linearF32Iq4Nl = linear_simd.plain.linearF32Iq4Nl;
pub const linearF32Iq4NlBatch = linear_simd.plain.linearF32Iq4NlBatch;
pub const linearF32Q80 = linear_simd.plain.linearF32Q80;
pub const linearF32Q80Batch = linear_simd.plain.linearF32Q80Batch;
pub const linearF32 = linear_simd.linearF32;
pub const linearF32Batch = linear_simd.linearF32Batch;

// -- tests ------------------------------------------------------------------

test "simd embedLookup decodes a Q4_K row as naive does" {
    const row_bytes = 144;
    var data: [2 * row_bytes]u8 = undefined;
    var prng = std.Random.DefaultPrng.init(0x4b);
    prng.random().bytes(&data);
    // Each block leads with two f16 scales. Fixed scales keep every decoded value finite.
    for (0..2) |blk| {
        std.mem.writeInt(u16, data[blk * row_bytes ..][0..2], 0x3c00, .little);
        std.mem.writeInt(u16, data[blk * row_bytes ..][2..4], 0x3800, .little);
    }
    const table: Tensor = .{
        .dtype = .q4_k,
        .n_dims = 2,
        .shape = .{ 256, 2, 0, 0 },
        .byte_stride = .{ row_bytes, 0, 0, 0 },
        .data = &data,
    };

    var got: [256]f32 = undefined;
    var want: [256]f32 = undefined;
    embedLookup(table, 1, 256, &got);
    naive.dequantQ4K(data[row_bytes..], &want);
    try std.testing.expectEqualSlices(f32, &want, &got);
    var direct: [256]f32 = undefined;
    dequantQ4K(data[row_bytes..], &direct);
    try std.testing.expectEqualSlices(f32, &want, &direct);
}

test "simd linearF32Q80Batch is bit-identical to per-row simd linearF32Q80" {
    const gpa = std.testing.allocator;
    const in_features: usize = 64;
    const out_features: usize = 10;
    const batch: usize = 3;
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
        x.* = @sin(@as(f32, @floatFromInt(i)) * 0.04);
    }

    linear_simd.fillTestWeight(w_data, in_features, out_features, output_bytes);

    const w: Tensor = .{
        .dtype = .q8_0,
        .n_dims = 2,
        .shape = .{ @intCast(in_features), @intCast(out_features), 0, 0 },
        .byte_stride = .{ @intCast(output_bytes), 0, 0, 0 },
        .data = w_data,
    };

    linearF32Q80Batch(inputs, w, outs, batch, out_features);
    for (0..batch) |b| {
        linearF32Q80(inputs[b * in_features ..][0..in_features], w, out_single);
        for (out_single, outs[b * out_features ..][0..out_features]) |s, g| {
            try std.testing.expectEqual(@as(u32, @bitCast(s)), @as(u32, @bitCast(g)));
        }
    }
}

test "simd linearF32 matches naive within tolerance" {
    const gpa = std.testing.allocator;
    const in_features: usize = 576;
    const out_features: usize = 1536;

    const input = try gpa.alignedAlloc(f32, .of(f32), in_features);
    defer gpa.free(input);

    const w_data = try gpa.alignedAlloc(u8, .@"32", in_features * out_features * @sizeOf(f32));
    defer gpa.free(w_data);

    const out_naive = try gpa.alloc(f32, out_features);
    defer gpa.free(out_naive);

    const out_simd = try gpa.alloc(f32, out_features);
    defer gpa.free(out_simd);

    for (input, 0..) |*x, i| {
        x.* = @sin(@as(f32, @floatFromInt(i)) * 0.01);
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

    naive.linearF32(input, w, out_naive);
    linearF32(input, w, out_simd);

    // The SIMD tree rounds differently from the scalar sum over hundreds of terms. So 1e-3
    // relative is the tolerance, not 1e-7.
    for (out_naive, out_simd) |n, s| {
        try std.testing.expectApproxEqRel(n, s, 1e-3);
    }
}

test "simd linearF32Q80 matches naive within tolerance" {
    const gpa = std.testing.allocator;
    const in_features: usize = 576;
    const out_features: usize = 1536;
    const output_bytes = (in_features / 32) * 34;

    const input = try gpa.alignedAlloc(f32, .of(f32), in_features);
    defer gpa.free(input);

    const w_data = try gpa.alignedAlloc(u8, .@"32", out_features * output_bytes);
    defer gpa.free(w_data);

    const out_naive = try gpa.alloc(f32, out_features);
    defer gpa.free(out_naive);

    const out_simd = try gpa.alloc(f32, out_features);
    defer gpa.free(out_simd);

    for (input, 0..) |*x, i| {
        x.* = @sin(@as(f32, @floatFromInt(i)) * 0.01);
    }

    linear_simd.fillTestWeight(w_data, in_features, out_features, output_bytes);

    const w: Tensor = .{
        .dtype = .q8_0,
        .n_dims = 2,
        .shape = .{ @intCast(in_features), @intCast(out_features), 0, 0 },
        .byte_stride = .{ @intCast(output_bytes), 0, 0, 0 },
        .data = w_data,
    };

    naive.linearF32Q80(input, w, out_naive);
    linearF32Q80(input, w, out_simd);

    // The SIMD tree rounds differently from the scalar sum over hundreds of terms. So 1e-3
    // relative is the tolerance, not 1e-7.
    for (out_naive, out_simd) |n, s| {
        try std.testing.expectApproxEqRel(n, s, 1e-3);
    }
}

test "simd linearF32Q20 matches naive within a normwise tolerance" {
    const gpa = std.testing.allocator;
    const in_features: usize = 576;
    const out_features: usize = 1531;
    const output_bytes = (in_features / 64) * 18;

    const input = try gpa.alloc(f32, in_features);
    defer gpa.free(input);

    const w_data = try gpa.alloc(u8, out_features * output_bytes);
    defer gpa.free(w_data);

    const out_naive = try gpa.alloc(f32, out_features);
    defer gpa.free(out_naive);

    const out_simd = try gpa.alloc(f32, out_features);
    defer gpa.free(out_simd);

    var prng = std.Random.DefaultPrng.init(0x20_51d);
    for (input) |*x| {
        x.* = prng.random().float(f32) * 2 - 1;
    }

    linear_simd.fillTestWeightQ20(prng.random(), w_data, in_features, out_features);
    const w: Tensor = .{
        .dtype = .q2_0,
        .n_dims = 2,
        .shape = .{ @intCast(in_features), @intCast(out_features), 0, 0 },
        .byte_stride = .{ @intCast(output_bytes), 0, 0, 0 },
        .data = w_data,
    };

    naive.linearF32Q20(input, w, out_naive);
    linearF32Q20(input, w, out_simd);

    // A dot of random ternary weights can cancel to near zero, so one output cannot carry a
    // relative bound. The bound holds for the largest difference against the largest output.
    var max_diff: f32 = 0;
    var max_ref: f32 = 0;
    for (out_naive, out_simd) |n, s| {
        max_diff = @max(max_diff, @abs(n - s));
        max_ref = @max(max_ref, @abs(n));
    }
    try std.testing.expect(max_ref > 0);
    try std.testing.expect(max_diff <= 1e-3 * max_ref);
}

test "simd linearF32Q40 and its batch match naive within a normwise tolerance" {
    const gpa = std.testing.allocator;
    const in_features: usize = 576;
    const out_features: usize = 1531;
    const batch: usize = 3;
    const output_bytes = (in_features / 32) * 18;

    const inputs = try gpa.alloc(f32, batch * in_features);
    defer gpa.free(inputs);

    const w_data = try gpa.alloc(u8, out_features * output_bytes);
    defer gpa.free(w_data);

    const out_naive = try gpa.alloc(f32, batch * out_features);
    defer gpa.free(out_naive);

    const out_vec = try gpa.alloc(f32, batch * out_features);
    defer gpa.free(out_vec);

    var prng = std.Random.DefaultPrng.init(0x40_51d);
    for (inputs) |*x| {
        x.* = prng.random().float(f32) * 2 - 1;
    }

    linear_simd.fillTestWeightQ40(prng.random(), w_data, in_features, out_features);
    const w: Tensor = .{
        .dtype = .q4_0,
        .n_dims = 2,
        .shape = .{ @intCast(in_features), @intCast(out_features), 0, 0 },
        .byte_stride = .{ @intCast(output_bytes), 0, 0, 0 },
        .data = w_data,
    };

    naive.linearF32Q40Batch(inputs, w, out_naive, batch, out_features);
    linearF32Q40(inputs[0..in_features], w, out_vec[0..out_features]);
    for ([_]usize{ 1, batch }) |b| {
        const n = b * out_features;
        if (b > 1) {
            linearF32Q40Batch(inputs[0 .. b * in_features], w, out_vec, b, out_features);
        }

        // A dot of random weights can cancel to near zero, so one output cannot carry a relative
        // bound. The bound holds for the largest difference against the largest output.
        var max_diff: f32 = 0;
        var max_ref: f32 = 0;
        for (out_naive[0..n], out_vec[0..n]) |r, v| {
            max_diff = @max(max_diff, @abs(r - v));
            max_ref = @max(max_ref, @abs(r));
        }
        try std.testing.expect(max_ref > 0);
        try std.testing.expect(max_diff <= 1e-3 * max_ref);
    }
}
