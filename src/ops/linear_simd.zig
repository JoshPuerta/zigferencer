//! The linear kernels of both SIMD backends. The quantized kernels of Q8_0, Q4_0, Q2_0, IQ2_XXS,
//! IQ4_NL, Q4_K, Q5_K, and Q6_K weights, `linearF32Q80`, `linearF32Q40`, `linearF32Q20`,
//! `linearF32Iq2Xxs`, `linearF32Iq4Nl`, `linearF32Q4K`, `linearF32Q5K`, `linearF32Q6K`, and their
//! batch forms, come in two sets, `plain` and `prefetched`. `simd` exports the first and `simd_pf`
//! the second. The matmul of f32 inputs and quantized weights is memory-bound, so the layout of the
//! loop decides the speed. The f32 kernels, `linearF32` and `linearF32Batch`, are one set that both
//! backends export.
//!
//! Comptime. `Options` fixes the prefetch choice and the weight type, so the plain and the
//! prefetching kernels of every type are builds of one source. `linearTilesForCpu` picks the tile
//! sizes of the build target.
//!
//! Bit rule. For one (row, output) pair, lane j of the accumulator adds the products of dims j,
//! j + 8, j + 16, and so on, in ascending order. Each product adds with one `@mulAdd(w, x, acc)`.
//! A Q8_0 weight is `w = scale * @floatFromInt(q)`. That `w` is exact in f32, because the f16
//! scale holds 11 significant bits and q at most 7. A Q2_0 weight with code c is
//! `w = @mulAdd(c, scale, -scale)`, which is `(c - 1) * scale` exact, because c - 1 holds at most
//! 2 bits. A Q4_0 weight with nibble c is `w = @mulAdd(c, scale, -8 * scale)`, which is
//! `(c - 8) * scale` exact, because c - 8 holds at most 4 bits. An IQ4_NL weight is
//! `w = scale * level`, exact, because a level holds at most 7 bits. An IQ2_XXS weight is
//! `w = (+-magnitude) * (scale * ((2 * s + 1) / 8))`. The odd factor `2 * s + 1` holds at most 5
//! bits, and a division by 8 is exact. So the scale product holds at most 16 bits. The magnitude
//! holds at most 6 bits, so each product is exact, and `w` is the `d * level / 8` of
//! `quant_decode`. A Q6_K weight is `w = (d * s) * (q - 32)`, with the f16 scale d, the i8
//! sub-scale s, and the 6-bit code q. The sub-scale holds at most 7 bits, so `d * s` holds at most
//! 18 bits. `q - 32` holds at most 5 bits, so `w` holds at most 23 bits and is the exact
//! `d * s * (q - 32)` of `naive`. A Q4_K or Q5_K weight is `w = @mulAdd(q, d * sc, -(dmin * m))`,
//! with the f16 scales d and dmin, the 6-bit scale sc and min m of the sub-block, and the code q.
//! `d * sc` holds at most 17 bits and `dmin * m` at most 17 bits, so both are exact. q holds at
//! most 5 bits, so the product `q * d * sc` is exact, and the fused form rounds once. So `w` is the
//! `d * sc * q - dmin * m` of `quant_decode`, which also rounds once after exact products.
//! The weights of IQ2_XXS, IQ4_NL, Q4_K, and Q5_K follow the index maps of `quant_decode`, and the
//! weights of Q6_K the index map of `naive`. `lane_tree_simd` adds the 8 lanes into the output in
//! the lane tree order. A lane gets the same bits in a sum of one accumulator or of up to 8. Every
//! path below follows this rule. So each output value has the same bits at every batch size, with
//! or without prefetch.
//!
//! B = 1. `groupPass` takes groups of `mr = 4` outputs, one block at a time. The four
//! accumulators sit in registers and each input vector loads once for the four outputs.
//! `outputPass` takes the outputs after the last group.
//!
//! Batch. A wide group is a group of `panel_outputs` outputs. The path takes wide groups, then
//! groups of `mr` outputs, then single outputs. The B = 1 path repeats the widening of the codes
//! and the scale multiply for every batch row. So with more batch rows a group widens its weights
//! once per K tile and per pass of `accumulator_rows` batch rows. It keeps them in a stack panel
//! of one group by `k_tile` weights. The panel stays in L1, and the inner loop reuses it for every
//! batch row of the pass, `b_tile` rows per register tile. The inner loop then holds loads and a
//! fused multiply-add. Each input vector feeds one FMA per output of the group, so a wider group
//! streams less input per product. A batch over `accumulator_rows` widens again for each pass.
//! Each batch row still sees the K tiles in ascending order, so a pass leaves the bits unchanged.
//! A group reads its weight bytes from memory once per pass, not once per batch row. The outputs
//! after the wide groups take groups of `mr`. When the wide groups leave 2 or 3 outputs,
//! `wideGroupsEnd` gives one wide group back to the groups of `mr`.
//!
//! Prefetch. Only `prefetched` prefetches. Each block of a group prefetches the same block of the
//! next group of the same width with `.locality = 0`, because the pass reads those bytes once. So
//! the lines are warm when the outer loop arrives, and they do not pollute L1. Shapes that stream
//! past the last-level cache gain from it. Prefetch changes no bit. A Q4_0, Q2_0, or IQ4_NL block
//! of 18 bytes is smaller than a cache line, so only the first block that starts in a line
//! prefetches it. A block over one line prefetches the lines of its bytes 0, 64, and each further
//! step of 64: an IQ2_XXS block of 66 bytes 2 lines, a Q4_K block of 144 bytes and a Q5_K block of
//! 176 bytes 3 lines, and a Q6_K block of 210 bytes 4 lines. The line of its last byte then holds
//! the last step or the first byte of the next block.
//!
//! Tail. The outputs after the last group of `mr` take `outputPass`: one output, no prefetch, the
//! same vector walk, and the same lane tree.
//!
//! Tiles. No tile size enters the order of a lane, so the tiles change the speed, never a bit.
//! `linearTilesForCpu` holds one entry, measured on a core with 16 vector registers of 256 bits and
//! a 32 KiB L1 data cache. Comptime asserts tie the tiles to those two figures and to
//! `limits.cpu_prefill_chunk`. A class of CPU gets its own entry only with a measurement on it.
//! A K tile holds the whole blocks that fit in `k_tile`, so a tile of IQ2_XXS, Q4_K, Q5_K, or Q6_K
//! holds one block.
//!
//! K-quant decode. A Q4_K or Q5_K block holds 8 sub-blocks of 32 weights, 4 vectors each. A
//! sub-block reads its 6-bit scale and min once with `q4kScaleMin`, a few scalar byte operations,
//! and makes the two vectors `d * sc` and `-(dmin * m)` with 2 multiplies. A vector of 8 weights
//! then loads 8 qs bytes and widens them to 8 lanes of i32 (`vpmovzxbd` on AVX2). One shift and
//! one mask take the nibble. Q5_K also loads 8 qh bytes, widens them, and takes the fifth bit with
//! one shift, one mask, and one shift by 4, then adds it with an or. One conversion to f32
//! (`vcvtdq2ps`) and one fused multiply-add make `w`. So a vector of Q4_K takes 5 operations
//! before the FMA of the product, and a vector of Q5_K 9.
//!
//! F32. `linearF32` takes the bit rule with `w` read from the weight. The last `in_features % 8`
//! dims add with one vector whose other lanes are zero in `w` and in `x`. The f32 kernel takes
//! groups of `mr` outputs and tail outputs in the way of the B = 1 path. The router of Inkling-2
//! reaches it, an f32 matrix of 2304 by 128 in the Inkling-2-Mini files. It has no prefetch option,
//! because a prefetch needs a measurement.
//!
//! Requirements. Every AVX2 target also carries F16C. Without F16C the f16 widening stays
//! correct and runs scalar, so the backends do not list it in `requires`.

const std = @import("std");
const builtin = @import("builtin");
const limits = @import("../core/limits.zig");
const lane_tree = @import("lane_tree_simd.zig");
const naive = @import("naive.zig");
const quant_decode = @import("quant_decode.zig");
const dtype = @import("../core/dtype.zig");
const Tensor = @import("../core/tensor.zig").Tensor;

// -- constants --------------------------------------------------------------

const lanes = 8;

/// Outputs per group of the B = 1 path, and of the batch groups after the wide groups. `groupPass`
/// spells out four outputs, so this size stays out of the tile table.
const mr = 4;

/// The vector registers of the narrowest target that the SIMD backends accept: AVX2 names 16, and
/// NEON names 32.
const vector_registers_min = 16;

/// The L1 data cache of the measured entry, 32 KiB on Zen 3 (AMD publication 56665).
const l1_data_bytes = 32 * 1024;

/// The bytes that one prefetch loads on the measured entry, one 64-byte line on Zen 3. The
/// `std.atomic.cache_line` of x86_64 is 128, the pair of lines of the adjacent-line prefetcher.
const prefetch_line_bytes = 64;

/// The tile sizes of the build target.
const tiles = linearTilesForCpu(builtin.cpu);

/// Outputs per group of the panel path.
const panel_outputs = tiles.panel_outputs;

/// Weights per output in one panel.
const k_tile = tiles.k_tile;

/// Batch rows per register tile.
const b_tile = tiles.b_tile;

/// The batch rows that one accumulator array holds. A larger batch runs the panel path once per
/// `accumulator_rows` rows.
const accumulator_rows = tiles.accumulator_rows;

/// The f32 form of the IQ4_NL levels. Each level holds at most 7 bits, so the widening is exact.
const iq4nl_levels_f32: [16]f32 = blk: {
    var table: [16]f32 = undefined;
    for (quant_decode.iq4nl_levels, &table) |level, *slot| {
        slot.* = @floatFromInt(level);
    }
    break :blk table;
};

/// The byte offsets of the `qh` bytes, the i8 sub-scales, and the f16 scale in a Q6_K block. The
/// `ql` bytes lead the block.
const q6k_qh = 128;
const q6k_scales = 192;
const q6k_d = 208;

/// The places of the first weight of each sub-block of 32 weights of a Q4_K and a Q5_K block. By
/// the index maps, weight `32 * s + i` sits `i` bytes after it in `qs` and in `qh`, with the same
/// nibble, qh bit, scale, and min.
const q4k_sub_places = blk: {
    var table: [8]quant_decode.Q4KPlace = undefined;
    for (&table, 0..) |*slot, s| {
        slot.* = quant_decode.q4kPlace(32 * s);
    }
    break :blk table;
};
const q5k_sub_places = blk: {
    var table: [8]quant_decode.Q5KPlace = undefined;
    for (&table, 0..) |*slot, s| {
        slot.* = quant_decode.q5kPlace(32 * s);
    }
    break :blk table;
};

/// The place of the first weight of each run of 16 weights of a Q6_K block. By the index map,
/// weight `16 * run + i` sits `i` bytes after it in `ql` and in `qh`, with the same shift and
/// sub-scale.
const q6k_run_places = blk: {
    var table: [16]@TypeOf(naive.q6kPlaceOf(0)) = undefined;
    for (&table, 0..) |*slot, run| {
        slot.* = naive.q6kPlaceOf(16 * run);
    }
    break :blk table;
};

comptime {
    // A panel tile holds whole blocks of every weight type.
    std.debug.assert(k_tile % dtype.blockSize(.q8_0) == 0);
    std.debug.assert(k_tile % dtype.blockSize(.q4_0) == 0);
    std.debug.assert(k_tile % dtype.blockSize(.q2_0) == 0);
    std.debug.assert(k_tile % dtype.blockSize(.iq4_nl) == 0);
    // `tileWeights` gives IQ2_XXS and Q6_K one block per tile.
    std.debug.assert(k_tile >= dtype.blockSize(.iq2_xxs));
    std.debug.assert(k_tile < 2 * dtype.blockSize(.iq2_xxs));
    std.debug.assert(dtype.blockSize(.q6_k) == dtype.blockSize(.iq2_xxs));
    std.debug.assert(dtype.bytesPerBlock(.q6_k) == q6k_d + 2);
    std.debug.assert(dtype.blockSize(.q4_k) == dtype.blockSize(.iq2_xxs));
    std.debug.assert(dtype.blockSize(.q5_k) == dtype.blockSize(.iq2_xxs));
    std.debug.assert(dtype.bytesPerBlock(.q4_k) == quant_decode.q4k_qs_at + 128);
    std.debug.assert(dtype.bytesPerBlock(.q5_k) == quant_decode.q5k_qs_at + 128);
    // The register and L1 asserts below check the wide group. This relation covers the group of
    // `mr` too.
    std.debug.assert(panel_outputs >= mr);
    // `transposeAdd` folds at most one accumulator per lane.
    std.debug.assert(panel_outputs <= lanes);
    // The register tile, its input vectors, and one panel vector fit with no spill.
    std.debug.assert(panel_outputs * b_tile + b_tile + 1 <= vector_registers_min);
    // The panel and the accumulators take half of L1, and the streamed input rows the rest.
    const stack_bytes = @sizeOf(Panel(panel_outputs)) + @sizeOf(Accumulators(panel_outputs));
    std.debug.assert(stack_bytes <= l1_data_bytes / 2);
    // A chunk of the default prefill size runs whole passes.
    std.debug.assert(limits.cpu_prefill_chunk % accumulator_rows == 0);
}

/// The kernels without software prefetch. The `simd` backend exports them.
pub const plain = Kernels(.{});

/// The kernels that prefetch the next group. The `simd_pf` backend exports them. They give the
/// bits of `plain`.
pub const prefetched = Kernels(.{ .prefetch = true });

// -- types ------------------------------------------------------------------

const Vec = @Vector(lanes, f32);
const VecI8 = @Vector(lanes, i8);

/// The compile-time choices of one kernel build.
const Options = struct {
    /// Prefetch the matching block of the next group.
    prefetch: bool = false,
    /// The weight type, one of `isVectorType`. `Kernels` sets it for each of its entries.
    dtype: dtype.GgmlType = .q8_0,
};

/// The tile sizes of the panel path on one class of CPU.
const Tiles = struct {
    /// Outputs per group of the panel path, from `mr` to the 8 accumulators of `transposeAdd`.
    panel_outputs: usize,
    /// Weights per output in one panel, a multiple of the 64 weights of a Q2_0 block. An IQ2_XXS
    /// tile takes the whole blocks of 256 weights that fit.
    k_tile: usize,
    /// Batch rows per register tile.
    b_tile: usize,
    /// The batch rows that one accumulator array holds.
    accumulator_rows: usize,
};

/// The two vectors of one sub-block of a Q4_K or Q5_K block, exact by the bit rule.
const KquantSub = struct {
    /// `d * sc` in every lane.
    scale_v: Vec,
    /// `-(dmin * m)` in every lane.
    neg_min_v: Vec,
};

/// One group of 32 weights of an IQ2_XXS block. By the index map of `quant_decode`, weight i of
/// the block sits in group i / 32, at grid index byte (i % 32) / 8 and position i % 8. The 32
/// weights share the u32 word of the group: its scale s and its 4 sign fields.
const Iq2Group = struct {
    grid_bytes: [4]u8,
    word: u32,
    /// `d * (2 * s + 1) / 8` in every lane, exact by the bit rule.
    scale_v: Vec,
};

/// The input width, the batch rows, and the output stride of one batched call.
const BatchShape = struct {
    in_features: usize,
    batch: usize,
    out_stride: usize,
};

/// The dequantized weights of one K tile, `k_tile` weights per output of an `n`-output group.
fn Panel(comptime n: usize) type {
    return [n][k_tile]f32;
}

/// One accumulator vector per output of an `n`-output group and per batch row of one pass.
fn Accumulators(comptime n: usize) type {
    return [accumulator_rows][n]Vec;
}

/// One kernel set: the quantized linear names of an ops backend. It reads `opts.prefetch` and
/// sets the weight type of each entry.
fn Kernels(comptime opts: Options) type {
    const q80: Options = .{ .prefetch = opts.prefetch, .dtype = .q8_0 };
    const q40: Options = .{ .prefetch = opts.prefetch, .dtype = .q4_0 };
    const q20: Options = .{ .prefetch = opts.prefetch, .dtype = .q2_0 };
    const iq2xxs: Options = .{ .prefetch = opts.prefetch, .dtype = .iq2_xxs };
    const iq4nl: Options = .{ .prefetch = opts.prefetch, .dtype = .iq4_nl };
    const q6k: Options = .{ .prefetch = opts.prefetch, .dtype = .q6_k };
    const q4k: Options = .{ .prefetch = opts.prefetch, .dtype = .q4_k };
    const q5k: Options = .{ .prefetch = opts.prefetch, .dtype = .q5_k };
    return struct {
        pub fn linearF32Q80(input: []const f32, weight: Tensor, out: []f32) void {
            linearF32Q80Batch(input, weight, out, 1, @intCast(weight.shape[1]));
        }

        /// Batched linear with Q8_0 weights. Row b reads `inputs[b * in_features ..]` and writes
        /// `outs[b * out_stride ..]`, the same rule as `naive.linearF32Batch`.
        pub fn linearF32Q80Batch(
            inputs: []const f32,
            weight: Tensor,
            outs: []f32,
            batch: usize,
            out_stride: usize,
        ) void {
            linearBatch(q80, inputs, weight, outs, batch, out_stride);
        }

        pub fn linearF32Q40(input: []const f32, weight: Tensor, out: []f32) void {
            linearF32Q40Batch(input, weight, out, 1, @intCast(weight.shape[1]));
        }

        /// Batched linear with Q4_0 weights, the row rule of `linearF32Q80Batch`.
        pub fn linearF32Q40Batch(
            inputs: []const f32,
            weight: Tensor,
            outs: []f32,
            batch: usize,
            out_stride: usize,
        ) void {
            linearBatch(q40, inputs, weight, outs, batch, out_stride);
        }

        pub fn linearF32Q20(input: []const f32, weight: Tensor, out: []f32) void {
            linearF32Q20Batch(input, weight, out, 1, @intCast(weight.shape[1]));
        }

        /// Batched linear with Q2_0 weights, the row rule of `linearF32Q80Batch`.
        pub fn linearF32Q20Batch(
            inputs: []const f32,
            weight: Tensor,
            outs: []f32,
            batch: usize,
            out_stride: usize,
        ) void {
            linearBatch(q20, inputs, weight, outs, batch, out_stride);
        }

        pub fn linearF32Iq2Xxs(input: []const f32, weight: Tensor, out: []f32) void {
            linearF32Iq2XxsBatch(input, weight, out, 1, @intCast(weight.shape[1]));
        }

        /// Batched linear with IQ2_XXS weights, the row rule of `linearF32Q80Batch`.
        pub fn linearF32Iq2XxsBatch(
            inputs: []const f32,
            weight: Tensor,
            outs: []f32,
            batch: usize,
            out_stride: usize,
        ) void {
            linearBatch(iq2xxs, inputs, weight, outs, batch, out_stride);
        }

        pub fn linearF32Iq4Nl(input: []const f32, weight: Tensor, out: []f32) void {
            linearF32Iq4NlBatch(input, weight, out, 1, @intCast(weight.shape[1]));
        }

        /// Batched linear with IQ4_NL weights, the row rule of `linearF32Q80Batch`.
        pub fn linearF32Iq4NlBatch(
            inputs: []const f32,
            weight: Tensor,
            outs: []f32,
            batch: usize,
            out_stride: usize,
        ) void {
            linearBatch(iq4nl, inputs, weight, outs, batch, out_stride);
        }

        pub fn linearF32Q4K(input: []const f32, weight: Tensor, out: []f32) void {
            linearF32Q4KBatch(input, weight, out, 1, @intCast(weight.shape[1]));
        }

        /// Batched linear with Q4_K weights, the row rule of `linearF32Q80Batch`.
        pub fn linearF32Q4KBatch(
            inputs: []const f32,
            weight: Tensor,
            outs: []f32,
            batch: usize,
            out_stride: usize,
        ) void {
            linearBatch(q4k, inputs, weight, outs, batch, out_stride);
        }

        pub fn linearF32Q5K(input: []const f32, weight: Tensor, out: []f32) void {
            linearF32Q5KBatch(input, weight, out, 1, @intCast(weight.shape[1]));
        }

        /// Batched linear with Q5_K weights, the row rule of `linearF32Q80Batch`.
        pub fn linearF32Q5KBatch(
            inputs: []const f32,
            weight: Tensor,
            outs: []f32,
            batch: usize,
            out_stride: usize,
        ) void {
            linearBatch(q5k, inputs, weight, outs, batch, out_stride);
        }

        pub fn linearF32Q6K(input: []const f32, weight: Tensor, out: []f32) void {
            linearF32Q6KBatch(input, weight, out, 1, @intCast(weight.shape[1]));
        }

        /// Batched linear with Q6_K weights, the row rule of `linearF32Q80Batch`.
        pub fn linearF32Q6KBatch(
            inputs: []const f32,
            weight: Tensor,
            outs: []f32,
            batch: usize,
            out_stride: usize,
        ) void {
            linearBatch(q6k, inputs, weight, outs, batch, out_stride);
        }
    };
}

// -- api --------------------------------------------------------------------

/// Linear layer with f32 weights: `out = input @ W.T`, under the bit rule.
pub fn linearF32(input: []const f32, weight: Tensor, out: []f32) void {
    std.debug.assert(weight.dtype == .f32);
    std.debug.assert(weight.n_dims == 2);

    const in_features: usize = @intCast(weight.shape[0]);
    const out_features: usize = @intCast(weight.shape[1]);
    std.debug.assert(input.len == in_features);
    std.debug.assert(out.len >= out_features);

    const w: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, weight.data));
    std.debug.assert(w.len >= out_features * in_features);

    // Take the full 4-output groups.
    var j: usize = 0;
    while (j + mr <= out_features) : (j += mr) {
        const sums: [lanes]f32 = lane_tree.transposeAdd(mr, f32Chains(mr, input, w, j));
        out[j..][0..mr].* = sums[0..mr].*;
    }

    // Take the tail outputs one at a time.
    while (j < out_features) : (j += 1) {
        out[j] = lane_tree.laneSum(f32Chains(1, input, w, j)[0]);
    }
    std.debug.assert(j == out_features);

    if (std.debug.runtime_safety) {
        for (out[0..out_features]) |x| {
            std.debug.assert(std.math.isFinite(x));
        }
    }
}

/// Batched linear with f32 weights, bit-identical to one `linearF32` call per row.
pub fn linearF32Batch(
    inputs: []const f32,
    weight: Tensor,
    outs: []f32,
    batch: usize,
    out_stride: usize,
) void {
    naive.linearBatchPerRow(linearF32, inputs, weight, outs, batch, out_stride);
}

// -- helpers ----------------------------------------------------------------

/// The weights of one block of the `opts.dtype` weights.
fn blockWeights(comptime opts: Options) usize {
    comptime std.debug.assert(isVectorType(opts.dtype));
    return dtype.blockSize(opts.dtype);
}

/// The bytes of one block of the `opts.dtype` weights.
fn blockBytes(comptime opts: Options) usize {
    comptime std.debug.assert(isVectorType(opts.dtype));
    return dtype.bytesPerBlock(opts.dtype);
}

/// The weights of one K tile of the `opts.dtype` weights: the whole blocks that fit in `k_tile`.
fn tileWeights(comptime opts: Options) usize {
    const bw = blockWeights(opts);
    comptime std.debug.assert(k_tile >= bw);
    return (k_tile / bw) * bw;
}

/// The weight types with a kernel in this file.
fn isVectorType(t: dtype.GgmlType) bool {
    return switch (t) {
        .q8_0, .q4_0, .q2_0, .iq2_xxs, .iq4_nl, .q4_k, .q5_k, .q6_k => true,
        else => false,
    };
}

/// The quantized linear of every weight type. Row b reads `inputs[b * in_features ..]` and writes
/// `outs[b * out_stride ..]`.
inline fn linearBatch(
    comptime opts: Options,
    inputs: []const f32,
    weight: Tensor,
    outs: []f32,
    batch: usize,
    out_stride: usize,
) void {
    const bw = comptime blockWeights(opts);
    const bb = comptime blockBytes(opts);
    std.debug.assert(weight.dtype == opts.dtype);
    std.debug.assert(weight.n_dims == 2);
    std.debug.assert(batch > 0);
    // The limit bounds the pass loop of `panelGroup`.
    std.debug.assert(batch <= limits.step_rows_max);

    const in_features: usize = @intCast(weight.shape[0]);
    const out_features: usize = @intCast(weight.shape[1]);
    std.debug.assert(inputs.len == batch * in_features);
    std.debug.assert(out_stride >= out_features);
    std.debug.assert(outs.len >= (batch - 1) * out_stride + out_features);
    std.debug.assert(in_features % bw == 0);

    const n_blocks = in_features / bw;
    const output_bytes = n_blocks * bb;
    std.debug.assert(weight.data.len >= out_features * output_bytes);

    var j: usize = 0;
    if (batch > 1) {
        const shape: BatchShape = .{
            .in_features = in_features,
            .batch = batch,
            .out_stride = out_stride,
        };
        const wide_end = wideGroupsEnd(out_features);
        j = panelGroups(opts, panel_outputs, inputs, weight, outs, shape, j, wide_end);
        std.debug.assert(j == wide_end);
        j = panelGroups(opts, mr, inputs, weight, outs, shape, j, out_features);
        std.debug.assert(out_features - j < mr);
    }

    // Take the full 4-output groups of one batch row.
    while (batch == 1 and j + mr <= out_features) : (j += mr) {
        const output_offs = groupOffsets(mr, j, output_bytes);
        // The last group has no next group to prefetch.
        const has_next = j + 2 * mr <= out_features;
        const pf_offs = groupOffsets(mr, j + mr, output_bytes);
        std.debug.assert(pf_offs[0] == output_offs[0] + mr * output_bytes);

        const sums = groupPass(
            opts,
            inputs[0..in_features],
            weight.data,
            output_offs,
            pf_offs,
            has_next,
            n_blocks,
        );
        outs[j..][0..mr].* = sums;
    }

    // Take the tail outputs one at a time.
    while (j < out_features) : (j += 1) {
        const output_off = j * output_bytes;
        var b: usize = 0;
        while (b < batch) : (b += 1) {
            const input = inputs[b * in_features ..][0..in_features];
            outs[b * out_stride + j] = outputPass(opts, input, weight.data, output_off, n_blocks);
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

/// The accumulators of the `m` f32 outputs from `out0`. Each input vector loads once for the `m`
/// outputs.
inline fn f32Chains(comptime m: usize, input: []const f32, w: []const f32, out0: usize) [m]Vec {
    const in_features = input.len;
    std.debug.assert((out0 + m) * in_features <= w.len);

    var acc = [_]Vec{@splat(0)} ** m;
    var k: usize = 0;
    while (k + lanes <= in_features) : (k += lanes) {
        const x: Vec = input[k..][0..lanes].*;
        inline for (0..m) |r| {
            const wv: Vec = w[(out0 + r) * in_features + k ..][0..lanes].*;
            acc[r] = @mulAdd(Vec, wv, x, acc[r]);
        }
    }

    const tail = in_features - k;
    std.debug.assert(tail < lanes);
    if (tail > 0) {
        var x_pad: [lanes]f32 = @splat(0);
        @memcpy(x_pad[0..tail], input[k..]);
        inline for (0..m) |r| {
            var w_pad: [lanes]f32 = @splat(0);
            @memcpy(w_pad[0..tail], w[(out0 + r) * in_features + k ..][0..tail]);
            acc[r] = @mulAdd(Vec, w_pad, x_pad, acc[r]);
        }
    }

    return acc;
}

/// The tile sizes for `cpu`, a function of the target in the way of `std.atomic.cacheLineForCpu`.
/// A class with 32 vector registers, such as AVX-512VL or NEON, gets its own entry only after a
/// measurement on that class. Until then every target takes the entry measured on AVX2.
fn linearTilesForCpu(cpu: std.Target.Cpu) Tiles {
    _ = cpu;
    return .{ .panel_outputs = 6, .k_tile = 384, .b_tile = 2, .accumulator_rows = 32 };
}

/// The byte offsets of the `n` outputs from `j0`.
inline fn groupOffsets(comptime n: usize, j0: usize, output_bytes: usize) [n]usize {
    var offs: [n]usize = undefined;
    inline for (0..n) |r| {
        offs[r] = (j0 + r) * output_bytes;
    }
    return offs;
}

/// The end of the most wide groups that leave the fewest outputs to the single-output path. A full
/// pool unit holds a multiple of 4 outputs, so a remainder of 2 is frequent. One wide group less
/// then leaves `panel_outputs + 2` outputs to the groups of `mr`.
fn wideGroupsEnd(out_features: usize) usize {
    const wide_max = out_features / panel_outputs;
    var wide = wide_max;
    // The single outputs of `w` wide groups repeat with a period of at most `mr` in `w`.
    var w = wide_max;
    while (w > 0 and wide_max - w + 1 < mr) {
        w -= 1;
        if ((out_features - w * panel_outputs) % mr < (out_features - wide * panel_outputs) % mr) {
            wide = w;
        }
    }
    const end = wide * panel_outputs;
    std.debug.assert(end <= out_features);
    std.debug.assert(out_features - end < mr * panel_outputs);
    return end;
}

/// Run every full `n`-output group from output `j0` up to output `end` through the panel path.
/// Return the first output after the last full group.
inline fn panelGroups(
    comptime opts: Options,
    comptime n: usize,
    inputs: []const f32,
    weight: Tensor,
    outs: []f32,
    shape: BatchShape,
    j0: usize,
    end: usize,
) usize {
    const output_bytes = (shape.in_features / blockWeights(opts)) * blockBytes(opts);
    std.debug.assert(j0 <= end);
    std.debug.assert(end <= @as(usize, @intCast(weight.shape[1])));

    var j = j0;
    while (j + n <= end) : (j += n) {
        const output_offs = groupOffsets(n, j, output_bytes);
        // The last group of this width has no next group to prefetch.
        const has_next = j + 2 * n <= end;
        const pf_offs = groupOffsets(n, j + n, output_bytes);
        std.debug.assert(pf_offs[0] == output_offs[0] + n * output_bytes);
        const entry = PanelEntry(opts, n);
        entry.run(inputs, weight.data, outs, shape, j, output_offs, pf_offs, has_next);
    }
    std.debug.assert(end - j < n);
    return j;
}

/// One `n`-output weight group against every batch row, in passes of `accumulator_rows` rows.
inline fn panelGroup(
    comptime opts: Options,
    comptime n: usize,
    inputs: []const f32,
    data: []const u8,
    outs: []f32,
    shape: BatchShape,
    j: usize,
    output_offs: [n]usize,
    pf_offs: [n]usize,
    has_next: bool,
) void {
    const bw = comptime blockWeights(opts);
    const kt = comptime tileWeights(opts);
    std.debug.assert(shape.batch > 1);
    std.debug.assert(shape.batch <= limits.step_rows_max);
    std.debug.assert(j + n <= shape.out_stride);
    std.debug.assert((shape.batch - 1) * shape.out_stride + j + n <= outs.len);

    var accs: Accumulators(n) = undefined;

    // `dequantTile` writes the first `tile` weights of each output before `accumulateTile` reads
    // them.
    var panel: Panel(n) align(32) = undefined;
    var pass0: usize = 0;
    while (pass0 < shape.batch) : (pass0 += accumulator_rows) {
        const rows = @min(accumulator_rows, shape.batch - pass0);
        std.debug.assert(rows > 0);
        std.debug.assert(pass0 + rows <= shape.batch);

        for (accs[0..rows]) |*acc| {
            acc.* = [_]Vec{@splat(0)} ** n;
        }

        // Each batch row sees the K tiles in ascending order, so a pass leaves the bits unchanged.
        var k0: usize = 0;
        var covered: usize = 0;
        while (k0 < shape.in_features) : (k0 += kt) {
            const tile = @min(kt, shape.in_features - k0);
            std.debug.assert(tile % bw == 0);
            covered += tile;

            const blk0 = k0 / bw;
            dequantTile(opts, n, &panel, data, output_offs, pf_offs, has_next, blk0, tile / bw);

            var b: usize = 0;
            while (b + b_tile <= rows) : (b += b_tile) {
                accumulateTile(
                    n,
                    b_tile,
                    &panel,
                    inputs,
                    shape.in_features,
                    k0,
                    tile,
                    pass0,
                    b,
                    &accs,
                );
            }

            // The rows under one tile take the widest tile that fits, so that each row of a
            // small batch does not sweep the panel alone.
            std.debug.assert(rows - b < b_tile);
            comptime var nb: usize = b_tile - 1;
            inline while (nb > 0) : (nb -= 1) {
                if (rows - b >= nb) {
                    const in_f = shape.in_features;
                    accumulateTile(n, nb, &panel, inputs, in_f, k0, tile, pass0, b, &accs);
                    b += nb;
                }
            }
            std.debug.assert(b == rows);
        }
        std.debug.assert(covered == shape.in_features);

        for (0..rows) |b| {
            const sums = lane_tree.transposeAdd(n, accs[b]);
            inline for (0..n) |r| {
                outs[(pass0 + b) * shape.out_stride + j + r] = sums[r];
            }
        }
    }
}

/// `panelGroup` of one weight type, prefetch mode, and group width, as its own function. Inlined
/// into the B = 1 entry, the panel gives that entry a large stack frame.
fn PanelEntry(comptime opts: Options, comptime n: usize) type {
    return struct {
        noinline fn run(
            inputs: []const f32,
            data: []const u8,
            outs: []f32,
            shape: BatchShape,
            j: usize,
            output_offs: [n]usize,
            pf_offs: [n]usize,
            has_next: bool,
        ) void {
            panelGroup(opts, n, inputs, data, outs, shape, j, output_offs, pf_offs, has_next);
        }
    };
}

/// Widen `n_blk` blocks of the `n` outputs into `panel` with the `w` of `blockAdd`.
inline fn dequantTile(
    comptime opts: Options,
    comptime n: usize,
    panel: *Panel(n),
    data: []const u8,
    output_offs: [n]usize,
    pf_offs: [n]usize,
    has_next: bool,
    blk0: usize,
    n_blk: usize,
) void {
    const bw = comptime blockWeights(opts);
    const bb = comptime blockBytes(opts);
    std.debug.assert(n_blk * bw <= k_tile);
    if (opts.prefetch and has_next) {
        std.debug.assert(pf_offs[n - 1] + (blk0 + n_blk) * bb <= data.len);
    }
    std.debug.assert(output_offs[n - 1] + (blk0 + n_blk) * bb <= data.len);

    for (0..n_blk) |t| {
        const blk_off = (blk0 + t) * bb;
        inline for (0..n) |r| {
            if (opts.prefetch and has_next) {
                prefetchBlock(opts, data, pf_offs[r] + blk_off);
            }

            const at = output_offs[r] + blk_off;
            const scale_v = blockScale(data, at + scaleOffset(opts));
            const dst = panel[r][t * bw ..][0..bw];
            switch (opts.dtype) {
                .iq2_xxs => iq2xxsBlockWeights(data, at, scale_v, dst),
                .q6_k => q6kBlockWeights(data, at, scale_v, dst),
                .q4_k, .q5_k => kquantBlockWeights(opts, data, at, scale_v, dst),
                else => inline for (0..bw / lanes) |v| {
                    dst[v * lanes ..][0..lanes].* = switch (opts.dtype) {
                        .q8_0, .q4_0, .iq4_nl => quarterWeights(opts, data, at, scale_v, v),
                        .q2_0 => q20Eighth(data, at, scale_v, v),
                        else => comptime unreachable,
                    };
                },
            }
        }
    }
}

/// Add the products of one panel tile for `nb` batch rows of a pass into their accumulators.
inline fn accumulateTile(
    comptime n: usize,
    comptime nb: usize,
    panel: *const Panel(n),
    inputs: []const f32,
    in_features: usize,
    k0: usize,
    tile: usize,
    pass0: usize,
    b0: usize,
    accs: *Accumulators(n),
) void {
    std.debug.assert(tile <= k_tile);
    std.debug.assert(k0 + tile <= in_features);
    std.debug.assert(tile % lanes == 0);
    std.debug.assert((pass0 + b0 + nb) * in_features <= inputs.len);
    std.debug.assert(b0 + nb <= accs.len);

    var acc: [nb][n]Vec = undefined;
    inline for (0..nb) |bi| {
        acc[bi] = accs[b0 + bi];
    }

    var k: usize = 0;
    while (k < tile) : (k += lanes) {
        var x: [nb]Vec = undefined;
        inline for (0..nb) |bi| {
            x[bi] = inputs[(pass0 + b0 + bi) * in_features + k0 + k ..][0..lanes].*;
        }

        inline for (0..n) |r| {
            const w: Vec = panel[r][k..][0..lanes].*;
            inline for (0..nb) |bi| {
                acc[bi][r] = @mulAdd(Vec, w, x[bi], acc[bi][r]);
            }
        }
    }

    inline for (0..nb) |bi| {
        accs[b0 + bi] = acc[bi];
    }
}

/// One input row against one 4-output weight group, the register-blocked core.
/// With `opts.prefetch` and `has_next`, each iteration stages the next group's matching block.
inline fn groupPass(
    comptime opts: Options,
    input: []const f32,
    data: []const u8,
    output_offs: [mr]usize,
    pf_offs: [mr]usize,
    has_next: bool,
    n_blocks: usize,
) [mr]f32 {
    const bw = comptime blockWeights(opts);
    const bb = comptime blockBytes(opts);
    std.debug.assert(input.len == n_blocks * bw);
    std.debug.assert(output_offs[mr - 1] + n_blocks * bb <= data.len);
    if (opts.prefetch and has_next) std.debug.assert(pf_offs[mr - 1] + n_blocks * bb <= data.len);

    var acc = [_]Vec{@splat(0)} ** mr;

    var blk: usize = 0;
    while (blk < n_blocks) : (blk += 1) {
        const blk_off_in_output = blk * bb;

        // Prefetch the matching block of the next group.
        if (opts.prefetch and has_next) {
            inline for (0..mr) |r| {
                prefetchBlock(opts, data, pf_offs[r] + blk_off_in_output);
            }
        }

        if (opts.dtype == .q2_0) {
            const x = input[blk * bw ..][0..bw];
            acc = groupBlockQ20(x, data, output_offs, blk_off_in_output, acc);
            continue;
        }

        if (opts.dtype == .iq2_xxs) {
            const x = input[blk * bw ..][0..bw];
            acc = iq2xxsBlockAdd(mr, x, data, output_offs, blk_off_in_output, acc);
            continue;
        }

        if (opts.dtype == .q6_k) {
            const x = input[blk * bw ..][0..bw];
            acc = q6kBlockAdd(mr, x, data, output_offs, blk_off_in_output, acc);
            continue;
        }

        if (opts.dtype == .q4_k or opts.dtype == .q5_k) {
            const x = input[blk * bw ..][0..bw];
            acc = kquantBlockAdd(opts, mr, x, data, output_offs, blk_off_in_output, acc);
            continue;
        }

        var x: [bw / lanes]Vec = undefined;
        inline for (0..bw / lanes) |v| {
            x[v] = input[blk * bw + v * lanes ..][0..lanes].*;
        }

        inline for (0..mr) |r| {
            acc[r] = blockAdd(opts, data, output_offs[r] + blk_off_in_output, x, acc[r]);
        }
    }

    const sums: [lanes]f32 = lane_tree.transposeAdd(mr, acc);
    return sums[0..mr].*;
}

/// Add one Q2_0 block of each output of a 4-output group into its accumulator, eighth by eighth.
/// Each accumulator adds its eighths in the order of `blockStepQ20`, so the bits match.
inline fn groupBlockQ20(
    x: *const [64]f32,
    data: []const u8,
    output_offs: [mr]usize,
    blk_off: usize,
    acc: [mr]Vec,
) [mr]Vec {
    std.debug.assert(output_offs[mr - 1] + blk_off + 18 <= data.len);
    var scale_v: [mr]Vec = undefined;
    inline for (0..mr) |r| {
        scale_v[r] = blockScale(data, output_offs[r] + blk_off);
    }

    // With the eighth outside, one input vector is live at a time. Eight live input vectors and
    // four scales spill on 16 vector registers.
    var a = acc;
    inline for (0..8) |e| {
        const xv: Vec = x[e * lanes ..][0..lanes].*;
        inline for (0..mr) |r| {
            const w = q20Eighth(data, output_offs[r] + blk_off, scale_v[r], e);
            a[r] = @mulAdd(Vec, w, xv, a[r]);
        }
    }
    return a;
}

/// One tail output.
inline fn outputPass(
    comptime opts: Options,
    input: []const f32,
    data: []const u8,
    output_off: usize,
    n_blocks: usize,
) f32 {
    const bw = comptime blockWeights(opts);
    const bb = comptime blockBytes(opts);
    std.debug.assert(input.len == n_blocks * bw);
    std.debug.assert(output_off + n_blocks * bb <= data.len);

    var acc: Vec = @splat(0);
    var blk: usize = 0;
    while (blk < n_blocks) : (blk += 1) {
        var x: [bw / lanes]Vec = undefined;
        inline for (0..bw / lanes) |v| {
            x[v] = input[blk * bw + v * lanes ..][0..lanes].*;
        }
        acc = blockAdd(opts, data, output_off + blk * bb, x, acc);
    }

    return lane_tree.laneSum(acc);
}

/// Add one block of one output against its inputs `x` into `acc`, by the weight type.
inline fn blockAdd(
    comptime opts: Options,
    data: []const u8,
    blk_off: usize,
    x: [blockWeights(opts) / lanes]Vec,
    acc: Vec,
) Vec {
    return switch (opts.dtype) {
        .q8_0, .q4_0, .iq4_nl => blockStep(opts, data, blk_off, x, acc),
        .q2_0 => blockStepQ20(data, blk_off, x, acc),
        .iq2_xxs => {
            const xs: [256]f32 = @bitCast(x);
            return iq2xxsBlockAdd(1, &xs, data, .{0}, blk_off, .{acc})[0];
        },
        .q6_k => {
            const xs: [256]f32 = @bitCast(x);
            return q6kBlockAdd(1, &xs, data, .{0}, blk_off, .{acc})[0];
        },
        .q4_k, .q5_k => {
            const xs: [256]f32 = @bitCast(x);
            return kquantBlockAdd(opts, 1, &xs, data, .{0}, blk_off, .{acc})[0];
        },
        else => comptime unreachable,
    };
}

/// Prefetch the lines of the block at `at`. A Q4_0, Q2_0, or IQ4_NL block prefetches only when it
/// is the first block that starts in its line, so each line of an output takes one prefetch. A
/// block over one line also prefetches the line of each further step of 64 bytes.
inline fn prefetchBlock(comptime opts: Options, data: []const u8, at: usize) void {
    const addr = &data[at];
    const once_per_line = switch (opts.dtype) {
        .q8_0, .iq2_xxs, .q4_k, .q5_k, .q6_k => false,
        .q4_0, .q2_0, .iq4_nl => true,
        else => comptime unreachable,
    };
    const steps = comptime (blockBytes(opts) - 1) / prefetch_line_bytes;
    comptime std.debug.assert((steps > 0) == (blockWeights(opts) == 256));
    inline for (1..steps + 1) |step| {
        const next = &data[at + step * prefetch_line_bytes];
        @prefetch(next, .{ .rw = .read, .locality = 0, .cache = .data });
    }
    if (once_per_line) {
        comptime std.debug.assert(blockBytes(opts) < prefetch_line_bytes);
    }
    if (once_per_line and @intFromPtr(addr) % prefetch_line_bytes >= blockBytes(opts)) {
        return;
    }
    @prefetch(addr, .{ .rw = .read, .locality = 0, .cache = .data });
}

/// Add one Q8_0, Q4_0, or IQ4_NL block of one output against the 32 inputs `x` into `acc`, with
/// the `w` of `quarterWeights`.
inline fn blockStep(
    comptime opts: Options,
    data: []const u8,
    blk_off: usize,
    x: [4]Vec,
    acc: Vec,
) Vec {
    std.debug.assert(blk_off + blockBytes(opts) <= data.len);
    const scale_v = blockScale(data, blk_off);
    var a = acc;
    inline for (0..4) |q| {
        a = @mulAdd(Vec, quarterWeights(opts, data, blk_off, scale_v, q), x[q], a);
    }
    return a;
}

/// Add one Q2_0 block of one output against the 64 inputs `x` into `acc`, with the `w` of
/// `q20Eighth`.
inline fn blockStepQ20(data: []const u8, blk_off: usize, x: [8]Vec, acc: Vec) Vec {
    std.debug.assert(blk_off + 18 <= data.len);
    const scale_v = blockScale(data, blk_off);
    var a = acc;
    inline for (0..8) |e| {
        a = @mulAdd(Vec, q20Eighth(data, blk_off, scale_v, e), x[e], a);
    }
    return a;
}

/// The f32 scale at `blk_off`, in every lane. A scalar f16 bitcast lowers to an insert into a
/// live register, a false dependency on an accumulator, so a broadcast of the u16 writes the
/// whole register.
inline fn blockScale(data: []const u8, blk_off: usize) Vec {
    const bits: @Vector(lanes, u16) = @splat(std.mem.readInt(u16, data[blk_off..][0..2], .little));
    const halves: @Vector(lanes, f16) = @bitCast(bits);
    return @floatCast(halves);
}

/// The byte offset of the f16 scale in a block of `opts.dtype` weights. Every type but Q6_K leads
/// its block with the scale.
fn scaleOffset(comptime opts: Options) usize {
    return if (opts.dtype == .q6_k) q6k_d else 0;
}

/// The 8 weights `w` of quarter `q` of the block at `blk_off`. The panel and the B = 1 path take
/// this one expression.
inline fn scaledQuarter(data: []const u8, blk_off: usize, scale_v: Vec, comptime q: usize) Vec {
    const arr: [lanes]i8 = @bitCast(data[blk_off + 2 + q * lanes ..][0..lanes].*);
    return scale_v * @as(Vec, @floatFromInt(@as(VecI8, arr)));
}

/// The 8 weights `w` of quarter `q` of the Q8_0, Q4_0, or IQ4_NL block at `blk_off`.
inline fn quarterWeights(
    comptime opts: Options,
    data: []const u8,
    blk_off: usize,
    scale_v: Vec,
    comptime q: usize,
) Vec {
    return switch (opts.dtype) {
        .q8_0 => scaledQuarter(data, blk_off, scale_v, q),
        .q4_0 => q40Quarter(data, blk_off, scale_v, q),
        .iq4_nl => iq4nlQuarter(data, blk_off, scale_v, q),
        else => comptime unreachable,
    };
}

/// The 8 weights `w` of quarter `q` of the Q4_0 block at `blk_off`. The panel and the B = 1 path
/// take this one expression. Weight i < 16 has the low nibble of `qs[i]`, and weight i + 16 the
/// high nibble. So quarters 0 and 2 read bytes 0 to 7, and quarters 1 and 3 read bytes 8 to 15.
inline fn q40Quarter(data: []const u8, blk_off: usize, scale_v: Vec, comptime q: usize) Vec {
    const bytes: @Vector(lanes, u8) = data[blk_off + 2 + (q % 2) * lanes ..][0..lanes].*;
    const word: @Vector(lanes, u32) = bytes;
    const nibbles = if (q < 2) word & @as(@Vector(lanes, u32), @splat(0x0f)) else word >> @splat(4);
    // The signed conversion is one instruction on AVX2. The unsigned one is not.
    const c: Vec = @floatFromInt(@as(@Vector(lanes, i32), @bitCast(nibbles)));
    // The f16 scale times 8 is exact in f32, so the bias adds no rounding.
    const bias = scale_v * @as(Vec, @splat(-8));
    return @mulAdd(Vec, c, scale_v, bias);
}

/// The 8 weights `w` of eighth `e` of the Q2_0 block at `blk_off`. The panel and the B = 1 path
/// take this one expression. Weight j has the code `(qs[j / 4] >> 2 * (j % 4)) & 3`, so lane i
/// shifts the little-endian u32 at byte `2 + 2 * e` by 2 * i.
inline fn q20Eighth(data: []const u8, blk_off: usize, scale_v: Vec, comptime e: usize) Vec {
    // A u32 broadcast loads from memory in one instruction, and a u16 broadcast needs a general
    // register. The u32 of eighth 7 starts 2 bytes early and shifts 16 more to stay in the block.
    const early = if (e == 7) 2 else 0;
    const base: @Vector(lanes, u5) = .{ 0, 2, 4, 6, 8, 10, 12, 14 };
    const shifts = base + @as(@Vector(lanes, u5), @splat(8 * early));
    const bits = std.mem.readInt(u32, data[blk_off + 2 + 2 * e - early ..][0..4], .little);
    const word: @Vector(lanes, u32) = @splat(bits);
    const mask: @Vector(lanes, u32) = @splat(3);
    const codes: @Vector(lanes, i32) = @bitCast((word >> shifts) & mask);
    // The signed conversion is one instruction on AVX2. The unsigned one is not.
    const c: Vec = @floatFromInt(codes);
    return @mulAdd(Vec, c, scale_v, -scale_v);
}

/// The 8 weights `w` of quarter `q` of the IQ4_NL block at `blk_off`. By the index map of
/// `quant_decode`, weight i has nibble i / 16 of `qs[i % 16]`, the layout of Q4_0. The level of a
/// nibble is format data, so each lane loads it from the table.
inline fn iq4nlQuarter(data: []const u8, blk_off: usize, scale_v: Vec, comptime q: usize) Vec {
    const bytes = data[blk_off + 2 + (q % 2) * lanes ..][0..lanes];
    var levels: [lanes]f32 = undefined;
    inline for (0..lanes) |l| {
        const code: u4 = @truncate(if (q < 2) bytes[l] else bytes[l] >> 4);
        levels[l] = iq4nl_levels_f32[code];
    }
    return scale_v * @as(Vec, levels);
}

/// Group `g` of the IQ2_XXS block at `blk_off`, with the block scale `scale_v`.
inline fn iq2xxsGroup(data: []const u8, blk_off: usize, g: usize, scale_v: Vec) Iq2Group {
    std.debug.assert(g < 8);
    const group = data[blk_off + 2 + 8 * g ..][0..8];
    const word = std.mem.readInt(u32, group[4..8], .little);
    const odd: f32 = @floatFromInt(2 * (word >> 28) + 1);
    return .{
        .grid_bytes = group[0..4].*,
        .word = word,
        .scale_v = scale_v * @as(Vec, @splat(odd * 0.125)),
    };
}

/// The 8 weights `w` of grid index byte `b` of an IQ2_XXS group, position j in lane j. The panel
/// and the B = 1 path take this one expression.
inline fn iq2xxsRun(group: Iq2Group, comptime b: u2) Vec {
    const field: u7 = @truncate(group.word >> (7 * @as(u5, b)));
    const signs: @Vector(lanes, u8) = @splat(quant_decode.ksign(field));
    const position_bits: @Vector(lanes, u8) = .{ 1, 2, 4, 8, 16, 32, 64, 128 };
    const minus = (signs & position_bits) != @as(@Vector(lanes, u8), @splat(0));
    const magnitudes: @Vector(lanes, u8) = quant_decode.iq2xxs_grid[group.grid_bytes[b]];
    // The signed conversion is one instruction on AVX2. The unsigned one is not.
    const m: Vec = @floatFromInt(@as(@Vector(lanes, i32), magnitudes));
    return @select(f32, minus, -m, m) * group.scale_v;
}

/// Write the 256 weights `w` of the IQ2_XXS block at `blk_off` into `dst`.
inline fn iq2xxsBlockWeights(data: []const u8, blk_off: usize, scale_v: Vec, dst: *[256]f32) void {
    std.debug.assert(blk_off + 66 <= data.len);
    for (0..8) |g| {
        const group = iq2xxsGroup(data, blk_off, g, scale_v);
        inline for (0..4) |b| {
            dst[(4 * g + b) * lanes ..][0..lanes].* = iq2xxsRun(group, b);
        }
    }
}

/// Add one IQ2_XXS block of each of `m` outputs into its accumulator, run by run in ascending
/// order. Each input vector loads once for the `m` outputs.
inline fn iq2xxsBlockAdd(
    comptime m: usize,
    x: *const [256]f32,
    data: []const u8,
    output_offs: [m]usize,
    blk_off: usize,
    acc: [m]Vec,
) [m]Vec {
    std.debug.assert(output_offs[m - 1] + blk_off + 66 <= data.len);
    var scale_v: [m]Vec = undefined;
    inline for (0..m) |r| {
        scale_v[r] = blockScale(data, output_offs[r] + blk_off);
    }

    var a = acc;
    for (0..8) |g| {
        var groups: [m]Iq2Group = undefined;
        inline for (0..m) |r| {
            groups[r] = iq2xxsGroup(data, output_offs[r] + blk_off, g, scale_v[r]);
        }

        inline for (0..4) |b| {
            const xv: Vec = x[(4 * g + b) * lanes ..][0..lanes].*;
            inline for (0..m) |r| {
                a[r] = @mulAdd(Vec, iq2xxsRun(groups[r], b), xv, a[r]);
            }
        }
    }
    return a;
}

/// `d * s` of run `run` of the Q6_K block at `blk_off` in every lane, with the scale `d_v`.
inline fn q6kRunScale(data: []const u8, blk_off: usize, d_v: Vec, comptime run: usize) Vec {
    const s: i8 = @bitCast(data[blk_off + q6k_scales + q6k_run_places[run].scale]);
    return d_v * @as(Vec, @splat(@as(f32, @floatFromInt(s))));
}

/// The 8 weights `w` of vector `v` of the Q6_K block at `blk_off`, weights `8 * v` to `8 * v + 7`.
/// `run_scale` is the `q6kRunScale` of run `v / 2`. The panel and the B = 1 path take this one
/// expression.
inline fn q6kVector(data: []const u8, blk_off: usize, run_scale: Vec, comptime v: usize) Vec {
    const place = q6k_run_places[v / 2];
    const at = blk_off + (v % 2) * lanes;
    const ql: @Vector(lanes, u8) = data[at + place.ql_byte ..][0..lanes].*;
    const qh: @Vector(lanes, u8) = data[at + q6k_qh + place.qh_byte ..][0..lanes].*;
    const ql_shift: @Vector(lanes, u3) = @splat(4 * @as(u3, place.ql_nibble));
    const qh_shift: @Vector(lanes, u3) = @splat(place.qh_shift);
    const low = (ql >> ql_shift) & @as(@Vector(lanes, u8), @splat(0x0f));
    const high = (qh >> qh_shift) & @as(@Vector(lanes, u8), @splat(3));
    const code: @Vector(lanes, i32) = low | (high << @as(@Vector(lanes, u3), @splat(4)));
    // The signed conversion is one instruction on AVX2. The unsigned one is not.
    const level: Vec = @floatFromInt(code - @as(@Vector(lanes, i32), @splat(32)));
    return run_scale * level;
}

/// Write the 256 weights `w` of the Q6_K block at `blk_off` into `dst`, with the scale `d_v`.
inline fn q6kBlockWeights(data: []const u8, blk_off: usize, d_v: Vec, dst: *[256]f32) void {
    std.debug.assert(blk_off + q6k_d + 2 <= data.len);
    inline for (0..16) |run| {
        const run_scale = q6kRunScale(data, blk_off, d_v, run);
        inline for (2 * run..2 * run + 2) |v| {
            dst[v * lanes ..][0..lanes].* = q6kVector(data, blk_off, run_scale, v);
        }
    }
}

/// Add one Q6_K block of each of `m` outputs into its accumulator, vector by vector in ascending
/// order. Each input vector loads once for the `m` outputs.
inline fn q6kBlockAdd(
    comptime m: usize,
    x: *const [256]f32,
    data: []const u8,
    output_offs: [m]usize,
    blk_off: usize,
    acc: [m]Vec,
) [m]Vec {
    std.debug.assert(output_offs[m - 1] + blk_off + q6k_d + 2 <= data.len);
    var d_v: [m]Vec = undefined;
    inline for (0..m) |r| {
        d_v[r] = blockScale(data, output_offs[r] + blk_off + q6k_d);
    }

    var a = acc;
    inline for (0..16) |run| {
        var run_scale: [m]Vec = undefined;
        inline for (0..m) |r| {
            run_scale[r] = q6kRunScale(data, output_offs[r] + blk_off, d_v[r], run);
        }

        inline for (2 * run..2 * run + 2) |v| {
            const xv: Vec = x[v * lanes ..][0..lanes].*;
            inline for (0..m) |r| {
                const w = q6kVector(data, output_offs[r] + blk_off, run_scale[r], v);
                a[r] = @mulAdd(Vec, w, xv, a[r]);
            }
        }
    }
    return a;
}

/// The vectors of sub-block `s` of the Q4_K or Q5_K block at `blk_off`, with the scales `d_v` and
/// `dmin_v`. The scale and the min come from `q4kScaleMin` once per sub-block.
inline fn kquantSub(
    data: []const u8,
    blk_off: usize,
    d_v: Vec,
    dmin_v: Vec,
    comptime s: usize,
) KquantSub {
    const scales = data[blk_off + quant_decode.kquant_scales_at ..][0..12];
    const pair = quant_decode.q4kScaleMin(scales, q4k_sub_places[s].sub_block);
    const scale: f32 = @floatFromInt(pair.scale);
    const min: f32 = @floatFromInt(pair.min);
    return .{
        .scale_v = d_v * @as(Vec, @splat(scale)),
        .neg_min_v = -(dmin_v * @as(Vec, @splat(min))),
    };
}

/// The 8 weights `w` of vector `v` of the Q4_K or Q5_K block at `blk_off`, weights `8 * v` to
/// `8 * v + 7`. `sub` is the `kquantSub` of sub-block `v / 4`. The panel and the B = 1 path take
/// this one expression.
inline fn kquantVector(
    comptime opts: Options,
    data: []const u8,
    blk_off: usize,
    sub: KquantSub,
    comptime v: usize,
) Vec {
    const lane0 = (v % 4) * lanes;
    const low_place = switch (opts.dtype) {
        .q4_k => q4k_sub_places[v / 4],
        .q5_k => q5k_sub_places[v / 4].low,
        else => comptime unreachable,
    };
    const qs_at = if (opts.dtype == .q4_k) quant_decode.q4k_qs_at else quant_decode.q5k_qs_at;
    const qs: @Vector(lanes, u8) = data[blk_off + qs_at + low_place.qs_byte + lane0 ..][0..lanes].*;
    const nibble_shift: @Vector(lanes, u3) = @splat(4 * @as(u3, low_place.nibble));
    var code = (qs >> nibble_shift) & @as(@Vector(lanes, u8), @splat(0x0f));
    if (opts.dtype == .q5_k) {
        const place = q5k_sub_places[v / 4];
        const qh_at = blk_off + quant_decode.q5k_qh_at + place.qh_byte + lane0;
        const qh: @Vector(lanes, u8) = data[qh_at..][0..lanes].*;
        const bit_shift: @Vector(lanes, u3) = @splat(place.qh_bit);
        const high = (qh >> bit_shift) & @as(@Vector(lanes, u8), @splat(1));
        code |= high << @as(@Vector(lanes, u3), @splat(4));
    }
    // The signed conversion is one instruction on AVX2. The unsigned one is not.
    const c: Vec = @floatFromInt(@as(@Vector(lanes, i32), code));
    return @mulAdd(Vec, c, sub.scale_v, sub.neg_min_v);
}

/// Write the 256 weights `w` of the Q4_K or Q5_K block at `blk_off` into `dst`, with the scale
/// `d_v`.
inline fn kquantBlockWeights(
    comptime opts: Options,
    data: []const u8,
    blk_off: usize,
    d_v: Vec,
    dst: *[256]f32,
) void {
    std.debug.assert(blk_off + blockBytes(opts) <= data.len);
    const dmin_v = blockScale(data, blk_off + 2);
    inline for (0..8) |s| {
        const sub = kquantSub(data, blk_off, d_v, dmin_v, s);
        inline for (4 * s..4 * s + 4) |v| {
            dst[v * lanes ..][0..lanes].* = kquantVector(opts, data, blk_off, sub, v);
        }
    }
}

/// Add one Q4_K or Q5_K block of each of `m` outputs into its accumulator, vector by vector in
/// ascending order. Each input vector loads once for the `m` outputs.
inline fn kquantBlockAdd(
    comptime opts: Options,
    comptime m: usize,
    x: *const [256]f32,
    data: []const u8,
    output_offs: [m]usize,
    blk_off: usize,
    acc: [m]Vec,
) [m]Vec {
    std.debug.assert(output_offs[m - 1] + blk_off + blockBytes(opts) <= data.len);
    var d_v: [m]Vec = undefined;
    var dmin_v: [m]Vec = undefined;
    inline for (0..m) |r| {
        d_v[r] = blockScale(data, output_offs[r] + blk_off);
        dmin_v[r] = blockScale(data, output_offs[r] + blk_off + 2);
    }

    var a = acc;
    inline for (0..8) |s| {
        var sub: [m]KquantSub = undefined;
        inline for (0..m) |r| {
            sub[r] = kquantSub(data, output_offs[r] + blk_off, d_v[r], dmin_v[r], s);
        }

        inline for (4 * s..4 * s + 4) |v| {
            const xv: Vec = x[v * lanes ..][0..lanes].*;
            inline for (0..m) |r| {
                const w = kquantVector(opts, data, output_offs[r] + blk_off, sub[r], v);
                a[r] = @mulAdd(Vec, w, xv, a[r]);
            }
        }
    }
    return a;
}

// -- tests ------------------------------------------------------------------

/// Fill `w_data` with scale 1.0 and a repeating i8 pattern. The `simd` and `simd_pf` tests share
/// it.
pub fn fillTestWeight(
    w_data: []u8,
    in_features: usize,
    out_features: usize,
    output_bytes: usize,
) void {
    for (0..out_features) |j| {
        const off = j * output_bytes;
        var blk: usize = 0;
        while (blk < in_features / 32) : (blk += 1) {
            const blk_off = off + blk * 34;
            std.mem.writeInt(u16, w_data[blk_off..][0..2], 0x3c00, .little);
            var i: usize = 0;
            while (i < 32) : (i += 1) {
                const v_i32: i32 = @as(i32, @intCast((j + blk * 32 + i) % 13)) - 6;
                const v: i8 = @intCast(v_i32);
                w_data[blk_off + 2 + i] = @bitCast(v);
            }
        }
    }
}

/// Fill `w_data` with Q2_0 blocks of random signed f16 scales and random code bytes, so that every
/// code and both signs of the scale reach the kernels. The `simd` and `simd_pf` tests share it.
pub fn fillTestWeightQ20(
    r: std.Random,
    w_data: []u8,
    in_features: usize,
    out_features: usize,
) void {
    std.debug.assert(in_features % 64 == 0);
    fillRandomBlocks(r, w_data, out_features * (in_features / 64), 18, 0);
}

/// Fill `w_data` with Q4_0 blocks in the way of `fillTestWeightQ20`, so that every nibble and both
/// signs of the scale reach the kernels. The `simd` and `simd_pf` tests share it.
pub fn fillTestWeightQ40(
    r: std.Random,
    w_data: []u8,
    in_features: usize,
    out_features: usize,
) void {
    std.debug.assert(in_features % 32 == 0);
    const n_blocks = out_features * (in_features / 32);
    fillRandomBlocks(r, w_data, n_blocks, 18, 0);

    // Blocks 2 and 3 take the largest f16 scale of each sign, so the top of the scale range
    // reaches the exact form `@mulAdd(c, scale, -8 * scale)`.
    if (n_blocks > 3) {
        std.mem.writeInt(u16, w_data[2 * 18 ..][0..2], 0x7bff, .little);
        std.mem.writeInt(u16, w_data[3 * 18 ..][0..2], 0xfbff, .little);
    }
}

/// Fill `n_blocks` blocks of `block_bytes` bytes, an f16 scale at byte `scale_at` and random
/// bytes. Every block type of this file except Q8_0 takes any byte outside the scale.
fn fillRandomBlocks(
    r: std.Random,
    w_data: []u8,
    n_blocks: usize,
    block_bytes: usize,
    scale_at: usize,
) void {
    std.debug.assert(n_blocks > 0);
    std.debug.assert(block_bytes > 2);
    std.debug.assert(scale_at + 2 <= block_bytes);
    std.debug.assert(w_data.len >= n_blocks * block_bytes);

    r.bytes(w_data[0 .. n_blocks * block_bytes]);
    for (0..n_blocks) |blk| {
        const scale: f16 = @floatCast((r.float(f32) * 2 - 1) * 0.02);
        const at = blk * block_bytes + scale_at;
        std.mem.writeInt(u16, w_data[at..][0..2], @bitCast(scale), .little);
    }

    // Block 0 takes the scale 0 and block 1 the smallest subnormal f16, so the edges of the scale
    // widening reach every test.
    std.mem.writeInt(u16, w_data[scale_at..][0..2], 0x0000, .little);
    if (n_blocks > 1) {
        std.mem.writeInt(u16, w_data[block_bytes + scale_at ..][0..2], 0x0001, .little);
    }
}

/// Fill like `fillTestWeight`, then vary the f16 scale per block, so a scale mix-up between
/// blocks changes the bits.
fn fillScaledWeight(
    w_data: []u8,
    in_features: usize,
    out_features: usize,
    output_bytes: usize,
) void {
    fillTestWeight(w_data, in_features, out_features, output_bytes);
    for (0..out_features) |j| {
        for (0..in_features / 32) |blk| {
            const scale_bits: u16 = @intCast(0x3c00 + (j + blk) % 64);
            const at = j * output_bytes + blk * 34;
            std.mem.writeInt(u16, w_data[at..][0..2], scale_bits, .little);
        }
    }
}

/// The weight types of the tests that cover both quantized kernels.
const quant_types = [_]dtype.GgmlType{ .q8_0, .q4_0, .q2_0 };

/// The bytes of one output of `t` weights.
fn outputBytesOf(comptime t: dtype.GgmlType, in_features: usize) usize {
    return (in_features / dtype.blockSize(t)) * dtype.bytesPerBlock(t);
}

fn quantTensor(
    comptime t: dtype.GgmlType,
    w_data: []u8,
    in_features: usize,
    out_features: usize,
) Tensor {
    return .{
        .dtype = t,
        .n_dims = 2,
        .shape = .{ @intCast(in_features), @intCast(out_features), 0, 0 },
        .byte_stride = .{ @intCast(outputBytesOf(t, in_features)), 0, 0, 0 },
        .data = w_data,
    };
}

/// Fill a `t` weight with block scales that differ per block: the fixed pattern of
/// `fillScaledWeight` for Q8_0, and random blocks for the other types.
fn fillVariedWeight(
    comptime t: dtype.GgmlType,
    r: std.Random,
    w_data: []u8,
    in_features: usize,
    out_features: usize,
) void {
    switch (t) {
        .q8_0 => fillScaledWeight(w_data, in_features, out_features, outputBytesOf(t, in_features)),
        .q4_0 => fillTestWeightQ40(r, w_data, in_features, out_features),
        .q2_0 => fillTestWeightQ20(r, w_data, in_features, out_features),
        .iq2_xxs, .iq4_nl, .q6_k => {
            const n_blocks = out_features * (in_features / dtype.blockSize(t));
            const scale_at = scaleOffset(.{ .dtype = t });
            fillRandomBlocks(r, w_data, n_blocks, dtype.bytesPerBlock(t), scale_at);
        },
        .q4_k, .q5_k => {
            const n_blocks = out_features * (in_features / dtype.blockSize(t));
            const bb = dtype.bytesPerBlock(t);
            fillRandomBlocks(r, w_data, n_blocks, bb, 0);
            // The second f16 scale `dmin` takes random values of both signs, as `d` does.
            for (0..n_blocks) |blk| {
                const dmin: f16 = @floatCast((r.float(f32) * 2 - 1) * 0.02);
                std.mem.writeInt(u16, w_data[blk * bb + 2 ..][0..2], @bitCast(dmin), .little);
            }
        },
        else => comptime unreachable,
    }
}

/// The B = 1 entry of `K` for `t` weights.
fn linearOf(comptime K: type, comptime t: dtype.GgmlType) fn ([]const f32, Tensor, []f32) void {
    return switch (t) {
        .q8_0 => K.linearF32Q80,
        .q4_0 => K.linearF32Q40,
        .q2_0 => K.linearF32Q20,
        .iq2_xxs => K.linearF32Iq2Xxs,
        .iq4_nl => K.linearF32Iq4Nl,
        .q4_k => K.linearF32Q4K,
        .q5_k => K.linearF32Q5K,
        .q6_k => K.linearF32Q6K,
        else => comptime unreachable,
    };
}

/// The batch entry of `K` for `t` weights.
fn linearBatchOf(
    comptime K: type,
    comptime t: dtype.GgmlType,
) fn ([]const f32, Tensor, []f32, usize, usize) void {
    return switch (t) {
        .q8_0 => K.linearF32Q80Batch,
        .q4_0 => K.linearF32Q40Batch,
        .q2_0 => K.linearF32Q20Batch,
        .iq2_xxs => K.linearF32Iq2XxsBatch,
        .iq4_nl => K.linearF32Iq4NlBatch,
        .q4_k => K.linearF32Q4KBatch,
        .q5_k => K.linearF32Q5KBatch,
        .q6_k => K.linearF32Q6KBatch,
        else => comptime unreachable,
    };
}

/// Compare the batch entry of `K` for `t` weights against per-row calls for each batch size, and
/// check that the call leaves the stride gap untouched.
fn panelCheck(
    comptime K: type,
    comptime t: dtype.GgmlType,
    in_features: usize,
    out_features: usize,
    batches: []const usize,
) !void {
    const gpa = std.testing.allocator;
    const output_bytes = outputBytesOf(t, in_features);
    const gap: usize = 5;
    const out_stride = out_features + gap;
    const nan_bits: u32 = @bitCast(std.math.nan(f32));

    var max_batch: usize = 0;
    for (batches) |batch| {
        max_batch = @max(max_batch, batch);
    }

    const inputs = try gpa.alignedAlloc(f32, .of(f32), max_batch * in_features);
    defer gpa.free(inputs);

    // The buffer ends at the last block, so a Debug build traps a read past it.
    const w_data = try gpa.alignedAlloc(u8, .@"32", out_features * output_bytes);
    defer gpa.free(w_data);

    const outs = try gpa.alloc(f32, max_batch * out_stride);
    defer gpa.free(outs);

    const out_single = try gpa.alloc(f32, out_features);
    defer gpa.free(out_single);

    var prng = std.Random.DefaultPrng.init(0x5eed);
    for (inputs) |*x| {
        x.* = prng.random().float(f32) * 2.0 - 1.0;
    }

    fillVariedWeight(t, prng.random(), w_data, in_features, out_features);
    const w = quantTensor(t, w_data, in_features, out_features);

    for (batches) |batch| {
        @memset(outs, std.math.nan(f32));
        linearBatchOf(K, t)(inputs[0 .. batch * in_features], w, outs, batch, out_stride);
        for (0..batch) |b| {
            linearOf(K, t)(inputs[b * in_features ..][0..in_features], w, out_single);
            for (out_single, outs[b * out_stride ..][0..out_features]) |s, g| {
                try std.testing.expectEqual(@as(u32, @bitCast(s)), @as(u32, @bitCast(g)));
            }

            for (outs[b * out_stride + out_features ..][0..gap]) |g| {
                try std.testing.expectEqual(nan_bits, @as(u32, @bitCast(g)));
            }
        }
    }
}

test "linear_simd panel path equals per-row calls across K tiles" {
    // Two full K tiles and a 64-weight tail tile.
    const in_features: usize = 2 * k_tile + 64;

    // The last batch is two full passes and 2 rows. Eight consecutive large out sizes leave every
    // remainder of the wide group and both parities of the count of outputs after it.
    const batches = [_]usize{ 1, 2, 3, accumulator_rows, 2 * accumulator_rows + 2 };
    inline for (quant_types) |t| {
        inline for (.{ plain, prefetched }) |K| {
            for (0..8) |extra| {
                try panelCheck(K, t, in_features, 1032 + extra, &batches);
            }
        }
    }
}

test "linear_simd panel path on a K tile and one tail block of 32 weights" {
    inline for (.{ .q8_0, .q4_0 }) |t| {
        inline for (.{ plain, prefetched }) |K| {
            try panelCheck(K, t, k_tile + 32, panel_outputs + mr + 1, &.{ 2, 3, accumulator_rows });
        }
    }
}

test "linear_simd panel path on every small out size" {
    // Out sizes 1 to 25 cover fewer outputs than one group of `mr`, fewer than one wide group,
    // every remainder of the wide group, and every tail of 0 to 3 outputs after the groups of
    // `mr`.
    inline for (quant_types) |t| {
        inline for (.{ plain, prefetched }) |K| {
            for (1..26) |out_features| {
                try panelCheck(K, t, 1088, out_features, &.{ 2, 3 });
            }
        }
    }
}

test "linear_simd panel path of the IQ and K-quant types leaves the stride gap untouched" {
    // The K of IQ2_XXS and of the K-quants is a multiple of 256. The K of IQ4_NL ends in a tile of
    // 32 weights.
    const cases = [_]struct { t: dtype.GgmlType, in_features: usize }{
        .{ .t = .iq2_xxs, .in_features = 2304 },
        .{ .t = .iq4_nl, .in_features = 1184 },
        .{ .t = .q4_k, .in_features = 2048 },
        .{ .t = .q5_k, .in_features = 512 },
        .{ .t = .q6_k, .in_features = 2304 },
    };
    inline for (cases) |c| {
        inline for (.{ plain, prefetched }) |K| {
            for (1..26) |out_features| {
                try panelCheck(K, c.t, c.in_features, out_features, &.{ 2, 3 });
            }

            for (0..8) |extra| {
                const out_features = 2 * panel_outputs + mr + 1 + extra;
                try panelCheck(K, c.t, c.in_features, out_features, &.{ 1, 3, accumulator_rows });
            }
        }
    }
}

test "linear_simd panel path takes the widest step" {
    // A serve step holds every decode slot and a full prefill chunk.
    inline for (quant_types) |t| {
        inline for (.{ plain, prefetched }) |K| {
            try panelCheck(K, t, 1088, panel_outputs + mr + 1, &.{limits.step_rows_max});
        }
    }
}

test "linear_simd panel path on a last group with a tail" {
    // One wide group and one group of `mr` with no next group to prefetch, and a 1-output tail.
    inline for (quant_types) |t| {
        inline for (.{ plain, prefetched }) |K| {
            try panelCheck(K, t, 1088, panel_outputs + mr + 1, &.{ 2, 3 });
        }
    }
}

test "linear_simd gives an output the bits of the whole call in every output slice" {
    // The thread pool cuts the outputs of a weight into units, so this is the thread count rule.
    const gpa = std.testing.allocator;
    const in_features: usize = 1088;
    const out_features: usize = 37;
    const batches = [_]usize{ 1, 3 };

    const inputs = try gpa.alloc(f32, 3 * in_features);
    defer gpa.free(inputs);

    // Q8_0 takes the most bytes per output.
    const w_bytes = out_features * outputBytesOf(.q8_0, in_features);
    const w_data = try gpa.alignedAlloc(u8, .@"32", w_bytes);
    defer gpa.free(w_data);

    const outs_whole = try gpa.alloc(f32, 3 * out_features);
    defer gpa.free(outs_whole);

    const outs_cut = try gpa.alloc(f32, 3 * out_features);
    defer gpa.free(outs_cut);

    var prng = std.Random.DefaultPrng.init(0x5_11ce);
    fillSpread(prng.random(), inputs);

    inline for (quant_types) |t| {
        const output_bytes = outputBytesOf(t, in_features);
        const data = w_data[0 .. out_features * output_bytes];
        fillVariedWeight(t, prng.random(), data, in_features, out_features);
        const w = quantTensor(t, data, in_features, out_features);
        inline for (.{ plain, prefetched }) |K| {
            for (batches) |batch| {
                const in = inputs[0 .. batch * in_features];
                linearBatchOf(K, t)(in, w, outs_whole, batch, out_features);
                // Units of 1 to 9 outputs cut every group width at every offset.
                for (1..10) |unit| {
                    @memset(outs_cut, std.math.nan(f32));
                    var j0: usize = 0;
                    while (j0 < out_features) : (j0 += unit) {
                        const n = @min(unit, out_features - j0);
                        const part_data = data[j0 * output_bytes ..][0 .. n * output_bytes];
                        const part = quantTensor(t, part_data, in_features, n);
                        const part_outs = outs_cut[j0..];
                        linearBatchOf(K, t)(in, part, part_outs, batch, out_features);
                    }
                    const n_all = batch * out_features;
                    for (outs_whole[0..n_all], outs_cut[0..n_all]) |a, b| {
                        try std.testing.expectEqual(@as(u32, @bitCast(a)), @as(u32, @bitCast(b)));
                    }
                }
            }
        }
    }
}

test "linear_simd wideGroupsEnd leaves the fewest single outputs and keeps the most wide groups" {
    for (0..200) |n| {
        const end = wideGroupsEnd(n);
        try std.testing.expect(n - end < mr * panel_outputs);

        // The model tries every count of whole wide groups. The fewest single outputs win, and a
        // tie goes to the most wide groups.
        var best: usize = 0;
        var wide: usize = 0;
        while (wide * panel_outputs <= n) : (wide += 1) {
            const singles = (n - wide * panel_outputs) % mr;
            if (wide == 0 or singles <= (n - best * panel_outputs) % mr) {
                best = wide;
            }
        }
        try std.testing.expectEqual(best * panel_outputs, end);
    }
}

test "linear_simd plain and prefetched give the same bits at every batch size" {
    const gpa = std.testing.allocator;
    const in_features: usize = 1088;
    const out_features: usize = 1037;
    const batches = [_]usize{ 1, 3, 64 };

    const inputs = try gpa.alignedAlloc(f32, .of(f32), 64 * in_features);
    defer gpa.free(inputs);

    // Q8_0 takes the most bytes per output.
    const w_bytes = out_features * outputBytesOf(.q8_0, in_features);
    const w_data = try gpa.alignedAlloc(u8, .@"32", w_bytes);
    defer gpa.free(w_data);

    const outs_plain = try gpa.alloc(f32, 64 * out_features);
    defer gpa.free(outs_plain);

    const outs_pf = try gpa.alloc(f32, 64 * out_features);
    defer gpa.free(outs_pf);

    var prng = std.Random.DefaultPrng.init(0xbeef);
    for (inputs) |*x| {
        x.* = prng.random().float(f32) * 2.0 - 1.0;
    }

    inline for (quant_types) |t| {
        const data = w_data[0 .. out_features * outputBytesOf(t, in_features)];
        fillVariedWeight(t, prng.random(), data, in_features, out_features);
        const w = quantTensor(t, data, in_features, out_features);

        for (batches) |batch| {
            const n = batch * out_features;
            const in = inputs[0 .. batch * in_features];
            linearBatchOf(plain, t)(in, w, outs_plain, batch, out_features);
            linearBatchOf(prefetched, t)(in, w, outs_pf, batch, out_features);
            for (outs_plain[0..n], outs_pf[0..n]) |a, b| {
                try std.testing.expectEqual(@as(u32, @bitCast(a)), @as(u32, @bitCast(b)));
            }
        }
    }
}

test "linear_simd outputPass equals the group path of the B = 1 entry" {
    const gpa = std.testing.allocator;
    const in_features: usize = 1088;
    const out_features: usize = 13; // 3 groups and a 1-output tail

    const input = try gpa.alignedAlloc(f32, .of(f32), in_features);
    defer gpa.free(input);

    // Q8_0 takes the most bytes per output.
    const w_bytes = out_features * outputBytesOf(.q8_0, in_features);
    const w_data = try gpa.alignedAlloc(u8, .@"32", w_bytes);
    defer gpa.free(w_data);

    const out = try gpa.alloc(f32, out_features);
    defer gpa.free(out);

    var prng = std.Random.DefaultPrng.init(0xfeed);
    for (input) |*x| {
        x.* = prng.random().float(f32) * 2.0 - 1.0;
    }

    inline for (quant_types) |t| {
        const output_bytes = outputBytesOf(t, in_features);
        const data = w_data[0 .. out_features * output_bytes];
        fillVariedWeight(t, prng.random(), data, in_features, out_features);
        const w = quantTensor(t, data, in_features, out_features);
        const n_blocks = in_features / dtype.blockSize(t);

        inline for (.{ plain, prefetched }) |K| {
            linearOf(K, t)(input, w, out);
            for (out, 0..) |g, j| {
                const one = outputPass(.{ .dtype = t }, input, data, j * output_bytes, n_blocks);
                try std.testing.expectEqual(@as(u32, @bitCast(one)), @as(u32, @bitCast(g)));
            }
        }
    }
}

test "linear_simd stays inside the gamma bound of an f64 dot" {
    const gpa = std.testing.allocator;
    const out_features: usize = 37;
    const max_in: usize = 6144;
    const max_batch: usize = 64;
    const u = std.math.ldexp(@as(f64, 1), -24);
    const u_f64 = std.math.ldexp(@as(f64, 1), -53);

    const inputs = try gpa.alignedAlloc(f32, .of(f32), max_batch * max_in);
    defer gpa.free(inputs);

    const w_data = try gpa.alignedAlloc(u8, .@"32", out_features * outputBytesOf(.q8_0, max_in));
    defer gpa.free(w_data);

    const outs = try gpa.alloc(f32, max_batch * out_features);
    defer gpa.free(outs);

    var prng = std.Random.DefaultPrng.init(0x6a33a);
    for (inputs) |*x| {
        x.* = prng.random().float(f32) * 2.0 - 1.0;
    }

    inline for (quant_types) |t| {
        for ([_]usize{ 1088, 6144 }) |in_features| {
            const output_bytes = outputBytesOf(t, in_features);
            const data = w_data[0 .. out_features * output_bytes];
            fillVariedWeight(t, prng.random(), data, in_features, out_features);
            const w = quantTensor(t, data, in_features, out_features);
            // The weight is exact. The longest path takes one fused multiply-add per product of
            // its lane and 3 adds of the lane tree, so n is in_features / 8 + 3. The f64 sum of
            // the reference adds in_features - 1 roundings of its own at 2^-53 (Higham, Accuracy
            // and Stability of Numerical Algorithms, ch. 4).
            const n: f64 = @floatFromInt(in_features / lanes + 3);
            const n64: f64 = @floatFromInt(in_features);
            const gamma = n * u / (1 - n * u) + n64 * u_f64 / (1 - n64 * u_f64);
            inline for (.{ plain, prefetched }) |K| {
                for ([_]usize{ 1, max_batch }) |batch| {
                    const in = inputs[0 .. batch * in_features];
                    linearBatchOf(K, t)(in, w, outs, batch, out_features);
                    for (0..batch) |b| {
                        for (0..out_features) |j| {
                            const x = in[b * in_features ..][0..in_features];
                            const ref = switch (t) {
                                .q8_0 => dotF64(data, j * output_bytes, x),
                                .q4_0 => dotF64Q40(data, j * output_bytes, x),
                                .q2_0 => dotF64Q20(data, j * output_bytes, x),
                                else => comptime unreachable,
                            };
                            const got: f64 = outs[b * out_features + j];
                            try std.testing.expect(@abs(got - ref.sum) <= gamma * ref.abs_sum);
                        }
                    }
                }
            }
        }
    }
}

/// An f64 dot and the sum of its absolute products.
const DotF64 = struct { sum: f64, abs_sum: f64 };

/// The scale of the block at `blk_off` by the scalar widening, the reference for `blockScale`.
fn scalarScale(data: []const u8, blk_off: usize) f32 {
    return naive.f16BitsToF32(std.mem.readInt(u16, data[blk_off..][0..2], .little));
}

/// The f64 dot of one Q8_0 output against `x`, and the sum of the absolute products.
fn dotF64(data: []const u8, output_off: usize, x: []const f32) DotF64 {
    var sum: f64 = 0;
    var abs_sum: f64 = 0;
    for (0..x.len / 32) |blk| {
        const scale: f64 = scalarScale(data, output_off + blk * 34);
        for (0..32) |i| {
            const q: i8 = @bitCast(data[output_off + blk * 34 + 2 + i]);
            const p = scale * @as(f64, @floatFromInt(q)) * @as(f64, x[blk * 32 + i]);
            sum += p;
            abs_sum += @abs(p);
        }
    }
    return .{ .sum = sum, .abs_sum = abs_sum };
}

/// The level `nibble - 8` of Q4_0 weight `i` of the block at `blk_off`, by the index map of the
/// format: weight i < 16 is the low nibble of `qs[i]`, and weight i + 16 the high nibble.
fn q40Level(data: []const u8, blk_off: usize, i: usize) i32 {
    std.debug.assert(i < 32);
    const byte = data[blk_off + 2 + i % 16];
    const nibble: u4 = @truncate(if (i < 16) byte else byte >> 4);
    return @as(i32, nibble) - 8;
}

/// The f64 dot of one Q4_0 output against `x`, and the sum of the absolute products.
fn dotF64Q40(data: []const u8, output_off: usize, x: []const f32) DotF64 {
    var sum: f64 = 0;
    var abs_sum: f64 = 0;
    for (0..x.len / 32) |blk| {
        const at = output_off + blk * 18;
        const scale: f64 = scalarScale(data, at);
        for (0..32) |i| {
            const level: f64 = @floatFromInt(q40Level(data, at, i));
            const p = scale * level * @as(f64, x[blk * 32 + i]);
            sum += p;
            abs_sum += @abs(p);
        }
    }
    return .{ .sum = sum, .abs_sum = abs_sum };
}

/// The level `code - 1` of Q2_0 weight `i` of the block at `blk_off`, read byte by byte.
fn q20Level(data: []const u8, blk_off: usize, i: usize) i32 {
    const shift: u3 = @intCast(2 * (i % 4));
    const code: u2 = @truncate(data[blk_off + 2 + i / 4] >> shift);
    return @as(i32, code) - 1;
}

/// The f64 dot of one Q2_0 output against `x`, and the sum of the absolute products.
fn dotF64Q20(data: []const u8, output_off: usize, x: []const f32) DotF64 {
    var sum: f64 = 0;
    var abs_sum: f64 = 0;
    for (0..x.len / 64) |blk| {
        const at = output_off + blk * 18;
        const scale: f64 = scalarScale(data, at);
        for (0..64) |i| {
            const level: f64 = @floatFromInt(q20Level(data, at, i));
            const p = scale * level * @as(f64, x[blk * 64 + i]);
            sum += p;
            abs_sum += @abs(p);
        }
    }
    return .{ .sum = sum, .abs_sum = abs_sum };
}

/// The bit rule in scalar f32 arithmetic: lane `i % 8` adds dim i with one fused multiply-add.
/// The result adds the 8 lanes in the lane tree order.
fn bitRuleScalar(data: []const u8, output_off: usize, x: []const f32) f32 {
    var acc: [lanes]f32 = @splat(0);
    for (0..x.len / 32) |blk| {
        const at = output_off + blk * 34;
        const scale = scalarScale(data, at);
        for (0..32) |i| {
            const q: i8 = @bitCast(data[at + 2 + i]);
            const w = scale * @as(f32, @floatFromInt(q));
            acc[i % lanes] = @mulAdd(f32, w, x[blk * 32 + i], acc[i % lanes]);
        }
    }
    return ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
}

/// `bitRuleScalar` of one Q2_0 output. The weight is the product `scale * (code - 1)` of naive,
/// so the oracle also checks that the fused form of `q20Eighth` is exact.
fn bitRuleScalarQ20(data: []const u8, output_off: usize, x: []const f32) f32 {
    var acc: [lanes]f32 = @splat(0);
    for (0..x.len / 64) |blk| {
        const at = output_off + blk * 18;
        const scale = scalarScale(data, at);
        for (0..64) |i| {
            const w = scale * @as(f32, @floatFromInt(q20Level(data, at, i)));
            acc[i % lanes] = @mulAdd(f32, w, x[blk * 64 + i], acc[i % lanes]);
        }
    }
    return ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
}

/// `bitRuleScalar` of one Q4_0 output. The weight is the product `scale * (nibble - 8)` of naive,
/// so the oracle also checks that the fused form of `q40Quarter` is exact.
fn bitRuleScalarQ40(data: []const u8, output_off: usize, x: []const f32) f32 {
    var acc: [lanes]f32 = @splat(0);
    for (0..x.len / 32) |blk| {
        const at = output_off + blk * 18;
        const scale = scalarScale(data, at);
        for (0..32) |i| {
            const w = scale * @as(f32, @floatFromInt(q40Level(data, at, i)));
            acc[i % lanes] = @mulAdd(f32, w, x[blk * 32 + i], acc[i % lanes]);
        }
    }
    return ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
}

test "linear_simd gives the bits of the scalar order of its bit rule" {
    const gpa = std.testing.allocator;
    // At B = 1 the out size leaves a 3-output tail. At B > 1 it leaves 5 wide groups, 2 groups of
    // `mr`, and a 1-output tail. Batches 3, 65 leave batch rows under one register tile.
    const out_features: usize = 39;
    const max_in: usize = 2112;
    const batches = [_]usize{ 1, 2, 3, 8, 64, 65 };
    const max_batch = batches[batches.len - 1];

    const w_data = try gpa.alignedAlloc(u8, .@"32", out_features * outputBytesOf(.q8_0, max_in));
    defer gpa.free(w_data);

    const inputs = try gpa.alloc(f32, max_batch * max_in);
    defer gpa.free(inputs);

    const outs = try gpa.alloc(f32, max_batch * out_features);
    defer gpa.free(outs);

    var prng = std.Random.DefaultPrng.init(0xb17);
    const r = prng.random();
    // Magnitudes from 2^-6 to 2^6 make a regrouped sum round differently.
    fillSpread(r, inputs);

    var codes_seen = [_]bool{false} ** 4;
    var nibbles_seen = [_]bool{false} ** 16;
    inline for (quant_types) |t| {
        for ([_]usize{ 1088, max_in }) |in_features| {
            const output_bytes = outputBytesOf(t, in_features);
            // The slice ends at the last block, so a Debug build traps a read past it.
            const data = w_data[0 .. out_features * output_bytes];
            switch (t) {
                // Random f16 scales and the full i8 range of q.
                .q8_0 => for (0..out_features) |j| {
                    for (0..in_features / 32) |blk| {
                        const at = j * output_bytes + blk * 34;
                        const scale: f16 = @floatCast(0.0005 + r.float(f32) * 0.02);
                        std.mem.writeInt(u16, data[at..][0..2], @bitCast(scale), .little);
                        r.bytes(data[at + 2 ..][0..32]);
                    }
                },
                .q4_0 => {
                    fillTestWeightQ40(r, data, in_features, out_features);
                    for (0..out_features * in_features) |i| {
                        const level = q40Level(data, (i / 32) * 18, i % 32);
                        nibbles_seen[@intCast(level + 8)] = true;
                    }
                },
                .q2_0 => {
                    fillTestWeightQ20(r, data, in_features, out_features);
                    for (0..out_features * in_features) |i| {
                        const level = q20Level(data, (i / 64) * 18, i % 64);
                        codes_seen[@intCast(level + 1)] = true;
                    }
                },
                else => comptime unreachable,
            }

            const w = quantTensor(t, data, in_features, out_features);
            inline for (.{ plain, prefetched }) |K| {
                for (batches) |batch| {
                    const in = inputs[0 .. batch * in_features];
                    linearBatchOf(K, t)(in, w, outs, batch, out_features);
                    for (0..batch) |b| {
                        const x = inputs[b * in_features ..][0..in_features];
                        for (0..out_features) |j| {
                            const want: u32 = @bitCast(switch (t) {
                                .q8_0 => bitRuleScalar(data, j * output_bytes, x),
                                .q4_0 => bitRuleScalarQ40(data, j * output_bytes, x),
                                .q2_0 => bitRuleScalarQ20(data, j * output_bytes, x),
                                else => comptime unreachable,
                            });
                            const got: u32 = @bitCast(outs[b * out_features + j]);
                            try std.testing.expectEqual(want, got);
                        }
                    }
                }
            }
        }
    }

    // The random Q4_0 and Q2_0 bytes reach every nibble and every code.
    for (nibbles_seen) |seen| {
        try std.testing.expect(seen);
    }
    for (codes_seen) |seen| {
        try std.testing.expect(seen);
    }
}

/// The weights of `out_features` outputs of `t`, one element at a time through the index maps of
/// `quant_decode`. The test oracle reads them, so it shares no decode path with the kernels.
fn indexMapWeights(
    comptime t: dtype.GgmlType,
    data: []const u8,
    in_features: usize,
    out_features: usize,
    w: []f32,
) void {
    const bw = comptime dtype.blockSize(t);
    const bb = comptime dtype.bytesPerBlock(t);
    std.debug.assert(w.len >= out_features * in_features);
    for (0..out_features * (in_features / bw)) |blk| {
        const block = data[blk * bb ..][0..bb];
        for (w[blk * bw ..][0..bw], 0..) |*v, i| {
            v.* = switch (t) {
                .iq2_xxs => quant_decode.iq2XxsValue(block, i),
                .iq4_nl => quant_decode.iq4NlValue(block, i),
                .q4_k => quant_decode.q4kValue(block, i),
                .q5_k => quant_decode.q5kValue(block, i),
                .q6_k => q6kValue(block, i, 0),
                else => comptime unreachable,
            };
        }
    }
}

/// Weight `i` of a Q6_K block, one element through the index map of `naive`, in the product order
/// of `naive.dequantQ6K`. A nonzero `scale_flip` reads a wrong sub-scale, the mutant of a test.
fn q6kValue(block: []const u8, i: usize, scale_flip: u4) f32 {
    std.debug.assert(block.len >= 210);
    const place = naive.q6kPlaceOf(i);
    const low: u8 = (block[place.ql_byte] >> (4 * @as(u3, place.ql_nibble))) & 0x0f;
    const high: u8 = (block[q6k_qh + @as(usize, place.qh_byte)] >> place.qh_shift) & 3;
    const q: f32 = @floatFromInt(@as(i32, low | (high << 4)) - 32);
    const s_byte = block[q6k_scales + @as(usize, place.scale ^ scale_flip)];
    const s: f32 = @floatFromInt(@as(i8, @bitCast(s_byte)));
    const d = scalarScale(block, q6k_d);
    return d * s * q;
}

/// The bit rule in scalar f32 arithmetic over the weights `w_out` of one output.
fn bitRuleScalarOf(w_out: []const f32, x: []const f32) f32 {
    std.debug.assert(w_out.len == x.len);
    var acc: [lanes]f32 = @splat(0);
    for (w_out, x, 0..) |w, xi, i| {
        acc[i % lanes] = @mulAdd(f32, w, xi, acc[i % lanes]);
    }
    return ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
}

/// The weights of a test and their oracle form by the index maps.
const IqOracleCheck = struct {
    data: []u8,
    weights: []const f32,
    inputs: []const f32,

    /// Check that the first `out_features` outputs of `K` for `t` weights equal the scalar bit rule
    /// at each batch size.
    fn run(
        self: IqOracleCheck,
        comptime K: type,
        comptime t: dtype.GgmlType,
        in_features: usize,
        out_features: usize,
        outs: []f32,
        batches: []const usize,
    ) !void {
        const output_bytes = outputBytesOf(t, in_features);
        const data = self.data[0 .. out_features * output_bytes];
        const w = quantTensor(t, data, in_features, out_features);
        for (batches) |batch| {
            const in = self.inputs[0 .. batch * in_features];
            linearBatchOf(K, t)(in, w, outs, batch, out_features);
            for (0..batch) |b| {
                const x = in[b * in_features ..][0..in_features];
                for (0..out_features) |j| {
                    const w_out = self.weights[j * in_features ..][0..in_features];
                    const want: u32 = @bitCast(bitRuleScalarOf(w_out, x));
                    const got: u32 = @bitCast(outs[b * out_features + j]);
                    try std.testing.expectEqual(want, got);
                }
            }
        }
    }
};

test "linear_simd IQ2_XXS and IQ4_NL kernels give the bits of the scalar order of the bit rule" {
    const gpa = std.testing.allocator;
    // At B = 1 the out size 39 leaves a 3-output tail. At B > 1 it leaves 5 wide groups, 2 groups
    // of `mr`, and a 1-output tail. Batches 3, 65 leave batch rows under one register tile.
    const big_out: usize = 39;
    const big_batches = [_]usize{ 1, 2, 3, 8, 64, 65 };
    // Out sizes 1 to 25 cover every remainder of the wide group and of the groups of `mr`.
    const small_batches = [_]usize{ 1, 2, 3 };
    const max_in: usize = 2304;
    const max_batch = big_batches[big_batches.len - 1];

    const w_data = try gpa.alignedAlloc(u8, .@"32", big_out * outputBytesOf(.iq4_nl, 1184));
    defer gpa.free(w_data);

    const weights = try gpa.alloc(f32, big_out * max_in);
    defer gpa.free(weights);

    const inputs = try gpa.alloc(f32, max_batch * max_in);
    defer gpa.free(inputs);

    const outs = try gpa.alloc(f32, max_batch * big_out);
    defer gpa.free(outs);

    comptime std.debug.assert(outputBytesOf(.iq4_nl, 1184) >= outputBytesOf(.iq2_xxs, max_in));

    var prng = std.Random.DefaultPrng.init(0x1b17);
    const r = prng.random();
    // Magnitudes from 2^-6 to 2^6 make a regrouped sum round differently.
    fillSpread(r, inputs);

    var nibbles_seen = [_]bool{false} ** 16;
    var scales_seen = [_]bool{false} ** 16;
    var signs_seen = [_]bool{false} ** 2;
    const Case = struct { t: dtype.GgmlType, in: usize };
    // The expert widths of Inkling-2-Mini, one block of IQ2_XXS, and an IQ4_NL K tail of 32.
    const cases = [_]Case{
        .{ .t = .iq2_xxs, .in = 2304 },
        .{ .t = .iq2_xxs, .in = 256 },
        .{ .t = .iq4_nl, .in = 1152 },
        .{ .t = .iq4_nl, .in = 1184 },
    };
    inline for (cases) |case| {
        const t = case.t;
        const in_features = case.in;
        const output_bytes = outputBytesOf(t, in_features);
        // The slice ends at the last block, so a Debug build traps a read past it.
        const data = w_data[0 .. big_out * output_bytes];
        fillVariedWeight(t, r, data, in_features, big_out);
        indexMapWeights(t, data, in_features, big_out, weights);
        for (0..big_out * in_features) |i| {
            const bw = dtype.blockSize(t);
            const block = data[(i / bw) * dtype.bytesPerBlock(t) ..];
            const at = i % bw;
            switch (t) {
                .iq4_nl => {
                    const byte = block[2 + at % 16];
                    nibbles_seen[if (at < 16) byte & 15 else byte >> 4] = true;
                },
                .iq2_xxs => {
                    const level = quant_decode.iq2XxsLevel(block[0..66], at);
                    signs_seen[@intFromBool(level < 0)] = true;
                    // The scale s is the top nibble of the last byte of the group word.
                    scales_seen[block[2 + 8 * (at / 32) + 7] >> 4] = true;
                },
                else => comptime unreachable,
            }
        }

        inline for (.{ plain, prefetched }) |K| {
            const check = IqOracleCheck{ .data = data, .weights = weights, .inputs = inputs };
            try check.run(K, t, in_features, big_out, outs, &big_batches);
            for (1..26) |out_features| {
                try check.run(K, t, in_features, out_features, outs, &small_batches);
            }
        }
    }

    // The random bytes reach every IQ4_NL nibble, every IQ2_XXS scale, and both signs.
    for (nibbles_seen ++ scales_seen ++ signs_seen) |seen| {
        try std.testing.expect(seen);
    }
}

test "linear_simd Q6_K kernel gives the bits of the scalar order of the bit rule" {
    const gpa = std.testing.allocator;
    // At B = 1 the out size 39 leaves a 3-output tail. At B > 1 it leaves 5 wide groups, 2 groups
    // of `mr`, and a 1-output tail. Batches 3, 65 leave batch rows under one register tile.
    const big_out: usize = 39;
    const big_batches = [_]usize{ 1, 2, 3, 8, 64, 65 };
    // Out sizes 1 to 25 cover every remainder of the wide group and of the groups of `mr`.
    const small_batches = [_]usize{ 1, 2, 3 };
    // The head inputs of Inkling-2-Mini and of Llama 3.1 8B.
    const widths = [_]usize{ 2304, 4096 };
    const max_in = widths[1];
    const max_batch = big_batches[big_batches.len - 1];

    const w_data = try gpa.alignedAlloc(u8, .@"32", big_out * outputBytesOf(.q6_k, max_in));
    defer gpa.free(w_data);

    const weights = try gpa.alloc(f32, big_out * max_in);
    defer gpa.free(weights);

    const inputs = try gpa.alloc(f32, max_batch * max_in);
    defer gpa.free(inputs);

    const outs = try gpa.alloc(f32, max_batch * big_out);
    defer gpa.free(outs);

    var prng = std.Random.DefaultPrng.init(0x6b17);
    const r = prng.random();
    // Magnitudes from 2^-6 to 2^6 make a regrouped sum round differently.
    fillSpread(r, inputs);

    var codes_seen = [_]bool{false} ** 64;
    var signs_seen = [_]bool{false} ** 2;
    for (widths) |in_features| {
        const output_bytes = outputBytesOf(.q6_k, in_features);
        const n_blocks = big_out * (in_features / 256);
        // The slice ends at the last block, so a Debug build traps a read past it.
        const data = w_data[0 .. big_out * output_bytes];
        fillVariedWeight(.q6_k, r, data, in_features, big_out);
        // Block 2 takes the largest f16 scale, so the top of the weight range reaches the kernels.
        std.mem.writeInt(u16, data[2 * 210 + q6k_d ..][0..2], 0x7bff, .little);
        indexMapWeights(.q6_k, data, in_features, big_out, weights);

        // Each oracle weight has the bits of `naive.dequantQ6K` and is the exact real product.
        for (0..n_blocks) |blk| {
            const block = data[blk * 210 ..][0..210];
            var decoded: [256]f32 = undefined;
            naive.dequantQ6K(block, &decoded);
            const d: f64 = scalarScale(block, q6k_d);
            for (weights[blk * 256 ..][0..256], decoded, 0..) |w, want, i| {
                try std.testing.expectEqual(@as(u32, @bitCast(want)), @as(u32, @bitCast(w)));
                const place = naive.q6kPlaceOf(i);
                const s: i8 = @bitCast(block[q6k_scales + @as(usize, place.scale)]);
                const low = (block[place.ql_byte] >> (4 * @as(u3, place.ql_nibble))) & 0x0f;
                const high = (block[q6k_qh + @as(usize, place.qh_byte)] >> place.qh_shift) & 3;
                const code = low | (high << 4);
                codes_seen[code] = true;
                signs_seen[@intFromBool(s < 0)] = true;
                const level: f64 = @floatFromInt(@as(i32, code) - 32);
                try std.testing.expectEqual(d * @as(f64, @floatFromInt(s)) * level, @as(f64, w));
            }
        }

        inline for (.{ plain, prefetched }) |K| {
            const check = IqOracleCheck{ .data = data, .weights = weights, .inputs = inputs };
            try check.run(K, .q6_k, in_features, big_out, outs, &big_batches);
            for (1..26) |out_features| {
                try check.run(K, .q6_k, in_features, out_features, outs, &small_batches);
            }
        }

        // The oracle with the sub-scale of the neighbor run differs from the kernel, so the test
        // catches a wrong sub-scale index.
        for (0..n_blocks) |blk| {
            for (weights[blk * 256 ..][0..256], 0..) |*w, i| {
                w.* = q6kValue(data[blk * 210 ..][0..210], i, 1);
            }
        }
        const x = inputs[0..in_features];
        linearOf(plain, .q6_k)(x, quantTensor(.q6_k, data, in_features, big_out), outs);
        var mutant_hits: usize = 0;
        for (0..big_out) |j| {
            const mutant = bitRuleScalarOf(weights[j * in_features ..][0..in_features], x);
            mutant_hits += @intFromBool(@as(u32, @bitCast(mutant)) != @as(u32, @bitCast(outs[j])));
        }
        try std.testing.expect(mutant_hits > 0);
    }

    // The random bytes reach every 6-bit code and both signs of the sub-scale.
    for (codes_seen ++ signs_seen) |seen| {
        try std.testing.expect(seen);
    }
}

/// The real value of Q4_K or Q5_K weight `i` of a block, rounded once to f32. The products are
/// exact in f64, and their difference is exact in f64 for the scales of the tests. A nonzero
/// `sub_flip` reads the scale pair of another sub-block, the mutant of a test.
fn kquantRealValue(comptime t: dtype.GgmlType, block: []const u8, i: usize, sub_flip: u3) f32 {
    const place = quant_decode.q5kPlace(i);
    const qs_at = if (t == .q4_k) quant_decode.q4k_qs_at else quant_decode.q5k_qs_at;
    const low = block[qs_at + @as(usize, place.low.qs_byte)] >> (4 * @as(u3, place.low.nibble));
    var q: u32 = low & 0x0f;
    if (t == .q5_k) {
        const qh = block[quant_decode.q5k_qh_at + @as(usize, place.qh_byte)];
        q |= @as(u32, qh >> place.qh_bit & 1) << 4;
    }
    const scales = block[quant_decode.kquant_scales_at..][0..12];
    const pair = quant_decode.q4kScaleMin(scales, place.low.sub_block ^ sub_flip);
    const d: f64 = scalarScale(block, 0);
    const dmin: f64 = scalarScale(block, 2);
    const a = d * @as(f64, @floatFromInt(pair.scale)) * @as(f64, @floatFromInt(q));
    const b = dmin * @as(f64, @floatFromInt(pair.min));
    const diff = a - b;
    std.debug.assert(diff + b == a);
    std.debug.assert(a - diff == b);
    return @floatCast(diff);
}

/// The Q4_K and Q5_K shapes of the Qwen4-35B-A3B file as (t, in_features, out_features): the
/// expert gate and up (2048 to 512), the expert down (512 to 2048), and the `hc_attn_up` input of
/// 256. A big out size of 39 stands for the 8192 outputs of `attn_q`.
const KquantShape = struct { t: dtype.GgmlType, in: usize, out: usize };
const kquant_shapes = [_]KquantShape{
    .{ .t = .q4_k, .in = 2048, .out = 512 },
    .{ .t = .q5_k, .in = 2048, .out = 512 },
    .{ .t = .q5_k, .in = 512, .out = 2048 },
    .{ .t = .q4_k, .in = 512, .out = 39 },
    .{ .t = .q5_k, .in = 256, .out = 39 },
    .{ .t = .q4_k, .in = 2048, .out = 39 },
};

test "linear_simd Q4_K and Q5_K kernels give the bits of the scalar order of the bit rule" {
    const gpa = std.testing.allocator;
    // Batches 3 and 65 leave batch rows under one register tile, and 65 runs three passes.
    const full_batches = [_]usize{ 1, 3 };
    const big_batches = [_]usize{ 1, 2, 3, 8, 64, 65 };
    const small_batches = [_]usize{ 1, 2, 3 };
    const max_weights = 2048 * 512;
    const max_in = 2048;
    const max_batch = big_batches[big_batches.len - 1];

    const w_data = try gpa.alignedAlloc(u8, .@"32", max_weights / 256 * 176);
    defer gpa.free(w_data);

    const weights = try gpa.alloc(f32, max_weights);
    defer gpa.free(weights);

    const inputs = try gpa.alloc(f32, max_batch * max_in);
    defer gpa.free(inputs);

    const outs = try gpa.alloc(f32, max_batch * 2048);
    defer gpa.free(outs);

    var prng = std.Random.DefaultPrng.init(0x4b17);
    const r = prng.random();
    // Magnitudes from 2^-6 to 2^6 make a regrouped sum round differently.
    fillSpread(r, inputs);

    var codes_seen = [_]bool{false} ** 32;
    inline for (kquant_shapes) |shape| {
        const t = shape.t;
        const bb = comptime dtype.bytesPerBlock(t);
        const n_blocks = shape.out * (shape.in / 256);
        // The slice ends at the last block, so a Debug build traps a read past it.
        const data = w_data[0 .. n_blocks * bb];
        fillVariedWeight(t, r, data, shape.in, shape.out);
        indexMapWeights(t, data, shape.in, shape.out, weights);

        // Each oracle weight has the bits of the dequant of `quant_decode` and is the real value
        // rounded once.
        for (0..n_blocks) |blk| {
            const block = data[blk * bb ..][0..bb];
            var decoded: [256]f32 = undefined;
            const dequant = if (t == .q4_k) quant_decode.dequantQ4K else quant_decode.dequantQ5K;
            dequant(block, &decoded);
            for (weights[blk * 256 ..][0..256], decoded, 0..) |w, want, i| {
                try std.testing.expectEqual(@as(u32, @bitCast(want)), @as(u32, @bitCast(w)));
                const real = kquantRealValue(t, block, i, 0);
                try std.testing.expectEqual(@as(u32, @bitCast(real)), @as(u32, @bitCast(w)));
                if (t == .q5_k) {
                    const place = quant_decode.q5kPlace(i);
                    const qs = block[quant_decode.q5k_qs_at + @as(usize, place.low.qs_byte)];
                    const qh = block[quant_decode.q5k_qh_at + @as(usize, place.qh_byte)];
                    const low = qs >> (4 * @as(u3, place.low.nibble)) & 0x0f;
                    codes_seen[low | (qh >> place.qh_bit & 1) << 4] = true;
                }
            }
        }

        const check = IqOracleCheck{ .data = data, .weights = weights, .inputs = inputs };
        inline for (.{ plain, prefetched }) |K| {
            if (shape.out == 39) {
                try check.run(K, t, shape.in, shape.out, outs, &big_batches);
                for (1..26) |out_features| {
                    try check.run(K, t, shape.in, out_features, outs, &small_batches);
                }
            } else {
                try check.run(K, t, shape.in, shape.out, outs, &full_batches);
            }
        }

        // The oracle with the scale pair of another sub-block differs from the kernel, so the test
        // catches a wrong sub-block index.
        for (0..n_blocks) |blk| {
            for (weights[blk * 256 ..][0..256], 0..) |*w, i| {
                w.* = kquantRealValue(t, data[blk * bb ..][0..bb], i, 1);
            }
        }
        const x = inputs[0..shape.in];
        linearOf(plain, t)(x, quantTensor(t, data, shape.in, shape.out), outs);
        var mutant_hits: usize = 0;
        for (0..shape.out) |j| {
            const mutant = bitRuleScalarOf(weights[j * shape.in ..][0..shape.in], x);
            mutant_hits += @intFromBool(@as(u32, @bitCast(mutant)) != @as(u32, @bitCast(outs[j])));
        }
        try std.testing.expect(mutant_hits > 0);
    }

    // The random bytes reach every 5-bit code of Q5_K.
    for (codes_seen) |seen| {
        try std.testing.expect(seen);
    }
}

test "linear_simd Q4_K and Q5_K kernels give the bit rule on the real blocks" {
    // The two real blocks of each type make one output of 512 inputs and two outputs of 256.
    var inputs: [3 * 512]f32 = undefined;
    var prng = std.Random.DefaultPrng.init(0x4ea1);
    fillSpread(prng.random(), &inputs);
    var data_q4k: [288]u8 align(32) = quant_decode.q4k_fixture;
    var data_q5k: [352]u8 align(32) = quant_decode.q5k_fixture;
    var weights: [512]f32 = undefined;
    var outs: [3 * 2]f32 = undefined;
    inline for (.{ .q4_k, .q5_k }) |t| {
        const data: []u8 = if (t == .q4_k) &data_q4k else &data_q5k;
        indexMapWeights(t, data, 512, 1, &weights);
        const check = IqOracleCheck{ .data = data, .weights = &weights, .inputs = &inputs };
        inline for (.{ plain, prefetched }) |K| {
            try check.run(K, t, 512, 1, &outs, &.{ 1, 3 });
            try check.run(K, t, 256, 2, &outs, &.{ 1, 3 });
        }
    }
}

/// The f32 shapes of the tests as (in_features, out_features). They hold an input under 8 lanes,
/// inputs off the lane grid, and output counts off the 4-output grid.
const f32_shapes = [_][2]usize{ .{ 3, 5 }, .{ 13, 9 }, .{ 64, 4 }, .{ 577, 7 }, .{ 1031, 13 } };
const f32_max_in = 1031;
const f32_max_out = 13;

fn f32Tensor(w: []const f32, in_features: usize, out_features: usize) Tensor {
    return .{
        .dtype = .f32,
        .n_dims = 2,
        .shape = .{ @intCast(in_features), @intCast(out_features), 0, 0 },
        .byte_stride = .{ @intCast(in_features * @sizeOf(f32)), @sizeOf(f32), 0, 0 },
        .data = std.mem.sliceAsBytes(w),
    };
}

/// Fill `x` with magnitudes from 2^-6 to 2^6, so that a regrouped sum rounds differently.
fn fillSpread(r: std.Random, x: []f32) void {
    for (x) |*xi| {
        xi.* = (r.float(f32) * 2 - 1) * std.math.ldexp(@as(f32, 1), r.intRangeAtMost(i32, -6, 6));
    }
}

/// The f32 bit rule in scalar arithmetic: lane `i % 8` adds dim i with one fused multiply-add.
/// The result adds the 8 lanes in the lane tree order. A pad lane adds `0 * 0` to a lane that is
/// never -0, so the scalar order leaves the pad out.
fn f32BitRuleScalar(w_out: []const f32, x: []const f32) f32 {
    var acc: [lanes]f32 = @splat(0);
    for (w_out, x, 0..) |wi, xi, i| {
        acc[i % lanes] = @mulAdd(f32, wi, xi, acc[i % lanes]);
    }
    return ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
}

test "linear_simd linearF32 stays inside the gamma bound of an f64 dot" {
    const gpa = std.testing.allocator;
    const u = std.math.ldexp(@as(f64, 1), -24);
    const u_f64 = std.math.ldexp(@as(f64, 1), -53);

    const input = try gpa.alloc(f32, f32_max_in);
    defer gpa.free(input);

    const w_buf = try gpa.alloc(f32, f32_max_in * f32_max_out);
    defer gpa.free(w_buf);

    const out = try gpa.alloc(f32, f32_max_out);
    defer gpa.free(out);

    var prng = std.Random.DefaultPrng.init(0xf32_7013);
    const r = prng.random();
    for (f32_shapes) |shape| {
        const in_features = shape[0];
        const out_features = shape[1];
        const x = input[0..in_features];
        const w = w_buf[0 .. in_features * out_features];
        fillSpread(r, x);
        fillSpread(r, w);

        linearF32(x, f32Tensor(w, in_features, out_features), out);

        // A lane takes one fused multiply-add per vector, the padded vector included, then 3
        // adds of the lane tree. An f64 product of two f32 values is exact, and the f64 sum adds
        // in_features - 1 roundings at 2^-53 (Higham, Accuracy and Stability of Numerical
        // Algorithms, ch. 4).
        const n: f64 = @floatFromInt((in_features + lanes - 1) / lanes + 3);
        const n64: f64 = @floatFromInt(in_features);
        const gamma = n * u / (1 - n * u) + n64 * u_f64 / (1 - n64 * u_f64);
        for (0..out_features) |j| {
            var sum: f64 = 0;
            var abs_sum: f64 = 0;
            for (w[j * in_features ..][0..in_features], x) |wi, xi| {
                const p = @as(f64, wi) * @as(f64, xi);
                sum += p;
                abs_sum += @abs(p);
            }

            const got: f64 = out[j];
            try std.testing.expect(@abs(got - sum) <= gamma * abs_sum);
        }
    }
}

test "linear_simd linearF32 gives an output the same bits in a group, alone, and in a batch" {
    const gpa = std.testing.allocator;
    const batch: usize = 3;
    const gap: usize = 5;
    const nan_bits: u32 = @bitCast(std.math.nan(f32));

    const inputs = try gpa.alloc(f32, batch * f32_max_in);
    defer gpa.free(inputs);

    const w_buf = try gpa.alloc(f32, f32_max_in * f32_max_out);
    defer gpa.free(w_buf);

    const outs = try gpa.alloc(f32, batch * (f32_max_out + gap));
    defer gpa.free(outs);

    var out_single: [f32_max_out]f32 = undefined;
    var prng = std.Random.DefaultPrng.init(0xf32_b175);
    const r = prng.random();
    for (f32_shapes) |shape| {
        const in_features = shape[0];
        const out_features = shape[1];
        const out_stride = out_features + gap;
        const in = inputs[0 .. batch * in_features];
        const w = w_buf[0 .. in_features * out_features];
        fillSpread(r, in);
        fillSpread(r, w);
        const weight = f32Tensor(w, in_features, out_features);

        // An output in a 4-output group gets the bits of the same output as a 1-output weight,
        // and the bits of the scalar order of the bit rule.
        const x = in[0..in_features];
        linearF32(x, weight, &out_single);
        for (0..out_features) |j| {
            const w_out = w[j * in_features ..][0..in_features];
            var alone: [1]f32 = undefined;
            linearF32(x, f32Tensor(w_out, in_features, 1), &alone);
            const got: u32 = @bitCast(out_single[j]);
            try std.testing.expectEqual(@as(u32, @bitCast(alone[0])), got);
            try std.testing.expectEqual(@as(u32, @bitCast(f32BitRuleScalar(w_out, x))), got);
        }

        // The batch gives the bits of per-row calls and leaves the stride gap untouched.
        @memset(outs, std.math.nan(f32));
        linearF32Batch(in, weight, outs, batch, out_stride);
        for (0..batch) |b| {
            linearF32(in[b * in_features ..][0..in_features], weight, &out_single);
            const row_outs = outs[b * out_stride ..];
            for (out_single[0..out_features], row_outs[0..out_features]) |s, g| {
                try std.testing.expectEqual(@as(u32, @bitCast(s)), @as(u32, @bitCast(g)));
            }

            for (row_outs[out_features..][0..gap]) |g| {
                try std.testing.expectEqual(nan_bits, @as(u32, @bitCast(g)));
            }
        }
    }
}
