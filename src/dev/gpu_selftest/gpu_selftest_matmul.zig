//! The matmul check of `gpu-selftest`, against the naive Q8_0, Q2_0, and F32 references.

const std = @import("std");
const build_options = @import("build_options");

const zigferencer = @import("zigferencer");

const context = zigferencer.cli.context;
const naive = zigferencer.ops;
const Tensor = zigferencer.tensor.Tensor;
// These imports resolve to `void` on a CPU build, so the file still compiles there.
const vulkan_ctx = if (build_options.use_vulkan) zigferencer.vulkan_ctx else void;
const kernels = if (build_options.use_vulkan) zigferencer.ops_vulkan else void;

const gpu_selftest_common = @import("gpu_selftest_common.zig");

// -- constants --------------------------------------------------------------

/// Values per Q8_0 block, and bytes per block (a 2-byte f16 scale and the quants).
const q80_block_values: u32 = zigferencer.dtype.blockSize(.q8_0);
const q80_block_bytes: u32 = zigferencer.dtype.bytesPerBlock(.q8_0);

/// Values per Q2_0 block, and bytes per block (a 2-byte f16 scale and 16 code bytes).
const q20_block_values: u32 = zigferencer.dtype.blockSize(.q2_0);
const q20_block_bytes: u32 = zigferencer.dtype.bytesPerBlock(.q2_0);

/// Matmul shapes as `{ b, k, n }`. They cover aligned tiles and the batch and output
/// tails. The tile sizes are 8 by 16 for batch and 64 by 64 for gemm.
const matmul_shapes = [_][3]u32{
    .{ 8, 256, 64 },
    .{ 5, 64, 40 }, // b & n tails
    .{ 13, 128, 96 }, // odd b
    .{ 1, 64, 32 }, // degenerate b=1
    .{ 64, 64, 64 }, // exact one gemm tile
    .{ 70, 128, 200 }, // multi-tile with b & n tails
    .{ 128, 512, 128 }, // prefill-shaped
    .{ 67, 64, 117 }, // b & n tails cut inside a 16-column group
    // The Qwen3.5-2B projections: the widths 64 and 128 take the tiled kernel.
    .{ 64, 2048, 2048 },
    .{ 128, 2048, 6144 },
    .{ 128, 6144, 2048 },
    .{ 7, 2048, 2048 }, // a width below the tiled kernel
};

/// Q2_0 matmul shapes as `{ b, k, n }`, with k a multiple of 64. They cover the tails of both
/// tiles and the Bonsai-27B widths 5120 and 17408.
const q20_shapes = [_][3]u32{
    .{ 5, 64, 40 }, // b & n tails
    .{ 64, 128, 64 }, // exact one gemm tile
    .{ 70, 192, 200 }, // multi-tile with b & n tails, an odd half-block count
    .{ 128, 5120, 256 },
    .{ 67, 17408, 64 },
};

/// The F32 reduce shapes as `{ rows, k, n }`: the GDN gate matrices of Bonsai-27B, [5120, 48].
const f32_shapes = [_][3]u32{
    .{ 1, 5120, 48 },
    .{ 128, 5120, 48 },
};

// -- api --------------------------------------------------------------------

/// Check the Q8_0 and Q2_0 batch and gemm kernels and the F32 reduce against their naive ops on
/// `matmul_shapes`, `q20_shapes`, and `f32_shapes`. Every kernel reorders the reduction against
/// the CPU, so the gate is a tolerance, never bit-exact.
pub fn matmulCheck(ctx: context.Context) !void {
    var ctxp = try ctx.arena.create(vulkan_ctx.Context);
    ctxp.* = try vulkan_ctx.Context.init(ctx.arena, ctx.vk_options);
    defer ctxp.deinit();

    var k_batch = try kernels.LinearBatch.init(ctxp, .q8_0);
    defer k_batch.deinit();

    var k_gemm = try kernels.LinearGemm.init(ctxp, .q8_0);
    defer k_gemm.deinit();

    var q20_batch = try kernels.LinearBatch.init(ctxp, .q2_0);
    defer q20_batch.deinit();

    var q20_gemm = try kernels.LinearGemm.init(ctxp, .q2_0);
    defer q20_gemm.deinit();

    var f32_reduce = try kernels.LinearReduce.init(ctxp, .f32);
    defer f32_reduce.deinit();

    var all_ok = true;
    for (matmul_shapes) |s| {
        if (!try matmulCheckDims(ctx, "Batch", &k_batch, s[0], s[1], s[2])) {
            all_ok = false;
        }

        if (!try matmulCheckDims(ctx, "Gemm ", &k_gemm, s[0], s[1], s[2])) {
            all_ok = false;
        }
    }

    for (q20_shapes) |s| {
        if (!try matmulCheckDims(ctx, "Batch Q2_0", &q20_batch, s[0], s[1], s[2])) {
            all_ok = false;
        }

        if (!try matmulCheckDims(ctx, "Gemm Q2_0 ", &q20_gemm, s[0], s[1], s[2])) {
            all_ok = false;
        }
    }

    for (f32_shapes) |s| {
        if (!try f32CheckDims(ctx, ctxp, &f32_reduce, s[0], s[1], s[2])) {
            all_ok = false;
        }
    }

    if (!all_ok) return error.BitCheckFailed;
}

// -- helpers ----------------------------------------------------------------

fn matmulCheckDims(
    ctx: context.Context,
    tag: []const u8,
    kernel: anytype,
    b: u32,
    k: u32,
    n: u32,
) !bool {
    // The weight image takes the quant of the kernel.
    const q20 = kernel.quant.dtype == .q2_0;
    const block_values: u32 = if (q20) q20_block_values else q80_block_values;
    const block_bytes: u32 = if (q20) q20_block_bytes else q80_block_bytes;
    std.debug.assert(k % block_values == 0);

    // Build the random weight and input.
    const a = ctx.arena;
    const blocks_per_output = k / block_values;
    const output_bytes = blocks_per_output * block_bytes;
    const weight = try a.alloc(u8, n * output_bytes);
    const input = try a.alloc(f32, @as(usize, b) * k);

    var prng = std.Random.DefaultPrng.init(0x6EA77 + @as(u64, b) * 1_000 + n);
    const r = prng.random();
    if (q20) {
        buildRandomQ20(r, weight, k, n);
    } else {
        buildRandomQ80(r, weight, k, n);
    }
    gpu_selftest_common.fillN(r, input, 1.0);

    // Compute the CPU reference. The GGUF shape is reversed: {k, n} is in then out features.
    const w_tensor: Tensor = .{
        .dtype = kernel.quant.dtype,
        .n_dims = 2,
        .shape = .{ k, n, 0, 0 },
        .byte_stride = .{ output_bytes, 0, 0, 0 },
        .data = weight,
    };
    const out_cpu = try a.alloc(f32, @as(usize, b) * n);
    for (0..b) |bi| {
        const row_in = input[bi * k ..][0..k];
        const row_out = out_cpu[bi * n ..][0..n];
        if (q20) {
            naive.linearF32Q20(row_in, w_tensor, row_out);
        } else {
            naive.linearF32Q80(row_in, w_tensor, row_out);
        }
    }

    // Run the GPU kernel and compare.
    const out_gpu = try a.alloc(f32, @as(usize, b) * n);
    try kernel.runOneShot(input, weight, b, k, n, out_gpu);
    return report(ctx, tag, .{ b, k, n }, out_cpu, out_gpu);
}

/// Check the F32 reduce, rows on z, against `naive.linearF32` over `rows` rows.
fn f32CheckDims(
    ctx: context.Context,
    ctxp: *const vulkan_ctx.Context,
    kernel: *kernels.LinearReduce,
    rows: u32,
    k: u32,
    n: u32,
) !bool {
    // Build the random weight and input.
    const a = ctx.arena;
    const weight = try a.alloc(f32, @as(usize, n) * k);
    const input = try a.alloc(f32, @as(usize, rows) * k);
    var prng = std.Random.DefaultPrng.init(0xF3200 + @as(u64, rows) * 1_000 + n);
    const r = prng.random();
    gpu_selftest_common.fillN(r, weight, 0.05);
    gpu_selftest_common.fillN(r, input, 1.0);

    // Compute the CPU reference.
    const w_tensor: Tensor = .{
        .dtype = .f32,
        .n_dims = 2,
        .shape = .{ k, n, 0, 0 },
        .byte_stride = .{ k * @sizeOf(f32), 0, 0, 0 },
        .data = std.mem.sliceAsBytes(weight),
    };
    const out_cpu = try a.alloc(f32, @as(usize, rows) * n);
    for (0..rows) |row| {
        naive.linearF32(input[row * k ..][0..k], w_tensor, out_cpu[row * n ..][0..n]);
    }

    // Run the GPU kernel and compare.
    var w = try kernels.Q80Weight.initF32(ctxp, weight, k, n);
    defer w.deinit();

    const out_gpu = try a.alloc(f32, @as(usize, rows) * n);
    try kernel.dispatchRows(&w, input, rows, out_gpu);
    return report(ctx, "Reduce F32", .{ rows, k, n }, out_cpu, out_gpu);
}

/// Print the diff of one check and its result line. Returns whether the check passed.
fn report(
    ctx: context.Context,
    tag: []const u8,
    dims: [3]u32,
    out_cpu: []const f32,
    out_gpu: []const f32,
) !bool {
    const w = &ctx.stdout.interface;
    try w.print("{s} GPU vs CPU (b={d}, k={d}, n={d}):\n", .{ tag, dims[0], dims[1], dims[2] });
    try gpu_selftest_common.printDiff(w, "out", out_cpu, out_gpu);

    const atol: f32 = 1e-4;
    const rtol: f32 = 2e-3;
    const fails = gpu_selftest_common.countFail(out_cpu, out_gpu, atol, rtol);
    const ok = fails == 0;
    try w.print(
        "  fails (atol={e:.0} rtol={e:.0})={d}  RESULT: {s}\n\n",
        .{ atol, rtol, fails, if (ok) "PASS" else "FAIL" },
    );
    try w.flush();
    return ok;
}

/// Build a synthetic Q8_0 weight in GGUF layout: `n` outputs of `k/32` blocks, each block 34 bytes.
/// Small random scales with full-range i8 quants give a realistic numeric spread.
fn buildRandomQ80(r: std.Random, data: []u8, k: u32, n: u32) void {
    const blocks_per_output = k / q80_block_values;
    const output_bytes = blocks_per_output * q80_block_bytes;
    std.debug.assert(data.len == @as(usize, n) * output_bytes);

    for (0..n) |j| {
        const output_off = j * output_bytes;
        for (0..blocks_per_output) |blk| {
            const blk_off = output_off + blk * q80_block_bytes;
            const scale: f16 = @floatCast(0.005 + 0.02 * r.float(f32));
            std.mem.writeInt(u16, data[blk_off..][0..2], @bitCast(scale), .little);
            for (0..q80_block_values) |i| {
                const v: i8 = @intCast(@as(i32, @round((r.float(f32) - 0.5) * 250.0)));
                data[blk_off + 2 + i] = @bitCast(v);
            }
        }
    }
}

/// Build a synthetic Q2_0 weight in GGUF layout: `n` outputs of `k/64` blocks, each block 18 bytes.
/// Small random scales with random codes give the numeric spread of a real Q2_0 file.
fn buildRandomQ20(r: std.Random, data: []u8, k: u32, n: u32) void {
    const blocks = @as(usize, n) * (k / q20_block_values);
    std.debug.assert(data.len == blocks * q20_block_bytes);

    for (0..blocks) |blk| {
        const block = data[blk * q20_block_bytes ..][0..q20_block_bytes];
        const scale: f16 = @floatCast(0.005 + 0.02 * r.float(f32));
        std.mem.writeInt(u16, block[0..2], @bitCast(scale), .little);
        r.bytes(block[2..]);
    }
}
