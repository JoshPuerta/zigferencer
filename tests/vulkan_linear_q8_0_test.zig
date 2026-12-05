//! Bit-fidelity gate for the GPU Q8_0 matmul.
//!
//! Oracle. The gate runs `linearF32Q80` through `ops_vulkan.LinearQ80`, and the result must equal
//! the CPU naive op `zigferencer.ops.linearF32Q80` bit for bit. That op is the correctness
//! reference of the project.
//!
//! Bit equality. Bit equality is reachable, so the gate asks for it. The kernel reproduces the
//! exact f32 reduction order of the naive op: a scalar accumulate, block-major and i-minor, with
//! one invocation per output. Vulkan mandates IEEE 754 single precision for f32 multiply and
//! add without FMA contraction unless `precise` is set.
//!
//! Lane order. The decode matvec `LinearReduce` sums in another order, so its oracle is
//! `LinearReduce.laneOrderOutput`, the f32 order of the shader on the CPU. The kernel must give
//! those bits.
//!
//! Q4_0 rows. The Q4_0 form of `LinearReduce` fuses no `precise` chain, so its oracle is
//! `linearF32Q40` within the declared relative tolerance. Its row offsets must place each row.
//!
//! Faults. A divergence names one of three faults. The reduction order does not match, the f16 to
//! f32 decode of the scale differs, or the i8 byte decode differs. A tolerance absorbs all three.
//!
//! Skips. The test returns `error.SkipZigTest` when Vulkan cannot start, which covers a host with
//! no driver and a device with a missing feature.

const std = @import("std");
const zigferencer = @import("zigferencer");
const cpu_ops = zigferencer.ops;
const Tensor = zigferencer.tensor.Tensor;

// -- fixtures ---------------------------------------------------------------

const kernels = zigferencer.ops_vulkan;
const q8_0_block_elems = kernels.q8_0_block_elems;
const q8_0_block_bytes = kernels.q8_0_block_bytes;

/// Fill `weight_data` with a synthetic Q8_0 weight. Every block takes the f16 scale 1.0, and
/// the quants step through the full signed i8 range with a per-output offset, which drives sign
/// extension.
fn buildSyntheticWeight(
    weight_data: []u8,
    in_features: usize,
    out_features: usize,
) void {
    const blocks_per_output = in_features / q8_0_block_elems;
    const output_bytes = blocks_per_output * q8_0_block_bytes;
    std.debug.assert(weight_data.len == out_features * output_bytes);
    for (0..out_features) |j| {
        const output_off = j * output_bytes;
        for (0..blocks_per_output) |blk| {
            const blk_off = output_off + blk * q8_0_block_bytes;
            // The f16 value 1.0 has the bit pattern 0x3c00.
            std.mem.writeInt(u16, weight_data[blk_off..][0..2], 0x3c00, .little);
            for (0..q8_0_block_elems) |i| {
                // The output, block and element offsets make every (j, blk, i)
                // cell distinct across the full i8 range.
                const raw: i32 = @intCast((j + blk * 32 + i) % 251);
                const v: i8 = @intCast(raw - 125);
                weight_data[blk_off + 2 + i] = @bitCast(v);
            }
        }
    }
}

/// Fill `weight_data` as `buildSyntheticWeight` does, then give each block a scale that is no
/// power of two, so the f16 decode and the multiply order show in the bits.
fn buildScaledWeight(weight_data: []u8, in_features: usize, out_features: usize) void {
    buildSyntheticWeight(weight_data, in_features, out_features);
    const output_bytes = in_features / q8_0_block_elems * q8_0_block_bytes;
    for (0..out_features) |j| {
        for (0..in_features / q8_0_block_elems) |blk| {
            const scale: u16 = @intCast(0x3000 + (j * 7 + blk * 13) % 0x400);
            const at = j * output_bytes + blk * q8_0_block_bytes;
            std.mem.writeInt(u16, weight_data[at..][0..2], scale, .little);
        }
    }
}

/// Fill `weight_data` with a synthetic Q4_0 weight: 18-byte blocks of an f16 scale that is no
/// power of two and 16 bytes of nibbles that differ by output, block, and byte.
fn buildQ40Weight(weight_data: []u8, in_features: usize, out_features: usize) void {
    const blocks = in_features / q8_0_block_elems;
    const block_bytes = kernels.q4_0_block_bytes;
    std.debug.assert(weight_data.len == out_features * blocks * block_bytes);
    for (0..out_features) |j| {
        for (0..blocks) |blk| {
            const at = (j * blocks + blk) * block_bytes;
            const scale: u16 = @intCast(0x3000 + (j * 7 + blk * 13) % 0x400);
            std.mem.writeInt(u16, weight_data[at..][0..2], scale, .little);
            for (weight_data[at + 2 ..][0 .. block_bytes - 2], 0..) |*b, i| {
                b.* = @intCast((j * 5 + blk * 3 + i * 17) % 256);
            }
        }
    }
}

/// The runner of the host device, or a skip when the host has no usable Vulkan device.
fn openRunner(allocator: std.mem.Allocator) !*zigferencer.vulkan_runner.Runner {
    return zigferencer.vulkan_runner.Runner.init(allocator) catch |e| switch (e) {
        error.NoVulkanDevice,
        error.InitializationFailed,
        error.IncompatibleDriver,
        error.FeatureNotPresent,
        => return error.SkipZigTest,
        else => return e,
    };
}

fn runLinearQ80Check(
    allocator: std.mem.Allocator,
    in_features: usize,
    out_features: usize,
) !void {
    const runner = try openRunner(allocator);
    defer runner.deinit();

    const kernel = &runner.linear_q8_0;

    const blocks_per_output = in_features / q8_0_block_elems;
    const output_bytes = blocks_per_output * q8_0_block_bytes;
    const total_w_bytes = out_features * output_bytes;

    const input = try allocator.alloc(f32, in_features);
    defer allocator.free(input);

    const weight_bytes = try allocator.alloc(u8, total_w_bytes);
    defer allocator.free(weight_bytes);

    const out_gpu = try allocator.alloc(f32, out_features);
    defer allocator.free(out_gpu);

    const out_cpu = try allocator.alloc(f32, out_features);
    defer allocator.free(out_cpu);

    // `@sin(i)` is the input pattern of the linear bench cases in tools/bench.zig. It keeps
    // the numerics in a realistic range.
    for (input, 0..) |*v, i| {
        v.* = @sin(@as(f32, @floatFromInt(i)));
    }

    buildSyntheticWeight(weight_bytes, in_features, out_features);

    try kernel.runOneShot(input, weight_bytes, in_features, out_features, out_gpu);

    const w_tensor: Tensor = .{
        .dtype = .q8_0,
        .n_dims = 2,
        .shape = .{ @intCast(in_features), @intCast(out_features), 0, 0 },
        .byte_stride = .{ @intCast(output_bytes), 0, 0, 0 },
        .data = weight_bytes,
    };
    cpu_ops.linearF32Q80(input, w_tensor, out_cpu);

    for (0..out_features) |j| {
        if (@as(u32, @bitCast(out_gpu[j])) != @as(u32, @bitCast(out_cpu[j]))) {
            std.debug.print(
                "j={d} gpu={d} ({x:0>8}) cpu={d} ({x:0>8})  delta={d}\n",
                .{
                    j,
                    out_gpu[j],
                    @as(u32, @bitCast(out_gpu[j])),
                    out_cpu[j],
                    @as(u32, @bitCast(out_cpu[j])),
                    out_gpu[j] - out_cpu[j],
                },
            );
            return error.GpuMatmulDivergesFromCpu;
        }
    }
}

/// Run `LinearReduce` and compare each output to the lane-order reference.
fn runReduceCheck(
    allocator: std.mem.Allocator,
    in_features: usize,
    out_features: usize,
) !void {
    const runner = try openRunner(allocator);
    defer runner.deinit();

    const output_bytes = in_features / q8_0_block_elems * q8_0_block_bytes;
    const weight_bytes = try allocator.alloc(u8, out_features * output_bytes);
    defer allocator.free(weight_bytes);
    buildScaledWeight(weight_bytes, in_features, out_features);

    const input = try allocator.alloc(f32, in_features);
    defer allocator.free(input);
    for (input, 0..) |*v, i| {
        v.* = @sin(@as(f32, @floatFromInt(i)));
    }

    const out = try allocator.alloc(f32, out_features);
    defer allocator.free(out);

    // The lane-order oracle must also agree with the naive op, so GPU and oracle cannot share one
    // mistake such as a wrong lane stride.
    const naive = try allocator.alloc(f32, out_features);
    defer allocator.free(naive);
    const w_tensor: Tensor = .{
        .dtype = .q8_0,
        .n_dims = 2,
        .shape = .{ @intCast(in_features), @intCast(out_features), 0, 0 },
        .byte_stride = .{ @intCast(output_bytes), 0, 0, 0 },
        .data = weight_bytes,
    };
    cpu_ops.linearF32Q80(input, w_tensor, naive);
    const tolerance = kernels.LinearReduce.Quant.q8_0.tolerance.relative;
    var scale_max: f32 = 0;
    for (naive) |v| {
        scale_max = @max(scale_max, @abs(v));
    }
    for (naive, 0..) |v, j| {
        const want = kernels.LinearReduce.laneOrderOutput(weight_bytes, input, @intCast(j));
        try std.testing.expect(@abs(want - v) <= tolerance * scale_max);
    }

    var weight = try kernels.Q80Weight.init(&runner.ctx, weight_bytes, in_features, out_features);
    defer weight.deinit();

    var kernel = try kernels.LinearReduce.init(&runner.ctx, .q8_0);
    defer kernel.deinit();

    @memset(out, std.math.nan(f32));
    try kernel.dispatch(&weight, input, out);
    for (out, 0..) |got, j| {
        const want = kernels.LinearReduce.laneOrderOutput(weight_bytes, input, @intCast(j));
        if (@as(u32, @bitCast(got)) != @as(u32, @bitCast(want))) {
            std.debug.print("j={d} gpu={x:0>8} lane_order={x:0>8}\n", .{
                j,
                @as(u32, @bitCast(got)),
                @as(u32, @bitCast(want)),
            });
            return error.ReduceDivergesFromLaneOrder;
        }
    }
}

/// Run `LinearReduce.recordRows` over `rows` distinct input rows. Each output row must hold the
/// lane-order bits of its own input row, and the guard outputs after the last row must stay NaN.
fn runReduceRowsCheck(
    allocator: std.mem.Allocator,
    in_features: usize,
    out_features: usize,
    rows: u32,
) !void {
    const runner = try openRunner(allocator);
    defer runner.deinit();

    const output_bytes = in_features / q8_0_block_elems * q8_0_block_bytes;
    const weight_bytes = try allocator.alloc(u8, out_features * output_bytes);
    defer allocator.free(weight_bytes);
    buildScaledWeight(weight_bytes, in_features, out_features);

    // A row offset in the input pattern gives each row its own outputs.
    const input = try allocator.alloc(f32, rows * in_features);
    defer allocator.free(input);
    for (input, 0..) |*v, i| {
        v.* = @sin(@as(f32, @floatFromInt(i)));
    }

    // One guard block of `out_features` outputs follows the last row.
    const out = try allocator.alloc(f32, (rows + 1) * out_features);
    defer allocator.free(out);
    @memset(out, std.math.nan(f32));

    var weight = try kernels.Q80Weight.init(&runner.ctx, weight_bytes, in_features, out_features);
    defer weight.deinit();

    var kernel = try kernels.LinearReduce.init(&runner.ctx, .q8_0);
    defer kernel.deinit();

    try kernel.dispatchRows(&weight, input, rows, out);
    for (0..rows) |r| {
        const row_in = input[r * in_features ..][0..in_features];
        for (out[r * out_features ..][0..out_features], 0..) |got, j| {
            const want = kernels.LinearReduce.laneOrderOutput(weight_bytes, row_in, @intCast(j));
            if (@as(u32, @bitCast(got)) != @as(u32, @bitCast(want))) {
                std.debug.print("rows={d} row={d} j={d} gpu={x:0>8} lane_order={x:0>8}\n", .{
                    rows,
                    r,
                    j,
                    @as(u32, @bitCast(got)),
                    @as(u32, @bitCast(want)),
                });
                return error.RowDivergesFromLaneOrder;
            }
        }
    }

    for (out[rows * out_features ..]) |guard| {
        try std.testing.expect(std.math.isNan(guard));
    }
}

/// Run the Q4_0 form of `LinearReduce.recordRows` over `rows` distinct input rows. Each output row
/// must stay within the declared tolerance of `linearF32Q40` on its own input row, and the guard
/// outputs after the last row must stay NaN.
fn runQ40RowsCheck(
    allocator: std.mem.Allocator,
    in_features: usize,
    out_features: usize,
    rows: u32,
) !void {
    const runner = try openRunner(allocator);
    defer runner.deinit();

    const output_bytes = in_features / q8_0_block_elems * kernels.q4_0_block_bytes;
    const weight_bytes = try allocator.alloc(u8, out_features * output_bytes);
    defer allocator.free(weight_bytes);
    buildQ40Weight(weight_bytes, in_features, out_features);
    const w_tensor: Tensor = .{
        .dtype = .q4_0,
        .n_dims = 2,
        .shape = .{ @intCast(in_features), @intCast(out_features), 0, 0 },
        .byte_stride = .{ @intCast(output_bytes), 0, 0, 0 },
        .data = weight_bytes,
    };

    const input = try allocator.alloc(f32, rows * in_features);
    defer allocator.free(input);
    for (input, 0..) |*v, i| {
        v.* = @sin(@as(f32, @floatFromInt(i)));
    }

    // One guard block of `out_features` outputs follows the last row.
    const out = try allocator.alloc(f32, (rows + 1) * out_features);
    defer allocator.free(out);
    @memset(out, std.math.nan(f32));

    const ctx = &runner.ctx;
    var weight = try kernels.Q80Weight.initQ40(ctx, weight_bytes, in_features, out_features);
    defer weight.deinit();

    var kernel = try kernels.LinearReduce.init(&runner.ctx, .q4_0);
    defer kernel.deinit();

    try kernel.dispatchRows(&weight, input, rows, out);
    const want = try allocator.alloc(f32, out_features);
    defer allocator.free(want);
    const tolerance = kernels.LinearReduce.Quant.q4_0.tolerance.relative;
    for (0..rows) |r| {
        cpu_ops.linearF32Q40(input[r * in_features ..][0..in_features], w_tensor, want);
        var scale_max: f32 = 0;
        for (want) |v| {
            scale_max = @max(scale_max, @abs(v));
        }

        for (out[r * out_features ..][0..out_features], want, 0..) |got, v, j| {
            if (!(@abs(got - v) <= tolerance * scale_max)) {
                const args = .{ rows, r, j, got, v };
                std.debug.print("rows={d} row={d} j={d} gpu={e} cpu={e}\n", args);
                return error.Q40RowDivergesFromCpu;
            }
        }
    }

    for (out[rows * out_features ..]) |guard| {
        try std.testing.expect(std.math.isNan(guard));
    }
}

// -- tests ------------------------------------------------------------------

test "linearF32Q80: GPU bit-exact to CPU naive, k=64 n=32" {
    try runLinearQ80Check(std.testing.allocator, 64, 32);
}

test "linearF32Q80: GPU bit-exact to CPU naive, k=128 n=33" {
    // k spans more than one block pair, which covers more reduction terms.
    // n=33 forces a second, half-empty workgroup, so the kernel runs the
    // early-out path that the `j >= params.n` guard takes.
    try runLinearQ80Check(std.testing.allocator, 128, 33);
}

test "linearF32Q80: GPU bit-exact to CPU naive, k=576 n=49" {
    // The SmolLM2 lm_head has k=576. n=49 is a small slice of a 49152-wide
    // head, kept tiny so the test runs fast.
    try runLinearQ80Check(std.testing.allocator, 576, 49);
}

test "LinearReduce: the kernel gives the lane-order bits, k=1056 n=49" {
    // k=1056 is 33 blocks, so lane 0 owns 2 blocks and the other lanes 1.
    try runReduceCheck(std.testing.allocator, 1056, 49);
}

test "LinearReduce: the grid folds onto y, k=32 n=65537" {
    // 65537 outputs need 65537 groups, so the grid folds onto y, and its last line holds groups
    // past n.
    try runReduceCheck(std.testing.allocator, 32, 65537);
}

test "LinearReduce: each row of `recordRows` gives the lane-order bits, none past the last row" {
    // The counts hold the widest per-row step of the fused runners and one row past it.
    for ([_]u32{ 1, 2, 7, 8, 9 }) |rows| {
        try runReduceRowsCheck(std.testing.allocator, 1056, 49, rows);
    }
}

test "LinearReduce: a row offset on a grid that folds onto y, k=32 n=65537 rows=2" {
    // Row 1 writes at the offset 65537 through a grid whose last line holds groups past n.
    try runReduceRowsCheck(std.testing.allocator, 32, 65537, 2);
}

test "LinearReduce Q4_0: each row of `recordRows` stays within the tolerance, none past the last" {
    // The fused runners record one Q4_0 row, and the offsets of rows past it must also hold.
    for ([_]u32{ 1, 2, 7 }) |rows| {
        try runQ40RowsCheck(std.testing.allocator, 1056, 49, rows);
    }

    // Row 1 writes at the offset 65537 through a grid whose last line holds groups past n.
    try runQ40RowsCheck(std.testing.allocator, 32, 65537, 2);
}
