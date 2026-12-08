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
//! F32. The F32 form of `LinearReduce` gives the bits of its lane-order twin, `laneOrderOutputF32`.
//! The twin stays within the declared tolerance of the naive op, so a twin and a kernel cannot
//! share one mistake.
//!
//! Q2_0. The span matvec `LinearSpan` keeps two invariants. Each output stays within the declared
//! tolerance of the f64 sum of the file weights, and each row of a dispatch of R rows has the bits
//! of a one-row dispatch of that row. The load repacks the codes, and the f64 sum reads the file,
//! so a repack fault shows. The Q2_0 batch and GEMM kernels reorder the reduction, so their oracle
//! is `linearF32Q20` within the declared tolerance.
//!
//! Faults. A divergence names one of three faults. The reduction order does not match, the f16 to
//! f32 decode of the scale differs, or the i8 byte decode differs. A tolerance absorbs all three.
//!
//! Skips. The test returns `error.SkipZigTest` when Vulkan cannot start, which covers a host with
//! no driver and a device with a missing feature.
//!
//! Device. `limits.software_device_env` set to 1 takes the software device and no other, so a
//! run on a host without a free GPU checks the kernels on the CPU.

const std = @import("std");
const zigferencer = @import("zigferencer");
const vulkan_device = @import("vulkan_device.zig");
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

/// Fill `weight_data` with a random Q2_0 weight: 18-byte blocks of an f16 scale in [0.005, 0.025)
/// and 16 random code bytes, the scale range of a real Q2_0 file.
fn buildQ20Weight(weight_data: []u8, in_features: usize, out_features: usize, seed: u64) void {
    const blocks = in_features / kernels.q2_0_block_elems;
    const block_bytes = kernels.q2_0_block_bytes;
    std.debug.assert(weight_data.len == out_features * blocks * block_bytes);
    var prng: std.Random.DefaultPrng = .init(seed);
    const r = prng.random();
    for (0..out_features * blocks) |b| {
        const block = weight_data[b * block_bytes ..][0..block_bytes];
        const scale: f16 = @floatCast(0.005 + 0.02 * r.float(f32));
        std.mem.writeInt(u16, block[0..2], @bitCast(scale), .little);
        r.bytes(block[2..]);
    }
}

/// Replace each code 3 of a Q2_0 image by code 1, so the levels are -1, 0, and 1 and their mean is
/// 0. A real Q2_0 file holds no code 3.
fn dropQ20Code3(weight_data: []u8) void {
    const block_bytes = kernels.q2_0_block_bytes;
    std.debug.assert(weight_data.len % block_bytes == 0);
    for (0..weight_data.len / block_bytes) |b| {
        for (weight_data[b * block_bytes + 2 ..][0 .. block_bytes - 2]) |*byte| {
            // A pair of 11 becomes 01: clear the high bit where both bits are set.
            const both = byte.* & (byte.* >> 1) & 0x55;
            byte.* &= ~(both << 1);
        }
    }
}

/// The Q2_0 tensor over `weight_bytes`, in the GGUF shape {in, out}.
fn q20Tensor(weight_bytes: []const u8, in_features: usize, out_features: usize) Tensor {
    const blocks = in_features / kernels.q2_0_block_elems;
    return .{
        .dtype = .q2_0,
        .n_dims = 2,
        .shape = .{ @intCast(in_features), @intCast(out_features), 0, 0 },
        .byte_stride = .{ @intCast(blocks * kernels.q2_0_block_bytes), 0, 0, 0 },
        .data = weight_bytes,
    };
}

/// The largest error of `got` against `want`, over the largest magnitude of `want`: the measure
/// of a `.relative` tolerance.
fn relativeError(got: []const f32, want: []const f32) f32 {
    std.debug.assert(got.len == want.len);
    var scale_max: f32 = 0;
    var err_max: f32 = 0;
    for (got, want) |g, w| {
        scale_max = @max(scale_max, @abs(w));
        err_max = @max(err_max, @abs(g - w));
    }

    std.debug.assert(scale_max > 0);
    return err_max / scale_max;
}

/// The runner of the host device, or a skip when the host has no usable Vulkan device. With
/// `limits.software_device_env` set to 1 it takes the software device and no other.
fn openRunner(allocator: std.mem.Allocator) !*zigferencer.vulkan_runner.Runner {
    const options = try vulkan_device.options(allocator);
    return zigferencer.vulkan_runner.Runner.initWith(allocator, options) catch |e| switch (e) {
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

/// The f64 sum of output `j` of a GGUF Q2_0 image over `input`, from the file bytes.
fn q20ExactOutput(gguf: []const u8, input: []const f32, j: usize) f64 {
    const blocks = input.len / kernels.q2_0_block_elems;
    const output_bytes = blocks * kernels.q2_0_block_bytes;
    const weight = gguf[j * output_bytes ..][0..output_bytes];
    var sum: f64 = 0;
    for (0..blocks) |blk| {
        const block = weight[blk * kernels.q2_0_block_bytes ..][0..kernels.q2_0_block_bytes];
        const scale: f16 = @bitCast(std.mem.readInt(u16, block[0..2], .little));
        const xs = input[blk * kernels.q2_0_block_elems ..][0..kernels.q2_0_block_elems];
        for (xs, 0..) |x, i| {
            const code: u2 = @truncate(block[2 + i / 4] >> @intCast(2 * (i % 4)));
            const level: f64 = @floatFromInt(@as(i32, code) - 1);
            sum += @as(f64, x) * @as(f64, scale) * level;
        }
    }

    return sum;
}

/// The input rows and codes of a span check.
const SpanInput = enum {
    /// Zero-mean inputs over 12 binades and random codes. A change of the add order shows in the
    /// bits.
    spread,
    /// Inputs with a common offset of 8 and one outlier channel of 512, and codes 0 to 2 only, as
    /// in a real Q2_0 file. The offset then cancels in each output, so the outputs are small
    /// against the sum of |weight * input| that bounds the rounding error.
    offset_outlier,
};

/// Run `LinearSpan` over `rows` distinct input rows in one dispatch. Each output must stay within
/// the declared tolerance of the f64 sum, relative to the largest output of its row. Each row must
/// hold the bits of a one-row dispatch of that row, and the guard outputs after the last row must
/// stay NaN. Returns the largest relative error.
fn runQ20SpanCheck(
    allocator: std.mem.Allocator,
    in_features: usize,
    out_features: usize,
    rows: u32,
    form: SpanInput,
) !f64 {
    const runner = try openRunner(allocator);
    defer runner.deinit();

    const blocks = in_features / kernels.q2_0_block_elems;
    const weight_bytes = try allocator.alloc(u8, out_features * blocks * kernels.q2_0_block_bytes);
    defer allocator.free(weight_bytes);
    buildQ20Weight(weight_bytes, in_features, out_features, 0x9207 + rows);
    if (form == .offset_outlier) {
        dropQ20Code3(weight_bytes);
    }

    const input = try allocator.alloc(f32, rows * in_features);
    defer allocator.free(input);
    for (input, 0..) |*v, i| {
        const wave = @sin(@as(f32, @floatFromInt(i)));
        v.* = switch (form) {
            .spread => wave * std.math.scalbn(@as(f32, 1.0), @as(i32, @intCast(i % 13)) - 6),
            .offset_outlier => if (i % in_features == 37) 512.0 else 8.0 + wave,
        };
    }

    // One guard block of `out_features` outputs follows the last row.
    const out = try allocator.alloc(f32, (rows + 1) * out_features);
    defer allocator.free(out);
    @memset(out, std.math.nan(f32));
    const one_row = try allocator.alloc(f32, out_features);
    defer allocator.free(one_row);

    const ctx = &runner.ctx;
    var weight = try kernels.Q80Weight.initQ20(ctx, weight_bytes, in_features, out_features);
    defer weight.deinit();

    var kernel = try kernels.LinearSpan.init(ctx, .q2_0);
    defer kernel.deinit();

    try kernel.dispatchRows(&weight, input, rows, out);
    const exact = try allocator.alloc(f64, out_features);
    defer allocator.free(exact);
    const tolerance = kernels.LinearSpan.Quant.q2_0.tolerance.relative;
    var err_max: f64 = 0;
    for (0..rows) |r| {
        const row_in = input[r * in_features ..][0..in_features];
        const got = out[r * out_features ..][0..out_features];
        try kernel.dispatch(&weight, row_in, one_row);

        var scale_max: f64 = 0;
        for (exact, 0..) |*e, j| {
            e.* = q20ExactOutput(weight_bytes, row_in, j);
            scale_max = @max(scale_max, @abs(e.*));
        }

        for (got, one_row, exact, 0..) |g, single, e, j| {
            const err = @abs(@as(f64, g) - e) / scale_max;
            err_max = @max(err_max, err);
            const same = @as(u32, @bitCast(g)) == @as(u32, @bitCast(single));
            if (same and err <= tolerance) continue;

            const args = .{ in_features, out_features, rows, r, j, g, single, e, err };
            std.debug.print(
                "k={d} n={d} rows={d} row={d} j={d} span={e} one_row={e} exact={e} rel={e}\n",
                args,
            );
            return if (same) error.Q20SpanPastTolerance else error.Q20SpanRowDiffersFromOneRow;
        }
    }

    for (out[rows * out_features ..]) |guard| {
        try std.testing.expect(std.math.isNan(guard));
    }

    return err_max;
}

/// Run the F32 form of `LinearReduce.recordRows`, which takes the rows on the z axis of one grid.
/// Each output row must hold the bits of `laneOrderOutputF32` on its own input row, and the guard
/// outputs after the last row must stay NaN.
fn runF32RowsCheck(
    allocator: std.mem.Allocator,
    quant: kernels.LinearReduce.Quant,
    in_features: usize,
    out_features: usize,
    rows: u32,
) !void {
    const runner = try openRunner(allocator);
    defer runner.deinit();

    const weight_values = try allocator.alloc(f32, out_features * in_features);
    defer allocator.free(weight_values);
    var prng: std.Random.DefaultPrng = .init(0xF320 + rows);
    for (weight_values) |*v| {
        v.* = prng.random().floatNorm(f32) * 0.02;
    }

    const input = try allocator.alloc(f32, rows * in_features);
    defer allocator.free(input);
    for (input, 0..) |*v, i| {
        v.* = @sin(@as(f32, @floatFromInt(i)));
    }

    const out = try allocator.alloc(f32, (rows + 1) * out_features);
    defer allocator.free(out);
    @memset(out, std.math.nan(f32));

    const ctx = &runner.ctx;
    var weight = try kernels.Q80Weight.initF32(ctx, weight_values, in_features, out_features);
    defer weight.deinit();

    var kernel = try kernels.LinearReduce.init(ctx, quant);
    defer kernel.deinit();

    try kernel.dispatchRows(&weight, input, rows, out);
    const Reduce = kernels.LinearReduce;
    for (0..rows) |r| {
        const row_in = input[r * in_features ..][0..in_features];
        for (out[r * out_features ..][0..out_features], 0..) |got, j| {
            const want = Reduce.laneOrderOutputF32(weight_values, row_in, @intCast(j));
            if (@as(u32, @bitCast(got)) != @as(u32, @bitCast(want))) {
                const args = .{ rows, r, j, @as(u32, @bitCast(got)), @as(u32, @bitCast(want)) };
                std.debug.print("rows={d} row={d} j={d} gpu={x:0>8} lane_order={x:0>8}\n", args);
                return error.F32RowDivergesFromLaneOrder;
            }
        }
    }

    for (out[rows * out_features ..]) |guard| {
        try std.testing.expect(std.math.isNan(guard));
    }
}

/// Run a Q2_0 batch-form kernel, `LinearBatch` or `LinearGemm`, over `b` rows, and return its
/// relative error against `linearF32Q20`. The caller checks the error against the tolerance.
fn q20BatchError(allocator: std.mem.Allocator, kernel: anytype, b: usize, k: usize, n: usize) !f32 {
    const blocks = k / kernels.q2_0_block_elems;
    const weight_bytes = try allocator.alloc(u8, n * blocks * kernels.q2_0_block_bytes);
    defer allocator.free(weight_bytes);
    buildQ20Weight(weight_bytes, k, n, 0x9202 + b);

    const input = try allocator.alloc(f32, b * k);
    defer allocator.free(input);
    for (input, 0..) |*v, i| {
        v.* = @sin(@as(f32, @floatFromInt(i)));
    }

    const got = try allocator.alloc(f32, b * n);
    defer allocator.free(got);
    try kernel.runOneShot(input, weight_bytes, b, k, n, got);

    const want = try allocator.alloc(f32, b * n);
    defer allocator.free(want);
    cpu_ops.linearF32Q20Batch(input, q20Tensor(weight_bytes, k, n), want, b, n);
    return relativeError(got, want);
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

test "laneOrderOutputF32: the twin stays within the F32 reduce tolerance at the gate width" {
    const allocator = std.testing.allocator;
    const k = 5120;
    const n = 48;
    const weight = try allocator.alloc(f32, n * k);
    defer allocator.free(weight);
    var prng: std.Random.DefaultPrng = .init(0xF321);
    for (weight) |*v| {
        v.* = prng.random().floatNorm(f32) * 0.02;
    }

    var input: [k]f32 = undefined;
    for (&input, 0..) |*v, i| {
        v.* = @sin(@as(f32, @floatFromInt(i)));
    }

    const w_tensor: Tensor = .{
        .dtype = .f32,
        .n_dims = 2,
        .shape = .{ k, n, 0, 0 },
        .byte_stride = .{ k * @sizeOf(f32), 0, 0, 0 },
        .data = std.mem.sliceAsBytes(weight),
    };
    var want: [n]f32 = undefined;
    cpu_ops.linearF32(&input, w_tensor, &want);
    var twin: [n]f32 = undefined;
    for (&twin, 0..) |*v, j| {
        v.* = kernels.LinearReduce.laneOrderOutputF32(weight, &input, @intCast(j));
    }

    const tolerance = kernels.LinearReduce.Quant.f32.tolerance.relative;
    try std.testing.expect(relativeError(&twin, &want) <= tolerance);
}

test "LinearSpan Q2_0: each row keeps the one-row bits and the tolerance of the f64 sum" {
    const allocator = std.testing.allocator;
    const limits = zigferencer.limits;
    // Shapes as {k, n}: two Bonsai-27B widths and a tail of 66 blocks with n one past a group.
    // All three take 4 segments.
    const shapes = [_][2]usize{ .{ 5120, 2048 }, .{ 17408, 512 }, .{ 4224, 1025 } };
    for (shapes) |shape| {
        try std.testing.expectEqual(@as(u32, 4), limits.spanSegments(
            @intCast(shape[0]),
            @intCast(shape[1]),
        ));
        for ([_]u32{ 1, 3, kernels.LinearSpan.rows_max }) |rows| {
            _ = try runQ20SpanCheck(allocator, shape[0], shape[1], rows, .spread);
        }
    }
}

test "LinearSpan Q2_0: a common input offset and one outlier channel stay within the tolerance" {
    const allocator = std.testing.allocator;
    // Shapes as {k, n}: the Bonsai-27B widths of 4 and 2 segments.
    const shapes = [_][2]usize{ .{ 5120, 2048 }, .{ 17408, 512 }, .{ 5120, 17408 } };
    for (shapes) |shape| {
        for ([_]u32{ 1, kernels.LinearSpan.rows_max }) |rows| {
            _ = try runQ20SpanCheck(allocator, shape[0], shape[1], rows, .offset_outlier);
        }
    }
}

test "LinearSpan Q2_0: one and two segments with many words for each lane" {
    const allocator = std.testing.allocator;
    const limits = zigferencer.limits;
    // Shapes as {k, n, segments}. At k = 5120 a lane of two segments takes 5 words, and a lane of
    // one segment takes 10. n = 17408 is the Bonsai-27B gate width, and n = 32765 ends in a short
    // group.
    const shapes = [_][3]u32{ .{ 5120, 17408, 2 }, .{ 5120, 32765, 1 } };
    for (shapes) |shape| {
        try std.testing.expectEqual(shape[2], limits.spanSegments(shape[0], shape[1]));
        for ([_]u32{ 1, 3, kernels.LinearSpan.rows_max }) |rows| {
            _ = try runQ20SpanCheck(allocator, shape[0], shape[1], rows, .spread);
        }
    }
}

test "LinearSpan Q2_0: every row count of one and two segments, with tail groups" {
    const allocator = std.testing.allocator;
    const limits = zigferencer.limits;
    // Shapes as {k, n, segments}. n = 32765 ends in a short group at one segment, and n = 16390
    // ends in a short workgroup at two. k = 128 gives each lane of a segment no word or one.
    const shapes = [_][3]u32{ .{ 64, 32765, 1 }, .{ 128, 16390, 2 }, .{ 64, 5, 4 } };
    for (shapes) |shape| {
        try std.testing.expectEqual(shape[2], limits.spanSegments(shape[0], shape[1]));
        var rows: u32 = 1;
        while (rows <= kernels.LinearSpan.rows_max) : (rows += 1) {
            _ = try runQ20SpanCheck(allocator, shape[0], shape[1], rows, .spread);
        }
    }
}

test "LinearReduce F32: the lane-order bits at each k remainder and row count" {
    // The Inkling-2 router [2304, 128] at decode, a draft round, and a prefill chunk. A step of 8
    // loads covers 256 values of k, so 100 runs the single loop alone, 300 and 5120 + 40 run both
    // loops with lanes of unequal counts, and 5120 runs whole steps. A k that is no multiple of 32
    // leaves the last lanes short.
    for ([_]u32{ 1, 3, 128 }) |rows| {
        try runF32RowsCheck(std.testing.allocator, .f32, 2304, 128, rows);
    }
    for ([_]usize{ 100, 300, 5120, 5160 }) |k| {
        try runF32RowsCheck(std.testing.allocator, .f32, k, 33, 2);
    }

    // The Qwen GDN gate shape [5120, 48] of Bonsai-27B: decode, a draft round, rows past a full
    // wave of outputs, and the most rows of one step.
    for ([_]u32{ 1, 3, 70, zigferencer.limits.step_rows_max }) |rows| {
        try runF32RowsCheck(std.testing.allocator, .f32, 5120, 48, rows);
    }
}

test "LinearBatch and LinearGemm Q2_0: each stays within its tolerance of linearF32Q20" {
    const allocator = std.testing.allocator;
    const runner = try openRunner(allocator);
    defer runner.deinit();

    var batch = try kernels.LinearBatch.init(&runner.ctx, .q2_0);
    defer batch.deinit();

    var gemm = try kernels.LinearGemm.init(&runner.ctx, .q2_0);
    defer gemm.deinit();

    // Shapes as {b, k, n}: tails of both tiles, one GEMM tile, and two Bonsai-27B widths. At
    // k = 1216 two full code groups come before a short group of 12 words, so a k-tile of the
    // short group reads two slots.
    const shapes = [_][3]usize{
        .{ 5, 64, 40 },
        .{ 70, 192, 200 },
        .{ 64, 128, 64 },
        .{ 70, 1216, 72 },
        .{ 9, 1216, 40 },
        .{ 9, 5120, 96 },
        .{ 67, 17408, 64 },
    };
    for (shapes) |sh| {
        const batch_err = try q20BatchError(allocator, &batch, sh[0], sh[1], sh[2]);
        try std.testing.expect(batch_err <= kernels.LinearBatch.Quant.q2_0.tolerance.relative);
        const gemm_err = try q20BatchError(allocator, &gemm, sh[0], sh[1], sh[2]);
        try std.testing.expect(gemm_err <= kernels.LinearGemm.Quant.q2_0.tolerance.relative);
    }
}
