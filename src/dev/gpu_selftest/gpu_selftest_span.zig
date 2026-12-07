//! The span check of `gpu-selftest`: the Q2_0 span matvec `LinearSpan` of a step of 1 to 8 rows,
//! at the matmul shapes of Ternary-Bonsai-2.5-27B and a tail.
//!
//! Check. `rel_rms_vs_exact` is the error of a dispatch against the f64 sum of the GGUF weights,
//! over the rms of that sum, on a sample of at most `exact_outputs_max` outputs of each row.
//! `rel_max_vs_exact` is the largest error over the largest sum of its row. It must stay within
//! the declared tolerance of the kernel. `bits_vs_one_row` counts the outputs of an R-row dispatch
//! whose f32 bits differ from a one-row dispatch of the same row. It must be 0, because the draft
//! verify and the same-slot steps take each row with the bits of a one-row step.
//!
//! Rates. `gpu_selftest_rate.zig` times each dispatch over rotated weight copies. `us` is the
//! median time of one step. `GBps` counts the weight bytes once for a step, so the rate of a
//! dispatch that costs nothing for a second row doubles at 2 rows. A line of a real model step
//! decides more than these lines, because a lone dispatch does not run at the clock of a full step.
//!
//! Comptime. The `use_vulkan` build option turns the Vulkan imports into `void` on a CPU build, so
//! the pure host logic and its tests compile there.

const std = @import("std");
const build_options = @import("build_options");

const zigferencer = @import("zigferencer");

const context = zigferencer.cli.context;
const limits = zigferencer.limits;
const rate_mod = @import("gpu_selftest_rate.zig");
const gpu_selftest_roof = @import("gpu_selftest_roof.zig");
// These imports resolve to `void` on a CPU build, so the file still compiles there.
const vk = if (build_options.use_vulkan) @import("vulkan") else void;
const vulkan_ctx = if (build_options.use_vulkan) zigferencer.vulkan_ctx else void;
const kernels = if (build_options.use_vulkan) zigferencer.ops_vulkan else void;

// -- constants --------------------------------------------------------------

/// The most rows of one step of the check: the most rows of one span dispatch.
const rows_max: u32 = limits.span_rows_max;

/// The weight copies of one shape hold at least this many bytes, four times a 128 MiB last-level
/// cache, so a run finds its weights out of that cache.
const rotate_bytes: u64 = 512 << 20;
const copies_max: u32 = 16;

/// The most outputs of one row that the f64 sum checks. A wider shape checks every
/// `exactStride` output, so the lm_head check stays short on the CPU.
const exact_outputs_max: u32 = 4096;

/// The values and the bytes of one GGUF Q2_0 block.
const q20_block_values: u32 = zigferencer.dtype.blockSize(.q2_0);
const q20_block_bytes: u32 = zigferencer.dtype.bytesPerBlock(.q2_0);

const bytes_per_mib: f64 = 1 << 20;

/// The matvecs of Ternary-Bonsai-2.5-27B, and a tail. In the tail, k = 4224 is 66 blocks and n is
/// 1 past a multiple of the outputs of a workgroup.
const shapes = [_]Shape{
    .{ .name = "ffn_gate_up", .k = 5120, .n = 17408 },
    .{ .name = "ffn_down", .k = 17408, .n = 5120 },
    .{ .name = "gdn_qkv", .k = 5120, .n = 10240 },
    .{ .name = "gdn_z", .k = 5120, .n = 6144 },
    .{ .name = "ssm_out_o_proj", .k = 6144, .n = 5120 },
    .{ .name = "attn_q", .k = 5120, .n = 12288 },
    .{ .name = "attn_k_v", .k = 5120, .n = 1024 },
    .{ .name = "lm_head", .k = 5120, .n = 248320 },
    .{ .name = "tail", .k = 4224, .n = 1025 },
};

// -- types ------------------------------------------------------------------

/// The flags of `gpu-selftest span`.
pub const Options = struct {
    repeat: u32,
    seed: u64,
};

const Shape = gpu_selftest_roof.Shape;

/// Gives `recordRows` of the span kernel the name that the rate harness calls.
const SpanRecorder = struct {
    kernel: *kernels.LinearSpan,

    pub fn recordInto(
        self: *SpanRecorder,
        cb: vk.CommandBuffer,
        set: vk.DescriptorSet,
        k: u32,
        n: u32,
        rows: u32,
    ) void {
        self.kernel.recordRows(cb, set, k, n, rows);
    }
};

/// The error of a dispatch against the f64 sum.
pub const ExactError = struct {
    rel_rms: f64,
    rel_max: f64,
};

// -- api --------------------------------------------------------------------

/// Run the checks and the rate lines of each shape at each row count.
pub fn spanCheck(ctx: context.Context, opts: Options) !void {
    const w = &ctx.stdout.interface;
    const args = zigferencer.cli.args;
    if (opts.repeat < 1 or opts.repeat > rate_mod.repeat_max) {
        return args.fail(ctx.io, "--repeat must be 1..{d}", .{rate_mod.repeat_max});
    }

    const ctxp = try ctx.arena.create(vulkan_ctx.Context);
    ctxp.* = try vulkan_ctx.Context.init(ctx.arena, ctx.vk_options);
    defer ctxp.deinit();

    _ = try gpu_selftest_roof.printDevice(ctx, ctxp);

    var kernel = try kernels.LinearSpan.init(ctxp, .q2_0);
    defer kernel.deinit();

    const rate = try ctx.arena.create(rate_mod.Rate);
    rate.* = try rate_mod.Rate.init(ctxp);
    defer rate.deinit();

    try w.print("span seed={d} repeat={d} form=f32 outputs={d}\n", .{
        opts.seed,
        opts.repeat,
        limits.span_outputs,
    });
    try w.print("span pipelines built_ms", .{});
    for (kernel.build_ns, 1..) |ns, rows| {
        try w.print(" rows{d}={d:.1}", .{ rows, @as(f64, @floatFromInt(ns)) / 1e6 });
    }
    try w.print("\n", .{});
    var bad: u32 = 0;
    for (shapes, 0..) |shape, i| {
        const seed = opts.seed +% i;
        bad += try runShape(ctx, ctxp, rate, &kernel, shape, seed, opts.repeat);
    }

    try w.print("span RESULT: {s} (lines that fail the check: {d})\n", .{
        if (bad == 0) "PASS" else "FAIL",
        bad,
    });
    try w.flush();
    if (bad != 0) return error.SpanCheckFailed;
}

/// The bytes that one matvec reads: the codes and the f16 scales.
pub fn weightBytes(k: u32, n: u32) u64 {
    std.debug.assert(k % q20_block_values == 0);
    return @as(u64, n) * (k / q20_block_values) * q20_block_bytes;
}

/// The weight copies of one shape: enough to hold `rotate` bytes, from 1 to `copies_max`.
pub fn copyCount(weight_bytes: u64, rotate: u64) u32 {
    std.debug.assert(weight_bytes >= 1);
    const wanted = std.math.divCeil(u64, rotate, weight_bytes) catch unreachable;
    return @intCast(std.math.clamp(wanted, 1, copies_max));
}

/// The step between the checked outputs of a row of `n` outputs.
pub fn exactStride(n: u32) u32 {
    std.debug.assert(n >= 1);
    const stride = std.math.divCeil(u32, n, exact_outputs_max) catch unreachable;
    std.debug.assert(std.math.divCeil(u32, n, stride) catch unreachable <= exact_outputs_max);
    return stride;
}

/// The f64 sum of output `j` of a GGUF Q2_0 image over `input`, from the file bytes.
pub fn exactOutput(gguf: []const u8, input: []const f32, j: u32) f64 {
    std.debug.assert(input.len % q20_block_values == 0);
    const blocks = input.len / q20_block_values;
    const output_bytes = blocks * q20_block_bytes;
    std.debug.assert(gguf.len >= (@as(usize, j) + 1) * output_bytes);

    const weight = gguf[@as(usize, j) * output_bytes ..][0..output_bytes];
    var sum: f64 = 0;
    for (0..blocks) |blk| {
        const block = weight[blk * q20_block_bytes ..][0..q20_block_bytes];
        const scale: f16 = @bitCast(std.mem.readInt(u16, block[0..2], .little));
        const xs = input[blk * q20_block_values ..][0..q20_block_values];
        for (xs, 0..) |x, i| {
            const code: u2 = @truncate(block[2 + i / 4] >> @intCast(2 * (i % 4)));
            const level: f64 = @floatFromInt(@as(i32, code) - 1);
            sum += @as(f64, x) * @as(f64, scale) * level;
        }
    }

    return sum;
}

/// The error of `got` against the f64 sums `exact` of the same outputs of `rows` rows. The rms
/// error divides by the rms of the sums, and the largest error divides by the largest sum of its
/// row.
pub fn exactError(got: []const f32, exact: []const f64, rows: u32) ExactError {
    std.debug.assert(got.len == exact.len);
    std.debug.assert(rows >= 1);
    std.debug.assert(got.len % rows == 0);

    const per_row = got.len / rows;
    var err_sq: f64 = 0;
    var ref_sq: f64 = 0;
    var rel_max: f64 = 0;
    for (0..rows) |r| {
        const g = got[r * per_row ..][0..per_row];
        const e = exact[r * per_row ..][0..per_row];
        var scale_max: f64 = 0;
        for (e) |v| {
            scale_max = @max(scale_max, @abs(v));
        }
        for (g, e) |gv, ev| {
            const d = @as(f64, gv) - ev;
            err_sq += d * d;
            ref_sq += ev * ev;
            if (scale_max > 0) {
                rel_max = @max(rel_max, @abs(d) / scale_max);
            }
        }
    }

    const rel_rms = if (ref_sq > 0) @sqrt(err_sq / ref_sq) else @sqrt(err_sq);
    return .{ .rel_rms = rel_rms, .rel_max = rel_max };
}

// -- helpers ----------------------------------------------------------------

/// Build the weight copies of a shape, print one line for each row count, and free the copies.
/// Returns the count of the lines that fail the check.
fn runShape(
    ctx: context.Context,
    ctxp: *const vulkan_ctx.Context,
    rate: *rate_mod.Rate,
    kernel: *kernels.LinearSpan,
    shape: Shape,
    seed: u64,
    repeat: u32,
) !u32 {
    const w = &ctx.stdout.interface;
    const k = shape.k;
    const n = shape.n;
    const bytes = weightBytes(k, n);
    const segments = limits.spanSegments(k, n);

    // One host image in GGUF layout serves every copy, and one input serves every row count.
    var prng: std.Random.DefaultPrng = .init(seed);
    const random = prng.random();
    const gguf = try ctx.gpa.alloc(u8, bytes);
    defer ctx.gpa.free(gguf);
    fillWeight(gguf, random);

    const input = try ctx.gpa.alloc(f32, @as(usize, rows_max) * k);
    defer ctx.gpa.free(input);
    for (input) |*x| {
        x.* = random.float(f32) * 2.0 - 1.0;
    }

    const copies = copyCount(bytes, rotate_bytes);
    var weights: [copies_max]kernels.Q80Weight = undefined; // `built` entries hold a weight
    var built: u32 = 0;
    defer for (weights[0..built]) |*wt| {
        wt.deinit();
    };
    while (built < copies) : (built += 1) {
        weights[built] = try kernels.Q80Weight.initQ20(ctxp, gguf, k, n);
    }

    const in_bytes = @as(u64, rows_max) * k * @sizeOf(f32);
    const out_bytes = @as(u64, rows_max) * n * @sizeOf(f32);
    const one_in_bytes = @as(u64, k) * @sizeOf(f32);
    var input_buffer: kernels.DeviceBuffer = .{ .ctx = ctxp };
    defer input_buffer.deinit();
    try input_buffer.ensure(in_bytes);
    var one_input_buffer: kernels.DeviceBuffer = .{ .ctx = ctxp };
    defer one_input_buffer.deinit();
    try one_input_buffer.ensure(one_in_bytes);
    var output_buffer: kernels.DeviceBuffer = .{ .ctx = ctxp };
    defer output_buffer.deinit();
    try output_buffer.ensure(out_bytes);
    try rate.upload(&input_buffer, @ptrCast(input));

    // The bindings of each copy: the input, the scales, the codes, and the output.
    var infos: [copies_max][4]vk.DescriptorBufferInfo = undefined;
    var copy_infos: [copies_max][]const vk.DescriptorBufferInfo = undefined;
    for (weights[0..copies], infos[0..copies], copy_infos[0..copies]) |*wt, *info, *slot| {
        info.* = .{
            .{ .buffer = input_buffer.buffer, .offset = 0, .range = in_bytes },
            wt.scales,
            wt.quants,
            .{ .buffer = output_buffer.buffer, .offset = 0, .range = out_bytes },
        };
        slot.* = info;
    }
    const one_infos = [4]vk.DescriptorBufferInfo{
        .{ .buffer = one_input_buffer.buffer, .offset = 0, .range = one_in_bytes },
        weights[0].scales,
        weights[0].quants,
        .{ .buffer = output_buffer.buffer, .offset = 0, .range = out_bytes },
    };

    // The f64 sums of the checked outputs of each row.
    const stride = exactStride(n);
    const checked = std.math.divCeil(u32, n, stride) catch unreachable;
    const exact = try ctx.gpa.alloc(f64, @as(usize, rows_max) * checked);
    defer ctx.gpa.free(exact);
    for (0..rows_max) |row| {
        const row_in = input[row * k ..][0..k];
        for (exact[row * checked ..][0..checked], 0..) |*e, i| {
            e.* = exactOutput(gguf, row_in, @intCast(i * stride));
        }
    }

    // The bits of a one-row dispatch of each row, from its own input buffer.
    var recorder: SpanRecorder = .{ .kernel = kernel };
    const set = kernel.oneshot.desc_set;
    const one_row_bits = try ctx.gpa.alloc(u32, @as(usize, rows_max) * n);
    defer ctx.gpa.free(one_row_bits);
    const no_want = try ctx.gpa.alloc(u32, @as(usize, rows_max) * n);
    defer ctx.gpa.free(no_want);
    @memset(no_want, 0);
    for (0..rows_max) |row| {
        try rate.upload(&one_input_buffer, @ptrCast(input[row * k ..][0..k]));
        const one_args = .{ k, n, @as(u32, 1) };
        const out = &output_buffer;
        const run = try rate.check(&recorder, one_args, set, &one_infos, out, no_want[0..n]);
        @memcpy(one_row_bits[row * n ..][0..n], run.words);
    }

    const got = try ctx.gpa.alloc(f32, @as(usize, rows_max) * checked);
    defer ctx.gpa.free(got);
    const tolerance = kernels.LinearSpan.Quant.q2_0.tolerance.relative;
    var bad: u32 = 0;
    var rows: u32 = 1;
    while (rows <= rows_max) : (rows += 1) {
        const args = .{ k, n, rows };
        const rates = try rate.time(&recorder, args, set, copy_infos[0..copies], bytes, repeat);
        const want = one_row_bits[0 .. @as(usize, rows) * n];
        const run = try rate.check(&recorder, args, set, copy_infos[0], &output_buffer, want);

        for (0..rows) |row| {
            for (got[row * checked ..][0..checked], 0..) |*g, i| {
                g.* = @bitCast(run.words[row * n + i * stride]);
            }
        }
        const err = exactError(got[0 .. rows * checked], exact[0 .. rows * checked], rows);

        const ok = run.diff.count == 0 and err.rel_max <= tolerance;
        bad += @intFromBool(!ok);
        try w.print(
            "span matvec quant=q2_0 form=f32 shape={s} k={d} n={d} rows={d} segments={d} " ++
                "outputs={d} weight_MiB={d:.1} copies={d} us={d:.1} GBps={d:.1} " ++
                "hot_GBps={d:.1} rel_rms_vs_exact={e:.2} rel_max_vs_exact={e:.2} " ++
                "bits_vs_one_row={d} check={s}\n",
            .{
                shape.name,
                k,
                n,
                rows,
                segments,
                limits.span_outputs,
                @as(f64, @floatFromInt(bytes)) / bytes_per_mib,
                copies,
                rates.median_ns / 1000.0,
                rates.median_gbps,
                rates.hot_gbps,
                err.rel_rms,
                err.rel_max,
                run.diff.count,
                if (ok) "ok" else "BAD",
            },
        );
        if (run.diff.count != 0) {
            try w.print("span matvec shape={s} rows={d} first_diff: row={d} j={d}\n", .{
                shape.name,
                rows,
                run.diff.first / n,
                run.diff.first % n,
            });
        }

        try w.flush();
    }

    return bad;
}

/// Fill a GGUF Q2_0 image: random codes, and a random normal f16 scale in [2^-8, 2^-7) in each
/// block.
fn fillWeight(gguf: []u8, random: std.Random) void {
    std.debug.assert(gguf.len % q20_block_bytes == 0);
    random.bytes(gguf);
    var off: usize = 0;
    while (off < gguf.len) : (off += q20_block_bytes) {
        const scale: f16 = @floatCast((1.0 + random.float(f32)) / 256.0);
        std.mem.writeInt(u16, gguf[off..][0..2], @bitCast(scale), .little);
    }
}

// -- tests ------------------------------------------------------------------

test "weightBytes and copyCount: the Bonsai-27B shapes rotate past the cache" {
    // 5120 x 17408: 80 blocks of 18 bytes for each of 17408 outputs.
    try std.testing.expectEqual(@as(u64, 25_067_520), weightBytes(5120, 17408));
    try std.testing.expectEqual(weightBytes(5120, 17408), weightBytes(17408, 5120));
    try std.testing.expectEqual(copies_max, copyCount(weightBytes(5120, 17408), rotate_bytes));
    // The lm_head is 357 MiB, so two copies pass the rotation bytes.
    try std.testing.expectEqual(@as(u32, 2), copyCount(weightBytes(5120, 248320), rotate_bytes));
}

test "exactStride: at most the cap of checked outputs, every output under the cap" {
    try std.testing.expectEqual(@as(u32, 1), exactStride(1));
    try std.testing.expectEqual(@as(u32, 1), exactStride(exact_outputs_max));
    try std.testing.expectEqual(@as(u32, 2), exactStride(exact_outputs_max + 1));
    try std.testing.expectEqual(@as(u32, 61), exactStride(248320));
}

test "exactOutput and exactError: one block of known codes, and the two error measures" {
    // One block of scale 0.5: the codes 0, 1, 2, 3 repeat, so the levels are -1, 0, 1, 2.
    var block: [q20_block_bytes]u8 = undefined;
    std.mem.writeInt(u16, block[0..2], @bitCast(@as(f16, 0.5)), .little);
    @memset(block[2..], 0b11_10_01_00);
    var input: [q20_block_values]f32 = undefined;
    @memset(&input, 1.0);
    // Each group of 4 adds 0.5 * (-1 + 0 + 1 + 2) = 1, and the block holds 16 groups.
    try std.testing.expectEqual(@as(f64, 16), exactOutput(&block, &input, 0));

    const got = [_]f32{ 1.0, 2.0, 4.5, 2.0 };
    const exact = [_]f64{ 1.0, 2.0, 4.0, 2.0 };
    const err = exactError(&got, &exact, 2);
    try std.testing.expectApproxEqAbs(@as(f64, 0.5 / 4.0), err.rel_max, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.5 / 5.0), err.rel_rms, 1e-12);
}
