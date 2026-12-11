//! Digest gate for the batched-prefill kernels of the Qwen3.5-2B shapes.
//!
//! Digests. A kernel change that must keep the output bytes proves it here. Each test runs the
//! current kernels on fixed seeded inputs and compares a 64-bit FNV-1a digest of the output bytes
//! with a table that a device run minted. A null entry fails the test and prints the table to paste
//! into the source. A digest that moved fails and names the case.
//!
//! GDN. The chunked-parallel prefill runs a conv pass and a scan pass at the 2B shape: 16 key
//! heads, 16 value heads, head dim 128, conv kernel 4, conv dim 6144. The incoming state and conv
//! ring are not zero. The widths 64 and 128 are the prefill chunks, and 37 leaves a tail of five
//! tokens in the last sub-chunk of 16. The conv digest covers the three conv outputs and the
//! advanced conv ring. The scan digest covers the readout rows and the state. The kernels take no
//! position, so a chunk start does not change their input.
//!
//! GEMM. The tiled kernel runs at the batch widths 64 and 128 on the three projection shapes of the
//! 2B model. The single-wave batch kernel runs at width 7 on one shape. The Q8_0 runners record it
//! from 9 rows below the GEMM bound, and the Q4_0 batch kernel has its form. So the digest pins a
//! kernel that ships.
//!
//! Edge tiles. One GEMM test needs no digest. It runs a cut edge tile and a full tile over the same
//! leading data, and every output of the cut run must keep its bits in the full run.
//!
//! Skips. Each test returns `error.SkipZigTest` when no Vulkan device is reachable. The software
//! device serves the tests when `limits.software_device_env` is 1.

const std = @import("std");
const zigferencer = @import("zigferencer");
const vulkan_device = @import("vulkan_device.zig");

// -- fixtures ---------------------------------------------------------------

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

fn fillN(r: std.Random, slice: []f32, scale: f32) void {
    for (slice) |*v| {
        v.* = (r.float(f32) - 0.5) * 2.0 * scale;
    }
}

fn allFinite(slice: []const f32) bool {
    for (slice) |v| {
        if (!std.math.isFinite(v)) return false;
    }

    return true;
}

/// Fill `data` with a synthetic Q8_0 weight: `n` outputs of `k / 32` blocks, each
/// of a small random f16 scale and 32 random i8 quants.
fn buildRandomQ80(r: std.Random, data: []u8, k: u32, n: u32) void {
    const block_bytes: usize = 34;
    const blocks_per_output = k / 32;
    std.debug.assert(data.len == @as(usize, n) * blocks_per_output * block_bytes);
    var off: usize = 0;
    while (off < data.len) : (off += block_bytes) {
        const scale: f16 = @floatCast(0.005 + 0.02 * r.float(f32));
        std.mem.writeInt(u16, data[off..][0..2], @bitCast(scale), .little);
        for (data[off + 2 ..][0..32]) |*q| {
            const v: i8 = @intCast(@as(i32, @intFromFloat(@round((r.float(f32) - 0.5) * 250.0))));
            q.* = @bitCast(v);
        }
    }
}

/// Compare a table of minted digests with the digests of this run. A null
/// entry or a moved entry fails. The failure prints the table of this run in
/// the form that the source holds.
fn settle(
    comptime table: []const u8,
    comptime cases: usize,
    comptime cols: usize,
    want: [cases][cols]?u64,
    got: [cases][cols]u64,
    labels: [cases][]const u8,
) !void {
    var missing: u32 = 0;
    var moved: u32 = 0;
    for (0..cases) |i| {
        for (0..cols) |c| {
            const w = want[i][c] orelse {
                missing += 1;
                continue;
            };
            if (w == got[i][c]) continue;

            moved += 1;
            std.debug.print(
                "{s} {s} column {d}: got 0x{x:0>16}, want 0x{x:0>16}\n",
                .{ table, labels[i], c, got[i][c], w },
            );
        }
    }

    if (missing == 0 and moved == 0) return;

    std.debug.print(
        "mint: {d} digests missing, {d} moved in {s}. The table of this run:\n",
        .{ missing, moved, table },
    );
    std.debug.print("const {s}: [{d}][{d}]?u64 = .{{\n", .{ table, cases, cols });
    for (0..cases) |i| {
        std.debug.print("    .{{", .{});
        for (0..cols) |c| {
            std.debug.print(" 0x{x:0>16}{s}", .{ got[i][c], if (c + 1 < cols) "," else "" });
        }

        std.debug.print(" }}, // {s}\n", .{labels[i]});
    }

    std.debug.print("}};\n", .{});
    return if (moved > 0) error.PrefillDigestMoved else error.PrefillDigestNotMinted;
}

// -- gdn --------------------------------------------------------------------

const n_k: u32 = 16;
const n_v: u32 = 16;
const head_dim: u32 = 128;
const conv_kernel: u32 = 4;
const gdn_eps: f32 = 1e-6;
const key_dim: usize = n_k * head_dim;
const value_dim: usize = n_v * head_dim;
const conv_dim: usize = 2 * key_dim + value_dim;

const gdn_widths = [_]u32{ 64, 128, 37 };
const gdn_labels = [_][]const u8{ "b=64", "b=128", "b=37" };

comptime {
    std.debug.assert(conv_dim == 6144);
    std.debug.assert(gdn_widths[2] % 16 != 0);
}

/// The digests of `[width][conv, scan]`. A device run mints them.
const gdn_digests: [gdn_widths.len][2]?u64 = .{
    .{ 0xa84cc3baa01e1684, 0x7a57f0dbd09b61e2 }, // b=64
    .{ 0x4029ac4a3c3472e8, 0x01880899c5d03f8d }, // b=128
    .{ 0xea976cfbe633f6c9, 0x80551da9e3e32ecd }, // b=37
};

const Fnv = std.hash.Fnv1a_64;

fn digestSlices(slices: []const []const f32) u64 {
    var h = Fnv.init();
    for (slices) |s| {
        h.update(std.mem.sliceAsBytes(s));
    }

    return h.final();
}

/// Run the conv pass and the scan pass on seeded inputs with a non-zero state
/// and conv ring, and return the conv digest and the scan digest.
fn runGdnCase(
    allocator: std.mem.Allocator,
    kp: *zigferencer.ops_vulkan.GdnChunkParallel,
    t: u32,
) ![2]u64 {
    const T: usize = t;
    const qkv = try allocator.alloc(f32, T * conv_dim);
    defer allocator.free(qkv);

    const zg = try allocator.alloc(f32, T * value_dim);
    defer allocator.free(zg);

    const alpha = try allocator.alloc(f32, T * n_v);
    defer allocator.free(alpha);

    const beta = try allocator.alloc(f32, T * n_v);
    defer allocator.free(beta);

    const conv_w = try allocator.alloc(f32, @as(usize, conv_kernel) * conv_dim);
    defer allocator.free(conv_w);

    const ssm_a = try allocator.alloc(f32, n_v);
    defer allocator.free(ssm_a);

    const dt_bias = try allocator.alloc(f32, n_v);
    defer allocator.free(dt_bias);

    const ssm_norm = try allocator.alloc(f32, head_dim);
    defer allocator.free(ssm_norm);

    const state = try allocator.alloc(f32, value_dim * head_dim);
    defer allocator.free(state);

    const ring = try allocator.alloc(f32, @as(usize, conv_kernel - 1) * conv_dim);
    defer allocator.free(ring);

    const o_out = try allocator.alloc(f32, T * value_dim);
    defer allocator.free(o_out);

    var prng = std.Random.DefaultPrng.init(0x9A5EED00 + @as(u64, t));
    const r = prng.random();
    fillN(r, qkv, 1.0);
    fillN(r, zg, 1.0);
    fillN(r, alpha, 3.0);
    fillN(r, beta, 1.0);
    fillN(r, conv_w, 0.5);
    fillN(r, dt_bias, 0.3);
    fillN(r, ssm_norm, 0.2);
    for (ssm_norm) |*v| {
        v.* += 1.0;
    }

    fillN(r, state, 0.1);
    fillN(r, ring, 0.3);
    for (ssm_a) |*v| {
        v.* = -@exp((r.float(f32) - 0.5) * 2.0);
    }

    try kp.runChunkParallel(
        t,
        n_k,
        n_v,
        head_dim,
        conv_kernel,
        qkv,
        zg,
        alpha,
        beta,
        conv_w,
        ssm_a,
        dt_bias,
        ssm_norm,
        gdn_eps,
        state,
        ring,
        o_out,
    );

    // The gate buffers 3, 4, and 5 hold the conv outputs q_n, k_n, and v_conv.
    const q_n = kp.bufs[3].sliceTyped(f32, T * key_dim);
    const k_n = kp.bufs[4].sliceTyped(f32, T * key_dim);
    const v_conv = kp.bufs[5].sliceTyped(f32, T * value_dim);
    try std.testing.expect(
        allFinite(q_n) and allFinite(k_n) and allFinite(v_conv) and allFinite(ring),
    );
    try std.testing.expect(allFinite(o_out) and allFinite(state));
    return .{
        digestSlices(&.{ q_n, k_n, v_conv, ring }),
        digestSlices(&.{ o_out, state }),
    };
}

fn runGdnDigests() !void {
    const allocator = std.testing.allocator;
    try vulkan_device.skipDigestsOnSoftware(allocator);
    const runner = try openRunner(allocator);
    defer runner.deinit();

    var kp = try zigferencer.ops_vulkan.GdnChunkParallel.init(&runner.ctx);
    defer kp.deinit();

    var got: [gdn_widths.len][2]u64 = undefined;
    for (gdn_widths, 0..) |t, i| {
        got[i] = try runGdnCase(allocator, &kp, t);
    }

    try settle("gdn_digests", gdn_widths.len, 2, gdn_digests, got, gdn_labels);
}

// -- gemm -------------------------------------------------------------------

const GemmCase = struct { b: u32, k: u32, n: u32 };

/// The tiled kernel serves widths from 64. The batch kernel serves the widths below 64 that do not
/// take one matvec per row.
const gemm_min_batch: u32 = 64;

const gemm_cases = [_]GemmCase{
    .{ .b = 64, .k = 2048, .n = 2048 },
    .{ .b = 64, .k = 2048, .n = 6144 },
    .{ .b = 64, .k = 6144, .n = 2048 },
    .{ .b = 128, .k = 2048, .n = 2048 },
    .{ .b = 128, .k = 2048, .n = 6144 },
    .{ .b = 128, .k = 6144, .n = 2048 },
};
const gemm_labels = [_][]const u8{
    "b=64 k=2048 n=2048",
    "b=64 k=2048 n=6144",
    "b=64 k=6144 n=2048",
    "b=128 k=2048 n=2048",
    "b=128 k=2048 n=6144",
    "b=128 k=6144 n=2048",
};

const batch_case: GemmCase = .{ .b = 7, .k = 2048, .n = 2048 };
const batch_label = [_][]const u8{"b=7 k=2048 n=2048"};

comptime {
    for (gemm_cases) |c| {
        std.debug.assert(c.b >= gemm_min_batch);
    }

    std.debug.assert(batch_case.b < gemm_min_batch);
}

/// The digests of the tiled kernel, one per case.
const gemm_digests: [gemm_cases.len][1]?u64 = .{
    .{0x901aaa3cac86f5b1}, // b=64 k=2048 n=2048
    .{0xcee2b5fb8f80ac40}, // b=64 k=2048 n=6144
    .{0x2a35be95cd690f60}, // b=64 k=6144 n=2048
    .{0xacf9d2b579417d20}, // b=128 k=2048 n=2048
    .{0xd42d9d8c8b54e2b6}, // b=128 k=2048 n=6144
    .{0x255ba61d5d6c397c}, // b=128 k=6144 n=2048
};

/// The digest of the single-wave batch kernel at width 7.
const batch_digests: [1][1]?u64 = .{.{0x8fe90b66cf02e893}};

/// Run `kernel` on seeded activations and a seeded Q8_0 weight, and return the
/// digest of the output bytes.
fn runGemmCase(allocator: std.mem.Allocator, kernel: anytype, c: GemmCase) !u64 {
    const output_bytes: usize = (c.k / 32) * 34;
    const weight = try allocator.alloc(u8, @as(usize, c.n) * output_bytes);
    defer allocator.free(weight);

    const input = try allocator.alloc(f32, @as(usize, c.b) * c.k);
    defer allocator.free(input);

    const out = try allocator.alloc(f32, @as(usize, c.b) * c.n);
    defer allocator.free(out);

    var prng = std.Random.DefaultPrng.init(
        0x6EA77000 + @as(u64, c.b) * 100_003 + @as(u64, c.k) * 7 + c.n,
    );
    const r = prng.random();
    buildRandomQ80(r, weight, c.k, c.n);
    fillN(r, input, 1.0);
    try kernel.runOneShot(input, weight, c.b, c.k, c.n, out);
    try std.testing.expect(allFinite(out));
    return Fnv.hash(std.mem.sliceAsBytes(out));
}

fn runGemmDigests() !void {
    const allocator = std.testing.allocator;
    try vulkan_device.skipDigestsOnSoftware(allocator);
    const runner = try openRunner(allocator);
    defer runner.deinit();

    var gemm = try zigferencer.ops_vulkan.LinearGemm.init(&runner.ctx, .q8_0);
    defer gemm.deinit();

    var batch = try zigferencer.ops_vulkan.LinearBatch.init(&runner.ctx, .q8_0);
    defer batch.deinit();

    var got: [gemm_cases.len][1]u64 = undefined;
    for (gemm_cases, 0..) |c, i| {
        got[i][0] = try runGemmCase(allocator, &gemm, c);
    }

    const got_batch: [1][1]u64 = .{.{try runGemmCase(allocator, &batch, batch_case)}};
    try settle("gemm_digests", gemm_cases.len, 1, gemm_digests, got, gemm_labels);
    try settle("batch_digests", 1, 1, batch_digests, got_batch, batch_label);
}

/// A cut edge tile: 67 rows and 117 columns, 3 rows into a row tile and 5 columns into a
/// 16-column group. The full case pads both to whole tiles over the same leading data.
const cut_case: GemmCase = .{ .b = 67, .k = 64, .n = 117 };
const full_case: GemmCase = .{ .b = 128, .k = 64, .n = 128 };

comptime {
    std.debug.assert(cut_case.b >= gemm_min_batch);
    std.debug.assert(cut_case.b % 64 != 0);
    std.debug.assert(cut_case.n % 16 != 0);
    std.debug.assert(cut_case.k == full_case.k);
    std.debug.assert(full_case.b % 64 == 0);
    std.debug.assert(full_case.n % 64 == 0);
    std.debug.assert(cut_case.b <= full_case.b);
    std.debug.assert(cut_case.n <= full_case.n);
}

/// Run the GEMM on `full_case` and on the leading rows and columns of the same data. Every
/// output of the cut run must keep the bits of the same output in the full run.
fn runGemmCutTile() !void {
    const allocator = std.testing.allocator;
    const runner = try openRunner(allocator);
    defer runner.deinit();

    var gemm = try zigferencer.ops_vulkan.LinearGemm.init(&runner.ctx, .q8_0);
    defer gemm.deinit();

    const k = full_case.k;
    const output_bytes: usize = (k / 32) * 34;
    const weight = try allocator.alloc(u8, @as(usize, full_case.n) * output_bytes);
    defer allocator.free(weight);

    const input = try allocator.alloc(f32, @as(usize, full_case.b) * k);
    defer allocator.free(input);

    const out_full = try allocator.alloc(f32, @as(usize, full_case.b) * full_case.n);
    defer allocator.free(out_full);

    const out_cut = try allocator.alloc(f32, @as(usize, cut_case.b) * cut_case.n);
    defer allocator.free(out_cut);

    var prng = std.Random.DefaultPrng.init(0x6EA77C07);
    const r = prng.random();
    buildRandomQ80(r, weight, k, full_case.n);
    fillN(r, input, 1.0);

    // The weight is row-major by output and the input by row, so a prefix holds the cut data.
    const weight_cut = weight[0 .. @as(usize, cut_case.n) * output_bytes];
    const input_cut = input[0 .. @as(usize, cut_case.b) * k];
    try gemm.runOneShot(input, weight, full_case.b, k, full_case.n, out_full);
    try gemm.runOneShot(input_cut, weight_cut, cut_case.b, k, cut_case.n, out_cut);
    try std.testing.expect(allFinite(out_full));

    var differ: u32 = 0;
    for (0..cut_case.b) |row| {
        for (0..cut_case.n) |col| {
            const cut: u32 = @bitCast(out_cut[row * cut_case.n + col]);
            const full: u32 = @bitCast(out_full[row * full_case.n + col]);
            if (cut != full) {
                differ += 1;
            }
        }
    }

    try std.testing.expectEqual(@as(u32, 0), differ);
}

// -- tests ------------------------------------------------------------------

test "prefill kernels keep their minted digests: GDN chunk conv and scan at three widths" {
    try runGdnDigests();
}

test "prefill kernels keep their minted digests: Q8_0 GEMM at two widths, batch kernel at width 7" {
    try runGemmDigests();
}

test "Q8_0 GEMM keeps the bits of each output in a cut edge tile and in a full tile" {
    try runGemmCutTile();
}

// -- split gemm -------------------------------------------------------------

const Split = zigferencer.ops_vulkan.LinearGemmSplit;

/// The split cases: the Qwen4 mix down at a full chunk, the output mix at a cut chunk, the mix
/// down of the device-shaped test file at the GEMM floor, and 33 k-tiles over 16 segments, so the
/// last segments are short or empty.
const split_cases = [_]GemmCase{
    .{ .b = 128, .k = 8192, .n = 260 },
    .{ .b = 100, .k = 8192, .n = 256 },
    .{ .b = 64, .k = 1024, .n = 260 },
    .{ .b = 67, .k = 1056, .n = 117 },
};

/// The measured largest relative error of the split form against the plain GEMM over
/// `split_cases` on the software device is 3.85e-6. The bound keeps a margin of 10 times.
const split_vs_plain_bound: f64 = 3.85e-5;

/// The split output of case `c`, plane 0, and the inputs. The caller frees the three slices.
const SplitRun = struct { weight: []u8, input: []f32, planes: []f32 };

fn runSplitCase(allocator: std.mem.Allocator, split: *Split, c: GemmCase) !SplitRun {
    const weight = try allocator.alloc(u8, @as(usize, c.n) * (c.k / 32) * 34);
    errdefer allocator.free(weight);
    const input = try allocator.alloc(f32, @as(usize, c.b) * c.k);
    errdefer allocator.free(input);
    const planes = try allocator.alloc(f32, Split.out_planes * @as(usize, c.b) * c.n);
    errdefer allocator.free(planes);

    var prng = std.Random.DefaultPrng.init(0x5B117000 + @as(u64, c.b) * 100_003 + c.k + c.n);
    const r = prng.random();
    buildRandomQ80(r, weight, c.k, c.n);
    fillN(r, input, 1.0);
    try split.runOneShot(input, weight, c.b, c.k, c.n, planes);
    try std.testing.expect(allFinite(planes[0 .. @as(usize, c.b) * c.n]));
    return .{ .weight = weight, .input = input, .planes = planes };
}

fn freeSplitRun(allocator: std.mem.Allocator, run: SplitRun) void {
    allocator.free(run.planes);
    allocator.free(run.input);
    allocator.free(run.weight);
}

test "Q8_0 split GEMM gives the bits of the CPU fold in segment order" {
    const allocator = std.testing.allocator;
    const runner = try openRunner(allocator);
    defer runner.deinit();

    var split = try Split.init(&runner.ctx);
    defer split.deinit();

    for (split_cases) |c| {
        const run = try runSplitCase(allocator, &split, c);
        defer freeSplitRun(allocator, run);

        var differ: u32 = 0;
        for (0..c.b) |row| {
            for (0..c.n) |col| {
                const r: u32 = @intCast(row);
                const want = Split.orderedOutput(run.input, run.weight, c.k, r, @intCast(col));
                const got = run.planes[row * c.n + col];
                if (@as(u32, @bitCast(got)) != @as(u32, @bitCast(want))) {
                    differ += 1;
                }
            }
        }

        if (differ != 0) {
            const args = .{ c.b, c.k, c.n, differ };
            std.debug.print("split b={d} k={d} n={d}: {d} outputs differ\n", args);
        }
        try std.testing.expectEqual(@as(u32, 0), differ);
    }
}

test "Q8_0 split GEMM stays within the measured bound of the plain GEMM" {
    const allocator = std.testing.allocator;
    const runner = try openRunner(allocator);
    defer runner.deinit();

    var split = try Split.init(&runner.ctx);
    defer split.deinit();
    var gemm = try zigferencer.ops_vulkan.LinearGemm.init(&runner.ctx, .q8_0);
    defer gemm.deinit();

    var worst: f64 = 0;
    for (split_cases) |c| {
        const run = try runSplitCase(allocator, &split, c);
        defer freeSplitRun(allocator, run);

        const len = @as(usize, c.b) * c.n;
        const plain = try allocator.alloc(f32, len);
        defer allocator.free(plain);
        try gemm.runOneShot(run.input, run.weight, c.b, c.k, c.n, plain);

        var diff: f64 = 0;
        var scale: f64 = 0;
        for (run.planes[0..len], plain) |got, want| {
            diff = @max(diff, @abs(@as(f64, got) - want));
            scale = @max(scale, @abs(@as(f64, want)));
        }
        try std.testing.expect(scale > 0);
        worst = @max(worst, diff / scale);
    }

    std.debug.print("split vs plain GEMM: largest relative error {e:.3}\n", .{worst});
    try std.testing.expect(worst <= split_vs_plain_bound);
}
