//! The Q6_K head of the Inkling-2 files against the f64 sums of the file weights.
//!
//! Sums. Each output stays within the declared tolerance of the f64 sum of the file weights,
//! relative to the largest output of its row. The f64 weights come from the CPU index map
//! `q6kPlaceOf`, so the shader map and the CPU map must agree.
//!
//! Softcap. The softcap form stays within its tolerance of `inkling.softcap` over the f64 sums,
//! relative to the larger of the cap and the largest sum of the row.
//!
//! Rows. Row r of a dispatch of R rows has the bits of a dispatch of row r alone.
//!
//! Planes. A file whose ql and qh bytes trade places fails the sum check. So the check sees a
//! swap of two planes.
//!
//! Skips. Each test returns `error.SkipZigTest` when no Vulkan device is reachable.

const std = @import("std");
const zigferencer = @import("zigferencer");
const vulkan_device = @import("vulkan_device.zig");

const kernels = zigferencer.ops_vulkan;
const naive = zigferencer.ops;
const inkling = zigferencer.inkling;
const limits = zigferencer.limits;
const Context = zigferencer.vulkan_ctx.Context;
const LinearHead = kernels.LinearHead;

// -- fixtures ---------------------------------------------------------------

const block_values = 256;
const block_bytes = 210;

/// The softcap of the Inkling-2 files.
const inkling_cap: f32 = 30;

/// A context at a stable address: the kernels keep a pointer to it.
fn openContext(arena: std.mem.Allocator) !*Context {
    const ctx = try arena.create(Context);
    ctx.* = try vulkan_device.openContext(arena);
    return ctx;
}

const Case = struct {
    k: u32,
    n: u32,
    weight_rows: u32,
    variant: LinearHead.Variant = .plain,
    /// The range of the f16 d of each block. A small d keeps the sums near the cap.
    d_min: f32 = 0.005,
    d_max: f32 = 0.025,
    /// Upload through two arenas in passes of a few rows.
    arena: bool = false,
    /// Swap the ql bytes 0..63 and the qh bytes of each block before the upload.
    swap_planes: bool = false,
};

/// Fill a random weight: each block takes random bytes and an f16 d in [d_min, d_max).
fn fillWeight(r: std.Random, case: Case, bytes: []u8) void {
    std.debug.assert(bytes.len % block_bytes == 0);
    r.bytes(bytes);
    for (0..bytes.len / block_bytes) |b| {
        const d: f16 = @floatCast(case.d_min + (case.d_max - case.d_min) * r.float(f32));
        std.mem.writeInt(u16, bytes[b * block_bytes + 208 ..][0..2], @bitCast(d), .little);
    }
}

/// The f64 values of one weight row of file bytes, from the CPU index map.
fn rowValues(row: []const u8, values: []f64) void {
    std.debug.assert(row.len == values.len / block_values * block_bytes);
    for (values, 0..) |*v, i| {
        const block = row[i / block_values * block_bytes ..][0..block_bytes];
        const place = naive.q6kPlaceOf(i % block_values);
        const low = (block[place.ql_byte] >> (@as(u3, place.ql_nibble) * 4)) & 0x0f;
        const high = (block[128 + @as(usize, place.qh_byte)] >> place.qh_shift) & 3;
        const code: i32 = @as(i32, low) | (@as(i32, high) << 4);
        const scale: i8 = @bitCast(block[192 + @as(usize, place.scale)]);
        const d: f16 = @bitCast(std.mem.readInt(u16, block[208..][0..2], .little));
        v.* = @as(f64, d) * @as(f64, @floatFromInt(scale)) * @as(f64, @floatFromInt(code - 32));
    }
}

/// The f64 sums of the first n rows of the weight over each input row.
fn exactSums(
    gpa: std.mem.Allocator,
    case: Case,
    weight: []const u8,
    input: []const f32,
    rows: usize,
    exact: []f64,
) !void {
    std.debug.assert(exact.len == rows * case.n);
    const values = try gpa.alloc(f64, case.k);
    defer gpa.free(values);
    const stride = case.k / block_values * block_bytes;
    for (0..case.n) |j| {
        rowValues(weight[j * stride ..][0..stride], values);
        for (0..rows) |r| {
            var sum: f64 = 0;
            for (input[r * case.k ..][0..case.k], values) |x, w| {
                sum += @as(f64, x) * w;
            }
            exact[r * case.n + j] = sum;
        }
    }
}

/// The largest error of a row against the reference of its variant, relative to the scale of
/// the variant.
fn rowError(case: Case, exact: []const f64, got: []const f32) f64 {
    var z_max: f64 = 0;
    for (exact) |v| {
        z_max = @max(z_max, @abs(v));
    }
    const scale = if (case.variant.capped) @max(z_max, inkling_cap) else z_max;
    var err_max: f64 = 0;
    for (exact, got) |v, g| {
        var want = v;
        if (case.variant.capped) {
            var capped = [1]f32{@floatCast(v)};
            inkling.softcap(&capped, inkling_cap);
            want = capped[0];
        }
        err_max = @max(err_max, @abs(@as(f64, g) - want) / scale);
    }
    return err_max;
}

fn run(
    kernel: *const LinearHead,
    weight: *const kernels.PlaneWeight,
    case: Case,
    input: []const f32,
    rows: u32,
    out: []f32,
) !void {
    const shape: LinearHead.Shape = .{
        .k = case.k,
        .n = case.n,
        .weight_rows = case.weight_rows,
        .rows = rows,
        .cap = inkling_cap,
    };
    @memset(out, std.math.nan(f32));
    try kernel.runOneShot(weight, input[0 .. rows * case.k], shape, out);
}

/// Run one case at the row counts `row_counts`: each row within the tolerance of its f64
/// reference, and each row of each count with the bits of the row alone. Returns the largest
/// relative error.
fn checkCase(
    ctx: *const Context,
    gpa: std.mem.Allocator,
    case: Case,
    row_counts: []const u32,
    seed: u64,
) !f64 {
    var prng: std.Random.DefaultPrng = .init(seed);
    const r = prng.random();
    const stride = case.k / block_values * block_bytes;
    const weight_bytes = try gpa.alloc(u8, @as(usize, case.weight_rows) * stride);
    defer gpa.free(weight_bytes);
    fillWeight(r, case, weight_bytes);

    const rows_max = LinearHead.rows_max;
    const input = try gpa.alloc(f32, rows_max * case.k);
    defer gpa.free(input);
    for (input) |*x| {
        x.* = r.float(f32) * 2 - 1;
    }

    // The mutant uploads a file whose ql and qh bytes trade places. The reference keeps the
    // file as it was.
    const upload = try gpa.dupe(u8, weight_bytes);
    defer gpa.free(upload);
    if (case.swap_planes) {
        for (0..upload.len / block_bytes) |b| {
            const block = upload[b * block_bytes ..][0..block_bytes];
            const low: [64]u8 = block[0..64].*;
            block[0..64].* = block[128..192].*;
            block[128..192].* = low;
        }
    }

    var stage: kernels.UploadStage = .init(ctx);
    defer stage.deinit();
    var small: kernels.VramArena = .init(ctx, gpa, .{
        .storage_buffer_bit = true,
        .transfer_dst_bit = true,
    }, 1 << 20);
    defer small.deinit();
    var quants: kernels.VramArena = .init(ctx, gpa, .{
        .storage_buffer_bit = true,
        .transfer_dst_bit = true,
    }, 1 << 20);
    defer quants.deinit();
    var weight: kernels.PlaneWeight = blk: {
        if (!case.arena) {
            break :blk try .initOwned(ctx, .q6_k, upload, case.k, case.weight_rows);
        }
        // A stage of 3 rows takes several passes.
        const d_row = case.k / block_values * 2;
        try stage.ensure(3 * d_row, 3 * (stride - d_row));
        break :blk try .initInArenas(
            ctx,
            &stage,
            &small,
            &quants,
            .q6_k,
            upload,
            case.k,
            case.weight_rows,
        );
    };
    defer weight.deinit();

    var kernel = try LinearHead.init(ctx, case.variant);
    defer kernel.deinit();

    // Each row alone, then against its f64 reference.
    const alone = try gpa.alloc(f32, rows_max * case.n);
    defer gpa.free(alone);
    for (0..rows_max) |row| {
        const row_input = input[row * case.k ..][0..case.k];
        try run(&kernel, &weight, case, row_input, 1, alone[row * case.n ..][0..case.n]);
    }
    const exact = try gpa.alloc(f64, rows_max * case.n);
    defer gpa.free(exact);
    try exactSums(gpa, case, weight_bytes, input, rows_max, exact);
    var err_max: f64 = 0;
    for (0..rows_max) |row| {
        const at = row * case.n;
        const err = rowError(case, exact[at..][0..case.n], alone[at..][0..case.n]);
        err_max = @max(err_max, err);
    }
    if (case.swap_planes) return err_max;

    // Row r of each step has the bits of row r alone.
    const out = try gpa.alloc(f32, rows_max * case.n);
    defer gpa.free(out);
    for (row_counts) |rows| {
        const got = out[0 .. rows * case.n];
        try run(&kernel, &weight, case, input, rows, got);
        for (got, alone[0..got.len], 0..) |g, a, i| {
            if (@as(u32, @bitCast(g)) == @as(u32, @bitCast(a))) continue;

            std.debug.print("rows {d} entry {d}: step={e} alone={e}\n", .{ rows, i, g, a });
            return error.HeadRowDiffersFromRowAlone;
        }
    }

    return err_max;
}

// -- tests ------------------------------------------------------------------

const all_rows = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8 };

test "LinearHead: each output keeps the tolerance of the f64 sum and the bits of its row alone" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const ctx = try openContext(arena_state.allocator());
    defer ctx.deinit();

    const gpa = std.testing.allocator;
    // The Inkling-2 head is 2304 wide with 201024 weight rows, of which the first 200058 are
    // outputs. A slice of 32765 outputs keeps its one segment, with a tail of 13 outputs and 966
    // weight rows past n. A slice of 4099 outputs takes 4 segments. A small shape takes one block.
    const cases = [_]Case{
        .{ .k = 2304, .n = 200058, .weight_rows = 201024 },
        .{ .k = 2304, .n = 32765, .weight_rows = 32765 + 966 },
        .{ .k = 2304, .n = 4099, .weight_rows = 4099 },
        .{ .k = 256, .n = 20, .weight_rows = 20 },
        .{ .k = 768, .n = 37, .weight_rows = 40, .arena = true },
    };
    const counts = [_][]const u32{ &.{ 1, 8 }, &.{ 1, 3, 8 }, &all_rows, &all_rows, &all_rows };
    for (cases, counts, 0..) |case, row_counts, i| {
        const err = try checkCase(ctx, gpa, case, row_counts, 0x6b00 + i);
        std.debug.print("head case {d}: k={d} n={d} segments={d} rel_max={e}\n", .{
            i,
            case.k,
            case.n,
            limits.spanSegments(case.k, case.n),
            err,
        });
        try std.testing.expect(err <= case.variant.tolerance.relative);
    }
}

test "LinearHead: the softcap form keeps its tolerance of inkling.softcap over the f64 sums" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const ctx = try openContext(arena_state.allocator());
    defer ctx.deinit();

    const gpa = std.testing.allocator;
    // A small d puts the sums in a band of about 3 caps, so the outputs cover the bend of tanh.
    const small_d: Case = .{
        .k = 2304,
        .n = 4099,
        .weight_rows = 4099,
        .variant = .softcap,
        .d_min = 5e-4,
        .d_max = 2e-3,
    };
    var wide = small_d;
    wide.n = 32765;
    wide.weight_rows = 32765 + 966;
    const cases = [_]Case{ small_d, wide };
    const counts = [_][]const u32{ &all_rows, &.{ 1, 8 } };
    for (cases, counts, 0..) |case, row_counts, i| {
        const err = try checkCase(ctx, gpa, case, row_counts, 0x6c00 + i);
        std.debug.print("softcap case {d}: n={d} rel_max={e}\n", .{ i, case.n, err });
        try std.testing.expect(err <= case.variant.tolerance.relative);
    }
}

test "LinearHead: a file with two planes swapped fails the sum check" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const ctx = try openContext(arena_state.allocator());
    defer ctx.deinit();

    const case: Case = .{ .k = 256, .n = 20, .weight_rows = 20, .swap_planes = true };
    const err = try checkCase(ctx, std.testing.allocator, case, &.{}, 0x6d00);
    std.debug.print("swapped planes: rel_max={e}\n", .{err});
    try std.testing.expect(err > 100 * case.variant.tolerance.relative);
}
