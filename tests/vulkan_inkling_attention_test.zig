//! The Inkling attention on the device (`InklingAttention`: the REL_BIAS split and merge passes)
//! against `inkling.biasTable`, `inkling.relBiasAttention`, and the output gate of the runner, at
//! the shapes of Inkling-2-Mini.
//!
//! Bound. Both forms read the same f32 scores: the device forms each score and each bias in the
//! order of the CPU op, with `precise`, and the host passes the f32 score scale of the CPU op.
//! Against the exact softmax of these scores (n positions and the sink), a device weight takes
//! exponentials along its path: one in its tile, one per later rise of the split maximum, and one
//! in the merge, K in all. The Vulkan limit of `exp(x)` is 3 + 2|x| ulp, at most (6 + 4|x|) u, and
//! the rounded argument adds u|x|. The arguments of one path sum to M - s_j, so a weight errs by
//! at most 5 u (M - s_j) + 7 u K, with u for each rescale product. With p the softmax, the sum of
//! `p_j (M - s_j)` is at most ln(n + 1), so the weighted mean errs by (10 ln(n + 1) + 14 K) u
//! max|v|. The sums of n + 1 terms in any order, the division (2.5 ulp), and the products add
//! (2 n + 8) u max|v|. The CPU fold takes (2 ln(n + 1) + 2 n + 8.1 + 9 R) u max|v|
//! (`ops/inkling.zig`, R its rescales, the rise of its first tile from m = 0 included). So the
//! two forms stay within
//! `1.01 (12 ln(n + 1) + 4 n + 14 K + 17 + 9 R) u max|v|`. The gate adds `|o| (19 + 4|g|) u`: the
//! device sigmoid errs by (12 + 4|g|) u, the CPU one by 4.05 u, and each product by u.
//!
//! Flat cases. A bound in units of max|v| lets one dropped position hide on a long row. So a
//! flat case holds K and the bias at zero, so every score is the same, and V one-hot over the KV
//! width. Every term is then positive, and the bound is relative to the output element, which
//! one dropped or doubled position moves by 1 / n or more.
//!
//! Bits. Row i of a dispatch equals a dispatch of row i alone. A ring that wraps gives the bits of
//! a region that never wraps, because the splits and tiles follow the positions, not the rows.
//!
//! Device. `vulkan_device.zig` opens the context, on the software device when the environment
//! asks for it. Each test returns `error.SkipZigTest` when Vulkan cannot start.

const std = @import("std");
const zigferencer = @import("zigferencer");
const vulkan_device = @import("vulkan_device.zig");

const inkling = zigferencer.inkling;
const attn_split = zigferencer.attn_split;
const limits = zigferencer.limits;
const kernels = zigferencer.ops_vulkan;
const Context = zigferencer.vulkan_ctx.Context;
const Attention = kernels.InklingAttention;
const Record = kernels.StepRowRecord;
const testing = std.testing;
const assert = std.debug.assert;

// -- constants --------------------------------------------------------------

/// The unit roundoff of f32.
const unit_roundoff: f64 = std.math.pow(f64, 2, -24);

/// The window and the ring of a window visit at a step of 8 rows: `W - 1 + B` rows.
const window: u32 = 1024;
const ring_rows: u32 = window - 1 + 8;

/// The rise of the K rows over the positions of a slot, so the split maxima rise tile by tile.
const k_rise: f32 = 3;

/// Rows of the bias tensor past the extent. The shader must never read them, and each holds a
/// large value, so a read at `dist == extent` moves the score.
const junk_rows: u32 = 2;
const junk_value: f32 = 4;

/// The largest sink of a case, which bounds the gap between the maximum and a score.
const sink_amp: f32 = 3;

// -- types ------------------------------------------------------------------

/// The head geometry of a case.
const Geo = struct {
    n_heads: u32 = 24,
    n_kv_heads: u32 = 8,
    head_dim: u32 = 128,
    rank: u32 = 16,
    extent: u32 = 1024,

    fn qWidth(g: Geo) u32 {
        return g.n_heads * g.head_dim;
    }

    fn kvWidth(g: Geo) u32 {
        return g.n_kv_heads * g.head_dim;
    }
};

/// `random`: random K, V, and bias, so every part of the fold carries a value. `flat`: K and the
/// bias are zero, so every score is the same, and V of position p is the one-hot of `p mod` the
/// KV width. A flat output element is a count of positions over n + 1, so one position that a
/// pass drops or doubles moves its element by about 1 / n.
const Style = enum { random, flat };

const Case = struct {
    kv: Attention.Kv,
    /// 0 on a global visit.
    window: u32,
    slot_rows: u32,
    records: []const Record,
    seed: u64,
    geo: Geo = .{},
    style: Style = .random,
};

/// The inputs of one case, row-major per row, and the KV regions of every slot.
const Data = struct {
    q: []f32,
    r: []f32,
    sink: []f32,
    gate: []f32,
    /// `extent` rows of the bias tensor, then `junk_rows` rows that no position may read.
    rel: []f32,
    k: []f32,
    v: []f32,
    /// The f16 regions of an f16 case, else empty.
    k16: []f16,
    v16: []f16,
    slots: u32,

    fn init(arena: std.mem.Allocator, case: Case) !Data {
        const g = case.geo;
        var prng = std.Random.DefaultPrng.init(case.seed);
        const r = prng.random();
        const n: usize = case.records.len;
        var slots: u32 = 1;
        for (case.records) |rec| {
            slots = @max(slots, rec.slot + 1);
        }

        const region: usize = @as(usize, slots) * case.slot_rows * g.kvWidth();
        const table = (g.extent + junk_rows) * g.rank;
        var data: Data = .{
            .q = try arena.alloc(f32, n * g.qWidth()),
            .r = try arena.alloc(f32, n * g.n_heads * g.rank),
            .sink = try arena.alloc(f32, n * g.n_heads),
            .gate = try arena.alloc(f32, n * g.qWidth()),
            .rel = try arena.alloc(f32, table),
            .k = try arena.alloc(f32, region),
            .v = try arena.alloc(f32, region),
            .k16 = &.{},
            .v16 = &.{},
            .slots = slots,
        };
        // A q with a positive mean meets the K rise, so later positions score higher.
        for (data.q) |*x| {
            x.* = r.float(f32) * 1.5 - 0.5;
        }

        fill(r, data.r, 1);
        fill(r, data.sink, sink_amp);
        fill(r, data.gate, 4);
        fill(r, data.rel, 1);
        if (case.style == .flat) {
            @memset(data.rel[0 .. g.extent * g.rank], 0);
        }

        @memset(data.rel[g.extent * g.rank ..], junk_value);
        @memset(data.k, 0);
        @memset(data.v, 0);
        // Each slot writes its positions in order up to its last row, so a ring holds the last
        // `slot_rows` positions, as the prep leaves it.
        const width = g.kvWidth();
        for (0..slots) |s| {
            var last: u32 = 0;
            for (case.records) |rec| {
                if (rec.slot == s) {
                    last = @max(last, rec.pos);
                }
            }

            for (0..last + 1) |p| {
                const at = (s * case.slot_rows + p % case.slot_rows) * width;
                const pos: u32 = @intCast(p);
                kvRow(case, @intCast(s), pos, last, data.k[at..][0..width], true);
                kvRow(case, @intCast(s), pos, last, data.v[at..][0..width], false);
            }
        }

        // An f16 region holds the f16 values, so both forms read the same elements.
        if (case.kv == .f16) {
            data.k16 = try narrow(arena, data.k);
            data.v16 = try narrow(arena, data.v);
            for (data.k, data.v, data.k16, data.v16) |*k, *v, k16, v16| {
                k.* = k16;
                v.* = v16;
            }
        }

        return data;
    }
};

// -- cases ------------------------------------------------------------------

fn shapeOf(case: Case) Attention.Shape {
    const g = case.geo;
    return .{
        .n_heads = g.n_heads,
        .n_kv_heads = g.n_kv_heads,
        .head_dim = g.head_dim,
        .rank = g.rank,
        .extent = g.extent,
        .window = case.window,
        .slot_rows = case.slot_rows,
    };
}

/// The views of row 0 of a run that starts at row `row` of the data.
fn viewsAt(g: Geo, row: u32) Attention.Views {
    return .{
        .q_off = row * g.qWidth(),
        .q_rstride = g.qWidth(),
        .r_off = row * g.n_heads * g.rank,
        .r_rstride = g.n_heads * g.rank,
        .sink_off = row * g.n_heads,
        .sink_rstride = g.n_heads,
        .gate_off = row * g.qWidth(),
        .gate_rstride = g.qWidth(),
        .out_rstride = g.qWidth(),
    };
}

/// Run the device passes over `records`, which read the data from row `row` on.
fn runDevice(
    kernel: *Attention,
    case: Case,
    data: Data,
    records: []const Record,
    row: u32,
    out: []f32,
) !void {
    const k_bytes, const v_bytes = switch (case.kv) {
        .f32 => .{ std.mem.sliceAsBytes(data.k), std.mem.sliceAsBytes(data.v) },
        .f16 => .{ std.mem.sliceAsBytes(data.k16), std.mem.sliceAsBytes(data.v16) },
    };
    try kernel.run(.{
        .shape = shapeOf(case),
        .views = viewsAt(case.geo, row),
        .records = records,
        .q = data.q,
        .k = k_bytes,
        .v = v_bytes,
        .r = data.r,
        .sink = data.sink,
        .rel = data.rel,
        .gate = data.gate,
        .out = out,
    });
}

/// The CPU op of row i: the bias table with the sink folded in, the fold with zero sinks, and the
/// gate. `plain` gets the output before the gate.
fn reference(
    comptime E: type,
    arena: std.mem.Allocator,
    case: Case,
    data: Data,
    i: usize,
    plain: []f32,
    gated: []f32,
) !void {
    const g = case.geo;
    const rec = case.records[i];
    const table = try arena.alloc(f32, g.n_heads * (g.extent + 1));
    inkling.biasTable(
        data.rel[0 .. g.extent * g.rank],
        data.r[i * g.n_heads * g.rank ..][0 .. g.n_heads * g.rank],
        data.sink[i * g.n_heads ..][0..g.n_heads],
        g.rank,
        table,
    );
    const region: usize = @as(usize, case.slot_rows) * g.kvWidth();
    const k_all: []const E = if (E == f16) data.k16 else data.k;
    const v_all: []const E = if (E == f16) data.v16 else data.v;
    const zeros = try arena.alloc(f32, g.n_heads);
    @memset(zeros, 0);
    const span = attn_split.relSpan(rec.pos, case.window);
    const shape: inkling.RelBiasShape = .{
        .n_heads = g.n_heads,
        .n_kv_heads = g.n_kv_heads,
        .head_dim = g.head_dim,
        .extent = g.extent,
    };
    inkling.relBiasAttention(E, .{
        .q = data.q[i * g.qWidth() ..][0..g.qWidth()],
        .k_rows = k_all[rec.slot * region ..][0..region],
        .v_rows = v_all[rec.slot * region ..][0..region],
        .ring_rows = case.slot_rows,
        .first = rec.pos + 1 - span,
        .pos = rec.pos,
        .table = table,
        .sink = zeros,
        .shape = shape,
    }, .all(shape), plain);
    for (gated, plain, data.gate[i * g.qWidth() ..][0..g.qWidth()]) |*o, p, gv| {
        o.* = p * (1.0 / (1.0 + @exp(-gv)));
    }
}

/// The bound of `|device - cpu|` before the gate, for row `rec`, in absolute terms. `plain` is the
/// CPU output element. A random case bounds the error by the largest |v| of the span. A flat case
/// has V >= 0 and scores that differ by less than the sink amplitude, so every term of each sum
/// is positive, and the same chain bounds the error relative to the element: the 4 n term counts
/// the two sums of the device and of the CPU, each of at most n terms, and 5 u (M - s_j) is at
/// most 5 sink_amp u.
fn foldBound(case: Case, data: Data, rec: Record, plain: f32) f64 {
    const g = case.geo;
    const span = attn_split.relSpan(rec.pos, case.window);
    const count = attn_split.relSplitCount(span);
    const split_len = attn_split.relSplitRange(span, 0).hi;
    const tiles = std.math.divCeil(u32, split_len, limits.attn_split_len) catch unreachable;
    // One exponential in the tile, one per rescale of the split, one in the merge.
    const k_exps: f64 = @floatFromInt(1 + (tiles - 1) + 1);
    // The CPU fold starts at m = 0, so its first tile rescales too when its maximum is above 0.
    const cpu_rescales: f64 = @floatFromInt((span - 1) / limits.attn_cpu_tile + 1);
    assert(count >= 1);

    const n: f64 = @floatFromInt(span);
    if (case.style == .flat) {
        const rho = 5 * sink_amp + 4 * n + 14 * k_exps + 17 + 9 * cpu_rescales;
        return 1.01 * rho * unit_roundoff * @abs(@as(f64, plain));
    }

    var max_v: f64 = 0;
    const first = rec.pos + 1 - span;
    for (first..rec.pos + 1) |p| {
        const at = (rec.slot * case.slot_rows + p % case.slot_rows) * g.kvWidth();
        for (data.v[at..][0..g.kvWidth()]) |x| {
            max_v = @max(max_v, @abs(@as(f64, x)));
        }
    }

    const first_order = 12 * @log(n + 1) + 4 * n + 14 * k_exps + 17 + 9 * cpu_rescales;
    return 1.01 * first_order * unit_roundoff * max_v;
}

const Worst = struct {
    of_bound: f64 = 0,
    of_top: f64 = 0,
};

/// Run the case on the device, hold every row within the bound of the CPU op, and check that each
/// row alone gives the bits of its row in the step.
fn checkCase(ctx: *const Context, case: Case, worst: *Worst) !void {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const g = case.geo;
    const q_width = g.qWidth();
    const data = try Data.init(arena, case);
    var kernel = try Attention.init(ctx, case.kv);
    defer kernel.deinit();

    const n: u32 = @intCast(case.records.len);
    const out = try arena.alloc(f32, n * q_width);
    try runDevice(&kernel, case, data, case.records, 0, out);

    const plain = try arena.alloc(f32, q_width);
    const gated = try arena.alloc(f32, q_width);
    const alone = try arena.alloc(f32, q_width);
    for (case.records, 0..) |rec, i| {
        switch (case.kv) {
            .f32 => try reference(f32, arena, case, data, i, plain, gated),
            .f16 => try reference(f16, arena, case, data, i, plain, gated),
        }

        const got = out[i * q_width ..][0..q_width];
        const gate = data.gate[i * q_width ..][0..q_width];
        var top: f64 = 0;
        var err_max: f64 = 0;
        for (got, gated, plain, gate) |dev, want, p, gv| {
            const fold = foldBound(case, data, rec, p);
            const sigma_err = (19 + 4 * @abs(@as(f64, gv))) * unit_roundoff;
            const bound = fold + (@abs(@as(f64, p)) + fold) * sigma_err;
            const err = @abs(@as(f64, dev) - want);
            if (err > bound) {
                const fmt = "pos {d}: got {e}, want {e}, bound {e}\n";
                std.debug.print(fmt, .{ rec.pos, dev, want, bound });
                return error.TestOutsideBound;
            }

            if (bound > 0) {
                worst.of_bound = @max(worst.of_bound, err / bound);
            }

            top = @max(top, @abs(@as(f64, want)));
            err_max = @max(err_max, err);
        }

        worst.of_top = @max(worst.of_top, err_max / top);
        try testing.expect(err_max <= Attention.requires.tolerance.relative * top);

        // The row alone, from its own data row.
        const one = [_]Record{rec};
        try runDevice(&kernel, case, data, &one, @intCast(i), alone);
        try expectBits(got, alone);
    }
}

// -- helpers ----------------------------------------------------------------

fn fill(r: std.Random, x: []f32, amp: f32) void {
    for (x) |*v| {
        v.* = (r.float(f32) * 2 - 1) * amp;
    }
}

/// The K or V row of position `p` of slot `s`, a function of the position alone, so a ring and a
/// larger region hold the same values. K rises with the position. A flat case holds a zero K and
/// the one-hot V of `p mod` the row width.
fn kvRow(case: Case, s: u32, p: u32, last: u32, row: []f32, is_k: bool) void {
    if (case.style == .flat) {
        @memset(row, 0);
        if (!is_k) {
            row[p % row.len] = 1;
        }

        return;
    }

    var prng = std.Random.DefaultPrng.init(case.seed ^ (@as(u64, s) << 40) ^ (@as(u64, p) << 1) ^
        @intFromBool(is_k));
    fill(prng.random(), row, 1);
    if (!is_k) return;

    const ramp = k_rise * @as(f32, @floatFromInt(p)) / @as(f32, @floatFromInt(last + 1));
    for (row) |*x| {
        x.* += ramp;
    }
}

fn narrow(arena: std.mem.Allocator, x: []const f32) ![]f16 {
    const out = try arena.alloc(f16, x.len);
    for (out, x) |*o, v| {
        o.* = @floatCast(v);
    }

    return out;
}

fn expectBits(want: []const f32, got: []const f32) !void {
    const a = std.mem.sliceAsBytes(want);
    const b = std.mem.sliceAsBytes(got);
    try testing.expectEqual(a.len, b.len);
    if (std.mem.indexOfDiff(u8, a, b)) |at| {
        std.debug.print("bits differ at byte {d} of {d}\n", .{ at, a.len });
        return error.TestBitsDiffer;
    }
}

// -- tests ------------------------------------------------------------------

test "inkling attention: window rows against relBiasAttention within the bound, row bits" {
    var ctx = try vulkan_device.openContext(testing.allocator);
    defer ctx.deinit();

    // Spans of 1 to 3 (one split), 63 to 65 (one and two splits), and full windows past a ring
    // wrap (16 splits of 64). The rows of the slots interleave.
    const records = [_]Record{
        .{ .slot = 0, .pos = 0, .tau = 1 },
        .{ .slot = 1, .pos = 63, .tau = 1 },
        .{ .slot = 2, .pos = 1300, .tau = 1 },
        .{ .slot = 0, .pos = 1, .tau = 1 },
        .{ .slot = 1, .pos = 64, .tau = 1 },
        .{ .slot = 2, .pos = 1301, .tau = 1 },
        .{ .slot = 0, .pos = 2, .tau = 1 },
        .{ .slot = 1, .pos = 65, .tau = 1 },
    };
    var worst: Worst = .{};
    inline for (.{ Attention.Kv.f32, Attention.Kv.f16 }) |kv| {
        try checkCase(&ctx, .{
            .kv = kv,
            .window = window,
            .slot_rows = ring_rows,
            .records = &records,
            .seed = 0x1A7C_0301,
        }, &worst);
    }

    // A bias extent of half the window: a position at distance 512 and past it takes the pad
    // entry, and the tensor holds junk rows after its last entry.
    const long = [_]Record{
        .{ .slot = 0, .pos = 100, .tau = 1 },
        .{ .slot = 1, .pos = 511, .tau = 1 },
        .{ .slot = 1, .pos = 512, .tau = 1 },
        .{ .slot = 1, .pos = 513, .tau = 1 },
        .{ .slot = 2, .pos = 1300, .tau = 1 },
        .{ .slot = 2, .pos = 1301, .tau = 1 },
    };
    inline for (.{ Attention.Kv.f32, Attention.Kv.f16 }) |kv| {
        inline for (.{ Style.random, Style.flat }) |style| {
            try checkCase(&ctx, .{
                .kv = kv,
                .window = window,
                .slot_rows = ring_rows,
                .records = &long,
                .seed = 0x1A7C_0304,
                .geo = .{ .extent = 512 },
                .style = style,
            }, &worst);
        }
    }

    const fmt = "window: worst err/bound {e}, err/max|ref| {e}\n";
    std.debug.print(fmt, .{ worst.of_bound, worst.of_top });
}

test "inkling attention: global rows against relBiasAttention within the bound, row bits" {
    var ctx = try vulkan_device.openContext(testing.allocator);
    defer ctx.deinit();

    // Spans past one split of 256, past 32 splits of 64, and 9000 positions: 32 splits of 282,
    // so each split walks two tiles and can rescale.
    const records = [_]Record{
        .{ .slot = 1, .pos = 100, .tau = 1 },
        .{ .slot = 1, .pos = 255, .tau = 1 },
        .{ .slot = 0, .pos = 8999, .tau = 1 },
        .{ .slot = 1, .pos = 256, .tau = 1 },
        .{ .slot = 1, .pos = 2048, .tau = 1 },
        .{ .slot = 1, .pos = 2049, .tau = 1 },
        .{ .slot = 1, .pos = 4097, .tau = 1 },
        .{ .slot = 0, .pos = 9000, .tau = 1 },
    };
    var worst: Worst = .{};
    inline for (.{ Attention.Kv.f32, Attention.Kv.f16 }) |kv| {
        try checkCase(&ctx, .{
            .kv = kv,
            .window = 0,
            .slot_rows = 9001,
            .records = &records,
            .seed = 0x1A7C_0302,
        }, &worst);
    }

    // Flat scores and a one-hot V: each position counts. The rows cross one split (1100 positions
    // make 18 splits of 62), a split of one tile (2049 and 5000), and two tiles per split (9001).
    const peaked = [_]Record{
        .{ .slot = 0, .pos = 1099, .tau = 1 },
        .{ .slot = 1, .pos = 2048, .tau = 1 },
        .{ .slot = 0, .pos = 4999, .tau = 1 },
        .{ .slot = 1, .pos = 9000, .tau = 1 },
    };
    inline for (.{ Attention.Kv.f32, Attention.Kv.f16 }) |kv| {
        try checkCase(&ctx, .{
            .kv = kv,
            .window = 0,
            .slot_rows = 9001,
            .records = &peaked,
            .seed = 0x1A7C_0305,
            .style = .flat,
        }, &worst);
    }

    const fmt = "global: worst err/bound {e}, err/max|ref| {e}\n";
    std.debug.print(fmt, .{ worst.of_bound, worst.of_top });
}

test "inkling attention: head widths of the other pass 4 forms and query groups past 4" {
    var ctx = try vulkan_device.openContext(testing.allocator);
    defer ctx.deinit();

    // Head 64 takes the 1-wide form (group 2), head 256 the 4-wide form with a group of 6 (two
    // workgroups of 4 and 2 queries), head 128 the 2-wide form with a group of 5 (4 and 1).
    const geos = [_]Geo{
        .{ .n_heads = 6, .n_kv_heads = 3, .head_dim = 64, .rank = 8, .extent = 600 },
        .{ .n_heads = 12, .n_kv_heads = 2, .head_dim = 256, .rank = 16, .extent = 600 },
        .{ .n_heads = 10, .n_kv_heads = 2, .head_dim = 128, .rank = 64, .extent = 600 },
        .{ .n_heads = 8, .n_kv_heads = 2, .head_dim = 72, .rank = 4, .extent = 600 },
    };
    const records = [_]Record{
        .{ .slot = 0, .pos = 0, .tau = 1 },
        .{ .slot = 1, .pos = 70, .tau = 1 },
        .{ .slot = 0, .pos = 255, .tau = 1 },
        .{ .slot = 1, .pos = 1100, .tau = 1 },
        .{ .slot = 0, .pos = 1500, .tau = 1 },
    };
    var worst: Worst = .{};
    inline for (.{ Attention.Kv.f32, Attention.Kv.f16 }) |kv| {
        for (geos) |geo| {
            inline for (.{ Style.random, Style.flat }) |style| {
                try checkCase(&ctx, .{
                    .kv = kv,
                    .window = 0,
                    .slot_rows = 1600,
                    .records = &records,
                    .seed = 0x1A7C_0306,
                    .geo = geo,
                    .style = style,
                }, &worst);
            }
        }
    }

    const fmt = "geometries: worst err/bound {e}, err/max|ref| {e}\n";
    std.debug.print(fmt, .{ worst.of_bound, worst.of_top });
}

test "inkling attention: a ring that wraps gives the bits of a region that never wraps" {
    var ctx = try vulkan_device.openContext(testing.allocator);
    defer ctx.deinit();

    // Positions past two laps of the ring, in two slots.
    const records = [_]Record{
        .{ .slot = 0, .pos = 2990, .tau = 1 },
        .{ .slot = 1, .pos = 1031, .tau = 1 },
        .{ .slot = 0, .pos = 2991, .tau = 1 },
        .{ .slot = 1, .pos = 1032, .tau = 1 },
        .{ .slot = 0, .pos = 2992, .tau = 1 },
        .{ .slot = 0, .pos = 2993, .tau = 1 },
    };
    inline for (.{ Attention.Kv.f32, Attention.Kv.f16 }) |kv| {
        var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
        defer arena_state.deinit();
        const arena = arena_state.allocator();
        var kernel = try Attention.init(&ctx, kv);
        defer kernel.deinit();

        // The ring of the step, and a region that holds every position.
        const regions = [_]u32{ ring_rows, 4096 };
        var outs: [2][]f32 = undefined;
        for (regions, &outs) |slot_rows, *o| {
            const case: Case = .{
                .kv = kv,
                .window = window,
                .slot_rows = slot_rows,
                .records = &records,
                .seed = 0x1A7C_0303,
            };
            const data = try Data.init(arena, case);
            o.* = try arena.alloc(f32, records.len * (Geo{}).qWidth());
            try runDevice(&kernel, case, data, &records, 0, o.*);
        }

        try expectBits(outs[1], outs[0]);
    }
}
