//! `gpu-selftest indexer`: the indexer kernels of the Qwen4 sparse attention against
//! `indexer.scoreWords` and `indexer.selectList`, at the Qwen4 card shape (4 heads of 128, a budget
//! of 2048 positions, groups of 4).
//!
//! One step of a row is 5 dispatches with a barrier after each: the score, the digit stage at
//! pass 1, 2, and 3, then the list. `kernels.indexer.IndexSelect` records them.
//!
//! Case lines. Each case runs one step and compares the words of every row and the list of every
//! row with the CPU functions, bit for bit. The cases hold random values, exact
//! ties, exact zero scores, a tie that crosses a chunk edge at the threshold, a candidate count
//! that is not a whole count of chunks, and rows of different counts in one dispatch.
//!
//! Chain lines. Each line records N units of one kernel in one submit at 1024, 4096, and 16384
//! groups. A unit of `digit` is the 3 digit stages, and a unit of `select` is the whole step. The
//! line prints the time of one unit, and the bits of the words and the list after the chain.
//!
//! Norm lines. `IndexNorm` norms random query heads (group 1) and group keys (group 4). The line
//! prints the normwise error against the CPU norm and the tolerance of the wrapper.
//!
//! Comptime. The `use_vulkan` build option turns the Vulkan imports into `void` on a CPU build, so
//! the file still compiles there.

const std = @import("std");
const Allocator = std.mem.Allocator;
const build_options = @import("build_options");

const zigferencer = @import("zigferencer");

const context = zigferencer.cli.context;
const indexer = zigferencer.indexer;
const naive = zigferencer.ops;
const rate_mod = @import("gpu_selftest_rate.zig");
const gpu_selftest_roof = @import("gpu_selftest_roof.zig");
// These imports resolve to `void` on a CPU build, so the file still compiles there.
const vk = if (build_options.use_vulkan) @import("vulkan") else void;
const vulkan_ctx = if (build_options.use_vulkan) zigferencer.vulkan_ctx else void;
const kernels = if (build_options.use_vulkan) zigferencer.ops_vulkan else void;

const assert = std.debug.assert;

// -- constants --------------------------------------------------------------

/// The indexer of the Qwen4 card.
const shape: indexer.Shape = .{ .heads = 4, .key_width = 128, .budget = 2048, .group = 4 };

/// The groups of one chunk and the lanes of one workgroup, as `index_select.comp`.
const chunk: u32 = 256;
const lanes: u32 = 64;
const digits: u32 = 4;
const bindings: u32 = 7;

/// The candidate counts of the chain lines.
const line_groups = [_]u32{ 1024, 4096, 16384 };

/// The most candidates of a row, the most rows of a case, and the most chunks of a row.
const groups_max: u32 = 16384;
const rows_max: u32 = 8;
const chunks_max: u32 = groups_max / chunk;
/// The group keys of the store: the candidates and the largest `key_base` of a case.
const keys_groups: u32 = groups_max + key_base_max;
const key_base_max: u32 = 64;

/// The fill of the words and the list before a compared run.
const clear_word: u32 = 0xFFFF_FFFF;

comptime {
    assert(groups_max % chunk == 0);
    assert(chunk % lanes == 0);
    for (line_groups) |n| {
        assert(n <= groups_max);
    }
}

// -- types ------------------------------------------------------------------

/// The flags of the check.
pub const Options = struct {
    repeat: u32,
    seed: u64,
    chain: u32,
    /// Write the ISA of every kernel to this directory, and run no dispatch.
    dump_isa: ?[]const u8,
};

const Kernel = enum { score, digit, list, select };

/// One row of a case: its candidates, the positions of its open group, and its first group key.
const RowSpec = struct { n: u32, open: u32, key_base: u32 };

/// How a case fills the group keys and the index queries.
const Fill = enum {
    /// Random keys and queries.
    random,
    /// Group g takes the key of group g % 37, so many scores are exact ties.
    ties,
    /// 300 groups take random keys, and the other keys are 0, so their score is exactly 0.
    zeros,
    /// 490 groups score above a tie of 40 groups at 240 .. 279, and the rest score 0. A pick of
    /// 512 takes the ties 240 .. 261, so the threshold tie crosses the chunk edge at 256.
    split_tie,
};

const Case = struct {
    name: []const u8,
    fill: Fill,
    rows: []const RowSpec,
};

/// One row of `n` candidates and `open` positions of the open group, at the first group key.
fn one(n: u32, open: u32) RowSpec {
    return .{ .n = n, .open = open, .key_base = 0 };
}

const cases = [_]Case{
    .{ .name = "random_1024", .fill = .random, .rows = &.{one(1024, 1)} },
    .{ .name = "random_4096", .fill = .random, .rows = &.{one(4096, 0)} },
    .{ .name = "random_16384", .fill = .random, .rows = &.{one(16384, 3)} },
    .{ .name = "partial_chunk", .fill = .random, .rows = &.{one(4097, 2)} },
    .{ .name = "ties", .fill = .ties, .rows = &.{one(4096, 1)} },
    .{ .name = "zeros", .fill = .zeros, .rows = &.{one(16384, 2)} },
    .{ .name = "split_tie", .fill = .split_tie, .rows = &.{one(4096, 0)} },
    .{ .name = "rows", .fill = .random, .rows = &.{
        .{ .n = 16384, .open = 1, .key_base = 0 },
        .{ .n = 4097, .open = 0, .key_base = 7 },
        .{ .n = 1000, .open = 3, .key_base = 0 },
        .{ .n = 513, .open = 2, .key_base = key_base_max },
        .{ .n = 512, .open = 0, .key_base = 0 },
        .{ .n = 300, .open = 1, .key_base = 3 },
        .{ .n = 1, .open = 2, .key_base = 0 },
    } },
    .{ .name = "rows_ties", .fill = .ties, .rows = &.{
        .{ .n = 2049, .open = 3, .key_base = 0 },
        .{ .n = 600, .open = 0, .key_base = 5 },
        .{ .n = 256, .open = 1, .key_base = 0 },
    } },
};

/// The buffers of the check, in the order of the bindings.
const Buffers = struct {
    bufs: [bindings]kernels.DeviceBuffer,

    const keys_at = 0;
    const queries_at = 1;
    const words_at = 2;
    const bins_at = 3;
    const list_at = 4;
    const rows_at = 5;
    const state_at = 6;

    /// The bytes of each buffer.
    const bytes = [bindings]u64{
        @as(u64, keys_groups) * shape.key_width * 4,
        @as(u64, rows_max) * shape.queryLen() * 4,
        @as(u64, rows_max) * groups_max * 4,
        @as(u64, rows_max) * digits * chunks_max * indexer.digit_bins * 4,
        @as(u64, rows_max) * list_stride * 4,
        @as(u64, rows_max) * 16,
        @as(u64, rows_max) * digits * 8,
    };

    fn deinit(self: *Buffers) void {
        for (&self.bufs) |*b| {
            b.deinit();
        }
    }
};

const list_stride: u32 = shape.budget / shape.group + 1;

/// The kernels of the check and their set over the buffers.
const Select = struct {
    ctx: *const vulkan_ctx.Context,
    b: Buffers,
    /// The clear words that the words buffer takes before a compared run.
    fill: []const u32,
    kernel: kernels.indexer.IndexSelect,
    pool: vk.DescriptorPool,
    set: vk.DescriptorSet,

    fn deinit(self: *Select) void {
        if (!kernels.drainStaging(self.ctx)) return;

        self.ctx.vkd.destroyDescriptorPool(self.ctx.device, self.pool, null);
        self.kernel.deinit();
        self.b.deinit();
    }
};

const Blob = struct {
    label: []const u8,
    spv: []align(@alignOf(u32)) const u8,
    bindings: u32 = bindings,
    push: u32,
};

/// The blobs of `--dump-isa`.
const isa_blobs = if (build_options.use_vulkan) [_]Blob{
    selectBlob("index_score", &kernels.spirv_gated.index_score_spv),
    selectBlob("index_digit", &kernels.spirv_gated.index_digit_spv),
    selectBlob("index_list", &kernels.spirv_gated.index_list_spv),
    .{
        .label = "index_norm",
        .spv = &kernels.spirv_gated.index_norm_spv,
        .bindings = kernels.indexer.IndexNorm.bindings,
        .push = @sizeOf(kernels.indexer.IndexNorm.Push),
    },
} else [_]Blob{};

/// A chain of `units` units of one kernel over `rows` rows, a barrier after each dispatch.
const IndexChain = struct {
    select: *const Select,
    kernel: Kernel,
    rows: u32,
    /// The chunks of the row with the most candidates: the grid width.
    grid: u32,
    /// The most candidates of a row.
    n_max: u32,
    units: u32,

    /// The chain through `IndexSelect.recordStage`: stage 0 the score, 1 to 3 the digit passes,
    /// 4 the list.
    pub fn recordChain(self: IndexChain, cb: vk.CommandBuffer) void {
        const s = self.select;
        const run: kernels.indexer.IndexSelect.Run = .{
            .rows = self.rows,
            .n_max = self.n_max,
            .push = .{
                .word_stride = groups_max,
                .chunk_stride = chunks_max,
                .list_stride = list_stride,
            },
        };
        assert(run.grid() == self.grid);
        const first: u32, const end: u32 = switch (self.kernel) {
            .score => .{ 0, 1 },
            .digit => .{ 1, 4 },
            .list => .{ 4, 5 },
            .select => .{ 0, 5 },
        };
        for (0..self.units) |_| {
            for (first..end) |at| {
                s.kernel.recordStage(cb, s.set, run, @intCast(at));
                s.kernel.recordBarrier(cb);
            }
        }
    }
};

/// The inputs of one case on the host, and the words and the lists of the CPU functions.
const Host = struct {
    keys: []f32,
    queries: []f32,
    rows: []u32,
    words: [][]u32,
    lists: [][]u32,
};

/// The rows whose words and whose lists differ from the CPU in one run.
const Diff = struct { words: u32, lists: u32 };

// -- api --------------------------------------------------------------------

/// Run the case lines and the chain lines, or write the ISA of every kernel with `--dump-isa`.
pub fn indexerCheck(ctx: context.Context, opts: Options) !void {
    const w = &ctx.stdout.interface;
    const args = zigferencer.cli.args;
    const chain_ok = opts.chain >= 1 and opts.chain <= rate_mod.chain_max;
    if (opts.dump_isa == null and !chain_ok) {
        return args.fail(ctx.io, "indexer needs --chain 1..{d}", .{rate_mod.chain_max});
    }
    if (opts.repeat < 1 or opts.repeat > rate_mod.repeat_max) {
        return args.fail(ctx.io, "--repeat must be 1..{d}", .{rate_mod.repeat_max});
    }

    var options = ctx.vk_options;
    if (opts.dump_isa != null) {
        options.pipeline_stats = true;
    }
    const ctxp = try ctx.arena.create(vulkan_ctx.Context);
    ctxp.* = try vulkan_ctx.Context.init(ctx.arena, options);
    defer ctxp.deinit();

    _ = try gpu_selftest_roof.printDevice(ctx, ctxp);
    if (opts.dump_isa) |dir_path| return dumpBlobs(ctx, ctxp, dir_path);

    const rate = try ctx.arena.create(rate_mod.Rate);
    rate.* = try rate_mod.Rate.init(ctxp);
    defer rate.deinit();

    const select = try ctx.arena.create(Select);
    try initSelect(select, ctxp, ctx.arena);
    defer select.deinit();

    try w.print("indexer seed={d} repeat={d} chain={d} heads={d} key_width={d} budget={d} " ++
        "group={d} chunk={d}\n", .{
        opts.seed,
        opts.repeat,
        opts.chain,
        shape.heads,
        shape.key_width,
        shape.budget,
        shape.group,
        chunk,
    });
    try w.flush();

    var bad: u32 = 0;
    var prng = std.Random.DefaultPrng.init(opts.seed);
    for (cases) |case| {
        const host = try hostCase(ctx.arena, prng.random(), case);
        try uploadCase(rate, select, host);
        const chain = chainOf(select, .select, case.rows, 1);
        const diff = try checkRun(rate, select, chain, case, host);
        const ok = diff.words == 0 and diff.lists == 0;
        bad += @intFromBool(!ok);
        try w.print("indexer case={s} form=production rows={d} groups={s} words_vs_cpu={d} " ++
            "lists_vs_cpu={d} check={s}\n", .{
            case.name,
            case.rows.len,
            try groupsText(ctx.arena, case.rows),
            diff.words,
            diff.lists,
            if (ok) "ok" else "FAIL",
        });
        try w.flush();
    }

    for (line_groups) |n| {
        const rows = [_]RowSpec{.{ .n = n, .open = 1, .key_base = 0 }};
        const case: Case = .{ .name = "chain", .fill = .random, .rows = &rows };
        const host = try hostCase(ctx.arena, prng.random(), case);
        try uploadCase(rate, select, host);
        bad += try chainLines(ctx, rate, select, case, host, opts);
    }

    bad += try normLines(ctx, ctxp, prng.random());

    try w.print("indexer RESULT: {s} (lines that fail the check: {d})\n", .{
        if (bad == 0) "PASS" else "FAIL",
        bad,
    });
    try w.flush();
    if (bad != 0) return error.IndexerCheckFailed;
}

// -- helpers ----------------------------------------------------------------

/// A blob of `index_select.comp` with the bindings and the push range of `IndexSelect`.
fn selectBlob(label: []const u8, spv: []align(@alignOf(u32)) const u8) Blob {
    return .{ .label = label, .spv = spv, .push = @sizeOf(kernels.indexer.IndexSelect.Push) };
}

fn initSelect(select: *Select, ctxp: *const vulkan_ctx.Context, arena: Allocator) !void {
    const fill = try arena.alloc(u32, @as(usize, rows_max) * groups_max);
    @memset(fill, clear_word);
    select.fill = fill;
    select.ctx = ctxp;
    select.b = .{ .bufs = @splat(.{ .ctx = ctxp }) };
    errdefer select.b.deinit();
    for (&select.b.bufs, Buffers.bytes) |*buf, bytes| {
        try buf.ensure(bytes);
    }

    select.kernel = try kernels.indexer.IndexSelect.init(ctxp);
    errdefer select.kernel.deinit();
    select.pool = try kernels.createSingleSetPool(ctxp, bindings);
    errdefer ctxp.vkd.destroyDescriptorPool(ctxp.device, select.pool, null);
    const layout = select.kernel.setLayout();
    select.set = try kernels.allocateOneSet(ctxp, select.pool, layout);
    var infos: [bindings]vk.DescriptorBufferInfo = undefined;
    for (&infos, &select.b.bufs) |*info, *buf| {
        info.* = .{ .buffer = buf.buffer, .offset = 0, .range = buf.capacity };
    }
    kernels.updateStorageBindings(ctxp, select.set, &infos);
}

fn chainOf(
    select: *const Select,
    kernel: Kernel,
    rows: []const RowSpec,
    units: u32,
) IndexChain {
    var n_max: u32 = 0;
    for (rows) |r| {
        n_max = @max(n_max, r.n);
    }

    assert(rows.len >= 1 and rows.len <= rows_max);
    assert(n_max >= 1 and n_max <= groups_max);
    return .{
        .select = select,
        .kernel = kernel,
        .rows = @intCast(rows.len),
        .grid = std.math.divCeil(u32, n_max, chunk) catch unreachable,
        .n_max = n_max,
        .units = units,
    };
}

/// Fill the inputs of a case and compute the words and the lists of the CPU functions.
fn hostCase(arena: Allocator, r: std.Random, case: Case) !Host {
    const kw = shape.key_width;
    const keys = try arena.alloc(f32, @as(usize, keys_groups) * kw);
    const queries = try arena.alloc(f32, @as(usize, rows_max) * shape.queryLen());
    for (queries) |*q| {
        q.* = r.float(f32) * 2 - 1;
    }

    switch (case.fill) {
        .random => for (keys) |*k| {
            k.* = r.float(f32) * 2 - 1;
        },
        .ties => {
            for (keys[0 .. 37 * kw]) |*k| {
                k.* = r.float(f32) * 2 - 1;
            }
            for (37..keys_groups) |g| {
                @memcpy(keys[g * kw ..][0..kw], keys[(g % 37) * kw ..][0..kw]);
            }
        },
        .zeros => {
            @memset(keys, 0);
            for (0..300) |_| {
                const g = r.uintLessThan(usize, keys_groups);
                for (keys[g * kw ..][0..kw]) |*k| {
                    k.* = r.float(f32) * 2 - 1;
                }
            }
        },
        .split_tie => splitTie(r, keys, queries),
    }

    const rows = try arena.alloc(u32, 4 * case.rows.len);
    const words = try arena.alloc([]u32, case.rows.len);
    const lists = try arena.alloc([]u32, case.rows.len);
    var hist: [indexer.digit_bins]u32 = undefined;
    for (case.rows, 0..) |spec, i| {
        assert(spec.open < shape.group);
        assert(spec.key_base <= key_base_max);
        const c = shape.group * spec.n + spec.open;
        const picked = shape.picked(c);
        rows[4 * i ..][0..4].* = .{ spec.n, picked, spec.key_base, @intFromBool(spec.open != 0) };
        words[i] = try arena.alloc(u32, spec.n);
        lists[i] = try arena.alloc(u32, shape.listMax());
        const iq = queries[i * shape.queryLen() ..][0..shape.queryLen()];
        const key_rows = keys[@as(usize, spec.key_base) * kw ..][0 .. @as(usize, spec.n) * kw];
        const len = indexer.selectRow(shape, c, iq, key_rows, words[i], &hist, lists[i]);
        lists[i] = lists[i][0..len];
    }

    return .{ .keys = keys, .queries = queries, .rows = rows, .words = words, .lists = lists };
}

/// Every head of every query equals one vector u. A strong group holds u times a factor in
/// [1, 2), a tie group holds u / 2, and every other group holds -u. So the strong groups score
/// above the ties, the ties score one value, and the rest score exactly 0.
fn splitTie(r: std.Random, keys: []f32, queries: []f32) void {
    const kw = shape.key_width;
    var u: [shape.key_width]f32 = undefined;
    for (&u) |*x| {
        x.* = r.float(f32) * 2 - 1;
    }
    for (0..queries.len / kw) |h| {
        @memcpy(queries[h * kw ..][0..kw], &u);
    }

    var strong: u32 = 0;
    for (0..keys.len / kw) |g| {
        const key = keys[g * kw ..][0..kw];
        const tie = g >= 240 and g < 280;
        const factor: f32 = if (tie)
            0.5
        else if (strong < 490 and g >= 300 and g % 7 == 0) blk: {
            strong += 1;
            break :blk 1 + r.float(f32);
        } else -1;
        for (key, u) |*k, x| {
            k.* = x * factor;
        }
    }

    assert(strong == 490);
}

fn uploadCase(rate: *rate_mod.Rate, select: *const Select, host: Host) !void {
    const b = &select.b.bufs;
    try rate.upload(&b[Buffers.keys_at], @ptrCast(host.keys));
    try rate.upload(&b[Buffers.queries_at], @ptrCast(host.queries));
    try rate.upload(&b[Buffers.rows_at], host.rows);
}

/// One run of `chain` after the fill of the words and the list, and the count of the words and
/// the lists that differ from the CPU.
fn checkRun(
    rate: *rate_mod.Rate,
    select: *const Select,
    chain: IndexChain,
    case: Case,
    host: Host,
) !Diff {
    const b = &select.b.bufs;
    try rate.upload(&b[Buffers.words_at], select.fill[0 .. case.rows.len * groups_max]);

    // `checkChain` fills the list with the clear word before the run.
    _ = try rate.checkChain(chain, &b[Buffers.list_at], case.rows.len * list_stride);
    const words = try wordDiffs(rate, select, host);
    return .{ .words = words, .lists = try listDiffs(rate, select, host) };
}

/// The rows whose words differ from the CPU, read with no run.
fn wordDiffs(rate: *rate_mod.Rate, select: *const Select, host: Host) !u32 {
    const words = try rate.read(&select.b.bufs[Buffers.words_at], host.words.len * groups_max);
    var rows: u32 = 0;
    for (host.words, 0..) |want, i| {
        const got = words[i * groups_max ..][0..want.len];
        rows += @intFromBool(!std.mem.eql(u32, want, got));
    }

    return rows;
}

/// The rows whose lists differ from the CPU, read with no run.
fn listDiffs(rate: *rate_mod.Rate, select: *const Select, host: Host) !u32 {
    const lists = try rate.read(&select.b.bufs[Buffers.list_at], host.lists.len * list_stride);
    var rows: u32 = 0;
    for (host.lists, 0..) |want, i| {
        const got = lists[i * list_stride ..][0..want.len];
        rows += @intFromBool(!std.mem.eql(u32, want, got));
    }

    return rows;
}

/// The chain lines of one candidate count: the score, then the digit stages, the list, and the
/// whole step. Returns the count of the lines that fail.
fn chainLines(
    ctx: context.Context,
    rate: *rate_mod.Rate,
    select: *const Select,
    case: Case,
    host: Host,
    opts: Options,
) !u32 {
    const w = &ctx.stdout.interface;
    var bad: u32 = 0;
    for ([_]Kernel{ .score, .digit, .list, .select }) |kernel| {
        // A full step first, so a chain of one stage reads the bins and the state of the step.
        _ = try checkRun(rate, select, chainOf(select, .select, case.rows, 1), case, host);
        const chain = chainOf(select, kernel, case.rows, opts.chain);
        const spread = try rate.timeChain(chain, opts.chain, opts.repeat);
        const words = try wordDiffs(rate, select, host);
        const lists = try listDiffs(rate, select, host);
        const ok = words == 0 and lists == 0;
        bad += @intFromBool(!ok);
        try w.print("indexer kernel={t} form=production groups={d} rows=1 chain={d} " ++
            "unit_us_min={d:.2} unit_us_med={d:.2} unit_us_max={d:.2} words_vs_cpu={d} " ++
            "lists_vs_cpu={d} check={s}\n", .{
            kernel,
            case.rows[0].n,
            opts.chain,
            spread.min_ns / 1000,
            spread.median_ns / 1000,
            spread.max_ns / 1000,
            words,
            lists,
            if (ok) "ok" else "FAIL",
        });
        try w.flush();
    }

    return bad;
}

/// The norm lines: random query heads (group 1) and group keys (group 4) through `IndexNorm`
/// against the CPU norm of `indexer.indexQuery` and `indexer.groupKey`, before the RoPE. Returns
/// the count of the lines that fail.
fn normLines(ctx: context.Context, ctxp: *const vulkan_ctx.Context, r: std.Random) !u32 {
    const w = &ctx.stdout.interface;
    const IndexNorm = kernels.indexer.IndexNorm;
    const kw = shape.key_width;
    const items: u32 = 256;
    const eps: f32 = 1e-6;
    const tol = IndexNorm.requires.tolerance.relative;
    var norm = try IndexNorm.init(ctxp);
    defer norm.deinit();

    const weight = try ctx.arena.alloc(f32, kw);
    for (weight) |*x| {
        x.* = 0.5 + r.float(f32);
    }

    var bad: u32 = 0;
    for ([_]u32{ 1, shape.group }) |group| {
        const input = try ctx.arena.alloc(f32, items * group * kw);
        for (input) |*x| {
            x.* = (r.float(f32) * 2 - 1) * 3;
        }
        const out = try ctx.arena.alloc(f32, items * kw);
        var bufs = [IndexNorm.bindings]kernels.indexer.Stage{
            .{ .bytes = std.mem.sliceAsBytes(input), .read_back = false },
            .{ .bytes = std.mem.sliceAsBytes(weight), .read_back = false },
            .{ .bytes = std.mem.sliceAsBytes(out), .read_back = true },
        };
        try norm.run(&bufs, IndexNorm.pushOf(group, eps, 0, 0), items);

        var err_max: f32 = 0;
        var mean: [shape.key_width]f32 = undefined;
        var want: [shape.key_width]f32 = undefined;
        for (0..items) |i| {
            const keys = input[i * group * kw ..][0 .. group * kw];
            @memcpy(&mean, keys[0..kw]);
            for (1..group) |k| {
                for (&mean, keys[k * kw ..][0..kw]) |*m, x| {
                    m.* += x;
                }
            }
            const inv_group: f32 = 1.0 / @as(f32, @floatFromInt(group));
            for (&mean) |*m| {
                m.* *= inv_group;
            }

            naive.rmsnorm(&mean, weight, eps, &want);
            var err: f32 = 0;
            var top: f32 = 0;
            for (want, out[i * kw ..][0..kw]) |a, b| {
                err = @max(err, @abs(a - b));
                top = @max(top, @abs(a));
            }
            err_max = @max(err_max, err / top);
        }

        const ok = err_max <= tol;
        bad += @intFromBool(!ok);
        try w.print("indexer norm group={d} items={d} rel_err_max={e:.3} tolerance={e:.1} " ++
            "check={s}\n", .{ group, items, err_max, tol, if (ok) "ok" else "FAIL" });
        try w.flush();
    }

    return bad;
}

fn groupsText(arena: Allocator, rows: []const RowSpec) ![]const u8 {
    var text: std.Io.Writer.Allocating = .init(arena);
    for (rows, 0..) |r, i| {
        if (i > 0) {
            try text.writer.writeByte(',');
        }
        try text.writer.print("{d}", .{r.n});
    }

    return text.written();
}

/// Write the statistics and the driver ISA of every kernel to `dir_path` as
/// `indexer-<label>.txt`. It runs no dispatch.
fn dumpBlobs(ctx: context.Context, ctxp: *const vulkan_ctx.Context, dir_path: []const u8) !void {
    const w = &ctx.stdout.interface;
    const io = ctx.io;
    try std.Io.Dir.cwd().createDirPath(io, dir_path);
    var dir = try std.Io.Dir.cwd().openDir(io, dir_path, .{});
    defer dir.close(io);

    const flags = kernels.pipeline_stats.captureFlags(ctxp, true);
    for (isa_blobs) |blob| {
        const spv = blob.spv;
        const pipeline = try kernels.Pipeline.initFlags(ctxp, spv, blob.bindings, blob.push, flags);
        defer pipeline.deinit(ctxp);
        const handle = pipeline.handle;
        try gpu_selftest_roof.dumpKernel(ctx, ctxp, dir, dir_path, "indexer", blob.label, handle);
    }

    try w.print("indexer isa blobs={d} dir={s}\n", .{ isa_blobs.len, dir_path });
    try w.flush();
}
