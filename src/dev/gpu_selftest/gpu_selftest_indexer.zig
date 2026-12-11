//! `gpu-selftest indexer`: the indexer kernels of the Qwen4 sparse attention against
//! `indexer.scoreWords` and `indexer.selectList`, at the Qwen4 card shape (4 heads of 128, a budget
//! of 2048 positions, groups of 4).
//!
//! One step of a row is 5 dispatches with a barrier after each: the score, the digit stage at
//! pass 1, 2, and 3, then the list. The study digit and list kernels have two forms. `recount`
//! finds every digit before its own again from the bins, and `carry` reads the prefix that the
//! stage before wrote. The form `production` records the production blobs through
//! `kernels.indexer.IndexSelect`. Every form gives one list.
//!
//! Case lines. Each case runs one step and compares the words of every row and the list of every
//! row with the CPU functions, bit for bit, in both forms. The cases hold random values, exact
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

/// The indexer of the Qwen4 card. The study blobs take the heads and the width as defines.
const shape: indexer.Shape = .{ .heads = 4, .key_width = 128, .budget = 2048, .group = 4 };

/// The groups of one chunk and the lanes of one workgroup, as `study_index.comp`.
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

const Push = extern struct {
    word_stride: u32,
    chunk_stride: u32,
    list_stride: u32,
    pass: u32,
};

const Form = enum { recount, carry, production };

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

/// The buffers of the study, in the order of the bindings.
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

/// The pipelines and the sets of the study.
const Study = struct {
    ctx: *const vulkan_ctx.Context,
    pipelines: [blobs.len]kernels.Pipeline,
    pools: [blobs.len]vk.DescriptorPool,
    sets: [blobs.len]vk.DescriptorSet,
    b: Buffers,
    /// The clear words that the words buffer takes before a compared run.
    fill: []const u32,
    /// The production kernels and their set over the same buffers.
    production: kernels.indexer.IndexSelect,
    production_pool: vk.DescriptorPool,
    production_set: vk.DescriptorSet,

    fn deinit(self: *Study) void {
        if (!kernels.drainStaging(self.ctx)) return;

        for (self.pools) |pool| {
            self.ctx.vkd.destroyDescriptorPool(self.ctx.device, pool, null);
        }
        self.ctx.vkd.destroyDescriptorPool(self.ctx.device, self.production_pool, null);
        self.production.deinit();
        for (self.pipelines) |p| {
            p.deinit(self.ctx);
        }
        self.b.deinit();
    }
};

const Blob = struct {
    label: []const u8,
    spv: []align(@alignOf(u32)) const u8,
    bindings: u32 = bindings,
    push: u32 = @sizeOf(Push),
};

/// The blobs in the order of `Study.pipelines`: the score, then the digit and the list of each
/// form.
const blobs = if (build_options.use_vulkan) [_]Blob{
    .{ .label = "score", .spv = kernels.study_index.score },
    .{ .label = "digit_recount", .spv = kernels.study_index.digit_recount },
    .{ .label = "list_recount", .spv = kernels.study_index.list_recount },
    .{ .label = "digit_carry", .spv = kernels.study_index.digit_carry },
    .{ .label = "list_carry", .spv = kernels.study_index.list_carry },
} else [_]Blob{};

/// The blobs of `--dump-isa`: the study blobs, then the production blobs. The production
/// selection blobs are byte-equal to the score blob and the carry blobs of the study.
const isa_blobs = if (build_options.use_vulkan) blobs ++ [_]Blob{
    .{ .label = "index_score", .spv = &kernels.spirv_gated.index_score_spv },
    .{ .label = "index_digit", .spv = &kernels.spirv_gated.index_digit_spv },
    .{ .label = "index_list", .spv = &kernels.spirv_gated.index_list_spv },
    .{
        .label = "index_norm",
        .spv = &kernels.spirv_gated.index_norm_spv,
        .bindings = kernels.indexer.IndexNorm.bindings,
        .push = @sizeOf(kernels.indexer.IndexNorm.Push),
    },
} else [_]Blob{};

/// A chain of `units` units of one kernel over `rows` rows, a barrier after each dispatch.
const IndexChain = struct {
    study: *const Study,
    form: Form,
    kernel: Kernel,
    rows: u32,
    /// The chunks of the row with the most candidates: the grid width.
    grid: u32,
    /// The most candidates of a row.
    n_max: u32,
    units: u32,

    pub fn recordChain(self: IndexChain, cb: vk.CommandBuffer) void {
        if (self.form == .production) return self.recordProduction(cb);

        for (0..self.units) |_| {
            switch (self.kernel) {
                .score => self.stage(cb, 0, 0),
                .digit => self.digitStages(cb),
                .list => self.stage(cb, self.formAt(2), 0),
                .select => {
                    self.stage(cb, 0, 0);
                    self.digitStages(cb);
                    self.stage(cb, self.formAt(2), 0);
                },
            }
        }
    }

    /// The chain through `IndexSelect.recordStage`: stage 0 the score, 1 to 3 the digit passes,
    /// 4 the list.
    fn recordProduction(self: IndexChain, cb: vk.CommandBuffer) void {
        const s = self.study;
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
                s.production.recordStage(cb, s.production_set, run, @intCast(at));
                s.production.recordBarrier(cb);
            }
        }
    }

    fn digitStages(self: IndexChain, cb: vk.CommandBuffer) void {
        for (1..digits) |pass| {
            self.stage(cb, self.formAt(1), @intCast(pass));
        }
    }

    /// The pipeline index of the digit (1) or the list (2) kernel of the form.
    fn formAt(self: IndexChain, kernel: u32) u32 {
        return kernel + @as(u32, if (self.form == .carry) 2 else 0);
    }

    fn stage(self: IndexChain, cb: vk.CommandBuffer, at: u32, pass: u32) void {
        const s = self.study;
        const vkd = s.ctx.vkd;
        const p = &s.pipelines[at];
        const push: Push = .{
            .word_stride = groups_max,
            .chunk_stride = chunks_max,
            .list_stride = list_stride,
            .pass = pass,
        };
        vkd.cmdBindPipeline(cb, .compute, p.handle);
        const sets = [_]vk.DescriptorSet{s.sets[at]};
        vkd.cmdBindDescriptorSets(cb, .compute, p.pipeline_layout, 0, &sets, null);
        const bytes = std.mem.asBytes(&push);
        vkd.cmdPushConstants(cb, p.pipeline_layout, .{ .compute_bit = true }, 0, bytes.len, bytes);
        vkd.cmdDispatch(cb, self.grid, 1, self.rows);
        rate_mod.barrierShader(s.ctx, cb);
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

    const study = try ctx.arena.create(Study);
    try initStudy(study, ctxp, ctx.arena);
    defer study.deinit();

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
        try uploadCase(rate, study, host);
        for ([_]Form{ .recount, .carry, .production }) |form| {
            const chain = chainOf(study, form, .select, case.rows, 1);
            const diff = try checkRun(rate, study, chain, case, host);
            const ok = diff.words == 0 and diff.lists == 0;
            bad += @intFromBool(!ok);
            try w.print("indexer case={s} form={t} rows={d} groups={s} words_vs_cpu={d} " ++
                "lists_vs_cpu={d} check={s}\n", .{
                case.name,
                form,
                case.rows.len,
                try groupsText(ctx.arena, case.rows),
                diff.words,
                diff.lists,
                if (ok) "ok" else "FAIL",
            });
            try w.flush();
        }
    }

    for (line_groups) |n| {
        const rows = [_]RowSpec{.{ .n = n, .open = 1, .key_base = 0 }};
        const case: Case = .{ .name = "chain", .fill = .random, .rows = &rows };
        const host = try hostCase(ctx.arena, prng.random(), case);
        try uploadCase(rate, study, host);
        bad += try chainLines(ctx, rate, study, case, host, opts);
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

fn initStudy(study: *Study, ctxp: *const vulkan_ctx.Context, arena: Allocator) !void {
    const fill = try arena.alloc(u32, @as(usize, rows_max) * groups_max);
    @memset(fill, clear_word);
    study.fill = fill;
    study.ctx = ctxp;
    study.b = .{ .bufs = @splat(.{ .ctx = ctxp }) };
    errdefer study.b.deinit();
    for (&study.b.bufs, Buffers.bytes) |*buf, bytes| {
        try buf.ensure(bytes);
    }

    var made: usize = 0;
    errdefer for (study.pipelines[0..made]) |p| {
        p.deinit(ctxp);
    };
    var pooled: usize = 0;
    errdefer for (study.pools[0..pooled]) |pool| {
        ctxp.vkd.destroyDescriptorPool(ctxp.device, pool, null);
    };
    for (blobs, 0..) |blob, i| {
        study.pipelines[i] = try kernels.Pipeline.init(ctxp, blob.spv, bindings, @sizeOf(Push));
        made += 1;
        study.pools[i] = try kernels.createSingleSetPool(ctxp, bindings);
        pooled += 1;
        const layout = study.pipelines[i].set_layout;
        study.sets[i] = try kernels.allocateOneSet(ctxp, study.pools[i], layout);
        var infos: [bindings]vk.DescriptorBufferInfo = undefined;
        for (&infos, &study.b.bufs) |*info, *buf| {
            info.* = .{ .buffer = buf.buffer, .offset = 0, .range = buf.capacity };
        }
        kernels.updateStorageBindings(ctxp, study.sets[i], &infos);
    }

    study.production = try kernels.indexer.IndexSelect.init(ctxp);
    errdefer study.production.deinit();
    study.production_pool = try kernels.createSingleSetPool(ctxp, bindings);
    errdefer ctxp.vkd.destroyDescriptorPool(ctxp.device, study.production_pool, null);
    const layout = study.production.setLayout();
    study.production_set = try kernels.allocateOneSet(ctxp, study.production_pool, layout);
    var infos: [bindings]vk.DescriptorBufferInfo = undefined;
    for (&infos, &study.b.bufs) |*info, *buf| {
        info.* = .{ .buffer = buf.buffer, .offset = 0, .range = buf.capacity };
    }
    kernels.updateStorageBindings(ctxp, study.production_set, &infos);
}

fn chainOf(
    study: *const Study,
    form: Form,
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
        .study = study,
        .form = form,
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

fn uploadCase(rate: *rate_mod.Rate, study: *const Study, host: Host) !void {
    const b = &study.b.bufs;
    try rate.upload(&b[Buffers.keys_at], @ptrCast(host.keys));
    try rate.upload(&b[Buffers.queries_at], @ptrCast(host.queries));
    try rate.upload(&b[Buffers.rows_at], host.rows);
}

/// One run of `chain` after the fill of the words and the list, and the count of the words and
/// the lists that differ from the CPU.
fn checkRun(
    rate: *rate_mod.Rate,
    study: *const Study,
    chain: IndexChain,
    case: Case,
    host: Host,
) !Diff {
    const b = &study.b.bufs;
    try rate.upload(&b[Buffers.words_at], study.fill[0 .. case.rows.len * groups_max]);

    // `checkChain` fills the list with the clear word before the run.
    _ = try rate.checkChain(chain, &b[Buffers.list_at], case.rows.len * list_stride);
    const words = try wordDiffs(rate, study, host);
    return .{ .words = words, .lists = try listDiffs(rate, study, host) };
}

/// The rows whose words differ from the CPU, read with no run.
fn wordDiffs(rate: *rate_mod.Rate, study: *const Study, host: Host) !u32 {
    const words = try rate.read(&study.b.bufs[Buffers.words_at], host.words.len * groups_max);
    var rows: u32 = 0;
    for (host.words, 0..) |want, i| {
        const got = words[i * groups_max ..][0..want.len];
        rows += @intFromBool(!std.mem.eql(u32, want, got));
    }

    return rows;
}

/// The rows whose lists differ from the CPU, read with no run.
fn listDiffs(rate: *rate_mod.Rate, study: *const Study, host: Host) !u32 {
    const lists = try rate.read(&study.b.bufs[Buffers.list_at], host.lists.len * list_stride);
    var rows: u32 = 0;
    for (host.lists, 0..) |want, i| {
        const got = lists[i * list_stride ..][0..want.len];
        rows += @intFromBool(!std.mem.eql(u32, want, got));
    }

    return rows;
}

/// The chain lines of one candidate count: the score, then the digit stages, the list, and the
/// whole step of each form. Returns the count of the lines that fail.
fn chainLines(
    ctx: context.Context,
    rate: *rate_mod.Rate,
    study: *const Study,
    case: Case,
    host: Host,
    opts: Options,
) !u32 {
    const w = &ctx.stdout.interface;
    const Line = struct { kernel: Kernel, form: Form };
    const lines = [_]Line{
        .{ .kernel = .score, .form = .recount },
        .{ .kernel = .digit, .form = .recount },
        .{ .kernel = .list, .form = .recount },
        .{ .kernel = .select, .form = .recount },
        .{ .kernel = .digit, .form = .carry },
        .{ .kernel = .list, .form = .carry },
        .{ .kernel = .select, .form = .carry },
        .{ .kernel = .score, .form = .production },
        .{ .kernel = .digit, .form = .production },
        .{ .kernel = .list, .form = .production },
        .{ .kernel = .select, .form = .production },
    };
    var bad: u32 = 0;
    for (lines) |line| {
        // A full step first, so a chain of one stage reads the bins and the state of its form.
        _ = try checkRun(rate, study, chainOf(study, line.form, .select, case.rows, 1), case, host);
        const chain = chainOf(study, line.form, line.kernel, case.rows, opts.chain);
        const spread = try rate.timeChain(chain, opts.chain, opts.repeat);
        const words = try wordDiffs(rate, study, host);
        const lists = try listDiffs(rate, study, host);
        const ok = words == 0 and lists == 0;
        bad += @intFromBool(!ok);
        const study_score = line.kernel == .score and line.form != .production;
        const form = if (study_score) "-" else @tagName(line.form);
        try w.print("indexer kernel={t} form={s} groups={d} rows=1 chain={d} " ++
            "unit_us_min={d:.2} unit_us_med={d:.2} unit_us_max={d:.2} words_vs_cpu={d} " ++
            "lists_vs_cpu={d} check={s}\n", .{
            line.kernel,
            form,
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
