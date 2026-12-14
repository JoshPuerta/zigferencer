//! The lines of `gpu-selftest kqchunk`: the production chunk blob of 8 rows of each K-quant
//! expert linear of Qwen4-35B-A3B at a prefill step. The Q4_K and Q5_K blobs step block units,
//! and the Q6_K blob steps one vec4 a lane. A step of 8 or more rows runs the blob of 8 rows.
//!
//! Steps. `random` is one prefill chunk of 128 rows with the random picks of the MoE check.
//! `ladder` is a step of 8 rows whose slots hold 1 to 8 pairs, so each chunk length from 1 to 8
//! runs once. Its slot of 3 pairs runs the guard on the row trips past the pairs of a chunk. A
//! step line prints the chunks of each length and the row trips with no guard and with the guard.
//!
//! Checks. `bits_vs_one_row` counts the outputs of every pair of the step whose bits differ from
//! a step of its row alone, which the one-row blob runs. It must be 0. `rel_max_vs_exact` is the
//! error of `exactError` of the MoE check over the pairs of the first `exact_rows` rows, as the
//! prefill line of the check reads it. It must stay within the tolerance of the quant.
//! `rel_max_all` reads every pair, with the SwiGLU floor of `exactError`. It decides nothing,
//! because the tolerance of a quant comes from the pairs of the first rows.
//!
//! Times. `lone_us` is the median of lone dispatches over rotated weight copies. With `--chain N`
//! the line of the 128-row step adds a chain of N dispatches in one submit, and dispatch i reads
//! copy i % copies. The chain output must give the bits of a lone dispatch.
//!
//! Dump. `--dump-isa DIR` writes the statistics and the ISA of the chunk blob of each kernel as
//! `kqchunk-<kernel>-prod.txt`, and it runs no dispatch.

const std = @import("std");
const build_options = @import("build_options");

const zigferencer = @import("zigferencer");

const context = zigferencer.cli.context;
const moe_check = @import("gpu_selftest_moe.zig");
const rate_mod = @import("gpu_selftest_rate.zig");
const gpu_selftest_roof = @import("gpu_selftest_roof.zig");
// These imports resolve to `void` on a CPU build, so the file still compiles there.
const vk = if (build_options.use_vulkan) @import("vulkan") else void;
const vulkan_ctx = if (build_options.use_vulkan) zigferencer.vulkan_ctx else void;
const kernels = if (build_options.use_vulkan) zigferencer.ops_vulkan else void;

const assert = std.debug.assert;
const used = moe_check.used;

// -- constants --------------------------------------------------------------

/// The rows of the blob that the forms replace, and of the ladder step.
const chunk_rows_max: u32 = 8;

/// The rows of the random step: one prefill chunk of the fused runner.
const step_rows: u32 = 128;

/// The rows of a step whose pairs `rel_max_vs_exact` reads: the `alone_rows` of the MoE check.
const exact_rows: u32 = 2;

/// The pairs that the group arrays of the MoE check hold.
const pairs_max: u32 = @typeInfo(@FieldType(moe_check.Groups, "order")).array.len;

comptime {
    assert(step_rows * used <= pairs_max);
    assert(chunk_rows_max * used <= pairs_max);
    assert(step_rows % chunk_rows_max == 0);
}

/// One kernel: its label and its line in `moe_check.linears`.
const Kernel = struct { label: []const u8, line: u32 };

const chunk_kernels = [_]Kernel{
    .{ .label = "q4k_gate_up", .line = 3 },
    .{ .label = "q6k_down", .line = 6 },
    .{ .label = "q5k_gate_up", .line = 4 },
    .{ .label = "q5k_down", .line = 5 },
};

const Step = enum { random, ladder };

// -- types ------------------------------------------------------------------

/// The picks and the groups of one step, and the one-row words of each of its pairs.
const StepData = struct {
    step: Step,
    rows: u32,
    ids: []const u32,
    groups: moe_check.Groups,
    /// The words of each pair of the step from a step of its row alone.
    alone: []u32,
};

/// A chain of one chunk dispatch over the copy sets, a barrier after each dispatch.
const ChunkChain = struct {
    kernel: *const kernels.LinearGroup,
    shape: kernels.LinearGroup.Shape,
    sets: []const vk.DescriptorSet,
    len: u32,

    pub fn recordChain(self: ChunkChain, cb: vk.CommandBuffer) void {
        assert(self.sets.len >= 1);
        for (0..self.len) |i| {
            self.kernel.recordInto(cb, self.sets[i % self.sets.len], self.shape);
            rate_mod.barrierShader(self.kernel.ctx, cb);
        }
    }
};

/// The chain fields of one line.
const ChainFields = struct {
    len: u32,
    copies: u32,
    spread: rate_mod.Spread,
    bits_vs_lone: u32,
};

/// The values of one kqchunk line.
const Line = struct {
    kernel: []const u8,
    step: Step,
    shape: kernels.LinearGroup.Shape,
    lone_us: f64,
    gbps: f64,
    chain: ?ChainFields,
    one_diffs: u32,
    err: f64,
    err_all: f64,
    ok: bool,
};

// -- api --------------------------------------------------------------------

/// The lines of `gpu-selftest kqchunk`. Returns the count of the lines that fail the check.
pub fn run(
    ctx: context.Context,
    ctxp: *const vulkan_ctx.Context,
    rate: *rate_mod.Rate,
    opts: moe_check.Options,
) !u32 {
    assert(kernels.LinearGroup.rows_max == chunk_rows_max);
    var bad: u32 = 0;
    for (chunk_kernels) |kernel| {
        bad += try runKernel(ctx, ctxp, rate, kernel, opts);
    }
    return bad;
}

/// Write the statistics and the driver ISA of the chunk blob of 8 rows of each kernel to
/// `dir_path` as `kqchunk-<kernel>-prod.txt`. It runs no dispatch.
pub fn dump(ctx: context.Context, ctxp: *const vulkan_ctx.Context, dir_path: []const u8) !void {
    const w = &ctx.stdout.interface;
    const io = ctx.io;
    try std.Io.Dir.cwd().createDirPath(io, dir_path);
    var dir = try std.Io.Dir.cwd().openDir(io, dir_path, .{});
    defer dir.close(io);

    const flags = kernels.pipeline_stats.captureFlags(ctxp, true);
    var blobs: u32 = 0;
    for (chunk_kernels) |kernel| {
        const quant = prodQuant(moe_check.linears[kernel.line]);
        const label = try std.fmt.allocPrint(ctx.arena, "{s}-prod", .{kernel.label});
        const pipeline = try kernels.Pipeline.initFlags(
            ctxp,
            quant.spvs[chunk_rows_max - 1],
            quant.bindings(),
            moe_check.group_push_bytes,
            flags,
        );
        defer pipeline.deinit(ctxp);
        const handle = pipeline.handle;
        try gpu_selftest_roof.dumpKernel(ctx, ctxp, dir, dir_path, "kqchunk", label, handle);
        blobs += 1;
    }
    try w.print("kqchunk isa blobs={d} dir={s}\n", .{ blobs, dir_path });
    try w.flush();
}

// -- helpers ----------------------------------------------------------------

/// The production quant of a K-quant line of the MoE check.
fn prodQuant(linear: @TypeOf(moe_check.linears[0])) kernels.LinearGroup.Quant {
    return switch (linear.kind) {
        .q4_k_swiglu => kernels.LinearGroup.Quant.q4_k_swiglu_frames,
        .q5_k_swiglu => kernels.LinearGroup.Quant.q5_k_swiglu_frames,
        .q5_k => kernels.LinearGroup.Quant.q5_k_frames,
        .q6_k => kernels.LinearGroup.Quant.q6_k_frames,
        .q2_0, .iq4_nl, .iq2_xxs_situ => unreachable,
    };
}

/// The lines of one kernel: one at each step. Returns the count of the bad lines.
fn runKernel(
    ctx: context.Context,
    ctxp: *const vulkan_ctx.Context,
    rate: *rate_mod.Rate,
    kernel: Kernel,
    opts: moe_check.Options,
) !u32 {
    const w = &ctx.stdout.interface;
    const linear = moe_check.linears[kernel.line];
    const quant = prodQuant(linear);
    const pw = linear.pairWidth();
    var setup: moe_check.Setup = try .init(ctx, ctxp, rate, linear, opts.seed +% kernel.line);
    defer setup.deinit(ctx.gpa);

    // A block unit must not cross a k segment, so the blob keeps the vec4 order of the one-row
    // blob.
    const segments = moe_check.shapeOf(linear, step_rows, null).segments();
    assert((linear.k / 256) % segments == 0);

    var ladder_ids: [chunk_rows_max * used]u32 = undefined;
    ladderIds(&ladder_ids);
    const words_max = @as(usize, step_rows) * used * pw;
    const ladder_max = @as(usize, chunk_rows_max) * used * pw;
    const store = try ctx.gpa.alloc(u32, words_max + ladder_max);
    defer ctx.gpa.free(store);
    var steps = [_]StepData{
        .{
            .step = .random,
            .rows = step_rows,
            .ids = setup.ids[0 .. step_rows * used],
            .groups = .init(setup.ids[0 .. step_rows * used], linear.experts),
            .alone = store[0..words_max],
        },
        .{
            .step = .ladder,
            .rows = chunk_rows_max,
            .ids = &ladder_ids,
            .groups = .init(&ladder_ids, linear.experts),
            .alone = store[words_max..][0..ladder_max],
        },
    };
    const lone_words = try ctx.gpa.alloc(u32, words_max);
    defer ctx.gpa.free(lone_words);
    const no_want = try ctx.gpa.alloc(u32, words_max);
    defer ctx.gpa.free(no_want);
    @memset(no_want, 0);

    for (&steps) |*s| {
        try printStep(w, kernel.label, s);
    }

    var group_kernel = try kernels.LinearGroup.init(ctxp, quant);
    defer group_kernel.deinit();
    const oneshot = try kernels.OneShot.init(ctxp, group_kernel.setLayout(), quant.bindings());
    defer oneshot.deinit(ctxp);
    const set = oneshot.desc_set;
    var info_store: [moe_check.copies_max][moe_check.bindings_max]vk.DescriptorBufferInfo =
        undefined;
    var info_slices: [moe_check.copies_max][]const vk.DescriptorBufferInfo = undefined;
    const all = setup.copyInfos(&group_kernel, &info_store, &info_slices);
    var recorder: moe_check.GroupRecorder = .{ .kernel = &group_kernel };

    // The chain takes one set for each copy, each bound before the chain records.
    var chain_shots: [moe_check.copies_max]kernels.OneShot = undefined;
    var chain_sets: [moe_check.copies_max]vk.DescriptorSet = undefined;
    var shots: u32 = 0;
    defer for (chain_shots[0..shots]) |shot| shot.deinit(ctxp);
    if (opts.chain >= 1) {
        while (shots < all.len) : (shots += 1) {
            chain_shots[shots] = try .init(ctxp, group_kernel.setLayout(), quant.bindings());
            chain_sets[shots] = chain_shots[shots].desc_set;
            kernels.updateStorageBindings(ctxp, chain_sets[shots], all[shots]);
        }
    }

    for (&steps) |*s| {
        try aloneWords(rate, &setup, &recorder, set, all[0], s, no_want);
    }

    var bad: u32 = 0;
    for (&steps) |*s| {
        const pairs = s.rows * used;
        const out_len = pairs * pw;
        try setup.b.upload(rate, &s.groups);
        const shape = moe_check.shapeOf(linear, s.rows, null);
        const bytes = s.groups.readBytes(linear.rowBytes(), linear.n, chunk_rows_max);
        const rates = try rate.time(&recorder, .{shape}, set, all, bytes, opts.repeat);
        const out = &setup.b.output;
        const blank = no_want[0..out_len];
        const run_words = try rate.check(&recorder, .{shape}, set, all[0], out, blank);
        @memcpy(lone_words[0..out_len], run_words.words);
        const one_diffs = rate_mod.bitDiff(s.alone[0..out_len], lone_words[0..out_len]).count;
        const got = lone_words[0..out_len];
        const input = setup.input;
        const exact_pairs = exact_rows * used;
        const err = moe_check.exactError(linear, setup.host, s.ids, input, got, exact_pairs);
        const err_all = moe_check.exactError(linear, setup.host, s.ids, input, got, pairs);

        var chain: ?ChainFields = null;
        if (shots >= 1 and s.step == .random) {
            const c: ChunkChain = .{
                .kernel = &group_kernel,
                .shape = shape,
                .sets = chain_sets[0..shots],
                .len = opts.chain,
            };
            const spread = try rate.timeChain(c, opts.chain, opts.repeat);
            const chain_words = try rate.checkChain(c, &setup.b.output, out_len);
            chain = .{
                .len = opts.chain,
                .copies = shots,
                .spread = spread,
                .bits_vs_lone = rate_mod.bitDiff(lone_words[0..out_len], chain_words).count,
            };
        }

        var ok = one_diffs == 0 and err <= quant.tolerance.relative;
        if (chain) |c| {
            ok = ok and c.bits_vs_lone == 0;
        }
        bad += @intFromBool(!ok);
        try printLine(w, .{
            .kernel = kernel.label,
            .step = s.step,
            .shape = shape,
            .lone_us = rates.median_ns / 1000.0,
            .gbps = rates.median_gbps,
            .chain = chain,
            .one_diffs = one_diffs,
            .err = err,
            .err_all = err_all,
            .ok = ok,
        });
    }
    return bad;
}

/// The words of each pair of a step from a step of its row alone: its input at row 0 and its
/// picks alone. The full input goes back to the input buffer at the end.
fn aloneWords(
    rate: *rate_mod.Rate,
    setup: *moe_check.Setup,
    recorder: *moe_check.GroupRecorder,
    set: vk.DescriptorSet,
    infos: []const vk.DescriptorBufferInfo,
    s: *StepData,
    no_want: []const u32,
) !void {
    const linear = setup.linear;
    const k = linear.k;
    const pw = linear.pairWidth();
    const gate_up = pw != linear.n;
    assert(s.alone.len == s.rows * used * pw);
    assert(no_want.len >= used * pw);
    const b = &setup.b;
    for (0..s.rows) |row| {
        const in_rows: u32 = if (gate_up) 1 else used;
        const first_row = if (gate_up) row else row * used;
        try rate.upload(&b.input, @ptrCast(setup.input[first_row * k ..][0 .. in_rows * k]));
        const groups: moe_check.Groups = .init(s.ids[row * used ..][0..used], linear.experts);
        try b.upload(rate, &groups);
        const one_shape = moe_check.shapeOf(linear, 1, null);
        const blank = no_want[0 .. used * pw];
        const one = try rate.check(recorder, .{one_shape}, set, infos, &b.output, blank);
        @memcpy(s.alone[row * used * pw ..][0 .. used * pw], one.words);
    }
    try rate.upload(&b.input, @ptrCast(setup.input));
}

/// The picks of the ladder step. Expert c - 1 takes the first c rows for c = 1 to 8, so its slot
/// holds c pairs. Each other pick of a row takes an expert of its own.
fn ladderIds(ids: *[chunk_rows_max * used]u32) void {
    comptime assert(used == chunk_rows_max);
    var filler: u32 = chunk_rows_max;
    for (0..chunk_rows_max) |row| {
        const picks = ids[row * used ..][0..used];
        for (picks, 0..) |*id, rank| {
            // Rank i of row r takes expert r + i while that expert keeps its ladder slot.
            if (row + rank < chunk_rows_max) {
                id.* = @intCast(row + rank);
            } else {
                id.* = filler;
                filler += 1;
            }
        }
    }
    assert(filler == chunk_rows_max + chunk_rows_max * (chunk_rows_max - 1) / 2);
}

/// The chunks of each length of a step, and its row trips with no guard and with the guard.
fn printStep(w: *std.Io.Writer, kernel: []const u8, s: *const StepData) !void {
    var lengths = [_]u32{0} ** chunk_rows_max;
    var chunks: u32 = 0;
    var pairs: u32 = 0;
    const offs = s.groups.offsets_store[0 .. s.groups.experts + 1];
    for (0..s.groups.experts) |e| {
        var count = offs[e + 1] - offs[e];
        pairs += count;
        while (count > 0) {
            const len = @min(count, chunk_rows_max);
            lengths[len - 1] += 1;
            chunks += 1;
            count -= len;
        }
    }
    assert(pairs == s.rows * used);
    try w.print("kqchunk kernel={s} step={s} rows={d} pairs={d} slots={d} chunks={d} lengths=", .{
        kernel,
        @tagName(s.step),
        s.rows,
        pairs,
        s.groups.used_store[0],
        chunks,
    });
    for (lengths, 1..) |count, len| {
        try w.print("{s}{d}:{d}", .{ if (len == 1) "" else ",", len, count });
    }
    try w.print(" row_trips_full={d} row_trips_guard={d}\n", .{ chunks * chunk_rows_max, pairs });
    try w.flush();
}

fn printLine(w: *std.Io.Writer, line: Line) !void {
    try w.print(
        "kqchunk kernel={s} form=prod step={s} k={d} n={d} rows={d} slots={d} segments={d} " ++
            "sets={d} ",
        .{
            line.kernel,
            @tagName(line.step),
            line.shape.k,
            line.shape.n,
            line.shape.rows,
            line.shape.slots(),
            line.shape.segments(),
            line.shape.sets(),
        },
    );
    if (line.chain) |c| {
        try w.print(
            "chain={d} chain_copies={d} chain_us_min={d:.1} chain_us_med={d:.1} " ++
                "chain_us_max={d:.1} chain_bits_vs_lone={d} ",
            .{
                c.len,
                c.copies,
                c.spread.min_ns / 1000.0,
                c.spread.median_ns / 1000.0,
                c.spread.max_ns / 1000.0,
                c.bits_vs_lone,
            },
        );
    } else {
        try w.print("chain_us_min=- chain_us_med=- chain_us_max=- ", .{});
    }
    try w.print(
        "lone_us={d:.1} GBps={d:.1} bits_vs_one_row={d} rel_max_vs_exact={e:.2} " ++
            "rel_max_all={e:.2} check={s}\n",
        .{
            line.lone_us,
            line.gbps,
            line.one_diffs,
            line.err,
            line.err_all,
            if (line.ok) "ok" else "BAD",
        },
    );
    try w.flush();
}
