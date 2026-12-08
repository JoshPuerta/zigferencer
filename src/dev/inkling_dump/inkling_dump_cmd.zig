//! `zigferencer-dev inkling-dump <model> --prompt TEXT`: run the Inkling-2 runner with a file
//! probe and write the checkpoints of chosen positions in the reference dump format
//! (`inkling_dump_probe.zig`). A compare script then finds the first checkpoint where the
//! two engines differ.
//!
//! Run. The command prefills the raw prompt from position 0, then feeds `-n` ids, one per step:
//! the ids of `--force-tokens`, or the argmax of the logits before each step. A prompt step takes
//! at most `--ub` rows, and it ends at each dump position. So a dump position is always the last
//! row of its step, and the probe writes that row alone.
//!
//! Steps. The runner gives each row the bits of its solo call, whatever the step shape. So
//! `--ub` changes only the step count, not one value of the dump. The default is the widest
//! prefill step, which streams each weight the fewest times. `--ub 1` is the one-row step form
//! that proves the rule on a real file.
//!
//! Bounds. A dump holds at most `positions_max` positions. One position writes every checkpoint
//! of every visit, so a long prompt never writes its whole history.

const std = @import("std");
const zigferencer = @import("zigferencer");
const Io = std.Io;
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

const context = zigferencer.cli.context;
const args = zigferencer.cli.args;
const select = zigferencer.cli.select;
const boot_resources = zigferencer.cli.boot_resources;
const registry = zigferencer.registry;
const loader = zigferencer.loader;
const vocab_mod = zigferencer.vocab;
const bpe = zigferencer.bpe;
const dtype = zigferencer.dtype;
const limits = zigferencer.limits;
const kv_budget = zigferencer.kv_budget;
const sampler = zigferencer.sampler;
const step_row = zigferencer.step_row;
const thread_policy = zigferencer.thread_policy;
const Pool = zigferencer.pool.Pool;
const StepRow = step_row.StepRow;

const filter_mod = @import("inkling_dump_filter.zig");
const probe_mod = @import("inkling_dump_probe.zig");
const logits_file = @import("../bench_model/bench_model_logits.zig");

const log = std.log.scoped(.inkling_dump);

const Runner = zigferencer.family.Of(.inkling2_loop).Cpu;

// -- constants --------------------------------------------------------------

/// The most dump positions of one run.
pub const positions_max = 64;

const io_buffer_bytes = 64 * 1024;

// -- types ------------------------------------------------------------------

/// The flags of `inkling-dump`.
const Flags = struct {
    model: ?[]const u8 = null,
    prompt: ?[]const u8 = null,
    force_tokens: ?[]const u8 = null,
    max_tokens: ?u32 = null,
    dump_dir: []const u8 = "inkling-dump",
    dump_filter: ?[]const u8 = null,
    routes_out: ?[]const u8 = null,
    tokens: []const u8 = "end",
    ub: u32 = limits.max_prefill_chunk,
    kv_dtype: dtype.KvDtype = .f32,
    threads: ?u32 = null,

    pub const positional = "model";
    pub const help: args.Help = .{
        .usage = "zigferencer-dev inkling-dump <model> --prompt TEXT [flags]",
        .about =
        \\Run an Inkling-2 file on the CPU and write the checkpoints of chosen positions
        \\in the reference dump format: DIR/data.bin and DIR/index.tsv. <model> is a
        \\registry name or a path that ends in .gguf. A name ends in -v for visit v in
        \\the forward order. embd holds every row of each step. Every other checkpoint
        \\holds the dump position of its step alone.
        \\
        ,
        .footer =
        \\examples:
        \\  zigferencer-dev inkling-dump Inkling-2-Mini-Uncensored-AD-IQ2_M \
        \\      --prompt "The capital of France is" --dump-dir p1-ours
        \\  zigferencer-dev inkling-dump Inkling-2-Mini-Uncensored-AD-IQ2_M --prompt "$P" \
        \\      --force-tokens ref.bin -n 36 --tokens end+35 --dump-filter '^(l_out|ffn_moe_topk)-'
        \\
        ,
    };
    pub const docs = .{
        .prompt = args.Doc{ .text = "raw prompt text, no chat template" },
        .force_tokens = args.Doc{
            .text = "feed the ids of the logits file FILE in place of the argmax",
            .value = "FILE",
        },
        .max_tokens = args.Doc{
            .text = "ids to feed after the prompt",
            .alias = "-n",
            .default = "all forced ids, or 0",
        },
        .dump_dir = args.Doc{
            .text = "the folder of data.bin, index.tsv, and meta.txt",
            .value = "DIR",
        },
        .dump_filter = args.Doc{
            .text = "keep the checkpoints whose name holds a match of RE.\n" ++
                "ECMAScript search syntax, a subset: . ^ $ ( ) | * + ? [ ] \\d.\n" ++
                "embd is written for every step, whatever the filter",
            .value = "RE",
            .default = "every checkpoint",
        },
        .routes_out = args.Doc{
            .text = "write the router logits and the expert ids of every visit of every row\n" ++
                "to FILE (format in inkling_dump_probe.zig). No position cap applies",
            .value = "FILE",
        },
        .tokens = args.Doc{
            .text = std.fmt.comptimePrint(
                "dump positions: P, A-B, end, end+K, comma-separated, at most {d}.\n" ++
                    "end is the last prompt position, end+K the step of fed id K-1",
                .{positions_max},
            ),
            .value = "LIST",
        },
        .ub = args.Doc{
            .text = std.fmt.comptimePrint(
                "prompt rows per step, 1..{d}. The values of the dump do not change",
                .{limits.max_prefill_chunk},
            ),
        },
        .kv_dtype = args.Doc{ .text = "the element type of the KV rows" },
        .threads = args.Doc{ .text = "pool threads", .default = "the host default" },
    };
};

/// What one dump run steps.
pub const Turn = struct {
    prompt: []const u32,
    /// Null feeds the argmax ids.
    forced: ?[]const u32,
    fed: u32,
    ub: u32,
    /// The dump positions, ascending, each below `prompt.len + fed`.
    targets: []const u32,
};

pub const Summary = struct {
    steps: u32,
    dumped: u32,
};

pub const PositionsError = error{ BadPositions, TooManyPositions, PositionPastRun };

// -- api --------------------------------------------------------------------

pub fn run(ctx: context.Context) !void {
    const io = ctx.io;
    const flags = try args.parseInto(Flags, ctx) orelse return;
    const prompt = flags.prompt orelse return args.fail(io, "--prompt is required", .{});
    if (flags.ub == 0 or flags.ub > limits.max_prefill_chunk) {
        return args.fail(io, "--ub must be in 1..{d}", .{limits.max_prefill_chunk});
    }

    const path = try modelPath(ctx, flags.model);
    var loaded = try loader.load(io, ctx.arena, path);
    defer loaded.close();
    const card = loaded.card;
    if (card.arch != .inkling2_loop) {
        return args.fail(io, "{s} is a {t} file, not an Inkling-2 file", .{ path, card.arch });
    }
    try boot_resources.checkLoaded(&loaded);

    const v = try vocab_mod.buildFromParsed(ctx.arena, loaded.parsed);
    const ids = try bpe.encodeAlloc(&v, ctx.arena, prompt, true);
    if (ids.len == 0) return args.fail(io, "the prompt encodes to zero tokens", .{});

    const forced = if (flags.force_tokens) |p|
        try readForced(io, ctx.arena, p, ids, card.vocab_size)
    else
        null;
    const fed: u32 = flags.max_tokens orelse if (forced) |f| @intCast(f.len) else 0;
    if (forced) |f| {
        if (fed > f.len) return args.fail(io, "-n {d} passes the {d} forced ids", .{ fed, f.len });
    }

    const total = ids.len + fed;
    const window = @min(card.context_length, limits.max_model_ctx);
    if (total > window) {
        return args.fail(io, "prompt {d} + fed {d} passes the {d}-token window", .{
            ids.len, fed, window,
        });
    }

    var target_buf: [positions_max]u32 = undefined;
    const prompt_len: u32 = @intCast(ids.len);
    const total_len: u32 = @intCast(total);
    const targets = parsePositions(&target_buf, flags.tokens, prompt_len, total_len) catch |err|
        return args.fail(io, "--tokens {s}: {t}", .{ flags.tokens, err });

    var filter: ?*filter_mod.Filter = null;
    if (flags.dump_filter) |pattern| {
        const f = try ctx.arena.create(filter_mod.Filter);
        f.compile(pattern) catch |err| return args.fail(io, "--dump-filter: {t}", .{err});
        filter = f;
    }

    var policy = thread_policy.Policy.forHost(io);
    if (flags.threads) |t| {
        policy.n_threads = @max(t, 1);
    }
    var pool: Pool = undefined;
    try thread_policy.initPool(&pool, io, policy);
    defer pool.deinit();

    var runner = try Runner.init(ctx.arena, &loaded, .{
        .plan = kv_budget.pinned(1, @intCast(total)),
        .max_rows = flags.ub,
        .pool = &pool,
        .policy = policy,
        .kv_dtype = flags.kv_dtype,
    });

    var files: probe_mod.DumpFiles = undefined;
    try files.create(io, ctx.arena, Io.Dir.cwd(), flags.dump_dir);
    defer files.close(io);
    var dump: probe_mod.StepDump = .init(ctx.gpa, filter, card.inkling.?.moe.experts_used);
    defer dump.deinit();
    var routes: probe_mod.RoutesFile = undefined;
    if (flags.routes_out) |route_path| {
        const moe = card.inkling.?.moe;
        try routes.create(io, ctx.arena, Io.Dir.cwd(), route_path, moe.experts, moe.experts_used);
        dump.routes = &routes;
    }
    defer if (dump.routes != null) routes.close(io);

    const fed_ids = try ctx.arena.alloc(u32, fed);
    const turn: Turn = .{
        .prompt = ids,
        .forced = forced,
        .fed = fed,
        .ub = flags.ub,
        .targets = targets,
    };
    const summary = try dumpTurn(&runner, turn, &dump, &files, fed_ids);
    try files.flush();
    if (dump.routes != null) {
        try routes.flush();
    }
    // Each step writes one `embd` tensor, so any other tensor came from a matched name.
    if (filter != null and files.event == summary.steps) {
        log.warn("--dump-filter matched no checkpoint of the dump", .{});
    }
    try writeMeta(io, ctx.arena, flags, path, turn, fed_ids, policy.n_threads);

    const w = &ctx.stdout.interface;
    try w.print(
        "inkling-dump: {d} prompt ids, {d} fed, {d} steps, {d} positions, {d} tensors, " ++
            "{d} bytes in {s}\n",
        .{ ids.len, fed, summary.steps, summary.dumped, files.event, files.offset, flags.dump_dir },
    );
    try w.flush();
}

/// Step `turn` on `runner` from position 0, and write the dump rows of `turn.targets`. The fed
/// ids land in `fed_out`.
pub fn dumpTurn(
    runner: anytype,
    turn: Turn,
    dump: *probe_mod.StepDump,
    files: *probe_mod.DumpFiles,
    fed_out: []u32,
) !Summary {
    const prompt_len: u32 = @intCast(turn.prompt.len);
    const total = prompt_len + turn.fed;
    assert(prompt_len >= 1);
    assert(fed_out.len == turn.fed);
    assert(turn.ub >= 1 and turn.ub <= limits.max_prefill_chunk);
    if (turn.forced) |f| assert(f.len >= turn.fed);
    for (turn.targets) |t| {
        assert(t < total);
    }

    const vocab = runner.card.vocab_size;
    var rows_buf: [limits.max_prefill_chunk]StepRow = undefined;
    var one: [1]u32 = undefined;
    var pick: ?u32 = null;
    var summary: Summary = .{ .steps = 0, .dumped = 0 };
    var pos: u32 = 0;
    while (pos < total) {
        // Each step takes at least one row, so the loop runs at most `total` times.
        assert(summary.steps < total);
        const end = stepEnd(pos, prompt_len, turn.ub, turn.targets);
        const tokens = if (pos < prompt_len) turn.prompt[pos..end] else blk: {
            const k = pos - prompt_len;
            one[0] = if (turn.forced) |f| f[k] else pick.?;
            fed_out[k] = one[0];
            break :blk one[0..];
        };

        const last = end - 1;
        const is_target = std.mem.indexOfScalar(u32, turn.targets, last) != null;
        // The prompt rows before the last step need no head, and the dump of a prompt row does.
        const want = is_target or end >= prompt_len;
        const rows = step_row.chunkRows(&rows_buf, tokens, pos, if (want) .last_row else .none);
        dump.begin(summary.steps, @intCast(rows.len), if (is_target) last else null);
        try runner.stepBatchProbed(rows, probe_mod.Probe{ .dump = dump });
        try dump.finish(files);
        if (want) {
            pick = sampler.greedy(runner.logits[0..vocab]);
        }

        summary.steps += 1;
        summary.dumped += @intFromBool(is_target);
        pos = end;
    }

    assert(pos == total);
    assert(summary.dumped == turn.targets.len);
    return summary;
}

/// The end (exclusive) of the step that starts at `pos`. A prompt step takes at most `ub` rows,
/// stops at the prompt end, and stops after the first target it holds. A step past the prompt
/// takes one row.
pub fn stepEnd(pos: u32, prompt_len: u32, ub: u32, targets: []const u32) u32 {
    assert(ub >= 1);
    if (pos >= prompt_len) return pos + 1;

    var end = @min(pos + ub, prompt_len);
    // The targets ascend, so the first one in the step is the lowest.
    for (targets) |t| {
        if (t >= pos and t < end) {
            end = t + 1;
            break;
        }
    }

    assert(end > pos);
    assert(end - pos <= ub);
    return end;
}

/// Parse a position list into `out`, ascending and without repeats. `end` is the last prompt
/// position. Every position must lie below `total`, the positions that the run steps.
pub fn parsePositions(
    out: *[positions_max]u32,
    text: []const u8,
    prompt_len: u32,
    total: u32,
) PositionsError![]const u32 {
    assert(prompt_len >= 1);
    assert(total >= prompt_len);

    var n: usize = 0;
    var items = std.mem.splitScalar(u8, text, ',');
    while (items.next()) |raw| {
        const item = std.mem.trim(u8, raw, " ");
        if (item.len == 0) return error.BadPositions;

        var lo: u32 = undefined;
        var hi: u32 = undefined;
        if (std.mem.indexOfScalar(u8, item, '-')) |dash| {
            lo = try position(item[0..dash], prompt_len);
            hi = try position(item[dash + 1 ..], prompt_len);
            if (hi < lo) return error.BadPositions;
        } else {
            lo = try position(item, prompt_len);
            hi = lo;
        }
        if (hi >= total) return error.PositionPastRun;

        var p = lo;
        while (p <= hi) : (p += 1) {
            if (n == positions_max) return error.TooManyPositions;
            out[n] = p;
            n += 1;
        }
    }

    const list = out[0..n];
    std.mem.sort(u32, list, {}, std.sort.asc(u32));
    var unique: usize = 0;
    for (list) |p| {
        if (unique > 0 and list[unique - 1] == p) continue;
        list[unique] = p;
        unique += 1;
    }

    assert(unique >= 1);
    return list[0..unique];
}

// -- helpers ----------------------------------------------------------------

/// One position: a number, `end`, or `end+K`.
fn position(item: []const u8, prompt_len: u32) PositionsError!u32 {
    const last = prompt_len - 1;
    if (std.mem.eql(u8, item, "end")) return last;
    if (std.mem.startsWith(u8, item, "end+")) {
        const k = std.fmt.parseInt(u32, item[4..], 10) catch return error.BadPositions;
        return std.math.add(u32, last, k) catch error.PositionPastRun;
    }

    return std.fmt.parseInt(u32, item, 10) catch error.BadPositions;
}

/// The file of `name`: a path that ends in `.gguf`, or the file of a registry name.
fn modelPath(ctx: context.Context, name: ?[]const u8) ![]const u8 {
    if (name) |n| {
        if (std.mem.endsWith(u8, n, ".gguf")) return n;
    }

    const model = try select.model(ctx, name);
    return registry.resolveLoadPath(ctx.arena, ctx.io, ctx.models_root, model.*);
}

/// The fed ids of a logits file. The file must hold the run of these prompt ids.
fn readForced(
    io: Io,
    arena: Allocator,
    path: []const u8,
    prompt: []const u32,
    vocab: u32,
) ![]const u32 {
    const buffer = try arena.alloc(u8, io_buffer_bytes);
    var reader = logits_file.Reader.open(io, path, buffer) catch |err|
        return args.fail(io, "--force-tokens {s}: {t}", .{ path, err });
    defer reader.close(io);

    const h = reader.header;
    if (h.vocab != vocab) {
        return args.fail(io, "--force-tokens: vocab {d}, the model has {d}", .{ h.vocab, vocab });
    }
    if (h.prompt_len != prompt.len or h.prompt_hash != logits_file.promptHash(prompt)) {
        return args.fail(io, "--force-tokens: the file holds another prompt", .{});
    }

    // The last entry feeds no id.
    const ids = try arena.alloc(u32, reader.entries - 1);
    for (ids, 0..) |*id, i| {
        id.* = try reader.fedId(i);
    }

    return ids;
}

fn writeMeta(
    io: Io,
    arena: Allocator,
    flags: Flags,
    path: []const u8,
    turn: Turn,
    fed_ids: []const u32,
    threads: u32,
) !void {
    const meta_path = try std.fs.path.join(arena, &.{ flags.dump_dir, "meta.txt" });
    const file = try Io.Dir.cwd().createFile(io, meta_path, .{});
    defer file.close(io);
    var buffer: [4096]u8 = undefined;
    var fw = file.writer(io, &buffer);
    const w = &fw.interface;

    try w.print("model\t{s}\nprompt_tokens\t{d}\nfed\t{d}\n", .{ path, turn.prompt.len, turn.fed });
    try w.print("ub\t{d}\nkv_dtype\t{t}\nthreads\t{d}\n", .{ turn.ub, flags.kv_dtype, threads });
    try w.print("filter\t{s}\n", .{flags.dump_filter orelse ""});
    try idLine(w, "positions", turn.targets);
    try idLine(w, "prompt_ids", turn.prompt);
    try idLine(w, "fed_ids", fed_ids);
    try w.flush();
}

fn idLine(w: *Io.Writer, label: []const u8, ids: []const u32) Io.Writer.Error!void {
    try w.print("{s}\t", .{label});
    for (ids, 0..) |id, i| {
        try w.print("{s}{d}", .{ if (i == 0) "" else " ", id });
    }

    try w.writeAll("\n");
}

// -- tests ------------------------------------------------------------------

const testing = std.testing;
const test_gguf = zigferencer.test_gguf;

test "stepEnd: the steps cover each position once, and each target ends its step" {
    var prng: std.Random.DefaultPrng = .init(0x1d_d0_5e);
    const rand = prng.random();
    var round: u32 = 0;
    while (round < 500) : (round += 1) {
        const prompt_len = rand.intRangeAtMost(u32, 1, 600);
        const fed = rand.uintAtMost(u32, 5);
        const ub = rand.intRangeAtMost(u32, 1, limits.max_prefill_chunk);
        var buf: [positions_max]u32 = undefined;
        var n: usize = 0;
        var p = rand.uintAtMost(u32, 3);
        while (p < prompt_len + fed and n < 6) : (p += 1 + rand.uintAtMost(u32, 300)) {
            buf[n] = p;
            n += 1;
        }
        const targets = buf[0..n];

        var pos: u32 = 0;
        var ends_at_target: usize = 0;
        while (pos < prompt_len + fed) {
            const end = stepEnd(pos, prompt_len, ub, targets);
            try testing.expect(end > pos);
            try testing.expect(end - pos <= ub);
            // A step never holds rows on both sides of the prompt end.
            try testing.expect(end <= prompt_len or pos >= prompt_len);
            for (targets) |t| {
                if (t >= pos and t < end) {
                    try testing.expectEqual(end - 1, t);
                }
            }
            if (std.mem.indexOfScalar(u32, targets, end - 1) != null) {
                ends_at_target += 1;
            }
            pos = end;
        }
        try testing.expectEqual(prompt_len + fed, pos);
        try testing.expectEqual(targets.len, ends_at_target);
    }
}

test "parsePositions: forms, order, repeats, and refusals" {
    var buf: [positions_max]u32 = undefined;
    try testing.expectEqualSlices(u32, &.{4}, try parsePositions(&buf, "end", 5, 5));
    try testing.expectEqualSlices(u32, &.{ 0, 1, 2, 4, 6 }, try parsePositions(
        &buf,
        "end+2, 0-2,end,1",
        5,
        8,
    ));
    try testing.expectError(error.PositionPastRun, parsePositions(&buf, "end+1", 5, 5));
    try testing.expectError(error.PositionPastRun, parsePositions(&buf, "9", 5, 7));
    try testing.expectError(error.BadPositions, parsePositions(&buf, "3-1", 5, 5));
    try testing.expectError(error.BadPositions, parsePositions(&buf, "1,,2", 5, 5));
    try testing.expectError(error.BadPositions, parsePositions(&buf, "x", 5, 5));
    try testing.expectError(error.TooManyPositions, parsePositions(&buf, "0-64", 100, 100));
    try testing.expectEqual(@as(usize, 64), (try parsePositions(&buf, "0-63", 100, 100)).len);
}

/// The index lines of a dump without the embd lines, with the graph and offset columns cut, and
/// the values of each line after it. Two dumps of one sequence then compare as text.
fn dumpRecord(arena: Allocator, dir: Io.Dir) ![]const u8 {
    const index = try dir.readFileAlloc(testing.io, "dump/index.tsv", arena, .limited(1 << 22));
    const data = try dir.readFileAlloc(testing.io, "dump/data.bin", arena, .limited(1 << 26));
    var out: std.ArrayList(u8) = .empty;
    var lines = std.mem.splitScalar(u8, index, '\n');
    _ = lines.next();
    while (lines.next()) |line| {
        if (line.len == 0) continue;
        var cols: [10][]const u8 = undefined;
        var it = std.mem.splitScalar(u8, line, '\t');
        for (&cols) |*c| {
            c.* = it.next().?;
        }
        if (std.mem.eql(u8, cols[2], "embd")) continue;

        const offset = try std.fmt.parseInt(usize, cols[9], 10);
        const count = try std.fmt.parseInt(usize, cols[5], 10);
        try out.print(arena, "{s} {s} {s}:", .{ cols[2], cols[4], cols[5] });
        for (data[offset..][0 .. 4 * count]) |b| {
            try out.print(arena, "{x:0>2}", .{b});
        }
        try out.append(arena, '\n');
    }

    return out.items;
}

/// The tiny Inkling file as a loaded model. The runner reads no map, so the value holds none.
fn tinyLoaded(arena: Allocator) !loader.Loaded {
    const built = try test_gguf.buildInkling(arena);
    const name = "inkling.gguf";
    const parsed = try zigferencer.parser.parse(arena, built.bytes);
    const card = try loader.cardFromParsed(parsed, name, .debug);
    const refs = try loader.bindTensors(arena, parsed, built.bytes, name, .debug);
    return .{ .map = undefined, .parsed = parsed, .card = card, .tensors = refs };
}

/// Dump `turn` on the tiny file and return its record. Every CPU backend reads every weight type
/// of the file, so a refusal here fails the test.
fn recordOf(arena: Allocator, loaded: *const loader.Loaded, turn: Turn, fed: []u32) ![]const u8 {
    const total: u32 = @intCast(turn.prompt.len + turn.fed);
    var pool: Pool = undefined;
    try pool.init(testing.io, 2, 0);
    defer pool.deinit();
    var runner = try Runner.init(arena, loaded, .{
        .plan = kv_budget.pinned(1, total),
        .max_rows = turn.ub,
        .pool = &pool,
        .policy = .{ .n_threads = 2, .min_parallel_flops = 0 },
        .kv_dtype = .f32,
    });

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var files: probe_mod.DumpFiles = undefined;
    try files.create(testing.io, arena, tmp.dir, "dump");
    const ranks = loaded.card.inkling.?.moe.experts_used;
    var dump: probe_mod.StepDump = .init(testing.allocator, null, ranks);
    defer dump.deinit();
    const summary = try dumpTurn(&runner, turn, &dump, &files, fed);
    try files.flush();
    files.close(testing.io);
    try testing.expectEqual(@as(u32, @intCast(turn.targets.len)), summary.dumped);
    return dumpRecord(arena, tmp.dir);
}

test "dumpTurn: one-row steps and wide steps dump the same bits on the tiny file" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const loaded = try tinyLoaded(arena);
    const card = loaded.card;

    const prompt = [_]u32{ 1, 4, 2, 7, 0, 3, 5, 6, 2, 1, 4 };
    const forced = [_]u32{ 3, 6, 0 };
    const total: u32 = prompt.len + forced.len;
    const targets = [_]u32{ 4, prompt.len - 1, total - 1 };
    var records: [2][]const u8 = undefined;
    for ([_]u32{ 8, 1 }, &records) |ub, *record| {
        var fed: [forced.len]u32 = undefined;
        const turn: Turn = .{
            .prompt = &prompt,
            .forced = &forced,
            .fed = forced.len,
            .ub = ub,
            .targets = &targets,
        };
        record.* = try recordOf(arena, &loaded, turn, &fed);
        try testing.expectEqualSlices(u32, &forced, &fed);
    }

    try testing.expectEqualStrings(records[0], records[1]);
    // Each dump position holds the l_out of every visit and the head output.
    const visits = runner_visits: {
        var n: usize = 0;
        var it = std.mem.splitScalar(u8, records[0], '\n');
        while (it.next()) |line| {
            n += @intFromBool(std.mem.startsWith(u8, line, "l_out-"));
        }
        break :runner_visits n;
    };
    const k = card.inkling.?.loop;
    const visit_count = card.n_layers + (k.laps - 1) * (k.stop - k.start);
    try testing.expectEqual(targets.len * visit_count, visits);
    try testing.expect(std.mem.count(u8, records[0], "result_output ") == targets.len);
}

test "dumpTurn: the argmax path feeds its own picks, and a forced run of them dumps the same" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const loaded = try tinyLoaded(arena);

    const prompt = [_]u32{ 1, 4, 2, 7, 0, 3 };
    const fed_n = 3;
    const targets = [_]u32{ prompt.len - 1, prompt.len + fed_n - 1 };
    var argmax_fed: [fed_n]u32 = undefined;
    const argmax_turn: Turn = .{
        .prompt = &prompt,
        .forced = null,
        .fed = fed_n,
        .ub = 4,
        .targets = &targets,
    };
    const argmax_record = try recordOf(arena, &loaded, argmax_turn, &argmax_fed);
    for (argmax_fed) |id| {
        try testing.expect(id < loaded.card.vocab_size);
    }

    var forced_fed: [fed_n]u32 = undefined;
    var forced_turn = argmax_turn;
    forced_turn.forced = &argmax_fed;
    const forced_record = try recordOf(arena, &loaded, forced_turn, &forced_fed);
    try testing.expectEqualSlices(u32, &argmax_fed, &forced_fed);
    try testing.expectEqualStrings(argmax_record, forced_record);
}

test "dumpTurn: the routes file holds one record per row and visit, and matches the dump ids" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const loaded = try tinyLoaded(arena);
    const card = loaded.card;
    const moe = card.inkling.?.moe;

    const prompt = [_]u32{ 1, 4, 2, 7, 0, 3, 5 };
    const forced = [_]u32{ 3, 6 };
    const total: u32 = prompt.len + forced.len;
    const targets = [_]u32{total - 1};
    var fed: [forced.len]u32 = undefined;
    const turn: Turn = .{
        .prompt = &prompt,
        .forced = &forced,
        .fed = forced.len,
        .ub = 4,
        .targets = &targets,
    };

    var pool: Pool = undefined;
    try pool.init(testing.io, 2, 0);
    defer pool.deinit();
    var runner = try Runner.init(arena, &loaded, .{
        .plan = kv_budget.pinned(1, total),
        .max_rows = turn.ub,
        .pool = &pool,
        .policy = .{ .n_threads = 2, .min_parallel_flops = 0 },
        .kv_dtype = .f32,
    });
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var files: probe_mod.DumpFiles = undefined;
    try files.create(testing.io, arena, tmp.dir, "dump");
    var routes: probe_mod.RoutesFile = undefined;
    try routes.create(testing.io, arena, tmp.dir, "routes.bin", moe.experts, moe.experts_used);
    var dump: probe_mod.StepDump = .init(testing.allocator, null, moe.experts_used);
    defer dump.deinit();
    dump.routes = &routes;
    _ = try dumpTurn(&runner, turn, &dump, &files, &fed);
    try files.flush();
    try routes.flush();
    files.close(testing.io);
    routes.close(testing.io);

    const k = card.inkling.?.loop;
    const visit_count: u64 = card.n_layers + (k.laps - 1) * (k.stop - k.start);
    try testing.expectEqual(@as(u64, total) * visit_count, routes.records);

    // The last row of the run is the dump row: its records match the ids of the dump.
    const bytes = try tmp.dir.readFileAlloc(testing.io, "routes.bin", arena, .limited(1 << 22));
    const head_len = std.mem.indexOfScalar(u8, bytes, '\n').? + 1;
    const rec: usize = @intCast(probe_mod.RoutesFile.recordBytes(moe.experts, moe.experts_used));
    try testing.expectEqual(head_len + rec * routes.records, bytes.len);
    const dumped = try dumpRecord(arena, tmp.dir);
    var seen: u32 = 0;
    var off = head_len;
    while (off < bytes.len) : (off += rec) {
        const pos = std.mem.readInt(u32, bytes[off..][0..4], .little);
        const visit = std.mem.readInt(u32, bytes[off + 4 ..][0..4], .little);
        try testing.expect(visit < visit_count);
        if (pos != total - 1) continue;

        const ids_at = off + 8 + 4 * @as(usize, moe.experts);
        var want: std.ArrayList(u8) = .empty;
        try want.print(arena, "ffn_moe_topk-{d} i32 {d}:", .{ visit, moe.experts_used });
        for (bytes[ids_at..][0 .. 4 * moe.experts_used]) |b| {
            try want.print(arena, "{x:0>2}", .{b});
        }
        try testing.expect(std.mem.indexOf(u8, dumped, want.items) != null);
        seen += 1;
    }
    try testing.expectEqual(@as(u32, @intCast(visit_count)), seen);
}
