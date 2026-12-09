//! `zigferencer-dev dump <model> --prompt TEXT`: run the CPU runner of the architecture of the
//! file with a file probe, and write the checkpoints of chosen positions to the dump files
//! `DIR/data.bin` and `DIR/index.tsv` (`dump_probe.zig`). A compare script then finds the first
//! checkpoint where two dumps differ.
//!
//! Runner. The command takes the CPU runner of the entry `family.Of(arch)`, through the probe
//! entry of the runner surface (`hasProbeEntry`). It refuses an architecture whose runner has no
//! probe entry. The checkpoint names are the tags of the `Checkpoint` enum of that runner.
//!
//! Run. The command prefills the raw prompt from position 0, then feeds `-n` ids, one per step:
//! the ids of `--force-tokens`, or the argmax of the logits before each step. A prompt step takes
//! at most `--prefill-chunk` rows, and it ends at each dump position. So a dump position is always
//! the last row of its step, and the probe writes that row alone.
//!
//! Steps. The runner gives each row the bits of its solo call, whatever the step shape. So
//! `--prefill-chunk` changes only the step count, not one value of the dump. The default is the
//! widest prefill step, which streams each weight the fewest times. `--prefill-chunk 1` is the
//! one-row step form that proves the rule on a real file.
//!
//! Backends. `--backend cpu` runs the CPU runner. `--backend gpu` runs the fused GPU runner of an
//! Inkling-2 or a Qwen4 file through the same probe and the same dump format, and only a fused
//! build takes it. The Inkling-2 GPU runner keeps no buffer for `gpu_missing`, so its dump lacks
//! those checkpoints, and its `meta.txt` lists them on the `missing` line. A GPU dump takes at
//! most `prefill_rows_max` rows of its runner per prompt step.
//!
//! Frames. A GPU runner that states its expert frames boots through the placement of the boot, as
//! `bench-model` does: `--expert-frames` plans the frames, and the run refuses a file that does
//! not fit with the line of the boot.
//!
//! Bounds. A dump holds at most `positions_max` positions. One position writes every checkpoint
//! of every visit, so a long prompt never writes its whole history.
//!
//! Selection. `--checkpoints` and `--visits` select a set of checkpoints times a set of visits. A
//! visit is a visit of the loop of a looped runner, or a layer of a layer runner. A visit past the
//! visits of the file is a usage error, so a selection never drops a visit silently.

const std = @import("std");
const build_options = @import("build_options");
const zigferencer = @import("zigferencer");
const Io = std.Io;
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

const context = zigferencer.cli.context;
const args = zigferencer.cli.args;
const select = zigferencer.cli.select;
const boot_resources = zigferencer.cli.boot_resources;
const boot_lines = zigferencer.cli.boot_lines;
const resolve_mod = zigferencer.resolve;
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
const family = zigferencer.family;
const runner_surface = zigferencer.runner_surface;
const Pool = zigferencer.pool.Pool;
const StepRow = step_row.StepRow;

const dump_probe = @import("dump_probe.zig");
const logits_file = @import("../bench_model/bench_model_logits.zig");
const frames_flags = @import("../expert_frames_flags.zig");

const log = std.log.scoped(.dump);

const GpuRunner = family.Of(.inkling2_loop).Fused;
const fused_build = build_options.use_vulkan_fused_ops;

// -- constants --------------------------------------------------------------

/// The most dump positions of one run.
pub const positions_max = 64;

const io_buffer_bytes = 64 * 1024;

/// The checkpoint names of each architecture with a probe entry, in lines of at most
/// `help_names_width` bytes, for `--help`.
const checkpoint_names_help: []const u8 = archNamesText();

/// A line of this width fits between the text column of `--help` and its right margin.
const help_names_width = 64;

// -- types ------------------------------------------------------------------

/// The flags of `dump`.
const Flags = struct {
    model: ?[]const u8 = null,
    prompt: ?[]const u8 = null,
    force_tokens: ?[]const u8 = null,
    max_tokens: ?u32 = null,
    dump_dir: []const u8 = "dump",
    checkpoints: ?[]const u8 = null,
    visits: ?[]const u8 = null,
    routes_out: ?[]const u8 = null,
    tokens: []const u8 = "end",
    backend: Backend = .cpu,
    prefill_chunk: u32 = limits.max_prefill_chunk,
    kv_dtype: dtype.KvDtype = .f32,
    threads: ?u32 = null,
    /// The expert frames of the GPU runner. The default keeps every expert on the device.
    frames: frames_flags.Flags = .{},

    pub const positional = "model";
    pub const help: args.Help = .{
        .usage = "zigferencer-dev dump <model> --prompt TEXT [flags]",
        .about =
        \\Run a file on the CPU runner of its architecture and write the checkpoints of
        \\chosen positions to the dump files DIR/data.bin and DIR/index.tsv. <model> is a
        \\registry name or a path that ends in .gguf. A name ends in -v for visit v in
        \\the forward order: a loop visit, or the layer index of a layer runner. embed
        \\holds every row of each step. Every other checkpoint holds the dump position of
        \\its step alone.
        \\
        ,
        .footer =
        \\examples:
        \\  zigferencer-dev dump Qwen3.5-2B-Q8_0 --prompt "The capital of France is" \
        \\      -n 2 --dump-dir p1-ours
        \\  zigferencer-dev dump Inkling-2-Mini-Uncensored-AD-IQ2_M --prompt "$P" \
        \\      --force-tokens ref.bin -n 36 --tokens end+35 \
        \\      --checkpoints ffn_residual,ffn_expert_ids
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
        .checkpoints = args.Doc{
            .text = "keep these checkpoints, comma-separated, or none. The names of each\n" ++
                "architecture:\n" ++ checkpoint_names_help ++ "\n" ++
                "embed is written for every step, whatever the selection",
            .value = "LIST",
            .default = "every checkpoint",
        },
        .visits = args.Doc{
            .text = "keep these visits, comma-separated. A checkpoint outside the visits\n" ++
                "(embed, embed_norm, final_norm, logits) takes no visit",
            .value = "LIST",
            .default = "every visit",
        },
        .routes_out = args.Doc{
            .text = "write the router logits and the expert ids of every visit of every row\n" ++
                "to FILE (format in dump_probe.zig). No position cap applies. Only an\n" ++
                "architecture with experts takes it",
            .value = "FILE",
        },
        .backend = args.Doc{
            .text = "cpu runs the CPU runner. gpu runs the fused GPU runner of an Inkling-2 or\n" ++
                "a Qwen4 file on a fused build. A gpu dump lacks the checkpoints that\n" ++
                "meta.txt lists on its missing line",
        },
        .tokens = args.Doc{
            .text = std.fmt.comptimePrint(
                "dump positions: P, A-B, end, end+K, comma-separated, at most {d}.\n" ++
                    "end is the last prompt position, end+K the step of fed id K-1",
                .{positions_max},
            ),
            .value = "LIST",
        },
        .prefill_chunk = args.Doc{
            .text = std.fmt.comptimePrint(
                "prompt rows per step, 1..{d}. The values of the dump do not change",
                .{limits.max_prefill_chunk},
            ),
        },
        .kv_dtype = args.Doc{ .text = "the element type of the KV rows" },
        .threads = args.Doc{ .text = "pool threads", .default = "the host default" },
    };
};

/// The runner that a dump run steps.
pub const Backend = enum { cpu, gpu };

/// What one dump run steps.
pub const Turn = struct {
    prompt: []const u32,
    /// Null feeds the argmax ids.
    forced: ?[]const u32,
    fed: u32,
    prefill_chunk: u32,
    /// The dump positions, ascending, each below `prompt.len + fed`.
    targets: []const u32,
};

/// The run values that `meta.txt` records beside the flags.
const Meta = struct {
    path: []const u8,
    turn: Turn,
    fed_ids: []const u32,
    threads: u32,
};

/// The file of a model, its load rule, and the registry values that a device placement reads.
const ModelPath = struct { path: []const u8, prefault: bool, entry: resolve_mod.Entry };

pub const Summary = struct {
    steps: u32,
    dumped: u32,
};

pub const PositionsError = error{ BadPositions, TooManyPositions, PositionPastRun };

pub const CheckpointsError = error{ BadCheckpoints, UnknownCheckpoint };

pub const VisitsError = error{ BadVisits, VisitPastLimit };

// -- api --------------------------------------------------------------------

pub fn run(ctx: context.Context) !void {
    const io = ctx.io;
    const flags = try args.parseInto(Flags, ctx) orelse return;
    const prompt = flags.prompt orelse return args.fail(io, "--prompt is required", .{});
    if (flags.prefill_chunk == 0 or flags.prefill_chunk > limits.max_prefill_chunk) {
        return args.fail(io, "--prefill-chunk must be in 1..{d}", .{limits.max_prefill_chunk});
    }
    if (flags.backend == .gpu and !fused_build) {
        return args.fail(io, "--backend gpu needs a build with -Dops-backend=vulkan_fused", .{});
    }
    if (try frames_flags.budgetOf(io, flags.frames) != null and flags.backend != .gpu) {
        return args.fail(io, "the expert frames need --backend gpu", .{});
    }

    const visits = try visitsOf(io, flags);

    const model = try modelPath(ctx, flags.model);
    const path = model.path;
    var loaded = try loader.loadWith(io, ctx.arena, path, .{ .prefault = model.prefault });
    defer loaded.close();
    try boot_resources.checkLoaded(&loaded);

    switch (loaded.card.arch) {
        inline else => |arch| {
            const Runner = family.Of(arch).Cpu;
            if (comptime Runner == void or !runner_surface.hasProbeEntry(Runner)) {
                const fmt = "the CPU runner of the architecture {t} has no probe entry, " ++
                    "so dump cannot run {s}";
                return args.fail(io, fmt, .{ arch, path });
            } else {
                return runArch(arch, ctx, flags, prompt, model, &loaded, visits);
            }
        },
    }
}

/// Step `turn` on `runner` from position 0, and write the dump rows of `turn.targets`. The fed
/// ids land in `fed_out`. `D` is the `Dump` of the checkpoints of `runner`.
pub fn dumpTurn(
    comptime D: type,
    runner: anytype,
    turn: Turn,
    dump: *D.StepDump,
    files: *dump_probe.DumpFiles,
    fed_out: []u32,
) !Summary {
    const prompt_len: u32 = @intCast(turn.prompt.len);
    const total = prompt_len + turn.fed;
    assert(prompt_len >= 1);
    assert(fed_out.len == turn.fed);
    assert(turn.prefill_chunk >= 1 and turn.prefill_chunk <= limits.max_prefill_chunk);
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
        const end = stepEnd(pos, prompt_len, turn.prefill_chunk, turn.targets);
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
        try runner.stepBatchProbed(rows, D.Probe{ .dump = dump });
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

/// The end (exclusive) of the step that starts at `pos`. A prompt step takes at most
/// `prefill_chunk` rows, stops at the prompt end, and stops after the first target it holds. A
/// step past the prompt takes one row.
pub fn stepEnd(pos: u32, prompt_len: u32, prefill_chunk: u32, targets: []const u32) u32 {
    assert(prefill_chunk >= 1);
    if (pos >= prompt_len) return pos + 1;

    var end = @min(pos + prefill_chunk, prompt_len);
    // The targets ascend, so the first one in the step is the lowest.
    for (targets) |t| {
        if (t >= pos and t < end) {
            end = t + 1;
            break;
        }
    }

    assert(end > pos);
    assert(end - pos <= prefill_chunk);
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

/// Parse a list of the dump names of `Checkpoint`, or `none` for the empty set. `bad` takes the
/// first unknown name.
pub fn parseCheckpoints(
    comptime Checkpoint: type,
    text: []const u8,
    bad: *[]const u8,
) CheckpointsError!std.EnumSet(Checkpoint) {
    if (std.mem.eql(u8, std.mem.trim(u8, text, " "), "none")) return .initEmpty();

    var set: std.EnumSet(Checkpoint) = .initEmpty();
    var items = std.mem.splitScalar(u8, text, ',');
    while (items.next()) |raw| {
        const item = std.mem.trim(u8, raw, " ");
        if (item.len == 0) return error.BadCheckpoints;
        if (std.mem.eql(u8, item, "none")) return error.BadCheckpoints;
        set.insert(std.meta.stringToEnum(Checkpoint, item) orelse {
            bad.* = item;
            return error.UnknownCheckpoint;
        });
    }

    assert(set.count() >= 1);
    return set;
}

/// Parse a list of visit numbers. Each number must lie below `limits.max_layer_visits`.
pub fn parseVisits(text: []const u8) VisitsError!dump_probe.VisitSet {
    var set: dump_probe.VisitSet = .initEmpty();
    var items = std.mem.splitScalar(u8, text, ',');
    while (items.next()) |raw| {
        const item = std.mem.trim(u8, raw, " ");
        if (item.len == 0) return error.BadVisits;
        // `parseInt` takes a sign, and an overflow then means a big number alone.
        if (std.mem.indexOfNone(u8, item, "0123456789") != null) return error.BadVisits;
        const v = std.fmt.parseInt(u32, item, 10) catch |err| switch (err) {
            error.Overflow => return error.VisitPastLimit,
            error.InvalidCharacter => unreachable,
        };
        if (v >= limits.max_layer_visits) return error.VisitPastLimit;
        set.set(v);
    }

    assert(set.count() >= 1);
    return set;
}

/// The visits of one token on the runner of `card`: the loop visits of a looped card, else one
/// visit per layer.
pub fn visitCount(card: *const loader.ModelCard) u32 {
    const count = if (card.inkling) |k| k.loop.visits(card.n_layers) else card.n_layers;
    assert(count >= 1);
    assert(count <= limits.max_layer_visits);
    return count;
}

// -- helpers ----------------------------------------------------------------

/// The run of a file of `arch`, whose CPU runner has the probe entry.
fn runArch(
    comptime arch: loader.Arch,
    ctx: context.Context,
    flags: Flags,
    prompt: []const u8,
    model: ModelPath,
    loaded: *const loader.Loaded,
    visits: ?dump_probe.VisitSet,
) !void {
    const io = ctx.io;
    const card = &loaded.card;
    const path = model.path;
    const Runner = family.Of(arch).Cpu;
    const D = dump_probe.Dump(Runner.Checkpoint);
    if (flags.backend == .gpu and !comptime hasGpuDump(arch)) {
        const fmt = "--backend gpu runs the GPU runner of an Inkling-2 or a Qwen4 file, and " ++
            "{s} is a {t} file";
        return args.fail(io, fmt, .{ path, arch });
    }
    if (flags.routes_out != null and !D.has_routes) {
        return args.fail(io, "--routes-out: the architecture {t} has no expert routes", .{arch});
    }

    var selection: D.Selection = .all;
    if (flags.checkpoints) |text| {
        selection.checkpoints = try checkpointsOf(Runner.Checkpoint, io, arch, text);
    }
    const visit_count = visitCount(card);
    if (visits) |set| {
        selection.visits = set;
        if (firstVisitFrom(set, visit_count)) |visit| {
            return args.fail(io, "--visits: visit {d} is past the {d} visits of {s} (0..{d})", .{
                visit, visit_count, path, visit_count - 1,
            });
        }
    }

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

    const turn: Turn = .{
        .prompt = ids,
        .forced = forced,
        .fed = fed,
        .prefill_chunk = flags.prefill_chunk,
        .targets = targets,
    };
    if (comptime hasGpuDump(arch)) {
        if (flags.backend == .gpu) {
            return runGpu(arch, D, ctx, flags, model, loaded, selection, turn);
        }
    }

    assert(flags.backend == .cpu);
    return runCpu(Runner, D, ctx, flags, path, loaded, selection, turn);
}

fn runCpu(
    comptime Runner: type,
    comptime D: type,
    ctx: context.Context,
    flags: Flags,
    path: []const u8,
    loaded: *const loader.Loaded,
    selection: D.Selection,
    turn: Turn,
) !void {
    const io = ctx.io;
    var policy = thread_policy.Policy.forHost(io);
    if (flags.threads) |t| {
        policy.n_threads = @max(t, 1);
    }
    var pool: Pool = undefined;
    try thread_policy.initPool(&pool, io, policy);
    defer pool.deinit();

    const total: u32 = @intCast(turn.prompt.len + turn.fed);
    var runner = try Runner.init(ctx.arena, loaded, .{
        .plan = kv_budget.pinned(1, total),
        .max_rows = turn.prefill_chunk,
        .pool = &pool,
        .policy = policy,
        .kv_dtype = flags.kv_dtype,
    });
    try dumpRun(D, ctx, flags, path, loaded, selection, turn, &runner, policy.n_threads);
}

fn runGpu(
    comptime arch: loader.Arch,
    comptime D: type,
    ctx: context.Context,
    flags: Flags,
    model: ModelPath,
    loaded: *const loader.Loaded,
    selection: D.Selection,
    turn_in: Turn,
) !void {
    // `run` refuses the flag in a build without the fused runner, before the model loads.
    if (comptime !fused_build) {
        unreachable;
    } else {
        const Fused = family.Of(arch).Fused;
        var turn = turn_in;
        if (turn.prefill_chunk > Fused.prefill_rows_max) {
            log.info("--prefill-chunk {d} is past the GPU step of {d} rows: the run takes {d}", .{
                turn.prefill_chunk, Fused.prefill_rows_max, Fused.prefill_rows_max,
            });
            turn.prefill_chunk = Fused.prefill_rows_max;
        }

        const ctxp = try boot_resources.openDevice(ctx);
        defer ctxp.deinit();
        const total: u32 = @intCast(turn.prompt.len + turn.fed);
        const budget = try frames_flags.budgetOf(ctx.io, flags.frames);
        const placed = try gpuPlace(Fused, ctx, flags, model.entry, loaded, ctxp, budget, total);
        const runner = try Fused.initOptions(ctx.gpa, ctxp, loaded, .{
            .plan = placed.plan,
            .kv_dtype = flags.kv_dtype,
            .max_rows = turn.prefill_chunk,
            .frames = placed.frames,
        });
        defer runner.deinit();
        boot_resources.logFramesFill(runner);
        try dumpRun(D, ctx, flags, model.path, loaded, selection, turn, runner, 0);
        if (placed.frames != null) {
            var buf: [256]u8 = undefined;
            var fw: Io.File.Writer = .initStreaming(.stdout(), ctx.io, &buf);
            try runner.printFrames(&fw.interface);
            try fw.interface.flush();
        }
    }
}

/// The plan and the expert frames of the GPU runner `Fused` for one slot of `window` rows. A
/// runner with frame needs takes the placement of the boot with its preflight. Any other runner
/// takes the plan of the planner, and a count of the flag.
fn gpuPlace(
    comptime Fused: type,
    ctx: context.Context,
    flags: Flags,
    entry: resolve_mod.Entry,
    loaded: *const loader.Loaded,
    ctxp: anytype,
    budget: ?frames_flags.Budget,
    window: u32,
) !struct { plan: kv_budget.KvPlan, frames: ?boot_resources.FramesOptionOf(Fused) } {
    const io = ctx.io;
    if (comptime !boot_resources.hasFrameNeeds(Fused)) {
        return .{
            .plan = try gpuPlan(Fused, io, loaded, ctxp, flags.kv_dtype, window),
            .frames = try frames_flags.runnerOption(Fused, io, null, budget),
        };
    }

    const input: resolve_mod.Input = .{
        .engine = .{ .kv_dtype = flags.kv_dtype, .max_seq = window },
        .expert_frames = frames_flags.inputFlag(budget),
    };
    const boot = try boot_resources.resolveLoaded(ctx, .bench, input, entry, loaded);
    const f = try boot_resources.fusedOn(io, &boot.device_input, ctxp);
    _ = try boot_lines.logFused(io, entry.pub_name, f, true, false, flags.kv_dtype);
    if (f.plan.window < window) {
        return args.fail(io, "the device budget holds {d} positions, the run needs {d}", .{
            f.plan.window, window,
        });
    }

    const frames = try frames_flags.runnerOption(Fused, io, f.frames, budget);
    return .{ .plan = f.plan, .frames = frames };
}

/// Open the files, step `turn` on `runner`, and write the meta file and the summary line.
fn dumpRun(
    comptime D: type,
    ctx: context.Context,
    flags: Flags,
    path: []const u8,
    loaded: *const loader.Loaded,
    selection: D.Selection,
    turn: Turn,
    runner: anytype,
    threads: u32,
) !void {
    const io = ctx.io;
    const card = &loaded.card;
    var files: dump_probe.DumpFiles = undefined;
    try files.create(io, ctx.arena, Io.Dir.cwd(), flags.dump_dir);
    defer files.close(io);
    var dump: D.StepDump = .init(ctx.gpa, selection, ranksOf(card));
    defer dump.deinit();
    var routes: dump_probe.RoutesFile = undefined;
    if (flags.routes_out) |route_path| {
        assert(D.has_routes);
        const moe = card.moe.?;
        try routes.create(io, ctx.arena, Io.Dir.cwd(), route_path, moe.experts, moe.experts_used);
        dump.routes = &routes;
    }
    defer if (dump.routes != null) routes.close(io);

    const fed_ids = try ctx.arena.alloc(u32, turn.fed);
    const summary = try dumpTurn(D, runner, turn, &dump, &files, fed_ids);
    try files.flush();
    if (dump.routes != null) {
        try routes.flush();
    }
    // Each step writes one `embed` tensor, so any other tensor came from the selection.
    var asked = selection.checkpoints;
    asked.remove(.embed);
    if (asked.count() > 0 and files.event == summary.steps) {
        log.warn("the selection matched no checkpoint of the dump", .{});
    }
    const meta: Meta = .{ .path = path, .turn = turn, .fed_ids = fed_ids, .threads = threads };
    try writeMeta(D, io, ctx.arena, flags, meta, selection, visitCount(card));

    const w = &ctx.stdout.interface;
    try w.print(
        "dump: {d} prompt ids, {d} fed, {d} steps, {d} positions, {d} tensors, " ++
            "{d} bytes in {s}\n",
        .{
            turn.prompt.len, turn.fed,     summary.steps,  summary.dumped,
            files.event,     files.offset, flags.dump_dir,
        },
    );
    try w.flush();
}

/// The expert ranks of a row of `card`: the used experts of a card with experts, else one.
fn ranksOf(card: *const loader.ModelCard) u32 {
    const moe = card.moe orelse return 1;
    return moe.experts_used;
}

/// The plan of one slot of `window` rows on the device of `ctxp`. A plan that the budget narrows
/// below `window` is a refusal, because the run needs every position.
fn gpuPlan(
    comptime Fused: type,
    io: Io,
    loaded: *const loader.Loaded,
    ctxp: anytype,
    kv_dtype: dtype.KvDtype,
    window: u32,
) !kv_budget.KvPlan {
    const card = loaded.card;
    const ceiling = limits.contextCeiling(card.context_length, null);
    const caps = try Fused.kvCaps(
        loaded,
        ceiling,
        ctxp.deviceLocalAvailableBytes(),
        ctxp.driver,
        1,
        kv_dtype,
    );
    const plan = try kv_budget.kvPlan(
        caps,
        Fused.kvCostModel(card, kv_dtype),
        .{ .window = window, .slots = 1, .batch = 1 },
    );
    if (plan.window < window) {
        return args.fail(io, "the device budget holds {d} positions, the run needs {d}", .{
            plan.window, window,
        });
    }

    return plan;
}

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

/// The visits of `--visits`, or null for every visit. A bad list is a usage error before the
/// model loads.
fn visitsOf(io: Io, flags: Flags) error{UsageError}!?dump_probe.VisitSet {
    const text = flags.visits orelse return null;
    return parseVisits(text) catch |err| switch (err) {
        error.BadVisits => return args.fail(io, "--visits {s}: a list of numbers", .{text}),
        error.VisitPastLimit => return args.fail(
            io,
            "--visits {s}: a visit must be below {d}",
            .{ text, limits.max_layer_visits },
        ),
    };
}

/// The checkpoints of `--checkpoints` for the runner of `arch`. A bad list is a usage error.
fn checkpointsOf(
    comptime Checkpoint: type,
    io: Io,
    comptime arch: loader.Arch,
    text: []const u8,
) error{UsageError}!std.EnumSet(Checkpoint) {
    var bad: []const u8 = text;
    return parseCheckpoints(Checkpoint, text, &bad) catch |err| switch (err) {
        error.BadCheckpoints => return args.fail(
            io,
            "--checkpoints {s}: none takes no other name, and an item cannot be empty",
            .{text},
        ),
        error.UnknownCheckpoint => return args.fail(
            io,
            "--checkpoints: {s} is not a checkpoint of the architecture {t}. The names: none " ++
                comptime namesText(Checkpoint, 1 << 16),
            .{ bad, arch },
        ),
    };
}

/// The dump names of every checkpoint of `Checkpoint`, split with `\n` before a line passes
/// `width` bytes.
fn namesText(comptime Checkpoint: type, comptime width: usize) []const u8 {
    comptime var text: []const u8 = "";
    comptime var line: usize = 0;
    inline for (comptime std.enums.values(Checkpoint), 0..) |cp, i| {
        const name = comptime @tagName(cp);
        if (i > 0 and line + 1 + name.len > width) {
            text = text ++ "\n";
            line = 0;
        } else if (i > 0) {
            text = text ++ " ";
            line += 1;
        }
        text = text ++ name;
        line += name.len;
    }
    return text;
}

/// The checkpoint names of each architecture with a probe entry: the architecture on a line, then
/// its names, indented, in lines of at most `help_names_width` bytes.
fn archNamesText() []const u8 {
    comptime var text: []const u8 = "";
    inline for (comptime std.enums.values(loader.Arch)) |arch| {
        const Runner = family.Of(arch).Cpu;
        if (comptime Runner != void and runner_surface.hasProbeEntry(Runner)) {
            const names = comptime namesText(Runner.Checkpoint, help_names_width - 2);
            const indented = comptime indent(names);
            const sep = if (text.len == 0) "" else "\n";
            text = text ++ sep ++ @tagName(arch) ++ ":\n" ++ indented;
        }
    }
    return text;
}

/// `lines` with two spaces before each line.
fn indent(comptime lines: []const u8) []const u8 {
    comptime var text: []const u8 = "  ";
    inline for (lines) |c| {
        text = text ++ (if (c == '\n') "\n  " else &[_]u8{c});
    }
    return text;
}

/// The first visit of `set` at or past `count`, or null when every visit lies below it.
fn firstVisitFrom(set: dump_probe.VisitSet, count: u32) ?u32 {
    assert(count >= 1);
    assert(count <= limits.max_layer_visits);
    var it = set.iterator(.{});
    while (it.next()) |v| {
        if (v >= count) return @intCast(v);
    }

    return null;
}

/// The file of `name` and its load rule: a path that ends in `.gguf`, or the file of a registry
/// name. A path outside the registry reads every page in advance, as the registry default does.
fn modelPath(ctx: context.Context, name: ?[]const u8) !ModelPath {
    if (name) |n| {
        if (std.mem.endsWith(u8, n, ".gguf")) {
            // A path names no registry entry. The dump takes a raw prompt, so no chat rule applies.
            const entry: resolve_mod.Entry = .{
                .pub_name = n,
                .chat_template_kind = .llama3,
                .kv_dtype_default = .f32,
                .context_limit = null,
            };
            return .{ .path = n, .prefault = true, .entry = entry };
        }
    }

    const model = try select.model(ctx, name);
    const path = try registry.resolveLoadPath(ctx.arena, ctx.io, ctx.models_root, model.*);
    return .{ .path = path, .prefault = model.prefault, .entry = boot_resources.entryOf(model) };
}

/// True when the build holds a GPU runner of `arch` with the probe entry and the checkpoints of
/// its CPU runner.
fn hasGpuDump(comptime arch: loader.Arch) bool {
    return fused_build and (arch == .inkling2_loop or arch == .qwen4exp);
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
    comptime D: type,
    io: Io,
    arena: Allocator,
    flags: Flags,
    meta: Meta,
    selection: D.Selection,
    visit_count: u32,
) !void {
    const meta_path = try std.fs.path.join(arena, &.{ flags.dump_dir, "meta.txt" });
    const file = try Io.Dir.cwd().createFile(io, meta_path, .{});
    defer file.close(io);
    var buffer: [4096]u8 = undefined;
    var fw = file.writer(io, &buffer);
    const w = &fw.interface;

    const turn = meta.turn;
    try w.print("model\t{s}\nprompt_tokens\t{d}\nfed\t{d}\n", .{
        meta.path,
        turn.prompt.len,
        turn.fed,
    });
    try w.print("prefill_chunk\t{d}\nkv_dtype\t{t}\nthreads\t{d}\n", .{
        turn.prefill_chunk,
        flags.kv_dtype,
        meta.threads,
    });
    try w.print("backend\t{t}\n", .{flags.backend});
    if (flags.backend == .gpu) {
        // Only the Inkling-2 GPU runner lacks checkpoints of its CPU runner.
        try w.writeAll("missing\t");
        if (comptime D.CheckpointSet == std.EnumSet(@TypeOf(dump_probe.gpu_missing[0]))) {
            for (dump_probe.gpu_missing, 0..) |cp, i| {
                try w.print("{s}{s}", .{ if (i == 0) "" else " ", @tagName(cp) });
            }
        }
        try w.writeAll("\n");
    }
    try w.writeAll("checkpoints\t");
    var cps = selection.checkpoints.iterator();
    var first = true;
    while (cps.next()) |cp| {
        try w.print("{s}{s}", .{ if (first) "" else " ", @tagName(cp) });
        first = false;
    }
    try w.writeAll("\nvisits\t");
    first = true;
    for (0..visit_count) |v| {
        if (!selection.visits.isSet(v)) continue;
        try w.print("{s}{d}", .{ if (first) "" else " ", v });
        first = false;
    }
    try w.writeAll("\n");
    try idLine(w, "positions", turn.targets);
    try idLine(w, "prompt_ids", turn.prompt);
    try idLine(w, "fed_ids", meta.fed_ids);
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
const InklingRunner = family.Of(.inkling2_loop).Cpu;
const InklingCheckpoint = InklingRunner.Checkpoint;
const InklingDump = dump_probe.Dump(InklingCheckpoint);

/// `parseCheckpoints` of the Inkling-2 checkpoints.
fn inklingSet(text: []const u8, bad: *[]const u8) CheckpointsError!std.EnumSet(InklingCheckpoint) {
    return parseCheckpoints(InklingCheckpoint, text, bad);
}

test "stepEnd: the steps cover each position once, and each target ends its step" {
    var prng: std.Random.DefaultPrng = .init(0x1d_d0_5e);
    const rand = prng.random();
    var round: u32 = 0;
    while (round < 500) : (round += 1) {
        const prompt_len = rand.intRangeAtMost(u32, 1, 600);
        const fed = rand.uintAtMost(u32, 5);
        const prefill_chunk = rand.intRangeAtMost(u32, 1, limits.max_prefill_chunk);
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
            const end = stepEnd(pos, prompt_len, prefill_chunk, targets);
            try testing.expect(end > pos);
            try testing.expect(end - pos <= prefill_chunk);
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

test "parseCheckpoints: names, none, and refusals that name the unknown item" {
    var bad: []const u8 = "";
    const set = try inklingSet("ffn_residual, attn_q,ffn_residual", &bad);
    try testing.expectEqual(@as(usize, 2), set.count());
    try testing.expect(set.contains(.ffn_residual));
    try testing.expect(set.contains(.attn_q));
    try testing.expectEqual(@as(usize, 0), (try inklingSet("none", &bad)).count());

    const unknown = inklingSet("ffn_residual,attn_query", &bad);
    try testing.expectError(error.UnknownCheckpoint, unknown);
    try testing.expectEqualStrings("attn_query", bad);
    try testing.expectError(error.UnknownCheckpoint, inklingSet("ffn_residual-3", &bad));
    try testing.expectError(error.BadCheckpoints, inklingSet("none,ffn_residual", &bad));
    const empty_item = inklingSet("ffn_residual,,embed_norm", &bad);
    try testing.expectError(error.BadCheckpoints, empty_item);
    try testing.expectError(error.BadCheckpoints, inklingSet("", &bad));
    for (std.enums.values(InklingCheckpoint)) |cp| {
        const names = namesText(InklingCheckpoint, 1 << 16);
        try testing.expect(std.mem.indexOf(u8, names, @tagName(cp)) != null);
        try testing.expect((try inklingSet(@tagName(cp), &bad)).contains(cp));
    }
    var lines = std.mem.splitScalar(u8, checkpoint_names_help, '\n');
    while (lines.next()) |line| {
        try testing.expect(line.len <= help_names_width);
    }
}

test "parseVisits: numbers below the limit, and the model bound after the load" {
    const set = try parseVisits("47, 0,5,0");
    try testing.expectEqual(@as(usize, 3), set.count());
    try testing.expect(set.isSet(0) and set.isSet(5) and set.isSet(47));
    try testing.expect(!set.isSet(1));
    try testing.expectEqual(@as(?u32, null), firstVisitFrom(set, 48));
    try testing.expectEqual(@as(?u32, 47), firstVisitFrom(set, 47));

    const top = limits.max_layer_visits - 1;
    var buf: [16]u8 = undefined;
    const top_text = try std.fmt.bufPrint(&buf, "{d}", .{top});
    try testing.expect((try parseVisits(top_text)).isSet(top));
    const past_text = try std.fmt.bufPrint(&buf, "{d}", .{top + 1});
    try testing.expectError(error.VisitPastLimit, parseVisits(past_text));
    try testing.expectError(error.VisitPastLimit, parseVisits("99999999999"));
    try testing.expectError(error.BadVisits, parseVisits("1,x"));
    try testing.expectError(error.BadVisits, parseVisits("1,,2"));
    try testing.expectError(error.BadVisits, parseVisits("-1"));
    try testing.expectError(error.BadVisits, parseVisits(""));
}

test "dumpTurn: a selection writes the checkpoints of the full dump that it names, unchanged" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const loaded = try tinyLoaded(arena);
    const k = loaded.card.inkling.?.loop;
    const visit_count = k.visits(loaded.card.n_layers);

    const prompt = [_]u32{ 1, 4, 2, 7, 0, 3 };
    const forced = [_]u32{ 3, 6 };
    const targets = [_]u32{ prompt.len - 1, prompt.len + forced.len - 1 };
    const turn: Turn = .{
        .prompt = &prompt,
        .forced = &forced,
        .fed = forced.len,
        .prefill_chunk = 4,
        .targets = &targets,
    };
    var bad: []const u8 = "";
    var some: InklingDump.Selection = .{
        .checkpoints = try inklingSet("ffn_residual,ffn_expert_ids,logits", &bad),
        .visits = try parseVisits("0"),
    };
    some.visits.set(visit_count - 1);
    const none: InklingDump.Selection = .{
        .checkpoints = try inklingSet("none", &bad),
        .visits = .initFull(),
    };
    var fed: [forced.len]u32 = undefined;
    const full = try recordOf(arena, &loaded, turn, &fed, .all);
    const picked = try recordOf(arena, &loaded, turn, &fed, some);
    try testing.expectEqualStrings("", try recordOf(arena, &loaded, turn, &fed, none));

    // The selected record is the full record without the lines of other names and visits.
    var want: std.ArrayList(u8) = .empty;
    var lines = std.mem.splitScalar(u8, full, '\n');
    while (lines.next()) |line| {
        if (line.len == 0) continue;
        const name = line[0..std.mem.indexOfScalar(u8, line, ' ').?];
        const dash = std.mem.lastIndexOfScalar(u8, name, '-');
        const stem = if (dash) |d| name[0..d] else name;
        const cp = std.meta.stringToEnum(InklingCheckpoint, stem).?;
        const visit: ?u32 = if (dash) |d| try std.fmt.parseInt(u32, name[d + 1 ..], 10) else null;
        if (!some.keeps(cp, visit)) continue;
        try want.print(arena, "{s}\n", .{line});
    }
    try testing.expectEqualStrings(want.items, picked);
    // Each position holds ffn_residual and ffn_expert_ids at two visits, and the head output.
    try testing.expectEqual(targets.len * 5, std.mem.count(u8, picked, "\n"));
}

/// The index lines of a dump without the embed lines, with the graph and offset columns cut, and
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
        if (std.mem.eql(u8, cols[2], @tagName(InklingCheckpoint.embed))) continue;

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

/// The tiny Inkling file as a loaded model.
fn tinyLoaded(arena: Allocator) !loader.Loaded {
    return loadedOf(arena, try test_gguf.buildInkling(arena), "inkling.gguf");
}

/// The bytes of a tiny file as a loaded model. The runner reads no map, so the value holds none.
fn loadedOf(arena: Allocator, built: test_gguf.Built, name: []const u8) !loader.Loaded {
    const parsed = try zigferencer.parser.parse(arena, built.bytes);
    const card = try loader.cardFromParsed(parsed, name, .debug);
    const refs = try loader.bindTensors(arena, parsed, built.bytes, name, .debug);
    return .{ .shards = &.{}, .parsed = parsed, .card = card, .tensors = refs };
}

/// Dump `turn` on the tiny file and return its record. Every CPU backend reads every weight type
/// of the file, so a refusal here fails the test.
fn recordOf(
    arena: Allocator,
    loaded: *const loader.Loaded,
    turn: Turn,
    fed: []u32,
    selection: InklingDump.Selection,
) ![]const u8 {
    const total: u32 = @intCast(turn.prompt.len + turn.fed);
    var pool: Pool = undefined;
    try pool.init(testing.io, 2, 0);
    defer pool.deinit();
    var runner = try InklingRunner.init(arena, loaded, .{
        .plan = kv_budget.pinned(1, total),
        .max_rows = turn.prefill_chunk,
        .pool = &pool,
        .policy = .{ .n_threads = 2, .min_parallel_flops = 0 },
        .kv_dtype = .f32,
    });

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var files: dump_probe.DumpFiles = undefined;
    try files.create(testing.io, arena, tmp.dir, "dump");
    const ranks = loaded.card.moe.?.experts_used;
    var dump: InklingDump.StepDump = .init(testing.allocator, selection, ranks);
    defer dump.deinit();
    const summary = try dumpTurn(InklingDump, &runner, turn, &dump, &files, fed);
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
    for ([_]u32{ 8, 1 }, &records) |prefill_chunk, *record| {
        var fed: [forced.len]u32 = undefined;
        const turn: Turn = .{
            .prompt = &prompt,
            .forced = &forced,
            .fed = forced.len,
            .prefill_chunk = prefill_chunk,
            .targets = &targets,
        };
        record.* = try recordOf(arena, &loaded, turn, &fed, .all);
        try testing.expectEqualSlices(u32, &forced, &fed);
    }

    try testing.expectEqualStrings(records[0], records[1]);
    // Each dump position holds the ffn_residual of every visit and the head output.
    const visits = runner_visits: {
        var n: usize = 0;
        var it = std.mem.splitScalar(u8, records[0], '\n');
        while (it.next()) |line| {
            n += @intFromBool(std.mem.startsWith(u8, line, "ffn_residual-"));
        }
        break :runner_visits n;
    };
    const k = card.inkling.?.loop;
    const visit_count = card.n_layers + (k.laps - 1) * (k.stop - k.start);
    try testing.expectEqual(targets.len * visit_count, visits);
    try testing.expect(std.mem.count(u8, records[0], "logits ") == targets.len);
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
        .prefill_chunk = 4,
        .targets = &targets,
    };
    const argmax_record = try recordOf(arena, &loaded, argmax_turn, &argmax_fed, .all);
    for (argmax_fed) |id| {
        try testing.expect(id < loaded.card.vocab_size);
    }

    var forced_fed: [fed_n]u32 = undefined;
    var forced_turn = argmax_turn;
    forced_turn.forced = &argmax_fed;
    const forced_record = try recordOf(arena, &loaded, forced_turn, &forced_fed, .all);
    try testing.expectEqualSlices(u32, &argmax_fed, &forced_fed);
    try testing.expectEqualStrings(argmax_record, forced_record);
}

test "dumpTurn: the routes file holds one record per row and visit, and matches the dump ids" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const loaded = try tinyLoaded(arena);
    const card = loaded.card;
    const moe = card.moe.?;

    const prompt = [_]u32{ 1, 4, 2, 7, 0, 3, 5 };
    const forced = [_]u32{ 3, 6 };
    const total: u32 = prompt.len + forced.len;
    const targets = [_]u32{total - 1};
    var fed: [forced.len]u32 = undefined;
    const turn: Turn = .{
        .prompt = &prompt,
        .forced = &forced,
        .fed = forced.len,
        .prefill_chunk = 4,
        .targets = &targets,
    };

    var pool: Pool = undefined;
    try pool.init(testing.io, 2, 0);
    defer pool.deinit();
    var runner = try InklingRunner.init(arena, &loaded, .{
        .plan = kv_budget.pinned(1, total),
        .max_rows = turn.prefill_chunk,
        .pool = &pool,
        .policy = .{ .n_threads = 2, .min_parallel_flops = 0 },
        .kv_dtype = .f32,
    });
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var files: dump_probe.DumpFiles = undefined;
    try files.create(testing.io, arena, tmp.dir, "dump");
    var routes: dump_probe.RoutesFile = undefined;
    try routes.create(testing.io, arena, tmp.dir, "routes.bin", moe.experts, moe.experts_used);
    var dump: InklingDump.StepDump = .init(testing.allocator, .all, moe.experts_used);
    defer dump.deinit();
    dump.routes = &routes;
    _ = try dumpTurn(InklingDump, &runner, turn, &dump, &files, &fed);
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
    const rec: usize = @intCast(dump_probe.RoutesFile.recordBytes(moe.experts, moe.experts_used));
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
        try want.print(arena, "ffn_expert_ids-{d} i32 {d}:", .{ visit, moe.experts_used });
        for (bytes[ids_at..][0 .. 4 * moe.experts_used]) |b| {
            try want.print(arena, "{x:0>2}", .{b});
        }
        try testing.expect(std.mem.indexOf(u8, dumped, want.items) != null);
        seen += 1;
    }
    try testing.expectEqual(@as(u32, @intCast(visit_count)), seen);
}

/// One tensor of a dump: the name, whether it holds ids, and its bytes in `data.bin`.
const DumpItem = struct {
    name: []const u8,
    is_ids: bool,
    bytes: []const u8,
};

/// Every tensor of the dump in `dump/` of `dir`, without the `embed` tensors.
fn loadDump(arena: Allocator, dir: Io.Dir) ![]const DumpItem {
    const index = try dir.readFileAlloc(testing.io, "dump/index.tsv", arena, .limited(1 << 22));
    const data = try dir.readFileAlloc(testing.io, "dump/data.bin", arena, .limited(1 << 26));
    var items: std.ArrayList(DumpItem) = .empty;
    var lines = std.mem.splitScalar(u8, index, '\n');
    _ = lines.next();
    while (lines.next()) |line| {
        if (line.len == 0) continue;
        var cols: [10][]const u8 = undefined;
        var it = std.mem.splitScalar(u8, line, '\t');
        for (&cols) |*c| {
            c.* = it.next().?;
        }
        if (std.mem.eql(u8, cols[2], @tagName(InklingCheckpoint.embed))) continue;

        var count: usize = 1;
        for (cols[5..9]) |c| {
            count *= try std.fmt.parseInt(usize, c, 10);
        }
        const offset = try std.fmt.parseInt(usize, cols[9], 10);
        try items.append(arena, .{
            .name = cols[2],
            .is_ids = std.mem.eql(u8, cols[4], "i32"),
            .bytes = data[offset..][0 .. 4 * count],
        });
    }

    return items.items;
}

fn findItem(items: []const DumpItem, name: []const u8) ?DumpItem {
    for (items) |item| {
        if (std.mem.eql(u8, item.name, name)) return item;
    }

    return null;
}

/// True when `name` is a checkpoint of `gpu_missing`, with or without its visit suffix.
fn isGpuMissing(name: []const u8) bool {
    const stem = name[0 .. std.mem.lastIndexOfScalar(u8, name, '-') orelse name.len];
    for (dump_probe.gpu_missing) |cp| {
        if (std.mem.eql(u8, stem, @tagName(cp))) return true;
    }

    return false;
}

/// The values of `bytes` as f32 or u32 bits, little-endian.
fn wordAt(bytes: []const u8, i: usize) u32 {
    return std.mem.readInt(u32, bytes[4 * i ..][0..4], .little);
}

/// Every value of `got` lies within `rel` of the largest value of `want`.
fn expectNear(want: []const u8, got: []const u8, rel: f64) !void {
    try testing.expectEqual(want.len, got.len);
    var scale: f64 = 0;
    for (0..want.len / 4) |i| {
        scale = @max(scale, @abs(@as(f32, @bitCast(wordAt(want, i)))));
    }
    for (0..want.len / 4) |i| {
        const a: f32 = @bitCast(wordAt(want, i));
        const b: f32 = @bitCast(wordAt(got, i));
        try testing.expect(@abs(a - b) <= rel * scale);
    }
}

/// The software-device choice of the environment, as the Vulkan tests read it.
fn testDeviceOptions() !limits.DeviceOptions {
    const name = limits.software_device_env;
    const text = std.testing.environ.getAlloc(testing.allocator, name) catch |e| switch (e) {
        error.EnvironmentVariableMissing => return .{},
        error.InvalidWtf8 => unreachable,
        error.OutOfMemory => return error.OutOfMemory,
    };
    defer testing.allocator.free(text);

    return .{ .software = try limits.parseSoftwareDevice(text) };
}

/// One dump of `turn` into `dump/` and `routes.bin` of `dir`. `runner` is any runner with the
/// probe step.
fn writeDump(arena: Allocator, dir: Io.Dir, runner: anytype, turn: Turn, fed: []u32) !void {
    return writeDumpOf(InklingDump, arena, dir, runner, turn, fed);
}

/// `writeDump` for the dump type `D` of the checkpoints of `runner`.
fn writeDumpOf(
    comptime D: type,
    arena: Allocator,
    dir: Io.Dir,
    runner: anytype,
    turn: Turn,
    fed: []u32,
) !void {
    const moe = runner.card.moe.?;
    var files: dump_probe.DumpFiles = undefined;
    try files.create(testing.io, arena, dir, "dump");
    var routes: dump_probe.RoutesFile = undefined;
    try routes.create(testing.io, arena, dir, "routes.bin", moe.experts, moe.experts_used);
    var dump: D.StepDump = .init(testing.allocator, .all, moe.experts_used);
    defer dump.deinit();
    dump.routes = &routes;
    _ = try dumpTurn(D, runner, turn, &dump, &files, fed);
    try files.flush();
    try routes.flush();
    files.close(testing.io);
    routes.close(testing.io);
}

test "dumpTurn: the GPU dump has the CPU checkpoints except the listed ones, and the same routes" {
    if (comptime !fused_build) return error.SkipZigTest;

    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const loaded = try tinyLoaded(arena);
    const card = loaded.card;
    const moe = card.moe.?;

    const prompt = [_]u32{ 1, 4, 2, 7, 0, 3, 5 };
    const forced = [_]u32{ 3, 6 };
    const total: u32 = prompt.len + forced.len;
    const targets = [_]u32{total - 1};
    const turn: Turn = .{
        .prompt = &prompt,
        .forced = &forced,
        .fed = forced.len,
        .prefill_chunk = 4,
        .targets = &targets,
    };

    var cpu_tmp = testing.tmpDir(.{});
    defer cpu_tmp.cleanup();
    {
        var pool: Pool = undefined;
        try pool.init(testing.io, 2, 0);
        defer pool.deinit();
        var runner = try InklingRunner.init(arena, &loaded, .{
            .plan = kv_budget.pinned(1, total),
            .max_rows = turn.prefill_chunk,
            .pool = &pool,
            .policy = .{ .n_threads = 2, .min_parallel_flops = 0 },
            .kv_dtype = .f32,
        });
        var fed: [forced.len]u32 = undefined;
        try writeDump(arena, cpu_tmp.dir, &runner, turn, &fed);
    }

    var gpu_tmp = testing.tmpDir(.{});
    defer gpu_tmp.cleanup();
    {
        const options = try testDeviceOptions();
        var ctx = zigferencer.vulkan_ctx.Context.init(testing.allocator, options) catch |e|
            switch (e) {
                error.NoVulkanDevice,
                error.NoComputeQueue,
                error.InitializationFailed,
                error.IncompatibleDriver,
                error.FeatureNotPresent,
                => return error.SkipZigTest,
                else => return e,
            };
        defer ctx.deinit();
        const runner = try GpuRunner.initOptions(testing.allocator, &ctx, &loaded, .{
            .plan = try gpuPlan(GpuRunner, testing.io, &loaded, &ctx, .f32, total),
            .kv_dtype = .f32,
            .max_rows = turn.prefill_chunk,
        });
        defer runner.deinit();
        var fed: [forced.len]u32 = undefined;
        try writeDump(arena, gpu_tmp.dir, runner, turn, &fed);
        try testing.expectEqualSlices(u32, &forced, &fed);
    }

    // The bound of the runner test: four times the dot lengths of the longest path, in u.
    const k = card.inkling.?.loop;
    const visits = k.visits(card.n_layers);
    const path = zigferencer.inkling_reference.pathLength(&card, visits, total);
    const rel = 4 * @as(f64, @floatFromInt(path)) * std.math.pow(f64, 2, -24);

    const cpu_items = try loadDump(arena, cpu_tmp.dir);
    const gpu_items = try loadDump(arena, gpu_tmp.dir);
    var kept: usize = 0;
    for (cpu_items) |want| {
        if (isGpuMissing(want.name)) {
            try testing.expect(findItem(gpu_items, want.name) == null);
            continue;
        }

        const got = findItem(gpu_items, want.name) orelse {
            std.debug.print("the GPU dump lacks {s}\n", .{want.name});
            return error.TestUnexpectedResult;
        };
        try testing.expectEqual(want.is_ids, got.is_ids);
        if (want.is_ids) {
            try testing.expectEqualSlices(u8, want.bytes, got.bytes);
        } else {
            try expectNear(want.bytes, got.bytes, rel);
        }
        kept += 1;
    }
    try testing.expectEqual(kept, gpu_items.len);
    try testing.expect(kept > visits);

    // The routes files: the same header, the same keys in the same order, near logits, same ids.
    const want = try cpu_tmp.dir.readFileAlloc(testing.io, "routes.bin", arena, .limited(1 << 22));
    const got = try gpu_tmp.dir.readFileAlloc(testing.io, "routes.bin", arena, .limited(1 << 22));
    try testing.expectEqual(want.len, got.len);
    const head_len = std.mem.indexOfScalar(u8, want, '\n').? + 1;
    try testing.expectEqualStrings(want[0..head_len], got[0..head_len]);
    const rec: usize = @intCast(dump_probe.RoutesFile.recordBytes(moe.experts, moe.experts_used));
    try testing.expectEqual(@as(usize, total) * visits, (want.len - head_len) / rec);
    var off = head_len;
    while (off < want.len) : (off += rec) {
        try testing.expectEqualSlices(u8, want[off..][0..8], got[off..][0..8]);
        const logits_len = 4 * @as(usize, moe.experts);
        try expectNear(want[off + 8 ..][0..logits_len], got[off + 8 ..][0..logits_len], rel);
        const ids_at = off + 8 + logits_len;
        try testing.expectEqualSlices(
            u8,
            want[ids_at..][0 .. 4 * moe.experts_used],
            got[ids_at..][0 .. 4 * moe.experts_used],
        );
    }
}

test "dumpTurn: a GPU dump with expert frames writes the bytes of a dump with frames off" {
    if (comptime !fused_build) return error.SkipZigTest;

    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const loaded = try tinyLoaded(arena);

    const prompt = [_]u32{ 1, 4, 2, 7, 0, 3, 5 };
    const forced = [_]u32{ 3, 6, 2, 2, 5 };
    const total: u32 = prompt.len + forced.len;
    const targets = [_]u32{ 3, total - 1 };
    const turn: Turn = .{
        .prompt = &prompt,
        .forced = &forced,
        .fed = forced.len,
        .prefill_chunk = 4,
        .targets = &targets,
    };

    const options = try testDeviceOptions();
    var ctx = zigferencer.vulkan_ctx.Context.init(testing.allocator, options) catch |e| switch (e) {
        error.NoVulkanDevice,
        error.NoComputeQueue,
        error.InitializationFailed,
        error.IncompatibleDriver,
        error.FeatureNotPresent,
        => return error.SkipZigTest,
        else => return e,
    };
    defer ctx.deinit();

    // Frames off, then every expert on the device, then no device frame at all.
    const counts = [_]?u32{ null, loaded.card.moe.?.experts, 0 };
    var files: [counts.len][2][]const u8 = undefined;
    for (counts, &files) |count, *out| {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        const runner = try GpuRunner.initOptions(testing.allocator, &ctx, &loaded, .{
            .plan = try gpuPlan(GpuRunner, testing.io, &loaded, &ctx, .f32, total),
            .kv_dtype = .f32,
            .max_rows = turn.prefill_chunk,
            .frames = if (count) |n| .{ .budget = .{ .device_frames = n } } else null,
        });
        defer runner.deinit();
        var fed: [forced.len]u32 = undefined;
        try writeDump(arena, tmp.dir, runner, turn, &fed);
        const limit: Io.Limit = .limited(1 << 22);
        out[0] = try tmp.dir.readFileAlloc(testing.io, "dump/data.bin", arena, limit);
        out[1] = try tmp.dir.readFileAlloc(testing.io, "routes.bin", arena, limit);
        if (count == 0) {
            const c = runner.framesTotal().?;
            try testing.expectEqual(c.picks, c.host_reads);
        }
    }

    for (files[1..]) |got| {
        try testing.expectEqualSlices(u8, files[0][0], got[0]);
        try testing.expectEqualSlices(u8, files[0][1], got[1]);
    }
}

/// The tiny file of the layer family of `arch` as a loaded model.
fn tinyLayerLoaded(arena: Allocator, comptime arch: loader.Arch) !loader.Loaded {
    const built = try test_gguf.build(arena, family.Of(arch).Layer, .{});
    return loadedOf(arena, built, @tagName(arch) ++ ".gguf");
}

/// Dump `turn` on the CPU runner of `arch` into `dump/` of `dir`, with `selection`.
fn writeLayerDump(
    comptime arch: loader.Arch,
    arena: Allocator,
    dir: Io.Dir,
    loaded: *const loader.Loaded,
    turn: Turn,
    selection: dump_probe.Dump(family.Of(arch).Cpu.Checkpoint).Selection,
) !Summary {
    const Cpu = family.Of(arch).Cpu;
    const D = dump_probe.Dump(Cpu.Checkpoint);
    const total: u32 = @intCast(turn.prompt.len + turn.fed);
    var pool: Pool = undefined;
    try pool.init(testing.io, 2, 0);
    defer pool.deinit();
    var runner = try Cpu.init(arena, loaded, .{
        .plan = kv_budget.pinned(1, total),
        .max_rows = turn.prefill_chunk,
        .pool = &pool,
        .policy = .{ .n_threads = 2, .min_parallel_flops = 0 },
        .kv_dtype = .f32,
    });

    var files: dump_probe.DumpFiles = undefined;
    try files.create(testing.io, arena, dir, "dump");
    var dump: D.StepDump = .init(testing.allocator, selection, ranksOf(&loaded.card));
    defer dump.deinit();
    const fed = try arena.alloc(u32, turn.fed);
    const summary = try dumpTurn(D, &runner, turn, &dump, &files, fed);
    try files.flush();
    files.close(testing.io);
    return summary;
}

/// The names of the index lines of `dump/` in `dir` whose graph column is `step`.
fn namesOfStep(arena: Allocator, dir: Io.Dir, step: u32) ![]const []const u8 {
    const index = try dir.readFileAlloc(testing.io, "dump/index.tsv", arena, .limited(1 << 22));
    var names: std.ArrayList([]const u8) = .empty;
    var lines = std.mem.splitScalar(u8, index, '\n');
    _ = lines.next();
    while (lines.next()) |line| {
        if (line.len == 0) continue;
        var cols = std.mem.splitScalar(u8, line, '\t');
        _ = cols.next();
        const graph = try std.fmt.parseInt(u32, cols.next().?, 10);
        if (graph == step) {
            try names.append(arena, cols.next().?);
        }
    }

    return names.items;
}

test "dump on a layer runner: each dump step holds embed, two checkpoints per layer, the head" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    inline for (.{ .llama, .qwen35 }) |arch| {
        const Cpu = family.Of(arch).Cpu;
        comptime assert(runner_surface.hasProbeEntry(Cpu));
        const D = dump_probe.Dump(Cpu.Checkpoint);
        comptime assert(!D.has_routes);
        const loaded = try tinyLayerLoaded(arena, arch);
        const card = &loaded.card;
        try testing.expectEqual(card.n_layers, visitCount(card));

        // A target at every position makes every step one row long.
        const prompt = [_]u32{ 1, 4, 2, 7, 0 };
        const forced = [_]u32{ 3, 6 };
        const targets = [_]u32{ 0, 1, 2, 3, 4, 5, 6 };
        const turn: Turn = .{
            .prompt = &prompt,
            .forced = &forced,
            .fed = forced.len,
            .prefill_chunk = 4,
            .targets = &targets,
        };

        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        const summary = try writeLayerDump(arch, arena, tmp.dir, &loaded, turn, .all);
        try testing.expectEqual(@as(u32, targets.len), summary.steps);
        for (0..summary.steps) |step| {
            const names = try namesOfStep(arena, tmp.dir, @intCast(step));
            try testing.expectEqual(2 * card.n_layers + 3, names.len);
            try testing.expectEqualStrings("embed", names[0]);
            var buf: [64]u8 = undefined;
            for (0..card.n_layers) |layer| {
                const attends = card.gdn == null or card.gdn.?.isFullAttention(@intCast(layer));
                const first = if (attends) "attn_residual" else "mixer_residual";
                const want = try std.fmt.bufPrint(&buf, "{s}-{d}", .{ first, layer });
                try testing.expectEqualStrings(want, names[1 + 2 * layer]);
                const out = try std.fmt.bufPrint(&buf, "ffn_residual-{d}", .{layer});
                try testing.expectEqualStrings(out, names[2 + 2 * layer]);
            }
            try testing.expectEqualStrings("final_norm", names[names.len - 2]);
            try testing.expectEqualStrings("logits", names[names.len - 1]);
        }

        // A selection keeps its names alone, and embed.
        var bad: []const u8 = "";
        const some: D.Selection = .{
            .checkpoints = try parseCheckpoints(Cpu.Checkpoint, "ffn_residual,logits", &bad),
            .visits = try parseVisits("1"),
        };
        var sel_tmp = testing.tmpDir(.{});
        defer sel_tmp.cleanup();
        _ = try writeLayerDump(arch, arena, sel_tmp.dir, &loaded, turn, some);
        for (0..targets.len) |step| {
            const names = try namesOfStep(arena, sel_tmp.dir, @intCast(step));
            try testing.expectEqual(@as(usize, 3), names.len);
            try testing.expectEqualStrings("ffn_residual-1", names[1]);
            try testing.expectEqualStrings("logits", names[2]);
        }

        // A name of another runner is not a checkpoint of a layer runner.
        const other = parseCheckpoints(Cpu.Checkpoint, "attn_q", &bad);
        try testing.expectError(error.UnknownCheckpoint, other);
    }
}

test "dump on a layer runner: the head of the last ffn_residual gives the logits record" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    inline for (.{ .llama, .qwen35 }) |arch| {
        const Cpu = family.Of(arch).Cpu;
        const loaded = try tinyLayerLoaded(arena, arch);
        const card = &loaded.card;
        const d = card.embedding_length;
        const vocab = card.vocab_size;

        // A wide prompt step, then two fed rows: each step dumps its last row.
        const prompt = [_]u32{ 1, 4, 2, 7, 0, 3 };
        const forced = [_]u32{ 6, 2 };
        const total: u32 = prompt.len + forced.len;
        const targets = [_]u32{ prompt.len - 1, prompt.len, total - 1 };
        const turn: Turn = .{
            .prompt = &prompt,
            .forced = &forced,
            .fed = forced.len,
            .prefill_chunk = 8,
            .targets = &targets,
        };
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        const summary = try writeLayerDump(arch, arena, tmp.dir, &loaded, turn, .all);
        try testing.expectEqual(@as(u32, 3), summary.steps);
        const items = try loadDumpSteps(arena, tmp.dir);

        // The plain step of the same rows: the probe must not change one bit of the logits.
        var pool: Pool = undefined;
        try pool.init(testing.io, 2, 0);
        defer pool.deinit();
        var plain = try Cpu.init(arena, &loaded, .{
            .plan = kv_budget.pinned(1, total),
            .max_rows = turn.prefill_chunk,
            .pool = &pool,
            .policy = .{ .n_threads = 2, .min_parallel_flops = 0 },
            .kv_dtype = .f32,
        });

        const lookup = zigferencer.tensor_lookup;
        const norm_t = try lookup.findRequired(loaded.tensors, loader.output_norm_tensor);
        const norm_w = lookup.fp32View(norm_t.*);
        const head_t = lookup.find(loaded.tensors, loader.head_tensor) orelse
            try lookup.findRequired(loaded.tensors, loader.embed_tensor);
        try testing.expectEqual(dtype.GgmlType.q8_0, head_t.dtype);
        const head = try arena.alloc(f32, @as(usize, vocab) * d);
        zigferencer.ops.dequantQ80(head_t.data[0 .. head.len / 32 * 34], head);

        // The forward error bound of a sum of n products in f32, with a margin of 4.
        const u = std.math.pow(f64, 2, -24);
        var rows_buf: [limits.max_prefill_chunk]StepRow = undefined;
        var buf: [64]u8 = undefined;
        var pos: u32 = 0;
        var step: u32 = 0;
        while (pos < total) : (step += 1) {
            const end = stepEnd(pos, prompt.len, turn.prefill_chunk, &targets);
            const fed_at = pos -| prompt.len;
            const ids = if (pos < prompt.len) prompt[pos..end] else forced[fed_at..][0..1];
            const rows = step_row.chunkRows(&rows_buf, ids, pos, .last_row);
            try plain.stepBatch(rows);
            pos = end;

            const last_name = try std.fmt.bufPrint(&buf, "ffn_residual-{d}", .{card.n_layers - 1});
            const x = findStepItem(items, step, last_name).?.values;
            const x_norm = findStepItem(items, step, "final_norm").?.values;
            const logits = findStepItem(items, step, "logits").?.values;
            try testing.expectEqual(@as(usize, d), x.len);
            try testing.expectEqual(@as(usize, vocab), logits.len);
            const plain_bytes = std.mem.sliceAsBytes(plain.logits[0..vocab]);
            try testing.expectEqualSlices(u8, plain_bytes, std.mem.sliceAsBytes(logits));

            // The final norm of the last layer output.
            var sum_sq: f64 = 0;
            for (x) |v| {
                sum_sq += @as(f64, v) * v;
            }
            const inv_rms = 1 / @sqrt(sum_sq / @as(f64, @floatFromInt(d)) + card.rms_norm_eps);
            const norm_bound = 4 * @as(f64, @floatFromInt(d + 4)) * u;
            for (x, norm_w, x_norm) |v, w, got| {
                const want = @as(f64, v) * inv_rms * w;
                try testing.expect(@abs(got - want) <= norm_bound * @abs(want));
            }

            // The head of the final norm record.
            for (0..vocab) |o| {
                var want: f64 = 0;
                var mass: f64 = 0;
                for (head[o * d ..][0..d], x_norm) |w, v| {
                    want += @as(f64, w) * v;
                    mass += @abs(@as(f64, w) * v);
                }
                const bound = 4 * @as(f64, @floatFromInt(d)) * u * mass;
                try testing.expect(@abs(logits[o] - want) <= bound);
            }
        }
    }
}

/// One f32 tensor of a dump with its step.
const StepItem = struct {
    step: u32,
    name: []const u8,
    values: []const f32,
};

/// Every f32 tensor of the dump in `dump/` of `dir`, with its step.
fn loadDumpSteps(arena: Allocator, dir: Io.Dir) ![]const StepItem {
    const index = try dir.readFileAlloc(testing.io, "dump/index.tsv", arena, .limited(1 << 22));
    const data = try dir.readFileAlloc(testing.io, "dump/data.bin", arena, .limited(1 << 26));
    var items: std.ArrayList(StepItem) = .empty;
    var lines = std.mem.splitScalar(u8, index, '\n');
    _ = lines.next();
    while (lines.next()) |line| {
        if (line.len == 0) continue;
        var cols: [10][]const u8 = undefined;
        var it = std.mem.splitScalar(u8, line, '\t');
        for (&cols) |*c| {
            c.* = it.next().?;
        }
        try testing.expectEqualStrings("f32", cols[4]);

        var count: usize = 1;
        for (cols[5..9]) |c| {
            count *= try std.fmt.parseInt(usize, c, 10);
        }
        const offset = try std.fmt.parseInt(usize, cols[9], 10);
        const values = try arena.alloc(f32, count);
        @memcpy(std.mem.sliceAsBytes(values), data[offset..][0 .. 4 * count]);
        try items.append(arena, .{
            .step = try std.fmt.parseInt(u32, cols[1], 10),
            .name = cols[2],
            .values = values,
        });
    }

    return items.items;
}

fn findStepItem(items: []const StepItem, step: u32, name: []const u8) ?StepItem {
    for (items) |item| {
        if (item.step == step and std.mem.eql(u8, item.name, name)) return item;
    }

    return null;
}

test "gpuPlace: a GPU dump of a Qwen4 file boots through the placement at each frame count" {
    if (comptime !fused_build) return error.SkipZigTest;

    const Qwen4 = family.Of(.qwen4exp);
    const Qwen4Dump = dump_probe.Dump(Qwen4.Cpu.Checkpoint);
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const files = try test_gguf.buildQwen4Device(arena, .{ .shards = 1 });
    const loaded = try loadedOf(arena, files[0], "qwen4-device.gguf");
    const experts = loaded.card.moe.?.experts;

    const prompt = [_]u32{ 1, 4, 2, 7, 0, 3, 5 };
    const forced = [_]u32{ 3, 6 };
    const total: u32 = prompt.len + forced.len;
    const targets = [_]u32{total - 1};
    const turn: Turn = .{
        .prompt = &prompt,
        .forced = &forced,
        .fed = forced.len,
        .prefill_chunk = 4,
        .targets = &targets,
    };

    var cpu_tmp = testing.tmpDir(.{});
    defer cpu_tmp.cleanup();
    {
        var pool: Pool = undefined;
        try pool.init(testing.io, 1, 0);
        defer pool.deinit();
        var runner = try Qwen4.Cpu.init(arena, &loaded, .{
            .plan = kv_budget.pinned(1, total),
            .max_rows = turn.prefill_chunk,
            .pool = &pool,
            .policy = .{ .n_threads = 1, .min_parallel_flops = 0 },
            .kv_dtype = .f32,
        });
        var fed: [forced.len]u32 = undefined;
        try writeDumpOf(Qwen4Dump, arena, cpu_tmp.dir, &runner, turn, &fed);
    }
    const cpu_items = try loadDump(arena, cpu_tmp.dir);

    const options = try testDeviceOptions();
    var ctx = zigferencer.vulkan_ctx.Context.init(testing.allocator, options) catch |e| switch (e) {
        error.NoVulkanDevice,
        error.NoComputeQueue,
        error.InitializationFailed,
        error.IncompatibleDriver,
        error.FeatureNotPresent,
        => return error.SkipZigTest,
        else => return e,
    };
    defer ctx.deinit();
    var out_buf: [64]u8 = undefined;
    var stdout: Io.File.Writer = .initStreaming(.stdout(), testing.io, &out_buf);
    const cmd: context.Context = .{
        .io = testing.io,
        .arena = arena,
        .gpa = testing.allocator,
        .args = &.{},
        .stdout = &stdout,
        .models_root = "",
        .cache_dir = "",
        .vk_options = options,
        .color = false,
        .color_err = false,
    };
    const entry: resolve_mod.Entry = .{
        .pub_name = "qwen4-device",
        .chat_template_kind = .llama3,
        .kv_dtype_default = .f32,
        .context_limit = null,
    };

    // The file fits the software device, so the default and `auto` keep every expert there.
    const Case = struct { flag: ?[]const u8, dev: u32 };
    const cases = [_]Case{
        .{ .flag = null, .dev = experts },
        .{ .flag = "auto", .dev = experts },
        .{ .flag = "4", .dev = 4 },
        .{ .flag = "0", .dev = 0 },
    };
    var first_routes: ?[]const u8 = null;
    for (cases) |case| {
        const flags: Flags = .{ .frames = .{ .expert_frames = case.flag } };
        const budget = try frames_flags.budgetOf(testing.io, flags.frames);
        const placed = try gpuPlace(Qwen4.Fused, cmd, flags, entry, &loaded, &ctx, budget, total);
        try testing.expectEqual(total, placed.plan.window);
        const runner = try Qwen4.Fused.initOptions(testing.allocator, &ctx, &loaded, .{
            .plan = placed.plan,
            .kv_dtype = .f32,
            .max_rows = turn.prefill_chunk,
            .frames = placed.frames,
        });
        defer runner.deinit();
        try testing.expectEqual(case.dev, runner.frames.tables[0].config.dev);
        // The fill copied every expert of the file into a frame.
        const needs = try Qwen4.Fused.frameNeeds(&loaded);
        try testing.expectEqual(experts * needs.rowBytes(), runner.framesFill().bytes);

        var gpu_tmp = testing.tmpDir(.{});
        defer gpu_tmp.cleanup();
        var fed: [forced.len]u32 = undefined;
        try writeDumpOf(Qwen4Dump, arena, gpu_tmp.dir, runner, turn, &fed);
        try testing.expectEqualSlices(u32, &forced, &fed);

        // Every checkpoint of the CPU dump is in the GPU dump: equal ids, and values in the bound
        // of the GPU runner test.
        const gpu_items = try loadDump(arena, gpu_tmp.dir);
        try testing.expectEqual(cpu_items.len, gpu_items.len);
        for (cpu_items) |want| {
            const got = findItem(gpu_items, want.name) orelse {
                std.debug.print("the GPU dump lacks {s}\n", .{want.name});
                return error.TestUnexpectedResult;
            };
            try testing.expectEqual(want.is_ids, got.is_ids);
            if (want.is_ids) {
                try testing.expectEqualSlices(u8, want.bytes, got.bytes);
            } else {
                try expectNear(want.bytes, got.bytes, 2e-4);
            }
        }

        // The routes file has equal bytes at every frame count.
        const limit: Io.Limit = .limited(1 << 22);
        const routes = try gpu_tmp.dir.readFileAlloc(testing.io, "routes.bin", arena, limit);
        if (first_routes) |want| {
            try testing.expectEqualSlices(u8, want, routes);
        } else {
            first_routes = routes;
        }
    }
}
