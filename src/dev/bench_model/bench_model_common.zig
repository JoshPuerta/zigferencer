//! The values the files of `bench-model` pass to each other, and their leaf
//! helpers.

const std = @import("std");
const zigferencer = @import("zigferencer");
const Io = std.Io;
const Allocator = std.mem.Allocator;
const kv_budget = zigferencer.kv_budget;
const dtype = zigferencer.dtype;
const limits = zigferencer.limits;
const step_stats = zigferencer.step_stats;
const registry = zigferencer.registry;
const loader = zigferencer.loader;
const resolve_mod = zigferencer.resolve;
const thread_policy = zigferencer.thread_policy;
const args = zigferencer.cli.args;
const context = zigferencer.cli.context;
const flags_mod = zigferencer.cli.flag_groups;
const boot_resources = zigferencer.cli.boot_resources;
const family = zigferencer.family;
const prefill_chunk = zigferencer.serve_prefill_chunk;
const build_options = @import("build_options");
const core_log = zigferencer.log;
const frames_flags = @import("../expert_frames_flags.zig");

const use_fused = build_options.use_vulkan_fused_ops;

pub const writeStderr = args.writeStderr;

// -- constants --------------------------------------------------------------

/// Positions per bucket of the ITL depth curve.
pub const itl_bucket_positions: u32 = 512;

// -- types ------------------------------------------------------------------

/// What every path of one bench reads. `bench_model_cmd` builds it once, after
/// the load and the resolve.
pub const Bench = struct {
    ctx: context.Context,
    opt: Options,
    model: *const registry.Model,
    loaded: *const loader.Loaded,
    device_input: *const boot_resources.PendingDeviceResolve,
    plan: *const resolve_mod.BootPlan,
    policy: thread_policy.Policy,

    pub fn kvDtype(self: *const Bench) dtype.KvDtype {
        return self.plan.early.kv_dtype;
    }
};

/// The `bench-model` flag set. `bench_model_cmd` parses it once. The field defaults are the flag
/// defaults.
pub const Options = struct {
    pub_name: ?[]const u8 = null,
    prompt: []const u8 = "Hello",
    max_tokens: u32 = 32,
    runs: u32 = 3,
    chat: bool = false,
    json: bool = false,
    /// Synthesize exactly N prompt tokens instead of tokenizing `prompt`.
    prompt_tokens: ?u32 = null,
    /// Force exactly max_tokens steps per run, so ITL stays clean when greedy decoding hits EOS.
    ignore_eos: bool = false,
    /// The bench takes no thinking option, so the engine thinking stays `auto`.
    engine: flags_mod.EngineFlags = .{},
    /// CPU runners only: the prompt rows of one prefill pass. `cpuPrefillRows` reads it.
    prefill_chunk: ?u32 = null,
    /// CPU backends only: print the per-op decode breakdown (`bench_model_profile`), then exit.
    profile_cpu_decode: bool = false,
    /// qwen35 fused only: print the per-stage GPU breakdown of one step, then exit.
    profile_prefill: bool = false,
    profile_decode: bool = false,
    /// The unprofiled decode steps before the profiled one, so the profile sees a warm GPU.
    profile_after: u32 = 0,
    /// Write the logits after the prefill and after every decode step to this file.
    logits_out: ?[]const u8 = null,
    /// Feed the ids of this logits file in place of the argmax ids.
    force_tokens: ?[]const u8 = null,
    /// Null takes the default of the file.
    draft_max: ?u32 = null,
    /// The expert frames of a fused runner with experts. The default keeps every expert on the
    /// device.
    frames: frames_flags.Flags = .{},
    /// Off keeps the expert frames of the boot fill, so a run on one text gives the value of the
    /// exchanges.
    expert_exchanges: ExpertExchanges = .on,
    /// The output sets of the grouped expert linears at a step of one row. 0 takes the rule.
    group_sets: u32 = 0,

    pub const docs_from = flags_mod.EngineDocs;
    pub const positional = "pub_name";
    pub const omit: []const []const u8 = &.{ "thinking", "thinking_budget" };
    pub const help: args.Help = .{
        .usage = "zigferencer-dev bench-model <pub_name> [flags]",
        .about = "Run the full forward pass repeatedly. " ++
            "Report TTFT, ITL, and a token-stream hash.\n",
        .footer =
        \\examples:
        \\  zigferencer-dev bench-model SmolLM2-135M-Instruct-Q8_0 --runs 5
        \\  zigferencer-dev bench-model --prompt-tokens 512 --max-tokens 64 --json
        \\  zigferencer-dev bench-model --runs 1 --ignore-eos --logits-out ref.bin
        \\  zigferencer-dev bench-model --runs 1 --ignore-eos --force-tokens ref.bin \
        \\      --logits-out cand.bin
        \\
        ,
    };
    pub const docs = .{
        .prompt = args.Doc{ .group = "common", .text = "text to feed" },
        .max_tokens = args.Doc{
            .group = "common",
            .text = "the most tokens one run generates, at least 2",
        },
        .runs = args.Doc{
            .group = "common",
            .text = std.fmt.comptimePrint(
                "repeat for stddev, at most {d}",
                .{limits.bench_runs_max},
            ),
        },
        .chat = args.Doc{ .group = "common", .text = "apply the chat template of the model" },
        .json = args.Doc{
            .group = "common",
            .text = "machine-readable output (tools/gate.py).\n" ++
                "Each run adds itl_by_depth, the mean ITL per 512 KV positions.\n" ++
                "With drafts on, it counts and times draft rounds",
        },
        .prompt_tokens = args.Doc{
            .group = "prompt shape",
            .text = "synthesize N prompt tokens (TTFT-vs-N sweeps, overrides --prompt)",
        },
        .ignore_eos = args.Doc{
            .group = "prompt shape",
            .text = "use the full decode budget per run (clean ITL)",
        },
        .prefill_chunk = args.Doc{
            .group = "prompt shape",
            .text = std.fmt.comptimePrint(
                "prompt tokens prefilled per pass on a CPU runner, 0..{d}.\n" ++
                    "0 = one token per pass (the serve value 0 at one slot)",
                .{limits.max_prefill_chunk},
            ),
            .default = std.fmt.comptimePrint("{d}", .{limits.cpu_prefill_chunk}),
        },
        .logits_out = args.Doc{
            .group = "logits (compare-logits reads the files)",
            .text = "write the logits after the prefill and after every decode step to FILE",
            .value = "FILE",
        },
        .force_tokens = args.Doc{
            .group = "logits (compare-logits reads the files)",
            .text = "feed the ids of the logits file FILE in place of the argmax.\n" ++
                "The token hash still takes the argmax ids",
            .value = "FILE",
        },
        .draft_max = flags_mod.draft_max_doc,
        .profile_cpu_decode = args.Doc{
            .group = "profiling (cpu, trace build only: -Dtrace=true)",
            .text = "per-op CPU decode timer. Print the parallel and serial shares, exit",
        },
        .profile_prefill = args.Doc{
            .group = "profiling (qwen35 fused-GPU)",
            .text = "timestamp the last prefill chunk, per-stage GPU breakdown, exit",
        },
        .profile_decode = args.Doc{
            .group = "profiling (qwen35 fused-GPU)",
            .text = "prefill, then one timestamped decode step, exit",
        },
        .profile_after = args.Doc{
            .group = "profiling (qwen35 fused-GPU)",
            .text = "with --profile-decode: decode N steps untimed first, so the\n" ++
                "timestamped step runs on a warm GPU",
        },
        .expert_exchanges = args.Doc{
            .group = boot_resources.expert_frames_doc.group,
            .text = "on exchanges a host expert into a device frame after a step.\n" ++
                "off keeps the frames of the boot fill: each pick outside the\n" ++
                "device frames reads its host frame. Needs the expert frames",
        },
        .group_sets = args.Doc{
            .group = "gpu (fused-GPU build only)",
            .text = "the output sets of each grouped expert linear at a step of\n" ++
                "one row: 1, 2, 4, or 8. 0 takes the rule. A set count moves no bit",
            .value = "N",
            .default = "0",
        },
        .gpu_layers = args.Doc{
            .group = "gpu (fused-GPU build only)",
            .text = "pin N GPU layers, bench the hybrid split runner.\n" ++
                "auto puts the most layers on the GPU that the free VRAM holds",
        },
    };
};

/// The value of `--expert-exchanges`.
pub const ExpertExchanges = enum { on, off };

/// The KV shape a run executed under. Zero slots means no device KV plan, and the report skips it.
pub const PlanInfo = struct {
    n_slots: u32 = 0,
    window: u32 = 0,
    kv_mib: u64 = 0,
    kv_dtype: dtype.KvDtype = .f32,

    pub fn fromPlan(plan: kv_budget.KvPlan, kv_dtype: dtype.KvDtype) PlanInfo {
        return .{
            .n_slots = plan.n_slots,
            .window = plan.window,
            .kv_mib = plan.vram.kv / (1024 * 1024),
            .kv_dtype = kv_dtype,
        };
    }
};

/// One bucket of the ITL depth curve: the decode steps that wrote a position
/// in `pos .. pos + itl_bucket_positions`, and their summed wall time. With drafts on, a step is a
/// draft round at the position of its first row.
pub const DepthBucket = struct {
    pos: u32,
    steps: u32,
    ns: u64,

    pub fn meanMs(b: DepthBucket) f64 {
        std.debug.assert(b.steps > 0);

        return @as(f64, @floatFromInt(b.ns)) / @as(f64, @floatFromInt(b.steps)) / 1e6;
    }
};

/// The per-step decode times of one turn, summed per bucket of
/// `itl_bucket_positions`.
pub const DepthCurve = struct {
    pub const bucket_count = limits.max_model_ctx / itl_bucket_positions;
    comptime {
        std.debug.assert(limits.max_model_ctx % itl_bucket_positions == 0);
    }

    steps: [bucket_count]u32 = @splat(0),
    ns: [bucket_count]u64 = @splat(0),

    pub fn add(self: *DepthCurve, pos: u32, ns: u64) void {
        std.debug.assert(pos < limits.max_model_ctx);

        const i = pos / itl_bucket_positions;
        self.steps[i] += 1;
        self.ns[i] += ns;
    }

    /// The non-empty buckets in position order, in memory from `arena`.
    pub fn collect(self: *const DepthCurve, arena: Allocator) Allocator.Error![]const DepthBucket {
        var n: usize = 0;
        for (self.steps) |s| {
            n += @intFromBool(s > 0);
        }

        const out = try arena.alloc(DepthBucket, n);
        var k: usize = 0;
        for (self.steps, self.ns, 0..) |s, ns, i| {
            if (s == 0) continue;
            out[k] = .{ .pos = @as(u32, @intCast(i)) * itl_bucket_positions, .steps = s, .ns = ns };
            k += 1;
        }

        std.debug.assert(k == n);
        return out;
    }
};

pub const RunResult = struct {
    ttft_ms: f64,
    itl_ms: f64,
    /// Generated tokens over the whole turn, prefill included.
    tok_s: f64 = 0,
    tokens_hash: u64,
    tokens_generated: u32,
    itl_by_depth: []const DepthBucket,
    plan: PlanInfo = .{},
    host: step_stats.DecodeHost = .{},
    /// The drafts of each draft round of the runner, and the counts of its draft rounds.
    draft_max: u32 = 0,
    draft: step_stats.DraftCounts = .{},
};

// -- api --------------------------------------------------------------------

/// Load the model of `opt`, resolve its placement as `kind` for `input`, and call
/// `handler(Family, &bench, extra)` with the family entry of its architecture.
pub fn loadAndRun(
    ctx: context.Context,
    opt: Options,
    kind: resolve_mod.Kind,
    input: resolve_mod.Input,
    comptime handler: anytype,
    extra: anytype,
) !void {
    var opened = try boot_resources.openModel(ctx, opt.pub_name, kind, input);
    defer opened.loaded.close();

    // Hand the bench to the family.
    const bench: Bench = .{
        .ctx = ctx,
        .opt = opt,
        .model = opened.model,
        .loaded = &opened.loaded,
        .device_input = &opened.boot.device_input,
        .plan = &opened.boot.plan,
        .policy = opened.policy,
    };

    switch (opened.loaded.card.arch) {
        inline else => |arch| {
            if (comptime !family.hasCpuRunner(family.Of(arch))) return family.refuseNoRunner(arch);
            return handler(family.Of(arch), &bench, extra);
        },
    }
}

/// Refuse a bench whose prompt plus decode budget passes the sequence window.
pub fn requireSequenceFits(
    io: Io,
    prompt_len: usize,
    decode_len: u32,
    max_seq: u32,
) error{PromptTooLong}!void {
    if (prompt_len + decode_len <= max_seq) return;

    var buf: [256]u8 = undefined;
    var fw: Io.File.Writer = .initStreaming(.stderr(), io, &buf);

    fw.interface.print(
        "error: prompt {d} + decode {d} tokens passes the {d}-token window. " ++
            "Lower --prompt-tokens or --max-tokens\n",
        .{
            prompt_len, decode_len, max_seq,
        },
    ) catch {};

    fw.interface.flush() catch {};
    return error.PromptTooLong;
}

/// Synthesize `n` deterministic in-range token ids for a TTFT/ITL sweep.
pub fn synthPromptIds(arena: Allocator, n: u32, vocab: u32) ![]u32 {
    const ids = try arena.alloc(u32, n);
    for (ids, 0..) |*id, i| {
        id.* = @intCast((i * 131 + 7) % vocab);
    }

    return ids;
}

/// The row scratch of a CPU runner of this bench: the rule of the serve flag `--prefill-chunk`,
/// for the one slot of the bench and a pass with no decode row.
pub fn cpuPrefillRows(opt: Options) u32 {
    std.debug.assert(prefill_chunk.flagInRange(opt.prefill_chunk));

    const rule = prefill_chunk.fromFlag(opt.prefill_chunk, limits.cpu_prefill_chunk);
    const rows = prefill_chunk.stepRows(rule, 1, 0);
    std.debug.assert(rows >= 1);
    std.debug.assert(rows <= limits.max_prefill_chunk);
    return rows;
}

/// Refuse a flag set that this build cannot run. `bench-model` and `dispatch-list` call it.
pub fn refuseBadFlags(io: std.Io, opt: Options) !void {
    if (opt.runs == 0 or opt.runs > limits.bench_runs_max) {
        return args.fail(io, "--runs must be in 1..{d}", .{limits.bench_runs_max});
    }
    if (opt.max_tokens < 2) {
        return args.fail(io, "--max-tokens must be >= 2 (need at least 1 step for ITL)", .{});
    }
    if (!prefill_chunk.flagInRange(opt.prefill_chunk)) {
        return args.fail(io, prefill_chunk.flag_range_text, .{});
    }

    try refuseGpuFlags(io, opt);
    if (profileAfterProblem(opt)) |problem| return args.fail(io, "{s}", .{problem});
    try refuseCpuProfile(io, opt);
    try refuseLogitsFlags(io, opt);
}

// -- helpers ----------------------------------------------------------------

fn refuseGpuFlags(io: std.Io, opt: Options) error{UsageError}!void {
    const gpu_layers = opt.engine.gpu_layers;

    // The GPU runners size their own prefill chunk.
    if (use_fused and opt.prefill_chunk != null) {
        return args.fail(io, "--prefill-chunk is for the CPU runners", .{});
    }

    if (!use_fused) {
        const need_fused = "requires -Dops-backend=vulkan_fused";
        if (gpu_layers != null) return args.fail(io, "--gpu-layers " ++ need_fused, .{});

        // The device profilers read device timestamps.
        if (opt.profile_prefill) return args.fail(io, "--profile-prefill " ++ need_fused, .{});
        if (opt.profile_decode) return args.fail(io, "--profile-decode " ++ need_fused, .{});
    }

    if (groupSetsProblem(opt)) |problem| return args.fail(io, "{s}", .{problem});
    if (opt.expert_exchanges == .off and try frames_flags.budgetOf(io, opt.frames) == null) {
        return args.fail(io, "--expert-exchanges off needs the expert frames", .{});
    }
    if (try frames_flags.budgetOf(io, opt.frames) != null) {
        if (!use_fused) {
            return args.fail(io, "the expert frames require -Dops-backend=vulkan_fused", .{});
        }
        if (gpu_layers != null) {
            return args.fail(io, "the expert frames do not combine with --gpu-layers", .{});
        }
    }

    if (gpu_layers != null and (opt.profile_prefill or opt.profile_decode)) {
        return args.fail(
            io,
            "--gpu-layers benches the hybrid runner and does not combine with profile flags",
            .{},
        );
    }
}

/// The reason `opt` cannot run `--group-sets`, or null when it can. The fused bench checks that
/// the runner takes the count.
fn groupSetsProblem(opt: Options) ?[]const u8 {
    comptime std.debug.assert(limits.group_sets_max == 8);
    if (opt.group_sets == 0) return null;
    if (!use_fused) return "--group-sets requires -Dops-backend=vulkan_fused";
    if (opt.engine.gpu_layers != null) return "--group-sets does not combine with --gpu-layers";
    if (!std.math.isPowerOfTwo(opt.group_sets) or opt.group_sets > limits.group_sets_max) {
        return "--group-sets must be 0, 1, 2, 4, or 8";
    }
    return null;
}

/// The reason `opt` cannot run `--profile-after`, or null when it can. The fit in the window waits
/// for the runner.
fn profileAfterProblem(opt: Options) ?[]const u8 {
    if (opt.profile_after == 0) return null;
    if (!opt.profile_decode) return "--profile-after needs --profile-decode";
    if (opt.profile_prefill) return "--profile-after does not combine with --profile-prefill";
    return null;
}

/// A logits file holds one run of a fixed entry count, so both flags need one run that ignores EOS.
fn refuseLogitsFlags(io: std.Io, opt: Options) error{UsageError}!void {
    const flag = if (opt.logits_out != null)
        "--logits-out"
    else if (opt.force_tokens != null)
        "--force-tokens"
    else
        return;

    if (opt.runs != 1) return args.fail(io, "{s} needs --runs 1", .{flag});
    if (!opt.ignore_eos) return args.fail(io, "{s} needs --ignore-eos", .{flag});

    if (opt.profile_cpu_decode or opt.profile_prefill or opt.profile_decode) {
        return args.fail(io, "{s} does not combine with profile flags", .{flag});
    }
}

fn refuseCpuProfile(io: std.Io, opt: Options) !void {
    if (!opt.profile_cpu_decode) return;

    // The per-op CPU timer compiles into a trace build only, so a release
    // binary holds no clock read in the forward pass.
    if (!core_log.hot) {
        return args.fail(
            io,
            "--profile-cpu-decode requires a trace build (-Dtrace=true)",
            .{},
        );
    }

    if (use_fused) {
        writeStderr(
            io,
            "error: --profile-cpu-decode is for CPU backends (rebuild without -Druntime=vulkan)\n",
        );
        return error.UnsupportedArchForBackend;
    }
}

// -- tests ------------------------------------------------------------------

test "cpuPrefillRows: the serve rule of --prefill-chunk at one slot and no decode row" {
    const cases = [_]struct { flag: ?u32, want: u32 }{
        .{ .flag = null, .want = limits.cpu_prefill_chunk },
        .{ .flag = 0, .want = 1 },
        .{ .flag = 1, .want = 1 },
        .{ .flag = 128, .want = 128 },
        .{ .flag = limits.max_prefill_chunk, .want = limits.max_prefill_chunk },
    };
    for (cases) |c| {
        try std.testing.expectEqual(c.want, cpuPrefillRows(.{ .prefill_chunk = c.flag }));
    }
}

test "profileAfterProblem: the flag needs --profile-decode alone, and 0 always runs" {
    try std.testing.expectEqual(null, profileAfterProblem(.{}));
    try std.testing.expectEqual(null, profileAfterProblem(.{ .profile_prefill = true }));
    try std.testing.expectEqual(null, profileAfterProblem(.{
        .profile_decode = true,
        .profile_after = 32,
    }));
    try std.testing.expect(profileAfterProblem(.{ .profile_after = 1 }) != null);
    try std.testing.expect(profileAfterProblem(.{
        .profile_decode = true,
        .profile_prefill = true,
        .profile_after = 1,
    }) != null);
}

test "groupSetsProblem: 0 takes the rule, and a count is a power of two up to the bound" {
    try std.testing.expect(groupSetsProblem(.{}) == null);
    try std.testing.expect(groupSetsProblem(.{ .group_sets = 3 }) != null);
    try std.testing.expect(groupSetsProblem(.{ .group_sets = 16 }) != null);
    for ([_]u32{ 1, 2, 4, 8 }) |n| {
        const problem = groupSetsProblem(.{ .group_sets = n });
        try std.testing.expectEqual(!use_fused, problem != null);
    }
}

test "refuseBadFlags: --expert-exchanges off needs the expert frames" {
    const io = std.testing.io;
    try refuseBadFlags(io, .{});
    const off: Options = .{ .expert_exchanges = .off };
    try std.testing.expectError(error.UsageError, refuseBadFlags(io, off));
    if (use_fused) {
        try refuseBadFlags(io, .{ .expert_exchanges = .off, .frames = .{ .expert_frames = "4" } });
    }
}

test "DepthCurve: bucket steps and nanoseconds sum to the stream totals exactly" {
    // Positions span the whole engine bound. A stream holds at most 8192
    // steps, so the test stays fast.
    const max_len: u32 = 8192;
    var prng: std.Random.DefaultPrng = .init(0x1d_b0c4e7);
    const rand = prng.random();
    var round: u32 = 0;
    while (round < 64) : (round += 1) {
        var curve: DepthCurve = .{};
        var seen: [DepthCurve.bucket_count]bool = @splat(false);
        // A decode writes consecutive positions, so most streams walk. A few
        // jump at random to reach every bucket boundary.
        const walk = rand.boolean();
        const len = rand.uintAtMost(u32, max_len);
        var pos = rand.uintLessThan(u32, limits.max_model_ctx);
        var total_ns: u64 = 0;
        var i: u32 = 0;
        while (i < len) : (i += 1) {
            pos = if (walk) (pos + 1) % limits.max_model_ctx else rand.uintLessThan(
                u32,
                limits.max_model_ctx,
            );
            const ns = rand.uintAtMost(u64, 2_000_000_000);
            curve.add(pos, ns);
            seen[pos / itl_bucket_positions] = true;
            total_ns += ns;
        }

        const buckets = try curve.collect(std.testing.allocator);
        defer std.testing.allocator.free(buckets);

        var steps_sum: u64 = 0;
        var ns_sum: u64 = 0;
        var n_seen: usize = 0;
        for (seen) |b| {
            n_seen += @intFromBool(b);
        }

        try std.testing.expectEqual(n_seen, buckets.len);
        for (buckets, 0..) |b, k| {
            try std.testing.expect(b.steps > 0);
            try std.testing.expectEqual(@as(u32, 0), b.pos % itl_bucket_positions);
            try std.testing.expect(seen[b.pos / itl_bucket_positions]);
            if (k > 0) {
                try std.testing.expect(buckets[k - 1].pos < b.pos);
            }

            steps_sum += b.steps;
            ns_sum += b.ns;
        }

        try std.testing.expectEqual(@as(u64, len), steps_sum);
        try std.testing.expectEqual(total_ns, ns_sum);
    }
}

test "DepthCurve: the first and the last position of the engine bound land in the end buckets" {
    var curve: DepthCurve = .{};
    curve.add(0, 3);
    curve.add(limits.max_model_ctx - 1, 5);
    const buckets = try curve.collect(std.testing.allocator);
    defer std.testing.allocator.free(buckets);

    try std.testing.expectEqual(@as(usize, 2), buckets.len);
    try std.testing.expectEqual(@as(u32, 0), buckets[0].pos);
    try std.testing.expectEqual(@as(u64, 3), buckets[0].ns);
    try std.testing.expectEqual(limits.max_model_ctx - itl_bucket_positions, buckets[1].pos);
    try std.testing.expectEqual(@as(u64, 5), buckets[1].ns);
}
