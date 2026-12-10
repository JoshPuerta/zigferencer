//! The whole-model GPU path of `bench-model`, on a fused build. Every run shares
//! one runner, so the weights upload once.
//!
//! Comptime. `FramesSum` gives the counter type of a runner with expert frames, and `?void` for
//! a runner without them, so one profile path serves every family.

const std = @import("std");
const zigferencer = @import("zigferencer");
const Io = std.Io;
const build_options = @import("build_options");

const common = @import("bench_model_common.zig");
const exec = @import("bench_model_exec.zig");
const boot_resources = zigferencer.cli.boot_resources;
const boot_lines = zigferencer.cli.boot_lines;
const vocab_mod = zigferencer.vocab;
const sampler = zigferencer.sampler;
const generate = zigferencer.generate;
const vulkan_ctx_mod = zigferencer.vulkan_ctx;
const draft_round = zigferencer.draft_round;
const limits = zigferencer.limits;
const StepRow = zigferencer.step_row.StepRow;
const device_placement = zigferencer.resolve.device_placement;
const frames_flags = @import("../expert_frames_flags.zig");

comptime {
    if (!build_options.use_vulkan_fused_ops) {
        @compileError("dev/bench_model/bench_model_fused.zig was included in a non-fused build.");
    }
}

const Bench = common.Bench;

// -- constants --------------------------------------------------------------

const profile_tag_bytes = 40;

// -- api --------------------------------------------------------------------

pub fn bench(comptime Family: type, b: *const Bench) !void {
    const ctx = b.ctx;
    const opt = b.opt;
    const kv_dtype = b.kvDtype();

    const ctxp = try boot_resources.openDevice(ctx);
    defer ctxp.deinit();

    const f = try place(b, ctxp);
    const drafts = b.plan.drafts;
    const draft_rows = boot_resources.fusedDraftRows(
        Family,
        b.loaded,
        kv_dtype,
        drafts,
        f.plan,
        ctxp,
        false,
    );
    const budget = try frames_flags.budgetOf(ctx.io, opt.frames);
    var frames = try frames_flags.runnerOption(Family.Fused, ctx.io, f.frames, budget);
    if (comptime boot_resources.FramesOptionOf(Family.Fused) != void) {
        if (frames) |*option| {
            option.exchanges = opt.expert_exchanges == .on;
        }
    }
    const runner = try boot_resources.initFused(
        Family.Fused,
        ctx.gpa,
        ctxp,
        b.loaded,
        f.plan,
        kv_dtype,
        draft_rows,
        frames,
    );
    defer runner.deinit();
    try setGroupSets(runner, ctx.io, opt.group_sets);
    // The counters of the expert frames follow the report of the runs or of the profile.
    defer if (frames != null) printFrames(runner, ctx.io);

    const v = try vocab_mod.buildFromParsed(ctx.arena, b.loaded.parsed);
    const prompt_ids = try exec.promptIds(b, &v, runner.max_seq);

    if (comptime Family.fused_warmup) {
        try warmup(runner, ctx.io, opt, prompt_ids);
    } else {
        if (opt.profile_prefill) return profileLastChunk(runner, ctx.io, prompt_ids);
        if (opt.profile_decode) {
            return profileOneStep(runner, ctx.io, prompt_ids, opt.profile_after);
        }
    }

    const turn = exec.turnOf(b, &v, prompt_ids);
    const plan = common.PlanInfo.fromPlan(f.plan, kv_dtype);
    return exec.runSeries(runner, b, turn, plan, false);
}

/// Resolve the whole-model placement on `ctxp` and log it. The runner takes its plan. The caller
/// logs the draft line of its runner.
pub fn place(b: *const Bench, ctxp: *vulkan_ctx_mod.Context) !device_placement.Fused {
    const f = try boot_resources.fusedOn(b.ctx.io, b.device_input, ctxp);
    _ = try boot_lines.logFused(b.ctx.io, b.model.pub_name, f, true, false, b.kvDtype());
    return f;
}

// -- helpers ----------------------------------------------------------------

/// Print the counters of the expert frames. A failed write of a report line is not a failure of
/// the bench, and this runs in a `defer`.
fn printFrames(runner: anytype, io: Io) void {
    if (comptime @hasDecl(std.meta.Child(@TypeOf(runner)), "printFrames")) {
        var buf: [256]u8 = undefined;
        var fw: Io.File.Writer = .initStreaming(.stdout(), io, &buf);
        runner.printFrames(&fw.interface) catch {};
        fw.interface.flush() catch {};
    }
}

/// Give the `--group-sets` count to a runner that takes it, or refuse it.
fn setGroupSets(runner: anytype, io: Io, group_sets: u32) error{UsageError}!void {
    if (group_sets == 0) return;
    const Runner = std.meta.Child(@TypeOf(runner));
    if (comptime !@hasField(Runner, "decode_group_sets")) {
        const text = "--group-sets: this runner takes no count of output sets";
        return zigferencer.cli.args.fail(io, text, .{});
    }
    runner.decode_group_sets = group_sets;
}

/// The counter sum of the expert frames of a runner: optional, or `?void` for a runner without
/// expert frames.
fn FramesSum(comptime RunnerPtr: type) type {
    const Runner = std.meta.Child(RunnerPtr);
    if (!@hasDecl(Runner, "framesTotal")) return ?void;
    return @typeInfo(@TypeOf(Runner.framesTotal)).@"fn".return_type.?;
}

fn framesSum(runner: anytype) FramesSum(@TypeOf(runner)) {
    if (comptime FramesSum(@TypeOf(runner)) == ?void) return null;
    return runner.framesTotal();
}

/// Print the frame counters of one profiled step: the change of the sum since `before`. So the
/// `frame_exchange` line of the table has its exchange count. A failed write of a report line is
/// not a failure of the bench.
fn printStepFrames(runner: anytype, io: Io, before: FramesSum(@TypeOf(runner))) void {
    if (comptime FramesSum(@TypeOf(runner)) == ?void) return;
    const start = before orelse return;
    const step = runner.framesTotal().?.since(start);
    var buf: [256]u8 = undefined;
    var fw: Io.File.Writer = .initStreaming(.stdout(), io, &buf);
    fw.interface.print("expert frames step: {f}\n", .{step}) catch {};
    fw.interface.flush() catch {};
}

/// One prefill chunk and one decode step before the timed runs. The two profile
/// flags print the stage breakdown of these dispatches, and the runs follow.
fn warmup(runner: anytype, io: Io, opt: common.Options, prompt_ids: []const u32) !void {
    if (!opt.profile_prefill and !opt.profile_decode) {
        return exec.warmup(runner, prompt_ids);
    }

    const chunk = @min(prompt_ids.len, @as(usize, runner.prefill_batch_max));
    const last_id = prompt_ids[prompt_ids.len - 1];

    if (opt.profile_prefill) {
        const before = framesSum(runner);
        try runner.profilePrefill(io, prompt_ids[0..chunk], 0, "warmup");
        printStepFrames(runner, io, before);
    } else {
        _ = try runner.prefillBatch(prompt_ids[0..chunk], 0);
    }

    if (opt.profile_decode) {
        const pos: u32 = @intCast(chunk);
        const token = try decodeUntimed(runner, io, last_id, pos, opt.profile_after);
        const before = framesSum(runner);
        try runner.profileStep(io, token, pos + opt.profile_after, "warmup");
        printStepFrames(runner, io, before);
    } else {
        _ = try runner.step(last_id, @intCast(chunk));
    }
}

/// Prefill every chunk but the last, then profile the last one, so a long prompt
/// profiles the chunk at its full depth. Profiling mutates the runner state, so
/// no decode follows.
fn profileLastChunk(runner: anytype, io: Io, prompt_ids: []const u32) !void {
    const batch_max: usize = runner.prefill_batch_max;
    const last_len = prompt_ids.len - (prompt_ids.len - 1) / batch_max * batch_max;
    const last_start = prompt_ids.len - last_len;
    std.debug.assert(last_len >= 1);
    std.debug.assert(last_len <= batch_max);

    var pos: usize = 0;
    while (pos < last_start) : (pos += batch_max) {
        try runner.prefillBatchNoLogits(prompt_ids[pos..][0..batch_max], @intCast(pos));
    }

    std.debug.assert(pos == last_start);

    var tag_buffer: [profile_tag_bytes]u8 = undefined;
    const tag = std.fmt.bufPrint(
        &tag_buffer,
        "profile from {d}",
        .{last_start},
    ) catch unreachable;
    const before = framesSum(runner);
    try runner.profilePrefill(io, prompt_ids[last_start..], @intCast(last_start), tag);
    printStepFrames(runner, io, before);
}

/// Prefill the prompt, which gives a realistic position and a populated KV and
/// state. Decode `after` steps untimed, then profile one decode step. A runner with drafting on
/// profiles one draft round in its place.
fn profileOneStep(runner: anytype, io: Io, prompt_ids: []const u32, after: u32) !void {
    const prefilled = try generate.prefillChunks(runner, prompt_ids);
    const pos = prefilled.pos;
    const token = try decodeUntimed(runner, io, sampler.greedy(prefilled.last_logits), pos, after);
    const Runner = std.meta.Child(@TypeOf(runner));
    if (comptime zigferencer.runner_surface.hasDraftEntries(Runner)) {
        if (runner.draft_rows_max > 0) return profileDraftRound(runner, io, token, pos + after);
    }

    const before = framesSum(runner);
    try runner.profileStep(io, token, pos + after, "profile");
    printStepFrames(runner, io, before);
}

/// Profile one draft round from the pending `token` at `pos`: the draft steps, the verify step,
/// and the commit of the drafts that the trunk picks match. One table sums their submits, with
/// the draft steps, the block part of the verify step, and the commit each on one line.
fn profileDraftRound(runner: anytype, io: Io, token: u32, pos: u32) !void {
    std.debug.assert(pos < runner.max_seq);

    const count = draft_round.draftCount(.{
        .draft_max = runner.draft_rows_max,
        .window_left = runner.max_seq - pos,
        .emit_left = draft_round.emit_unbounded,
    });
    try runner.profileBegin();
    errdefer runner.profileCancel();

    // Draft with the block, as the draft loop of `generate.decode` does.
    var drafts: [limits.max_draft_rows]u32 = undefined;
    var rows: [1 + limits.max_draft_rows]StepRow = undefined;
    rows[0] = .{ .slot = 0, .token = token, .pos = pos, .want_logits = true };
    var k: u32 = 0;
    var fed = token;
    while (k < count) : (k += 1) {
        const logits = if (k == 0)
            try runner.draftStep(0, fed, pos, .last_hidden)
        else
            try runner.draftStep(0, fed, pos + k, .chained);
        sampler.checkLogits(logits) catch break;
        fed = sampler.greedy(logits);
        drafts[k] = fed;
        rows[1 + k] = .{
            .slot = 0,
            .token = fed,
            .pos = pos + 1 + k,
            .want_logits = true,
            .draft = true,
        };
    }

    // Verify, match each pick against its draft, and commit the matched rows.
    try runner.stepBatch(rows[0 .. 1 + k]);
    const vocab = runner.card.vocab_size;
    var m: draft_round.Match = .{};
    while (!m.done) {
        const i = m.taken;
        const pick = sampler.greedy(runner.logits[i * vocab ..][0..vocab]);
        const draft = if (i < k) drafts[i] else draft_round.no_draft;
        m = draft_round.onToken(m, k, draft, pick, true);
    }

    const matched = m.taken - 1;
    try runner.commitDrafts(0, matched);
    try runner.profileEnd(io, "[{t} draft round profile] pos={d} drafts={d} matched={d}", .{
        runner.card.arch,
        pos,
        k,
        matched,
    });
}

/// Decode `after` greedy steps from `token` at `pos`, and return the token of the next step. That
/// step writes position `pos + after`, so a count past the window fails before any step.
fn decodeUntimed(runner: anytype, io: Io, token: u32, pos: u32, after: u32) !u32 {
    const window: u32 = runner.max_seq;
    if (@as(u64, pos) + after >= window) {
        return zigferencer.cli.args.fail(
            io,
            "--profile-after {d} does not fit: the profiled step lands at position {d}, and " ++
                "the window holds {d} positions",
            .{ after, @as(u64, pos) + after, window },
        );
    }

    var next = token;
    for (0..after) |i| {
        next = sampler.greedy(try runner.step(next, pos + @as(u32, @intCast(i))));
    }

    return next;
}
