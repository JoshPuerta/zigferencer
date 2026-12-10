//! Output formatting for the bench-model command: the result values of `bench_model_common` as the
//! human table and the single-line JSON.

const std = @import("std");
const zigferencer = @import("zigferencer");
const Io = std.Io;
const build_options = @import("build_options");

const thread_policy = zigferencer.thread_policy;
const limits = zigferencer.limits;
const assert = std.debug.assert;
const step_stats = zigferencer.step_stats;
const context = zigferencer.cli.context;
const common = @import("bench_model_common.zig");
const RunResult = common.RunResult;
const PlanInfo = common.PlanInfo;
const DepthBucket = common.DepthBucket;

// -- types ------------------------------------------------------------------

const Stats = struct { mean: f64, stddev: f64, min: f64, max: f64 };

// -- api --------------------------------------------------------------------

pub fn printTable(
    w: *Io.Writer,
    model_name: []const u8,
    prompt: []const u8,
    prompt_tokens: usize,
    decode_len: u32,
    results: []const RunResult,
    policy: thread_policy.Policy,
) !void {
    // Print the run header.
    try w.print("model:    {s}\n", .{model_name});
    try w.print("backend:  {s}\n", .{build_options.ops_backend});
    const input = zigferencer.q8_input.bootText(build_options.use_vulkan_fused_ops);
    try w.print("matmul input: {s}\n", .{input});
    try w.print(
        "threads:  {d}  (min_parallel_flops={d})\n",
        .{ policy.n_threads, policy.min_parallel_flops },
    );
    try w.print("prompt:   {s}  ({d} tokens)\n", .{ prompt, prompt_tokens });
    try printPlan(w, results[0].plan);
    try w.print("decode:   {d} tokens, {d} run(s)\n", .{ decode_len, results.len });

    // Print one line per run.
    try w.writeAll("\n");
    try w.print(
        "{s:>4}  {s:>10}  {s:>10}  {s:>10}  {s}\n",
        .{ "run", "ttft_ms", "itl_ms", "tokens", "tokens_hash" },
    );
    for (results, 0..) |r, i| {
        try w.print(
            "{d:>4}  {d:>10.3}  {d:>10.3}  {d:>10}  0x{x:0>16}\n",
            .{ i + 1, r.ttft_ms, r.itl_ms, r.tokens_generated, r.tokens_hash },
        );
    }

    // Print the spread across the runs.
    const ts = statsOfField(results, .ttft_ms);
    const is = statsOfField(results, .itl_ms);
    const rs = statsOfField(results, .tok_s);
    try w.writeAll("\n");
    try w.print(
        "ttft_ms:  mean={d:.3}  stddev={d:.3}  min={d:.3}  max={d:.3}\n",
        .{ ts.mean, ts.stddev, ts.min, ts.max },
    );
    try w.print(
        "itl_ms:   mean={d:.3}  stddev={d:.3}  min={d:.3}  max={d:.3}\n",
        .{ is.mean, is.stddev, is.min, is.max },
    );
    try w.print(
        "tok_s:    mean={d:.3}  stddev={d:.3}  min={d:.3}  max={d:.3}  " ++
            "(whole turn, with prefill)\n",
        .{ rs.mean, rs.stddev, rs.min, rs.max },
    );
    try printHostSteps(w, results);
    try printDrafts(w, results);

    // Check that every run of one binary produced the same hash.
    var all_match: bool = true;
    for (results[1..]) |r| {
        if (r.tokens_hash != results[0].tokens_hash) {
            all_match = false;
        }
    }

    try w.print(
        "determinism: {s}\n",
        .{if (all_match) "ok (all runs identical)" else "DIVERGED (runs disagree, which is a bug)"},
    );

    try w.flush();
}

pub fn printJson(
    w: *Io.Writer,
    model_name: []const u8,
    prompt_tokens: usize,
    decode_len: u32,
    results: []const RunResult,
    policy: thread_policy.Policy,
) !void {
    std.debug.assert(results.len > 0);

    // Open the object with the run parameters.
    try w.print(
        \\{{"model":"{s}","backend":"{s}","threads":{d},"min_parallel_flops":{d},"prompt_tokens":{d},"decode_len":{d},"runs":[
    ,
        .{
            model_name,
            build_options.ops_backend,
            policy.n_threads,
            policy.min_parallel_flops,
            prompt_tokens,
            decode_len,
        },
    );
    // Write one member per run.
    for (results, 0..) |r, i| {
        if (i > 0) {
            try w.writeAll(",");
        }

        try w.print(
            "{{\"ttft_ms\":{d:.3},\"itl_ms\":{d:.3},\"tok_s\":{d:.3}," ++
                "\"tokens_generated\":{d},\"tokens_hash\":\"0x{x:0>16}\",",
            .{
                r.ttft_ms, r.itl_ms, r.tok_s, r.tokens_generated, r.tokens_hash,
            },
        );
        try printDepthJson(w, r.itl_by_depth, r.draft_max > 0);
        try w.writeAll(",");
        try printDraftJson(w, r.draft_max, r.draft);
        try w.writeAll("}");
    }

    // Close with the KV plan, which all runs share. The key is always present, and zeros mean none.
    const plan = results[0].plan;
    try w.print(
        "],\"kv_plan\":{{\"n_slots\":{d},\"window\":{d},\"kv_mib\":{d},\"kv_dtype\":\"{t}\"}}}}\n",
        .{
            plan.n_slots, plan.window, plan.kv_mib, plan.kv_dtype,
        },
    );
    try w.flush();
}

// -- helpers ----------------------------------------------------------------

/// The host steps of the decode step, one line each, merged over the runs, then the ring counts.
/// A build with no fused runner prints nothing.
fn printHostSteps(w: *Io.Writer, results: []const RunResult) !void {
    var host: step_stats.DecodeHost = .{};
    for (results) |r| {
        host.merge(r.host);
    }

    if (!host.hasDevice()) return;

    inline for (std.meta.fields(step_stats.DecodeHost)) |f| {
        if (f.type != step_stats.Stat) continue;
        const s = @field(host, f.name);
        try w.print(
            "host_" ++ f.name ++ "_ms: avg={d:.3}  max={d:.3}  n={d}\n",
            .{ s.avgMs(), s.maxMs(), s.count },
        );
    }

    const r = host.ring;
    try w.print(
        "host_ring: hits={d}  misses={d}  speculated={d}  wasted={d}\n",
        .{ r.hits, r.misses, r.speculated, r.wasted },
    );

    // The stage reads the mapped file, so run 1 against a later run shows the cold pages.
    if (results.len < 2) return;
    try w.print("host_stage_ms by run:", .{});
    for (results, 1..) |run, i| {
        const stage = run.host.stage;
        try w.print("  {d}: avg={d:.3} max={d:.3}", .{ i, stage.avgMs(), stage.maxMs() });
    }
    try w.print("\n", .{});
}

/// The draft rounds of every run, merged, in three lines. A plain run prints nothing. The `itl_ms`
/// lines above give the time for each token, because a draft round steps one position a token.
/// The draft-step time over the decode time gives the share of the block in the decode.
fn printDrafts(w: *Io.Writer, results: []const RunResult) !void {
    const draft_max = results[0].draft_max;
    if (draft_max == 0) return;

    var counts: step_stats.DraftCounts = .{};
    for (results) |r| {
        assert(r.draft_max == draft_max);
        counts.merge(r.draft);
    }

    try w.print(
        "drafts:   max {d}  draft_rounds={d}  drafts={d}  matched={d}  match_rate={d:.3}  " ++
            "tokens_per_draft_round={d:.3}\n",
        .{
            draft_max,
            counts.draft_rounds,
            counts.drafts,
            counts.matched,
            matchRate(counts),
            tokensPerRound(counts),
        },
    );
    try w.writeAll("matched:  ");
    for (counts.matched_at[0..draft_max], 1..) |m, i| {
        try w.print("draft {d}={d}{s}", .{ i, m, if (i < draft_max) "  " else "\n" });
    }

    const s = counts.draft_step;
    try w.print(
        "draft_step_ms: total={d:.3}  per_step={d:.3}  steps={d}\n",
        .{ s.sumMs(), s.avgMs(), s.count },
    );
}

/// The draft rounds of one run as one JSON member. A plain run holds zeros and an empty list.
fn printDraftJson(w: *Io.Writer, draft_max: u32, counts: step_stats.DraftCounts) !void {
    assert(draft_max <= limits.max_draft_rows);
    if (draft_max == 0) assert(counts.draft_rounds == 0);

    try w.print(
        "\"drafts\":{{\"draft_max\":{d},\"draft_rounds\":{d},\"drafts\":{d},\"matched\":{d}," ++
            "\"matched_at\":[",
        .{ draft_max, counts.draft_rounds, counts.drafts, counts.matched },
    );
    for (counts.matched_at[0..draft_max], 0..) |m, i| {
        if (i > 0) {
            try w.writeAll(",");
        }

        try w.print("{d}", .{m});
    }

    const s = counts.draft_step;
    try w.print(
        "],\"match_rate\":{d:.3},\"tokens_per_draft_round\":{d:.3},\"draft_steps\":{d}," ++
            "\"draft_step_ms\":{d:.3},\"draft_step_ms_per_step\":{d:.3}}}",
        .{ matchRate(counts), tokensPerRound(counts), s.count, s.sumMs(), s.avgMs() },
    );
}

/// The matched share of the drafts. Zero with no draft.
fn matchRate(c: step_stats.DraftCounts) f64 {
    if (c.drafts == 0) return 0;
    return @as(f64, @floatFromInt(c.matched)) / @as(f64, @floatFromInt(c.drafts));
}

/// The emitted tokens of a draft round: the pick of the pending row and one for each match.
fn tokensPerRound(c: step_stats.DraftCounts) f64 {
    if (c.draft_rounds == 0) return 0;
    const tokens = c.draft_rounds + c.matched;
    return @as(f64, @floatFromInt(tokens)) / @as(f64, @floatFromInt(c.draft_rounds));
}

/// The ITL depth curve as one JSON member. The keys avoid `itl_ms` and `ttft_ms`, because the
/// sweep scripts grep every match of those. The sink gets one time for each verify run, so with
/// `draft_rounds` set each bucket counts draft rounds, and `mean_ms` is the mean of a draft round.
fn printDepthJson(w: *Io.Writer, buckets: []const DepthBucket, draft_rounds: bool) !void {
    const count_key = if (draft_rounds) "draft_rounds" else "steps";
    try w.writeAll("\"itl_by_depth\":[");
    for (buckets, 0..) |b, i| {
        if (i > 0) {
            try w.writeAll(",");
        }

        try w.print(
            "{{\"pos\":{d},\"{s}\":{d},\"mean_ms\":{d:.3}}}",
            .{ b.pos, count_key, b.steps, b.meanMs() },
        );
    }

    try w.writeAll("]");
}

/// The KV shape of the run. Zero slots mean no device KV plan, and the header names the dtype only.
fn printPlan(w: *Io.Writer, plan: PlanInfo) !void {
    if (plan.n_slots == 0) {
        try w.print("kv dtype: {t}\n", .{plan.kv_dtype});
    } else {
        try w.print(
            "kv plan:  {d} slots x {d} window{s} = {d} MiB\n",
            .{ plan.n_slots, plan.window, plan.kv_dtype.planToken(), plan.kv_mib },
        );
    }
}

/// Mean, stddev, min and max of one f64 field across the runs. A non-f64 `field` fails to compile.
fn statsOfField(results: []const RunResult, comptime field: std.meta.FieldEnum(RunResult)) Stats {
    std.debug.assert(results.len > 0);

    const name = @tagName(field);
    var sum: f64 = 0;
    var lo: f64 = @field(results[0], name);
    var hi: f64 = lo;
    for (results) |r| {
        const v: f64 = @field(r, name);
        sum += v;
        if (v < lo) {
            lo = v;
        }

        if (v > hi) {
            hi = v;
        }
    }

    const mean = sum / @as(f64, @floatFromInt(results.len));
    var sq: f64 = 0;
    for (results) |r| {
        const v: f64 = @field(r, name);
        sq += (v - mean) * (v - mean);
    }

    const variance = sq / @as(f64, @floatFromInt(results.len));
    return .{ .mean = mean, .stddev = @sqrt(variance), .min = lo, .max = hi };
}

// -- tests ------------------------------------------------------------------

const json_test_bytes = 256;
const empty_test_bytes = 32;
const steps_test_bytes = 512;

test "printDepthJson: one member on one line, no key the sweep scripts grep" {
    var buf: [json_test_bytes]u8 = undefined;
    var w: Io.Writer = .fixed(&buf);
    const buckets = [_]DepthBucket{
        .{ .pos = 0, .steps = 4, .ns = 10_000_000 },
        .{ .pos = 512, .steps = 2, .ns = 7_000_000 },
    };
    try printDepthJson(&w, &buckets, false);
    const out = w.buffered();
    try std.testing.expectEqualStrings(
        \\"itl_by_depth":[{"pos":0,"steps":4,"mean_ms":2.500},{"pos":512,"steps":2,"mean_ms":3.500}]
    , out);
    try std.testing.expect(std.mem.find(u8, out, "\"itl_ms\":") == null);
    try std.testing.expect(std.mem.find(u8, out, "\"ttft_ms\":") == null);
    try std.testing.expect(std.mem.findScalar(u8, out, '\n') == null);

    var empty_buf: [empty_test_bytes]u8 = undefined;
    var empty: Io.Writer = .fixed(&empty_buf);
    try printDepthJson(&empty, &.{}, false);
    try std.testing.expectEqualStrings("\"itl_by_depth\":[]", empty.buffered());

    // With drafts on, each bucket names its count as draft rounds.
    var rounds_buf: [json_test_bytes]u8 = undefined;
    var rounds: Io.Writer = .fixed(&rounds_buf);
    try printDepthJson(&rounds, buckets[0..1], true);
    try std.testing.expectEqualStrings(
        \\"itl_by_depth":[{"pos":0,"draft_rounds":4,"mean_ms":2.500}]
    , rounds.buffered());
}

test "printHostSteps: merged host steps print one line each, an untimed run prints none" {
    var rr: RunResult = .{
        .ttft_ms = 0,
        .itl_ms = 0,
        .tokens_hash = 0,
        .tokens_generated = 0,
        .itl_by_depth = &.{},
    };
    var buf: [steps_test_bytes]u8 = undefined;
    var w: Io.Writer = .fixed(&buf);
    try printHostSteps(&w, &.{rr});
    try std.testing.expectEqual(@as(usize, 0), w.buffered().len);

    rr.host.record.add(1_000_000);
    rr.host.record.add(3_000_000);
    var rr2 = rr;
    rr2.host.argmax.add(500_000);
    try printHostSteps(&w, &.{ rr, rr2 });
    const out = w.buffered();
    try std.testing.expect(
        std.mem.find(u8, out, "host_record_ms: avg=2.000  max=3.000  n=4\n") != null,
    );
    try std.testing.expect(
        std.mem.find(u8, out, "host_argmax_ms: avg=0.500  max=0.500  n=1\n") != null,
    );
    try std.testing.expect(
        std.mem.find(u8, out, "host_wait_ms: avg=0.000  max=0.000  n=0\n") != null,
    );
    try std.testing.expect(
        std.mem.find(u8, out, "host_ring: hits=0  misses=0  speculated=0  wasted=0\n") != null,
    );
    try std.testing.expect(std.mem.find(u8, out, "host_stage_ms: avg=0.000  max=0.000") != null);
    try std.testing.expect(std.mem.find(u8, out, "host_stage_ms by run:  1: avg=0.000") != null);

    w = .fixed(&buf);
    rr.host.ring = .{ .hits = 31, .misses = 1, .speculated = 32, .wasted = 1 };
    try printHostSteps(&w, &.{rr});
    try std.testing.expect(
        std.mem.find(
            u8,
            w.buffered(),
            "host_ring: hits=31  misses=1  speculated=32  wasted=1\n",
        ) != null,
    );
}

test "printDraftJson: the counts, one matched entry for each draft index, and zeros when plain" {
    var buf: [json_test_bytes]u8 = undefined;
    var w: Io.Writer = .fixed(&buf);
    var counts: step_stats.DraftCounts = .{};
    counts.add(3, 3);
    counts.add(3, 1);
    counts.add(2, 0);
    counts.add(3, 2);
    counts.draft_step.add(2_000_000);
    counts.draft_step.add(4_000_000);
    try printDraftJson(&w, 3, counts);
    try std.testing.expectEqualStrings(
        \\"drafts":{"draft_max":3,"draft_rounds":4,"drafts":11,"matched":6,"matched_at":[3,2,1],"match_rate":0.545,"tokens_per_draft_round":2.500,"draft_steps":2,"draft_step_ms":6.000,"draft_step_ms_per_step":3.000}
    , w.buffered());
    try std.testing.expect(std.mem.find(u8, w.buffered(), "\"itl_ms\":") == null);

    var plain: Io.Writer = .fixed(&buf);
    try printDraftJson(&plain, 0, .{});
    try std.testing.expectEqualStrings(
        \\"drafts":{"draft_max":0,"draft_rounds":0,"drafts":0,"matched":0,"matched_at":[],"match_rate":0.000,"tokens_per_draft_round":0.000,"draft_steps":0,"draft_step_ms":0.000,"draft_step_ms_per_step":0.000}
    , plain.buffered());
}

test "printJson: each run holds its draft member, and the line parses as JSON" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();

    var out: Io.Writer.Allocating = .init(arena_state.allocator());
    var r: RunResult = .{
        .ttft_ms = 1,
        .itl_ms = 2,
        .tokens_hash = 0x9192f7aec927fc36,
        .tokens_generated = 16,
        .itl_by_depth = &.{},
        .draft_max = 3,
    };
    r.draft.add(3, 2);
    r.draft.draft_step.add(5_000_000);
    try printJson(&out.writer, "m", 5, 16, &.{ r, r }, .{ .n_threads = 1 });

    const line = out.written();
    const parsed = try std.json.parseFromSlice(std.json.Value, arena_state.allocator(), line, .{});
    const runs = parsed.value.object.get("runs").?.array.items;
    try std.testing.expectEqual(@as(usize, 2), runs.len);
    for (runs) |run| {
        const d = run.object.get("drafts").?.object;
        try std.testing.expectEqual(@as(i64, 3), d.get("draft_max").?.integer);
        try std.testing.expectEqual(@as(i64, 2), d.get("matched").?.integer);
        try std.testing.expectEqual(@as(usize, 3), d.get("matched_at").?.array.items.len);
        try std.testing.expectEqual(@as(i64, 1), d.get("draft_steps").?.integer);
        try std.testing.expectEqual(@as(f64, 5), d.get("draft_step_ms").?.float);
    }
}

test "printDrafts: a run with drafts prints the counts, the matches, and the draft-step time" {
    var buf: [512]u8 = undefined;
    var w: Io.Writer = .fixed(&buf);
    var r: RunResult = .{
        .ttft_ms = 1,
        .itl_ms = 2,
        .tokens_hash = 0,
        .tokens_generated = 16,
        .itl_by_depth = &.{},
        .draft_max = 2,
    };
    r.draft.add(2, 1);
    r.draft.draft_step.add(3_000_000);
    r.draft.draft_step.add(1_000_000);
    try printDrafts(&w, &.{ r, r });
    try std.testing.expectEqualStrings(
        "drafts:   max 2  draft_rounds=2  drafts=4  matched=2  match_rate=0.500  " ++
            "tokens_per_draft_round=2.000\n" ++
            "matched:  draft 1=2  draft 2=0\n" ++
            "draft_step_ms: total=8.000  per_step=2.000  steps=4\n",
        w.buffered(),
    );

    // A plain run prints no line.
    var plain: Io.Writer = .fixed(&buf);
    r.draft_max = 0;
    r.draft = .{};
    try printDrafts(&plain, &.{r});
    try std.testing.expectEqual(@as(usize, 0), plain.buffered().len);
}
