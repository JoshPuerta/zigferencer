//! The host path of `bench-model`: the CPU backends. Each run builds a fresh runner, which
//! starts the KV cache at zero.

const std = @import("std");
const zigferencer = @import("zigferencer");

const common = @import("bench_model_common.zig");
const exec = @import("bench_model_exec.zig");
const profile = @import("bench_model_profile.zig");
const boot_lines = zigferencer.cli.boot_lines;
const boot_resources = zigferencer.cli.boot_resources;
const core_log = zigferencer.log;
const kv_budget = zigferencer.kv_budget;
const limits = zigferencer.limits;
const vocab_mod = zigferencer.vocab;
const thread_policy = zigferencer.thread_policy;
const Pool = zigferencer.pool.Pool;
const SlabArena = zigferencer.slab_arena.SlabArena;

const Bench = common.Bench;
const RunResult = common.RunResult;
const log = std.log.scoped(.run);

// -- api --------------------------------------------------------------------

pub fn bench(comptime Family: type, b: *const Bench) !void {
    const ctx = b.ctx;

    // Start the pool. One pool serves every CPU op of the command.
    var pool: Pool = undefined;
    try thread_policy.initPool(&pool, ctx.io, b.policy);
    defer pool.deinit();

    // Log the placement and encode the prompt.
    const max_seq = b.plan.window.base;
    boot_lines.logSessionWindow(b.plan.window);
    try boot_resources.hostRamPlan(ctx.io, b.device_input, b.kvDtype(), b.plan.window, b.plan.cpu);
    const card = b.loaded.card;
    const draft_rows = boot_lines.logDrafts(card, b.kvDtype(), b.plan.drafts, .cpu, max_seq);

    const v = try vocab_mod.buildFromParsed(ctx.arena, b.loaded.parsed);
    const prompt_ids = try exec.promptIds(b, &v, max_seq);

    // Hand a CPU profile run to its own path.
    if (comptime core_log.hot) {
        if (b.opt.profile_cpu_decode) {
            if (draft_rows > 0) {
                log.info("drafts: the decode profile times plain steps", .{});
            }

            return profile.bench(Family, b, &pool, prompt_ids, max_seq);
        }
    }

    // Run the series on a fresh runner per run. Each run has its own arena, so the KV of one run
    // is free before the next run allocates its own.
    const turn = exec.turnOf(b, &v, prompt_ids);
    const results = try ctx.arena.alloc(RunResult, b.opt.runs);
    for (results) |*result| {
        var run_arena: SlabArena = .init(ctx.gpa);
        defer run_arena.deinit();

        var runner = try Family.Cpu.init(run_arena.allocator(), b.loaded, .{
            .plan = kv_budget.pinned(1, max_seq),
            .max_rows = common.cpuPrefillRows(b.opt),
            .pool = &pool,
            .policy = b.policy,
            .kv_dtype = b.kvDtype(),
            .draft_rows_max = draft_rows,
        });
        result.* = try exec.runOnce(&runner, turn, ctx);
        result.plan = .{ .kv_dtype = b.kvDtype() };
        result.draft_max = draft_rows;
    }

    return exec.printReport(b, prompt_ids.len, results);
}
