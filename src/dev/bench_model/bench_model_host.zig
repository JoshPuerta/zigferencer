//! The host path of `bench-model`: the CPU backends. Each run builds a fresh runner, which
//! starts the KV cache at zero.
//!
//! Comptime. Generic over the model family.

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
const parallel = zigferencer.parallel;
const Pool = zigferencer.pool.Pool;
const SlabArena = zigferencer.slab_arena.SlabArena;

const Bench = common.Bench;
const RunResult = common.RunResult;

// -- api --------------------------------------------------------------------

pub fn bench(comptime Family: type, b: *const Bench) !void {
    const ctx = b.ctx;

    // Start the pool. One pool serves every CPU op of the command.
    var pool: Pool = undefined;
    try parallel.initPool(&pool, ctx.io, b.policy);
    defer pool.deinit();

    // Log the placement and encode the prompt.
    const max_seq = b.resolved.window.base;
    boot_lines.logSessionWindow(b.resolved.window);
    try boot_resources.hostRamPlan(ctx.io, b.boot, b.kvDtype(), b.resolved.window, b.resolved.cpu);

    const v = try vocab_mod.buildFromParsed(ctx.arena, b.loaded.parsed);
    const prompt_ids = try exec.promptIds(b, &v, max_seq);

    // Hand a CPU profile run to its own path.
    if (comptime core_log.hot) {
        if (b.opt.profile_cpu_decode) {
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
        });
        result.* = try exec.runOnce(&runner, turn, ctx);
        result.plan = .{ .kv_dtype = b.kvDtype() };
    }

    return exec.printReport(b, prompt_ids.len, results);
}
