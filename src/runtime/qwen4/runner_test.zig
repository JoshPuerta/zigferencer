//! Role. The invariants of `Qwen4Runner` on the tiny Qwen4 file: a batch row and a prefill chunk
//! give the bits of single steps, the thread count moves no bit, a clone continues as its source,
//! a reset slot runs as a fresh one, a blob restore rolls back every state of a slot, the probe
//! changes no value, and a slot steps only at its next position. Past the dense bound the same
//! invariants hold for the sparse path, a row at or under the bound keeps its dense bits, and a
//! row reads its picked groups and no other group. On the device-shaped file, a BF16 engram table
//! gives the bits of an f32 table of the same values.
//!
//! Window. The tiny card selects 8 positions in groups of 4, so its dense bound is 11 positions.
//! The dense sequences fill that window, past the 9 inputs of the engram conv. The long sequences
//! fill 40 positions, so a row picks 2 of up to 10 groups.
//!
//! Backend. Each invariant holds on every CPU backend, so every CPU build runs these tests.

const std = @import("std");
const builtin = @import("builtin");
const dtype = @import("../../core/dtype.zig");
const kv_budget = @import("../../core/kv_budget.zig");
const limits = @import("../../core/limits.zig");
const loader = @import("../../io/gguf/loader.zig");
const parser = @import("../../io/gguf/parser.zig");
const Pool = @import("../pool.zig").Pool;
const step_row = @import("../step_row.zig");
const probe_mod = @import("../probe.zig");
const runner_surface = @import("../runner_surface.zig");
const Sessions = @import("../session.zig").Sessions;
const test_gguf = @import("../testing/test_gguf.zig");
const runner_mod = @import("runner.zig");
const file_map = @import("../../os/file_map.zig");
const Qwen4Runner = runner_mod.Qwen4Runner;

const testing = std.testing;
const Allocator = std.mem.Allocator;
const StepRow = step_row.StepRow;
const assert = std.debug.assert;

// -- constants --------------------------------------------------------------

/// The dense bound of the tiny card: 8 selected positions plus an open group of 3.
const window: u32 = 11;

const test_vocab = test_gguf.tokens.len;

/// The tokens of the test sequences. Token 0 is the engram eos id of the tiny card, so the
/// sequence also cuts an n-gram segment.
const sequence = [window]u32{ 3, 1, 4, 1, 5, 2, 0, 6, 5, 3, 7 };

/// The position where the clone and the rollback fork.
const fork: u32 = 5;

/// `sequence` up to `fork`, then another tail.
const forked = sequence[0..fork].* ++ [_]u32{ 6, 2, 7, 7, 1, 4 };

/// The tail that a rollback discards.
const discarded = [_]u32{ 2, 2, 5, 0 };

/// The chunk sizes of a chunked prefill of `sequence`.
const chunks = [_]u32{ 3, 1, 4, 3 };

const test_rows: u32 = 4;

/// A window past the dense bound: 10 complete groups, so a row picks 2 of up to 10 groups.
const long_window: u32 = 40;

const long_sequence = longTokens(0);

/// The fork past the bound. 25 is not a multiple of the group, so the open group holds a key.
const long_fork: u32 = 25;

/// `long_sequence` up to `long_fork`, then another tail.
const long_forked = long_sequence[0..long_fork].* ++ longTokens(1)[long_fork..].*;

/// The chunk sizes of a chunked prefill of `long_sequence`. A chunk crosses the bound.
const long_chunks = [_]u32{ 3, 1, 4, 3, 4, 4, 4, 2, 3, 4, 4, 4 };

// -- types ------------------------------------------------------------------

const Setup = struct {
    kv_dtype: dtype.KvDtype = .f32,
    n_slots: u32 = 1,
    threads: u32 = 1,
    window: u32 = window,
};

/// A runner on the tiny file with its own pool. Every op of a pool of more than one thread splits,
/// so a pool test reaches the parallel paths.
const TestRunner = struct {
    pool: Pool,
    runner: Qwen4Runner,

    fn init(self: *TestRunner, arena: Allocator, loaded: *const loader.Loaded, setup: Setup) !void {
        try self.pool.init(testing.io, setup.threads, 0);
        errdefer self.pool.deinit();
        self.runner = try .init(arena, loaded, .{
            .plan = kv_budget.pinned(setup.n_slots, setup.window),
            .max_rows = test_rows,
            .pool = &self.pool,
            .policy = .{ .n_threads = setup.threads, .min_parallel_flops = 0 },
            .kv_dtype = setup.kv_dtype,
        });
    }

    fn deinit(self: *TestRunner) void {
        self.pool.deinit();
    }
};

/// A probe that keeps a hash of each checkpoint of each row, keyed by position, layer, and part.
const RecordProbe = struct {
    pub const active = true;

    const Checkpoint = Qwen4Runner.Checkpoint;
    const Key = struct { pos: u32, layer: u32, cp: Checkpoint, part: u32 };
    const Map = std.AutoHashMap(Key, u64);

    map: *Map,

    pub fn floats(
        self: RecordProbe,
        cp: Checkpoint,
        v: ?u32,
        r: StepRow,
        part: u32,
        x: []const f32,
    ) void {
        self.put(cp, v, r, part, std.mem.sliceAsBytes(x));
    }

    pub fn ids(
        self: RecordProbe,
        cp: Checkpoint,
        v: ?u32,
        r: StepRow,
        part: u32,
        x: []const u32,
    ) void {
        self.put(cp, v, r, part, std.mem.sliceAsBytes(x));
    }

    fn put(self: RecordProbe, cp: Checkpoint, v: ?u32, r: StepRow, part: u32, b: []const u8) void {
        const key: Key = .{ .pos = r.pos, .layer = v orelse 999, .cp = cp, .part = part };
        self.map.put(key, std.hash.Wyhash.hash(0, b)) catch @panic("test probe: out of memory");
    }
};

// -- helpers ----------------------------------------------------------------

/// The parsed tiny file in one shard. The runner reads no map, so the loaded value holds none.
fn loadFile(arena: Allocator) !loader.Loaded {
    const built = try test_gguf.buildQwen4(arena, .{ .shards = 1 });
    const name = "qwen4.gguf";
    const parsed = try parser.parse(arena, built[0].bytes);
    const card = try loader.cardFromParsed(parsed, name, .debug);
    const refs = try loader.bindTensors(arena, parsed, built[0].bytes, name, .debug);
    return .{ .shards = &.{}, .parsed = parsed, .card = card, .tensors = refs };
}

/// The parsed device-shaped file in one shard, with its engram table at `table_dtype`.
fn loadDevice(arena: Allocator, table_dtype: test_gguf.TableDtype) !loader.Loaded {
    const options: test_gguf.Qwen4Options = .{ .shards = 1, .table_dtype = table_dtype };
    const built = try test_gguf.buildQwen4Device(arena, options);
    const name = "qwen4-device.gguf";
    const parsed = try parser.parse(arena, built[0].bytes);
    const card = try loader.cardFromParsed(parsed, name, .debug);
    const refs = try loader.bindTensors(arena, parsed, built[0].bytes, name, .debug);
    return .{ .shards = &.{}, .parsed = parsed, .card = card, .tensors = refs };
}

/// The logits of each position of `tokens`, one step per token on slot 0.
fn decodeAll(r: *Qwen4Runner, tokens: *const [window]u32, out: *[window * test_vocab]f32) !void {
    for (tokens, 0..) |token, pos| {
        const logits = try r.step(token, @intCast(pos));
        @memcpy(out[pos * test_vocab ..][0..test_vocab], logits);
    }
}

/// The logits of the last position of each chunk of a chunked prefill of `sequence`. The second
/// chunk runs without a head, and its entry stays NaN.
fn prefillAll(r: *Qwen4Runner, out: *[window * test_vocab]f32) !void {
    @memset(out, std.math.nan(f32));
    var pos: u32 = 0;
    for (chunks, 0..) |len, c| {
        const ids = sequence[pos..][0..len];
        const last = pos + len - 1;
        if (c == 1) {
            try r.prefillBatchNoLogits(ids, pos);
        } else {
            @memcpy(out[last * test_vocab ..][0..test_vocab], try r.prefillBatch(ids, pos));
        }

        pos += len;
    }

    assert(pos == window);
}

/// Every non-NaN entry of `got` equals `want` bit for bit.
fn expectSameBits(want: []const f32, got: []const f32) !void {
    assert(want.len == got.len);
    var compared: usize = 0;
    for (want, got) |a, b| {
        if (std.math.isNan(b)) continue;

        compared += 1;
        if (@as(u32, @bitCast(a)) != @as(u32, @bitCast(b))) return error.TestExpectedEqual;
    }

    try testing.expect(compared >= test_vocab);
}

/// The decode of `tokens` on a fresh runner of `setup`.
fn freshDecode(
    arena: Allocator,
    loaded: *const loader.Loaded,
    setup: Setup,
    tokens: *const [window]u32,
    out: *[window * test_vocab]f32,
) !void {
    var t: TestRunner = undefined;
    try t.init(arena, loaded, setup);
    defer t.deinit();
    try decodeAll(&t.runner, tokens, out);
}

/// The tokens of a sequence past the dense bound. The seed changes the order.
fn longTokens(comptime seed: u32) [long_window]u32 {
    var out: [long_window]u32 = undefined;
    for (&out, 0..) |*token, i| {
        token.* = @intCast((i * 5 + seed * 3 + i / 7) % test_vocab);
    }

    return out;
}

/// The logits of each position of `tokens`, one step per token on `slot`. A step of one row
/// writes the first compact logits row.
fn decodeSlot(r: *Qwen4Runner, slot: u32, tokens: []const u32, out: []f32) !void {
    assert(out.len == tokens.len * test_vocab);
    for (tokens, 0..) |token, pos| {
        const at: u32 = @intCast(pos);
        const row: StepRow = .{ .slot = slot, .token = token, .pos = at, .want_logits = true };
        try r.stepBatch(&.{row});
        @memcpy(out[pos * test_vocab ..][0..test_vocab], r.logits[0..test_vocab]);
    }
}

/// The decode of `tokens` on slot 0 of a fresh runner of `setup`.
fn freshDecodeSlice(
    arena: Allocator,
    loaded: *const loader.Loaded,
    setup: Setup,
    tokens: []const u32,
    out: []f32,
) !void {
    var t: TestRunner = undefined;
    try t.init(arena, loaded, setup);
    defer t.deinit();
    try decodeSlot(&t.runner, 0, tokens, out);
}

/// The group keys of `slot` and the first attention layer below `count / G`.
fn groupKeysOf(r: *const Qwen4Runner, slot: u32, count: u32) []const f32 {
    const shape = r.index_shape;
    const len = r.group_keys.len / (@as(usize, r.n_slots) * r.n_attn);
    const keys = r.group_keys[@as(usize, slot) * r.n_attn * len ..][0..len];
    return keys[0 .. shape.candidates(count) * shape.key_width];
}

/// The parsed tiny file with zero index keys, so every score ties.
fn loadTiedFile(arena: Allocator) !loader.Loaded {
    const built = try test_gguf.buildQwen4(arena, .{ .shards = 1, .index_keys_zero = true });
    const name = "qwen4-tied.gguf";
    const parsed = try parser.parse(arena, built[0].bytes);
    const card = try loader.cardFromParsed(parsed, name, .debug);
    const refs = try loader.bindTensors(arena, parsed, built[0].bytes, name, .debug);
    return .{ .shards = &.{}, .parsed = parsed, .card = card, .tensors = refs };
}

// -- tests ------------------------------------------------------------------

test "Qwen4Runner: the surface of a runner with recurrent state, a probe entry, and routes" {
    comptime runner_surface.requireSurface(Qwen4Runner, kv_budget.KvPlan);
    comptime runner_surface.requireRecurrentState(Qwen4Runner);
    comptime probe_mod.assertProbe(RecordProbe, Qwen4Runner.Checkpoint);
    comptime assert(runner_surface.hasProbeEntry(Qwen4Runner));
    comptime assert(@hasField(Qwen4Runner.Checkpoint, "ffn_router_logits"));
    comptime assert(@hasField(Qwen4Runner.Checkpoint, "ffn_expert_ids"));
    try testing.expect(Sessions(Qwen4Runner).can_snapshot);
}

test "Qwen4Runner: a chunked prefill gives the logits of the decode of each token, bit for bit" {
    for ([_]dtype.KvDtype{ .f32, .f16 }) |kv_dtype| {
        var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
        defer arena_state.deinit();

        const arena = arena_state.allocator();
        const loaded = try loadFile(arena);
        const setup: Setup = .{ .kv_dtype = kv_dtype };
        var decoded: [window * test_vocab]f32 = undefined;
        var prefilled: [window * test_vocab]f32 = undefined;
        try freshDecode(arena, &loaded, setup, &sequence, &decoded);
        {
            var t: TestRunner = undefined;
            try t.init(arena, &loaded, setup);
            defer t.deinit();
            try prefillAll(&t.runner, &prefilled);
        }

        // The logits are finite and differ by position, so the bits carry signal.
        var distinct: usize = 0;
        for (decoded, 0..) |x, i| {
            try testing.expect(std.math.isFinite(x));
            if (i >= test_vocab and x != decoded[i - test_vocab]) {
                distinct += 1;
            }
        }

        try testing.expect(distinct >= decoded.len / 2);
        try expectSameBits(&decoded, &prefilled);
    }
}

test "Qwen4Runner: rows of two slots in one batch give the bits of each slot run alone" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();

    const arena = arena_state.allocator();
    const loaded = try loadFile(arena);
    var solo: [2][window * test_vocab]f32 = undefined;
    try freshDecode(arena, &loaded, .{}, &sequence, &solo[0]);
    try freshDecode(arena, &loaded, .{}, &forked, &solo[1]);

    var t: TestRunner = undefined;
    try t.init(arena, &loaded, .{ .n_slots = 2 });
    defer t.deinit();
    const r = &t.runner;
    var pos: u32 = 0;
    while (pos < window) : (pos += 1) {
        const pair = [_]StepRow{
            .{ .slot = 0, .token = sequence[pos], .pos = pos, .want_logits = true },
            .{ .slot = 1, .token = forked[pos], .pos = pos, .want_logits = true },
        };
        try r.stepBatch(&pair);
        try expectSameBits(solo[0][pos * test_vocab ..][0..test_vocab], r.logits[0..test_vocab]);
        const got = r.logits[test_vocab..][0..test_vocab];
        try expectSameBits(solo[1][pos * test_vocab ..][0..test_vocab], got);
    }
}

test "Qwen4Runner: 1 thread and 8 threads give the same bits" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();

    const arena = arena_state.allocator();
    const loaded = try loadFile(arena);
    var got: [2][window * test_vocab]f32 = undefined;
    for ([_]u32{ 1, 8 }, &got) |threads, *out| {
        var t: TestRunner = undefined;
        try t.init(arena, &loaded, .{ .threads = threads, .kv_dtype = .f16 });
        defer t.deinit();
        try prefillAll(&t.runner, out);
    }

    try expectSameBits(&got[0], &got[1]);
}

test "Qwen4Runner: a clone continues as its source, and a reset slot runs as a fresh one" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();

    const arena = arena_state.allocator();
    const loaded = try loadFile(arena);
    var decoded: [2][window * test_vocab]f32 = undefined;
    try freshDecode(arena, &loaded, .{}, &sequence, &decoded[0]);
    try freshDecode(arena, &loaded, .{}, &forked, &decoded[1]);

    var t: TestRunner = undefined;
    try t.init(arena, &loaded, .{ .n_slots = 2 });
    defer t.deinit();
    const r = &t.runner;

    // Slot 1 holds other tokens first, so the clone must replace each of its states.
    for (discarded, 0..) |token, pos| {
        const at: u32 = @intCast(pos);
        try r.stepBatch(&.{.{ .slot = 1, .token = token, .pos = at, .want_logits = false }});
    }

    var rows: [test_rows]StepRow = undefined;
    try r.stepBatch(step_row.chunkRows(&rows, sequence[0..4], 0, .none));
    try r.stepBatch(step_row.chunkRows(&rows, sequence[4..fork], 4, .none));
    try r.cloneSlotState(0, 1, fork);

    var pos: u32 = fork;
    while (pos < window) : (pos += 1) {
        const pair = [_]StepRow{
            .{ .slot = 0, .token = sequence[pos], .pos = pos, .want_logits = true },
            .{ .slot = 1, .token = forked[pos], .pos = pos, .want_logits = true },
        };
        try r.stepBatch(&pair);
        try expectSameBits(decoded[0][pos * test_vocab ..][0..test_vocab], r.logits[0..test_vocab]);
        const got = r.logits[test_vocab..][0..test_vocab];
        try expectSameBits(decoded[1][pos * test_vocab ..][0..test_vocab], got);
    }

    // A reset slot reads none of its old states: slot 1 runs the first sequence from 0.
    try r.resetSlotState(1);
    pos = 0;
    while (pos < window) : (pos += 1) {
        const token = sequence[pos];
        const row: StepRow = .{ .slot = 1, .token = token, .pos = pos, .want_logits = true };
        try r.stepBatch(&.{row});
        try expectSameBits(decoded[0][pos * test_vocab ..][0..test_vocab], r.logits[0..test_vocab]);
    }
}

test "Qwen4Runner: a blob restore rolls back the KV, the GDN, and both engram states together" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();

    const arena = arena_state.allocator();
    const loaded = try loadFile(arena);
    var want: [window * test_vocab]f32 = undefined;
    try freshDecode(arena, &loaded, .{}, &forked, &want);

    var t: TestRunner = undefined;
    try t.init(arena, &loaded, .{});
    defer t.deinit();
    const r = &t.runner;
    var pos: u32 = 0;
    while (pos < fork) : (pos += 1) {
        _ = try r.step(sequence[pos], pos);
    }

    // Keep the blob and a copy of each state at the fork.
    const blob = try arena.alloc(u8, r.evictSlotBytesFor(fork));
    try r.evictSlot(0, fork, blob);
    const history = try arena.dupe(u32, r.engram_history);
    const engram_conv = try arena.dupe(f32, r.engram_conv);
    const gdn_state = try arena.dupe(f32, r.gdn_state);
    const gdn_conv = try arena.dupe(f32, r.gdn_conv);

    // A discarded tail moves every state, then the restore takes the slot back to the fork.
    for (discarded, fork..) |token, at| {
        _ = try r.step(token, @intCast(at));
    }

    try testing.expect(!std.mem.eql(u32, history, r.engram_history));
    try testing.expect(!std.mem.eql(f32, engram_conv, r.engram_conv));
    try r.restoreSlot(0, fork, blob);
    try testing.expectEqualSlices(u32, history, r.engram_history);
    try testing.expectEqualSlices(f32, engram_conv, r.engram_conv);
    try testing.expectEqualSlices(f32, gdn_state, r.gdn_state);
    try testing.expectEqualSlices(f32, gdn_conv, r.gdn_conv);

    // The slot then continues as a fresh decode of the forked sequence.
    pos = fork;
    while (pos < window) : (pos += 1) {
        const logits = try r.step(forked[pos], pos);
        try expectSameBits(want[pos * test_vocab ..][0..test_vocab], logits);
    }
}

test "Qwen4Runner: the probe sees every checkpoint and changes no value" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();

    const arena = arena_state.allocator();
    const loaded = try loadFile(arena);
    var plain: [window * test_vocab]f32 = undefined;
    try freshDecode(arena, &loaded, .{}, &sequence, &plain);

    var map: RecordProbe.Map = .init(testing.allocator);
    defer map.deinit();
    var t: TestRunner = undefined;
    try t.init(arena, &loaded, .{});
    defer t.deinit();
    const r = &t.runner;
    var probed: [window * test_vocab]f32 = undefined;
    var rows: [test_rows]StepRow = undefined;
    var pos: u32 = 0;
    for (chunks) |len| {
        const chunk = step_row.chunkRows(&rows, sequence[pos..][0..len], pos, .last_row);
        try r.stepBatchProbed(chunk, RecordProbe{ .map = &map });
        @memcpy(probed[(pos + len - 1) * test_vocab ..][0..test_vocab], r.logits[0..test_vocab]);
        pos += len;
    }

    // Each chunk end holds the logits of the decode.
    pos = 0;
    for (chunks) |len| {
        const at = (pos + len - 1) * test_vocab;
        try expectSameBits(plain[at..][0..test_vocab], probed[at..][0..test_vocab]);
        pos += len;
    }

    // Every checkpoint arrived: the engram at its layer, each rank of the experts, and the head.
    // The window stays under the dense bound, so no row gives a selection.
    var seen: std.EnumSet(Qwen4Runner.Checkpoint) = .initEmpty();
    var it = map.keyIterator();
    while (it.next()) |k| {
        seen.insert(k.cp);
    }

    try testing.expect(!seen.contains(.attn_selection));
    try testing.expectEqual(std.enums.values(Qwen4Runner.Checkpoint).len - 1, seen.count());
    try testing.expect(map.contains(.{ .pos = 0, .layer = 1, .cp = .engram, .part = 0 }));
    try testing.expect(!map.contains(.{ .pos = 0, .layer = 0, .cp = .engram, .part = 0 }));
    const used = loaded.card.moe.?.experts_used;
    const last_rank: RecordProbe.Key = .{
        .pos = 3,
        .layer = 2,
        .cp = .ffn_down_proj,
        .part = used - 1,
    };
    try testing.expect(map.contains(last_rank));
    try testing.expect(map.contains(.{ .pos = 3, .layer = 3, .cp = .attn_residual, .part = 0 }));
    try testing.expect(map.contains(.{ .pos = 3, .layer = 2, .cp = .mixer_residual, .part = 0 }));
}

test "Qwen4Runner: a slot steps only at its next position, and a refused step changes nothing" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();

    // Each refusal logs one warn line, which is the expected path here.
    const level = std.testing.log_level;
    std.testing.log_level = .err;
    defer std.testing.log_level = level;

    const arena = arena_state.allocator();
    const loaded = try loadFile(arena);
    var decoded: [window * test_vocab]f32 = undefined;
    try freshDecode(arena, &loaded, .{}, &sequence, &decoded);

    var t: TestRunner = undefined;
    try t.init(arena, &loaded, .{ .n_slots = 2 });
    defer t.deinit();
    const r = &t.runner;
    try testing.expectError(error.PositionNotNext, r.step(sequence[1], 1));

    var pos: u32 = 0;
    while (pos < fork) : (pos += 1) {
        _ = try r.step(sequence[pos], pos);
    }

    for ([_]u32{ 0, fork - 1, fork + 1 }) |at| {
        try testing.expectError(error.PositionNotNext, r.step(sequence[at], at));
    }

    try testing.expectError(error.PositionNotNext, r.cloneSlotState(0, 1, fork - 1));
    const skipped = sequence[fork + 1 ..][0..2];
    try testing.expectError(error.PositionNotNext, r.prefillBatch(skipped, fork + 1));

    while (pos < window) : (pos += 1) {
        const logits = try r.step(sequence[pos], pos);
        try expectSameBits(decoded[pos * test_vocab ..][0..test_vocab], logits);
    }

    // The window holds the dense bound, and a step past it refuses.
    try testing.expectError(error.PositionOutOfRange, r.step(sequence[0], window));
}

test "Qwen4Runner: a window past the dense bound runs, and an indexer past the limits refuses" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();

    const arena = arena_state.allocator();
    var loaded = try loadFile(arena);
    const q = loaded.card.qwen4.?;
    try testing.expectEqual(window, q.indexer.budget + q.indexer.group - 1);

    var t: TestRunner = undefined;
    try t.init(arena, &loaded, .{ .window = window });
    try testing.expect(!t.runner.index_on);
    t.deinit();
    try t.init(arena, &loaded, .{ .window = window + 1 });
    try testing.expect(t.runner.index_on);
    t.deinit();

    // The dense form needs no indexer, so only a window past the bound refuses the heads.
    loaded.card.qwen4.?.indexer.heads = limits.indexer_heads_max + 1;
    try testing.expectError(error.ContextPastDenseBound, t.init(arena, &loaded, .{
        .window = window + 1,
    }));
}

test "Sessions over the tiny Qwen4 file: a turn, a clone, and a reused slot" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();

    const arena = arena_state.allocator();
    const loaded = try loadFile(arena);
    var t: TestRunner = undefined;
    try t.init(arena, &loaded, .{ .n_slots = 3 });
    defer t.deinit();
    var pool: Sessions(Qwen4Runner) = try .init(arena, &t.runner);

    // A greedy turn: a prompt of two chunks, then decode steps.
    const prompt = sequence[0 .. test_rows + 2];
    const a = try pool.create(1, .{});
    var stream: [3]u32 = undefined;
    stream[0] = (try pool.feed(a, prompt, true)).?;
    for (stream[1..]) |*token| {
        try pool.decodeBatch(&.{a}, token[0..1]);
    }

    // A clone continues as its source: one batch of both gives one token each.
    const b = try pool.clone(a, 2, .{});
    var pair: [2]u32 = undefined;
    try pool.decodeBatch(&.{ a, b }, &pair);
    try testing.expectEqual(pair[0], pair[1]);

    // A reused slot resets its states, so the same turn gives the same stream.
    pool.destroy(a);
    const c = try pool.create(3, .{});
    try testing.expectEqual(a, c);
    var again: [3]u32 = undefined;
    again[0] = (try pool.feed(c, prompt, true)).?;
    for (again[1..]) |*token| {
        try pool.decodeBatch(&.{c}, token[0..1]);
    }

    try testing.expectEqualSlices(u32, &stream, &again);
}

test "Qwen4Runner: a BF16 engram table gives the bits of an f32 table of the same values" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const tables = [_]test_gguf.TableDtype{ .f32, .bf16, .iq4_nl };
    var logits: [tables.len][window * test_vocab]f32 = undefined;
    for (tables, &logits) |table_dtype, *out| {
        const loaded = try loadDevice(arena, table_dtype);
        var t: TestRunner = undefined;
        try t.init(arena, &loaded, .{});
        defer t.deinit();

        // The table stays a view of the file in its own dtype, so the lookup decodes it.
        const want: dtype.GgmlType = switch (table_dtype) {
            .f32 => .f32,
            .bf16 => .bf16,
            .iq4_nl => .iq4_nl,
        };
        try testing.expectEqual(want, t.runner.weights.engram_table.?.dtype);
        try decodeAll(&t.runner, &sequence, out);
    }

    try expectSameBits(&logits[0], &logits[1]);
    // A table of other values moves the logits, so the run reads the table.
    try testing.expect(!std.mem.eql(f32, &logits[0], &logits[2]));
}

test "Qwen4Runner: a refused prefault fails no step and changes no bit" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();

    const arena = arena_state.allocator();
    const loaded = try loadFile(arena);
    var hinted: [2][window * test_vocab]f32 = undefined;
    var refused: [2][window * test_vocab]f32 = undefined;
    try freshDecode(arena, &loaded, .{}, &sequence, &hinted[0]);
    {
        var t: TestRunner = undefined;
        try t.init(arena, &loaded, .{});
        defer t.deinit();
        try prefillAll(&t.runner, &hinted[1]);
    }

    for (&refused, 0..) |*out, run| {
        var t: TestRunner = undefined;
        try t.init(arena, &loaded, .{});
        defer t.deinit();
        t.runner.prefault.refuse_all = true;
        if (run == 0) {
            try decodeAll(&t.runner, &sequence, out);
            try testing.expectEqual(@as(u64, window), t.runner.prefault.refused);
        } else {
            try prefillAll(&t.runner, out);
            try testing.expectEqual(@as(u64, chunks.len), t.runner.prefault.refused);
        }
        try testing.expectEqual(0, t.runner.prefault.count);
    }

    try expectSameBits(&hinted[0], &refused[0]);
    try expectSameBits(&hinted[1], &refused[1]);
}

test "RowPrefault: a range outside every map counts one refusal and empties the list" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;

    var prefault: runner_mod.RowPrefault = try .init(testing.allocator, 2);
    defer prefault.deinit(testing.allocator);

    // No process maps the first pages of the address space.
    const page = std.heap.pageSize();
    for (0..2) |n| {
        prefault.ranges[0] = .{ .start = @ptrFromInt(page), .len = page };
        prefault.count = 1;
        prefault.issue();
        try testing.expectEqual(@as(u64, n + 1), prefault.refused);
        try testing.expectEqual(0, prefault.count);
    }
}

test "Qwen4Runner: past the bound, a row at or under the bound keeps the bits of a dense window" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();

    const arena = arena_state.allocator();
    const loaded = try loadFile(arena);
    const dense_len = window * test_vocab;
    var dense: [dense_len]f32 = undefined;
    try freshDecodeSlice(arena, &loaded, .{}, long_sequence[0..window], &dense);

    // The indexer is on, but every row at or under the bound takes the dense kernels.
    var long: [long_window * test_vocab]f32 = undefined;
    try freshDecodeSlice(arena, &loaded, .{ .window = long_window }, &long_sequence, &long);
    try expectSameBits(&dense, long[0..dense_len]);

    // The gather of a full list reads the dense positions in the dense order.
    var forced: [dense_len]f32 = undefined;
    {
        var t: TestRunner = undefined;
        try t.init(arena, &loaded, .{ .window = long_window });
        defer t.deinit();
        t.runner.force_sparse = true;
        try decodeSlot(&t.runner, 0, long_sequence[0..window], &forced);
    }
    try expectSameBits(&dense, &forced);
}

test "Qwen4Runner: past the bound, a chunked prefill gives the bits of the decode of each token" {
    for ([_]dtype.KvDtype{ .f32, .f16 }) |kv_dtype| {
        var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
        defer arena_state.deinit();

        const arena = arena_state.allocator();
        const loaded = try loadFile(arena);
        const setup: Setup = .{ .kv_dtype = kv_dtype, .window = long_window };
        var decoded: [long_window * test_vocab]f32 = undefined;
        try freshDecodeSlice(arena, &loaded, setup, &long_sequence, &decoded);

        var t: TestRunner = undefined;
        try t.init(arena, &loaded, setup);
        defer t.deinit();
        var pos: u32 = 0;
        for (long_chunks) |len| {
            const logits = try t.runner.prefillBatch(long_sequence[pos..][0..len], pos);
            const at = (pos + len - 1) * test_vocab;
            try expectSameBits(decoded[at..][0..test_vocab], logits);
            pos += len;
        }

        try testing.expectEqual(long_window, pos);
    }
}

test "Qwen4Runner: past the bound, two slots and 8 threads keep the bits of one slot alone" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();

    const arena = arena_state.allocator();
    const loaded = try loadFile(arena);
    const len = long_window * test_vocab;
    var solo: [2][len]f32 = undefined;
    try freshDecodeSlice(arena, &loaded, .{ .window = long_window }, &long_sequence, &solo[0]);
    try freshDecodeSlice(arena, &loaded, .{ .window = long_window }, &long_forked, &solo[1]);

    for ([_]u32{ 1, 8 }) |threads| {
        var t: TestRunner = undefined;
        try t.init(arena, &loaded, .{ .n_slots = 2, .threads = threads, .window = long_window });
        defer t.deinit();
        const r = &t.runner;
        var pos: u32 = 0;
        while (pos < long_window) : (pos += 1) {
            const pair = [_]StepRow{
                .{ .slot = 0, .token = long_sequence[pos], .pos = pos, .want_logits = true },
                .{ .slot = 1, .token = long_forked[pos], .pos = pos, .want_logits = true },
            };
            try r.stepBatch(&pair);
            const at = pos * test_vocab;
            try expectSameBits(solo[0][at..][0..test_vocab], r.logits[0..test_vocab]);
            try expectSameBits(solo[1][at..][0..test_vocab], r.logits[test_vocab..][0..test_vocab]);
        }
    }
}

test "Qwen4Runner: past the bound, a clone continues as its source with its open group" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();

    const arena = arena_state.allocator();
    const loaded = try loadFile(arena);
    var t: TestRunner = undefined;
    try t.init(arena, &loaded, .{ .n_slots = 2, .window = long_window });
    defer t.deinit();
    const r = &t.runner;

    // Slot 1 holds other keys first, so the clone must replace its stores.
    const other = longTokens(2);
    for (other[0..long_fork], 0..) |token, pos| {
        const at: u32 = @intCast(pos);
        try r.stepBatch(&.{.{ .slot = 1, .token = token, .pos = at, .want_logits = false }});
    }
    for (long_sequence[0..long_fork], 0..) |token, pos| {
        const at: u32 = @intCast(pos);
        try r.stepBatch(&.{.{ .slot = 0, .token = token, .pos = at, .want_logits = false }});
    }

    try testing.expect(long_fork % loaded.card.qwen4.?.indexer.group != 0);
    try r.cloneSlotState(0, 1, long_fork);
    var pos: u32 = long_fork;
    while (pos < long_window) : (pos += 1) {
        const pair = [_]StepRow{
            .{ .slot = 0, .token = long_sequence[pos], .pos = pos, .want_logits = true },
            .{ .slot = 1, .token = long_sequence[pos], .pos = pos, .want_logits = true },
        };
        try r.stepBatch(&pair);
        try expectSameBits(r.logits[0..test_vocab], r.logits[test_vocab..][0..test_vocab]);
    }

    // The group that the fork left open closes after the clone with the same key.
    const keys = groupKeysOf(r, 0, long_window);
    try testing.expectEqualSlices(f32, keys, groupKeysOf(r, 1, long_window));
}

test "Qwen4Runner: past the bound, a blob restore into another slot rolls back the indexer" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();

    const arena = arena_state.allocator();
    const loaded = try loadFile(arena);
    const setup: Setup = .{ .window = long_window };
    var want: [long_window * test_vocab]f32 = undefined;
    var fresh: TestRunner = undefined;
    try fresh.init(arena, &loaded, setup);
    defer fresh.deinit();
    try decodeSlot(&fresh.runner, 0, &long_forked, &want);

    var t: TestRunner = undefined;
    try t.init(arena, &loaded, .{ .n_slots = 2, .window = long_window });
    defer t.deinit();
    const r = &t.runner;
    const other = longTokens(2);
    for (0..long_fork) |p| {
        const at: u32 = @intCast(p);
        const pair = [_]StepRow{
            .{ .slot = 0, .token = long_sequence[p], .pos = at, .want_logits = false },
            .{ .slot = 1, .token = other[p], .pos = at, .want_logits = false },
        };
        try r.stepBatch(&pair);
    }

    // The blob of slot 0 replaces every state of slot 1, its group keys and open group included.
    const blob = try arena.alloc(u8, r.evictSlotBytesFor(long_fork));
    try r.evictSlot(0, long_fork, blob);
    try r.restoreSlot(1, long_fork, blob);
    var pos: u32 = long_fork;
    while (pos < long_window) : (pos += 1) {
        const token = long_forked[pos];
        const row: StepRow = .{ .slot = 1, .token = token, .pos = pos, .want_logits = true };
        try r.stepBatch(&.{row});
        try expectSameBits(want[pos * test_vocab ..][0..test_vocab], r.logits[0..test_vocab]);
    }

    const keys = groupKeysOf(&fresh.runner, 0, long_window);
    try testing.expectEqualSlices(f32, keys, groupKeysOf(r, 1, long_window));
}

test "Qwen4Runner: past the bound, a row reads its picked groups and no other group" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();

    // Every score ties at zero, so a row picks the lowest groups: the needle positions 0 to 7.
    const arena = arena_state.allocator();
    const loaded = try loadTiedFile(arena);
    var t: TestRunner = undefined;
    try t.init(arena, &loaded, .{ .window = long_window });
    defer t.deinit();
    const r = &t.runner;
    const last = long_window - 2;
    for (long_sequence[0..last], 0..) |token, pos| {
        _ = try r.step(token, @intCast(pos));
    }

    const blob = try arena.alloc(u8, r.evictSlotBytesFor(last));
    try r.evictSlot(0, last, blob);
    var want: [test_vocab]f32 = undefined;
    @memcpy(&want, try r.step(long_sequence[last], last));

    // A V row of an unpicked group moves no bit. A V row of a picked group or of the open group
    // moves the logits. The restore takes the V rows back.
    const cases = [_]struct { pos: u32, read: bool }{
        .{ .pos = 20, .read = false },
        .{ .pos = 9, .read = false },
        .{ .pos = 2, .read = true },
        .{ .pos = 7, .read = true },
        .{ .pos = last - 1, .read = true },
    };
    for (cases) |case| {
        try r.restoreSlot(0, last, blob);
        for (r.kv[0].vDstAs(f32, 0, case.pos)) |*x| {
            x.* = 100;
        }

        const got = try r.step(long_sequence[last], last);
        try testing.expectEqual(!case.read, std.mem.eql(f32, &want, got));
    }
}
