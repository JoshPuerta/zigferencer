//! The tests of the next-token block on the CPU runner, on the Qwen file of `test_gguf` with one
//! block.
//!
//! Invariants. A runner with drafting on gives the trunk logits of a runner with drafting off in
//! bytes. The step epilogue (`.keys`) writes the block KV rows that a draft step (`.full`) writes
//! for the same pair, in bytes. Each slot keeps the final-norm rows of its last run. A step of
//! several slots gives each slot the logits, hidden rows, and block KV rows of a runner with that
//! slot alone, in bytes. Drafting on keeps the prefill chunk that the caller asks for, so it
//! prefills in the chunks of drafting off. The draft logits stay inside a stated bound of a scalar
//! f64 form of the block that reads the weights from the closed forms of `test_gguf`, not from the
//! runner. The rotated twin gives the draft logits of the same f64 block, because the rotation is
//! exact in real numbers.

const std = @import("std");
const loader = @import("../io/gguf/loader.zig");
const parser = @import("../io/gguf/parser.zig");
const dtype = @import("../core/dtype.zig");
const kv_budget = @import("../core/kv_budget.zig");
const qwen_layer = @import("qwen_layer.zig");
const test_gguf = @import("testing/test_gguf.zig");
const CpuRunner = @import("cpu_runner.zig").CpuRunner;
const generate = @import("generate.zig");
const Pool = @import("pool.zig").Pool;

const assert = std.debug.assert;
const testing = std.testing;
const Runner = CpuRunner(qwen_layer);
const StepRow = @import("step_row.zig").StepRow;
const Weight = @import("layer_kernels.zig").Weight;

// -- fixtures ---------------------------------------------------------------

/// The window of every runner here.
const window: u32 = 16;

/// The tokens of every sequence here. The file holds 8 tokens.
const sequence = [_]u32{ 0, 5, 2, 7, 3, 6, 4, 1 };

/// A parsed test file and its card.
const File = struct {
    loaded: loader.Loaded,

    fn init(arena: std.mem.Allocator, options: test_gguf.Options) !File {
        const built = try test_gguf.build(arena, qwen_layer, options);
        const name = "test.gguf";
        const parsed = try parser.parse(arena, built.bytes);
        const card = try loader.cardFromParsed(parsed, name, .debug);
        const refs = try loader.bindTensors(arena, parsed, built.bytes, name, .debug);
        try loader.markRotations(refs, &card, name, .debug);
        // The runner reads no map, so the loaded value holds none.
        const loaded: loader.Loaded = .{
            .map = undefined,
            .parsed = parsed,
            .card = card,
            .tensors = refs,
        };
        return .{ .loaded = loaded };
    }

    fn runner(
        self: *const File,
        arena: std.mem.Allocator,
        pool: *Pool,
        kv_dtype: dtype.KvDtype,
        draft_rows_max: u32,
    ) !Runner {
        return self.runnerOf(arena, pool, kv_dtype, draft_rows_max, 1);
    }

    fn runnerOf(
        self: *const File,
        arena: std.mem.Allocator,
        pool: *Pool,
        kv_dtype: dtype.KvDtype,
        draft_rows_max: u32,
        n_slots: u32,
    ) !Runner {
        return Runner.init(arena, &self.loaded, .{
            .plan = kv_budget.pinned(n_slots, window),
            .max_rows = 5,
            .pool = pool,
            .policy = .{ .n_threads = 1 },
            .kv_dtype = kv_dtype,
            .draft_rows_max = draft_rows_max,
        });
    }
};

/// The K and V bytes of the block KV row `pos` of slot 0.
fn blockKvRow(r: *Runner, pos: u32, out: []u8) []u8 {
    return blockKvRowOf(r, 0, pos, out);
}

/// The K and V bytes of the block KV row `pos` of `slot`.
fn blockKvRowOf(r: *Runner, slot: u32, pos: u32, out: []u8) []u8 {
    const kv = &r.kv_slots[slot];
    const index = r.block_kv_index[r.n_layers].?;
    const k = kv.kRowsBytesMut(index, pos + 1);
    const v = kv.vRowsBytesMut(index, pos + 1);
    const row = k.len / (pos + 1);
    assert(out.len >= 2 * row);

    @memcpy(out[0..row], k[pos * row ..][0..row]);
    @memcpy(out[row..][0..row], v[pos * row ..][0..row]);
    return out[0 .. 2 * row];
}

// -- tests ------------------------------------------------------------------

test "drafting on keeps the trunk logits of drafting off in bytes" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();

    const arena = arena_state.allocator();
    var pool: Pool = undefined;
    try pool.init(testing.io, 1, 0);
    defer pool.deinit();

    const plain = try File.init(arena, .{});
    const block = try File.init(arena, .{ .nextn_layers = 1 });
    for ([_]dtype.KvDtype{ .f32, .f16 }) |kv_dtype| {
        var off = try plain.runner(arena, &pool, kv_dtype, 0);
        var on = try block.runner(arena, &pool, kv_dtype, 3);

        // A prefill chunk, then one step for each token.
        const want_prefill = try arena.dupe(f32, try off.prefillBatch(sequence[0..3], 0));
        try testing.expectEqualSlices(f32, want_prefill, try on.prefillBatch(sequence[0..3], 0));
        for (sequence[3..], 3..) |token, pos| {
            const want = try arena.dupe(f32, try off.step(token, @intCast(pos)));
            try testing.expectEqualSlices(f32, want, try on.step(token, @intCast(pos)));
        }
    }
}

test "the step epilogue writes the block KV rows of a draft step in bytes" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();

    const arena = arena_state.allocator();
    var pool: Pool = undefined;
    try pool.init(testing.io, 1, 0);
    defer pool.deinit();

    const file = try File.init(arena, .{ .nextn_layers = 1 });
    for ([_]dtype.KvDtype{ .f32, .f16 }) |kv_dtype| {
        // One runner takes the sequence as one chunk of 4 rows and then single steps. Its twin
        // runs a draft step before each step at the same position.
        var chunked = try file.runner(arena, &pool, kv_dtype, 3);
        var twin = try file.runner(arena, &pool, kv_dtype, 3);
        _ = try chunked.prefillBatch(sequence[0..4], 0);
        for (sequence[4..], 4..) |token, pos| {
            _ = try chunked.step(token, @intCast(pos));
        }

        var draft_buf: [4096]u8 = undefined;
        var chunk_buf: [4096]u8 = undefined;
        var step_buf: [4096]u8 = undefined;
        for (sequence, 0..) |token, p| {
            const pos: u32 = @intCast(p);
            _ = try twin.draftStep(0, token, pos, .last_hidden);
            const drafted = blockKvRow(&twin, pos, &draft_buf);
            _ = try twin.step(token, pos);
            try testing.expectEqualSlices(u8, drafted, blockKvRow(&twin, pos, &step_buf));
            try testing.expectEqualSlices(u8, drafted, blockKvRow(&chunked, pos, &chunk_buf));
        }

        // A reset slot pairs its first row with a zero row again.
        try twin.resetSlotState(0);
        try testing.expect(std.mem.allEqual(f32, twin.last_hidden, 0));
        try testing.expectEqual(@as(u32, 0), twin.hidden_index[0]);
    }
}

test "a run of one slot keeps the final-norm row of each row, and a longer chunk its last" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();

    const arena = arena_state.allocator();
    var pool: Pool = undefined;
    try pool.init(testing.io, 1, 0);
    defer pool.deinit();

    const file = try File.init(arena, .{ .nextn_layers = 1 });
    const d = file.loaded.card.embedding_length;

    // The twin steps one token at a time and records the hidden row of each position.
    var twin = try file.runner(arena, &pool, .f32, 3);
    var hidden: [sequence.len][]f32 = undefined;
    for (sequence, 0..) |token, pos| {
        _ = try twin.step(token, @intCast(pos));
        try testing.expectEqual(@as(u32, 0), twin.hidden_index[0]);
        hidden[pos] = try arena.dupe(f32, twin.last_hidden[0..d]);
    }

    // A run of 3 rows keeps 3 rows. A chunk of 4 rows with 2 drafts at most keeps its last row.
    var run = try file.runner(arena, &pool, .f32, 3);
    var short = try file.runner(arena, &pool, .f32, 2);
    _ = try short.prefillBatch(sequence[0..4], 0);
    try testing.expectEqual(@as(u32, 0), short.hidden_index[0]);
    try testing.expectEqualSlices(f32, hidden[3], short.last_hidden[0..d]);

    _ = try run.prefillBatch(sequence[0..2], 0);
    try testing.expectEqual(@as(u32, 1), run.hidden_index[0]);
    var rows: [3]StepRow = undefined;
    for (&rows, 2..) |*r, pos| {
        r.* = .{ .slot = 0, .token = sequence[pos], .pos = @intCast(pos), .want_logits = true };
    }

    try run.stepBatch(&rows);
    try testing.expectEqual(@as(u32, 2), run.hidden_index[0]);
    for (0..3) |i| {
        try testing.expectEqualSlices(f32, hidden[2 + i], run.last_hidden[i * d ..][0..d]);
    }
}

test "a step of two slots gives each slot the logits, hidden rows, and block KV of its own runner" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();

    const arena = arena_state.allocator();
    var pool: Pool = undefined;
    try pool.init(testing.io, 1, 0);
    defer pool.deinit();

    const file = try File.init(arena, .{ .nextn_layers = 1 });
    for ([_]dtype.KvDtype{ .f32, .f16 }) |kv_dtype| {
        var both = try file.runnerOf(arena, &pool, kv_dtype, 3, 2);
        var twins = [2]Runner{
            try file.runner(arena, &pool, kv_dtype, 3),
            try file.runner(arena, &pool, kv_dtype, 3),
        };

        // Each step holds a run of each slot. The runs differ in length, so the slots keep other
        // hidden indexes, and the second slot starts right after the last row of the first. The
        // logits of 2 slots and 3 drafts hold 4 rows, so the first run of the first step takes
        // none.
        const steps = [_][2]Run{
            .{
                .{ .slot = 0, .pos = 0, .len = 3, .logits = false },
                .{ .slot = 1, .pos = 0, .len = 2, .logits = true },
            },
            .{
                .{ .slot = 1, .pos = 2, .len = 1, .logits = true },
                .{ .slot = 0, .pos = 3, .len = 2, .logits = true },
            },
            .{
                .{ .slot = 0, .pos = 5, .len = 1, .logits = true },
                .{ .slot = 1, .pos = 3, .len = 1, .logits = true },
            },
        };
        for (steps) |runs| {
            var rows_buf: [5]StepRow = undefined;
            var n: usize = 0;
            for (runs) |run| {
                _ = rowsOf(run, run.slot, rows_buf[n..]);
                n += run.len;
            }

            try both.stepBatch(rows_buf[0..n]);
            try expectSlotsMatch(&both, &twins, runs, rows_buf[0..n]);
        }
    }
}

/// One run of consecutive positions of a slot in a step, and whether its rows want logits.
const Run = struct { slot: u32, pos: u32, len: u32, logits: bool };

/// Write the rows of `run` on `slot` into `out`. A twin takes the run on its slot 0.
fn rowsOf(run: Run, slot: u32, out: []StepRow) []StepRow {
    assert(out.len >= run.len);

    for (out[0..run.len], 0..) |*r, i| {
        const pos = run.pos + @as(u32, @intCast(i));
        r.* = .{ .slot = slot, .token = sequence[pos], .pos = pos, .want_logits = run.logits };
    }

    return out[0..run.len];
}

/// Step each run on the twin of its slot, then compare the logits rows, the hidden rows, the
/// hidden index, and the block KV rows of the run with those of `both`.
fn expectSlotsMatch(both: *Runner, twins: *[2]Runner, runs: [2]Run, rows: []const StepRow) !void {
    const vocab = both.card.vocab_size;
    var n_rows: usize = 0;
    var first: usize = 0;
    for (runs) |run| {
        const twin = &twins[run.slot];
        var twin_rows: [5]StepRow = undefined;
        try twin.stepBatch(rowsOf(run, 0, &twin_rows));
        n_rows += run.len;
        if (run.logits) {
            const got = both.logits[first * vocab ..][0 .. run.len * vocab];
            try testing.expectEqualSlices(f32, twin.logits[0 .. run.len * vocab], got);
            first += run.len;
        }

        try testing.expectEqual(twin.hidden_index[0], both.hidden_index[run.slot]);
        const hidden_len = twin.last_hidden.len;
        const hidden = both.last_hidden[run.slot * hidden_len ..][0..hidden_len];
        try testing.expectEqualSlices(f32, twin.last_hidden, hidden);

        var want_buf: [4096]u8 = undefined;
        var got_buf: [4096]u8 = undefined;
        for (0..run.pos + run.len) |p| {
            const pos: u32 = @intCast(p);
            const want = blockKvRowOf(twin, 0, pos, &want_buf);
            try testing.expectEqualSlices(u8, want, blockKvRowOf(both, run.slot, pos, &got_buf));
        }
    }

    assert(n_rows == rows.len);
}

/// A runner that counts the prefill chunks that `generate.prefillChunks` gives it.
const ChunkCounter = struct {
    inner: *Runner,
    max_seq: u32,
    prefill_batch_max: u32,
    chunks: u32 = 0,

    fn of(inner: *Runner) ChunkCounter {
        return .{
            .inner = inner,
            .max_seq = inner.max_seq,
            .prefill_batch_max = inner.prefill_batch_max,
        };
    }

    pub fn prefillBatch(self: *ChunkCounter, ids: []const u32, pos: u32) ![]f32 {
        self.chunks += 1;
        return self.inner.prefillBatch(ids, pos);
    }

    pub fn prefillBatchNoLogits(self: *ChunkCounter, ids: []const u32, pos: u32) !void {
        self.chunks += 1;
        return self.inner.prefillBatchNoLogits(ids, pos);
    }
};

test "--prefill-chunk 1, 2, and 3 with drafting on prefill in chunks of that size" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();

    const arena = arena_state.allocator();
    var pool: Pool = undefined;
    try pool.init(testing.io, 1, 0);
    defer pool.deinit();

    // The scratch of 3 drafts holds 4 rows, which is wider than each chunk here.
    const file = try File.init(arena, .{ .nextn_layers = 1 });
    for ([_]u32{ 1, 2, 3 }) |chunk| {
        var runners: [2]Runner = undefined;
        for (&runners, [_]u32{ 0, 3 }) |*r, draft_rows_max| {
            r.* = try Runner.init(arena, &file.loaded, .{
                .plan = kv_budget.pinned(1, window),
                .max_rows = chunk,
                .pool = &pool,
                .policy = .{ .n_threads = 1 },
                .kv_dtype = .f32,
                .draft_rows_max = draft_rows_max,
            });
        }

        var off: ChunkCounter = .of(&runners[0]);
        var on: ChunkCounter = .of(&runners[1]);
        try testing.expectEqual(chunk, on.prefill_batch_max);
        const want = try generate.prefillChunks(&off, &sequence);
        const want_logits = try arena.dupe(f32, want.last_logits);
        const got = try generate.prefillChunks(&on, &sequence);

        const chunks: u32 = std.math.divCeil(u32, sequence.len, chunk) catch unreachable;
        try testing.expectEqual(chunks, off.chunks);
        try testing.expectEqual(chunks, on.chunks);
        try testing.expectEqual(want.pos, got.pos);
        try testing.expectEqualSlices(f32, want_logits, got.last_logits);
    }
}

test "a draft step needs a next-token block, and a verify run does not" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();

    const arena = arena_state.allocator();
    var pool: Pool = undefined;
    try pool.init(testing.io, 1, 0);
    defer pool.deinit();

    const plain = try File.init(arena, .{});
    var r = try plain.runner(arena, &pool, .f32, 1);
    try testing.expectEqual(@as(usize, 0), r.block_layers.len);
    try testing.expectEqual(@as(usize, 0), r.last_hidden.len);
    try testing.expectError(error.MissingTensor, r.draftStep(0, sequence[0], 0, .last_hidden));

    const run = [_]StepRow{
        .{ .slot = 0, .token = sequence[0], .pos = 0, .want_logits = true },
        .{ .slot = 0, .token = sequence[1], .pos = 1, .want_logits = true, .draft = true },
    };
    try r.stepBatch(&run);
    try r.commitDrafts(0, 1);
}

test "the draft logits of the Q4_0 and the Q8_0 block stay inside a bound of the f64 block" {
    for ([_]test_gguf.NextnDtype{ .q4_0, .q8_0 }) |nextn_dtype| {
        try expectDraftLogits(.{ .nextn_layers = 1, .nextn_dtype = nextn_dtype });
    }
}

test "the draft logits of the rotated twin stay inside a bound of the f64 block" {
    for ([_]test_gguf.NextnDtype{ .q4_0, .q8_0 }) |nextn_dtype| {
        try expectDraftLogits(.{
            .nextn_layers = 1,
            .nextn_dtype = nextn_dtype,
            .hadamard_block = 16,
        });
    }
}

/// Step the first `prompt` tokens, then run a draft step and a chained one, and compare both
/// logits rows with the f64 block. The f64 block reads the hidden rows that the trunk kept.
fn expectDraftLogits(options: test_gguf.Options) !void {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();

    const arena = arena_state.allocator();
    var pool: Pool = undefined;
    try pool.init(testing.io, 1, 0);
    defer pool.deinit();

    const file = try File.init(arena, options);
    const card = &file.loaded.card;
    assert((card.hadamard_rotation != null) == (options.hadamard_block != null));
    const d = card.embedding_length;
    var r = try file.runner(arena, &pool, .f32, 3);
    var ref: Reference = .{ .card = card };

    // Step the prompt. The block row of each position pairs its token with the hidden row of
    // the position before it.
    const prompt = 5;
    var h_prev: [Reference.d_max]f64 = @splat(0);
    for (sequence[0..prompt], 0..) |token, pos| {
        _ = try r.step(token, @intCast(pos));
        var unused: [Reference.d_max]f64 = undefined;
        ref.row(token, @intCast(pos), h_prev[0..d], unused[0..d]);
        for (h_prev[0..d], r.last_hidden[0..d]) |*h, v| {
            h.* = v;
        }
    }

    // The first draft step pairs the next token with the last hidden row of the trunk.
    var out: [Reference.d_max]f64 = undefined;
    const token = sequence[prompt];
    const first = try arena.dupe(f32, try r.draftStep(0, token, prompt, .last_hidden));
    ref.row(token, prompt, h_prev[0..d], out[0..d]);
    try expectWithin(&ref, out[0..d], first);

    // The chained step pairs the draft with the output row of the first draft step.
    const draft = argmax(first);
    const chained = try r.draftStep(0, draft, prompt + 1, .chained);
    var out2: [Reference.d_max]f64 = undefined;
    ref.row(draft, prompt + 1, out[0..d], out2[0..d]);
    try expectWithin(&ref, out2[0..d], chained);
}

/// Each logit of `got` lies within the bound of the f64 logit of `hidden`.
fn expectWithin(ref: *const Reference, hidden: []const f64, got: []const f32) !void {
    // Six matmuls lie on the longest path: the pair projection, v, o, gate, down, and the head. A
    // dot product of n terms adds at most n u of relative error. The norms, the softmax, the rope,
    // and the gates add a few u each, and the norms rescale, so the errors add along the path. A
    // rotated file adds one rounding to each folded weight and a few to each rotated input. The
    // bound is four times the sum of the dot lengths, in u of the largest logit.
    const c = ref.card;
    const d = c.embedding_length;
    const path = 2 * d + d + c.n_heads * c.head_dim + d + c.feed_forward_length + d;
    const vocab = c.vocab_size;
    assert(got.len == vocab);

    var want: [test_gguf.tokens.len]f64 = undefined;
    ref.logits(hidden, want[0..vocab]);
    var scale: f64 = 0;
    for (want[0..vocab]) |v| {
        scale = @max(scale, @abs(v));
    }

    try testing.expect(scale > 0);
    const u: f64 = std.math.pow(f64, 2, -24);
    const bound = 4 * @as(f64, @floatFromInt(path)) * u * scale;
    for (want[0..vocab], got) |w, g| {
        try testing.expect(@abs(w - g) <= bound);
    }
}

fn argmax(row: []const f32) u32 {
    var best: usize = 0;
    for (row, 0..) |v, i| {
        if (v > row[best]) {
            best = i;
        }
    }

    return @intCast(best);
}

/// The next-token block of the test file in f64, from the closed forms of its weights. It keeps
/// its own K and V rows for each position.
const Reference = struct {
    card: *const loader.ModelCard,
    k_rows: [window][kv_max]f64 = undefined,
    v_rows: [window][kv_max]f64 = undefined,

    const d_max = 32;
    const kv_max = 16;
    const q_max = 64;
    const ffn_max = 64;

    /// One block row: `token` at `pos` with the hidden row `h`. It stores the K and V rows of
    /// `pos` and writes the output row after the head norm into `out`.
    fn row(self: *Reference, token: u32, pos: u32, h: []const f64, out: []f64) void {
        const c = self.card;
        const d = c.embedding_length;
        const hd = c.head_dim;
        const n_heads = c.n_heads;
        const kv_dim = c.n_kv_heads * hd;
        const q_dim = n_heads * hd;
        const ffn = c.feed_forward_length;
        assert(d <= d_max);
        assert(kv_dim <= kv_max);
        assert(q_dim <= q_max);
        assert(ffn <= ffn_max);

        // The pair, then its projection into the residual.
        var e: [d_max]f64 = undefined;
        for (e[0..d], 0..) |*v, j| {
            v.* = test_gguf.matrixValue(0, token * d + j);
        }

        var pair: [2 * d_max]f64 = undefined;
        rmsnorm(e[0..d], fill(.nextn_enorm), c.rms_norm_eps, pair[0..d]);
        rmsnorm(h, fill(.nextn_hnorm), c.rms_norm_eps, pair[d .. 2 * d]);
        var x: [d_max]f64 = undefined;
        matvec(salt(.nextn_eh_proj), pair[0 .. 2 * d], x[0..d]);

        // The attention layer: q and its gate, k, v, their norms, the rope, and the KV rows.
        var xn: [d_max]f64 = undefined;
        rmsnorm(x[0..d], fill(.attn_norm), c.rms_norm_eps, &xn);
        var qg: [2 * q_max]f64 = undefined;
        matvec(salt(.attn_q), xn[0..d], qg[0 .. 2 * q_dim]);
        const k = self.k_rows[pos][0..kv_dim];
        const v = self.v_rows[pos][0..kv_dim];
        matvec(salt(.attn_k), xn[0..d], k);
        matvec(salt(.attn_v), xn[0..d], v);
        var q: [q_max]f64 = undefined;
        var gate: [q_max]f64 = undefined;
        for (0..n_heads) |head| {
            @memcpy(q[head * hd ..][0..hd], qg[head * 2 * hd ..][0..hd]);
            @memcpy(gate[head * hd ..][0..hd], qg[head * 2 * hd + hd ..][0..hd]);
            const qh = q[head * hd ..][0..hd];
            rmsnorm(qh, fill(.attn_q_norm), c.rms_norm_eps, qh);
            rope(c, qh, pos);
        }

        for (0..c.n_kv_heads) |head| {
            const kh = k[head * hd ..][0..hd];
            rmsnorm(kh, fill(.attn_k_norm), c.rms_norm_eps, kh);
            rope(c, kh, pos);
        }

        // Attend each head over the positions `0..=pos`, then gate it.
        var attn: [q_max]f64 = undefined;
        const group = n_heads / c.n_kv_heads;
        const scale = 1.0 / @sqrt(@as(f64, @floatFromInt(hd)));
        for (0..n_heads) |head| {
            const kv_head = head / group;
            const qh = q[head * hd ..][0..hd];
            var scores: [window]f64 = undefined;
            var top: f64 = -std.math.inf(f64);
            for (scores[0 .. pos + 1], 0..) |*s, t| {
                var dot: f64 = 0;
                for (qh, self.k_rows[t][kv_head * hd ..][0..hd]) |a, b| {
                    dot += a * b;
                }

                s.* = dot * scale;
                top = @max(top, s.*);
            }

            var sum: f64 = 0;
            for (scores[0 .. pos + 1]) |*s| {
                s.* = @exp(s.* - top);
                sum += s.*;
            }

            const oh = attn[head * hd ..][0..hd];
            @memset(oh, 0);
            for (scores[0 .. pos + 1], 0..) |s, t| {
                for (oh, self.v_rows[t][kv_head * hd ..][0..hd]) |*o, vv| {
                    o.* += s / sum * vv;
                }
            }

            for (oh, gate[head * hd ..][0..hd]) |*o, g| {
                o.* *= 1.0 / (1.0 + @exp(-g));
            }
        }

        var mix: [d_max]f64 = undefined;
        matvec(salt(.attn_o), attn[0..q_dim], mix[0..d]);
        for (x[0..d], mix[0..d]) |*a, b| {
            a.* += b;
        }

        // The FFN and its residual, then the head norm.
        rmsnorm(x[0..d], fill(.ffn_norm), c.rms_norm_eps, &xn);
        var g: [ffn_max]f64 = undefined;
        var up: [ffn_max]f64 = undefined;
        matvec(salt(.ffn_gate), xn[0..d], g[0..ffn]);
        matvec(salt(.ffn_up), xn[0..d], up[0..ffn]);
        for (g[0..ffn], up[0..ffn]) |*a, b| {
            a.* = a.* / (1.0 + @exp(-a.*)) * b;
        }

        matvec(salt(.ffn_down), g[0..ffn], mix[0..d]);
        for (x[0..d], mix[0..d]) |*a, b| {
            a.* += b;
        }

        rmsnorm(x[0..d], fill(.nextn_head_norm), c.rms_norm_eps, out);
    }

    /// The shared head on `hidden`. The head is a model tensor, so its salt is 0.
    fn logits(self: *const Reference, hidden: []const f64, out: []f64) void {
        assert(hidden.len == self.card.embedding_length);
        matvec(0, hidden, out);
    }

    /// `out = W * in` for a matrix of the test file with the salt `s`, `in.len` inputs, and
    /// `out.len` outputs.
    fn matvec(s: usize, in: []const f64, out: []f64) void {
        for (out, 0..) |*o, j| {
            var acc: f64 = 0;
            for (in, 0..) |x, k| {
                acc += test_gguf.matrixValue(s, j * in.len + k) * x;
            }

            o.* = acc;
        }
    }

    fn salt(role: Weight) usize {
        return test_gguf.blockSalt(role);
    }

    fn fill(role: Weight) f64 {
        return test_gguf.blockVectorFill(role);
    }

    fn rmsnorm(x: []const f64, w: f64, eps: f32, out: []f64) void {
        assert(out.len == x.len);

        var sum_sq: f64 = 0;
        for (x) |v| {
            sum_sq += v * v;
        }

        const inv = 1.0 / @sqrt(sum_sq / @as(f64, @floatFromInt(x.len)) + @as(f64, eps));
        for (x, out) |v, *o| {
            o.* = v * inv * w;
        }
    }

    /// The rope of one head at `pos`: pair `(i, i + rope_dim / 2)` turns by `pos * theta_i`.
    fn rope(c: *const loader.ModelCard, x: []f64, pos: u32) void {
        const half = c.rope_dim_count / 2;
        for (0..half) |i| {
            const exponent = -2.0 * @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(2 * half));
            const theta = std.math.pow(f64, c.rope_freq_base, exponent);
            const angle = @as(f64, @floatFromInt(pos)) * theta;
            const a = x[i];
            const b = x[i + half];
            x[i] = a * @cos(angle) - b * @sin(angle);
            x[i + half] = a * @sin(angle) + b * @cos(angle);
        }
    }
};
