//! Rotation gate of the qwen fused runner: a model with folded weights on the GPU.
//!
//! File. The model is the rotated twin of `test_gguf` at its device shape: every matrix but the
//! two GDN gate projections is folded, `ssm_out` reads the grouped head order, and the three sign
//! widths differ. One case holds Q8_0 folded matrices. The other case holds the dtypes of a file
//! with ternary weights: Q2_0 folded matrices and F32 gate projections, so one layer holds two
//! quants and the gate projections take the F32 kernel.
//!
//! Oracle. The CPU runner and the fused runner read the same file, so they hold the same weights.
//! The CPU runner rotates the input of each folded weight in `project`. The fused runner rotates
//! on the device, in the op that writes the input. So the logits of the two runners differ only
//! by the tolerance of the GPU kernels. A missed rotation, a wrong sign vector, or a wrong head
//! order changes the logits by their own size.
//!
//! Steps. One prefill chunk drives the chunk kernels of the GDN. Two decode steps drive the
//! decode kernels. One batch step whose last row alone wants logits drives the head of a logits
//! suffix, which compacts through the rotated rows. One slot holds the logits of one row.
//!
//! Same-slot runs. A step of 2 to 8 rows of one slot takes one dispatch of the Q2_0 span matvec
//! for each Q2_0 matrix. The oracle is the fused runner itself: the logits of each row must equal
//! those of a single step from the same slot state, bit for bit.
//!
//! Device. `vulkan_device.zig` opens the context, on the software device when the environment
//! asks for it, and it skips the test when Vulkan cannot start.

const std = @import("std");
const zigferencer = @import("zigferencer");
const test_policy = @import("test_policy.zig");
const vulkan_device = @import("vulkan_device.zig");
const loader = zigferencer.loader;
const limits = zigferencer.limits;
const test_gguf = zigferencer.test_gguf;
const StepRow = zigferencer.step_row.StepRow;
const QwenCpu = zigferencer.family.Of(.qwen35).Cpu;
const QwenFused = zigferencer.family.Of(.qwen35).Fused;

// -- fixtures ---------------------------------------------------------------

const window = 32;
const vocab = test_gguf.tokens.len;

/// The largest difference of two logits that the gate takes, as a part of the largest logit. The
/// widest tolerance that a GPU kernel of the path declares is the 1e-3 of the attention, and the
/// two layers and the head hold fewer than ten such kernels in a row.
const logits_bound: f32 = 1e-2;

const prompt = [_]u32{ 2, 5, 3, 7, 4 };
const decode_tokens = [_]u32{ 6, 1 };
const batch_tokens = [_]u32{ 3, 2, 5 };

/// The tokens of a same-slot run, one for each row up to `limits.max_batch`.
const run_tokens = [_]u32{ 6, 1, 3, 2, 5, 7, 4, 6 };

/// The plan holds one slot for each row of a step, and the runs use the slots 0, 1, and 2.
const run_slots: u32 = limits.max_batch;

/// The logits of each step of one runner, in step order.
const Logits = struct {
    entries: [entries_total][vocab]f32 = undefined,
    len: usize = 0,

    const entries_total = 1 + decode_tokens.len + 1;

    fn add(self: *Logits, logits: []const f32) void {
        @memcpy(&self.entries[self.len], logits[0..vocab]);
        self.len += 1;
    }
};

/// The dtypes of the matrices of one twin.
const Dtypes = struct {
    folded: test_gguf.FoldedDtype,
    ssm_gates: test_gguf.GateDtype,
};

/// Write the rotated twin of `dtypes` into `tmp` and load it.
fn loadTwin(
    arena: std.mem.Allocator,
    tmp: *std.testing.TmpDir,
    dtypes: Dtypes,
) !loader.Loaded {
    const io = std.testing.io;
    const built = try test_gguf.build(arena, zigferencer.family.Of(.qwen35).Layer, .{
        .hadamard_block = limits.hadamard_block,
        .folded_dtype = dtypes.folded,
        .ssm_gate_dtype = dtypes.ssm_gates,
        .shape = .device,
    });
    const name = "twin.gguf";
    const file = try tmp.dir.createFile(io, name, .{});
    defer file.close(io);

    var buffer: [4096]u8 = undefined;
    var w = file.writer(io, &buffer);
    try w.interface.writeAll(built.bytes);
    try w.interface.flush();

    const path = try std.fmt.allocPrint(arena, ".zig-cache/tmp/{s}/{s}", .{ &tmp.sub_path, name });
    return loader.loadWith(io, arena, path, .{ .prefault = false, .quiet = true });
}

/// The plan of the fused runner: one slot of `window` positions, with the reservations that the
/// runner checks before it allocates, and no device budget.
fn fusedPlan(loaded: *const loader.Loaded) !zigferencer.kv_budget.KvPlan {
    const ceiling = limits.contextCeiling(loaded.card.context_length, null);
    return zigferencer.kv_budget.kvPlan(
        QwenFused.kvCaps(loaded, ceiling, 0, .other, 1, .f32),
        QwenFused.kvCostModel(loaded.card, .f32),
        .{ .window = window, .slots = 1, .batch = 1 },
    );
}

/// Run the steps of the gate on `runner`: the prompt chunk, the decode steps, then one batch step
/// whose last row alone wants logits.
fn runSteps(runner: anytype, out: *Logits) !void {
    out.add(try runner.prefillBatch(&prompt, 0));

    var pos: u32 = prompt.len;
    for (decode_tokens) |token| {
        out.add(try runner.step(token, pos));
        pos += 1;
    }

    var rows: [batch_tokens.len]StepRow = undefined;
    for (&rows, batch_tokens, 0..) |*row, token, i| {
        row.* = .{ .slot = 0, .token = token, .pos = pos, .want_logits = i + 1 == rows.len };
        pos += 1;
    }

    try runner.stepBatch(&rows);
    out.add(runner.logits[0..vocab]);
}

/// Run the steps of the gate on the CPU runner and on the fused runner over the twin of `dtypes`,
/// and compare the logits of each step.
fn checkTwin(dtypes: Dtypes) !void {
    const io = std.testing.io;
    const gpa = std.testing.allocator;
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();

    const arena = arena_state.allocator();
    const ctxp = try arena.create(zigferencer.vulkan_ctx.Context);
    ctxp.* = try vulkan_device.openContext(arena);
    defer ctxp.deinit();

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    var loaded = try loadTwin(arena, &tmp, dtypes);
    defer loaded.close();

    try std.testing.expect(loaded.card.hadamard_rotation != null);
    const plan = zigferencer.kv_budget.pinned(1, window);

    // The reference: the CPU runner on the same file.
    var want: Logits = .{};
    {
        var pool: test_policy.Pool = undefined;
        try test_policy.startPool(&pool, io, test_policy.policy());
        defer pool.deinit();

        var cpu = try QwenCpu.init(arena, &loaded, .{
            .plan = plan,
            .max_rows = @max(prompt.len, batch_tokens.len),
            .pool = &pool,
            .policy = test_policy.policy(),
            .kv_dtype = .f32,
        });
        try runSteps(&cpu, &want);
    }

    var got: Logits = .{};
    {
        const fused = try QwenFused.init(gpa, ctxp, &loaded, try fusedPlan(&loaded), .f32);
        defer fused.deinit();

        try runSteps(fused, &got);
    }

    try std.testing.expectEqual(Logits.entries_total, want.len);
    try std.testing.expectEqual(want.len, got.len);
    for (want.entries, got.entries, 0..) |want_logits, got_logits, step| {
        var scale: f32 = 0;
        for (want_logits) |v| {
            scale = @max(scale, @abs(v));
        }

        try std.testing.expect(scale > 0);
        for (want_logits, got_logits, 0..) |a, b, i| {
            if (@abs(a - b) <= logits_bound * scale) continue;

            std.debug.print(
                "step {d} logit {d}: cpu {e}, gpu {e}, largest {e}\n",
                .{ step, i, a, b, scale },
            );
            return error.FusedLogitsMismatchCpu;
        }
    }
}

/// The plan of the same-slot runs: slot 0 for the single steps, slot 1 for the runs, and slot 2
/// for the base state, with a step of up to `max_batch` rows. The other slots stay empty.
fn runPlan(loaded: *const loader.Loaded) !zigferencer.kv_budget.KvPlan {
    const ceiling = limits.contextCeiling(loaded.card.context_length, null);
    return zigferencer.kv_budget.kvPlan(
        QwenFused.kvCaps(loaded, ceiling, 0, .other, run_slots, .f32),
        QwenFused.kvCostModel(loaded.card, .f32),
        .{ .window = window, .slots = run_slots, .batch = limits.max_batch },
    );
}

/// Run each row count from 2 to the per-row bound as one step of one slot on the twin of
/// `dtypes`, with logits on every row. Each row must give the logits bytes of a single step.
fn checkSameSlotRuns(dtypes: Dtypes) !void {
    const gpa = std.testing.allocator;
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();

    const arena = arena_state.allocator();
    const ctxp = try arena.create(zigferencer.vulkan_ctx.Context);
    ctxp.* = try vulkan_device.openContext(arena);
    defer ctxp.deinit();

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    var loaded = try loadTwin(arena, &tmp, dtypes);
    defer loaded.close();

    const fused = try QwenFused.init(gpa, ctxp, &loaded, try runPlan(&loaded), .f32);
    defer fused.deinit();

    // The base state: the prompt on slot 0, with a copy on slot 2.
    try fused.resetSlotState(0);
    _ = try fused.prefillBatch(&prompt, 0);
    const base_pos: u32 = prompt.len;
    try fused.cloneSlotState(0, 2, base_pos);

    // The reference: one `step` for each token on slot 0.
    var single: [run_tokens.len][vocab]f32 = undefined;
    for (run_tokens, &single, 0..) |token, *logits, i| {
        @memcpy(logits, (try fused.step(token, base_pos + @as(u32, @intCast(i))))[0..vocab]);
    }

    const bound = limits.rowMatvecMax(ctxp.driver);
    try std.testing.expect(bound <= run_tokens.len);
    var n: u32 = 2;
    while (n <= bound) : (n += 1) {
        try fused.cloneSlotState(2, 1, base_pos);
        var rows: [run_tokens.len]StepRow = undefined;
        for (rows[0..n], run_tokens[0..n], 0..) |*row, token, i| {
            row.* = .{
                .slot = 1,
                .token = token,
                .pos = base_pos + @as(u32, @intCast(i)),
                .want_logits = true,
            };
        }

        try fused.stepBatch(rows[0..n]);
        for (single[0..n], 0..) |*want, i| {
            const got = fused.logits[i * vocab ..][0..vocab];
            if (std.mem.eql(u8, std.mem.sliceAsBytes(got), std.mem.sliceAsBytes(want))) continue;

            std.debug.print("run of {d} rows: row {d} differs from its single step\n", .{ n, i });
            return error.RunRowDiffersFromSingleStep;
        }
    }
}

// -- tests ------------------------------------------------------------------

test "qwen fused rotation: the logits of a folded Q8_0 file equal those of the CPU runner" {
    try checkTwin(.{ .folded = .q8_0, .ssm_gates = .q8_0 });
}

test "qwen fused rotation: the logits of a folded Q2_0 file with F32 gates equal the CPU runner" {
    try checkTwin(.{ .folded = .q2_0, .ssm_gates = .f32 });
}

test "qwen fused same-slot run: each row of a folded Q2_0 file equals a single step" {
    try checkSameSlotRuns(.{ .folded = .q2_0, .ssm_gates = .f32 });
}
