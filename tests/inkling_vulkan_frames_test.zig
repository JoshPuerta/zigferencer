//! The Inkling-2 GPU runner with expert frames, on the tiny Inkling file of `test_gguf`: 8 layers
//! of 8 experts, 3 picks per row, and both down quants.
//!
//! Value independence. The frame table changes where a kernel reads an expert, never what it
//! reads. So the routes and the logits of a run are equal bit for bit at every count of device
//! frames, and equal to the run with frames off. The runs mix decode steps on the ring with
//! prefill chunks of many rows, so plans ride on ring recordings and on batch recordings.
//!
//! Counters. Each run must do the work that it claims to check: the runs with few device frames
//! must read host frames and exchange frames. At every count the picks are the rows times the
//! visits times the picks of a row, all device frames read no host frame, and zero device frames
//! read every pick from a host frame. No plan of another epoch reaches `record`.
//!
//! Scrub. After each run every frame holds the bytes of the expert that its table names.
//!
//! The tests open their context through `vulkan_device.zig`, so the environment can select the
//! software device. They return `error.SkipZigTest` without a Vulkan device.

const std = @import("std");
const zigferencer = @import("zigferencer");
const vulkan_device = @import("vulkan_device.zig");

const loader = zigferencer.loader;
const kv_budget = zigferencer.kv_budget;
const limits = zigferencer.limits;
const step_row = zigferencer.step_row;
const test_gguf = zigferencer.test_gguf;
const kernels = zigferencer.ops_vulkan;
const upload = zigferencer.inkling_upload;
const StepRow = step_row.StepRow;
const Runner = zigferencer.family.Of(.inkling2_loop).Fused;
const Context = zigferencer.vulkan_ctx.Context;

const Allocator = std.mem.Allocator;
const assert = std.debug.assert;
const testing = std.testing;

// -- constants --------------------------------------------------------------

/// The window of every runner here: the prompt and the fed ids.
const test_window: u32 = 40;

/// The most rows of one step: the per-row matmul bound of every driver, so a step shape never
/// changes the bits of a row.
const test_rows: u32 = 8;

const vocab = test_gguf.tokens.len;

/// The tokens of a run: a prompt of `test_rows` ids, then 32 fed ids.
const tokens = [test_window]u32{
    3, 1, 4, 1, 5, 2, 6, 5, 3, 5, 0, 7, 2, 4, 6, 7, 1, 0, 5, 3,
    7, 2, 1, 6, 0, 4, 4, 3, 2, 7, 6, 1, 5, 0, 2, 3, 6, 0, 3, 7,
};

/// The calls of a run: a prefill chunk of the prompt, decode steps on the ring, a prefill chunk of
/// fed ids, and decode steps again. Each entry is the rows of one call.
const calls = [_]u32{test_rows} ++ [_]u32{1} ** 16 ++ [_]u32{test_rows} ++ [_]u32{1} ** 8;

/// The seeds of the property of step shapes. A failure prints its seed.
const shape_seeds = [_]u64{ 0x0E7F_F001, 0x0E7F_F002, 0x0E7F_F003 };

comptime {
    var total: u32 = 0;
    for (calls) |n| {
        total += n;
    }
    assert(total == test_window);
}

// -- fixtures ---------------------------------------------------------------

/// The parsed tiny file, and the bytes that the scrub source splits.
const Tiny = struct {
    loaded: loader.Loaded,

    fn init(arena: Allocator) !Tiny {
        const built = try test_gguf.buildInkling(arena);
        const name = "inkling.gguf";
        const parsed = try zigferencer.parser.parse(arena, built.bytes);
        const card = try loader.cardFromParsed(parsed, name, .debug);
        const refs = try loader.bindTensors(arena, parsed, built.bytes, name, .debug);
        const loaded: loader.Loaded = .{
            .shards = &.{},
            .parsed = parsed,
            .card = card,
            .tensors = refs,
        };
        return .{ .loaded = loaded };
    }
};

/// The plan of the planner for `n_slots`, with no device budget.
fn planOf(loaded: *const loader.Loaded, n_slots: u32) !kv_budget.KvPlan {
    const ceiling = limits.contextCeiling(loaded.card.context_length, null);
    return kv_budget.kvPlan(
        try Runner.kvCaps(loaded, ceiling, 0, .other, n_slots, .f32),
        Runner.kvCostModel(loaded.card, .f32),
        .{ .window = test_window, .slots = n_slots, .batch = @min(n_slots, 8) },
    );
}

/// A runner with `dev` device frames per layer and the policy of the family, or with frames off
/// for null.
fn initRunner(ctx: *const Context, loaded: *const loader.Loaded, dev: ?u32, n_slots: u32) !*Runner {
    return initPolicy(ctx, loaded, dev, n_slots, null);
}

fn initPolicy(
    ctx: *const Context,
    loaded: *const loader.Loaded,
    dev: ?u32,
    n_slots: u32,
    policy: ?zigferencer.expert_frames.Policy,
) !*Runner {
    return Runner.initOptions(testing.allocator, ctx, loaded, .{
        .plan = try planOf(loaded, n_slots),
        .kv_dtype = .f32,
        .max_rows = test_rows,
        .frames = if (dev) |n| .{ .budget = .{ .device_frames = n }, .policy = policy } else null,
    });
}

/// The recency key with no margin: each host pick that finds a victim takes its frame, so a plan
/// rides on nearly every recording.
const lru: zigferencer.expert_frames.Policy = .{ .key_rule = .recency, .margin = 0 };

/// The policy of the family: the aged count with a half-life of 64 steps, and a margin of 2.
const family_policy: zigferencer.expert_frames.Policy = .{
    .key_rule = .{ .aged_count = .{ .half_life = 64 } },
    .margin = 2,
};

/// The sink that keeps the expert items of a walk.
const ExpertSink = struct {
    gate_up: [limits.max_layers]?upload.Item = @splat(null),
    down: [limits.max_layers]?upload.Item = @splat(null),

    pub fn put(self: *ExpertSink, site: upload.Site, item: upload.Item) !void {
        switch (site) {
            .layer => |at| switch (at.field) {
                .gate_up => self.gate_up[at.index] = item,
                .down => self.down[at.index] = item,
                else => {},
            },
            else => {},
        }
    }
};

/// The source of the scrub: the parts of each expert, split here from the tensors of the file.
const FileParts = struct {
    arena: Allocator,
    items: ExpertSink,
    shapes: []const upload.FrameShape,
    n_experts: u32,

    fn init(arena: Allocator, loaded: *const loader.Loaded) !FileParts {
        const card = &loaded.card;
        const shapes = try arena.alloc(upload.FrameShape, card.n_layers);
        try upload.frameShapes(card, loaded.tensors, shapes);
        var items: ExpertSink = .{};
        try upload.walk(card, loaded.tensors, &items);
        const experts = card.moe.?.experts;
        return .{ .arena = arena, .items = items, .shapes = shapes, .n_experts = experts };
    }

    pub fn part(self: *const FileParts, layer: u32, p: u32, expert: u32) []const u8 {
        const shape = &self.shapes[layer];
        const gate_up = p < shape.gate_up_parts;
        const item = if (gate_up) self.items.gate_up[layer].? else self.items.down[layer].?;
        const first: u32 = if (gate_up) 0 else shape.gate_up_parts;
        const n: u32 = if (gate_up) shape.gate_up_parts else shape.n - shape.gate_up_parts;
        const tensor = item.source.bytes;
        const expert_bytes = tensor.len / self.n_experts;
        const src = tensor[expert * expert_bytes ..][0..expert_bytes];
        var outs: [kernels.planes_max][]u8 = undefined;
        for (outs[0..n], shape.strides[first..][0..n]) |*out, stride| {
            out.* = self.arena.alloc(u8, stride) catch @panic("out of memory");
        }

        switch (item.form) {
            .planes => |form| kernels.splitPlanes(form, src, outs[0..n]),
            .q2_0 => kernels.splitQ20(src, item.in, item.out / self.n_experts, outs[0], outs[1]),
            else => unreachable,
        }
        return outs[p - first];
    }
};

/// The logits of the last row of each call, and the route ids of every row of each call.
const Trace = struct {
    logits: std.ArrayList(f32) = .empty,
    routes: std.ArrayList(u32) = .empty,
};

/// Run `calls` over `tokens` on slot 0. A call of one row takes the decode ring, and a wider call
/// takes a prefill chunk. A frames runner adds the route ids of each call.
fn runCalls(arena: Allocator, r: *Runner, trace: *Trace) !void {
    var pos: u32 = 0;
    for (calls) |n| {
        const logits = if (n == 1)
            try r.step(tokens[pos], pos)
        else
            try r.prefillBatch(tokens[pos..][0..n], pos);
        try trace.logits.appendSlice(arena, logits);
        if (r.frames) |*f| {
            const used: usize = r.layout.used;
            const stride = Runner.prefill_rows_max * used;
            const ids = f.route_stage.sliceTyped(u32, r.layout.visits * stride);
            for (0..r.layout.visits) |v| {
                try trace.routes.appendSlice(arena, ids[v * stride ..][0 .. n * used]);
            }
            try expectPlansOfOwnLayer(r, ids[0 .. r.layout.visits * stride], n);
        }

        pos += n;
    }

    assert(pos == test_window);
}

/// Each queued plan pairs a pick of its own layer in the last step with a device expert that the
/// layer did not pick. The values cannot show a plan of the wrong picks, so this check does.
fn expectPlansOfOwnLayer(r: *const Runner, ids: []const u32, n: u32) !void {
    const f = &r.frames.?;
    const stride = Runner.prefill_rows_max * r.layout.used;
    for (f.queued, f.tables, 0..) |queued, *table, layer| {
        const plan = queued orelse continue;
        var picked = zigferencer.expert_frames.ExpertSet.initEmpty();
        for (r.plan.visits, 0..) |visit, v| {
            if (visit.layer != layer) continue;
            for (ids[v * stride ..][0 .. n * r.layout.used]) |e| {
                picked.set(e);
            }
        }

        try testing.expect(plan.pairs.len > 0);
        for (plan.pairs) |pair| {
            try testing.expect(picked.isSet(pair.host));
            try testing.expect(!picked.isSet(pair.victim));
            try testing.expect(!table.onDevice(pair.host) or table.pending.held);
        }
    }
}

/// Equal bits, with the first differing index in the failure.
fn expectSameBits(want: []const f32, got: []const f32) !void {
    try testing.expectEqualSlices(
        u32,
        std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(want)),
        std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(got)),
    );
}

// -- tests ------------------------------------------------------------------

test "frames: the routes and the logits are equal at every count of device frames" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const tiny = try Tiny.init(arena);
    const loaded = &tiny.loaded;
    const experts = loaded.card.moe.?.experts;
    const used = loaded.card.moe.?.experts_used;
    const source = try FileParts.init(arena, loaded);

    var ctx = try vulkan_device.openContext(testing.allocator);
    defer ctx.deinit();

    var off: Trace = .{};
    {
        const r = try initRunner(&ctx, loaded, null, 1);
        defer r.deinit();
        try runCalls(arena, r, &off);
        try testing.expect(r.framesTotal() == null);
    }

    var first: ?Trace = null;
    const Run = struct { dev: u32, policy: ?zigferencer.expert_frames.Policy = null };
    const runs = [_]Run{
        .{ .dev = experts },             .{ .dev = used }, .{ .dev = 1 }, .{ .dev = 0 },
        .{ .dev = used, .policy = lru },
    };
    for (runs) |run| {
        const dev = run.dev;
        const r = try initPolicy(&ctx, loaded, dev, 1, run.policy);
        defer r.deinit();
        for (r.frames.?.tables) |*table| {
            try testing.expectEqual(run.policy orelse family_policy, table.config.policy);
        }
        var got: Trace = .{};
        try runCalls(arena, r, &got);
        try expectSameBits(off.logits.items, got.logits.items);
        if (first) |want| {
            try testing.expectEqualSlices(u32, want.routes.items, got.routes.items);
        } else {
            first = got;
        }

        // The counters of the run: each pick reads one tier, and no stale plan reached a table.
        const c = r.framesTotal().?;
        std.debug.print("frames dev={d}: {any}\n", .{ dev, c });
        try testing.expectEqual(@as(u64, test_window), c.rows);
        try testing.expectEqual(test_window * @as(u64, r.layout.visits) * used, c.picks);
        try testing.expectEqual(@as(u64, 0), c.refused);
        try testing.expect(c.host_reads <= c.picks);
        if (dev == experts) {
            try testing.expectEqual(@as(u64, 0), c.host_reads);
            try testing.expectEqual(@as(u64, 0), c.exchanges);
        } else if (dev == 0) {
            try testing.expectEqual(c.picks, c.host_reads);
            try testing.expectEqual(@as(u64, 0), c.exchanges);
        } else {
            try testing.expect(c.host_reads > 0);
            try testing.expect(c.exchanges > 0);
        }

        // After the run every frame holds the expert that its table names.
        const found = try r.scrubFrames(&source);
        try testing.expect(found.clean());
    }
}

test "frames: a dropped recording leaves the device as the tables, and the bits stay" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const tiny = try Tiny.init(arena);
    const loaded = &tiny.loaded;
    const source = try FileParts.init(arena, loaded);

    var ctx = try vulkan_device.openContext(testing.allocator);
    defer ctx.deinit();

    // The same calls on two runners: a decode on the ring until a recording holds a plan, a clone
    // that drops that recording, and more decode steps.
    var want: Trace = .{};
    var got: Trace = .{};
    for ([_]?u32{ null, 1 }, [_]*Trace{ &want, &got }) |dev, trace| {
        const r = try initPolicy(&ctx, loaded, dev, 2, lru);
        defer r.deinit();
        var pos: u32 = 0;
        var dropped_at: ?u32 = null;
        while (pos < test_window) : (pos += 1) {
            try trace.logits.appendSlice(arena, try r.step(tokens[pos], pos));
            const held = if (r.frames) |f| f.held != null else pos == 12;
            if (dropped_at == null and pos >= 8 and held) {
                dropped_at = pos;
                try r.cloneSlotState(0, 1, pos + 1);
                if (r.frames != null) {
                    const before = r.framesTotal().?.dropped;
                    const found = try r.scrubFrames(&source);
                    try testing.expect(found.clean());
                    try testing.expect(r.framesTotal().?.dropped > before);
                }
            }
        }

        try testing.expect(dropped_at != null);
        if (r.frames != null) {
            const found = try r.scrubFrames(&source);
            try testing.expect(found.clean());
            try testing.expectEqual(@as(u64, 0), r.framesTotal().?.refused);
        }
    }

    try expectSameBits(want.logits.items, got.logits.items);
}

test "frames: a reset slot and a clone run as a fresh slot" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const tiny = try Tiny.init(arena);
    const loaded = &tiny.loaded;

    var ctx = try vulkan_device.openContext(testing.allocator);
    defer ctx.deinit();
    const r = try initRunner(&ctx, loaded, 1, 2);
    defer r.deinit();

    // A fresh slot 0 over the first half of the tokens.
    const half = test_window / 2;
    const fresh = try arena.alloc(f32, half * vocab);
    for (0..half) |pos| {
        const at: u32 = @intCast(pos);
        @memcpy(fresh[pos * vocab ..][0..vocab], try r.step(tokens[pos], at));
    }

    // A reset slot runs the same tokens again, after the tables moved.
    try r.resetSlotState(0);
    for (0..half) |pos| {
        const at: u32 = @intCast(pos);
        try expectSameBits(fresh[pos * vocab ..][0..vocab], try r.step(tokens[pos], at));
    }

    // A clone at position 6 continues as the source did.
    try r.resetSlotState(0);
    const fork: u32 = 6;
    for (0..fork) |pos| {
        _ = try r.step(tokens[pos], @intCast(pos));
    }
    try r.cloneSlotState(0, 1, fork);
    var pos = fork;
    while (pos < half) : (pos += 1) {
        const row: StepRow = .{ .slot = 1, .token = tokens[pos], .pos = pos, .want_logits = true };
        try r.stepBatch(&.{row});
        try expectSameBits(fresh[pos * vocab ..][0..vocab], r.logits[0..vocab]);
    }

    try testing.expectEqual(@as(u64, 0), r.framesTotal().?.refused);
}

test "frames: a short budget and a count past the experts refuse before any allocation" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const tiny = try Tiny.init(arena);
    const loaded = &tiny.loaded;
    const experts = loaded.card.moe.?.experts;

    var ctx = try vulkan_device.openContext(testing.allocator);
    defer ctx.deinit();
    const plan = try planOf(loaded, 1);
    const refusals = [_]struct { frames: Runner.FramesOption, err: anyerror }{
        // The spare frames alone pass a device budget of one byte.
        .{
            .frames = .{ .budget = .{ .bytes = .{ .device = 1, .host = 1 << 30 } } },
            .err = error.DeviceFramesShort,
        },
        // No device frame and no spare frame: every expert needs a host frame.
        .{
            .frames = .{ .budget = .{ .bytes = .{ .device = 0, .host = 1 } }, .spare_frames = 0 },
            .err = error.HostFramesShort,
        },
        .{
            .frames = .{ .budget = .{ .device_frames = experts + 1 } },
            .err = error.FramesPastExperts,
        },
    };
    for (refusals) |refusal| {
        const got = Runner.initOptions(testing.allocator, &ctx, loaded, .{
            .plan = plan,
            .kv_dtype = .f32,
            .max_rows = test_rows,
            .frames = refusal.frames,
        });
        try testing.expectError(refusal.err, got);
    }
}

test "frames: random step shapes over two slots give the bits of the all-device run" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const tiny = try Tiny.init(arena);
    const loaded = &tiny.loaded;
    const experts = loaded.card.moe.?.experts;
    const source = try FileParts.init(arena, loaded);

    var ctx = try vulkan_device.openContext(testing.allocator);
    defer ctx.deinit();

    for (shape_seeds) |seed| {
        errdefer std.debug.print("frames shapes: seed 0x{x}\n", .{seed});
        var prng: std.Random.DefaultPrng = .init(seed);
        const random = prng.random();
        const dev = random.uintLessThan(u32, experts);

        // One shape list for both runners: rows of slot 0, then rows of slot 1.
        var shapes: [2 * test_window][2]u32 = undefined;
        var n_shapes: usize = 0;
        var left: [2]u32 = .{ test_window, test_window };
        while (left[0] + left[1] > 0) : (n_shapes += 1) {
            var shape: [2]u32 = .{ 0, 0 };
            while (shape[0] + shape[1] == 0) {
                for (&shape, left) |*rows, l| {
                    rows.* = @min(l, random.uintAtMost(u32, test_rows / 2));
                }
            }
            shapes[n_shapes] = shape;
            left[0] -= shape[0];
            left[1] -= shape[1];
        }

        var traces: [2]std.ArrayList(f32) = .{ .empty, .empty };
        for ([_]u32{ experts, dev }, &traces) |count, *trace| {
            const r = try initRunner(&ctx, loaded, count, 2);
            defer r.deinit();
            var at: [2]u32 = .{ 0, 0 };
            for (shapes[0..n_shapes]) |shape| {
                const logits = if (shape[0] == 1 and shape[1] == 0)
                    try r.step(tokens[at[0]], at[0])
                else blk: {
                    var rows: [test_rows]StepRow = undefined;
                    var n: usize = 0;
                    for (shape, 0..) |count_rows, slot| {
                        for (0..count_rows) |_| {
                            const p = at[slot];
                            // Slot 1 runs the tokens in reverse, so the two slots pick apart.
                            const token = if (slot == 0) tokens[p] else tokens[test_window - 1 - p];
                            rows[n] = .{
                                .slot = @intCast(slot),
                                .token = token,
                                .pos = p,
                                .want_logits = false,
                            };
                            at[slot] += 1;
                            n += 1;
                        }
                    }
                    rows[n - 1].want_logits = true;
                    try r.stepBatch(rows[0..n]);
                    break :blk r.logits[0..vocab];
                };
                if (shape[0] == 1 and shape[1] == 0) {
                    at[0] += 1;
                }
                try trace.appendSlice(arena, logits);
            }

            const c = r.framesTotal().?;
            try testing.expectEqual(@as(u64, 0), c.refused);
            try testing.expectEqual(@as(u64, 2 * test_window), c.rows);
            const found = try r.scrubFrames(&source);
            try testing.expect(found.clean());
        }

        try expectSameBits(traces[0].items, traces[1].items);
    }
}
