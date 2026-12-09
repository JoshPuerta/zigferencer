//! The visit plan of an Inkling-2 card: a pure table, built once at init, that the step walks.
//!
//! Visits. A token runs the prologue layers `[0, start)` once, the core layers `[start, stop)`
//! for `laps` laps, and the epilogue layers `[stop, n_layers)` once. Visit v runs one physical
//! layer in one lap. Each visit reads the weights of its layer and owns its KV region and its conv
//! state.
//!
//! Depth sources. The model mixes earlier residual streams with learned queries. A source is the
//! normed embedding (`embed`) or the output of an earlier visit (`out`). The builder runs the
//! driver of the model over sources instead of values:
//!
//!   1. A layer with `layer % block == 0` starts a block. Its input joins the blocks after its
//!      attention, and its residual restarts from the attention output.
//!   2. Each lap starts from the prologue output with the blocks of the prologue.
//!   3. A lap past the first reads messages from the lap before: the blocks that lap added after
//!      its first block start (the previous blocks), then its output.
//!   4. The output mix reads the blocks after the last visit, then the last output.
//!
//! So the plan names every source of every mix, and the step holds no list state across laps.
//!
//! Depth buffers. The step keeps a source in a buffer only when a mix or a lap start reads it. The
//! embedding takes buffer 0, and the kept outputs take the next buffers in visit order.
//!
//! KV regions. The global visits and the window visits each take dense indices by visit order.

const std = @import("std");
const limits = @import("../../core/limits.zig");
const loader = @import("../../io/gguf/loader.zig");

const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

// -- types ------------------------------------------------------------------

/// The attention kind of a physical layer.
pub const Kind = enum { global, window };

/// One depth source: the normed embedding, or the output of visit `out`.
pub const Src = union(enum) {
    embed,
    out: u32,

    pub fn eql(a: Src, b: Src) bool {
        return switch (a) {
            .embed => b == .embed,
            .out => |v| b == .out and b.out == v,
        };
    }
};

/// The KV region of a visit: its kind, and its index among the visits of that kind.
pub const KvRegion = struct {
    kind: Kind,
    index: u32,
};

/// One entry of the plan.
pub const Visit = struct {
    layer: u32,
    /// The lap of a core visit. Zero outside the core.
    lap: u32,
    region: KvRegion,
    /// The output of the visit before, or the prologue output at the start of a lap past the first.
    input: Src,
    /// The layer holds an attention query. Layer 0 has none, so its attention reads its input.
    attn_mix: bool,
    /// The blocks that the attention mix reads before the input.
    attn_blocks: []const Src,
    /// The layer starts a block. The header states the rule.
    block_start: bool,
    /// The blocks that the FFN mix reads before the FFN input.
    ffn_blocks: []const Src,
    /// The message sources: the previous blocks, then the output of the lap before. Empty: none.
    messages: []const Src,
    /// The depth buffer that keeps the output. Null: no reader.
    keep: ?u32,
};

pub const VisitPlan = struct {
    visits: []const Visit,
    /// The blocks that the output mix reads before the last output.
    output_blocks: []const Src,
    /// The depth buffer of the output of each visit. Null: no reader.
    out_depth: []const ?u32,
    /// The depth buffers of one row: the embedding and the kept outputs.
    depth_count: u32,
    global_count: u32,
    window_count: u32,

    /// The depth buffer of `src`. The builder keeps every source that a mix reads.
    pub fn depthOf(self: *const VisitPlan, src: Src) u32 {
        return switch (src) {
            .embed => 0,
            .out => |v| self.out_depth[v].?,
        };
    }
};

/// The source lists of the builder. The block rule adds at most one source per layer.
const Blocks = struct {
    items: [limits.max_layers]Src = undefined,
    len: u32 = 0,

    fn push(self: *Blocks, src: Src) void {
        assert(self.len < limits.max_layers);
        self.items[self.len] = src;
        self.len += 1;
    }

    fn slice(self: *const Blocks) []const Src {
        return self.items[0..self.len];
    }
};

/// The driver of the header over sources.
const Builder = struct {
    arena: Allocator,
    k: loader.InklingParams,
    visits: []Visit,
    next: u32 = 0,
    cur: Src = .embed,
    blocks: Blocks = .{},

    fn visit(self: *Builder, layer: u32, lap: u32, messages: []const Src) Allocator.Error!void {
        const v = self.next;
        assert(v < self.visits.len);
        assert(visitLayer(self.k.loop, v) == layer);
        assert(visitLap(self.k.loop, v) == lap);

        const attn_blocks = try self.arena.dupe(Src, self.blocks.slice());
        const block_start = layer % self.k.loop.block == 0;
        if (block_start) {
            self.blocks.push(self.cur);
        }

        self.visits[v] = .{
            .layer = layer,
            .lap = lap,
            .region = kvRegion(self.k, v),
            .input = self.cur,
            .attn_mix = layer > 0,
            .attn_blocks = attn_blocks,
            .block_start = block_start,
            .ffn_blocks = try self.arena.dupe(Src, self.blocks.slice()),
            .messages = messages,
            .keep = null,
        };
        self.cur = .{ .out = v };
        self.next = v + 1;
    }
};

// -- api --------------------------------------------------------------------

/// The physical layer of visit `v`.
pub fn visitLayer(l: loader.LoopParams, v: u32) u32 {
    const core = l.stop - l.start;
    if (v < l.start) return v;
    if (v < l.start + l.laps * core) return l.start + (v - l.start) % core;
    return v - (l.laps - 1) * core;
}

/// The lap of visit `v`. Zero outside the core.
pub fn visitLap(l: loader.LoopParams, v: u32) u32 {
    const core = l.stop - l.start;
    if (v < l.start) return 0;
    if (v < l.start + l.laps * core) return (v - l.start) / core;
    return 0;
}

/// The KV region of visit `v`: the count of the visits of its kind before it.
pub fn kvRegion(k: loader.InklingParams, v: u32) KvRegion {
    const kind = kindOf(k, visitLayer(k.loop, v));
    var index: u32 = 0;
    var w: u32 = 0;
    while (w < v) : (w += 1) {
        if (kindOf(k, visitLayer(k.loop, w)) == kind) {
            index += 1;
        }
    }

    return .{ .kind = kind, .index = index };
}

/// The depth buffers of the plan of `card`, for a budget that holds no allocator. The plan
/// lives in a stack buffer that holds the largest plan at the engine limits.
pub fn depthCount(card: *const loader.ModelCard) u32 {
    var buf: [plan_bytes_max]u8 = undefined;
    var fba: std.heap.FixedBufferAllocator = .init(&buf);
    // The buffer holds the plan at `max_layer_visits` and `max_layers`.
    const plan = visitPlan(fba.allocator(), card) catch unreachable;
    assert(plan.depth_count >= 1);
    return plan.depth_count;
}

/// The bytes of the largest plan: the visits, three source lists of each visit (the two block
/// lists and the messages), the output list, the read marks, and the depth of each output, with
/// one alignment of padding for each slice.
const plan_bytes_max: usize = blk: {
    const v: usize = limits.max_layer_visits;
    const list = (limits.max_layers + 1) * @sizeOf(Src) + @alignOf(Src);
    const visit_bytes = v * @sizeOf(Visit) + @alignOf(Visit);
    const marks = v + v * @sizeOf(?u32) + @alignOf(?u32);
    break :blk visit_bytes + 3 * v * list + list + marks;
};

/// Build the plan of `card`. The arena owns the slices.
pub fn visitPlan(arena: Allocator, card: *const loader.ModelCard) Allocator.Error!VisitPlan {
    const k = card.inkling.?;
    const l = k.loop;
    const n_layers = card.n_layers;
    assert(l.start >= 1);
    assert(l.start < l.stop);
    assert(l.stop <= n_layers);
    assert(l.laps >= 2);
    assert(l.block >= 1);
    assert(l.start % l.block == 0);
    assert(l.stop % l.block == 0);
    const n_visits = k.loop.visits(n_layers);
    assert(n_visits <= limits.max_layer_visits);

    const visits = try arena.alloc(Visit, n_visits);
    var b: Builder = .{ .arena = arena, .k = k, .visits = visits };

    // The prologue.
    var layer: u32 = 0;
    while (layer < l.start) : (layer += 1) {
        try b.visit(layer, 0, &.{});
    }

    // The laps. Each lap past the first restarts from the prologue output.
    const prologue_out = b.cur;
    const prologue_blocks = b.blocks;
    var lap: u32 = 0;
    while (lap < l.laps) : (lap += 1) {
        var messages: []const Src = &.{};
        if (lap > 0) {
            const previous_blocks = b.blocks.slice()[prologue_blocks.len + 1 ..];
            const list = try arena.alloc(Src, previous_blocks.len + 1);
            @memcpy(list[0..previous_blocks.len], previous_blocks);
            list[previous_blocks.len] = b.cur;
            messages = list;
            b.cur = prologue_out;
            b.blocks = prologue_blocks;
        }

        layer = l.start;
        while (layer < l.stop) : (layer += 1) {
            try b.visit(layer, lap, messages);
        }
    }

    // The epilogue.
    layer = l.stop;
    while (layer < n_layers) : (layer += 1) {
        try b.visit(layer, 0, &.{});
    }

    assert(b.next == n_visits);
    const output_blocks = try arena.dupe(Src, b.blocks.slice());
    const plan = try assignDepth(arena, visits, output_blocks);
    assertPlan(&plan, k, n_layers);
    return plan;
}

// -- helpers ----------------------------------------------------------------

/// Give buffer 0 to the embedding and the next buffers to each read output, in visit order.
fn assignDepth(
    arena: Allocator,
    visits: []Visit,
    output_blocks: []const Src,
) Allocator.Error!VisitPlan {
    const read = try arena.alloc(bool, visits.len);
    @memset(read, false);
    markRead(read, output_blocks);
    for (visits, 0..) |v, i| {
        markRead(read, v.attn_blocks);
        markRead(read, v.ffn_blocks);
        markRead(read, v.messages);
        // A lap start reads its input from a buffer, because the visit before wrote another one.
        if (i > 0 and !v.input.eql(.{ .out = @intCast(i - 1) })) {
            markRead(read, &.{v.input});
        }
    }

    const out_depth = try arena.alloc(?u32, visits.len);
    var depth_count: u32 = 1;
    var global_count: u32 = 0;
    for (visits, out_depth, read) |*v, *d, r| {
        d.* = if (r) depth_count else null;
        if (r) {
            depth_count += 1;
        }
        v.keep = d.*;
        if (v.region.kind == .global) {
            global_count += 1;
        }
    }

    return .{
        .visits = visits,
        .output_blocks = output_blocks,
        .out_depth = out_depth,
        .depth_count = depth_count,
        .global_count = global_count,
        .window_count = @as(u32, @intCast(visits.len)) - global_count,
    };
}

fn markRead(read: []bool, list: []const Src) void {
    for (list) |src| {
        switch (src) {
            .embed => {},
            .out => |v| read[v] = true,
        }
    }
}

fn kindOf(k: loader.InklingParams, layer: u32) Kind {
    return if (k.isGlobal(layer)) .global else .window;
}

/// Every source of a visit comes from an earlier visit and has a buffer, and the regions of a
/// kind are dense.
fn assertPlan(plan: *const VisitPlan, k: loader.InklingParams, n_layers: u32) void {
    assert(plan.depth_count <= plan.visits.len + 1);
    var counts = [2]u32{ 0, 0 };
    for (plan.visits, 0..) |v, i| {
        assert(v.layer < n_layers);
        assert(v.messages.len == 0 or v.lap >= 1);
        if (v.lap >= 1) assert(v.messages.len >= 1);
        assert(v.ffn_blocks.len <= n_layers / k.loop.block);
        assert(v.region.index == counts[@intFromEnum(v.region.kind)]);
        counts[@intFromEnum(v.region.kind)] += 1;
        const lists = [_][]const Src{ v.attn_blocks, v.ffn_blocks, v.messages };
        for (lists) |list| {
            for (list) |src| {
                assertEarlier(plan, src, @intCast(i));
            }
        }
    }

    assert(counts[0] == plan.global_count);
    assert(counts[1] == plan.window_count);
    for (plan.output_blocks) |src| {
        assertEarlier(plan, src, @intCast(plan.visits.len));
    }
}

fn assertEarlier(plan: *const VisitPlan, src: Src, v: u32) void {
    switch (src) {
        .embed => {},
        .out => |w| {
            assert(w < v);
            assert(plan.out_depth[w] != null);
        },
    }
}

// -- tests ------------------------------------------------------------------

const testing = std.testing;
const test_gguf = @import("../testing/test_gguf.zig");

/// The card of the tiny file with the loop values of the Inkling-2-Mini file: 24 layers, core
/// 6..18, 3 laps, blocks of 6, and a global layer at the end of each block.
fn miniCard() loader.ModelCard {
    var window_layers: std.bit_set.IntegerBitSet(limits.max_layers) = .initEmpty();
    for (0..24) |layer| {
        window_layers.setValue(layer, layer % 6 != 5);
    }

    var card = test_gguf.inklingCard();
    card.n_layers = 24;
    card.inkling.?.window_layers = window_layers;
    card.inkling.?.loop = .{ .start = 6, .stop = 18, .laps = 3, .gate_rank = 64, .block = 6 };
    return card;
}

fn out(v: u32) Src {
    return .{ .out = v };
}

fn expectSrcs(want: []const Src, got: []const Src) !void {
    try testing.expectEqual(want.len, got.len);
    for (want, got) |w, g| {
        try testing.expect(w.eql(g));
    }
}

test "visitPlan: the 48 visits of the mini file follow the driver of the model" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();

    const card = miniCard();
    const plan = try visitPlan(arena_state.allocator(), &card);
    try testing.expectEqual(48, plan.visits.len);
    try testing.expectEqual(8, plan.global_count);
    try testing.expectEqual(40, plan.window_count);

    // The order: prologue 0..5, three laps of 6..17, epilogue 18..23.
    for (plan.visits, 0..) |v, i| {
        const want_layer: u32 = if (i < 6) @intCast(i) else if (i < 42)
            @intCast(6 + (i - 6) % 12)
        else
            @intCast(i - 24);
        try testing.expectEqual(want_layer, v.layer);
        try testing.expectEqual(v.layer % 6 == 5, v.region.kind == .global);
    }

    // The global visits are 5, 11, 17, 23, 29, 35, 41, and 47, in visit order.
    const globals = [_]u32{ 5, 11, 17, 23, 29, 35, 41, 47 };
    for (globals, 0..) |v, rank| {
        const want: KvRegion = .{ .kind = .global, .index = @intCast(rank) };
        try testing.expectEqual(want, plan.visits[v].region);
    }

    // The blocks after each block start, as the spec table lists them.
    try expectSrcs(&.{.embed}, plan.visits[0].ffn_blocks);
    try expectSrcs(&.{ .embed, out(5) }, plan.visits[6].ffn_blocks);
    try expectSrcs(&.{ .embed, out(5), out(11) }, plan.visits[12].ffn_blocks);
    try expectSrcs(&.{ .embed, out(5) }, plan.visits[18].ffn_blocks);
    try expectSrcs(&.{ .embed, out(5), out(23) }, plan.visits[24].ffn_blocks);
    try expectSrcs(&.{ .embed, out(5), out(35), out(41) }, plan.visits[42].ffn_blocks);

    // Laps 1 and 2 restart from the prologue output and read the previous blocks of the lap before.
    try testing.expect(plan.visits[18].input.eql(out(5)));
    try testing.expect(plan.visits[30].input.eql(out(5)));
    try expectSrcs(&.{ out(11), out(17) }, plan.visits[18].messages);
    try expectSrcs(&.{ out(11), out(17) }, plan.visits[29].messages);
    try expectSrcs(&.{ out(23), out(29) }, plan.visits[30].messages);
    try testing.expectEqual(0, plan.visits[17].messages.len);
    try testing.expectEqual(0, plan.visits[42].messages.len);

    // The output mix: [embed, out 5, out 35, out 41], then the last output 47.
    try expectSrcs(&.{ .embed, out(5), out(35), out(41) }, plan.output_blocks);

    // Layer 0 has no attention query, and every other layer has one.
    try testing.expect(!plan.visits[0].attn_mix);
    try testing.expect(plan.visits[1].attn_mix);
    try testing.expect(plan.visits[18].attn_mix);
}

/// The sources of one visit of the stored plan of the mini card.
const StoredVisit = struct {
    layer: u32,
    input: Src,
    block_start: bool,
    ffn_blocks: []const Src,
    messages: []const Src,
};

fn row(
    layer: u32,
    input: Src,
    block_start: bool,
    ffn_blocks: []const Src,
    messages: []const Src,
) StoredVisit {
    return .{
        .layer = layer,
        .input = input,
        .block_start = block_start,
        .ffn_blocks = ffn_blocks,
        .messages = messages,
    };
}

/// The 48 visits of the mini card, in visit order. A second driver of the four rules of the
/// header gave these rows once, outside this test. It kept one list of blocks, and each lap start
/// reset it. The attention blocks of a visit are its FFN blocks less the input of a block start.
const mini_plan = [48]StoredVisit{
    row(0, .embed, true, &.{.embed}, &.{}),
    row(1, out(0), false, &.{.embed}, &.{}),
    row(2, out(1), false, &.{.embed}, &.{}),
    row(3, out(2), false, &.{.embed}, &.{}),
    row(4, out(3), false, &.{.embed}, &.{}),
    row(5, out(4), false, &.{.embed}, &.{}),
    row(6, out(5), true, &.{ .embed, out(5) }, &.{}),
    row(7, out(6), false, &.{ .embed, out(5) }, &.{}),
    row(8, out(7), false, &.{ .embed, out(5) }, &.{}),
    row(9, out(8), false, &.{ .embed, out(5) }, &.{}),
    row(10, out(9), false, &.{ .embed, out(5) }, &.{}),
    row(11, out(10), false, &.{ .embed, out(5) }, &.{}),
    row(12, out(11), true, &.{ .embed, out(5), out(11) }, &.{}),
    row(13, out(12), false, &.{ .embed, out(5), out(11) }, &.{}),
    row(14, out(13), false, &.{ .embed, out(5), out(11) }, &.{}),
    row(15, out(14), false, &.{ .embed, out(5), out(11) }, &.{}),
    row(16, out(15), false, &.{ .embed, out(5), out(11) }, &.{}),
    row(17, out(16), false, &.{ .embed, out(5), out(11) }, &.{}),
    row(6, out(5), true, &.{ .embed, out(5) }, &.{ out(11), out(17) }),
    row(7, out(18), false, &.{ .embed, out(5) }, &.{ out(11), out(17) }),
    row(8, out(19), false, &.{ .embed, out(5) }, &.{ out(11), out(17) }),
    row(9, out(20), false, &.{ .embed, out(5) }, &.{ out(11), out(17) }),
    row(10, out(21), false, &.{ .embed, out(5) }, &.{ out(11), out(17) }),
    row(11, out(22), false, &.{ .embed, out(5) }, &.{ out(11), out(17) }),
    row(12, out(23), true, &.{ .embed, out(5), out(23) }, &.{ out(11), out(17) }),
    row(13, out(24), false, &.{ .embed, out(5), out(23) }, &.{ out(11), out(17) }),
    row(14, out(25), false, &.{ .embed, out(5), out(23) }, &.{ out(11), out(17) }),
    row(15, out(26), false, &.{ .embed, out(5), out(23) }, &.{ out(11), out(17) }),
    row(16, out(27), false, &.{ .embed, out(5), out(23) }, &.{ out(11), out(17) }),
    row(17, out(28), false, &.{ .embed, out(5), out(23) }, &.{ out(11), out(17) }),
    row(6, out(5), true, &.{ .embed, out(5) }, &.{ out(23), out(29) }),
    row(7, out(30), false, &.{ .embed, out(5) }, &.{ out(23), out(29) }),
    row(8, out(31), false, &.{ .embed, out(5) }, &.{ out(23), out(29) }),
    row(9, out(32), false, &.{ .embed, out(5) }, &.{ out(23), out(29) }),
    row(10, out(33), false, &.{ .embed, out(5) }, &.{ out(23), out(29) }),
    row(11, out(34), false, &.{ .embed, out(5) }, &.{ out(23), out(29) }),
    row(12, out(35), true, &.{ .embed, out(5), out(35) }, &.{ out(23), out(29) }),
    row(13, out(36), false, &.{ .embed, out(5), out(35) }, &.{ out(23), out(29) }),
    row(14, out(37), false, &.{ .embed, out(5), out(35) }, &.{ out(23), out(29) }),
    row(15, out(38), false, &.{ .embed, out(5), out(35) }, &.{ out(23), out(29) }),
    row(16, out(39), false, &.{ .embed, out(5), out(35) }, &.{ out(23), out(29) }),
    row(17, out(40), false, &.{ .embed, out(5), out(35) }, &.{ out(23), out(29) }),
    row(18, out(41), true, &.{ .embed, out(5), out(35), out(41) }, &.{}),
    row(19, out(42), false, &.{ .embed, out(5), out(35), out(41) }, &.{}),
    row(20, out(43), false, &.{ .embed, out(5), out(35), out(41) }, &.{}),
    row(21, out(44), false, &.{ .embed, out(5), out(35), out(41) }, &.{}),
    row(22, out(45), false, &.{ .embed, out(5), out(35), out(41) }, &.{}),
    row(23, out(46), false, &.{ .embed, out(5), out(35), out(41) }, &.{}),
};

test "visitPlan: the 48 visits of the mini file equal the stored sources of each visit" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();

    const card = miniCard();
    const plan = try visitPlan(arena_state.allocator(), &card);
    try testing.expectEqual(mini_plan.len, plan.visits.len);
    for (plan.visits, mini_plan) |v, want| {
        try testing.expectEqual(want.layer, v.layer);
        try testing.expect(want.input.eql(v.input));
        try testing.expectEqual(want.block_start, v.block_start);
        const attn_len = want.ffn_blocks.len - @intFromBool(want.block_start);
        try expectSrcs(want.ffn_blocks[0..attn_len], v.attn_blocks);
        try expectSrcs(want.ffn_blocks, v.ffn_blocks);
        try expectSrcs(want.messages, v.messages);
    }

    try expectSrcs(&.{ .embed, out(5), out(35), out(41) }, plan.output_blocks);
}

test "visitPlan: each read source has a buffer, and each buffer holds one source" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();

    const card = miniCard();
    const plan = try visitPlan(arena_state.allocator(), &card);
    // The embedding, then outputs 5, 11, 17, 23, 29, 35, 41.
    try testing.expectEqual(8, plan.depth_count);
    var seen = [_]bool{false} ** 8;
    seen[0] = true;
    for (plan.out_depth) |d| {
        const buffer = d orelse continue;
        try testing.expect(!seen[buffer]);
        seen[buffer] = true;
    }

    for (seen) |s| {
        try testing.expect(s);
    }
}

test "kvRegion: the regions of a kind are dense and the two kinds count every visit" {
    const card = miniCard();
    const k = card.inkling.?;
    const n = k.loop.visits(card.n_layers);
    var seen_global = [_]bool{false} ** 48;
    var seen_window = [_]bool{false} ** 48;
    var v: u32 = 0;
    while (v < n) : (v += 1) {
        const r = kvRegion(k, v);
        const seen = if (r.kind == .global) &seen_global else &seen_window;
        try testing.expect(!seen[r.index]);
        seen[r.index] = true;
        try testing.expect(visitLayer(k.loop, v) < card.n_layers);
    }

    try testing.expectEqual(8, std.mem.count(bool, &seen_global, &.{true}));
    try testing.expectEqual(40, std.mem.count(bool, &seen_window, &.{true}));
}
