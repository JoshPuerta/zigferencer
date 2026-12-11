//! The indexer kernels of the Qwen4 sparse attention on the device against the CPU functions of
//! `ops/indexer.zig`, at the indexer of the Qwen4 card: 4 heads of 128, a budget of 2048
//! positions, groups of 4.
//!
//! Bits. Both sides take one set of group keys and index queries. The words of every row equal
//! `indexer.scoreWords` and the list of every row equals `indexer.selectList`, bit for bit. The
//! cases hold random values, exact ties, scores of exactly 0, a candidate count that is not a
//! whole count of chunks, a threshold tie that crosses a chunk edge, rows of different counts in
//! one dispatch, and rows with fewer candidates than picks.
//!
//! Bounds. The norm differs from the CPU norm in `inversesqrt` alone. So each output stays within
//! the tolerance of `IndexNorm`, normwise over each item: the largest error over the largest value.
//!
//! Device. `vulkan_device.zig` opens the context, on the software device when the environment
//! asks for it. Each test returns `error.SkipZigTest` when Vulkan cannot start.

const std = @import("std");
const zigferencer = @import("zigferencer");
const vulkan_device = @import("vulkan_device.zig");

const indexer = zigferencer.indexer;
const naive = zigferencer.ops;
const kernels = zigferencer.ops_vulkan;
const IndexSelect = kernels.indexer.IndexSelect;
const IndexNorm = kernels.indexer.IndexNorm;
const RowInfo = kernels.indexer.RowInfo;
const Stage = kernels.indexer.Stage;
const testing = std.testing;
const assert = std.debug.assert;

// -- fixtures ---------------------------------------------------------------

const shape: indexer.Shape = .{ .heads = 4, .key_width = 128, .budget = 2048, .group = 4 };
const kw: u32 = shape.key_width;
const chunk = kernels.indexer.chunk;

/// The words and the list start as this word, so a word or an entry that no kernel writes fails
/// the compare.
const clear_word: u32 = 0xFFFF_FFFF;

/// One row of a case: its candidates, the positions of its open group, and its first group key.
const RowSpec = struct { n: u32, open: u32, key_base: u32 = 0 };

/// How a case fills the group keys and the index queries.
const Fill = enum {
    random,
    /// Group g takes the key of group g % 37, so many scores are exact ties.
    ties,
    /// 40 groups take random keys and the other keys are 0, so most scores are exactly 0.
    zeros,
    /// 490 groups score above a tie of 40 groups at 240 .. 279, and the rest score 0. A pick of
    /// 512 takes the ties 240 .. 261, so the threshold tie crosses the chunk edge at 256.
    split_tie,
};

const Case = struct { name: []const u8, fill: Fill, rows: []const RowSpec };

const cases = [_]Case{
    .{ .name = "random", .fill = .random, .rows = &.{.{ .n = 1024, .open = 1 }} },
    .{ .name = "partial chunk", .fill = .random, .rows = &.{.{ .n = 1300, .open = 2 }} },
    .{ .name = "ties", .fill = .ties, .rows = &.{.{ .n = 1100, .open = 0 }} },
    .{ .name = "zeros", .fill = .zeros, .rows = &.{.{ .n = 2000, .open = 3 }} },
    .{ .name = "split tie", .fill = .split_tie, .rows = &.{.{ .n = 1024, .open = 0 }} },
    .{ .name = "fewer candidates than picks", .fill = .ties, .rows = &.{.{ .n = 300, .open = 1 }} },
    .{ .name = "rows", .fill = .random, .rows = &.{
        .{ .n = 2049, .open = 1 },
        .{ .n = 600, .open = 0, .key_base = 7 },
        .{ .n = 513, .open = 2, .key_base = 64 },
        .{ .n = 512, .open = 0 },
        .{ .n = 257, .open = 3, .key_base = 3 },
        .{ .n = 1, .open = 2 },
    } },
    .{ .name = "rows with ties", .fill = .ties, .rows = &.{
        .{ .n = 1500, .open = 3 },
        .{ .n = 600, .open = 0, .key_base = 5 },
        .{ .n = 256, .open = 1 },
    } },
};

/// The largest `key_base` of a case.
const key_base_max: u32 = 64;

/// The inputs of one case and the words and lists of the CPU functions.
const Host = struct {
    keys: []f32,
    queries: []f32,
    infos: []RowInfo,
    words: [][]u32,
    lists: [][]u32,
    n_max: u32,
};

fn hostCase(arena: std.mem.Allocator, r: std.Random, case: Case) !Host {
    var n_max: u32 = 0;
    for (case.rows) |spec| {
        n_max = @max(n_max, spec.n);
    }

    const groups = n_max + key_base_max;
    const keys = try arena.alloc(f32, @as(usize, groups) * kw);
    const queries = try arena.alloc(f32, case.rows.len * shape.queryLen());
    for (queries) |*q| {
        q.* = r.float(f32) * 2 - 1;
    }

    switch (case.fill) {
        .random => for (keys) |*k| {
            k.* = r.float(f32) * 2 - 1;
        },
        .ties => {
            for (keys[0 .. 37 * kw]) |*k| {
                k.* = r.float(f32) * 2 - 1;
            }
            for (37..groups) |g| {
                @memcpy(keys[g * kw ..][0..kw], keys[(g % 37) * kw ..][0..kw]);
            }
        },
        .zeros => {
            @memset(keys, 0);
            for (0..40) |_| {
                const g = r.uintLessThan(usize, groups);
                for (keys[g * kw ..][0..kw]) |*k| {
                    k.* = r.float(f32) * 2 - 1;
                }
            }
        },
        .split_tie => splitTie(r, keys, queries),
    }

    const infos = try arena.alloc(RowInfo, case.rows.len);
    const words = try arena.alloc([]u32, case.rows.len);
    const lists = try arena.alloc([]u32, case.rows.len);
    var hist: [indexer.digit_bins]u32 = undefined;
    for (case.rows, 0..) |spec, i| {
        assert(spec.open < shape.group);
        assert(spec.key_base <= key_base_max);
        const c = shape.group * spec.n + spec.open;
        infos[i] = .{
            .n = spec.n,
            .picked = shape.picked(c),
            .key_base = spec.key_base,
            .open = @intFromBool(spec.open != 0),
        };
        words[i] = try arena.alloc(u32, spec.n);
        lists[i] = try arena.alloc(u32, shape.listMax());
        const iq = queries[i * shape.queryLen() ..][0..shape.queryLen()];
        const key_rows = keys[@as(usize, spec.key_base) * kw ..][0 .. @as(usize, spec.n) * kw];
        const len = indexer.selectRow(shape, c, iq, key_rows, words[i], &hist, lists[i]);
        lists[i] = lists[i][0..len];
    }

    return .{
        .keys = keys,
        .queries = queries,
        .infos = infos,
        .words = words,
        .lists = lists,
        .n_max = n_max,
    };
}

/// Every head of every query equals one vector u. A strong group holds u times a factor in
/// [1, 2), a tie group holds u / 2, and every other group holds -u.
fn splitTie(r: std.Random, keys: []f32, queries: []f32) void {
    var u: [kw]f32 = undefined;
    for (&u) |*x| {
        x.* = r.float(f32) * 2 - 1;
    }
    for (0..queries.len / kw) |h| {
        @memcpy(queries[h * kw ..][0..kw], &u);
    }

    var strong: u32 = 0;
    for (0..keys.len / kw) |g| {
        const tie = g >= 240 and g < 280;
        const factor: f32 = if (tie)
            0.5
        else if (strong < 490 and g % 2 == 0) blk: {
            strong += 1;
            break :blk 1 + r.float(f32);
        } else -1;
        for (keys[g * kw ..][0..kw], u) |*k, x| {
            k.* = x * factor;
        }
    }

    assert(strong == 490);
}

/// Run one selection of `host` on the device and compare every row with the CPU.
fn checkCase(arena: std.mem.Allocator, select: *IndexSelect, case: Case, host: Host) !void {
    const rows: u32 = @intCast(case.rows.len);
    const run: IndexSelect.Run = .{
        .rows = rows,
        .n_max = host.n_max,
        .push = .{
            .word_stride = host.n_max,
            .chunk_stride = std.math.divCeil(u32, host.n_max, chunk) catch unreachable,
            .list_stride = shape.listMax(),
        },
    };
    const bytes = run.bytes(0);
    const words = try arena.alloc(u32, bytes[2] / 4);
    @memset(words, clear_word);
    const bins = try arena.alloc(u8, bytes[3]);
    const list = try arena.alloc(u32, bytes[4] / 4);
    @memset(list, clear_word);
    const state = try arena.alloc(u8, bytes[6]);
    var bufs = [IndexSelect.bindings]Stage{
        .{ .bytes = std.mem.sliceAsBytes(host.keys), .read_back = false },
        .{ .bytes = std.mem.sliceAsBytes(host.queries), .read_back = false },
        .{ .bytes = std.mem.sliceAsBytes(words), .read_back = true },
        .{ .bytes = bins, .read_back = false },
        .{ .bytes = std.mem.sliceAsBytes(list), .read_back = true },
        .{ .bytes = std.mem.sliceAsBytes(host.infos), .read_back = false },
        .{ .bytes = state, .read_back = false },
    };
    try select.runOnce(&bufs, run);

    for (host.words, host.lists, 0..) |want_words, want_list, i| {
        const got_words = words[i * run.push.word_stride ..][0..want_words.len];
        const got_list = list[i * run.push.list_stride ..][0..want_list.len];
        testing.expectEqualSlices(u32, want_words, got_words) catch |err| {
            std.log.err("case {s} row {d}: the words differ from the CPU", .{ case.name, i });
            return err;
        };
        testing.expectEqualSlices(u32, want_list, got_list) catch |err| {
            std.log.err("case {s} row {d}: the list differs from the CPU", .{ case.name, i });
            return err;
        };
        const past = list[i * run.push.list_stride + want_list.len ..][0 .. run.push.list_stride -
            want_list.len];
        for (past) |entry| {
            try testing.expectEqual(clear_word, entry);
        }
    }
}

// -- tests ------------------------------------------------------------------

test "index select: the words and the list of every row equal the CPU, bit for bit" {
    const gpa = testing.allocator;
    var ctx = try vulkan_device.openContext(gpa);
    defer ctx.deinit();

    var select = try IndexSelect.init(&ctx);
    defer select.deinit();

    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    var prng: std.Random.DefaultPrng = .init(0x1DE5_E1EC);
    for (cases) |case| {
        _ = arena_state.reset(.retain_capacity);
        const arena = arena_state.allocator();
        const host = try hostCase(arena, prng.random(), case);
        try checkCase(arena, &select, case, host);
    }
}

test "index norm: query heads and closing group keys stay within the IndexNorm tolerance" {
    const gpa = testing.allocator;
    var ctx = try vulkan_device.openContext(gpa);
    defer ctx.deinit();

    var norm = try IndexNorm.init(&ctx);
    defer norm.deinit();

    var prng: std.Random.DefaultPrng = .init(0x1DE5_0001);
    const r = prng.random();
    const eps: f32 = 1e-6;
    const items: u32 = 12;
    const lead: u32 = 3 * kw;
    var weight: [kw]f32 = undefined;
    for (&weight) |*w| {
        w.* = 0.5 + r.float(f32);
    }

    for ([_]u32{ 1, shape.group }) |group| {
        const input = try gpa.alloc(f32, lead + items * group * kw);
        defer gpa.free(input);
        for (input) |*x| {
            x.* = (r.float(f32) * 2 - 1) * 3;
        }
        const out = try gpa.alloc(f32, kw + items * kw);
        defer gpa.free(out);
        @memset(out, 0);

        var bufs = [IndexNorm.bindings]Stage{
            .{ .bytes = std.mem.sliceAsBytes(input), .read_back = false },
            .{ .bytes = std.mem.sliceAsBytes(&weight), .read_back = false },
            .{ .bytes = std.mem.sliceAsBytes(out), .read_back = true },
        };
        try norm.run(&bufs, IndexNorm.pushOf(group, eps, lead, kw), items);

        const tol: f32 = @floatCast(IndexNorm.requires.tolerance.relative);
        for (0..items) |i| {
            // The mean of `indexer.groupKey`: the keys add in position order, then one multiply.
            var mean: [kw]f32 = input[lead + i * group * kw ..][0..kw].*;
            for (1..group) |k| {
                for (&mean, input[lead + (i * group + k) * kw ..][0..kw]) |*m, x| {
                    m.* += x;
                }
            }
            const inv_group: f32 = 1.0 / @as(f32, @floatFromInt(group));
            for (&mean) |*m| {
                m.* *= inv_group;
            }

            var want: [kw]f32 = undefined;
            naive.rmsnorm(&mean, &weight, eps, &want);
            const got = out[kw + i * kw ..][0..kw];
            var err: f32 = 0;
            var top: f32 = 0;
            for (want, got) |a, b| {
                err = @max(err, @abs(a - b));
                top = @max(top, @abs(a));
            }
            try testing.expect(err <= tol * top);
        }
        for (out[0..kw]) |x| {
            try testing.expectEqual(0, x);
        }
    }
}
