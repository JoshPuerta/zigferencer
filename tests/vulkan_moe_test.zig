//! The MoE kernels of the fused runner against the CPU MoE math and the f64 sums of the weights.
//!
//! Top k. `MoeTopK` must pick the ids of `moe.routeTopK` on keys that both sides compute with the
//! same bits. A tied case draws the logits and the bias from a few values, so many keys are equal
//! on both sides, and the tie rule (a lower id first) decides most picks. The weights stay within
//! the declared tolerance of `moe.routeWeights`.
//!
//! Word walk. Both forms rank one 32-bit word a key. The key rows of `KeyCase` hold ties, signed
//! zeros, subnormal values, the extremes, and NaN keys. The ids must equal the `nanLast` order of
//! the keys on the host, at 128 and 256 experts and at 1, 2, 9, and 128 rows. A subnormal key
//! keeps its IEEE order, as on the CPU. Each weight must be NaN where the host weight is NaN,
//! and within the tolerance of the host weight otherwise.
//!
//! One-row groups. At one row the softmax form writes the arrays of `MoeGroups` itself. Every word
//! of the three arrays must equal the words of `MoeGroups` on the same ids, over two steps of
//! other routes on the same buffers. A row run alone gives the ids and the weight bits of that
//! row inside a step.
//!
//! Groups. `MoeGroups` must give the offsets and the order of `moe.ExpertGroups.init` bit for
//! bit, and the used list must hold the experts with a pair in ascending order.
//!
//! Grouped linears. Each output of a pair stays within the declared tolerance of the f64 sum of
//! the file weights of its expert, relative to the largest output of the pair. A dispatch over
//! every row of a step gives each pair the bits of a step of that row alone.
//!
//! Skips. Each test returns `error.SkipZigTest` when no Vulkan device is reachable.

const std = @import("std");
const zigferencer = @import("zigferencer");
const vulkan_device = @import("vulkan_device.zig");

const kernels = zigferencer.ops_vulkan;
const moe = zigferencer.moe;
const quant_decode = zigferencer.quant_decode;
const limits = zigferencer.limits;
const Context = zigferencer.vulkan_ctx.Context;

// -- fixtures ---------------------------------------------------------------

/// A context at a stable address: the kernels keep a pointer to it.
fn openContext(arena: std.mem.Allocator) !*Context {
    const ctx = try arena.create(Context);
    ctx.* = try vulkan_device.openContext(arena);
    return ctx;
}

/// Fill the router logits and the bias. A tied case draws both from a few values, so many keys
/// are equal, and a key is a function of its (logit, bias) value pair alone on each side.
fn fillRouter(r: std.Random, logits: []f32, bias: []f32, tied: bool) void {
    for (logits) |*z| {
        z.* = if (tied)
            @as(f32, @floatFromInt(r.intRangeAtMost(i32, -2, 2))) * 0.75
        else
            (r.float(f32) * 2 - 1) * 6;
    }
    for (bias) |*b| {
        b.* = if (tied)
            @as(f32, @floatFromInt(r.intRangeAtMost(i32, 0, 1))) * 0.25
        else
            (r.float(f32) * 2 - 1) * 0.5;
    }
}

/// Pick `used` distinct experts for each of `rows` rows.
fn fillIds(r: std.Random, ids: []u32, experts: u32, used: u32) void {
    std.debug.assert(ids.len % used == 0);
    std.debug.assert(used <= experts);
    var row: usize = 0;
    while (row < ids.len / used) : (row += 1) {
        const picks = ids[row * used ..][0..used];
        for (picks, 0..) |*id, i| {
            pick: while (true) {
                id.* = r.uintLessThan(u32, experts);
                for (picks[0..i]) |other| {
                    if (other == id.*) continue :pick;
                }
                break;
            }
        }
    }
}

/// The used list of `groups`: the count, then the experts with a pair in ascending order.
fn usedList(groups: moe.ExpertGroups, used: []u32) void {
    var count: u32 = 0;
    for (0..groups.offsets.len - 1) |e| {
        if (groups.pairs(@intCast(e)).len == 0) continue;

        used[1 + count] = @intCast(e);
        count += 1;
    }
    used[0] = count;
}

/// Compare the top k of one step against `routeTopK` and `routeWeights`.
fn checkTopK(
    ctx: *const Context,
    gpa: std.mem.Allocator,
    seed: u64,
    shape: kernels.MoeTopK.Shape,
    tied: bool,
) !void {
    var prng: std.Random.DefaultPrng = .init(seed);
    const r = prng.random();
    const logits = try gpa.alloc(f32, shape.rows * shape.experts);
    defer gpa.free(logits);
    const bias = try gpa.alloc(f32, shape.experts);
    defer gpa.free(bias);
    fillRouter(r, logits, bias, tied);

    const ids = try gpa.alloc(u32, shape.rows * shape.used);
    defer gpa.free(ids);
    const weights = try gpa.alloc(f32, ids.len);
    defer gpa.free(weights);
    @memset(ids, std.math.maxInt(u32));
    @memset(weights, std.math.nan(f32));

    var kernel = try kernels.MoeTopK.init(ctx);
    defer kernel.deinit();
    try kernel.runOneShot(logits, bias, shape, ids, weights);

    const probs = try gpa.alloc(f32, shape.experts);
    defer gpa.free(probs);
    var want_ids: [limits.moe_used_max]u32 = undefined;
    var want_weights: [limits.moe_used_max]f32 = undefined;
    const tolerance = kernels.MoeTopK.requires.tolerance.relative;
    for (0..shape.rows) |row| {
        const want = want_ids[0..shape.used];
        moe.routeTopK(logits[row * shape.experts ..][0..shape.experts], bias, probs, want);
        moe.routeWeights(probs, want, shape.scale, want_weights[0..shape.used]);
        const got = ids[row * shape.used ..][0..shape.used];
        std.testing.expectEqualSlices(u32, want, got) catch |err| {
            std.debug.print("top k row {d}: tied={} experts={d}\n", .{ row, tied, shape.experts });
            return err;
        };

        var scale_max: f32 = 0;
        for (want_weights[0..shape.used]) |w| {
            scale_max = @max(scale_max, @abs(w));
        }
        for (want_weights[0..shape.used], weights[row * shape.used ..][0..shape.used]) |w, g| {
            try std.testing.expect(@abs(g - w) <= tolerance * scale_max);
        }
    }
}

/// The order of the device: a NaN key ranks below every other key, a higher key comes first, and
/// the lower id breaks a tie. `routeTopK` asserts finite keys, so this rule is the reference.
fn nanLast(keys: []const f32, a: u32, b: u32) bool {
    const a_nan = std.math.isNan(keys[a]);
    const b_nan = std.math.isNan(keys[b]);
    if (a_nan != b_nan) return b_nan;
    if (a_nan) return a < b;
    if (keys[a] != keys[b]) return keys[a] > keys[b];
    return a < b;
}

/// Run the top k on rows with NaN logits, or with a NaN bias. The ids must equal the first picks
/// of the `nanLast` order: a valid set (distinct, below the expert count), and a NaN key never
/// ahead of a finite key. The weights are NaN when a pick has a NaN probability and equal to
/// `routeWeights` otherwise.
fn checkTopKNan(
    ctx: *const Context,
    gpa: std.mem.Allocator,
    seed: u64,
    shape: kernels.MoeTopK.Shape,
    bias_nan: bool,
) !void {
    var prng: std.Random.DefaultPrng = .init(seed);
    const r = prng.random();
    const experts = shape.experts;
    const logits = try gpa.alloc(f32, shape.rows * experts);
    defer gpa.free(logits);
    const bias = try gpa.alloc(f32, experts);
    defer gpa.free(bias);
    fillRouter(r, logits, bias, false);
    const nan = std.math.nan(f32);
    if (bias_nan) {
        bias[0] = nan;
        bias[experts - 1] = nan;
    }
    for (0..shape.rows) |row| {
        const z = logits[row * experts ..][0..experts];
        switch (row % 5) {
            0 => z[r.uintLessThan(u32, experts)] = nan,
            1 => for (0..10) |_| {
                z[r.uintLessThan(u32, experts)] = nan;
            },
            2 => @memset(z, nan),
            3 => for (z[0 .. experts - (shape.used - 2)]) |*v| {
                v.* = nan;
            },
            else => {
                z[0] = std.math.inf(f32);
                z[experts - 1] = -std.math.inf(f32);
            },
        }
    }

    const ids = try gpa.alloc(u32, shape.rows * shape.used);
    defer gpa.free(ids);
    const weights = try gpa.alloc(f32, ids.len);
    defer gpa.free(weights);
    @memset(ids, std.math.maxInt(u32));
    @memset(weights, 0);
    var kernel = try kernels.MoeTopK.init(ctx);
    defer kernel.deinit();
    try kernel.runOneShot(logits, bias, shape, ids, weights);

    const probs = try gpa.alloc(f32, experts);
    defer gpa.free(probs);
    const keys = try gpa.alloc(f32, experts);
    defer gpa.free(keys);
    const order = try gpa.alloc(u32, experts);
    defer gpa.free(order);
    var want_weights: [limits.moe_used_max]f32 = undefined;
    const tolerance = kernels.MoeTopK.requires.tolerance.relative;
    for (0..shape.rows) |row| {
        for (probs, keys, bias, logits[row * experts ..][0..experts]) |*p, *key, b, z| {
            p.* = 1.0 / (1.0 + @exp(-z));
            key.* = p.* + b;
        }
        for (order, 0..) |*o, e| {
            o.* = @intCast(e);
        }
        std.mem.sort(u32, order, keys, nanLast);
        const got = ids[row * shape.used ..][0..shape.used];
        std.testing.expectEqualSlices(u32, order[0..shape.used], got) catch |err| {
            std.debug.print("nan top k row {d}: experts={d}\n", .{ row, experts });
            return err;
        };

        var any_nan = false;
        for (got) |id| {
            any_nan = any_nan or std.math.isNan(probs[id]);
        }
        const got_weights = weights[row * shape.used ..][0..shape.used];
        if (any_nan) {
            for (got_weights) |w| {
                try std.testing.expect(std.math.isNan(w));
            }
            continue;
        }

        moe.routeWeights(probs, got, shape.scale, want_weights[0..shape.used]);
        var scale_max: f32 = 0;
        for (want_weights[0..shape.used]) |w| {
            scale_max = @max(scale_max, @abs(w));
        }
        for (want_weights[0..shape.used], got_weights) |w, g| {
            try std.testing.expect(@abs(g - w) <= tolerance * scale_max);
        }
    }
}

/// The key rows of the word walk. A row is one case at 128 or 256 experts.
const KeyCase = enum {
    ties_all,
    ties_boundary,
    signed_zeros,
    subnormal,
    extremes,
    negative,
    few_values,
    tie_last_pick,
    nan_some,
    nan_most,
    infinities,
    neg_inf_and_nan,
    random,
};

/// The expert of position `x` of a case: the positions from 64 go to the second expert of a lane
/// at 256 experts, so both experts of a lane hold case keys.
fn place(experts: u32, x: u32) u32 {
    std.debug.assert(x < 128);
    std.debug.assert(experts >= 128);
    return if (x < 64) x else x + experts - 128;
}

/// Write `v` into the key of each position of `xs`.
fn setAt(keys: []f32, xs: []const u32, v: f32) void {
    for (xs) |x| {
        keys[place(@intCast(keys.len), x)] = v;
    }
}

/// Write the keys of `case` into `keys`.
fn fillKeyCase(r: std.Random, case: KeyCase, keys: []f32) void {
    const n: u32 = @intCast(keys.len);
    const qnan: f32 = @bitCast(@as(u32, 0x7FC0_0000));
    const neg_nan: f32 = @bitCast(@as(u32, 0xFFC0_0000));
    const low_nan: f32 = @bitCast(@as(u32, 0x7F80_0001));
    const sub_min: f32 = @bitCast(@as(u32, 1));
    const sub_max: f32 = @bitCast(@as(u32, 0x007F_FFFF));
    const inf = std.math.inf(f32);
    const max = std.math.floatMax(f32);
    const min_normal = std.math.floatMin(f32);
    for (keys) |*k| {
        k.* = -6 + r.float(f32) * 6;
    }
    switch (case) {
        // Every key equal: the picks are the lowest ids.
        .ties_all => @memset(keys, 0.25),
        // 6 keys above the rest, then a tie of 10 keys for the last 2 of 8 picks.
        .ties_boundary => {
            setAt(keys, &.{ 100, 101, 102, 103, 104, 105 }, 2);
            setAt(keys, &.{ 127, 126, 66, 65, 64, 60, 51, 50, 7, 3 }, 1);
        },
        // Ten zeros of both signs above negative keys: the lower ids win, whatever the sign.
        .signed_zeros => {
            setAt(keys, &.{ 1, 9, 70, 71, 126 }, -0.0);
            setAt(keys, &.{ 2, 8, 69, 100, 127 }, 0.0);
        },
        // Subnormal keys of both signs, zeros, and the smallest normal keys over a low floor.
        .subnormal => {
            @memset(keys, -1e30);
            const values = [_]f32{
                sub_min,      -sub_min, sub_max, -sub_max, 0.0, -0.0,    2 * sub_min,
                -2 * sub_min, sub_max,  sub_min, -0.0,     0.0, sub_min, min_normal,
                -min_normal,
            };
            for (values, 0..) |v, i| {
                keys[place(n, @intCast((i * 17 + 5) % 128))] = v;
            }
        },
        // The largest and the smallest finite keys, with ties at the top.
        .extremes => {
            for (keys, 0..) |*k, e| {
                k.* = if (e % 2 == 0) -max else min_normal;
            }
            setAt(keys, &.{ 120, 17, 3 }, max);
            setAt(keys, &.{ 100, 101 }, -min_normal);
        },
        // Every key negative, so the order of the negative words decides every pick.
        .negative => for (keys) |*k| {
            k.* = -0.001 - r.float(f32) * 6;
        },
        // Keys from 4 values: many equal keys at other ids.
        .few_values => for (keys) |*k| {
            const values = [_]f32{ -1, 0.5, 1.5, 2 };
            k.* = values[r.uintLessThan(usize, values.len)];
        },
        // 7 keys on top, then a tie of two keys for the last of 8 picks: the lower id wins.
        .tie_last_pick => {
            setAt(keys, &.{ 120, 110, 100, 90, 80, 70, 65 }, 1);
            keys[place(n, 60)] = 0.5;
            keys[place(n, 30)] = 0.5;
        },
        // Three NaN keys of other bit patterns among finite keys.
        .nan_some => {
            keys[place(n, 0)] = qnan;
            keys[place(n, 77)] = neg_nan;
            keys[place(n, 127)] = low_nan;
        },
        // 4 finite keys, so NaN keys take the last picks by the lower id.
        .nan_most => {
            for (keys, 0..) |*k, e| {
                k.* = switch (e % 3) {
                    0 => qnan,
                    1 => neg_nan,
                    else => low_nan,
                };
            }
            for ([_]u32{ 40, 30, 20, 10 }, 0..) |x, i| {
                keys[place(n, x)] = @floatFromInt(i);
            }
        },
        // Infinite keys with ties, and finite keys between them.
        .infinities => {
            for (keys, 0..) |*k, e| {
                if (e % 4 == 0) {
                    k.* = -inf;
                }
            }
            setAt(keys, &.{ 9, 4 }, inf);
        },
        // -inf everywhere, with NaN keys and 3 finite keys: -inf ranks above NaN.
        .neg_inf_and_nan => {
            @memset(keys, -inf);
            setAt(keys, &.{ 0, 1, 2, 3, 100, 120 }, qnan);
            setAt(keys, &.{ 125, 90, 50 }, -1);
        },
        .random => {},
    }
}

/// The first `ids.len` experts of the `nanLast` order of `keys`. `order` is scratch.
fn hostIds(keys: []const f32, order: []u32, ids: []u32) void {
    std.debug.assert(order.len == keys.len);
    std.debug.assert(ids.len <= keys.len);
    for (order, 0..) |*o, e| {
        o.* = @intCast(e);
    }
    std.mem.sort(u32, order, keys, nanLast);
    @memcpy(ids, order[0..ids.len]);
}

/// The weights of the kernel on the host: the same operations in the same order, with `@exp`.
/// `values` holds the logits under the softmax form and the probabilities under the sigmoid form.
fn hostWeights(
    form: kernels.MoeTopK.Form,
    values: []const f32,
    ids: []const u32,
    scale: f32,
    weights: []f32,
) void {
    std.debug.assert(weights.len == ids.len);
    var sum: f32 = 0;
    switch (form) {
        .softmax => {
            const top = values[ids[0]];
            for (ids) |e| {
                sum += @exp(values[e] - top);
            }
            for (ids, weights) |e, *w| {
                w.* = @exp(values[e] - top) / sum * scale;
            }
        },
        .sigmoid => {
            for (ids) |e| {
                sum += values[e];
            }
            const denom = sum + 1e-20;
            for (ids, weights) |e, *w| {
                w.* = values[e] / denom * scale;
            }
        },
    }
}

/// A weight against its host weight: both NaN, or within `tolerance` of the largest host weight
/// of the row that is not NaN.
fn expectWeights(want: []const f32, got: []const f32, tolerance: f64) !void {
    var scale_max: f64 = 0;
    for (want) |w| {
        if (!std.math.isNan(w)) {
            scale_max = @max(scale_max, @abs(w));
        }
    }
    for (want, got) |w, g| {
        if (std.math.isNan(w) or std.math.isNan(g)) {
            try std.testing.expect(std.math.isNan(w) and std.math.isNan(g));
            continue;
        }
        try std.testing.expect(@abs(@as(f64, g) - w) <= tolerance * scale_max);
    }
}

/// The logit of the sigmoid form that gives a probability of exactly 0 on both sides, so the key
/// is the bias alone: `exp(200)` overflows to inf.
const zero_prob_logit: f32 = -200;

/// Run one step of the word walk: row i holds case `(first + i) % cases`. The softmax form takes
/// the case keys as its logits. The sigmoid form takes the keys of the case `first` as its bias
/// over logits of `zero_prob_logit`, with a NaN logit in each odd row.
fn checkWalk(
    gpa: std.mem.Allocator,
    kernel: *const kernels.MoeTopK,
    shape: kernels.MoeTopK.Shape,
    first: u32,
    seed: u64,
) !void {
    var prng: std.Random.DefaultPrng = .init(seed);
    const r = prng.random();
    const cases = std.enums.values(KeyCase);
    const experts = shape.experts;
    const stride = shape.logits_stride orelse experts;
    const softmax = kernel.form == .softmax;

    const logits = try gpa.alloc(f32, shape.rows * stride);
    defer gpa.free(logits);
    const bias = try gpa.alloc(f32, if (softmax) 0 else experts);
    defer gpa.free(bias);
    @memset(logits, 100);
    if (!softmax) {
        fillKeyCase(r, cases[first % cases.len], bias);
    }
    for (0..shape.rows) |row| {
        const line = logits[row * stride ..][0..experts];
        if (softmax) {
            fillKeyCase(r, cases[(first + row) % cases.len], line);
        } else {
            @memset(line, zero_prob_logit);
            if (row % 2 == 1) {
                line[row % experts] = std.math.nan(f32);
            }
        }
    }

    const ids = try gpa.alloc(u32, shape.rows * shape.used);
    defer gpa.free(ids);
    const weights = try gpa.alloc(f32, ids.len);
    defer gpa.free(weights);
    @memset(ids, std.math.maxInt(u32));
    @memset(weights, 0);
    try kernel.runOneShot(logits, bias, shape, ids, weights);

    const keys = try gpa.alloc(f32, experts);
    defer gpa.free(keys);
    const values = try gpa.alloc(f32, experts);
    defer gpa.free(values);
    const order = try gpa.alloc(u32, experts);
    defer gpa.free(order);
    var want_ids: [limits.moe_used_max]u32 = undefined;
    var want_weights: [limits.moe_used_max]f32 = undefined;
    const want = want_ids[0..shape.used];
    for (0..shape.rows) |row| {
        const z = logits[row * stride ..][0..experts];
        for (keys, values, z, 0..) |*k, *v, logit, e| {
            if (softmax) {
                k.* = logit;
                v.* = logit;
            } else {
                v.* = 1.0 / (1.0 + @exp(-logit));
                k.* = v.* + bias[e];
            }
        }
        hostIds(keys, order, want);
        const got = ids[row * shape.used ..][0..shape.used];
        std.testing.expectEqualSlices(u32, want, got) catch |err| {
            std.debug.print("walk row {d}: form={t} case={t} experts={d} used={d} rows={d}\n", .{
                row,                              kernel.form,
                cases[(first + row) % cases.len], experts,
                shape.used,                       shape.rows,
            });
            return err;
        };

        hostWeights(kernel.form, values, want, shape.scale, want_weights[0..shape.used]);
        const tolerance = kernel.form.tolerance().relative;
        const got_weights = weights[row * shape.used ..][0..shape.used];
        expectWeights(want_weights[0..shape.used], got_weights, tolerance) catch |err| {
            std.debug.print("walk weights row {d}: form={t} experts={d} rows={d}\n", .{
                row, kernel.form, experts, shape.rows,
            });
            return err;
        };
    }
}

/// The logits of one router row whose first `ids.len` picks are `ids` in rank order. The picks
/// take logits above every other logit of the row, which stay below 0.
fn routeLogits(r: std.Random, ids: []const u32, logits: []f32) void {
    for (logits) |*z| {
        z.* = -6 + r.float(f32) * 6;
    }
    for (ids, 0..) |e, rank| {
        logits[e] = 20 - @as(f32, @floatFromInt(rank));
    }
}

/// One step of a one-row route: the picks in rank order.
const OneRoute = struct { used: u32, ids: []const u32 };

/// The group arrays of one buffer set, in the form of `MoeGroups.runOneShot`.
const GroupWords = struct {
    offsets: []u32,
    order: []u32,
    used: []u32,

    fn init(gpa: std.mem.Allocator, experts: u32, pairs_max: u32) !GroupWords {
        const words: GroupWords = .{
            .offsets = try gpa.alloc(u32, experts + 1),
            .order = try gpa.alloc(u32, pairs_max),
            .used = try gpa.alloc(u32, experts + 1),
        };
        @memset(words.offsets, std.math.maxInt(u32));
        @memset(words.order, std.math.maxInt(u32));
        @memset(words.used, std.math.maxInt(u32));
        return words;
    }

    fn deinit(self: GroupWords, gpa: std.mem.Allocator) void {
        gpa.free(self.offsets);
        gpa.free(self.order);
        gpa.free(self.used);
    }

    fn expectEqual(want: GroupWords, got: GroupWords) !void {
        try std.testing.expectEqualSlices(u32, want.offsets, got.offsets);
        try std.testing.expectEqualSlices(u32, want.order, got.order);
        try std.testing.expectEqualSlices(u32, want.used, got.used);
    }
};

/// Run the steps of `routes` in order on one buffer set of each producer: the softmax top k with
/// `write_groups`, and `MoeGroups` on the ids that the top k wrote. After each step every word of
/// the three arrays must be equal, the words that a step leaves too. The ids must be the route.
fn checkOneRowGroups(
    gpa: std.mem.Allocator,
    topk: *const kernels.MoeTopK,
    groups: *const kernels.MoeGroups,
    experts: u32,
    routes: []const OneRoute,
    seed: u64,
) !void {
    var prng: std.Random.DefaultPrng = .init(seed);
    const r = prng.random();
    var pairs_max: u32 = 0;
    for (routes) |route| {
        pairs_max = @max(pairs_max, route.used);
    }
    const word = try GroupWords.init(gpa, experts, pairs_max);
    defer word.deinit(gpa);
    const scan = try GroupWords.init(gpa, experts, pairs_max);
    defer scan.deinit(gpa);
    // The router of the runner holds one output past the experts.
    const logits = try gpa.alloc(f32, experts + 1);
    defer gpa.free(logits);

    for (routes, 0..) |route, step| {
        std.debug.assert(route.ids.len == route.used);
        routeLogits(r, route.ids, logits[0..experts]);
        logits[experts] = 100;
        var ids_buf: [limits.moe_used_max]u32 = undefined;
        var weights_buf: [limits.moe_used_max]f32 = undefined;
        const ids = ids_buf[0..route.used];
        const weights = weights_buf[0..route.used];
        const shape: kernels.MoeTopK.Shape = .{
            .rows = 1,
            .experts = experts,
            .used = route.used,
            .scale = 1,
            .logits_stride = experts + 1,
            .write_groups = true,
        };
        try topk.runOneShotGroups(logits, shape, ids, weights, word.offsets, word.order, word.used);
        try std.testing.expectEqualSlices(u32, route.ids, ids);

        const scan_order = scan.order[0..route.used];
        try groups.runOneShot(ids, experts, scan.offsets, scan_order, scan.used);
        GroupWords.expectEqual(scan, word) catch |err| {
            std.debug.print("one-row groups step {d}: experts={d} used={d} ids={any}\n", .{
                step, experts, route.used, ids,
            });
            return err;
        };
    }
}

/// Compare the groups of one step against `ExpertGroups.init` and the used list.
fn checkGroups(
    ctx: *const Context,
    gpa: std.mem.Allocator,
    seed: u64,
    rows: u32,
    experts: u32,
    used: u32,
) !void {
    var prng: std.Random.DefaultPrng = .init(seed);
    const ids = try gpa.alloc(u32, rows * used);
    defer gpa.free(ids);
    fillIds(prng.random(), ids, experts, used);

    const offsets = try gpa.alloc(u32, experts + 1);
    defer gpa.free(offsets);
    const order = try gpa.alloc(u32, ids.len);
    defer gpa.free(order);
    const used_list = try gpa.alloc(u32, experts + 1);
    defer gpa.free(used_list);
    @memset(offsets, std.math.maxInt(u32));
    @memset(order, std.math.maxInt(u32));
    @memset(used_list, std.math.maxInt(u32));

    var kernel = try kernels.MoeGroups.init(ctx);
    defer kernel.deinit();
    try kernel.runOneShot(ids, experts, offsets, order, used_list);

    const want_offsets = try gpa.alloc(u32, experts + 1);
    defer gpa.free(want_offsets);
    const want_order = try gpa.alloc(u32, ids.len);
    defer gpa.free(want_order);
    const groups: moe.ExpertGroups = .init(ids, want_offsets, want_order);
    try std.testing.expectEqualSlices(u32, want_offsets, offsets);
    try std.testing.expectEqualSlices(u32, want_order, order);

    const want_used = try gpa.alloc(u32, experts + 1);
    defer gpa.free(want_used);
    @memset(want_used, std.math.maxInt(u32));
    usedList(groups, want_used);
    try std.testing.expectEqualSlices(u32, want_used, used_list);
}

/// One grouped linear case: the quant, the matrix shape, and the step.
const GroupCase = struct {
    quant: kernels.LinearGroup.Quant,
    k: u32,
    n: u32,
    experts: u32,
    rows: u32,
    used: u32,
    /// The gate-up reads input row p / used, and the down reads input row p.
    gate_up: bool,
    /// Upload the planes through two arenas and a stage of 5 rows, so the upload takes passes.
    arena: bool = false,
    /// Hand-built picks, `rows * used` of them, in place of the seeded ones. A case with picks
    /// must also pass the coverage check of `expectForcedCoverage`.
    ids: []const u32 = &.{},
    /// The case must leave a tail of output groups in the last workgroup (n / 4 is not a
    /// multiple of the groups per workgroup).
    tail: bool = false,
    /// The output sets of one workgroup. Null takes the rule of `LinearGroup.Shape.sets`.
    group_sets: ?u32 = null,
    /// A buffer that takes the outputs of the step, for a bit compare across cases.
    keep: ?[]f32 = null,
};

/// A case in the column order of `GroupCase`.
fn groupCase(
    quant: kernels.LinearGroup.Quant,
    k: u32,
    n: u32,
    experts: u32,
    rows: u32,
    used: u32,
    gate_up: bool,
    arena: bool,
) GroupCase {
    return .{
        .quant = quant,
        .k = k,
        .n = n,
        .experts = experts,
        .rows = rows,
        .used = used,
        .gate_up = gate_up,
        .arena = arena,
    };
}

/// The file bytes of one expert row of `k` values.
fn rowBytes(kind: kernels.LinearGroup.Quant.Kind, k: usize) usize {
    return switch (kind) {
        .q2_0 => k / 64 * kernels.q2_0_block_bytes,
        .iq4_nl => k / 32 * 18,
        .iq2_xxs, .iq2_xxs_situ => k / 256 * 66,
        .q4_k_swiglu, .q5_k_swiglu, .q5_k, .q6_k => unreachable,
    };
}

/// Fill a random weight: each block takes an f16 scale in [0.005, 0.025) and random code bytes.
fn fillWeight(r: std.Random, kind: kernels.LinearGroup.Quant.Kind, bytes: []u8) void {
    const block_bytes: usize = switch (kind) {
        .q2_0 => kernels.q2_0_block_bytes,
        .iq4_nl => 18,
        .iq2_xxs, .iq2_xxs_situ => 66,
        .q4_k_swiglu, .q5_k_swiglu, .q5_k, .q6_k => unreachable,
    };
    std.debug.assert(bytes.len % block_bytes == 0);
    r.bytes(bytes);
    for (0..bytes.len / block_bytes) |b| {
        const scale: f16 = @floatCast(0.005 + 0.02 * r.float(f32));
        std.mem.writeInt(u16, bytes[b * block_bytes ..][0..2], @bitCast(scale), .little);
    }
}

/// The f64 value of element i of one row of file bytes.
fn weightValue(kind: kernels.LinearGroup.Quant.Kind, row: []const u8, i: usize) f64 {
    switch (kind) {
        .q2_0 => {
            const block = row[i / 64 * kernels.q2_0_block_bytes ..][0..kernels.q2_0_block_bytes];
            const scale: f16 = @bitCast(std.mem.readInt(u16, block[0..2], .little));
            const e = i % 64;
            const code: u2 = @truncate(block[2 + e / 4] >> @intCast(2 * (e % 4)));
            return @as(f64, scale) * @as(f64, @floatFromInt(@as(i32, code) - 1));
        },
        .iq4_nl => return quant_decode.iq4NlValue(row[i / 32 * 18 ..][0..18], i % 32),
        .iq2_xxs, .iq2_xxs_situ => {
            return quant_decode.iq2XxsValue(row[i / 256 * 66 ..][0..66], i % 256);
        },
        .q4_k_swiglu, .q5_k_swiglu, .q5_k, .q6_k => unreachable,
    }
}

/// The f64 sum of output j of expert e over one input row.
fn exactOutput(case: GroupCase, weight: []const u8, e: u32, j: usize, input: []const f32) f64 {
    const stride = rowBytes(case.quant.kind, case.k);
    const row = weight[(@as(usize, e) * case.n + j) * stride ..][0..stride];
    var sum: f64 = 0;
    for (input, 0..) |x, i| {
        sum += @as(f64, x) * weightValue(case.quant.kind, row, i);
    }

    return sum;
}

const situ_beta: f32 = 10;
const situ_linear_beta: f32 = 12;

fn situExact(gate: f64, up: f64) f64 {
    const beta: f64 = situ_beta;
    const lin: f64 = situ_linear_beta;
    return beta * std.math.tanh(gate / beta) / (1 + @exp(-gate)) * (lin * std.math.tanh(up / lin));
}

/// The outputs of one pair: n raw outputs, or n / 2 acts under SiTU.
fn pairWidth(case: GroupCase) usize {
    return if (case.quant.kind == .iq2_xxs_situ) case.n / 2 else case.n;
}

/// The shape claims of a hand-built case: a slot past the used count, an expert with no pair below
/// an expert with pairs, an expert with exactly `rows_max` pairs and one with `rows_max + 1`,
/// and, when the case asks for it, a tail of output groups in the last workgroup.
fn expectForcedCoverage(case: GroupCase, ids: []const u32) !void {
    var counts: [64]u32 = @splat(0);
    try std.testing.expect(case.experts <= counts.len);
    for (ids) |id| {
        try std.testing.expect(id < case.experts);
        counts[id] += 1;
    }

    var used_count: u32 = 0;
    var empty_below_used = false;
    var rows_max_hit = false;
    var rows_max_plus_one_hit = false;
    var last_used: u32 = 0;
    for (counts[0..case.experts], 0..) |c, e| {
        if (c == 0) continue;

        used_count += 1;
        last_used = @intCast(e);
        rows_max_hit = rows_max_hit or c == kernels.LinearGroup.rows_max;
        rows_max_plus_one_hit = rows_max_plus_one_hit or c == kernels.LinearGroup.rows_max + 1;
    }
    for (counts[0..last_used]) |c| {
        empty_below_used = empty_below_used or c == 0;
    }

    const slots = @min(case.experts, @as(u32, @intCast(ids.len)));
    try std.testing.expect(used_count < slots);
    try std.testing.expect(empty_below_used);
    try std.testing.expect(rows_max_hit);
    try std.testing.expect(rows_max_plus_one_hit);
    if (case.tail) {
        const segments = limits.spanSegments(case.k, case.n * case.used);
        try std.testing.expect(case.n / 4 % (limits.span_waves / segments) != 0);
    }
}

/// The picks of a hand-built step of `rows_max + 1` rows and 8 picks over 12 experts. Expert 0
/// holds one pair of every row (`rows_max + 1`), expert 1 holds `rows_max` pairs, expert 3 holds
/// one. Experts 2, 4, and 6 hold none. The slot count is 12, the used count is 9.
fn forcedIds(ids: *[(kernels.LinearGroup.rows_max + 1) * 8]u32) []const u32 {
    const rows = kernels.LinearGroup.rows_max + 1;
    const pool = [_]u32{ 5, 7, 8, 9, 10, 11 };
    for (0..rows) |row| {
        const picks = ids[row * 8 ..][0..8];
        picks[0] = 0;
        picks[1] = if (row < rows - 1) 1 else 3;
        @memcpy(picks[2..], &pool);
    }
    return ids;
}

/// A case on the hand-built picks of `forcedIds`. The SiTU case asks for the output tail.
fn forcedCase(
    quant: kernels.LinearGroup.Quant,
    k: u32,
    n: u32,
    gate_up: bool,
    ids: []const u32,
) GroupCase {
    return .{
        .quant = quant,
        .k = k,
        .n = n,
        .experts = 12,
        .rows = kernels.LinearGroup.rows_max + 1,
        .used = 8,
        .gate_up = gate_up,
        .ids = ids,
        .tail = quant.kind == .iq2_xxs_situ,
    };
}

/// Run the grouped linear over the rows of `ids`, with the groups from the CPU.
fn runGroup(
    kernel: *const kernels.LinearGroup,
    weight: kernels.LinearGroup.Weight,
    case: GroupCase,
    gpa: std.mem.Allocator,
    ids: []const u32,
    input: []const f32,
    out: []f32,
) !void {
    const rows: u32 = @intCast(ids.len / case.used);
    const offsets = try gpa.alloc(u32, case.experts + 1);
    defer gpa.free(offsets);
    const order = try gpa.alloc(u32, ids.len);
    defer gpa.free(order);
    const used_list = try gpa.alloc(u32, case.experts + 1);
    defer gpa.free(used_list);
    @memset(used_list, 0);
    usedList(.init(ids, offsets, order), used_list);

    const shape: kernels.LinearGroup.Shape = .{
        .k = case.k,
        .n = case.n,
        .experts = case.experts,
        .rows = rows,
        .used = case.used,
        .pair_div = if (case.gate_up) case.used else 1,
        .beta = situ_beta,
        .linear_beta = situ_linear_beta,
        .group_sets = case.group_sets,
    };
    @memset(out, std.math.nan(f32));
    try kernel.runOneShot(weight, input, offsets, order, used_list, shape, out);
}

/// Run one grouped case: every pair within the tolerance of the f64 sum, and the bits of each
/// row alone. Returns the largest relative error.
fn checkGroupCase(ctx: *const Context, gpa: std.mem.Allocator, case: GroupCase, seed: u64) !f64 {
    var prng: std.Random.DefaultPrng = .init(seed);
    const r = prng.random();
    const stride = rowBytes(case.quant.kind, case.k);
    const weight_bytes = try gpa.alloc(u8, @as(usize, case.experts) * case.n * stride);
    defer gpa.free(weight_bytes);
    fillWeight(r, case.quant.kind, weight_bytes);

    const pairs = case.rows * case.used;
    const input_rows = if (case.gate_up) case.rows else pairs;
    const input = try gpa.alloc(f32, input_rows * case.k);
    defer gpa.free(input);
    for (input) |*x| {
        x.* = r.float(f32) * 2 - 1;
    }

    const ids = try gpa.alloc(u32, pairs);
    defer gpa.free(ids);
    if (case.ids.len == 0) {
        fillIds(r, ids, case.experts, case.used);
    } else {
        try std.testing.expectEqual(pairs, case.ids.len);
        @memcpy(ids, case.ids);
        try expectForcedCoverage(case, ids);
    }

    var kernel = try kernels.LinearGroup.init(ctx, case.quant);
    defer kernel.deinit();

    var q20: kernels.Q80Weight = undefined;
    var planes: kernels.PlaneWeight = undefined;
    const rows_all = case.experts * case.n;
    var small: kernels.VramArena = .init(ctx, gpa, .{
        .storage_buffer_bit = true,
        .transfer_dst_bit = true,
    }, 1 << 20);
    defer small.deinit();
    var quants: kernels.VramArena = .init(ctx, gpa, .{
        .storage_buffer_bit = true,
        .transfer_dst_bit = true,
    }, 1 << 20);
    defer quants.deinit();
    var stage: kernels.UploadStage = .init(ctx);
    defer stage.deinit();
    const weight: kernels.LinearGroup.Weight = switch (case.quant.kind) {
        .q2_0 => blk: {
            q20 = try kernels.Q80Weight.initQ20(ctx, weight_bytes, case.k, rows_all);
            break :blk .{ .q2_0 = &q20 };
        },
        .iq4_nl, .iq2_xxs, .iq2_xxs_situ => blk: {
            const form: kernels.PlaneForm = if (case.quant.kind == .iq4_nl) .iq4_nl else .iq2_xxs;
            if (!case.arena) {
                planes = try .initOwned(ctx, form, weight_bytes, case.k, rows_all);
                break :blk .{ .planes = &planes };
            }

            const d_row = case.k / form.blockValues() * 2;
            try stage.ensure(5 * d_row, 5 * (stride - d_row));
            const bytes = weight_bytes;
            planes = try .initInArenas(ctx, &stage, &small, &quants, form, bytes, case.k, rows_all);
            break :blk .{ .planes = &planes };
        },
        // The K-quants run the frame form alone, in `vulkan_kquant_group_test.zig`.
        .q4_k_swiglu, .q5_k_swiglu, .q5_k, .q6_k => unreachable,
    };
    defer switch (case.quant.kind) {
        .q2_0 => q20.deinit(),
        else => planes.deinit(),
    };

    const width = pairWidth(case);
    const out = try gpa.alloc(f32, pairs * width);
    defer gpa.free(out);
    try runGroup(&kernel, weight, case, gpa, ids, input, out);
    if (case.keep) |keep| {
        try std.testing.expectEqual(out.len, keep.len);
        @memcpy(keep, out);
    }

    // Each row alone, as a step of one row.
    const alone = try gpa.alloc(f32, case.used * width);
    defer gpa.free(alone);
    for (0..case.rows) |row| {
        const row_ids = ids[row * case.used ..][0..case.used];
        const row_input = if (case.gate_up)
            input[row * case.k ..][0..case.k]
        else
            input[row * case.used * case.k ..][0 .. case.used * case.k];
        try runGroup(&kernel, weight, case, gpa, row_ids, row_input, alone);
        const got = out[row * case.used * width ..][0 .. case.used * width];
        for (got, alone, 0..) |g, a, i| {
            if (@as(u32, @bitCast(g)) == @as(u32, @bitCast(a))) continue;

            std.debug.print("row {d} entry {d}: step={e} alone={e}\n", .{ row, i, g, a });
            return error.GroupRowDiffersFromRowAlone;
        }
    }

    // Each pair against the f64 sum of its expert.
    const tolerance = case.quant.tolerance.relative;
    const exact = try gpa.alloc(f64, case.n);
    defer gpa.free(exact);
    const want = try gpa.alloc(f64, width);
    defer gpa.free(want);
    var err_max: f64 = 0;
    for (0..pairs) |p| {
        const in_row = if (case.gate_up) p / case.used else p;
        const x = input[in_row * case.k ..][0..case.k];
        for (exact, 0..) |*v, j| {
            v.* = exactOutput(case, weight_bytes, ids[p], j, x);
        }
        if (case.quant.kind == .iq2_xxs_situ) {
            for (want, 0..) |*v, c| {
                v.* = situExact(exact[c], exact[case.n / 2 + c]);
            }
        } else {
            @memcpy(want, exact);
        }

        var scale_max: f64 = 0;
        for (want) |v| {
            scale_max = @max(scale_max, @abs(v));
        }
        for (want, out[p * width ..][0..width], 0..) |v, g, j| {
            const err = @abs(@as(f64, g) - v) / scale_max;
            err_max = @max(err_max, err);
            if (err <= tolerance) continue;

            std.debug.print("pair {d} j {d}: got={e} want={e} rel={e}\n", .{ p, j, g, v, err });
            return error.GroupPastTolerance;
        }
    }

    return err_max;
}

// -- tests ------------------------------------------------------------------

test "MoeTopK: the ids of routeTopK on tied and random keys, and the route weights" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const ctx = try openContext(arena_state.allocator());
    defer ctx.deinit();

    const gpa = std.testing.allocator;
    // The Inkling-2 router, the widest router of two experts per lane, and a small one.
    const shapes = [_]kernels.MoeTopK.Shape{
        .{ .rows = 9, .experts = 128, .used = 8, .scale = 2.5 },
        .{ .rows = 1, .experts = 128, .used = 8, .scale = 2.5 },
        .{ .rows = 2, .experts = limits.moe_experts_max, .used = 8, .scale = 1 },
        .{ .rows = 128, .experts = limits.moe_experts_max, .used = 8, .scale = 1 },
        .{ .rows = 4, .experts = limits.moe_experts_max, .used = limits.moe_used_max, .scale = 1 },
        .{ .rows = 3, .experts = 7, .used = 3, .scale = 1 },
    };
    for (shapes, 0..) |shape, i| {
        try checkTopK(ctx, gpa, 0x7041 + i, shape, true);
        try checkTopK(ctx, gpa, 0x7051 + i, shape, false);
    }
}

test "MoeTopK: a NaN key ranks last and every pick is written" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const ctx = try openContext(arena_state.allocator());
    defer ctx.deinit();

    const gpa = std.testing.allocator;
    const shapes = [_]kernels.MoeTopK.Shape{
        .{ .rows = 5, .experts = 128, .used = 8, .scale = 2.5 },
        .{ .rows = 5, .experts = limits.moe_experts_max, .used = limits.moe_used_max, .scale = 1 },
        .{ .rows = 5, .experts = 7, .used = 3, .scale = 1 },
    };
    for (shapes, 0..) |shape, i| {
        try checkTopKNan(ctx, gpa, 0x7061 + i, shape, false);
        try checkTopKNan(ctx, gpa, 0x7071 + i, shape, true);
    }
}

test "MoeTopK word walk: the key rows of both forms at 128 and 256 experts and 1 to 128 rows" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const ctx = try openContext(arena_state.allocator());
    defer ctx.deinit();

    const gpa = std.testing.allocator;
    const case_count: u32 = std.enums.values(KeyCase).len;
    for ([_]kernels.MoeTopK.Form{ .softmax, .sigmoid }) |form| {
        var kernel: kernels.MoeTopK = try .initForm(ctx, form);
        defer kernel.deinit();
        // The Inkling-2 router, the Qwen4 router, and the most picks of a row.
        const routers = [_][2]u32{ .{ 128, 8 }, .{ 256, 8 }, .{ 256, limits.moe_used_max } };
        for (routers) |router| {
            for ([_]u32{ 1, 2, 9, 128 }) |rows| {
                const shape: kernels.MoeTopK.Shape = .{
                    .rows = rows,
                    .experts = router[0],
                    .used = router[1],
                    .scale = if (form == .softmax) 1 else 2.5,
                    .logits_stride = if (form == .softmax) router[0] + 1 else null,
                };
                // Each case leads one step, so a step of one row runs each case alone. A softmax
                // step of every case needs one step.
                const one_step = form == .softmax and rows >= case_count;
                const steps: u32 = if (one_step) 1 else case_count;
                for (0..steps) |first| {
                    // The device add of a subnormal bias to a probability of 0 can flush the
                    // sum to 0, so the sigmoid form takes no subnormal bias.
                    if (form == .sigmoid and first == @intFromEnum(KeyCase.subnormal)) continue;

                    const seed = 0x7101 + first + 0x100 * rows + 0x10000 * router[0];
                    try checkWalk(gpa, &kernel, shape, @intCast(first), seed);
                }
            }
        }
    }
}

test "MoeTopK one-row groups: every word of the arrays of MoeGroups, over two steps" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const ctx = try openContext(arena_state.allocator());
    defer ctx.deinit();

    const gpa = std.testing.allocator;
    var topk: kernels.MoeTopK = try .initForm(ctx, .softmax);
    defer topk.deinit();
    var groups: kernels.MoeGroups = try .init(ctx);
    defer groups.deinit();

    // Picks in a cluster at the low ids and at the high ids leave the other groups empty. The
    // second step of each pair changes the picks and the pick count, so a word that a step
    // leaves keeps the count of the step before.
    const low = [_]u32{ 7, 6, 5, 4, 3, 2, 1, 0 };
    const high = [_]u32{ 248, 255, 249, 254, 250, 253, 251, 252 };
    const ends = [_]u32{ 255, 0, 128, 127 };
    const spread = [_]u32{ 200, 3, 77, 129, 64, 31, 180, 250, 11, 99, 140, 160, 1, 254, 42, 63 };
    const wide = [_]OneRoute{
        .{ .used = 8, .ids = spread[0..8] },
        .{ .used = 4, .ids = &ends },
        .{ .used = 8, .ids = &high },
        .{ .used = 8, .ids = &low },
        .{ .used = limits.moe_used_max, .ids = &spread },
        .{ .used = 8, .ids = spread[8..] },
    };
    try checkOneRowGroups(gpa, &topk, &groups, 256, &wide, 0x7201);

    const ends_128 = [_]u32{ 127, 0, 64, 63 };
    const spread_128 = [_]u32{ 100, 3, 77, 120, 64, 31, 90, 126, 11, 99, 60, 70, 1, 125, 42, 63 };
    const inkling = [_]OneRoute{
        .{ .used = 8, .ids = spread_128[0..8] },
        .{ .used = 4, .ids = &ends_128 },
        .{ .used = 8, .ids = &low },
        .{ .used = limits.moe_used_max, .ids = &spread_128 },
    };
    try checkOneRowGroups(gpa, &topk, &groups, 128, &inkling, 0x7202);

    const small = [_]OneRoute{
        .{ .used = 3, .ids = &.{ 6, 0, 3 } },
        .{ .used = 5, .ids = &.{ 1, 2, 4, 5, 6 } },
        .{ .used = 3, .ids = &.{ 2, 1, 0 } },
    };
    try checkOneRowGroups(gpa, &topk, &groups, 7, &small, 0x7203);

    // Random routes, one step after another.
    var prng: std.Random.DefaultPrng = .init(0x7204);
    var picks: [8][8]u32 = undefined;
    var randoms: [8]OneRoute = undefined;
    for (&picks, &randoms) |*p, *route| {
        fillIds(prng.random(), p, 256, 8);
        route.* = .{ .used = 8, .ids = p };
    }
    try checkOneRowGroups(gpa, &topk, &groups, 256, &randoms, 0x7205);
}

test "MoeTopK one-row groups: a row alone gives the ids and the weight bits of its step" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const ctx = try openContext(arena_state.allocator());
    defer ctx.deinit();

    const gpa = std.testing.allocator;
    var topk: kernels.MoeTopK = try .initForm(ctx, .softmax);
    defer topk.deinit();
    const cases = std.enums.values(KeyCase);
    const experts: u32 = 256;
    const used: u32 = 8;
    const rows: u32 = 2 * cases.len;
    const stride = experts + 1;
    var prng: std.Random.DefaultPrng = .init(0x7301);
    const logits = try gpa.alloc(f32, rows * stride);
    defer gpa.free(logits);
    @memset(logits, 100);
    for (0..rows) |row| {
        fillKeyCase(prng.random(), cases[row % cases.len], logits[row * stride ..][0..experts]);
    }

    const ids = try gpa.alloc(u32, rows * used);
    defer gpa.free(ids);
    const weights = try gpa.alloc(f32, ids.len);
    defer gpa.free(weights);
    const shape: kernels.MoeTopK.Shape = .{
        .rows = rows,
        .experts = experts,
        .used = used,
        .scale = 1,
        .logits_stride = stride,
    };
    try topk.runOneShot(logits, &.{}, shape, ids, weights);

    const words = try GroupWords.init(gpa, experts, used);
    defer words.deinit(gpa);
    for (0..rows) |row| {
        var one_ids: [8]u32 = undefined;
        var one_weights: [8]f32 = undefined;
        var one = shape;
        one.rows = 1;
        one.write_groups = true;
        const line = logits[row * stride ..][0..stride];
        const g = words;
        try topk.runOneShotGroups(line, one, &one_ids, &one_weights, g.offsets, g.order, g.used);
        try std.testing.expectEqualSlices(u32, ids[row * used ..][0..used], &one_ids);
        for (weights[row * used ..][0..used], one_weights) |want, got| {
            const same = @as(u32, @bitCast(want)) == @as(u32, @bitCast(got));
            try std.testing.expect(same or (std.math.isNan(want) and std.math.isNan(got)));
        }
    }
}

test "MoeGroups: the offsets and the order of ExpertGroups, and the used list" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const ctx = try openContext(arena_state.allocator());
    defer ctx.deinit();

    const gpa = std.testing.allocator;
    // One row, a short step, a full prefill step, the most pairs, and few experts with many
    // pairs each.
    try checkGroups(ctx, gpa, 0x6701, 1, 128, 8);
    try checkGroups(ctx, gpa, 0x6702, 3, 128, 8);
    try checkGroups(ctx, gpa, 0x6703, 128, 128, 8);
    try checkGroups(ctx, gpa, 0x6704, 128, limits.moe_experts_max, limits.moe_used_max);
    try checkGroups(ctx, gpa, 0x6705, 100, 5, 2);
}

test "LinearGroup: hand-built picks reach the unused slots, the chunk edges, and the output tail" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const ctx = try openContext(arena_state.allocator());
    defer ctx.deinit();

    const gpa = std.testing.allocator;
    const Q = kernels.LinearGroup.Quant;
    var ids_store: [(kernels.LinearGroup.rows_max + 1) * 8]u32 = undefined;
    const ids = forcedIds(&ids_store);
    // n = 4100 at 8 picks gives 1 segment and 4 output groups per workgroup, and 1025 groups
    // leave 1 group in the last workgroup, so the store check and the clamp run.
    const cases = [_]GroupCase{
        forcedCase(Q.iq2_xxs_situ, 256, 4100, true, ids),
        forcedCase(Q.iq4_nl, 64, 20, false, ids),
        forcedCase(Q.q2_0, 64, 20, true, ids),
    };
    for (cases, 0..) |case, i| {
        const err = try checkGroupCase(ctx, gpa, case, 0x6b00 + i);
        std.debug.print("forced case {d} {t}: rel_max={e}\n", .{ i, case.quant.kind, err });
    }
}

test "LinearGroup: the output sets of a workgroup move no bit, at decode and over chunks" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const ctx = try openContext(arena_state.allocator());
    defer ctx.deinit();

    const gpa = std.testing.allocator;
    const Q = kernels.LinearGroup.Quant;
    // Decode: 1 row of 8 picks, so 8 slots of 1 pair, at the Inkling-2 widths. Chunks: 10 rows
    // run two chunks of the rows-8 blob. n = 4100 at 1 segment leaves 257 output sets, so a
    // workgroup of 2, 4, or 8 sets meets the end of the matrix inside its walk.
    const cases = [_]GroupCase{
        groupCase(Q.iq2_xxs_situ, 2304, 2304, 12, 1, 8, true, false),
        groupCase(Q.iq4_nl, 1152, 2304, 12, 1, 8, false, false),
        groupCase(Q.q2_0, 1152, 2304, 12, 1, 8, false, false),
        groupCase(Q.iq2_xxs_situ, 256, 4100, 12, 3, 8, true, false),
        groupCase(Q.iq4_nl, 1152, 2304, 12, 10, 2, false, false),
    };
    const sets_list = [_]?u32{ null, 1, 2, 4, 8 };
    for (cases, 0..) |case, i| {
        const width = pairWidth(case);
        const first = try gpa.alloc(f32, case.rows * case.used * width);
        defer gpa.free(first);
        const other = try gpa.alloc(f32, first.len);
        defer gpa.free(other);
        for (sets_list, 0..) |sets, t| {
            var run = case;
            run.group_sets = sets;
            run.keep = if (t == 0) first else other;
            const err = try checkGroupCase(ctx, gpa, run, 0x6c00 + i);
            if (t == 0) {
                const shape: kernels.LinearGroup.Shape = .{
                    .k = case.k,
                    .n = case.n,
                    .experts = case.experts,
                    .rows = case.rows,
                    .used = case.used,
                    .pair_div = if (case.gate_up) case.used else 1,
                };
                std.debug.print("sets case {d} {t}: rule sets={d} rel_max={e}\n", .{
                    i,
                    case.quant.kind,
                    shape.sets(),
                    err,
                });
                continue;
            }

            for (first, other, 0..) |a, b, e| {
                if (@as(u32, @bitCast(a)) == @as(u32, @bitCast(b))) continue;

                std.debug.print("case {d} sets {?d} entry {d}: {e} {e}\n", .{ i, sets, e, a, b });
                return error.SetsMoveBits;
            }
        }
    }
}

test "LinearGroup: checkGroupArrays refuses arrays that would leave a buffer" {
    const shape: kernels.LinearGroup.Shape = .{
        .k = 64,
        .n = 4,
        .experts = 3,
        .rows = 2,
        .used = 2,
        .pair_div = 2,
    };
    const offsets = [_]u32{ 0, 1, 3, 4 };
    const order = [_]u32{ 0, 2, 1, 3 };
    const used = [_]u32{ 3, 0, 1, 2 };
    try kernels.checkGroupArrays(shape, 2, &offsets, &order, &used);

    const bad = error.InvalidGroupArrays;
    try std.testing.expectError(
        bad,
        kernels.checkGroupArrays(shape, 1, &offsets, &order, &used),
    );
    const bad_order = [_]u32{ 0, 2, 1, 4 };
    try std.testing.expectError(
        bad,
        kernels.checkGroupArrays(shape, 2, &offsets, &bad_order, &used),
    );
    const bad_end = [_]u32{ 0, 1, 3, 3 };
    try std.testing.expectError(
        bad,
        kernels.checkGroupArrays(shape, 2, &bad_end, &order, &used),
    );
    const bad_mono = [_]u32{ 0, 3, 1, 4 };
    try std.testing.expectError(
        bad,
        kernels.checkGroupArrays(shape, 2, &bad_mono, &order, &used),
    );
    const bad_used = [_]u32{ 3, 0, 1, 3 };
    try std.testing.expectError(
        bad,
        kernels.checkGroupArrays(shape, 2, &offsets, &order, &bad_used),
    );
    const too_many = [_]u32{ 5, 0, 1, 2 };
    try std.testing.expectError(
        bad,
        kernels.checkGroupArrays(shape, 2, &offsets, &order, &too_many),
    );
}

test "LinearGroup: each pair keeps the tolerance of the f64 sum and the bits of its row alone" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const ctx = try openContext(arena_state.allocator());
    defer ctx.deinit();

    const gpa = std.testing.allocator;
    const Q = kernels.LinearGroup.Quant;
    // The Inkling-2 widths: gate-up 2304 to 2 x 1152, down 1152 to 2304, at 8 picks (2 segments)
    // and at 2 or 3 picks (4 segments). A case of 1 segment (n * used of 32768). Short cases of
    // 10 and 11 rows run the chunk loop with a short last chunk. The columns: quant, k, n,
    // experts, rows, used, gate-up input map, arena upload.
    const cases = [_]GroupCase{
        groupCase(Q.iq2_xxs_situ, 2304, 2304, 12, 2, 8, true, false),
        groupCase(Q.iq4_nl, 1152, 2304, 12, 2, 8, false, false),
        groupCase(Q.q2_0, 1152, 2304, 12, 1, 8, false, false),
        groupCase(Q.iq2_xxs, 2304, 2304, 8, 3, 2, true, false),
        groupCase(Q.iq2_xxs_situ, 2304, 2304, 8, 2, 3, true, false),
        groupCase(Q.iq2_xxs, 256, 4096, 8, 2, 8, true, false),
        groupCase(Q.iq4_nl, 1152, 2304, 6, 3, 2, false, false),
        groupCase(Q.iq4_nl, 64, 20, 4, 11, 3, false, false),
        groupCase(Q.iq4_nl, 128, 12, 3, 2, 2, false, true),
        groupCase(Q.iq2_xxs, 512, 8, 5, 4, 2, true, true),
        groupCase(Q.q2_0, 1152, 2304, 6, 3, 2, false, false),
        groupCase(Q.q2_0, 128, 9, 3, 10, 2, true, false),
    };
    for (cases, 0..) |case, i| {
        const err = try checkGroupCase(ctx, gpa, case, 0x6a00 + i);
        std.debug.print("grouped case {d} {t}: segments={d} rel_max={e}\n", .{
            i,
            case.quant.kind,
            limits.spanSegments(case.k, case.n * case.used),
            err,
        });
    }
}
