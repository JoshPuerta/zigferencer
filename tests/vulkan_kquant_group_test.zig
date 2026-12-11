//! The grouped K-quant expert linears and the softmax router on the device, against the f64 sums
//! of the file weights and the CPU router.
//!
//! Bound. Each output of a pair stays within the declared tolerance of its f64 sum, relative to
//! the largest output of the pair. The f64 sum reads the values of the format definition
//! (`quant_decode.dequantQ4K`, `dequantQ5K`, `naive.dequantQ6K`). A SwiGLU form compares each act
//! with SwiGLU of the f64 sums of its gate and up outputs, relative to the largest gate times the
//! largest up of the pair. To first order an act moves by `silu'(g) u dg + silu(g) du`, and
//! `|silu'| < 1.1`, so that product scales the error of the sums whatever the outputs of a pair.
//! The largest act does not: a pair of few acts can hold a large gate times an up near zero.
//!
//! Block units. The blobs of 1 and 8 rows of a Q4_K or Q5_K kernel step the vec4s L and L + 32 of
//! a block together, and the chunk blobs of 2 to 7 rows step one vec4 a lane in the order of the
//! kernel before the block unit. A row of a step of 2 to 7 rows runs a vec4 chunk blob, and that
//! row alone runs the one-row blob, so the bits of a row alone prove the one-row blob equal to the
//! vec4 order. A row of a step of 8 or more rows runs the blob of 8 rows, so the same test proves
//! that blob equal to the one-row blob, also for the chunks of fewer than 8 pairs. When the k
//! segments split a block, a one-row step runs the blob of 2 rows and a longer step the blob of 7
//! rows (`blobRowsOf`), and the same test holds them to the bits of the vec4 blobs. The pattern
//! fill gives each sub-block of a block its own scale and a min above 15, and the qh bytes of 8
//! adjacent blocks take each of the 256 values, so each field of the decode moves an output.
//!
//! Frames. The kernels read every expert through a frame table. A bed puts the experts in a
//! shuffled frame order, the first D frames in a device weight and the others in host buffers.
//! The outputs must be bit-equal for D = E, E / 2, and 0, because a table changes where a kernel
//! reads an expert, never what it reads. A row of a step must have the bits of a step of that
//! row alone.
//!
//! Router. `MoeTopK` in the softmax form must pick the ids of `moe.routeTopKSoftmax` on logits
//! with distinct probabilities, and on logits with many equal values, where the lower id must
//! come first. The weights stay within the declared tolerance of `moe.routeWeights` at scale 1.
//!
//! Software device. It has one memory type, so the tiers are two buffers of one kind. A wrong
//! tier or a wrong index still reads the bytes of another expert.
//!
//! Skips. Each test returns `error.SkipZigTest` when no Vulkan device is reachable.

const std = @import("std");
const zigferencer = @import("zigferencer");
const vulkan_device = @import("vulkan_device.zig");

const kernels = zigferencer.ops_vulkan;
const moe = zigferencer.moe;
const naive = zigferencer.ops;
const quant_decode = zigferencer.quant_decode;
const limits = zigferencer.limits;
const Context = zigferencer.vulkan_ctx.Context;

const Allocator = std.mem.Allocator;
const LinearGroup = kernels.LinearGroup;
const Quant = LinearGroup.Quant;
const PlaneForm = kernels.PlaneForm;
// The test modules hold no Vulkan binding, so the view type comes from the kernel layer.
const View = @FieldType(LinearGroup.FrameWeight, "table");
const testing = std.testing;

// -- fixtures ---------------------------------------------------------------

/// A context at a stable address: the kernels keep a pointer to it.
fn openContext(arena: Allocator) !*Context {
    const ctx = try arena.create(Context);
    ctx.* = try vulkan_device.openContext(arena);
    return ctx;
}

/// One grouped case: the quant, the matrix shape, and the step.
const Case = struct {
    quant: Quant,
    k: u32,
    /// The outputs of one expert matrix: the gate outputs, then the up outputs, under SwiGLU.
    n: u32,
    experts: u32,
    rows: u32,
    used: u32,
    /// The case must leave a tail of output groups in the last workgroup.
    tail: bool = false,
    /// The output sets of one workgroup. Null takes the rule of `limits.groupSets`.
    sets: ?u32 = null,
    fill: Fill = .random,

    /// The case with another quant.
    fn with(case: Case, quant: Quant) Case {
        var other = case;
        other.quant = quant;
        return other;
    }

    fn form(case: Case) PlaneForm {
        return case.quant.planeForm().?;
    }

    fn gateUp(case: Case) bool {
        return case.quant.halvesOutputs();
    }

    /// The outputs of one pair: n raw outputs, or n / 2 acts under SwiGLU.
    fn width(case: Case) usize {
        return if (case.gateUp()) case.n / 2 else case.n;
    }

    fn expertBytes(case: Case) usize {
        return @as(usize, case.n) * (case.k / 256) * case.form().blockBytes();
    }

    fn pairs(case: Case) u32 {
        return case.rows * case.used;
    }

    fn shape(case: Case, rows: u32) LinearGroup.Shape {
        return .{
            .k = case.k,
            .n = case.n,
            .experts = case.experts,
            .rows = rows,
            .used = case.used,
            .pair_div = if (case.gateUp()) case.used else 1,
            .group_sets = case.sets,
        };
    }

    fn segments(case: Case) u32 {
        return case.shape(case.rows).segments();
    }
};

/// The weight bytes of a case. `patterns` writes the scale bytes and the qh bytes of each Q4_K
/// and Q5_K block over the random bytes.
const Fill = enum { random, patterns };

/// Fill a random weight: random bytes, and in each block an f16 d in [0.005, 0.025) and, for
/// Q4_K and Q5_K, an f16 dmin in [0.001, 0.011).
fn fillWeight(r: std.Random, form: PlaneForm, fill: Fill, bytes: []u8) void {
    const block_bytes = form.blockBytes();
    std.debug.assert(bytes.len % block_bytes == 0);
    r.bytes(bytes);
    for (0..bytes.len / block_bytes) |b| {
        const block = bytes[b * block_bytes ..][0..block_bytes];
        const d: f16 = @floatCast(0.005 + 0.02 * r.float(f32));
        const dmin: f16 = @floatCast(0.001 + 0.01 * r.float(f32));
        switch (form) {
            .q4_k, .q5_k => {
                std.mem.writeInt(u16, block[0..2], @bitCast(d), .little);
                std.mem.writeInt(u16, block[2..4], @bitCast(dmin), .little);
            },
            .q6_k => std.mem.writeInt(u16, block[208..210], @bitCast(d), .little),
            .iq2_xxs, .iq4_nl => unreachable,
        }
        if (fill == .patterns) {
            fillPatterns(form, block, b);
        }
    }
}

/// Write the scales, the mins, and the qh bytes of block `b` of a Q4_K or Q5_K weight. Sub-block s
/// takes the scale 1 + (5 b + 7 s) % 63 and the min 16 + (3 b + 11 s) % 48: 8 different scales
/// and 8 different mins, each min above 15. Byte t of qh takes (32 b + t) % 256.
fn fillPatterns(form: PlaneForm, block: []u8, b: usize) void {
    std.debug.assert(form == .q4_k or form == .q5_k);
    std.debug.assert(block.len == form.blockBytes());
    var sc: [8]u8 = undefined; // each entry written by the loop below
    var m: [8]u8 = undefined; // each entry written by the loop below
    for (&sc, &m, 0..) |*scale, *min, sub| {
        scale.* = @intCast(1 + (5 * b + 7 * sub) % 63);
        min.* = @intCast(16 + (3 * b + 11 * sub) % 48);
    }
    // The packing of `q4kScaleMin`: bytes 0..3 hold sc(j) and the high bits of sc(j + 4), bytes
    // 4..7 hold m(j) and the high bits of m(j + 4), bytes 8..11 hold the low nibbles.
    const scales = block[4..16];
    for (0..4) |j| {
        scales[j] = sc[j] | (sc[j + 4] >> 4) << 6;
        scales[j + 4] = m[j] | (m[j + 4] >> 4) << 6;
        scales[j + 8] = (sc[j + 4] & 15) | (m[j + 4] & 15) << 4;
    }
    if (form == .q5_k) {
        for (block[16..48], 0..) |*qh, t| {
            qh.* = @truncate(32 * b + t);
        }
    }
}

/// The values of the format definition for whole blocks.
fn dequant(form: PlaneForm, src: []const u8, dst: []f32) void {
    switch (form) {
        .q4_k => quant_decode.dequantQ4K(src, dst),
        .q5_k => quant_decode.dequantQ5K(src, dst),
        .q6_k => naive.dequantQ6K(src, dst),
        .iq2_xxs, .iq4_nl => unreachable,
    }
}

/// Pick `used` distinct experts for each row.
fn fillIds(r: std.Random, ids: []u32, experts: u32, used: u32) void {
    std.debug.assert(ids.len % used == 0);
    std.debug.assert(used <= experts);
    for (0..ids.len / used) |row| {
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

/// The frames of one case at `dev` device frames. Expert e sits in frame `frame_of[e]`. The
/// device frames are a device weight in frame order, and the host frames are one host buffer for
/// each part. A tier with no frame binds the views of the other tier.
const Bed = struct {
    device: ?kernels.PlaneWeight,
    host: [kernels.planes_max]kernels.HostBuffer,
    table: kernels.HostBuffer,
    weight: LinearGroup.FrameWeight,

    fn init(
        ctx: *const Context,
        gpa: Allocator,
        case: Case,
        weight_bytes: []const u8,
        frame_of: []const u32,
        dev: u32,
    ) !Bed {
        std.debug.assert(frame_of.len == case.experts);
        std.debug.assert(dev <= case.experts);
        const form = case.form();
        const sizes = form.planeBytes();
        const expert_bytes = case.expertBytes();
        const expert_blocks = expert_bytes / form.blockBytes();
        const expert_at = try gpa.alloc(u32, case.experts);
        defer gpa.free(expert_at);
        for (frame_of, 0..) |f, e| {
            expert_at[f] = @intCast(e);
        }

        var bed: Bed = .{
            .device = null,
            .host = @splat(.{ .ctx = ctx }),
            .table = .{ .ctx = ctx },
            .weight = .{
                .device = undefined, // entries 0..sizes.len written below
                .host = undefined, // entries 0..sizes.len written below
                .table = undefined, // written below
                .in_features = case.k,
                .rows = case.experts * case.n,
            },
        };
        errdefer bed.deinit();

        if (dev > 0) {
            const bytes = try gpa.alloc(u8, dev * expert_bytes);
            defer gpa.free(bytes);
            for (0..dev) |f| {
                const src = weight_bytes[expert_at[f] * expert_bytes ..][0..expert_bytes];
                @memcpy(bytes[f * expert_bytes ..][0..expert_bytes], src);
            }
            bed.device = try kernels.PlaneWeight.initOwned(ctx, form, bytes, case.k, dev * case.n);
        }

        const host_frames = case.experts - dev;
        if (host_frames > 0) {
            for (sizes, 0..) |size, p| {
                try bed.host[p].ensure(host_frames * expert_blocks * size);
            }
            for (dev..case.experts) |f| {
                var outs: [kernels.planes_max][]u8 = undefined;
                for (sizes, 0..) |size, p| {
                    const part = bed.host[p].sliceTyped(u8, host_frames * expert_blocks * size);
                    outs[p] = part[(f - dev) * expert_blocks * size ..][0 .. expert_blocks * size];
                }
                const src = weight_bytes[expert_at[f] * expert_bytes ..][0..expert_bytes];
                kernels.splitPlanes(form, src, outs[0..sizes.len]);
            }
        }

        for (sizes, 0..) |size, p| {
            const host_range = host_frames * expert_blocks * size;
            const host_view: ?View = if (host_frames > 0)
                .{ .buffer = bed.host[p].buffer, .offset = 0, .range = host_range }
            else
                null;
            const device_view = if (bed.device) |*w| w.plane(p) else host_view.?;
            bed.weight.device[p] = device_view;
            bed.weight.host[p] = host_view orelse device_view;
        }

        try bed.table.ensure(4 * (1 + case.experts));
        const words = bed.table.sliceTyped(u32, 1 + case.experts);
        words[0] = dev;
        @memcpy(words[1..], frame_of);
        bed.weight.table = .{ .buffer = bed.table.buffer, .offset = 0, .range = words.len * 4 };
        return bed;
    }

    fn deinit(self: *Bed) void {
        self.table.deinit();
        for (&self.host) |*h| {
            h.deinit();
        }
        if (self.device) |*w| {
            w.deinit();
        }
    }
};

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

/// Run the grouped linear over the rows of `ids`, with the groups from the CPU.
fn runStep(
    kernel: *const LinearGroup,
    bed: *const Bed,
    case: Case,
    gpa: Allocator,
    ids: []const u32,
    input: []const f32,
    out: []f32,
) !void {
    const offsets = try gpa.alloc(u32, case.experts + 1);
    defer gpa.free(offsets);
    const order = try gpa.alloc(u32, ids.len);
    defer gpa.free(order);
    const used_list = try gpa.alloc(u32, case.experts + 1);
    defer gpa.free(used_list);
    @memset(used_list, 0);
    usedList(.init(ids, offsets, order), used_list);

    const rows: u32 = @intCast(ids.len / case.used);
    @memset(out, std.math.nan(f32));
    const weight: LinearGroup.Weight = .{ .frames = &bed.weight };
    try kernel.runOneShot(weight, input, offsets, order, used_list, case.shape(rows), out);
}

fn expectSameBits(want: []const f32, got: []const f32) !void {
    try testing.expectEqual(want.len, got.len);
    for (want, got, 0..) |a, b, i| {
        if (@as(u32, @bitCast(a)) == @as(u32, @bitCast(b))) continue;

        std.debug.print("entry {d}: {e} against {e}\n", .{ i, a, b });
        return error.BitsDiffer;
    }
}

fn maxAbs(values: []const f64) f64 {
    var max: f64 = 0;
    for (values) |v| {
        max = @max(max, @abs(v));
    }
    return max;
}

/// SwiGLU of one gate and up pair in f64.
fn swigluExact(gate: f64, up: f64) f64 {
    return gate / (1 + @exp(-gate)) * up;
}

/// The largest error of the outputs of every pair against the f64 sums, relative to the scale of
/// the pair that the header states.
fn exactError(
    gpa: Allocator,
    case: Case,
    weight_bytes: []const u8,
    ids: []const u32,
    input: []const f32,
    out: []const f32,
) !f64 {
    const k = case.k;
    const n = case.n;
    const width = case.width();
    const values = try gpa.alloc(f32, @as(usize, n) * k);
    defer gpa.free(values);
    const exact = try gpa.alloc(f64, n);
    defer gpa.free(exact);
    const want = try gpa.alloc(f64, width);
    defer gpa.free(want);

    var err_max: f64 = 0;
    for (0..case.experts) |e| {
        var decoded = false;
        for (ids, 0..) |id, p| {
            if (id != e) continue;

            if (!decoded) {
                const expert_bytes = case.expertBytes();
                dequant(case.form(), weight_bytes[e * expert_bytes ..][0..expert_bytes], values);
                decoded = true;
            }
            const in_row = if (case.gateUp()) p / case.used else p;
            const x = input[in_row * k ..][0..k];
            for (exact, 0..) |*v, j| {
                var sum: f64 = 0;
                for (values[j * k ..][0..k], x) |w, xi| {
                    sum += @as(f64, w) * @as(f64, xi);
                }
                v.* = sum;
            }
            if (case.gateUp()) {
                for (want, 0..) |*v, c| {
                    v.* = swigluExact(exact[c], exact[n / 2 + c]);
                }
            } else {
                @memcpy(want, exact);
            }

            const scale_max = if (case.gateUp())
                maxAbs(exact[0 .. n / 2]) * maxAbs(exact[n / 2 ..])
            else
                maxAbs(want);
            for (want, out[p * width ..][0..width]) |v, g| {
                err_max = @max(err_max, @abs(@as(f64, g) - v) / scale_max);
            }
        }
    }
    return err_max;
}

/// Run one case: the outputs at D = E, E / 2, and 0 bit-equal, each row alone with the bits of
/// the step, and every pair within the tolerance of the f64 sum. Returns the largest relative
/// error, and copies the outputs of the step to `keep` when it is not null.
fn checkCase(ctx: *const Context, gpa: Allocator, case: Case, seed: u64, keep: ?[]f32) !f64 {
    std.debug.assert(case.experts % 2 == 0);
    var prng: std.Random.DefaultPrng = .init(seed);
    const r = prng.random();
    if (case.tail) {
        const segments = case.segments();
        const set_groups = limits.span_waves / segments * case.shape(case.rows).setsAt(segments);
        try testing.expect(case.n / 4 % set_groups != 0);
    }

    const weight_bytes = try gpa.alloc(u8, case.experts * case.expertBytes());
    defer gpa.free(weight_bytes);
    fillWeight(r, case.form(), case.fill, weight_bytes);

    const pairs = case.pairs();
    const input_rows = if (case.gateUp()) case.rows else pairs;
    const input = try gpa.alloc(f32, input_rows * case.k);
    defer gpa.free(input);
    for (input) |*x| {
        x.* = r.float(f32) * 2 - 1;
    }
    const ids = try gpa.alloc(u32, pairs);
    defer gpa.free(ids);
    fillIds(r, ids, case.experts, case.used);

    // A shuffled table, so a frame index differs from its expert.
    const frame_of = try gpa.alloc(u32, case.experts);
    defer gpa.free(frame_of);
    for (frame_of, 0..) |*f, e| {
        f.* = @intCast(e);
    }
    r.shuffle(u32, frame_of);

    var kernel: LinearGroup = try .init(ctx, case.quant);
    defer kernel.deinit();

    const width = case.width();
    const first = try gpa.alloc(f32, pairs * width);
    defer gpa.free(first);
    const other = try gpa.alloc(f32, first.len);
    defer gpa.free(other);
    const devs = [_]u32{ case.experts / 2, case.experts, 0 };
    for (devs, 0..) |dev, t| {
        var bed: Bed = try .init(ctx, gpa, case, weight_bytes, frame_of, dev);
        defer bed.deinit();
        try runStep(&kernel, &bed, case, gpa, ids, input, if (t == 0) first else other);
        if (t > 0) {
            expectSameBits(first, other) catch |err| {
                std.debug.print("{t}: D={d} against D={d}\n", .{ case.quant.kind, dev, devs[0] });
                return err;
            };
            continue;
        }

        // Each row alone, as a step of one row, at D = E / 2.
        const alone = try gpa.alloc(f32, case.used * width);
        defer gpa.free(alone);
        for (0..case.rows) |row| {
            const row_ids = ids[row * case.used ..][0..case.used];
            const row_input = if (case.gateUp())
                input[row * case.k ..][0..case.k]
            else
                input[row * case.used * case.k ..][0 .. case.used * case.k];
            try runStep(&kernel, &bed, case, gpa, row_ids, row_input, alone);
            const step = first[row * case.used * width ..][0 .. case.used * width];
            expectSameBits(step, alone) catch |err| {
                std.debug.print("{t}: row {d} alone\n", .{ case.quant.kind, row });
                return err;
            };
        }
    }

    if (keep) |out| {
        @memcpy(out, first);
    }
    const err = try exactError(gpa, case, weight_bytes, ids, input, first);
    const tolerance = case.quant.tolerance.relative;
    if (err > tolerance) {
        std.debug.print("{t}: rel_max={e} past {e}\n", .{ case.quant.kind, err, tolerance });
        return error.PastTolerance;
    }
    return err;
}

/// A case at the Qwen4 widths: 8 picks over 12 experts and 9 rows.
fn qwen4Case(quant: Quant, k: u32, n: u32) Case {
    return .{ .quant = quant, .k = k, .n = n, .experts = 12, .rows = 9, .used = 8 };
}

/// A prefill step at the Qwen4 widths: 8 picks over 12 experts and 24 rows, so the slots hold
/// chunks of 8 pairs and shorter chunks. Block unit quants take the pattern fill.
fn prefillCase(quant: Quant, k: u32, n: u32) Case {
    var case = qwen4Case(quant, k, n);
    case.rows = 24;
    case.fill = if (quant.stepsBlockUnits()) .patterns else .random;
    return case;
}

/// A step of one row at the Qwen4 widths: the decode step, with the pattern fill for a block unit
/// quant.
fn decodeCase(quant: Quant, k: u32, n: u32, used: u32) Case {
    return .{
        .quant = quant,
        .k = k,
        .n = n,
        .experts = 12,
        .rows = 1,
        .used = used,
        .fill = if (quant.stepsBlockUnits()) .patterns else .random,
    };
}

/// A short case with a tail of output groups in the last workgroup.
fn tailCase(quant: Quant) Case {
    return .{
        .quant = quant,
        .k = 256,
        .n = 4100,
        .experts = 10,
        .rows = 2,
        .used = 8,
        .tail = true,
    };
}

/// Fill one router row of `experts` logits with distinct CPU probabilities. A `tied` row draws
/// the logits from 5 values, so many logits are equal.
fn fillRouterRow(r: std.Random, logits: []f32, probs: []f32, scratch: []f32, tied: bool) !void {
    std.debug.assert(logits.len == probs.len);
    var tries: u32 = 0;
    while (tries < 16) : (tries += 1) {
        for (logits) |*z| {
            z.* = if (tied)
                @as(f32, @floatFromInt(r.intRangeAtMost(i32, -2, 2))) * 0.75
            else
                (r.float(f32) * 2 - 1) * 6;
        }
        if (tied) return;

        var ids: [1]u32 = undefined;
        moe.routeTopKSoftmax(logits, probs, &ids);
        @memcpy(scratch, probs);
        std.mem.sort(f32, scratch, {}, std.sort.asc(f32));
        var distinct = true;
        for (scratch[0 .. scratch.len - 1], scratch[1..]) |a, b| {
            distinct = distinct and a != b;
        }
        if (distinct) return;
    }
    return error.NoDistinctRow;
}

/// Compare the softmax top k of `rows` rows against `routeTopKSoftmax` and `routeWeights`.
/// Returns the largest error of a weight, relative to the largest weight of its row.
fn checkSoftmaxTopK(
    ctx: *const Context,
    gpa: Allocator,
    seed: u64,
    shape: kernels.MoeTopK.Shape,
    tied: bool,
) !f64 {
    var prng: std.Random.DefaultPrng = .init(seed);
    const r = prng.random();
    const stride = shape.logits_stride.?;
    const logits = try gpa.alloc(f32, shape.rows * stride);
    defer gpa.free(logits);
    const probs = try gpa.alloc(f32, shape.experts);
    defer gpa.free(probs);
    const scratch = try gpa.alloc(f32, shape.experts);
    defer gpa.free(scratch);
    for (0..shape.rows) |row| {
        const line = logits[row * stride ..][0..stride];
        try fillRouterRow(r, line[0..shape.experts], probs, scratch, tied);
        // The outputs past the experts hold large values, so a wrong row stride wins a pick.
        @memset(line[shape.experts..], 100);
    }

    const ids = try gpa.alloc(u32, shape.rows * shape.used);
    defer gpa.free(ids);
    const weights = try gpa.alloc(f32, ids.len);
    defer gpa.free(weights);
    @memset(ids, std.math.maxInt(u32));
    @memset(weights, std.math.nan(f32));

    var kernel: kernels.MoeTopK = try .initForm(ctx, .softmax);
    defer kernel.deinit();
    try kernel.runOneShot(logits, &.{}, shape, ids, weights);

    var want_ids: [limits.moe_used_max]u32 = undefined;
    var want_weights: [limits.moe_used_max]f32 = undefined;
    const tolerance = kernels.MoeTopK.Form.softmax.tolerance().relative;
    var err_max: f64 = 0;
    for (0..shape.rows) |row| {
        const want = want_ids[0..shape.used];
        moe.routeTopKSoftmax(logits[row * stride ..][0..shape.experts], probs, want);
        moe.routeWeights(probs, want, 1, want_weights[0..shape.used]);
        const got = ids[row * shape.used ..][0..shape.used];
        testing.expectEqualSlices(u32, want, got) catch |err| {
            std.debug.print("softmax top k row {d}: tied={}\n", .{ row, tied });
            return err;
        };

        var scale_max: f64 = 0;
        for (want_weights[0..shape.used]) |w| {
            scale_max = @max(scale_max, @abs(w));
        }
        for (want_weights[0..shape.used], weights[row * shape.used ..][0..shape.used]) |w, g| {
            const err = @abs(@as(f64, g) - w) / scale_max;
            err_max = @max(err_max, err);
            if (err <= tolerance) continue;

            std.debug.print("row {d}: weight {e} against {e}\n", .{ row, g, w });
            return error.PastTolerance;
        }
    }
    return err_max;
}

// -- tests ------------------------------------------------------------------

test "K-quant frames: the f64 bound, equal bits at D = E, E / 2, 0, and the bits of a row alone" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const ctx = try openContext(arena_state.allocator());
    defer ctx.deinit();

    const gpa = testing.allocator;
    const Q = Quant;
    // The Qwen4 widths: gate-up 2048 to 2 x 512, down 512 to 2048, 8 picks over 12 experts, and
    // 9 rows, so the expert of each row runs a chunk of 8 rows and a chunk of 1. Then a prefill
    // step of 24 rows for each block unit quant. Then the decode step at 8 and 3 picks: at 3
    // picks the rule gives the down 4 segments over 2 blocks, so the step runs the blob of 2 rows.
    // Then the short shapes at k = 256: n = 4100 at 8 picks gives 1 segment and leaves an output
    // tail, and 3 picks give 4 segments over 1 block. The down at n = 2052 leaves an output tail
    // at 2 segments in the one-row blob.
    const short: Case = .{
        .quant = Q.q4_k_swiglu_frames,
        .k = 256,
        .n = 64,
        .experts = 4,
        .rows = 2,
        .used = 3,
    };
    var down_tail = decodeCase(Q.q5_k_frames, 512, 2052, 8);
    down_tail.tail = true;
    const cases = [_]Case{
        qwen4Case(Q.q4_k_swiglu_frames, 2048, 1024),
        qwen4Case(Q.q5_k_swiglu_frames, 2048, 1024),
        qwen4Case(Q.q5_k_frames, 512, 2048),
        qwen4Case(Q.q6_k_frames, 512, 2048),
        prefillCase(Q.q4_k_swiglu_frames, 2048, 1024),
        prefillCase(Q.q5_k_swiglu_frames, 2048, 1024),
        prefillCase(Q.q5_k_frames, 512, 2048),
        decodeCase(Q.q4_k_swiglu_frames, 2048, 1024, 8),
        decodeCase(Q.q5_k_swiglu_frames, 2048, 1024, 8),
        decodeCase(Q.q5_k_frames, 512, 2048, 8),
        decodeCase(Q.q4_k_swiglu_frames, 2048, 1024, 3),
        decodeCase(Q.q5_k_swiglu_frames, 2048, 1024, 3),
        decodeCase(Q.q5_k_frames, 512, 2048, 3),
        tailCase(Q.q4_k_swiglu_frames),
        tailCase(Q.q5_k_swiglu_frames),
        tailCase(Q.q5_k_frames),
        tailCase(Q.q6_k_frames),
        short,
        short.with(Q.q5_k_swiglu_frames),
        short.with(Q.q5_k_frames),
        down_tail,
    };
    for (cases, 0..) |case, i| {
        const err = try checkCase(ctx, gpa, case, 0x4b00 + i, null);
        std.debug.print("kquant case {d} {t}: k={d} n={d} rows={d} segments={d} rel_max={e}\n", .{
            i,
            case.quant.kind,
            case.k,
            case.n,
            case.rows,
            case.segments(),
            err,
        });
    }
}

test "K-quant frames: each row count from 1 to rows_max + 1 keeps the bound and the bits" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const ctx = try openContext(arena_state.allocator());
    defer ctx.deinit();

    const gpa = testing.allocator;
    const quants = [_]Quant{
        Quant.q4_k_swiglu_frames,
        Quant.q5_k_swiglu_frames,
        Quant.q5_k_frames,
        Quant.q6_k_frames,
    };
    for (quants, 0..) |quant, q| {
        var worst: f64 = 0;
        var rows: u32 = 1;
        while (rows <= LinearGroup.rows_max + 1) : (rows += 1) {
            // Few experts and 3 picks, so an expert holds pairs of many rows. The 4 segments split
            // the 2 blocks, so a block unit quant runs the blob of 7 rows from 8 rows.
            const case: Case = .{
                .quant = quant,
                .k = 512,
                .n = 64,
                .experts = 4,
                .rows = rows,
                .used = 3,
            };
            worst = @max(worst, try checkCase(ctx, gpa, case, 0x4c00 + 16 * q + rows, null));
        }
        std.debug.print("kquant rows 1..{d} {t}: rel_max={e}\n", .{
            LinearGroup.rows_max + 1,
            quant.kind,
            worst,
        });
    }
}

test "K-quant frames: 1, 2, 4, and 8 output sets give equal bits" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const ctx = try openContext(arena_state.allocator());
    defer ctx.deinit();

    const gpa = testing.allocator;
    const Q = Quant;
    // The decode step at n = 1028 and 2052: 257 and 513 output groups, so each set count past 1
    // leaves a tail of sets in the last workgroup.
    const cases = [_]Case{
        decodeCase(Q.q4_k_swiglu_frames, 2048, 1028, 8),
        decodeCase(Q.q5_k_swiglu_frames, 2048, 1028, 8),
        decodeCase(Q.q5_k_frames, 512, 2052, 8),
        decodeCase(Q.q6_k_frames, 512, 2052, 8),
    };
    for (cases, 0..) |base, i| {
        const outputs = base.pairs() * base.width();
        const first = try gpa.alloc(f32, outputs);
        defer gpa.free(first);
        const other = try gpa.alloc(f32, outputs);
        defer gpa.free(other);
        var worst: f64 = 0;
        for ([_]u32{ 1, 2, 4, 8 }) |sets| {
            var case = base;
            case.sets = sets;
            const out = if (sets == 1) first else other;
            worst = @max(worst, try checkCase(ctx, gpa, case, 0x4d00 + i, out));
            if (sets == 1) continue;

            expectSameBits(first, other) catch |err| {
                std.debug.print("{t}: {d} sets against 1\n", .{ case.quant.kind, sets });
                return err;
            };
        }
        std.debug.print("kquant sets case {d} {t}: segments={d} rel_max={e}\n", .{
            i,
            base.quant.kind,
            base.segments(),
            worst,
        });
    }
}

test "MoeTopK softmax: the ids of routeTopKSoftmax, the lower id on equal logits, the weights" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const ctx = try openContext(arena_state.allocator());
    defer ctx.deinit();

    const gpa = testing.allocator;
    // The Qwen4 router: 256 experts and the shared gate as output 256, so a row holds 257
    // outputs. Then a small router with a wider stride.
    const shapes = [_]kernels.MoeTopK.Shape{
        .{ .rows = 64, .experts = 256, .used = 8, .scale = 1, .logits_stride = 257 },
        .{ .rows = 5, .experts = 7, .used = 3, .scale = 1, .logits_stride = 9 },
    };
    for (shapes, 0..) |shape, i| {
        const distinct = try checkSoftmaxTopK(ctx, gpa, 0x5f00 + i, shape, false);
        const tied = try checkSoftmaxTopK(ctx, gpa, 0x5f10 + i, shape, true);
        std.debug.print("softmax top k {d}: experts={d} distinct rel_max={e} tied rel_max={e}\n", .{
            i,
            shape.experts,
            distinct,
            tied,
        });
    }
}
