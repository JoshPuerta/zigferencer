//! Role. The rotation plan of a fused runner. A folded weight reads its input in the rotated basis
//! of the file, and on the device the op that writes the input rotates it. The plan names, for
//! each layer, the ops that rotate their output and the weights that read a rotated input. It is
//! also the load gate of the rotation: it refuses a card that the rotating kernels cannot take,
//! before the first allocation.
//!
//! Producers. Five layer ops can rotate their output. A norm writes `x_norm`, which folded and
//! unfolded weights can both read, so its rotated rows go to a second buffer. The SwiGLU, the
//! attention gate, and the GDN rotate their output where it sits, so every reader of that output
//! must be folded. The GDN writes its value heads in the grouped order when the mark asks for it.
//!
//! Refusals. The gate refuses a block other than `limits.hadamard_block`, a sign width that is
//! not a multiple of the block, a head regroup that is not the GDN head shape, a folded weight
//! whose input no rotating op writes or whose input width has no sign vector, an output that a
//! folded and an unfolded weight both read where the rotation is in place, GDN layers that
//! disagree on the head order, and a hybrid placement.
//!
//! Comptime. `planRange` takes the decoder layer file, whose `forward` it runs through a private
//! kernel set. That kernel set records which op wrote each activation last.
//!
//! This file touches no device, so a CPU test proves each refusal with an in-memory card.

const std = @import("std");
const builtin = @import("builtin");
const limits = @import("../../core/limits.zig");
const loader = @import("../../io/gguf/loader.zig");
const naive = @import("../../ops/naive.zig");
const layer_kernels = @import("../layer_kernels.zig");
const InputRotation = @import("../../core/tensor.zig").InputRotation;

const Activation = layer_kernels.Activation;
const LayerOp = layer_kernels.LayerOp;
const Projection = layer_kernels.Projection;
const Weight = layer_kernels.Weight;
const assert = std.debug.assert;

const log = std.log.scoped(.runner);

// -- constants --------------------------------------------------------------

/// The test runner fails a test that logs an error, and a refusal test expects these lines.
const refusal_level: std.log.Level = if (builtin.is_test) .debug else .err;

/// How a boot puts every layer of a model on the CPU. Each refusal that sends a model there
/// states it in these words.
pub const cpu_advice = "--gpu-layers 0, or a CPU build";

const cpu_hint = ". Put every layer on the CPU: " ++ cpu_advice;

// -- types ------------------------------------------------------------------

pub const Error = error{HadamardRotationUnsupported};

/// The rotation mark of each weight of one layer, keyed by role. A role that the layer lacks
/// holds `.none`.
pub const Marks = std.EnumArray(Weight, InputRotation);

/// The rotations of one layer.
pub const LayerRotations = struct {
    /// The rotation that each op applies to its output. `.none`: no folded weight reads it.
    producers: std.EnumArray(LayerOp, InputRotation) = .initFill(.none),
    /// The weights that read a rotated input.
    folded: std.EnumSet(Weight) = .initEmpty(),
    /// True for a layer that runs the GDN.
    has_gdn: bool = false,

    pub fn of(self: *const LayerRotations, op: LayerOp) InputRotation {
        return self.producers.get(op);
    }
};

/// What the plan states about the whole range.
pub const RangePlan = struct {
    /// True when any layer or the head rotates.
    rotates: bool,
    /// True when the GDN layers write their value heads in the grouped order.
    gdn_grouped: bool,
};

/// How a rotating op holds its rotated rows.
const Form = enum {
    /// The rows go to a second buffer, so an unfolded weight still reads the plain rows.
    copy,
    /// The rows change where they sit.
    in_place,
};

/// The kernel set of the plan. It computes nothing: it tracks the last writer and the readers of
/// each activation through one layer, and it fills the rotations of the layer.
const PlanKernels = struct {
    card: *const loader.ModelCard,
    marks: *const Marks,
    /// The elements of each activation in one step row.
    widths: *const std.EnumArray(Activation, u32),
    out: LayerRotations = .{},
    /// The op that wrote each activation last. Null: no op of the layer wrote it yet.
    writer: std.EnumArray(Activation, ?LayerOp) = .initFill(null),
    /// Whether a folded or an unfolded reader read each activation since its last write.
    read_folded: std.EnumSet(Activation) = .initEmpty(),
    read_plain: std.EnumSet(Activation) = .initEmpty(),
    failed: bool = false,

    pub fn norm(self: *PlanKernels, layer: u32, op: LayerOp, weight: Weight) void {
        _ = layer;
        _ = weight;
        self.readPlain(&.{.x});
        self.write(op, &.{.x_norm});
    }

    pub fn project(
        self: *PlanKernels,
        layer: u32,
        op: LayerOp,
        in: Activation,
        outs: []const Projection,
    ) void {
        assert(outs.len >= 1);
        assert(outs.len <= layer_kernels.projections_max);

        for (outs) |p| {
            const mark = self.marks.get(p.weight);
            if (mark == .none) {
                self.readPlain(&.{in});
            } else {
                self.readFolded(layer, p.weight, in, mark);
            }
        }

        for (outs) |p| {
            self.write(op, &.{p.out});
        }
    }

    pub fn qkNorm(self: *PlanKernels, layer: u32) void {
        _ = layer;
        self.readPlain(&.{ .q_gate, .k });
        self.write(.qk_norm, &.{ .q, .gate, .k });
    }

    pub fn rope(self: *PlanKernels, layer: u32, style: naive.RopeStyle) void {
        _ = layer;
        _ = style;
        self.readPlain(&.{ .q, .k });
        self.write(.rope, &.{ .q, .k });
    }

    pub fn kvCommit(self: *PlanKernels, layer: u32) void {
        _ = layer;
        self.readPlain(&.{ .k, .v });
    }

    pub fn attention(self: *PlanKernels, layer: u32) void {
        _ = layer;
        self.readPlain(&.{.q});
        self.write(.attention, &.{.attn_out});
    }

    pub fn gate(self: *PlanKernels, layer: u32) void {
        _ = layer;
        self.readPlain(&.{ .gate, .attn_out });
        self.write(.attn_gate, &.{.attn_out});
    }

    pub fn residual(self: *PlanKernels, layer: u32, op: LayerOp, src: Activation) void {
        _ = layer;
        self.readPlain(&.{ src, .x });
        self.write(op, &.{.x});
    }

    pub fn swiglu(self: *PlanKernels, layer: u32) void {
        _ = layer;
        self.readPlain(&.{ .ffn_gate, .ffn_up });
        self.write(.swiglu, &.{.ffn_gate});
    }

    pub fn gdn(self: *PlanKernels, layer: u32) void {
        _ = layer;
        self.out.has_gdn = true;
        self.readPlain(&.{ .qkv, .z, .alpha, .beta });
        self.write(.gdn, &.{.mix_o});
    }

    fn write(self: *PlanKernels, op: LayerOp, acts: []const Activation) void {
        for (acts) |act| {
            self.writer.set(act, op);
            self.read_folded.remove(act);
            self.read_plain.remove(act);
        }
    }

    fn readPlain(self: *PlanKernels, acts: []const Activation) void {
        for (acts) |act| {
            self.read_plain.insert(act);
            self.checkReaders(act);
        }
    }

    /// Give the writer of `in` the rotation `mark` of the folded weight `weight`.
    fn readFolded(
        self: *PlanKernels,
        layer: u32,
        weight: Weight,
        in: Activation,
        mark: InputRotation,
    ) void {
        assert(mark != .none);

        const op = self.writer.get(in) orelse {
            const fmt = "The folded {t} of layer {d} reads {t}, which no op of the layer writes";
            self.fail(fmt, .{ weight, layer, in });
            return;
        };
        if (form(op) == null) {
            const fmt = "The folded {t} of layer {d} reads the output of {t}, and no kernel " ++
                "rotates that output";
            self.fail(fmt, .{ weight, layer, op });
            return;
        }

        if (mark == .hadamard_after_head_regroup and op != .gdn) {
            const fmt = "The folded {t} of layer {d} asks for the GDN head regroup on the " ++
                "output of {t}";
            self.fail(fmt, .{ weight, layer, op });
            return;
        }

        // The rotation pass reads the sign vector of the row width of `in`.
        const width = self.widths.get(in);
        if (!hasSigns(self.card, width)) {
            const fmt = "The folded {t} of layer {d} reads {d} values, and the model holds no " ++
                "sign vector of that width";
            self.fail(fmt, .{ weight, layer, width });
            return;
        }

        const held = self.out.producers.getPtr(op);
        if (held.* != .none and held.* != mark) {
            const fmt = "The folded weights of layer {d} ask for two rotations of the output " ++
                "of {t}";
            self.fail(fmt, .{ layer, op });
            return;
        }

        held.* = mark;
        self.out.folded.insert(weight);
        self.read_folded.insert(in);
        self.checkReaders(in);
    }

    /// An output that rotates in place holds no plain rows for an unfolded reader.
    fn checkReaders(self: *PlanKernels, act: Activation) void {
        if (!self.read_folded.contains(act) or !self.read_plain.contains(act)) return;

        const op = self.writer.get(act).?;
        if (form(op).? == .copy) return;

        const fmt = "A folded and an unfolded weight both read the output of {t}, which " ++
            "rotates in place";
        self.fail(fmt, .{op});
    }

    fn fail(self: *PlanKernels, comptime fmt: []const u8, args: anytype) void {
        if (!self.failed) {
            refuse(fmt, args);
        }

        self.failed = true;
    }
};

// -- api --------------------------------------------------------------------

/// Plan the rotations of the model layers `[first, first + marks.len)` into `out`, and refuse a
/// rotation that the fused kernels cannot apply. `marks` holds the marks of each layer of the
/// range, and `head` is the mark of the lm_head. A card without a rotation plans none.
pub fn planRange(
    comptime Family: type,
    card: *const loader.ModelCard,
    first: u32,
    marks: []const Marks,
    head: InputRotation,
    out: []LayerRotations,
) Error!RangePlan {
    assert(marks.len == out.len);
    assert(first + marks.len == card.n_layers);

    @memset(out, .{});
    try requireCard(card, first);
    if (head == .hadamard_after_head_regroup) {
        refuse("The folded lm_head asks for the GDN head regroup", .{});
        return error.HadamardRotationUnsupported;
    }

    var widths: std.EnumArray(Activation, u32) = undefined;
    for (std.enums.values(Activation)) |act| {
        widths.set(act, Family.activationWidth(card, act));
    }

    // Plan each layer, and hold the GDN layers to one head order.
    var rotates = head != .none;
    var gdn_mark: ?InputRotation = null;
    for (marks, out, 0..) |*layer_marks, *rotations, r| {
        const layer = first + @as(u32, @intCast(r));
        var kernels: PlanKernels = .{ .card = card, .marks = layer_marks, .widths = &widths };
        Family.forward(PlanKernels, &kernels, layer);
        if (kernels.failed) return error.HadamardRotationUnsupported;

        rotations.* = kernels.out;
        rotates = rotates or rotations.folded.count() > 0;
        if (!rotations.has_gdn) continue;

        const mark = rotations.of(.gdn);
        const grouped = mark == .hadamard_after_head_regroup;
        if (gdn_mark) |held| {
            if ((held == .hadamard_after_head_regroup) != grouped) {
                refuse("The GDN layers disagree on the head order of their folded output", .{});
                return error.HadamardRotationUnsupported;
            }
        }

        gdn_mark = mark;
    }

    // The loader marks a weight only on a card with a rotation.
    if (card.hadamard_rotation == null) assert(!rotates);

    return .{
        .rotates = rotates,
        .gdn_grouped = gdn_mark == .hadamard_after_head_regroup,
    };
}

// -- helpers ----------------------------------------------------------------

/// True when the card holds a sign vector for rows of `width` values.
fn hasSigns(card: *const loader.ModelCard, width: u32) bool {
    const rot = card.hadamard_rotation orelse return false;
    return rot.signOffset(width) != null;
}

/// How `op` holds its rotated rows, or null for an op that no kernel rotates.
fn form(op: LayerOp) ?Form {
    return switch (op) {
        .attn_norm, .ffn_norm => .copy,
        .swiglu, .attn_gate, .gdn => .in_place,
        else => null,
    };
}

/// Refuse a rotation whose block, sign widths, or head regroup the rotating kernels cannot take,
/// and a rotation on a hybrid placement, whose host layers and device layers share no rotation.
fn requireCard(card: *const loader.ModelCard, first: u32) Error!void {
    const rot = card.hadamard_rotation orelse return;
    const block = limits.hadamard_block;
    if (first > 0) {
        // The placement refuses this split first, with the flags. This line serves a caller
        // that builds the runner of a split with no placement.
        refuseText("The model rotates the input of its folded matrices, and the GPU layers of " ++
            "a hybrid placement apply no rotation. Put every layer on the GPU: drop " ++
            "--gpu-layers. Or put every layer on the CPU: " ++ cpu_advice, .{});
        return error.HadamardRotationUnsupported;
    }

    if (rot.block != block) {
        const fmt = "The model rotates in blocks of {d}, and the GPU kernels take blocks of {d}";
        refuse(fmt, .{ rot.block, block });
        return error.HadamardRotationUnsupported;
    }

    for (rot.sign_widths) |width| {
        const block_i32: i32 = block;
        if (width >= block_i32 and @rem(width, block_i32) == 0) continue;

        const fmt = "The model holds a sign vector of {d} values, which is not a multiple of {d}";
        refuse(fmt, .{ width, block });
        return error.HadamardRotationUnsupported;
    }

    // The embedding of a token and the input of a folded lm_head take the sign vector of the
    // hidden width.
    if (rot.signOffset(card.embedding_length) == null) {
        const fmt = "The model holds no sign vector of {d} values, the width of its hidden vector";
        refuse(fmt, .{card.embedding_length});
        return error.HadamardRotationUnsupported;
    }

    const regroup = rot.head_regroup orelse return;
    const g = card.gdn orelse {
        refuse("The model regroups GDN heads, and its architecture has no GDN layer", .{});
        return error.HadamardRotationUnsupported;
    };
    const shaped = g.group_count >= 1 and regroup.head_dim == g.state_size and
        regroup.key_heads == g.group_count and
        regroup.key_heads * regroup.repeat == g.time_step_rank;
    if (!shaped) {
        const fmt = "The model regroups {d} key heads of {d} value heads each, {d} wide, and " ++
            "its GDN holds {d} key heads and {d} value heads, {d} wide";
        refuse(fmt, .{
            regroup.key_heads, regroup.repeat,   regroup.head_dim,
            g.group_count,     g.time_step_rank, g.state_size,
        });
        return error.HadamardRotationUnsupported;
    }
}

/// Refuse a rotation that no placement on the device can apply.
fn refuse(comptime fmt: []const u8, args: anytype) void {
    refuseText(fmt ++ cpu_hint, args);
}

fn refuseText(comptime fmt: []const u8, args: anytype) void {
    switch (refusal_level) {
        .err => log.err(fmt, args),
        else => log.debug(fmt, args),
    }
}

// -- tests ------------------------------------------------------------------

const testing = std.testing;
const qwen_layer = @import("../qwen_layer.zig");
const llama_layer = @import("../llama_layer.zig");
const test_fakes = @import("../testing/test_fakes.zig");

const refused = error.HadamardRotationUnsupported;

/// The 2B anchor card with the rotation of a folded file: one sign vector for each input width,
/// and the head regroup of its GDN shape.
fn rotatedCard() loader.ModelCard {
    const widths = struct {
        const values = [_]i32{ 2048, 8192, 4096 };
    };
    var card = test_fakes.testCard(.qwen35);
    const g = card.gdn.?;
    card.hadamard_rotation = .{
        .block = limits.hadamard_block,
        .sign_widths = &widths.values,
        .sign_values = &.{},
        .weight_names = &.{},
        .head_regroup = .{
            .head_dim = g.state_size,
            .key_heads = g.group_count,
            .repeat = g.time_step_rank / g.group_count,
        },
    };
    return card;
}

/// The marks of the model layer `layer` as a folded file states them: every matrix but the two
/// GDN gate projections, with the head regroup on `ssm_out`.
fn foldedMarks(card: *const loader.ModelCard, layer: u32) Marks {
    var marks: Marks = .initFill(.none);
    for (qwen_layer.layerWeights(card, layer)) |role| {
        if (!role.isMatrix() or role == .ssm_alpha or role == .ssm_beta) continue;

        marks.set(role, if (role == .ssm_out) .hadamard_after_head_regroup else .hadamard);
    }

    return marks;
}

const TestRange = struct {
    card: loader.ModelCard,
    marks: [limits.max_layers]Marks = undefined,
    out: [limits.max_layers]LayerRotations = undefined,
    head: InputRotation = .hadamard,

    fn init(card: loader.ModelCard) TestRange {
        var range: TestRange = .{ .card = card };
        for (0..card.n_layers) |layer| {
            range.marks[layer] = foldedMarks(&range.card, @intCast(layer));
        }

        return range;
    }

    fn plan(self: *TestRange, first: u32) Error!RangePlan {
        const n = self.card.n_layers;
        const marks = self.marks[first..n];
        return planRange(qwen_layer, &self.card, first, marks, self.head, self.out[first..n]);
    }
};

test "planRange: a folded Qwen file rotates the five producers of its layers" {
    var range: TestRange = .init(rotatedCard());
    const plan = try range.plan(0);
    try testing.expect(plan.rotates);
    try testing.expect(plan.gdn_grouped);

    // Layer 0 is a GDN layer, and layer 3 is a full-attention layer.
    const gdn_layer = &range.out[0];
    try testing.expect(gdn_layer.has_gdn);
    try testing.expectEqual(InputRotation.hadamard, gdn_layer.of(.attn_norm));
    try testing.expectEqual(InputRotation.hadamard, gdn_layer.of(.ffn_norm));
    try testing.expectEqual(InputRotation.hadamard, gdn_layer.of(.swiglu));
    try testing.expectEqual(InputRotation.hadamard_after_head_regroup, gdn_layer.of(.gdn));
    try testing.expectEqual(InputRotation.none, gdn_layer.of(.attn_gate));
    try testing.expect(gdn_layer.folded.contains(.ssm_qkv));
    try testing.expect(gdn_layer.folded.contains(.ssm_out));
    try testing.expect(!gdn_layer.folded.contains(.ssm_alpha));
    try testing.expect(!gdn_layer.folded.contains(.ssm_beta));

    const full_layer = &range.out[3];
    try testing.expect(!full_layer.has_gdn);
    try testing.expectEqual(InputRotation.hadamard, full_layer.of(.attn_norm));
    try testing.expectEqual(InputRotation.hadamard, full_layer.of(.attn_gate));
    try testing.expectEqual(InputRotation.hadamard, full_layer.of(.swiglu));
    try testing.expectEqual(InputRotation.none, full_layer.of(.gdn));
    try testing.expectEqual(@as(usize, 7), full_layer.folded.count());

    // Only the five rotating ops hold a rotation.
    for (range.out[0..range.card.n_layers]) |*rotations| {
        for (std.enums.values(LayerOp)) |op| {
            if (form(op) == null) {
                try testing.expectEqual(InputRotation.none, rotations.of(op));
            }
        }
    }
}

test "planRange: a card without a rotation plans none, and a tiled GDN output stays tiled" {
    var plain: TestRange = .init(test_fakes.testCard(.qwen35));
    plain.marks = @splat(.initFill(.none));
    plain.head = .none;
    const none = try plain.plan(0);
    try testing.expect(!none.rotates);
    try testing.expect(!none.gdn_grouped);
    try testing.expectEqual(@as(usize, 0), plain.out[0].folded.count());

    // A file that folds `ssm_out` in the tiled order rotates the GDN output with no regroup.
    var tiled_card = rotatedCard();
    tiled_card.hadamard_rotation.?.head_regroup = null;
    var tiled: TestRange = .init(tiled_card);
    for (tiled.marks[0..tiled.card.n_layers]) |*marks| {
        if (marks.get(.ssm_out) != .none) {
            marks.set(.ssm_out, .hadamard);
        }
    }

    const plan = try tiled.plan(0);
    try testing.expect(plan.rotates);
    try testing.expect(!plan.gdn_grouped);
    try testing.expectEqual(InputRotation.hadamard, tiled.out[0].of(.gdn));
}

test "planRange: a card that the rotating kernels cannot take refuses" {
    const E = struct {
        fn block(c: *loader.ModelCard) void {
            c.hadamard_rotation.?.block = 512;
        }
        fn signWidth(c: *loader.ModelCard) void {
            const widths = struct {
                const values = [_]i32{ 2048, 8192, 4096, 1536 };
            };
            c.hadamard_rotation.?.sign_widths = &widths.values;
        }
        fn regroupShape(c: *loader.ModelCard) void {
            c.hadamard_rotation.?.head_regroup.?.repeat += 1;
        }
        // No sign vector has the width of the FFN, which the folded `ffn_down` reads.
        fn noFfnSigns(c: *loader.ModelCard) void {
            const widths = struct {
                const values = [_]i32{ 2048, 4096 };
            };
            c.hadamard_rotation.?.sign_widths = &widths.values;
        }
        // No sign vector has the width of the hidden vector, which the embedding of a token needs.
        fn noHiddenSigns(c: *loader.ModelCard) void {
            const widths = struct {
                const values = [_]i32{ 8192, 4096 };
            };
            c.hadamard_rotation.?.sign_widths = &widths.values;
        }
    };
    const edits = [_]*const fn (*loader.ModelCard) void{
        &E.block,
        &E.signWidth,
        &E.regroupShape,
        &E.noFfnSigns,
        &E.noHiddenSigns,
    };
    for (edits) |edit| {
        var card = rotatedCard();
        edit(&card);
        var range: TestRange = .init(card);
        try testing.expectError(refused, range.plan(0));
    }

    // A hybrid placement refuses the rotation, and it takes the same card without one.
    var hybrid: TestRange = .init(rotatedCard());
    try testing.expectError(refused, hybrid.plan(4));
    var plain: TestRange = .init(test_fakes.testCard(.qwen35));
    plain.marks = @splat(.initFill(.none));
    plain.head = .none;
    _ = try plain.plan(4);
}

test "planRange: marks that no rotating producer serves refuse" {
    const E = struct {
        fn regroupOnNorm(r: *TestRange) void {
            r.marks[0].set(.ssm_z, .hadamard_after_head_regroup);
        }
        fn mixedGdnOrder(r: *TestRange) void {
            r.marks[1].set(.ssm_out, .hadamard);
        }
        fn regroupOnHead(r: *TestRange) void {
            r.head = .hadamard_after_head_regroup;
        }
    };
    const edits = [_]*const fn (*TestRange) void{
        &E.regroupOnNorm,
        &E.mixedGdnOrder,
        &E.regroupOnHead,
    };
    for (edits) |edit| {
        var range: TestRange = .init(rotatedCard());
        edit(&range);
        try testing.expectError(refused, range.plan(0));
    }

    // An unfolded `ssm_out` beside folded ones leaves one GDN layer in the tiled order.
    var unfolded: TestRange = .init(rotatedCard());
    unfolded.marks[1].set(.ssm_out, .none);
    try testing.expectError(refused, unfolded.plan(0));
}

test "planRange: a Llama attention output has no rotating producer" {
    // The Llama forward projects the attention output with no gate between, so a folded `attn_o`
    // reads an output that no kernel rotates.
    var card = test_fakes.testCard(.llama);
    const widths = struct {
        const values = [_]i32{4096};
    };
    card.hadamard_rotation = .{
        .block = limits.hadamard_block,
        .sign_widths = &widths.values,
        .sign_values = &.{},
        .weight_names = &.{},
        .head_regroup = null,
    };
    var marks: [limits.max_layers]Marks = @splat(.initFill(.none));
    var out: [limits.max_layers]LayerRotations = undefined;
    const n = card.n_layers;

    // The projections that read `x_norm` plan through the norms.
    marks[0].set(.attn_q, .hadamard);
    marks[0].set(.ffn_gate, .hadamard);
    const plan = try planRange(llama_layer, &card, 0, marks[0..n], .none, out[0..n]);
    try testing.expect(plan.rotates);
    try testing.expectEqual(InputRotation.hadamard, out[0].of(.attn_norm));
    try testing.expectEqual(InputRotation.hadamard, out[0].of(.ffn_norm));

    marks[0].set(.attn_o, .hadamard);
    const with_attn_o = planRange(llama_layer, &card, 0, marks[0..n], .none, out[0..n]);
    try testing.expectError(refused, with_attn_o);
}
