//! The weights of an Inkling-2 file: the check against the card, the binding, and the expert
//! views.
//!
//! Roles. `Role` names each weight of a layer. Its tag is the name in the file, so the name of
//! role r of layer l is `blk.<l>.<r>.weight`, and `exp_probs_b` ends in `.bias`. A role is
//! required, optional, or absent for a layer: the window layers hold `attn_norm`, the global
//! layers hold the three input norms and the two dynamic tap projections, every layer past 0
//! holds `attn_res_query`, and the core layers hold the loop weights.
//!
//! Check. `checkWeights` refuses a missing tensor, a shape other than the card requires, and a
//! dtype that no kernel of the build reads, before a runner allocates. An f32 vector role
//! compares as three dims with the absent dims at 1, the rule of the file format. So `[d, 1]` and
//! `[d]` are one vector shape. A matrix holds rank 2 and an expert tensor rank 3, because a
//! kernel reads the dims of the tensor. The token table and the head hold `vocab_rows` rows. The
//! dtype gate covers every matrix of the step, the expert tensors included, and logs the line of
//! `linear_dispatch`.
//!
//! Experts. An expert tensor `[in, out, experts]` holds expert e as one contiguous matrix at
//! byte `e * out * row_bytes`. `bind` builds one 2-D view of each (layer, expert, matrix) over
//! the mapped bytes, and copies nothing. The fused `gate_up` matrix keeps its gate in outputs
//! `0..ffn` and its up in outputs `ffn..2 ffn`.

const std = @import("std");
const builtin = @import("builtin");
const dtype = @import("../../core/dtype.zig");
const limits = @import("../../core/limits.zig");
const Tensor = @import("../../core/tensor.zig").Tensor;
const loader = @import("../../io/gguf/loader.zig");
const linear_dispatch = @import("../linear_dispatch.zig");
const tensor_lookup = @import("../tensor_lookup.zig");
const weight_check = @import("../weight_check.zig");
const naive_ops = @import("../../ops/naive.zig");

const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

const log = std.log.scoped(.runner);

// -- constants --------------------------------------------------------------

/// The test runner fails a test that logs an error, and a refusal test expects these lines.
const refusal_level: std.log.Level = if (builtin.is_test) .debug else .err;

/// The longest tensor name: `blk.`, a layer index, a dot, and the longest role name.
const name_bytes_max = 64;

/// The tensors outside the layers.
pub const embed_norm_tensor = "token_embd_norm.weight";
pub const output_res_query_tensor = "output_res_query.weight";

// -- types ------------------------------------------------------------------

pub const Error = weight_check.Error;

/// The weights of one layer. The tag is the name in the file.
pub const Role = enum {
    attn_q,
    attn_k,
    attn_v,
    attn_output,
    attn_gate,
    attn_rel,
    attn_sink_proj,
    attn_k_conv_proj,
    attn_v_conv_proj,
    attn_norm,
    attn_q_inp_norm,
    attn_k_inp_norm,
    attn_v_inp_norm,
    attn_q_clip,
    attn_rel_clip,
    attn_rel_bias,
    attn_k_conv,
    attn_v_conv,
    attn_post_conv,
    ffn_post_conv,
    attn_res_query,
    ffn_res_query,
    ffn_norm,
    ffn_gate_inp,
    exp_probs_b,
    ffn_gate_up_exps,
    ffn_down_exps,
    loop_msg_query,
    loop_q_ctrl_down,
    loop_q_ctrl_gain,
    loop_q_ctrl_forget,
    loop_k_ctrl_down,
    loop_k_ctrl_gain,
    loop_k_ctrl_forget,
    loop_v_ctrl_down,
    loop_v_ctrl_gain,
    loop_v_ctrl_forget,
    loop_ffn_ctrl_down,
    loop_ffn_ctrl_gain,
    loop_ffn_ctrl_forget,

    /// The suffix of the name in the file after `blk.<l>.`.
    pub fn fileSuffix(comptime self: Role) []const u8 {
        return @tagName(self) ++ if (self == .exp_probs_b) ".bias" else ".weight";
    }

    /// A matrix of the step. The others are f32 vectors and tables that the ops read in place.
    pub fn isMatrix(self: Role) bool {
        return switch (self) {
            .attn_q,
            .attn_k,
            .attn_v,
            .attn_output,
            .attn_gate,
            .attn_rel,
            .attn_sink_proj,
            .attn_k_conv_proj,
            .attn_v_conv_proj,
            .ffn_gate_inp,
            .ffn_gate_up_exps,
            .ffn_down_exps,
            .loop_q_ctrl_down,
            .loop_q_ctrl_gain,
            .loop_q_ctrl_forget,
            .loop_k_ctrl_down,
            .loop_k_ctrl_gain,
            .loop_k_ctrl_forget,
            .loop_v_ctrl_down,
            .loop_v_ctrl_gain,
            .loop_v_ctrl_forget,
            .loop_ffn_ctrl_down,
            .loop_ffn_ctrl_gain,
            .loop_ffn_ctrl_forget,
            => true,
            else => false,
        };
    }
};

/// The four loop controllers, in the order of the messages.
pub const Controller = enum(u2) { q, k, v, ffn };

/// The three matrices of one controller.
pub const ControllerPart = enum(u2) { down, gain, forget };

/// The presence of a role in one layer.
pub const Presence = enum { required, optional, absent };

/// The weights of one layer, by role. Null: the layer holds no such role.
pub const LayerTensors = std.EnumArray(Role, ?*const Tensor);

/// The bound weights of a file.
pub const Weights = struct {
    embed: *const Tensor,
    embed_norm: []const f32,
    /// The head over the first `vocab_size` outputs of `output.weight`. The rows past them pad
    /// the table, and the step computes no logit for them.
    head: Tensor,
    output_norm: []const f32,
    output_res_query: []const f32,
    layers: []LayerTensors,
    /// The expert views, `experts` per layer, at `layer * experts + e`.
    gate_up: []Tensor,
    down: []Tensor,
    experts: u32,

    pub fn matrix(self: *const Weights, layer: u32, role: Role) Tensor {
        assert(role.isMatrix());
        return self.layers[layer].get(role).?.*;
    }

    pub fn vector(self: *const Weights, layer: u32, role: Role) []const f32 {
        assert(!role.isMatrix());
        return tensor_lookup.fp32View(self.layers[layer].get(role).?.*);
    }

    /// The vector of `role`, or null when the layer holds none.
    pub fn vectorOr(self: *const Weights, layer: u32, role: Role) ?[]const f32 {
        assert(!role.isMatrix());
        const t = self.layers[layer].get(role) orelse return null;
        return tensor_lookup.fp32View(t.*);
    }

    pub fn controller(
        self: *const Weights,
        layer: u32,
        c: Controller,
        part: ControllerPart,
    ) Tensor {
        return self.matrix(layer, controllerRole(c, part));
    }

    pub fn gateUp(self: *const Weights, layer: u32, e: u32) Tensor {
        assert(e < self.experts);
        return self.gate_up[@as(usize, layer) * self.experts + e];
    }

    pub fn downOf(self: *const Weights, layer: u32, e: u32) Tensor {
        assert(e < self.experts);
        return self.down[@as(usize, layer) * self.experts + e];
    }
};

/// The dtype rule of one tensor: a matrix of the step, the token table, or an f32 vector.
const Rule = enum { matrix, embed, f32 };

// -- api --------------------------------------------------------------------

/// Refuse a card of another family.
pub fn requireCard(card: *const loader.ModelCard) error{UnsupportedArchitecture}!void {
    if (card.arch == .inkling2_loop and card.inkling != null) return;

    refuse("the card holds architecture {t}, and this runner runs inkling2_loop", .{card.arch});
    return error.UnsupportedArchitecture;
}

/// The presence of `role` in `layer`. The header states the rule.
pub fn presence(card: *const loader.ModelCard, role: Role, layer: u32) Presence {
    const k = card.inkling.?;
    const global = k.isGlobal(layer);
    const core = layer >= k.loop.start and layer < k.loop.stop;
    return switch (role) {
        .attn_norm => if (global) .absent else .required,
        .attn_q_inp_norm,
        .attn_k_inp_norm,
        .attn_v_inp_norm,
        .attn_k_conv_proj,
        .attn_v_conv_proj,
        => if (global) .required else .absent,
        .attn_res_query => if (layer > 0) .required else .absent,
        .exp_probs_b => .optional,
        .loop_msg_query,
        .loop_q_ctrl_down,
        .loop_q_ctrl_gain,
        .loop_q_ctrl_forget,
        .loop_k_ctrl_down,
        .loop_k_ctrl_gain,
        .loop_k_ctrl_forget,
        .loop_v_ctrl_down,
        .loop_v_ctrl_gain,
        .loop_v_ctrl_forget,
        .loop_ffn_ctrl_down,
        .loop_ffn_ctrl_gain,
        .loop_ffn_ctrl_forget,
        => if (core) .required else .absent,
        else => .required,
    };
}

/// The dims that the card requires of `role` in `layer`, first dim first. A trailing 0 is an
/// absent dim.
pub fn roleDims(card: *const loader.ModelCard, role: Role, layer: u32) [3]u32 {
    const k = card.inkling.?;
    const d = card.embedding_length;
    const q = card.n_heads * card.head_dim;
    const kv = card.n_kv_heads * card.head_dim;
    const heads = card.n_heads;
    const rank = k.rel_rank;
    const taps = k.conv_taps;
    const gr = k.loop.gate_rank;
    const ffn = k.moe.expert_ffn;
    const experts = k.moe.experts;
    // A window layer attends over the window, so its bias table spans the window.
    const extent = if (k.isGlobal(layer)) k.rel_extent else k.sliding_window;
    return switch (role) {
        .attn_q, .attn_gate => .{ d, q, 0 },
        .attn_k, .attn_v => .{ d, kv, 0 },
        .attn_output => .{ q, d, 0 },
        .attn_rel => .{ d, rank * heads, 0 },
        .attn_sink_proj => .{ d, heads, 0 },
        .attn_k_conv_proj, .attn_v_conv_proj => .{ d, taps * card.n_kv_heads, 0 },
        .attn_norm, .attn_q_inp_norm, .attn_k_inp_norm, .attn_v_inp_norm => .{ d, 0, 0 },
        .ffn_res_query, .ffn_norm => .{ d, 0, 0 },
        .attn_q_clip => .{ card.head_dim, heads, 0 },
        .attn_rel_clip => .{ rank, heads, 0 },
        .attn_rel_bias => .{ rank, extent, 0 },
        .attn_k_conv, .attn_v_conv => .{ taps, kv, 0 },
        .attn_post_conv, .ffn_post_conv => .{ taps, d, 0 },
        .attn_res_query => .{ d, if (k.isGlobal(layer)) 3 else 1, 0 },
        .ffn_gate_inp => .{ d, experts, 0 },
        .exp_probs_b => .{ experts, 0, 0 },
        .ffn_gate_up_exps => .{ d, 2 * ffn, experts },
        .ffn_down_exps => .{ ffn, d, experts },
        .loop_msg_query => .{ d, @typeInfo(Controller).@"enum".fields.len, 0 },
        .loop_q_ctrl_down, .loop_k_ctrl_down, .loop_v_ctrl_down, .loop_ffn_ctrl_down => .{
            2 * d, gr, 0,
        },
        .loop_q_ctrl_gain,
        .loop_q_ctrl_forget,
        .loop_k_ctrl_gain,
        .loop_k_ctrl_forget,
        .loop_v_ctrl_gain,
        .loop_v_ctrl_forget,
        .loop_ffn_ctrl_gain,
        .loop_ffn_ctrl_forget,
        => .{ gr, d, 0 },
    };
}

/// The name of `role` in `layer` in the file.
pub fn roleName(buf: *[name_bytes_max]u8, role: Role, layer: u32) []const u8 {
    switch (role) {
        inline else => |r| return std.fmt.bufPrint(buf, "blk.{d}." ++ comptime r.fileSuffix(), .{
            layer,
        }) catch unreachable, // The longest name fits `name_bytes_max`.
    }
}

/// Refuse every weight that the step reads and that is absent, holds another shape than the
/// card requires, or holds a dtype that no kernel of the build reads.
pub fn checkWeights(card: *const loader.ModelCard, refs: []const loader.TensorRef) Error!void {
    try requireCard(card);
    const k = card.inkling.?;
    assert(card.n_layers >= 1);
    assert(card.n_layers <= limits.max_layers);

    var layer: u32 = 0;
    while (layer < card.n_layers) : (layer += 1) {
        for (std.enums.values(Role)) |role| {
            const p = presence(card, role, layer);
            if (p == .absent) continue;

            var buf: [name_bytes_max]u8 = undefined;
            const name = roleName(&buf, role, layer);
            if (p == .optional and tensor_lookup.find(refs, name) == null) continue;

            const rule: Rule = if (role.isMatrix()) .matrix else .f32;
            try checkTensor(refs, name, roleDims(card, role, layer), rule);
        }
    }

    const d = card.embedding_length;
    try checkTensor(refs, loader.embed_tensor, .{ d, k.vocab_rows, 0 }, .embed);
    try checkTensor(refs, loader.head_tensor, .{ d, k.vocab_rows, 0 }, .matrix);
    try checkTensor(refs, embed_norm_tensor, .{ d, 0, 0 }, .f32);
    try checkTensor(refs, loader.output_norm_tensor, .{ d, 0, 0 }, .f32);
    try checkTensor(refs, output_res_query_tensor, .{ d, 0, 0 }, .f32);
}

/// Bind the weights that `checkWeights` passed, and build the expert views. The arena owns the
/// tables, and the views borrow the bytes of the tensors.
pub fn bind(
    arena: Allocator,
    card: *const loader.ModelCard,
    refs: []const loader.TensorRef,
) (Error || Allocator.Error)!Weights {
    try checkWeights(card, refs);
    const k = card.inkling.?;
    const experts = k.moe.experts;

    const layers = try arena.alloc(LayerTensors, card.n_layers);
    const n_views = @as(usize, card.n_layers) * experts;
    const gate_up = try arena.alloc(Tensor, n_views);
    const down = try arena.alloc(Tensor, n_views);
    for (layers, 0..) |*lt, li| {
        const layer: u32 = @intCast(li);
        lt.* = .initFill(null);
        for (std.enums.values(Role)) |role| {
            if (presence(card, role, layer) == .absent) continue;

            var buf: [name_bytes_max]u8 = undefined;
            lt.set(role, tensor_lookup.find(refs, roleName(&buf, role, layer)));
        }

        const gu = lt.get(.ffn_gate_up_exps).?;
        const dn = lt.get(.ffn_down_exps).?;
        for (0..experts) |e| {
            gate_up[li * experts + e] = expertView(gu.*, @intCast(e));
            down[li * experts + e] = expertView(dn.*, @intCast(e));
        }
    }

    const output = try tensor_lookup.findRequired(refs, loader.head_tensor);
    const weights: Weights = .{
        .embed = try tensor_lookup.findRequired(refs, loader.embed_tensor),
        .embed_norm = tensor_lookup.fp32View((try findF32(refs, embed_norm_tensor)).*),
        .head = headView(output.*, card.vocab_size),
        .output_norm = tensor_lookup.fp32View((try findF32(refs, loader.output_norm_tensor)).*),
        .output_res_query = tensor_lookup.fp32View(
            (try findF32(refs, output_res_query_tensor)).*,
        ),
        .layers = layers,
        .gate_up = gate_up,
        .down = down,
        .experts = experts,
    };
    assert(weights.head.shape[1] == card.vocab_size);
    assert(weights.embed_norm.len == card.embedding_length);
    return weights;
}

/// The matrix of expert `e` of the 3-D tensor `t`, as a 2-D view of its bytes.
pub fn expertView(t: Tensor, e: u32) Tensor {
    assert(t.n_dims == 3);
    assert(e < t.shape[2]);

    const row_bytes = dtype.bytesForNumel(t.dtype, t.shape[0]);
    const expert_bytes = row_bytes * t.shape[1];
    assert(t.data.len == expert_bytes * t.shape[2]);
    const view: Tensor = .{
        .dtype = t.dtype,
        .n_dims = 2,
        .shape = .{ t.shape[0], t.shape[1], 0, 0 },
        .byte_stride = .{ @intCast(row_bytes), @intCast(expert_bytes), 0, 0 },
        .data = t.data[e * expert_bytes ..][0..expert_bytes],
        .input_rotation = .none,
    };
    view.assertValid();
    return view;
}

/// The controller matrix of `c` and `part`.
pub fn controllerRole(c: Controller, part: ControllerPart) Role {
    const table = [4][3]Role{
        .{ .loop_q_ctrl_down, .loop_q_ctrl_gain, .loop_q_ctrl_forget },
        .{ .loop_k_ctrl_down, .loop_k_ctrl_gain, .loop_k_ctrl_forget },
        .{ .loop_v_ctrl_down, .loop_v_ctrl_gain, .loop_v_ctrl_forget },
        .{ .loop_ffn_ctrl_down, .loop_ffn_ctrl_gain, .loop_ffn_ctrl_forget },
    };
    return table[@intFromEnum(c)][@intFromEnum(part)];
}

// -- helpers ----------------------------------------------------------------

fn checkTensor(
    refs: []const loader.TensorRef,
    name: []const u8,
    dims: [3]u32,
    rule: Rule,
) Error!void {
    assert(dims[0] >= 1);

    const ref = tensor_lookup.findRef(refs, name) orelse {
        refuse("tensor {s} is missing", .{name});
        return error.MissingTensor;
    };
    const t = ref.tensor;
    if (!sameShape(t, dims, rule)) {
        const n_want: usize = if (dims[2] != 0) 3 else if (dims[1] != 0) 2 else 1;
        refuse("tensor {s} has shape {any}, and the card requires {any}", .{
            name, t.shape[0..t.n_dims], dims[0..n_want],
        });
        return error.BadTensorShape;
    }

    const readable = switch (rule) {
        .f32 => t.dtype == .f32,
        .matrix => linear_dispatch.linearHasKernel(t.dtype),
        .embed => linear_dispatch.embedHasKernel(t.dtype),
    };
    if (readable) return;

    if (rule == .f32) {
        refuse("tensor {s} has dtype {t}, and the engine reads it as f32", .{ name, t.dtype });
    } else if (naiveReads(t.dtype, rule)) {
        refuse(linear_dispatch.refusal_naive_fmt, .{ name, t.dtype });
    } else {
        refuse(linear_dispatch.refusal_fmt, .{ name, t.dtype });
    }

    return error.UnsupportedWeightDtype;
}

/// The shape of `t` equals `dims`. The header states the rank rule.
fn sameShape(t: Tensor, dims: [3]u32, rule: Rule) bool {
    assert(dims[0] >= 1);
    if (t.n_dims > 3) return false;

    const rank: u8 = if (dims[2] != 0) 3 else if (dims[1] != 0) 2 else 1;
    if (rule != .f32 and t.n_dims != rank) return false;

    for (0..3) |i| {
        const have: u32 = if (i < t.n_dims) t.shape[i] else 1;
        const want: u32 = if (dims[i] == 0) 1 else dims[i];
        if (have != want) return false;
    }

    return true;
}

/// True when the naive backend reads `d` under `rule`. The refusal line of a SIMD build then
/// names the naive backend.
fn naiveReads(d: dtype.GgmlType, rule: Rule) bool {
    return switch (d) {
        .iq2_xxs => @hasDecl(naive_ops, "linearF32Iq2XxsBatch"),
        .iq4_nl => @hasDecl(naive_ops, "linearF32Iq4NlBatch"),
        .q4_k => rule == .embed and @hasDecl(naive_ops, "dequantQ4K"),
        else => false,
    };
}

/// The model tensors that the step reads as f32 in place, which `checkWeights` passed.
fn findF32(refs: []const loader.TensorRef, name: []const u8) error{MissingTensor}!*const Tensor {
    const t = try tensor_lookup.findRequired(refs, name);
    assert(t.dtype == .f32);
    return t;
}

/// The first `outputs` outputs of the head table, as a matrix of `outputs` outputs.
fn headView(t: Tensor, outputs: u32) Tensor {
    assert(t.n_dims == 2);
    assert(outputs <= t.shape[1]);

    const row_bytes = dtype.bytesForNumel(t.dtype, t.shape[0]);
    var view = t;
    view.shape[1] = outputs;
    view.data = t.data[0 .. row_bytes * outputs];
    view.assertValid();
    return view;
}

fn refuse(comptime format: []const u8, args: anytype) void {
    switch (refusal_level) {
        .err => log.err(format, args),
        else => log.debug(format, args),
    }
}

// -- tests ------------------------------------------------------------------

test "roleName: every role of the last layer fits the name buffer" {
    var buf: [name_bytes_max]u8 = undefined;
    for (std.enums.values(Role)) |role| {
        const name = roleName(&buf, role, limits.max_layers - 1);
        try std.testing.expect(std.mem.startsWith(u8, name, "blk.63."));
    }

    try std.testing.expectEqualStrings("blk.4.exp_probs_b.bias", roleName(&buf, .exp_probs_b, 4));
    try std.testing.expectEqualStrings(
        "blk.12.ffn_gate_up_exps.weight",
        roleName(&buf, .ffn_gate_up_exps, 12),
    );
}

test "sameShape: an absent dim counts as 1 for a vector, and a matrix holds its rank" {
    var t: Tensor = undefined;
    t.n_dims = 2;
    t.shape = .{ 8, 1, 0, 0 };
    try std.testing.expect(sameShape(t, .{ 8, 0, 0 }, .f32));
    try std.testing.expect(sameShape(t, .{ 8, 1, 0 }, .f32));
    try std.testing.expect(!sameShape(t, .{ 8, 3, 0 }, .f32));
    try std.testing.expect(sameShape(t, .{ 8, 1, 0 }, .matrix));
    try std.testing.expect(!sameShape(t, .{ 8, 0, 0 }, .matrix));

    // A matrix of one output as a 1-D tensor, and an expert tensor of one expert as a 2-D tensor.
    t.n_dims = 1;
    t.shape = .{ 8, 0, 0, 0 };
    try std.testing.expect(sameShape(t, .{ 8, 1, 0 }, .f32));
    try std.testing.expect(!sameShape(t, .{ 8, 1, 0 }, .matrix));
    t.n_dims = 2;
    t.shape = .{ 8, 4, 0, 0 };
    try std.testing.expect(!sameShape(t, .{ 8, 4, 1 }, .matrix));
    try std.testing.expect(!sameShape(t, .{ 8, 4, 1 }, .embed));

    // A matrix as a 3-D tensor of one plane.
    t.n_dims = 3;
    t.shape = .{ 8, 4, 1, 0 };
    try std.testing.expect(!sameShape(t, .{ 8, 4, 0 }, .matrix));
    t.shape = .{ 8, 4, 2, 0 };
    try std.testing.expect(sameShape(t, .{ 8, 4, 2 }, .matrix));
    try std.testing.expect(!sameShape(t, .{ 8, 4, 0 }, .matrix));
}
