//! Role. The weight table of a Qwen4 file: each role of a layer, the layers that hold it, the dims
//! that the card requires of it, and the dtypes that the file can give it. `checkWeights` checks
//! every weight that the forward pass reads before a runner allocates. It reads no weight value.
//!
//! Roles. `Role` names each weight of a trunk layer, and `fileSuffix` gives its name in the file
//! after `blk.<l>.`. Every layer holds the two stream mixes (`hc_attn_*`, `hc_ffn_*`) and the
//! experts. A GDN layer holds the GDN weights, an attention layer holds the attention and the
//! indexer, and an engram layer adds the engram weights. The model tensors are the token table,
//! the head, the output mix, and the engram table.
//!
//! Shapes. Dims are first dim first, and 0 is an absent dim. A vector role compares as three dims
//! with the absent dims at 1, the rule of the file format. A matrix holds rank 2 and an expert
//! tensor rank 3. The engram table holds at least the entries of its heads, because the file pads
//! the table.
//!
//! Dtypes. A matrix is f32, Q8_0, Q4_K, Q5_K, Q6_K, BF16, or F16. A vector is f32, BF16, or F16. A
//! table is f32, Q8_0, IQ4_NL, BF16, or F16. The BF16 and F16 tensors widen to f32 at load
//! (`io/gguf/widen.zig`), so a vector of either is an f32 vector for the step. The engram table
//! stays a view of the file, and the lookup widens each entry that it reads.
//!
//! Other tensors. A tensor that no role names gets one debug line and no refusal, as in the other
//! families. The next-token blocks past the trunk stay unread.
//!
//! Bind. `bind` checks the table, then keeps a pointer to each tensor of each layer and a 2-D view
//! of each expert of the three expert tensors. A runner calls it after the half widen, so every
//! vector it reads is f32.

const std = @import("std");
const builtin = @import("builtin");
const dtype = @import("../../core/dtype.zig");
const limits = @import("../../core/limits.zig");
const Tensor = @import("../../core/tensor.zig").Tensor;
const loader = @import("../../io/gguf/loader.zig");
const card_qwen4 = @import("../../io/gguf/card/qwen4.zig");
const tensor_lookup = @import("../tensor_lookup.zig");
const weight_check = @import("../weight_check.zig");
const inkling_weights = @import("../inkling/weights.zig");

const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

const log = std.log.scoped(.runner);

// -- constants --------------------------------------------------------------

/// The test runner fails a test that logs an error, and a refusal test expects these lines.
const refusal_level: std.log.Level = if (builtin.is_test) .debug else .err;

/// The longest tensor name of every family.
const name_bytes_max = tensor_lookup.role_name_bytes_max;

/// The model tensors outside the layers, past the token table and the head.
pub const output_mix_norm_tensor = "output_hc_norm.weight";
pub const output_mix_down_tensor = "output_hc_down.weight";
pub const output_mix_up_tensor = "output_hc_up.weight";
pub const engram_table_tensor = "per_layer_token_embd.weight";

// -- types ------------------------------------------------------------------

pub const Error = weight_check.Error;

/// The weights of one trunk layer.
pub const Role = enum {
    hc_attn_norm,
    hc_attn_down_inject,
    hc_attn_up,
    hc_ffn_norm,
    hc_ffn_down_inject,
    hc_ffn_up,
    attn_qkv_gate,
    ssm_beta_alpha,
    ssm_conv1d,
    ssm_a,
    ssm_dt_bias,
    ssm_norm,
    ssm_out,
    attn_q,
    attn_k,
    attn_v,
    attn_output,
    attn_q_norm,
    attn_k_norm,
    indexer_q_proj,
    indexer_k_proj,
    indexer_q_norm,
    indexer_k_norm,
    ple_key,
    ple_value,
    ple_conv1d,
    ple_norm_key,
    ple_norm_query,
    ple_norm_conv,
    ffn_gate_inp,
    ffn_gate_exps,
    ffn_up_exps,
    ffn_down_exps,
    ffn_gate_inp_shexp,
    ffn_gate_shexp,
    ffn_up_shexp,
    ffn_down_shexp,

    /// The name of the role in the file after `blk.<l>.`.
    pub fn fileSuffix(self: Role) []const u8 {
        return switch (self) {
            .ssm_a => "ssm_a",
            .ssm_dt_bias => "ssm_dt.bias",
            .indexer_q_proj => "indexer.q_proj.weight",
            .indexer_k_proj => "indexer.k_proj.weight",
            .indexer_q_norm => "indexer.q_norm.weight",
            .indexer_k_norm => "indexer.k_norm.weight",
            inline else => |r| @tagName(r) ++ ".weight",
        };
    }

    /// The dtype rule of the role.
    pub fn kind(self: Role) Kind {
        return switch (self) {
            .hc_attn_norm,
            .hc_ffn_norm,
            .ssm_conv1d,
            .ssm_a,
            .ssm_dt_bias,
            .ssm_norm,
            .attn_q_norm,
            .attn_k_norm,
            .indexer_q_norm,
            .indexer_k_norm,
            .ple_conv1d,
            .ple_norm_key,
            .ple_norm_query,
            .ple_norm_conv,
            .ffn_gate_inp_shexp,
            => .vector,
            else => .matrix,
        };
    }
};

/// The dtype rule of a tensor: a matrix of a linear, an f32 vector or table that the ops read in
/// place, or a table of entries that a lookup reads.
pub const Kind = enum {
    matrix,
    vector,
    table,

    /// True when the file can give a tensor of this kind the dtype `d`. The header states the
    /// sets.
    pub fn allows(self: Kind, d: dtype.GgmlType) bool {
        return switch (self) {
            .matrix => switch (d) {
                .f32, .q8_0, .q4_k, .q5_k, .q6_k, .bf16, .f16 => true,
                else => false,
            },
            .vector => switch (d) {
                .f32, .bf16, .f16 => true,
                else => false,
            },
            .table => switch (d) {
                .f32, .q8_0, .iq4_nl, .bf16, .f16 => true,
                else => false,
            },
        };
    }
};

/// The layer kinds that hold a role.
const Holder = enum { every, gdn, attention, engram };

/// The weights of one layer, by role. Null: the layer holds no such role.
pub const LayerTensors = std.EnumArray(Role, ?*const Tensor);

/// The three expert tensors of a layer.
pub const ExpertPart = enum { gate, up, down };

/// The bound weights of a file.
pub const Weights = struct {
    embed: *const Tensor,
    head: Tensor,
    output_mix_norm: []const f32,
    output_mix_down: Tensor,
    output_mix_up: Tensor,
    /// The n-gram table. Null: the card names no engram layer.
    engram_table: ?Tensor,
    layers: []LayerTensors,
    /// The expert views of each part, `experts` per layer, at `layer * experts + e`.
    experts_of: std.EnumArray(ExpertPart, []Tensor),
    experts: u32,

    pub fn matrix(self: *const Weights, layer: u32, role: Role) Tensor {
        assert(role.kind() == .matrix);
        return self.layers[layer].get(role).?.*;
    }

    pub fn vector(self: *const Weights, layer: u32, role: Role) []const f32 {
        assert(role.kind() == .vector);
        return tensor_lookup.fp32View(self.layers[layer].get(role).?.*);
    }

    pub fn expert(self: *const Weights, layer: u32, part: ExpertPart, e: u32) Tensor {
        assert(e < self.experts);
        return self.experts_of.get(part)[@as(usize, layer) * self.experts + e];
    }
};

// -- api --------------------------------------------------------------------

/// Refuse a card of another family.
pub fn requireCard(card: *const loader.ModelCard) error{UnsupportedArchitecture}!void {
    if (card.arch == .qwen4exp and card.qwen4 != null) return;

    refuse("the card holds architecture {t}, and this table reads qwen4exp", .{card.arch});
    return error.UnsupportedArchitecture;
}

/// True when trunk layer `layer` holds `role`. The header states the rule.
pub fn holds(card: *const loader.ModelCard, role: Role, layer: u32) bool {
    const q = card.qwen4.?;
    assert(layer < card.n_layers);

    return switch (holder(role)) {
        .every => true,
        .gdn => !q.isAttention(layer),
        .attention => q.isAttention(layer),
        .engram => q.engram.layers.isSet(layer),
    };
}

/// The dims that the card requires of `role`, first dim first. A trailing 0 is an absent dim. The
/// dims are u64, because the card check bounds the products only where a runner reads them.
pub fn roleDims(card: *const loader.ModelCard, role: Role) [3]u64 {
    const q = card.qwen4.?;
    const g = card.gdn.?;
    const m = card.moe.?;
    const d: u64 = card.embedding_length;
    const state = q.streams * d;
    const key_width: u64 = g.group_count * g.state_size;
    const value_width: u64 = g.inner_size;
    const conv_width = 2 * key_width + value_width;
    const heads: u64 = card.n_heads;
    const head_dim: u64 = card.head_dim;
    const ix = q.indexer;
    const engram_width = @as(u64, q.engram.heads()) * q.engram.entry_width;
    return switch (role) {
        .hc_attn_norm, .hc_ffn_norm => .{ state, 0, 0 },
        .hc_attn_down_inject, .hc_ffn_down_inject => .{ state, q.mix_rank + q.streams, 0 },
        .hc_attn_up, .hc_ffn_up => .{ q.mix_rank, state, 0 },
        // The fused projection holds q, k, and v of the conv, then the output gate z.
        .attn_qkv_gate => .{ d, conv_width + value_width, 0 },
        .ssm_beta_alpha => .{ d, 2 * @as(u64, g.time_step_rank), 0 },
        .ssm_conv1d => .{ g.conv_kernel, conv_width, 0 },
        .ssm_a, .ssm_dt_bias => .{ g.time_step_rank, 0, 0 },
        .ssm_norm => .{ g.state_size, 0, 0 },
        .ssm_out => .{ value_width, d, 0 },
        // The q projection holds the query and its output gate for every head.
        .attn_q => .{ d, 2 * heads * head_dim, 0 },
        .attn_k, .attn_v => .{ d, @as(u64, card.n_kv_heads) * head_dim, 0 },
        .attn_output => .{ heads * head_dim, d, 0 },
        .attn_q_norm, .attn_k_norm => .{ head_dim, 0, 0 },
        .indexer_q_proj => .{ d, @as(u64, ix.heads) * ix.key_width, 0 },
        .indexer_k_proj => .{ d, @as(u64, card_qwen4.indexer_key_heads) * ix.key_width, 0 },
        .indexer_q_norm, .indexer_k_norm => .{ ix.key_width, 0, 0 },
        .ple_key => .{ engram_width, state, 0 },
        .ple_value => .{ engram_width, d, 0 },
        .ple_conv1d => .{ q.engram.conv_kernel, state, 0 },
        .ple_norm_key, .ple_norm_query, .ple_norm_conv => .{ state, 0, 0 },
        .ffn_gate_inp => .{ d, m.experts, 0 },
        .ffn_gate_exps, .ffn_up_exps => .{ d, m.expert_ffn, m.experts },
        .ffn_down_exps => .{ m.expert_ffn, d, m.experts },
        .ffn_gate_inp_shexp => .{ d, 0, 0 },
        .ffn_gate_shexp, .ffn_up_shexp => .{ d, m.shared_ffn, 0 },
        .ffn_down_shexp => .{ m.shared_ffn, d, 0 },
    };
}

/// The name of `role` in `layer` in the file.
pub fn roleName(buf: *[name_bytes_max]u8, role: Role, layer: u32) []const u8 {
    // The longest name fits `name_bytes_max`.
    return std.fmt.bufPrint(buf, "blk.{d}.{s}", .{ layer, role.fileSuffix() }) catch unreachable;
}

/// Refuse every weight that the forward pass reads and that is absent, holds another shape than
/// the card requires, or holds a dtype that the table does not allow. Log each other tensor at
/// debug.
pub fn checkWeights(card: *const loader.ModelCard, refs: []const loader.TensorRef) Error!void {
    try requireCard(card);
    assert(card.n_layers >= 1);
    assert(card.n_layers <= limits.max_layers);

    var layer: u32 = 0;
    while (layer < card.n_layers) : (layer += 1) {
        for (std.enums.values(Role)) |role| {
            if (!holds(card, role, layer)) continue;

            var buf: [name_bytes_max]u8 = undefined;
            try checkTensor(refs, roleName(&buf, role, layer), roleDims(card, role), role.kind());
        }
    }

    const q = card.qwen4.?;
    const d: u64 = card.embedding_length;
    const state = q.streams * d;
    try checkTensor(refs, loader.embed_tensor, .{ d, card.vocab_size, 0 }, .table);
    try checkTensor(refs, loader.head_tensor, .{ d, card.vocab_size, 0 }, .matrix);
    try checkTensor(refs, output_mix_norm_tensor, .{ state, 0, 0 }, .vector);
    try checkTensor(refs, output_mix_down_tensor, .{ state, q.mix_rank, 0 }, .matrix);
    try checkTensor(refs, output_mix_up_tensor, .{ q.mix_rank, state, 0 }, .matrix);
    if (q.engram.layers.count() > 0) {
        try checkEngramTable(refs, q.engram);
    }

    for (refs) |r| {
        if (!isRead(card, r.name)) {
            log.debug("tensor {s}: no role of the qwen4exp table reads it", .{r.name});
        }
    }
}

/// Check the table, then bind every role of every layer and the expert views. Every vector must be
/// f32, so the half widen runs first.
pub fn bind(
    arena: Allocator,
    card: *const loader.ModelCard,
    refs: []const loader.TensorRef,
) (Error || Allocator.Error)!Weights {
    try checkWeights(card, refs);
    const experts = card.moe.?.experts;
    const n_views = @as(usize, card.n_layers) * experts;
    var experts_of: std.EnumArray(ExpertPart, []Tensor) = undefined;
    for (std.enums.values(ExpertPart)) |part| {
        experts_of.set(part, try arena.alloc(Tensor, n_views));
    }

    const layers = try arena.alloc(LayerTensors, card.n_layers);
    for (layers, 0..) |*lt, li| {
        const layer: u32 = @intCast(li);
        lt.* = .initFill(null);
        for (std.enums.values(Role)) |role| {
            if (!holds(card, role, layer)) continue;

            var buf: [name_bytes_max]u8 = undefined;
            const t = tensor_lookup.find(refs, roleName(&buf, role, layer)).?;
            if (role.kind() == .vector) assert(t.dtype == .f32);
            lt.set(role, t);
        }

        const parts = [_]struct { ExpertPart, Role }{
            .{ .gate, .ffn_gate_exps },
            .{ .up, .ffn_up_exps },
            .{ .down, .ffn_down_exps },
        };
        for (parts) |p| {
            const t = lt.get(p[1]).?;
            const views = experts_of.get(p[0])[li * experts ..][0..experts];
            for (views, 0..) |*view, e| {
                view.* = inkling_weights.expertView(t.*, @intCast(e));
            }
        }
    }

    const q = card.qwen4.?;
    const weights: Weights = .{
        .embed = tensor_lookup.find(refs, loader.embed_tensor).?,
        .head = tensor_lookup.find(refs, loader.head_tensor).?.*,
        .output_mix_norm = tensor_lookup.fp32View(
            tensor_lookup.find(refs, output_mix_norm_tensor).?.*,
        ),
        .output_mix_down = tensor_lookup.find(refs, output_mix_down_tensor).?.*,
        .output_mix_up = tensor_lookup.find(refs, output_mix_up_tensor).?.*,
        .engram_table = if (q.engram.layers.count() > 0)
            tensor_lookup.find(refs, engram_table_tensor).?.*
        else
            null,
        .layers = layers,
        .experts_of = experts_of,
        .experts = experts,
    };
    assert(weights.head.shape[1] == card.vocab_size);
    assert(weights.output_mix_norm.len == q.streams * card.embedding_length);
    return weights;
}

// -- helpers ----------------------------------------------------------------

fn holder(role: Role) Holder {
    return switch (role) {
        .attn_qkv_gate,
        .ssm_beta_alpha,
        .ssm_conv1d,
        .ssm_a,
        .ssm_dt_bias,
        .ssm_norm,
        .ssm_out,
        => .gdn,
        .attn_q,
        .attn_k,
        .attn_v,
        .attn_output,
        .attn_q_norm,
        .attn_k_norm,
        .indexer_q_proj,
        .indexer_k_proj,
        .indexer_q_norm,
        .indexer_k_norm,
        => .attention,
        .ple_key,
        .ple_value,
        .ple_conv1d,
        .ple_norm_key,
        .ple_norm_query,
        .ple_norm_conv,
        => .engram,
        else => .every,
    };
}

/// The engram table holds one entry of `entry_width` values per row, and at least the entries of
/// its heads.
fn checkEngramTable(refs: []const loader.TensorRef, e: card_qwen4.Engram) Error!void {
    const name = engram_table_tensor;
    const t = (tensor_lookup.findRef(refs, name) orelse {
        refuse("tensor {s} is missing", .{name});
        return error.MissingTensor;
    }).tensor;
    if (t.n_dims != 2 or t.shape[0] != e.entry_width or t.shape[1] < e.tableRows()) {
        refuse("tensor {s} has shape {any}, and the card requires [{d}, {d} or more]", .{
            name, t.shape[0..t.n_dims], e.entry_width, e.tableRows(),
        });
        return error.BadTensorShape;
    }

    try checkDtype(name, t, .table);
}

fn checkTensor(refs: []const loader.TensorRef, name: []const u8, dims: [3]u64, k: Kind) Error!void {
    assert(dims[0] >= 1);

    const t = (tensor_lookup.findRef(refs, name) orelse {
        refuse("tensor {s} is missing", .{name});
        return error.MissingTensor;
    }).tensor;
    if (!sameShape(t, dims, k)) {
        const n_want: usize = if (dims[2] != 0) 3 else if (dims[1] != 0) 2 else 1;
        refuse("tensor {s} has shape {any}, and the card requires {any}", .{
            name, t.shape[0..t.n_dims], dims[0..n_want],
        });
        return error.BadTensorShape;
    }

    try checkDtype(name, t, k);
}

fn checkDtype(name: []const u8, t: Tensor, k: Kind) Error!void {
    if (k.allows(t.dtype)) return;

    refuse("tensor {s} has dtype {t}, which a {t} of this family cannot hold", .{
        name, t.dtype, k,
    });
    return error.UnsupportedWeightDtype;
}

/// The shape of `t` equals `dims`. The header states the rank rule.
fn sameShape(t: Tensor, dims: [3]u64, k: Kind) bool {
    assert(dims[0] >= 1);
    if (t.n_dims > 3) return false;

    const rank: u8 = if (dims[2] != 0) 3 else if (dims[1] != 0) 2 else 1;
    if (k != .vector and t.n_dims != rank) return false;

    for (0..3) |i| {
        const have: u64 = if (i < t.n_dims) t.shape[i] else 1;
        const want: u64 = if (dims[i] == 0) 1 else dims[i];
        if (have != want) return false;
    }

    return true;
}

/// True when a role of the table or a model tensor names `name` for this card.
fn isRead(card: *const loader.ModelCard, name: []const u8) bool {
    const model_tensors = [_][]const u8{
        loader.embed_tensor,
        loader.head_tensor,
        output_mix_norm_tensor,
        output_mix_down_tensor,
        output_mix_up_tensor,
        engram_table_tensor,
    };
    for (model_tensors) |m| {
        if (std.mem.eql(u8, name, m)) return true;
    }

    const layer = tensor_lookup.blockIndex(name) orelse return false;
    if (layer >= card.n_layers) return false;

    for (std.enums.values(Role)) |role| {
        if (!holds(card, role, layer)) continue;

        var buf: [name_bytes_max]u8 = undefined;
        if (std.mem.eql(u8, name, roleName(&buf, role, layer))) return true;
    }

    return false;
}

fn refuse(comptime format: []const u8, args: anytype) void {
    switch (refusal_level) {
        .err => log.err(format, args),
        else => log.debug(format, args),
    }
}

// -- tests ------------------------------------------------------------------

test {
    _ = @import("load_test.zig");
    _ = @import("../testing/test_gguf.zig");
}
