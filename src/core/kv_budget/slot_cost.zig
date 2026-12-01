//! What one KV slot costs: the whole-model cost model, the per-layer cost vector, and the KV
//! structure that a layer split sizes. `costModel` derives the cost from the model dimensions.
//!
//! Overflow bounds. The window is at most 2^18 (`limits.max_model_ctx`). The per-token column sums
//! to at most 2^30 and the fixed column to at most 2^32. So one slot's span stays under 2^49. The
//! slot count is at most 2^7 (`limits.max_vram_slots`), so `kv_vram` stays under 2^56.
//!
//! Own file. Both planners read these values, so a new model family adds its cost terms here
//! alone.

const std = @import("std");
const dtype = @import("../dtype.zig");
const limits = @import("../limits.zig");

// -- constants --------------------------------------------------------------

/// Ceiling on a declared per-token KV cost. It bounds the whole-model sum and
/// any one layer's entry alike. Llama-3.1-8B declares 262144 for the whole
/// model, so this sits far above any real model and keeps every product inside
/// a `u64`.
pub const max_kv_bytes_per_token: u64 = 1 << 30;

const max_fixed_state_bytes_per_layer = limits.max_fixed_state_bytes_per_layer;

pub const max_fixed_state_bytes = limits.max_fixed_state_bytes;

// -- types ------------------------------------------------------------------

/// What one KV slot costs. `costModel` derives it from the model dimensions, so
/// no call site rebuilds the arithmetic.
pub const KvCostModel = struct {
    kv_bytes_per_token: u64,
    fixed_state_bytes_per_slot: u64 = 0,
};

/// The model dimensions that size the KV, copied out of the model card. The
/// planner takes this value and not the card, so the core never imports the
/// loader.
pub const KvShape = struct {
    n_layers: u32,
    /// Elements one K row or one V row holds for one position: the KV heads
    /// times the head width.
    kv_row_elems: u32,
    /// The layer mix of a hybrid family. Null for a family whose every layer
    /// holds KV.
    recurrent: ?Recurrent = null,

    /// Layer `i` holds KV when `(i + 1) % full_attention_interval == 0`. Every
    /// other layer holds one recurrent state and one conv ring per slot.
    pub const Recurrent = struct {
        full_attention_interval: u32,
        conv_kernel: u32,
        state_size: u32,
        group_count: u32,
        time_step_rank: u32,
    };
};

/// What one layer of one slot costs. Two kinds of layer exist: an attention
/// layer adds bytes per token, and a recurrent layer holds a fixed slab whatever
/// the position. A layer of either kind states the other field as zero.
pub const LayerKvCost = struct {
    /// KV bytes one token adds to this layer. Zero on a stateless or recurrent
    /// layer.
    kv_bytes_per_token: u32 = 0,
    /// Fixed per-slot bytes this layer holds at any position, the recurrent
    /// state slab. Zero on an attention layer.
    fixed_bytes_per_slot: u32 = 0,
};

/// One entry per layer, held as a bounded array rather than a slice, so no
/// ownership crosses the planner boundary and the value stays copyable. Every
/// narrowing to `u32` happens inside `set`, behind the per-layer ceilings.
pub const KvCostVector = struct {
    n_layers: u32,
    entries: [limits.max_layers]LayerKvCost = @splat(.{}),

    /// The vector of a family that sizes every layer the same. A uniform
    /// vector states one size, and the planner still walks it by span.
    pub fn uniform(n_layers: u32, kv_bytes_per_token: u64) KvCostVector {
        std.debug.assert(n_layers >= 1);
        std.debug.assert(n_layers <= limits.max_layers);

        var self: KvCostVector = .{ .n_layers = n_layers };
        var i: u32 = 0;
        while (i < n_layers) : (i += 1) {
            self.set(i, kv_bytes_per_token, 0);
        }

        return self;
    }

    /// State one layer's size. This is the only narrowing site in the file, so
    /// a declared cost past a `u32` fails here rather than downstream.
    pub fn set(self: *KvCostVector, layer: u32, per_token: u64, fixed: u64) void {
        std.debug.assert(self.n_layers <= limits.max_layers);
        std.debug.assert(layer < self.n_layers);
        std.debug.assert(per_token <= max_kv_bytes_per_token);
        std.debug.assert(fixed <= max_fixed_state_bytes_per_layer);

        self.entries[layer] = .{
            .kv_bytes_per_token = @intCast(per_token),
            .fixed_bytes_per_slot = @intCast(fixed),
        };
    }

    /// The live prefix. The tail past `n_layers` stays zero, and no caller
    /// reads it.
    pub fn layers(self: *const KvCostVector) []const LayerKvCost {
        std.debug.assert(self.n_layers <= limits.max_layers);

        return self.entries[0..self.n_layers];
    }

    /// The whole-model cost model: the two columns summed. It is the assert
    /// gate as well as the sum, because the ceilings that bound every product
    /// a caller forms from a vector fire here.
    pub fn total(self: *const KvCostVector) KvCostModel {
        std.debug.assert(self.n_layers >= 1);
        std.debug.assert(self.n_layers <= limits.max_layers);

        var sum_kv: u64 = 0;
        var sum_fixed: u64 = 0;
        for (self.layers()) |entry| {
            // Split, so a failing entry names the column it broke.
            std.debug.assert(entry.kv_bytes_per_token <= max_kv_bytes_per_token);
            std.debug.assert(entry.fixed_bytes_per_slot <= max_fixed_state_bytes_per_layer);

            sum_kv += @as(u64, entry.kv_bytes_per_token);
            sum_fixed += @as(u64, entry.fixed_bytes_per_slot);
        }

        std.debug.assert(sum_kv <= max_kv_bytes_per_token);
        std.debug.assert(sum_fixed <= max_fixed_state_bytes);
        return .{ .kv_bytes_per_token = sum_kv, .fixed_state_bytes_per_slot = sum_fixed };
    }
};

/// The resolved KV structure a layer split sizes, plus the bytes of each layer.
/// A family states one entry per layer, and a family that sizes every layer
/// the same states a uniform vector, so a split by layer count is exact by
/// summation and needs no rounding.
pub const KvStructure = struct {
    n_slots: u32,
    window: u32,
    costs: KvCostVector,
};

// -- api --------------------------------------------------------------------

/// What one KV slot costs, from the model dimensions, before any runner exists. A uniform family
/// stores one K row and one V row per layer per token. A hybrid family stores them on its
/// full-attention layers alone. Its recurrent state stays f32 under any KV dtype.
pub fn costModel(shape: KvShape, kv_dtype: dtype.KvDtype) KvCostModel {
    std.debug.assert(shape.n_layers >= 1);
    std.debug.assert(shape.n_layers <= limits.max_layers);
    std.debug.assert(shape.kv_row_elems >= 1);

    const row_pair: u64 = 2 * kv_dtype.rowBytes(shape.kv_row_elems);
    const cost: KvCostModel = if (shape.recurrent) |r| blk: {
        std.debug.assert(r.full_attention_interval >= 1);
        std.debug.assert(r.conv_kernel >= 1);

        // Layer `i` holds KV when `i + 1` is a multiple of the interval, so the
        // stack holds the floor quotient of such layers.
        const n_full: u64 = shape.n_layers / r.full_attention_interval;
        const n_recurrent: u64 = shape.n_layers - n_full;
        const key_dim: u64 = @as(u64, r.group_count) * r.state_size;
        const value_dim: u64 = @as(u64, r.time_step_rank) * r.state_size;
        const state_elems: u64 = @as(u64, r.time_step_rank) * r.state_size * r.state_size;
        const conv_elems: u64 = @as(u64, r.conv_kernel - 1) * (2 * key_dim + value_dim);
        break :blk .{
            .kv_bytes_per_token = n_full * row_pair,
            .fixed_state_bytes_per_slot = n_recurrent * (state_elems + conv_elems) * @sizeOf(f32),
        };
    } else .{ .kv_bytes_per_token = @as(u64, shape.n_layers) * row_pair };

    std.debug.assert(cost.kv_bytes_per_token <= max_kv_bytes_per_token);
    std.debug.assert(cost.fixed_state_bytes_per_slot <= max_fixed_state_bytes);
    if (shape.recurrent == null) std.debug.assert(cost.fixed_state_bytes_per_slot == 0);

    return cost;
}

/// Bytes one slot holds over the layer span `[from..to)`: the window bytes of every token
/// position, plus the fixed state. The GPU layer form is the blob half that one swap moves, and
/// `HybridRunner.blobSpanBytes` is this span at `n_rows` in the place of the window.
pub fn slotSpanBytes(kv: KvStructure, from: u32, to: u32) u64 {
    std.debug.assert(from <= to);
    std.debug.assert(to <= kv.costs.n_layers);

    var span: u64 = 0;
    for (kv.costs.entries[from..to]) |entry| {
        span += @as(u64, kv.window) * @as(u64, entry.kv_bytes_per_token) +
            @as(u64, entry.fixed_bytes_per_slot);
    }

    return span;
}

pub fn perSlotBytes(cost: KvCostModel, window: u32) u64 {
    return @as(u64, window) * cost.kv_bytes_per_token + cost.fixed_state_bytes_per_slot;
}

// -- tests ------------------------------------------------------------------

const test_anchors = @import("test_anchors.zig");
const llama_8b_cost = test_anchors.llama_8b_cost;
const qwen2bCosts = test_anchors.qwen2bCosts;

test "KvCostVector: the column sums are the whole-model cost model" {
    // Llama-3.1-8B: 32 layers at 8192 bytes a token each, and no fixed state.
    const llama = KvCostVector.uniform(32, 8_192);
    try std.testing.expectEqual(llama_8b_cost, llama.total());
    try std.testing.expectEqual(@as(usize, 32), llama.layers().len);
    // The tail past the live prefix stays zero, so a stale entry cannot enter a
    // sum through a later `n_layers`.
    for (llama.entries[llama.n_layers..]) |entry| {
        try std.testing.expectEqual(@as(u32, 0), entry.kv_bytes_per_token);
        try std.testing.expectEqual(@as(u32, 0), entry.fixed_bytes_per_slot);
    }

    // The two-kind stack sums each column over its own layers: 6 attention
    // layers hold the tokens, and 18 recurrent layers hold the slabs.
    const qwen = qwen2bCosts();
    const whole = qwen.total();
    try std.testing.expectEqual(@as(u64, 6 * 4_096), whole.kv_bytes_per_token);
    try std.testing.expectEqual(@as(u64, 18 * 1_122_304), whole.fixed_state_bytes_per_slot);
    try std.testing.expectEqual(@as(usize, 24), qwen.layers().len);

    // A uniform vector of zero size is a legal statement, and it sums to zero.
    const empty = KvCostVector.uniform(limits.max_layers, 0);
    try std.testing.expectEqual(@as(u64, 0), empty.total().kv_bytes_per_token);
    try std.testing.expectEqual(@as(u64, 0), empty.total().fixed_state_bytes_per_slot);
}
