//! The KV size of a model card, one entry per layer. The layer split planner cuts this vector at
//! the split, and the RAM plan sizes every serve placement from it. It reads the card alone and
//! touches no device. A CPU build sizes the same figures as a fused-GPU build. Every caller reads
//! the size here, so no runner states a second size.
//!
//! Layer kinds. A Llama layer holds the same KV and no recurrent state. A Qwen3.5 full-attention
//! layer holds KV rows a token. A GDN layer holds one recurrent state and one conv ring a slot,
//! which stay f32 under any KV dtype. One product over the layer count cannot size this mix.

const std = @import("std");
const dtype = @import("../core/dtype.zig");
const kv_budget = @import("../core/kv_budget.zig");
const limits = @import("../core/limits.zig");
const loader = @import("../io/gguf/loader.zig");
const layer_kernels = @import("layer_kernels.zig");
const llama_layer = @import("llama_layer.zig");
const qwen_layer = @import("qwen_layer.zig");

// -- api --------------------------------------------------------------------

/// The per-layer size of the model the card states: Qwen3.5 with GDN layers, else Llama.
pub fn costVector(card: loader.ModelCard, kv_dtype: dtype.KvDtype) kv_budget.KvCostVector {
    return if (card.gdn != null) qwenCostVector(
        card,
        kv_dtype,
    ) else llamaCostVector(card, kv_dtype);
}

/// The Llama vector is uniform, and its fixed column is zero.
pub fn llamaCostVector(card: loader.ModelCard, kv_dtype: dtype.KvDtype) kv_budget.KvCostVector {
    std.debug.assert(card.gdn == null);

    const vector = kv_budget.KvCostVector.uniform(
        card.n_layers,
        @as(u64, 2) * kv_dtype.rowBytes(card.n_kv_heads * card.head_dim),
    );
    validate(vector, card, kv_dtype);
    return vector;
}

/// The Qwen3.5 vector: KV bytes on full-attention layers, fixed state bytes on GDN layers.
pub fn qwenCostVector(card: loader.ModelCard, kv_dtype: dtype.KvDtype) kv_budget.KvCostVector {
    const g = card.gdn orelse return kv_budget.KvCostVector.uniform(card.n_layers, 0);
    const key_dim: u64 = @as(u64, g.group_count) * g.state_size;
    const value_dim: u64 = @as(u64, g.time_step_rank) * g.state_size;
    const state_elems: u64 = @as(u64, g.time_step_rank) * g.state_size * g.state_size;
    const conv_elems: u64 = @as(u64, g.conv_kernel - 1) * (2 * key_dim + value_dim);
    const attn_bytes: u64 = @as(u64, 2) * kv_dtype.rowBytes(card.n_kv_heads * card.head_dim);
    const gdn_bytes: u64 = (state_elems + conv_elems) * @sizeOf(f32);
    var vector = kv_budget.KvCostVector.uniform(card.n_layers, 0);
    var li: u32 = 0;
    while (li < card.n_layers) : (li += 1) {
        if (g.isFullAttention(li)) {
            vector.set(li, attn_bytes, 0);
        } else {
            vector.set(li, 0, gdn_bytes);
        }
    }

    validate(vector, card, kv_dtype);
    return vector;
}

/// True when the card holds a next-token block that the CPU runner of its family runs.
pub fn hasNextTokenBlock(card: loader.ModelCard) bool {
    return switch (card.arch) {
        .llama => layer_kernels.hasNextTokenBlock(llama_layer, &card),
        .qwen35 => layer_kernels.hasNextTokenBlock(qwen_layer, &card),
        // The loader refuses an Inkling-2 file with a next-token block.
        .inkling2_loop => false,
    };
}

/// The host bytes of the draft state of a CPU runner with `draft_rows` draft rows and `n_slots`
/// slots, zero with drafting off. The runner checks its allocation against it at init. The step
/// scratch, which holds the verify rows and the pair, stays outside the plan for every runner.
pub fn draftCost(
    card: loader.ModelCard,
    kv_dtype: dtype.KvDtype,
    n_slots: u32,
    draft_rows: u32,
) kv_budget.DraftCost {
    std.debug.assert(n_slots >= 1);
    std.debug.assert(draft_rows <= limits.max_draft_rows);
    if (draft_rows == 0) return .{};

    const f32_bytes: u64 = @sizeOf(f32);
    const k: u64 = draft_rows;
    const vocab: u64 = card.vocab_size;
    // The logits rows of the draft rows of one verify run.
    var fixed: u64 = k * vocab * f32_bytes;
    if (card.gdn) |g| {
        // One set of draft slabs, the size of the recurrent state of one slot, and the kept
        // `qkv`, `z`, `alpha`, and `beta` rows of each draft row of each recurrent layer.
        const slabs = qwenCostVector(card, kv_dtype).total().fixed_state_bytes_per_slot;
        const key_dim: u64 = @as(u64, g.group_count) * g.state_size;
        const value_dim: u64 = @as(u64, g.time_step_rank) * g.state_size;
        const kept_row: u64 = 2 * key_dim + 2 * value_dim + 2 * @as(u64, g.time_step_rank);
        const n_gdn: u64 = card.n_layers - card.n_layers / g.full_attention_interval;
        fixed += slabs + k * n_gdn * kept_row * f32_bytes;
    }

    var kv_per_token: u64 = 0;
    if (hasNextTokenBlock(card)) {
        // The block holds one attention layer of KV in each slot, the hidden rows of each slot,
        // and the output row and the logits row of a draft step.
        const d: u64 = card.embedding_length;
        kv_per_token = 2 * kv_dtype.rowBytes(card.n_kv_heads * card.head_dim);
        fixed += @as(u64, n_slots) * (1 + k) * d * f32_bytes + (d + vocab) * f32_bytes;
    }

    return .{ .kv_bytes_per_token = kv_per_token, .fixed = fixed };
}

// -- helpers ----------------------------------------------------------------

/// A family states its size twice: as this vector and as the scalar of `kv_budget.costModel`.
/// The two must agree, so this check catches a mistake at the source.
fn validate(vector: kv_budget.KvCostVector, card: loader.ModelCard, kv_dtype: dtype.KvDtype) void {
    const whole = vector.total();
    const scalar = kv_budget.costModel(card.kvShape(), kv_dtype);
    std.debug.assert(vector.n_layers == card.n_layers);
    std.debug.assert(whole.kv_bytes_per_token == scalar.kv_bytes_per_token);
    std.debug.assert(whole.fixed_state_bytes_per_slot == scalar.fixed_state_bytes_per_slot);
}

// -- tests ------------------------------------------------------------------

const testCard = @import("testing/test_fakes.zig").testCard;

test "costVector: the 8B card counts 4096 f16 bytes a token on every layer" {
    const vector = costVector(testCard(.llama), .f16);
    try std.testing.expectEqual(@as(u32, 32), vector.n_layers);
    for (vector.layers()) |entry| {
        try std.testing.expectEqual(@as(u32, 4_096), entry.kv_bytes_per_token);
        try std.testing.expectEqual(@as(u32, 0), entry.fixed_bytes_per_slot);
    }

    // f32 doubles the token size.
    try std.testing.expectEqual(
        @as(u64, 2 * 32 * 4_096),
        costVector(testCard(.llama), .f32).total().kv_bytes_per_token,
    );
}

test "costVector: the 2B card sizes attention and GDN apart, and the dtype moves only tokens" {
    for ([_]dtype.KvDtype{ .f32, .f16 }) |kv_dtype| {
        const vector = costVector(testCard(.qwen35), kv_dtype);
        const attn_bytes: u64 = 2 * kv_dtype.rowBytes(2 * 256);
        for (vector.layers(), 0..) |entry, i| {
            if ((i + 1) % 4 == 0) {
                try std.testing.expectEqual(attn_bytes, entry.kv_bytes_per_token);
                try std.testing.expectEqual(@as(u32, 0), entry.fixed_bytes_per_slot);
            } else {
                try std.testing.expectEqual(@as(u32, 0), entry.kv_bytes_per_token);
                try std.testing.expectEqual(@as(u32, 1_122_304), entry.fixed_bytes_per_slot);
            }
        }
    }
}

test "draftCost: drafting off holds nothing, and a block adds its KV and its rows" {
    const card = testCard(.qwen35);
    try std.testing.expectEqual(kv_budget.DraftCost{}, draftCost(card, .f32, 1, 0));

    // With no block, the draft rows hold the draft slabs, the kept inputs, and the logits rows.
    const plain = draftCost(card, .f16, 1, 3);
    try std.testing.expectEqual(@as(u64, 0), plain.kv_bytes_per_token);
    const slabs = costVector(card, .f16).total().fixed_state_bytes_per_slot;
    try std.testing.expect(plain.fixed > slabs);

    // The block adds one attention layer of KV a token and its rows, and the dtype moves the KV.
    var block_card = card;
    block_card.nextn_layers = 1;
    const block = draftCost(block_card, .f16, 2, 3);
    const attn_bytes: u64 = 2 * dtype.KvDtype.f16.rowBytes(card.n_kv_heads * card.head_dim);
    try std.testing.expectEqual(attn_bytes, block.kv_bytes_per_token);
    const d: u64 = card.embedding_length;
    const rows: u64 = (2 * 4 * d + d + card.vocab_size) * @sizeOf(f32);
    try std.testing.expectEqual(plain.fixed + rows, block.fixed);
    try std.testing.expectEqual(
        2 * block.kv_bytes_per_token,
        draftCost(block_card, .f32, 2, 3).kv_bytes_per_token,
    );
}
