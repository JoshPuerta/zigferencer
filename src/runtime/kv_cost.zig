//! The KV size of a model card, one entry per layer. The layer split planner cuts this vector at
//! the split, and the RAM plan sizes every serve placement from it. It reads the card alone and
//! touches no device. A CPU build sizes the same figures as a fused-GPU build. Every caller reads
//! the size here, so no runner states a second size.
//!
//! Layer kinds. A Llama layer holds the same KV and no recurrent state. A Qwen3.5 full-attention
//! layer holds KV rows a token. A GDN layer holds one recurrent state and one conv ring a slot,
//! which stay f32 under any KV dtype. One product over the layer count cannot size this mix. An
//! Inkling-2 layer sums its visits: a global visit holds KV rows a token, and a window visit
//! holds a ring of KV rows at any position. Each visit holds one f32 conv state.

const std = @import("std");
const dtype = @import("../core/dtype.zig");
const kv_budget = @import("../core/kv_budget.zig");
const limits = @import("../core/limits.zig");
const loader = @import("../io/gguf/loader.zig");
const layer_kernels = @import("layer_kernels.zig");
const llama_layer = @import("llama_layer.zig");
const qwen_layer = @import("qwen_layer.zig");

// -- api --------------------------------------------------------------------

/// The per-layer size of the model the card states.
pub fn costVector(card: loader.ModelCard, kv_dtype: dtype.KvDtype) kv_budget.KvCostVector {
    return switch (card.arch) {
        .llama => llamaCostVector(card, kv_dtype),
        .qwen35 => qwenCostVector(card, kv_dtype),
        .inkling2_loop => inklingCostVector(card, kv_dtype),
        .qwen4exp => qwen4CostVector(card, kv_dtype),
    };
}

/// The Llama vector is uniform, and its fixed column is zero.
pub fn llamaCostVector(card: loader.ModelCard, kv_dtype: dtype.KvDtype) kv_budget.KvCostVector {
    std.debug.assert(card.gdn == null);
    std.debug.assert(card.inkling == null);

    const vector = kv_budget.KvCostVector.uniform(
        card.n_layers,
        @as(u64, 2) * kv_dtype.rowBytes(card.n_kv_heads * card.head_dim),
    );
    validate(vector, card, kv_dtype);
    return vector;
}

/// The Qwen3.5 vector: KV bytes on full-attention layers, fixed state bytes on GDN layers.
pub fn qwenCostVector(card: loader.ModelCard, kv_dtype: dtype.KvDtype) kv_budget.KvCostVector {
    if (card.gdn == null) return kv_budget.KvCostVector.uniform(card.n_layers, 0);

    const vector = hybridVector(card, kv_dtype);
    validate(vector, card, kv_dtype);
    return vector;
}

/// The Inkling-2 vector by physical layer: each entry is the cost of one visit times the visits
/// of the layer.
pub fn inklingCostVector(card: loader.ModelCard, kv_dtype: dtype.KvDtype) kv_budget.KvCostVector {
    const k = card.inkling.?;
    std.debug.assert(card.gdn == null);

    const shape = card.kvShape().windowed.?;
    const row_pair: u64 = 2 * kv_dtype.rowBytes(card.n_kv_heads * card.head_dim);
    var vector = kv_budget.KvCostVector.uniform(card.n_layers, 0);
    var li: u32 = 0;
    while (li < card.n_layers) : (li += 1) {
        const visits: u64 = k.loop.layerVisits(li);
        const visit = shape.visitCost(row_pair, k.isGlobal(li));
        vector.set(
            li,
            visits * visit.kv_bytes_per_token,
            visits * visit.fixed_state_bytes_per_slot,
        );
    }

    validate(vector, card, kv_dtype);
    return vector;
}

/// The Qwen4 vector: the Qwen3.5 vector, the engram state of a slot on the engram layer, and the
/// indexer stores of each attention layer at every window, so the plan stays linear in the
/// window: the group keys a position and the open group of a slot.
pub fn qwen4CostVector(card: loader.ModelCard, kv_dtype: dtype.KvDtype) kv_budget.KvCostVector {
    const q = card.qwen4.?;
    const e = q.engram;
    const ix = q.indexer;
    var vector = hybridVector(card, kv_dtype);
    var at: u32 = 0;
    while (at < card.n_layers) : (at += 1) {
        if (!q.isAttention(at)) continue;

        const entry = vector.layers()[at];
        vector.set(
            at,
            entry.kv_bytes_per_token + groupKeyBytesPerToken(ix.key_width, ix.group),
            entry.fixed_bytes_per_slot + openGroupBytes(ix.key_width, ix.group),
        );
    }

    // The scalar of `kv_budget.costModel` holds every term but the engram state, which a fused
    // runner sizes in its scratch figure.
    validate(vector, card, kv_dtype);
    const state: u64 = @as(u64, q.streams) * card.embedding_length;
    const conv: u64 = @as(u64, e.conv_kernel - 1) * e.convDilation() * state * @sizeOf(f32);
    const history: u64 = @as(u64, e.ngram_size - 1) * @sizeOf(u32);
    var it = e.layers.iterator(.{});
    while (it.next()) |li| {
        const layer: u32 = @intCast(li);
        const entry = vector.layers()[layer];
        vector.set(layer, entry.kv_bytes_per_token, entry.fixed_bytes_per_slot + conv + history);
    }

    return vector;
}

/// The group key bytes of one Qwen4 attention layer a position: one f32 key of `key_width`
/// values for each group of `group` positions, rounded up to whole f32 values a position.
pub fn groupKeyBytesPerToken(key_width: u32, group: u32) u64 {
    const keys: kv_budget.KvShape.GroupKeys = .{ .key_width = key_width, .group = group };
    return keys.bytesPerToken();
}

/// The open group bytes of one Qwen4 attention layer and slot: `group - 1` f32 index keys.
pub fn openGroupBytes(key_width: u32, group: u32) u64 {
    const keys: kv_budget.KvShape.GroupKeys = .{ .key_width = key_width, .group = group };
    return keys.openBytes();
}

/// True when the card holds a next-token block that the CPU runner of its family runs.
pub fn hasNextTokenBlock(card: loader.ModelCard) bool {
    return switch (card.arch) {
        .llama => layer_kernels.hasNextTokenBlock(llama_layer, &card),
        .qwen35 => layer_kernels.hasNextTokenBlock(qwen_layer, &card),
        // The loader refuses an Inkling-2 file with a next-token block.
        .inkling2_loop => false,
        // No runner of the family reads its next-token block.
        .qwen4exp => false,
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

/// The KV rows of each full-attention layer and the slabs of each GDN layer of a hybrid card.
fn hybridVector(card: loader.ModelCard, kv_dtype: dtype.KvDtype) kv_budget.KvCostVector {
    const g = card.gdn.?;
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

    return vector;
}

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

test "costVector: Inkling-2-Mini holds 8 global visits a token and 40 rings at any window" {
    const card = testCard(.inkling2_loop);
    // The scalar terms: window 1024, 8 KV heads of 128, conv state of 3 steps of 6656 values.
    const ring_rows: u64 = 1024 - 1 + limits.step_rows_max;
    const conv_bytes: u64 = 3 * (2 * 1024 + 2 * 2304) * 4;
    try std.testing.expectEqual(@as(u64, 1287), ring_rows);
    try std.testing.expectEqual(@as(u64, 79_872), conv_bytes);

    for ([_]dtype.KvDtype{ .f32, .f16 }) |kv_dtype| {
        const row_pair: u64 = 2 * 1024 * @as(u64, if (kv_dtype == .f16) 2 else 4);
        const want: kv_budget.KvCostModel = .{
            .kv_bytes_per_token = 8 * row_pair,
            .fixed_state_bytes_per_slot = 40 * ring_rows * row_pair + 48 * conv_bytes,
        };
        const vector = costVector(card, kv_dtype);
        try std.testing.expectEqual(want, vector.total());
        try std.testing.expectEqual(want, kv_budget.costModel(card.kvShape(), kv_dtype));

        // Layers 5 and 23 run once, layers 11 and 17 run 3 laps, and each visit is global.
        // Layers 0 and 6 are window layers outside and inside the core.
        const entries = vector.layers();
        try std.testing.expectEqual(row_pair, entries[5].kv_bytes_per_token);
        try std.testing.expectEqual(conv_bytes, entries[5].fixed_bytes_per_slot);
        try std.testing.expectEqual(3 * row_pair, entries[11].kv_bytes_per_token);
        try std.testing.expectEqual(3 * conv_bytes, entries[11].fixed_bytes_per_slot);
        try std.testing.expectEqual(@as(u32, 0), entries[0].kv_bytes_per_token);
        const ring_visit = ring_rows * row_pair + conv_bytes;
        try std.testing.expectEqual(ring_visit, entries[0].fixed_bytes_per_slot);
        try std.testing.expectEqual(@as(u32, 0), entries[6].kv_bytes_per_token);
        try std.testing.expectEqual(3 * ring_visit, entries[6].fixed_bytes_per_slot);
    }

    // The rings of the 40 window visits at f16 KV: 40 * 1287 * 4096 bytes, 201 MiB.
    const rings_f16: u64 = 40 * ring_rows * 4_096;
    try std.testing.expectEqual(@as(u64, 210_862_080), rings_f16);
    try std.testing.expectEqual(@as(u64, 201), rings_f16 >> 20);
}

test "costVector: an Inkling-2 window past the ring grows the global visits alone" {
    const costs = costVector(testCard(.inkling2_loop), .f16);
    const fixed = costs.total().fixed_state_bytes_per_slot;
    const short = kv_budget.slotSpanBytes(.{ .n_slots = 1, .window = 512, .costs = costs }, 0, 24);
    const long_kv: kv_budget.KvStructure = .{ .n_slots = 1, .window = 32_768, .costs = costs };
    const long = kv_budget.slotSpanBytes(long_kv, 0, 24);
    // A window past the 1287 ring rows adds 8 global row pairs a token, and the rings stay.
    try std.testing.expectEqual(@as(u64, 512) * 32_768 + fixed, short);
    try std.testing.expectEqual((32_768 - 512) * 8 * @as(u64, 4_096), long - short);
    // The global KV at 32768 positions is 1024 MiB.
    try std.testing.expectEqual(@as(u64, 1 << 30), long - fixed);
}

test "costVector: a Qwen4 attention layer holds 128 group key bytes a position at key width 128" {
    // Qwen4 keeps one key of 128 f32 values for each group of 4 positions.
    try std.testing.expectEqual(@as(u64, 128), groupKeyBytesPerToken(128, 4));
    try std.testing.expectEqual(@as(u64, 3 * 128 * 4), openGroupBytes(128, 4));
    // A width that the group does not divide rounds up to whole f32 values a position.
    try std.testing.expectEqual(@as(u64, 8), groupKeyBytesPerToken(5, 4));
    try std.testing.expectEqual(@as(u64, 0), openGroupBytes(128, 1));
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
