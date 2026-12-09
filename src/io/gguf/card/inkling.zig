//! Role. The Inkling-2 values of a card: the loop, the window pattern, the relative bias, the
//! short conv, and the head softcap. `read` reads the keys under the architecture string, and
//! `check` refuses a value that a runner turns into an index past its buffer. The card holds the
//! expert values in a field of their own, so `read` returns them beside the Inkling-2 values.
//!
//! Visits. The card counts the physical layers, and `LoopParams` gives the visits. The KV shape
//! counts the visits of each kind, because each visit holds its own KV rows.

const std = @import("std");
const dtype = @import("../../../core/dtype.zig");
const kv_budget = @import("../../../core/kv_budget.zig");
const limits = @import("../../../core/limits.zig");
const metadata = @import("../metadata.zig");
const card_moe = @import("moe.zig");

const CardDims = metadata.CardDims;
const Dim = metadata.Dim;
const Error = metadata.Error;
const MetadataReader = metadata.MetadataReader;
const MoeParams = card_moe.MoeParams;
const cardProduct = metadata.cardProduct;
const pk = metadata.pk;
const refuse = metadata.refuse;
const assert = std.debug.assert;

// -- types ------------------------------------------------------------------

/// The loop of an Inkling-2 card. The core layers `[start, stop)` run `laps` times per token.
pub const LoopParams = struct {
    /// The first core layer, `loop.start`.
    start: u32,
    /// The first layer after the core, `loop.end`.
    stop: u32,
    /// The runs of the core per token, `loop.count`.
    laps: u32,
    /// The inner width of the loop controllers, `loop.gate_rank`.
    gate_rank: u32,
    /// The depth-mix block size, `attn_res.block_size`. It divides `start` and `stop`.
    block: u32,

    /// The layer visits of one token: every layer once, and the core `laps - 1` more times.
    /// The card check refuses a loop past `limits.max_layer_visits` first, so the sum fits.
    pub fn visits(self: LoopParams, n_layers: u32) u32 {
        assert(self.start < self.stop);
        assert(self.stop <= n_layers);

        return n_layers + (self.laps - 1) * (self.stop - self.start);
    }

    /// The visits of physical layer `layer` in one token: `laps` for a core layer, else 1.
    pub fn layerVisits(self: LoopParams, layer: u32) u32 {
        assert(self.start < self.stop);
        assert(self.laps >= 1);

        return if (layer >= self.start and layer < self.stop) self.laps else 1;
    }
};

/// The values of an Inkling-2 card past the shared ones. Present only for `.inkling2_loop`.
pub const InklingParams = struct {
    /// The rows of `token_embd` and `output`, `vocab_size`. The rows past the token count pad
    /// the tables, and the head computes no logit for them.
    vocab_rows: u32,
    sliding_window: u32,
    /// Bit l set: layer l attends over the window. Bit l clear: layer l is a global layer.
    window_layers: std.bit_set.IntegerBitSet(limits.max_layers),
    /// The taps of the short convolution, `shortconv.l_cache`.
    conv_taps: u32,
    /// The rank and the distance extent of the relative bias.
    rel_rank: u32,
    rel_extent: u32,
    qk_clip: f32,
    rel_clip: f32,
    log_scale_floor: u32,
    log_scale_alpha: f32,
    /// The logit softcap, `final_logit_softcapping`.
    softcap: f32,
    loop: LoopParams,

    /// True for the global layers, false for the window layers. The argument is a physical
    /// layer, so the runner maps a visit to its layer first.
    pub fn isGlobal(self: InklingParams, layer: u32) bool {
        assert(layer < limits.max_layers);
        return !self.window_layers.isSet(layer);
    }
};

/// The values of one `read`. The card holds the expert values apart from the Inkling-2 values.
pub const Read = struct { params: InklingParams, moe: MoeParams };

// -- api --------------------------------------------------------------------

/// The Inkling-2 values of the file. The read refuses a per-layer array of unequal values, a
/// token count other than `vocab_size_unpadded`, and a value width other than the key width.
pub fn read(
    meta: MetadataReader,
    arch_str: []const u8,
    block_count: u32,
    head_dim: u32,
    n_tokens: u32,
) Error!Read {
    assert(block_count <= limits.max_layers);
    assert(head_dim >= 1);

    var kb: [96]u8 = undefined;
    const pattern_key = pk(&kb, arch_str, ".attention.sliding_window_pattern");
    const pattern = try meta.bools(pattern_key);
    if (pattern.len != block_count) {
        meta.fail("the key {s} holds {d} values, and the file holds {d} layers", .{
            pattern_key, pattern.len, block_count,
        });
        return error.BadKeyValue;
    }

    var window_layers: std.bit_set.IntegerBitSet(limits.max_layers) = .initEmpty();
    for (pattern, 0..) |is_window, layer| {
        window_layers.setValue(layer, is_window);
    }

    // The tokenizer and the head agree on one token count, and the padded rows add none.
    const unpadded_key = pk(&kb, arch_str, ".vocab_size_unpadded");
    const unpadded = try meta.int(unpadded_key);
    if (unpadded != n_tokens) {
        meta.fail("the key {s} holds {d}, and the token list holds {d} tokens", .{
            unpadded_key, unpadded, n_tokens,
        });
        return error.BadKeyValue;
    }

    // The attention reads one width for the K and V heads of every layer.
    const widths = [_][]const u8{
        ".attention.value_length", ".attention.key_length_swa", ".attention.value_length_swa",
    };
    inline for (widths) |suffix| {
        const key = pk(&kb, arch_str, suffix);
        const width = try meta.intOr(key, head_dim);
        if (width != head_dim) {
            meta.fail("the key {s} holds {d}, and the key width is {d}", .{
                key, width, head_dim,
            });
            return error.BadKeyValue;
        }
    }

    const moe = try card_moe.read(meta, arch_str, block_count);
    // A varying loop runs a variable count of laps. The visit plan of the runner is fixed.
    const varying_key = pk(&kb, arch_str, ".loop.varying");
    if (try meta.boolOr(varying_key, false)) {
        meta.fail("the key {s} is true, and the engine runs a fixed count of laps", .{
            varying_key,
        });
        return error.BadKeyValue;
    }

    const loop: LoopParams = .{
        .start = try meta.int(pk(&kb, arch_str, ".loop.start")),
        .stop = try meta.int(pk(&kb, arch_str, ".loop.end")),
        .laps = try meta.int(pk(&kb, arch_str, ".loop.count")),
        .gate_rank = try meta.int(pk(&kb, arch_str, ".loop.gate_rank")),
        .block = try meta.int(pk(&kb, arch_str, ".attn_res.block_size")),
    };

    const params: InklingParams = .{
        .vocab_rows = try meta.int(pk(&kb, arch_str, ".vocab_size")),
        .sliding_window = try meta.int(pk(&kb, arch_str, ".attention.sliding_window")),
        .window_layers = window_layers,
        .conv_taps = try meta.int(pk(&kb, arch_str, ".shortconv.l_cache")),
        .rel_rank = try meta.int(pk(&kb, arch_str, ".attention.relative_length")),
        .rel_extent = try meta.int(pk(&kb, arch_str, ".attention.relative_extent")),
        .qk_clip = try meta.float(pk(&kb, arch_str, ".attention.qk_clip")),
        .rel_clip = try meta.float(pk(&kb, arch_str, ".attention.relative_clip")),
        .log_scale_floor = try meta.int(pk(&kb, arch_str, ".attention.log_scale_floor")),
        .log_scale_alpha = try meta.float(pk(&kb, arch_str, ".attention.log_scale_alpha")),
        .softcap = try meta.float(pk(&kb, arch_str, ".final_logit_softcapping")),
        .loop = loop,
    };
    return .{ .params = params, .moe = moe };
}

/// The Inkling-2 rules: no RoPE and no next-token block, the table rows cover the tokens, the
/// short conv has the taps of `inkling.shortConv`, the MoE fits the stack bounds of the router,
/// and the loop core is a run of whole blocks that runs twice or more.
pub fn check(
    card: CardDims,
    k: InklingParams,
    moe: MoeParams,
    file: []const u8,
    comptime refusal_level: std.log.Level,
) Error!void {
    assert(card.arch == .inkling2_loop);
    assert(card.nextn_layers == 0);

    if (card.rope_dim_count != 0) {
        refuse(refusal_level, "{s}: the RoPE dimension count is {d}, and Inkling-2 has no RoPE", .{
            file, card.rope_dim_count,
        });
        return error.BadKeyValue;
    }

    // Each count sizes a table or divides an index.
    const counts = [_]Dim{
        .{ .key = "attention.sliding_window", .value = k.sliding_window },
        .{ .key = "attention.relative_length", .value = k.rel_rank },
        .{ .key = "attention.relative_extent", .value = k.rel_extent },
        .{ .key = "attention.log_scale_floor", .value = k.log_scale_floor },
        .{ .key = "expert_count", .value = moe.experts },
        .{ .key = "expert_used_count", .value = moe.experts_used },
        .{ .key = "expert_feed_forward_length", .value = moe.expert_ffn },
        .{ .key = "loop.gate_rank", .value = k.loop.gate_rank },
        .{ .key = "attn_res.block_size", .value = k.loop.block },
        .{ .key = "loop.start", .value = k.loop.start },
    };
    for (counts) |c| {
        if (c.value != 0) continue;

        refuse(refusal_level, "{s}: the card value {s} is 0", .{ file, c.key });
        return error.BadKeyValue;
    }

    // The ops divide by the clips and the betas, and take tanh of a value over the softcap.
    const floats = [_]struct { key: []const u8, value: f32 }{
        .{ .key = "attention.qk_clip", .value = k.qk_clip },
        .{ .key = "attention.relative_clip", .value = k.rel_clip },
        .{ .key = "final_logit_softcapping", .value = k.softcap },
        .{ .key = "expert_weights_scale", .value = moe.weights_scale },
        .{ .key = "activation.situ_beta", .value = moe.situ_beta },
        .{ .key = "activation.situ_linear_beta", .value = moe.situ_linear_beta },
    };
    for (floats) |f| {
        if (std.math.isFinite(f.value) and f.value > 0) continue;

        refuse(
            refusal_level,
            "{s}: the card value {s} is {d}, and it must be finite and above 0",
            .{ file, f.key, f.value },
        );
        return error.BadKeyValue;
    }
    if (!std.math.isFinite(k.log_scale_alpha) or k.log_scale_alpha < 0) {
        refuse(
            refusal_level,
            "{s}: the card value attention.log_scale_alpha is {d}, and it must be finite and 0 " ++
                "or above",
            .{ file, k.log_scale_alpha },
        );
        return error.BadKeyValue;
    }

    try checkInklingTables(card, k, moe, file, refusal_level);
    try checkInklingLoop(card, k, file, refusal_level);
    try checkInklingState(card, k, file, refusal_level);
}

/// The visits of an Inkling-2 card by kind. The conv state of a visit holds `conv_taps - 1` past
/// steps of four streams: the K and V projections and the attention and MoE outputs.
pub fn windowedShape(card: CardDims, k: InklingParams) kv_budget.KvShape.Windowed {
    assert(card.n_layers <= limits.max_layers);
    assert(k.conv_taps >= 2);

    const counts = visitCounts(card, k);
    assert(counts.global <= limits.max_layers);
    assert(counts.window <= limits.max_layers);

    return .{
        .window = k.sliding_window,
        .ring_rows = kv_budget.KvShape.Windowed.ringRows(k.sliding_window),
        .window_visits = counts.window,
        .global_visits = counts.global,
        // The card check refuses a conv state past 32 bits.
        .conv_elems = @intCast(convElems(card, k)),
    };
}

// -- helpers ----------------------------------------------------------------

/// The planner sizes the state of one slot at f32 KV under the two ceilings of `limits.zig`. A
/// layer holds the rings and the conv states of all its visits.
fn checkInklingState(
    card: CardDims,
    k: InklingParams,
    file: []const u8,
    comptime refusal_level: std.log.Level,
) Error!void {
    assert(k.sliding_window >= 1);
    assert(k.loop.visits(card.n_layers) <= limits.max_layer_visits);

    const conv_elems = convElems(card, k);
    if (conv_elems > std.math.maxInt(u32)) {
        refuse(refusal_level, "{s}: the conv state of one visit holds {d} values, past 32 bits", .{
            file, conv_elems,
        });
        return error.BadKeyValue;
    }

    const shape = windowedShape(card, k);
    const row_pair: u64 = 2 * dtype.KvDtype.f32.rowBytes(card.n_kv_heads * card.head_dim);
    var sum: u64 = 0;
    var layer: u32 = 0;
    while (layer < card.n_layers) : (layer += 1) {
        const visit = shape.visitCost(row_pair, k.isGlobal(layer));
        const bytes = @as(u64, k.loop.layerVisits(layer)) * visit.fixed_state_bytes_per_slot;
        if (bytes > limits.max_fixed_state_bytes_per_layer) {
            refuse(
                refusal_level,
                "{s}: the window rings and conv states of layer {d} hold {d} bytes a slot, " ++
                    "past the limit of {d} bytes a layer",
                .{ file, layer, bytes, limits.max_fixed_state_bytes_per_layer },
            );
            return error.BadKeyValue;
        }
        sum += bytes;
    }
    if (sum > limits.max_fixed_state_bytes) {
        refuse(
            refusal_level,
            "{s}: the window rings and conv states of all layers hold {d} bytes a slot, " ++
                "past the limit of {d} bytes in all",
            .{ file, sum, limits.max_fixed_state_bytes },
        );
        return error.BadKeyValue;
    }
}

/// The Inkling-2 table rules: the embedding rows, the window, the bias table, the conv taps, and
/// the expert counts.
fn checkInklingTables(
    card: CardDims,
    k: InklingParams,
    moe: MoeParams,
    file: []const u8,
    comptime refusal_level: std.log.Level,
) Error!void {
    assert(card.vocab_size >= 1);
    assert(moe.experts >= 1);

    if (k.vocab_rows < card.vocab_size or k.vocab_rows > limits.max_vocab) {
        refuse(
            refusal_level,
            "{s}: the card value vocab_size {d} is not in {d}..{d}, the token count and the limit",
            .{ file, k.vocab_rows, card.vocab_size, limits.max_vocab },
        );
        return error.BadKeyValue;
    }

    // A window or a bias extent past the longest context holds entries no position reads. A scale
    // floor past it leaves the factor of every position at 1.
    const spans = [_]Dim{
        .{ .key = "attention.sliding_window", .value = k.sliding_window },
        .{ .key = "attention.relative_extent", .value = k.rel_extent },
        .{ .key = "attention.log_scale_floor", .value = k.log_scale_floor },
    };
    for (spans) |s| {
        if (s.value <= limits.max_model_ctx) continue;

        refuse(refusal_level, "{s}: the card value {s} is {d}, past the context limit of {d}", .{
            file, s.key, s.value, limits.max_model_ctx,
        });
        return error.BadKeyValue;
    }

    // A runner indexes the ring of a window visit by position, so the ring stays within the
    // engine bound. The spans check above keeps the sum inside a u32.
    const ring_rows = @as(u64, k.sliding_window) - 1 + limits.step_rows_max;
    if (ring_rows > limits.max_model_ctx) {
        refuse(
            refusal_level,
            "{s}: the window ring of attention.sliding_window {d} holds {d} rows, past the " ++
                "context limit of {d}",
            .{ file, k.sliding_window, ring_rows, limits.max_model_ctx },
        );
        return error.BadKeyValue;
    }

    // A runner sizes the bias table of one row at the wider extent, a u32 width. The spans check
    // above keeps the extent sum inside a u32.
    const extent = @max(k.rel_extent, k.sliding_window);
    _ = try cardProduct(file, refusal_level, "head_count * (the wider extent + 1)", .{
        card.n_heads, extent + 1,
    });

    const rel_rank_max = limits.rel_bias_rank_max;
    const ffn_max = limits.moe_expert_ffn_max;
    const caps = [_]struct { key: []const u8, value: u32, max: u32 }{
        .{ .key = "attention.relative_length", .value = k.rel_rank, .max = rel_rank_max },
        .{ .key = "loop.gate_rank", .value = k.loop.gate_rank, .max = limits.loop_gate_rank_max },
        .{ .key = "expert_feed_forward_length", .value = moe.expert_ffn, .max = ffn_max },
        .{ .key = "attn_res.block_size", .value = k.loop.block, .max = limits.max_layers },
    };
    for (caps) |c| {
        if (c.value <= c.max) continue;

        refuse(refusal_level, "{s}: the card value {s} is {d}, past the limit of {d}", .{
            file, c.key, c.value, c.max,
        });
        return error.BadKeyValue;
    }

    if (k.conv_taps != limits.inkling_conv_taps) {
        refuse(
            refusal_level,
            "{s}: the card value shortconv.l_cache is {d}, and the short conv reads {d} taps",
            .{ file, k.conv_taps, limits.inkling_conv_taps },
        );
        return error.BadKeyValue;
    }

    if (moe.experts > limits.moe_experts_max) {
        refuse(refusal_level, "{s}: the card value expert_count {d} passes the limit of {d}", .{
            file, moe.experts, limits.moe_experts_max,
        });
        return error.BadKeyValue;
    }

    const used = moe.experts_used;
    if (used > moe.experts or used > limits.moe_used_max) {
        refuse(
            refusal_level,
            "{s}: the card value expert_used_count {d} passes expert_count {d} or the limit of {d}",
            .{ file, used, moe.experts, limits.moe_used_max },
        );
        return error.BadKeyValue;
    }
}

/// The loop rules: the core `[start, stop)` lies inside the layers, starts and stops on a block
/// boundary, and runs at least twice. The visits fit `limits.max_layer_visits`, and the visits
/// of each kind fit `limits.max_layers`.
fn checkInklingLoop(
    card: CardDims,
    k: InklingParams,
    file: []const u8,
    comptime refusal_level: std.log.Level,
) Error!void {
    const l = k.loop;
    assert(l.block >= 1);
    assert(l.start >= 1);

    if (l.start >= l.stop or l.stop > card.n_layers) {
        refuse(refusal_level, "{s}: the loop core {d}..{d} is not a run inside the {d} layers", .{
            file, l.start, l.stop, card.n_layers,
        });
        return error.BadKeyValue;
    }
    if (l.start % l.block != 0 or l.stop % l.block != 0) {
        refuse(
            refusal_level,
            "{s}: the loop core {d}..{d} does not start and stop on a block of {d} layers",
            .{ file, l.start, l.stop, l.block },
        );
        return error.BadKeyValue;
    }
    // The visit plan of the runner counts whole blocks of layers.
    if (card.n_layers % l.block != 0) {
        refuse(refusal_level, "{s}: the {d} layers do not split into blocks of {d} layers", .{
            file, card.n_layers, l.block,
        });
        return error.BadKeyValue;
    }

    const visits_wide = card.n_layers + (@as(u64, l.laps) -| 1) * (l.stop - l.start);
    if (l.laps < 2 or visits_wide > limits.max_layer_visits) {
        refuse(
            refusal_level,
            "{s}: the loop count {d} is below 2, or its {d} layer visits pass the limit of {d}",
            .{ file, l.laps, visits_wide, limits.max_layer_visits },
        );
        return error.BadKeyValue;
    }

    assert(l.visits(card.n_layers) == visits_wide);

    // A runner holds the KV of each kind in one region of a slot, a layer per visit.
    const counts = visitCounts(card, k);
    if (counts.global > limits.max_layers or counts.window > limits.max_layers) {
        refuse(
            refusal_level,
            "{s}: the loop gives {d} global and {d} window visits, and each kind holds at " ++
                "most {d}",
            .{ file, counts.global, counts.window, limits.max_layers },
        );
        return error.BadKeyValue;
    }
}

/// The global visits and the window visits of one token. Each kind holds one KV region a slot.
fn visitCounts(card: CardDims, k: InklingParams) struct { global: u32, window: u32 } {
    assert(card.n_layers <= limits.max_layers);
    assert(k.loop.visits(card.n_layers) <= limits.max_layer_visits);

    var window: u32 = 0;
    var global: u32 = 0;
    var layer: u32 = 0;
    while (layer < card.n_layers) : (layer += 1) {
        const visits = k.loop.layerVisits(layer);
        if (k.isGlobal(layer)) {
            global += visits;
        } else {
            window += visits;
        }
    }

    assert(window + global == k.loop.visits(card.n_layers));
    return .{ .global = global, .window = window };
}

/// The f32 values of the conv state of one visit, as u64 because no card check bounds
/// `embedding_length`. `checkInklingState` refuses a count past 32 bits before `kvShape` casts it.
fn convElems(card: CardDims, k: InklingParams) u64 {
    const kv_row: u64 = @as(u64, card.n_kv_heads) * card.head_dim;
    return @as(u64, k.conv_taps - 1) * (2 * kv_row + 2 * @as(u64, card.embedding_length));
}
