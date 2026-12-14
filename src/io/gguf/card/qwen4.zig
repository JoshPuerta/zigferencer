//! Role. The Qwen4 values of a card: the residual streams and their mix, the sparse attention
//! with its indexer, the n-gram table (the engram), and the RoPE sections. `read` reads the keys
//! under the architecture string, and `check` refuses a value that a runner turns into an index
//! past its buffer. The card holds the expert values in a field of their own, so `read` returns
//! them beside the Qwen4 values.
//!
//! Layers. The GDN interval of the card places the attention layers. The file also states them in
//! two per-block arrays: `attention.recurrent_layers` and `attention.compress_ratios`. The read
//! keeps the trunk part of both, and `check` refuses a file whose arrays and interval disagree.
//!
//! Engram. Head `k` of the table covers the entries `head_offsets[k]` up to
//! `head_offsets[k] + head_rows[k]`. The heads lie end to end from entry 0, so the offsets are the
//! running sums of the head sizes. The order `n` heads come first, from `n = 2` up to
//! `ngram_size`, with `heads_per_ngram` heads each.

const std = @import("std");
const dtype = @import("../../../core/dtype.zig");
const kv_budget = @import("../../../core/kv_budget.zig");
const limits = @import("../../../core/limits.zig");
const metadata = @import("../metadata.zig");
const card_gdn = @import("gdn.zig");
const card_moe = @import("moe.zig");

const CardDims = metadata.CardDims;
const Error = metadata.Error;
const GdnParams = card_gdn.GdnParams;
const MetadataReader = metadata.MetadataReader;
const MoeParams = card_moe.MoeParams;
const cardProduct = metadata.cardProduct;
const checkLayerBytes = metadata.checkLayerBytes;
const pk = metadata.pk;
const refuse = metadata.refuse;
const assert = std.debug.assert;

// -- constants --------------------------------------------------------------

/// The output gate of the GDN layers. The definition sets it in `output_gate_type`, a key of the
/// reference config that the file does not carry. So the architecture fixes it here.
pub const gdn_output_gate = .sigmoid;

/// The key heads of the indexer. The definition accepts one key head only, and no key states it.
pub const indexer_key_heads: u32 = 1;

/// The values of `rope.dimension_sections`. Each section counts rotated pairs.
pub const rope_section_count = 4;

// -- types ------------------------------------------------------------------

/// The token scorer of the sparse attention layers.
pub const Indexer = struct {
    /// Query heads, `attention.indexer.head_count`.
    heads: u32,
    /// The width of each query head and of the key head, `attention.indexer.key_length`.
    key_width: u32,
    /// The most tokens that the selected groups hold, `attention.indexer.top_k`.
    budget: u32,
    /// The tokens of one group, the value of `attention.compress_ratios` at an attention layer.
    group: u32,

    /// The most tokens of the open group after the last complete group.
    pub fn tail(self: Indexer) u32 {
        assert(self.group >= 1);
        return self.group - 1;
    }

    /// The most groups that one query selects.
    pub fn budgetGroups(self: Indexer) u32 {
        assert(self.group >= 1);
        assert(self.budget % self.group == 0);
        return self.budget / self.group;
    }
};

/// The n-gram table and its hash.
pub const Engram = struct {
    /// Bit l set: trunk layer l adds the engram, `ple.layers`.
    layers: std.bit_set.IntegerBitSet(limits.max_layers),
    /// The longest n-gram, `ple.ngram_size`.
    ngram_size: u32,
    /// The heads of each n-gram order, `ple.heads_per_ngram`.
    heads_per_ngram: u32,
    /// The taps of the depthwise conv, `ple.conv_kernel`.
    conv_kernel: u32,
    /// The id that a position before the segment start reads, `ple.eos_token_id`.
    eos_id: u32,
    /// The id of an image placeholder, `ple.image_token_id`.
    image_id: u32,
    /// The values of one table entry, `embedding_length_per_layer_input`.
    entry_width: u32,
    /// The hash factor of each n-gram position, `ple.layer_multipliers`.
    multipliers: []const u64,
    /// The first entry of each head, `ple.head_offsets`.
    head_offsets: []const u64,
    /// The entries of each head, `ple.head_vocab_sizes`.
    head_rows: []const u64,

    /// The heads of all orders. `check` refuses a count past 32 bits first.
    pub fn heads(self: Engram) u32 {
        assert(self.ngram_size >= 2);
        return (self.ngram_size - 1) * self.heads_per_ngram;
    }

    /// The dilation of the conv. The definition sets it to the longest n-gram.
    pub fn convDilation(self: Engram) u32 {
        return self.ngram_size;
    }

    /// The entries that the heads cover. The table tensor holds this count or more.
    pub fn tableRows(self: Engram) u64 {
        assert(self.head_rows.len == self.head_offsets.len);
        assert(self.head_rows.len >= 1);
        const last = self.head_rows.len - 1;
        return self.head_offsets[last] + self.head_rows[last];
    }
};

/// The values of a Qwen4 card past the shared ones. Present only for `.qwen4exp`.
pub const Qwen4Params = struct {
    /// The residual streams of a row, `hyper_connection.count`.
    streams: u32,
    /// The rank of the stream mix, `hyper_connection.low_rank`.
    mix_rank: u32,
    /// The rotated pairs of each RoPE section, `rope.dimension_sections`.
    rope_sections: [rope_section_count]u32,
    /// Bit l set: trunk layer l is a sparse attention layer, from `attention.recurrent_layers`.
    attention_layers: std.bit_set.IntegerBitSet(limits.max_layers),
    indexer: Indexer,
    engram: Engram,

    /// True for a sparse attention layer, false for a GDN layer.
    pub fn isAttention(self: Qwen4Params, layer: u32) bool {
        assert(layer < limits.max_layers);
        return self.attention_layers.isSet(layer);
    }
};

/// The values of one `read`. The card holds the expert values apart from the Qwen4 values.
pub const Read = struct { params: Qwen4Params, moe: MoeParams };

// -- api --------------------------------------------------------------------

/// The Qwen4 values of the file. The read refuses a per-block array of another length than the
/// block count, a value width other than the key width, and a compress ratio that does not follow
/// the attention layers.
pub fn read(
    meta: MetadataReader,
    arch_str: []const u8,
    block_count: u32,
    n_layers: u32,
    head_dim: u32,
) Error!Read {
    assert(n_layers <= limits.max_layers);
    assert(n_layers <= block_count);
    assert(head_dim >= 1);

    var kb: [96]u8 = undefined;
    // The attention reads one width for the K and V heads.
    const value_key = pk(&kb, arch_str, ".attention.value_length");
    const value_width = try meta.int(value_key);
    if (value_width != head_dim) {
        meta.fail("the key {s} holds {d}, and the key width is {d}", .{
            value_key, value_width, head_dim,
        });
        return error.BadKeyValue;
    }

    const sections_key = pk(&kb, arch_str, ".rope.dimension_sections");
    const sections = try meta.ints(sections_key);
    if (sections.len != rope_section_count) {
        meta.fail("the key {s} holds {d} values, and the engine reads {d}", .{
            sections_key, sections.len, rope_section_count,
        });
        return error.BadKeyValue;
    }

    var rope_sections: [rope_section_count]u32 = undefined;
    for (sections, &rope_sections) |s, *out| {
        out.* = std.math.cast(u32, s) orelse {
            meta.fail("the key {s} holds {d}, which is not a count", .{ sections_key, s });
            return error.BadKeyValue;
        };
    }

    const recurrent_key = pk(&kb, arch_str, ".attention.recurrent_layers");
    const recurrent = try meta.bools(recurrent_key);
    if (recurrent.len != block_count) {
        meta.fail("the key {s} holds {d} values, and the file holds {d} blocks", .{
            recurrent_key, recurrent.len, block_count,
        });
        return error.BadKeyValue;
    }

    var attention_layers: std.bit_set.IntegerBitSet(limits.max_layers) = .initEmpty();
    for (recurrent[0..n_layers], 0..) |is_recurrent, layer| {
        attention_layers.setValue(layer, !is_recurrent);
    }

    const group = try readGroup(meta, arch_str, block_count, n_layers, attention_layers);
    const indexer: Indexer = .{
        .heads = try meta.int(pk(&kb, arch_str, ".attention.indexer.head_count")),
        .key_width = try meta.int(pk(&kb, arch_str, ".attention.indexer.key_length")),
        .budget = try meta.int(pk(&kb, arch_str, ".attention.indexer.top_k")),
        .group = group,
    };

    const params: Qwen4Params = .{
        .streams = try meta.int(pk(&kb, arch_str, ".hyper_connection.count")),
        .mix_rank = try meta.int(pk(&kb, arch_str, ".hyper_connection.low_rank")),
        .rope_sections = rope_sections,
        .attention_layers = attention_layers,
        .indexer = indexer,
        .engram = try readEngram(meta, arch_str, n_layers),
    };
    const moe = try card_moe.readSoftmax(meta, arch_str, block_count);
    return .{ .params = params, .moe = moe };
}

/// The Qwen4 rules: the attention layers follow the GDN interval, the RoPE sections cover the
/// rotated lanes, the stream mix and the indexer have whole widths, the engram hash addresses its
/// table, the state of a slot fits the planner, and the experts fit the stack bounds of the router.
pub fn check(
    card: CardDims,
    q: Qwen4Params,
    gdn: GdnParams,
    moe: MoeParams,
    file: []const u8,
    comptime refusal_level: std.log.Level,
) Error!void {
    assert(card.arch == .qwen4exp);
    assert(card.n_layers <= limits.max_layers);

    var layer: u32 = 0;
    while (layer < card.n_layers) : (layer += 1) {
        if (q.isAttention(layer) == gdn.isFullAttention(layer)) continue;

        refuse(
            refusal_level,
            "{s}: the key attention.recurrent_layers marks layer {d} as {s}, and the GDN " ++
                "interval of {d} does not",
            .{
                file,
                layer,
                if (q.isAttention(layer)) "attention" else "recurrent",
                gdn.full_attention_interval,
            },
        );
        return error.BadKeyValue;
    }

    // Each section counts rotated pairs, so the sections hold half the rotated lanes.
    var pairs: u64 = 0;
    for (q.rope_sections) |s| {
        pairs += s;
    }
    if (2 * pairs != card.rope_dim_count) {
        refuse(
            refusal_level,
            "{s}: the RoPE sections hold {d} pairs, and the RoPE dimension count is {d}",
            .{ file, pairs, card.rope_dim_count },
        );
        return error.BadKeyValue;
    }

    try checkStreams(card, q, file, refusal_level);
    try checkIndexer(card, q.indexer, file, refusal_level);
    try checkEngram(card, q.engram, gdn, file, refusal_level);
    try checkState(card, q, gdn, file, refusal_level);
    try card_moe.check(moe, file, refusal_level);
}

// -- helpers ----------------------------------------------------------------

/// The group size of the indexer: the one value of `attention.compress_ratios` at the attention
/// layers of the trunk. A GDN layer holds 0. The definition gives every attention layer the same
/// group.
fn readGroup(
    meta: MetadataReader,
    arch_str: []const u8,
    block_count: u32,
    n_layers: u32,
    attention_layers: std.bit_set.IntegerBitSet(limits.max_layers),
) Error!u32 {
    var kb: [96]u8 = undefined;
    const key = pk(&kb, arch_str, ".attention.compress_ratios");
    const ratios = try meta.ints(key);
    if (ratios.len != block_count) {
        meta.fail("the key {s} holds {d} values, and the file holds {d} blocks", .{
            key, ratios.len, block_count,
        });
        return error.BadKeyValue;
    }

    var group: ?u32 = null;
    for (ratios[0..n_layers], 0..) |ratio, layer| {
        const attention = attention_layers.isSet(layer);
        const ok = if (attention) ratio > 0 and (group == null or ratio == group.?) else ratio == 0;
        if (!ok) {
            meta.fail("the key {s} holds {d} at layer {d}, and the engine reads one positive " ++
                "group at each attention layer and 0 at each GDN layer", .{ key, ratio, layer });
            return error.BadKeyValue;
        }

        if (attention) {
            group = @intCast(ratio);
        }
    }

    return group orelse {
        meta.fail("the key attention.recurrent_layers marks no attention layer", .{});
        return error.BadKeyValue;
    };
}

/// The engram values. The hash arrays keep the storage of the parsed file.
fn readEngram(meta: MetadataReader, arch_str: []const u8, n_layers: u32) Error!Engram {
    var kb: [96]u8 = undefined;
    const layers_key = pk(&kb, arch_str, ".ple.layers");
    const ids = try meta.ints(layers_key);
    var layers: std.bit_set.IntegerBitSet(limits.max_layers) = .initEmpty();
    for (ids) |id| {
        const ok = id >= 0 and id < n_layers and !layers.isSet(@intCast(id));
        if (!ok) {
            meta.fail("the key {s} holds {d}, which is not a new layer below {d}", .{
                layers_key, id, n_layers,
            });
            return error.BadKeyValue;
        }

        layers.set(@intCast(id));
    }

    return .{
        .layers = layers,
        .ngram_size = try meta.int(pk(&kb, arch_str, ".ple.ngram_size")),
        .heads_per_ngram = try meta.int(pk(&kb, arch_str, ".ple.heads_per_ngram")),
        .conv_kernel = try meta.int(pk(&kb, arch_str, ".ple.conv_kernel")),
        .eos_id = try meta.int(pk(&kb, arch_str, ".ple.eos_token_id")),
        .image_id = try meta.int(pk(&kb, arch_str, ".ple.image_token_id")),
        .entry_width = try meta.int(pk(&kb, arch_str, ".embedding_length_per_layer_input")),
        .multipliers = try meta.u64s(pk(&kb, arch_str, ".ple.layer_multipliers")),
        .head_offsets = try meta.u64s(pk(&kb, arch_str, ".ple.head_offsets")),
        .head_rows = try meta.u64s(pk(&kb, arch_str, ".ple.head_vocab_sizes")),
    };
}

/// The stream rules: two streams or more, a mix of rank 1 or more, and every stream width a u32.
fn checkStreams(
    card: CardDims,
    q: Qwen4Params,
    file: []const u8,
    comptime refusal_level: std.log.Level,
) Error!void {
    if (q.streams < 2 or q.mix_rank == 0) {
        refuse(
            refusal_level,
            "{s}: the card holds {d} residual streams and a mix rank of {d}, and the model " ++
                "needs 2 streams or more and a rank of 1 or more",
            .{ file, q.streams, q.mix_rank },
        );
        return error.BadKeyValue;
    }

    // The state of a row holds every stream. The down matrix gives the rank and one weight per
    // stream, and the up matrix gives a value per state lane.
    const state = try cardProduct(file, refusal_level, "hyper_connection.count * " ++
        "embedding_length", .{ q.streams, card.embedding_length });
    const down_outputs = std.math.add(u32, q.mix_rank, q.streams) catch {
        refuse(refusal_level, "{s}: the mix rank {d} and {d} streams pass 32 bits", .{
            file, q.mix_rank, q.streams,
        });
        return error.BadKeyValue;
    };
    _ = try cardProduct(file, refusal_level, "the state width * (low_rank + count)", .{
        state, down_outputs,
    });
    _ = try cardProduct(file, refusal_level, "hyper_connection.low_rank * state width", .{
        q.mix_rank, state,
    });
}

/// The indexer rules: whole widths, a key head as wide as the rotated lanes, and a budget of
/// whole groups inside the context limit.
fn checkIndexer(
    card: CardDims,
    x: Indexer,
    file: []const u8,
    comptime refusal_level: std.log.Level,
) Error!void {
    assert(x.group >= 1);

    if (x.heads == 0 or x.key_width == 0) {
        refuse(refusal_level, "{s}: the indexer holds {d} heads of width {d}, and each must be " ++
            "1 or more", .{ file, x.heads, x.key_width });
        return error.BadKeyValue;
    }
    // The indexer rotates the first lanes of its heads as the attention rotates its heads.
    if (x.key_width < card.rope_dim_count) {
        refuse(refusal_level, "{s}: the indexer key width {d} is below the RoPE dimension " ++
            "count {d}", .{ file, x.key_width, card.rope_dim_count });
        return error.BadKeyValue;
    }
    if (x.budget == 0 or x.budget % x.group != 0) {
        refuse(refusal_level, "{s}: the indexer budget {d} is not a positive count of groups " ++
            "of {d} tokens", .{ file, x.budget, x.group });
        return error.BadKeyValue;
    }
    // A runner adds the open group to the budget as a u32 position count.
    if (x.budget > limits.max_model_ctx) {
        refuse(refusal_level, "{s}: the indexer budget {d} passes the context limit of {d}", .{
            file, x.budget, limits.max_model_ctx,
        });
        return error.BadKeyValue;
    }

    _ = try cardProduct(file, refusal_level, "attention.indexer.head_count * key_length", .{
        x.heads, x.key_width,
    });
}

/// The engram rules: the hash arrays have one value per position or head, the heads lie end to
/// end from entry 0 inside 32 bits, the special ids are tokens, and each engram layer is a GDN
/// layer.
fn checkEngram(
    card: CardDims,
    e: Engram,
    gdn: GdnParams,
    file: []const u8,
    comptime refusal_level: std.log.Level,
) Error!void {
    if (e.ngram_size < 2 or e.heads_per_ngram == 0 or e.conv_kernel == 0 or e.entry_width == 0) {
        refuse(
            refusal_level,
            "{s}: the engram holds n-grams of {d}, {d} heads an order, {d} conv taps, and " ++
                "entries of {d} values, and the model needs 2, 1, 1, and 1 or more",
            .{ file, e.ngram_size, e.heads_per_ngram, e.conv_kernel, e.entry_width },
        );
        return error.BadKeyValue;
    }

    const heads = try cardProduct(file, refusal_level, "(ple.ngram_size - 1) * " ++
        "heads_per_ngram", .{ e.ngram_size - 1, e.heads_per_ngram });
    _ = try cardProduct(file, refusal_level, "the engram heads * " ++
        "embedding_length_per_layer_input", .{ heads, e.entry_width });
    _ = try cardProduct(file, refusal_level, "(ple.conv_kernel - 1) * ple.ngram_size", .{
        e.conv_kernel - 1, e.ngram_size,
    });

    if (e.multipliers.len != e.ngram_size) {
        refuse(refusal_level, "{s}: the key ple.layer_multipliers holds {d} values, and the " ++
            "n-grams hold {d} positions", .{ file, e.multipliers.len, e.ngram_size });
        return error.BadKeyValue;
    }
    if (e.head_offsets.len != heads or e.head_rows.len != heads) {
        refuse(
            refusal_level,
            "{s}: the keys ple.head_offsets and ple.head_vocab_sizes hold {d} and {d} values, " ++
                "and the engram holds {d} heads",
            .{ file, e.head_offsets.len, e.head_rows.len, heads },
        );
        return error.BadKeyValue;
    }

    // The table rows are a tensor dimension, so the sum stays inside 32 bits.
    var start: u64 = 0;
    for (e.head_offsets, e.head_rows, 0..) |offset, rows, k| {
        if (offset != start or rows == 0 or rows > std.math.maxInt(u32) - start) {
            refuse(
                refusal_level,
                "{s}: engram head {d} starts at entry {d} with {d} entries, and it must start " ++
                    "at {d} with 1 or more entries inside 32 bits",
                .{ file, k, offset, rows, start },
            );
            return error.BadKeyValue;
        }

        start += rows;
    }

    assert(start == e.tableRows());
    if (e.eos_id >= card.vocab_size or e.image_id >= card.vocab_size) {
        refuse(
            refusal_level,
            "{s}: the engram EOS id {d} or image id {d} is not below the token count {d}",
            .{ file, e.eos_id, e.image_id, card.vocab_size },
        );
        return error.BadKeyValue;
    }

    var it = e.layers.iterator(.{});
    while (it.next()) |layer| {
        assert(layer < card.n_layers);
        if (!gdn.isFullAttention(@intCast(layer))) continue;

        refuse(refusal_level, "{s}: the key ple.layers names layer {d}, and the engram adds " ++
            "only to a GDN layer", .{ file, layer });
        return error.BadKeyValue;
    }
}

/// The planner sizes one slot at f32 KV under the ceilings of `limits.zig` and `kv_budget`. An
/// attention layer adds KV rows and group keys a token and an open group. A GDN layer holds its
/// recurrent state, and an engram layer adds the conv state and the n-gram history.
fn checkState(
    card: CardDims,
    q: Qwen4Params,
    gdn: GdnParams,
    file: []const u8,
    comptime refusal_level: std.log.Level,
) Error!void {
    assert(card.n_layers <= limits.max_layers);
    assert(q.indexer.group >= 1);

    const e = q.engram;
    const keys: kv_budget.KvShape.GroupKeys = .{
        .key_width = q.indexer.key_width,
        .group = q.indexer.group,
    };
    // The stream and engram checks keep both factors inside 32 bits, so only the f32 width can
    // pass 64 bits. A saturated product passes the layer limit.
    const taps: u64 = @as(u64, e.conv_kernel - 1) * e.convDilation();
    const state: u64 = @as(u64, q.streams) * card.embedding_length;
    assert(taps <= std.math.maxInt(u32));
    assert(state <= std.math.maxInt(u32));
    const history: u64 = @as(u64, e.ngram_size - 1) * @sizeOf(u32);
    const engram_bytes = (taps * state *| @sizeOf(f32)) +| history;

    var fixed: [limits.max_layers]u64 = undefined;
    for (fixed[0..card.n_layers], 0..) |*bytes, li| {
        const layer: u32 = @intCast(li);
        if (q.isAttention(layer)) {
            bytes.* = keys.openBytes();
        } else {
            const engram: u64 = if (e.layers.isSet(layer)) engram_bytes else 0;
            bytes.* = card_gdn.slotStateBytes(gdn) +| engram;
        }
    }
    try checkLayerBytes(
        file,
        refusal_level,
        "recurrent, engram, and open group state a slot",
        fixed[0..card.n_layers],
        limits.max_fixed_state_bytes_per_layer,
        limits.max_fixed_state_bytes,
    );

    // The open group check above keeps the key width under 2^28 for a group of 2 or more, so the
    // group key count of a position fits 32 bits.
    const row_pair: u64 = 2 * dtype.KvDtype.f32.rowBytes(card.n_kv_heads * card.head_dim);
    var per_token: [limits.max_layers]u64 = undefined;
    for (per_token[0..card.n_layers], 0..) |*bytes, li| {
        const layer: u32 = @intCast(li);
        bytes.* = if (q.isAttention(layer)) row_pair + keys.bytesPerToken() else 0;
    }
    try checkLayerBytes(
        file,
        refusal_level,
        "KV rows and group keys a token",
        per_token[0..card.n_layers],
        kv_budget.max_kv_bytes_per_token,
        kv_budget.max_kv_bytes_per_token,
    );
}
