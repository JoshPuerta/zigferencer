//! Role. The draft state of a fused runner as pure sizes and offsets: the kept GDN inputs of a
//! verify run, the hidden rows, and the device bytes of the whole draft state.
//!
//! Kept inputs. A verify run keeps the `qkv`, `z`, `alpha`, and `beta` rows of its draft rows for
//! each recurrent layer, because a partial commit steps those rows again on the slabs of the slot.
//! One device buffer holds them. Each recurrent layer owns one region for each of the four
//! activations, and a region holds one row for each draft row. A replay set binds each region at
//! its offset, so each region starts at a multiple of `region_align`.
//!
//! Hidden rows. One device buffer holds `1 + draft_rows` rows for each slot, then the output row
//! of the last draft step.
//!
//! Draft bytes. `DraftVram` names each device allocation that drafting adds to a runner. The
//! runner checks its allocations against it at init, and the VRAM preflight adds its total to the
//! plan. So the boot line and the refusal name the bytes that the runner holds.
//!
//! Comptime. `vram` takes the decoder layer file, whose rules size each term.
//!
//! This file touches no device, so a CPU test proves the layout and the bytes.

const std = @import("std");
const dtype = @import("../../core/dtype.zig");
const limits = @import("../../core/limits.zig");
const loader = @import("../../io/gguf/loader.zig");
const layer_kernels = @import("../layer_kernels.zig");
const tensor_lookup = @import("../tensor_lookup.zig");

const Activation = layer_kernels.Activation;
const assert = std.debug.assert;

// -- constants --------------------------------------------------------------

/// The GDN inputs that a verify run keeps, in the order of their regions.
pub const kept_acts = [_]Activation{ .qkv, .z, .alpha, .beta };

/// The alignment of each kept region. The required limits of the Vulkan specification bound
/// `minStorageBufferOffsetAlignment` at 256 bytes, so a multiple of 256 is a descriptor offset
/// that every device takes.
pub const region_align: u64 = 256;

// -- types ------------------------------------------------------------------

/// Where the kept inputs of each recurrent layer sit in their device buffer.
pub const KeptLayout = struct {
    /// The draft rows that each region holds.
    rows: u32,
    /// The f32 elements of one row of each kept activation, in `kept_acts` order.
    widths: [kept_acts.len]u32,
    /// The byte offset of each region in the bytes of one layer.
    offsets: [kept_acts.len]u64,
    /// The bytes of one recurrent layer, a multiple of `region_align`.
    layer_bytes: u64,

    pub fn init(widths: *const std.EnumArray(Activation, u32), rows: u32) KeptLayout {
        assert(rows >= 1);
        assert(rows <= limits.max_draft_rows);

        var self: KeptLayout = .{
            .rows = rows,
            .widths = undefined,
            .offsets = undefined,
            .layer_bytes = 0,
        };
        for (kept_acts, &self.widths, &self.offsets) |act, *width, *offset| {
            width.* = widths.get(act);
            assert(width.* >= 1);
            offset.* = self.layer_bytes;
            const bytes = @as(u64, rows) * width.* * @sizeOf(f32);
            self.layer_bytes += std.mem.alignForward(u64, bytes, region_align);
        }

        assert(self.layer_bytes % region_align == 0);
        return self;
    }

    /// The bytes of one row of the kept activation `act`, an index of `kept_acts`.
    pub fn rowBytes(self: *const KeptLayout, act: usize) u64 {
        return @as(u64, self.widths[act]) * @sizeOf(f32);
    }

    /// The bytes that the rows of one region hold. The padding after them holds nothing.
    pub fn regionBytes(self: *const KeptLayout, act: usize) u64 {
        return self.rows * self.rowBytes(act);
    }

    /// The byte offset of the region of `act` in the recurrent layer `gdn_index`.
    pub fn regionOffset(self: *const KeptLayout, gdn_index: u32, act: usize) u64 {
        const offset = gdn_index * self.layer_bytes + self.offsets[act];
        assert(offset % region_align == 0);
        return offset;
    }

    /// The bytes of the buffer of `n_gdn` recurrent layers.
    pub fn totalBytes(self: *const KeptLayout, n_gdn: u32) u64 {
        return n_gdn * self.layer_bytes;
    }
};

/// The device bytes that drafting adds to a fused runner. Zero in every field: drafting off.
pub const DraftVram = struct {
    /// The weights of the next-token block.
    block_weights: u64 = 0,
    /// The KV regions of the block, for every slot at the window.
    block_kv: u64 = 0,
    /// The pair rows of the step scratch.
    pair: u64 = 0,
    /// The hidden rows of every slot, and the output row of a draft step.
    hidden: u64 = 0,
    /// One set of draft slabs: the recurrent state of one slot.
    slabs: u64 = 0,
    /// The kept GDN inputs of the draft rows.
    kept_inputs: u64 = 0,
    /// The logits rows of the draft rows of a verify run.
    logits: u64 = 0,

    pub fn total(self: DraftVram) u64 {
        return self.block_weights + self.block_kv + self.pair + self.hidden + self.slabs +
            self.kept_inputs + self.logits;
    }
};

// -- api --------------------------------------------------------------------

/// The hidden rows of a runner of `n_slots` slots: `1 + draft_rows` rows for each slot, then the
/// output row of the last draft step.
pub fn hiddenRows(n_slots: u32, draft_rows: u32) u32 {
    assert(n_slots >= 1);
    assert(draft_rows >= 1);
    assert(draft_rows <= limits.max_draft_rows);

    return n_slots * (1 + draft_rows) + 1;
}

/// The recurrent layers of the model of `card` in the family `Family`.
pub fn recurrentLayers(comptime Family: type, card: *const loader.ModelCard) u32 {
    var n_gdn: u32 = 0;
    var layer: u32 = 0;
    while (layer < card.n_layers) : (layer += 1) {
        if (Family.kvIndex(card, 0, layer) == null) {
            n_gdn += 1;
        }
    }

    return n_gdn;
}

/// The weight bytes of the first next-token block of a file, the block at the index `n_layers`.
pub fn blockWeightBytes(refs: []const loader.TensorRef, n_layers: u32) u64 {
    var total: u64 = 0;
    for (refs) |*r| {
        const index = tensor_lookup.blockIndex(r.name) orelse continue;
        if (index == n_layers) {
            total += r.tensor.data.len;
        }
    }

    return total;
}

/// The device bytes of the draft state of a whole-model fused runner of `Family` with
/// `draft_rows` draft rows and a step scratch of `rows_max` rows. A file with no next-token block
/// holds the draft state of a verify run alone.
pub fn vram(
    comptime Family: type,
    loaded: *const loader.Loaded,
    kv_dtype: dtype.KvDtype,
    n_slots: u32,
    window: u32,
    draft_rows: u32,
    rows_max: u32,
) DraftVram {
    assert(n_slots >= 1);
    assert(window >= 1);
    assert(rows_max >= 1);
    assert(draft_rows <= limits.max_draft_rows);
    if (draft_rows == 0) return .{};

    const card = &loaded.card;
    const f32_bytes: u64 = @sizeOf(f32);
    var out: DraftVram = .{ .logits = @as(u64, draft_rows) * card.vocab_size * f32_bytes };

    const n_gdn = recurrentLayers(Family, card);
    if (n_gdn > 0) {
        const elems = Family.recurrentElems(card);
        var widths: std.EnumArray(Activation, u32) = undefined;
        for (std.enums.values(Activation)) |act| {
            widths.set(act, Family.activationWidth(card, act));
        }

        out.slabs = n_gdn * (@as(u64, elems.state) + elems.conv) * f32_bytes;
        out.kept_inputs = KeptLayout.init(&widths, draft_rows).totalBytes(n_gdn);
    }

    if (layer_kernels.hasNextTokenBlock(Family, card)) {
        const d: u64 = card.embedding_length;
        const row: u64 = kv_dtype.rowBytes(card.n_kv_heads * card.head_dim);
        const pair_width: u64 = Family.weightDims(card, .nextn_eh_proj)[0];
        out.block_weights = blockWeightBytes(loaded.tensors, card.n_layers);
        out.block_kv = @as(u64, n_slots) * window * 2 * row;
        out.pair = rows_max * pair_width * f32_bytes;
        out.hidden = hiddenRows(n_slots, draft_rows) * d * f32_bytes;
    }

    return out;
}

// -- tests ------------------------------------------------------------------

const testing = std.testing;
const qwen_layer = @import("../qwen_layer.zig");
const llama_layer = @import("../llama_layer.zig");
const test_fakes = @import("../testing/test_fakes.zig");

test "KeptLayout: the regions are aligned, apart, and in layer order" {
    const card = test_fakes.testCard(.qwen35);
    var widths: std.EnumArray(Activation, u32) = undefined;
    for (std.enums.values(Activation)) |act| {
        widths.set(act, qwen_layer.activationWidth(&card, act));
    }

    var rows: u32 = 1;
    while (rows <= limits.max_draft_rows) : (rows += 1) {
        const layout: KeptLayout = .init(&widths, rows);
        const n_gdn = recurrentLayers(qwen_layer, &card);
        var end: u64 = 0;
        var g: u32 = 0;
        while (g < n_gdn) : (g += 1) {
            for (kept_acts, 0..) |act, a| {
                const offset = layout.regionOffset(g, a);
                try testing.expect(offset >= end);
                try testing.expectEqual(@as(u64, 0), offset % region_align);
                const bytes = @as(u64, rows) * widths.get(act) * @sizeOf(f32);
                try testing.expectEqual(bytes, layout.regionBytes(a));
                end = offset + bytes;
            }
        }

        try testing.expect(end <= layout.totalBytes(n_gdn));
        try testing.expect(layout.totalBytes(n_gdn) - end < region_align);
    }

    // The anchor card holds 18 recurrent layers, and `alpha` and `beta` hold 16 values in a row.
    try testing.expectEqual(@as(u32, 18), recurrentLayers(qwen_layer, &card));
    const one: KeptLayout = .init(&widths, 1);
    try testing.expectEqual(@as(u64, 64), one.regionBytes(2));
    try testing.expectEqual(@as(u64, region_align), one.offsets[3] - one.offsets[2]);
}

test "vram: drafting off holds nothing, and a block adds its weights, its KV, and its rows" {
    const data align(@alignOf(f32)) = [_]u8{0} ** 64;
    const tensor: @import("../../core/tensor.zig").Tensor = .{
        .dtype = .f32,
        .n_dims = 1,
        .shape = .{ 4, 0, 0, 0 },
        .byte_stride = .{ 16, 0, 0, 0 },
        .data = data[0..16],
    };
    var refs = [_]loader.TensorRef{
        .{ .name = "blk.23.attn_norm.weight", .tensor = tensor },
        .{ .name = "blk.24.attn_norm.weight", .tensor = tensor },
        .{ .name = "blk.24.nextn.enorm.weight", .tensor = tensor },
        .{ .name = "blk.25.attn_norm.weight", .tensor = tensor },
        .{ .name = "output_norm.weight", .tensor = tensor },
    };
    var loaded: loader.Loaded = undefined;
    loaded.card = test_fakes.testCard(.qwen35);
    loaded.tensors = &refs;
    try testing.expectEqual(DraftVram{}, vram(qwen_layer, &loaded, .f32, 2, 512, 0, 128));

    // A file with no block holds the state of a verify run: the slabs, the kept inputs, and the
    // logits rows. The slabs are the fixed state of one slot.
    const plain = vram(qwen_layer, &loaded, .f16, 2, 512, 3, 128);
    const elems = qwen_layer.recurrentElems(&loaded.card);
    try testing.expectEqual(@as(u64, 18) * (elems.state + elems.conv) * 4, plain.slabs);
    try testing.expectEqual(@as(u64, 3 * 248_320 * 4), plain.logits);
    try testing.expect(plain.kept_inputs > 0);
    try testing.expectEqual(plain.slabs + plain.kept_inputs + plain.logits, plain.total());

    // A block adds the weights of the block at `n_layers` alone, one KV layer, the pair rows, and
    // the hidden rows. A wider KV dtype doubles the block KV and moves nothing else.
    loaded.card.nextn_layers = 1;
    const block = vram(qwen_layer, &loaded, .f16, 2, 512, 3, 128);
    try testing.expectEqual(@as(u64, 32), block.block_weights);
    try testing.expectEqual(@as(u64, 2 * 512 * 2 * 512 * 2), block.block_kv);
    try testing.expectEqual(@as(u64, 128 * 4096 * 4), block.pair);
    try testing.expectEqual(@as(u64, (2 * 4 + 1) * 2048 * 4), block.hidden);
    try testing.expectEqual(plain.slabs, block.slabs);
    const wide = vram(qwen_layer, &loaded, .f32, 2, 512, 3, 128);
    try testing.expectEqual(2 * block.block_kv, wide.block_kv);
    try testing.expectEqual(block.total() + block.block_kv, wide.total());

    // A family without recurrent state and without a block holds the logits rows alone.
    loaded.card = test_fakes.testCard(.llama);
    const llama = vram(llama_layer, &loaded, .f32, 1, 512, 2, 128);
    try testing.expectEqual(llama.logits, llama.total());
}
