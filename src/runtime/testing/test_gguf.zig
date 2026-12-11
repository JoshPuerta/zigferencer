//! Role. A tiny valid GGUF file of each family, written in memory for the tests. Every width is a
//! small multiple of the Q8_0 block, so the CPU runner builds on the file and runs a step.
//!
//! Fields. The writer records the byte offset of each number that a test can change in place: the
//! integer and float card values, the token ids, every string length, the token counts, and the
//! dtype, dimension count, dims, and data offset of each tensor. A change keeps the tensor data
//! where the original layout put it.
//!
//! Comptime. `build` takes the family at comptime, so each weight name format is a comptime
//! string.
//!
//! Data. The Q8_0 matrices hold small quants under one scale, and the vectors hold values that
//! keep the forward pass finite: unit norms, a negative GDN decay, and a small conv tap.
//!
//! Next-token block. A Qwen file can hold one block after the trunk, as a multi-token prediction
//! file does. The block holds the roles of `next_token_weights`. Its matrices hold the closed form
//! of the trunk matrices at the element index plus a salt of each role. They hold it in Q4_0 or
//! Q8_0 blocks under the same scale, so both dtypes hold the same values. Each norm weight of the
//! block holds its own value. So a swap of two block weights changes the output, and the trunk
//! keeps the values of a file without a block. A rotated twin keeps the block primal, because the
//! rotation folds no block matrix.
//!
//! Rotated twin. With a Hadamard block, the Qwen file holds the same model in the rotated basis.
//! Each folded matrix is `W * P' * D * H` in f32, where P regroups the GDN value heads of `ssm_out`
//! and is the identity elsewhere. The table holds `H * D * e` for each primal entry e. The fold
//! runs in f64 over the exact primal values, so each stored value has one f32 rounding. With
//! `folded_dtype = .q8_0` or `.q2_0` each folded matrix rounds again into blocks of that quant.
//! That file is no longer the plain model, so a test compares two runners on it. With
//! `ssm_gate_dtype = .f32` the two GDN gate projections hold their Q8_0 values as F32, the dtypes
//! of a file with Q2_0 weights.
//!
//! Inkling-2 file. `buildInkling` writes a file of the Inkling-2 family with the weight roles and
//! dims of `inkling/weights.zig`, so the file and the weight check share one table.
//!
//! Qwen4 file. `buildQwen4` writes the Qwen4 family at tiny widths with every role of
//! `qwen4/weights.zig`, the dtypes of each kind of the real file, and one tensor of a next-token
//! block. With two shards the engram table lies alone in the second file, as in the real model,
//! and the split keys hold the types of the real file. The engram table is IQ4_NL by default.
//! `table_dtype` writes it as BF16 or as f32 with the same values, so the two files differ in the
//! table dtype alone.
//!
//! Device-shaped Qwen4 file. `buildQwen4Device` writes the card of `qwen4DeviceCard` with the
//! quant types of the real file: Q8_0 matrices, an F32 router, BF16 and F16 engram weights, a Q6_K
//! head, and K-quant experts. Its widths keep the shape rules of the device kernels: 4 streams, a
//! mix rank of 256, a width of 256, a GDN head of 128, and expert widths of whole K-quant blocks.
//! Layers 0 and 1 hold Q4_K gate and up experts with Q5_K down experts, layers 2 and 3 hold Q4_K
//! and Q6_K, and layers 4 and 5 hold Q5_K and Q6_K, so each frame class of the real file occurs.
//!
//! Device shape. `Shape.device` holds the widths that the GPU kernels and the GPU rotation take:
//! a head of 256, a GDN head of 128, and every rotated width a multiple of 1024. Its three sign
//! widths differ, so a wrong sign vector changes the output.

const std = @import("std");
const dtype = @import("../../core/dtype.zig");
const loader = @import("../../io/gguf/loader.zig");
const limits = @import("../../core/limits.zig");
const layer_kernels = @import("../layer_kernels.zig");
const tensor_lookup = @import("../tensor_lookup.zig");
const inkling_weights = @import("../inkling/weights.zig");
const qwen4_weights = @import("../qwen4/weights.zig");
const Allocator = std.mem.Allocator;

const Weight = layer_kernels.Weight;

// -- constants --------------------------------------------------------------

/// The tokens of every file. The step reads token 0, the BOS id.
pub const tokens = [_][]const u8{ "a", "b", "c", "d", "e", "f", "g", "h" };

/// The data alignment of the file, the GGUF default.
pub const alignment = 32;

/// The GGUF value type ids that the writer uses.
const type_u16: u32 = 2;
const type_u32: u32 = 4;
const type_i32: u32 = 5;
const type_f32: u32 = 6;
const type_bool: u32 = 7;
const type_string: u32 = 8;
const type_array: u32 = 9;
const type_u64: u32 = 10;

/// The f16 bits of 1/128, the scale of every Q8_0 block.
const q8_scale_bits: u16 = 0x2000;

/// The most tensors of a file: two trunk layers of at most 14 weights each, one next-token block
/// of at most 15, and the three model tensors.
const tensors_max = 2 * 14 + 15 + 3;

/// The f16 bits of 1/128, the scale of every Q4_0 block.
const q4_scale_bits: u16 = 0x2000;

/// The tokens of the Inkling-2 file, and the rows of its token table and head. The rows past the
/// tokens pad the tables, as in the real file.
pub const inkling_vocab_rows = 2 * tokens.len;

/// The physical layers of the Inkling-2 file.
const inkling_layers = 8;

/// The f16 bits of the block scales: 2^-10 for most formats, 2^-11 for the Q4_K minimum, and
/// 2^-6 for Q2_0, whose codes span 4 levels.
const scale_2_10: u16 = 0x1400;
const scale_2_11: u16 = 0x1000;
const scale_2_6: u16 = 0x2400;

// -- types ------------------------------------------------------------------

/// One number of the file that a test can change in place.
pub const Field = struct {
    offset: usize,
    /// The width in bytes, 4 or 8. Every field is little endian.
    width: u8,
    /// The bits of the value. A float field holds the bits of an f32.
    value: u64,
    kind: Kind,
    group: Group,

    pub const Kind = enum { int, float, length, offset };
    pub const Group = enum { card, tokenizer, tensor };
};

/// The shape choices of one file.
pub const Options = struct {
    /// The next-token blocks after the trunk. The file then states `nextn_predict_layers`.
    nextn_layers: u32 = 0,
    /// The dtype of the matrices of the next-token block.
    nextn_dtype: NextnDtype = .q4_0,
    /// The block of the Hadamard rotation of a Qwen file. Null: the file holds primal weights.
    hadamard_block: ?u32 = null,
    /// The dtype of the folded matrices of a rotated twin.
    folded_dtype: FoldedDtype = .f32,
    /// The dtype of `ssm_alpha` and `ssm_beta` of a Qwen file, which no file folds.
    ssm_gate_dtype: GateDtype = .q8_0,
    shape: Shape = .small,
};

pub const FoldedDtype = enum { f32, q8_0, q2_0 };

/// The dtype of the head of an Inkling file. A Q8_0 head has a CPU kernel and no GPU kernel.
pub const InklingHeadDtype = enum { q6_k, q8_0 };

pub const GateDtype = enum { q8_0, f32 };

pub const NextnDtype = enum { q4_0, q8_0 };

/// The widths of the file. `small` runs a CPU step fast. `device` is a Qwen file that the GPU
/// kernels take.
pub const Shape = enum { small, device };

/// The bytes of one file and its changeable fields. The arena owns both.
pub const Built = struct {
    bytes: []align(alignment) u8,
    fields: []const Field,
};

/// One tensor of the file before the write.
const Spec = struct {
    name: []const u8,
    dims: [2]u32,
    dtype: dtype.GgmlType,
    fill: f32,
    /// The f32 data of a folded tensor. Null: the data follows the dtype and `fill`.
    values: ?[]const f32 = null,
    /// The offset of the element index in the closed form of a matrix. Zero outside the block.
    salt: usize = 0,
    /// A weight of the next-token block, which the rotated twin keeps primal.
    next_token: bool = false,
};

/// The little-endian writes of the file, and the record of each changeable field.
const Writer = struct {
    arena: Allocator,
    out: *std.ArrayList(u8),
    fields: *std.ArrayList(Field),
    /// The group of the fields that the writes record now.
    group: *Field.Group,

    fn int(self: Writer, comptime T: type, v: T) !void {
        var buf: [@sizeOf(T)]u8 = undefined;
        std.mem.writeInt(T, &buf, v, .little);
        try self.out.appendSlice(self.arena, &buf);
    }

    /// Write an integer and record it as a field of `kind`.
    fn field(self: Writer, comptime T: type, v: T, kind: Field.Kind) !void {
        try self.fields.append(self.arena, .{
            .offset = self.out.items.len,
            .width = @sizeOf(T),
            .value = v,
            .kind = kind,
            .group = self.group.*,
        });
        try self.int(T, v);
    }

    /// Pad the file to the next aligned offset.
    fn pad(self: Writer) !void {
        const len = self.out.items.len;
        try self.out.appendNTimes(self.arena, 0, std.mem.alignForward(usize, len, alignment) - len);
    }

    fn string(self: Writer, s: []const u8) !void {
        try self.field(u64, s.len, .length);
        try self.out.appendSlice(self.arena, s);
    }

    fn key(self: Writer, name: []const u8, value_type: u32) !void {
        try self.string(name);
        try self.int(u32, value_type);
    }

    fn keyU32(self: Writer, name: []const u8, v: u32) !void {
        try self.key(name, type_u32);
        try self.field(u32, v, .int);
    }

    fn keyF32(self: Writer, name: []const u8, v: f32) !void {
        try self.key(name, type_f32);
        try self.field(u32, @bitCast(v), .float);
    }

    fn keyString(self: Writer, name: []const u8, v: []const u8) !void {
        try self.key(name, type_string);
        try self.string(v);
    }

    fn keyBool(self: Writer, name: []const u8, v: bool) !void {
        try self.key(name, type_bool);
        try self.out.append(self.arena, @intFromBool(v));
    }

    fn keyI32s(self: Writer, name: []const u8, v: []const i32) !void {
        try self.key(name, type_array);
        try self.int(u32, type_i32);
        try self.int(u64, v.len);
        for (v) |x| {
            try self.int(i32, x);
        }
    }

    fn keyU16(self: Writer, name: []const u8, v: u16) !void {
        try self.key(name, type_u16);
        try self.int(u16, v);
    }

    fn keyI32(self: Writer, name: []const u8, v: i32) !void {
        try self.key(name, type_i32);
        try self.int(i32, v);
    }

    fn keyBools(self: Writer, name: []const u8, v: []const bool) !void {
        try self.key(name, type_array);
        try self.int(u32, type_bool);
        try self.int(u64, v.len);
        for (v) |x| {
            try self.out.append(self.arena, @intFromBool(x));
        }
    }

    fn keyU64s(self: Writer, name: []const u8, v: []const u64) !void {
        try self.key(name, type_array);
        try self.int(u32, type_u64);
        try self.int(u64, v.len);
        for (v) |x| {
            try self.int(u64, x);
        }
    }

    fn keyStrings(self: Writer, name: []const u8, v: []const []const u8) !void {
        try self.key(name, type_array);
        try self.int(u32, type_string);
        try self.int(u64, v.len);
        for (v) |x| {
            try self.string(x);
        }
    }
};

/// The shard choices of a Qwen4 file and the split keys of its second shard. A changed key makes
/// a file that the loader refuses.
pub const Qwen4Options = struct {
    /// 2: the engram table lies alone in a second file. 1: one file without split keys.
    shards: u32 = 2,
    /// The `split.no` of the second shard.
    second_no: u16 = 1,
    /// The `split.count` of the second shard.
    second_count: u16 = 2,
    /// The `split.tensors.count` of the second shard. Null: the true count.
    second_tensors: ?i32 = null,
    /// The second shard also holds the token table, a name of the first shard.
    repeat_name: bool = false,
    /// The dtype of the engram table. The BF16 and the f32 table hold the same values.
    table_dtype: TableDtype = .iq4_nl,
    /// True: every `indexer.k_proj` value is zero, so every group key is zero and every score
    /// ties at zero. The tie rule then decides each selection.
    index_keys_zero: bool = false,
    /// The device-shaped file takes the card of `qwen4SparseCard` with this budget, so a device
    /// runner reaches the sparse attention. Null: the card of `qwen4DeviceCard`.
    sparse: ?SparseBudget = null,
};

/// The indexer budget of the sparse device-shaped file. `short` is 260 positions, the least whole
/// count of groups past one attention split. `model` is 2048 positions, the Qwen4 value.
pub const SparseBudget = enum(u32) { short = 260, model = 2048 };

/// The dtypes of the engram table of the Qwen4 file.
pub const TableDtype = enum { iq4_nl, bf16, f32 };

/// The two Qwen4 files: the tiny CPU file and the device-shaped file.
const Qwen4Shape = enum { tiny, device };

/// One tensor of the Qwen4 file before the write.
const Qwen4Spec = struct {
    name: []const u8,
    /// The dims, first dim first. A trailing 0 is an absent dim.
    dims: [3]u64,
    dtype: dtype.GgmlType,
    /// The value class of an f32 tensor, and its sign.
    fill: FillKind = .query,
    negative: bool = false,
    /// An f32 tensor holds the values of the BF16 form of the tensor, so both forms are equal.
    bf16_values: bool = false,
    /// Every value is zero.
    zero: bool = false,
};

/// The split keys of one Qwen4 shard, and whether it is the first shard, which holds the card.
const ShardKeys = struct { no: u16, count: u16, tensors: i32, first: bool, split_keys: bool };

/// The value class of an f32 tensor of the Inkling-2 file.
const FillKind = enum { norm, scale, conv, bias_table, query, selection_bias, router, quant };

/// One tensor of the Inkling-2 file before the write.
const InklingSpec = struct {
    name: []const u8,
    /// The dims, first dim first. A trailing 0 is an absent dim.
    dims: [3]u32,
    dtype: dtype.GgmlType,
    fill: FillKind,
};

// -- api --------------------------------------------------------------------

/// The card of the file of `arch`. Two layers, and the Qwen interval of 2 makes layer 1 full. The
/// Qwen widths differ from the embedding width as in the larger models: q is 64 wide, the GDN
/// value is 96 wide, and each key head serves three value heads.
pub fn card(comptime arch: loader.Arch) loader.ModelCard {
    return cardOf(arch, .small);
}

/// The card of the file of `arch` at `shape`. The device shape holds 8 GDN key heads of 3 value
/// heads each, so a block of 1024 values holds 8 value heads of more than one key head.
pub fn cardOf(comptime arch: loader.Arch, shape: Shape) loader.ModelCard {
    var c: loader.ModelCard = .{
        .arch = arch,
        .architecture = @tagName(arch),
        .n_layers = 2,
        .n_heads = 2,
        .n_kv_heads = 1,
        .head_dim = 16,
        .embedding_length = 32,
        .feed_forward_length = 64,
        .context_length = 64,
        .vocab_size = tokens.len,
        .rope_freq_base = 10000.0,
        .rope_dim_count = 8,
        .rms_norm_eps = 1e-6,
        .bos_token_id = 0,
        .eos_token_id = 1,
        .chat_template = "",
    };
    if (arch == .qwen35) {
        c.n_heads = 4;
        c.gdn = .{
            .conv_kernel = 4,
            .state_size = 16,
            .group_count = 2,
            .inner_size = 96,
            .time_step_rank = 6,
            .full_attention_interval = 2,
        };
    }

    if (shape == .small) return c;

    std.debug.assert(arch == .qwen35);
    c.n_heads = 8;
    c.n_kv_heads = 2;
    c.head_dim = 256;
    c.embedding_length = 1024;
    c.feed_forward_length = 2048;
    c.gdn.?.state_size = 128;
    c.gdn.?.group_count = 8;
    c.gdn.?.time_step_rank = 24;
    c.gdn.?.inner_size = 3072;
    return c;
}

/// Write the file of the layer family `Family`. Llama ties its head and holds rope factors. Qwen
/// holds its own head.
pub fn build(arena: Allocator, comptime Family: type, options: Options) !Built {
    std.debug.assert(options.nextn_layers <= 1);
    if (options.nextn_layers > 0) {
        std.debug.assert(Family.next_token_weights.len > 0);
    }
    if (options.hadamard_block != null) {
        std.debug.assert(Family.arch == .qwen35);
    }
    if (options.folded_dtype != .f32) {
        std.debug.assert(options.hadamard_block != null);
    }
    if (options.ssm_gate_dtype != .q8_0) {
        std.debug.assert(Family.arch == .qwen35);
    }

    var c = cardOf(Family.arch, options.shape);
    c.nextn_layers = options.nextn_layers;
    var out: std.ArrayList(u8) = .empty;
    var fields: std.ArrayList(Field) = .empty;
    var group: Field.Group = .card;
    const w: Writer = .{ .arena = arena, .out = &out, .fields = &fields, .group = &group };

    // Collect the tensors.
    var specs: [tensors_max]Spec = undefined;
    const n_specs = try tensorSpecs(arena, Family, &c, options.nextn_dtype, &specs);
    if (options.ssm_gate_dtype == .f32) {
        try widenGates(arena, specs[0..n_specs]);
    }
    const folded = if (options.hadamard_block) |b|
        try foldSpecs(arena, &c, specs[0..n_specs], b, options.folded_dtype)
    else
        &.{};

    // Write the header and the card.
    const p = @tagName(Family.arch);
    // Eleven card keys and five tokenizer keys, then the six GDN keys of Qwen, then the next-token
    // key.
    const n_nextn_kvs: u64 = if (c.nextn_layers > 0) 1 else 0;
    const n_rotation_kvs: u64 = if (options.hadamard_block != null) hadamard_keys else 0;
    const n_kvs: u64 = 16 + @as(u64, if (c.gdn != null) 6 else 0) + n_nextn_kvs + n_rotation_kvs;
    try out.appendSlice(arena, "GGUF");
    try w.int(u32, 3);
    try w.int(u64, n_specs);
    try w.int(u64, n_kvs);
    try w.keyString("general.architecture", p);
    try w.keyU32(p ++ ".block_count", c.n_layers + c.nextn_layers);
    if (c.nextn_layers > 0) {
        try w.keyU32(p ++ ".nextn_predict_layers", c.nextn_layers);
    }

    try w.keyU32(p ++ ".attention.head_count", c.n_heads);
    try w.keyU32(p ++ ".attention.head_count_kv", c.n_kv_heads);
    try w.keyU32(p ++ ".embedding_length", c.embedding_length);
    try w.keyU32(p ++ ".feed_forward_length", c.feed_forward_length);
    try w.keyU32(p ++ ".context_length", c.context_length);
    try w.keyU32(p ++ ".attention.key_length", c.head_dim);
    try w.keyU32(p ++ ".rope.dimension_count", c.rope_dim_count);
    try w.keyF32(p ++ ".rope.freq_base", c.rope_freq_base);
    try w.keyF32(p ++ ".attention.layer_norm_rms_epsilon", c.rms_norm_eps);
    if (c.gdn) |g| {
        try w.keyU32(p ++ ".ssm.conv_kernel", g.conv_kernel);
        try w.keyU32(p ++ ".ssm.state_size", g.state_size);
        try w.keyU32(p ++ ".ssm.group_count", g.group_count);
        try w.keyU32(p ++ ".ssm.inner_size", g.inner_size);
        try w.keyU32(p ++ ".ssm.time_step_rank", g.time_step_rank);
        try w.keyU32(p ++ ".full_attention_interval", g.full_attention_interval);
    }

    if (options.hadamard_block) |b| {
        try writeHadamardKeys(w, &c, b, folded);
    }

    // Write the tokenizer.
    group = .tokenizer;
    try w.key("tokenizer.ggml.tokens", type_array);
    try w.int(u32, type_string);
    try w.field(u64, tokens.len, .length);
    for (tokens) |t| {
        try w.string(t);
    }

    try w.key("tokenizer.ggml.token_type", type_array);
    try w.int(u32, type_i32);
    try w.field(u64, tokens.len, .length);
    for (tokens) |_| {
        try w.int(i32, 1);
    }

    try w.key("tokenizer.ggml.merges", type_array);
    try w.int(u32, type_string);
    try w.int(u64, 0);
    try w.keyU32("tokenizer.ggml.bos_token_id", c.bos_token_id);
    try w.keyU32("tokenizer.ggml.eos_token_id", c.eos_token_id);

    // Write the tensor table. Each tensor starts at an aligned offset of the data.
    group = .tensor;
    var offset: u64 = 0;
    for (specs[0..n_specs]) |s| {
        const n_dims: u32 = if (s.dims[1] == 0) 1 else 2;
        try w.string(s.name);
        try w.field(u32, n_dims, .int);
        for (s.dims[0..n_dims]) |d| {
            try w.field(u64, d, .int);
        }

        try w.field(u32, @intFromEnum(s.dtype), .int);
        try w.field(u64, offset, .offset);
        offset = std.mem.alignForward(u64, offset + specBytes(s), alignment);
    }

    // Write the data.
    try w.pad();
    for (specs[0..n_specs]) |s| {
        try writeData(w, s);
        try w.pad();
    }

    const bytes = try arena.alignedAlloc(u8, .fromByteUnits(alignment), out.items.len);
    @memcpy(bytes, out.items);
    return .{ .bytes = bytes, .fields = fields.items };
}

/// The value of every element of an f32 weight of the trunk. The GDN decay rate is negative, so a
/// step decays.
pub fn vectorFill(role: Weight) f32 {
    return switch (role) {
        .ssm_a => -1,
        .ssm_dt => 0,
        .ssm_conv1d => 0.25,
        else => 1,
    };
}

/// The value of every element of an f32 weight of the next-token block. Each norm holds its own
/// value, so a norm that reads another weight, or no weight, changes the output.
pub fn blockVectorFill(role: Weight) f32 {
    return switch (role) {
        .attn_norm => 1.25,
        .ffn_norm => 0.875,
        .attn_q_norm => 1.5,
        .attn_k_norm => 0.625,
        .nextn_enorm => 0.5,
        .nextn_hnorm => 2,
        .nextn_head_norm => 0.75,
        else => vectorFill(role),
    };
}

/// The salt of a matrix of the next-token block. The closed form repeats every 15 Q8_0 blocks,
/// and 37 is coprime to that period, so each role of the block holds other values.
pub fn blockSalt(role: Weight) usize {
    return (@as(usize, @intFromEnum(role)) + 1) * 37;
}

/// The value of element `e` of a Q8_0 or Q4_0 matrix with the salt `salt` that holds no folded
/// values. The trunk matrices have the salt 0.
pub fn matrixValue(salt: usize, e: usize) f32 {
    return @as(f32, @floatFromInt(quantAt(salt, e))) / 128.0;
}

/// The card of the tiny Inkling-2 file: 8 layers, a core of layers 2 to 5 for 3 laps, blocks
/// of 2 layers, a window of 8, and the odd layers global.
pub fn inklingCard() loader.ModelCard {
    // So the prologue, every lap, and the epilogue hold a global layer, and a global layer reads
    // messages. A global row past the relative extent of 6 reads the pad entry of its table.
    // A core of two blocks gives a lap past the first one previous block.
    var window_layers: std.bit_set.IntegerBitSet(limits.max_layers) = .initEmpty();
    for (0..inkling_layers) |layer| {
        window_layers.setValue(layer, layer % 2 == 0);
    }

    return .{
        .arch = .inkling2_loop,
        .architecture = "inkling2_loop",
        .n_layers = inkling_layers,
        .n_heads = 4,
        .n_kv_heads = 2,
        .head_dim = 32,
        .embedding_length = 256,
        .feed_forward_length = 64,
        .context_length = 64,
        .vocab_size = tokens.len,
        .rope_freq_base = 10000.0,
        .rope_dim_count = 0,
        .rms_norm_eps = 1e-6,
        .bos_token_id = 0,
        .eos_token_id = 1,
        .chat_template = "",
        .moe = .{
            .experts = 8,
            .experts_used = 3,
            .expert_ffn = 64,
            .weights_scale = 8.0,
            .situ_beta = 4.0,
            .situ_linear_beta = 25.0,
        },
        .inkling = .{
            .vocab_rows = inkling_vocab_rows,
            .sliding_window = 8,
            .window_layers = window_layers,
            .conv_taps = 4,
            .rel_rank = 4,
            .rel_extent = 6,
            .qk_clip = 6.0,
            .rel_clip = 2.0,
            .log_scale_floor = 4,
            .log_scale_alpha = 0.5,
            .softcap = 30.0,
            .loop = .{ .start = 2, .stop = 6, .laps = 3, .gate_rank = 32, .block = 2 },
        },
    };
}

/// Write the tiny Inkling-2 file of `inklingCard`, with the 7 weight types of the real file. The
/// quant blocks hold hashed bytes under one small scale, so every code of each format occurs.
pub fn buildInkling(arena: Allocator) !Built {
    return buildInklingHead(arena, .q6_k);
}

/// `buildInkling` with the head at `head_dtype`.
pub fn buildInklingHead(arena: Allocator, head_dtype: InklingHeadDtype) !Built {
    // F32 vectors and router, Q8_0 attention and loop matrices, a Q4_K token table, a Q6_K head,
    // IQ2_XXS `gate_up` experts, and Q2_0 (layers 0..2) and IQ4_NL (layers 3..7) `down` experts.
    const c = inklingCard();
    const k = c.inkling.?;
    var out: std.ArrayList(u8) = .empty;
    var fields: std.ArrayList(Field) = .empty;
    var group: Field.Group = .card;
    const w: Writer = .{ .arena = arena, .out = &out, .fields = &fields, .group = &group };

    var specs: std.ArrayList(InklingSpec) = .empty;
    try inklingSpecs(arena, &c, head_dtype, &specs);

    const p = "inkling2_loop";
    const n_kvs: u64 = 38;
    try out.appendSlice(arena, "GGUF");
    try w.int(u32, 3);
    try w.int(u64, specs.items.len);
    try w.int(u64, n_kvs);
    try w.keyString("general.architecture", p);
    try w.keyU32(p ++ ".block_count", c.n_layers);
    var heads: [inkling_layers]i32 = undefined;
    @memset(&heads, @intCast(c.n_heads));
    try w.keyI32s(p ++ ".attention.head_count", &heads);
    @memset(&heads, @intCast(c.n_kv_heads));
    try w.keyI32s(p ++ ".attention.head_count_kv", &heads);
    try w.keyU32(p ++ ".embedding_length", c.embedding_length);
    try w.keyU32(p ++ ".feed_forward_length", c.feed_forward_length);
    try w.keyU32(p ++ ".context_length", c.context_length);
    try w.keyU32(p ++ ".attention.key_length", c.head_dim);
    try w.keyU32(p ++ ".rope.dimension_count", c.rope_dim_count);
    try w.keyF32(p ++ ".attention.layer_norm_rms_epsilon", c.rms_norm_eps);
    try w.keyU32(p ++ ".vocab_size", k.vocab_rows);
    try w.keyU32(p ++ ".vocab_size_unpadded", c.vocab_size);
    try w.keyU32(p ++ ".attention.sliding_window", k.sliding_window);
    var pattern: [inkling_layers]bool = undefined;
    for (&pattern, 0..) |*b, layer| {
        b.* = !k.isGlobal(@intCast(layer));
    }
    try w.key(p ++ ".attention.sliding_window_pattern", type_array);
    try w.int(u32, type_bool);
    try w.int(u64, pattern.len);
    for (pattern) |b| {
        try w.out.append(arena, @intFromBool(b));
    }

    try w.keyU32(p ++ ".shortconv.l_cache", k.conv_taps);
    try w.keyU32(p ++ ".attention.relative_length", k.rel_rank);
    try w.keyU32(p ++ ".attention.relative_extent", k.rel_extent);
    try w.keyF32(p ++ ".attention.qk_clip", k.qk_clip);
    try w.keyF32(p ++ ".attention.relative_clip", k.rel_clip);
    try w.keyU32(p ++ ".attention.log_scale_floor", k.log_scale_floor);
    try w.keyF32(p ++ ".attention.log_scale_alpha", k.log_scale_alpha);
    try w.keyF32(p ++ ".final_logit_softcapping", k.softcap);
    try w.keyU32(p ++ ".expert_count", c.moe.?.experts);
    try w.keyU32(p ++ ".expert_used_count", c.moe.?.experts_used);
    try w.keyU32(p ++ ".expert_feed_forward_length", c.moe.?.expert_ffn);
    try w.keyF32(p ++ ".expert_weights_scale", c.moe.?.weights_scale);
    try w.keyF32(p ++ ".activation.situ_beta", c.moe.?.situ_beta);
    try w.keyF32(p ++ ".activation.situ_linear_beta", c.moe.?.situ_linear_beta);
    try w.keyU32(p ++ ".loop.start", k.loop.start);
    try w.keyU32(p ++ ".loop.end", k.loop.stop);
    try w.keyU32(p ++ ".loop.count", k.loop.laps);
    try w.keyU32(p ++ ".loop.gate_rank", k.loop.gate_rank);
    try w.keyU32(p ++ ".attn_res.block_size", k.loop.block);

    group = .tokenizer;
    try w.keyStrings("tokenizer.ggml.tokens", &tokens);
    try w.key("tokenizer.ggml.token_type", type_array);
    try w.int(u32, type_i32);
    try w.int(u64, tokens.len);
    for (tokens) |_| {
        try w.int(i32, 1);
    }

    try w.key("tokenizer.ggml.merges", type_array);
    try w.int(u32, type_string);
    try w.int(u64, 0);
    try w.keyU32("tokenizer.ggml.bos_token_id", c.bos_token_id);
    try w.keyU32("tokenizer.ggml.eos_token_id", c.eos_token_id);

    // The tensor table, then the data. Each tensor starts at an aligned offset.
    group = .tensor;
    var offset: u64 = 0;
    for (specs.items) |s| {
        const n_dims: u32 = if (s.dims[2] != 0) 3 else if (s.dims[1] != 0) 2 else 1;
        try w.string(s.name);
        try w.field(u32, n_dims, .int);
        for (s.dims[0..n_dims]) |d| {
            try w.field(u64, d, .int);
        }

        try w.field(u32, @intFromEnum(s.dtype), .int);
        try w.field(u64, offset, .offset);
        offset = std.mem.alignForward(u64, offset + inklingSpecBytes(s), alignment);
    }

    try w.pad();
    for (specs.items, 0..) |s, i| {
        try writeInklingData(w, s, i);
        try w.pad();
    }

    const bytes = try arena.alignedAlloc(u8, .fromByteUnits(alignment), out.items.len);
    @memcpy(bytes, out.items);
    return .{ .bytes = bytes, .fields = fields.items };
}

/// The engram hash arrays of the Qwen4 test card. The card borrows them.
const qwen4_multipliers = [_]u64{ 23, 1_000_003, 9_999_991 };
const qwen4_head_offsets = [_]u64{ 0, 3, 8, 15 };
const qwen4_head_rows = [_]u64{ 3, 5, 7, 11 };

/// The engram table rows of the Qwen4 file: the 26 head entries padded to a multiple of 32.
pub const qwen4_table_rows = 32;

/// The card of the Qwen4 file: four layers, layer 3 a sparse attention layer, layer 1 an engram
/// layer, and one next-token block.
pub fn qwen4Card() loader.ModelCard {
    var attention: std.bit_set.IntegerBitSet(limits.max_layers) = .initEmpty();
    attention.set(3);
    var engram_layers: std.bit_set.IntegerBitSet(limits.max_layers) = .initEmpty();
    engram_layers.set(1);
    return .{
        .arch = .qwen4exp,
        .architecture = "qwen4exp",
        .n_layers = 4,
        .nextn_layers = 1,
        .n_heads = 2,
        .n_kv_heads = 1,
        .head_dim = 16,
        .embedding_length = 32,
        .feed_forward_length = 8,
        .context_length = 64,
        .vocab_size = tokens.len,
        .rope_freq_base = 10000.0,
        .rope_dim_count = 8,
        .rms_norm_eps = 1e-6,
        .bos_token_id = 0,
        .eos_token_id = 1,
        .chat_template = "",
        .gdn = .{
            .conv_kernel = 4,
            .state_size = 8,
            .group_count = 2,
            .inner_size = 32,
            .time_step_rank = 4,
            .full_attention_interval = 4,
        },
        .moe = .{
            .experts = 4,
            .experts_used = 2,
            .expert_ffn = 8,
            .weights_scale = 1.0,
            .situ_beta = 0,
            .situ_linear_beta = 0,
            .router = .softmax,
            .activation = .silu,
            .shared_ffn = 8,
        },
        .qwen4 = .{
            .streams = 2,
            .mix_rank = 4,
            .rope_sections = .{ 2, 1, 1, 0 },
            .attention_layers = attention,
            .indexer = .{ .heads = 2, .key_width = 8, .budget = 8, .group = 4 },
            .engram = .{
                .layers = engram_layers,
                .ngram_size = 3,
                .heads_per_ngram = 2,
                .conv_kernel = 4,
                .eos_id = 0,
                .image_id = 1,
                .entry_width = 32,
                .multipliers = &qwen4_multipliers,
                .head_offsets = &qwen4_head_offsets,
                .head_rows = &qwen4_head_rows,
            },
        },
    };
}

/// The card of the device-shaped Qwen4 file: six layers, layers 2 and 5 attention layers, layer
/// 1 the engram layer, and no next-token block. The GDN interval of 3 places the attention layers.
pub fn qwen4DeviceCard() loader.ModelCard {
    var c = qwen4Card();
    var attention: std.bit_set.IntegerBitSet(limits.max_layers) = .initEmpty();
    attention.set(2);
    attention.set(5);
    c.n_layers = 6;
    c.nextn_layers = 0;
    // The context holds a row past one attention split, up to the dense bound of the card.
    c.context_length = 512;
    c.n_heads = 2;
    c.n_kv_heads = 1;
    c.head_dim = 256;
    c.embedding_length = 256;
    c.feed_forward_length = 256;
    c.rope_dim_count = 64;
    c.gdn = .{
        .conv_kernel = 4,
        .state_size = 128,
        .group_count = 2,
        .inner_size = 4 * 128,
        .time_step_rank = 4,
        .full_attention_interval = 3,
    };
    c.moe.?.experts = 8;
    c.moe.?.experts_used = 3;
    c.moe.?.expert_ffn = 256;
    c.moe.?.shared_ffn = 256;
    c.qwen4.?.streams = 4;
    c.qwen4.?.mix_rank = 256;
    c.qwen4.?.rope_sections = .{ 12, 10, 10, 0 };
    c.qwen4.?.attention_layers = attention;
    c.qwen4.?.indexer = .{ .heads = 2, .key_width = 128, .budget = 508, .group = 4 };
    c.qwen4.?.engram.entry_width = 64;
    return c;
}

/// The device-shaped card with an indexer that the device kernels take: 4 heads of 128, groups
/// of 4, and the budget `budget`. A row past `budget + 3` positions is sparse, and its selection
/// passes one attention split.
pub fn qwen4SparseCard(budget: SparseBudget) loader.ModelCard {
    var c = qwen4DeviceCard();
    // The context holds the groups of two chunks of the device selection past the budget.
    c.context_length = 2 * @max(1024, @intFromEnum(budget));
    c.qwen4.?.indexer = .{
        .heads = 4,
        .key_width = 128,
        .budget = @intFromEnum(budget),
        .group = 4,
    };
    return c;
}

/// Write the tiny Qwen4 model of `qwen4Card`, one `Built` per shard. The arena owns every file.
pub fn buildQwen4(arena: Allocator, options: Qwen4Options) ![]Built {
    return buildQwen4Of(arena, .tiny, options);
}

/// Write the device-shaped Qwen4 model of `qwen4DeviceCard`, one `Built` per shard. The arena owns
/// every file.
pub fn buildQwen4Device(arena: Allocator, options: Qwen4Options) ![]Built {
    return buildQwen4Of(arena, .device, options);
}

// -- helpers ----------------------------------------------------------------

fn buildQwen4Of(arena: Allocator, shape: Qwen4Shape, options: Qwen4Options) ![]Built {
    std.debug.assert(options.shards == 1 or options.shards == 2);
    const c = switch (shape) {
        .tiny => qwen4Card(),
        .device => if (options.sparse) |budget| qwen4SparseCard(budget) else qwen4DeviceCard(),
    };
    var specs: std.ArrayList(Qwen4Spec) = .empty;
    try qwen4Specs(arena, &c, shape, options, &specs);

    // The engram table is the last spec. With two shards it moves to the second file.
    const n_first = if (options.shards == 2) specs.items.len - 1 else specs.items.len;
    // A repeated name adds a tensor, so both shards state the larger count.
    const n_total: i32 = @intCast(specs.items.len + @intFromBool(options.repeat_name));
    const files = try arena.alloc(Built, options.shards);
    files[0] = try writeQwen4Shard(arena, &c, specs.items[0..n_first], .{
        .no = 0,
        .count = @intCast(options.shards),
        .tensors = n_total,
        .first = true,
        .split_keys = options.shards == 2,
    });
    if (options.shards == 1) return files;

    var second: std.ArrayList(Qwen4Spec) = .empty;
    if (options.repeat_name) {
        try second.append(arena, specs.items[0]);
    }
    try second.append(arena, specs.items[n_first]);
    files[1] = try writeQwen4Shard(arena, &c, second.items, .{
        .no = options.second_no,
        .count = options.second_count,
        .tensors = options.second_tensors orelse n_total,
        .first = false,
        .split_keys = true,
    });
    return files;
}

/// The tensors of the Qwen4 file in the order of the real file: the layers, one tensor of the
/// next-token block of the tiny file, the model tensors, and the engram table last.
fn qwen4Specs(
    arena: Allocator,
    c: *const loader.ModelCard,
    shape: Qwen4Shape,
    options: Qwen4Options,
    specs: *std.ArrayList(Qwen4Spec),
) !void {
    const q = c.qwen4.?;
    var layer: u32 = 0;
    while (layer < c.n_layers) : (layer += 1) {
        for (std.enums.values(qwen4_weights.Role)) |role| {
            if (!qwen4_weights.holds(c, role, layer)) continue;

            var buf: [tensor_lookup.role_name_bytes_max]u8 = undefined;
            const name = try arena.dupe(u8, qwen4_weights.roleName(&buf, role, layer));
            try specs.append(arena, .{
                .name = name,
                .dims = qwen4_weights.roleDims(c, role),
                .dtype = switch (shape) {
                    .tiny => qwen4Dtype(role),
                    .device => qwen4DeviceDtype(role, layer),
                },
                .fill = qwen4Fill(role),
                // The file holds `-exp(A_log)`, so every decay is below 1.
                .negative = role == .ssm_a,
                .zero = options.index_keys_zero and role == .indexer_k_proj,
            });
        }
    }

    const d: u64 = c.embedding_length;
    const state = q.streams * d;
    const device = shape == .device;
    if (c.nextn_layers > 0) {
        try specs.append(arena, .{
            .name = "blk.4.nextn.enorm.weight",
            .dims = .{ d, 0, 0 },
            .dtype = .f32,
        });
    }
    const mix_dtype: dtype.GgmlType = if (device) .q8_0 else .f32;
    const model = [_]Qwen4Spec{
        .{ .name = loader.embed_tensor, .dims = .{ d, c.vocab_size, 0 }, .dtype = .iq4_nl },
        .{
            .name = loader.head_tensor,
            .dims = .{ d, c.vocab_size, 0 },
            .dtype = if (device) .q6_k else .q8_0,
        },
        .{
            .name = qwen4_weights.output_mix_norm_tensor,
            .dims = .{ state, 0, 0 },
            .dtype = .f32,
            .fill = .norm,
        },
        .{
            .name = qwen4_weights.output_mix_down_tensor,
            .dims = .{ state, q.mix_rank, 0 },
            .dtype = mix_dtype,
        },
        .{
            .name = qwen4_weights.output_mix_up_tensor,
            .dims = .{ q.mix_rank, state, 0 },
            .dtype = mix_dtype,
        },
        .{
            .name = qwen4_weights.engram_table_tensor,
            .dims = .{ q.engram.entry_width, qwen4_table_rows, 0 },
            .dtype = switch (options.table_dtype) {
                .iq4_nl => .iq4_nl,
                .bf16 => .bf16,
                .f32 => .f32,
            },
            .bf16_values = true,
        },
    };
    try specs.appendSlice(arena, &model);
}

/// The dtype of a role in the Qwen4 file: BF16 for the indexer and engram projections, F16 for the
/// engram conv, and f32 for the rest, so each half widen of the real file occurs.
fn qwen4Dtype(role: qwen4_weights.Role) dtype.GgmlType {
    return switch (role) {
        .indexer_q_proj, .indexer_k_proj, .ple_key, .ple_value => .bf16,
        .ple_conv1d => .f16,
        else => .f32,
    };
}

/// The dtype of a role in the device-shaped Qwen4 file: the dtype of the real file, and the
/// expert quants of the frame class of `layer` (the header states the classes).
fn qwen4DeviceDtype(role: qwen4_weights.Role, layer: u32) dtype.GgmlType {
    const class = layer / 2;
    return switch (role) {
        .ffn_gate_exps, .ffn_up_exps => if (class < 2) .q4_k else .q5_k,
        .ffn_down_exps => if (class < 1) .q5_k else .q6_k,
        .ffn_gate_inp => .f32,
        else => {
            const tiny = qwen4Dtype(role);
            return if (role.kind() == .matrix and tiny == .f32) .q8_0 else tiny;
        },
    };
}

/// The value class of an f32 role of the Qwen4 file. A norm weight holds `1 + w` near 1, and a
/// conv weight and a decay take the small classes, so a step of the tiny model stays finite.
fn qwen4Fill(role: qwen4_weights.Role) FillKind {
    return switch (role) {
        .hc_attn_norm,
        .hc_ffn_norm,
        .ssm_norm,
        .attn_q_norm,
        .attn_k_norm,
        .indexer_q_norm,
        .indexer_k_norm,
        .ple_norm_key,
        .ple_norm_query,
        .ple_norm_conv,
        => .norm,
        .ssm_conv1d => .conv,
        .ssm_a => .scale,
        else => .query,
    };
}

fn writeQwen4Shard(
    arena: Allocator,
    c: *const loader.ModelCard,
    specs: []const Qwen4Spec,
    keys: ShardKeys,
) !Built {
    var out: std.ArrayList(u8) = .empty;
    var fields: std.ArrayList(Field) = .empty;
    var group: Field.Group = .card;
    const w: Writer = .{ .arena = arena, .out = &out, .fields = &fields, .group = &group };

    const card_keys: u64 = if (keys.first) 44 else 0;
    const split_keys: u64 = if (keys.split_keys) 3 else 0;
    try out.appendSlice(arena, "GGUF");
    try w.int(u32, 3);
    try w.int(u64, specs.len);
    try w.int(u64, card_keys + split_keys);
    if (keys.first) {
        try writeQwen4Card(w, c);
    }
    if (keys.split_keys) {
        try w.keyU16("split.no", keys.no);
        try w.keyU16("split.count", keys.count);
        try w.keyI32("split.tensors.count", keys.tensors);
    }

    // The tensor table, then the data. Each tensor starts at an aligned offset.
    group = .tensor;
    var offset: u64 = 0;
    for (specs) |sp| {
        const n_dims: u32 = if (sp.dims[2] != 0) 3 else if (sp.dims[1] != 0) 2 else 1;
        try w.string(sp.name);
        try w.field(u32, n_dims, .int);
        for (sp.dims[0..n_dims]) |d| {
            try w.field(u64, d, .int);
        }

        try w.field(u32, @intFromEnum(sp.dtype), .int);
        try w.field(u64, offset, .offset);
        offset = std.mem.alignForward(u64, offset + qwen4SpecBytes(sp), alignment);
    }

    try w.pad();
    for (specs, 0..) |sp, i| {
        try writeQwen4Data(w, sp, i);
        try w.pad();
    }

    const bytes = try arena.alignedAlloc(u8, .fromByteUnits(alignment), out.items.len);
    @memcpy(bytes, out.items);
    return .{ .bytes = bytes, .fields = fields.items };
}

/// The 44 metadata keys of the Qwen4 card, in the order of the real file where it has the key.
fn writeQwen4Card(w: Writer, c: *const loader.ModelCard) !void {
    const p = "qwen4exp";
    const q = c.qwen4.?;
    const g = c.gdn.?;
    const m = c.moe.?;
    const e = q.engram;
    const block_count = c.n_layers + c.nextn_layers;
    var recurrent: [8]bool = undefined;
    var ratios: [8]i32 = undefined;
    std.debug.assert(block_count <= recurrent.len);
    for (0..block_count) |layer| {
        // The next-token block is an attention block, as in the real file.
        const attention = layer >= c.n_layers or q.isAttention(@intCast(layer));
        recurrent[layer] = !attention;
        ratios[layer] = if (attention) @intCast(q.indexer.group) else 0;
    }

    var sections: [4]i32 = undefined;
    for (&sections, q.rope_sections) |*out, x| {
        out.* = @intCast(x);
    }

    try w.keyString("general.architecture", p);
    try w.keyU32(p ++ ".block_count", block_count);
    try w.keyU32(p ++ ".context_length", c.context_length);
    try w.keyU32(p ++ ".embedding_length", c.embedding_length);
    try w.keyU32(p ++ ".attention.head_count", c.n_heads);
    try w.keyU32(p ++ ".attention.head_count_kv", c.n_kv_heads);
    try w.keyI32s(p ++ ".rope.dimension_sections", &sections);
    try w.keyF32(p ++ ".rope.freq_base", c.rope_freq_base);
    try w.keyF32(p ++ ".attention.layer_norm_rms_epsilon", c.rms_norm_eps);
    try w.keyU32(p ++ ".expert_count", m.experts);
    try w.keyU32(p ++ ".expert_used_count", m.experts_used);
    try w.keyU32(p ++ ".attention.key_length", c.head_dim);
    try w.keyU32(p ++ ".attention.value_length", c.head_dim);
    try w.keyU32(p ++ ".expert_feed_forward_length", m.expert_ffn);
    try w.keyU32(p ++ ".expert_shared_feed_forward_length", m.shared_ffn);
    try w.keyU32(p ++ ".nextn_predict_layers", c.nextn_layers);
    try w.keyU32(p ++ ".ssm.conv_kernel", g.conv_kernel);
    try w.keyU32(p ++ ".ssm.state_size", g.state_size);
    try w.keyU32(p ++ ".ssm.group_count", g.group_count);
    try w.keyU32(p ++ ".ssm.time_step_rank", g.time_step_rank);
    try w.keyU32(p ++ ".ssm.inner_size", g.inner_size);
    try w.keyBools(p ++ ".attention.recurrent_layers", recurrent[0..block_count]);
    try w.keyU32(p ++ ".full_attention_interval", g.full_attention_interval);
    try w.keyU32(p ++ ".rope.dimension_count", c.rope_dim_count);
    try w.keyU32(p ++ ".hyper_connection.count", q.streams);
    try w.keyU32(p ++ ".hyper_connection.low_rank", q.mix_rank);
    try w.keyU32(p ++ ".attention.indexer.head_count", q.indexer.heads);
    try w.keyU32(p ++ ".attention.indexer.key_length", q.indexer.key_width);
    try w.keyU32(p ++ ".attention.indexer.top_k", q.indexer.budget);
    try w.keyI32s(p ++ ".attention.compress_ratios", ratios[0..block_count]);
    var engram_layers: [8]i32 = undefined;
    var n_engram: usize = 0;
    var it = e.layers.iterator(.{});
    while (it.next()) |layer| : (n_engram += 1) {
        engram_layers[n_engram] = @intCast(layer);
    }
    try w.keyI32s(p ++ ".ple.layers", engram_layers[0..n_engram]);
    try w.keyU32(p ++ ".ple.ngram_size", e.ngram_size);
    try w.keyU32(p ++ ".ple.heads_per_ngram", e.heads_per_ngram);
    try w.keyU32(p ++ ".ple.conv_kernel", e.conv_kernel);
    try w.keyU32(p ++ ".ple.eos_token_id", e.eos_id);
    try w.keyU32(p ++ ".ple.image_token_id", e.image_id);
    try w.keyU32(p ++ ".embedding_length_per_layer_input", e.entry_width);
    try w.keyU64s(p ++ ".ple.layer_multipliers", e.multipliers);
    try w.keyU64s(p ++ ".ple.head_offsets", e.head_offsets);
    try w.keyU64s(p ++ ".ple.head_vocab_sizes", e.head_rows);

    w.group.* = .tokenizer;
    try w.keyStrings("tokenizer.ggml.tokens", &tokens);
    try w.keyU32("tokenizer.ggml.bos_token_id", c.bos_token_id);
    try w.keyU32("tokenizer.ggml.eos_token_id", c.eos_token_id);
    try w.keyString("tokenizer.ggml.pre", "qwen4");
}

fn qwen4SpecBytes(sp: Qwen4Spec) u64 {
    const numel = sp.dims[0] * @max(sp.dims[1], 1) * @max(sp.dims[2], 1);
    return dtype.bytesForNumelChecked(sp.dtype, numel).?;
}

/// Small finite values of each dtype. The loader and the weight check read no value, and the
/// widen reads the half values.
fn writeQwen4Data(w: Writer, sp: Qwen4Spec, seed: usize) !void {
    const n_bytes = qwen4SpecBytes(sp);
    if (sp.zero) {
        try w.out.appendNTimes(w.arena, 0, @intCast(n_bytes));
        return;
    }

    switch (sp.dtype) {
        .f32 => for (0..n_bytes / 4) |i| {
            if (sp.bf16_values) {
                try w.int(u32, @as(u32, bf16Bits(seed, i)) << 16);
                continue;
            }

            const value = fillValue(sp.fill, seed, i);
            try w.int(u32, @bitCast(if (sp.negative) -value else value));
        },
        .bf16 => for (0..n_bytes / 2) |i| {
            try w.int(u16, bf16Bits(seed, i));
        },
        .f16 => for (0..n_bytes / 2) |i| {
            try w.int(u16, 0x2c00 | @as(u16, @truncate(hash(seed, i) & 0x83ff)));
        },
        .q8_0, .iq4_nl => for (0..n_bytes / dtype.bytesPerBlock(sp.dtype)) |b| {
            const block_bytes = dtype.bytesPerBlock(sp.dtype);
            try w.int(u16, scale_2_10);
            for (2..block_bytes) |i| {
                try w.out.append(w.arena, @truncate(hash(seed, b * block_bytes + i)));
            }
        },
        .q4_k, .q5_k, .q6_k => for (0..n_bytes / dtype.bytesPerBlock(sp.dtype)) |b| {
            const block_bytes = dtype.bytesPerBlock(sp.dtype);
            var block: [210]u8 = undefined;
            const bytes = block[0..block_bytes];
            for (bytes, 0..) |*x, i| {
                x.* = @truncate(hash(seed, b * block_bytes + i));
            }
            kquantScales(sp.dtype, bytes);
            try w.out.appendSlice(w.arena, bytes);
        },
        else => unreachable, // The file holds the 8 types above.
    }
}

/// Value `i` of a BF16 tensor. The high bits fix a small exponent, so the value is finite and
/// below 1.
fn bf16Bits(seed: usize, i: usize) u16 {
    return 0x3c00 | @as(u16, @truncate(hash(seed, i) & 0x80ff));
}

/// The tensors of the file: every layer weight at the dims of the card, the weights of the
/// next-token block, then the model tensors.
fn tensorSpecs(
    arena: Allocator,
    comptime Family: type,
    c: *const loader.ModelCard,
    nextn_dtype: NextnDtype,
    specs: *[tensors_max]Spec,
) !usize {
    var n: usize = 0;
    var layer: u32 = 0;
    while (layer < c.n_layers) : (layer += 1) {
        for (Family.layerWeights(c, layer)) |role| {
            specs[n] = .{
                .name = try layerName(arena, Family, role, layer),
                .dims = Family.weightDims(c, role),
                .dtype = if (role.isMatrix()) .q8_0 else .f32,
                .fill = vectorFill(role),
            };
            n += 1;
        }
    }

    // The next-token block holds its own roles at the model index after the trunk.
    if (c.nextn_layers > 0) {
        const matrix_dtype: dtype.GgmlType = switch (nextn_dtype) {
            .q4_0 => .q4_0,
            .q8_0 => .q8_0,
        };
        for (Family.next_token_weights) |role| {
            specs[n] = .{
                .name = try layerName(arena, Family, role, c.n_layers),
                .dims = Family.weightDims(c, role),
                .dtype = if (role.isMatrix()) matrix_dtype else .f32,
                .fill = blockVectorFill(role),
                .salt = if (role.isMatrix()) blockSalt(role) else 0,
                .next_token = true,
            };
            n += 1;
        }
    }

    const emb = c.embedding_length;
    const table: [2]u32 = .{ emb, c.vocab_size };
    specs[n] = .{ .name = loader.embed_tensor, .dims = table, .dtype = .q8_0, .fill = 0 };
    const norm: [2]u32 = .{ emb, 0 };
    specs[n + 1] = .{ .name = loader.output_norm_tensor, .dims = norm, .dtype = .f32, .fill = 1 };
    specs[n + 2] = if (Family.rope_freqs) |name|
        .{ .name = name, .dims = .{ c.rope_dim_count / 2, 0 }, .dtype = .f32, .fill = 1 }
    else
        .{ .name = loader.head_tensor, .dims = table, .dtype = .q8_0, .fill = 0 };

    return n + 3;
}

fn layerName(arena: Allocator, comptime Family: type, role: Weight, layer: u32) ![]const u8 {
    var buf: [tensor_lookup.role_name_bytes_max]u8 = undefined;
    return arena.dupe(u8, tensor_lookup.roleName(Family, &buf, role, layer));
}

fn specBytes(s: Spec) u64 {
    const numel = @as(u64, s.dims[0]) * @max(s.dims[1], 1);
    return dtype.bytesForNumelChecked(s.dtype, numel).?;
}

fn writeData(w: Writer, s: Spec) !void {
    switch (s.dtype) {
        .f32 => {
            for (0..specBytes(s) / @sizeOf(f32)) |i| {
                const v = if (s.values) |values| values[i] else s.fill;
                try w.int(u32, @bitCast(v));
            }
        },
        .q8_0 => {
            // Each block holds a scale, then 32 quants: in -7..7, or the folded values of the
            // block in quants of its largest magnitude.
            const n = dtype.blockSize(.q8_0);
            for (0..specBytes(s) / dtype.bytesPerBlock(.q8_0)) |b| {
                const values = if (s.values) |all| all[b * n ..][0..n] else {
                    try w.int(u16, q8_scale_bits);
                    for (0..n) |i| {
                        try w.int(i8, quantAt(s.salt, b * n + i));
                    }

                    continue;
                };

                var largest: f32 = 0;
                for (values) |v| {
                    largest = @max(largest, @abs(v));
                }

                // The readers take the scale as f16, so the quants divide by the stored scale.
                const d: f16 = @floatCast(largest / 127.0);
                try w.int(u16, @bitCast(d));
                for (values) |v| {
                    const q = if (d == 0) 0 else @round(v / @as(f32, d));
                    try w.int(i8, @intFromFloat(std.math.clamp(q, -127, 127)));
                }
            }
        },
        .q2_0 => {
            // Each block holds a scale d, then 64 codes of 2 bits. Code c is the value (c - 1) d,
            // so a block holds -d, 0, d, and 2 d. Half of the largest magnitude of the folded
            // values is d, which keeps three of the four codes in use.
            const values = s.values.?;
            const n = dtype.blockSize(.q2_0);
            for (0..values.len / n) |b| {
                const block = values[b * n ..][0..n];
                var largest: f32 = 0;
                for (block) |v| {
                    largest = @max(largest, @abs(v));
                }

                const d: f16 = @floatCast(largest / 2.0);
                try w.int(u16, @bitCast(d));
                for (0..n / 4) |byte| {
                    var codes: u8 = 0;
                    for (block[byte * 4 ..][0..4], 0..) |v, k| {
                        const q = if (d == 0) 0 else @round(v / @as(f32, d));
                        const code: u8 = @intFromFloat(std.math.clamp(q + 1, 0, 3));
                        codes |= code << @intCast(2 * k);
                    }

                    try w.int(u8, codes);
                }
            }
        },
        .q4_0 => {
            // Each block holds the scale of the Q8_0 blocks, then 16 bytes. Byte i holds element i
            // in its low nibble and element i + 16 in its high nibble, each offset by 8.
            std.debug.assert(s.values == null);
            const n = dtype.blockSize(.q4_0);
            for (0..specBytes(s) / dtype.bytesPerBlock(.q4_0)) |b| {
                try w.int(u16, q4_scale_bits);
                for (0..n / 2) |i| {
                    const lo: u8 = @intCast(@as(i32, quantAt(s.salt, b * n + i)) + 8);
                    const hi: u8 = @intCast(@as(i32, quantAt(s.salt, b * n + i + n / 2)) + 8);
                    try w.int(u8, lo | hi << 4);
                }
            }
        },
        else => unreachable, // The writer holds Q8_0, Q4_0, and Q2_0 matrices and f32 tensors.
    }
}

/// The quant of element `i` of Q8_0 block `b`, in -7..7.
fn q8Quant(b: usize, i: usize) i8 {
    return @intCast(@as(i32, @intCast((b * 7 + i * 5) % 15)) - 7);
}

/// The quant of element `e` of a matrix with the salt `salt`, in -7..7.
fn quantAt(salt: usize, e: usize) i8 {
    const n = dtype.blockSize(.q8_0);
    return q8Quant((e + salt) / n, (e + salt) % n);
}

// -- rotated twin -----------------------------------------------------------

/// The `prism.hadamard.*` keys of the rotated twin.
const hadamard_keys = 10;

/// The input widths of the folded Qwen matrices: the hidden vector, the FFN and attention output,
/// and the GDN value vector.
fn signWidths(c: *const loader.ModelCard) [3]u32 {
    const g = c.gdn.?;
    std.debug.assert(c.n_heads * c.head_dim == c.feed_forward_length);
    return .{ c.embedding_length, c.feed_forward_length, g.inner_size };
}

/// The sign of input `i` of the sign vector of width `width`. The pattern mixes both signs in
/// each block, and each width gets its own vector.
fn sign(width: u32, i: usize) i32 {
    return if ((i * 7 + width / 16) % 3 == 0) -1 else 1;
}

/// A matrix of the GDN gates reads no rotated input, because the file keeps it primal.
fn foldable(name: []const u8) bool {
    if (std.mem.endsWith(u8, name, ".ssm_alpha.weight")) return false;
    if (std.mem.endsWith(u8, name, ".ssm_beta.weight")) return false;

    return true;
}

/// Turn `ssm_alpha` and `ssm_beta` of each layer into F32 matrices with the values of their Q8_0
/// blocks.
fn widenGates(arena: Allocator, specs: []Spec) !void {
    const q_block = dtype.blockSize(.q8_0);
    const scale: f32 = 1.0 / 128.0;
    for (specs) |*s| {
        if (s.dtype != .q8_0 or foldable(s.name)) continue;

        const values = try arena.alloc(f32, @as(usize, s.dims[0]) * s.dims[1]);
        for (values, 0..) |*v, e| {
            v.* = scale * @as(f32, @floatFromInt(q8Quant(e / q_block, e % q_block)));
        }

        s.values = values;
        s.dtype = .f32;
    }
}

/// Fold each Q8_0 matrix and the table into f32 values in place, and return the folded matrix
/// names. The table is the inverse name, so the list leaves it out. A folded matrix then takes
/// `folded_dtype`.
fn foldSpecs(
    arena: Allocator,
    c: *const loader.ModelCard,
    specs: []Spec,
    block: u32,
    folded_dtype: FoldedDtype,
) ![]const []const u8 {
    std.debug.assert(std.math.isPowerOfTwo(block));

    var names: std.ArrayList([]const u8) = .empty;
    for (specs) |*s| {
        if (s.dtype != .q8_0 or !foldable(s.name) or s.next_token) continue;

        const in = s.dims[0];
        std.debug.assert(in % block == 0);
        const grouped = std.mem.endsWith(u8, s.name, ".ssm_out.weight");
        s.values = try foldMatrix(arena, c, s.*, block, grouped);
        s.dtype = switch (folded_dtype) {
            .f32 => .f32,
            .q8_0 => .q8_0,
            .q2_0 => .q2_0,
        };
        if (!std.mem.eql(u8, s.name, loader.embed_tensor)) {
            try names.append(arena, s.name);
        }
    }

    return names.items;
}

/// The f32 values of `W * P' * D * H` for the Q8_0 matrix of `s`, `out` outputs of `in` inputs.
/// H is symmetric, so each output is the transform of its signed weights. The butterflies sum
/// exact multiples of 1/128 in f64, so each value takes the rounding of the scale and one to f32.
fn foldMatrix(
    arena: Allocator,
    c: *const loader.ModelCard,
    s: Spec,
    block: u32,
    grouped: bool,
) ![]f32 {
    const in: usize = s.dims[0];
    const out: usize = s.dims[1];
    const q_block = dtype.blockSize(.q8_0);
    const scale: f64 = 1.0 / 128.0;
    const inv_sqrt: f64 = 1.0 / @sqrt(@as(f64, @floatFromInt(block)));
    const folded = try arena.alloc(f32, in * out);
    const signed = try arena.alloc(f64, in);
    for (0..out) |j| {
        for (signed, 0..) |*v, k| {
            const e = j * in + (if (grouped) tiledIndex(c, k) else k);
            const w = scale * @as(f64, @floatFromInt(q8Quant(e / q_block, e % q_block)));
            v.* = w * @as(f64, @floatFromInt(sign(@intCast(in), k)));
        }

        // The loops run in / block blocks of log2(block) passes of block / 2 pairs each.
        var base: usize = 0;
        while (base < in) : (base += block) {
            const b = signed[base..][0..block];
            var len: usize = 1;
            while (len < block) : (len *= 2) {
                var i: usize = 0;
                while (i < block) : (i += 2 * len) {
                    for (b[i..][0..len], b[i + len ..][0..len]) |*lo, *hi| {
                        const sum = lo.* + hi.*;
                        hi.* = lo.* - hi.*;
                        lo.* = sum;
                    }
                }
            }
        }

        for (folded[j * in ..][0..in], signed) |*f, v| {
            f.* = @floatCast(v * inv_sqrt);
        }
    }

    return folded;
}

/// The tiled input of the grouped index `g` of the GDN value vector: grouped head `rep * k + r`
/// reads tiled head `k + nk * r`.
fn tiledIndex(c: *const loader.ModelCard, g: usize) usize {
    const gdn = c.gdn.?;
    const hd: usize = gdn.state_size;
    const nk: usize = gdn.group_count;
    const rep: usize = gdn.time_step_rank / gdn.group_count;
    const head = g / hd;
    const k = head / rep;
    const r = head % rep;
    return hd * (k + nk * r) + g % hd;
}

/// Write the ten `prism.hadamard.*` keys of a rotation with block `block` over `folded`.
fn writeHadamardKeys(
    w: Writer,
    c: *const loader.ModelCard,
    block: u32,
    folded: []const []const u8,
) !void {
    const widths = signWidths(c);
    var width_values: [widths.len]i32 = undefined;
    var signs: std.ArrayList(i32) = .empty;
    for (widths, &width_values) |width, *v| {
        v.* = @intCast(width);
        for (0..width) |i| {
            try signs.append(w.arena, sign(width, i));
        }
    }

    const p = "prism.hadamard.";
    try w.keyU32(p ++ "version", 1);
    try w.keyU32(p ++ "block_size", block);
    try w.keyString(p ++ "transform", "normalized-sylvester-walsh-hadamard");
    try w.keyString(p ++ "axis", "input-last-dimension");
    try w.keyString(p ++ "sign_mode", "explicit");
    try w.keyI32s(p ++ "sign_widths", &width_values);
    try w.keyI32s(p ++ "sign_values", signs.items);
    try w.keyStrings(p ++ "weight_names", folded);
    try w.keyStrings(p ++ "inverse_weight_names", &.{loader.embed_tensor});
    try w.keyBool(p ++ "gdn_v_grouped", true);
}

// -- helpers: Inkling-2 file ------------------------------------------------

/// The layer weights at the dims that the weight check requires, then the model tensors.
fn inklingSpecs(
    arena: Allocator,
    c: *const loader.ModelCard,
    head_dtype: InklingHeadDtype,
    specs: *std.ArrayList(InklingSpec),
) !void {
    var layer: u32 = 0;
    while (layer < c.n_layers) : (layer += 1) {
        for (std.enums.values(inkling_weights.Role)) |role| {
            if (inkling_weights.presence(c, role, layer) == .absent) continue;

            var buf: [tensor_lookup.role_name_bytes_max]u8 = undefined;
            const name = try arena.dupe(u8, inkling_weights.roleName(&buf, role, layer));
            const t = inklingDtype(role, layer);
            try specs.append(arena, .{
                .name = name,
                .dims = inkling_weights.roleDims(c, role, layer),
                .dtype = t,
                .fill = if (t == .f32) fillOf(role) else .quant,
            });
        }
    }

    const d = c.embedding_length;
    const rows = c.inkling.?.vocab_rows;
    const model = [_]InklingSpec{
        .{ .name = loader.embed_tensor, .dims = .{ d, rows, 0 }, .dtype = .q4_k, .fill = .quant },
        .{
            .name = inkling_weights.embed_norm_tensor,
            .dims = .{ d, 0, 0 },
            .dtype = .f32,
            .fill = .norm,
        },
        .{
            .name = loader.head_tensor,
            .dims = .{ d, rows, 0 },
            .dtype = switch (head_dtype) {
                .q6_k => .q6_k,
                .q8_0 => .q8_0,
            },
            .fill = .quant,
        },
        .{ .name = loader.output_norm_tensor, .dims = .{ d, 0, 0 }, .dtype = .f32, .fill = .norm },
        .{
            .name = inkling_weights.output_res_query_tensor,
            .dims = .{ d, 0, 0 },
            .dtype = .f32,
            .fill = .query,
        },
    };
    try specs.appendSlice(arena, &model);
}

fn inklingDtype(role: inkling_weights.Role, layer: u32) dtype.GgmlType {
    return switch (role) {
        .ffn_gate_inp => .f32,
        .ffn_gate_up_exps => .iq2_xxs,
        .ffn_down_exps => if (layer < 3) .q2_0 else .iq4_nl,
        else => if (role.isMatrix()) .q8_0 else .f32,
    };
}

fn fillOf(role: inkling_weights.Role) FillKind {
    return switch (role) {
        .attn_norm, .attn_q_inp_norm, .attn_k_inp_norm, .attn_v_inp_norm, .ffn_norm => .norm,
        .attn_q_clip, .attn_rel_clip => .scale,
        .attn_k_conv, .attn_v_conv, .attn_post_conv, .ffn_post_conv => .conv,
        .attn_rel_bias => .bias_table,
        .attn_res_query, .ffn_res_query, .loop_msg_query => .query,
        .exp_probs_b => .selection_bias,
        else => .router,
    };
}

fn inklingSpecBytes(s: InklingSpec) u64 {
    const numel = @as(u64, s.dims[0]) * @max(s.dims[1], 1) * @max(s.dims[2], 1);
    return dtype.bytesForNumelChecked(s.dtype, numel).?;
}

fn writeInklingData(w: Writer, s: InklingSpec, seed: usize) !void {
    const n_bytes = inklingSpecBytes(s);
    if (s.dtype == .f32) {
        for (0..n_bytes / @sizeOf(f32)) |i| {
            try w.int(u32, @bitCast(fillValue(s.fill, seed, i)));
        }

        return;
    }

    const block_bytes = dtype.bytesPerBlock(s.dtype);
    for (0..n_bytes / block_bytes) |b| {
        var block: [210]u8 = undefined;
        const bytes = block[0..block_bytes];
        for (bytes, 0..) |*x, i| {
            x.* = @truncate(hash(seed, b * block_bytes + i));
        }

        switch (s.dtype) {
            .q8_0, .iq2_xxs, .iq4_nl => std.mem.writeInt(u16, bytes[0..2], scale_2_10, .little),
            .q2_0 => std.mem.writeInt(u16, bytes[0..2], scale_2_6, .little),
            .q4_k => {
                std.mem.writeInt(u16, bytes[0..2], scale_2_10, .little);
                std.mem.writeInt(u16, bytes[2..4], scale_2_11, .little);
            },
            .q6_k => {
                // Small sub-block scales keep the logits inside the softcap.
                for (bytes[192..208]) |*x| {
                    x.* = @bitCast(@as(i8, @intCast(x.* % 16)) - 8);
                }

                std.mem.writeInt(u16, bytes[208..210], scale_2_10, .little);
            },
            else => unreachable, // The file holds the 7 types of the header only.
        }

        try w.out.appendSlice(w.arena, bytes);
    }
}

/// The value of element `i` of an f32 tensor of class `fill`.
fn fillValue(fill: FillKind, seed: usize, i: usize) f32 {
    const u = @as(f32, @floatFromInt(hash(seed, i) % 2001)) / 1000.0 - 1.0;
    return switch (fill) {
        .norm => 1.0 + 0.25 * u,
        .scale => 1.0 + 0.5 * u,
        .conv => 0.4 * u,
        .bias_table => 0.5 * u,
        .query => u,
        .selection_bias => 0.05 * u,
        .router => 0.1 * u,
        .quant => unreachable, // A quantized tensor takes the block writer.
    };
}

/// Set the scales of a K-quant block of hashed bytes to small values, so the step of the device
/// file stays finite. A Q4_K or Q5_K block takes `d` = 2^-10, `dmin` = 2^-11, and 6-bit scales and
/// mins of at most 7. A Q6_K block takes signed scales in -8..7 and `d` = 2^-10.
fn kquantScales(d: dtype.GgmlType, bytes: []u8) void {
    switch (d) {
        .q4_k, .q5_k => {
            std.mem.writeInt(u16, bytes[0..2], scale_2_10, .little);
            std.mem.writeInt(u16, bytes[2..4], scale_2_11, .little);
            for (bytes[4..16]) |*x| {
                x.* &= 0x07;
            }
        },
        .q6_k => {
            for (bytes[192..208]) |*x| {
                x.* = @bitCast(@as(i8, @intCast(x.* % 16)) - 8);
            }
            std.mem.writeInt(u16, bytes[208..210], scale_2_10, .little);
        },
        else => unreachable, // A K-quant block of the three expert types.
    }
}

/// A hash of the tensor and the element, the splitmix64 finalizer.
fn hash(seed: usize, i: usize) u64 {
    var z: u64 = (@as(u64, seed) << 32) ^ @as(u64, i) +% 0x9e3779b97f4a7c15;
    z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
    z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
    return z ^ (z >> 31);
}

// -- tests ------------------------------------------------------------------

const testing = std.testing;

/// The greedy tokens of the device-shaped file on the CPU runner: a prompt, then the argmax of each
/// step, over 11 positions. Every CPU backend gives this hash.
const qwen4_device_tokens_hash: u64 = 0x099dd146e515ec53;

test "buildQwen4Device: two shards load, the weight table takes them, and the CPU runner steps" {
    const Qwen4Runner = @import("../qwen4/runner.zig").Qwen4Runner;
    const Pool = @import("../pool.zig").Pool;
    const kv_budget = @import("../../core/kv_budget.zig");

    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const files = try buildQwen4Device(arena, .{});
    const names = [2][]const u8{ "d-00001-of-00002.gguf", "d-00002-of-00002.gguf" };
    for (files, names) |f, name| {
        try tmp.dir.writeFile(testing.io, .{ .sub_path = name, .data = f.bytes });
    }
    const root = try std.fmt.allocPrint(arena, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    const path = try std.Io.Dir.path.join(arena, &.{ root, names[0] });
    const options: loader.LoadOptions = .{ .prefault = false, .quiet = true };
    var loaded = try loader.loadWith(testing.io, arena, path, options);
    defer loaded.close();

    // The card of the file is the card of the builder.
    const want = qwen4DeviceCard();
    const c = loaded.card;
    try testing.expectEqual(@as(usize, 2), loaded.shards.len);
    try testing.expectEqual(want.n_layers, c.n_layers);
    try testing.expectEqual(want.embedding_length, c.embedding_length);
    try testing.expectEqual(want.head_dim, c.head_dim);
    try testing.expectEqual(want.gdn.?, c.gdn.?);
    try testing.expectEqual(want.moe.?, c.moe.?);
    try testing.expectEqual(want.qwen4.?.streams, c.qwen4.?.streams);
    try testing.expectEqual(want.qwen4.?.mix_rank, c.qwen4.?.mix_rank);
    try testing.expectEqual(want.qwen4.?.indexer, c.qwen4.?.indexer);
    try testing.expect(want.qwen4.?.attention_layers.eql(c.qwen4.?.attention_layers));
    try testing.expect(want.qwen4.?.engram.layers.eql(c.qwen4.?.engram.layers));
    try qwen4_weights.checkWeights(&c, loaded.tensors);

    // The three frame classes: the expert types of layers 0, 2, and 4.
    const classes = [3][2]dtype.GgmlType{ .{ .q4_k, .q5_k }, .{ .q4_k, .q6_k }, .{ .q5_k, .q6_k } };
    for (classes, 0..) |types, class| {
        var buf: [tensor_lookup.role_name_bytes_max]u8 = undefined;
        const layer: u32 = @intCast(2 * class);
        const gate = qwen4_weights.roleName(&buf, .ffn_gate_exps, layer);
        try testing.expectEqual(types[0], tensor_lookup.find(loaded.tensors, gate).?.dtype);
        const down = qwen4_weights.roleName(&buf, .ffn_down_exps, layer + 1);
        try testing.expectEqual(types[1], tensor_lookup.find(loaded.tensors, down).?.dtype);
    }

    // A greedy run of 11 positions.
    const window = 11;
    var pool: Pool = undefined;
    try pool.init(testing.io, 1, 0);
    defer pool.deinit();
    var runner = try Qwen4Runner.init(arena, &loaded, .{
        .plan = kv_budget.pinned(1, window),
        .max_rows = 4,
        .pool = &pool,
        .policy = .{ .n_threads = 1, .min_parallel_flops = 0 },
        .kv_dtype = .f32,
    });
    const prompt = [_]u32{ 3, 1, 4, 1, 5 };
    var seq: [window]u32 = undefined;
    @memcpy(seq[0..prompt.len], &prompt);
    for (0..window - 1) |pos| {
        const logits = try runner.step(seq[pos], @intCast(pos));
        var best: u32 = 0;
        for (logits, 0..) |x, i| {
            try testing.expect(std.math.isFinite(x));
            if (x > logits[best]) {
                best = @intCast(i);
            }
        }
        if (pos + 1 >= prompt.len) {
            seq[pos + 1] = best;
        }
    }

    const got = std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(seq[prompt.len..]));
    try testing.expectEqual(qwen4_device_tokens_hash, got);
}
