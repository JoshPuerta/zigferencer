//! Role. Build a `ModelCard` and a tensor list from a GGUF file. The loader maps the file, calls
//! the parser, and reads the architecture-specific metadata keys through the card files. The card
//! is the typed view of the metadata the engine needs. Each `TensorRef` holds a `Tensor` whose
//! `data` slices into the map.
//!
//! Comptime. The refusal level is a comptime parameter, and an assert pins the load errors to
//! `LoadError`.
//!
//! Validation in pairs. The parser checks the byte-level form. This layer checks semantic
//! completeness: every architecture key resolves, the dtype and shape make sense, and the engine
//! bounds in `limits.zig` hold. Neither side trusts the other.
//!
//! Refusals. A refusal of a file value logs one line with the file name and the key, the card
//! value, or the tensor that it refuses, and returns a typed `Error`. A test of a refusal logs at
//! `debug`, because the test runner fails a test that logs an error.
//!
//! Next-token blocks. A file can hold next-token prediction blocks after the trunk. The card counts
//! the trunk alone. The loader binds the tensors of the blocks. The CPU runner reads them when
//! drafting is on, and the other runners skip them.
//!
//! Per-layer arrays. A file can hold a head count as an array of one value per layer. The runners
//! size every layer alike, so the loader reads one value and refuses an array of unequal values.
//!
//! Inkling-2. The card counts the physical layers in `n_layers`, and `InklingParams.loop`
//! gives the visits. `vocab_size` counts the tokens, and `InklingParams.vocab_rows` counts the
//! padded rows of the embedding and head tables.
//!
//! Rotation. A file with `prism.hadamard.*` keys gets a `HadamardRotation` on its card. The loader
//! marks each folded matrix with its `input_rotation`, and it refuses a list that does not match
//! the tensors.
//!
//! Alignment. The kernels view tensor data in place. A scalar dtype needs its element width as the
//! address alignment, and a quant block type needs none. The parser proves only the offset a
//! multiple of `general.alignment`, so `bindTensors` checks the address.
//!
//! Card files. Each params type lives in a file of `card/` with its key read and its checks.
//! `card_params` names the params that a card of each architecture holds. The read follows the
//! table, a built card must match it, and `kvShape` asserts it again. The public names of the card
//! files stay here, so no importer changes.
//!
//! Shards. A model can lie in N files behind one tensor table. The first file holds every
//! metadata key and `split.count`. Each file holds `split.no`, `split.count`, and
//! `split.tensors.count`, and its own tensors. The name of file i (from 1) ends in
//! `-<i>-of-<N>.gguf`, both numbers in five digits. The loader derives the other names from the
//! first, maps every file, checks the split keys of each, and binds the tensors of each file with
//! the checks of a single file. Each `TensorRef` names its shard. A single file is one shard on
//! the same path. `Loaded.close` unmaps every shard, and every error path of `loadWith` unmaps
//! the shards that it mapped.

const std = @import("std");
const dtype = @import("../../core/dtype.zig");
const kv_budget = @import("../../core/kv_budget.zig");
const limits = @import("../../core/limits.zig");
const span = @import("../../core/span.zig");
const file_map = @import("../../os/file_map.zig");
const mmap = @import("../mmap.zig");
const parser = @import("parser.zig");
const metadata_mod = @import("metadata.zig");
const card_gdn = @import("card/gdn.zig");
const card_hadamard = @import("card/hadamard.zig");
const card_inkling = @import("card/inkling.zig");
const card_moe = @import("card/moe.zig");
const card_qwen4 = @import("card/qwen4.zig");
const prop = @import("../../core/utils/prop.zig");
const tensor_mod = @import("../../core/tensor.zig");
const Tensor = tensor_mod.Tensor;
const time = @import("../../core/utils/time.zig");
const Allocator = std.mem.Allocator;
const Io = std.Io;

const log = std.log.scoped(.gguf);
const assert = std.debug.assert;

// -- constants --------------------------------------------------------------

pub const rope_freqs_tensor = metadata_mod.rope_freqs_tensor;
pub const embed_tensor = metadata_mod.embed_tensor;
pub const head_tensor = metadata_mod.head_tensor;
pub const output_norm_tensor = metadata_mod.output_norm_tensor;

const hadamard_prefix = card_hadamard.hadamard_prefix;

/// The most blocks of one file: `limits.max_layers` trunk layers and as many next-token blocks.
/// The per-layer arrays hold one value per block, so the read checks this bound first.
const block_count_max = 2 * limits.max_layers;

/// The params that a card of each architecture holds. `cardFromParsed` reads the params of the
/// entry and checks the card against it, and `ModelCard.kvShape` asserts the same table.
const card_params: std.EnumArray(Arch, ParamsSet) = .init(.{
    .llama = .{},
    .qwen35 = .{ .gdn = true },
    .inkling2_loop = .{ .moe = true, .inkling = true },
    .qwen4exp = .{ .gdn = true, .moe = true, .qwen4 = true },
});

/// The most shards of one model. The file name numbers a shard in five digits.
const split_count_max = 99_999;

// -- types ------------------------------------------------------------------

pub const Error = error{
    UnsupportedArchitecture,
    NotEnoughBytes,
    TooManyLayers,
    VocabTooLarge,
    UnsupportedRopeScaling,
    UnsupportedTensorDtype,
    BadTensorShape,
    TensorSizeOverflow,
    /// A tensor starts at an address that breaks the alignment of its element type.
    TensorDataUnaligned,
    /// A tensor starts inside the data of the tensor before it.
    TensorDataOverlap,
    /// A shard file, its name, or its split keys disagree with the first shard.
    SplitMismatch,
    /// Two tensors of one model hold one name.
    TensorNameRepeated,
} || metadata_mod.Error || parser.Error;

/// What `load` and `loadWith` return: a refused file, or a failed map of the file.
pub const LoadError = Error || Allocator.Error || mmap.OpenError;

pub const Arch = metadata_mod.Arch;
pub const GdnParams = card_gdn.GdnParams;
pub const MoeParams = card_moe.MoeParams;
pub const LoopParams = card_inkling.LoopParams;
pub const InklingParams = card_inkling.InklingParams;
pub const Qwen4Params = card_qwen4.Qwen4Params;
pub const HadamardRotation = card_hadamard.HadamardRotation;
pub const HeadRegroup = card_hadamard.HeadRegroup;

const CardDims = metadata_mod.CardDims;
const Dim = metadata_mod.Dim;
const MetadataReader = metadata_mod.MetadataReader;
const cardProduct = metadata_mod.cardProduct;
const findMetadata = metadata_mod.findMetadata;
const pk = metadata_mod.pk;
const refuse = metadata_mod.refuse;

/// The params types that a card holds, one flag each.
const ParamsSet = struct {
    gdn: bool = false,
    moe: bool = false,
    inkling: bool = false,
    qwen4: bool = false,
};

pub const ModelCard = struct {
    arch: Arch,
    architecture: []const u8,
    name: ?[]const u8 = null,

    /// The trunk layers: `block_count` minus `nextn_layers`. Every runner, budget, and check
    /// reads this count.
    n_layers: u32,
    /// The next-token prediction blocks after the trunk, from `nextn_predict_layers`. The loader
    /// binds their tensors, and the CPU runner reads them when drafting is on.
    nextn_layers: u32 = 0,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    embedding_length: u32,
    feed_forward_length: u32,
    /// The context the file declares, capped at `limits.max_model_ctx`.
    context_length: u32,
    vocab_size: u32,
    rope_freq_base: f32,
    rope_dim_count: u32,
    rms_norm_eps: f32,

    bos_token_id: u32,
    eos_token_id: u32,
    chat_template: []const u8,

    /// Gated-DeltaNet params. Null for Llama.
    gdn: ?GdnParams = null,

    /// The mixture-of-experts values. Null for a family without experts.
    moe: ?MoeParams = null,

    /// The loop and attention values of Inkling-2. Null for the other families.
    inkling: ?InklingParams = null,

    /// The streams, sparse attention, and engram values of Qwen4. Null for the other families.
    qwen4: ?Qwen4Params = null,

    /// The rotation of the folded matrices. Null: the file folds no matrix.
    hadamard_rotation: ?HadamardRotation = null,

    /// The dimensions that size the KV, as a plain value for the planner. An Inkling-2 card
    /// counts its visits in the windowed form.
    pub fn kvShape(self: ModelCard) kv_budget.KvShape {
        assert(holdsItsParams(self));

        return .{
            .n_layers = self.n_layers,
            .kv_row_elems = self.n_kv_heads * self.head_dim,
            .windowed = if (self.inkling) |k|
                card_inkling.windowedShape(cardDims(self), k)
            else
                null,
            .recurrent = if (self.gdn) |g| .{
                .full_attention_interval = g.full_attention_interval,
                .conv_kernel = g.conv_kernel,
                .state_size = g.state_size,
                .group_count = g.group_count,
                .time_step_rank = g.time_step_rank,
            } else null,
            .group_keys = if (self.qwen4) |q| .{
                .key_width = q.indexer.key_width,
                .group = q.indexer.group,
            } else null,
        };
    }
};

pub const TensorRef = struct {
    name: []const u8,
    tensor: Tensor,
    /// The shard whose bytes the tensor views. A single file is shard 0.
    shard: u32 = 0,
};

/// One file of a model: its map, its parse, and its base name for the refusal lines.
pub const Shard = struct {
    map: mmap.Mapped,
    parsed: parser.Parsed,
    file: []const u8,
};

pub const Loaded = struct {
    /// Every file of the model in shard order. The arena owns the slice.
    shards: []Shard,
    /// The parse of the first shard. It holds every metadata key that the card and the tokenizer
    /// read.
    parsed: parser.Parsed,
    card: ModelCard,
    tensors: []const TensorRef,

    /// Unmap every shard. It is the pair of `loadWith`.
    pub fn close(self: *Loaded) void {
        for (self.shards) |*s| {
            s.map.close();
        }
    }

    /// The bytes of all shard files.
    pub fn fileBytes(self: *const Loaded) u64 {
        var sum: u64 = 0;
        for (self.shards) |*s| {
            sum += s.map.bytes().len;
        }

        return sum;
    }
};

/// The split keys of a model: its shard count and the tensors of all shards.
const Split = struct { count: u32, tensors: u64 };

pub const LoadOptions = struct {
    /// Prefault all pages at map time, so the decode loop takes no page faults. Turn it off for
    /// a metadata-only reader such as `inspect`.
    prefault: bool = true,
    /// Suppress the `loading...` and `loaded...` info logs and log each refusal at `debug`, for a
    /// caller that reads many models and lists a bad file without its numbers.
    quiet: bool = false,
};

// -- api --------------------------------------------------------------------

/// Load `path` with the default options: a prefaulted map and the info logs.
pub fn load(io: Io, arena: Allocator, path: []const u8) LoadError!Loaded {
    return loadWith(io, arena, path, .{});
}

/// Map `path` and every other shard of its model, parse them, and build the card and the tensor
/// list. The arena owns every slice, and `Loaded.close` unmaps the shards.
pub fn loadWith(
    io: Io,
    arena: Allocator,
    path: []const u8,
    opts: LoadOptions,
) LoadError!Loaded {
    const sp = span.begin(.model_load);
    defer sp.end();

    if (opts.quiet) return loadAt(.debug, io, arena, path, opts);
    return loadAt(.err, io, arena, path, opts);
}

/// The card of a parsed file, or the typed refusal of a card value. The function reads no file.
/// A refusal logs the file name once, at `refusal_level`.
pub fn cardFromParsed(
    parsed: parser.Parsed,
    file: []const u8,
    comptime refusal_level: std.log.Level,
) Error!ModelCard {
    const meta: MetadataReader = .{ .parsed = parsed, .file = file, .level = refusal_level };

    // Read the architecture and the shape keys.
    const arch_str = try meta.string("general.architecture");
    // Each tag name is the architecture string of the format.
    const arch = std.meta.stringToEnum(Arch, arch_str) orelse {
        meta.fail("the architecture {s} is not supported", .{arch_str});
        return error.UnsupportedArchitecture;
    };

    // One key buffer is safe because each lookup consumes its key before the next write.
    var kb: [96]u8 = undefined;
    const block_count = try meta.int(pk(&kb, arch_str, ".block_count"));
    if (block_count > block_count_max) {
        meta.fail("{d} blocks pass the limit of {d}", .{ block_count, block_count_max });
        return error.TooManyLayers;
    }

    const nextn_layers = try meta.intOr(pk(&kb, arch_str, ".nextn_predict_layers"), 0);
    // The next-token blocks follow the trunk, so the trunk keeps at least one layer.
    if (nextn_layers > 0 and nextn_layers >= block_count) {
        meta.fail("the card value nextn_predict_layers {d} is not below block_count {d}", .{
            nextn_layers, block_count,
        });
        return error.BadKeyValue;
    }

    // The window pattern of Inkling-2 holds one bit per block, and its runner reads no draft block.
    if (arch == .inkling2_loop and nextn_layers != 0) {
        meta.fail("Inkling-2 holds no next-token block, and the file holds {d}", .{nextn_layers});
        return error.BadKeyValue;
    }

    const n_layers = block_count - nextn_layers;
    // Check the trunk bound before a per-layer read. The trunk sizes the scratch of `limits`.
    if (n_layers > limits.max_layers) {
        meta.fail("{d} trunk layers pass the limit of {d}", .{ n_layers, limits.max_layers });
        return error.TooManyLayers;
    }

    const n_heads = try meta.uniformInt(pk(&kb, arch_str, ".attention.head_count"), block_count);
    // The head count divides the embedding width below.
    if (n_heads == 0) {
        meta.fail("the card value attention.head_count is 0", .{});
        return error.BadKeyValue;
    }

    const n_kv_heads = try meta.uniformIntOr(
        pk(&kb, arch_str, ".attention.head_count_kv"),
        block_count,
        n_heads,
    );
    const embedding_length = try meta.int(pk(&kb, arch_str, ".embedding_length"));
    // A Qwen4 file states no dense width. Its one dense FFN of each layer is the shared expert.
    const ffn_key = if (arch == .qwen4exp)
        ".expert_shared_feed_forward_length"
    else
        ".feed_forward_length";
    const ffn_length = try meta.int(pk(&kb, arch_str, ffn_key));
    const ctx_declared = try meta.int(pk(&kb, arch_str, ".context_length"));

    // A file without the key derives the head width, so a refusal names the source it read.
    const key_length_key = pk(&kb, arch_str, ".attention.key_length");
    const key_length_held = findMetadata(parsed, key_length_key) != null;
    const head_dim_source = if (key_length_held)
        "attention.key_length"
    else
        "embedding_length / attention.head_count";
    // The Inkling-2 heads are wider than the embedding share, so its file states the width.
    const head_dim_explicit = if (arch == .inkling2_loop)
        try meta.int(key_length_key)
    else
        try meta.intOr(key_length_key, embedding_length / n_heads);
    const rope_dim_count = try meta.intOr(
        pk(&kb, arch_str, ".rope.dimension_count"),
        head_dim_explicit,
    );
    const rope_freq_base = try meta.floatOr(pk(&kb, arch_str, ".rope.freq_base"), 10000.0);
    const rms_norm_eps = try meta.float(pk(&kb, arch_str, ".attention.layer_norm_rms_epsilon"));

    // Read the params that the table names for the architecture.
    const holds = card_params.get(arch);
    const gdn: ?GdnParams = if (holds.gdn) try card_gdn.read(meta, arch_str) else null;

    const hadamard_rotation = try card_hadamard.read(meta, arch, gdn);
    const tokens = try meta.strings("tokenizer.ggml.tokens");

    // Check the bounds. A typed error here keeps a file from sizing past `core/limits.zig`.
    if (tokens.len > limits.max_vocab) {
        meta.fail("{d} tokens pass the limit of {d}", .{ tokens.len, limits.max_vocab });
        return error.VocabTooLarge;
    }

    const vocab_size: u32 = @intCast(tokens.len);
    // A zero context leaves no window to plan.
    if (ctx_declared == 0) {
        meta.fail("the card value context_length is 0", .{});
        return error.BadKeyValue;
    }

    const dims = [_]Dim{
        .{ .key = "block_count", .value = n_layers },
        .{ .key = "attention.head_count_kv", .value = n_kv_heads },
        .{ .key = "embedding_length", .value = embedding_length },
        .{ .key = "feed_forward_length", .value = ffn_length },
        .{ .key = head_dim_source, .value = head_dim_explicit },
    };
    if (zeroDim(&dims, gdn)) |key| {
        meta.fail("the card value {s} is 0", .{key});
        return error.BadKeyValue;
    }

    // Check the head grouping: each KV head serves a whole group of query heads.
    if (n_heads % n_kv_heads != 0) {
        meta.fail(
            "{d} attention heads do not split into groups over {d} KV heads",
            .{ n_heads, n_kv_heads },
        );
        return error.BadKeyValue;
    }

    // Cap the context. The file loads with the bound, and the log names both numbers. A test
    // that refuses at `debug` also notes the cap at `debug`.
    const ctx_length = limits.contextCeiling(ctx_declared, null);
    if (ctx_length < ctx_declared) {
        const format = "{s}: the file declares a context of {d} positions, " ++
            "and the engine caps it at {d}";
        const args = .{ file, ctx_declared, ctx_length };
        if (refusal_level == .debug) {
            log.debug(format, args);
        } else {
            log.warn(format, args);
        }
    }

    // Refuse RoPE scaling that the engine does not apply, because nothing downstream detects it.
    const scaling_key = pk(&kb, arch_str, ".rope.scaling.type");
    const scaling_type: ?[]const u8 = if (findMetadata(parsed, scaling_key) != null)
        try meta.string(scaling_key)
    else
        null;

    // Only the Llama runners read the llama3 factor tensor.
    const applies_rope_freqs = arch == .llama and hasTensor(parsed, rope_freqs_tensor);
    if (!ropeScalingSupported(scaling_type, applies_rope_freqs)) {
        std.debug.assert(scaling_type != null);

        meta.fail(
            "RoPE scaling type {s} is not supported. The engine applies only the " ++
                "llama3 factors of a " ++ rope_freqs_tensor ++ " tensor",
            .{scaling_type.?},
        );
        return error.UnsupportedRopeScaling;
    }

    // The layer bound holds, so the window pattern fits its bit set.
    const inkling: ?card_inkling.Read = if (holds.inkling)
        try card_inkling.read(meta, arch_str, block_count, head_dim_explicit, vocab_size)
    else
        null;

    const qwen4: ?card_qwen4.Read = if (holds.qwen4)
        try card_qwen4.read(meta, arch_str, block_count, n_layers, head_dim_explicit)
    else
        null;

    // Read the special tokens and build the card. BOS is optional: ChatML models omit it.
    const bos = try meta.intOr("tokenizer.ggml.bos_token_id", 0);
    const eos = try meta.int("tokenizer.ggml.eos_token_id");
    const chat = lookupStringOptional(parsed, "tokenizer.chat_template") orelse "";

    const name = lookupStringOptional(parsed, "general.name");

    const card: ModelCard = .{
        .arch = arch,
        .architecture = arch_str,
        .name = name,
        .n_layers = n_layers,
        .nextn_layers = nextn_layers,
        .n_heads = n_heads,
        .n_kv_heads = n_kv_heads,
        .head_dim = head_dim_explicit,
        .embedding_length = embedding_length,
        .feed_forward_length = ffn_length,
        .context_length = ctx_length,
        .vocab_size = vocab_size,
        .rope_freq_base = rope_freq_base,
        .rope_dim_count = rope_dim_count,
        .rms_norm_eps = rms_norm_eps,
        .bos_token_id = bos,
        .eos_token_id = eos,
        .chat_template = chat,
        .gdn = gdn,
        .moe = if (inkling) |k| k.moe else if (qwen4) |q| q.moe else null,
        .inkling = if (inkling) |k| k.params else null,
        .qwen4 = if (qwen4) |q| q.params else null,
        .hadamard_rotation = hadamard_rotation,
    };
    assert(holdsItsParams(card));

    try checkCard(card, file, refusal_level);
    return card;
}

/// Turn each tensor descriptor into a `Tensor` that borrows its bytes from `bytes`.
/// The file supplies every dimension, size, range, and alignment, so each gets a check here.
/// A refusal logs the file and the tensor name once, at `refusal_level`.
pub fn bindTensors(
    arena: Allocator,
    parsed: parser.Parsed,
    bytes: []const u8,
    file: []const u8,
    comptime refusal_level: std.log.Level,
) Error![]TensorRef {
    const refs = try arena.alloc(TensorRef, parsed.tensors.len);
    // The parser proves the starts in table order, so each tensor must start past the previous end.
    var prev_end: u64 = parsed.data_offset;
    for (parsed.tensors, refs) |ti, *ref| {
        std.debug.assert(ti.n_dims >= 1 and ti.n_dims <= 4);

        // Refuse a dtype without block geometry, because only a subset can be sized.
        if (!dtype.hasBlockGeometry(ti.dtype)) {
            refuse(
                refusal_level,
                "{s}: tensor {s} carries dtype {s} (ggml id {d}), which the engine cannot size",
                .{
                    file,
                    ti.name,
                    std.enums.tagName(dtype.GgmlType, ti.dtype) orelse "unknown",
                    @intFromEnum(ti.dtype),
                },
            );
            return error.UnsupportedTensorDtype;
        }

        // Check the dimensions and count the elements.
        var shape32: [4]u32 = .{ 0, 0, 0, 0 };
        var numel: u64 = 1;
        for (0..ti.n_dims) |i| {
            const dim = std.math.cast(u32, ti.shape[i]) orelse {
                refuse(
                    refusal_level,
                    "{s}: tensor {s} has dimension {d} of {d}, which passes the 32-bit limit",
                    .{ file, ti.name, i, ti.shape[i] },
                );
                return error.BadTensorShape;
            };
            if (dim == 0) {
                refuse(
                    refusal_level,
                    "{s}: tensor {s} has an empty dimension {d}",
                    .{ file, ti.name, i },
                );
                return error.BadTensorShape;
            }

            shape32[i] = dim;
            numel = std.math.mul(u64, numel, dim) catch {
                refuse(
                    refusal_level,
                    "{s}: tensor {s} has an element count that passes 64 bits",
                    .{ file, ti.name },
                );
                return error.TensorSizeOverflow;
            };
        }

        // Check that one run of the first axis holds whole blocks and size the tensor.
        const block = dtype.blockSize(ti.dtype);
        if (shape32[0] % block != 0) {
            refuse(
                refusal_level,
                "{s}: tensor {s} has a first dimension of {d} elements, " ++
                    "which is not a multiple of the {d}-element block of its dtype",
                .{
                    file, ti.name, shape32[0], block,
                },
            );
            return error.BadTensorShape;
        }

        // Every axis past the first counts whole runs of the first axis, so the tensor is a
        // whole number of blocks.
        const total_bytes = dtype.bytesForNumelChecked(ti.dtype, numel) orelse {
            refuse(
                refusal_level,
                "{s}: tensor {s} has {d} elements, and their byte size passes 64 bits",
                .{ file, ti.name, numel },
            );
            return error.TensorSizeOverflow;
        };
        const stride_bytes = dtype.bytesForNumelChecked(ti.dtype, shape32[0]).?;
        std.debug.assert(stride_bytes <= total_bytes);

        // The load widens a BF16 or F16 tensor to f32, so its f32 stride fits 32 bits too.
        const wide_stride: u64 = if (ti.dtype == .bf16 or ti.dtype == .f16)
            @as(u64, shape32[0]) * @sizeOf(f32)
        else
            stride_bytes;
        if (wide_stride > std.math.maxInt(u32)) {
            refuse(
                refusal_level,
                "{s}: tensor {s} has an f32 stride of {d} bytes, which passes the 32-bit " ++
                    "stride limit",
                .{ file, ti.name, wide_stride },
            );
            return error.TensorSizeOverflow;
        }

        // Check that the byte range lies inside the file.
        const start = std.math.add(u64, parsed.data_offset, ti.offset_in_data) catch {
            refuse(
                refusal_level,
                "{s}: tensor {s} starts at data offset {d}, which passes 64 bits",
                .{ file, ti.name, ti.offset_in_data },
            );
            return error.TensorSizeOverflow;
        };
        const end = std.math.add(u64, start, total_bytes) catch {
            refuse(
                refusal_level,
                "{s}: tensor {s} ends past 64 bits ({d} bytes from byte {d})",
                .{ file, ti.name, total_bytes, start },
            );
            return error.TensorSizeOverflow;
        };
        if (end > bytes.len) {
            refuse(
                refusal_level,
                "{s}: tensor {s} needs bytes {d} to {d}, and the file holds {d}",
                .{ file, ti.name, start, end, bytes.len },
            );
            return error.NotEnoughBytes;
        }
        if (start < prev_end) {
            refuse(
                refusal_level,
                "{s}: tensor {s} starts at byte {d}, inside the tensor before it, " ++
                    "which ends at byte {d}",
                .{ file, ti.name, start, prev_end },
            );
            return error.TensorDataOverlap;
        }

        prev_end = end;

        // Check the address alignment of the view.
        const data = bytes[@intCast(start)..@intCast(end)];
        const need = elementAlign(ti.dtype);
        if (@intFromPtr(data.ptr) % need != 0) {
            refuse(
                refusal_level,
                "{s}: tensor {s} starts at byte {d}, " ++
                    "which breaks the {d}-byte alignment of its dtype",
                .{ file, ti.name, start, need },
            );
            return error.TensorDataUnaligned;
        }

        // Build the tensor.
        const stride = std.math.cast(u32, stride_bytes) orelse {
            refuse(
                refusal_level,
                "{s}: tensor {s} has a stride of {d} bytes, which passes the 32-bit stride limit",
                .{ file, ti.name, stride_bytes },
            );
            return error.TensorSizeOverflow;
        };

        ref.* = .{
            .name = ti.name,
            .tensor = .{
                .dtype = ti.dtype,
                .n_dims = ti.n_dims,
                .shape = shape32,
                .byte_stride = .{ stride, 0, 0, 0 },
                .data = data,
            },
        };
        ref.tensor.assertValid();
        std.debug.assert(ref.tensor.data.len == ref.tensor.bytesRequired());
    }

    return refs;
}

/// Mark each folded matrix of `refs` with the rotation of its input. Refuse a list name that the
/// file does not hold as a matrix, a width without signs, a latent table without its own lm_head,
/// and a Q2_0 matrix that the list misses. Each list name takes one pass over `refs`.
pub fn markRotations(
    refs: []TensorRef,
    card: *const ModelCard,
    file: []const u8,
    comptime refusal_level: std.log.Level,
) Error!void {
    const rot = card.hadamard_rotation orelse return;
    assert(rot.weight_names.len >= 1);
    assert(rot.sign_widths.len >= 1);

    const names_key = hadamard_prefix ++ "weight_names";
    for (rot.weight_names) |name| {
        const ref = findRef(refs, name) orelse {
            refuse(refusal_level, "{s}: the key {s} names {s}, which the file does not hold", .{
                file, names_key, name,
            });
            return error.BadKeyValue;
        };
        try markOne(ref, rot, file, refusal_level);
    }

    // The table entries are latent, so the lm_head must be a folded matrix of its own.
    const inverse_key = hadamard_prefix ++ "inverse_weight_names";
    const embed = findRef(refs, embed_tensor);
    const embed_signed = if (embed) |e| rot.signs(e.tensor.shape[0]) != null else false;
    if (!embed_signed or findRef(refs, head_tensor) == null) {
        refuse(
            refusal_level,
            "{s}: the key {s} names " ++ embed_tensor ++ ", and the file holds no such " ++
                "table with a sign vector of its width, or no " ++ head_tensor,
            .{ file, inverse_key },
        );
        return error.BadKeyValue;
    }

    for (refs) |ref| {
        if (ref.tensor.dtype != .q2_0) continue;
        if (ref.tensor.input_rotation != .none) continue;
        if (std.mem.eql(u8, ref.name, embed_tensor)) continue;

        refuse(refusal_level, "{s}: the key {s} misses the Q2_0 matrix {s}", .{
            file, names_key, ref.name,
        });
        return error.BadKeyValue;
    }
}

/// Whether the engine applies the RoPE scaling a file declares. It applies none, or the llama3
/// factors from a `rope_freqs.weight` tensor. It applies no YaRN and no linear scaling.
pub fn ropeScalingSupported(scaling_type: ?[]const u8, has_rope_freqs: bool) bool {
    const kind = scaling_type orelse return true;
    if (std.mem.eql(u8, kind, "none")) return true;
    if (std.mem.eql(u8, kind, "llama3")) return has_rope_freqs;

    return false;
}

// -- helpers ----------------------------------------------------------------

/// `loadWith` at one refusal level. The first shard gives the split keys, then the other shards
/// open in index order. An error unmaps every shard that this call mapped.
fn loadAt(
    comptime level: std.log.Level,
    io: Io,
    arena: Allocator,
    path: []const u8,
    opts: LoadOptions,
) LoadError!Loaded {
    // The prefault is the visible wait, so the announce comes first.
    const file = std.Io.Dir.path.basename(path);
    if (!opts.quiet) {
        log.info("loading {s}...", .{file});
    }

    const t_start = Io.Clock.Timestamp.now(io, .awake);
    var first = try openShard(level, io, arena, path, opts.prefault);
    const split = readSplit(level, first) catch |err| {
        first.map.close();
        return err;
    };
    const shards = arena.alloc(Shard, split.count) catch |err| {
        first.map.close();
        return err;
    };
    shards[0] = first;
    var n_open: u32 = 1;
    errdefer for (shards[0..n_open]) |*s| {
        s.map.close();
    };

    // Open the other shards. Each one must name its place in the split of the first.
    while (n_open < split.count) : (n_open += 1) {
        const shard_path = try shardPath(level, arena, path, n_open, split.count);
        shards[n_open] = openShard(level, io, arena, shard_path, opts.prefault) catch |err| {
            refuse(level, "{s}: shard {d} of {d} does not open: {t}", .{
                std.Io.Dir.path.basename(shard_path), n_open + 1, split.count, err,
            });
            return err;
        };
        checkShardKeys(level, shards[n_open], n_open, split) catch |err| {
            shards[n_open].map.close();
            return err;
        };
    }

    assert(n_open == split.count);
    const t_opened = Io.Clock.Timestamp.now(io, .awake);

    // Build the card from the first shard, then bind the tensors of every shard.
    const card = try cardFromParsed(first.parsed, file, level);
    const refs = try bindShards(level, arena, shards, split);
    try markRotations(refs, &card, file, level);

    const loaded: Loaded = .{
        .shards = shards,
        .parsed = first.parsed,
        .card = card,
        .tensors = refs,
    };
    const t_done = Io.Clock.Timestamp.now(io, .awake);
    if (!opts.quiet) {
        log.info("loaded {s}: {d} tensors, ctx {d}, {d:.0} MiB in {d:.0} ms", .{
            card.architecture,
            refs.len,
            card.context_length,
            mibOf(loaded.fileBytes()),
            time.msBetween(t_start, t_done),
        });
    }

    log.debug("  timings: map and parse of {d} shards {d:.1} ms | build {d:.1} ms", .{
        split.count,
        time.msBetween(t_start, t_opened),
        time.msBetween(t_opened, t_done),
    });
    return loaded;
}

/// Map one shard file and parse it. An error unmaps the file.
fn openShard(
    comptime level: std.log.Level,
    io: Io,
    arena: Allocator,
    path: []const u8,
    prefault: bool,
) LoadError!Shard {
    const file = std.Io.Dir.path.basename(path);
    const opened = if (prefault) mmap.openReadOnly(io, path) else mmap.openReadOnlyLazy(io, path);
    var map = opened catch |err| {
        if (err == error.ModelFileNotMapped) {
            refuse(level, "{s}: {s}", .{ file, file_map.not_mapped_message });
        }

        return err;
    };
    errdefer map.close();

    const parsed = parser.parse(arena, map.bytes()) catch |err| {
        refuse(level, "{s}: the GGUF file is not valid: {t}", .{ file, err });
        return err;
    };
    return .{ .map = map, .parsed = parsed, .file = file };
}

/// The split keys of the first shard. A file without `split.count` is one shard, and its own
/// tensors are all the tensors of the model.
fn readSplit(comptime level: std.log.Level, first: Shard) Error!Split {
    const meta: MetadataReader = .{ .parsed = first.parsed, .file = first.file, .level = level };
    const count = try meta.intOr("split.count", 1);
    if (count == 0 or count > split_count_max) {
        meta.fail("the key split.count holds {d}, and a model holds 1 to {d} shards", .{
            count, split_count_max,
        });
        return error.SplitMismatch;
    }

    const index = try meta.intOr("split.no", 0);
    if (index != 0) {
        meta.fail("the key split.no holds {d}, and the first shard holds 0. Name the file " ++
            "of shard 1", .{index});
        return error.SplitMismatch;
    }

    const own: u64 = first.parsed.tensors.len;
    const tensors: u64 = if (count == 1)
        try meta.intOr("split.tensors.count", @intCast(@min(own, std.math.maxInt(u32))))
    else
        try meta.int("split.tensors.count");
    if (count == 1 and tensors != own) {
        meta.fail("the key split.tensors.count holds {d}, and the file holds {d} tensors", .{
            tensors, own,
        });
        return error.SplitMismatch;
    }

    return .{ .count = count, .tensors = tensors };
}

/// Refuse a shard whose split keys disagree with the first shard.
fn checkShardKeys(
    comptime level: std.log.Level,
    shard: Shard,
    index: u32,
    split: Split,
) Error!void {
    assert(index >= 1);
    assert(index < split.count);

    const meta: MetadataReader = .{ .parsed = shard.parsed, .file = shard.file, .level = level };
    const got = [_]struct { key: []const u8, value: u64, want: u64 }{
        .{ .key = "split.no", .value = try meta.int("split.no"), .want = index },
        .{ .key = "split.count", .value = try meta.int("split.count"), .want = split.count },
        .{
            .key = "split.tensors.count",
            .value = try meta.int("split.tensors.count"),
            .want = split.tensors,
        },
    };
    for (got) |g| {
        if (g.value == g.want) continue;

        meta.fail("the key {s} holds {d}, and the shard {d} of this split holds {d}", .{
            g.key, g.value, index + 1, g.want,
        });
        return error.SplitMismatch;
    }
}

/// The path of shard `index` (from 0) of `count`. The first path must end in
/// `-00001-of-<count>.gguf`, the name form of a split, so the other names follow from it.
fn shardPath(
    comptime level: std.log.Level,
    arena: Allocator,
    first_path: []const u8,
    index: u32,
    count: u32,
) (Error || Allocator.Error)![]const u8 {
    assert(index < count);
    assert(count <= split_count_max);

    const form = "-{d:0>5}-of-{d:0>5}.gguf";
    var buf: [32]u8 = undefined;
    const first_end = std.fmt.bufPrint(&buf, form, .{ 1, count }) catch unreachable;
    if (!std.mem.endsWith(u8, first_path, first_end)) {
        refuse(level, "{s}: the model holds {d} shards, and the file name does not end in {s}, " ++
            "so the loader cannot name the other shards", .{
            std.Io.Dir.path.basename(first_path), count, first_end,
        });
        return error.SplitMismatch;
    }

    const stem = first_path[0 .. first_path.len - first_end.len];
    return std.fmt.allocPrint(arena, "{s}" ++ form, .{ stem, index + 1, count });
}

/// Bind the tensors of every shard with the checks of a single file, and join them into one
/// table. Refuse a tensor count other than the split states, and a name that two tensors hold.
fn bindShards(
    comptime level: std.log.Level,
    arena: Allocator,
    shards: []const Shard,
    split: Split,
) (Error || Allocator.Error)![]TensorRef {
    assert(shards.len == split.count);
    assert(shards.len >= 1);

    var total: u64 = 0;
    for (shards) |s| {
        total += s.parsed.tensors.len;
    }
    if (total != split.tensors) {
        refuse(level, "{s}: the {d} shards hold {d} tensors, and the key split.tensors.count " ++
            "holds {d}", .{ shards[0].file, shards.len, total, split.tensors });
        return error.SplitMismatch;
    }

    // The parser bounds each count by the bytes of its file, and the key is a 32-bit count.
    const total32: u32 = @intCast(total);

    const refs = try arena.alloc(TensorRef, total32);
    var at: usize = 0;
    for (shards, 0..) |*s, i| {
        const part = try bindTensors(arena, s.parsed, s.map.bytes(), s.file, level);
        for (part) |*r| {
            r.shard = @intCast(i);
        }

        @memcpy(refs[at..][0..part.len], part);
        at += part.len;
    }

    assert(at == refs.len);

    // A name lookup must find one tensor, so a repeated name refuses the model.
    var seen: std.StringHashMapUnmanaged(u32) = .empty;
    try seen.ensureTotalCapacity(arena, total32);
    for (refs) |r| {
        const entry = seen.getOrPutAssumeCapacity(r.name);
        if (entry.found_existing) {
            refuse(level, "{s}: the tensor {s} is in {s} and again in {s}", .{
                shards[0].file, r.name, shards[entry.value_ptr.*].file, shards[r.shard].file,
            });
            return error.TensorNameRepeated;
        }

        entry.value_ptr.* = r.shard;
    }

    return refs;
}

/// Refuse a card value that a runner turns into an index past its buffer. The zero and head
/// grouping checks run first.
fn checkCard(card: ModelCard, file: []const u8, comptime refusal_level: std.log.Level) Error!void {
    std.debug.assert(card.n_heads >= 1);
    std.debug.assert(card.n_kv_heads >= 1);
    std.debug.assert(card.gdn == null or card.inkling == null);
    std.debug.assert(card.inkling == null or card.qwen4 == null);

    // RoPE rotates pairs of the first `rope_dim_count` lanes of each head. The GPU binds a
    // factor buffer of one entry per pair, so the count holds one pair at least. Inkling-2 has
    // no RoPE, and its own rules refuse a count other than 0.
    const rope = card.rope_dim_count;
    const rope_bad = rope < 2 or rope % 2 != 0 or rope > card.head_dim;
    if (card.inkling == null and rope_bad) {
        refuse(
            refusal_level,
            "{s}: the RoPE dimension count {d} is not an even count in 2..{d}, the head width",
            .{ file, rope, card.head_dim },
        );
        return error.BadKeyValue;
    }

    // The norm divides by a root that holds the epsilon, and RoPE takes a power of the base.
    const floats = [_]struct { key: []const u8, value: f32 }{
        .{ .key = "attention.layer_norm_rms_epsilon", .value = card.rms_norm_eps },
        .{ .key = "rope.freq_base", .value = card.rope_freq_base },
    };
    for (floats) |f| {
        if (!std.math.isFinite(f.value) or !(f.value > 0)) {
            refuse(
                refusal_level,
                "{s}: the card value {s} is {d}, and it must be finite and above 0",
                .{ file, f.key, f.value },
            );
            return error.BadKeyValue;
        }
    }

    // The logits row holds one value per token, and the special ids index the token list.
    if (card.vocab_size == 0) {
        refuse(refusal_level, "{s}: the token list is empty", .{file});
        return error.BadKeyValue;
    }
    if (card.bos_token_id >= card.vocab_size or card.eos_token_id >= card.vocab_size) {
        refuse(
            refusal_level,
            "{s}: the BOS id {d} or the EOS id {d} is not below the token count {d}",
            .{ file, card.bos_token_id, card.eos_token_id, card.vocab_size },
        );
        return error.BadKeyValue;
    }

    // The layer files compute these widths as u32.
    const q_dim = try cardProduct(file, refusal_level, "head_count * key_length", .{
        card.n_heads, card.head_dim,
    });
    const kv_row = try cardProduct(file, refusal_level, "head_count_kv * key_length", .{
        card.n_kv_heads, card.head_dim,
    });
    if (kv_row > limits.max_kv_row_elems) {
        refuse(
            refusal_level,
            "{s}: the KV row of {d} elements passes the limit of {d}",
            .{ file, kv_row, limits.max_kv_row_elems },
        );
        return error.BadKeyValue;
    }

    if (card.gdn) |g| {
        try card_gdn.check(cardDims(card), g, q_dim, file, refusal_level);
    }
    if (card.inkling) |k| {
        try card_inkling.check(cardDims(card), k, card.moe.?, file, refusal_level);
    }
    if (card.qwen4) |q| {
        try card_qwen4.check(cardDims(card), q, card.gdn.?, card.moe.?, file, refusal_level);
    }
}

/// Mark one listed matrix. The file names it once, as a matrix, at a width with a sign vector.
fn markOne(
    ref: *TensorRef,
    rot: HadamardRotation,
    file: []const u8,
    comptime refusal_level: std.log.Level,
) Error!void {
    const names_key = hadamard_prefix ++ "weight_names";
    const t = &ref.tensor;
    if (t.n_dims != 2 or t.input_rotation != .none) {
        refuse(refusal_level, "{s}: the key {s} names {s} twice, or a tensor of {d} dims", .{
            file, names_key, ref.name, t.n_dims,
        });
        return error.BadKeyValue;
    }

    const width = t.shape[0];
    if (rot.signs(width) == null) {
        refuse(refusal_level, "{s}: the key {s} names {s}, and no sign vector has its width {d}", .{
            file, names_key, ref.name, width,
        });
        return error.BadKeyValue;
    }

    const ssm_out = std.mem.endsWith(u8, ref.name, ".ssm_out.weight");
    const regroup = if (ssm_out) rot.head_regroup else null;
    if (regroup) |r| {
        if (r.width() != width) {
            refuse(refusal_level, "{s}: {s} has the width {d}, and the GDN heads hold {d}", .{
                file, ref.name, width, r.width(),
            });
            return error.BadKeyValue;
        }
    }

    t.input_rotation = if (regroup != null) .hadamard_after_head_regroup else .hadamard;
}

fn findRef(refs: []TensorRef, name: []const u8) ?*TensorRef {
    for (refs) |*ref| {
        if (std.mem.eql(u8, ref.name, name)) return ref;
    }

    return null;
}

/// The address alignment that a typed in-place view of `t` needs.
fn elementAlign(t: dtype.GgmlType) usize {
    std.debug.assert(dtype.hasBlockGeometry(t));

    const need: usize = if (dtype.blockSize(t) == 1) dtype.bytesPerBlock(t) else 1;
    std.debug.assert(std.math.isPowerOfTwo(need));
    return need;
}

fn hasTensor(p: parser.Parsed, name: []const u8) bool {
    for (p.tensors) |ti| {
        if (std.mem.eql(u8, ti.name, name)) return true;
    }

    return false;
}

fn mibOf(bytes: usize) f64 {
    return @as(f64, @floatFromInt(bytes)) / (1024.0 * 1024.0);
}

fn lookupStringOptional(p: parser.Parsed, key: []const u8) ?[]const u8 {
    const v = findMetadata(p, key) orelse return null;
    return switch (v.*) {
        .string => |s| s,
        else => null,
    };
}

/// The first card dimension or GDN parameter that holds 0, or null. A zero breaks a division later.
fn zeroDim(dims: []const Dim, gdn: ?GdnParams) ?[]const u8 {
    for (dims) |d| {
        if (d.value == 0) return d.key;
    }

    const g = gdn orelse return null;
    inline for (@typeInfo(GdnParams).@"struct".fields) |f| {
        if (@field(g, f.name) == 0) return f.name;
    }

    return null;
}

/// Whether `card` holds the params of its `card_params` entry and no others.
fn holdsItsParams(card: ModelCard) bool {
    const want = card_params.get(card.arch);
    return want.gdn == (card.gdn != null) and want.moe == (card.moe != null) and
        want.inkling == (card.inkling != null) and want.qwen4 == (card.qwen4 != null);
}

/// The shared values of `card` that a card check reads. A field of `CardDims` that `ModelCard`
/// lacks, or holds at another type, fails the build here.
fn cardDims(card: ModelCard) CardDims {
    var dims: CardDims = undefined;
    inline for (@typeInfo(CardDims).@"struct".fields) |f| {
        @field(dims, f.name) = @field(card, f.name);
    }

    return dims;
}

// -- tests ------------------------------------------------------------------

test {
    _ = @import("widen.zig");
}

test "zeroDim: the first zero card dimension or GDN parameter, else null" {
    const good = [_]Dim{ .{ .key = "a", .value = 1 }, .{ .key = "b", .value = 7 } };
    const gdn: GdnParams = .{
        .conv_kernel = 4,
        .state_size = 128,
        .group_count = 16,
        .inner_size = 2048,
        .time_step_rank = 16,
        .full_attention_interval = 4,
    };
    const Case = struct { dims: []const Dim, gdn: ?GdnParams, want: ?[]const u8 };
    var no_interval = gdn;
    no_interval.full_attention_interval = 0;
    const zero_b = [_]Dim{ .{ .key = "a", .value = 1 }, .{ .key = "b", .value = 0 } };
    const cases = [_]Case{
        .{ .dims = &good, .gdn = null, .want = null },
        .{ .dims = &good, .gdn = gdn, .want = null },
        .{ .dims = &zero_b, .gdn = gdn, .want = "b" },
        .{ .dims = &good, .gdn = no_interval, .want = "full_attention_interval" },
    };
    for (cases) |c| {
        const got = zeroDim(c.dims, c.gdn);
        if (c.want) |w| {
            try std.testing.expectEqualStrings(w, got.?);
        } else {
            try std.testing.expect(got == null);
        }
    }
}

test "load and loadWith name their error set" {
    const returnedSet = struct {
        fn of(comptime f: type) type {
            return @typeInfo(@typeInfo(f).@"fn".return_type.?).error_union.error_set;
        }
    }.of;
    comptime std.debug.assert(returnedSet(@TypeOf(load)) == LoadError);
    comptime std.debug.assert(returnedSet(@TypeOf(loadWith)) == LoadError);
}

test "ropeScalingSupported: the engine loads only the scaling it applies" {
    // No scaling key, or an explicit `none`, needs nothing from the engine.
    try std.testing.expect(ropeScalingSupported(null, false));
    try std.testing.expect(ropeScalingSupported("none", false));
    // The llama3 factors apply only through the factor tensor.
    try std.testing.expect(ropeScalingSupported("llama3", true));
    try std.testing.expect(!ropeScalingSupported("llama3", false));
    // YaRN and linear scaling have no implementation, with or without the
    // tensor.
    try std.testing.expect(!ropeScalingSupported("yarn", false));
    try std.testing.expect(!ropeScalingSupported("yarn", true));
    try std.testing.expect(!ropeScalingSupported("linear", false));
    try std.testing.expect(!ropeScalingSupported("linear", true));
}

/// A small card of each family that every card rule accepts.
fn smallCard(comptime arch: Arch) ModelCard {
    var card: ModelCard = .{
        .arch = arch,
        .architecture = @tagName(arch),
        .n_layers = 4,
        .n_heads = 4,
        .n_kv_heads = 2,
        .head_dim = 16,
        .embedding_length = 32,
        .feed_forward_length = 64,
        .context_length = 64,
        .vocab_size = card_tokens.len,
        .rope_freq_base = 10000.0,
        .rope_dim_count = 8,
        .rms_norm_eps = 1e-6,
        .bos_token_id = 1,
        .eos_token_id = 2,
        .chat_template = "",
    };
    if (arch == .qwen35) {
        card.gdn = .{
            .conv_kernel = 4,
            .state_size = 16,
            .group_count = 2,
            .inner_size = 32,
            .time_step_rank = 2,
            .full_attention_interval = 4,
        };
    }
    if (arch == .inkling2_loop) {
        card.rope_dim_count = 0;
        var window_layers: std.bit_set.IntegerBitSet(limits.max_layers) = .initEmpty();
        window_layers.set(0);
        window_layers.set(2);
        card.inkling = .{
            .vocab_rows = 2 * card_tokens.len,
            .sliding_window = 8,
            .window_layers = window_layers,
            .conv_taps = limits.inkling_conv_taps,
            .rel_rank = 4,
            .rel_extent = 8,
            .qk_clip = 4.0,
            .rel_clip = 8.0,
            .log_scale_floor = 16,
            .log_scale_alpha = 0.1,
            .softcap = 30.0,
            .loop = .{ .start = 2, .stop = 4, .laps = 2, .gate_rank = 4, .block = 2 },
        };
        card.moe = .{
            .experts = 8,
            .experts_used = 2,
            .expert_ffn = 16,
            .weights_scale = 8.0,
            .situ_beta = 4.0,
            .situ_linear_beta = 25.0,
        };
    }
    if (arch == .qwen4exp) {
        card = qwen4SmallCard(card);
    }

    return card;
}

/// The engram hash arrays of the small Qwen4 card. The card borrows them.
const qwen4_multipliers = [_]u64{ 23, 1_000_003, 9_999_991 };
const qwen4_offsets = [_]u64{ 0, 3, 8, 15 };
const qwen4_rows = [_]u64{ 3, 5, 7, 11 };

/// `base` as a small Qwen4 card: four layers, layer 3 a sparse attention layer, layer 1 an engram
/// layer, and one next-token block, as the real file.
fn qwen4SmallCard(base: ModelCard) ModelCard {
    var card = base;
    card.nextn_layers = 1;
    card.feed_forward_length = 64;
    card.gdn = .{
        .conv_kernel = 4,
        .state_size = 8,
        .group_count = 2,
        .inner_size = 32,
        .time_step_rank = 4,
        .full_attention_interval = 4,
    };
    card.moe = .{
        .experts = 8,
        .experts_used = 2,
        .expert_ffn = 16,
        .weights_scale = 1.0,
        .situ_beta = 0,
        .situ_linear_beta = 0,
        .router = .softmax,
        .activation = .silu,
        .shared_ffn = 64,
    };
    var attention: std.bit_set.IntegerBitSet(limits.max_layers) = .initEmpty();
    attention.set(3);
    var engram_layers: std.bit_set.IntegerBitSet(limits.max_layers) = .initEmpty();
    engram_layers.set(1);
    card.qwen4 = .{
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
            .head_offsets = &qwen4_offsets,
            .head_rows = &qwen4_rows,
        },
    };
    return card;
}

const card_tokens = [_][]const u8{ "a", "b", "c", "d", "e", "f", "g", "h" };

/// The most metadata pairs of one test card.
const card_pairs_max = 48;

/// The storage of the metadata of one test card. The pairs borrow the per-layer arrays.
const CardBuf = struct {
    pairs: [card_pairs_max]parser.MetadataPair = undefined,
    heads: [limits.max_layers + 1]i32 = undefined,
    kv_heads: [limits.max_layers + 1]i32 = undefined,
    window_pattern: [limits.max_layers + 1]bool = undefined,
    recurrent: [limits.max_layers + 1]bool = undefined,
    ratios: [limits.max_layers + 1]i32 = undefined,
    sections: [card_qwen4.rope_section_count]i32 = undefined,
    engram_layers: [limits.max_layers]i32 = undefined,
};

/// The metadata pairs of `card` as a file holds them. The token list sets the vocab size. The
/// block count holds the next-token blocks, and their key is written only when the card has one.
/// An Inkling-2 card holds its head counts as per-layer arrays, as its file does.
fn cardMetadata(
    comptime arch: Arch,
    card: ModelCard,
    buf: *CardBuf,
) []const parser.MetadataPair {
    std.debug.assert(card.arch == arch);
    std.debug.assert(card.vocab_size <= card_tokens.len);
    const out = &buf.pairs;

    const p = @tagName(arch);
    const u = struct {
        fn of(x: u32) parser.Value {
            return .{ .u32_val = x };
        }
    }.of;
    const block_count = card.n_layers + card.nextn_layers;
    var heads = u(card.n_heads);
    var kv_heads = u(card.n_kv_heads);
    if (arch == .inkling2_loop) {
        std.debug.assert(block_count <= buf.heads.len);
        @memset(buf.heads[0..block_count], @intCast(card.n_heads));
        @memset(buf.kv_heads[0..block_count], @intCast(card.n_kv_heads));
        heads = .{ .array = .{ .i32s = buf.heads[0..block_count] } };
        kv_heads = .{ .array = .{ .i32s = buf.kv_heads[0..block_count] } };
    }

    const common = [_]parser.MetadataPair{
        .{ .key = "general.architecture", .value = .{ .string = p } },
        .{ .key = p ++ ".block_count", .value = u(block_count) },
        .{ .key = p ++ ".attention.head_count", .value = heads },
        .{ .key = p ++ ".attention.head_count_kv", .value = kv_heads },
        .{ .key = p ++ ".embedding_length", .value = u(card.embedding_length) },
        .{ .key = p ++ ".feed_forward_length", .value = u(card.feed_forward_length) },
        .{ .key = p ++ ".context_length", .value = u(card.context_length) },
        .{ .key = p ++ ".attention.key_length", .value = u(card.head_dim) },
        .{ .key = p ++ ".rope.dimension_count", .value = u(card.rope_dim_count) },
        .{
            .key = p ++ ".attention.layer_norm_rms_epsilon",
            .value = .{ .f32_val = card.rms_norm_eps },
        },
        .{ .key = p ++ ".rope.freq_base", .value = .{ .f32_val = card.rope_freq_base } },
        .{
            .key = "tokenizer.ggml.tokens",
            .value = .{ .array = .{ .strings = card_tokens[0..card.vocab_size] } },
        },
        .{ .key = "tokenizer.ggml.bos_token_id", .value = u(card.bos_token_id) },
        .{ .key = "tokenizer.ggml.eos_token_id", .value = u(card.eos_token_id) },
    };
    @memcpy(out[0..common.len], &common);
    var n: usize = common.len;
    // A Qwen4 file states no dense width.
    if (arch == .qwen4exp) {
        const at = 5;
        assert(std.mem.endsWith(u8, out[at].key, ".feed_forward_length"));
        std.mem.copyForwards(parser.MetadataPair, out[at .. n - 1], out[at + 1 .. n]);
        n -= 1;
    }
    if (card.nextn_layers > 0) {
        out[n] = .{ .key = p ++ ".nextn_predict_layers", .value = u(card.nextn_layers) };
        n += 1;
    }

    if (card.inkling) |k| return out[0 .. n + inklingMetadata(card, k, buf, out[n..])];

    const g = card.gdn orelse return out[0..n];
    if (card.qwen4) |q| {
        n += qwen4Metadata(card, q, buf, out[n..]);
    }

    const ssm = [_]parser.MetadataPair{
        .{ .key = p ++ ".ssm.conv_kernel", .value = u(g.conv_kernel) },
        .{ .key = p ++ ".ssm.state_size", .value = u(g.state_size) },
        .{ .key = p ++ ".ssm.group_count", .value = u(g.group_count) },
        .{ .key = p ++ ".ssm.inner_size", .value = u(g.inner_size) },
        .{ .key = p ++ ".ssm.time_step_rank", .value = u(g.time_step_rank) },
        .{ .key = p ++ ".full_attention_interval", .value = u(g.full_attention_interval) },
    };
    @memcpy(out[n..][0..ssm.len], &ssm);
    return out[0 .. n + ssm.len];
}

/// Write the Inkling-2 keys of `card` into `out`, and return their count.
fn inklingMetadata(
    card: ModelCard,
    k: InklingParams,
    buf: *CardBuf,
    out: []parser.MetadataPair,
) usize {
    const p = "inkling2_loop";
    const u = struct {
        fn of(x: u32) parser.Value {
            return .{ .u32_val = x };
        }
    }.of;
    const f = struct {
        fn of(x: f32) parser.Value {
            return .{ .f32_val = x };
        }
    }.of;
    const block_count = card.n_layers + card.nextn_layers;
    for (buf.window_pattern[0..block_count], 0..) |*w, layer| {
        w.* = layer < limits.max_layers and k.window_layers.isSet(layer);
    }

    const keys = [_]parser.MetadataPair{
        .{ .key = p ++ ".vocab_size", .value = u(k.vocab_rows) },
        .{ .key = p ++ ".vocab_size_unpadded", .value = u(card.vocab_size) },
        .{ .key = p ++ ".attention.sliding_window", .value = u(k.sliding_window) },
        .{
            .key = p ++ ".attention.sliding_window_pattern",
            .value = .{ .array = .{ .bools = buf.window_pattern[0..block_count] } },
        },
        .{ .key = p ++ ".attention.value_length", .value = u(card.head_dim) },
        .{ .key = p ++ ".attention.key_length_swa", .value = u(card.head_dim) },
        .{ .key = p ++ ".attention.value_length_swa", .value = u(card.head_dim) },
        .{ .key = p ++ ".shortconv.l_cache", .value = u(k.conv_taps) },
        .{ .key = p ++ ".attention.relative_length", .value = u(k.rel_rank) },
        .{ .key = p ++ ".attention.relative_extent", .value = u(k.rel_extent) },
        .{ .key = p ++ ".attention.qk_clip", .value = f(k.qk_clip) },
        .{ .key = p ++ ".attention.relative_clip", .value = f(k.rel_clip) },
        .{ .key = p ++ ".attention.log_scale_floor", .value = u(k.log_scale_floor) },
        .{ .key = p ++ ".attention.log_scale_alpha", .value = f(k.log_scale_alpha) },
        .{ .key = p ++ ".final_logit_softcapping", .value = f(k.softcap) },
        .{ .key = p ++ ".expert_count", .value = u(card.moe.?.experts) },
        .{ .key = p ++ ".expert_used_count", .value = u(card.moe.?.experts_used) },
        .{ .key = p ++ ".expert_feed_forward_length", .value = u(card.moe.?.expert_ffn) },
        .{ .key = p ++ ".expert_weights_scale", .value = f(card.moe.?.weights_scale) },
        .{ .key = p ++ ".activation.situ_beta", .value = f(card.moe.?.situ_beta) },
        .{ .key = p ++ ".activation.situ_linear_beta", .value = f(card.moe.?.situ_linear_beta) },
        .{ .key = p ++ ".loop.start", .value = u(k.loop.start) },
        .{ .key = p ++ ".loop.end", .value = u(k.loop.stop) },
        .{ .key = p ++ ".loop.count", .value = u(k.loop.laps) },
        .{ .key = p ++ ".loop.gate_rank", .value = u(k.loop.gate_rank) },
        .{ .key = p ++ ".attn_res.block_size", .value = u(k.loop.block) },
    };
    @memcpy(out[0..keys.len], &keys);
    return keys.len;
}

/// Write the Qwen4 and expert keys of `card` into `out`, and return their count. The next-token
/// blocks are attention blocks, as in the real file.
fn qwen4Metadata(
    card: ModelCard,
    q: Qwen4Params,
    buf: *CardBuf,
    out: []parser.MetadataPair,
) usize {
    const p = "qwen4exp";
    const u = struct {
        fn of(x: u32) parser.Value {
            return .{ .u32_val = x };
        }
    }.of;
    const block_count = card.n_layers + card.nextn_layers;
    for (0..block_count) |layer| {
        const attention = layer >= card.n_layers or q.isAttention(@intCast(layer));
        buf.recurrent[layer] = !attention;
        buf.ratios[layer] = if (attention) @intCast(q.indexer.group) else 0;
    }

    for (&buf.sections, q.rope_sections) |*x, section| {
        x.* = @intCast(section);
    }

    var n_engram: usize = 0;
    var it = q.engram.layers.iterator(.{});
    while (it.next()) |layer| : (n_engram += 1) {
        buf.engram_layers[n_engram] = @intCast(layer);
    }

    const m = card.moe.?;
    const e = q.engram;
    const keys = [_]parser.MetadataPair{
        .{ .key = p ++ ".attention.value_length", .value = u(card.head_dim) },
        .{
            .key = p ++ ".rope.dimension_sections",
            .value = .{ .array = .{ .i32s = &buf.sections } },
        },
        .{
            .key = p ++ ".attention.recurrent_layers",
            .value = .{ .array = .{ .bools = buf.recurrent[0..block_count] } },
        },
        .{
            .key = p ++ ".attention.compress_ratios",
            .value = .{ .array = .{ .i32s = buf.ratios[0..block_count] } },
        },
        .{ .key = p ++ ".hyper_connection.count", .value = u(q.streams) },
        .{ .key = p ++ ".hyper_connection.low_rank", .value = u(q.mix_rank) },
        .{ .key = p ++ ".attention.indexer.head_count", .value = u(q.indexer.heads) },
        .{ .key = p ++ ".attention.indexer.key_length", .value = u(q.indexer.key_width) },
        .{ .key = p ++ ".attention.indexer.top_k", .value = u(q.indexer.budget) },
        .{
            .key = p ++ ".ple.layers",
            .value = .{ .array = .{ .i32s = buf.engram_layers[0..n_engram] } },
        },
        .{ .key = p ++ ".ple.ngram_size", .value = u(e.ngram_size) },
        .{ .key = p ++ ".ple.heads_per_ngram", .value = u(e.heads_per_ngram) },
        .{ .key = p ++ ".ple.conv_kernel", .value = u(e.conv_kernel) },
        .{ .key = p ++ ".ple.eos_token_id", .value = u(e.eos_id) },
        .{ .key = p ++ ".ple.image_token_id", .value = u(e.image_id) },
        .{ .key = p ++ ".embedding_length_per_layer_input", .value = u(e.entry_width) },
        .{
            .key = p ++ ".ple.layer_multipliers",
            .value = .{ .array = .{ .u64s = e.multipliers } },
        },
        .{ .key = p ++ ".ple.head_offsets", .value = .{ .array = .{ .u64s = e.head_offsets } } },
        .{ .key = p ++ ".ple.head_vocab_sizes", .value = .{ .array = .{ .u64s = e.head_rows } } },
        .{ .key = p ++ ".expert_count", .value = u(m.experts) },
        .{ .key = p ++ ".expert_used_count", .value = u(m.experts_used) },
        .{ .key = p ++ ".expert_feed_forward_length", .value = u(m.expert_ffn) },
        .{ .key = p ++ ".expert_shared_feed_forward_length", .value = u(m.shared_ffn) },
    };
    @memcpy(out[0..keys.len], &keys);
    return keys.len;
}

/// Keep the GDN inner size equal to the value width after a change of its factors.
fn matchInnerSize(c: *ModelCard) void {
    const g = &c.gdn.?;
    g.inner_size = g.time_step_rank *% g.state_size;
}

/// One card field change and its expected result. Null: the card loads.
const CardCase = struct {
    arch: Arch,
    edit: *const fn (*ModelCard) void,
    want: ?Error,
};

fn expectCardCase(c: CardCase) !void {
    var card = switch (c.arch) {
        inline else => |a| smallCard(a),
    };
    c.edit(&card);
    var buf: CardBuf = .{};
    const metadata = switch (c.arch) {
        inline else => |a| cardMetadata(a, card, &buf),
    };
    const parsed: parser.Parsed = .{
        .header = undefined,
        .metadata = metadata,
        .tensors = &.{},
        .data_offset = 0,
        .alignment = 1,
    };

    const got = cardFromParsed(parsed, "case.gguf", .debug);
    if (c.want) |err| return std.testing.expectError(err, got);

    const loaded = try got;
    try std.testing.expectEqual(card.head_dim, loaded.head_dim);
    try std.testing.expectEqual(card.vocab_size, loaded.vocab_size);
    try std.testing.expectEqual(card.n_layers, loaded.n_layers);
    try std.testing.expectEqual(card.nextn_layers, loaded.nextn_layers);
    try std.testing.expectEqual(card.inkling, loaded.inkling);
    try std.testing.expectEqual(card.moe, loaded.moe);
    try std.testing.expectEqual(card.qwen4, loaded.qwen4);
}

test "cardFromParsed: each card rule refuses a file value that breaks it" {
    const E = struct {
        fn none(_: *ModelCard) void {}
        fn ropeOdd(c: *ModelCard) void {
            c.rope_dim_count = 7;
        }
        fn ropePastHead(c: *ModelCard) void {
            c.rope_dim_count = c.head_dim + 2;
        }
        fn vocabEmpty(c: *ModelCard) void {
            c.vocab_size = 0;
            c.bos_token_id = 0;
            c.eos_token_id = 0;
        }
        fn bosPastVocab(c: *ModelCard) void {
            c.bos_token_id = c.vocab_size;
        }
        fn eosPastVocab(c: *ModelCard) void {
            c.eos_token_id = c.vocab_size;
        }
        fn kvRowPastLimit(c: *ModelCard) void {
            c.head_dim = limits.max_kv_row_elems;
        }
        fn qWidthPast32Bits(c: *ModelCard) void {
            c.n_heads = 1 << 13;
            c.n_kv_heads = 1;
            c.head_dim = 1 << 19;
        }
        fn qGatePast32Bits(c: *ModelCard) void {
            c.n_heads = 1 << 12;
            c.n_kv_heads = 1;
            c.head_dim = 1 << 19;
        }
        fn stateSizePastLimit(c: *ModelCard) void {
            c.gdn.?.state_size = limits.gdn_head_dim * 2;
            matchInnerSize(c);
        }
        fn convKernelOne(c: *ModelCard) void {
            c.gdn.?.conv_kernel = 1;
        }
        fn keyWidthPast32Bits(c: *ModelCard) void {
            c.gdn.?.group_count = 1 << 28;
            matchInnerSize(c);
        }
        fn qkvWidthPast32Bits(c: *ModelCard) void {
            c.gdn.?.state_size = limits.gdn_head_dim;
            c.gdn.?.group_count = 1 << 24;
            matchInnerSize(c);
        }
        fn statePast32Bits(c: *ModelCard) void {
            c.gdn.?.time_step_rank = 1 << 24;
            matchInnerSize(c);
        }
        fn convRingPast32Bits(c: *ModelCard) void {
            c.gdn.?.conv_kernel = 1 << 30;
        }
        fn innerSizeOff(c: *ModelCard) void {
            c.gdn.?.inner_size += 1;
        }
        fn ropeZero(c: *ModelCard) void {
            c.rope_dim_count = 0;
        }
        fn epsZero(c: *ModelCard) void {
            c.rms_norm_eps = 0;
        }
        fn epsNegative(c: *ModelCard) void {
            c.rms_norm_eps = -1e-6;
        }
        fn epsNan(c: *ModelCard) void {
            c.rms_norm_eps = std.math.nan(f32);
        }
        fn epsInf(c: *ModelCard) void {
            c.rms_norm_eps = std.math.inf(f32);
        }
        fn freqBaseZero(c: *ModelCard) void {
            c.rope_freq_base = 0;
        }
        fn freqBaseNegative(c: *ModelCard) void {
            c.rope_freq_base = -10000;
        }
        fn freqBaseNan(c: *ModelCard) void {
            c.rope_freq_base = std.math.nan(f32);
        }
        fn freqBaseInf(c: *ModelCard) void {
            c.rope_freq_base = std.math.inf(f32);
        }
        fn stateBytesPastLayerLimit(c: *ModelCard) void {
            c.gdn.?.time_step_rank = 1 << 21;
            matchInnerSize(c);
        }
        fn valueHeadsNotWholeTiles(c: *ModelCard) void {
            c.gdn.?.time_step_rank = 3;
            matchInnerSize(c);
        }
        fn valueHeadsThreeTiles(c: *ModelCard) void {
            c.gdn.?.time_step_rank = 6;
            matchInnerSize(c);
        }
        fn nextnOne(c: *ModelCard) void {
            c.nextn_layers = 1;
        }
        fn trunkAtLimitNextnPast(c: *ModelCard) void {
            c.n_layers = limits.max_layers;
            c.nextn_layers = 1;
        }
        fn trunkPastLimit(c: *ModelCard) void {
            c.n_layers = limits.max_layers + 1;
        }
        fn blocksAtLimit(c: *ModelCard) void {
            c.n_layers = limits.max_layers;
            c.nextn_layers = limits.max_layers;
        }
        fn blocksPastLimit(c: *ModelCard) void {
            c.n_layers = 1;
            c.nextn_layers = block_count_max;
        }
        fn nextnPastTrunk(c: *ModelCard) void {
            c.nextn_layers = c.n_layers;
            c.n_layers = 0;
        }
        fn stateBytesPastModelLimit(c: *ModelCard) void {
            c.n_layers = 64;
            c.gdn.?.time_step_rank = 1 << 13;
            c.gdn.?.state_size = limits.gdn_head_dim / 2;
            matchInnerSize(c);
        }
    };
    const bad = error.BadKeyValue;
    const cases = [_]CardCase{
        .{ .arch = .llama, .edit = &E.none, .want = null },
        .{ .arch = .qwen35, .edit = &E.none, .want = null },
        .{ .arch = .inkling2_loop, .edit = &E.none, .want = null },
        .{ .arch = .llama, .edit = &E.ropeOdd, .want = bad },
        .{ .arch = .llama, .edit = &E.ropePastHead, .want = bad },
        .{ .arch = .llama, .edit = &E.vocabEmpty, .want = bad },
        .{ .arch = .llama, .edit = &E.bosPastVocab, .want = bad },
        .{ .arch = .qwen35, .edit = &E.eosPastVocab, .want = bad },
        .{ .arch = .inkling2_loop, .edit = &E.eosPastVocab, .want = bad },
        .{ .arch = .llama, .edit = &E.kvRowPastLimit, .want = bad },
        .{ .arch = .llama, .edit = &E.qWidthPast32Bits, .want = bad },
        .{ .arch = .qwen35, .edit = &E.qGatePast32Bits, .want = bad },
        .{ .arch = .qwen35, .edit = &E.stateSizePastLimit, .want = bad },
        .{ .arch = .qwen35, .edit = &E.convKernelOne, .want = bad },
        .{ .arch = .qwen35, .edit = &E.keyWidthPast32Bits, .want = bad },
        .{ .arch = .qwen35, .edit = &E.qkvWidthPast32Bits, .want = bad },
        .{ .arch = .qwen35, .edit = &E.statePast32Bits, .want = bad },
        .{ .arch = .qwen35, .edit = &E.convRingPast32Bits, .want = bad },
        .{ .arch = .qwen35, .edit = &E.stateBytesPastLayerLimit, .want = bad },
        .{ .arch = .qwen35, .edit = &E.stateBytesPastModelLimit, .want = bad },
        .{ .arch = .llama, .edit = &E.ropeZero, .want = bad },
        .{ .arch = .qwen35, .edit = &E.innerSizeOff, .want = bad },
        .{ .arch = .llama, .edit = &E.epsZero, .want = bad },
        .{ .arch = .qwen35, .edit = &E.epsNegative, .want = bad },
        .{ .arch = .llama, .edit = &E.epsNan, .want = bad },
        .{ .arch = .inkling2_loop, .edit = &E.epsInf, .want = bad },
        .{ .arch = .llama, .edit = &E.freqBaseZero, .want = bad },
        .{ .arch = .qwen35, .edit = &E.freqBaseNegative, .want = bad },
        .{ .arch = .llama, .edit = &E.freqBaseNan, .want = bad },
        .{ .arch = .llama, .edit = &E.freqBaseInf, .want = bad },
        .{ .arch = .qwen35, .edit = &E.valueHeadsNotWholeTiles, .want = bad },
        .{ .arch = .qwen35, .edit = &E.valueHeadsThreeTiles, .want = null },
        .{ .arch = .qwen35, .edit = &E.nextnOne, .want = null },
        .{ .arch = .qwen35, .edit = &E.trunkAtLimitNextnPast, .want = null },
        .{ .arch = .qwen35, .edit = &E.trunkPastLimit, .want = error.TooManyLayers },
        .{ .arch = .qwen35, .edit = &E.nextnPastTrunk, .want = bad },
        .{ .arch = .llama, .edit = &E.blocksAtLimit, .want = null },
        .{ .arch = .llama, .edit = &E.blocksPastLimit, .want = error.TooManyLayers },
        .{ .arch = .inkling2_loop, .edit = &E.nextnOne, .want = bad },
        .{ .arch = .inkling2_loop, .edit = &E.ropeOdd, .want = bad },
    } ++ inklingCardCases() ++ qwen4CardCases();
    // Every case runs, so one failure does not hide the next.
    var failed: u32 = 0;
    for (cases, 0..) |c, i| {
        expectCardCase(c) catch {
            std.debug.print("card case {d} failed\n", .{i});
            failed += 1;
        };
    }

    try std.testing.expectEqual(@as(u32, 0), failed);
}

/// One case for each Inkling-2 card rule, and the bounds that a rule keeps.
fn inklingCardCases() [70]CardCase {
    const E = struct {
        fn ropeEight(c: *ModelCard) void {
            c.rope_dim_count = 8;
        }
        fn rowsBelowTokens(c: *ModelCard) void {
            c.inkling.?.vocab_rows = c.vocab_size - 1;
        }
        fn rowsAtTokens(c: *ModelCard) void {
            c.inkling.?.vocab_rows = c.vocab_size;
        }
        fn rowsPastLimit(c: *ModelCard) void {
            c.inkling.?.vocab_rows = limits.max_vocab + 1;
        }
        fn windowZero(c: *ModelCard) void {
            c.inkling.?.sliding_window = 0;
        }
        fn windowPastContext(c: *ModelCard) void {
            c.inkling.?.sliding_window = limits.max_model_ctx + 1;
        }
        fn rankZero(c: *ModelCard) void {
            c.inkling.?.rel_rank = 0;
        }
        fn extentZero(c: *ModelCard) void {
            c.inkling.?.rel_extent = 0;
        }
        fn extentPastContext(c: *ModelCard) void {
            c.inkling.?.rel_extent = limits.max_model_ctx + 1;
        }
        fn floorZero(c: *ModelCard) void {
            c.inkling.?.log_scale_floor = 0;
        }
        fn tapsThree(c: *ModelCard) void {
            c.inkling.?.conv_taps = limits.inkling_conv_taps - 1;
        }
        fn tapsFive(c: *ModelCard) void {
            c.inkling.?.conv_taps = limits.inkling_conv_taps + 1;
        }
        fn expertsZero(c: *ModelCard) void {
            c.moe.?.experts = 0;
        }
        fn expertsPastLimit(c: *ModelCard) void {
            c.moe.?.experts = limits.moe_experts_max + 1;
        }
        fn expertsAtLimit(c: *ModelCard) void {
            c.moe.?.experts = limits.moe_experts_max;
            c.moe.?.experts_used = limits.moe_used_max;
        }
        fn usedZero(c: *ModelCard) void {
            c.moe.?.experts_used = 0;
        }
        fn usedPastExperts(c: *ModelCard) void {
            c.moe.?.experts_used = c.moe.?.experts + 1;
        }
        fn usedPastLimit(c: *ModelCard) void {
            c.moe.?.experts = limits.moe_experts_max;
            c.moe.?.experts_used = limits.moe_used_max + 1;
        }
        fn expertFfnZero(c: *ModelCard) void {
            c.moe.?.expert_ffn = 0;
        }
        fn gateRankZero(c: *ModelCard) void {
            c.inkling.?.loop.gate_rank = 0;
        }
        fn blockZero(c: *ModelCard) void {
            c.inkling.?.loop.block = 0;
        }
        fn startZero(c: *ModelCard) void {
            c.inkling.?.loop.start = 0;
        }
        fn startAtStop(c: *ModelCard) void {
            c.inkling.?.loop.start = c.inkling.?.loop.stop;
        }
        fn stopPastLayers(c: *ModelCard) void {
            c.inkling.?.loop.stop = c.n_layers + 2;
        }
        fn startOffBlock(c: *ModelCard) void {
            c.inkling.?.loop.start = 1;
        }
        fn stopOffBlock(c: *ModelCard) void {
            c.inkling.?.loop.stop = 3;
        }
        fn lapsOne(c: *ModelCard) void {
            c.inkling.?.loop.laps = 1;
        }
        fn visitsPastLimit(c: *ModelCard) void {
            c.inkling.?.loop.laps = limits.max_layer_visits;
        }
        fn visitsAtLimit(c: *ModelCard) void {
            // 4 layers and a core of 2 layers: 4 + 2 * 62 = 128 visits.
            c.inkling.?.loop.laps = (limits.max_layer_visits - c.n_layers) / 2 + 1;
        }
        fn lapsPast32Bits(c: *ModelCard) void {
            c.inkling.?.loop.laps = std.math.maxInt(u32);
        }
        fn qkClipZero(c: *ModelCard) void {
            c.inkling.?.qk_clip = 0;
        }
        fn relClipNan(c: *ModelCard) void {
            c.inkling.?.rel_clip = std.math.nan(f32);
        }
        fn softcapZero(c: *ModelCard) void {
            c.inkling.?.softcap = 0;
        }
        fn scaleNegative(c: *ModelCard) void {
            c.moe.?.weights_scale = -8.0;
        }
        fn betaInf(c: *ModelCard) void {
            c.moe.?.situ_beta = std.math.inf(f32);
        }
        fn linearBetaZero(c: *ModelCard) void {
            c.moe.?.situ_linear_beta = 0;
        }
        fn alphaNegative(c: *ModelCard) void {
            c.inkling.?.log_scale_alpha = -0.1;
        }
        fn alphaNan(c: *ModelCard) void {
            c.inkling.?.log_scale_alpha = std.math.nan(f32);
        }
        fn alphaZero(c: *ModelCard) void {
            c.inkling.?.log_scale_alpha = 0;
        }
        fn kvHeadsOffGroups(c: *ModelCard) void {
            c.n_kv_heads = 3;
        }
        fn rowsAtLimit(c: *ModelCard) void {
            c.inkling.?.vocab_rows = limits.max_vocab;
        }
        fn windowAtContext(c: *ModelCard) void {
            c.inkling.?.sliding_window = limits.max_model_ctx;
        }
        fn windowAtRingLimit(c: *ModelCard) void {
            c.inkling.?.sliding_window = limits.max_model_ctx + 1 - limits.step_rows_max;
            const rows = kv_budget.KvShape.Windowed.ringRows(c.inkling.?.sliding_window);
            assert(rows == limits.max_model_ctx);
        }
        fn windowPastRingLimit(c: *ModelCard) void {
            c.inkling.?.sliding_window = limits.max_model_ctx + 2 - limits.step_rows_max;
        }
        fn floorAtContext(c: *ModelCard) void {
            c.inkling.?.log_scale_floor = limits.max_model_ctx;
        }
        fn floorPastContext(c: *ModelCard) void {
            c.inkling.?.log_scale_floor = limits.max_model_ctx + 1;
        }
        fn rankAtLimit(c: *ModelCard) void {
            c.inkling.?.rel_rank = limits.rel_bias_rank_max;
        }
        fn rankPastLimit(c: *ModelCard) void {
            c.inkling.?.rel_rank = limits.rel_bias_rank_max + 1;
        }
        fn gateRankAtLimit(c: *ModelCard) void {
            c.inkling.?.loop.gate_rank = limits.loop_gate_rank_max;
        }
        fn gateRankPastLimit(c: *ModelCard) void {
            c.inkling.?.loop.gate_rank = limits.loop_gate_rank_max + 1;
        }
        fn expertFfnAtLimit(c: *ModelCard) void {
            c.moe.?.expert_ffn = limits.moe_expert_ffn_max;
        }
        fn expertFfnPastLimit(c: *ModelCard) void {
            c.moe.?.expert_ffn = limits.moe_expert_ffn_max + 1;
        }
        fn blockPastLimit(c: *ModelCard) void {
            c.inkling.?.loop.block = limits.max_layers + 1;
        }
        fn layersOffBlock(c: *ModelCard) void {
            c.n_layers = 5;
        }
        fn layersAtLimit(c: *ModelCard) void {
            c.n_layers = limits.max_layers;
        }
        fn layersAtLimitNextn(c: *ModelCard) void {
            c.n_layers = limits.max_layers;
            c.nextn_layers = 1;
        }
        fn ringAtLayerLimit(c: *ModelCard) void {
            // Core layer 2 holds 2 rings of 131068 rows at 4096 f32 bytes a row pair and 2 conv
            // states of 13056 bytes: 1073735168 bytes, the largest sum under 2^30.
            c.head_dim = 256;
            c.inkling.?.sliding_window = 131_068 + 1 - limits.step_rows_max;
        }
        fn ringPastLayerLimit(c: *ModelCard) void {
            ringAtLayerLimit(c);
            c.inkling.?.sliding_window += 1;
        }
        fn ringAtLayerExact(c: *ModelCard) void {
            // Core layer 2 holds 2 rings of 262138 rows at 2048 f32 bytes a row pair and 2 conv
            // states of 3 * 1024 * 4 bytes: 2 * (536858624 + 12288) = 2^30 bytes exactly.
            c.head_dim = 128;
            c.embedding_length = 256;
            c.inkling.?.sliding_window = 262_138 + 1 - limits.step_rows_max;
        }
        fn ringsPastSum(c: *ModelCard) void {
            // 64 window visits of 262144 rows at 256 bytes a row pair and a 1536-byte conv
            // state, and 2 global visits of 1536 bytes: 4295068672 bytes, past 2^32. Each layer
            // stays under 2^30.
            c.n_layers = limits.max_layers;
            c.inkling.?.window_layers = .initFull();
            c.inkling.?.window_layers.unset(3);
            c.inkling.?.sliding_window = limits.max_model_ctx + 1 - limits.step_rows_max;
        }
        fn globalVisitsAtLimit(c: *ModelCard) void {
            // Global layers 1 and 3, and a core of layer 3: 1 + 63 = 64 global visits.
            coreOfLayerThree(c, limits.max_layers - 1);
        }
        fn globalVisitsPastLimit(c: *ModelCard) void {
            coreOfLayerThree(c, limits.max_layers);
        }
        fn windowVisitsAtLimit(c: *ModelCard) void {
            // Window layers 0, 2, and 3, and a core of layer 3: 2 + 62 = 64 window visits.
            c.inkling.?.window_layers.set(3);
            coreOfLayerThree(c, limits.max_layers - 2);
        }
        fn windowVisitsPastLimit(c: *ModelCard) void {
            c.inkling.?.window_layers.set(3);
            coreOfLayerThree(c, limits.max_layers - 1);
        }
        /// A core of layer 3 alone for `laps` laps, in blocks of one layer.
        fn coreOfLayerThree(c: *ModelCard, laps: u32) void {
            c.inkling.?.loop.block = 1;
            c.inkling.?.loop.start = 3;
            c.inkling.?.loop.stop = 4;
            c.inkling.?.loop.laps = laps;
        }
        fn convPast32Bits(c: *ModelCard) void {
            c.embedding_length = 1 << 31;
        }
        fn tableAt32Bits(c: *ModelCard) void {
            // 65535 heads and a table of 65537 entries a head: 2^32 - 1 values, the u32 limit.
            tableOfHeads(c, 65_535);
        }
        fn tablePast32Bits(c: *ModelCard) void {
            tableOfHeads(c, 65_536);
        }
        fn biasProjectionAt32Bits(c: *ModelCard) void {
            // 64 values a head over 2^26 - 1 heads: 2^32 - 64 values.
            biasProjectionOfHeads(c, (1 << 26) - 1);
        }
        fn biasProjectionPast32Bits(c: *ModelCard) void {
            biasProjectionOfHeads(c, 1 << 26);
        }
        /// `heads` heads over one KV head, each with a relative bias rank of 64.
        fn biasProjectionOfHeads(c: *ModelCard, heads: u32) void {
            c.n_heads = heads;
            c.n_kv_heads = 1;
            c.inkling.?.rel_rank = limits.rel_bias_rank_max;
        }
        /// `heads` heads of width 16 over one KV head, at a relative extent of 65536.
        fn tableOfHeads(c: *ModelCard, heads: u32) void {
            c.n_heads = heads;
            c.n_kv_heads = 1;
            c.inkling.?.rel_extent = 65_536;
        }
        fn allWindow(c: *ModelCard) void {
            c.inkling.?.window_layers = .initFull();
            const pad: std.bit_set.Range = .{ .start = 4, .end = limits.max_layers };
            c.inkling.?.window_layers.setRangeValue(pad, false);
        }
    };
    const bad = error.BadKeyValue;
    const ink = Arch.inkling2_loop;
    return .{
        .{ .arch = ink, .edit = &E.ropeEight, .want = bad },
        .{ .arch = ink, .edit = &E.rowsBelowTokens, .want = bad },
        .{ .arch = ink, .edit = &E.rowsAtTokens, .want = null },
        .{ .arch = ink, .edit = &E.rowsPastLimit, .want = bad },
        .{ .arch = ink, .edit = &E.windowZero, .want = bad },
        .{ .arch = ink, .edit = &E.windowPastContext, .want = bad },
        .{ .arch = ink, .edit = &E.rankZero, .want = bad },
        .{ .arch = ink, .edit = &E.extentZero, .want = bad },
        .{ .arch = ink, .edit = &E.extentPastContext, .want = bad },
        .{ .arch = ink, .edit = &E.floorZero, .want = bad },
        .{ .arch = ink, .edit = &E.tapsThree, .want = bad },
        .{ .arch = ink, .edit = &E.tapsFive, .want = bad },
        .{ .arch = ink, .edit = &E.expertsZero, .want = bad },
        .{ .arch = ink, .edit = &E.expertsPastLimit, .want = bad },
        .{ .arch = ink, .edit = &E.expertsAtLimit, .want = null },
        .{ .arch = ink, .edit = &E.usedZero, .want = bad },
        .{ .arch = ink, .edit = &E.usedPastExperts, .want = bad },
        .{ .arch = ink, .edit = &E.usedPastLimit, .want = bad },
        .{ .arch = ink, .edit = &E.expertFfnZero, .want = bad },
        .{ .arch = ink, .edit = &E.gateRankZero, .want = bad },
        .{ .arch = ink, .edit = &E.blockZero, .want = bad },
        .{ .arch = ink, .edit = &E.startZero, .want = bad },
        .{ .arch = ink, .edit = &E.startAtStop, .want = bad },
        .{ .arch = ink, .edit = &E.stopPastLayers, .want = bad },
        .{ .arch = ink, .edit = &E.startOffBlock, .want = bad },
        .{ .arch = ink, .edit = &E.stopOffBlock, .want = bad },
        .{ .arch = ink, .edit = &E.lapsOne, .want = bad },
        .{ .arch = ink, .edit = &E.visitsPastLimit, .want = bad },
        .{ .arch = ink, .edit = &E.visitsAtLimit, .want = null },
        .{ .arch = ink, .edit = &E.lapsPast32Bits, .want = bad },
        .{ .arch = ink, .edit = &E.qkClipZero, .want = bad },
        .{ .arch = ink, .edit = &E.relClipNan, .want = bad },
        .{ .arch = ink, .edit = &E.softcapZero, .want = bad },
        .{ .arch = ink, .edit = &E.scaleNegative, .want = bad },
        .{ .arch = ink, .edit = &E.betaInf, .want = bad },
        .{ .arch = ink, .edit = &E.linearBetaZero, .want = bad },
        .{ .arch = ink, .edit = &E.alphaNegative, .want = bad },
        .{ .arch = ink, .edit = &E.alphaNan, .want = bad },
        .{ .arch = ink, .edit = &E.alphaZero, .want = null },
        .{ .arch = ink, .edit = &E.kvHeadsOffGroups, .want = bad },
        .{ .arch = ink, .edit = &E.allWindow, .want = null },
        .{ .arch = ink, .edit = &E.rowsAtLimit, .want = null },
        .{ .arch = ink, .edit = &E.windowAtContext, .want = bad },
        .{ .arch = ink, .edit = &E.windowAtRingLimit, .want = null },
        .{ .arch = ink, .edit = &E.windowPastRingLimit, .want = bad },
        .{ .arch = ink, .edit = &E.floorAtContext, .want = null },
        .{ .arch = ink, .edit = &E.floorPastContext, .want = bad },
        .{ .arch = ink, .edit = &E.rankAtLimit, .want = null },
        .{ .arch = ink, .edit = &E.rankPastLimit, .want = bad },
        .{ .arch = ink, .edit = &E.gateRankAtLimit, .want = null },
        .{ .arch = ink, .edit = &E.gateRankPastLimit, .want = bad },
        .{ .arch = ink, .edit = &E.expertFfnAtLimit, .want = null },
        .{ .arch = ink, .edit = &E.expertFfnPastLimit, .want = bad },
        .{ .arch = ink, .edit = &E.blockPastLimit, .want = bad },
        .{ .arch = ink, .edit = &E.layersOffBlock, .want = bad },
        .{ .arch = ink, .edit = &E.layersAtLimit, .want = null },
        .{ .arch = ink, .edit = &E.layersAtLimitNextn, .want = bad },
        .{ .arch = ink, .edit = &E.ringPastLayerLimit, .want = bad },
        .{ .arch = ink, .edit = &E.ringAtLayerLimit, .want = null },
        .{ .arch = ink, .edit = &E.convPast32Bits, .want = bad },
        .{ .arch = ink, .edit = &E.ringAtLayerExact, .want = null },
        .{ .arch = ink, .edit = &E.ringsPastSum, .want = bad },
        .{ .arch = ink, .edit = &E.globalVisitsAtLimit, .want = null },
        .{ .arch = ink, .edit = &E.globalVisitsPastLimit, .want = bad },
        .{ .arch = ink, .edit = &E.windowVisitsAtLimit, .want = null },
        .{ .arch = ink, .edit = &E.windowVisitsPastLimit, .want = bad },
        .{ .arch = ink, .edit = &E.tableAt32Bits, .want = null },
        .{ .arch = ink, .edit = &E.tablePast32Bits, .want = bad },
        .{ .arch = ink, .edit = &E.biasProjectionAt32Bits, .want = null },
        .{ .arch = ink, .edit = &E.biasProjectionPast32Bits, .want = bad },
    };
}

/// One case for each Qwen4 card rule, and the bounds that a rule keeps.
fn qwen4CardCases() [48]CardCase {
    const E = struct {
        const gap_offsets = [_]u64{ 0, 3, 9, 15 };
        const zero_rows = [_]u64{ 3, 0, 7, 11 };
        const zero_offsets = [_]u64{ 0, 3, 3, 10 };
        const wide_rows = [_]u64{ 3, 5, 7, 1 << 32 };
        fn none(_: *ModelCard) void {}
        fn streamsOne(c: *ModelCard) void {
            c.qwen4.?.streams = 1;
        }
        fn rankZero(c: *ModelCard) void {
            c.qwen4.?.mix_rank = 0;
        }
        fn stateWidthPast32Bits(c: *ModelCard) void {
            c.qwen4.?.streams = 1 << 28;
        }
        fn sectionsShort(c: *ModelCard) void {
            c.qwen4.?.rope_sections = .{ 2, 1, 0, 0 };
        }
        fn sectionsInLastPlace(c: *ModelCard) void {
            c.qwen4.?.rope_sections = .{ 2, 1, 0, 1 };
        }
        fn attentionOffInterval(c: *ModelCard) void {
            c.qwen4.?.attention_layers.set(1);
        }
        fn attentionNone(c: *ModelCard) void {
            c.qwen4.?.attention_layers.unset(3);
        }
        fn indexerHeadsZero(c: *ModelCard) void {
            c.qwen4.?.indexer.heads = 0;
        }
        fn indexerKeyBelowRope(c: *ModelCard) void {
            c.qwen4.?.indexer.key_width = c.rope_dim_count - 2;
        }
        fn indexerKeyAtRope(c: *ModelCard) void {
            c.qwen4.?.indexer.key_width = c.rope_dim_count;
        }
        fn budgetOffGroups(c: *ModelCard) void {
            c.qwen4.?.indexer.budget = 6;
        }
        fn budgetZero(c: *ModelCard) void {
            c.qwen4.?.indexer.budget = 0;
        }
        fn groupOne(c: *ModelCard) void {
            c.qwen4.?.indexer.group = 1;
        }
        fn budgetAtContext(c: *ModelCard) void {
            c.qwen4.?.indexer.budget = limits.max_model_ctx;
        }
        fn budgetPastContext(c: *ModelCard) void {
            c.qwen4.?.indexer.budget = limits.max_model_ctx + c.qwen4.?.indexer.group;
        }
        fn engramStatePastLayerLimit(c: *ModelCard) void {
            // A conv of 2^22 taps at dilation 3 over 64 state values holds more than 2^30 bytes.
            c.qwen4.?.engram.conv_kernel = 1 << 22;
        }
        fn openGroupsPastModelLimit(c: *ModelCard) void {
            // Each of 16 attention layers holds an open group of 1023 keys of 2^17 values.
            layersAtLimit(c);
            c.qwen4.?.indexer.group = 1 << 10;
            c.qwen4.?.indexer.budget = 1 << 10;
            c.qwen4.?.indexer.key_width = 1 << 17;
        }
        fn groupKeysPastTokenLimit(c: *ModelCard) void {
            // With a group of 1, each position adds a key of 2^28 values, so 2^30 bytes and more.
            c.qwen4.?.indexer.group = 1;
            c.qwen4.?.indexer.key_width = 1 << 28;
        }
        fn ngramOne(c: *ModelCard) void {
            c.qwen4.?.engram.ngram_size = 1;
            c.qwen4.?.engram.multipliers = qwen4_multipliers[0..1];
        }
        fn headsPerNgramZero(c: *ModelCard) void {
            c.qwen4.?.engram.heads_per_ngram = 0;
        }
        fn entryWidthZero(c: *ModelCard) void {
            c.qwen4.?.engram.entry_width = 0;
        }
        fn engramConvZero(c: *ModelCard) void {
            c.qwen4.?.engram.conv_kernel = 0;
        }
        fn multipliersShort(c: *ModelCard) void {
            c.qwen4.?.engram.multipliers = qwen4_multipliers[0..2];
        }
        fn offsetsShort(c: *ModelCard) void {
            c.qwen4.?.engram.head_offsets = qwen4_offsets[0..3];
        }
        fn offsetsGap(c: *ModelCard) void {
            c.qwen4.?.engram.head_offsets = &gap_offsets;
        }
        fn rowsZero(c: *ModelCard) void {
            c.qwen4.?.engram.head_rows = &zero_rows;
            c.qwen4.?.engram.head_offsets = &zero_offsets;
        }
        fn rowsPast32Bits(c: *ModelCard) void {
            c.qwen4.?.engram.head_rows = &wide_rows;
        }
        fn engramEosPastVocab(c: *ModelCard) void {
            c.qwen4.?.engram.eos_id = c.vocab_size;
        }
        fn imagePastVocab(c: *ModelCard) void {
            c.qwen4.?.engram.image_id = c.vocab_size;
        }
        fn engramOnAttention(c: *ModelCard) void {
            c.qwen4.?.engram.layers.set(3);
        }
        fn engramNone(c: *ModelCard) void {
            c.qwen4.?.engram.layers = .initEmpty();
        }
        fn expertsZero(c: *ModelCard) void {
            c.moe.?.experts = 0;
        }
        fn expertsPastLimit(c: *ModelCard) void {
            c.moe.?.experts = limits.moe_experts_max + 1;
        }
        fn expertsAtLimit(c: *ModelCard) void {
            c.moe.?.experts = limits.moe_experts_max;
            c.moe.?.experts_used = limits.moe_used_max;
        }
        fn usedZero(c: *ModelCard) void {
            c.moe.?.experts_used = 0;
        }
        fn usedPastExperts(c: *ModelCard) void {
            c.moe.?.experts_used = c.moe.?.experts + 1;
        }
        fn usedPastLimit(c: *ModelCard) void {
            c.moe.?.experts = limits.moe_experts_max;
            c.moe.?.experts_used = limits.moe_used_max + 1;
        }
        fn sharedZero(c: *ModelCard) void {
            c.moe.?.shared_ffn = 0;
            c.feed_forward_length = 0;
        }
        fn sharedPastLimit(c: *ModelCard) void {
            c.moe.?.shared_ffn = limits.moe_expert_ffn_max + 1;
            c.feed_forward_length = c.moe.?.shared_ffn;
        }
        fn expertFfnAtLimit(c: *ModelCard) void {
            c.moe.?.expert_ffn = limits.moe_expert_ffn_max;
        }
        fn expertFfnPastLimit(c: *ModelCard) void {
            c.moe.?.expert_ffn = limits.moe_expert_ffn_max + 1;
        }
        fn gdnInnerOff(c: *ModelCard) void {
            c.gdn.?.inner_size += 1;
        }
        fn nextnNone(c: *ModelCard) void {
            c.nextn_layers = 0;
        }
        fn layersAtLimit(c: *ModelCard) void {
            c.n_layers = limits.max_layers;
            var layer: u32 = 3;
            while (layer < c.n_layers) : (layer += 4) {
                c.qwen4.?.attention_layers.set(layer);
            }
        }
        fn kvHeadsOffGroups(c: *ModelCard) void {
            c.n_kv_heads = 3;
        }
        fn ropeOddQwen4(c: *ModelCard) void {
            c.rope_dim_count = 7;
        }
        fn ropePastIndexer(c: *ModelCard) void {
            c.rope_dim_count = 10;
            c.qwen4.?.rope_sections = .{ 3, 1, 1, 0 };
        }
    };
    const bad = error.BadKeyValue;
    const q = Arch.qwen4exp;
    return .{
        .{ .arch = q, .edit = &E.none, .want = null },
        .{ .arch = q, .edit = &E.streamsOne, .want = bad },
        .{ .arch = q, .edit = &E.rankZero, .want = bad },
        .{ .arch = q, .edit = &E.stateWidthPast32Bits, .want = bad },
        .{ .arch = q, .edit = &E.sectionsShort, .want = bad },
        .{ .arch = q, .edit = &E.sectionsInLastPlace, .want = null },
        .{ .arch = q, .edit = &E.attentionOffInterval, .want = bad },
        .{ .arch = q, .edit = &E.attentionNone, .want = bad },
        .{ .arch = q, .edit = &E.indexerHeadsZero, .want = bad },
        .{ .arch = q, .edit = &E.indexerKeyBelowRope, .want = bad },
        .{ .arch = q, .edit = &E.indexerKeyAtRope, .want = null },
        .{ .arch = q, .edit = &E.budgetOffGroups, .want = bad },
        .{ .arch = q, .edit = &E.budgetZero, .want = bad },
        .{ .arch = q, .edit = &E.groupOne, .want = null },
        .{ .arch = q, .edit = &E.ngramOne, .want = bad },
        .{ .arch = q, .edit = &E.headsPerNgramZero, .want = bad },
        .{ .arch = q, .edit = &E.entryWidthZero, .want = bad },
        .{ .arch = q, .edit = &E.engramConvZero, .want = bad },
        .{ .arch = q, .edit = &E.multipliersShort, .want = bad },
        .{ .arch = q, .edit = &E.offsetsShort, .want = bad },
        .{ .arch = q, .edit = &E.offsetsGap, .want = bad },
        .{ .arch = q, .edit = &E.rowsZero, .want = bad },
        .{ .arch = q, .edit = &E.rowsPast32Bits, .want = bad },
        .{ .arch = q, .edit = &E.engramEosPastVocab, .want = bad },
        .{ .arch = q, .edit = &E.imagePastVocab, .want = bad },
        .{ .arch = q, .edit = &E.engramOnAttention, .want = bad },
        .{ .arch = q, .edit = &E.engramNone, .want = null },
        .{ .arch = q, .edit = &E.expertsZero, .want = bad },
        .{ .arch = q, .edit = &E.expertsPastLimit, .want = bad },
        .{ .arch = q, .edit = &E.expertsAtLimit, .want = null },
        .{ .arch = q, .edit = &E.usedZero, .want = bad },
        .{ .arch = q, .edit = &E.usedPastExperts, .want = bad },
        .{ .arch = q, .edit = &E.usedPastLimit, .want = bad },
        .{ .arch = q, .edit = &E.sharedZero, .want = bad },
        .{ .arch = q, .edit = &E.sharedPastLimit, .want = bad },
        .{ .arch = q, .edit = &E.expertFfnAtLimit, .want = null },
        .{ .arch = q, .edit = &E.expertFfnPastLimit, .want = bad },
        .{ .arch = q, .edit = &E.gdnInnerOff, .want = bad },
        .{ .arch = q, .edit = &E.nextnNone, .want = null },
        .{ .arch = q, .edit = &E.layersAtLimit, .want = null },
        .{ .arch = q, .edit = &E.kvHeadsOffGroups, .want = bad },
        .{ .arch = q, .edit = &E.ropeOddQwen4, .want = bad },
        .{ .arch = q, .edit = &E.ropePastIndexer, .want = bad },
        .{ .arch = q, .edit = &E.budgetAtContext, .want = null },
        .{ .arch = q, .edit = &E.budgetPastContext, .want = bad },
        .{ .arch = q, .edit = &E.engramStatePastLayerLimit, .want = bad },
        .{ .arch = q, .edit = &E.openGroupsPastModelLimit, .want = bad },
        .{ .arch = q, .edit = &E.groupKeysPastTokenLimit, .want = bad },
    };
}

/// One metadata edit of a test file: `key` gets `value`, or leaves the file when `value` is null.
/// A key that the file does not hold is added.
const KeyEdit = struct { key: []const u8, value: ?parser.Value };

/// The most edits of one test file.
const key_edits_max = 4;

/// The card of the test file of `card` after `edits`.
fn cardWith(comptime arch: Arch, card: ModelCard, edits: []const KeyEdit) Error!ModelCard {
    assert(edits.len <= key_edits_max);
    var buf: CardBuf = .{};
    const base = cardMetadata(arch, card, &buf);
    var pairs: [card_pairs_max + key_edits_max]parser.MetadataPair = undefined;
    var n: usize = 0;
    next_pair: for (base) |pair| {
        for (edits) |e| {
            if (!std.mem.eql(u8, pair.key, e.key)) continue;

            if (e.value) |v| {
                pairs[n] = .{ .key = pair.key, .value = v };
                n += 1;
            }
            continue :next_pair;
        }

        pairs[n] = pair;
        n += 1;
    }

    next_edit: for (edits) |e| {
        for (base) |pair| {
            if (std.mem.eql(u8, pair.key, e.key)) continue :next_edit;
        }

        pairs[n] = .{ .key = e.key, .value = e.value.? };
        n += 1;
    }

    const parsed: parser.Parsed = .{
        .header = undefined,
        .metadata = pairs[0..n],
        .tensors = &.{},
        .data_offset = 0,
        .alignment = 1,
    };
    return cardFromParsed(parsed, "case.gguf", .debug);
}

/// The card of the small Inkling-2 test file after one edit.
fn inklingCardWith(key: []const u8, value: ?parser.Value) Error!ModelCard {
    const edits = [_]KeyEdit{.{ .key = key, .value = value }};
    return cardWith(.inkling2_loop, smallCard(.inkling2_loop), &edits);
}

test "cardFromParsed: the Inkling-2 read takes uniform per-layer arrays and refuses the rest" {
    const card = try inklingCardWith("general.name", .{ .string = "small" });
    const k = card.inkling.?;
    try std.testing.expectEqual(@as(u32, 4), card.n_heads);
    try std.testing.expectEqual(@as(u32, 2), card.n_kv_heads);
    try std.testing.expect(!k.isGlobal(0));
    try std.testing.expect(k.isGlobal(1));
    try std.testing.expect(!k.isGlobal(2));
    try std.testing.expect(k.isGlobal(3));
    try std.testing.expectEqual(@as(u32, 6), k.loop.visits(card.n_layers));

    const p = "inkling2_loop.";
    const ffn_key = p ++ "expert_feed_forward_length";
    const wrong = error.WrongKeyType;
    const Case = struct { key: []const u8, value: ?parser.Value, want: ?Error };
    const bad = error.BadKeyValue;
    const ints = struct {
        fn of(comptime xs: []const i32) parser.Value {
            return .{ .array = .{ .i32s = xs } };
        }
    }.of;
    const cases = [_]Case{
        .{ .key = p ++ "attention.head_count", .value = .{ .u32_val = 4 }, .want = null },
        .{
            .key = p ++ "attention.head_count",
            .value = .{ .array = .{ .u32s = &.{ 4, 4, 4, 4 } } },
            .want = null,
        },
        .{ .key = p ++ "attention.head_count", .value = ints(&.{ 4, 4, 2, 4 }), .want = bad },
        .{ .key = p ++ "attention.head_count", .value = ints(&.{ 4, 4, 4 }), .want = bad },
        .{ .key = p ++ "attention.head_count", .value = ints(&.{ 4, 4, 4, 4, 4 }), .want = bad },
        .{ .key = p ++ "attention.head_count", .value = ints(&.{ -4, -4, -4, -4 }), .want = bad },
        .{
            .key = p ++ "attention.head_count",
            .value = .{ .array = .{ .strings = &.{ "4", "4", "4", "4" } } },
            .want = error.WrongKeyType,
        },
        .{ .key = p ++ "attention.head_count_kv", .value = ints(&.{ 2, 2, 1, 2 }), .want = bad },
        .{ .key = p ++ "attention.head_count_kv", .value = null, .want = null },
        .{ .key = ffn_key, .value = ints(&.{ 16, 16, 16, 16 }), .want = null },
        .{ .key = ffn_key, .value = ints(&.{ 16, 8, 16, 16 }), .want = bad },
        .{
            .key = p ++ "attention.sliding_window_pattern",
            .value = .{ .array = .{ .bools = &.{ true, false, true } } },
            .want = bad,
        },
        .{
            .key = p ++ "attention.sliding_window_pattern",
            .value = ints(&.{ 1, 0, 1, 0 }),
            .want = error.WrongKeyType,
        },
        .{ .key = p ++ "vocab_size_unpadded", .value = .{ .u32_val = 7 }, .want = bad },
        .{ .key = p ++ "attention.value_length", .value = .{ .u32_val = 8 }, .want = bad },
        .{ .key = p ++ "attention.key_length_swa", .value = .{ .u32_val = 8 }, .want = bad },
        .{ .key = p ++ "attention.value_length_swa", .value = .{ .u32_val = 8 }, .want = bad },
        .{ .key = p ++ "attention.value_length", .value = null, .want = null },
        .{ .key = p ++ "loop.start", .value = null, .want = error.MissingKey },
        .{ .key = p ++ "vocab_size", .value = null, .want = error.MissingKey },
        .{ .key = p ++ "final_logit_softcapping", .value = null, .want = error.MissingKey },
        .{ .key = p ++ "attention.qk_clip", .value = .{ .string = "4" }, .want = wrong },
        .{ .key = hadamard_prefix ++ "version", .value = .{ .u32_val = 1 }, .want = bad },
        .{ .key = p ++ "attention.key_length", .value = null, .want = error.MissingKey },
        .{ .key = p ++ "rope.dimension_count", .value = null, .want = bad },
        .{ .key = p ++ "loop.varying", .value = .{ .bool_val = true }, .want = bad },
        .{ .key = p ++ "loop.varying", .value = .{ .bool_val = false }, .want = null },
        .{ .key = p ++ "loop.varying", .value = .{ .u32_val = 0 }, .want = wrong },
    };
    var failed: u32 = 0;
    for (cases, 0..) |c, i| {
        const got = inklingCardWith(c.key, c.value);
        const ok = if (c.want) |err| got == err else if (got) |_| true else |_| false;
        if (!ok) {
            std.debug.print("inkling read case {d} ({s}) failed\n", .{ i, c.key });
            failed += 1;
        }
    }

    try std.testing.expectEqual(@as(u32, 0), failed);
}

test "cardFromParsed: the Inkling-2 read refuses a file without each required key" {
    var buf: CardBuf = .{};
    const base = cardMetadata(.inkling2_loop, smallCard(.inkling2_loop), &buf);
    // The widths take the key width by default, and the KV heads take the head count. The rope
    // count gets its own case, because its default breaks the rule of the family.
    const optional = [_][]const u8{
        "attention.value_length",  "attention.key_length_swa", "attention.value_length_swa",
        "attention.head_count_kv", "rope.freq_base",           "rope.dimension_count",
    };
    var checked: u32 = 0;
    next_key: for (base) |pair| {
        const prefix = "inkling2_loop.";
        if (!std.mem.startsWith(u8, pair.key, prefix)) continue;
        for (optional) |o| {
            if (std.mem.eql(u8, pair.key[prefix.len..], o)) continue :next_key;
        }

        std.testing.expectError(error.MissingKey, inklingCardWith(pair.key, null)) catch |err| {
            std.debug.print("missing key {s}\n", .{pair.key});
            return err;
        };
        checked += 1;
    }

    // 7 shared keys and 23 Inkling-2 keys of `cardMetadata` are required.
    try std.testing.expectEqual(@as(u32, 30), checked);
}

test "cardFromParsed: per-layer arrays on every family, and an empty array" {
    const Case = struct { arch: Arch, nextn: u32, heads: parser.Value, want: ?Error };
    const bad = error.BadKeyValue;
    const u32s = struct {
        fn of(comptime xs: []const u32) parser.Value {
            return .{ .array = .{ .u32s = xs } };
        }
    }.of;
    const i32s = struct {
        fn of(comptime xs: []const i32) parser.Value {
            return .{ .array = .{ .i32s = xs } };
        }
    }.of;
    const cases = [_]Case{
        .{ .arch = .llama, .nextn = 0, .heads = u32s(&.{ 4, 4, 4, 4 }), .want = null },
        .{ .arch = .llama, .nextn = 0, .heads = u32s(&.{ 4, 2, 4, 4 }), .want = bad },
        .{ .arch = .llama, .nextn = 0, .heads = u32s(&.{ 4, 4, 4, 4, 4 }), .want = bad },
        // The array holds one value for each block, the next-token block too.
        .{ .arch = .qwen35, .nextn = 1, .heads = i32s(&.{ 4, 4, 4, 4, 4 }), .want = null },
        .{ .arch = .qwen35, .nextn = 1, .heads = i32s(&.{ 4, 4, 4, 4, 8 }), .want = bad },
    };
    for (cases) |c| {
        const got = switch (c.arch) {
            inline else => |a| arrayCard(a, c.nextn, c.heads, null),
        };
        if (c.want) |err| {
            try std.testing.expectError(err, got);
        } else {
            try std.testing.expectEqual(@as(u32, 4), (try got).n_heads);
        }
    }

    // A file of no blocks with an empty head array gets a refusal, not an assert.
    const empty: parser.Value = .{ .array = .{ .u32s = &.{} } };
    inline for (.{ Arch.llama, Arch.qwen35, Arch.inkling2_loop, Arch.qwen4exp }) |a| {
        try std.testing.expectError(bad, arrayCard(a, 0, empty, 0));
    }
}

/// The card of the small Qwen4 test file after one edit.
fn qwen4CardWith(key: []const u8, value: ?parser.Value) Error!ModelCard {
    const edits = [_]KeyEdit{.{ .key = key, .value = value }};
    return cardWith(.qwen4exp, smallCard(.qwen4exp), &edits);
}

test "cardFromParsed: the Qwen4 read takes its arrays at their types and lengths" {
    const card = try qwen4CardWith("general.name", .{ .string = "small" });
    const q = card.qwen4.?;
    try std.testing.expectEqual(@as(u32, 4), card.n_layers);
    try std.testing.expectEqual(@as(u32, 1), card.nextn_layers);
    try std.testing.expectEqual(@as(u32, 64), card.feed_forward_length);
    try std.testing.expect(q.isAttention(3));
    try std.testing.expect(!q.isAttention(2));
    try std.testing.expectEqual(@as(u32, 3), q.indexer.tail());
    try std.testing.expectEqual(@as(u32, 2), q.indexer.budgetGroups());
    try std.testing.expectEqual(@as(u32, 4), q.engram.heads());
    try std.testing.expectEqual(@as(u32, 3), q.engram.convDilation());
    try std.testing.expectEqual(@as(u64, 26), q.engram.tableRows());
    try std.testing.expectEqual(card_moe.Router.softmax, card.moe.?.router);
    try std.testing.expectEqual(@as(f32, 1.0), card.moe.?.weights_scale);

    const p = "qwen4exp.";
    const ratios_key = p ++ "attention.compress_ratios";
    const shared_key = p ++ "expert_shared_feed_forward_length";
    const wrong = error.WrongKeyType;
    const bad = error.BadKeyValue;
    const Case = struct { key: []const u8, value: ?parser.Value, want: ?Error };
    const ints = struct {
        fn of(comptime xs: []const i32) parser.Value {
            return .{ .array = .{ .i32s = xs } };
        }
    }.of;
    const bools = struct {
        fn of(comptime xs: []const bool) parser.Value {
            return .{ .array = .{ .bools = xs } };
        }
    }.of;
    const cases = [_]Case{
        .{ .key = p ++ "attention.value_length", .value = .{ .u32_val = 8 }, .want = bad },
        .{ .key = p ++ "rope.dimension_sections", .value = ints(&.{ 2, 1, 1 }), .want = bad },
        .{ .key = p ++ "rope.dimension_sections", .value = ints(&.{ 2, -1, 3, 0 }), .want = bad },
        .{
            .key = p ++ "rope.dimension_sections",
            .value = .{ .array = .{ .u32s = &.{ 2, 1, 1, 0 } } },
            .want = wrong,
        },
        .{
            .key = p ++ "attention.recurrent_layers",
            .value = bools(&.{ true, true, true, false }),
            .want = bad,
        },
        .{
            .key = p ++ "attention.recurrent_layers",
            .value = ints(&.{ 1, 1, 1, 0, 0 }),
            .want = wrong,
        },
        .{ .key = ratios_key, .value = ints(&.{ 0, 0, 0, 4 }), .want = bad },
        .{ .key = ratios_key, .value = ints(&.{ 0, 4, 0, 4, 4 }), .want = bad },
        .{ .key = ratios_key, .value = ints(&.{ 0, 0, 0, 0, 4 }), .want = bad },
        .{ .key = ratios_key, .value = ints(&.{ 0, 0, 0, -4, 4 }), .want = bad },
        // The next-token block is outside the trunk, so the read skips its ratio.
        .{ .key = ratios_key, .value = ints(&.{ 0, 0, 0, 4, 9 }), .want = null },
        .{ .key = p ++ "ple.layers", .value = ints(&.{-1}), .want = bad },
        .{ .key = p ++ "ple.layers", .value = ints(&.{ 1, 1 }), .want = bad },
        .{ .key = p ++ "ple.layers", .value = ints(&.{4}), .want = bad },
        .{ .key = p ++ "ple.layers", .value = ints(&.{ 0, 1, 2 }), .want = null },
        .{ .key = p ++ "ple.layer_multipliers", .value = ints(&.{ 1, 2, 3 }), .want = wrong },
        .{ .key = p ++ "ple.head_offsets", .value = null, .want = error.MissingKey },
        .{ .key = shared_key, .value = null, .want = error.MissingKey },
        .{ .key = p ++ "feed_forward_length", .value = .{ .u32_val = 7 }, .want = null },
        .{ .key = hadamard_prefix ++ "version", .value = .{ .u32_val = 1 }, .want = bad },
        .{ .key = p ++ "hyper_connection.count", .value = .{ .u16_val = 2 }, .want = null },
    };
    var failed: u32 = 0;
    for (cases, 0..) |c, i| {
        const got = qwen4CardWith(c.key, c.value);
        const ok = if (c.want) |err| got == err else if (got) |_| true else |_| false;
        if (!ok) {
            std.debug.print("qwen4 read case {d} ({s}) failed\n", .{ i, c.key });
            failed += 1;
        }
    }

    try std.testing.expectEqual(@as(u32, 0), failed);
}

test "cardFromParsed: the Qwen4 read refuses a file without each required key" {
    var buf: CardBuf = .{};
    const base = cardMetadata(.qwen4exp, smallCard(.qwen4exp), &buf);
    // The KV heads take the head count, the key width its share, and the rope values a default.
    // A file without the next-token key counts its block in the trunk, so another rule refuses.
    const optional = [_][]const u8{
        "attention.head_count_kv", "rope.freq_base",       "rope.dimension_count",
        "attention.key_length",    "nextn_predict_layers",
    };
    var checked: u32 = 0;
    next_key: for (base) |pair| {
        const prefix = "qwen4exp.";
        if (!std.mem.startsWith(u8, pair.key, prefix)) continue;
        for (optional) |o| {
            if (std.mem.eql(u8, pair.key[prefix.len..], o)) continue :next_key;
        }

        std.testing.expectError(error.MissingKey, qwen4CardWith(pair.key, null)) catch |err| {
            std.debug.print("missing key {s}\n", .{pair.key});
            return err;
        };
        checked += 1;
    }

    // 5 shared keys, 6 GDN keys, and 23 Qwen4 and expert keys of `cardMetadata` are required.
    try std.testing.expectEqual(@as(u32, 34), checked);
}

/// The card of the small test file of `arch` with `heads` as its head count. A non-null
/// `block_count` replaces the block count of the file.
fn arrayCard(
    comptime arch: Arch,
    nextn: u32,
    heads: parser.Value,
    block_count: ?u32,
) Error!ModelCard {
    var card = smallCard(arch);
    card.nextn_layers = nextn;
    const p = @tagName(arch);
    const edits = [_]KeyEdit{
        .{ .key = p ++ ".attention.head_count", .value = heads },
        .{ .key = p ++ ".block_count", .value = .{ .u32_val = block_count orelse 0 } },
    };
    const n_edits: usize = if (block_count == null) 1 else 2;
    return cardWith(arch, card, edits[0..n_edits]);
}

const BindCase = struct {
    dtype: dtype.GgmlType = .f32,
    shape: []const u64,
    data_offset: u64 = 0,
    offset_in_data: u64 = 0,
    file_len: usize = bind_capacity,
    /// Null binds, with the stride and the byte length below.
    want: ?Error = null,
    stride: u32 = 0,
    len: usize = 0,
};

const bind_capacity = 256;

/// One tensor descriptor binds over a 16-byte aligned file of `file_len`
/// bytes, or it fails with the error of the case.
fn checkBind(c: BindCase) !void {
    var file: [bind_capacity]u8 align(16) = @splat(0);
    var shape: [4]u64 = .{ 1, 1, 1, 1 };
    @memcpy(shape[0..c.shape.len], c.shape);
    const infos = [_]parser.TensorInfo{.{
        .name = "t",
        .dtype = c.dtype,
        .n_dims = @intCast(c.shape.len),
        .shape = shape,
        .offset_in_data = c.offset_in_data,
    }};
    const parsed: parser.Parsed = .{
        .header = .{ .version = 3, .tensor_count = 1, .metadata_kv_count = 0 },
        .metadata = &.{},
        .tensors = &infos,
        .data_offset = c.data_offset,
        .alignment = 1,
    };
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();

    const got = bindTensors(arena.allocator(), parsed, file[0..c.file_len], "case.gguf", .debug);
    if (c.want) |err| return std.testing.expectError(err, got);

    const refs = try got;
    try std.testing.expectEqual(@as(usize, 1), refs.len);
    try std.testing.expectEqual(c.stride, refs[0].tensor.byte_stride[0]);
    try std.testing.expectEqual(c.len, refs[0].tensor.data.len);
}

test "bindTensors: a descriptor binds inside the file at its stride, or fails typed" {
    const max_u32: u64 = std.math.maxInt(u32);
    const max_u64: u64 = std.math.maxInt(u64);
    const overflow = error.TensorSizeOverflow;
    const cases = [_]BindCase{
        .{ .shape = &.{ 4, 2 }, .stride = 16, .len = 32 },
        .{ .dtype = .q8_0, .shape = &.{ 32, 2 }, .offset_in_data = 2, .stride = 34, .len = 68 },
        .{ .dtype = .f16, .shape = &.{ 8, 3 }, .data_offset = 2, .stride = 16, .len = 48 },
        .{ .shape = &.{64}, .stride = 256, .len = 256 },
        // The element count fits 64 bits, and the byte size wraps to 0.
        .{ .shape = &.{ 1 << 31, 1 << 31, 4 }, .want = overflow },
        .{ .shape = &.{ 1 << 31, 1 << 31, 3 }, .want = overflow },
        .{ .shape = &.{ max_u32, max_u32, max_u32 }, .want = overflow },
        // The 2-byte stride fits 32 bits, and the f32 stride of the widened copy does not.
        .{ .dtype = .bf16, .shape = &.{1 << 30}, .want = overflow },
        .{ .dtype = .f16, .shape = &.{1 << 30}, .want = overflow },
        .{ .shape = &.{4}, .data_offset = 16, .offset_in_data = max_u64 - 7, .want = overflow },
        .{ .shape = &.{4}, .offset_in_data = max_u64 - 7, .want = overflow },
        .{ .shape = &.{ 4, 0 }, .want = error.BadTensorShape },
        .{ .shape = &.{ max_u32 + 1, 1 }, .want = error.BadTensorShape },
        .{ .dtype = .q8_0, .shape = &.{ 48, 2 }, .want = error.BadTensorShape },
        .{ .dtype = .q6_k, .shape = &.{ 32, 1 }, .want = error.BadTensorShape },
        .{ .shape = &.{ 4, 2 }, .file_len = 31, .want = error.NotEnoughBytes },
        .{ .shape = &.{64}, .offset_in_data = 4, .want = error.NotEnoughBytes },
        .{ .dtype = .iq2_xs, .shape = &.{256}, .want = error.UnsupportedTensorDtype },
        .{ .dtype = @enumFromInt(9999), .shape = &.{1}, .want = error.UnsupportedTensorDtype },
        .{ .shape = &.{4}, .data_offset = 2, .want = error.TensorDataUnaligned },
        .{ .dtype = .f16, .shape = &.{4}, .offset_in_data = 1, .want = error.TensorDataUnaligned },
    };
    for (cases) |c| {
        try checkBind(c);
    }
}

test "bindTensors: a tensor that starts inside the tensor before it refuses" {
    var file: [bind_capacity]u8 align(16) = @splat(0);
    // The second tensor starts at byte `at` of the data, and the first ends at byte 32.
    const Case = struct { at: u64, want: ?Error };
    const cases = [_]Case{
        .{ .at = 32, .want = null },
        .{ .at = 16, .want = error.TensorDataOverlap },
        .{ .at = 0, .want = error.TensorDataOverlap },
    };
    const shape: [4]u64 = .{ 8, 1, 1, 1 };
    for (cases) |c| {
        const infos = [_]parser.TensorInfo{
            .{ .name = "a", .dtype = .f32, .n_dims = 1, .shape = shape, .offset_in_data = 0 },
            .{ .name = "b", .dtype = .f32, .n_dims = 1, .shape = shape, .offset_in_data = c.at },
        };
        const parsed: parser.Parsed = .{
            .header = .{ .version = 3, .tensor_count = 2, .metadata_kv_count = 0 },
            .metadata = &.{},
            .tensors = &infos,
            .data_offset = 0,
            .alignment = 1,
        };
        var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
        defer arena.deinit();

        const got = bindTensors(arena.allocator(), parsed, &file, "case.gguf", .debug);
        if (c.want) |err| {
            try std.testing.expectError(err, got);
        } else {
            try std.testing.expectEqual(@as(usize, 2), (try got).len);
        }
    }
}

/// A random mutation of the parser sample: byte writes in the header, the metadata pairs, and the
/// tensor table, one 8-byte edge value, and one cut. `parse` then `bindTensors` gives a typed
/// error, or tensors inside the bytes with a stride that tiles the data and an aligned start.
fn checkParseBind(sample: *const parser.Sample, seed: u64) anyerror!void {
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();

    // Copy the sample and write random bytes.
    var bytes: [parser.sample_capacity]u8 align(16) = undefined;
    @memcpy(bytes[0..sample.len], sample.bytes[0..sample.len]);
    for (0..r.uintLessThan(usize, 4)) |_| {
        bytes[r.uintLessThan(usize, sample.table_end)] = r.int(u8);
    }

    // Write one 8-byte edge value.
    if (r.boolean()) {
        const edges = [_]u64{
            0,
            1,
            2,
            3,
            4,
            16,
            17,
            1 << 31,
            1 << 32,
            std.math.maxInt(u32),
            std.math.maxInt(u63),
            std.math.maxInt(u64),
            std.math.maxInt(u64) - 15,
        };
        const at = r.uintAtMost(usize, sample.table_end - 8);
        std.mem.writeInt(u64, bytes[at..][0..8], edges[r.uintLessThan(usize, edges.len)], .little);
    }

    // Cut the file at a random length.
    const len = if (r.uintLessThan(u8, 4) == 0) r.uintAtMost(usize, sample.len) else sample.len;
    const file = bytes[0..len];

    // Parse and bind in a bounded heap.
    var heap: [16 * 1024]u8 = undefined;
    var fba = std.heap.FixedBufferAllocator.init(&heap);
    const parsed = parser.parse(fba.allocator(), file) catch |err| {
        try std.testing.expect(err != error.OutOfMemory);
        return;
    };
    const refs = bindTensors(fba.allocator(), parsed, file, "sample.gguf", .debug) catch |err| {
        try std.testing.expect(err != error.OutOfMemory);
        return;
    };

    // Check that each tensor lies inside the file with a tiled stride.
    const lo = @intFromPtr(file.ptr);
    for (refs) |ref| {
        const t = ref.tensor;
        const at = @intFromPtr(t.data.ptr);
        try std.testing.expect(at >= lo and at + t.data.len <= lo + file.len);
        try std.testing.expectEqual(t.bytesRequired(), t.data.len);
        try std.testing.expectEqual(
            t.data.len,
            @as(usize, t.byte_stride[0]) * (t.numel() / t.shape[0]),
        );
        try std.testing.expectEqual(@as(usize, 0), at % elementAlign(t.dtype));
    }
}

test "property: parse then bind over a mutated sample binds inside the bytes or fails typed" {
    const sample = try parser.sampleGguf();
    try prop.forAll(
        .{ .site = 0x6767_B1D0, .cases = 4000 },
        &sample,
        u64,
        prop.genSeed(*const parser.Sample),
        checkParseBind,
    );
}

/// The block of the test rotation, and its three sign widths: the 32 of the hidden vector, the 64
/// of the FFN, and the 96 of the GDN value vector.
const test_block = 16;
const test_widths = [_]i32{ 32, 64, 96 };
const test_signs: [192]i32 = blk: {
    var signs: [192]i32 = undefined;
    for (&signs, 0..) |*s, i| {
        s.* = if ((i * 7) % 3 == 0) -1 else 1;
    }
    break :blk signs;
};

/// The value of each `prism.hadamard.<field>` key of a test file. Null: the file omits the key.
const HadamardKeys = struct {
    version: ?parser.Value = .{ .u32_val = 1 },
    tied_output: ?parser.Value = null,
    block_size: ?parser.Value = .{ .u32_val = test_block },
    transform: ?parser.Value = .{ .string = "normalized-sylvester-walsh-hadamard" },
    axis: ?parser.Value = .{ .string = "input-last-dimension" },
    sign_mode: ?parser.Value = .{ .string = "explicit" },
    sign_widths: ?parser.Value = .{ .array = .{ .i32s = &test_widths } },
    sign_values: ?parser.Value = .{ .array = .{ .i32s = &test_signs } },
    weight_names: ?parser.Value = .{ .array = .{ .strings = &.{
        "output.weight",
        "blk.0.ssm_out.weight",
        "blk.0.ffn_down.weight",
    } } },
    inverse_weight_names: ?parser.Value = .{ .array = .{ .strings = &.{embed_tensor} } },
    gdn_v_grouped: ?parser.Value = .{ .bool_val = true },
};

/// The small card of `arch` with six GDN value heads over two key heads, so the regroup moves
/// heads, and the value vector is 96 wide. The key head count and the repeat differ, so a swap of
/// the two shows.
fn rotationCard(comptime arch: Arch) ModelCard {
    var card = smallCard(arch);
    if (card.gdn) |*g| {
        g.time_step_rank = 6;
        g.inner_size = 96;
    }

    return card;
}

/// The card of a test file that holds the keys of `keys`.
fn rotationCardOf(comptime arch: Arch, keys: HadamardKeys) Error!ModelCard {
    var base: CardBuf = .{};
    const common = cardMetadata(arch, rotationCard(arch), &base);
    const n_keys = @typeInfo(HadamardKeys).@"struct".fields.len;
    var pairs: [card_pairs_max + n_keys]parser.MetadataPair = undefined;
    @memcpy(pairs[0..common.len], common);
    var len = common.len;
    inline for (@typeInfo(HadamardKeys).@"struct".fields) |f| {
        if (@field(keys, f.name)) |v| {
            pairs[len] = .{ .key = hadamard_prefix ++ f.name, .value = v };
            len += 1;
        }
    }

    const parsed: parser.Parsed = .{
        .header = undefined,
        .metadata = pairs[0..len],
        .tensors = &.{},
        .data_offset = 0,
        .alignment = 1,
    };
    return cardFromParsed(parsed, "case.gguf", .debug);
}

test "cardFromParsed: a valid rotation loads with its signs and its head regroup" {
    const card = try rotationCardOf(.qwen35, .{});
    const rot = card.hadamard_rotation.?;
    try std.testing.expectEqual(@as(u32, test_block), rot.block);
    try std.testing.expectEqualSlices(i32, test_signs[0..32], rot.signs(32).?);
    try std.testing.expectEqualSlices(i32, test_signs[32..96], rot.signs(64).?);
    try std.testing.expectEqualSlices(i32, test_signs[96..], rot.signs(96).?);
    try std.testing.expect(rot.signs(48) == null);
    try std.testing.expectEqual(@as(?usize, 0), rot.signOffset(32));
    try std.testing.expectEqual(@as(?usize, 32), rot.signOffset(64));
    try std.testing.expectEqual(@as(?usize, 96), rot.signOffset(96));
    try std.testing.expectEqual(@as(?usize, null), rot.signOffset(48));
    try std.testing.expectEqual(@as(u32, 96), rot.maxWidth());
    const r = rot.head_regroup.?;
    try std.testing.expectEqual(HeadRegroup{ .head_dim = 16, .key_heads = 2, .repeat = 3 }, r);

    // A file without the version key folds no matrix.
    const plain = try rotationCardOf(.qwen35, .{ .version = null });
    try std.testing.expect(plain.hadamard_rotation == null);

    // A Llama file folds its attention and its lm_head, with no head regroup.
    const llama = try rotationCardOf(.llama, .{
        .weight_names = .{ .array = .{ .strings = &.{ head_tensor, "blk.0.attn_q.weight" } } },
        .gdn_v_grouped = null,
    });
    const llama_rot = llama.hadamard_rotation.?;
    try std.testing.expect(llama_rot.head_regroup == null);
    try std.testing.expectEqual(@as(usize, 2), llama_rot.weight_names.len);
}

test "cardFromParsed: each Hadamard key refuses a value that breaks its rule" {
    const Case = struct { arch: Arch = .qwen35, keys: HadamardKeys, want: Error };
    const bad = error.BadKeyValue;
    const wrong = error.WrongKeyType;
    const missing = error.MissingKey;
    const S = parser.Value;
    const strings = struct {
        fn of(comptime names: []const []const u8) ?parser.Value {
            return .{ .array = .{ .strings = names } };
        }
    }.of;
    const signs_short: S = .{ .array = .{ .i32s = test_signs[0..191] } };
    var signs_zero = test_signs;
    signs_zero[5] = 0;
    const cases = [_]Case{
        .{ .keys = .{ .version = .{ .u32_val = 2 } }, .want = bad },
        .{ .keys = .{ .version = .{ .string = "1" } }, .want = wrong },
        .{ .keys = .{ .tied_output = .{ .bool_val = true } }, .want = bad },
        .{ .keys = .{ .tied_output = .{ .u32_val = 0 } }, .want = wrong },
        .{ .keys = .{ .block_size = .{ .u32_val = 12 } }, .want = bad },
        .{ .keys = .{ .block_size = .{ .u32_val = 0 } }, .want = bad },
        .{ .keys = .{ .block_size = null }, .want = missing },
        .{ .keys = .{ .transform = .{ .string = "walsh" } }, .want = bad },
        .{ .keys = .{ .axis = .{ .string = "output-first-dimension" } }, .want = bad },
        .{ .keys = .{ .sign_mode = .{ .string = "identity" } }, .want = bad },
        .{ .keys = .{ .sign_widths = .{ .array = .{ .i32s = &.{} } } }, .want = bad },
        .{ .keys = .{ .sign_widths = .{ .array = .{ .i32s = &.{ 32, 56, 8 } } } }, .want = bad },
        .{ .keys = .{ .sign_widths = .{ .array = .{ .i32s = &.{ 32, 32, 32 } } } }, .want = bad },
        .{ .keys = .{ .sign_widths = .{ .array = .{ .i32s = &.{ -32, 128 } } } }, .want = bad },
        .{ .keys = .{ .sign_widths = .{ .array = .{ .u32s = &.{ 32, 64 } } } }, .want = wrong },
        .{ .keys = .{ .sign_values = signs_short }, .want = bad },
        .{ .keys = .{ .sign_values = .{ .array = .{ .i32s = &signs_zero } } }, .want = bad },
        .{ .keys = .{ .sign_values = null }, .want = missing },
        .{ .keys = .{ .weight_names = strings(&.{}) }, .want = bad },
        .{ .keys = .{ .weight_names = strings(&.{"blk.0.ssm_alpha.weight"}) }, .want = bad },
        .{ .keys = .{ .weight_names = strings(&.{embed_tensor}) }, .want = bad },
        .{ .keys = .{ .weight_names = strings(&.{"blk.x.attn_q.weight"}) }, .want = bad },
        .{ .keys = .{ .weight_names = strings(&.{"blk.0.attn_q"}) }, .want = bad },
        .{
            .arch = .llama,
            .keys = .{ .weight_names = strings(&.{"blk.0.ssm_out.weight"}), .gdn_v_grouped = null },
            .want = bad,
        },
        .{ .keys = .{ .inverse_weight_names = null }, .want = missing },
        .{ .keys = .{ .inverse_weight_names = strings(&.{head_tensor}) }, .want = bad },
        .{ .keys = .{ .inverse_weight_names = strings(&.{}) }, .want = bad },
        .{ .arch = .llama, .keys = .{ .weight_names = strings(&.{head_tensor}) }, .want = bad },
        .{ .keys = .{ .gdn_v_grouped = .{ .u32_val = 1 } }, .want = wrong },
    };
    // Every case runs, so one failure does not hide the next.
    var failed: u32 = 0;
    for (cases, 0..) |c, i| {
        const got = switch (c.arch) {
            inline else => |a| rotationCardOf(a, c.keys),
        };
        std.testing.expectError(c.want, got) catch {
            std.debug.print("Hadamard key case {d} failed\n", .{i});
            failed += 1;
        };
    }

    try std.testing.expectEqual(@as(u32, 0), failed);
}

/// One tensor of a rotation test file. Only the name, the dtype, and the shape matter.
fn testRef(name: []const u8, t: dtype.GgmlType, shape: []const u32) TensorRef {
    var dims: [4]u32 = .{ 1, 1, 1, 1 };
    @memcpy(dims[0..shape.len], shape);
    return .{ .name = name, .tensor = .{
        .dtype = t,
        .n_dims = @intCast(shape.len),
        .shape = dims,
        .byte_stride = .{ 0, 0, 0, 0 },
        .data = &.{},
    } };
}

/// The tensors of a valid rotation test file, in the order of `markCase` edits.
fn rotationRefs() [5]TensorRef {
    const q2: dtype.GgmlType = .q2_0;
    return .{
        testRef(embed_tensor, q2, &.{ 32, 8 }),
        testRef(head_tensor, q2, &.{ 32, 8 }),
        testRef("blk.0.ssm_out.weight", q2, &.{ 96, 32 }),
        testRef("blk.0.ffn_down.weight", q2, &.{ 64, 32 }),
        testRef("blk.0.ssm_alpha.weight", .f32, &.{ 32, 4 }),
    };
}

test "markRotations: each listed matrix gets the rotation of its input" {
    const card = try rotationCardOf(.qwen35, .{});
    var refs = rotationRefs();
    try markRotations(&refs, &card, "case.gguf", .debug);
    const want = [_]tensor_mod.InputRotation{
        .none,
        .hadamard,
        .hadamard_after_head_regroup,
        .hadamard,
        .none,
    };
    for (refs, want) |ref, w| {
        try std.testing.expectEqual(w, ref.tensor.input_rotation);
    }

    // A card without a rotation marks no tensor.
    const plain = try rotationCardOf(.qwen35, .{ .version = null });
    var plain_refs = rotationRefs();
    try markRotations(&plain_refs, &plain, "case.gguf", .debug);
    for (plain_refs) |ref| {
        try std.testing.expectEqual(tensor_mod.InputRotation.none, ref.tensor.input_rotation);
    }
}

test "markRotations: a file that breaks the list of folded matrices refuses" {
    const Edit = *const fn (*[5]TensorRef) void;
    const E = struct {
        fn noOutput(r: *[5]TensorRef) void {
            r[1].name = "output_b.weight";
        }
        fn noEmbed(r: *[5]TensorRef) void {
            r[0].name = "token_embd_b.weight";
        }
        fn embedWidth(r: *[5]TensorRef) void {
            r[0].tensor.shape[0] = 48;
        }
        fn missingName(r: *[5]TensorRef) void {
            r[3].name = "blk.1.ffn_down.weight";
        }
        fn vector(r: *[5]TensorRef) void {
            r[3].tensor.n_dims = 1;
        }
        fn noSigns(r: *[5]TensorRef) void {
            r[3].tensor.shape[0] = 48;
        }
        fn regroupWidth(r: *[5]TensorRef) void {
            r[2].tensor.shape[0] = 32;
        }
        fn unlistedQ2(r: *[5]TensorRef) void {
            r[4].tensor.dtype = .q2_0;
        }
    };
    const card = try rotationCardOf(.qwen35, .{});
    const edits = [_]Edit{
        &E.noOutput,
        &E.noEmbed,
        &E.embedWidth,
        &E.missingName,
        &E.vector,
        &E.noSigns,
        &E.regroupWidth,
        &E.unlistedQ2,
    };
    for (edits) |edit| {
        var refs = rotationRefs();
        edit(&refs);
        try std.testing.expectError(error.BadKeyValue, markRotations(&refs, &card, "x", .debug));
    }

    // A name that the list holds twice refuses.
    const twice = try rotationCardOf(.qwen35, .{ .weight_names = .{ .array = .{ .strings = &.{
        "output.weight",
        "blk.0.ssm_out.weight",
        "blk.0.ffn_down.weight",
        "output.weight",
    } } } });
    var refs = rotationRefs();
    try std.testing.expectError(error.BadKeyValue, markRotations(&refs, &twice, "x", .debug));
}
