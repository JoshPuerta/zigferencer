//! Role. Build a `ModelCard` and a tensor list from a GGUF file. The loader maps the file, calls
//! the parser, and reads the architecture-specific metadata keys. The card is the typed view of the
//! metadata the engine needs. Each `TensorRef` holds a `Tensor` whose `data` slices into the map.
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

const std = @import("std");
const dtype = @import("../../core/dtype.zig");
const kv_budget = @import("../../core/kv_budget.zig");
const limits = @import("../../core/limits.zig");
const span = @import("../../core/span.zig");
const file_map = @import("../../os/file_map.zig");
const mmap = @import("../mmap.zig");
const parser = @import("parser.zig");
const prop = @import("../../core/utils/prop.zig");
const tensor_mod = @import("../../core/tensor.zig");
const Tensor = tensor_mod.Tensor;
const time = @import("../../core/utils/time.zig");
const Allocator = std.mem.Allocator;
const Io = std.Io;

const log = std.log.scoped(.gguf);
const assert = std.debug.assert;

// -- constants --------------------------------------------------------------

/// The tensor that holds the llama3 RoPE frequency factors.
pub const rope_freqs_tensor = "rope_freqs.weight";

/// The token embedding table. A model without `head_tensor` reads it as its lm_head too.
pub const embed_tensor = "token_embd.weight";

/// The lm_head of a model that does not tie it to the embedding table.
pub const head_tensor = "output.weight";

/// The norm before the lm_head.
pub const output_norm_tensor = "output_norm.weight";

/// The prefix of the metadata keys of the Hadamard rotation.
const hadamard_prefix = "prism.hadamard.";

/// The most sign vectors of one file. A folded matrix reads one of a few input widths.
const hadamard_sign_widths_max = 8;

/// The matrices of a family whose input the file can rotate, as the `<kind>` of
/// `blk.<layer>.<kind>.weight`. `output.weight` is foldable in every family.
const llama_foldable = [_][]const u8{
    "attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down",
};
const qwen35_foldable = llama_foldable ++ [_][]const u8{ "attn_qkv", "attn_gate", "ssm_out" };

/// The short-conv taps that the Inkling-2 ops read. A test pairs it with `inkling.conv_taps`,
/// because the loader sits below the ops.
const inkling_conv_taps = 4;

/// The most blocks of one file: `limits.max_layers` trunk layers and as many next-token blocks.
/// The per-layer arrays hold one value per block, so the read checks this bound first.
const block_count_max = 2 * limits.max_layers;

// -- types ------------------------------------------------------------------

pub const Error = error{
    MissingKey,
    WrongKeyType,
    UnsupportedArchitecture,
    NotEnoughBytes,
    BadKeyValue,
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
} || parser.Error;

/// What `load` and `loadWith` return: a refused file, or a failed map of the file.
pub const LoadError = Error || Allocator.Error || mmap.OpenError;

/// Architectures the engine understands. The `general.architecture` string is the metadata key
/// prefix.
pub const Arch = enum { llama, qwen35, inkling2_loop };

/// Gated-DeltaNet (linear-attention) parameters, under `qwen35.ssm.*`. Present only for `.qwen35`.
pub const GdnParams = struct {
    /// Causal depthwise conv kernel width over the q|k|v channels (= 4).
    conv_kernel: u32,
    /// Per-head recurrent state dimension d (= 128), the GDN "head_dim".
    state_size: u32,
    /// Number of GDN heads (= 16 on the 2B).
    group_count: u32,
    /// Width of v, z, and the readout: time_step_rank * state_size. The loader refuses another
    /// value, and only `inspect` reads it.
    inner_size: u32,
    /// Rank of the dt (time-step) projection feeding the decay gate (= 16).
    time_step_rank: u32,
    /// Every `full_attention_interval`-th layer is full softmax attention. The
    /// rest are GDN. Layer i is full iff (i+1) % interval == 0 (interval = 4).
    full_attention_interval: u32,

    /// True for the full-attention (softmax) layers, false for GDN layers. The rule holds for the
    /// trunk layers only, and the card counts no next-token block in `n_layers`.
    pub fn isFullAttention(self: GdnParams, layer: u32) bool {
        return (layer + 1) % self.full_attention_interval == 0;
    }
};

/// The mixture-of-experts values of an Inkling-2 card.
pub const MoeParams = struct {
    /// Experts of each layer, `expert_count`.
    experts: u32,
    /// Experts that one row selects, `expert_used_count`.
    experts_used: u32,
    /// Outputs of the gate half and of the up half of one expert, `expert_feed_forward_length`.
    expert_ffn: u32,
    /// The factor of the route weights, `expert_weights_scale`.
    weights_scale: f32,
    /// The tanh clip of the gate half in the SiTU activation, `activation.situ_beta`.
    situ_beta: f32,
    /// The tanh clip of the up half in the SiTU activation, `activation.situ_linear_beta`.
    situ_linear_beta: f32,
};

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
    moe: MoeParams,
    loop: LoopParams,

    /// True for the global layers, false for the window layers. The argument is a physical
    /// layer, so the runner maps a visit to its layer first.
    pub fn isGlobal(self: InklingParams, layer: u32) bool {
        assert(layer < limits.max_layers);
        return !self.window_layers.isSet(layer);
    }
};

/// The Hadamard rotation of a file with folded matrices. The slices borrow from the parse.
pub const HadamardRotation = struct {
    /// The order of one diagonal block of H, a power of two.
    block: u32,
    /// The input width of each sign vector, in file order. Each is a multiple of `block`.
    sign_widths: []const i32,
    /// The sign vectors back to back, in `sign_widths` order. Each value is +1 or -1.
    sign_values: []const i32,
    /// The folded matrices, by tensor name.
    weight_names: []const []const u8,
    /// The head order of the `ssm_out` input. Null: the file keeps the tiled order.
    head_regroup: ?HeadRegroup,

    /// The sign vector of the input width `width`, or null when the file holds none.
    pub fn signs(self: HadamardRotation, width: usize) ?[]const i32 {
        const offset = self.signOffset(width) orelse return null;
        return self.sign_values[offset..][0..width];
    }

    /// The index in `sign_values` of the first sign of the input width `width`, or null when the
    /// file holds no sign vector of that width.
    pub fn signOffset(self: HadamardRotation, width: usize) ?usize {
        assert(self.sign_widths.len <= hadamard_sign_widths_max);

        var offset: usize = 0;
        for (self.sign_widths) |w| {
            const len: usize = @intCast(w);
            if (len == width) return offset;

            offset += len;
        }

        return null;
    }

    /// The widest input of a rotated matrix, the row width of the rotation scratch.
    pub fn maxWidth(self: HadamardRotation) u32 {
        assert(self.sign_widths.len >= 1);

        var widest: u32 = 0;
        for (self.sign_widths) |w| {
            widest = @max(widest, @as(u32, @intCast(w)));
        }

        return widest;
    }
};

/// The head order of a GDN value vector that a folded `ssm_out` reads: `repeat` heads of each of
/// the `key_heads` key heads, side by side.
pub const HeadRegroup = struct {
    head_dim: u32,
    key_heads: u32,
    repeat: u32,

    pub fn width(self: HeadRegroup) u64 {
        return @as(u64, self.head_dim) * self.key_heads * self.repeat;
    }
};

pub const ModelCard = struct {
    arch: Arch,
    architecture: []const u8,
    name: ?[]const u8 = null,

    /// The trunk layers: `block_count` minus `nextn_layers`. Every runner, budget, and check
    /// reads this count.
    n_layers: u32,
    /// The next-token prediction blocks after the trunk, from `nextn_predict_layers`. The loader
    /// binds their tensors, and no runner reads them.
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

    /// The loop, MoE, and attention values of Inkling-2. Null for the other families.
    inkling: ?InklingParams = null,

    /// The rotation of the folded matrices. Null: the file folds no matrix.
    hadamard_rotation: ?HadamardRotation = null,

    /// The dimensions that size the KV, as a plain value for the planner. An Inkling-2 card
    /// counts its visits in the windowed form.
    pub fn kvShape(self: ModelCard) kv_budget.KvShape {
        assert(self.gdn == null or self.inkling == null);

        return .{
            .n_layers = self.n_layers,
            .kv_row_elems = self.n_kv_heads * self.head_dim,
            .windowed = if (self.inkling) |k| windowedShape(self, k) else null,
            .recurrent = if (self.gdn) |g| .{
                .full_attention_interval = g.full_attention_interval,
                .conv_kernel = g.conv_kernel,
                .state_size = g.state_size,
                .group_count = g.group_count,
                .time_step_rank = g.time_step_rank,
            } else null,
        };
    }
};

/// The visits of an Inkling-2 card by kind. The conv state of a visit holds `conv_taps - 1` past
/// steps of four streams: the K and V projections and the attention and MoE outputs.
fn windowedShape(card: ModelCard, k: InklingParams) kv_budget.KvShape.Windowed {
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

/// The global visits and the window visits of one token. Each kind holds one KV region a slot.
fn visitCounts(card: ModelCard, k: InklingParams) struct { global: u32, window: u32 } {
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
fn convElems(card: ModelCard, k: InklingParams) u64 {
    const kv_row: u64 = @as(u64, card.n_kv_heads) * card.head_dim;
    return @as(u64, k.conv_taps - 1) * (2 * kv_row + 2 * @as(u64, card.embedding_length));
}

pub const TensorRef = struct {
    name: []const u8,
    tensor: Tensor,
};

pub const Loaded = struct {
    map: mmap.Mapped,
    parsed: parser.Parsed,
    card: ModelCard,
    tensors: []const TensorRef,

    pub fn close(self: *Loaded) void {
        self.map.close();
    }
};

pub const LoadOptions = struct {
    /// Prefault all pages at map time, so the decode loop takes no page faults. Turn it off for
    /// a metadata-only reader such as `inspect`.
    prefault: bool = true,
    /// Suppress the `loading...` and `loaded...` info logs and log each refusal at `debug`, for a
    /// caller that reads many models and lists a bad file without its numbers.
    quiet: bool = false,
};

/// One dimension of the model card, named by its key after the arch prefix.
const Dim = struct { key: []const u8, value: u32 };

/// The metadata reads of one card. Each refusal logs one line with the file name, and the key or
/// the value that it refuses.
const MetadataReader = struct {
    parsed: parser.Parsed,
    file: []const u8,
    level: std.log.Level,

    fn fail(self: MetadataReader, comptime format: []const u8, args: anytype) void {
        switch (self.level) {
            inline else => |level| refuse(level, "{s}: " ++ format, .{self.file} ++ args),
        }
    }

    fn value(self: MetadataReader, key: []const u8) Error!*const parser.Value {
        return findMetadata(self.parsed, key) orelse {
            self.fail("the key {s} is missing", .{key});
            return error.MissingKey;
        };
    }

    fn wrongType(self: MetadataReader, key: []const u8, v: *const parser.Value) Error {
        self.fail("the key {s} holds a value of type {t}", .{ key, v.* });
        return error.WrongKeyType;
    }

    fn string(self: MetadataReader, key: []const u8) Error![]const u8 {
        const v = try self.value(key);
        return switch (v.*) {
            .string => |s| s,
            else => self.wrongType(key, v),
        };
    }

    fn strings(self: MetadataReader, key: []const u8) Error![]const []const u8 {
        const v = try self.value(key);
        return switch (v.*) {
            .array => |a| switch (a) {
                .strings => |s| s,
                else => self.wrongType(key, v),
            },
            else => self.wrongType(key, v),
        };
    }

    fn ints(self: MetadataReader, key: []const u8) Error![]const i32 {
        const v = try self.value(key);
        return switch (v.*) {
            .array => |a| switch (a) {
                .i32s => |s| s,
                else => self.wrongType(key, v),
            },
            else => self.wrongType(key, v),
        };
    }

    /// The values of a key that holds an array of bools.
    fn bools(self: MetadataReader, key: []const u8) Error![]const bool {
        const v = try self.value(key);
        return switch (v.*) {
            .array => |a| switch (a) {
                .bools => |s| s,
                else => self.wrongType(key, v),
            },
            else => self.wrongType(key, v),
        };
    }

    /// A count that the file holds as one value, or as an array of one value per layer. The
    /// runners size every layer alike, so an array of unequal values fails with its key.
    fn uniformInt(self: MetadataReader, key: []const u8, n_layers: u32) Error!u32 {
        const v = try self.value(key);
        const arr = switch (v.*) {
            .array => |a| a,
            else => return self.int(key),
        };

        return switch (arr) {
            inline .u32s, .i32s => |s| self.uniformOf(key, s, n_layers),
            else => self.wrongType(key, v),
        };
    }

    /// The value of an optional key. Only an absent key takes `default`. A bad value fails.
    fn uniformIntOr(self: MetadataReader, key: []const u8, n_layers: u32, default: u32) Error!u32 {
        if (findMetadata(self.parsed, key) == null) return default;
        return self.uniformInt(key, n_layers);
    }

    /// The one value of the per-layer array `s` of `key`. The array holds one value for each of
    /// the `n_layers` layers, and every value fits a `u32`.
    fn uniformOf(self: MetadataReader, key: []const u8, s: anytype, n_layers: u32) Error!u32 {
        if (s.len != n_layers) {
            self.fail("the key {s} holds {d} values, and the file holds {d} layers", .{
                key, s.len, n_layers,
            });
            return error.BadKeyValue;
        }
        if (s.len == 0) {
            self.fail("the key {s} is an array that holds no values", .{key});
            return error.BadKeyValue;
        }

        assert(s.len >= 1);
        for (s) |x| {
            if (x == s[0]) continue;

            self.fail("the key {s} holds {d} and {d}, and the engine reads one value for " ++
                "every layer", .{ key, s[0], x });
            return error.BadKeyValue;
        }

        return std.math.cast(u32, s[0]) orelse {
            self.fail("the key {s} holds {d}, which is not a 32-bit count", .{ key, s[0] });
            return error.BadKeyValue;
        };
    }

    /// The value of an optional key. Only an absent key takes `default`. A wrong type fails.
    fn boolOr(self: MetadataReader, key: []const u8, default: bool) Error!bool {
        const v = findMetadata(self.parsed, key) orelse return default;
        return switch (v.*) {
            .bool_val => |b| b,
            else => self.wrongType(key, v),
        };
    }

    /// Refuse a string key that holds another value than `want`.
    fn expectString(self: MetadataReader, key: []const u8, want: []const u8) Error!void {
        const got = try self.string(key);
        if (std.mem.eql(u8, got, want)) return;

        self.fail("the key {s} holds {s}, and the engine reads {s} only", .{ key, got, want });
        return error.BadKeyValue;
    }

    /// A value that does not fit a `u32` is a bad value, not a narrowing cast.
    fn int(self: MetadataReader, key: []const u8) Error!u32 {
        const v = try self.value(key);
        const wide: i128 = switch (v.*) {
            .u32_val => |u| u,
            .u64_val => |u| u,
            .i32_val => |i| i,
            .i64_val => |i| i,
            else => return self.wrongType(key, v),
        };

        return std.math.cast(u32, wide) orelse {
            self.fail("the key {s} holds {d}, which is not a 32-bit count", .{ key, wide });
            return error.BadKeyValue;
        };
    }

    /// The value of an optional key. Only an absent key takes `default`. A bad value fails.
    fn intOr(self: MetadataReader, key: []const u8, default: u32) Error!u32 {
        if (findMetadata(self.parsed, key) == null) return default;
        return self.int(key);
    }

    fn float(self: MetadataReader, key: []const u8) Error!f32 {
        const v = try self.value(key);
        return switch (v.*) {
            .f32_val => |x| x,
            .f64_val => |x| @floatCast(x),
            else => self.wrongType(key, v),
        };
    }

    /// The value of an optional key. Only an absent key takes `default`. A wrong type fails.
    fn floatOr(self: MetadataReader, key: []const u8, default: f32) Error!f32 {
        if (findMetadata(self.parsed, key) == null) return default;
        return self.float(key);
    }
};

// -- api --------------------------------------------------------------------

/// Load `path` with the default options: a prefaulted map and the info logs.
pub fn load(io: Io, arena: Allocator, path: []const u8) LoadError!Loaded {
    return loadWith(io, arena, path, .{});
}

/// Map `path`, parse it, and build the card and the tensor list. The arena owns every slice.
pub fn loadWith(
    io: Io,
    arena: Allocator,
    path: []const u8,
    opts: LoadOptions,
) LoadError!Loaded {
    const sp = span.begin(.model_load);
    defer sp.end();

    // Map the file. The prefault is the visible wait, so the announce comes first.
    const file = std.Io.Dir.path.basename(path);
    if (!opts.quiet) {
        log.info("loading {s}...", .{file});
    }

    const t_start = Io.Clock.Timestamp.now(io, .awake);
    const opened = if (opts.prefault)
        mmap.openReadOnly(io, path)
    else
        mmap.openReadOnlyLazy(io, path);
    var map = opened catch |err| {
        if (err == error.ModelFileNotMapped) {
            if (opts.quiet) {
                log.debug("{s}: {s}", .{ file, file_map.not_mapped_message });
            } else {
                log.err("{s}: {s}", .{ file, file_map.not_mapped_message });
            }
        }

        return err;
    };
    errdefer map.close();

    const bytes = map.bytes();
    const t_mapped = Io.Clock.Timestamp.now(io, .awake);

    // Parse the bytes.
    const parsed = parser.parse(arena, bytes) catch |err| {
        if (opts.quiet) {
            log.debug("{s}: the GGUF file is not valid: {t}", .{ file, err });
        } else {
            log.err("{s}: the GGUF file is not valid: {t}", .{ file, err });
        }

        return err;
    };
    const t_parsed = Io.Clock.Timestamp.now(io, .awake);

    // Build the card.
    const card = if (opts.quiet)
        try cardFromParsed(parsed, file, .debug)
    else
        try cardFromParsed(parsed, file, .err);

    // Bind the tensors and log the timings.
    const refs = if (opts.quiet)
        try bindTensors(arena, parsed, bytes, file, .debug)
    else
        try bindTensors(arena, parsed, bytes, file, .err);
    if (opts.quiet) {
        try markRotations(refs, &card, file, .debug);
    } else {
        try markRotations(refs, &card, file, .err);
    }

    const t_done = Io.Clock.Timestamp.now(io, .awake);
    if (!opts.quiet) {
        log.info("loaded {s}: {d} tensors, ctx {d}, {d:.0} MiB in {d:.0} ms", .{
            card.architecture,
            refs.len,
            card.context_length,
            mibOf(bytes.len),
            time.msBetween(t_start, t_done),
        });
    }

    log.debug("  timings: mmap {d:.1} ms | parse {d:.1} ms | build {d:.1} ms", .{
        time.msBetween(t_start, t_mapped),
        time.msBetween(t_mapped, t_parsed),
        time.msBetween(t_parsed, t_done),
    });

    return .{
        .map = map,
        .parsed = parsed,
        .card = card,
        .tensors = refs,
    };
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
    const ffn_length = try meta.int(pk(&kb, arch_str, ".feed_forward_length"));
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

    // Read the Gated-DeltaNet keys, which only qwen35 has.
    const gdn: ?GdnParams = if (arch == .qwen35) GdnParams{
        .conv_kernel = try meta.int(pk(&kb, arch_str, ".ssm.conv_kernel")),
        .state_size = try meta.int(pk(&kb, arch_str, ".ssm.state_size")),
        .group_count = try meta.int(pk(&kb, arch_str, ".ssm.group_count")),
        .inner_size = try meta.int(pk(&kb, arch_str, ".ssm.inner_size")),
        .time_step_rank = try meta.int(pk(&kb, arch_str, ".ssm.time_step_rank")),
        .full_attention_interval = try meta.int(pk(&kb, arch_str, ".full_attention_interval")),
    } else null;

    const hadamard_rotation = try readHadamard(meta, arch, gdn);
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
    const inkling: ?InklingParams = if (arch == .inkling2_loop)
        try readInkling(meta, arch_str, block_count, head_dim_explicit, vocab_size)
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
        .inkling = inkling,
        .hadamard_rotation = hadamard_rotation,
    };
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

/// Refuse a card value that a runner turns into an index past its buffer. The zero and head
/// grouping checks run first.
fn checkCard(card: ModelCard, file: []const u8, comptime refusal_level: std.log.Level) Error!void {
    std.debug.assert(card.n_heads >= 1);
    std.debug.assert(card.n_kv_heads >= 1);
    std.debug.assert(card.gdn == null or card.inkling == null);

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
        try checkGdn(card, g, q_dim, file, refusal_level);
    }
    if (card.inkling) |k| {
        try checkInkling(card, k, file, refusal_level);
    }
}

/// The Inkling-2 values of the file. The read refuses a per-layer array of unequal values, a
/// token count other than `vocab_size_unpadded`, and a value width other than the key width.
fn readInkling(
    meta: MetadataReader,
    arch_str: []const u8,
    block_count: u32,
    head_dim: u32,
    n_tokens: u32,
) Error!InklingParams {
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

    const moe: MoeParams = .{
        .experts = try meta.int(pk(&kb, arch_str, ".expert_count")),
        .experts_used = try meta.int(pk(&kb, arch_str, ".expert_used_count")),
        .expert_ffn = try meta.uniformInt(
            pk(&kb, arch_str, ".expert_feed_forward_length"),
            block_count,
        ),
        .weights_scale = try meta.float(pk(&kb, arch_str, ".expert_weights_scale")),
        .situ_beta = try meta.float(pk(&kb, arch_str, ".activation.situ_beta")),
        .situ_linear_beta = try meta.float(pk(&kb, arch_str, ".activation.situ_linear_beta")),
    };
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

    return .{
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
        .moe = moe,
        .loop = loop,
    };
}

/// The Inkling-2 rules: no RoPE and no next-token block, the table rows cover the tokens, the
/// short conv has the taps of `inkling.shortConv`, the MoE fits the stack bounds of the router,
/// and the loop core is a run of whole blocks that runs twice or more.
fn checkInkling(
    card: ModelCard,
    k: InklingParams,
    file: []const u8,
    comptime refusal_level: std.log.Level,
) Error!void {
    assert(card.arch == .inkling2_loop);
    assert(card.gdn == null);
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
        .{ .key = "expert_count", .value = k.moe.experts },
        .{ .key = "expert_used_count", .value = k.moe.experts_used },
        .{ .key = "expert_feed_forward_length", .value = k.moe.expert_ffn },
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
        .{ .key = "expert_weights_scale", .value = k.moe.weights_scale },
        .{ .key = "activation.situ_beta", .value = k.moe.situ_beta },
        .{ .key = "activation.situ_linear_beta", .value = k.moe.situ_linear_beta },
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

    try checkInklingTables(card, k, file, refusal_level);
    try checkInklingLoop(card, k, file, refusal_level);
    try checkInklingState(card, k, file, refusal_level);
}

/// The planner sizes the state of one slot at f32 KV under the two ceilings of `limits.zig`. A
/// layer holds the rings and the conv states of all its visits.
fn checkInklingState(
    card: ModelCard,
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

    const shape = card.kvShape().windowed.?;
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
    card: ModelCard,
    k: InklingParams,
    file: []const u8,
    comptime refusal_level: std.log.Level,
) Error!void {
    assert(card.vocab_size >= 1);
    assert(k.moe.experts >= 1);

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
        .{ .key = "expert_feed_forward_length", .value = k.moe.expert_ffn, .max = ffn_max },
        .{ .key = "attn_res.block_size", .value = k.loop.block, .max = limits.max_layers },
    };
    for (caps) |c| {
        if (c.value <= c.max) continue;

        refuse(refusal_level, "{s}: the card value {s} is {d}, past the limit of {d}", .{
            file, c.key, c.value, c.max,
        });
        return error.BadKeyValue;
    }

    if (k.conv_taps != inkling_conv_taps) {
        refuse(
            refusal_level,
            "{s}: the card value shortconv.l_cache is {d}, and the short conv reads {d} taps",
            .{ file, k.conv_taps, inkling_conv_taps },
        );
        return error.BadKeyValue;
    }

    if (k.moe.experts > limits.moe_experts_max) {
        refuse(refusal_level, "{s}: the card value expert_count {d} passes the limit of {d}", .{
            file, k.moe.experts, limits.moe_experts_max,
        });
        return error.BadKeyValue;
    }

    const used = k.moe.experts_used;
    if (used > k.moe.experts or used > limits.moe_used_max) {
        refuse(
            refusal_level,
            "{s}: the card value expert_used_count {d} passes expert_count {d} or the limit of {d}",
            .{ file, used, k.moe.experts, limits.moe_used_max },
        );
        return error.BadKeyValue;
    }
}

/// The loop rules: the core `[start, stop)` lies inside the layers, starts and stops on a block
/// boundary, and runs at least twice. The visits fit `limits.max_layer_visits`, and the visits
/// of each kind fit `limits.max_layers`.
fn checkInklingLoop(
    card: ModelCard,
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

/// The Qwen3.5 rules: the GDN state fits the scratch of the kernels, the conv ring holds at least
/// one past step, and every GDN width fits a u32.
fn checkGdn(
    card: ModelCard,
    g: GdnParams,
    q_dim: u32,
    file: []const u8,
    comptime refusal_level: std.log.Level,
) Error!void {
    std.debug.assert(card.arch == .qwen35);
    std.debug.assert(q_dim >= 1);

    if (g.state_size > limits.gdn_head_dim) {
        refuse(
            refusal_level,
            "{s}: the GDN state size {d} passes the limit of {d}",
            .{ file, g.state_size, limits.gdn_head_dim },
        );
        return error.BadKeyValue;
    }
    if (g.conv_kernel < 2) {
        refuse(
            refusal_level,
            "{s}: the GDN conv kernel {d} is less than 2",
            .{ file, g.conv_kernel },
        );
        return error.BadKeyValue;
    }

    // The q projection interleaves q and the attention gate per head.
    _ = try cardProduct(file, refusal_level, "2 * head_count * key_length", .{ 2, q_dim });
    const key_dim = try cardProduct(file, refusal_level, "group_count * state_size", .{
        g.group_count, g.state_size,
    });
    const value_dim = try cardProduct(file, refusal_level, "time_step_rank * state_size", .{
        g.time_step_rank, g.state_size,
    });
    if (g.inner_size != value_dim) {
        refuse(
            refusal_level,
            "{s}: the GDN inner size {d} differs from time_step_rank * state_size, {d}",
            .{ file, g.inner_size, value_dim },
        );
        return error.BadKeyValue;
    }

    // Each key head serves a whole tile of value heads. The zero check ran before this one.
    std.debug.assert(g.group_count >= 1);
    if (g.time_step_rank % g.group_count != 0) {
        refuse(
            refusal_level,
            "{s}: the GDN value heads {d} do not split into groups over {d} key heads",
            .{ file, g.time_step_rank, g.group_count },
        );
        return error.BadKeyValue;
    }

    const qkv_wide = 2 * @as(u64, key_dim) + value_dim;
    const qkv = std.math.cast(u32, qkv_wide) orelse {
        refuse(
            refusal_level,
            "{s}: the GDN qkv width {d} passes 32 bits",
            .{ file, qkv_wide },
        );
        return error.BadKeyValue;
    };
    const state = try cardProduct(file, refusal_level, "time_step_rank * state_size^2", .{
        value_dim, g.state_size,
    });
    const conv = try cardProduct(file, refusal_level, "(conv_kernel - 1) * qkv width", .{
        g.conv_kernel - 1, qkv,
    });

    // The planner sizes the GDN state of one slot under the two ceilings of `limits.zig`.
    const layer_bytes = (@as(u64, state) + conv) * @sizeOf(f32);
    const n_gdn: u64 = card.n_layers - card.n_layers / g.full_attention_interval;
    if (layer_bytes > limits.max_fixed_state_bytes_per_layer or
        n_gdn * layer_bytes > limits.max_fixed_state_bytes)
    {
        refuse(
            refusal_level,
            "{s}: the GDN state of one slot is {d} bytes on each of {d} layers, past the " ++
                "limits of {d} bytes a layer and {d} bytes in all",
            .{
                file,
                layer_bytes,
                n_gdn,
                limits.max_fixed_state_bytes_per_layer,
                limits.max_fixed_state_bytes,
            },
        );
        return error.BadKeyValue;
    }
}

/// The Hadamard rotation of the file, or null when it holds no version key. Each key gets a check
/// here, because a wrong sign or block changes every output and nothing downstream detects it.
fn readHadamard(meta: MetadataReader, arch: Arch, gdn: ?GdnParams) Error!?HadamardRotation {
    const version_key = hadamard_prefix ++ "version";
    if (findMetadata(meta.parsed, version_key) == null) return null;

    // The Inkling-2 runner applies no rotation, so a folded matrix gives wrong outputs.
    if (arch == .inkling2_loop) {
        meta.fail("the key {s} names a rotation, and Inkling-2 reads no folded matrix", .{
            version_key,
        });
        return error.BadKeyValue;
    }

    const version = try meta.int(version_key);
    if (version != 1) {
        meta.fail("the key {s} holds {d}, and the engine reads version 1 only", .{
            version_key, version,
        });
        return error.BadKeyValue;
    }

    // Version 1 keeps an lm_head of its own.
    const tied_key = hadamard_prefix ++ "tied_output";
    if (try meta.boolOr(tied_key, false)) {
        meta.fail("the key {s} is true, and version 1 holds no tied output", .{tied_key});
        return error.BadKeyValue;
    }

    const block_key = hadamard_prefix ++ "block_size";
    const block = try meta.int(block_key);
    if (block == 0 or !std.math.isPowerOfTwo(block)) {
        meta.fail("the key {s} holds {d}, which is not a power of two", .{ block_key, block });
        return error.BadKeyValue;
    }

    try meta.expectString(hadamard_prefix ++ "transform", "normalized-sylvester-walsh-hadamard");
    try meta.expectString(hadamard_prefix ++ "axis", "input-last-dimension");
    try meta.expectString(hadamard_prefix ++ "sign_mode", "explicit");

    const widths = try meta.ints(hadamard_prefix ++ "sign_widths");
    const values = try meta.ints(hadamard_prefix ++ "sign_values");
    try checkSigns(meta, block, widths, values);

    const names = try readFoldedNames(meta, arch);
    const inverse_key = hadamard_prefix ++ "inverse_weight_names";
    const inverse = try meta.strings(inverse_key);
    if (inverse.len != 1 or !std.mem.eql(u8, inverse[0], embed_tensor)) {
        meta.fail("the key {s} holds {d} names, and the engine reads [" ++ embed_tensor ++
            "] only", .{ inverse_key, inverse.len });
        return error.BadKeyValue;
    }

    const grouped = try meta.boolOr(hadamard_prefix ++ "gdn_v_grouped", false);
    return .{
        .block = block,
        .sign_widths = widths,
        .sign_values = values,
        .weight_names = names,
        .head_regroup = if (grouped) try headRegroup(meta, gdn) else null,
    };
}

/// Refuse a sign table whose widths do not split the values into whole blocks, or whose values
/// are not +1 or -1.
fn checkSigns(
    meta: MetadataReader,
    block: u32,
    widths: []const i32,
    values: []const i32,
) Error!void {
    assert(std.math.isPowerOfTwo(block));

    const widths_key = hadamard_prefix ++ "sign_widths";
    if (widths.len == 0 or widths.len > hadamard_sign_widths_max) {
        meta.fail("the key {s} holds {d} widths, and the engine reads 1 to {d}", .{
            widths_key, widths.len, hadamard_sign_widths_max,
        });
        return error.BadKeyValue;
    }

    var total: u64 = 0;
    for (widths, 0..) |w, i| {
        const duplicate = std.mem.indexOfScalar(i32, widths[0..i], w) != null;
        if (w <= 0 or @as(u32, @intCast(w)) % block != 0 or duplicate) {
            meta.fail("the key {s} holds the width {d}, which is not a new multiple of {d}", .{
                widths_key, w, block,
            });
            return error.BadKeyValue;
        }

        total += @intCast(w);
    }

    const values_key = hadamard_prefix ++ "sign_values";
    if (total != values.len) {
        meta.fail("the key {s} holds {d} values, and the widths sum to {d}", .{
            values_key, values.len, total,
        });
        return error.BadKeyValue;
    }

    for (values) |v| {
        if (v == 1 or v == -1) continue;

        meta.fail("the key {s} holds {d}, which is not +1 or -1", .{ values_key, v });
        return error.BadKeyValue;
    }
}

/// The list of folded matrices. The format folds only the foldable matrices of the family.
fn readFoldedNames(meta: MetadataReader, arch: Arch) Error![]const []const u8 {
    const names_key = hadamard_prefix ++ "weight_names";
    const names = try meta.strings(names_key);
    if (names.len == 0) {
        meta.fail("the key {s} is empty", .{names_key});
        return error.BadKeyValue;
    }

    for (names) |name| {
        if (foldable(arch, name)) continue;

        meta.fail("the key {s} names {s}, which is not a foldable matrix of {t}", .{
            names_key, name, arch,
        });
        return error.BadKeyValue;
    }

    return names;
}

/// The regroup of a GDN value vector into the grouped head order of a folded `ssm_out`.
fn headRegroup(meta: MetadataReader, gdn: ?GdnParams) Error!HeadRegroup {
    const key = hadamard_prefix ++ "gdn_v_grouped";
    const g = gdn orelse {
        meta.fail("the key {s} is true, and the architecture has no GDN layer", .{key});
        return error.BadKeyValue;
    };
    if (g.group_count == 0 or g.time_step_rank % g.group_count != 0) {
        meta.fail("the key {s} is true, and {d} value heads do not split over {d} key heads", .{
            key, g.time_step_rank, g.group_count,
        });
        return error.BadKeyValue;
    }

    return .{
        .head_dim = g.state_size,
        .key_heads = g.group_count,
        .repeat = g.time_step_rank / g.group_count,
    };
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

/// Whether `name` is `output.weight` or `blk.<layer>.<kind>.weight` with a foldable kind of `arch`.
fn foldable(arch: Arch, name: []const u8) bool {
    if (std.mem.eql(u8, name, head_tensor)) return true;

    const prefix = "blk.";
    const suffix = ".weight";
    if (!std.mem.startsWith(u8, name, prefix)) return false;
    if (!std.mem.endsWith(u8, name, suffix)) return false;

    const rest = name[prefix.len..];
    const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return false;
    if (dot == 0) return false;
    for (rest[0..dot]) |c| {
        if (!std.ascii.isDigit(c)) return false;
    }

    if (rest.len < dot + 1 + suffix.len) return false;
    const kind = rest[dot + 1 .. rest.len - suffix.len];
    const kinds: []const []const u8 = switch (arch) {
        .llama => &llama_foldable,
        .qwen35 => &qwen35_foldable,
        .inkling2_loop => &.{},
    };
    for (kinds) |k| {
        if (std.mem.eql(u8, k, kind)) return true;
    }

    return false;
}

fn findRef(refs: []TensorRef, name: []const u8) ?*TensorRef {
    for (refs) |*ref| {
        if (std.mem.eql(u8, ref.name, name)) return ref;
    }

    return null;
}

/// The product of two card values, or a refusal when it passes 32 bits.
fn cardProduct(
    file: []const u8,
    comptime refusal_level: std.log.Level,
    comptime what: []const u8,
    factors: [2]u32,
) Error!u32 {
    return std.math.mul(u32, factors[0], factors[1]) catch {
        refuse(
            refusal_level,
            "{s}: the card product " ++ what ++ " of {d} and {d} passes 32 bits",
            .{ file, factors[0], factors[1] },
        );
        return error.BadKeyValue;
    };
}

/// Log one refusal at `level`.
fn refuse(comptime level: std.log.Level, comptime format: []const u8, args: anytype) void {
    switch (level) {
        .err => log.err(format, args),
        .warn => log.warn(format, args),
        .info => log.info(format, args),
        .debug => log.debug(format, args),
    }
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

/// Build a prefixed metadata key such as `<arch>.block_count` into `buf`. The key always fits.
fn pk(buf: []u8, prefix: []const u8, suffix: []const u8) []const u8 {
    return std.fmt.bufPrint(buf, "{s}{s}", .{ prefix, suffix }) catch unreachable;
}

fn findMetadata(p: parser.Parsed, key: []const u8) ?*const parser.Value {
    for (p.metadata) |*pair| {
        if (std.mem.eql(u8, pair.key, key)) return &pair.value;
    }

    return null;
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

// -- tests ------------------------------------------------------------------

const inkling_ops = @import("../../ops/inkling.zig");

test "the loader takes the short-conv tap count of the Inkling-2 op" {
    comptime assert(inkling_conv_taps == inkling_ops.conv_taps);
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

test "MetadataReader.floatOr: an absent key takes the default, and a wrong type refuses" {
    const key = "llama.rope.freq_base";
    const readerOf = struct {
        fn of(metadata: []const parser.MetadataPair) MetadataReader {
            const parsed: parser.Parsed = .{
                .header = undefined,
                .metadata = metadata,
                .tensors = &.{},
                .data_offset = 0,
                .alignment = 1,
            };
            return .{ .parsed = parsed, .file = "case.gguf", .level = .debug };
        }
    }.of;
    const absent = readerOf(&.{});
    const value = readerOf(&.{.{ .key = key, .value = .{ .f32_val = 2.5 } }});
    const wrong = readerOf(&.{.{ .key = key, .value = .{ .string = "2.5" } }});
    try std.testing.expectEqual(7.0, try absent.floatOr(key, 7.0));
    try std.testing.expectEqual(2.5, try value.floatOr(key, 7.0));
    try std.testing.expectError(error.WrongKeyType, wrong.floatOr(key, 7.0));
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
            .conv_taps = inkling_conv_taps,
            .rel_rank = 4,
            .rel_extent = 8,
            .qk_clip = 4.0,
            .rel_clip = 8.0,
            .log_scale_floor = 16,
            .log_scale_alpha = 0.1,
            .softcap = 30.0,
            .moe = .{
                .experts = 8,
                .experts_used = 2,
                .expert_ffn = 16,
                .weights_scale = 8.0,
                .situ_beta = 4.0,
                .situ_linear_beta = 25.0,
            },
            .loop = .{ .start = 2, .stop = 4, .laps = 2, .gate_rank = 4, .block = 2 },
        };
    }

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
    if (card.nextn_layers > 0) {
        out[n] = .{ .key = p ++ ".nextn_predict_layers", .value = u(card.nextn_layers) };
        n += 1;
    }

    if (card.inkling) |k| return out[0 .. n + inklingMetadata(card, k, buf, out[n..])];

    const g = card.gdn orelse return out[0..n];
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
        .{ .key = p ++ ".expert_count", .value = u(k.moe.experts) },
        .{ .key = p ++ ".expert_used_count", .value = u(k.moe.experts_used) },
        .{ .key = p ++ ".expert_feed_forward_length", .value = u(k.moe.expert_ffn) },
        .{ .key = p ++ ".expert_weights_scale", .value = f(k.moe.weights_scale) },
        .{ .key = p ++ ".activation.situ_beta", .value = f(k.moe.situ_beta) },
        .{ .key = p ++ ".activation.situ_linear_beta", .value = f(k.moe.situ_linear_beta) },
        .{ .key = p ++ ".loop.start", .value = u(k.loop.start) },
        .{ .key = p ++ ".loop.end", .value = u(k.loop.stop) },
        .{ .key = p ++ ".loop.count", .value = u(k.loop.laps) },
        .{ .key = p ++ ".loop.gate_rank", .value = u(k.loop.gate_rank) },
        .{ .key = p ++ ".attn_res.block_size", .value = u(k.loop.block) },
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
    } ++ inklingCardCases();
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
fn inklingCardCases() [68]CardCase {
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
            c.inkling.?.conv_taps = inkling_conv_taps - 1;
        }
        fn tapsFive(c: *ModelCard) void {
            c.inkling.?.conv_taps = inkling_conv_taps + 1;
        }
        fn expertsZero(c: *ModelCard) void {
            c.inkling.?.moe.experts = 0;
        }
        fn expertsPastLimit(c: *ModelCard) void {
            c.inkling.?.moe.experts = limits.moe_experts_max + 1;
        }
        fn expertsAtLimit(c: *ModelCard) void {
            c.inkling.?.moe.experts = limits.moe_experts_max;
            c.inkling.?.moe.experts_used = limits.moe_used_max;
        }
        fn usedZero(c: *ModelCard) void {
            c.inkling.?.moe.experts_used = 0;
        }
        fn usedPastExperts(c: *ModelCard) void {
            c.inkling.?.moe.experts_used = c.inkling.?.moe.experts + 1;
        }
        fn usedPastLimit(c: *ModelCard) void {
            c.inkling.?.moe.experts = limits.moe_experts_max;
            c.inkling.?.moe.experts_used = limits.moe_used_max + 1;
        }
        fn expertFfnZero(c: *ModelCard) void {
            c.inkling.?.moe.expert_ffn = 0;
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
            c.inkling.?.moe.weights_scale = -8.0;
        }
        fn betaInf(c: *ModelCard) void {
            c.inkling.?.moe.situ_beta = std.math.inf(f32);
        }
        fn linearBetaZero(c: *ModelCard) void {
            c.inkling.?.moe.situ_linear_beta = 0;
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
            c.inkling.?.moe.expert_ffn = limits.moe_expert_ffn_max;
        }
        fn expertFfnPastLimit(c: *ModelCard) void {
            c.inkling.?.moe.expert_ffn = limits.moe_expert_ffn_max + 1;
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
    inline for (.{ Arch.llama, Arch.qwen35, Arch.inkling2_loop }) |a| {
        try std.testing.expectError(bad, arrayCard(a, 0, empty, 0));
    }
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

test "uniformInt: a per-layer array of one 32-bit value gives that value" {
    const big: u32 = @as(u32, std.math.maxInt(i32)) + 1;
    const pairs = [_]parser.MetadataPair{
        .{ .key = "big", .value = .{ .array = .{ .u32s = &.{ big, big } } } },
        .{ .key = "negative", .value = .{ .array = .{ .i32s = &.{ -1, -1 } } } },
        .{ .key = "scalar", .value = .{ .u32_val = 7 } },
    };
    const meta: MetadataReader = .{
        .parsed = .{
            .header = undefined,
            .metadata = &pairs,
            .tensors = &.{},
            .data_offset = 0,
            .alignment = 1,
        },
        .file = "case.gguf",
        .level = .debug,
    };
    try std.testing.expectEqual(big, try meta.uniformInt("big", 2));
    try std.testing.expectError(error.BadKeyValue, meta.uniformInt("negative", 2));
    try std.testing.expectEqual(@as(u32, 7), try meta.uniformInt("scalar", 2));
    try std.testing.expectEqual(@as(u32, 7), try meta.uniformIntOr("missing", 2, 7));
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
