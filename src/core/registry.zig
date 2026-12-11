//! Hand-curated table of models the engine knows by short name. It is the canonical list of the
//! models the engine is verified against.
//!
//! Entries. Each entry carries the on-disk path, the HF resolve URL, the chat-template family the
//! model expects, the KV dtype it is verified at, and the window rule of each placement where the
//! file or a runner cannot support its declared context. `fetch <pub_name>` and the run, inspect,
//! and bench commands resolve a short name through it. An ad-hoc download uses
//! `fetch <org>/<repo>/<file>` (see `cli/fetch_cmd.zig`) and does not appear here.
//!
//! Models store. `ZIGFERENCER_MODELS_DIR` names a secondary store on another disk, such as
//! `/data/big/models`. The per-model subdirectory (`<org>_<repo>/`) goes underneath it. Reads
//! check the repo-local `models/` first and then the store (`locate`). When the variable is set,
//! `fetch` downloads into the store.
//!
//! KV defaults. An f16 default means outputs are byte identical to f32 and the reference hashes do
//! not move. An f16 KV is half the size, so the same memory holds more sessions and a swap moves
//! fewer bytes. The GDN state of a Qwen model stays f32.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Io = std.Io;
const chat = @import("chat.zig");
const dtype = @import("dtype.zig");
const limits = @import("limits.zig");
const log = std.log.scoped(.run);

// -- constants --------------------------------------------------------------

const models = [_]Model{
    // Primary small model. The upstream HuggingFaceTB GGUF repo is gated, so the entry uses the
    // public bartowski mirror.
    .{
        .pub_name = "SmolLM2-135M-Instruct-Q8_0",
        .local_path = "bartowski_SmolLM2-135M-Instruct-GGUF",
        .file_name = "SmolLM2-135M-Instruct-Q8_0.gguf",
        .download_url = "https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/main/SmolLM2-135M-Instruct-Q8_0.gguf",
        .chat_template_kind = .chatml_smollm2,
    },
    // Stretch target. The simd_pf CPU backend runs it end to end.
    .{
        .pub_name = "Meta-Llama-3.1-8B-Instruct-Q8_0",
        .local_path = "bartowski_Meta-Llama-3.1-8B-Instruct-GGUF",
        .file_name = "Meta-Llama-3.1-8B-Instruct-Q8_0.gguf",
        .download_url = "https://huggingface.co/bartowski/Meta-Llama-3.1-8B-Instruct-GGUF/resolve/main/Meta-Llama-3.1-8B-Instruct-Q8_0.gguf",
        .chat_template_kind = .llama3,
        .kv_dtype_default = .f16,
    },
    // Q4_0 halves the weight stream of the decode. Bartowski ships only ARM-repacked Q4_0 for
    // Llama-3.1-8B (incompatible layout), so that entry uses the plain Q4_0 of QuantFactory.
    .{
        .pub_name = "SmolLM2-135M-Instruct-Q4_0",
        .local_path = "bartowski_SmolLM2-135M-Instruct-GGUF",
        .file_name = "SmolLM2-135M-Instruct-Q4_0.gguf",
        .download_url = "https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/main/SmolLM2-135M-Instruct-Q4_0.gguf",
        .chat_template_kind = .chatml_smollm2,
    },
    .{
        .pub_name = "Meta-Llama-3.1-8B-Instruct-Q4_0",
        .local_path = "QuantFactory_Meta-Llama-3.1-8B-Instruct-GGUF",
        .file_name = "Meta-Llama-3.1-8B-Instruct.Q4_0.gguf",
        .download_url = "https://huggingface.co/QuantFactory/Meta-Llama-3.1-8B-Instruct-GGUF/resolve/main/Meta-Llama-3.1-8B-Instruct.Q4_0.gguf",
        .chat_template_kind = .llama3,
        // The file declares 131072 positions but carries no llama3 RoPE factors, so positions
        // past the original 8192 context are outside its training.
        .window = .both(.{ .ceiling = 8192 }),
    },
    // Qwen3.5 hybrid models. The 2B is the correctness target, the 9B the measurement target.
    // Only k-quants and Q8_0 ship, with no Q4_0.
    .{
        .pub_name = "Qwen3.5-2B-Q8_0",
        .local_path = "lmstudio-community_Qwen3.5-2B-GGUF",
        .file_name = "Qwen3.5-2B-Q8_0.gguf",
        .download_url = "https://huggingface.co/lmstudio-community/Qwen3.5-2B-GGUF/resolve/main/Qwen3.5-2B-Q8_0.gguf",
        // The model file's template thinks only when enable_thinking is true.
        .chat_template_kind = .{ .chatml_qwen = .none },
        .kv_dtype_default = .f16,
        // The card values for text tasks, from
        // https://huggingface.co/Qwen/Qwen3.5-2B/raw/main/README.md.
        .sampling = .{
            .thinking = .{
                .temperature = 1.0,
                .top_k = 20,
                .top_p = 0.95,
                .presence_penalty = 1.5,
                .min_p = 0,
                .repetition_penalty = 1,
            },
            .non_thinking = .{
                .temperature = 1.0,
                .top_k = 20,
                .top_p = 1.0,
                .presence_penalty = 2.0,
                .min_p = 0,
                .repetition_penalty = 1,
            },
        },
    },
    .{
        .pub_name = "Qwen3.5-9B-Q8_0",
        .local_path = "lmstudio-community_Qwen3.5-9B-GGUF",
        .file_name = "Qwen3.5-9B-Q8_0.gguf",
        .download_url = "https://huggingface.co/lmstudio-community/Qwen3.5-9B-GGUF/resolve/main/Qwen3.5-9B-Q8_0.gguf",
        // The model file's template thinks unless enable_thinking is false.
        .chat_template_kind = .{ .chatml_qwen = .high },
        .kv_dtype_default = .f16,
        // The card values for general tasks, from
        // https://huggingface.co/Qwen/Qwen3.5-9B/raw/main/README.md.
        .sampling = .{
            .thinking = .{
                .temperature = 1.0,
                .top_k = 20,
                .top_p = 0.95,
                .presence_penalty = 1.5,
                .min_p = 0,
                .repetition_penalty = 1,
            },
            .non_thinking = .{
                .temperature = 0.7,
                .top_k = 20,
                .top_p = 0.8,
                .presence_penalty = 1.5,
                .min_p = 0,
                .repetition_penalty = 1,
            },
        },
    },
    // Ternary weights in Q2_0, with Hadamard-rotated inputs. The URLs pin one repo commit, so a
    // fetch gets the files that the engine knows. The `-mtp` file adds one next-token block, and
    // the engine runs it as the plain model.
    .{
        .pub_name = "Ternary-Bonsai-2.5-27B-Q2_0",
        .local_path = "prism-ml_Ternary-Bonsai-2.5-27B-GGUF",
        .file_name = "Ternary-Bonsai-2.5-27B-Q2_0.gguf",
        .download_url = "https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF/resolve/28a7093cc25bc151cc2b284c5570f12ce343fdcf/Ternary-Bonsai-2.5-27B-Q2_0.gguf",
        // The model file's template thinks unless enable_thinking is false. This kind renders it
        // at the reasoning effort medium, which adds no system line.
        .chat_template_kind = .{ .chatml_bonsai = .medium },
        // The card values, from
        // https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF/raw/28a7093cc25bc151cc2b284c5570f12ce343fdcf/README.md.
        .sampling = .{
            .thinking = .{
                .temperature = 1.0,
                .top_k = 20,
                .top_p = 0.95,
                .presence_penalty = 0,
                .min_p = 0,
                .repetition_penalty = 1,
            },
            .non_thinking = .{
                .temperature = 0.7,
                .top_k = 20,
                .top_p = 0.8,
                .presence_penalty = 1.5,
                .min_p = 0,
                .repetition_penalty = 1,
            },
        },
    },
    .{
        .pub_name = "Ternary-Bonsai-2.5-27B-Q2_0-mtp",
        .local_path = "prism-ml_Ternary-Bonsai-2.5-27B-GGUF",
        .file_name = "Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf",
        .download_url = "https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF/resolve/28a7093cc25bc151cc2b284c5570f12ce343fdcf/Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf",
        .chat_template_kind = .{ .chatml_bonsai = .medium },
        .sampling = .{
            .thinking = .{
                .temperature = 1.0,
                .top_k = 20,
                .top_p = 0.95,
                .presence_penalty = 0,
                .min_p = 0,
                .repetition_penalty = 1,
            },
            .non_thinking = .{
                .temperature = 0.7,
                .top_k = 20,
                .top_p = 0.8,
                .presence_penalty = 1.5,
                .min_p = 0,
                .repetition_penalty = 1,
            },
        },
    },
    // A looped mixture of experts with IQ2_XXS, IQ4_NL, and Q4_K weights. The CPU runner of
    // every build runs it. The URL pins one repo commit. The default KV dtype is f32.
    .{
        .pub_name = "Inkling-2-Mini-Uncensored-AD-IQ2_M",
        .local_path = "AtomicChat_Inkling-2-Mini-Uncensored-GGUF",
        .file_name = "Inkling-2-Mini-Uncensored-AD-IQ2_M.gguf",
        .download_url = "https://huggingface.co/AtomicChat/Inkling-2-Mini-Uncensored-GGUF/resolve/08c8d66f208fc48bb0d801cd5374e38fc691cfd3/Inkling-2-Mini-Uncensored-AD-IQ2_M.gguf",
        .chat_template_kind = .{ .inkling = .high },
    },
    // A mixture of experts with residual streams, sparse attention, and an n-gram table, in two
    // shard files. The second shard holds the n-gram table alone. The URL pins one repo commit.
    // A step reads 8 of 256 experts and 16 table entries a layer, and the file is larger than the
    // RAM of a common host, so the load reads no page in advance. Past the dense bound of 2051
    // positions a row attends to the positions that the indexer selects. A position costs KV
    // memory, and on the device it takes expert frames, so the default windows stay low.
    .{
        .pub_name = "Qwen4-35B-A3B-UD-Q4_K_XL",
        .local_path = "unsloth_Qwen4-35B-A3B-GGUF",
        .file_name = "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
        .shard_count = 2,
        .download_url = "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
        .chat_template_kind = .{ .chatml_qwen4 = .high },
        .window = .{
            .cpu = .{ .ceiling = 262_144, .default = 16_384 },
            .fused = .{ .ceiling = 262_144, .default = 16_384 },
        },
        .prefault = false,
        // The card values, from
        // https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/raw/252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c/README.md.
        .sampling = .{
            .thinking = .{
                .temperature = 1.0,
                .top_k = 20,
                .top_p = 0.95,
                .presence_penalty = 0,
                .min_p = 0,
                .repetition_penalty = 1,
            },
            .non_thinking = .{
                .temperature = 0.7,
                .top_k = 20,
                .top_p = 0.8,
                .presence_penalty = 1.5,
                .min_p = 0,
                .repetition_penalty = 1,
            },
        },
    },
};

// A default past its ceiling makes every no-flag boot refuse, so the build refuses it.
comptime {
    for (models) |m| {
        for ([_]PlacementWindow{ m.window.cpu, m.window.fused }) |w| {
            const default = w.default orelse continue;
            std.debug.assert(default >= 1);
            std.debug.assert(default <= w.ceiling orelse limits.max_model_ctx);
        }
    }
}

// The card values cross the wire in every `hello_ack`, and the client
// decoder applies the wire guards to them. A card outside the guards makes
// every hello malformed, so the build refuses it.
comptime {
    for (models) |m| {
        const card = m.sampling orelse continue;
        for ([_]Recommended{ card.thinking, card.non_thinking }) |r| {
            std.debug.assert(r.temperature >= 0);
            std.debug.assert(r.top_p > 0 and r.top_p <= 1);
            std.debug.assert(r.top_k <= limits.max_top_k);
            std.debug.assert(@abs(r.presence_penalty) <= limits.max_presence_penalty);
            std.debug.assert(r.min_p >= 0 and r.min_p <= 1);
            std.debug.assert(
                r.repetition_penalty > 0 and r.repetition_penalty <= limits.max_repetition_penalty,
            );
        }
    }
}

/// Environment variable that names the secondary models store.
pub const models_dir_env = "ZIGFERENCER_MODELS_DIR";

pub const default_models_root = "models";

// -- types ------------------------------------------------------------------

/// The sampling that a model card recommends for one thinking mode. The engine has no frequency
/// penalty, so a card value for it stays out.
pub const Recommended = struct {
    temperature: f32,
    top_k: u32,
    top_p: f32,
    presence_penalty: f32,
    /// 0 is neutral.
    min_p: f32,
    /// 1 is neutral.
    repetition_penalty: f32,
};

/// The card sampling of each thinking mode, for the text tasks of the card.
pub const SamplingCard = struct {
    thinking: Recommended,
    non_thinking: Recommended,
};

/// The repo-local path and the store path of one model file. They are equal when the store root
/// is the repo-local root.
pub const Candidates = struct {
    local: []const u8,
    store: []const u8,

    pub fn sameFile(c: Candidates) bool {
        return std.mem.eql(u8, c.local, c.store);
    }
};

/// The placement that a window rule applies to. `fused` is every boot that opens a device.
pub const Placement = enum { cpu, fused };

/// The window bounds of one placement. A null field keeps the rule that every model takes.
pub const PlacementWindow = struct {
    /// A lower window ceiling than the declared context. `limits.contextCeiling` applies it.
    ceiling: ?u32 = null,
    /// The window of a boot with no `--max-seq`, at most the ceiling. Null takes the window that
    /// the session byte budget holds.
    default: ?u32 = null,
};

/// The window rule of a model for each placement. A runner that cannot reach the context of the
/// file on one placement states its own bounds here, and no boot code names the model.
pub const WindowRule = struct {
    cpu: PlacementWindow = .{},
    fused: PlacementWindow = .{},

    /// One rule for both placements.
    pub fn both(w: PlacementWindow) WindowRule {
        return .{ .cpu = w, .fused = w };
    }

    pub fn of(self: WindowRule, placement: Placement) PlacementWindow {
        return switch (placement) {
            .cpu => self.cpu,
            .fused => self.fused,
        };
    }
};

/// Static descriptor for a model the engine knows how to fetch and run.
/// All fields are string slices into the binary's read-only data.
pub const Model = struct {
    /// Stable name the user types on the CLI. It matches the `gguf` filename stem where possible.
    pub_name: []const u8,
    /// Per-model subdirectory under the models root, as `<org>_<repo>`.
    local_path: []const u8,
    /// Bare filename of the GGUF on disk. A model in shards names its first shard, and the loader
    /// derives the other names from it.
    file_name: []const u8,
    /// The shard files of the model. `fetch` downloads a model of one file only.
    shard_count: u32 = 1,
    /// Raw download URL. For Hugging Face, it must use the `/resolve/<rev>/<file>` form.
    download_url: []const u8,
    /// Which prompt wrap `--chat` applies. `.none` passes the prompt through.
    chat_template_kind: chat.Kind = .none,
    /// The KV dtype this model is verified at when no flag names one. A change re-anchors that
    /// model's no-flag token hashes.
    kv_dtype_default: dtype.KvDtype = .f32,
    /// The window ceiling and the default window of each placement.
    window: WindowRule = .{},
    /// The sampling the model card recommends. Null keeps a client greedy.
    sampling: ?SamplingCard = null,
    /// The load reads every page of the file before the first step, so a step takes no page
    /// fault. A model whose step reads a small part of a file larger than the RAM sets false.
    prefault: bool = true,
};

// -- api --------------------------------------------------------------------

/// Map a raw env value to the models root: null or empty gives `models`. The caller reads the env
/// once at startup.
pub fn resolveRoot(env_value: ?[]const u8) []const u8 {
    const v = env_value orelse return default_models_root;
    return if (v.len == 0) default_models_root else v;
}

/// Directory holding `model`'s GGUF under `root`: `<root>/<local_path>`.
pub fn modelDir(arena: Allocator, root: []const u8, model: Model) Allocator.Error![]const u8 {
    return std.Io.Dir.path.join(arena, &.{ root, model.local_path });
}

/// Full path where `model`'s GGUF is written and read under `root`.
pub fn modelFilePath(arena: Allocator, root: []const u8, model: Model) Allocator.Error![]const u8 {
    return std.Io.Dir.path.join(arena, &.{ root, model.local_path, model.file_name });
}

/// The two paths `locate` tries, in its order. A refusal names both, so the user sees where the
/// file must go.
pub fn candidates(
    arena: Allocator,
    root: []const u8,
    model: Model,
) Allocator.Error!Candidates {
    return .{
        .local = try modelFilePath(arena, default_models_root, model),
        .store = try modelFilePath(arena, root, model),
    };
}

/// The path `model`'s GGUF is on disk at, or null when it is absent. The repo-local `models/`
/// wins over the store at `root`. A non-null result names a file that exists.
pub fn locate(
    arena: Allocator,
    io: Io,
    root: []const u8,
    model: Model,
) Allocator.Error!?[]const u8 {
    var cwd = Io.Dir.cwd();
    const c = try candidates(arena, root, model);
    if (fileExists(io, &cwd, c.local)) {
        log.debug("model resolve: {s} -> local {s}", .{ model.pub_name, c.local });
        return c.local;
    }

    if (!c.sameFile() and fileExists(io, &cwd, c.store)) {
        log.debug("model resolve: {s} -> store {s}", .{ model.pub_name, c.store });
        return c.store;
    }

    log.debug("model resolve: {s} -> absent", .{model.pub_name});
    return null;
}

/// Path to load `model` from: where it is, or the store path when it is absent. Every CLI caller
/// passes `select.model` first, and that refuses an absent file before this call.
pub fn resolveLoadPath(
    arena: Allocator,
    io: Io,
    root: []const u8,
    model: Model,
) Allocator.Error![]const u8 {
    return (try locate(arena, io, root, model)) orelse try modelFilePath(arena, root, model);
}

pub fn all() []const Model {
    return &models;
}

pub fn lookup(pub_name: []const u8) ?*const Model {
    // Index the table. `&m` from `for (models) |m|` points at a stack copy that dangles.
    for (0..models.len) |i| {
        if (std.mem.eql(u8, models[i].pub_name, pub_name)) return &models[i];
    }

    return null;
}

/// The card sampling of model `pub_name` for one thinking mode. Null for an unknown name or an
/// entry with no card values.
pub fn recommendedSampling(pub_name: []const u8, thinking: bool) ?Recommended {
    const m = lookup(pub_name) orelse return null;
    const card = m.sampling orelse return null;
    const r = if (thinking) card.thinking else card.non_thinking;
    std.debug.assert(r.temperature >= 0);
    std.debug.assert(r.top_p > 0 and r.top_p <= 1);
    return r;
}

// -- helpers ----------------------------------------------------------------

fn fileExists(io: Io, dir: *Io.Dir, path: []const u8) bool {
    const f = dir.openFile(io, path, .{}) catch return false;
    f.close(io);
    return true;
}

// -- tests ------------------------------------------------------------------

test "a model in shards names its first shard file and the count of the name" {
    for (all()) |m| {
        try std.testing.expect(m.shard_count >= 1);
        try std.testing.expect(std.mem.endsWith(u8, m.download_url, m.file_name));
        if (m.shard_count == 1) continue;

        var buf: [32]u8 = undefined;
        const end = try std.fmt.bufPrint(&buf, "-00001-of-{d:0>5}.gguf", .{m.shard_count});
        try std.testing.expect(std.mem.endsWith(u8, m.file_name, end));
    }

    try std.testing.expectEqual(@as(u32, 2), lookup("Qwen4-35B-A3B-UD-Q4_K_XL").?.shard_count);
}

test "lookup returns null for unknown" {
    try std.testing.expect(lookup("does-not-exist") == null);
}

test "the KV and context defaults match each entry's verification record" {
    // Every no-flag byte and token hash stands on these entries. A change to one must break this
    // test on purpose and cite its own verification record. Every entry the list omits stays f32.
    const flipped = [_][]const u8{
        "Meta-Llama-3.1-8B-Instruct-Q8_0",
        "Qwen3.5-2B-Q8_0",
        "Qwen3.5-9B-Q8_0",
    };
    // Every entry the list omits keeps the context its file declares and the budget default.
    const limited = [_]struct { name: []const u8, rule: WindowRule }{
        .{ .name = "Meta-Llama-3.1-8B-Instruct-Q4_0", .rule = .both(.{ .ceiling = 8192 }) },
        .{
            .name = "Qwen4-35B-A3B-UD-Q4_K_XL",
            .rule = .{
                .cpu = .{ .ceiling = 262_144, .default = 16_384 },
                .fused = .{ .ceiling = 262_144, .default = 16_384 },
            },
        },
    };
    for (all()) |m| {
        var want: dtype.KvDtype = .f32;
        for (flipped) |name| {
            if (std.mem.eql(u8, m.pub_name, name)) {
                want = .f16;
            }
        }

        try std.testing.expectEqual(want, m.kv_dtype_default);
        var want_rule: WindowRule = .{};
        for (limited) |entry| {
            if (std.mem.eql(u8, m.pub_name, entry.name)) {
                want_rule = entry.rule;
            }
        }

        try std.testing.expectEqual(want_rule, m.window);
    }
}

test "every entry reads its file in advance, except the one larger than a common RAM" {
    for (all()) |m| {
        const sparse = std.mem.eql(u8, m.pub_name, "Qwen4-35B-A3B-UD-Q4_K_XL");
        try std.testing.expectEqual(!sparse, m.prefault);
    }
}

test "lookup finds first model by exact name" {
    const m = lookup(models[0].pub_name) orelse return error.TestUnexpectedNull;
    try std.testing.expectEqualStrings(models[0].pub_name, m.pub_name);
    try std.testing.expectEqual(@intFromPtr(&models[0]), @intFromPtr(m));
}

test "the qwen entries carry the card sampling of each mode, and the rest none" {
    for (all()) |m| {
        const qwen = std.mem.startsWith(u8, m.pub_name, "Qwen3.5-") or
            std.mem.startsWith(u8, m.pub_name, "Qwen4-") or
            std.mem.startsWith(u8, m.pub_name, "Ternary-Bonsai-");
        try std.testing.expectEqual(qwen, m.sampling != null);
    }

    const think = recommendedSampling("Qwen3.5-2B-Q8_0", true).?;
    try std.testing.expectEqual(
        Recommended{
            .temperature = 1.0,
            .top_k = 20,
            .top_p = 0.95,
            .presence_penalty = 1.5,
            .min_p = 0,
            .repetition_penalty = 1,
        },
        think,
    );
    const plain = recommendedSampling("Qwen3.5-2B-Q8_0", false).?;
    try std.testing.expectEqual(
        Recommended{
            .temperature = 1.0,
            .top_k = 20,
            .top_p = 1.0,
            .presence_penalty = 2.0,
            .min_p = 0,
            .repetition_penalty = 1,
        },
        plain,
    );
    const big = recommendedSampling("Qwen3.5-9B-Q8_0", false).?;
    try std.testing.expectEqual(
        Recommended{
            .temperature = 0.7,
            .top_k = 20,
            .top_p = 0.8,
            .presence_penalty = 1.5,
            .min_p = 0,
            .repetition_penalty = 1,
        },
        big,
    );
    try std.testing.expectEqual(think, recommendedSampling("Qwen3.5-9B-Q8_0", true).?);
    // The two Bonsai files hold the same trunk, so they share one card.
    const bonsai = recommendedSampling("Ternary-Bonsai-2.5-27B-Q2_0", true).?;
    try std.testing.expectEqual(0, bonsai.presence_penalty);
    try std.testing.expectEqual(0, bonsai.min_p);
    const bonsai_mtp = recommendedSampling("Ternary-Bonsai-2.5-27B-Q2_0-mtp", true).?;
    try std.testing.expectEqual(bonsai, bonsai_mtp);
    // Qwen4 thinks with no presence penalty and answers plain with one.
    const qwen4 = "Qwen4-35B-A3B-UD-Q4_K_XL";
    try std.testing.expectEqual(0, recommendedSampling(qwen4, true).?.presence_penalty);
    try std.testing.expectEqual(big, recommendedSampling(qwen4, false).?);
    try std.testing.expect(recommendedSampling("SmolLM2-135M-Instruct-Q8_0", false) == null);
    try std.testing.expect(recommendedSampling("does-not-exist", true) == null);
}
