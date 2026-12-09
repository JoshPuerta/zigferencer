//! Shared test support: the two fixed test windows, the anchor card of each family, and the
//! pieces of the canned-logits runner fakes. `runtime/session.zig`, `serve/residency.zig`,
//! `serve/scheduler.zig`, and `serve/server.zig` drive their tests against a fake runner, and
//! every fake writes the same logits. Test code imports this file. The root module re-exports it
//! only for the tests under `tests/`.
//!
//! Anchor cards. `testCard` holds one device-free card of each family, a Llama-3.1-8B shape and
//! a Qwen3.5 shape near the 2B: 16 heads and an FFN of 8192, where the 2B has 8 and 6144. The
//! layer, runner, cost, and guard tests all read these two cards.
//!
//! Fake model. The model is a pure function of the token of each row: argmax of the logits of row
//! i is `(rows[i].token + 1) % vocab`. Greedy parameters then give fully predictable streams, so a
//! reader derives every expected stream by hand. Each fake keeps its own hooks, such as a row log,
//! a per-slot marker, or the swap surface, and calls `writeCannedLogits` for the shared body.
//! `CannedLogitsRunner` is the minimal form, with no hook, for a test that needs only the chain.

const std = @import("std");
const limits = @import("../../core/limits.zig");
const loader = @import("../../io/gguf/loader.zig");
const StepRow = @import("../step_row.zig").StepRow;

// -- constants --------------------------------------------------------------

/// The KV window of every test that sizes a window from a real model. It replaces the default
/// rule, which reads the free VRAM, so a test runs the same shape on any machine.
pub const test_window: u32 = 8192;

/// The KV window of a test that plans several slots at once. Token streams do not depend on it.
pub const test_serve_window: u32 = 512;

comptime {
    std.debug.assert(test_window <= limits.max_model_ctx);
    std.debug.assert(test_serve_window <= test_window);
}

/// Vocabulary size of every canned-logits fake.
pub const vocab: usize = 8;

// -- types ------------------------------------------------------------------

/// The minimal canned-logits runner. It has no row log, no marker, and no swap surface, so
/// `Sessions` finds no clone or snapshot hook on it.
pub const CannedLogitsRunner = struct {
    n_slots: u32,
    max_seq: u32,
    logits: []f32,

    pub fn maxStepRows(self: *const CannedLogitsRunner) u32 {
        return self.n_slots;
    }

    pub fn stepBatch(self: *CannedLogitsRunner, rows: []const StepRow) !void {
        writeCannedLogits(self.logits, rows);
    }
};

// -- api --------------------------------------------------------------------

/// The compact want-logits write of the shipped runners. Only the `want_logits` suffix lands, at
/// `logits[0..]`, where `Sessions.advance` reads it. Row j gets a one-hot at `(token + 1) % vocab`.
pub fn writeCannedLogits(logits: []f32, rows: []const StepRow) void {
    var first: usize = rows.len;
    while (first > 0 and rows[first - 1].want_logits) {
        first -= 1;
    }

    std.debug.assert(logits.len >= (rows.len - first) * vocab);
    for (rows[first..], 0..) |r, j| {
        const row = logits[j * vocab ..][0..vocab];
        @memset(row, 0);
        row[(r.token + 1) % vocab] = 1;
    }
}

/// The anchor card of a family: a Llama-3.1-8B shape, the Qwen3.5-2B shape, 24 layers at
/// interval 4, so layers 3, 7, 11, 15, 19, and 23 are full attention, or the Inkling-2-Mini card
/// as its file states it.
pub fn testCard(comptime arch: loader.Arch) loader.ModelCard {
    return switch (arch) {
        .llama => .{
            .arch = .llama,
            .architecture = "llama",
            .n_layers = 32,
            .n_heads = 32,
            .n_kv_heads = 8,
            .head_dim = 128,
            .embedding_length = 4096,
            .feed_forward_length = 14336,
            .context_length = 131072,
            .vocab_size = 128256,
            .rope_freq_base = 500000.0,
            .rope_dim_count = 128,
            .rms_norm_eps = 1e-5,
            .bos_token_id = 128000,
            .eos_token_id = 128009,
            .chat_template = "",
        },
        .qwen35 => .{
            .arch = .qwen35,
            .architecture = "qwen3.5",
            .n_layers = 24,
            .n_heads = 16,
            .n_kv_heads = 2,
            .head_dim = 256,
            .embedding_length = 2048,
            .feed_forward_length = 8192,
            .context_length = 262144,
            .vocab_size = 248320,
            .rope_freq_base = 5000000.0,
            .rope_dim_count = 64,
            .rms_norm_eps = 1e-6,
            .bos_token_id = 0,
            .eos_token_id = 0,
            .chat_template = "",
            .gdn = .{
                .conv_kernel = 4,
                .state_size = 128,
                .group_count = 16,
                .inner_size = 2048,
                .time_step_rank = 16,
                .full_attention_interval = 4,
            },
        },
        .inkling2_loop => .{
            .arch = .inkling2_loop,
            .architecture = "inkling2_loop",
            .n_layers = 24,
            .n_heads = 24,
            .n_kv_heads = 8,
            .head_dim = 128,
            .embedding_length = 2304,
            .feed_forward_length = 1152,
            .context_length = limits.max_model_ctx,
            .vocab_size = 200058,
            .rope_freq_base = 10000.0,
            .rope_dim_count = 0,
            .rms_norm_eps = 1e-6,
            .bos_token_id = 0,
            .eos_token_id = 200006,
            .chat_template = "",
            .moe = .{
                .experts = 128,
                .experts_used = 8,
                .expert_ffn = 1152,
                .weights_scale = 8.0,
                .situ_beta = 4.0,
                .situ_linear_beta = 25.0,
            },
            .inkling = .{
                .vocab_rows = 201024,
                .sliding_window = 1024,
                .window_layers = inkling_window_layers,
                .conv_taps = 4,
                .rel_rank = 16,
                .rel_extent = 1024,
                .qk_clip = 22.627416610717773,
                .rel_clip = 8.0,
                .log_scale_floor = 8192,
                .log_scale_alpha = 0.1,
                .softcap = 30.0,
                .loop = .{ .start = 6, .stop = 18, .laps = 3, .gate_rank = 64, .block = 6 },
            },
        },
        .qwen4exp => @compileError("no runner reads a fake card of the qwen4exp family"),
    };
}

/// The window layers of Inkling-2-Mini: every layer but 5, 11, 17, and 23.
const inkling_window_layers = blk: {
    var set: std.bit_set.IntegerBitSet(limits.max_layers) = .initEmpty();
    for (0..24) |layer| {
        set.setValue(layer, layer % 6 != 5);
    }

    break :blk set;
};
