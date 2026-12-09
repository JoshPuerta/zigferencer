//! The f64 reference logits of the tiny Inkling-2 file, and the test that holds the logits of
//! `InklingRunner` inside a stated bound of them.
//!
//! Reference. An f64 forward of the model, separate from the runner, gave the logits of each
//! position of `sequence` once. It read each weight of the file of `test_gguf.buildInkling` by its
//! name, decoded it to f64 with the block decoders of `naive`, and computed every sum in f64. The
//! table keeps each logit rounded to f32, as bits. The rounding moves a logit by at most 2^-24 of
//! the largest logit, and the bound is more than 10^5 times that size.
//!
//! Regenerate. A change of the tiny file or of the model math changes the logits, and the test
//! fails until the table changes with it. To make the table again, compute the forward pass of
//! the model in f64 on each position of `sequence`, in order, on the same file. Then round each
//! logit to f32 and write its bits in the order of the table.
//!
//! Bound. A CPU backend multiplies f32 inputs by the decoded weights. Each f32 sum of n terms, in
//! any order of the adds, adds at most n u of relative error, with u = 2^-24. The norms, the
//! clips, and the mixes rescale their inputs, so the relative errors of a path add. The bound sums
//! the dot lengths of the longest path through the visits and the head, and takes four times that
//! sum in u of the largest logit. The selection of the experts is discrete. A near tie of two
//! expert scores can give the runner another expert set, and then the logits leave the bound. So a
//! near tie can fail the test, and it cannot pass a wrong runner.

const std = @import("std");
const kv_budget = @import("../../core/kv_budget.zig");
const loader = @import("../../io/gguf/loader.zig");
const parser = @import("../../io/gguf/parser.zig");
const linear_dispatch = @import("../linear_dispatch.zig");
const Pool = @import("../pool.zig").Pool;
const test_gguf = @import("../testing/test_gguf.zig");
const InklingRunner = @import("runner.zig").InklingRunner;

const testing = std.testing;

// -- constants --------------------------------------------------------------

/// The tokens of the test: past the window of 8, the relative extent of 6, and the log scale
/// floor of 4, so the clamp, the pad entry, and the log scale all act.
const sequence = [_]u32{ 2, 5, 1, 7, 0, 3, 6, 4, 4, 1, 7, 2, 5, 0, 6, 3, 1, 1, 7, 4 };

const vocab = test_gguf.tokens.len;

/// The inputs of a conv tap before the current one.
const lags = 3;

/// The runner of the test has a window of 40 positions.
const test_window: u32 = 40;

/// The f32 bits of the reference logits of `sequence`: one line per position, `vocab` logits each.
const sequence_logits = [sequence.len * vocab]u32{
    0x3fe3497e, 0x3ebe4880, 0xbf8b34ce, 0x3eb721b3, 0xbf50e223, 0x4025ada8, 0x3fdf49e2, 0xbf2105e1,
    0xbfac3338, 0x3e38fba6, 0x3f4fce63, 0xbedde46f, 0xbf1c2fa5, 0xbd384568, 0xbff806a9, 0x3df91836,
    0x3ecf8f45, 0x3fbc3c26, 0xbfd2f942, 0xbea6cce4, 0x3f1be383, 0xbfcc215e, 0xbeb4f425, 0xbedc99f7,
    0x3f82c50b, 0xbf8ab765, 0xbf0a1fa1, 0x40231b37, 0xbe86820f, 0x3ed5bbca, 0x3e5a4acd, 0x3fc084d8,
    0x4012ead1, 0xbfcdb765, 0xbf06f79f, 0x3f012a15, 0xbe71e2df, 0xc0203669, 0xbfa0e3d4, 0xbf6f0f3d,
    0x3e39ad99, 0xbb94f3f8, 0xbe66b354, 0x3f25fc08, 0xbfad735c, 0x3f870949, 0xbfbdbba1, 0xbf8b3f80,
    0xbf724e22, 0x3ee19783, 0xc03e43fd, 0xbf1aa5cc, 0xbf16bbda, 0xc023b055, 0xc011a00a, 0x3f767c28,
    0x3e948ded, 0xbed013ba, 0x3f819ac9, 0x3ea79758, 0xbe3f3a7e, 0x3f9b0dd4, 0xbd520f4a, 0x3f89b29e,
    0x3ff5c57f, 0x3d94f2c5, 0x3f7fb486, 0x3efb07b8, 0x3f7cda32, 0xc033671c, 0xc0286ae3, 0x3f0e72f2,
    0xbe8fc7e8, 0xbf071e3e, 0x40049d75, 0x3f9418ce, 0xbf339708, 0xbfb638cb, 0xbda3379d, 0xbfc2ae6d,
    0x3e5ffbd3, 0xbf5d0eb4, 0xbfa2f862, 0xbf60eba2, 0xbf48dfa3, 0xbdd158af, 0xbfe9a5e1, 0xbfe11eb2,
    0x3f0c9788, 0x3f249985, 0xc01a8541, 0x3f5edc90, 0x3e85963d, 0x3efd6120, 0x40020496, 0xc002b1f1,
    0xbf9c26d7, 0xbddc7d4f, 0x3f5abc11, 0xbf950390, 0x3f43fd81, 0xbf8762e5, 0x3f403cf8, 0xbd99310a,
    0xbf6574a5, 0xbd775bb5, 0x3fa08ec8, 0x3fba0bbe, 0xbf9efa44, 0xc01fd11e, 0xbfbc4945, 0xc00b0743,
    0x3eff7bd6, 0x3e393d8e, 0xbff507a1, 0xbfe0dbf6, 0xbf326fcf, 0xbff194b8, 0xbeea541e, 0xbe923879,
    0xbf212d53, 0xbdac5d1d, 0xbf032c37, 0xbed2699d, 0x3fa2a782, 0x3f892902, 0x3e21c2db, 0xbfe67eba,
    0x3f83dda2, 0xbf5f63f1, 0xbedeedc5, 0x3de1fb96, 0xc040e8fa, 0xbef048d3, 0xbe91e376, 0xbfe64e34,
    0xbf9d5a74, 0xbf40be40, 0xbe89d365, 0xbffdaacd, 0xbf07159d, 0xbe7a2663, 0xbeefd8e7, 0xc01a14e7,
    0xbd29da7a, 0x3e4d27fc, 0xbf1fda11, 0xbeb594c3, 0xbfec237e, 0x3fa9ddec, 0xbe69d715, 0xc020749b,
    0x3e1a5c57, 0x3f3e3eed, 0xbf3ebb2e, 0x402e38ce, 0xbf5df076, 0xbbcff0c0, 0xbeec618b, 0x3b9e0064,
};

// -- api --------------------------------------------------------------------

/// The sum of the dot lengths of the longest path of one token: per visit the attention mix,
/// the Q/K/V controller, a projection, the scores, the value sum, the output projection, the FFN
/// mix, the FFN controller, the router, the expert matrices, and the convs, then the head.
pub fn pathLength(card: *const loader.ModelCard, n_visits: u32, positions: u32) u64 {
    const k = card.inkling.?;
    const d: u64 = card.embedding_length;
    const mix_states: u64 = card.n_layers / k.loop.block + 1;
    const mix = d + mix_states;
    const controller = 2 * d + k.loop.gate_rank;
    const attention = d + card.head_dim + positions + card.n_heads * card.head_dim;
    const ffn = d + d + card.moe.?.expert_ffn + card.moe.?.experts_used;
    const convs = 3 * (2 * (lags + 1) + 1);
    const visit = 2 * mix + 2 * controller + attention + ffn + convs;
    return n_visits * visit + mix + d;
}

// -- tests ------------------------------------------------------------------

test "InklingRunner: the logits of each position stay inside a stated bound of the f64 forward" {
    const reads_file = linear_dispatch.linearHasKernel(.iq2_xxs) and
        linear_dispatch.embedHasKernel(.q4_k);
    if (!reads_file) return error.SkipZigTest;

    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();

    const arena = arena_state.allocator();
    const built = try test_gguf.buildInkling(arena);
    const parsed = try parser.parse(arena, built.bytes);
    const card = try loader.cardFromParsed(parsed, "inkling.gguf", .debug);
    const refs = try loader.bindTensors(arena, parsed, built.bytes, "inkling.gguf", .debug);
    const loaded: loader.Loaded = .{
        .map = undefined,
        .parsed = parsed,
        .card = card,
        .tensors = refs,
    };

    var pool: Pool = undefined;
    try pool.init(testing.io, 1, 0);
    defer pool.deinit();
    var runner: InklingRunner = try .init(arena, &loaded, .{
        .plan = kv_budget.pinned(1, test_window),
        .max_rows = 8,
        .pool = &pool,
        .policy = .{ .n_threads = 1, .min_parallel_flops = 0 },
        .kv_dtype = .f32,
    });

    const k = card.inkling.?;
    const n_visits = k.loop.visits(card.n_layers);
    const path = pathLength(&card, n_visits, sequence.len);
    const u: f64 = std.math.pow(f64, 2, -24);
    for (sequence, 0..) |token, pos| {
        const got = try runner.step(token, @intCast(pos));
        var want: [vocab]f64 = undefined;
        for (&want, sequence_logits[pos * vocab ..][0..vocab]) |*w, bits| {
            w.* = @as(f32, @bitCast(bits));
        }

        var scale: f64 = 0;
        for (want) |w| {
            scale = @max(scale, @abs(w));
        }

        try testing.expect(scale > 0);
        const bound = 4 * @as(f64, @floatFromInt(path)) * u * scale;
        for (want, got) |w, g| {
            try testing.expect(@abs(w - g) <= bound);
        }
    }
}
