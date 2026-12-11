//! Golden-id gate for the qwen4 pre-tokenizer and the Qwen4 chat wrap against the real
//! Qwen4-35B-A3B file.
//!
//! Reference. The vocab and the merges of the file are those of Qwen3.5, and the split regex is the
//! Qwen3.5 regex. The reference encoder emits a pre-token that the vocab holds as one token before
//! it merges (`ignore_merges`). For 201 plain tokens of the vocab, the merges in rank order give 2
//! to 4 pieces. The golden ids below are 3 of those tokens, found by a merge of the bytes of every
//! plain token of the file in rank order. Each encodes to its own id, and the Qwen3.5 path splits
//! it.
//!
//! Plain text. A pre-token that the merges reach whole gives the same ids on both paths, so an
//! English sentence encodes equal to the Qwen3.5 path.
//!
//! Chat. The think tags are control tokens of this file, so the generation prompt of the wrap ends
//! with the one id of `<think>`.
//!
//! Fixture. The test finds the first shard through `test_fixtures.path`. It parses only a prefix
//! of the file, because the vocab needs the header alone.

const std = @import("std");
const zigferencer = @import("zigferencer");
const parser = zigferencer.parser;
const vocab_mod = zigferencer.vocab;
const bpe = zigferencer.bpe;
const chat = zigferencer.chat;

// -- fixtures ---------------------------------------------------------------

const model = "Qwen4-35B-A3B-UD-Q4_K_XL";

/// Three tokens that the merges of the file do not reach whole: the text and the id of each, and
/// the pieces of the Qwen3.5 path.
const Whole = struct { text: []const u8, id: u32, pieces: usize };
const whole_tokens = [_]Whole{
    .{ .text = "\u{4FF1}\u{4E50}\u{90E8}", .id = 104328, .pieces = 3 },
    .{ .text = "\u{52A0}\u{62FF}\u{5927}", .id = 108918, .pieces = 3 },
    .{ .text = "\u{65B0}\u{52A0}\u{5761}", .id = 109160, .pieces = 3 },
};

const sentence = "The capital of France is Paris, and 1234 people met there in 2026.";

/// The ids of the control tokens of the wrap, from the token table of the file.
const im_start: u32 = 248045;
const think_open: u32 = 248068;
const think_close: u32 = 248069;

/// The prefix of this size holds the metadata and the tensor table of the first shard.
const header_max = 32 << 20;

// -- fixtures: file ---------------------------------------------------------

fn loadVocab(arena: std.mem.Allocator) !vocab_mod.Vocab {
    const io = std.testing.io;
    const path = try zigferencer.test_fixtures.path(arena, model);
    const file = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer file.close(io);

    const prefix = try arena.alloc(u8, header_max);
    const n = try file.readPositionalAll(io, prefix, 0);
    const parsed = try parser.parse(arena, prefix[0..n]);
    return vocab_mod.buildFromParsed(arena, parsed);
}

// -- tests ------------------------------------------------------------------

test "qwen4 pre-tokenizer: a whole vocab token is one id, and plain text equals the qwen35 path" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();

    const arena = arena_state.allocator();
    const vocab = try loadVocab(arena);
    try std.testing.expectEqual(vocab_mod.PreType.qwen4, vocab.pre);
    try std.testing.expect(vocab.ignore_merges);
    try std.testing.expect(!vocab.add_bos);

    // The Qwen3.5 path: the same vocab, the same split, and no whole-token lookup.
    var qwen35 = vocab;
    qwen35.pre = .qwen;
    qwen35.ignore_merges = false;

    for (whole_tokens) |w| {
        const ids = try bpe.encodeAlloc(&vocab, arena, w.text, true);
        try std.testing.expectEqualSlices(u32, &.{w.id}, ids);
        const split = try bpe.encodeAlloc(&qwen35, arena, w.text, true);
        try std.testing.expectEqual(w.pieces, split.len);
    }

    const ids = try bpe.encodeAlloc(&vocab, arena, sentence, true);
    const split = try bpe.encodeAlloc(&qwen35, arena, sentence, true);
    try std.testing.expectEqualSlices(u32, split, ids);
    try std.testing.expect(ids.len >= 10);
}

test "the qwen4 chat wrap ends with the think id and holds no other think tag" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();

    const arena = arena_state.allocator();
    const vocab = try loadVocab(arena);
    const p = try chat.promptAlloc(arena, .{ .chatml_qwen4 = .high }, "Hi");
    const ids = try bpe.encodePromptAlloc(&vocab, arena, p.text, p.plain(), true);
    try std.testing.expectEqual(think_open, ids[ids.len - 1]);
    try std.testing.expectEqual(@as(usize, 3), std.mem.count(u32, ids, &.{im_start}));
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u32, ids, &.{think_open}));

    const off = try chat.promptAlloc(arena, .{ .chatml_qwen4 = .none }, "Hi");
    const off_ids = try bpe.encodePromptAlloc(&vocab, arena, off.text, off.plain(), true);
    const tail = off_ids[off_ids.len - 2 ..];
    try std.testing.expectEqualSlices(u32, &.{ think_open, think_close }, tail);
}
