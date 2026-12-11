//! The vocabulary values a serve frontend needs: the token pieces of its codec and the reply tags
//! of the scheduler.
//!
//! Reply tags. A vocab that breaks a rule of `replyTagsFrom` refuses the boot, which keeps model
//! data away from the scheduler asserts. Each tag of the chat format is one id, no id has two
//! rules, and no rule is on the end-of-sequence id. The forced ids start with the think close,
//! number at most `think_force_ids_max`, and hold no end-of-sequence id and no open tag.

const std = @import("std");

const bpe = @import("../../core/tokenizer/bpe.zig");
const chat = @import("../../core/chat.zig");
const chat_format = @import("../../core/chat_format.zig");
const limits = @import("../../core/limits.zig");
const parser = @import("../../io/gguf/parser.zig");
const vocab_mod = @import("../../core/tokenizer/vocab.zig");
const reply_scan = @import("../../serve/reply_scan.zig");

const log = std.log.scoped(.serve);

// -- types ------------------------------------------------------------------

/// The ingredients a frontend needs to build its own codec.
pub const CodecParts = struct {
    vocab: *const vocab_mod.Vocab,
    pieces: []const []const u8,
    /// The registry kind with the `--thinking` flag applied.
    kind: chat.Kind,
    eos_id: u32,
};

// -- api --------------------------------------------------------------------

/// Decode the displayable bytes of every id once at startup. A piece past the serve cap fails the
/// boot, never a silent truncation. A control token gets the empty piece. A user-defined token
/// keeps its text.
pub fn buildPieces(arena: std.mem.Allocator, v: *const vocab_mod.Vocab) ![]const []const u8 {
    std.debug.assert(v.is_control.len == v.tokens.len);

    const pieces = try arena.alloc([]const u8, v.tokens.len);
    for (pieces, v.is_control, 0..) |*piece, control, id| {
        if (control) {
            std.debug.assert(v.is_special[id]);
            piece.* = "";
            continue;
        }

        piece.* = try bpe.decodeAlloc(v, arena, &[_]u32{@intCast(id)});
        if (piece.len > limits.max_token_text_bytes) {
            log.err("token {d} decodes to {d} bytes (serve cap {d})", .{
                id, piece.len, limits.max_token_text_bytes,
            });
            return error.TokenPieceTooLong;
        }
    }

    log.debug("pieces: {d} tokens materialized", .{pieces.len});
    return pieces;
}

/// The reply tags of `kind` as ids, with the server budget. A kind with no tags gets a config
/// with no rule, so the scheduler refuses every open turn and budget.
pub fn replyTagsOf(
    arena: std.mem.Allocator,
    v: *const vocab_mod.Vocab,
    kind: chat.Kind,
    budget: u32,
) !reply_scan.ReplyTags {
    const format = chat_format.formatOf(kind);
    std.debug.assert(format.tags.len <= limits.reply_tags_max);

    // Encode each tag text, and the close with the text forced after it.
    var encoded: [limits.reply_tags_max][]const u32 = undefined;
    for (format.tags, 0..) |t, i| {
        encoded[i] = try bpe.encodeAlloc(v, arena, t.text, false);
    }

    var force: []const u32 = &.{};
    if (format.thinkCloseText()) |close| {
        if (format.hasThink()) {
            const text = try std.mem.concat(arena, u8, &.{ close, format.resume_text });
            force = try bpe.encodeAlloc(v, arena, text, false);
        }
    }

    var tags = replyTagsFrom(format, encoded[0..format.tags.len], force, v.eos_id) catch |err| {
        for (format.tags, encoded[0..format.tags.len]) |t, ids| {
            log.err("reply tags: {s} encodes to {any}", .{ t.text, ids });
        }
        log.err("reply tags: the forced close encodes to {any}", .{force});
        log.err("reply tags: each tag must be one id, with one rule, other than " ++
            "end-of-sequence {d}. The forced close must start with the close and hold at most " ++
            "{d} ids, none of them end-of-sequence or an open tag", .{
            v.eos_id, limits.think_force_ids_max,
        });
        return err;
    };
    tags.open_default = chat.canThink(kind);
    tags.budget = budget;
    std.debug.assert(budget == 0 or tags.force_len >= 1);

    log.debug("reply tags: {d} rules, forced {any}", .{
        tags.rules_len, tags.force[0..tags.force_len],
    });
    return tags;
}

pub fn codecParts(
    v: *const vocab_mod.Vocab,
    pieces: []const []const u8,
    kind: chat.Kind,
) CodecParts {
    return .{
        .vocab = v,
        .pieces = pieces,
        .kind = kind,
        .eos_id = v.eos_id,
    };
}

// -- helpers ----------------------------------------------------------------

/// The rules that the scheduler asserts at init, checked on the encoded ids. `encoded` holds the
/// ids of each tag text of `format`, and `force` the ids of the forced close.
fn replyTagsFrom(
    format: *const chat_format.Format,
    encoded: []const []const u32,
    force: []const u32,
    eos_id: u32,
) error{ReplyTagsUnusable}!reply_scan.ReplyTags {
    std.debug.assert(encoded.len == format.tags.len);
    std.debug.assert(encoded.len <= limits.reply_tags_max);

    var tags: reply_scan.ReplyTags = .{
        .think_opens = format.think_opens,
        .outside = format.outside,
        .calls_max = format.calls_max,
        .call_ends_at_eos = format.call_ends_at_eos,
    };
    for (format.tags, encoded) |t, ids| {
        if (ids.len != 1) return error.ReplyTagsUnusable;
        if (ids[0] == eos_id) return error.ReplyTagsUnusable;
        if (tags.actionOf(ids[0]) != null) return error.ReplyTagsUnusable;

        tags.rules[tags.rules_len] = .{ .id = ids[0], .action = t.action };
        tags.rules_len += 1;
    }

    if (!format.hasThink()) {
        std.debug.assert(force.len == 0);
        return tags;
    }

    if (force.len == 0 or force.len > limits.think_force_ids_max) return error.ReplyTagsUnusable;
    if (force[0] != tags.closeId().?) return error.ReplyTagsUnusable;
    for (force) |id| {
        if (id == eos_id) return error.ReplyTagsUnusable;
        if (tags.actionOf(id) == .think_open) return error.ReplyTagsUnusable;
    }

    @memcpy(tags.force[0..force.len], force);
    tags.force_len = @intCast(force.len);
    std.debug.assert(tags.force[0] == tags.closeId().?);
    std.debug.assert(tags.rules_len == format.tags.len);
    return tags;
}

// -- tests ------------------------------------------------------------------

test "replyTagsFrom: one id per tag, the close first, and no end-of-sequence id" {
    // The Qwen3.5 ids: the four tags, and the `\n\n` separator of the forced close.
    const qwen = &chat_format.qwen35;
    const tags_ok = [_][]const u32{ &.{248068}, &.{248069}, &.{248058}, &.{248059} };
    const sep: u32 = 271;
    const eos: u32 = 248046;
    const tags = try replyTagsFrom(qwen, &tags_ok, &.{ 248069, sep }, eos);
    try std.testing.expectEqual(@as(?u32, 248068), tags.idOf(.think_open));
    try std.testing.expectEqual(@as(?u32, 248069), tags.closeId());
    try std.testing.expectEqual(@as(?chat_format.TagAction, .call_open), tags.actionOf(248058));
    try std.testing.expectEqualSlices(u32, &.{ 248069, sep }, tags.force[0..tags.force_len]);
    try std.testing.expect(tags.hasCalls());
    try std.testing.expectEqual(qwen.calls_max, tags.calls_max);

    // Each refusal below breaks one rule.
    const bad = error.ReplyTagsUnusable;
    const split = [_][]const u32{ &.{ 27, 28 }, &.{248069}, &.{248058}, &.{248059} };
    try std.testing.expectError(bad, replyTagsFrom(qwen, &split, &.{ 248069, sep }, eos));
    const twice = [_][]const u32{ &.{248068}, &.{248069}, &.{248068}, &.{248059} };
    try std.testing.expectError(bad, replyTagsFrom(qwen, &twice, &.{ 248069, sep }, eos));
    const on_eos = [_][]const u32{ &.{248068}, &.{248069}, &.{eos}, &.{248059} };
    try std.testing.expectError(bad, replyTagsFrom(qwen, &on_eos, &.{ 248069, sep }, eos));
    try std.testing.expectError(bad, replyTagsFrom(qwen, &tags_ok, &.{ sep, 248069 }, eos));
    try std.testing.expectError(bad, replyTagsFrom(qwen, &tags_ok, &.{}, eos));
    try std.testing.expectError(
        bad,
        replyTagsFrom(qwen, &tags_ok, &.{ 248069, sep, sep, sep, sep }, eos),
    );
    try std.testing.expectError(bad, replyTagsFrom(qwen, &tags_ok, &.{ 248069, eos }, eos));
    try std.testing.expectError(bad, replyTagsFrom(qwen, &tags_ok, &.{ 248069, 248068 }, eos));
    // The bound itself is legal.
    const widest = try replyTagsFrom(qwen, &tags_ok, &.{ 248069, sep, sep, sep }, eos);
    try std.testing.expectEqual(limits.think_force_ids_max, widest.force_len);

    // The Inkling ids: the close leads three forced ids, none of them end-of-sequence 200006.
    const ink = [_][]const u32{ &.{200008}, &.{200004}, &.{200049}, &.{200010}, &.{200001} };
    const ink_force = [_]u32{ 200010, 200001, 200004 };
    const ink_tags = try replyTagsFrom(&chat_format.inkling, &ink, &ink_force, 200006);
    try std.testing.expectEqual(@as(?u32, 200010), ink_tags.closeId());
    try std.testing.expectEqual(chat_format.ThinkOpens.model, ink_tags.think_opens);
    try std.testing.expect(ink_tags.hasCalls());

    // The Llama ids: the call tags, a cap of one call, and end-of-sequence closes a call.
    const llama = [_][]const u32{ &.{128010}, &.{128008} };
    const llama_tags = try replyTagsFrom(chat_format.formatOf(.llama3), &llama, &.{}, 128009);
    try std.testing.expect(llama_tags.hasCalls());
    try std.testing.expect(!llama_tags.hasThink());
    try std.testing.expectEqual(@as(u8, 1), llama_tags.calls_max);
    try std.testing.expect(llama_tags.call_ends_at_eos);
}

test "buildPieces: a control token has the empty piece, and every other token has its text" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();

    const arena = arena_state.allocator();
    const tokens = [_][]const u8{ "a", "<|end|>", "<tool>", "b", "<|ctl|>" };
    // The GGUF token types: 1 normal, 3 control, 4 user-defined.
    const types = [_]i32{ 1, 3, 4, 1, 3 };
    const metadata = [_]parser.MetadataPair{
        .{ .key = "tokenizer.ggml.tokens", .value = .{ .array = .{ .strings = &tokens } } },
        .{ .key = "tokenizer.ggml.merges", .value = .{ .array = .{ .strings = &.{} } } },
        .{ .key = "tokenizer.ggml.token_type", .value = .{ .array = .{ .i32s = &types } } },
        .{ .key = "tokenizer.ggml.eos_token_id", .value = .{ .u32_val = 1 } },
    };
    const v = try vocab_mod.buildFromParsed(arena, .{
        .header = undefined,
        .metadata = &metadata,
        .tensors = &.{},
        .data_offset = 0,
        .alignment = 1,
    });
    const pieces = try buildPieces(arena, &v);
    try std.testing.expectEqual(tokens.len, pieces.len);
    try std.testing.expectEqualStrings("", pieces[1]);
    try std.testing.expectEqualStrings("<tool>", pieces[2]);

    // The piece is empty exactly when the token is a control token.
    for (pieces, types, tokens) |piece, token_type, token| {
        try std.testing.expectEqual(token_type == 3, piece.len == 0);
        if (token_type != 3) {
            try std.testing.expectEqualStrings(token, piece);
        }
    }
}
