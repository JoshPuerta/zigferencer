//! The render of each chat family against a hand render of the template of its model file, and the
//! tags of each chat format against the real vocab of each registered file.
//!
//! Goldens. Each golden follows the lines of the template that its test names. The text that a
//! golden holds is the text that the template writes for the same messages and effort.
//!
//! Vocab. A tag of a chat format must encode to one id in every file of its family, or the boot
//! refuses. A rendered history encodes each tag as its id, and a request text with tag strings
//! encodes as plain text.
//!
//! Fixture. The tests find each model file through `test_fixtures.path`. They parse only a prefix
//! of the file, because the vocab needs the header alone.

const std = @import("std");
const zigferencer = @import("zigferencer");
const parser = zigferencer.parser;
const vocab_mod = zigferencer.vocab;
const bpe = zigferencer.bpe;
const chat = zigferencer.chat;
const chat_format = zigferencer.chat_format;
const codec_parts = zigferencer.codec_parts;

// -- fixtures ---------------------------------------------------------------

/// The prefix of this size holds the metadata of every registered file.
const header_max = 32 << 20;

const bonsai_xhigh = "Reasoning effort is set to xhigh. Please think carefully through the " ++
    "task, validate key assumptions, consider plausible alternatives, and prioritize " ++
    "correctness, consistency, and clarity in the final answer.";
const bonsai_low = "Reasoning effort is set to low. Keep your thinking brief and focused, " ++
    "moving directly to the conclusion without unnecessary elaboration.";

fn render(arena: std.mem.Allocator, kind: chat.Kind, msgs: []const chat.Message) ![]const u8 {
    return (try chat.promptMessagesAlloc(arena, kind, msgs)).text;
}

fn loadVocab(arena: std.mem.Allocator, model: []const u8) !vocab_mod.Vocab {
    const io = std.testing.io;
    const path = try zigferencer.test_fixtures.path(arena, model);
    const file = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer file.close(io);

    const prefix = try arena.alloc(u8, header_max);
    const n = try file.readPositionalAll(io, prefix, 0);
    const parsed = try parser.parse(arena, prefix[0..n]);
    return vocab_mod.buildFromParsed(arena, parsed);
}

// -- tests: goldens ---------------------------------------------------------

test "qwen35: a past reasoning renders only after the last user query" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();

    const arena = arena_state.allocator();
    const kind: chat.Kind = .{ .chatml_qwen = .high };

    // Template lines 67-77 and 99-104: a reply before the last query loses its block.
    const before = [_]chat.Message{
        .{ .role = .user, .content = "Q1" },
        .{ .role = .assistant, .content = "A1", .reasoning = "r1" },
        .{ .role = .user, .content = "Q2" },
    };
    try std.testing.expectEqualStrings(
        "<|im_start|>user\nQ1<|im_end|>\n<|im_start|>assistant\nA1<|im_end|>\n" ++
            "<|im_start|>user\nQ2<|im_end|>\n<|im_start|>assistant\n<think>\n",
        try render(arena, kind, &before),
    );

    // A reply after the last query keeps its trimmed reasoning, also from the content.
    const after = [_]chat.Message{
        .{ .role = .user, .content = "Q1" },
        .{ .role = .assistant, .content = "A1", .reasoning = " r1\n" },
        .{ .role = .assistant, .content = "<think>\nr2\n</think>\n\nA2" },
    };
    try std.testing.expectEqualStrings(
        "<|im_start|>user\nQ1<|im_end|>\n" ++
            "<|im_start|>assistant\n<think>\nr1\n</think>\n\nA1<|im_end|>\n" ++
            "<|im_start|>assistant\n<think>\nr2\n</think>\n\nA2<|im_end|>\n" ++
            "<|im_start|>assistant\n<think>\n",
        try render(arena, kind, &after),
    );
}

test "bonsai: the effort sentence leads the system block, and every past reply keeps its block" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();

    const arena = arena_state.allocator();
    const msgs = [_]chat.Message{
        .{ .role = .system, .content = "Be brief." },
        .{ .role = .user, .content = "Q1" },
        .{ .role = .assistant, .content = "A1", .reasoning = "r1" },
        .{ .role = .user, .content = "Q2" },
        .{ .role = .assistant, .content = "A2" },
        .{ .role = .user, .content = "Q3" },
    };
    // Template lines 79-85 and 116-117: preserve_thinking is true by default.
    const turns = "<|im_start|>user\nQ1<|im_end|>\n" ++
        "<|im_start|>assistant\n<think>\nr1\n</think>\n\nA1<|im_end|>\n" ++
        "<|im_start|>user\nQ2<|im_end|>\n" ++
        "<|im_start|>assistant\n<think>\n\n</think>\n\nA2<|im_end|>\n" ++
        "<|im_start|>user\nQ3<|im_end|>\n<|im_start|>assistant\n";
    const Case = struct { effort: chat.Effort, head: []const u8, tail: []const u8 };
    const cases = [_]Case{
        .{ .effort = .medium, .head = "", .tail = "<think>\n" },
        .{ .effort = .xhigh, .head = bonsai_xhigh ++ "\n\n", .tail = "<think>\n" },
        .{ .effort = .max, .head = bonsai_xhigh ++ "\n\n", .tail = "<think>\n" },
        .{ .effort = .low, .head = bonsai_low ++ "\n\n", .tail = "<think>\n" },
        .{ .effort = .minimal, .head = bonsai_low ++ "\n\n", .tail = "<think>\n" },
        .{ .effort = .none, .head = "", .tail = "<think>\n\n</think>\n\n" },
    };
    for (cases) |c| {
        const want = try std.mem.concat(arena, u8, &.{
            "<|im_start|>system\n", c.head, "Be brief.<|im_end|>\n", turns, c.tail,
        });
        try std.testing.expectEqualStrings(
            want,
            try render(arena, .{ .chatml_bonsai = c.effort }, &msgs),
        );
    }

    // With no system message, the sentence forms a system block of its own. The single-turn wrap
    // writes the same text.
    const one = [_]chat.Message{.{ .role = .user, .content = "Hi" }};
    const lone = "<|im_start|>system\n" ++ bonsai_xhigh ++ "<|im_end|>\n" ++
        "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n";
    try std.testing.expectEqualStrings(lone, try render(arena, .{ .chatml_bonsai = .xhigh }, &one));
    try std.testing.expectEqualStrings(
        lone,
        (try chat.promptAlloc(arena, .{ .chatml_bonsai = .xhigh }, "Hi")).text,
    );
}

test "bonsai at medium renders the bytes of the qwen35 render of a single turn" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();

    const arena = arena_state.allocator();
    const bonsai: chat.Kind = .{ .chatml_bonsai = .medium };
    const qwen: chat.Kind = .{ .chatml_qwen = .high };
    const pairs = [_][2][]const u8{
        .{
            (try chat.promptAlloc(arena, bonsai, "Hi")).text,
            (try chat.promptAlloc(arena, qwen, "Hi")).text,
        },
        .{
            (try chat.promptSystemAlloc(arena, bonsai, "S")).text,
            (try chat.promptSystemAlloc(arena, qwen, "S")).text,
        },
        .{
            (try chat.promptFirstTurnAlloc(arena, bonsai, "Hi")).text,
            (try chat.promptFirstTurnAlloc(arena, qwen, "Hi")).text,
        },
        .{
            (try chat.promptContinuationAlloc(arena, bonsai, "Hi")).text,
            (try chat.promptContinuationAlloc(arena, qwen, "Hi")).text,
        },
    };
    for (pairs) |p| {
        try std.testing.expectEqualStrings(p[1], p[0]);
    }
}

test "qwen4: each effort writes its line, and a past reasoning renders in its block" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();

    const arena = arena_state.allocator();
    // Template lines 98-120 and 214-220. Medium rounds up to high, the default of the template.
    const Case = struct { effort: chat.Effort, line: []const u8, tail: []const u8 };
    const cases = [_]Case{
        .{ .effort = .none, .line = "off", .tail = "<think></think>" },
        .{ .effort = .minimal, .line = "low", .tail = "<think>" },
        .{ .effort = .low, .line = "low", .tail = "<think>" },
        .{ .effort = .medium, .line = "high", .tail = "<think>" },
        .{ .effort = .high, .line = "high", .tail = "<think>" },
        .{ .effort = .xhigh, .line = "xhigh", .tail = "<think>" },
        .{ .effort = .max, .line = "xhigh", .tail = "<think>" },
    };
    const msgs = [_]chat.Message{
        .{ .role = .user, .content = "Q1" },
        .{ .role = .assistant, .content = " A1\n", .reasoning = "\nr1 " },
        .{ .role = .user, .content = "Q2" },
    };
    for (cases) |c| {
        // Template lines 188-207: preserve_thinking is true by default.
        const head = "<|im_start|>system\nReasoning effort is set to ";
        const turns = ".<|im_end|>\n<|im_start|>user\nQ1<|im_end|>\n" ++
            "<|im_start|>assistant\n<think>r1</think>A1<|im_end|>\n" ++
            "<|im_start|>user\nQ2<|im_end|>\n<|im_start|>assistant\n";
        const want = try std.mem.concat(arena, u8, &.{ head, c.line, turns, c.tail });
        try std.testing.expectEqualStrings(
            want,
            try render(arena, .{ .chatml_qwen4 = c.effort }, &msgs),
        );
    }
}

test "inkling: each effort writes the number of the template map, and a reasoning block" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();

    const arena = arena_state.allocator();
    // Template lines 1-21: the map, and 0 for none.
    const Case = struct { effort: chat.Effort, number: []const u8 };
    const cases = [_]Case{
        .{ .effort = .none, .number = "0" },
        .{ .effort = .minimal, .number = "0.1" },
        .{ .effort = .low, .number = "0.2" },
        .{ .effort = .medium, .number = "0.7" },
        .{ .effort = .high, .number = "0.9" },
        .{ .effort = .xhigh, .number = "0.99" },
        .{ .effort = .max, .number = "0.99" },
    };
    const msgs = [_]chat.Message{
        .{ .role = .user, .content = "Q1" },
        .{ .role = .assistant, .content = "A1", .reasoning = "r1" },
        .{ .role = .assistant, .content = "", .reasoning = "r2" },
        .{ .role = .user, .content = "Q2" },
    };
    for (cases) |c| {
        // Template lines 71-76 and 124-126: the reasoning block comes first, and an empty content
        // with a reasoning writes no text block.
        const head = "<|message_system|><|content_text|>Thinking effort level: ";
        const turns = "<|end_message|>" ++
            "<|message_user|><|content_text|>Q1<|end_message|>" ++
            "<|message_model|><|content_thinking|>r1<|end_message|>" ++
            "<|message_model|><|content_text|>A1<|end_message|><|content_model_end_sampling|>" ++
            "<|message_model|><|content_thinking|>r2<|end_message|>" ++
            "<|content_model_end_sampling|>" ++
            "<|message_user|><|content_text|>Q2<|end_message|>";
        const want = try std.mem.concat(arena, u8, &.{ head, c.number, turns });
        const got = try render(arena, .{ .inkling = c.effort }, &msgs);
        try std.testing.expectEqualStrings(want, got);
    }
}

test "llama3 and smollm2: the render with no tools keeps its bytes" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();

    const arena = arena_state.allocator();
    const msgs = [_]chat.Message{
        .{ .role = .user, .content = "Q1" },
        .{ .role = .assistant, .content = "A1", .reasoning = "r1" },
        .{ .role = .user, .content = "Q2" },
    };
    try std.testing.expectEqualStrings(
        "<|start_header_id|>user<|end_header_id|>\n\nQ1<|eot_id|>" ++
            "<|start_header_id|>assistant<|end_header_id|>\n\nA1<|eot_id|>" ++
            "<|start_header_id|>user<|end_header_id|>\n\nQ2<|eot_id|>" ++
            "<|start_header_id|>assistant<|end_header_id|>\n\n",
        try render(arena, .llama3, &msgs),
    );
    try std.testing.expectEqualStrings(
        "<|im_start|>system\nYou are a helpful AI assistant named SmolLM, trained by Hugging " ++
            "Face<|im_end|>\n<|im_start|>user\nQ1<|im_end|>\n" ++
            "<|im_start|>assistant\nA1<|im_end|>\n" ++
            "<|im_start|>user\nQ2<|im_end|>\n<|im_start|>assistant\n",
        try render(arena, .chatml_smollm2, &msgs),
    );
}

test "the plain ranges hold a reasoning and a content per message at the message cap" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();

    const arena = arena_state.allocator();
    const many = [_]chat.Message{
        .{ .role = .assistant, .content = "a", .reasoning = "r" },
    } ** zigferencer.limits.max_chat_messages;
    const kinds = [_]chat.Kind{
        .{ .chatml_bonsai = .medium },
        .{ .chatml_qwen4 = .high },
        .{ .inkling = .high },
    };
    for (kinds) |kind| {
        const p = try chat.promptMessagesAlloc(arena, kind, &many);
        try std.testing.expectEqual(2 * many.len, p.plain().len);
    }
}

// -- tests: vocab -----------------------------------------------------------

const Family = struct { model: []const u8, kind: chat.Kind, force: []const u32 };

/// Every registered file. The forced ids are the close and the text after it in each vocab.
const families = [_]Family{
    .{ .model = "SmolLM2-135M-Instruct-Q8_0", .kind = .chatml_smollm2, .force = &.{} },
    .{ .model = "SmolLM2-135M-Instruct-Q4_0", .kind = .chatml_smollm2, .force = &.{} },
    .{ .model = "Meta-Llama-3.1-8B-Instruct-Q8_0", .kind = .llama3, .force = &.{} },
    .{ .model = "Meta-Llama-3.1-8B-Instruct-Q4_0", .kind = .llama3, .force = &.{} },
    .{ .model = "Qwen3.5-2B-Q8_0", .kind = .{ .chatml_qwen = .none }, .force = &.{ 248069, 271 } },
    .{ .model = "Qwen3.5-9B-Q8_0", .kind = .{ .chatml_qwen = .high }, .force = &.{ 248069, 271 } },
    .{
        .model = "Ternary-Bonsai-2.5-27B-Q2_0",
        .kind = .{ .chatml_bonsai = .medium },
        .force = &.{ 248069, 271 },
    },
    .{
        .model = "Ternary-Bonsai-2.5-27B-Q2_0-mtp",
        .kind = .{ .chatml_bonsai = .medium },
        .force = &.{ 248069, 271 },
    },
    .{
        .model = "Inkling-2-Mini-Uncensored-AD-IQ2_M",
        .kind = .{ .inkling = .high },
        .force = &.{ 200010, 200001, 200004 },
    },
    .{
        .model = "Qwen4-35B-A3B-UD-Q4_K_XL",
        .kind = .{ .chatml_qwen4 = .high },
        .force = &.{248069},
    },
};

test "every registered file encodes each tag of its format to one id" {
    for (families) |f| {
        var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
        defer arena_state.deinit();

        const arena = arena_state.allocator();
        const vocab = loadVocab(arena, f.model) catch |err| switch (err) {
            error.SkipZigTest => continue,
            else => return err,
        };
        const kind = zigferencer.registry.lookup(f.model).?.chat_template_kind;
        try std.testing.expectEqual(f.kind, kind);

        // The boot rule holds: every tag is one id with one rule, and the forced close is legal.
        const format = chat_format.formatOf(kind);
        const tags = try codec_parts.replyTagsOf(arena, &vocab, kind, 0);
        try std.testing.expectEqual(format.tags.len, tags.rules_len);
        try std.testing.expectEqualSlices(u32, f.force, tags.force[0..tags.force_len]);
        const vocab_size: u32 = @intCast(vocab.tokens.len);
        zigferencer.serve_reply_scan.assertReplyTags(tags, vocab.eos_id, vocab_size);

        // A rendered history encodes each tag as its id. The same strings in a request text
        // encode as plain text, so they give no tag id.
        const tag_text = try std.mem.concat(arena, u8, blk: {
            var texts: [zigferencer.limits.reply_tags_max][]const u8 = undefined;
            for (format.tags, 0..) |t, i| {
                texts[i] = t.text;
            }
            break :blk texts[0..format.tags.len];
        });
        const msgs = [_]chat.Message{
            .{ .role = .user, .content = tag_text },
            .{ .role = .assistant, .content = tag_text, .reasoning = tag_text },
            .{ .role = .user, .content = "Q" },
        };
        const prompt = try chat.promptMessagesAlloc(arena, chat.withEffort(kind, .high), &msgs);
        const ids = try bpe.encodePromptAlloc(&vocab, arena, prompt.text, prompt.plain(), false);
        const plain = try bpe.encodePromptAlloc(&vocab, arena, prompt.text, &.{}, false);
        for (tags.ruleSlice()) |r| {
            const in_template = std.mem.count(u32, ids, &.{r.id});
            const in_all = std.mem.count(u32, plain, &.{r.id});
            // The plain ranges hide every tag string of the request text.
            try std.testing.expect(in_template < in_all);
        }

        if (format.hasThink() and format.think_opens == .prompt) {
            // The generation prompt ends with the open id, or with the open id and a newline.
            const tail = ids[ids.len - 2 ..];
            try std.testing.expect(std.mem.findScalar(u32, tail, tags.idOf(.think_open).?) != null);
        }
    }
}
