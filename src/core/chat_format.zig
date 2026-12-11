//! The reply format of each chat family: the tag texts of a reply and what each tag does, the
//! effort lines of the template, and the call syntax. The server reads only this value. The render
//! stays code in `chat.zig`, because each template is a program.
//!
//! Tags. The boot encodes each tag text with the vocab of the model to one id. The reply scan of
//! the scheduler classifies every token of a turn by these ids, so no server file switches on the
//! family.
//!
//! New family. Add the `Kind` tag and its render prong in `chat.zig`, then its entry here, then
//! `Model.chat_template_kind` in `registry.zig`.

const std = @import("std");
const chat = @import("chat.zig");
const limits = @import("limits.zig");

// -- constants --------------------------------------------------------------

/// A family with no think tags renders every effort the same way.
const no_efforts: std.EnumArray(Effort, EffortLine) = .initFill(.{ .think = false, .text = null });

// The Qwen3.5 and Qwen4 files hold the tags as user-defined and control tokens. Both encode whole.
const qwen_tags = [_]TagText{
    .{ .text = "<think>", .action = .think_open },
    .{ .text = "</think>", .action = .think_close },
    .{ .text = "<tool_call>", .action = .call_open },
    .{ .text = "</tool_call>", .action = .call_close },
};

const llama_tags = [_]TagText{
    .{ .text = "<|python_tag|>", .action = .call_open },
    .{ .text = "<|eom_id|>", .action = .call_close },
};

const inkling_tags = [_]TagText{
    .{ .text = "<|content_thinking|>", .action = .think_open },
    .{ .text = "<|content_text|>", .action = .text_open },
    .{ .text = "<|content_invoke_tool_json|>", .action = .call_open },
    .{ .text = "<|end_message|>", .action = .block_close },
    .{ .text = "<|message_model|>", .action = .header },
};

/// The family of no template and the families with no think tags.
const plain: Format = .{
    .tags = &.{},
    .think_opens = .prompt,
    .resume_text = "",
    .outside = .content,
    .efforts = no_efforts,
    .on_effort = .none,
    .tools = .none,
    .calls_max = 0,
    .call_ends_at_eos = false,
    .keep_past_reasoning = false,
};

const llama3: Format = blk: {
    var f = plain;
    f.tags = &llama_tags;
    f.tools = .llama_json;
    // The template raises on a second call in one message.
    f.calls_max = 1;
    f.call_ends_at_eos = true;
    break :blk f;
};

pub const qwen35: Format = .{
    .tags = &qwen_tags,
    .think_opens = .prompt,
    .resume_text = "\n\n",
    .outside = .content,
    .efforts = effortTable(.initFill(null)),
    .on_effort = .high,
    .tools = .qwen35_xml,
    .calls_max = limits.openai_max_tool_calls,
    .call_ends_at_eos = false,
    .keep_past_reasoning = false,
};

// The template sentences of the efforts xhigh and low. Medium writes no line.
const bonsai_xhigh = "Reasoning effort is set to xhigh. Please think carefully through the " ++
    "task, validate key assumptions, consider plausible alternatives, and prioritize " ++
    "correctness, consistency, and clarity in the final answer.";
const bonsai_low = "Reasoning effort is set to low. Keep your thinking brief and focused, " ++
    "moving directly to the conclusion without unnecessary elaboration.";

pub const bonsai: Format = blk: {
    var f = qwen35;
    f.efforts = effortTable(.init(.{
        .none = null,
        .minimal = bonsai_low,
        .low = bonsai_low,
        .medium = null,
        .high = bonsai_xhigh,
        .xhigh = bonsai_xhigh,
        .max = bonsai_xhigh,
    }));
    // The registry renders medium, which writes no line, so the token hashes stay.
    f.on_effort = .medium;
    f.tools = .bonsai_xml;
    f.keep_past_reasoning = true;
    break :blk f;
};

pub const qwen4: Format = blk: {
    var f = qwen35;
    // The template writes no newline after a think close.
    f.resume_text = "";
    f.efforts = effortTable(.init(.{
        .none = "off",
        .minimal = "low",
        .low = "low",
        .medium = "high",
        .high = "high",
        .xhigh = "xhigh",
        .max = "xhigh",
    }));
    f.tools = .qwen4_xml;
    f.keep_past_reasoning = true;
    break :blk f;
};

pub const inkling: Format = .{
    .tags = &inkling_tags,
    .think_opens = .model,
    // The model writes its answer in a text block of a new message after the reasoning block.
    .resume_text = "<|message_model|><|content_text|>",
    .outside = .markup,
    // The effort map of the template, in the form of its number filter.
    .efforts = effortTable(.init(.{
        .none = "0",
        .minimal = "0.1",
        .low = "0.2",
        .medium = "0.7",
        .high = "0.9",
        .xhigh = "0.99",
        .max = "0.99",
    })),
    .on_effort = .high,
    .tools = .inkling_json,
    .calls_max = limits.openai_max_tool_calls,
    .call_ends_at_eos = false,
    .keep_past_reasoning = true,
};

comptime {
    for ([_]*const Format{ &plain, &llama3, &qwen35, &bonsai, &qwen4, &inkling }) |f| {
        std.debug.assert(f.tags.len <= limits.reply_tags_max);
        std.debug.assert(f.efforts.get(.none).think == false);
        std.debug.assert(f.efforts.get(f.on_effort).think == f.hasThink());
        if (f.think_opens == .model) std.debug.assert(f.hasThink());
    }
}

// -- types ------------------------------------------------------------------

/// The effort words of a request, the OpenAI set. A family maps each word to its own line.
pub const Effort = enum { none, minimal, low, medium, high, xhigh, max };

/// What one effort renders as in one family.
pub const EffortLine = struct {
    /// The turn can reason: a prompt block opens, or the model can open one.
    think: bool,
    /// The effort text of the template, or null when the template writes no line.
    text: ?[]const u8,
};

/// What a tag token does to the reply. The boot encodes each tag text to one id.
pub const TagAction = enum {
    think_open,
    think_close,
    call_open,
    call_close,
    text_open,
    block_close,
    header,
};

pub const TagText = struct { text: []const u8, action: TagAction };

/// The call syntax of a family.
pub const ToolForm = enum { none, qwen35_xml, bonsai_xml, qwen4_xml, llama_json, inkling_json };

/// Who opens a think block. `prompt`: the render opens it. `model`: the model opens it with its
/// `think_open` id.
pub const ThinkOpens = enum { prompt, model };

/// Where the text outside every block goes: the reply, or no reply field.
pub const Outside = enum { content, markup };

pub const Format = struct {
    /// The tags of the reply.
    tags: []const TagText,
    think_opens: ThinkOpens,
    /// The text forced after the think close at a budget: a separator, or the next block header.
    resume_text: []const u8,
    outside: Outside,
    efforts: std.EnumArray(Effort, EffortLine),
    /// The effort of `--thinking on`, the template default. A family with no think tags holds
    /// `none`.
    on_effort: Effort,
    tools: ToolForm,
    /// The most calls in one reply.
    calls_max: u8,
    /// End-of-sequence inside a call closes the call.
    call_ends_at_eos: bool,
    /// The template default of `preserve_thinking`. False keeps a past reasoning only after the
    /// last user query.
    keep_past_reasoning: bool,

    /// The text of the tag with `action`, or null.
    pub fn tagText(self: *const Format, action: TagAction) ?[]const u8 {
        for (self.tags) |t| {
            if (t.action == action) return t.text;
        }

        return null;
    }

    /// True when a reply of the family can hold a think block.
    pub fn hasThink(self: *const Format) bool {
        return self.tagText(.think_open) != null and self.thinkCloseText() != null;
    }

    /// The tag that ends a think block: the think close, else the block close.
    pub fn thinkCloseText(self: *const Format) ?[]const u8 {
        return self.tagText(.think_close) orelse self.tagText(.block_close);
    }
};

// -- api --------------------------------------------------------------------

/// The one switch over the family tag outside the render.
pub fn formatOf(kind: chat.Kind) *const Format {
    return switch (kind) {
        .none, .chatml_smollm2 => &plain,
        .llama3 => &llama3,
        .chatml_qwen => &qwen35,
        .chatml_bonsai => &bonsai,
        .chatml_qwen4 => &qwen4,
        .inkling => &inkling,
    };
}

// -- helpers ----------------------------------------------------------------

/// The open flag of every effort but `none`, with the text of `texts`.
fn effortTable(texts: std.EnumArray(Effort, ?[]const u8)) std.EnumArray(Effort, EffortLine) {
    var out: std.EnumArray(Effort, EffortLine) = undefined;
    for (std.enums.values(Effort)) |e| {
        out.set(e, .{ .think = e != .none, .text = texts.get(e) });
    }

    return out;
}

// -- tests ------------------------------------------------------------------

test "every family with think tags opens a block at every effort but none" {
    const kinds = [_]chat.Kind{
        .none,
        .chatml_smollm2,
        .llama3,
        .{ .chatml_qwen = .high },
        .{ .chatml_bonsai = .medium },
        .{ .chatml_qwen4 = .high },
        .{ .inkling = .high },
    };
    for (kinds) |kind| {
        const f = formatOf(kind);
        for (std.enums.values(Effort)) |e| {
            try std.testing.expectEqual(f.hasThink() and e != .none, f.efforts.get(e).think);
        }

        // Each tag text has one rule.
        for (f.tags, 0..) |a, i| {
            for (f.tags[i + 1 ..]) |b| {
                try std.testing.expect(!std.mem.eql(u8, a.text, b.text));
            }
        }
    }
}
