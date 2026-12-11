//! The datapath of the OpenAI frontend. It parses and validates an untrusted request body
//! into a value, and it maps a rejection to an HTTP error. The HTTP shell (`http_server.zig`) calls
//! it and owns the transport.
//!
//! Trust boundary. Every guard turns malformed input into a typed `ReqError` that the shell
//! renders as a 4xx, never into an assert.
//!
//! Parse. `parseChatRequest` rejects the input the server cannot answer correctly, such as
//! `n > 1`, a sampling field out of its range, or a frequency penalty. It ignores the other
//! fields it does not support (logprobs), so a generic OpenAI client works. It logs each of
//! the first `UnknownFields.table_cap` ignored names once per process. The `model` string passes
//! through for the shell to check. A known field with a value of the wrong type is
//! `error.BadField`, and `diag` names it. Each sampling guard reads as the range it accepts, so a
//! NaN fails it. The ranges are the binary wire guards, so the scheduler accepts every value that
//! passes.
//!
//! Thinking. Each family of fields resolves to one value: the effort fields to one effort, the
//! switches to one flag, and the budgets to one budget. Two fields of one family that disagree get
//! a 400 that names both, and so do a switch and an effort that disagree. A budget of 0 turns
//! thinking off, so it wins over every other field. An effort maps to the effort line of the
//! family of the model. A model with no think tags accepts only the closed modes, the rule of the
//! binary wire. A budget above 0 also needs the ids of a forced close, or the scheduler refuses it.
//!
//! Content. A message `content` is a string, an array of text parts, or null on an assistant
//! message. The parse joins the texts of the parts in order with no separator, so the joined text
//! renders as one plain range, as a string does. A part of another type gets a 400 that names it.
//!
//! UTF-8. A streamed token can be a partial multi-byte sequence (byte-fallback tokens, emoji). A
//! JSON string must be valid UTF-8, so the shell emits the prefix that `completeUtf8Len` returns
//! and carries the remainder of at most three bytes into the next chunk.
//!
//! Roles. `developer` is `system`, as the templates render it. A `tool` message carries the
//! result of a past call. Any other role gets a 400.
//!
//! Tools. Each tool is a `function` value with a valid name, and the render keeps the value as
//! the client sent it. `tool_choice` takes `auto` and `none`. `none` renders no tool and turns
//! the calls of the turn off. A forced choice needs constrained decoding, which the server does
//! not have, so it gets a 400. `parallel_tool_calls: false` caps a reply at one call. A model
//! with no tool syntax refuses tools unless the choice is `none`. A past call carries its
//! arguments as the JSON text of an object.
//!
//! Errors. A turn that the scheduler refuses as `forbidden` is a request the model cannot serve, so
//! it is a 400 with the detail of the scheduler.
//!
//! Parts. `reply_fold.zig` folds the token events of a turn into the reply fields.
//! `stop_matcher.zig` cuts the reply text before the first stop string.
//! `unknown_field_set.zig` holds the ignored field names that the parse logs once.

const std = @import("std");
const Allocator = std.mem.Allocator;
const chat = @import("../../core/chat.zig");
const chat_format = @import("../../core/chat_format.zig");
const limits = @import("../../core/limits.zig");
const types = @import("types.zig");
const protocol = @import("../protocol.zig");
const prop = @import("../../core/utils/prop.zig");
const reply_fold = @import("reply_fold.zig");
const reply_scan = @import("../reply_scan.zig");
const tool_form = @import("../../core/tool_form.zig");
const stop_matcher = @import("stop_matcher.zig");
const unknown_field_set = @import("unknown_field_set.zig");

const log = std.log.scoped(.serve_openai);

// -- constants --------------------------------------------------------------

/// The refusal message of each known field with a value of the wrong type.
const bad_field_messages = blk: {
    const fields = @typeInfo(types.ChatRequest).@"struct".fields;
    var messages: [fields.len][]const u8 = undefined;
    for (fields, &messages) |f, *m| {
        m.* = "'" ++ f.name ++ "' has a value of the wrong JSON type";
    }

    break :blk messages;
};

const thinking_unsupported_message = "enable_thinking true does not apply to this model, " ++
    "because its chat template has no thinking mode";
const budget_unsupported_message = "thinking_token_budget above 0 does not apply to this " ++
    "model, because its chat template has no thinking mode";
const budget_no_forced_close_message =
    "thinking_token_budget above 0 does not apply to this model, " ++
    "because the server has no forced close for its think block";
const effort_unsupported_message = "a reasoning effort other than none does not apply to this " ++
    "model, because its chat template has no thinking mode";
const bad_effort_message = "a reasoning effort must be none, minimal, low, medium, high, " ++
    "xhigh, or max. chat_template_kwargs.reasoning_effort also takes off";
const bad_tools_message = std.fmt.comptimePrint(
    "tools must be an array of at most {d} values of the form " ++
        "{{\"type\": \"function\", \"function\": {{\"name\": ...}}}}, and each name " ++
        "must have 1 to {d} letters, digits, _, or -",
    .{ limits.openai_max_tools, limits.openai_max_tool_name_bytes },
);
const bad_tool_call_message = std.fmt.comptimePrint(
    "a tool call of an assistant message must name a function with 1 to {d} letters, digits, " ++
        "_, or -, and its arguments must be the JSON text of an object",
    .{limits.openai_max_tool_name_bytes},
);
const tools_unsupported_message = "tools do not apply to this model, because its chat " ++
    "template has no tool syntax. Send no tools, or tool_choice none";

// -- types ------------------------------------------------------------------

pub const ReqError = error{
    BadJson,
    /// A known field holds a JSON value of the wrong type. `Diag.field` names it.
    BadField,
    NoMessages,
    TooManyMessages,
    NTooLarge,
    BadTemperature,
    BadTopP,
    BadTopK,
    BadMinP,
    BadPresencePenalty,
    BadRepetitionPenalty,
    FrequencyUnsupported,
    BadThinkingBudget,
    ThinkingUnsupported,
    BudgetUnsupported,
    BudgetNoForcedClose,
    /// An effort field holds a word outside the effort set.
    BadEffort,
    BadReasoningMaxTokens,
    /// Two thinking fields disagree. `Diag.detail` names both.
    ThinkingConflict,
    /// An effort other than `none` on a model with no think tags.
    EffortUnsupported,
    /// `stop` is not a string or an array of short strings.
    BadStop,
    /// A message holds more content parts than `limits.openai_max_content_parts`.
    TooManyParts,
    /// A content part is not text. `Diag.detail` names its type.
    ContentPartUnsupported,
    /// A role other than system, developer, user, assistant, and tool.
    BadRole,
    /// `tools` is not an array of function values with valid names.
    BadTools,
    TooManyTools,
    /// `tool_choice` is not `auto`, `none`, `required`, or a named function.
    BadToolChoice,
    /// `tool_choice` is `required` or a named function.
    ToolChoiceUnsupported,
    /// A past call has a bad name or arguments, or a message other than an assistant has calls.
    BadToolCall,
    TooManyToolCalls,
    /// Tools on a model with no tool syntax, with a choice other than `none`.
    ToolsUnsupported,
    OutOfMemory,
};

/// A known top-level field of a chat request.
pub const ChatField = std.meta.FieldEnum(types.ChatRequest);

/// The detail of a refusal that the error tag cannot carry.
pub const Diag = struct {
    /// Set with `error.BadField`, null otherwise.
    field: ?ChatField = null,
    /// The arena-owned message of `error.ContentPartUnsupported` and `error.ThinkingConflict`,
    /// null otherwise.
    detail: ?[]const u8 = null,
};

const UnknownFields = unknown_field_set.UnknownFields;

/// The source of an omitted sampling field. `model` takes the card entry of
/// the resolved thinking mode. `greedy` keeps the greedy
/// identity for every omitted field.
pub const SamplingDefaults = enum {
    model,
    greedy,

    pub fn parse(raw: []const u8) ?SamplingDefaults {
        return std.meta.stringToEnum(SamplingDefaults, raw);
    }
};

/// The default sampling entry of each thinking mode. A model with no card has
/// the greedy entry in both modes.
pub const DefaultEntries = struct {
    think: protocol.Sampling,
    plain: protocol.Sampling,

    pub const greedy: DefaultEntries = .{
        .think = protocol.Sampling.greedy,
        .plain = protocol.Sampling.greedy,
    };

    pub fn init(
        mode: SamplingDefaults,
        card_think: protocol.Sampling,
        card_plain: protocol.Sampling,
    ) DefaultEntries {
        // The engine has no frequency penalty, so a card entry never carries one.
        std.debug.assert(card_think.frequency_penalty == 0);
        std.debug.assert(card_plain.frequency_penalty == 0);

        return switch (mode) {
            .model => .{ .think = card_think, .plain = card_plain },
            .greedy => greedy,
        };
    }

    pub fn entry(self: DefaultEntries, think_open: bool) protocol.Sampling {
        return if (think_open) self.think else self.plain;
    }
};

/// The sampling fields as the request sent them. Null is an omitted field,
/// which takes the default entry of the resolved thinking mode.
pub const SamplingFields = struct {
    temperature: ?f32 = null,
    top_k: ?u32 = null,
    top_p: ?f32 = null,
    min_p: ?f32 = null,
    presence_penalty: ?f32 = null,
    repetition_penalty: ?f32 = null,
    seed: ?u64 = null,
};

/// `thinking_token_budget` in the vLLM shape. `server` is an absent field or
/// -1. `off` is 0, which closes the block before the reply. `tokens` forces
/// the close after that count of think tokens.
pub const ThinkBudget = union(enum) {
    server,
    off,
    tokens: u32,
};

/// The thinking fields of a request, each family resolved to one value.
pub const ThinkRequest = struct {
    /// `enable_thinking` and `reasoning.enabled`: true is `on`, false is `off`, absent is `auto`.
    flag: chat.ThinkingFlag = .auto,
    /// The effort of the three effort fields, or null when the request sends none.
    effort: ?chat_format.Effort = null,
    /// `thinking_token_budget` and `reasoning.max_tokens`.
    budget: ThinkBudget = .server,
    /// `reasoning.exclude` and `include_reasoning: false`: the reply omits the reasoning text.
    exclude: bool = false,
};

/// The `tool_choice` values that the server serves.
pub const ToolChoice = enum { auto, none };

/// The tools of one turn, resolved against the model.
pub const ToolsMode = struct {
    /// The tool values that the render writes. Empty under `tool_choice: none`.
    render: []const std.json.Value,
    turn: reply_scan.ToolsTurn,
};

/// The thinking of one turn, resolved against the model.
pub const TurnMode = struct {
    kind: chat.Kind,
    /// Null takes the server budget.
    think_budget: ?u32,
};

/// A validated chat request: arena-owned `chat.Message` values, the sampling fields, the budgets.
pub const Request = struct {
    /// The `model` string as sent, empty when omitted. The shell answers 404 on a mismatch.
    model: []const u8,
    messages: []const chat.Message,
    sampling: SamplingFields,
    max_tokens: u32,
    stream: bool,
    think: ThinkRequest,
    /// At most `limits.openai_max_stops` strings, each 1 to `limits.openai_max_stop_bytes` long.
    stop: []const []const u8,
    /// `stream_options.include_usage`: a stream ends with a usage chunk.
    include_usage: bool,
    /// At most `limits.openai_max_tools` function values, each with a valid name.
    tools: []const std.json.Value,
    tool_choice: ToolChoice,
    /// `parallel_tool_calls`: false caps a reply at one call.
    parallel_calls: bool,
};

pub const HttpError = struct {
    status: u16,
    type: []const u8,
    message: []const u8,
    overflow: ?ContextOverflow = null,
};

/// The numbers of a prompt that does not fit the session window.
pub const ContextOverflow = struct { n_prompt_tokens: u32, n_ctx: u32 };

// -- state ------------------------------------------------------------------

var unknown_fields: UnknownFields = .{};

// -- api --------------------------------------------------------------------

/// The budget of a request that names none. A flag of 0 is the whole window.
pub fn resolveDefaultMaxTokens(flag: u32, max_seq: u32) u32 {
    std.debug.assert(max_seq >= 1);

    const resolved = if (flag == 0) max_seq else @min(flag, max_seq);
    std.debug.assert(resolved >= 1);
    std.debug.assert(resolved <= max_seq);
    return resolved;
}

/// The llama.cpp answer to a prompt longer than the window. A client can read
/// both numbers and shorten the conversation.
pub fn exceedContextError(
    arena: Allocator,
    n_prompt_tokens: u32,
    n_ctx: u32,
) error{OutOfMemory}!HttpError {
    const message = try std.fmt.allocPrint(
        arena,
        "the request of {d} tokens exceeds the context of {d} tokens",
        .{ n_prompt_tokens, n_ctx },
    );
    return .{
        .status = 400,
        .type = "exceed_context_size_error",
        .message = message,
        .overflow = .{ .n_prompt_tokens = n_prompt_tokens, .n_ctx = n_ctx },
    };
}

/// The wire value of an HTTP error.
pub fn errorObject(e: HttpError) types.ErrorObject {
    const overflow = e.overflow orelse return .{
        .@"error" = .{ .message = e.message, .type = e.type },
    };
    return .{ .@"error" = .{
        .code = e.status,
        .message = e.message,
        .type = e.type,
        .n_prompt_tokens = overflow.n_prompt_tokens,
        .n_ctx = overflow.n_ctx,
    } };
}

/// Map a rejection to its OpenAI HTTP error. A malformed request is a client error (4xx), and an
/// allocation failure is a 500. The shell raises the `internal` 5xx on an engine fault.
/// `diag` is the detail that `parseChatRequest` gives with the error.
pub fn reqErrorToHttp(e: ReqError, diag: Diag) HttpError {
    // Check that the diagnostic matches the error.
    if (e == error.BadField) std.debug.assert(diag.field != null);
    if (e != error.BadField) std.debug.assert(diag.field == null);
    const detailed = e == error.ContentPartUnsupported or e == error.ThinkingConflict;
    if (detailed) std.debug.assert(diag.detail != null);
    if (!detailed) std.debug.assert(diag.detail == null);

    // Pick the message of the error.
    const message: []const u8 = switch (e) {
        error.BadJson => "malformed JSON body",
        error.BadField => bad_field_messages[@intFromEnum(diag.field.?)],
        error.NoMessages => "'messages' is required and must be non-empty",
        error.TooManyMessages => "too many messages",
        error.NTooLarge => "only n=1 is supported",
        error.BadTemperature => "temperature must be a finite number of 0 or more",
        error.BadTopP => "top_p must be more than 0 and at most 1",
        error.BadTopK => std.fmt.comptimePrint(
            "top_k must be -1 or in the range 0 to {d}",
            .{limits.max_top_k},
        ),
        error.BadMinP => "min_p must be in the range 0 to 1",
        error.BadPresencePenalty => std.fmt.comptimePrint(
            "presence_penalty must be in the range -{d} to {d}",
            .{ limits.max_presence_penalty, limits.max_presence_penalty },
        ),
        error.BadRepetitionPenalty => std.fmt.comptimePrint(
            "repetition_penalty must be more than 0 and at most {d}",
            .{limits.max_repetition_penalty},
        ),
        error.FrequencyUnsupported => protocol.frequency_unsupported_detail ++
            ". The only accepted value is 0",
        error.BadThinkingBudget => std.fmt.comptimePrint(
            "thinking_token_budget must be -1, 0, or a count from 1 to {d}",
            .{limits.max_model_ctx},
        ),
        error.ThinkingUnsupported => thinking_unsupported_message,
        error.BudgetUnsupported => budget_unsupported_message,
        error.BudgetNoForcedClose => budget_no_forced_close_message,
        error.BadEffort => bad_effort_message,
        error.BadReasoningMaxTokens => std.fmt.comptimePrint(
            "reasoning.max_tokens must be a count from 0 to {d}",
            .{limits.max_model_ctx},
        ),
        error.ThinkingConflict => diag.detail.?,
        error.EffortUnsupported => effort_unsupported_message,
        error.BadStop => std.fmt.comptimePrint(
            "stop must be a string or an array of at most {d} strings, each of 1 to {d} bytes",
            .{ limits.openai_max_stops, limits.openai_max_stop_bytes },
        ),
        error.TooManyParts => std.fmt.comptimePrint(
            "a message content holds more than {d} parts",
            .{limits.openai_max_content_parts},
        ),
        error.ContentPartUnsupported => diag.detail.?,
        error.BadRole => "a message role must be system, developer, user, assistant, or tool",
        error.BadTools, error.TooManyTools => bad_tools_message,
        error.BadToolChoice => "tool_choice must be auto, none, required, or a named function",
        error.ToolChoiceUnsupported => "tool_choice required and a named function need " ++
            "constrained decoding, which this server does not have. Send auto or none",
        error.BadToolCall => bad_tool_call_message,
        error.TooManyToolCalls => std.fmt.comptimePrint(
            "an assistant message holds more than {d} tool calls",
            .{limits.openai_max_tool_calls},
        ),
        error.ToolsUnsupported => tools_unsupported_message,
        error.OutOfMemory => return .{
            .status = 500,
            .type = "server_error",
            .message = "out of memory",
        },
    };

    // Return the client error.
    return .{ .status = 400, .type = "invalid_request_error", .message = message };
}

/// Map the refusal of a turn by the scheduler to its OpenAI HTTP error. The shell answers
/// `turn_too_long` with the numbers of the prompt, so it never passes that code. `detail` is the
/// text of the scheduler, in the request arena.
pub fn turnRefusal(code: protocol.ErrorCode, detail: []const u8) HttpError {
    std.debug.assert(code != .turn_too_long);

    const out: HttpError = switch (code) {
        .forbidden => .{
            .status = 400,
            .type = "invalid_request_error",
            .message = if (detail.len > 0) detail else "the model cannot serve this request",
        },
        .sessions_exhausted, .session_busy => .{
            .status = 503,
            .type = "server_error",
            .message = "server busy",
        },
        else => .{ .status = 500, .type = "server_error", .message = "internal error" },
    };
    std.debug.assert(out.message.len > 0);
    std.debug.assert(out.overflow == null);
    return out;
}

/// Map a refusal of the render to its OpenAI HTTP error. Each one but an allocation failure is a
/// conversation that the template of the model cannot render.
pub fn renderErrorToHttp(e: chat.RenderError) HttpError {
    const message: []const u8 = switch (e) {
        error.OutOfMemory => return .{
            .status = 500,
            .type = "server_error",
            .message = "out of memory",
        },
        error.ToolsUnsupported => "a past tool call does not apply to this model, because its " ++
            "chat template has no tool syntax",
        error.NoFirstMessage => "this chat template writes the tools into the first user " ++
            "message, so a request with tools needs a message after the system message",
        error.CallNameMismatch => "a past tool call names another function than its message",
        error.BadName => bad_tool_call_message,
        error.BadKey => "a key of the arguments of a past tool call is not a valid name",
        error.BadTool => bad_tools_message,
        error.TooManyTools => bad_tools_message,
        error.TooManyArgs => std.fmt.comptimePrint(
            "a past tool call holds more than {d} arguments",
            .{limits.openai_max_tool_args},
        ),
        error.TooManyCalls => "an assistant message holds more tool calls than this chat " ++
            "template renders",
        error.TooDeep => std.fmt.comptimePrint(
            "a tool value nests deeper than {d} levels",
            .{limits.tool_json_depth_max},
        ),
    };
    std.debug.assert(message.len > 0);
    return .{ .status = 400, .type = "invalid_request_error", .message = message };
}

/// Resolve the tools of a turn against the model. A request with tools on a model with no tool
/// syntax gets a refusal, unless its choice is `none`.
pub fn resolveTools(server_kind: chat.Kind, req: Request) error{ToolsUnsupported}!ToolsMode {
    std.debug.assert(req.tools.len <= limits.openai_max_tools);

    if (req.tool_choice == .none or req.tools.len == 0) return .{ .render = &.{}, .turn = .{} };
    if (chat_format.formatOf(server_kind).tools == .none) return error.ToolsUnsupported;

    const out: ToolsMode = .{
        .render = req.tools,
        .turn = .{ .on = true, .calls_max = if (req.parallel_calls) null else 1 },
    };
    std.debug.assert(out.turn.on);
    std.debug.assert(out.render.len > 0);
    return out;
}

/// Resolve the thinking of a turn against the model. A budget of 0 wins, then an effort, then the
/// switch.
pub fn resolveTurn(
    server_kind: chat.Kind,
    think: ThinkRequest,
    forced_close: bool,
) error{
    ThinkingUnsupported,
    BudgetUnsupported,
    BudgetNoForcedClose,
    EffortUnsupported,
}!TurnMode {
    const budget = think.budget;
    const tagged = chat_format.formatOf(server_kind).hasThink();
    const kind: chat.Kind = if (budget == .off)
        try chat.resolveThinking(server_kind, .off)
    else if (think.effort) |effort| blk: {
        if (effort != .none and !tagged) return error.EffortUnsupported;
        break :blk chat.withEffort(server_kind, effort);
    } else try chat.resolveThinking(server_kind, think.flag);
    const think_budget: ?u32 = switch (budget) {
        .server, .off => null,
        .tokens => |n| blk: {
            if (!tagged) return error.BudgetUnsupported;
            if (!forced_close) return error.BudgetNoForcedClose;
            break :blk n;
        },
    };

    if (budget == .off) std.debug.assert(!chat.canThink(kind));
    if (budget != .off) {
        if (think.effort) |effort| std.debug.assert(chat.canThink(kind) == (effort != .none));
    }
    if (think_budget) |n| std.debug.assert(n >= 1 and n <= limits.max_model_ctx);

    return .{ .kind = kind, .think_budget = think_budget };
}

/// The sampling of one request: each field the request sent, else the field
/// of the default entry. `seed` is the request seed or a fresh draw.
pub fn resolveSampling(
    fields: SamplingFields,
    entry: protocol.Sampling,
    seed: u64,
) protocol.Sampling {
    std.debug.assert(entry.frequency_penalty == 0);

    if (fields.seed) |s| std.debug.assert(s == seed);

    const out: protocol.Sampling = .{
        .temperature = fields.temperature orelse entry.temperature,
        .top_k = fields.top_k orelse entry.top_k,
        .top_p = fields.top_p orelse entry.top_p,
        .seed = seed,
        .presence_penalty = fields.presence_penalty orelse entry.presence_penalty,
        .repetition_penalty = fields.repetition_penalty orelse entry.repetition_penalty,
        .min_p = fields.min_p orelse entry.min_p,
    };
    // The binary wire guards hold, so no request value reaches a sampler assert.
    std.debug.assert(out.temperature >= 0);
    std.debug.assert(out.top_p > 0 and out.top_p <= 1);
    std.debug.assert(out.top_k <= limits.max_top_k);
    std.debug.assert(out.min_p >= 0 and out.min_p <= 1);
    std.debug.assert(
        out.repetition_penalty > 0 and out.repetition_penalty <= limits.max_repetition_penalty,
    );
    std.debug.assert(out.frequency_penalty == 0);
    return out;
}

/// Parse and validate `body` into a `Request`. `default_max_tokens` covers a request that omits
/// a budget. `max_seq` is the session's hard ceiling.
pub fn parseChatRequest(
    arena: Allocator,
    body: []const u8,
    default_max_tokens: u32,
    max_seq: u32,
    diag: *Diag,
) ReqError!Request {
    return parseChatRequestWith(&unknown_fields, arena, body, default_max_tokens, max_seq, diag);
}

/// Length of the longest prefix of `bytes` that ends on a UTF-8 codepoint boundary.
pub fn completeUtf8Len(bytes: []const u8) usize {
    if (bytes.len == 0) return 0;

    const max_back = @min(bytes.len, 4);
    var back: usize = 1;
    while (back <= max_back) : (back += 1) {
        const b = bytes[bytes.len - back];
        if (b & 0xC0 == 0x80) continue; // a continuation byte, so keep walking left

        const seq_len = std.unicode.utf8ByteSequenceLength(
            b,
        ) catch return bytes.len; // invalid lead -> emit as-is
        return if (back == seq_len) bytes.len else bytes.len - back;
    }

    return bytes.len; // no lead byte in the last 4 (malformed) -> emit as-is
}

// -- helpers ----------------------------------------------------------------

fn reportUnknown(seen: *UnknownFields, name: []const u8) void {
    switch (seen.note(name)) {
        .seen => {},
        .new => log.info(
            "request field \"{f}\" is not supported, so the server ignores it",
            .{unknownName(name)},
        ),
        .full => log.info(
            "the table of ignored request field names is full, " ++
                "so later unknown names are not logged",
            .{},
        ),
    }
}

/// The client chooses the name, so the log prints its capped part with every
/// control byte and quote escaped.
fn unknownName(name: []const u8) std.fmt.Alt([]const u8, std.zig.stringEscape) {
    return std.zig.fmtString(UnknownFields.capped(name));
}

fn parseChatRequestWith(
    seen: *UnknownFields,
    arena: Allocator,
    body: []const u8,
    default_max_tokens: u32,
    max_seq: u32,
    diag: *Diag,
) ReqError!Request {
    diag.* = .{};

    const tree = try parseTree(arena, body);
    const req = try parseTyped(arena, tree, diag);
    reportUnknownKeys(seen, tree.object);

    // Check the messages and `n`.
    if (req.messages.len == 0) return error.NoMessages;
    if (req.messages.len > limits.openai_max_messages) return error.TooManyMessages;

    if (req.n) |n| {
        if (n > 1) return error.NTooLarge;
    }

    const msgs = try messagesOf(arena, req.messages, diag);
    const stop = try parseStop(arena, req.stop);
    const tools = try parseTools(req.tools);
    const tool_choice = try parseToolChoice(req.tool_choice);

    // Resolve the sampling, the budgets, and the thinking fields.
    const sampling = try parseSampling(req);
    const think = try parseThink(arena, req, diag);

    const want = req.max_completion_tokens orelse req.max_tokens orelse default_max_tokens;
    const max_tokens = if (want == 0) default_max_tokens else @min(want, max_seq);
    std.debug.assert(max_tokens >= 1);

    const stream_options = req.stream_options orelse types.StreamOptions{};
    return .{
        .model = req.model,
        .messages = msgs,
        .sampling = sampling,
        .max_tokens = max_tokens,
        .stream = req.stream,
        .think = think,
        .stop = stop,
        .include_usage = stream_options.include_usage orelse false,
        .tools = tools,
        .tool_choice = tool_choice,
        .parallel_calls = req.parallel_tool_calls orelse true,
    };
}

/// The JSON tree of `body`. A body that is not one JSON object is `error.BadJson`.
fn parseTree(arena: Allocator, body: []const u8) ReqError!std.json.Value {
    const tree = std.json.parseFromSliceLeaky(
        std.json.Value,
        arena,
        body,
        .{},
    ) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.BadJson,
    };
    if (tree != .object) return error.BadJson;

    return tree;
}

/// The request struct of `tree`. A value of the wrong type names its field in `diag`.
fn parseTyped(arena: Allocator, tree: std.json.Value, diag: *Diag) ReqError!types.ChatRequest {
    std.debug.assert(tree == .object);

    return std.json.parseFromValueLeaky(
        types.ChatRequest,
        arena,
        tree,
        json_options,
    ) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => {
            diag.field = try wrongTypedField(arena, tree.object) orelse return error.BadJson;
            return error.BadField;
        },
    };
}

/// Report each unknown field name once.
fn reportUnknownKeys(seen: *UnknownFields, object: std.json.ObjectMap) void {
    for (object.keys()) |key| {
        const known = inline for (@typeInfo(types.ChatRequest).@"struct".fields) |f| {
            if (std.mem.eql(u8, key, f.name)) break true;
        } else false;

        if (!known) {
            reportUnknown(seen, key);
        }
    }
}

fn messagesOf(
    arena: Allocator,
    sent: []const types.ChatMessage,
    diag: *Diag,
) ReqError![]const chat.Message {
    std.debug.assert(sent.len >= 1);
    std.debug.assert(sent.len <= limits.openai_max_messages);

    const msgs = try arena.alloc(chat.Message, sent.len);
    for (sent, msgs) |src, *dst| {
        const role = try parseRole(src.role);
        // Only an assistant message renders a past reasoning and past calls.
        const reasoning = src.reasoning_content orelse src.reasoning;
        const calls = src.tool_calls orelse &.{};
        if (calls.len > 0 and role != .assistant) return error.BadToolCall;
        dst.* = .{
            .role = role,
            .content = try messageText(arena, role, src.content, diag),
            .reasoning = if (role == .assistant) reasoning else null,
            .tool_calls = try pastCalls(arena, calls),
            .tool_call_id = if (role == .tool) src.tool_call_id else null,
            .name = if (role == .tool) src.name else null,
        };
    }

    return msgs;
}

/// The past calls of an assistant message, each with its arguments parsed to an object.
fn pastCalls(arena: Allocator, sent: []const types.ReqToolCall) ReqError![]const chat.PastCall {
    if (sent.len > limits.openai_max_tool_calls) return error.TooManyToolCalls;

    const calls = try arena.alloc(chat.PastCall, sent.len);
    for (sent, calls) |src, *dst| {
        if (src.type) |kind| {
            if (!std.mem.eql(u8, kind, "function")) return error.BadToolCall;
        }
        if (!tool_form.nameValid(src.function.name)) return error.BadToolCall;

        const arguments = std.json.parseFromSliceLeaky(
            std.json.Value,
            arena,
            src.function.arguments,
            .{},
        ) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return error.BadToolCall,
        };
        if (arguments != .object) return error.BadToolCall;
        dst.* = .{
            .id = src.id,
            .call = .{ .name = src.function.name, .arguments = arguments.object },
        };
    }

    return calls;
}

/// The tool values of `value`: none for null, else an array of function values with valid names.
fn parseTools(value: std.json.Value) ReqError![]const std.json.Value {
    const tools = switch (value) {
        .null => return &.{},
        .array => |a| a.items,
        else => return error.BadTools,
    };
    if (tools.len > limits.openai_max_tools) return error.TooManyTools;

    for (tools) |tool| {
        if (!toolValid(tool)) return error.BadTools;
    }
    return tools;
}

/// True for a tool of the OpenAI form: a `function` value whose `function` names a valid tool.
fn toolValid(tool: std.json.Value) bool {
    if (tool != .object) return false;
    const kind = tool.object.get("type") orelse return false;
    if (kind != .string or !std.mem.eql(u8, kind.string, "function")) return false;

    const function = tool.object.get("function") orelse return false;
    if (function != .object) return false;
    const name = function.object.get("name") orelse return false;
    return name == .string and tool_form.nameValid(name.string);
}

fn parseToolChoice(value: std.json.Value) ReqError!ToolChoice {
    const word = switch (value) {
        .null => return .auto,
        .string => |s| s,
        // A named function is an object.
        .object => return error.ToolChoiceUnsupported,
        else => return error.BadToolChoice,
    };
    if (std.mem.eql(u8, word, "required")) return error.ToolChoiceUnsupported;
    return std.meta.stringToEnum(ToolChoice, word) orelse error.BadToolChoice;
}

const json_options: std.json.ParseOptions = .{ .ignore_unknown_fields = true };

/// The first known field whose value does not parse as its own type, or null
/// when each one parses. The whole-request parse fails without a field name,
/// so this probe parses each known field alone to find the one to name.
fn wrongTypedField(arena: Allocator, object: std.json.ObjectMap) error{OutOfMemory}!?ChatField {
    inline for (@typeInfo(types.ChatRequest).@"struct".fields) |f| {
        if (object.get(f.name)) |value| {
            _ = std.json.parseFromValueLeaky(
                f.type,
                arena,
                value,
                json_options,
            ) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => return @field(ChatField, f.name),
            };
        }
    }

    return null;
}

/// Check each sampling guard.
fn parseSampling(req: types.ChatRequest) ReqError!SamplingFields {
    var out: SamplingFields = .{ .seed = req.seed };
    if (req.temperature) |t| {
        if (!(std.math.isFinite(t) and t >= 0)) return error.BadTemperature;
        out.temperature = t;
    }

    if (req.top_p) |p| {
        if (!(p > 0 and p <= 1)) return error.BadTopP;
        out.top_p = p;
    }

    if (req.top_k) |k| {
        // -1 is the vLLM value for no top_k cut, the same as 0 here.
        if (!(k >= -1 and k <= limits.max_top_k)) return error.BadTopK;
        out.top_k = if (k == -1) 0 else @intCast(k);
    }

    if (req.min_p) |m| {
        if (!(m >= 0 and m <= 1)) return error.BadMinP;
        out.min_p = m;
    }

    if (req.presence_penalty) |pp| {
        if (!(@abs(pp) <= limits.max_presence_penalty)) return error.BadPresencePenalty;
        out.presence_penalty = pp;
    }

    if (req.repetition_penalty) |r| {
        if (!(r > 0 and r <= limits.max_repetition_penalty)) return error.BadRepetitionPenalty;
        out.repetition_penalty = r;
    }

    // The engine has no frequency penalty, so the refusal says the server did not apply it.
    if (req.frequency_penalty) |f| {
        if (f != 0) return error.FrequencyUnsupported;
    }

    return out;
}

fn parseThinkBudget(raw: ?i64) ReqError!ThinkBudget {
    const n = raw orelse return .server;
    if (n == -1) return .server;
    if (n == 0) return .off;
    if (!(n >= 1 and n <= limits.max_model_ctx)) return error.BadThinkingBudget;

    return .{ .tokens = @intCast(n) };
}

/// `reasoning.max_tokens` is a count, so it has no form for the server value.
fn parseReasoningMaxTokens(n: i64) ReqError!ThinkBudget {
    if (!(n >= 0 and n <= limits.max_model_ctx)) return error.BadReasoningMaxTokens;
    if (n == 0) return .off;

    return .{ .tokens = @intCast(n) };
}

/// The effort of one effort field. The chat template word `off` is a template switch, so only
/// the template field takes it.
fn parseEffort(raw: []const u8, template_field: bool) ReqError!chat_format.Effort {
    if (template_field and std.mem.eql(u8, raw, "off")) return .none;
    return std.meta.stringToEnum(chat_format.Effort, raw) orelse error.BadEffort;
}

/// The refusal of two thinking fields that disagree. The message names both.
fn conflict(arena: Allocator, diag: *Diag, a: []const u8, b: []const u8) ReqError {
    diag.detail = try std.fmt.allocPrint(
        arena,
        "{s} and {s} disagree. Send one of them, or values that agree",
        .{ a, b },
    );
    return error.ThinkingConflict;
}

/// The thinking fields of a request, each family resolved to one value.
fn parseThink(arena: Allocator, req: types.ChatRequest, diag: *Diag) ReqError!ThinkRequest {
    const kwargs = req.chat_template_kwargs orelse types.ChatTemplateKwargs{};
    const opts = req.reasoning orelse types.ReasoningOptions{};
    var out: ThinkRequest = .{};

    // The budgets. The server value of one field leaves the other to decide.
    out.budget = try parseThinkBudget(req.thinking_token_budget);
    if (opts.max_tokens) |n| {
        const budget = try parseReasoningMaxTokens(n);
        if (out.budget != .server and !std.meta.eql(out.budget, budget)) {
            return conflict(arena, diag, "thinking_token_budget", "reasoning.max_tokens");
        }
        out.budget = budget;
    }

    // The efforts.
    const Source = struct { name: []const u8, raw: ?[]const u8, template_field: bool };
    const sources = [_]Source{
        .{ .name = "reasoning_effort", .raw = req.reasoning_effort, .template_field = false },
        .{ .name = "reasoning.effort", .raw = opts.effort, .template_field = false },
        .{
            .name = "chat_template_kwargs.reasoning_effort",
            .raw = kwargs.reasoning_effort,
            .template_field = true,
        },
    };
    var effort_name: []const u8 = "";
    for (sources) |src| {
        const raw = src.raw orelse continue;
        const effort = try parseEffort(raw, src.template_field);
        if (out.effort) |prev| {
            if (prev != effort) return conflict(arena, diag, effort_name, src.name);
        }
        out.effort = effort;
        effort_name = src.name;
    }

    // The switches, and a switch against the effort.
    var flag_name: []const u8 = "";
    const switches = [_]struct { name: []const u8, value: ?bool }{
        .{ .name = "chat_template_kwargs.enable_thinking", .value = kwargs.enable_thinking },
        .{ .name = "reasoning.enabled", .value = opts.enabled },
    };
    for (switches) |sw| {
        const on = sw.value orelse continue;
        const flag: chat.ThinkingFlag = if (on) .on else .off;
        if (out.flag != .auto and out.flag != flag) {
            return conflict(arena, diag, flag_name, sw.name);
        }
        out.flag = flag;
        flag_name = sw.name;
    }
    if (out.effort) |effort| {
        const effort_on = effort != .none;
        if (out.flag == .on and !effort_on) return conflict(arena, diag, flag_name, effort_name);
        if (out.flag == .off and effort_on) return conflict(arena, diag, flag_name, effort_name);
    }

    // The reasoning text of the reply.
    if (opts.exclude) |exclude| {
        if (req.include_reasoning) |include| {
            if (exclude == include) {
                return conflict(arena, diag, "reasoning.exclude", "include_reasoning");
            }
        }
    }
    out.exclude = opts.exclude orelse !(req.include_reasoning orelse true);

    if (out.flag != .auto) std.debug.assert(flag_name.len > 0);
    if (out.effort != null) std.debug.assert(effort_name.len > 0);
    return out;
}

/// The text of one message `content`: a string, the joined texts of an array of text parts, or
/// the empty text of a null on an assistant message.
fn messageText(
    arena: Allocator,
    role: chat.Role,
    content: std.json.Value,
    diag: *Diag,
) ReqError![]const u8 {
    switch (content) {
        .string => |text| return text,
        .null => if (role == .assistant) return "",
        .array => |parts| {
            if (parts.items.len > limits.openai_max_content_parts) return error.TooManyParts;

            var text: std.ArrayList(u8) = .empty;
            for (parts.items) |part| {
                const fields = switch (part) {
                    .object => |o| o,
                    else => return badMessages(diag),
                };
                const kind = switch (fields.get("type") orelse return badMessages(diag)) {
                    .string => |k| k,
                    else => return badMessages(diag),
                };
                if (!std.mem.eql(u8, kind, "text")) {
                    diag.detail = try std.fmt.allocPrint(
                        arena,
                        "content part type \"{f}\" is not supported, because this model " ++
                            "takes text only",
                        .{unknownName(kind)},
                    );
                    return error.ContentPartUnsupported;
                }

                switch (fields.get("text") orelse return badMessages(diag)) {
                    .string => |t| try text.appendSlice(arena, t),
                    else => return badMessages(diag),
                }
            }

            return text.items;
        },
        else => {},
    }

    return badMessages(diag);
}

fn badMessages(diag: *Diag) ReqError {
    diag.field = .messages;
    return error.BadField;
}

/// The stop strings of `value`: none for null, one for a string, or each string of an array.
fn parseStop(arena: Allocator, value: std.json.Value) ReqError![]const []const u8 {
    const items: []const std.json.Value = switch (value) {
        .null => return &.{},
        .string => (try arena.dupe(std.json.Value, &.{value})),
        .array => |a| a.items,
        else => return error.BadStop,
    };
    if (items.len > limits.openai_max_stops) return error.BadStop;

    const stops = try arena.alloc([]const u8, items.len);
    for (items, stops) |item, *dst| {
        const text = switch (item) {
            .string => |t| t,
            else => return error.BadStop,
        };
        if (text.len == 0 or text.len > limits.openai_max_stop_bytes) return error.BadStop;
        dst.* = text;
    }

    return stops;
}

fn parseRole(s: []const u8) ReqError!chat.Role {
    if (std.mem.eql(u8, s, "developer")) return .system;
    return std.meta.stringToEnum(chat.Role, s) orelse error.BadRole;
}

// -- tests ------------------------------------------------------------------

test {
    _ = stop_matcher;
    _ = reply_fold;
    _ = unknown_field_set;
}

const ParseWant = struct {
    err: ?ReqError = null,
    /// The field that a `BadField` refusal names.
    field: ?ChatField = null,
    model: ?[]const u8 = null,
    messages: ?usize = null,
    first_role: ?chat.Role = null,
    first_content: ?[]const u8 = null,
    stream: ?bool = null,
    max_tokens: ?u32 = null,
    sampling: ?SamplingFields = null,
    think_budget: ?ThinkBudget = null,
    thinking: ?chat.ThinkingFlag = null,
    effort: ?chat_format.Effort = null,
    exclude: ?bool = null,
    include_usage: ?bool = null,
    stops: ?usize = null,
};

const ParseCase = struct {
    body: []const u8,
    default_max_tokens: u32 = 64,
    window: u32 = 512,
    want: ParseWant = .{},
};

/// A body with one user message and the `extra` fields.
fn withExtra(comptime extra: []const u8) []const u8 {
    return "{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}]" ++ extra ++ "}";
}

/// A case whose body holds `extra`, and whose parse must fail with `err`.
fn refuse(comptime extra: []const u8, err: ReqError) ParseCase {
    return .{ .body = withExtra(extra), .want = .{ .err = err } };
}

/// A case whose body holds `extra`, and whose parse must refuse the type of `field`.
fn refuseType(comptime extra: []const u8, field: ChatField) ParseCase {
    return .{ .body = withExtra(extra), .want = .{ .err = error.BadField, .field = field } };
}

/// A case whose body holds `extra`, and whose think budget must read `budget`.
fn budgetCase(comptime extra: []const u8, budget: ThinkBudget) ParseCase {
    return .{ .body = withExtra(extra), .want = .{ .think_budget = budget } };
}

/// A case whose body holds `extra`, and whose thinking switch must read `flag`.
fn thinkingCase(comptime extra: []const u8, flag: chat.ThinkingFlag) ParseCase {
    return .{ .body = withExtra(extra), .want = .{ .thinking = flag } };
}

/// A request field maps to its value, or its refusal. A field that the
/// case does not name stays unchecked.
fn checkParse(c: ParseCase) !void {
    // Parse the body.
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();

    var diag: Diag = .{};
    const got = parseChatRequest(
        arena_state.allocator(),
        c.body,
        c.default_max_tokens,
        c.window,
        &diag,
    );

    // Check the error, or each field that the case names.
    try std.testing.expectEqual(c.want.field, diag.field);
    if (c.want.err) |err| return std.testing.expectError(err, got);

    const r = try got;
    const w = c.want;
    if (w.model) |v| {
        try std.testing.expectEqualStrings(v, r.model);
    }

    if (w.messages) |v| {
        try std.testing.expectEqual(v, r.messages.len);
    }

    if (w.first_role) |v| {
        try std.testing.expectEqual(v, r.messages[0].role);
    }

    if (w.first_content) |v| {
        try std.testing.expectEqualStrings(v, r.messages[0].content);
    }

    if (w.stream) |v| {
        try std.testing.expectEqual(v, r.stream);
    }

    if (w.max_tokens) |v| {
        try std.testing.expectEqual(v, r.max_tokens);
    }

    if (w.sampling) |v| {
        try std.testing.expectEqual(v, r.sampling);
    }

    if (w.think_budget) |v| {
        try std.testing.expectEqual(v, r.think.budget);
    }

    if (w.thinking) |v| {
        try std.testing.expectEqual(v, r.think.flag);
    }

    if (w.effort) |v| {
        try std.testing.expectEqual(@as(?chat_format.Effort, v), r.think.effort);
    }

    if (w.exclude) |v| {
        try std.testing.expectEqual(v, r.think.exclude);
    }

    if (w.include_usage) |v| {
        try std.testing.expectEqual(v, r.include_usage);
    }

    if (w.stops) |v| {
        try std.testing.expectEqual(v, r.stop.len);
    }
}

fn budgetField(comptime n: u32) []const u8 {
    return std.fmt.comptimePrint(",\"thinking_token_budget\":{d}", .{n});
}

test "parseChatRequest: unknown fields parse and each name is recorded once" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();

    var seen: UnknownFields = .{};
    const body = withExtra(",\"logprobs\":true,\"logit_bias\":{}");
    for (0..2) |_| {
        var diag: Diag = .{};
        const req = try parseChatRequestWith(&seen, arena_state.allocator(), body, 64, 512, &diag);
        try std.testing.expectEqual(@as(usize, 1), req.messages.len);
    }

    try std.testing.expectEqual(@as(u32, 2), seen.count);
    try std.testing.expectEqual(UnknownFields.Verdict.seen, seen.note("logprobs"));
    try std.testing.expectEqual(UnknownFields.Verdict.seen, seen.note("logit_bias"));
    try std.testing.expectEqual(@as(u32, 2), seen.count);
}

test "unknownName: the log prints the capped name with no raw control byte" {
    var long: [3 * UnknownFields.name_cap]u8 = undefined;
    for (&long, 0..) |*b, i| {
        b.* = @intCast(i % 256);
    }

    const names = [_][]const u8{ "tools", "a\"b\\c", "line\nbreak\x1b[31m", "\xff\x00", &long };
    var buf: [4 * UnknownFields.name_cap]u8 = undefined;
    for (names) |name| {
        const shown = try std.fmt.bufPrint(&buf, "{f}", .{unknownName(name)});
        for (shown) |b| {
            try std.testing.expect(b >= 0x20 and b < 0x7f);
        }

        try std.testing.expect(shown.len <= 4 * UnknownFields.name_cap);
    }

    try std.testing.expectEqualStrings(
        "tools",
        try std.fmt.bufPrint(&buf, "{f}", .{unknownName("tools")}),
    );
    try std.testing.expectEqualStrings(
        "line\\nbreak\\x1b[31m",
        try std.fmt.bufPrint(&buf, "{f}", .{unknownName("line\nbreak\x1b[31m")}),
    );
}

test "parseChatRequest: each field maps to its value, and a value past its edge is refused" {
    const kwargs_think = ",\"chat_template_kwargs\":{\"enable_thinking\":";
    const body_full =
        \\{"model":"m","messages":[{"role":"user","content":"hi"}],
        \\"frequency_penalty":0,"tools":[],"stop":["x"]}
    ;
    const body_two_messages =
        \\{"messages":[{"role":"system","content":"s"},{"role":"user","content":"u"}],
        \\"stream":true,"temperature":0.7,"max_tokens":99999}
    ;
    const body_no_role =
        \\{"messages":[{"content":"x"}]}
    ;
    const body_text_messages =
        \\{"messages":"hi"}
    ;
    const cases = [_]ParseCase{
        // Shape of the body.
        .{
            .body = body_full,
            .default_max_tokens = 128,
            .want = .{
                .model = "m",
                .messages = 1,
                .first_role = .user,
                .first_content = "hi",
                .sampling = .{},
                .think_budget = .server,
                .max_tokens = 128,
                .stream = false,
            },
        },
        .{
            .body = body_two_messages,
            .default_max_tokens = 128,
            .want = .{
                .messages = 2,
                .stream = true,
                .sampling = .{ .temperature = 0.7 },
                .max_tokens = 512,
            },
        },
        .{ .body = "{not json", .want = .{ .err = error.BadJson } },
        .{ .body = "{\"messages\":[]}", .want = .{ .err = error.NoMessages } },
        refuse(",\"n\":2", error.NTooLarge),
        // Sampling fields: the edges, and the first value past each.
        .{ .body = withExtra(",\"temperature\":0") },
        refuse(",\"temperature\":-1", error.BadTemperature),
        .{ .body = withExtra(",\"top_p\":1") },
        refuse(",\"top_p\":0", error.BadTopP),
        refuse(",\"top_p\":1.01", error.BadTopP),
        .{ .body = withExtra(",\"top_k\":0"), .want = .{ .sampling = .{ .top_k = 0 } } },
        .{ .body = withExtra(",\"top_k\":256") },
        refuse(",\"top_k\":257", error.BadTopK),
        .{ .body = withExtra(",\"top_k\":-1"), .want = .{ .sampling = .{ .top_k = 0 } } },
        refuse(",\"top_k\":-2", error.BadTopK),
        .{ .body = withExtra(",\"min_p\":0") },
        .{ .body = withExtra(",\"min_p\":1") },
        refuse(",\"min_p\":-0.01", error.BadMinP),
        refuse(",\"min_p\":1.5", error.BadMinP),
        .{ .body = withExtra(",\"presence_penalty\":-2") },
        .{ .body = withExtra(",\"presence_penalty\":2") },
        refuse(",\"presence_penalty\":2.5", error.BadPresencePenalty),
        refuse(",\"presence_penalty\":-3", error.BadPresencePenalty),
        .{ .body = withExtra(",\"repetition_penalty\":2") },
        .{ .body = withExtra(",\"repetition_penalty\":0.01") },
        refuse(",\"repetition_penalty\":0", error.BadRepetitionPenalty),
        refuse(",\"repetition_penalty\":2.5", error.BadRepetitionPenalty),
        refuse(",\"repetition_penalty\":-1", error.BadRepetitionPenalty),
        .{ .body = withExtra(",\"frequency_penalty\":0") },
        refuse(",\"frequency_penalty\":0.5", error.FrequencyUnsupported),
        refuse(",\"frequency_penalty\":-2", error.FrequencyUnsupported),
        refuse(",\"frequency_penalty\":7", error.FrequencyUnsupported),
        .{
            .body = withExtra(",\"temperature\":0.5,\"top_k\":40,\"top_p\":0.9,\"min_p\":0.05," ++
                "\"presence_penalty\":1.5,\"repetition_penalty\":1.1,\"seed\":7," ++
                "\"frequency_penalty\":0"),
            .want = .{ .sampling = .{
                .temperature = 0.5,
                .top_k = 40,
                .top_p = 0.9,
                .min_p = 0.05,
                .presence_penalty = 1.5,
                .repetition_penalty = 1.1,
                .seed = 7,
            } },
        },
        // The think budget: -1 and absent are the server value, 0 is off, N is N.
        budgetCase("", .server),
        budgetCase(",\"thinking_token_budget\":null", .server),
        budgetCase(",\"thinking_token_budget\":-1", .server),
        budgetCase(",\"thinking_token_budget\":0", .off),
        budgetCase(",\"thinking_token_budget\":64", .{ .tokens = 64 }),
        refuse(",\"thinking_token_budget\":-2", error.BadThinkingBudget),
        budgetCase(budgetField(limits.max_model_ctx), .{ .tokens = limits.max_model_ctx }),
        refuse(budgetField(limits.max_model_ctx + 1), error.BadThinkingBudget),
        // The budget lives at the top level only. The template switches carry no budget.
        budgetCase(",\"chat_template_kwargs\":{\"thinking_token_budget\":0}", .server),
        // The thinking switch.
        thinkingCase("", .auto),
        thinkingCase(",\"chat_template_kwargs\":null", .auto),
        thinkingCase(",\"chat_template_kwargs\":{}", .auto),
        thinkingCase(kwargs_think ++ "null}", .auto),
        thinkingCase(kwargs_think ++ "true}", .on),
        thinkingCase(kwargs_think ++ "false,\"other\":1}", .off),
        // A known field with a value of the wrong type is refused by name.
        refuseType(kwargs_think ++ "\"yes\"}", .chat_template_kwargs),
        refuseType(",\"temperature\":\"hot\"", .temperature),
        refuseType(",\"max_tokens\":4294967296", .max_tokens),
        refuseType(",\"stream\":null", .stream),
        .{ .body = body_no_role, .want = .{ .err = error.BadField, .field = .messages } },
        .{ .body = body_text_messages, .want = .{ .err = error.BadField, .field = .messages } },
        .{ .body = "[1]", .want = .{ .err = error.BadJson } },
    };
    for (cases, 0..) |c, i| {
        errdefer std.debug.print("parse case {d}: {s}\n", .{ i, c.body });

        try checkParse(c);
    }
}

test "reqErrorToHttp: every field refusal is a 400 that names the field and its range" {
    const Case = struct { e: ReqError, want: []const u8 };
    const want_no_forced_close = "thinking_token_budget above 0 does not apply to this model, " ++
        "because the server has no forced close for its think block";
    const want_no_thinking_mode = "thinking_token_budget above 0 does not apply to this model, " ++
        "because its chat template has no thinking mode";
    const want_repetition = "repetition_penalty must be more than 0 and at most 2";
    const want_frequency = "frequency_penalty is not supported. The only accepted value is 0";
    const want_budget_range = "thinking_token_budget must be -1, 0, or a count from 1 to 262144";
    const cases = [_]Case{
        .{ .e = error.BadTemperature, .want = "temperature must be a finite number of 0 or more" },
        .{ .e = error.BadTopP, .want = "top_p must be more than 0 and at most 1" },
        .{ .e = error.BadTopK, .want = "top_k must be -1 or in the range 0 to 256" },
        .{ .e = error.BudgetNoForcedClose, .want = want_no_forced_close },
        .{ .e = error.BadMinP, .want = "min_p must be in the range 0 to 1" },
        .{ .e = error.BadPresencePenalty, .want = "presence_penalty must be in the range -2 to 2" },
        .{ .e = error.BadRepetitionPenalty, .want = want_repetition },
        .{ .e = error.FrequencyUnsupported, .want = want_frequency },
        .{ .e = error.BadThinkingBudget, .want = want_budget_range },
        .{ .e = error.BudgetUnsupported, .want = want_no_thinking_mode },
    };
    const bad_top_k = reqErrorToHttp(error.BadField, .{ .field = .top_k });
    try std.testing.expectEqual(@as(u16, 400), bad_top_k.status);
    try std.testing.expectEqualStrings(
        "'top_k' has a value of the wrong JSON type",
        bad_top_k.message,
    );
    for (cases) |c| {
        const h = reqErrorToHttp(c.e, .{});
        try std.testing.expectEqual(@as(u16, 400), h.status);
        try std.testing.expectEqualStrings("invalid_request_error", h.type);
        try std.testing.expectEqualStrings(c.want, h.message);
    }
}

const test_card_think: protocol.Sampling = .{
    .temperature = 0.6,
    .top_k = 20,
    .top_p = 0.95,
    .seed = 0,
    .presence_penalty = 1.5,
};
const test_card_plain: protocol.Sampling = .{
    .temperature = 0.7,
    .top_k = 20,
    .top_p = 0.8,
    .seed = 0,
    .min_p = 0.05,
    .repetition_penalty = 1.1,
};

test "resolveSampling: an omitted field takes the entry of the resolved mode, a sent field wins" {
    const entries: DefaultEntries = .init(.model, test_card_think, test_card_plain);
    const think = resolveSampling(.{}, entries.entry(true), 9);
    try std.testing.expectEqual(
        protocol.Sampling{
            .temperature = 0.6,
            .top_k = 20,
            .top_p = 0.95,
            .seed = 9,
            .presence_penalty = 1.5,
        },
        think,
    );
    const plain = resolveSampling(.{}, entries.entry(false), 9);
    try std.testing.expectEqual(
        protocol.Sampling{
            .temperature = 0.7,
            .top_k = 20,
            .top_p = 0.8,
            .seed = 9,
            .min_p = 0.05,
            .repetition_penalty = 1.1,
        },
        plain,
    );

    // Each sent field beats its card field, and only that field moves.
    const sent: SamplingFields = .{
        .temperature = 0,
        .top_k = 0,
        .top_p = 1,
        .min_p = 0,
        .presence_penalty = 0,
        .repetition_penalty = 1,
        .seed = 5,
    };
    try std.testing.expectEqual(
        protocol.Sampling{ .temperature = 0, .top_k = 0, .top_p = 1, .seed = 5 },
        resolveSampling(sent, entries.entry(true), 5),
    );
    const one = resolveSampling(.{ .min_p = 0.2 }, entries.entry(true), 3);
    try std.testing.expectEqual(@as(f32, 0.2), one.min_p);
    try std.testing.expectEqual(@as(f32, 0.6), one.temperature);
    try std.testing.expectEqual(@as(f32, 1.5), one.presence_penalty);
}

test "resolveSampling: greedy defaults keep every omitted field at the greedy identity" {
    const entries: DefaultEntries = .init(.greedy, test_card_think, test_card_plain);
    for ([_]bool{ true, false }) |open| {
        const s = resolveSampling(.{}, entries.entry(open), 11);
        try std.testing.expectEqual(
            protocol.Sampling{ .temperature = 0, .top_k = 0, .top_p = 1, .seed = 11 },
            s,
        );
    }

    // A model with no card has the greedy entries under `model` too.
    const no_card: DefaultEntries = .init(
        .model,
        protocol.Sampling.greedy,
        protocol.Sampling.greedy,
    );
    try std.testing.expectEqual(DefaultEntries.greedy, no_card);
    // A sent field still wins under the greedy defaults.
    try std.testing.expectEqual(
        @as(f32, 0.9),
        resolveSampling(.{ .temperature = 0.9 }, entries.entry(false), 1).temperature,
    );
    try std.testing.expectEqual(SamplingDefaults.greedy, SamplingDefaults.parse("greedy").?);
    try std.testing.expectEqual(SamplingDefaults.model, SamplingDefaults.parse("model").?);
    try std.testing.expect(SamplingDefaults.parse("card") == null);
}

test "resolveTurn: the budget picks the mode, and a tagless model accepts only the closed modes" {
    const qwen_on: chat.Kind = .{ .chatml_qwen = .high };
    const qwen_off: chat.Kind = .{ .chatml_qwen = .none };

    // Budget 0 closes the block even against enable_thinking true and an effort.
    for ([_]chat.ThinkingFlag{ .auto, .on, .off }) |flag| {
        const t = try resolveTurn(qwen_on, .{ .flag = flag, .budget = .off }, true);
        try std.testing.expect(!chat.thinkOpen(t.kind));
        try std.testing.expectEqual(@as(?u32, null), t.think_budget);
    }
    const high_off = try resolveTurn(qwen_off, .{ .effort = .high, .budget = .off }, true);
    try std.testing.expect(!chat.canThink(high_off.kind));

    const server = try resolveTurn(qwen_on, .{}, true);
    try std.testing.expect(chat.thinkOpen(server.kind));
    try std.testing.expectEqual(@as(?u32, null), server.think_budget);
    const capped = try resolveTurn(qwen_off, .{ .flag = .on, .budget = .{ .tokens = 64 } }, true);
    try std.testing.expect(chat.thinkOpen(capped.kind));
    try std.testing.expectEqual(@as(?u32, 64), capped.think_budget);
    // A budget does not open the block. It caps a block that the mode opens.
    const closed = try resolveTurn(qwen_off, .{ .budget = .{ .tokens = 64 } }, true);
    try std.testing.expect(!chat.thinkOpen(closed.kind));

    const smol: chat.Kind = .chatml_smollm2;
    try std.testing.expectError(
        error.BudgetUnsupported,
        resolveTurn(smol, .{ .budget = .{ .tokens = 1 } }, true),
    );
    try std.testing.expectError(
        error.ThinkingUnsupported,
        resolveTurn(smol, .{ .flag = .on }, true),
    );
    try std.testing.expectError(
        error.EffortUnsupported,
        resolveTurn(smol, .{ .effort = .low }, true),
    );
    for ([_]ThinkBudget{ .server, .off }) |b| {
        const t = try resolveTurn(smol, .{ .budget = b }, true);
        try std.testing.expectEqual(smol, t.kind);
        try std.testing.expectEqual(@as(?u32, null), t.think_budget);
    }
    // The effort none is a closed mode, so a tagless model takes it.
    try std.testing.expectEqual(smol, (try resolveTurn(smol, .{ .effort = .none }, true)).kind);

    // Budget 0 turns enable_thinking true into off, so it passes on a tagless model.
    _ = try resolveTurn(smol, .{ .flag = .on, .budget = .off }, true);
    // A tagged model with no forced close refuses a budget above 0 and keeps the rest.
    try std.testing.expectError(
        error.BudgetNoForcedClose,
        resolveTurn(qwen_on, .{ .budget = .{ .tokens = 8 } }, false),
    );
    for ([_]ThinkBudget{ .server, .off }) |b| {
        _ = try resolveTurn(qwen_on, .{ .budget = b }, false);
    }
}

test "resolveTurn: an effort takes the line of the family, and the switch keeps the server mode" {
    const Case = struct {
        server: chat.Kind,
        think: ThinkRequest,
        want: chat.Kind,
    };
    const cases = [_]Case{
        // Qwen4: medium maps to the line high, and each word sets the effort of the render.
        .{ .server = .{ .chatml_qwen4 = .high }, .think = .{ .effort = .medium }, .want = .{
            .chatml_qwen4 = .medium,
        } },
        .{ .server = .{ .chatml_qwen4 = .high }, .think = .{ .effort = .none }, .want = .{
            .chatml_qwen4 = .none,
        } },
        .{ .server = .{ .chatml_qwen4 = .none }, .think = .{ .effort = .xhigh }, .want = .{
            .chatml_qwen4 = .xhigh,
        } },
        // The switch on keeps a server effort that thinks, else takes the template default.
        .{ .server = .{ .chatml_qwen4 = .low }, .think = .{ .flag = .on }, .want = .{
            .chatml_qwen4 = .low,
        } },
        .{ .server = .{ .chatml_qwen4 = .none }, .think = .{ .flag = .on }, .want = .{
            .chatml_qwen4 = .high,
        } },
        .{ .server = .{ .chatml_bonsai = .none }, .think = .{ .flag = .on }, .want = .{
            .chatml_bonsai = .medium,
        } },
        // A switch that agrees with the effort leaves the effort to decide.
        .{
            .server = .{ .chatml_qwen = .none },
            .think = .{ .flag = .on, .effort = .low },
            .want = .{ .chatml_qwen = .low },
        },
        // The model form: the effort sets the number line, and none closes every block.
        .{ .server = .{ .inkling = .high }, .think = .{ .effort = .minimal }, .want = .{
            .inkling = .minimal,
        } },
        .{ .server = .{ .inkling = .high }, .think = .{ .flag = .off }, .want = .{
            .inkling = .none,
        } },
        .{ .server = .llama3, .think = .{ .effort = .none }, .want = .llama3 },
    };
    for (cases, 0..) |c, i| {
        errdefer std.debug.print("effort case {d}\n", .{i});
        const got = try resolveTurn(c.server, c.think, true);
        try std.testing.expectEqual(c.want, got.kind);
        try std.testing.expectEqual(@as(?u32, null), got.think_budget);
    }

    try std.testing.expectEqualStrings(
        "high",
        chat_format.qwen4.efforts.get(chat.effortOf(cases[0].want).?).text.?,
    );
    try std.testing.expectError(
        error.EffortUnsupported,
        resolveTurn(.llama3, .{ .effort = .max }, true),
    );
}

test "parseChatRequest: the thinking fields resolve to one value per family or name a conflict" {
    const Case = struct { extra: []const u8, want: ParseWant };
    const kw = ",\"chat_template_kwargs\":";
    const cases = [_]Case{
        // The three effort fields, and the template word off in the template field alone.
        .{ .extra = ",\"reasoning_effort\":\"low\"", .want = .{ .effort = .low } },
        .{ .extra = ",\"reasoning\":{\"effort\":\"max\"}", .want = .{ .effort = .max } },
        .{ .extra = kw ++ "{\"reasoning_effort\":\"off\"}", .want = .{ .effort = .none } },
        .{ .extra = kw ++ "{\"reasoning_effort\":\"xhigh\"}", .want = .{ .effort = .xhigh } },
        .{
            .extra = ",\"reasoning_effort\":\"none\"" ++ kw ++ "{\"reasoning_effort\":\"off\"}",
            .want = .{ .effort = .none },
        },
        .{ .extra = ",\"reasoning_effort\":\"off\"", .want = .{ .err = error.BadEffort } },
        .{ .extra = ",\"reasoning\":{\"effort\":\"High\"}", .want = .{ .err = error.BadEffort } },
        .{
            .extra = ",\"reasoning_effort\":\"low\",\"reasoning\":{\"effort\":\"high\"}",
            .want = .{ .err = error.ThinkingConflict },
        },
        // The switches, alone, together, and against an effort.
        .{ .extra = ",\"reasoning\":{\"enabled\":false}", .want = .{ .thinking = .off } },
        .{
            .extra = ",\"reasoning\":{\"enabled\":true}" ++ kw ++ "{\"enable_thinking\":true}",
            .want = .{ .thinking = .on },
        },
        .{
            .extra = ",\"reasoning\":{\"enabled\":true}" ++ kw ++ "{\"enable_thinking\":false}",
            .want = .{ .err = error.ThinkingConflict },
        },
        .{
            .extra = ",\"reasoning_effort\":\"none\"" ++ kw ++ "{\"enable_thinking\":true}",
            .want = .{ .err = error.ThinkingConflict },
        },
        .{
            .extra = ",\"reasoning_effort\":\"low\"" ++ kw ++ "{\"enable_thinking\":false}",
            .want = .{ .err = error.ThinkingConflict },
        },
        .{
            .extra = ",\"reasoning\":{\"effort\":\"low\",\"enabled\":true}",
            .want = .{ .thinking = .on, .effort = .low },
        },
        // The budgets: reasoning.max_tokens is a count, and two budgets must agree.
        .{ .extra = ",\"reasoning\":{\"max_tokens\":0}", .want = .{ .think_budget = .off } },
        .{
            .extra = ",\"reasoning\":{\"max_tokens\":32}",
            .want = .{ .think_budget = .{ .tokens = 32 } },
        },
        .{
            .extra = ",\"reasoning\":{\"max_tokens\":-1}",
            .want = .{ .err = error.BadReasoningMaxTokens },
        },
        .{
            .extra = ",\"thinking_token_budget\":-1,\"reasoning\":{\"max_tokens\":8}",
            .want = .{ .think_budget = .{ .tokens = 8 } },
        },
        .{
            .extra = ",\"thinking_token_budget\":8,\"reasoning\":{\"max_tokens\":8}",
            .want = .{ .think_budget = .{ .tokens = 8 } },
        },
        .{
            .extra = ",\"thinking_token_budget\":0,\"reasoning\":{\"max_tokens\":8}",
            .want = .{ .err = error.ThinkingConflict },
        },
        // The reasoning text of the reply, and the usage chunk of a stream.
        .{ .extra = "", .want = .{ .exclude = false, .include_usage = false } },
        .{ .extra = ",\"include_reasoning\":false", .want = .{ .exclude = true } },
        .{ .extra = ",\"reasoning\":{\"exclude\":true}", .want = .{ .exclude = true } },
        .{
            .extra = ",\"reasoning\":{\"exclude\":true},\"include_reasoning\":true",
            .want = .{ .err = error.ThinkingConflict },
        },
        .{
            .extra = ",\"stream_options\":{\"include_usage\":true}",
            .want = .{ .include_usage = true },
        },
        .{ .extra = ",\"stream_options\":{}", .want = .{ .include_usage = false } },
    };
    inline for (cases, 0..) |c, i| {
        errdefer std.debug.print("thinking case {d}: {s}\n", .{ i, c.extra });
        try checkParse(.{ .body = withExtra(c.extra), .want = c.want });
    }
}

test "parseChatRequest: developer is system, and an assistant message keeps its past reasoning" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();

    const body =
        \\{"messages":[{"role":"developer","content":"d","reasoning_content":"x"},
        \\{"role":"user","content":"u"},
        \\{"role":"assistant","content":"a","reasoning_content":"r1","reasoning":"r2"},
        \\{"role":"assistant","content":"b","reasoning":"r3"},
        \\{"role":"assistant","content":"c"}]}
    ;
    var diag: Diag = .{};
    const r = try parseChatRequest(arena_state.allocator(), body, 8, 64, &diag);
    try std.testing.expectEqual(chat.Role.system, r.messages[0].role);
    try std.testing.expectEqual(@as(?[]const u8, null), r.messages[0].reasoning);
    try std.testing.expectEqualStrings("r1", r.messages[2].reasoning.?);
    try std.testing.expectEqualStrings("r3", r.messages[3].reasoning.?);
    // A message with no reasoning field keeps null, which the Qwen3.5 render reads apart from "".
    try std.testing.expectEqual(@as(?[]const u8, null), r.messages[4].reasoning);
}

test "parseChatRequest: past calls, tool results, and the tool fields map to their values" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();

    const arena = arena_state.allocator();
    const body =
        \\{"messages":[{"role":"user","content":"u"},
        \\{"role":"assistant","content":null,"tool_calls":[{"id":"c1","type":"function",
        \\"function":{"name":"get_weather","arguments":"{\"city\":\"Paris\"}"}}]},
        \\{"role":"tool","tool_call_id":"c1","name":"get_weather","content":"sunny"}],
        \\"tools":[{"type":"function","function":{"name":"get_weather"}}],
        \\"tool_choice":"none","parallel_tool_calls":false}
    ;
    var diag: Diag = .{};
    const r = try parseChatRequest(arena, body, 8, 64, &diag);
    const call = r.messages[1].tool_calls[0];
    try std.testing.expectEqualStrings("c1", call.id.?);
    try std.testing.expectEqualStrings("get_weather", call.call.name);
    try std.testing.expectEqualStrings("Paris", call.call.arguments.get("city").?.string);
    // A tool message renders as a tool result, never as a user message.
    try std.testing.expectEqual(chat.Role.tool, r.messages[2].role);
    try std.testing.expectEqualStrings("c1", r.messages[2].tool_call_id.?);
    try std.testing.expectEqualStrings("sunny", r.messages[2].content);
    try std.testing.expectEqual(@as(usize, 1), r.tools.len);
    try std.testing.expectEqual(ToolChoice.none, r.tool_choice);
    try std.testing.expect(!r.parallel_calls);

    // Each refusal breaks one tool rule.
    const user = "{\"messages\":[{\"role\":\"user\",\"content\":\"u\"}]";
    const call_head = "{\"messages\":[{\"role\":\"assistant\",\"tool_calls\":[{\"function\":";
    const cases = [_]ParseCase{
        .{ .body = "{\"messages\":[{\"role\":\"function\",\"content\":\"u\"}]}", .want = .{
            .err = error.BadRole,
        } },
        .{ .body = user ++ ",\"tools\":{}}", .want = .{ .err = error.BadTools } },
        .{ .body = user ++ ",\"tools\":[{\"function\":{\"name\":\"f\"}}]}", .want = .{
            .err = error.BadTools,
        } },
        .{
            .body = user ++ ",\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"a b\"}}]}",
            .want = .{ .err = error.BadTools },
        },
        .{ .body = user ++ ",\"tool_choice\":\"required\"}", .want = .{
            .err = error.ToolChoiceUnsupported,
        } },
        .{ .body = user ++ ",\"tool_choice\":{\"type\":\"function\"}}", .want = .{
            .err = error.ToolChoiceUnsupported,
        } },
        .{ .body = user ++ ",\"tool_choice\":\"any\"}", .want = .{ .err = error.BadToolChoice } },
        .{ .body = call_head ++ "{\"name\":\"f\",\"arguments\":\"[1]\"}}]}]}", .want = .{
            .err = error.BadToolCall,
        } },
        .{ .body = call_head ++ "{\"name\":\"f\",\"arguments\":\"{\"}}]}]}", .want = .{
            .err = error.BadToolCall,
        } },
        .{ .body = call_head ++ "{\"name\":\"\",\"arguments\":\"{}\"}}]}]}", .want = .{
            .err = error.BadToolCall,
        } },
        .{
            .body = "{\"messages\":[{\"role\":\"user\",\"content\":\"u\",\"tool_calls\":" ++
                "[{\"function\":{\"name\":\"f\",\"arguments\":\"{}\"}}]}]}",
            .want = .{ .err = error.BadToolCall },
        },
    };
    for (cases) |c| {
        try checkParse(c);
    }
}

test "resolveTools: none turns the calls off, false caps them at one, a toolless model refuses" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();

    const arena = arena_state.allocator();
    const base = "{\"messages\":[{\"role\":\"user\",\"content\":\"u\"}]," ++
        "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"f\"}}]";
    var diag: Diag = .{};
    const auto = try parseChatRequest(arena, base ++ "}", 8, 64, &diag);
    const none = try parseChatRequest(arena, base ++ ",\"tool_choice\":\"none\"}", 8, 64, &diag);
    const one_body = base ++ ",\"parallel_tool_calls\":false}";
    const one = try parseChatRequest(arena, one_body, 8, 64, &diag);
    const qwen: chat.Kind = .{ .chatml_qwen = .high };

    const on = try resolveTools(qwen, auto);
    try std.testing.expect(on.turn.on);
    try std.testing.expectEqual(@as(?u8, null), on.turn.calls_max);
    try std.testing.expectEqual(@as(usize, 1), on.render.len);

    // The choice none renders no tool and opens no call, on every family.
    for ([_]chat.Kind{ qwen, .chatml_smollm2, .llama3 }) |kind| {
        const off = try resolveTools(kind, none);
        try std.testing.expect(!off.turn.on);
        try std.testing.expectEqual(@as(usize, 0), off.render.len);
    }

    const capped = try resolveTools(.llama3, one);
    try std.testing.expectEqual(@as(?u8, 1), capped.turn.calls_max);

    try std.testing.expectError(error.ToolsUnsupported, resolveTools(.chatml_smollm2, auto));
    const refusal = reqErrorToHttp(error.ToolsUnsupported, .{});
    try std.testing.expectEqual(@as(u16, 400), refusal.status);
    try std.testing.expectEqualStrings(tools_unsupported_message, refusal.message);

    // Each refusal of the render is a 400, and only an allocation failure is a 500.
    const render_errors = @typeInfo(chat.RenderError).error_set.?;
    inline for (render_errors) |e| {
        const http = renderErrorToHttp(@field(chat.RenderError, e.name));
        const oom = comptime std.mem.eql(u8, e.name, "OutOfMemory");
        try std.testing.expectEqual(@as(u16, if (oom) 500 else 400), http.status);
    }
}

test "turnRefusal: forbidden is a 400 with the scheduler detail, busy is a 503" {
    const forbidden = turnRefusal(.forbidden, "this model has no think tags");
    try std.testing.expectEqual(@as(u16, 400), forbidden.status);
    try std.testing.expectEqualStrings("invalid_request_error", forbidden.type);
    try std.testing.expectEqualStrings("this model has no think tags", forbidden.message);
    try std.testing.expectEqual(@as(u16, 400), turnRefusal(.forbidden, "").status);

    for ([_]protocol.ErrorCode{ .sessions_exhausted, .session_busy }) |code| {
        try std.testing.expectEqual(@as(u16, 503), turnRefusal(code, "").status);
    }
    for ([_]protocol.ErrorCode{ .internal, .unknown_session, .malformed_frame }) |code| {
        const e = turnRefusal(code, "detail");
        try std.testing.expectEqual(@as(u16, 500), e.status);
        try std.testing.expectEqualStrings("internal error", e.message);
    }
}

test "resolveDefaultMaxTokens: zero is the window, a flag past the window is the window" {
    const window: u32 = 128;
    var flag: u32 = 0;
    while (flag <= 2 * window) : (flag += 1) {
        const resolved = resolveDefaultMaxTokens(flag, window);
        try std.testing.expect(resolved >= 1);
        try std.testing.expect(resolved <= window);
        const want = if (flag == 0 or flag > window) window else flag;
        try std.testing.expectEqual(want, resolved);
    }

    try std.testing.expectEqual(window, resolveDefaultMaxTokens(std.math.maxInt(u32), window));
    try std.testing.expectEqual(@as(u32, 1), resolveDefaultMaxTokens(0, 1));
}

test "parseChatRequest: an omitted budget under the default flag is the whole window" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();

    const arena = arena_state.allocator();

    const window: u32 = 512;
    const default_max_tokens = resolveDefaultMaxTokens(limits.openai_default_max_tokens, window);
    try std.testing.expectEqual(window, default_max_tokens);
    var diag: Diag = .{};
    const r = try parseChatRequest(
        arena,
        "{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}]}",
        default_max_tokens,
        window,
        &diag,
    );
    try std.testing.expectEqual(window, r.max_tokens);
}

test "exceedContextError: the overflow carries both numbers, other errors carry none" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();

    const arena = arena_state.allocator();

    const e = try exceedContextError(arena, 130, 128);
    try std.testing.expectEqual(@as(u16, 400), e.status);
    try std.testing.expectEqualStrings("exceed_context_size_error", e.type);
    try std.testing.expectEqualStrings(
        "the request of 130 tokens exceeds the context of 128 tokens",
        e.message,
    );
    const wire = errorObject(e).@"error";
    try std.testing.expectEqual(@as(?u16, 400), wire.code);
    try std.testing.expectEqual(@as(?u32, 130), wire.n_prompt_tokens);
    try std.testing.expectEqual(@as(?u32, 128), wire.n_ctx);

    const plain = errorObject(reqErrorToHttp(error.BadJson, .{})).@"error";
    try std.testing.expectEqual(@as(?u16, null), plain.code);
    try std.testing.expectEqual(@as(?u32, null), plain.n_prompt_tokens);
    try std.testing.expectEqual(@as(?u32, null), plain.n_ctx);
    try std.testing.expectEqualStrings("malformed JSON body", plain.message);
}

test "completeUtf8Len: holds a split codepoint, passes a whole one" {
    // "a" + the first two bytes of a 3-byte '€' (E2 82 AC): emit "a", hold E2 82.
    const split = [_]u8{ 'a', 0xE2, 0x82 };
    try std.testing.expectEqual(@as(usize, 1), completeUtf8Len(&split));
    // Whole codepoint -> emit all.
    const whole = [_]u8{ 'a', 0xE2, 0x82, 0xAC };
    try std.testing.expectEqual(@as(usize, 4), completeUtf8Len(&whole));
    // Plain ASCII -> emit all.
    try std.testing.expectEqual(@as(usize, 3), completeUtf8Len("abc"));
    try std.testing.expectEqual(@as(usize, 0), completeUtf8Len(""));
}

test "reqErrorToHttp: thinking on a model without a thinking mode is a 400 in one sentence" {
    try std.testing.expectError(
        error.ThinkingUnsupported,
        chat.resolveThinking(.chatml_smollm2, .on),
    );
    const e = reqErrorToHttp(error.ThinkingUnsupported, .{});
    try std.testing.expectEqual(@as(u16, 400), e.status);
    try std.testing.expectEqualStrings("invalid_request_error", e.type);
    try std.testing.expectEqualStrings(
        "enable_thinking true does not apply to this model, " ++
            "because its chat template has no thinking mode",
        e.message,
    );
}

/// The name that the message of each field refusal carries.
fn refusedField(e: ReqError, diag: Diag) []const u8 {
    return switch (e) {
        error.BadJson => "JSON",
        error.BadField => @tagName(diag.field.?),
        error.NoMessages, error.TooManyMessages => "messages",
        error.NTooLarge => "n=1",
        error.BadTemperature => "temperature",
        error.BadTopP => "top_p",
        error.BadTopK => "top_k",
        error.BadMinP => "min_p",
        error.BadPresencePenalty => "presence_penalty",
        error.BadRepetitionPenalty => "repetition_penalty",
        error.FrequencyUnsupported => "frequency_penalty",
        error.BadThinkingBudget,
        error.BudgetUnsupported,
        error.BudgetNoForcedClose,
        => "thinking_token_budget",
        error.ThinkingUnsupported => "enable_thinking",
        error.BadEffort, error.EffortUnsupported => "effort",
        error.BadReasoningMaxTokens => "reasoning.max_tokens",
        error.ThinkingConflict => "disagree",
        error.BadStop => "stop",
        error.TooManyParts, error.ContentPartUnsupported => "content",
        error.BadRole => "role",
        error.BadTools, error.TooManyTools, error.ToolsUnsupported => "tools",
        error.BadToolChoice, error.ToolChoiceUnsupported => "tool_choice",
        error.BadToolCall, error.TooManyToolCalls => "tool call",
        error.OutOfMemory => unreachable,
    };
}

const valid_messages =
    \\[{"role":"system","content":"s"},{"role":"user","content":"u"}]
;

const valid_tools =
    \\[{"type":"function","function":{"name":"f","parameters":{}}}]
;

/// Each field of a chat body with a value that the parse accepts.
const body_fields = [_]struct { name: []const u8, valid: []const u8 }{
    .{ .name = "model", .valid = "\"m\"" },
    .{ .name = "messages", .valid = valid_messages },
    .{ .name = "temperature", .valid = "0.7" },
    .{ .name = "top_p", .valid = "0.9" },
    .{ .name = "top_k", .valid = "40" },
    .{ .name = "min_p", .valid = "0.05" },
    .{ .name = "max_tokens", .valid = "16" },
    .{ .name = "stream", .valid = "true" },
    .{ .name = "seed", .valid = "7" },
    .{ .name = "presence_penalty", .valid = "1.5" },
    .{ .name = "repetition_penalty", .valid = "1.1" },
    .{ .name = "frequency_penalty", .valid = "0" },
    .{ .name = "n", .valid = "1" },
    .{ .name = "stop", .valid = "[\"x\"]" },
    .{ .name = "max_completion_tokens", .valid = "8" },
    .{ .name = "chat_template_kwargs", .valid = "{\"enable_thinking\":true}" },
    .{ .name = "thinking_token_budget", .valid = "64" },
    .{ .name = "reasoning_effort", .valid = "\"low\"" },
    .{ .name = "reasoning", .valid = "{\"effort\":\"low\",\"max_tokens\":64,\"exclude\":true}" },
    .{ .name = "include_reasoning", .valid = "false" },
    .{ .name = "stream_options", .valid = "{\"include_usage\":true}" },
    .{ .name = "tools", .valid = valid_tools },
    .{ .name = "tool_choice", .valid = "\"auto\"" },
    .{ .name = "parallel_tool_calls", .valid = "false" },
};

/// Values at and past the edges of every field, and values of the wrong type.
const body_values = [_][]const u8{
    "0",
    "1",
    "-1",
    "-2",
    "0.5",
    "1.01",
    "2",
    "2.5",
    "256",
    "257",
    "262144",
    "262145",
    "4294967296",
    "1e999",
    "-1e999",
    "1e-45",
    "-0",
    "null",
    "true",
    "\"x\"",
    "[]",
    "{}",
    "[{}]",
    "[{\"role\":\"tool\",\"content\":\"\"}]",
    "{\"enable_thinking\":\"yes\"}",
    "\"none\"",
    "\"xhigh\"",
    "{\"effort\":\"off\"}",
    "{\"enabled\":false,\"max_tokens\":0}",
    "{\"reasoning_effort\":\"off\",\"enable_thinking\":true}",
    "[{\"role\":\"assistant\",\"tool_calls\":[{\"function\":{\"name\":\"f\",\"arguments\":\"[]\"}}]}]",
    "[{\"type\":\"function\",\"function\":{\"name\":\"a b\"}}]",
    "\"required\"",
    "99999999999999999999",
    "-9223372036854775808",
};

/// A random mutation of a valid chat body: each field keeps, edges, or drops, and some bodies
/// take raw byte writes. The parse gives a 400 that names the field, or a request that the
/// sampling and thinking resolvers accept for every model kind.
fn checkChatMutation(_: void, seed: u64) anyerror!void {
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();

    const arena = arena_state.allocator();

    // Build a body whose fields keep their value, take an edge value, or drop out.
    var body: std.ArrayList(u8) = .empty;
    try body.append(arena, '{');
    var first = true;
    var edged: std.StaticBitSet(body_fields.len) = .empty;
    for (body_fields, 0..) |field, i| {
        const value = switch (r.uintLessThan(u8, 6)) {
            0 => continue,
            1 => blk: {
                edged.set(i);
                break :blk body_values[r.uintLessThan(usize, body_values.len)];
            },
            else => field.valid,
        };

        if (!first) {
            try body.append(arena, ',');
        }

        first = false;
        try body.print(arena, "\"{s}\":{s}", .{ field.name, value });
    }

    try body.append(arena, '}');

    // Corrupt some bodies with raw byte writes.
    const raw = r.uintLessThan(u8, 4) == 0;
    if (raw) {
        for (0..1 + r.uintLessThan(usize, 4)) |_| {
            body.items[r.uintLessThan(usize, body.items.len)] = r.int(u8);
        }
    }

    // Parse. A refusal must name its field.
    const window = 1 + r.uintLessThan(u32, 4096);
    const default_max = 1 + r.uintLessThan(u32, window);
    var diag: Diag = .{};
    const req = parseChatRequest(arena, body.items, default_max, window, &diag) catch |err| {
        const http = reqErrorToHttp(err, diag);
        try std.testing.expectEqual(@as(u16, 400), http.status);
        try std.testing.expect(std.mem.find(u8, http.message, refusedField(err, diag)) != null);
        // Whole JSON syntax is never malformed, and a wrong type names an edged field.
        if (!raw) {
            try std.testing.expect(err != error.BadJson);
        }

        if (!raw and err == error.BadField) {
            const name = @tagName(diag.field.?);
            const at = for (body_fields, 0..) |field, i| {
                if (std.mem.eql(u8, field.name, name)) break i;
            } else return error.TestUnexpectedResult;

            try std.testing.expect(edged.isSet(at));
        }

        return;
    };

    // Resolve the accepted request for every model kind.
    try std.testing.expect(req.messages.len >= 1);
    try std.testing.expect(req.max_tokens >= 1 and req.max_tokens <= window);
    const kinds = [_]chat.Kind{
        .none,
        .chatml_smollm2,
        .llama3,
        .{ .chatml_qwen = .none },
        .{ .chatml_qwen = .high },
        .{ .chatml_qwen4 = .high },
        .{ .chatml_bonsai = .medium },
        .{ .inkling = .high },
    };
    for (kinds) |kind| {
        if (resolveTools(kind, req)) |tools| {
            try std.testing.expectEqual(tools.turn.on, tools.render.len > 0);
        } else |err| {
            const http = reqErrorToHttp(err, .{});
            try std.testing.expectEqual(@as(u16, 400), http.status);
            try std.testing.expect(std.mem.find(u8, http.message, "tools") != null);
        }

        for ([_]bool{ false, true }) |forced_close| {
            const turn = resolveTurn(kind, req.think, forced_close) catch |err| {
                const http = reqErrorToHttp(err, .{});
                try std.testing.expectEqual(@as(u16, 400), http.status);
                try std.testing.expect(
                    std.mem.find(u8, http.message, refusedField(err, .{})) != null,
                );
                continue;
            };
            const entries = DefaultEntries.init(.model, test_card_think, test_card_plain);
            // The resolver asserts every range that the wire guards hold.
            _ = resolveSampling(
                req.sampling,
                entries.entry(chat.canThink(turn.kind)),
                req.sampling.seed orelse 0,
            );
        }
    }
}

test "property: a mutated body is a 400 that names its field, or a request all resolvers accept" {
    try prop.forAll(
        .{ .site = 0x0A1_B0D1, .cases = 1500 },
        {},
        u64,
        prop.genSeed(void),
        checkChatMutation,
    );
}

test "parseChatRequest: content forms and stop strings" {
    const cases = [_]ParseCase{
        // Text parts join in order with no separator.
        .{
            .body = "{\"messages\":[{\"role\":\"user\",\"content\":[" ++
                "{\"type\":\"text\",\"text\":\"ab\"},{\"type\":\"text\",\"text\":\"c\"}]}]}",
            .want = .{ .first_content = "abc" },
        },
        // Null on an assistant message is the empty text, and absent content is too.
        .{
            .body = "{\"messages\":[{\"role\":\"assistant\",\"content\":null}]}",
            .want = .{ .first_content = "" },
        },
        .{
            .body = "{\"messages\":[{\"role\":\"user\"}]}",
            .want = .{ .first_content = "" },
        },
        // Null on a user message, a number, and a malformed part keep the wrong-type 400.
        .{
            .body = "{\"messages\":[{\"role\":\"user\",\"content\":null}]}",
            .want = .{ .err = error.BadField, .field = .messages },
        },
        .{
            .body = "{\"messages\":[{\"role\":\"user\",\"content\":7}]}",
            .want = .{ .err = error.BadField, .field = .messages },
        },
        .{
            .body = "{\"messages\":[{\"role\":\"user\",\"content\":[{\"text\":\"x\"}]}]}",
            .want = .{ .err = error.BadField, .field = .messages },
        },
        .{
            .body = "{\"messages\":[{\"role\":\"user\",\"content\":[" ++
                "{\"type\":\"input_audio\"}]}]}",
            .want = .{ .err = error.ContentPartUnsupported },
        },
        .{
            .body = "{\"messages\":[{\"role\":\"user\",\"content\":[" ++
                ("{\"type\":\"text\",\"text\":\"x\"}," ** 64) ++
                "{\"type\":\"text\",\"text\":\"x\"}]}]}",
            .want = .{ .err = error.TooManyParts },
        },
        // Stop: a string, an array, and each edge.
        .{ .body = withExtra(",\"stop\":\"x\""), .want = .{ .stops = 1 } },
        .{ .body = withExtra(",\"stop\":[\"a\",\"b\",\"c\",\"d\"]"), .want = .{ .stops = 4 } },
        .{ .body = withExtra(",\"stop\":null"), .want = .{ .stops = 0 } },
        refuse(",\"stop\":[\"a\",\"b\",\"c\",\"d\",\"e\"]", error.BadStop),
        refuse(",\"stop\":\"\"", error.BadStop),
        refuse(",\"stop\":[1]", error.BadStop),
        refuse(",\"stop\":7", error.BadStop),
        refuse(",\"stop\":\"" ++ "x" ** 65 ++ "\"", error.BadStop),
        .{ .body = withExtra(",\"stop\":\"" ++ "x" ** 64 ++ "\""), .want = .{ .stops = 1 } },
    };
    for (cases, 0..) |c, i| {
        errdefer std.debug.print("content and stop case {d}\n", .{i});
        try checkParse(c);
    }
}

test "reqErrorToHttp: a content part of another type is a 400 that names the type" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();

    var diag: Diag = .{};
    const body = "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"image_url\"}]}]}";
    const got = parseChatRequest(arena_state.allocator(), body, 8, 64, &diag);
    try std.testing.expectError(error.ContentPartUnsupported, got);
    const http = reqErrorToHttp(error.ContentPartUnsupported, diag);
    try std.testing.expectEqual(@as(u16, 400), http.status);
    try std.testing.expect(std.mem.find(u8, http.message, "\"image_url\"") != null);
    try std.testing.expect(std.mem.find(u8, http.message, "text only") != null);
}
