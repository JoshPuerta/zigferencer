//! The reference client for the serve wire format. A port to another language copies this file,
//! and the integration tests and `bench-serve` drive the server through it. The client uses
//! ZMTP 3.x as a DEALER, and a ZMQ binding in any language can replace it.
//!
//! Methods. Each request method is send-only or terminal-wait. A send-only method writes one
//! frame and returns its request id. The caller then reads frames through `next` or
//! `collectTurn`. A terminal-wait method writes one frame, consumes frames until the terminal
//! message of that request, and returns the reply as a value. Terminal-wait methods assume one
//! request in flight. A caller that multiplexes sessions loops over `next` itself.
//!
//! Tasks. `next` and `send` touch disjoint fields, so one task can read while another task
//! writes. `deinit` must run after both tasks return.
//!
//! Borrowing. `next` returns a message whose text slices BORROW the client's payload buffer. Copy
//! a slice before the next call to keep it. Token text is raw bytes and can hold a partial UTF-8
//! sequence. Join a whole turn before you display it.
//!
//! Refusals. A refusal is `error.ServerError` with the reason in `last_error`. Read it
//! immediately after that error, because a later call overwrites it.
//!
//! Connection errors. The server sends an `err` under request id 0 when it refuses a connection at
//! the cap or meets a bad frame, and then it closes. A reply wait ends on that frame with
//! `error.ServerError`. It reads the frame in its wait, or after a failed send of its request.
//! A caller that loops on `next` gets the frame, then `error.EndOfStream` or `error.ReadFailed`.
//! After a bad frame, the replies to earlier requests can still follow that frame before the close.
//!
//! Leases. A keep issues a new token, and the old one opens nothing. A resume also rotates the
//! token, so the caller stores the token of the reply. `unknown_session` answers an unknown,
//! rotated, or expired token.
//!
//! Cancel. A cancel ends the turn in flight, and that turn's `done` carries `cancelled` under the
//! request id of its `generate`, unless the turn ends first. A cancel on an idle session produces
//! no frame. An unknown session produces an `err` frame under the returned request id.
//!
//! Tools. `openSessionWith` sends a tool list, `TurnOptions.tools_on` turns the tools on for a
//! turn, and `generateResults` sends the results of the calls. A `CallCollector` hook gathers the
//! call bodies of a turn, and `parseCall` gives the name and the JSON arguments of each, with the
//! tool form of `hello_ack`. A family that writes a call as the whole reply (`llama_json`) writes
//! no call tag, so its caller parses the reply text.
//!
//! Collected turns. `collectTurn` fills `ids_out` and `text_out` each as far as it fits, and
//! `n_tokens` and `text_total` stay the true totals. Once `hello` has run, the text of the
//! end-of-sequence token is not copied, and its id still lands in `ids_out`.

const std = @import("std");
const Io = std.Io;
const net = Io.net;
const Allocator = std.mem.Allocator;
const protocol = @import("protocol.zig");
const zmtp = @import("zmtp.zig");
const limits = @import("../core/limits.zig");
const timed_stream = @import("timed_stream.zig");
const tool_form = @import("../core/tool_form.zig");

const log = std.log.scoped(.serve_client);

// -- constants --------------------------------------------------------------

/// The read deadline of `takeRefusal`. Zero means no deadline, so the shortest deadline is one.
const refusal_read_ms: u32 = 1;

// -- types ------------------------------------------------------------------

/// The hook of `collectTurn`, which needs no work per token.
const NoTokenHook = struct {
    fn onToken(_: NoTokenHook, _: u32, _: protocol.Channel, _: []const u8) void {}
};

pub const Event = struct {
    header: protocol.Header,
    msg: protocol.ServerMsg,
};

pub const ToolForm = protocol.ToolForm;
pub const CallText = tool_form.CallText;
pub const ParsedCall = tool_form.ParsedCall;
pub const ParseCallError = tool_form.ParseError || error{ToolsUnusable};

/// The call bodies of one turn, the token hook of `collectTurnWith`. A call tag opens a call and
/// the next one closes it. The markup before the open tag is the header of the call when the
/// form writes the name there (`inkling_json`). The hook cannot fail, so it keeps its first
/// failure, and `calls` returns it.
pub const CallCollector = struct {
    arena: Allocator,
    form: ToolForm,
    texts: std.ArrayList(CallText) = .empty,
    body: std.ArrayList(u8) = .empty,
    markup: std.ArrayList(u8) = .empty,
    header: ?[]const u8 = null,
    in_call: bool = false,
    failure: ?Failure = null,

    pub const Failure = error{ OutOfMemory, TooManyCalls };

    pub fn onToken(self: *CallCollector, _: u32, channel: protocol.Channel, text: []const u8) void {
        if (self.failure != null) return;
        self.take(channel, text) catch |err| {
            self.failure = err;
        };
    }

    /// The calls of the turn. A call that stays open at the end is no call.
    pub fn calls(self: *const CallCollector) Failure![]const CallText {
        if (self.failure) |err| return err;
        std.debug.assert(self.texts.items.len <= limits.openai_max_tool_calls);

        return self.texts.items;
    }

    fn take(self: *CallCollector, channel: protocol.Channel, text: []const u8) Failure!void {
        if (channel != .markup and channel != .call_tag) {
            self.markup.clearRetainingCapacity();
        }

        switch (channel) {
            .markup => try self.markup.appendSlice(self.arena, text),
            .call => {
                // The frames come from the server, so a call body with no open call drops.
                if (!self.in_call) return;
                try self.body.appendSlice(self.arena, text);
            },
            .call_tag => if (self.in_call) {
                if (self.texts.items.len == limits.openai_max_tool_calls) return error.TooManyCalls;
                self.in_call = false;
                try self.texts.append(self.arena, .{
                    .body = try self.arena.dupe(u8, self.body.items),
                    .header = self.header,
                });
            } else {
                self.in_call = true;
                self.body.clearRetainingCapacity();
                self.header = if (self.form == .inkling_json)
                    try self.arena.dupe(u8, self.markup.items)
                else
                    null;
                self.markup.clearRetainingCapacity();
            },
            .content, .reasoning, .open_tag, .close_tag => {},
        }
    }
};

/// The name and the JSON arguments of one call, for the tool list that the session opened with.
/// Every allocation goes to `arena`.
pub fn parseCall(
    arena: Allocator,
    form: ToolForm,
    call: CallText,
    tools_json: []const u8,
) ParseCallError!ParsedCall {
    std.debug.assert(form != .none);

    const value = std.json.parseFromSliceLeaky(std.json.Value, arena, tools_json, .{}) catch |err| {
        return switch (err) {
            error.OutOfMemory => error.OutOfMemory,
            else => error.ToolsUnusable,
        };
    };
    if (value != .array) return error.ToolsUnusable;

    return tool_form.parseCall(form, arena, call, value.array.items);
}

/// A fixed-size copy of a borrowed `Event`, for a caller that hands frames across tasks.
pub const OwnedEvent = struct {
    header: protocol.Header,
    body: Body,

    pub const Body = union(enum) {
        hello_ack: Client.HelloInfo,
        session_opened: @FieldType(protocol.ServerMsg, "session_opened"),
        token: struct {
            token_id: u32,
            channel: protocol.Channel,
            len: u16,
            text: [limits.max_token_text_bytes]u8,
        },
        done: @FieldType(protocol.ServerMsg, "done"),
        appended: protocol.Appended,
        kept: @FieldType(protocol.ServerMsg, "kept"),
        resumed: protocol.Resumed,
        err: Client.LastError,
        stats_ack: Client.Stats,
        pong,
        session_closed,
        shutdown_ack,
    };
};

pub const Client = struct {
    gpa: Allocator,
    io: Io,
    stream: net.Stream,
    reader: timed_stream.Reader,
    writer: timed_stream.Writer,
    read_buf: []u8,
    write_buf: []u8,
    payload_buf: []u8,
    frame_buf: []u8,
    /// The pair records of one `session_append`, written before the frame.
    pair_buf: []u8,
    next_request_id: u32 = 1,
    /// The end-of-sequence token id from `hello_ack`. `collectTurn` skips its text.
    eos_id: ?u32 = null,
    /// The last `err` frame a convenience call consumed, for the server's words of a refusal.
    last_error: ?LastError = null,

    /// A recorded server error. The buffer matches the 64-byte detail bound of `OutEvent.fail`.
    /// A longer detail from a foreign server is cut at the bound, and `truncated` is set.
    pub const LastError = struct {
        code: protocol.ErrorCode,
        len: u8,
        truncated: bool,
        buf: [detail_cap]u8,

        pub const detail_cap = 64;

        pub fn detail(self: *const LastError) []const u8 {
            return self.buf[0..self.len];
        }
    };

    /// `HandshakeRefused` is a server that answers the greeting with a ZMTP ERROR.
    /// `PeerTypeRefused` is a server that is not a ROUTER.
    pub const HandshakeError = error{
        HandshakeRefused,
        PeerTypeRefused,
        ReadFailed,
        EndOfStream,
        WriteFailed,
    } || zmtp.Error;

    /// A send fails only on the socket. The client does not keep the cause.
    pub const SendError = Io.Writer.Error;

    /// `error.TextTooLong` is a text past the bound of one `generate` frame.
    pub const GenerateError = SendError || error{TextTooLong};

    /// `error.ServerError` is a refusal, with the reason in `last_error`.
    pub const CollectError = NextError || error{ ServerError, UnexpectedReply };

    /// The errors of a call that sends one request and waits for its reply.
    pub const ReplyError = SendError || CollectError;

    pub fn connectTcp(
        gpa: Allocator,
        io: Io,
        address: net.IpAddress,
    ) (net.IpAddress.ConnectError || Allocator.Error || HandshakeError)!Client {
        var addr = address;
        const stream = try addr.connect(io, .{ .mode = .stream });
        errdefer stream.close(io);

        return fromStream(gpa, io, stream);
    }

    pub fn connectUnix(
        gpa: Allocator,
        io: Io,
        path: []const u8,
    ) (net.UnixAddress.InitError ||
        net.UnixAddress.ConnectError ||
        Allocator.Error ||
        HandshakeError)!Client {
        const addr = try net.UnixAddress.init(path);
        const stream = try addr.connect(io);
        errdefer stream.close(io);

        return fromStream(gpa, io, stream);
    }

    fn fromStream(
        gpa: Allocator,
        io: Io,
        stream: net.Stream,
    ) (Allocator.Error || HandshakeError)!Client {
        const read_buf = try gpa.alloc(u8, 4096);
        errdefer gpa.free(read_buf);

        const write_buf = try gpa.alloc(u8, 4096);
        errdefer gpa.free(write_buf);

        const payload_buf = try gpa.alloc(u8, protocol.max_frame_payload_bytes);
        errdefer gpa.free(payload_buf);

        const frame_buf = try gpa.alloc(
            u8,
            zmtp.long_head_bytes + protocol.header_bytes + protocol.max_frame_payload_bytes,
        );
        errdefer gpa.free(frame_buf);

        const pair_buf = try gpa.alloc(u8, protocol.append_pairs_bytes_max);
        errdefer gpa.free(pair_buf);

        var client: Client = .{
            .gpa = gpa,
            .io = io,
            .stream = stream,
            .reader = .init(stream, io, read_buf, 0),
            .writer = .init(stream, io, write_buf, 0),
            .read_buf = read_buf,
            .write_buf = write_buf,
            .payload_buf = payload_buf,
            .frame_buf = frame_buf,
            .pair_buf = pair_buf,
        };
        try client.handshake();
        return client;
    }

    /// Sends the greeting and READY of the DEALER side, then reads the greeting and READY of the
    /// server. The reads hold at most `zmtp.greeting_bytes`, one frame head, and
    /// `zmtp.max_ready_bytes`.
    fn handshake(self: *Client) HandshakeError!void {
        const w = &self.writer.interface;
        var greeting: [zmtp.greeting_bytes]u8 = undefined;
        zmtp.encodeGreeting(&greeting);
        try w.writeAll(&greeting);
        const body = self.frame_buf[zmtp.long_head_bytes..];
        const n = zmtp.encodeReady(zmtp.socket_type_dealer, body);
        const head_len = zmtp.encodeFrameHead(n, true, self.frame_buf[0..zmtp.long_head_bytes]);
        try w.writeAll(self.frame_buf[0..head_len]);
        try w.writeAll(body[0..n]);
        try w.flush();
        log.debug("handshake: sent greeting and READY", .{});

        const r = &self.reader.interface;
        try zmtp.decodeGreeting(try r.takeArray(zmtp.greeting_bytes));
        log.debug("handshake: accepted server greeting", .{});
        const head = try zmtp.readFrameHead(r);
        if (!head.command) return error.Malformed;
        if (head.size > zmtp.max_ready_bytes) return error.MessageTooLarge;

        const command_body = self.payload_buf[0..@intCast(head.size)];
        try r.readSliceAll(command_body);
        const ready = switch (try zmtp.decodeCommand(command_body)) {
            .ready => |ready| ready,
            .err => |reason| {
                log.debug("handshake: server refused, {s}", .{reason});
                return error.HandshakeRefused;
            },
            .ping, .pong, .other => return error.Malformed,
        };

        if (!std.ascii.eqlIgnoreCase(ready.socket_type, zmtp.socket_type_router)) {
            return error.PeerTypeRefused;
        }

        log.debug("handshake: accepted server type '{s}'", .{ready.socket_type});
    }

    /// End the connection from this side. A task blocked in `next` or in a send returns, and a
    /// later call fails. `deinit` must run after every task that uses the client returns.
    pub fn hangUp(self: *Client) void {
        timed_stream.wake(self.io, self.stream);
    }

    pub fn deinit(self: *Client) void {
        self.stream.close(self.io);
        self.gpa.free(self.read_buf);
        self.gpa.free(self.write_buf);
        self.gpa.free(self.payload_buf);
        self.gpa.free(self.frame_buf);
        self.gpa.free(self.pair_buf);
        self.* = undefined;
    }

    /// Send one client message. This returns the request id the message carried.
    pub fn send(self: *Client, msg: protocol.ClientMsg, session_id: u32) SendError!u32 {
        // A connection sends at most 2^32 - 1 requests, and the add traps past that bound.
        const request_id = self.next_request_id;
        std.debug.assert(request_id != 0);
        self.next_request_id += 1;
        const body = self.frame_buf[zmtp.long_head_bytes..];
        const n = protocol.encodeClientMsg(msg, request_id, session_id, body);
        const head_len = zmtp.encodeFrameHead(n, false, self.frame_buf[0..zmtp.long_head_bytes]);
        try self.writer.interface.writeAll(self.frame_buf[0..head_len]);
        try self.writer.interface.writeAll(body[0..n]);
        try self.writer.interface.flush();
        return request_id;
    }

    pub const NextError = error{ ReadFailed, EndOfStream } || protocol.DecodeError || zmtp.Error;

    /// Block for the next server frame. Slices borrow `payload_buf`.
    pub fn next(self: *Client) NextError!Event {
        const r = &self.reader.interface;
        // Each pass reads one frame. This client sends no PING, so the first message ends the loop.
        while (true) {
            const head = try zmtp.readFrameHead(r);
            if (head.command) {
                if (head.size > zmtp.max_ready_bytes) return error.MessageTooLarge;

                const command_body = self.payload_buf[0..@intCast(head.size)];
                try r.readSliceAll(command_body);
                _ = try zmtp.decodeCommand(command_body);
                continue;
            }

            if (head.more or head.size < protocol.header_bytes) return error.Malformed;
            if (head.size > zmtp.max_message_bytes) return error.MessageTooLarge;

            var header: [protocol.header_bytes]u8 = undefined;
            try r.readSliceAll(&header);
            const h = try protocol.decodeHeader(&header);
            const payload_len: usize = @intCast(head.size - protocol.header_bytes);
            if (h.payload_len != payload_len) return error.Malformed;

            const payload = self.payload_buf[0..payload_len];
            try r.readSliceAll(payload);
            return .{ .header = h, .msg = try protocol.decodeServerPayload(h.msg_type, payload) };
        }
    }

    /// The next frame of a reply wait. The request ids of this client start at 1, so an `err`
    /// under request id 0 is a connection error: a refusal at the cap or a bad frame.
    fn nextReply(self: *Client) CollectError!Event {
        const ev = try self.next();
        if (ev.msg == .err and ev.header.request_id == 0) {
            _ = self.recordErr(ev.msg);
            return error.ServerError;
        }

        return ev;
    }

    /// The error of a reply wait whose send failed: the refusal of the server when one waits
    /// unread, else the error of the send.
    fn sendFailed(self: *Client, err: SendError) ReplyError {
        self.takeRefusal() catch |refused| return refused;
        return err;
    }

    /// Read at most one frame after a failed send, and fail when it is a connection error. The
    /// server writes its refusal before it closes, and a read gets the received bytes first.
    fn takeRefusal(self: *Client) error{ServerError}!void {
        if (self.writer.timed_out) return;

        // The short deadline bounds only a silent socket that is still open. A reset or closed
        // socket answers the read at once.
        const timeout_ms = self.reader.timeout_ms;
        self.reader.timeout_ms = refusal_read_ms;
        defer {
            self.reader.timeout_ms = timeout_ms;
            self.reader.timed_out = false;
        }

        _ = self.nextReply() catch |err| switch (err) {
            error.ServerError => return error.ServerError,
            else => return,
        };
    }

    // -- convenience: one request in flight on this connection --------------

    pub const HelloInfo = struct {
        max_seq: u32,
        max_sessions: u16,
        max_batch: u16,
        vocab_size: u32,
        eos_id: u32,
        think_mode: protocol.ThinkMode,
        think_budget: u32,
        /// The call syntax of the model. `none` is a model with no call tags.
        tool_form: ToolForm,
        /// The longest lease a keep gets. 0 is resumption off.
        resume_ttl_max_ms: u32,
        recommended_think: protocol.Sampling,
        recommended_plain: protocol.Sampling,
        /// A copy of the model name, because the frame text is borrowed.
        model_name_len: u8,
        model_name_buf: [limits.max_model_name_bytes]u8,

        comptime {
            std.debug.assert(limits.max_model_name_bytes <= std.math.maxInt(u8));
        }

        pub fn modelName(info: *const HelloInfo) []const u8 {
            return info.model_name_buf[0..info.model_name_len];
        }

        /// The card entry of a turn that opens inside the think block, or of
        /// one that stays outside it.
        pub fn recommendedFor(info: *const HelloInfo, open: bool) protocol.Sampling {
            return if (open) info.recommended_think else info.recommended_plain;
        }
    };

    pub fn hello(self: *Client) ReplyError!HelloInfo {
        _ = self.send(.hello, 0) catch |err| return self.sendFailed(err);
        const ev = try self.nextReply();
        if (self.recordErr(ev.msg)) return error.ServerError;
        if (ev.msg != .hello_ack) return error.UnexpectedReply;

        self.eos_id = ev.msg.hello_ack.eos_id;
        return helloInfoFrom(ev.msg.hello_ack);
    }

    pub const Stats = struct {
        sessions_open: u16,
        sessions_decoding: u16,
        tokens_generated_total: u64,
        uptime_ms: u64,
    };

    pub fn stats(self: *Client) ReplyError!Stats {
        _ = self.send(.stats, 0) catch |err| return self.sendFailed(err);
        const ev = try self.nextReply();
        if (self.recordErr(ev.msg)) return error.ServerError;
        if (ev.msg != .stats_ack) return error.UnexpectedReply;

        return statsFrom(ev.msg.stats_ack);
    }

    pub fn ping(self: *Client) ReplyError!void {
        _ = self.send(.ping, 0) catch |err| return self.sendFailed(err);
        const ev = try self.nextReply();
        if (self.recordErr(ev.msg)) return error.ServerError;
        if (ev.msg != .pong) return error.UnexpectedReply;
    }

    /// The id of a new session and the positions it uses, from `session_opened`.
    pub const Opened = struct { id: u32, kv_pos: u32 };

    /// Opens a session with the system prompt prefilled on the server. Returns its id.
    pub fn openSession(
        self: *Client,
        system_prompt: []const u8,
        sampling: protocol.Sampling,
    ) ReplyError!u32 {
        return (try self.openSessionInfo(system_prompt, sampling)).id;
    }

    /// `openSession` with the `kv_pos` of `session_opened` too.
    pub fn openSessionInfo(
        self: *Client,
        system_prompt: []const u8,
        sampling: protocol.Sampling,
    ) ReplyError!Opened {
        return self.openSessionWith(system_prompt, sampling, "");
    }

    /// `openSessionInfo` with a tool list: a JSON array of tools in the OpenAI form, or empty.
    /// The prompt and the list share `protocol.system_prompt_bytes_max`.
    pub fn openSessionWith(
        self: *Client,
        system_prompt: []const u8,
        sampling: protocol.Sampling,
        tools_json: []const u8,
    ) ReplyError!Opened {
        std.debug.assert(system_prompt.len + tools_json.len <= protocol.system_prompt_bytes_max);

        const open: protocol.ClientMsg = .{ .session_open = .{
            .sampling = sampling,
            .system_prompt = system_prompt,
            .tools = tools_json,
        } };
        _ = self.send(open, 0) catch |err| return self.sendFailed(err);
        const ev = try self.nextReply();
        if (self.recordErr(ev.msg)) return error.ServerError;
        if (ev.msg != .session_opened) return error.UnexpectedReply;

        return .{ .id = ev.header.session_id, .kv_pos = ev.msg.session_opened.kv_pos };
    }

    /// Fork an open session on the server. The fork shares the context but has its own sampling
    /// and seed. Returns the new session id.
    pub fn cloneSession(
        self: *Client,
        source_id: u32,
        sampling: protocol.Sampling,
    ) ReplyError!u32 {
        return (try self.cloneSessionInfo(source_id, sampling)).id;
    }

    /// `cloneSession` with the `kv_pos` of `session_opened` too.
    pub fn cloneSessionInfo(
        self: *Client,
        source_id: u32,
        sampling: protocol.Sampling,
    ) ReplyError!Opened {
        const clone: protocol.ClientMsg = .{ .session_clone = .{ .sampling = sampling } };
        _ = self.send(clone, source_id) catch |err| return self.sendFailed(err);
        const ev = try self.nextReply();
        if (self.recordErr(ev.msg)) return error.ServerError;
        if (ev.msg != .session_opened) return error.UnexpectedReply;

        return .{ .id = ev.header.session_id, .kv_pos = ev.msg.session_opened.kv_pos };
    }

    /// Close a session and wait for `session_closed`. A close mid-turn sends no `done`.
    /// The frames queued for that turn arrive first, and this call skips them.
    pub fn closeSession(self: *Client, session_id: u32) ReplyError!void {
        _ = self.send(.session_close, session_id) catch |err| return self.sendFailed(err);
        while (true) {
            const ev = try self.nextReply();
            switch (ev.msg) {
                .token, .done => {},
                .session_closed => return,
                .err => {
                    _ = self.recordErr(ev.msg);
                    return error.ServerError;
                },
                else => return error.UnexpectedReply,
            }
        }
    }

    /// Feed kept pairs into an idle session and wait for `appended`. The pairs must fit one
    /// frame: `limits.max_append_pairs` pairs and `protocol.append_pairs_bytes_max` bytes.
    /// Returns the position after each pair. A `turn_too_long` refusal fed no pair.
    pub fn append(
        self: *Client,
        session_id: u32,
        pairs: []const protocol.Pair,
    ) ReplyError!protocol.Appended {
        const request_id = self.sendAppend(session_id, pairs) catch |err| {
            return self.sendFailed(err);
        };
        const ev = try self.nextReply();
        if (self.recordErr(ev.msg)) return error.ServerError;
        if (ev.msg != .appended or ev.header.request_id != request_id) return error.UnexpectedReply;
        if (ev.msg.appended.n != pairs.len) return error.UnexpectedReply;

        return ev.msg.appended;
    }

    /// Send kept pairs and return the request id. The caller reads the reply through `next`.
    /// The bounds of `append` hold.
    pub fn sendAppend(
        self: *Client,
        session_id: u32,
        pairs: []const protocol.Pair,
    ) SendError!u32 {
        std.debug.assert(pairs.len >= 1);
        std.debug.assert(pairs.len <= limits.max_append_pairs);
        std.debug.assert(protocol.appendPairsBytes(pairs) <= protocol.append_pairs_bytes_max);

        return self.send(
            .{ .session_append = protocol.encodeAppendPairs(pairs, self.pair_buf) },
            session_id,
        );
    }

    /// Send a turn. The caller then loops `next` for `token` and `done` events.
    pub fn generate(
        self: *Client,
        session_id: u32,
        text: []const u8,
        max_tokens: u32,
        sampling: ?protocol.Sampling,
    ) GenerateError!u32 {
        return self.generateWith(
            session_id,
            text,
            .{ .max_tokens = max_tokens, .sampling = sampling },
        );
    }

    /// The per-turn fields of a `generate`. A null field takes the session or server value.
    /// A sampling block replaces the session sampling, and its seed restarts the stream only with
    /// `reseed`.
    pub const TurnOptions = struct {
        max_tokens: u32,
        sampling: ?protocol.Sampling = null,
        /// Restart the sampling stream at the seed of `sampling`, so the turn replays.
        reseed: bool = false,
        /// The think switch of the turn.
        think_open: ?bool = null,
        /// Think tokens before the forced close, at most `limits.max_model_ctx`. 0 is unbounded.
        think_budget: ?u32 = null,
        /// Let the model call a tool in this turn.
        tools_on: bool = false,
    };

    /// `generate` with every per-turn field of the wire. A text past
    /// `protocol.generate_text_bytes_max` is `error.TextTooLong`, and no frame goes out.
    pub fn generateWith(
        self: *Client,
        session_id: u32,
        text: []const u8,
        opts: TurnOptions,
    ) GenerateError!u32 {
        std.debug.assert(opts.max_tokens > 0);

        if (opts.think_budget) |b| std.debug.assert(b <= limits.max_model_ctx);
        if (opts.reseed) std.debug.assert(opts.sampling != null);
        if (text.len > protocol.generate_text_bytes_max) return error.TextTooLong;

        return self.sendTurn(session_id, text, false, opts);
    }

    /// Send the results of the calls of the last reply as a turn. The records must fit one frame.
    pub fn generateResults(
        self: *Client,
        session_id: u32,
        results: []const protocol.ToolResult,
        opts: TurnOptions,
    ) GenerateError!u32 {
        std.debug.assert(results.len >= 1);
        std.debug.assert(results.len <= limits.openai_max_tool_calls);

        const bytes = protocol.toolResultsBytes(results);
        if (bytes > protocol.generate_text_bytes_max) return error.TextTooLong;
        std.debug.assert(bytes <= self.pair_buf.len);

        const text = protocol.encodeToolResults(results, self.pair_buf);
        return self.sendTurn(session_id, text, true, opts);
    }

    fn sendTurn(
        self: *Client,
        session_id: u32,
        text: []const u8,
        tool_results: bool,
        opts: TurnOptions,
    ) GenerateError!u32 {
        std.debug.assert(opts.max_tokens > 0);
        std.debug.assert(text.len <= protocol.generate_text_bytes_max);

        return self.send(.{ .generate = .{
            .max_tokens = opts.max_tokens,
            .sampling = opts.sampling,
            .text = text,
            .think_open = opts.think_open,
            .think_budget = opts.think_budget,
            .reseed = opts.reseed,
            .tool_results = tool_results,
            .tools_on = opts.tools_on,
        } }, session_id);
    }

    /// The grant of a keep: the time to live and the token. A grant of 0 holds no lease.
    pub const Kept = @FieldType(protocol.ServerMsg, "kept");

    /// Keep `session_id` past a drop of this connection for at most `ttl_ms`, and wait for
    /// `kept`. A `ttl_ms` of 0 drops the lease. Store the token to resume on a new connection.
    pub fn keepSession(self: *Client, session_id: u32, ttl_ms: u32) ReplyError!Kept {
        const keep: protocol.ClientMsg = .{ .session_keep = .{ .ttl_ms = ttl_ms } };
        const request_id = self.send(keep, session_id) catch |err| return self.sendFailed(err);
        const ev = try self.replyTo(request_id);
        if (self.recordErr(ev.msg)) return error.ServerError;
        if (ev.msg != .kept or ev.header.session_id != session_id) return error.UnexpectedReply;

        return ev.msg.kept;
    }

    /// The session of a resume and its state at the moment it became idle.
    pub const ResumedSession = struct { id: u32, state: protocol.Resumed };

    /// Attach the session of `token` to this connection, and wait for `resumed`.
    /// The server answers when the session is idle. Store the new token of the reply.
    pub fn resumeSession(self: *Client, token: protocol.Token) ReplyError!ResumedSession {
        const attach: protocol.ClientMsg = .{ .session_resume = .{ .token = token } };
        const request_id = self.send(attach, 0) catch |err| return self.sendFailed(err);
        const ev = try self.replyTo(request_id);
        if (self.recordErr(ev.msg)) return error.ServerError;
        if (ev.msg != .resumed or ev.header.session_id == 0) return error.UnexpectedReply;

        return .{ .id = ev.header.session_id, .state = ev.msg.resumed };
    }

    /// The reply to `request_id`. A turn of the same session can still stream, and this call
    /// skips its `token` and `done` frames. Every other frame is an unexpected reply.
    fn replyTo(self: *Client, request_id: u32) !Event {
        while (true) {
            const ev = try self.nextReply();
            if (ev.header.request_id == request_id) return ev;
            switch (ev.msg) {
                .token, .done => {},
                else => return error.UnexpectedReply,
            }
        }
    }

    /// Stop the turn in flight on `session_id`. A turn of that session must be in flight.
    pub fn cancel(self: *Client, session_id: u32) SendError!u32 {
        return self.send(.cancel, session_id);
    }

    pub const Turn = struct {
        finish_reason: protocol.FinishReason,
        /// The token frames of the turn, the end-of-sequence frame included.
        n_tokens: usize,
        /// The text bytes in `text_out`. The copy stops at the first token that does not fit.
        text_len: usize,
        /// The text bytes of the whole reply. A cut reply has more than `text_len`.
        text_total: usize,
        kv_pos: u32,
        /// The server's count from `done`.
        gen_tokens: u32,
        /// The tokens inside the think block, from `done`.
        reasoning_tokens: u32,
        prefill_ms: f32,
        decode_ms: f32,
    };

    /// Collect one whole turn after `generate`, and return on `done`.
    pub fn collectTurn(self: *Client, ids_out: []u32, text_out: []u8) CollectError!Turn {
        return self.collectTurnWith(ids_out, text_out, NoTokenHook{});
    }

    /// `collectTurn` with a per-token hook. `on_token.onToken(token_id, channel, text)` runs once
    /// for each token frame, in order, the end-of-sequence frame included. The text borrows the
    /// payload buffer until the hook returns.
    pub fn collectTurnWith(
        self: *Client,
        ids_out: []u32,
        text_out: []u8,
        on_token: anytype,
    ) CollectError!Turn {
        var n_tokens: usize = 0;
        var text_len: usize = 0;
        var text_total: usize = 0;
        while (true) {
            const ev = try self.nextReply();
            switch (ev.msg) {
                .token => |t| {
                    // Count the token and keep its id while the buffer has room.
                    on_token.onToken(t.token_id, t.channel, t.text);
                    if (n_tokens < ids_out.len) {
                        ids_out[n_tokens] = t.token_id;
                    }

                    n_tokens += 1;
                    if (self.eos_id != null and t.token_id == self.eos_id.?) continue;

                    // Copy the text only while no earlier token was cut.
                    if (text_len == text_total and text_len + t.text.len <= text_out.len) {
                        @memcpy(text_out[text_len..][0..t.text.len], t.text);
                        text_len += t.text.len;
                    }

                    text_total += t.text.len;
                },
                .done => |d| return .{
                    .finish_reason = d.finish_reason,
                    .n_tokens = n_tokens,
                    .text_len = text_len,
                    .text_total = text_total,
                    .kv_pos = d.kv_pos,
                    .gen_tokens = d.gen_tokens,
                    .reasoning_tokens = d.reasoning_tokens,
                    .prefill_ms = d.prefill_ms,
                    .decode_ms = d.decode_ms,
                },
                .err => {
                    _ = self.recordErr(ev.msg);
                    return error.ServerError;
                },
                else => return error.UnexpectedReply,
            }
        }
    }

    /// Ask the server to exit, wait for the ack, and then shut the send side. A server that bars
    /// a wire shutdown answers `err{forbidden}` under this request id.
    pub fn shutdown(self: *Client) ReplyError!void {
        const request_id = self.send(.shutdown, 0) catch |err| return self.sendFailed(err);
        while (true) {
            const ev = try self.nextReply();
            if (ev.msg == .shutdown_ack) {
                // A server that lingers at its stop then sees the end of the input and closes.
                // The ack arrived, so only a cancel of the caller matters, and it stays pending.
                self.stream.shutdown(self.io, .send) catch |err| switch (err) {
                    error.Canceled => self.io.recancel(),
                    else => {},
                };
                return;
            }
            if (ev.msg == .err and ev.header.request_id == request_id) {
                _ = self.recordErr(ev.msg);
                return error.ServerError;
            }
            // In-flight turns can flush done{cancelled} first.
        }
    }

    /// Record `msg` into `last_error` when it is an `err` frame. Returns true when it records one.
    fn recordErr(self: *Client, msg: protocol.ServerMsg) bool {
        const e = switch (msg) {
            .err => |e| e,
            else => return false,
        };

        self.last_error = lastErrorFrom(e);
        return true;
    }

    fn lastErrorFrom(e: @FieldType(protocol.ServerMsg, "err")) LastError {
        var le: LastError = .{
            .code = e.code,
            .len = @intCast(@min(e.detail.len, LastError.detail_cap)),
            .truncated = e.detail.len > LastError.detail_cap,
            .buf = undefined,
        };
        @memcpy(le.buf[0..le.len], e.detail[0..le.len]);
        return le;
    }

    fn helloInfoFrom(m: @FieldType(protocol.ServerMsg, "hello_ack")) HelloInfo {
        // The decoder refuses a longer name.
        std.debug.assert(m.model_name.len <= limits.max_model_name_bytes);

        var info: HelloInfo = .{
            .max_seq = m.max_seq,
            .max_sessions = m.max_sessions,
            .max_batch = m.max_batch,
            .vocab_size = m.vocab_size,
            .eos_id = m.eos_id,
            .think_mode = m.think_mode,
            .think_budget = m.think_budget,
            .tool_form = m.tool_form,
            .resume_ttl_max_ms = m.resume_ttl_max_ms,
            .recommended_think = m.recommended_think,
            .recommended_plain = m.recommended_plain,
            .model_name_len = @intCast(m.model_name.len),
            .model_name_buf = undefined,
        };
        @memcpy(info.model_name_buf[0..m.model_name.len], m.model_name);
        return info;
    }

    fn statsFrom(m: @FieldType(protocol.ServerMsg, "stats_ack")) Stats {
        return .{
            .sessions_open = m.sessions_open,
            .sessions_decoding = m.sessions_decoding,
            .tokens_generated_total = m.tokens_generated_total,
            .uptime_ms = m.uptime_ms,
        };
    }
};

// -- api --------------------------------------------------------------------

pub fn toOwned(ev: Event) OwnedEvent {
    const body: OwnedEvent.Body = switch (ev.msg) {
        .hello_ack => |m| .{ .hello_ack = Client.helloInfoFrom(m) },
        .session_opened => |m| .{ .session_opened = m },
        .token => |m| blk: {
            std.debug.assert(m.text.len <= limits.max_token_text_bytes);

            var b: OwnedEvent.Body = .{
                .token = .{
                    .token_id = m.token_id,
                    .channel = m.channel,
                    .len = @intCast(m.text.len),
                    .text = undefined,
                },
            };
            @memcpy(b.token.text[0..m.text.len], m.text);
            break :blk b;
        },
        .done => |m| .{ .done = m },
        .err => |m| .{ .err = Client.lastErrorFrom(m) },
        .stats_ack => |m| .{ .stats_ack = Client.statsFrom(m) },
        .pong => .pong,
        .session_closed => .session_closed,
        .shutdown_ack => .shutdown_ack,
        .appended => |m| .{ .appended = m },
        .kept => |m| .{ .kept = m },
        .resumed => |m| .{ .resumed = m },
    };

    return .{ .header = ev.header, .body = body };
}

// -- helpers ----------------------------------------------------------------

// -- tests ------------------------------------------------------------------

/// Copies each hook call, because the text borrows the payload buffer.
const HookLog = struct {
    ids: [8]u32 = undefined,
    n: usize = 0,
    text: [64]u8 = undefined,
    text_len: usize = 0,
    channels: [8]protocol.Channel = undefined,

    pub fn onToken(
        self: *HookLog,
        token_id: u32,
        channel: protocol.Channel,
        text: []const u8,
    ) void {
        self.channels[self.n] = channel;
        self.ids[self.n] = token_id;
        self.n += 1;
        @memcpy(self.text[self.text_len..][0..text.len], text);
        self.text[self.text_len + text.len] = '|';
        self.text_len += text.len + 1;
    }
};

fn appendServerFrame(gpa: Allocator, out: *std.ArrayList(u8), msg: protocol.ServerMsg) !void {
    return appendServerFrameFor(gpa, out, msg, 2, 1);
}

fn appendServerFrameFor(
    gpa: Allocator,
    out: *std.ArrayList(u8),
    msg: protocol.ServerMsg,
    request_id: u32,
    session_id: u32,
) !void {
    var body: [protocol.max_server_frame_bytes]u8 = undefined;
    const n = protocol.encodeServerMsg(msg, request_id, session_id, &body);
    var head: [zmtp.long_head_bytes]u8 = undefined;
    const head_len = zmtp.encodeFrameHead(n, false, &head);
    try out.appendSlice(gpa, head[0..head_len]);
    try out.appendSlice(gpa, body[0..n]);
}

test "collectTurnWith: the hook sees every token frame, the end-of-sequence frame included" {
    const gpa = std.testing.allocator;
    var frames: std.ArrayList(u8) = .empty;
    defer frames.deinit(gpa);

    const Sent = struct { id: u32, channel: protocol.Channel, text: []const u8 };
    const sent = [_]Sent{
        .{ .id = 5, .channel = .open_tag, .text = "<think>" },
        .{ .id = 6, .channel = .reasoning, .text = "ab" },
        .{ .id = 8, .channel = .close_tag, .text = "</think>" },
        .{ .id = 9, .channel = .content, .text = "ok" },
        .{ .id = 7, .channel = .content, .text = "<eos>" },
    };
    for (sent) |s| {
        try appendServerFrame(
            gpa,
            &frames,
            .{ .token = .{ .token_id = s.id, .channel = s.channel, .text = s.text } },
        );
    }

    try appendServerFrame(gpa, &frames, .{ .done = .{
        .finish_reason = .eos,
        .turn_prompt_tokens = 3,
        .gen_tokens = 5,
        .kv_pos = 7,
        .prefill_ms = 1,
        .decode_ms = 2,
        .reasoning_tokens = 1,
    } });

    // A turn reads only the reader, the payload buffer, and the end-of-sequence id.
    const payload = try gpa.alloc(u8, protocol.max_frame_payload_bytes);
    defer gpa.free(payload);

    var client: Client = undefined;
    client.reader.interface = .fixed(frames.items);
    client.payload_buf = payload;
    client.eos_id = 7;

    var hook: HookLog = .{};
    var ids: [8]u32 = undefined;
    var text: [64]u8 = undefined;
    const turn = try client.collectTurnWith(&ids, &text, &hook);
    try std.testing.expectEqualSlices(u32, &.{ 5, 6, 8, 9, 7 }, hook.ids[0..hook.n]);
    try std.testing.expectEqualStrings(
        "<think>|ab|</think>|ok|<eos>|",
        hook.text[0..hook.text_len],
    );
    for (sent, hook.channels[0..hook.n]) |s, channel| {
        try std.testing.expectEqual(s.channel, channel);
    }

    // The hook changes nothing in the turn that `collectTurn` returns.
    try std.testing.expectEqual(@as(usize, 5), turn.n_tokens);
    try std.testing.expectEqualSlices(u32, &.{ 5, 6, 8, 9, 7 }, ids[0..5]);
    try std.testing.expectEqualStrings("<think>ab</think>ok", text[0..turn.text_len]);
    try std.testing.expectEqual(turn.text_len, turn.text_total);
    try std.testing.expectEqual(@as(u32, 5), turn.gen_tokens);
    try std.testing.expectEqual(@as(u32, 1), turn.reasoning_tokens);
}

/// The reply waits of the client, one call each.
const ReplyWait = enum {
    hello,
    stats,
    ping,
    open,
    clone,
    close,
    append,
    keep,
    @"resume",
    collect,
    shutdown,
};

fn callReplyWait(client: *Client, wait: ReplyWait) Client.ReplyError!void {
    const greedy = protocol.Sampling.greedy;
    var ids: [4]u32 = undefined;
    var text: [16]u8 = undefined;
    switch (wait) {
        .hello => _ = try client.hello(),
        .stats => _ = try client.stats(),
        .ping => try client.ping(),
        .open => _ = try client.openSession("", greedy),
        .clone => _ = try client.cloneSession(1, greedy),
        .close => try client.closeSession(1),
        .append => _ = try client.append(1, &.{.{ .user = "a", .assistant = "b" }}),
        .keep => _ = try client.keepSession(1, 1_000),
        .@"resume" => _ = try client.resumeSession(@splat(1)),
        .collect => _ = try client.collectTurn(&ids, &text),
        .shutdown => try client.shutdown(),
    }
}

/// The first reply wait that does not end on the refusal in the reader. A failing writer stands
/// for a send that meets the reset of the closed socket.
fn firstUnrefusedWait(writer_fails: bool) !?ReplyWait {
    // The bytes are what the server writes after its greeting and READY, so the handshake is
    // outside the test.
    const gpa = std.testing.allocator;
    var frames: std.ArrayList(u8) = .empty;
    defer frames.deinit(gpa);

    // The refusal at the cap: `OutEvent.fail(0, 0, .connections_exhausted, ...)`, then the end.
    const refusal: protocol.ServerMsg = .{
        .err = .{ .code = .connections_exhausted, .detail = "connection slots full" },
    };
    try appendServerFrameFor(gpa, &frames, refusal, 0, 0);

    const payload = try gpa.alloc(u8, protocol.max_frame_payload_bytes);
    defer gpa.free(payload);

    const frame_bytes = zmtp.long_head_bytes + protocol.header_bytes +
        protocol.max_frame_payload_bytes;
    const frame = try gpa.alloc(u8, frame_bytes);
    defer gpa.free(frame);

    const pairs = try gpa.alloc(u8, protocol.append_pairs_bytes_max);
    defer gpa.free(pairs);

    for (std.enums.values(ReplyWait)) |wait| {
        // A wait reads the reader and writes the writer and the frame buffers, and nothing else.
        // An empty fixed writer fails its first write.
        var sent: [256]u8 = undefined;
        var client: Client = undefined;
        client.reader.interface = .fixed(frames.items);
        client.reader.timeout_ms = 0;
        client.reader.timed_out = false;
        client.writer.interface = .fixed(if (writer_fails) sent[0..0] else &sent);
        client.writer.timed_out = false;
        client.payload_buf = payload;
        client.frame_buf = frame;
        client.pair_buf = pairs;
        client.next_request_id = 1;
        client.eos_id = null;
        client.last_error = null;

        callReplyWait(&client, wait) catch |err| {
            if (err != error.ServerError) return wait;
            if (client.last_error.?.code != .connections_exhausted) return wait;
            continue;
        };
        return wait;
    }

    return null;
}

test "every reply wait ends on a connection error with the code of the server" {
    if (try firstUnrefusedWait(false)) |wait| {
        std.debug.print("{t} did not end on the refusal\n", .{wait});
        return error.TestUnexpectedResult;
    }
}

test "every reply wait whose send fails reads the refusal that waits unread" {
    if (try firstUnrefusedWait(true)) |wait| {
        std.debug.print("{t} did not end on the refusal\n", .{wait});
        return error.TestUnexpectedResult;
    }
}

test "the public methods name their error sets" {
    const Case = struct { f: type, set: type };
    const cases = [_]Case{
        .{ .f = @TypeOf(Client.send), .set = Client.SendError },
        .{ .f = @TypeOf(Client.cancel), .set = Client.SendError },
        .{ .f = @TypeOf(Client.generate), .set = Client.GenerateError },
        .{ .f = @TypeOf(Client.hello), .set = Client.ReplyError },
        .{ .f = @TypeOf(Client.closeSession), .set = Client.ReplyError },
        .{ .f = @TypeOf(Client.shutdown), .set = Client.ReplyError },
        .{ .f = @TypeOf(Client.collectTurn), .set = Client.CollectError },
    };
    comptime for (cases) |case| {
        const returned = @typeInfo(case.f).@"fn".return_type.?;
        std.debug.assert(@typeInfo(returned).error_union.error_set == case.set);
    };
}

test "generateWith: a text past the frame bound is refused before any frame goes out" {
    const gpa = std.testing.allocator;
    const text = try gpa.alloc(u8, protocol.generate_text_bytes_max + 1);
    defer gpa.free(text);

    @memset(text, 'a');
    // The refusal reads no field of the client, so an unset client shows that no write ran.
    var client: Client = undefined;
    try std.testing.expectError(error.TextTooLong, client.generateWith(1, text, .{
        .max_tokens = 1,
        .sampling = protocol.Sampling.greedy,
        .reseed = true,
        .think_open = true,
        .think_budget = 1,
    }));
}

test "CallCollector gathers each call body, with the Inkling name as its header" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();

    const arena = arena_state.allocator();
    const Sent = struct { channel: protocol.Channel, text: []const u8 };
    const qwen_body = "\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n" ++
        "</function>\n";
    const qwen = [_]Sent{
        .{ .channel = .content, .text = "Let me check." },
        .{ .channel = .call_tag, .text = "<tool_call>" },
        .{ .channel = .call, .text = qwen_body[0..9] },
        .{ .channel = .call, .text = qwen_body[9..] },
        .{ .channel = .call_tag, .text = "</tool_call>" },
        .{ .channel = .call, .text = "a body with no open call" },
        .{ .channel = .markup, .text = "<think>" },
    };
    var collector: CallCollector = .{ .arena = arena, .form = .qwen35_xml };
    for (qwen) |t| {
        collector.onToken(1, t.channel, t.text);
    }
    const qwen_calls = try collector.calls();
    try std.testing.expectEqual(@as(usize, 1), qwen_calls.len);
    try std.testing.expectEqualStrings(qwen_body, qwen_calls[0].body);
    try std.testing.expect(qwen_calls[0].header == null);

    const tools =
        \\[{"type": "function", "function": {"name": "get_weather",
        \\"parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]
    ;
    const parsed = try parseCall(arena, .qwen35_xml, qwen_calls[0], tools);
    try std.testing.expectEqualStrings("get_weather", parsed.name);
    try std.testing.expectEqualStrings("{\"city\":\"Paris\"}", parsed.arguments_json);
    const not_list = parseCall(arena, .qwen35_xml, qwen_calls[0], "{}");
    try std.testing.expectError(error.ToolsUnusable, not_list);

    // The Inkling header is the markup between the end of the text and the call tag.
    const inkling = [_]Sent{
        .{ .channel = .content, .text = "ok" },
        .{ .channel = .markup, .text = "" },
        .{ .channel = .markup, .text = "get_weather" },
        .{ .channel = .call_tag, .text = "" },
        .{ .channel = .call, .text = "{\"name\": \"get_weather\"}" },
        .{ .channel = .call_tag, .text = "" },
    };
    var ink: CallCollector = .{ .arena = arena, .form = .inkling_json };
    for (inkling) |t| {
        ink.onToken(1, t.channel, t.text);
    }
    const ink_calls = try ink.calls();
    try std.testing.expectEqual(@as(usize, 1), ink_calls.len);
    try std.testing.expectEqualStrings("get_weather", ink_calls[0].header.?);

    // A call past the cap is a failure that the collector keeps.
    var many: CallCollector = .{ .arena = arena, .form = .qwen35_xml };
    for (0..limits.openai_max_tool_calls + 1) |_| {
        many.onToken(1, .call_tag, "");
        many.onToken(1, .call, "x");
        many.onToken(1, .call_tag, "");
    }
    try std.testing.expectError(error.TooManyCalls, many.calls());
}
