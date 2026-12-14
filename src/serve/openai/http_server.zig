//! The OpenAI HTTP frontend as a serve-engine adapter. `serve/engine.zig` owns the batched engine.
//! This file is the transport: one task per connection over `std.http.Server`, mapping OpenAI JSON
//! to and from the engine's `Request` and `OutEvent` values. The format layer is `types.zig` and
//! `map.zig`. This file is the imperative shell.
//!
//! Comptime. Generic over the engine, so the adapter builds against any engine type.
//!
//! Request flow. A chat request becomes an ephemeral session: `session_open("")`,
//! `generate(rendered)`, `session_close`. It reaches the shared scheduler, which batches it with
//! every other in-flight request.
//!
//! Tasks. Each connection runs one task, because request and response are half-duplex here. The
//! binary transport multiplexes over two tasks instead. The one task drains the `out_q` and writes
//! the response. A slow client parks the session engine-side, and the task wakes the engine after
//! it drains. The binary writer uses the same backpressure.
//!
//! Streaming. The SSE head goes out with the first piece or at the finish. So an engine error
//! before that point can still answer with an HTTP error status. A JSON string must be valid
//! UTF-8, so `pending` holds the tail bytes of a split codepoint until the next piece of the same
//! field completes it. An error after the head becomes one error event and then the `[DONE]`
//! event, the llama.cpp shape. It never reads as a finish.
//!
//! Reply. `ReplyFold` folds the channel of each token event into the reply fields and the calls.
//! A stream sends each call whole in one delta. A call id joins a random draw of the request and
//! the index of the call, so the ids of a conversation differ. A stream with
//! `stream_options.include_usage` sends the usage chunk after the finish chunk and before the
//! `[DONE]` event.
//!
//! Stop. The fold can release a whole reply, so the reply text goes out in parts of at most
//! `limits.max_token_text_bytes`. A request with stop strings passes each part through
//! `StopMatcher` first. The matcher holds back a tail that can still start a stop string, and the
//! UTF-8 hold acts on what it releases. So no emitted byte belongs to a later match, and no chunk
//! ends inside a codepoint. A match cancels the turn, and the task drains the events up to its
//! `done`.
//!
//! Body. `body.zig` decides the body form from the raw head before any body byte moves, and reads
//! the body. The std body readers never run, so the task marks the body read for the std server
//! after it reads one. The task clears the std `expect` field, so std never sends an interim
//! reply before a refusal, and the task sends `100 Continue` itself before an accepted body.
//!
//! Close. A close over unread input sends a reset, and a reset can drop the last reply. After a
//! refusal the task shuts its send side and drops input until the end of the stream,
//! `limits.close_drain_bytes`, or `limits.close_linger_ms`. After any other end it drops the input
//! that has arrived, and the close in `taskExit` sends the end of stream. The drain lowers the
//! chance of a reset, and it does not remove it.
//!
//! Routes. Each route takes one method set. Another method on a known route gets 405 with
//! `allow`, an unknown route gets 404, and a method that std does not know gets 501. HEAD on a
//! GET route answers as GET, and std leaves out the body.
//!
//! HTTP/1.0. A connection ends after one reply, and no interim reply goes out. A whole reply
//! carries its length, and a stream ends at the close, because HTTP/1.0 has no chunked coding.
//!
//! Teardown. The task can block in `receiveHead` or while it drains its out-queue. Teardown closes
//! the queue, and `beginClose` wakes the socket at once, which ends a blocked read or write. It
//! wakes only after it claims the socket. If the task already exited and claimed it, the task
//! closes the socket itself, and a wake after that close meets a closed socket.

const std = @import("std");
const Io = std.Io;
const net = Io.net;
const Allocator = std.mem.Allocator;
const http = std.http;
const span = @import("../../core/span.zig");

const body_mod = @import("body.zig");
const engine_mod = @import("../engine.zig");
const timed_stream = @import("../timed_stream.zig");
const protocol = @import("../protocol.zig");
const chat = @import("../../core/chat.zig");
const limits = @import("../../core/limits.zig");
const types = @import("types.zig");
const map = @import("map.zig");
const chat_format = @import("../../core/chat_format.zig");
const reply_fold = @import("reply_fold.zig");
const reply_scan = @import("../reply_scan.zig");
const stop_matcher = @import("stop_matcher.zig");
const RawCodec = @import("raw_codec.zig").RawCodec;

const log = std.log.scoped(.serve_openai);

// -- constants --------------------------------------------------------------

const json_opts: std.json.Stringify.Options = .{ .emit_null_optional_fields = false };
const json_headers = [_]http.Header{.{ .name = "content-type", .value = "application/json" }};

const sse_headers = [_]http.Header{
    .{ .name = "content-type", .value = "text/event-stream" },
    .{ .name = "cache-control", .value = "no-cache" },
};

/// The body buffer of a streamed reply. A chunk waits here until the sink flushes it.
const sse_body_bytes = 4096;

const overhead_message = std.fmt.comptimePrint(
    "the chunk framing of the request body passes its bound of {d} bytes. Send larger chunks",
    .{limits.openai_max_chunk_overhead_bytes},
);

// -- types ------------------------------------------------------------------

/// One turn as the request resolved it.
const TurnInput = struct {
    rendered: []const u8,
    /// The byte ranges of `rendered` that came from the request, in the request arena.
    plain: []const chat.PlainRange,
    max_tokens: u32,
    /// The request's thinking mode leaves the block open at the end of the
    /// rendered prompt.
    think_open: bool,
    /// The think switch of the scheduler: the turn can reason. A model that opens its own blocks
    /// can reason with no open block in the prompt.
    think_on: bool,
    /// Null takes the server budget.
    think_budget: ?u32,
    /// The reply omits the reasoning text.
    exclude_reasoning: bool,
    /// A stream ends with a usage chunk.
    include_usage: bool,
    /// The stop strings of the request, in the request arena.
    stop: []const []const u8,
    tools: reply_scan.ToolsTurn,
    /// The tool values of the request, which the parse of a call reads.
    tool_specs: []const std.json.Value,
    /// The random part of the call ids of the turn.
    call_base: u64,
};

/// The text of a call id: `call_`, 16 hex digits, `_`, and an index of at most 3 digits.
const CallId = [32]u8;

/// What a reply leaves the connection in. `close` ends it after a complete reply. `refused`
/// ends it after an error reply, and the client can still be sending its request.
const Verdict = enum { keep, close, refused };

/// How the request loop of a connection ended.
const End = enum { ended, refused };

/// The routes of the server. Each route takes one method set.
const Route = enum {
    models,
    health,
    chat,

    fn of(target: []const u8) ?Route {
        if (std.mem.eql(u8, target, "/v1/models")) return .models;
        if (std.mem.eql(u8, target, "/healthz")) return .health;
        if (std.mem.eql(u8, target, "/v1/health")) return .health;
        if (std.mem.eql(u8, target, "/v1/chat/completions")) return .chat;
        return null;
    }

    fn allows(route: Route, method: http.Method) bool {
        return switch (route) {
            .models, .health => method == .GET or method == .HEAD,
            .chat => method == .POST,
        };
    }

    /// The `allow` value of a 405 reply.
    fn allowed(route: Route) []const u8 {
        return switch (route) {
            .models, .health => "GET, HEAD",
            .chat => "POST",
        };
    }
};

const ReceiveError = http.Reader.HeadError || error{ HeadInvalid, MethodUnknown };

/// The body of a request, or the refusal to send in its place.
const BodyRead = union(enum) {
    bytes: []const u8,
    refused: map.HttpError,
};

/// One task per connection. Request and response are half-duplex, so a single
/// task reads, drives the engine, and writes.
const HttpAdapter = struct {
    pub const ConnExt = struct {
        task_future: Io.Future(void) = undefined,
    };

    pub const conn_tasks: u8 = 1;
    /// An idle task blocks in the read of the next head, so a wait for it lasts the whole bound.
    /// A stop promises no HTTP reply, so teardown wakes the task at once.
    pub const has_writer = false;

    pub fn onAccept(engine: anytype, conn: anytype) bool {
        const Tasks = HttpTasks(@TypeOf(engine.*));
        conn.ext.task_future = engine.io.concurrent(Tasks.conn, .{ engine, conn }) catch {
            conn.stream.close(engine.io);
            return false;
        };
        return true;
    }

    /// Unblock the task: wake the socket. Teardown closed the queue before this call.
    pub fn beginClose(engine: anytype, conn: anytype) void {
        if (engine.claimStreamForTeardown(conn)) {
            timed_stream.wake(engine.io, conn.stream);
        }
    }

    pub fn awaitConn(engine: anytype, conn: anytype) void {
        conn.ext.task_future.await(engine.io);
    }

    /// One send that does not wait, so a client that does not read cannot stall the acceptor. The
    /// close can wait for the end of the client input, at most `limits.refuse_linger_ms`.
    pub fn refuse(io: Io, stream: *net.Stream) void {
        timed_stream.sendOnce(
            io,
            stream.*,
            "HTTP/1.1 503 Service Unavailable\r\ncontent-length: 0\r\nconnection: close\r\n\r\n",
        );
        timed_stream.closeRefused(io, stream);
    }
};

/// The response sink of a buffered chat request. It grows one arena-owned
/// string per reply field, and the JSON response carries each one whole.
const BufSink = struct {
    arena: Allocator,
    call_base: u64,
    content: std.ArrayList(u8) = .empty,
    reasoning: std.ArrayList(u8) = .empty,
    calls: std.ArrayList(types.RespToolCall) = .empty,

    fn onPiece(self: *BufSink, out: reply_fold.Out) !void {
        switch (out) {
            .content => |piece| try self.content.appendSlice(self.arena, piece),
            .reasoning => |piece| try self.reasoning.appendSlice(self.arena, piece),
            .call => |call| {
                var id_buf: CallId = undefined;
                try self.calls.append(self.arena, .{
                    .id = try self.arena.dupe(u8, callId(&id_buf, self.call_base, call.index)),
                    .function = .{ .name = call.name, .arguments = call.arguments_json },
                });
            },
        }
    }
};

/// The response sink of a streamed chat request.
const SseSink = struct {
    request: *http.Server.Request,
    id: []const u8,
    model: []const u8,
    /// An HTTP/1.0 client reads no chunked coding, so its stream ends at the close.
    close_delimited: bool,
    body_buf: [sse_body_bytes]u8 = undefined,
    body: ?http.BodyWriter = null,
    pending: [4]u8 = undefined,
    pending_len: usize = 0,
    pending_field: reply_fold.Field = .content,
    call_base: u64,

    fn onPiece(self: *SseSink, out: reply_fold.Out) !void {
        const field = std.meta.activeTag(out);
        const piece = switch (out) {
            .reasoning, .content => |text| text,
            .call => |call| return self.onCall(call),
        };
        // A think tag ends the field, so a held tail can never complete. Drop it.
        if (field != self.pending_field) {
            self.pending_len = 0;
            self.pending_field = field;
        }

        // Join the held tail and the piece, and keep any new split codepoint.
        // A piece is one part of `emit`, or a matcher release that adds the held stop prefix.
        var buf: [4 + limits.max_token_text_bytes + limits.openai_max_stop_bytes]u8 = undefined;
        std.debug.assert(piece.len <= limits.max_token_text_bytes + limits.openai_max_stop_bytes);
        @memcpy(buf[0..self.pending_len], self.pending[0..self.pending_len]);
        @memcpy(buf[self.pending_len..][0..piece.len], piece);
        const all = buf[0 .. self.pending_len + piece.len];
        const emit_len = map.completeUtf8Len(all);
        const rest = all[emit_len..];
        @memcpy(self.pending[0..rest.len], rest);
        self.pending_len = rest.len;
        if (emit_len == 0) return;

        // Send the complete part as one chunk.
        const body = try self.open();
        const delta = fieldDelta(field, all[0..emit_len]);
        try writeDelta(&body.writer, self.id, self.model, delta, null);
        // `BodyWriter.flush` sends only the connection buffer, so drain `body_buf` first.
        try body.writer.flush();
        try body.flush();
    }

    /// Send one call whole. The call ends the field of a held tail, so the tail drops.
    fn onCall(self: *SseSink, call: reply_fold.Call) !void {
        self.pending_len = 0;
        self.pending_field = .call;

        var id_buf: CallId = undefined;
        const entry = [_]types.DeltaToolCall{.{
            .index = call.index,
            .id = callId(&id_buf, self.call_base, call.index),
            .function = .{ .name = call.name, .arguments = call.arguments_json },
        }};
        const body = try self.open();
        try writeDelta(&body.writer, self.id, self.model, .{ .tool_calls = &entry }, null);
        try body.writer.flush();
        try body.flush();
    }

    /// Write the SSE head and the role chunk once. The role chunk stays
    /// unflushed, so it reaches the client together with the first token.
    fn open(self: *SseSink) !*http.BodyWriter {
        if (self.body) |*body| return body;

        assertBodyRead(self.request);
        const options: http.Server.Request.RespondOptions = if (self.close_delimited) .{
            .keep_alive = false,
            .transfer_encoding = .none,
            .extra_headers = &sse_headers,
        } else .{ .extra_headers = &sse_headers };
        self.body = try self.request.respondStreaming(
            &self.body_buf,
            .{ .respond_options = options },
        );
        const body = &self.body.?;
        try writeDelta(&body.writer, self.id, self.model, .{ .role = "assistant" }, null);
        return body;
    }
};

/// The serve engine with the OpenAI HTTP transport. The `RawCodec` carries the model metadata.
pub fn Server(comptime SessionPool: type) type {
    return engine_mod.ServeEngine(SessionPool, RawCodec, HttpAdapter);
}

fn HttpTasks(comptime Eng: type) type {
    return struct {
        const Conn = Eng.Conn;

        fn conn(engine: *Eng, c: *Conn) void {
            span.nameThread("zf-http");
            serveConn(engine, c);
            engine.taskExit(c, .reader);
        }

        fn serveConn(engine: *Eng, c: *Conn) void {
            var read_buf: [limits.openai_max_header_bytes]u8 = undefined;
            var write_buf: [16 * 1024]u8 = undefined;
            const timeout_ms = engine.io_timeout_ms;
            var sr: timed_stream.Reader = .init(c.stream, engine.io, &read_buf, timeout_ms);
            var sw: timed_stream.Writer = .init(c.stream, engine.io, &write_buf, timeout_ms);
            defer if (sr.timed_out or sw.timed_out) {
                log.debug("conn {d}: closed at the io deadline", .{engine.connId(c)});
            };

            var server = http.Server.init(&sr.interface, &sw.interface);
            // After a refusal the client can still be sending, so the task drops its input for a
            // short wait before the close. After any other end, input can stay unread: a
            // pipelined request, or the rest of a head or a body after a failed read or a failed
            // allocation. That end sends no shutdown, so the end of stream comes with the close in
            // `taskExit`, after the slot leaves `live`, and a client can connect again at once.
            switch (serveRequests(engine, c, &server)) {
                .refused => timed_stream.lingerOutput(
                    engine.io,
                    c.stream,
                    timed_stream.closeLingerMs(timeout_ms),
                ),
                .ended => timed_stream.dropArrived(engine.io, c.stream),
            }
        }

        fn serveRequests(engine: *Eng, c: *Conn, server: *http.Server) End {
            while (true) {
                var request = receiveRequest(server) catch |err| {
                    const refusal: map.HttpError = switch (err) {
                        error.HeadInvalid => .{
                            .status = 400,
                            .type = "invalid_request_error",
                            .message = "the request head is malformed",
                        },
                        error.HttpHeadersOversize => .{
                            .status = 431,
                            .type = "invalid_request_error",
                            .message = "the request head is too large",
                        },
                        error.MethodUnknown => .{
                            .status = 501,
                            .type = "invalid_request_error",
                            .message = "the request method is not implemented",
                        },
                        error.HttpConnectionClosing,
                        error.HttpRequestTruncated,
                        error.ReadFailed,
                        => return .ended,
                    };
                    respondHeadError(server.out, refusal);
                    return .refused;
                };
                const keep_asked = keepAlive(&request);
                const verdict = handleRequest(engine, c, &request) catch |err| {
                    log.debug("conn {d}: request failed: {t}", .{ engine.connId(c), err });
                    return .ended;
                };
                // The std server still waits for a next head after a reply that said
                // `connection: close`, so the task ends the connection here.
                switch (verdict) {
                    .refused => return .refused,
                    .close => return .ended,
                    .keep => if (!keep_asked) return .ended,
                }
            }
        }

        fn handleRequest(engine: *Eng, c: *Conn, request: *http.Server.Request) !Verdict {
            var arena_state = std.heap.ArenaAllocator.init(engine.gpa);
            defer arena_state.deinit();

            const arena = arena_state.allocator();

            const method = request.head.method;
            const target = stripQuery(request.head.target);
            log.debug("http: {t} {s}", .{ method, target });

            // Decide the body form before a body read moves the head bytes.
            const head_bytes = request.head_buffer;
            const form = body_mod.framing(method, request.head.version, head_bytes);
            // RFC 9110 section 15.2: a server must not send an interim reply to an HTTP/1.0 client.
            const continue_first = form != .refused and
                request.head.version == .@"HTTP/1.1" and
                body_mod.expectsContinue(head_bytes);
            request.head.expect = null;
            switch (form) {
                .refused => |r| return respondError(request, .{
                    .status = r.status(),
                    .type = "invalid_request_error",
                    .message = r.message(),
                }),
                .none, .length, .chunked => {},
            }

            // Route the request. HEAD on a GET route answers as GET, and std drops the body.
            const route = Route.of(target) orelse return respondError(
                request,
                .{ .status = 404, .type = "invalid_request_error", .message = "unknown route" },
            );
            if (!route.allows(method)) {
                return respondErrorAllow(request, .{
                    .status = 405,
                    .type = "invalid_request_error",
                    .message = "the route does not take this method",
                }, route.allowed());
            }

            return switch (route) {
                .models => respondModels(engine, request, arena),
                .health => replyWhole(request, "{\"status\":\"ok\"}"),
                .chat => handleChat(engine, c, request, arena, form, continue_first),
            };
        }

        fn handleChat(
            engine: *Eng,
            c: *Conn,
            request: *http.Server.Request,
            arena: Allocator,
            form: body_mod.Framing,
            continue_first: bool,
        ) !Verdict {
            const sp = span.begin(.http_chat);
            defer sp.end();

            // Read the request body. The framing refused a length past the cap before any read.
            const codec = engine.codec;
            const body = switch (try readBody(request, form, continue_first, arena)) {
                .bytes => |bytes| bytes,
                .refused => |he| return respondError(request, he),
            };

            // Parse the request and refuse a model that this server does not serve.
            var diag: map.Diag = .{};
            const req = map.parseChatRequest(
                arena,
                body,
                codec.default_max_tokens,
                codec.max_seq,
                &diag,
            ) catch |e| {
                return respondError(request, map.reqErrorToHttp(e, diag));
            };
            if (req.model.len > 0 and !std.mem.eql(u8, req.model, codec.model_id)) {
                return respondError(request, .{
                    .status = 404,
                    .type = "model_not_found",
                    .message = "the requested model is not served here. " ++
                        "GET /v1/models lists the served id",
                });
            }

            // Resolve the thinking mode, the rendered prompt, and the sampling.
            const forced_close = codec.think_forced_close;
            const mode = map.resolveTurn(codec.kind, req.think, forced_close) catch |e| {
                return respondError(request, map.reqErrorToHttp(e, .{}));
            };
            const tools = map.resolveTools(codec.kind, req) catch |e| {
                return respondError(request, map.reqErrorToHttp(e, .{}));
            };
            const prompt = chat.promptConversationAlloc(arena, mode.kind, .{
                .messages = req.messages,
                .tools = tools.render,
            }) catch |e| return respondError(request, map.renderErrorToHttp(e));
            const input: TurnInput = .{
                .rendered = prompt.text,
                .plain = try arena.dupe(chat.PlainRange, prompt.plain()),
                .max_tokens = req.max_tokens,
                .think_open = chat.thinkOpen(mode.kind),
                .think_on = chat.canThink(mode.kind),
                .think_budget = mode.think_budget,
                .exclude_reasoning = req.think.exclude,
                .include_usage = req.include_usage,
                .stop = req.stop,
                .tools = tools.turn,
                .tool_specs = tools.render,
                // A call id needs no secret, so a failed draw takes a fixed base.
                .call_base = drawSeed(engine.io) orelse 0,
            };
            const seed = req.sampling.seed orelse drawSeed(engine.io) orelse {
                return respondError(request, .{
                    .status = 500,
                    .type = "server_error",
                    .message = "the server has no random source for a seed. " ++
                        "Send a seed field",
                });
            };
            const sampling = map.resolveSampling(
                req.sampling,
                codec.defaults.entry(input.think_on),
                seed,
            );
            log.debug(
                "chat: {d} B body, stream={}, max_tokens {d}, kind {t}, think open {}, " ++
                    "temperature {d}, seed {d}",
                .{
                    body.len,
                    req.stream,
                    req.max_tokens,
                    mode.kind,
                    input.think_open,
                    sampling.temperature,
                    sampling.seed,
                },
            );

            // Open the session. Its open seed starts the stream, so the turn needs no reseed.
            const sid = openSession(engine, c, sampling) orelse {
                return respondError(
                    request,
                    .{ .status = 503, .type = "server_error", .message = "no free session slot" },
                );
            };
            defer closeSession(engine, c, sid);

            // Run the turn, streamed or buffered.
            var id_buf: [32]u8 = undefined;
            const id_str = std.fmt.bufPrint(&id_buf, "chatcmpl-{d}", .{sid}) catch "chatcmpl-0";

            if (req.stream) {
                return streamChat(engine, c, request, arena, sid, input, id_str);
            } else {
                return bufferChat(engine, c, request, arena, sid, input, id_str);
            }
        }

        /// Open an ephemeral session with an empty system prompt, so no prefill runs. Return its
        /// protocol id, or null when the pool is exhausted or the connection dropped.
        fn openSession(engine: *Eng, c: *Conn, sampling: protocol.Sampling) ?u32 {
            const system_prompt = engine.gpa.dupe(u8, "") catch return null;
            const id = engine.connId(c);
            engine.submitFrom(c, .{ .conn = id, .request_id = 1, .session_id = 0, .body = .{
                .session_open = .{ .sampling = sampling, .system_prompt = system_prompt },
            } }) catch {
                engine.gpa.free(system_prompt);
                return null;
            };
            while (true) {
                const ev = c.out_q.getOne(engine.io) catch return null;
                switch (ev.body) {
                    .session_opened => {
                        log.debug("session open: {d}", .{ev.session_id});
                        return ev.session_id;
                    },
                    .err => return null,
                    // Only the binary reader task produces these, in its own queue.
                    .zmtp_pong, .zmtp_error => unreachable,
                    else => {},
                }

                if (c.parked_hint.swap(false, .acq_rel)) {
                    engine.wake(engine.connId(c));
                }
            }
        }

        /// End the turn after a stop match. The scheduler then emits the `done` of the turn.
        fn cancelTurn(engine: *Eng, c: *Conn, sid: u32) !void {
            const id = engine.connId(c);
            engine.submitFrom(
                c,
                .{ .conn = id, .request_id = 4, .session_id = sid, .body = .cancel },
            ) catch return error.ConnClosed;
        }

        fn closeSession(engine: *Eng, c: *Conn, sid: u32) void {
            log.debug("session close: {d}", .{sid});
            const id = engine.connId(c);
            engine.submitFrom(
                c,
                .{ .conn = id, .request_id = 3, .session_id = sid, .body = .session_close },
            ) catch {};
        }

        const Turn = union(enum) {
            done: Done,
            failed: map.HttpError,
        };

        const Done = struct {
            n: u32,
            reasoning: u32,
            finish: []const u8,

            fn usage(done: Done, prompt_tokens: u32) types.Usage {
                return .{
                    .prompt_tokens = prompt_tokens,
                    .completion_tokens = done.n,
                    .total_tokens = prompt_tokens + done.n,
                    .completion_tokens_details = if (done.reasoning > 0) .{
                        .reasoning_tokens = done.reasoning,
                    } else null,
                };
            }
        };

        /// Submit the generate turn and drain the out-queue, handing each piece to `sink` with its
        /// reply field. The `OutEvent` already holds the token text. It wakes the engine after a
        /// drain, so a parked session resumes.
        fn runTurn(
            engine: *Eng,
            c: *Conn,
            arena: Allocator,
            sid: u32,
            input: TurnInput,
            sink: anytype,
        ) !Turn {
            // Submit the generate request.
            const text = try engine.gpa.dupe(u8, input.rendered);
            const plain = engine.gpa.dupe(chat.PlainRange, input.plain) catch |e| {
                engine.gpa.free(text);
                return e;
            };
            const id = engine.connId(c);
            engine.submitFrom(c, .{ .conn = id, .request_id = 2, .session_id = sid, .body = .{
                .generate = .{
                    .max_tokens = input.max_tokens,
                    .sampling = null,
                    .text = text,
                    .plain = plain,
                    .think_open = input.think_on,
                    .think_budget = input.think_budget,
                    .tools = input.tools,
                },
            } }) catch {
                engine.gpa.free(text);
                engine.gpa.free(plain);
                return error.SubmitFailed;
            };

            // Drain the events until the turn ends. A stop match cancels the turn, and the events
            // up to its `done` then drop.
            const fold_tools: ?reply_fold.Tools = if (input.tools.on) .{
                .format = chat_format.formatOf(engine.codec.kind),
                .specs = input.tool_specs,
                .arena = arena,
            } else null;
            var fold: reply_fold.ReplyFold = .init(.{
                .exclude_reasoning = input.exclude_reasoning,
                .tools = fold_tools,
            });
            var matcher: stop_matcher.StopMatcher = .init(input.stop);
            var stopped = false;
            while (true) {
                const ev = c.out_q.getOne(engine.io) catch return error.ConnClosed;
                // A buffered reply writes nothing before the end, so only a probe sees a hang-up.
                // A streamed reply sees it as a write error. The `done` completes the reply, so
                // the probe skips it, and a client that closed its send side still gets it.
                const probe = @TypeOf(sink) == *BufSink and ev.body != .done;
                if (probe and timed_stream.peerClosed(engine.io, c.stream)) {
                    log.debug("turn: session {d}, the client hung up", .{sid});
                    return error.ConnClosed;
                }

                switch (ev.body) {
                    // The scheduler emits the terminal EOS token. OpenAI content omits it, and
                    // only a call that it closes reads it.
                    .token => |t| {
                        const eos = t.token_id == engine.codec.eos_id;
                        const fed = !stopped and (!eos or t.channel == .call_tag);
                        const piece = if (eos) "" else t.text[0..t.text_len];
                        const out = if (fed) try fold.feed(t.channel, piece) else null;
                        if (out) |o| {
                            if (try emit(sink, &matcher, input.stop.len > 0, o)) {
                                stopped = true;
                                try cancelTurn(engine, c, sid);
                            }
                        }
                    },
                    .done => |d| {
                        log.debug(
                            "turn: session {d}, {d} tokens, finish {t}, stop matched {}",
                            .{ sid, d.gen_tokens, d.finish_reason, stopped },
                        );
                        // The fold releases its held text before the finish reads its calls.
                        // After a stop match the text drops, as the events after it do.
                        var releases: u32 = 0;
                        while (try fold.release()) |out| {
                            releases += 1;
                            std.debug.assert(releases <= 1);
                            if (!stopped) {
                                stopped = try emit(sink, &matcher, input.stop.len > 0, out);
                            }
                        }

                        // A held tail that no stop string completed belongs to the reply.
                        if (!stopped and input.stop.len > 0) {
                            const rest = matcher.finish();
                            if (rest.len > 0) {
                                try sink.onPiece(.{ .content = rest });
                            }
                        }

                        return .{
                            .done = .{
                                .n = d.gen_tokens,
                                .reasoning = d.reasoning_tokens,
                                .finish = fold.finishReason(d.finish_reason, stopped),
                            },
                        };
                    },
                    .err => |e| {
                        const detail = e.detail[0..e.detail_len];
                        return .{ .failed = try turnError(engine, arena, e.code, detail, input) };
                    },
                    // Only the binary reader task produces these, in its own queue.
                    .zmtp_pong, .zmtp_error => unreachable,
                    else => {}, // session_closed from a prior turn, etc.
                }

                if (c.parked_hint.swap(false, .acq_rel)) {
                    engine.wake(engine.connId(c));
                }
            }
        }

        fn bufferChat(
            engine: *Eng,
            c: *Conn,
            request: *http.Server.Request,
            arena: Allocator,
            sid: u32,
            input: TurnInput,
            id_str: []const u8,
        ) !Verdict {
            // Run the turn into a buffer.
            var sink: BufSink = .{ .arena = arena, .call_base = input.call_base };
            const turn = switch (try runTurn(engine, c, arena, sid, input, &sink)) {
                .done => |d| d,
                .failed => |he| return respondError(request, he),
            };

            // Build the response.
            const reasoning: ?[]const u8 = if (sink.reasoning.items.len > 0)
                sink.reasoning.items
            else
                null;
            const message: types.RespMessage = .{
                .content = sink.content.items,
                .reasoning_content = reasoning,
                .reasoning = reasoning,
                .tool_calls = if (sink.calls.items.len > 0) sink.calls.items else null,
            };
            const resp: types.ChatResponse = .{
                .id = id_str,
                .model = engine.codec.model_id,
                .choices = &.{.{ .message = message, .finish_reason = turn.finish }},
                .usage = turn.usage(countPrompt(engine, input)),
            };

            // Send the reply with its length, which every HTTP version reads.
            return replyWhole(request, try std.json.Stringify.valueAlloc(arena, resp, json_opts));
        }

        /// Stream a chat reply. An error after the head becomes an error event.
        fn streamChat(
            engine: *Eng,
            c: *Conn,
            request: *http.Server.Request,
            arena: Allocator,
            sid: u32,
            input: TurnInput,
            id_str: []const u8,
        ) !Verdict {
            var sink: SseSink = .{
                .request = request,
                .id = id_str,
                .model = engine.codec.model_id,
                .close_delimited = request.head.version == .@"HTTP/1.0",
                .call_base = input.call_base,
            };
            const after: Verdict = if (sink.close_delimited) .close else .keep;
            switch (try runTurn(engine, c, arena, sid, input, &sink)) {
                .done => |turn| {
                    const usage: ?types.Usage = if (input.include_usage)
                        turn.usage(countPrompt(engine, input))
                    else
                        null;
                    const body = try sink.open();
                    const model = engine.codec.model_id;
                    try writeStreamEnd(&body.writer, id_str, model, turn.finish, usage);
                    try body.end();
                    return after;
                },
                .failed => |he| {
                    const body = if (sink.body) |*b| b else return respondError(request, he);
                    try writeErrorEvent(&body.writer, he);
                    try body.end();
                    return after;
                },
            }
        }

        fn respondModels(engine: *Eng, request: *http.Server.Request, arena: Allocator) !Verdict {
            const data = [_]types.ModelEntry{.{ .id = engine.codec.model_id }};
            const list: types.ModelsList = .{ .data = &data };
            return replyWhole(request, try std.json.Stringify.valueAlloc(arena, list, json_opts));
        }

        /// Prompt-token count for `usage`: re-tokenize the rendered prompt. This costs little next
        /// to a decode, and it keeps the count exact without a path back through the wire.
        fn countPrompt(engine: *Eng, input: TurnInput) u32 {
            const ids = engine.codec.turnTokens(
                engine.gpa,
                .open_first,
                input.rendered,
                input.plain,
                false,
            ) catch return 0;
            defer engine.gpa.free(ids);

            return @intCast(ids.len);
        }

        /// The session opens empty, so its window is `max_seq` and the refused turn is the whole
        /// rendered prompt. The detail lives in the event, so the error takes a copy.
        fn turnError(
            engine: *Eng,
            arena: Allocator,
            code: protocol.ErrorCode,
            detail: []const u8,
            input: TurnInput,
        ) !map.HttpError {
            if (code == .turn_too_long) {
                const n_prompt = countPrompt(engine, input);
                return map.exceedContextError(arena, n_prompt, engine.codec.max_seq);
            }

            return map.turnRefusal(code, try arena.dupe(u8, detail));
        }
    };
}

// -- helpers ----------------------------------------------------------------

/// Send one output of the fold to `sink`. A stop string matches the reply text, and never
/// the reasoning or a call. True when a stop string matched.
fn emit(
    sink: anytype,
    matcher: *stop_matcher.StopMatcher,
    stops_on: bool,
    out: reply_fold.Out,
) !bool {
    if (out != .content) {
        try sink.onPiece(out);
        return false;
    }

    // A release can hold a whole reply, and the stream sink and the matcher take one token text.
    var rest = out.content;
    while (rest.len > 0) {
        const n = @min(rest.len, limits.max_token_text_bytes);
        const part = rest[0..n];
        rest = rest[n..];
        if (!stops_on) {
            try sink.onPiece(.{ .content = part });
            continue;
        }

        const cut = matcher.feed(part);
        if (cut.text.len > 0) {
            try sink.onPiece(.{ .content = cut.text });
        }
        if (cut.stopped) return true;
    }
    return false;
}

/// Read the body that `form` declares. The std body reader never runs, so the std server state
/// moves to `ready` here, and the next head reads as after a std body read.
fn readBody(
    request: *http.Server.Request,
    form: body_mod.Framing,
    continue_first: bool,
    arena: Allocator,
) !BodyRead {
    const in = request.server.reader.in;
    const short: map.HttpError = .{
        .status = 400,
        .type = "invalid_request_error",
        .message = "the request body ended before its declared end",
    };
    const result: BodyRead = switch (form) {
        .refused => unreachable,
        .none => .{ .bytes = "" },
        .length => |n| read: {
            if (continue_first) {
                try sendContinue(request);
            }
            const bytes = try arena.alloc(u8, n);
            in.readSliceAll(bytes) catch |err| switch (err) {
                error.EndOfStream => break :read .{ .refused = short },
                error.ReadFailed => return error.BodyReadFailed,
            };
            break :read .{ .bytes = bytes };
        },
        .chunked => read: {
            if (continue_first) {
                try sendContinue(request);
            }
            const bytes = body_mod.readChunked(in, arena) catch |err| switch (err) {
                error.ReadFailed => return error.BodyReadFailed,
                error.OutOfMemory => return error.OutOfMemory,
                error.Truncated => break :read .{ .refused = short },
                error.TooLarge => break :read .{ .refused = .{
                    .status = 413,
                    .type = "invalid_request_error",
                    .message = "request body too large",
                } },
                error.OverheadTooLarge => break :read .{ .refused = .{
                    .status = 413,
                    .type = "invalid_request_error",
                    .message = overhead_message,
                } },
                error.SizeInvalid,
                error.ExtensionTooLong,
                error.ExtensionInvalid,
                error.TrailerInvalid,
                error.LineEndInvalid,
                error.DataEndInvalid,
                error.TrailerTooLong,
                => break :read .{ .refused = .{
                    .status = 400,
                    .type = "invalid_request_error",
                    .message = "the chunked framing of the request body is malformed",
                } },
            };
            break :read .{ .bytes = bytes };
        },
    };
    request.server.reader.state = .ready;
    return result;
}

/// The interim reply of `Expect: 100-continue`, sent before the task reads an accepted body.
fn sendContinue(request: *http.Server.Request) !void {
    const out = request.server.out;
    try out.writeAll("HTTP/1.1 100 Continue\r\n\r\n");
    try out.flush();
}

/// Answer a head that the std parser refused. No `Request` exists, so the reply is written whole.
fn respondHeadError(w: *Io.Writer, e: map.HttpError) void {
    log.debug("http error {d}: {s}", .{ e.status, e.message });
    var json_buf: [512]u8 = undefined;
    var json: Io.Writer = .fixed(&json_buf);
    std.json.Stringify.value(map.errorObject(e), json_opts, &json) catch return;
    const phrase = statusEnum(e.status).phrase() orelse "";
    w.print(
        "HTTP/1.1 {d} {s}\r\ncontent-type: application/json\r\ncontent-length: {d}\r\n" ++
            "connection: close\r\n\r\n{s}",
        .{ e.status, phrase, json.end, json.buffered() },
    ) catch return;
    w.flush() catch {};
}

/// Draw a seed from the secure source, so equal sampled requests differ.
/// Null refuses the request. The server never falls back to a fixed seed.
fn drawSeed(io: Io) ?u64 {
    var bytes: [8]u8 = undefined;
    io.randomSecure(&bytes) catch return null;
    return std.mem.readInt(u64, &bytes, .little);
}

/// The end of a stream: the finish chunk, the usage chunk when the request asks for it, and the
/// `[DONE]` event. A client reads the stream up to `[DONE]`, so the usage chunk comes before it.
fn writeStreamEnd(
    w: *Io.Writer,
    id: []const u8,
    model: []const u8,
    finish: []const u8,
    usage: ?types.Usage,
) Io.Writer.Error!void {
    try writeDelta(w, id, model, .{}, finish);
    if (usage) |u| {
        try writeChunk(w, .{ .id = id, .model = model, .choices = &.{}, .usage = u });
    }
    try w.writeAll("data: [DONE]\n\n");
}

fn writeErrorEvent(w: *Io.Writer, e: map.HttpError) Io.Writer.Error!void {
    try w.writeAll("data: ");
    try std.json.Stringify.value(map.errorObject(e), json_opts, w);
    try w.writeAll("\n\ndata: [DONE]\n\n");
}

fn writeDelta(
    w: *Io.Writer,
    id: []const u8,
    model: []const u8,
    delta: types.Delta,
    finish: ?[]const u8,
) Io.Writer.Error!void {
    try writeChunk(w, .{
        .id = id,
        .model = model,
        .choices = &.{.{ .delta = delta, .finish_reason = finish }},
    });
}

fn writeChunk(w: *Io.Writer, chunk: types.ChatChunk) Io.Writer.Error!void {
    try w.writeAll("data: ");
    try std.json.Stringify.value(chunk, json_opts, w);
    try w.writeAll("\n\n");
}

/// The delta of one reply piece. The reasoning text goes under both of its names.
fn fieldDelta(field: reply_fold.Field, text: []const u8) types.Delta {
    return switch (field) {
        .reasoning => .{ .reasoning_content = text, .reasoning = text },
        .content => .{ .content = text },
        // A call goes out whole in `SseSink.onCall`.
        .call => unreachable,
    };
}

fn callId(buf: *CallId, base: u64, index: u8) []const u8 {
    return std.fmt.bufPrint(buf, "call_{x:0>16}_{d}", .{ base, index }) catch unreachable;
}

fn stripQuery(target: []const u8) []const u8 {
    return if (std.mem.findScalar(u8, target, '?')) |i| target[0..i] else target;
}

fn respondError(request: *http.Server.Request, e: map.HttpError) !Verdict {
    return respondErrorAllow(request, e, null);
}

/// Send an error reply with its length and `connection: close`. A 405 names the methods of its
/// route in `allow`.
fn respondErrorAllow(request: *http.Server.Request, e: map.HttpError, allow: ?[]const u8) !Verdict {
    log.debug("http error {d}: {s}", .{ e.status, e.message });
    var json_buf: [1024]u8 = undefined;
    var json: Io.Writer = .fixed(&json_buf);
    try std.json.Stringify.value(map.errorObject(e), json_opts, &json);
    const allow_header: http.Header = .{ .name = "allow", .value = allow orelse "" };
    const with_allow = [_]http.Header{ json_headers[0], allow_header };
    try request.respond(json.buffered(), .{
        .status = statusEnum(e.status),
        .keep_alive = false,
        .extra_headers = if (allow == null) &json_headers else &with_allow,
    });
    return .refused;
}

/// Send a whole reply with its length. It keeps the connection when the client asked for that
/// on HTTP/1.1.
fn replyWhole(request: *http.Server.Request, content: []const u8) !Verdict {
    assertBodyRead(request);
    try request.respond(content, .{
        .keep_alive = keepAlive(request),
        .extra_headers = &json_headers,
    });
    return .keep;
}

/// A reply to a method with a body comes after `readBody`. Otherwise the std server reads the
/// body itself with its own decoder before it keeps the connection.
fn assertBodyRead(request: *const http.Server.Request) void {
    if (request.head.method.requestHasBody()) {
        std.debug.assert(request.server.reader.state == .ready);
    }
}

/// True when the connection stays open after the reply. An HTTP/1.0 connection ends after one
/// reply, so its replies need no keep-alive form.
fn keepAlive(request: *const http.Server.Request) bool {
    return request.head.keep_alive and request.head.version == .@"HTTP/1.1";
}

/// Read one head and parse it, as `http.Server.receiveHead` does, but keep the parse error, so
/// an unknown method gets its own status.
fn receiveRequest(server: *http.Server) ReceiveError!http.Server.Request {
    const head_buffer = try server.reader.receiveHead();
    const head = http.Server.Request.Head.parse(head_buffer) catch |err| return switch (err) {
        error.UnknownHttpMethod => error.MethodUnknown,
        else => error.HeadInvalid,
    };
    return .{ .server = server, .head_buffer = head_buffer, .head = head };
}

fn statusEnum(code: u16) http.Status {
    return switch (code) {
        400 => .bad_request,
        404 => .not_found,
        405 => .method_not_allowed,
        413 => .payload_too_large,
        417 => .expectation_failed,
        431 => .request_header_fields_too_large,
        500 => .internal_server_error,
        501 => .not_implemented,
        503 => .service_unavailable,
        else => .bad_request,
    };
}

// -- tests ------------------------------------------------------------------

test "writeErrorEvent: one error event in the llama.cpp shape, then the end event" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();

    const overflow = try map.exceedContextError(arena_state.allocator(), 130, 128);

    var buf: [512]u8 = undefined;
    var w: Io.Writer = .fixed(&buf);
    try writeErrorEvent(&w, overflow);
    const want_open =
        \\data: {"error":{"code":400,
    ;
    const want_message =
        \\"message":"the request of 130 tokens exceeds the context of 128 tokens",
    ;
    const want_rest =
        \\"type":"exceed_context_size_error","n_prompt_tokens":130,"n_ctx":128}}
        \\
        \\data: [DONE]
        \\
        \\
    ;
    try std.testing.expectEqualStrings(want_open ++ want_message ++ want_rest, w.buffered());
}

test "the reply fields: the reasoning goes under both names and vanishes when null" {
    var buf: [512]u8 = undefined;
    var w: Io.Writer = .fixed(&buf);
    const split: types.RespMessage = .{
        .content = "A.",
        .reasoning_content = "R.",
        .reasoning = "R.",
    };
    try std.json.Stringify.value(split, json_opts, &w);
    try std.testing.expectEqualStrings(
        "{\"role\":\"assistant\",\"content\":\"A.\",\"reasoning_content\":\"R.\"," ++
            "\"reasoning\":\"R.\"}",
        w.buffered(),
    );

    w = .fixed(&buf);
    const plain: types.RespMessage = .{ .content = "A." };
    try std.json.Stringify.value(plain, json_opts, &w);
    try std.testing.expectEqualStrings("{\"role\":\"assistant\",\"content\":\"A.\"}", w.buffered());

    w = .fixed(&buf);
    try std.json.Stringify.value(fieldDelta(.reasoning, "r"), json_opts, &w);
    try std.testing.expectEqualStrings(
        "{\"reasoning_content\":\"r\",\"reasoning\":\"r\"}",
        w.buffered(),
    );

    w = .fixed(&buf);
    try std.json.Stringify.value(fieldDelta(.content, "c"), json_opts, &w);
    try std.testing.expectEqualStrings("{\"content\":\"c\"}", w.buffered());
}

test "writeStreamEnd: the finish chunk, then the usage chunk, then the end event" {
    const usage: types.Usage = .{
        .prompt_tokens = 5,
        .completion_tokens = 7,
        .total_tokens = 12,
        .completion_tokens_details = .{ .reasoning_tokens = 3 },
    };
    const head = "data: {\"id\":\"c\",\"object\":\"chat.completion.chunk\",\"created\":0,";
    const finish = head ++ "\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{}," ++
        "\"finish_reason\":\"stop\"}]}\n\n";
    const usage_chunk = head ++ "\"model\":\"m\",\"choices\":[],\"usage\":{\"prompt_tokens\":5," ++
        "\"completion_tokens\":7,\"total_tokens\":12," ++
        "\"completion_tokens_details\":{\"reasoning_tokens\":3}}}\n\n";
    const done = "data: [DONE]\n\n";

    var buf: [1024]u8 = undefined;
    var w: Io.Writer = .fixed(&buf);
    try writeStreamEnd(&w, "c", "m", "stop", usage);
    try std.testing.expectEqualStrings(finish ++ usage_chunk ++ done, w.buffered());

    // A request that does not ask for the usage gets no usage chunk.
    w = .fixed(&buf);
    try writeStreamEnd(&w, "c", "m", "length", null);
    try std.testing.expect(std.mem.find(u8, w.buffered(), "usage") == null);
    try std.testing.expect(std.mem.endsWith(u8, w.buffered(), "}\n\n" ++ done));
}

test "emit: a streamed call that stays open goes out as content parts that join to its text" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();

    const arena = arena_state.allocator();
    var in: Io.Reader = .fixed("GET /v1/chat/completions HTTP/1.0\r\n\r\n");
    var out: Io.Writer.Allocating = .init(arena);
    var server = http.Server.init(&in, &out.writer);
    var request = try receiveRequest(&server);
    var sink: SseSink = .{
        .request = &request,
        .id = "c",
        .model = "m",
        .close_delimited = true,
        .call_base = 0,
    };

    // A two-byte codepoint and the odd open tag put the part cuts inside codepoints.
    var fold: reply_fold.ReplyFold = .init(.{
        .tools = .{ .format = &chat_format.qwen35, .specs = &.{}, .arena = arena },
    });
    var matcher: stop_matcher.StopMatcher = .init(&.{});
    const body = "\u{e9}" ** 600;
    comptime std.debug.assert(body.len > 4 * limits.max_token_text_bytes);
    try std.testing.expect(try fold.feed(.call_tag, "<tool_call>") == null);
    var piece_start: usize = 0;
    while (piece_start < body.len) : (piece_start += limits.max_token_text_bytes) {
        const piece_end = @min(body.len, piece_start + limits.max_token_text_bytes);
        try std.testing.expect(try fold.feed(.call, body[piece_start..piece_end]) == null);
    }

    const released = (try fold.release()).?;
    try std.testing.expect(released == .content);
    try std.testing.expect(!try emit(&sink, &matcher, false, released));
    try std.testing.expect(try fold.release() == null);

    const Chunk = struct {
        choices: []const struct { delta: struct { content: ?[]const u8 = null } },
    };
    const head_end = "\r\n\r\n";
    const written = out.written();
    const events_start = std.mem.find(u8, written, head_end).? + head_end.len;
    var text: std.ArrayList(u8) = .empty;
    var events = std.mem.splitSequence(u8, written[events_start..], "\n\n");
    while (events.next()) |event| {
        if (event.len == 0) continue;

        try std.testing.expect(std.mem.startsWith(u8, event, "data: "));
        const chunk = try std.json.parseFromSliceLeaky(
            Chunk,
            arena,
            event["data: ".len..],
            .{ .ignore_unknown_fields = true },
        );
        const content = chunk.choices[0].delta.content orelse continue;
        try std.testing.expect(content.len <= limits.max_token_text_bytes);
        try text.appendSlice(arena, content);
    }
    try std.testing.expectEqualStrings("<tool_call>" ++ body, text.items);
}
