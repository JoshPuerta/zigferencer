//! The binary wire protocol as a serve-engine adapter. `serve/engine.zig` owns the engine thread,
//! queues, sink, and connection lifecycle. This file supplies the binary transport: two tasks per
//! connection. A frame reader decodes `protocol.zig` into `Request` values, and a frame writer
//! encodes `OutEvent` values back. The connection uses ZMTP 3.x: the server answers a DEALER peer
//! as a ROUTER, and one ZMTP message carries one `protocol.zig` frame.
//!
//! Comptime. Generic over the engine and the codec, so the adapter builds against any engine type.
//!
//! Task roots. `io.concurrent` builds an argument tuple for the function it spawns, and it cannot
//! do that for an `anytype` parameter. So the spawned reader and writer live in a struct keyed on
//! the engine type (`BinaryTasks`). The helpers they call (`readerLoop`, `fatalFrame`) stay
//! `anytype`, because a caller invokes them and no spawn takes them.
//!
//! Handshake order. ZMTP lets each peer send its greeting and READY before it reads those of the
//! other peer. So the writer and the reader need no new synchronization.
//!
//! Loopback tests. They drive the whole adapter over 127.0.0.1: accept, frame decode, the queues,
//! the engine loop, the writer, and the shutdown handshake. The fake model is the scheduler tests'
//! one. Its chain is `next = (token + 1) % 8`, its codec maps `byte % 8`, a piece is '0' + id, and
//! eos is 7. A test skips when the sandbox forbids a loopback bind.

const std = @import("std");
const Io = std.Io;
const net = Io.net;
const Allocator = std.mem.Allocator;
const protocol = @import("protocol.zig");
const span = @import("../core/span.zig");
const zmtp = @import("zmtp.zig");
const event = @import("event.zig");
const engine_mod = @import("engine.zig");
const timed_stream = @import("timed_stream.zig");
const Request = event.Request;
const OutEvent = event.OutEvent;

const log = std.log.scoped(.serve);

// -- constants --------------------------------------------------------------

/// One frame head plus the largest body the server sends. The PONG and ERROR command bodies are
/// smaller than that body.
const writer_frame_bytes: usize = zmtp.long_head_bytes + protocol.max_server_frame_bytes;

// -- types ------------------------------------------------------------------

/// Where to bind: TCP or a unix socket.
pub const Transport = engine_mod.Endpoint;

/// The reader maps these errors to a silent close or to a ZMTP ERROR.
const HandshakeError = Io.Reader.Error || zmtp.Error || error{ReadyExpected};

/// Two tasks per connection (reader + writer) over `protocol.zig` frames.
const BinaryAdapter = struct {
    pub const ConnExt = struct {
        /// One ZMTP message body: the 20-byte header and the payload.
        payload_buf: [zmtp.max_message_bytes]u8 = undefined,
        reader_future: Io.Future(void) = undefined,
        writer_future: Io.Future(void) = undefined,
    };

    pub const conn_tasks: u8 = 2;
    /// Teardown waits for the writer, so the writer sends the events that its closed queue holds.
    pub const has_writer = true;

    /// Spawn the writer then the reader, and store their futures in `conn.ext`. A spawn failure
    /// leaves the stream closed and returns false, so the engine reclaims the slot.
    pub fn onAccept(engine: anytype, conn: anytype) bool {
        log.debug("accept: conn {d}", .{engine.connId(conn)});
        const Tasks = BinaryTasks(@TypeOf(engine.*));
        conn.ext.writer_future = engine.io.concurrent(Tasks.writer, .{ engine, conn }) catch {
            conn.stream.close(engine.io);
            return false;
        };
        conn.ext.reader_future = engine.io.concurrent(Tasks.reader, .{ engine, conn }) catch {
            // The writer is up, so close its queue and let it wake the socket.
            engine.closeOutput(conn);
            conn.ext.writer_future.await(engine.io);
            conn.stream.close(engine.io);
            return false;
        };
        return true;
    }

    /// Wake the socket after the writer exit or the close deadline. A writer blocked on a client
    /// that does not read and a reader blocked on a silent client then return at once.
    pub fn beginClose(engine: anytype, conn: anytype) void {
        log.debug("close: conn {d}", .{engine.connId(conn)});
        if (engine.claimStreamForTeardown(conn)) {
            timed_stream.wake(engine.io, conn.stream);
        }
    }

    pub fn awaitConn(engine: anytype, conn: anytype) void {
        conn.ext.reader_future.await(engine.io);
        conn.ext.writer_future.await(engine.io);
    }

    /// Sends the greeting and READY of the ROUTER side, then the refusal as one message, in one
    /// send that does not wait, and closes. A silent peer holds the acceptor at most for the
    /// linger of `timed_stream.closeRefused`.
    pub fn refuse(io: Io, stream: *net.Stream) void {
        log.debug("refuse: connection slots full", .{});
        const ev = OutEvent.fail(0, 0, .connections_exhausted, "connection slots full");
        var frame: [writer_frame_bytes]u8 = undefined;
        var bytes: [zmtp.greeting_bytes + 2 * writer_frame_bytes]u8 = undefined;
        var w: Io.Writer = .fixed(&bytes);
        send: {
            writeOpening(&w, &frame) catch break :send;
            writeEvent(&w, &frame, &ev) catch break :send;
            timed_stream.sendOnce(io, stream.*, w.buffered());
        }

        timed_stream.closeRefused(io, stream);
    }
};

/// The serve engine with the binary transport.
pub fn Server(comptime SessionPool: type, comptime CodecT: type) type {
    return engine_mod.ServeEngine(SessionPool, CodecT, BinaryAdapter);
}

/// The per-connection task roots, concrete over the engine type.
fn BinaryTasks(comptime Eng: type) type {
    return struct {
        fn reader(engine: *Eng, conn: *Eng.Conn) void {
            span.nameThread("zf-read");
            readerLoop(engine, conn);
            engine.taskExit(conn, .reader);
        }

        fn writer(engine: *Eng, conn: *Eng.Conn) void {
            span.nameThread("zf-write");
            var write_buf: [4096]u8 = undefined;
            const timeout_ms = engine.io_timeout_ms;
            var w: timed_stream.Writer = .init(conn.stream, engine.io, &write_buf, timeout_ms);
            defer if (w.timed_out) {
                log.debug("write: conn {d} closed at the io deadline", .{engine.connId(conn)});
            };

            var frame: [writer_frame_bytes]u8 = undefined;
            if (sendOpening(engine, conn, &w.interface, &frame)) {
                while (sendNextEvent(engine, conn, &w.interface, &frame)) {}
            }

            endWriter(engine, conn);
            engine.taskExit(conn, .writer);
        }
    };
}

// -- helpers ----------------------------------------------------------------

/// The first pass of the writer: the greeting and READY. False ends the writer.
fn sendOpening(engine: anytype, conn: anytype, w: *Io.Writer, frame: *[writer_frame_bytes]u8) bool {
    writeOpening(w, frame) catch return false;
    w.flush() catch return false;
    log.debug("handshake: conn {d} sent greeting and READY", .{engine.connId(conn)});
    return true;
}

/// One pass of the writer: one event from the out-queue to the stream. False ends the writer: the
/// queue is closed and empty, or a write failed.
fn sendNextEvent(
    engine: anytype,
    conn: anytype,
    w: *Io.Writer,
    frame: *[writer_frame_bytes]u8,
) bool {
    const ev = conn.out_q.getOne(engine.io) catch return false;
    const sp = span.begin(.socket_write);
    defer sp.end();

    writeEvent(w, frame, &ev) catch return false;
    w.flush() catch return false;
    if (conn.parked_hint.swap(false, .acq_rel)) {
        engine.wake(engine.connId(conn));
    }

    return true;
}

/// The writer after its loop, on any exit. In a stop, where late input drops an unread reply, it
/// lingers in place of its wake: until the end of the input, the byte cap, the stop deadline, or
/// the teardown wake. The wake of teardown then ends the reader.
fn endWriter(engine: anytype, conn: anytype) void {
    std.debug.assert(!conn.writer_exited.isSet());
    if (timed_stream.late_input_drops_reply and engine.stopping.load(.acquire)) {
        conn.writer_lingers.store(true, .release);
        if (!timed_stream.lingerUntil(engine.io, conn.stream, engine.stop_deadline)) {
            log.debug("write: conn {d}, the stop linger ended before the end of the input", .{
                engine.connId(conn),
            });
        }
        return;
    }

    timed_stream.wake(engine.io, conn.stream);
}

/// Wait for the first byte of the next frame. False ends the reader: a closed socket, or the
/// deadline of a connection that holds no session and no request. A connection that holds one
/// waits again, because a client can hold a session with no traffic. So the loop has no bound.
fn awaitFrame(engine: anytype, conn: anytype, r: *timed_stream.Reader) bool {
    while (true) {
        _ = r.interface.peekByte() catch {
            if (!r.timed_out) return false;
            if (engine.connIdle(conn)) return false;

            r.timed_out = false;
            continue;
        };
        return true;
    }
}

fn readerLoop(engine: anytype, conn: anytype) void {
    // Read the peer handshake, or refuse it with a ZMTP ERROR.
    var read_buf: [4096]u8 = undefined;
    var r: timed_stream.Reader = .init(conn.stream, engine.io, &read_buf, engine.io_timeout_ms);
    defer if (r.timed_out) {
        log.debug("read: conn {d} closed at the io deadline", .{engine.connId(conn)});
    };

    const peer = readHandshake(&r.interface, &conn.ext.payload_buf) catch |e| {
        const reason: []const u8 = switch (e) {
            error.ReadFailed, error.EndOfStream => return,
            // A peer that is not ZMTP 3 cannot read an ERROR command.
            error.BadSignature, error.UnsupportedVersion => {
                const id = engine.connId(conn);
                log.debug("handshake: conn {d} closed on the greeting, {t}", .{ id, e });
                return;
            },
            error.MechanismUnsupported => "NULL only",
            error.PeerTypeRefused => "DEALER only",
            error.ReadyExpected, error.Malformed, error.MessageTooLarge => "READY expected",
        };

        return fatalHandshake(engine, conn, reason);
    };
    log.debug("handshake: conn {d} accepted peer type '{s}'", .{ engine.connId(conn), peer });

    // Read one frame per pass. A command body holds at most `zmtp.max_ready_bytes`, and a message
    // at most `zmtp.max_message_bytes`.
    while (true) {
        if (!awaitFrame(engine, conn, &r)) return;

        const head = zmtp.readFrameHead(&r.interface) catch |e| switch (e) {
            error.ReadFailed, error.EndOfStream => return,
            else => return fatalFrame(engine, conn, .malformed_frame, "bad frame head"),
        };
        // The span starts after the frame head, so it holds no idle wait.
        const sp = span.begin(.socket_read);
        defer sp.end();

        // Answer a PING, and ignore the other commands.
        if (head.command) {
            if (head.size > zmtp.max_ready_bytes) {
                return fatalFrame(engine, conn, .frame_too_large, "command too large");
            }

            const body = conn.ext.payload_buf[0..@intCast(head.size)];
            r.interface.readSliceAll(body) catch return;
            const command = zmtp.decodeCommand(body) catch return fatalFrame(
                engine,
                conn,
                .malformed_frame,
                "bad command",
            );
            switch (command) {
                // A full queue holds the reader here until the writer drains.
                .ping => |ping| conn.out_q.putOne(
                    engine.io,
                    OutEvent.zmtpPong(ping.context),
                ) catch return,
                .ready, .pong, .err, .other => {},
            }

            continue;
        }

        // Read one whole message and check its header.
        if (head.more or head.size < protocol.header_bytes) {
            return fatalFrame(engine, conn, .malformed_frame, "not one frame");
        }
        if (head.size > zmtp.max_message_bytes) {
            return fatalFrame(engine, conn, .frame_too_large, "message too large");
        }

        const message = conn.ext.payload_buf[0..@intCast(head.size)];
        r.interface.readSliceAll(message) catch return;
        const h = protocol.decodeHeader(message[0..protocol.header_bytes]) catch |e| {
            if (e == error.BadVersion) return refuseVersion(engine, conn, message);
            return fatalFrame(engine, conn, decodeErrorCode(e), @errorName(e));
        };
        const payload = message[protocol.header_bytes..];
        if (h.payload_len != payload.len) {
            return fatalFrame(engine, conn, .malformed_frame, "payload_len mismatch");
        }

        // Decode the payload and hand the request to the engine.
        const msg = protocol.decodeClientPayload(h.msg_type, payload) catch |e| {
            return fatalFrame(engine, conn, decodeErrorCode(e), @errorName(e));
        };
        const req = toRequest(engine.gpa, engine.connId(conn), h, msg) catch |err| {
            log.debug("conn {d}: request failed: {t}", .{ engine.connId(conn), err });
            return;
        };
        engine.submitFrom(conn, req) catch {
            engine_mod.freeRequestText(engine.gpa, req);
            return;
        };
    }
}

/// Reads the peer greeting and READY, which hold at most `zmtp.greeting_bytes`, one frame head,
/// and `zmtp.max_ready_bytes`. Returns the peer socket type, which borrows `body_buf`.
fn readHandshake(r: *Io.Reader, body_buf: []u8) HandshakeError![]const u8 {
    std.debug.assert(body_buf.len >= zmtp.max_ready_bytes);

    try zmtp.decodeGreeting(try r.takeArray(zmtp.greeting_bytes));
    const head = try zmtp.readFrameHead(r);
    if (!head.command or head.size > zmtp.max_ready_bytes) return error.ReadyExpected;

    const body = body_buf[0..@intCast(head.size)];
    try r.readSliceAll(body);
    const ready = switch (try zmtp.decodeCommand(body)) {
        .ready => |ready| ready,
        .ping, .pong, .err, .other => return error.ReadyExpected,
    };

    if (!zmtp.peerAccepted(ready.socket_type)) return error.PeerTypeRefused;

    return ready.socket_type;
}

/// Codes 1-4: reply, then close THAT connection. The process never dies on input. The reader then
/// exits, so the engine still replies to the earlier requests of the connection before it closes
/// the queue. Those replies follow the error frame.
fn fatalFrame(engine: anytype, conn: anytype, code: protocol.ErrorCode, detail: []const u8) void {
    log.debug("frame: conn {d} closed, {t}: {s}", .{ engine.connId(conn), code, detail });
    const ev = OutEvent.fail(0, 0, code, detail);
    const queued = conn.out_q.put(engine.io, &.{ev}, 0) catch 0;
    if (queued == 0) {
        log.debug("frame: conn {d}, the error frame dropped, the out-queue is full or closed", .{
            engine.connId(conn),
        });
    }

    dropInputAfterFatal(engine, conn);
}

/// A client of another wire version gets the version of this server in the detail, and the log
/// names the version of the client.
fn refuseVersion(engine: anytype, conn: anytype, message: []const u8) void {
    std.debug.assert(message.len >= protocol.header_bytes);

    const version = std.mem.readInt(u16, message[4..6], .little);
    std.debug.assert(version != protocol.protocol_version);
    log.info("frame: conn {d} speaks protocol version {d}, this server speaks version {d}", .{
        engine.connId(conn), version, protocol.protocol_version,
    });
    fatalFrame(engine, conn, .unsupported_version, protocol.version_refused_detail);
}

fn decodeErrorCode(e: protocol.DecodeError) protocol.ErrorCode {
    return switch (e) {
        error.BadMagic, error.PayloadMalformed => .malformed_frame,
        error.BadVersion => .unsupported_version,
        error.UnknownMsgType => .unknown_msg_type,
        error.FrameTooLarge => .frame_too_large,
    };
}

/// A refused handshake answers with one ZMTP ERROR, then closes THAT connection.
fn fatalHandshake(engine: anytype, conn: anytype, reason: []const u8) void {
    log.debug("handshake: conn {d} refused, {s}", .{ engine.connId(conn), reason });
    _ = conn.out_q.put(engine.io, &.{OutEvent.zmtpError(reason)}, 0) catch {};
    dropInputAfterFatal(engine, conn);
}

/// The writer wakes the socket after the reply that the reader queued. Where late input drops an
/// unread reply, the reader drops the client input first, with the wait of the HTTP refusal.
/// Elsewhere it returns at once.
fn dropInputAfterFatal(engine: anytype, conn: anytype) void {
    if (!timed_stream.late_input_drops_reply) return;

    const wait_ms = timed_stream.closeLingerMs(engine.io_timeout_ms);
    if (!timed_stream.dropInputUntilEnd(engine.io, conn.stream, wait_ms)) {
        log.debug("read: conn {d}, the drop of input stopped before its end", .{
            engine.connId(conn),
        });
    }
}

/// Writes the greeting and the READY command of the ROUTER side. `frame` holds the READY frame.
fn writeOpening(w: *Io.Writer, frame: *[writer_frame_bytes]u8) Io.Writer.Error!void {
    var greeting: [zmtp.greeting_bytes]u8 = undefined;
    zmtp.encodeGreeting(&greeting);
    try w.writeAll(&greeting);
    const body = frame[zmtp.long_head_bytes..];
    const n = zmtp.encodeReady(zmtp.socket_type_router, body);
    const head_len = zmtp.encodeFrameHead(n, true, frame[0..zmtp.long_head_bytes]);
    try w.writeAll(frame[0..head_len]);
    try w.writeAll(body[0..n]);
}

/// Writes one event as one ZMTP frame. A ZMTP variant becomes a command frame, and every other
/// variant becomes a message that holds one `protocol.zig` frame.
fn writeEvent(
    w: *Io.Writer,
    frame: *[writer_frame_bytes]u8,
    ev: *const OutEvent,
) Io.Writer.Error!void {
    const body = frame[zmtp.long_head_bytes..];
    const command = ev.body == .zmtp_pong or ev.body == .zmtp_error;
    const n = switch (ev.body) {
        .zmtp_pong => |*m| zmtp.encodePong(m.context[0..m.len], body[0..32]),
        .zmtp_error => |*m| zmtp.encodeError(m.reason[0..m.len], body),
        else => encodeMessage(ev, body),
    };

    std.debug.assert(n <= protocol.max_server_frame_bytes);
    const head_len = zmtp.encodeFrameHead(n, command, frame[0..zmtp.long_head_bytes]);
    try w.writeAll(frame[0..head_len]);
    try w.writeAll(body[0..n]);
}

/// Lift a borrowed wire message into an owned Request. The text goes into the gpa, and the
/// scheduler frees it.
fn toRequest(
    gpa: Allocator,
    conn_id: u32,
    h: protocol.Header,
    msg: protocol.ClientMsg,
) Allocator.Error!Request {
    // Copy the message body into the request body.
    const body: Request.Body = switch (msg) {
        .hello => .hello,
        .cancel => .cancel,
        .session_close => .session_close,
        .stats => .stats,
        .ping => .ping,
        .shutdown => .shutdown,
        .session_open => |m| blk: {
            const system_prompt = try gpa.dupe(u8, m.system_prompt);
            errdefer gpa.free(system_prompt);
            break :blk .{ .session_open = .{
                .sampling = m.sampling,
                .system_prompt = system_prompt,
                .tools = try gpa.dupe(u8, m.tools),
            } };
        },
        .session_clone => |m| .{ .session_clone = .{ .sampling = m.sampling } },
        .generate => |m| .{
            .generate = .{
                .max_tokens = m.max_tokens,
                .sampling = m.sampling,
                .text = try gpa.dupe(u8, m.text),
                .think_open = m.think_open,
                .think_budget = m.think_budget,
                .reseed = m.reseed,
                // A binary turn asks for every call of the cap of the model.
                .tools = .{ .on = m.tools_on },
                .tool_results = m.tool_results,
            },
        },
        .session_keep => |m| .{ .session_keep = .{ .ttl_ms = m.ttl_ms } },
        .session_resume => |m| .{ .session_resume = .{ .token = m.token } },
        .session_append => |m| .{ .session_append = .{
            .n = m.n,
            .bytes = try gpa.dupe(u8, m.bytes),
        } },
    };

    // Add the ids of the header.
    return .{
        .conn = conn_id,
        .request_id = h.request_id,
        .session_id = h.session_id,
        .body = body,
    };
}

/// OutEvent -> wire frame. The inline arrays become borrowed slices for the encode.
fn encodeMessage(ev: *const OutEvent, frame: []u8) usize {
    const msg: protocol.ServerMsg = switch (ev.body) {
        // Capture by pointer where a slice borrows from the event, because a by-value capture
        // dies at the end of the prong.
        .hello_ack => |*m| .{ .hello_ack = .{
            .protocol_version = protocol.protocol_version,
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
            .model_name = m.name[0..m.name_len],
        } },
        .session_opened => |m| .{ .session_opened = .{ .kv_pos = m.kv_pos } },
        .token => |*m| .{
            .token = .{
                .token_id = m.token_id,
                .channel = m.channel,
                .text = m.text[0..m.text_len],
            },
        },
        .done => |m| .{ .done = .{
            .finish_reason = m.finish_reason,
            .turn_prompt_tokens = m.turn_prompt_tokens,
            .gen_tokens = m.gen_tokens,
            .kv_pos = m.kv_pos,
            .prefill_ms = m.prefill_ms,
            .decode_ms = m.decode_ms,
            .reasoning_tokens = m.reasoning_tokens,
        } },
        .err => |*m| .{ .err = .{ .code = m.code, .detail = m.detail[0..m.detail_len] } },
        .stats_ack => |m| .{ .stats_ack = .{
            .sessions_open = m.sessions_open,
            .sessions_decoding = m.sessions_decoding,
            .tokens_generated_total = m.tokens_generated_total,
            .uptime_ms = m.uptime_ms,
        } },
        .pong => .pong,
        .session_closed => .session_closed,
        .shutdown_ack => .shutdown_ack,
        .appended => |m| .{ .appended = m },
        .kept => |m| .{ .kept = .{ .granted_ms = m.granted_ms, .token = m.token } },
        .resumed => |m| .{ .resumed = m },
        // `writeEvent` encodes these as command frames.
        .zmtp_pong, .zmtp_error => unreachable,
    };

    return protocol.encodeServerMsg(msg, ev.request_id, ev.session_id, frame);
}

// -- tests ------------------------------------------------------------------

const Sessions = @import("../runtime/session.zig").Sessions;
const Client = @import("client.zig").Client;

const test_fakes = @import("../runtime/testing/test_fakes.zig");
const test_fakes_serve = @import("test_fakes_serve.zig");
const test_vocab = test_fakes.vocab;

const CannedLogitsRunner = test_fakes.CannedLogitsRunner;
const FakeCodec = test_fakes_serve.FakeCodec;

const TestServer = Server(Sessions(CannedLogitsRunner), FakeCodec);
const HeldServer = Server(Sessions(HeldRunner), FakeCodec);
const StepRow = @import("../runtime/step_row.zig").StepRow;

fn runServerTask(server: *TestServer) void {
    server.run() catch {};
}

test "loopback: hello, system-prompt session, one turn, clean shutdown" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();

    const arena = arena_state.allocator();

    var runner: CannedLogitsRunner = .{
        .n_slots = 2,
        .max_seq = 64,
        .logits = try arena.alloc(f32, 2 * test_vocab),
    };
    @memset(runner.logits, 0);
    var engine = try Sessions(CannedLogitsRunner).init(arena, &runner);
    const codec = FakeCodec.initFake();

    var server = TestServer.init(arena, gpa, io, &engine, &codec, .{
        .max_sessions = 2,
        .max_batch = 2,
        .max_seq = 64,
        .max_step_rows = 2,
        .allow_shutdown = true,
        .model_name = "fake",
        .vocab_size = test_vocab,
        .eos_id = 7,
    }, .{ .tcp = .{} }) catch return error.SkipZigTest;

    var run_future = try io.concurrent(runServerTask, .{&server});
    // A failed check must not free the arena under a live server task.
    defer server.stopFromOwner(&run_future);

    var client = try Client.connectTcp(gpa, io, server.boundAddress());
    defer client.deinit();

    const info = try client.hello();
    try std.testing.expectEqual(@as(u32, 64), info.max_seq);
    try std.testing.expectEqual(@as(u32, 7), info.eos_id);
    try std.testing.expectEqual(@as(u16, 2), info.max_sessions);

    const sid = try client.openSession("abc", protocol.Sampling.greedy);

    // 'x' -> token 0. Greedy chain 1, 2, 3 capped by max_tokens = 3.
    _ = try client.generate(sid, "x", 3, null);
    var ids: [8]u32 = undefined;
    var text: [64]u8 = undefined;
    const turn = try client.collectTurn(&ids, &text);
    try std.testing.expectEqual(protocol.FinishReason.max_tokens, turn.finish_reason);
    try std.testing.expectEqual(@as(usize, 3), turn.n_tokens);
    try std.testing.expectEqualSlices(u32, &.{ 1, 2, 3 }, ids[0..3]);
    try std.testing.expectEqualStrings("123", text[0..turn.text_len]);
    // Prompt "abc" (3) + turn "x" (1) + two of the three sampled tokens. The third commits on
    // the next step.
    try std.testing.expectEqual(@as(u32, 6), turn.kv_pos);

    // EOS path: feeding byte 6 makes the first sampled token 7 == eos.
    _ = try client.generate(sid, "\x06", 10, null);
    const turn2 = try client.collectTurn(&ids, &text);
    try std.testing.expectEqual(protocol.FinishReason.eos, turn2.finish_reason);

    // A refused request gives the typed error, plus the recorded code and detail.
    _ = try client.generate(999, "x", 1, null);
    try std.testing.expectError(error.ServerError, client.collectTurn(&ids, &text));
    const le = client.last_error.?;
    try std.testing.expectEqual(protocol.ErrorCode.unknown_session, le.code);
    try std.testing.expectEqualStrings("no such session", le.detail());
    try std.testing.expectEqual(false, le.truncated);

    // An append returns the position after each pair. The fake codec maps each byte to one id.
    const kept = try client.openSession("", protocol.Sampling.greedy);
    const appended = try client.append(
        kept,
        &.{ .{ .user = "ab", .assistant = "c" }, .{ .user = "d", .assistant = "" } },
    );
    try std.testing.expectEqualSlices(u32, &.{ 3, 4 }, appended.positions());
    try client.closeSession(kept);

    // The client ends its input after the ack, so its reader ends at the end of the input. The
    // close order cases and the owner stop tests hold the input open.
    try client.shutdown();
    const shut_at: Io.Clock.Timestamp = .now(io, .awake);
    run_future.await(io);
    const teardown_ms = shut_at.untilNow(io).raw.toMilliseconds();
    try std.testing.expect(teardown_ms < timed_stream.wake_bound_ms);
}

test "loopback: keep, hang up, resume, and the next turn equals an undropped twin" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();

    const arena = arena_state.allocator();

    var runner: CannedLogitsRunner = .{
        .n_slots = 3,
        .max_seq = 64,
        .logits = try arena.alloc(f32, 3 * test_vocab),
    };
    @memset(runner.logits, 0);
    var engine = try Sessions(CannedLogitsRunner).init(arena, &runner);
    const codec = FakeCodec.initFake();

    var server = TestServer.init(arena, gpa, io, &engine, &codec, .{
        .max_sessions = 3,
        .max_batch = 3,
        .max_seq = 64,
        .max_step_rows = 3,
        .allow_shutdown = true,
        .model_name = "fake",
        .vocab_size = test_vocab,
        .eos_id = 7,
        .resume_ttl_max_ms = 60_000,
    }, .{ .tcp = .{} }) catch return error.SkipZigTest;
    var run_future = try io.concurrent(runServerTask, .{&server});
    // A failed check must not free the arena under a live server task.
    defer server.stopFromOwner(&run_future);

    var ids: [8]u32 = undefined;
    var text: [64]u8 = undefined;

    // The twin runs the same two turns on one connection with no drop.
    var twin = try Client.connectTcp(gpa, io, server.boundAddress());
    defer twin.deinit();

    const info = try twin.hello();
    try std.testing.expectEqual(@as(u32, 60_000), info.resume_ttl_max_ms);
    const tsid = try twin.openSession("abc", protocol.Sampling.greedy);
    _ = try twin.generate(tsid, "x", 3, null);
    const t1 = try twin.collectTurn(&ids, &text);

    // The first client runs turn 1, keeps the session, and hangs up.
    var token: protocol.Token = undefined;
    var request_id: u32 = undefined;
    {
        var first = try Client.connectTcp(gpa, io, server.boundAddress());
        defer first.deinit();

        _ = try first.hello();
        const sid = try first.openSession("abc", protocol.Sampling.greedy);
        request_id = try first.generate(sid, "x", 3, null);
        const turn = try first.collectTurn(&ids, &text);
        try std.testing.expectEqual(t1.kv_pos, turn.kv_pos);
        const kept = try first.keepSession(sid, 120_000);
        try std.testing.expectEqual(@as(u32, 60_000), kept.granted_ms);
        token = kept.token;
        first.hangUp();
    }

    // A new connection resumes at the position of the twin after turn 1.
    var second = try Client.connectTcp(gpa, io, server.boundAddress());
    defer second.deinit();

    _ = try second.hello();
    const resumed = try second.resumeSession(token);
    try std.testing.expectEqual(t1.kv_pos, resumed.state.kv_pos);
    try std.testing.expectEqual(@as(u32, 1), resumed.state.turns_done);
    try std.testing.expectEqual(
        protocol.LastDone{
            .request_id = request_id,
            .finish = .max_tokens,
            .gen_tokens = 3,
            .reasoning_tokens = 0,
        },
        resumed.state.last.?,
    );
    try std.testing.expect(!std.mem.eql(u8, &token, &resumed.state.token));

    // The old token is no longer valid.
    try std.testing.expectError(error.ServerError, second.resumeSession(token));
    try std.testing.expectEqual(protocol.ErrorCode.unknown_session, second.last_error.?.code);
    try std.testing.expectEqualStrings("no such lease", second.last_error.?.detail());

    // Turn 2 on the resumed session equals turn 2 of the twin, in ids and position.
    _ = try second.generate(resumed.id, "x", 3, null);
    var got: [8]u32 = undefined;
    const r2 = try second.collectTurn(&got, &text);
    _ = try twin.generate(tsid, "x", 3, null);
    const t2 = try twin.collectTurn(&ids, &text);
    try std.testing.expectEqual(t2.n_tokens, r2.n_tokens);
    try std.testing.expectEqualSlices(u32, ids[0..t2.n_tokens], got[0..r2.n_tokens]);
    try std.testing.expectEqual(t2.kv_pos, r2.kv_pos);

    try second.closeSession(resumed.id);
    // The end of the input ends the linger of the stop at once.
    try second.stream.shutdown(io, .send);
    try twin.shutdown();
    run_future.await(io);
}

// Each close-order case builds one order of the teardown steps on purpose, with no sleep. The
// rig calls the product functions of the writer and of teardown in that order on one thread.

/// The bytes that the peer of case C or D sends before it ends its input. The server reads none.
const close_peer_input = [_]u8{'x'} ** 16;

const close_ack: OutEvent = .{ .request_id = 1, .session_id = 0, .body = .shutdown_ack };

/// The connection that a close-order case drives by hand, because a test cannot hold a real task
/// at a chosen point. Only `setUp` and `engineEmits` copy statements of the product, and their
/// docs name them. The rig must not move after `setUp`, because the writer finds it by address.
const CloseRig = struct {
    io: Io,
    arena_state: std.heap.ArenaAllocator,
    runner: CannedLogitsRunner,
    pool: Sessions(CannedLogitsRunner),
    codec: FakeCodec,
    server: TestServer,
    conn: *TestServer.Conn,
    peer: net.Stream,
    stream_closed: bool,
    write_buf: [4096]u8,
    writer: timed_stream.Writer,
    frame: [writer_frame_bytes]u8,

    /// The io deadline of the server, and so the stop deadline. Each case ends the peer input
    /// before the writer end, so a linger returns at once. The deadline bounds a linger that
    /// misses the end of the input.
    const io_timeout_ms: u32 = 1_000;
    /// The deadline of each peer read and write, longer than the stop deadline. A lost end of
    /// stream then fails the read and does not hang the runner.
    const peer_wait_ms: u32 = @intCast(timed_stream.wake_bound_ms);

    /// Make a server that never runs, connect a peer, and open slot 0 with the statements of
    /// `acceptorTask` and of the writer task before its first pass. The peer sends nothing yet.
    fn setUp(rig: *CloseRig) !void {
        if (!timed_stream.has_deadline) return error.SkipZigTest;
        const gpa = std.testing.allocator;
        rig.io = std.testing.io;
        rig.arena_state = .init(gpa);
        errdefer rig.arena_state.deinit();

        const arena = rig.arena_state.allocator();
        rig.runner = .{ .n_slots = 1, .max_seq = 64, .logits = try arena.alloc(f32, test_vocab) };
        @memset(rig.runner.logits, 0);
        rig.pool = try Sessions(CannedLogitsRunner).init(arena, &rig.runner);
        rig.codec = FakeCodec.initFake();
        rig.server = TestServer.init(arena, gpa, rig.io, &rig.pool, &rig.codec, .{
            .max_sessions = 1,
            .max_batch = 1,
            .max_seq = 64,
            .max_step_rows = 1,
            .io_timeout_ms = io_timeout_ms,
            .allow_shutdown = true,
            .model_name = "fake",
            .vocab_size = test_vocab,
            .eos_id = 7,
        }, .{ .tcp = .{} }) catch return error.SkipZigTest;
        errdefer {
            rig.server.listener.deinit(rig.io);
            rig.server.sched.deinit();
        }

        rig.peer = try rig.server.boundAddress().connect(rig.io, .{ .mode = .stream });
        errdefer rig.peer.close(rig.io);
        const stream = engine_mod.acceptNext(&rig.server.listener, rig.io) orelse {
            return error.AcceptFailed;
        };

        const claim = rig.server.slots.claim().?;
        std.debug.assert(claim.index == 0);
        std.debug.assert(!claim.reused);
        timed_stream.enableKeepalive(rig.io, stream);
        rig.conn = &rig.server.conns[claim.index];
        rig.conn.stream = stream;
        rig.conn.out_q = .init(&rig.conn.out_buf);
        rig.server.last_conn_id = rig.server.slots.nextId(rig.server.last_conn_id);
        rig.server.slots.open(claim.index, rig.server.last_conn_id, BinaryAdapter.conn_tasks);
        rig.stream_closed = false;
        rig.writer = .init(rig.conn.stream, rig.io, &rig.write_buf, io_timeout_ms);
    }

    fn tearDown(rig: *CloseRig) void {
        if (!rig.stream_closed) {
            rig.conn.stream.close(rig.io);
        }

        rig.peer.close(rig.io);
        rig.server.listener.deinit(rig.io);
        rig.server.sched.deinit();
        rig.arena_state.deinit();
    }

    fn writerSendsOpening(rig: *CloseRig) !void {
        const sent = sendOpening(&rig.server, rig.conn, &rig.writer.interface, &rig.frame);
        try std.testing.expect(sent);
    }

    /// The `put` of `Sink.emit`.
    fn engineEmits(rig: *CloseRig, ev: OutEvent) !void {
        const queued = try rig.conn.out_q.put(rig.io, &.{ev}, 0);
        try std.testing.expectEqual(@as(usize, 1), queued);
    }

    fn writerSendsNext(rig: *CloseRig) void {
        _ = sendNextEvent(&rig.server, rig.conn, &rig.writer.interface, &rig.frame);
    }

    /// The steps of `teardown` before its wait for the writers: the request queue closes, and
    /// the stop starts.
    fn engineClosesOutput(rig: *CloseRig) void {
        rig.server.request_q.close(rig.io);
        rig.server.beginStop();
    }

    fn writerEnds(rig: *CloseRig) void {
        endWriter(&rig.server, rig.conn);
    }

    fn engineWakes(rig: *CloseRig) void {
        BinaryAdapter.beginClose(&rig.server, rig.conn);
    }

    /// The close of `teardown` after the await, for the socket that teardown claimed.
    fn engineCloses(rig: *CloseRig) void {
        std.debug.assert(!rig.server.claimStreamForTeardown(rig.conn));
        rig.conn.stream.close(rig.io);
        rig.stream_closed = true;
    }

    fn peerEnds(rig: *CloseRig) !void {
        try rig.peer.shutdown(rig.io, .send);
    }

    fn peerWritesAndEnds(rig: *CloseRig, bytes: []const u8) !void {
        var w: timed_stream.Writer = .init(rig.peer, rig.io, &.{}, peer_wait_ms);
        try w.interface.writeAll(bytes);
        try rig.peer.shutdown(rig.io, .send);
    }

    /// Read until the end of the stream, and return the count of bytes in `out`. A reset after the
    /// bytes counts as the end. A full `out` stops the read, so the count shows extra bytes.
    fn peerReadsToEnd(rig: *CloseRig, out: []u8) !usize {
        var buf: [256]u8 = undefined;
        var r: timed_stream.Reader = .init(rig.peer, rig.io, &buf, peer_wait_ms);
        for (out, 0..) |*byte, i| {
            byte.* = r.interface.takeByte() catch {
                if (r.timed_out) return error.PeerReadTimedOut;
                return i;
            };
        }

        return out.len;
    }

    /// The task of the peer of case E: it reads to the end of the stream, and only then ends its
    /// input.
    fn peerReadsThenEnds(rig: *CloseRig, out: []u8) !usize {
        const n = try rig.peerReadsToEnd(out);
        try rig.peer.shutdown(rig.io, .send);
        return n;
    }

    /// The peer reads the opening and one `shutdown_ack` frame, then the end of the stream.
    fn expectAckThenEnd(rig: *CloseRig) !void {
        var expected_buf: [ack_bytes_max]u8 = undefined;
        const expected = try ackBytes(&expected_buf);
        var got: [ack_bytes_max + 1]u8 = undefined;
        const n = try rig.peerReadsToEnd(got[0 .. expected.len + 1]);
        try std.testing.expectEqualSlices(u8, expected, got[0..n]);
    }

    const ack_bytes_max = zmtp.greeting_bytes + 2 * writer_frame_bytes;

    /// The bytes of the opening and of one `shutdown_ack` frame, as the writer sends them.
    fn ackBytes(out: *[ack_bytes_max]u8) ![]const u8 {
        var expected: Io.Writer = .fixed(out);
        var frame: [writer_frame_bytes]u8 = undefined;
        try writeOpening(&expected, &frame);
        try writeEvent(&expected, &frame, &close_ack);
        return expected.buffered();
    }
};

test "close order A: an ack that the writer sent before the stop reaches the peer, then the end" {
    var rig: CloseRig = undefined;
    try rig.setUp();
    defer rig.tearDown();

    try rig.writerSendsOpening();
    try rig.engineEmits(close_ack);
    rig.writerSendsNext();
    rig.engineClosesOutput();
    try rig.peerEnds();
    rig.writerEnds();
    rig.engineWakes();
    rig.engineCloses();
    try rig.expectAckThenEnd();
}

test "close order B: an ack still in the out-queue at the stop reaches the peer, then the end" {
    var rig: CloseRig = undefined;
    try rig.setUp();
    defer rig.tearDown();

    try rig.writerSendsOpening();
    try rig.engineEmits(close_ack);
    rig.engineClosesOutput();
    rig.writerSendsNext();
    try rig.peerEnds();
    rig.writerEnds();
    rig.engineWakes();
    rig.engineCloses();
    try rig.expectAckThenEnd();
}

test "close order C: with peer input unread at the stop, the ack reaches the peer, then the end" {
    var rig: CloseRig = undefined;
    try rig.setUp();
    defer rig.tearDown();

    try rig.writerSendsOpening();
    try rig.engineEmits(close_ack);
    rig.writerSendsNext();
    try rig.peerWritesAndEnds(&close_peer_input);
    rig.engineClosesOutput();
    rig.writerEnds();
    rig.engineWakes();
    rig.engineCloses();
    try rig.expectAckThenEnd();
}

test "close order D: with peer input after the stop, the ack reaches the peer, then the end" {
    var rig: CloseRig = undefined;
    try rig.setUp();
    defer rig.tearDown();

    try rig.writerSendsOpening();
    try rig.engineEmits(close_ack);
    rig.engineClosesOutput();
    rig.writerSendsNext();
    try rig.peerWritesAndEnds(&close_peer_input);
    rig.writerEnds();
    rig.engineWakes();
    rig.engineCloses();
    try rig.expectAckThenEnd();
}

test "close order E: a peer that reads to the end and then ends its input ends the linger" {
    var rig: CloseRig = undefined;
    try rig.setUp();
    defer rig.tearDown();

    try rig.writerSendsOpening();
    try rig.engineEmits(close_ack);
    rig.writerSendsNext();
    rig.engineClosesOutput();
    var got: [CloseRig.ack_bytes_max + 1]u8 = undefined;
    var peer_task = try rig.io.concurrent(CloseRig.peerReadsThenEnds, .{ &rig, &got });
    defer if (peer_task.cancel(rig.io)) |_| {} else |_| {};

    // The linger of `endWriter`, called direct, because on Linux `endWriter` wakes in place of a
    // linger. The peer ends its input only after it reads the end of the stream. So a linger
    // without its shutdown of the send side waits until the deadline, and returns false.
    const at_end = timed_stream.lingerUntil(rig.io, rig.conn.stream, rig.server.stop_deadline);
    rig.engineWakes();
    rig.engineCloses();
    const n = try peer_task.await(rig.io);
    try std.testing.expect(at_end);

    var expected_buf: [CloseRig.ack_bytes_max]u8 = undefined;
    const expected = try CloseRig.ackBytes(&expected_buf);
    try std.testing.expectEqualSlices(u8, expected, got[0..n]);
}

// Each case fixes the state at the call of `stopFromOwner` with queues that the test owns.
// A task posts a mark when it reaches a point, and waits on a gate that another task opens.
// The method itself has no point that a test can see, so no case orders events inside it.

/// The points of an owner-stop case that a task posts.
const Mark = enum(u8) { entered, calling, stopped, ran };

/// The window of a stop case, and the token limit of its turn. A turn ends by itself only at
/// the limit, and the test reads fewer steps than that.
const stop_window: u32 = 1024;
const stop_turn_tokens: u32 = 512;

/// A runner whose step, once armed, waits until the test releases it. Every step samples token
/// 0, so a turn never meets the end-of-sequence id. `Sessions` reads the fields of the canned
/// runner on the runner itself, so this type repeats them and does not wrap that runner.
const HeldRunner = struct {
    n_slots: u32,
    max_seq: u32,
    logits: []f32,
    io: Io,
    armed: std.atomic.Value(bool) = .init(false),
    marks: *Io.Queue(Mark),
    release: *Io.Queue(u8),

    pub fn maxStepRows(self: *const HeldRunner) u32 {
        return self.n_slots;
    }

    pub fn stepBatch(self: *HeldRunner, rows: []const StepRow) !void {
        std.debug.assert(rows.len <= self.n_slots);
        std.debug.assert(self.logits.len == test_vocab);

        if (self.armed.load(.acquire)) {
            self.marks.putOneUncancelable(self.io, .entered) catch unreachable;
            _ = self.release.getOneUncancelable(self.io) catch unreachable;
        }

        @memset(self.logits, 0);
        self.logits[0] = 1;
    }
};

/// One server on the held runner, its run task, and the queues of one case. A value must not
/// move after `init`, because the runner, the server, and the tasks hold pointers into it.
const StopCase = struct {
    arena_state: std.heap.ArenaAllocator,
    io: Io,
    runner: HeldRunner,
    sessions: Sessions(HeldRunner),
    codec: FakeCodec,
    server: HeldServer,
    run_future: Io.Future(void),
    run_saw_cancel: bool,
    /// Marks for the test thread, and marks for the helper task.
    to_test: Io.Queue(Mark),
    to_helper: Io.Queue(Mark),
    /// The gate of the run task, and the release of a held step.
    gate: Io.Queue(u8),
    release: Io.Queue(u8),
    /// The queue that nothing puts into.
    idle: Io.Queue(u8),
    to_test_buf: [4]Mark,
    to_helper_buf: [4]Mark,
    gate_buf: [1]u8,
    release_buf: [1]u8,
    idle_buf: [1]u8,

    fn init(case: *StopCase, gpa: Allocator, io: Io) !void {
        case.arena_state = .init(gpa);
        errdefer case.arena_state.deinit();

        const arena = case.arena_state.allocator();
        case.io = io;
        case.run_saw_cancel = false;
        case.to_test = .init(&case.to_test_buf);
        case.to_helper = .init(&case.to_helper_buf);
        case.gate = .init(&case.gate_buf);
        case.release = .init(&case.release_buf);
        case.idle = .init(&case.idle_buf);
        case.runner = .{
            .n_slots = 1,
            .max_seq = stop_window,
            .logits = try arena.alloc(f32, test_vocab),
            .io = io,
            .marks = &case.to_test,
            .release = &case.release,
        };
        @memset(case.runner.logits, 0);
        case.sessions = try Sessions(HeldRunner).init(arena, &case.runner);
        case.codec = FakeCodec.initFake();
        case.server = HeldServer.init(arena, gpa, io, &case.sessions, &case.codec, .{
            .max_sessions = 1,
            .max_batch = 1,
            .max_seq = stop_window,
            .max_step_rows = 1,
            .model_name = "fake",
            .vocab_size = test_vocab,
            .eos_id = 7,
        }, .{ .tcp = .{} }) catch return error.SkipZigTest;
    }

    fn deinit(case: *StopCase) void {
        case.arena_state.deinit();
    }

    fn runTask(case: *StopCase) void {
        case.server.run() catch {};
    }

    /// The run task holds after `run` until the helper opens the gate, so a stop still awaits
    /// it. A cancel that reaches it shows in `run_saw_cancel`.
    fn runThenHold(case: *StopCase) void {
        case.server.run() catch {};
        case.to_helper.putOneUncancelable(case.io, .ran) catch unreachable;
        _ = case.gate.getOne(case.io) catch |err| switch (err) {
            error.Canceled => {
                case.run_saw_cancel = true;
                return;
            },
            error.Closed => unreachable,
        };
    }

    /// The run task starts only when the helper opens the gate, so nothing takes from the
    /// request queue before that.
    fn startThenRun(case: *StopCase) void {
        _ = case.gate.getOneUncancelable(case.io) catch unreachable;
        case.server.run() catch {};
    }

    /// The helper opens the gate at the mark `at`. It reads at most two marks.
    fn openGateAt(case: *StopCase, at: Mark) void {
        while (case.to_helper.getOneUncancelable(case.io) catch unreachable != at) {}
        case.gate.putOneUncancelable(case.io, 1) catch unreachable;
    }

    /// The stop starts with the cancel of the test pending. The first wait takes the cancel,
    /// and `recancel` sets it again. A cancel that the stop lost gives `error.CancelLost`.
    fn stopAfterCancel(case: *StopCase) error{ Canceled, CancelLost }!void {
        case.waitCancel() catch case.io.recancel();
        case.to_helper.putOneUncancelable(case.io, .calling) catch unreachable;
        case.server.stopFromOwner(&case.run_future);
        try case.io.checkCancel();
        return error.CancelLost;
    }

    fn stopThenWait(case: *StopCase) Io.Cancelable!void {
        case.to_test.putOneUncancelable(case.io, .calling) catch unreachable;
        case.server.stopFromOwner(&case.run_future);
        case.to_test.putOneUncancelable(case.io, .stopped) catch unreachable;
        return case.waitCancel();
    }

    /// Only a cancel ends this wait. A cancel that the stop held back ends it at once.
    fn waitCancel(case: *StopCase) Io.Cancelable!void {
        _ = case.idle.getOne(case.io) catch |err| switch (err) {
            error.Canceled => return error.Canceled,
            error.Closed => unreachable,
        };
        unreachable;
    }
};

/// An `Io` whose `concurrent` always fails, so `run` cannot start its acceptor.
const NoConcurrency = struct {
    var vtable: Io.VTable = undefined;

    fn io() Io {
        vtable = std.testing.io.vtable.*;
        vtable.concurrent = refuse;
        return .{ .userdata = std.testing.io.userdata, .vtable = &vtable };
    }

    fn refuse(
        userdata: ?*anyopaque,
        result_len: usize,
        result_alignment: std.mem.Alignment,
        context: []const u8,
        context_alignment: std.mem.Alignment,
        start: *const fn (context: *const anyopaque, result: *anyopaque) void,
    ) Io.ConcurrentError!*Io.AnyFuture {
        _ = userdata;
        _ = result_len;
        _ = result_alignment;
        _ = context;
        _ = context_alignment;
        _ = start;
        return error.ConcurrencyUnavailable;
    }
};

const owner_ping: Request = .{ .conn = 0, .request_id = 0, .session_id = 0, .body = .ping };

test "owner stop: run ends from idle, and a second stop returns" {
    var case: StopCase = undefined;
    try case.init(std.testing.allocator, std.testing.io);
    defer case.deinit();

    case.run_future = try case.io.concurrent(StopCase.runTask, .{&case});
    case.server.stopFromOwner(&case.run_future);
    case.server.stopFromOwner(&case.run_future);
    try std.testing.expectEqual(null, case.run_future.any_future);
}

test "owner stop: a stop that meets a closed request queue still awaits the run task" {
    var case: StopCase = undefined;
    try case.init(std.testing.allocator, std.testing.io);
    defer case.deinit();

    const io = case.io;
    var waiting = owner_ping;
    waiting.body = .shutdown;
    try case.server.request_q.putOne(io, waiting);
    case.run_future = try io.concurrent(StopCase.runThenHold, .{&case});
    // The run task posts `ran` after `run` returns, so teardown has closed the queue.
    try std.testing.expectEqual(Mark.ran, try case.to_helper.getOneUncancelable(io));
    try case.gate.putOneUncancelable(io, 1);
    case.server.stopFromOwner(&case.run_future);
    const consumed = case.run_future.any_future == null;
    // A failed check must not free the case under a live run task.
    case.run_future.await(io);
    try std.testing.expect(consumed);
}

test "owner stop: run ends with a turn in flight, and the client reads the end of the turn" {
    const gpa = std.testing.allocator;
    var case: StopCase = undefined;
    try case.init(gpa, std.testing.io);
    defer case.deinit();

    const io = case.io;
    case.run_future = try io.concurrent(StopCase.runTask, .{&case});
    var client = try Client.connectTcp(gpa, io, case.server.boundAddress());
    defer client.deinit();

    _ = try client.hello();
    const sid = try client.openSession("", protocol.Sampling.greedy);
    case.runner.armed.store(true, .release);
    _ = try client.generate(sid, "x", stop_turn_tokens, null);
    try std.testing.expectEqual(Mark.entered, try case.to_test.getOneUncancelable(io));

    // The turn cannot end by itself before its token limit, so the stop meets it in flight.
    var stopper = try io.concurrent(StopCase.stopThenWait, .{&case});
    try std.testing.expectEqual(Mark.calling, try case.to_test.getOneUncancelable(io));
    var steps: u32 = 0;
    while (true) : (steps += 1) {
        try std.testing.expect(steps < stop_turn_tokens);
        try case.release.putOneUncancelable(io, 1);
        const mark = try case.to_test.getOneUncancelable(io);
        if (mark == .stopped) break;
        try std.testing.expectEqual(Mark.entered, mark);
    }
    try std.testing.expectError(error.Canceled, stopper.cancel(io));
    try std.testing.expectEqual(null, case.run_future.any_future);

    // Teardown wakes the socket only after the writer sent its queue, so the cut turn arrives.
    var ids: [32]u32 = undefined;
    var text: [64]u8 = undefined;
    const turn = try client.collectTurn(&ids, &text);
    try std.testing.expectEqual(protocol.FinishReason.cancelled, turn.finish_reason);
}

test "owner stop: a cancel before the stop stays pending, and the run task sees none" {
    var case: StopCase = undefined;
    try case.init(std.testing.allocator, std.testing.io);
    defer case.deinit();

    const io = case.io;
    case.run_future = try io.concurrent(StopCase.runThenHold, .{&case});
    var helper = try io.concurrent(StopCase.openGateAt, .{ &case, Mark.ran });
    var stopper = try io.concurrent(StopCase.stopAfterCancel, .{&case});
    try std.testing.expectError(error.Canceled, stopper.cancel(io));
    helper.await(io);
    try std.testing.expect(!case.run_saw_cancel);
    try std.testing.expectEqual(null, case.run_future.any_future);
}

test "owner stop: run ends when a cancel is pending and the request queue is full" {
    var case: StopCase = undefined;
    try case.init(std.testing.allocator, std.testing.io);
    defer case.deinit();

    const io = case.io;
    for (0..engine_mod.request_queue_capacity) |_| {
        try case.server.request_q.putOne(io, owner_ping);
    }
    // The queue is full until the stopper posts `calling`, because the run task starts there.
    case.run_future = try io.concurrent(StopCase.startThenRun, .{&case});
    var helper = try io.concurrent(StopCase.openGateAt, .{ &case, Mark.calling });
    var stopper = try io.concurrent(StopCase.stopAfterCancel, .{&case});
    try std.testing.expectError(error.Canceled, stopper.cancel(io));
    helper.await(io);
    try std.testing.expectEqual(null, case.run_future.any_future);
}

test "owner stop: a failed acceptor spawn still tears down, so the queue closes and frees text" {
    const gpa = std.testing.allocator;
    var case: StopCase = undefined;
    try case.init(gpa, NoConcurrency.io());
    defer case.deinit();

    const text = try gpa.dupe(u8, "x");
    try case.server.request_q.putOne(case.io, .{
        .conn = 0,
        .request_id = 0,
        .session_id = 0,
        .body = .{ .session_append = .{ .n = 0, .bytes = text } },
    });
    try std.testing.expectError(error.ConcurrencyUnavailable, case.server.run());
    try std.testing.expect(case.server.request_q.type_erased.closed);

    // No task ran `run`, so the stop awaits a future that holds its result already.
    var run_future: Io.Future(void) = .{ .any_future = null, .result = {} };
    case.server.stopFromOwner(&run_future);
}
