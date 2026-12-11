//! The control unit of the serve layer: a fixed table of protocol sessions over the session pool
//! of the engine, advanced by one pool call per `tick`. All state lives here and in the pool.
//!
//! Comptime. Generic over the session pool and the codec, so the prongs for snapshots and stats
//! compile away on a pool that lacks them.
//!
//! Tick order. One tick runs four steps in order. It expires leases and retries parked emits. It
//! finalizes stopped turns, which emits `done`. It then makes ONE composed engine call. That call
//! takes every admissible decode row (round-robin up to `max_batch`) plus a prefill chunk of the
//! longest-waiting feeding turn. The chunk fills the rows that decode left free, and it can exceed
//! `max_batch`. When `max_step_rows` is above `max_batch`, which the launcher asserts, its floor of
//! one row keeps saturated decode from starving a waiting turn. A long prefill never preempts a
//! decoder. An empty tick returns `.idle`, and the server then blocks.
//!
//! Session phases. Each entry of the session table is one logical session, not a KV slot. Its
//! `SessionPhase` is free, idle, prefill, or decode. An open or a clone moves an entry from free to
//! idle. A turn, an opening, or an append moves it from idle to prefill. A turn leaves prefill for
//! decode at its first token or at a cancel, so the finalize emits `done`. An opening or an append
//! leaves prefill for idle. A turn leaves decode for idle at its `done`. A close, a drop with no
//! lease, an expiry, or a yield frees an entry from any phase.
//!
//! Backpressure. The scheduler never blocks on a client. Every session event goes through a
//! non-blocking sink. On a full queue the event parks in the single `pending_event` cell of the
//! session, and the session leaves the batch until the writer drains. Control replies have no
//! cell. A client that keeps sending requests with a full queue is broken, and the `disconnect`
//! of the sink is the bounded answer.
//!
//! Parked turns. A tick parks a prefill when no KV slot can take it, or when the RAM tier cannot
//! hold a victim. `fed` stays unchanged, so the next tick picks it again, and the decode rows run
//! alone. A decode row parks too when its restore needs an eviction that the budget refuses. Its
//! state stays intact, so a later blob removal admits it. A finished decoder frees a KV slot, and a
//! closed session removes its blob. Only an external event does the rest. So a parked tick reports
//! no work, because a report of work spins the engine loop. `parks` matches the park log lines.
//!
//! Stop rules. Stop discipline replicates `generate.decode`. The scheduler emits EOS and then ends
//! the turn without stepping it. The token budget ends the turn with the last token sampled but
//! uncommitted, and that token carries into the feed of the next turn. A full context ends the
//! turn before the step that does not fit. The stop reason of a turn is written once, so a natural
//! stop keeps its reason and its carry while it waits for `done`.
//!
//! Reply scan. `ReplyTurn` (`reply_scan.zig`) holds the scan state of a turn. A forced id also
//! replaces the pending token of the engine. A parked echo holds the event cell, so the turn
//! prefills cold.
//!
//! Append. An append feeds kept (user, assistant) pairs into an idle session. It is all or nothing
//! at admission. It samples nothing, emits no token, inserts no prefix, and leaves the think state
//! alone. It ends with one `appended` reply and moves `turns_done` by the pair count.
//!
//! Id sets. `SessionIdSets` (`session_id_sets.zig`) holds two id sets per entry. The presence set
//! clears at each turn admission, so the penalty counts this completion only, as the OpenAI API
//! defines it. The engine reads both sets through the sampling params. The scheduler marks them.
//!
//! Prefix cache. The cache is best-effort. Any failure counts a miss and the cold path proceeds.
//! A `ready` plan finishes the prefill with zero forward rows, and the engine samples the first
//! token from the stored logits. An append neither restores nor inserts a prefix, because its rows
//! follow a live session.
//!
//! Leases. A lease lets a session outlive its connection. The owner of an entry is free, attached
//! to a connection, or detached with a deadline. `keepLease` gives an attached session a token and
//! a time to live, clamped to `Config.resume_ttl_max_ms`. At a drop, a leased entry detaches and
//! every other entry frees. The drop cuts a turn by the cancel rule. An opening or append prefill
//! runs on, and the events of a detached entry go. A maximum of 0 turns resumption off: no entry
//! holds a lease, every drop frees its sessions, and a keep with a positive time to live fails.
//!
//! Lease expiry. Every transition is a guarded write that keeps `checkLeases`. The expiry scan at
//! the tick head and at each admission frees every detached entry at its deadline. A live open with
//! no free entry takes the detached entry with the earliest deadline. Both stop a prefill in flight
//! before the release. A scan reads the clock once.
//!
//! Resume. `resumeLease` attaches the entry of a token to a new connection and rotates the token.
//! It also takes an attached entry after the drop effect, so the newest holder wins. A resume of a
//! busy entry waits for the idle transition, and every request on the session gets `session_busy`
//! until then. A `resumed` reply goes out when the entry is idle, so the position it names is
//! final.
//!
//! Lease table. Tokens are unique. Live session ids are unique, nonzero, and below the counter. A
//! free entry holds no lease and id 0. A detached entry holds a lease. Every lease has a positive
//! time to live at or below the server maximum.
//!
//! Shares. `Config.sessions_per_connection` below `max_sessions` keeps one client from taking every
//! session. Open, clone, and resume check it before they take an entry.
//!
//! Shutdown. A server that several clients share must not stop on the request of one client. With
//! `allow_shutdown` off, a wire request gets `forbidden`. Connection 0 never comes from the wire,
//! because the acceptor numbers from 1. A request on it is the process owner, and it always stops.
//!
//! Card sampling. `hello_ack` carries the sampling that the model card recommends inside and
//! outside the think block. A client picks the entry of the mode of each turn. The launcher reads
//! the model registry, so the engine holds no per-model table. The default is greedy.
//!
//! Map. The inner banners of `Scheduler`, in order: `types` (the entry and the lease values),
//! `state` (the fields), `api` (init, handle, tick), `request handlers` (one per request, and the
//! guards), `the session lease` (keep, resume, expiry, admission), `the tick, in order` (the steps
//! of one tick), `the turn` (prefill, accept, cancel, emits), `the prefix cache` (restore and
//! insert), `events` (emit and park), `session table` (lookups and release), `reports` (stats).
//!
//! Pool boundary. `SessionPool` is the session pool of the runtime (`Sessions(RunnerT)`,
//! `Residency`, or a test fake). The scheduler calls only its composed `advance`. `CodecT` is the
//! text-to-token boundary. `sink` is any value with `emit(conn: u32, ev: OutEvent) bool` and
//! `disconnect(conn: u32) void`.

const std = @import("std");
const Io = std.Io;
const Allocator = std.mem.Allocator;
const limits = @import("../core/limits.zig");
const prop = @import("../core/utils/prop.zig");
const span = @import("../core/span.zig");
const protocol = @import("protocol.zig");
const event = @import("event.zig");
const session_mod = @import("../runtime/session.zig");
const prefix_manager = @import("prefix_manager.zig");
const prefill_chunk = @import("prefill_chunk.zig");
const chat = @import("../core/chat.zig");
const sampler = @import("../runtime/sampler.zig");
const SessionIdSets = @import("session_id_sets.zig");
const reply_scan = @import("reply_scan.zig");
const ReplyTurn = reply_scan.ReplyTurn;
const Request = event.Request;
const OutEvent = event.OutEvent;

const core_log = @import("../core/utils/log.zig");
const time = @import("../core/utils/time.zig");

const log = std.log.scoped(.serve);
const log_token = std.log.scoped(.token);

// -- constants --------------------------------------------------------------

/// Draws before a keep or a resume gives up on a token that an entry holds. Two equal draws of 128
/// bits do not occur in practice. The bound only makes the retry loop finite, and its end is an
/// `internal` refusal.
const token_draws_max: u32 = 4;

/// Working ticks between two stats lines. A decode tick costs milliseconds, so the period keeps
/// the line a milestone and not a per-token trace.
const stats_period_ticks: u64 = 512;

/// The refusal of a connection at its share of the session table.
const detail_share_full = "session share of this connection is full";

/// The refusal of a row that an engine call failed.
const detail_advance_failed = "engine advance failed";

/// The pin value of a scheduler that reads the real clock.
const clock_unpinned: i64 = std.math.minInt(i64);

pub const no_token = reply_scan.no_token;

/// The detail bound of an error event. The reference client keeps the same
/// number of bytes, so it never cuts a detail this server sends.
pub const detail_max = @typeInfo(@FieldType(@FieldType(OutEvent.Body, "err"), "detail")).array.len;

comptime {
    // An err payload is the code, the detail length, and the detail.
    std.debug.assert(protocol.header_bytes + 2 + 2 + detail_max <= protocol.max_server_frame_bytes);
}

/// The refusal of tools on a model whose reply tags hold no call tags.
const no_call_tags_detail = "this model has no call tags, so tools do not apply";

/// The refusal of tool results in the first turn of a session, which follows no call.
const results_first_detail = "tool results need a reply before them";

// -- types ------------------------------------------------------------------

pub const Config = struct {
    max_sessions: u16,
    /// Sessions of one connection, <= max_sessions. `Scheduler.init` resolves 0 to `max_sessions`.
    sessions_per_connection: u16 = 0,
    max_batch: u16,
    max_seq: u32,
    /// Max rows of one forward pass: decode rows (<= max_batch) plus a prefill chunk.
    /// The row scratch of the runner has exactly this size, so it is the hard cap of a tick.
    max_step_rows: u32,
    /// The prompt rows of one pass, from `--prefill-chunk`. A `derived` width fits `max_step_rows`.
    prefill: prefill_chunk.Rule = .spare_rows,
    /// Live client connections, in 1..limits.max_connections. Only the engine reads it.
    max_connections: u32 = 8,
    /// The deadline of one socket read or write of a connection task. 0 sets no deadline. Only
    /// the engine reads it, and it hands the value to the connection tasks.
    io_timeout_ms: u32 = 0,
    /// A wire client can stop the server with a `shutdown` request.
    allow_shutdown: bool = false,
    /// Lifetime must cover the scheduler's. Must be <= limits.max_model_name_bytes.
    model_name: []const u8,
    vocab_size: u32,
    eos_id: u32,
    /// Every prefix-cache option, in the one group `prefix_manager.zig` reads.
    cache: prefix_manager.CacheConfig = .{},
    /// The reply tags of the model. The default holds no tags, so a turn never opens a block.
    think: ReplyTags = .{},
    /// The sampling for a turn inside the think block.
    recommended_think: protocol.Sampling = protocol.Sampling.greedy,
    /// The sampling for a turn outside the think block.
    recommended_plain: protocol.Sampling = protocol.Sampling.greedy,
    /// The longest lease a client can keep, at most `limits.max_resume_ttl_ms`. 0 turns it off.
    resume_ttl_max_ms: u32 = 0,
};

/// The bearer secret of a session lease. A holder can resume the session on
/// any connection.
pub const Token = protocol.Token;

/// The refusals of a keep. The wire maps the first two to one answer,
/// because routing already hides the sessions of other connections.
pub const KeepError = error{
    /// No live session holds this id.
    NoSuchSession,
    /// The session is attached to another connection, or detached.
    OtherOwner,
    /// The server maximum is 0, so the server keeps no lease.
    ResumptionOff,
    /// An entry already holds the token. Only a caller fault can reach it.
    TokenInUse,
};

/// The refusals of a resume. One error covers an unknown, a rotated, and an
/// expired token, so a probe learns nothing from the difference.
pub const ResumeError = error{
    NoSuchLease,
    /// The new connection holds its share of the session table.
    ShareFull,
    /// An entry already holds the new token. Only a caller fault can reach it.
    TokenInUse,
};

/// The outcome of a resume. `ready` is false while the entry finishes an
/// opening or append prefill, or the stop of a cut turn. The resume then
/// waits in the entry until it is idle, so the position it names is final.
pub const Resumed = struct {
    session_id: u32,
    ready: bool,
};

pub const ReplyTags = reply_scan.ReplyTags;

pub const Tick = enum { worked, idle };
pub const HandleResult = enum { ok, shutdown };

pub const SessionPhase = enum { free, idle, prefill, decode };

/// What a prefill feeds. A `turn` samples its first token at the end. An `opening` system prompt
/// and an `append` of kept pairs sample nothing. They return the entry to idle with one reply.
const PrefillKind = enum { turn, opening, append };

/// The session table over `SessionPool` and `CodecT`.
pub fn Scheduler(comptime SessionPool: type, comptime CodecT: type) type {
    return struct {
        const Self = @This();

        // -- types ----------------------------------------------------------

        /// The pool can snapshot a KV prefix. Without it the prefix-cache paths compile away.
        const can_snapshot = @hasDecl(SessionPool, "can_snapshot") and SessionPool.can_snapshot;

        /// The codec renders the tool text of a binary request. A codec of whole rendered
        /// conversations has no such render, and its server takes no binary tools.
        const codec_renders_tools = @hasDecl(CodecT, "toolTokens");

        /// The owner of an entry that is not free. A detached entry holds the
        /// deadline of its lease, and no connection reaches it.
        const Owner = union(enum) {
            attached: u32,
            detached: Io.Clock.Timestamp,
        };

        const Lease = struct {
            token: Token,
            ttl_ms: u32,
        };

        /// The last finished request of an entry. A resume reports it, so a
        /// client can tell a complete reply from a cut one.
        const Summary = struct {
            request_id: u32,
            finish: protocol.FinishReason,
            gen_tokens: u32,
            reasoning_tokens: u32,
        };

        /// A resume that waits for the entry to become idle.
        const ResumeWait = struct {
            conn: u32,
            request_id: u32,
        };

        pub const SessionEntry = struct {
            state: SessionPhase = .free,
            proto_id: u32 = 0,
            engine_id: u32 = 0,
            owner: Owner = .{ .attached = 0 },
            lease: ?Lease = null,
            last_done: ?Summary = null,
            resume_wait: ?ResumeWait = null,
            has_system_prompt: bool = false,
            turns_done: u32 = 0,
            kind: PrefillKind = .turn,
            /// The pairs of the append in flight, and the position after each.
            append_n: u16 = 0,
            append_pos: [limits.max_append_pairs]u32 = undefined,
            request_id: u32 = 0,
            turn_tokens: []u32 = &.{},
            /// Prompt size of the turn. It outlives the token buffer for the `done` report.
            turn_prompt_len: u32 = 0,
            fed: usize = 0,
            /// The turn started at position zero, so its prefix is a cache insert candidate.
            caches_prefix: bool = false,
            prefill_seq: u64 = 0,
            max_tokens_turn: u32 = 0,
            generated: u32 = 0,
            last_token: u32 = 0,
            carry: ?u32 = null,
            stop: ?protocol.FinishReason = null,
            think: ReplyTurn = .{},
            pending_event: ?OutEvent = null,
            t_turn_start: Io.Clock.Timestamp = undefined,
            t_prefill_end: Io.Clock.Timestamp = undefined,
        };

        /// The decode rows of one composed step, in admission order.
        const DecodeRows = struct {
            ids: [limits.max_batch]u32 = undefined,
            members: [limits.max_batch]*SessionEntry = undefined,
            out: [limits.max_batch]u32 = undefined,
            n: usize = 0,

            fn engineIds(self: *const DecodeRows) []const u32 {
                return self.ids[0..self.n];
            }

            fn entries(self: *const DecodeRows) []const *SessionEntry {
                return self.members[0..self.n];
            }

            fn tokens(self: *const DecodeRows) []const u32 {
                return self.out[0..self.n];
            }

            fn tokensOut(self: *DecodeRows) []u32 {
                return self.out[0..self.n];
            }
        };

        /// One cache entry that a restore plan offers.
        const PrefixHit = @FieldType(prefix_manager.Restore, "ready");

        /// An entry for a live open or clone. `yielded` names the detached
        /// session that gave its entry up, or is 0 for a free entry.
        const Taken = struct { entry: *SessionEntry, yielded: u32 };

        // -- state ----------------------------------------------------------

        gpa: Allocator,
        io: Io,
        pool: *SessionPool,
        codec: *const CodecT,
        cfg: Config,
        entries: []SessionEntry,
        /// The presence set and the context set of each entry, at its index in `entries`.
        id_sets: SessionIdSets,
        /// Session ids only grow. A resume keeps the id, and a yield or an expiry never returns it.
        next_proto_id: u32 = 1,
        next_prefill_seq: u64 = 1,
        /// Detached entries freed at their deadline.
        lease_expires: u64 = 0,
        /// Detached entries freed for a live open.
        lease_yields: u64 = 0,
        /// Yields before an open or a clone that the engine then refused.
        lease_yields_lost: u64 = 0,
        /// Prefills that a yield or an expiry cut.
        lease_prefills_cut: u64 = 0,
        /// Every lease clock read returns this point in nanoseconds, unless it is `clock_unpinned`.
        /// Tests pin it, and it is atomic because a test thread moves it under the engine thread.
        clock_pin_ns: std.atomic.Value(i64) = .init(clock_unpinned),
        rr_cursor: usize = 0,
        tokens_generated_total: u64 = 0,
        /// Park log lines, one to one. Only the periodic stats line reads it.
        parks: u64 = 0,
        /// Ticks that produced engine work. Only the periodic stats line reads it.
        ticks_worked: u64 = 0,
        /// The prefix cache and its counters. The scheduler owns the tokens that the cache keys on.
        prefix: prefix_manager.PrefixManager,
        t_init: Io.Clock.Timestamp,

        // -- api ------------------------------------------------------------

        pub fn init(
            arena: Allocator,
            gpa: Allocator,
            io: Io,
            pool: *SessionPool,
            codec: *const CodecT,
            cfg_in: Config,
        ) Allocator.Error!Self {
            // Resolve the share, so the scheduler body never reads the sentinel.
            var cfg = cfg_in;
            if (cfg.sessions_per_connection == 0) {
                cfg.sessions_per_connection = cfg.max_sessions;
            }

            // Check the config.
            std.debug.assert(cfg.max_sessions >= 1);
            std.debug.assert(cfg.sessions_per_connection >= 1);
            std.debug.assert(cfg.sessions_per_connection <= cfg.max_sessions);
            std.debug.assert(cfg.max_batch >= 1);
            std.debug.assert(cfg.max_batch <= limits.max_batch);
            std.debug.assert(cfg.model_name.len <= limits.max_model_name_bytes);
            std.debug.assert(cfg.resume_ttl_max_ms <= limits.max_resume_ttl_ms);

            // The CLI patches the engine-derived fields per backend.
            // These two catch an unpatched base.
            std.debug.assert(cfg.max_seq >= 1);
            std.debug.assert(cfg.max_step_rows >= 1);

            // The decode rows of one step must fit the row cap.
            std.debug.assert(cfg.max_batch <= cfg.max_step_rows);
            switch (cfg.prefill) {
                .derived => |width| std.debug.assert(width >= 1 and width <= cfg.max_step_rows),
                .fixed => |n| std.debug.assert(n >= 1),
                .spare_rows => {},
            }

            reply_scan.assertReplyTags(cfg.think, cfg.eos_id, cfg.vocab_size);

            // Allocate the session table and its id sets.
            const entries = try arena.alloc(SessionEntry, cfg.max_sessions);
            for (entries) |*s| {
                s.* = .{};
            }

            const id_sets = try SessionIdSets.init(arena, cfg.max_sessions, cfg.vocab_size);

            return .{
                .gpa = gpa,
                .io = io,
                .pool = pool,
                .codec = codec,
                .cfg = cfg,
                .entries = entries,
                .id_sets = id_sets,
                .prefix = prefix_manager.PrefixManager.init(gpa, io, cfg.cache, can_snapshot),
                .t_init = Io.Clock.Timestamp.now(io, .awake),
            };
        }

        /// Free the prefix cache. Entries are arena-owned and turn tokens are
        /// freed per turn, so the cache is the only gpa state left.
        pub fn deinit(self: *Self) void {
            self.prefix.deinit();
        }

        /// Warm the prefix cache at boot. The manager drives the warm-up
        /// through this same scheduler, so the entries tokenize exactly as
        /// live traffic does.
        pub fn preloadPrefixes(self: *Self) void {
            self.prefix.preload(self, self.cfg.cache.preload, self.cfg.max_seq);
        }

        /// Consume one request. Frees any request-owned text exactly once.
        pub fn handle(self: *Self, req: Request, sink: anytype) HandleResult {
            defer self.checkLeases();

            switch (req.body) {
                .hello => self.reply(sink, req, self.helloAck(req)),
                .ping => self.reply(
                    sink,
                    req,
                    .{ .request_id = req.request_id, .session_id = 0, .body = .pong },
                ),
                .stats => self.reply(sink, req, self.statsAck(req)),
                .session_open => |m| {
                    defer self.gpa.free(m.system_prompt);
                    defer self.gpa.free(m.tools);

                    if (self.refuseFrequency(req, m.sampling, sink)) return .ok;
                    self.handleOpen(req, m.sampling, m.system_prompt, m.tools, sink);
                },
                .session_clone => |m| self.handleClone(req, m.sampling, sink),
                .generate => |m| {
                    defer self.gpa.free(m.text);
                    defer self.gpa.free(m.plain);

                    self.handleGenerate(req, m, sink);
                },
                .session_keep => |m| self.handleKeep(req, m.ttl_ms, sink),
                .session_resume => |m| self.handleResume(req, m.token, sink),
                .session_append => |m| {
                    defer self.gpa.free(m.bytes);

                    self.handleAppend(req, m.pairs(), sink);
                },
                .cancel => self.handleCancel(req, sink),
                .session_close => self.handleClose(req, sink),
                .conn_closed => self.sweepConn(req.conn),
                .wakeup => {}, // the tick that follows does the actual retry

                .shutdown => return self.handleShutdown(req, sink),
            }

            return .ok;
        }

        /// One unit of engine work. `.idle` when nothing is runnable. A parked event waits on the
        /// writer, so it is not runnable. A stopped turn that awaits its `done` is runnable.
        pub fn tick(self: *Self, sink: anytype) Tick {
            // An idle tick records no span, so a polling engine fills no ring.
            const sp = span.begin(.sched_tick);
            const t = self.tickWork(sink);
            if (t != .idle) {
                sp.end();
            }

            return t;
        }

        // -- request handlers -----------------------------------------------

        pub fn helloAck(self: *const Self, req: Request) OutEvent {
            var body: OutEvent.Body = .{ .hello_ack = .{
                .max_seq = self.cfg.max_seq,
                .max_sessions = self.cfg.max_sessions,
                .max_batch = self.cfg.max_batch,
                .vocab_size = self.cfg.vocab_size,
                .eos_id = self.cfg.eos_id,
                .think_mode = self.cfg.think.mode(),
                .think_budget = self.cfg.think.budget,
                .tool_form = self.toolForm(),
                .resume_ttl_max_ms = self.cfg.resume_ttl_max_ms,
                .recommended_think = self.cfg.recommended_think,
                .recommended_plain = self.cfg.recommended_plain,
                .name_len = @intCast(self.cfg.model_name.len),
                .name = undefined,
            } };
            @memcpy(body.hello_ack.name[0..self.cfg.model_name.len], self.cfg.model_name);
            return .{ .request_id = req.request_id, .session_id = 0, .body = body };
        }

        fn statsAck(self: *const Self, req: Request) OutEvent {
            var open: u16 = 0;
            var decoding: u16 = 0;
            for (self.entries) |*entry| {
                if (entry.state != .free) {
                    open += 1;
                }

                if (entry.state == .decode) {
                    decoding += 1;
                }
            }

            const now = Io.Clock.Timestamp.now(self.io, .awake);
            return .{ .request_id = req.request_id, .session_id = 0, .body = .{ .stats_ack = .{
                .sessions_open = open,
                .sessions_decoding = decoding,
                .tokens_generated_total = self.tokens_generated_total,
                .uptime_ms = @intFromFloat(@max(0, time.msBetweenF32(self.t_init, now))),
            } } };
        }

        fn handleOpen(
            self: *Self,
            req: Request,
            sampling: protocol.Sampling,
            system_prompt: []const u8,
            tools: []const u8,
            sink: anytype,
        ) void {
            if (tools.len > 0 and self.toolForm() == .none) {
                return self.refuseNoSession(req, sink, .forbidden, no_call_tags_detail);
            }

            // Bind an entry to a new engine session.
            const taken = self.admitEntry(req, sink) orelse return;
            const entry = taken.entry;
            const engine_id = self.pool.create(
                sampling.seed,
                self.samplerParams(entry, sampling),
            ) catch {
                self.yieldLost(taken, "open");
                self.refuseNoSession(req, sink, .sessions_exhausted, "no free session");
                return;
            };
            entry.* = .{
                .state = .idle,
                .proto_id = self.next_proto_id,
                .engine_id = engine_id,
                .owner = .{ .attached = req.conn },
                .request_id = req.request_id,
            };
            self.id_sets.clearBoth(self.indexOf(entry));
            self.yieldDone(taken, entry.proto_id);
            log.info(
                "admit: session {d} engine {d} conn {d}",
                .{ entry.proto_id, engine_id, req.conn },
            );
            self.next_proto_id += 1;

            // An empty system prompt with no tools ends the open here.
            if (system_prompt.len == 0 and tools.len == 0) return self.emitOpened(entry, sink);

            // Tokenize the system block, and refuse one past the window.
            const tokens = self.openTokens(system_prompt, tools) catch |err| {
                self.dropEntry(entry);
                const detail: []const u8 = switch (err) {
                    error.ToolsUnusable => "the tool list is not a JSON array of tools",
                    error.ToolsUnsupported => "this model takes its tools in a user turn",
                    error.TokenizeFailed => "tokenize failed",
                };
                const code: protocol.ErrorCode = if (err == error.TokenizeFailed)
                    .internal
                else
                    .forbidden;
                self.refuseNoSession(req, sink, code, detail);
                return;
            };
            const window = self.pool.capacityRemaining(engine_id);
            if (tokens.len > window) {
                self.gpa.free(tokens);
                self.dropEntry(entry);
                var detail: [detail_max]u8 = undefined;
                const msg = systemTooLongDetail(&detail, tokens.len, window);
                self.refuseNoSession(req, sink, .turn_too_long, msg);
                return;
            }

            entry.has_system_prompt = true;
            self.startPrefill(entry, req.request_id, tokens, .opening, sink);
        }

        /// Fork an open session: shared context, new seed and sampling, new protocol id. The source
        /// must be between turns, because a client cannot reason about a half-written fork.
        fn handleClone(self: *Self, req: Request, sampling: protocol.Sampling, sink: anytype) void {
            if (comptime !SessionPool.can_clone) {
                return self.refuse(req, sink, .internal, "clone unsupported on this backend");
            }

            const source = self.idleSession(req, sink) orelse return;
            if (self.refuseFrequency(req, sampling, sink)) return;

            // Fork the engine session into an entry.
            const taken = self.admitEntry(req, sink) orelse return;
            const entry = taken.entry;
            const engine_id = self.pool.clone(
                source.engine_id,
                sampling.seed,
                self.samplerParams(entry, sampling),
            ) catch |err| {
                // A fork needs both sides VRAM-resident, so tiered KV can refuse. Name the
                // reason: a client that reads "no free session" retries the wrong thing.
                const detail: []const u8 = if (err == error.RamBudgetExceeded)
                    "kv ram budget refused the clone"
                else if (err == error.NoEvictableSlot)
                    "no evictable slot for the clone"
                else
                    "no free session";

                self.yieldLost(taken, "clone");
                self.refuseNoSession(req, sink, .sessions_exhausted, detail);
                return;
            };

            // Fill the entry from the source.
            entry.* = .{
                .state = .idle,
                .proto_id = self.next_proto_id,
                .engine_id = engine_id,
                .owner = .{ .attached = req.conn },
                .has_system_prompt = source.has_system_prompt,
                .turns_done = source.turns_done,
                .carry = source.carry,
                .request_id = req.request_id,
            };
            // A clone shares the context of its source, but its presence set starts empty.
            self.id_sets.copyContext(self.indexOf(entry), self.indexOf(source));
            self.yieldDone(taken, entry.proto_id);
            log.info(
                "clone: session {d} from {d} engine {d}",
                .{ entry.proto_id, source.proto_id, engine_id },
            );
            self.next_proto_id += 1;
            self.emitOpened(entry, sink);
        }

        fn handleGenerate(
            self: *Self,
            req: Request,
            m: @FieldType(Request.Body, "generate"),
            sink: anytype,
        ) void {
            const entry = self.idleSession(req, sink) orelse return;

            if (m.sampling) |sampling| {
                if (self.refuseFrequency(req, sampling, sink)) return;
            }

            // The render and the entry read this one value, so the tail of the wrap and the think
            // state agree.
            const think_cfg = &self.cfg.think;
            const think = ReplyTurn.beginTools(
                think_cfg,
                m.think_open,
                m.think_budget,
                m.tools,
            ) catch |err| {
                const detail = switch (err) {
                    error.NoThinkTags => "this model has no think tags",
                    error.NoForcedClose => "this model has no forced close",
                    error.NoCallTags => no_call_tags_detail,
                };
                return self.refuse(req, sink, .forbidden, detail);
            };

            if (m.reseed) std.debug.assert(m.sampling != null);
            if (m.tool_results) {
                if (self.toolForm() == .none) {
                    return self.refuse(req, sink, .forbidden, no_call_tags_detail);
                }
                if (entry.turns_done == 0) {
                    return self.refuse(req, sink, .forbidden, results_first_detail);
                }
            }

            // Encode the turn, with any carried token first.
            const tokens = self.encodeTurn(req, entry, m, think.think_on, sink) orelse return;

            // Every refusal is behind, so a refused turn leaves the sampler
            // of the session unchanged.
            if (m.sampling) |sampling| {
                self.pool.setParams(entry.engine_id, self.samplerParams(entry, sampling));
                // Only an explicit reseed restarts the stream, so a client
                // that resends its sampling keeps one stream per session.
                if (m.reseed) {
                    self.pool.reseed(entry.engine_id, sampling.seed);
                }
            }

            // Reset the turn state.
            entry.max_tokens_turn = m.max_tokens;
            entry.generated = 0;
            entry.think = think;
            entry.t_turn_start = Io.Clock.Timestamp.now(self.io, .awake);
            self.id_sets.clearPresence(self.indexOf(entry));

            // The echo of a block that the render opens goes out before the prefill.
            if (think.region == .reasoning) {
                self.emitEcho(entry, req.request_id, sink);
            }

            std.debug.assert(entry.think.region == think.region);
            if (entry.think.budget > 0) std.debug.assert(self.cfg.think.hasThink());

            self.startPrefill(entry, req.request_id, tokens, .turn, sink);
        }

        /// The tokens of a turn, with any carried token first, or a refusal. A turn that does not
        /// fit keeps the carry, because the carried token stays pending for the next turn.
        fn encodeTurn(
            self: *Self,
            req: Request,
            entry: *SessionEntry,
            m: @FieldType(Request.Body, "generate"),
            open: bool,
            sink: anytype,
        ) ?[]u32 {
            const turn = turnKind(entry.has_system_prompt, entry.turns_done);
            if (m.tool_results) std.debug.assert(turn == .continuation);

            const encoded = self.turnIds(turn, m, open) catch |err| {
                const detail = switch (err) {
                    error.ToolsUnsupported => "this model takes no tool results",
                    error.TokenizeFailed => "tokenize failed",
                };
                const code: protocol.ErrorCode = if (err == error.TokenizeFailed)
                    .internal
                else
                    .forbidden;
                self.refuse(req, sink, code, detail);
                return null;
            };
            const carry_before = entry.carry;
            const tokens = self.withCarry(entry, encoded) catch {
                self.gpa.free(encoded);
                self.refuse(req, sink, .internal, "oom");
                return null;
            };

            const room = self.pool.capacityRemaining(entry.engine_id);
            if (tokens.len <= room) return tokens;

            self.gpa.free(tokens);
            entry.carry = carry_before;
            var detail: [detail_max]u8 = undefined;
            const msg = turnTooLongDetail(&detail, tokens.len, room);
            self.refuse(req, sink, .turn_too_long, msg);
            return null;
        }

        /// Feed kept pairs into an idle session, with the guards of `handleGenerate`. A set that
        /// does not fit refuses whole. A carried token of a cut turn joins the first pair.
        fn handleAppend(
            self: *Self,
            req: Request,
            pairs: protocol.AppendPairs,
            sink: anytype,
        ) void {
            std.debug.assert(pairs.n >= 1);
            std.debug.assert(pairs.n <= limits.max_append_pairs);

            const entry = self.idleSession(req, sink) orelse return;

            // Render every pair before any row moves.
            var ends: [limits.max_append_pairs]u32 = undefined;
            var ids = self.renderPairs(req, entry, pairs, &ends, sink) orelse return;

            // Refuse a set past the room.
            const room = self.pool.capacityRemaining(entry.engine_id);
            if (ids.items.len > room) {
                var detail: [detail_max]u8 = undefined;
                const msg = turnTooLongDetail(&detail, ids.items.len, room);
                return self.appendFailed(req, &ids, sink, .turn_too_long, msg);
            }

            // Record the position after each pair.
            const pos0 = self.pool.posOf(entry.engine_id);
            for (ends[0..pairs.n], entry.append_pos[0..pairs.n]) |end, *pos| {
                pos.* = pos0 + end;
            }

            entry.append_n = pairs.n;
            log.info(
                "append: session {d}, {d} pairs, {d} tokens, pos {d} -> {d}",
                .{ entry.proto_id, pairs.n, ids.items.len, pos0, entry.append_pos[pairs.n - 1] },
            );

            // Start the prefill.
            const tokens = ids.toOwnedSlice(self.gpa) catch {
                return self.appendFailed(req, &ids, sink, .internal, "oom");
            };
            if (tokens.len == 0) {
                // Empty pairs of a template-free family render to no token.
                self.gpa.free(tokens);
                entry.request_id = req.request_id;
                entry.kind = .append;
                self.emitAppended(entry, sink);
                self.endPrefill(entry, .idle, sink);
                return;
            }

            self.startPrefill(entry, req.request_id, tokens, .append, sink);
        }

        /// The ids of `pairs` after any carried token, or a refusal. `ends` gets the id count after
        /// each pair.
        fn renderPairs(
            self: *Self,
            req: Request,
            entry: *const SessionEntry,
            pairs: protocol.AppendPairs,
            ends: *[limits.max_append_pairs]u32,
            sink: anytype,
        ) ?std.ArrayList(u32) {
            var ids: std.ArrayList(u32) = .empty;
            if (entry.carry) |c| {
                ids.append(self.gpa, c) catch {
                    self.appendFailed(req, &ids, sink, .internal, "oom");
                    return null;
                };
            }

            var it = pairs.iterator();
            var i: u16 = 0;
            // One pass per pair. The decoder bounds the count.
            while (it.next()) |pair| : (i += 1) {
                const order = turnOrder(entry.has_system_prompt, entry.turns_done + i);
                const toks = self.codec.pairTokens(
                    self.gpa,
                    order,
                    pair.user,
                    pair.assistant,
                ) catch |err| {
                    const detail: []const u8 = if (err == error.AppendUnsupported)
                        "append unsupported"
                    else
                        "tokenize failed";

                    self.appendFailed(req, &ids, sink, .internal, detail);
                    return null;
                };
                defer self.gpa.free(toks);

                ids.appendSlice(self.gpa, toks) catch {
                    self.appendFailed(req, &ids, sink, .internal, "oom");
                    return null;
                };
                ends[i] = @intCast(ids.items.len);
            }

            std.debug.assert(i == pairs.n);
            return ids;
        }

        /// A refused append feeds no row and keeps the carry.
        fn appendFailed(
            self: *Self,
            req: Request,
            ids: *std.ArrayList(u32),
            sink: anytype,
            code: protocol.ErrorCode,
            detail: []const u8,
        ) void {
            ids.deinit(self.gpa);
            self.refuse(req, sink, code, detail);
        }

        fn handleCancel(self: *Self, req: Request, sink: anytype) void {
            const entry = self.sessionOf(req, sink) orelse return;
            if (entry.resume_wait != null) return self.refuseWaiting(req, sink);
            switch (entry.state) {
                // An opening has no turn to cut, and its open must end with `session_opened`.
                // So the opening prefill runs on, as it does at a drop.
                .prefill => switch (entry.kind) {
                    .turn => self.cancelTurn(entry),
                    .append => self.cancelAppend(entry, sink),
                    .opening => {},
                },
                .decode => self.cancelTurn(entry),
                else => {}, // an idle cancel has nothing in flight, so it is a no-op
            }
        }

        fn handleClose(self: *Self, req: Request, sink: anytype) void {
            const entry = self.sessionOf(req, sink) orelse return;
            // The client has no `resumed` reply yet, so it cannot know the
            // session it closes. It closes it after the reply.
            if (entry.resume_wait != null) return self.refuseWaiting(req, sink);
            // A failed flush disconnects, and the sweep of that connection
            // releases the entry.
            if (!self.flushParked(entry, sink)) return;

            self.reply(sink, req, .{
                .request_id = req.request_id,
                .session_id = entry.proto_id,
                .body = .session_closed,
            });
            self.releaseEntry(entry);
        }

        /// Stop the server: cancel every turn, log the stats, and acknowledge.
        fn handleShutdown(self: *Self, req: Request, sink: anytype) HandleResult {
            // Connection 0 is the process owner.
            if (!self.cfg.allow_shutdown and req.conn != 0) {
                self.refuseNoSession(req, sink, .forbidden, "shutdown not allowed");
                return .ok;
            }

            self.cancelAll(sink);
            self.logStats();
            self.reply(
                sink,
                req,
                .{ .request_id = req.request_id, .session_id = 0, .body = .shutdown_ack },
            );
            return .shutdown;
        }

        /// Refuse `req` with an error event on its session.
        fn refuse(
            self: *Self,
            req: Request,
            sink: anytype,
            code: protocol.ErrorCode,
            detail: []const u8,
        ) void {
            self.reply(sink, req, OutEvent.fail(req.request_id, req.session_id, code, detail));
        }

        /// Refuse `req` with an error event that names no session.
        fn refuseNoSession(
            self: *Self,
            req: Request,
            sink: anytype,
            code: protocol.ErrorCode,
            detail: []const u8,
        ) void {
            self.reply(sink, req, OutEvent.fail(req.request_id, 0, code, detail));
        }

        /// The call syntax that `hello_ack` names: the form of a codec with a tool render when the
        /// reply tags hold the call tags, else none.
        fn toolForm(self: *const Self) protocol.ToolForm {
            if (comptime !codec_renders_tools) return .none;
            if (!self.cfg.think.hasCalls()) return .none;

            return self.codec.toolForm();
        }

        /// The ids of a system block, with the tool list when the open names one. A system block
        /// has no think tail, so the switch changes no id.
        fn openTokens(
            self: *Self,
            system_prompt: []const u8,
            tools: []const u8,
        ) error{ ToolsUnusable, ToolsUnsupported, TokenizeFailed }![]u32 {
            const open = self.cfg.think.open_default;
            if (tools.len == 0) {
                return self.codec.turnTokens(self.gpa, .system, system_prompt, &.{}, open) catch
                    error.TokenizeFailed;
            }

            if (comptime !codec_renders_tools) unreachable;
            std.debug.assert(self.toolForm() != .none);
            const text: event.ToolText = .{
                .open = .{ .system_prompt = system_prompt, .tools_json = tools },
            };
            return self.codec.toolTokens(self.gpa, text, open) catch |err| switch (err) {
                error.ToolsUnusable => error.ToolsUnusable,
                error.ToolsUnsupported => error.ToolsUnsupported,
                else => error.TokenizeFailed,
            };
        }

        /// The ids of a turn: the user wrap, or with tool results the result turn.
        fn turnIds(
            self: *Self,
            turn: event.TurnKind,
            m: @FieldType(Request.Body, "generate"),
            open: bool,
        ) error{ ToolsUnsupported, TokenizeFailed }![]u32 {
            if (!m.tool_results) {
                return self.codec.turnTokens(self.gpa, turn, m.text, m.plain, open) catch
                    error.TokenizeFailed;
            }

            if (comptime !codec_renders_tools) unreachable;
            std.debug.assert(m.plain.len == 0);
            // The reader decoded the records, and the text is a copy of them.
            const records = protocol.toolResultsOf(m.text) catch unreachable;
            return self.codec.toolTokens(self.gpa, .{ .results = records }, open) catch |err| {
                return switch (err) {
                    error.ToolsUnsupported => error.ToolsUnsupported,
                    else => error.TokenizeFailed,
                };
            };
        }

        /// The entry of the session that `req` names. A refusal goes out when none matches.
        fn sessionOf(self: *Self, req: Request, sink: anytype) ?*SessionEntry {
            return self.entryByProto(req.session_id, req.conn) orelse {
                self.refuse(req, sink, .unknown_session, "no such session");
                return null;
            };
        }

        /// The entry of a session between turns, with its parked event sent. A refusal or a
        /// disconnect ends the request when the session is not ready for a new one.
        fn idleSession(self: *Self, req: Request, sink: anytype) ?*SessionEntry {
            const entry = self.sessionOf(req, sink) orelse return null;
            if (entry.resume_wait != null) {
                self.refuseWaiting(req, sink);
                return null;
            }

            if (!self.flushParked(entry, sink)) return null;

            std.debug.assert(entry.pending_event == null);
            if (entry.state != .idle) {
                self.refuse(req, sink, .session_busy, "turn in flight");
                return null;
            }

            return entry;
        }

        /// The server has no frequency penalty yet. A request that asks for
        /// one fails whole and changes nothing, so the value is never dropped.
        /// Returns true when it refused the request.
        fn refuseFrequency(
            self: *Self,
            req: Request,
            sampling: protocol.Sampling,
            sink: anytype,
        ) bool {
            std.debug.assert(@abs(sampling.frequency_penalty) <= protocol.frequency_penalty_max);

            if (sampling.frequency_penalty == 0) return false;

            self.refuse(req, sink, .forbidden, protocol.frequency_unsupported_detail);
            return true;
        }

        // -- the session lease ----------------------------------------------

        /// The wire form of `keepLease`. A keep on a waiting resume is busy,
        /// because the client has no `resumed` reply yet. The handler draws
        /// a new token for a collision, and it never sends that refusal.
        fn handleKeep(self: *Self, req: Request, ttl_ms: u32, sink: anytype) void {
            const entry = self.sessionOf(req, sink) orelse return;
            if (entry.resume_wait != null) return self.refuseWaiting(req, sink);
            // A failed flush disconnects, and the sweep of that connection
            // handles the entry.
            if (!self.flushParked(entry, sink)) return;

            // Keep with a new token, and retry a draw that an entry already holds.
            var draws: u32 = 0;
            while (draws < token_draws_max) : (draws += 1) {
                // A keep that drops the lease or that resumption refuses
                // reads no token, so it draws none.
                const token: Token = if (ttl_ms == 0 or self.cfg.resume_ttl_max_ms == 0)
                    @splat(0)
                else
                    drawToken(self.io) catch {
                        return self.refuse(req, sink, .internal, "no secure random source");
                    };

                const id = entry.proto_id;
                const granted = self.keepLease(id, req.conn, ttl_ms, token) catch |err| {
                    const code: protocol.ErrorCode, const detail: []const u8 = switch (err) {
                        error.TokenInUse => continue,
                        error.ResumptionOff => .{ .forbidden, "resumption is off" },
                        error.NoSuchSession, error.OtherOwner => .{
                            .unknown_session,
                            "no such session",
                        },
                    };
                    return self.refuse(req, sink, code, detail);
                };
                const sent: Token = if (granted > 0) token else @splat(0);
                if (granted > 0) std.debug.assert(std.mem.eql(u8, &entry.lease.?.token, &token));

                self.reply(
                    sink,
                    req,
                    .{ .request_id = req.request_id, .session_id = entry.proto_id, .body = .{
                        .kept = .{ .granted_ms = granted, .token = sent },
                    } },
                );
                return;
            }

            self.refuse(req, sink, .internal, "token draws collided");
        }

        /// The wire form of `resumeLease`. One answer covers an unknown, a rotated, and an expired
        /// token. The guards run in the order of `resumeLease`. Only a match draws a token, so a
        /// probe costs the source nothing.
        fn handleResume(self: *Self, req: Request, token: Token, sink: anytype) void {
            // With resumption off no entry holds a lease, so no draw is due.
            if (self.cfg.resume_ttl_max_ms == 0) {
                return self.refuse(req, sink, .unknown_session, "no such lease");
            }

            self.expireDetached(self.readClock());
            if (self.shareFull(req.conn)) {
                return self.refuse(req, sink, .sessions_exhausted, detail_share_full);
            }

            if (self.entryByToken(token) == null) {
                return self.refuse(req, sink, .unknown_session, "no such lease");
            }

            // Rotate the token, and retry a draw that an entry already holds.
            var draws: u32 = 0;
            while (draws < token_draws_max) : (draws += 1) {
                const new_token = drawToken(self.io) catch {
                    return self.refuse(req, sink, .internal, "no secure random source");
                };
                const r = self.resumeLease(
                    req.conn,
                    req.request_id,
                    token,
                    self.readClock(),
                    new_token,
                ) catch |err| {
                    const code: protocol.ErrorCode, const detail: []const u8 = switch (err) {
                        error.TokenInUse => continue,
                        error.NoSuchLease => .{ .unknown_session, "no such lease" },
                        error.ShareFull => .{ .sessions_exhausted, detail_share_full },
                    };
                    return self.refuse(req, sink, code, detail);
                };

                // Answer at once, or at the idle transition.
                const entry = self.entryByProto(r.session_id, req.conn).?;
                if (r.ready) {
                    std.debug.assert(entry.state == .idle);

                    self.emitOrPark(entry, sink, self.resumedEvent(entry, req.request_id));
                } else {
                    std.debug.assert(entry.resume_wait != null);
                }

                return;
            }

            self.refuse(req, sink, .internal, "token draws collided");
        }

        /// The `resumed` reply of an idle entry. It names the token, the final
        /// position, and the last finished request.
        fn resumedEvent(self: *Self, entry: *const SessionEntry, request_id: u32) OutEvent {
            std.debug.assert(entry.state == .idle);
            std.debug.assert(entry.resume_wait == null);

            const lease = entry.lease.?;
            const last: ?protocol.LastDone = if (entry.last_done) |d| .{
                .request_id = d.request_id,
                .finish = d.finish,
                .gen_tokens = d.gen_tokens,
                .reasoning_tokens = d.reasoning_tokens,
            } else null;

            return .{
                .request_id = request_id,
                .session_id = entry.proto_id,
                .body = .{ .resumed = .{
                    .token = lease.token,
                    .kv_pos = self.pool.posOf(entry.engine_id),
                    .turns_done = entry.turns_done,
                    .last = last,
                } },
            };
        }

        /// The refusal of a request on an entry whose resume still waits. The
        /// client has no `resumed` answer yet, so the session is busy.
        fn refuseWaiting(self: *Self, req: Request, sink: anytype) void {
            self.refuse(req, sink, .session_busy, "resume in flight");
        }

        /// Keep session `proto_id` of connection `conn` with `token` for at most `ttl_ms`. Returns
        /// the granted time to live. A zero drops the lease. A new token replaces the old one. The
        /// wire handler draws `token` with `drawToken` and no other source.
        pub fn keepLease(
            self: *Self,
            proto_id: u32,
            conn: u32,
            ttl_ms: u32,
            token: Token,
        ) KeepError!u32 {
            defer self.checkLeases();

            const entry = self.entryById(proto_id) orelse return error.NoSuchSession;
            switch (entry.owner) {
                .attached => |c| if (c != conn) return error.OtherOwner,
                .detached => return error.OtherOwner,
            }

            if (ttl_ms == 0) {
                entry.lease = null;
                log.info("keep: session {d}, lease dropped", .{proto_id});
                return 0;
            }

            if (self.cfg.resume_ttl_max_ms == 0) return error.ResumptionOff;
            // The check stays in every build mode, because a duplicate token gives one client
            // the session of another.
            if (self.entryByToken(token) != null) return error.TokenInUse;

            // A zero token is the wire form of no lease.
            std.debug.assert(!std.mem.allEqual(u8, &token, 0));
            const granted = @min(ttl_ms, self.cfg.resume_ttl_max_ms);
            entry.lease = .{ .token = token, .ttl_ms = granted };
            log.info("keep: session {d}, lease {d} ms", .{ proto_id, granted });
            std.debug.assert(granted >= 1);
            return granted;
        }

        /// Connection `conn` presents `token` at `now`, and the entry then holds `new_token`. See
        /// "Resume" in the header. The wire handler draws `new_token` with `drawToken` and no other
        /// source.
        pub fn resumeLease(
            self: *Self,
            conn: u32,
            request_id: u32,
            token: Token,
            now: Io.Clock.Timestamp,
            new_token: Token,
        ) ResumeError!Resumed {
            defer self.checkLeases();

            std.debug.assert(!std.mem.allEqual(u8, &new_token, 0));

            // A resume is an admission, so it runs the expiry scan first. A
            // entry at its deadline is then free, and its token is gone.
            self.expireDetached(now);
            if (self.entryByToken(new_token) != null) return error.TokenInUse;
            if (self.shareFull(conn)) return error.ShareFull;

            // Move the entry to the new connection.
            const entry = self.entryByToken(token) orelse return error.NoSuchLease;
            switch (entry.owner) {
                .attached => |c| {
                    log.info("takeover: session {d} conn {d} -> {d}", .{ entry.proto_id, c, conn });
                    self.dropEffect(entry);
                },
                // The scan above freed every entry at its deadline.
                .detached => |d| std.debug.assert(now.raw.nanoseconds < d.raw.nanoseconds),
            }

            entry.owner = .{ .attached = conn };
            entry.lease.?.token = new_token;

            // Answer at once, or wait in the entry until it is idle.
            const ready = entry.state == .idle;
            std.debug.assert(entry.resume_wait == null);
            std.debug.assert(entry.pending_event == null);
            if (ready) {
                log.info("resume: session {d} conn {d}", .{ entry.proto_id, conn });
            } else {
                entry.resume_wait = .{ .conn = conn, .request_id = request_id };
                log.info("resume: session {d} conn {d} waits for idle", .{ entry.proto_id, conn });
            }

            return .{ .session_id = entry.proto_id, .ready = ready };
        }

        fn sweepConn(self: *Self, conn: u32) void {
            log.debug("sweep: conn {d}", .{conn});
            self.detachConn(conn, self.readClock());
        }

        /// The end of connection `conn` at `now`. An entry with no lease frees. A leased entry
        /// detaches until `now` plus its time to live, after the drop effect.
        pub fn detachConn(self: *Self, conn: u32, now: Io.Clock.Timestamp) void {
            defer self.checkLeases();

            for (self.entries) |*entry| {
                if (entry.state == .free or !attachedTo(entry, conn)) continue;

                const lease = entry.lease orelse {
                    self.releaseEntry(entry);
                    continue;
                };
                self.dropEffect(entry);
                const deadline = now.addDuration(msDuration(lease.ttl_ms));
                const bound = now.addDuration(msDuration(self.cfg.resume_ttl_max_ms));
                std.debug.assert(deadline.raw.nanoseconds <= bound.raw.nanoseconds);
                entry.owner = .{ .detached = deadline };
                log.info("detach: session {d}, lease {d} ms", .{ entry.proto_id, lease.ttl_ms });
            }

            // Postcondition: no session is attached to the connection. The loop above frees or
            // detaches each one, and an emit names only an attached session or a request sender.
            for (self.entries) |*entry| {
                std.debug.assert(entry.state == .free or !attachedTo(entry, conn));
            }
        }

        /// The lazy expiry scan at `now`. It frees every detached entry at or
        /// past its deadline, after it cancels the prefill in flight.
        pub fn expireDetached(self: *Self, now: Io.Clock.Timestamp) void {
            for (self.entries) |*entry| {
                if (!expired(entry, now)) continue;

                self.lease_expires += 1;
                log.info(
                    "expire: session {d}, {d} expired",
                    .{ entry.proto_id, self.lease_expires },
                );
                self.releaseDetached(entry);
            }
        }

        /// The drop effect on one entry. A turn takes the cancel rule. An opening or append prefill
        /// runs on, because it rebuilds context that the client asked for. A parked event and a
        /// waiting resume belong to the old connection, so they go.
        fn dropEffect(self: *Self, entry: *SessionEntry) void {
            std.debug.assert(entry.state != .free);
            std.debug.assert(entry.owner == .attached);

            switch (entry.state) {
                .decode => self.cancelTurn(entry),
                .prefill => switch (entry.kind) {
                    .turn => self.cancelTurn(entry),
                    .opening, .append => {},
                },
                .idle, .free => {},
            }

            entry.pending_event = null;
            entry.resume_wait = null;
        }

        /// Release a detached entry. A prefill in flight stops first, so no
        /// row of the released session reaches the engine.
        fn releaseDetached(self: *Self, entry: *SessionEntry) void {
            std.debug.assert(entry.owner == .detached);
            std.debug.assert(entry.pending_event == null);

            if (entry.state == .prefill) {
                // The drop cancelled any turn, so only these two remain.
                std.debug.assert(entry.kind == .opening or entry.kind == .append);

                self.lease_prefills_cut += 1;
                log.info(
                    "stop: session {d} {t} prefill cancelled after {d} of {d} tokens",
                    .{ entry.proto_id, entry.kind, entry.fed, entry.turn_tokens.len },
                );
                self.gpa.free(entry.turn_tokens);
                entry.turn_tokens = &.{};
                entry.state = .idle;
                entry.kind = .turn;
            }

            std.debug.assert(entry.state != .prefill);
            self.releaseEntry(entry);
        }

        /// Send a waiting resume at the moment its entry becomes idle. Every idle transition calls
        /// it, so no request can reach the entry between the two. The events before it went, so the
        /// cell is empty.
        fn deliverResume(self: *Self, entry: *SessionEntry, sink: anytype) void {
            std.debug.assert(entry.state == .idle);

            const wait = entry.resume_wait orelse return;
            std.debug.assert(attachedTo(entry, wait.conn));
            std.debug.assert(entry.pending_event == null);
            log.info(
                "resume ready: session {d} conn {d} at pos {d}",
                .{ entry.proto_id, wait.conn, self.pool.posOf(entry.engine_id) },
            );
            entry.resume_wait = null;
            self.emitOrPark(entry, sink, self.resumedEvent(entry, wait.request_id));
        }

        /// An entry for a new session, within the share of the connection, or a refusal.
        fn admitEntry(self: *Self, req: Request, sink: anytype) ?Taken {
            if (self.leaseNow()) |now| {
                self.expireDetached(now);
            }

            if (self.shareFull(req.conn)) {
                self.refuseNoSession(req, sink, .sessions_exhausted, detail_share_full);
                return null;
            }

            return self.freeEntry() orelse {
                self.refuseNoSession(req, sink, .sessions_exhausted, "no free session");
                return null;
            };
        }

        /// The first free entry, else the detached entry that yields. A lease
        /// never blocks a live client. The caller reports the yield with its
        /// outcome, through `yieldDone` or `yieldLost`, as one event.
        fn freeEntry(self: *Self) ?Taken {
            for (self.entries) |*entry| {
                if (entry.state == .free) return .{ .entry = entry, .yielded = 0 };
            }

            const i = pickYield(self.entries) orelse return null;
            const entry = &self.entries[i];
            const yielded = entry.proto_id;
            std.debug.assert(yielded != 0);
            self.releaseDetached(entry);
            std.debug.assert(entry.state == .free);
            return .{ .entry = entry, .yielded = yielded };
        }

        fn yieldDone(self: *Self, taken: Taken, proto_id: u32) void {
            if (taken.yielded == 0) return;

            std.debug.assert(taken.entry.proto_id == proto_id);
            self.lease_yields += 1;
            log.info(
                "yield: session {d} for session {d}, {d} yielded",
                .{ taken.yielded, proto_id, self.lease_yields },
            );
        }

        /// A yield before an engine refusal loses the detached session. The release must come
        /// first, because the engine has no free session before it. An open cannot fail then,
        /// because the engine holds one session per KV slot. A clone on tiered KV can.
        fn yieldLost(self: *Self, taken: Taken, what: []const u8) void {
            if (taken.yielded == 0) return;

            std.debug.assert(taken.entry.state == .free);
            self.lease_yields += 1;
            self.lease_yields_lost += 1;
            log.info(
                "yield: session {d} lost, the engine refused the {s}, {d} lost",
                .{ taken.yielded, what, self.lease_yields_lost },
            );
        }

        /// Whether `conn` already holds its share of the session table. Open
        /// and clone check it before they take an entry, so no connection ever
        /// holds more than its share.
        fn shareFull(self: *const Self, conn: u32) bool {
            const share = self.cfg.sessions_per_connection;
            std.debug.assert(share >= 1);
            std.debug.assert(share <= self.cfg.max_sessions);
            var held: u32 = 0;
            for (self.entries) |*entry| {
                if (entry.state != .free and attachedTo(entry, conn)) {
                    held += 1;
                }
            }

            std.debug.assert(held <= share);
            return held == share;
        }

        /// The entry that holds `token`. Every compare runs in constant
        /// time, so the scan time does not depend on the token bytes.
        fn entryByToken(self: *Self, token: Token) ?*SessionEntry {
            var found: ?*SessionEntry = null;
            for (self.entries) |*entry| {
                const lease = entry.lease orelse continue;
                if (std.crypto.timing_safe.eql(Token, lease.token, token)) {
                    std.debug.assert(found == null);

                    found = entry;
                }
            }

            if (found) |entry| std.debug.assert(entry.state != .free);

            return found;
        }

        /// The sessions attached to connection `conn`. The engine thread calls it after a request
        /// that attaches a session or takes one away.
        pub fn sessionsOf(self: *const Self, conn: u32) u32 {
            var n: u32 = 0;
            for (self.entries) |*entry| {
                if (entry.state != .free and attachedTo(entry, conn)) {
                    n += 1;
                }
            }

            return n;
        }

        fn attachedTo(entry: *const SessionEntry, conn: u32) bool {
            return switch (entry.owner) {
                .attached => |c| c == conn,
                .detached => false,
            };
        }

        /// The connection of an attached entry. Only an attached entry emits.
        fn connOf(entry: *const SessionEntry) u32 {
            return entry.owner.attached;
        }

        /// A detached entry at or past its deadline.
        fn expired(entry: *const SessionEntry, now: Io.Clock.Timestamp) bool {
            if (entry.state == .free) return false;
            return switch (entry.owner) {
                .attached => false,
                .detached => |d| d.raw.nanoseconds <= now.raw.nanoseconds,
            };
        }

        /// The entry that yields to a live open: the detached entry with the
        /// earliest deadline, then the lowest index.
        fn pickYield(entries: []const SessionEntry) ?usize {
            var best: ?usize = null;
            for (entries, 0..) |*entry, i| {
                if (entry.state == .free) continue;

                const d = switch (entry.owner) {
                    .attached => continue,
                    .detached => |d| d,
                };

                if (best) |b| {
                    if (d.raw.nanoseconds >= entries[b].owner.detached.raw.nanoseconds) continue;
                }

                best = i;
            }

            return best;
        }

        /// The lease clock for a scan, or null when resumption is off. No
        /// entry then holds a lease, so a scan has nothing to do.
        fn leaseNow(self: *const Self) ?Io.Clock.Timestamp {
            if (self.cfg.resume_ttl_max_ms == 0) return null;
            return self.readClock();
        }

        /// Pin every lease clock read at `at`. Any thread can move the pin.
        pub fn pinClock(self: *Self, at: Io.Clock.Timestamp) void {
            std.debug.assert(at.clock == .awake);

            const ns: i64 = @intCast(at.raw.nanoseconds);
            std.debug.assert(ns != clock_unpinned);
            self.clock_pin_ns.store(ns, .monotonic);
        }

        fn readClock(self: *const Self) Io.Clock.Timestamp {
            const ns = self.clock_pin_ns.load(.monotonic);
            if (ns == clock_unpinned) return Io.Clock.Timestamp.now(self.io, .awake);
            return .{ .raw = .fromNanoseconds(ns), .clock = .awake };
        }

        /// Check the rules of "Lease table" and "Shares" in the header after each event.
        pub fn checkLeases(self: *const Self) void {
            if (!std.debug.runtime_safety) return;
            std.debug.assert(self.next_proto_id >= 1);
            for (self.entries, 0..) |*entry, i| {
                // A free entry holds nothing.
                if (entry.state == .free) {
                    std.debug.assert(entry.lease == null);
                    std.debug.assert(entry.proto_id == 0);
                    std.debug.assert(entry.resume_wait == null);

                    continue;
                }

                // A live entry holds a counted id, and a detached entry holds a lease.
                std.debug.assert(entry.proto_id >= 1);
                std.debug.assert(entry.proto_id < self.next_proto_id);
                if (entry.owner == .detached) {
                    std.debug.assert(entry.lease != null);
                    std.debug.assert(entry.pending_event == null);
                    std.debug.assert(entry.resume_wait == null);
                }

                if (entry.resume_wait) |wait| {
                    // A waiting resume ends at the idle transition, and its
                    // entry emits nothing before it.
                    std.debug.assert(entry.state != .idle);
                    std.debug.assert(attachedTo(entry, wait.conn));
                    std.debug.assert(entry.pending_event == null);
                }

                if (entry.lease) |lease| {
                    std.debug.assert(lease.ttl_ms >= 1);
                    std.debug.assert(lease.ttl_ms <= self.cfg.resume_ttl_max_ms);
                }

                // No two live entries share a session id or a token. The first entry of a
                // connection counts every entry that the connection holds.
                var held: u32 = 1;
                for (self.entries[i + 1 ..]) |*other| {
                    if (other.state == .free) continue;
                    std.debug.assert(other.proto_id != entry.proto_id);
                    if (entry.lease != null and other.lease != null) {
                        std.debug.assert(
                            !std.mem.eql(u8, &entry.lease.?.token, &other.lease.?.token),
                        );
                    }

                    if (entry.owner == .attached and attachedTo(other, connOf(entry))) {
                        held += 1;
                    }
                }

                if (entry.owner == .attached) {
                    std.debug.assert(held <= self.cfg.sessions_per_connection);
                }
            }
        }

        // -- the tick, in order ---------------------------------------------

        fn tickWork(self: *Self, sink: anytype) Tick {
            if (self.leaseNow()) |now| {
                self.expireDetached(now);
            }

            self.retryParked(sink);
            self.finalizeStops(sink);
            defer self.checkLeases();

            if (self.runComposedStep(sink)) return self.worked();

            for (self.entries) |*entry| {
                if (entry.state == .decode and entry.stop != null and entry.pending_event == null) {
                    return self.worked();
                }
            }

            return .idle;
        }

        /// Count a working tick, and emit the stats line every `stats_period_ticks`.
        fn worked(self: *Self) Tick {
            self.ticks_worked += 1;
            if (self.ticks_worked % stats_period_ticks == 0) {
                self.logStats();
            }

            return .worked;
        }

        fn retryParked(self: *Self, sink: anytype) void {
            for (self.entries) |*entry| {
                if (entry.pending_event) |ev| {
                    if (sink.emit(connOf(entry), ev)) {
                        log.debug("unpark: session {d}", .{entry.proto_id});
                        entry.pending_event = null;
                    }
                }
            }
        }

        fn finalizeStops(self: *Self, sink: anytype) void {
            const now = Io.Clock.Timestamp.now(self.io, .awake);
            for (self.entries) |*entry| {
                if (entry.state != .decode or entry.stop == null or entry.pending_event != null) {
                    continue;
                }

                // A cut turn carries its last token.
                const reason = entry.stop.?;
                entry.carry = switch (reason) {
                    .max_tokens, .cancelled => if (entry.generated > 0) entry.last_token else null,
                    .eos, .context_full => null,
                };

                // Report the turn to the client and to a later resume.
                self.emitOrPark(entry, sink, .{
                    .request_id = entry.request_id,
                    .session_id = entry.proto_id,
                    .body = .{ .done = .{
                        .finish_reason = reason,
                        .turn_prompt_tokens = entry.turn_prompt_len,
                        .gen_tokens = entry.generated,
                        .kv_pos = self.pool.posOf(entry.engine_id),
                        .prefill_ms = time.msBetweenF32(entry.t_turn_start, entry.t_prefill_end),
                        .decode_ms = time.msBetweenF32(entry.t_prefill_end, now),
                        .reasoning_tokens = entry.think.n,
                    } },
                });
                entry.last_done = .{
                    .request_id = entry.request_id,
                    .finish = reason,
                    .gen_tokens = entry.generated,
                    .reasoning_tokens = entry.think.n,
                };
                log.info(
                    "complete: session {d} {s}, {d}+{d} tokens, prefill {d:.0}ms decode {d:.0}ms",
                    .{
                        entry.proto_id,
                        @tagName(reason),
                        entry.turn_prompt_len,
                        entry.generated,
                        time.msBetweenF32(entry.t_turn_start, entry.t_prefill_end),
                        time.msBetweenF32(entry.t_prefill_end, now),
                    },
                );

                // End the turn. The resumed reply of a waiting resume reads the new turn count.
                entry.turns_done += 1;
                self.returnToIdle(entry, sink);
            }
        }

        /// The one composed engine call of a tick. Returns whether the tick did work.
        fn runComposedStep(self: *Self, sink: anytype) bool {
            const sp = span.begin(.composed_step);
            defer sp.end();

            var rows: DecodeRows = .{};
            self.admitDecodeRows(&rows);
            const feeding = self.pickFeeding();
            if (feeding == null and rows.n == 0) return false;

            const feed_chunk: ?session_mod.FeedChunk =
                if (feeding) |entry| self.nextChunk(entry, rows.n) else null;
            const chunk: usize = if (feed_chunk) |fc| fc.tokens.len else 0;
            logBatch(&rows, feeding, chunk);

            const first = self.pool.advance(
                feed_chunk,
                rows.engineIds(),
                rows.tokensOut(),
            ) catch |err| {
                // The tiers are over-subscribed: park this turn.
                if (isParkError(err)) {
                    // A failed call of decode rows alone needs no retry: it is the same call.
                    const f = feeding orelse return self.parkDecodeRows(rows.n);
                    return self.parkPrefill(f, &rows, err, sink);
                }

                // Any other error fails every row of the call.
                if (feeding) |entry| {
                    self.failTurn(entry, sink, detail_advance_failed);
                }

                self.failDecodeRows(&rows, sink);
                return true;
            };

            if (feeding) |entry| {
                self.finishChunk(entry, chunk, first, sink);
            }

            self.acceptDecodeRows(&rows, sink);
            return true;
        }

        /// Admit decode rows by round-robin up to `max_batch`. A session out of KV stops here and
        /// finalizes on the next tick.
        fn admitDecodeRows(self: *Self, rows: *DecodeRows) void {
            std.debug.assert(rows.n == 0);

            for (0..self.entries.len) |k| {
                if (rows.n == self.cfg.max_batch) break;

                const entry = &self.entries[(self.rr_cursor + k) % self.entries.len];
                // The drop cancelled the turn of a detached entry, so it takes no decode row.
                if (entry.state == .decode and entry.owner == .detached) {
                    std.debug.assert(entry.stop != null);
                }
                if (entry.state != .decode or entry.stop != null or entry.pending_event != null) {
                    continue;
                }

                std.debug.assert(entry.owner == .attached);
                if (self.pool.capacityRemaining(entry.engine_id) == 0) {
                    entry.stop = .context_full;
                    log.info(
                        "stop: session {d} context_full at pos {d}",
                        .{ entry.proto_id, self.pool.posOf(entry.engine_id) },
                    );
                    continue;
                }

                rows.ids[rows.n] = entry.engine_id;
                rows.members[rows.n] = entry;
                rows.n += 1;
            }

            self.rr_cursor = (self.rr_cursor + 1) % self.entries.len;
        }

        /// The longest-waiting feeding turn. A parked event holds its turn back.
        fn pickFeeding(self: *Self) ?*SessionEntry {
            var feeding: ?*SessionEntry = null;
            for (self.entries) |*entry| {
                if (entry.state != .prefill or entry.pending_event != null) continue;
                if (entry.owner == .detached) std.debug.assert(entry.kind != .turn);
                if (feeding == null or entry.prefill_seq < feeding.?.prefill_seq) {
                    feeding = entry;
                }
            }

            return feeding;
        }

        /// The next chunk of `entry` beside `n_decode` rows, by the rule in `prefill_chunk.zig`.
        /// Null when a saturated decode batch leaves no room, so the turn waits for the next tick.
        fn nextChunk(self: *Self, entry: *SessionEntry, n_decode: usize) ?session_mod.FeedChunk {
            const chunk = prefill_chunk.chunk(
                self.cfg.prefill,
                entry.turn_tokens.len - entry.fed,
                n_decode,
                self.cfg.max_batch,
                self.cfg.max_step_rows,
            );
            // Never forward a zero-length chunk: `advance` asserts tokens.len >= 1.
            if (chunk == 0) return null;

            // The engine samples the first token of a turn inside the advance, so the chunk
            // enters the context set first. A second mark of a parked chunk is a no-op.
            const tokens = entry.turn_tokens[entry.fed..][0..chunk];
            self.markFed(entry, tokens);
            return .{
                .id = entry.engine_id,
                .tokens = tokens,
                .final = entry.kind == .turn and entry.fed + chunk == entry.turn_tokens.len,
            };
        }

        fn logBatch(rows: *const DecodeRows, feeding: ?*const SessionEntry, chunk: usize) void {
            if (feeding) |f| {
                log.debug(
                    "batch: decode {d} engines {any}, prefill {d} rows (session {d} fed {d}/{d})",
                    .{
                        rows.n,
                        rows.engineIds(),
                        chunk,
                        f.proto_id,
                        f.fed + chunk,
                        f.turn_tokens.len,
                    },
                );
            } else {
                log.debug("batch: decode {d} engines {any}", .{ rows.n, rows.engineIds() });
            }
        }

        /// The errors that park a turn. The CPU pool and the test fakes cannot return some of
        /// them, so a compare with such an error is statically false and its prong compiles away.
        inline fn isParkError(err: anytype) bool {
            return err == error.NoEvictableSlot or err == error.RamBudgetExceeded;
        }

        /// Park the decode rows of a tick. A parked tick reports no work, so this returns false.
        fn parkDecodeRows(self: *Self, n_decode: usize) bool {
            log.debug("park: {d} decode rows blocked on kv residency", .{n_decode});
            self.parks += 1;
            return false;
        }

        /// Park the prefill of `f`, and retry the decode rows alone. Returns whether the tick
        /// did work.
        fn parkPrefill(
            self: *Self,
            f: *SessionEntry,
            rows: *DecodeRows,
            err: anytype,
            sink: anytype,
        ) bool {
            if (err == error.RamBudgetExceeded) {
                log.debug("park: prefill session {d}, ram budget exhausted", .{f.proto_id});
            } else {
                log.debug(
                    "park: prefill session {d}, no evictable slot ({d} decoding)",
                    .{ f.proto_id, rows.n },
                );
            }

            self.parks += 1;
            if (rows.n == 0) return false;

            const decoded = self.pool.advance(
                null,
                rows.engineIds(),
                rows.tokensOut(),
            ) catch |retry_err| {
                if (isParkError(retry_err)) return self.parkDecodeRows(rows.n);

                self.failDecodeRows(rows, sink);
                return true;
            };
            std.debug.assert(decoded == null);

            self.acceptDecodeRows(rows, sink);
            return true;
        }

        fn failDecodeRows(self: *Self, rows: *const DecodeRows, sink: anytype) void {
            for (rows.entries()) |entry| {
                self.failTurn(entry, sink, detail_advance_failed);
            }
        }

        fn acceptDecodeRows(self: *Self, rows: *const DecodeRows, sink: anytype) void {
            logAdvanceTokens(rows.entries(), rows.tokens());
            for (rows.entries(), rows.tokens()) |entry, token| {
                self.acceptToken(entry, sink, token);
            }
        }

        /// Count the fed chunk of `entry`. The last chunk ends the prefill. A turn then takes
        /// `first`, the token that the engine sampled.
        fn finishChunk(
            self: *Self,
            entry: *SessionEntry,
            chunk: usize,
            first: ?u32,
            sink: anytype,
        ) void {
            entry.fed += chunk;
            if (entry.fed != entry.turn_tokens.len) return;

            self.maybeInsertPrefix(entry);
            switch (entry.kind) {
                .opening => {
                    self.emitOpened(entry, sink);
                    self.endPrefill(entry, .idle, sink);
                },
                .append => {
                    self.emitAppended(entry, sink);
                    self.endPrefill(entry, .idle, sink);
                },
                .turn => {
                    entry.t_prefill_end = Io.Clock.Timestamp.now(self.io, .awake);
                    self.endPrefill(entry, .decode, sink);
                    self.acceptToken(entry, sink, first.?);
                },
            }
        }

        /// One line per tick with the produced tokens, so the serve stream
        /// reports outcomes, not only the composed inputs.
        fn logAdvanceTokens(members: []const *SessionEntry, out: []const u32) void {
            if (members.len == 0) return;

            var protos: [limits.max_batch]u32 = undefined;
            for (members, 0..) |entry, i| {
                protos[i] = entry.proto_id;
            }

            log.debug(
                "tokens: {any} for sessions {any}",
                .{ out[0..members.len], protos[0..members.len] },
            );
        }

        // -- the turn -------------------------------------------------------

        // Work in flight. A cancel, a drop, and a shutdown cut a turn, and `done` follows. An
        // opening runs on at a cancel and at a drop, and a shutdown stops it with no event. An
        // append fails with `err` at a cancel and at a shutdown, and runs on at a drop. A drop
        // frees an entry with no lease at once, and a detached entry sends no event. A release
        // of a detached entry stops an opening or an append first, with no event.

        fn startPrefill(
            self: *Self,
            entry: *SessionEntry,
            request_id: u32,
            tokens: []u32,
            kind: PrefillKind,
            sink: anytype,
        ) void {
            std.debug.assert(tokens.len > 0);
            std.debug.assert(entry.state == .idle);

            // Move the entry to prefill.
            log.debug(
                "prefill: session {d}, {d} prompt tokens ({t}, budget {d})",
                .{ entry.proto_id, tokens.len, kind, entry.max_tokens_turn },
            );
            entry.state = .prefill;
            entry.kind = kind;
            entry.request_id = request_id;
            entry.turn_tokens = tokens;
            entry.turn_prompt_len = @intCast(tokens.len);
            entry.fed = 0;
            entry.caches_prefix = false;
            entry.carry = null;
            entry.prefill_seq = self.next_prefill_seq;
            self.next_prefill_seq += 1;
            if (kind != .turn) {
                entry.t_turn_start = Io.Clock.Timestamp.now(self.io, .awake);
            }

            // An append takes no prefix.
            if (kind == .append) return;

            if (comptime can_snapshot) {
                // A full hit emits the first token at once, and a parked echo
                // holds the one event cell.
                if (entry.pending_event == null) {
                    self.tryRestorePrefix(entry, sink);
                } else {
                    log.debug(
                        "prefix: session {d} skips the restore behind a parked echo",
                        .{entry.proto_id},
                    );
                }
            }
        }

        fn endPrefill(self: *Self, entry: *SessionEntry, state: SessionPhase, sink: anytype) void {
            log.debug("prefill done: session {d} -> {t}", .{ entry.proto_id, state });
            self.gpa.free(entry.turn_tokens);
            entry.turn_tokens = &.{};
            entry.state = state;
            // A turn reaches idle through its `done`, and an opening adds no
            // turn. An append adds one turn per pair.
            if (state == .idle and entry.kind == .append) {
                entry.turns_done += entry.append_n;
            }

            if (state == .decode) std.debug.assert(entry.kind == .turn);

            entry.kind = .turn;
            if (state == .idle) {
                self.deliverResume(entry, sink);
            }
        }

        /// Record one accepted token. A pending forced id replaces the sampled one. The token is
        /// the pending token of the engine, and it stays uncommitted until the next step.
        fn acceptToken(self: *Self, entry: *SessionEntry, sink: anytype, sampled: u32) void {
            std.debug.assert(entry.state == .decode);
            std.debug.assert(entry.stop == null);

            // Take the token, and mark it in both id sets.
            const token = self.popForced(entry) orelse sampled;
            entry.generated += 1;
            entry.last_token = token;
            self.tokens_generated_total += 1;
            // Every sampled and forced id counts for both penalties of the
            // next draw. The id enters the KV at the next step.
            self.id_sets.markAccepted(self.indexOf(entry), token);
            if (comptime core_log.hot) {
                log_token.debug(
                    "token: session {d} #{d} id {d}",
                    .{ entry.proto_id, entry.generated, token },
                );
            }

            // The scan reads the token first, and the event goes out or parks before the stop
            // decision.
            const channel = entry.think.accept(&self.cfg.think, token, self.cfg.eos_id);
            self.emitOrPark(
                entry,
                sink,
                OutEvent.token(
                    entry.request_id,
                    entry.proto_id,
                    token,
                    channel,
                    self.codec.piece(token),
                ),
            );

            // Decide the stop.
            if (token == self.cfg.eos_id) {
                entry.stop = .eos;
            } else if (entry.generated >= entry.max_tokens_turn) {
                entry.stop = .max_tokens;
            }

            if (entry.stop) |reason| {
                log.info(
                    "stop: session {d} {t} after {d} tokens",
                    .{ entry.proto_id, reason, entry.generated },
                );
            }
        }

        /// Take the next forced id, or null. The engine steps its own pending token, so the forced
        /// id must replace it there too. Otherwise the model steps the sampled id behind the
        /// forced event.
        fn popForced(self: *Self, entry: *SessionEntry) ?u32 {
            const id = entry.think.takeForced() orelse return null;
            std.debug.assert(id != self.cfg.eos_id);
            std.debug.assert(id < self.cfg.vocab_size);
            self.pool.overridePending(entry.engine_id, id);
            if (comptime core_log.hot) {
                log_token.debug(
                    "forced: session {d} id {d}, {d} left",
                    .{ entry.proto_id, id, entry.think.forced_len - entry.think.forced_head },
                );
            }

            return id;
        }

        fn failTurn(self: *Self, entry: *SessionEntry, sink: anytype, detail: []const u8) void {
            log.debug("turn failed: session {d}: {s}", .{ entry.proto_id, detail });
            self.emitOrPark(
                entry,
                sink,
                OutEvent.fail(entry.request_id, entry.proto_id, .internal, detail),
            );
            self.returnToIdle(entry, sink);
        }

        /// Move an entry with work in flight to idle, and deliver a waiting resume. The caller
        /// sends its own event first, because the `resumed` reply must be the last event.
        fn returnToIdle(self: *Self, entry: *SessionEntry, sink: anytype) void {
            std.debug.assert(entry.state == .prefill or entry.state == .decode);

            if (entry.turn_tokens.len > 0) {
                self.gpa.free(entry.turn_tokens);
            }
            entry.turn_tokens = &.{};
            entry.stop = null;
            entry.state = .idle;
            entry.kind = .turn;
            self.deliverResume(entry, sink);
            std.debug.assert(entry.resume_wait == null);
        }

        fn withCarry(self: *Self, entry: *SessionEntry, encoded: []u32) Allocator.Error![]u32 {
            const carry = entry.carry orelse return encoded;
            defer self.gpa.free(encoded);

            const tokens = try self.gpa.alloc(u32, encoded.len + 1);
            tokens[0] = carry;
            @memcpy(tokens[1..], encoded);
            entry.carry = null;
            return tokens;
        }

        /// The cancel rule of a turn. A cancel, a drop, and a shutdown share it.
        fn cancelTurn(self: *Self, entry: *SessionEntry) void {
            std.debug.assert(entry.state == .prefill or entry.state == .decode);

            if (entry.state == .prefill) {
                // The partial turn stays in context. A client that cares closes the session.
                std.debug.assert(entry.kind == .turn);

                log.info("stop: session {d} cancelled (prefill state)", .{entry.proto_id});
                self.gpa.free(entry.turn_tokens);
                entry.turn_tokens = &.{};
                entry.t_prefill_end = Io.Clock.Timestamp.now(self.io, .awake);
                std.debug.assert(entry.stop == null);
                entry.stop = .cancelled;
                entry.state = .decode; // finalizeStops emits the done
                return;
            }

            // A natural stop keeps its reason.
            if (entry.stop == null) {
                log.info("stop: session {d} cancelled (decode state)", .{entry.proto_id});
                entry.stop = .cancelled;
            }
        }

        /// A cancelled append frees the unfed tokens and returns the entry to idle. The fed rows
        /// stay, but `turns_done` does not move. The next wrap is then wrong, so the `err` tells
        /// the client to close.
        fn cancelAppend(self: *Self, entry: *SessionEntry, sink: anytype) void {
            std.debug.assert(entry.state == .prefill);
            std.debug.assert(entry.kind == .append);

            log.info(
                "stop: session {d} append cancelled after {d} of {d} tokens",
                .{ entry.proto_id, entry.fed, entry.turn_tokens.len },
            );
            self.emitOrPark(
                entry,
                sink,
                OutEvent.fail(entry.request_id, entry.proto_id, .cancelled, "append cancelled"),
            );
            self.returnToIdle(entry, sink);
        }

        /// A shutdown cuts every entry with work in flight by the cancel rule of its kind. A turn
        /// ends with a `done`, an append with an `err`, and an opening with no event.
        fn cancelAll(self: *Self, sink: anytype) void {
            log.debug("cancel-all", .{});
            for (self.entries) |*entry| {
                switch (entry.state) {
                    .free, .idle => {},
                    .decode => self.cancelTurn(entry),
                    .prefill => switch (entry.kind) {
                        .turn => self.cancelTurn(entry),
                        .append => self.cancelAppend(entry, sink),
                        .opening => self.stopOpening(entry, sink),
                    },
                }
            }

            self.finalizeStops(sink);
        }

        /// A shutdown ends an opening prefill with no event. An opening has no turn, so no `done`
        /// can name it, and the close of the connection answers the open.
        fn stopOpening(self: *Self, entry: *SessionEntry, sink: anytype) void {
            std.debug.assert(entry.state == .prefill);
            std.debug.assert(entry.kind == .opening);

            log.info(
                "stop: session {d} opening cancelled after {d} of {d} tokens",
                .{ entry.proto_id, entry.fed, entry.turn_tokens.len },
            );
            self.returnToIdle(entry, sink);
        }

        /// The reply of a finished open or clone. It names the position of the session.
        fn emitOpened(self: *Self, entry: *SessionEntry, sink: anytype) void {
            self.emitOrPark(entry, sink, .{
                .request_id = entry.request_id,
                .session_id = entry.proto_id,
                .body = .{ .session_opened = .{ .kv_pos = self.pool.posOf(entry.engine_id) } },
            });
        }

        fn emitAppended(self: *Self, entry: *SessionEntry, sink: anytype) void {
            std.debug.assert(entry.kind == .append);

            var body: protocol.Appended = .{ .n = entry.append_n };
            @memcpy(body.kv_pos[0..entry.append_n], entry.append_pos[0..entry.append_n]);
            std.debug.assert(body.kv_pos[entry.append_n - 1] == self.pool.posOf(entry.engine_id));
            self.emitOrPark(entry, sink, .{
                .request_id = entry.request_id,
                .session_id = entry.proto_id,
                .body = .{ .appended = body },
            });
        }

        /// The first event of an open turn: the `<think>` id alone, before the prefill. The
        /// admission check left the cell empty, so this one event can park but never collide.
        fn emitEcho(self: *Self, entry: *SessionEntry, request_id: u32, sink: anytype) void {
            std.debug.assert(entry.state == .idle);
            std.debug.assert(entry.pending_event == null);
            std.debug.assert(entry.think.region == .reasoning);

            const id = self.cfg.think.echoId();
            log.debug("echo: session {d} opens in the think block", .{entry.proto_id});
            self.emitOrPark(
                entry,
                sink,
                OutEvent.token(request_id, entry.proto_id, id, .open_tag, self.codec.piece(id)),
            );
        }

        // -- the prefix cache -----------------------------------------------

        /// Prefix-cache admission for a turn that starts at position zero: restore the prefix that
        /// the manager offers and prefill only the suffix.
        fn tryRestorePrefix(self: *Self, entry: *SessionEntry, sink: anytype) void {
            if (!self.prefix.enabled()) return;
            if (self.pool.posOf(entry.engine_id) != 0) return;

            entry.caches_prefix = true;
            // The slices of the plan live inside this call only: later inserts reallocate the list.
            switch (self.prefix.planRestore(entry.turn_tokens, entry.kind == .opening)) {
                .miss => self.prefix.recordMiss(),
                .ready => |hit| self.restoreFull(entry, hit, sink),
                .rows => |hit| self.restoreRows(entry, hit, sink),
            }
        }

        /// A full hit: restore the rows, and take the first token from the stored logits.
        fn restoreFull(self: *Self, entry: *SessionEntry, hit: PrefixHit, sink: anytype) void {
            // The engine samples the first token inside the restore, so the prefix enters
            // the context set first. The cold path of a failed restore feeds the same ids.
            self.markFed(entry, entry.turn_tokens[0..hit.n]);
            const first = self.pool.restoreReady(
                entry.engine_id,
                hit.n,
                hit.blob,
                hit.logits,
            ) catch |err| {
                log.debug(
                    "prefix full restore failed: session {d}: {t}",
                    .{ entry.proto_id, err },
                );
                self.prefix.recordMiss();
                return;
            };
            self.prefix.recordHit();
            // The exact entry already serves this prefix, so nothing inserts.
            entry.caches_prefix = false;
            log.info(
                "prefix full hit: session {d} restored {d} prompt tokens, zero forward rows",
                .{ entry.proto_id, hit.n },
            );
            entry.t_prefill_end = Io.Clock.Timestamp.now(self.io, .awake);
            self.endPrefill(entry, .decode, sink);
            self.acceptToken(entry, sink, first);
        }

        /// A partial hit: restore the rows, and leave the suffix to the prefill.
        fn restoreRows(self: *Self, entry: *SessionEntry, hit: PrefixHit, sink: anytype) void {
            self.pool.restorePrefix(entry.engine_id, hit.n, hit.blob) catch |err| {
                log.debug("prefix restore failed: session {d}: {t}", .{ entry.proto_id, err });
                self.prefix.recordMiss();
                return;
            };
            self.markFed(entry, entry.turn_tokens[0..hit.n]);
            self.prefix.recordHit();
            entry.fed = hit.n;
            log.info(
                "prefix hit: session {d} restored {d} of {d} prompt tokens",
                .{ entry.proto_id, hit.n, entry.turn_tokens.len },
            );
            if (entry.fed != entry.turn_tokens.len) return;

            // Only an opening restores its whole prompt here. A generate full hit is
            // `restoreFull`. Nothing inserts.
            std.debug.assert(entry.kind == .opening);

            entry.caches_prefix = false;
            self.emitOpened(entry, sink);
            self.endPrefill(entry, .idle, sink);
        }

        /// Offer a completed position-zero prefix to the cache. The manager
        /// owns the snapshot and the admission gate. This function owns the
        /// eligibility rule: a position-zero completion, offered once.
        fn maybeInsertPrefix(self: *Self, entry: *SessionEntry) void {
            if (comptime !can_snapshot) return;
            if (!entry.caches_prefix) return;

            entry.caches_prefix = false;
            self.prefix.insert(self.pool, .{
                .engine_id = entry.engine_id,
                .proto_id = entry.proto_id,
                .tokens = entry.turn_tokens,
                .opening = entry.kind == .opening,
                .vocab_size = self.cfg.vocab_size,
                .t_turn_start = entry.t_turn_start,
            });
        }

        // -- events ---------------------------------------------------------

        /// Session-scoped event. The entry's single pending cell is the
        /// backpressure bound. A parked event excludes the session from
        /// scheduling until the writer drains.
        fn emitOrPark(self: *Self, entry: *SessionEntry, sink: anytype, ev: OutEvent) void {
            _ = self;
            std.debug.assert(entry.pending_event == null);
            // No client reads the events of a detached entry, or the events
            // before a waiting resume, so they go.
            if (entry.owner == .detached or entry.resume_wait != null) {
                log.debug("drop: session {d} event, no attached reader", .{entry.proto_id});
                return;
            }

            if (!sink.emit(connOf(entry), ev)) {
                log.debug("park: session {d}, writer queue full", .{entry.proto_id});
                entry.pending_event = ev;
            }
        }

        /// Send a parked event of `entry` before a reply that names the session, so no reply
        /// overtakes it. Returns false after a disconnect: a failed flush takes the rule of
        /// `reply`.
        fn flushParked(self: *Self, entry: *SessionEntry, sink: anytype) bool {
            _ = self;
            const ev = entry.pending_event orelse return true;
            const conn = connOf(entry);
            if (!sink.emit(conn, ev)) {
                log.debug(
                    "flush: session {d} parked event refused, disconnect conn {d}",
                    .{ entry.proto_id, conn },
                );
                sink.disconnect(conn);
                return false;
            }

            log.debug("flush: session {d} parked event sent ahead of a reply", .{entry.proto_id});
            entry.pending_event = null;
            return true;
        }

        /// Control reply, which has no session cell to park in. A full queue
        /// here means a client sends requests and never reads. Disconnect it.
        fn reply(self: *Self, sink: anytype, req: Request, ev: OutEvent) void {
            _ = self;
            if (ev.body == .err) {
                log.debug(
                    "reject: conn {d} req {d}: {t}",
                    .{ req.conn, req.request_id, ev.body.err.code },
                );
            }

            if (!sink.emit(req.conn, ev)) {
                sink.disconnect(req.conn);
            }
        }

        // -- session table --------------------------------------------------

        /// The entry of session `proto_id` for a request on `conn`. Live ids
        /// are unique, so the first match is the only match. A detached entry
        /// never matches, so a guessed id grants nothing.
        pub fn entryByProto(self: *Self, proto_id: u32, conn: u32) ?*SessionEntry {
            if (proto_id == 0) return null;
            for (self.entries) |*entry| {
                const live = entry.state != .free and entry.proto_id == proto_id;
                if (live and attachedTo(entry, conn)) {
                    std.debug.assert(entry.owner == .attached);

                    return entry;
                }
            }

            return null;
        }

        /// The live entry of session `proto_id`, whatever its owner.
        fn entryById(self: *Self, proto_id: u32) ?*SessionEntry {
            if (proto_id == 0) return null;
            for (self.entries) |*entry| {
                if (entry.state != .free and entry.proto_id == proto_id) return entry;
            }

            return null;
        }

        fn releaseEntry(self: *Self, entry: *SessionEntry) void {
            log.info("release: session {d} engine {d}", .{ entry.proto_id, entry.engine_id });
            if (entry.turn_tokens.len > 0) {
                self.gpa.free(entry.turn_tokens);
            }

            self.pool.destroy(entry.engine_id);
            entry.* = .{};
        }

        fn dropEntry(self: *Self, entry: *SessionEntry) void {
            self.pool.destroy(entry.engine_id);
            entry.* = .{};
        }

        /// The sampling params of `entry`, which read the two id sets of the entry.
        fn samplerParams(self: *Self, entry: *SessionEntry, s: protocol.Sampling) sampler.Params {
            return .{
                .temperature = s.temperature,
                .top_k = s.top_k,
                .top_p = s.top_p,
                .min_p = s.min_p,
                .presence_penalty = s.presence_penalty,
                .presence = self.presenceOf(entry),
                .repetition_penalty = s.repetition_penalty,
                .context = self.contextOf(entry),
            };
        }

        pub fn presenceOf(self: *Self, entry: *const SessionEntry) []u64 {
            return self.id_sets.presenceOf(self.indexOf(entry));
        }

        pub fn contextOf(self: *Self, entry: *const SessionEntry) []u64 {
            return self.id_sets.contextOf(self.indexOf(entry));
        }

        /// Mark ids that enter the KV of `entry` in its context set.
        fn markFed(self: *Self, entry: *const SessionEntry, ids: []const u32) void {
            self.id_sets.markFed(self.indexOf(entry), ids);
        }

        /// The index of `entry` in the session table, which also indexes its id sets.
        fn indexOf(self: *const Self, entry: *const SessionEntry) usize {
            const at = (@intFromPtr(entry) - @intFromPtr(self.entries.ptr)) / @sizeOf(SessionEntry);
            std.debug.assert(at < self.entries.len);
            std.debug.assert(self.id_sets.entries == self.entries.len);
            return at;
        }

        // -- reports --------------------------------------------------------

        /// One line of KV-residency pressure. Only the tiered engine keeps
        /// these counters, so a plain session pool logs nothing here.
        fn logStats(self: *const Self) void {
            if (comptime @hasDecl(SessionPool, "stats")) {
                const s = self.pool.stats();
                const mib = 1024 * 1024;

                // Only a bounded tier has a ceiling to print. A zero budget
                // prints as zero MiB, never as one of the other two tiers.
                var budget_buf: [32]u8 = undefined;
                const budget_txt: []const u8 = switch (s.blob_budget) {
                    .absent => "absent",
                    .unenforced => "unenforced",
                    .bounded => |bytes| std.fmt.bufPrint(
                        &budget_buf,
                        "{d} MiB",
                        .{bytes / mib},
                    ) catch "?",
                };

                // The disk split prints only when the tier exists. A zero on a
                // RAM-only config reads as a cold disk tier.
                var disk_buf: [64]u8 = undefined;
                const disk_txt: []const u8 = if (self.prefix.diskEnabled())
                    std.fmt.bufPrint(&disk_buf, " (disk {d} hit / {d} ins)", .{
                        self.prefix.disk_hits,
                        self.prefix.disk_inserts,
                    }) catch "?"
                else
                    "";

                // Emit the line, then the per-entry and per-blob detail.
                log.info(
                    "stats: resident {d}/{d} slots, {d} logical, ram {d} MiB of {s}, evicts " ++
                        "{d} ({d:.0} ms avg), restores {d} ({d:.0} ms avg), parks {d}, " ++
                        "prefix {d} hit / {d} miss / {d} ins{s}, leases {d} expired / {d} " ++
                        "yielded / {d} lost / {d} prefills cut",
                    .{
                        s.slots_resident,
                        s.n_physical,
                        s.n_logical,
                        s.ram_used / mib,
                        budget_txt,
                        s.evicts,
                        avgMs(s.evict_ms, s.evicts),
                        s.restores,
                        avgMs(s.restore_ms, s.restores),
                        self.parks,
                        self.prefix.hits,
                        self.prefix.misses,
                        self.prefix.inserts,
                        disk_txt,
                        self.lease_expires,
                        self.lease_yields,
                        self.lease_yields_lost,
                        self.lease_prefills_cut,
                    },
                );
                self.prefix.logEntryHits();
                if (comptime @hasDecl(SessionPool, "logBlobs")) {
                    self.pool.logBlobs();
                }
            }
        }
    };
}

// -- api --------------------------------------------------------------------

/// Draw a lease token from the secure random source. A failure refuses the keep or the resume. The
/// server never falls back to a weaker source.
pub fn drawToken(io: Io) error{EntropyUnavailable}!Token {
    var t: Token = undefined;
    io.randomSecure(&t) catch return error.EntropyUnavailable;
    return t;
}

/// The host bytes of the two id sets of one entry over `vocab_size` ids.
pub const sessionSetBytes = SessionIdSets.bytesPerEntry;

/// The wrap kind that a pair order renders.
pub fn kindOfOrder(order: chat.PairOrder) event.TurnKind {
    return switch (order) {
        .open_first => .open_first,
        .first_after_system => .first_after_system,
        .continuation => .continuation,
    };
}

/// The refusal of a turn that does not fit. The text fits the bound at the widest usize and u32, so
/// the fallback never runs.
pub fn turnTooLongDetail(buf: *[detail_max]u8, tokens: usize, room: u32) []const u8 {
    return std.fmt.bufPrint(buf, protocol.turn_too_long_fmt, .{ tokens, room }) catch
        "turn does not fit the window";
}

/// The refusal of a system prompt that does not fit. A request frame holds at most 64 KiB, so the
/// counts stay at six digits. The text then fits the bound.
pub fn systemTooLongDetail(buf: *[detail_max]u8, tokens: usize, window: u32) []const u8 {
    return std.fmt.bufPrint(buf, protocol.system_too_long_fmt, .{ tokens, window }) catch
        "system prompt does not fit the window";
}

// -- helpers ----------------------------------------------------------------

/// The order of a turn at index `turns_done`. The first turn of a session
/// takes the first-turn wrap, after a system prompt or with BOS. Later turns
/// continue. A kept pair takes the place of the turn that it replays.
fn turnOrder(has_system_prompt: bool, turns_done: u32) chat.PairOrder {
    if (turns_done > 0) return .continuation;
    return if (has_system_prompt) .first_after_system else .open_first;
}

/// The wrap of a live turn at index `turns_done`.
fn turnKind(has_system_prompt: bool, turns_done: u32) event.TurnKind {
    return kindOfOrder(turnOrder(has_system_prompt, turns_done));
}

/// Mean milliseconds per event. No event means no mean, which reads as zero.
fn avgMs(total_ms: f64, n: u64) f64 {
    if (n == 0) return 0;
    return total_ms / @as(f64, @floatFromInt(n));
}

/// A span of `ms` milliseconds on the clock that the lease reads.
fn msDuration(ms: u32) Io.Clock.Duration {
    return .{ .raw = .fromMilliseconds(ms), .clock = .awake };
}

// -- tests ------------------------------------------------------------------

test {
    _ = SessionIdSets;
    _ = reply_scan;
}
