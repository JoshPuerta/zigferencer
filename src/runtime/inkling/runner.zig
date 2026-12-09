//! `InklingRunner` runs the forward pass of an Inkling-2 file on the CPU over a bounded set of
//! slots. It owns the bound weights, the visit plan, the KV regions, the conv states, the
//! scratch, and the step. The ops of `ops/inkling.zig` and `ops/moe.zig` and the linears hold no
//! state. The runner calls them in the order of the visit plan.
//!
//! Step. `stepBatch` runs every op of a visit over all rows before the next op starts. So a visit
//! writes the K and V rows of every row before any row attends, and each projection streams its
//! weight once per step. Every per-row op reads the inputs of the solo call of its row, so a batch
//! gives each row the bits of the row run alone.
//!
//! Slots. A slot holds, for each visit, a KV region and a conv state. A global visit keeps a KV
//! row per position of the window. A window visit keeps a ring of `ring_rows` KV rows, and
//! position p sits at row `ringPos(p) = p mod ring_rows`. The conv state of a visit holds 4
//! streams (K, V, the attention output, the MoE output), each the 3 inputs before the current
//! token, lag-major. Nothing else persists between steps: the depth buffers, the messages, and the
//! router values live inside one step. A slot steps only at its next position. A rewind would find
//! ring rows that later positions overwrote, because the ring is indexed by `pos mod ring_rows`,
//! and conv states that already advanced. A step that starts a slot anywhere else, a rewind
//! included, returns `error.PositionNotNext`. `resetSlotState` sets the next position to 0.
//!
//! Ring. A step of B rows of one slot that starts at position s writes positions `s..s+B-1`, and
//! its rows read positions down to `s - W + 1` for a window of W. With `ring_rows >= W - 1 + B`,
//! no write of the step lands on a row that a row of the step reads. The default ring is the
//! ring of the KV planner, `kv_budget.KvShape.Windowed.ringRows`: `W - 1 + limits.step_rows_max`
//! rows, the size that the planner assumes for every runner.
//!
//! MoE. The selected (row, rank) pairs of a step sort by expert (`moe.ExpertGroups`). Each used
//! expert runs its two matrices once over the gathered rows, and the down rows scatter back by
//! pair. The expert sum then adds the down rows of a row in rank order. Gather and scatter copy,
//! so each row keeps its solo bits.
//!
//! Probe. The forward takes a probe type at comptime (`../probe.zig`). The checkpoints are the
//! enum of `checkpoint.zig`. `stepBatch` takes `NoProbe`, so the product step holds no probe code.
//!
//! Comptime. `AttendUnits` builds the pool unit of the attention for the KV element type, and
//! the probe type selects the probe calls at build time.
//!
//! Head. The output mix, the output norm, the head, and the softcap run for the `want_logits`
//! suffix of the rows. The head computes the first `vocab_size` outputs. The j-th such row lands
//! at `logits[j * vocab_size ..]`.

const std = @import("std");
const span = @import("../../core/span.zig");
const Tensor = @import("../../core/tensor.zig").Tensor;
const dtype = @import("../../core/dtype.zig");
const limits = @import("../../core/limits.zig");
const kv_budget = @import("../../core/kv_budget.zig");
const loader = @import("../../io/gguf/loader.zig");
const KvCache = @import("../kv_cache.zig").KvCache;
const thread_policy = @import("../thread_policy.zig");
const Pool = @import("../pool.zig").Pool;
const step_row = @import("../step_row.zig");
const linear_dispatch = @import("../linear_dispatch.zig");
const inkling = @import("../../ops/inkling.zig");
const moe = @import("../../ops/moe.zig");
const visits = @import("visits.zig");
const weights_mod = @import("weights.zig");
const probe_mod = @import("../probe.zig");

const ops = @import("../cpu_ops.zig").ops;

const Allocator = std.mem.Allocator;
const StepRow = step_row.StepRow;
const Visit = visits.Visit;
const Weights = weights_mod.Weights;
const assert = std.debug.assert;

const log = std.log.scoped(.runner);

// -- constants --------------------------------------------------------------

/// The most states of one depth mix: the blocks of a layer, and the current state.
const mix_states_max = limits.max_layers + 1;

/// The conv streams of a visit, in the order of the state.
const Stream = enum { k, v, attn, ffn };

// -- types ------------------------------------------------------------------

/// The widths of one row of each buffer.
const Widths = struct {
    d: u32,
    q: u32,
    kv: u32,
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
    rank: u32,
    /// The dynamic taps of one row of a global visit: 4 per KV head.
    taps: u32,
    /// The bias table of one row, at the wider of the two extents.
    table: u32,
    experts: u32,
    used: u32,
    ffn: u32,
    gate_rank: u32,
    depth: u32,
    /// The conv state of one visit of one slot.
    conv: u32,

    fn of(card: *const loader.ModelCard, plan: *const visits.VisitPlan) Widths {
        const k = card.inkling.?;
        const extent = @max(k.rel_extent, k.sliding_window);
        const d = card.embedding_length;
        const kv = card.n_kv_heads * card.head_dim;
        // The loader refuses a bias table past 32 bits.
        assert(@as(u64, card.n_heads) * (@as(u64, extent) + 1) <= std.math.maxInt(u32));
        return .{
            .d = d,
            .q = card.n_heads * card.head_dim,
            .kv = kv,
            .heads = card.n_heads,
            .kv_heads = card.n_kv_heads,
            .head_dim = card.head_dim,
            .rank = k.rel_rank,
            .taps = @as(u32, inkling.conv_taps) * card.n_kv_heads,
            .table = card.n_heads * (extent + 1),
            .experts = card.moe.?.experts,
            .used = card.moe.?.experts_used,
            .ffn = card.moe.?.expert_ffn,
            .gate_rank = k.loop.gate_rank,
            .depth = plan.depth_count,
            .conv = @as(u32, inkling.conv_taps - 1) * (2 * kv + 2 * d),
        };
    }

    /// The first state element of `stream` and its width.
    fn stream(self: Widths, s: Stream) struct { offset: u32, width: u32 } {
        const lags: u32 = inkling.conv_taps - 1;
        return switch (s) {
            .k => .{ .offset = 0, .width = self.kv },
            .v => .{ .offset = lags * self.kv, .width = self.kv },
            .attn => .{ .offset = lags * 2 * self.kv, .width = self.d },
            .ffn => .{ .offset = lags * (2 * self.kv + self.d), .width = self.d },
        };
    }
};

/// The scratch of a step. Row i of a step owns the i-th stripe of each buffer.
const Scratch = struct {
    cur: []f32,
    depth: []f32,
    mixed: []f32,
    msgs: []f32,
    inputs: [3][]f32,
    normed: [3][]f32,
    gate: []f32,
    low: []f32,
    gain: []f32,
    forget: []f32,
    q: []f32,
    k_proj: []f32,
    v_proj: []f32,
    k: []f32,
    v_conv: []f32,
    v: []f32,
    r: []f32,
    sink: []f32,
    k_taps: []f32,
    v_taps: []f32,
    table: []f32,
    attn: []f32,
    attn_gate: []f32,
    proj: []f32,
    post: []f32,
    ffn_in: []f32,
    mix_out: []f32,
    ffn_normed: []f32,
    router: []f32,
    probs: []f32,
    ids: []u32,
    route_weights: []f32,
    downs: []f32,
    moe_out: []f32,
    ffn_out: []f32,
    gather_in: []f32,
    gather_gate_up: []f32,
    gather_act: []f32,
    gather_down: []f32,
    offsets: []u32,
    order: []u32,
    head_mix: []f32,
    head_normed: []f32,
    /// The zero sink logits of the attention, the zero selection bias of a layer without one, and
    /// the unit weight of the V norm.
    zero_sinks: []f32,
    zero_bias: []f32,
    ones: []f32,

    fn init(arena: Allocator, w: Widths, rows: u32) Allocator.Error!Scratch {
        const r: usize = rows;
        return .{
            .cur = try arena.alloc(f32, r * w.d),
            .depth = try arena.alloc(f32, r * w.depth * w.d),
            .mixed = try arena.alloc(f32, r * 3 * w.d),
            .msgs = try arena.alloc(f32, r * 4 * w.d),
            .inputs = try triple(arena, r * w.d),
            .normed = try triple(arena, r * w.d),
            .gate = try arena.alloc(f32, r * 2 * w.d),
            .low = try arena.alloc(f32, r * w.gate_rank),
            .gain = try arena.alloc(f32, r * w.d),
            .forget = try arena.alloc(f32, r * w.d),
            .q = try arena.alloc(f32, r * w.q),
            .k_proj = try arena.alloc(f32, r * w.kv),
            .v_proj = try arena.alloc(f32, r * w.kv),
            .k = try arena.alloc(f32, r * w.kv),
            .v_conv = try arena.alloc(f32, r * w.kv),
            .v = try arena.alloc(f32, r * w.kv),
            .r = try arena.alloc(f32, r * w.heads * w.rank),
            .sink = try arena.alloc(f32, r * w.heads),
            .k_taps = try arena.alloc(f32, r * w.taps),
            .v_taps = try arena.alloc(f32, r * w.taps),
            .table = try arena.alloc(f32, r * w.table),
            .attn = try arena.alloc(f32, r * w.q),
            .attn_gate = try arena.alloc(f32, r * w.q),
            .proj = try arena.alloc(f32, r * w.d),
            .post = try arena.alloc(f32, r * w.d),
            .ffn_in = try arena.alloc(f32, r * w.d),
            .mix_out = try arena.alloc(f32, r * w.d),
            .ffn_normed = try arena.alloc(f32, r * w.d),
            .router = try arena.alloc(f32, r * w.experts),
            .probs = try arena.alloc(f32, r * w.experts),
            .ids = try arena.alloc(u32, r * w.used),
            .route_weights = try arena.alloc(f32, r * w.used),
            .downs = try arena.alloc(f32, r * w.used * w.d),
            .moe_out = try arena.alloc(f32, r * w.d),
            .ffn_out = try arena.alloc(f32, r * w.d),
            // A row selects an expert at most once, so an expert gathers at most one pair per row.
            .gather_in = try arena.alloc(f32, r * w.d),
            .gather_gate_up = try arena.alloc(f32, r * 2 * w.ffn),
            .gather_act = try arena.alloc(f32, r * w.ffn),
            .gather_down = try arena.alloc(f32, r * w.d),
            .offsets = try arena.alloc(u32, w.experts + 1),
            .order = try arena.alloc(u32, r * w.used),
            .head_mix = try arena.alloc(f32, r * w.d),
            .head_normed = try arena.alloc(f32, r * w.d),
            .zero_sinks = try filled(arena, w.heads, 0),
            .zero_bias = try filled(arena, w.experts, 0),
            .ones = try filled(arena, w.head_dim, 1),
        };
    }

    fn triple(arena: Allocator, len: usize) Allocator.Error![3][]f32 {
        return .{
            try arena.alloc(f32, len),
            try arena.alloc(f32, len),
            try arena.alloc(f32, len),
        };
    }

    fn filled(arena: Allocator, len: usize, value: f32) Allocator.Error![]f32 {
        const slice = try arena.alloc(f32, len);
        @memset(slice, value);
        return slice;
    }
};

/// The forward-pass state of an Inkling-2 file over `n_slots` slots.
pub const InklingRunner = struct {
    const Self = @This();

    card: loader.ModelCard,
    params: loader.InklingParams,
    /// The caller owns the pool, which must outlive the runner.
    pool: *Pool,
    policy: thread_policy.Policy,
    weights: Weights,
    plan: visits.VisitPlan,
    widths: Widths,

    /// The element type of every KV row. One process holds one dtype.
    kv_dtype: dtype.KvDtype,
    n_slots: u32,
    /// The most rows of one `stepBatch`, the row capacity of the scratch.
    max_rows: u32,
    /// The most prompt rows of one prefill chunk.
    prefill_batch_max: u32,
    max_seq: u32,
    /// The KV rows of each window region. The header states the ring rule.
    ring_rows: u32,
    /// The global regions and the window regions of each slot. Empty: the plan holds no visit of
    /// the kind.
    global_kv: []KvCache,
    window_kv: []KvCache,
    /// The conv state of each (slot, visit), at `(slot * visits + visit) * widths.conv`.
    conv_state: []f32,
    /// The position that the next step of each slot must start at.
    next_pos: []u32,

    scratch: Scratch,
    /// The compact logits rows, one for each slot.
    logits: []f32,

    /// A reused slot inherits the conv states of the previous conversation unless it is reset.
    pub const has_recurrent_state: bool = true;

    pub const Error = step_row.Error || weights_mod.Error || error{PositionNotNext};

    /// The checkpoints of the probe entry.
    pub const Checkpoint = @import("checkpoint.zig").Checkpoint;

    /// What `init` takes beside the arena and the model.
    pub const Options = struct {
        /// The slot count and the window.
        plan: kv_budget.KvPlan,
        /// The widest `stepBatch` of the caller. The row scratch holds at least the slots.
        max_rows: u32,
        /// The caller owns the pool, which must outlive the runner.
        pool: *Pool,
        policy: thread_policy.Policy,
        kv_dtype: dtype.KvDtype,
        /// The KV rows of each window region. Null: the planner size of the header.
        ring_rows: ?u32 = null,
        /// The runner holds no draft state. The loader refuses a file with a next-token block, so
        /// a boot passes zero.
        draft_rows_max: u32 = 0,
    };

    // -- init ---------------------------------------------------------------

    pub fn init(arena: Allocator, loaded: *const loader.Loaded, options: Options) Error!Self {
        const kv_plan = options.plan;
        const n_slots = kv_plan.n_slots;
        assert(n_slots >= 1);
        assert(n_slots <= limits.max_batch);
        assert(options.pool.threads() == @max(options.policy.n_threads, 1));
        assert(options.draft_rows_max == 0);

        const c = loaded.card;
        try weights_mod.requireCard(&c);
        const k = c.inkling.?;
        const weights = try weights_mod.bind(arena, &c, loaded.tensors);
        const plan = try visits.visitPlan(arena, &c);

        const rows_cap: u32 = @max(n_slots, options.max_rows);
        assert(rows_cap <= limits.step_rows_max);
        const max_seq = kv_plan.window;
        const ring_rows = options.ring_rows orelse
            kv_budget.KvShape.Windowed.ringRows(k.sliding_window);
        // The ring rule of the header, or a ring that holds every position.
        assert(ring_rows >= @min(max_seq, k.sliding_window - 1 + rows_cap));
        assert(ring_rows <= limits.max_model_ctx);

        const widths: Widths = .of(&c, &plan);
        const n_visits: usize = plan.visits.len;
        const conv_state = try arena.alloc(f32, n_slots * n_visits * widths.conv);
        @memset(conv_state, 0);
        const next_pos = try arena.alloc(u32, n_slots);
        @memset(next_pos, 0);
        const runner: Self = .{
            .card = c,
            .params = k,
            .pool = options.pool,
            .policy = options.policy,
            .weights = weights,
            .plan = plan,
            .widths = widths,
            .kv_dtype = options.kv_dtype,
            .n_slots = n_slots,
            .max_rows = rows_cap,
            .prefill_batch_max = @min(rows_cap, limits.max_prefill_chunk),
            .max_seq = max_seq,
            .ring_rows = ring_rows,
            .global_kv = try allocKv(arena, &c, n_slots, plan.global_count, max_seq, options),
            .window_kv = try allocKv(arena, &c, n_slots, plan.window_count, ring_rows, options),
            .conv_state = conv_state,
            .next_pos = next_pos,
            .scratch = try .init(arena, widths, rows_cap),
            .logits = try arena.alloc(f32, @as(usize, n_slots) * c.vocab_size),
        };
        // The planner ring sizes every slot as the KV plan counts it. A test ring differs on
        // purpose.
        if (options.ring_rows == null) {
            const cost = kv_budget.costModel(c.kvShape(), options.kv_dtype);
            const per_slot = cost.kv_bytes_per_token * max_seq + cost.fixed_state_bytes_per_slot;
            assert(runner.kvBytes() == per_slot * n_slots);
        }
        log.info(
            "inkling runner: {d} visits ({d} global, {d} window), ring {d} rows, {d} depth " ++
                "buffers, {d} slots, {d} rows",
            .{
                n_visits,         plan.global_count, plan.window_count, ring_rows,
                plan.depth_count, n_slots,           rows_cap,
            },
        );
        return runner;
    }

    /// The most rows that one `stepBatch` takes.
    pub fn maxStepRows(self: *const Self) u32 {
        return self.max_rows;
    }

    /// The compact logits rows: one for each slot.
    pub fn logitRowsMax(self: *const Self) u32 {
        return self.n_slots;
    }

    /// The bytes of the slot state: every KV region and every conv state of every slot. The KV
    /// plan counts the conv states as fixed bytes of a slot.
    pub fn kvBytes(self: *const Self) u64 {
        var total: u64 = std.mem.sliceAsBytes(self.conv_state).len;
        for ([_][]KvCache{ self.global_kv, self.window_kv }) |regions| {
            for (regions) |*region| {
                total += region.sizeBytes();
            }
        }

        return total;
    }

    /// The KV row of position `pos` in a window region.
    pub fn ringPos(self: *const Self, pos: u32) u32 {
        assert(self.ring_rows >= 1);
        return pos % self.ring_rows;
    }

    // -- step ---------------------------------------------------------------

    /// One step on slot 0: consume `token_id` at `pos`, and return `vocab_size` logits. The runner
    /// owns the slice and reuses it on the next call.
    pub fn step(self: *Self, token_id: u32, pos: u32) Error![]f32 {
        const row: StepRow = .{ .slot = 0, .token = token_id, .pos = pos, .want_logits = true };
        try self.stepBatch(&.{row});
        return self.logits[0..self.card.vocab_size];
    }

    /// Consume `ids` on slot 0 at `pos..pos + ids.len` in one step, and return the logits of the
    /// last row. Callers chunk a longer prompt by `prefill_batch_max`.
    pub fn prefillBatch(self: *Self, ids: []const u32, pos: u32) Error![]f32 {
        try self.prefillRows(ids, pos, .last_row);
        return self.logits[0..self.card.vocab_size];
    }

    /// `prefillBatch` for a chunk that a later chunk of the same prompt follows. It runs no head.
    pub fn prefillBatchNoLogits(self: *Self, ids: []const u32, pos: u32) Error!void {
        return self.prefillRows(ids, pos, .none);
    }

    /// Advance every row one position. The header states the step.
    pub fn stepBatch(self: *Self, rows: []const StepRow) Error!void {
        return self.stepBatchProbed(rows, probe_mod.NoProbe(Checkpoint){});
    }

    /// `stepBatch` with a probe that sees each checkpoint of each row.
    pub fn stepBatchProbed(self: *Self, rows: []const StepRow, probe: anytype) Error!void {
        comptime probe_mod.assertProbe(@TypeOf(probe), Checkpoint);
        const n_logits = try step_row.validateRows(rows, self.n_slots, self.max_rows, self.max_seq);
        // The runner holds no draft state, so a draft row is a typed refusal.
        const run = try step_row.verifyRun(rows, 0);
        assert(run == null);
        assert(n_logits <= self.logitRowsMax());
        for (rows) |r| {
            assert(r.token < self.card.vocab_size);
        }
        if (step_row.firstBadStart(rows, self.next_pos)) |i| {
            const r = rows[i];
            log.warn(
                "slot {d} steps at position {d}, but its next position is {d}",
                .{ r.slot, r.pos, self.next_pos[r.slot] },
            );
            return error.PositionNotNext;
        }

        log.debug(
            "step: {d} rows, slot {d} pos {d}..{d}",
            .{ rows.len, rows[0].slot, rows[0].pos, rows[rows.len - 1].pos },
        );
        switch (self.kv_dtype) {
            .f32 => self.forward(f32, probe, rows),
            .f16 => self.forward(f16, probe, rows),
        }

        step_row.noteEnds(rows, self.next_pos);
    }

    fn prefillRows(
        self: *Self,
        ids: []const u32,
        pos: u32,
        logits: step_row.ChunkLogits,
    ) Error!void {
        assert(ids.len >= 1);

        if (ids.len > self.prefill_batch_max) return error.TooManyRows;

        var rows_buf: [limits.max_prefill_chunk]StepRow = undefined;
        const rows = step_row.chunkRows(&rows_buf, ids, pos, logits);
        try self.stepBatch(rows);
    }

    // -- slot state ---------------------------------------------------------

    /// Zero the conv states of a slot for a fresh conversation. The KV needs no scrub, because a
    /// row reads only positions that its sequence wrote.
    pub fn resetSlotState(self: *Self, slot: u32) error{}!void {
        assert(slot < self.n_slots);

        @memset(self.slotConv(slot), 0);
        self.next_pos[slot] = 0;
    }

    /// Copy the state of a slot for a session fork: the KV rows of positions `0..pos` and the
    /// whole conv states. A window region past one lap of its ring copies every ring row. A clone
    /// at a position other than the next one of the source returns `error.PositionNotNext`.
    pub fn cloneSlotState(
        self: *Self,
        source: u32,
        target: u32,
        pos: u32,
    ) error{PositionNotNext}!void {
        assert(source < self.n_slots);
        assert(target < self.n_slots);
        assert(source != target);
        assert(pos <= self.max_seq);

        if (pos != self.next_pos[source]) return error.PositionNotNext;
        self.next_pos[target] = pos;

        if (self.global_kv.len > 0) {
            self.global_kv[target].copyFrom(&self.global_kv[source], pos);
        }
        if (self.window_kv.len > 0) {
            self.window_kv[target].copyFrom(&self.window_kv[source], @min(pos, self.ring_rows));
        }

        @memcpy(self.slotConv(target), self.slotConv(source));
    }

    // -- forward ------------------------------------------------------------

    fn forward(self: *Self, comptime E: type, probe: anytype, rows: []const StepRow) void {
        self.embedRows(probe, rows);
        for (self.plan.visits, 0..) |*visit, v| {
            self.visitRows(E, probe, rows, @intCast(v), visit);
        }

        self.head(probe, rows);
    }

    /// The embedding of each row, then its norm: the input of visit 0 and the depth buffer 0.
    fn embedRows(self: *Self, probe: anytype, rows: []const StepRow) void {
        const s = &self.scratch;
        const d = self.widths.d;
        const sp = span.begin(.ofOps(.initOne(.embed)));
        defer sp.end();

        for (rows, 0..) |r, i| {
            const cur = s.cur[i * d ..][0..d];
            ops.embedLookup(self.weights.embed.*, r.token, d, cur);
            note(probe, .embed, null, r, 0, cur);
            const h0 = self.depthRow(i, 0);
            ops.rmsnorm(cur, self.weights.embed_norm, self.card.rms_norm_eps, h0);
            @memcpy(cur, h0);
            note(probe, .embed_norm, null, r, 0, h0);
        }
    }

    /// One visit over all rows.
    fn visitRows(
        self: *Self,
        comptime E: type,
        probe: anytype,
        rows: []const StepRow,
        v: u32,
        visit: *const Visit,
    ) void {
        const s = &self.scratch;
        const d = self.widths.d;
        const n = rows.len;

        // A lap start reads the prologue output from its depth buffer.
        if (v > 0 and !visit.input.eql(.{ .out = v - 1 })) {
            const buffer = self.plan.depthOf(visit.input);
            for (0..n) |i| {
                @memcpy(s.cur[i * d ..][0..d], self.depthRow(i, buffer));
            }
        }

        self.attentionInputs(n, visit);
        if (visit.messages.len > 0) {
            self.messageRows(n, visit);
            self.control(n, visit.layer, .q, s.inputs[0]);
            self.control(n, visit.layer, .k, s.inputs[1]);
            self.control(n, visit.layer, .v, s.inputs[2]);
        }

        self.attention(E, probe, rows, v, visit);
        self.feedForward(probe, rows, v, visit);

        if (visit.keep) |buffer| {
            for (0..n) |i| {
                @memcpy(self.depthRow(i, buffer), s.cur[i * d ..][0..d]);
            }
        }
    }

    /// The Q, K, and V inputs of each row: the attention mix of the blocks and the input, or the
    /// input alone on a layer without a query. A window layer mixes one query for all three. A
    /// visit with one input writes `inputs[0]` alone.
    fn attentionInputs(self: *Self, n: usize, visit: *const Visit) void {
        const s = &self.scratch;
        const d = self.widths.d;
        const global = visit.region.kind == .global;
        const n_inputs: usize = if (oneInput(visit)) 1 else 3;
        if (!visit.attn_mix) {
            for (s.inputs[0..n_inputs]) |in| {
                @memcpy(in[0 .. n * d], s.cur[0 .. n * d]);
            }

            return;
        }

        const query = self.weights.vector(visit.layer, .attn_res_query);
        const n_queries: usize = if (global) 3 else 1;
        assert(query.len == n_queries * d);
        for (0..n) |i| {
            var states: [mix_states_max][]const f32 = undefined;
            const list = self.gatherStates(&states, i, visit.attn_blocks, s.cur[i * d ..][0..d]);
            const mixed = s.mixed[i * 3 * d ..][0 .. n_queries * d];
            inkling.depthMix(list, query, mixed);
            for (s.inputs[0..n_inputs], 0..) |in, j| {
                const from = if (global) j else 0;
                @memcpy(in[i * d ..][0..d], mixed[from * d ..][0..d]);
            }
        }
    }

    /// The four messages of each row from the previous blocks and the output of the lap before.
    fn messageRows(self: *Self, n: usize, visit: *const Visit) void {
        const s = &self.scratch;
        const d = self.widths.d;
        const query = self.weights.vector(visit.layer, .loop_msg_query);
        assert(query.len == 4 * d);
        assert(visit.messages.len >= 1);
        for (0..n) |i| {
            var states: [mix_states_max][]const f32 = undefined;
            const previous_blocks = visit.messages[0 .. visit.messages.len - 1];
            const last = self.depthRow(i, self.plan.depthOf(visit.messages[previous_blocks.len]));
            const list = self.gatherStates(&states, i, previous_blocks, last);
            inkling.depthMix(list, query, s.msgs[i * 4 * d ..][0 .. 4 * d]);
        }
    }

    /// Replace each row of `x` with the controller `c` of `layer` over `x` and message `c`.
    fn control(self: *Self, n: usize, layer: u32, c: weights_mod.Controller, x: []f32) void {
        const s = &self.scratch;
        const d = self.widths.d;
        const gr = self.widths.gate_rank;
        const m = @intFromEnum(c);
        for (0..n) |i| {
            const msg = s.msgs[(i * 4 + m) * d ..][0..d];
            inkling.loopGate(x[i * d ..][0..d], msg, s.gate[i * 2 * d ..][0 .. 2 * d]);
        }

        const w = &self.weights;
        self.linear(w.controller(layer, c, .down), s.gate[0 .. n * 2 * d], s.low, n);
        self.linear(w.controller(layer, c, .gain), s.low[0 .. n * gr], s.gain, n);
        self.linear(w.controller(layer, c, .forget), s.low[0 .. n * gr], s.forget, n);
        for (0..n) |i| {
            const msg = s.msgs[(i * 4 + m) * d ..][0..d];
            const row = i * d;
            inkling.loopControl(x[row..][0..d], msg, s.gain[row..][0..d], s.forget[row..][0..d]);
        }
    }

    /// The attention part of a visit: the norms, the projections, the convolutions, the clips, the
    /// KV commit, the attention, the output gate and projection, the post conv, and the block
    /// rule. It leaves the FFN input in `ffn_in`.
    fn attention(
        self: *Self,
        comptime E: type,
        probe: anytype,
        rows: []const StepRow,
        v: u32,
        visit: *const Visit,
    ) void {
        const s = &self.scratch;
        const w = self.widths;
        const d = w.d;
        const n = rows.len;
        const layer = visit.layer;
        const global = visit.region.kind == .global;
        const eps = self.card.rms_norm_eps;

        // Norm the inputs. A window layer holds one norm weight for all three, so a visit with one
        // input norms it once for Q, K, and V.
        const norm_roles: [3]weights_mod.Role = if (global)
            .{ .attn_q_inp_norm, .attn_k_inp_norm, .attn_v_inp_norm }
        else
            .{ .attn_norm, .attn_norm, .attn_norm };
        const one_input = oneInput(visit);
        const n_inputs: usize = if (one_input) 1 else 3;
        for (s.inputs[0..n_inputs], s.normed[0..n_inputs], norm_roles[0..n_inputs]) |x, out, role| {
            const weight = self.weights.vector(layer, role);
            for (0..n) |i| {
                ops.rmsnorm(x[i * d ..][0..d], weight, eps, out[i * d ..][0..d]);
            }
        }

        // Project.
        const sp_proj = span.begin(.ofOps(.initOne(.attn_proj)));
        const xq = s.normed[0][0 .. n * d];
        const xk = (if (one_input) s.normed[0] else s.normed[1])[0 .. n * d];
        const xv = (if (one_input) s.normed[0] else s.normed[2])[0 .. n * d];
        const wt = &self.weights;
        self.linear(wt.matrix(layer, .attn_q), xq, s.q, n);
        self.linear(wt.matrix(layer, .attn_k), xk, s.k_proj, n);
        self.linear(wt.matrix(layer, .attn_v), xv, s.v_proj, n);
        self.linear(wt.matrix(layer, .attn_rel), xq, s.r, n);
        self.linear(wt.matrix(layer, .attn_sink_proj), xq, s.sink, n);
        self.linear(wt.matrix(layer, .attn_gate), xq, s.attn_gate, n);
        if (global) {
            self.linear(wt.matrix(layer, .attn_k_conv_proj), xk, s.k_taps, n);
            self.linear(wt.matrix(layer, .attn_v_conv_proj), xv, s.v_taps, n);
        }
        sp_proj.end();

        // Convolve K and V with the history of the visit.
        const k_taps: ?[]const f32 = if (global) s.k_taps[0 .. n * w.taps] else null;
        const v_taps: ?[]const f32 = if (global) s.v_taps[0 .. n * w.taps] else null;
        const k_conv = wt.vector(layer, .attn_k_conv);
        const v_conv = wt.vector(layer, .attn_v_conv);
        self.convRuns(rows, v, .k, s.k_proj[0 .. n * w.kv], k_conv, k_taps, s.k[0 .. n * w.kv]);
        const v_in = s.v_proj[0 .. n * w.kv];
        self.convRuns(rows, v, .v, v_in, v_conv, v_taps, s.v_conv[0 .. n * w.kv]);

        self.clipRows(rows, layer, global);
        for (rows, 0..) |r, i| {
            note(probe, .attn_q, v, r, 0, s.q[i * w.q ..][0..w.q]);
            note(probe, .attn_k, v, r, 0, s.k[i * w.kv ..][0..w.kv]);
            note(probe, .attn_v, v, r, 0, s.v[i * w.kv ..][0..w.kv]);
            note(probe, .attn_rel, v, r, 0, s.r[i * w.heads * w.rank ..][0 .. w.heads * w.rank]);
        }

        // The bias table of each row holds the sink logit folded in.
        const rel_bias = wt.vector(layer, .attn_rel_bias);
        const extent: u32 = @intCast(rel_bias.len / w.rank);
        const table_len = w.heads * (extent + 1);
        for (0..n) |i| {
            inkling.biasTable(
                rel_bias,
                s.r[i * w.heads * w.rank ..][0 .. w.heads * w.rank],
                s.sink[i * w.heads ..][0..w.heads],
                w.rank,
                s.table[i * w.table ..][0..table_len],
            );
        }

        self.commitKv(E, rows, visit);
        self.attendRows(E, rows, visit, extent);
        for (rows, 0..) |r, i| {
            note(probe, .attn_heads, v, r, 0, s.attn[i * w.q ..][0..w.q]);
        }

        // Gate the output, project it, and convolve it.
        for (s.attn[0 .. n * w.q], s.attn_gate[0 .. n * w.q]) |*o, g| {
            o.* *= 1.0 / (1.0 + @exp(-g));
        }

        const sp_o = span.begin(.ofOps(.initOne(.o_proj)));
        self.linear(wt.matrix(layer, .attn_output), s.attn[0 .. n * w.q], s.proj, n);
        sp_o.end();
        const post_conv = wt.vector(layer, .attn_post_conv);
        self.convRuns(rows, v, .attn, s.proj[0 .. n * d], post_conv, null, s.post[0 .. n * d]);

        // A block start restarts the residual from the attention output.
        for (rows, 0..) |r, i| {
            const out = s.ffn_in[i * d ..][0..d];
            const post = s.post[i * d ..][0..d];
            note(probe, .attn_post, v, r, 0, post);
            if (visit.block_start) {
                @memcpy(out, post);
            } else {
                for (out, s.cur[i * d ..][0..d], post) |*o, c, a| {
                    o.* = c + a;
                }
            }

            note(probe, .attn_residual, v, r, 0, out);
        }
    }

    /// Clip each head of Q, K, and R, norm each head of V, and scale Q and R of a global visit by
    /// the log scale of the position of the row.
    fn clipRows(self: *Self, rows: []const StepRow, layer: u32, global: bool) void {
        const s = &self.scratch;
        const w = self.widths;
        const k = self.params;
        const hd = w.head_dim;
        const q_clip = self.weights.vector(layer, .attn_q_clip);
        const rel_clip = self.weights.vector(layer, .attn_rel_clip);
        const floor: f32 = @floatFromInt(k.log_scale_floor);
        for (rows, 0..) |r, i| {
            const q = s.q[i * w.q ..][0..w.q];
            const rr = s.r[i * w.heads * w.rank ..][0 .. w.heads * w.rank];
            for (0..w.heads) |h| {
                inkling.normClip(q[h * hd ..][0..hd], q_clip[h * hd ..][0..hd], k.qk_clip);
                const rel = rr[h * w.rank ..][0..w.rank];
                inkling.normClip(rel, rel_clip[h * w.rank ..][0..w.rank], k.rel_clip);
            }

            for (0..w.kv_heads) |g| {
                const at = i * w.kv + g * hd;
                inkling.normClip(s.k[at..][0..hd], null, k.qk_clip);
                const eps = self.card.rms_norm_eps;
                ops.rmsnorm(s.v_conv[at..][0..hd], s.ones, eps, s.v[at..][0..hd]);
            }

            if (global) {
                const tau = inkling.logScale(r.pos, floor, k.log_scale_alpha);
                for (q) |*x| {
                    x.* *= tau;
                }

                for (rr) |*x| {
                    x.* *= tau;
                }
            }
        }
    }

    /// Write the K and V rows of every row into the region of the visit, before any row attends.
    fn commitKv(self: *Self, comptime E: type, rows: []const StepRow, visit: *const Visit) void {
        const s = &self.scratch;
        const w = self.widths;
        const sp = span.begin(.ofOps(.initOne(.kv_commit)));
        defer sp.end();

        const index = visit.region.index;
        for (rows, 0..) |r, i| {
            const cache, const at = self.regionRow(r, visit);
            store(E, cache.kDstAs(E, index, at), s.k[i * w.kv ..][0..w.kv]);
            store(E, cache.vDstAs(E, index, at), s.v[i * w.kv ..][0..w.kv]);
        }
    }

    /// The attention of every row. A pool unit holds the query heads of one KV head of one row,
    /// so a decode step of one row still spreads over the pool. Each head folds alone and writes
    /// its own output, so the unit split and the thread count move no bit.
    fn attendRows(
        self: *Self,
        comptime E: type,
        rows: []const StepRow,
        visit: *const Visit,
        extent: u32,
    ) void {
        const sp = span.begin(.ofOps(.initOne(.attention)));
        defer sp.end();

        const Units = AttendUnits(E);
        const ctx: Units = .{ .runner = self, .rows = rows, .visit = visit, .extent = extent };
        const w = self.widths;
        const flops: u64 = 4 * @as(u64, w.q) * self.max_seq * rows.len;
        const n_units: u32 = @intCast(rows.len * w.kv_heads);
        const parts = self.policy.parts(self.pool.threads(), n_units, flops);
        self.pool.run(Units, &ctx, Units.unit, n_units, parts);
    }

    fn AttendUnits(comptime E: type) type {
        return struct {
            runner: *const Self,
            rows: []const StepRow,
            visit: *const Visit,
            extent: u32,

            fn unit(self: *const @This(), u: u32) void {
                const r = self.runner;
                const s = &r.scratch;
                const w = r.widths;
                const i = u / w.kv_heads;
                const g = u % w.kv_heads;
                const row = self.rows[i];
                const window = self.visit.region.kind == .window;
                const caches = if (window) r.window_kv else r.global_kv;
                const cache = &caches[row.slot];
                const index = self.visit.region.index;
                const ring = cache.max_seq;
                const seen = row.pos + 1;
                const span_rows = if (window) @min(seen, r.params.sliding_window) else seen;
                const shape: inkling.RelBiasShape = .{
                    .n_heads = w.heads,
                    .n_kv_heads = w.kv_heads,
                    .head_dim = w.head_dim,
                    .extent = self.extent,
                };
                const group = w.heads / w.kv_heads;
                const heads: inkling.HeadRange = .{ .lo = g * group, .hi = (g + 1) * group };
                ops.relBiasAttention(E, .{
                    .q = s.q[i * w.q ..][0..w.q],
                    .k_rows = cache.kSliceAs(E, index, ring - 1),
                    .v_rows = cache.vSliceAs(E, index, ring - 1),
                    .ring_rows = ring,
                    .first = row.pos + 1 - span_rows,
                    .pos = row.pos,
                    .table = s.table[i * w.table ..][0..shape.tableLen()],
                    .sink = s.zero_sinks,
                    .shape = shape,
                }, heads, s.attn[i * w.q ..][0..w.q]);
            }
        };
    }

    /// The FFN part of a visit: the FFN mix, the FFN message, the norm, the MoE, the post conv, and
    /// the residual into `cur`.
    fn feedForward(
        self: *Self,
        probe: anytype,
        rows: []const StepRow,
        v: u32,
        visit: *const Visit,
    ) void {
        const s = &self.scratch;
        const d = self.widths.d;
        const n = rows.len;
        const layer = visit.layer;
        const query = self.weights.vector(layer, .ffn_res_query);
        for (0..n) |i| {
            var states: [mix_states_max][]const f32 = undefined;
            const list = self.gatherStates(&states, i, visit.ffn_blocks, s.ffn_in[i * d ..][0..d]);
            inkling.depthMix(list, query, s.mix_out[i * d ..][0..d]);
        }

        if (visit.messages.len > 0) {
            self.control(n, layer, .ffn, s.mix_out);
        }

        const norm = self.weights.vector(layer, .ffn_norm);
        for (0..n) |i| {
            const row = i * d;
            const eps = self.card.rms_norm_eps;
            ops.rmsnorm(s.mix_out[row..][0..d], norm, eps, s.ffn_normed[row..][0..d]);
        }

        self.experts(probe, rows, v, layer);

        const post_conv = self.weights.vector(layer, .ffn_post_conv);
        self.convRuns(rows, v, .ffn, s.moe_out[0 .. n * d], post_conv, null, s.ffn_out[0 .. n * d]);
        for (rows, 0..) |r, i| {
            const cur = s.cur[i * d ..][0..d];
            for (cur, s.ffn_in[i * d ..][0..d], s.ffn_out[i * d ..][0..d]) |*c, f, y| {
                c.* = f + y;
            }

            note(probe, .ffn_post, v, r, 0, s.ffn_out[i * d ..][0..d]);
            note(probe, .ffn_residual, v, r, 0, cur);
        }
    }

    /// The router, the top-k, the route weights, the expert groups, the expert matrices over the
    /// gathered rows, and the expert sum of each row.
    fn experts(self: *Self, probe: anytype, rows: []const StepRow, v: u32, layer: u32) void {
        const s = &self.scratch;
        const w = self.widths;
        const d = w.d;
        const k = w.used;
        const n = rows.len;
        const m = self.card.moe.?;

        const router = self.weights.matrix(layer, .ffn_gate_inp);
        self.linear(router, s.ffn_normed[0 .. n * d], s.router, n);
        const bias = self.weights.vectorOr(layer, .exp_probs_b) orelse s.zero_bias;
        for (rows, 0..) |r, i| {
            const logits = s.router[i * w.experts ..][0..w.experts];
            const probs = s.probs[i * w.experts ..][0..w.experts];
            const ids = s.ids[i * k ..][0..k];
            const weights = s.route_weights[i * k ..][0..k];
            moe.routeTopK(logits, bias, probs, ids);
            moe.routeWeights(probs, ids, m.weights_scale, weights);
            note(probe, .ffn_router_logits, v, r, 0, logits);
            noteIds(probe, .ffn_expert_ids, v, r, ids);
            note(probe, .ffn_route_weights, v, r, 0, weights);
        }

        const groups: moe.ExpertGroups = .init(s.ids[0 .. n * k], s.offsets, s.order[0 .. n * k]);
        const sp_gate_up = span.begin(.ofOps(.initOne(.gate_up_proj)));
        var e: u32 = 0;
        while (e < w.experts) : (e += 1) {
            const pairs = groups.pairs(e);
            if (pairs.len == 0) continue;

            const g = pairs.len;
            assert(g <= n);
            for (pairs, 0..) |p, j| {
                @memcpy(s.gather_in[j * d ..][0..d], s.ffn_normed[(p / k) * d ..][0..d]);
            }

            const gate_up_w = self.weights.gateUp(layer, e);
            self.linear(gate_up_w, s.gather_in[0 .. g * d], s.gather_gate_up, g);
            for (0..g) |j| {
                const gate_up = s.gather_gate_up[j * 2 * w.ffn ..][0 .. 2 * w.ffn];
                const act = s.gather_act[j * w.ffn ..][0..w.ffn];
                moe.situ(gate_up, m.situ_beta, m.situ_linear_beta, act);
            }

            const down_w = self.weights.downOf(layer, e);
            self.linear(down_w, s.gather_act[0 .. g * w.ffn], s.gather_down, g);
            for (pairs, 0..) |p, j| {
                @memcpy(s.downs[p * d ..][0..d], s.gather_down[j * d ..][0..d]);
                if (comptime probe_mod.isActive(@TypeOf(probe))) {
                    const r = rows[p / k];
                    const part = p % k;
                    const gate_up = s.gather_gate_up[j * 2 * w.ffn ..][0 .. 2 * w.ffn];
                    probe.floats(.ffn_gate_up_proj, v, r, part, gate_up);
                    probe.floats(.ffn_situ, v, r, part, s.gather_act[j * w.ffn ..][0..w.ffn]);
                    probe.floats(.ffn_down_proj, v, r, part, s.gather_down[j * d ..][0..d]);
                }
            }
        }
        sp_gate_up.end();

        for (rows, 0..) |r, i| {
            const downs = s.downs[i * k * d ..][0 .. k * d];
            const out = s.moe_out[i * d ..][0..d];
            moe.sumExperts(downs, s.route_weights[i * k ..][0..k], out);
            note(probe, .ffn_expert_sum, v, r, 0, out);
        }
    }

    /// The output mix, the output norm, the head, and the softcap of the `want_logits` suffix.
    fn head(self: *Self, probe: anytype, rows: []const StepRow) void {
        const first = step_row.wantLogitsFirst(rows);
        if (first == rows.len) return;

        const s = &self.scratch;
        const d = self.widths.d;
        const vocab = self.card.vocab_size;
        const sp_norm = span.begin(.ofOps(.initOne(.final_norm)));
        for (rows[first..], first..) |r, i| {
            var states: [mix_states_max][]const f32 = undefined;
            const blocks = self.plan.output_blocks;
            const list = self.gatherStates(&states, i, blocks, s.cur[i * d ..][0..d]);
            const mixed = s.head_mix[i * d ..][0..d];
            inkling.depthMix(list, self.weights.output_res_query, mixed);
            const normed = s.head_normed[i * d ..][0..d];
            ops.rmsnorm(mixed, self.weights.output_norm, self.card.rms_norm_eps, normed);
            note(probe, .final_norm, null, r, 0, normed);
        }
        sp_norm.end();

        const n_logits = rows.len - first;
        assert(self.logits.len >= n_logits * vocab);
        const sp_head = span.begin(.ofOps(.initOne(.lm_head)));
        const normed = s.head_normed[first * d .. rows.len * d];
        self.linear(self.weights.head, normed, self.logits, n_logits);
        sp_head.end();

        const logits = self.logits[0 .. n_logits * vocab];
        inkling.softcap(logits, self.params.softcap);
        for (rows[first..], 0..) |r, j| {
            note(probe, .logits, null, r, 0, logits[j * vocab ..][0..vocab]);
        }
    }

    // -- helpers ------------------------------------------------------------

    fn linear(self: *Self, w: Tensor, inputs: []const f32, outs: []f32, n: usize) void {
        assert(inputs.len == n * w.shape[0]);
        assert(outs.len >= n * w.shape[1]);

        linear_dispatch.linearBatchDispatch(self.pool, self.policy, inputs, w, outs, n);
    }

    /// Run the short conv of `stream` over each run of rows of one slot, in position order.
    fn convRuns(
        self: *Self,
        rows: []const StepRow,
        v: u32,
        stream: Stream,
        xs: []const f32,
        weight: []const f32,
        taps: ?[]const f32,
        out: []f32,
    ) void {
        const width = self.widths.stream(stream).width;
        assert(xs.len == rows.len * width);
        assert(out.len == xs.len);

        const tw = self.widths.taps;
        var start: usize = 0;
        while (start < rows.len) {
            var end = start + 1;
            while (end < rows.len and rows[end].slot == rows[start].slot) {
                end += 1;
            }

            const dynamic: ?inkling.ConvTaps = if (taps) |t| .{
                .taps = t[start * tw .. end * tw],
                .head_dim = self.widths.head_dim,
            } else null;
            inkling.shortConv(
                xs[start * width .. end * width],
                self.convState(rows[start].slot, v, stream),
                weight,
                dynamic,
                out[start * width .. end * width],
            );
            start = end;
        }

        assert(start == rows.len);
    }

    /// The mix states of row `i`: the depth buffers of `blocks`, then `last`.
    fn gatherStates(
        self: *Self,
        states: *[mix_states_max][]const f32,
        i: usize,
        blocks: []const visits.Src,
        last: []const f32,
    ) []const []const f32 {
        assert(blocks.len + 1 <= mix_states_max);

        for (blocks, states[0..blocks.len]) |src, *state| {
            state.* = self.depthRow(i, self.plan.depthOf(src));
        }

        states[blocks.len] = last;
        return states[0 .. blocks.len + 1];
    }

    /// The KV region of the visit of `r` and the KV row of its position.
    fn regionRow(self: *Self, r: StepRow, visit: *const Visit) struct { *KvCache, u32 } {
        return switch (visit.region.kind) {
            .global => .{ &self.global_kv[r.slot], r.pos },
            .window => .{ &self.window_kv[r.slot], self.ringPos(r.pos) },
        };
    }

    fn depthRow(self: *Self, i: usize, buffer: u32) []f32 {
        const d = self.widths.d;
        assert(buffer < self.widths.depth);
        return self.scratch.depth[(i * self.widths.depth + buffer) * d ..][0..d];
    }

    fn slotConv(self: *Self, slot: u32) []f32 {
        const len = self.plan.visits.len * self.widths.conv;
        return self.conv_state[slot * len ..][0..len];
    }

    fn convState(self: *Self, slot: u32, v: u32, stream: Stream) []f32 {
        const at = self.widths.stream(stream);
        const lags = inkling.conv_taps - 1;
        return self.slotConv(slot)[v * self.widths.conv + at.offset ..][0 .. lags * at.width];
    }
};

/// One KV region per slot of `n_regions` regions of `rows` rows. Empty when no visit takes it.
fn allocKv(
    arena: Allocator,
    card: *const loader.ModelCard,
    n_slots: u32,
    n_regions: u32,
    rows: u32,
    options: InklingRunner.Options,
) Allocator.Error![]KvCache {
    if (n_regions == 0) return &.{};

    const caches = try arena.alloc(KvCache, n_slots);
    for (caches) |*cache| {
        cache.* = try .init(
            arena,
            n_regions,
            card.n_kv_heads,
            card.head_dim,
            rows,
            options.kv_dtype,
        );
    }

    return caches;
}

/// True when Q, K, and V of `visit` read one input. A window layer mixes one query and holds one
/// norm weight, and only a message controller makes the three inputs differ.
fn oneInput(visit: *const Visit) bool {
    return visit.region.kind == .window and visit.messages.len == 0;
}

/// Narrow a finished f32 row into a KV row of element type `E`.
fn store(comptime E: type, dst: []E, src: []const f32) void {
    assert(dst.len == src.len);
    for (dst, src) |*o, x| {
        o.* = if (E == f32) x else @floatCast(x);
    }
}

fn note(
    probe: anytype,
    cp: InklingRunner.Checkpoint,
    v: ?u32,
    r: StepRow,
    part: u32,
    values: []const f32,
) void {
    if (comptime !probe_mod.isActive(@TypeOf(probe))) return;
    probe.floats(cp, v, r, part, values);
}

fn noteIds(
    probe: anytype,
    cp: InklingRunner.Checkpoint,
    v: ?u32,
    r: StepRow,
    values: []const u32,
) void {
    if (comptime !probe_mod.isActive(@TypeOf(probe))) return;
    probe.ids(cp, v, r, 0, values);
}

// -- tests ------------------------------------------------------------------

const testing = std.testing;
const parser = @import("../../io/gguf/parser.zig");
const runner_surface = @import("../runner_surface.zig");
const test_gguf = @import("../testing/test_gguf.zig");
const Sessions = @import("../session.zig").Sessions;

/// The window of every runner here.
const test_window: u32 = 40;

/// The tokens of the test sequences: 36 positions, past four laps of the smallest ring.
const sequence = [_]u32{
    3, 1, 4, 1, 5, 2, 6, 5, 3, 5, 0, 7, 2, 4, 6, 7, 1, 0,
    5, 3, 7, 2, 1, 6, 0, 4, 4, 3, 2, 7, 6, 1, 5, 0, 2, 3,
};

/// The position where the clone test forks: past one lap of the smallest ring, 15 rows.
const fork: u32 = 18;

/// `sequence` up to `fork`, then another tail.
const forked = sequence[0..fork].* ++ [_]u32{
    6, 0, 3, 7, 1, 5, 2, 2, 4, 0, 6, 3, 1, 7, 5, 4, 0, 6,
};

/// The tokens that a slot holds before a clone replaces its state.
const stale = [_]u32{ 7, 7, 2, 0, 4, 6, 1, 3, 5, 5, 0, 2 };

/// The chunk sizes of a chunked prefill of `sequence`, at most `test_rows` each.
const chunks = [_]u32{ 3, 1, 8, 5, 8, 2, 1, 4, 4 };

const test_rows: u32 = 8;

/// This build reads every type of the file. A build without the kernels of the expert types or of
/// the Q4_K table refuses the file at init.
const reads_file = linear_dispatch.linearHasKernel(.iq2_xxs) and
    linear_dispatch.embedHasKernel(.q4_k);

const test_vocab = test_gguf.tokens.len;

/// The parsed tiny file. The runner reads no map, so the loaded value holds none.
fn loadFile(arena: Allocator) !loader.Loaded {
    const built = try test_gguf.buildInkling(arena);
    const name = "inkling.gguf";
    const parsed = try parser.parse(arena, built.bytes);
    const card = try loader.cardFromParsed(parsed, name, .debug);
    const refs = try loader.bindTensors(arena, parsed, built.bytes, name, .debug);
    return .{ .map = undefined, .parsed = parsed, .card = card, .tensors = refs };
}

const Setup = struct {
    kv_dtype: dtype.KvDtype = .f32,
    n_slots: u32 = 1,
    threads: u32 = 1,
    ring_rows: ?u32 = null,
};

/// A runner on the tiny file with its own pool. Every op of a pool of more than one thread
/// splits, so a pool test reaches the parallel paths.
const TestRunner = struct {
    pool: Pool,
    runner: InklingRunner,

    fn init(self: *TestRunner, arena: Allocator, loaded: *const loader.Loaded, setup: Setup) !void {
        try self.pool.init(testing.io, setup.threads, 0);
        errdefer self.pool.deinit();
        self.runner = try .init(arena, loaded, .{
            .plan = kv_budget.pinned(setup.n_slots, test_window),
            .max_rows = test_rows,
            .pool = &self.pool,
            .policy = .{ .n_threads = setup.threads, .min_parallel_flops = 0 },
            .kv_dtype = setup.kv_dtype,
            .ring_rows = setup.ring_rows,
        });
    }

    fn deinit(self: *TestRunner) void {
        self.pool.deinit();
    }
};

/// The logits of each position of `tokens`, one step per token.
fn decodeAll(
    r: *InklingRunner,
    tokens: *const [sequence.len]u32,
    out: *[sequence.len * test_vocab]f32,
) !void {
    for (tokens, 0..) |token, pos| {
        const logits = try r.step(token, @intCast(pos));
        @memcpy(out[pos * test_vocab ..][0..test_vocab], logits);
    }
}

/// The logits of the last position of each chunk of a chunked prefill of `sequence`. Every
/// third chunk runs without a head, and its entry stays NaN.
fn prefillAll(r: *InklingRunner, out: *[sequence.len * test_vocab]f32) !void {
    @memset(out, std.math.nan(f32));
    var pos: u32 = 0;
    for (chunks, 0..) |len, c| {
        const ids = sequence[pos..][0..len];
        const last = pos + len - 1;
        if (c % 3 == 2) {
            try r.prefillBatchNoLogits(ids, pos);
        } else {
            @memcpy(out[last * test_vocab ..][0..test_vocab], try r.prefillBatch(ids, pos));
        }

        pos += len;
    }

    assert(pos == sequence.len);
}

/// Every non-NaN entry of `got` equals `want` bit for bit.
fn expectSameBits(want: []const f32, got: []const f32) !void {
    assert(want.len == got.len);
    var compared: usize = 0;
    for (want, got) |a, b| {
        if (std.math.isNan(b)) continue;

        compared += 1;
        if (@as(u32, @bitCast(a)) != @as(u32, @bitCast(b))) return error.TestExpectedEqual;
    }

    try testing.expect(compared >= test_vocab);
}

/// A probe that keeps a hash of each checkpoint of each row, keyed by position. Two runs of one
/// sequence then name their first differing checkpoint.
const RecordProbe = struct {
    pub const active = true;

    const Checkpoint = InklingRunner.Checkpoint;

    const Key = struct { pos: u32, visit: u32, cp: Checkpoint, part: u32 };
    const Map = std.AutoHashMap(Key, u64);

    map: *Map,

    pub fn floats(
        self: RecordProbe,
        cp: Checkpoint,
        v: ?u32,
        r: StepRow,
        part: u32,
        x: []const f32,
    ) void {
        self.put(cp, v, r, part, std.mem.sliceAsBytes(x));
    }

    pub fn ids(
        self: RecordProbe,
        cp: Checkpoint,
        v: ?u32,
        r: StepRow,
        part: u32,
        x: []const u32,
    ) void {
        self.put(cp, v, r, part, std.mem.sliceAsBytes(x));
    }

    fn put(self: RecordProbe, cp: Checkpoint, v: ?u32, r: StepRow, part: u32, b: []const u8) void {
        const head_visit: u32 = 999;
        const visit: u32 = if (v) |x| x + 1 else if (cp == .final_norm or cp == .logits)
            head_visit
        else
            0;
        const key: Key = .{ .pos = r.pos, .visit = visit, .cp = cp, .part = part };
        self.map.put(key, std.hash.Wyhash.hash(0, b)) catch @panic("test probe: out of memory");
    }

    /// The first checkpoint, in forward order, where two records differ.
    fn firstDiff(a: *const Map, b: *const Map) ?Key {
        var best: ?Key = null;
        var it = a.iterator();
        while (it.next()) |entry| {
            const other = b.get(entry.key_ptr.*) orelse continue;
            if (other == entry.value_ptr.*) continue;

            const key = entry.key_ptr.*;
            if (best == null or before(key, best.?)) {
                best = key;
            }
        }

        return best;
    }

    fn before(a: Key, b: Key) bool {
        if (a.pos != b.pos) return a.pos < b.pos;
        if (a.visit != b.visit) return a.visit < b.visit;
        if (a.cp != b.cp) return @intFromEnum(a.cp) < @intFromEnum(b.cp);
        return a.part < b.part;
    }
};

/// Run the decode and the chunked prefill of `sequence` on two fresh runners with records, and
/// return the first differing checkpoint.
fn diagnose(arena: Allocator, loaded: *const loader.Loaded, a: Setup, b: Setup) !?RecordProbe.Key {
    var maps: [2]RecordProbe.Map = .{ .init(testing.allocator), .init(testing.allocator) };
    defer for (&maps) |*m| m.deinit();
    for ([_]Setup{ a, b }, &maps, 0..) |setup, *map, run| {
        var t: TestRunner = undefined;
        try t.init(arena, loaded, setup);
        defer t.deinit();
        const probe: RecordProbe = .{ .map = map };
        if (run == 0) {
            for (sequence, 0..) |token, pos| {
                const at: u32 = @intCast(pos);
                const row: StepRow = .{ .slot = 0, .token = token, .pos = at, .want_logits = true };
                try t.runner.stepBatchProbed(&.{row}, probe);
            }
        } else {
            var rows: [test_rows]StepRow = undefined;
            var pos: u32 = 0;
            for (chunks) |len| {
                const chunk = step_row.chunkRows(&rows, sequence[pos..][0..len], pos, .last_row);
                try t.runner.stepBatchProbed(chunk, probe);
                pos += len;
            }
        }
    }

    return RecordProbe.firstDiff(&maps[0], &maps[1]);
}

test {
    _ = visits;
    _ = weights_mod;
    _ = probe_mod;
    _ = @import("checkpoint.zig");
    _ = @import("reference_test.zig");
}

test "InklingRunner: the surface of a runner with recurrent state" {
    comptime runner_surface.requireSurface(InklingRunner, kv_budget.KvPlan);
    comptime runner_surface.requireRecurrentState(InklingRunner);
    comptime probe_mod.assertProbe(RecordProbe, InklingRunner.Checkpoint);
    comptime std.debug.assert(runner_surface.hasProbeEntry(InklingRunner));
}

test "InklingRunner: the visit plan of the tiny file" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();

    const card = test_gguf.inklingCard();
    const plan = try visits.visitPlan(arena_state.allocator(), &card);
    const layers = [_]u32{ 0, 1, 2, 3, 4, 5, 2, 3, 4, 5, 2, 3, 4, 5, 6, 7 };
    try testing.expectEqual(layers.len, plan.visits.len);
    for (plan.visits, layers) |v, layer| {
        try testing.expectEqual(layer, v.layer);
    }

    try testing.expectEqual(8, plan.global_count);
    try testing.expect(plan.visits[6].input.eql(.{ .out = 1 }));
    try testing.expect(plan.visits[10].input.eql(.{ .out = 1 }));

    // A lap past the first reads one previous block, then the output of the lap before.
    const want_messages = [_][2]visits.Src{
        .{ .{ .out = 3 }, .{ .out = 5 } },
        .{ .{ .out = 7 }, .{ .out = 9 } },
    };
    for ([_]u32{ 6, 13 }, want_messages) |v, want| {
        try testing.expectEqual(2, plan.visits[v].messages.len);
        for (want, plan.visits[v].messages) |a, b| {
            try testing.expect(a.eql(b));
        }
    }

    const want_output = [_]visits.Src{ .embed, .{ .out = 1 }, .{ .out = 11 }, .{ .out = 13 } };
    try testing.expectEqual(want_output.len, plan.output_blocks.len);
    for (want_output, plan.output_blocks) |a, b| {
        try testing.expect(a.eql(b));
    }
}

test "InklingRunner: a chunked prefill gives the logits of the decode of each token, bit for bit" {
    if (!reads_file) return error.SkipZigTest;

    for ([_]dtype.KvDtype{ .f32, .f16 }) |kv_dtype| {
        var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
        defer arena_state.deinit();

        const arena = arena_state.allocator();
        const loaded = try loadFile(arena);
        const setup: Setup = .{ .kv_dtype = kv_dtype };
        var decoded: [sequence.len * test_vocab]f32 = undefined;
        var prefilled: [sequence.len * test_vocab]f32 = undefined;
        {
            var t: TestRunner = undefined;
            try t.init(arena, &loaded, setup);
            defer t.deinit();
            try decodeAll(&t.runner, &sequence, &decoded);
        }
        {
            var t: TestRunner = undefined;
            try t.init(arena, &loaded, setup);
            defer t.deinit();
            try prefillAll(&t.runner, &prefilled);
        }

        // The logits stay inside the softcap and differ by position, so the bits carry signal.
        const cap = loaded.card.inkling.?.softcap;
        var distinct: usize = 0;
        for (decoded, 0..) |x, i| {
            try testing.expect(@abs(x) < 0.99 * cap);
            if (i >= test_vocab and x != decoded[i - test_vocab]) {
                distinct += 1;
            }
        }

        try testing.expect(distinct >= decoded.len / 2);
        expectSameBits(&decoded, &prefilled) catch |err| {
            // The stop rule asks for the first differing checkpoint, not a tolerance.
            if (try diagnose(arena, &loaded, setup, setup)) |k| {
                const text = "first differing checkpoint: pos {d}, visit {d}, {s}, part {d}\n";
                std.debug.print(text, .{ k.pos, k.visit, @tagName(k.cp), k.part });
            }
            return err;
        };
    }
}

test "InklingRunner: a ring of window - 1 + B rows gives the bits of a ring that never wraps" {
    if (!reads_file) return error.SkipZigTest;

    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();

    const arena = arena_state.allocator();
    const loaded = try loadFile(arena);
    // The smallest ring of the header rule. A chunk of 8 rows wraps it inside one step.
    const small: Setup = .{ .ring_rows = loaded.card.inkling.?.sliding_window - 1 + test_rows };
    const whole: Setup = .{ .ring_rows = test_window };
    var got: [2][sequence.len * test_vocab]f32 = undefined;
    for ([_]Setup{ small, whole }, &got) |setup, *out| {
        var t: TestRunner = undefined;
        try t.init(arena, &loaded, setup);
        defer t.deinit();
        try prefillAll(&t.runner, out);
        try testing.expect(t.runner.ring_rows == setup.ring_rows.?);
    }

    try expectSameBits(&got[1], &got[0]);
}

test "InklingRunner: 1 thread and 8 threads give the same bits" {
    if (!reads_file) return error.SkipZigTest;

    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();

    const arena = arena_state.allocator();
    const loaded = try loadFile(arena);
    var got: [2][sequence.len * test_vocab]f32 = undefined;
    for ([_]u32{ 1, 8 }, &got) |threads, *out| {
        var t: TestRunner = undefined;
        try t.init(arena, &loaded, .{ .threads = threads, .kv_dtype = .f16 });
        defer t.deinit();
        try prefillAll(&t.runner, out);
    }

    try expectSameBits(&got[0], &got[1]);
}

test "InklingRunner: a clone continues as its source, and a reset slot runs as a fresh one" {
    if (!reads_file) return error.SkipZigTest;

    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();

    const arena = arena_state.allocator();
    const loaded = try loadFile(arena);
    var decoded: [2][sequence.len * test_vocab]f32 = undefined;
    for ([_]*const [sequence.len]u32{ &sequence, &forked }, &decoded) |tokens, *out| {
        var t: TestRunner = undefined;
        try t.init(arena, &loaded, .{});
        defer t.deinit();
        try decodeAll(&t.runner, tokens, out);
    }

    const ring = loaded.card.inkling.?.sliding_window - 1 + test_rows;
    assert(fork > ring);
    var t: TestRunner = undefined;
    try t.init(arena, &loaded, .{ .n_slots = 2, .ring_rows = ring });
    defer t.deinit();
    const r = &t.runner;

    // Slot 1 holds other tokens first, so the clone must replace each of its KV rows and states.
    var rows: [test_rows]StepRow = undefined;
    for (stale, 0..) |token, pos| {
        const at: u32 = @intCast(pos);
        try r.stepBatch(&.{.{ .slot = 1, .token = token, .pos = at, .want_logits = false }});
    }

    var pos: u32 = 0;
    while (pos < fork) : (pos += test_rows) {
        const len = @min(test_rows, fork - pos);
        try r.stepBatch(step_row.chunkRows(&rows, sequence[pos..][0..len], pos, .none));
    }

    try r.cloneSlotState(0, 1, fork);

    // The two slots step two tails in one batch, and each gives the decode logits of its tail.
    pos = fork;
    while (pos < sequence.len) : (pos += 1) {
        const pair = [_]StepRow{
            .{ .slot = 0, .token = sequence[pos], .pos = pos, .want_logits = true },
            .{ .slot = 1, .token = forked[pos], .pos = pos, .want_logits = true },
        };
        try r.stepBatch(&pair);
        try expectSameBits(decoded[0][pos * test_vocab ..][0..test_vocab], r.logits[0..test_vocab]);
        const got = r.logits[test_vocab..][0..test_vocab];
        try expectSameBits(decoded[1][pos * test_vocab ..][0..test_vocab], got);
    }

    // A reset slot reads none of its old rows: slot 1 runs the other sequence from position 0.
    try r.resetSlotState(1);
    pos = 0;
    while (pos < sequence.len) : (pos += 1) {
        const token = sequence[pos];
        const row: StepRow = .{ .slot = 1, .token = token, .pos = pos, .want_logits = true };
        try r.stepBatch(&.{row});
        const want = decoded[0][pos * test_vocab ..][0..test_vocab];
        try expectSameBits(want, r.logits[0..test_vocab]);
    }
}

test "InklingRunner: a slot steps only at its next position, and a refused step changes nothing" {
    if (!reads_file) return error.SkipZigTest;

    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();

    // Each refusal logs one warn line, which is the expected path here.
    const level = std.testing.log_level;
    std.testing.log_level = .err;
    defer std.testing.log_level = level;

    const arena = arena_state.allocator();
    const loaded = try loadFile(arena);
    var decoded: [sequence.len * test_vocab]f32 = undefined;
    {
        var t: TestRunner = undefined;
        try t.init(arena, &loaded, .{});
        defer t.deinit();
        try decodeAll(&t.runner, &sequence, &decoded);
    }

    var t: TestRunner = undefined;
    try t.init(arena, &loaded, .{ .n_slots = 2 });
    defer t.deinit();
    const r = &t.runner;

    // A fresh slot starts at 0 only.
    try testing.expectError(error.PositionNotNext, r.step(sequence[1], 1));

    const half: u32 = sequence.len / 2;
    var pos: u32 = 0;
    while (pos < half) : (pos += 1) {
        _ = try r.step(sequence[pos], pos);
    }

    // A rewind, a repeat of the last position, and a skip each refuse. A batch with one bad slot
    // refuses whole, and a clone at a position other than the next one refuses too.
    const bad_starts = [_]u32{ 0, half - 1, half + 1 };
    for (bad_starts) |at| {
        try testing.expectError(error.PositionNotNext, r.step(sequence[at], at));
    }

    const pair = [_]StepRow{
        .{ .slot = 0, .token = sequence[half], .pos = half, .want_logits = true },
        .{ .slot = 1, .token = sequence[1], .pos = 1, .want_logits = true },
    };
    try testing.expectError(error.PositionNotNext, r.stepBatch(&pair));
    try testing.expectError(error.PositionNotNext, r.cloneSlotState(0, 1, half - 1));

    // A prefill chunk that skips a position refuses on both paths.
    const skipped = sequence[half + 1 ..][0..2];
    try testing.expectError(error.PositionNotNext, r.prefillBatch(skipped, half + 1));
    try testing.expectError(error.PositionNotNext, r.prefillBatchNoLogits(skipped, half + 1));

    // The refused calls changed no state: the decode goes on with the bits of a run without them.
    while (pos < sequence.len) : (pos += 1) {
        const logits = try r.step(sequence[pos], pos);
        try expectSameBits(decoded[pos * test_vocab ..][0..test_vocab], logits);
    }

    // A reset slot starts at 0 again.
    try r.resetSlotState(0);
    const first = try r.step(sequence[0], 0);
    try expectSameBits(decoded[0..test_vocab], first);
}

test "Sessions over the tiny file: a turn, a clone, a reused slot, and a refused position" {
    if (!reads_file) return error.SkipZigTest;

    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();

    // The refused step logs one warn line, which is the expected path here.
    const level = std.testing.log_level;
    std.testing.log_level = .err;
    defer std.testing.log_level = level;

    const arena = arena_state.allocator();
    const loaded = try loadFile(arena);
    var t: TestRunner = undefined;
    try t.init(arena, &loaded, .{ .n_slots = 3 });
    defer t.deinit();
    var pool: Sessions(InklingRunner) = try .init(arena, &t.runner);

    // A greedy turn: a prompt of two chunks, then decode steps.
    const prompt = sequence[0 .. test_rows + 4];
    const a = try pool.create(1, .{});
    var stream: [session_tokens]u32 = undefined;
    try sessionTurn(&pool, a, prompt, &stream);

    // A clone continues as its source: one batch of both gives one token stream.
    const b = try pool.clone(a, 2, .{});
    try testing.expectEqual(pool.posOf(a), pool.posOf(b));
    for (0..4) |_| {
        var pair: [2]u32 = undefined;
        try pool.decodeBatch(&.{ a, b }, &pair);
        try testing.expectEqual(pair[0], pair[1]);
    }

    // A reused slot resets its conv states, so the same turn gives the same stream.
    pool.destroy(a);
    const c = try pool.create(3, .{});
    try testing.expectEqual(a, c);
    var again: [session_tokens]u32 = undefined;
    try sessionTurn(&pool, c, prompt, &again);
    try testing.expectEqualSlices(u32, &stream, &again);

    // A step outside the pool moves the slot past the position of the session, as a call that
    // stepped the runner and then failed. The next advance of the pool refuses with a typed error
    // and moves no session.
    const at = pool.posOf(c);
    const row: StepRow = .{ .slot = c, .token = 0, .pos = at, .want_logits = false };
    try t.runner.stepBatch(&.{row});
    var out: [1]u32 = undefined;
    try testing.expectError(error.PositionNotNext, pool.decodeBatch(&.{c}, &out));
    try testing.expectEqual(at, pool.posOf(c));
    try testing.expectEqual(at + 1, t.runner.next_pos[c]);
}

/// The tokens of one session turn: the first sampled token and the decode steps after it.
const session_tokens = 6;

/// Feed `prompt` as one final turn of session `id`, then decode the rest of `out`.
fn sessionTurn(
    pool: *Sessions(InklingRunner),
    id: u32,
    prompt: []const u32,
    out: *[session_tokens]u32,
) !void {
    out[0] = (try pool.feed(id, prompt, true)).?;
    for (out[1..]) |*token| {
        try pool.decodeBatch(&.{id}, token[0..1]);
    }
}

/// The init of a runner on the tiny file after `edit` changes its tensor table or card.
fn initEdited(
    arena: Allocator,
    edit: *const fn (*loader.Loaded, []loader.TensorRef) void,
) InklingRunner.Error!void {
    var loaded = loadFile(arena) catch unreachable; // The tiny file loads.
    const refs = arena.dupe(loader.TensorRef, loaded.tensors) catch unreachable;
    edit(&loaded, refs);
    loaded.tensors = refs;
    var pool: Pool = undefined;
    pool.init(testing.io, 1, 0) catch unreachable;
    defer pool.deinit();
    _ = try InklingRunner.init(arena, &loaded, .{
        .plan = kv_budget.pinned(1, test_window),
        .max_rows = test_rows,
        .pool = &pool,
        .policy = .{},
        .kv_dtype = .f32,
    });
}

fn refNamed(refs: []loader.TensorRef, name: []const u8) *loader.TensorRef {
    for (refs) |*r| {
        if (std.mem.eql(u8, r.name, name)) return r;
    }

    unreachable; // Every edit names a tensor of the tiny file.
}

const edits = struct {
    fn missingExpert(_: *loader.Loaded, refs: []loader.TensorRef) void {
        refNamed(refs, "blk.3.ffn_down_exps.weight").name = "blk.3.ffn_down_exps.gone";
    }

    fn expertCount(_: *loader.Loaded, refs: []loader.TensorRef) void {
        refNamed(refs, "blk.1.ffn_gate_up_exps.weight").tensor.shape[2] = 7;
    }

    fn expertDtype(_: *loader.Loaded, refs: []loader.TensorRef) void {
        refNamed(refs, "blk.2.ffn_gate_up_exps.weight").tensor.dtype = .q5_0;
    }

    fn loopDtype(_: *loader.Loaded, refs: []loader.TensorRef) void {
        refNamed(refs, "blk.3.loop_v_ctrl_gain.weight").tensor.dtype = .q5_1;
    }

    fn convDtype(_: *loader.Loaded, refs: []loader.TensorRef) void {
        refNamed(refs, "blk.0.attn_k_conv.weight").tensor.dtype = .f16;
    }

    fn embedRows(_: *loader.Loaded, refs: []loader.TensorRef) void {
        refNamed(refs, loader.embed_tensor).tensor.shape[1] = test_vocab;
    }

    fn headRows(_: *loader.Loaded, refs: []loader.TensorRef) void {
        refNamed(refs, loader.head_tensor).tensor.shape[1] = test_vocab;
    }

    fn missingLoop(_: *loader.Loaded, refs: []loader.TensorRef) void {
        refNamed(refs, "blk.2.loop_msg_query.weight").name = "blk.2.loop_msg_query.gone";
    }

    /// A matrix as a 3-D tensor of one plane: the f32 router, a Q8_0 matrix, and the token table.
    fn routerRank3(_: *loader.Loaded, refs: []loader.TensorRef) void {
        addPlane(refNamed(refs, "blk.4.ffn_gate_inp.weight"));
    }

    fn matrixRank3(_: *loader.Loaded, refs: []loader.TensorRef) void {
        addPlane(refNamed(refs, "blk.0.attn_q.weight"));
    }

    fn embedRank3(_: *loader.Loaded, refs: []loader.TensorRef) void {
        addPlane(refNamed(refs, loader.embed_tensor));
    }

    fn addPlane(ref: *loader.TensorRef) void {
        assert(ref.tensor.n_dims == 2);
        ref.tensor.n_dims = 3;
        ref.tensor.shape[2] = 1;
    }

    fn otherArch(loaded: *loader.Loaded, _: []loader.TensorRef) void {
        loaded.card.arch = .llama;
    }
};

test "InklingRunner: init refuses each weight that the card does not describe" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();

    const arena = arena_state.allocator();
    const Case = struct {
        edit: *const fn (*loader.Loaded, []loader.TensorRef) void,
        want: InklingRunner.Error,
    };
    const cases = [_]Case{
        .{ .edit = edits.missingExpert, .want = error.MissingTensor },
        .{ .edit = edits.missingLoop, .want = error.MissingTensor },
        .{ .edit = edits.expertCount, .want = error.BadTensorShape },
        .{ .edit = edits.expertDtype, .want = error.UnsupportedWeightDtype },
        .{ .edit = edits.loopDtype, .want = error.UnsupportedWeightDtype },
        .{ .edit = edits.convDtype, .want = error.UnsupportedWeightDtype },
        .{ .edit = edits.embedRows, .want = error.BadTensorShape },
        .{ .edit = edits.headRows, .want = error.BadTensorShape },
        .{ .edit = edits.routerRank3, .want = error.BadTensorShape },
        .{ .edit = edits.matrixRank3, .want = error.BadTensorShape },
        .{ .edit = edits.embedRank3, .want = error.BadTensorShape },
        .{ .edit = edits.otherArch, .want = error.UnsupportedArchitecture },
    };
    // A build that cannot read the expert dtype refuses layer 0 before any edit.
    if (reads_file) {
        for (cases) |case| {
            try testing.expectError(case.want, initEdited(arena, case.edit));
        }
    }

    // The file itself: a build with its kernels reads it, and another build refuses its types.
    const plain = struct {
        fn edit(_: *loader.Loaded, _: []loader.TensorRef) void {}
    }.edit;
    if (reads_file) {
        try initEdited(arena, plain);
    } else {
        try testing.expectError(error.UnsupportedWeightDtype, initEdited(arena, plain));
    }
}
