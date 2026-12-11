//! `Qwen4Runner` runs the forward pass of a Qwen4 file on the CPU over a bounded set of slots. It
//! owns the bound weights, the KV regions, the recurrent states, the engram states, the scratch,
//! and the step. The ops of `ops/gated_residual.zig`, `ops/engram.zig`, `ops/gated_attention.zig`,
//! `ops/gdn.zig`, and `ops/moe.zig` and the linears hold no state. The runner calls them in the
//! order of the model.
//!
//! State of a row. A row carries `S` residual streams of `d` values, `H`, in its scratch stripe for
//! the length of one step. The embedding fills every stream. Each unit of a layer (the token mixer,
//! then the MoE) reads a mix of the streams (the prologue: a norm per stream, two linears, the
//! stream mix, and the inject weights) and writes its output back into each stream with its own
//! weight (the epilogue). The engram layer adds its output to every stream before its prologue.
//! After the last layer, the output mix gives the input of the head. No plain residual add exists.
//!
//! Step. `stepBatch` runs every op over all rows before the next op starts. So a layer writes the
//! K and V rows of every row before any row attends, and each projection streams its weight once
//! per step. Every per-row op reads the inputs of the solo call of its row, so a batch gives each
//! row the bits of the row run alone. The GDN state, the engram history, and the engram conv
//! state step per row in row order, and the rows of one slot are adjacent and ascend.
//!
//! Slots. A slot holds a KV region per attention layer, a recurrent state and a conv ring per GDN
//! layer, the engram conv state, and the engram history: the raw ids of the last `n - 1`
//! positions. A fresh slot starts with the history `(eos, eos)` of the engram eos id and zero
//! states. A slot steps only at its next position: the recurrent and engram states have no
//! position axis, so a rewind needs a blob (`restoreSlot`). A step that starts a slot anywhere
//! else returns `error.PositionNotNext`.
//!
//! Blobs. `evictSlot` and `restoreSlot` move the whole state of a slot at `n_rows` positions to
//! and from a host blob. The blob walks the layers in model order: the K rows, then the V rows of
//! an attention layer, the recurrent state, then the conv ring of a GDN layer, and the engram conv
//! state after the slabs of the engram layer. The engram history comes last. So a restore rolls
//! back every state of the slot together. With the indexer on, the group keys below `n_rows / G`
//! and the open group follow the V rows of each attention layer.
//!
//! Context. The dense attention equals the sparse attention of the definition up to
//! `gated_attention.denseMaxPositions` positions. A window past that bound turns the indexer on.
//! A slot then keeps, for each attention layer, the key of each complete group (`group_keys`)
//! and the index keys of its open group (`open_groups`). The count of the slot, `next_pos`, gives
//! the closed groups `c / G` and the open entries `c % G`, so the stores carry no count. A step
//! of an attention layer runs in this order:
//!
//!   1. The projections, with the index key of every row and the index query of each sparse row.
//!   2. The appends: in row order, each index key joins the open group of its slot. An entry
//!      that fills the group writes the group key through `indexer.groupKey` and empties it.
//!   3. The KV commit.
//!   4. The attention. A row at count c at or under the bound runs the dense kernels over
//!      `[0, c)`. A sparse row scores the complete groups, selects its list, gathers its K and V
//!      rows in list order, and runs the same dense kernels over `selLen` rows.
//!
//! So every append of a step runs before any score of the step, and a row reads only the group
//! keys of the groups that its count closed. A group key is written once, when its group closes.
//! The kernel geometry is a function of `t_len` alone, so a sparse row keeps its bits at every
//! batch, chunk, slot, and thread count. With the indexer off the stores exist, so the plan stays
//! linear in the window, but no step writes or reads them.
//!
//! MoE. The selected (row, rank) pairs of a step sort by expert (`moe.ExpertGroups`). Each used
//! expert runs its three matrices once over the gathered rows, and the down rows scatter back by
//! pair. The expert sum adds the down rows of a row in rank order. Gather and scatter copy, so
//! each row keeps its solo bits.
//!
//! Probe. The forward takes a probe type at comptime (`../probe.zig`), with the checkpoints of
//! `checkpoint.zig`. `stepBatch` takes `NoProbe`, so the product step holds no probe code.
//!
//! Comptime. The KV element type and the probe type select the code of a step at build time.
//!
//! Profile. A trace build times the ops that have a line of the qwen profile with the same meaning:
//! the projections, the GDN step, the attention, the gate, the expert and shared-expert linears,
//! the SwiGLU, the output mix, and the head. The engram, the unit prologues and epilogues, and the
//! router stay outside every bracket. With the indexer on, four more ops have a line: the index
//! projections, the appends, the scores of the sparse rows, and their selection with its gather.
//! They stay outside the attention bracket, so the attention line keeps its meaning.

const std = @import("std");
const builtin = @import("builtin");
const span = @import("../../core/span.zig");
const Tensor = @import("../../core/tensor.zig").Tensor;
const dtype = @import("../../core/dtype.zig");
const limits = @import("../../core/limits.zig");
const kv_budget = @import("../../core/kv_budget.zig");
const attn_cpu = @import("../../core/attn_cpu.zig");
const loader = @import("../../io/gguf/loader.zig");
const widen = @import("../../io/gguf/widen.zig");
const KvCache = @import("../kv_cache.zig").KvCache;
const kv_cost = @import("../kv_cost.zig");
const thread_policy = @import("../thread_policy.zig");
const Pool = @import("../pool.zig").Pool;
const parallel = @import("../parallel.zig");
const step_row = @import("../step_row.zig");
const linear_dispatch = @import("../linear_dispatch.zig");
const probe_mod = @import("../probe.zig");
const naive = @import("../../ops/naive.zig");
const engram = @import("../../ops/engram.zig");
const gated_attention = @import("../../ops/gated_attention.zig");
const gated_residual = @import("../../ops/gated_residual.zig");
const gdn = @import("../../ops/gdn.zig");
const indexer = @import("../../ops/indexer.zig");
const moe = @import("../../ops/moe.zig");
const card_qwen4 = @import("../../io/gguf/card/qwen4.zig");
const weights_mod = @import("weights.zig");
const file_map = @import("../../os/file_map.zig");

const ops = @import("../cpu_ops.zig").ops;

const Allocator = std.mem.Allocator;
const StepRow = step_row.StepRow;
const Role = weights_mod.Role;
const Weights = weights_mod.Weights;
const assert = std.debug.assert;

const log = std.log.scoped(.runner);

// -- types ------------------------------------------------------------------

/// The two units of a layer, which own one stream mix each.
const Unit = enum { attn, ffn };

/// The widths of one row of each buffer.
const Widths = struct {
    d: u32,
    streams: u32,
    rank: u32,
    /// The state of a row: `streams * d`.
    state: u32,
    /// The GDN projections and readout.
    qkv_gate: u32,
    beta_alpha: u32,
    value: u32,
    /// The attention projections.
    q_gate: u32,
    q: u32,
    kv: u32,
    experts: u32,
    used: u32,
    ffn: u32,
    shared_ffn: u32,
    /// The engram: the n-gram size, the heads, the entry width, and the entries of a row.
    ngram: u32,
    heads: u32,
    entry: u32,
    entries: u32,
    /// The engram conv state of a slot: `(conv_kernel - 1) * dilation` inputs of `state` values.
    engram_conv: u32,

    fn of(card: *const loader.ModelCard, gd: gdn.Dims, ad: gated_attention.Dims) Widths {
        const q = card.qwen4.?;
        const m = card.moe.?;
        const e = q.engram;
        const d = card.embedding_length;
        const state = q.streams * d;
        return .{
            .d = d,
            .streams = q.streams,
            .rank = q.mix_rank,
            .state = state,
            .qkv_gate = @intCast(gd.convDim() + gd.valueDim()),
            .beta_alpha = @intCast(2 * gd.n_v_heads),
            .value = @intCast(gd.valueDim()),
            .q_gate = @intCast(2 * ad.qDim()),
            .q = @intCast(ad.qDim()),
            .kv = @intCast(ad.kvDim()),
            .experts = m.experts,
            .used = m.experts_used,
            .ffn = m.expert_ffn,
            .shared_ffn = m.shared_ffn,
            .ngram = e.ngram_size,
            .heads = e.heads(),
            .entry = e.entry_width,
            .entries = e.heads() * e.entry_width,
            .engram_conv = (e.conv_kernel - 1) * e.convDilation() * state,
        };
    }
};

/// The page ranges of the table rows that one step reads. A step adds every row, then issues one
/// prefault before its first read, so the reads of cold pages wait together.
pub const RowPrefault = struct {
    ranges: []file_map.Range,
    count: u32 = 0,
    /// The prefaults that the OS refused. A refusal costs only speed, so the step goes on.
    refused: u64 = 0,
    /// True: every prefault takes the refusal path, so a test can compare the steps with and
    /// without the prefault.
    refuse_all: if (builtin.is_test) bool else void = if (builtin.is_test) false else {},

    pub fn init(allocator: Allocator, ranges_max: usize) Allocator.Error!RowPrefault {
        assert(ranges_max >= 1);
        return .{ .ranges = try allocator.alloc(file_map.Range, ranges_max) };
    }

    pub fn deinit(self: *RowPrefault, allocator: Allocator) void {
        allocator.free(self.ranges);
    }

    /// Add the pages of row `index` of `table`, a table of `width` values a row.
    pub fn addRow(self: *RowPrefault, table: Tensor, index: u64, width: u64) void {
        assert(self.count < self.ranges.len);

        const bytes = engram.entryRange(table.data, table.dtype, width, index);
        self.ranges[self.count] = file_map.pageRange(bytes, std.heap.pageSize());
        self.count += 1;
    }

    /// Ask the OS for the pages of every added row, and empty the list.
    pub fn issue(self: *RowPrefault) void {
        defer self.count = 0;
        self.send(self.ranges[0..self.count]) catch |err| {
            if (self.refused == 0) {
                log.debug("the OS refused the prefault of the table pages ({t}). The lookups " ++
                    "read the cold pages one after another", .{err});
            }
            self.refused += 1;
        };
    }

    fn send(self: *const RowPrefault, ranges: []const file_map.Range) file_map.PrefaultError!void {
        if (builtin.is_test) {
            if (self.refuse_all) return error.PrefaultRefused;
        }

        return file_map.prefaultRanges(ranges, std.heap.pageSize());
    }
};

/// The scratch of a step. Row i of a step owns the i-th stripe of each buffer.
const Scratch = struct {
    h: []f32,
    hn: []f32,
    proj: []f32,
    r: []f32,
    g: []f32,
    u: []f32,
    w: []f32,
    unit_out: []f32,
    gdn_proj: []f32,
    beta_alpha: []f32,
    o_value: []f32,
    q_gate: []f32,
    k: []f32,
    v: []f32,
    q: []f32,
    gate: []f32,
    o: []f32,
    attn_parts: []f32,
    router: []f32,
    probs: []f32,
    ids: []u32,
    route_weights: []f32,
    downs: []f32,
    gather_in: []f32,
    gather_gate: []f32,
    gather_up: []f32,
    gather_down: []f32,
    offsets: []u32,
    order: []u32,
    shared_gate: []f32,
    shared_up: []f32,
    shared_down: []f32,
    ngram_ids: []u32,
    entry_indexes: []u64,
    entries: []f32,
    engram_key: []f32,
    engram_key_normed: []f32,
    engram_value: []f32,
    engram_query: []f32,
    engram_gated: []f32,
    engram_normed: []f32,

    fn init(arena: Allocator, w: Widths, n_heads: u32, head_dim: u32, rows: u32) !Scratch {
        const n: usize = rows;
        return .{
            .h = try arena.alloc(f32, n * w.state),
            .hn = try arena.alloc(f32, n * w.state),
            .proj = try arena.alloc(f32, n * (w.rank + w.streams)),
            .r = try arena.alloc(f32, n * w.rank),
            .g = try arena.alloc(f32, n * w.state),
            .u = try arena.alloc(f32, n * w.d),
            .w = try arena.alloc(f32, n * w.streams),
            .unit_out = try arena.alloc(f32, n * w.d),
            .gdn_proj = try arena.alloc(f32, n * w.qkv_gate),
            .beta_alpha = try arena.alloc(f32, n * w.beta_alpha),
            .o_value = try arena.alloc(f32, n * w.value),
            .q_gate = try arena.alloc(f32, n * w.q_gate),
            .k = try arena.alloc(f32, n * w.kv),
            .v = try arena.alloc(f32, n * w.kv),
            .q = try arena.alloc(f32, n * w.q),
            .gate = try arena.alloc(f32, n * w.q),
            .o = try arena.alloc(f32, n * w.q),
            .attn_parts = try arena.alloc(f32, n * attn_cpu.partialLen(n_heads, head_dim)),
            .router = try arena.alloc(f32, n * w.experts),
            .probs = try arena.alloc(f32, n * w.experts),
            .ids = try arena.alloc(u32, n * w.used),
            .route_weights = try arena.alloc(f32, n * w.used),
            .downs = try arena.alloc(f32, n * w.used * w.d),
            // A row selects an expert at most once, so an expert gathers at most one pair a row.
            .gather_in = try arena.alloc(f32, n * w.d),
            .gather_gate = try arena.alloc(f32, n * w.ffn),
            .gather_up = try arena.alloc(f32, n * w.ffn),
            .gather_down = try arena.alloc(f32, n * w.d),
            .offsets = try arena.alloc(u32, w.experts + 1),
            .order = try arena.alloc(u32, n * w.used),
            .shared_gate = try arena.alloc(f32, n * w.shared_ffn),
            .shared_up = try arena.alloc(f32, n * w.shared_ffn),
            .shared_down = try arena.alloc(f32, n * w.d),
            .ngram_ids = try arena.alloc(u32, n * w.ngram),
            .entry_indexes = try arena.alloc(u64, n * w.heads),
            .entries = try arena.alloc(f32, n * w.entries),
            .engram_key = try arena.alloc(f32, n * w.state),
            .engram_key_normed = try arena.alloc(f32, n * w.state),
            .engram_value = try arena.alloc(f32, n * w.d),
            .engram_query = try arena.alloc(f32, n * w.state),
            .engram_gated = try arena.alloc(f32, n * w.state),
            .engram_normed = try arena.alloc(f32, n * w.state),
        };
    }
};

/// The scratch of the indexer for a step. Row i of a step owns the i-th stripe of `keys`, and
/// sparse row j owns the j-th stripe of `inputs`, `raw`, and `queries`. A gather lane owns one
/// stripe of each lane buffer, and a lane selects and gathers one sparse row at a time. A runner
/// with the indexer off holds empty slices.
const IndexScratch = struct {
    /// The index key of each row of the step.
    keys: []f32,
    /// The layer input, the `indexer.q_proj` output, and the index query of each sparse row.
    inputs: []f32,
    raw: []f32,
    queries: []f32,
    /// The G index keys of a group that closes.
    closing: []f32,
    /// The lane buffers: the score words, the radix bins, the selection list, and the gathered
    /// K and V rows. The gathered rows hold f32 room, and an f16 KV takes the first half.
    words: []u32,
    hist: [][indexer.digit_bins]u32,
    list: []u32,
    gather_k: []f32,
    gather_v: []f32,
    lanes: u32,

    const empty: IndexScratch = .{
        .keys = &.{},
        .inputs = &.{},
        .raw = &.{},
        .queries = &.{},
        .closing = &.{},
        .words = &.{},
        .hist = &.{},
        .list = &.{},
        .gather_k = &.{},
        .gather_v = &.{},
        .lanes = 0,
    };

    fn init(
        arena: Allocator,
        shape: indexer.Shape,
        d: u32,
        kv: u32,
        window: u32,
        rows: u32,
        lanes: u32,
    ) !IndexScratch {
        assert(lanes >= 1);
        assert(lanes <= rows);
        const n: usize = rows;
        const m: usize = lanes;
        const query = shape.queryLen();
        const gathered = m * shape.denseMax() * kv;
        return .{
            .keys = try arena.alloc(f32, n * shape.key_width),
            .inputs = try arena.alloc(f32, n * d),
            .raw = try arena.alloc(f32, n * query),
            .queries = try arena.alloc(f32, n * query),
            .closing = try arena.alloc(f32, @as(usize, shape.group) * shape.key_width),
            .words = try arena.alloc(u32, m * shape.candidates(window)),
            .hist = try arena.alloc([indexer.digit_bins]u32, m),
            .list = try arena.alloc(u32, m * shape.listMax()),
            .gather_k = try arena.alloc(f32, gathered),
            .gather_v = try arena.alloc(f32, gathered),
            .lanes = lanes,
        };
    }
};

/// The forward-pass state of a Qwen4 file over `n_slots` slots.
pub const Qwen4Runner = struct {
    const Self = @This();

    card: loader.ModelCard,
    params: loader.Qwen4Params,
    /// The caller owns the pool, which must outlive the runner.
    pool: *Pool,
    policy: thread_policy.Policy,
    weights: Weights,
    widths: Widths,
    gdn_dims: gdn.Dims,
    attn_dims: gated_attention.Dims,
    /// The engram hash of the header. The engram layer, or null for a card without one.
    hash: engram.Hash,
    engram_layer: ?u32,
    /// The RoPE base angles of the attention layers, `rope_dim / 2` values.
    thetas: []f32,

    /// The element type of every KV row. One process holds one dtype.
    kv_dtype: dtype.KvDtype,
    n_slots: u32,
    /// The most rows of one `stepBatch`, the row capacity of the scratch.
    max_rows: u32,
    /// The most prompt rows of one prefill chunk.
    prefill_batch_max: u32,
    max_seq: u32,
    /// The KV region of each attention layer and the slab of each GDN layer, by layer.
    kv_index: []?u32,
    gdn_index: []?u32,
    n_gdn: u32,
    /// One KV cache per slot over the attention layers.
    kv: []KvCache,
    /// The recurrent states and conv rings, at `(slot * n_gdn + index) * len`.
    gdn_state: []f32,
    gdn_conv: []f32,
    /// The engram conv state of each slot, and the engram history of each slot.
    engram_conv: []f32,
    engram_history: []u32,
    /// The position that the next step of each slot must start at.
    next_pos: []u32,
    /// The indexer sizes of the card. The indexer is on when the window passes the dense bound.
    index_shape: indexer.Shape,
    index_on: bool,
    /// The group keys of each slot and attention layer, at `(slot * n_attn + index) * len`. A
    /// region holds `groupKeysLen` values, and group g starts at `g * key_width`.
    group_keys: []f32,
    /// The open group of each slot and attention layer: `G - 1` index keys.
    open_groups: []f32,
    n_attn: u32,
    /// True: every row takes the sparse path, so a test can compare the gather of a full list
    /// with the dense kernels.
    force_sparse: if (builtin.is_test) bool else void = if (builtin.is_test) false else {},

    scratch: Scratch,
    index_scratch: IndexScratch,
    /// The table entries of the rows of a step, `rows * heads` ranges.
    prefault: RowPrefault,
    /// The compact logits rows, one for each slot.
    logits: []f32,

    /// A reused slot inherits the states of the previous conversation unless it is reset.
    pub const has_recurrent_state: bool = true;

    pub const Error = step_row.Error || weights_mod.Error ||
        error{ PositionNotNext, ContextPastDenseBound, EngramHashInvalid };

    pub const BlobError = error{};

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
        /// The runner holds no draft state, and the planner gives no draft row for the family.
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
        const q = c.qwen4.?;

        // A window past the dense bound needs the indexer, so its sizes must fit the limits.
        const index_shape: indexer.Shape = .{
            .heads = q.indexer.heads,
            .key_width = q.indexer.key_width,
            .budget = q.indexer.budget,
            .group = q.indexer.group,
        };
        const bound = gated_attention.denseMaxPositions(q.indexer.budget, q.indexer.group);
        const index_on = kv_plan.window > bound;
        if (index_on and !indexerFits(index_shape)) {
            refuseContext(q.indexer, bound, kv_plan.window);
            return error.ContextPastDenseBound;
        }

        // Widen the half tensors on a copy of the table, then bind the weights.
        const refs = try arena.dupe(loader.TensorRef, loaded.tensors);
        try widenOutsideEngramTable(arena, refs);
        const weights = try weights_mod.bind(arena, &c, refs);

        const g = c.gdn.?;
        const gd: gdn.Dims = .{
            .n_k_heads = g.group_count,
            .n_v_heads = g.time_step_rank,
            .head_dim = g.state_size,
            .conv_kernel = g.conv_kernel,
            .output_gate = card_qwen4.gdn_output_gate,
        };
        const ad: gated_attention.Dims = .{
            .n_heads = c.n_heads,
            .n_kv_heads = c.n_kv_heads,
            .head_dim = c.head_dim,
            .rope_dim = c.rope_dim_count,
        };
        const widths: Widths = .of(&c, gd, ad);
        const engram_layer = try engramLayer(q.engram);
        const hash = try engramHash(arena, &c, weights.engram_table);

        // Number the attention layers and the GDN layers.
        const kv_index = try arena.alloc(?u32, c.n_layers);
        const gdn_index = try arena.alloc(?u32, c.n_layers);
        var n_attn: u32 = 0;
        var n_gdn: u32 = 0;
        for (kv_index, gdn_index, 0..) |*ki, *gi, layer| {
            ki.* = null;
            gi.* = null;
            if (q.isAttention(@intCast(layer))) {
                ki.* = n_attn;
                n_attn += 1;
            } else {
                gi.* = n_gdn;
                n_gdn += 1;
            }
        }

        const rows_cap: u32 = @max(n_slots, options.max_rows);
        assert(rows_cap <= limits.step_rows_max);
        const max_seq = kv_plan.window;
        const kv = try arena.alloc(KvCache, if (n_attn > 0) n_slots else 0);
        for (kv) |*cache| {
            cache.* = try .init(arena, n_attn, c.n_kv_heads, c.head_dim, max_seq, options.kv_dtype);
        }

        const thetas = try arena.alloc(f32, c.rope_dim_count / 2);
        naive.fillRopeThetas(thetas, c.rope_freq_base);

        // A gather lane holds the rows of one sparse row, so the lanes follow the threads.
        const keys_len = groupKeysLen(index_shape, max_seq);
        const open_len = openGroupLen(index_shape);
        const slot_layers = @as(usize, n_slots) * n_attn;
        const index_scratch: IndexScratch = if (index_on) try .init(
            arena,
            index_shape,
            c.embedding_length,
            widths.kv,
            max_seq,
            rows_cap,
            @min(rows_cap, options.pool.threads()),
        ) else .empty;
        const runner: Self = .{
            .card = c,
            .params = q,
            .pool = options.pool,
            .policy = options.policy,
            .weights = weights,
            .widths = widths,
            .gdn_dims = gd,
            .attn_dims = ad,
            .hash = hash,
            .engram_layer = engram_layer,
            .thetas = thetas,
            .kv_dtype = options.kv_dtype,
            .n_slots = n_slots,
            .max_rows = rows_cap,
            .prefill_batch_max = @min(rows_cap, limits.max_prefill_chunk),
            .max_seq = max_seq,
            .kv_index = kv_index,
            .gdn_index = gdn_index,
            .n_gdn = n_gdn,
            .kv = kv,
            .gdn_state = try zeroed(arena, @as(usize, n_slots) * n_gdn * gd.stateLen()),
            .gdn_conv = try zeroed(arena, @as(usize, n_slots) * n_gdn * gd.convStateLen()),
            .engram_conv = try zeroed(arena, n_slots * engramConvLen(widths, engram_layer)),
            .engram_history = try arena.alloc(u32, @as(usize, n_slots) * (widths.ngram - 1)),
            .next_pos = try arena.alloc(u32, n_slots),
            .index_shape = index_shape,
            .index_on = index_on,
            // A row reads only the group keys that its count closed, so the store needs no
            // zero fill. The open groups take one so that a blob holds no stale bytes.
            .group_keys = try arena.alloc(f32, slot_layers * keys_len),
            .open_groups = try zeroed(arena, slot_layers * open_len),
            .n_attn = n_attn,
            .scratch = try .init(arena, widths, c.n_heads, c.head_dim, rows_cap),
            .index_scratch = index_scratch,
            .prefault = try .init(arena, @as(usize, rows_cap) * widths.heads),
            .logits = try arena.alloc(f32, @as(usize, n_slots) * c.vocab_size),
        };
        @memset(runner.engram_history, hash.eos_id);
        @memset(runner.next_pos, 0);

        // The planner sizes every slot from the cost vector of the card.
        const cost = kv_cost.costVector(c, options.kv_dtype).total();
        const per_slot = cost.kv_bytes_per_token * max_seq + cost.fixed_state_bytes_per_slot;
        assert(runner.kvBytes() == per_slot * n_slots);
        const sparse = if (index_on) "on" else "off";
        log.info(
            "qwen4 runner: {d} layers ({d} attention, {d} GDN), {d} streams, {d} slots, " ++
                "{d} rows, window {d}, sparse attention {s}",
            .{ c.n_layers, n_attn, n_gdn, q.streams, n_slots, rows_cap, max_seq, sparse },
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

    /// The bytes of the slot state of every slot: the KV regions, the GDN slabs, the engram
    /// states, and the indexer stores. The KV plan counts the slabs, the engram states, and the
    /// open groups as fixed bytes of a slot.
    pub fn kvBytes(self: *const Self) u64 {
        var total: u64 = std.mem.sliceAsBytes(self.gdn_state).len +
            std.mem.sliceAsBytes(self.gdn_conv).len +
            std.mem.sliceAsBytes(self.engram_conv).len +
            std.mem.sliceAsBytes(self.engram_history).len;
        for (self.kv) |*cache| {
            total += cache.sizeBytes();
        }

        total += std.mem.sliceAsBytes(self.group_keys).len;
        total += std.mem.sliceAsBytes(self.open_groups).len;
        return total;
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

    /// Zero the recurrent and engram states of a slot, and refill its history with the eos id,
    /// for a fresh conversation. The KV and the indexer stores need no scrub, because a row reads
    /// only positions and groups that its sequence wrote.
    pub fn resetSlotState(self: *Self, slot: u32) error{}!void {
        assert(slot < self.n_slots);

        @memset(self.slotGdn(self.gdn_state, slot), 0);
        @memset(self.slotGdn(self.gdn_conv, slot), 0);
        @memset(self.slotEngramConv(slot), 0);
        @memset(self.slotHistory(slot), self.hash.eos_id);
        self.next_pos[slot] = 0;
    }

    /// Copy the state of a slot for a session fork: the KV rows and the group keys below `pos`, the
    /// open group, and every whole state. A clone at a position other than the next one of the
    /// source returns `error.PositionNotNext`.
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

        if (self.kv.len > 0) {
            self.kv[target].copyFrom(&self.kv[source], pos);
        }

        if (self.index_on) {
            const keys_len = self.index_shape.candidates(pos) * self.index_shape.key_width;
            for (0..self.n_attn) |index| {
                const at: u32 = @intCast(index);
                const src_keys = self.groupKeys(source, at)[0..keys_len];
                @memcpy(self.groupKeys(target, at)[0..keys_len], src_keys);
                @memcpy(self.openGroup(target, at), self.openGroup(source, at));
            }
        }

        @memcpy(self.slotGdn(self.gdn_state, target), self.slotGdn(self.gdn_state, source));
        @memcpy(self.slotGdn(self.gdn_conv, target), self.slotGdn(self.gdn_conv, source));
        @memcpy(self.slotEngramConv(target), self.slotEngramConv(source));
        @memcpy(self.slotHistory(target), self.slotHistory(source));
    }

    /// The bytes of the blob of one slot at `n_rows` positions. The header states the walk.
    pub fn evictSlotBytesFor(self: *const Self, n_rows: u32) u64 {
        const row_bytes: u64 = self.kv_dtype.rowBytes(self.widths.kv);
        const slab_bytes: u64 = (self.gdn_dims.stateLen() + self.gdn_dims.convStateLen()) * 4;
        var total: u64 = 0;
        for (self.kv_index) |index| {
            total += if (index != null) 2 * @as(u64, n_rows) * row_bytes else slab_bytes;
        }

        if (self.index_on) {
            const keys: u64 = self.index_shape.candidates(n_rows) * self.index_shape.key_width;
            const open: u64 = openGroupLen(self.index_shape);
            total += self.n_attn * (keys + open) * @sizeOf(f32);
        }

        total += engramConvLen(self.widths, self.engram_layer) * @sizeOf(f32);
        total += (self.widths.ngram - 1) * @sizeOf(u32);
        return total;
    }

    /// Copy the state of `slot` at its first `n_rows` positions into `out`.
    pub fn evictSlot(self: *Self, slot: u32, n_rows: u32, out: []u8) BlobError!void {
        assert(slot < self.n_slots);
        assert(n_rows >= 1);
        assert(n_rows <= self.max_seq);
        assert(out.len == self.evictSlotBytesFor(n_rows));

        var regions: [region_max][]u8 = undefined;
        var off: usize = 0;
        for (self.slotRegions(&regions, slot, n_rows)) |bytes| {
            @memcpy(out[off..][0..bytes.len], bytes);
            off += bytes.len;
        }

        assert(off == out.len);
    }

    /// Restore a blob of `n_rows` positions that `evictSlot` wrote into `slot`. The slot then
    /// steps at position `n_rows`.
    pub fn restoreSlot(self: *Self, slot: u32, n_rows: u32, blob: []const u8) BlobError!void {
        assert(slot < self.n_slots);
        assert(n_rows >= 1);
        assert(n_rows <= self.max_seq);
        assert(blob.len == self.evictSlotBytesFor(n_rows));

        var regions: [region_max][]u8 = undefined;
        var off: usize = 0;
        for (self.slotRegions(&regions, slot, n_rows)) |bytes| {
            @memcpy(bytes, blob[off..][0..bytes.len]);
            off += bytes.len;
        }

        assert(off == blob.len);
        self.next_pos[slot] = n_rows;
    }

    /// The most regions of one blob: two per layer, two more per attention layer for the
    /// indexer, the engram conv state, and the history.
    const region_max = 4 * limits.max_layers + 2;

    /// The regions of the blob of `slot`, in the walk order of the header.
    fn slotRegions(self: *Self, out: *[region_max][]u8, slot: u32, n_rows: u32) []const []u8 {
        var n: usize = 0;
        for (self.kv_index, self.gdn_index, 0..) |ki, gi, layer| {
            if (ki) |index| {
                const cache = &self.kv[slot];
                out[n] = cache.kRowsBytesMut(index, n_rows);
                out[n + 1] = cache.vRowsBytesMut(index, n_rows);
                if (self.index_on) {
                    const len = self.index_shape.candidates(n_rows) * self.index_shape.key_width;
                    out[n + 2] = std.mem.sliceAsBytes(self.groupKeys(slot, index)[0..len]);
                    out[n + 3] = std.mem.sliceAsBytes(self.openGroup(slot, index));
                    n += 2;
                }
            } else {
                out[n] = std.mem.sliceAsBytes(self.gdnSlab(self.gdn_state, slot, gi.?));
                out[n + 1] = std.mem.sliceAsBytes(self.gdnSlab(self.gdn_conv, slot, gi.?));
            }

            n += 2;
            if (self.engram_layer == @as(u32, @intCast(layer))) {
                out[n] = std.mem.sliceAsBytes(self.slotEngramConv(slot));
                n += 1;
            }
        }

        out[n] = std.mem.sliceAsBytes(self.slotHistory(slot));
        n += 1;
        assert(n <= region_max);
        return out[0..n];
    }

    // -- forward ------------------------------------------------------------

    fn forward(self: *Self, comptime E: type, probe: anytype, rows: []const StepRow) void {
        self.embedRows(probe, rows);
        var layer: u32 = 0;
        while (layer < self.card.n_layers) : (layer += 1) {
            if (self.engram_layer == layer) {
                self.engramRows(probe, rows, layer);
            }

            const n = rows.len;
            self.prologue(.attn, layer, 0, n);
            noteRows(probe, .attn_mix, layer, rows, self.scratch.u, self.widths.d);
            if (self.kv_index[layer] != null) {
                self.attentionUnit(E, probe, rows, layer);
            } else {
                self.gdnUnit(rows, layer);
            }

            noteRows(probe, .attn_output, layer, rows, self.scratch.unit_out, self.widths.d);
            self.writeBackRows(n);
            const mixer: Checkpoint = if (self.kv_index[layer] != null)
                .attn_residual
            else
                .mixer_residual;
            noteRows(probe, mixer, layer, rows, self.scratch.h, self.widths.state);

            self.prologue(.ffn, layer, 0, n);
            noteRows(probe, .ffn_mix, layer, rows, self.scratch.u, self.widths.d);
            self.moeUnit(probe, rows, layer);
            self.writeBackRows(n);
            noteRows(probe, .ffn_residual, layer, rows, self.scratch.h, self.widths.state);
        }

        self.head(probe, rows);
    }

    /// The embedding of each row into every residual stream.
    fn embedRows(self: *Self, probe: anytype, rows: []const StepRow) void {
        const s = &self.scratch;
        const w = self.widths;
        const sp = span.begin(.ofOps(.initOne(.embed)));
        defer sp.end();

        for (rows, 0..) |r, i| {
            const x = s.u[i * w.d ..][0..w.d];
            ops.embedLookup(self.weights.embed.*, r.token, w.d, x);
            note(probe, .embed, null, r, 0, x);
            const h = s.h[i * w.state ..][0..w.state];
            for (0..w.streams) |stream| {
                @memcpy(h[stream * w.d ..][0..w.d], x);
            }
        }
    }

    /// The engram of the rows: the n-gram ids and the table entries in row order, the key, the
    /// value, the gate, the conv in row order, and the add to every stream.
    fn engramRows(self: *Self, probe: anytype, rows: []const StepRow, layer: u32) void {
        const s = &self.scratch;
        const w = self.widths;
        const n = rows.len;
        const table = self.weights.engram_table.?;

        // The history steps once per row, so the rows of a slot read it in position order.
        for (rows, 0..) |r, i| {
            const ids = s.ngram_ids[i * w.ngram ..][0..w.ngram];
            const indexes = s.entry_indexes[i * w.heads ..][0..w.heads];
            const history = self.slotHistory(r.slot);
            engram.ngramIds(self.hash, history, r.token, ids);
            engram.entryIndexes(self.hash, ids, indexes);
            engram.advanceHistory(history, r.token);
            for (indexes) |index| {
                self.prefault.addRow(table, index, w.entry);
            }
        }

        self.prefault.issue();
        for (0..n) |i| {
            const indexes = s.entry_indexes[i * w.heads ..][0..w.heads];
            for (indexes, 0..) |index, k| {
                // The table holds every index of the hash, so the read stays inside the map.
                assert(index < table.shape[1]);
                const dst = s.entries[i * w.entries + k * w.entry ..][0..w.entry];
                ops.embedLookup(table, @intCast(index), w.entry, dst);
            }
        }

        const entries = s.entries[0 .. n * w.entries];
        self.linear(self.weights.matrix(layer, .ple_key), entries, s.engram_key, n);
        self.linear(self.weights.matrix(layer, .ple_value), entries, s.engram_value, n);
        const norm_key = self.weights.vector(layer, .ple_norm_key);
        const norm_query = self.weights.vector(layer, .ple_norm_query);
        const norm_conv = self.weights.vector(layer, .ple_norm_conv);
        for (0..n) |i| {
            const at = i * w.state;
            const key_normed = s.engram_key_normed[at..][0..w.state];
            const query = s.engram_query[at..][0..w.state];
            const gated = s.engram_gated[at..][0..w.state];
            self.normStreams(s.engram_key[at..][0..w.state], norm_key, key_normed);
            self.normStreams(s.h[at..][0..w.state], norm_query, query);
            engram.gatedValues(key_normed, query, s.engram_value[i * w.d ..][0..w.d], gated);
            self.normStreams(gated, norm_conv, s.engram_normed[at..][0..w.state]);
        }

        const conv_w = self.weights.vector(layer, .ple_conv1d);
        const dilation = self.params.engram.convDilation();
        for (rows, 0..) |r, i| {
            const at = i * w.state;
            const gated = s.engram_gated[at..][0..w.state];
            const normed = s.engram_normed[at..][0..w.state];
            engram.addShortConv(conv_w, dilation, self.slotEngramConv(r.slot), normed, gated);
            ops.residualAdd(gated, s.h[at..][0..w.state]);
            note(probe, .engram, layer, r, 0, gated);
        }
    }

    /// The prologue of a unit over the rows `lo..hi`: the norm of each stream, the down and inject
    /// projection, the rank mix, the up projection, the stream mix into `u`, and the inject
    /// weights into `w`.
    fn prologue(self: *Self, unit: Unit, layer: u32, lo: usize, hi: usize) void {
        const roles: [3]Role = switch (unit) {
            .attn => .{ .hc_attn_norm, .hc_attn_down_inject, .hc_attn_up },
            .ffn => .{ .hc_ffn_norm, .hc_ffn_down_inject, .hc_ffn_up },
        };
        const wt = &self.weights;
        self.mixRows(
            wt.vector(layer, roles[0]),
            wt.matrix(layer, roles[1]),
            wt.matrix(layer, roles[2]),
            true,
            lo,
            hi,
        );
    }

    /// Steps 1 to 5 of the stream mix over the rows `lo..hi`, and step 6 when `inject` is true.
    fn mixRows(
        self: *Self,
        norm: []const f32,
        down: Tensor,
        up: Tensor,
        inject: bool,
        lo: usize,
        hi: usize,
    ) void {
        const s = &self.scratch;
        const w = self.widths;
        const n = hi - lo;
        assert(n >= 1);
        const down_width: usize = w.rank + if (inject) w.streams else 0;
        assert(down.shape[1] == down_width);
        assert(up.shape[0] == w.rank);

        for (lo..hi) |i| {
            const at = i * w.state;
            self.normStreams(s.h[at..][0..w.state], norm, s.hn[at..][0..w.state]);
        }

        const hn = s.hn[lo * w.state .. hi * w.state];
        const proj = s.proj[lo * down_width .. hi * down_width];
        self.linear(down, hn, proj, n);
        for (lo..hi) |i| {
            const p = s.proj[i * down_width ..][0..down_width];
            const r = s.r[i * w.rank ..][0..w.rank];
            if (inject) {
                const parts = gated_residual.splitDownInject(p, w.rank, w.streams);
                gated_residual.mixRank(parts.down, w.streams, r);
                gated_residual.injectWeights(parts.inject, s.w[i * w.streams ..][0..w.streams]);
            } else {
                gated_residual.mixRank(p, w.streams, r);
            }
        }

        self.linear(up, s.r[lo * w.rank .. hi * w.rank], s.g[lo * w.state .. hi * w.state], n);
        for (lo..hi) |i| {
            const at = i * w.state;
            const u = s.u[i * w.d ..][0..w.d];
            gated_residual.mixStreams(s.g[at..][0..w.state], s.hn[at..][0..w.state], u);
        }
    }

    /// The epilogue of a unit: the unit output into every stream of each row.
    fn writeBackRows(self: *Self, n: usize) void {
        const s = &self.scratch;
        const w = self.widths;
        for (0..n) |i| {
            gated_residual.writeBack(
                s.unit_out[i * w.d ..][0..w.d],
                s.w[i * w.streams ..][0..w.streams],
                s.h[i * w.state ..][0..w.state],
            );
        }
    }

    /// The GDN token mixer of the rows: the fused projections, the step of each row against the
    /// states of its slot, and the output projection into `unit_out`.
    fn gdnUnit(self: *Self, rows: []const StepRow, layer: u32) void {
        const s = &self.scratch;
        const w = self.widths;
        const n = rows.len;
        const gd = self.gdn_dims;
        const index = self.gdn_index[layer].?;
        const wt = &self.weights;
        const u = s.u[0 .. n * w.d];
        const sp_proj = span.begin(.ofOps(.initOne(.gdn_proj)));
        self.linear(wt.matrix(layer, .attn_qkv_gate), u, s.gdn_proj, n);
        self.linear(wt.matrix(layer, .ssm_beta_alpha), u, s.beta_alpha, n);
        sp_proj.end();

        const sp = span.begin(.ofOps(.initOne(.gdn)));
        var rows_buf: [limits.step_rows_max]parallel.GdnRow = undefined;
        for (rows, rows_buf[0..n], 0..) |r, *dst, i| {
            const qg = gdn.splitQkvGate(gd, s.gdn_proj[i * w.qkv_gate ..][0..w.qkv_gate]);
            const ba = gdn.splitBetaAlpha(gd, s.beta_alpha[i * w.beta_alpha ..][0..w.beta_alpha]);
            dst.* = .{
                .qkv = qg.qkv,
                .z = qg.z,
                .a = ba.a,
                .b = ba.b,
                .state = self.gdnSlab(self.gdn_state, r.slot, index),
                .conv_state = self.gdnSlab(self.gdn_conv, r.slot, index),
                .o_out = s.o_value[i * w.value ..][0..w.value],
            };
        }

        parallel.gdnRows(ops, self.pool, self.policy, gd, rows_buf[0..n], .{
            .conv_w = wt.vector(layer, .ssm_conv1d),
            .ssm_a = wt.vector(layer, .ssm_a),
            .dt_bias = wt.vector(layer, .ssm_dt_bias),
            .ssm_norm = wt.vector(layer, .ssm_norm),
            .rms_eps = self.card.rms_norm_eps,
        });
        sp.end();

        const sp_out = span.begin(.ofOps(.initOne(.gdn_out)));
        self.linear(wt.matrix(layer, .ssm_out), s.o_value[0 .. n * w.value], s.unit_out, n);
        sp_out.end();
    }

    /// The gated attention of the rows: the projections, the prologue of each row, the appends of
    /// the index keys, the KV commit of every row, the attention, the output gate, and the output
    /// projection. The header states the order.
    fn attentionUnit(
        self: *Self,
        comptime E: type,
        probe: anytype,
        rows: []const StepRow,
        layer: u32,
    ) void {
        const s = &self.scratch;
        const w = self.widths;
        const n = rows.len;
        const ad = self.attn_dims;
        const index = self.kv_index[layer].?;
        const wt = &self.weights;
        const u = s.u[0 .. n * w.d];
        const sp_proj = span.begin(.ofOps(.initOne(.attn_proj)));
        self.linear(wt.matrix(layer, .attn_q), u, s.q_gate, n);
        self.linear(wt.matrix(layer, .attn_k), u, s.k, n);
        self.linear(wt.matrix(layer, .attn_v), u, s.v, n);
        sp_proj.end();

        var sparse_buf: [limits.step_rows_max]u32 = undefined;
        const sparse = self.sparseRows(rows, &sparse_buf);
        if (self.index_on) {
            const sp_index = span.begin(.ofOps(.initOne(.index_proj)));
            self.indexProjections(rows, sparse, layer);
            sp_index.end();
        }

        const q_norm = wt.vector(layer, .attn_q_norm);
        const k_norm = wt.vector(layer, .attn_k_norm);
        for (rows, 0..) |r, i| {
            gated_attention.prologue(
                ad,
                s.q_gate[i * w.q_gate ..][0..w.q_gate],
                s.k[i * w.kv ..][0..w.kv],
                q_norm,
                k_norm,
                self.card.rms_norm_eps,
                self.thetas,
                r.pos,
                s.q[i * w.q ..][0..w.q],
                s.gate[i * w.q ..][0..w.q],
            );
        }

        // Every append of the step runs before any score of the step.
        if (self.index_on) {
            const sp_keys = span.begin(.ofOps(.initOne(.index_key)));
            self.appendIndexKeys(rows, layer, index);
            sp_keys.end();
        }

        // Every row writes its K and V rows before any row attends.
        const sp_kv = span.begin(.ofOps(.initOne(.kv_commit)));
        for (rows, 0..) |r, i| {
            const cache = &self.kv[r.slot];
            store(E, cache.kDstAs(E, index, r.pos), s.k[i * w.kv ..][0..w.kv]);
            store(E, cache.vDstAs(E, index, r.pos), s.v[i * w.kv ..][0..w.kv]);
        }
        sp_kv.end();

        var rows_buf: [limits.step_rows_max]parallel.AttentionRow(E) = undefined;
        var n_dense: usize = 0;
        for (rows, 0..) |r, i| {
            if (self.isSparse(r.pos + 1)) continue;

            const cache = &self.kv[r.slot];
            rows_buf[n_dense] = .{
                .q = s.q[i * w.q ..][0..w.q],
                .k_cache = cache.kSliceAs(E, index, r.pos),
                .v_cache = cache.vSliceAs(E, index, r.pos),
                .t_len = r.pos + 1,
                .out = s.o[i * w.q ..][0..w.q],
            };
            n_dense += 1;
        }

        // The index spans of a sparse row stay outside the attention span.
        assert(n_dense + sparse.len == n);
        if (n_dense > 0) {
            const sp = span.begin(.ofOps(.initOne(.attention)));
            self.attendRows(E, rows_buf[0..n_dense]);
            sp.end();
        }
        if (sparse.len > 0) {
            self.attendSparse(E, probe, rows, sparse, layer, index);
        }

        const sp_gate = span.begin(.ofOps(.initOne(.attn_gate)));
        for (0..n) |i| {
            ops.sigmoidGate(s.gate[i * w.q ..][0..w.q], s.o[i * w.q ..][0..w.q]);
        }
        sp_gate.end();

        const sp_out = span.begin(.ofOps(.initOne(.o_proj)));
        self.linear(wt.matrix(layer, .attn_output), s.o[0 .. n * w.q], s.unit_out, n);
        sp_out.end();
    }

    /// The dense attention kernels over `rows`. A row gets the bits of its `t_len` alone.
    fn attendRows(self: *Self, comptime E: type, rows: []const parallel.AttentionRow(E)) void {
        const ad = self.attn_dims;
        parallel.attentionRowsTyped(
            E,
            ops,
            self.pool,
            self.policy,
            rows,
            ad.n_heads,
            ad.head_dim,
            ad.n_kv_heads,
            self.scratch.attn_parts,
        );
    }

    /// True when a row at count c takes the sparse path.
    fn isSparse(self: *const Self, c: u32) bool {
        assert(c >= 1);
        assert(c <= self.max_seq);
        if (!self.index_on) return false;
        if (builtin.is_test) {
            if (self.force_sparse) return true;
        }

        return !self.index_shape.isDense(c);
    }

    /// The step indexes of the sparse rows, in row order.
    fn sparseRows(self: *const Self, rows: []const StepRow, out: []u32) []const u32 {
        assert(out.len >= rows.len);
        var n: usize = 0;
        for (rows, 0..) |r, i| {
            if (self.isSparse(r.pos + 1)) {
                out[n] = @intCast(i);
                n += 1;
            }
        }

        if (!self.index_on) assert(n == 0);
        return out[0..n];
    }

    /// The index key of every row, and the `indexer.q_proj` output of each sparse row over its
    /// copied input row.
    fn indexProjections(
        self: *Self,
        rows: []const StepRow,
        sparse: []const u32,
        layer: u32,
    ) void {
        assert(self.index_on);
        assert(sparse.len <= rows.len);
        const ix = &self.index_scratch;
        const d = self.widths.d;
        const n = rows.len;
        const u = self.scratch.u[0 .. n * d];
        self.linear(self.weights.matrix(layer, .indexer_k_proj), u, ix.keys, n);
        if (sparse.len == 0) return;

        for (sparse, 0..) |i, j| {
            @memcpy(ix.inputs[j * d ..][0..d], u[i * d ..][0..d]);
        }
        const inputs = ix.inputs[0 .. sparse.len * d];
        self.linear(self.weights.matrix(layer, .indexer_q_proj), inputs, ix.raw, sparse.len);
    }

    /// The appends of the step in row order. The rows of one slot are adjacent and ascend, so a
    /// slot takes its index keys in position order.
    fn appendIndexKeys(self: *Self, rows: []const StepRow, layer: u32, index: u32) void {
        assert(self.index_on);
        const ix = &self.index_scratch;
        const shape = self.index_shape;
        const kw = shape.key_width;
        const group = shape.group;
        const k_norm = self.weights.vector(layer, .indexer_k_norm);
        for (rows, 0..) |r, i| {
            const key = ix.keys[i * kw ..][0..kw];
            const open = self.openGroup(r.slot, index);
            const at = r.pos % group;
            if (at + 1 < group) {
                @memcpy(open[at * kw ..][0..kw], key);
                continue;
            }

            // The key fills its group, so the group closes and its key is written one time.
            const g = r.pos / group;
            assert(open.len + kw == ix.closing.len);
            @memcpy(ix.closing[0..open.len], open);
            @memcpy(ix.closing[open.len..], key);
            const out = self.groupKeys(r.slot, index)[g * kw ..][0..kw];
            const eps = self.card.rms_norm_eps;
            indexer.groupKey(shape, ix.closing, k_norm, eps, self.thetas, g, out);
        }
    }

    /// The sparse rows in batches of the gather lanes. The pool scores each row of a batch, then
    /// selects and gathers each row, then the dense kernels run over the gathered rows.
    fn attendSparse(
        self: *Self,
        comptime E: type,
        probe: anytype,
        rows: []const StepRow,
        sparse: []const u32,
        layer: u32,
        index: u32,
    ) void {
        assert(self.index_on);
        assert(sparse.len >= 1);
        const ix = &self.index_scratch;
        const shape = self.index_shape;
        const s = &self.scratch;
        const w = self.widths;
        const Ctx = SelectRows(E);
        var rows_buf: [limits.step_rows_max]parallel.AttentionRow(E) = undefined;
        var first: usize = 0;
        while (first < sparse.len) : (first += ix.lanes) {
            const batch: u32 = @intCast(@min(ix.lanes, sparse.len - first));
            var flops: u64 = 0;
            for (sparse[first..][0..batch]) |i| {
                flops += 2 * @as(u64, shape.candidates(rows[i].pos + 1)) * shape.queryLen();
            }

            const ctx: Ctx = .{
                .runner = self,
                .rows = rows,
                .sparse = sparse,
                .first = first,
                .layer = layer,
                .index = index,
            };
            const parts = self.policy.parts(self.pool.threads(), batch, flops);
            const sp_score = span.begin(.ofOps(.initOne(.index_score)));
            self.pool.run(Ctx, &ctx, Ctx.score, batch, parts);
            sp_score.end();
            const sp_select = span.begin(.ofOps(.initOne(.index_select)));
            self.pool.run(Ctx, &ctx, Ctx.gather, batch, parts);
            sp_select.end();

            const len = gatherLen(shape, w.kv);
            for (rows_buf[0..batch], 0..) |*dst, lane| {
                const i = sparse[first + lane];
                const t_len = shape.selLen(rows[i].pos + 1);
                dst.* = .{
                    .q = s.q[i * w.q ..][0..w.q],
                    .k_cache = laneRows(E, ix.gather_k, lane, len)[0 .. t_len * w.kv],
                    .v_cache = laneRows(E, ix.gather_v, lane, len)[0 .. t_len * w.kv],
                    .t_len = t_len,
                    .out = s.o[i * w.q ..][0..w.q],
                };
            }

            const sp = span.begin(.ofOps(.initOne(.attention)));
            self.attendRows(E, rows_buf[0..batch]);
            sp.end();
            for (0..batch) |lane| {
                const r = rows[sparse[first + lane]];
                const list = ix.list[lane * shape.listMax() ..][0..shape.listMax()];
                const count = r.pos + 1;
                const entries = shape.picked(count) + @intFromBool(count % shape.group != 0);
                noteIds(probe, .attn_selection, layer, r, list[0..entries]);
            }
        }
    }

    /// Sparse row `j` of the step on gather lane `lane`: the index query, then the score word of
    /// each candidate group.
    fn scoreRow(
        self: *const Self,
        rows: []const StepRow,
        sparse: []const u32,
        j: usize,
        lane: u32,
        layer: u32,
        index: u32,
    ) void {
        const ix = &self.index_scratch;
        const shape = self.index_shape;
        const kw = shape.key_width;
        const query_len = shape.queryLen();
        const r = rows[sparse[j]];
        const c = r.pos + 1;
        assert(lane < ix.lanes);
        assert(c <= self.max_seq);

        const query = ix.queries[j * query_len ..][0..query_len];
        indexer.indexQuery(
            shape,
            ix.raw[j * query_len ..][0..query_len],
            self.weights.vector(layer, .indexer_q_norm),
            self.card.rms_norm_eps,
            self.thetas,
            r.pos,
            query,
        );

        // The appends of the step closed every group below c / G, so every candidate has a key.
        const n_words = shape.candidates(c);
        const words = ix.words[lane * shape.candidates(self.max_seq) ..][0..n_words];
        const keys = self.groupKeys(r.slot, index)[0 .. n_words * kw];
        indexer.scoreWords(shape, query, keys, words);
    }

    /// Sparse row `j` of the step on gather lane `lane`, after `scoreRow` on the same lane: the
    /// selection list, and the K and V rows of the list, in list order.
    fn selectAndGather(
        self: *const Self,
        comptime E: type,
        rows: []const StepRow,
        sparse: []const u32,
        j: usize,
        lane: u32,
        index: u32,
    ) void {
        const ix = &self.index_scratch;
        const shape = self.index_shape;
        const r = rows[sparse[j]];
        const c = r.pos + 1;
        assert(lane < ix.lanes);
        assert(c <= self.max_seq);

        const n_words = shape.candidates(c);
        const words = ix.words[lane * shape.candidates(self.max_seq) ..][0..n_words];
        const list = ix.list[lane * shape.listMax() ..][0..shape.listMax()];
        const len = indexer.selectList(shape, c, words, &ix.hist[lane], list);

        const kv = self.widths.kv;
        const t_len = shape.selLen(c);
        const cache = &self.kv[r.slot];
        const k_all = cache.kSliceAs(E, index, r.pos);
        const v_all = cache.vSliceAs(E, index, r.pos);
        const k_out = laneRows(E, ix.gather_k, lane, gatherLen(shape, kv));
        const v_out = laneRows(E, ix.gather_v, lane, gatherLen(shape, kv));
        for (0..t_len) |t| {
            const p = indexer.position(shape, list[0..len], @intCast(t));
            assert(p < c);
            @memcpy(k_out[t * kv ..][0..kv], k_all[p * kv ..][0..kv]);
            @memcpy(v_out[t * kv ..][0..kv], v_all[p * kv ..][0..kv]);
        }
    }

    /// The group key store of one slot and attention layer.
    fn groupKeys(self: *const Self, slot: u32, index: u32) []f32 {
        assert(slot < self.n_slots);
        assert(index < self.n_attn);
        const len = groupKeysLen(self.index_shape, self.max_seq);
        return self.group_keys[(@as(usize, slot) * self.n_attn + index) * len ..][0..len];
    }

    /// The open group of one slot and attention layer.
    fn openGroup(self: *const Self, slot: u32, index: u32) []f32 {
        assert(slot < self.n_slots);
        assert(index < self.n_attn);
        const len = openGroupLen(self.index_shape);
        return self.open_groups[(@as(usize, slot) * self.n_attn + index) * len ..][0..len];
    }

    /// The MoE of the rows into `unit_out`: the router, the softmax top-k, the route weights, the
    /// experts over the gathered rows, the expert sum, and the gated shared expert.
    fn moeUnit(self: *Self, probe: anytype, rows: []const StepRow, layer: u32) void {
        const s = &self.scratch;
        const w = self.widths;
        const d = w.d;
        const k = w.used;
        const n = rows.len;
        const wt = &self.weights;
        const u = s.u[0 .. n * d];
        // The definition renormalizes the picks and scales by nothing.
        assert(self.card.moe.?.weights_scale == 1);

        self.linear(wt.matrix(layer, .ffn_gate_inp), u, s.router, n);
        for (rows, 0..) |r, i| {
            const logits = s.router[i * w.experts ..][0..w.experts];
            const probs = s.probs[i * w.experts ..][0..w.experts];
            const ids = s.ids[i * k ..][0..k];
            const weights = s.route_weights[i * k ..][0..k];
            moe.routeTopKSoftmax(logits, probs, ids);
            moe.routeWeights(probs, ids, 1, weights);
            note(probe, .ffn_router_logits, layer, r, 0, logits);
            noteIds(probe, .ffn_expert_ids, layer, r, ids);
            note(probe, .ffn_route_weights, layer, r, 0, weights);
        }

        const groups: moe.ExpertGroups = .init(s.ids[0 .. n * k], s.offsets, s.order[0 .. n * k]);
        var e: u32 = 0;
        while (e < w.experts) : (e += 1) {
            const pairs = groups.pairs(e);
            if (pairs.len == 0) continue;

            const g = pairs.len;
            assert(g <= n);
            for (pairs, 0..) |p, j| {
                @memcpy(s.gather_in[j * d ..][0..d], s.u[(p / k) * d ..][0..d]);
            }

            const gathered = s.gather_in[0 .. g * d];
            const sp_gate_up = span.begin(.ofOps(.initOne(.gate_up_proj)));
            self.linear(wt.expert(layer, .gate, e), gathered, s.gather_gate, g);
            self.linear(wt.expert(layer, .up, e), gathered, s.gather_up, g);
            sp_gate_up.end();
            const sp_swiglu = span.begin(.ofOps(.initOne(.swiglu)));
            for (0..g) |j| {
                const gate = s.gather_gate[j * w.ffn ..][0..w.ffn];
                ops.swiglu(gate, s.gather_up[j * w.ffn ..][0..w.ffn], gate);
            }
            sp_swiglu.end();

            const acts = s.gather_gate[0 .. g * w.ffn];
            const sp_down = span.begin(.ofOps(.initOne(.down_proj)));
            self.linear(wt.expert(layer, .down, e), acts, s.gather_down, g);
            sp_down.end();
            for (pairs, 0..) |p, j| {
                const down = s.gather_down[j * d ..][0..d];
                @memcpy(s.downs[p * d ..][0..d], down);
                note(probe, .ffn_down_proj, layer, rows[p / k], @intCast(p % k), down);
            }
        }

        for (rows, 0..) |r, i| {
            const out = s.unit_out[i * d ..][0..d];
            moe.sumExperts(s.downs[i * k * d ..][0 .. k * d], s.route_weights[i * k ..][0..k], out);
            note(probe, .ffn_expert_sum, layer, r, 0, out);
        }

        // The shared expert, gated by one dot of its gate vector with the mix.
        const fs = w.shared_ffn;
        const sp_gate_up = span.begin(.ofOps(.initOne(.gate_up_proj)));
        self.linear(wt.matrix(layer, .ffn_gate_shexp), u, s.shared_gate, n);
        self.linear(wt.matrix(layer, .ffn_up_shexp), u, s.shared_up, n);
        sp_gate_up.end();
        const sp_swiglu = span.begin(.ofOps(.initOne(.swiglu)));
        for (0..n) |i| {
            const gate = s.shared_gate[i * fs ..][0..fs];
            ops.swiglu(gate, s.shared_up[i * fs ..][0..fs], gate);
        }
        sp_swiglu.end();

        const shared_acts = s.shared_gate[0 .. n * fs];
        const sp_down = span.begin(.ofOps(.initOne(.down_proj)));
        self.linear(wt.matrix(layer, .ffn_down_shexp), shared_acts, s.shared_down, n);
        sp_down.end();
        const shared_gate = wt.vector(layer, .ffn_gate_inp_shexp);
        for (rows, 0..) |r, i| {
            const shared = s.shared_down[i * d ..][0..d];
            note(probe, .ffn_shexp, layer, r, 0, shared);
            const logit = dot(shared_gate, s.u[i * d ..][0..d]);
            moe.addSharedExpert(logit, shared, s.unit_out[i * d ..][0..d]);
        }
    }

    /// The output mix and the head of the `want_logits` suffix.
    fn head(self: *Self, probe: anytype, rows: []const StepRow) void {
        const first = step_row.wantLogitsFirst(rows);
        if (first == rows.len) return;

        const s = &self.scratch;
        const d = self.widths.d;
        const vocab = self.card.vocab_size;
        const wt = &self.weights;
        const sp_norm = span.begin(.ofOps(.initOne(.final_norm)));
        const n = rows.len;
        self.mixRows(wt.output_mix_norm, wt.output_mix_down, wt.output_mix_up, false, first, n);
        for (rows[first..], first..) |r, i| {
            note(probe, .final_norm, null, r, 0, s.u[i * d ..][0..d]);
        }
        sp_norm.end();

        const n_logits = rows.len - first;
        assert(self.logits.len >= n_logits * vocab);
        const sp_head = span.begin(.ofOps(.initOne(.lm_head)));
        self.linear(wt.head, s.u[first * d .. rows.len * d], self.logits, n_logits);
        sp_head.end();

        for (rows[first..], 0..) |r, j| {
            note(probe, .logits, null, r, 0, self.logits[j * vocab ..][0..vocab]);
        }
    }

    // -- helpers ------------------------------------------------------------

    fn linear(self: *Self, w: Tensor, inputs: []const f32, outs: []f32, n: usize) void {
        assert(inputs.len == n * w.shape[0]);
        assert(outs.len >= n * w.shape[1]);

        linear_dispatch.linearBatchDispatch(self.pool, self.policy, inputs, w, outs, n);
    }

    /// The norm of each residual stream of `x` with its slice of `weight`.
    fn normStreams(self: *const Self, x: []const f32, weight: []const f32, dst: []f32) void {
        const d = self.widths.d;
        assert(x.len == self.widths.state);
        assert(weight.len == x.len);
        assert(dst.len == x.len);

        for (0..self.widths.streams) |stream| {
            const at = stream * d;
            ops.rmsnorm(x[at..][0..d], weight[at..][0..d], self.card.rms_norm_eps, dst[at..][0..d]);
        }
    }

    fn gdnSlab(self: *Self, slab: []f32, slot: u32, index: u32) []f32 {
        assert(index < self.n_gdn);
        const len = slab.len / (@as(usize, self.n_slots) * self.n_gdn);
        return slab[(@as(usize, slot) * self.n_gdn + index) * len ..][0..len];
    }

    /// Every slab of `slot` in `slab`.
    fn slotGdn(self: *Self, slab: []f32, slot: u32) []f32 {
        const len = slab.len / self.n_slots;
        return slab[@as(usize, slot) * len ..][0..len];
    }

    fn slotEngramConv(self: *Self, slot: u32) []f32 {
        const len = self.engram_conv.len / self.n_slots;
        return self.engram_conv[@as(usize, slot) * len ..][0..len];
    }

    fn slotHistory(self: *Self, slot: u32) []u32 {
        const len = self.widths.ngram - 1;
        return self.engram_history[@as(usize, slot) * len ..][0..len];
    }
};

/// The engram layer of the card, or null. The hash multipliers of the file belong to one layer,
/// so the runner refuses a card with more than one.
pub fn engramLayer(e: card_qwen4.Engram) error{UnsupportedArchitecture}!?u32 {
    const count = e.layers.count();
    if (count == 0) return null;
    if (count > 1) {
        log.err("the card names {d} engram layers, and the runner reads one", .{count});
        return error.UnsupportedArchitecture;
    }

    return @intCast(e.layers.findFirstSet().?);
}

/// The engram hash of the header, checked against the table of the file.
pub fn engramHash(
    arena: Allocator,
    card: *const loader.ModelCard,
    table: ?Tensor,
) (Allocator.Error || error{EngramHashInvalid})!engram.Hash {
    const e = card.qwen4.?.engram;
    const signed = [_][]const u64{ e.multipliers, e.head_offsets, e.head_rows };
    var out: [3][]i64 = undefined;
    for (signed, &out) |values, *dst| {
        dst.* = try arena.alloc(i64, values.len);
        for (values, dst.*) |v, *x| {
            x.* = std.math.cast(i64, v) orelse return refuseHash(v);
        }
    }

    const hash: engram.Hash = .{
        .multipliers = out[0],
        .head_offsets = out[1],
        .head_sizes = out[2],
        .heads_per_ngram = e.heads_per_ngram,
        .eos_id = e.eos_id,
        .vocab_size = card.vocab_size,
        .table_entries = if (table) |t| t.shape[1] else e.tableRows(),
    };
    hash.validate() catch |err| {
        log.err("the engram hash of the header does not fit its table or the vocab", .{});
        return err;
    };
    if (hash.ngramSize() != e.ngram_size or hash.headCount() != e.heads()) {
        log.err("the engram hash holds {d} multipliers for n-grams up to {d}", .{
            hash.ngramSize(), e.ngram_size,
        });
        return error.EngramHashInvalid;
    }

    return hash;
}

/// Widen every half tensor of `refs` but the engram table. The lookup widens each entry that it
/// reads, so the table stays a view of the file and takes no copy at twice its bytes.
fn widenOutsideEngramTable(arena: Allocator, refs: []loader.TensorRef) Allocator.Error!void {
    var at: usize = refs.len;
    for (refs, 0..) |r, i| {
        if (std.mem.eql(u8, r.name, weights_mod.engram_table_tensor)) {
            at = i;
        }
    }

    if (at == refs.len) return widen.widenHalfTensors(arena, refs);

    try widen.widenHalfTensors(arena, refs[0..at]);
    try widen.widenHalfTensors(arena, refs[at + 1 ..]);
    assert(std.mem.eql(u8, refs[at].name, weights_mod.engram_table_tensor));
}

fn refuseHash(value: u64) error{EngramHashInvalid} {
    log.err("the engram header holds {d}, which is past the signed 64-bit range", .{value});
    return error.EngramHashInvalid;
}

/// The pool units of `attendSparse`: unit `lane` scores, then selects and gathers, sparse row
/// `first + lane`.
fn SelectRows(comptime E: type) type {
    return struct {
        runner: *const Qwen4Runner,
        rows: []const StepRow,
        sparse: []const u32,
        first: usize,
        layer: u32,
        index: u32,

        const Ctx = @This();

        fn score(ctx: *const Ctx, lane: u32) void {
            assert(ctx.first + lane < ctx.sparse.len);
            const j = ctx.first + lane;
            ctx.runner.scoreRow(ctx.rows, ctx.sparse, j, lane, ctx.layer, ctx.index);
        }

        fn gather(ctx: *const Ctx, lane: u32) void {
            assert(ctx.first + lane < ctx.sparse.len);
            const j = ctx.first + lane;
            ctx.runner.selectAndGather(E, ctx.rows, ctx.sparse, j, lane, ctx.index);
        }
    };
}

/// The values of the group key store of one slot and layer at `window` positions. The cost of
/// `kv_cost` counts the same bytes a position, and they hold the `window / G` keys.
fn groupKeysLen(shape: indexer.Shape, window: u32) usize {
    const per_token = kv_cost.groupKeyBytesPerToken(shape.key_width, shape.group);
    assert(per_token % @sizeOf(f32) == 0);
    const len = @as(usize, window) * (per_token / @sizeOf(f32));
    assert(len >= @as(usize, window / shape.group) * shape.key_width);
    return len;
}

/// The values of the open group of one slot and layer: `G - 1` index keys.
fn openGroupLen(shape: indexer.Shape) usize {
    const len = kv_cost.openGroupBytes(shape.key_width, shape.group) / @sizeOf(f32);
    assert(len == @as(usize, shape.group - 1) * shape.key_width);
    return len;
}

/// The values of the gathered K rows of one lane: the most selected positions of a row.
fn gatherLen(shape: indexer.Shape, kv: u32) usize {
    return @as(usize, shape.denseMax()) * kv;
}

/// The rows of lane `lane` of a gather buffer, viewed at the KV element type.
fn laneRows(comptime E: type, buf: []f32, lane: usize, len: usize) []E {
    const all = std.mem.bytesAsSlice(E, std.mem.sliceAsBytes(buf));
    return all[lane * len ..][0..len];
}

/// True when the indexer sizes fit the limits of `indexer.Shape`, so the sparse path can run.
fn indexerFits(shape: indexer.Shape) bool {
    if (shape.heads < 1 or shape.heads > limits.indexer_heads_max) return false;
    if (shape.key_width < indexer.dot_lanes) return false;
    if (shape.key_width > limits.indexer_key_width_max) return false;
    if (shape.key_width % indexer.dot_lanes != 0) return false;
    if (shape.group < 1 or shape.budget < shape.group) return false;
    if (shape.budget % shape.group != 0) return false;
    return shape.budget <= limits.max_model_ctx;
}

/// The refusal of a window past the dense bound for an indexer past the limits.
fn refuseContext(ix: card_qwen4.Indexer, bound: u32, window: u32) void {
    const text = "the Qwen4 indexer holds {d} heads of width {d}. The sparse attention takes " ++
        "at most {d} heads of a width up to {d} in steps of {d}. The dense form equals the " ++
        "definition up to {d} positions, and the request needs {d} positions.";
    const args = .{
        ix.heads,                     ix.key_width,      limits.indexer_heads_max,
        limits.indexer_key_width_max, indexer.dot_lanes, bound,
        window,
    };
    switch (refusal_level) {
        .err => log.err(text, args),
        else => log.debug(text, args),
    }
}

/// The test runner fails a test that logs an error, and a refusal test expects the line.
const refusal_level: std.log.Level = if (@import("builtin").is_test) .debug else .err;

/// The engram conv state of one slot, zero without an engram layer.
fn engramConvLen(w: Widths, layer: ?u32) usize {
    return if (layer != null) w.engram_conv else 0;
}

fn zeroed(arena: Allocator, len: usize) Allocator.Error![]f32 {
    const out = try arena.alloc(f32, len);
    @memset(out, 0);
    return out;
}

/// The dot product of `a` and `b`, the terms added in ascending index from zero.
fn dot(a: []const f32, b: []const f32) f32 {
    assert(a.len == b.len);
    var sum: f32 = 0;
    for (a, b) |x, y| {
        sum += x * y;
    }

    return sum;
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
    cp: Qwen4Runner.Checkpoint,
    layer: ?u32,
    r: StepRow,
    part: u32,
    values: []const f32,
) void {
    if (comptime !probe_mod.isActive(@TypeOf(probe))) return;
    probe.floats(cp, layer, r, part, values);
}

/// The probe values of every row of a buffer with `width` values a row.
fn noteRows(
    probe: anytype,
    cp: Qwen4Runner.Checkpoint,
    layer: u32,
    rows: []const StepRow,
    buffer: []const f32,
    width: usize,
) void {
    if (comptime !probe_mod.isActive(@TypeOf(probe))) return;
    for (rows, 0..) |r, i| {
        probe.floats(cp, layer, r, 0, buffer[i * width ..][0..width]);
    }
}

fn noteIds(
    probe: anytype,
    cp: Qwen4Runner.Checkpoint,
    layer: ?u32,
    r: StepRow,
    values: []const u32,
) void {
    if (comptime !probe_mod.isActive(@TypeOf(probe))) return;
    probe.ids(cp, layer, r, 0, values);
}

// -- tests ------------------------------------------------------------------

test {
    _ = @import("checkpoint.zig");
    _ = @import("runner_test.zig");
    _ = @import("reference_test.zig");
}
