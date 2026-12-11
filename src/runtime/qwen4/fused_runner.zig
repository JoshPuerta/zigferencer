//! `Qwen4FusedRunner` runs the forward pass of a Qwen4 file on the device over a bounded set of
//! slots, one command buffer per step. It owns the device weights, the expert frames, the KV
//! regions, the recurrent states, the engram states, the scratch, and the sets of every layer.
//! `fused_layers.zig` holds the order of the device step, and `fused_upload.zig` holds the walk
//! over the weights. The CPU runner (`runner.zig`) is the definition of every value.
//!
//! Device layer. The runner calls the shared device code of the fused runners: `FusedCommands`
//! for the command buffer, the decode ring, the stages, and the profile, `WeightMemory` for the
//! arenas, the shared matmul rule for the Q8_0 matrices, `KvStore` for the KV regions,
//! `FramePlans` for the expert frames, and the plane head.
//!
//! Slots. A slot holds a KV region, the group keys, and an open group per attention layer, a
//! recurrent state and a conv ring per GDN layer, the engram conv state, and the engram history:
//! the raw ids of the last `n - 1` positions. The history stays on the host, because the host
//! forms the engram entries of a row. A fresh slot starts with the history of the engram eos id
//! and zero states. A slot steps only at its next position, and any other start returns
//! `error.PositionNotNext`: the recurrent and engram states have no position axis. A decode step
//! that fails after its submit leaves the host behind the device, so the slot refuses every start
//! until `resetSlotState`.
//!
//! Input stage. The host writes one row for each step row: the embedding of the token, then the
//! engram entries of the row. The history of a slot advances when its step ends, so a refused or
//! failed batch step leaves it as it was.
//!
//! Decode. `step` records one row through the decode ring of `FusedCommands`, so the record of
//! the next position runs beside the device. A recording holds the slot and the position of its
//! row in its own command stream, and every other submit invalidates the ring first.
//!
//! Rows. A row of `stepBatch` names a slot below `n_slots` and a token of the vocabulary. The
//! rows of one slot are adjacent and at ascending positions, and the rows that want logits are
//! a suffix of at most `logitRowsMax` rows. A row set that breaks the rule is a typed refusal in
//! every build mode, before any record, and it changes no state.
//!
//! Context. The dense attention equals the sparse attention of the definition up to
//! `gated_attention.denseMaxPositions` positions. A window past that bound turns the indexer on:
//! each attention layer then keeps the key of each complete group of a slot (`GroupKeyStore`), and
//! a row past the bound reads the positions that the indexer selects (`fused_layers.zig`). The
//! count of a slot, `next_pos`, gives its closed groups `c / G` and its open entries `c % G`, so
//! the stores carry no count, and a reset needs no scrub of them. The stores and the indexer
//! weights exist at every window, so the plan stays linear in the window. Init refuses a window
//! past the bound for a card whose indexer no device kernel takes, and a plan of more than
//! `engram_slots` slots.
//!
//! Expert frames. Every routed expert lives in a frame of the `FrameStore`, and one
//! `ExpertFrames` table per layer is the control unit. With no `Options.frames` each expert gets a
//! device frame. A step records the prologue of the queued plans before its first dispatch, and
//! the route ids of each layer into a host stage at its end. After the fence the host records the
//! picks with `touch`, and `planExchanges` queues the plan of each layer.
//!
//! Pending plans. `FramePlans` (`gpu/frame_plans.zig`) holds the plans of the tables between the
//! steps and their sequence. The decode ring hook gives it each submit. A batch step resolves its
//! plans before it returns: the tables submit when `FusedCommands.submits` moved, and invalidate
//! when it did not.
//!
//! Preflight. Init refuses a file that a device kernel cannot read, a plan past the device
//! limits, a frame budget that is too short, and a plan past the live device-local budget, each
//! with a typed error and one line, before the first device allocation. The boot measures the
//! weights with the same walk.
//!
//! Probe. `stepBatchProbed` with an active probe records copies of the checkpoints of the last
//! row, and the routes and the selection lists of every row and layer, into a host stage. After
//! the fence it hands them to the probe in the order of the CPU runner. Two checkpoints come from
//! device values on the host: `engram` is the state after the engram less the state before it,
//! and `ffn_expert_sum` is `moe.sumExperts` over the device down rows and route weights, the
//! order of the device kernel. A product step takes `NoProbe` and records no copy.

const std = @import("std");
const builtin = @import("builtin");
const build_options = @import("build_options");
const vk = @import("vulkan");

const vulkan_ctx = @import("../../ops_vulkan/vulkan_ctx.zig");
const kernels = @import("../../ops_vulkan/kernels.zig");
const gpu_profile = @import("../../ops_vulkan/gpu_profile.zig");
const Tensor = @import("../../core/tensor.zig").Tensor;
const dtype = @import("../../core/dtype.zig");
const limits = @import("../../core/limits.zig");
const kv_budget = @import("../../core/kv_budget.zig");
const kv_index = @import("../../core/kv_index.zig");
const attn_split = @import("../../core/attn_split.zig");
const expert_frames = @import("../../core/expert_frames.zig");
const record_ring = @import("../../core/record_ring.zig");
const span = @import("../../core/span.zig");
const step_stats = @import("../../core/step_stats.zig");
const time = @import("../../core/utils/time.zig");
const core_log = @import("../../core/utils/log.zig");
const loader = @import("../../io/gguf/loader.zig");
const engram = @import("../../ops/engram.zig");
const gated_attention = @import("../../ops/gated_attention.zig");
const indexer = @import("../../ops/indexer.zig");
const gdn = @import("../../ops/gdn.zig");
const moe = @import("../../ops/moe.zig");
const step_row = @import("../step_row.zig");
const tensor_lookup = @import("../tensor_lookup.zig");
const fused_commands = @import("../gpu/fused_commands.zig");
const gpu_weights = @import("../gpu/fused_weights.zig");
const frame_store = @import("../gpu/frame_store.zig");
const frame_plans = @import("../gpu/frame_plans.zig");
const probe_mod = @import("../probe.zig");
const cpu_runner = @import("runner.zig");
const weights_mod = @import("weights.zig");
const fused_layers = @import("fused_layers.zig");
const upload = @import("fused_upload.zig");

const ops = @import("../cpu_ops.zig").ops;

const Allocator = std.mem.Allocator;
const StepRow = step_row.StepRow;
const Layout = fused_layers.Layout;
const rows_max = fused_layers.rows_max;
const assert = std.debug.assert;

/// The next position of a slot after a failed decode step. No position equals it, so every start
/// refuses until a reset.
const state_lost: u32 = std.math.maxInt(u32);

const log = std.log.scoped(.runner);

/// The test runner fails a test that logs an error, and a refusal test expects these lines.
const refusal_level: std.log.Level = if (builtin.is_test) .debug else .err;

comptime {
    if (!build_options.use_vulkan) {
        @compileError("runtime/qwen4/fused_runner.zig was included in a non-vulkan build.");
    }
}

// -- types ------------------------------------------------------------------

/// The forward-pass state of a Qwen4 file on the device over `n_slots` slots.
pub const Qwen4FusedRunner = struct {
    const Self = @This();

    gpa: Allocator,
    /// The command buffer, the decode ring, the stages, the profile, and the decode host times.
    commands: fused_commands.FusedCommands,
    card: loader.ModelCard,
    params: loader.Qwen4Params,
    /// The tables of the runner and the slices of the frame setup.
    arena: std.heap.ArenaAllocator,
    layout: Layout,
    kv_dtype: dtype.KvDtype,
    n_slots: u32,
    max_seq: u32,
    /// The most rows of one step.
    max_rows: u32,
    /// The most rows of one prefill chunk, the rows of one step.
    prefill_batch_max: u32,
    /// The most logits rows of one call.
    logit_rows_max: u32,
    /// The token table and the engram table, which the host reads for the input row of each step
    /// row.
    embed: *const Tensor,
    engram_table: ?*const Tensor,
    /// The engram hash of the header. The engram layer, or null for a card without one.
    hash: engram.Hash,
    engram_layer: ?u32,
    /// The KV region of each attention layer and the slab of each GDN layer, by layer.
    kv_index: []?u32,
    gdn_index: []?u32,
    n_gdn: u32,

    kernels: fused_layers.Kernels,
    scratch: fused_layers.Scratch,
    memory: gpu_weights.WeightMemory,
    layers: []upload.LayerWeights,
    head: upload.HeadWeights,
    /// Null: the card holds no attention layer.
    kv: ?kernels.KvStore,
    /// The group keys and the open groups of the indexer, beside the KV at every window.
    group_keys: ?kernels.GroupKeyStore,
    /// True when the window passes the dense bound: each attention layer runs the indexer.
    index_on: bool,
    /// The recurrent state and the conv ring of each (GDN layer, slot).
    gdn_state: kernels.DeviceBuffer,
    gdn_conv: kernels.DeviceBuffer,
    /// The engram conv state of `engram_slots` slots.
    engram_conv: kernels.DeviceBuffer,
    /// The divisor of each rotated pair: ones, because the family holds no factor tensor.
    rope_freqs: kernels.HostBuffer,
    desc_pool: vk.DescriptorPool,
    layer_sets: []fused_layers.LayerSets,
    shared: fused_layers.SharedSets,
    /// True after init binds the last set. A ring recording stays valid only while no set changes.
    sets_fixed: bool,

    /// The position that the next step of each slot must start at.
    next_pos: []u32,
    /// The engram history of each slot, `ngram - 1` ids a slot.
    history: []u32,
    /// The history of each slot after the rows of the step in flight.
    history_next: []u32,
    /// The n-gram ids of the row in flight, and the entry indexes of every row of the step.
    ngram_ids: []u32,
    entry_indexes: []u64,
    /// The embedding row and the table entries of the rows of a step, `rows_max * (heads + 1)`.
    prefault: cpu_runner.RowPrefault,
    /// The compact logits rows of the last call.
    logits: []f32,
    /// The host stage of a probed step, sized at its first use.
    probe_stage: kernels.HostBuffer,
    /// The engram output and the expert sum of the probe, formed on the host.
    probe_values: []f32,
    /// The position whose decode record fails, so a test can fail a record after a submit.
    fail_record_at: if (builtin.is_test) ?u32 else void,
    /// The expert frames, their tables, and their route stage.
    frames: frame_plans.FramePlans,
    /// The boot fill of the frames.
    fill: FramesFill,
    /// The output sets of the grouped expert linears at a step of one row, 1 to
    /// `limits.group_sets_max`. Null takes the rule. A dev bench sets it to compare counts.
    decode_group_sets: ?u32,

    /// A reused slot inherits the states of the previous conversation unless it is reset.
    pub const has_recurrent_state: bool = true;

    pub const prefill_rows_max: u32 = rows_max;

    /// The slots that the engram conv state holds. The scratch figure of the boot counts them,
    /// so the state has the size of the widest runner.
    pub const engram_slots: u32 = limits.max_batch;

    /// The checkpoints of the probe entry, the names of the CPU runner.
    pub const Checkpoint = @import("checkpoint.zig").Checkpoint;

    /// What `initOptions` takes beside the context and the model.
    pub const Options = struct {
        plan: kv_budget.KvPlan,
        kv_dtype: dtype.KvDtype,
        /// The most rows of one step, at most `prefill_rows_max`.
        max_rows: u32 = rows_max,
        /// Null: a device frame for every expert.
        frames: ?FramesOption = null,
    };

    /// The file bytes that init copied into the expert frames, and the seconds of the copy.
    pub const FramesFill = struct { bytes: u64, seconds: f64 };

    pub const FramesOption = frame_plans.FramesOption;
    pub const FramesBudget = frame_plans.FramesBudget;
    pub const FramesError = frame_plans.FramesError;

    /// The frames policy of the family, fitted on the routes of Qwen4 texts.
    pub const frames_policy: expert_frames.Policy = .{
        // An exchange costs more than a host read on the device of record, so a long memory keeps
        // the counts steady and the exchanges few.
        .key_rule = .{ .aged_count = .{ .half_life = 128 } },
        // The margin is above the ratio of the exchange price to the host read price on the
        // device of record. So a pick takes a device frame only when its count pays for the copies.
        .margin = 6,
    };

    pub const StepError = step_row.Error || RowError || error{PositionNotNext};

    /// The refusals of a row set that the kernels cannot read. The header states the row rule of
    /// `stepBatch`.
    pub const RowError = error{ SlotOutOfRange, TokenOutOfRange, RowsOutOfOrder, TooManyRows };

    // -- budgets --------------------------------------------------------

    /// What one KV slot costs on this model: the KV rows of the attention layers and the slabs of
    /// the GDN layers. The engram conv state is a part of the scratch figure.
    pub fn kvCostModel(card: loader.ModelCard, kv_dtype: dtype.KvDtype) kv_budget.KvCostModel {
        assert(card.arch == .qwen4exp);
        return kv_budget.costModel(card.kvShape(), kv_dtype);
    }

    /// The device bytes of the scratch of a step and of the engram conv state of `engram_slots`
    /// slots.
    pub fn scratchVramBytes(card: loader.ModelCard, kv_dtype: dtype.KvDtype) u64 {
        const layout: Layout = .of(&card, kv_dtype, 1);
        return fused_layers.scratchBytes(layout) + engramConvBytes(layout);
    }

    /// The device bytes of every weight of the file with a device frame for each expert. The
    /// token table and the engram table stay on the host. A weight that no device kernel reads is
    /// the typed refusal of the upload walk.
    pub fn weightsVramBytes(loaded: *const loader.Loaded) upload.Error!u64 {
        const homes = try upload.homeBytes(&loaded.card, loaded.tensors);
        return homes.resident + homes.on_demand;
    }

    /// The device bytes of the weights outside the expert frames.
    pub fn residentVramBytes(loaded: *const loader.Loaded) upload.Error!u64 {
        return (try upload.homeBytes(&loaded.card, loaded.tensors)).resident;
    }

    /// The frames of the file: the bytes of one frame of each layer, the experts, and the picks
    /// of a row.
    pub fn frameNeeds(loaded: *const loader.Loaded) upload.Error!expert_frames.FrameNeeds {
        const card = &loaded.card;
        const m = card.moe.?;
        assert(card.n_layers <= limits.max_layers);
        var shapes: [limits.max_layers]upload.FrameShape = undefined;
        try upload.frameShapes(card, loaded.tensors, shapes[0..card.n_layers]);
        const default: FramesOption = .{ .budget = .{ .device_frames = m.experts } };
        var needs: expert_frames.FrameNeeds = .{
            .n_layers = card.n_layers,
            .frame_bytes = @splat(0),
            .experts = m.experts,
            .row_picks = m.experts_used,
            .spare_frames = default.spare_frames,
        };
        for (shapes[0..card.n_layers], needs.frame_bytes[0..card.n_layers]) |*shape, *bytes| {
            bytes.* = shape.frameBytes();
        }

        return needs;
    }

    /// The device bytes that `n_rows` logits rows reserve.
    pub fn logitsVramBytes(vocab_size: u32, n_rows: u32) u64 {
        return @as(u64, n_rows) * vocab_size * @sizeOf(f32);
    }

    /// The planner inputs of this model at `vram_free` on `driver`. Zero keeps the planner off
    /// the budget. `logit_rows` must cover the rows of `init`.
    pub fn kvCaps(
        loaded: *const loader.Loaded,
        ceiling: u32,
        vram_free: u64,
        driver: limits.Driver,
        logit_rows: u32,
        kv_dtype: dtype.KvDtype,
    ) upload.Error!kv_budget.Caps {
        assert(ceiling >= 1);
        assert(ceiling <= loaded.card.context_length);

        const windows = kv_budget.defaultWindows(kvCostModel(loaded.card, kv_dtype), ceiling);
        return .{
            .vram_free = vram_free,
            .driver = driver,
            .weights = try weightsVramBytes(loaded),
            .logits = logitsVramBytes(loaded.card.vocab_size, logit_rows),
            .scratch = scratchVramBytes(loaded.card, kv_dtype),
            .model_ctx = ceiling,
            .serve_default = windows.serve,
            .default_ceil = windows.run,
        };
    }

    // -- init -----------------------------------------------------------

    /// The runner of the plan with a device frame for every expert. The flag resolution has
    /// gated `kv_dtype` against the model.
    pub fn init(
        gpa: Allocator,
        ctx: *const vulkan_ctx.Context,
        loaded: *const loader.Loaded,
        plan: kv_budget.KvPlan,
        kv_dtype: dtype.KvDtype,
    ) !*Self {
        return initOptions(gpa, ctx, loaded, .{ .plan = plan, .kv_dtype = kv_dtype });
    }

    pub fn initOptions(
        gpa: Allocator,
        ctx: *const vulkan_ctx.Context,
        loaded: *const loader.Loaded,
        options: Options,
    ) !*Self {
        // Refuse a file that a device kernel cannot read, and a window past the dense bound.
        const card = loaded.card;
        try weights_mod.checkWeights(&card, loaded.tensors);
        try upload.guard(&card, loaded.tensors);
        try checkCard(&card, options.kv_dtype);
        const q = card.qwen4.?;
        const m = card.moe.?;
        const kv_plan = options.plan;
        assert(kv_plan.n_slots >= 1);
        assert(options.max_rows >= 1);
        assert(options.max_rows <= rows_max);
        if (kv_plan.n_slots > engram_slots) {
            refuse("the Qwen4 GPU runner holds at most {d} slots, and the plan asks for {d}", .{
                engram_slots, kv_plan.n_slots,
            });
            return error.TooManySlots;
        }

        const index_on = try indexOn(&card, kv_plan.window);

        const self = try gpa.create(Self);
        errdefer gpa.destroy(self);
        self.arena = .init(gpa);
        errdefer self.arena.deinit();
        const arena = self.arena.allocator();

        // Number the layers, then refuse a plan past the device or past a budget.
        const tables = try layerTables(arena, &card);
        const logit_rows = @min(kv_plan.n_slots, kv_plan.n_streams + 1);
        const layout: Layout = .of(&card, options.kv_dtype, logit_rows);
        const stores = try checkPlan(ctx, &card, layout, options, tables.n_attn);
        const kv_layout = stores.kv;
        const frames_option: FramesOption = options.frames orelse
            .{ .budget = .{ .device_frames = m.experts } };
        const frames_setup = try framesSetup(arena, ctx, loaded, frames_option);
        const vram = try vramOf(loaded, layout, kv_plan, options.kv_dtype, stores, tables.n_gdn);
        try fused_commands.preflightVram(
            frames_setup.plan(kv_plan),
            frames_setup.vram(vram),
            ctx.driver,
            ctx.deviceLocalAvailableBytes(),
        );

        const engram_table = tensor_lookup.find(loaded.tensors, weights_mod.engram_table_tensor);
        self.* = .{
            .gpa = gpa,
            .commands = .init(ctx, .qwen4_fused),
            .card = card,
            .params = q,
            .arena = self.arena,
            .layout = layout,
            .kv_dtype = options.kv_dtype,
            .n_slots = kv_plan.n_slots,
            .max_seq = kv_plan.window,
            .max_rows = options.max_rows,
            .prefill_batch_max = options.max_rows,
            .logit_rows_max = logit_rows,
            .embed = try tensor_lookup.findRequired(loaded.tensors, loader.embed_tensor),
            .engram_table = engram_table,
            .hash = try cpu_runner.engramHash(arena, &card, if (engram_table) |t| t.* else null),
            .engram_layer = try cpu_runner.engramLayer(q.engram),
            .kv_index = tables.kv_index,
            .gdn_index = tables.gdn_index,
            .n_gdn = tables.n_gdn,
            .kernels = undefined, // built right below, before any read
            .scratch = .empty(ctx),
            .memory = .init(ctx, gpa),
            .layers = &.{},
            .head = undefined, // the upload fills it before any read
            .kv = null,
            .group_keys = null,
            .index_on = index_on,
            .gdn_state = .{ .ctx = ctx },
            .gdn_conv = .{ .ctx = ctx },
            .engram_conv = .{ .ctx = ctx },
            .rope_freqs = .{ .ctx = ctx },
            .desc_pool = .null_handle,
            .layer_sets = &.{},
            .shared = .{},
            .sets_fixed = false,
            .next_pos = &.{},
            .history = &.{},
            .history_next = &.{},
            .ngram_ids = &.{},
            .entry_indexes = &.{},
            .prefault = .{ .ranges = &.{} },
            .logits = &.{},
            .probe_stage = .{ .ctx = ctx },
            .probe_values = &.{},
            .fail_record_at = if (builtin.is_test) null else {},
            .frames = undefined, // built right below, before any read
            .fill = .{ .bytes = 0, .seconds = 0 },
            .decode_group_sets = null,
        };
        errdefer self.commands.deinit();
        // The weight upload writes the arenas, so they go only after its submits end.
        errdefer if (kernels.drainStaging(ctx)) self.memory.deinit();

        // Build the kernels, the frames, the scratch, the states, and the KV regions.
        const row_matvec_max = limits.rowMatvecMax(ctx.driver);
        const needs = try expertNeeds(arena, loaded);
        const heads = fused_layers.gdnHeads(&card);
        try self.kernels.init(
            gpa,
            ctx,
            layout.shape(),
            options.kv_dtype,
            row_matvec_max,
            needs,
            heads,
            index_on,
        );
        errdefer self.kernels.deinit();
        try self.initFrames(frames_setup);
        errdefer if (kernels.drainStaging(ctx)) self.frames.deinit(gpa);
        errdefer self.scratch.deinit();
        try self.scratch.alloc(layout);
        errdefer self.deinitStates();
        try self.allocStates();
        if (kv_layout) |l| {
            self.kv = try kernels.KvStore.init(ctx, l);
        }
        errdefer if (self.kv) |*s| s.deinit();
        if (stores.keys) |shape| {
            self.group_keys = try kernels.GroupKeyStore.init(ctx, shape);
        }
        errdefer if (self.group_keys) |*s| s.deinit();

        // Allocate the host stages and the host tables.
        errdefer self.freeHost();
        try self.allocHost();

        // Upload the weights, then make the sets of every layer.
        const t_upload = core_log.now();
        try self.uploadWeights(loaded);
        log.info("weights uploaded in {d:.0} ms", .{time.rawMsBetween(t_upload, core_log.now())});
        // The heap lines compare the usage after the upload and the fill with the live budget.
        gpu_weights.logHeaps(ctx, "after");
        try self.createSets();
        errdefer ctx.vkd.destroyDescriptorPool(ctx.device, self.desc_pool, null);

        // Allocate the command buffers and the decode ring, then zero every state.
        try self.commands.initRecording();
        self.sets_fixed = true;
        try self.zeroStates(null);
        log.info(
            "qwen4 fused runner: {d} layers ({d} attention, {d} GDN), {d} streams, {d} slots, " ++
                "window {d}, {d} rows, kv {t}, sparse attention {s}",
            .{
                card.n_layers, tables.n_attn, tables.n_gdn,
                q.streams,     self.n_slots,  self.max_seq,
                self.max_rows, self.kv_dtype, if (index_on) "on" else "off",
            },
        );
        log.info("qwen4 fused runner: {d} of {d} experts of each layer in device frames", .{
            frames_setup.frame_plan.dev, m.experts,
        });
        return self;
    }

    /// Free every resource of the runner, then the runner itself. After a failed drain the
    /// device objects stay to the end of the process, and only the host memory goes.
    pub fn deinit(self: *Self) void {
        const ctx = self.commands.ctx;
        const gpa = self.gpa;
        if (!self.commands.drain()) {
            log.err("deinit qwen4 fused runner: the device objects stay until the process " ++
                "ends", .{});
            self.frames.deinitHost(gpa);
            self.freeHost();
            self.arena.deinit();
            gpa.destroy(self);
            return;
        }

        self.commands.deinit();
        ctx.vkd.destroyDescriptorPool(ctx.device, self.desc_pool, null);
        self.probe_stage.deinit();
        self.freeHost();
        self.frames.deinit(gpa);
        self.memory.deinit();
        if (self.group_keys) |*s| {
            s.deinit();
        }
        if (self.kv) |*s| {
            s.deinit();
        }
        self.deinitStates();
        self.scratch.deinit();
        self.kernels.deinit();
        self.arena.deinit();
        gpa.destroy(self);
    }

    // -- surface --------------------------------------------------------

    /// The most rows that one `stepBatch` takes.
    pub fn maxStepRows(self: *const Self) u32 {
        return self.max_rows;
    }

    /// Rows of the compact logits buffer. `Sessions` derives the vocab stride from this.
    pub fn logitRowsMax(self: *const Self) u32 {
        return self.logit_rows_max;
    }

    /// The decode host times that `generate.decode` clears before a run and reads after it.
    pub fn decodeHost(self: *Self) *step_stats.DecodeHost {
        return &self.commands.host;
    }

    // -- decode step ----------------------------------------------------

    /// One decode step of `token_id` on slot 0 at `pos`. Returns the logits row, valid until the
    /// next call. The ring records the step on a miss and the next step while the device runs.
    pub fn step(self: *Self, token_id: u32, pos: u32) ![]f32 {
        if (pos >= self.max_seq) return error.PositionOutOfRange;
        if (token_id >= self.card.vocab_size) return error.TokenOutOfRange;
        if (pos != self.next_pos[0]) return self.refuseStart(0, pos);

        try self.commands.checkWait();
        const row: StepRow = .{ .slot = 0, .token = token_id, .pos = pos, .want_logits = true };
        const t_stage = core_log.now();
        self.stageRows(&.{row});
        self.commands.host.stage.add(time.rawElapsedNs(t_stage, core_log.now()));
        const key = gpu_profile.decodeKey(pos, self.commands.decode.level());
        const rec: DecodeRec = .{ .runner = self };
        const host = &self.commands.host;
        self.commands.decode.step(key, key.next(self.max_seq), rec, host) catch |err| {
            // An error after the submit leaves the device ahead of the host, so slot 0 refuses
            // every start until a reset.
            self.next_pos[0] = state_lost;
            return err;
        };
        self.noteEnds(&.{row});
        try self.frames.notePicks(1, &self.commands.decode.ring);

        const vocab = self.card.vocab_size;
        const t0 = core_log.now();
        @memcpy(self.logits[0..vocab], self.commands.stage_out.sliceTyped(f32, vocab));
        self.commands.host.copy.add(time.rawElapsedNs(t0, core_log.now()));
        return self.logits[0..vocab];
    }

    /// The record callback of the decode ring.
    const DecodeRec = struct {
        runner: *Self,

        pub fn recordDecode(
            self: DecodeRec,
            cb: vk.CommandBuffer,
            prof: *gpu_profile.GpuProfile,
            key: gpu_profile.DecodeKey,
        ) !void {
            const r = self.runner;
            if (builtin.is_test) {
                if (r.fail_record_at) |at| {
                    if (at == key.pos) return error.InjectedRecordFailure;
                }
            }
            // The record reads the slot and the position of a row, and no token.
            const row: StepRow = .{ .slot = 0, .token = 0, .pos = key.pos, .want_logits = true };
            const rows = [1]StepRow{row};
            const one: fused_layers.Step = .{ .rows = &rows, .first_logit = 0 };
            const at: frame_plans.Held = .{ .ring = .{ .buf = r.ringBuf(cb), .key = key } };
            try r.recordInto(cb, prof, one, null, key.opts.one_time, at);
        }

        /// The ring took the recording of `buf`. The tables take the plans that it holds before
        /// the ring records the next step.
        pub fn submitted(self: DecodeRec, buf: record_ring.Buf) void {
            self.runner.frames.submitted(buf);
        }
    };

    // -- batched step ---------------------------------------------------

    /// Advance every row one position. The header states the step.
    pub fn stepBatch(self: *Self, rows: []const StepRow) !void {
        return self.stepBatchProbed(rows, probe_mod.NoProbe(Checkpoint){});
    }

    /// `stepBatch` with a probe that sees the checkpoints of the last row and the routes of every
    /// row, after the fence.
    pub fn stepBatchProbed(self: *Self, rows: []const StepRow, probe: anytype) !void {
        comptime probe_mod.assertProbe(@TypeOf(probe), Checkpoint);
        const n_logits = try self.checkStep(rows);
        log.debug("step: {d} rows, slot {d} pos {d}..{d}", .{
            rows.len, rows[0].slot, rows[0].pos, rows[rows.len - 1].pos,
        });
        try self.commands.checkWait();
        self.stageRows(rows);

        const s: fused_layers.Step = .{
            .rows = rows,
            .first_logit = step_row.wantLogitsFirst(rows),
        };
        const active = comptime probe_mod.isActive(@TypeOf(probe));
        const copies: ?fused_layers.ProbeCopies = if (active) try self.probeCopies() else null;
        const copies_ptr: ?*const fused_layers.ProbeCopies = if (copies) |*c| c else null;
        try self.commands.invalidateDecode();
        self.frames.syncHeld(&self.commands.decode.ring);
        const cb = self.commands.cmd_buffer;
        try self.recordInto(cb, &self.commands.prof, s, copies_ptr, true, .batch);
        try self.submitStep(.decode_batch, false);

        const n_floats = @as(usize, n_logits) * self.card.vocab_size;
        @memcpy(self.logits[0..n_floats], self.commands.stage_out.sliceTyped(f32, n_floats));
        self.noteEnds(rows);
        try self.frames.notePicks(@intCast(rows.len), &self.commands.decode.ring);
        if (active) {
            self.deliverProbe(rows, &copies.?, probe);
        }
    }

    // -- prefill --------------------------------------------------------

    /// Consume `tokens` on slot 0 at `pos..` in one step, and return the logits of the last row.
    /// Callers chunk a longer prompt by `prefill_batch_max`.
    pub fn prefillBatch(self: *Self, tokens: []const u32, pos: u32) ![]f32 {
        try self.prefillRows(tokens, pos, .last_row);
        return self.logits[0..self.card.vocab_size];
    }

    /// `prefillBatch` for a chunk that a later chunk of the same prompt follows. It runs no head.
    pub fn prefillBatchNoLogits(self: *Self, tokens: []const u32, pos: u32) !void {
        return self.prefillRows(tokens, pos, .none);
    }

    fn prefillRows(self: *Self, tokens: []const u32, pos: u32, logits: step_row.ChunkLogits) !void {
        assert(tokens.len >= 1);
        if (tokens.len > self.prefill_batch_max) return error.TooManyRows;

        var rows_buf: [rows_max]StepRow = undefined;
        try self.stepBatch(step_row.chunkRows(&rows_buf, tokens, pos, logits));
    }

    // -- profiling ------------------------------------------------------

    /// Run one prefill chunk with GPU timestamps and print a breakdown by op. It changes the KV
    /// and the states as a real prefill does.
    pub fn profilePrefill(
        self: *Self,
        io: std.Io,
        tokens: []const u32,
        start_pos: u32,
        tag: []const u8,
    ) !void {
        assert(tokens.len >= 1);
        if (tokens.len > self.prefill_batch_max) return error.TooManyRows;

        var rows_buf: [rows_max]StepRow = undefined;
        const rows = step_row.chunkRows(&rows_buf, tokens, start_pos, .last_row);
        try self.profileRows(io, rows, .prefill_chunk, "[{t} prefill {s}] b={d}", .{
            self.card.arch, tag, tokens.len,
        });
    }

    /// Run one decode step with GPU timestamps and print a breakdown by op. It changes the KV and
    /// the states as a real step does.
    pub fn profileStep(self: *Self, io: std.Io, token_id: u32, pos: u32, tag: []const u8) !void {
        const rows = [1]StepRow{.{ .slot = 0, .token = token_id, .pos = pos, .want_logits = true }};
        try self.profileRows(io, &rows, .decode, "[{t} decode {s}] pos={d}", .{
            self.card.arch, tag, pos,
        });
    }

    /// Sum the GPU timestamps of every submit from this call to `profileEnd`.
    pub fn profileBegin(self: *Self) !void {
        try self.commands.invalidateDecode();
        try self.commands.beginProfile();
    }

    pub fn profileCancel(self: *Self) void {
        self.commands.cancelProfile();
    }

    pub fn profileEnd(self: *Self, io: std.Io, comptime hdr: []const u8, hdr_args: anytype) !void {
        try self.commands.endProfile(io, hdr, hdr_args);
    }

    fn profileRows(
        self: *Self,
        io: std.Io,
        rows: []const StepRow,
        label: span.GpuLabel,
        comptime hdr: []const u8,
        hdr_args: anytype,
    ) !void {
        const n_logits = try self.checkStep(rows);

        // Raise the timestamps to `phases` for this call. The ring holds no recording after it.
        try self.commands.invalidateDecode();
        self.frames.syncHeld(&self.commands.decode.ring);
        const level = self.commands.prof.level;
        try self.commands.prof.reserve(.phases);
        self.commands.prof.setLevel(.phases);
        defer self.commands.prof.setLevel(level);

        self.stageRows(rows);
        const s: fused_layers.Step = .{
            .rows = rows,
            .first_logit = step_row.wantLogitsFirst(rows),
        };
        const t0 = std.Io.Clock.Timestamp.now(io, .awake);
        try self.recordInto(self.commands.cmd_buffer, &self.commands.prof, s, null, true, .batch);
        const t_rec = std.Io.Clock.Timestamp.now(io, .awake);
        try self.submitStep(label, true);
        const t_wait = std.Io.Clock.Timestamp.now(io, .awake);
        self.noteEnds(rows);
        try self.frames.notePicks(@intCast(rows.len), &self.commands.decode.ring);
        const n_floats = @as(usize, n_logits) * self.card.vocab_size;
        @memcpy(self.logits[0..n_floats], self.commands.stage_out.sliceTyped(f32, n_floats));

        const prof = &self.commands.prof;
        const r = (try prof.collectInto(.qwen4_fused, label, t_rec.raw, t_wait.raw)).?;
        try r.report(io, hdr, hdr_args, time.msBetween(t0, t_rec), time.msBetween(t_rec, t_wait));
    }

    // -- slot state -----------------------------------------------------

    /// Zero the recurrent and engram states of a slot, and refill its history with the eos id,
    /// for a fresh conversation. The KV and the indexer stores need no scrub, because a row reads
    /// only positions and groups that its sequence wrote. No frame table changes.
    pub fn resetSlotState(self: *Self, slot: u32) !void {
        assert(slot < self.n_slots);

        try self.zeroStates(slot);
        @memset(self.slotHistory(self.history, slot), self.hash.eos_id);
        self.next_pos[slot] = 0;
    }

    /// Copy the state of a slot for a session fork: the KV rows of positions `0..pos`, the group
    /// keys below `pos / G`, the open group, and every whole state. A clone at a position other
    /// than the next one of the source returns `error.PositionNotNext`.
    pub fn cloneSlotState(self: *Self, source: u32, target: u32, pos: u32) !void {
        assert(source < self.n_slots);
        assert(target < self.n_slots);
        assert(source != target);
        assert(pos <= self.max_seq);

        if (pos != self.next_pos[source]) return error.PositionNotNext;

        try self.commands.checkWait();
        const cb = self.commands.cmd_buffer;
        const vkd = self.commands.ctx.vkd;
        const copy = fused_commands.copyDeviceToDevice;
        try vkd.resetCommandBuffer(cb, .{});
        try vkd.beginCommandBuffer(cb, &.{ .flags = .{ .one_time_submit_bit = true } });
        if (pos > 0) {
            if (self.kv) |*store| {
                copySlotRows(vkd, cb, store, source, target, pos);
            }
            if (self.group_keys) |*store| {
                copySlotGroups(vkd, cb, store, source, target, pos);
            }
        }

        var index: u32 = 0;
        while (index < self.n_gdn) : (index += 1) {
            const slabs = [2]struct { buffer: vk.Buffer, elems: u32 }{
                .{ .buffer = self.gdn_state.buffer, .elems = self.layout.gdn_state },
                .{ .buffer = self.gdn_conv.buffer, .elems = self.layout.gdn_conv },
            };
            for (slabs) |slab| {
                const bytes = 4 * @as(u64, slab.elems);
                const base = @as(u64, index) * self.n_slots * bytes;
                const from = base + source * bytes;
                copy(vkd, cb, slab.buffer, from, slab.buffer, base + target * bytes, bytes);
            }
        }

        if (self.engram_layer != null) {
            const bytes = 4 * @as(u64, self.layout.engram_conv);
            const buffer = self.engram_conv.buffer;
            copy(vkd, cb, buffer, source * bytes, buffer, target * bytes, bytes);
        }
        try vkd.endCommandBuffer(cb);
        try self.commands.submitWait(.clone);
        const history = self.slotHistory(self.history, source);
        @memcpy(self.slotHistory(self.history, target), history);
        self.next_pos[target] = pos;
    }

    // -- helpers: step --------------------------------------------------

    /// Refuse a row set that a kernel cannot read, and return its logits rows. Each check is a
    /// typed error, because ReleaseFast drops the asserts of `validateRows`, and a bad slot, row
    /// order, or logits count indexes past a host table or a device buffer.
    fn checkStep(self: *const Self, rows: []const StepRow) !u32 {
        assert(rows.len >= 1);
        if (rows.len > self.max_rows) return error.TooManyRows;

        for (rows, 0..) |r, i| {
            if (r.slot >= self.n_slots) return error.SlotOutOfRange;
            if (r.token >= self.card.vocab_size) return error.TokenOutOfRange;
            if (i == 0) continue;

            // The logits rows are a suffix, and the rows of a slot are adjacent and ascending.
            const prev = rows[i - 1];
            if (prev.want_logits and !r.want_logits) return error.RowsOutOfOrder;
            if (prev.slot == r.slot) {
                if (prev.pos + 1 != r.pos) return error.RowsOutOfOrder;
                continue;
            }
            for (rows[0 .. i - 1]) |earlier| {
                if (earlier.slot == r.slot) return error.RowsOutOfOrder;
            }
        }

        const n_logits = try step_row.validateRows(rows, self.n_slots, self.max_rows, self.max_seq);
        // The runner holds no draft state, so a draft row is a typed refusal.
        const run = try step_row.verifyRun(rows, 0);
        assert(run == null);
        if (n_logits > self.logit_rows_max) return error.TooManyRows;

        if (step_row.firstBadStart(rows, self.next_pos)) |i| {
            return self.refuseStart(rows[i].slot, rows[i].pos);
        }

        return n_logits;
    }

    fn refuseStart(self: *const Self, slot: u32, pos: u32) error{PositionNotNext} {
        if (self.next_pos[slot] == state_lost) {
            log.warn("slot {d} lost its state in a failed decode step. Reset the slot", .{slot});
            return error.PositionNotNext;
        }

        log.warn("slot {d} steps at position {d}, but its next position is {d}", .{
            slot, pos, self.next_pos[slot],
        });
        return error.PositionNotNext;
    }

    /// The input row of each step row into the input stage: the embedding of the token, then the
    /// engram entries. The rows of a slot read its history in position order, and the history of
    /// the step lands in `history_next`. The prefault of every row comes before the first read.
    fn stageRows(self: *Self, rows: []const StepRow) void {
        @memcpy(self.history_next, self.history);
        self.indexRows(rows);
        self.prefault.issue();
        self.readRows(rows);
    }

    /// The entry indexes of every row, and the pages of each row that `readRows` reads.
    fn indexRows(self: *Self, rows: []const StepRow) void {
        const e = self.params.engram;
        const heads = e.heads();
        for (rows, 0..) |r, i| {
            self.prefault.addRow(self.embed.*, r.token, self.layout.d);
            const table = self.engram_table orelse continue;
            if (self.engram_layer == null) continue;

            const history = self.slotHistory(self.history_next, r.slot);
            const indexes = self.entry_indexes[i * heads ..][0..heads];
            engram.ngramIds(self.hash, history, r.token, self.ngram_ids);
            engram.entryIndexes(self.hash, self.ngram_ids, indexes);
            engram.advanceHistory(history, r.token);
            for (indexes) |index| {
                self.prefault.addRow(table.*, index, e.entry_width);
            }
        }
    }

    fn readRows(self: *Self, rows: []const StepRow) void {
        const l = self.layout;
        const e = self.params.engram;
        const heads = e.heads();
        const stage = self.commands.stage_in.sliceTyped(f32, rows.len * l.stage_row);
        for (rows, 0..) |r, i| {
            const row = stage[i * l.stage_row ..][0..l.stage_row];
            ops.embedLookup(self.embed.*, r.token, l.d, row[0..l.d]);
            const table = self.engram_table orelse continue;
            if (self.engram_layer == null) continue;

            for (self.entry_indexes[i * heads ..][0..heads], 0..) |index, k| {
                // The table holds every index of the hash, so the read stays inside the map.
                assert(index < table.shape[1]);
                const dst = row[l.d + k * e.entry_width ..][0..e.entry_width];
                ops.embedLookup(table.*, @intCast(index), e.entry_width, dst);
            }
        }
    }

    /// The step of `rows` ended: each slot takes its next position and its history.
    fn noteEnds(self: *Self, rows: []const StepRow) void {
        step_row.noteEnds(rows, self.next_pos);
        for (rows) |r| {
            const next = self.slotHistory(self.history_next, r.slot);
            @memcpy(self.slotHistory(self.history, r.slot), next);
        }
    }

    fn slotHistory(self: *const Self, history: []u32, slot: u32) []u32 {
        const len = self.params.engram.ngram_size - 1;
        return history[@as(usize, slot) * len ..][0..len];
    }

    /// Record the step `s` into `cb` with the timestamps of `prof`. The prologue of the queued
    /// plans comes before the first dispatch, and the copy of the route ids comes last.
    fn recordInto(
        self: *Self,
        cb: vk.CommandBuffer,
        prof: *gpu_profile.GpuProfile,
        s: fused_layers.Step,
        probe: ?*const fused_layers.ProbeCopies,
        one_time: bool,
        at: frame_plans.Held,
    ) !void {
        assert(self.sets_fixed);
        // A batch recording that fails leaves no submit, so its plans go with it.
        errdefer if (at == .batch) self.frames.abandonBatch();
        const vkd = self.commands.ctx.vkd;
        try vkd.resetCommandBuffer(cb, .{});
        try vkd.beginCommandBuffer(cb, &.{ .flags = .{ .one_time_submit_bit = one_time } });
        prof.begin(cb);
        self.frames.recordPlans(cb, at, &self.commands.decode.ring);
        prof.mark(cb, .initOne(.frame_exchange), null);
        const prog = self.program();
        prog.recordStep(cb, prof, s, probe);
        const stage = self.frames.route_stage.buffer;
        fused_layers.recordRouteCopy(&prog, cb, stage, @intCast(s.rows.len));
        prof.end(cb);
        try vkd.endCommandBuffer(cb);
    }

    /// Submit `cmd_buffer` and wait. The tables take the plans of the recording when the queue
    /// took it, and drop them when it did not, also when the step fails.
    fn submitStep(self: *Self, label: span.GpuLabel, comptime untimed: bool) !void {
        const before = self.commands.submits;
        const result = if (untimed)
            self.commands.submitWaitUntimed()
        else
            self.commands.submitWait(label);
        if (self.frames.held) |held| {
            assert(held == .batch);
            if (self.commands.submits != before) {
                self.frames.submitHeld();
            } else {
                self.frames.dropPlans();
            }
        }

        return result;
    }

    fn program(self: *Self) fused_layers.Program {
        return .{
            .ctx = self.commands.ctx,
            .layout = self.layout,
            .card = &self.card,
            .kernels = &self.kernels,
            .scratch = &self.scratch,
            .layers = self.layers,
            .head = &self.head,
            .kv_index = self.kv_index,
            .gdn_index = self.gdn_index,
            .engram_layer = self.engram_layer,
            .kv = if (self.kv) |*s| s else null,
            .group_keys = if (self.group_keys) |*s| s else null,
            .index_on = self.index_on,
            .gdn_state = self.gdn_state.buffer,
            .gdn_conv = self.gdn_conv.buffer,
            .engram_conv = .{
                .buffer = self.engram_conv.buffer,
                .offset = 0,
                .range = self.engram_conv.capacity,
            },
            .rope_freqs = .{
                .buffer = self.rope_freqs.buffer,
                .offset = 0,
                .range = self.rope_freqs.capacity,
            },
            .n_slots = self.n_slots,
            .stage_in = self.commands.stage_in.buffer,
            .stage_out = self.commands.stage_out.buffer,
            .layer_sets = self.layer_sets,
            .shared = &self.shared,
            .decode_group_sets = self.decode_group_sets,
        };
    }

    /// Zero the recurrent and engram states of `slot`, or of every slot, in one submit.
    fn zeroStates(self: *Self, slot: ?u32) !void {
        try self.commands.checkWait();
        const cb = self.commands.cmd_buffer;
        const vkd = self.commands.ctx.vkd;
        const l = self.layout;
        try vkd.resetCommandBuffer(cb, .{});
        try vkd.beginCommandBuffer(cb, &.{ .flags = .{ .one_time_submit_bit = true } });
        if (slot) |s| {
            var index: u32 = 0;
            while (index < self.n_gdn) : (index += 1) {
                const at = @as(u64, index) * self.n_slots + s;
                const state = 4 * @as(u64, l.gdn_state);
                const conv = 4 * @as(u64, l.gdn_conv);
                vkd.cmdFillBuffer(cb, self.gdn_state.buffer, at * state, state, 0);
                vkd.cmdFillBuffer(cb, self.gdn_conv.buffer, at * conv, conv, 0);
            }
            if (self.engram_layer != null) {
                const bytes = 4 * @as(u64, l.engram_conv);
                vkd.cmdFillBuffer(cb, self.engram_conv.buffer, s * bytes, bytes, 0);
            }
        } else {
            // A list entry of zero names group 0, which every sparse row holds. So a list read
            // stays inside the KV of its slot before the first selection writes the list.
            const buffers = [_]*const kernels.DeviceBuffer{
                &self.gdn_state,
                &self.gdn_conv,
                &self.engram_conv,
                self.scratch.bufs.getPtrConst(.index_list),
            };
            for (buffers) |buf| {
                if (buf.capacity == 0) continue;
                vkd.cmdFillBuffer(cb, buf.buffer, 0, buf.capacity, 0);
            }
        }

        try vkd.endCommandBuffer(cb);
        try self.commands.submitWait(.fill);
    }

    // -- helpers: probe -------------------------------------------------

    /// The copy layout of a probed step over the probe stage, which it sizes on first use.
    fn probeCopies(self: *Self) !fused_layers.ProbeCopies {
        var copies: fused_layers.ProbeCopies = .of(self.layout);
        try self.probe_stage.ensure(4 * copies.total);
        copies.stage = self.probe_stage.buffer;
        if (self.probe_values.len == 0) {
            self.probe_values = try self.gpa.alloc(f32, self.layout.state);
        }

        return copies;
    }

    /// Hand the copies of a probed step to `probe` in the checkpoint order of the CPU runner.
    fn deliverProbe(
        self: *Self,
        rows: []const StepRow,
        copies: *const fused_layers.ProbeCopies,
        probe: anytype,
    ) void {
        const l = self.layout;
        const n = rows.len;
        const last = rows[n - 1];
        const stage = self.probe_stage.sliceTyped(f32, copies.total);
        const d = l.d;
        for (rows, 0..) |r, i| {
            const row = self.commands.stage_in.sliceTyped(f32, (i + 1) * l.stage_row);
            probe.floats(.embed, null, r, 0, row[i * l.stage_row ..][0..d]);
        }

        const ids_bytes = std.mem.sliceAsBytes(stage[copies.route_ids_off..]);
        const ids_all = std.mem.bytesAsSlice(u32, ids_bytes);
        var layer: u32 = 0;
        while (layer < l.layers) : (layer += 1) {
            if (self.engram_layer == layer) {
                const before = stage[copies.offsetOf(.engram_before, null)..][0..l.state];
                const after = stage[copies.offsetOf(.engram_after, null)..][0..l.state];
                const added = self.probe_values[0..l.state];
                for (added, after, before) |*o, a, b| {
                    o.* = a - b;
                }
                probe.floats(.engram, layer, last, 0, added);
            }

            const residual: Checkpoint = if (self.kv_index[layer] != null)
                .attn_residual
            else
                .mixer_residual;
            const at = struct {
                fn slice(
                    c: *const fused_layers.ProbeCopies,
                    s: []f32,
                    p: fused_layers.ProbePoint,
                    at_layer: u32,
                    len: u64,
                ) []f32 {
                    return s[c.offsetOf(p, at_layer)..][0..len];
                }
            }.slice;
            probe.floats(.attn_mix, layer, last, 0, at(copies, stage, .attn_mix, layer, d));
            if (self.index_on and self.kv_index[layer] != null) {
                self.deliverSelections(rows, copies, layer, probe);
            }
            probe.floats(.attn_output, layer, last, 0, at(copies, stage, .attn_output, layer, d));
            const mixer = at(copies, stage, .mixer_residual, layer, l.state);
            probe.floats(residual, layer, last, 0, mixer);
            probe.floats(.ffn_mix, layer, last, 0, at(copies, stage, .ffn_mix, layer, d));

            const weights = at(copies, stage, .ffn_route_weights, layer, l.used);
            const logits_at = copies.routeLogitsOf(l, layer);
            for (rows, 0..) |r, i| {
                const logits = stage[logits_at + i * l.router ..][0..l.experts];
                const route = @as(u64, layer) * rows_max + i;
                probe.floats(.ffn_router_logits, layer, r, 0, logits);
                probe.ids(.ffn_expert_ids, layer, r, 0, ids_all[route * l.used ..][0..l.used]);
                if (i + 1 == n) {
                    probe.floats(.ffn_route_weights, layer, r, 0, weights);
                }
            }

            const downs = at(copies, stage, .ffn_down_proj, layer, @as(u64, l.used) * d);
            for (0..l.used) |rank| {
                const part: u32 = @intCast(rank);
                probe.floats(.ffn_down_proj, layer, last, part, downs[rank * d ..][0..d]);
            }

            const sum = self.probe_values[0..d];
            moe.sumExperts(downs, weights, sum);
            probe.floats(.ffn_expert_sum, layer, last, 0, sum);
            probe.floats(.ffn_shexp, layer, last, 0, at(copies, stage, .ffn_shexp, layer, d));
            const ffn = at(copies, stage, .ffn_residual, layer, l.state);
            probe.floats(.ffn_residual, layer, last, 0, ffn);
        }

        const first = step_row.wantLogitsFirst(rows);
        if (first == n) return;

        probe.floats(.final_norm, null, last, 0, stage[copies.final_norm_off..][0..d]);
        const vocab = self.card.vocab_size;
        for (rows[first..], 0..) |r, j| {
            probe.floats(.logits, null, r, 0, self.logits[j * vocab ..][0..vocab]);
        }
    }

    /// Hand the selection list of each sparse row of an attention layer to `probe`: the picked
    /// groups, then the open group.
    fn deliverSelections(
        self: *Self,
        rows: []const StepRow,
        copies: *const fused_layers.ProbeCopies,
        layer: u32,
        probe: anytype,
    ) void {
        const shape = self.layout.index;
        const stride = self.layout.index_list;
        const stage = self.probe_stage.sliceTyped(u32, copies.total);
        const lists = stage[copies.offsetOf(.attn_selection, layer)..][0 .. rows.len * stride];
        for (rows, 0..) |r, i| {
            const count = r.pos + 1;
            if (shape.isDense(count)) continue;

            const entries = shape.picked(count) + @intFromBool(count % shape.group != 0);
            probe.ids(.attn_selection, layer, r, 0, lists[i * stride ..][0..entries]);
        }
    }

    // -- expert frames --------------------------------------------------

    /// The boot fill of the expert frames, for the fill line of the boot.
    pub fn framesFill(self: *const Self) FramesFill {
        return self.fill;
    }

    /// The sum of the counters of every layer.
    pub fn framesTotal(self: *const Self) ?FrameCounters {
        return self.frames.total();
    }

    /// Write the counters of the expert frames to `w`: the sum, then one line per layer. The
    /// caller owns the stream and flushes it.
    pub fn printFrames(self: *const Self, w: *std.Io.Writer) !void {
        try self.frames.print(w);
    }

    /// Drop the ring recordings and the pending plans, then read every frame and every frame
    /// table back against `source.part(layer, part, expert)`. For tests, between steps.
    pub fn scrubFrames(self: *Self, source: anytype) !frame_store.Scrub {
        const f = &self.frames;
        try self.commands.invalidateDecode();
        f.syncHeld(&self.commands.decode.ring);
        assert(f.held == null);
        return f.store.scrub(f.tables, source);
    }

    /// The ring buffer of the decode command buffer `cb`.
    fn ringBuf(self: *const Self, cb: vk.CommandBuffer) record_ring.Buf {
        const cbs = self.commands.decode.cbs;
        assert(cb == cbs[0] or cb == cbs[1]);
        return if (cb == cbs[0]) .a else .b;
    }

    fn initFrames(self: *Self, fs: frame_plans.FramesSetup) !void {
        const gpa = self.gpa;
        const ctx = self.commands.ctx;
        const m = self.card.moe.?;
        var store: frame_store.FrameStore = try .init(gpa, ctx, .{
            .experts = m.experts,
            .plan = fs.frame_plan,
            .spare_frames = fs.option.spare_frames,
            .layers = fs.strides,
        });
        errdefer store.deinit();

        // Route slot l of the route stage holds the ids of layer l.
        const route_layers = try self.arena.allocator().alloc(u32, self.card.n_layers);
        for (route_layers, 0..) |*layer, i| {
            layer.* = @intCast(i);
        }
        const config: frame_plans.Config = .{
            .option = fs.option,
            .experts = m.experts,
            .dev = fs.frame_plan.dev,
            .picks = m.experts_used,
            .route_layers = route_layers,
            .stage_rows = rows_max,
            .step_rows_max = self.max_rows,
        };
        var route_stage: kernels.HostBuffer = .{ .ctx = ctx };
        errdefer route_stage.deinit();
        try route_stage.ensure(config.stageBytes());
        self.frames = try .init(gpa, store, route_stage, config);
        assert(self.frames.tables.len == self.card.n_layers);
    }

    // -- helpers: init --------------------------------------------------

    fn allocStates(self: *Self) !void {
        const l = self.layout;
        const slabs = @as(u64, self.n_gdn) * self.n_slots;
        try self.gdn_state.ensure(4 * slabs * l.gdn_state);
        try self.gdn_conv.ensure(4 * slabs * l.gdn_conv);
        try self.engram_conv.ensure(engramConvBytes(l));
        const half = self.card.rope_dim_count / 2;
        try self.rope_freqs.ensure(@as(u64, half) * @sizeOf(f32));
        @memset(self.rope_freqs.sliceTyped(f32, half), 1.0);
    }

    fn deinitStates(self: *Self) void {
        self.rope_freqs.deinit();
        self.engram_conv.deinit();
        self.gdn_conv.deinit();
        self.gdn_state.deinit();
    }

    fn allocHost(self: *Self) !void {
        const gpa = self.gpa;
        const l = self.layout;
        const e = self.params.engram;
        const logits_elems = @as(usize, self.logit_rows_max) * self.card.vocab_size;
        const stage_in = @as(u64, rows_max) * l.stage_row * @sizeOf(f32);
        try self.commands.allocStages(stage_in, logits_elems * @sizeOf(f32));
        self.logits = try gpa.alloc(f32, logits_elems);
        self.next_pos = try gpa.alloc(u32, self.n_slots);
        @memset(self.next_pos, 0);
        const history_len = @as(usize, self.n_slots) * (e.ngram_size - 1);
        self.history = try gpa.alloc(u32, history_len);
        @memset(self.history, self.hash.eos_id);
        self.history_next = try gpa.alloc(u32, history_len);
        self.ngram_ids = try gpa.alloc(u32, e.ngram_size);
        self.entry_indexes = try gpa.alloc(u64, @as(usize, rows_max) * e.heads());
        self.prefault = try .init(gpa, @as(usize, rows_max) * (e.heads() + 1));
        self.layers = try gpa.alloc(upload.LayerWeights, self.card.n_layers);
        @memset(self.layers, .{});
        self.layer_sets = try gpa.alloc(fused_layers.LayerSets, self.card.n_layers);
        @memset(self.layer_sets, .{});
    }

    fn freeHost(self: *Self) void {
        const gpa = self.gpa;
        gpa.free(self.probe_values);
        gpa.free(self.layer_sets);
        gpa.free(self.layers);
        self.prefault.deinit(gpa);
        gpa.free(self.entry_indexes);
        gpa.free(self.ngram_ids);
        gpa.free(self.history_next);
        gpa.free(self.history);
        gpa.free(self.next_pos);
        gpa.free(self.logits);
    }

    /// Size the arenas in a dry run of the walk, then upload every resident weight through one
    /// stage and fill every frame from the file.
    fn uploadWeights(self: *Self, loaded: *const loader.Loaded) !void {
        const ctx = self.commands.ctx;
        const largest = try upload.planArenas(&self.memory, &self.card, loaded.tensors);
        const bytes = gpu_weights.stageBytes(
            .{ .small = largest.small, .quants = largest.quants },
            self.commands.swap_chunk_bytes,
        );
        var stage: kernels.UploadStage = .init(ctx);
        // A failed upload wait can leave a copy that reads the stage pending.
        defer if (kernels.drainStaging(ctx)) stage.deinit();
        try stage.ensure(bytes.small, bytes.quants);

        const f = &self.frames;
        var sink: upload.UploadSink = .{
            .ctx = ctx,
            .gpa = self.gpa,
            .memory = &self.memory,
            .stage = &stage,
            .layers = self.layers,
            .head = &self.head,
            .frames = .{ .store = &f.store, .tables = f.tables },
        };
        defer sink.deinit();
        try upload.walk(&self.card, loaded.tensors, &sink);
        try f.store.finishFill(f.tables);
        const homes = try upload.homeBytes(&self.card, loaded.tensors);
        self.memory.assertFull(homes.resident);
        assert(sink.fill_bytes == homes.on_demand);
        const ns_per_s: f64 = std.time.ns_per_s;
        self.fill = .{
            .bytes = sink.fill_bytes,
            .seconds = @as(f64, @floatFromInt(sink.fill_ns)) / ns_per_s,
        };
        if (sink.past_range > 0) {
            log.info("{d} weight views pass the reported storage range", .{sink.past_range});
        }
    }

    /// Count the sets, make the pool at its exact size, then make every set.
    fn createSets(self: *Self) !void {
        const ctx = self.commands.ctx;
        const p = self.program();
        var counter: fused_layers.Binder = .{ .ctx = ctx, .pool = .null_handle };
        try p.bindAll(&counter);
        self.desc_pool = try fused_layers.Binder.createPool(ctx, &counter);
        errdefer ctx.vkd.destroyDescriptorPool(ctx.device, self.desc_pool, null);
        var binder: fused_layers.Binder = .{ .ctx = ctx, .pool = self.desc_pool };
        try p.bindAll(&binder);
        assert(binder.sets == counter.sets);
        assert(binder.descriptors == counter.descriptors);
        const counts = .{ binder.sets, binder.descriptors };
        log.debug("qwen4 fused runner: {d} sets, {d} descriptors", counts);
    }
};

pub const FrameCounters = frame_plans.FrameCounters;

/// The layer numbering of a card: the KV region of each attention layer and the slab of each GDN
/// layer.
const LayerTables = struct {
    kv_index: []?u32,
    gdn_index: []?u32,
    n_attn: u32,
    n_gdn: u32,
};

/// The shapes of the stores that grow with the window: the KV regions, and the indexer stores.
/// Null: the card holds no attention layer.
const Stores = struct {
    kv: ?kv_index.Layout = null,
    keys: ?kernels.GroupKeyStore.Shape = null,
};

// -- helpers ----------------------------------------------------------------

fn layerTables(arena: Allocator, card: *const loader.ModelCard) Allocator.Error!LayerTables {
    const q = card.qwen4.?;
    var out: LayerTables = .{
        .kv_index = try arena.alloc(?u32, card.n_layers),
        .gdn_index = try arena.alloc(?u32, card.n_layers),
        .n_attn = 0,
        .n_gdn = 0,
    };
    for (out.kv_index, out.gdn_index, 0..) |*ki, *gi, layer| {
        ki.* = null;
        gi.* = null;
        if (q.isAttention(@intCast(layer))) {
            ki.* = out.n_attn;
            out.n_attn += 1;
        } else {
            gi.* = out.n_gdn;
            out.n_gdn += 1;
        }
    }

    assert(out.n_attn + out.n_gdn == card.n_layers);
    return out;
}

/// Refuse a card whose head shapes a device kernel cannot take. A file value can break each
/// rule, so each one is a typed error here, before any allocation, in every build mode.
fn checkCard(card: *const loader.ModelCard, kv_dtype: dtype.KvDtype) !void {
    const g = card.gdn.?;
    const kv = card.n_kv_heads * card.head_dim;
    const rules = [_]struct { ok: bool, text: []const u8 }{
        .{
            .ok = card.head_dim == limits.qwen_qk_head_dim,
            .text = "an attention head must be 256 wide",
        },
        .{
            .ok = g.group_count >= 1 and g.time_step_rank % g.group_count == 0 and
                g.time_step_rank / g.group_count <= limits.gdn_max_v_per_k,
            .text = "the GDN value heads must be 1 to 8 whole multiples of the key heads",
        },
        .{
            .ok = card.rope_dim_count >= 2 and card.rope_dim_count <= card.head_dim,
            .text = "the rotated lanes must fit a head",
        },
        .{ .ok = kv_dtype == .f32 or kv % 2 == 0, .text = "an f16 KV row must hold whole words" },
        .{ .ok = card.n_layers <= limits.max_layers, .text = "too many layers" },
    };
    for (rules) |rule| {
        if (rule.ok) continue;
        refuse("the fused GPU runner cannot run this file: {s}", .{rule.text});
        return error.ModelShapeUnsupported;
    }

    try kernels.gated_residual.guardShape(.{
        .d = card.embedding_length,
        .streams = card.qwen4.?.streams,
        .rank = card.qwen4.?.mix_rank,
    });
}

/// Refuse a KV layout, an indexer store, or a step buffer past the device limits, before the
/// first allocation.
fn checkPlan(
    ctx: *const vulkan_ctx.Context,
    card: *const loader.ModelCard,
    layout: Layout,
    options: Qwen4FusedRunner.Options,
    n_attn: u32,
) !Stores {
    const kv_plan = options.plan;
    var out: Stores = .{};
    if (n_attn > 0) {
        const l: kv_index.Layout = .init(
            kv_plan.n_slots,
            kv_plan.window,
            layout.kv,
            n_attn,
            options.kv_dtype,
        );
        try ctx.guardKvLayout(l);
        out.kv = l;

        const keys: kernels.GroupKeyStore.Shape = .{
            .n_slots = kv_plan.n_slots,
            .window = kv_plan.window,
            .n_layers = n_attn,
            .key_width = layout.index.key_width,
            .group = layout.index.group,
        };
        const verdict = keys.fits(ctx.buffer_limits);
        if (verdict != .fits) {
            const limit = kv_index.limitOf(verdict, ctx.buffer_limits);
            refuse("the group keys of {d} slots x {d} positions pass the {s} of {d} {t}. Lower " ++
                "--max-seq", .{ keys.n_slots, keys.window, limit.name, limit.value, limit.unit });
            return error.KvRegionPastDeviceLimit;
        }
        out.keys = keys;
    }

    // The kernels index the scratch rows and the states with 32-bit products.
    try ctx.guardAttnSplitScratch(.init(card.n_heads, card.head_dim, denseBound(card)));
    try ctx.guardStepBuffer("streams", rows_max, layout.state);
    try ctx.guardStepBuffer("GDN projections", rows_max, layout.qkv_gate);
    try ctx.guardStepBuffer("attention projections", rows_max, layout.q_gate);
    try ctx.guardStepBuffer("routes", layout.layers * rows_max, layout.used);
    try ctx.guardStepBuffer("expert activations", rows_max * layout.used, layout.ffn);
    try ctx.guardStepBuffer("expert outputs", rows_max * layout.used, layout.d);
    try ctx.guardStepBuffer("GDN states", kv_plan.n_slots, layout.gdn_state);
    try ctx.guardStepBuffer("engram states", Qwen4FusedRunner.engram_slots, layout.engram_conv);
    return out;
}

/// True when `window` passes the dense bound of the card, so each attention layer runs the
/// indexer. A card whose indexer no device kernel takes holds the dense bound at most: the line
/// names the two flags that run it.
fn indexOn(card: *const loader.ModelCard, window: u32) error{ContextPastDenseBound}!bool {
    const ix = card.qwen4.?.indexer;
    const bound = gated_attention.denseMaxPositions(ix.budget, ix.group);
    if (window <= bound) return false;

    const shape: indexer.Shape = .{
        .heads = ix.heads,
        .key_width = ix.key_width,
        .budget = ix.budget,
        .group = ix.group,
    };
    // Only the split pass of the attention reads a selection, so the budget must pass one split.
    const fits = kernels.indexer.shapeFits(shape) and attn_split.usesSplit(ix.budget) and
        card.rope_dim_count <= ix.key_width;
    if (fits) return true;

    refuse("the GPU indexer takes {d} heads of {d} values and a budget past {d} positions. " ++
        "The model has {d} heads of {d} and a budget of {d}, so the GPU runner holds at most " ++
        "{d} positions of it, and the request needs {d}. Lower --max-seq to {d}, or add " ++
        "--gpu-layers 0 to run on the CPU", .{
        kernels.indexer.heads, kernels.indexer.key_width, limits.attn_split_len,
        ix.heads,              ix.key_width,              ix.budget,
        bound,                 window,                    bound,
    });
    return error.ContextPastDenseBound;
}

/// The dense bound of the card, which sizes the split records of the attention.
fn denseBound(card: *const loader.ModelCard) u32 {
    const ix = card.qwen4.?.indexer;
    return gated_attention.denseMaxPositions(ix.budget, ix.group);
}

/// The frame plan of `option` on the file, or the typed refusal with one line.
fn framesSetup(
    arena: Allocator,
    ctx: *const vulkan_ctx.Context,
    loaded: *const loader.Loaded,
    option: frame_plans.FramesOption,
) !frame_plans.FramesSetup {
    const card = &loaded.card;
    const m = card.moe.?;
    const shapes = try arena.alloc(upload.FrameShape, card.n_layers);
    try upload.frameShapes(card, loaded.tensors, shapes);
    const strides = try arena.alloc([]const u64, card.n_layers);
    for (shapes, strides) |*shape, *parts| {
        parts.* = shape.parts();
    }

    const homes = try upload.homeBytes(card, loaded.tensors);
    return frame_plans.framesSetup(arena, ctx, .{
        .option = option,
        .experts = m.experts,
        .picks = m.experts_used,
        .strides = strides,
        .resident = homes.resident,
        .family_policy = Qwen4FusedRunner.frames_policy,
    });
}

/// The K-quants that the expert tensors of the file hold.
fn expertNeeds(arena: Allocator, loaded: *const loader.Loaded) !fused_layers.Needs {
    const card = &loaded.card;
    const shapes = try arena.alloc(upload.FrameShape, card.n_layers);
    try upload.frameShapes(card, loaded.tensors, shapes);
    var needs: fused_layers.Needs = .{};
    for (shapes) |shape| {
        needs.gate_up.insert(shape.gate_up);
        needs.down.insert(shape.down);
    }

    return needs;
}

/// The device bytes that init allocates, for the VRAM preflight. The GDN slabs and the open
/// groups are the fixed state of a slot, and the KV regions and the group keys grow with the
/// window.
fn vramOf(
    loaded: *const loader.Loaded,
    layout: Layout,
    plan: kv_budget.KvPlan,
    kv_dtype: dtype.KvDtype,
    stores: Stores,
    n_gdn: u32,
) upload.Error!fused_commands.VramPreflight {
    const R = Qwen4FusedRunner;
    const card = loaded.card;
    const rows_bytes: u64 = if (stores.kv) |l| l.totalBytes() else 0;
    const keys_bytes: u64 = if (stores.keys) |k| k.keysBytes() else 0;
    const open_bytes: u64 = if (stores.keys) |k| k.openBytes() else 0;
    const kv_bytes = rows_bytes + keys_bytes;
    const slab_bytes = 4 * (@as(u64, layout.gdn_state) + layout.gdn_conv);
    const fixed = slab_bytes * n_gdn * plan.n_slots + open_bytes;
    const cost = R.kvCostModel(card, kv_dtype);
    assert(cost.kv_bytes_per_token * plan.window * plan.n_slots == kv_bytes);
    assert(cost.fixed_state_bytes_per_slot * plan.n_slots == fixed);
    return .{
        .weights = try R.weightsVramBytes(loaded),
        .kv = kv_bytes,
        .recurrent_state = fixed,
        .logits = R.logitsVramBytes(layout.vocab, @min(plan.n_slots, plan.n_streams + 1)),
        .scratch = R.scratchVramBytes(card, kv_dtype),
        .cost = cost,
        .n_slots = plan.n_slots,
        .window = plan.window,
    };
}

fn engramConvBytes(layout: Layout) u64 {
    return 4 * @as(u64, Qwen4FusedRunner.engram_slots) * layout.engram_conv;
}

/// Copy the first `rows` KV rows of `source` into `target`, in every region of `store`.
fn copySlotRows(
    vkd: vk.DeviceWrapper,
    cb: vk.CommandBuffer,
    store: *const kernels.KvStore,
    source: u32,
    target: u32,
    rows: u32,
) void {
    assert(rows >= 1);
    const bytes = @as(u64, rows) * store.layout.rowBytes();
    var index: u32 = 0;
    while (index < store.layout.n_layers) : (index += 1) {
        for ([_]kv_index.KvKind{ .k, .v }) |t| {
            const from = store.rowAt(index, t, source, 0);
            const to = store.rowAt(index, t, target, 0);
            const copy = fused_commands.copyDeviceToDevice;
            copy(vkd, cb, from.buffer, from.offset, to.buffer, to.offset, bytes);
        }
    }
}

/// Copy the group keys of the first `pos` positions and the entries of the open group of
/// `source` into `target`, in every layer of `store`.
fn copySlotGroups(
    vkd: vk.DeviceWrapper,
    cb: vk.CommandBuffer,
    store: *const kernels.GroupKeyStore,
    source: u32,
    target: u32,
    pos: u32,
) void {
    assert(pos >= 1);
    assert(source != target);
    const shape = store.shape;
    const key_bytes = 4 * @as(u64, shape.key_width);
    const closed = pos / shape.group;
    const open = pos % shape.group;
    const copy = fused_commands.copyDeviceToDevice;
    var layer: u32 = 0;
    while (layer < shape.n_layers) : (layer += 1) {
        if (closed > 0) {
            const from = store.keyAt(layer, source, 0);
            const to = store.keyAt(layer, target, 0);
            copy(vkd, cb, from.buffer, from.offset, to.buffer, to.offset, closed * key_bytes);
        }
        if (open > 0) {
            const from = store.openAt(layer, source, 0);
            const to = store.openAt(layer, target, 0);
            copy(vkd, cb, from.buffer, from.offset, to.buffer, to.offset, open * key_bytes);
        }
    }
}

/// Log a refusal line at the level of `refusal_level`.
fn refuse(comptime fmt: []const u8, args: anytype) void {
    switch (refusal_level) {
        .err => log.err(fmt, args),
        else => log.debug(fmt, args),
    }
}

// -- tests ------------------------------------------------------------------

const testing = std.testing;
const runner_surface = @import("../runner_surface.zig");
const test_gguf = @import("../testing/test_gguf.zig");

test {
    _ = upload;
    _ = fused_layers;
}

test "Qwen4FusedRunner: the surface of a runner with recurrent state" {
    comptime runner_surface.requireSurface(Qwen4FusedRunner, kv_budget.KvPlan);
    comptime runner_surface.requireRecurrentState(Qwen4FusedRunner);
}

test "Qwen4FusedRunner: the scratch figure holds the step buffers and the engram conv state" {
    const card = test_gguf.qwen4DeviceCard();
    const layout: Layout = .of(&card, .f32, 1);
    const bytes = Qwen4FusedRunner.scratchVramBytes(card, .f32);
    const conv = 4 * @as(u64, Qwen4FusedRunner.engram_slots) * layout.engram_conv;
    try testing.expect(layout.engram_conv > 0);
    try testing.expectEqual(fused_layers.scratchBytes(layout) + conv, bytes);
}

test "layerTables: the device-shaped card numbers 2 attention layers and 4 GDN layers" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const card = test_gguf.qwen4DeviceCard();
    const tables = try layerTables(arena_state.allocator(), &card);
    try testing.expectEqual(@as(u32, 2), tables.n_attn);
    try testing.expectEqual(@as(u32, 4), tables.n_gdn);
    try testing.expectEqual(@as(?u32, 0), tables.kv_index[2]);
    try testing.expectEqual(@as(?u32, 1), tables.kv_index[5]);
    try testing.expectEqual(@as(?u32, 3), tables.gdn_index[4]);
}

test "expert_frames: the Qwen4 policy replays a route sequence to its known counters" {
    const experts = 16;
    const dev = 8;
    const steps = 300;
    const picks_per_step = 4;
    const option: Qwen4FusedRunner.FramesOption = .{ .budget = .{ .device_frames = dev } };
    var t: expert_frames.ExpertFrames = try .init(testing.allocator, .{
        .experts = experts,
        .frames = experts,
        .dev = dev,
        .protocol = .read_through,
        .policy = Qwen4FusedRunner.frames_policy,
        .exchange_budget = option.spare_frames,
        .row_picks = picks_per_step,
    });
    defer t.deinit(testing.allocator);

    var made: [experts]expert_frames.Pair = undefined;
    var copy_buf: [3][experts]expert_frames.FrameCopy = undefined;
    var x: u64 = 2;
    var host_reads: u64 = 0;
    var deferred: u64 = 0;
    for (0..steps) |step| {
        // The first half favors experts 8 to 13 and the second half 2 to 7, so the keys age out.
        const base: u64 = if (step < steps / 2) 8 else 2;
        var picks: [picks_per_step]u32 = undefined;
        var n: usize = 0;
        var draws: u32 = 0;
        while (n < picks_per_step) : (draws += 1) {
            assert(draws < 64);
            x = x *% 6364136223846793005 +% 1442695040888963407;
            const r = x >> 33;
            const e: u32 = @intCast(if ((r >> 8) % 4 == 0) r % experts else base + r % 6);
            if (std.mem.indexOfScalar(u32, picks[0..n], e) == null) {
                picks[n] = e;
                n += 1;
            }
        }

        host_reads += t.misses(&picks);
        t.touch(&picks);
        const plan = t.planExchanges(&picks, &made);
        deferred += plan.deferred();
        _ = try t.record(plan, .{
            .victims_to_spare = &copy_buf[0],
            .host_to_device = &copy_buf[1],
            .spare_to_host = &copy_buf[2],
        });
        try t.submit();
    }

    var device: u32 = 0;
    for (0..experts) |e| {
        if (t.onDevice(@intCast(e))) {
            device |= @as(u32, 1) << @intCast(e);
        }
    }

    // Margin 2, half-life 64, or the defaults of the control unit give other counters here.
    try testing.expectEqual(@as(u64, 609), host_reads);
    try testing.expectEqual(@as(u64, 10), t.counters.exchanges);
    try testing.expectEqual(@as(u64, 599), deferred);
    try testing.expectEqual(@as(u32, 0x7f08), device);
}
