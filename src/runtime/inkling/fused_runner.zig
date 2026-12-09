//! `InklingFusedRunner` runs the forward pass of an Inkling-2 file on the device over a bounded
//! set of slots, one command buffer per step. It owns the device weights, the KV regions, the
//! conv states, the scratch, and the sets of every visit. `fused_visit.zig` holds the order of
//! the device step, and `fused_upload.zig` holds the walk over the weights.
//!
//! Device layer. The runner calls the shared device code of the fused runners: `FusedCommands`
//! for the command buffer, the decode ring, the stages, and the profile, `WeightMemory` for the
//! arenas, the shared matmul rule for the Q8_0 matrices and the F32 router, and `KvStore` for the
//! KV regions. The family-free parts of `FusedRunner` stay as they are.
//!
//! Slots. A slot holds, for each visit, a KV region and a conv state, as on the CPU runner. A
//! global visit keeps a KV row per position of the window. A window visit keeps a ring of
//! `ring_rows` KV rows, and position p sits at row `p mod ring_rows`. A slot steps only at its
//! next position, and any other start returns `error.PositionNotNext`. A decode step that fails
//! after its submit leaves the host behind the device, so the slot refuses every start until
//! `resetSlotState`.
//!
//! Ring rule. A step of B rows of one slot that starts at position s writes positions
//! `s..s+B-1`, and its rows read positions down to `s - W + 1`. With `ring_rows >= W - 1 + B`,
//! no write of the step lands on a row that a row of the step reads. The default ring is the ring
//! of the KV planner, `W - 1 + limits.step_rows_max` rows.
//!
//! Decode. `step` records one row through the decode ring of `FusedCommands`, so the record of
//! the next position runs beside the device. A recording reads its row table from its own
//! command stream, and every other submit invalidates the ring first.
//!
//! Probe. `stepBatchProbed` with an active probe records copies of the checkpoints of the last
//! row, and the routes of every row and visit, into a host stage. After the fence it hands them
//! to the probe in the order of the CPU runner. A product step takes `NoProbe` and records no
//! copy.
//!
//! Rows. A row of `stepBatch` names a slot below `n_slots` and a token of the vocabulary. The
//! rows of one slot are adjacent and at ascending positions, and the rows that want logits are
//! a suffix of at most `logitRowsMax` rows. A row set that breaks the rule is a typed refusal in
//! every build mode, before any record, and it changes no state.
//!
//! Preflight. Init refuses a file that a device kernel cannot read, a plan past the device
//! limits, and a plan past the live device-local budget, each with a typed error and one line,
//! before the first device allocation. The boot measures the weights with the same walk, so a
//! weight that no device kernel reads is the same typed refusal there.
//!
//! Expert frames. With `Options.frames` the expert matrices live in the frames of a `FrameStore`,
//! and one `ExpertFrames` table per layer is the control unit. The default is off, and then no
//! code below touches a table. A step records the prologue of the queued plans before its first
//! dispatch, and the route ids of each visit into a host stage at its end. After the fence the
//! host records the picks with `touch`, and `planExchanges` queues the plan of each layer.
//!
//! Pending plans. The ring records step t+1 while step t runs, so the plan from the picks of step
//! t rides in the prologue of step t+2. `held` names the recording that holds the pending plans.
//! The ring hook `submitted` gives them to the tables when the queue takes that recording. A
//! recording that the ring drops, resets, or never ends leaves `held` stale, and `syncHeld` then
//! invalidates the tables and drops the queued plans made on them. So no plan of another epoch
//! and no second pending plan reaches `record`. A batch step resolves its plans before it returns:
//! the tables submit when `FusedCommands.submits` moved, and invalidate when it did not.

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
const span = @import("../../core/span.zig");
const step_stats = @import("../../core/step_stats.zig");
const time = @import("../../core/utils/time.zig");
const core_log = @import("../../core/utils/log.zig");
const loader = @import("../../io/gguf/loader.zig");
const inkling = @import("../../ops/inkling.zig");
const q8_input = @import("../../ops/q8_input.zig");
const step_row = @import("../step_row.zig");
const tensor_lookup = @import("../tensor_lookup.zig");
const fused_commands = @import("../gpu/fused_commands.zig");
const gpu_weights = @import("../gpu/fused_weights.zig");
const visits = @import("visits.zig");
const weights_mod = @import("weights.zig");
const probe_mod = @import("../probe.zig");
const Checkpoint = @import("checkpoint.zig").Checkpoint;
const fused_visit = @import("fused_visit.zig");
const upload = @import("fused_upload.zig");
const expert_frames = @import("../../core/expert_frames.zig");
const frame_store = @import("../gpu/frame_store.zig");
const record_ring = @import("../../core/record_ring.zig");

const ops = @import("../cpu_ops.zig").ops;

const Allocator = std.mem.Allocator;
const ExpertFrames = expert_frames.ExpertFrames;
const VramPreflight = fused_commands.VramPreflight;
const StepRow = step_row.StepRow;
const StepRowRecord = kernels.StepRowRecord;
const Layout = fused_visit.Layout;
const rows_max = fused_visit.rows_max;

/// The next position of a slot after a failed decode step. No position equals it, so every start
/// refuses until a reset.
const state_lost: u32 = std.math.maxInt(u32);
const assert = std.debug.assert;

const log = std.log.scoped(.runner);

/// The test runner fails a test that logs an error, and a refusal test expects these lines.
const refusal_level: std.log.Level = if (builtin.is_test) .debug else .err;

comptime {
    if (!build_options.use_vulkan) {
        @compileError("runtime/inkling/fused_runner.zig was included in a non-vulkan build.");
    }
}

// -- types ------------------------------------------------------------------

/// The forward-pass state of an Inkling-2 file on the device over `n_slots` slots.
pub const InklingFusedRunner = struct {
    const Self = @This();

    gpa: Allocator,
    /// The command buffer, the decode ring, the stages, the profile, and the decode host times.
    commands: fused_commands.FusedCommands,
    card: loader.ModelCard,
    params: loader.InklingParams,
    /// The plan and its slices, in the arena of the runner.
    arena: std.heap.ArenaAllocator,
    plan: visits.VisitPlan,
    layout: Layout,
    kv_dtype: dtype.KvDtype,
    n_slots: u32,
    max_seq: u32,
    /// The KV rows of each window region. The header states the ring rule.
    ring_rows: u32,
    /// The most rows of one step.
    max_rows: u32,
    /// The most rows of one prefill chunk, the rows of one step.
    prefill_batch_max: u32,
    /// The most logits rows of one call.
    logit_rows_max: u32,
    /// The token table, which the host reads for the embedding of each row.
    embed: *const Tensor,

    kernels: fused_visit.Kernels,
    scratch: fused_visit.Scratch,
    memory: gpu_weights.WeightMemory,
    layers: []upload.LayerWeights,
    head: upload.HeadWeights,
    /// The conv state of each (slot, visit), at `(slot * visits + visit) * layout.conv`.
    conv: kernels.DeviceBuffer,
    global_kv: ?kernels.KvStore,
    window_kv: ?kernels.KvStore,
    desc_pool: vk.DescriptorPool,
    visit_sets: []fused_visit.VisitSets,
    shared: fused_visit.SharedSets,
    /// True after init binds the last set. A ring recording stays valid only while no set changes.
    sets_fixed: bool,

    /// The position that the next step of each slot must start at.
    next_pos: []u32,
    /// The compact logits rows of the last call.
    logits: []f32,
    /// The host stage of a probed step, sized at its first use.
    probe_stage: kernels.HostBuffer,
    /// The f32 form of a KV row of the probe, for an f16 region.
    probe_kv: []f32,
    /// The position whose decode record fails, so a test can fail a record after a submit.
    fail_record_at: if (builtin.is_test) ?u32 else void,
    /// The expert frames and their tables. Null: the expert matrices are resident.
    frames: ?Frames,

    /// A reused slot inherits the conv states of the previous conversation unless it is reset.
    pub const has_recurrent_state: bool = true;

    pub const prefill_rows_max: u32 = rows_max;

    /// What `initOptions` takes beside the context and the model.
    pub const Options = struct {
        plan: kv_budget.KvPlan,
        kv_dtype: dtype.KvDtype,
        /// The most rows of one step, at most `prefill_rows_max`.
        max_rows: u32 = rows_max,
        /// The KV rows of each window region. Null: the planner size of the header. A test ring
        /// differs from the plan on purpose, so the VRAM preflight skips such a runner.
        ring_rows: ?u32 = null,
        /// Null: the expert matrices are resident.
        frames: ?FramesOption = null,
    };

    /// How init sizes the expert frames.
    pub const FramesOption = struct {
        budget: FramesBudget,
        /// The spare frames of each size class, and the most exchanges of one layer per step.
        spare_frames: u32 = 8,
        policy: expert_frames.Policy = .{},
    };

    pub const FramesBudget = union(enum) {
        /// Exactly this many device frames per layer, and a host frame for each other expert.
        device_frames: u32,
        /// The byte budgets of `planFrames`: device memory and host-visible memory.
        bytes: struct { device: u64, host: u64 },
    };

    pub const FramesError = frame_store.PlanError || error{FramesPastExperts};

    pub const StepError = step_row.Error || RowError || error{PositionNotNext};

    /// The refusals of a row set that the kernels cannot read. The header states the row rule of
    /// `stepBatch`.
    pub const RowError = error{ SlotOutOfRange, TokenOutOfRange, RowsOutOfOrder, TooManyRows };

    // -- budgets --------------------------------------------------------

    /// What one KV slot costs on this model. The planner states the size, so the CLI reads the
    /// same figure before a runner exists.
    pub fn kvCostModel(card: loader.ModelCard, kv_dtype: dtype.KvDtype) kv_budget.KvCostModel {
        assert(card.arch == .inkling2_loop);
        return kv_budget.costModel(card.kvShape(), kv_dtype);
    }

    /// The device bytes of the scratch of a step. The KV dtype moves no scratch buffer, because
    /// the prep writes the KV rows of the dtype in place.
    pub fn scratchVramBytes(card: loader.ModelCard, kv_dtype: dtype.KvDtype) u64 {
        _ = kv_dtype;
        const layout: Layout = .of(&card, visits.depthCount(&card), 1);
        return fused_visit.scratchBytes(layout);
    }

    /// The device bytes of every weight that init uploads. The token table stays on the host. A
    /// weight that no device kernel reads is the typed refusal of the upload guard.
    pub fn weightsVramBytes(loaded: *const loader.Loaded) upload.Error!u64 {
        return upload.weightBytes(&loaded.card, loaded.tensors);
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

    /// The runner of the plan. The flag resolution has gated `kv_dtype` against the model.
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
        // Refuse a file that a device kernel cannot read.
        const card = loaded.card;
        try weights_mod.checkWeights(&card, loaded.tensors);
        try upload.guard(&card, loaded.tensors);
        const k = card.inkling.?;
        const kv_plan = options.plan;
        assert(kv_plan.n_slots >= 1);
        assert(kv_plan.n_slots <= limits.max_vram_slots);
        assert(options.max_rows >= 1);
        assert(options.max_rows <= rows_max);
        // The q8 gate-up has no frame form, so a q8 build keeps every expert resident.
        if (q8_input.build_form == .q8 and options.frames != null) {
            refuse("expert frames: this build reads the expert gate-up input in the q8 form " ++
                "(-Dmatmul-input=q8), which has no frame kernel. Run without --expert-frames, " ++
                "or use a build with -Dmatmul-input=f32", .{});
            return error.ExpertFramesNeedF32Input;
        }

        const self = try gpa.create(Self);
        errdefer gpa.destroy(self);
        self.arena = .init(gpa);
        errdefer self.arena.deinit();

        // Build the plan and refuse one past a kernel or past the device.
        const plan = try visits.visitPlan(self.arena.allocator(), &card);
        try checkMixStates(&plan);
        const ring_rows = options.ring_rows orelse
            kv_budget.KvShape.Windowed.ringRows(k.sliding_window);
        // The ring rule of the header, or a ring that holds every position.
        assert(ring_rows >= @min(kv_plan.window, k.sliding_window - 1 + options.max_rows));
        const logit_rows = @min(kv_plan.n_slots, kv_plan.n_streams + 1);
        const layout: Layout = .of(&card, plan.depth_count, logit_rows);
        const kv_layouts = try checkPlan(ctx, &card, &plan, layout, options, ring_rows);
        const frames_setup: ?FramesSetup = if (options.frames) |fo|
            try framesSetup(self.arena.allocator(), ctx, loaded, fo)
        else
            null;
        if (options.ring_rows == null) {
            const kv_dtype = options.kv_dtype;
            const vram = try vramOf(loaded, layout, kv_plan, kv_dtype, kv_layouts, logit_rows);
            const available = ctx.deviceLocalAvailableBytes();
            if (frames_setup) |fs| {
                const frames_plan = fs.plan(kv_plan);
                try fused_commands.preflightVram(frames_plan, fs.vram(vram), ctx.driver, available);
            } else {
                try fused_commands.preflightVram(kv_plan, vram, ctx.driver, available);
            }
        } else {
            log.debug("a test ring of {d} rows: the VRAM preflight reads the plan ring only", .{
                ring_rows,
            });
        }

        self.* = .{
            .gpa = gpa,
            .commands = .init(ctx, .inkling_fused),
            .card = card,
            .params = k,
            .arena = self.arena,
            .plan = plan,
            .layout = layout,
            .kv_dtype = options.kv_dtype,
            .n_slots = kv_plan.n_slots,
            .max_seq = kv_plan.window,
            .ring_rows = ring_rows,
            .max_rows = options.max_rows,
            .prefill_batch_max = options.max_rows,
            .logit_rows_max = logit_rows,
            .embed = try tensor_lookup.findRequired(loaded.tensors, loader.embed_tensor),
            .kernels = undefined, // built right below, before any read
            .scratch = .empty(ctx),
            .memory = .init(ctx, gpa),
            .layers = &.{},
            .head = undefined, // the upload fills it before any read
            .conv = .{ .ctx = ctx },
            .global_kv = null,
            .window_kv = null,
            .desc_pool = .null_handle,
            .visit_sets = &.{},
            .shared = .{},
            .sets_fixed = false,
            .next_pos = &.{},
            .logits = &.{},
            .probe_stage = .{ .ctx = ctx },
            .probe_kv = &.{},
            .fail_record_at = if (builtin.is_test) null else {},
            .frames = null,
        };
        errdefer self.commands.deinit();
        // The weight upload writes the arenas, so they go only after its submits end.
        errdefer if (kernels.drainStaging(ctx)) self.memory.deinit();

        // Build the kernels, the scratch, the conv states, and the KV regions.
        const row_matvec_max = limits.rowMatvecMax(ctx.driver);
        const needs = downNeeds(loaded);
        try self.kernels.init(ctx, options.kv_dtype, row_matvec_max, needs);
        errdefer self.kernels.deinit();
        if (frames_setup) |fs| {
            try self.initFrames(fs, downNeeds(loaded));
        }
        errdefer if (kernels.drainStaging(ctx)) self.deinitFrames();
        errdefer self.scratch.deinit();
        try self.scratch.alloc(layout);
        errdefer self.conv.deinit();
        try self.conv.ensure(convBytes(layout, self.n_slots));
        if (kv_layouts.global) |l| {
            self.global_kv = try kernels.KvStore.init(ctx, l);
        }
        errdefer if (self.global_kv) |*s| s.deinit();
        if (kv_layouts.window) |l| {
            self.window_kv = try kernels.KvStore.init(ctx, l);
        }
        errdefer if (self.window_kv) |*s| s.deinit();

        // Allocate the host stages and the host tables.
        errdefer self.freeHost();
        try self.allocHost();

        // Upload the weights, then make the sets of every visit.
        const t_upload = core_log.now();
        try self.uploadWeights(loaded);
        log.info("weights uploaded in {d:.0} ms", .{time.rawMsBetween(t_upload, core_log.now())});
        try self.createSets();
        errdefer ctx.vkd.destroyDescriptorPool(ctx.device, self.desc_pool, null);

        // Allocate the command buffers and the decode ring, then zero every conv state.
        try self.commands.initRecording();
        self.sets_fixed = true;
        try self.zeroConv(0, self.n_slots);
        log.info(
            "inkling fused runner: {d} visits ({d} global, {d} window), ring {d} rows, {d} " ++
                "depth buffers, {d} slots, window {d}, {d} rows, kv {t}",
            .{
                plan.visits.len,  plan.global_count, plan.window_count, ring_rows,
                plan.depth_count, self.n_slots,      self.max_seq,      self.max_rows,
                self.kv_dtype,
            },
        );
        return self;
    }

    /// Free every resource of the runner, then the runner itself. After a failed drain the
    /// device objects stay to the end of the process, and only the host memory goes.
    pub fn deinit(self: *Self) void {
        const ctx = self.commands.ctx;
        const gpa = self.gpa;
        if (!self.commands.drain()) {
            log.err("deinit inkling fused runner: the device objects stay until the process " ++
                "ends", .{});
            self.freeFramesHost();
            self.freeHost();
            self.arena.deinit();
            gpa.destroy(self);
            return;
        }

        self.commands.deinit();
        ctx.vkd.destroyDescriptorPool(ctx.device, self.desc_pool, null);
        self.probe_stage.deinit();
        self.freeHost();
        self.deinitFrames();
        self.memory.deinit();
        if (self.window_kv) |*s| {
            s.deinit();
        }
        if (self.global_kv) |*s| {
            s.deinit();
        }
        self.conv.deinit();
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
        self.embedRow(0, token_id);
        const key = gpu_profile.decodeKey(pos, self.commands.decode.level());
        const rec: DecodeRec = .{ .runner = self };
        const host = &self.commands.host;
        self.commands.decode.step(key, key.next(self.max_seq), rec, host) catch |err| {
            // An error after the submit leaves the device ahead of the host, so slot 0 refuses
            // every start until a reset.
            self.next_pos[0] = state_lost;
            return err;
        };
        self.next_pos[0] = pos + 1;
        if (self.frames) |*f| {
            try self.notePicks(f, 1);
        }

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
            const records = [1]StepRowRecord{r.record(0, key.pos)};
            const one: fused_visit.Step = .{ .records = &records, .first_logit = 0 };
            try r.recordInto(cb, prof, one, null, key.opts.one_time, .{ .ring = key });
        }

        /// The ring took the recording of `buf`. The tables take the plans that it holds before
        /// the ring records the next step.
        pub fn submitted(self: DecodeRec, buf: record_ring.Buf) void {
            const r = self.runner;
            const f = if (r.frames) |*f| f else return;
            const held = f.held orelse return;
            switch (held) {
                .batch => unreachable, // A batch step resolves its plans before it returns.
                .ring => |h| if (h.buf != buf) return,
            }

            r.submitHeld(f);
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
        for (rows, 0..) |r, i| {
            self.embedRow(i, r.token);
        }

        var records: [rows_max]StepRowRecord = undefined;
        const s = self.stepOf(rows, &records);
        const active = comptime probe_mod.isActive(@TypeOf(probe));
        const copies: ?fused_visit.ProbeCopies = if (active) try self.probeCopies() else null;
        const copies_ptr: ?*const fused_visit.ProbeCopies = if (copies) |*c| c else null;
        const cb = self.commands.cmd_buffer;
        if (self.frames) |*f| {
            try self.commands.invalidateDecode();
            self.syncHeld(f);
        }
        try self.recordInto(cb, &self.commands.prof, s, copies_ptr, true, .batch);
        try self.submitStep(.decode_batch, false);

        const n_floats = @as(usize, n_logits) * self.card.vocab_size;
        @memcpy(self.logits[0..n_floats], self.commands.stage_out.sliceTyped(f32, n_floats));
        step_row.noteEnds(rows, self.next_pos);
        if (self.frames) |*f| {
            try self.notePicks(f, @intCast(rows.len));
        }
        if (active) {
            try self.deliverProbe(rows, &copies.?, probe);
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
    /// and the conv states as a real prefill does.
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
    /// the conv states as a real step does.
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
        if (self.frames) |*f| {
            self.syncHeld(f);
        }
        const level = self.commands.prof.level;
        try self.commands.prof.reserve(.phases);
        self.commands.prof.setLevel(.phases);
        defer self.commands.prof.setLevel(level);

        for (rows, 0..) |r, i| {
            self.embedRow(i, r.token);
        }

        var records: [rows_max]StepRowRecord = undefined;
        const s = self.stepOf(rows, &records);
        const t0 = std.Io.Clock.Timestamp.now(io, .awake);
        try self.recordInto(self.commands.cmd_buffer, &self.commands.prof, s, null, true, .batch);
        const t_rec = std.Io.Clock.Timestamp.now(io, .awake);
        try self.submitStep(label, true);
        const t_wait = std.Io.Clock.Timestamp.now(io, .awake);
        step_row.noteEnds(rows, self.next_pos);
        if (self.frames) |*f| {
            try self.notePicks(f, @intCast(rows.len));
        }
        const n_floats = @as(usize, n_logits) * self.card.vocab_size;
        @memcpy(self.logits[0..n_floats], self.commands.stage_out.sliceTyped(f32, n_floats));

        const prof = &self.commands.prof;
        const r = (try prof.collectInto(.inkling_fused, label, t_rec.raw, t_wait.raw)).?;
        try r.report(io, hdr, hdr_args, time.msBetween(t0, t_rec), time.msBetween(t_rec, t_wait));
    }

    // -- slot state -----------------------------------------------------

    /// Zero the conv states of a slot for a fresh conversation. The KV needs no scrub, because a
    /// row reads only positions that its sequence wrote.
    pub fn resetSlotState(self: *Self, slot: u32) !void {
        assert(slot < self.n_slots);

        try self.zeroConv(slot, 1);
        self.next_pos[slot] = 0;
    }

    /// Copy the state of a slot for a session fork: the KV rows of positions `0..pos` and the
    /// whole conv states. A window region past one lap of its ring copies every ring row. A clone
    /// at a position other than the next one of the source returns `error.PositionNotNext`.
    pub fn cloneSlotState(self: *Self, source: u32, target: u32, pos: u32) !void {
        assert(source < self.n_slots);
        assert(target < self.n_slots);
        assert(source != target);
        assert(pos <= self.max_seq);

        if (pos != self.next_pos[source]) return error.PositionNotNext;

        try self.commands.checkWait();
        const cb = self.commands.cmd_buffer;
        const vkd = self.commands.ctx.vkd;
        try vkd.resetCommandBuffer(cb, .{});
        try vkd.beginCommandBuffer(cb, &.{ .flags = .{ .one_time_submit_bit = true } });
        if (pos > 0) {
            if (self.global_kv) |*store| {
                copySlotRows(vkd, cb, store, source, target, pos);
            }
            if (self.window_kv) |*store| {
                copySlotRows(vkd, cb, store, source, target, @min(pos, self.ring_rows));
            }
        }

        const slot_bytes = convSlotBytes(self.layout);
        fused_commands.copyDeviceToDevice(
            vkd,
            cb,
            self.conv.buffer,
            source * slot_bytes,
            self.conv.buffer,
            target * slot_bytes,
            slot_bytes,
        );
        try vkd.endCommandBuffer(cb);
        try self.commands.submitWait(.clone);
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

        try self.checkStarts(rows);
        return n_logits;
    }

    /// Refuse a row set whose first row of a slot is not the next position of that slot.
    fn checkStarts(self: *const Self, rows: []const StepRow) !void {
        if (step_row.firstBadStart(rows, self.next_pos)) |i| {
            return self.refuseStart(rows[i].slot, rows[i].pos);
        }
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

    /// The record of one step row: its slot, its position, and the log scale of the position.
    fn record(self: *const Self, slot: u32, pos: u32) StepRowRecord {
        const floor: f32 = @floatFromInt(self.params.log_scale_floor);
        return .{
            .slot = slot,
            .pos = pos,
            .tau = inkling.logScale(pos, floor, self.params.log_scale_alpha),
        };
    }

    /// The row table of `rows` in `out`, checked against the state buffers, and the step value.
    fn stepOf(
        self: *const Self,
        rows: []const StepRow,
        out: *[rows_max]StepRowRecord,
    ) fused_visit.Step {
        for (rows, out[0..rows.len]) |r, *rec| {
            rec.* = self.record(r.slot, r.pos);
        }

        const records = out[0..rows.len];
        const state_stride = self.layout.visits * self.layout.conv;
        kernels.checkInklingStateRecords(records, state_stride, self.n_slots);
        return .{ .records = records, .first_logit = step_row.wantLogitsFirst(rows) };
    }

    /// The embedding of `token` into row `i` of the input stage.
    fn embedRow(self: *Self, i: usize, token: u32) void {
        const d = self.card.embedding_length;
        const row = self.commands.stage_in.sliceTyped(f32, (i + 1) * d)[i * d ..][0..d];
        ops.embedLookup(self.embed.*, token, d, row);
    }

    /// Record the step `s` into `cb` with the timestamps of `prof`. With frames on, the prologue
    /// of the queued plans comes first, and the copy of the route ids comes last.
    fn recordInto(
        self: *Self,
        cb: vk.CommandBuffer,
        prof: *gpu_profile.GpuProfile,
        s: fused_visit.Step,
        probe: ?*const fused_visit.ProbeCopies,
        one_time: bool,
        at: Recording,
    ) !void {
        assert(self.sets_fixed);
        // A batch recording that fails leaves no submit, so its plans go with it.
        errdefer if (at == .batch) self.abandonBatch();
        const vkd = self.commands.ctx.vkd;
        try vkd.resetCommandBuffer(cb, .{});
        try vkd.beginCommandBuffer(cb, &.{ .flags = .{ .one_time_submit_bit = one_time } });
        prof.begin(cb);
        if (self.frames) |*f| {
            self.recordPlans(f, cb, at);
        }
        const prog = self.program();
        try prog.recordStep(cb, prof, s, probe);
        if (self.frames) |*f| {
            fused_visit.recordRouteCopy(&prog, cb, f.route_stage.buffer, @intCast(s.records.len));
        }
        prof.end(cb);
        try vkd.endCommandBuffer(cb);
    }

    /// Submit `cmd_buffer` and wait. With frames on, the tables take the plans of the recording
    /// when the queue took it, and drop them when it did not, also when the step fails.
    fn submitStep(self: *Self, label: span.GpuLabel, comptime untimed: bool) !void {
        const before = self.commands.submits;
        const result = if (untimed)
            self.commands.submitWaitUntimed()
        else
            self.commands.submitWait(label);
        if (self.frames) |*f| {
            if (f.held) |held| {
                assert(held == .batch);
                if (self.commands.submits != before) {
                    self.submitHeld(f);
                } else {
                    self.dropPlans(f);
                }
            }
        }

        return result;
    }

    fn program(self: *Self) fused_visit.Program {
        return .{
            .ctx = self.commands.ctx,
            .layout = self.layout,
            .params = self.params,
            .moe = self.card.moe.?,
            .eps = self.card.rms_norm_eps,
            .plan = &self.plan,
            .kernels = &self.kernels,
            .scratch = &self.scratch,
            .layers = self.layers,
            .head = &self.head,
            .conv = .{ .buffer = self.conv.buffer, .offset = 0, .range = self.conv.capacity },
            .global_kv = if (self.global_kv) |*s| s else null,
            .window_kv = if (self.window_kv) |*s| s else null,
            .n_slots = self.n_slots,
            .max_seq = self.max_seq,
            .ring_rows = self.ring_rows,
            .stage_in = self.commands.stage_in.buffer,
            .stage_out = self.commands.stage_out.buffer,
            .visit_sets = self.visit_sets,
            .shared = &self.shared,
            .frame_kernels = if (self.frames) |*f| &f.kernels else null,
        };
    }

    /// Zero the conv states of `count` slots from `first` in one submit.
    fn zeroConv(self: *Self, first: u32, count: u32) !void {
        try self.commands.checkWait();
        const cb = self.commands.cmd_buffer;
        const vkd = self.commands.ctx.vkd;
        const slot_bytes = convSlotBytes(self.layout);
        try vkd.resetCommandBuffer(cb, .{});
        try vkd.beginCommandBuffer(cb, &.{ .flags = .{ .one_time_submit_bit = true } });
        vkd.cmdFillBuffer(cb, self.conv.buffer, first * slot_bytes, count * slot_bytes, 0);
        try vkd.endCommandBuffer(cb);
        try self.commands.submitWait(.fill);
    }

    // -- helpers: probe -------------------------------------------------

    /// The copy layout of a probed step over the probe stage, which it sizes on first use.
    fn probeCopies(self: *Self) !fused_visit.ProbeCopies {
        var copies: fused_visit.ProbeCopies = .of(self.layout, self.kv_dtype);
        try self.probe_stage.ensure(4 * copies.total);
        copies.stage = self.probe_stage.buffer;
        if (self.probe_kv.len == 0) {
            self.probe_kv = try self.gpa.alloc(f32, self.layout.kv);
        }

        return copies;
    }

    /// Hand the copies of a probed step to `probe` in the checkpoint order of the CPU runner.
    fn deliverProbe(
        self: *Self,
        rows: []const StepRow,
        copies: *const fused_visit.ProbeCopies,
        probe: anytype,
    ) !void {
        const l = self.layout;
        const n = rows.len;
        const last = rows[n - 1];
        const stage = self.probe_stage.sliceTyped(f32, copies.total);
        const at = struct {
            fn slice(
                c: *const fused_visit.ProbeCopies,
                s: []f32,
                p: fused_visit.ProbePoint,
                v: ?u32,
                len: u64,
            ) []f32 {
                return s[c.offsetOf(p, v)..][0..len];
            }
        }.slice;

        const d = l.d;
        for (rows, 0..) |r, i| {
            const embed = self.commands.stage_in.sliceTyped(f32, (i + 1) * d)[i * d ..];
            probe.floats(.embed, null, r, 0, embed);
        }

        probe.floats(.embed_norm, null, last, 0, at(copies, stage, .embed_norm, null, d));
        const ids_bytes = std.mem.sliceAsBytes(stage[copies.route_ids_off..]);
        const ids_all = std.mem.bytesAsSlice(u32, ids_bytes);
        for (0..self.plan.visits.len) |vi| {
            const v: u32 = @intCast(vi);
            probe.floats(.attn_q, v, last, 0, at(copies, stage, .attn_q, v, l.q));
            probe.floats(.attn_k, v, last, 0, self.kvRow(at(copies, stage, .attn_k, v, l.kv)));
            probe.floats(.attn_v, v, last, 0, self.kvRow(at(copies, stage, .attn_v, v, l.kv)));
            probe.floats(.attn_rel, v, last, 0, at(copies, stage, .attn_rel, v, l.heads * l.rank));
            probe.floats(.attn_post, v, last, 0, at(copies, stage, .attn_post, v, d));
            probe.floats(.attn_residual, v, last, 0, at(copies, stage, .attn_residual, v, d));
            for (rows, 0..) |r, i| {
                const route = (@as(u64, v) * rows_max + i);
                const logits = stage[copies.route_logits_off + route * l.experts ..][0..l.experts];
                probe.floats(.ffn_router_logits, v, r, 0, logits);
                probe.ids(.ffn_expert_ids, v, r, 0, ids_all[route * l.used ..][0..l.used]);
                if (i + 1 == n) {
                    const w = at(copies, stage, .ffn_route_weights, v, l.used);
                    probe.floats(.ffn_route_weights, v, r, 0, w);
                }
            }

            const act = at(copies, stage, .ffn_situ, v, l.used * l.ffn);
            const downs = at(copies, stage, .ffn_down_proj, v, l.used * d);
            for (0..l.used) |rank| {
                const part: u32 = @intCast(rank);
                probe.floats(.ffn_situ, v, last, part, act[rank * l.ffn ..][0..l.ffn]);
                probe.floats(.ffn_down_proj, v, last, part, downs[rank * d ..][0..d]);
            }

            probe.floats(.ffn_residual, v, last, 0, at(copies, stage, .ffn_residual, v, d));
        }

        // The device built the expert groups and ran on them. This check of the last visit is a
        // diagnostic of the probe, not a guard of the step.
        const e = l.experts;
        const lists = std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(stage[copies.groups_off..]));
        const order_len = n * l.used;
        try kernels.checkGroupArrays(.{
            .k = l.d,
            .n = 2 * l.ffn,
            .experts = e,
            .rows = @intCast(n),
            .used = l.used,
            .pair_div = l.used,
        }, n, lists[0 .. e + 1], lists[2 * (e + 1) ..][0..order_len], lists[e + 1 ..][0 .. e + 1]);

        const first = step_row.wantLogitsFirst(rows);
        if (first == n) return;
        if (last.want_logits) {
            probe.floats(.final_norm, null, last, 0, at(copies, stage, .final_norm, null, d));
        }

        const vocab = self.card.vocab_size;
        for (rows[first..], 0..) |r, j| {
            probe.floats(.logits, null, r, 0, self.logits[j * vocab ..][0..vocab]);
        }
    }

    /// The f32 values of a KV row of the probe stage.
    fn kvRow(self: *Self, raw: []f32) []const f32 {
        if (self.kv_dtype == .f32) return raw;

        const halves = std.mem.bytesAsSlice(f16, std.mem.sliceAsBytes(raw)[0 .. 2 * raw.len]);
        for (self.probe_kv, halves) |*o, h| {
            o.* = h;
        }

        return self.probe_kv;
    }

    // -- expert frames --------------------------------------------------

    /// The sum of the counters of every layer. Null: frames are off.
    pub fn framesTotal(self: *const Self) ?FrameCounters {
        const f = if (self.frames) |*f| f else return null;
        var total: FrameCounters = .{};
        for (f.counters) |c| {
            total.add(c);
        }

        // Every layer steps every row, so the rows of the sum are the rows of one layer.
        total.rows = f.counters[0].rows;
        return total;
    }

    /// Write the counters of the expert frames to `w`: the sum, then one line per layer. The
    /// caller owns the stream and flushes it.
    pub fn printFrames(self: *const Self, w: *std.Io.Writer) !void {
        const f = if (self.frames) |*f| f else return;
        const total = self.framesTotal().?;
        try w.print("expert frames: device_frames={d} host_frames={d} layers={d} ", .{
            f.store.dev, f.store.host, f.counters.len,
        });
        try total.print(w);
        for (f.counters, 0..) |c, layer| {
            try w.print("expert frames layer {d}: ", .{layer});
            try c.print(w);
        }
    }

    /// Drop the ring recordings and the pending plans, then read every frame and every frame
    /// table back against `source.part(layer, part, expert)`. For tests, between steps.
    pub fn scrubFrames(self: *Self, source: anytype) !frame_store.Scrub {
        assert(self.frames != null);
        const f = &self.frames.?;
        try self.commands.invalidateDecode();
        self.syncHeld(f);
        assert(f.held == null);
        return f.store.scrub(f.tables, source);
    }

    /// Give the pending plans of every table to the table: the queue took their recording.
    fn submitHeld(self: *Self, f: *Frames) void {
        _ = self;
        assert(f.held != null);
        for (f.tables, f.counters) |*table, *c| {
            if (!table.pending.held) continue;

            const before = table.counters.exchanges;
            // `held` names this recording, and only it holds the pending plans.
            table.submit() catch unreachable;
            c.exchanges += table.counters.exchanges - before;
        }

        f.held = null;
    }

    /// Drop the pending plans of every table: their recording never reaches the queue. A queued
    /// plan of such a layer was made on the dropped view, so it goes too.
    fn dropPlans(self: *Self, f: *Frames) void {
        _ = self;
        assert(f.held != null);
        for (f.tables, f.queued, f.counters) |*table, *queued, *c| {
            if (!table.pending.held) continue;

            table.invalidate();
            c.dropped += 1;
            if (queued.* != null) {
                queued.* = null;
                c.dropped += 1;
            }
        }

        f.held = null;
    }

    /// Drop the pending plans of a ring recording that the ring no longer holds: a reset of its
    /// buffer, an invalidation, or a failed step dropped it. A submit clears `held` in the hook.
    fn syncHeld(self: *Self, f: *Frames) void {
        const held = f.held orelse return;
        switch (held) {
            .batch => unreachable, // A batch step resolves its plans before it returns.
            .ring => |h| if (self.commands.decode.ring.holds(h.buf, h.key)) return,
        }

        self.dropPlans(f);
    }

    /// Drop the plans of a batch recording that failed before its submit.
    fn abandonBatch(self: *Self) void {
        const f = if (self.frames) |*f| f else return;
        const held = f.held orelse return;
        assert(held == .batch);
        self.dropPlans(f);
    }

    /// Record the queued plan of each layer into `cb`, before the first dispatch of the step. A
    /// plan stays queued while another live recording holds the pending plans.
    fn recordPlans(self: *Self, f: *Frames, cb: vk.CommandBuffer, at: Recording) void {
        if (f.held) |held| {
            assert(held == .ring);
            self.syncHeld(f);
            if (f.held != null) return;
        }

        const holder: Held = switch (at) {
            .batch => .batch,
            .ring => |key| .{ .ring = .{ .buf = self.ringBuf(cb), .key = key } },
        };
        for (f.tables, f.queued, f.counters, 0..) |*table, *queued, *c, layer| {
            const plan = queued.* orelse continue;
            queued.* = null;
            f.store.recordPlan(cb, @intCast(layer), table, plan) catch |err| {
                log.warn("expert frames: layer {d} refused a plan: {t}", .{ layer, err });
                c.refused += 1;
                continue;
            };
            assert(table.pending.held);
            f.held = holder;
        }
    }

    /// The ring buffer of the decode command buffer `cb`.
    fn ringBuf(self: *const Self, cb: vk.CommandBuffer) record_ring.Buf {
        const cbs = self.commands.decode.cbs;
        assert(cb == cbs[0] or cb == cbs[1]);
        return if (cb == cbs[0]) .a else .b;
    }

    /// Record the picks of the step that the fence ended, and queue the plan of each layer. The
    /// table equals the device of that step here: its submit came before, and no later submit.
    fn notePicks(self: *Self, f: *Frames, n: u32) error{RouteIdOutOfRange}!void {
        assert(n >= 1);
        assert(n <= self.max_rows);
        const l = self.layout;
        const stride = @as(usize, rows_max) * l.used;
        const ids = f.route_stage.sliceTyped(u32, l.visits * stride);
        // The ids come from the device, and a bad id indexes past a table.
        for (self.plan.visits, 0..) |_, v| {
            for (ids[v * stride ..][0 .. n * l.used]) |e| {
                if (e >= l.experts) return error.RouteIdOutOfRange;
            }
        }

        self.syncHeld(f);
        const budget = f.option.spare_frames;
        for (f.tables, f.queued, f.counters, 0..) |*table, *queued, *c, layer| {
            var gathered: usize = 0;
            for (self.plan.visits, 0..) |visit, v| {
                if (visit.layer != layer) continue;

                const picks = ids[v * stride ..][0 .. n * l.used];
                c.picks += picks.len;
                c.host_reads += table.misses(picks);
                table.touch(picks);
                @memcpy(f.gather[gathered..][0..picks.len], picks);
                gathered += picks.len;
            }

            c.rows += n;
            if (gathered == 0) continue;

            const distinct = expert_frames.unionOf(f.gather[0..gathered], f.distinct);
            const plan = table.planExchanges(distinct, f.pairs[layer * budget ..][0..budget]);
            c.deferred += plan.deferred();
            queued.* = if (plan.pairs.len > 0) plan else null;
        }
    }

    fn initFrames(self: *Self, fs: FramesSetup, needs: fused_visit.Kernels.Needs) !void {
        const gpa = self.gpa;
        const ctx = self.commands.ctx;
        const m = self.card.moe.?;
        const n_layers = self.card.n_layers;
        const budget = fs.option.spare_frames;

        var fk: fused_visit.FrameKernels = try .init(ctx, needs);
        errdefer fk.deinit();
        var store: frame_store.FrameStore = try .init(gpa, ctx, .{
            .experts = m.experts,
            .plan = fs.frame_plan,
            .spare_frames = budget,
            .layers = fs.strides,
        });
        errdefer store.deinit();

        const tables = try gpa.alloc(ExpertFrames, n_layers);
        var made: usize = 0;
        errdefer {
            for (tables[0..made]) |*t| {
                t.deinit(gpa);
            }
            gpa.free(tables);
        }
        while (made < n_layers) : (made += 1) {
            tables[made] = try .init(gpa, .{
                .experts = m.experts,
                .frames = m.experts,
                .dev = fs.frame_plan.dev,
                .protocol = .read_through,
                .policy = fs.option.policy,
                .exchange_budget = budget,
                .row_picks = m.experts_used,
            });
        }

        const queued = try gpa.alloc(?expert_frames.Plan, n_layers);
        errdefer gpa.free(queued);
        @memset(queued, null);
        const pairs = try gpa.alloc(expert_frames.Pair, @as(usize, n_layers) * budget);
        errdefer gpa.free(pairs);
        const counters = try gpa.alloc(FrameCounters, n_layers);
        errdefer gpa.free(counters);
        @memset(counters, .{});

        // The ids of one layer in one step: its visits times the rows times the picks of a row.
        var visits_max: usize = 0;
        for (0..n_layers) |layer| {
            var count: usize = 0;
            for (self.plan.visits) |visit| {
                count += @intFromBool(visit.layer == layer);
            }
            visits_max = @max(visits_max, count);
        }
        const gather = try gpa.alloc(u32, visits_max * self.max_rows * m.experts_used);
        errdefer gpa.free(gather);
        const distinct = try gpa.alloc(u32, m.experts);
        errdefer gpa.free(distinct);
        var route_stage: kernels.HostBuffer = .{ .ctx = ctx };
        errdefer route_stage.deinit();
        try route_stage.ensure(4 * @as(u64, self.layout.visits) * rows_max * m.experts_used);

        self.frames = .{
            .option = fs.option,
            .kernels = fk,
            .store = store,
            .tables = tables,
            .queued = queued,
            .pairs = pairs,
            .held = null,
            .route_stage = route_stage,
            .gather = gather,
            .distinct = distinct,
            .counters = counters,
        };
    }

    /// Free the frames. The caller drained every submit.
    fn deinitFrames(self: *Self) void {
        const f = if (self.frames) |*f| f else return;
        f.route_stage.deinit();
        f.store.deinit();
        f.kernels.deinit();
        self.freeFramesHost();
    }

    /// Free the host memory of the frames alone. After a failed drain the device objects stay.
    fn freeFramesHost(self: *Self) void {
        const f = if (self.frames) |*f| f else return;
        const gpa = self.gpa;
        for (f.tables) |*t| {
            t.deinit(gpa);
        }
        gpa.free(f.tables);
        gpa.free(f.queued);
        gpa.free(f.pairs);
        gpa.free(f.counters);
        gpa.free(f.gather);
        gpa.free(f.distinct);
        self.frames = null;
    }

    // -- helpers: init --------------------------------------------------

    fn allocHost(self: *Self) !void {
        const d: u64 = self.card.embedding_length;
        const logits_elems = @as(usize, self.logit_rows_max) * self.card.vocab_size;
        try self.commands.allocStages(rows_max * d * @sizeOf(f32), logits_elems * @sizeOf(f32));
        self.logits = try self.gpa.alloc(f32, logits_elems);
        self.next_pos = try self.gpa.alloc(u32, self.n_slots);
        @memset(self.next_pos, 0);
        self.layers = try self.gpa.alloc(upload.LayerWeights, self.card.n_layers);
        for (self.layers, 0..) |*w, layer| {
            const global = self.params.isGlobal(@intCast(layer));
            w.* = .empty;
            w.global = global;
            w.stack_parts = .of(&self.card, global);
            const core = layer >= self.params.loop.start and layer < self.params.loop.stop;
            if (core) {
                w.controllers = @as([4]upload.Controller, undefined);
            }
        }

        self.visit_sets = try self.gpa.alloc(fused_visit.VisitSets, self.plan.visits.len);
        @memset(self.visit_sets, .{});
    }

    fn freeHost(self: *Self) void {
        self.gpa.free(self.probe_kv);
        self.gpa.free(self.visit_sets);
        self.gpa.free(self.layers);
        self.gpa.free(self.next_pos);
        self.gpa.free(self.logits);
    }

    /// Size the arenas in a dry run of the walk, then upload every weight through one stage.
    fn uploadWeights(self: *Self, loaded: *const loader.Loaded) !void {
        const ctx = self.commands.ctx;
        const largest = if (self.frames != null)
            try upload.planResidentArenas(&self.memory, &self.card, loaded.tensors, .on_demand)
        else
            try upload.planArenas(&self.memory, &self.card, loaded.tensors);
        const bytes = gpu_weights.stageBytes(
            .{ .small = largest.small, .quants = largest.quants },
            self.commands.swap_chunk_bytes,
        );
        var stage: kernels.UploadStage = .init(ctx);
        // A failed upload wait can leave a copy that reads the stage pending.
        defer if (kernels.drainStaging(ctx)) stage.deinit();
        try stage.ensure(bytes.small, bytes.quants);

        var sink: upload.UploadSink = .{
            .ctx = ctx,
            .gpa = self.gpa,
            .memory = &self.memory,
            .stage = &stage,
            .layers = self.layers,
            .head = &self.head,
            .on_demand = if (self.frames) |*f| .{ .store = &f.store, .tables = f.tables } else null,
        };
        defer sink.deinit();
        self.head.zero_bias = null;
        try upload.walk(&self.card, loaded.tensors, &sink);
        if (self.frames) |*f| {
            try f.store.finishFill(f.tables);
            const homes = try upload.homeBytes(&self.card, loaded.tensors, .on_demand);
            self.memory.assertFull(homes.resident);
        } else {
            self.memory.assertFull(try upload.weightBytes(&self.card, loaded.tensors));
        }
        if (sink.past_range > 0) {
            log.info("{d} weight views pass the reported storage range", .{sink.past_range});
        }

        // A layer without a selection bias binds the shared zero vector.
        for (self.layers, 0..) |*w, layer| {
            var buf: [tensor_lookup.role_name_bytes_max]u8 = undefined;
            const name = weights_mod.roleName(&buf, .exp_probs_b, @intCast(layer));
            if (tensor_lookup.find(loaded.tensors, name) == null) {
                w.bias = self.head.zero_bias.?;
            }
        }
    }

    /// Count the sets, make the pool at its exact size, then make every set.
    fn createSets(self: *Self) !void {
        const ctx = self.commands.ctx;
        const p = self.program();
        var counter: fused_visit.Binder = .{ .ctx = ctx, .pool = .null_handle };
        try p.bindAll(&counter);
        self.desc_pool = try fused_visit.Binder.createPool(ctx, &counter);
        errdefer ctx.vkd.destroyDescriptorPool(ctx.device, self.desc_pool, null);
        var binder: fused_visit.Binder = .{ .ctx = ctx, .pool = self.desc_pool };
        try p.bindAll(&binder);
        assert(binder.sets == counter.sets);
        assert(binder.descriptors == counter.descriptors);
        const counts = .{ binder.sets, binder.descriptors };
        log.debug("inkling fused runner: {d} sets, {d} descriptors", counts);
    }
};

/// The counters of the expert frames of one layer. They only count up.
pub const FrameCounters = struct {
    /// The rows that the layer stepped.
    rows: u64 = 0,
    /// The (row, rank) picks of every visit: the expert reads of the grouped linears.
    picks: u64 = 0,
    /// The picks that a kernel read from a host frame. The other picks read a device frame.
    host_reads: u64 = 0,
    exchanges: u64 = 0,
    /// The host picks that the exchange budget left in their host frames.
    deferred: u64 = 0,
    /// The plans that `record` refused. The sequence of the header keeps it at zero.
    refused: u64 = 0,
    /// The pending plans and the queued plans that a dropped recording took with it.
    dropped: u64 = 0,

    pub fn add(self: *FrameCounters, other: FrameCounters) void {
        inline for (std.meta.fields(FrameCounters)) |field| {
            @field(self, field.name) += @field(other, field.name);
        }
    }

    fn print(self: FrameCounters, w: *std.Io.Writer) !void {
        try w.print(
            "rows={d} picks={d} host_reads={d} exchanges={d} deferred={d} refused={d} " ++
                "dropped={d}\n",
            .{
                self.rows,     self.picks,   self.host_reads, self.exchanges,
                self.deferred, self.refused, self.dropped,
            },
        );
    }
};

/// The recording that holds the pending plans of the tables.
const Held = union(enum) {
    /// The batch recording of `cmd_buffer`. It resolves before its step returns.
    batch,
    /// The ring buffer and the key of its recording.
    ring: struct { buf: record_ring.Buf, key: gpu_profile.DecodeKey },
};

/// The kind of a recording, for `recordInto`.
const Recording = union(enum) {
    batch,
    ring: gpu_profile.DecodeKey,
};

/// The expert frames of a runner: the bytes, the tables, and the plans between the steps.
const Frames = struct {
    option: InklingFusedRunner.FramesOption,
    kernels: fused_visit.FrameKernels,
    store: frame_store.FrameStore,
    /// The frame table of each layer: the control unit.
    tables: []ExpertFrames,
    /// The plan of each layer from the picks of the last fenced step, not yet recorded.
    queued: []?expert_frames.Plan,
    /// The pairs of the queued plans: `spare_frames` per layer.
    pairs: []expert_frames.Pair,
    /// The recording that holds the pending plans. Null: no table holds a pending plan.
    held: ?Held,
    /// The expert ids of each visit of the last step, at the scratch layout of `route_ids`.
    route_stage: kernels.HostBuffer,
    /// The ids of one layer over its visits in one step, and their distinct ids.
    gather: []u32,
    distinct: []u32,
    counters: []FrameCounters,
};

/// The frame plan of a file and the device bytes that it adds to the preflight.
const FramesSetup = struct {
    option: InklingFusedRunner.FramesOption,
    frame_plan: expert_frames.FramePlan,
    /// The part strides of each layer, in the arena of the runner.
    strides: []const []const u64,
    /// The resident weights, the device frames, the spare frames, and the frame tables.
    weights: u64,

    fn vram(self: FramesSetup, resident: VramPreflight) VramPreflight {
        var out = resident;
        out.weights = self.weights;
        return out;
    }

    /// The KV plan with the weights of the frames in place of the resident weights. The planner
    /// sized the window with every expert resident, so the window keeps a margin.
    fn plan(self: FramesSetup, kv_plan: kv_budget.KvPlan) kv_budget.KvPlan {
        var out = kv_plan;
        out.vram.weights = self.weights;
        return out;
    }
};

/// The frame plan of `option` on the file, or the typed refusal with one line. Each budget form
/// maps through `planFrames`, so a short budget refuses before the first allocation.
fn framesSetup(
    arena: Allocator,
    ctx: *const vulkan_ctx.Context,
    loaded: *const loader.Loaded,
    option: InklingFusedRunner.FramesOption,
) !FramesSetup {
    const card = &loaded.card;
    const m = card.moe.?;
    const n_layers = card.n_layers;
    if (option.spare_frames > limits.moe_experts_max) {
        refuse("expert frames: {d} spare frames, and the most is {d}", .{
            option.spare_frames, limits.moe_experts_max,
        });
        return error.FramesPastExperts;
    }

    const shapes = try arena.alloc(upload.FrameShape, n_layers);
    try upload.frameShapes(card, loaded.tensors, shapes);
    const frame_bytes = try arena.alloc(u64, n_layers);
    const strides = try arena.alloc([]const u64, n_layers);
    var row_bytes: u64 = 0;
    var class_bytes: u64 = 0;
    for (shapes, frame_bytes, strides, 0..) |*shape, *bytes, *parts, layer| {
        bytes.* = shape.frameBytes();
        parts.* = shape.parts();
        row_bytes += bytes.*;
        if (std.mem.indexOfScalar(u64, frame_bytes[0..layer], bytes.*) == null) {
            class_bytes += bytes.*;
        }
    }

    // A count of device frames is the byte budgets that give exactly that count.
    const device_bytes: u64, const host_bytes: u64 = switch (option.budget) {
        .device_frames => |dev| blk: {
            if (dev > m.experts) {
                refuse(
                    "expert frames: {d} device frames per layer, and the file has {d} experts",
                    .{ dev, m.experts },
                );
                return error.FramesPastExperts;
            }
            const spare = option.spare_frames * class_bytes;
            break :blk .{ spare + dev * row_bytes, (m.experts - dev) * row_bytes };
        },
        .bytes => |b| .{ b.device, b.host },
    };
    const plan = try frame_store.planOrRefuse(.{
        .frame_bytes = frame_bytes,
        .experts = m.experts,
        .device_bytes = device_bytes,
        .host_bytes = host_bytes,
        .spare_frames = option.spare_frames,
        .protocol = .read_through,
        .row_picks = m.experts_used,
    });
    if (option.budget == .device_frames) assert(plan.dev == option.budget.device_frames);

    const homes = try upload.homeBytes(card, loaded.tensors, .on_demand);
    const stride = frame_store.tableStride(m.experts, ctx.buffer_limits.offset_alignment);
    const table_bytes = n_layers * stride;
    return .{
        .option = option,
        .frame_plan = plan,
        .strides = strides,
        .weights = homes.resident + plan.device_bytes + table_bytes,
    };
}

/// Log a refusal line at the level of `refusal_level`.
fn refuse(comptime fmt: []const u8, args: anytype) void {
    switch (refusal_level) {
        .err => log.err(fmt, args),
        else => log.debug(fmt, args),
    }
}

/// The KV layouts of a plan: the global regions and the window regions. Null: no visit takes it.
const KvLayouts = struct {
    global: ?kv_index.Layout,
    window: ?kv_index.Layout,
};

// -- helpers ----------------------------------------------------------------

/// Refuse a plan whose depth mixes hold more states than the mix kernel reads.
fn checkMixStates(plan: *const visits.VisitPlan) error{MixStatesPastKernel}!void {
    const states_max = kernels.InklingMix.states_max;
    var widest: usize = plan.output_blocks.len + 1;
    for (plan.visits) |v| {
        widest = @max(widest, v.attn_blocks.len + 1, v.ffn_blocks.len + 1, v.messages.len);
    }

    if (widest < states_max) return;

    log.err("a depth mix of this file reads {d} states, and the GPU mix kernel reads at most " ++
        "{d}. Use --gpu-layers 0", .{ widest, states_max - 1 });
    return error.MixStatesPastKernel;
}

/// Refuse a KV layout or a step buffer past the device limits, before the first allocation.
fn checkPlan(
    ctx: *const vulkan_ctx.Context,
    card: *const loader.ModelCard,
    plan: *const visits.VisitPlan,
    layout: Layout,
    options: InklingFusedRunner.Options,
    ring_rows: u32,
) !KvLayouts {
    const kv_plan = options.plan;
    const kv = card.n_kv_heads * card.head_dim;
    if (options.kv_dtype != .f32) assert(kv % 2 == 0);

    var out: KvLayouts = .{ .global = null, .window = null };
    if (plan.global_count > 0) {
        const n = plan.global_count;
        const l = kv_index.Layout.init(kv_plan.n_slots, kv_plan.window, kv, n, options.kv_dtype);
        try ctx.guardKvLayout(l);
        out.global = l;
    }

    if (plan.window_count > 0) {
        const n = plan.window_count;
        const l = kv_index.Layout.init(kv_plan.n_slots, ring_rows, kv, n, options.kv_dtype);
        try ctx.guardKvLayout(l);
        out.window = l;
    }

    // The kernels index the scratch rows and the conv states with 32-bit products.
    const record_floats = @as(u64, layout.head_dim) + 2;
    const records = @as(u64, layout.heads) * limits.attn_rel_splits_max * record_floats;
    try ctx.guardStepBuffer("attention records", rows_max, @intCast(records));
    try ctx.guardStepBuffer("depth buffers", rows_max, layout.depth * layout.d);
    try ctx.guardStepBuffer("projections", rows_max, layout.stack_max);
    try ctx.guardStepBuffer("routes", layout.visits * rows_max, layout.experts);
    try ctx.guardStepBuffer("expert activations", rows_max * layout.used, layout.ffn);
    try ctx.guardStepBuffer("expert outputs", rows_max * layout.used, layout.d);
    try ctx.guardStepBuffer("messages", 4 * rows_max, layout.d);
    try ctx.guardStepBuffer("controller gates", 3 * rows_max, 2 * layout.d);
    try ctx.guardStepBuffer("conv states", kv_plan.n_slots, layout.visits * layout.conv);
    return out;
}

/// The device bytes that init allocates, for the VRAM preflight. The rings and the conv states
/// are the fixed state of a slot, and the global regions grow with the window.
fn vramOf(
    loaded: *const loader.Loaded,
    layout: Layout,
    plan: kv_budget.KvPlan,
    kv_dtype: dtype.KvDtype,
    kv: KvLayouts,
    logit_rows: u32,
) upload.Error!fused_commands.VramPreflight {
    const R = InklingFusedRunner;
    const global: u64 = if (kv.global) |l| l.totalBytes() else 0;
    const ring: u64 = if (kv.window) |l| l.totalBytes() else 0;
    const fixed = ring + convBytes(layout, plan.n_slots);
    const cost = R.kvCostModel(loaded.card, kv_dtype);
    assert(cost.kv_bytes_per_token * plan.window * plan.n_slots == global);
    assert(cost.fixed_state_bytes_per_slot * plan.n_slots == fixed);
    return .{
        .weights = try R.weightsVramBytes(loaded),
        .kv = global,
        .recurrent_state = fixed,
        .logits = R.logitsVramBytes(layout.vocab, logit_rows),
        .scratch = R.scratchVramBytes(loaded.card, kv_dtype),
        .cost = cost,
        .n_slots = plan.n_slots,
        .window = plan.window,
    };
}

/// The down forms that the expert tensors of the file hold.
fn downNeeds(loaded: *const loader.Loaded) fused_visit.Kernels.Needs {
    var needs: fused_visit.Kernels.Needs = .{ .iq4_nl = false, .q2_0 = false };
    var layer: u32 = 0;
    while (layer < loaded.card.n_layers) : (layer += 1) {
        var buf: [tensor_lookup.role_name_bytes_max]u8 = undefined;
        const name = weights_mod.roleName(&buf, .ffn_down_exps, layer);
        // The guard found every expert tensor at one of the two dtypes.
        const t = tensor_lookup.find(loaded.tensors, name).?;
        switch (t.dtype) {
            .iq4_nl => needs.iq4_nl = true,
            .q2_0 => needs.q2_0 = true,
            else => unreachable,
        }
    }

    return needs;
}

fn convSlotBytes(layout: Layout) u64 {
    return @as(u64, layout.visits) * layout.conv * @sizeOf(f32);
}

fn convBytes(layout: Layout, n_slots: u32) u64 {
    return n_slots * convSlotBytes(layout);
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

// -- tests ------------------------------------------------------------------

const testing = std.testing;
const runner_surface = @import("../runner_surface.zig");
const test_gguf = @import("../testing/test_gguf.zig");

test {
    _ = upload;
    _ = fused_visit;
}

test "InklingFusedRunner: the surface of a runner with recurrent state" {
    comptime runner_surface.requireSurface(InklingFusedRunner, kv_budget.KvPlan);
    comptime runner_surface.requireRecurrentState(InklingFusedRunner);
}

test "InklingFusedRunner: the scratch of the tiny file holds every buffer of a step" {
    const card = test_gguf.inklingCard();
    const depth = visits.depthCount(&card);
    const layout: Layout = .of(&card, depth, 1);
    const bytes = InklingFusedRunner.scratchVramBytes(card, .f32);
    try testing.expectEqual(fused_visit.scratchBytes(layout), bytes);
    // The scratch holds at least the attention records of every row.
    try testing.expect(bytes > 4 * fused_visit.bufElems(layout, .records));
}
