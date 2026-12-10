//! The pending plans of the frame tables between the steps of a fused runner with expert frames.
//! `FramePlans` owns the frame store, one `ExpertFrames` table per layer, the plan that each layer
//! queued, the record of the recording that holds the pending plans, the stage of the route ids,
//! and the counters. A runner gives it the command buffer of a step and the ring of its decode
//! recordings. It knows no layer program and no command buffer of its own.
//!
//! Control unit. The tables are the control unit of the frames, and `FrameStore` holds the bytes.
//! This file holds the sequence of the calls on both: when a plan records, when the tables take
//! it, and when it goes.
//!
//! Pending plans. The ring records step t+1 while step t runs, so the plan from the picks of step
//! t rides in the prologue of step t+2. `held` names the recording that holds the pending plans.
//! The ring hook `submitted` gives them to the tables when the queue takes that recording. A
//! recording that the ring drops, resets, or never ends leaves `held` stale, and `syncHeld` then
//! invalidates the tables and drops the queued plans made on them. So no plan of another epoch
//! and no second pending plan reaches `record`. A batch step resolves its plans before it
//! returns: the runner calls `submitHeld` when its submit took the recording, and `dropPlans` or
//! `abandonBatch` when it did not.
//!
//! Route ids. The runner copies the expert ids of each route slot into `route_stage` at the end
//! of a step. Route slot r holds `stage_rows * picks` ids and belongs to layer `route_layers[r]`. A
//! layer can own more than one route slot, as a layer that a step visits twice.
//!
//! Comptime. `FramePlansOf` takes the store and the stage as types, so the unit tests run the
//! sequence of the runner against a store and a stage without a device.
//!
//! Step record. With the `frames` log scope at debug, `notePicks` logs one line for each step: the
//! change of the counter sum since the line before. The lines give a series of loads and
//! evictions over a text. The scope is off by default, and then the step reads no counter.

const std = @import("std");
const builtin = @import("builtin");
const vk = @import("vulkan");

const expert_frames = @import("../../core/expert_frames.zig");
const kernels = @import("../../ops_vulkan/kernels.zig");
const kv_budget = @import("../../core/kv_budget.zig");
const limits = @import("../../core/limits.zig");
const record_ring = @import("../../core/record_ring.zig");
const vulkan_ctx = @import("../../ops_vulkan/vulkan_ctx.zig");
const core_log = @import("../../core/utils/log.zig");
const fused_commands = @import("fused_commands.zig");
const frame_store = @import("frame_store.zig");

const Allocator = std.mem.Allocator;
const ExpertFrames = expert_frames.ExpertFrames;
const DecodeKey = record_ring.DecodeKey;
const VramPreflight = fused_commands.VramPreflight;
const assert = std.debug.assert;

const log = std.log.scoped(.runner);
const log_frames = std.log.scoped(.frames);

/// The test runner fails a test that logs an error, and a refusal test expects these lines.
const refusal_level: std.log.Level = if (builtin.is_test) .debug else .err;

// -- types ------------------------------------------------------------------

/// How init sizes the expert frames.
pub const FramesOption = struct {
    budget: FramesBudget,
    /// The spare frames of each size class, and the most exchanges of one layer per step.
    spare_frames: u32 = 8,
    /// Null takes `SetupInput.family_policy`, the policy of the model family.
    policy: ?expert_frames.Policy = null,
    /// False keeps each expert in the frame of the boot fill: no plan reaches a step, and each
    /// pick outside the device frames reads its host frame. A measurement compares the two forms.
    exchanges: bool = true,
};

pub const FramesBudget = union(enum) {
    /// Exactly this many device frames per layer, and a host frame for each other expert.
    device_frames: u32,
    /// The byte budgets of `planFrames`: device memory and host-visible memory.
    bytes: struct { device: u64, host: u64 },
};

pub const FramesError = frame_store.PlanError || error{FramesPastExperts};

/// The counters of the expert frames of one layer. They only count up.
pub const FrameCounters = struct {
    /// The rows that the layer stepped.
    rows: u64 = 0,
    /// The (row, rank) picks of every route slot: the expert reads of the grouped linears.
    picks: u64 = 0,
    /// The picks that a kernel read from a host frame. The other picks read a device frame.
    host_reads: u64 = 0,
    /// The pairs that the tables took. One pair is one load and one eviction: a host expert moves
    /// into a device frame, and its victim moves into the host frame.
    exchanges: u64 = 0,
    /// The distinct host picks of a step that its plan left in their host frames: past the
    /// exchange budget, with no victim left, or under the margin of the policy.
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

    /// The counts from `before` to `self`. The counters only count up, so `before` comes first.
    pub fn since(self: FrameCounters, before: FrameCounters) FrameCounters {
        var out: FrameCounters = undefined;
        inline for (std.meta.fields(FrameCounters)) |field| {
            const now = @field(self, field.name);
            const then = @field(before, field.name);
            assert(now >= then);
            @field(out, field.name) = now - then;
        }

        return out;
    }

    pub fn print(self: FrameCounters, w: *std.Io.Writer) !void {
        try w.print("{f}\n", .{self});
    }

    pub fn format(self: FrameCounters, w: *std.Io.Writer) std.Io.Writer.Error!void {
        try w.print(
            "rows={d} picks={d} host_reads={d} exchanges={d} deferred={d} refused={d} " ++
                "dropped={d}",
            .{
                self.rows,     self.picks,   self.host_reads, self.exchanges,
                self.deferred, self.refused, self.dropped,
            },
        );
    }
};

/// The recording that holds the pending plans of the tables, or the recording that a call of
/// `recordPlans` writes.
pub const Held = union(enum) {
    /// The batch command buffer of the runner. It resolves before its step returns.
    batch,
    /// The ring buffer and the key of its recording.
    ring: struct { buf: record_ring.Buf, key: DecodeKey },
};

/// The state of the decode ring that `syncHeld` reads.
pub const Ring = record_ring.RecordRing(DecodeKey);

/// The shape of the tables and of the route stage of a runner.
pub const Config = struct {
    option: FramesOption,
    experts: u32,
    /// The device frames of the plan.
    dev: u32,
    /// The picks of one row.
    picks: u32,
    /// The layer of each route slot of the route stage.
    route_layers: []const u32,
    /// The rows of one route slot of the route stage.
    stage_rows: u32,
    /// The most rows of one step.
    step_rows_max: u32,

    /// The bytes of the route stage: the ids of every route slot.
    pub fn stageBytes(self: Config) u64 {
        return @as(u64, @sizeOf(u32)) * self.route_layers.len * self.stage_rows * self.picks;
    }
};

/// What `framesSetup` reads: the part strides of one frame of each layer, and the bytes of the
/// resident weights.
pub const SetupInput = struct {
    option: FramesOption,
    experts: u32,
    picks: u32,
    /// The part strides of each layer, in the arena of the runner.
    strides: []const []const u64,
    /// The device bytes of the weights outside the frames.
    resident: u64,
    /// The policy of the tables when the option names none.
    family_policy: expert_frames.Policy,
};

/// The frame plan of a file and the device bytes that it adds to the preflight.
pub const FramesSetup = struct {
    option: FramesOption,
    frame_plan: expert_frames.FramePlan,
    /// The part strides of each layer, in the arena of the runner.
    strides: []const []const u64,
    /// The resident weights, the device frames, the spare frames, and the frame tables.
    weights: u64,

    pub fn vram(self: FramesSetup, resident: VramPreflight) VramPreflight {
        var out = resident;
        out.weights = self.weights;
        return out;
    }

    /// The KV plan with the weights of the frames in place of the resident weights. The planner
    /// sized the window with every expert resident, so the window keeps a margin.
    pub fn plan(self: FramesSetup, kv_plan: kv_budget.KvPlan) kv_budget.KvPlan {
        var out = kv_plan;
        out.vram.weights = self.weights;
        return out;
    }
};

/// The frames of a runner over the frame store and a host buffer of the device.
pub const FramePlans = FramePlansOf(frame_store.FrameStore, kernels.HostBuffer);

/// The frames of a runner over `Store` and `Stage`. `Store` records the exchanges of a plan with
/// `recordPlan(cb, layer, table, plan)`. `Stage` gives the route ids with `sliceTyped(u32, n)`.
/// Each frees itself with `deinit()`.
pub fn FramePlansOf(comptime Store: type, comptime Stage: type) type {
    return struct {
        const Self = @This();

        option: FramesOption,
        store: Store,
        /// The frame table of each layer: the control unit.
        tables: []ExpertFrames,
        /// The plan of each layer from the picks of the last fenced step, not yet recorded.
        queued: []?expert_frames.Plan,
        /// The pairs of the queued plans: `spare_frames` per layer.
        pairs: []expert_frames.Pair,
        /// The recording that holds the pending plans. Null: no table holds a pending plan.
        held: ?Held,
        /// The expert ids of each route slot of the last step, `Config.stageBytes` bytes.
        route_stage: Stage,
        /// The layer of each route slot.
        route_layers: []u32,
        stage_rows: u32,
        step_rows_max: u32,
        picks: u32,
        /// The ids of one layer over its route slots in one step, and their distinct ids.
        gather: []u32,
        distinct: []u32,
        counters: []FrameCounters,
        /// The steps that `notePicks` noted, and the counter sum of the last step record.
        steps: u64,
        logged: FrameCounters,

        /// The tables of `config` in boot order over `store` and `route_stage`. On success the
        /// plans own both. On an error the caller keeps them.
        pub fn init(gpa: Allocator, store: Store, route_stage: Stage, config: Config) !Self {
            const n_layers = layerCount(config.route_layers);
            assert(n_layers >= 1);
            assert(n_layers <= limits.max_layers);
            assert(config.stage_rows >= config.step_rows_max);
            assert(config.step_rows_max >= 1);
            assert(config.option.policy != null);
            const budget = config.option.spare_frames;
            const experts = config.experts;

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
                    .experts = experts,
                    .frames = experts,
                    .dev = config.dev,
                    .protocol = .read_through,
                    .policy = config.option.policy.?,
                    .exchange_budget = budget,
                    .row_picks = config.picks,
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
            const route_layers = try gpa.dupe(u32, config.route_layers);
            errdefer gpa.free(route_layers);

            // The ids of one layer in one step: its route slots times the rows times the picks.
            var slots_max: usize = 0;
            for (0..n_layers) |layer| {
                const count = std.mem.count(u32, route_layers, &.{@intCast(layer)});
                slots_max = @max(slots_max, count);
            }
            const gather = try gpa.alloc(u32, slots_max * config.step_rows_max * config.picks);
            errdefer gpa.free(gather);
            const distinct = try gpa.alloc(u32, experts);
            errdefer gpa.free(distinct);

            return .{
                .option = config.option,
                .store = store,
                .tables = tables,
                .queued = queued,
                .pairs = pairs,
                .held = null,
                .route_stage = route_stage,
                .route_layers = route_layers,
                .stage_rows = config.stage_rows,
                .step_rows_max = config.step_rows_max,
                .picks = config.picks,
                .gather = gather,
                .distinct = distinct,
                .counters = counters,
                .steps = 0,
                .logged = .{},
            };
        }

        /// Free the store, the route stage, and the host memory. The caller drained every submit.
        pub fn deinit(self: *Self, gpa: Allocator) void {
            self.route_stage.deinit();
            self.store.deinit();
            self.deinitHost(gpa);
        }

        /// Free the host memory alone. After a failed drain the device objects stay.
        pub fn deinitHost(self: *Self, gpa: Allocator) void {
            for (self.tables) |*t| {
                t.deinit(gpa);
            }
            gpa.free(self.tables);
            gpa.free(self.queued);
            gpa.free(self.pairs);
            gpa.free(self.counters);
            gpa.free(self.route_layers);
            gpa.free(self.gather);
            gpa.free(self.distinct);
            self.* = undefined;
        }

        /// The ids of the route stage: every route slot of `stage_rows` rows.
        pub fn stageIds(self: *const Self) usize {
            return self.route_layers.len * @as(usize, self.stage_rows) * self.picks;
        }

        /// The sum of the counters of every layer.
        pub fn total(self: *const Self) FrameCounters {
            var sum: FrameCounters = .{};
            for (self.counters) |c| {
                sum.add(c);
            }

            // Every layer steps every row, so the rows of the sum are the rows of one layer.
            sum.rows = self.counters[0].rows;
            return sum;
        }

        /// Write the counters to `w`: the sum, then one line per layer. The caller owns the
        /// stream and flushes it.
        pub fn print(self: *const Self, w: *std.Io.Writer) !void {
            const sum = self.total();
            try w.print("expert frames: device_frames={d} host_frames={d} layers={d} ", .{
                self.store.dev, self.store.host, self.counters.len,
            });
            try sum.print(w);
            for (self.counters, 0..) |c, layer| {
                try w.print("expert frames layer {d}: ", .{layer});
                try c.print(w);
            }
        }

        /// Give the pending plans of every table to the table: the queue took their recording.
        pub fn submitHeld(self: *Self) void {
            assert(self.held != null);
            for (self.tables, self.counters) |*table, *c| {
                if (!table.pending.held) continue;

                const before = table.counters.exchanges;
                // `held` names this recording, and only it holds the pending plans.
                table.submit() catch unreachable;
                c.exchanges += table.counters.exchanges - before;
            }

            self.held = null;
        }

        /// The ring hook: the queue took the recording of `buf`. The tables take the plans that
        /// it holds before the ring records the next step.
        pub fn submitted(self: *Self, buf: record_ring.Buf) void {
            const held = self.held orelse return;
            switch (held) {
                .batch => unreachable, // A batch step resolves its plans before it returns.
                .ring => |h| if (h.buf != buf) return,
            }

            self.submitHeld();
        }

        /// Drop the pending plans of every table: their recording never reaches the queue. A
        /// queued plan of such a layer was made on the dropped view, so it goes too.
        pub fn dropPlans(self: *Self) void {
            assert(self.held != null);
            for (self.tables, self.queued, self.counters) |*table, *queued, *c| {
                if (!table.pending.held) continue;

                table.invalidate();
                c.dropped += 1;
                if (queued.* != null) {
                    queued.* = null;
                    c.dropped += 1;
                }
            }

            self.held = null;
        }

        /// Drop the pending plans of a ring recording that the ring no longer holds: a reset of
        /// its buffer, an invalidation, or a failed step dropped it. A submit clears `held` in
        /// the hook.
        pub fn syncHeld(self: *Self, ring: *const Ring) void {
            const held = self.held orelse return;
            switch (held) {
                .batch => unreachable, // A batch step resolves its plans before it returns.
                .ring => |h| if (ring.holds(h.buf, h.key)) return,
            }

            self.dropPlans();
        }

        /// Drop the plans of a batch recording that failed before its submit.
        pub fn abandonBatch(self: *Self) void {
            const held = self.held orelse return;
            assert(held == .batch);
            self.dropPlans();
        }

        /// Record the queued plan of each layer into `cb`, the recording `at`, before the first
        /// dispatch of the step. A plan stays queued while another live recording holds the
        /// pending plans.
        pub fn recordPlans(self: *Self, cb: vk.CommandBuffer, at: Held, ring: *const Ring) void {
            if (self.held) |held| {
                assert(held == .ring);
                self.syncHeld(ring);
                if (self.held != null) return;
            }

            for (self.tables, self.queued, self.counters, 0..) |*table, *queued, *c, layer| {
                const plan = queued.* orelse continue;
                queued.* = null;
                self.store.recordPlan(cb, @intCast(layer), table, plan) catch |err| {
                    log.warn("expert frames: layer {d} refused a plan: {t}", .{ layer, err });
                    c.refused += 1;
                    continue;
                };
                assert(table.pending.held);
                self.held = at;
            }
        }

        /// Record the picks of the step that the fence ended, and queue the plan of each layer.
        /// The table equals the device of that step here: its submit came before, and no later
        /// submit.
        pub fn notePicks(self: *Self, n: u32, ring: *const Ring) error{RouteIdOutOfRange}!void {
            assert(n >= 1);
            assert(n <= self.step_rows_max);
            const ids = self.route_stage.sliceTyped(u32, self.stageIds());
            const experts = self.tables[0].config.experts;
            const stride = @as(usize, self.stage_rows) * self.picks;
            // The ids come from the device, and a bad id indexes past a table.
            for (self.route_layers, 0..) |_, r| {
                for (ids[r * stride ..][0 .. n * self.picks]) |e| {
                    if (e >= experts) return error.RouteIdOutOfRange;
                }
            }

            self.syncHeld(ring);
            const budget = self.option.spare_frames;
            for (self.tables, self.queued, self.counters, 0..) |*table, *queued, *c, layer| {
                var gathered: usize = 0;
                for (self.route_layers, 0..) |route_layer, r| {
                    if (route_layer != layer) continue;

                    const picks = ids[r * stride ..][0 .. n * self.picks];
                    c.picks += picks.len;
                    c.host_reads += table.misses(picks);
                    table.touch(picks);
                    @memcpy(self.gather[gathered..][0..picks.len], picks);
                    gathered += picks.len;
                }

                c.rows += n;
                if (gathered == 0) continue;

                const distinct = expert_frames.unionOf(self.gather[0..gathered], self.distinct);
                const pairs = self.pairs[layer * budget ..][0..budget];
                const plan = table.planExchanges(distinct, pairs);
                if (!self.option.exchanges) {
                    assert(queued.* == null);
                    c.deferred += plan.host_picks;
                    continue;
                }
                c.deferred += plan.deferred();
                queued.* = if (plan.pairs.len > 0) plan else null;
            }

            self.logStep(n);
        }

        /// Log the change of the counter sum since the last step record, at the `frames` scope.
        fn logStep(self: *Self, n: u32) void {
            defer self.steps += 1;
            if (!core_log.enabled(.frames, .debug)) return;

            if (self.steps == 0) {
                log_frames.debug("expert frames steps: one line for each step, the change of " ++
                    "the sum of every layer since the line before. rows, picks, host_reads, " ++
                    "and deferred count the picks of the step. exchanges, refused, and dropped " ++
                    "count the plans that the submits took or lost. One exchange is one load " ++
                    "and one eviction: a host expert moves into a device frame, and its " ++
                    "victim moves into the host frame", .{});
            }
            const sum = self.total();
            const step = sum.since(self.logged);
            assert(step.rows == n);
            self.logged = sum;
            log_frames.debug("expert frames step {d}: {f}", .{ self.steps, step });
        }
    };
}

// -- api --------------------------------------------------------------------

/// The frame plan of `in` on the device of `ctx`, or the typed refusal with one line. Each budget
/// form maps through `planFrames`, so a short budget refuses before the first allocation.
pub fn framesSetup(
    arena: Allocator,
    ctx: *const vulkan_ctx.Context,
    in: SetupInput,
) (FramesError || Allocator.Error)!FramesSetup {
    const option = in.option;
    const n_layers = in.strides.len;
    assert(n_layers >= 1);
    if (option.spare_frames > limits.moe_experts_max) {
        refuse("expert frames: {d} spare frames, and the most is {d}", .{
            option.spare_frames, limits.moe_experts_max,
        });
        return error.FramesPastExperts;
    }

    const frame_bytes = try arena.alloc(u64, n_layers);
    var row_bytes: u64 = 0;
    var class_bytes: u64 = 0;
    for (in.strides, frame_bytes, 0..) |parts, *bytes, layer| {
        bytes.* = sumOf(parts);
        row_bytes += bytes.*;
        if (std.mem.indexOfScalar(u64, frame_bytes[0..layer], bytes.*) == null) {
            class_bytes += bytes.*;
        }
    }

    // A count of device frames is the byte budgets that give exactly that count.
    const device_bytes: u64, const host_bytes: u64 = switch (option.budget) {
        .device_frames => |dev| blk: {
            if (dev > in.experts) {
                refuse(
                    "expert frames: {d} device frames per layer, and the file has {d} experts",
                    .{ dev, in.experts },
                );
                return error.FramesPastExperts;
            }
            const spare = option.spare_frames * class_bytes;
            break :blk .{ spare + dev * row_bytes, (in.experts - dev) * row_bytes };
        },
        .bytes => |b| .{ b.device, b.host },
    };
    const plan = try frame_store.planOrRefuse(.{
        .frame_bytes = frame_bytes,
        .experts = in.experts,
        .device_bytes = device_bytes,
        .host_bytes = host_bytes,
        .spare_frames = option.spare_frames,
        .protocol = .read_through,
        .row_picks = in.picks,
    });
    if (option.budget == .device_frames) assert(plan.dev == option.budget.device_frames);

    const stride = frame_store.tableStride(in.experts, ctx.buffer_limits.offset_alignment);
    const table_bytes = n_layers * stride;
    var resolved = option;
    resolved.policy = option.policy orelse in.family_policy;
    return .{
        .option = resolved,
        .frame_plan = plan,
        .strides = in.strides,
        .weights = in.resident + plan.device_bytes + table_bytes,
    };
}

// -- helpers ----------------------------------------------------------------

/// The layers of the route slots: one more than the largest layer. Every layer below it must own
/// a route slot, because every layer steps every row.
fn layerCount(route_layers: []const u32) u32 {
    assert(route_layers.len >= 1);
    const n = std.mem.max(u32, route_layers) + 1;
    for (0..n) |layer| {
        assert(std.mem.indexOfScalar(u32, route_layers, @intCast(layer)) != null);
    }

    return n;
}

fn sumOf(values: []const u64) u64 {
    var total: u64 = 0;
    for (values) |v| {
        total += v;
    }

    return total;
}

fn refuse(comptime fmt: []const u8, args: anytype) void {
    switch (refusal_level) {
        .err => log.err(fmt, args),
        else => log.debug(fmt, args),
    }
}

// -- tests ------------------------------------------------------------------

const testing = std.testing;

/// A store that records the plan into the table and keeps no byte, so the sequence runs without
/// a device.
const FakeStore = struct {
    dev: u32,
    host: u32,
    copies: [3][spare]expert_frames.FrameCopy = undefined,
    recorded: u32 = 0,

    const spare = 2;

    pub fn recordPlan(
        self: *FakeStore,
        cb: vk.CommandBuffer,
        layer: u32,
        table: *ExpertFrames,
        plan: expert_frames.Plan,
    ) expert_frames.RecordError!void {
        assert(cb == .null_handle);
        _ = layer;
        _ = try table.record(plan, .{
            .victims_to_spare = &self.copies[0],
            .host_to_device = &self.copies[1],
            .spare_to_host = &self.copies[2],
        });
        self.recorded += 1;
    }

    pub fn deinit(self: *FakeStore) void {
        self.* = undefined;
    }
};

/// A route stage in host memory.
const FakeStage = struct {
    ids: [test_layers.len * test_rows * 2]u32 = @splat(0),

    pub fn sliceTyped(self: *FakeStage, comptime T: type, n: usize) []T {
        comptime assert(T == u32);
        return self.ids[0..n];
    }

    pub fn deinit(self: *FakeStage) void {
        self.* = undefined;
    }
};

const TestPlans = FramePlansOf(FakeStore, FakeStage);

/// Two layers of 8 experts with 4 device frames, 2 picks a row, and one route slot a layer.
const test_layers = [_]u32{ 0, 1 };
const test_rows = 2;

fn testPlans() !TestPlans {
    return testPlansWith(true);
}

fn testPlansWith(exchanges: bool) !TestPlans {
    return TestPlans.init(testing.allocator, .{ .dev = 4, .host = 4 }, .{}, .{
        .option = .{
            .budget = .{ .device_frames = 4 },
            .spare_frames = FakeStore.spare,
            .policy = .{},
            .exchanges = exchanges,
        },
        .experts = 8,
        .dev = 4,
        .picks = 2,
        .route_layers = &test_layers,
        .stage_rows = test_rows,
        .step_rows_max = test_rows,
    });
}

/// Note the picks of the host experts `hosts` on every row of every layer until each layer queues
/// a plan. A pending plan puts its host picks in the view of the planner, so a second plan needs
/// other host experts.
fn queuePlans(p: *TestPlans, ring: *const Ring, hosts: [2]u32) !void {
    for (&p.route_stage.ids, 0..) |*id, i| {
        id.* = hosts[i % 2];
    }

    var steps: u32 = 0;
    while (steps < 16) : (steps += 1) {
        try p.notePicks(test_rows, ring);
        if (p.queued[0] != null and p.queued[1] != null) return;
    }

    return error.TestNoPlanQueued;
}

fn pendingCount(p: *const TestPlans) u32 {
    var n: u32 = 0;
    for (p.tables) |*t| {
        n += @intFromBool(t.pending.held);
    }

    return n;
}

test "FramePlans: a ring recording holds the plans until the queue takes that buffer" {
    var p = try testPlans();
    defer p.deinit(testing.allocator);
    var ring: Ring = .{};
    try queuePlans(&p, &ring, .{ 6, 7 });

    const key_a: DecodeKey = .{ .pos = 3 };
    _ = ring.beginRecord(.a);
    p.recordPlans(.null_handle, .{ .ring = .{ .buf = .a, .key = key_a } }, &ring);
    ring.endRecord(.a, key_a);
    try testing.expectEqual(@as(u32, 2), pendingCount(&p));
    try testing.expectEqual(@as(u32, 2), p.store.recorded);

    // A second recording while the first one lives records no plan: one pending plan at most.
    try queuePlans(&p, &ring, .{ 4, 5 });
    const key_b: DecodeKey = .{ .pos = 4 };
    _ = ring.beginRecord(.b);
    p.recordPlans(.null_handle, .{ .ring = .{ .buf = .b, .key = key_b } }, &ring);
    ring.endRecord(.b, key_b);
    try testing.expectEqual(@as(u32, 2), p.store.recorded);
    try testing.expect(p.queued[0] != null);

    // The submit of the other buffer leaves the plans pending. The submit of the held buffer
    // gives them to the tables.
    p.submitted(.b);
    try testing.expectEqual(@as(u32, 2), pendingCount(&p));
    p.submitted(.a);
    try testing.expect(p.held == null);
    try testing.expectEqual(@as(u32, 0), pendingCount(&p));
    try testing.expect(p.total().exchanges > 0);
    try testing.expectEqual(@as(u64, 0), p.total().dropped);
    try testing.expectEqual(@as(u64, 0), p.total().refused);
}

test "FramePlans: a recording that the ring drops takes its pending and queued plans with it" {
    var p = try testPlans();
    defer p.deinit(testing.allocator);
    var ring: Ring = .{};
    try queuePlans(&p, &ring, .{ 6, 7 });

    const key: DecodeKey = .{ .pos = 0 };
    _ = ring.beginRecord(.a);
    p.recordPlans(.null_handle, .{ .ring = .{ .buf = .a, .key = key } }, &ring);
    ring.endRecord(.a, key);
    try queuePlans(&p, &ring, .{ 4, 5 });
    const epochs = [2]u64{ p.tables[0].epoch, p.tables[1].epoch };

    // The ring still holds the recording, so `syncHeld` keeps the plans.
    p.syncHeld(&ring);
    try testing.expect(p.held != null);
    _ = ring.invalidate();
    p.syncHeld(&ring);
    try testing.expect(p.held == null);
    try testing.expectEqual(@as(u32, 0), pendingCount(&p));
    for (p.tables, p.queued, epochs) |*t, q, before| {
        try testing.expect(q == null);
        try testing.expect(t.epoch > before);
    }
    // Each layer dropped its pending plan and its queued plan.
    try testing.expectEqual(@as(u64, 4), p.total().dropped);
    try testing.expectEqual(@as(u64, 0), p.total().exchanges);
}

test "FramePlans: a batch recording resolves at its submit, and a failed one drops its plans" {
    var p = try testPlans();
    defer p.deinit(testing.allocator);
    var ring: Ring = .{};

    // The queue took the batch recording.
    try queuePlans(&p, &ring, .{ 6, 7 });
    p.recordPlans(.null_handle, .batch, &ring);
    try testing.expect(p.held.? == .batch);
    p.submitHeld();
    try testing.expectEqual(@as(u32, 0), pendingCount(&p));
    const exchanges = p.total().exchanges;
    try testing.expect(exchanges > 0);

    // The batch recording failed before its submit.
    try queuePlans(&p, &ring, .{ 4, 5 });
    p.recordPlans(.null_handle, .batch, &ring);
    p.abandonBatch();
    try testing.expect(p.held == null);
    try testing.expectEqual(@as(u32, 0), pendingCount(&p));
    try testing.expectEqual(exchanges, p.total().exchanges);
    try testing.expectEqual(@as(u64, 2), p.total().dropped);
    // A step with no held recording abandons nothing.
    p.abandonBatch();
    try testing.expectEqual(@as(u64, 2), p.total().dropped);
}

test "FramePlans: a route id past the experts refuses and changes no table" {
    var p = try testPlans();
    defer p.deinit(testing.allocator);
    const ring: Ring = .{};
    const ids = &p.route_stage.ids;
    @memset(ids, 1);
    ids[ids.len - 1] = 8;
    const clock = p.tables[1].clock;
    try testing.expectError(error.RouteIdOutOfRange, p.notePicks(test_rows, &ring));
    try testing.expectEqual(clock, p.tables[1].clock);
    try testing.expectEqual(@as(u64, 0), p.total().picks);
}

test "FramePlans: with the exchanges off, the boot frames stay and each host pick defers" {
    var p = try testPlansWith(false);
    defer p.deinit(testing.allocator);
    var ring: Ring = .{};
    for (&p.route_stage.ids, 0..) |*id, i| {
        id.* = @as(u32, 6) + @as(u32, @intCast(i % 2));
    }

    // The steps of `queuePlans` queue a plan in each layer with the exchanges on.
    const steps = 16;
    for (0..steps) |_| {
        try p.notePicks(test_rows, &ring);
    }

    p.recordPlans(.null_handle, .batch, &ring);
    try testing.expect(p.held == null);
    try testing.expectEqual(@as(u32, 0), p.store.recorded);
    for (p.queued) |q| {
        try testing.expect(q == null);
    }

    // Experts 6 and 7 stay in host frames: each pick reads its host frame, and each step defers
    // both distinct host picks of each layer.
    const sum = p.total();
    try testing.expectEqual(@as(u64, steps * test_rows), sum.rows);
    try testing.expectEqual(sum.picks, sum.host_reads);
    try testing.expectEqual(@as(u64, steps * 2 * test_layers.len), sum.deferred);
    try testing.expectEqual(@as(u64, 0), sum.exchanges);
    try testing.expectEqual(@as(u64, steps), p.steps);
}

test "FrameCounters: since gives the counts of one step, and the line names each counter" {
    const before: FrameCounters = .{ .rows = 3, .picks = 24, .host_reads = 5, .exchanges = 2 };
    const after: FrameCounters = .{
        .rows = 4,
        .picks = 32,
        .host_reads = 9,
        .exchanges = 3,
        .deferred = 1,
        .refused = 0,
        .dropped = 2,
    };
    const step = after.since(before);
    try testing.expectEqual(@as(u64, 1), step.rows);
    try testing.expectEqual(@as(u64, 8), step.picks);
    try testing.expectEqual(@as(u64, 4), step.host_reads);
    try testing.expectEqual(@as(u64, 1), step.exchanges);
    try testing.expectEqual(@as(u64, 2), step.dropped);
    try testing.expectEqual(after, after.since(.{}));

    var buf: [128]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try step.print(&w);
    try testing.expectEqualStrings("rows=1 picks=8 host_reads=4 exchanges=1 deferred=1 " ++
        "refused=0 dropped=2\n", w.buffered());
}
