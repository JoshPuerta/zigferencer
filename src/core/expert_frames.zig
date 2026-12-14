//! The expert frames of one MoE layer: the frame table, its two step protocols, and the pure maps
//! and budget that size it. A part of the experts sits in device frames. The other experts sit in
//! host frames, or they have no frame.
//!
//! Control unit. This file holds the table and its decisions alone. It has no device type, no file
//! access, and no allocation after `init`. The frame store of a runner owns the bytes. It records
//! the copy lists that `record` returns and the loads that `ensure` returns.
//!
//! State. `frame_of[e]` is the frame of expert `e`, or `no_frame`. `owner[f]` is the expert whose
//! entry names frame `f`, or `no_expert`. Frames below `dev` are device frames, and the other
//! frames are host frames. `key[e]` is the policy key, and `pinned[e]` is a pin of the stop
//! protocol. The bytes in a frame are not state of this file. The scrub test of the frame store
//! compares them with the file range of the expert that the table names.
//!
//! Protocols. A table keeps one protocol for its whole life, so the two protocols never mix.
//! Read-through: each expert has a frame and a kernel reads either tier. After a step the host
//! records the picks with `touch`, and `planExchanges` pairs each admitted host pick with a device
//! victim. Stop: a step stops after the top-k of each layer. `ensure` pins the picks and loads each
//! pick that is not in a device frame before the dispatch. `unpinAll` ends the pins at the fence.
//!
//! Invariants. `assertTable` runs at the entry and the exit of each transition. It reads each
//! entry and each frame one time, so its cost is O(experts + frames).
//!   1. An entry names a frame in range, and `owner` is the inverse of `frame_of`. So no two
//!      experts share a frame.
//!   2. A pinned expert is in a device frame. Only `ensure` sets a pin.
//!   3. With the recency key, no key is above the clock. A key from outside the unit must keep it.
//!   4. Read-through: no pin, and each expert has a frame. Frames equal experts, so the table is a
//!      permutation of the frames.
//!
//! Victim and admission. The victim is the device expert with the least key that is not pinned and
//! not excluded. A tie goes to the lower id. The planner finds the victim first and then tests the
//! admission with both ids: the key of the pick must be above `margin` times the key of the victim.
//! A pick that fails the test leaves its victim for the next pick.
//!
//! Pending plan. The decode ring records step t+1 while step t runs, so a plan rides in the
//! prologue of a later step. The planner reads the table plus the pending plan. `record` takes a
//! plan for a recorded step, `submit` gives it to the table, and `invalidate` drops it. A plan
//! carries the epoch of the view that it was made on. A record and a drop move the epoch, so
//! `record` refuses each plan that was made on a dropped plan. `record` also checks each pair
//! against the table before it returns the first copy. Without the check a stale pair can name a
//! device expert as its host pick, and the copy offset of the host frame goes below zero.
//!
//! Prologue. The three copy calls and the table write of a plan must all run before the first
//! dispatch of the step. Between them a frame holds the bytes of another expert. Pair i uses spare
//! frame i. No two regions of one copy call share a target, because a plan names each expert once.
//!
//! Stop protocol bounds. `ensure` refuses duplicate picks, an id out of range, and picks that the
//! unpinned device frames cannot hold. Each refusal returns before any change. With the capacity
//! clause `ensure` always ends, and it loads exactly the picks outside the device frames. A visit
//! that picks more experts than `dev` runs in groups from `groupsFor`.
//!
//! Index maps. A stacked expert tensor holds element (input i, output r, expert e) at index
//! `i + n_in * (r + n_out * e)`. A block holds `block_elems` elements, so an expert starts on a
//! block when `block_elems` divides `n_in * n_out`. A kernel reads frame f from the device part at
//! index f when f < dev, and from the host part at index f - dev otherwise.
//!
//! Budget. The frame counts are inputs of `init`. `planFrames` computes them from byte budgets that
//! the caller gives, because a failed allocation of host-visible memory can remove the device. So
//! the unit never learns a capacity from a failed allocation.

const std = @import("std");
const limits = @import("limits.zig");

const assert = std.debug.assert;
const Allocator = std.mem.Allocator;

// -- constants --------------------------------------------------------------

/// The entry of an expert that has no frame.
pub const no_frame: u32 = std.math.maxInt(u32);

/// The owner of a frame that no entry names.
pub const no_expert: u32 = std.math.maxInt(u32);

/// The largest frame that `planFrames` accepts. It keeps each byte product of the budget in a
/// `u64`: 256 experts, 64 layers, and 2^32 bytes give 2^46.
const frame_bytes_max: u64 = 1 << 32;

// -- types ------------------------------------------------------------------

/// A set of expert ids of one layer.
pub const ExpertSet = std.StaticBitSet(limits.moe_experts_max);

/// The step protocol of a table.
pub const Protocol = enum { read_through, stop };

/// The aged count: one count per pick, and every count halves each `half_life` clock ticks.
pub const AgedCount = struct {
    /// A half-life of 0 never halves.
    half_life: u32 = 64,
};

/// The policy key of an expert.
pub const KeyRule = union(enum) {
    /// The clock reading of the last pick.
    recency,
    aged_count: AgedCount,
};

pub const Policy = struct {
    key_rule: KeyRule = .{ .aged_count = .{} },
    /// A host pick is exchanged only when its key is above `margin` times the key of its victim.
    margin: u32 = 2,
};

/// The shape and the policy of one table. `planFrames` gives `dev` and `frames`.
pub const Config = struct {
    experts: u32,
    /// The device frames plus the host frames.
    frames: u32,
    dev: u32,
    protocol: Protocol,
    policy: Policy = .{},
    /// The most pairs of one plan. A plan pair uses one spare frame of the size class.
    exchange_budget: u32 = 8,
    /// The picks of one row. The stop protocol needs this many device frames.
    row_picks: u32 = 8,
};

pub const ConfigError = error{
    ExpertCountOutOfRange,
    FrameCountOutOfRange,
    ReadThroughNeedsEveryFrame,
    StopNeedsRowFrames,
};

/// One exchange: host pick `host` takes the device frame of `victim`, and the victim takes the
/// host frame.
pub const Pair = struct { host: u32, victim: u32 };

/// The exchanges of one step. `epoch` names the view that the planner read.
pub const Plan = struct {
    pairs: []const Pair,
    epoch: u64,
    /// The picks that were outside the device frames of the view.
    host_picks: u32,

    /// The host picks that the plan leaves in their host frames.
    pub fn deferred(self: Plan) u32 {
        assert(self.pairs.len <= self.host_picks);
        return self.host_picks - @as(u32, @intCast(self.pairs.len));
    }
};

/// One region of a copy call. `src` and `dst` are frames, or spare frames in the lists that
/// name a spare.
pub const FrameCopy = struct { src: u32, dst: u32 };

/// The three copy calls of a prologue, in record order. Pair i of the plan is region i of each.
pub const FrameCopies = struct {
    victims_to_spare: []FrameCopy,
    host_to_device: []FrameCopy,
    spare_to_host: []FrameCopy,
};

/// One load of the stop protocol: copy the file bytes of `expert` into device frame `frame`.
pub const Load = struct { expert: u32, frame: u32 };

pub const Ensured = struct {
    loads: []const Load,
    evictions: u32,
};

pub const EnsureError = error{ InvalidPicks, OverCapacity };

pub const RecordError = error{ PlanPending, StalePlan };

/// The counters of one table. They only count up.
pub const Counters = struct {
    exchanges: u64 = 0,
    loads: u64 = 0,
    evictions: u64 = 0,
};

/// The first clause of the table invariant that a table breaks.
pub const Fault = enum {
    shape,
    frame_out_of_range,
    owner_mismatch,
    owner_dangling,
    pin_off_device,
    pin_count,
    key_above_clock,
    read_through_pinned,
    read_through_unframed,
    pending_over_budget,
};

/// The plan of the one recorded step that is not yet submitted.
pub const PendingPlan = struct {
    /// Room for `exchange_budget` pairs, from `init`.
    storage: []Pair,
    len: u32 = 0,
    held: bool = false,

    pub fn pairs(self: *const PendingPlan) []const Pair {
        assert(self.held or self.len == 0);
        return self.storage[0..self.len];
    }
};

/// The frame table of one layer.
pub const ExpertFrames = struct {
    config: Config,
    frame_of: []u32,
    owner: []u32,
    key: []u64,
    pinned: []bool,
    pin_count: u32 = 0,
    clock: u64 = 0,
    pending: PendingPlan,
    /// Moves at each record and at each drop of a pending plan.
    epoch: u64 = 0,
    counters: Counters = .{},

    /// Allocate the table and boot it: expert e takes frame e, so experts `0 .. dev - 1` start in
    /// device frames. An expert at or past `frames` has no frame.
    pub fn init(gpa: Allocator, config: Config) (ConfigError || Allocator.Error)!ExpertFrames {
        try checkConfig(config);

        const frame_of = try gpa.alloc(u32, config.experts);
        errdefer gpa.free(frame_of);
        const owner = try gpa.alloc(u32, config.frames);
        errdefer gpa.free(owner);
        const key = try gpa.alloc(u64, config.experts);
        errdefer gpa.free(key);
        const pinned = try gpa.alloc(bool, config.experts);
        errdefer gpa.free(pinned);
        const storage = try gpa.alloc(Pair, config.exchange_budget);

        for (frame_of, 0..) |*f, e| {
            f.* = if (e < config.frames) @intCast(e) else no_frame;
        }

        for (owner, 0..) |*o, f| {
            o.* = @intCast(f);
        }

        @memset(key, 0);
        @memset(pinned, false);
        const self: ExpertFrames = .{
            .config = config,
            .frame_of = frame_of,
            .owner = owner,
            .key = key,
            .pinned = pinned,
            .pending = .{ .storage = storage },
        };
        self.assertTable();
        return self;
    }

    pub fn deinit(self: *ExpertFrames, gpa: Allocator) void {
        gpa.free(self.pending.storage);
        gpa.free(self.pinned);
        gpa.free(self.key);
        gpa.free(self.owner);
        gpa.free(self.frame_of);
        self.* = undefined;
    }

    // -- queries --------------------------------------------------------

    pub fn frameOf(self: *const ExpertFrames, e: u32) ?u32 {
        assert(e < self.config.experts);
        const f = self.frame_of[e];
        return if (f == no_frame) null else f;
    }

    pub fn onDevice(self: *const ExpertFrames, e: u32) bool {
        assert(e < self.config.experts);
        return self.frame_of[e] < self.config.dev;
    }

    /// The picks that are outside the device frames.
    pub fn misses(self: *const ExpertFrames, picks: []const u32) u32 {
        var n: u32 = 0;
        for (picks) |e| {
            n += @intFromBool(!self.onDevice(e));
        }

        assert(n <= picks.len);
        return n;
    }

    /// The first broken clause of the table invariant, or null. It reads each entry and each
    /// frame one time.
    pub fn tableFault(self: *const ExpertFrames) ?Fault {
        const c = self.config;
        if (self.frame_of.len != c.experts or self.owner.len != c.frames) return .shape;
        if (self.key.len != c.experts or self.pinned.len != c.experts) return .shape;
        if (c.dev > c.frames or c.frames > c.experts) return .shape;
        if (self.pending.len > self.pending.storage.len) return .pending_over_budget;

        var pins: u32 = 0;
        for (self.frame_of, 0..) |f, e| {
            if (f != no_frame and f >= c.frames) return .frame_out_of_range;
            if (f != no_frame and self.owner[f] != e) return .owner_mismatch;
            if (self.pinned[e] and !(f < c.dev)) return .pin_off_device;
            if (c.policy.key_rule == .recency and self.key[e] > self.clock) {
                return .key_above_clock;
            }
            if (c.protocol == .read_through and f == no_frame) return .read_through_unframed;
            pins += @intFromBool(self.pinned[e]);
        }

        for (self.owner, 0..) |o, f| {
            if (o != no_expert and (o >= c.experts or self.frame_of[o] != f)) {
                return .owner_dangling;
            }
        }

        if (pins != self.pin_count) return .pin_count;
        if (c.protocol == .read_through and pins != 0) return .read_through_pinned;
        return null;
    }

    pub fn assertTable(self: *const ExpertFrames) void {
        assert(self.tableFault() == null);
    }

    // -- transitions: both protocols ------------------------------------

    /// Record the picks of one visit: one clock tick, then the key rule for each pick. A pick
    /// that occurs twice counts twice under the aged count.
    pub fn touch(self: *ExpertFrames, picks: []const u32) void {
        self.assertTable();
        defer self.assertTable();

        const now = self.clock + 1;
        switch (self.config.policy.key_rule) {
            .recency => for (picks) |e| {
                assert(e < self.config.experts);
                self.key[e] = now;
            },
            .aged_count => |aged| {
                for (picks) |e| {
                    assert(e < self.config.experts);
                    self.key[e] += 1;
                }

                if (aged.half_life != 0 and now % aged.half_life == 0) {
                    for (self.key) |*k| {
                        k.* /= 2;
                    }
                }
            },
        }

        self.clock = now;
    }

    /// The device expert with the least key that is not pinned and not in `exclude`. A tie goes
    /// to the lower id.
    pub fn victim(self: *const ExpertFrames, exclude: *const ExpertSet) ?u32 {
        const on_device = self.deviceSet();
        return self.victimAmong(&on_device, exclude);
    }

    // -- transitions: read-through --------------------------------------

    /// Pair each admitted host pick of the view with a victim, at most `exchange_budget` pairs.
    /// The view is the table plus the pending plan. `picks` holds distinct ids.
    pub fn planExchanges(self: *const ExpertFrames, picks: []const u32, out: []Pair) Plan {
        assert(self.config.protocol == .read_through);
        assert(out.len >= self.config.exchange_budget);
        self.assertTable();

        const view = self.viewDeviceSet();
        var excluded = ExpertSet.initEmpty();
        for (picks) |e| {
            assert(e < self.config.experts);
            assert(!excluded.isSet(e));
            excluded.set(e);
        }

        // The victim depends on the excluded set alone, so it stays valid until a pair adds one.
        var len: u32 = 0;
        var host_picks: u32 = 0;
        var cached: ?u32 = null;
        var cache_valid = false;
        for (picks) |h| {
            if (view.isSet(h)) continue;

            host_picks += 1;
            if (len == self.config.exchange_budget) continue;

            if (!cache_valid) {
                cached = self.victimAmong(&view, &excluded);
                cache_valid = true;
            }
            const v = cached orelse continue;
            if (!self.admit(h, v)) continue;

            out[len] = .{ .host = h, .victim = v };
            len += 1;
            excluded.set(v);
            cache_valid = false;
        }

        assert(len <= host_picks);
        assert(len <= self.config.exchange_budget);
        return .{ .pairs = out[0..len], .epoch = self.epoch, .host_picks = host_picks };
    }

    /// The checks of one exchange: `host` is in a host frame, `victim` is in a device frame, and
    /// neither has a pin.
    pub fn exchangeOk(self: *const ExpertFrames, host: u32, victim_id: u32) bool {
        if (host >= self.config.experts or victim_id >= self.config.experts) return false;

        const fh = self.frame_of[host];
        const fd = self.frame_of[victim_id];
        if (fh == no_frame or fd == no_frame) return false;
        if (fh < self.config.dev or fd >= self.config.dev) return false;
        if (self.pinned[host] or self.pinned[victim_id]) return false;
        return true;
    }

    /// Each pair passes the checks of one exchange on the table as it is, and the plan names each
    /// expert one time. Such a plan in one batch equals its pairs in sequence.
    pub fn checkPlan(self: *const ExpertFrames, pairs: []const Pair) bool {
        if (pairs.len > self.config.exchange_budget) return false;

        var named = ExpertSet.initEmpty();
        for (pairs) |x| {
            if (!self.exchangeOk(x.host, x.victim)) return false;
            if (named.isSet(x.host) or named.isSet(x.victim)) return false;
            named.set(x.host);
            named.set(x.victim);
        }

        return true;
    }

    /// Take `plan` as the plan of a recorded step, and return its three copy lists in `buf`.
    /// Refuses a second pending plan and a stale plan before any change.
    pub fn record(self: *ExpertFrames, plan: Plan, buf: FrameCopies) RecordError!FrameCopies {
        assert(self.config.protocol == .read_through);
        assert(buf.victims_to_spare.len >= plan.pairs.len);
        assert(buf.host_to_device.len >= plan.pairs.len);
        assert(buf.spare_to_host.len >= plan.pairs.len);
        self.assertTable();
        defer self.assertTable();

        if (self.pending.held) return error.PlanPending;
        if (plan.epoch != self.epoch) return error.StalePlan;
        if (!self.checkPlan(plan.pairs)) return error.StalePlan;

        const n = plan.pairs.len;
        for (plan.pairs, 0..) |x, i| {
            const fh = self.frame_of[x.host];
            const fd = self.frame_of[x.victim];
            const spare: u32 = @intCast(i);
            buf.victims_to_spare[i] = .{ .src = fd, .dst = spare };
            buf.host_to_device[i] = .{ .src = fh, .dst = fd };
            buf.spare_to_host[i] = .{ .src = spare, .dst = fh };
        }

        @memcpy(self.pending.storage[0..n], plan.pairs);
        self.pending.len = @intCast(n);
        self.pending.held = true;
        self.epoch += 1;
        return .{
            .victims_to_spare = buf.victims_to_spare[0..n],
            .host_to_device = buf.host_to_device[0..n],
            .spare_to_host = buf.spare_to_host[0..n],
        };
    }

    /// Submit the recorded step: the table takes the pending plan. The view does not change.
    pub fn submit(self: *ExpertFrames) error{NoPendingPlan}!void {
        assert(self.config.protocol == .read_through);
        if (!self.pending.held) return error.NoPendingPlan;

        const n = self.pending.len;
        self.pending.held = false;
        self.pending.len = 0;
        // Only a submit changes the frames of a read-through table, and `record` checked the plan
        // against the same frames.
        self.commitPlan(self.pending.storage[0..n]) catch unreachable;
    }

    /// Drop the recording of a step and its plan. Each plan made on the dropped plan goes stale.
    pub fn invalidate(self: *ExpertFrames) void {
        assert(self.config.protocol == .read_through);
        self.assertTable();
        defer self.assertTable();

        if (!self.pending.held) return;

        self.pending.held = false;
        self.pending.len = 0;
        self.epoch += 1;
    }

    /// Apply a plan to the table, after a check of every pair before the first change.
    fn commitPlan(self: *ExpertFrames, pairs: []const Pair) error{StalePlan}!void {
        assert(self.config.protocol == .read_through);
        assert(!self.pending.held);
        self.assertTable();
        defer self.assertTable();

        if (!self.checkPlan(pairs)) return error.StalePlan;

        for (pairs) |x| {
            self.exchange(x.host, x.victim);
        }

        self.counters.exchanges += pairs.len;
    }

    // -- transitions: stop ----------------------------------------------

    /// The picks are distinct ids in range.
    pub fn picksOk(self: *const ExpertFrames, picks: []const u32) bool {
        var seen = ExpertSet.initEmpty();
        for (picks) |e| {
            if (e >= self.config.experts or seen.isSet(e)) return false;
            seen.set(e);
        }

        return true;
    }

    /// The capacity clause: the pinned device experts outside the picks plus the picks fit the
    /// device frames.
    pub fn fits(self: *const ExpertFrames, picks: []const u32) bool {
        return self.pinnedOutside(picks) + picks.len <= self.config.dev;
    }

    /// Pin each pick and make it a device expert. A pick outside the device frames takes the
    /// first free device frame, else the frame of the victim. Refuses before any change.
    pub fn ensure(self: *ExpertFrames, picks: []const u32, loads_out: []Load) EnsureError!Ensured {
        assert(self.config.protocol == .stop);
        assert(loads_out.len >= picks.len);
        self.assertTable();
        defer self.assertTable();

        if (!self.picksOk(picks)) return error.InvalidPicks;
        if (!self.fits(picks)) return error.OverCapacity;

        for (picks) |e| {
            self.pin(e);
        }

        var loads: u32 = 0;
        var evictions: u32 = 0;
        const none = ExpertSet.initEmpty();
        for (picks) |e| {
            if (self.onDevice(e)) continue;

            const f = self.freeDeviceFrame() orelse blk: {
                // The capacity clause leaves an unpinned device expert for each miss.
                const v = self.victim(&none).?;
                const fv = self.frame_of[v];
                self.evict(v);
                evictions += 1;
                break :blk fv;
            };
            self.unmap(e);
            self.load(e, f);
            loads_out[loads] = .{ .expert = e, .frame = f };
            loads += 1;
        }

        assert(loads <= picks.len);
        assert(evictions <= loads);
        self.counters.loads += loads;
        self.counters.evictions += evictions;
        return .{ .loads = loads_out[0..loads], .evictions = evictions };
    }

    /// End every pin, at the fence of the visit.
    pub fn unpinAll(self: *ExpertFrames) void {
        assert(self.config.protocol == .stop);
        self.assertTable();
        defer self.assertTable();

        @memset(self.pinned, false);
        self.pin_count = 0;
    }

    // -- table edits ----------------------------------------------------

    fn deviceSet(self: *const ExpertFrames) ExpertSet {
        var set = ExpertSet.initEmpty();
        for (self.frame_of, 0..) |f, e| {
            if (f < self.config.dev) {
                set.set(e);
            }
        }

        return set;
    }

    /// The device experts of the table plus the pending plan.
    fn viewDeviceSet(self: *const ExpertFrames) ExpertSet {
        var set = self.deviceSet();
        for (self.pending.pairs()) |x| {
            assert(!set.isSet(x.host));
            assert(set.isSet(x.victim));
            set.set(x.host);
            set.unset(x.victim);
        }

        return set;
    }

    fn victimAmong(
        self: *const ExpertFrames,
        on_device: *const ExpertSet,
        exclude: *const ExpertSet,
    ) ?u32 {
        var best: ?u32 = null;
        for (0..self.config.experts) |i| {
            const e: u32 = @intCast(i);
            if (!on_device.isSet(e) or self.pinned[e] or exclude.isSet(e)) continue;

            if (best) |b| {
                if (self.key[e] < self.key[b]) {
                    best = e;
                }
            } else {
                best = e;
            }
        }

        return best;
    }

    fn admit(self: *const ExpertFrames, host: u32, victim_id: u32) bool {
        const bar = @as(u128, self.config.policy.margin) * self.key[victim_id];
        return bar < self.key[host];
    }

    /// Exchange the frames of host expert `host` and device expert `victim_id`.
    fn exchange(self: *ExpertFrames, host: u32, victim_id: u32) void {
        assert(self.exchangeOk(host, victim_id));

        const fh = self.frame_of[host];
        const fd = self.frame_of[victim_id];
        self.frame_of[host] = fd;
        self.frame_of[victim_id] = fh;
        self.owner[fd] = host;
        self.owner[fh] = victim_id;
    }

    /// Take the frame of `e` out of the table. No byte moves.
    fn unmap(self: *ExpertFrames, e: u32) void {
        const f = self.frame_of[e];
        if (f == no_frame) return;

        assert(self.owner[f] == e);
        self.owner[f] = no_expert;
        self.frame_of[e] = no_frame;
    }

    fn evict(self: *ExpertFrames, e: u32) void {
        assert(!self.pinned[e]);
        assert(self.frame_of[e] != no_frame);
        self.unmap(e);
    }

    fn load(self: *ExpertFrames, e: u32, f: u32) void {
        assert(self.frame_of[e] == no_frame);
        assert(self.owner[f] == no_expert);
        self.frame_of[e] = f;
        self.owner[f] = e;
    }

    fn pin(self: *ExpertFrames, e: u32) void {
        if (self.pinned[e]) return;

        self.pinned[e] = true;
        self.pin_count += 1;
    }

    fn freeDeviceFrame(self: *const ExpertFrames) ?u32 {
        for (self.owner[0..self.config.dev], 0..) |o, f| {
            if (o == no_expert) return @intCast(f);
        }

        return null;
    }

    /// The pinned device experts that are not in `picks`. An id out of range names no expert.
    fn pinnedOutside(self: *const ExpertFrames, picks: []const u32) u32 {
        var in_picks = ExpertSet.initEmpty();
        for (picks) |e| {
            if (e < self.config.experts) {
                in_picks.set(e);
            }
        }

        var n: u32 = 0;
        for (self.pinned, 0..) |p, e| {
            n += @intFromBool(p and self.frame_of[e] < self.config.dev and !in_picks.isSet(e));
        }

        return n;
    }
};

/// The storage tier of a frame.
pub const Tier = enum { device, host };

/// Where a kernel reads frame f: the tier and the frame index inside the part of that tier.
pub const TierIndex = struct { tier: Tier, index: u32 };

/// One stacked expert tensor of the file. Element (input i, output r, expert e) is at index
/// `i + n_in * (r + n_out * e)`.
pub const StackedTensor = struct {
    /// The file offset of the first byte of the tensor data.
    base: u64,
    n_in: u32,
    n_out: u32,
    experts: u32,
    block_elems: u32,
    block_bytes: u32,
};

pub const FileRange = struct { offset: u64, len: u64 };

/// One part of the frames of a layer in one binding: frame f starts at `f * stride`.
pub const FrameLayout = struct {
    stride: u64,

    pub fn offset(self: FrameLayout, f: u32) u64 {
        assert(self.stride > 0);
        return @as(u64, f) * self.stride;
    }
};

/// The inputs of `planFrames`. The two budgets are separate, because the caller splits VRAM and
/// host memory between the frames and everything else.
pub const FrameBudgetInput = struct {
    /// The bytes of one frame of each layer, in layer order.
    frame_bytes: []const u64,
    experts: u32,
    device_bytes: u64,
    host_bytes: u64,
    /// The spare frames of each size class. A size class is one distinct frame size.
    spare_frames: u32,
    protocol: Protocol,
    /// The picks of one row. The stop protocol needs this many device frames per layer.
    row_picks: u32,
};

/// The frames of each layer. The stop protocol plans no host frame.
pub const FramePlan = struct {
    dev: u32,
    host: u32,
    /// The experts of each layer with no frame. The read-through protocol has none.
    unframed: u32,
    device_bytes: u64,
    host_bytes: u64,
};

/// The bytes that a plan needs, and the budget that the caller gave.
pub const Shortfall = struct { need: u64, budget: u64 };

pub const FrameBudget = union(enum) {
    plan: FramePlan,
    device_short: Shortfall,
    host_short: Shortfall,
};

/// The frame shape of a runner with expert frames: the inputs of `planFrames` that come from the
/// file and the runner, not from a budget. The boot reads this value before it opens a device.
/// The tables and the frames hold read-through, so `budgetInput` names that protocol.
pub const FrameNeeds = struct {
    /// The layers with expert frames.
    n_layers: u32,
    /// The bytes of one frame of each layer with frames. The first `n_layers` entries hold.
    frame_bytes: [limits.max_layers]u64,
    experts: u32,
    /// The picks of one row.
    row_picks: u32,
    /// The spare frames of each size class.
    spare_frames: u32,

    pub fn frames(self: *const FrameNeeds) []const u64 {
        assert(self.n_layers >= 1);
        assert(self.n_layers <= limits.max_layers);
        return self.frame_bytes[0..self.n_layers];
    }

    /// The bytes of one frame of every layer.
    pub fn rowBytes(self: *const FrameNeeds) u64 {
        var sum: u64 = 0;
        for (self.frames()) |b| {
            assert(b > 0);
            assert(b <= frame_bytes_max);
            sum += b;
        }

        return sum;
    }

    /// The bytes of the spare frames: `spare_frames` frames of each size class.
    pub fn spareBytes(self: *const FrameNeeds) u64 {
        assert(self.spare_frames <= limits.moe_experts_max);
        return self.spare_frames * distinctSum(self.frames());
    }

    /// The device bytes of the frame tables of every layer.
    pub fn tableBytes(self: *const FrameNeeds, offset_alignment: u64) u64 {
        return self.n_layers * tableStride(self.experts, offset_alignment);
    }

    /// The input of `planFrames` at two byte budgets.
    pub fn budgetInput(self: *const FrameNeeds, device: u64, host: u64) FrameBudgetInput {
        return .{
            .frame_bytes = self.frames(),
            .experts = self.experts,
            .device_bytes = device,
            .host_bytes = host,
            .spare_frames = self.spare_frames,
            .protocol = .read_through,
            .row_picks = self.row_picks,
        };
    }
};

// -- api --------------------------------------------------------------------

/// The bytes between the device frame tables of two layers: the `1 + experts` words of one table,
/// up to a multiple of the storage offset alignment.
pub fn tableStride(experts: u32, offset_alignment: u64) u64 {
    assert(experts >= 1);
    assert(std.math.isPowerOfTwo(offset_alignment));
    const words = @as(u64, @sizeOf(u32)) * (1 + experts);
    const stride = std.mem.alignForward(u64, words, @max(offset_alignment, @sizeOf(u32)));
    assert(stride >= words);
    return stride;
}

/// Refuse a table shape that a protocol cannot run.
pub fn checkConfig(c: Config) ConfigError!void {
    if (c.experts == 0 or c.experts > limits.moe_experts_max) return error.ExpertCountOutOfRange;
    if (c.dev > c.frames or c.frames > c.experts) return error.FrameCountOutOfRange;

    switch (c.protocol) {
        .read_through => if (c.frames != c.experts) return error.ReadThroughNeedsEveryFrame,
        .stop => {
            if (c.row_picks == 0 or c.row_picks > limits.moe_used_max) {
                return error.StopNeedsRowFrames;
            }
            if (c.dev < c.row_picks) return error.StopNeedsRowFrames;
        },
    }
}

/// Write each distinct id of `ids` one time, in the order of its first occurrence.
pub fn unionOf(ids: []const u32, out: []u32) []u32 {
    var seen = ExpertSet.initEmpty();
    var n: usize = 0;
    for (ids) |e| {
        assert(e < limits.moe_experts_max);
        if (seen.isSet(e)) continue;

        seen.set(e);
        out[n] = e;
        n += 1;
    }

    assert(n <= ids.len);
    return out[0..n];
}

/// Split the rows of a visit into groups whose union is at most `dev`. A group takes rows in
/// order while its union fits. Writes the end row of each group, exclusive.
pub fn groupsFor(ids: []const u32, row_picks: u32, dev: u32, ends_out: []u32) []u32 {
    assert(row_picks > 0);
    assert(ids.len % row_picks == 0);
    const rows: u32 = @intCast(ids.len / row_picks);
    assert(ends_out.len >= rows);

    var groups: u32 = 0;
    var cur_rows: u32 = 0;
    var cur = ExpertSet.initEmpty();
    for (0..rows) |r| {
        const row = ids[r * row_picks ..][0..row_picks];
        var with_row = cur;
        for (row) |e| {
            assert(e < limits.moe_experts_max);
            with_row.set(e);
        }

        if (cur_rows == 0 or with_row.count() <= dev) {
            cur = with_row;
            cur_rows += 1;
            continue;
        }

        ends_out[groups] = @intCast(r);
        groups += 1;
        cur = ExpertSet.initEmpty();
        for (row) |e| {
            cur.set(e);
        }
        cur_rows = 1;
    }

    if (cur_rows > 0) {
        ends_out[groups] = rows;
        groups += 1;
    }

    assert(groups <= rows);
    return ends_out[0..groups];
}

/// The element index of (input i, output r, expert e) in a stacked tensor.
pub fn elemIndex(n_in: u32, n_out: u32, i: u32, r: u32, e: u32) u64 {
    assert(i < n_in);
    assert(r < n_out);
    return @as(u64, i) + @as(u64, n_in) * (@as(u64, r) + @as(u64, n_out) * e);
}

/// The bytes of one expert of a stacked tensor.
pub fn expertBytes(t: StackedTensor) u64 {
    assert(t.block_elems > 0);
    const elems = @as(u64, t.n_in) * t.n_out;
    // An expert starts on a block boundary only when a block divides the expert.
    assert(elems % t.block_elems == 0);
    return elems / t.block_elems * t.block_bytes;
}

/// The file range of expert `e` of a stacked tensor.
pub fn expertFileRange(t: StackedTensor, e: u32) FileRange {
    assert(e < t.experts);
    const len = expertBytes(t);
    const range: FileRange = .{ .offset = t.base + @as(u64, e) * len, .len = len };
    assert(elemIndex(t.n_in, t.n_out, 0, 0, e) % t.block_elems == 0);
    return range;
}

/// The file offset of the block that holds element (input i, output r, expert e).
pub fn elemBlockOffset(t: StackedTensor, i: u32, r: u32, e: u32) u64 {
    assert(e < t.experts);
    const block = elemIndex(t.n_in, t.n_out, i, r, e) / t.block_elems;
    const offset = t.base + block * t.block_bytes;
    const range = expertFileRange(t, e);
    assert(offset >= range.offset);
    assert(offset + t.block_bytes <= range.offset + range.len);
    return offset;
}

/// The tier and the index of frame `f` in a table with `dev` device frames.
pub fn tierIndex(dev: u32, f: u32) TierIndex {
    if (f < dev) return .{ .tier = .device, .index = f };
    return .{ .tier = .host, .index = f - dev };
}

/// `count` frames of `stride` bytes fit a binding range of `range` bytes.
pub fn framesFit(stride: u64, count: u32, range: u64) bool {
    assert(stride > 0);
    const bytes = std.math.mul(u64, stride, count) catch return false;
    return bytes <= range;
}

/// The device frames and the host frames of each layer from two byte budgets, or the shortfall
/// with both numbers. Each layer gets the same counts.
pub fn planFrames(in: FrameBudgetInput) FrameBudget {
    assert(in.frame_bytes.len >= 1);
    assert(in.frame_bytes.len <= limits.max_layers);
    assert(in.experts >= 1);
    assert(in.experts <= limits.moe_experts_max);
    assert(in.spare_frames <= limits.moe_experts_max);
    for (in.frame_bytes) |b| {
        assert(b > 0);
        assert(b <= frame_bytes_max);
    }

    // One frame of every layer, and the spare frames of every size class.
    var row_bytes: u64 = 0;
    for (in.frame_bytes) |b| {
        row_bytes += b;
    }

    const spare_bytes = in.spare_frames * distinctSum(in.frame_bytes);
    const dev_min: u32 = switch (in.protocol) {
        .read_through => 0,
        .stop => in.row_picks,
    };
    const device_need = spare_bytes + dev_min * row_bytes;
    if (in.device_bytes < device_need) {
        return .{ .device_short = .{ .need = device_need, .budget = in.device_bytes } };
    }

    const dev: u32 = @intCast(@min(in.experts, (in.device_bytes - spare_bytes) / row_bytes));
    assert(dev >= dev_min);
    const host: u32 = switch (in.protocol) {
        .read_through => in.experts - dev,
        .stop => 0,
    };
    const host_need = host * row_bytes;
    if (in.host_bytes < host_need) {
        return .{ .host_short = .{ .need = host_need, .budget = in.host_bytes } };
    }

    const plan: FramePlan = .{
        .dev = dev,
        .host = host,
        .unframed = in.experts - dev - host,
        .device_bytes = spare_bytes + dev * row_bytes,
        .host_bytes = host_need,
    };
    assert(plan.device_bytes <= in.device_bytes);
    assert(plan.host_bytes <= in.host_bytes);
    return .{ .plan = plan };
}

// -- helpers ----------------------------------------------------------------

/// The sum of the distinct values: one frame of each size class.
fn distinctSum(values: []const u64) u64 {
    var sum: u64 = 0;
    for (values, 0..) |v, i| {
        if (std.mem.indexOfScalar(u64, values[0..i], v) == null) {
            sum += v;
        }
    }

    return sum;
}

// -- tests ------------------------------------------------------------------

const prop = @import("utils/prop.zig");

/// The largest table of the random traces. Small tables reach the edges often.
const trace_experts_max = 24;
const trace_steps = 64;
const trace_budget_max = 4;

/// The expert whose file bytes each frame and each spare frame holds. A copy region moves the
/// value as the device moves the bytes.
const Ghost = struct {
    content: [trace_experts_max]u32 = @splat(no_expert),
    spare: [trace_budget_max]u32 = @splat(no_expert),

    fn boot(t: *const ExpertFrames) Ghost {
        var g: Ghost = .{};
        for (t.owner, 0..) |o, f| {
            g.content[f] = o;
        }

        return g;
    }

    /// The prologue of a step: the three copy calls in record order. A call reads its sources
    /// as they were before the call.
    fn prologue(g: *Ghost, copies: FrameCopies) void {
        for (copies.victims_to_spare) |c| {
            g.spare[c.dst] = g.content[c.src];
        }

        const before = g.content;
        for (copies.host_to_device) |c| {
            g.content[c.dst] = before[c.src];
        }

        for (copies.spare_to_host) |c| {
            g.content[c.dst] = g.spare[c.src];
        }
    }

    /// Each expert with a frame reads the file bytes of its own expert.
    fn readsOwn(g: *const Ghost, t: *const ExpertFrames) bool {
        for (t.frame_of, 0..) |f, e| {
            if (f != no_frame and g.content[f] != e) return false;
        }

        return true;
    }
};

/// The state of a table that a refusal must not change.
const Snapshot = struct {
    frame_of: [trace_experts_max]u32 = @splat(0),
    owner: [trace_experts_max]u32 = @splat(0),
    key: [trace_experts_max]u64 = @splat(0),
    pinned: [trace_experts_max]bool = @splat(false),
    pin_count: u32,
    clock: u64,
    epoch: u64,
    pending_len: u32,
    pending_held: bool,

    fn take(t: *const ExpertFrames) Snapshot {
        var s: Snapshot = .{
            .pin_count = t.pin_count,
            .clock = t.clock,
            .epoch = t.epoch,
            .pending_len = t.pending.len,
            .pending_held = t.pending.held,
        };
        @memcpy(s.frame_of[0..t.frame_of.len], t.frame_of);
        @memcpy(s.owner[0..t.owner.len], t.owner);
        @memcpy(s.key[0..t.key.len], t.key);
        @memcpy(s.pinned[0..t.pinned.len], t.pinned);
        return s;
    }

    fn expectSame(s: *const Snapshot, t: *const ExpertFrames) !void {
        try std.testing.expectEqual(s.*, take(t));
    }
};

fn randomPolicy(r: std.Random) Policy {
    const key_rule: KeyRule = if (r.boolean())
        .recency
    else
        .{ .aged_count = .{ .half_life = r.uintAtMost(u32, 8) } };
    return .{ .key_rule = key_rule, .margin = r.uintAtMost(u32, 2) };
}

/// Up to `n_max` distinct ids below `experts`, in random order.
fn randomPicks(r: std.Random, experts: u32, n_max: u32, out: *[trace_experts_max]u32) []u32 {
    for (out[0..experts], 0..) |*e, i| {
        e.* = @intCast(i);
    }

    r.shuffle(u32, out[0..experts]);
    const n = 1 + r.uintLessThan(u32, @min(n_max, experts));
    return out[0..n];
}

fn contains(ids: []const u32, e: u32) bool {
    return std.mem.indexOfScalar(u32, ids, e) != null;
}

/// The device experts of the planner view, from the fields: the table plus the pending plan.
fn viewOracle(t: *const ExpertFrames, out: *[trace_experts_max]bool) void {
    for (t.frame_of, 0..) |f, e| {
        out[e] = f < t.config.dev;
    }

    if (!t.pending.held) return;

    for (t.pending.storage[0..t.pending.len]) |x| {
        out[x.host] = true;
        out[x.victim] = false;
    }
}

/// The plan rules: the budget, host picks with victims outside the picks, the admission, no
/// expert in two pairs, and each victim the least key with the lower id on a tie.
fn expectPlanRules(t: *const ExpertFrames, picks: []const u32, plan: Plan) !void {
    const expect = std.testing.expect;
    var view: [trace_experts_max]bool = undefined;
    viewOracle(t, &view);

    var host_picks: u32 = 0;
    for (picks) |e| {
        host_picks += @intFromBool(!view[e]);
    }

    try expect(plan.host_picks == host_picks);
    try expect(plan.pairs.len <= @min(t.config.exchange_budget, host_picks));
    try expect(plan.epoch == t.epoch);

    for (plan.pairs, 0..) |x, k| {
        try expect(contains(picks, x.host) and !view[x.host]);
        try expect(view[x.victim] and !contains(picks, x.victim) and !t.pinned[x.victim]);
        try expect(@as(u128, t.config.policy.margin) * t.key[x.victim] < t.key[x.host]);
        for (plan.pairs[0..k]) |y| {
            try expect(y.host != x.host and y.victim != x.victim);
        }

        // The victim of pair k excludes the picks and the victims of the pairs before it.
        for (0..t.config.experts) |i| {
            const e: u32 = @intCast(i);
            if (!view[e] or contains(picks, e) or t.pinned[e]) continue;

            var taken = false;
            for (plan.pairs[0..k]) |y| {
                taken = taken or y.victim == e;
            }

            if (taken) continue;

            try expect(t.key[x.victim] <= t.key[e]);
            if (t.key[x.victim] == t.key[e]) {
                try expect(x.victim <= e);
            }
        }
    }
}

/// No two regions of one copy call write the same frame.
fn expectDistinctTargets(copies: FrameCopies) !void {
    const calls = [_][]FrameCopy{
        copies.victims_to_spare,
        copies.host_to_device,
        copies.spare_to_host,
    };
    for (calls) |call| {
        for (call, 0..) |c, i| {
            for (call[0..i]) |d| {
                try std.testing.expect(c.dst != d.dst);
            }
        }
    }
}

/// Random touch, plan, record, submit, and drop steps on a read-through table. After each step
/// the table is a permutation, the host table equals the device table, and each expert reads
/// its own bytes through the copies of the prologues.
fn checkReadThroughTrace(_: void, seed: u64) anyerror!void {
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    const gpa = std.testing.allocator;
    const expect = std.testing.expect;

    const experts = 2 + r.uintLessThan(u32, trace_experts_max - 1);
    const config: Config = .{
        .experts = experts,
        .frames = experts,
        .dev = r.uintAtMost(u32, experts),
        .protocol = .read_through,
        .policy = randomPolicy(r),
        .exchange_budget = r.uintAtMost(u32, trace_budget_max),
    };
    var t: ExpertFrames = try .init(gpa, config);
    defer t.deinit(gpa);

    var ghost: Ghost = .boot(&t);
    var device: [trace_experts_max]u32 = undefined;
    @memcpy(device[0..experts], t.frame_of);

    var made_buf: [trace_budget_max]Pair = undefined;
    var made: ?Plan = null;
    var copy_buf: [3][trace_budget_max]FrameCopy = undefined;
    const buf: FrameCopies = .{
        .victims_to_spare = &copy_buf[0],
        .host_to_device = &copy_buf[1],
        .spare_to_host = &copy_buf[2],
    };
    var recorded: ?FrameCopies = null;
    var picks_buf: [trace_experts_max]u32 = undefined;

    for (0..trace_steps) |_| {
        switch (r.uintLessThan(u8, 4)) {
            0 => {
                const picks = randomPicks(r, experts, 8, &picks_buf);
                t.touch(picks);
                const plan = t.planExchanges(picks, &made_buf);
                try expectPlanRules(&t, picks, plan);
                made = plan;
            },
            1 => if (made) |plan| {
                const fresh = !t.pending.held and plan.epoch == t.epoch;
                const before: Snapshot = .take(&t);
                if (t.record(plan, buf)) |copies| {
                    try expect(fresh);
                    try expectDistinctTargets(copies);
                    recorded = copies;
                    made = null;
                } else |err| {
                    try expect(!fresh);
                    try before.expectSame(&t);
                    if (err == error.StalePlan) {
                        made = null;
                    }
                }
            },
            2 => if (t.pending.held) {
                // The device runs the prologue, then the dispatches of the step read the table.
                ghost.prologue(recorded.?);
                for (t.pending.pairs()) |x| {
                    std.mem.swap(u32, &device[x.host], &device[x.victim]);
                }

                try t.submit();
                recorded = null;
            } else {
                try std.testing.expectError(error.NoPendingPlan, t.submit());
            },
            else => {
                t.invalidate();
                recorded = null;
            },
        }

        try expect(t.tableFault() == null);
        try expect(std.mem.indexOfScalar(u32, t.owner, no_expert) == null);
        try std.testing.expectEqualSlices(u32, device[0..experts], t.frame_of);
        try expect(ghost.readsOwn(&t));
    }
}

test "read-through: the table stays a permutation, tracks the device, and reads own bytes" {
    try prop.forAll(
        .{ .site = 0x0E7F_A001, .cases = 400 },
        {},
        u64,
        prop.genSeed(void),
        checkReadThroughTrace,
    );
}

fn expectEnsureResult(
    t: *const ExpertFrames,
    before: *const Snapshot,
    picks: []const u32,
    got: Ensured,
) !void {
    const expect = std.testing.expect;
    const dev = t.config.dev;
    var misses: u32 = 0;
    for (picks) |e| {
        misses += @intFromBool(!(before.frame_of[e] < dev));
    }

    var free: u32 = 0;
    for (before.owner[0..dev]) |o| {
        free += @intFromBool(o == no_expert);
    }

    try expect(got.loads.len == misses);
    try expect(got.evictions == misses - @min(misses, free));
    for (picks) |e| {
        try expect(t.onDevice(e) and t.pinned[e]);
        if (before.frame_of[e] < dev) {
            try expect(t.frame_of[e] == before.frame_of[e]);
        }
    }

    // A device expert that lost its frame had no pin and was not a pick.
    for (0..t.config.experts) |i| {
        const x: u32 = @intCast(i);
        if (!(before.frame_of[x] < dev) or t.frame_of[x] == before.frame_of[x]) continue;

        try expect(!before.pinned[x]);
        try expect(!contains(picks, x));
    }
}

/// Random ensure, touch, and unpin steps on a stop table. `ensure` ends with every pick a
/// pinned device expert within the number of misses, or refuses with the state unchanged.
fn checkStopTrace(_: void, seed: u64) anyerror!void {
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    const gpa = std.testing.allocator;
    const expect = std.testing.expect;

    const experts = 2 + r.uintLessThan(u32, trace_experts_max - 1);
    const row_picks = 1 + r.uintLessThan(u32, @min(3, experts));
    const dev = row_picks + r.uintAtMost(u32, experts - row_picks);
    const config: Config = .{
        .experts = experts,
        .frames = dev + r.uintAtMost(u32, experts - dev),
        .dev = dev,
        .protocol = .stop,
        .policy = randomPolicy(r),
        .row_picks = row_picks,
    };
    var t: ExpertFrames = try .init(gpa, config);
    defer t.deinit(gpa);

    var ghost: Ghost = .boot(&t);
    var picks_buf: [trace_experts_max + 1]u32 = undefined;
    var loads: [trace_experts_max + 1]Load = undefined;

    for (0..trace_steps) |_| {
        switch (r.uintLessThan(u8, 4)) {
            0, 1 => {
                var picks = randomPicks(r, experts, dev + 2, picks_buf[0..trace_experts_max]);
                switch (r.uintLessThan(u8, 8)) {
                    0 => {
                        picks_buf[picks.len] = picks[0];
                        picks = picks_buf[0 .. picks.len + 1];
                    },
                    1 => picks[0] = experts,
                    else => {},
                }

                const valid = t.picksOk(picks);
                const fits_now = valid and t.fits(picks);
                const before: Snapshot = .take(&t);
                if (t.ensure(picks, &loads)) |got| {
                    try expect(fits_now);
                    try expectEnsureResult(&t, &before, picks, got);
                    for (got.loads) |l| {
                        ghost.content[l.frame] = l.expert;
                    }
                } else |err| {
                    try expect(!fits_now);
                    const want: EnsureError = if (valid) error.OverCapacity else error.InvalidPicks;
                    try expect(err == want);
                    try before.expectSame(&t);
                }
            },
            2 => t.touch(randomPicks(r, experts, 8, picks_buf[0..trace_experts_max])),
            else => t.unpinAll(),
        }

        try expect(t.tableFault() == null);
        try expect(ghost.readsOwn(&t));
    }
}

test "stop: ensure pins every pick on a device frame or refuses with the state unchanged" {
    try prop.forAll(
        .{ .site = 0x0E7F_A002, .cases = 400 },
        {},
        u64,
        prop.genSeed(void),
        checkStopTrace,
    );
}

/// Random rows of a visit: each row is in one group in order, each group fits, a group closes
/// only when the next row passes `dev`, and the visit of each group succeeds.
fn checkGroups(_: void, seed: u64) anyerror!void {
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    const expect = std.testing.expect;

    const row_picks = 1 + r.uintLessThan(u32, 4);
    const dev = row_picks + r.uintAtMost(u32, 12);
    const experts = dev + r.uintAtMost(u32, trace_experts_max - dev);
    const rows = r.uintAtMost(u32, 12);
    var ids_buf: [12 * 4]u32 = undefined;
    const ids = ids_buf[0 .. rows * row_picks];
    for (ids) |*e| {
        e.* = r.uintLessThan(u32, experts);
    }

    var ends_buf: [12]u32 = undefined;
    const ends = groupsFor(ids, row_picks, dev, &ends_buf);
    try expect((ends.len == 0) == (rows == 0));
    if (rows > 0) {
        try expect(ends[ends.len - 1] == rows);
    }

    var t: ExpertFrames = try .init(std.testing.allocator, .{
        .experts = experts,
        .frames = dev,
        .dev = dev,
        .protocol = .stop,
        .row_picks = row_picks,
    });
    defer t.deinit(std.testing.allocator);

    var start: u32 = 0;
    for (ends, 0..) |end, g| {
        try expect(end > start);
        var union_buf: [12 * 4]u32 = undefined;
        const group = unionOf(ids[start * row_picks .. end * row_picks], &union_buf);
        try expect(group.len <= dev);
        if (g + 1 < ends.len) {
            const wider = unionOf(ids[start * row_picks .. (end + 1) * row_picks], &union_buf);
            try expect(wider.len > dev);
        }

        var loads: [12 * 4]Load = undefined;
        const group_again = unionOf(ids[start * row_picks .. end * row_picks], &union_buf);
        _ = try t.ensure(group_again, &loads);
        t.unpinAll();
        start = end;
    }
}

test "groupsFor: each row lands in one group in order, and each group visit succeeds" {
    try prop.forAll(
        .{ .site = 0x0E7F_A003, .cases = 400 },
        {},
        u64,
        prop.genSeed(void),
        checkGroups,
    );
}

test "unionOf: each id one time, in the order of its first occurrence" {
    var out: [8]u32 = undefined;
    try std.testing.expectEqualSlices(
        u32,
        &.{ 3, 1, 4, 5, 9, 2, 6 },
        unionOf(&.{ 3, 1, 4, 1, 5, 9, 2, 6, 5 }, &out),
    );
    try std.testing.expectEqual(@as(usize, 0), unionOf(&.{}, &out).len);
}

/// One visit of the stop protocol with the recency key: ensure, touch, and unpin.
fn serve(t: *ExpertFrames, picks: []const u32) !u32 {
    var loads: [trace_experts_max]Load = undefined;
    const got = try t.ensure(picks, &loads);
    t.touch(picks);
    t.unpinAll();
    return @intCast(got.loads.len);
}

/// Visits that name at most `dev` experts load each expert one time at most, from any table
/// with no key above its clock.
fn checkLruWindow(_: void, seed: u64) anyerror!void {
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();

    const experts = 2 + r.uintLessThan(u32, 15);
    const dev = 1 + r.uintLessThan(u32, experts);
    var t: ExpertFrames = try .init(std.testing.allocator, .{
        .experts = experts,
        .frames = dev,
        .dev = dev,
        .protocol = .stop,
        .policy = .{ .key_rule = .recency, .margin = 0 },
        .row_picks = 1,
    });
    defer t.deinit(std.testing.allocator);

    var buf: [trace_experts_max]u32 = undefined;
    for (0..r.uintLessThan(u32, 16)) |_| {
        _ = try serve(&t, randomPicks(r, experts, dev, &buf));
    }

    var window_buf: [trace_experts_max]u32 = undefined;
    const window = randomPicks(r, experts, dev, &window_buf);
    var loads: u32 = 0;
    for (0..1 + r.uintLessThan(u32, 24)) |_| {
        var visit_buf: [trace_experts_max]u32 = undefined;
        @memcpy(visit_buf[0..window.len], window);
        r.shuffle(u32, visit_buf[0..window.len]);
        const n = 1 + r.uintLessThan(usize, window.len);
        loads += try serve(&t, visit_buf[0..n]);
    }

    try std.testing.expect(loads <= window.len);
}

test "stop with the recency key: a window of at most dev experts loads each one time" {
    try prop.forAll(
        .{ .site = 0x0E7F_A004, .cases = 400 },
        {},
        u64,
        prop.genSeed(void),
        checkLruWindow,
    );
}

fn fileBytes(e: u32) u64 {
    return std.hash.Wyhash.hash(0x5EED, std.mem.asBytes(&e));
}

/// Plan, record, and submit one step on a read-through table and its ghost.
fn exchangeStep(t: *ExpertFrames, ghost: *Ghost, picks: []const u32) !void {
    var made: [trace_budget_max]Pair = undefined;
    var copy_buf: [3][trace_budget_max]FrameCopy = undefined;
    t.touch(picks);
    const plan = t.planExchanges(picks, &made);
    const copies = try t.record(plan, .{
        .victims_to_spare = &copy_buf[0],
        .host_to_device = &copy_buf[1],
        .spare_to_host = &copy_buf[2],
    });
    ghost.prologue(copies);
    try t.submit();
}

/// Two tables with a different residency give the same (expert, bytes) reads for the same picks.
fn checkResidencyIndependent(_: void, seed: u64) anyerror!void {
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    const gpa = std.testing.allocator;

    const experts = 2 + r.uintLessThan(u32, trace_experts_max - 1);
    var tables: [2]ExpertFrames = undefined;
    var ghosts: [2]Ghost = undefined;
    for (&tables, &ghosts, 0..) |*t, *g, i| {
        t.* = try .init(gpa, .{
            .experts = experts,
            .frames = experts,
            .dev = if (i == 0) 0 else r.uintAtMost(u32, experts),
            .protocol = .read_through,
            .policy = randomPolicy(r),
            .exchange_budget = r.uintAtMost(u32, trace_budget_max),
        });
        g.* = .boot(t);
    }
    defer for (&tables) |*t| {
        t.deinit(gpa);
    };

    var buf: [trace_experts_max]u32 = undefined;
    for (0..trace_steps) |_| {
        const picks = randomPicks(r, experts, 8, &buf);
        for (&tables, &ghosts) |*t, *g| {
            try exchangeStep(t, g, picks);
        }

        // The reads of the next step, as a kernel makes them through each table.
        for (picks) |e| {
            const a = fileBytes(ghosts[0].content[tables[0].frame_of[e]]);
            const b = fileBytes(ghosts[1].content[tables[1].frame_of[e]]);
            try std.testing.expectEqual(fileBytes(e), a);
            try std.testing.expectEqual(a, b);
        }
    }
}

test "read-through: the residency changes no byte that a pick reads" {
    try prop.forAll(
        .{ .site = 0x0E7F_A005, .cases = 200 },
        {},
        u64,
        prop.genSeed(void),
        checkResidencyIndependent,
    );
}

test "boot: the first dev experts take device frames, and an expert past the frames has none" {
    var t: ExpertFrames = try .init(std.testing.allocator, .{
        .experts = 8,
        .frames = 6,
        .dev = 3,
        .protocol = .stop,
        .row_picks = 2,
    });
    defer t.deinit(std.testing.allocator);

    for (0..8) |i| {
        const e: u32 = @intCast(i);
        try std.testing.expectEqual(if (e < 6) @as(?u32, e) else null, t.frameOf(e));
        try std.testing.expectEqual(e < 3, t.onDevice(e));
    }
}

test "checkConfig: a shape that a protocol cannot run is refused" {
    const base: Config = .{ .experts = 8, .frames = 8, .dev = 4, .protocol = .read_through };
    try checkConfig(base);

    var c = base;
    c.experts = limits.moe_experts_max + 1;
    try std.testing.expectError(error.ExpertCountOutOfRange, checkConfig(c));
    c = base;
    c.dev = 9;
    try std.testing.expectError(error.FrameCountOutOfRange, checkConfig(c));
    c = base;
    c.frames = 7;
    try std.testing.expectError(error.ReadThroughNeedsEveryFrame, checkConfig(c));
    c = base;
    c.protocol = .stop;
    c.row_picks = 5;
    try std.testing.expectError(error.StopNeedsRowFrames, checkConfig(c));
    c.row_picks = 4;
    try checkConfig(c);
}

test "victim: the least key wins, and a tie goes to the lower id" {
    var t: ExpertFrames = try .init(std.testing.allocator, .{
        .experts = 6,
        .frames = 6,
        .dev = 4,
        .protocol = .read_through,
    });
    defer t.deinit(std.testing.allocator);

    var exclude = ExpertSet.initEmpty();
    @memcpy(t.key, &[_]u64{ 5, 3, 3, 7, 0, 0 });
    try std.testing.expectEqual(@as(?u32, 1), t.victim(&exclude));
    exclude.set(1);
    try std.testing.expectEqual(@as(?u32, 2), t.victim(&exclude));
    exclude.set(2);
    exclude.set(0);
    exclude.set(3);
    try std.testing.expectEqual(@as(?u32, null), t.victim(&exclude));
}

test "exchange: a pinned expert is refused on either side of a pair" {
    var t: ExpertFrames = try .init(std.testing.allocator, .{
        .experts = 3,
        .frames = 2,
        .dev = 1,
        .protocol = .stop,
        .row_picks = 1,
    });
    defer t.deinit(std.testing.allocator);

    try std.testing.expect(t.exchangeOk(1, 0));
    var loads: [1]Load = undefined;
    _ = try t.ensure(&.{0}, &loads);
    try std.testing.expect(!t.exchangeOk(1, 0));
    t.unpinAll();
    try std.testing.expect(t.exchangeOk(1, 0));
    try std.testing.expect(!t.exchangeOk(0, 1));
    try std.testing.expect(!t.exchangeOk(2, 0));
}

fn testCopies(buf: *[3][trace_budget_max]FrameCopy) FrameCopies {
    return .{
        .victims_to_spare = &buf[0],
        .host_to_device = &buf[1],
        .spare_to_host = &buf[2],
    };
}

test "stale plan: a plan made on a dropped plan names a device expert, and both checks refuse" {
    var t: ExpertFrames = try .init(std.testing.allocator, .{
        .experts = 2,
        .frames = 2,
        .dev = 1,
        .protocol = .read_through,
        .policy = .{ .key_rule = .recency, .margin = 0 },
        .exchange_budget = 1,
    });
    defer t.deinit(std.testing.allocator);

    var copy_buf: [3][trace_budget_max]FrameCopy = undefined;
    var first: [1]Pair = undefined;
    var second: [1]Pair = undefined;
    t.touch(&.{1});
    const pending = t.planExchanges(&.{1}, &first);
    try std.testing.expectEqualSlices(Pair, &.{.{ .host = 1, .victim = 0 }}, pending.pairs);
    _ = try t.record(pending, testCopies(&copy_buf));

    t.touch(&.{0});
    const on_view = t.planExchanges(&.{0}, &second);
    try std.testing.expectEqualSlices(Pair, &.{.{ .host = 0, .victim = 1 }}, on_view.pairs);

    t.invalidate();
    const before: Snapshot = .take(&t);
    try std.testing.expectError(error.StalePlan, t.record(on_view, testCopies(&copy_buf)));
    try std.testing.expectError(error.StalePlan, t.commitPlan(on_view.pairs));
    try before.expectSame(&t);
}

test "stale plan: a plan made on a dropped plan is refused even when its pairs still apply" {
    var t: ExpertFrames = try .init(std.testing.allocator, .{
        .experts = 4,
        .frames = 4,
        .dev = 2,
        .protocol = .read_through,
        .policy = .{ .key_rule = .recency, .margin = 0 },
        .exchange_budget = 1,
    });
    defer t.deinit(std.testing.allocator);

    var copy_buf: [3][trace_budget_max]FrameCopy = undefined;
    var first: [1]Pair = undefined;
    var second: [1]Pair = undefined;
    t.touch(&.{ 1, 2 });
    const pending = t.planExchanges(&.{ 1, 2 }, &first);
    try std.testing.expectEqualSlices(Pair, &.{.{ .host = 2, .victim = 0 }}, pending.pairs);
    _ = try t.record(pending, testCopies(&copy_buf));

    t.touch(&.{ 2, 3 });
    const on_view = t.planExchanges(&.{ 2, 3 }, &second);
    try std.testing.expectEqualSlices(Pair, &.{.{ .host = 3, .victim = 1 }}, on_view.pairs);

    t.invalidate();
    try std.testing.expect(t.checkPlan(on_view.pairs));
    try std.testing.expectError(error.StalePlan, t.record(on_view, testCopies(&copy_buf)));
    try std.testing.expectError(error.PlanPending, blk: {
        const fresh = t.planExchanges(&.{ 2, 3 }, &second);
        _ = try t.record(fresh, testCopies(&copy_buf));
        break :blk t.record(fresh, testCopies(&copy_buf));
    });
}

test "prologue: a dispatch between the copy calls and the table write reads another expert" {
    var t: ExpertFrames = try .init(std.testing.allocator, .{
        .experts = 2,
        .frames = 2,
        .dev = 1,
        .protocol = .read_through,
        .policy = .{ .key_rule = .recency, .margin = 0 },
        .exchange_budget = 1,
    });
    defer t.deinit(std.testing.allocator);

    var copy_buf: [3][trace_budget_max]FrameCopy = undefined;
    var made: [1]Pair = undefined;
    t.touch(&.{1});
    const copies = try t.record(t.planExchanges(&.{1}, &made), testCopies(&copy_buf));

    var half: Ghost = .boot(&t);
    half.content[copies.host_to_device[0].dst] = half.content[copies.host_to_device[0].src];
    try std.testing.expectEqual(@as(u32, 1), half.content[t.frame_of[0]]);

    var whole: Ghost = .boot(&t);
    whole.prologue(copies);
    try t.submit();
    try std.testing.expect(whole.readsOwn(&t));
}

test "pins: a pin on an expert with no device frame is a fault of the table" {
    var t: ExpertFrames = try .init(std.testing.allocator, .{
        .experts = 2,
        .frames = 1,
        .dev = 1,
        .protocol = .stop,
        .row_picks = 1,
    });
    defer t.deinit(std.testing.allocator);

    t.frame_of[0] = no_frame;
    t.owner[0] = no_expert;
    t.clock = 2;
    try std.testing.expectEqual(@as(?Fault, null), t.tableFault());
    t.pinned[0] = true;
    t.pin_count = 1;
    try std.testing.expectEqual(@as(?Fault, .pin_off_device), t.tableFault());
}

test "recency keys: a key above the clock is a fault, and from valid keys a window loads once" {
    const gpa = std.testing.allocator;
    const config: Config = .{
        .experts = 3,
        .frames = 2,
        .dev = 2,
        .protocol = .stop,
        .policy = .{ .key_rule = .recency, .margin = 0 },
        .row_picks = 1,
    };
    var t: ExpertFrames = try .init(gpa, config);
    defer t.deinit(gpa);

    t.frame_of[1] = no_frame;
    t.owner[1] = no_expert;
    t.clock = 2;
    t.key[0] = 5;
    try std.testing.expectEqual(@as(?Fault, .key_above_clock), t.tableFault());

    t.key[0] = 2;
    var loads: u32 = 0;
    for ([_]u32{ 1, 2, 1 }) |e| {
        loads += try serve(&t, &.{e});
    }

    try std.testing.expect(loads <= 2);

    var u: ExpertFrames = try .init(gpa, .{
        .experts = 4,
        .frames = 2,
        .dev = 2,
        .protocol = .stop,
        .policy = .{ .key_rule = .recency, .margin = 0 },
        .row_picks = 1,
    });
    defer u.deinit(gpa);

    @memcpy(u.key, &[_]u64{ 100, 100, 0, 0 });
    try std.testing.expectEqual(@as(?Fault, .key_above_clock), u.tableFault());
    @memset(u.key, 0);
    var alternating: u32 = 0;
    for ([_]u32{ 2, 3, 2, 3, 2, 3, 2 }) |e| {
        alternating += try serve(&u, &.{e});
    }

    try std.testing.expectEqual(@as(u32, 2), alternating);
}

test "index maps: the Qwen4 expert sizes and the block of each element" {
    const q4: StackedTensor = .{
        .base = 0,
        .n_in = 2048,
        .n_out = 512,
        .experts = 256,
        .block_elems = 256,
        .block_bytes = 144,
    };
    const q5: StackedTensor = .{
        .base = 0,
        .n_in = 2048,
        .n_out = 512,
        .experts = 256,
        .block_elems = 256,
        .block_bytes = 176,
    };
    const q6: StackedTensor = .{
        .base = 1 << 20,
        .n_in = 512,
        .n_out = 2048,
        .experts = 256,
        .block_elems = 256,
        .block_bytes = 210,
    };
    comptime {
        assert(expertBytes(q4) == 589_824);
        assert(expertBytes(q5) == 720_896);
        assert(expertBytes(q6) == 860_160);
        assert(2 * expertBytes(q4) + expertBytes(q5) == 1_900_544);
        assert(2 * expertBytes(q4) + expertBytes(q6) == 2_039_808);
        assert(2 * expertBytes(q5) + expertBytes(q6) == 2_301_952);
    }

    // The ranges tile the tensor, and each element sits in the block range of its expert.
    const last = expertFileRange(q6, 255);
    try std.testing.expectEqual(q6.base + 512 * 2048 * 256 / 256 * 210, last.offset + last.len);
    var prng = std.Random.DefaultPrng.init(0x2A);
    const r = prng.random();
    for (0..256) |_| {
        const e = r.uintLessThan(u32, 255);
        const range = expertFileRange(q6, e);
        try std.testing.expectEqual(range.offset + range.len, expertFileRange(q6, e + 1).offset);
        const off = elemBlockOffset(q6, r.uintLessThan(u32, 512), r.uintLessThan(u32, 2048), e);
        try std.testing.expect(off >= range.offset and off + 210 <= range.offset + range.len);
    }
}

test "tierIndex: each frame maps to one tier and one index in range" {
    for (0..6) |dev_i| {
        const dev: u32 = @intCast(dev_i);
        for (0..8) |fi| {
            const f: u32 = @intCast(fi);
            const got = tierIndex(dev, f);
            if (f < dev) {
                try std.testing.expectEqual(TierIndex{ .tier = .device, .index = f }, got);
            } else {
                try std.testing.expectEqual(TierIndex{ .tier = .host, .index = f - dev }, got);
            }

            for (0..fi) |gi| {
                try std.testing.expect(!std.meta.eql(tierIndex(dev, @intCast(gi)), got));
            }
        }
    }
}

test "framesFit: a raw Q6_K part of 860160 bytes holds 156 frames in a 128 MiB range" {
    const range: u64 = 128 << 20;
    try std.testing.expect(framesFit(860_160, 156, range));
    try std.testing.expect(!framesFit(860_160, 157, range));
    try std.testing.expect(framesFit(128 << 20 >> 8, 256, range));
    const layout: FrameLayout = .{ .stride = 860_160 };
    try std.testing.expectEqual(@as(u64, 155 * 860_160), layout.offset(155));
}

test "planFrames: the Qwen4 frames from the device budget, and both shortfalls name two numbers" {
    var frame_bytes: [40]u64 = undefined;
    @memset(frame_bytes[0..16], 1_900_544);
    @memset(frame_bytes[16..24], 2_039_808);
    @memset(frame_bytes[24..40], 2_301_952);
    const row: u64 = 83_558_400;
    const spare: u64 = 8 * (1_900_544 + 2_039_808 + 2_301_952);

    var in: FrameBudgetInput = .{
        .frame_bytes = &frame_bytes,
        .experts = 256,
        .device_bytes = spare + 114 * row,
        .host_bytes = 142 * row,
        .spare_frames = 8,
        .protocol = .read_through,
        .row_picks = 8,
    };
    const plan = planFrames(in).plan;
    try std.testing.expectEqual(@as(u32, 114), plan.dev);
    try std.testing.expectEqual(@as(u32, 142), plan.host);
    try std.testing.expectEqual(@as(u32, 0), plan.unframed);

    in.device_bytes -= 1;
    const short_host = planFrames(in).host_short;
    try std.testing.expectEqual(Shortfall{ .need = 143 * row, .budget = 142 * row }, short_host);

    in.protocol = .stop;
    in.host_bytes = 0;
    const stop = planFrames(in).plan;
    try std.testing.expectEqual(@as(u32, 113), stop.dev);
    try std.testing.expectEqual(@as(u32, 143), stop.unframed);

    in.device_bytes = spare + 8 * row - 1;
    const short_device = planFrames(in).device_short;
    try std.testing.expectEqual(spare + 8 * row, short_device.need);
}
