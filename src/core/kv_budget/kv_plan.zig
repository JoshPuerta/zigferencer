//! The slot plan: byte budgets in, `n_slots x window` out. One arithmetic serves both the plan and
//! the preflight, and any caller can replay it in a test.
//!
//! Modes. Degenerate input in mode B yields the shipped shapes, which keeps the decoded token
//! hashes stable.
//!
//! Window policy. The window has two ceilings. The model ceiling is `Caps.model_ctx` under the
//! engine bound, and a named window past it is a refusal, never a clamp. The default ceiling also
//! caps at the `run` default of the model, and the budget window stops there when the request names
//! no window. The caller fills both default windows from `defaultWindow`, a byte budget per
//! session.
//!
//! RAM budget. The plan also divides the RAM budget Y between the blob ledger and the prefix
//! cache. The slot count sets what the ledger can reach, so the division follows the slot plan.

const std = @import("std");
const dtype = @import("../dtype.zig");
const limits = @import("../limits.zig");
const prop = @import("../utils/prop.zig");
const slot_cost = @import("slot_cost.zig");

const max_kv_bytes_per_token = slot_cost.max_kv_bytes_per_token;
const max_fixed_state_bytes = slot_cost.max_fixed_state_bytes;
const KvCostModel = slot_cost.KvCostModel;
const KvShape = slot_cost.KvShape;
const costModel = slot_cost.costModel;
const perSlotBytes = slot_cost.perSlotBytes;

// -- types ------------------------------------------------------------------

/// Device state and the static ceilings the planner reads. The static ceilings
/// default to the engine limits. The two default windows have no default
/// value, because each is a per-model value that the caller derives.
pub const Caps = struct {
    vram_free: u64,
    /// The driver of the device, which picks the usable share of `vram_free`.
    driver: limits.Driver = .other,
    weights: u64,
    logits: u64,
    /// Device bytes of the activation scratch. Named, so the budget and the preflight count it.
    scratch: u64 = 0,
    /// The model ceiling the caller resolved through `limits.contextCeiling`.
    model_ctx: u32,
    /// The window of a request that names none, outside the pinned budget mode.
    /// The caller fills it from `defaultWindow` at the serve budget.
    serve_default: u32,
    /// The budget window stops here when the request names no window. The
    /// caller fills it from `defaultWindow` at the `run` budget.
    default_ceil: u32,
    min_window: u32 = limits.min_kv_window,
    max_model_ctx: u32 = limits.max_model_ctx,
    max_batch: u32 = limits.max_batch,
    max_vram_slots: u32 = limits.max_vram_slots,
};

/// The request. A null field is an absent flag: `window` is `--max-seq`, and
/// `slots` is `--vram-slots`. `batch` is the decode width. `n_logical` is the
/// conversation count a serving caller tracks. A bench and `run` state none,
/// and the RAM budget then holds the blob ledger alone.
pub const Request = struct {
    x_bytes: ?u64 = null,
    y_bytes: ?u64 = null,
    window: ?u32 = null,
    slots: ?u32 = null,
    batch: u32 = 1,
    n_logical: ?u32 = null,
};

/// Named byte reservations plus the structure they hold. The reservations stay
/// separate so a later split of one of them cannot disturb the KV arithmetic.
pub const KvPlan = struct {
    pub const Vram = struct {
        weights: u64,
        kv: u64,
        logits: u64,
        scratch: u64,
    };

    pub const Ram = struct {
        blobs: u64,
        prefix: u64,
    };

    vram: Vram,
    ram: Ram,
    n_slots: u32,
    /// Decode rows per tick, at most `n_slots` (a row holds a slot) and `limits.max_batch`.
    n_streams: u32,
    window: u32,
    /// True when the slot ceiling cut the count the budget held. The caller prints the clamp.
    slots_clamped: bool = false,
};

/// The slot count a request resolves to, plus whether the ceiling cut it. The
/// witness comes out of the one division that derived the count, so no caller
/// repeats that arithmetic to learn the ceiling bound.
const ResolvedSlots = struct {
    n_slots: u32,
    clamped: bool = false,
};

/// The two default windows of one model: `run` at `limits.run_session_kv_bytes`
/// and `serve` at `limits.serve_session_kv_bytes`.
pub const DefaultWindows = struct {
    run: u32,
    serve: u32,
};

/// What one slot costs under a request: the window the planner resolves, and
/// the bytes a slot occupies at that window.
pub const SlotSize = struct {
    window: u32,
    per_slot_bytes: u64,
};

// -- api --------------------------------------------------------------------

/// Plan the KV cache. A named window past the model ceiling is a refusal, never a clamp.
/// A budget that cannot host one decode row per tick is a refusal, never a narrower batch.
pub fn kvPlan(
    caps: Caps,
    cost: KvCostModel,
    req: Request,
) error{ KvVramBudgetTooSmall, WindowExceedsCeiling }!KvPlan {
    // Check the caps and the request.
    std.debug.assert(req.batch >= 1);
    std.debug.assert(req.batch <= limits.max_batch);
    std.debug.assert(req.batch <= caps.max_batch);
    // A decode row needs a slot to sit in. Both bounds also keep the byte products inside a `u64`.
    std.debug.assert(caps.max_batch <= caps.max_vram_slots);
    std.debug.assert(caps.max_vram_slots <= limits.max_vram_slots);
    std.debug.assert(caps.max_model_ctx <= limits.max_model_ctx);
    std.debug.assert(caps.model_ctx >= 1);
    // The serve budget sits under the run budget, so the serve default stays under the ceiling.
    std.debug.assert(caps.serve_default >= 1);
    std.debug.assert(caps.serve_default <= caps.default_ceil);
    std.debug.assert(cost.kv_bytes_per_token <= max_kv_bytes_per_token);
    std.debug.assert(cost.fixed_state_bytes_per_slot <= max_fixed_state_bytes);

    // A zero window zeroes a slot size and turns a policy question into a
    // division refusal, so the planner refuses that corner outright.
    if (req.window) |w| std.debug.assert(w >= 1);

    if (req.slots) |s| {
        std.debug.assert(s >= 1);
        std.debug.assert(s >= req.batch);
        std.debug.assert(s <= caps.max_vram_slots);
    }

    if (req.n_logical) |n| {
        std.debug.assert(n >= 1);
        std.debug.assert(n <= limits.max_logical_sessions);
    }

    // Resolve the window, then the slot count at that window.
    const window = try resolveWindow(caps, cost, req);
    const slots = resolveSlots(caps, cost, req, window) orelse
        return error.KvVramBudgetTooSmall;
    const n_slots = slots.n_slots;

    const plan: KvPlan = .{
        .vram = .{
            .weights = caps.weights,
            .kv = @as(u64, n_slots) * perSlotBytes(cost, window),
            .logits = caps.logits,
            .scratch = caps.scratch,
        },
        .ram = splitRam(cost, req, n_slots, window),
        .n_slots = n_slots,
        .n_streams = req.batch,
        .window = window,
        .slots_clamped = slots.clamped,
    };

    // Check the plan against the request.
    std.debug.assert(plan.window <= windowCeil(caps));
    std.debug.assert(plan.n_streams <= plan.n_slots);
    if (req.window) |w| {
        // Outside the pinned budget mode, a named window is the plan's window,
        // exactly.
        if (req.x_bytes == null or req.slots == null) std.debug.assert(plan.window == w);
        std.debug.assert(plan.window <= w);
    } else {
        // An unnamed window never passes the default ceiling, in any mode.
        std.debug.assert(plan.window <= caps.default_ceil);
    }

    std.debug.assert(plan.n_slots <= caps.max_vram_slots);
    if (plan.slots_clamped) {
        // Only the mode A budget path can clamp, and it lands exactly on the
        // ceiling that cut it.
        std.debug.assert(req.x_bytes != null);
        std.debug.assert(req.slots == null);
        std.debug.assert(plan.n_slots == caps.max_vram_slots);
    }

    // Check the budget.
    if (req.x_bytes) |x| {
        // Mode A never uses more KV bytes than the budget.
        std.debug.assert(plan.vram.kv <= x);
        // Mode A slots reach the decode width.
        std.debug.assert(plan.n_slots >= req.batch);

        // The derived budget is what remains, so its plan always passes the
        // preflight.
        if (x == derivedX(caps)) std.debug.assert(planFits(caps, plan));
    } else {
        // Mode B reads no budget, so the structure passes through unchanged.
        std.debug.assert(plan.n_slots == (req.slots orelse req.batch));
    }

    // Check the RAM split.
    if (req.y_bytes != null and req.n_logical != null) {
        // The split uses Y whole. The prefix cache takes only what the blobs cannot reach.
        std.debug.assert(plan.ram.blobs + plan.ram.prefix == req.y_bytes.?);

        if (plan.ram.prefix > 0) {
            const need = blobNeed(req.n_logical.?, plan.n_slots, perSlotBytes(cost, plan.window));
            std.debug.assert(plan.ram.blobs == need);
        }
    } else {
        // Without both fields the split does not run: Y holds the ledger alone.
        std.debug.assert(plan.ram.blobs == (req.y_bytes orelse 0));
        std.debug.assert(plan.ram.prefix == 0);
    }

    return plan;
}

/// A plan that states a shape and reserves no device bytes, for a CPU runner or a bench that fixes
/// a shape. A device runner must come through `kvPlan`, whose reservations its preflight checks.
pub fn pinned(n_slots: u32, window: u32) KvPlan {
    std.debug.assert(n_slots >= 1);
    std.debug.assert(n_slots <= limits.max_vram_slots);
    std.debug.assert(window >= 1);
    std.debug.assert(window <= limits.max_model_ctx);

    return .{
        .vram = .{ .weights = 0, .kv = 0, .logits = 0, .scratch = 0 },
        .ram = .{ .blobs = 0, .prefix = 0 },
        .n_slots = n_slots,
        .n_streams = @min(n_slots, limits.max_batch),
        .window = window,
        // A pinned shape takes no budget, so no ceiling can cut it.
        .slots_clamped = false,
    };
}

/// Whether a plan's VRAM reservations fit the usable share of the device
/// budget. This is the preflight, and it reuses the one arithmetic in `limits`.
pub fn planFits(caps: Caps, plan: KvPlan) bool {
    // Saturation refuses an absurd reservation rather than wrapping past it.
    const planned = plan.vram.weights +| plan.vram.kv +| plan.vram.logits +| plan.vram.scratch;
    return limits.vramPlanFits(caps.driver, planned, caps.vram_free);
}

/// The bytes of one slot under `req`, as the planner sizes them. A refusal message
/// reads it, so no call site rebuilds the arithmetic that refused it. It
/// refuses the window exactly where `kvPlan` does.
pub fn slotSize(caps: Caps, cost: KvCostModel, req: Request) error{WindowExceedsCeiling}!SlotSize {
    const window = try resolveWindow(caps, cost, req);
    return .{ .window = window, .per_slot_bytes = perSlotBytes(cost, window) };
}

/// The window of a session that no flag names: the session byte budget in whole granules,
/// floored at `limits.min_kv_window`, and capped by the ceiling. Fixed state stays outside.
/// A family with no per-token cost gets the whole ceiling.
pub fn defaultWindow(cost: KvCostModel, ceiling: u32, session_bytes: u64) u32 {
    std.debug.assert(ceiling >= 1);
    std.debug.assert(ceiling <= limits.max_model_ctx);
    std.debug.assert(cost.kv_bytes_per_token <= max_kv_bytes_per_token);

    if (cost.kv_bytes_per_token == 0) return ceiling;

    const whole = limits.floorToGranule(session_bytes / cost.kv_bytes_per_token);
    const window: u32 = @intCast(
        @min(@as(u64, ceiling), @max(@as(u64, limits.min_kv_window), whole)),
    );
    std.debug.assert(window >= 1);
    std.debug.assert(window <= ceiling);
    // A budget that holds the floor also holds the window, so a default never
    // reserves more than its byte budget.
    if (@as(u64, limits.min_kv_window) * cost.kv_bytes_per_token <= session_bytes) {
        std.debug.assert(@as(u64, window) * cost.kv_bytes_per_token <= session_bytes);
    }

    return window;
}

/// Both default windows of one model under its ceiling.
pub fn defaultWindows(cost: KvCostModel, ceiling: u32) DefaultWindows {
    const windows: DefaultWindows = .{
        .run = defaultWindow(cost, ceiling, limits.run_session_kv_bytes),
        .serve = defaultWindow(cost, ceiling, limits.serve_session_kv_bytes),
    };
    // The serve budget sits under the run budget, and `defaultWindow` never
    // shrinks as its budget grows.
    std.debug.assert(windows.serve <= windows.run);
    std.debug.assert(windows.run <= ceiling);
    return windows;
}

/// Both default windows of one model under its ceiling, when `fixed` is the default window that
/// the registry entry names for the placement. A fixed default names both windows. Null keeps the
/// session byte budgets.
pub fn defaultWindowsOf(cost: KvCostModel, ceiling: u32, fixed: ?u32) DefaultWindows {
    std.debug.assert(ceiling >= 1);
    std.debug.assert(ceiling <= limits.max_model_ctx);

    const window = fixed orelse return defaultWindows(cost, ceiling);
    std.debug.assert(window >= 1);
    std.debug.assert(window <= ceiling);
    return .{ .run = window, .serve = window };
}

/// The widest window, at most `window`, that the derived budget holds for `n_slots` slots. The
/// result floors at `min_window`, so a budget below the floor still gets it, and the preflight
/// then refuses it.
pub fn fitWindow(caps: Caps, cost: KvCostModel, n_slots: u32, window: u32) u32 {
    std.debug.assert(n_slots >= 1);
    std.debug.assert(n_slots <= caps.max_vram_slots);
    std.debug.assert(window >= 1);
    std.debug.assert(window <= windowCeil(caps));

    // A model with no per-token cost has no window to hold, so the window stands.
    if (cost.kv_bytes_per_token == 0) return window;

    const x = derivedX(caps);
    const fit = budgetWindow(caps, cost, x, n_slots, window);
    std.debug.assert(fit <= window);
    // A budget that holds the floor holds the fit, so its plan passes the
    // preflight.
    if (@as(u64, n_slots) * perSlotBytes(cost, @min(window, caps.min_window)) <= x) {
        std.debug.assert(@as(u64, n_slots) * perSlotBytes(cost, fit) <= x);
    }

    return fit;
}

/// The widest window under a refused `window` whose plan for `n_slots` slots fits the usable
/// share of `available` on `driver` beside `reserved`. Null means that no window in
/// `min_kv_window..window-1` fits, or that the model has no per-token cost.
pub fn largestFittingWindow(
    driver: limits.Driver,
    available: u64,
    reserved: u64,
    cost: KvCostModel,
    n_slots: u32,
    window: u32,
) ?u32 {
    std.debug.assert(n_slots >= 1);
    std.debug.assert(n_slots <= limits.max_vram_slots);
    std.debug.assert(window >= 1);
    std.debug.assert(window <= limits.max_model_ctx);
    std.debug.assert(cost.kv_bytes_per_token <= max_kv_bytes_per_token);
    std.debug.assert(cost.fixed_state_bytes_per_slot <= max_fixed_state_bytes);

    if (cost.kv_bytes_per_token == 0) return null;
    if (window <= limits.min_kv_window) return null;

    // `w` fits when `n_slots * (w * kv + fixed) <= usable - reserved`, and the
    // floor divisions below solve that for the largest `w`.
    const share = (limits.vramUsable(driver, available) -| reserved) / n_slots;
    const fit_positions = (share -| cost.fixed_state_bytes_per_slot) / cost.kv_bytes_per_token;
    const widest = @min(fit_positions, @as(u64, window - 1));
    if (widest < limits.min_kv_window) return null;

    const fit: u32 = @intCast(widest);
    std.debug.assert(fit >= limits.min_kv_window);
    std.debug.assert(fit < window);
    std.debug.assert(windowFits(driver, available, reserved, cost, n_slots, fit));
    if (fit + 1 < window) {
        std.debug.assert(!windowFits(driver, available, reserved, cost, n_slots, fit + 1));
    }

    return fit;
}

/// The model ceiling: `caps.model_ctx` under the engine bound. A named window
/// past it is a refusal.
pub fn windowCeil(caps: Caps) u32 {
    return @min(caps.model_ctx, caps.max_model_ctx);
}

/// The default KV VRAM budget: usable VRAM less the weights, the logits, and the scratch. It
/// saturates, so an over-subscribed device yields zero and the planner refuses.
pub fn derivedX(caps: Caps) u64 {
    return usable(caps) -| caps.weights -| caps.logits -| caps.scratch;
}

/// The share of the device budget a plan can occupy. It is the share
/// `limits.vramPlanFits` reads, which the preflight calls.
pub fn usable(caps: Caps) u64 {
    return limits.vramUsable(caps.driver, caps.vram_free);
}

/// What the residency blob ledger can reach: one blob per session the slots cannot hold, plus one
/// transient blob mid-swap. `blob` is one slot of the whole model at the window.
pub fn blobNeed(n_logical: u32, n_slots: u32, blob: u64) u64 {
    const evictable = n_logical -| n_slots;
    if (evictable == 0) return 0;
    return @as(u64, evictable + 1) * blob;
}

// -- helpers ----------------------------------------------------------------

/// The default ceiling: the model ceiling under the `run` default. The budget
/// window stops here when the request names no window.
fn implicitCeil(caps: Caps) u32 {
    return @min(windowCeil(caps), caps.default_ceil);
}

/// Whether `n_slots` slots at `window` fit beside `reserved`. Saturation
/// refuses an absurd reservation rather than wrapping past it.
fn windowFits(
    driver: limits.Driver,
    available: u64,
    reserved: u64,
    cost: KvCostModel,
    n_slots: u32,
    window: u32,
) bool {
    const kv = @as(u64, n_slots) *| perSlotBytes(cost, window);
    return limits.vramPlanFits(driver, reserved +| kv, available);
}

/// The window a pinned slot count fits under budget X: each slot's share of X, minus the fixed
/// state, in whole tokens. Clamped to `[min_window, cap]`. `resolveSlots` refuses a floor that X
/// cannot hold.
fn budgetWindow(caps: Caps, cost: KvCostModel, x: u64, n_slots: u32, cap: u32) u32 {
    std.debug.assert(n_slots >= 1);
    std.debug.assert(cost.kv_bytes_per_token >= 1);
    std.debug.assert(cap >= 1);

    const share = x / n_slots;
    const derived = (share -| cost.fixed_state_bytes_per_slot) / cost.kv_bytes_per_token;
    const capped: u32 = @intCast(@min(derived, @as(u64, cap)));
    // The cap wins over the floor: a model whose whole context sits under
    // `min_window` still gets a window it can address.
    const window = @min(cap, @max(caps.min_window, capped));
    std.debug.assert(window <= cap);
    return window;
}

/// The window resolves before the slots, because a slot costs one window of bytes. A budget with
/// a pinned slot count takes the budget window. Everything else takes the named window or the
/// serve default.
fn resolveWindow(caps: Caps, cost: KvCostModel, req: Request) error{WindowExceedsCeiling}!u32 {
    const ceil = windowCeil(caps);
    if (req.window) |w| {
        if (w > ceil) return error.WindowExceedsCeiling;
    }

    const flag_or_default = @min(req.window orelse caps.serve_default, ceil);
    const x = req.x_bytes orelse return flag_or_default;
    const s = req.slots orelse return flag_or_default;
    // A model with no per-token cost (pure recurrent state) has no window to
    // hold, so the flag or the default stands.
    if (cost.kv_bytes_per_token == 0) return flag_or_default;
    if (req.window) |w| return @min(budgetWindow(caps, cost, x, s, ceil), @min(w, ceil));

    return budgetWindow(caps, cost, x, s, implicitCeil(caps));
}

/// Slots follow the budget in mode A, or stand pinned when named. Null is a refusal. Mode B passes
/// the request through. Only the budget path can clamp: a pinned count is honored whole or refused.
fn resolveSlots(caps: Caps, cost: KvCostModel, req: Request, window: u32) ?ResolvedSlots {
    const x = req.x_bytes orelse return .{ .n_slots = req.slots orelse req.batch };
    const per_slot = perSlotBytes(cost, window);
    if (per_slot == 0) return null;

    if (req.slots) |s| {
        // Refuse when X cannot hold the pinned slots. `budgetWindow` floors at `min_window`, so an
        // floor that X cannot hold surfaces here and never shrinks silently.
        if (@as(u64, s) * per_slot > x) return null;
        return .{ .n_slots = s };
    }

    const raw = x / per_slot;
    if (raw < req.batch) return null;

    const ceiling: u64 = caps.max_vram_slots;
    return .{ .n_slots = @intCast(@min(raw, ceiling)), .clamped = raw > ceiling };
}

/// Split the RAM budget Y between the blob ledger and the prefix cache. Bytes past what the ledger
/// can reach go to the prefix cache. A caller with no logical count leaves the split unrun.
fn splitRam(cost: KvCostModel, req: Request, n_slots: u32, window: u32) KvPlan.Ram {
    const y = req.y_bytes orelse return .{ .blobs = 0, .prefix = 0 };
    const n_logical = req.n_logical orelse return .{ .blobs = y, .prefix = 0 };
    const blobs = @min(y, blobNeed(n_logical, n_slots, perSlotBytes(cost, window)));
    return .{ .blobs = blobs, .prefix = y - blobs };
}

// -- tests ------------------------------------------------------------------

const test_anchors = @import("test_anchors.zig");
const llama8bCaps = test_anchors.llama8bCaps;
const llama_8b_cost = test_anchors.llama_8b_cost;

// The same model at the f16 KV dtype: half the element size halves the
// per-token cost, and nothing else in the plan moves.
const llama_8b_f16_cost: KvCostModel = .{ .kv_bytes_per_token = 131_072 };

const no_vram_caps: Caps = llama8bCaps(0);

const PlanWant = struct {
    err: ?anyerror = null,
    n_slots: ?u32 = null,
    n_streams: ?u32 = null,
    window: ?u32 = null,
    vram_kv: ?u64 = null,
    slots_clamped: ?bool = null,
    /// The planned window against the default ceiling of the caps.
    versus_default_ceil: ?std.math.Order = null,
    /// The planned window equals the run default of this cost.
    run_default_of: ?KvCostModel = null,
};

const PlanCase = struct {
    name: []const u8,
    cost: KvCostModel,
    req: Request,
    /// A model context other than the one of `no_vram_caps`.
    model_ctx: ?u32 = null,
    want: PlanWant,
};

/// A refusal of the plan is the refusal of `slotSize`, so no message sizes a
/// window that the plan refuses.
fn checkPlan(c: PlanCase) !void {
    // Apply the model context of the case.
    var caps = no_vram_caps;
    if (c.model_ctx) |ctx| {
        caps.model_ctx = ctx;
    }

    const w = c.want;

    // Check that the plan and `slotSize` refuse.
    if (w.err) |err| {
        try std.testing.expectEqual(
            err,
            if (kvPlan(caps, c.cost, c.req)) |_| error.PlanDidNotRefuse else |e| e,
        );
        try std.testing.expectEqual(
            err,
            if (slotSize(caps, c.cost, c.req)) |_| error.SlotSizeDidNotRefuse else |e| e,
        );
        return;
    }

    // Check each field that the case names.
    const plan = try kvPlan(caps, c.cost, c.req);
    if (w.n_slots) |v| {
        try std.testing.expectEqual(v, plan.n_slots);
    }

    if (w.n_streams) |v| {
        try std.testing.expectEqual(v, plan.n_streams);
    }

    if (w.window) |v| {
        try std.testing.expectEqual(v, plan.window);
    }

    if (w.vram_kv) |v| {
        try std.testing.expectEqual(v, plan.vram.kv);
    }

    if (w.slots_clamped) |v| {
        try std.testing.expectEqual(v, plan.slots_clamped);
    }

    if (w.versus_default_ceil) |v| {
        try std.testing.expectEqual(v, std.math.order(plan.window, caps.default_ceil));
    }

    if (w.run_default_of) |cost| {
        try std.testing.expectEqual(
            defaultWindow(cost, caps.model_ctx, limits.run_session_kv_bytes),
            plan.window,
        );
    }
}

test "kvPlan: the planner anchors, the f16 dtype anchors, and the named-window anchors" {
    const gib: u64 = 1 << 30;
    const qwen_f16: KvCostModel = .{ .kv_bytes_per_token = 12_288 };
    const cases = [_]PlanCase{
        // A 5 GiB KV budget at window 512 holds 40 slots, of which 8 decode per tick.
        .{
            .name = "budget, window, and batch",
            .cost = llama_8b_cost,
            .req = .{ .x_bytes = 5 * gib, .window = 512, .batch = 8 },
            .want = .{ .n_slots = 40, .n_streams = 8, .window = 512, .vram_kv = 5 * gib },
        },
        // No flags: slots equal the decode width and the window is the serve default.
        .{
            .name = "no flags",
            .cost = llama_8b_cost,
            .req = .{ .batch = 4 },
            .want = .{ .n_slots = 4, .n_streams = 4, .window = 512 },
        },
        // A pinned slot count with a budget takes the window the budget fits:
        // 1 GiB over 4 slots at 256 KiB/token is a 1024-token window.
        .{
            .name = "pinned slots take the budget window",
            .cost = llama_8b_cost,
            .req = .{ .x_bytes = gib, .slots = 4, .batch = 4 },
            .want = .{ .n_slots = 4, .window = 1024, .vram_kv = gib },
        },
        // A slot at window 512 costs 128 MiB at 262144 bytes per token and 64 MiB
        // at 131072, so 1 GiB holds 8 slots at f32 and 16 at f16.
        .{
            .name = "f32 holds 8 slots",
            .cost = llama_8b_cost,
            .req = .{ .x_bytes = gib, .window = 512, .batch = 8 },
            .want = .{ .n_slots = 8, .slots_clamped = false },
        },
        .{
            .name = "f16 holds 16 slots",
            .cost = llama_8b_f16_cost,
            .req = .{ .x_bytes = gib, .window = 512, .batch = 8 },
            .want = .{ .n_slots = 16, .slots_clamped = false },
        },
        // 9 GiB over a 64 MiB slot derives 144 slots, which the 128-slot ceiling
        // cuts. The 1 GiB left over stays unused.
        .{
            .name = "f16 saturates the slot ceiling",
            .cost = llama_8b_f16_cost,
            .req = .{ .x_bytes = 9 * gib, .window = 512, .batch = 8 },
            .want = .{
                .n_slots = limits.max_vram_slots,
                .slots_clamped = true,
                .vram_kv = 8 * gib,
            },
        },
        .{
            .name = "f32 reaches no ceiling at 9 GiB",
            .cost = llama_8b_cost,
            .req = .{ .x_bytes = 9 * gib, .window = 512, .batch = 8 },
            .want = .{ .n_slots = 72, .slots_clamped = false },
        },
        // Half the per-token size holds twice the window, and the default ceiling
        // of 8192 grants that doubling free.
        .{
            .name = "f16 budget window doubles below the default ceiling",
            .cost = llama_8b_f16_cost,
            .req = .{ .x_bytes = gib, .slots = 4, .batch = 4 },
            .want = .{
                .n_slots = 4,
                .window = 2048,
                .versus_default_ceil = .lt,
                .slots_clamped = false,
            },
        },
        // 5 GiB over 4 pinned slots holds 10240 tokens at f16. The request names no
        // window, so the default ceiling cuts it to the run default of Llama-8B at
        // f32. A pinned count never raises the clamp witness.
        .{
            .name = "f16 budget window lands on the default ceiling",
            .cost = llama_8b_f16_cost,
            .req = .{ .x_bytes = 5 * gib, .slots = 4, .batch = 4 },
            .want = .{
                .n_slots = 4,
                .window = 8192,
                .run_default_of = llama_8b_cost,
                .slots_clamped = false,
                .vram_kv = 4 * gib,
            },
        },
        // The named window is the last context past the model ceiling of 262144.
        .{
            .name = "a named window one past the model ceiling",
            .cost = qwen_f16,
            .model_ctx = 262_144,
            .req = .{ .window = 262_145 },
            .want = .{ .err = error.WindowExceedsCeiling },
        },
        // The named 32768 sits under the model ceiling, so the budget fixes the window.
        .{
            .name = "a named window past the default ceiling takes the budget window",
            .cost = llama_8b_f16_cost,
            .req = .{ .x_bytes = 5 * gib, .slots = 4, .batch = 4, .window = 32_768 },
            .want = .{ .window = 10_240, .versus_default_ceil = .gt },
        },
        // One slot at 12288 bytes a token over 262144 positions reserves 3 GiB.
        .{
            .name = "a named window at the model ceiling",
            .cost = qwen_f16,
            .model_ctx = 262_144,
            .req = .{ .window = 262_144, .batch = 1 },
            .want = .{ .window = 262_144, .vram_kv = 3_221_225_472 },
        },
    };
    for (cases) |c| {
        errdefer std.debug.print("plan case: {s}\n", .{c.name});

        try checkPlan(c);
    }
}

test "kvPlan mode A: refusal, VRAM bound, slot band, and monotonicity in X" {
    const caps = llama8bCaps(8 << 30);
    const windows = [_]u32{ 128, 512, 2048 };
    const batches = [_]u32{ 1, 4, 8 };
    // 64 budgets from zero to 8 GiB. The grid is fixed, so a failure replays.
    const step: u64 = 128 << 20;
    for (windows) |w| {
        for (batches) |batch| {
            var previous_slots: u32 = 0;
            for (0..64) |i| {
                const x: u64 = @as(u64, @intCast(i)) * step;
                const raw = x / (@as(u64, w) * llama_8b_cost.kv_bytes_per_token);
                const plan = kvPlan(caps, llama_8b_cost, .{
                    .x_bytes = x,
                    .window = w,
                    .batch = batch,
                }) catch {
                    try std.testing.expect(raw < batch);
                    continue;
                };
                try std.testing.expect(raw >= batch);
                try std.testing.expect(plan.vram.kv <= x);
                try std.testing.expect(plan.n_slots >= batch);
                try std.testing.expect(plan.n_slots <= caps.max_vram_slots);
                // The ceiling never cuts the count without the flag.
                try std.testing.expectEqual(raw > caps.max_vram_slots, plan.slots_clamped);
                if (!plan.slots_clamped) {
                    try std.testing.expectEqual(raw, @as(u64, plan.n_slots));
                }
                try std.testing.expectEqual(batch, plan.n_streams);
                try std.testing.expect(plan.window <= windowCeil(caps));
                try std.testing.expect(plan.n_slots >= previous_slots);
                previous_slots = plan.n_slots;
            }

            // The widest budget on the grid saturates the physical ceiling once
            // the window is small enough to make a slot small.
            if (w == 128) {
                try std.testing.expectEqual(caps.max_vram_slots, previous_slots);
            }
        }
    }
}

test "kvPlan mode A: a smaller KV dtype never holds less" {
    // The two costs differ only in the per-token size, which is the one term
    // the dtype moves.
    const caps = llama8bCaps(8 << 30);
    const windows = [_]u32{ 128, 512, 2048 };
    const batches = [_]u32{ 1, 4, 8 };
    // 64 budgets from zero to 8 GiB. The grid is fixed, so a failure replays.
    const step: u64 = 128 << 20;
    for (windows) |w| {
        for (batches) |batch| {
            for (0..64) |i| {
                const req: Request = .{
                    .x_bytes = @as(u64, @intCast(i)) * step,
                    .window = w,
                    .batch = batch,
                };
                // A budget the large cost refuses says nothing about the small
                // one, so the pair is only comparable where f32 succeeds.
                const wide = kvPlan(caps, llama_8b_cost, req) catch continue;
                // A budget that holds f32 holds f16, so `try` is the implication.
                const half = try kvPlan(caps, llama_8b_f16_cost, req);
                try std.testing.expect(half.n_slots >= wide.n_slots);
                try std.testing.expect(half.window >= wide.window);
            }
        }
    }
}

test "kvPlan mode A with pinned slots: the budget window, its clamps, and its refusal" {
    const caps = llama8bCaps(8 << 30);
    // The VRAM bytes never exceed X, and the window grows monotonically with X.
    var previous_window: u32 = 0;
    for (1..33) |i| {
        const x: u64 = @as(u64, @intCast(i)) * (256 << 20);
        const plan = kvPlan(caps, llama_8b_cost, .{ .x_bytes = x, .slots = 4, .batch = 4 }) catch {
            // A refusal means 4 slots at the minimum window cost more than X.
            try std.testing.expect(4 * perSlotBytes(llama_8b_cost, limits.min_kv_window) > x);
            try std.testing.expectEqual(@as(u32, 0), previous_window);
            continue;
        };
        try std.testing.expectEqual(@as(u32, 4), plan.n_slots);
        try std.testing.expect(plan.vram.kv <= x);
        try std.testing.expect(plan.window >= limits.min_kv_window);
        try std.testing.expect(plan.window >= previous_window);
        previous_window = plan.window;
    }

    // A roomy budget saturates the default ceiling. 4 GiB a slot holds 16384
    // tokens, and the byte rule stops the unnamed window at
    // `2147483648 / 262144 = 8192`.
    const roomy = try kvPlan(caps, llama_8b_cost, .{ .x_bytes = 8 << 30, .slots = 2, .batch = 2 });
    try std.testing.expectEqual(@as(u32, 8192), roomy.window);
    try std.testing.expectEqual(
        defaultWindow(llama_8b_cost, caps.model_ctx, limits.run_session_kv_bytes),
        roomy.window,
    );

    // An explicit `--max-seq` caps the budget window, never raises it.
    const capped = try kvPlan(
        caps,
        llama_8b_cost,
        .{ .x_bytes = 1 << 30, .slots = 4, .batch = 4, .window = 300 },
    );
    try std.testing.expectEqual(@as(u32, 300), capped.window);

    // A budget under the minimum window refuses loudly instead of flooring.
    try std.testing.expectError(error.KvVramBudgetTooSmall, kvPlan(caps, llama_8b_cost, .{
        .x_bytes = 4 * perSlotBytes(llama_8b_cost, limits.min_kv_window) - 1,
        .slots = 4,
        .batch = 4,
    }));

    // Fixed per-slot state takes its bytes before the window, and a pure
    // recurrent-state model keeps the default window.
    const gdn_cost: KvCostModel = .{
        .kv_bytes_per_token = 0,
        .fixed_state_bytes_per_slot = 1 << 20,
    };
    const gdn = try kvPlan(caps, gdn_cost, .{ .x_bytes = 8 << 20, .slots = 4, .batch = 4 });
    try std.testing.expectEqual(caps.serve_default, gdn.window);
    try std.testing.expectEqual(@as(u64, 4 << 20), gdn.vram.kv);
    try std.testing.expectError(error.KvVramBudgetTooSmall, kvPlan(caps, gdn_cost, .{
        .x_bytes = 3 << 20,
        .slots = 4,
        .batch = 4,
    }));
}

test "derivedX: its plan fits the preflight, and an over-subscribed device refuses" {
    const combos = [_]struct { weights: u64, logits: u64, scratch: u64 }{
        .{ .weights = 0, .logits = 0, .scratch = 0 },
        .{ .weights = 5 << 30, .logits = 512 << 20, .scratch = 128 << 20 },
        .{ .weights = 6 << 30, .logits = 1 << 30, .scratch = 0 }, // exactly the usable share
        .{ .weights = 7 << 30, .logits = 1 << 30, .scratch = 1 << 20 }, // past the usable share
    };
    for (combos) |combo| {
        var caps = llama8bCaps(8 << 30);
        caps.weights = combo.weights;
        caps.logits = combo.logits;
        caps.scratch = combo.scratch;
        const x = derivedX(caps);
        const plan = kvPlan(caps, llama_8b_cost, .{
            .x_bytes = x,
            .window = 512,
            .batch = 1,
        }) catch {
            // A refusal means the remainder cannot hold one slot.
            try std.testing.expect(x < 512 * llama_8b_cost.kv_bytes_per_token);
            continue;
        };
        try std.testing.expect(planFits(caps, plan));
    }

    // The last two combos leave nothing, so the refusal above is reached.
    var full = llama8bCaps(8 << 30);
    full.weights = 7 << 30;
    full.logits = 1 << 30;
    try std.testing.expectEqual(@as(u64, 0), derivedX(full));
}

test "slotSize: the bytes it names are the bytes of the plan" {
    const caps = llama8bCaps(8 << 30);
    const req: Request = .{ .x_bytes = 1 << 30, .window = 512, .batch = 2 };
    const q = try slotSize(caps, llama_8b_cost, req);
    const plan = try kvPlan(caps, llama_8b_cost, req);
    try std.testing.expectEqual(plan.window, q.window);
    try std.testing.expectEqual(plan.vram.kv, @as(u64, plan.n_slots) * q.per_slot_bytes);

    // One slot short of the decode width refuses, and `slotSize` explains why.
    var tight = req;
    tight.x_bytes = q.per_slot_bytes;
    try std.testing.expectError(error.KvVramBudgetTooSmall, kvPlan(caps, llama_8b_cost, tight));
    try std.testing.expect(tight.x_bytes.? / q.per_slot_bytes < tight.batch);

    // With no window flag `slotSize` reads the window the planner defaults to.
    const bare = try slotSize(caps, llama_8b_cost, .{ .x_bytes = 1 << 30, .batch = 1 });
    try std.testing.expectEqual(caps.serve_default, bare.window);

    // With pinned slots `slotSize` reads the budget window the planner derives.
    const pinned_req: Request = .{ .x_bytes = 1 << 30, .slots = 4, .batch = 4 };
    const pq = try slotSize(caps, llama_8b_cost, pinned_req);
    const pp = try kvPlan(caps, llama_8b_cost, pinned_req);
    try std.testing.expectEqual(pp.window, pq.window);
}

test "pinned: passes the shape through and reserves nothing" {
    const plan = pinned(3, 777);
    try std.testing.expectEqual(@as(u32, 3), plan.n_slots);
    try std.testing.expectEqual(@as(u32, 3), plan.n_streams);
    try std.testing.expectEqual(@as(u32, 777), plan.window);
    try std.testing.expectEqual(@as(u64, 0), plan.vram.weights);
    try std.testing.expectEqual(@as(u64, 0), plan.vram.kv);
    try std.testing.expectEqual(@as(u64, 0), plan.vram.logits);
    try std.testing.expectEqual(@as(u64, 0), plan.vram.scratch);
    // A pinned plan reserves nothing, so no device budget can refuse it.
    try std.testing.expect(planFits(no_vram_caps, plan));
    // A pinned slot count past the decode ceiling keeps the width at the
    // ceiling: breadth follows the budget, width is stepped.
    try std.testing.expectEqual(limits.max_batch, pinned(40, 512).n_streams);
}

test "kvPlan mode B: degenerate input reproduces the shipped shapes" {
    for (1..limits.max_batch + 1) |b| {
        const batch: u32 = @intCast(b);
        const plan = try kvPlan(no_vram_caps, llama_8b_cost, .{ .batch = batch });
        try std.testing.expectEqual(batch, plan.n_slots);
        try std.testing.expectEqual(batch, plan.n_streams);
        try std.testing.expectEqual(no_vram_caps.serve_default, plan.window);
        try std.testing.expectEqual(@as(u64, 0), plan.ram.blobs);
        try std.testing.expectEqual(@as(u64, 0), plan.ram.prefix);
    }

    // A model whose context sits below the serve default caps the window.
    var narrow_caps = no_vram_caps;
    narrow_caps.model_ctx = 256;
    const narrow = try kvPlan(narrow_caps, llama_8b_cost, .{ .batch = 1 });
    try std.testing.expectEqual(@as(u32, 256), narrow.window);

    // A slot count without a budget passes through at the serve default, and
    // slots past the decode ceiling keep the requested width.
    const caps = llama8bCaps(8 << 30);
    const cost: KvCostModel = .{ .kv_bytes_per_token = 4 << 20 };
    const wide = try kvPlan(caps, cost, .{ .slots = 40, .batch = 2 });
    try std.testing.expectEqual(@as(u32, 40), wide.n_slots);
    try std.testing.expectEqual(@as(u32, 2), wide.n_streams);
    try std.testing.expectEqual(caps.serve_default, wide.window);

    // An explicit window wins, and the RAM budget passes through.
    const explicit = try kvPlan(
        caps,
        cost,
        .{ .slots = 2, .batch = 2, .window = 300, .y_bytes = 1 << 30 },
    );
    try std.testing.expectEqual(@as(u32, 300), explicit.window);
    try std.testing.expectEqual(@as(u64, 1 << 30), explicit.ram.blobs);
}

test "kvPlan: a named window is refused past the model ceiling, an unnamed one stays under" {
    // The last context sits past the engine bound, so the ceiling there is the
    // bound itself.
    const contexts = [_]u32{ 256, 8192, 131_072, limits.max_model_ctx, limits.max_model_ctx + 1 };
    const costs = [_]KvCostModel{
        llama_8b_cost,
        .{ .kv_bytes_per_token = 12_288, .fixed_state_bytes_per_slot = 20_201_472 },
        .{ .kv_bytes_per_token = 0, .fixed_state_bytes_per_slot = 1 << 20 },
    };
    const requests = [_]Request{
        .{ .batch = 1 },
        .{ .slots = 4, .batch = 4 },
        .{ .x_bytes = 8 << 30, .batch = 1 },
        .{ .x_bytes = 8 << 30, .slots = 4, .batch = 4 },
    };
    for (contexts) |model_ctx| {
        for (costs) |cost| {
            var caps = no_vram_caps;
            caps.model_ctx = model_ctx;
            const ceil = windowCeil(caps);
            try std.testing.expectEqual(@min(model_ctx, limits.max_model_ctx), ceil);
            // The caller derives both defaults at the model ceiling.
            caps.serve_default = defaultWindow(cost, ceil, limits.serve_session_kv_bytes);
            caps.default_ceil = defaultWindow(cost, ceil, limits.run_session_kv_bytes);
            const windows = [_]?u32{
                null,
                1,
                limits.min_kv_window,
                ceil - 1,
                ceil,
                ceil + 1,
                std.math.maxInt(u32),
            };
            for (requests) |base| {
                for (windows) |window| {
                    var req = base;
                    req.window = window;
                    const past = if (window) |w| w > ceil else false;
                    if (kvPlan(caps, cost, req)) |plan| {
                        try std.testing.expect(!past);
                        try std.testing.expect(plan.window <= ceil);
                        if (window == null) {
                            try std.testing.expect(plan.window <= caps.default_ceil);
                        }
                    } else |err| {
                        // A window past the ceiling is the one window refusal,
                        // and every other refusal is the budget's.
                        const want: anyerror = if (past)
                            error.WindowExceedsCeiling
                        else
                            error.KvVramBudgetTooSmall;

                        try std.testing.expectEqual(want, err);
                    }
                }
            }
        }
    }
}

test "defaultWindow: the registry models get their byte-budget windows" {
    // One case per registry shape at its registry KV dtype. The run budget is
    // 2147483648 bytes and the serve budget 134217728.
    const Case = struct {
        shape: KvShape,
        kv_dtype: dtype.KvDtype,
        declared: u32,
        override: ?u32 = null,
        cost: u64,
        fixed: u64 = 0,
        ceiling: u32,
        run: u32,
        serve: u32,
    };
    const qwen_2b: KvShape.Recurrent = .{
        .full_attention_interval = 4,
        .conv_kernel = 4,
        .state_size = 128,
        .group_count = 16,
        .time_step_rank = 16,
    };
    var qwen_9b = qwen_2b;
    qwen_9b.time_step_rank = 32;
    const cases = [_]Case{
        // SmolLM2-135M at f32: `2 * 30 * 192 * 4 = 46080` bytes a token.
        // `2147483648 / 46080 = 46603` rounds down to 46592, which the 8192
        // ceiling cuts, and `134217728 / 46080 = 2912` rounds down to 2816.
        .{
            .shape = .{ .n_layers = 30, .kv_row_elems = 3 * 64 },
            .kv_dtype = .f32,
            .declared = 8192,
            .cost = 46_080,
            .ceiling = 8192,
            .run = 8192,
            .serve = 2816,
        },
        // Llama-3.1-8B Q8_0 at f16: `2 * 32 * 1024 * 2 = 131072` bytes a token.
        // `2147483648 / 131072 = 16384` and `134217728 / 131072 = 1024`.
        .{
            .shape = .{ .n_layers = 32, .kv_row_elems = 8 * 128 },
            .kv_dtype = .f16,
            .declared = 131_072,
            .cost = 131_072,
            .ceiling = 131_072,
            .run = 16_384,
            .serve = 1024,
        },
        // Llama-3.1-8B Q4_0 at f32 under its 8192 override: 262144 bytes a
        // token. `2147483648 / 262144 = 8192` meets the override ceiling, and
        // `134217728 / 262144 = 512`.
        .{
            .shape = .{ .n_layers = 32, .kv_row_elems = 8 * 128 },
            .kv_dtype = .f32,
            .declared = 131_072,
            .override = 8192,
            .cost = 262_144,
            .ceiling = 8192,
            .run = 8192,
            .serve = 512,
        },
        // The Llama-3.1-8B shape at f32 with no context override: 262144
        // bytes a token under the full 131072 ceiling, so
        // `2147483648 / 262144 = 8192` and `134217728 / 262144 = 512`.
        .{
            .shape = .{ .n_layers = 32, .kv_row_elems = 8 * 128 },
            .kv_dtype = .f32,
            .declared = 131_072,
            .cost = 262_144,
            .ceiling = 131_072,
            .run = 8192,
            .serve = 512,
        },
        // Qwen3.5-2B at f16: 6 attention layers at `2 * 512 * 2 = 2048` bytes
        // make 12288 bytes a token, and 18 recurrent layers hold 1122304 bytes
        // each. `2147483648 / 12288 = 174762` rounds down to 174592, and
        // `134217728 / 12288 = 10922` rounds down to 10752.
        .{
            .shape = .{ .n_layers = 24, .kv_row_elems = 2 * 256, .recurrent = qwen_2b },
            .kv_dtype = .f16,
            .declared = 262_144,
            .cost = 12_288,
            .fixed = 18 * 1_122_304,
            .ceiling = 262_144,
            .run = 174_592,
            .serve = 10_752,
        },
        // Qwen3.5-9B at f16: 8 attention layers at `2 * 1024 * 2 = 4096`
        // bytes make 32768 bytes a token, and 24 recurrent layers hold 2195456
        // bytes each. `2147483648 / 32768 = 65536` and
        // `134217728 / 32768 = 4096`.
        .{
            .shape = .{ .n_layers = 32, .kv_row_elems = 4 * 256, .recurrent = qwen_9b },
            .kv_dtype = .f16,
            .declared = 262_144,
            .cost = 32_768,
            .fixed = 24 * 2_195_456,
            .ceiling = 262_144,
            .run = 65_536,
            .serve = 4096,
        },
    };
    for (cases) |case| {
        const cost = costModel(case.shape, case.kv_dtype);
        try std.testing.expectEqual(case.cost, cost.kv_bytes_per_token);
        try std.testing.expectEqual(case.fixed, cost.fixed_state_bytes_per_slot);
        const ceiling = limits.contextCeiling(case.declared, case.override);
        try std.testing.expectEqual(case.ceiling, ceiling);
        try std.testing.expectEqual(
            case.run,
            defaultWindow(cost, ceiling, limits.run_session_kv_bytes),
        );
        try std.testing.expectEqual(
            case.serve,
            defaultWindow(cost, ceiling, limits.serve_session_kv_bytes),
        );
        // No registry model gets a window under 8192 for `run` or under 512
        // per serve session.
        try std.testing.expect(case.run >= 8192);
        try std.testing.expect(case.serve >= 512);
    }
}

test "defaultWindow: never past the ceiling or the budget, and never shallower for a smaller cost" {
    const costs = [_]u64{ 0, 1, 12_288, 32_768, 46_080, 131_072, 262_144, 1 << 30 };
    const ceilings = [_]u32{
        1,
        limits.min_kv_window,
        limits.window_granule,
        8192,
        131_072,
        limits.max_model_ctx,
    };
    const budgets = [_]u64{
        0,
        limits.serve_session_kv_bytes,
        limits.run_session_kv_bytes,
        1 << 40,
    };
    for (ceilings) |ceiling| {
        for (budgets) |bytes| {
            for (costs, 0..) |per_token, i| {
                const cost: KvCostModel = .{ .kv_bytes_per_token = per_token };
                const window = defaultWindow(cost, ceiling, bytes);
                try std.testing.expect(window >= 1);
                try std.testing.expect(window <= ceiling);
                if (per_token == 0) {
                    // A zero per-token cost fits the whole ceiling.
                    try std.testing.expectEqual(ceiling, window);
                    continue;
                }

                // A budget that holds the floor bounds the reservation.
                if (@as(u64, limits.min_kv_window) * per_token <= bytes) {
                    try std.testing.expect(@as(u64, window) * per_token <= bytes);
                }

                // The list is sorted, so every later cost is dearer.
                for (costs[i + 1 ..]) |dearer| {
                    const deeper = defaultWindow(.{ .kv_bytes_per_token = dearer }, ceiling, bytes);
                    try std.testing.expect(deeper <= window);
                }
            }
        }
    }
}

test "defaultWindows: each field is its budget window, and serve never passes run" {
    const costs = [_]u64{ 0, 1, 12_288, 131_072, 262_144, 1 << 30 };
    const ceilings = [_]u32{ 1, limits.min_kv_window, 8192, 131_072, limits.max_model_ctx };
    for (ceilings) |ceiling| {
        for (costs) |per_token| {
            const cost: KvCostModel = .{ .kv_bytes_per_token = per_token };
            const windows = defaultWindows(cost, ceiling);
            try std.testing.expectEqual(
                defaultWindow(cost, ceiling, limits.run_session_kv_bytes),
                windows.run,
            );
            try std.testing.expectEqual(
                defaultWindow(cost, ceiling, limits.serve_session_kv_bytes),
                windows.serve,
            );
            try std.testing.expect(windows.serve <= windows.run);
        }
    }

    // The costliest registry model: an 8B at f32 KV keeps 8192 and 512.
    const llama = defaultWindows(llama_8b_cost, 131_072);
    try std.testing.expectEqual(@as(u32, 8192), llama.run);
    try std.testing.expectEqual(@as(u32, 512), llama.serve);
}

test "fitWindow: it keeps a window that fits, cuts one that binds, and floors at the minimum" {
    // 16 GiB free leaves 14 GiB usable, which holds the 2 GiB of one slot at
    // 8192 tokens, so the window stands.
    try std.testing.expectEqual(
        @as(u32, 8192),
        fitWindow(llama8bCaps(16 << 30), llama_8b_cost, 1, 8192),
    );

    // 1 GiB free leaves `1073741824 / 8 * 7 = 939524096` usable bytes, which
    // hold `939524096 / 262144 = 3584` tokens for one slot.
    const tight = llama8bCaps(1 << 30);
    const fit = fitWindow(tight, llama_8b_cost, 1, 8192);
    try std.testing.expectEqual(@as(u32, 3584), fit);
    // The fit is the widest window whose plan passes the preflight.
    try std.testing.expect(planFits(tight, try kvPlan(tight, llama_8b_cost, .{ .window = fit })));
    try std.testing.expect(
        !planFits(tight, try kvPlan(tight, llama_8b_cost, .{ .window = fit + 1 })),
    );
    // Two slots split the same budget, so each gets `3584 / 2 = 1792` tokens.
    try std.testing.expectEqual(@as(u32, 1792), fitWindow(tight, llama_8b_cost, 2, 8192));

    // 16 MiB free leaves 14680064 usable bytes, which hold only 56 tokens. The
    // fit floors at the minimum window, and the preflight refuses that plan.
    const starved = llama8bCaps(16 << 20);
    const floor = fitWindow(starved, llama_8b_cost, 1, 8192);
    try std.testing.expectEqual(limits.min_kv_window, floor);
    try std.testing.expect(
        !planFits(starved, try kvPlan(starved, llama_8b_cost, .{ .window = floor })),
    );
    // A window under the floor keeps its own size, because the cap wins over
    // the floor.
    try std.testing.expectEqual(@as(u32, 100), fitWindow(starved, llama_8b_cost, 1, 100));
    // A model with no per-token cost has no window to fit.
    try std.testing.expectEqual(
        @as(u32, 8192),
        fitWindow(starved, .{ .kv_bytes_per_token = 0 }, 1, 8192),
    );
}

test "largestFittingWindow: the widest fit sits between the floor and the refused window" {
    // 8000000 available bytes leave 7000000 usable. A 6500000 reservation
    // leaves 500000, which holds 500 tokens at 1000 bytes each.
    const cost: KvCostModel = .{ .kv_bytes_per_token = 1000 };
    try std.testing.expectEqual(
        @as(?u32, 500),
        largestFittingWindow(.other, 8_000_000, 6_500_000, cost, 1, 1000),
    );
    // The fixed state comes off each slot's share first: 620000 over two
    // slots is 310000, and 300000 of it holds 300 tokens.
    const hybrid: KvCostModel = .{
        .kv_bytes_per_token = 1000,
        .fixed_state_bytes_per_slot = 10_000,
    };
    try std.testing.expectEqual(
        @as(?u32, 300),
        largestFittingWindow(.other, 8_000_000, 6_380_000, hybrid, 2, 1000),
    );
    // A budget past the refused window stops one under it.
    try std.testing.expectEqual(
        @as(?u32, 999),
        largestFittingWindow(.other, 8_000_000, 0, cost, 1, 1000),
    );
    // The 8B at 1 GiB free agrees with `fitWindow`: 3584 tokens for one slot
    // and 1792 for two.
    try std.testing.expectEqual(
        @as(?u32, 3584),
        largestFittingWindow(.other, 1 << 30, 0, llama_8b_cost, 1, 8192),
    );
    try std.testing.expectEqual(
        @as(?u32, 1792),
        largestFittingWindow(.other, 1 << 30, 0, llama_8b_cost, 2, 8192),
    );
}

test "largestFittingWindow: the translation-layer entry uses three quarters of the budget" {
    // 8000000 available bytes leave 6000000 usable on that entry. A 5500000 reservation leaves
    // 500000, which holds 500 tokens. The default entry leaves 1500000, past the refused window.
    const cost: KvCostModel = .{ .kv_bytes_per_token = 1000 };
    try std.testing.expectEqual(
        @as(?u32, 500),
        largestFittingWindow(.vulkan_on_d3d12, 8_000_000, 5_500_000, cost, 1, 1000),
    );
    try std.testing.expectEqual(
        @as(?u32, 999),
        largestFittingWindow(.other, 8_000_000, 5_500_000, cost, 1, 1000),
    );

    // A plan under the default line and past the translation-layer line fits only the default
    // caps.
    var caps = llama8bCaps(8_000_000);
    const plan = pinned(1, limits.min_kv_window);
    var fitted = plan;
    fitted.vram = .{ .weights = 6_500_000, .kv = 0, .logits = 0, .scratch = 0 };
    try std.testing.expect(planFits(caps, fitted));
    caps.driver = .vulkan_on_d3d12;
    try std.testing.expect(!planFits(caps, fitted));
}

test "largestFittingWindow: a widest fit under the floor gives null" {
    // 100000 bytes hold 100 tokens, which fit but sit under the floor.
    const cost: KvCostModel = .{ .kv_bytes_per_token = 1000 };
    try std.testing.expect(windowFits(.other, 8_000_000, 6_900_000, cost, 1, 100));
    try std.testing.expectEqual(
        @as(?u32, null),
        largestFittingWindow(.other, 8_000_000, 6_900_000, cost, 1, 1000),
    );
    // The 8B at 16 MiB free holds 56 tokens.
    try std.testing.expectEqual(
        @as(?u32, null),
        largestFittingWindow(.other, 16 << 20, 0, llama_8b_cost, 1, 8192),
    );
}

test "largestFittingWindow: a refused window at or under the floor gives null" {
    const cost: KvCostModel = .{ .kv_bytes_per_token = 1000 };
    try std.testing.expectEqual(
        @as(?u32, null),
        largestFittingWindow(.other, 8_000_000, 6_900_000, cost, 1, limits.min_kv_window),
    );
    try std.testing.expectEqual(
        @as(?u32, null),
        largestFittingWindow(.other, 8_000_000, 6_900_000, cost, 1, 100),
    );
    try std.testing.expectEqual(
        @as(?u32, null),
        largestFittingWindow(.other, 8_000_000, 0, cost, 1, limits.min_kv_window),
    );
    // One past the floor leaves the floor itself to suggest.
    try std.testing.expectEqual(
        @as(?u32, limits.min_kv_window),
        largestFittingWindow(.other, 8_000_000, 0, cost, 1, limits.min_kv_window + 1),
    );
}

test "largestFittingWindow: null when no window fits" {
    const cost: KvCostModel = .{ .kv_bytes_per_token = 1000 };
    // The reservation alone takes the usable share, or passes it.
    try std.testing.expectEqual(
        @as(?u32, null),
        largestFittingWindow(.other, 8_000_000, 7_000_000, cost, 1, 1000),
    );
    try std.testing.expectEqual(
        @as(?u32, null),
        largestFittingWindow(.other, 8_000_000, 7_000_001, cost, 1, 1000),
    );
    try std.testing.expectEqual(@as(?u32, null), largestFittingWindow(.other, 0, 0, cost, 1, 1000));
    // The fixed state alone passes the share of one slot.
    const hybrid: KvCostModel = .{
        .kv_bytes_per_token = 1000,
        .fixed_state_bytes_per_slot = 1_000_000,
    };
    try std.testing.expectEqual(
        @as(?u32, null),
        largestFittingWindow(.other, 8_000_000, 6_500_000, hybrid, 1, 1000),
    );
}

test "largestFittingWindow: a model with no per-token cost gives null" {
    try std.testing.expectEqual(
        @as(?u32, null),
        largestFittingWindow(.other, 1 << 40, 0, .{ .kv_bytes_per_token = 0 }, 1, 8192),
    );
    const state_only: KvCostModel = .{
        .kv_bytes_per_token = 0,
        .fixed_state_bytes_per_slot = 1 << 20,
    };
    try std.testing.expectEqual(
        @as(?u32, null),
        largestFittingWindow(.other, 1 << 40, 0, state_only, 4, 8192),
    );
}

fn checkLargestFit(_: void, seed: u64) anyerror!void {
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    const cost: KvCostModel = .{
        .kv_bytes_per_token = r.intRangeAtMost(u64, 0, 64),
        .fixed_state_bytes_per_slot = r.intRangeAtMost(u64, 0, 4096),
    };
    const n_slots = r.intRangeAtMost(u32, 1, 4);
    const window = r.intRangeAtMost(u32, 1, 400);
    const reserved = r.intRangeAtMost(u64, 0, 1 << 20);
    // The spread covers budgets under the floor, inside the range, and
    // past the window.
    const top = reserved + @as(
        u64,
        n_slots,
    ) * (420 * cost.kv_bytes_per_token + cost.fixed_state_bytes_per_slot);
    const available = r.intRangeAtMost(u64, 0, 2 * top);
    const got = largestFittingWindow(.other, available, reserved, cost, n_slots, window);
    if (cost.kv_bytes_per_token == 0) {
        try std.testing.expectEqual(@as(?u32, null), got);
        return;
    }

    var want: ?u32 = null;
    var w: u32 = window;
    while (w > limits.min_kv_window) {
        w -= 1;
        const kv = @as(
            u64,
            n_slots,
        ) * (@as(u64, w) * cost.kv_bytes_per_token + cost.fixed_state_bytes_per_slot);
        if (limits.vramPlanFits(.other, reserved + kv, available)) {
            want = w;
            break;
        }
    }

    try std.testing.expectEqual(want, got);
}

test "largestFittingWindow: the result matches a scan down from the refused window" {
    try prop.forAll(
        .{ .site = 0x5EED_0032, .cases = 2000 },
        {},
        u64,
        prop.genSeed(void),
        checkLargestFit,
    );
}

test "kvPlan: the RAM split fills the blob ledger first and the prefix cache with the rest" {
    // Llama-8B at window 512 sizes a slot at 128 MiB.
    try std.testing.expectEqual(@as(u64, 128 << 20), perSlotBytes(llama_8b_cost, 512));

    // 6 sessions over 4 slots evict 2, so the ledger reaches 3 blobs (384 MiB).
    const over = try kvPlan(no_vram_caps, llama_8b_cost, .{
        .slots = 4,
        .batch = 4,
        .window = 512,
        .y_bytes = 512 << 20,
        .n_logical = 6,
    });
    try std.testing.expectEqual(@as(u64, 384 << 20), over.ram.blobs);
    try std.testing.expectEqual(@as(u64, 128 << 20), over.ram.prefix);

    // A budget under that reach holds the ledger alone.
    const tight = try kvPlan(no_vram_caps, llama_8b_cost, .{
        .slots = 4,
        .batch = 4,
        .window = 512,
        .y_bytes = 256 << 20,
        .n_logical = 6,
    });
    try std.testing.expectEqual(@as(u64, 256 << 20), tight.ram.blobs);
    try std.testing.expectEqual(@as(u64, 0), tight.ram.prefix);

    // Every session sits in a slot, so no eviction can occur and the whole
    // budget holds the prefix cache.
    const resident = try kvPlan(no_vram_caps, llama_8b_cost, .{
        .slots = 4,
        .batch = 4,
        .window = 512,
        .y_bytes = 512 << 20,
        .n_logical = 4,
    });
    try std.testing.expectEqual(@as(u64, 0), resident.ram.blobs);
    try std.testing.expectEqual(@as(u64, 512 << 20), resident.ram.prefix);
}

test "kvPlan: the RAM split conserves Y, and both shares grow with it" {
    const logicals = [_]u32{ 4, 5, 6, 8 };
    // 17 budgets from zero to 1 GiB. The grid is fixed, so a failure replays.
    const step: u64 = 64 << 20;
    for (logicals) |n_logical| {
        const evictable = n_logical -| 4;
        const need: u64 = if (evictable == 0) 0 else @as(
            u64,
            evictable + 1,
        ) * perSlotBytes(llama_8b_cost, 512);

        var previous_blobs: u64 = 0;
        var previous_prefix: u64 = 0;
        for (0..17) |i| {
            const y: u64 = @as(u64, @intCast(i)) * step;
            const plan = try kvPlan(no_vram_caps, llama_8b_cost, .{
                .slots = 4,
                .batch = 4,
                .window = 512,
                .y_bytes = y,
                .n_logical = n_logical,
            });
            try std.testing.expectEqual(y, plan.ram.blobs + plan.ram.prefix);
            try std.testing.expect(plan.ram.blobs >= previous_blobs);
            try std.testing.expect(plan.ram.prefix >= previous_prefix);
            // The prefix cache takes nothing until the ledger holds its whole
            // reach.
            if (plan.ram.prefix > 0) {
                try std.testing.expectEqual(need, plan.ram.blobs);
            }

            previous_blobs = plan.ram.blobs;
            previous_prefix = plan.ram.prefix;
        }

        // The widest budget on the grid outgrows every reach on the list.
        try std.testing.expectEqual(need, previous_blobs);
    }
}

test "kvPlan: a half-stated split keeps the shipped reservation" {
    // No logical count: the whole budget holds the ledger alone.
    const no_count = try kvPlan(no_vram_caps, llama_8b_cost, .{
        .slots = 4,
        .batch = 4,
        .window = 512,
        .y_bytes = 512 << 20,
    });
    try std.testing.expectEqual(@as(u64, 512 << 20), no_count.ram.blobs);
    try std.testing.expectEqual(@as(u64, 0), no_count.ram.prefix);

    // A logical count with no budget has nothing to split.
    const no_budget = try kvPlan(no_vram_caps, llama_8b_cost, .{
        .slots = 4,
        .batch = 4,
        .window = 512,
        .n_logical = 6,
    });
    try std.testing.expectEqual(@as(u64, 0), no_budget.ram.blobs);
    try std.testing.expectEqual(@as(u64, 0), no_budget.ram.prefix);
}

test "kvPlan mode A: the RAM split reads the budget-derived slot count" {
    // The 5 GiB anchor holds 40 slots at window 512, so 48 sessions evict 8 and
    // the ledger reaches 9 blobs (1152 MiB of the 2 GiB budget).
    const plan = try kvPlan(no_vram_caps, llama_8b_cost, .{
        .x_bytes = 5 * 1024 * 1024 * 1024,
        .window = 512,
        .batch = 8,
        .y_bytes = 2 << 30,
        .n_logical = 48,
    });
    try std.testing.expectEqual(@as(u32, 40), plan.n_slots);
    try std.testing.expectEqual(@as(u64, 9 * (128 << 20)), plan.ram.blobs);
    try std.testing.expectEqual(@as(u64, (2 << 30) - 9 * (128 << 20)), plan.ram.prefix);
    try std.testing.expectEqual(@as(u64, 2 << 30), plan.ram.blobs + plan.ram.prefix);
}
