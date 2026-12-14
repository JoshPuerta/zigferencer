//! Role. The device placements of a boot: the fused fit, the VRAM budgets, and the hybrid
//! placement. The CLI measures the device once (`ModelNeeds`, `DeviceCapacity`), `resolve` calls
//! `choosePlacement`, and the CLI logs the value and constructs the runner it names. Nothing here
//! reads a device or logs, so a table test runs every device entry with no GPU.
//!
//! Log order. The value keeps the order of the boot lines. A `LayerChoice` value holds the lines
//! before the split and the split itself. The placement holds the lines of the runner the split
//! selects. A refusal follows every line before it, so the CLI logs the `LayerChoice` lines first
//! and then formats the refusal.
//!
//! VRAM budgets. One KV region holds every slot at the window, so the device buffer limits bound
//! the product of the two. With pinned slots the budget holds the window, so the clamp runs on the
//! plan and a cut window replans at the same slot count. The budget can still lower a named window,
//! which is a cap there (`kv_plan.resolveWindow`).
//!
//! Unpinned budgets. The window is known first: the flag, or the serve default the limits leave for
//! one slot. The budget sets the slots, so the limits cap the slot count. The limits never shrink a
//! named window, and a shape they refuse at any slot count reaches the runner, which refuses it
//! with the numbers.
//!
//! Window fits. A named window passes through every fit, so the planner or the runner refuses it
//! with the numbers. A default window shrinks, first to the device buffer limits and then to the
//! VRAM figure. When no granule fits, the default stands and the runner refuses it.
//!
//! Slots. A fused serve plan holds at least the `fused_min_slots` of the family entry: the llama
//! runner keeps a spare stream. The hybrid runner indexes its device suffix by `limits.max_batch`,
//! so a hybrid slot count past that ceiling refuses when a flag pinned it and clamps when the
//! serve options derived it.
//!
//! Family. A placement reads the values of the family entry of the card, never the layer shape.
//!
//! Rotation. A model with folded weights runs on the device alone or on the host alone: the fused
//! runner rotates on the device, the CPU runner rotates on the host, and the GPU layers of a
//! hybrid apply no rotation. An auto split of a run or a serve boot that the budget puts on both
//! becomes the all-host split, and the boot states it in one line. A pinned count that puts the
//! model on both refuses here, before the load of the runner, and so does an auto split of a bench.
//! The refusal names the placements that run the model.
//!
//! Expert frames. A fused runner with frame needs gets a frame plan beside its KV plan. Each value
//! of `--expert-frames` maps to the byte budgets of `planFrames`:
//!
//!   flag   device budget            host budget          refusal
//!   none   spare + experts * row    0                    expert_frames_needed
//!   all    the same as none
//!   auto   usable - fixed - row     `hostFramesBudget`   expert_frames_short (host),
//!                                                        expert_frames_kv (device)
//!   N      spare + N * row          (experts - N) * row  expert_frames_past_experts
//!
//! `fixed` holds the resident weights, the tables, the KV, the logits, and the scratch. The need
//! with every expert on the device counts the spare frames, because the runner allocates them at
//! every frame count. The KV plan reserves the frames that the flag fixes, so `auto` alone sizes
//! its device frames from the VRAM that the KV plan leaves. The runner checks its bytes against a
//! second reading of the live budget, so `auto` keeps one frame row of the plan line free for a
//! budget that falls between the two readings.
//!
//! Serve frames. `serve` takes the same flag, and no flag is `auto` there. A server boot has no
//! user to pass the flag, and `auto` gives every expert a device frame when they fit beside one
//! free frame row. The KV of every slot comes first, so each slot takes device frames. With
//! `--vram-slots` and no `--kv-vram`, the KV budget holds the slots at the base window, the
//! default when `--max-seq` is absent. The window then does not grow to the ceiling and take
//! the VRAM of the frames.
//!
//! Short device frames. Under `auto` the device frames take what the KV plan leaves, so a short
//! device budget refuses with `expert_frames_kv`, which names the KV and the flags that shrink it.
//!
//! Per-kind rules.
//!
//!   rule                          run               serve                     bench
//!   slots of the fused placement  1                 the structural slots      1
//!                                                   (at least fused_min_slots)
//!   default window fit            clamp, fit        clamp, fit                clamp, fit
//!   VRAM budget                   none              --kv-vram, --vram-slots   none
//!   residency sized in RAM        no                yes                       no
//!   whole-model split             falls through     the placement it selects  refuses
//!                                 to the placement
//!   no --expert-frames            all               auto                      all

const std = @import("std");

const limits = @import("../core/limits.zig");
const dtype = @import("../core/dtype.zig");
const kv_budget = @import("../core/kv_budget.zig");
const kv_index = @import("../core/kv_index.zig");
const expert_frames = @import("../core/expert_frames.zig");
const loader = @import("../io/gguf/loader.zig");
const kv_cost = @import("../runtime/kv_cost.zig");
const family = @import("family.zig");
const resolve = @import("resolve.zig");

const Kind = resolve.Kind;
const Input = resolve.Input;
const Window = resolve.Window;
const Refusal = resolve.Refusal;
const Result = resolve.Result;

// -- types ------------------------------------------------------------------

/// The values of a family entry that a placement reads.
const EntryValues = struct {
    /// The fewest slots of a fused serve plan.
    fused_min_slots: u32,
    /// The fused path of `run` honors `--prompt-cache`.
    prompt_cache: bool,
    /// `run` logs a placement line where each placement starts.
    run_logs_every_placement: bool,
    /// The fused runner can copy a session out of its slot: the swap and the prefix cache need it.
    fused_evicts: bool,
};

/// The sessions that a KV VRAM budget serves.
const Sessions = struct {
    n_logical: u32,
    /// The fused runner can copy a session out of its slot. Without it, each session needs a slot.
    evicts: bool,
};

/// The reservations the fused runners make for one model. The CLI measures each field with the
/// function the runner calls. A build without the fused ops states zero past the weight census.
pub const ModelNeeds = struct {
    n_layers: u32,
    /// `tensor_lookup.layerWeightBytes`. The first `n_layers` entries hold.
    layer_weights: [limits.max_layers]u64,
    /// `tensor_lookup.headWeightBytes`.
    head_weights: u64,
    /// The whole-model upload: `weightsVramBytes` of the fused runner.
    weights: u64 = 0,
    /// `scratchVramBytes` of the fused runner, per KV dtype.
    scratch: std.EnumArray(dtype.KvDtype, u64) = .initFill(0),
    /// One logits row: `logitsVramBytes(vocab_size, 1)` of the fused runner.
    logits_row: u64 = 0,
    /// The device bytes outside the expert frames: `residentVramBytes` of a fused runner with
    /// expert frames. Zero for every other runner.
    resident: u64 = 0,
    /// `frameNeeds` of a fused runner with expert frames. Null for every other runner, and then
    /// the boot runs no frame preflight.
    experts: ?expert_frames.FrameNeeds = null,

    pub fn layers(self: *const ModelNeeds) []const u64 {
        std.debug.assert(self.n_layers >= 1);
        std.debug.assert(self.n_layers <= limits.max_layers);

        return self.layer_weights[0..self.n_layers];
    }
};

/// What the device context states.
pub const DeviceCapacity = struct {
    /// The live VRAM budget, or the heap size on a driver without the budget extension.
    vram: u64,
    /// The driver, which picks the usable share of `vram`.
    driver: limits.Driver,
    buffer_limits: limits.BufferLimits,
    /// The free bytes of the heap of the host frame memory type, live or the heap size. Null when
    /// no device states it.
    host_heap: ?u64,
};

/// A default window that the device buffer limits cut, with the figures of its log line.
pub const Clamp = struct {
    n_slots: u32,
    base: u32,
    /// The KV region the base window needs, in the unit of `limit`.
    need: u64,
    limit: kv_index.Limit,
    window: u32,
};

/// A default window that the VRAM figure cuts.
pub const Cut = struct {
    n_slots: u32,
    base: u32,
    window: u32,
};

/// A budget whose slot count the slot ceiling cut: the bytes it strands.
pub const Stranded = struct {
    max_slots: u32,
    stranded: u64,
    x_bytes: u64,
};

/// A budget whose slot count the device buffer limits cut.
pub const DeviceSlots = struct {
    limit: kv_index.Limit,
    slots: u32,
    window: u32,
};

pub const PlacementKind = enum { fused, hybrid, cpu };

/// The whole-model fused placement.
pub const Fused = struct {
    caps: kv_budget.Caps,
    /// The cut of a default window to the buffer limits.
    clamp: ?Clamp = null,
    /// The window after the clamp. Run and bench log it when no cut follows.
    window: Window,
    cut: ?Cut = null,
    stranded: ?Stranded = null,
    device_slots: ?DeviceSlots = null,
    prefix: resolve.PrefixCache = .sized,
    plan: kv_budget.KvPlan,
    ram_plan: Result(kv_budget.RamPlan),
    /// The all-device split that `run` states for a llama model.
    report: ?kv_budget.LayerSplit = null,
    /// The expert frames of a runner with frame needs. `plan.vram.weights` holds their device
    /// bytes. Null for every other runner.
    frames: ?Frames = null,
    /// The frames of the same boot at the dense bound of a model with an indexer, for the trade
    /// line. Null when the window does not pass that bound.
    bound_frames: ?BoundFrames = null,
};

/// A window below the window of a boot at which its host frames fit their budget, with the
/// host-visible bytes that they need there.
pub const ShorterWindow = struct { window: u32, need: u64 };

/// The frame plan of a boot at the dense bound of its model, with the selection of a row past
/// that bound: the most positions of its picked groups, and the positions of one group.
pub const BoundFrames = struct {
    bound: u32,
    budget: u32,
    group: u32,
    frames: Frames,
};

/// The frame plan of a fused placement, with the figures of its log line.
pub const Frames = struct {
    plan: expert_frames.FramePlan,
    /// The bytes of one frame of every layer.
    row_bytes: u64,
};

/// The values of the frame preflight. Every field is a byte figure or a count, so a test runs
/// each case with no device.
pub const FramesInput = struct {
    kind: Kind,
    needs: expert_frames.FrameNeeds,
    flag: ?resolve.FramesFlag,
    /// The device bytes outside the frames and the spare frames: the resident weights, the frame
    /// tables, the KV, the logits, and the scratch.
    fixed: u64,
    /// The usable share of the VRAM figure: the plan line.
    usable: u64,
    /// The host-visible bytes that the host frames can take, and the bound that holds them.
    host: HostFramesBudget,
};

/// The bound that holds the host frame budget. The refusal of a short budget names it, because
/// each bound has its own remedy.
pub const HostFramesBound = enum {
    /// The usable share of the free RAM, less the RAM plan of the boot.
    ram,
    /// The usable share of the heap of the host frame memory type.
    heap,
    /// The cap of the driver entry.
    driver_cap,
    /// No bound is known: the RAM check is off, no heap is stated, and the driver has no cap.
    none,
};

/// The host frame budget of a boot (`hostFramesBudget`), with the figures of its bounds.
pub const HostFramesBudget = struct {
    bytes: u64,
    bound: HostFramesBound,
    /// The free RAM that the boot measured. Null when the RAM check is off.
    ram_free: ?u64,
    /// The host bytes of the RAM plan of the boot.
    ram_plan: u64,
    /// The lowest of the heap bound and the cap of the driver: the most budget that free RAM gives.
    other_bounds: u64,

    /// The bytes of RAM to free so that the host frames fit, or null when RAM does not hold the
    /// budget or the other bounds stay short of `need`.
    pub fn ramToFree(self: *const HostFramesBudget, need: u64) ?u64 {
        std.debug.assert(need > self.bytes);
        if (self.bound != .ram) return null;
        if (self.other_bounds < need) return null;

        // The smallest free RAM whose usable share holds the need beside the RAM plan.
        const target = need +| self.ram_plan;
        const groups = std.math.divCeil(u64, target, limits.ram_usable_num) catch unreachable;
        const free_need = groups *| limits.ram_usable_den;
        std.debug.assert(limits.ramUsable(free_need) >= target);
        return free_need -| self.ram_free.?;
    }
};

/// The hybrid placement: a split with layers on both tiers.
pub const Hybrid = struct {
    /// The window the split sizes.
    window: Window,
    ram_plan: Result(kv_budget.RamPlan),
    /// The split with its RAM plan, when the RAM plan accepts it.
    plan: ?kv_budget.LayerSplit,
};

pub const Placement = union(PlacementKind) {
    fused: Fused,
    hybrid: Hybrid,
    /// An auto split that holds no GPU layer, or a serve split that keeps no
    /// layer on the device.
    cpu: Result(resolve.HostPlacement),
};

/// The lines a `--gpu-layers` boot logs before its placement, and the split.
pub const LayerChoice = struct {
    /// Null is the auto pin.
    pin: ?u32,
    /// The structural slot count that the hybrid slot ceiling cut.
    slots_from: ?u32 = null,
    clamp: ?Clamp,
    window: Window,
    prefix_default: bool = false,
    /// The layer split, or null when the planner refused the pin.
    layer_split: ?kv_budget.LayerSplit = null,
    /// True when the auto split took every layer to the host because the model has folded
    /// weights and its layers do not all fit on the device.
    all_host: bool = false,
    /// The placement the split selects. Null when the split refused.
    selects: ?PlacementKind = null,
};

pub const DevicePlacement = struct {
    /// Null for a boot that names no split.
    layer_choice: ?LayerChoice = null,
    placement: Result(Placement),
};

/// The indexer of a card: its dense bound, its budget, and its group, with the KV bytes of one
/// position of one slot.
const SparseKv = struct { bound: u32, budget: u32, group: u32, kv_bytes_per_token: u64 };

const Budgeted = struct {
    plan: kv_budget.KvPlan,
    clamp: ?Clamp = null,
    stranded: ?Stranded = null,
    device_slots: ?DeviceSlots = null,
};

// -- api --------------------------------------------------------------------

/// The device placement of one boot. `window` is the window before any device fit.
pub fn choosePlacement(
    kind: Kind,
    input: Input,
    card: loader.ModelCard,
    kv_dtype: dtype.KvDtype,
    window: Window,
    resources: resolve.Resources,
) DevicePlacement {
    std.debug.assert(resources.model != null);
    std.debug.assert(resources.device != null);
    std.debug.assert(resources.model.?.n_layers == card.n_layers);

    return switch (kind) {
        .serve => servePlacement(input, card, kv_dtype, window, resources),
        .run, .bench => sessionPlacement(kind, input, card, kv_dtype, window, resources),
    };
}

/// The planner inputs of one fused runner: the figures `kvCaps` of the runner
/// returns for the same arguments.
pub fn caps(
    card: loader.ModelCard,
    m: ModelNeeds,
    vram: u64,
    driver: limits.Driver,
    ceiling: u32,
    model_default: ?u32,
    logit_rows: u32,
    kv_dtype: dtype.KvDtype,
) kv_budget.Caps {
    std.debug.assert(ceiling >= 1);
    std.debug.assert(ceiling <= card.context_length);

    const windows = kv_budget.defaultWindowsOf(
        kv_budget.costModel(card.kvShape(), kv_dtype),
        ceiling,
        model_default,
    );
    return .{
        .vram_free = vram,
        .driver = driver,
        .weights = m.weights,
        .logits = @as(u64, logit_rows) * m.logits_row,
        .scratch = m.scratch.get(kv_dtype),
        .model_ctx = ceiling,
        .serve_default = windows.serve,
        .default_ceil = windows.run,
    };
}

/// The placement line of `plan`: the split the auto planner takes at `c`. No runner reads it.
pub fn report(
    c: kv_budget.Caps,
    card: loader.ModelCard,
    m: ModelNeeds,
    kv_dtype: dtype.KvDtype,
    plan: kv_budget.KvPlan,
) kv_budget.LayerSplit {
    const kv: kv_budget.KvStructure = .{
        .n_slots = plan.n_slots,
        .window = plan.window,
        .costs = kv_cost.costVector(card, kv_dtype),
    };
    // The all-host split reserves no device bytes, so the auto planner cannot refuse.
    return kv_budget.planLayerSplit(
        c,
        m.layers(),
        m.head_weights,
        kv,
        .{ .ram_split = plan.ram, .residency = false },
        null,
    ) catch unreachable;
}

/// The window a fused or hybrid placement plans at, before any VRAM fit. A default window whose
/// region breaks a device limit shrinks to `kv_index.maxGranuleWindow`.
pub fn clampDefault(
    n_slots: u32,
    kv_row_elems: u32,
    kv_dtype: dtype.KvDtype,
    lim: limits.BufferLimits,
    base: u32,
    flag: ?u32,
) struct { window: u32, clamp: ?Clamp } {
    std.debug.assert(base >= 1);
    std.debug.assert(base <= limits.max_model_ctx);

    if (flag) |w| {
        std.debug.assert(base == w);

        return .{ .window = base, .clamp = null };
    }

    const deepest = kv_index.maxWindowForLimits(n_slots, kv_row_elems, kv_dtype, lim);
    if (base <= deepest) return .{ .window = base, .clamp = null };

    // This is `kv_index.maxGranuleWindow` without a second solve.
    const window: u32 = @intCast(limits.floorToGranule(deepest));
    if (window == 0) return .{ .window = base, .clamp = null };

    std.debug.assert(window < base);

    // Name the limit that binds the window. One layer stands for all, because every region has
    // one size.
    const at_base = kv_index.Layout.init(n_slots, base, kv_row_elems, 1, kv_dtype);
    const verdict = kv_index.fits(
        kv_index.Layout.init(n_slots, deepest + 1, kv_row_elems, 1, kv_dtype),
        lim,
    );
    std.debug.assert(verdict != .fits);
    std.debug.assert(verdict != .misaligned);
    const limit = kv_index.limitOf(verdict, lim);
    const need = switch (limit.unit) {
        .elements => at_base.regionElems(),
        .bytes => at_base.regionBytes(),
    };

    return .{
        .window = window,
        .clamp = .{
            .n_slots = n_slots,
            .base = base,
            .need = need,
            .limit = limit,
            .window = window,
        },
    };
}

/// The window a whole-model fused placement plans at: the widest window the VRAM figure holds for
/// `n_slots` slots.
pub fn fitDefault(
    c: kv_budget.Caps,
    cost: kv_budget.KvCostModel,
    n_slots: u32,
    base: u32,
    flag: ?u32,
) struct { window: u32, cut: ?Cut } {
    if (flag) |w| {
        std.debug.assert(base == w);

        return .{ .window = base, .cut = null };
    }

    const fit = kv_budget.fitWindow(c, cost, n_slots, base);
    std.debug.assert(fit <= base);
    if (fit == base) return .{ .window = base, .cut = null };

    return .{ .window = fit, .cut = .{ .n_slots = n_slots, .base = base, .window = fit } };
}

/// The frame plan of a runner with frame needs, or the refusal with its numbers. Each value of
/// `--expert-frames` maps to the byte budgets of `planFrames`.
pub fn framesPreflight(in: FramesInput) Result(Frames) {
    const x = &in.needs;
    const row = x.rowBytes();
    const spare = x.spareBytes();
    std.debug.assert(row > 0);
    std.debug.assert(x.experts >= 1);

    const budget = switch (in.flag orelse .all) {
        .all => blk: {
            const need_all = in.fixed +| spare +| x.experts * row;
            if (need_all > in.usable) {
                return .{ .refused = .{ .expert_frames_needed = .{
                    .kind = in.kind,
                    .need_all = need_all,
                    .usable = in.usable,
                } } };
            }
            break :blk expert_frames.planFrames(x.budgetInput(spare + x.experts * row, 0));
        },
        .auto => expert_frames.planFrames(
            x.budgetInput(in.usable -| in.fixed -| row, in.host.bytes),
        ),
        .count => |n| blk: {
            if (n > x.experts) {
                return .{ .refused = .{
                    .expert_frames_past_experts = .{ .n = n, .experts = x.experts },
                } };
            }
            // A count fixes the device frames, not the host bytes: the host frames still take
            // the host budget, because a failed host-visible allocation can remove the device.
            const host_need = (x.experts - n) * row;
            break :blk expert_frames.planFrames(
                x.budgetInput(spare + n * row, @min(host_need, in.host.bytes)),
            );
        },
    };
    const plan = switch (budget) {
        .plan => |p| p,
        .device_short, .host_short => return .{
            .refused = .{ .expert_frames_short = .{ .budget = budget, .host = in.host } },
        },
    };

    std.debug.assert(plan.unframed == 0);
    std.debug.assert(plan.dev + plan.host == x.experts);
    switch (in.flag orelse .all) {
        .all => std.debug.assert(plan.dev == x.experts),
        .auto => std.debug.assert(in.fixed + plan.device_bytes + row <= in.usable),
        .count => |n| std.debug.assert(plan.dev == n),
    }
    return .{ .ok = .{ .plan = plan, .row_bytes = row } };
}

/// The host-visible bytes that the host frames of a boot can take: the lowest of the usable RAM
/// less the RAM plan, the cap of the driver entry, and the usable share of the host frame heap.
/// An unknown free RAM or heap drops its bound, as the RAM check is off then.
pub fn hostFramesBudget(
    driver: limits.Driver,
    ram_free: ?u64,
    ram_plan_bytes: u64,
    host_heap: ?u64,
) HostFramesBudget {
    // The heap bound holds before any allocation, so no path learns the heap from a failure.
    const unknown = std.math.maxInt(u64);
    const ram = if (ram_free) |free| limits.ramUsable(free) -| ram_plan_bytes else unknown;
    // The host frame heap is host memory, so it takes the share rule of the free RAM.
    const heap = if (host_heap) |bytes| limits.ramUsable(bytes) else unknown;
    const cap = limits.host_frames_max.get(driver);
    const budget = @min(ram, cap, heap);

    // A tie names a bound that free RAM cannot raise, so the advice of the RAM bound stays true.
    const bound: HostFramesBound = if (budget == unknown)
        .none
    else if (budget == cap)
        .driver_cap
    else if (budget == heap)
        .heap
    else
        .ram;
    std.debug.assert(budget <= cap);
    if (host_heap) |bytes| std.debug.assert(budget <= bytes);
    if (bound == .ram) std.debug.assert(ram_free != null);
    return .{
        .bytes = budget,
        .bound = bound,
        .ram_free = ram_free,
        .ram_plan = ram_plan_bytes,
        .other_bounds = @min(cap, heap),
    };
}

/// The slots a hybrid placement can hold.
pub fn hybridSlots(structural: u32, pinned: bool) error{HybridSlotsPinned}!u32 {
    std.debug.assert(structural >= 1);

    if (structural <= limits.max_batch) return structural;
    if (pinned) return error.HybridSlotsPinned;

    return limits.max_batch;
}

/// The placement a serve split selects. A split with no host layer is the whole-model placement
/// again. A split with no GPU layer is the all-host placement. A zero count reaches here from the
/// bench only, and the bench refuses the result.
pub fn placementKindFor(gpu_layers: ?kv_budget.GpuLayers, split: u32, n_layers: u32) PlacementKind {
    std.debug.assert(n_layers >= 1);
    std.debug.assert(split <= n_layers);

    const flag = gpu_layers orelse return .fused;
    switch (flag) {
        .count => |n| {
            std.debug.assert(n <= n_layers);
            // The planner honors a pinned count exactly, or refuses it.
            std.debug.assert(split == n_layers - n);
        },
        .auto => {},
    }

    if (split == n_layers) return .cpu;
    if (split == 0) return .fused;

    return .hybrid;
}

// -- helpers ----------------------------------------------------------------

/// The serve placements: a split when `--gpu-layers` names one, else the fused placement.
fn servePlacement(
    input: Input,
    card: loader.ModelCard,
    kv_dtype: dtype.KvDtype,
    window: Window,
    resources: resolve.Resources,
) DevicePlacement {
    const shape = input.serve;
    const flag = input.engine.gpu_layers orelse return .{
        .placement = fusedOk(serveFused(input, card, kv_dtype, window, resources)),
    };
    // A zero count takes the host placement before the boot opens a device.
    std.debug.assert(!flag.isZeroCount());

    // Refuse a pin past the model.
    const m = resources.model.?;
    const d = resources.device.?;
    const n_layers: u32 = card.n_layers;
    const pin = flag.pin();
    if (pin) |n| {
        if (n > n_layers) {
            return .{
                .placement = .{
                    .refused = .{ .gpu_layers_past_model = .{ .n = n, .n_layers = n_layers } },
                },
            };
        }
    }

    // Plan the slots and the window the split sizes.
    const slots = hybridSlots(shape.structural_slots, shape.slots_req != null) catch
        return .{ .placement = .{ .refused = .{ .hybrid_slots = shape.structural_slots } } };
    const c = caps(
        card,
        m,
        d.vram,
        d.driver,
        window.ceiling,
        window.model_default,
        slots,
        kv_dtype,
    );
    const kv_shape = card.kvShape();
    const cost = kv_budget.costModel(kv_shape, kv_dtype);
    const clamped = clampDefault(
        slots,
        kv_shape.kv_row_elems,
        kv_dtype,
        d.buffer_limits,
        window.base,
        window.flag,
    );
    // One KV plan runs the Y split, and the placement carries its host vector.
    var plan = planShape(c, cost, .{
        .slots = slots,
        .batch = shape.batch,
        .window = clamped.window,
        .y_bytes = shape.kv_ram_bytes,
        .n_logical = shape.max_sessions,
    });
    const prefix_default = withPrefixDefault(&plan, shape.kv_ram_bytes);
    std.debug.assert(plan.n_slots == slots);
    std.debug.assert(plan.window == clamped.window);

    // Record the lines before the split.
    var layer_choice: LayerChoice = .{
        .pin = pin,
        .slots_from = if (slots < shape.structural_slots) shape.structural_slots else null,
        .clamp = clamped.clamp,
        .window = window,
        .prefix_default = prefix_default,
    };
    layer_choice.window.base = clamped.window;
    layer_choice.window.device_clamped = clamped.clamp != null;

    // Size the split. A residency pool moves blobs through both swap stages, so it sizes both.
    const kv: kv_budget.KvStructure = .{
        .n_slots = slots,
        .window = clamped.window,
        .costs = kv_cost.costVector(card, kv_dtype),
    };
    const host: kv_budget.HostRequest = .{ .ram_split = plan.ram, .residency = true };
    // Only a pinned count is refused: the auto rule leaves every layer on the host instead.
    const head = m.head_weights;
    const budget_split = kv_budget.planLayerSplit(c, m.layers(), head, kv, host, pin) catch |err|
        return .{
            .layer_choice = layer_choice,
            .placement = .{ .refused = switch (err) {
                error.WeightsVramBudgetTooSmall => layerSplitRefusal(.serve, c, m, kv, pin.?),
                error.NoKvLayerInRange => .{ .layer_split_no_kv = pin.? },
            } },
        };
    const split = allHostSplit(&card, pin, c, m, kv, host, budget_split);
    layer_choice.all_host = split.host_layers != budget_split.host_layers;
    layer_choice.layer_split = split;

    // Build the placement that the split selects.
    const selects = placementKindFor(flag, split.host_layers, n_layers);
    layer_choice.selects = selects;
    return .{ .layer_choice = layer_choice, .placement = switch (selects) {
        .fused => fusedOk(serveFused(input, card, kv_dtype, layer_choice.window, resources)),
        .cpu => .{
            .ok = .{
                .cpu = resolve.hostPlacement(.serve, input, card, kv_dtype, window, resources),
            },
        },
        .hybrid => blk: {
            std.debug.assert(split.host_layers > 0);
            std.debug.assert(split.host_layers < n_layers);
            if (rotationSplitRefusal(.serve, &card, split.host_layers)) |refusal| {
                break :blk .{ .refused = refusal };
            }

            const q = ramPlanOf(
                kv,
                split.host_layers,
                host,
                shape.max_sessions,
                shape.kv_ram_bytes != null,
                resources.ram_free,
            );
            break :blk .{
                .ok = .{
                    .hybrid = .{
                        .window = layer_choice.window,
                        .ram_plan = q,
                        .plan = withRamPlanOf(split, q),
                    },
                },
            };
        },
    } };
}

/// The whole-model serve placement. A budget flag sets a device budget. Otherwise every session
/// holds a slot at the base window, fitted as the header says.
fn serveFused(
    input: Input,
    card: loader.ModelCard,
    kv_dtype: dtype.KvDtype,
    window: Window,
    resources: resolve.Resources,
) Result(Fused) {
    const shape = input.serve;
    const m = resources.model.?;
    const d = resources.device.?;
    const entry = entryValues(&card);
    const min_slots = entry.fused_min_slots;
    const kv_shape = card.kvShape();
    const cost = kv_budget.costModel(kv_shape, kv_dtype);
    // The flag checks fixed every count at one or more, so a floor of one keeps each count.
    std.debug.assert(shape.batch >= 1);
    std.debug.assert(shape.structural_slots >= 1);
    if (shape.slots_req) |s| std.debug.assert(s >= 1);
    const kv_row_elems = kv_shape.kv_row_elems;
    const frames_flag = serveFramesFlag(input.expert_frames, m);
    var out: Fused = undefined;
    if (shape.slots_req != null or shape.kv_vram_bytes != null or shape.kv_vram_rest) {
        // Plan a VRAM budget. `--kv-vram` states X, and X sets the slot count. `--vram-slots`
        // pins the count, and the VRAM left after the other reservations sets the window. Under
        // `auto` frames the base window caps that budget, and the device frames take the rest.
        const req_batch: u32 = @max(min_slots, @as(u32, shape.batch));
        const c = fusedCaps(card, m, d, window, req_batch + 1, kv_dtype, frames_flag);
        const slots: ?u32 = if (shape.slots_req) |s| @max(min_slots, @as(u32, s)) else null;

        const budgeted = switch (planBudgetOnDevice(c, cost, .{
            .x_bytes = shape.kv_vram_bytes orelse
                derivedServeX(c, cost, slots, shape.kv_vram_rest, frames_flag, window),
            .y_bytes = shape.kv_ram_bytes,
            .window = input.engine.max_seq,
            .slots = slots,
            .batch = req_batch,
        }, .{
            .n_logical = shape.max_sessions,
            .evicts = entry.fused_evicts,
        }, kv_row_elems, kv_dtype, d.buffer_limits)) {
            .ok => |b| b,
            .refused => |r| return .{ .refused = r },
        };

        out = .{
            .caps = c,
            .clamp = budgeted.clamp,
            .window = window,
            .stranded = budgeted.stranded,
            .device_slots = budgeted.device_slots,
            .plan = budgeted.plan,
            .ram_plan = undefined,
        };
    } else {
        // Plan one slot per session at the base window.
        const n_slots: u32 = @max(min_slots, @as(u32, shape.structural_slots));

        const c = fusedCaps(card, m, d, window, n_slots, kv_dtype, frames_flag);
        const clamped = clampDefault(
            n_slots,
            kv_row_elems,
            kv_dtype,
            d.buffer_limits,
            window.base,
            window.flag,
        );
        const fitted = fitDefault(c, cost, n_slots, clamped.window, window.flag);
        out = .{
            .caps = c,
            .clamp = clamped.clamp,
            .window = window,
            .cut = fitted.cut,
            .plan = planShape(c, cost, .{
                .slots = n_slots,
                .batch = shape.batch,
                .window = fitted.window,
                .y_bytes = shape.kv_ram_bytes,
                .n_logical = shape.max_sessions,
            }),
            .ram_plan = undefined,
        };
    }

    // A runner that cannot evict holds every session in a slot, and it keeps no prefix cache.
    if (!entry.fused_evicts) {
        if (out.plan.n_slots < shape.max_sessions) {
            return .{ .refused = .{ .slots_no_swap = .{
                .slots = out.plan.n_slots,
                .sessions = shape.max_sessions,
                .kv_vram = shape.slots_req == null,
            } } };
        }
        out.plan.ram.prefix = 0;
        out.prefix = .off;
    } else {
        out.prefix = prefixOf(&out.plan, shape.kv_ram_bytes);
    }

    // Plan the RAM that the VRAM plan needs.
    const kv: kv_budget.KvStructure = .{
        .n_slots = out.plan.n_slots,
        .window = out.plan.window,
        .costs = kv_cost.costVector(card, kv_dtype),
    };
    out.ram_plan = ramPlanOf(
        kv,
        0,
        .{ .ram_split = out.plan.ram, .residency = true },
        shape.max_sessions,
        shape.kv_ram_bytes != null,
        resources.ram_free,
    );
    if (m.experts != null) {
        const sparse = sparseKv(card, cost);
        if (withFrames(&out, .serve, frames_flag, m, d, resources.ram_free, sparse)) |r| {
            return .{ .refused = r };
        }
    }
    return .{ .ok = out };
}

/// The `run` and `bench-model` placements: one stream. A split sizes one slot at the window the
/// device limits leave.
fn sessionPlacement(
    kind: Kind,
    input: Input,
    card: loader.ModelCard,
    kv_dtype: dtype.KvDtype,
    window: Window,
    resources: resolve.Resources,
) DevicePlacement {
    std.debug.assert(kind != .serve);

    const flag = input.engine.gpu_layers orelse return .{
        .placement = fusedOk(sessionFused(kind, input, card, kv_dtype, window, resources)),
    };
    // A zero count of `run` takes the host placement. The bench sizes it, and the whole-model
    // refusal stops it.
    if (kind == .run) std.debug.assert(!flag.isZeroCount());

    // Refuse a pin past the model.
    const m = resources.model.?;
    const d = resources.device.?;
    const n_layers: u32 = card.n_layers;
    const pin = flag.pin();
    if (pin) |n| {
        if (n > n_layers) {
            return .{
                .placement = .{
                    .refused = .{ .gpu_layers_past_model = .{ .n = n, .n_layers = n_layers } },
                },
            };
        }
    }

    // Size the split at the window the device limits leave.
    const c = caps(
        card,
        m,
        d.vram,
        d.driver,
        window.ceiling,
        window.model_default,
        1,
        kv_dtype,
    );
    const clamped = clampSession(window, card, kv_dtype, d.buffer_limits);
    const kv: kv_budget.KvStructure = .{
        .n_slots = 1,
        .window = clamped.window.base,
        .costs = kv_cost.costVector(card, kv_dtype),
    };
    // One stream holds no residency pool, so the stages hold zero bytes.
    const host: kv_budget.HostRequest = .{
        .ram_split = .{ .blobs = 0, .prefix = 0 },
        .residency = false,
    };
    var layer_choice: LayerChoice = .{
        .pin = pin,
        .clamp = clamped.clamp,
        .window = clamped.window,
    };
    // Only a pinned count is refused: the auto rule leaves every layer on the host instead.
    const head = m.head_weights;
    const budget_split = kv_budget.planLayerSplit(c, m.layers(), head, kv, host, pin) catch |err|
        return .{
            .layer_choice = layer_choice,
            .placement = .{ .refused = switch (err) {
                error.WeightsVramBudgetTooSmall => layerSplitRefusal(kind, c, m, kv, pin.?),
                error.NoKvLayerInRange => .{ .layer_split_no_kv = pin.? },
            } },
        };
    // A bench measures the split that the budget gives, so it keeps that split and refuses it
    // below when the model has folded weights.
    const split = if (kind == .bench)
        budget_split
    else
        allHostSplit(&card, pin, c, m, kv, host, budget_split);
    layer_choice.all_host = split.host_layers != budget_split.host_layers;
    layer_choice.layer_split = split;

    // Select the placement.
    if (kind == .bench) {
        // A whole-model split is a runner that the bench measures without the flag.
        const selected = placementKindFor(flag, split.host_layers, n_layers);
        if (selected != .hybrid) {
            return .{
                .layer_choice = layer_choice,
                .placement = .{ .refused = .{ .whole_model_split = pin } },
            };
        }

        layer_choice.selects = selected;
    } else {
        layer_choice.selects = placementKindFor(flag, split.host_layers, n_layers);
        switch (layer_choice.selects.?) {
            // The host placement runs at the base window. Only the device clamps it. A CPU
            // runner that drafts also holds the block KV.
            .cpu => return .{
                .layer_choice = layer_choice,
                .placement = .{
                    .ok = .{
                        .cpu = resolve.hostPlacement(
                            .run,
                            input,
                            card,
                            kv_dtype,
                            resolve.hostWindow(.run, input, card, kv_dtype, window),
                            resources,
                        ),
                    },
                },
            },
            // The clamped window clamps again to itself.
            .fused => return .{
                .layer_choice = layer_choice,
                .placement = fusedOk(sessionFused(
                    kind,
                    input,
                    card,
                    kv_dtype,
                    clamped.window,
                    resources,
                )),
            },
            .hybrid => {},
        }
    }

    if (rotationSplitRefusal(kind, &card, split.host_layers)) |refusal| {
        return .{ .layer_choice = layer_choice, .placement = .{ .refused = refusal } };
    }

    // Plan the RAM of the hybrid.
    const q = ramPlanOf(kv, split.host_layers, host, 1, false, resources.ram_free);
    const plan = withRamPlanOf(split, q);
    if (plan) |p| {
        std.debug.assert(p.host_layers >= 1);
        std.debug.assert(p.host_layers < n_layers);
    }

    return .{
        .layer_choice = layer_choice,
        .placement = .{
            .ok = .{ .hybrid = .{ .window = clamped.window, .ram_plan = q, .plan = plan } },
        },
    };
}

/// The whole-model placement of one stream, fitted as the header says.
fn sessionFused(
    kind: Kind,
    input: Input,
    card: loader.ModelCard,
    kv_dtype: dtype.KvDtype,
    window: Window,
    resources: resolve.Resources,
) Result(Fused) {
    const m = resources.model.?;
    const d = resources.device.?;
    const c = fusedCaps(card, m, d, window, 1, kv_dtype, input.expert_frames);
    const cost = kv_budget.costModel(card.kvShape(), kv_dtype);
    const clamped = clampSession(window, card, kv_dtype, d.buffer_limits);
    std.debug.assert(kv_budget.windowCeil(c) == window.ceiling);
    const fitted = fitDefault(c, cost, 1, clamped.window.base, clamped.window.flag);
    std.debug.assert(fitted.window <= clamped.window.base);
    // The batch of one states the one slot, and the plan sizes no RAM.
    const entry = entryValues(&card);
    const plan = planShape(c, cost, .{ .window = fitted.window, .batch = 1 });
    std.debug.assert(plan.n_slots == 1);
    std.debug.assert(plan.ram.blobs == 0);
    std.debug.assert(plan.ram.prefix == 0);
    // The run RAM plan of a family that honors the prompt cache sizes its snapshots and stages.
    const cache = kind == .run and entry.prompt_cache and input.prompt_cache;
    const ram_split: kv_budget.KvPlan.Ram = .{
        .blobs = 0,
        .prefix = if (cache) limits.prompt_cache_ram_default else 0,
    };

    const kv: kv_budget.KvStructure = .{
        .n_slots = plan.n_slots,
        .window = plan.window,
        .costs = kv_cost.costVector(card, kv_dtype),
    };

    // Assemble the placement.
    var out: Fused = .{
        .caps = c,
        .clamp = clamped.clamp,
        .window = clamped.window,
        .cut = fitted.cut,
        .plan = plan,
        .ram_plan = ramPlanOf(
            kv,
            0,
            .{ .ram_split = ram_split, .residency = cache },
            1,
            false,
            resources.ram_free,
        ),
        .report = if (kind == .run and entry.run_logs_every_placement) report(
            c,
            card,
            m,
            kv_dtype,
            plan,
        ) else null,
    };
    if (m.experts != null) {
        const sparse = sparseKv(card, cost);
        if (withFrames(&out, kind, input.expert_frames, m, d, resources.ram_free, sparse)) |r| {
            return .{ .refused = r };
        }
    }
    return .{ .ok = out };
}

/// The caps of a whole-model fused placement. A runner with frame needs reserves the weights of
/// `framesWeights` in place of every expert.
fn fusedCaps(
    card: loader.ModelCard,
    m: ModelNeeds,
    d: DeviceCapacity,
    window: Window,
    logit_rows: u32,
    kv_dtype: dtype.KvDtype,
    flag: ?resolve.FramesFlag,
) kv_budget.Caps {
    var c = caps(
        card,
        m,
        d.vram,
        d.driver,
        window.ceiling,
        window.model_default,
        logit_rows,
        kv_dtype,
    );
    if (m.experts) |x| {
        c.weights = framesWeights(m, x, flag, d.buffer_limits.offset_alignment);
    }
    return c;
}

/// Plan the expert frames of `out` beside its KV plan, or return the refusal. The plan replaces
/// the weights of the KV plan with the resident weights, the tables, and the frames. With a
/// window past the dense bound of `sparse`, a second plan states the frames at that bound.
fn withFrames(
    out: *Fused,
    kind: Kind,
    flag: ?resolve.FramesFlag,
    m: ModelNeeds,
    d: DeviceCapacity,
    ram_free: ?u64,
    sparse: ?SparseKv,
) ?Refusal {
    const x = m.experts.?;
    const tables = x.tableBytes(d.buffer_limits.offset_alignment);
    const vram = out.plan.vram;
    std.debug.assert(vram.weights == framesWeights(m, x, flag, d.buffer_limits.offset_alignment));
    const ram_plan = switch (out.ram_plan) {
        .ok => |q| q.ram.hostBytes(),
        // The RAM refusal of the placement stops the boot after the placement lines.
        .refused => return null,
    };
    const input: FramesInput = .{
        .kind = kind,
        .needs = x,
        .flag = flag,
        .fixed = m.resident +| tables +| vram.kv +| vram.logits +| vram.scratch,
        .usable = limits.vramUsable(d.driver, d.vram),
        .host = hostFramesBudget(d.driver, ram_free, ram_plan, d.host_heap),
    };
    const frames = switch (framesPreflight(input)) {
        .ok => |f| f,
        .refused => |r| return kvShortRefusal(kind, r, out.plan) orelse
            withShorterWindow(r, input, out.plan, sparse),
    };

    out.frames = frames;
    if (sparse) |sp| {
        out.bound_frames = boundFrames(input, out.plan, sp);
    }
    out.plan.vram.weights = m.resident + tables + frames.plan.device_bytes;
    out.caps.weights = out.plan.vram.weights;
    return null;
}

fn sparseKv(card: loader.ModelCard, cost: kv_budget.KvCostModel) ?SparseKv {
    const q = card.qwen4 orelse return null;
    return .{
        .bound = q.indexer.budget + q.indexer.tail(),
        .budget = q.indexer.budget,
        .group = q.indexer.group,
        .kv_bytes_per_token = cost.kv_bytes_per_token,
    };
}

/// The preflight input of the boot of `input` with the window of `plan` cut to `window`. The
/// shorter window frees KV bytes alone.
fn inputAt(input: FramesInput, plan: kv_budget.KvPlan, sparse: SparseKv, window: u32) FramesInput {
    std.debug.assert(window <= plan.window);
    const freed = @as(u64, plan.n_slots) * (plan.window - window) * sparse.kv_bytes_per_token;
    std.debug.assert(freed <= plan.vram.kv);
    var out = input;
    out.fixed -= freed;
    return out;
}

/// The frame plan of the boot of `input` with the window of `plan` cut to the dense bound, or
/// null when the window does not pass the bound. A plan at the window holds at the bound too.
fn boundFrames(input: FramesInput, plan: kv_budget.KvPlan, sparse: SparseKv) ?BoundFrames {
    if (plan.window <= sparse.bound) return null;

    return switch (framesPreflight(inputAt(input, plan, sparse, sparse.bound))) {
        .ok => |f| .{
            .bound = sparse.bound,
            .budget = sparse.budget,
            .group = sparse.group,
            .frames = f,
        },
        // A lower fixed figure keeps every budget of the plan above, so no boot reaches here.
        .refused => null,
    };
}

/// The refusal `r` of the boot of `input`, with the longest shorter window at which its host
/// frames fit. Only a short host budget of a window past the dense bound gets one: a shorter
/// window leaves more device frames, so fewer frames need host-visible memory.
fn withShorterWindow(
    r: Refusal,
    input: FramesInput,
    plan: kv_budget.KvPlan,
    sparse: ?SparseKv,
) Refusal {
    const sp = sparse orelse return r;
    if (plan.window <= sp.bound) return r;

    var out = r;
    switch (out) {
        .expert_frames_short => |*short| {
            if (short.budget != .host_short) return r;

            // The frames fit at `lo` and not at `hi`. A longer window never fits where a
            // shorter one does not, so the halving ends at the longest window that fits.
            var lo = sp.bound;
            var hi = plan.window;
            var need: u64 = switch (framesPreflight(inputAt(input, plan, sp, lo))) {
                .ok => |f| f.plan.host_bytes,
                .refused => return r,
            };
            // At most 18 steps: a window is at most `limits.max_model_ctx`.
            while (hi - lo > 1) {
                const mid = lo + (hi - lo) / 2;
                switch (framesPreflight(inputAt(input, plan, sp, mid))) {
                    .ok => |f| {
                        lo = mid;
                        need = f.plan.host_bytes;
                    },
                    .refused => hi = mid,
                }
            }

            short.shorter = .{ .window = lo, .need = need };
            return out;
        },
        else => return r,
    }
}

/// The `--expert-frames` value of a serve boot: `auto` when the flag is absent and the runner
/// states frame needs.
fn serveFramesFlag(flag: ?resolve.FramesFlag, m: ModelNeeds) ?resolve.FramesFlag {
    if (m.experts == null) return flag;
    return flag orelse .auto;
}

/// The KV budget of a serve boot with no `--kv-vram` byte count. Under `auto` the device frames
/// take what the KV leaves, so pinned slots take the bytes of the base window and not the ceiling.
fn derivedServeX(
    c: kv_budget.Caps,
    cost: kv_budget.KvCostModel,
    slots: ?u32,
    kv_vram_rest: bool,
    flag: ?resolve.FramesFlag,
    window: Window,
) u64 {
    std.debug.assert(window.base >= 1);
    std.debug.assert(window.base <= window.ceiling);
    const rest = kv_budget.derivedX(c);
    const n = slots orelse return rest;
    const frames = flag orelse return rest;
    if (frames != .auto or kv_vram_rest) return rest;

    std.debug.assert(n >= 1);
    const per_slot = @as(u64, window.base) * cost.kv_bytes_per_token +
        cost.fixed_state_bytes_per_slot;
    return @min(rest, @as(u64, n) * per_slot);
}

/// The form of a short device budget that names its bound: the KV of the slots took the VRAM
/// that the spare frames need. Only `auto` sizes the device frames from the VRAM, so only it
/// reaches here. Null keeps the refusal as it is.
fn kvShortRefusal(kind: Kind, r: Refusal, plan: kv_budget.KvPlan) ?Refusal {
    const budget = switch (r) {
        .expert_frames_short => |b| b.budget,
        else => return null,
    };
    const short = switch (budget) {
        .device_short => |s| s,
        .plan, .host_short => return null,
    };
    std.debug.assert(short.need > short.budget);
    return .{ .expert_frames_kv = .{
        .kind = kind,
        .n_slots = plan.n_slots,
        .window = plan.window,
        .kv = plan.vram.kv,
        .short = short,
    } };
}

/// The weights that the KV plan of a runner with frame needs reserves: the resident weights, the
/// tables, the spare frames, and the device frames that the flag fixes. `auto` sizes the device
/// frames from the VRAM that the KV plan leaves, so the KV plan reserves none for it.
fn framesWeights(
    m: ModelNeeds,
    x: expert_frames.FrameNeeds,
    flag: ?resolve.FramesFlag,
    offset_alignment: u64,
) u64 {
    const dev: u64 = switch (flag orelse .all) {
        .auto => 0,
        .all => x.experts,
        .count => |n| @min(n, x.experts),
    };
    return m.resident +| x.tableBytes(offset_alignment) +| x.spareBytes() +| dev * x.rowBytes();
}

/// `clampDefault` for one stream. The result records the cut, and a second call cuts nothing.
fn clampSession(
    w: Window,
    card: loader.ModelCard,
    kv_dtype: dtype.KvDtype,
    lim: limits.BufferLimits,
) struct { window: Window, clamp: ?Clamp } {
    const clamped = clampDefault(1, card.kvShape().kv_row_elems, kv_dtype, lim, w.base, w.flag);
    std.debug.assert(clamped.window <= w.base);
    if (clamped.window == w.base) return .{ .window = w, .clamp = null };

    std.debug.assert(w.flag == null);
    var out = w;
    out.base = clamped.window;
    out.device_clamped = true;
    return .{ .window = out, .clamp = clamped.clamp };
}

/// A plan that derives no slot count from a budget. The window lies under the ceiling, so the
/// planner never refuses.
fn planShape(
    c: kv_budget.Caps,
    cost: kv_budget.KvCostModel,
    req: kv_budget.Request,
) kv_budget.KvPlan {
    std.debug.assert(req.x_bytes == null);
    std.debug.assert(req.window.? <= kv_budget.windowCeil(c));

    return kv_budget.kvPlan(c, cost, req) catch unreachable;
}

/// Zero-config serve keeps the prefix cache. With no `--kv-ram`, the prefix budget takes the serve
/// default, and the RAM plan holds the full blob need beside it or refuses.
fn withPrefixDefault(plan: *kv_budget.KvPlan, kv_ram_bytes: ?u64) bool {
    if (kv_ram_bytes != null) return false;
    plan.ram.prefix = limits.serve_prefix_ram_default;
    return true;
}

fn prefixOf(plan: *kv_budget.KvPlan, kv_ram_bytes: ?u64) resolve.PrefixCache {
    return if (withPrefixDefault(plan, kv_ram_bytes)) .default else .sized;
}

/// Turn a KV VRAM byte budget into `n_slots x window`, or a refusal with the numbers.
fn planBudget(
    caps_in: kv_budget.Caps,
    cost: kv_budget.KvCostModel,
    req: kv_budget.Request,
    sessions: Sessions,
    clamp: ?Clamp,
) Result(Budgeted) {
    const n_logical = sessions.n_logical;
    std.debug.assert(req.x_bytes != null);
    std.debug.assert(n_logical >= 1);
    std.debug.assert(req.n_logical == null);

    var r = req;
    r.n_logical = n_logical;
    // Cap the slots at the session count, because a slot no session can occupy is dead VRAM.
    // `req.batch` can carry the llama spare-stream floor, so the max keeps that floor legal.
    var c = caps_in;
    c.max_vram_slots = @min(caps_in.max_vram_slots, @max(req.batch, n_logical));
    // A decode row owns a slot, so the width ceiling never exceeds the slot ceiling.
    c.max_batch = @min(c.max_batch, c.max_vram_slots);

    // Plan, or refuse with the numbers.
    const plan = kv_budget.kvPlan(c, cost, r) catch |err| switch (err) {
        error.WindowExceedsCeiling => return .{
            .refused = .{
                .kv_vram_ceiling = .{ .window = r.window.?, .ceiling = kv_budget.windowCeil(c) },
            },
        },
        error.KvVramBudgetTooSmall => {
            // The window resolved before the refusal, so the RAM plan resolves the same one.
            const q = kv_budget.slotSize(c, cost, r) catch unreachable;
            // A runner that cannot evict boots only with a slot for each session.
            const rows: u32 = @max(r.batch, r.slots orelse 0);
            return .{ .refused = .{ .kv_vram_small = .{
                .x_bytes = r.x_bytes.?,
                .rows = if (sessions.evicts) rows else @max(rows, n_logical),
                .evicts = sessions.evicts,
                .per_slot = q.per_slot_bytes,
                .window = q.window,
                .clamp = clamp,
            } } };
        },
    };

    // Cap and signal: the ceiling cut the slot count, so the remainder holds nothing.
    var out: Budgeted = .{ .plan = plan, .clamp = clamp };
    if (plan.slots_clamped) {
        out.stranded = .{
            .max_slots = c.max_vram_slots,
            .stranded = r.x_bytes.? - plan.vram.kv,
            .x_bytes = r.x_bytes.?,
        };
    }

    return .{ .ok = out };
}

/// Plan a VRAM budget inside the device buffer limits.
fn planBudgetOnDevice(
    caps_in: kv_budget.Caps,
    cost: kv_budget.KvCostModel,
    req: kv_budget.Request,
    sessions: Sessions,
    kv_row_elems: u32,
    kv_dtype: dtype.KvDtype,
    lim: limits.BufferLimits,
) Result(Budgeted) {
    // Pinned slots: the budget holds the window, so the clamp runs on the plan.
    if (req.slots != null) {
        const first = switch (planBudget(caps_in, cost, req, sessions, null)) {
            .ok => |b| b,
            .refused => |r| return .{ .refused = r },
        };

        std.debug.assert(first.stranded == null);
        if (req.window != null) return .{ .ok = first };

        const clamped = clampDefault(
            first.plan.n_slots,
            kv_row_elems,
            kv_dtype,
            lim,
            first.plan.window,
            null,
        );
        if (clamped.window == first.plan.window) return .{ .ok = first };

        std.debug.assert(clamped.window < first.plan.window);
        var pinned = req;
        pinned.window = clamped.window;
        const second = switch (planBudget(caps_in, cost, pinned, sessions, clamped.clamp)) {
            .ok => |b| b,
            .refused => |r| return .{ .refused = r },
        };

        std.debug.assert(second.plan.window == clamped.window);
        std.debug.assert(second.plan.n_slots == first.plan.n_slots);
        return .{ .ok = second };
    }

    // Unpinned slots: fix the window first, then let the limits cap the slot count.
    var c = caps_in;
    var clamp: ?Clamp = null;
    if (req.window == null) {
        const clamped = clampDefault(1, kv_row_elems, kv_dtype, lim, c.serve_default, null);
        c.serve_default = clamped.window;
        clamp = clamped.clamp;
    }

    std.debug.assert(c.serve_default <= c.default_ceil);
    const window = @min(req.window orelse c.serve_default, kv_budget.windowCeil(c));
    const device_slots = kv_index.maxSlotsForLimits(window, kv_row_elems, kv_dtype, lim);
    // Fewer slots than decode rows leaves a row with no slot, so the runner refuses the shape.
    if (device_slots < req.batch) return planBudget(c, cost, req, sessions, clamp);

    c.max_vram_slots = @min(c.max_vram_slots, device_slots);
    var out = switch (planBudget(c, cost, req, sessions, clamp)) {
        .ok => |b| b,
        .refused => |r| return .{ .refused = r },
    };

    std.debug.assert(out.plan.window == window);
    std.debug.assert(out.plan.n_slots <= device_slots);
    if (out.plan.slots_clamped and out.plan.n_slots == device_slots) {
        out.device_slots = deviceSlotsOf(window, device_slots, kv_row_elems, kv_dtype, lim);
    }

    return .{ .ok = out };
}

/// The device limit that caps a budget at `slots` slots of `window` positions.
fn deviceSlotsOf(
    window: u32,
    slots: u32,
    kv_row_elems: u32,
    kv_dtype: dtype.KvDtype,
    lim: limits.BufferLimits,
) DeviceSlots {
    std.debug.assert(slots >= 1);

    // Scale the region of one slot, because a layout of `slots + 1` slots can pass the ceiling.
    const one_slot = kv_index.Layout.init(1, window, kv_row_elems, 1, kv_dtype);
    const next: u64 = @as(u64, slots) + 1;
    const verdict = limits.bufferFits(
        next * one_slot.regionElems(),
        next * one_slot.regionBytes(),
        lim,
    );
    std.debug.assert(verdict != .fits);
    std.debug.assert(verdict != .misaligned);
    return .{ .limit = kv_index.limitOf(verdict, lim), .slots = slots, .window = window };
}

/// The RAM plan of one placement at split `k`, or the refusal that names it.
fn ramPlanOf(
    kv: kv_budget.KvStructure,
    k: u32,
    host: kv_budget.HostRequest,
    n_logical: u32,
    named: bool,
    ram_free: ?u64,
) Result(kv_budget.RamPlan) {
    const q = kv_budget.planRam(kv, k, host, n_logical, named, ram_free) catch |err| switch (err) {
        error.HostRamBudgetTooSmall => return .{
            .refused = .{ .host_ram = kv_budget.ramRefusal(kv, k, host, ram_free.?) },
        },
        error.BlobRamBudgetTooSmall => return .{
            .refused = .{ .blob_ram = kv_budget.blobRefusal(kv, k, host, n_logical, ram_free.?) },
        },
    };
    return .{ .ok = q };
}

fn withRamPlanOf(
    split: kv_budget.LayerSplit,
    q: Result(kv_budget.RamPlan),
) ?kv_budget.LayerSplit {
    return switch (q) {
        .ok => |v| split.withRamPlan(v),
        .refused => null,
    };
}

/// A pinned split the VRAM figure cannot hold, with its cost. Only a count reaches it.
fn layerSplitRefusal(
    kind: Kind,
    c: kv_budget.Caps,
    m: ModelNeeds,
    kv: kv_budget.KvStructure,
    n_gpu: u32,
) Refusal {
    const q = kv_budget.layerSplitNeed(c, m.layers(), m.head_weights, kv, n_gpu);
    return .{
        .layer_split_vram = .{
            .kind = kind,
            .n_gpu = n_gpu,
            .vram_bytes = q.vram_bytes,
            .usable = q.usable,
        },
    };
}

/// The split of a boot on a card that can hold a rotation. A model with folded weights runs on
/// the device alone or on the host alone, so an auto split with layers on both becomes the
/// all-host split. A pinned count and a card without a rotation keep `split`.
fn allHostSplit(
    card: *const loader.ModelCard,
    pin: ?u32,
    c: kv_budget.Caps,
    m: ModelNeeds,
    kv: kv_budget.KvStructure,
    host: kv_budget.HostRequest,
    split: kv_budget.LayerSplit,
) kv_budget.LayerSplit {
    const on_both = split.host_layers > 0 and split.host_layers < card.n_layers;
    if (pin != null or card.hadamard_rotation == null or !on_both) return split;

    // The all-host split holds no device suffix, so no budget refuses it.
    const all_host = kv_budget.planLayerSplit(c, m.layers(), m.head_weights, kv, host, 0) catch
        unreachable;
    std.debug.assert(all_host.host_layers == card.n_layers);
    return all_host;
}

/// The refusal of a split with `host_layers` host layers when the card holds a rotation, or null
/// for a card that a split can run.
fn rotationSplitRefusal(kind: Kind, card: *const loader.ModelCard, host_layers: u32) ?Refusal {
    std.debug.assert(host_layers >= 1);
    std.debug.assert(host_layers < card.n_layers);

    if (card.hadamard_rotation == null) return null;

    return .{ .rotation_split = .{
        .kind = kind,
        .host_layers = host_layers,
        .n_layers = card.n_layers,
    } };
}

/// The values of the family entry of `card`.
fn entryValues(card: *const loader.ModelCard) EntryValues {
    return switch (card.arch) {
        inline else => |arch| .{
            .fused_min_slots = family.Of(arch).fused_min_slots,
            .prompt_cache = family.Of(arch).prompt_cache,
            .run_logs_every_placement = family.Of(arch).run_logs_every_placement,
            .fused_evicts = family.Of(arch).fused_evicts,
        },
    };
}

fn fusedOk(r: Result(Fused)) Result(Placement) {
    return switch (r) {
        .ok => |f| .{ .ok = .{ .fused = f } },
        .refused => |x| .{ .refused = x },
    };
}

// -- tests ------------------------------------------------------------------

/// A translation-layer driver: the spec-minimum storage range, a 2 GiB
/// allocation, and 16-byte binding offsets.
const test_spec_min_limits: limits.BufferLimits = .{
    .storage_range = 128 << 20,
    .allocation_size = 2 << 30,
    .offset_alignment = 16,
};

test "hybridSlots: a pin over the ceiling refuses, a derivation clamps" {
    const cap = limits.max_batch;
    try std.testing.expectError(error.HybridSlotsPinned, hybridSlots(2 * cap, true));
    try std.testing.expectEqual(cap, try hybridSlots(cap, true));
    try std.testing.expectEqual(cap, try hybridSlots(cap + 1, false));
    try std.testing.expectEqual(@as(u32, 4), try hybridSlots(4, false));
    try std.testing.expectEqual(@as(u32, 1), try hybridSlots(1, true));
}

test "fitDefault: a named window never shrinks, and a default window shrinks to the budget" {
    // Llama-3.1-8B at f32 KV, four slots at the serve default of 512.
    const cost: kv_budget.KvCostModel = .{ .kv_bytes_per_token = 262_144 };
    var c: kv_budget.Caps = .{
        .vram_free = 0,
        .weights = 0,
        .logits = 0,
        .model_ctx = 131_072,
        .serve_default = 512,
        .default_ceil = 8192,
    };
    // A zero budget holds nothing, so a named window stands and the preflight
    // refuses it, while a default window drops to the floor.
    try std.testing.expectEqual(@as(u32, 512), fitDefault(c, cost, 4, 512, 512).window);
    try std.testing.expectEqual(limits.min_kv_window, fitDefault(c, cost, 4, 512, null).window);
    // A budget that holds the default leaves it whole.
    c.vram_free = 16 << 30;
    try std.testing.expectEqual(@as(u32, 512), fitDefault(c, cost, 4, 512, null).window);
}

test "clampDefault: a default shrinks to the device limits, and a named window never does" {
    const lim = test_spec_min_limits;
    // The 2B run default of 174592 needs a 170 MiB region at f16, so it
    // shrinks to 131072. The same window named on the flag stands, and the
    // runner refuses it.
    try std.testing.expectEqual(
        @as(u32, 131_072),
        clampDefault(1, 512, .f16, lim, 174_592, null).window,
    );
    try std.testing.expectEqual(
        @as(u32, 174_592),
        clampDefault(1, 512, .f16, lim, 174_592, 174_592).window,
    );
    // Defaults inside the limits stand: the 2B serve default at four slots,
    // the 8B run default at f16, and the SmolLM2 ceiling.
    try std.testing.expectEqual(
        @as(u32, 10_752),
        clampDefault(4, 512, .f16, lim, 10_752, null).window,
    );
    try std.testing.expectEqual(
        @as(u32, 16_384),
        clampDefault(1, 1024, .f16, lim, 16_384, null).window,
    );
    try std.testing.expectEqual(@as(u32, 8192), clampDefault(1, 192, .f32, lim, 8192, null).window);
    // A default at the deepest window stands, and one position more shrinks to
    // the granule floor.
    try std.testing.expectEqual(
        @as(u32, 65_536),
        clampDefault(1, 1024, .f16, lim, 65_536, null).window,
    );
    try std.testing.expectEqual(
        @as(u32, 65_536),
        clampDefault(1, 1024, .f16, lim, 65_537, null).window,
    );
    // A window off the granule that still fits stands whole. The range here
    // holds 4010 rows of 768 bytes.
    var odd = lim;
    odd.storage_range = 4010 * 768 + 100;
    try std.testing.expectEqual(@as(u32, 4000), clampDefault(1, 192, .f32, odd, 4000, null).window);
    try std.testing.expectEqual(@as(u32, 3840), clampDefault(1, 192, .f32, odd, 4096, null).window);
    // When no granule fits, the default stands and the runner refuses it.
    var narrow = lim;
    narrow.storage_range = 64 << 20;
    try std.testing.expectEqual(
        @as(u32, 512),
        clampDefault(limits.max_vram_slots, 1024, .f32, narrow, 512, null).window,
    );
}

test "clampSession: the cut is recorded once, and a named window passes" {
    const lim = test_spec_min_limits;
    // The 2B run default at f16: one KV row of 512 elements per position.
    var card: loader.ModelCard = undefined;
    card.n_layers = 24;
    card.n_kv_heads = 2;
    card.head_dim = 256;
    // The KV shape asserts that the params match the arch, and a card without GDN is Llama.
    card.arch = .llama;
    card.gdn = null;
    card.moe = null;
    card.inkling = null;
    card.qwen4 = null;
    const run: Window = .{
        .base = 174_592,
        .ceiling = limits.max_model_ctx,
        .flag = null,
        .session_bytes = limits.run_session_kv_bytes,
    };
    const clamped = clampSession(run, card, .f16, lim);
    try std.testing.expectEqual(@as(u32, 131_072), clamped.window.base);
    try std.testing.expect(clamped.window.device_clamped);
    try std.testing.expect(clamped.clamp != null);
    try std.testing.expectEqual(run.ceiling, clamped.window.ceiling);
    try std.testing.expectEqual(@as(?u32, null), clamped.window.flag);
    // A second clamp finds the window inside the limits and changes nothing.
    const again = clampSession(clamped.window, card, .f16, lim);
    try std.testing.expectEqual(clamped.window, again.window);
    try std.testing.expect(again.clamp == null);
    const named: Window = .{
        .base = 262_144,
        .ceiling = limits.max_model_ctx,
        .flag = 262_144,
        .session_bytes = limits.run_session_kv_bytes,
    };
    try std.testing.expectEqual(named, clampSession(named, card, .f16, lim).window);
}

test "planBudgetOnDevice: pinned slots cut the window, and budget slots stop at the device limits" {
    const lim = test_spec_min_limits;
    // Qwen3.5-2B at f16, with the run and serve defaults of its byte rule.
    const cost: kv_budget.KvCostModel = .{
        .kv_bytes_per_token = 12_288,
        .fixed_state_bytes_per_slot = 20_201_472,
    };
    const c: kv_budget.Caps = .{
        .vram_free = 0,
        .weights = 0,
        .logits = 0,
        .model_ctx = limits.max_model_ctx,
        .serve_default = 10_752,
        .default_ceil = 174_592,
    };
    // Pinned slots: one slot of 4 GiB holds the default ceiling, which the
    // storage range cuts to 131072.
    const pinned = planBudgetOnDevice(
        c,
        cost,
        .{ .x_bytes = 4 << 30, .slots = 1, .batch = 1 },
        .{ .n_logical = 1, .evicts = true },
        512,
        .f16,
        lim,
    ).ok.plan;
    try std.testing.expectEqual(@as(u32, 1), pinned.n_slots);
    try std.testing.expectEqual(@as(u32, 131_072), pinned.window);
    try std.testing.expectEqual(@as(u64, 131_072) * 12_288 + 20_201_472, pinned.vram.kv);
    // Budget slots: 16 GiB holds 112 slots at the serve default, but one
    // region holds 12 of them under the range. The planner clamps the count
    // and keeps the window.
    const budget_plan = planBudgetOnDevice(
        c,
        cost,
        .{ .x_bytes = 16 << 30, .batch = 1 },
        .{ .n_logical = limits.max_logical_sessions, .evicts = true },
        512,
        .f16,
        lim,
    ).ok.plan;
    try std.testing.expectEqual(@as(u32, 12), budget_plan.n_slots);
    try std.testing.expectEqual(@as(u32, 10_752), budget_plan.window);
    try std.testing.expect(budget_plan.slots_clamped);
    try std.testing.expectEqual(
        limits.BufferVerdict.fits,
        kv_index.fits(
            kv_index.Layout.init(budget_plan.n_slots, budget_plan.window, 512, 6, .f16),
            lim,
        ),
    );
    // A budget that holds fewer slots than the region holds is not clamped.
    const small = planBudgetOnDevice(
        c,
        cost,
        .{ .x_bytes = 1 << 30, .batch = 1 },
        .{ .n_logical = limits.max_logical_sessions, .evicts = true },
        512,
        .f16,
        lim,
    ).ok.plan;
    try std.testing.expectEqual(@as(u32, 7), small.n_slots);
    try std.testing.expect(!small.slots_clamped);
    // A named window never shrinks, pinned or from a budget, and it caps the slots.
    const named = planBudgetOnDevice(
        c,
        cost,
        .{ .x_bytes = 4 << 30, .slots = 1, .batch = 1, .window = 174_592 },
        .{ .n_logical = 1, .evicts = true },
        512,
        .f16,
        lim,
    ).ok.plan;
    try std.testing.expectEqual(@as(u32, 174_592), named.window);
    const named_budget_plan = planBudgetOnDevice(
        c,
        cost,
        .{ .x_bytes = 16 << 30, .batch = 1, .window = 32_768 },
        .{ .n_logical = limits.max_logical_sessions, .evicts = true },
        512,
        .f16,
        lim,
    ).ok.plan;
    try std.testing.expectEqual(@as(u32, 32_768), named_budget_plan.window);
    try std.testing.expectEqual(@as(u32, 4), named_budget_plan.n_slots);
    // When one slot at the window already breaks a limit, the cap stays off
    // and the runner refuses the shape.
    const refused = planBudgetOnDevice(
        c,
        cost,
        .{ .x_bytes = 16 << 30, .batch = 1, .window = 262_144 },
        .{ .n_logical = 1, .evicts = true },
        512,
        .f16,
        lim,
    ).ok.plan;
    try std.testing.expectEqual(@as(u32, 262_144), refused.window);
    try std.testing.expectEqual(
        limits.BufferVerdict.past_storage_range,
        kv_index.fits(kv_index.Layout.init(refused.n_slots, refused.window, 512, 6, .f16), lim),
    );
}

test "placementKindFor: the flag and the resolved split select the runner" {
    const Case = struct { flag: ?kv_budget.GpuLayers, host_layers: u32, want: PlacementKind };
    const n: u32 = 32;
    const cases = [_]Case{
        // No flag keeps the whole-model path.
        .{ .flag = null, .host_layers = 0, .want = .fused },
        // A count of every layer that fits is the whole-model path again.
        .{ .flag = .{ .count = n }, .host_layers = 0, .want = .fused },
        .{ .flag = .{ .count = 16 }, .host_layers = 16, .want = .hybrid },
        // The boundary pins: a suffix of one layer, and a prefix of one.
        .{ .flag = .{ .count = 1 }, .host_layers = n - 1, .want = .hybrid },
        .{ .flag = .{ .count = n - 1 }, .host_layers = 1, .want = .hybrid },
        // Auto selects by the split alone. The two degenerate splits are the
        // whole-model runners, one per tier.
        .{ .flag = .auto, .host_layers = 0, .want = .fused },
        .{ .flag = .auto, .host_layers = 1, .want = .hybrid },
        .{ .flag = .auto, .host_layers = 15, .want = .hybrid },
        .{ .flag = .auto, .host_layers = n - 1, .want = .hybrid },
        .{ .flag = .auto, .host_layers = n, .want = .cpu },
    };
    for (cases) |c| {
        try std.testing.expectEqual(c.want, placementKindFor(c.flag, c.host_layers, n));
    }
}

test "placementKindFor: the qwen 24-layer stack selects through the same placements" {
    // The qwen placement reuses `placementKindFor` unchanged, so the 2B's 24 layers select the
    // same way the Llama 32 do. The boundary values are the gate points: a
    // suffix of one layer, and a prefix of one.
    const n: u32 = 24;
    try std.testing.expectEqual(PlacementKind.fused, placementKindFor(null, 0, n));
    try std.testing.expectEqual(PlacementKind.fused, placementKindFor(.{ .count = n }, 0, n));
    for ([_]u32{ 1, 2, 6, 12, 18, 22, 23 }) |g| {
        try std.testing.expectEqual(
            PlacementKind.hybrid,
            placementKindFor(.{ .count = g }, n - g, n),
        );
        try std.testing.expectEqual(PlacementKind.hybrid, placementKindFor(.auto, n - g, n));
    }

    try std.testing.expectEqual(PlacementKind.cpu, placementKindFor(.auto, n, n));
}

test "placementKindFor: the four-layer route of the placement model" {
    // The anchor of the route in the placement model: split 0 is the fused runner, a split at the
    // layer count is the CPU runner, and the splits between are the hybrid.
    const want = [_]PlacementKind{ .fused, .hybrid, .hybrid, .hybrid, .cpu };
    for (want, 0..) |kind, host_layers| {
        try std.testing.expectEqual(kind, placementKindFor(.auto, @intCast(host_layers), 4));
    }
}

/// The three rules of the route, stated once for the grid below.
fn expectedKind(host_layers: u32, n_layers: u32) PlacementKind {
    if (host_layers == 0) return .fused;
    if (host_layers == n_layers) return .cpu;
    return .hybrid;
}

test "placementKindFor: the flag follows the route, so the hybrid sees interior counts only" {
    for ([_]u32{ 1, 4, 24, 30 }) |n_layers| {
        // Auto selects by the host layer count alone, at every count the planner can return.
        var host_layers: u32 = 0;
        while (host_layers <= n_layers) : (host_layers += 1) {
            const kind = placementKindFor(.auto, host_layers, n_layers);
            try std.testing.expectEqual(expectedKind(host_layers, n_layers), kind);
            if (kind == .hybrid) {
                try std.testing.expect(host_layers >= 1);
                try std.testing.expect(host_layers < n_layers);
            }
        }

        // A pinned count of GPU layers leaves the rest on the host.
        var n_gpu: u32 = 1;
        while (n_gpu <= n_layers) : (n_gpu += 1) {
            try std.testing.expectEqual(
                expectedKind(n_layers - n_gpu, n_layers),
                placementKindFor(.{ .count = n_gpu }, n_layers - n_gpu, n_layers),
            );
        }
    }
}

test "hybridSlots: the qwen placement inherits the eight-slot ceiling" {
    // The qwen placement inherits the cap rather than lifting it, so a qwen serve
    // derives the same clamp and refuses the same pin the Llama placement does.
    try std.testing.expectEqual(@as(u32, 8), limits.max_batch);
    try std.testing.expectError(error.HybridSlotsPinned, hybridSlots(16, true));
    try std.testing.expectEqual(@as(u32, 8), try hybridSlots(16, false));
    try std.testing.expectEqual(@as(u32, 8), try hybridSlots(8, true));
}

/// The frame needs of the real Qwen4-35B-A3B UD-Q4_K_XL file: 40 layers in three frame classes,
/// 256 experts, 8 picks, and 8 spare frames of each class.
fn qwen4FrameNeeds(experts: u32) expert_frames.FrameNeeds {
    var x: expert_frames.FrameNeeds = .{
        .n_layers = 40,
        .frame_bytes = @splat(0),
        .experts = experts,
        .row_picks = 8,
        .spare_frames = 8,
    };
    @memset(x.frame_bytes[0..16], 1_900_544);
    @memset(x.frame_bytes[16..24], 2_039_808);
    @memset(x.frame_bytes[24..40], 2_301_952);
    return x;
}

/// The device bytes of the real file outside its frames, one slot at 2051 positions with f32 KV
/// and 128 rows a step: the resident weights, the tables at 16-byte offsets, the KV, the logits,
/// and the GDN, engram, and step scratch.
const qwen4_fixed: u64 = 2_452_982_272 + 41_600 + 84_008_960 + 1_986_560 +
    66_158_592 + 47_104_000;

/// A host frame budget of `bytes` that the heap holds, for a case that reads the bytes alone.
fn testHostBudget(bytes: u64) HostFramesBudget {
    return .{
        .bytes = bytes,
        .bound = .heap,
        .ram_free = null,
        .ram_plan = 0,
        .other_bounds = bytes,
    };
}

fn qwen4Frames(
    flag: ?resolve.FramesFlag,
    experts: u32,
    driver: limits.Driver,
    vram_mib: u64,
) Result(Frames) {
    return framesPreflight(.{
        .kind = .run,
        .needs = qwen4FrameNeeds(experts),
        .flag = flag,
        .fixed = qwen4_fixed,
        .usable = limits.vramUsable(driver, vram_mib << 20),
        .host = hostFramesBudget(driver, 24 << 30, 0, null),
    });
}

test "framesPreflight: the real Qwen4 file on 16 GB refuses with no flag and plans with auto" {
    const x = qwen4FrameNeeds(256);
    const row = x.rowBytes();
    try std.testing.expectEqual(@as(u64, 83_558_400), row);
    try std.testing.expectEqual(@as(u64, 41_600), x.tableBytes(16));

    // No flag and `all` keep every expert on the device: 22.44 GiB over a plan line of 13.3 GiB.
    for ([_]?resolve.FramesFlag{ null, .all }) |flag| {
        const refusal = qwen4Frames(flag, 256, .other, 15_568).refused.expert_frames_needed;
        try std.testing.expectEqual(qwen4_fixed + x.spareBytes() + 256 * row, refusal.need_all);
        try std.testing.expectEqual(@as(u64, 24_093_170_816), refusal.need_all);
        try std.testing.expectEqual(limits.vramUsable(.other, 15_568 << 20), refusal.usable);
    }

    // Auto on the `other` entry: an idle budget of 15568 MiB, then the 16112 MiB heap of the
    // native driver.
    // Each plan keeps one frame row of the plan line free. Without it, the plans hold 138 and 144
    // device frames, with 48 MiB and 46 MiB of the plan line left.
    const idle = qwen4Frames(.auto, 256, .other, 15_568).ok;
    try std.testing.expectEqual(@as(u32, 137), idle.plan.dev);
    try std.testing.expectEqual(@as(u32, 119), idle.plan.host);
    try std.testing.expectEqual(row, idle.row_bytes);
    try std.testing.expectEqual(x.spareBytes() + 137 * row, idle.plan.device_bytes);
    const idle_usable = limits.vramUsable(.other, 15_568 << 20);
    try std.testing.expect(qwen4_fixed + idle.plan.device_bytes + row <= idle_usable);
    try std.testing.expect(qwen4_fixed + idle.plan.device_bytes + 2 * row > idle_usable);
    const native = qwen4Frames(.auto, 256, .other, 16_112).ok;
    try std.testing.expectEqual(@as(u32, 143), native.plan.dev);
    try std.testing.expectEqual(@as(u32, 113), native.plan.host);
    try std.testing.expectEqual(@as(u64, 9_442_099_200), native.plan.host_bytes);

    // Auto on the vulkan_on_d3d12 entry: 143 host frames need 11.13 GiB, over its 7 GiB cap.
    const short = qwen4Frames(.auto, 256, .vulkan_on_d3d12, 15_568).refused.expert_frames_short;
    try std.testing.expectEqual(
        expert_frames.Shortfall{ .need = 143 * row, .budget = 7 << 30 },
        short.budget.host_short,
    );
    try std.testing.expectEqual(HostFramesBound.driver_cap, short.host.bound);

    // A count gives exactly that count, and a count past the experts refuses.
    for ([_]u32{ 0, 8, 138, 256 }) |n| {
        const counted = qwen4Frames(.{ .count = n }, 256, .other, 15_568).ok;
        try std.testing.expectEqual(n, counted.plan.dev);
        try std.testing.expectEqual(256 - n, counted.plan.host);
    }
    const past = qwen4Frames(.{ .count = 257 }, 256, .other, 15_568).refused;
    try std.testing.expectEqual(@as(u32, 257), past.expert_frames_past_experts.n);

    // A count keeps the host budget of the driver entry: 248 host frames need 19.3 GiB, over the
    // 7 GiB cap of the vulkan_on_d3d12 entry, and 56 host frames fit it.
    const low = qwen4Frames(.{ .count = 8 }, 256, .vulkan_on_d3d12, 15_568).refused;
    try std.testing.expectEqual(
        expert_frames.Shortfall{ .need = 248 * row, .budget = 7 << 30 },
        low.expert_frames_short.budget.host_short,
    );
    const high = qwen4Frames(.{ .count = 200 }, 256, .vulkan_on_d3d12, 15_568).ok;
    try std.testing.expectEqual(@as(u32, 200), high.plan.dev);
    try std.testing.expectEqual(@as(u32, 56), high.plan.host);
}

test "framesPreflight: a file that fits keeps every expert on the device, spare frames counted" {
    // 64 experts of the same shape need 7.8 GiB with every expert on the device.
    const x = qwen4FrameNeeds(64);
    const need_all = qwen4_fixed + x.spareBytes() + 64 * x.rowBytes();
    const fits = qwen4Frames(null, 64, .other, 15_568).ok;
    try std.testing.expectEqual(@as(u32, 64), fits.plan.dev);
    try std.testing.expectEqual(@as(u32, 0), fits.plan.host);
    try std.testing.expectEqual(@as(u64, 0), fits.plan.host_bytes);

    // The need holds the spare frames: a plan line one byte under the need refuses.
    var in: FramesInput = .{
        .kind = .bench,
        .needs = x,
        .flag = null,
        .fixed = qwen4_fixed,
        .usable = need_all,
        .host = testHostBudget(0),
    };
    try std.testing.expectEqual(@as(u32, 64), framesPreflight(in).ok.plan.dev);
    in.usable = need_all - 1;
    const refusal = framesPreflight(in).refused.expert_frames_needed;
    try std.testing.expectEqual(need_all, refusal.need_all);
    try std.testing.expectEqual(Kind.bench, refusal.kind);

    // Auto on a file that fits with one frame row free gives the same plan as no flag.
    in.flag = .auto;
    in.usable = need_all + x.rowBytes();
    try std.testing.expectEqual(@as(u32, 64), framesPreflight(in).ok.plan.dev);

    // A file that fits only without that row: no flag keeps every expert on the device, and auto
    // moves one frame row to the host, or refuses when the host budget cannot hold it.
    in.usable = need_all + x.rowBytes() - 1;
    in.flag = null;
    try std.testing.expectEqual(@as(u32, 64), framesPreflight(in).ok.plan.dev);
    in.flag = .auto;
    in.host = testHostBudget(x.rowBytes());
    const moved = framesPreflight(in).ok.plan;
    try std.testing.expectEqual(@as(u32, 63), moved.dev);
    try std.testing.expectEqual(@as(u32, 1), moved.host);
    in.host = testHostBudget(x.rowBytes() - 1);
    const host_short = framesPreflight(in).refused.expert_frames_short.budget.host_short;
    try std.testing.expectEqual(x.rowBytes(), host_short.need);
}

test "hostFramesBudget: the lowest of the usable RAM, the cap of the driver, and the heap" {
    const free: u64 = 16 << 30;
    try std.testing.expectEqual(@as(u64, 14 << 30), hostFramesBudget(.other, free, 0, null).bytes);
    const planned = hostFramesBudget(.other, free, 1 << 30, null).bytes;
    try std.testing.expectEqual(@as(u64, 13 << 30), planned);
    const capped = hostFramesBudget(.vulkan_on_d3d12, free, 0, null).bytes;
    try std.testing.expectEqual(@as(u64, 7 << 30), capped);
    const tight = hostFramesBudget(.vulkan_on_d3d12, 8 << 30, 1 << 30, null).bytes;
    try std.testing.expectEqual(@as(u64, 6 << 30), tight);
    try std.testing.expectEqual(@as(u64, 0), hostFramesBudget(.other, free, 15 << 30, null).bytes);
    const unknown = hostFramesBudget(.other, null, 0, null).bytes;
    try std.testing.expectEqual(std.math.maxInt(u64), unknown);

    // Each bound is the lowest once: the RAM, the cap of the driver, and the heap.
    const heap: u64 = 16_356 << 20;
    const by_ram = hostFramesBudget(.other, 8 << 30, 0, heap).bytes;
    try std.testing.expectEqual(limits.ramUsable(8 << 30), by_ram);
    const by_cap = hostFramesBudget(.vulkan_on_d3d12, 28 << 30, 0, heap).bytes;
    try std.testing.expectEqual(limits.host_frames_max_vulkan_on_d3d12, by_cap);
    const by_heap = hostFramesBudget(.other, 28 << 30, 0, heap).bytes;
    try std.testing.expectEqual(limits.ramUsable(heap), by_heap);
    try std.testing.expectEqual(@as(u64, 15_006_695_424), by_heap);

    // An unknown free RAM leaves the heap bound, and an unknown heap leaves the RAM bound.
    const no_ram = hostFramesBudget(.other, null, 0, heap).bytes;
    try std.testing.expectEqual(limits.ramUsable(heap), no_ram);
    const no_heap = hostFramesBudget(.other, 28 << 30, 0, null).bytes;
    try std.testing.expectEqual(limits.ramUsable(28 << 30), no_heap);
}

test "hostFramesBudget: the RAM bound names the RAM to free" {
    // 9 GiB of free RAM and a 1 GiB RAM plan under the 16356 MiB host heap: the RAM binds.
    const host = hostFramesBudget(.other, 9 << 30, 1 << 30, 16_356 << 20);
    try std.testing.expectEqual(HostFramesBound.ram, host.bound);
    try std.testing.expectEqual(limits.ramUsable(9 << 30) - (1 << 30), host.bytes);

    // The RAM to free is the least that holds the need: one byte less stays short.
    const need = host.bytes + (2 << 30);
    const to_free = host.ramToFree(need).?;
    try std.testing.expect(limits.ramUsable((9 << 30) + to_free) - (1 << 30) >= need);
    try std.testing.expect(limits.ramUsable((9 << 30) + to_free - 1) - (1 << 30) < need);

    // A need past the heap bound gets no RAM figure, because free RAM cannot hold it.
    try std.testing.expectEqual(@as(?u64, null), host.ramToFree(host.other_bounds + 1));
}

test "hostFramesBudget: the heap bound holds a budget that free RAM cannot raise" {
    const host = hostFramesBudget(.other, 28 << 30, 0, 16_356 << 20);
    try std.testing.expectEqual(HostFramesBound.heap, host.bound);
    try std.testing.expectEqual(@as(u64, 15_006_695_424), host.bytes);
    try std.testing.expectEqual(@as(?u64, null), host.ramToFree(host.bytes + 1));
}

test "hostFramesBudget: the driver cap holds, and a tie with the RAM names the cap" {
    const host = hostFramesBudget(.vulkan_on_d3d12, 28 << 30, 0, 16_356 << 20);
    try std.testing.expectEqual(HostFramesBound.driver_cap, host.bound);
    try std.testing.expectEqual(limits.host_frames_max_vulkan_on_d3d12, host.bytes);
    try std.testing.expectEqual(@as(?u64, null), host.ramToFree(host.bytes + 1));

    // The usable share of 8 GiB of free RAM equals the 7 GiB cap.
    const tie = hostFramesBudget(.vulkan_on_d3d12, 8 << 30, 0, null);
    try std.testing.expectEqual(@as(u64, 7 << 30), tie.bytes);
    try std.testing.expectEqual(HostFramesBound.driver_cap, tie.bound);
}

test "hostFramesBudget: no known bound gives no budget limit" {
    const host = hostFramesBudget(.other, null, 0, null);
    try std.testing.expectEqual(HostFramesBound.none, host.bound);
    try std.testing.expectEqual(std.math.maxInt(u64), host.bytes);
}

test "framesPreflight: a count of the real Qwen4 file takes the bound of the host frame heap" {
    // 28 GiB of free RAM under the 16356 MiB host heap of the native driver: the heap binds.
    const host = hostFramesBudget(.other, 28 << 30, 0, 16_356 << 20);
    const row = qwen4FrameNeeds(256).rowBytes();
    var in: FramesInput = .{
        .kind = .bench,
        .needs = qwen4FrameNeeds(256),
        .flag = .{ .count = 8 },
        .fixed = qwen4_fixed,
        .usable = limits.vramUsable(.other, 16_112 << 20),
        .host = host,
    };

    // 248 host frames need 19.30 GiB, over the 13.98 GiB share of the heap.
    const refusal = framesPreflight(in).refused.expert_frames_short;
    const short = refusal.budget.host_short;
    try std.testing.expectEqual(@as(u64, 20_722_483_200), short.need);
    try std.testing.expectEqual(host.bytes, short.budget);
    try std.testing.expectEqual(HostFramesBound.heap, refusal.host.bound);

    // 128 host frames need 9.96 GiB, and they fit.
    in.flag = .{ .count = 128 };
    const fits = framesPreflight(in).ok.plan;
    try std.testing.expectEqual(@as(u32, 128), fits.dev);
    try std.testing.expectEqual(@as(u64, 10_695_475_200), fits.host_bytes);
    try std.testing.expectEqual(@as(u64, 128) * row, fits.host_bytes);
}

/// The device bytes of one serve slot of the real file at 2051 positions with f32 KV: the KV rows
/// of its 10 attention layers and the slabs of its 30 GDN layers.
const qwen4_slot: u64 = 2051 * 40_960 + 30 * 2_195_456;

/// The device bytes of a serve plan of the real file outside its frames: the resident weights,
/// the tables, the KV of each slot, one logits row a slot, and the step and engram scratch.
fn qwen4ServeFixed(n_slots: u32) u64 {
    return 2_452_982_272 + 41_600 + n_slots * (qwen4_slot + 248_320 * 4) + 47_104_000 + 294_912;
}

fn qwen4Serve(flag: ?resolve.FramesFlag, n_slots: u32, vram_mib: u64, host: u64) Result(Frames) {
    return framesPreflight(.{
        .kind = .serve,
        .needs = qwen4FrameNeeds(256),
        .flag = flag,
        .fixed = qwen4ServeFixed(n_slots),
        .usable = limits.vramUsable(.other, vram_mib << 20),
        .host = testHostBudget(host),
    });
}

/// A serve plan of `n_slots` slots at 2051 positions: the figures that `kvShortRefusal` reads.
fn qwen4ServePlan(n_slots: u32) kv_budget.KvPlan {
    return .{
        .vram = .{ .weights = 0, .kv = n_slots * qwen4_slot, .logits = 0, .scratch = 0 },
        .ram = .{ .blobs = 0, .prefix = 0 },
        .n_slots = n_slots,
        .n_streams = n_slots,
        .window = 2051,
    };
}

test "boundFrames: a window past the dense bound states the frames that it takes" {
    // The real file at 16384 positions: a position holds 40960 bytes of f32 KV rows and 1280
    // bytes of group keys over its 10 attention layers.
    const sparse: SparseKv = .{
        .bound = 2051,
        .budget = 2048,
        .group = 4,
        .kv_bytes_per_token = 42_240,
    };
    const window: u32 = 16_384;
    const grown: u64 = (window - sparse.bound) * sparse.kv_bytes_per_token;
    var plan = qwen4ServePlan(1);
    plan.window = window;
    plan.vram.kv += grown;
    var input: FramesInput = .{
        .kind = .run,
        .needs = qwen4FrameNeeds(256),
        .flag = .auto,
        .fixed = qwen4_fixed + grown,
        .usable = limits.vramUsable(.other, 16_112 << 20),
        .host = hostFramesBudget(.other, 24 << 30, 0, null),
    };
    const at_window = framesPreflight(input).ok;
    const at_bound = boundFrames(input, plan, sparse).?;
    try std.testing.expectEqual(sparse.bound, at_bound.bound);

    // The plan at the bound is the plan of a boot at 2051 positions: 143 device frames. The
    // window takes 605 MB of the device, which is 7 frames of each layer at 83.6 MB a frame.
    try std.testing.expectEqual(qwen4Frames(.auto, 256, .other, 16_112).ok, at_bound.frames);
    try std.testing.expectEqual(@as(u32, 143), at_bound.frames.plan.dev);
    try std.testing.expectEqual(@as(u32, 136), at_window.plan.dev);
    try std.testing.expectEqual(@as(u32, 120), at_window.plan.host);
    try std.testing.expect(at_window.plan.host_bytes > at_bound.frames.plan.host_bytes);

    // A host budget that holds 118 host frames refuses the 120 of the window. The refusal names
    // the longest window whose host frames fit: the window that leaves 138 device frames.
    var short_host = input;
    short_host.host = testHostBudget(118 * at_window.row_bytes);
    const refused = framesPreflight(short_host).refused;
    try std.testing.expect(refused.expert_frames_short.shorter == null);
    const named = withShorterWindow(refused, short_host, plan, sparse).expert_frames_short;
    const shorter = named.shorter.?;
    try std.testing.expect(shorter.window > sparse.bound);
    try std.testing.expect(shorter.window < window);
    try std.testing.expectEqual(118 * at_window.row_bytes, shorter.need);
    const fits = framesPreflight(inputAt(short_host, plan, sparse, shorter.window));
    try std.testing.expectEqual(@as(u32, 118), fits.ok.plan.host);
    const next = framesPreflight(inputAt(short_host, plan, sparse, shorter.window + 1));
    try std.testing.expect(next == .refused);
    // A host budget that is short at the bound too names no window.
    short_host.host = testHostBudget(100 * at_window.row_bytes);
    const far = framesPreflight(short_host).refused;
    try std.testing.expectEqual(far, withShorterWindow(far, short_host, plan, sparse));

    // A window at or under the bound has no second plan, and a pinned frame count keeps its
    // frames at both windows.
    plan.window = sparse.bound;
    try std.testing.expectEqual(@as(?BoundFrames, null), boundFrames(input, plan, sparse));
    plan.window = window;
    input.flag = .{ .count = 100 };
    const pinned = boundFrames(input, plan, sparse).?;
    try std.testing.expectEqual(framesPreflight(input).ok, pinned.frames);
}

test "framesPreflight: a serve plan of the real Qwen4 file gives the KV of each slot first" {
    // A native boot logs 142 MiB of KV for one slot. A run plan reserves one more logits row.
    const row = qwen4FrameNeeds(256).rowBytes();
    try std.testing.expectEqual(@as(u64, 142), qwen4_slot >> 20);
    try std.testing.expectEqual(qwen4_fixed, qwen4ServeFixed(1) + 248_320 * 4);

    // No flag is `auto` on serve for a runner with frame needs, and stays null for the others.
    var m: ModelNeeds = .{ .n_layers = 40, .layer_weights = @splat(0), .head_weights = 0 };
    try std.testing.expectEqual(@as(?resolve.FramesFlag, null), serveFramesFlag(null, m));
    m.experts = qwen4FrameNeeds(256);
    try std.testing.expectEqual(@as(?resolve.FramesFlag, .auto), serveFramesFlag(null, m));
    const count: resolve.FramesFlag = .{ .count = 8 };
    try std.testing.expectEqual(@as(?resolve.FramesFlag, count), serveFramesFlag(count, m));

    // The plans of 1, 2, 4, and 8 slots at the two plan lines of the run tests. A slot costs 1.8
    // frame rows, so the device frames fall as the slots grow.
    const host: u64 = 28 << 30;
    const Case = struct { mib: u64, dev: [4]u32 };
    const cases = [_]Case{
        .{ .mib = 15_568, .dev = .{ 137, 135, 132, 124 } },
        .{ .mib = 16_112, .dev = .{ 143, 141, 138, 130 } },
    };
    for (cases) |case| {
        const usable = limits.vramUsable(.other, case.mib << 20);
        for ([_]u32{ 1, 2, 4, 8 }, case.dev) |n, dev| {
            const plan = qwen4Serve(.auto, n, case.mib, host).ok.plan;
            try std.testing.expectEqual(dev, plan.dev);
            try std.testing.expectEqual(256 - dev, plan.host);
            try std.testing.expectEqual(@as(u64, 256 - dev) * row, plan.host_bytes);
            // The plan keeps one frame row free and no second one.
            const used = qwen4ServeFixed(n) + plan.device_bytes;
            try std.testing.expect(used + row <= usable);
            try std.testing.expect(used + 2 * row > usable);
        }
    }
}

test "framesPreflight: each serve refusal names its bound" {
    const x = qwen4FrameNeeds(256);
    const row = x.rowBytes();
    const host: u64 = 28 << 30;

    // `all` on serve: every expert on the device is past the plan line.
    const needed = qwen4Serve(.all, 4, 16_112, host).refused.expert_frames_needed;
    try std.testing.expectEqual(Kind.serve, needed.kind);
    try std.testing.expectEqual(qwen4ServeFixed(4) + x.spareBytes() + 256 * row, needed.need_all);

    // A count past the experts.
    const past = qwen4Serve(.{ .count = 300 }, 4, 16_112, host).refused;
    try std.testing.expectEqual(@as(u32, 300), past.expert_frames_past_experts.n);

    // The host frames past the host budget keep the host refusal on serve.
    const host_refusal = qwen4Serve(.auto, 4, 16_112, 7 << 30).refused;
    const host_short = host_refusal.expert_frames_short.budget.host_short;
    try std.testing.expectEqual(@as(u64, 118) * row, host_short.need);
    try std.testing.expect(kvShortRefusal(.serve, host_refusal, qwen4ServePlan(4)) == null);

    // A KV that leaves the spare frames one byte short: the refusal names the KV and the kind.
    var in: FramesInput = .{
        .kind = .serve,
        .needs = x,
        .flag = .auto,
        .fixed = qwen4ServeFixed(8),
        .usable = qwen4ServeFixed(8) + row + x.spareBytes() - 1,
        .host = testHostBudget(host),
    };
    const short = framesPreflight(in).refused;
    const device_short = short.expert_frames_short.budget.device_short;
    try std.testing.expectEqual(x.spareBytes(), device_short.need);
    const named = kvShortRefusal(.serve, short, qwen4ServePlan(8)).?.expert_frames_kv;
    try std.testing.expectEqual(Kind.serve, named.kind);
    try std.testing.expectEqual(@as(u32, 8), named.n_slots);
    try std.testing.expectEqual(@as(u32, 2051), named.window);
    try std.testing.expectEqual(8 * qwen4_slot, named.kv);
    try std.testing.expectEqual(device_short, named.short);
    const run = kvShortRefusal(.run, short, qwen4ServePlan(1)).?.expert_frames_kv;
    try std.testing.expectEqual(Kind.run, run.kind);
    try std.testing.expectEqual(qwen4_slot, run.kv);

    // One byte more holds the spare frames and no device frame: every expert reads a host frame.
    in.usable += 1;
    const bare = framesPreflight(in).ok.plan;
    try std.testing.expectEqual(@as(u32, 0), bare.dev);
    try std.testing.expectEqual(@as(u32, 256), bare.host);
}
