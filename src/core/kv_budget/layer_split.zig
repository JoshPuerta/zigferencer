//! The layer split planner and the host RAM plan of a layer split. The planner shares the
//! usable-VRAM rule of the slot plan. It sizes one layer split: the host layers take the prefix
//! `[0..host_layers)` and the GPU layers take the suffix `[host_layers..n_layers)`. It reads the
//! KV structure the slot plan resolved, so it never derives a window or a slot count of its own.
//!
//! Layer sizes. The planner takes a per-layer size vector, so a family whose layers differ in
//! size is summed by layer span instead of by one product. It also sizes the host RAM of the
//! layer split. `planRam` refuses a layer split whose anonymous host bytes pass the usable share
//! of the free RAM.
//!
//! RAM fit formula. The host bytes are linear in the window w: host(w) = P * w + F. P sums the
//! per-token bytes the vector holds per position: `n_slots` copies of the host prefix, plus
//! `blobs` copies of the whole model when the blobs grow with the window. F sums the fixed slabs
//! of the same tiers plus a constant that the caller states: the stage pair, the prefix, and a blob
//! share that the window does not move. The stage pair is constant, because a stage holds at most
//! one chunk, and the stage at the refused window bounds the stage at any narrower one. So the
//! widest w with P * w + F within the usable RAM is floor((usable - F) / P), and no search is
//! needed.
//!
//! Tests. The blob anchor test prints its refusal through `plan_text.zig`, so the tests import
//! that file. The production code never does.

const std = @import("std");
const limits = @import("../limits.zig");
const prop = @import("../utils/prop.zig");
const swap_stage = @import("swap_stage.zig");
const slot_cost = @import("slot_cost.zig");
const kv_plan = @import("kv_plan.zig");

const stageBytes = swap_stage.stageBytes;
const stageBytesAt = swap_stage.stageBytesAt;
const KvCostVector = slot_cost.KvCostVector;
const KvStructure = slot_cost.KvStructure;
const slotSpanBytes = slot_cost.slotSpanBytes;
const perSlotBytes = slot_cost.perSlotBytes;
const Caps = kv_plan.Caps;
const KvPlan = kv_plan.KvPlan;
const usable = kv_plan.usable;
const blobNeed = kv_plan.blobNeed;

// -- constants --------------------------------------------------------------

/// Ceiling on a declared per-layer weight byte count. A model at this ceiling on
/// every one of `limits.max_layers` layers still sums far inside a `u64`. The
/// head weights take the same ceiling, for the same reason.
const max_layer_weight_bytes: u64 = 1 << 40;

// -- types ------------------------------------------------------------------

/// One layer split. The host layers form the prefix `[0..host_layers)` and the
/// GPU layers form the suffix `[host_layers..n_layers)`, so the residual stream
/// crosses the host-device boundary once per token. `host_layers == n_layers` is the
/// pure CPU runner and `host_layers == 0` is the whole-model GPU runner.
pub const LayerSplit = struct {
    /// The host bytes one split implies, all of it anonymous memory. The
    /// vector takes nothing from Y. `planRam` refuses a split whose
    /// vector passes the usable RAM, and the stages hold zero bytes for a caller
    /// without residency.
    pub const Ram = struct {
        /// The KV plan splits Y before a layer split exists, so this planner carries both shares.
        blobs: u64,
        prefix: u64,
        /// `kv_host` under a second name, so the host ledger reads whole from
        /// one vector.
        host_kv: u64,
        /// Both swap stages at high water: one chunk of `limits.swap_stage_chunk_bytes` each, or
        /// one slot span when smaller. Zero without a residency pool.
        swap_stages: u64,
        /// The draft state of a CPU runner with drafting on, `HostRequest.drafts` at the window.
        drafts: u64 = 0,

        /// The anonymous host bytes the split uses: the figure the RAM
        /// check compares with the usable RAM. The sum saturates, because Y is
        /// an operator figure, and a saturated sum still refuses.
        pub fn hostBytes(self: Ram) u64 {
            return self.blobs +| self.prefix +| self.host_kv +| self.swap_stages +| self.drafts;
        }
    };

    host_layers: u32,
    n_layers: u32,
    /// Weight bytes of the GPU suffix, resident. Any GPU layer adds the final norm and lm_head.
    weight_resident: u64,
    kv_vram: u64,
    kv_host: u64,
    ram: Ram,
    /// The usable share of free RAM that bounds `ram`. Null from `planLayerSplit` or unknown RAM.
    ram_usable: ?u64,
    logits: u64,
    scratch: u64,
    n_slots: u32,
    window: u32,

    /// The device bytes this split reserves. A pure CPU split holds no
    /// device context, so it reserves none, exactly as `pinned` does.
    pub fn vramBytes(self: LayerSplit) u64 {
        if (self.n_layers <= self.host_layers) return 0;
        return self.weight_resident + self.kv_vram + self.logits + self.scratch;
    }

    /// The split with the host vector of its RAM plan. The planner checks
    /// no RAM, and every split plans its RAM through `planRam`, so the RAM plan
    /// carries the blobs that fit.
    pub fn withRamPlan(self: LayerSplit, q: RamPlan) LayerSplit {
        // The VRAM plan checks no RAM, and the RAM plan sizes the
        // same split, so every term but the blobs agrees.
        std.debug.assert(self.ram_usable == null);
        std.debug.assert(q.ram.host_kv == self.kv_host);
        std.debug.assert(q.ram.prefix == self.ram.prefix);
        std.debug.assert(q.ram.swap_stages == self.ram.swap_stages);

        // Only a derived blob share differs, and an unset flag carries none.
        if (q.ram.blobs != self.ram.blobs) std.debug.assert(self.ram.blobs == 0);

        var plan = self;
        plan.ram = q.ram;
        plan.ram_usable = q.usable;
        return plan;
    }
};

/// What a pinned split costs, against what the device budget allows.
pub const LayerSplitNeed = struct {
    vram_bytes: u64,
    usable: u64,
};

/// The value of `--gpu-layers` on every command that takes it. A count pins the
/// GPU layers, counted from the top. `auto` gives the layer split planner a null
/// pin, so the widest GPU suffix the live budget holds wins.
pub const GpuLayers = union(enum) {
    auto,
    count: u32,

    /// The exact lower-case word `auto`, or a decimal `u32` count. Any other
    /// text is null, and the parse site names the flag in its refusal.
    pub fn parse(raw: []const u8) ?GpuLayers {
        if (std.mem.eql(u8, raw, "auto")) return .auto;
        const n = std.fmt.parseInt(u32, raw, 10) catch return null;
        return .{ .count = n };
    }

    /// The flag parser of `cli/args.zig` reads these three declarations: the
    /// parse, the value placeholder of the help, and the words of the refusal.
    pub const parseFlag = parse;
    pub const flag_value = "N|auto";
    pub const flag_choices = "a count or auto";

    /// The pin the planner takes. Null asks the planner for the auto split.
    pub fn pin(self: GpuLayers) ?u32 {
        return switch (self) {
            .auto => null,
            .count => |n| n,
        };
    }

    /// True only for `--gpu-layers 0`, the all-host pin that takes the CPU
    /// placement with no device context.
    pub fn isZeroCount(self: GpuLayers) bool {
        return switch (self) {
            .auto => false,
            .count => |n| n == 0,
        };
    }
};

/// The host side of one layer split request: the vector terms the split does
/// not set. The free RAM is not part of it, because only `planRam` checks it.
pub const HostRequest = struct {
    /// The Y split the KV plan already ran. It goes into the host vector, so
    /// one value states the whole host ledger.
    ram_split: KvPlan.Ram,
    /// True for a caller with a residency pool, the only one that grows the two swap stages.
    residency: bool,
    /// The draft state of a CPU runner with drafting on. Zero for every other runner.
    drafts: DraftCost = .{},
};

/// The host bytes of the draft state of a CPU runner with drafting on: the KV region of the
/// next-token block, and the buffers of a verify run and of a draft step. `kv_cost.draftCost`
/// sizes it from the card, and the runner allocates the same bytes.
pub const DraftCost = struct {
    /// The KV bytes that one token adds to the block region of one slot.
    kv_bytes_per_token: u64 = 0,
    /// The bytes that the window does not move: the draft slabs, the kept inputs, the hidden
    /// rows, the logits rows of the draft rows, and the output rows of a draft step.
    fixed: u64 = 0,

    /// The bytes of `n_slots` slots at `window` positions.
    pub fn bytesAt(self: DraftCost, n_slots: u32, window: u32) u64 {
        std.debug.assert(n_slots >= 1);

        return @as(u64, n_slots) * window * self.kv_bytes_per_token + self.fixed;
    }
};

/// The figures a RAM refusal names, at the split the planner took. The byte
/// fields hold whole bytes, and the text prints them in MiB.
pub const RamRefusal = struct {
    /// The anonymous host bytes the placement needs: the sum of the four tiers.
    need: u64,
    /// `MemAvailable` at boot, and its usable share.
    free: u64,
    usable: u64,
    host_kv: u64,
    swap_stages: u64,
    blobs: u64,
    prefix: u64,
    drafts: u64 = 0,
    n_slots: u32,
    window: u32,
    gpu_layers: u32,
    n_layers: u32,
    residency: bool,
    /// The widest window the usable RAM holds at the same split and the same
    /// Y split. Null when no window at or over the window floor fits.
    fit: ?u32,
};

/// The blob tier of one boot. The three cases are different states, so one
/// integer must not carry them.
pub const BlobTier = union(enum) {
    /// No session can be evicted, so no blob exists.
    absent,
    /// `--kv-ram` is unset and the free RAM is unknown, so nothing sizes the
    /// need and the ledger enforces nothing.
    unenforced,
    /// The ledger enforces this many bytes. Zero bytes is a real budget that
    /// refuses every eviction.
    bounded: u64,

    /// The ledger budget of the residency pool. An absent tier enforces zero,
    /// because no eviction is reachable. Null enforces nothing.
    pub fn budget(self: BlobTier) ?u64 {
        return switch (self) {
            .absent => 0,
            .unenforced => null,
            .bounded => |bytes| bytes,
        };
    }
};

/// The host RAM plan of one serve placement at one split: the vector, its tier, and
/// the blob figures the boot lines print. The byte fields hold whole bytes.
pub const RamPlan = struct {
    ram: LayerSplit.Ram,
    /// The usable share of the free RAM. Null when the free RAM is unknown.
    usable: ?u64,
    tier: BlobTier,
    /// One slot of the whole model at the window: the largest blob one
    /// evicted session holds.
    blob: u64,
    /// The provable blob need, `(evictable + 1) * blob`, or zero when no session can be evicted.
    /// The extra blob exists because a swap holds the evicted and the restored blob at once.
    need: u64,
    /// The sessions the slots cannot hold.
    evictable: u32,
};

/// The figures a blob refusal names. The byte fields hold whole bytes, and the
/// text prints them in MiB.
pub const BlobRefusal = struct {
    need: u64,
    /// The usable RAM that the rest of the vector leaves for blobs.
    left: u64,
    blob: u64,
    n_logical: u32,
    n_slots: u32,
    window: u32,
    /// The widest window whose whole vector, blobs included, fits the usable
    /// RAM. Null when no window at or over the window floor fits.
    fit_window: ?u32,
    /// The most logical sessions whose blobs fit beside the rest. Null when none fit.
    fit_sessions: ?u32,
};

// -- api --------------------------------------------------------------------

/// Plan the layer split against a resolved KV structure. A null `gpu_layers` follows the budget. A
/// pin that the budget cannot hold, or a GPU range without a KV layer, is a refusal. It reads no
/// RAM and no `caps.weights`. `head_bytes` is the final norm plus the lm_head.
pub fn planLayerSplit(
    caps: Caps,
    weights: []const u64,
    head_bytes: u64,
    kv: KvStructure,
    host: HostRequest,
    gpu_layers: ?u32,
) error{ WeightsVramBudgetTooSmall, NoKvLayerInRange }!LayerSplit {
    // Check the weights and the KV structure.
    std.debug.assert(weights.len >= 1);
    std.debug.assert(weights.len <= limits.max_layers);

    // These ceilings keep every byte product below inside a `u64`.
    for (weights) |w| {
        std.debug.assert(w <= max_layer_weight_bytes);
    }

    std.debug.assert(head_bytes <= max_layer_weight_bytes);
    std.debug.assert(kv.n_slots >= 1);
    std.debug.assert(kv.n_slots <= limits.max_vram_slots);
    std.debug.assert(kv.window >= 1);
    std.debug.assert(kv.window <= limits.max_model_ctx);
    // Two per-layer vectors describe one stack, and neither side trusts the other.
    std.debug.assert(kv.costs.n_layers == weights.len);
    // The whole-model sums fire the cost ceilings that bound every byte product below.
    const whole = kv.costs.total();

    // Choose the split, and refuse a pin that the budget cannot hold.
    const n_layers: u32 = @intCast(weights.len);
    if (gpu_layers) |g| std.debug.assert(g <= n_layers);

    const split = if (gpu_layers) |g| n_layers - g else autoSplit(caps, weights, head_bytes, kv);
    if (split < n_layers and !suffixHoldsKv(kv.costs, split)) {
        // The auto scan never lands on such a range, so only a pinned count reaches here.
        std.debug.assert(gpu_layers != null);

        return error.NoKvLayerInRange;
    }

    if (!layerSplitFits(caps, weights, head_bytes, kv, split)) {
        // Only a pinned count reaches here. The auto scan stops on a feasible
        // split, and the pure CPU split is feasible under any budget.
        std.debug.assert(gpu_layers != null);

        return error.WeightsVramBudgetTooSmall;
    }

    // Size both sides of the split. The pure CPU split carries no head bytes.
    const head_resident: u64 = if (split < n_layers) head_bytes else 0;
    const plan: LayerSplit = .{
        .host_layers = split,
        .n_layers = n_layers,
        .weight_resident = suffixWeights(weights, split) + head_resident,
        .kv_vram = kvVramBytes(kv, split),
        .kv_host = kvHostBytes(kv, split),
        .ram = ramAt(kv, split, n_layers, host),
        .ram_usable = null,
        .logits = caps.logits,
        .scratch = caps.scratch,
        .n_slots = kv.n_slots,
        .window = kv.window,
    };

    // Check the plan against the budget and the KV structure.
    std.debug.assert(plan.vramBytes() <= usable(caps));
    // One contiguous split covers the model exactly once.
    std.debug.assert(plan.host_layers <= plan.n_layers);
    // The split moves KV cost between the two ledgers and creates none.
    std.debug.assert(plan.kv_vram + plan.kv_host ==
        @as(u64, kv.n_slots) * perSlotBytes(whole, kv.window));
    // Each degenerate split empties the ledger it leaves behind.
    if (plan.host_layers == 0) std.debug.assert(plan.kv_host == 0);
    if (plan.host_layers == plan.n_layers) std.debug.assert(plan.kv_vram == 0);

    // The KV structure and the caps reservations pass through unchanged.
    std.debug.assert(plan.n_slots == kv.n_slots);
    std.debug.assert(plan.window == kv.window);
    std.debug.assert(plan.logits == caps.logits);
    std.debug.assert(plan.scratch == caps.scratch);

    // Check the host vector. The KV plan ran the Y split, so the vector passes it through.
    std.debug.assert(plan.ram.blobs == host.ram_split.blobs);
    std.debug.assert(plan.ram.prefix == host.ram_split.prefix);
    // One host ledger under two names.
    std.debug.assert(plan.ram.host_kv == plan.kv_host);
    // With residency, the staging pair costs at most two chunks.
    if (host.residency) {
        std.debug.assert(
            plan.ram.swap_stages == 2 * stageBytes(slotSpanBytes(kv, split, n_layers)),
        );
        std.debug.assert(plan.ram.swap_stages <= 2 * limits.swap_stage_chunk_bytes);
        std.debug.assert(plan.ram.swap_stages * kv.n_slots <= 2 * plan.kv_vram);
    }

    if (!host.residency) std.debug.assert(plan.ram.swap_stages == 0);
    // The pure CPU placement holds no device suffix, so it stages nothing.
    if (plan.host_layers == plan.n_layers) std.debug.assert(plan.ram.swap_stages == 0);

    // Check the split against the pin or the auto rule.
    if (gpu_layers) |g| {
        // A pinned count is honored exactly, or refused above.
        std.debug.assert(plan.host_layers == n_layers - g);
    } else {
        // The auto split is feasible. A GPU suffix holds a KV layer, and no smaller split is
        // feasible, so the suffix is the widest the budget holds.
        std.debug.assert(layerSplitFits(caps, weights, head_bytes, kv, plan.host_layers));

        if (plan.host_layers > 0 and plan.host_layers < n_layers) {
            std.debug.assert(!layerSplitFits(caps, weights, head_bytes, kv, plan.host_layers - 1));
        }
    }

    return plan;
}

/// The VRAM bytes of a pinned `gpu_layers` count, as the planner sizes them. A refusal
/// message reads it, so no call site rebuilds the arithmetic that refused it.
pub fn layerSplitNeed(
    caps: Caps,
    weights: []const u64,
    head_bytes: u64,
    kv: KvStructure,
    gpu_layers: u32,
) LayerSplitNeed {
    std.debug.assert(weights.len >= 1);
    std.debug.assert(weights.len <= limits.max_layers);
    // The same pair validation the plan runs, because the need sizes the same
    // stack the plan refused.
    std.debug.assert(kv.costs.n_layers == weights.len);

    const whole = kv.costs.total();
    const n_layers: u32 = @intCast(weights.len);
    std.debug.assert(gpu_layers <= n_layers);
    // A suffix never needs more bytes than the whole model.
    std.debug.assert(slotSpanBytes(kv, n_layers - gpu_layers, n_layers) <=
        perSlotBytes(whole, kv.window));
    return .{
        .vram_bytes = vramBytesAt(caps, weights, head_bytes, kv, n_layers - gpu_layers),
        .usable = usable(caps),
    };
}

/// Plan the host RAM of one serve placement at split `k`. An unset blob share holds
/// `(evictable + 1)` blobs or refuses `error.BlobRamBudgetTooSmall`. A vector past the usable RAM
/// refuses `error.HostRamBudgetTooSmall`. Unknown `ram_free` skips both.
pub fn planRam(
    kv: KvStructure,
    k: u32,
    host: HostRequest,
    n_logical: u32,
    kv_ram_named: bool,
    ram_free: ?u64,
) error{ HostRamBudgetTooSmall, BlobRamBudgetTooSmall }!RamPlan {
    return planRamAt(
        kv,
        k,
        host,
        n_logical,
        kv_ram_named,
        ram_free,
        limits.swap_stage_chunk_bytes,
    );
}

/// The RAM refusal of a vector at split `k`, so no call site rebuilds the refusing arithmetic.
/// The caller states `ram_free`, and the blob share is the one `host.ram_split` carries.
pub fn ramRefusal(kv: KvStructure, k: u32, host: HostRequest, ram_free: u64) RamRefusal {
    // Size the vector at the split.
    const n_layers = kv.costs.n_layers;
    std.debug.assert(k <= n_layers);
    std.debug.assert(kv.n_slots >= 1);
    std.debug.assert(kv.window >= 1);
    const whole = kv.costs.total();
    const free = ram_free;
    const usable_ram = limits.ramUsable(free);
    const ram = ramAt(kv, k, n_layers, host);
    // The host KV never sizes more than every slot of the whole model.
    std.debug.assert(ram.host_kv <= @as(u64, kv.n_slots) * perSlotBytes(whole, kv.window));
    // Advise a window that fits. The advice keeps headroom, and the check stays exact.
    const fit = adviceFit(
        ramFitWindow(
            kv,
            k,
            0,
            host.drafts,
            ram.swap_stages +| ram.blobs +| ram.prefix,
            adviceUsable(usable_ram),
        ),
    );
    // A refused window passes the usable RAM, so the fit sits under it.
    if (ram.hostBytes() > usable_ram) {
        if (fit) |f| std.debug.assert(f < kv.window);
    }

    return .{
        .need = ram.hostBytes(),
        .free = free,
        .usable = usable_ram,
        .host_kv = ram.host_kv,
        .swap_stages = ram.swap_stages,
        .blobs = ram.blobs,
        .prefix = ram.prefix,
        .drafts = ram.drafts,
        .n_slots = kv.n_slots,
        .window = kv.window,
        .gpu_layers = n_layers - k,
        .n_layers = n_layers,
        .residency = host.residency,
        .fit = fit,
    };
}

/// The blob refusal of an unset `--kv-ram` at split `k`: the need, what the
/// rest of the vector leaves, and both fits. The caller states the free RAM.
pub fn blobRefusal(
    kv: KvStructure,
    k: u32,
    host: HostRequest,
    n_logical: u32,
    ram_free: u64,
) BlobRefusal {
    return blobRefusalAt(kv, k, host, n_logical, ram_free, limits.swap_stage_chunk_bytes);
}

// -- helpers: layer split ---------------------------------------------------

/// The weight bytes of the GPU suffix `[k..n_layers)`.
fn suffixWeights(weights: []const u64, k: u32) u64 {
    var total: u64 = 0;
    for (weights[@min(k, weights.len)..]) |w| {
        total += w;
    }

    return total;
}

fn kvVramBytes(kv: KvStructure, k: u32) u64 {
    return @as(u64, kv.n_slots) * slotSpanBytes(kv, k, kv.costs.n_layers);
}

fn kvHostBytes(kv: KvStructure, k: u32) u64 {
    return @as(u64, kv.n_slots) * slotSpanBytes(kv, 0, k);
}

/// The device bytes one split uses. The pure CPU runner holds no device context and needs
/// nothing. Every other split runs the head on the device, so it needs `head_bytes` whole.
fn vramBytesAt(caps: Caps, weights: []const u64, head_bytes: u64, kv: KvStructure, k: u32) u64 {
    if (weights.len <= k) return 0;
    return suffixWeights(weights, k) + head_bytes + kvVramBytes(kv, k) +
        caps.logits + caps.scratch;
}

/// The preflight at one split. It reuses `usable`, so the usable share of the
/// driver keeps one home for both planners.
fn layerSplitFits(caps: Caps, weights: []const u64, head_bytes: u64, kv: KvStructure, k: u32) bool {
    return vramBytesAt(caps, weights, head_bytes, kv, k) <= usable(caps);
}

/// The least split the budget holds, so the GPU suffix is the widest. Weights and VRAM KV shrink
/// as the split rises, so the first feasible split on an upward walk is best. The pure CPU split
/// uses nothing, so the walk always ends on a feasible split.
fn autoSplit(caps: Caps, weights: []const u64, head_bytes: u64, kv: KvStructure) u32 {
    const n_layers: u32 = @intCast(weights.len);
    var k: u32 = 0;
    while (k < n_layers) : (k += 1) {
        if (!layerSplitFits(caps, weights, head_bytes, kv, k)) continue;

        // A GPU range without a KV layer is refused, and every narrower range lacks one too. So
        // the widest range that fits without one leaves every layer on the host.
        return if (suffixHoldsKv(kv.costs, k)) k else n_layers;
    }

    return n_layers;
}

/// True when a layer of `[from, L)` holds KV rows.
fn suffixHoldsKv(costs: KvCostVector, from: u32) bool {
    std.debug.assert(from < costs.n_layers);

    for (costs.layers()[from..]) |entry| {
        if (entry.kv_bytes_per_token > 0) return true;
    }

    return false;
}

// -- helpers: host ram ------------------------------------------------------

/// `planRam` at an explicit stage chunk. The shipped `planRam` takes
/// `limits.swap_stage_chunk_bytes`, and a test replays the split proofs
/// at the chunk they state.
fn planRamAt(
    kv: KvStructure,
    k: u32,
    host: HostRequest,
    n_logical: u32,
    kv_ram_named: bool,
    ram_free: ?u64,
    chunk: u64,
) error{ HostRamBudgetTooSmall, BlobRamBudgetTooSmall }!RamPlan {
    // Check the split and the sessions.
    const n_layers = kv.costs.n_layers;
    std.debug.assert(k <= n_layers);
    std.debug.assert(kv.n_slots >= 1);
    std.debug.assert(kv.n_slots <= limits.max_vram_slots);
    std.debug.assert(kv.window >= 1);
    std.debug.assert(n_logical >= 1);
    std.debug.assert(n_logical <= limits.max_logical_sessions);
    // Only a residency pool can evict a session.
    if (n_logical > kv.n_slots) std.debug.assert(host.residency);
    // An unset flag names no Y, so the KV plan split none into blobs.
    if (!kv_ram_named) std.debug.assert(host.ram_split.blobs == 0);

    // Size the blob tier: named, derived from the RAM left, or unenforced.
    const evictable = n_logical -| kv.n_slots;
    const blob = slotSpanBytes(kv, 0, n_layers);
    const need = blobNeed(n_logical, kv.n_slots, blob);
    const ram_cap: ?u64 = if (ram_free) |free| limits.ramUsable(free) else null;
    var ram = ramAtChunk(kv, k, n_layers, host, chunk);
    const tier: BlobTier = tier: {
        if (evictable == 0) break :tier .absent;
        if (kv_ram_named) break :tier .{ .bounded = ram.blobs };

        const ram_usable = ram_cap orelse break :tier .unenforced;
        if (fixedRam(ram) +| need > ram_usable) return error.BlobRamBudgetTooSmall;

        ram.blobs = need;
        break :tier .{ .bounded = need };
    };

    // Refuse a vector past the usable RAM.
    if (ram_cap) |ram_usable| {
        if (ram.hostBytes() > ram_usable) return error.HostRamBudgetTooSmall;
    }

    // Check the accepted RAM plan. It stays inside the usable RAM.
    if (ram_cap) |ram_usable| std.debug.assert(ram.hostBytes() <= ram_usable);
    // The stages need residency and a device suffix, and never pass two chunks.
    if (!host.residency) std.debug.assert(ram.swap_stages == 0);
    if (k == n_layers) std.debug.assert(ram.swap_stages == 0);

    std.debug.assert(ram.swap_stages <= 2 * chunk);
    switch (tier) {
        .absent => {
            std.debug.assert(evictable == 0);
            std.debug.assert(ram.blobs == 0);
        },
        .unenforced => {
            std.debug.assert(ram_cap == null);
            std.debug.assert(!kv_ram_named);
        },
        .bounded => |bytes| {
            std.debug.assert(evictable >= 1);
            std.debug.assert(bytes == ram.blobs);

            // A derived budget holds the need exactly. A named one holds at
            // most the need, because the Y split caps it there.
            if (!kv_ram_named) std.debug.assert(bytes == need);

            std.debug.assert(bytes <= need);
        },
    }

    return .{
        .ram = ram,
        .usable = ram_cap,
        .tier = tier,
        .blob = blob,
        .need = need,
        .evictable = evictable,
    };
}

/// `blobRefusal` at an explicit stage chunk.
fn blobRefusalAt(
    kv: KvStructure,
    k: u32,
    host: HostRequest,
    n_logical: u32,
    ram_free: u64,
    chunk: u64,
) BlobRefusal {
    // Check the split, then size the need against the RAM left.
    const n_layers = kv.costs.n_layers;
    std.debug.assert(host.ram_split.blobs == 0);
    std.debug.assert(k <= n_layers);
    std.debug.assert(n_logical > kv.n_slots);
    std.debug.assert(host.residency);
    const evictable = n_logical - kv.n_slots;
    const blob = slotSpanBytes(kv, 0, n_layers);
    // A refusal needs a blob to size, so the need is never zero here.
    std.debug.assert(blob >= 1);
    const need = blobNeed(n_logical, kv.n_slots, blob);
    const usable_ram = limits.ramUsable(ram_free);
    const ram = ramAtChunk(kv, k, n_layers, host, chunk);
    const fixed = fixedRam(ram);
    // The RAM plan refused exactly here.
    std.debug.assert(fixed +| need > usable_ram);
    const left = usable_ram -| fixed;

    // The largest evictable count `E` with `(E + 1)` blobs in the RAM left is `left / blob - 1`,
    // and it serves `n_slots + E` sessions. Both fits keep the headroom.
    const advice_usable = adviceUsable(usable_ram);
    const blobs_fit = (advice_usable -| fixed) / blob;
    const fit_sessions: ?u32 = if (blobs_fit >= 2) kv.n_slots + @as(
        u32,
        @intCast(blobs_fit - 1),
    ) else null;

    if (fit_sessions) |m| std.debug.assert(m < n_logical);

    // Advise the window that fits. The blobs grow with the window, and the stage pair does not.
    const fit_window = adviceFit(
        ramFitWindow(
            kv,
            k,
            evictable + 1,
            host.drafts,
            ram.swap_stages +| ram.prefix,
            advice_usable,
        ),
    );
    if (fit_window) |f| std.debug.assert(f < kv.window);

    return .{
        .need = need,
        .left = left,
        .blob = blob,
        .n_logical = n_logical,
        .n_slots = kv.n_slots,
        .window = kv.window,
        .fit_window = fit_window,
        .fit_sessions = fit_sessions,
    };
}

/// The host vector terms beside the blobs of an unset `--kv-ram`: the
/// prefix cache, the host KV, the stage pair, and the draft state.
fn fixedRam(ram: LayerSplit.Ram) u64 {
    return ram.prefix +| ram.host_kv +| ram.swap_stages +| ram.drafts;
}

/// The widest window the usable RAM holds at split `k`, the engine bound when no term grows with
/// the window. `constant` is the fixed term that the window does not move. The draft state grows
/// with the window by its block KV region.
fn ramFitWindow(
    kv: KvStructure,
    k: u32,
    blobs: u64,
    drafts: DraftCost,
    constant: u64,
    ram_usable: u64,
) ?u32 {
    std.debug.assert(k <= kv.costs.n_layers);
    std.debug.assert(blobs <= limits.max_logical_sessions + 1);

    var host_token: u64 = 0;
    var host_fixed: u64 = 0;
    for (kv.costs.entries[0..k]) |entry| {
        host_token += entry.kv_bytes_per_token;
        host_fixed += entry.fixed_bytes_per_slot;
    }

    const whole = kv.costs.total();
    const slot_token = host_token + drafts.kv_bytes_per_token;
    const per_position = @as(u64, kv.n_slots) * slot_token + blobs * whole.kv_bytes_per_token;
    const fixed = (@as(
        u64,
        kv.n_slots,
    ) * host_fixed + blobs * whole.fixed_state_bytes_per_slot) +| constant +| drafts.fixed;
    if (ram_usable < fixed) return null;
    // A host prefix of window layers alone holds the same bytes at every window.
    if (per_position == 0) return limits.max_model_ctx;

    const widest = (ram_usable - fixed) / per_position;
    if (widest < limits.min_kv_window) return null;

    // The engine bound caps a window that no request can name anyway.
    const fit: u32 = @intCast(@min(widest, limits.max_model_ctx));
    // The fit window stays inside the usable RAM.
    std.debug.assert(per_position * fit + fixed <= ram_usable);
    return fit;
}

/// The host vector of split `k`, the one home of the stage formula. Only a residency pool grows
/// the two swap stages. A stage holds one chunk at most, so the pair stops growing with the window.
fn ramAt(kv: KvStructure, k: u32, n_layers: u32, host: HostRequest) LayerSplit.Ram {
    return ramAtChunk(kv, k, n_layers, host, limits.swap_stage_chunk_bytes);
}

/// `ramAt` at an explicit stage chunk.
fn ramAtChunk(
    kv: KvStructure,
    k: u32,
    n_layers: u32,
    host: HostRequest,
    chunk: u64,
) LayerSplit.Ram {
    std.debug.assert(k <= n_layers);
    std.debug.assert(n_layers == kv.costs.n_layers);

    return .{
        .blobs = host.ram_split.blobs,
        .prefix = host.ram_split.prefix,
        .host_kv = kvHostBytes(kv, k),
        .swap_stages = if (host.residency) 2 * stageBytesAt(
            chunk,
            slotSpanBytes(kv, k, n_layers),
        ) else 0,
        .drafts = host.drafts.bytesAt(kv.n_slots, kv.window),
    };
}

/// The usable RAM a printed fit is computed against. Free RAM moves between two
/// boots, so the advice keeps `limits.ram_fit_headroom_bytes` back.
fn adviceUsable(ram_usable: u64) u64 {
    return ram_usable -| limits.ram_fit_headroom_bytes;
}

/// A printed window fit in whole granules, the unit a default window takes. A
/// fit under the window floor prints no window.
fn adviceFit(exact: ?u32) ?u32 {
    const fit = exact orelse return null;
    const floored: u32 = @intCast(limits.floorToGranule(fit));
    if (floored < limits.min_kv_window) return null;

    std.debug.assert(floored <= fit);
    return floored;
}

// -- tests ------------------------------------------------------------------

const test_anchors = @import("test_anchors.zig");
const plan_text = @import("plan_text.zig");
const llama8bCaps = test_anchors.llama8bCaps;
const qwen2bCosts = test_anchors.qwen2bCosts;
const ramAnchorKv = test_anchors.ramAnchorKv;
const inkling2MiniCosts = test_anchors.inkling2MiniCosts;
const blob_refusal_text_max = plan_text.blob_refusal_text_max;
const formatBlobRefusal = plan_text.formatBlobRefusal;

test "GpuLayers: parse takes auto or a decimal u32 and nothing else, pin and isZeroCount follow" {
    const Case = struct { raw: []const u8, want: ?GpuLayers, pin: ?u32 = null, zero: bool = false };
    const u32_max = std.math.maxInt(u32);
    const cases = [_]Case{
        .{ .raw = "auto", .want = .auto },
        .{ .raw = "0", .want = .{ .count = 0 }, .pin = 0, .zero = true },
        .{ .raw = "1", .want = .{ .count = 1 }, .pin = 1 },
        .{ .raw = "12", .want = .{ .count = 12 }, .pin = 12 },
        .{ .raw = "17", .want = .{ .count = 17 }, .pin = 17 },
        .{ .raw = "4294967295", .want = .{ .count = u32_max }, .pin = u32_max },
        // One past the `u32` ceiling is a refusal, not a wrap.
        .{ .raw = "4294967296", .want = null },
        .{ .raw = "", .want = null },
        .{ .raw = "x", .want = null },
        .{ .raw = "-1", .want = null },
        .{ .raw = "auto2", .want = null },
        .{ .raw = "AUTO", .want = null },
    };
    for (cases) |c| {
        errdefer std.debug.print("GpuLayers case: {s}\n", .{c.raw});

        try std.testing.expectEqual(c.want, GpuLayers.parse(c.raw));
        const parsed = c.want orelse continue;
        try std.testing.expectEqual(c.pin, GpuLayers.pin(parsed));
        try std.testing.expectEqual(c.zero, GpuLayers.isZeroCount(parsed));
    }
}

// A shared split fixture: 32 layers of 1000 weight bytes, one slot at a 100-token window, and
// 10 KV bytes per layer per token. The device bytes at split `k` is `2000 * (32 - k)`.
const anchor_weights = [_]u64{1000} ** 32;
const anchor_kv: KvStructure = .{
    .n_slots = 1,
    .window = 100,
    .costs = KvCostVector.uniform(32, 10),
};

const no_ram_split: KvPlan.Ram = .{ .blobs = 0, .prefix = 0 };

/// The host request of a serve caller that sizes both stages, with the RAM check off.
const unchecked_serve: HostRequest = .{ .ram_split = no_ram_split, .residency = true };

/// The layer split planner reads neither default window, so the fixture pins both
/// at the window floor.
fn anchorCaps(vram_free: u64) Caps {
    return .{
        .vram_free = vram_free,
        .weights = 0,
        .logits = 0,
        .model_ctx = 4096,
        .serve_default = limits.min_kv_window,
        .default_ceil = limits.min_kv_window,
    };
}

/// A non-uniform fixture: layer `i` holds `10 + 2 * i` bytes a token, and
/// every third layer holds a 500-byte slab instead. Both columns therefore vary
/// by layer, which a uniform size cannot reproduce at any split.
fn rampCosts(n_layers: u32) KvCostVector {
    var costs = KvCostVector.uniform(n_layers, 0);
    var i: u32 = 0;
    while (i < n_layers) : (i += 1) {
        if (i % 3 == 2) {
            costs.set(i, 0, 500);
        } else {
            costs.set(i, 10 + 2 * @as(u64, i), 0);
        }
    }

    return costs;
}

/// Every entry of `costs` at half size, in both columns. The ramp fixture
/// halves exactly, so this states a pointwise-smaller vector with no rounding.
fn halfCosts(costs: KvCostVector) KvCostVector {
    var out = KvCostVector.uniform(costs.n_layers, 0);
    var i: u32 = 0;
    while (i < costs.n_layers) : (i += 1) {
        const entry = costs.entries[i];
        std.debug.assert(entry.kv_bytes_per_token % 2 == 0);
        std.debug.assert(entry.fixed_bytes_per_slot % 2 == 0);
        out.set(
            i,
            @as(u64, entry.kv_bytes_per_token) / 2,
            @as(u64, entry.fixed_bytes_per_slot) / 2,
        );
    }

    return out;
}

test "planLayerSplit: the three split anchors" {
    // 56000 free bytes give 49000 usable. The suffix `[8..32)` uses
    // `2000 * 24 = 48000` and fits. The suffix `[7..32)` uses
    // `2000 * 25 = 50000` and does not.
    const tight = try planLayerSplit(
        anchorCaps(56_000),
        &anchor_weights,
        0,
        anchor_kv,
        unchecked_serve,
        null,
    );
    try std.testing.expectEqual(@as(u32, 8), tight.host_layers);
    try std.testing.expectEqual(@as(u64, 24_000), tight.weight_resident);
    try std.testing.expectEqual(@as(u64, 24_000), tight.kv_vram);
    try std.testing.expectEqual(@as(u64, 8_000), tight.kv_host);

    // A pinned 32 GPU layers asks for `k = 0`, which uses `2000 * 32 = 64000`
    // against the same 49000 usable, so the planner refuses.
    try std.testing.expectError(error.WeightsVramBudgetTooSmall, planLayerSplit(
        anchorCaps(56_000),
        &anchor_weights,
        0,
        anchor_kv,
        unchecked_serve,
        32,
    ));

    // 80000 free bytes give 70000 usable, which holds `2000 * 32 = 64000` whole.
    const roomy = try planLayerSplit(
        anchorCaps(80_000),
        &anchor_weights,
        0,
        anchor_kv,
        unchecked_serve,
        null,
    );
    try std.testing.expectEqual(@as(u32, 0), roomy.host_layers);
    try std.testing.expectEqual(@as(u64, 32_000), roomy.weight_resident);
    try std.testing.expectEqual(@as(u64, 0), roomy.kv_host);
}

test "planLayerSplit: the translation-layer entry takes three quarters of the budget" {
    // 56000 free bytes give 42000 usable. The suffix `[11..32)` uses `2000 * 21 = 42000` and
    // fits. The suffix `[10..32)` uses 44000 and does not.
    var caps = anchorCaps(56_000);
    caps.driver = .vulkan_on_d3d12;
    const plan = try planLayerSplit(caps, &anchor_weights, 0, anchor_kv, unchecked_serve, null);
    try std.testing.expectEqual(@as(u32, 11), plan.host_layers);
}

// The RAM anchors: Llama-3.1-8B Q8_0 at a 131072-token window and one slot.
// Every one of the 32 layers holds 231768064 weight bytes and counts 4096 f16
// KV bytes a token, and the head holds 558186496 bytes. The device has 15 GiB
// free and the host has 22 GiB free, which leaves 20669530112 usable bytes.
const ram_anchor_weights = [_]u64{231_768_064} ** 32;
const ram_anchor_head: u64 = 558_186_496;
const ram_anchor_free: u64 = 23_622_320_128;

fn ramAnchorCaps() Caps {
    return .{
        .vram_free = 16_106_127_360,
        .weights = 0,
        .logits = 513_024,
        .scratch = 0,
        .model_ctx = 131_072,
        .serve_default = limits.min_kv_window,
        .default_ceil = limits.min_kv_window,
    };
}

test "planRam: the RAM anchors, a run and a serve that fit, and a small host that refuses" {
    const caps = ramAnchorCaps();
    try std.testing.expectEqual(@as(u64, 20_669_530_112), limits.ramUsable(ram_anchor_free));
    // The VRAM planner picks the split and checks no RAM. The RAM plan then
    // accepts or refuses that split.
    const vram_host: HostRequest = .{ .ram_split = no_ram_split, .residency = false };
    const vram = try planLayerSplit(
        caps,
        &ram_anchor_weights,
        ram_anchor_head,
        ramAnchorKv(131_072),
        vram_host,
        null,
    );
    try std.testing.expectEqual(@as(u32, 15), vram.host_layers);
    try std.testing.expectEqual(@as(?u64, null), vram.ram_usable);

    // The run placement: the stages hold zero bytes, and the host KV alone is the
    // need.
    const run_host: HostRequest = .{ .ram_split = no_ram_split, .residency = false };
    const run = try planRam(
        ramAnchorKv(131_072),
        vram.host_layers,
        run_host,
        1,
        false,
        ram_anchor_free,
    );
    try std.testing.expectEqual(@as(u64, 8_053_063_680), run.ram.host_kv);
    try std.testing.expectEqual(@as(u64, 0), run.ram.swap_stages);
    try std.testing.expectEqual(@as(u64, 8_053_063_680), run.ram.hostBytes());
    try std.testing.expectEqual(@as(?u64, 20_669_530_112), run.usable);
    const run_plan = vram.withRamPlan(run);
    try std.testing.expectEqual(@as(?u64, 20_669_530_112), run_plan.ram_usable);

    // The serve placement: two 256 MiB chunks replace two 8704 MiB device
    // halves, so the 1 GiB prefix and the stage pair fit beside the host KV.
    const serve_host: HostRequest = .{
        .ram_split = .{ .blobs = 0, .prefix = 1_073_741_824 },
        .residency = true,
    };
    const serve = try planRam(ramAnchorKv(131_072), 15, serve_host, 1, false, ram_anchor_free);
    try std.testing.expectEqual(@as(u64, 2 * limits.swap_stage_chunk_bytes), serve.ram.swap_stages);
    try std.testing.expectEqual(
        @as(u64, 8_053_063_680 + 536_870_912 + 1_073_741_824),
        serve.ram.hostBytes(),
    );

    // A host with 8 GiB free: 7168 MiB usable. The constant stage pair
    // and the prefix leave 5632 MiB for 61440 host bytes a position, which
    // holds 96119 positions, and one more refuses. The printed fit keeps
    // 128 MiB of headroom and whole granules: 5504 MiB holds 93934, so
    // 93696.
    const small = serve_host;
    const small_free: u64 = 8 << 30;
    try std.testing.expectError(
        error.HostRamBudgetTooSmall,
        planRam(ramAnchorKv(131_072), 15, small, 1, false, small_free),
    );
    const refusal = ramRefusal(ramAnchorKv(131_072), 15, small, small_free);
    try std.testing.expectEqual(@as(u64, 8_053_063_680), refusal.host_kv);
    try std.testing.expectEqual(@as(u64, 536_870_912), refusal.swap_stages);
    try std.testing.expectEqual(@as(u64, 9_663_676_416), refusal.need);
    try std.testing.expectEqual(@as(u64, 7_516_192_768), refusal.usable);
    try std.testing.expectEqual(@as(u32, 17), refusal.gpu_layers);
    try std.testing.expectEqual(@as(u32, 32), refusal.n_layers);
    try std.testing.expectEqual(@as(?u32, 93_696), refusal.fit);
    const advised = try planRam(ramAnchorKv(93_696), 15, small, 1, false, small_free);
    try std.testing.expectEqual(@as(u64, 7_367_294_976), advised.ram.hostBytes());
    // The check stays exact at the edge.
    const edge = try planRam(ramAnchorKv(96_119), 15, small, 1, false, small_free);
    try std.testing.expectEqual(@as(u64, 7_516_164_096), edge.ram.hostBytes());
    try std.testing.expectError(
        error.HostRamBudgetTooSmall,
        planRam(ramAnchorKv(96_120), 15, small, 1, false, small_free),
    );
    try std.testing.expectEqual(
        @as(u64, 7_516_225_536),
        ramRefusal(ramAnchorKv(96_120), 15, small, small_free).need,
    );

    // With an unknown free RAM, the RAM plan keeps the refused vector.
    const open = try planRam(ramAnchorKv(131_072), 15, small, 1, false, null);
    try std.testing.expectEqual(@as(u64, 9_663_676_416), open.ram.hostBytes());
    try std.testing.expectEqual(@as(?u64, null), open.usable);
}

// The blob anchors use these figures, in MiB: 32 layers of 512 MiB a slot at
// 131072 positions, 15 host layers, a 1024 MiB prefix, a 64 MiB chunk, and
// 19712 MiB usable. One blob is 16384 MiB.
const blob_anchor_prefix: KvPlan.Ram = .{ .blobs = 0, .prefix = 1 << 30 };

/// This host holds a pool exactly when a session is evictable. A serve pool
/// also sizes the stages with no evictable session, because it snapshots
/// prefixes through them.
fn blobAnchorHost(n_logical: u32) HostRequest {
    return .{ .ram_split = blob_anchor_prefix, .residency = n_logical > 1 };
}

test "planRam: the blob anchors, E = 0 needs 8704 MiB and E = 1 refuses with both fits" {
    const mib: u64 = 1 << 20;
    // The anchors state a 64 MiB chunk, so this test replays them at it.
    const model_chunk: u64 = 64 << 20;
    const kv = ramAnchorKv(131_072);
    const lone = try planRamAt(kv, 15, blobAnchorHost(1), 1, false, ram_anchor_free, model_chunk);
    try std.testing.expectEqual(BlobTier.absent, lone.tier);
    try std.testing.expectEqual(@as(u64, 0), lone.ram.blobs);
    try std.testing.expectEqual(@as(u64, 0), lone.ram.swap_stages);
    try std.testing.expectEqual(8704 * mib, lone.ram.hostBytes());
    try std.testing.expectEqual(16_384 * mib, lone.blob);
    try std.testing.expectEqual(@as(u64, 0), lone.need);
    // A serve pool snapshots prefixes through the stages at any session count,
    // so the same boot with a pool needs the stage pair as well.
    var pooled = blobAnchorHost(1);
    pooled.residency = true;
    const served = try planRamAt(kv, 15, pooled, 1, false, ram_anchor_free, model_chunk);
    try std.testing.expectEqual(BlobTier.absent, served.tier);
    try std.testing.expectEqual(8832 * mib, served.ram.hostBytes());

    try std.testing.expectError(
        error.BlobRamBudgetTooSmall,
        planRamAt(kv, 15, blobAnchorHost(2), 2, false, ram_anchor_free, model_chunk),
    );
    const r = blobRefusalAt(kv, 15, blobAnchorHost(2), 2, ram_anchor_free, model_chunk);
    try std.testing.expectEqual(32_768 * mib, r.need);
    try std.testing.expectEqual(10_880 * mib, r.left);
    try std.testing.expectEqual(16_384 * mib, r.blob);
    // host(w) = (15 + 2 * 32) * 4096 * w + 1152 MiB, so the widest w is
    // (19712 - 1152) MiB / 323584 bytes = 60143. The printed fit keeps 128 MiB
    // of headroom, 59729, in whole granules: 59648.
    try std.testing.expectEqual(
        @as(?u32, 60_143),
        ramFitWindow(kv, 15, 2, .{}, 1152 * mib, limits.ramUsable(ram_anchor_free)),
    );
    try std.testing.expectEqual(@as(?u32, 59_648), r.fit_window);
    // 10880 MiB holds no blob of 16384 MiB, so the text names the slot count.
    try std.testing.expectEqual(@as(?u32, null), r.fit_sessions);
    var buf: [blob_refusal_text_max]u8 = undefined;
    try std.testing.expectEqualStrings(
        "ram budget: the blob tier needs 32768 MiB of RAM, but the plan leaves only 10880 MiB." ++
            " One evicted session holds up to 16384 MiB. The plan serves 2 sessions on 1 " ++
            "slot at 131072 positions." ++
            " Use --max-seq 59648 or less. Or use --max-sessions 1.",
        formatBlobRefusal(&buf, r),
    );

    // The exact fit boots, and one more position refuses.
    const at_fit = try planRamAt(
        ramAnchorKv(60_143),
        15,
        blobAnchorHost(2),
        2,
        false,
        ram_anchor_free,
        model_chunk,
    );
    try std.testing.expectEqual(BlobTier{ .bounded = at_fit.need }, at_fit.tier);
    try std.testing.expect(at_fit.ram.hostBytes() <= limits.ramUsable(ram_anchor_free));
    try std.testing.expectError(
        error.BlobRamBudgetTooSmall,
        planRamAt(
            ramAnchorKv(60_144),
            15,
            blobAnchorHost(2),
            2,
            false,
            ram_anchor_free,
            model_chunk,
        ),
    );
}

test "planRam: the three tiers stay distinct, and a named budget stays as named" {
    const kv = ramAnchorKv(32_768);
    // One blob at 32768 positions is 4 GiB, and one evictable session needs two.
    const derived = try planRam(kv, 15, blobAnchorHost(2), 2, false, ram_anchor_free);
    try std.testing.expectEqual(BlobTier{ .bounded = 8 << 30 }, derived.tier);
    try std.testing.expectEqual(@as(u64, 8 << 30), derived.ram.blobs);
    try std.testing.expectEqual(@as(?u64, 8 << 30), derived.tier.budget());

    // An unknown free RAM leaves an unset flag unenforced, with no blob share.
    const open = try planRam(kv, 15, blobAnchorHost(2), 2, false, null);
    try std.testing.expectEqual(BlobTier.unenforced, open.tier);
    try std.testing.expectEqual(@as(?u64, null), open.tier.budget());
    try std.testing.expectEqual(@as(u64, 0), open.ram.blobs);
    try std.testing.expectEqual(@as(?u64, null), open.usable);

    // A named share below the need stays as named. The caller warns.
    var named = blobAnchorHost(2);
    named.ram_split.blobs = 1 << 30;
    const below = try planRam(kv, 15, named, 2, true, ram_anchor_free);
    try std.testing.expectEqual(BlobTier{ .bounded = 1 << 30 }, below.tier);
    try std.testing.expect(below.ram.blobs < below.need);

    // No evictable session is absent at any budget, and an absent tier
    // enforces zero bytes.
    const lone = try planRam(kv, 15, blobAnchorHost(1), 1, false, null);
    try std.testing.expectEqual(BlobTier.absent, lone.tier);
    try std.testing.expectEqual(@as(?u64, 0), lone.tier.budget());
    // A bounded tier of zero bytes is a budget, not the unenforced tier.
    try std.testing.expectEqual(@as(?u64, 0), (BlobTier{ .bounded = 0 }).budget());
}

test "planRam: the CPU end and the fused end are the two ends of one vector" {
    const kv = ramAnchorKv(4_096);
    const n_layers = kv.costs.n_layers;
    const whole_host = kvHostBytes(kv, n_layers);
    // The CPU placement holds every layer on the host and stages nothing.
    const cpu = try planRam(kv, n_layers, blobAnchorHost(2), 2, false, null);
    try std.testing.expectEqual(@as(u64, 0), cpu.ram.swap_stages);
    try std.testing.expectEqual(whole_host, cpu.ram.host_kv);
    // The fused placement holds no host KV and stages one chunk or one slot each way.
    const fused = try planRam(kv, 0, blobAnchorHost(2), 2, false, null);
    try std.testing.expectEqual(@as(u64, 0), fused.ram.host_kv);
    try std.testing.expectEqual(
        2 * stageBytes(slotSpanBytes(kv, 0, n_layers)),
        fused.ram.swap_stages,
    );
}

const RamPlanSweep = struct {
    bounded: u32 = 0,
    blob_refused: u32 = 0,
    window_fits: u32 = 0,
    session_fits: u32 = 0,
};

fn checkRamPlanSweep(sweep: *RamPlanSweep, seed: u64) anyerror!void {
    var prng = std.Random.DefaultPrng.init(seed);
    const random = prng.random();
    const stack = sweepStack(random, random.boolean());
    const n = stack.kv.costs.n_layers;
    const k = random.intRangeAtMost(u32, 0, n);
    const n_logical = random.intRangeAtMost(u32, 1, 3 * stack.kv.n_slots);
    const residency = n_logical > stack.kv.n_slots;
    const ram_free = random.intRangeAtMost(u64, 0, 1 << 36);
    const host: HostRequest = .{
        .ram_split = .{ .blobs = 0, .prefix = random.intRangeAtMost(u64, 0, 1 << 30) },
        .residency = residency,
    };
    const usable_ram = limits.ramUsable(ram_free);

    // The stage pair is the same at any window past the chunk, and at
    // most two chunks at every window.
    const stages = ramAt(stack.kv, k, n, host).swap_stages;
    try std.testing.expect(stages <= 2 * limits.swap_stage_chunk_bytes);
    var wide = stack.kv;
    wide.window = random.intRangeAtMost(u32, stack.kv.window, limits.max_model_ctx);
    const wide_stages = ramAt(wide, k, n, host).swap_stages;
    try std.testing.expect(wide_stages >= stages);
    if (stages == 2 * limits.swap_stage_chunk_bytes) {
        try std.testing.expectEqual(stages, wide_stages);
    }

    if (planRam(stack.kv, k, host, n_logical, false, ram_free)) |q| {
        try std.testing.expect(q.ram.hostBytes() <= usable_ram);
        switch (q.tier) {
            .absent => try std.testing.expect(!residency),
            .unenforced => unreachable,
            .bounded => |bytes| {
                sweep.bounded += 1;
                try std.testing.expectEqual(q.need, bytes);
                try std.testing.expectEqual(
                    @as(u64, n_logical - stack.kv.n_slots + 1) * q.blob,
                    bytes,
                );
            },
        }
    } else |err| {
        switch (err) {
            error.BlobRamBudgetTooSmall => {
                sweep.blob_refused += 1;
                try std.testing.expect(residency);
                const r = blobRefusal(stack.kv, k, host, n_logical, ram_free);
                try std.testing.expect(r.left < r.need);
                // Each printed fit boots, and it still boots after the free
                // RAM falls far enough to cut 64 MiB of usable RAM.
                const lower = ram_free -| lowered_free_bytes;
                try std.testing.expect(
                    usable_ram - limits.ramUsable(lower) >= 64 << 20 or lower == 0,
                );
                if (r.fit_window) |fit| {
                    sweep.window_fits += 1;
                    var narrow = stack.kv;
                    narrow.window = fit;
                    _ = try planRam(narrow, k, host, n_logical, false, ram_free);
                    _ = try planRam(narrow, k, host, n_logical, false, lower);
                }

                if (r.fit_sessions) |m| {
                    sweep.session_fits += 1;
                    var fewer = host;
                    fewer.residency = m > stack.kv.n_slots;
                    _ = try planRam(stack.kv, k, fewer, m, false, ram_free);
                    _ = try planRam(stack.kv, k, fewer, m, false, lower);
                }
            },
            // No blob is held, so only the rest of the vector refuses.
            error.HostRamBudgetTooSmall => try std.testing.expect(!residency),
        }
    }
}

test "planRam: over 2048 seeded stacks a derived need fits and a refusal has a reason" {
    var sweep: RamPlanSweep = .{};
    try prop.forAll(
        .{ .site = 0x5eed_0b10, .cases = 2048 },
        &sweep,
        u64,
        prop.genSeed(*RamPlanSweep),
        checkRamPlanSweep,
    );
    try std.testing.expect(sweep.bounded > 0);
    try std.testing.expect(sweep.blob_refused > 0);
    try std.testing.expect(sweep.window_fits > 0);
    try std.testing.expect(sweep.session_fits > 0);
}

/// A fall in free RAM that cuts at least 64 MiB of usable RAM: 74 MiB of free
/// RAM times 7/8 is 64.75 MiB. The printed fits keep 128 MiB of headroom, so
/// they still boot after it.
const lowered_free_bytes: u64 = 74 << 20;

test "ramFitWindow: the stage pair is a constant term, so the fit never moves with it" {
    const kv = ramAnchorKv(131_072);
    // The split proofs state a 64 MiB chunk, so the stage pair here is
    // their 128 MiB.
    const stages: u64 = 2 * (64 << 20);
    // On a host with 8 GiB free, only the host prefix grows with the window:
    // 15 layers of 4096 bytes.
    const usable_ram = limits.ramUsable(8 << 30);
    try std.testing.expectEqual(
        @as(?u32, 120_149),
        ramFitWindow(kv, 15, 0, .{}, stages, usable_ram),
    );
    // A larger constant lowers the fit by its bytes over the per-position
    // size, and adds no per-position term.
    try std.testing.expectEqual(
        @as(?u32, 102_673),
        ramFitWindow(kv, 15, 0, .{}, stages + (1 << 30), usable_ram),
    );
    // Two growing blobs add the whole model per position.
    try std.testing.expectEqual(
        @as(?u32, 60_143),
        ramFitWindow(kv, 15, 2, .{}, stages + (1 << 30), limits.ramUsable(ram_anchor_free)),
    );
    // A constant past the usable RAM holds no window.
    try std.testing.expectEqual(
        @as(?u32, null),
        ramFitWindow(kv, 15, 0, .{}, usable_ram + 1, usable_ram),
    );
}

test "ramFitWindow: a host prefix with no per-token term fits every window or none" {
    const kv: KvStructure = .{ .n_slots = 1, .window = 4_096, .costs = inkling2MiniCosts() };
    // Layers 0 to 4 hold one ring each and no KV a token.
    const prefix_fixed: u64 = 5 * 5_351_424;
    try std.testing.expectEqual(
        @as(?u32, limits.max_model_ctx),
        ramFitWindow(kv, 5, 0, .{}, 0, prefix_fixed),
    );
    try std.testing.expectEqual(
        @as(?u32, null),
        ramFitWindow(kv, 5, 0, .{}, 0, prefix_fixed - 1),
    );
    // Layer 5 is global, so a prefix of 6 layers grows by one row pair a position.
    const fixed_6 = prefix_fixed + 79_872;
    try std.testing.expectEqual(
        @as(?u32, 1_000),
        ramFitWindow(kv, 6, 0, .{}, 0, fixed_6 + 1_000 * 4_096),
    );
}

test "planLayerSplit: the auto split is maximal and monotone, and every plan conserves KV" {
    const layer_counts = [_]u32{ 1, 8, 32, limits.max_layers };
    // 33 budgets from zero to 160000 bytes. The grid is fixed, so a failure
    // replays.
    const step: u64 = 5_000;
    for (layer_counts) |n| {
        var table: [limits.max_layers]u64 = undefined;
        // A ramp, so a wrong suffix sum cannot pass by symmetry.
        for (table[0..n], 0..) |*w, i| {
            w.* = 1_000 + 100 * @as(u64, i);
        }

        const weights = table[0..n];
        const kv: KvStructure = .{
            .n_slots = 2,
            .window = 100,
            .costs = KvCostVector.uniform(n, 10),
        };
        const total_kv: u64 = @as(u64, kv.n_slots) * perSlotBytes(kv.costs.total(), kv.window);

        var previous_split: u32 = n;
        for (0..33) |i| {
            const caps = anchorCaps(@as(u64, @intCast(i)) * step);
            const plan = try planLayerSplit(caps, weights, 0, kv, unchecked_serve, null);
            try std.testing.expectEqual(n, plan.n_layers);
            try std.testing.expectEqual(total_kv, plan.kv_vram + plan.kv_host);
            try std.testing.expect(plan.vramBytes() <= usable(caps));
            try std.testing.expect(layerSplitFits(caps, weights, 0, kv, plan.host_layers));
            if (plan.host_layers > 0) {
                try std.testing.expect(!layerSplitFits(caps, weights, 0, kv, plan.host_layers - 1));
            }

            // A wider budget never moves a layer back to the host.
            try std.testing.expect(plan.host_layers <= previous_split);
            previous_split = plan.host_layers;

            // A pinned count lands on exactly its suffix, or refuses exactly
            // when that suffix does not fit.
            var g: u32 = 0;
            while (g <= n) : (g += 1) {
                const k = n - g;
                if (planLayerSplit(caps, weights, 0, kv, unchecked_serve, g)) |pin| {
                    try std.testing.expectEqual(k, pin.host_layers);
                    try std.testing.expect(layerSplitFits(caps, weights, 0, kv, k));
                    try std.testing.expectEqual(total_kv, pin.kv_vram + pin.kv_host);
                    try std.testing.expect(pin.vramBytes() <= usable(caps));
                } else |err| {
                    try std.testing.expectEqual(error.WeightsVramBudgetTooSmall, err);
                    try std.testing.expect(!layerSplitFits(caps, weights, 0, kv, k));
                }
            }
        }

        // A zero budget puts every layer on the host, and a roomy one puts none.
        const starved = try planLayerSplit(anchorCaps(0), weights, 0, kv, unchecked_serve, null);
        try std.testing.expectEqual(n, starved.host_layers);
        try std.testing.expectEqual(@as(u64, 0), starved.vramBytes());
        const roomy = try planLayerSplit(
            anchorCaps(1 << 30),
            weights,
            0,
            kv,
            unchecked_serve,
            null,
        );
        try std.testing.expectEqual(@as(u32, 0), roomy.host_layers);

        // The same grid on a ramp vector. A planner that multiplies one size by a layer count
        // moves the split here.
        const ramp: KvStructure = .{ .n_slots = 2, .window = 100, .costs = rampCosts(n) };
        const ramp_total: u64 = @as(u64, ramp.n_slots) * perSlotBytes(
            ramp.costs.total(),
            ramp.window,
        );
        var ramp_previous: u32 = n;
        for (0..33) |i| {
            const caps = anchorCaps(@as(u64, @intCast(i)) * step);
            const plan = try planLayerSplit(caps, weights, 0, ramp, unchecked_serve, null);
            try std.testing.expectEqual(ramp_total, plan.kv_vram + plan.kv_host);
            try std.testing.expect(plan.vramBytes() <= usable(caps));
            try std.testing.expect(layerSplitFits(caps, weights, 0, ramp, plan.host_layers));
            if (plan.host_layers > 0) {
                try std.testing.expect(
                    !layerSplitFits(caps, weights, 0, ramp, plan.host_layers - 1),
                );
            }

            try std.testing.expect(plan.host_layers <= ramp_previous);
            ramp_previous = plan.host_layers;
        }
    }
}

test "planLayerSplit: the KV structure and the caps reservations pass through" {
    var caps = anchorCaps(1 << 20);
    caps.weights = 9_999;
    caps.logits = 4_096;
    caps.scratch = 2_048;
    const kv: KvStructure = .{ .n_slots = 3, .window = 128, .costs = KvCostVector.uniform(32, 16) };
    const plan = try planLayerSplit(caps, &anchor_weights, 0, kv, unchecked_serve, null);
    try std.testing.expectEqual(@as(u64, 4_096), plan.logits);
    try std.testing.expectEqual(@as(u64, 2_048), plan.scratch);
    try std.testing.expectEqual(@as(u32, 3), plan.n_slots);
    try std.testing.expectEqual(@as(u32, 128), plan.window);
    try std.testing.expectEqual(@as(u32, 32), plan.n_layers);
    // The per-layer vector replaces the scalar weight total, so `caps.weights`
    // never reaches the plan.
    try std.testing.expectEqual(@as(u64, 32_000), plan.weight_resident);

    // A pure CPU placement reserves no device bytes, the way `pinned` does, and
    // the whole KV lands on the host ledger.
    const cpu = try planLayerSplit(
        anchorCaps(0),
        &anchor_weights,
        0,
        anchor_kv,
        unchecked_serve,
        0,
    );
    try std.testing.expectEqual(@as(u32, 32), cpu.host_layers);
    try std.testing.expectEqual(@as(u64, 0), cpu.weight_resident);
    try std.testing.expectEqual(@as(u64, 0), cpu.kv_vram);
    try std.testing.expectEqual(@as(u64, 32_000), cpu.kv_host);
    try std.testing.expectEqual(@as(u64, 0), cpu.vramBytes());
}

test "planLayerSplit: a GPU range without a KV layer is refused, and auto keeps it on the host" {
    // Layers 28 to 31 hold a recurrent slab of 1000 bytes and no KV, so every layer takes 2000
    // bytes, and a suffix of four layers or fewer holds no KV.
    var costs = KvCostVector.uniform(32, 10);
    var layer: u32 = 28;
    while (layer < 32) : (layer += 1) {
        costs.set(layer, 0, 1_000);
    }

    const kv: KvStructure = .{ .n_slots = 1, .window = 100, .costs = costs };
    const roomy = anchorCaps(1 << 20);
    try std.testing.expectError(
        error.NoKvLayerInRange,
        planLayerSplit(roomy, &anchor_weights, 0, kv, unchecked_serve, 4),
    );
    const five = try planLayerSplit(roomy, &anchor_weights, 0, kv, unchecked_serve, 5);
    try std.testing.expectEqual(@as(u32, 27), five.host_layers);

    // 9600 bytes give 8400 usable: four GPU layers (8000) and not five (10000). Those four hold no
    // KV, so the auto rule keeps every layer on the host. 12000 bytes hold five layers.
    const tail = try planLayerSplit(
        anchorCaps(9_600),
        &anchor_weights,
        0,
        kv,
        unchecked_serve,
        null,
    );
    try std.testing.expectEqual(@as(u32, 32), tail.host_layers);
    const wider = try planLayerSplit(
        anchorCaps(12_000),
        &anchor_weights,
        0,
        kv,
        unchecked_serve,
        null,
    );
    try std.testing.expectEqual(@as(u32, 27), wider.host_layers);
}

test "planLayerSplit: the head anchors, with the head bytes on the device" {
    // The same fixture under a 1500-byte head. The device bytes at split `k` is
    // `2000 * (32 - k) + 1500`, so 49000 usable holds `k = 9` (47500) and
    // refuses `k = 8` (49500).
    const head: u64 = 1_500;
    const auto = try planLayerSplit(
        anchorCaps(56_000),
        &anchor_weights,
        head,
        anchor_kv,
        unchecked_serve,
        null,
    );
    try std.testing.expectEqual(@as(u32, 9), auto.host_layers);
    try std.testing.expectEqual(@as(u64, 24_500), auto.weight_resident);
    try std.testing.expectEqual(@as(u64, 23_000), auto.kv_vram);
    try std.testing.expectEqual(@as(u64, 47_500), auto.vramBytes());

    // A pinned 24 GPU layers asks for `k = 8`, which the same budget refuses.
    try std.testing.expectError(error.WeightsVramBudgetTooSmall, planLayerSplit(
        anchorCaps(56_000),
        &anchor_weights,
        head,
        anchor_kv,
        unchecked_serve,
        24,
    ));

    // A pinned 23 GPU layers lands on `k = 9`: the 23000-byte suffix plus the
    // head.
    const narrow = try planLayerSplit(
        anchorCaps(56_000),
        &anchor_weights,
        head,
        anchor_kv,
        unchecked_serve,
        23,
    );
    try std.testing.expectEqual(@as(u32, 9), narrow.host_layers);
    try std.testing.expectEqual(@as(u64, 24_500), narrow.weight_resident);
}

test "planLayerSplit: the head bytes count exactly when a layer is resident" {
    const head: u64 = 4_000;
    // 33 budgets from zero to 160000 bytes. The grid is fixed, so a failure
    // replays.
    const step: u64 = 5_000;
    for (0..33) |i| {
        const caps = anchorCaps(@as(u64, @intCast(i)) * step);
        const plan = try planLayerSplit(
            caps,
            &anchor_weights,
            head,
            anchor_kv,
            unchecked_serve,
            null,
        );
        const suffix = suffixWeights(&anchor_weights, plan.host_layers);
        if (plan.host_layers < plan.n_layers) {
            try std.testing.expectEqual(suffix + head, plan.weight_resident);
        } else {
            try std.testing.expectEqual(suffix, plan.weight_resident);
            try std.testing.expectEqual(@as(u64, 0), plan.vramBytes());
        }

        try std.testing.expect(plan.vramBytes() <= usable(caps));
    }

    // Both sides of the boundary, pinned under a roomy budget: the whole-host
    // split needs no head bytes, and one GPU layer needs them whole.
    const host = try planLayerSplit(
        anchorCaps(1 << 30),
        &anchor_weights,
        head,
        anchor_kv,
        unchecked_serve,
        0,
    );
    try std.testing.expectEqual(@as(u64, 0), host.weight_resident);
    const one = try planLayerSplit(
        anchorCaps(1 << 30),
        &anchor_weights,
        head,
        anchor_kv,
        unchecked_serve,
        1,
    );
    try std.testing.expectEqual(@as(u64, 1_000) + head, one.weight_resident);
}

test "layerSplitNeed: the VRAM it names is the VRAM of the plan" {
    const head: u64 = 1_500;
    const caps = anchorCaps(56_000);
    const need = layerSplitNeed(caps, &anchor_weights, head, anchor_kv, 23);
    const plan = try planLayerSplit(caps, &anchor_weights, head, anchor_kv, unchecked_serve, 23);
    try std.testing.expectEqual(plan.vramBytes(), need.vram_bytes);
    try std.testing.expectEqual(@as(u64, 49_000), need.usable);
    try std.testing.expect(need.vram_bytes <= need.usable);

    // One layer wider refuses, and the need names both sides of the refusal.
    const over = layerSplitNeed(caps, &anchor_weights, head, anchor_kv, 24);
    try std.testing.expectEqual(@as(u64, 49_500), over.vram_bytes);
    try std.testing.expect(over.vram_bytes > over.usable);
    try std.testing.expectError(error.WeightsVramBudgetTooSmall, planLayerSplit(
        caps,
        &anchor_weights,
        head,
        anchor_kv,
        unchecked_serve,
        24,
    ));

    // The whole-host pin holds no device context, whatever the head costs.
    const none = layerSplitNeed(caps, &anchor_weights, head, anchor_kv, 0);
    try std.testing.expectEqual(@as(u64, 0), none.vram_bytes);
}

test "planLayerSplit: the RAM vector, and both staging buffers at high water" {
    // At `k = 8` the host holds `1 * 100 * 8 * 10 = 8000` bytes, one stage holds
    // `100 * 24 * 10 = 24000`, and the pair holds 48000.
    const tight = try planLayerSplit(
        anchorCaps(56_000),
        &anchor_weights,
        0,
        anchor_kv,
        unchecked_serve,
        null,
    );
    try std.testing.expectEqual(@as(u32, 8), tight.host_layers);
    try std.testing.expectEqual(@as(u64, 8_000), tight.ram.host_kv);
    try std.testing.expectEqual(@as(u64, 48_000), tight.ram.swap_stages);
    try std.testing.expectEqual(tight.kv_host, tight.ram.host_kv);

    // The anchor split passes through byte for byte.
    const carried = try planLayerSplit(anchorCaps(56_000), &anchor_weights, 0, anchor_kv, .{
        .ram_split = .{ .blobs = 384 << 20, .prefix = 128 << 20 },
        .residency = true,
    }, null);
    try std.testing.expectEqual(@as(u64, 384 << 20), carried.ram.blobs);
    try std.testing.expectEqual(@as(u64, 128 << 20), carried.ram.prefix);

    // The pure CPU placement holds no device suffix, so it stages nothing.
    const cpu = try planLayerSplit(
        anchorCaps(56_000),
        &anchor_weights,
        0,
        anchor_kv,
        unchecked_serve,
        0,
    );
    try std.testing.expectEqual(@as(u32, 32), cpu.host_layers);
    try std.testing.expectEqual(@as(u64, 0), cpu.ram.swap_stages);

    // 70000 usable bytes hold `k = 0`, where one stage holds the whole model's
    // 32000 KV bytes.
    const roomy = try planLayerSplit(
        anchorCaps(80_000),
        &anchor_weights,
        0,
        anchor_kv,
        unchecked_serve,
        null,
    );
    try std.testing.expectEqual(@as(u32, 0), roomy.host_layers);
    try std.testing.expectEqual(@as(u64, 2 * 32_000), roomy.ram.swap_stages);
    try std.testing.expectEqual(2 * roomy.kv_vram, roomy.ram.swap_stages * roomy.n_slots);

    // The swap-unit bridge figures: 4 layers, 3 rows, and 2 f32 per row give a
    // 24-byte region, so one layer's per-slot KV is 48 bytes, two device layers
    // hold 96, and the staging pair holds 192.
    const bridge_weights = [_]u64{100} ** 4;
    const bridge_kv: KvStructure = .{
        .n_slots = 1,
        .window = 3,
        .costs = KvCostVector.uniform(4, 16),
    };
    const bridge = try planLayerSplit(
        anchorCaps(1 << 20),
        &bridge_weights,
        0,
        bridge_kv,
        unchecked_serve,
        2,
    );
    try std.testing.expectEqual(@as(u64, 96), bridge.kv_vram);
    try std.testing.expectEqual(@as(u64, 96), bridge.kv_host);
    try std.testing.expectEqual(@as(u64, 192), bridge.ram.swap_stages);

    // The f16 companion of the same bridge: 2 elements per row at 2 bytes
    // halve the per-layer figure to 8, and every framing figure halves with it.
    const bridge_kv_f16: KvStructure = .{
        .n_slots = 1,
        .window = 3,
        .costs = KvCostVector.uniform(4, 8),
    };
    const bridge_half = try planLayerSplit(
        anchorCaps(1 << 20),
        &bridge_weights,
        0,
        bridge_kv_f16,
        unchecked_serve,
        2,
    );
    try std.testing.expectEqual(@as(u64, 48), bridge_half.kv_vram);
    try std.testing.expectEqual(@as(u64, 48), bridge_half.kv_host);
    try std.testing.expectEqual(@as(u64, 96), bridge_half.ram.swap_stages);
}

test "planLayerSplit: the RAM vector conserves the split and sizes the stages at every split" {
    const layer_counts = [_]u32{ 1, 8, 32, limits.max_layers };
    const split_ram: KvPlan.Ram = .{ .blobs = 7 << 20, .prefix = 3 << 20 };
    // 33 budgets from zero to 160000 bytes. The grid is fixed, so a failure
    // replays.
    const step: u64 = 5_000;
    for (layer_counts) |n| {
        var table: [limits.max_layers]u64 = undefined;
        // A ramp, so a wrong suffix sum cannot pass by symmetry.
        for (table[0..n], 0..) |*w, i| {
            w.* = 1_000 + 100 * @as(u64, i);
        }

        const weights = table[0..n];
        const kv: KvStructure = .{
            .n_slots = 2,
            .window = 100,
            .costs = KvCostVector.uniform(n, 10),
        };
        const total_kv: u64 = @as(u64, kv.n_slots) * perSlotBytes(kv.costs.total(), kv.window);

        for (0..33) |i| {
            const caps = anchorCaps(@as(u64, @intCast(i)) * step);
            var g: u32 = 0;
            while (g <= n) : (g += 1) {
                // A budget that refuses this pin gives nothing to check.
                const plan = planLayerSplit(
                    caps,
                    weights,
                    0,
                    kv,
                    .{ .ram_split = split_ram, .residency = true },
                    g,
                ) catch continue;
                try std.testing.expectEqual(split_ram.blobs, plan.ram.blobs);
                try std.testing.expectEqual(split_ram.prefix, plan.ram.prefix);
                try std.testing.expectEqual(plan.kv_host, plan.ram.host_kv);
                try std.testing.expectEqual(2 * plan.kv_vram, plan.ram.swap_stages * kv.n_slots);
                try std.testing.expect(plan.ram.swap_stages * kv.n_slots <= 2 * total_kv);
                if (plan.host_layers == 0) {
                    try std.testing.expectEqual(2 * total_kv, plan.ram.swap_stages * kv.n_slots);
                }

                if (plan.host_layers == n) {
                    try std.testing.expectEqual(@as(u64, 0), plan.ram.swap_stages);
                }
            }
        }
    }
}

test "planLayerSplit: the uniform vector reproduces the whole-model product at every split" {
    // The whole-model product is `n_slots * window * layers * kv_per_layer` at every split.
    // This grid replays that closed form field for field, so a drifted span sum fails here.
    const layer_counts = [_]u32{ 1, 8, 32, limits.max_layers };
    const windows = [_]u32{ 100, 512, 8_192 };
    const slot_counts = [_]u32{ 1, 2, 128 };
    const per_layer_costs = [_]u64{ 8, 10, 8_192 };
    // The widest corner needs 2^39 KV bytes, so this budget holds every k on
    // the grid and no plan on it can refuse.
    const caps = llama8bCaps(1 << 43);
    for (layer_counts) |n| {
        var table: [limits.max_layers]u64 = undefined;
        for (table[0..n]) |*w| {
            w.* = 1_000;
        }

        const weights = table[0..n];
        for (windows) |window| {
            for (slot_counts) |n_slots| {
                for (per_layer_costs) |per_layer| {
                    const kv: KvStructure = .{
                        .n_slots = n_slots,
                        .window = window,
                        .costs = KvCostVector.uniform(n, per_layer),
                    };
                    var k: u32 = 0;
                    while (k <= n) : (k += 1) {
                        const plan = try planLayerSplit(
                            caps,
                            weights,
                            0,
                            kv,
                            unchecked_serve,
                            n - k,
                        );
                        try std.testing.expectEqual(k, plan.host_layers);
                        try std.testing.expectEqual(
                            @as(u64, n_slots) * window * (n - k) * per_layer,
                            plan.kv_vram,
                        );
                        try std.testing.expectEqual(
                            @as(u64, n_slots) * window * k * per_layer,
                            plan.kv_host,
                        );
                        // One stage holds the device span of one slot, or one
                        // chunk when the span is larger.
                        try std.testing.expectEqual(
                            @as(u64, 2) * @min(
                                @as(u64, window) * (n - k) * per_layer,
                                limits.swap_stage_chunk_bytes,
                            ),
                            plan.ram.swap_stages,
                        );
                        try std.testing.expectEqual(plan.kv_host, plan.ram.host_kv);
                    }
                }
            }
        }
    }
}

test "planLayerSplit: a two-kind stack sizes each tier by its own layers" {
    const weights = [_]u64{1_000} ** 24;
    const kv: KvStructure = .{ .n_slots = 2, .window = 512, .costs = qwen2bCosts() };
    // A mid split: layers `[12..24)` hold 3 attention layers and 9 recurrent
    // ones, so the device holds 3 windows and 9 slabs.
    const plan = try planLayerSplit(anchorCaps(1 << 30), &weights, 0, kv, unchecked_serve, 12);
    try std.testing.expectEqual(@as(u32, 12), plan.host_layers);
    try std.testing.expectEqual(
        @as(u64, kv.n_slots) * (@as(u64, kv.window) * 3 * 4_096 + 9 * 1_122_304),
        plan.kv_vram,
    );
    try std.testing.expectEqual(
        @as(u64, kv.n_slots) * (@as(u64, kv.window) * 3 * 4_096 + 9 * 1_122_304),
        plan.kv_host,
    );
    // A uniform size divides the whole-model token cost by 24 and gives
    // every layer 1024 bytes, which sizes this suffix at half its real KV and
    // none of its recurrent state.
    try std.testing.expect(plan.kv_vram > @as(u64, kv.n_slots) * kv.window * 12 * 1_024);
    // The ledger still partitions, and the staging pair still sizes one slot's
    // device suffix twice.
    try std.testing.expectEqual(
        @as(u64, kv.n_slots) * perSlotBytes(kv.costs.total(), kv.window),
        plan.kv_vram + plan.kv_host,
    );
    try std.testing.expectEqual(2 * plan.kv_vram, plan.ram.swap_stages * kv.n_slots);
}

test "planLayerSplit: a prefix with no attention layer still counts its recurrent state" {
    const weights = [_]u64{1_000} ** 24;
    const kv: KvStructure = .{ .n_slots = 2, .window = 512, .costs = qwen2bCosts() };
    const whole = @as(u64, kv.n_slots) * perSlotBytes(kv.costs.total(), kv.window);
    // Layers 0, 1, and 2 are all recurrent, so a prefix that stops inside them
    // holds slabs and not one token of window.
    for ([_]u32{ 1, 2, 3 }) |k| {
        const plan = try planLayerSplit(
            anchorCaps(1 << 30),
            &weights,
            0,
            kv,
            unchecked_serve,
            24 - k,
        );
        try std.testing.expect(plan.kv_host > 0);
        try std.testing.expectEqual(@as(u64, kv.n_slots) * k * 1_122_304, plan.kv_host);
        try std.testing.expectEqual(whole, plan.kv_vram + plan.kv_host);
        try std.testing.expectEqual(2 * plan.kv_vram, plan.ram.swap_stages * kv.n_slots);
    }

    // The mirror: an all-recurrent GPU suffix holds no KV layer, which the fused runner needs,
    // so the planner refuses it.
    var tail = KvCostVector.uniform(4, 0);
    tail.set(0, 4_096, 0);
    for ([_]u32{ 1, 2, 3 }) |i| {
        tail.set(i, 0, 1_122_304);
    }

    const tail_kv: KvStructure = .{ .n_slots = 2, .window = 512, .costs = tail };
    const tail_weights = [_]u64{1_000} ** 4;
    try std.testing.expectError(error.NoKvLayerInRange, planLayerSplit(
        anchorCaps(1 << 30),
        &tail_weights,
        0,
        tail_kv,
        unchecked_serve,
        3,
    ));
}

test "planLayerSplit: the window never multiplies the fixed state" {
    const weights = [_]u64{1_000} ** 24;
    const costs = qwen2bCosts();
    const narrow: KvStructure = .{ .n_slots = 2, .window = 512, .costs = costs };
    const wide: KvStructure = .{ .n_slots = 2, .window = 1_024, .costs = costs };
    const narrow_plan = try planLayerSplit(
        anchorCaps(1 << 30),
        &weights,
        0,
        narrow,
        unchecked_serve,
        12,
    );
    const wide_plan = try planLayerSplit(
        anchorCaps(1 << 30),
        &weights,
        0,
        wide,
        unchecked_serve,
        12,
    );

    // The suffix `[12..24)` holds 3 attention layers and 9 recurrent ones. The
    // token column doubles with the window, and the slab column does not move.
    const token_narrow = @as(u64, narrow.n_slots) * narrow.window * 3 * 4_096;
    const token_wide = @as(u64, wide.n_slots) * wide.window * 3 * 4_096;
    const fixed: u64 = @as(u64, narrow.n_slots) * 9 * 1_122_304;
    try std.testing.expectEqual(2 * token_narrow, token_wide);
    try std.testing.expectEqual(fixed, narrow_plan.kv_vram - token_narrow);
    try std.testing.expectEqual(fixed, wide_plan.kv_vram - token_wide);
}

test "planLayerSplit: a smaller vector that keeps each KV layer never yields a larger split" {
    // Every entry halves in both columns, so the smaller vector is pointwise no dearer. A token
    // cost above 0 stays above 0, so each range with a KV layer keeps one. The auto scan then
    // reaches the same split or a lower one. The condition is necessary, because `autoSplit`
    // returns `n_layers` when the first range that fits holds no KV layer.
    const n: u32 = 32;
    var table: [limits.max_layers]u64 = undefined;
    for (table[0..n], 0..) |*w, i| {
        w.* = 1_000 + 100 * @as(u64, i);
    }

    const weights = table[0..n];
    const large: KvStructure = .{ .n_slots = 2, .window = 100, .costs = rampCosts(n) };
    const small: KvStructure = .{ .n_slots = 2, .window = 100, .costs = halfCosts(rampCosts(n)) };
    // 33 budgets from zero to 160000 bytes. The grid is fixed, so a failure
    // replays.
    const step: u64 = 5_000;
    for (0..33) |i| {
        const caps = anchorCaps(@as(u64, @intCast(i)) * step);
        const large_plan = try planLayerSplit(caps, weights, 0, large, unchecked_serve, null);
        const small_plan = try planLayerSplit(caps, weights, 0, small, unchecked_serve, null);
        try std.testing.expect(small_plan.host_layers <= large_plan.host_layers);
    }
}

/// One random stack for the RAM sweeps: a uniform stack, or a Qwen-shaped one
/// whose every fourth layer adds bytes per token and whose other layers hold a
/// fixed slab.
const SweepStack = struct {
    weights: [limits.max_layers]u64,
    head: u64,
    kv: KvStructure,
};

fn sweepStack(random: std.Random, qwen_shaped: bool) SweepStack {
    const n = random.intRangeAtMost(u32, 1, limits.max_layers);
    var stack: SweepStack = .{
        .weights = @splat(0),
        .head = random.intRangeAtMost(u64, 0, 1 << 26),
        .kv = .{
            .n_slots = random.intRangeAtMost(u32, 1, 8),
            .window = random.intRangeAtMost(u32, limits.min_kv_window, 1 << 16),
            .costs = KvCostVector.uniform(n, 0),
        },
    };
    const per_token = random.intRangeAtMost(u64, 1, 8_192);
    const slab = random.intRangeAtMost(u64, 1, 1 << 21);
    var i: u32 = 0;
    while (i < n) : (i += 1) {
        stack.weights[i] = random.intRangeAtMost(u64, 1, 1 << 24);
        if (!qwen_shaped) {
            stack.kv.costs.set(i, per_token, 0);
        } else if ((i + 1) % 4 == 0) {
            stack.kv.costs.set(i, per_token, 0);
        } else {
            stack.kv.costs.set(i, 0, slab);
        }
    }

    return stack;
}

/// The RAM check over `cases` seeded random splits. The VRAM planner picks
/// the split, and `planRam` accepts or refuses it. The sweep checks the four
/// statements the check must keep against the VRAM plan of the same request, and
/// the fit window against two more RAM plans.
const RamSweep = struct {
    qwen_shaped: bool,
    accepted: u32 = 0,
    refused: u32 = 0,
    fits: u32 = 0,
};

fn checkRamSweep(sweep: *RamSweep, seed: u64) anyerror!void {
    var prng = std.Random.DefaultPrng.init(seed);
    const random = prng.random();
    const stack = sweepStack(random, sweep.qwen_shaped);
    const n = stack.kv.costs.n_layers;
    const weights = stack.weights[0..n];
    const whole_device = vramBytesAt(anchorCaps(0), weights, stack.head, stack.kv, 0);
    var caps = anchorCaps(random.intRangeAtMost(u64, 0, 2 * whole_device));
    caps.model_ctx = limits.max_model_ctx;
    const residency = random.boolean();
    const gpu_layers: ?u32 = if (random.boolean()) null else random.intRangeAtMost(u32, 0, n);
    // Every slot holds its session, so no blob is reachable and the Y
    // split holds the prefix alone.
    const ram_split: KvPlan.Ram = if (random.boolean())
        no_ram_split
    else
        .{ .blobs = 0, .prefix = random.intRangeAtMost(u64, 0, 1 << 30) };

    const n_logical = stack.kv.n_slots;
    const open: HostRequest = .{ .ram_split = ram_split, .residency = residency };

    // A VRAM refusal comes first and reads no RAM figure.
    const vram_plan = planLayerSplit(
        caps,
        weights,
        stack.head,
        stack.kv,
        open,
        gpu_layers,
    ) catch |err| switch (err) {
        error.WeightsVramBudgetTooSmall => return,
        // Only a pinned GPU range without a KV layer meets this refusal.
        error.NoKvLayerInRange => {
            try std.testing.expect(gpu_layers != null);
            try std.testing.expect(!suffixHoldsKv(stack.kv.costs, n - gpu_layers.?));
            return;
        },
    };
    // No residency gives zero stages, and residency sizes two stages of
    // one chunk or one device suffix of one slot, whichever is smaller.
    if (residency) {
        try std.testing.expectEqual(
            2 * stageBytes(slotSpanBytes(stack.kv, vram_plan.host_layers, n)),
            vram_plan.ram.swap_stages,
        );
    } else {
        try std.testing.expectEqual(@as(u64, 0), vram_plan.ram.swap_stages);
    }

    const need = vram_plan.ram.hostBytes();
    const ram_free = random.intRangeAtMost(u64, 0, 2 * need + 16);
    const host = open;
    const ram_usable = limits.ramUsable(ram_free);
    if (planRam(stack.kv, vram_plan.host_layers, host, n_logical, true, ram_free)) |q| {
        sweep.accepted += 1;
        // An accepted RAM plan needs at most the usable RAM, and it kept the
        // vector of the split the VRAM planner chose.
        try std.testing.expect(q.ram.hostBytes() <= ram_usable);
        try std.testing.expectEqual(vram_plan.ram, q.ram);
        const plan = vram_plan.withRamPlan(q);
        try std.testing.expectEqual(vram_plan.host_layers, plan.host_layers);
        try std.testing.expectEqual(@as(?u64, ram_usable), plan.ram_usable);
    } else |err| {
        sweep.refused += 1;
        try std.testing.expectEqual(error.HostRamBudgetTooSmall, err);
        // A refusal happens exactly when the vector at the VRAM split
        // passes the usable RAM.
        try std.testing.expect(ram_usable < need);

        const refusal = ramRefusal(stack.kv, vram_plan.host_layers, host, ram_free);
        try std.testing.expectEqual(need, refusal.need);
        try std.testing.expectEqual(ram_usable, refusal.usable);
        try std.testing.expectEqual(n - vram_plan.host_layers, refusal.gpu_layers);

        // Without residency an auto refusal is final: every split that the VRAM holds needs at
        // least as much RAM. The planner never picks a GPU range without a KV layer.
        if (gpu_layers == null and !residency) {
            var k: u32 = 0;
            while (k <= n) : (k += 1) {
                if (!layerSplitFits(caps, weights, stack.head, stack.kv, k)) continue;
                if (k < n and !suffixHoldsKv(stack.kv.costs, k)) continue;
                try std.testing.expectError(
                    error.HostRamBudgetTooSmall,
                    planRam(stack.kv, k, host, n_logical, true, ram_free),
                );
            }
        }

        // The printed fit boots at the planned split, and it still boots
        // after the free RAM falls far enough to cut 64 MiB of usable RAM.
        var narrow = stack.kv;
        if (refusal.fit) |fit| {
            sweep.fits += 1;
            try std.testing.expect(fit < stack.kv.window);
            try std.testing.expectEqual(@as(u32, 0), fit % limits.window_granule);
            narrow.window = fit;
            const fitted = try planRam(
                narrow,
                vram_plan.host_layers,
                host,
                n_logical,
                true,
                ram_free,
            );
            try std.testing.expect(fitted.ram.hostBytes() <= ram_usable);
            _ = try planRam(
                narrow,
                vram_plan.host_layers,
                host,
                n_logical,
                true,
                ram_free -| lowered_free_bytes,
            );
        }

        // The exact fit holds the stage pair of the refused window, which bounds narrower pairs.
        // So one more position, or the floor with no exact fit, refuses on that same pair.
        const exact = ramFitWindow(
            stack.kv,
            vram_plan.host_layers,
            0,
            .{},
            refusal.swap_stages +| refusal.blobs +| refusal.prefix,
            ram_usable,
        );
        if (refusal.fit) |fit| {
            try std.testing.expect(fit <= exact.?);
        }

        if (exact) |e| {
            narrow.window = e;
            _ = try planRam(narrow, vram_plan.host_layers, host, n_logical, true, ram_free);
            narrow.window = e + 1;
        } else {
            narrow.window = caps.min_window;
        }

        if (ramAt(narrow, vram_plan.host_layers, n, host).swap_stages == refusal.swap_stages) {
            try std.testing.expectError(
                error.HostRamBudgetTooSmall,
                planRam(narrow, vram_plan.host_layers, host, n_logical, true, ram_free),
            );
        }
    }
}

fn ramSweep(site: u64, qwen_shaped: bool, cases: u32) !void {
    var sweep: RamSweep = .{ .qwen_shaped = qwen_shaped };
    try prop.forAll(
        .{ .site = site, .cases = cases },
        &sweep,
        u64,
        prop.genSeed(*RamSweep),
        checkRamSweep,
    );
    // The grid reaches both verdicts and the fit form, so no branch above
    // passes empty.
    try std.testing.expect(sweep.accepted > 0);
    try std.testing.expect(sweep.refused > 0);
    try std.testing.expect(sweep.fits > 0);
}

test "planRam: the RAM check over 2048 seeded uniform stacks" {
    try ramSweep(0x5eed_0001, false, 2048);
}

test "planRam: the RAM check over 2048 seeded Qwen-shaped stacks" {
    try ramSweep(0x5eed_0002, true, 2048);
}
