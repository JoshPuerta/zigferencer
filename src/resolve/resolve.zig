//! Role. The boot decisions of `run`, `serve`, and `bench-model` as one step. The CLI
//! measures the host once (`Resources`), calls `early` before the model loads and `resolve` after,
//! logs the `BootPlan` value, and formats a `Refusal`. A table test runs every boot shape with no
//! GPU.
//!
//! Comptime. Build options pick the Vulkan placements, so a CPU build drops them. `Result` is
//! generic over its value type.
//!
//! Per-kind rules. Each difference between the kinds is on purpose.
//!
//!   rule                        run               serve                     bench
//!   default window budget       run budget        serve budget              run budget
//!   slots of the CPU placement  1                 the structural slots      1
//!   residency sized in RAM      no                yes                       no
//!   prefix default (no Y)       none              the serve default         none
//!   whole-model split           falls through     the placement it selects  refuses
//!                               to the placement
//!   thinking refusals           `on`              `on` and a budget         none (auto)
//!   drafts of the CPU runner    flag or file      none (plain)              flag or file
//!
//! Refusal order. Every refusal that needs no model file is in `early`, so it lands before the
//! load.
//!
//! Device placements. The fused and hybrid placements read one VRAM figure, the live
//! budget, which the CLI measures from one device context and passes in `Resources.device`.
//!
//! RAM refusals. A RAM refusal of the host placement sits in `BootPlan.cpu`, so the CLI reports it
//! where the placement starts, after the boot lines that come before it. A device placement that
//! falls back to the host calls `hostPlacement` itself.
//!
//! Window. The registry entry states a window rule for each placement: the CPU placement, and the
//! fused placement of every boot that opens a device. A named window must lie in `1..ceiling` of
//! the rule of its placement. A fused boot past its ceiling, inside the CPU ceiling, refuses with
//! a line that names the CPU placement. Only a default window shrinks to fit the VRAM or the
//! device buffer limits.

const std = @import("std");
const build_options = @import("build_options");

const limits = @import("../core/limits.zig");
const dtype = @import("../core/dtype.zig");
const chat = @import("../core/chat.zig");
const chat_format = @import("../core/chat_format.zig");
const registry = @import("../core/registry.zig");
const kv_budget = @import("../core/kv_budget.zig");
const kv_index = @import("../core/kv_index.zig");
const expert_frames = @import("../core/expert_frames.zig");
const loader = @import("../io/gguf/loader.zig");
const kv_cost = @import("../runtime/kv_cost.zig");
const parallel = @import("../runtime/parallel.zig");
const flags_mod = @import("flags.zig");
const family = @import("family.zig");
pub const device_placement = @import("device_placement.zig");

pub const EngineFlags = flags_mod.EngineFlags;
pub const ModelNeeds = device_placement.ModelNeeds;
pub const DeviceCapacity = device_placement.DeviceCapacity;
pub const DevicePlacement = device_placement.DevicePlacement;
pub const caps = device_placement.caps;

// -- types ------------------------------------------------------------------

pub const Kind = enum { run, serve, bench };

/// The registry values of the model: what the boot knows before the load.
pub const Entry = struct {
    pub_name: []const u8,
    chat_template_kind: chat.Kind,
    kv_dtype_default: dtype.KvDtype,
    window: registry.WindowRule = .{},
};

/// The serve shape the flags checks already fixed. Run and bench hold one
/// slot and leave the defaults.
pub const ServeShape = struct {
    max_sessions: u16 = 1,
    /// The slots every session holds when no device budget sets a count.
    structural_slots: u16 = 1,
    /// `--kv-ram` in bytes. Null names no RAM budget.
    kv_ram_bytes: ?u64 = null,
    /// The decode width.
    batch: u16 = 1,
    /// `--vram-slots`, capped at the session count. Null names no count.
    slots_req: ?u16 = null,
    /// `--kv-vram` in bytes. Null names no device budget.
    kv_vram_bytes: ?u64 = null,
    /// Size the slots with all the VRAM that the other reservations leave. `kv_vram_bytes` wins.
    kv_vram_rest: bool = false,
};

pub const Input = struct {
    engine: EngineFlags = .{},
    serve: ServeShape = .{},
    /// `run --prompt-cache`. The qwen fused placement sizes the cache in its RAM plan.
    prompt_cache: bool = false,
    /// `--draft-max`, the drafts of each draft round. Null takes the default of the file.
    draft_max: ?u32 = null,
    /// `--expert-frames`. Null keeps every expert on the device for `run` and `bench-model`, and
    /// is `auto` for `serve`. A runner without frame needs ignores it here.
    expert_frames: ?FramesFlag = null,
};

/// The value of `--expert-frames`.
pub const FramesFlag = union(enum) {
    /// Plan the device frames from the usable VRAM and the host budget.
    auto,
    /// Keep every expert on the device: the default.
    all,
    /// Exactly this many device frames per layer.
    count: u32,

    /// The flag of `text`: `auto`, `all`, or a count.
    pub fn parse(text: []const u8) error{InvalidCharacter}!FramesFlag {
        if (std.mem.eql(u8, text, "auto")) return .auto;
        if (std.mem.eql(u8, text, "all")) return .all;
        const n = std.fmt.parseInt(u32, text, 10) catch return error.InvalidCharacter;
        return .{ .count = n };
    }
};

/// What the CLI measures once per boot.
pub const Resources = struct {
    /// `MemAvailable` at boot. Null turns the RAM check off.
    ram_free: ?u64,
    /// The weight census and the fused runner reservations. Null skips the
    /// placement line of the host placement.
    model: ?ModelNeeds = null,
    /// What the device context states. Null resolves no device placement.
    device: ?DeviceCapacity = null,
};

/// The window of a boot before any device fit, and the figures its log line
/// names.
pub const Window = struct {
    /// The `--max-seq` value, or the default window when the flag is absent.
    base: u32,
    /// The model ceiling from `limits.contextCeiling`.
    ceiling: u32,
    /// Null when the default applies.
    flag: ?u32,
    /// The byte budget the default window reads.
    session_bytes: u64,
    /// The default window that the registry entry names for the placement, under the ceiling.
    /// Null when the session byte budget sets the default.
    model_default: ?u32 = null,
    /// True when a device clamp cut the default to the buffer limits and logged the window line.
    device_clamped: bool = false,
};

/// The decisions that need no model file.
pub const Early = struct {
    /// The chat kind with the thinking mode applied.
    chat_kind: chat.Kind,
    kv_dtype: dtype.KvDtype,
};

/// The drafts of a boot. The CPU runner reads `cpu_rows`. The fused runner of `run` and
/// `bench-model` takes `asked` when its draft state fits the device, and every other device runner
/// decodes plain.
pub const Drafts = struct {
    /// The drafts of each draft round that the flag or the file asks for. Zero: drafting off.
    asked: u32 = 0,
    /// The draft rows of a CPU runner: `asked`, or zero for `serve`, because a session blob holds
    /// no draft state. The CPU runner ignores `--prompt-cache`, so that flag keeps the rows.
    cpu_rows: u32 = 0,
    /// True when `--draft-max` set `asked`. A boot that drops such a count warns.
    explicit: bool = false,
};

/// The prefix cache budget of a placement.
pub const PrefixCache = enum {
    /// The plan holds the prefix bytes that `--kv-ram` gives, or none for `run` and `bench-model`.
    sized,
    /// No `--kv-ram` named a Y, so the prefix took the serve default.
    default,
    /// The runner cannot copy a session out of its slot, so the plan books no prefix byte.
    off,
};

/// The all-host placement: the plan, and the RAM plan of the split that keeps
/// every layer on the host.
pub const HostPlacement = struct {
    plan: kv_budget.KvPlan,
    prefix: PrefixCache,
    ram_plan: kv_budget.RamPlan,
};

/// The host placement of a `run` of a llama model: the plan and the placement line.
pub const RunHost = struct {
    plan: kv_budget.KvPlan,
    /// Null when `Resources` holds no weight census.
    report: ?kv_budget.LayerSplit,
};

pub const BootPlan = struct {
    early: Early,
    window: Window,
    drafts: Drafts = .{},
    /// The all-host placement, or null for a device placement.
    cpu: ?Result(HostPlacement),
    /// The device placement, when the boot opens a device and `Resources` states it.
    device: ?DevicePlacement = null,
};

/// Why a boot stops. The CLI formats each tag with its message.
pub const Refusal = union(enum) {
    thinking_unsupported,
    thinking_budget_unsupported,
    window_out_of_range: u32,
    /// A `--max-seq` past the ceiling of the fused placement and inside the ceiling of the CPU
    /// placement.
    window_past_gpu: struct { kind: Kind, window: u32, ceiling: u32, cpu_ceiling: u32 },
    /// A `--draft-max` value past `limits.max_draft_rows`.
    draft_max_out_of_range: u32,
    /// A positive `--draft-max` on a file with no next-token block that a runner reads.
    /// `file_layers` counts the next-token layers of the file.
    draft_no_block: struct { n: u32, file_layers: u32 },
    cpu_slots: struct { slots: u16, sessions: u16 },
    /// A slot count past the `limits.max_batch` slots of a CPU runner.
    cpu_slots_past_batch: u16,
    /// A fused runner that cannot evict, with fewer slots than sessions. `kv_vram` is true when
    /// `--kv-vram` set the count, and false when `--vram-slots` set it.
    slots_no_swap: struct { slots: u32, sessions: u16, kv_vram: bool },
    host_ram: kv_budget.RamRefusal,
    blob_ram: kv_budget.BlobRefusal,
    gpu_layers_past_model: struct { n: u32, n_layers: u32 },
    /// The structural slot count a pinned `--vram-slots` asks of a split.
    hybrid_slots: u32,
    layer_split_vram: struct { kind: Kind, n_gpu: u32, vram_bytes: u64, usable: u64 },
    /// The pinned GPU layer count of a split whose GPU layers hold no KV layer.
    layer_split_no_kv: u32,
    /// The pin of a bench split that keeps the whole model on one tier. Null
    /// is the auto pin.
    whole_model_split: ?u32,
    /// A split of a model with folded weights. The GPU layers of a split apply no input
    /// rotation, so such a model runs on the device alone or on the host alone.
    rotation_split: struct { kind: Kind, host_layers: u32, n_layers: u32 },
    kv_vram_ceiling: struct { window: u32, ceiling: u32 },
    /// A KV VRAM budget below the slots that `rows` counts. `evicts` is false for a fused
    /// runner that cannot swap a session to RAM. Then `rows` counts each session.
    kv_vram_small: struct {
        x_bytes: u64,
        rows: u64,
        evicts: bool,
        per_slot: u64,
        window: u32,
        clamp: ?device_placement.Clamp,
    },
    /// A model with expert frames whose experts do not all fit the plan line, and no
    /// `--expert-frames` value that keeps a part of them in host memory.
    expert_frames_needed: struct { kind: Kind, need_all: u64, usable: u64 },
    /// The `--expert-frames auto` plan that a budget cannot hold. `budget` is never the `plan`
    /// tag, and `host` names the bound of the host frame budget.
    expert_frames_short: struct {
        budget: expert_frames.FrameBudget,
        host: device_placement.HostFramesBudget,
        /// The longest window at which the host frames fit, for a window past a dense bound.
        shorter: ?device_placement.ShorterWindow = null,
    },
    /// A `--expert-frames` count past the experts of a layer.
    expert_frames_past_experts: struct { n: u32, experts: u32 },
    /// An `--expert-frames auto` plan whose KV leaves the device frames less than their spare
    /// frames need. The KV is the one figure that a flag of the command shrinks.
    expert_frames_kv: struct {
        kind: Kind,
        n_slots: u32,
        window: u32,
        /// The device bytes of the KV of every slot.
        kv: u64,
        short: expert_frames.Shortfall,
    },
};

pub fn Result(comptime T: type) type {
    return union(enum) { ok: T, refused: Refusal };
}

// -- api --------------------------------------------------------------------

/// True when the boot opens a device context. The bench of a fused build always opens one,
/// because it sizes a zero count to refuse it as a whole model.
pub fn needsDevice(kind: Kind, flags: EngineFlags) bool {
    if (comptime build_options.use_vulkan_fused_ops) {
        if (kind == .bench) return true;
        const zero = if (flags.gpu_layers) |g| g.isZeroCount() else false;
        return !zero;
    }

    return false;
}

/// The decisions that need only the flags and the registry entry. Every
/// refusal here lands before the load.
pub fn early(kind: Kind, input: Input, entry: Entry) Result(Early) {
    const flags = input.engine;
    const thinking: chat.ThinkingFlag = if (kind == .bench) .auto else flags.thinking;
    const chat_kind = chat.resolveThinking(entry.chat_template_kind, thinking) catch
        return .{ .refused = .thinking_unsupported };
    const think_tags = chat_format.formatOf(chat_kind).hasThink();
    if (kind == .serve and flags.thinking_budget > 0 and !think_tags) {
        return .{ .refused = .thinking_budget_unsupported };
    }

    if (input.draft_max) |n| {
        if (n > limits.max_draft_rows) return .{ .refused = .{ .draft_max_out_of_range = n } };
    }

    const kv_dtype = flags.kv_dtype orelse entry.kv_dtype_default;
    return .{ .ok = .{ .chat_kind = chat_kind, .kv_dtype = kv_dtype } };
}

/// The whole boot after the load. `card` is the parsed model card.
pub fn resolve(
    kind: Kind,
    input: Input,
    entry: Entry,
    card: loader.ModelCard,
    resources: Resources,
) Result(BootPlan) {
    const e = switch (early(kind, input, entry)) {
        .ok => |v| v,
        .refused => |r| return .{ .refused = r },
    };

    const drafts = draftsOf(kind, input, card) catch return .{ .refused = .{
        .draft_no_block = .{ .n = input.draft_max.?, .file_layers = card.nextn_layers },
    } };
    // Size the base window under the rule of the placement.
    const placement = placementOf(kind, input.engine);
    const sized = windowOf(kind, input.engine.max_seq, entry.window, placement, card, e.kv_dtype);
    const device_window = switch (sized) {
        .ok => |w| w,
        .refused => |r| return .{ .refused = r },
    };
    // The host plan of a device boot holds no block KV: the fused runner holds its draft state
    // on the device, beside the plan. A device boot of `run` that falls back to the host takes
    // `hostWindow` at its placement.
    const window = if (placement == .fused)
        device_window
    else
        hostWindow(kind, input, card, e.kv_dtype, device_window);
    std.debug.assert(window.base <= window.ceiling);

    // Pick the host placement or the device placement.
    var out: BootPlan = .{ .early = e, .window = window, .drafts = drafts, .cpu = null };
    if (placement == .cpu) {
        out.cpu = hostPlacement(kind, input, card, e.kv_dtype, window, resources);
    } else if (resources.device != null) {
        out.device = device_placement.choosePlacement(
            kind,
            input,
            card,
            e.kv_dtype,
            window,
            resources,
        );
    }

    return .{ .ok = out };
}

/// The input of a `serve` boot of `sessions` sessions that sizes its slots with all the VRAM the
/// other reservations leave, as `--max-sessions` with a `--kv-vram` of that size does.
pub fn withAllVram(input: Input, sessions: u16) Input {
    std.debug.assert(sessions >= 1);

    const width: u16 = @intCast(@min(@as(u32, sessions), limits.max_batch));
    var out = input;
    out.serve = .{
        .max_sessions = sessions,
        .structural_slots = width,
        .batch = width,
        .kv_vram_rest = true,
    };
    return out;
}

/// The most sessions, at most `cap`, that `withAllVram` gives a slot each. Null when no count fits.
/// The walk starts at `cap`, because a plan refuses a decode width it cannot hold, so a refused
/// count states nothing about the count that fits.
pub fn mostSessions(
    input: Input,
    entry: Entry,
    card: loader.ModelCard,
    resources: Resources,
    cap: u16,
) ?u16 {
    std.debug.assert(cap >= 1);
    std.debug.assert(cap <= limits.max_logical_sessions);

    var sessions = cap;
    while (sessions >= 1) : (sessions -= 1) {
        const shaped = withAllVram(input, sessions);
        if (eachSessionHasSlot(shaped, entry, card, resources)) return sessions;
    }

    return null;
}

/// The all-host placement at `w`: the plan and its RAM plan. Serve holds every session resident
/// and sizes the residency stages. Run and bench hold one slot and size no stage.
pub fn hostPlacement(
    kind: Kind,
    input: Input,
    card: loader.ModelCard,
    kv_dtype: dtype.KvDtype,
    w: Window,
    resources: Resources,
) Result(HostPlacement) {
    const window = w.base;
    std.debug.assert(window >= 1);
    std.debug.assert(window <= limits.max_model_ctx);

    // Plan the slots of the kind.
    const shape = input.serve;
    var plan: kv_budget.KvPlan = undefined;
    var prefix: PrefixCache = .sized;
    var n_logical: u32 = 1;
    const residency = kind == .serve;
    if (kind == .serve) {
        if (shape.structural_slots < shape.max_sessions) {
            return .{
                .refused = .{
                    .cpu_slots = .{
                        .slots = shape.structural_slots,
                        .sessions = shape.max_sessions,
                    },
                },
            };
        }
        if (shape.structural_slots > limits.max_batch) {
            return .{ .refused = .{ .cpu_slots_past_batch = shape.structural_slots } };
        }

        // A runner that cannot copy a session out of its slot keeps no prefix cache.
        plan = kv_budget.pinned(shape.structural_slots, window);
        if (cpuEvicts(card.arch)) {
            plan.ram.prefix = shape.kv_ram_bytes orelse limits.serve_prefix_ram_default;
            prefix = if (shape.kv_ram_bytes == null) .default else .sized;
        } else {
            plan.ram.prefix = 0;
            prefix = .off;
        }
        n_logical = shape.max_sessions;
    } else if (kind == .run and card.gdn == null) {
        plan = runHost(card, resources.model, kv_dtype, w).plan;
    } else {
        plan = kv_budget.pinned(1, window);
    }

    // Plan the RAM, or refuse.
    const kv: kv_budget.KvStructure = .{
        .n_slots = plan.n_slots,
        .window = plan.window,
        .costs = kv_cost.costVector(card, kv_dtype),
    };
    // A boot that `resolve` accepted names a valid draft count.
    const drafts = draftsOf(kind, input, card) catch unreachable;
    const host: kv_budget.HostRequest = .{
        .ram_split = plan.ram,
        .residency = residency,
        .drafts = kv_cost.draftCost(card, kv_dtype, plan.n_slots, drafts.cpu_rows),
    };
    const named = kind == .serve and shape.kv_ram_bytes != null;
    const ram_plan = kv_budget.planRam(
        kv,
        card.n_layers,
        host,
        n_logical,
        named,
        resources.ram_free,
    ) catch |err| switch (err) {
        error.HostRamBudgetTooSmall => return .{
            .refused = .{
                .host_ram = kv_budget.ramRefusal(kv, card.n_layers, host, resources.ram_free.?),
            },
        },
        error.BlobRamBudgetTooSmall => return .{
            .refused = .{
                .blob_ram = kv_budget.blobRefusal(
                    kv,
                    card.n_layers,
                    host,
                    n_logical,
                    resources.ram_free.?,
                ),
            },
        },
    };
    std.debug.assert(plan.window == window);
    if (prefix == .off) std.debug.assert(ram_plan.ram.prefix == 0);
    return .{ .ok = .{ .plan = plan, .prefix = prefix, .ram_plan = ram_plan } };
}

/// The host placement of a llama `run`. A fused build plans against the fused runner reservations
/// at no VRAM, so the placement line sizes what the device placement sizes.
pub fn runHost(
    card: loader.ModelCard,
    model: ?ModelNeeds,
    kv_dtype: dtype.KvDtype,
    w: Window,
) RunHost {
    std.debug.assert(card.gdn == null);
    std.debug.assert(w.base <= w.ceiling);

    const m = model orelse return .{ .plan = kv_budget.pinned(1, w.base), .report = null };
    const c = device_placement.caps(card, m, 0, .other, w.ceiling, w.model_default, 1, kv_dtype);
    const plan = if (comptime build_options.use_vulkan_fused_ops)
        kv_budget.kvPlan(
            c,
            kv_budget.costModel(card.kvShape(), kv_dtype),
            .{ .window = w.base, .batch = 1 },
        ) catch unreachable
    else
        kv_budget.pinned(1, w.base);

    std.debug.assert(plan.window == w.base);
    return .{ .plan = plan, .report = device_placement.report(c, card, m, kv_dtype, plan) };
}

/// The window of a CPU runner of a boot that `resolve` accepted, from its plain window `w`. A CPU
/// runner that drafts holds the block KV beside the trunk KV, so a default window fits both in the
/// session bytes. A named window stands. The result of a result is the same window.
pub fn hostWindow(
    kind: Kind,
    input: Input,
    card: loader.ModelCard,
    kv_dtype: dtype.KvDtype,
    w: Window,
) Window {
    std.debug.assert(w.base >= 1);
    std.debug.assert(w.base <= w.ceiling);
    // A named window and a default of the registry entry both stand.
    if (w.flag != null) return w;
    if (w.model_default != null) return w;

    // A boot that `resolve` accepted names a valid draft count.
    const drafts = draftsOf(kind, input, card) catch unreachable;
    if (drafts.cpu_rows == 0) return w;

    var cost = kv_budget.costModel(card.kvShape(), kv_dtype);
    const block = kv_cost.draftCost(card, kv_dtype, 1, drafts.cpu_rows);
    cost.kv_bytes_per_token += block.kv_bytes_per_token;
    var out = w;
    out.base = kv_budget.defaultWindow(cost, w.ceiling, w.session_bytes);
    std.debug.assert(out.base >= 1);
    std.debug.assert(out.base <= w.base);
    return out;
}

/// The drafts of a boot of `kind` on `card`. `--draft-max` sets the count, and with no flag a file
/// with a next-token block takes `limits.draft_rows_default`. A positive count on a file with no
/// block has nothing to draft with. `early` refused a count past the bound.
pub fn draftsOf(kind: Kind, input: Input, card: loader.ModelCard) error{NoBlock}!Drafts {
    const block = kv_cost.hasNextTokenBlock(card);
    const asked = input.draft_max orelse if (block) limits.draft_rows_default else 0;
    std.debug.assert(asked <= limits.max_draft_rows);
    if (asked > 0 and !block) return error.NoBlock;

    const out: Drafts = .{
        .asked = asked,
        .cpu_rows = if (kind == .serve) 0 else asked,
        .explicit = input.draft_max != null,
    };
    std.debug.assert(out.cpu_rows <= out.asked);
    if (out.asked > 0) std.debug.assert(block);
    return out;
}

/// The placement whose window rule a boot takes: the fused placement when the boot opens a
/// device, and else the CPU placement.
pub fn placementOf(kind: Kind, flags: EngineFlags) registry.Placement {
    return if (needsDevice(kind, flags)) .fused else .cpu;
}

/// The window of a boot of `kind` on `placement` before any device fit, under the window rule of
/// the registry entry. The KV slab of one layer bounds the ceiling below the context.
pub fn windowOf(
    kind: Kind,
    flag: ?u32,
    rule: registry.WindowRule,
    placement: registry.Placement,
    card: loader.ModelCard,
    kv_dtype: dtype.KvDtype,
) Result(Window) {
    const ceiling = placementCeiling(card, rule.of(placement));
    const model_default = if (rule.of(placement).default) |d| @min(d, ceiling) else null;
    const session_bytes = if (kind == .serve)
        limits.serve_session_kv_bytes
    else
        limits.run_session_kv_bytes;

    const cost = kv_budget.costModel(card.kvShape(), kv_dtype);
    const windows = kv_budget.defaultWindowsOf(cost, ceiling, model_default);
    const default_window = if (kind == .serve) windows.serve else windows.run;
    const base = baseWindow(flag, ceiling, default_window) catch {
        const cpu_ceiling = placementCeiling(card, rule.cpu);
        const w = flag.?;
        if (placement == .fused and w > ceiling and w <= cpu_ceiling) {
            return .{ .refused = .{ .window_past_gpu = .{
                .kind = kind,
                .window = w,
                .ceiling = ceiling,
                .cpu_ceiling = cpu_ceiling,
            } } };
        }
        return .{ .refused = .{ .window_out_of_range = ceiling } };
    };

    const out: Window = .{
        .base = base,
        .ceiling = ceiling,
        .flag = flag,
        .session_bytes = session_bytes,
        .model_default = model_default,
    };
    std.debug.assert(out.base >= 1);
    std.debug.assert(out.base <= out.ceiling);
    if (flag == null) {
        if (model_default) |d| std.debug.assert(out.base == d);
    }
    return .{ .ok = out };
}

/// The window before any device fit: the `--max-seq` value, or else the default window.
pub fn baseWindow(flag: ?u32, ceiling: u32, default_window: u32) error{WindowOutOfRange}!u32 {
    std.debug.assert(ceiling >= 1);
    std.debug.assert(ceiling <= limits.max_model_ctx);
    std.debug.assert(default_window >= 1);
    std.debug.assert(default_window <= ceiling);

    const w = flag orelse return default_window;
    if (w == 0 or w > ceiling) return error.WindowOutOfRange;

    std.debug.assert(w >= 1);
    std.debug.assert(w <= ceiling);
    return w;
}

// -- helpers ----------------------------------------------------------------

/// The ceiling of one placement: the context of the file under the rule, and under the KV slab of
/// one layer.
fn placementCeiling(card: loader.ModelCard, w: registry.PlacementWindow) u32 {
    const ceiling = @min(
        limits.contextCeiling(card.context_length, w.ceiling),
        limits.kvSlabWindowMax(card.kvShape().kv_row_elems),
    );
    std.debug.assert(ceiling >= 1);
    std.debug.assert(ceiling <= limits.max_model_ctx);
    return ceiling;
}

/// Whether the `serve` boot of `input` holds every session in a slot, inside the device limits. A
/// host figure without a device reads the host placement.
fn eachSessionHasSlot(
    input: Input,
    entry: Entry,
    card: loader.ModelCard,
    resources: Resources,
) bool {
    const host_only: Resources = .{ .ram_free = resources.ram_free, .model = resources.model };
    const boot = switch (resolve(.serve, input, entry, card, host_only)) {
        .ok => |r| r,
        .refused => return false,
    };

    const device = resources.device orelse {
        const host = boot.cpu orelse return false;
        return host == .ok;
    };

    const dev = device_placement.choosePlacement(
        .serve,
        input,
        card,
        boot.early.kv_dtype,
        boot.window,
        resources,
    );
    const placement = switch (dev.placement) {
        .ok => |p| p,
        .refused => return false,
    };

    const f = switch (placement) {
        .fused => |fused_placement| fused_placement,
        .hybrid, .cpu => return false,
    };

    if (f.ram_plan == .refused) return false;
    if (f.plan.n_slots < input.serve.max_sessions) return false;

    // A plan wider than the device limits leaves the refusal to the runner, so check here.
    const row = card.kvShape().kv_row_elems;
    const slots_max = kv_index.maxSlotsForLimits(
        f.plan.window,
        row,
        boot.early.kv_dtype,
        device.buffer_limits,
    );
    return f.plan.n_slots <= slots_max;
}

/// Whether the CPU runner of `arch` can copy a session out of its slot.
fn cpuEvicts(arch: loader.Arch) bool {
    return switch (arch) {
        inline else => |a| family.evicts(family.Of(a).Cpu),
    };
}

// -- tests ------------------------------------------------------------------

const prop = @import("../core/utils/prop.zig");

const mib: u64 = 1024 * 1024;

fn smollm2Card() loader.ModelCard {
    return .{
        .arch = .llama,
        .architecture = "llama",
        .n_layers = 30,
        .n_heads = 9,
        .n_kv_heads = 3,
        .head_dim = 64,
        .embedding_length = 576,
        .feed_forward_length = 1536,
        .context_length = 8192,
        .vocab_size = 49152,
        .rope_freq_base = 100000.0,
        .rope_dim_count = 64,
        .rms_norm_eps = 1e-5,
        .bos_token_id = 1,
        .eos_token_id = 2,
        .chat_template = "",
    };
}

fn qwenCard() loader.ModelCard {
    return .{
        .arch = .qwen35,
        .architecture = "qwen3.5",
        .n_layers = 24,
        .n_heads = 16,
        .n_kv_heads = 2,
        .head_dim = 256,
        .embedding_length = 2048,
        .feed_forward_length = 8192,
        .context_length = 262144,
        .vocab_size = 248320,
        .rope_freq_base = 5000000.0,
        .rope_dim_count = 64,
        .rms_norm_eps = 1e-6,
        .bos_token_id = 0,
        .eos_token_id = 0,
        .chat_template = "",
        .gdn = .{
            .conv_kernel = 4,
            .state_size = 128,
            .group_count = 16,
            .inner_size = 2048,
            .time_step_rank = 16,
            .full_attention_interval = 4,
        },
    };
}

const smollm2_entry: Entry = .{
    .pub_name = "SmolLM2-135M-Instruct-Q8_0",
    .chat_template_kind = .chatml_smollm2,
    .kv_dtype_default = .f32,
};
const qwen_entry: Entry = .{
    .pub_name = "Qwen3.5-2B-Q8_0",
    .chat_template_kind = .{ .chatml_qwen = .none },
    .kv_dtype_default = .f16,
};

/// One case of the CPU boot-log oracle: the command and its flags, and the
/// figures its log lines state.
const CpuCase = struct {
    name: []const u8,
    kind: Kind,
    qwen: bool,
    input: Input,
    /// The free RAM of the host, in MiB.
    ram_mib: u64 = 64 * 1024,
    want: CpuWant,
};

/// The models of the tables. The name of a case joins the kind, the model, and the label.
const Model = enum {
    smollm,
    qwen,

    fn label(m: Model) []const u8 {
        return switch (m) {
            .smollm => "SmolLM2",
            .qwen => "Qwen3.5",
        };
    }
};

const smollm: Model = .smollm;
const qwen: Model = .qwen;

/// The flags that cases share.
const seq512: EngineFlags = .{ .max_seq = 512 };
const seq1024: EngineFlags = .{ .max_seq = 1024 };
const seq_huge: EngineFlags = .{ .max_seq = 99999999 };
const f16kv: EngineFlags = .{ .kv_dtype = .f16 };
const think_on: EngineFlags = .{ .thinking = .on };
const budget: EngineFlags = .{ .thinking_budget = 100 };
const gl0: EngineFlags = .{ .gpu_layers = .{ .count = 0 } };
const gl6: EngineFlags = .{ .gpu_layers = .{ .count = 6 } };
const gl31: EngineFlags = .{ .gpu_layers = .{ .count = 31 } };
const auto: EngineFlags = .{ .gpu_layers = .auto };

/// Returns `base` with each field of `over` set. A field that `base` lacks is a compile error.
fn overlay(base: anytype, over: anytype) @TypeOf(base) {
    var out = base;
    inline for (std.meta.fields(@TypeOf(over))) |f| {
        @field(out, f.name) = @field(over, f.name);
    }

    return out;
}

/// An input from a literal such as `.{ .engine = gl6 }`, which a tuple keeps as an anonymous type.
fn asInput(comptime v: anytype) Input {
    if (@TypeOf(v) == Input) return v;
    return overlay(@as(Input, .{}), v);
}

/// A serve input from a base shape. The `engine` key of `over` sets the flags, and every other
/// key sets a field of the shape.
fn serveIn(base: ServeShape, over: anytype) Input {
    var input: Input = .{ .serve = base };
    inline for (std.meta.fields(@TypeOf(over))) |f| {
        if (comptime std.mem.eql(u8, f.name, "engine")) {
            input.engine = over.engine;
        } else {
            @field(input.serve, f.name) = @field(over, f.name);
        }
    }

    return input;
}

/// The figures of a CPU case that resolves.
const CpuWant = union(enum) {
    ok: struct { window: u32, slots: u32, host_kv_mib: u64, prefix_mib: u64 },
    refused: std.meta.Tag(Refusal),
};

fn ok(window: u32, slots: u32, host_kv_mib: u64, prefix_mib: u64) CpuWant {
    return .{ .ok = .{
        .window = window,
        .slots = slots,
        .host_kv_mib = host_kv_mib,
        .prefix_mib = prefix_mib,
    } };
}

fn rejects(tag: std.meta.Tag(Refusal)) CpuWant {
    return .{ .refused = tag };
}

/// The serve input of a default boot: four sessions, every one resident.
fn serve4(over: anytype) Input {
    return serveIn(.{ .max_sessions = 4, .structural_slots = 4 }, over);
}

const serve2: Input = serve4(.{ .max_sessions = 2, .structural_slots = 2 });

/// Cases of one kind and model. Each tuple holds a label, an input, a want, and optional
/// case fields.
fn cpuCases(
    comptime kind: Kind,
    comptime model: Model,
    comptime cases: anytype,
) [cases.len]CpuCase {
    var out: [cases.len]CpuCase = undefined;
    inline for (cases, 0..) |c, i| {
        out[i] = .{
            .name = @tagName(kind) ++ "-" ++ model.label() ++ "-" ++ c[0],
            .kind = kind,
            .qwen = model == .qwen,
            .input = asInput(c[1]),
            .want = c[2],
        };
        if (c.len == 4) {
            out[i] = overlay(out[i], c[3]);
        }
    }

    return out;
}

const cpu_cases =
    cpuCases(.run, smollm, .{
        .{ "default", .{}, ok(8192, 1, 360, 0) },
        .{ "maxseq512", .{ .engine = seq512 }, ok(512, 1, 22, 0) },
        .{ "maxseq-huge", .{ .engine = seq_huge }, rejects(.window_out_of_range) },
        .{ "f16", .{ .engine = f16kv }, ok(8192, 1, 180, 0) },
        .{ "chat-thinking-on", .{ .engine = think_on }, rejects(.thinking_unsupported) },
    }) ++
    cpuCases(.run, qwen, .{
        .{ "default", .{}, ok(174592, 1, 2065, 0) },
        .{ "maxseq-huge", .{ .engine = seq_huge }, rejects(.window_out_of_range) },
        .{ "maxseq512", .{ .engine = seq512 }, ok(512, 1, 25, 0) },
        .{ "f16", .{ .engine = f16kv }, ok(174592, 1, 2065, 0) },
        .{ "chat-thinking-on", .{ .engine = think_on }, ok(174592, 1, 2065, 0) },
        .{ "ram-small", .{}, rejects(.host_ram), .{ .ram_mib = 64 } },
    }) ++
    cpuCases(.serve, smollm, .{
        .{ "default", serve4(.{}), ok(2816, 4, 495, 1024) },
        .{ "kvram1", serve4(.{ .kv_ram_bytes = 1 * mib }), ok(2816, 4, 495, 1) },
        .{ "maxseq1024", serve4(.{ .engine = seq1024 }), ok(1024, 4, 180, 1024) },
        .{ "maxseq-huge", serve4(.{ .engine = seq_huge }), rejects(.window_out_of_range) },
        .{ "thinkbudget100", serve4(.{ .engine = budget }), rejects(.thinking_budget_unsupported) },
        .{ "f16", serve4(.{ .engine = f16kv }), ok(5632, 4, 495, 1024) },
        .{ "sessions2", serve2, ok(2816, 2, 247, 1024) },
        .{ "kvram64", serve4(.{ .kv_ram_bytes = 64 * mib }), ok(2816, 4, 495, 64) },
        .{ "ram-small", serve4(.{}), rejects(.host_ram), .{ .ram_mib = 600 } },
        .{ "cpu-slots-below-sessions", serve4(.{ .structural_slots = 2 }), rejects(.cpu_slots) },
    }) ++
    cpuCases(.serve, qwen, .{
        .{ "default", serve4(.{}), ok(10752, 4, 581, 1024) },
        .{ "sessions2", serve2, ok(10752, 2, 290, 1024) },
        .{ "maxseq1024", serve4(.{ .engine = seq1024 }), ok(1024, 4, 125, 1024) },
        .{ "thinkbudget100", serve4(.{ .engine = budget }), ok(10752, 4, 581, 1024) },
        .{ "kvram1", serve4(.{ .kv_ram_bytes = 1 * mib }), ok(10752, 4, 581, 1) },
        .{ "kvram64", serve4(.{ .kv_ram_bytes = 64 * mib }), ok(10752, 4, 581, 64) },
        .{ "f16", serve4(.{ .engine = f16kv }), ok(10752, 4, 581, 1024) },
        .{ "maxseq-huge", serve4(.{ .engine = seq_huge }), rejects(.window_out_of_range) },
    }) ++
    cpuCases(.bench, smollm, .{
        .{ "default", .{}, ok(8192, 1, 360, 0) },
        .{ "maxseq512", .{ .engine = seq512 }, ok(512, 1, 22, 0) },
        .{ "f16", .{ .engine = f16kv }, ok(8192, 1, 180, 0) },
    }) ++
    cpuCases(.bench, qwen, .{
        .{ "default", .{}, ok(174592, 1, 2065, 0) },
        .{ "maxseq512", .{ .engine = seq512 }, ok(512, 1, 25, 0) },
        .{ "f16", .{ .engine = f16kv }, ok(174592, 1, 2065, 0) },
    });

test "resolve: the CPU oracle cases resolve to their logged window, slots, and RAM" {
    if (comptime build_options.use_vulkan_fused_ops) {
        return error.SkipZigTest;
    }

    for (cpu_cases) |case| {
        const resources: Resources = .{ .ram_free = case.ram_mib * mib };
        const card = if (case.qwen) qwenCard() else smollm2Card();
        const entry = if (case.qwen) qwen_entry else smollm2_entry;
        const got = resolve(case.kind, case.input, entry, card, resources);
        errdefer std.debug.print("case {s}\n", .{case.name});

        switch (case.want) {
            .refused => |tag| {
                // A window or flag refusal stops the boot. A RAM or slot refusal goes with the host
                // placement.
                const refusal = switch (got) {
                    .refused => |r| r,
                    .ok => |r| switch (r.cpu.?) {
                        .refused => |x| x,
                        .ok => return error.TestUnexpectedResult,
                    },
                };

                try std.testing.expectEqual(tag, std.meta.activeTag(refusal));
            },
            .ok => |w| {
                const r = switch (got) {
                    .ok => |v| v,
                    .refused => return error.TestUnexpectedResult,
                };

                const placement = r.cpu.?.ok;
                try std.testing.expectEqual(w.window, placement.plan.window);
                try std.testing.expectEqual(w.slots, placement.plan.n_slots);
                try std.testing.expectEqual(w.host_kv_mib, placement.ram_plan.ram.host_kv / mib);
                try std.testing.expectEqual(w.prefix_mib, placement.ram_plan.ram.prefix / mib);
            },
        }
    }
}

test "resolve: a RAM figure below the host KV refuses with the host tag" {
    if (comptime build_options.use_vulkan_fused_ops) {
        return error.SkipZigTest;
    }

    const got = resolve(.run, .{}, qwen_entry, qwenCard(), .{ .ram_free = 64 * mib });
    try std.testing.expectEqual(
        std.meta.Tag(Refusal).host_ram,
        std.meta.activeTag(got.ok.cpu.?.refused),
    );
    // An absent figure checks nothing, so the same boot resolves.
    try std.testing.expect(
        resolve(.run, .{}, qwen_entry, qwenCard(), .{ .ram_free = null }) == .ok,
    );
}

test "resolve: the draft count follows the flag and the file, and the RAM plan counts it" {
    if (comptime build_options.use_vulkan_fused_ops) {
        return error.SkipZigTest;
    }

    var block_card = qwenCard();
    block_card.nextn_layers = 1;
    const plain_card = qwenCard();
    const resources: Resources = .{ .ram_free = null };
    const DraftCase = struct {
        kind: Kind,
        input: Input,
        block: bool,
        /// The asked count and the CPU rows, or null for the refusal of a file with no block.
        want: ?Drafts,
    };
    const flag_zero: Drafts = .{ .explicit = true };
    const d = limits.draft_rows_default;
    const cases = [_]DraftCase{
        .{ .kind = .run, .input = .{}, .block = true, .want = .{ .asked = d, .cpu_rows = d } },
        .{ .kind = .run, .input = .{}, .block = false, .want = .{} },
        .{ .kind = .run, .input = .{ .draft_max = 0 }, .block = true, .want = flag_zero },
        .{ .kind = .run, .input = .{ .draft_max = 0 }, .block = false, .want = flag_zero },
        .{
            .kind = .bench,
            .input = .{ .draft_max = limits.max_draft_rows },
            .block = true,
            .want = .{
                .asked = limits.max_draft_rows,
                .cpu_rows = limits.max_draft_rows,
                .explicit = true,
            },
        },
        .{ .kind = .run, .input = .{ .draft_max = 2 }, .block = false, .want = null },
        .{ .kind = .bench, .input = .{ .draft_max = 1 }, .block = false, .want = null },
        // The CPU runner ignores the prompt cache, so the flag keeps the drafts.
        .{
            .kind = .run,
            .input = .{ .prompt_cache = true },
            .block = true,
            .want = .{ .asked = d, .cpu_rows = d },
        },
        // A session blob holds no draft state, so serve decodes plain.
        .{ .kind = .serve, .input = .{}, .block = true, .want = .{ .asked = d, .cpu_rows = 0 } },
    };
    for (cases, 0..) |c, i| {
        errdefer std.debug.print("case {d}\n", .{i});
        const card = if (c.block) block_card else plain_card;
        const got = resolve(c.kind, c.input, qwen_entry, card, resources);
        const want = c.want orelse {
            try std.testing.expectEqual(c.input.draft_max.?, got.refused.draft_no_block.n);
            continue;
        };

        const plan = got.ok;
        try std.testing.expectEqual(want, plan.drafts);
        if (c.kind == .serve) continue;

        // The RAM plan holds the draft state of the CPU rows at the window, and nothing without.
        const ram = plan.cpu.?.ok.ram_plan.ram;
        const cost = kv_cost.draftCost(card, plan.early.kv_dtype, 1, want.cpu_rows);
        try std.testing.expectEqual(cost.bytesAt(1, plan.window.base), ram.drafts);
        try std.testing.expectEqual(want.cpu_rows > 0, ram.drafts > 0);
        try std.testing.expectEqual(want.cpu_rows > 0, cost.kv_bytes_per_token > 0);
    }

    // The default window of a CPU runner that drafts fits the block KV in the session bytes. A
    // 27B-like card at f16 holds 16 attention layers of 4096 bytes a token, and the block adds one.
    // So 2 GiB holds 32768 positions plain, and 2 GiB / 69632 = 30840, 30720 in whole granules.
    var big = block_card;
    big.n_layers = 64;
    big.n_heads = 24;
    big.n_kv_heads = 4;
    big.embedding_length = 5120;
    big.feed_forward_length = 17408;
    big.gdn.?.time_step_rank = 48;
    big.gdn.?.inner_size = 6144;
    const big_plain = resolve(.run, .{ .draft_max = 0 }, qwen_entry, big, resources).ok;
    try std.testing.expectEqual(@as(u32, 32_768), big_plain.window.base);
    const big_drafts = resolve(.run, .{}, qwen_entry, big, resources).ok;
    try std.testing.expectEqual(limits.draft_rows_default, big_drafts.drafts.cpu_rows);
    try std.testing.expectEqual(@as(u32, 30_720), big_drafts.window.base);
    const block_kv = kv_cost.draftCost(big, .f16, 1, limits.draft_rows_default).kv_bytes_per_token;
    try std.testing.expectEqual(@as(u64, 4096), block_kv);
    // A named window stands.
    const named = resolve(.run, .{ .engine = .{ .max_seq = 32_768 } }, qwen_entry, big, resources);
    try std.testing.expectEqual(@as(u32, 32_768), named.ok.window.base);

    // A device boot of `run` that falls back to the host gets the window of a host boot from its
    // plain window. A second pass keeps it, and `serve` keeps the plain window.
    const device_window = big_plain.window;
    const big_dtype = big_plain.early.kv_dtype;
    const fallback = hostWindow(.run, .{}, big, big_dtype, device_window);
    try std.testing.expectEqual(big_drafts.window, fallback);
    try std.testing.expectEqual(fallback, hostWindow(.run, .{}, big, big_dtype, fallback));
    const served = hostWindow(.serve, .{}, big, big_dtype, device_window);
    try std.testing.expectEqual(device_window, served);

    // A count past the bound refuses before the load.
    const over: Input = .{ .draft_max = limits.max_draft_rows + 1 };
    try std.testing.expectEqual(
        limits.max_draft_rows + 1,
        early(.run, over, qwen_entry).refused.draft_max_out_of_range,
    );
}

test "resolve: a window past the 32-bit index of one KV layer slab refuses, and the default fits" {
    if (comptime build_options.use_vulkan_fused_ops) {
        return error.SkipZigTest;
    }

    // A KV row of the loader limit leaves room for 4095 positions in one slab of a layer.
    var card = smollm2Card();
    card.n_heads = 4;
    card.n_kv_heads = 4;
    card.head_dim = limits.max_kv_row_elems / 4;
    const slab_window: u32 = std.math.maxInt(u32) / limits.max_kv_row_elems;
    const resources: Resources = .{ .ram_free = null };

    const flagged = resolve(.run, .{ .engine = seq1024 }, smollm2_entry, card, resources);
    try std.testing.expect(flagged == .ok);

    const past: Input = .{ .engine = .{ .max_seq = slab_window + 1 } };
    const cut = resolve(.run, past, smollm2_entry, card, resources);
    try std.testing.expectEqual(slab_window, cut.refused.window_out_of_range);

    const default = resolve(.run, .{}, smollm2_entry, card, resources);
    try std.testing.expect(default.ok.window.base <= slab_window);
}

const Case = struct {
    kind: Kind,
    qwen: bool,
    input: Input,
    ram_free: ?u64,
    context_limit: ?u32,
};

fn genCase(_: void, r: std.Random, size: u32) Case {
    const kind = r.enumValue(Kind);
    const is_qwen = r.boolean();
    const ceiling_hint: u32 = if (is_qwen) 262144 else 8192;
    var input: Input = .{};
    if (r.boolean()) {
        input.engine.max_seq = r.uintAtMost(u32, ceiling_hint + 2 + size);
    }

    if (r.boolean()) {
        input.engine.kv_dtype = r.enumValue(dtype.KvDtype);
    }

    if (kind == .serve) {
        const sessions = r.intRangeAtMost(u16, 1, 8);
        input.serve = .{
            .max_sessions = sessions,
            .structural_slots = r.intRangeAtMost(u16, 1, sessions),
            .kv_ram_bytes = if (r.boolean()) (@as(
                u64,
                r.uintAtMost(u32, 4096),
            ) + 1) * mib else null,
        };
    }

    return .{
        .kind = kind,
        .qwen = is_qwen,
        .input = input,
        .ram_free = if (r.boolean()) @as(u64, r.uintAtMost(u32, 1 << 16)) * mib else null,
        .context_limit = if (r.boolean()) r.intRangeAtMost(u32, 1, ceiling_hint) else null,
    };
}

fn checkCase(_: void, c: Case) anyerror!void {
    var entry = if (c.qwen) qwen_entry else smollm2_entry;
    entry.window = .both(.{ .ceiling = c.context_limit });
    const card = if (c.qwen) qwenCard() else smollm2Card();
    const got = resolve(c.kind, c.input, entry, card, .{ .ram_free = c.ram_free });
    const r = switch (got) {
        .ok => |v| v,
        .refused => |refusal| {
            // The generated flags break no other rule, so the only legal refusal is a
            // named window of zero or past the ceiling.
            const ceiling = limits.contextCeiling(card.context_length, c.context_limit);
            try std.testing.expectEqual(
                std.meta.Tag(Refusal).window_out_of_range,
                std.meta.activeTag(refusal),
            );
            try std.testing.expectEqual(ceiling, refusal.window_out_of_range);
            const w = c.input.engine.max_seq orelse return error.TestUnexpectedResult;
            try std.testing.expect(w == 0 or w > ceiling);
            return;
        },
    };

    // A window never passes the ceiling, and a named window is the window.
    try std.testing.expect(r.window.base >= 1);
    try std.testing.expect(r.window.base <= r.window.ceiling);
    try std.testing.expect(r.window.ceiling <= card.context_length);
    if (c.context_limit) |l| {
        try std.testing.expect(r.window.ceiling <= l);
    }

    if (c.input.engine.max_seq) |w| {
        try std.testing.expectEqual(w, r.window.base);
    }

    const placement = switch (r.cpu orelse return) {
        .ok => |v| v,
        .refused => |refusal| {
            switch (refusal) {
                // Only a known RAM figure refuses on RAM.
                .host_ram, .blob_ram => try std.testing.expect(c.ram_free != null),
                .cpu_slots => |s| try std.testing.expect(s.slots < s.sessions),
                else => return error.TestUnexpectedResult,
            }

            return;
        },
    };

    // A plan never uses more host RAM than the resources it was given.
    if (c.ram_free) |free| {
        try std.testing.expect(placement.ram_plan.ram.hostBytes() <= free);
    }

    try std.testing.expect(placement.plan.n_slots >= 1);
    try std.testing.expectEqual(r.window.base, placement.plan.window);
}

test "resolve: no window past the ceiling, no plan past the RAM it was given" {
    if (comptime build_options.use_vulkan_fused_ops) {
        return error.SkipZigTest;
    }

    try prop.forAll(.{ .site = 0x7265736f6c766521 }, {}, Case, genCase, checkCase);
}

// -- tests: the device oracle cases -----------------------------------------

/// The weight census of SmolLM2-135M-Instruct-Q8_0: 30 equal layers and a tied
/// head. The ledger lines of the device cases state 50 MiB for six layers.
fn smollm2Model() ModelNeeds {
    var m: ModelNeeds = .{ .n_layers = 30, .layer_weights = @splat(0), .head_weights = 30_083_328 };
    for (m.layer_weights[0..30]) |*w| {
        w.* = 3_764_736;
    }

    m.weights = 143_025_408;
    m.scratch = .initFill(64 * mib);
    m.logits_row = 49_152 * 4;
    return m;
}

/// The weight census of Qwen3.5-2B-Q8_0: every fourth layer is full attention
/// and lighter, and the head is tied. The ledger lines state 860 MiB for six
/// layers.
fn qwenModel() ModelNeeds {
    var m: ModelNeeds = .{
        .n_layers = 24,
        .layer_weights = @splat(0),
        .head_weights = 540_352_512,
    };
    for (m.layer_weights[0..24], 0..) |*w, i| {
        w.* = if (i % 4 == 3) 55_724_032 else 62_575_232;
    }

    m.weights = 2_001_050_880;
    m.scratch = .initFill(256 * mib);
    m.logits_row = 248_320 * 4;
    return m;
}

/// The device of the capture: the storage range it reports, which no case of
/// the default storage range passes. The cases log no VRAM cut, so any figure
/// that holds every case stands for the live budget.
const capture_device: DeviceCapacity = .{
    .vram = 12 << 30,
    .driver = .other,
    .buffer_limits = .{
        .storage_range = 128 << 20,
        .allocation_size = 2 << 30,
        .offset_alignment = 16,
    },
    .host_heap = null,
};

/// One case of the device boot-log oracle: the command, its flags, the storage
/// range, and the figures its log lines state. The RAM figures are MiB.
const DeviceCase = struct {
    name: []const u8,
    kind: Kind,
    qwen: bool,
    input: Input,
    storage_range: u64 = 128 << 20,
    /// The live VRAM budget and the free host RAM, in MiB. A small figure
    /// makes the VRAM budgets refuse.
    vram_mib: u64 = 12 * 1024,
    ram_mib: u64 = 64 * 1024,
    /// The window a clamped case cuts to.
    clamp_window: u32 = 131_072,
    /// The split of the placement line, for a `--gpu-layers` case.
    host_layers: ?u32 = null,
    /// True when the window line names the storage-buffer range.
    clamped: bool = false,
    want: DeviceWant,
};

/// The figures of a placement case, in MiB.
const PlacementWant = struct {
    tag: device_placement.PlacementKind,
    slots: u32,
    window: u32,
    vram_kv_mib: u64 = 0,
    host_kv_mib: u64 = 0,
    blobs_mib: u64 = 0,
    prefix_mib: u64 = 0,
    stages_mib: u64 = 0,
};

const DeviceWant = union(enum) { placement: PlacementWant, refused: std.meta.Tag(Refusal) };

fn refused(tag: std.meta.Tag(Refusal)) DeviceWant {
    return .{ .refused = tag };
}

/// A fused placement of a run or bench boot: the KV lives on the device.
fn fused(slots: u32, window: u32, vram_kv_mib: u64) DeviceWant {
    return .{ .placement = .{
        .tag = .fused,
        .slots = slots,
        .window = window,
        .vram_kv_mib = vram_kv_mib,
    } };
}

/// A hybrid placement of a run or bench boot: the KV lives on the host.
fn hybrid(slots: u32, window: u32, host_kv_mib: u64) DeviceWant {
    return .{ .placement = .{
        .tag = .hybrid,
        .slots = slots,
        .window = window,
        .host_kv_mib = host_kv_mib,
    } };
}

/// The same placements of a serve boot, which add the prefix and the swap stages.
fn fusedS(slots: u32, window: u32, vram_kv_mib: u64, prefix_mib: u64, stages_mib: u64) DeviceWant {
    var w = fused(slots, window, vram_kv_mib);
    w.placement.prefix_mib = prefix_mib;
    w.placement.stages_mib = stages_mib;
    return w;
}

fn hybridS(slots: u32, window: u32, host_kv_mib: u64, prefix_mib: u64, stages_mib: u64) DeviceWant {
    var w = hybrid(slots, window, host_kv_mib);
    w.placement.prefix_mib = prefix_mib;
    w.placement.stages_mib = stages_mib;
    return w;
}

/// A placement that also holds weight blobs in RAM.
fn blobs(blobs_mib: u64, want: DeviceWant) DeviceWant {
    var w = want;
    w.placement.blobs_mib = blobs_mib;
    return w;
}

/// The serve input of a device boot: four sessions, a decode width of four.
fn gpu4(over: anytype) Input {
    return serveIn(.{ .max_sessions = 4, .structural_slots = 4, .batch = 4 }, over);
}

const gpu2: Input = gpu4(.{ .max_sessions = 2, .structural_slots = 2, .batch = 2 });
const pinned16: Input = gpu4(.{
    .engine = gl6,
    .max_sessions = 16,
    .structural_slots = 16,
    .slots_req = 16,
});
const vram_slots2: Input = gpu4(.{ .batch = 2, .slots_req = 2 });
const kv_vram512: Input = gpu4(.{ .batch = 2, .kv_vram_bytes = 512 * mib });
const kv_vram1: Input = gpu4(.{ .batch = 2, .kv_vram_bytes = 1 * mib });
const auto_in: Input = .{ .engine = auto };
const gl0_in: Input = .{ .engine = gl0 };
const glall30_in: Input = .{ .engine = .{ .gpu_layers = .{ .count = 30 } } };
const glall24_in: Input = .{ .engine = .{ .gpu_layers = .{ .count = 24 } } };

/// Case fields that name the storage range or the VRAM budget of a capture.
const range_1gib = .{ .storage_range = 1 << 30 };
const range_64mib = .{ .storage_range = 64 << 20, .clamp_window = 65_536, .clamped = true };
const tight_vram = .{ .vram_mib = 512, .clamped = true };

/// Cases of one kind and model. Each tuple holds a label, an input, a want, and optional
/// case fields.
fn deviceCases(
    comptime kind: Kind,
    comptime model: Model,
    comptime cases: anytype,
) [cases.len]DeviceCase {
    var out: [cases.len]DeviceCase = undefined;
    inline for (cases, 0..) |c, i| {
        out[i] = .{
            .name = @tagName(kind) ++ "-" ++ model.label() ++ "-" ++ c[0],
            .kind = kind,
            .qwen = model == .qwen,
            .input = asInput(c[1]),
            .want = c[2],
        };
        if (c.len == 4) {
            out[i] = overlay(out[i], c[3]);
        }
    }

    return out;
}

const device_cases =
    deviceCases(.run, smollm, .{
        .{ "default", .{}, fused(1, 8192, 360) },
        .{ "maxseq512", .{ .engine = seq512 }, fused(1, 512, 22) },
        .{ "f16", .{ .engine = f16kv }, fused(1, 8192, 180) },
        .{ "gl6", .{ .engine = gl6 }, hybrid(1, 8192, 288), .{ .host_layers = 24 } },
        .{ "glauto", auto_in, fused(1, 8192, 360), .{ .host_layers = 0 } },
        .{ "range1073741824", .{}, fused(1, 8192, 360), range_1gib },
        .{ "gl31", .{ .engine = gl31 }, refused(.gpu_layers_past_model) },
    }) ++
    deviceCases(.serve, smollm, .{
        .{ "default", gpu4(.{}), fusedS(4, 2816, 495, 1024, 247) },
        .{ "sessions2", gpu2, fusedS(2, 2816, 247, 1024, 247) },
        .{ "maxseq1024", gpu4(.{ .engine = seq1024 }), fusedS(4, 1024, 180, 1024, 90) },
        .{ "kvram64", gpu4(.{ .kv_ram_bytes = 64 * mib }), fusedS(4, 2816, 495, 64, 247) },
        .{ "kvram1", gpu4(.{ .kv_ram_bytes = 1 * mib }), fusedS(4, 2816, 495, 1, 247) },
        .{ "f16", gpu4(.{ .engine = f16kv }), fusedS(4, 5632, 495, 1024, 247) },
        .{
            "gl6",
            gpu4(.{ .engine = gl6 }),
            hybridS(4, 2816, 396, 1024, 49),
            .{ .host_layers = 24 },
        },
        .{
            "glauto",
            gpu4(.{ .engine = auto }),
            fusedS(4, 2816, 495, 1024, 247),
            .{ .host_layers = 0 },
        },
        .{ "range1073741824", gpu4(.{}), fusedS(4, 2816, 495, 1024, 247), range_1gib },
        .{ "gl31", gpu4(.{ .engine = gl31 }), refused(.gpu_layers_past_model) },
        .{ "gl6-slots-pinned", pinned16, refused(.hybrid_slots) },
        .{ "vramslots2", vram_slots2, blobs(1080, fusedS(2, 8192, 720, 1024, 512)) },
        .{ "vramslots2-ram-small", vram_slots2, refused(.blob_ram), .{ .ram_mib = 1300 } },
        .{ "kvvram512", kv_vram512, fusedS(4, 2816, 495, 1024, 247) },
        .{ "kvvram-tiny", kv_vram1, refused(.kv_vram_small) },
    }) ++
    deviceCases(.bench, smollm, .{
        .{ "default", .{}, fused(1, 8192, 360) },
        .{ "maxseq512", .{ .engine = seq512 }, fused(1, 512, 22) },
        .{ "f16", .{ .engine = f16kv }, fused(1, 8192, 180) },
        .{ "gl0", gl0_in, refused(.whole_model_split), .{ .host_layers = 30 } },
        .{ "gl6", .{ .engine = gl6 }, hybrid(1, 8192, 288), .{ .host_layers = 24 } },
        .{ "glall", glall30_in, refused(.whole_model_split), .{ .host_layers = 0 } },
        .{ "glauto", auto_in, refused(.whole_model_split), .{ .host_layers = 0 } },
    }) ++
    deviceCases(.run, qwen, .{
        .{ "default", .{}, fused(1, 131072, 1555), .{ .clamped = true } },
        .{ "maxseq512", .{ .engine = seq512 }, fused(1, 512, 25) },
        .{
            "gl6",
            .{ .engine = gl6 },
            hybrid(1, 131072, 1038),
            .{ .host_layers = 18, .clamped = true },
        },
        .{ "glauto", auto_in, fused(1, 131072, 1555), .{ .host_layers = 0, .clamped = true } },
        .{ "range1073741824", .{}, fused(1, 174592, 2065), range_1gib },
        .{ "gl6-vram-small", .{ .engine = gl6 }, refused(.layer_split_vram), tight_vram },
        .{ "range64MiB", .{}, fused(1, 65_536, 787), range_64mib },
    }) ++
    deviceCases(.serve, qwen, .{
        .{ "default", gpu4(.{}), fusedS(4, 10752, 581, 1024, 290) },
        .{ "sessions2", gpu2, fusedS(2, 10752, 290, 1024, 290) },
        .{ "maxseq1024", gpu4(.{ .engine = seq1024 }), fusedS(4, 1024, 125, 1024, 62) },
        .{ "kvram64", gpu4(.{ .kv_ram_bytes = 64 * mib }), fusedS(4, 10752, 581, 64, 290) },
        .{ "kvram1", gpu4(.{ .kv_ram_bytes = 1 * mib }), fusedS(4, 10752, 581, 1, 290) },
        .{
            "gl6",
            gpu4(.{ .engine = gl6 }),
            hybridS(4, 10752, 395, 1024, 92),
            .{ .host_layers = 18 },
        },
        .{
            "glauto",
            gpu4(.{ .engine = auto }),
            fusedS(4, 10752, 581, 1024, 290),
            .{ .host_layers = 0 },
        },
        .{ "range1073741824", gpu4(.{}), fusedS(4, 10752, 581, 1024, 290), range_1gib },
    }) ++
    deviceCases(.bench, qwen, .{
        .{ "default", .{}, fused(1, 131072, 1555), .{ .clamped = true } },
        .{ "maxseq512", .{ .engine = seq512 }, fused(1, 512, 25) },
        .{ "range1073741824", .{}, fused(1, 174592, 2065), range_1gib },
        .{ "gl0", gl0_in, refused(.whole_model_split), .{ .host_layers = 24, .clamped = true } },
        .{
            "gl6",
            .{ .engine = gl6 },
            hybrid(1, 131072, 1038),
            .{ .host_layers = 18, .clamped = true },
        },
        .{
            "glall",
            glall24_in,
            refused(.whole_model_split),
            .{ .host_layers = 0, .clamped = true },
        },
        .{ "glauto", auto_in, refused(.whole_model_split), .{ .host_layers = 0, .clamped = true } },
    });

/// The refusal of a device placement: the placement itself, or the RAM plan of the placement it
/// took.
fn deviceRefusal(placement: Result(device_placement.Placement)) ?Refusal {
    const taken = switch (placement) {
        .refused => |r| return r,
        .ok => |v| v,
    };

    return switch (taken) {
        .fused => |f| if (f.ram_plan == .refused) f.ram_plan.refused else null,
        .hybrid => |h| if (h.ram_plan == .refused) h.ram_plan.refused else null,
        .cpu => |c| if (c == .refused) c.refused else null,
    };
}

/// The window, slots, VRAM KV, and RAM plan of the placement a device case takes.
fn deviceShape(placement: device_placement.Placement) struct {
    slots: u32,
    window: u32,
    vram_kv: u64,
    ram: kv_budget.LayerSplit.Ram,
} {
    return switch (placement) {
        .fused => |f| .{
            .slots = f.plan.n_slots,
            .window = f.plan.window,
            .vram_kv = f.plan.vram.kv,
            .ram = f.ram_plan.ok.ram,
        },
        .hybrid => |h| .{
            .slots = h.plan.?.n_slots,
            .window = h.plan.?.window,
            .vram_kv = 0,
            .ram = h.ram_plan.ok.ram,
        },
        .cpu => |c| .{
            .slots = c.ok.plan.n_slots,
            .window = c.ok.plan.window,
            .vram_kv = 0,
            .ram = c.ok.ram_plan.ram,
        },
    };
}

test "mostSessions: VRAM and the storage range bound the count" {
    const case = struct {
        fn most(range: u64, vram_mib: u64, cap: u16) ?u16 {
            var device = capture_device;
            device.buffer_limits.storage_range = range;
            device.vram = vram_mib * mib;
            const resources: Resources = .{
                .ram_free = 32 << 30,
                .model = qwenModel(),
                .device = device,
            };
            return mostSessions(.{}, qwen_entry, qwenCard(), resources, cap);
        }
    };

    // The 128 MiB range holds 12 slots at the serve window. With a 1 GiB range the VRAM decides:
    // 7/8 of 16 GiB less the weights, the scratch, and the logits of this fixture leaves 12,163
    // MiB, and a slot costs 145.3 MiB.
    try std.testing.expectEqual(@as(?u16, 12), case.most(128 << 20, 16 << 10, 128));
    try std.testing.expectEqual(@as(?u16, 83), case.most(1 << 30, 16 << 10, 128));
    // The cap binds first, and a budget below the weights fits no session.
    try std.testing.expectEqual(@as(?u16, 4), case.most(1 << 30, 16 << 10, 4));
    try std.testing.expectEqual(@as(?u16, null), case.most(1 << 30, 512, 128));
}

test "mostSessions: every count it returns plans a slot per session, and more VRAM never cuts it" {
    const models = [_]struct { card: loader.ModelCard, need: ModelNeeds, entry: Entry }{
        .{ .card = qwenCard(), .need = qwenModel(), .entry = qwen_entry },
        .{ .card = smollm2Card(), .need = smollm2Model(), .entry = smollm2_entry },
    };

    for (models) |m| {
        var last: u16 = 0;
        var vram_mib: u64 = 1 << 9;
        while (vram_mib <= 32 << 10) : (vram_mib *= 2) {
            var device = capture_device;
            device.vram = vram_mib * mib;
            const resources: Resources = .{
                .ram_free = 64 << 30,
                .model = m.need,
                .device = device,
            };
            const most = mostSessions(.{}, m.entry, m.card, resources, 128) orelse continue;

            try std.testing.expect(most >= last);
            last = most;

            const shaped = withAllVram(.{}, most);
            const boot = resolve(.serve, shaped, m.entry, m.card, .{ .ram_free = 64 << 30 }).ok;
            const placed = device_placement.choosePlacement(
                .serve,
                shaped,
                m.card,
                boot.early.kv_dtype,
                boot.window,
                resources,
            ).placement.ok.fused;
            try std.testing.expect(placed.plan.n_slots >= most);
            try std.testing.expect(kv_budget.planFits(placed.caps, placed.plan));
        }

        try std.testing.expect(last >= 1);
    }
}

test "mostSessions: a host with no device stops at the decode width it holds" {
    const resources: Resources = .{ .ram_free = 64 << 30 };
    const cap: u16 = @intCast(limits.max_batch);
    const most = mostSessions(.{}, qwen_entry, qwenCard(), resources, cap);
    if (comptime build_options.use_vulkan_fused_ops) return error.SkipZigTest;

    try std.testing.expectEqual(@as(?u16, cap), most);
    // A RAM figure below one session fits no count.
    const small: Resources = .{ .ram_free = 1 << 20 };
    const none = mostSessions(.{}, qwen_entry, qwenCard(), small, cap);
    try std.testing.expectEqual(@as(?u16, null), none);
}

test "resolve: the device oracle cases resolve to their logged split, window, slots, and RAM" {
    for (device_cases) |case| {
        const card = if (case.qwen) qwenCard() else smollm2Card();
        const entry = if (case.qwen) qwen_entry else smollm2_entry;
        var device = capture_device;
        device.buffer_limits.storage_range = case.storage_range;
        device.vram = case.vram_mib * mib;
        const resources: Resources = .{
            .ram_free = case.ram_mib * mib,
            .model = if (case.qwen) qwenModel() else smollm2Model(),
            .device = device,
        };
        // A host build resolves no device placement, so the case takes the window of
        // the boot and calls the device placement itself.
        const pre = early(case.kind, case.input, entry).ok;
        const base = switch (resolve(
            case.kind,
            case.input,
            entry,
            card,
            .{ .ram_free = resources.ram_free },
        )) {
            .ok => |r| r.window,
            .refused => return error.TestUnexpectedResult,
        };

        const dev = device_placement.choosePlacement(
            case.kind,
            case.input,
            card,
            pre.kv_dtype,
            base,
            resources,
        );
        errdefer std.debug.print("case {s}\n", .{case.name});

        if (case.host_layers) |want| {
            try std.testing.expectEqual(want, dev.layer_choice.?.layer_split.?.host_layers);
        }

        if (case.host_layers == null and case.want != .refused) {
            try std.testing.expect(dev.layer_choice == null);
        }

        switch (case.want) {
            .refused => |tag| try std.testing.expectEqual(
                tag,
                std.meta.activeTag(
                    deviceRefusal(dev.placement) orelse return error.TestUnexpectedResult,
                ),
            ),
            .placement => |w| {
                const placement = dev.placement.ok;
                try std.testing.expectEqual(w.tag, std.meta.activeTag(placement));
                const got = deviceShape(placement);
                try std.testing.expectEqual(w.slots, got.slots);
                try std.testing.expectEqual(w.window, got.window);
                try std.testing.expectEqual(w.vram_kv_mib, got.vram_kv / mib);
                try std.testing.expectEqual(w.host_kv_mib, got.ram.host_kv / mib);
                try std.testing.expectEqual(w.blobs_mib, got.ram.blobs / mib);
                try std.testing.expectEqual(w.prefix_mib, got.ram.prefix / mib);
                try std.testing.expectEqual(w.stages_mib, got.ram.swap_stages / mib);
                // The run of a llama model states the all-device placement.
                if (placement == .fused and case.kind == .run and !case.qwen) {
                    const report = placement.fused.report.?;
                    try std.testing.expectEqual(@as(u32, 0), report.host_layers);
                }
            },
        }

        const clamp = if (dev.layer_choice) |p|
            p.clamp
        else if (dev.placement == .ok and dev.placement.ok == .fused)
            dev.placement.ok.fused.clamp
        else
            null;

        try std.testing.expectEqual(case.clamped, clamp != null);
        if (clamp) |c| {
            // The logged line: 178782208 bytes at 174592 positions, past the
            // storage-buffer range of 134217728 bytes.
            try std.testing.expectEqual(@as(u64, 178_782_208), c.need);
            try std.testing.expectEqual(case.storage_range, c.limit.value);
            try std.testing.expectEqual(case.clamp_window, c.window);
        }
    }
}

/// The device placement of a SmolLM2 boot. With `rotated`, the card holds a rotation, as the card
/// of a file with folded weights does.
fn placeSmollm2(kind: Kind, input: Input, rotated: bool) !device_placement.DevicePlacement {
    return placeSmollm2At(kind, input, rotated, capture_device.vram);
}

/// `placeSmollm2` on a device with `vram` bytes of live budget.
fn placeSmollm2At(
    kind: Kind,
    input: Input,
    rotated: bool,
    vram: u64,
) !device_placement.DevicePlacement {
    var card = smollm2Card();
    if (rotated) {
        card.hadamard_rotation = .{
            .block = limits.hadamard_block,
            .sign_widths = &.{},
            .sign_values = &.{},
            .weight_names = &.{},
            .head_regroup = null,
        };
    }

    var device = capture_device;
    device.vram = vram;
    const resources: Resources = .{
        .ram_free = 64 << 30,
        .model = smollm2Model(),
        .device = device,
    };
    const pre = early(kind, input, smollm2_entry).ok;
    const ram: Resources = .{ .ram_free = resources.ram_free };
    const base = switch (resolve(kind, input, smollm2_entry, card, ram)) {
        .ok => |r| r.window,
        .refused => return error.TestUnexpectedResult,
    };
    return device_placement.choosePlacement(kind, input, card, pre.kv_dtype, base, resources);
}

test "choosePlacement: a pinned split of a model with folded weights refuses" {
    const split_inputs = [_]struct { kind: Kind, input: Input }{
        .{ .kind = .run, .input = .{ .engine = gl6 } },
        .{ .kind = .bench, .input = .{ .engine = gl6 } },
        .{ .kind = .serve, .input = gpu4(.{ .engine = gl6 }) },
    };
    for (split_inputs) |c| {
        // The same boot takes the hybrid placement when the card holds no rotation.
        const plain = try placeSmollm2(c.kind, c.input, false);
        try std.testing.expect(plain.placement.ok == .hybrid);

        const rotated = try placeSmollm2(c.kind, c.input, true);
        const refusal = rotated.placement.refused.rotation_split;
        try std.testing.expectEqual(@as(u32, 24), refusal.host_layers);
        try std.testing.expectEqual(@as(u32, 30), refusal.n_layers);
        // The lines before the split still name it.
        try std.testing.expectEqual(@as(u32, 24), rotated.layer_choice.?.layer_split.?.host_layers);
    }

    // A whole-model placement applies the rotation, so the resolver takes it.
    const whole = [_]struct { kind: Kind, input: Input }{
        .{ .kind = .run, .input = .{} },
        .{ .kind = .run, .input = auto_in },
        .{ .kind = .serve, .input = gpu4(.{}) },
    };
    for (whole) |c| {
        const rotated = try placeSmollm2(c.kind, c.input, true);
        try std.testing.expect(rotated.placement.ok == .fused);
    }
}

test "choosePlacement: an auto split of a model with folded weights takes the host" {
    // The budget holds some layers of the model and not all of them.
    const small_vram: u64 = 400 * mib;
    const kinds = [_]struct { kind: Kind, input: Input }{
        .{ .kind = .run, .input = auto_in },
        .{ .kind = .serve, .input = gpu4(.{ .engine = auto }) },
    };
    for (kinds) |c| {
        const plain = try placeSmollm2At(c.kind, c.input, false, small_vram);
        try std.testing.expect(plain.placement.ok == .hybrid);
        try std.testing.expect(!plain.layer_choice.?.all_host);
        const interior = plain.layer_choice.?.layer_split.?.host_layers;
        try std.testing.expect(interior > 0 and interior < 30);

        // With a rotation, the same boot runs every layer on the host and states it.
        const rotated = try placeSmollm2At(c.kind, c.input, true, small_vram);
        try std.testing.expect(rotated.placement.ok == .cpu);
        try std.testing.expect(rotated.placement.ok.cpu == .ok);
        try std.testing.expect(rotated.layer_choice.?.all_host);
        try std.testing.expectEqual(@as(u32, 30), rotated.layer_choice.?.layer_split.?.host_layers);
        try std.testing.expect(rotated.layer_choice.?.selects.? == .cpu);
    }

    // A pinned count on the same card still refuses, and a card that holds the model stays fused.
    const pinned = try placeSmollm2At(.run, .{ .engine = gl6 }, true, 12 << 30);
    try std.testing.expect(pinned.placement.refused == .rotation_split);
    const fits = try placeSmollm2At(.run, auto_in, true, 12 << 30);
    try std.testing.expect(fits.placement.ok == .fused);
    try std.testing.expect(!fits.layer_choice.?.all_host);

    // A bench measures the budget split, so its auto split keeps the layers on both and refuses.
    const bench = try placeSmollm2At(.bench, auto_in, true, small_vram);
    try std.testing.expect(bench.placement.refused == .rotation_split);
    try std.testing.expectEqual(Kind.bench, bench.placement.refused.rotation_split.kind);
    try std.testing.expect(!bench.layer_choice.?.all_host);
    const interior = bench.layer_choice.?.layer_split.?.host_layers;
    try std.testing.expect(interior > 0 and interior < 30);
    const bench_plain = try placeSmollm2At(.bench, auto_in, false, small_vram);
    try std.testing.expect(bench_plain.placement.ok == .hybrid);
}

test {
    _ = device_placement;
}

test "choosePlacement: a model with frame needs plans its frames beside the KV plan" {
    // 24 layers of 256 experts in frames of 4 MiB: 24 GiB of experts beside 2 GiB of the rest.
    var m = qwenModel();
    var x: expert_frames.FrameNeeds = .{
        .n_layers = 24,
        .frame_bytes = @splat(0),
        .experts = 256,
        .row_picks = 8,
        .spare_frames = 8,
    };
    @memset(x.frame_bytes[0..24], 4 * mib);
    m.resident = m.weights;
    m.weights += 256 * x.rowBytes();
    m.experts = x;
    var device = capture_device;
    device.vram = 16 << 30;
    const resources: Resources = .{ .ram_free = 32 << 30, .model = m, .device = device };
    const card = qwenCard();

    const FramesCase = struct { kind: Kind, flag: ?FramesFlag };
    const cases = [_]FramesCase{
        .{ .kind = .run, .flag = null },
        .{ .kind = .run, .flag = .all },
        .{ .kind = .serve, .flag = null },
        .{ .kind = .serve, .flag = .all },
        .{ .kind = .bench, .flag = .auto },
        .{ .kind = .run, .flag = .{ .count = 16 } },
    };
    for (cases) |case| {
        const input: Input = .{ .expert_frames = case.flag };
        const boot = resolve(case.kind, input, qwen_entry, card, .{ .ram_free = 32 << 30 }).ok;
        const dev = device_placement.choosePlacement(
            case.kind,
            input,
            card,
            boot.early.kv_dtype,
            boot.window,
            resources,
        );
        // No flag is `auto` on serve.
        const flag: FramesFlag = case.flag orelse if (case.kind == .serve) .auto else .all;
        if (flag == .all) {
            const refusal = dev.placement.refused.expert_frames_needed;
            try std.testing.expectEqual(case.kind, refusal.kind);
            try std.testing.expect(refusal.need_all > 24 << 30);
            try std.testing.expectEqual(limits.vramUsable(.other, 16 << 30), refusal.usable);
            continue;
        }

        // The weights of the plan are the resident weights, the tables, and the frames.
        const f = dev.placement.ok.fused;
        const frames = f.frames.?;
        const tables = x.tableBytes(16);
        const weights = m.resident + tables + frames.plan.device_bytes;
        try std.testing.expectEqual(weights, f.plan.vram.weights);
        try std.testing.expect(kv_budget.planFits(f.caps, f.plan));
        try std.testing.expectEqual(@as(u32, 256), frames.plan.dev + frames.plan.host);
        if (flag == .count) {
            try std.testing.expectEqual(@as(u32, 16), frames.plan.dev);
        }
        if (flag == .auto) {
            // The plan keeps one frame row free, and a second free row does not fit beside it.
            const used = f.plan.vram.weights + f.plan.vram.kv + f.plan.vram.logits +
                f.plan.vram.scratch;
            const usable = limits.vramUsable(.other, 16 << 30);
            try std.testing.expect(used + x.rowBytes() <= usable);
            try std.testing.expect(used + 2 * x.rowBytes() > usable);
        }
    }
}

/// The model of the test above on a 16 GiB device: 24 GiB of experts beside 2 GiB of the rest.
fn framesResources() Resources {
    var m = qwenModel();
    var x: expert_frames.FrameNeeds = .{
        .n_layers = 24,
        .frame_bytes = @splat(0),
        .experts = 256,
        .row_picks = 8,
        .spare_frames = 8,
    };
    @memset(x.frame_bytes[0..24], 4 * mib);
    m.resident = m.weights;
    m.weights += 256 * x.rowBytes();
    m.experts = x;
    var device = capture_device;
    device.vram = 16 << 30;
    return .{ .ram_free = 32 << 30, .model = m, .device = device };
}

test "choosePlacement: the serve plan of a model with frame needs gives the KV of each slot first" {
    const resources = framesResources();
    const x = resources.model.?.experts.?;
    const card = qwenCard();

    // One and four sessions with no flag: the KV of each slot comes before the frames.
    var dev: [2]u32 = undefined;
    var device_bytes: [2]u64 = undefined;
    for ([_]u16{ 1, 4 }, &dev, &device_bytes) |n, *frames_out, *bytes_out| {
        const input: Input = .{
            .serve = .{ .max_sessions = n, .structural_slots = n, .batch = n },
        };
        const boot = resolve(.serve, input, qwen_entry, card, .{ .ram_free = 32 << 30 }).ok;
        const placed = device_placement.choosePlacement(
            .serve,
            input,
            card,
            boot.early.kv_dtype,
            boot.window,
            resources,
        );
        const f = placed.placement.ok.fused;
        try std.testing.expectEqual(@as(u32, n), f.plan.n_slots);
        try std.testing.expect(kv_budget.planFits(f.caps, f.plan));
        frames_out.* = f.frames.?.plan.dev;
        bytes_out.* = f.plan.vram.kv + f.plan.vram.logits;
    }

    // The device frames that four slots lose hold the bytes of the three slots they add.
    const row = x.rowBytes();
    const lost = dev[0] - dev[1];
    const added = device_bytes[1] - device_bytes[0];
    try std.testing.expect(lost >= 1);
    try std.testing.expect(@as(u64, lost - 1) * row < added);
    try std.testing.expect(added <= @as(u64, lost + 1) * row);
}

test "choosePlacement: pinned serve slots with auto frames take the base window, not the ceiling" {
    const resources = framesResources();
    const card = qwenCard();
    const pinned = serveIn(.{ .max_sessions = 2, .structural_slots = 2, .batch = 2 }, .{
        .slots_req = 2,
    });
    const boot = resolve(.serve, pinned, qwen_entry, card, .{ .ram_free = 32 << 30 }).ok;
    // The case holds only for a model whose ceiling is past its default window.
    try std.testing.expect(boot.window.base < boot.window.ceiling);

    const placed = device_placement.choosePlacement(
        .serve,
        pinned,
        card,
        boot.early.kv_dtype,
        boot.window,
        resources,
    ).placement.ok.fused;
    try std.testing.expectEqual(@as(u32, 2), placed.plan.n_slots);
    try std.testing.expectEqual(boot.window.base, placed.plan.window);

    // The frames get the VRAM that a slot for each session at the base window leaves.
    const structural = serveIn(.{ .max_sessions = 2, .structural_slots = 2, .batch = 2 }, .{});
    const plain = device_placement.choosePlacement(
        .serve,
        structural,
        card,
        boot.early.kv_dtype,
        boot.window,
        resources,
    ).placement.ok.fused;
    try std.testing.expectEqual(plain.plan.window, placed.plan.window);
    try std.testing.expectEqual(plain.plan.vram.kv, placed.plan.vram.kv);
    const dev = placed.frames.?.plan.dev;
    try std.testing.expect(dev + 1 >= plain.frames.?.plan.dev);

    // A named window stands in for the default.
    var named = pinned;
    named.engine.max_seq = boot.window.base * 2;
    const named_boot = resolve(.serve, named, qwen_entry, card, .{ .ram_free = 32 << 30 }).ok;
    const wide = device_placement.choosePlacement(
        .serve,
        named,
        card,
        named_boot.early.kv_dtype,
        named_boot.window,
        resources,
    ).placement.ok.fused;
    try std.testing.expectEqual(boot.window.base * 2, wide.plan.window);
    try std.testing.expect(wide.frames.?.plan.dev < dev);
}

const test_fakes = @import("../runtime/testing/test_fakes.zig");

const inkling_entry: Entry = .{
    .pub_name = "Inkling-2",
    .chat_template_kind = .chatml_smollm2,
    .kv_dtype_default = .f32,
};

/// The device placement of a serve boot of the Inkling-2 test card, whose runners cannot evict.
fn placeInkling(input: Input) device_placement.DevicePlacement {
    const card = test_fakes.testCard(.inkling2_loop);
    var m: ModelNeeds = .{
        .n_layers = card.n_layers,
        .layer_weights = @splat(0),
        .head_weights = 0,
    };
    for (m.layer_weights[0..card.n_layers]) |*w| {
        w.* = 16 * mib;
    }
    m.weights = card.n_layers * 16 * mib;
    m.scratch = .initFill(64 * mib);
    m.logits_row = card.vocab_size * 4;
    const resources: Resources = .{ .ram_free = 64 << 30, .model = m, .device = capture_device };
    const pre = early(.serve, input, inkling_entry).ok;
    const base = resolve(.serve, input, inkling_entry, card, .{ .ram_free = 64 << 30 }).ok.window;
    return device_placement.choosePlacement(.serve, input, card, pre.kv_dtype, base, resources);
}

test "serve: a fused runner that cannot evict refuses fewer slots than sessions" {
    // `--vram-slots 2` for four sessions names the flag that set the count.
    const pinned = placeInkling(vram_slots2).placement.refused.slots_no_swap;
    try std.testing.expectEqual(@as(u32, 2), pinned.slots);
    try std.testing.expectEqual(@as(u16, 4), pinned.sessions);
    try std.testing.expect(!pinned.kv_vram);

    // A `--kv-vram` budget that holds fewer slots than sessions names the budget.
    const by_budget = placeInkling(gpu4(.{
        .engine = seq1024,
        .max_sessions = 16,
        .kv_vram_bytes = 2 << 30,
    }));
    const budgeted = by_budget.placement.refused.slots_no_swap;
    try std.testing.expect(budgeted.slots < 16);
    try std.testing.expect(budgeted.kv_vram);

    // A slot for each session resolves, with no prefix cache and no prefix byte in the RAM plan.
    const resident = placeInkling(gpu4(.{})).placement.ok.fused;
    try std.testing.expectEqual(@as(u32, 4), resident.plan.n_slots);
    try std.testing.expectEqual(PrefixCache.off, resident.prefix);
    try std.testing.expectEqual(@as(u64, 0), resident.ram_plan.ok.ram.prefix);
    const named = placeInkling(gpu4(.{ .kv_ram_bytes = 64 * mib })).placement.ok.fused;
    try std.testing.expectEqual(PrefixCache.off, named.prefix);
    try std.testing.expectEqual(@as(u64, 0), named.ram_plan.ok.ram.prefix);
}

test "serve: a small --kv-vram counts every session when the fused runner cannot evict" {
    // Each row: a runner that cannot evict, then one that can. Both boot two decode rows.
    const no_swap = placeInkling(kv_vram1).placement.refused.kv_vram_small;
    try std.testing.expect(!no_swap.evicts);
    try std.testing.expectEqual(@as(u64, 4), no_swap.rows);

    const swap = (try placeSmollm2(.serve, kv_vram1, false)).placement.refused.kv_vram_small;
    try std.testing.expect(swap.evicts);
    try std.testing.expectEqual(@as(u64, 2), swap.rows);
}

test "serve: a CPU runner refuses slots past max_batch, and one that cannot evict keeps no cache" {
    const card = test_fakes.testCard(.inkling2_loop);
    const window: Window = .{ .base = 1024, .ceiling = 1024, .flag = 1024, .session_bytes = 0 };
    const cap: u16 = @intCast(limits.max_batch);
    const resources: Resources = .{ .ram_free = null };

    // The CPU runner holds at most `limits.max_batch` slots, in every family.
    const past = serveIn(.{ .max_sessions = cap + 1, .structural_slots = cap + 1 }, .{});
    const inkling = hostPlacement(.serve, past, card, .f32, window, resources).refused;
    try std.testing.expectEqual(cap + 1, inkling.cpu_slots_past_batch);
    const llama = hostPlacement(.serve, past, smollm2Card(), .f32, window, resources).refused;
    try std.testing.expectEqual(cap + 1, llama.cpu_slots_past_batch);

    // The Inkling-2 CPU runner cannot evict: no prefix cache, no prefix byte in the RAM plan.
    const fits = hostPlacement(.serve, serve4(.{}), card, .f32, window, resources).ok;
    try std.testing.expectEqual(PrefixCache.off, fits.prefix);
    try std.testing.expectEqual(@as(u64, 0), fits.ram_plan.ram.prefix);
    const small = hostPlacement(.serve, serve4(.{}), smollm2Card(), .f32, window, resources).ok;
    try std.testing.expectEqual(PrefixCache.default, small.prefix);
    try std.testing.expectEqual(limits.serve_prefix_ram_default, small.ram_plan.ram.prefix);
}

test "resolve: a --draft-max refusal counts the next-token layers that no runner reads" {
    var card = qwenCard();
    card.nextn_layers = 0;
    const input: Input = .{ .draft_max = 2 };
    const none = resolve(.run, input, qwen_entry, card, .{ .ram_free = null }).refused;
    try std.testing.expectEqual(@as(u32, 0), none.draft_no_block.file_layers);
    // No Inkling-2 runner reads a next-token layer, so a card with one stands for a file whose
    // layers no runner reads.
    var ink = test_fakes.testCard(.inkling2_loop);
    ink.nextn_layers = 1;
    const unread = resolve(.run, input, inkling_entry, ink, .{ .ram_free = null }).refused;
    try std.testing.expectEqual(@as(u32, 2), unread.draft_no_block.n);
    try std.testing.expectEqual(@as(u32, 1), unread.draft_no_block.file_layers);
}

const test_gguf = @import("../runtime/testing/test_gguf.zig");
const gated_attention = @import("../ops/gated_attention.zig");

const qwen4_name = "Qwen4-35B-A3B-UD-Q4_K_XL";

/// The Qwen4 test card with the context and the indexer of the real file.
fn qwen4FileCard() loader.ModelCard {
    var card = test_gguf.qwen4Card();
    card.context_length = 1 << 20;
    card.qwen4.?.indexer = .{ .heads = 4, .key_width = 128, .budget = 2048, .group = 4 };
    return card;
}

fn qwen4Entry() Entry {
    const m = registry.lookup(qwen4_name).?;
    return .{
        .pub_name = m.pub_name,
        .chat_template_kind = m.chat_template_kind,
        .kv_dtype_default = m.kv_dtype_default,
        .window = m.window,
    };
}

test "windowOf: each placement of Qwen4 takes its own ceiling and default" {
    const Want = union(enum) { window: u32, out_of_range: u32, past_gpu: u32 };
    const WindowCase = struct {
        placement: registry.Placement,
        kind: Kind,
        flag: ?u32,
        want: Want,
        /// True: the rule of a fused runner that holds the dense bound alone.
        dense_gpu: bool = false,
    };
    const cases = [_]WindowCase{
        .{ .placement = .cpu, .kind = .run, .flag = null, .want = .{ .window = 16_384 } },
        .{ .placement = .cpu, .kind = .serve, .flag = null, .want = .{ .window = 16_384 } },
        .{ .placement = .cpu, .kind = .bench, .flag = null, .want = .{ .window = 16_384 } },
        .{ .placement = .cpu, .kind = .run, .flag = 2052, .want = .{ .window = 2052 } },
        .{ .placement = .cpu, .kind = .run, .flag = 262_144, .want = .{ .window = 262_144 } },
        .{ .placement = .cpu, .kind = .run, .flag = 262_145, .want = .{ .out_of_range = 262_144 } },
        .{ .placement = .cpu, .kind = .serve, .flag = 0, .want = .{ .out_of_range = 262_144 } },
        .{ .placement = .fused, .kind = .run, .flag = null, .want = .{ .window = 16_384 } },
        .{ .placement = .fused, .kind = .serve, .flag = null, .want = .{ .window = 16_384 } },
        .{ .placement = .fused, .kind = .bench, .flag = null, .want = .{ .window = 16_384 } },
        .{ .placement = .fused, .kind = .run, .flag = 2051, .want = .{ .window = 2051 } },
        .{ .placement = .fused, .kind = .run, .flag = 2052, .want = .{ .window = 2052 } },
        .{ .placement = .fused, .kind = .serve, .flag = 262_144, .want = .{ .window = 262_144 } },
        .{
            .placement = .fused,
            .kind = .run,
            .flag = 262_145,
            .want = .{ .out_of_range = 262_144 },
        },
        .{ .placement = .fused, .kind = .run, .flag = 0, .want = .{ .out_of_range = 262_144 } },
        // A fused runner with no indexer refuses a window that only the CPU runner holds.
        .{
            .placement = .fused,
            .kind = .run,
            .flag = null,
            .want = .{ .window = 2051 },
            .dense_gpu = true,
        },
        .{
            .placement = .fused,
            .kind = .run,
            .flag = 2052,
            .want = .{ .past_gpu = 2052 },
            .dense_gpu = true,
        },
        .{
            .placement = .fused,
            .kind = .bench,
            .flag = 16_384,
            .want = .{ .past_gpu = 16_384 },
            .dense_gpu = true,
        },
        .{
            .placement = .fused,
            .kind = .run,
            .flag = 262_145,
            .want = .{ .out_of_range = 2051 },
            .dense_gpu = true,
        },
    };
    const card = qwen4FileCard();
    const ix = card.qwen4.?.indexer;
    const bound = gated_attention.denseMaxPositions(ix.budget, ix.group);
    try std.testing.expectEqual(@as(u32, 2051), bound);
    const entry_rule = qwen4Entry().window;
    var dense_rule = entry_rule;
    dense_rule.fused = .{ .ceiling = bound, .default = bound };
    for (cases) |c| {
        const rule = if (c.dense_gpu) dense_rule else entry_rule;
        const got = windowOf(c.kind, c.flag, rule, c.placement, card, .f32);
        switch (c.want) {
            .window => |want| {
                const w = got.ok;
                try std.testing.expectEqual(want, w.base);
                try std.testing.expectEqual(c.flag, w.flag);
                try std.testing.expectEqual(rule.of(c.placement).ceiling, w.ceiling);
                try std.testing.expectEqual(rule.of(c.placement).default, w.model_default);
            },
            .out_of_range => |ceiling| {
                try std.testing.expectEqual(ceiling, got.refused.window_out_of_range);
            },
            .past_gpu => |window| {
                const p = got.refused.window_past_gpu;
                try std.testing.expectEqual(c.kind, p.kind);
                try std.testing.expectEqual(window, p.window);
                try std.testing.expectEqual(bound, p.ceiling);
                try std.testing.expectEqual(@as(u32, 262_144), p.cpu_ceiling);
            },
        }
    }

    // Both placements of the entry hold the same windows.
    try std.testing.expectEqual(entry_rule.cpu, entry_rule.fused);
}

test "resolve: a Qwen4 boot with no flag takes the default of its placement" {
    const card = qwen4FileCard();
    const entry = qwen4Entry();
    const run = resolve(.run, .{}, entry, card, .{ .ram_free = null }).ok;
    try std.testing.expectEqual(@as(u32, 16_384), run.window.base);

    // A zero GPU layer count takes the CPU placement in every build.
    const host_in: Input = .{ .engine = .{ .gpu_layers = .{ .count = 0 } } };
    const host = resolve(.run, host_in, entry, card, .{ .ram_free = null }).ok;
    try std.testing.expectEqual(@as(u32, 16_384), host.window.base);
    try std.testing.expectEqual(@as(u32, 16_384), host.cpu.?.ok.plan.window);

    const serve_in = serveIn(.{}, .{ .engine = host_in.engine });
    const served = resolve(.serve, serve_in, entry, card, .{ .ram_free = null }).ok;
    try std.testing.expectEqual(@as(u32, 16_384), served.cpu.?.ok.plan.window);
}
