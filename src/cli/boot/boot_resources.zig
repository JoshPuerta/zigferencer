//! What a boot measures. `run`, `serve`, and the benches read the host and the device once
//! through these functions, and hand the resources to `resolve/resolve`.
//!
//! Logged gaps. A missing figure logs one line, so a skipped guard stays visible. The RAM line
//! prints once per boot through `PendingDeviceResolve.ram`. The heap-size line prints once per
//! process.
//!
//! Comptime. `figure` and `Payload` read a runner figure that is a plain value or an error union,
//! so a runner that refuses a file in its figures and one that never refuses share one boot path.

const std = @import("std");
const Io = std.Io;
const build_options = @import("build_options");

const context = @import("../context.zig");
const args = @import("../args.zig");
const select = @import("../select.zig");
const family = @import("../../resolve/family.zig");
const weight_check = @import("../../runtime/weight_check.zig");
const runner_surface = @import("../../runtime/runner_surface.zig");
const resolve_mod = @import("../../resolve/resolve.zig");
const dtype = @import("../../core/dtype.zig");
const kv_budget = @import("../../core/kv_budget.zig");
const limits = @import("../../core/limits.zig");
const registry = @import("../../core/registry.zig");
const loader = @import("../../io/gguf/loader.zig");
const host_memory = @import("../../os/host_memory.zig");
const thread_policy = @import("../../runtime/thread_policy.zig");
const tensor_lookup = @import("../../runtime/tensor_lookup.zig");
// The device context resolves to `void` on a CPU build, which never analyzes it.
const vulkan_ctx_mod = if (fused_build) @import("../../ops_vulkan/vulkan_ctx.zig") else void;

const log = std.log.scoped(.serve);
const fused_build = build_options.use_vulkan_fused_ops;
const device_placement = resolve_mod.device_placement;

const boot_lines = @import("boot_lines.zig");

// -- types ------------------------------------------------------------------

/// The outcome of a device attempt. `.all_host` hands the host placement back, because an auto
/// split can hold no GPU layer.
pub const DeviceAttempt = union(enum) {
    done,
    all_host: resolve_mod.Result(resolve_mod.HostPlacement),
};

/// What a device boot resolves on: the flags, the registry entry, the card, and the weight census.
pub const PendingDeviceResolve = struct {
    kind: resolve_mod.Kind,
    input: resolve_mod.Input,
    entry: resolve_mod.Entry,
    card: loader.ModelCard,
    model: resolve_mod.ModelNeeds,
    /// The RAM figure of an earlier read.
    ram: RamFigure = .unread,

    pub const RamFigure = union(enum) { unread, read: ?u64 };

    pub fn ramFree(self: *const PendingDeviceResolve, io: Io) ?u64 {
        return switch (self.ram) {
            .unread => hostRamFree(io),
            .read => |free| free,
        };
    }

    /// Measure the device of `ctxp` once and resolve the device placement. Only a device refusal
    /// can follow.
    pub fn resolveOn(
        self: *const PendingDeviceResolve,
        io: Io,
        ctxp: anytype,
    ) !resolve_mod.DevicePlacement {
        const resources: resolve_mod.Resources = .{
            .ram_free = self.ramFree(io),
            .model = self.model,
            .device = .{
                .vram = vramFigure(ctxp),
                .driver = ctxp.driver,
                .buffer_limits = ctxp.buffer_limits,
                .host_heap = ctxp.hostFrameHeapBytes(),
            },
        };
        const result = resolve_mod.resolve(self.kind, self.input, self.entry, self.card, resources);
        return switch (result) {
            .ok => |r| r.device.?,
            .refused => |r| boot_lines.refuse(io, self.entry.pub_name, r),
        };
    }
};

/// A boot after the load: what `resolve` states, and the value that a device context resolves on.
pub const LoadedBoot = struct {
    /// The boot plan of `resolve`, not a `KvPlan`.
    plan: resolve_mod.BootPlan,
    device_input: PendingDeviceResolve,
};

/// A model that `openModel` loaded and resolved. The caller closes `loaded`.
pub const OpenedModel = struct {
    policy: thread_policy.Policy,
    model: *const registry.Model,
    loaded: loader.Loaded,
    boot: LoadedBoot,
};

// -- state ------------------------------------------------------------------

/// The heap-size line of `vramFigure` prints once per process.
var heap_fallback_logged = false;

// -- api --------------------------------------------------------------------

pub const baseWindow = resolve_mod.baseWindow;

/// Measure the loaded model and resolve the boot on the resources that need no device.
pub fn resolveLoaded(
    ctx: context.Context,
    kind: resolve_mod.Kind,
    input_flags: resolve_mod.Input,
    entry: resolve_mod.Entry,
    loaded: *const loader.Loaded,
) !LoadedBoot {
    // A family without a split takes every layer on the device or none, so the plans below read
    // the whole-model value of the flag.
    var input = input_flags;
    try family.checkCpuRunner(loaded.card.arch);
    if (comptime fused_build) {
        if (wantsDevice(input)) {
            try family.checkGpuRunner(loaded.card.arch);
        }

        const arch = loaded.card.arch;
        const layers = input.engine.gpu_layers;
        input.engine.gpu_layers = try family.wholeModelLayers(arch, layers, loaded.card.n_layers);
    }

    try checkLoaded(loaded);
    const model_needs = try modelNeeds(loaded, wantsDevice(input));
    const ram_free = hostRamFree(ctx.io);
    const resources: resolve_mod.Resources = .{ .ram_free = ram_free, .model = model_needs };
    const plan = switch (resolve_mod.resolve(kind, input, entry, loaded.card, resources)) {
        .ok => |r| r,
        .refused => |r| return boot_lines.refuse(ctx.io, entry.pub_name, r),
    };

    return .{
        .plan = plan,
        .device_input = .{
            .kind = kind,
            .input = input,
            .entry = entry,
            .card = loaded.card,
            .model = model_needs,
            .ram = .{ .read = ram_free },
        },
    };
}

/// The boot that every command with a model file shares: the thread policy, the model pick, the
/// refusals that need no file, the load, and the resolve on the host figures. A refusal prints its
/// line and returns its error. The caller owns the returned `loaded` and closes it.
pub fn openModel(
    ctx: context.Context,
    pub_name: ?[]const u8,
    kind: resolve_mod.Kind,
    input: resolve_mod.Input,
) !OpenedModel {
    // The whole-model fused runner starts no workers.
    const engine = input.engine;
    const runs_cpu_ops = !fused_build or engine.gpu_layers != null;
    const policy = try resolvePolicy(ctx.io, engine.threads.policyFlags(), runs_cpu_ops);

    const model = try select.model(ctx, pub_name);
    const entry = entryOf(model);
    switch (resolve_mod.early(kind, input, entry)) {
        .ok => {},
        .refused => |r| return boot_lines.refuse(ctx.io, model.pub_name, r),
    }

    const path = try registry.resolveLoadPath(ctx.arena, ctx.io, ctx.models_root, model.*);
    var loaded = try loader.loadWith(ctx.io, ctx.arena, path, .{ .prefault = model.prefault });
    errdefer loaded.close();

    // A device placement needs its context to state the device.
    const boot = try resolveLoaded(ctx, kind, input, entry, &loaded);
    return .{ .policy = policy, .model = model, .loaded = loaded, .boot = boot };
}

/// Refuse a weight that the card does not describe, before any measure or allocation. Every boot
/// calls it right after the load.
pub fn checkLoaded(loaded: *const loader.Loaded) weight_check.Error!void {
    switch (loaded.card.arch) {
        inline else => |arch| try family.Of(arch).checkWeights(&loaded.card, loaded.tensors),
    }
}

/// The registry values `resolve` reads.
pub fn entryOf(model: *const registry.Model) resolve_mod.Entry {
    return .{
        .pub_name = model.pub_name,
        .chat_template_kind = model.chat_template_kind,
        .kv_dtype_default = model.kv_dtype_default,
        .window = model.window,
    };
}

/// A new device context at a stable arena address. The kernels capture it, so a runner goes down
/// before the context.
pub fn openDevice(ctx: context.Context) !*vulkan_ctx_mod.Context {
    const ctxp = try ctx.arena.create(vulkan_ctx_mod.Context);
    ctxp.* = try vulkan_ctx_mod.Context.init(ctx.arena, ctx.vk_options);
    return ctxp;
}

/// The fused placement of a one-stream boot that names no split, resolved on the context.
pub fn fusedOn(
    io: Io,
    device_input: *const PendingDeviceResolve,
    ctxp: anytype,
) !device_placement.Fused {
    const dev = try device_input.resolveOn(io, ctxp);
    std.debug.assert(dev.layer_choice == null);
    return switch (dev.placement) {
        .ok => |a| a.fused,
        .refused => |r| boot_lines.refuse(io, device_input.entry.pub_name, r),
    };
}

/// The draft rows of the fused runner of a `run` or `bench-model` boot on `ctxp`, with the draft
/// line of the boot. The draft state must fit the usable VRAM beside `plan`. `prompt_cache` is
/// true when the boot moves a prompt cache blob through the runner.
pub fn fusedDraftRows(
    comptime Family: type,
    loaded: *const loader.Loaded,
    kv_dtype: dtype.KvDtype,
    drafts: resolve_mod.Drafts,
    plan: kv_budget.KvPlan,
    ctxp: anytype,
    prompt_cache: bool,
) u32 {
    if (comptime !fused_build) @compileError("fusedDraftRows needs a fused build");
    // A runner without draft entries decodes plain, and the loader refuses a block on its file.
    if (comptime !runner_surface.hasDraftEntries(Family.Fused)) return 0;

    var fused = drafts;
    if (!drafts.explicit) {
        fused.asked = @min(drafts.asked, limits.draft_rows_default_fused);
        fused.cpu_rows = @min(drafts.cpu_rows, fused.asked);
    }
    const rows = fused.asked;
    const vram = Family.Fused.draftVram(loaded, kv_dtype, plan.n_slots, plan.window, rows);
    const reserved = plan.vram.weights +| plan.vram.kv +| plan.vram.logits +| plan.vram.scratch;
    const planned = reserved +| vram.total();
    return boot_lines.logFusedDrafts(fused, .{
        .prompt_cache = prompt_cache,
        .vram_bytes = vram.total(),
        .block_kv_bytes = vram.block_kv,
        .fits = limits.vramPlanFits(ctxp.driver, planned, ctxp.deviceLocalAvailableBytes()),
    });
}

/// Log the RAM plan and the sparse attention lines of the all-host placement, or refuse.
pub fn hostRamPlan(
    io: Io,
    device_input: *const PendingDeviceResolve,
    kv_dtype: dtype.KvDtype,
    window: resolve_mod.Window,
    placement: ?resolve_mod.Result(resolve_mod.HostPlacement),
) !void {
    const resources: resolve_mod.Resources = .{
        .ram_free = device_input.ramFree(io),
        .model = device_input.model,
    };

    const result = placement orelse resolve_mod.hostPlacement(
        device_input.kind,
        device_input.input,
        device_input.card,
        kv_dtype,
        window,
        resources,
    );
    switch (result) {
        .ok => |host| {
            boot_lines.logRamPlan(host.ram_plan, false);
            boot_lines.logSparseHost(device_input.card, kv_dtype, host.plan);
        },
        .refused => |r| return boot_lines.refuse(io, device_input.entry.pub_name, r),
    }
}

/// Refuse a `--gpu-layers` pin past the layer count. It costs no device, so it runs before the
/// device opens.
pub fn refusePastModel(io: Io, pin: ?u32, n_layers: u32) error{UsageError}!void {
    const n_gpu = pin orelse return;

    if (n_gpu > n_layers) {
        const fmt = "--gpu-layers {d} exceeds the model's {d} layers";
        return args.fail(io, fmt, .{ n_gpu, n_layers });
    }
}

/// The weight census of one model and the reservations of its fused runner. A build without the
/// fused ops measures the census only. `wants_device` is false for a zero `--gpu-layers` count.
/// A weight that the fused runner cannot read is its typed refusal, with one line.
pub fn modelNeeds(loaded: *const loader.Loaded, wants_device: bool) !resolve_mod.ModelNeeds {
    const card = loaded.card;
    var m: resolve_mod.ModelNeeds = .{
        .n_layers = card.n_layers,
        .layer_weights = @splat(0),
        .head_weights = tensor_lookup.headWeightBytes(loaded.tensors),
    };
    _ = tensor_lookup.layerWeightBytes(loaded.tensors, card.n_layers, &m.layer_weights);

    if (comptime fused_build) {
        switch (card.arch) {
            inline else => |arch| {
                const Family = family.Of(arch);
                // A zero count of a family without a split runs on the CPU and reads no device
                // figure, so a file past the GPU runner still runs there.
                const measured = wants_device or comptime family.hasHybridRunner(Family);
                if (comptime family.hasGpuRunner(Family)) {
                    if (measured) {
                        try measureFused(Family, loaded, &m);
                    }
                }
            },
        }
    }

    return m;
}

/// True when the fused runner `Runner` states its expert frames for the boot preflight: the
/// device bytes outside the frames (`residentVramBytes`) and the frame shape (`frameNeeds`). The
/// boot plans the frames of such a runner, and passes the plan to `initOptions`.
pub fn hasFrameNeeds(comptime Runner: type) bool {
    const resident = @hasDecl(Runner, "residentVramBytes");
    const needs = @hasDecl(Runner, "frameNeeds");
    comptime std.debug.assert(resident == needs);
    if (needs) {
        comptime std.debug.assert(@hasDecl(Runner, "FramesOption"));
    }
    return needs;
}

/// The help entry of `--expert-frames`, which `run`, `bench-model`, and `dump` share. `serve`
/// takes it with the default `auto`.
pub const expert_frames_doc: args.Doc = .{
    .group = "expert frames (fused GPU runners with experts)",
    .text = "the device frames of each layer. auto plans them from the free VRAM and\n" ++
        "RAM. N gives N device frames and a host frame for each other expert.\n" ++
        "all keeps every expert on the device",
    .value = "auto|all|N",
    .default = "all",
};

/// The value of `--expert-frames`, or a usage line for a bad value.
pub fn framesFlag(io: Io, text: ?[]const u8) error{UsageError}!?resolve_mod.FramesFlag {
    const t = text orelse return null;
    return resolve_mod.FramesFlag.parse(t) catch
        args.fail(io, "--expert-frames takes auto, all, or a count, not '{s}'", .{t});
}

/// The expert frames option of the fused runner `Runner`, or null for none. A runner with frame
/// needs takes the device frames of the placement. A runner without them takes a count of the
/// flag. Every other runner refuses a flag that asks for frames.
pub fn framesOption(
    comptime Runner: type,
    io: Io,
    frames: ?device_placement.Frames,
    flag: ?resolve_mod.FramesFlag,
) error{UsageError}!?FramesOptionOf(Runner) {
    if (comptime hasFrameNeeds(Runner)) {
        const f = frames.?;
        return .{ .budget = .{ .device_frames = f.plan.dev } };
    }

    std.debug.assert(frames == null);
    const asked = flag orelse return null;
    switch (asked) {
        .all => return null,
        .auto => return args.fail(
            io,
            "--expert-frames auto plans the frames from the byte figures of a runner, and " ++
                "this runner states none. Pass a count or all",
            .{},
        ),
        .count => |n| {
            if (comptime FramesOptionOf(Runner) == void) {
                return args.fail(io, "--expert-frames: this runner has no expert frames", .{});
            } else {
                return .{ .budget = .{ .device_frames = n } };
            }
        },
    }
}

/// The fused runner of a whole-model placement: with the expert frames of `frames`, else with
/// `draft_rows` draft rows on a runner with draft entries. A runner with frames decodes plain.
pub fn initFused(
    comptime Runner: type,
    gpa: std.mem.Allocator,
    ctxp: anytype,
    loaded: *const loader.Loaded,
    plan: kv_budget.KvPlan,
    kv_dtype: dtype.KvDtype,
    draft_rows: u32,
    frames: ?FramesOptionOf(Runner),
) !*Runner {
    if (comptime FramesOptionOf(Runner) != void) {
        if (frames) |option| {
            const runner = try Runner.initOptions(gpa, ctxp, loaded, .{
                .plan = plan,
                .kv_dtype = kv_dtype,
                .frames = option,
            });
            logFramesFill(runner);
            return runner;
        }
    }

    if (comptime runner_surface.hasDraftEntries(Runner)) {
        return Runner.initDrafts(gpa, ctxp, loaded, plan, kv_dtype, draft_rows);
    }
    return Runner.init(gpa, ctxp, loaded, plan, kv_dtype);
}

/// Log the boot fill line of a runner that states the fill of its expert frames.
pub fn logFramesFill(runner: anytype) void {
    if (comptime @hasDecl(std.meta.Child(@TypeOf(runner)), "framesFill")) {
        const fill = runner.framesFill();
        boot_lines.logFramesFill(fill.bytes, fill.seconds);
    }
}

/// The type of the expert frames option of `Runner`, or `void` for a runner without frames.
pub fn FramesOptionOf(comptime Runner: type) type {
    return if (@hasDecl(Runner, "FramesOption")) Runner.FramesOption else void;
}

/// The available RAM at boot: the free RAM that every RAM plan checks against.
pub fn hostRamFree(io: Io) ?u64 {
    const free = host_memory.availableBytes(io);
    if (free == null) {
        log.info("the RAM check is off: this platform gives no available-RAM figure", .{});
    }

    return free;
}

/// The KV dtype that one process frames every row at. Call it before any plan, size, or device,
/// so no preflight assert meets a half-applied dtype.
pub fn kvDtypeFor(flag: ?dtype.KvDtype, model: *const registry.Model) dtype.KvDtype {
    return flag orelse model.kv_dtype_default;
}

/// The threading policy of one command: the host defaults, then the flags. A placement with no CPU
/// op gets a pool of one thread.
pub fn resolvePolicy(
    io: Io,
    flags: thread_policy.Flags,
    runs_cpu_ops: bool,
) error{UsageError}!thread_policy.Policy {
    const host = thread_policy.Policy.forHost(io);
    const resolved = thread_policy.resolve(host, flags, runs_cpu_ops) catch |err| switch (err) {
        error.TooManyThreads => return args.fail(
            io,
            "--threads is {d}. The limit is {d}.",
            .{ flags.threads.?, limits.max_threads },
        ),
        error.SpinTooLong => return args.fail(
            io,
            "--spin-us is {d}. The limit is {d}.",
            .{ flags.spin_us.?, thread_policy.max_spin_us },
        ),
    };
    thread_policy.logResolved(resolved);
    return resolved.policy;
}

/// The one VRAM figure that every device placement plans against: the live budget of
/// `VK_EXT_memory_budget`. The heap size overstates what a shared device has free.
pub fn vramFigure(ctxp: anytype) u64 {
    if (ctxp.deviceLocalBudget() == null and !heap_fallback_logged) {
        heap_fallback_logged = true;
        log.info("vram: the driver states no live budget (VK_EXT_memory_budget), " ++
            "so the plan reads the heap size", .{});
    }

    return ctxp.deviceLocalAvailableBytes();
}

// -- helpers ----------------------------------------------------------------

/// Whether the flags of a GPU build ask for a device placement: no `--gpu-layers`, or a count
/// other than zero.
fn wantsDevice(input: resolve_mod.Input) bool {
    // This differs from `resolve.needsDevice` on purpose: `needsDevice` is true for `.bench`, so a
    // merged rule makes a bench ask for a placement.
    const layers = input.engine.gpu_layers orelse return true;
    return !layers.isZeroCount();
}

/// Measure the fused runner of `Family`. The runner caps and the resolve caps must agree.
fn measureFused(
    comptime Family: type,
    loaded: *const loader.Loaded,
    m: *resolve_mod.ModelNeeds,
) !void {
    const card = loaded.card;
    m.weights = try figure(Family.Fused.weightsVramBytes(loaded));
    m.logits_row = Family.Fused.logitsVramBytes(card.vocab_size, 1);
    if (comptime hasFrameNeeds(Family.Fused)) {
        m.resident = try figure(Family.Fused.residentVramBytes(loaded));
        m.experts = try figure(Family.Fused.frameNeeds(loaded));
        std.debug.assert(m.resident <= m.weights);
    }

    const ceiling = @min(card.context_length, limits.max_model_ctx);
    for (std.enums.values(dtype.KvDtype)) |d| {
        m.scratch.set(d, Family.Fused.scratchVramBytes(card, d));
        const runner_caps = try figure(Family.Fused.kvCaps(loaded, ceiling, 0, .other, 1, d));
        const resolve_caps = resolve_mod.caps(card, m.*, 0, .other, ceiling, null, 1, d);
        std.debug.assert(std.meta.eql(resolve_caps, runner_caps));
    }
}

/// The value of a runner figure. A runner that refuses a file in its figures returns an error
/// union, and the other runners return the value.
fn figure(value: anytype) !Payload(@TypeOf(value)) {
    return if (comptime @typeInfo(@TypeOf(value)) == .error_union) try value else value;
}

fn Payload(comptime T: type) type {
    return switch (@typeInfo(T)) {
        .error_union => |e| e.payload,
        else => T,
    };
}

// -- tests ------------------------------------------------------------------

test "baseWindow: a named window must lie in 1..ceiling, and no flag takes the serve default" {
    const ceiling: u32 = 8192;
    const serve_default: u32 = 2816;
    try std.testing.expectError(error.WindowOutOfRange, baseWindow(0, ceiling, serve_default));
    try std.testing.expectEqual(@as(u32, 1), try baseWindow(1, ceiling, serve_default));
    try std.testing.expectEqual(ceiling, try baseWindow(ceiling, ceiling, serve_default));
    try std.testing.expectError(
        error.WindowOutOfRange,
        baseWindow(ceiling + 1, ceiling, serve_default),
    );
    try std.testing.expectEqual(serve_default, try baseWindow(null, ceiling, serve_default));
}

test "baseWindow: a ceiling below the session budget window is the default window" {
    // Qwen3.5-2B at f16 costs 12288 bytes per position, so the budget holds 10752 positions.
    // A ceiling of 4096 binds first.
    const cost: kv_budget.KvCostModel = .{ .kv_bytes_per_token = 12_288 };
    try std.testing.expectEqual(
        @as(u32, 10_752),
        kv_budget.defaultWindow(cost, limits.max_model_ctx, limits.serve_session_kv_bytes),
    );
    const ceiling: u32 = 4096;
    const serve_default = kv_budget.defaultWindow(cost, ceiling, limits.serve_session_kv_bytes);
    try std.testing.expectEqual(ceiling, try baseWindow(null, ceiling, serve_default));
    try std.testing.expectEqual(ceiling, try baseWindow(ceiling, ceiling, serve_default));
    try std.testing.expectError(
        error.WindowOutOfRange,
        baseWindow(ceiling + 1, ceiling, serve_default),
    );
}
