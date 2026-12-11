//! The serve boot that `serve` and `serve-openai` share. `buildAndServe` checks the flags, loads
//! the model, builds the runner of its family on the selected placement, wraps it in the tiered-KV
//! residency, and hands it to a launcher: a value with a `serve(SessionPool, ...)` method. It also
//! prints the READY line that a spawner parses.
//!
//! Placement. `--gpu-layers 0` and an auto split that holds no GPU layer take the CPU runner, and
//! only the first of them skips the device. Every other flag state opens the device, resolves the
//! placement on it, and serves a fused or a hybrid placement. The context stays open until the
//! launcher returns.
//!
//! Family tags. A tag qualifies the family name by the KV dtype. The f32 tag equals the family name
//! byte for byte, so each namespace of an existing blob survives, and the disk tier never crosses
//! dtypes. A blob never restores across a family, a split, or a dtype.
//!
//! Scheduler fit. `launch` fits the scheduler to the runner. The scheduler must never compose more
//! rows than the row scratch of the runner holds. CPU runners size it to the request, and the
//! fused-GPU runners fix it at `prefill_batch_max`.

const std = @import("std");
const Io = std.Io;
const build_options = @import("build_options");

const context = @import("../context.zig");
const args = @import("../args.zig");
const flags_mod = @import("../flag_groups.zig");
const family = @import("../../resolve/family.zig");
const resolve_mod = @import("../../resolve/resolve.zig");
const chat = @import("../../core/chat.zig");
const chat_format = @import("../../core/chat_format.zig");
const dtype = @import("../../core/dtype.zig");
const kv_budget = @import("../../core/kv_budget.zig");
const limits = @import("../../core/limits.zig");
const registry = @import("../../core/registry.zig");
const time = @import("../../core/utils/time.zig");
const vocab_mod = @import("../../core/tokenizer/vocab.zig");
const loader = @import("../../io/gguf/loader.zig");
const q8_input = @import("../../ops/q8_input.zig");
const cpu_ops = @import("../../runtime/cpu_ops.zig");
const thread_policy = @import("../../runtime/thread_policy.zig");
const Pool = @import("../../runtime/pool.zig").Pool;
const prompt_cache_mod = @import("../../runtime/prompt_cache.zig");
const sampler = @import("../../runtime/sampler.zig");
const Sessions = @import("../../runtime/session.zig").Sessions;
const prefill_chunk = @import("../../serve/prefill_chunk.zig");
const protocol = @import("../../serve/protocol.zig");
const Residency = @import("../../serve/residency.zig").Residency;
const scheduler_mod = @import("../../serve/scheduler.zig");
// The device context resolves to `void` on a CPU build, which never analyzes it.
const vulkan_ctx_mod = if (fused_build) @import("../../ops_vulkan/vulkan_ctx.zig") else void;

const log = std.log.scoped(.serve);
const fused_build = build_options.use_vulkan_fused_ops;
const BlobTier = kv_budget.BlobTier;
const device_placement = resolve_mod.device_placement;

const boot_resources = @import("boot_resources.zig");
const boot_lines = @import("boot_lines.zig");
const codec_parts = @import("codec_parts.zig");
const serve_checks = @import("serve_checks.zig");

// -- constants --------------------------------------------------------------

const kib = 1024;

const mib = 1024 * 1024;

const cpu_tag = "cpu" ++ cpu_ops.tag_suffix;
const fused_tag = prompt_cache_mod.fused_tag;
const familyTag = prompt_cache_mod.familyTag;

/// Bytes of the widest family tag: the longest family name and the widest KV dtype suffix.
const family_tag_buf_len: usize = @max(fused_tag.len, cpu_tag.len) + dtype.kv_tag_suffix_max;

/// The refusal of a thinking budget that no turn can use. It takes the budget and the window.
const thinking_budget_past_window_fmt = "--thinking-budget {d} is at " ++
    "or past the window of {d} positions, so it can never close the block. " ++
    "Use a smaller budget or a larger --max-seq";

/// The refusal of a reasoning effort that the model cannot take. It takes the effort and the
/// `--thinking` value.
const reasoning_effort_refused_fmt = "--reasoning-effort {s} needs a model with think tags, " ++
    "or the effort none, and --thinking auto (it is {s})";

// -- types ------------------------------------------------------------------

/// The host bytes of the sampler state: two id sets per session entry and one sample scratch.
const SamplerRam = struct {
    sessions: u32,
    per_session: u64,
    scratch: u64,

    fn total(self: SamplerRam) u64 {
        return @as(u64, self.sessions) * self.per_session + self.scratch;
    }
};

/// What every placement of one serve boot reads.
const ServeBoot = struct {
    ctx: context.Context,
    flags: *const flags_mod.ServeFlags,
    checked: *const serve_checks.CheckedFlags,
    model: *const registry.Model,
    loaded: *const loader.Loaded,
    plan: *const resolve_mod.BootPlan,
    device_input: boot_resources.PendingDeviceResolve,
    pool: *Pool,
    policy: thread_policy.Policy,
    parts: codec_parts.CodecParts,

    fn kvDtype(self: *const ServeBoot) dtype.KvDtype {
        return self.plan.early.kv_dtype;
    }

    fn kvRamNamed(self: *const ServeBoot) bool {
        return self.checked.shape.kv_ram_bytes != null;
    }

    fn prefixFlags(self: *const ServeBoot) boot_lines.PrefixFlags {
        return .{
            .kv_ram = self.kvRamNamed(),
            .prefix_disk = self.checked.prefix_disk_bytes > 0,
            .preload = self.checked.preload.len > 0,
        };
    }

    /// The fingerprint of the runner that `tag` names.
    fn fingerprint(self: *const ServeBoot, tag: []const u8) u64 {
        return familyFp(self.model, self.loaded, tag);
    }
};

/// An open device context and the time of the start of the device boot.
const OpenDevice = if (fused_build) struct {
    ctxp: *vulkan_ctx_mod.Context,
    t_init: Io.Clock.Timestamp,
} else void;

/// What a built runner fixes for the scheduler.
const RunnerFit = struct {
    /// The window of the plan, which the runner must hold.
    window: u32,
    /// The rows of one prompt chunk that the runner holds.
    prefill_width: u32,
    prefix_ram_bytes: u64,
    tier: BlobTier,
};

// -- api --------------------------------------------------------------------

/// Load the model, build the engine of its family on the selected placement, and hand it to
/// `launcher.serve`.
pub fn buildAndServe(
    ctx: context.Context,
    pub_name: ?[]const u8,
    serve: *const flags_mod.ServeFlags,
    wire: serve_checks.Wire,
    launcher: anytype,
) !void {
    // Check the flags.
    const checked = try serve_checks.checkFlags(ctx, serve, wire);

    const input: resolve_mod.Input = .{
        .engine = serve.engine,
        .serve = checked.shape,
        .expert_frames = checked.expert_frames,
    };
    var opened = try boot_resources.openModel(ctx, pub_name, .serve, input);
    defer opened.loaded.close();

    // Start the one pool that serves every CPU op.
    var pool: Pool = undefined;
    try thread_policy.initPool(&pool, ctx.io, opened.policy);
    defer pool.deinit();

    // Build the codec parts and the reply tags.
    var v = try vocab_mod.buildFromParsed(ctx.arena, opened.loaded.parsed);
    const pieces = try codec_parts.buildPieces(ctx.arena, &v);
    const plan_kind = opened.boot.plan.early.chat_kind;
    const kind = serveKind(plan_kind, serve.engine.thinking, serve.reasoning_effort) orelse {
        return args.fail(ctx.io, reasoning_effort_refused_fmt, .{
            @tagName(serve.reasoning_effort.?), @tagName(serve.engine.thinking),
        });
    };
    const thinking_budget = serve.engine.thinking_budget;
    const think = try codec_parts.replyTagsOf(ctx.arena, &v, kind, thinking_budget);
    log.info("thinking: {s}, effort {s}, budget {d}", .{
        if (chat.canThink(kind)) "on" else "off",
        if (chat.effortOf(kind)) |e| @tagName(e) else "none",
        thinking_budget,
    });

    // Gather the boot, and build the scheduler config.
    const boot: ServeBoot = .{
        .ctx = ctx,
        .flags = serve,
        .checked = &checked,
        .model = opened.model,
        .loaded = &opened.loaded,
        .plan = &opened.boot.plan,
        .device_input = opened.boot.device_input,
        .pool = &pool,
        .policy = opened.policy,
        .parts = codec_parts.codecParts(&v, pieces, kind, &think),
    };

    const sched_cfg = schedulerConfig(&boot, wire, think);
    logSamplerRam(samplerRam(opened.loaded.card.vocab_size, serve.max_sessions));
    boot_lines.logPrecision(&opened.loaded, boot.kvDtype());
    const plan = boot.plan;
    const card = opened.loaded.card;
    const window = plan.window.base;
    const draft_rows = boot_lines.logDrafts(card, boot.kvDtype(), plan.drafts, .serve, window);
    std.debug.assert(draft_rows == 0);

    // Serve with the family of the architecture.
    switch (opened.loaded.card.arch) {
        inline else => |arch| {
            if (comptime !family.hasCpuRunner(family.Of(arch))) return family.refuseNoRunner(arch);
            return serveFamily(family.Of(arch), &boot, sched_cfg, launcher);
        },
    }
}

/// Print `READY tcp ADDRESS` and flush.
pub fn printReadyTcp(w: *Io.Writer, addr: Io.net.IpAddress) !void {
    try printReady(w, "READY tcp {f}\n", .{addr});
}

/// Print `READY unix PATH` and flush.
pub fn printReadyUnix(w: *Io.Writer, path: []const u8) !void {
    try printReady(w, "READY unix {s}\n", .{path});
}

// -- helpers ----------------------------------------------------------------

/// The served kind with `--reasoning-effort` applied, or null for a refusal. The flag needs
/// `--thinking auto`, and an effort other than none needs a model with think tags.
fn serveKind(kind: chat.Kind, thinking: chat.ThinkingFlag, effort: ?chat.Effort) ?chat.Kind {
    const e = effort orelse return kind;
    if (thinking != .auto) return null;
    if (e != .none and !chat_format.formatOf(kind).hasThink()) return null;

    const out = chat.withEffort(kind, e);
    std.debug.assert(std.meta.activeTag(out) == std.meta.activeTag(kind));
    return out;
}

fn printReady(w: *Io.Writer, comptime fmt: []const u8, fmt_args: anytype) !void {
    try w.print(fmt, fmt_args);
    try w.flush();
}

/// One scheduler config, built from the values that every placement shares. `launch` sets the
/// fields that depend on the runner.
fn schedulerConfig(
    b: *const ServeBoot,
    wire: serve_checks.Wire,
    think: scheduler_mod.ReplyTags,
) scheduler_mod.Config {
    const checked = b.checked;
    const model = b.model;

    // A fused boot starts in the fused namespace, and each placement names its own tag.
    var tag_buffer: [family_tag_buf_len]u8 = undefined;
    const boot_family = if (fused_build) fused_tag else cpu_tag;
    const boot_tag = familyTag(&tag_buffer, boot_family, b.kvDtype());

    var cfg: scheduler_mod.Config = .{
        .max_sessions = b.flags.max_sessions,
        .sessions_per_connection = checked.sessions_per_connection,
        .max_batch = checked.shape.batch,
        .max_seq = 0, // set by `launch`
        .max_step_rows = 0, // set by `launch`
        .prefill = checked.cpu_prefill,
        .max_connections = b.flags.max_connections,
        .io_timeout_ms = b.flags.io_timeout * std.time.ms_per_s,
        .allow_shutdown = wire.allow_shutdown,
        .resume_ttl_max_ms = wire.resume_ttl_ms,
        .model_name = model.pub_name,
        .vocab_size = b.loaded.card.vocab_size,
        .eos_id = b.parts.eos_id,
        .cache = .{
            .disk_bytes = checked.prefix_disk_bytes,
            .dir = b.ctx.cache_dir,
            .model_fp = b.fingerprint(boot_tag),
            .preload = checked.preload,
        },
        .think = think,
    };

    // `hello_ack` carries the card entry of each think mode.
    if (registry.recommendedSampling(model.pub_name, true)) |r| {
        cfg.recommended_think = wireSampling(r);
    }

    if (registry.recommendedSampling(model.pub_name, false)) |r| {
        cfg.recommended_plain = wireSampling(r);
    }

    return cfg;
}

/// A card entry as wire sampling. The card has no frequency penalty, so that field stays 0.
fn wireSampling(r: registry.Recommended) protocol.Sampling {
    return .{
        .temperature = r.temperature,
        .top_k = r.top_k,
        .top_p = r.top_p,
        .seed = 0,
        .presence_penalty = r.presence_penalty,
        .repetition_penalty = r.repetition_penalty,
        .min_p = r.min_p,
    };
}

/// Pick the placement of `Family`.
fn serveFamily(
    comptime Family: type,
    b: *const ServeBoot,
    cfg: scheduler_mod.Config,
    launcher: anytype,
) !void {
    var host_placement = b.plan.cpu;
    const cpu_pinned = if (b.flags.engine.gpu_layers) |g| g.isZeroCount() else false;
    if (cpu_pinned) {
        log.info("--gpu-layers 0: the {s} CPU runner decodes every layer", .{Family.name});
    }

    if (comptime family.hasGpuRunner(Family)) {
        if (!cpu_pinned) {
            switch (try serveOnDevice(Family, b, cfg, launcher)) {
                .done => return,
                .all_host => |placement| host_placement = placement,
            }
        }
    }

    return serveCpu(Family, b, host_placement.?, cfg, launcher);
}

/// Open the device, resolve the placement on it, and serve a fused or hybrid placement. `.all_host`
/// releases the context.
fn serveOnDevice(
    comptime Family: type,
    b: *const ServeBoot,
    cfg: scheduler_mod.Config,
    launcher: anytype,
) !boot_resources.DeviceAttempt {
    // Open the device.
    const ctx = b.ctx;
    const name = b.model.pub_name;

    const t_init = Io.Clock.Timestamp.now(ctx.io, .awake);
    // The resolved flag maps `auto` of a family without a split to the whole model.
    if (b.device_input.input.engine.gpu_layers == null) {
        log.info("initializing GPU: context + weight upload to VRAM...", .{});
    } else {
        log.info("initializing GPU: context + suffix weight upload to VRAM...", .{});
    }

    const ctxp = try boot_resources.openDevice(ctx);
    defer ctxp.deinit();

    // Resolve the placement on the device.
    const dev = try b.device_input.resolveOn(ctx.io, ctxp);
    if (dev.layer_choice) |layer_choice| {
        boot_lines.logLayerChoice(layer_choice, b.loaded.card.n_layers);
    }

    const placement = switch (dev.placement) {
        .ok => |v| v,
        .refused => |r| return boot_lines.refuse(ctx.io, name, r),
    };

    // Serve the placement.
    const open: OpenDevice = .{ .ctxp = ctxp, .t_init = t_init };
    switch (placement) {
        .cpu => |c| {
            log.info("--gpu-layers auto: the {s} CPU runner decodes every layer", .{Family.name});
            return .{ .all_host = c };
        },
        .hybrid => |h| {
            if (comptime family.hasHybridRunner(Family)) {
                try serveHybrid(Family, b, open, h, cfg, launcher);
            } else {
                // The boot maps the flag of a family without a split to the whole model, so
                // this refusal guards a later change of that map.
                log.err("the architecture {t} has no split placement", .{b.loaded.card.arch});
                return error.SplitUnsupported;
            }
        },
        .fused => |f| try serveFused(Family, b, open, f, cfg, launcher),
    }

    return .done;
}

fn serveHybrid(
    comptime Family: type,
    b: *const ServeBoot,
    open: OpenDevice,
    hybrid_placement: device_placement.Hybrid,
    cfg_in: scheduler_mod.Config,
    launcher: anytype,
) !void {
    const ctx = b.ctx;
    const kv_dtype = b.kvDtype();
    const n_layers = b.loaded.card.n_layers;

    // Plan the RAM, and check the split.
    const ram_plan = switch (hybrid_placement.ram_plan) {
        .ok => |q| q,
        .refused => |r| return boot_lines.refuse(ctx.io, b.model.pub_name, r),
    };

    boot_lines.logRamPlan(ram_plan, b.kvRamNamed());

    const plan = hybrid_placement.plan.?;
    std.debug.assert(plan.host_layers > 0);
    std.debug.assert(plan.host_layers < n_layers);

    // Build the hybrid runner.
    var ledger_buffer: [kv_budget.layer_split_ledger_text_max]u8 = undefined;
    log.info("{s}", .{kv_budget.formatLedger(plan, &ledger_buffer)});

    const hybrid = try Family.Hybrid.init(
        ctx.gpa,
        open.ctxp,
        b.loaded,
        .{
            .plan = plan,
            .pool = b.pool,
            .policy = b.policy,
            .kv_dtype = kv_dtype,
        },
    );
    defer hybrid.deinit();

    log.info("{s} hybrid engine ready in {d:.0} ms: logical={d} vram={d} batch={d} max_seq={d} " ++
        "gpu={d}/{d} layers kv={d} MiB vram + {d} MiB host", .{
        Family.name,
        time.msSince(ctx.io, open.t_init),
        b.flags.max_sessions,
        plan.n_slots,
        b.checked.shape.batch,
        plan.window,
        n_layers - plan.host_layers,
        n_layers,
        plan.kv_vram / mib,
        plan.ram.host_kv / mib,
    });

    // Name the family, the split, and the dtype in the cache fingerprint.
    var cfg = cfg_in;
    var tag_buffer: [Family.hybrid_tag_buf_len]u8 = undefined;
    cfg.cache.model_fp = b.fingerprint(
        Family.hybridTag(&tag_buffer, hybrid, plan.host_layers, kv_dtype),
    );

    const fit: RunnerFit = .{
        .window = plan.window,
        .prefill_width = hybrid.maxStepRows(),
        .prefix_ram_bytes = plan.ram.prefix,
        .tier = ram_plan.tier,
    };
    return launch(Family.Hybrid, b, hybrid, fit, cfg, launcher);
}

fn serveFused(
    comptime Family: type,
    b: *const ServeBoot,
    open: OpenDevice,
    f: device_placement.Fused,
    cfg: scheduler_mod.Config,
    launcher: anytype,
) !void {
    const ctx = b.ctx;
    const kv_dtype = b.kvDtype();
    const name = b.model.pub_name;

    if (f.prefix == .off) {
        boot_lines.logPrefixOff(true, b.prefixFlags());
    }

    const ram_plan = try boot_lines.logFused(ctx.io, name, f, false, b.kvRamNamed(), kv_dtype);

    const plan = f.plan;
    const window = b.plan.window;
    const cost = kv_budget.costModel(b.loaded.card.kvShape(), kv_dtype);
    const defaults = kv_budget.defaultWindowsOf(cost, window.ceiling, window.model_default);
    std.debug.assert(f.caps.serve_default == defaults.serve);

    // A runner with frame needs takes the frame plan of the placement. Serve decodes plain.
    const frames = try boot_resources.framesOption(
        Family.Fused,
        ctx.io,
        f.frames,
        b.checked.expert_frames,
    );
    const fused = if (frames == null)
        try Family.Fused.init(ctx.gpa, open.ctxp, b.loaded, plan, kv_dtype)
    else
        try boot_resources.initFused(
            Family.Fused,
            ctx.gpa,
            open.ctxp,
            b.loaded,
            plan,
            kv_dtype,
            0,
            frames,
        );
    defer fused.deinit();

    log.info("{s} gpu engine ready in {d:.0} ms: logical={d} vram={d} batch={d} max_seq={d}", .{
        Family.name,
        time.msSince(ctx.io, open.t_init),
        b.flags.max_sessions,
        fused.n_slots,
        b.checked.shape.batch,
        fused.max_seq,
    });

    const fit: RunnerFit = .{
        .window = plan.window,
        .prefill_width = fused.maxStepRows(),
        .prefix_ram_bytes = plan.ram.prefix,
        .tier = ram_plan.tier,
    };
    return launch(Family.Fused, b, fused, fit, cfg, launcher);
}

fn serveCpu(
    comptime Family: type,
    b: *const ServeBoot,
    placement_result: resolve_mod.Result(resolve_mod.HostPlacement),
    cfg_in: scheduler_mod.Config,
    launcher: anytype,
) !void {
    const ctx = b.ctx;
    const kv_dtype = b.kvDtype();
    const n_sessions = b.flags.max_sessions;

    // Plan the RAM of the CPU placement.
    const placement = try logHostPlacement(
        ctx.io,
        b.model.pub_name,
        placement_result,
        b.prefixFlags(),
        kv_dtype,
    );
    boot_lines.logSparseHost(b.loaded.card, kv_dtype, placement.plan);
    const t_init = Io.Clock.Timestamp.now(ctx.io, .awake);
    const plan = placement.plan;

    // The CPU runner writes these blobs, so a fused build moves them out of the fused namespace.
    var cfg = cfg_in;
    if (comptime fused_build) {
        var tag_buffer: [family_tag_buf_len]u8 = undefined;
        cfg.cache.model_fp = b.fingerprint(familyTag(&tag_buffer, cpu_tag, kv_dtype));
    }

    // Build the runner.
    var runner = try Family.Cpu.init(ctx.arena, b.loaded, .{
        .plan = plan,
        .max_rows = b.checked.max_step_rows,
        .pool = b.pool,
        .policy = b.policy,
        .kv_dtype = kv_dtype,
    });
    log.info("{s} engine ready in {d:.0} ms: sessions={d} batch={d} max_seq={d} kv={d} MiB", .{
        Family.name,
        time.msSince(ctx.io, t_init),
        n_sessions,
        b.checked.shape.batch,
        runner.max_seq,
        kvMiB(&runner),
    });

    const fit: RunnerFit = .{
        .window = plan.window,
        .prefill_width = limits.cpu_prefill_chunk,
        .prefix_ram_bytes = plan.ram.prefix,
        .tier = placement.ram_plan.tier,
    };
    return launch(Family.Cpu, b, &runner, fit, cfg, launcher);
}

/// Log the boot lines of the all-host serve placement: the prefix default, the plan, and the RAM
/// plan. A refusal stops the boot and logs no line.
fn logHostPlacement(
    io: Io,
    name: []const u8,
    result: resolve_mod.Result(resolve_mod.HostPlacement),
    prefix_flags: boot_lines.PrefixFlags,
    kv_dtype: dtype.KvDtype,
) !resolve_mod.HostPlacement {
    const placement = switch (result) {
        .ok => |v| v,
        .refused => |r| return boot_lines.refuse(io, name, r),
    };

    switch (placement.prefix) {
        .sized => {},
        .default => boot_lines.logPrefixDefault(),
        .off => boot_lines.logPrefixOff(false, prefix_flags),
    }

    boot_lines.logPlan(placement.plan, kv_dtype);
    boot_lines.logRamPlan(placement.ram_plan, prefix_flags.kv_ram);
    return placement;
}

/// The common tail of every placement: fit the scheduler to the runner, wrap the session pool in
/// the tiered-KV residency, and launch.
fn launch(
    comptime RunnerT: type,
    b: *const ServeBoot,
    runner: *RunnerT,
    fit: RunnerFit,
    cfg_in: scheduler_mod.Config,
    launcher: anytype,
) !void {
    // Fit the scheduler to the runner.
    const ctx = b.ctx;
    const cap = runner.maxStepRows();
    std.debug.assert(runner.max_seq == fit.window);

    var cfg = cfg_in;
    cfg.max_seq = runner.max_seq;
    setStepShape(&cfg, b.flags.prefill_chunk, b.checked.max_step_rows, cap, fit.prefill_width);
    cfg.cache.ram_bytes = fit.prefix_ram_bytes;
    std.debug.assert(cfg.max_seq >= 1);

    // Check the thinking budget here, where every placement has its final window. A refused boot
    // has already uploaded the weights.
    if (!thinkingBudgetFits(cfg.think.budget, cfg.max_seq)) {
        return args.fail(ctx.io, thinking_budget_past_window_fmt, .{
            cfg.think.budget, cfg.max_seq,
        });
    }

    // Wrap the sessions in the residency, and launch.
    const SessionsT = Sessions(RunnerT);
    const max_sessions = b.flags.max_sessions;
    var sessions = try SessionsT.init(ctx.arena, runner);
    var residency = try Residency(SessionsT).init(
        ctx.arena,
        ctx.gpa,
        &sessions,
        max_sessions,
        fit.tier.budget(),
    );
    defer residency.deinit();

    return launcher.serve(Residency(SessionsT), ctx, &residency, b.parts, cfg);
}

/// Set the two scheduler fields that depend on the runner: the prefill rule and the row cap of one
/// step. The derived rule takes every row the runner holds.
fn setStepShape(
    cfg: *scheduler_mod.Config,
    flag: ?u32,
    requested: u32,
    runner_cap: u32,
    width: u32,
) void {
    cfg.prefill = prefill_chunk.fromFlag(flag, width);
    cfg.max_step_rows = prefill_chunk.stepCap(cfg.prefill, requested, runner_cap);
    if (cfg.prefill != .derived and cfg.max_step_rows < requested) {
        log.info("prefill chunk capped at {d} rows/pass by the GPU runner's buffers " ++
            "(requested {d})", .{ runner_cap, requested });
    }

    // Every runner holds more rows than the decode width, so one prompt row always fits.
    std.debug.assert(cfg.max_step_rows > cfg.max_batch);
}

/// Whether a thinking budget can force the close inside a window. Zero is unbounded. The n-th
/// think token lands at `p0 + n - 1`, the forced close needs one more step, and `p0 >= 1`.
fn thinkingBudgetFits(budget: u32, window: u32) bool {
    std.debug.assert(window >= 1);
    std.debug.assert(window <= limits.max_model_ctx);

    return budget == 0 or budget < window;
}

/// The weights identity of one runner family: the model fingerprint qualified by the family tag.
fn familyFp(model: *const registry.Model, loaded: *const loader.Loaded, tag: []const u8) u64 {
    return prompt_cache_mod.backendFingerprint(
        prompt_cache_mod.modelFingerprint(model.pub_name, loaded.fileBytes()),
        tag,
    );
}

fn samplerRam(vocab_size: u32, sessions: u32) SamplerRam {
    std.debug.assert(vocab_size >= 1);
    std.debug.assert(sessions >= 1);

    return .{
        .sessions = sessions,
        .per_session = scheduler_mod.sessionSetBytes(vocab_size),
        .scratch = sampler.scratchLen(vocab_size) * @sizeOf(f32),
    };
}

/// Log the sampler state, which sits outside the RAM plan. Its size follows the vocab.
fn logSamplerRam(s: SamplerRam) void {
    log.info("ram: sampler {d} KiB = {d} sessions x {d} KiB id sets + {d} KiB scratch", .{
        s.total() / kib, s.sessions, s.per_session / kib, s.scratch / kib,
    });
}

/// The KV bytes of a runner in MiB. A runner with KV regions of its own states their size.
fn kvMiB(runner: anytype) u64 {
    if (comptime @hasDecl(@TypeOf(runner.*), "kvBytes")) return runner.kvBytes() >> 20;

    var total: usize = 0;
    for (runner.kv_slots) |*slot| {
        total += slot.sizeBytes();
    }

    return total >> 20;
}

// -- tests ------------------------------------------------------------------

test "serve capacity: the resolved dtype sizes the plan and the ledger" {
    // Llama-3.1-8B: 32 layers stepping 8 KV heads x 128 head_dim. The registry anchors 262144
    // and 131072 derive from this geometry.
    const n_layers: u32 = 32;
    const kv_row_elems: u32 = 8 * 128;
    const wide: kv_budget.KvCostModel = .{
        .kv_bytes_per_token = @as(u64, 2) * n_layers * dtype.KvDtype.f32.rowBytes(kv_row_elems),
    };
    const half: kv_budget.KvCostModel = .{
        .kv_bytes_per_token = @as(u64, 2) * n_layers * dtype.KvDtype.f16.rowBytes(kv_row_elems),
    };
    try std.testing.expectEqual(@as(u64, 262_144), wide.kv_bytes_per_token);
    try std.testing.expectEqual(@as(u64, 131_072), half.kv_bytes_per_token);

    // `--kv-vram 1G` at the serve default window. Half the size holds twice the slots. Llama-8B
    // at f32 has default windows of 512 (serve) and 8192 (run).
    const budget_caps: kv_budget.Caps = .{
        .vram_free = 0,
        .weights = 0,
        .logits = 0,
        .model_ctx = 131_072,
        .serve_default = 512,
        .default_ceil = 8192,
    };
    const req: kv_budget.Request = .{ .x_bytes = 1 << 30, .window = 512, .batch = 8 };
    const wide_plan = try kv_budget.kvPlan(budget_caps, wide, req);
    const half_plan = try kv_budget.kvPlan(budget_caps, half, req);
    try std.testing.expectEqual(@as(u32, 8), wide_plan.n_slots);
    try std.testing.expectEqual(2 * wide_plan.n_slots, half_plan.n_slots);
    try std.testing.expectEqual(wide_plan.window, half_plan.window);

    // `--gpu-layers 16` over the same shape, with one uniform cost vector. Half the element size
    // halves every KV figure of the ledger and moves no other. The split and weights stay equal.
    const weights = [_]u64{250 * mib} ** n_layers;
    const head_bytes: u64 = 500 * mib;
    // The layer split planner reads neither default window.
    const caps: kv_budget.Caps = .{
        .vram_free = 16 << 30,
        .weights = 0,
        .logits = 0,
        .model_ctx = 131_072,
        .serve_default = limits.min_kv_window,
        .default_ceil = limits.min_kv_window,
    };
    // A serve placement sizes both stages, and the layer split planner checks no RAM.
    const serve_host: kv_budget.HostRequest = .{
        .ram_split = .{ .blobs = 0, .prefix = 0 },
        .residency = true,
    };
    const wide_costs = kv_budget.KvCostVector.uniform(
        n_layers,
        @as(u64, 2) * dtype.KvDtype.f32.rowBytes(kv_row_elems),
    );
    const half_costs = kv_budget.KvCostVector.uniform(
        n_layers,
        @as(u64, 2) * dtype.KvDtype.f16.rowBytes(kv_row_elems),
    );
    var ledger: [2]kv_budget.LayerSplit = undefined;
    for (&ledger, [_]kv_budget.KvCostVector{ wide_costs, half_costs }) |*p, costs| {
        p.* = try kv_budget.planLayerSplit(caps, &weights, head_bytes, .{
            .n_slots = 4,
            .window = 512,
            .costs = costs,
        }, serve_host, 16);
    }

    // 4 slots x 512 rows x 16 layers x 8192 bytes is 256 MiB on each tier at
    // f32, and one slot's suffix pair stages 128 MiB of that.
    try std.testing.expectEqual(@as(u64, 256 * mib), ledger[0].kv_vram);
    try std.testing.expectEqual(@as(u64, 256 * mib), ledger[0].ram.host_kv);
    try std.testing.expectEqual(@as(u64, 128 * mib), ledger[0].ram.swap_stages);
    try std.testing.expectEqual(ledger[0].kv_vram / 2, ledger[1].kv_vram);
    try std.testing.expectEqual(ledger[0].ram.host_kv / 2, ledger[1].ram.host_kv);
    try std.testing.expectEqual(ledger[0].ram.swap_stages / 2, ledger[1].ram.swap_stages);
    try std.testing.expectEqual(ledger[0].host_layers, ledger[1].host_layers);
    try std.testing.expectEqual(ledger[0].weight_resident, ledger[1].weight_resident);
}

test "serveKind: the effort flag sets the effort of a think family, and refuses the rest" {
    const qwen4: chat.Kind = .{ .chatml_qwen4 = .high };
    try std.testing.expectEqual(qwen4, serveKind(qwen4, .auto, null).?);
    const xhigh: chat.Kind = .{ .chatml_qwen4 = .xhigh };
    try std.testing.expectEqual(xhigh, serveKind(qwen4, .auto, .xhigh).?);
    const ink_none: chat.Kind = .{ .inkling = .none };
    try std.testing.expectEqual(ink_none, serveKind(.{ .inkling = .high }, .auto, .none).?);
    // The flag needs --thinking auto, and an effort that thinks needs think tags.
    try std.testing.expect(serveKind(qwen4, .on, .low) == null);
    try std.testing.expect(serveKind(.llama3, .auto, .high) == null);
    try std.testing.expectEqual(chat.Kind.llama3, serveKind(.llama3, .auto, .none).?);
}

test "thinkingBudgetFits: a budget must sit below the window, and zero is unbounded" {
    const window: u32 = 512;
    try std.testing.expect(thinkingBudgetFits(0, window));
    try std.testing.expect(thinkingBudgetFits(window - 1, window));
    try std.testing.expect(!thinkingBudgetFits(window, window));
    try std.testing.expect(!thinkingBudgetFits(window + 1, window));
    // The smallest window fits only the unbounded budget.
    try std.testing.expect(thinkingBudgetFits(0, 1));
    try std.testing.expect(!thinkingBudgetFits(1, 1));
}

test "serve capacity: a qwen split sizes each tier by the layers it holds" {
    // The 2B geometry: 24 layers, every fourth one full attention. The serve placement builds this
    // structure through `kv_cost.costVector`.
    const n_layers: u32 = 24;
    var costs = kv_budget.KvCostVector.uniform(n_layers, 0);
    var i: u32 = 0;
    while (i < n_layers) : (i += 1) {
        if ((i + 1) % 4 == 0) {
            costs.set(i, 4_096, 0);
        } else {
            costs.set(i, 0, 1_122_304);
        }
    }

    const weights = [_]u64{62 * mib} ** n_layers;
    const head_bytes: u64 = 540 * mib;
    // The layer split planner reads neither default window.
    const caps: kv_budget.Caps = .{
        .vram_free = 16 << 30,
        .weights = 0,
        .logits = 0,
        .model_ctx = 262_144,
        .serve_default = limits.min_kv_window,
        .default_ceil = limits.min_kv_window,
    };
    // A serve placement sizes both stages, and the layer split planner checks no RAM.
    const serve_host: kv_budget.HostRequest = .{
        .ram_split = .{ .blobs = 0, .prefix = 0 },
        .residency = true,
    };
    const kv: kv_budget.KvStructure = .{ .n_slots = 4, .window = 512, .costs = costs };

    // Twelve GPU layers leave the split at 12. Each half holds three attention layers and nine
    // recurrent ones, so both ledgers read equal. A uniform size cannot produce that.
    const plan = try kv_budget.planLayerSplit(caps, &weights, head_bytes, kv, serve_host, 12);
    const half: u64 = @as(u64, kv.n_slots) * (@as(u64, kv.window) * 3 * 4_096 + 9 * 1_122_304);
    try std.testing.expectEqual(@as(u32, 12), plan.host_layers);
    try std.testing.expectEqual(half, plan.kv_vram);
    try std.testing.expectEqual(half, plan.ram.host_kv);
    // The tied head goes with any non-zero suffix, so a split of one layer needs it whole.
    const thin = try kv_budget.planLayerSplit(caps, &weights, head_bytes, kv, serve_host, 1);
    try std.testing.expectEqual(@as(u64, 62 * mib) + head_bytes, thin.weight_resident);
    // Layers 0, 1, and 2 are all recurrent, so that prefix holds fixed slabs and no window bytes.
    const gdn_only = try kv_budget.planLayerSplit(
        caps,
        &weights,
        head_bytes,
        kv,
        serve_host,
        n_layers - 3,
    );
    try std.testing.expectEqual(@as(u32, 3), gdn_only.host_layers);
    try std.testing.expectEqual(@as(u64, kv.n_slots) * 3 * 1_122_304, gdn_only.ram.host_kv);
}

test "samplerRam: the Qwen vocab sizes two id sets per session and one scratch" {
    // 248320 ids fill 3880 words, so a set takes 31040 bytes. The scratch holds one row and 3880
    // block sums of f32.
    const s = samplerRam(248320, 4);
    try std.testing.expectEqual(@as(u64, 2 * 31040), s.per_session);
    try std.testing.expectEqual(@as(u64, (248320 + 3880) * 4), s.scratch);
    try std.testing.expectEqual(@as(u64, 4 * 62080 + 1008800), s.total());
}

test "the READY line is one line that names the transport and the address" {
    var buf: [64]u8 = undefined;
    var w: Io.Writer = .fixed(&buf);
    try printReadyTcp(&w, try Io.net.IpAddress.parse("127.0.0.1", 8080));
    try std.testing.expectEqualStrings("READY tcp 127.0.0.1:8080\n", w.buffered());

    var unix_buf: [64]u8 = undefined;
    var unix_w: Io.Writer = .fixed(&unix_buf);
    try printReadyUnix(&unix_w, "/tmp/z.sock");
    try std.testing.expectEqualStrings("READY unix /tmp/z.sock\n", unix_w.buffered());
}

test "familyTag: the f32 input form keeps the shipped fused tag, and the q8 form has its own" {
    const f32_name = "vulkan_fused" ++ comptime q8_input.fusedTagSuffix(.f32);
    const q8_name = "vulkan_fused" ++ comptime q8_input.fusedTagSuffix(.q8);
    var f32_buf: [q8_name.len + dtype.kv_tag_suffix_max]u8 = undefined;
    var q8_buf: [q8_name.len + dtype.kv_tag_suffix_max]u8 = undefined;

    // A stored f32 blob stays valid only while these bytes stay the same.
    try std.testing.expectEqualStrings("vulkan_fused", familyTag(&f32_buf, f32_name, .f32));
    try std.testing.expectEqualStrings("vulkan_fused:kv=f16", familyTag(&f32_buf, f32_name, .f16));

    const model_fp = prompt_cache_mod.modelFingerprint("m", 1 << 30);
    for ([_]dtype.KvDtype{ .f32, .f16 }) |kv_dtype| {
        const f32_tag = familyTag(&f32_buf, f32_name, kv_dtype);
        const q8_tag = familyTag(&q8_buf, q8_name, kv_dtype);
        try std.testing.expect(!std.mem.eql(u8, f32_tag, q8_tag));
        try std.testing.expect(prompt_cache_mod.backendFingerprint(model_fp, f32_tag) !=
            prompt_cache_mod.backendFingerprint(model_fp, q8_tag));
    }

    // The boot tag of the build is the tag of its own form.
    const own_name = if (q8_input.build_form == .q8) q8_name else f32_name;
    try std.testing.expectEqualStrings(own_name, fused_tag);
}
