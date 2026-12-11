//! The lines a boot prints: the boot log lines of `run`, `serve`, and the benches, and the
//! message of each `resolve` refusal. Every line keeps the `serve` log scope.
//!
//! Window source. A named window comes from the flag. A default at the model ceiling comes from
//! the ceiling. A default below it comes from the registry entry when the entry names one, and
//! else from the session byte budget.
//!
//! Sparse attention. A window past the dense bound of a model with an indexer gets two lines: the
//! selection of a row, and the memory that the window costs beside the memory at the bound. On a
//! device the second line also names the expert frames at both windows, because each position of
//! the KV takes VRAM from the frames.
//!
//! Precision line. The engine holds no graph IR a reader can inspect, so `logPrecision` is where
//! the per-site precisions become visible.

const std = @import("std");
const Io = std.Io;
const build_options = @import("build_options");

const args = @import("../args.zig");
const resolve_mod = @import("../../resolve/resolve.zig");
const dtype = @import("../../core/dtype.zig");
const kv_budget = @import("../../core/kv_budget.zig");
const limits = @import("../../core/limits.zig");
const loader = @import("../../io/gguf/loader.zig");
const rotation_plan = @import("../../runtime/gpu/rotation_plan.zig");
const tensor_lookup = @import("../../runtime/tensor_lookup.zig");
const kv_cost = @import("../../runtime/kv_cost.zig");
const expert_frames = @import("../../core/expert_frames.zig");
const gated_attention = @import("../../ops/gated_attention.zig");
// The frame store resolves to `void` on a CPU build, where no runner has expert frames.
const frame_store = if (build_options.use_vulkan_fused_ops)
    @import("../../runtime/gpu/frame_store.zig")
else
    void;

const log = std.log.scoped(.serve);
const assert = std.debug.assert;
const device_placement = resolve_mod.device_placement;

// -- constants --------------------------------------------------------------

const mib = 1024 * 1024;
const ram_share = std.fmt.comptimePrint("{d}/{d}", .{
    limits.ram_usable_num,
    limits.ram_usable_den,
});
const gib: f64 = 1024 * 1024 * 1024;
const gb: f64 = 1e9;

/// The longest line of an expert frames refusal or plan, past the model name.
pub const frames_line_max = 512;

/// The refusal of a slot count below the session count on the CPU runner.
pub const cpu_slots_fmt = "the CPU runner holds one slot per session, " ++
    "so --vram-slots {d} cannot serve --max-sessions {d}. " ++
    "Drop --vram-slots, or set it to the --max-sessions value";

/// The refusal of a slot count past the slots of a CPU runner. It takes the slot cap twice and
/// the slot count.
pub const cpu_slots_past_batch_fmt = "the CPU runner holds at most {d} slots, one per session, " ++
    "and this boot asks for {d}. Set --max-sessions to {d} or less, and drop --vram-slots";

/// The refusal of a `--max-seq` value out of range. It takes the model ceiling.
pub const window_out_of_range_fmt = "--max-seq must be in 1..{d} for this model";

/// The longest line of the sparse attention, past the log scope.
pub const sparse_line_max = 256;

// -- types ------------------------------------------------------------------

/// The window of a boot before any device fit. `resolve` states it.
pub const SessionWindow = resolve_mod.Window;

/// Where a window that no device fit cut came from.
const WindowSource = enum { flag, ceiling, budget };

/// The runner that decodes a boot. The CPU runner of `run` and `bench-model` takes drafts, and
/// `logFusedDrafts` decides for their fused runner. `device` is the hybrid runner of `run`.
/// `bench_device` is the hybrid runner of `bench-model`, which refuses a split that keeps every
/// layer on the host.
pub const DraftPlace = enum { cpu, device, bench_device, serve };

/// What a boot does with the drafts that the flag or the file asks for.
pub const DraftChoice = enum {
    /// Nothing asks for drafts.
    off,
    /// The runner drafts.
    on,
    /// The hybrid runner takes no draft row, so it decodes plain.
    plain_device,
    /// A session blob holds no draft state, so `serve` decodes plain.
    plain_serve,
    /// A prompt cache blob holds no draft state, so a fused `run` with the cache decodes plain.
    plain_prompt_cache,
    /// The draft state does not fit the VRAM beside the plan, so the fused runner decodes plain.
    plain_vram,
};

/// The dense bound and the selection of a model with an indexer.
pub const Sparse = struct {
    /// The largest position count that the dense attention equals the definition at.
    bound: u32,
    /// The most positions of the selected groups.
    budget: u32,
    /// The positions of one group.
    group: u32,
};

/// The memory of a window past the dense bound, and the same figures at the bound.
pub const Trade = struct {
    n_slots: u32,
    window: u32,
    bound: u32,
    memory: union(enum) {
        /// The KV bytes of every slot in host memory, at the window and at the bound.
        host: struct { bytes: u64, bound_bytes: u64 },
        /// The KV bytes of every slot in device memory at the window, and the expert frames.
        device: struct {
            bytes: u64,
            frames: u32,
            bound_frames: u32,
            host_visible: u64,
            bound_host_visible: u64,
        },
    },
};

/// The flags of the prefix cache that a serve boot names.
pub const PrefixFlags = struct {
    kv_ram: bool = false,
    prefix_disk: bool = false,
    preload: bool = false,

    pub fn any(self: PrefixFlags) bool {
        return self.kv_ram or self.prefix_disk or self.preload;
    }
};

/// What the fused runner of a boot states about its draft state.
pub const FusedDrafts = struct {
    /// `run --prompt-cache` on a runner that honors the cache.
    prompt_cache: bool,
    /// The device bytes of the draft state at the asked draft count, and the part that the KV
    /// region of the next-token block holds.
    vram_bytes: u64,
    block_kv_bytes: u64,
    /// True when the plan with the draft state fits the usable share of the free VRAM.
    fits: bool,
};

// -- api --------------------------------------------------------------------

/// Print one refusal of `resolve`, and return the error that the exit path knows.
pub fn refuse(io: Io, name: []const u8, r: resolve_mod.Refusal) anyerror {
    const no_mode = " does not apply to {s}. Its chat template has no thinking mode";

    // Map each refusal to its error.
    switch (r) {
        .thinking_unsupported => return args.fail(
            io,
            "--thinking on" ++ no_mode,
            .{name},
        ),
        .thinking_budget_unsupported => return args.fail(
            io,
            "--thinking-budget" ++ no_mode,
            .{name},
        ),
        .window_out_of_range => |ceiling| return args.fail(
            io,
            window_out_of_range_fmt,
            .{ceiling},
        ),
        .window_past_gpu => |p| {
            var buf: [frames_line_max]u8 = undefined;
            return args.fail(io, "{s}", .{windowPastGpuLine(&buf, p)});
        },
        .draft_max_out_of_range => |n| return args.fail(
            io,
            "--draft-max {d} is past the bound. Use 0 to {d}",
            .{ n, limits.max_draft_rows },
        ),
        .draft_no_block => |d| {
            // A file can hold next-token layers that no runner of its architecture reads.
            if (d.file_layers > 0) {
                return args.fail(
                    io,
                    "--draft-max {d}: the file of {s} holds {d} next-token layers, and no " ++
                        "runner of its architecture reads them. Use --draft-max 0",
                    .{ d.n, name, d.file_layers },
                );
            }
            return args.fail(
                io,
                "--draft-max {d} needs a model file with a next-token block, and {s} has none. " ++
                    "Use --draft-max 0",
                .{ d.n, name },
            );
        },
        .cpu_slots => |c| return args.fail(io, cpu_slots_fmt, .{ c.slots, c.sessions }),
        .cpu_slots_past_batch => |n| return args.fail(
            io,
            cpu_slots_past_batch_fmt,
            .{ limits.max_batch, n, limits.max_batch },
        ),
        .slots_no_swap => |q| {
            const head = "the GPU runner of this model cannot swap a session to RAM, so each " ++
                "of the --max-sessions {d} sessions needs a slot. ";
            if (q.kv_vram) {
                return args.fail(
                    io,
                    head ++ "--kv-vram gives {d} slots. Raise --kv-vram, or lower " ++
                        "--max-sessions to {d}",
                    .{ q.sessions, q.slots, q.slots },
                );
            }
            return args.fail(
                io,
                head ++ "--vram-slots gives {d} slots. Set --vram-slots to {d}, or lower " ++
                    "--max-sessions to {d}",
                .{ q.sessions, q.slots, q.sessions, q.slots },
            );
        },

        // Log the RAM refusals.
        .host_ram => |q| {
            var buf: [kv_budget.ram_refusal_text_max]u8 = undefined;
            log.err("{s}", .{kv_budget.formatRamRefusal(&buf, q)});
            return error.HostRamBudgetTooSmall;
        },
        .blob_ram => |q| {
            var buf: [kv_budget.blob_refusal_text_max]u8 = undefined;
            log.err("{s}", .{kv_budget.formatBlobRefusal(&buf, q)});
            return error.BlobRamBudgetTooSmall;
        },

        // Refuse the GPU placement flags.
        .gpu_layers_past_model => |g| return args.fail(
            io,
            "--gpu-layers {d} exceeds the model's {d} layers",
            .{ g.n, g.n_layers },
        ),
        .hybrid_slots => |n| return args.fail(
            io,
            "--gpu-layers holds at most {d} vram kv slots, and this run asks for {d}. " ++
                "Lower --vram-slots, or drop --gpu-layers",
            .{ limits.max_batch, n },
        ),
        .layer_split_vram => |p| return refuseLayerSplitVram(io, p),
        .layer_split_no_kv => |n_gpu| return args.fail(
            io,
            "--gpu-layers {d} puts no attention layer on the GPU. The GPU layers must hold one. " ++
                "Raise --gpu-layers",
            .{n_gpu},
        ),
        .whole_model_split => |pin| return refuseWholeModelSplit(io, pin),
        .rotation_split => |s| return args.fail(
            io,
            "--gpu-layers splits this model into {d} CPU layers and {d} GPU layers. The model " ++
                "rotates the input of its folded matrices, and a split applies no rotation on " ++
                "the GPU. Put every layer on the GPU: drop --gpu-layers, and lower --max-seq " ++
                "when the model and its KV do not fit. Or put every layer on the CPU: {s}",
            .{
                s.host_layers,
                s.n_layers - s.host_layers,
                // A bench refuses a zero count, so only a CPU build measures the host placement.
                if (s.kind == .bench) "a CPU build" else rotation_plan.cpu_advice,
            },
        ),
        .kv_vram_ceiling => |k| {
            log.err("kv budget: --max-seq {d} is past the model ceiling of {d} positions", .{
                k.window, k.ceiling,
            });
            return error.WindowExceedsCeiling;
        },
        .kv_vram_small => |k| {
            if (k.clamp) |c| {
                logClamp(c);
            }
            var buf: [frames_line_max]u8 = undefined;
            log.err("{s}", .{kvVramSmallLine(&buf, k)});
            return error.KvVramBudgetTooSmall;
        },

        // Refuse the expert frames.
        .expert_frames_needed => |n| {
            var buf: [frames_line_max]u8 = undefined;
            log.err("{s}: {s}", .{ name, framesNeededLine(&buf, n) });
            return error.VramBudgetExceeded;
        },
        .expert_frames_short => |short| {
            // Only a fused build plans expert frames.
            if (comptime frame_store == void) {
                unreachable;
            } else {
                var buf: [frames_line_max]u8 = undefined;
                switch (short.budget) {
                    .plan => unreachable,
                    // The placement gives a short device budget as `expert_frames_kv`.
                    .device_short => unreachable,
                    .host_short => |s| {
                        const line = hostFramesShortLine(&buf, s, short.host, short.shorter);
                        log.err("{s}: {s}", .{ name, line });
                        return error.HostRamBudgetTooSmall;
                    },
                }
            }
        },
        .expert_frames_past_experts => |p| return args.fail(
            io,
            "--expert-frames {d} is past the {d} experts of a layer of {s}. Use 0 to {d}, " ++
                "all, or auto",
            .{ p.n, p.experts, name, p.experts },
        ),
        .expert_frames_kv => |k| {
            var buf: [frames_line_max]u8 = undefined;
            log.err("{s}: {s}", .{ name, kvShortLine(&buf, k) });
            return error.VramBudgetExceeded;
        },
    }
}

/// The refusal line of a `--max-seq` value past the GPU ceiling and inside the CPU ceiling. It
/// names the CPU placement, which holds the longer window.
pub fn windowPastGpuLine(
    buf: *[frames_line_max]u8,
    p: @FieldType(resolve_mod.Refusal, "window_past_gpu"),
) []const u8 {
    assert(p.window > p.ceiling);
    assert(p.window <= p.cpu_ceiling);
    // A bench refuses a zero count, so only a CPU build measures the CPU placement.
    const remedy = if (p.kind == .bench) "Use a CPU build" else "Add --gpu-layers 0";
    return std.fmt.bufPrint(
        buf,
        "--max-seq {d} is past the {d} positions that the GPU runner of this model holds. The " ++
            "CPU runner holds up to {d} positions. {s} to run on the CPU, or lower --max-seq " ++
            "to {d}",
        .{ p.window, p.ceiling, p.cpu_ceiling, remedy, p.ceiling },
    ) catch unreachable;
}

/// The refusal line of a KV VRAM budget below its slots. A runner that cannot swap needs a slot
/// for each session, and a lower `--vram-slots` meets the `slots_no_swap` refusal there.
pub fn kvVramSmallLine(
    buf: *[frames_line_max]u8,
    k: @FieldType(resolve_mod.Refusal, "kv_vram_small"),
) []const u8 {
    assert(k.rows >= 1);
    assert(k.per_slot >= 1);
    const lower = if (k.evicts) "--vram-slots" else "--max-sessions";
    return std.fmt.bufPrint(
        buf,
        "kv budget: {d} MiB of KV cannot hold {d} slot(s). One slot costs {d:.1} MiB at " ++
            "window {d}, so raise --kv-vram to {d} MiB or more, or lower --max-seq / {s}",
        .{
            k.x_bytes / mib,
            k.rows,
            @as(f64, @floatFromInt(k.per_slot)) / mib,
            k.window,
            (k.per_slot * k.rows + mib - 1) / mib,
            lower,
        },
    ) catch unreachable;
}

/// The refusal line of a model whose experts do not all fit the plan line. It names the flag
/// value that plans the frames. Only `--expert-frames all` reaches it on `serve`.
pub fn framesNeededLine(
    buf: *[frames_line_max]u8,
    n: @FieldType(resolve_mod.Refusal, "expert_frames_needed"),
) []const u8 {
    assert(n.need_all > n.usable);
    const advice = switch (n.kind) {
        .run, .bench => "Pass --expert-frames auto to keep a part of the experts in host memory",
        .serve => "Drop --expert-frames all, so the serve default auto keeps a part of the " ++
            "experts in host memory",
    };
    return std.fmt.bufPrint(
        buf,
        "the model needs {d:.1} GiB of VRAM with every expert on the device, and the plan " ++
            "line is {d:.1} GiB. {s}",
        .{ gibOf(n.need_all), gibOf(n.usable), advice },
    ) catch unreachable;
}

/// The refusal line of a host frame budget below the need of the host frames. It names the bound
/// that holds the budget, because each bound has its own remedy. With `shorter`, it also names
/// the longest window at which the host frames fit the budget.
pub fn hostFramesShortLine(
    buf: *[frames_line_max]u8,
    short: expert_frames.Shortfall,
    host: device_placement.HostFramesBudget,
    shorter: ?device_placement.ShorterWindow,
) []const u8 {
    assert(short.need > short.budget);
    assert(short.budget <= host.bytes);

    var bound_buf: [frames_line_max / 2]u8 = undefined;
    const bound = switch (host.bound) {
        .ram => if (host.ramToFree(short.need)) |bytes| std.fmt.bufPrint(
            &bound_buf,
            "The bound is " ++ ram_share ++ " of the {d} bytes of free RAM, less the {d} bytes " ++
                "of the RAM plan. Free {d} bytes of RAM, then boot again",
            .{ host.ram_free.?, host.ram_plan, bytes },
        ) else std.fmt.bufPrint(
            &bound_buf,
            "The bound is " ++ ram_share ++ " of the {d} bytes of free RAM, less the {d} bytes " ++
                "of the RAM plan. The heap and the driver cap hold {d} bytes, so free RAM " ++
                "cannot hold the need. Use a device with more VRAM",
            .{ host.ram_free.?, host.ram_plan, host.other_bounds },
        ),
        .heap => std.fmt.bufPrint(
            &bound_buf,
            "The bound is " ++ ram_share ++ " of the free host-visible heap of the device. " ++
                "No flag raises it. Use a device with more VRAM",
            .{},
        ),
        .driver_cap => std.fmt.bufPrint(
            &bound_buf,
            "The bound is the cap of the driver entry, because a failed host-visible " ++
                "allocation can remove the device. No flag raises it. Use a device with more VRAM",
            .{},
        ),
        .none => std.fmt.bufPrint(&bound_buf, "No bound is known", .{}),
    } catch unreachable;
    var window_buf: [frames_line_max / 4]u8 = undefined;
    const window = if (shorter) |w| std.fmt.bufPrint(
        &window_buf,
        ". A shorter window leaves more device frames: at --max-seq {d} the host frames need " ++
            "{d} bytes",
        .{ w.window, w.need },
    ) catch unreachable else "";
    if (shorter) |w| assert(w.need <= short.budget);
    return std.fmt.bufPrint(
        buf,
        "expert frames: the host frames need {d} bytes of host-visible memory, and the host " ++
            "frame budget holds {d}. {s}{s}",
        .{ short.need, short.budget, bound, window },
    ) catch unreachable;
}

/// The plan line of the expert frames: the frames of each layer in each tier, and the bytes of
/// the frames of every layer in each tier. The spare frames are not in `device`.
pub fn framesPlanLine(buf: *[frames_line_max]u8, f: device_placement.Frames) []const u8 {
    assert(f.row_bytes > 0);
    assert(f.plan.host_bytes == @as(u64, f.plan.host) * f.row_bytes);
    return std.fmt.bufPrint(
        buf,
        "expert frames: device_frames={d} host_frames={d} device={d:.2} GiB host={d:.2} GiB",
        .{ f.plan.dev, f.plan.host, gibOf(f.plan.dev * f.row_bytes), gibOf(f.plan.host_bytes) },
    ) catch unreachable;
}

/// The refusal of an `auto` plan whose KV leaves less than the spare frames. No frame count
/// needs less device memory than the spare frames, so the line names the flags that shrink the
/// KV, and else a device with more VRAM.
pub fn kvShortLine(
    buf: *[frames_line_max]u8,
    k: @FieldType(resolve_mod.Refusal, "expert_frames_kv"),
) []const u8 {
    assert(k.short.need > k.short.budget);
    assert(k.n_slots >= 1);
    const remedy = switch (k.kind) {
        .serve => "Lower --max-sessions, --vram-slots, --kv-vram, or --max-seq to leave the " ++
            "frames more VRAM, or use a device with more VRAM",
        .run, .bench => "Lower --max-seq to leave the frames more VRAM, or use a device with " ++
            "more VRAM",
    };
    return std.fmt.bufPrint(
        buf,
        "expert frames: the KV of {d} slots x {d} positions takes {d} MiB of VRAM, and the " ++
            "device frames then hold {d} bytes of the {d} that their spare frames need. {s}",
        .{ k.n_slots, k.window, k.kv / mib, k.short.budget, k.short.need, remedy },
    ) catch unreachable;
}

/// The serve plan line of the expert frames: the frames of each tier beside the KV of every
/// slot, and the device frames that one slot costs. Each slot takes device frames, and each
/// device frame cuts the host reads, so the line names the flags that move the split.
pub fn serveFramesLine(
    buf: *[frames_line_max]u8,
    f: device_placement.Frames,
    plan: kv_budget.KvPlan,
) []const u8 {
    assert(f.row_bytes > 0);
    assert(plan.n_slots >= 1);
    assert(f.plan.host_bytes == @as(u64, f.plan.host) * f.row_bytes);
    const slot = plan.vram.kv / plan.n_slots;
    const slot_frames = @as(f64, @floatFromInt(slot)) / @as(f64, @floatFromInt(f.row_bytes));
    const advice = if (f.plan.host == 0)
        "Every expert is on the device"
    else
        "Fewer slots (--max-sessions) or a shorter window (--max-seq) give more device frames " ++
            "and fewer host reads";
    return std.fmt.bufPrint(
        buf,
        "expert frames: device_frames={d} host_frames={d} device={d:.2} GiB host={d:.2} GiB. " ++
            "The KV of {d} slots x {d} positions takes {d} MiB, {d} MiB a slot, the bytes of " ++
            "{d:.1} device frames. {s}",
        .{
            f.plan.dev,
            f.plan.host,
            gibOf(f.plan.dev * f.row_bytes),
            gibOf(f.plan.host_bytes),
            plan.n_slots,
            plan.window,
            plan.vram.kv / mib,
            slot / mib,
            slot_frames,
            advice,
        },
    ) catch unreachable;
}

/// The boot fill line of the expert frames: the bytes that the runner copied from the file into
/// every frame, and the seconds of the fill.
pub fn logFramesFill(bytes: u64, seconds: f64) void {
    assert(seconds >= 0);
    log.info("expert frames: boot fill bytes={d} seconds={d:.2}", .{ bytes, seconds });
}

/// The boot lines of a whole-model fused placement, in boot order, and its RAM plan. `session` is
/// true for `run` and `bench-model`, which log the window line when no cut replaces it.
pub fn logFused(
    io: Io,
    name: []const u8,
    f: device_placement.Fused,
    session: bool,
    kv_ram_named: bool,
    kv_dtype: dtype.KvDtype,
) !kv_budget.RamPlan {
    // Log the window cuts.
    if (f.clamp) |c| {
        logClamp(c);
    }

    if (f.cut) |c| {
        log.info("kv window: {d} slots at the default window of {d} positions do not fit " ++
            "the free VRAM, so the window is {d}", .{ c.n_slots, c.base, c.window });
    } else if (session) {
        logSessionWindow(f.window);
    }

    if (f.window.flag) |named| {
        if (f.plan.window < named) {
            log.warn(
                "kv window: --vram-slots {d} at --max-seq {d} does not fit the VRAM budget, " ++
                    "so the window is {d}",
                .{ f.plan.n_slots, named, f.plan.window },
            );
        }
    }

    // Log the budget findings.
    if (f.stranded) |st| {
        log.warn("kv budget: the ceiling of {d} slots cut the count this budget holds. " ++
            "{d} MiB of the {d} MiB stays unused. Raise --max-seq to give each slot " ++
            "a wider window", .{ st.max_slots, st.stranded / mib, st.x_bytes / mib });
    }

    if (f.device_slots) |ds| {
        log.info("kv budget: the {s} of {d} {t} holds one KV region of {d} slots at {d} " ++
            "positions, so the budget holds at most {d} slots", .{
            ds.limit.name, ds.limit.value, ds.limit.unit, ds.slots, ds.window, ds.slots,
        });
    }

    if (f.prefix == .default) {
        logPrefixDefault();
    }

    // Log the plan, the frames, then the RAM plan. A serve line states the trade-off of the
    // slots against the device frames.
    logPlan(f.plan, kv_dtype);
    if (f.frames) |frames| {
        var buf: [frames_line_max]u8 = undefined;
        const line = if (session) framesPlanLine(&buf, frames) else serveFramesLine(
            &buf,
            frames,
            f.plan,
        );
        log.info("{s}", .{line});
    }
    if (f.bound_frames) |at_bound| {
        logSparseDevice(f, at_bound);
    }

    return switch (f.ram_plan) {
        .ok => |q| blk: {
            logRamPlan(q, kv_ram_named);
            break :blk q;
        },
        .refused => |r| refuse(io, name, r),
    };
}

/// The line of a default window that the device buffer limits cut.
pub fn logClamp(c: device_placement.Clamp) void {
    log.info("kv window: {d} slots at the default window of {d} positions need a KV region " ++
        "of {d} {t}. The {s} is {d} {t}, so the window is {d}", .{
        c.n_slots,
        c.base,
        c.need,
        c.limit.unit,
        c.limit.name,
        c.limit.value,
        c.limit.unit,
        c.window,
    });
}

/// The sparse attention of `card`, or null for a card with no indexer.
pub fn sparseOf(card: loader.ModelCard) ?Sparse {
    const q = card.qwen4 orelse return null;
    const ix = q.indexer;
    const out: Sparse = .{
        .bound = gated_attention.denseMaxPositions(ix.budget, ix.group),
        .budget = ix.budget,
        .group = ix.group,
    };
    assert(out.bound >= out.budget);
    assert(out.budget % out.group == 0);
    return out;
}

/// The line of the selection of a row past the dense bound.
pub fn sparseLine(buf: *[sparse_line_max]u8, s: Sparse) []const u8 {
    assert(s.group >= 1);
    assert(s.budget % s.group == 0);
    return std.fmt.bufPrint(
        buf,
        "attention: sparse past {d} positions. A row reads the {d} best groups of {d} " ++
            "positions and the open group",
        .{ s.bound, s.budget / s.group, s.group },
    ) catch unreachable;
}

/// The line of the memory that a window past the dense bound costs. The device form names the
/// expert frames, because they are what a longer window takes from the step time.
pub fn tradeLine(buf: *[frames_line_max]u8, t: Trade) []const u8 {
    assert(t.n_slots >= 1);
    assert(t.window > t.bound);
    const plural = if (t.n_slots == 1) "" else "s";
    return switch (t.memory) {
        .host => |h| std.fmt.bufPrint(
            buf,
            "window trade: {d} slot{s} x {d} positions = {d} MiB of host memory, {d} MiB at " ++
                "{d} positions",
            .{ t.n_slots, plural, t.window, h.bytes / mib, h.bound_bytes / mib, t.bound },
        ),
        .device => |d| std.fmt.bufPrint(
            buf,
            "window trade: {d} slot{s} x {d} positions = {d} MiB of device memory. Device " ++
                "frames of each layer: {d} at this window, {d} at {d} positions. Host-visible " ++
                "memory: {d:.2} GB at this window, {d:.2} GB at {d} positions",
            .{
                t.n_slots,
                plural,
                t.window,
                d.bytes / mib,
                d.frames,
                d.bound_frames,
                t.bound,
                @as(f64, @floatFromInt(d.host_visible)) / gb,
                @as(f64, @floatFromInt(d.bound_host_visible)) / gb,
                t.bound,
            },
        ),
    } catch unreachable;
}

/// The two sparse attention lines of a host placement, when its window passes the dense bound.
pub fn logSparseHost(card: loader.ModelCard, kv_dtype: dtype.KvDtype, plan: kv_budget.KvPlan) void {
    const s = sparseOf(card) orelse return;
    if (plan.window <= s.bound) return;

    const total = kv_cost.costVector(card, kv_dtype).total();
    const n: u64 = plan.n_slots;
    var sparse_buf: [sparse_line_max]u8 = undefined;
    var trade_buf: [frames_line_max]u8 = undefined;
    log.info("{s}", .{sparseLine(&sparse_buf, s)});
    log.info("{s}", .{tradeLine(&trade_buf, .{
        .n_slots = plan.n_slots,
        .window = plan.window,
        .bound = s.bound,
        .memory = .{ .host = .{
            .bytes = n * kv_budget.perSlotBytes(total, plan.window),
            .bound_bytes = n * kv_budget.perSlotBytes(total, s.bound),
        } },
    })});
}

/// The resolved count of `--gpu-layers auto`, so a log names the split that the budget chose.
pub fn logAutoSplit(split: u32, n_layers: u32) void {
    std.debug.assert(n_layers >= 1);
    std.debug.assert(split <= n_layers);

    log.info("--gpu-layers auto: gpu {d}/{d} layers", .{ n_layers - split, n_layers });
}

/// The startup witness of the KV plan. `kv_dtype` is the dtype of the sizes.
pub fn logPlan(plan: kv_budget.KvPlan, kv_dtype: dtype.KvDtype) void {
    log.info("kv plan: {d} slots x {d} window{s} = {d} MiB vram kv, {d} MiB ram, {d} MiB prefix", .{
        plan.n_slots,
        plan.window,
        kv_dtype.planToken(),
        plan.vram.kv / mib,
        plan.ram.blobs / mib,
        plan.ram.prefix / mib,
    });
}

/// The whole precision map of a boot.
pub fn logPrecision(loaded: *const loader.Loaded, kv_dtype: dtype.KvDtype) void {
    log.info("precision: weights {s}, activations f32, accum f32, kv {t}, logits f32", .{
        weightQuantName(loaded),
        kv_dtype,
    });
}

/// Log the base window of a one-session command and its source. A clamped window logs nothing
/// here, because the clamp line logged it.
pub fn logSessionWindow(w: SessionWindow) void {
    if (w.device_clamped) return;

    if (w.flag == null and w.base < w.ceiling) {
        if (w.model_default) |d| {
            assert(d == w.base);
            log.info("kv window: {d} positions, the default of the model (model ceiling {d})", .{
                w.base, w.ceiling,
            });
            return;
        }
    }

    switch (windowSource(w.base, w.ceiling, w.flag)) {
        .flag => log.info("kv window: {d} positions, set by --max-seq (model ceiling {d})", .{
            w.base, w.ceiling,
        }),
        .ceiling => log.info("kv window: {d} positions, the model ceiling", .{w.base}),
        .budget => log.info("kv window: {d} positions, the {d} MiB session budget " ++
            "(model ceiling {d})", .{ w.base, w.session_bytes / mib, w.ceiling }),
    }
}

/// The boot lines of one RAM plan: the host bytes, then the blob tier. An absent tier prints
/// no line.
pub fn logRamPlan(q: kv_budget.RamPlan, kv_ram_named: bool) void {
    const r = q.ram;
    const parts_fmt = "{d} MiB host kv + {d} MiB blobs + {d} MiB prefix + {d} MiB stages{s}";
    // Only a CPU runner with drafting on holds draft state, so every other boot keeps its line.
    var drafts_buf: [48]u8 = undefined;
    const drafts_text = if (r.drafts > 0)
        std.fmt.bufPrint(&drafts_buf, " + {d} MiB drafts", .{r.drafts / mib}) catch unreachable
    else
        "";
    if (q.usable) |usable| {
        log.info("ram: {d} of {d} MiB usable = " ++ parts_fmt, .{
            r.hostBytes() / mib,
            usable / mib,
            r.host_kv / mib,
            r.blobs / mib,
            r.prefix / mib,
            r.swap_stages / mib,
            drafts_text,
        });
    } else {
        log.info("ram: {d} MiB, not checked = " ++ parts_fmt, .{
            r.hostBytes() / mib,
            r.host_kv / mib,
            r.blobs / mib,
            r.prefix / mib,
            r.swap_stages / mib,
            drafts_text,
        });
    }

    switch (q.tier) {
        .absent => {},
        .unenforced => log.info("kv ram tier: unenforced, " ++
            "{d} MiB need ({d} evictable sessions + 1 in a swap, {d} MiB each). " ++
            "Set --kv-ram to bound it", .{
            q.need / mib, q.evictable, q.blob / mib,
        }),
        .bounded => |bytes| {
            log.info("kv ram tier: bounded, {d} MiB for {d} evictable sessions " ++
                "(need {d} MiB, {d} MiB a blob)", .{
                bytes / mib, q.evictable, q.need / mib, q.blob / mib,
            });
            // A named budget below the need is a choice of backpressure. Say what it costs.
            if (kv_ram_named and bytes < q.need) {
                log.warn("kv ram tier: --kv-ram holds {d} MiB of blobs, " ++
                    "but the need is {d} MiB. A turn can wait until another session closes", .{
                    bytes / mib, q.need / mib,
                });
            }
        },
    }
}

/// The choice of a `run` or `bench-model` boot with `drafts` on its fused runner. The prompt cache
/// comes first, because its blob cannot hold the draft state at any size.
pub fn fusedDraftChoice(drafts: resolve_mod.Drafts, fused: FusedDrafts) DraftChoice {
    assert(drafts.cpu_rows <= drafts.asked);

    if (drafts.asked == 0) return .off;
    if (fused.prompt_cache) return .plain_prompt_cache;
    if (!fused.fits) return .plain_vram;

    return .on;
}

/// Log the one draft line of a `run` or `bench-model` boot on its fused runner, and return the
/// draft rows of the runner. A boot that drops a `--draft-max` count warns.
pub fn logFusedDrafts(drafts: resolve_mod.Drafts, fused: FusedDrafts) u32 {
    const choice = fusedDraftChoice(drafts, fused);
    const level: std.log.Level = if (drafts.explicit) .warn else .info;
    switch (choice) {
        .off, .plain_device, .plain_serve => {},
        .on => log.info("drafts: {d} for each draft round, {d} MiB of draft state on the " ++
            "device ({d} MiB of block kv)", .{
            drafts.asked,
            fused.vram_bytes / mib,
            fused.block_kv_bytes / mib,
        }),
        .plain_prompt_cache => {
            const text = "drafts: a prompt cache blob holds no draft state, so this run decodes " ++
                "plain. A run without --prompt-cache drafts";
            switch (level) {
                .warn => log.warn(text, .{}),
                else => log.info(text, .{}),
            }
        },
        .plain_vram => {
            const text = "drafts: the draft state needs {d} MiB of VRAM, and the plan leaves " ++
                "less under the usable share, so this run decodes plain. " ++
                "A smaller --max-seq leaves room";
            switch (level) {
                .warn => log.warn(text, .{fused.vram_bytes / mib}),
                else => log.info(text, .{fused.vram_bytes / mib}),
            }
        },
    }

    const rows: u32 = if (choice == .on) drafts.asked else 0;
    assert(rows <= limits.max_draft_rows);
    return rows;
}

/// The choice of a boot with `drafts` on the runner at `place`. The CPU runner ignores
/// `--prompt-cache`, so that flag keeps its drafts. `logFusedDrafts` decides for a fused runner.
pub fn draftChoice(drafts: resolve_mod.Drafts, place: DraftPlace) DraftChoice {
    assert(drafts.cpu_rows <= drafts.asked);

    if (drafts.asked == 0) return .off;
    return switch (place) {
        .device, .bench_device => .plain_device,
        .serve => .plain_serve,
        .cpu => blk: {
            assert(drafts.cpu_rows == drafts.asked);
            break :blk .on;
        },
    };
}

/// Log the one draft line of a boot, and return the draft rows of its runner. A runner with drafts
/// names its draft state at `window`, the term that the RAM plan holds.
pub fn logDrafts(
    card: loader.ModelCard,
    kv_dtype: dtype.KvDtype,
    drafts: resolve_mod.Drafts,
    place: DraftPlace,
    window: u32,
) u32 {
    const choice = draftChoice(drafts, place);
    switch (choice) {
        .off, .plain_prompt_cache, .plain_vram => {},
        .on => {
            const cost = kv_cost.draftCost(card, kv_dtype, 1, drafts.cpu_rows);
            log.info("drafts: {d} for each draft round, {d} MiB of draft state " ++
                "({d} MiB of block kv)", .{
                drafts.cpu_rows,
                cost.bytesAt(1, window) / mib,
                @as(u64, window) * cost.kv_bytes_per_token / mib,
            });
        },
        .plain_device => {
            const cpu_way = if (place == .bench_device)
                "A placement of every layer on the device drafts, and so does a CPU build"
            else
                "A placement of every layer on the device drafts, and so does --gpu-layers 0";
            const text = "drafts: the hybrid runner takes no draft row, so this run decodes " ++
                "plain. {s}";
            // A flag that the boot drops gets a warning, so a scripted flag does not look honored.
            if (drafts.explicit) {
                log.warn(text, .{cpu_way});
            } else {
                log.info(text, .{cpu_way});
            }
        },
        .plain_serve => {
            const text = "drafts: a session blob holds no draft state, so serve decodes plain";
            if (drafts.explicit) {
                log.warn(text, .{});
            } else {
                log.info(text, .{});
            }
        },
    }

    const rows: u32 = if (choice == .on) drafts.cpu_rows else 0;
    assert(rows <= limits.max_draft_rows);
    return rows;
}

/// The lines of a `--gpu-layers` boot before its placement.
pub fn logLayerChoice(p: device_placement.LayerChoice, n_layers: u32) void {
    if (p.slots_from) |from| {
        log.info("hybrid: {d} vram kv slots, clamped from {d}", .{ limits.max_batch, from });
    }

    if (p.clamp) |c| {
        logClamp(c);
    }

    if (p.prefix_default) {
        logPrefixDefault();
    }

    if (p.layer_split) |s| {
        var span_buffer: [kv_budget.layer_split_text_max]u8 = undefined;
        log.info("{s}", .{kv_budget.formatLayerSplit(s, &span_buffer)});
        if (p.pin == null) {
            logAutoSplit(s.host_layers, n_layers);
        }
    }

    if (p.all_host) {
        logAllHost();
    }

    if (p.selects == .fused) {
        logFusedPlacement(p.pin);
    }
}

/// The line of an auto split that took every layer of a model with folded weights to the CPU.
pub fn logAllHost() void {
    log.info("--gpu-layers auto: the model rotates the input of its folded matrices, and a " ++
        "split applies no rotation on the GPU. Not every layer fits on the GPU, so every " ++
        "layer runs on the CPU", .{});
}

/// The line of a serve runner that cannot copy a session out of its slot, so it keeps no prefix
/// cache. A boot that names a flag of the cache warns, so a scripted flag does not look honored.
pub fn logPrefixOff(device: bool, flags: PrefixFlags) void {
    const runner = if (device) "GPU" else "CPU";
    const text = "prefix cache: off. The {s} runner of this model cannot copy a session out of " ++
        "its slot, so serve keeps no prefix cache";
    if (!flags.any()) {
        log.info(text, .{runner});
        return;
    }

    log.warn(text ++ ". It ignores{s}{s}{s}", .{
        runner,
        if (flags.kv_ram) " --kv-ram" else "",
        if (flags.prefix_disk) " --prefix-disk" else "",
        if (flags.preload) " --preload" else "",
    });
}

/// The line of the prefix cache default that zero-config serve keeps without `--kv-ram`.
pub fn logPrefixDefault() void {
    log.info("prefix cache: {d} MiB default budget (set --kv-ram to size both ram tiers)", .{
        limits.serve_prefix_ram_default / mib,
    });
}

// -- helpers ----------------------------------------------------------------

/// The two sparse attention lines of a fused placement whose window passes the dense bound: the
/// selection of a row, and what the window takes from the expert frames.
fn logSparseDevice(f: device_placement.Fused, at_bound: device_placement.BoundFrames) void {
    const frames = f.frames.?;
    assert(f.plan.window > at_bound.bound);
    // A longer window never leaves more device frames.
    assert(frames.plan.dev <= at_bound.frames.plan.dev);

    var sparse_buf: [sparse_line_max]u8 = undefined;
    var trade_buf: [frames_line_max]u8 = undefined;
    log.info("{s}", .{sparseLine(&sparse_buf, .{
        .bound = at_bound.bound,
        .budget = at_bound.budget,
        .group = at_bound.group,
    })});
    log.info("{s}", .{tradeLine(&trade_buf, .{
        .n_slots = f.plan.n_slots,
        .window = f.plan.window,
        .bound = at_bound.bound,
        .memory = .{ .device = .{
            .bytes = f.plan.vram.kv,
            .frames = frames.plan.dev,
            .bound_frames = at_bound.frames.plan.dev,
            .host_visible = frames.plan.host_bytes,
            .bound_host_visible = at_bound.frames.plan.host_bytes,
        } },
    })});
}

fn refuseLayerSplitVram(io: Io, p: @FieldType(resolve_mod.Refusal, "layer_split_vram")) anyerror {
    const advice = switch (p.kind) {
        .run => "Lower --gpu-layers, or use a smaller / Q4 model",
        .serve => "Lower --gpu-layers or --max-seq, or use a smaller / Q4 model",
        .bench => "Lower --gpu-layers or use a smaller / Q4 model",
    };

    return args.fail(
        io,
        "--gpu-layers {d} needs ~{d} MiB of device budget, usable ~{d} MiB. {s}",
        .{ p.n_gpu, p.vram_bytes / mib, p.usable / mib, advice },
    );
}

fn refuseWholeModelSplit(io: Io, pin: ?u32) anyerror {
    const served = " resolves to a whole-model placement, " ++
        "which the fused (or CPU) runner already serves. Drop the flag, " ++
        "or pass a count above zero and below the layer count to run the hybrid";
    if (pin) |n_gpu| return args.fail(io, "--gpu-layers {d}" ++ served, .{n_gpu});

    return args.fail(io, "--gpu-layers auto" ++ served, .{});
}

fn gibOf(bytes: u64) f64 {
    return @as(f64, @floatFromInt(bytes)) / gib;
}

/// The line of a placement that holds the whole model on the device. A null `pin` is auto.
fn logFusedPlacement(pin: ?u32) void {
    const whole_model_text = "the budget holds the whole model, so the fused runner serves it";
    if (pin) |n| {
        log.info("--gpu-layers {d}: " ++ whole_model_text, .{n});
    } else {
        log.info("--gpu-layers auto: " ++ whole_model_text, .{});
    }
}

fn windowSource(window: u32, ceiling: u32, flag: ?u32) WindowSource {
    std.debug.assert(window >= 1);
    std.debug.assert(window <= ceiling);

    if (flag) |w| {
        std.debug.assert(w == window);

        return .flag;
    }

    return if (window == ceiling) .ceiling else .budget;
}

/// The weight quant of the precision line: the type of the first down projection.
fn weightQuantName(loaded: *const loader.Loaded) []const u8 {
    const t = tensor_lookup.find(loaded.tensors, "blk.0.ffn_down.weight") orelse return "unknown";
    return std.enums.tagName(dtype.GgmlType, t.dtype) orelse "unknown";
}

// -- tests ------------------------------------------------------------------

const test_fakes = @import("../../runtime/testing/test_fakes.zig");
const test_gguf = @import("../../runtime/testing/test_gguf.zig");

test "windowSource: a flag names its window, a default names the ceiling or the budget" {
    const ceiling: u32 = 8192;
    try std.testing.expectEqual(WindowSource.ceiling, windowSource(ceiling, ceiling, null));
    try std.testing.expectEqual(WindowSource.budget, windowSource(2816, ceiling, null));
    // A named window is the flag, even at the ceiling or at the default value.
    for ([_]u32{ 1, 2816, ceiling }) |w| {
        try std.testing.expectEqual(WindowSource.flag, windowSource(w, ceiling, w));
    }

    // The smallest ceiling holds one position, and a default there is the ceiling.
    try std.testing.expectEqual(WindowSource.ceiling, windowSource(1, 1, null));
}

test "fusedDraftChoice: the fused runner drafts when no cache is on and the draft state fits" {
    const on: resolve_mod.Drafts = .{ .asked = 2, .cpu_rows = 2 };
    const off: resolve_mod.Drafts = .{};
    const fits: FusedDrafts = .{
        .prompt_cache = false,
        .vram_bytes = 400 * mib,
        .block_kv_bytes = 64 * mib,
        .fits = true,
    };
    var cached = fits;
    cached.prompt_cache = true;
    var tight = fits;
    tight.fits = false;
    var both = cached;
    both.fits = false;
    try std.testing.expectEqual(DraftChoice.on, fusedDraftChoice(on, fits));
    try std.testing.expectEqual(DraftChoice.plain_prompt_cache, fusedDraftChoice(on, cached));
    try std.testing.expectEqual(DraftChoice.plain_vram, fusedDraftChoice(on, tight));
    try std.testing.expectEqual(DraftChoice.plain_prompt_cache, fusedDraftChoice(on, both));
    for ([_]FusedDrafts{ fits, cached, tight, both }) |fused| {
        try std.testing.expectEqual(DraftChoice.off, fusedDraftChoice(off, fused));
    }
}

test "draftChoice: the CPU runner drafts, and every plain boot with asked drafts says why" {
    const on: resolve_mod.Drafts = .{ .asked = 3, .cpu_rows = 3 };
    const served: resolve_mod.Drafts = .{ .asked = 3, .cpu_rows = 0 };
    const off: resolve_mod.Drafts = .{};
    try std.testing.expectEqual(DraftChoice.on, draftChoice(on, .cpu));
    try std.testing.expectEqual(DraftChoice.plain_device, draftChoice(on, .device));
    try std.testing.expectEqual(DraftChoice.plain_serve, draftChoice(served, .serve));
    try std.testing.expectEqual(DraftChoice.plain_device, draftChoice(served, .device));
    try std.testing.expectEqual(DraftChoice.plain_device, draftChoice(on, .bench_device));

    // `run --prompt-cache` keeps the drafts on the CPU runner, which ignores the cache. The
    // hybrid runner decodes plain with or without the flag.
    const cpu_input: resolve_mod.Input = .{ .prompt_cache = true };
    var card = test_fakes.testCard(.qwen35);
    card.nextn_layers = 1;
    const cached = try resolve_mod.draftsOf(.run, cpu_input, card);
    try std.testing.expectEqual(DraftChoice.on, draftChoice(cached, .cpu));
    try std.testing.expectEqual(DraftChoice.plain_device, draftChoice(cached, .device));
    inline for (std.meta.fields(DraftPlace)) |f| {
        try std.testing.expectEqual(DraftChoice.off, draftChoice(off, @enumFromInt(f.value)));
    }
}

test "kvVramSmallLine: a runner that cannot swap names no --vram-slots advice" {
    const slot: u64 = 2051 * 40_960 + 30 * 2_195_456;
    const cases = [_]struct { evicts: bool, rows: u64, want: []const u8 }{
        .{
            .evicts = false,
            .rows = 4,
            .want = "kv budget: 256 MiB of KV cannot hold 4 slot(s). One slot costs 142.9 MiB " ++
                "at window 2051, so raise --kv-vram to 572 MiB or more, or lower --max-seq / " ++
                "--max-sessions",
        },
        .{
            .evicts = true,
            .rows = 2,
            .want = "kv budget: 256 MiB of KV cannot hold 2 slot(s). One slot costs 142.9 MiB " ++
                "at window 2051, so raise --kv-vram to 286 MiB or more, or lower --max-seq / " ++
                "--vram-slots",
        },
    };
    var buf: [frames_line_max]u8 = undefined;
    for (cases) |case| {
        const line = kvVramSmallLine(&buf, .{
            .x_bytes = 256 * mib,
            .rows = case.rows,
            .evicts = case.evicts,
            .per_slot = slot,
            .window = 2051,
            .clamp = null,
        });
        try std.testing.expectEqualStrings(case.want, line);
    }
}

test "framesNeededLine: the line holds the need, the plan line, and the flag value" {
    var buf: [frames_line_max]u8 = undefined;
    const line = framesNeededLine(&buf, .{
        .kind = .run,
        .need_all = 24_093_170_816,
        .usable = 14_283_702_272,
    });
    try std.testing.expectEqualStrings("the model needs 22.4 GiB of VRAM with every expert on " ++
        "the device, and the plan line is 13.3 GiB. Pass --expert-frames auto to keep a part " ++
        "of the experts in host memory", line);
    const served = framesNeededLine(&buf, .{ .kind = .serve, .need_all = 2, .usable = 1 });
    try std.testing.expect(std.mem.indexOf(u8, served, "the serve default auto") != null);
}

test "serveFramesLine: the frames beside the KV of the slots, and the flags that move them" {
    var buf: [frames_line_max]u8 = undefined;
    const row: u64 = 83_558_400;
    const slot: u64 = 2051 * 40_960 + 30 * 2_195_456;
    const plan: kv_budget.KvPlan = .{
        .vram = .{ .weights = 0, .kv = 4 * slot, .logits = 0, .scratch = 0 },
        .ram = .{ .blobs = 0, .prefix = 0 },
        .n_slots = 4,
        .n_streams = 4,
        .window = 2051,
    };
    const frames: device_placement.Frames = .{
        .plan = .{
            .dev = 132,
            .host = 124,
            .unframed = 0,
            .device_bytes = 49_938_432 + 132 * row,
            .host_bytes = 124 * row,
        },
        .row_bytes = row,
    };
    try std.testing.expectEqualStrings("expert frames: device_frames=132 host_frames=124 " ++
        "device=10.27 GiB host=9.65 GiB. The KV of 4 slots x 2051 positions takes 571 MiB, " ++
        "142 MiB a slot, the bytes of 1.8 device frames. Fewer slots (--max-sessions) or a " ++
        "shorter window (--max-seq) give more device frames and fewer host reads", serveFramesLine(
        &buf,
        frames,
        plan,
    ));

    // A plan with every expert on the device names no trade-off.
    var all = frames;
    all.plan.dev = 256;
    all.plan.host = 0;
    all.plan.host_bytes = 0;
    const line = serveFramesLine(&buf, all, plan);
    try std.testing.expect(std.mem.endsWith(u8, line, ". Every expert is on the device"));
}

test "kvShortLine: the line names the KV, the shortfall, and the flags that shrink the KV" {
    var buf: [frames_line_max]u8 = undefined;
    const line = kvShortLine(&buf, .{
        .kind = .serve,
        .n_slots = 8,
        .window = 2051,
        .kv = 8 * (2051 * 40_960 + 30 * 2_195_456),
        .short = .{ .need = 49_938_432, .budget = 49_938_431 },
    });
    try std.testing.expectEqualStrings("expert frames: the KV of 8 slots x 2051 positions takes " ++
        "1143 MiB of VRAM, and the device frames then hold 49938431 bytes of the 49938432 that " ++
        "their spare frames need. Lower --max-sessions, --vram-slots, --kv-vram, or --max-seq " ++
        "to leave the frames more VRAM, or use a device with more VRAM", line);

    // A run holds one slot, so its line names the window alone.
    const run = kvShortLine(&buf, .{
        .kind = .run,
        .n_slots = 1,
        .window = 2051,
        .kv = 2051 * 40_960 + 30 * 2_195_456,
        .short = .{ .need = 49_938_432, .budget = 0 },
    });
    try std.testing.expect(std.mem.endsWith(u8, run, ". Lower --max-seq to leave the frames " ++
        "more VRAM, or use a device with more VRAM"));
    try std.testing.expect(std.mem.indexOf(u8, run, "--max-sessions") == null);
}

test "framesPlanLine: the frames of each tier and their bytes" {
    var buf: [frames_line_max]u8 = undefined;
    const row: u64 = 83_558_400;
    const line = framesPlanLine(&buf, .{
        .plan = .{
            .dev = 137,
            .host = 119,
            .unframed = 0,
            .device_bytes = 49_938_432 + 137 * row,
            .host_bytes = 119 * row,
        },
        .row_bytes = row,
    });
    try std.testing.expectEqualStrings(
        "expert frames: device_frames=137 host_frames=119 device=10.66 GiB host=9.26 GiB",
        line,
    );
}

test "hostFramesShortLine: the line names the need, the budget, the bound, and the remedy" {
    var buf: [frames_line_max]u8 = undefined;
    const heap: u64 = 16_356 << 20;

    // The RAM bound of native run B: the line names the bytes of RAM to free.
    const by_ram = device_placement.hostFramesBudget(.other, 9_400_000_000, 0, heap);
    const need: u64 = 10_194_124_800;
    const ram_short: expert_frames.Shortfall = .{ .need = need, .budget = by_ram.bytes };
    const ram_line = hostFramesShortLine(&buf, ram_short, by_ram, null);
    const ram_line_text = "expert frames: the host frames need 10194124800 " ++
        "bytes of host-visible memory, and the host frame budget holds 8225000000. The " ++
        "bound is 7/8 of the 9400000000 bytes of free RAM, less the 0 bytes of the RAM plan. " ++
        "Free 2250428344 bytes of RAM, then boot again";
    try std.testing.expectEqualStrings(ram_line_text, ram_line);

    // A need past the heap gets no RAM figure.
    const far_short: expert_frames.Shortfall = .{ .need = heap, .budget = by_ram.bytes };
    const far = hostFramesShortLine(&buf, far_short, by_ram, null);
    try std.testing.expect(std.mem.indexOf(u8, far, "free RAM cannot hold the need") != null);

    // The heap, the driver cap, and no bound each name the bound and no RAM figure.
    const by_heap = device_placement.hostFramesBudget(.other, 28 << 30, 0, heap);
    const heap_short: expert_frames.Shortfall = .{ .need = heap, .budget = by_heap.bytes };
    const heap_line = hostFramesShortLine(&buf, heap_short, by_heap, null);
    try std.testing.expect(std.mem.indexOf(u8, heap_line, "host-visible heap") != null);
    try std.testing.expect(std.mem.indexOf(u8, heap_line, "Free ") == null);
    const by_cap = device_placement.hostFramesBudget(.vulkan_on_d3d12, 28 << 30, 0, heap);
    const cap_short: expert_frames.Shortfall = .{ .need = heap, .budget = by_cap.bytes };
    const cap_line = hostFramesShortLine(&buf, cap_short, by_cap, null);
    try std.testing.expect(std.mem.indexOf(u8, cap_line, "cap of the driver entry") != null);
    try std.testing.expect(std.mem.indexOf(u8, cap_line, "Free ") == null);

    // A window past the dense bound also names the longest window whose host frames fit.
    const shorter: device_placement.ShorterWindow = .{ .window = 4096, .need = 8_105_164_800 };
    const window_line = hostFramesShortLine(&buf, ram_short, by_ram, shorter);
    try std.testing.expect(std.mem.startsWith(u8, window_line, ram_line_text));
    try std.testing.expect(std.mem.endsWith(u8, window_line, "then boot again. A shorter window " ++
        "leaves more device frames: at --max-seq 4096 the host frames need 8105164800 bytes"));
}

test "sparseLine: the dense bound, the groups of the budget, and the open group" {
    var buf: [sparse_line_max]u8 = undefined;
    try std.testing.expectEqualStrings(
        "attention: sparse past 2051 positions. A row reads the 512 best groups of 4 positions " ++
            "and the open group",
        sparseLine(&buf, .{ .bound = 2051, .budget = 2048, .group = 4 }),
    );
}

test "sparseOf: the bound of the indexer of the card, and null with no indexer" {
    var card = test_gguf.qwen4Card();
    try std.testing.expectEqual(
        Sparse{ .bound = 11, .budget = 8, .group = 4 },
        sparseOf(card).?,
    );
    card.qwen4 = null;
    try std.testing.expect(sparseOf(card) == null);
}

test "tradeLine: the memory at this window and at the bound, and the frames on a device" {
    var buf: [frames_line_max]u8 = undefined;
    // The figures of one slot of the real Qwen4 file at window 16384 on a 16 GB device.
    const device: Trade = .{
        .n_slots = 1,
        .window = 16_384,
        .bound = 2051,
        .memory = .{ .device = .{
            .bytes = 722 * mib,
            .frames = 126,
            .bound_frames = 134,
            .host_visible = 10_860_000_000,
            .bound_host_visible = 10_190_000_000,
        } },
    };
    try std.testing.expectEqualStrings(
        "window trade: 1 slot x 16384 positions = 722 MiB of device memory. Device frames of " ++
            "each layer: 126 at this window, 134 at 2051 positions. Host-visible memory: " ++
            "10.86 GB at this window, 10.19 GB at 2051 positions",
        tradeLine(&buf, device),
    );

    const host: Trade = .{
        .n_slots = 2,
        .window = 16_384,
        .bound = 2051,
        .memory = .{ .host = .{ .bytes = 1320 * mib, .bound_bytes = 160 * mib } },
    };
    try std.testing.expectEqualStrings(
        "window trade: 2 slots x 16384 positions = 1320 MiB of host memory, 160 MiB at 2051 " ++
            "positions",
        tradeLine(&buf, host),
    );
}

test "windowPastGpuLine: the line names the CPU ceiling and the flag that takes it" {
    var buf: [frames_line_max]u8 = undefined;
    const p: @FieldType(resolve_mod.Refusal, "window_past_gpu") = .{
        .kind = .run,
        .window = 16_384,
        .ceiling = 2051,
        .cpu_ceiling = 262_144,
    };
    try std.testing.expectEqualStrings(
        "--max-seq 16384 is past the 2051 positions that the GPU runner of this model holds. " ++
            "The CPU runner holds up to 262144 positions. Add --gpu-layers 0 to run on the CPU, " ++
            "or lower --max-seq to 2051",
        windowPastGpuLine(&buf, p),
    );
    var bench = p;
    bench.kind = .bench;
    try std.testing.expect(std.mem.indexOf(u8, windowPastGpuLine(&buf, bench), "Use a CPU build") !=
        null);
}
