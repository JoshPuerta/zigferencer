//! The lines a boot prints: the boot log lines of `run`, `serve`, and the benches, and the
//! message of each `resolve` refusal. Every line keeps the `serve` log scope.
//!
//! Window source. A named window comes from the flag. A default at the model ceiling comes from
//! the ceiling. A default below it comes from the session byte budget.
//!
//! Precision line. The engine holds no graph IR a reader can inspect, so `logPrecision` is where
//! the per-site precisions become visible.

const std = @import("std");
const Io = std.Io;

const args = @import("../args.zig");
const resolve_mod = @import("../../resolve/resolve.zig");
const dtype = @import("../../core/dtype.zig");
const kv_budget = @import("../../core/kv_budget.zig");
const limits = @import("../../core/limits.zig");
const loader = @import("../../io/gguf/loader.zig");
const rotation_plan = @import("../../runtime/gpu/rotation_plan.zig");
const tensor_lookup = @import("../../runtime/tensor_lookup.zig");

const log = std.log.scoped(.serve);
const device_placement = resolve_mod.device_placement;

// -- constants --------------------------------------------------------------

const mib = 1024 * 1024;

/// The refusal of a slot count below the session count on the CPU runner.
pub const cpu_slots_fmt = "the CPU runner holds one slot per session, " ++
    "so --vram-slots {d} cannot serve --max-sessions {d}. " ++
    "Drop --vram-slots, or set it to the --max-sessions value";

/// The refusal of a `--max-seq` value out of range. It takes the model ceiling.
pub const window_out_of_range_fmt = "--max-seq must be in 1..{d} for this model";

// -- types ------------------------------------------------------------------

/// The window of a boot before any device fit. `resolve` states it.
pub const SessionWindow = resolve_mod.Window;

/// Where a window that no device fit cut came from.
const WindowSource = enum { flag, ceiling, budget };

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
        .cpu_slots => |c| return args.fail(io, cpu_slots_fmt, .{ c.slots, c.sessions }),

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
            logKvVramSmall(k);
            return error.KvVramBudgetTooSmall;
        },
    }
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

    if (f.prefix_default) {
        logPrefixDefault();
    }

    // Log the plan, then the RAM plan.
    logPlan(f.plan, kv_dtype);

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
    const parts_fmt = "{d} MiB host kv + {d} MiB blobs + {d} MiB prefix + {d} MiB stages";
    if (q.usable) |usable| {
        log.info("ram: {d} of {d} MiB usable = " ++ parts_fmt, .{
            r.hostBytes() / mib,
            usable / mib,
            r.host_kv / mib,
            r.blobs / mib,
            r.prefix / mib,
            r.swap_stages / mib,
        });
    } else {
        log.info("ram: {d} MiB, not checked = " ++ parts_fmt, .{
            r.hostBytes() / mib,
            r.host_kv / mib,
            r.blobs / mib,
            r.prefix / mib,
            r.swap_stages / mib,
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

/// The line of the prefix cache default that zero-config serve keeps without `--kv-ram`.
pub fn logPrefixDefault() void {
    log.info("prefix cache: {d} MiB default budget (set --kv-ram to size both ram tiers)", .{
        limits.serve_prefix_ram_default / mib,
    });
}

// -- helpers ----------------------------------------------------------------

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

fn logKvVramSmall(k: @FieldType(resolve_mod.Refusal, "kv_vram_small")) void {
    if (k.clamp) |c| {
        logClamp(c);
    }

    log.err("kv budget: {d} MiB of KV cannot hold {d} slot(s). " ++
        "One slot costs {d:.1} MiB at window {d}, so raise --kv-vram to {d} MiB or more, " ++
        "or lower --max-seq / --vram-slots", .{
        k.x_bytes / mib,
        k.rows,
        @as(f64, @floatFromInt(k.per_slot)) / mib,
        k.window,
        (k.per_slot * k.rows + mib - 1) / mib,
    });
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
