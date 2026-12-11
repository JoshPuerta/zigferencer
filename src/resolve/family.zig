//! The model families. One entry per architecture holds the runner of each
//! placement and the few values that differ between families. A command turns
//! the architecture into an entry once, and stays generic below that point:
//!
//!     switch (loaded.card.arch) {
//!         inline else => |arch| return bench(family.Of(arch), ...),
//!     }
//!
//! No command needs an edit after that.
//!
//! Comptime. `Of` returns the entry of an architecture, so a new architecture fails the build until
//! its entry exists. An entry without a GPU runner sets `Fused` and `Hybrid` to `void`. A device
//! dispatch site names them only behind `hasGpuRunner` and `hasHybridRunner`, and the boot refuses
//! a device placement of such a family with `checkGpuRunner` before it opens a device.
//!
//! No runner. An entry can hold no runner at all, while its loader and weight table exist. It sets
//! `Cpu`, `Fused`, and `Hybrid` to `void`. A dispatch site names its runners only behind
//! `hasCpuRunner`, and the boot refuses the file with `checkCpuRunner` after the weight check.
//! `inspect` and `list` read such a file.
//!
//! Placements. A family can hold a whole-model GPU runner and no hybrid runner, because a looped
//! model runs its core layers in several laps, and a split by layer range does not cut such a
//! program. The boot refuses a split of such a family with `wholeModelLayers`.

const std = @import("std");
const builtin = @import("builtin");
const build_options = @import("build_options");

const dtype = @import("../core/dtype.zig");
const kv_budget = @import("../core/kv_budget.zig");
const loader = @import("../io/gguf/loader.zig");
const runner_surface = @import("../runtime/runner_surface.zig");
const CpuRunner = @import("../runtime/cpu_runner.zig").CpuRunner;
const cpu_ops = @import("../runtime/cpu_ops.zig");
const cpu_profile = @import("../runtime/cpu_profile.zig");
const InklingRunner = @import("../runtime/inkling/runner.zig").InklingRunner;
const inkling_weights = @import("../runtime/inkling/weights.zig");
const qwen4_weights = @import("../runtime/qwen4/weights.zig");
const Qwen4Runner = @import("../runtime/qwen4/runner.zig").Qwen4Runner;
const weight_check = @import("../runtime/weight_check.zig");
const layer_kernels = @import("../runtime/layer_kernels.zig");
const llama_layer = @import("../runtime/llama_layer.zig");
const qwen_layer = @import("../runtime/qwen_layer.zig");

// A device runner resolves to `void` on a build without it, so a CPU build never
// analyzes the device code.
const fused_build = build_options.use_vulkan_fused_ops;
const fused_runner = if (fused_build) @import("../runtime/gpu/fused_runner.zig") else void;
const inkling_fused = if (fused_build) @import("../runtime/inkling/fused_runner.zig") else void;
const hybrid_runner = if (fused_build) @import("../runtime/hybrid_runner.zig") else void;
const qwen4_fused = if (fused_build) @import("../runtime/qwen4/fused_runner.zig") else void;

const log = std.log.scoped(.family);

/// The test runner fails a test that logs an error, and a refusal test expects the line.
const refusal_level: std.log.Level = if (builtin.is_test) .debug else .err;

/// The CPU op backend of the build in a hybrid tag, because the host layers of each backend give
/// other bits.
pub const cpu_tag_suffix = cpu_ops.tag_suffix;

// -- types ------------------------------------------------------------------

/// The entry of `arch`. The return value is a namespace, so each entry can hold
/// types and functions with signatures of its own.
pub fn Of(comptime arch: loader.Arch) type {
    return switch (arch) {
        .llama => Llama,
        .qwen35 => Qwen,
        .inkling2_loop => Inkling,
        .qwen4exp => Qwen4,
    };
}

/// Whether the entry `Family` has a runner. An entry without one has no GPU runner either.
pub fn hasCpuRunner(comptime Family: type) bool {
    comptime std.debug.assert(Family.Cpu != void or Family.Fused == void);
    return Family.Cpu != void;
}

/// Whether the entry `Family` has a GPU runner in this build. A CPU build has none.
pub fn hasGpuRunner(comptime Family: type) bool {
    comptime std.debug.assert(Family.Hybrid == void or Family.Fused != void);
    return Family.Fused != void;
}

/// Whether the entry `Family` has a hybrid runner in this build: a split by layer range.
pub fn hasHybridRunner(comptime Family: type) bool {
    comptime std.debug.assert(Family.Hybrid == void or Family.Fused != void);
    return Family.Hybrid != void;
}

/// Whether `Runner` can copy a session out of its slot. The swap and the prefix cache of `serve`
/// need it, and the session pool reads the same declaration. A `void` runner has none.
pub fn evicts(comptime Runner: type) bool {
    if (Runner == void) return false;
    return @hasDecl(Runner, "evictSlot");
}

/// Fail the build when the `fused_evicts` value of an entry disagrees with its fused runner. A CPU
/// build reads the value alone, because it holds no fused runner.
fn requireFusedEvicts(comptime Fused: type, comptime declared: bool) void {
    if (evicts(Fused) != declared) {
        @compileError(@typeName(Fused) ++ " disagrees with the fused_evicts of its entry");
    }
}

/// The `--gpu-layers` value of a device boot of `arch`. A family without a hybrid runner keeps
/// zero, maps `auto` and every layer to null (the whole model), and refuses a count between.
pub fn wholeModelLayers(
    arch: loader.Arch,
    gpu_layers: ?kv_budget.GpuLayers,
    n_layers: u32,
) error{SplitUnsupported}!?kv_budget.GpuLayers {
    const layers = gpu_layers orelse return null;
    const hybrid = switch (arch) {
        inline else => |a| comptime !hasGpuRunner(Of(a)) or hasHybridRunner(Of(a)),
    };
    if (hybrid) return layers;

    switch (layers) {
        .auto => return null,
        .count => |n| {
            if (n == 0) return layers;
            if (n >= n_layers) return null;

            const fmt = "--gpu-layers {d}: the architecture {t} runs every layer on the GPU or " ++
                "none. Use --gpu-layers {d}, or --gpu-layers 0 for the CPU backend";
            switch (refusal_level) {
                .err => log.err(fmt, .{ n, arch, n_layers }),
                else => log.debug(fmt, .{ n, arch, n_layers }),
            }

            return error.SplitUnsupported;
        },
    }
}

/// Refuse a device placement of `arch`, with one line and a typed error. The line names the
/// way to run the file on the CPU backend of this build.
pub fn refuseNoGpuRunner(arch: loader.Arch) error{UnsupportedArchitecture} {
    const fmt = "the architecture {t} has no GPU runner. " ++
        "--gpu-layers 0 runs it on the CPU backend of this build";
    switch (refusal_level) {
        .err => log.err(fmt, .{arch}),
        else => log.debug(fmt, .{arch}),
    }

    return error.UnsupportedArchitecture;
}

/// Refuse a file of `arch`, with one line and a typed error. The line names the commands that read
/// the file.
pub fn refuseNoRunner(arch: loader.Arch) error{UnsupportedArchitecture} {
    const fmt = "the architecture {t} has no runner in this build. inspect and list read its file";
    switch (refusal_level) {
        .err => log.err(fmt, .{arch}),
        else => log.debug(fmt, .{arch}),
    }

    // An entry can state the builds that hold its runner.
    switch (arch) {
        inline else => |a| if (comptime @hasDecl(Of(a), "runner_builds")) {
            switch (refusal_level) {
                .err => log.err("{s}", .{Of(a).runner_builds}),
                else => log.debug("{s}", .{Of(a).runner_builds}),
            }
        },
    }

    return error.UnsupportedArchitecture;
}

/// Refuse `arch` when its entry has no runner. Every boot calls it before a plan.
pub fn checkCpuRunner(arch: loader.Arch) error{UnsupportedArchitecture}!void {
    switch (arch) {
        inline else => |a| if (comptime !hasCpuRunner(Of(a))) return refuseNoRunner(a),
    }
}

/// Refuse a dev command that reads the surface of a GPU runner by layer range on a family whose
/// GPU runner walks a visit plan. The line names the commands that run that runner.
pub fn refuseNoLayerRunner(arch: loader.Arch, command: []const u8) error{UnsupportedArchitecture} {
    const fmt = "{s} needs a GPU runner by layer range, and the architecture {t} has none. " ++
        "run, serve, and bench-model run its GPU runner";
    switch (refusal_level) {
        .err => log.err(fmt, .{ command, arch }),
        else => log.debug(fmt, .{ command, arch }),
    }

    return error.UnsupportedArchitecture;
}

/// Refuse `arch` when its entry has no GPU runner. A GPU build calls it before it opens a device.
pub fn checkGpuRunner(arch: loader.Arch) error{UnsupportedArchitecture}!void {
    std.debug.assert(fused_build);

    switch (arch) {
        inline else => |a| if (comptime !hasGpuRunner(Of(a))) return refuseNoGpuRunner(a),
    }
}

const Llama = struct {
    pub const name = "llama";
    pub const Cpu = CpuRunner(llama_layer);
    pub const Fused = if (fused_build) fused_runner.FusedRunner(llama_layer) else void;
    pub const Hybrid = if (fused_build) hybrid_runner.HybridRunner(@This()) else void;
    pub const Layer = llama_layer;
    pub const profile_family = llama_layer.profile_family;

    /// Refuse a weight that the card does not describe.
    pub fn checkWeights(
        card: *const loader.ModelCard,
        tensors: []const loader.TensorRef,
    ) weight_check.Error!void {
        return weight_check.checkWeights(Layer, card, tensors);
    }

    // A build that names the entry checks its runners. The llama runners hold no recurrent state.
    comptime {
        runner_surface.requireSurface(Cpu, kv_budget.KvPlan);
        runner_surface.requireNoRecurrentState(Cpu);
        if (fused_build) {
            runner_surface.requireSurface(Fused, kv_budget.KvPlan);
            runner_surface.requireSurface(Hybrid, kv_budget.LayerSplit);
            runner_surface.requireNoRecurrentState(Fused);
            runner_surface.requireNoRecurrentState(Hybrid);
            requireFusedEvicts(Fused, fused_evicts);
        }
    }

    /// The fused runner can evict a session.
    pub const fused_evicts = true;

    /// The fused bench warms up before its timed runs.
    pub const fused_warmup = true;

    /// The fewest slots of a fused serve plan. The llama runner keeps a spare stream, so its serve
    /// plan holds two slots. A run or a bench plans one slot in every family.
    pub const fused_min_slots: u32 = 2;

    /// The fused path of `run` does not honor `--prompt-cache`.
    pub const prompt_cache = false;

    /// `run` logs a placement line where each placement starts.
    pub const run_logs_every_placement = true;

    /// The literal frame of a hybrid tag. The bound and the format share it.
    const hybrid_tag_prefix = "vulkan_hybrid" ++ cpu_tag_suffix ++ ":k=";

    pub const hybrid_tag_buf_len: usize = hybridTagBufLen(hybrid_tag_prefix);

    /// The provenance tag of a hybrid blob. `buf` must hold `hybrid_tag_buf_len` bytes.
    pub fn hybridBackendTag(
        buf: []u8,
        host_layers: u32,
        quant: layer_kernels.WeightQuant,
        kv_dtype: dtype.KvDtype,
    ) []const u8 {
        return formatHybridTag(hybrid_tag_prefix, buf, host_layers, quant, kv_dtype);
    }

    /// The tag of a blob of `runner` at `host_layers`.
    pub fn hybridTag(
        buf: []u8,
        runner: *const Hybrid,
        host_layers: u32,
        kv_dtype: dtype.KvDtype,
    ) []const u8 {
        return hybridBackendTag(buf, host_layers, runner.suffix.quant, kv_dtype);
    }
};

const Qwen = struct {
    pub const name = "qwen";
    pub const Cpu = CpuRunner(qwen_layer);
    pub const Fused = if (fused_build) fused_runner.FusedRunner(qwen_layer) else void;
    pub const Hybrid = if (fused_build) hybrid_runner.HybridRunner(@This()) else void;
    pub const Layer = qwen_layer;
    pub const profile_family = qwen_layer.profile_family;

    /// Refuse a weight that the card does not describe.
    pub fn checkWeights(
        card: *const loader.ModelCard,
        tensors: []const loader.TensorRef,
    ) weight_check.Error!void {
        return weight_check.checkWeights(Layer, card, tensors);
    }

    // A build that names the entry checks its runners. The qwen runners hold the GDN state.
    comptime {
        runner_surface.requireSurface(Cpu, kv_budget.KvPlan);
        runner_surface.requireRecurrentState(Cpu);
        if (fused_build) {
            runner_surface.requireSurface(Fused, kv_budget.KvPlan);
            runner_surface.requireSurface(Hybrid, kv_budget.LayerSplit);
            runner_surface.requireRecurrentState(Fused);
            runner_surface.requireRecurrentState(Hybrid);
            requireFusedEvicts(Fused, fused_evicts);
        }
    }

    pub const fused_evicts = true;

    pub const fused_warmup = false;

    pub const fused_min_slots: u32 = 1;

    /// The fused path of `run` honors `--prompt-cache`.
    pub const prompt_cache = true;

    /// `run` logs a placement line for a split only, before the split picks a runner.
    pub const run_logs_every_placement = false;

    /// The literal frame of a hybrid tag. The family name in it keeps the blobs of the two
    /// families apart.
    const hybrid_tag_prefix = "vulkan_hybrid_qwen" ++ cpu_tag_suffix ++ ":k=";

    pub const hybrid_tag_buf_len: usize = hybridTagBufLen(hybrid_tag_prefix);

    /// The provenance tag of a hybrid blob. `buf` must hold `hybrid_tag_buf_len` bytes.
    pub fn hybridBackendTag(
        buf: []u8,
        host_layers: u32,
        quant: layer_kernels.WeightQuant,
        kv_dtype: dtype.KvDtype,
    ) []const u8 {
        return formatHybridTag(hybrid_tag_prefix, buf, host_layers, quant, kv_dtype);
    }

    /// The tag of a blob of `runner` at `host_layers`.
    pub fn hybridTag(
        buf: []u8,
        runner: *const Hybrid,
        host_layers: u32,
        kv_dtype: dtype.KvDtype,
    ) []const u8 {
        return hybridBackendTag(buf, host_layers, runner.suffix.quant, kv_dtype);
    }
};

const Inkling = struct {
    pub const name = "inkling";
    pub const Cpu = InklingRunner;
    pub const Fused = if (fused_build) inkling_fused.InklingFusedRunner else void;
    // The core layers run in laps, so a split by layer range has no meaning for the family.
    pub const Hybrid = void;
    pub const profile_family: cpu_profile.Family = .inkling;

    // A build that names the entry checks its runners. The runners hold the conv states.
    comptime {
        runner_surface.requireSurface(Cpu, kv_budget.KvPlan);
        runner_surface.requireRecurrentState(Cpu);
        if (fused_build) {
            runner_surface.requireSurface(Fused, kv_budget.KvPlan);
            runner_surface.requireRecurrentState(Fused);
            requireFusedEvicts(Fused, fused_evicts);
        }
    }

    /// The fused runner cannot evict a session, so `serve` holds every session in a slot.
    pub const fused_evicts = false;

    /// The fused bench runs the profile flags in place of a warmup.
    pub const fused_warmup = false;

    pub const fused_min_slots: u32 = 1;

    pub const prompt_cache = false;

    /// `run` logs a placement line for a split only, as the other recurrent family does.
    pub const run_logs_every_placement = false;

    /// Refuse a weight that the card does not describe, or that no kernel of the build reads.
    pub fn checkWeights(
        card: *const loader.ModelCard,
        tensors: []const loader.TensorRef,
    ) weight_check.Error!void {
        return inkling_weights.checkWeights(card, tensors);
    }
};

const Qwen4 = struct {
    pub const name = "qwen4";
    pub const Cpu = Qwen4Runner;
    pub const Fused = if (fused_build) qwen4_fused.Qwen4FusedRunner else void;
    // Each runner of the family is an own runner with no layer range, so no split exists.
    pub const Hybrid = void;
    pub const profile_family: cpu_profile.Family = .qwen;

    // A build that names the entry checks its runners. The runners hold the recurrent states.
    comptime {
        runner_surface.requireSurface(Cpu, kv_budget.KvPlan);
        runner_surface.requireRecurrentState(Cpu);
        if (fused_build) {
            runner_surface.requireSurface(Fused, kv_budget.KvPlan);
            runner_surface.requireRecurrentState(Fused);
            requireFusedEvicts(Fused, fused_evicts);
        }
    }

    /// The fused runner cannot evict a session, so `serve` holds every session in a slot.
    pub const fused_evicts = false;

    pub const fused_warmup = false;

    pub const fused_min_slots: u32 = 1;

    pub const prompt_cache = false;

    pub const run_logs_every_placement = false;

    /// Refuse a weight that the card does not describe, or that the file cannot give its role.
    pub fn checkWeights(
        card: *const loader.ModelCard,
        tensors: []const loader.TensorRef,
    ) weight_check.Error!void {
        return qwen4_weights.checkWeights(card, tensors);
    }
};

// -- helpers ----------------------------------------------------------------

/// Bytes of the widest hybrid tag of an entry: the literal frame, the widest u32 layer count, the
/// separator, the longest weight quant name, and the widest KV dtype component.
fn hybridTagBufLen(comptime prefix: []const u8) usize {
    var widest: usize = 0;
    inline for (@typeInfo(layer_kernels.WeightQuant).@"enum".fields) |f| {
        widest = @max(widest, f.name.len);
    }

    const layers_max = std.fmt.comptimePrint("{d}", .{std.math.maxInt(u32)});
    return prefix.len + layers_max.len + 1 + widest + dtype.kv_tag_suffix_max;
}

/// The provenance tag of a hybrid blob, so a blob never restores across another family, host
/// layer count, weight quant, or KV dtype. Serve folds it into its backend fingerprint.
fn formatHybridTag(
    comptime prefix: []const u8,
    buf: []u8,
    host_layers: u32,
    quant: layer_kernels.WeightQuant,
    kv_dtype: dtype.KvDtype,
) []const u8 {
    std.debug.assert(buf.len >= comptime hybridTagBufLen(prefix));

    // The dtype component names only a non-identity dtype, so f32 keeps the shipped literal. The
    // bound makes the format infallible.
    return std.fmt.bufPrint(
        buf,
        prefix ++ "{d}:{t}{s}",
        .{ host_layers, quant, kv_dtype.tagSuffix() },
    ) catch unreachable;
}

// -- tests ------------------------------------------------------------------

const kv_cost = @import("../runtime/kv_cost.zig");
const testCard = @import("../runtime/testing/test_fakes.zig").testCard;

test "runner surface: every family entry holds the session surface" {
    // A comptime block of a container runs only when the build analyzes the container.
    inline for (comptime std.enums.values(loader.Arch)) |arch| {
        _ = &Of(arch).Cpu;
    }
}

test "hybrid tag: the texts on disk stay the shipped literals of both families" {
    const LlamaEntry = Of(.llama);
    const QwenEntry = Of(.qwen35);
    const llama_tag = "vulkan_hybrid" ++ cpu_tag_suffix;
    const qwen_tag = "vulkan_hybrid_qwen" ++ cpu_tag_suffix;
    var buf_a: [LlamaEntry.hybrid_tag_buf_len]u8 = undefined;
    var buf_b: [LlamaEntry.hybrid_tag_buf_len]u8 = undefined;
    var buf_c: [QwenEntry.hybrid_tag_buf_len]u8 = undefined;
    var buf_d: [QwenEntry.hybrid_tag_buf_len]u8 = undefined;
    var buf_e: [QwenEntry.hybrid_tag_buf_len]u8 = undefined;

    // The tags stay the shipped literals byte for byte, so no cached blob moves. A build of a
    // CPU backend other than the default adds its suffix. A Qwen runner holds Q8_0 weights only.
    const llama_15 = LlamaEntry.hybridBackendTag(&buf_a, 15, .q8_0, .f32);
    const llama_15_f16 = LlamaEntry.hybridBackendTag(&buf_b, 15, .q8_0, .f16);
    try std.testing.expectEqualStrings(llama_tag ++ ":k=15:q8_0", llama_15);
    try std.testing.expectEqualStrings(llama_tag ++ ":k=15:q8_0:kv=f16", llama_15_f16);
    const qwen_6 = QwenEntry.hybridBackendTag(&buf_c, 6, .q8_0, .f32);
    const qwen_12 = QwenEntry.hybridBackendTag(&buf_d, 12, .q8_0, .f32);
    const qwen_6_f16 = QwenEntry.hybridBackendTag(&buf_e, 6, .q8_0, .f16);
    try std.testing.expectEqualStrings(qwen_tag ++ ":k=6:q8_0", qwen_6);
    try std.testing.expectEqualStrings(qwen_tag ++ ":k=12:q8_0", qwen_12);
    try std.testing.expectEqualStrings(qwen_tag ++ ":k=6:q8_0:kv=f16", qwen_6_f16);
    try std.testing.expectEqualStrings(
        llama_tag ++ ":k=15:q4_0",
        LlamaEntry.hybridBackendTag(&buf_a, 15, .q4_0, .f32),
    );

    // The family name leads, so a blob of one family never restores into the other.
    try std.testing.expect(!std.mem.startsWith(u8, qwen_6, llama_tag ++ ":"));
    try std.testing.expect(!std.mem.startsWith(u8, llama_15, qwen_tag ++ ":"));

    // The widest tag of each family fits its bound exactly.
    const llama_widest = LlamaEntry.hybridBackendTag(&buf_a, std.math.maxInt(u32), .q8_0, .f16);
    try std.testing.expectEqual(LlamaEntry.hybrid_tag_buf_len, llama_widest.len);
    const qwen_widest = QwenEntry.hybridBackendTag(&buf_c, std.math.maxInt(u32), .q8_0, .f16);
    try std.testing.expectEqual(QwenEntry.hybrid_tag_buf_len, qwen_widest.len);
}

test "hybrid surface: the marker follows the CPU runner, and the slot reset exists" {
    if (comptime !fused_build) return error.SkipZigTest;

    try std.testing.expect(!Of(.llama).Hybrid.has_recurrent_state);
    try std.testing.expect(Of(.qwen35).Hybrid.has_recurrent_state);
    inline for (comptime std.enums.values(loader.Arch)) |arch| {
        if (comptime !hasHybridRunner(Of(arch))) continue;
        try std.testing.expect(@hasDecl(Of(arch).Hybrid, "resetSlotState"));
        try std.testing.expect(@hasDecl(Of(arch).Hybrid, "decodeHost"));
    }
}

test "gpu runner: a GPU build holds a runner of every family, and a split of the looped one" {
    if (comptime !fused_build) return error.SkipZigTest;

    inline for (comptime std.enums.values(loader.Arch)) |arch| {
        if (comptime !hasCpuRunner(Of(arch))) continue;
        try checkGpuRunner(arch);
    }

    try std.testing.expect(hasHybridRunner(Of(.llama)));
    try std.testing.expect(hasHybridRunner(Of(.qwen35)));
    try std.testing.expect(hasGpuRunner(Of(.inkling2_loop)));
    try std.testing.expect(!hasHybridRunner(Of(.inkling2_loop)));
}

test "wholeModelLayers: a looped family takes every layer or none, and a split refuses" {
    const n: u32 = 24;
    const GpuLayers = kv_budget.GpuLayers;
    const fused = comptime fused_build;
    // Zero keeps the CPU, and no flag keeps the default placement, in every family.
    for (std.enums.values(loader.Arch)) |arch| {
        try std.testing.expectEqual(@as(?GpuLayers, null), try wholeModelLayers(arch, null, n));
        const zero: GpuLayers = .{ .count = 0 };
        try std.testing.expectEqual(@as(?GpuLayers, zero), try wholeModelLayers(arch, zero, n));
    }

    // A family with a split keeps the flag as it is.
    const twelve: GpuLayers = .{ .count = 12 };
    try std.testing.expectEqual(@as(?GpuLayers, twelve), try wholeModelLayers(.qwen35, twelve, n));
    try std.testing.expectEqual(@as(?GpuLayers, .auto), try wholeModelLayers(.llama, .auto, n));

    // The looped family: `auto` and every layer are the whole model, and a split refuses.
    const arch: loader.Arch = .inkling2_loop;
    if (!fused) return;
    try std.testing.expectEqual(@as(?GpuLayers, null), try wholeModelLayers(arch, .auto, n));
    const all: GpuLayers = .{ .count = n };
    try std.testing.expectEqual(@as(?GpuLayers, null), try wholeModelLayers(arch, all, n));
    for ([_]u32{ 1, 12, n - 1 }) |count| {
        const refused = wholeModelLayers(arch, .{ .count = count }, n);
        try std.testing.expectError(error.SplitUnsupported, refused);
    }
}

test "no runner: a family with a card and no runner refuses every boot, and the others pass" {
    // Every family holds a CPU runner in every build, and a GPU build holds the GPU runner of each.
    inline for (comptime std.enums.values(loader.Arch)) |arch| {
        try std.testing.expect(hasCpuRunner(Of(arch)));
        try checkCpuRunner(arch);
        try std.testing.expectEqual(fused_build, hasGpuRunner(Of(arch)));
    }
    try std.testing.expect(!hasHybridRunner(Of(.qwen4exp)));
}

test "gpu runner: a CPU build holds no GPU runner in any family" {
    if (comptime fused_build) return error.SkipZigTest;

    inline for (comptime std.enums.values(loader.Arch)) |arch| {
        try std.testing.expect(!hasGpuRunner(Of(arch)));
    }
}

test "next-token block: the RAM plan and the CPU runner read one rule in every family" {
    inline for (comptime std.enums.values(loader.Arch)) |arch| {
        // A family without a layer file runs no next-token block.
        if (comptime !@hasDecl(Of(arch), "Layer")) continue;
        const Layer = Of(arch).Layer;
        for ([_]u32{ 0, 1 }) |nextn| {
            var card = testCard(arch);
            card.nextn_layers = nextn;
            const block = layer_kernels.hasNextTokenBlock(Layer, &card);
            try std.testing.expectEqual(block, kv_cost.hasNextTokenBlock(card));
            try std.testing.expectEqual(nextn > 0 and Layer.next_token_weights.len > 0, block);
        }
    }

    // Only the qwen35 family runs a block.
    var qwen = testCard(.qwen35);
    qwen.nextn_layers = 1;
    try std.testing.expect(kv_cost.hasNextTokenBlock(qwen));
    var llama = testCard(.llama);
    llama.nextn_layers = 1;
    try std.testing.expect(!kv_cost.hasNextTokenBlock(llama));
    try std.testing.expect(!kv_cost.hasNextTokenBlock(testCard(.inkling2_loop)));
}
