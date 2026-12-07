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
//! dispatch site names them only behind `hasGpuRunner`, and the boot refuses a device placement of
//! such a family with `checkGpuRunner` before it opens a device.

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
const linear_dispatch = @import("../runtime/linear_dispatch.zig");
const weight_check = @import("../runtime/weight_check.zig");
const layer_kernels = @import("../runtime/layer_kernels.zig");
const llama_layer = @import("../runtime/llama_layer.zig");
const qwen_layer = @import("../runtime/qwen_layer.zig");

// A device runner resolves to `void` on a build without it, so a CPU build never
// analyzes the device code.
const fused_build = build_options.use_vulkan_fused_ops;
const fused_runner = if (fused_build) @import("../runtime/gpu/fused_runner.zig") else void;
const hybrid_runner = if (fused_build) @import("../runtime/hybrid_runner.zig") else void;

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
    };
}

/// Whether the entry `Family` has a GPU runner in this build. A CPU build has none.
pub fn hasGpuRunner(comptime Family: type) bool {
    comptime std.debug.assert((Family.Fused == void) == (Family.Hybrid == void));
    return Family.Fused != void;
}

/// Refuse a device placement of `arch`, with one line and a typed error. The line names the
/// naive backend when the CPU backend of this build cannot read a dtype of `refs`.
pub fn refuseNoGpuRunner(
    arch: loader.Arch,
    refs: []const loader.TensorRef,
) error{UnsupportedArchitecture} {
    const fmt = "the architecture {t} has no GPU runner. {s}";
    const hint = noGpuRunnerHint(refs);
    switch (refusal_level) {
        .err => log.err(fmt, .{ arch, hint }),
        else => log.debug(fmt, .{ arch, hint }),
    }

    return error.UnsupportedArchitecture;
}

/// Refuse `arch` when its entry has no GPU runner. A GPU build calls it before it opens a device.
pub fn checkGpuRunner(
    arch: loader.Arch,
    refs: []const loader.TensorRef,
) error{UnsupportedArchitecture}!void {
    std.debug.assert(fused_build);

    switch (arch) {
        inline else => |a| if (comptime !hasGpuRunner(Of(a))) return refuseNoGpuRunner(a, refs),
    }
}

/// The second sentence of the refusal of `refuseNoGpuRunner`: the build that runs the file.
pub fn noGpuRunnerHint(refs: []const loader.TensorRef) []const u8 {
    if (linear_dispatch.naiveOnlyDtype(refs)) {
        return "A build with -Dops-backend=naive runs it on the CPU";
    }

    return "--gpu-layers 0 runs it on the CPU backend of this build";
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
        }
    }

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
        }
    }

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
    // The family has no GPU runner in any build. The boot refuses a device placement.
    pub const Fused = void;
    pub const Hybrid = void;
    pub const profile_family: cpu_profile.Family = .inkling;

    // A build that names the entry checks its runner. The runner holds the conv states.
    comptime {
        runner_surface.requireSurface(Cpu, kv_budget.KvPlan);
        runner_surface.requireRecurrentState(Cpu);
    }

    /// No fused plan exists for the family. The placement reads the value of every entry.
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
        if (comptime !hasGpuRunner(Of(arch))) continue;
        try std.testing.expect(@hasDecl(Of(arch).Hybrid, "resetSlotState"));
        try std.testing.expect(@hasDecl(Of(arch).Hybrid, "decodeHost"));
    }
}

test "gpu runner: a GPU build refuses a device placement of a family without one" {
    if (comptime !fused_build) return error.SkipZigTest;

    try checkGpuRunner(.llama, &.{});
    try checkGpuRunner(.qwen35, &.{});
    try std.testing.expect(!hasGpuRunner(Of(.inkling2_loop)));
    const refused = checkGpuRunner(.inkling2_loop, &.{});
    try std.testing.expectError(error.UnsupportedArchitecture, refused);
}

test "gpu runner: the refusal names the naive backend when this build cannot read the file" {
    var tensor: @import("../core/tensor.zig").Tensor = undefined;
    tensor.dtype = .q8_0;
    const plain = [_]loader.TensorRef{.{ .name = "blk.0.attn_q.weight", .tensor = tensor }};
    try std.testing.expectEqualStrings(
        "--gpu-layers 0 runs it on the CPU backend of this build",
        noGpuRunnerHint(&plain),
    );

    // The experts of the real file: the naive backend reads IQ2_XXS, and a SIMD backend does not.
    tensor.dtype = .iq2_xxs;
    const name = "blk.0.ffn_gate_up_exps.weight";
    const experts = [_]loader.TensorRef{.{ .name = name, .tensor = tensor }};
    const want = if (linear_dispatch.linearHasKernel(.iq2_xxs))
        "--gpu-layers 0 runs it on the CPU backend of this build"
    else
        "A build with -Dops-backend=naive runs it on the CPU";
    try std.testing.expectEqualStrings(want, noGpuRunnerHint(&experts));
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
