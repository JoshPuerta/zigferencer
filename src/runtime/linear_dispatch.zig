//! The batched-linear interface: one function picks the kernel by the weight dtype and fans the
//! quantized paths across outputs. Every CPU runner calls it, so the dtype ladder cannot drift
//! between the families.
//!
//! Load gate. A GGUF names each dtype, so a file can name one that no kernel reads.
//! `requireWeights` refuses such a file at runner init and names the tensor. The step functions
//! then carry no dtype error, and the dispatch treats any other dtype as unreachable.
//!
//! Backend gate. The IQ2_XXS and IQ4_NL linears and the Q4_K embedding exist in the naive backend
//! only. A build without them refuses such a weight with a hint that names the naive backend, so
//! no SIMD build runs a scalar kernel under its own name.
//!
//! Fan-out. The quantized paths split outputs across CPU threads. The f32 path serves norms, which
//! are tiny, so it stays serial.

const std = @import("std");
const builtin = @import("builtin");
const dtype = @import("../core/dtype.zig");
const kv_budget = @import("../core/kv_budget.zig");
const Tensor = @import("../core/tensor.zig").Tensor;
const loader = @import("../io/gguf/loader.zig");
const parallel = @import("parallel.zig");
const thread_policy = @import("thread_policy.zig");
const Pool = @import("pool.zig").Pool;
const tensor_lookup = @import("tensor_lookup.zig");

const ops = @import("cpu_ops.zig").ops;
const naive_ops = @import("../ops/naive.zig");

const log = std.log.scoped(.runner);

// -- constants --------------------------------------------------------------

/// The name endings of the block weights that reach `linearBatchDispatch`, in both families. A
/// next-token block adds its projection.
const block_linear_ends = [_][]const u8{
    ".attn_q.weight",
    ".attn_k.weight",
    ".attn_v.weight",
    ".attn_output.weight",
    ".attn_qkv.weight",
    ".attn_gate.weight",
    ".ssm_alpha.weight",
    ".ssm_beta.weight",
    ".ssm_out.weight",
    ".ffn_gate.weight",
    ".ffn_up.weight",
    ".ffn_down.weight",
    ".nextn.eh_proj.weight",
};

/// The name endings of the block weights that the runners read as f32, with no kernel between. The
/// first ending covers the head norm of a next-token block.
const block_f32_ends = [_][]const u8{
    "_norm.weight",
    ".ssm_a",
    ".ssm_dt.bias",
    ".ssm_conv1d.weight",
    ".nextn.enorm.weight",
    ".nextn.hnorm.weight",
};

const embed_name = loader.embed_tensor;
const head_name = loader.head_tensor;
const output_norm_name = loader.output_norm_tensor;

/// The refusal line: the tensor name, then the dtype.
pub const refusal_fmt = "tensor {s}: no kernel reads dtype {t} in this build";

/// The refusal line of the CPU runner when the naive backend reads every weight of the file.
pub const refusal_naive_fmt = refusal_fmt ++ ". Build with -Dops-backend=naive to read it";

/// The test runner fails a test that logs an error, and a refusal test expects this line.
const refusal_level: std.log.Level = if (builtin.is_test) .debug else .err;

// -- types ------------------------------------------------------------------

/// The runner that asks for its weights. Only a CPU runner can take the naive backend.
pub const RunnerKind = enum { cpu, gpu };

/// The kernel that reads a weight: a batched linear, or the embedding lookup.
pub const WeightKind = enum { linear, embed };

// -- api --------------------------------------------------------------------

/// True when `linearBatchDispatch` holds a kernel for `d` in this build.
pub fn linearHasKernel(d: dtype.GgmlType) bool {
    return linearIn(ops, d);
}

/// True when `embedLookup` reads `d` in this build.
pub fn embedHasKernel(d: dtype.GgmlType) bool {
    return embedIn(ops, d);
}

/// True when the naive backend reads `d` as a weight of `kind`. A refusal line of another build
/// then names the naive backend.
pub fn naiveReads(d: dtype.GgmlType, kind: WeightKind) bool {
    return switch (kind) {
        .linear => linearIn(naive_ops, d),
        .embed => embedIn(naive_ops, d),
    };
}

/// True when a tensor of `refs` holds a dtype that the naive backend reads and this build does
/// not. The check reads the dtypes alone, so it holds for the tensor names of every family.
pub fn naiveOnlyDtype(refs: []const loader.TensorRef) bool {
    for (refs) |*r| {
        const d = r.tensor.dtype;
        if (!linearHasKernel(d) and naiveReads(d, .linear)) return true;
        if (!embedHasKernel(d) and naiveReads(d, .embed)) return true;
    }

    return false;
}

/// The first weight of layers `[0..n_layers)`, the embedding, or the lm_head with a dtype that
/// no kernel reads, or null. A model with no `output.weight` ties the lm_head to the embedding.
/// A norm or a GDN parameter must be f32, because a runner views its bytes as f32 in place.
pub fn refusedWeight(refs: []const loader.TensorRef, n_layers: u32) ?*const loader.TensorRef {
    return refusedIn(ops, refs, n_layers);
}

/// Refuse the weights that `refusedWeight` finds, with one log line that names the tensor.
pub fn requireWeights(
    refs: []const loader.TensorRef,
    n_layers: u32,
    runner: RunnerKind,
) error{UnsupportedWeightDtype}!void {
    const refused = refusedWeight(refs, n_layers) orelse return;
    const args = .{ refused.name, refused.tensor.dtype };
    if (naiveHint(refs, n_layers, runner)) {
        switch (refusal_level) {
            .err => log.err(refusal_naive_fmt, args),
            else => log.debug(refusal_naive_fmt, args),
        }
    } else {
        switch (refusal_level) {
            .err => log.err(refusal_fmt, args),
            else => log.debug(refusal_fmt, args),
        }
    }

    return error.UnsupportedWeightDtype;
}

/// Dispatch the batched linear kernel for the weight dtype. The kernel writes `outs` rows at
/// stride `w.shape[1]`. `requireWeights` proves the dtype at runner init.
pub fn linearBatchDispatch(
    pool: *Pool,
    policy: thread_policy.Policy,
    inputs: []const f32,
    w: Tensor,
    outs: []f32,
    batch: usize,
) void {
    switch (w.dtype) {
        .f32 => ops.linearF32Batch(inputs, w, outs, batch, @intCast(w.shape[1])),
        .q8_0 => parallel.linearBatch(pool, policy, ops.linearF32Q80Batch, inputs, w, outs, batch),
        .q4_0 => parallel.linearBatch(pool, policy, ops.linearF32Q40Batch, inputs, w, outs, batch),
        .q4_1 => parallel.linearBatch(pool, policy, ops.linearF32Q41Batch, inputs, w, outs, batch),
        .q6_k => parallel.linearBatch(pool, policy, ops.linearF32Q6KBatch, inputs, w, outs, batch),
        .q2_0 => parallel.linearBatch(pool, policy, ops.linearF32Q20Batch, inputs, w, outs, batch),
        .iq2_xxs => if (comptime linearIn(ops, .iq2_xxs)) {
            parallel.linearBatch(pool, policy, ops.linearF32Iq2XxsBatch, inputs, w, outs, batch);
        } else unreachable,
        .iq4_nl => if (comptime linearIn(ops, .iq4_nl)) {
            parallel.linearBatch(pool, policy, ops.linearF32Iq4NlBatch, inputs, w, outs, batch);
        } else unreachable,
        else => unreachable,
    }
}

// -- helpers ----------------------------------------------------------------

fn refusedIn(
    comptime backend: type,
    refs: []const loader.TensorRef,
    n_layers: u32,
) ?*const loader.TensorRef {
    const tied_head = tensor_lookup.find(refs, head_name) == null;
    for (refs) |*r| {
        const d = r.tensor.dtype;
        if (std.mem.eql(u8, r.name, embed_name)) {
            if (!embedIn(backend, d)) return r;
            if (tied_head and !linearIn(backend, d)) return r;
        } else if (isLinearWeight(r.name, n_layers) and !linearIn(backend, d)) {
            return r;
        } else if (isF32Weight(r.name, n_layers) and d != .f32) {
            return r;
        }
    }

    return null;
}

/// True when the refusal line of `runner` names the naive backend: a CPU runner, and a file that
/// the naive backend reads whole.
fn naiveHint(refs: []const loader.TensorRef, n_layers: u32, runner: RunnerKind) bool {
    return runner == .cpu and refusedIn(naive_ops, refs, n_layers) == null;
}

fn linearIn(comptime backend: type, d: dtype.GgmlType) bool {
    return switch (d) {
        .f32, .q8_0, .q4_0, .q4_1, .q6_k, .q2_0 => true,
        .iq2_xxs => @hasDecl(backend, "linearF32Iq2XxsBatch"),
        .iq4_nl => @hasDecl(backend, "linearF32Iq4NlBatch"),
        else => false,
    };
}

/// A SIMD backend aliases the naive `embedLookup`, so it can decode Q4_K. It refuses Q4_K all the
/// same, so a SIMD build never runs a part of a file on a scalar kernel under its own name.
fn embedIn(comptime backend: type, d: dtype.GgmlType) bool {
    return switch (d) {
        .f32, .q8_0, .q4_0, .q4_1, .q2_0 => true,
        .q4_k => @hasDecl(backend, "dequantQ4K"),
        else => false,
    };
}

fn isLinearWeight(name: []const u8, n_layers: u32) bool {
    if (std.mem.eql(u8, name, head_name)) return true;

    const block = tensor_lookup.blockIndex(name) orelse return false;
    if (block >= n_layers) return false;

    for (block_linear_ends) |end| {
        if (std.mem.endsWith(u8, name, end)) return true;
    }

    return false;
}

fn isF32Weight(name: []const u8, n_layers: u32) bool {
    if (std.mem.eql(u8, name, output_norm_name)) return true;

    const block = tensor_lookup.blockIndex(name) orelse return false;
    if (block >= n_layers) return false;

    for (block_f32_ends) |end| {
        if (std.mem.endsWith(u8, name, end)) return true;
    }

    return false;
}

// -- tests ------------------------------------------------------------------

const CpuRunner = @import("cpu_runner.zig").CpuRunner;

fn refFor(name: []const u8, d: dtype.GgmlType) loader.TensorRef {
    var tensor: Tensor = undefined;
    tensor.dtype = d;
    return .{ .name = name, .tensor = tensor };
}

test "refusedWeight: the embedding, the lm_head, and a block weight in range" {
    const norm = "blk.0.attn_norm.weight";
    const q0 = "blk.0.attn_q.weight";
    const q1 = "blk.1.attn_q.weight";
    const Case = struct { refs: []const loader.TensorRef, want: ?[]const u8 };
    const cases = [_]Case{
        .{ .refs = &.{ refFor(embed_name, .q8_0), refFor(q0, .q8_0) }, .want = null },
        .{ .refs = &.{ refFor(embed_name, .q2_0), refFor(q0, .q2_0) }, .want = null },
        .{ .refs = &.{ refFor(embed_name, .q5_0), refFor(q0, .q8_0) }, .want = embed_name },
        .{ .refs = &.{ refFor(embed_name, .q8_0), refFor(q0, .q5_0) }, .want = q0 },
        .{ .refs = &.{ refFor(embed_name, .q8_0), refFor(head_name, .i8) }, .want = head_name },
        // q6_k has a matmul kernel and no embedding kernel.
        .{ .refs = &.{refFor(embed_name, .q6_k)}, .want = embed_name },
        // Only layer 0 runs here.
        .{ .refs = &.{ refFor(q1, .q5_0), refFor(norm, .f32) }, .want = null },
        // A runner views a norm as f32 in place, so a quantized norm has no reader.
        .{ .refs = &.{refFor(norm, .q8_0)}, .want = norm },
        .{ .refs = &.{refFor(output_norm_name, .f16)}, .want = output_norm_name },
        .{ .refs = &.{refFor("blk.0.ssm_a", .q8_0)}, .want = "blk.0.ssm_a" },
        .{ .refs = &.{refFor("blk.1.ssm_a", .q8_0)}, .want = null },
    };
    for (cases) |case| {
        const got = refusedWeight(case.refs, 1);
        if (case.want) |want| {
            try std.testing.expectEqualStrings(want, got.?.name);
            var buf: [96]u8 = undefined;
            const text = try std.fmt.bufPrint(&buf, refusal_fmt, .{ want, got.?.tensor.dtype });
            try std.testing.expect(std.mem.find(u8, text, want) != null);
        } else {
            try std.testing.expectEqual(null, got);
        }
    }
}

test "a SIMD build refuses the types of the naive backend alone, with the hint" {
    const gate = "blk.0.ffn_gate.weight";
    const down = "blk.0.ffn_down.weight";
    const Case = struct { refs: []const loader.TensorRef, refused: ?[]const u8 };
    const naive_build = @hasDecl(ops, "dequantQ4K");
    const cases = [_]Case{
        .{
            .refs = &.{ refFor(embed_name, .q8_0), refFor(gate, .iq2_xxs), refFor(down, .iq4_nl) },
            .refused = if (naive_build) null else gate,
        },
        .{
            .refs = &.{ refFor(embed_name, .q8_0), refFor(down, .iq4_nl) },
            .refused = if (naive_build) null else down,
        },
        .{
            .refs = &.{ refFor(embed_name, .q4_k), refFor(head_name, .q6_k) },
            .refused = if (naive_build) null else embed_name,
        },
    };
    for (cases) |case| {
        // The naive backend reads every case, so a refusal of the CPU runner carries the hint. The
        // GPU runner cannot take the naive backend, so its line has no hint.
        try std.testing.expectEqual(null, refusedIn(naive_ops, case.refs, 1));
        try std.testing.expect(naiveHint(case.refs, 1, .cpu));
        try std.testing.expect(!naiveHint(case.refs, 1, .gpu));
        const got = refusedWeight(case.refs, 1);
        if (case.refused) |want| {
            try std.testing.expectEqualStrings(want, got.?.name);
            const refused = requireWeights(case.refs, 1, .cpu);
            try std.testing.expectError(error.UnsupportedWeightDtype, refused);
        } else {
            try std.testing.expectEqual(null, got);
            try requireWeights(case.refs, 1, .cpu);
        }
    }

    // A Q4_K table with no lm_head is also the head, and no backend has a Q4_K linear.
    const tied = [_]loader.TensorRef{refFor(embed_name, .q4_k)};
    try std.testing.expectEqualStrings(embed_name, refusedIn(naive_ops, &tied, 1).?.name);
    try std.testing.expect(!naiveHint(&tied, 1, .cpu));

    var buf: [128]u8 = undefined;
    const text = try std.fmt.bufPrint(&buf, refusal_naive_fmt, .{ gate, dtype.GgmlType.iq2_xxs });
    try std.testing.expectEqualStrings(
        "tensor blk.0.ffn_gate.weight: no kernel reads dtype iq2_xxs in this build. " ++
            "Build with -Dops-backend=naive to read it",
        text,
    );
}

test "refusedWeight: the weights of a next-token block count when the range holds the block" {
    const proj = "blk.1.nextn.eh_proj.weight";
    const enorm = "blk.1.nextn.enorm.weight";
    const hnorm = "blk.1.nextn.hnorm.weight";
    const head_norm = "blk.1.nextn.shared_head_norm.weight";
    const Case = struct { ref: loader.TensorRef, want: bool };
    const cases = [_]Case{
        .{ .ref = refFor(proj, .q4_0), .want = false },
        .{ .ref = refFor(proj, .q5_0), .want = true },
        .{ .ref = refFor(enorm, .q8_0), .want = true },
        .{ .ref = refFor(hnorm, .f16), .want = true },
        .{ .ref = refFor(head_norm, .q8_0), .want = true },
        .{ .ref = refFor(hnorm, .f32), .want = false },
    };
    for (cases) |case| {
        const refs = [_]loader.TensorRef{ refFor(embed_name, .q8_0), case.ref };
        // A trunk of one layer leaves the block out, and a range of two holds it.
        try std.testing.expectEqual(null, refusedWeight(&refs, 1));
        const got = refusedWeight(&refs, 2);
        try std.testing.expectEqual(case.want, got != null);
    }
}

fn expectRunnerRefuses(comptime Runner: type, card: loader.ModelCard) !void {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();

    var pool: Pool = undefined;
    try pool.init(std.testing.io, 1, 0);
    defer pool.deinit();

    const cases = [_][]const loader.TensorRef{
        &.{refFor(embed_name, .q5_0)},
        &.{ refFor(embed_name, .q8_0), refFor("blk.0.attn_q.weight", .q5_0) },
    };
    for (cases) |refs| {
        var loaded: loader.Loaded = undefined;
        loaded.card = card;
        loaded.tensors = refs;
        const refused = Runner.init(arena_state.allocator(), &loaded, .{
            .plan = kv_budget.pinned(1, 16),
            .max_rows = 1,
            .pool = &pool,
            .policy = .{},
            .kv_dtype = .f32,
        });
        try std.testing.expectError(error.UnsupportedWeightDtype, refused);
    }
}

test "runner init refuses a dtype from the file before the first step" {
    var card: loader.ModelCard = undefined;
    card.n_layers = 1;
    card.arch = .llama;
    card.gdn = null;
    card.inkling = null;
    try expectRunnerRefuses(CpuRunner(@import("llama_layer.zig")), card);

    var gdn: loader.GdnParams = undefined;
    gdn.full_attention_interval = 1;
    card.arch = .qwen35;
    card.gdn = gdn;
    try expectRunnerRefuses(CpuRunner(@import("qwen_layer.zig")), card);
}
