//! Role. The matmul rules of the fused runners, as pure functions: the quant of each weight, the
//! kernel forms of each quant, and the kernel of each matmul. The layer kernel set and the lm_head
//! both call them, so one rule picks the kernel of every matmul of a step.
//!
//! Quant. `weightQuant` maps the dtype of one matrix to its quant, so one model can hold matrices
//! of several quants. It refuses a quant outside the `fused_quants` of the family. It allows F32
//! only for `ssm_alpha` and `ssm_beta`, because an F32 matmul streams 4 bytes per weight, and only
//! those small GDN gate matrices are F32 in a quantized file.
//!
//! Forms. `quantForms` gives what the kernels of one quant can record: the most rows that take a
//! matvec, the span matvec, and the GEMM. A Q8_0 matmul of 2 to `row_matvec_max` rows takes the
//! reduce kernel once per row, so each row gets the bits of a one-row step. Q2_0 takes the row
//! counts of Q8_0, and one dispatch of the span matvec takes all the rows of such a matmul, with
//! the bits of a one-row step for each row. Q4_0 takes the reduce kernel for one row alone and has
//! no GEMM. Its rows 2 to `row_matvec_max` stay on the batch kernel, so a Q4_0 model keeps the bits
//! of its batch steps. F32 has the reduce kernel alone, which takes every row of a step in one
//! dispatch.
//!
//! Rule. A matmul of at most `reduce_rows_max` rows takes the span matvec when the quant holds it,
//! else the reduce kernel once per row. From `gemm_min_batch` rows a quant with a GEMM takes it,
//! and the batch kernel takes the other counts.
//!
//! This file touches no device, so a CPU test proves the rules over every row count.

const std = @import("std");
const attn_split = @import("../../core/attn_split.zig");
const dtype = @import("../../core/dtype.zig");
const limits = @import("../../core/limits.zig");
const layer_kernels = @import("../layer_kernels.zig");

const Weight = layer_kernels.Weight;
const WeightQuant = layer_kernels.WeightQuant;
const assert = std.debug.assert;

// -- constants --------------------------------------------------------------

/// The row count where the tiled GEMM beats the single-wave batch kernel. The GEMM computes a full
/// 64-row tile, so it amortizes its weight reads only once the rows fill that height.
pub const gemm_min_batch: u32 = 64;

comptime {
    // A per-row step stays below the GEMM rows, so no row count has two kernels.
    for (limits.row_matvec_max_by_driver.values) |rows| {
        assert(rows < gemm_min_batch);
    }
}

// -- types ------------------------------------------------------------------

/// The kernel of one matmul. `reduce` records one reduce dispatch per row. `span` records one
/// dispatch of the span matvec for all the rows.
pub const MatmulKernel = enum { reduce, span, batch, gemm };

/// What the kernels of one quant record on one device. `matmulKernel` reads it alone.
pub const Forms = struct {
    /// The most rows that take a matvec: the smaller of the limit of the quant and the limit of
    /// the driver, or every row of a step for a quant with no batch kernel.
    reduce_rows_max: u32,
    /// The quant takes the span matvec, not the reduce kernel, for 1 to `reduce_rows_max` rows.
    span: bool,
    /// The quant holds a GEMM kernel.
    gemm: bool,
};

// -- api --------------------------------------------------------------------

/// The quant of a matrix of `d` in the role `role` on a family that reads `quants`. Null: the
/// fused runner reads no such matrix. A null `role` is the lm_head.
pub fn weightQuant(quants: []const WeightQuant, role: ?Weight, d: dtype.GgmlType) ?WeightQuant {
    if (role) |r| assert(r.isMatrix());

    const quant: WeightQuant = switch (d) {
        .q8_0 => .q8_0,
        .q4_0 => .q4_0,
        .q2_0 => .q2_0,
        .f32 => .f32,
        else => return null,
    };
    if (quant == .f32) {
        const r = role orelse return null;
        if (r != .ssm_alpha and r != .ssm_beta) return null;
    }

    if (std.mem.indexOfScalar(WeightQuant, quants, quant) == null) return null;
    return quant;
}

/// The forms of the kernels of `quant` on a driver with `row_matvec_max`, in a family that builds
/// the GEMM when `gemm` holds.
pub fn quantForms(quant: WeightQuant, row_matvec_max: u32, gemm: bool) Forms {
    assert(row_matvec_max >= 1);
    assert(row_matvec_max < gemm_min_batch);

    const forms: Forms = switch (quant) {
        .q8_0 => .{ .reduce_rows_max = row_matvec_max, .span = false, .gemm = gemm },
        .q2_0 => .{ .reduce_rows_max = row_matvec_max, .span = true, .gemm = gemm },
        .q4_0 => .{ .reduce_rows_max = 1, .span = false, .gemm = false },
        .f32 => .{ .reduce_rows_max = limits.step_rows_max, .span = false, .gemm = false },
    };
    if (quant != .f32) assert(forms.reduce_rows_max <= row_matvec_max);
    if (forms.span) assert(forms.reduce_rows_max <= limits.span_rows_max);
    if (forms.gemm) assert(gemm);
    return forms;
}

/// The kernel of one matmul over `rows` rows with the kernels of `forms`. Up to
/// `forms.reduce_rows_max` rows, a matmul takes a matvec, because the batch kernel reads the
/// weights slower than that many matvecs. The span matvec takes those rows in one dispatch.
pub fn matmulKernel(rows: u32, forms: Forms) MatmulKernel {
    assert(rows >= 1);
    assert(rows <= attn_split.max_plan_rows);
    assert(forms.reduce_rows_max >= 1);
    // Only a quant with no batch kernel takes the reduce kernel at a GEMM row count.
    if (forms.gemm) assert(forms.reduce_rows_max < gemm_min_batch);
    // The span matvec has one blob for each row count that it takes.
    if (forms.span) assert(forms.reduce_rows_max <= limits.span_rows_max);

    const matvec: MatmulKernel = if (forms.span) .span else .reduce;
    const choice: MatmulKernel = if (rows <= forms.reduce_rows_max)
        matvec
    else if (forms.gemm and rows >= gemm_min_batch)
        .gemm
    else
        .batch;
    if (rows == 1) assert(choice == matvec);
    if (choice == .reduce or choice == .span) assert(rows <= forms.reduce_rows_max);
    if (choice == .batch or choice == .gemm) assert(rows > forms.reduce_rows_max);
    if (choice == .span) assert(forms.span);
    if (choice == .reduce) assert(!forms.span);
    if (choice == .gemm) assert(forms.gemm);
    return choice;
}

// -- tests ------------------------------------------------------------------

const testing = std.testing;
const llama_layer = @import("../llama_layer.zig");
const qwen_layer = @import("../qwen_layer.zig");

test "matmulKernel: one row is a matvec, a GEMM count is GEMM, monotone over every form" {
    // The enum order follows the row count: the two matvecs, then batch, then GEMM.
    comptime assert(@intFromEnum(MatmulKernel.reduce) < @intFromEnum(MatmulKernel.batch));
    comptime assert(@intFromEnum(MatmulKernel.span) < @intFromEnum(MatmulKernel.batch));
    comptime assert(@intFromEnum(MatmulKernel.batch) < @intFromEnum(MatmulKernel.gemm));

    for ([_]bool{ false, true }) |span| {
        // The span matvec has a blob for each count up to `span_rows_max` only.
        const t_end = if (span) limits.span_rows_max + 1 else gemm_min_batch;
        const matvec: MatmulKernel = if (span) .span else .reduce;
        for ([_]bool{ false, true }) |gemm| {
            var t: u32 = 1;
            while (t < t_end) : (t += 1) {
                const forms: Forms = .{ .reduce_rows_max = t, .span = span, .gemm = gemm };
                var rows: u32 = 1;
                while (rows <= attn_split.max_plan_rows) : (rows += 1) {
                    const got = matmulKernel(rows, forms);
                    const in_matvec = rows <= t;
                    try testing.expectEqual(in_matvec, got == matvec);
                    try testing.expect(got != (if (span) MatmulKernel.reduce else .span));
                    const want_gemm = !in_matvec and gemm and rows >= gemm_min_batch;
                    try testing.expectEqual(want_gemm, got == .gemm);

                    // More rows never move the choice back toward the matvec.
                    if (rows > 1) {
                        const before = matmulKernel(rows - 1, forms);
                        try testing.expect(@intFromEnum(before) <= @intFromEnum(got));
                    }

                    // A higher limit never moves the choice away from the matvec.
                    if (t > 1) {
                        var lower_forms = forms;
                        lower_forms.reduce_rows_max = t - 1;
                        const lower = matmulKernel(rows, lower_forms);
                        try testing.expect(@intFromEnum(got) <= @intFromEnum(lower));
                    }
                }
            }
        }
    }
}

test "quantForms: Q4_0 takes the reduce kernel for one row only and never the GEMM" {
    for ([_]bool{ false, true }) |gemm| {
        var t: u32 = 1;
        while (t < gemm_min_batch) : (t += 1) {
            const q8 = quantForms(.q8_0, t, gemm);
            try testing.expectEqual(t, q8.reduce_rows_max);
            try testing.expect(!q8.span);
            try testing.expectEqual(gemm, q8.gemm);

            const q4 = quantForms(.q4_0, t, gemm);
            try testing.expectEqual(@as(u32, 1), q4.reduce_rows_max);
            try testing.expect(!q4.span);
            try testing.expect(!q4.gemm);

            // Rows 2 to `row_matvec_max` of a Q4_0 matmul keep the batch kernel, and every count
            // past one row takes it.
            var rows: u32 = 1;
            while (rows <= attn_split.max_plan_rows) : (rows += 1) {
                const want: MatmulKernel = if (rows == 1) .reduce else .batch;
                try testing.expectEqual(want, matmulKernel(rows, q4));
            }
        }
    }
}

test "quantForms: Q2_0 takes the row counts of Q8_0 with the span matvec in place of reduce" {
    for ([_]bool{ false, true }) |gemm| {
        for (limits.row_matvec_max_by_driver.values) |t| {
            const q8 = quantForms(.q8_0, t, gemm);
            const q2 = quantForms(.q2_0, t, gemm);
            try testing.expectEqual(q8.reduce_rows_max, q2.reduce_rows_max);
            try testing.expectEqual(q8.gemm, q2.gemm);
            try testing.expect(q2.span);

            // The two quants differ only where Q8_0 takes the reduce kernel.
            var rows: u32 = 1;
            while (rows <= attn_split.max_plan_rows) : (rows += 1) {
                const q8_kernel = matmulKernel(rows, q8);
                const want: MatmulKernel = if (q8_kernel == .reduce) .span else q8_kernel;
                try testing.expectEqual(want, matmulKernel(rows, q2));
            }
        }
    }
}

test "quantForms: F32 takes the reduce kernel for every row" {
    for ([_]bool{ false, true }) |gemm| {
        var t: u32 = 1;
        while (t < gemm_min_batch) : (t += 1) {
            // The F32 kernel takes no driver limit, because it has no batch kernel to fall to.
            const f32_forms = quantForms(.f32, t, gemm);
            try testing.expect(!f32_forms.gemm);
            try testing.expect(!f32_forms.span);
            var rows: u32 = 1;
            while (rows <= attn_split.max_plan_rows) : (rows += 1) {
                try testing.expectEqual(MatmulKernel.reduce, matmulKernel(rows, f32_forms));
            }
        }
    }
}

test "weightQuant: Q2_0 loads only on a family that lists it, and no family takes Q6_K or F16" {
    const families = [_][]const WeightQuant{ llama_layer.fused_quants, qwen_layer.fused_quants };
    for (families) |quants| {
        const q2: ?WeightQuant = if (std.mem.indexOfScalar(WeightQuant, quants, .q2_0) != null)
            .q2_0
        else
            null;
        for (std.enums.values(Weight)) |role| {
            if (!role.isMatrix()) continue;

            try testing.expectEqual(q2, weightQuant(quants, role, .q2_0));
            try testing.expectEqual(@as(?WeightQuant, null), weightQuant(quants, role, .q6_k));
            try testing.expectEqual(@as(?WeightQuant, null), weightQuant(quants, role, .f16));
            try testing.expectEqual(@as(?WeightQuant, .q8_0), weightQuant(quants, role, .q8_0));
        }

        try testing.expectEqual(q2, weightQuant(quants, null, .q2_0));
    }

    // The two families of the tree differ here, so the test covers both outcomes.
    try testing.expect(std.mem.indexOfScalar(WeightQuant, llama_layer.fused_quants, .q2_0) == null);
    try testing.expect(std.mem.indexOfScalar(WeightQuant, qwen_layer.fused_quants, .q2_0) != null);
}

test "weightQuant: F32 is a quant of ssm_alpha and ssm_beta alone" {
    const quants = [_]WeightQuant{ .q8_0, .f32 };
    for (std.enums.values(Weight)) |role| {
        if (!role.isMatrix()) continue;

        const gate = role == .ssm_alpha or role == .ssm_beta;
        const want: ?WeightQuant = if (gate) .f32 else null;
        try testing.expectEqual(want, weightQuant(&quants, role, .f32));
    }

    // The lm_head is no GDN gate, and a family without F32 refuses the gates too.
    try testing.expectEqual(@as(?WeightQuant, null), weightQuant(&quants, null, .f32));
    const q8_only = [_]WeightQuant{.q8_0};
    try testing.expectEqual(@as(?WeightQuant, null), weightQuant(&q8_only, .ssm_alpha, .f32));
}

test "weightQuant: a layer of Q8_0 and Q4_0 matrices loads only on a family that lists both" {
    // The attention matrices hold Q4_0, and the FFN matrices hold Q8_0.
    const layer = [_]struct { role: Weight, dtype: dtype.GgmlType }{
        .{ .role = .attn_q, .dtype = .q4_0 },
        .{ .role = .attn_k, .dtype = .q4_0 },
        .{ .role = .attn_v, .dtype = .q4_0 },
        .{ .role = .attn_o, .dtype = .q4_0 },
        .{ .role = .ffn_gate, .dtype = .q8_0 },
        .{ .role = .ffn_up, .dtype = .q8_0 },
        .{ .role = .ffn_down, .dtype = .q8_0 },
    };
    const families = [_][]const WeightQuant{ llama_layer.fused_quants, qwen_layer.fused_quants };
    for (families) |quants| {
        const both = std.mem.indexOfScalar(WeightQuant, quants, .q4_0) != null and
            std.mem.indexOfScalar(WeightQuant, quants, .q8_0) != null;
        var quant_of: layer_kernels.LayerQuants = .initFill(null);
        var loads = true;
        for (layer) |w| {
            const quant = weightQuant(quants, w.role, w.dtype);
            quant_of.set(w.role, quant);
            if (quant == null) {
                loads = false;
            }
        }

        try testing.expectEqual(both, loads);
        if (loads) {
            try testing.expectEqual(@as(?WeightQuant, .q4_0), quant_of.get(.attn_q));
            try testing.expectEqual(@as(?WeightQuant, .q8_0), quant_of.get(.ffn_down));
        }
    }

    // The two families of the tree differ here, so the test covers both outcomes.
    try testing.expect(std.mem.indexOfScalar(WeightQuant, llama_layer.fused_quants, .q4_0) != null);
    try testing.expect(std.mem.indexOfScalar(WeightQuant, qwen_layer.fused_quants, .q4_0) == null);
}

test "verify run: every trunk matmul of Qwen takes a matvec for each row, on every driver" {
    // A verify run holds at most `1 + max_draft_rows` rows, and a step with a verify run holds at
    // most `row_matvec_max` rows. A matvec gives each row the bits of its one-row step, and the
    // batch kernel and the GEMM do not.
    for (limits.row_matvec_max_by_driver.values) |row_max| {
        try testing.expect(1 + limits.max_draft_rows <= row_max);
        for (qwen_layer.fused_quants) |quant| {
            const forms = quantForms(quant, row_max, qwen_layer.fused_gemm);
            var rows: u32 = 1;
            while (rows <= row_max) : (rows += 1) {
                const kernel = matmulKernel(rows, forms);
                try testing.expect(kernel == .reduce or kernel == .span);
            }
        }
    }

    // Q4_0 takes the batch kernel from two rows, so no trunk weight of Qwen holds it. The
    // next-token block is advisory and takes it.
    try testing.expectEqual(MatmulKernel.batch, matmulKernel(2, quantForms(.q4_0, 8, false)));
    for (std.enums.values(Weight)) |role| {
        if (!role.isMatrix()) continue;

        const trunk = weightQuant(qwen_layer.fused_quants, role, .q4_0);
        try testing.expectEqual(@as(?WeightQuant, null), trunk);
        const block = weightQuant(qwen_layer.fused_block_quants, role, .q4_0);
        try testing.expectEqual(@as(?WeightQuant, .q4_0), block);
        const llama_block = weightQuant(llama_layer.fused_block_quants, role, .q4_0);
        try testing.expectEqual(@as(?WeightQuant, null), llama_block);
    }
}
