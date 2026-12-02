//! Role. The matmul kernel choice of the fused runners: one pure function of the row count, the
//! weight quant, and the kernels that a runner holds. The layer kernel set and the lm_head both
//! call it, so one rule picks the kernel of every matmul of a step.
//!
//! Rule. One row takes the reduce kernel. A Q8_0 matmul of 2 to `row_matvec_max` rows takes the
//! reduce kernel once per row, so each row gets the bits of a one-row step. From `gemm_min_batch`
//! rows a runner with a GEMM takes it, and the batch kernel takes the other counts. The GEMM has
//! no Q4_0 form, so a Q4_0 runner holds no GEMM.
//!
//! This file touches no device, so a CPU test proves the rule over every row count.

const std = @import("std");
const attn_split = @import("../../core/attn_split.zig");
const limits = @import("../../core/limits.zig");
const layer_kernels = @import("../layer_kernels.zig");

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

/// The kernel of one matmul. `reduce` records one reduce dispatch per row.
pub const MatmulKernel = enum { reduce, batch, gemm };

// -- api --------------------------------------------------------------------

/// The kernel of one matmul over `rows` rows. Up to `row_matvec_max` rows, a Q8_0 matmul takes one
/// matvec per row, because the batch kernel reads the weights slower than that many matvecs.
pub fn matmulKernel(
    rows: u32,
    quant: WeightQuant,
    has_gemm: bool,
    row_matvec_max: u32,
) MatmulKernel {
    assert(rows >= 1);
    assert(rows <= attn_split.max_plan_rows);
    assert(row_matvec_max >= 1);
    assert(row_matvec_max < gemm_min_batch);
    if (quant == .q4_0) assert(!has_gemm);

    const choice: MatmulKernel = if (rows == 1)
        .reduce
    else if (quant == .q8_0 and rows <= row_matvec_max)
        .reduce
    else if (has_gemm and rows >= gemm_min_batch)
        .gemm
    else
        .batch;
    if (rows == 1) assert(choice == .reduce);
    if (choice == .reduce and rows > 1) assert(quant == .q8_0);
    if (choice == .gemm) assert(has_gemm);
    return choice;
}

// -- tests ------------------------------------------------------------------

test "matmulKernel: one row is reduce, a GEMM count is GEMM, Q4_0 is never per row, monotone" {
    // The enum order follows the row count: reduce, then batch, then GEMM.
    comptime assert(@intFromEnum(MatmulKernel.reduce) < @intFromEnum(MatmulKernel.batch));
    comptime assert(@intFromEnum(MatmulKernel.batch) < @intFromEnum(MatmulKernel.gemm));

    // Q4_0 holds no GEMM, so the pair (q4_0, has_gemm) is outside the domain.
    const cases = [_]struct { quant: WeightQuant, has_gemm: bool }{
        .{ .quant = .q8_0, .has_gemm = false },
        .{ .quant = .q8_0, .has_gemm = true },
        .{ .quant = .q4_0, .has_gemm = false },
    };
    for (cases) |c| {
        var t: u32 = 1;
        while (t < gemm_min_batch) : (t += 1) {
            var rows: u32 = 1;
            while (rows <= attn_split.max_plan_rows) : (rows += 1) {
                const got = matmulKernel(rows, c.quant, c.has_gemm, t);
                const per_row = c.quant == .q8_0 and rows <= t;
                const reduce = rows == 1 or per_row;
                try std.testing.expectEqual(reduce, got == .reduce);
                const gemm = !reduce and c.has_gemm and rows >= gemm_min_batch;
                try std.testing.expectEqual(gemm, got == .gemm);
                if (c.quant == .q4_0 and rows > 1) {
                    try std.testing.expectEqual(.batch, got);
                }

                // More rows never move the choice back toward the reduce kernel.
                if (rows > 1) {
                    const before = matmulKernel(rows - 1, c.quant, c.has_gemm, t);
                    try std.testing.expect(@intFromEnum(before) <= @intFromEnum(got));
                }

                // A higher threshold never moves the choice away from the reduce kernel.
                if (t > 1) {
                    const lower = matmulKernel(rows, c.quant, c.has_gemm, t - 1);
                    try std.testing.expect(@intFromEnum(got) <= @intFromEnum(lower));
                }
            }
        }
    }
}
