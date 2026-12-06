//! Matmul benchmarks: the Q8_0 decode kernel and its CPU and GPU variants, the Q4_0 decode
//! kernel, and the batched (prefill) Q8_0 kernels. The matmul is the bandwidth-bound op that
//! decides decode speed, so every variant reports GFLOP/s next to its relative error against
//! `naive`, the scalar reference. `runQ80` owns the variant table and the eligibility report
//! that the decode matmul lines share.
//!
//! Cases. Three hidden-dim scales span the supported model families: 576 (SmolLM2), 2048
//! (Llama-3.2-1B and Qwen3.5-2B), and 4096 (Llama-3.1-8B and Qwen3.5-9B). Each scale covers a
//! square (attn_q), a wide-out rectangle (ffn_gate), a wide-in rectangle (ffn_down), and the
//! very wide lm_head. The four shapes show how a variant scales: a narrow shape underuses the
//! parallelism of the GPU, and a wide one lets it stretch. The kernel reads (in, out) and not
//! the source model, so each label states the shape alone.
//!
//! Skipped variants. A variant declines a case it cannot serve, such as an LDS-staged input
//! kernel at k past the LDS capacity. The bench buffers a `skip(<reason>)` line and goes on.
//!
//! Q4_0. Decode is bandwidth-bound, and Q4_0 reads about half the weight bytes of Q8_0. On the
//! large shapes the Q4_0 GFLOP/s therefore reaches about 2x the Q8_0 GFLOP/s. The simd and simd_pf
//! lines run on one thread, and their rel_err column holds the normwise error, as in the Q2_0
//! lines.
//!
//! Q2_0 GPU. `benchQ20Gpu` times the Q2_0 reduce kernel over the matrix shapes of a 5120-wide
//! model against the naive Q2_0 reference. It reads about 0.28 bytes per weight, so the large
//! shapes show the decode rate of a Q2_0 model. A build without a GPU runner prints no line.
//!
//! Batched. `benchBatchedMatmul` runs B input rows per dispatch, so the weight streams once for
//! B outputs. Compare its GFLOP/s against the decode `vk_q8_0_re` line to see the prefill
//! amortization. It is GPU-only. The CPU reference is the naive kernel looped over the B rows.
//!
//! CPU batched. `benchBatchCpu` times `simd_pf.linearF32Q80Batch` on one thread at B = 1, 8, and
//! 64 over four prefill shapes. The rel_err column holds the normwise error, `max |ref - got| /
//! max |ref|` against `naive` over all rows of the call, and the line passes at the declared
//! `requires.tolerance`. The max-relative error of `computeErrors` prints on a line below each
//! case, because one cancelling output decides it.
//!
//! Q2_0. `benchQ20` times the Q2_0 kernels of naive, simd, and simd_pf on one thread over the
//! matrix shapes of a 5120-wide model, then `simd_pf.linearF32Q20Batch` at B = 1, 8, and 64. A
//! random ternary dot can cancel, so the rel_err column holds the normwise error, as in the CPU
//! batched lines. A line below each case gives the weight bytes per second of each line, the
//! figure to hold against the DRAM bandwidth.

const std = @import("std");
const builtin = @import("builtin");
const build_options = @import("build_options");
const zigferencer = @import("zigferencer");
const Tensor = zigferencer.tensor.Tensor;
const op_requires = zigferencer.op_requires;
const ops_vulkan = zigferencer.ops_vulkan;

const bench_util = @import("bench_util.zig");
const Case = bench_util.Case;
const cpuLine = bench_util.cpuLine;
const gpuLine = bench_util.gpuLine;
const rawLine = bench_util.rawLine;
const skipLine = bench_util.skipLine;
const flush = bench_util.flush;
const hashOut = bench_util.hashOut;
const computeErrors = bench_util.computeErrors;
const Errors = bench_util.Errors;
const printSectionHeader = bench_util.printSectionHeader;
const pickIters = bench_util.pickIters;
const f32_flops_per_mac = bench_util.f32_flops_per_mac;

// -- types ------------------------------------------------------------------

/// Where the kernel lives: a function pointer with the `linearF32Q80` signature, or a
/// `*LinearQ80*` kernel struct on the heap-owned Runner. GPU branches use a `Q80Weight` built
/// once per case.
const Kernel = union(enum) {
    cpu: *const fn ([]const f32, Tensor, []f32) void,
    gpu_q8_0: if (build_options.use_vulkan) *ops_vulkan.LinearQ80 else void,
    gpu_q8_0_reduce: if (build_options.use_vulkan) *ops_vulkan.LinearReduce else void,
    gpu_q8_0_subgroup: if (build_options.use_vulkan) *ops_vulkan.LinearQ80Subgroup else void,
};

const Variant = struct {
    name: []const u8,
    desc: []const u8,
    requires: op_requires.OpRequires,
    kernel: Kernel,
};

const BenchResult = struct { ms: f64, gflops: f64, hash: u64 };

/// One CPU batched call: `linearF32Q80Batch` over `b` rows with a fixed output stride.
const BatchCpuCtx = struct {
    input: []const f32,
    w: Tensor,
    o: []f32,
    b: usize,
    out_stride: usize,

    pub fn run(self: @This()) !void {
        zigferencer.ops_simd_pf.linearF32Q80Batch(
            self.input,
            self.w,
            self.o,
            self.b,
            self.out_stride,
        );
    }
};

/// One CPU call of a quantized kernel over `b` rows, through its batch entry.
const QuantCtx = struct {
    kernel: *const fn ([]const f32, Tensor, []f32, usize, usize) void,
    input: []const f32,
    w: Tensor,
    o: []f32,
    b: usize,

    pub fn run(self: @This()) !void {
        const out_features: usize = @intCast(self.w.shape[1]);
        self.kernel(self.input, self.w, self.o, self.b, out_features);
    }
};

// -- api --------------------------------------------------------------------

/// Q8_0 decode matmul across three shape scales, every eligible variant per case. It borrows
/// the GPU kernels from `runner`.
pub fn runQ80(gpa: std.mem.Allocator, io: std.Io, runner: anytype) !void {
    // Build the variant table with the CPU variants.
    var variants_buf: [16]Variant = undefined;
    var n: usize = 0;
    variants_buf[n] = .{
        .name = "naive",
        .desc = "scalar f32 reference",
        .requires = zigferencer.ops.requires,
        .kernel = .{ .cpu = zigferencer.ops.linearF32Q80 },
    };
    n += 1;
    variants_buf[n] = .{
        .name = "simd",
        .desc = "@Vector(8), AVX2 + FMA or NEON",
        .requires = zigferencer.ops_simd.requires,
        .kernel = .{ .cpu = zigferencer.ops_simd.linearF32Q80 },
    };
    n += 1;
    variants_buf[n] = .{
        .name = "simd_pf",
        .desc = "register-blocked (MR=4) + prefetch",
        .requires = zigferencer.ops_simd_pf.requires,
        .kernel = .{ .cpu = zigferencer.ops_simd_pf.linearF32Q80 },
    };
    n += 1;

    // Add the GPU variants.
    if (comptime build_options.use_vulkan) {
        if (runner) |r| {
            variants_buf[n] = .{
                .name = "vk_q8_0",
                .desc = "GPU: 1 invocation per output",
                .requires = zigferencer.ops_vulkan.LinearQ80.requires,
                .kernel = .{ .gpu_q8_0 = &r.linear_q8_0 },
            };
            n += 1;
            variants_buf[n] = .{
                .name = "vk_q8_0_re",
                .desc = "GPU: workgroup-per-output LDS reduce",
                .requires = zigferencer.ops_vulkan.LinearReduce.requires(.q8_0),
                .kernel = .{ .gpu_q8_0_reduce = &r.linear_q8_0_reduce },
            };
            n += 1;
            variants_buf[n] = .{
                .name = "vk_q8_0_sg",
                .desc = "GPU: subgroup reduce, LDS-staged input",
                .requires = zigferencer.ops_vulkan.LinearQ80Subgroup.requires,
                .kernel = .{ .gpu_q8_0_subgroup = &r.linear_q8_0_subgroup },
            };
            n += 1;
        }
    }

    const variants = variants_buf[0..n];

    // Print the eligibility report and the table header.
    printEligibility(variants);
    printSectionHeader("linearF32Q80 (matmul)");

    // Walk the shape cases.
    const cases = [_]Case{
        .{ .label = "attn_q    576 -> 576", .in = 576, .out = 576 },
        .{ .label = "ffn_gate  576 -> 1536", .in = 576, .out = 1536 },
        .{ .label = "ffn_down  1536 -> 576", .in = 1536, .out = 576 },
        .{ .label = "lm_head   576 -> 49152", .in = 576, .out = 49152 },
        .{ .label = "attn_q    2048 -> 2048", .in = 2048, .out = 2048 },
        .{ .label = "ffn_gate  2048 -> 8192", .in = 2048, .out = 8192 },
        .{ .label = "ffn_down  8192 -> 2048", .in = 8192, .out = 2048 },
        .{ .label = "lm_head   2048 -> 128256", .in = 2048, .out = 128256 },
        .{ .label = "attn_q    4096 -> 4096", .in = 4096, .out = 4096 },
        .{ .label = "ffn_gate  4096 -> 14336", .in = 4096, .out = 14336 },
        .{ .label = "ffn_down  14336 -> 4096", .in = 14336, .out = 4096 },
        .{ .label = "lm_head   4096 -> 128256", .in = 4096, .out = 128256 },
    };

    for (cases) |c| {
        // Build the fixtures once per case: input, weight bytes, the Tensor wrapper for CPU
        // kernels, and the `Q80Weight` upload for GPU kernels.
        std.debug.assert(c.in % 32 == 0);

        const output_bytes = (c.in / 32) * 34;
        const total_w_bytes = c.out * output_bytes;

        const input = try gpa.alignedAlloc(f32, .of(f32), c.in);
        defer gpa.free(input);

        const w_bytes = try gpa.alignedAlloc(u8, .@"32", total_w_bytes);
        defer gpa.free(w_bytes);

        fillSyntheticInputAndWeight(input, w_bytes, c.in, c.out);

        const w_tensor: Tensor = .{
            .dtype = .q8_0,
            .n_dims = 2,
            .shape = .{ @intCast(c.in), @intCast(c.out), 0, 0 },
            .byte_stride = .{ @intCast(output_bytes), 0, 0, 0 },
            .data = w_bytes,
        };

        const GpuWeightOpt = if (build_options.use_vulkan)
            ?zigferencer.ops_vulkan.Q80Weight
        else
            void;

        var gpu_weight: GpuWeightOpt = if (comptime build_options.use_vulkan) null else {};
        defer if (comptime build_options.use_vulkan) {
            if (gpu_weight) |*w| {
                w.deinit();
            }
        };

        if (comptime build_options.use_vulkan) {
            if (runner != null) {
                gpu_weight = try ops_vulkan.Q80Weight.init(
                    &runner.?.ctx,
                    w_bytes,
                    c.in,
                    c.out,
                );
            }
        }

        // Time every eligible variant against the naive reference.
        std.debug.assert(std.mem.eql(u8, variants[0].name, "naive"));
        const ref_out = try gpa.alignedAlloc(f32, .of(f32), c.out);
        defer gpa.free(ref_out);

        for (variants, 0..) |v, i| {
            if (!isEligible(v)) continue;

            const is_naive = i == 0;
            const out = if (is_naive) ref_out else try gpa.alignedAlloc(f32, .of(f32), c.out);
            defer if (!is_naive) gpa.free(out);

            const r = runVariant(
                io,
                input,
                w_tensor,
                gpu_weight,
                v.kernel,
                out,
            ) catch |e| switch (e) {
                error.InFeaturesTooLargeForLdsKernel => {
                    skipLine(c.label, v.name, "skip(lds)");
                    continue;
                },
                else => return e,
            };
            const errs: Errors = if (is_naive)
                .{ .abs = 0.0, .rel = 0.0 }
            else
                computeErrors(ref_out, out);

            const ok = op_requires.toleranceSatisfied(
                v.requires.tolerance,
                errs.rel,
                r.hash == hashOut(ref_out),
            );
            const status: []const u8 = if (ok) "ok" else "FAIL";
            rawLine(c.label, v.name, r.ms, r.gflops, errs.rel, r.hash, status);
        }

        flush();
    }
}

/// Q4_0 decode matvec: the Q4_0 reduce kernel against the naive Q4_0 CPU reference, at shapes
/// of the Q8_0 section.
pub fn benchQ40(gpa: std.mem.Allocator, io: std.Io, runner: anytype) !void {
    printSectionHeader("linearF32Q40 (compare GFLOP/s vs the q8_0 section)");
    const cases = [_]Case{
        .{ .label = "ffn_down  1536 -> 576", .in = 1536, .out = 576 },
        .{ .label = "attn_q    4096 -> 4096", .in = 4096, .out = 4096 },
        .{ .label = "ffn_gate  4096 -> 14336", .in = 4096, .out = 14336 },
        .{ .label = "ffn_down  14336 -> 4096", .in = 14336, .out = 4096 },
        .{ .label = "lm_head   4096 -> 128256", .in = 4096, .out = 128256 },
    };

    for (cases) |c| {
        // Build the fixtures.
        std.debug.assert(c.in % 32 == 0);

        const output_bytes = (c.in / 32) * 18;
        const total_w_bytes = c.out * output_bytes;

        const input = try gpa.alignedAlloc(f32, .of(f32), c.in);
        defer gpa.free(input);

        const w_bytes = try gpa.alignedAlloc(u8, .@"32", total_w_bytes);
        defer gpa.free(w_bytes);

        fillSyntheticInputAndWeightQ4(input, w_bytes, c.in, c.out);

        const w_tensor: Tensor = .{
            .dtype = .q4_0,
            .n_dims = 2,
            .shape = .{ @intCast(c.in), @intCast(c.out), 0, 0 },
            .byte_stride = .{ @intCast(output_bytes), 0, 0, 0 },
            .data = w_bytes,
        };

        const ref_out = try gpa.alignedAlloc(f32, .of(f32), c.out);
        defer gpa.free(ref_out);

        const work: f64 = @floatFromInt(c.in * c.out * f32_flops_per_mac);
        const scale = c.in * c.out;

        // Time the CPU reference line, which every build runs.
        zigferencer.ops.linearF32Q40(input, w_tensor, ref_out);
        const ref_hash = hashOut(ref_out);
        const CpuQ4 = struct {
            input: []const f32,
            w: Tensor,
            out: []f32,

            pub fn run(self: @This()) !void {
                zigferencer.ops.linearF32Q40(self.input, self.w, self.out);
            }
        };
        try cpuLine(
            io,
            scale,
            c.label,
            "naive_q4",
            work,
            ref_hash,
            CpuQ4{ .input = input, .w = w_tensor, .out = ref_out },
        );

        // Time the vector lines on one thread against the naive output.
        const vec_out = try gpa.alignedAlloc(f32, .of(f32), c.out);
        defer gpa.free(vec_out);
        const vec_kernels = [_]*const fn ([]const f32, Tensor, []f32, usize, usize) void{
            zigferencer.ops_simd.linearF32Q40Batch,
            zigferencer.ops_simd_pf.linearF32Q40Batch,
        };
        const vec_names = [_][]const u8{ "simd_q4", "simd_pf_q4" };
        const vec_tol = zigferencer.ops_simd_pf.requires.tolerance;
        for (vec_kernels, vec_names) |kernel, name| {
            const ctx: QuantCtx = .{
                .kernel = kernel,
                .input = input,
                .w = w_tensor,
                .o = vec_out,
                .b = 1,
            };
            try ctx.run();
            const norm = bench_util.normwiseError(ref_out, vec_out);
            const t = try bench_util.timed(io, scale, ctx);
            const status = bench_util.opStatus(vec_tol, norm, false);
            rawLine(c.label, name, t.ms, bench_util.rate(t, work), norm, hashOut(vec_out), status);
        }

        // Time the GPU line.
        if (comptime build_options.use_vulkan) {
            if (runner) |r| {
                var gpu_weight = try ops_vulkan.Q80Weight.initQ40(
                    &r.ctx,
                    w_bytes,
                    c.in,
                    c.out,
                );
                defer gpu_weight.deinit();

                const gpu_out = try gpa.alignedAlloc(f32, .of(f32), c.out);
                defer gpa.free(gpu_out);

                const tol = zigferencer.ops_vulkan.LinearReduce.Quant.q4_0.tolerance;
                const GpuQ4 = struct {
                    r: *zigferencer.vulkan_runner.Runner,
                    w: *const zigferencer.ops_vulkan.Q80Weight,
                    input: []const f32,
                    out: []f32,

                    pub fn run(self: @This()) !void {
                        try self.r.linear_q4_0_reduce.dispatch(self.w, self.input, self.out);
                    }
                };
                try gpuLine(
                    io,
                    scale,
                    c.label,
                    "vk_q4_0_re",
                    work,
                    tol,
                    ref_out,
                    ref_hash,
                    gpu_out,
                    GpuQ4{ .r = r, .w = &gpu_weight, .input = input, .out = gpu_out },
                );
            }
        }

        flush();
    }
}

/// Q2_0 decode matvec: the Q2_0 reduce kernel against the naive Q2_0 CPU reference, GPU-only.
pub fn benchQ20Gpu(gpa: std.mem.Allocator, io: std.Io, runner: anytype) !void {
    if (comptime build_options.use_vulkan) {
        if (runner) |r| {
            try benchQ20GpuOn(gpa, io, r);
        }
    }
}

/// Batched (prefill) Q8_0 matmul: B input rows per dispatch, GPU-only.
pub fn benchBatchedMatmul(
    gpa: std.mem.Allocator,
    io: std.Io,
    runner: *zigferencer.vulkan_runner.Runner,
) !void {
    printSectionHeader("linearF32Q80 batched (prefill: B rows / dispatch)");
    const B: usize = 64;
    const cases = [_]Case{
        .{ .label = "ffn_gate  2048 -> 8192", .in = 2048, .out = 8192 },
        .{ .label = "attn_q    4096 -> 4096", .in = 4096, .out = 4096 },
        .{ .label = "ffn_down  14336 -> 4096", .in = 14336, .out = 4096 },
    };
    var batch = try zigferencer.ops_vulkan.LinearBatch.init(&runner.ctx, .q8_0);
    defer batch.deinit();

    var gemm = try zigferencer.ops_vulkan.LinearGemm.init(&runner.ctx, .q8_0);
    defer gemm.deinit();

    for (cases) |c| {
        // Build the fixtures.
        std.debug.assert(c.in % 32 == 0);

        const output_bytes = (c.in / 32) * 34;
        const input = try gpa.alignedAlloc(f32, .of(f32), B * c.in);
        defer gpa.free(input);

        const w_bytes = try gpa.alignedAlloc(u8, .@"32", c.out * output_bytes);
        defer gpa.free(w_bytes);

        // Fill the weight. The input rows get their own values below.
        fillSyntheticInputAndWeight(input[0..c.in], w_bytes, c.in, c.out);
        for (input, 0..) |*v, i| {
            v.* = @sin(@as(f32, @floatFromInt(i)) * 0.001);
        }

        const w_tensor: Tensor = .{
            .dtype = .q8_0,
            .n_dims = 2,
            .shape = .{ @intCast(c.in), @intCast(c.out), 0, 0 },
            .byte_stride = .{ @intCast(output_bytes), 0, 0, 0 },
            .data = w_bytes,
        };

        const ref_out = try gpa.alignedAlloc(f32, .of(f32), B * c.out);
        defer gpa.free(ref_out);

        // Compute the CPU reference over the B rows.
        for (0..B) |bi| {
            zigferencer.ops.linearF32Q80(
                input[bi * c.in ..][0..c.in],
                w_tensor,
                ref_out[bi * c.out ..][0..c.out],
            );
        }

        const ref_hash = hashOut(ref_out);
        const work: f64 = @floatFromInt(B * c.in * c.out * f32_flops_per_mac);
        const scale = B * c.in * c.out;
        // The batched matmul fuses multiply and add over the full K, so it drifts from the
        // unfused naive reference more than a decode kernel. The tolerance is 5e-3.
        const tol: op_requires.Tolerance = .{ .relative = 5e-3 };

        const gpu_out = try gpa.alignedAlloc(f32, .of(f32), B * c.out);
        defer gpa.free(gpu_out);

        // Time the batch kernel.
        const Batch = struct {
            k: *zigferencer.ops_vulkan.LinearBatch,
            input: []const f32,
            w: []const u8,
            b: usize,
            in: usize,
            out: usize,
            o: []f32,

            pub fn run(self: @This()) !void {
                try self.k.runOneShot(self.input, self.w, self.b, self.in, self.out, self.o);
            }
        };
        try gpuLine(
            io,
            scale,
            c.label,
            "vk_q8_batch",
            work,
            tol,
            ref_out,
            ref_hash,
            gpu_out,
            Batch{
                .k = &batch,
                .input = input,
                .w = w_bytes,
                .b = B,
                .in = c.in,
                .out = c.out,
                .o = gpu_out,
            },
        );

        // Time the gemm kernel.
        const Gemm = struct {
            k: *zigferencer.ops_vulkan.LinearGemm,
            input: []const f32,
            w: []const u8,
            b: usize,
            in: usize,
            out: usize,
            o: []f32,

            pub fn run(self: @This()) !void {
                try self.k.runOneShot(self.input, self.w, self.b, self.in, self.out, self.o);
            }
        };
        try gpuLine(
            io,
            scale,
            c.label,
            "vk_q8_gemm",
            work,
            tol,
            ref_out,
            ref_hash,
            gpu_out,
            Gemm{
                .k = &gemm,
                .input = input,
                .w = w_bytes,
                .b = B,
                .in = c.in,
                .out = c.out,
                .o = gpu_out,
            },
        );
        flush();
    }
}

/// CPU batched Q8_0 matmul: `simd_pf.linearF32Q80Batch` on one thread, B rows per call.
pub fn benchBatchCpu(gpa: std.mem.Allocator, io: std.Io) !void {
    printSectionHeader("linearF32Q80Batch simd_pf, 1 thread (B rows / call)");
    const batches = [_]usize{ 1, 8, 64 };
    const batch_names = [_][]const u8{ "1 row", "8 rows", "64 rows" };
    const tol = zigferencer.ops_simd_pf.requires.tolerance;
    const max_b = batches[batches.len - 1];
    const cases = [_]Case{
        .{ .label = "2048 -> 6144", .in = 2048, .out = 6144 },
        .{ .label = "6144 -> 2048", .in = 6144, .out = 2048 },
        .{ .label = "4096 -> 14336", .in = 4096, .out = 14336 },
        .{ .label = "14336 -> 4096", .in = 14336, .out = 4096 },
    };
    for (cases) |c| {
        std.debug.assert(c.in % 32 == 0);

        const output_bytes = (c.in / 32) * 34;
        const input = try gpa.alignedAlloc(f32, .of(f32), max_b * c.in);
        defer gpa.free(input);

        const w_bytes = try gpa.alignedAlloc(u8, .@"32", c.out * output_bytes);
        defer gpa.free(w_bytes);

        fillSyntheticInputAndWeight(input[0..c.in], w_bytes, c.in, c.out);
        for (input, 0..) |*v, i| {
            v.* = @sin(@as(f32, @floatFromInt(i)) * 0.001);
        }

        const w_tensor: Tensor = .{
            .dtype = .q8_0,
            .n_dims = 2,
            .shape = .{ @intCast(c.in), @intCast(c.out), 0, 0 },
            .byte_stride = .{ @intCast(output_bytes), 0, 0, 0 },
            .data = w_bytes,
        };

        // The naive reference runs once at B = 64. The smaller batches use its first rows.
        const ref_out = try gpa.alignedAlloc(f32, .of(f32), max_b * c.out);
        defer gpa.free(ref_out);

        for (0..max_b) |bi| {
            zigferencer.ops.linearF32Q80(
                input[bi * c.in ..][0..c.in],
                w_tensor,
                ref_out[bi * c.out ..][0..c.out],
            );
        }

        const out = try gpa.alignedAlloc(f32, .of(f32), max_b * c.out);
        defer gpa.free(out);

        var max_rel: [batches.len]f32 = undefined;
        for (batches, 0..) |b, bi| {
            const ctx: BatchCpuCtx = .{
                .input = input[0 .. b * c.in],
                .w = w_tensor,
                .o = out[0 .. b * c.out],
                .b = b,
                .out_stride = c.out,
            };
            try ctx.run();

            const errs = computeErrors(ref_out[0 .. b * c.out], out[0 .. b * c.out]);
            const norm = bench_util.normwiseError(ref_out[0 .. b * c.out], out[0 .. b * c.out]);
            max_rel[bi] = errs.rel;
            const hsh = hashOut(out[0 .. b * c.out]);
            const work: f64 = @floatFromInt(b * c.in * c.out * f32_flops_per_mac);
            const t = try bench_util.timed(io, b * c.in * c.out, ctx);
            bench_util.rawLine(
                c.label,
                batch_names[bi],
                t.ms,
                bench_util.rate(t, work),
                norm,
                hsh,
                bench_util.opStatus(tol, norm, false),
            );
        }
        flush();
        std.debug.print(
            "    max-rel (floor 1e-5): 1 row {e:.2}, 8 rows {e:.2}, 64 rows {e:.2}\n",
            .{ max_rel[0], max_rel[1], max_rel[2] },
        );
    }
}

/// Q2_0 matmul on one thread: the B = 1 kernels of naive, simd, and simd_pf, then the batch
/// kernel of simd_pf.
pub fn benchQ20(gpa: std.mem.Allocator, io: std.Io) !void {
    printSectionHeader("linearF32Q20, 1 thread (rel_err is normwise)");
    const cases = [_]Case{
        .{ .label = "5120 -> 17408", .in = 5120, .out = 17408 },
        .{ .label = "17408 -> 5120", .in = 17408, .out = 5120 },
        .{ .label = "5120 -> 10240", .in = 5120, .out = 10240 },
        .{ .label = "5120 -> 248320", .in = 5120, .out = 248320 },
    };
    const kernels = [_]*const fn ([]const f32, Tensor, []f32, usize, usize) void{
        zigferencer.ops.linearF32Q20Batch,
        zigferencer.ops_simd.linearF32Q20Batch,
        zigferencer.ops_simd_pf.linearF32Q20Batch,
    };
    const names = [_][]const u8{ "naive", "simd", "simd_pf" };
    for (cases) |c| {
        var gbps: [kernels.len]f64 = undefined;
        try q20Lines(gpa, io, c, &kernels, &names, &.{1}, &gbps);
        std.debug.print(
            "    weight GB/s: naive {d:.2}, simd {d:.2}, simd_pf {d:.2}\n",
            .{ gbps[0], gbps[1], gbps[2] },
        );
    }

    printSectionHeader("linearF32Q20Batch simd_pf, 1 thread (B rows / call)");
    const pf = [_]*const fn ([]const f32, Tensor, []f32, usize, usize) void{
        zigferencer.ops_simd_pf.linearF32Q20Batch,
    };
    const batch_case: Case = .{ .label = "5120 -> 17408", .in = 5120, .out = 17408 };
    var gbps: [3]f64 = undefined;
    try q20Lines(gpa, io, batch_case, &pf, &.{"simd_pf"}, &.{ 1, 8, 64 }, &gbps);
    std.debug.print(
        "    weight GB/s: 1 row {d:.2}, 8 rows {d:.2}, 64 rows {d:.2}\n",
        .{ gbps[0], gbps[1], gbps[2] },
    );
}

// -- helpers ----------------------------------------------------------------

/// Time each kernel at each batch size on one Q2_0 case, against the naive output of the same
/// rows. Write the weight GB/s of each line into `gbps`, kernels first, then batch sizes.
fn q20Lines(
    gpa: std.mem.Allocator,
    io: std.Io,
    c: Case,
    kernels: []const *const fn ([]const f32, Tensor, []f32, usize, usize) void,
    names: []const []const u8,
    batches: []const usize,
    gbps: []f64,
) !void {
    std.debug.assert(c.in % 64 == 0);
    std.debug.assert(kernels.len == names.len);
    std.debug.assert(gbps.len == kernels.len * batches.len);

    const max_b = std.mem.max(usize, batches);
    const output_bytes = (c.in / 64) * 18;
    const w_bytes_total = c.out * output_bytes;

    const input = try gpa.alignedAlloc(f32, .of(f32), max_b * c.in);
    defer gpa.free(input);

    const w_bytes = try gpa.alignedAlloc(u8, .@"32", w_bytes_total);
    defer gpa.free(w_bytes);

    fillSyntheticInputAndWeightQ20(input, w_bytes, c.in, c.out);
    const w_tensor: Tensor = .{
        .dtype = .q2_0,
        .n_dims = 2,
        .shape = .{ @intCast(c.in), @intCast(c.out), 0, 0 },
        .byte_stride = .{ @intCast(output_bytes), 0, 0, 0 },
        .data = w_bytes,
    };

    // The naive reference runs once at the largest batch. The smaller batches use its first rows.
    const ref_out = try gpa.alignedAlloc(f32, .of(f32), max_b * c.out);
    defer gpa.free(ref_out);
    zigferencer.ops.linearF32Q20Batch(input, w_tensor, ref_out, max_b, c.out);

    const out = try gpa.alignedAlloc(f32, .of(f32), max_b * c.out);
    defer gpa.free(out);

    const tol = zigferencer.ops_simd_pf.requires.tolerance;
    for (kernels, names, 0..) |kernel, name, ki| {
        for (batches, 0..) |b, bi| {
            const ctx: QuantCtx = .{
                .kernel = kernel,
                .input = input[0 .. b * c.in],
                .w = w_tensor,
                .o = out[0 .. b * c.out],
                .b = b,
            };
            try ctx.run();

            const norm = bench_util.normwiseError(ref_out[0 .. b * c.out], out[0 .. b * c.out]);
            const work: f64 = @floatFromInt(b * c.in * c.out * f32_flops_per_mac);
            const t = try bench_util.timed(io, b * c.in * c.out, ctx);
            const variant = if (batches.len == 1) name else switch (b) {
                1 => "1 row",
                8 => "8 rows",
                64 => "64 rows",
                else => name,
            };
            rawLine(
                c.label,
                variant,
                t.ms,
                bench_util.rate(t, work),
                norm,
                hashOut(out[0 .. b * c.out]),
                bench_util.opStatus(tol, norm, false),
            );
            gbps[ki * batches.len + bi] = @as(f64, @floatFromInt(w_bytes_total)) / (t.ms * 1e6);
        }
    }
    flush();
}

/// The lines of `benchQ20Gpu` on the device of `r`.
fn benchQ20GpuOn(gpa: std.mem.Allocator, io: std.Io, r: *zigferencer.vulkan_runner.Runner) !void {
    printSectionHeader("linearF32Q20 on the GPU (compare GFLOP/s vs the q4_0 section)");
    const cases = [_]Case{
        .{ .label = "5120 -> 17408", .in = 5120, .out = 17408 },
        .{ .label = "17408 -> 5120", .in = 17408, .out = 5120 },
        .{ .label = "5120 -> 10240", .in = 5120, .out = 10240 },
        .{ .label = "5120 -> 248320", .in = 5120, .out = 248320 },
    };

    var kernel = try ops_vulkan.LinearReduce.init(&r.ctx, .q2_0);
    defer kernel.deinit();

    for (cases) |c| {
        // Build the fixtures.
        std.debug.assert(c.in % 64 == 0);
        const output_bytes = (c.in / 64) * 18;

        const input = try gpa.alignedAlloc(f32, .of(f32), c.in);
        defer gpa.free(input);

        const w_bytes = try gpa.alignedAlloc(u8, .@"32", c.out * output_bytes);
        defer gpa.free(w_bytes);

        fillSyntheticInputAndWeightQ20(input, w_bytes, c.in, c.out);
        const w_tensor: Tensor = .{
            .dtype = .q2_0,
            .n_dims = 2,
            .shape = .{ @intCast(c.in), @intCast(c.out), 0, 0 },
            .byte_stride = .{ @intCast(output_bytes), 0, 0, 0 },
            .data = w_bytes,
        };

        const ref_out = try gpa.alignedAlloc(f32, .of(f32), c.out);
        defer gpa.free(ref_out);

        zigferencer.ops.linearF32Q20(input, w_tensor, ref_out);
        const ref_hash = hashOut(ref_out);

        // Time the GPU line.
        var gpu_weight = try ops_vulkan.Q80Weight.initQ20(&r.ctx, w_bytes, c.in, c.out);
        defer gpu_weight.deinit();

        const gpu_out = try gpa.alignedAlloc(f32, .of(f32), c.out);
        defer gpa.free(gpu_out);

        const GpuQ2 = struct {
            k: *ops_vulkan.LinearReduce,
            w: *const ops_vulkan.Q80Weight,
            input: []const f32,
            out: []f32,

            pub fn run(self: @This()) !void {
                try self.k.dispatch(self.w, self.input, self.out);
            }
        };
        try gpuLine(
            io,
            c.in * c.out,
            c.label,
            "vk_q2_0_re",
            @floatFromInt(c.in * c.out * f32_flops_per_mac),
            ops_vulkan.LinearReduce.Quant.q2_0.tolerance,
            ref_out,
            ref_hash,
            gpu_out,
            GpuQ2{ .k = &kernel, .w = &gpu_weight, .input = input, .out = gpu_out },
        );

        flush();
    }
}

fn isEligible(v: Variant) bool {
    if (!op_requires.isMetBy(v.requires, builtin.cpu)) return false;
    if (build_options.use_vulkan) {
        return op_requires.runtimeMatches(
            v.requires,
            .vulkan,
        ) or op_requires.runtimeMatches(v.requires, .cpu);
    } else {
        return op_requires.runtimeMatches(v.requires, .cpu);
    }
}

fn printEligibility(variants: []const Variant) void {
    std.debug.print(
        "\nlinearF32Q80 variants for this build target ([+] eligible, [-] not):\n",
        .{},
    );
    for (variants) |v| {
        const mark: []const u8 = if (isEligible(v)) "+" else "-";
        std.debug.print(
            "  [{s}] {s:<11} {s:<7} {s}\n",
            .{ mark, v.name, @tagName(v.requires.runtime), v.desc },
        );
    }
}

/// Warm up `kernel`, then time `pickIters` runs against the fixtures of the case. Returns the
/// ms per call, the GFLOP/s, and the output hash.
fn runVariant(
    io: std.Io,
    input: []const f32,
    w_tensor: Tensor,
    gpu_weight: anytype, // ?Q80Weight under vulkan, void otherwise
    kernel: Kernel,
    out: []f32,
) !BenchResult {
    const in_features = input.len;
    const out_features = out.len;

    try callKernel(kernel, input, w_tensor, gpu_weight, out); // warm-up

    const iters: usize = pickIters(in_features * out_features);
    const t_start = std.Io.Clock.Timestamp.now(io, .awake);
    for (0..iters) |_| {
        try callKernel(kernel, input, w_tensor, gpu_weight, out);
    }

    const t_end = std.Io.Clock.Timestamp.now(io, .awake);

    const elapsed_ns_i96 = t_start.durationTo(t_end).raw.toNanoseconds();
    const elapsed_ns: f64 = @floatFromInt(@as(i64, @intCast(elapsed_ns_i96)));
    const per_call_ms = elapsed_ns / @as(f64, @floatFromInt(iters)) / 1e6;
    const flops_per_call: f64 = @floatFromInt(
        in_features * out_features * f32_flops_per_mac,
    );
    const gflops = (flops_per_call * @as(f64, @floatFromInt(iters))) / elapsed_ns;

    return .{ .ms = per_call_ms, .gflops = gflops, .hash = hashOut(out) };
}

fn callKernel(
    kernel: Kernel,
    input: []const f32,
    w_tensor: Tensor,
    gpu_weight: anytype,
    out: []f32,
) !void {
    switch (kernel) {
        .cpu => |fn_ptr| fn_ptr(input, w_tensor, out),
        .gpu_q8_0 => |kp| {
            if (comptime !build_options.use_vulkan) unreachable;
            try kp.dispatch(&gpu_weight.?, input, out);
        },
        .gpu_q8_0_reduce => |kp| {
            if (comptime !build_options.use_vulkan) unreachable;
            try kp.dispatch(&gpu_weight.?, input, out);
        },
        .gpu_q8_0_subgroup => |kp| {
            if (comptime !build_options.use_vulkan) unreachable;
            try kp.dispatch(&gpu_weight.?, input, out);
        },
    }
}

/// Fill `input` with a sine and `w_bytes` with q8_0 blocks: scale 1.0 and a period-13 pattern.
fn fillSyntheticInputAndWeight(
    input: []f32,
    w_bytes: []u8,
    in_features: usize,
    out_features: usize,
) void {
    for (input, 0..) |*x, i| {
        x.* = @sin(@as(f32, @floatFromInt(i)));
    }

    const output_bytes = (in_features / 32) * 34;
    for (0..out_features) |j| {
        const off = j * output_bytes;
        for (0..in_features / 32) |blk| {
            const blk_off = off + blk * 34;
            std.mem.writeInt(u16, w_bytes[blk_off..][0..2], 0x3c00, .little);
            for (0..32) |i| {
                const v_i32: i32 = @as(i32, @intCast((j + blk * 32 + i) % 13)) - 6;
                const v: i8 = @intCast(v_i32);
                w_bytes[blk_off + 2 + i] = @bitCast(v);
            }
        }
    }
}

/// Fill `input` with a sine and `w_bytes` with Q2_0 blocks: a scale that changes sign from block
/// to block, and code bytes that step by 37, so that every code occurs.
fn fillSyntheticInputAndWeightQ20(
    input: []f32,
    w_bytes: []u8,
    in_features: usize,
    out_features: usize,
) void {
    for (input, 0..) |*x, i| {
        x.* = @sin(@as(f32, @floatFromInt(i)));
    }

    const n_blocks = out_features * (in_features / 64);
    std.debug.assert(w_bytes.len == n_blocks * 18);
    for (0..n_blocks) |blk| {
        const blk_off = blk * 18;
        // The f16 values 0.03125 and -0.03125.
        const scale_bits: u16 = if (blk % 2 == 0) 0x2800 else 0xa800;
        std.mem.writeInt(u16, w_bytes[blk_off..][0..2], scale_bits, .little);
        for (0..16) |i| {
            w_bytes[blk_off + 2 + i] = @intCast((blk * 16 + i) * 37 % 256);
        }
    }
}

/// Fill `input` with a sine and `w_bytes` with q4_0 blocks: scale 1.0 and a period-16 pattern.
fn fillSyntheticInputAndWeightQ4(
    input: []f32,
    w_bytes: []u8,
    in_features: usize,
    out_features: usize,
) void {
    for (input, 0..) |*x, i| {
        x.* = @sin(@as(f32, @floatFromInt(i)));
    }

    const output_bytes = (in_features / 32) * 18;
    for (0..out_features) |j| {
        const off = j * output_bytes;
        for (0..in_features / 32) |blk| {
            const blk_off = off + blk * 18;
            std.mem.writeInt(u16, w_bytes[blk_off..][0..2], 0x3c00, .little); // fp16 1.0
            for (0..16) |i| {
                // Pack two 4-bit nibbles per byte, each in [0, 15].
                const lo: u8 = @intCast((j + blk * 16 + i) % 16);
                const hi: u8 = @intCast((j + blk * 16 + i + 7) % 16);
                w_bytes[blk_off + 2 + i] = lo | (hi << 4);
            }
        }
    }
}
