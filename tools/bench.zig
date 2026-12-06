//! Op micro-benchmarks. `zig build bench` builds them at `-O ReleaseFast` with the CPU kernels,
//! and `zig build bench -Druntime=vulkan` adds the GPU kernels. One table makes a speed
//! regression visible next to a correctness regression, because every line carries an output hash
//! and a time. Each GPU variant also carries a relative error and a pass/fail mark against its
//! CPU reference.
//!
//! Layout. `main` owns the lifetime of the GPU runner and drives the section files. `bench_util`
//! holds the shared timing and printing helpers. The per-family sections live in `bench_matmul`,
//! `bench_layer`, `bench_gdn`, `bench_parallel`, and `bench_transfer`.
//!
//! GPU runner. One runner gives every GPU variant the same Context and the same persistent
//! buffers inside each kernel. A Vulkan init failure prints a banner and leaves every CPU line to
//! run. Each section skips its own GPU lines when no runner is present.
//!
//! Order. The crossing latency section runs before the staged-copy sweep, because the sweep
//! returns early when its 512 MiB pair does not fit.
//!
//! Attention grid alone. `zig build bench -- attn-grid` runs the attention kernel set grid alone,
//! so a kernel experiment skips the full table.
//!
//! CPU batch alone. `zig build bench -- matmul-batch-cpu` runs the CPU batched Q8_0 matmul lines
//! alone.
//!
//! Q2_0 alone. `zig build bench -- matmul-q20-cpu` runs the CPU Q2_0 matmul lines alone.
//!
//! Q4_0 alone. `zig build bench -- matmul-q40` runs the Q4_0 matmul lines alone.
//!
//! Roofs alone. `zig build bench -- peak` runs the compute and cache roofs of `bench_peak` and then
//! the DRAM bandwidth table, before the GPU runner starts.

const std = @import("std");
const builtin = @import("builtin");
const build_options = @import("build_options");
const zigferencer = @import("zigferencer");

const bench_util = @import("bench_util.zig");
const matmul = @import("bench_matmul.zig");
const layer = @import("bench_layer.zig");
const gdn = @import("bench_gdn.zig");
const par = @import("bench_parallel.zig");
const transfer = @import("bench_transfer.zig");
const peak = @import("bench_peak.zig");

// -- api --------------------------------------------------------------------

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(init.arena.allocator());

    // Turn color on for a terminal alone, so a piped diff stays free of ANSI escapes.
    bench_util.setColor(std.Io.File.stderr().isTty(io) catch false);

    // Print the banner.
    std.debug.print("zigferencer bench\n", .{});
    std.debug.print(
        "build target: {s} ({s})\n",
        .{ @tagName(builtin.cpu.arch), builtin.cpu.model.name },
    );

    // Run the CPU batched matmul lines alone when asked, before the GPU runner starts.
    if (args.len >= 2 and std.mem.eql(u8, args[1], "matmul-batch-cpu")) {
        try matmul.benchBatchCpu(gpa, io);
        return;
    }

    // Run the Q2_0 matmul lines alone when asked, before the GPU runner starts.
    if (args.len >= 2 and std.mem.eql(u8, args[1], "matmul-q20-cpu")) {
        try matmul.benchQ20(gpa, io);
        return;
    }

    // Run the roofs alone when asked, before the GPU runner starts.
    if (args.len >= 2 and std.mem.eql(u8, args[1], "peak")) {
        try peak.benchPeak(gpa, io);
        try par.benchBandwidth(gpa, io);
        return;
    }

    // Start the GPU runner.
    const RunnerOpt = if (build_options.use_vulkan)
        ?*zigferencer.vulkan_runner.Runner
    else
        void;

    const runner: RunnerOpt = if (comptime build_options.use_vulkan)
        zigferencer.vulkan_runner.Runner.init(gpa) catch |e| brk: {
            std.debug.print("vulkan: skipped ({t})\n\n", .{e});
            break :brk null;
        }
    else {};

    defer if (comptime build_options.use_vulkan) {
        if (runner) |r| {
            r.deinit();
        }
    };

    // Run the Q4_0 matmul lines alone when asked.
    if (args.len >= 2 and std.mem.eql(u8, args[1], "matmul-q40")) {
        try matmul.benchQ40(gpa, io, runner);
        return;
    }

    // Run the attention kernel set grid alone when asked.
    if (comptime build_options.use_vulkan) {
        if (runner) |r| {
            if (args.len >= 2 and std.mem.eql(u8, args[1], "attn-grid")) {
                try layer.benchAttnGrid(gpa, io, r);
                return;
            }
        }
    }

    // Run the CPU sections, which every build includes.
    try matmul.runQ80(gpa, io, runner);
    try matmul.benchQ40(gpa, io, runner);
    try matmul.benchQ20(gpa, io);
    try matmul.benchQ20Gpu(gpa, io, runner);
    try layer.benchElementwise(gpa, io, runner);
    try gdn.benchGdn(gpa, io, runner);
    try gdn.benchGdnChunked(gpa, io, runner);
    try par.benchFanoutCost(gpa, io);
    try par.benchDispatchCost(io);
    try par.benchBandwidth(gpa, io);

    // Run the GPU-only sections.
    if (comptime build_options.use_vulkan) {
        if (runner) |r| {
            try layer.benchSigmoidGate(gpa, io, r);
            try matmul.benchBatchedMatmul(gpa, io, r);
            try transfer.benchCrossingLatency(io, r);
            try transfer.benchStagedCopy(io, r);
        }
    }
}
