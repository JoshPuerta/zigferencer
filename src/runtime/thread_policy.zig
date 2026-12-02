//! The threading policy of one process: the pool size, the gates for the pool, and the thread flags
//! of a command. `forHost` gives the defaults, and `resolve` applies the flags to them.
//!
//! Policy. `Policy` holds the pool size, the FLOPs floor, and the spin budget. `Policy.parts` is
//! the one place that decides the fan-out of an op. The fork-join code in `parallel.zig` calls it.
//!
//! Resolve. A flag replaces one field of the host policy. `ResolvedPolicy` keeps the source of
//! each field for the log line. A placement that runs no CPU op gets one thread. `--threads N`,
//! `--min-parallel-flops F`, and `--spin-us N` are the flags.
//!
//! Defaults. One floor serves the matmuls, the attention, the Gated-DeltaNet heads, and `swiglu`. A
//! sweep of the floor measured 250 kFLOP best on a small model and on a 2 GB model. A dispatch on
//! the pool costs about half a microsecond at 8 participants, so an op of this size gains from a
//! split. A worker that sleeps adds a futex wake to the next dispatch, and a 50 us spin covers the
//! gap between the matmuls of one decode step. A longer spin keeps idle workers on the cores and
//! gives no gain, so `--spin-us` stops at one second. Decode saturates the memory bandwidth of a
//! dual-channel desktop between 4 and 8 threads, and prefill keeps gaining to 8. The default thread
//! count stops at 8 to keep sustained load off the rest of the cores. `--threads N` raises it.
//!
//! Log. The code logs under the scope `.parallel`, because `ZIGFERENCER_LOG` names that scope.

const std = @import("std");
const limits = @import("../core/limits.zig");
const host_cores = @import("../os/host_cores.zig");
const pool_mod = @import("pool.zig");
const Pool = pool_mod.Pool;

const log = std.log.scoped(.parallel);

// -- constants --------------------------------------------------------------

/// The default fan-out floor in FLOPs.
pub const default_min_parallel_flops: u64 = 250_000;

/// The default spin budget of a pool worker.
pub const default_spin_ns: u64 = 50_000;

/// The cap on `--spin-us`, one second.
pub const max_spin_us: u64 = 1_000_000;

/// The cap on the default thread count. `--threads N` raises it.
pub const max_default_threads: u32 = 8;

/// The cap on the logical CPUs or the core records that `hostCores` reads. A host with more logs
/// the cause.
const max_host_cpus: u32 = 512;

// -- types ------------------------------------------------------------------

/// The threading policy of one process: the pool size and the gates for the pool.
/// `forHost` gives the defaults, and the command flags replace single fields through `resolve`.
pub const Policy = struct {
    /// The pool size, the calling thread included. 1 (or 0) = single-threaded.
    n_threads: u32 = 1,
    /// An op with fewer FLOPs than this runs inline on the caller.
    min_parallel_flops: u64 = default_min_parallel_flops,
    /// The time a pool worker spins on the epoch word before it sleeps.
    spin_ns: u64 = default_spin_ns,

    /// The default policy of the host: `defaultThreads` of the physical cores, the default floor,
    /// and the default spin budget.
    pub fn forHost(io: std.Io) Policy {
        const policy: Policy = .{ .n_threads = defaultThreads(hostCores(io).physical) };
        std.debug.assert(policy.n_threads >= 1);
        std.debug.assert(policy.n_threads <= max_default_threads);
        return policy;
    }

    /// The participant count of one op on a pool of `threads` threads. 1 runs the op inline on
    /// the caller.
    pub fn parts(self: Policy, threads: u32, n_units: usize, flops: u64) u32 {
        std.debug.assert(threads >= 1);

        const result: u32 = if (threads <= 1 or n_units < 2 or flops < self.min_parallel_flops)
            1
        else
            @intCast(@min(threads, n_units));

        std.debug.assert(result >= 1);
        std.debug.assert(result <= threads);
        std.debug.assert(result <= @max(n_units, 1));
        return result;
    }
};

/// The physical core count of the host, and where it came from.
pub const HostCores = struct {
    physical: u32,
    /// True for the topology of the OS (sysfs on Linux, the processor records on Windows), false
    /// for the estimate of half the logical CPUs.
    from_os_topology: bool,
};

/// Where a field of a resolved policy came from.
pub const Source = enum { auto, flag, placement };

/// The thread flags of a command. A null field keeps the host default.
pub const Flags = struct {
    /// `--threads N`. Zero keeps the default.
    threads: ?u32 = null,
    /// `--min-parallel-flops F`.
    min_parallel_flops: ?u64 = null,
    /// `--spin-us N`, in microseconds, at most `max_spin_us`.
    spin_us: ?u64 = null,
};

/// A policy with the source of each field, for the log line of a command.
pub const ResolvedPolicy = struct {
    policy: Policy,
    threads_from: Source,
    flops_from: Source,
    spin_from: Source,
};

pub const PoolError = pool_mod.InitError || error{TooManyThreads};

/// The flag values that `resolve` refuses.
pub const ResolveError = error{ TooManyThreads, SpinTooLong };

// -- api --------------------------------------------------------------------

/// Start `pool` with the threads and the spin budget of `policy`.
/// A policy over `limits.max_threads` threads returns `error.TooManyThreads`.
pub fn initPool(pool: *Pool, io: std.Io, policy: Policy) PoolError!void {
    const n_threads = @max(policy.n_threads, 1);
    if (n_threads > limits.max_threads) return error.TooManyThreads;

    try pool.init(io, n_threads, policy.spin_ns);
    std.debug.assert(pool.threads() == n_threads);
}

/// The default thread count for `physical` cores.
pub fn defaultThreads(physical: u32) u32 {
    std.debug.assert(physical >= 1);

    const threads = @min(physical, max_default_threads);
    std.debug.assert(threads >= 1);
    return threads;
}

/// Apply the flags of a command to the host policy. A placement that runs no CPU op gets one
/// thread. A `--threads` value over `limits.max_threads` returns `error.TooManyThreads`.
/// A `--spin-us` value over `max_spin_us` returns `error.SpinTooLong`.
pub fn resolve(host: Policy, flags: Flags, runs_cpu_ops: bool) ResolveError!ResolvedPolicy {
    // Start from the host policy.
    std.debug.assert(host.n_threads >= 1);

    var out: ResolvedPolicy = .{
        .policy = host,
        .threads_from = .auto,
        .flops_from = .auto,
        .spin_from = .auto,
    };

    // Apply the flags.
    if (flags.threads) |t| {
        if (t > limits.max_threads) return error.TooManyThreads;
        if (t != 0) {
            out.policy.n_threads = t;
            out.threads_from = .flag;
        }
    }

    if (flags.min_parallel_flops) |f| {
        out.policy.min_parallel_flops = f;
        out.flops_from = .flag;
    }

    if (flags.spin_us) |us| {
        if (us > max_spin_us) return error.SpinTooLong;
        out.policy.spin_ns = us * std.time.ns_per_us;
        out.spin_from = .flag;
    }

    // Pin one thread when no CPU op runs.
    if (!runs_cpu_ops) {
        out.policy.n_threads = 1;
        out.threads_from = .placement;
    }

    // Check the result.
    std.debug.assert(out.policy.n_threads >= 1);
    std.debug.assert(out.policy.n_threads <= limits.max_threads);
    if (flags.spin_us != null) {
        std.debug.assert(out.policy.spin_ns <= max_spin_us * std.time.ns_per_us);
    }

    return out;
}

/// Log the resolved policy of a command, with the source of each field.
pub fn logResolved(r: ResolvedPolicy) void {
    log.info("threads {d} ({t}), floor {d} FLOPs ({t}), spin {d} ns ({t})", .{
        r.policy.n_threads,
        r.threads_from,
        r.policy.min_parallel_flops,
        r.flops_from,
        r.policy.spin_ns,
        r.spin_from,
    });
}

/// The physical cores of the host from the topology of the OS. Without a readable topology, half
/// the logical CPUs (SMT-2).
pub fn hostCores(io: std.Io) HostCores {
    if (host_cores.physicalCoreCount(io, max_host_cpus)) |physical| {
        std.debug.assert(physical >= 1);

        return .{ .physical = physical, .from_os_topology = true };
    }

    const logical: u32 = @intCast(@max(1, @min(std.Thread.getCpuCount() catch 1, max_host_cpus)));
    const physical: u32 = @max(1, logical / 2);
    std.debug.assert(1 <= physical);
    std.debug.assert(physical <= logical);
    return .{ .physical = physical, .from_os_topology = false };
}

// -- tests ------------------------------------------------------------------

test "forHost: min(physical cores, 8), the default floor and spin" {
    const cores = hostCores(std.testing.io);
    try std.testing.expect(cores.physical >= 1);
    const policy = Policy.forHost(std.testing.io);
    try std.testing.expectEqual(@min(cores.physical, max_default_threads), policy.n_threads);
    try std.testing.expectEqual(default_min_parallel_flops, policy.min_parallel_flops);
    try std.testing.expectEqual(default_spin_ns, policy.spin_ns);
    try std.testing.expectEqual(@as(u32, 1), defaultThreads(1));
    try std.testing.expectEqual(@as(u32, 8), defaultThreads(16));
}

test "Policy.parts: every branch of the fan-out decision" {
    const policy: Policy = .{ .n_threads = 8, .min_parallel_flops = 1000 };
    // One thread runs inline at any size.
    try std.testing.expectEqual(@as(u32, 1), policy.parts(1, 64, 1_000_000));
    // One unit, or none, runs inline.
    try std.testing.expectEqual(@as(u32, 1), policy.parts(8, 1, 1_000_000));
    try std.testing.expectEqual(@as(u32, 1), policy.parts(8, 0, 1_000_000));
    // Under the floor runs inline, and at the floor fans out.
    try std.testing.expectEqual(@as(u32, 1), policy.parts(8, 64, 999));
    try std.testing.expectEqual(@as(u32, 8), policy.parts(8, 64, 1000));
    // Fewer units than threads caps the participants at the units.
    try std.testing.expectEqual(@as(u32, 3), policy.parts(8, 3, 1_000_000));
    // More units than threads takes every thread.
    try std.testing.expectEqual(@as(u32, 8), policy.parts(8, 1000, 1_000_000));
    // Floor 0 fans out any op with two units.
    const forced: Policy = .{ .n_threads = 4, .min_parallel_flops = 0 };
    try std.testing.expectEqual(@as(u32, 2), forced.parts(4, 2, 0));
}

test "resolve: zero keeps auto, a flag replaces, the bound refuses, fused gets 1" {
    const host: Policy = .{ .n_threads = 8 };
    const auto = try resolve(host, .{ .threads = 0 }, true);
    try std.testing.expectEqual(@as(u32, 8), auto.policy.n_threads);
    try std.testing.expectEqual(Source.auto, auto.threads_from);
    const flagged = try resolve(host, .{ .threads = 3, .min_parallel_flops = 7 }, true);
    try std.testing.expectEqual(@as(u32, 3), flagged.policy.n_threads);
    try std.testing.expectEqual(@as(u64, 7), flagged.policy.min_parallel_flops);
    try std.testing.expectEqual(Source.flag, flagged.flops_from);
    try std.testing.expectEqual(Source.auto, flagged.spin_from);
    try std.testing.expectEqual(default_spin_ns, flagged.policy.spin_ns);
    const spun = try resolve(host, .{ .spin_us = 200 }, true);
    try std.testing.expectEqual(@as(u64, 200_000), spun.policy.spin_ns);
    try std.testing.expectEqual(Source.flag, spun.spin_from);
    const no_spin = try resolve(host, .{ .spin_us = 0 }, true);
    try std.testing.expectEqual(@as(u64, 0), no_spin.policy.spin_ns);
    try std.testing.expectEqual(
        max_spin_us * std.time.ns_per_us,
        (try resolve(host, .{ .spin_us = max_spin_us }, true)).policy.spin_ns,
    );
    try std.testing.expectError(
        error.SpinTooLong,
        resolve(host, .{ .spin_us = max_spin_us + 1 }, true),
    );
    try std.testing.expectEqual(
        limits.max_threads,
        (try resolve(host, .{ .threads = limits.max_threads }, true)).policy.n_threads,
    );
    try std.testing.expectError(
        error.TooManyThreads,
        resolve(host, .{ .threads = limits.max_threads + 1 }, true),
    );
    const fused = try resolve(host, .{ .threads = 6 }, false);
    try std.testing.expectEqual(@as(u32, 1), fused.policy.n_threads);
    try std.testing.expectEqual(Source.placement, fused.threads_from);
    logResolved(fused);
}
