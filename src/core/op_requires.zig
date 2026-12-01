//! What a single op-backend variant needs from the target. Each `ops/<variant>.zig` exposes
//! `pub const requires: OpRequires = ...;`.
//!
//! Target check. `isMetByHost` scores a variant against the SIMD features of the build target,
//! so `info` reports what this binary can run. No SIMD probing runs in the hot path.
//!
//! Build mirror. The build does not read this value. `simdBackendSupportedBy` in `build.zig`
//! mirrors what the two SIMD variants declare, and it rejects a bad target and backend pair at
//! build time rather than as a runtime SIGILL. The mirror and the declaration must agree, and a
//! change to one needs the same change to the other.
//!
//! Two architectures. A variant that runs on two architectures states the second one in
//! `alternative`. A CPU that meets the main need or the alternative meets the requirement.

const std = @import("std");
const builtin = @import("builtin");
const hwinfo = @import("utils/hwinfo.zig");

// -- constants --------------------------------------------------------------

/// Every selectable `-Dops-backend` value, in display order. The run command legend and the
/// support matrix of `info` read this list. `build.zig` resolves the same names.
pub const ops_backend_names = [_][]const u8{ "naive", "simd", "simd_pf", "vulkan_fused" };

// -- types ------------------------------------------------------------------

/// Target CPU architecture family (`.any` = runs anywhere). Only the
/// families a variant declares exist. Add a value when a variant needs it.
pub const Arch = enum {
    any,
    x86_64,
    aarch64,
};

/// Dispatch path the variant runs on. Orthogonal to `Arch`: a Vulkan variant does not care which
/// CPU arch the host has, but the binary must build with `-Druntime=vulkan`.
pub const Runtime = enum {
    cpu,
    vulkan,
};

/// Strongest SIMD instruction set the variant needs. Only the levels a
/// variant declares exist. Add a level when a variant needs it.
pub const SimdLevel = enum {
    none,
    avx2,
    /// Advanced SIMD. ARMv8-A makes it mandatory, but a target can remove the `neon` feature.
    neon,
};

/// One architecture that runs a variant, with the SIMD level and the FMA it needs there.
pub const ArchNeed = struct {
    arch: Arch,
    min_simd: SimdLevel = .none,
    needs_fma: bool = false,
};

/// The numeric bound a variant promises to honor against the `naive` scalar reference.
/// The bench and test gate consults it. A variant that claims `.bit_exact` and then drifts
/// fails the gate, so a loose claim is fine and a false claim is not.
pub const Tolerance = union(enum) {
    /// The f32 output bytes match `naive` exactly. Needs scalar reduction order and no FMA.
    bit_exact,
    /// Maximum per-element relative error. Fits variants that reorder reductions or use FMA.
    relative: f32,
};

pub const OpRequires = struct {
    /// Target CPU architecture. `.any` means "works on every arch".
    arch: Arch = .x86_64,
    /// Dispatch path. `.vulkan` is eligible only when the binary builds with `-Druntime=vulkan`.
    runtime: Runtime = .cpu,
    /// Minimum SIMD level. `.none` means scalar-OK.
    min_simd: SimdLevel = .none,
    /// True when the variant uses FMA (x86) or fused multiply-add (ARM).
    needs_fma: bool = false,
    /// A second architecture that also runs the variant, with its own SIMD level and FMA need.
    alternative: ?ArchNeed = null,
    /// Tolerance against `naive`. The default of 1e-3 relative error admits SIMD reordering and
    /// FMA, and it rejects sign swaps, output mis-indexing, and scale decode bugs.
    tolerance: Tolerance = .{ .relative = 1e-3 },
};

// -- api --------------------------------------------------------------------

/// Check an observed max relative error and a hash-match bit against the declared tolerance.
/// Returns true only when the variant honors it. The bench prints both numbers either way,
/// so a hash-equal variant under a `.relative` claim reads as "tighter than promised."
pub fn toleranceSatisfied(tol: Tolerance, max_rel_err: f32, hash_match: bool) bool {
    return switch (tol) {
        .bit_exact => hash_match,
        .relative => |eps| max_rel_err <= eps,
    };
}

/// True when this variant's `runtime` matches the binary's selected host runtime. `info` combines
/// it with `isMetBy` and `isMetByHost`, which score only arch, SIMD, and FMA.
pub fn runtimeMatches(req: OpRequires, host: Runtime) bool {
    return req.runtime == host;
}

/// Build-time eligibility check using a resolved `std.Target.Cpu`.
/// `tools/bench_matmul.zig` calls this to filter its lines, and `build.zig` keeps its own mirror.
pub fn isMetBy(req: OpRequires, cpu: std.Target.Cpu) bool {
    return archNeedMetBy(needFor(req, cpu.arch), cpu);
}

/// Whether `card` meets the needs of a variant. The SIMD features of a card are those of the
/// build target, so `info` shows which variants this binary can run.
pub fn isMetByHost(req: OpRequires, card: hwinfo.HwCard) bool {
    const need = if (std.meta.stringToEnum(std.Target.Cpu.Arch, card.arch)) |arch|
        needFor(req, arch)
    else
        mainNeed(req);
    return archNeedMetByHost(need, card);
}

/// The need that applies on `arch`: the alternative when its arch is `arch`, else the main need.
/// `isMetBy`, `isMetByHost`, and `info` read this one rule.
pub fn needFor(req: OpRequires, arch: std.Target.Cpu.Arch) ArchNeed {
    const alternative = req.alternative orelse return mainNeed(req);
    std.debug.assert(alternative.arch != req.arch);
    std.debug.assert(alternative.arch != .any);
    if (archIs(alternative.arch, arch)) return alternative;
    return mainNeed(req);
}

// -- helpers ----------------------------------------------------------------

fn mainNeed(req: OpRequires) ArchNeed {
    return .{ .arch = req.arch, .min_simd = req.min_simd, .needs_fma = req.needs_fma };
}

fn archIs(need_arch: Arch, arch: std.Target.Cpu.Arch) bool {
    return switch (need_arch) {
        .any => true,
        .x86_64 => arch == .x86_64,
        .aarch64 => arch == .aarch64,
    };
}

fn archNeedMetBy(need: ArchNeed, cpu: std.Target.Cpu) bool {
    if (!archIs(need.arch, cpu.arch)) return false;
    if (!simdLevelMetBy(need.min_simd, cpu)) return false;
    if (need.needs_fma and !fmaAvailableBy(cpu)) return false;

    return true;
}

fn archNeedMetByHost(need: ArchNeed, card: hwinfo.HwCard) bool {
    const arch_ok = switch (need.arch) {
        .any => true,
        .x86_64 => std.mem.eql(u8, card.arch, "x86_64"),
        .aarch64 => std.mem.eql(u8, card.arch, "aarch64"),
    };

    if (!arch_ok) return false;
    if (!simdLevelMetByHost(need.min_simd, card.simd)) return false;
    if (need.needs_fma and !fmaAvailableByHost(card)) return false;

    return true;
}

fn simdLevelMetBy(min: SimdLevel, cpu: std.Target.Cpu) bool {
    return switch (min) {
        .none => true,
        .avx2 => (cpu.arch == .x86_64 or cpu.arch == .x86) and
            std.Target.x86.featureSetHas(cpu.features, .avx2),
        .neon => cpu.arch == .aarch64 and std.Target.aarch64.featureSetHas(cpu.features, .neon),
    };
}

/// AArch64 has no FMA feature of its own, because the vector `fmla` belongs to Advanced SIMD.
fn fmaAvailableBy(cpu: std.Target.Cpu) bool {
    return switch (cpu.arch) {
        .x86_64, .x86 => std.Target.x86.featureSetHas(cpu.features, .fma),
        .aarch64 => std.Target.aarch64.featureSetHas(cpu.features, .neon),
        else => false,
    };
}

fn simdLevelMetByHost(min: SimdLevel, s: hwinfo.SimdFeatures) bool {
    return switch (min) {
        .none => true,
        .avx2 => s.avx2,
        .neon => s.neon,
    };
}

/// The card has no FMA flag for AArch64, because the vector `fmla` belongs to Advanced SIMD.
fn fmaAvailableByHost(card: hwinfo.HwCard) bool {
    if (std.mem.eql(u8, card.arch, "aarch64")) return card.simd.neon;
    return card.simd.fma;
}

// -- tests ------------------------------------------------------------------

test "default OpRequires (any arch, no SIMD) is met by anything" {
    const req: OpRequires = .{ .arch = .any };
    try std.testing.expect(isMetBy(req, builtin.cpu));
}

test "avx2 requirement is filtered by arch" {
    const req: OpRequires = .{ .arch = .x86_64, .min_simd = .avx2, .needs_fma = true };
    // The test cannot assume the host has AVX2, so it checks the arch axis alone.
    const host_arch_ok = builtin.cpu.arch == .x86_64;
    if (!host_arch_ok) {
        try std.testing.expect(!isMetBy(req, builtin.cpu));
    }
}

test "a two-architecture requirement accepts each architecture and refuses a lesser CPU" {
    const x86_only: OpRequires = .{ .arch = .x86_64, .min_simd = .avx2, .needs_fma = true };
    const aarch64_only: OpRequires = .{ .arch = .aarch64, .min_simd = .neon, .needs_fma = true };
    const both: OpRequires = .{
        .arch = .x86_64,
        .min_simd = .avx2,
        .needs_fma = true,
        .alternative = .{ .arch = .aarch64, .min_simd = .neon, .needs_fma = true },
    };

    const avx2_fma = std.Target.x86.cpu.x86_64_v3.toCpu(.x86_64);
    const x86_baseline = std.Target.x86.cpu.x86_64.toCpu(.x86_64);
    const neon = std.Target.aarch64.cpu.generic.toCpu(.aarch64);
    var no_neon = neon;
    no_neon.features.removeFeature(@intFromEnum(std.Target.aarch64.Feature.neon));

    try std.testing.expect(isMetBy(both, avx2_fma));
    try std.testing.expect(isMetBy(both, neon));
    try std.testing.expect(!isMetBy(both, x86_baseline));
    try std.testing.expect(!isMetBy(both, no_neon));

    try std.testing.expect(isMetBy(x86_only, avx2_fma));
    try std.testing.expect(!isMetBy(x86_only, neon));
    try std.testing.expect(isMetBy(aarch64_only, neon));
    try std.testing.expect(!isMetBy(aarch64_only, avx2_fma));
}

test "needFor picks the alternative on its arch and the main need elsewhere" {
    const both: OpRequires = .{
        .arch = .x86_64,
        .min_simd = .avx2,
        .needs_fma = true,
        .alternative = .{ .arch = .aarch64, .min_simd = .neon, .needs_fma = true },
    };
    try std.testing.expectEqual(mainNeed(both), needFor(both, .x86_64));
    try std.testing.expectEqual(both.alternative.?, needFor(both, .aarch64));
    try std.testing.expectEqual(mainNeed(both), needFor(both, .riscv64));

    const riscv = std.Target.riscv.cpu.generic_rv64.toCpu(.riscv64);
    try std.testing.expect(!isMetBy(both, riscv));

    const any: OpRequires = .{ .arch = .any };
    try std.testing.expectEqual(mainNeed(any), needFor(any, .aarch64));
}

test "a host card meets an aarch64 FMA need through NEON alone" {
    const aarch64_only: OpRequires = .{ .arch = .aarch64, .min_simd = .neon, .needs_fma = true };
    const x86_only: OpRequires = .{ .arch = .x86_64, .min_simd = .avx2, .needs_fma = true };
    var card: hwinfo.HwCard = .{
        .arch = "aarch64",
        .os = "linux",
        .cpu_model = null,
        .cores_total = 1,
        .ram_total_bytes = null,
        .simd = .{ .neon = true },
        .gpu = .{ .present = false, .label = "" },
    };
    try std.testing.expect(isMetByHost(aarch64_only, card));
    try std.testing.expect(!isMetByHost(x86_only, card));

    card.simd.neon = false;
    try std.testing.expect(!isMetByHost(aarch64_only, card));

    card.arch = "x86_64";
    card.simd = .{ .avx2 = true, .fma = true, .neon = true };
    try std.testing.expect(isMetByHost(x86_only, card));
    try std.testing.expect(!isMetByHost(aarch64_only, card));
}

test "runtime default is cpu and matches host=cpu" {
    const req: OpRequires = .{ .arch = .any };
    try std.testing.expectEqual(Runtime.cpu, req.runtime);
    try std.testing.expect(runtimeMatches(req, .cpu));
    try std.testing.expect(!runtimeMatches(req, .vulkan));
}

test "vulkan runtime is orthogonal to arch checks" {
    const req: OpRequires = .{ .arch = .any, .runtime = .vulkan };
    // arch=.any => isMetBy is trivially true on every host
    try std.testing.expect(isMetBy(req, builtin.cpu));
    // but the runtime axis only matches the vulkan host
    try std.testing.expect(!runtimeMatches(req, .cpu));
    try std.testing.expect(runtimeMatches(req, .vulkan));
}

test "tolerance: bit_exact requires hash match" {
    try std.testing.expect(toleranceSatisfied(.bit_exact, 0.0, true));
    try std.testing.expect(!toleranceSatisfied(.bit_exact, 0.0, false));
    // A hash mismatch is a drift even at zero relative error, such as a NaN sign bit.
    try std.testing.expect(!toleranceSatisfied(.bit_exact, 0.0, false));
}

test "tolerance: relative gate ignores hash" {
    const tol: Tolerance = .{ .relative = 1e-3 };
    try std.testing.expect(toleranceSatisfied(tol, 5e-4, false));
    try std.testing.expect(toleranceSatisfied(tol, 5e-4, true));
    try std.testing.expect(toleranceSatisfied(tol, 1e-3, false));
    try std.testing.expect(!toleranceSatisfied(tol, 2e-3, true));
}
