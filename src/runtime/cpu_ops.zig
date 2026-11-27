//! The op backend of the CPU runners. The runner, its layer kernels, and the batched-linear
//! dispatch read the same module from here, so the three cannot select different backends.
//!
//! Comptime. `use_vulkan_ops` picks the per-op GPU module, `cpu_ops_simd_pf` and `cpu_ops_simd`
//! pick the SIMD modules, and the naive module serves a build with none of them. A build never
//! reads the modules it does not pick.

const build_options = @import("build_options");

// -- constants --------------------------------------------------------------

/// The module that `-Dops-backend` resolved. A fused GPU build takes the CPU variant that the
/// build resolved.
pub const ops = if (build_options.use_vulkan_ops)
    @import("../ops_vulkan/wrap.zig")
else if (build_options.cpu_ops_simd_pf)
    @import("../ops/simd_pf.zig")
else if (build_options.cpu_ops_simd)
    @import("../ops/simd.zig")
else
    @import("../ops/naive.zig");
