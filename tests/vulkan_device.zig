//! The device of a Vulkan test of this directory. Not a test.
//!
//! Software device. A command reads `limits.software_device_env` and passes it to the context. A
//! test context reads no environment on its own, so a test that can run on the software device
//! opens its context here. With the variable at 1, the context takes a CPU Vulkan device and no
//! other.
//!
//! Skips. `openContext` returns `error.SkipZigTest` when Vulkan cannot start, which covers a host
//! with no driver and a software run on a host with no software device.

const std = @import("std");
const zigferencer = @import("zigferencer");

const limits = zigferencer.limits;
const Context = zigferencer.vulkan_ctx.Context;

// -- api --------------------------------------------------------------------

/// The device options that the environment asks for.
pub fn options(gpa: std.mem.Allocator) !zigferencer.vulkan_ctx.Options {
    const name = limits.software_device_env;
    const text = std.testing.environ.getAlloc(gpa, name) catch |e| switch (e) {
        error.EnvironmentVariableMissing => return .{},
        error.InvalidWtf8 => unreachable,
        error.OutOfMemory => return error.OutOfMemory,
    };
    defer gpa.free(text);

    return .{ .software = try limits.parseSoftwareDevice(text) };
}

/// Open the context of a test, or skip the test when no device can serve it.
pub fn openContext(gpa: std.mem.Allocator) !Context {
    return Context.init(gpa, try options(gpa)) catch |e| switch (e) {
        error.NoVulkanDevice,
        error.NoComputeQueue,
        error.InitializationFailed,
        error.IncompatibleDriver,
        error.FeatureNotPresent,
        => return error.SkipZigTest,
        else => return e,
    };
}

/// Skip a test whose pinned digests came from a hardware device. The software device gives other
/// bits for the same kernels, so the digests do not hold there.
pub fn skipDigestsOnSoftware(gpa: std.mem.Allocator) !void {
    if ((try options(gpa)).software) return error.SkipZigTest;
}
