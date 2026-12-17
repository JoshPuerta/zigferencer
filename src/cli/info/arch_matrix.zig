//! The support matrix of which op backends can execute each model architecture. `zigferencer info`
//! prints it and marks the backend linked into this binary. The notes carry the limits that a
//! reader otherwise finds in the runners: the weight quants a backend accepts, and what runs where.
//!
//! Comptime. `arch_entries` holds one entry for each `loader.Arch`, so a new architecture does not
//! compile without its entry. A check pins every entry to `op_requires.ops_backend_names`, in
//! order, so a new backend forces every architecture to state its support.

const std = @import("std");
const Io = std.Io;
const build_options = @import("build_options");

const style = @import("../style.zig");
const op_requires = @import("../../core/op_requires.zig");
const loader = @import("../../io/gguf/loader.zig");

// -- constants --------------------------------------------------------------

/// The quants that the linears of every CPU backend read. `linear_dispatch` holds the list.
const cpu_quants = "q8_0, q4_0, q4_1, q2_0, q4_k, q5_k, q6_k, iq2_xxs, iq4_nl, f32";

/// The quants of a Qwen4 matrix on the CPU. `qwen4/weights.zig` holds the list.
const qwen4_cpu_quants = "q8_0, q4_k, q5_k, q6_k, f32, f16, bf16";

const naive_note = "scalar f32 reference. ";
const simd_note = "8-lane vector kernels. ";
const simd_pf_note = "simd with prefetch, the auto pick. ";

const arch_entries: std.EnumArray(loader.Arch, ArchEntry) = .init(.{
    .llama = .{
        .title = "llama: SmolLM2, Llama 3.x (full softmax attention)",
        .entries = .{
            cpu("naive", naive_note ++ cpu_quants),
            cpu("simd", simd_note ++ cpu_quants ++ " (q4_1 runs scalar)"),
            cpu("simd_pf", simd_pf_note ++ cpu_quants ++ " (q4_1 runs scalar)"),
            vulkan(
                "vulkan_fused",
                "whole model, or split with --gpu-layers. q8_0, or q4_0 with a q6_k head",
            ),
        },
    },
    .qwen35 = .{
        .title = "qwen35: Qwen3.5 hybrid (Gated DeltaNet + full attention)",
        .entries = .{
            cpu("naive", naive_note ++ cpu_quants),
            cpu("simd", simd_note ++ cpu_quants ++ " (q4_1 runs scalar)"),
            cpu("simd_pf", simd_pf_note ++ cpu_quants ++ " (q4_1 runs scalar)"),
            vulkan(
                "vulkan_fused",
                "whole model, or split with --gpu-layers. q8_0, or q2_0 with a Hadamard rotation",
            ),
        },
    },
    .inkling2_loop = .{
        .title = "inkling2_loop: Inkling-2 (looped layers, mixture of experts)",
        .entries = .{
            cpu("naive", naive_note ++ cpu_quants),
            cpu("simd", simd_note ++ cpu_quants ++ " (q4_1 runs scalar)"),
            cpu("simd_pf", simd_pf_note ++ cpu_quants ++ " (q4_1 runs scalar)"),
            vulkan(
                "vulkan_fused",
                "whole model, or --gpu-layers 0 for the CPU. q8_0 with iq2_xxs, iq4_nl, or q2_0 " ++
                    "experts and a q6_k head. Takes --expert-frames, or -Dmatmul-input=q8",
            ),
        },
    },
    .qwen4exp = .{
        .title = "qwen4exp: Qwen4 (GDN + sparse attention, mixture of experts)",
        .entries = .{
            cpu("naive", naive_note ++ qwen4_cpu_quants),
            cpu("simd", simd_note ++ qwen4_cpu_quants),
            cpu("simd_pf", simd_pf_note ++ qwen4_cpu_quants),
            vulkan(
                "vulkan_fused",
                "whole model, or --gpu-layers 0 for the CPU. q8_0 with q4_k, q5_k, or q6_k " ++
                    "experts and a q6_k head. Takes --expert-frames",
            ),
        },
    },
});

comptime {
    for (arch_entries.values) |arch| {
        for (arch.entries, op_requires.ops_backend_names) |entry, canonical| {
            if (!std.mem.eql(u8, entry.backend, canonical)) {
                @compileError("arch matrix entry '" ++ arch.title ++ "' diverges from " ++
                    "op_requires.ops_backend_names at '" ++ canonical ++ "'");
            }
        }
    }
}

// -- types ------------------------------------------------------------------

/// One backend's support statement for one architecture.
const Entry = struct {
    backend: []const u8,
    runtime: []const u8,
    note: []const u8,
};

const ArchEntry = struct {
    title: []const u8,
    /// One entry per backend, in the order of `ops_backend_names`.
    entries: [op_requires.ops_backend_names.len]Entry,
};

// -- api --------------------------------------------------------------------

/// Print the matrix to `w`. The caller flushes.
pub fn print(w: *Io.Writer, p: style.Palette) Io.Writer.Error!void {
    try w.print(
        "\n{s}Supported architectures{s}   {s}[+]{s} current backend  {s}[-] available via " ++
            "rebuild{s}\n",
        .{
            p.bold, p.reset, p.green, p.reset, p.dim, p.reset,
        },
    );
    try w.print("{s}[*] ops backend: {s}  (rebuild: -Dops-backend=<name>){s}\n", .{
        p.dim, build_options.ops_backend, p.reset,
    });

    for (&arch_entries.values) |*arch| {
        try w.print("\n{s}{s}{s}\n", .{ p.bold, arch.title, p.reset });

        for (&arch.entries) |*entry| {
            const linked = std.mem.eql(u8, entry.backend, build_options.ops_backend);
            const mark_c = if (linked) p.green else p.dim;
            const mark: []const u8 = if (linked) "+" else "-";
            try w.print("  {s}[{s}]{s} {s}{s:<13}{s} {s}{s:<7}{s} {s}\n", .{
                mark_c,     mark,          p.reset,
                p.bold,     entry.backend, p.reset,
                p.dim,      entry.runtime, p.reset,
                entry.note,
            });
        }
    }

    const hint = "\n{s}[*] vulkan backends need -Druntime=vulkan " ++
        "(glslc + vk.xml to build, the Vulkan loader to run){s}\n";
    try w.print(hint, .{ p.dim, p.reset });
}

// -- helpers ----------------------------------------------------------------

fn cpu(backend: []const u8, note: []const u8) Entry {
    return .{ .backend = backend, .runtime = "cpu", .note = note };
}

fn vulkan(backend: []const u8, note: []const u8) Entry {
    return .{ .backend = backend, .runtime = "vulkan", .note = note };
}

// -- tests ------------------------------------------------------------------

const test_buffer_bytes = 8192;

test "the linked backend is always one of the canonical names" {
    var found = false;
    for (op_requires.ops_backend_names) |name| {
        if (std.mem.eql(u8, name, build_options.ops_backend)) {
            found = true;
        }
    }

    try std.testing.expect(found);
}

test "print names every architecture and marks exactly the linked backend" {
    var buf: [test_buffer_bytes]u8 = undefined;
    var w: Io.Writer = .fixed(&buf);
    try print(&w, style.Palette.init(false));

    const text = w.buffered();
    for (arch_entries.values) |arch| {
        try std.testing.expect(std.mem.find(u8, text, arch.title) != null);
    }

    // One linked mark per architecture entry, plus the legend.
    try std.testing.expectEqual(arch_entries.values.len + 1, std.mem.count(u8, text, "[+]"));
}
