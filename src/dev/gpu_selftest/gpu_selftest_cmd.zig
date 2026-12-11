//! `zigferencer gpu-selftest [gdn|attn|matmul|roof|span|moe|gated|indexer]` checks one GPU kernel
//! against its verified CPU reference on random inputs. A divergence shows here as a numeric diff
//! on one kernel, not as wrong tokens many layers deep in an end-to-end run.
//! Each check stays small, because a long submit is fragile under a translation-layer driver.
//! `roof` measures the memory rates of the device and the rate of the Q8_0 decode matvec
//! against them. `span` checks the Q2_0 span matvec of a step of 1 to 8 rows against the f64 sum
//! and against a one-row dispatch, and it measures its rate. `moe` checks the grouped expert
//! linears of Inkling-2-Mini and of Qwen4-35B-A3B, the router, and the picks, and it measures the
//! rates. `gated` times chains of the gated residual epilogues of Qwen4-35B-A3B and checks them
//! against the CPU epilogue. `indexer` checks the study and the production kernels of the Qwen4
//! indexer against the CPU selection and the CPU norm, and it times them.

const std = @import("std");
const build_options = @import("build_options");

const zigferencer = @import("zigferencer");

const context = zigferencer.cli.context;
const args = zigferencer.cli.args;

const gpu_selftest_attn = @import("gpu_selftest_attn.zig");
const gpu_selftest_gdn = @import("gpu_selftest_gdn.zig");
const gpu_selftest_gdn_study = @import("gpu_selftest_gdn_study.zig");
const gpu_selftest_matmul = @import("gpu_selftest_matmul.zig");
const gpu_selftest_roof = @import("gpu_selftest_roof.zig");
const gpu_selftest_span = @import("gpu_selftest_span.zig");
const gpu_selftest_moe = @import("gpu_selftest_moe.zig");
const gpu_selftest_gated = @import("gpu_selftest_gated.zig");
const gpu_selftest_epi_study = @import("gpu_selftest_epi_study.zig");
const gpu_selftest_indexer = @import("gpu_selftest_indexer.zig");
const rate_mod = @import("gpu_selftest_rate.zig");

// -- types ------------------------------------------------------------------

/// The flags of `gpu-selftest`.
const Flags = struct {
    kernel: ?[]const u8 = null,
    repeat: u32 = gpu_selftest_roof.repeat_default,
    roof_mib: u32 = gpu_selftest_roof.roof_mib_default,
    dump_isa: ?[]const u8 = null,
    study: ?[]const u8 = null,
    chain: u32 = 0,
    seed: u64 = gpu_selftest_roof.seed_default,

    pub const positional = "kernel";
    pub const help: args.Help = .{
        .usage = "zigferencer-dev gpu-selftest [gdn|attn|matmul|roof|span|moe|gated|indexer] " ++
            "[flags]   " ++
            "(vulkan builds only)",
        .about =
        \\Bit-check one GPU kernel against its CPU reference on random inputs.
        \\gdn (default) the Gated-DeltaNet step, attn full attention and the
        \\attention kernel set, matmul the Q8_0 prefill matmuls. Exits non-zero on a
        \\numeric mismatch. roof prints the copy, read, and Q8_0 matvec rates of
        \\device memory. span checks the Q2_0 span matvec of 1 to 8 rows and prints
        \\its rate. moe checks the grouped expert linears of Inkling-2-Mini and
        \\the K-quant expert linears of Qwen4-35B-A3B at a decode step and a
        \\prefill chunk, the router forms, and the router picks, and prints their
        \\rates. moe --study q2down runs the study forms of the grouped Q2_0 down
        \\in place of the check, moe --study kq the study forms of the Q4_K
        \\gate-up of Qwen4-35B-A3B, and moe --study kqchunk the production 8-row
        \\chunk blobs of its K-quant expert linears. gated times chains of
        \\the gated residual epilogues of Qwen4-35B-A3B and checks them against the
        \\CPU epilogue, and gated
        \\--study e0 runs the study forms of the epilogues and of the top k. attn
        \\and matmul read no flag, and gdn reads --chain and --repeat. gdn --study
        \\g1 runs the study forms of the Qwen4 GDN step in place of the check.
        \\indexer checks the study and the production kernels of the Qwen4 indexer
        \\against the CPU selection and times chains of them. It reads --chain,
        \\--repeat, --seed, and --dump-isa.
        \\
        ,
    };
    pub const docs = .{
        .repeat = args.Doc{
            .text = "roof, span, moe, gated, gdn, indexer: runs of each line, 1..64",
            .default = std.fmt.comptimePrint("{d}", .{gpu_selftest_roof.repeat_default}),
        },
        .roof_mib = args.Doc{
            .text = "roof: the MiB of the copy and the read, 1..1024",
            .value = "MIB",
            .default = std.fmt.comptimePrint("{d}", .{gpu_selftest_roof.roof_mib_default}),
        },
        .dump_isa = args.Doc{
            .text = "roof, moe, gdn, gated: write the statistics and the driver ISA of\n" ++
                "each kernel to DIR/roof-<kernel>.txt, DIR/q2down-<form>.txt with\n" ++
                "--study q2down, DIR/kq-<form>.txt with --study kq,\n" ++
                "DIR/kqchunk-<kernel>-prod.txt with --study kqchunk, or\n" ++
                "DIR/prod-<blob>.txt with no study, and run no dispatch. gdn:\n" ++
                "DIR/gdn-<blob>.txt with no study, DIR/g1-<form>.txt with --study g1.\n" ++
                "gated: with --study e0,\n" ++
                "DIR/e0-<form>.txt. indexer: DIR/indexer-<kernel>.txt",
            .value = "DIR",
        },
        .study = args.Doc{
            .text = "moe, gdn, gated: run the study NAME in place of the check\n" ++
                "(moe: q2down, kq, kqchunk. gdn: g1. gated: e0)",
            .value = "NAME",
        },
        .chain = args.Doc{
            .text = std.fmt.comptimePrint(
                "moe, gdn, gated, indexer: add a line or the fields of N dispatches in\n" ++
                    "one submit, a barrier after each, 0..{d}. 0 adds none. gated and\n" ++
                    "indexer need N >= 1",
                .{rate_mod.chain_max},
            ),
            .value = "N",
        },
        .seed = args.Doc{
            .text = "roof, span, moe, gated, indexer: the seed of the random weights and input",
            .value = "N",
            .default = std.fmt.comptimePrint("{d}", .{gpu_selftest_roof.seed_default}),
        },
    };
};

// -- api --------------------------------------------------------------------

pub fn run(ctx: context.Context) !void {
    // The parse runs first, so --help works on any build. The guard then returns on
    // a CPU build, so the vulkan-only checks are never analyzed.
    const flags = try args.parseInto(Flags, ctx) orelse return;
    const which = flags.kernel orelse "gdn";

    if (comptime !build_options.use_vulkan) {
        args.writeStderr(
            ctx.io,
            "gpu-selftest requires a Vulkan build (-Druntime=vulkan -Dops-backend=vulkan_fused)\n",
        );
        return error.RequiresVulkan;
    }

    if (std.mem.eql(u8, which, "gdn")) {
        if (flags.study) |study| {
            return gpu_selftest_gdn_study.studyCheck(ctx, .{
                .study = study,
                .repeat = flags.repeat,
                .chain = flags.chain,
                .dump_isa = flags.dump_isa,
            });
        }
        return gpu_selftest_gdn.gdnCheck(ctx, .{
            .repeat = flags.repeat,
            .chain = flags.chain,
            .dump_isa = flags.dump_isa,
        });
    }

    if (std.mem.eql(u8, which, "attn")) return gpu_selftest_attn.attnCheck(ctx);
    if (std.mem.eql(u8, which, "matmul")) return gpu_selftest_matmul.matmulCheck(ctx);
    if (std.mem.eql(u8, which, "roof")) {
        return gpu_selftest_roof.roofCheck(ctx, .{
            .mib = flags.roof_mib,
            .repeat = flags.repeat,
            .dump_isa = flags.dump_isa,
            .seed = flags.seed,
        });
    }

    if (std.mem.eql(u8, which, "span")) {
        return gpu_selftest_span.spanCheck(ctx, .{ .repeat = flags.repeat, .seed = flags.seed });
    }

    if (std.mem.eql(u8, which, "moe")) {
        return gpu_selftest_moe.moeCheck(ctx, .{
            .repeat = flags.repeat,
            .seed = flags.seed,
            .study = flags.study,
            .dump_isa = flags.dump_isa,
            .chain = flags.chain,
        });
    }

    if (std.mem.eql(u8, which, "gated")) {
        if (flags.study) |name| {
            return gpu_selftest_epi_study.studyCheck(ctx, name, .{
                .repeat = flags.repeat,
                .seed = flags.seed,
                .chain = flags.chain,
                .dump_isa = flags.dump_isa,
            });
        }
        return gpu_selftest_gated.gatedCheck(ctx, .{
            .repeat = flags.repeat,
            .seed = flags.seed,
            .chain = flags.chain,
        });
    }

    if (std.mem.eql(u8, which, "indexer")) {
        return gpu_selftest_indexer.indexerCheck(ctx, .{
            .repeat = flags.repeat,
            .seed = flags.seed,
            .chain = flags.chain,
            .dump_isa = flags.dump_isa,
        });
    }

    return args.fail(
        ctx.io,
        "unknown kernel '{s}' (expected gdn|attn|matmul|roof|span|moe|gated|indexer)",
        .{which},
    );
}
