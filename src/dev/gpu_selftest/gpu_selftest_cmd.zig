//! `zigferencer gpu-selftest [gdn|attn|matmul|roof|span|moe|kqchunk|gated|indexer]` checks one
//! GPU kernel against its verified CPU reference on random inputs. A divergence shows here as a
//! numeric diff on one kernel, not as wrong tokens many layers deep in an end-to-end run.
//! Each check stays small, because a long submit is fragile under a translation-layer driver.
//! `roof` measures the memory rates of the device and the rate of the Q8_0 decode matvec
//! against them. `span` checks the Q2_0 span matvec of a step of 1 to 8 rows against the f64 sum
//! and against a one-row dispatch, and it measures its rate. `moe` checks the grouped expert
//! linears of Inkling-2-Mini and of Qwen4-35B-A3B, the router, and the picks, and it measures the
//! rates. `kqchunk` checks the chunk blobs of 8 rows of the K-quant expert linears of Qwen4.
//! `gated` times chains of the gated residual epilogues of Qwen4-35B-A3B and checks them
//! against the CPU epilogue. `indexer` checks the kernels of the Qwen4 indexer against the CPU
//! selection and the CPU norm, and it times them.

const std = @import("std");
const build_options = @import("build_options");

const zigferencer = @import("zigferencer");

const context = zigferencer.cli.context;
const args = zigferencer.cli.args;

const gpu_selftest_attn = @import("gpu_selftest_attn.zig");
const gpu_selftest_gdn = @import("gpu_selftest_gdn.zig");
const gpu_selftest_matmul = @import("gpu_selftest_matmul.zig");
const gpu_selftest_roof = @import("gpu_selftest_roof.zig");
const gpu_selftest_span = @import("gpu_selftest_span.zig");
const gpu_selftest_moe = @import("gpu_selftest_moe.zig");
const gpu_selftest_gated = @import("gpu_selftest_gated.zig");
const gpu_selftest_indexer = @import("gpu_selftest_indexer.zig");
const rate_mod = @import("gpu_selftest_rate.zig");

// -- types ------------------------------------------------------------------

/// The flags of `gpu-selftest`.
const Flags = struct {
    kernel: ?[]const u8 = null,
    repeat: u32 = gpu_selftest_roof.repeat_default,
    roof_mib: u32 = gpu_selftest_roof.roof_mib_default,
    dump_isa: ?[]const u8 = null,
    chain: u32 = 0,
    seed: u64 = gpu_selftest_roof.seed_default,

    pub const positional = "kernel";
    pub const help: args.Help = .{
        .usage = "zigferencer-dev gpu-selftest " ++
            "[gdn|attn|matmul|roof|span|moe|kqchunk|gated|indexer] [flags]   " ++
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
        \\rates. kqchunk checks the 8-row chunk blobs of the K-quant expert linears
        \\of Qwen4-35B-A3B. gated times chains of the gated residual epilogues of
        \\Qwen4-35B-A3B and checks them against the CPU epilogue. attn and matmul
        \\read no flag, and gdn reads --chain and --repeat. indexer checks the
        \\kernels of the Qwen4 indexer against the CPU selection and times chains
        \\of them. It reads --chain, --repeat, --seed, and --dump-isa.
        \\
        ,
    };
    pub const docs = .{
        .repeat = args.Doc{
            .text = "roof, span, moe, kqchunk, gated, gdn, indexer: runs of each line, 1..64",
            .default = std.fmt.comptimePrint("{d}", .{gpu_selftest_roof.repeat_default}),
        },
        .roof_mib = args.Doc{
            .text = "roof: the MiB of the copy and the read, 1..1024",
            .value = "MIB",
            .default = std.fmt.comptimePrint("{d}", .{gpu_selftest_roof.roof_mib_default}),
        },
        .dump_isa = args.Doc{
            .text = "roof, moe, kqchunk, gdn, indexer: write the statistics and the driver\n" ++
                "ISA of each kernel to DIR, and run no dispatch. roof:\n" ++
                "DIR/roof-<kernel>.txt. moe: DIR/prod-<blob>.txt. kqchunk:\n" ++
                "DIR/kqchunk-<kernel>-prod.txt. gdn: DIR/gdn-<blob>.txt. indexer:\n" ++
                "DIR/indexer-<kernel>.txt",
            .value = "DIR",
        },
        .chain = args.Doc{
            .text = std.fmt.comptimePrint(
                "moe, kqchunk, gdn, gated, indexer: add a line or the fields of N\n" ++
                    "dispatches in one submit, a barrier after each, 0..{d}. 0 adds none.\n" ++
                    "gated and indexer need N >= 1",
                .{rate_mod.chain_max},
            ),
            .value = "N",
        },
        .seed = args.Doc{
            .text = "roof, span, moe, kqchunk, gated, indexer: the seed of the random\n" ++
                "weights and input",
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

    const chunk = std.mem.eql(u8, which, "kqchunk");
    if (chunk or std.mem.eql(u8, which, "moe")) {
        return gpu_selftest_moe.moeCheck(ctx, .{
            .repeat = flags.repeat,
            .seed = flags.seed,
            .chunk = chunk,
            .dump_isa = flags.dump_isa,
            .chain = flags.chain,
        });
    }

    if (std.mem.eql(u8, which, "gated")) {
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
        "unknown kernel '{s}' (expected gdn|attn|matmul|roof|span|moe|kqchunk|gated|indexer)",
        .{which},
    );
}
