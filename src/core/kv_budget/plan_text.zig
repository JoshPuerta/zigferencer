//! The printed text of the plans and the refusals, and the buffer ceilings that hold it. Each
//! `*_text_max` bounds the bytes of the widest text, and a format test proves that it fits.
//!
//! Own file. The planners return values. Only a caller that prints a plan or a refusal reads
//! this file.

const std = @import("std");
const limits = @import("../limits.zig");
const layer_split = @import("layer_split.zig");

const LayerSplit = layer_split.LayerSplit;
const RamRefusal = layer_split.RamRefusal;
const BlobRefusal = layer_split.BlobRefusal;

// -- constants --------------------------------------------------------------

/// Bytes the widest blob refusal occupies. The test `formatBlobRefusal: the
/// sessions fit form, and the widest figures` proves that the widest figures fit.
pub const blob_refusal_text_max: usize = 512;

/// Bytes the widest RAM refusal occupies. `formatRamRefusal: the widest text
/// and both advice forms` proves that the widest figures fit.
pub const ram_refusal_text_max: usize = 512;

/// Bytes the longest span form occupies. A caller sizes its stack buffer with
/// it, and `formatLayerSplit: the three span forms` proves the ceiling holds.
pub const layer_split_text_max: usize = 64;

/// The frames the ledger line writes. They are named, so the ceiling below
/// reads the same literals the formatter writes. The RAM part has two forms:
/// the host bytes against the usable RAM, or the host bytes alone when the check is off.
const ledger_frame = "ledger: {d} slots x {d} window | gpu {d} MiB weights + {d} MiB kv" ++
    " | host {d} MiB kv + {d} MiB blobs + {d} MiB prefix + {d} MiB stages";

const ledger_ram_checked = " | ram {d} of {d} MiB usable";
const ledger_ram_unchecked = " | ram {d} MiB, not checked";

/// Bytes the widest ledger line occupies. The frame lengths count the `{d}`
/// placeholders too, and the byte fields print in MiB rather than whole, so
/// this figure over-estimates. An over-estimate is sound for a ceiling, and
/// `formatLedger: the widest ledger` proves the ceiling holds for both forms.
pub const layer_split_ledger_text_max: usize = ledger_frame.len +
    @max(ledger_ram_checked.len, ledger_ram_unchecked.len) +
    2 * std.fmt.comptimePrint("{d}", .{std.math.maxInt(u32)}).len +
    8 * std.fmt.comptimePrint("{d}", .{std.math.maxInt(u64)}).len;

/// Bytes the widest VRAM refusal occupies. `formatVramRefusal: the three
/// families` proves that the widest figures fit.
pub const vram_refusal_text_max: usize = 512;

// -- types ------------------------------------------------------------------

/// The figures a VRAM refusal names. The byte fields hold whole bytes, and the
/// text prints them in MiB.
pub const VramRefusal = struct {
    /// Device bytes the plan needs in all.
    planned: u64,
    /// The live device-local budget. The text also names its usable share.
    available: u64,
    /// The driver of the device, which picks the usable share.
    driver: limits.Driver,
    weights: u64,
    kv: u64,
    /// The recurrent state of a hybrid family. Null for a family whose every
    /// layer holds KV.
    recurrent_state: ?u64 = null,
    n_slots: u32,
    window: u32,
    /// The widest window the budget holds. Null when no window fits.
    fit: ?u32,
    /// True for a runner that holds the suffix of a split model. The weights
    /// then read as suffix weights, and the advice names `--gpu-layers`.
    suffix: bool = false,
};

// -- api --------------------------------------------------------------------

/// Write the refusal of an unset `--kv-ram` whose blob need the usable RAM
/// cannot hold.
pub fn formatBlobRefusal(buf: []u8, r: BlobRefusal) []const u8 {
    std.debug.assert(buf.len >= blob_refusal_text_max);
    std.debug.assert(r.n_logical > r.n_slots);

    if (r.fit_window) |fit| std.debug.assert(fit < r.window);
    if (r.fit_sessions) |m| std.debug.assert(m < r.n_logical);

    const mib = 1024 * 1024;
    var w: std.Io.Writer = .fixed(buf);
    // The buffer holds the widest refusal, so no write can fail.
    w.print("ram budget: the blob tier needs {d} MiB of RAM, but the plan leaves only {d} MiB. ", .{
        r.need / mib, r.left / mib,
    }) catch unreachable;
    w.print(
        "One evicted session holds up to {d} MiB. " ++
            "The plan serves {d} sessions on {d} {s} at {d} positions. ",
        .{
            r.blob / mib, r.n_logical, r.n_slots, slotWord(r.n_slots), r.window,
        },
    ) catch unreachable;
    if (r.fit_window) |fit| {
        w.print("Use --max-seq {d} or less. Or use ", .{fit}) catch unreachable;
    } else {
        w.writeAll("No window fits these sessions. Use ") catch unreachable;
    }

    if (r.fit_sessions) |m| {
        w.print("--max-sessions {d} or less.", .{m}) catch unreachable;
    } else {
        w.print("--max-sessions {d}.", .{r.n_slots}) catch unreachable;
    }

    const text = w.buffered();
    std.debug.assert(text.len <= blob_refusal_text_max);
    return text;
}

/// Write the refusal of a placement that the usable RAM cannot hold.
pub fn formatRamRefusal(buf: []u8, r: RamRefusal) []const u8 {
    std.debug.assert(buf.len >= ram_refusal_text_max);
    std.debug.assert(r.n_slots >= 1);
    std.debug.assert(r.gpu_layers <= r.n_layers);

    if (r.fit) |fit| std.debug.assert(fit < r.window);

    const mib = 1024 * 1024;
    var w: std.Io.Writer = .fixed(buf);
    // The buffer holds the widest refusal, so no write can fail. Name the need and the plan.
    w.print(
        "ram budget: the placement needs {d} MiB of RAM, " ++
            "but only {d} MiB of the {d} MiB free are usable. ",
        .{
            r.need / mib, r.usable / mib, r.free / mib,
        },
    ) catch unreachable;
    w.print(
        "It holds {d} MiB of host KV, {d} MiB of swap stages, {d} MiB of blobs, " ++
            "and {d} MiB of prefix cache. ",
        .{
            r.host_kv / mib, r.swap_stages / mib, r.blobs / mib, r.prefix / mib,
        },
    ) catch unreachable;
    if (r.drafts > 0) {
        w.print("The draft state holds {d} MiB. ", .{r.drafts / mib}) catch unreachable;
    }

    w.print("The plan serves {d} {s} x {d} positions at gpu {d}/{d} layers. ", .{
        r.n_slots, slotWord(r.n_slots), r.window, r.gpu_layers, r.n_layers,
    }) catch unreachable;
    // Name the advice.
    if (r.fit) |fit| {
        // Only a hybrid placement names its layer count. The other placements take no
        // `--gpu-layers` value.
        if (r.gpu_layers > 0 and r.gpu_layers < r.n_layers) {
            w.print(
                "Use --gpu-layers {d} --max-seq {d} or less.",
                .{ r.gpu_layers, fit },
            ) catch unreachable;
        } else {
            w.print("Use --max-seq {d} or less.", .{fit}) catch unreachable;
        }
    } else {
        // Name only the levers that lower this need.
        const fewer_slots = r.n_slots > 1;
        const lower_y = r.blobs > 0 or r.prefix > 0;
        w.writeAll("No window fits this split. Use ") catch unreachable;
        if (fewer_slots) {
            w.writeAll("fewer slots, ") catch unreachable;
        }

        if (lower_y) {
            w.writeAll("a lower --kv-ram, ") catch unreachable;
        }

        w.writeAll(
            if (fewer_slots or lower_y) "or a smaller model." else "a smaller model.",
        ) catch unreachable;
    }

    const text = w.buffered();
    std.debug.assert(text.len <= ram_refusal_text_max);
    return text;
}

/// Write the split in span form, such as `placement: 0..24 host, 24..32 resident (gpu 8/32
/// layers)`, into `buf`. A degenerate split drops the empty span.
pub fn formatLayerSplit(plan: LayerSplit, buf: []u8) []const u8 {
    std.debug.assert(buf.len >= layer_split_text_max);
    std.debug.assert(plan.host_layers <= plan.n_layers);

    const gpu = plan.n_layers - plan.host_layers;
    const text = if (plan.host_layers == 0)
        std.fmt.bufPrint(
            buf,
            "placement: 0..{d} resident (gpu {d}/{d} layers)",
            .{ plan.n_layers, gpu, plan.n_layers },
        )
    else if (plan.host_layers == plan.n_layers)
        std.fmt.bufPrint(
            buf,
            "placement: 0..{d} host (gpu {d}/{d} layers)",
            .{ plan.n_layers, gpu, plan.n_layers },
        )
    else
        std.fmt.bufPrint(
            buf,
            "placement: 0..{d} host, {d}..{d} resident (gpu {d}/{d} layers)",
            .{ plan.host_layers, plan.host_layers, plan.n_layers, gpu, plan.n_layers },
        );

    // The buffer holds the widest span form, so the write cannot fail.
    return text catch unreachable;
}

/// Write the split in ledger form, which names what the spans cost, into `buf`: `ledger: 2
/// slots x 512 window | gpu 3 MiB weights + 5 MiB kv | host 7 MiB kv + 11 MiB blobs + ... | ram
/// 48 of 1792 MiB usable`.
pub fn formatLedger(plan: LayerSplit, buf: []u8) []const u8 {
    std.debug.assert(buf.len >= layer_split_ledger_text_max);

    const mib = 1024 * 1024;
    var w: std.Io.Writer = .fixed(buf);
    // The buffer holds the widest ledger, so no write can fail.
    w.print(ledger_frame, .{
        plan.n_slots,
        plan.window,
        plan.weight_resident / mib,
        plan.kv_vram / mib,
        plan.ram.host_kv / mib,
        plan.ram.blobs / mib,
        plan.ram.prefix / mib,
        plan.ram.swap_stages / mib,
    }) catch unreachable;
    if (plan.ram_usable) |ram_usable| {
        const args = .{ plan.ram.hostBytes() / mib, ram_usable / mib };
        w.print(ledger_ram_checked, args) catch unreachable;
    } else {
        w.print(ledger_ram_unchecked, .{plan.ram.hostBytes() / mib}) catch unreachable;
    }

    return w.buffered();
}

/// Write the refusal of a KV plan that the free VRAM cannot hold. One text serves every runner
/// family, and the optional parts carry the differences.
pub fn formatVramRefusal(buf: []u8, r: VramRefusal) []const u8 {
    std.debug.assert(buf.len >= vram_refusal_text_max);
    std.debug.assert(r.n_slots >= 1);

    if (r.fit) |fit| std.debug.assert(fit < r.window);

    const mib = 1024 * 1024;
    var w: std.Io.Writer = .fixed(buf);
    // The buffer holds the widest refusal, so no write can fail. Name the need and the parts.
    w.print(
        "vram budget: the KV plan needs {d} MiB of VRAM, " ++
            "but only {d} MiB of the {d} MiB free are usable. It holds {d} MiB of {s}weights",
        .{
            r.planned / mib,
            limits.vramUsable(r.driver, r.available) / mib,
            r.available / mib,
            r.weights / mib,
            if (r.suffix) "suffix " else "",
        },
    ) catch unreachable;
    if (r.recurrent_state) |state| {
        w.print(
            ", {d} MiB of KV, and {d} MiB of recurrent state",
            .{ r.kv / mib, state / mib },
        ) catch unreachable;
    } else {
        w.print(" and {d} MiB of KV", .{r.kv / mib}) catch unreachable;
    }

    w.print(" for {d} slots x {d} positions. ", .{ r.n_slots, r.window }) catch unreachable;

    // Name the advice.
    if (r.fit) |fit| {
        w.print(
            "Use --max-seq {d} or less, or {s}",
            .{ fit, if (r.suffix) "lower --gpu-layers" else "fewer sessions" },
        ) catch unreachable;
    } else if (r.suffix) {
        w.writeAll(
            "No window fits the suffix. Lower --gpu-layers, or use a smaller or Q4 model",
        ) catch unreachable;
    } else {
        w.print(
            "No window fits {d} slots. Use fewer sessions, or a smaller or Q4 model",
            .{r.n_slots},
        ) catch unreachable;
    }

    const text = w.buffered();
    std.debug.assert(text.len <= vram_refusal_text_max);
    return text;
}

// -- helpers ----------------------------------------------------------------

/// The noun of a slot count in a refusal text.
fn slotWord(n: u32) []const u8 {
    return if (n == 1) "slot" else "slots";
}

// -- tests ------------------------------------------------------------------

const test_anchors = @import("test_anchors.zig");
const ramAnchorKv = test_anchors.ramAnchorKv;
const ramRefusal = layer_split.ramRefusal;

test "formatLayerSplit: the three span forms" {
    var buf: [layer_split_text_max]u8 = undefined;
    const mixed: LayerSplit = .{
        .host_layers = 24,
        .n_layers = 32,
        .weight_resident = 8_000,
        .kv_vram = 8_000,
        .kv_host = 24_000,
        .ram = .{
            .blobs = 0,
            .prefix = 0,
            .host_kv = 24_000,
            .swap_stages = 16_000,
        },
        .ram_usable = null,
        .logits = 0,
        .scratch = 0,
        .n_slots = 1,
        .window = 100,
    };
    try std.testing.expectEqualStrings(
        "placement: 0..24 host, 24..32 resident (gpu 8/32 layers)",
        formatLayerSplit(mixed, &buf),
    );

    var whole = mixed;
    whole.host_layers = 0;
    try std.testing.expectEqualStrings(
        "placement: 0..32 resident (gpu 32/32 layers)",
        formatLayerSplit(whole, &buf),
    );

    var host = mixed;
    host.host_layers = 32;
    try std.testing.expectEqualStrings(
        "placement: 0..32 host (gpu 0/32 layers)",
        formatLayerSplit(host, &buf),
    );

    // The widest span the layer limit allows still fits the stated ceiling.
    var widest = mixed;
    widest.n_layers = limits.max_layers;
    widest.host_layers = limits.max_layers / 2;
    try std.testing.expectEqualStrings(
        "placement: 0..32 host, 32..64 resident (gpu 32/64 layers)",
        formatLayerSplit(widest, &buf),
    );
}

test "formatLedger: the widest ledger" {
    var buf: [layer_split_ledger_text_max]u8 = undefined;
    const mib = 1024 * 1024;
    const round: LayerSplit = .{
        .host_layers = 24,
        .n_layers = 32,
        .weight_resident = 3 * mib,
        .kv_vram = 5 * mib,
        .kv_host = 7 * mib,
        .ram = .{
            .blobs = 11 * mib,
            .prefix = 13 * mib,
            .host_kv = 7 * mib,
            .swap_stages = 17 * mib,
        },
        .ram_usable = null,
        .logits = 0,
        .scratch = 0,
        .n_slots = 2,
        .window = 512,
    };
    try std.testing.expectEqualStrings(
        "ledger: 2 slots x 512 window | gpu 3 MiB weights + 5 MiB kv" ++
            " | host 7 MiB kv + 11 MiB blobs + 13 MiB prefix + 17 MiB stages | ram 48 MiB, " ++
            "not checked",
        formatLedger(round, &buf),
    );
    var checked = round;
    checked.ram_usable = 1792 * mib;
    try std.testing.expectEqualStrings(
        "ledger: 2 slots x 512 window | gpu 3 MiB weights + 5 MiB kv" ++
            " | host 7 MiB kv + 11 MiB blobs + 13 MiB prefix + 17 MiB stages | ram 48 of " ++
            "1792 MiB usable",
        formatLedger(checked, &buf),
    );

    // The widest figure every field can carry still fits the stated ceiling,
    // in both RAM forms.
    const wide: u64 = std.math.maxInt(u64);
    const widest: LayerSplit = .{
        .host_layers = 0,
        .n_layers = limits.max_layers,
        .weight_resident = wide,
        .kv_vram = wide,
        .kv_host = wide,
        .ram = .{ .blobs = wide, .prefix = wide, .host_kv = wide, .swap_stages = wide },
        .ram_usable = wide,
        .logits = 0,
        .scratch = 0,
        .n_slots = std.math.maxInt(u32),
        .window = std.math.maxInt(u32),
    };
    _ = formatLedger(widest, &buf);
    var widest_unchecked = widest;
    widest_unchecked.ram_usable = null;
    _ = formatLedger(widest_unchecked, &buf);
}

test "formatVramRefusal: the three families" {
    var buf: [vram_refusal_text_max]u8 = undefined;
    const mib = 1024 * 1024;
    // The whole-model llama runner. 8 GiB free leaves 7168 MiB usable.
    const whole: VramRefusal = .{
        .planned = 9000 * mib,
        .available = 8192 * mib,
        .driver = .other,
        .weights = 8000 * mib,
        .kv = 1000 * mib,
        .n_slots = 4,
        .window = 4096,
        .fit = 2048,
    };
    try std.testing.expectEqualStrings(
        "vram budget: the KV plan needs 9000 MiB of VRAM, " ++
            "but only 7168 MiB of the 8192 MiB free are usable. " ++
            "It holds 8000 MiB of weights and 1000 MiB of KV for 4 slots x 4096 positions. " ++
            "Use --max-seq 2048 or less, or fewer sessions",
        formatVramRefusal(&buf, whole),
    );
    var none = whole;
    none.fit = null;
    try std.testing.expectEqualStrings(
        "vram budget: the KV plan needs 9000 MiB of VRAM, " ++
            "but only 7168 MiB of the 8192 MiB free are usable. " ++
            "It holds 8000 MiB of weights and 1000 MiB of KV for 4 slots x 4096 positions. " ++
            "No window fits 4 slots. Use fewer sessions, or a smaller or Q4 model",
        formatVramRefusal(&buf, none),
    );

    // The hybrid runner of any family, which holds the suffix of a split model.
    var suffix = whole;
    suffix.suffix = true;
    try std.testing.expectEqualStrings(
        "vram budget: the KV plan needs 9000 MiB of VRAM, " ++
            "but only 7168 MiB of the 8192 MiB free are usable. " ++
            "It holds 8000 MiB of suffix weights " ++
            "and 1000 MiB of KV for 4 slots x 4096 positions. " ++
            "Use --max-seq 2048 or less, or lower --gpu-layers",
        formatVramRefusal(&buf, suffix),
    );
    suffix.fit = null;
    try std.testing.expectEqualStrings(
        "vram budget: the KV plan needs 9000 MiB of VRAM, " ++
            "but only 7168 MiB of the 8192 MiB free are usable. " ++
            "It holds 8000 MiB of suffix weights " ++
            "and 1000 MiB of KV for 4 slots x 4096 positions. No window fits the suffix. " ++
            "Lower --gpu-layers, or use a smaller or Q4 model",
        formatVramRefusal(&buf, suffix),
    );

    // The qwen runner, which adds the recurrent state of its GDN layers.
    var recurrent = whole;
    recurrent.recurrent_state = 20 * mib;
    try std.testing.expectEqualStrings(
        "vram budget: the KV plan needs 9000 MiB of VRAM, " ++
            "but only 7168 MiB of the 8192 MiB free are usable. " ++
            "It holds 8000 MiB of weights, 1000 MiB of KV, " ++
            "and 20 MiB of recurrent state for 4 slots x 4096 positions. " ++
            "Use --max-seq 2048 or less, or fewer sessions",
        formatVramRefusal(&buf, recurrent),
    );
    recurrent.fit = null;
    try std.testing.expectEqualStrings(
        "vram budget: the KV plan needs 9000 MiB of VRAM, " ++
            "but only 7168 MiB of the 8192 MiB free are usable. " ++
            "It holds 8000 MiB of weights, 1000 MiB of KV, " ++
            "and 20 MiB of recurrent state for 4 slots x 4096 positions. " ++
            "No window fits 4 slots. Use fewer sessions, or a smaller or Q4 model",
        formatVramRefusal(&buf, recurrent),
    );

    // The widest figure every field can carry, with every optional part set,
    // still fits the stated ceiling.
    const wide: u64 = std.math.maxInt(u64);
    const widest: VramRefusal = .{
        .planned = wide,
        .available = wide,
        .driver = .other,
        .weights = wide,
        .kv = wide,
        .recurrent_state = wide,
        .n_slots = std.math.maxInt(u32),
        .window = std.math.maxInt(u32),
        .fit = std.math.maxInt(u32) - 1,
        .suffix = true,
    };
    try std.testing.expect(formatVramRefusal(&buf, widest).len <= vram_refusal_text_max);
    var widest_none = widest;
    widest_none.fit = null;
    widest_none.suffix = false;
    try std.testing.expect(formatVramRefusal(&buf, widest_none).len <= vram_refusal_text_max);
}

test "formatRamRefusal: the widest text and both advice forms" {
    var buf: [ram_refusal_text_max]u8 = undefined;
    // The fit form: the serve anchor at the auto split, on a host with 8 GiB
    // free.
    const refusal = ramRefusal(ramAnchorKv(131_072), 15, .{
        .ram_split = .{ .blobs = 0, .prefix = 1_073_741_824 },
        .residency = true,
    }, 8 << 30);
    try std.testing.expectEqualStrings(
        "ram budget: the placement needs 9216 MiB of RAM, " ++
            "but only 7168 MiB of the 8192 MiB free are usable. " ++
            "It holds 7680 MiB of host KV, 512 MiB of swap stages, 0 MiB of blobs, " ++
            "and 1024 MiB of prefix cache. " ++
            "The plan serves 1 slot x 131072 positions at gpu 17/32 layers. " ++
            "Use --gpu-layers 17 --max-seq 93696 or less.",
        formatRamRefusal(&buf, refusal),
    );

    // The no-fit forms name only the levers that lower the need.
    const mib = 1024 * 1024;
    const crowded: RamRefusal = .{
        .need = 9000 * mib,
        .free = 4096 * mib,
        .usable = 3584 * mib,
        .host_kv = 4000 * mib,
        .swap_stages = 4488 * mib,
        .blobs = 0,
        .prefix = 512 * mib,
        .n_slots = 4,
        .window = 4096,
        .gpu_layers = 8,
        .n_layers = 32,
        .residency = true,
        .fit = null,
    };
    try std.testing.expectEqualStrings(
        "ram budget: the placement needs 9000 MiB of RAM, " ++
            "but only 3584 MiB of the 4096 MiB free are usable. " ++
            "It holds 4000 MiB of host KV, 4488 MiB of swap stages, 0 MiB of blobs, " ++
            "and 512 MiB of prefix cache. " ++
            "The plan serves 4 slots x 4096 positions at gpu 8/32 layers. " ++
            "No window fits this split. Use fewer slots, a lower --kv-ram, or a smaller model.",
        formatRamRefusal(&buf, crowded),
    );
    // The draft state of a CPU runner names its own share.
    var drafted = crowded;
    drafted.drafts = 300 * mib;
    const drafted_text = formatRamRefusal(&buf, drafted);
    const drafts_clause = "The draft state holds 300 MiB. ";
    try std.testing.expect(std.mem.find(u8, drafted_text, drafts_clause) != null);
    var lone = crowded;
    lone.n_slots = 1;
    lone.prefix = 0;
    lone.need = 8488 * mib;
    try std.testing.expectEqualStrings(
        "ram budget: the placement needs 8488 MiB of RAM, " ++
            "but only 3584 MiB of the 4096 MiB free are usable. " ++
            "It holds 4000 MiB of host KV, 4488 MiB of swap stages, 0 MiB of blobs, " ++
            "and 0 MiB of prefix cache. " ++
            "The plan serves 1 slot x 4096 positions at gpu 8/32 layers. " ++
            "No window fits this split. Use a smaller model.",
        formatRamRefusal(&buf, lone),
    );

    // The widest figure every field can carry, in both advice forms, still
    // fits the stated ceiling.
    const wide: u64 = std.math.maxInt(u64);
    const widest: RamRefusal = .{
        .need = wide,
        .free = wide,
        .usable = wide,
        .host_kv = wide,
        .swap_stages = wide,
        .blobs = wide,
        .prefix = wide,
        .n_slots = std.math.maxInt(u32),
        .window = std.math.maxInt(u32),
        .gpu_layers = std.math.maxInt(u32),
        .n_layers = std.math.maxInt(u32),
        .residency = true,
        .drafts = wide,
        .fit = std.math.maxInt(u32) - 1,
    };
    try std.testing.expect(formatRamRefusal(&buf, widest).len <= ram_refusal_text_max);
    var widest_none = widest;
    widest_none.fit = null;
    try std.testing.expect(formatRamRefusal(&buf, widest_none).len <= ram_refusal_text_max);
}

test "formatBlobRefusal: the sessions fit form, and the widest figures" {
    var buf: [blob_refusal_text_max]u8 = undefined;
    const mib: u64 = 1 << 20;
    const three: BlobRefusal = .{
        .need = 24_726 * mib,
        .left = 18_000 * mib,
        .blob = 8_242 * mib,
        .n_logical = 4,
        .n_slots = 1,
        .window = 262_144,
        .fit_window = 131_072,
        .fit_sessions = 2,
    };
    try std.testing.expectEqualStrings(
        "ram budget: the blob tier needs 24726 MiB of RAM, but the plan leaves only 18000 MiB." ++
            " One evicted session holds up to 8242 MiB. The plan serves 4 sessions on 1 " ++
            "slot at 262144 positions." ++
            " Use --max-seq 131072 or less. Or use --max-sessions 2 or less.",
        formatBlobRefusal(&buf, three),
    );
    var no_window = three;
    no_window.fit_window = null;
    try std.testing.expectEqualStrings(
        "ram budget: the blob tier needs 24726 MiB of RAM, but the plan leaves only 18000 MiB." ++
            " One evicted session holds up to 8242 MiB. The plan serves 4 sessions on 1 " ++
            "slot at 262144 positions." ++
            " No window fits these sessions. Use --max-sessions 2 or less.",
        formatBlobRefusal(&buf, no_window),
    );

    const wide: u64 = std.math.maxInt(u64);
    const widest: BlobRefusal = .{
        .need = wide,
        .left = wide,
        .blob = wide,
        .n_logical = std.math.maxInt(u32),
        .n_slots = std.math.maxInt(u32) - 2,
        .window = std.math.maxInt(u32),
        .fit_window = std.math.maxInt(u32) - 1,
        .fit_sessions = std.math.maxInt(u32) - 1,
    };
    try std.testing.expect(formatBlobRefusal(&buf, widest).len <= blob_refusal_text_max);
    var widest_none = widest;
    widest_none.fit_window = null;
    widest_none.fit_sessions = null;
    try std.testing.expect(formatBlobRefusal(&buf, widest_none).len <= blob_refusal_text_max);
}
