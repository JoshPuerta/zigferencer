//! `zigferencer inspect <pub_name>`: mmap and parse a fetched GGUF, then print its `ModelCard`, the
//! weight inventory, and a chat-template preview. It shows whether the loader accepts the file and
//! which values the runner reads.

const std = @import("std");
const Io = std.Io;
const Allocator = std.mem.Allocator;

const context = @import("context.zig");
const args = @import("args.zig");
const style = @import("style.zig");
const select = @import("select.zig");
const registry = @import("../core/registry.zig");
const dtype = @import("../core/dtype.zig");
const loader = @import("../io/gguf/loader.zig");
const file_map = @import("../os/file_map.zig");
const mmap = @import("../io/mmap.zig");
const parser = @import("../io/gguf/parser.zig");
const Tensor = @import("../core/tensor.zig").Tensor;

const log = std.log.scoped(.gguf);

// -- types ------------------------------------------------------------------

/// A block tensor's layer index and role, split out of `blk.<n>.<role>`.
const BlockRef = struct { layer: u32, role: []const u8 };

/// One role of one layer, with the tensor that carries it.
const RoleRef = struct { role: []const u8, tensor: Tensor };

/// The flags of `inspect`.
const Flags = struct {
    pub_name: ?[]const u8 = null,
    raw: ?[]const u8 = null,

    pub const positional = "pub_name";
    pub const help: args.Help = .{
        .usage = "zigferencer inspect <pub_name> [flags]   (<pub_name> omitted -> pick a model)",
        .about =
        \\Pretty-print a parsed ModelCard (arch, dims, RoPE, vocab, BOS/EOS), the
        \\weight inventory, and the chat-template preview.
        \\
        ,
        .footer =
        \\examples:
        \\  zigferencer inspect SmolLM2-135M-Instruct-Q8_0
        \\  zigferencer inspect --raw ./models/some-model.gguf
        \\
        ,
    };
    pub const docs = .{
        .raw = args.Doc{
            .value = "PATH",
            .text = "dump every raw metadata pair and tensor straight from the parser,\n" ++
                "bypassing the loader, for an architecture the loader does not accept",
        },
    };
};

// -- api --------------------------------------------------------------------

pub fn run(ctx: context.Context) !void {
    const flags = try args.parseInto(Flags, ctx) orelse return;

    // The raw dump skips the loader, so it can show an architecture the loader refuses.
    if (flags.raw) |path| return dumpRaw(ctx, path);

    const model = try select.model(ctx, flags.pub_name);
    const path = try registry.resolveLoadPath(ctx.arena, ctx.io, ctx.models_root, model.*);

    // Inspect reads the card and the tensor descriptors, never the weights, so the map stays lazy.
    var loaded = try loader.loadWith(ctx.io, ctx.arena, path, .{ .prefault = false });
    defer loaded.close();

    const w = &ctx.stdout.interface;

    try printCard(w, model.pub_name, path, &loaded);
    try w.writeAll("\n");

    try printTensorStructure(w, ctx.arena, &loaded);
    try w.writeAll("\n");

    try printChatTemplate(w, loaded.card.chat_template);

    try w.flush();
}

// -- helpers ----------------------------------------------------------------

fn printCard(
    w: *Io.Writer,
    pub_name: []const u8,
    path: []const u8,
    loaded: *const loader.Loaded,
) !void {
    // Print the identity and the file.
    const c = loaded.card;
    try w.print("model:           {s}\n", .{pub_name});
    if (c.name) |n| {
        try w.print("name:            {s}\n", .{n});
    }

    try w.print("file:            {s}\n", .{path});
    try w.print("file size:       {d} bytes\n", .{loaded.fileBytes()});
    if (loaded.shards.len > 1) {
        try w.print("shards:          {d}\n", .{loaded.shards.len});
        for (loaded.shards) |*s| {
            try w.print("  {s}  {d} bytes, {d} tensors\n", .{
                s.file, s.map.bytes().len, s.parsed.tensors.len,
            });
        }
    }
    try w.writeAll("\n");

    // Print the dimensions.
    try w.print("architecture:    {s}\n", .{c.architecture});
    try w.print("layers:          {d}\n", .{c.n_layers});
    const nextn = c.nextn_layers;
    if (nextn > 0) {
        const noun = if (nextn == 1) "layer" else "layers";
        try w.print("next-token:      {d} {s}  (blk {d} and up)\n", .{ nextn, noun, c.n_layers });
    }

    try w.print("heads:           {d}  (kv heads: {d})\n", .{ c.n_heads, c.n_kv_heads });
    try w.print("head dim:        {d}\n", .{c.head_dim});
    try w.print("embedding dim:   {d}\n", .{c.embedding_length});
    try w.print("ffn dim:         {d}\n", .{c.feed_forward_length});
    try w.print("context length:  {d}\n", .{c.context_length});
    try w.print("vocab size:      {d}\n", .{c.vocab_size});
    // Inkling-2 has no RoPE, so its card shows no RoPE values.
    if (c.inkling == null) {
        try w.print("rope freq base:  {d}\n", .{c.rope_freq_base});
        try w.print("rope dim count:  {d}\n", .{c.rope_dim_count});
    }

    try w.print("rms-norm eps:    {e}\n", .{c.rms_norm_eps});
    try w.print("bos id:          {d}\n", .{c.bos_token_id});
    try w.print("eos id:          {d}\n", .{c.eos_token_id});

    // Print the Gated-DeltaNet shape of a card with GDN layers.
    if (c.gdn) |g| {
        try w.print("\ngated-deltanet ({s}):\n", .{c.architecture});
        try w.print("  conv_kernel:     {d}\n", .{g.conv_kernel});
        try w.print("  state_size:      {d}  (per-head state dim)\n", .{g.state_size});
        try w.print("  group_count:     {d}  (gdn heads)\n", .{g.group_count});
        try w.print("  inner_size:      {d}\n", .{g.inner_size});
        try w.print("  time_step_rank:  {d}\n", .{g.time_step_rank});
        try w.print("  full_attn_every: {d}  (full-attn layers: ", .{g.full_attention_interval});
        var li: u32 = 0;
        while (li < c.n_layers) : (li += 1) {
            if (g.isFullAttention(li)) {
                try w.print("{d} ", .{li});
            }
        }

        try w.writeAll(")\n");
    }

    if (c.inkling) |k| {
        try printInkling(w, c.n_layers, k, c.moe.?);
    }
    if (c.qwen4) |q| {
        try printQwen4(w, q, c.moe.?);
    }
}

/// Print the streams, the sparse attention, the engram, and the MoE values of a Qwen4 card.
fn printQwen4(w: *Io.Writer, q: loader.Qwen4Params, m: loader.MoeParams) !void {
    try w.writeAll("\nresidual streams (qwen4exp):\n");
    try w.print("  streams:         {d}  (mix rank: {d})\n", .{ q.streams, q.mix_rank });
    try w.print("  rope sections:   {any}  (rotated pairs)\n", .{q.rope_sections});

    const x = q.indexer;
    try w.writeAll("\nsparse attention (qwen4exp):\n");
    try w.print("  indexer:         {d} heads of {d}, one key head\n", .{ x.heads, x.key_width });
    try w.print("  budget:          {d} tokens  ({d} groups of {d}, tail {d})\n", .{
        x.budget, x.budgetGroups(), x.group, x.tail(),
    });

    const e = q.engram;
    try w.writeAll("\nengram (qwen4exp):\n");
    try w.writeAll("  layers:          ");
    var it = e.layers.iterator(.{});
    while (it.next()) |layer| {
        try w.print("{d} ", .{layer});
    }

    try w.writeAll("\n");
    try w.print("  n-grams:         2..{d}, {d} heads an order ({d} heads)\n", .{
        e.ngram_size, e.heads_per_ngram, e.heads(),
    });
    try w.print("  entry width:     {d}  (table entries: {d})\n", .{
        e.entry_width, e.tableRows(),
    });
    try w.print("  conv:            {d} taps, dilation {d}\n", .{
        e.conv_kernel, e.convDilation(),
    });
    try w.print("  eos id:          {d}  (image id: {d})\n", .{ e.eos_id, e.image_id });

    try w.writeAll("\nmixture of experts (qwen4exp):\n");
    try w.print("  experts:         {d}  (used per row: {d})\n", .{ m.experts, m.experts_used });
    try w.print("  expert ffn dim:  {d}  (shared expert: {d})\n", .{ m.expert_ffn, m.shared_ffn });
    try w.print("  router:          {t}, activation {t}\n", .{ m.router, m.activation });
}

/// Print the loop, the attention, and the MoE values of an Inkling-2 card.
fn printInkling(
    w: *Io.Writer,
    n_layers: u32,
    k: loader.InklingParams,
    m: loader.MoeParams,
) !void {
    const l = k.loop;
    try w.writeAll("\nloop (inkling2_loop):\n");
    try w.print("  core layers:     {d}..{d}  (laps: {d}, block: {d})\n", .{
        l.start, l.stop - 1, l.laps, l.block,
    });
    try w.print("  layer visits:    {d}\n", .{l.visits(n_layers)});
    try w.print("  gate rank:       {d}\n", .{l.gate_rank});

    try w.writeAll("\nattention (inkling2_loop):\n");
    try w.print("  window:          {d}  (global layers: ", .{k.sliding_window});
    var layer: u32 = 0;
    while (layer < n_layers) : (layer += 1) {
        if (k.isGlobal(layer)) {
            try w.print("{d} ", .{layer});
        }
    }

    try w.writeAll(")\n");
    try w.print("  relative bias:   rank {d}, extent {d}\n", .{ k.rel_rank, k.rel_extent });
    try w.print("  qk clip:         {d}  (relative clip: {d})\n", .{ k.qk_clip, k.rel_clip });
    try w.print("  log scale:       floor {d}, alpha {d}\n", .{
        k.log_scale_floor, k.log_scale_alpha,
    });
    try w.print("  short conv taps: {d}\n", .{k.conv_taps});
    try w.print("  logit softcap:   {d}\n", .{k.softcap});
    try w.print("  vocab rows:      {d}  (padded table rows)\n", .{k.vocab_rows});

    try w.writeAll("\nmixture of experts (inkling2_loop):\n");
    try w.print("  experts:         {d}  (used per row: {d})\n", .{ m.experts, m.experts_used });
    try w.print("  expert ffn dim:  {d}\n", .{m.expert_ffn});
    try w.print("  weights scale:   {d}\n", .{m.weights_scale});
    try w.print("  situ beta:       {d}  (linear beta: {d})\n", .{
        m.situ_beta, m.situ_linear_beta,
    });
}

fn printChatTemplate(w: *Io.Writer, template: []const u8) !void {
    try w.print("chat template ({d} bytes):\n", .{template.len});
    if (template.len == 0) {
        try w.writeAll("  (none embedded)\n");
        return;
    }

    try w.writeAll(template);
    if (template[template.len - 1] != '\n') {
        try w.writeAll("\n");
    }
}

fn dumpRaw(ctx: context.Context, path: []const u8) !void {
    var map = mmap.openReadOnlyLazy(ctx.io, path) catch |err| {
        if (err == error.ModelFileNotMapped) {
            log.err("{s}: {s}", .{ std.Io.Dir.path.basename(path), file_map.not_mapped_message });
        }

        return err;
    };
    defer map.close();

    const parsed = parser.parse(ctx.arena, map.bytes()) catch |err| {
        log.err("{s}: the GGUF file is not valid: {t}", .{ std.Io.Dir.path.basename(path), err });
        return err;
    };

    // Print the header.
    const w = &ctx.stdout.interface;

    try w.print("file:            {s}\n", .{path});
    try w.print("file size:       {d} bytes\n", .{map.bytes().len});
    try w.print("gguf version:    {d}\n", .{parsed.header.version});
    try w.print("metadata pairs:  {d}\n", .{parsed.header.metadata_kv_count});
    try w.print("tensor count:    {d}\n", .{parsed.header.tensor_count});

    // Print each metadata pair.
    try w.writeAll("\n=== metadata ===\n");
    for (parsed.metadata) |pair| {
        try w.print("  {s} = ", .{pair.key});
        try printValue(w, pair.value);
        try w.writeAll("\n");
    }

    // Print each tensor.
    try w.writeAll("\n=== tensors ===\n");
    for (parsed.tensors) |ti| {
        const type_name = std.enums.tagName(dtype.GgmlType, ti.dtype) orelse "unknown";
        try w.print("  {s:<44}  {s:<6}  [", .{ ti.name, type_name });
        for (ti.shape[0..ti.n_dims], 0..) |d, i| {
            if (i > 0) {
                try w.writeAll(", ");
            }

            try w.print("{d}", .{d});
        }

        try w.writeAll("]\n");
    }

    try w.flush();
}

/// One-line preview of a parsed metadata value. A big array prints its length and a few elements.
fn printValue(w: *std.Io.Writer, v: parser.Value) !void {
    switch (v) {
        .u8_val => |x| try w.print("{d} (u8)", .{x}),
        .i8_val => |x| try w.print("{d} (i8)", .{x}),
        .u16_val => |x| try w.print("{d} (u16)", .{x}),
        .i16_val => |x| try w.print("{d} (i16)", .{x}),
        .u32_val => |x| try w.print("{d} (u32)", .{x}),
        .i32_val => |x| try w.print("{d} (i32)", .{x}),
        .u64_val => |x| try w.print("{d} (u64)", .{x}),
        .i64_val => |x| try w.print("{d} (i64)", .{x}),
        .f32_val => |x| try w.print("{d} (f32)", .{x}),
        .f64_val => |x| try w.print("{d} (f64)", .{x}),
        .bool_val => |x| try w.print("{} (bool)", .{x}),
        .string => |s| {
            if (s.len <= 96) {
                try w.print("\"{s}\" (string)", .{s});
            } else {
                try w.print("\"{s}...\" (string, {d} bytes)", .{ s[0..96], s.len });
            }
        },
        .array => |a| try printArray(w, a),
    }
}

fn printArray(w: *std.Io.Writer, a: parser.Array) !void {
    switch (a) {
        .strings => |s| {
            try w.print("[{d} strings]", .{s.len});
            if (s.len > 0) {
                const e = s[0];
                try w.print(" e.g. \"{s}\"", .{e[0..@min(e.len, 24)]});
            }
        },
        inline else => |slice| {
            try w.print("[{d} x {s}]", .{ slice.len, @typeName(@TypeOf(slice)) });
            const n = @min(slice.len, 16);
            if (n > 0) {
                try w.writeAll(" {");
                for (slice[0..n], 0..) |e, i| {
                    if (i > 0) {
                        try w.writeAll(", ");
                    }

                    try w.print("{any}", .{e});
                }

                if (slice.len > n) {
                    try w.writeAll(", ...");
                }

                try w.writeAll("}");
            }
        },
    }
}

/// Split a GGUF tensor name `blk.<n>.<role>` into its layer index and role. A model-level tensor
/// gives null.
fn parseBlock(name: []const u8) ?BlockRef {
    if (!std.mem.startsWith(u8, name, "blk.")) return null;

    const rest = name["blk.".len..];
    const dot = std.mem.findScalar(u8, rest, '.') orelse return null;
    const layer = std.fmt.parseInt(u32, rest[0..dot], 10) catch return null;
    return .{ .layer = layer, .role = rest[dot + 1 ..] };
}

/// Print the non-layer tensors, then one entry per distinct layer type with its block indices.
/// Two layers share a type when their sorted tensor roles match.
fn printTensorStructure(w: *std.Io.Writer, arena: Allocator, loaded: *const loader.Loaded) !void {
    const tensors = loaded.tensors;
    const n_layers: usize = loaded.card.n_layers;

    // Print the tensors outside the blocks.
    try w.print("tensors:         {d}\n", .{tensors.len});

    try w.writeAll("\npre-block weights (embedding):\n");
    try printGlobals(w, tensors, true);
    try w.writeAll("\npost-block weights (final norm + output head):\n");
    try printGlobals(w, tensors, false);

    // Bucket each block's tensors by layer index, and sort the roles.
    const per_layer = try arena.alloc(std.ArrayList(RoleRef), n_layers);
    for (per_layer) |*r| {
        r.* = .empty;
    }

    for (tensors) |ref| {
        const b = parseBlock(ref.name) orelse continue;
        if (b.layer < n_layers) {
            try per_layer[b.layer].append(arena, .{ .role = b.role, .tensor = ref.tensor });
        }
    }

    // Sorted roles keep a quantizer that reorders a few blocks from splitting a layer type.
    for (per_layer) |*r| {
        std.mem.sort(RoleRef, r.items, {}, roleLess);
    }

    // Print one entry per layer type.
    const roles_of = try arena.alloc([]const RoleRef, n_layers);
    for (roles_of, per_layer) |*roles, list| {
        roles.* = list.items;
    }

    try w.writeAll("\nper-layer weights (grouped by layer type):\n");
    for (try layerTypes(arena, roles_of)) |members| {
        const roles = roles_of[members[0]];
        try w.print("\n  type: {d} weights x {d} layer{s} (blk ", .{
            roles.len,
            members.len,
            if (members.len == 1) "" else "s",
        });
        try printIndexRanges(w, members);
        try w.writeAll("):\n");
        for (roles) |rr| {
            try printTensorLine(w, rr.role, rr.tensor);
        }
    }

    try printNextTokenBlocks(w, tensors, n_layers);
}

/// Print the tensors of the blocks past the trunk, which no trunk layer type lists.
fn printNextTokenBlocks(
    w: *std.Io.Writer,
    tensors: []const loader.TensorRef,
    n_layers: usize,
) !void {
    var n: usize = 0;
    for (tensors) |ref| {
        const b = parseBlock(ref.name) orelse continue;
        if (b.layer < n_layers) continue;

        if (n == 0) {
            try w.writeAll("\nnext-token weights (blocks past the trunk):\n");
        }

        try printTensorLine(w, ref.name, ref.tensor);
        n += 1;
    }
}

/// Print the non-block tensors. `embedding` selects the input side (`token_embd*`) over the output.
fn printGlobals(w: *std.Io.Writer, tensors: []const loader.TensorRef, embedding: bool) !void {
    var n: usize = 0;
    for (tensors) |ref| {
        if (parseBlock(ref.name) != null) continue;

        const is_embd = std.mem.startsWith(u8, ref.name, "token_embd");
        if (is_embd != embedding) continue;

        try printTensorLine(w, ref.name, ref.tensor);
        n += 1;
    }

    if (n == 0) {
        try w.writeAll("  (none)\n");
    }
}

fn roleLess(_: void, a: RoleRef, b: RoleRef) bool {
    return std.mem.order(u8, a.role, b.role) == .lt;
}

/// The layer types of `roles_of`, each as its sorted layer indices, in the order of the first
/// layer of each type. A layer with no role has no type.
fn layerTypes(arena: Allocator, roles_of: []const []const RoleRef) ![]const []const u32 {
    const n_layers = roles_of.len;
    const sigs = try arena.alloc([]const u8, n_layers);
    for (sigs, roles_of) |*sig, roles| {
        sig.* = try signatureOf(arena, roles);
    }

    var types: std.ArrayList([]const u32) = .empty;
    const done = try arena.alloc(bool, n_layers);
    @memset(done, false);
    for (0..n_layers) |i| {
        if (done[i]) continue;
        done[i] = true;
        if (roles_of[i].len == 0) continue;

        var members: std.ArrayList(u32) = .empty;
        try members.append(arena, @intCast(i));
        for (i + 1..n_layers) |j| {
            if (!done[j] and std.mem.eql(u8, sigs[j], sigs[i])) {
                try members.append(arena, @intCast(j));
                done[j] = true;
            }
        }
        try types.append(arena, members.items);
    }

    return types.items;
}

/// The roles of a layer with the type of each. A file can give one role another type in some
/// layers, and each such set of types is a layer type of its own.
fn signatureOf(arena: Allocator, roles: []const RoleRef) ![]const u8 {
    var sig: std.ArrayList(u8) = .empty;
    for (roles) |rr| {
        try sig.appendSlice(arena, rr.role);
        try sig.append(arena, ':');
        try sig.appendSlice(arena, &std.mem.toBytes(@intFromEnum(rr.tensor.dtype)));
        try sig.append(arena, '|');
    }

    return sig.items;
}

/// Render a sorted index list as compact ranges: 0,1,2,3 -> "0-3", and 0,1,3 -> "0-1,3".
fn printIndexRanges(w: *std.Io.Writer, idx: []const u32) !void {
    var k: usize = 0;
    var first = true;
    while (k < idx.len) {
        const start = idx[k];
        var end = start;
        while (k + 1 < idx.len and idx[k + 1] == end + 1) {
            k += 1;
            end = idx[k];
        }

        if (!first) {
            try w.writeAll(",");
        }

        first = false;
        if (start == end) {
            try w.print("{d}", .{start});
        } else {
            try w.print("{d}-{d}", .{ start, end });
        }

        k += 1;
    }
}

fn printTensorLine(w: *std.Io.Writer, label: []const u8, t: Tensor) !void {
    const type_name = std.enums.tagName(dtype.GgmlType, t.dtype) orelse "unknown";
    try w.print("  {s:<24} {s:<5} ", .{ label, type_name });
    try printShape(w, t);
    try w.writeAll("\n");
}

fn printShape(w: *std.Io.Writer, t: Tensor) !void {
    try w.writeAll("[");
    for (t.shape[0..t.n_dims], 0..) |d, i| {
        if (i > 0) {
            try w.writeAll(", ");
        }

        try w.print("{d}", .{d});
    }

    try w.writeAll("]");
}

// -- tests ------------------------------------------------------------------

test "parseBlock splits blk.<n>.<role> and rejects non-block names" {
    const b = parseBlock("blk.7.attn_q.weight") orelse return error.TestUnexpectedNull;
    try std.testing.expectEqual(@as(u32, 7), b.layer);
    try std.testing.expectEqualStrings("attn_q.weight", b.role);
    try std.testing.expect(parseBlock("token_embd.weight") == null);
    try std.testing.expect(parseBlock("output.weight") == null);
    try std.testing.expect(parseBlock("blk.x.weight") == null); // non-numeric index
}

test "layerTypes: two layers with one role set and two types are two layer types" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const q4: Tensor = .{
        .dtype = .q4_k,
        .n_dims = 1,
        .shape = @splat(1),
        .byte_stride = @splat(0),
        .data = &.{},
    };
    var q5 = q4;
    q5.dtype = .q5_k;
    const role = "ffn_down_exps.weight";
    const low = [_]RoleRef{.{ .role = role, .tensor = q4 }};
    const high = [_]RoleRef{.{ .role = role, .tensor = q5 }};

    const types = try layerTypes(arena, &.{ &low, &low, &high, &.{}, &high });
    try std.testing.expectEqual(@as(usize, 2), types.len);
    try std.testing.expectEqualSlices(u32, &.{ 0, 1 }, types[0]);
    try std.testing.expectEqualSlices(u32, &.{ 2, 4 }, types[1]);
}
