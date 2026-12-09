//! The expert frames on the device: the frame store, its boot fill, the exchanges of a step, and
//! the frame form of the grouped expert linears.
//!
//! Value independence. The frame table changes where a kernel reads an expert, never what it
//! reads. So the outputs of the frame form must equal the outputs of the resident kernels bit for
//! bit, for every count of device frames and after every exchange. The resident kernels run the
//! same weights from a plane weight and a Q2_0 weight.
//!
//! Scrub. After each step the store reads every frame and the device table back. Frame f must
//! hold the bytes of the expert that the table of the control unit names for f.
//!
//! Bed. Three layers of 8 experts: IQ2_XXS gate-up matrices, and IQ4_NL, Q2_0, and IQ4_NL down
//! matrices. So a frame holds 5 parts of 5 sizes, the layers have two frame sizes, and two layers
//! share the spare frames of one size class.
//!
//! Software device. It has one memory type, so it cannot tell the memory of the two tiers apart.
//! The tiers are still two buffers with other bytes, so a wrong tier or a wrong index reads the
//! weights of another expert.
//!
//! Skips. Each test returns `error.SkipZigTest` when no Vulkan device is reachable.

const std = @import("std");
const zigferencer = @import("zigferencer");
const vulkan_device = @import("vulkan_device.zig");

const kernels = zigferencer.ops_vulkan;
const moe = zigferencer.moe;
const limits = zigferencer.limits;
const loader = zigferencer.loader;
const expert_frames = zigferencer.expert_frames;
const frame_store = zigferencer.frame_store;
const upload = zigferencer.inkling_upload;
const test_gguf = zigferencer.test_gguf;
const Context = zigferencer.vulkan_ctx.Context;

const Allocator = std.mem.Allocator;
const ExpertFrames = expert_frames.ExpertFrames;
const FrameStore = frame_store.FrameStore;
const LinearGroup = kernels.LinearGroup;
// The test modules hold no Vulkan binding, so the handle types come from the kernel layer.
const View = @FieldType(LinearGroup.FrameWeight, "table");
const CommandBuffer = @FieldType(kernels.OneShot, "cmd_buffer");
const DescriptorSet = @FieldType(kernels.OneShot, "desc_set");
const testing = std.testing;

// -- constants --------------------------------------------------------------

const experts: u32 = 8;
const used: u32 = 3;
const d: u32 = 256;
const ffn: u32 = 64;
/// The rows of the widest step. They pass the rows of the widest blob, so an expert that each row
/// picks runs in two chunks.
const rows_max: u32 = LinearGroup.rows_max + 2;
/// The rows of a random step: each count takes another blob and another count of units ahead.
const rows_random_max: u32 = 4;
const situ_beta: f32 = 4;
const situ_linear_beta: f32 = 25;

const Down = enum { iq4_nl, q2_0 };
const layer_downs = [_]Down{ .iq4_nl, .q2_0, .iq4_nl };
const n_layers = layer_downs.len;
const gate_up_parts = 3;
const frame_parts = 5;

/// The seeds of the exchange property. A failure prints its seed.
const exchange_seeds = [_]u64{ 0x0E7F_B001, 0x0E7F_B002, 0x0E7F_B003, 0x0E7F_B004 };
const exchange_steps = 10;

// -- fixtures ---------------------------------------------------------------

/// A context at a stable address: the kernels keep a pointer to it.
fn openContext(arena: Allocator) !*Context {
    const ctx = try arena.create(Context);
    ctx.* = try vulkan_device.openContext(arena);
    return ctx;
}

/// Fill a random weight of blocks of `block_bytes`: an f16 scale in [0.005, 0.025) and random
/// code bytes.
fn fillWeight(r: std.Random, block_bytes: usize, bytes: []u8) void {
    std.debug.assert(bytes.len % block_bytes == 0);
    r.bytes(bytes);
    for (0..bytes.len / block_bytes) |b| {
        const scale: f16 = @floatCast(0.005 + 0.02 * r.float(f32));
        std.mem.writeInt(u16, bytes[b * block_bytes ..][0..2], @bitCast(scale), .little);
    }
}

/// The weights of the bed: the file bytes of each matrix, and the parts of every expert.
const Weights = struct {
    gate_up: [n_layers][]u8,
    down: [n_layers][]u8,
    strides: [n_layers][frame_parts]u64,
    /// `parts[layer][part]` holds the part of expert e at `e * stride`.
    parts: [n_layers][frame_parts][]u8,

    fn init(arena: Allocator, seed: u64) !Weights {
        var prng: std.Random.DefaultPrng = .init(seed);
        const r = prng.random();
        var w: Weights = undefined;
        for (layer_downs, 0..) |down, layer| {
            const gate_up_expert = 2 * ffn * (d / 256) * 66;
            w.gate_up[layer] = try arena.alloc(u8, experts * gate_up_expert);
            fillWeight(r, 66, w.gate_up[layer]);
            const down_block: usize = if (down == .iq4_nl) 18 else kernels.q2_0_block_bytes;
            const down_values: usize = if (down == .iq4_nl) 32 else 64;
            const down_expert = d * (ffn / down_values) * down_block;
            w.down[layer] = try arena.alloc(u8, experts * down_expert);
            fillWeight(r, down_block, w.down[layer]);

            const gate_up_blocks = 2 * ffn * (d / 256);
            const down_blocks = d * (ffn / down_values);
            w.strides[layer] = .{
                gate_up_blocks * 2,
                gate_up_blocks * 32,
                gate_up_blocks * 32,
                down_blocks * 2,
                down_blocks * 16,
            };
            for (&w.parts[layer], w.strides[layer]) |*bytes, stride| {
                bytes.* = try arena.alloc(u8, experts * stride);
            }

            for (0..experts) |e| {
                var outs: [frame_parts][]u8 = undefined;
                for (&outs, w.parts[layer], w.strides[layer]) |*out, bytes, stride| {
                    out.* = bytes[e * stride ..][0..stride];
                }

                const gu = w.gate_up[layer][e * gate_up_expert ..][0..gate_up_expert];
                kernels.splitPlanes(.iq2_xxs, gu, outs[0..gate_up_parts]);
                const dn = w.down[layer][e * down_expert ..][0..down_expert];
                switch (down) {
                    .iq4_nl => kernels.splitPlanes(.iq4_nl, dn, outs[gate_up_parts..]),
                    .q2_0 => kernels.splitQ20(dn, ffn, d, outs[3], outs[4]),
                }
            }
        }

        return w;
    }

    /// The source of `FrameStore.scrub`.
    pub fn part(self: *const Weights, layer: u32, p: u32, expert: u32) []const u8 {
        const stride = self.strides[layer][p];
        return self.parts[layer][p][expert * stride ..][0..stride];
    }

    fn frameBytes(self: *const Weights, layer: usize) u64 {
        var total: u64 = 0;
        for (self.strides[layer]) |stride| {
            total += stride;
        }

        return total;
    }
};

/// The byte budgets that give exactly `dev` device frames and the other experts host frames.
fn budgetOf(
    w: *const Weights,
    dev: u32,
    spare: u32,
    buf: *[n_layers]u64,
) expert_frames.FrameBudgetInput {
    var row_bytes: u64 = 0;
    var class_bytes: u64 = 0;
    for (buf, 0..) |*b, layer| {
        b.* = w.frameBytes(layer);
        row_bytes += b.*;
        if (std.mem.indexOfScalar(u64, buf[0..layer], b.*) == null) {
            class_bytes += b.*;
        }
    }

    return .{
        .frame_bytes = buf,
        .experts = experts,
        .device_bytes = spare * class_bytes + dev * row_bytes,
        .host_bytes = (experts - dev) * row_bytes,
        .spare_frames = spare,
        .protocol = .read_through,
        .row_picks = used,
    };
}

/// A store with its tables, filled and booted.
const Bed = struct {
    gpa: Allocator,
    store: FrameStore,
    tables: [n_layers]ExpertFrames,

    fn init(gpa: Allocator, ctx: *const Context, w: *const Weights, dev: u32, spare: u32) !Bed {
        var frame_bytes: [n_layers]u64 = undefined;
        const plan = try frame_store.planOrRefuse(budgetOf(w, dev, spare, &frame_bytes));
        try testing.expectEqual(dev, plan.dev);
        try testing.expectEqual(experts - dev, plan.host);

        var strides: [n_layers][]const u64 = undefined;
        for (&strides, &w.strides) |*s, *layer| {
            s.* = layer;
        }

        var bed: Bed = .{
            .gpa = gpa,
            .store = try .init(gpa, ctx, .{
                .experts = experts,
                .plan = plan,
                .spare_frames = spare,
                .layers = &strides,
                // A small stage, so the boot fill takes several flushes.
                .stage_bytes = 3 * 8192,
            }),
            .tables = undefined,
        };
        errdefer bed.store.deinit();
        var made: usize = 0;
        errdefer for (bed.tables[0..made]) |*t| t.deinit(gpa);
        while (made < n_layers) : (made += 1) {
            bed.tables[made] = try .init(gpa, .{
                .experts = experts,
                .frames = experts,
                .dev = dev,
                .protocol = .read_through,
                // Each host pick is admitted, so each step with a host pick exchanges.
                .policy = .{ .key_rule = .recency, .margin = 0 },
                .exchange_budget = spare,
                .row_picks = used,
            });
        }

        for (0..n_layers) |layer| {
            for (0..frame_parts) |p| {
                for (0..experts) |e| {
                    const bytes = w.part(@intCast(layer), @intCast(p), @intCast(e));
                    const table = &bed.tables[layer];
                    try bed.store.fill(@intCast(layer), table, @intCast(p), @intCast(e), bytes);
                }
            }
        }

        try bed.store.finishFill(&bed.tables);
        return bed;
    }

    fn deinit(self: *Bed) void {
        for (&self.tables) |*t| {
            t.deinit(self.gpa);
        }

        self.store.deinit();
    }

    fn expectClean(self: *Bed, w: *const Weights) !void {
        const found = try self.store.scrub(&self.tables, w);
        try testing.expectEqual(@as(u32, 0), found.table_words_bad);
        try testing.expectEqual(@as(u32, 0), found.frame_parts_bad);
    }

    /// The frame weight of one matrix of `layer`.
    fn weight(self: *const Bed, layer: u32, gate_up: bool) LinearGroup.FrameWeight {
        const first: u32 = if (gate_up) 0 else gate_up_parts;
        const n: u32 = if (gate_up) gate_up_parts else frame_parts - gate_up_parts;
        var fw: LinearGroup.FrameWeight = .{
            .device = undefined, // the entries past `n` bind nothing
            .host = undefined,
            .table = self.store.tableView(layer),
            .in_features = if (gate_up) d else ffn,
            .rows = experts * (if (gate_up) 2 * ffn else d),
        };
        for (0..n) |i| {
            const views = self.store.partViews(layer, first + @as(u32, @intCast(i)));
            fw.device[i] = views.device;
            fw.host[i] = views.host;
        }

        return fw;
    }
};

/// The frame kernels and the resident kernels of the bed.
const Kernels = struct {
    gate_up: LinearGroup,
    down_iq4: LinearGroup,
    down_q2: LinearGroup,
    gate_up_resident: LinearGroup,
    down_iq4_resident: LinearGroup,
    down_q2_resident: LinearGroup,

    fn init(ctx: *const Context) !Kernels {
        var k: Kernels = undefined;
        k.gate_up = try .init(ctx, .iq2_xxs_situ_frames);
        errdefer k.gate_up.deinit();
        k.down_iq4 = try .init(ctx, .iq4_nl_frames);
        errdefer k.down_iq4.deinit();
        k.down_q2 = try .init(ctx, .q2_0_frames);
        errdefer k.down_q2.deinit();
        k.gate_up_resident = try .init(ctx, .iq2_xxs_situ);
        errdefer k.gate_up_resident.deinit();
        k.down_iq4_resident = try .init(ctx, .iq4_nl);
        errdefer k.down_iq4_resident.deinit();
        k.down_q2_resident = try .init(ctx, .q2_0);
        return k;
    }

    fn deinit(self: *Kernels) void {
        self.down_q2_resident.deinit();
        self.down_iq4_resident.deinit();
        self.gate_up_resident.deinit();
        self.down_q2.deinit();
        self.down_iq4.deinit();
        self.gate_up.deinit();
    }

    fn frames(self: *const Kernels, layer: u32, gate_up: bool) *const LinearGroup {
        if (gate_up) return &self.gate_up;

        return switch (layer_downs[layer]) {
            .iq4_nl => &self.down_iq4,
            .q2_0 => &self.down_q2,
        };
    }

    fn resident(self: *const Kernels, layer: u32, gate_up: bool) *const LinearGroup {
        if (gate_up) return &self.gate_up_resident;

        return switch (layer_downs[layer]) {
            .iq4_nl => &self.down_iq4_resident,
            .q2_0 => &self.down_q2_resident,
        };
    }
};

/// The resident weights of every layer: the reference of each frame run.
const Resident = struct {
    gate_up: [n_layers]kernels.PlaneWeight,
    down_planes: [n_layers]?kernels.PlaneWeight,
    down_q2: [n_layers]?kernels.Q80Weight,

    fn init(ctx: *const Context, w: *const Weights) !Resident {
        var res: Resident = .{
            .gate_up = undefined,
            .down_planes = @splat(null),
            .down_q2 = @splat(null),
        };
        var made: usize = 0;
        errdefer res.deinitFirst(made);
        while (made < n_layers) : (made += 1) {
            const gu = w.gate_up[made];
            res.gate_up[made] = try .initOwned(ctx, .iq2_xxs, gu, d, experts * 2 * ffn);
            errdefer res.gate_up[made].deinit();
            switch (layer_downs[made]) {
                .iq4_nl => res.down_planes[made] =
                    try .initOwned(ctx, .iq4_nl, w.down[made], ffn, experts * d),
                .q2_0 => res.down_q2[made] = try .initQ20(ctx, w.down[made], ffn, experts * d),
            }
        }

        return res;
    }

    fn deinitFirst(self: *Resident, n: usize) void {
        for (0..n) |layer| {
            if (self.down_q2[layer]) |*q| {
                q.deinit();
            }
            if (self.down_planes[layer]) |*p| {
                p.deinit();
            }
            self.gate_up[layer].deinit();
        }
    }

    fn deinit(self: *Resident) void {
        self.deinitFirst(n_layers);
    }

    fn weight(self: *const Resident, layer: u32, gate_up: bool) LinearGroup.Weight {
        if (gate_up) return .{ .planes = &self.gate_up[layer] };
        if (self.down_planes[layer]) |*p| return .{ .planes = p };

        return .{ .q2_0 = &self.down_q2[layer].? };
    }
};

/// One dispatch of one matrix of one layer: the picks of each row, the input rows, and the group
/// arrays of the CPU.
const Step = struct {
    layer: u32,
    gate_up: bool,
    rows: u32,
    ids: [rows_max * used]u32,
    input: [rows_max * used * d]f32,
    offsets: [experts + 1]u32,
    order: [rows_max * used]u32,
    used_list: [experts + 1]u32,

    /// A step of 1 to `rows_random_max` rows with random picks.
    fn random(r: std.Random, layer: u32, gate_up: bool) Step {
        return build(r, layer, gate_up, 1 + r.uintLessThan(u32, rows_random_max), null);
    }

    /// A step of `rows_max` rows that all pick `hot`, so `hot` runs in two chunks.
    fn chunked(r: std.Random, layer: u32, gate_up: bool, hot: u32) Step {
        return build(r, layer, gate_up, rows_max, hot);
    }

    fn build(r: std.Random, layer: u32, gate_up: bool, rows: u32, hot: ?u32) Step {
        var step: Step = undefined;
        step.layer = layer;
        step.gate_up = gate_up;
        step.rows = rows;
        for (0..step.rows) |row| {
            const row_ids = step.ids[row * used ..][0..used];
            for (row_ids, 0..) |*id, i| {
                pick: while (true) {
                    const drawn = r.uintLessThan(u32, experts);
                    id.* = if (i == 0) hot orelse drawn else drawn;
                    for (row_ids[0..i]) |other| {
                        if (other == id.*) continue :pick;
                    }
                    break;
                }
            }
        }

        for (&step.input) |*x| {
            x.* = r.float(f32) * 2 - 1;
        }

        const ids = step.ids[0 .. step.rows * used];
        const groups: moe.ExpertGroups = .init(ids, &step.offsets, step.order[0..ids.len]);
        @memset(&step.used_list, 0);
        var count: u32 = 0;
        for (0..experts) |e| {
            if (groups.pairs(@intCast(e)).len == 0) continue;

            step.used_list[1 + count] = @intCast(e);
            count += 1;
        }

        step.used_list[0] = count;
        return step;
    }

    fn picks(self: *const Step) []const u32 {
        return self.ids[0 .. self.rows * used];
    }

    /// The input rows: one per step row for the gate-up, one per pair for the down.
    fn inputRows(self: *const Step) []const f32 {
        const k: usize = if (self.gate_up) d else ffn;
        const n: usize = if (self.gate_up) self.rows else self.rows * used;
        return self.input[0 .. n * k];
    }

    /// The f32 values of the output: the SiTU acts of the gate-up, or the down rows.
    fn outLen(self: *const Step) usize {
        const width: usize = if (self.gate_up) ffn else d;
        return @as(usize, self.rows) * used * width;
    }

    fn shape(self: *const Step) LinearGroup.Shape {
        return .{
            .k = if (self.gate_up) d else ffn,
            .n = if (self.gate_up) 2 * ffn else d,
            .experts = experts,
            .rows = self.rows,
            .used = used,
            .pair_div = if (self.gate_up) used else 1,
            .beta = situ_beta,
            .linear_beta = situ_linear_beta,
        };
    }
};

const Out = [rows_max * used * d]f32;

/// Run `step` on `kernel` over `weight` in a submit of its own.
fn runStep(
    kernel: *const LinearGroup,
    weight: LinearGroup.Weight,
    step: *const Step,
    out: *Out,
) !void {
    const got = out[0..step.outLen()];
    @memset(got, std.math.nan(f32));
    const ids = step.picks();
    try kernel.runOneShot(
        weight,
        step.inputRows(),
        &step.offsets,
        step.order[0..ids.len],
        &step.used_list,
        step.shape(),
        got,
    );
}

/// The prologue of `plan` and then the dispatch of `step`, in one command buffer, as a runner
/// records a step. Returns the refusal of `recordPlan`, or null. The dispatch runs in both cases.
fn runStepWithPlan(
    ctx: *const Context,
    bed: *Bed,
    kernel: *const LinearGroup,
    plan: expert_frames.Plan,
    step: *const Step,
    out: *Out,
) !?expert_frames.RecordError {
    const fw = bed.weight(step.layer, step.gate_up);
    const views = kernel.quant.weightViews();
    const ids = step.picks();
    const got = out[0..step.outLen()];
    @memset(got, std.math.nan(f32));

    const host_bytes = [_][]const u8{
        std.mem.sliceAsBytes(step.inputRows()),
        std.mem.sliceAsBytes(got),
        std.mem.sliceAsBytes(step.offsets[0..]),
        std.mem.sliceAsBytes(step.order[0..ids.len]),
        std.mem.sliceAsBytes(step.used_list[0..]),
    };
    var buffers: [host_bytes.len]kernels.HostBuffer = @splat(.{ .ctx = ctx });
    defer if (kernels.drainStaging(ctx)) for (&buffers) |*b| {
        b.deinit();
    };
    var host: [host_bytes.len]View = undefined;
    for (&buffers, host_bytes, &host) |*buffer, bytes, *view| {
        try buffer.ensure(bytes.len);
        @memcpy(buffer.sliceTyped(u8, bytes.len), bytes);
        view.* = .{ .buffer = buffer.buffer, .offset = 0, .range = bytes.len };
    }

    // The binding order of a frame quant: the resident bindings, the host parts, the table.
    var infos: [LinearGroup.bindings_max]View = undefined;
    var at: usize = 0;
    infos[at] = host[0];
    at += 1;
    @memcpy(infos[at..][0..views], fw.device[0..views]);
    at += views;
    @memcpy(infos[at..][0..4], host[1..5]);
    at += 4;
    if (kernel.tableView()) |view| {
        infos[at] = view;
        at += 1;
    }
    @memcpy(infos[at..][0..views], fw.host[0..views]);
    at += views;
    infos[at] = fw.table;
    at += 1;
    try testing.expectEqual(@as(usize, kernel.quant.bindings()), at);

    const pool = try kernels.createSingleSetPool(ctx, @intCast(at));
    defer if (kernels.drainStaging(ctx)) ctx.vkd.destroyDescriptorPool(ctx.device, pool, null);
    const set = try kernels.allocateOneSet(ctx, pool, kernel.setLayout());
    kernels.updateStorageBindings(ctx, set, infos[0..at]);

    const Rec = struct {
        bed: *Bed,
        kernel: *const LinearGroup,
        plan: expert_frames.Plan,
        step: *const Step,
        set: DescriptorSet,
        refusal: *?expert_frames.RecordError,

        pub fn record(r: @This(), cb: CommandBuffer) kernels.Recorded {
            const layer = r.step.layer;
            const table = &r.bed.tables[layer];
            r.refusal.* = if (r.bed.store.recordPlan(cb, layer, table, r.plan)) null else |e| e;
            r.kernel.recordInto(cb, r.set, r.step.shape());
            return .{};
        }
    };
    var refusal: ?expert_frames.RecordError = null;
    try kernels.submitOnce(ctx, .dispatch, Rec{
        .bed = bed,
        .kernel = kernel,
        .plan = plan,
        .step = step,
        .set = set,
        .refusal = &refusal,
    });
    @memcpy(std.mem.sliceAsBytes(got), buffers[1].sliceTyped(u8, 4 * got.len));
    return refusal;
}

fn expectSameBits(want: []const f32, got: []const f32) !void {
    try testing.expectEqualSlices(
        u32,
        @as([]const u32, @ptrCast(want)),
        @as([]const u32, @ptrCast(got)),
    );
    for (got) |x| {
        try testing.expect(!std.math.isNan(x));
    }
}

// -- tests ------------------------------------------------------------------

test "a part of one expert is its range of the resident view" {
    // The resident upload splits a whole tensor. A frame takes the split of one expert.
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const w: Weights = try .init(arena, 0x0E7F_C001);

    for (layer_downs, 0..) |down, layer| {
        var whole: [frame_parts][]u8 = undefined;
        for (&whole, w.strides[layer]) |*out, stride| {
            out.* = try arena.alloc(u8, experts * stride);
        }

        kernels.splitPlanes(.iq2_xxs, w.gate_up[layer], whole[0..gate_up_parts]);
        switch (down) {
            .iq4_nl => kernels.splitPlanes(.iq4_nl, w.down[layer], whole[gate_up_parts..]),
            .q2_0 => kernels.splitQ20(w.down[layer], ffn, experts * d, whole[3], whole[4]),
        }
        for (whole, w.parts[layer]) |resident, parts| {
            try testing.expectEqualSlices(u8, resident, parts);
        }
    }
}

test "frames: the bits of the resident kernels at every count of device frames" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const ctx = try openContext(arena);
    defer ctx.deinit();
    const gpa = testing.allocator;

    const w: Weights = try .init(arena, 0x0E7F_C002);
    var k: Kernels = try .init(ctx);
    defer k.deinit();
    var resident: Resident = try .init(ctx, &w);
    defer resident.deinit();

    var prng: std.Random.DefaultPrng = .init(0x0E7F_C003);
    const r = prng.random();
    const want = try arena.create(Out);
    const got = try arena.create(Out);

    // Every expert on the device, the picks of one row on the device, and no device frame.
    for ([_]u32{ experts, used, 0 }) |dev| {
        var bed: Bed = try .init(gpa, ctx, &w, dev, 2);
        defer bed.deinit();
        try bed.expectClean(&w);

        for (0..n_layers) |layer_index| {
            const layer: u32 = @intCast(layer_index);
            for ([_]bool{ true, false }) |gate_up| {
                // Expert 1 is a device expert at 3 device frames, and expert 6 is a host expert.
                const steps = [_]Step{
                    .random(r, layer, gate_up),
                    .chunked(r, layer, gate_up, 1),
                    .chunked(r, layer, gate_up, 6),
                };
                for (&steps) |*s| {
                    const reference = resident.weight(layer, gate_up);
                    try runStep(k.resident(layer, gate_up), reference, s, want);
                    const fw = bed.weight(layer, gate_up);
                    try runStep(k.frames(layer, gate_up), .{ .frames = &fw }, s, got);
                    try expectSameBits(want[0..s.outLen()], got[0..s.outLen()]);
                }
            }
        }
    }
}

/// What one run of `checkExchanges` did.
const Run = struct { exchanges: u64, host_reads: u64, dropped: u32, stale: u32 };

/// Random steps on a bed with exchanges: the prologue and the dispatch share a command buffer.
/// Some recordings are dropped, and some plans are stale. Returns the exchanges and the host
/// reads of the run.
fn checkExchanges(
    ctx: *const Context,
    gpa: Allocator,
    k: *const Kernels,
    resident: *const Resident,
    w: *const Weights,
    seed: u64,
) !Run {
    var prng: std.Random.DefaultPrng = .init(seed);
    const r = prng.random();
    const dev = 1 + r.uintLessThan(u32, experts - 1);
    const spare = 1 + r.uintLessThan(u32, 3);
    var bed: Bed = try .init(gpa, ctx, w, dev, spare);
    defer bed.deinit();

    const want = try gpa.create(Out);
    defer gpa.destroy(want);
    const got = try gpa.create(Out);
    defer gpa.destroy(got);
    const step = try gpa.create(Step);
    defer gpa.destroy(step);

    var host_reads: u64 = 0;
    var dropped: u32 = 0;
    var stale: u32 = 0;
    var pairs: [experts]expert_frames.Pair = undefined;
    var union_buf: [rows_max * used]u32 = undefined;
    for (0..exchange_steps) |_| {
        const layer = r.uintLessThan(u32, n_layers);
        const gate_up = r.boolean();
        step.* = .random(r, layer, gate_up);
        const table = &bed.tables[layer];
        const picks = expert_frames.unionOf(step.picks(), &union_buf);
        table.touch(picks);
        var plan = table.planExchanges(picks, &pairs);

        const action = r.uintLessThan(u8, 5);
        if (action == 0) {
            // A recording that never runs: the device and the table must not move.
            const cb = try kernels.allocateOnePrimaryCmdBuffer(ctx);
            const cbs = [_]CommandBuffer{cb};
            defer ctx.vkd.freeCommandBuffers(ctx.device, ctx.command_pool, &cbs);
            try ctx.vkd.beginCommandBuffer(cb, &.{});
            try bed.store.recordPlan(cb, layer, table, plan);
            try ctx.vkd.endCommandBuffer(cb);
            table.invalidate();
            dropped += 1;
            try bed.expectClean(w);
            // The dropped plan is now a plan of another epoch.
            if (r.boolean()) {
                plan = table.planExchanges(picks, &pairs);
            } else {
                stale += 1;
            }
        }

        const fresh = plan.epoch == table.epoch;
        const reference = resident.weight(layer, gate_up);
        try runStep(k.resident(layer, gate_up), reference, step, want);
        const refusal = try runStepWithPlan(ctx, &bed, k.frames(layer, gate_up), plan, step, got);
        if (fresh) {
            try testing.expectEqual(@as(?expert_frames.RecordError, null), refusal);
            try table.submit();
        } else {
            try testing.expectEqual(@as(?expert_frames.RecordError, error.StalePlan), refusal);
            try testing.expect(!table.pending.held);
        }

        // The dispatch ran after the prologue, so it read the table of the plan.
        host_reads += table.misses(picks);
        try expectSameBits(want[0..step.outLen()], got[0..step.outLen()]);
        try bed.expectClean(w);
    }

    var exchanges: u64 = 0;
    for (bed.tables) |t| {
        exchanges += t.counters.exchanges;
    }

    return .{
        .exchanges = exchanges,
        .host_reads = host_reads,
        .dropped = dropped,
        .stale = stale,
    };
}

test "frames: random checked exchanges keep the bits, the frames, and the device table" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const ctx = try openContext(arena);
    defer ctx.deinit();

    const w: Weights = try .init(arena, 0x0E7F_C004);
    var k: Kernels = try .init(ctx);
    defer k.deinit();
    var resident: Resident = try .init(ctx, &w);
    defer resident.deinit();

    var exchanges: u64 = 0;
    var host_reads: u64 = 0;
    var dropped: u32 = 0;
    var stale: u32 = 0;
    for (exchange_seeds) |seed| {
        const run = checkExchanges(ctx, testing.allocator, &k, &resident, &w, seed) catch |err| {
            std.debug.print("expert frames: seed 0x{x} failed with {t}\n", .{ seed, err });
            return err;
        };
        exchanges += run.exchanges;
        host_reads += run.host_reads;
        dropped += run.dropped;
        stale += run.stale;
    }

    std.debug.print(
        "expert frames: {d} exchanges, {d} host reads, {d} dropped recordings, {d} stale plans\n",
        .{ exchanges, host_reads, dropped, stale },
    );
    // The property is empty without an exchange, a host read, a drop, and a stale plan.
    try testing.expect(exchanges >= 8);
    try testing.expect(host_reads >= 8);
    try testing.expect(dropped >= 2);
    try testing.expect(stale >= 1);
}

test "frames: a dropped recording and a plan of another epoch leave the device as the table" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const ctx = try openContext(arena);
    defer ctx.deinit();
    const gpa = testing.allocator;

    const w: Weights = try .init(arena, 0x0E7F_C005);
    var bed: Bed = try .init(gpa, ctx, &w, 3, 2);
    defer bed.deinit();
    const layer: u32 = 1;
    const table = &bed.tables[layer];

    // Experts 5 and 6 sit in host frames, and the recency key admits both.
    const picks = [_]u32{ 5, 6 };
    var pairs: [experts]expert_frames.Pair = undefined;
    table.touch(&picks);
    const first = table.planExchanges(&picks, &pairs);
    try testing.expectEqual(@as(usize, 2), first.pairs.len);

    const cb = try kernels.allocateOnePrimaryCmdBuffer(ctx);
    const cbs = [_]CommandBuffer{cb};
    defer ctx.vkd.freeCommandBuffers(ctx.device, ctx.command_pool, &cbs);
    try ctx.vkd.beginCommandBuffer(cb, &.{});
    try bed.store.recordPlan(cb, layer, table, first);
    // A second plan for the same recording is refused, and it records no command.
    try testing.expectError(error.PlanPending, bed.store.recordPlan(cb, layer, table, first));
    try ctx.vkd.endCommandBuffer(cb);
    table.invalidate();
    try bed.expectClean(&w);
    try testing.expectEqual(@as(u64, 0), table.counters.exchanges);

    // The dropped plan names the view before the drop.
    const Prologue = struct {
        bed: *Bed,
        layer: u32,
        plan: expert_frames.Plan,
        refusal: *?expert_frames.RecordError,

        pub fn record(p: @This(), c: CommandBuffer) kernels.Recorded {
            const t = &p.bed.tables[p.layer];
            p.refusal.* = if (p.bed.store.recordPlan(c, p.layer, t, p.plan)) null else |e| e;
            return .{};
        }
    };
    var refusal: ?expert_frames.RecordError = null;
    try kernels.submitOnce(ctx, .copy, Prologue{
        .bed = &bed,
        .layer = layer,
        .plan = first,
        .refusal = &refusal,
    });
    try testing.expectEqual(@as(?expert_frames.RecordError, error.StalePlan), refusal);
    try testing.expect(!table.pending.held);
    try bed.expectClean(&w);

    // A fresh plan runs: the two picks are device experts, and the scrub follows the table.
    const fresh = table.planExchanges(&picks, &pairs);
    try kernels.submitOnce(ctx, .copy, Prologue{
        .bed = &bed,
        .layer = layer,
        .plan = fresh,
        .refusal = &refusal,
    });
    try testing.expectEqual(@as(?expert_frames.RecordError, null), refusal);
    try table.submit();
    try testing.expect(table.onDevice(5) and table.onDevice(6));
    try testing.expectEqual(@as(u64, 2), table.counters.exchanges);
    try bed.expectClean(&w);
}

test "frames: a part view past the storage range is refused before any allocation" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const ctx = try openContext(arena);
    defer ctx.deinit();
    if (limits.frame_view_past_range.get(ctx.driver) != .refuse) return error.SkipZigTest;

    const w: Weights = try .init(arena, 0x0E7F_C006);
    // Four device frames of the IQ4_NL code plane need 32768 bytes.
    var narrow = ctx.*;
    narrow.buffer_limits.storage_range = 32767;
    const gpa = testing.allocator;
    try testing.expectError(error.FrameViewPastRange, Bed.init(gpa, &narrow, &w, 4, 2));
    // Three device frames fit, and the five host frames do not.
    try testing.expectError(error.FrameViewPastRange, Bed.init(gpa, &narrow, &w, 3, 2));
    narrow.buffer_limits.storage_range = 5 * 8192;
    var bed: Bed = try .init(gpa, &narrow, &w, 3, 2);
    defer bed.deinit();
    try bed.expectClean(&w);
}

test "host read: the host parts in a host-visible buffer give the bits of the resident kernel" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const ctx = try openContext(arena);
    defer ctx.deinit();

    const w: Weights = try .init(arena, 0x0E7F_C007);
    const layer: u32 = 0;
    const dev: u32 = 3;
    var kernel: LinearGroup = try .init(ctx, .iq4_nl_frames);
    defer kernel.deinit();
    var kernel_resident: LinearGroup = try .init(ctx, .iq4_nl);
    defer kernel_resident.deinit();
    var resident: kernels.PlaneWeight =
        try .initOwned(ctx, .iq4_nl, w.down[layer], ffn, experts * d);
    defer resident.deinit();

    // The device parts hold experts 0 to 2 in a resident weight of 3 experts. The host parts hold
    // experts 3 to 7 in mapped host buffers, and the table is the boot table.
    const expert_bytes = w.down[layer].len / experts;
    var device: kernels.PlaneWeight =
        try .initOwned(ctx, .iq4_nl, w.down[layer][0 .. dev * expert_bytes], ffn, dev * d);
    defer device.deinit();
    var host: [2]kernels.HostBuffer = @splat(.{ .ctx = ctx });
    defer for (&host) |*h| h.deinit();
    var table: kernels.HostBuffer = .{ .ctx = ctx };
    defer table.deinit();
    var fw: LinearGroup.FrameWeight = .{
        .device = undefined, // entries 0 and 1 written below
        .host = undefined,
        .table = undefined,
        .in_features = ffn,
        .rows = experts * d,
    };
    for (&host, 0..) |*h, i| {
        const p = gate_up_parts + i;
        const stride = w.strides[layer][p];
        const bytes = w.parts[layer][p][dev * stride ..];
        try h.ensure(bytes.len);
        @memcpy(h.sliceTyped(u8, bytes.len), bytes);
        fw.host[i] = .{ .buffer = h.buffer, .offset = 0, .range = bytes.len };
        fw.device[i] = device.plane(i);
    }

    try table.ensure(4 * (1 + experts));
    const words = table.sliceTyped(u32, 1 + experts);
    words[0] = dev;
    for (words[1..], 0..) |*word, e| {
        word.* = @intCast(e);
    }
    fw.table = .{ .buffer = table.buffer, .offset = 0, .range = 4 * (1 + experts) };

    var prng: std.Random.DefaultPrng = .init(0x0E7F_C008);
    const want = try arena.create(Out);
    const got = try arena.create(Out);
    const step = try arena.create(Step);
    for (0..4) |_| {
        step.* = .random(prng.random(), layer, false);
        try runStep(&kernel_resident, .{ .planes = &resident }, step, want);
        try runStep(&kernel, .{ .frames = &fw }, step, got);
        try expectSameBits(want[0..step.outLen()], got[0..step.outLen()]);
    }
}

/// The sink that keeps the expert items of a walk.
const ExpertSink = struct {
    gate_up: [limits.max_layers]?upload.Item = @splat(null),
    down: [limits.max_layers]?upload.Item = @splat(null),

    pub fn put(self: *ExpertSink, site: upload.Site, item: upload.Item) !void {
        switch (site) {
            .layer => |at| switch (at.field) {
                .gate_up => self.gate_up[at.index] = item,
                .down => self.down[at.index] = item,
                else => {},
            },
            else => {},
        }
    }
};

/// The source of the scrub of a file: the parts of each expert, split here from the tensors.
const FileParts = struct {
    arena: Allocator,
    items: *const ExpertSink,
    shapes: []const upload.FrameShape,
    n_experts: u32,

    pub fn part(self: *const FileParts, layer: u32, p: u32, expert: u32) []const u8 {
        const shape = &self.shapes[layer];
        const gate_up = p < shape.gate_up_parts;
        const item = if (gate_up) self.items.gate_up[layer].? else self.items.down[layer].?;
        const first: u32 = if (gate_up) 0 else shape.gate_up_parts;
        const n: u32 = if (gate_up) shape.gate_up_parts else shape.n - shape.gate_up_parts;
        const tensor = item.source.bytes;
        const expert_bytes = tensor.len / self.n_experts;
        const src = tensor[expert * expert_bytes ..][0..expert_bytes];
        var outs: [kernels.planes_max][]u8 = undefined;
        for (outs[0..n], shape.strides[first..][0..n]) |*out, stride| {
            out.* = self.arena.alloc(u8, stride) catch @panic("out of memory");
        }

        switch (item.form) {
            .planes => |form| kernels.splitPlanes(form, src, outs[0..n]),
            .q2_0 => kernels.splitQ20(src, item.in, item.out / self.n_experts, outs[0], outs[1]),
            else => unreachable,
        }
        return outs[p - first];
    }
};

test "upload: the on_demand experts of a file fill the frames, and the arenas hold the rest" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const ctx = try openContext(arena);
    defer ctx.deinit();
    const gpa = testing.allocator;

    const built = try test_gguf.buildInkling(arena);
    const parsed = try zigferencer.parser.parse(arena, built.bytes);
    const card = try loader.cardFromParsed(parsed, "inkling.gguf", .debug);
    const refs = try loader.bindTensors(arena, parsed, built.bytes, "inkling.gguf", .debug);
    const m = card.moe.?;

    // The shapes: both down quants occur, so the layers have two frame sizes.
    const shapes = try arena.alloc(upload.FrameShape, card.n_layers);
    try upload.frameShapes(&card, refs, shapes);
    const frame_bytes = try arena.alloc(u64, card.n_layers);
    const strides = try arena.alloc([]const u64, card.n_layers);
    var row_bytes: u64 = 0;
    var classes: u64 = 0;
    for (shapes, frame_bytes, strides, 0..) |*shape, *bytes, *s, layer| {
        bytes.* = shape.frameBytes();
        s.* = shape.parts();
        row_bytes += bytes.*;
        if (std.mem.indexOfScalar(u64, frame_bytes[0..layer], bytes.*) == null) {
            classes += 1;
        }
    }
    try testing.expectEqual(@as(u64, 2), classes);

    const all = try upload.weightBytes(&card, refs);
    const homes = try upload.homeBytes(&card, refs, .on_demand);
    try testing.expectEqual(m.experts * row_bytes, homes.on_demand);
    try testing.expectEqual(all, homes.resident + homes.on_demand);

    // Three device frames per layer and the other experts in host frames.
    const dev: u32 = 3;
    const spare: u32 = 2;
    var class_bytes: u64 = 0;
    for (frame_bytes, 0..) |bytes, layer| {
        if (std.mem.indexOfScalar(u64, frame_bytes[0..layer], bytes) == null) {
            class_bytes += bytes;
        }
    }
    const plan = try frame_store.planOrRefuse(.{
        .frame_bytes = frame_bytes,
        .experts = m.experts,
        .device_bytes = spare * class_bytes + dev * row_bytes,
        .host_bytes = (m.experts - dev) * row_bytes,
        .spare_frames = spare,
        .protocol = .read_through,
        .row_picks = m.experts_used,
    });
    var store: FrameStore = try .init(gpa, ctx, .{
        .experts = m.experts,
        .plan = plan,
        .spare_frames = spare,
        .layers = strides,
    });
    defer store.deinit();
    const tables = try arena.alloc(ExpertFrames, card.n_layers);
    var made: usize = 0;
    defer for (tables[0..made]) |*t| t.deinit(gpa);
    while (made < tables.len) : (made += 1) {
        tables[made] = try .init(gpa, .{
            .experts = m.experts,
            .frames = m.experts,
            .dev = dev,
            .protocol = .read_through,
            .exchange_budget = spare,
            .row_picks = m.experts_used,
        });
    }

    // The upload of a runner, with the experts on_demand.
    const WeightMemory = std.meta.Child(@FieldType(upload.UploadSink, "memory"));
    var memory: WeightMemory = .init(ctx, gpa);
    defer memory.deinit();
    const largest = try upload.planResidentArenas(&memory, &card, refs, .on_demand);
    var stage: kernels.UploadStage = .init(ctx);
    defer stage.deinit();
    try stage.ensure(largest.small, largest.quants);
    const layers = try arena.alloc(upload.LayerWeights, card.n_layers);
    for (layers, 0..) |*l, layer| {
        const global = card.inkling.?.isGlobal(@intCast(layer));
        l.* = .empty;
        l.global = global;
        l.stack_parts = .of(&card, global);
        const loop = card.inkling.?.loop;
        if (layer >= loop.start and layer < loop.stop) {
            l.controllers = @as([4]upload.Controller, undefined);
        }
    }

    var head: upload.HeadWeights = undefined;
    head.zero_bias = null;
    var sink: upload.UploadSink = .{
        .ctx = ctx,
        .gpa = gpa,
        .memory = &memory,
        .stage = &stage,
        .layers = layers,
        .head = &head,
        .on_demand = .{ .store = &store, .tables = tables },
    };
    defer sink.deinit();
    try upload.walk(&card, refs, &sink);
    try store.finishFill(tables);
    memory.assertFull(homes.resident);

    // Each layer names its frame views, and each frame holds the parts of its expert.
    for (layers, shapes, 0..) |l, shape, layer| {
        const frames = l.frames.?;
        try testing.expectEqual(@as(u32, 2), shape.n - shape.gate_up_parts);
        const views = store.partViews(@intCast(layer), shape.gate_up_parts);
        try testing.expectEqual(views.device.offset, frames.down.device[0].offset);
        try testing.expectEqual(views.host.buffer, frames.down.host[0].buffer);
        const table = store.tableView(@intCast(layer));
        try testing.expectEqual(table.offset, frames.gate_up.table.offset);
    }

    var items: ExpertSink = .{};
    try upload.walk(&card, refs, &items);
    const source: FileParts = .{
        .arena = arena,
        .items = &items,
        .shapes = shapes,
        .n_experts = m.experts,
    };
    const found = try store.scrub(tables, &source);
    try testing.expect(found.clean());
}
