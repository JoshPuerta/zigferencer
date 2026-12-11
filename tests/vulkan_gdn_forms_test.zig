//! Bit gate of the lanes form of the GPU GDN step, and the choice of the blob.
//!
//! Oracle. Every float operation of both forms of `gdn_decode.comp` is `precise`, and each sum
//! keeps one order. So on one device each lanes blob must give the readout, the state, and the
//! conv ring of the memory blob of its form bit for bit. The memory blob is the order oracle. The
//! CPU `gdn.step` is the value oracle: the lanes blob must stay inside `GdnDecode.requires` of it,
//! and the conv ring must equal it bit for bit. The decay of the inputs is at most 0.9, so a state
//! word that the step skips moves the state by 10 percent or more.
//!
//! Cases. Each lanes blob runs one plan of dispatches on two slot regions at nonzero offsets:
//! runs of 1, 2, 17, and 128 rows of one slot, steps that hold one row of each slot, and a step
//! after a reset of one slot. A barrier ends each step. Region 0 belongs to no slot, so it must
//! keep its first values. The choice tests read the workgroup that the bound SPIR-V declares.
//! The boot check tests bind each lanes blob through `GdnDecode.initChecked`. A wrong state word on
//! the device side of the check makes it fail, and the memory form must then take its place.
//!
//! Device. `vulkan_device.zig` opens the context, on the software device when the environment
//! asks for it, and it skips the test when Vulkan cannot start.

const std = @import("std");
const zigferencer = @import("zigferencer");
const vulkan_device = @import("vulkan_device.zig");
const gdn = zigferencer.gdn;
const hadamard = zigferencer.hadamard;
const kernels = zigferencer.ops_vulkan;
const limits = zigferencer.limits;

const Context = zigferencer.vulkan_ctx.Context;
const GdnDecode = kernels.GdnDecode;
const Form = GdnDecode.Form;
const Schedule = GdnDecode.Schedule;
const GdnHeadOrder = kernels.GdnHeadOrder;
const CommandBuffer = @FieldType(kernels.OneShot, "cmd_buffer");
/// The test module imports no Vulkan binding, so it reads the descriptor type from the binding
/// helper.
const DescriptorBufferInfo = @typeInfo(
    @typeInfo(@TypeOf(kernels.updateStorageBindings)).@"fn".params[2].type.?,
).pointer.child;

// -- fixtures ---------------------------------------------------------------

const head_dim = limits.gdn_head_dim;
const taps = limits.gdn_conv_taps;
const key_heads: u32 = 4;
const eps: f32 = 1e-6;

/// The state regions of a case: region 0 belongs to no slot.
const regions: u32 = 3;

/// The largest decay `exp(g)` of the inputs.
const decay_max: f32 = 0.9;

/// One dispatch of a plan: `tokens` rows from `row0` on the regions of `slot`.
const Run = struct { slot: u32, row0: u32, tokens: u32 };

/// The steps of the plan, a barrier after each. Slot 1 runs 1, 2, and 17 rows, the two slots
/// then share two steps, and slot 2 runs 128 rows.
const plan_steps = [_][]const Run{
    &.{.{ .slot = 1, .row0 = 0, .tokens = 1 }},
    &.{.{ .slot = 1, .row0 = 1, .tokens = 2 }},
    &.{.{ .slot = 1, .row0 = 3, .tokens = 17 }},
    &.{ .{ .slot = 2, .row0 = 20, .tokens = 1 }, .{ .slot = 1, .row0 = 21, .tokens = 1 } },
    &.{ .{ .slot = 1, .row0 = 22, .tokens = 1 }, .{ .slot = 2, .row0 = 23, .tokens = 1 } },
    &.{.{ .slot = 2, .row0 = 24, .tokens = 128 }},
};

/// The step after the reset of slot 1, in a second submit.
const reset_step = [_]Run{
    .{ .slot = 1, .row0 = 152, .tokens = 1 },
    .{ .slot = 2, .row0 = 153, .tokens = 1 },
};

const rows: u32 = 154;

/// A lanes blob, and the memory blob of the same form and order.
const Case = struct {
    form: Form,
    order: GdnHeadOrder,
    v_per_k: u32,

    fn dims(self: Case) gdn.Dims {
        return .{
            .n_k_heads = key_heads,
            .n_v_heads = key_heads * self.v_per_k,
            .head_dim = head_dim,
            .conv_kernel = taps,
            .output_gate = if (self.form == .fused_sigmoid) .sigmoid else .silu,
        };
    }

    fn bindings(self: Case) usize {
        if (self.form == .fused_sigmoid) return GdnDecode.n_bindings_fused;
        return GdnDecode.n_bindings;
    }
};

/// The lanes blob of each model on record.
const lanes_cases = [_]Case{
    .{ .form = .split_silu, .order = .tiled, .v_per_k = 1 },
    .{ .form = .split_silu, .order = .tiled, .v_per_k = 2 },
    .{ .form = .split_silu, .order = .grouped, .v_per_k = 3 },
    .{ .form = .fused_sigmoid, .order = .tiled, .v_per_k = 2 },
};

/// The host values of every binding of a case, in binding order.
const Inputs = struct {
    case: Case,
    values: [GdnDecode.n_bindings][]f32,

    fn stateAt(self: *const Inputs) usize {
        return if (self.case.form == .fused_sigmoid) 6 else 8;
    }

    fn init(arena: std.mem.Allocator, r: std.Random, case: Case) !Inputs {
        const d = case.dims();
        const n: usize = rows;
        const vd = d.valueDim();
        const cd = d.convDim();
        const nv = d.n_v_heads;
        // The loop below fills every entry of `values`.
        var self: Inputs = .{ .case = case, .values = undefined };
        const state = regions * d.stateLen();
        const conv = regions * d.convStateLen();
        // The fused form binds 9 buffers, so its last two values stay empty.
        const lens_split = [GdnDecode.n_bindings]usize{
            n * cd, n * vd, n * nv, n * nv, taps * cd, nv, nv, head_dim, state, conv, n * vd,
        };
        const lens_fused = [GdnDecode.n_bindings]usize{
            n * (cd + vd), n * 2 * nv, taps * cd, nv, nv, head_dim, state, conv, n * vd, 0, 0,
        };
        const lens = if (case.form == .fused_sigmoid) lens_fused else lens_split;
        for (&self.values, lens) |*values, len| {
            values.* = try arena.alloc(f32, len);
            for (values.*) |*v| {
                v.* = r.float(f32) * 2 - 1;
            }
        }

        // A small tap keeps the conv output near its input. A rate of -0.5 to -1.5 and a
        // softplus input of at least -0.5 hold the decay under 0.8.
        const at = self.stateAt();
        for (self.values[at - 4]) |*v| {
            v.* *= 0.25;
        }
        for (self.values[at - 3]) |*v| {
            v.* = -(r.float(f32) + 0.5);
        }
        for (self.values[at - 2]) |*v| {
            v.* = 0.5 + r.float(f32) * 0.5;
        }
        try std.testing.expect(self.decayMax() <= decay_max);
        return self;
    }

    /// The largest `exp(ssm_a * softplus(alpha + dt_bias))` over every row and value head.
    fn decayMax(self: *const Inputs) f32 {
        const at = self.stateAt();
        const nv = self.case.dims().n_v_heads;
        var top: f32 = 0;
        for (0..rows) |row| {
            for (0..nv) |h| {
                const rate = self.alpha(row)[h] + self.values[at - 2][h];
                const g = self.values[at - 3][h] * softplus(rate);
                top = @max(top, @exp(g));
            }
        }
        return top;
    }

    fn alpha(self: *const Inputs, row: usize) []const f32 {
        const nv = self.case.dims().n_v_heads;
        return switch (self.case.form) {
            .split_silu => self.values[2][row * nv ..][0..nv],
            .fused_sigmoid => self.values[1][row * 2 * nv ..][nv .. 2 * nv],
        };
    }
};

fn softplus(x: f32) f32 {
    return @log(1 + @exp(x));
}

/// What a plan leaves: every readout row, and the state and the conv ring of every region.
const Outputs = struct {
    o: []f32,
    state: []f32,
    conv: []f32,
};

/// The host-visible buffers of one kernel, one for each binding.
const Buffers = struct {
    bufs: [GdnDecode.n_bindings]kernels.HostBuffer,

    fn deinit(self: *Buffers) void {
        for (&self.bufs) |*b| {
            b.deinit();
        }
    }
};

fn barrierShader(ctx: *const Context, cb: CommandBuffer) void {
    ctx.vkd.cmdPipelineBarrier(
        cb,
        .{ .compute_shader_bit = true },
        .{ .compute_shader_bit = true },
        .{},
        &.{.{
            .src_access_mask = .{ .shader_write_bit = true },
            .dst_access_mask = .{ .shader_read_bit = true, .shader_write_bit = true },
        }},
        null,
        null,
    );
}

/// Record `steps` on the bound kernel in one submit, a barrier after each step, and wait.
fn submitSteps(kernel: *const GdnDecode, steps: []const []const Run, d: gdn.Dims) !void {
    const ctx = kernel.ctx;
    const cb = kernel.oneshot.cmd_buffer;
    try ctx.vkd.resetCommandBuffer(cb, .{});
    try ctx.vkd.beginCommandBuffer(cb, &.{ .flags = .{ .one_time_submit_bit = true } });
    for (steps) |step| {
        for (step) |run| {
            kernel.recordRun(
                cb,
                kernel.oneshot.desc_set,
                @intCast(d.n_k_heads),
                @intCast(d.n_v_heads),
                head_dim,
                taps,
                eps,
                run.tokens,
                run.row0,
                run.slot * @as(u32, @intCast(d.stateLen())),
                run.slot * @as(u32, @intCast(d.convStateLen())),
            );
        }
        barrierShader(ctx, cb);
    }
    try ctx.vkd.endCommandBuffer(cb);

    const cmds = [_]CommandBuffer{cb};
    try ctx.vkd.queueSubmit(
        ctx.queue,
        &.{.{ .command_buffer_count = 1, .p_command_buffers = &cmds }},
        .null_handle,
    );
    try ctx.vkd.queueWaitIdle(ctx.queue);
}

/// Run the plan on `kernel`: the steps, a reset of slot 1 on the host, and the step after it.
fn runPlan(arena: std.mem.Allocator, kernel: *GdnDecode, in: *const Inputs) !Outputs {
    const d = in.case.dims();
    const n = in.case.bindings();
    const at = in.stateAt();
    var b: Buffers = .{ .bufs = @splat(.{ .ctx = kernel.ctx }) };
    defer b.deinit();

    var infos: [GdnDecode.n_bindings]DescriptorBufferInfo = undefined;
    for (b.bufs[0..n], in.values[0..n], infos[0..n]) |*buf, src, *info| {
        const bytes = src.len * @sizeOf(f32);
        try buf.ensure(bytes);
        @memcpy(buf.sliceTyped(f32, src.len), src);
        info.* = .{ .buffer = buf.buffer, .offset = 0, .range = bytes };
    }
    kernels.updateStorageBindings(kernel.ctx, kernel.oneshot.desc_set, infos[0..n]);

    try submitSteps(kernel, &plan_steps, d);
    const state = b.bufs[at].sliceTyped(f32, in.values[at].len);
    const conv = b.bufs[at + 1].sliceTyped(f32, in.values[at + 1].len);
    @memset(state[d.stateLen()..][0..d.stateLen()], 0);
    @memset(conv[d.convStateLen()..][0..d.convStateLen()], 0);
    try submitSteps(kernel, &.{&reset_step}, d);

    return .{
        .o = try arena.dupe(f32, b.bufs[at + 2].sliceTyped(f32, in.values[at + 2].len)),
        .state = try arena.dupe(f32, state),
        .conv = try arena.dupe(f32, conv),
    };
}

/// The plan on the CPU `gdn.step`, with each readout row in the order of the case.
fn cpuPlan(arena: std.mem.Allocator, in: *const Inputs) !Outputs {
    const d = in.case.dims();
    const at = in.stateAt();
    const out: Outputs = .{
        .o = try arena.alloc(f32, in.values[at + 2].len),
        .state = try arena.dupe(f32, in.values[at]),
        .conv = try arena.dupe(f32, in.values[at + 1]),
    };
    for (plan_steps) |step| {
        for (step) |run| {
            try cpuRun(arena, in, out, run);
        }
    }
    @memset(out.state[d.stateLen()..][0..d.stateLen()], 0);
    @memset(out.conv[d.convStateLen()..][0..d.convStateLen()], 0);
    for (reset_step) |run| {
        try cpuRun(arena, in, out, run);
    }

    if (in.case.order == .grouped) {
        const regroup: hadamard.HeadRegroup = .{
            .head_dim = head_dim,
            .key_heads = key_heads,
            .repeat = in.case.v_per_k,
        };
        const width = regroup.width();
        const tiled = try arena.dupe(f32, out.o);
        for (0..rows) |row| {
            const from = row * width;
            hadamard.regroupHeads(tiled[from..][0..width], out.o[from..][0..width], regroup);
        }
    }
    return out;
}

fn cpuRun(arena: std.mem.Allocator, in: *const Inputs, out: Outputs, run: Run) !void {
    const d = in.case.dims();
    const v = &in.values;
    const vd = d.valueDim();
    const cd = d.convDim();
    const nv = d.n_v_heads;
    const state = out.state[run.slot * d.stateLen() ..][0..d.stateLen()];
    const conv = out.conv[run.slot * d.convStateLen() ..][0..d.convStateLen()];
    for (run.row0..run.row0 + run.tokens) |row| {
        const o = out.o[row * vd ..][0..vd];
        switch (in.case.form) {
            .split_silu => {
                const qkv = try arena.dupe(f32, v[0][row * cd ..][0..cd]);
                const z = v[1][row * vd ..][0..vd];
                const a = v[2][row * nv ..][0..nv];
                const b = v[3][row * nv ..][0..nv];
                gdn.step(d, qkv, z, a, b, v[4], v[5], v[6], v[7], eps, state, conv, o);
            },
            .fused_sigmoid => {
                const proj = try arena.dupe(f32, v[0][row * (cd + vd) ..][0 .. cd + vd]);
                const qg = gdn.splitQkvGate(d, proj);
                const ba = gdn.splitBetaAlpha(d, v[1][row * 2 * nv ..][0 .. 2 * nv]);
                gdn.step(d, qg.qkv, qg.z, ba.a, ba.b, v[2], v[3], v[4], v[5], eps, state, conv, o);
            },
        }
    }
}

fn expectSameBytes(want: []const f32, got: []const f32) !void {
    const bytes = std.mem.sliceAsBytes;
    try std.testing.expectEqualSlices(u8, bytes(want), bytes(got));
}

/// The largest error over `got` against the largest magnitude of `want`.
fn relErr(got: []const f32, want: []const f32) f64 {
    std.debug.assert(got.len == want.len);
    var err: f64 = 0;
    var top: f64 = 0;
    for (got, want) |g, w| {
        err = @max(err, @abs(@as(f64, g) - w));
        top = @max(top, @abs(@as(f64, w)));
    }
    return if (top > 0) err / top else err;
}

/// The `LocalSize` x of the entry point of a SPIR-V module.
fn localSizeX(code: []align(@alignOf(u32)) const u8) u32 {
    const words = std.mem.bytesAsSlice(u32, code);
    const op_execution_mode = 16;
    const mode_local_size = 17;
    var at: usize = 5;
    while (at < words.len) {
        const count = words[at] >> 16;
        std.debug.assert(count >= 1);
        if (words[at] & 0xffff == op_execution_mode and words[at + 2] == mode_local_size) {
            return words[at + 3];
        }
        at += count;
    }
    unreachable;
}

/// Run the plan on the lanes blob and on the memory blob of `case`, and check both oracles.
fn checkLanes(ctx: *const Context, case: Case, seed: u64) !void {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var prng: std.Random.DefaultPrng = .init(seed);
    const in = try Inputs.init(arena, prng.random(), case);

    const lanes_schedule: Schedule = .{ .lanes = case.v_per_k };
    var lanes = try GdnDecode.initBlob(ctx, case.form, case.order, lanes_schedule);
    defer lanes.deinit();
    var memory = try GdnDecode.initBlob(ctx, case.form, case.order, .memory);
    defer memory.deinit();
    const got = try runPlan(arena, &lanes, &in);
    const want = try runPlan(arena, &memory, &in);
    try expectSameBytes(want.o, got.o);
    try expectSameBytes(want.state, got.state);
    try expectSameBytes(want.conv, got.conv);

    // Region 0 belongs to no slot.
    const d = case.dims();
    const at = in.stateAt();
    try expectSameBytes(in.values[at][0..d.stateLen()], got.state[0..d.stateLen()]);
    try expectSameBytes(in.values[at + 1][0..d.convStateLen()], got.conv[0..d.convStateLen()]);

    const cpu = try cpuPlan(arena, &in);
    const tolerance = GdnDecode.requires.tolerance.relative;
    try std.testing.expect(relErr(got.o, cpu.o) <= tolerance);
    try std.testing.expect(relErr(got.state, cpu.state) <= tolerance);
    try expectSameBytes(cpu.conv, got.conv);
}

/// Bind the blob of a card and check its schedule and the workgroup of its SPIR-V.
fn expectBound(
    ctx: *const Context,
    form: Form,
    order: GdnHeadOrder,
    heads: GdnDecode.Heads,
    want: Schedule,
) !void {
    var kernel = switch (form) {
        .fused_sigmoid => try GdnDecode.initForm(ctx, form, heads),
        .split_silu => try GdnDecode.initWith(ctx, order, heads),
    };
    defer kernel.deinit();
    try std.testing.expectEqual(want, kernel.schedule);
    try std.testing.expectEqual(want.workgroupLanes(), localSizeX(kernel.code));
}

// -- tests ------------------------------------------------------------------

test "gdn_decode: each lanes blob gives the bits of the memory blob and stays near gdn.step" {
    var ctx = try vulkan_device.openContext(std.testing.allocator);
    defer ctx.deinit();

    for (lanes_cases, 0..) |case, i| {
        try checkLanes(&ctx, case, 0x6D4F_0001 + i);
    }
}

test "GdnDecode: a card binds the lanes blob of its shape, and every other card the memory form" {
    var ctx = try vulkan_device.openContext(std.testing.allocator);
    defer ctx.deinit();

    // The device of this test must fit every lanes blob.
    const fit: GdnDecode.Fit = .of(ctx.physical_device_props.limits);
    for (limits.gdn_lanes_v_per_k) |v_per_k| {
        try std.testing.expect(fit.holds(.{ .lanes = v_per_k }));
    }

    for (lanes_cases) |case| {
        const heads: GdnDecode.Heads = .{ .v_per_k = case.v_per_k, .conv_taps = taps };
        try expectBound(&ctx, case.form, case.order, heads, .{ .lanes = case.v_per_k });
        const three: GdnDecode.Heads = .{ .v_per_k = case.v_per_k, .conv_taps = taps - 1 };
        try expectBound(&ctx, case.form, case.order, three, .memory);
    }

    try expectBound(&ctx, .split_silu, .tiled, .{ .v_per_k = 3, .conv_taps = taps }, .memory);
    try expectBound(&ctx, .split_silu, .grouped, .{ .v_per_k = 2, .conv_taps = taps }, .memory);
    try expectBound(&ctx, .split_silu, .tiled, .{ .v_per_k = 4, .conv_taps = taps }, .memory);
    try expectBound(&ctx, .fused_sigmoid, .tiled, .{ .v_per_k = 1, .conv_taps = taps }, .memory);
    try expectBound(&ctx, .fused_sigmoid, .tiled, .{ .v_per_k = 4, .conv_taps = taps }, .memory);
}

test "GdnDecode.pickFor: a device that cannot fit the lanes workgroup takes the memory form" {
    const pick = GdnDecode.pickFor;
    const heads: GdnDecode.Heads = .{ .v_per_k = 3, .conv_taps = taps };
    const lanes3: Schedule = .{ .lanes = 3 };
    const exact = lanes3.fitExact();
    try std.testing.expectEqual(lanes3, pick(.split_silu, .grouped, heads, exact));

    var narrow = exact;
    narrow.invocations -= 1;
    try std.testing.expectEqual(Schedule.memory, pick(.split_silu, .grouped, heads, narrow));
    narrow = exact;
    narrow.size_x -= 1;
    try std.testing.expectEqual(Schedule.memory, pick(.split_silu, .grouped, heads, narrow));
    narrow = exact;
    narrow.shared_bytes -= 1;
    try std.testing.expectEqual(Schedule.memory, pick(.split_silu, .grouped, heads, narrow));

    // The Vulkan minimum takes 128 lanes and 16384 LDS bytes: the lanes blob of one value head.
    const minimum: GdnDecode.Fit = .{ .invocations = 128, .size_x = 128, .shared_bytes = 16384 };
    const one: GdnDecode.Heads = .{ .v_per_k = 1, .conv_taps = taps };
    try std.testing.expectEqual(Schedule{ .lanes = 1 }, pick(.split_silu, .tiled, one, minimum));
    const two: GdnDecode.Heads = .{ .v_per_k = 2, .conv_taps = taps };
    try std.testing.expectEqual(Schedule.memory, pick(.fused_sigmoid, .tiled, two, minimum));
    try std.testing.expect(minimum.holds(.memory));
}

test "GdnDecode.initChecked: each lanes blob passes its boot check and stays bound" {
    var ctx = try vulkan_device.openContext(std.testing.allocator);
    defer ctx.deinit();

    for (lanes_cases) |case| {
        const heads: GdnDecode.Heads = .{ .v_per_k = case.v_per_k, .conv_taps = taps };
        var kernel = try GdnDecode.initChecked(
            &ctx,
            std.testing.allocator,
            case.form,
            case.order,
            heads,
        );
        defer kernel.deinit();
        try std.testing.expectEqual(Schedule{ .lanes = case.v_per_k }, kernel.schedule);
        // The check frees the host buffers that its run took.
        for (kernel.bufs) |buf| {
            try std.testing.expectEqual(0, buf.capacity);
        }

        const check = try kernel.checkBoot(.none, std.testing.allocator);
        try std.testing.expect(check.passed());
        try std.testing.expect(check.ring_equal);
    }
}

test "GdnDecode.initChecked: a lanes blob that fails its boot check gives its place to memory" {
    var ctx = try vulkan_device.openContext(std.testing.allocator);
    defer ctx.deinit();

    for (lanes_cases, 0..) |case, i| {
        const heads: GdnDecode.Heads = .{ .v_per_k = case.v_per_k, .conv_taps = taps };
        var lanes = try GdnDecode.initBlob(&ctx, case.form, case.order, .{
            .lanes = case.v_per_k,
        });
        defer lanes.deinit();
        // The wrong state word leaves the ring right, so the tolerance alone refuses the blob.
        const check = try lanes.checkBoot(.state_word, std.testing.allocator);
        try std.testing.expect(check.ring_equal);
        try std.testing.expect(check.state_err > GdnDecode.requires.tolerance.relative);
        try std.testing.expect(!check.passed());

        var kernel = try GdnDecode.initCheckedFault(
            .state_word,
            &ctx,
            std.testing.allocator,
            case.form,
            case.order,
            heads,
        );
        defer kernel.deinit();
        try std.testing.expectEqual(Schedule.memory, kernel.schedule);
        const memory_spv = GdnDecode.blobSpv(case.form, case.order, .memory).?;
        try std.testing.expectEqual(memory_spv.ptr, kernel.code.ptr);
        const memory: Schedule = .memory;
        try std.testing.expectEqual(memory.workgroupLanes(), localSizeX(kernel.code));

        // The step on the memory form gives the bits of the lanes blob.
        if (case.form != .fused_sigmoid) continue;
        var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
        defer arena_state.deinit();
        const arena = arena_state.allocator();
        var prng: std.Random.DefaultPrng = .init(0x6D4F_0101 + i);
        const in = try Inputs.init(arena, prng.random(), case);
        const want = try runPlan(arena, &lanes, &in);
        const got = try runPlan(arena, &kernel, &in);
        try expectSameBytes(want.o, got.o);
        try expectSameBytes(want.state, got.state);
        try expectSameBytes(want.conv, got.conv);
    }
}
