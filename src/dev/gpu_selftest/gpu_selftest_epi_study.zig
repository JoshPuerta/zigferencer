//! The study lines of `gpu-selftest gated --study e0`: the reload forms of the gated residual
//! epilogues and the word form of the softmax top k, each against its production blob, at the
//! Qwen4-35B-A3B shape (d 2048, 4 streams, 8 picks of 256 experts), at 1 row and at 128 rows.
//!
//! Epilogue lines. The production blobs take the hold path at this shape, and the reload blobs
//! run the same order from memory. Each form runs the chain of `gpu_selftest_gated.zig`: N
//! dispatches in one submit, a barrier after each. One more run from the first state gives the
//! state and the norm.
//! The lines of 1 row run on the data of two seeds.
//! `bits_vs_prod` counts the words of both that differ from the production blob of the same
//! family, and the CPU epilogue bounds the error.
//!
//! Route lines. `prod` records the top k and the groups dispatch with a barrier after each, as
//! the runner does. `word` at 1 row is one dispatch that also writes the group arrays. At 128 rows
//! it runs the groups dispatch after it. The fields count the words of the ids, the weights, and
//! the group arrays that differ from `prod`, and the ids and the group arrays against the rank
//! rule of the production kernel on the host. The case lines run rows of ties, signed zeros,
//! subnormal values, the largest finite values, infinities, and NaN keys, one row a dispatch.
//! A case with a subnormal key checks the word form against the host rule alone, and it prints
//! the words that differ from `prod` as `subnormal_vs_prod`.
//!
//! Comptime. The `use_vulkan` build option turns the Vulkan imports into `void` on a CPU build, so
//! the file still compiles there.

const std = @import("std");
const Allocator = std.mem.Allocator;
const build_options = @import("build_options");

const zigferencer = @import("zigferencer");

const context = zigferencer.cli.context;
const gated_residual = zigferencer.gated_residual;
const moe = zigferencer.moe;
const naive = zigferencer.ops;
const rate_mod = @import("gpu_selftest_rate.zig");
const gpu_selftest_common = @import("gpu_selftest_common.zig");
const gpu_selftest_roof = @import("gpu_selftest_roof.zig");
// These imports resolve to `void` on a CPU build, so the file still compiles there.
const vk = if (build_options.use_vulkan) @import("vulkan") else void;
const vulkan_ctx = if (build_options.use_vulkan) zigferencer.vulkan_ctx else void;
const kernels = if (build_options.use_vulkan) zigferencer.ops_vulkan else void;
const Epilogue = if (build_options.use_vulkan)
    kernels.gated_residual.GatedResidualEpilogue
else
    void;

// -- constants --------------------------------------------------------------

/// The name of the study that `--study` selects.
pub const study_name = "e0";

/// The widths of Qwen4-35B-A3B, as `gpu_selftest_gated.zig`.
const d: u32 = 2048;
const streams: u32 = 4;
const rank: u32 = 256;
const state: u32 = streams * d;
const used: u32 = 8;
const experts: u32 = 256;
/// The router row: the 256 expert logits, then the shared gate logit.
const router_width: u32 = experts + 1;
/// The row of the down-inject outputs: the mix rank, then one inject output for each stream.
const proj_width: u32 = rank + streams;
const eps: f32 = 1e-6;

const line_rows = [_]u32{ 1, 128 };
const rows_max: u32 = 128;

/// The seeds of the epilogue lines of 1 row, as offsets of `--seed`. A reorder of the square sum
/// can give the same bits on the data of one seed at 1 row, so these lines run two.
const row1_seed_offsets = [_]u64{ 0, 1 };

/// The host arrays of the epilogue in the order of `Data.host`.
const arrays = 9;

/// The bindings and the push bytes of the word form: the softmax top k push and `write_groups`.
const word_bindings = 7;
/// The push bytes of the production top k: 7 words.
const topk_push_bytes = 28;

/// The fill of the route outputs before a compared run.
const route_clear_word: u32 = 0xFFFF_FFFF;

comptime {
    for (line_rows) |rows| {
        std.debug.assert(rows >= 1 and rows <= rows_max);
    }
    std.debug.assert(rows_max * used <= 128 * 16);
}

// -- types ------------------------------------------------------------------

/// The flags of the study.
pub const Options = struct {
    repeat: u32,
    seed: u64,
    chain: u32,
    /// Write the ISA of every form to this directory, and run no dispatch.
    dump_isa: ?[]const u8,
};

/// One form of an epilogue line: the production blob when `spv` is null.
const EpiForm = struct {
    label: []const u8,
    ffn: bool,
    study: ?Study,

    const Study = enum { reload, ffn_reload };

    fn spv(self: EpiForm) []align(@alignOf(u32)) const u8 {
        const s = self.study orelse return if (self.ffn)
            &kernels.spirv_gated.gated_residual_epilogue_ffn_spv
        else
            &kernels.spirv_gated.gated_residual_epilogue_spv;
        return switch (s) {
            .reload => &kernels.spirv_gated.gated_residual_epilogue_reload_spv,
            .ffn_reload => &kernels.spirv_gated.gated_residual_epilogue_ffn_reload_spv,
        };
    }

    fn kind(self: EpiForm) Epilogue.Form {
        if (self.study == null) return if (self.ffn) .ffn_sum else .plain;
        return if (self.ffn) .ffn_sum_reload else .plain_reload;
    }
};

/// The forms in line order. The first form of each family is its production blob.
const epi_forms = [_]EpiForm{
    .{ .label = "prod", .ffn = false, .study = null },
    .{ .label = "reload", .ffn = false, .study = .reload },
    .{ .label = "ffn_prod", .ffn = true, .study = null },
    .{ .label = "ffn_reload", .ffn = true, .study = .ffn_reload },
};

/// The inputs of the epilogue lines on the host, `rows_max` rows. The draws equal those of
/// `gpu_selftest_gated.zig` for one seed.
const Data = struct {
    a: []f32,
    proj: []f32,
    norm_w: []f32,
    h: []f32,
    hn: []f32,
    downs: []f32,
    route_w: []f32,
    shared: []f32,
    router: []f32,

    fn init(arena: Allocator, seed: u64) !Data {
        const data: Data = .{
            .a = try arena.alloc(f32, rows_max * d),
            .proj = try arena.alloc(f32, rows_max * proj_width),
            .norm_w = try arena.alloc(f32, state),
            .h = try arena.alloc(f32, rows_max * state),
            .hn = try arena.alloc(f32, rows_max * state),
            .downs = try arena.alloc(f32, rows_max * used * d),
            .route_w = try arena.alloc(f32, rows_max * used),
            .shared = try arena.alloc(f32, rows_max * d),
            .router = try arena.alloc(f32, rows_max * router_width),
        };
        var prng: std.Random.DefaultPrng = .init(seed);
        const r = prng.random();
        gpu_selftest_common.fillN(r, data.a, 3);
        gpu_selftest_common.fillN(r, data.proj, 4);
        gpu_selftest_common.fillN(r, data.h, 4);
        gpu_selftest_common.fillN(r, data.hn, 2);
        gpu_selftest_common.fillN(r, data.downs, 2);
        gpu_selftest_common.fillN(r, data.shared, 2);
        gpu_selftest_common.fillN(r, data.router, 3);
        for (data.norm_w) |*v| {
            v.* = 1 + (r.float(f32) * 2 - 1) * 0.5;
        }

        var probs: [experts]f32 = undefined;
        var ids: [used]u32 = undefined;
        for (0..rows_max) |i| {
            const logits = data.router[i * router_width ..][0..experts];
            moe.routeTopKSoftmax(logits, &probs, &ids);
            moe.routeWeights(&probs, &ids, 1, data.route_w[i * used ..][0..used]);
        }
        return data;
    }

    fn host(self: Data) [arrays][]const f32 {
        return .{
            self.a,     self.proj,    self.norm_w, self.h,      self.hn,
            self.downs, self.route_w, self.shared, self.router,
        };
    }
};

/// The device copies of the arrays of `Data`, in the order of `Data.host`.
const EpiBuffers = struct {
    bufs: [arrays]kernels.DeviceBuffer,

    const a_at = 0;
    const proj_at = 1;
    const norm_w_at = 2;
    const h_at = 3;
    const hn_at = 4;
    const downs_at = 5;
    const route_w_at = 6;
    const shared_at = 7;
    const router_at = 8;

    fn deinit(self: *EpiBuffers) void {
        for (&self.bufs) |*b| {
            b.deinit();
        }
    }

    fn view(self: *const EpiBuffers, at: usize) vk.DescriptorBufferInfo {
        return whole(&self.bufs[at]);
    }

    /// The bindings of the plain blobs, or of the FFN blobs, in binding order.
    fn bind(self: *const EpiBuffers, ctxp: *const vulkan_ctx.Context, k: *const Epilogue) void {
        const set = k.core.oneshot.desc_set;
        const plain = [_]vk.DescriptorBufferInfo{
            self.view(a_at), self.view(proj_at), self.view(norm_w_at),
            self.view(h_at), self.view(hn_at),
        };
        const with_sum = [_]vk.DescriptorBufferInfo{
            self.view(downs_at),  self.view(route_w_at), self.view(shared_at),
            self.view(router_at), self.view(proj_at),    self.view(norm_w_at),
            self.view(h_at),      self.view(hn_at),
        };
        comptime std.debug.assert(plain.len == Epilogue.bindings);
        comptime std.debug.assert(with_sum.len == Epilogue.bindings_ffn);
        if (k.form.sums()) {
            kernels.updateStorageBindings(ctxp, set, &with_sum);
        } else {
            kernels.updateStorageBindings(ctxp, set, &plain);
        }
    }
};

/// A chain of one epilogue blob over `rows` rows, a barrier after each dispatch.
const EpiChain = struct {
    kernel: *const Epilogue,
    push: Epilogue.Push,
    rows: u32,
    dispatches: u32,

    pub fn recordChain(self: EpiChain, cb: vk.CommandBuffer) void {
        const core = &self.kernel.core;
        for (0..self.dispatches) |_| {
            self.kernel.record(cb, core.oneshot.desc_set, self.push, self.rows);
            rate_mod.barrierShader(core.ctx, cb);
        }
    }
};

/// The state and the norm of one checked run.
const EpiWords = struct {
    h: []const u32,
    hn: []const u32,
};

/// The push block of the word form. The first 7 words are those of the production top k.
const WordPush = extern struct {
    experts: u32,
    used: u32,
    scale: f32,
    logits_off: u32,
    ids_off: u32,
    weights_off: u32,
    logits_stride: u32,
    write_groups: u32,
};

comptime {
    std.debug.assert(@offsetOf(WordPush, "write_groups") == topk_push_bytes);
}

const RouteForm = enum { prod, word };

/// The outputs of one route form: the ids and the weights of each row, and the group arrays.
const RouteOut = struct {
    bufs: [5]kernels.DeviceBuffer,

    const ids_at = 0;
    const weights_at = 1;
    const offsets_at = 2;
    const order_at = 3;
    const used_at = 4;

    /// The words of each output, in the order of `bufs`.
    const lens = [5]u32{
        rows_max * used,
        rows_max * used,
        experts + 1,
        rows_max * used,
        experts + 1,
    };

    fn deinit(self: *RouteOut) void {
        for (&self.bufs) |*b| {
            b.deinit();
        }
    }
};

/// The pipelines and the sets of the route lines.
const Route = struct {
    ctx: *const vulkan_ctx.Context,
    topk: kernels.MoeTopK,
    groups: kernels.MoeGroups,
    word: kernels.Pipeline,
    logits: kernels.DeviceBuffer,
    out: [2]RouteOut,
    pools: [4]vk.DescriptorPool,
    /// The top k set and the groups set of each form.
    sets: [2][2]vk.DescriptorSet,

    fn deinit(self: *Route) void {
        if (!kernels.drainStaging(self.ctx)) return;

        for (self.pools) |pool| {
            self.ctx.vkd.destroyDescriptorPool(self.ctx.device, pool, null);
        }
        for (&self.out) |*o| {
            o.deinit();
        }
        self.logits.deinit();
        self.word.deinit(self.ctx);
        self.groups.deinit();
        self.topk.deinit();
    }
};

/// A chain of one route form over `rows` rows that start at row `first` of the logits.
const RouteChain = struct {
    route: *const Route,
    form: RouteForm,
    rows: u32,
    first: u32,
    dispatches: u32,

    pub fn recordChain(self: RouteChain, cb: vk.CommandBuffer) void {
        for (0..self.dispatches) |_| {
            self.recordOne(cb);
        }
    }

    fn recordOne(self: RouteChain, cb: vk.CommandBuffer) void {
        const r = self.route;
        const sets = r.sets[@intFromEnum(self.form)];
        const groups: kernels.MoeGroups.Shape = .{ .pairs = self.rows * used, .experts = experts };
        switch (self.form) {
            .prod => {
                const shape: kernels.MoeTopK.Shape = .{
                    .rows = self.rows,
                    .experts = experts,
                    .used = used,
                    .scale = 1,
                    .logits_off = self.first * router_width,
                    .logits_stride = router_width,
                };
                r.topk.recordInto(cb, sets[0], shape);
                rate_mod.barrierShader(r.ctx, cb);
                r.groups.recordInto(cb, sets[1], groups);
                rate_mod.barrierShader(r.ctx, cb);
            },
            .word => {
                const one = self.rows == 1;
                const push: WordPush = .{
                    .experts = experts,
                    .used = used,
                    .scale = 1,
                    .logits_off = self.first * router_width,
                    .ids_off = 0,
                    .weights_off = 0,
                    .logits_stride = router_width,
                    .write_groups = @intFromBool(one),
                };
                bindPush(r.ctx, cb, &r.word, sets[0], std.mem.asBytes(&push));
                r.ctx.vkd.cmdDispatch(cb, self.rows, 1, 1);
                rate_mod.barrierShader(r.ctx, cb);
                if (!one) {
                    r.groups.recordInto(cb, sets[1], groups);
                    rate_mod.barrierShader(r.ctx, cb);
                }
            },
        }
    }
};

/// The outputs of one checked route run on the host, in the order of `RouteOut.bufs`.
const RouteWords = [5][]const u32;

/// One row of the case lines: its name and its logits.
const Case = struct {
    name: []const u8,
    logits: [experts]f32,
};

const case_count = 12;

/// The checks of one run against the host rule and against `prod`.
const RouteCheck = struct {
    ids_vs_prod: ?u32,
    weights_bits_vs_prod: ?u32,
    groups_vs_prod: ?u32,
    ids_vs_ref: u32,
    groups_vs_ref: u32,
    /// Null when a row holds a key that is not finite.
    weights_rel_vs_cpu: ?f64,

    fn ok(self: RouteCheck, tolerance: f64) bool {
        if ((self.ids_vs_prod orelse 0) != 0) return false;
        if ((self.weights_bits_vs_prod orelse 0) != 0) return false;
        if ((self.groups_vs_prod orelse 0) != 0) return false;
        if (self.ids_vs_ref != 0 or self.groups_vs_ref != 0) return false;
        const rel = self.weights_rel_vs_cpu orelse return true;
        return rel <= tolerance;
    }
};

/// One blob of the dump: its label, its SPIR-V, its bindings, and its push bytes.
const DumpBlob = struct {
    label: []const u8,
    spv: []align(@alignOf(u32)) const u8,
    bindings: u32,
    push_bytes: u32,
};

// -- api --------------------------------------------------------------------

/// Run the study `name`, or write the ISA of its forms with `--dump-isa`.
pub fn studyCheck(ctx: context.Context, name: []const u8, opts: Options) !void {
    const w = &ctx.stdout.interface;
    const args = zigferencer.cli.args;
    if (!std.mem.eql(u8, name, study_name)) {
        return args.fail(ctx.io, "unknown study '{s}' (expected e0)", .{name});
    }
    if (opts.chain < 1 or opts.chain > rate_mod.chain_max) {
        return args.fail(ctx.io, "gated needs --chain 1..{d}", .{rate_mod.chain_max});
    }
    if (opts.repeat < 1 or opts.repeat > rate_mod.repeat_max) {
        return args.fail(ctx.io, "--repeat must be 1..{d}", .{rate_mod.repeat_max});
    }

    var options = ctx.vk_options;
    if (opts.dump_isa != null) {
        options.pipeline_stats = true;
    }
    const ctxp = try ctx.arena.create(vulkan_ctx.Context);
    ctxp.* = try vulkan_ctx.Context.init(ctx.arena, options);
    defer ctxp.deinit();

    _ = try gpu_selftest_roof.printDevice(ctx, ctxp);
    if (opts.dump_isa) |dir_path| return dumpForms(ctx, ctxp, dir_path);

    const rate = try ctx.arena.create(rate_mod.Rate);
    rate.* = try rate_mod.Rate.init(ctxp);
    defer rate.deinit();

    try w.print("e0 seed={d} repeat={d} chain={d} d={d} streams={d} used={d} experts={d}\n", .{
        opts.seed,
        opts.repeat,
        opts.chain,
        d,
        streams,
        used,
        experts,
    });
    try w.flush();
    var bad: u32 = 0;
    bad += try runEpilogues(ctx, ctxp, rate, opts);
    bad += try runRoute(ctx, ctxp, rate, opts);

    try w.print("e0 RESULT: {s} (lines that fail the check: {d})\n", .{
        if (bad == 0) "PASS" else "FAIL",
        bad,
    });
    try w.flush();
    if (bad != 0) return error.StudyCheckFailed;
}

// -- helpers: epilogue ------------------------------------------------------

/// The epilogue lines. Returns the count of the lines that fail the check.
fn runEpilogues(
    ctx: context.Context,
    ctxp: *const vulkan_ctx.Context,
    rate: *rate_mod.Rate,
    opts: Options,
) !u32 {
    const shape: kernels.gated_residual.Shape = .{ .d = d, .streams = streams, .rank = rank };
    var forms: [epi_forms.len]Epilogue = undefined;
    var made: usize = 0;
    defer for (forms[0..made]) |*k| {
        k.deinit();
    };
    for (epi_forms, &forms) |form, *k| {
        const n: u32 = if (form.ffn) Epilogue.bindings_ffn else Epilogue.bindings;
        k.* = .{
            .core = try .init(ctxp, form.spv(), n, @sizeOf(Epilogue.Push)),
            .shape = shape,
            .form = form.kind(),
        };
        made += 1;
    }

    var b: EpiBuffers = .{ .bufs = @splat(.{ .ctx = ctxp }) };
    defer b.deinit();
    var bad: u32 = 0;
    for (line_rows) |rows| {
        const seed_count: usize = if (rows == 1) row1_seed_offsets.len else 1;
        for (row1_seed_offsets[0..seed_count]) |offset| {
            const seed = opts.seed +% offset;
            const data = try Data.init(ctx.arena, seed);
            for (&b.bufs, data.host()) |*buf, src| {
                try buf.ensure(@as(u64, src.len) * @sizeOf(f32));
                try rate.upload(buf, @ptrCast(src));
            }
            for (&forms) |*k| {
                b.bind(ctxp, k);
            }
            bad += try epiLines(ctx, rate, &b, data, &forms, rows, seed, opts);
        }
    }
    return bad;
}

/// The epilogue lines of every form at `rows` rows on the data of one seed. Returns the count
/// of the lines that fail the check.
fn epiLines(
    ctx: context.Context,
    rate: *rate_mod.Rate,
    b: *const EpiBuffers,
    data: Data,
    forms: *[epi_forms.len]Epilogue,
    rows: u32,
    seed: u64,
    opts: Options,
) !u32 {
    var bad: u32 = 0;
    var prod: ?EpiWords = null;
    var want: ?EpiWords = null;
    var family_ffn = false;
    for (epi_forms, forms) |form, *k| {
        if (form.study == null) {
            prod = null;
            family_ffn = form.ffn;
            want = try cpuWords(ctx.arena, data, form.ffn, opts.chain, rows);
        }
        std.debug.assert(form.ffn == family_ffn);
        const chain: EpiChain = .{
            .kernel = k,
            .push = pushOf(form.ffn),
            .rows = rows,
            .dispatches = opts.chain,
        };
        const ok = try epiLine(ctx, rate, b, data.h, chain, form, &prod, want.?, seed, opts.repeat);
        bad += @intFromBool(!ok);
    }
    return bad;
}

/// The push block of the write back of a unit, as `gpu_selftest_gated.zig`.
fn pushOf(ffn: bool) Epilogue.Push {
    return .{
        .d = d,
        .streams = streams,
        .rank = rank,
        .source = .unit,
        .norm = 1,
        .a_off = 0,
        .a_rstride = d,
        .p_rstride = proj_width,
        .used = if (ffn) used else 0,
        .router_rstride = if (ffn) router_width else 0,
        .router_col = if (ffn) experts else 0,
        .eps = eps,
    };
}

/// One epilogue line. The production form of a family sets `prod`, and each study form compares
/// its words with it. Returns whether the line passes.
fn epiLine(
    ctx: context.Context,
    rate: *rate_mod.Rate,
    b: *const EpiBuffers,
    first_h: []const f32,
    chain: EpiChain,
    form: EpiForm,
    prod: *?EpiWords,
    want: EpiWords,
    seed: u64,
    repeat: u32,
) !bool {
    const w = &ctx.stdout.interface;
    const spread = try rate.timeChain(chain, chain.dispatches, repeat);

    // The timed runs moved the state, so the check starts again from the first state.
    const len = @as(usize, chain.rows) * state;
    try rate.upload(&b.bufs[EpiBuffers.h_at], @ptrCast(first_h[0..len]));
    const hn = try ctx.arena.dupe(u32, try rate.checkChain(chain, &b.bufs[EpiBuffers.hn_at], len));
    const h = try ctx.arena.dupe(u32, try rate.read(&b.bufs[EpiBuffers.h_at], len));
    const got: EpiWords = .{ .h = h, .hn = hn };

    var bits: ?u32 = null;
    if (prod.*) |p| {
        bits = rate_mod.bitDiff(p.h, got.h).count + rate_mod.bitDiff(p.hn, got.hn).count;
    } else {
        prod.* = got;
    }
    const err = @max(relErr(got.h, want.h), relErr(got.hn, want.hn));
    const ok = err <= Epilogue.requires.tolerance.relative and (bits orelse 0) == 0;
    try w.print(
        "epi form={s} d={d} streams={d} picks={d} rows={d} chain={d} seed={d} " ++
            "chain_us_min={d:.2} " ++
            "chain_us_med={d:.2} chain_us_max={d:.2} bits_vs_prod={s} rel_max_vs_cpu={e:.2} " ++
            "check={s}\n",
        .{
            form.label,
            d,
            streams,
            if (form.ffn) used else 0,
            chain.rows,
            chain.dispatches,
            seed,
            spread.min_ns / 1000.0,
            spread.median_ns / 1000.0,
            spread.max_ns / 1000.0,
            try countText(ctx.arena, bits),
            err,
            if (ok) "ok" else "BAD",
        },
    );
    try w.flush();
    return ok;
}

/// The CPU state and norm after `times` epilogues of each of `rows` rows.
fn cpuWords(arena: Allocator, data: Data, ffn: bool, times: u32, rows: u32) !EpiWords {
    const len = @as(usize, rows) * state;
    const h = try arena.dupe(f32, data.h[0..len]);
    const hn = try arena.alloc(f32, len);
    for (0..rows) |i| {
        const at = i * state;
        cpuEpilogue(data, ffn, times, i, h[at..][0..state], hn[at..][0..state]);
    }
    return .{ .h = @ptrCast(h), .hn = @ptrCast(hn) };
}

/// The CPU epilogues of row i into `h` and `hn`: the unit value, `times` write backs, the norm.
fn cpuEpilogue(data: Data, ffn: bool, times: u32, i: usize, h: []f32, hn: []f32) void {
    std.debug.assert(times >= 1);
    std.debug.assert(h.len == state and hn.len == state);
    var a: [d]f32 = undefined;
    if (ffn) {
        const downs = data.downs[i * used * d ..][0 .. used * d];
        moe.sumExperts(downs, data.route_w[i * used ..][0..used], &a);
        const logit = data.router[i * router_width + experts];
        moe.addSharedExpert(logit, data.shared[i * d ..][0..d], &a);
    } else {
        @memcpy(&a, data.a[i * d ..][0..d]);
    }

    var inject: [streams]f32 = undefined;
    gated_residual.injectWeights(data.proj[i * proj_width + rank ..][0..streams], &inject);
    for (0..times) |_| {
        gated_residual.writeBack(&a, &inject, h);
    }
    for (0..streams) |s| {
        naive.rmsnorm(h[s * d ..][0..d], data.norm_w[s * d ..][0..d], eps, hn[s * d ..][0..d]);
    }
}

/// The largest error over the largest value of `want`, both as f32 words. A NaN on one side
/// alone gives infinity, because `@max` drops a NaN operand.
fn relErr(got: []const u32, want: []const u32) f64 {
    return relErrOf(@ptrCast(got), @ptrCast(want));
}

fn relErrOf(got: []const f32, want: []const f32) f64 {
    std.debug.assert(got.len == want.len);
    var err: f64 = 0;
    var top: f64 = 0;
    for (got, want) |g, v| {
        if (std.math.isNan(g) or std.math.isNan(v)) return std.math.inf(f64);
        err = @max(err, @abs(@as(f64, g) - v));
        top = @max(top, @abs(@as(f64, v)));
    }
    return if (top > 0) err / top else err;
}

// -- helpers: route ---------------------------------------------------------

/// The route lines and the case lines. Returns the count of the lines that fail the check.
fn runRoute(
    ctx: context.Context,
    ctxp: *const vulkan_ctx.Context,
    rate: *rate_mod.Rate,
    opts: Options,
) !u32 {
    var prng: std.Random.DefaultPrng = .init(opts.seed +% 1);
    const random = prng.random();
    const cases = try caseRows(ctx.arena, random);
    const total_rows = rows_max + case_count;
    const logits = try ctx.arena.alloc(f32, @as(usize, total_rows) * router_width);
    gpu_selftest_common.fillN(random, logits, 3);
    for (cases, 0..) |c, i| {
        @memcpy(logits[(rows_max + i) * router_width ..][0..experts], &c.logits);
    }

    var route: Route = undefined;
    try initRoute(&route, ctxp, rate, logits);
    defer route.deinit();

    var bad: u32 = 0;
    for (line_rows) |rows| {
        var prod: ?RouteWords = null;
        for ([_]RouteForm{ .prod, .word }) |form| {
            const chain: RouteChain = .{
                .route = &route,
                .form = form,
                .rows = rows,
                .first = 0,
                .dispatches = opts.chain,
            };
            const spread = try rate.timeChain(chain, chain.dispatches, opts.repeat);
            const got = try checkRoute(ctx.arena, rate, &route, chain);
            const line = try routeLine(ctx, logits, chain, got, &prod, spread);
            bad += @intFromBool(!line);
        }
    }

    for (cases, 0..) |c, i| {
        var prod: ?RouteWords = null;
        var ok = true;
        for ([_]RouteForm{ .prod, .word }) |form| {
            const chain: RouteChain = .{
                .route = &route,
                .form = form,
                .rows = 1,
                .first = rows_max + @as(u32, @intCast(i)),
                .dispatches = 1,
            };
            const got = try checkRoute(ctx.arena, rate, &route, chain);
            ok = try caseLine(ctx, logits, c.name, chain, got, &prod) and ok;
        }
        bad += @intFromBool(!ok);
    }

    // The case rows in one dispatch: the word form with the groups dispatch.
    var prod: ?RouteWords = null;
    var ok = true;
    for ([_]RouteForm{ .prod, .word }) |form| {
        const chain: RouteChain = .{
            .route = &route,
            .form = form,
            .rows = case_count,
            .first = rows_max,
            .dispatches = 1,
        };
        const got = try checkRoute(ctx.arena, rate, &route, chain);
        ok = try caseLine(ctx, logits, "all_cases", chain, got, &prod) and ok;
    }
    bad += @intFromBool(!ok);
    return bad;
}

fn initRoute(
    route: *Route,
    ctxp: *const vulkan_ctx.Context,
    rate: *rate_mod.Rate,
    logits: []const f32,
) !void {
    route.ctx = ctxp;
    route.topk = try kernels.MoeTopK.initForm(ctxp, .softmax);
    errdefer route.topk.deinit();
    route.groups = try kernels.MoeGroups.init(ctxp);
    errdefer route.groups.deinit();
    const word_spv = kernels.study_e0.topk_word;
    route.word = try kernels.Pipeline.init(ctxp, word_spv, word_bindings, @sizeOf(WordPush));
    errdefer route.word.deinit(ctxp);

    route.logits = .{ .ctx = ctxp };
    errdefer route.logits.deinit();
    try route.logits.ensure(@as(u64, logits.len) * @sizeOf(f32));
    try rate.upload(&route.logits, @ptrCast(logits));
    for (&route.out) |*o| {
        o.* = .{ .bufs = @splat(.{ .ctx = ctxp }) };
        for (&o.bufs, RouteOut.lens) |*buf, len| {
            try buf.ensure(@as(u64, len) * @sizeOf(u32));
        }
    }

    const layouts = [4]vk.DescriptorSetLayout{
        route.topk.pipeline.set_layout,
        route.groups.pipeline.set_layout,
        route.word.set_layout,
        route.groups.pipeline.set_layout,
    };
    const counts = [4]u32{
        kernels.MoeTopK.bindings,
        kernels.MoeGroups.bindings,
        word_bindings,
        kernels.MoeGroups.bindings,
    };
    for (&route.pools, layouts, counts, 0..) |*pool, layout, count, i| {
        pool.* = try kernels.createSingleSetPool(ctxp, count);
        route.sets[i / 2][i % 2] = try kernels.allocateOneSet(ctxp, pool.*, layout);
    }

    const lv = whole(&route.logits);
    for (route.out, 0..) |o, f| {
        const ids = whole(&o.bufs[RouteOut.ids_at]);
        const weights = whole(&o.bufs[RouteOut.weights_at]);
        const offsets = whole(&o.bufs[RouteOut.offsets_at]);
        const order = whole(&o.bufs[RouteOut.order_at]);
        const used_list = whole(&o.bufs[RouteOut.used_at]);
        const groups_infos = [_]vk.DescriptorBufferInfo{ ids, offsets, order, used_list };
        if (f == @intFromEnum(RouteForm.prod)) {
            const topk_infos = [_]vk.DescriptorBufferInfo{ lv, lv, ids, weights };
            kernels.updateStorageBindings(ctxp, route.sets[f][0], &topk_infos);
        } else {
            const word_infos = [_]vk.DescriptorBufferInfo{
                lv, lv, ids, weights, offsets, order, used_list,
            };
            kernels.updateStorageBindings(ctxp, route.sets[f][0], &word_infos);
        }
        kernels.updateStorageBindings(ctxp, route.sets[f][1], &groups_infos);
    }
}

/// One run of `chain` after the clear of every output, and the words of every output.
fn checkRoute(
    arena: Allocator,
    rate: *rate_mod.Rate,
    route: *const Route,
    chain: RouteChain,
) !RouteWords {
    const out = &route.out[@intFromEnum(chain.form)];
    for (&out.bufs, RouteOut.lens) |*buf, len| {
        const clear = try arena.alloc(u32, len);
        @memset(clear, route_clear_word);
        try rate.upload(buf, clear);
    }

    var words: RouteWords = undefined;
    const ids_len = chain.rows * used;
    const ids = try rate.checkChain(chain, &out.bufs[RouteOut.ids_at], ids_len);
    words[RouteOut.ids_at] = try arena.dupe(u32, ids);
    const lens = [5]u32{ ids_len, ids_len, experts + 1, ids_len, experts + 1 };
    for (1..5) |at| {
        words[at] = try arena.dupe(u32, try rate.read(&out.bufs[at], lens[at]));
    }
    return words;
}

/// The words of the group arrays of `got` that differ from `want`.
fn groupDiffs(want: RouteWords, got: RouteWords) u32 {
    var n: u32 = 0;
    for (RouteOut.offsets_at..RouteOut.used_at + 1) |at| {
        n += rate_mod.bitDiff(want[at], got[at]).count;
    }
    return n;
}

fn routeCheck(
    arena: Allocator,
    logits: []const f32,
    chain: RouteChain,
    got: RouteWords,
    prod: *?RouteWords,
) !RouteCheck {
    var check: RouteCheck = .{
        .ids_vs_prod = null,
        .weights_bits_vs_prod = null,
        .groups_vs_prod = null,
        .ids_vs_ref = 0,
        .groups_vs_ref = 0,
        .weights_rel_vs_cpu = 0,
    };
    if (prod.*) |p| {
        check.ids_vs_prod = rate_mod.bitDiff(p[RouteOut.ids_at], got[RouteOut.ids_at]).count;
        const weights = rate_mod.bitDiff(p[RouteOut.weights_at], got[RouteOut.weights_at]);
        check.weights_bits_vs_prod = weights.count;
        check.groups_vs_prod = groupDiffs(p, got);
    } else {
        prod.* = got;
    }

    const ids = try arena.alloc(u32, chain.rows * used);
    var probs: [experts]f32 = undefined;
    var cpu_weights: [used]f32 = undefined;
    var cpu_ids: [used]u32 = undefined;
    for (0..chain.rows) |i| {
        const z = logits[(chain.first + i) * router_width ..][0..experts];
        const row_ids = ids[i * used ..][0..used];
        refIds(z, row_ids);
        const dev_ids = got[RouteOut.ids_at][i * used ..][0..used];
        check.ids_vs_ref += @intFromBool(!std.mem.eql(u32, row_ids, dev_ids));

        if (!allFinite(z)) {
            check.weights_rel_vs_cpu = null;
            continue;
        }
        moe.routeTopKSoftmax(z, &probs, &cpu_ids);
        moe.routeWeights(&probs, row_ids, 1, &cpu_weights);
        const dev: []const f32 = @ptrCast(got[RouteOut.weights_at][i * used ..][0..used]);
        if (check.weights_rel_vs_cpu) |*rel| {
            rel.* = @max(rel.*, relErrOf(dev, &cpu_weights));
        }
    }

    // The group arrays of the host from the rule ids: the written words alone.
    const offsets = try arena.alloc(u32, experts + 1);
    const order = try arena.alloc(u32, ids.len);
    const groups = moe.ExpertGroups.init(ids, offsets, order);
    var want_used: std.ArrayList(u32) = .empty;
    for (0..experts) |e| {
        if (groups.pairs(@intCast(e)).len == 0) continue;

        try want_used.append(arena, @intCast(e));
    }
    const got_offsets = got[RouteOut.offsets_at];
    const got_order = got[RouteOut.order_at];
    const got_used = got[RouteOut.used_at];
    check.groups_vs_ref += rate_mod.bitDiff(offsets, got_offsets).count;
    check.groups_vs_ref += rate_mod.bitDiff(order, got_order).count;
    check.groups_vs_ref += @intFromBool(got_used[0] != want_used.items.len);
    const listed = got_used[1..][0..want_used.items.len];
    check.groups_vs_ref += rate_mod.bitDiff(want_used.items, listed).count;
    return check;
}

/// One route line of the random rows. Returns whether it passes.
fn routeLine(
    ctx: context.Context,
    logits: []const f32,
    chain: RouteChain,
    got: RouteWords,
    prod: *?RouteWords,
    spread: rate_mod.Spread,
) !bool {
    const w = &ctx.stdout.interface;
    const check = try routeCheck(ctx.arena, logits, chain, got, prod);
    const tolerance = kernels.MoeTopK.Form.softmax.tolerance().relative;
    const ok = check.ok(tolerance);
    try w.print(
        "route form={t} experts={d} used={d} rows={d} chain={d} chain_us_min={d:.2} " ++
            "chain_us_med={d:.2} chain_us_max={d:.2} ids_vs_prod={s} " ++
            "weights_bits_vs_prod={s} groups_vs_prod={s} ids_vs_ref={d} groups_vs_ref={d} " ++
            "weights_rel_vs_cpu={s} check={s}\n",
        .{
            chain.form,
            experts,
            used,
            chain.rows,
            chain.dispatches,
            spread.min_ns / 1000.0,
            spread.median_ns / 1000.0,
            spread.max_ns / 1000.0,
            try countText(ctx.arena, check.ids_vs_prod),
            try countText(ctx.arena, check.weights_bits_vs_prod),
            try countText(ctx.arena, check.groups_vs_prod),
            check.ids_vs_ref,
            check.groups_vs_ref,
            try relText(ctx.arena, check.weights_rel_vs_cpu),
            if (ok) "ok" else "BAD",
        },
    );
    try w.flush();
    return ok;
}

/// One case line. Returns whether it passes.
fn caseLine(
    ctx: context.Context,
    logits: []const f32,
    name: []const u8,
    chain: RouteChain,
    got: RouteWords,
    prod: *?RouteWords,
) !bool {
    const w = &ctx.stdout.interface;
    var check = try routeCheck(ctx.arena, logits, chain, got, prod);
    const tolerance = kernels.MoeTopK.Form.softmax.tolerance().relative;

    // The rule of a subnormal key is the CPU rule. Production orders such a key as the denormal
    // mode of the device does, so its words are a reported gap and not a check.
    var ids_ref: ?u32 = check.ids_vs_ref;
    var groups_ref: ?u32 = check.groups_vs_ref;
    var subnormal_vs_prod: ?u32 = null;
    if (holdsSubnormal(logits, chain)) {
        if (check.ids_vs_prod) |ids| {
            subnormal_vs_prod = ids + check.weights_bits_vs_prod.? + check.groups_vs_prod.?;
        }
        check.ids_vs_prod = null;
        check.weights_bits_vs_prod = null;
        check.groups_vs_prod = null;
        if (chain.form == .prod) {
            ids_ref = null;
            groups_ref = null;
            check.ids_vs_ref = 0;
            check.groups_vs_ref = 0;
        }
    }
    const ok = check.ok(tolerance);
    try w.print(
        "route case={s} form={t} rows={d} ids_vs_prod={s} weights_bits_vs_prod={s} " ++
            "groups_vs_prod={s} ids_vs_ref={s} groups_vs_ref={s} weights_rel_vs_cpu={s} " ++
            "subnormal_vs_prod={s} ids={any} check={s}\n",
        .{
            name,
            chain.form,
            chain.rows,
            try countText(ctx.arena, check.ids_vs_prod),
            try countText(ctx.arena, check.weights_bits_vs_prod),
            try countText(ctx.arena, check.groups_vs_prod),
            try countText(ctx.arena, ids_ref),
            try countText(ctx.arena, groups_ref),
            try relText(ctx.arena, check.weights_rel_vs_cpu),
            try countText(ctx.arena, subnormal_vs_prod),
            got[RouteOut.ids_at][0..used],
            if (ok) "ok" else "BAD",
        },
    );
    try w.flush();
    return ok;
}

/// The first `used` experts of the rank rule of `moe_topk.comp` on the logits: a higher key
/// first, a NaN key after every other key, and the lower id first on equal keys.
fn refIds(z: []const f32, ids: []u32) void {
    std.debug.assert(z.len == experts);
    std.debug.assert(ids.len == used);
    var written: u32 = 0;
    for (0..experts) |e| {
        var r: u32 = 0;
        for (0..experts) |j| {
            r += @intFromBool(refBefore(z, j, e));
        }
        if (r < used) {
            ids[r] = @intCast(e);
            written += 1;
        }
    }
    std.debug.assert(written == used);
}

/// The compare of pass 2 of `moe_topk.comp`, with a NaN key stored as -inf and a flag.
fn refBefore(z: []const f32, j: usize, e: usize) bool {
    const nan_j = std.math.isNan(z[j]);
    const nan_e = std.math.isNan(z[e]);
    const key_j = if (nan_j) -std.math.inf(f32) else z[j];
    const key_e = if (nan_e) -std.math.inf(f32) else z[e];
    if (nan_j != nan_e) return !nan_j;
    return key_j > key_e or (key_j == key_e and j < e);
}

/// Whether a row of `chain` holds a subnormal key.
fn holdsSubnormal(logits: []const f32, chain: RouteChain) bool {
    for (0..chain.rows) |i| {
        const z = logits[(chain.first + i) * router_width ..][0..experts];
        for (z) |v| {
            if (v != 0 and std.math.isFinite(v) and !std.math.isNormal(v)) return true;
        }
    }
    return false;
}

fn allFinite(z: []const f32) bool {
    for (z) |v| {
        if (!std.math.isFinite(v)) return false;
    }
    return true;
}

/// The case rows: ties, signed zeros, subnormal values, the extremes, and NaN keys.
fn caseRows(arena: Allocator, random: std.Random) ![]const Case {
    const cases = try arena.alloc(Case, case_count);
    const qnan: f32 = @bitCast(@as(u32, 0x7FC0_0000));
    const neg_nan: f32 = @bitCast(@as(u32, 0xFFC0_0000));
    const low_nan: f32 = @bitCast(@as(u32, 0x7F80_0001));
    const sub_min: f32 = @bitCast(@as(u32, 1));
    const sub_max: f32 = @bitCast(@as(u32, 0x007F_FFFF));
    const inf = std.math.inf(f32);
    const max = std.math.floatMax(f32);
    const min_normal = std.math.floatMin(f32);
    for (cases) |*c| {
        for (&c.logits) |*z| {
            z.* = -6 + random.float(f32) * 6;
        }
    }

    // Every key equal: the picks are the 8 lowest ids.
    cases[0].name = "ties_all";
    @memset(&cases[0].logits, 0.25);

    // 6 keys above the rest, then a tie of 10 keys for the last 2 picks.
    cases[1].name = "ties_boundary";
    for ([_]u32{ 200, 201, 202, 203, 204, 205 }) |e| {
        cases[1].logits[e] = 2;
    }
    for ([_]u32{ 255, 254, 130, 129, 128, 99, 51, 50, 7, 3 }) |e| {
        cases[1].logits[e] = 1;
    }

    // Ten zeros of both signs above negative keys: the lower ids win, whatever the sign.
    cases[2].name = "signed_zeros";
    for ([_]u32{ 1, 9, 130, 131, 254 }) |e| {
        cases[2].logits[e] = -0.0;
    }
    for ([_]u32{ 2, 8, 129, 200, 255 }) |e| {
        cases[2].logits[e] = 0.0;
    }

    // Subnormal keys of both signs, zeros, and the smallest normal keys over a low floor.
    cases[3].name = "subnormal";
    @memset(&cases[3].logits, -1e30);
    const subnormals = [_]f32{
        sub_min, -sub_min, sub_max, -sub_max, 0.0,     -0.0,       2 * sub_min, -2 * sub_min,
        sub_max, sub_min,  -0.0,    0.0,      sub_min, min_normal, -min_normal,
    };
    for (subnormals, 0..) |v, i| {
        cases[3].logits[(i * 17 + 5) % experts] = v;
    }

    // The largest and the smallest finite keys, with ties at the top.
    cases[4].name = "extremes";
    for (&cases[4].logits, 0..) |*z, e| {
        z.* = if (e % 2 == 0) -max else min_normal;
    }
    for ([_]u32{ 250, 17, 3 }) |e| {
        cases[4].logits[e] = max;
    }
    for ([_]u32{ 100, 101 }) |e| {
        cases[4].logits[e] = -min_normal;
    }

    // Every key negative, so the order of the negative words decides every pick.
    cases[5].name = "negative";
    for (&cases[5].logits) |*z| {
        z.* = -0.001 - random.float(f32) * 6;
    }

    // Keys from 4 values at random ids: many equal keys at different ids.
    cases[6].name = "few_values";
    const values = [_]f32{ -1, 0.5, 1.5, 2 };
    for (&cases[6].logits) |*z| {
        z.* = values[random.uintLessThan(usize, values.len)];
    }

    // 7 keys on top, then a tie of two keys for the last pick: the lower id wins.
    cases[7].name = "tie_last_pick";
    for (&cases[7].logits) |*z| {
        z.* = -6 + random.float(f32) * 6;
    }
    for ([_]u32{ 250, 240, 230, 220, 210, 190, 180 }) |e| {
        cases[7].logits[e] = 1;
    }
    cases[7].logits[170] = 0.5;
    cases[7].logits[60] = 0.5;

    // Three NaN keys of other bit patterns among finite keys.
    cases[8].name = "nan_some";
    cases[8].logits[0] = qnan;
    cases[8].logits[77] = neg_nan;
    cases[8].logits[255] = low_nan;

    // 4 finite keys, so 4 NaN keys take the last picks by the lower id.
    cases[9].name = "nan_most";
    for (&cases[9].logits, 0..) |*z, e| {
        z.* = switch (e % 3) {
            0 => qnan,
            1 => neg_nan,
            else => low_nan,
        };
    }
    for ([_]u32{ 40, 30, 20, 10 }, 0..) |e, i| {
        cases[9].logits[e] = @floatFromInt(i);
    }

    // Infinite keys with ties, and finite keys between them.
    cases[10].name = "infinities";
    for (&cases[10].logits, 0..) |*z, e| {
        if (e % 4 != 0) continue;

        z.* = -inf;
    }
    for ([_]u32{ 9, 4 }) |e| {
        cases[10].logits[e] = inf;
    }

    // -inf everywhere, with NaN keys and 3 finite keys: -inf ranks above NaN.
    cases[11].name = "neg_inf_and_nan";
    @memset(&cases[11].logits, -inf);
    for ([_]u32{ 0, 1, 2, 3, 100, 200 }) |e| {
        cases[11].logits[e] = qnan;
    }
    for ([_]u32{ 250, 150, 50 }) |e| {
        cases[11].logits[e] = -1;
    }
    return cases;
}

// -- helpers: shared --------------------------------------------------------

fn whole(buffer: *const kernels.DeviceBuffer) vk.DescriptorBufferInfo {
    return .{ .buffer = buffer.buffer, .offset = 0, .range = buffer.capacity };
}

/// Bind `pipeline`, its set, and the push bytes on `cb`.
fn bindPush(
    ctxp: *const vulkan_ctx.Context,
    cb: vk.CommandBuffer,
    pipeline: *const kernels.Pipeline,
    set: vk.DescriptorSet,
    push: []const u8,
) void {
    std.debug.assert(push.len % 4 == 0);
    const vkd = ctxp.vkd;
    vkd.cmdBindPipeline(cb, .compute, pipeline.handle);
    const sets = [_]vk.DescriptorSet{set};
    vkd.cmdBindDescriptorSets(cb, .compute, pipeline.pipeline_layout, 0, &sets, null);
    const len: u32 = @intCast(push.len);
    vkd.cmdPushConstants(cb, pipeline.pipeline_layout, .{ .compute_bit = true }, 0, len, push.ptr);
}

fn countText(arena: Allocator, n: ?u32) ![]const u8 {
    const v = n orelse return "-";
    return std.fmt.allocPrint(arena, "{d}", .{v});
}

fn relText(arena: Allocator, rel: ?f64) ![]const u8 {
    const v = rel orelse return "-";
    return std.fmt.allocPrint(arena, "{e:.2}", .{v});
}

/// Write the statistics and the driver ISA of every form and of its production blob to
/// `dir_path` as `e0-<label>.txt`. It runs no dispatch.
fn dumpForms(ctx: context.Context, ctxp: *const vulkan_ctx.Context, dir_path: []const u8) !void {
    const w = &ctx.stdout.interface;
    const io = ctx.io;
    try std.Io.Dir.cwd().createDirPath(io, dir_path);
    var dir = try std.Io.Dir.cwd().openDir(io, dir_path, .{});
    defer dir.close(io);

    const push: u32 = @sizeOf(Epilogue.Push);
    var blobs: [epi_forms.len + 2]DumpBlob = undefined;
    for (epi_forms, blobs[0..epi_forms.len]) |form, *blob| {
        blob.* = .{
            .label = form.label,
            .spv = form.spv(),
            .bindings = if (form.ffn) Epilogue.bindings_ffn else Epilogue.bindings,
            .push_bytes = push,
        };
    }
    blobs[epi_forms.len] = .{
        .label = "moe_topk_softmax",
        .spv = &kernels.spirv_experts.moe_topk_softmax_spv,
        .bindings = kernels.MoeTopK.bindings,
        .push_bytes = topk_push_bytes,
    };
    blobs[epi_forms.len + 1] = .{
        .label = "topk_word",
        .spv = kernels.study_e0.topk_word,
        .bindings = word_bindings,
        .push_bytes = @sizeOf(WordPush),
    };

    const flags = kernels.pipeline_stats.captureFlags(ctxp, true);
    for (blobs) |blob| {
        const pipeline = try kernels.Pipeline.initFlags(
            ctxp,
            blob.spv,
            blob.bindings,
            blob.push_bytes,
            flags,
        );
        defer pipeline.deinit(ctxp);
        const handle = pipeline.handle;
        try gpu_selftest_roof.dumpKernel(ctx, ctxp, dir, dir_path, study_name, blob.label, handle);
    }
    try w.print("e0 isa blobs={d} dir={s}\n", .{ blobs.len, dir_path });
    try w.flush();
}

// -- tests ------------------------------------------------------------------

test "refIds: ties take the lower id, signed zeros tie, and NaN keys rank last" {
    var z: [experts]f32 = @splat(-1);
    z[9] = -0.0;
    z[3] = 0.0;
    z[200] = std.math.nan(f32);
    z[100] = 5;
    z[50] = 5;
    var ids: [used]u32 = undefined;
    refIds(&z, &ids);
    try std.testing.expectEqualSlices(u32, &.{ 50, 100, 3, 9, 0, 1, 2, 4 }, &ids);

    @memset(&z, std.math.nan(f32));
    z[7] = -std.math.inf(f32);
    refIds(&z, &ids);
    try std.testing.expectEqualSlices(u32, &.{ 7, 0, 1, 2, 3, 4, 5, 6 }, &ids);
}
