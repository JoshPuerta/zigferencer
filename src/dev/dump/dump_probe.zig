//! The file probe of `dump` and the dump files it fills: `data.bin` and `index.tsv`. The probe
//! and the step record are generic over the checkpoint enum of the runner (`Dump`), and the files
//! are not.
//!
//! Format. `data.bin` holds the elements of each tensor as little-endian f32 or i32 values, one
//! tensor after another. `index.tsv` holds one line per tensor with the columns `event`, `graph`,
//! `name`, `op`, `type`, `ne0` to `ne3`, and `offset` (the byte offset into `data.bin`). `ne0` is
//! the fastest axis. The column `graph` holds the step, one runner call.
//!
//! Rows. `embed` holds every row of a step, `[d, rows]`, because a reader counts the rows of a
//! step from it. Every other checkpoint holds only the dump row of its step, and only when the
//! step has one. The dump row is the last row of the step, so the tensor is the row of a pruned
//! output: `[values, 1, 1, 1]`. A reader then finds no token axis and takes the last row.
//!
//! Names. A checkpoint name is its tag in `Checkpoint`, then `-v` for visit v, in forward order.
//! The visit of a layer runner is the layer index.
//!
//! Routes. `RoutesFile` is a second output, `--routes-out`, of a runner with expert routes. It
//! holds the router logits and the expert ids of every visit of every row of every step, with no
//! dump position and no selection. The file starts with the line
//! `zfroutes1<TAB>experts<TAB>E<TAB>used<TAB>K<LF>`. Then come the records, each of `8 + 4 * E + 4
//! * K` bytes, all little-endian: `pos` (u32, the position of the row), `visit` (u32, the forward
//! order as in the names above), `E` router logits (f32), and `K` expert ids (u32, rank order). The
//! records of one step follow the order of the visits, and the rows of a visit follow the order of
//! the step. A reader keys a record by (pos, visit).
//!
//! Comptime. `Dump` builds the selection, the step record, and the probe for the checkpoint enum
//! of one runner, so a probe of one runner cannot take the names of another. A runner without the
//! route checkpoints gets `has_routes` false, and its step never reads a `RoutesFile`.
//!
//! Experts. The probe sees one expert of a row at a time, in expert order, not in rank order. So a
//! step collects the ranks of a checkpoint into one tensor of `[width * used]` values, rank-major.
//! The write refuses a checkpoint with a missing rank, and a rank that arrives twice is a refusal.

const std = @import("std");
const builtin = @import("builtin");
const zigferencer = @import("zigferencer");
const Io = std.Io;
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

const limits = zigferencer.limits;
const StepRow = zigferencer.step_row.StepRow;
const InklingCheckpoint = zigferencer.family.Of(.inkling2_loop).Cpu.Checkpoint;

// -- constants --------------------------------------------------------------

const io_buffer_bytes = 256 * 1024;

/// The longest checkpoint name: the longest dump name, a dash, and a visit number.
const name_bytes_max = 64;

/// The most expert ranks of a row. A rank mask of this width records the arrived ranks.
const ranks_max = 32;

const native_little = builtin.cpu.arch.endian() == .little;

// -- types ------------------------------------------------------------------

const Kind = enum { f32, i32 };

/// The checkpoints that the Inkling-2 GPU runner cannot dump: the fused kernels keep no buffer
/// for them.
pub const gpu_missing = [_]InklingCheckpoint{
    .attn_heads,
    .ffn_gate_up_proj,
    .ffn_expert_sum,
    .ffn_post,
};

/// The magic word of the first field of a routes file.
pub const routes_magic = "zfroutes1";

pub const StepError = Allocator.Error || error{ RankMissing, RankRepeated, RankOutOfRange };

/// One bit per visit. A loop card holds at most `limits.max_layer_visits` visits, and a layer
/// runner visits each of its layers once.
pub const VisitSet = std.StaticBitSet(limits.max_layer_visits);

/// The route checkpoint that a `RoutesFile` record takes.
const RouteKind = enum { logits, ids };

comptime {
    assert(limits.max_layers <= limits.max_layer_visits);
}

/// The two files of one dump and the running event and byte counts.
pub const DumpFiles = struct {
    data: Io.File,
    index: Io.File,
    data_writer: Io.File.Writer,
    index_writer: Io.File.Writer,
    event: u64 = 0,
    offset: u64 = 0,

    pub const Error = Io.File.OpenError || Io.Dir.CreateDirPathError || Allocator.Error ||
        Io.Writer.Error;

    /// Create `dir` under `base` and the two files in it, and write the header line of the index.
    pub fn create(
        self: *DumpFiles,
        io: Io,
        arena: Allocator,
        base: Io.Dir,
        dir: []const u8,
    ) Error!void {
        try base.createDirPath(io, dir);
        const data_path = try std.fs.path.join(arena, &.{ dir, "data.bin" });
        const index_path = try std.fs.path.join(arena, &.{ dir, "index.tsv" });

        self.data = try base.createFile(io, data_path, .{});
        errdefer self.data.close(io);
        self.index = try base.createFile(io, index_path, .{});
        errdefer self.index.close(io);

        self.data_writer = self.data.writer(io, try arena.alloc(u8, io_buffer_bytes));
        self.index_writer = self.index.writer(io, try arena.alloc(u8, io_buffer_bytes));
        self.event = 0;
        self.offset = 0;
        try self.index_writer.interface.writeAll(
            "event\tgraph\tname\top\ttype\tne0\tne1\tne2\tne3\toffset\n",
        );
    }

    pub fn close(self: *DumpFiles, io: Io) void {
        self.data.close(io);
        self.index.close(io);
    }

    pub fn flush(self: *DumpFiles) Io.Writer.Error!void {
        try self.data_writer.interface.flush();
        try self.index_writer.interface.flush();
    }

    /// Append one tensor of `step`. `bits` holds the raw 32-bit values in `ne` order.
    fn tensor(
        self: *DumpFiles,
        step: u32,
        name: []const u8,
        kind: Kind,
        ne: [4]u64,
        bits: []const u32,
    ) Io.Writer.Error!void {
        assert(bits.len >= 1);
        assert(bits.len == ne[0] * ne[1] * ne[2] * ne[3]);

        const d = &self.data_writer.interface;
        if (native_little) {
            try d.writeAll(std.mem.sliceAsBytes(bits));
        } else {
            try d.writeSliceSwap(u32, bits);
        }

        try self.index_writer.interface.print(
            "{d}\t{d}\t{s}\tprobe\t{t}\t{d}\t{d}\t{d}\t{d}\t{d}\n",
            .{ self.event, step, name, kind, ne[0], ne[1], ne[2], ne[3], self.offset },
        );
        self.event += 1;
        self.offset += 4 * @as(u64, bits.len);
    }
};

/// The routes file of one run. A probe call cannot return an error, so `failed` keeps the first
/// write error and `StepDump.finish` returns it.
pub const RoutesFile = struct {
    file: Io.File,
    writer: Io.File.Writer,
    experts: u32,
    used: u32,
    /// The logits of the row and visit that wait for their ids.
    logits: []f32,
    waiting: ?struct { pos: u32, visit: u32 } = null,
    records: u64 = 0,
    failed: ?Io.Writer.Error = null,

    pub const Error = Io.File.OpenError || Allocator.Error || Io.Writer.Error;

    /// Create the file `path` and write its header line.
    pub fn create(
        self: *RoutesFile,
        io: Io,
        arena: Allocator,
        base: Io.Dir,
        path: []const u8,
        experts: u32,
        used: u32,
    ) Error!void {
        assert(experts >= 1);
        assert(used >= 1 and used <= experts);

        self.file = try base.createFile(io, path, .{});
        errdefer self.file.close(io);
        self.writer = self.file.writer(io, try arena.alloc(u8, io_buffer_bytes));
        self.experts = experts;
        self.used = used;
        self.logits = try arena.alloc(f32, experts);
        self.waiting = null;
        self.records = 0;
        self.failed = null;
        try self.writer.interface.print(
            "{s}\texperts\t{d}\tused\t{d}\n",
            .{ routes_magic, experts, used },
        );
    }

    pub fn close(self: *RoutesFile, io: Io) void {
        self.file.close(io);
    }

    pub fn flush(self: *RoutesFile) Io.Writer.Error!void {
        try self.writer.interface.flush();
    }

    /// The bytes of one record.
    pub fn recordBytes(experts: u32, used: u32) u64 {
        return 8 + 4 * @as(u64, experts) + 4 * @as(u64, used);
    }

    /// Take the logits or the ids of one visit of one row. The logits arrive first, and the ids
    /// complete the record.
    fn note(self: *RoutesFile, kind: RouteKind, visit: u32, pos: u32, bits: []const u32) void {
        if (self.failed != null) return;

        switch (kind) {
            .logits => {
                assert(self.waiting == null);
                assert(bits.len == self.experts);
                @memcpy(std.mem.sliceAsBytes(self.logits), std.mem.sliceAsBytes(bits));
                self.waiting = .{ .pos = pos, .visit = visit };
            },
            .ids => {
                const w = self.waiting.?;
                assert(w.pos == pos and w.visit == visit);
                assert(bits.len == self.used);
                self.waiting = null;
                self.write(pos, visit, bits) catch |err| {
                    self.failed = err;
                };
            },
        }
    }

    fn write(self: *RoutesFile, pos: u32, visit: u32, ids: []const u32) Io.Writer.Error!void {
        const w = &self.writer.interface;
        try w.writeInt(u32, pos, .little);
        try w.writeInt(u32, visit, .little);
        const logits: []const u32 = @ptrCast(self.logits);
        if (native_little) {
            try w.writeAll(std.mem.sliceAsBytes(logits));
            try w.writeAll(std.mem.sliceAsBytes(ids));
        } else {
            try w.writeSliceSwap(u32, logits);
            try w.writeSliceSwap(u32, ids);
        }

        self.records += 1;
    }
};

// -- api --------------------------------------------------------------------

/// The selection, the step record, and the probe of the checkpoint enum `Checkpoint`.
pub fn Dump(comptime Checkpoint: type) type {
    comptime {
        for (std.enums.values(Checkpoint)) |cp| {
            assert(@tagName(cp).len + 1 + 10 <= name_bytes_max);
        }
    }

    return struct {
        /// True when the runner hands the probe expert routes, so a `RoutesFile` can take them.
        pub const has_routes = @hasField(Checkpoint, "ffn_router_logits") and
            @hasField(Checkpoint, "ffn_expert_ids");

        pub const CheckpointSet = std.EnumSet(Checkpoint);

        /// One checkpoint of the dump row of a step: its values sit at `values[start..][0..len]`.
        const Entry = struct {
            cp: Checkpoint,
            visit: ?u32,
            kind: Kind,
            /// The values of one rank.
            width: u32,
            ranks: u32,
            start: usize,
            /// Bit r is set when rank r arrived.
            arrived: u32,

            fn len(self: Entry) usize {
                return @as(usize, self.width) * self.ranks;
            }
        };

        /// The checkpoints that a dump keeps: a set of checkpoints times a set of visits. A
        /// checkpoint outside the visits takes no visit, so its checkpoint alone selects it.
        pub const Selection = struct {
            checkpoints: CheckpointSet,
            visits: VisitSet,

            pub const all: Selection = .{ .checkpoints = .initFull(), .visits = .initFull() };

            pub fn keeps(self: Selection, cp: Checkpoint, visit: ?u32) bool {
                if (!self.checkpoints.contains(cp)) return false;
                const v = visit orelse return true;
                assert(v < limits.max_layer_visits);
                return self.visits.isSet(v);
            }
        };

        /// The checkpoints of one step, held until `finish` writes them. `begin` opens a step.
        pub const StepDump = struct {
            gpa: Allocator,
            /// `embed` is outside it: every step writes `embed`.
            selection: Selection,
            /// The expert ranks of a row: the `ranks` of a per-expert checkpoint.
            ranks: u32,
            /// The routes output, or null for none. It sees every row, whatever the target and
            /// selection.
            routes: ?*RoutesFile = null,

            step: u32 = 0,
            rows: u32 = 0,
            /// The position of the dump row of this step, or null for a step with none.
            target: ?u32 = null,
            embed_width: u32 = 0,
            embed: std.ArrayList(u32) = .empty,
            values: std.ArrayList(u32) = .empty,
            entries: std.ArrayList(Entry) = .empty,
            /// The first allocation failure of a step. A probe call cannot return an error, so
            /// `finish` returns it.
            failed: ?StepError = null,

            pub fn init(gpa: Allocator, selection: Selection, ranks: u32) StepDump {
                assert(ranks >= 1);
                assert(ranks <= ranks_max);
                return .{ .gpa = gpa, .selection = selection, .ranks = ranks };
            }

            pub fn deinit(self: *StepDump) void {
                self.embed.deinit(self.gpa);
                self.values.deinit(self.gpa);
                self.entries.deinit(self.gpa);
            }

            /// Open step `step` of `rows` rows. `target` is the position of its last row when the
            /// step dumps that row.
            pub fn begin(self: *StepDump, step: u32, rows: u32, target: ?u32) void {
                assert(rows >= 1);
                assert(self.entries.items.len == 0);
                assert(self.embed.items.len == 0);

                self.step = step;
                self.rows = rows;
                self.target = target;
                self.embed_width = 0;
                self.failed = null;
            }

            /// Write the tensors of the open step to `files` and clear the step.
            pub fn finish(self: *StepDump, files: *DumpFiles) (StepError || Io.Writer.Error)!void {
                defer {
                    self.embed.clearRetainingCapacity();
                    self.values.clearRetainingCapacity();
                    self.entries.clearRetainingCapacity();
                }
                if (self.failed) |err| return err;
                if (self.routes) |rf| {
                    if (rf.failed) |err| return err;
                    assert(rf.waiting == null);
                }

                // The runner notes `embed` for every row, so the reader can count the rows of the
                // step.
                assert(self.embed_width >= 1);
                assert(self.embed.items.len == @as(usize, self.embed_width) * self.rows);
                // A missing rank would write zeros, so the check runs before the first write.
                for (self.entries.items) |e| {
                    if (@popCount(e.arrived) != e.ranks) return error.RankMissing;
                }

                const ne_embed: [4]u64 = .{ self.embed_width, self.rows, 1, 1 };
                const embed_name = @tagName(Checkpoint.embed);
                try files.tensor(self.step, embed_name, .f32, ne_embed, self.embed.items);

                var name_buf: [name_bytes_max]u8 = undefined;
                for (self.entries.items) |e| {
                    const bits = self.values.items[e.start..][0..e.len()];
                    const name = nameOf(&name_buf, e.cp, e.visit);
                    try files.tensor(self.step, name, e.kind, .{ e.len(), 1, 1, 1 }, bits);
                }
            }

            fn note(
                self: *StepDump,
                cp: Checkpoint,
                visit: ?u32,
                r: StepRow,
                rank: u32,
                kind: Kind,
                bits: []const u32,
            ) void {
                assert(bits.len >= 1);
                if (self.failed != null) return;

                if (cp == .embed) {
                    assert(rank == 0);
                    if (self.embed_width == 0) {
                        self.embed_width = @intCast(bits.len);
                    }
                    assert(bits.len == self.embed_width);
                    self.embed.appendSlice(self.gpa, bits) catch |err| {
                        self.failed = err;
                    };
                    return;
                }

                if (has_routes) {
                    if (self.routes) |rf| {
                        if (cp == .ffn_router_logits) {
                            rf.note(.logits, visit.?, r.pos, bits);
                        }
                        if (cp == .ffn_expert_ids) {
                            rf.note(.ids, visit.?, r.pos, bits);
                        }
                    }
                }

                const target = self.target orelse return;
                if (r.pos != target) return;
                if (!self.selection.keeps(cp, visit)) return;

                self.put(cp, visit, rank, kind, bits) catch |err| {
                    self.failed = err;
                };
            }

            fn put(
                self: *StepDump,
                cp: Checkpoint,
                visit: ?u32,
                rank: u32,
                kind: Kind,
                bits: []const u32,
            ) StepError!void {
                const ranks: u32 = if (perExpert(cp)) self.ranks else 1;
                if (rank >= ranks) return error.RankOutOfRange;

                const e = try self.entryOf(cp, visit, kind, @intCast(bits.len), ranks);
                assert(e.width == bits.len);
                const bit = @as(u32, 1) << @intCast(rank);
                if (e.arrived & bit != 0) return error.RankRepeated;

                e.arrived |= bit;
                const at = e.start + @as(usize, rank) * e.width;
                @memcpy(self.values.items[at..][0..e.width], bits);
            }

            /// The entry of (cp, visit) in this step: the last one with the key, or a new one. A
            /// step notes a key at most once per row, so the search from the end finds a key of
            /// this visit.
            fn entryOf(
                self: *StepDump,
                cp: Checkpoint,
                visit: ?u32,
                kind: Kind,
                width: u32,
                ranks: u32,
            ) Allocator.Error!*Entry {
                var i = self.entries.items.len;
                while (i > 0) {
                    i -= 1;
                    const e = &self.entries.items[i];
                    if (e.cp == cp and std.meta.eql(e.visit, visit)) return e;
                    // The ranks of a visit arrive before the next visit starts.
                    if (!std.meta.eql(e.visit, visit)) break;
                }

                const start = self.values.items.len;
                try self.values.appendNTimes(self.gpa, 0, @as(usize, width) * ranks);
                try self.entries.append(self.gpa, .{
                    .cp = cp,
                    .visit = visit,
                    .kind = kind,
                    .width = width,
                    .ranks = ranks,
                    .start = start,
                    .arrived = 0,
                });
                return &self.entries.items[self.entries.items.len - 1];
            }
        };

        /// The probe value that the runner calls. It writes into a `StepDump`.
        pub const Probe = struct {
            pub const active = true;

            dump: *StepDump,

            pub fn floats(
                self: Probe,
                cp: Checkpoint,
                v: ?u32,
                r: StepRow,
                part: u32,
                x: []const f32,
            ) void {
                self.dump.note(cp, v, r, part, .f32, @ptrCast(x));
            }

            pub fn ids(
                self: Probe,
                cp: Checkpoint,
                v: ?u32,
                r: StepRow,
                part: u32,
                x: []const u32,
            ) void {
                // An expert id is below the expert count, so it reads the same as an i32.
                for (x) |id| {
                    assert(id <= std.math.maxInt(i32));
                }
                self.dump.note(cp, v, r, part, .i32, x);
            }
        };

        /// The dump name of `cp` at `visit`: the bare name outside the visits.
        pub fn nameOf(buf: *[name_bytes_max]u8, cp: Checkpoint, visit: ?u32) []const u8 {
            const base = @tagName(cp);
            const v = visit orelse return base;
            return std.fmt.bufPrint(buf, "{s}-{d}", .{ base, v }) catch unreachable;
        }

        /// True for a checkpoint that holds one value set per expert rank.
        fn perExpert(cp: Checkpoint) bool {
            inline for (.{ "ffn_gate_up_proj", "ffn_situ", "ffn_down_proj" }) |name| {
                if (@hasField(Checkpoint, name) and cp == @field(Checkpoint, name)) return true;
            }

            return false;
        }
    };
}

// -- tests ------------------------------------------------------------------

const testing = std.testing;
const TestDump = Dump(InklingCheckpoint);

test "StepDump: embed keeps every row, the dump row keeps its ranks in rank order" {
    var dump: TestDump.StepDump = .init(testing.allocator, .all, 2);
    defer dump.deinit();
    const probe: TestDump.Probe = .{ .dump = &dump };

    dump.begin(0, 2, 5);
    const rows = [_]StepRow{
        .{ .slot = 0, .token = 1, .pos = 4, .want_logits = false },
        .{ .slot = 0, .token = 2, .pos = 5, .want_logits = true },
    };
    for (rows, 0..) |r, i| {
        const x: f32 = @floatFromInt(i);
        probe.floats(.embed, null, r, 0, &.{ x, x });
    }
    // Rank 1 arrives first, as an expert of a lower id.
    for (rows) |r| {
        probe.floats(.ffn_down_proj, 3, r, 1, &.{ 7, 8, 9 });
        probe.floats(.ffn_down_proj, 3, r, 0, &.{ 4, 5, 6 });
        probe.ids(.ffn_expert_ids, 3, r, 0, &.{ 11, 2 });
    }

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var files: DumpFiles = undefined;
    try files.create(testing.io, arena, tmp.dir, "dump");
    try dump.finish(&files);
    try files.flush();
    files.close(testing.io);

    const index = try tmp.dir.readFileAlloc(testing.io, "dump/index.tsv", arena, .limited(4096));
    try testing.expectEqualStrings(
        "event\tgraph\tname\top\ttype\tne0\tne1\tne2\tne3\toffset\n" ++
            "0\t0\tembed\tprobe\tf32\t2\t2\t1\t1\t0\n" ++
            "1\t0\tffn_down_proj-3\tprobe\tf32\t6\t1\t1\t1\t16\n" ++
            "2\t0\tffn_expert_ids-3\tprobe\ti32\t2\t1\t1\t1\t40\n",
        index,
    );
    const data = try tmp.dir.readFileAlloc(testing.io, "dump/data.bin", arena, .limited(4096));
    var floats: [10]f32 = undefined;
    @memcpy(std.mem.sliceAsBytes(&floats), data[0..40]);
    try testing.expectEqualSlices(f32, &.{ 0, 0, 1, 1, 4, 5, 6, 7, 8, 9 }, &floats);
    try testing.expectEqual(@as(u32, 11), std.mem.readInt(u32, data[40..44], .little));
}

test "StepDump: a step with no dump row writes embed alone, and the selection drops checkpoints" {
    var selection: TestDump.Selection = .{
        .checkpoints = .initOne(.ffn_residual),
        .visits = .initFull(),
    };
    var dump: TestDump.StepDump = .init(testing.allocator, selection, 1);
    defer dump.deinit();
    const probe: TestDump.Probe = .{ .dump = &dump };
    const r: StepRow = .{ .slot = 0, .token = 1, .pos = 0, .want_logits = true };

    dump.begin(0, 1, null);
    probe.floats(.embed, null, r, 0, &.{1});
    probe.floats(.ffn_residual, 0, r, 0, &.{2});
    try testing.expectEqual(@as(usize, 0), dump.entries.items.len);
    dump.embed.clearRetainingCapacity();

    dump.begin(1, 1, 0);
    probe.floats(.embed, null, r, 0, &.{1});
    probe.floats(.ffn_residual, 0, r, 0, &.{2});
    probe.floats(.ffn_post, 0, r, 0, &.{3});
    try testing.expectEqual(@as(usize, 1), dump.entries.items.len);
    try testing.expectEqual(InklingCheckpoint.ffn_residual, dump.entries.items[0].cp);
    dump.entries.clearRetainingCapacity();
    dump.values.clearRetainingCapacity();
    dump.embed.clearRetainingCapacity();

    // A visit outside the set drops a visited checkpoint. A checkpoint without a visit stays.
    selection.checkpoints.insert(.final_norm);
    selection.visits = .initEmpty();
    selection.visits.set(2);
    dump.selection = selection;
    dump.begin(2, 1, 0);
    probe.floats(.embed, null, r, 0, &.{1});
    probe.floats(.ffn_residual, 1, r, 0, &.{2});
    probe.floats(.ffn_residual, 2, r, 0, &.{3});
    probe.floats(.final_norm, null, r, 0, &.{4});
    try testing.expectEqual(@as(usize, 2), dump.entries.items.len);
    try testing.expectEqual(@as(?u32, 2), dump.entries.items[0].visit);
    try testing.expectEqual(InklingCheckpoint.final_norm, dump.entries.items[1].cp);
}

test "StepDump: a missing rank and a repeated rank are errors, not zeros" {
    var dump: TestDump.StepDump = .init(testing.allocator, .all, 2);
    defer dump.deinit();
    const probe: TestDump.Probe = .{ .dump = &dump };
    const r: StepRow = .{ .slot = 0, .token = 1, .pos = 0, .want_logits = true };

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    var files: DumpFiles = undefined;
    try files.create(testing.io, arena_state.allocator(), tmp.dir, "dump");
    defer files.close(testing.io);

    dump.begin(0, 1, 0);
    probe.floats(.embed, null, r, 0, &.{1});
    probe.floats(.ffn_down_proj, 0, r, 1, &.{ 4, 5 });
    try testing.expectError(error.RankMissing, dump.finish(&files));
    try testing.expectEqual(@as(u64, 0), files.event);

    dump.begin(1, 1, 0);
    probe.floats(.embed, null, r, 0, &.{1});
    probe.floats(.ffn_down_proj, 0, r, 0, &.{ 4, 5 });
    probe.floats(.ffn_down_proj, 0, r, 0, &.{ 4, 5 });
    try testing.expectError(error.RankRepeated, dump.finish(&files));

    dump.begin(2, 1, 0);
    probe.floats(.embed, null, r, 0, &.{1});
    probe.floats(.ffn_down_proj, 0, r, 2, &.{ 4, 5 });
    try testing.expectError(error.RankOutOfRange, dump.finish(&files));
}

test "RoutesFile: every row and visit becomes one record, with no target and no selection" {
    const none: TestDump.Selection = .{ .checkpoints = .initEmpty(), .visits = .initFull() };
    var dump: TestDump.StepDump = .init(testing.allocator, none, 2);
    defer dump.deinit();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var files: DumpFiles = undefined;
    try files.create(testing.io, arena, tmp.dir, "dump");
    defer files.close(testing.io);
    var routes: RoutesFile = undefined;
    try routes.create(testing.io, arena, tmp.dir, "routes.bin", 3, 2);
    defer routes.close(testing.io);
    dump.routes = &routes;
    const probe: TestDump.Probe = .{ .dump = &dump };

    dump.begin(0, 2, null);
    const rows = [_]StepRow{
        .{ .slot = 0, .token = 1, .pos = 6, .want_logits = false },
        .{ .slot = 0, .token = 2, .pos = 7, .want_logits = true },
    };
    for (rows) |r| {
        probe.floats(.embed, null, r, 0, &.{ 0, 0 });
    }
    for ([_]u32{ 0, 1 }) |visit| {
        for (rows) |r| {
            const base: f32 = @floatFromInt(10 * visit + r.pos);
            probe.floats(.ffn_router_logits, visit, r, 0, &.{ base, base + 0.5, base + 0.25 });
            probe.ids(.ffn_expert_ids, visit, r, 0, &.{ 2, visit });
            probe.floats(.ffn_route_weights, visit, r, 0, &.{ 1, 1 });
        }
    }
    try dump.finish(&files);
    try routes.flush();
    try testing.expectEqual(@as(u64, 4), routes.records);

    const bytes = try tmp.dir.readFileAlloc(testing.io, "routes.bin", arena, .limited(4096));
    const head = "zfroutes1\texperts\t3\tused\t2\n";
    try testing.expectStringStartsWith(bytes, head);
    const rec = RoutesFile.recordBytes(3, 2);
    try testing.expectEqual(head.len + 4 * rec, bytes.len);
    // The third record is visit 1 of position 6.
    const r2 = bytes[head.len + 2 * rec ..][0..rec];
    try testing.expectEqual(@as(u32, 6), std.mem.readInt(u32, r2[0..4], .little));
    try testing.expectEqual(@as(u32, 1), std.mem.readInt(u32, r2[4..8], .little));
    const first: f32 = @bitCast(std.mem.readInt(u32, r2[8..12], .little));
    try testing.expectEqual(@as(f32, 16), first);
    try testing.expectEqual(@as(u32, 2), std.mem.readInt(u32, r2[20..24], .little));
    try testing.expectEqual(@as(u32, 1), std.mem.readInt(u32, r2[24..28], .little));
    // The empty selection and the missing target keep the dump itself empty but for embed.
    try testing.expectEqual(@as(usize, 0), dump.entries.items.len);
}
