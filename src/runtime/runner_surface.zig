//! The build-time check of a runner. A family entry states the check for each of its runners, and
//! `Sessions` states the check for the part it reads.
//!
//! Comptime. The whole file runs at build time, so a runner that drifts from the table in
//! `README.md` stops the build and never reaches a device.

const std = @import("std");
const StepRow = @import("step_row.zig").StepRow;
const probe = @import("probe.zig");

// -- api --------------------------------------------------------------------

/// The whole surface of one runner: the single-row step, the swap hooks of a runner that
/// serves, and the plan value it takes at `init`.
pub fn requireSurface(comptime T: type, comptime Plan: type) void {
    requireStepSurface(T);
    if (@hasDecl(T, "evictSlot")) {
        requireSwapSurface(T);
    }

    requireProbeEntry(T);
    requirePlanValue(T, Plan);
}

/// The marker itself. Without it, `requireRecurrentHooks` passes on a runner that dropped both.
pub fn requireRecurrentState(comptime T: type) void {
    if (!@hasDecl(T, "has_recurrent_state") or !T.has_recurrent_state) {
        @compileError("runner surface: " ++ @typeName(T) ++ " holds recurrent state, " ++
            "so it must declare 'pub const has_recurrent_state = true'");
    }
}

/// The marker of a runner without recurrent state: absent or false. A generic runner states a
/// value for every family, so the check reads the value.
pub fn requireNoRecurrentState(comptime T: type) void {
    if (@hasDecl(T, "has_recurrent_state") and T.has_recurrent_state) {
        @compileError("runner surface: " ++ @typeName(T) ++ " holds no recurrent state, " ++
            "so its 'has_recurrent_state' must be false or absent");
    }
}

/// True when the runner type `T` declares the draft entries `draftStep` and `commitDrafts`. The
/// draft loop of `generate.decode` runs on such a runner when its `draft_rows_max` is positive.
/// `@hasDecl` sees only public declarations of another file, so both entries must be `pub`.
pub fn hasDraftEntries(comptime T: type) bool {
    return @hasDecl(T, "draftStep") and @hasDecl(T, "commitDrafts");
}

/// True when the runner type `T` declares the probe entry: the checkpoint enum `Checkpoint` and
/// `stepBatchProbed`. The dev command `dump` steps such a runner with a file probe.
pub fn hasProbeEntry(comptime T: type) bool {
    return @hasDecl(T, "Checkpoint") and @hasDecl(T, "stepBatchProbed");
}

/// The surface `Sessions` reads. The optional entries can be absent. `evictSlot` brings the swap
/// surface with it.
pub fn requireSessionsSurface(comptime T: type) void {
    requireFn(T, "stepBatch", &.{[]const StepRow}, void);
    requireFn(T, "maxStepRows", &.{}, u32);
    requireField(T, "logits", []f32);
    requireField(T, "n_slots", u32);
    requireField(T, "max_seq", u32);
    optionalFn(T, "logitRowsMax", &.{}, u32);
    optionalFn(T, "resetSlotState", &.{u32}, void);
    optionalFn(T, "cloneSlotState", &.{ u32, u32, u32 }, void);
    requireRecurrentHooks(T);
    requireDraftHooks(T);
    if (@hasDecl(T, "evictSlot")) {
        requireSwapSurface(T);
    }
}

// -- helpers ----------------------------------------------------------------

/// One field of the surface: the name and the exact type a consumer reads.
fn requireField(comptime T: type, comptime name: []const u8, comptime Want: type) void {
    if (!@hasField(T, name)) {
        @compileError("runner surface: " ++ @typeName(T) ++ " has no field '" ++ name ++ "'");
    }
    if (@FieldType(T, name) != Want) {
        @compileError("runner surface: " ++ @typeName(T) ++ "." ++ name ++ " is " ++
            @typeName(@FieldType(T, name)) ++ ", the surface states " ++ @typeName(Want));
    }
}

/// One method of the surface.
fn requireFn(
    comptime T: type,
    comptime name: []const u8,
    comptime params: []const type,
    comptime Payload: type,
) void {
    if (!@hasDecl(T, name)) {
        @compileError("runner surface: " ++ @typeName(T) ++ " has no declaration '" ++ name ++ "'");
    }

    checkFn(T, name, params, Payload);
}

/// A method that `Sessions` gates on `@hasDecl`. Absence is legal, and a wrong shape is not.
fn optionalFn(
    comptime T: type,
    comptime name: []const u8,
    comptime params: []const type,
    comptime Payload: type,
) void {
    if (@hasDecl(T, name)) {
        checkFn(T, name, params, Payload);
    }
}

/// The receiver, the arguments after it, and the value the method yields.
/// An error union counts as its payload, because each family declares its own error set.
fn checkFn(
    comptime T: type,
    comptime name: []const u8,
    comptime params: []const type,
    comptime Payload: type,
) void {
    // Resolve the function.
    const where = "runner surface: " ++ @typeName(T) ++ "." ++ name ++ " ";
    const info = @typeInfo(@TypeOf(@field(T, name)));
    if (info != .@"fn") @compileError(where ++ "is not a function");

    // Check the arity and the receiver.
    const f = info.@"fn";
    if (f.params.len != params.len + 1) {
        @compileError(where ++ "takes " ++ std.fmt.comptimePrint("{d}", .{f.params.len}) ++
            " arguments, the surface states " ++ std.fmt.comptimePrint("{d}", .{params.len + 1}));
    }

    const receiver = f.params[0].type orelse @compileError(where ++ "has a generic receiver");
    if (receiver != *T and receiver != *const T) {
        @compileError(
            where ++ "takes " ++ @typeName(receiver) ++ ", not a pointer to its own runner",
        );
    }

    // Check the type of each argument.
    inline for (params, 0..) |Want, i| {
        const got = f.params[i + 1].type orelse @compileError(where ++ "has a generic argument");
        if (got != Want) {
            @compileError(
                where ++ "argument " ++ std.fmt.comptimePrint("{d}", .{i + 1}) ++ " is " ++
                    @typeName(got) ++ ", the surface states " ++ @typeName(Want),
            );
        }
    }

    // Check the payload type.
    const ret = f.return_type orelse @compileError(where ++ "has a generic return type");
    const payload = switch (@typeInfo(ret)) {
        .error_union => |eu| eu.payload,
        else => ret,
    };

    if (payload != Payload) {
        @compileError(
            where ++ "yields " ++ @typeName(
                payload,
            ) ++ ", the surface states " ++ @typeName(Payload),
        );
    }
}

/// The slot hooks of a runner with recurrent state. The `has_recurrent_state` marker makes
/// the check require both hooks by name.
fn requireRecurrentHooks(comptime T: type) void {
    if (!@hasDecl(T, "has_recurrent_state")) return;
    if (@TypeOf(T.has_recurrent_state) != bool) {
        @compileError("runner surface: " ++ @typeName(T) ++ ".has_recurrent_state is " ++
            @typeName(@TypeOf(T.has_recurrent_state)) ++ ", the surface states bool");
    }
    if (!T.has_recurrent_state) return;

    inline for ([_][]const u8{ "resetSlotState", "cloneSlotState" }) |hook| {
        if (!@hasDecl(T, hook)) {
            @compileError("runner surface: " ++ @typeName(T) ++ " declares has_recurrent_state, " ++
                "so it must declare '" ++ hook ++ "'");
        }
    }
}

/// The commit of a runner that takes draft rows, and the count that sizes its verify run. The
/// draft loop of `generate.decode` reads both. A runner with one draft entry alone runs the plain
/// loop, so the check refuses it.
fn requireDraftHooks(comptime T: type) void {
    const one = @hasDecl(T, "draftStep") or @hasDecl(T, "commitDrafts");
    if (one and !hasDraftEntries(T)) {
        @compileError("runner surface: " ++ @typeName(T) ++ " declares one draft entry, " ++
            "so it must declare both 'draftStep' and 'commitDrafts'");
    }
    if (!hasDraftEntries(T)) return;

    checkFn(T, "commitDrafts", &.{ u32, u32 }, void);
    requireField(T, "draft_rows_max", u32);
}

/// The probe entry: `stepBatchProbed(rows, probe)` and `Checkpoint`. The probe argument is
/// generic, so `checkFn` cannot read it, and the check calls the step with `NoProbe(Checkpoint)`.
/// A `Checkpoint` without the step names nothing that a dump can run, so the check refuses it.
fn requireProbeEntry(comptime T: type) void {
    const where = "runner surface: " ++ @typeName(T);
    if (@hasDecl(T, "Checkpoint") and !@hasDecl(T, "stepBatchProbed")) {
        @compileError(where ++ " declares 'Checkpoint', so it must declare 'stepBatchProbed'");
    }
    if (!hasProbeEntry(T)) return;

    if (@TypeOf(T.Checkpoint) != type or @typeInfo(T.Checkpoint) != .@"enum") {
        @compileError(where ++ ".Checkpoint is not an enum type");
    }

    const info = @typeInfo(@TypeOf(@field(T, "stepBatchProbed")));
    if (info != .@"fn") @compileError(where ++ ".stepBatchProbed is not a function");
    const f = info.@"fn";
    if (f.params.len != 3) {
        @compileError(where ++ ".stepBatchProbed takes " ++
            std.fmt.comptimePrint("{d}", .{f.params.len}) ++ " arguments, the surface states 3");
    }
    if (f.params[0].type != *T) {
        @compileError(where ++ ".stepBatchProbed does not take a pointer to its own runner");
    }
    if (f.params[1].type != []const StepRow) {
        @compileError(where ++ ".stepBatchProbed argument 1 is not " ++ @typeName([]const StepRow));
    }

    const runner: *T = undefined;
    const Ret = @TypeOf(runner.stepBatchProbed(&.{}, probe.NoProbe(T.Checkpoint){}));
    const payload = switch (@typeInfo(Ret)) {
        .error_union => |eu| eu.payload,
        else => Ret,
    };
    if (payload != void) {
        @compileError(where ++ ".stepBatchProbed yields " ++ @typeName(payload) ++
            ", the surface states void");
    }
}

/// The pool surface plus the single-row `step` that `generate.decode` and `run` call.
fn requireStepSurface(comptime T: type) void {
    requireSessionsSurface(T);
    requireFn(T, "step", &.{ u32, u32 }, []f32);
}

/// The swap surface of a tiered pool: size, evict, and restore.
fn requireSwapSurface(comptime T: type) void {
    requireFn(T, "evictSlotBytesFor", &.{u32}, u64);
    requireFn(T, "evictSlot", &.{ u32, u32, []u8 }, void);
    requireFn(T, "restoreSlot", &.{ u32, u32, []const u8 }, void);
}

/// A runner takes its resource plan as a value at `init`, alone or as the `plan` field of an
/// options value, and cannot outgrow it. The argument position differs per family, so the check
/// finds the plan by type.
fn requirePlanValue(comptime T: type, comptime Plan: type) void {
    if (!@hasDecl(T, "init")) {
        @compileError("runner surface: " ++ @typeName(T) ++ " has no declaration 'init'");
    }

    const info = @typeInfo(@TypeOf(@field(T, "init")));
    if (info != .@"fn") {
        @compileError("runner surface: " ++ @typeName(T) ++ ".init is not a function");
    }

    comptime var reads_plan = false;
    inline for (info.@"fn".params) |p| {
        if (p.type) |ty| {
            const in_options = @typeInfo(ty) == .@"struct" and @hasField(ty, "plan") and
                @FieldType(ty, "plan") == Plan;
            if (ty == Plan or in_options) {
                reads_plan = true;
            }
        }
    }

    if (!reads_plan) {
        @compileError("runner surface: " ++ @typeName(T) ++ ".init takes no " ++ @typeName(Plan) ++
            ", so its shape is not a value the caller planned");
    }
}
