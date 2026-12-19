//! tritspeed v2 expert gears: the fixed-size block types routed experts are stored in for the phone engine.
//!
//! Each block holds QK weights and raw fp16 scales. The ternary gears are true {-1, 0, +1} planes times a scale:
//!
//! | Gear       | ggml type id | QK  | Bytes | Bits per weight | Values                                        |
//! |------------|--------------|-----|-------|-----------------|-----------------------------------------------|
//! | `ptq1_0`   | 203          | 128 | 28    | 1.75            | one ternary plane, one scale per 128          |
//! | `ptq2_0`   | 204          | 128 | 56    | 3.5             | two ternary planes, t1*d1 + t2*d2             |
//! | `tq1_0`    | 34 (stock)   | 256 | 54    | 1.6875          | one ternary plane, one scale per 256          |
//! | `ts_lm9`   | 200          | 256 | 106   | 3.3125          | 9-entry codebook (not ternary)                |
//! | `ts_lm16`  | 201          | 256 | 130   | 4.0625          | 16-entry codebook (not ternary)               |
//!
//! The decoders reproduce, value for value, llama.cpp's `dequantize_row_tq1_0` and tritspeed's
//! `dequantize_row_ts_{ptq1_0,ptq2_0,lm9,lm16}` (tritspeed patch 0010). `ts_gears_check.sh` compiles those C
//! references and compares every output bit with this file on random blocks.

const std = @import("std");

/// The largest block: decode buffers hold this many floats.
pub const QK: usize = 256;

pub const Gear = enum(u8) {
    tq1_0 = 0,
    lm9 = 1,
    lm16 = 2,
    ptq1_0 = 3,
    ptq2_0 = 4,

    /// Weights in one block.
    pub fn qk(g: Gear) usize {
        return switch (g) {
            .tq1_0, .lm9, .lm16 => 256,
            .ptq1_0, .ptq2_0 => 128,
        };
    }

    /// Bytes of one block.
    pub fn blockBytes(g: Gear) usize {
        return switch (g) {
            .tq1_0 => 54,
            .lm9 => 106,
            .lm16 => 130,
            .ptq1_0 => 28,
            .ptq2_0 => 56,
        };
    }

    /// The ggml type id the GGUF stores this gear's tensors as.
    pub fn ggmlType(g: Gear) u32 {
        return switch (g) {
            .tq1_0 => 34,
            .lm9 => 200,
            .lm16 => 201,
            .ptq1_0 => 203,
            .ptq2_0 => 204,
        };
    }

    pub fn fromGgmlType(t: u32) ?Gear {
        return switch (t) {
            34 => .tq1_0,
            200 => .lm9,
            201 => .lm16,
            203 => .ptq1_0,
            204 => .ptq2_0,
            else => null,
        };
    }

    /// True for the gears made only of {-1, 0, +1} planes and scales.
    pub fn isTernary(g: Gear) bool {
        return switch (g) {
            .tq1_0, .ptq1_0, .ptq2_0 => true,
            .lm9, .lm16 => false,
        };
    }

    /// Bytes of a row of `n` weights (n a multiple of the gear's block).
    pub fn rowBytes(g: Gear, n: usize) usize {
        std.debug.assert(n % g.qk() == 0);
        return (n / g.qk()) * g.blockBytes();
    }
};

/// tritspeed's default codebooks (patch 0010, `TS_LM9_CB_DEFAULT` / `TS_LM16_CB_DEFAULT`). A GGUF may override them
/// with `tritspeed.codebook.lm9` / `tritspeed.codebook.lm16`; the pack carries whichever the GGUF used.
pub const lm9_default = [9]f32{ -2.2515, -1.4738, -0.9171, -0.4424, 0.0, 0.4424, 0.9171, 1.4738, 2.2515 };
pub const lm16_default = [16]f32{
    -2.7326, -2.0690, -1.6180, -1.2562, -0.9424, -0.6568, -0.3881, -0.1284,
    0.1284,  0.3881,  0.6568,  0.9424,  1.2562,  1.6180,  2.0690,  2.7326,
};

pub const Codebooks = struct {
    lm9: [9]f32 = lm9_default,
    lm16: [16]f32 = lm16_default,
};

fn halfToF32(lo: u8, hi: u8) f32 {
    const bits: u16 = @as(u16, lo) | (@as(u16, hi) << 8);
    return @floatCast(@as(f16, @bitCast(bits)));
}

/// One base-3 digit, as llama.cpp extracts it: `((uint8_t)(q * pow3[n]) * 3) >> 8`, minus one.
inline fn trit(q: u8, pow3: u8) f32 {
    const shifted: u8 = q *% pow3;
    const xi: i16 = @intCast((@as(u16, shifted) * 3) >> 8);
    return @floatFromInt(xi - 1);
}

/// Decode one `tq1_0` block (54 bytes) into 256 floats.
pub fn decodeTq1_0(blk: []const u8, out: *[QK]f32) void {
    std.debug.assert(blk.len >= 54);
    const qs = blk[0..48];
    const qh = blk[48..52];
    const d = halfToF32(blk[52], blk[53]);
    const pow3 = [6]u8{ 1, 3, 9, 27, 81, 243 };
    var o: usize = 0;
    // qs[0..32]: 5 trits each, digit-major (all of digit 0, then digit 1, ...).
    for (0..5) |n| {
        for (0..32) |m| {
            out[o] = trit(qs[m], pow3[n]) * d;
            o += 1;
        }
    }
    // qs[32..48]: 5 trits each, the same order over 16 bytes.
    for (0..5) |n| {
        for (0..16) |m| {
            out[o] = trit(qs[32 + m], pow3[n]) * d;
            o += 1;
        }
    }
    // qh[0..4]: 4 trits each.
    for (0..4) |n| {
        for (0..4) |j| {
            out[o] = trit(qh[j], pow3[n]) * d;
            o += 1;
        }
    }
    std.debug.assert(o == QK);
}

/// Decode one `ts_lm9` block (106 bytes) into 256 floats with codebook `cb`.
pub fn decodeLm9(blk: []const u8, cb: *const [9]f32, out: *[QK]f32) void {
    std.debug.assert(blk.len >= 106);
    const d = halfToF32(blk[104], blk[105]);
    // qs: 48 little-endian u16, each five base-9 digits read by repeated "multiply by 9, take the top 16 bits".
    for (0..32) |m| {
        var w: u32 = std.mem.readInt(u16, blk[2 * m ..][0..2], .little);
        for (0..5) |n| {
            const p = w * 9;
            const dig: u32 = p >> 16;
            w = p & 0xFFFF;
            out[n * 32 + m] = cb[if (dig < 9) dig else 4] * d;
        }
    }
    for (0..16) |m| {
        var w: u32 = std.mem.readInt(u16, blk[2 * (32 + m) ..][0..2], .little);
        for (0..5) |n| {
            const p = w * 9;
            const dig: u32 = p >> 16;
            w = p & 0xFFFF;
            out[160 + n * 16 + m] = cb[if (dig < 9) dig else 4] * d;
        }
    }
    const qh = blk[96..104];
    for (0..8) |j| {
        const lo: u8 = qh[j] & 0x0F;
        const hi: u8 = qh[j] >> 4;
        out[240 + j] = cb[if (lo < 9) lo else 4] * d;
        out[248 + j] = cb[if (hi < 9) hi else 4] * d;
    }
}

/// Decode one `ts_lm16` block (130 bytes) into 256 floats with codebook `cb`.
pub fn decodeLm16(blk: []const u8, cb: *const [16]f32, out: *[QK]f32) void {
    std.debug.assert(blk.len >= 130);
    const d = halfToF32(blk[128], blk[129]);
    for (0..8) |g| {
        for (0..16) |j| {
            const b = blk[16 * g + j];
            out[32 * g + j] = cb[b & 0x0F] * d;
            out[32 * g + 16 + j] = cb[b >> 4] * d;
        }
    }
}

/// One 128-weight ternary plane (28 bytes: 26 bytes of trits, fp16 scale), as tritspeed's
/// `ggml_ts_dequant_ptq1_0_block`: written into `out`, or added to it when `accumulate`.
fn ptqPlane(blk: []const u8, out: *[128]f32, accumulate: bool) void {
    std.debug.assert(blk.len >= 28);
    const d = halfToF32(blk[26], blk[27]);
    const pow3 = [5]u8{ 1, 3, 9, 27, 81 };
    const Part = struct { first: usize, bytes: usize, digits: usize, base: usize };
    const parts = [3]Part{
        .{ .first = 0, .bytes = 16, .digits = 5, .base = 0 },
        .{ .first = 16, .bytes = 8, .digits = 5, .base = 80 },
        .{ .first = 24, .bytes = 2, .digits = 4, .base = 120 },
    };
    for (parts) |p| {
        for (0..p.digits) |n| {
            for (0..p.bytes) |m| {
                const v = trit(blk[p.first + m], pow3[n]) * d;
                const i = p.base + n * p.bytes + m;
                if (accumulate) out[i] += v else out[i] = v;
            }
        }
    }
}

/// Decode one `ptq1_0` block (28 bytes) into 128 floats.
pub fn decodePtq1_0(blk: []const u8, out: *[128]f32) void {
    ptqPlane(blk, out, false);
}

/// Decode one `ptq2_0` block (two planes, 56 bytes) into 128 floats: plane 1, then plane 2 added.
pub fn decodePtq2_0(blk: []const u8, out: *[128]f32) void {
    std.debug.assert(blk.len >= 56);
    ptqPlane(blk[0..28], out, false);
    ptqPlane(blk[28..56], out, true);
}

/// Decode one block of gear `g` into `out[0 .. g.qk()]`.
pub fn decodeBlock(g: Gear, blk: []const u8, cbs: *const Codebooks, out: []f32) void {
    std.debug.assert(out.len >= g.qk());
    switch (g) {
        .tq1_0 => decodeTq1_0(blk, out[0..256]),
        .lm9 => decodeLm9(blk, &cbs.lm9, out[0..256]),
        .lm16 => decodeLm16(blk, &cbs.lm16, out[0..256]),
        .ptq1_0 => decodePtq1_0(blk, out[0..128]),
        .ptq2_0 => decodePtq2_0(blk, out[0..128]),
    }
}

/// Decode a row of `out.len` weights (a multiple of the gear's block) stored as consecutive blocks of gear `g`.
pub fn decodeRow(g: Gear, row: []const u8, cbs: *const Codebooks, out: []f32) void {
    const qk = g.qk();
    std.debug.assert(out.len % qk == 0);
    const nb = out.len / qk;
    std.debug.assert(row.len >= nb * g.blockBytes());
    for (0..nb) |b| {
        decodeBlock(g, row[b * g.blockBytes() ..][0..g.blockBytes()], cbs, out[b * qk ..][0..qk]);
    }
}

// ---------------------------------------------------------------- tests (no files needed)

test "block sizes match the C structs" {
    try std.testing.expectEqual(@as(usize, 54), Gear.tq1_0.blockBytes());
    try std.testing.expectEqual(@as(usize, 106), Gear.lm9.blockBytes());
    try std.testing.expectEqual(@as(usize, 130), Gear.lm16.blockBytes());
    try std.testing.expectEqual(@as(usize, 28), Gear.ptq1_0.blockBytes());
    try std.testing.expectEqual(@as(usize, 56), Gear.ptq2_0.blockBytes());
    try std.testing.expect(Gear.ptq2_0.isTernary() and !Gear.lm9.isTernary());
    try std.testing.expectEqual(Gear.lm9, Gear.fromGgmlType(200).?);
    try std.testing.expect(Gear.fromGgmlType(1) == null);
}

/// The packing llama.cpp's quantize_row_tq1_0_ref uses: 5 trits a byte as ceil(sum(t_k * 3^(4-k)) * 256 / 243).
fn packTrits5(t: [5]u8) u8 {
    var q: u16 = 0;
    for (t) |x| q = q * 3 + x;
    return @intCast((q * 256 + 242) / 243);
}

fn packTrits4(t: [4]u8) u8 {
    var q: u16 = 0;
    for (t) |x| q = q * 3 + x;
    q *= 3; // the fifth (unused) digit is zero
    return @intCast((q * 256 + 242) / 243);
}

test "tq1_0 decodes known trits in llama.cpp's order" {
    // Weight i gets trit (i % 3); pack as quantize_row_tq1_0_ref does.
    var want: [QK]u8 = undefined;
    for (&want, 0..) |*w, i| w.* = @intCast(i % 3);
    var blk: [54]u8 = undefined;
    for (0..32) |m| {
        var t: [5]u8 = undefined;
        for (0..5) |n| t[n] = want[n * 32 + m];
        blk[m] = packTrits5(t);
    }
    for (0..16) |m| {
        var t: [5]u8 = undefined;
        for (0..5) |n| t[n] = want[160 + n * 16 + m];
        blk[32 + m] = packTrits5(t);
    }
    for (0..4) |j| {
        var t: [4]u8 = undefined;
        for (0..4) |n| t[n] = want[240 + n * 4 + j];
        blk[48 + j] = packTrits4(t);
    }
    const d: f16 = 0.5;
    const db: u16 = @bitCast(d);
    blk[52] = @truncate(db);
    blk[53] = @truncate(db >> 8);
    var out: [QK]f32 = undefined;
    decodeTq1_0(&blk, &out);
    for (out, 0..) |v, i| {
        const t: f32 = @floatFromInt(@as(i32, want[i]) - 1);
        try std.testing.expectEqual(t * 0.5, v);
    }
}

fn packLm9u16(dg: [5]u8) u16 {
    // tritspeed's ggml_ts_lm9_pack5: ceil(v * 65536 / 59049) over the base-9 number v.
    const v: u32 = @as(u32, dg[0]) * 6561 + @as(u32, dg[1]) * 729 + @as(u32, dg[2]) * 81 + @as(u32, dg[3]) * 9 + dg[4];
    return @intCast((@as(u64, v) * 65536 + 59048) / 59049);
}

test "lm9 decodes every digit in every position" {
    var idx: [QK]u8 = undefined;
    for (&idx, 0..) |*w, i| w.* = @intCast((i * 7 + i / 9) % 9);
    var blk: [106]u8 = undefined;
    for (0..32) |m| {
        var dg: [5]u8 = undefined;
        for (0..5) |n| dg[n] = idx[n * 32 + m];
        std.mem.writeInt(u16, blk[2 * m ..][0..2], packLm9u16(dg), .little);
    }
    for (0..16) |m| {
        var dg: [5]u8 = undefined;
        for (0..5) |n| dg[n] = idx[160 + n * 16 + m];
        std.mem.writeInt(u16, blk[2 * (32 + m) ..][0..2], packLm9u16(dg), .little);
    }
    for (0..8) |j| blk[96 + j] = idx[240 + j] | (idx[248 + j] << 4);
    const d: f16 = 1.0;
    const db: u16 = @bitCast(d);
    blk[104] = @truncate(db);
    blk[105] = @truncate(db >> 8);
    var out: [QK]f32 = undefined;
    decodeLm9(&blk, &lm9_default, &out);
    for (out, 0..) |v, i| try std.testing.expectEqual(lm9_default[idx[i]], v);
}

test "lm16 split-half nibbles" {
    var blk: [130]u8 = undefined;
    for (0..128) |i| blk[i] = @intCast((i * 37) & 0xFF);
    const d: f16 = -2.0;
    const db: u16 = @bitCast(d);
    blk[128] = @truncate(db);
    blk[129] = @truncate(db >> 8);
    var out: [QK]f32 = undefined;
    decodeLm16(&blk, &lm16_default, &out);
    for (0..8) |g| for (0..16) |j| {
        const b = blk[16 * g + j];
        try std.testing.expectEqual(lm16_default[b & 15] * -2.0, out[32 * g + j]);
        try std.testing.expectEqual(lm16_default[b >> 4] * -2.0, out[32 * g + 16 + j]);
    };
}

// ---------------------------------------------------------------- C reference comparison (ts_gears_check.sh)

/// A whole file through libc, as the engine reads its files (tests link libc: `zig test -lc`).
pub fn readWholeFile(a: std.mem.Allocator, path: [*:0]const u8) ![]u8 {
    const fd = std.c.open(path, .{ .ACCMODE = .RDONLY });
    if (fd < 0) return error.OpenFailed;
    defer _ = std.c.close(fd);
    const end = std.c.lseek(fd, 0, std.c.SEEK.END);
    if (end < 0) return error.SeekFailed;
    const buf = try a.alloc(u8, @intCast(end));
    errdefer a.free(buf);
    var done: usize = 0;
    while (done < buf.len) {
        const n = std.c.pread(fd, buf.ptr + done, buf.len - done, @intCast(done));
        if (n < 0) {
            if (std.c._errno().* == @intFromEnum(std.c.E.INTR)) continue;
            return error.ReadFailed;
        }
        if (n == 0) return error.ShortRead;
        done += @intCast(n);
    }
    return buf;
}

// Reads the vectors file `ts_gears_ref` writes (TS_GEARS_REF=<path>): for each case a u8 gear, a u32 block count,
// the blocks, then the reference floats. Skipped when the variable is unset.
test "bit-identical to the C references" {
    const path = std.c.getenv("TS_GEARS_REF") orelse return error.SkipZigTest;
    const data = try readWholeFile(std.testing.allocator, path);
    defer std.testing.allocator.free(data);
    const cbs = Codebooks{};
    var off: usize = 0;
    var cases: usize = 0;
    var values: usize = 0;
    while (off < data.len) {
        const g: Gear = @enumFromInt(data[off]);
        const nb = std.mem.readInt(u32, data[off + 1 ..][0..4], .little);
        off += 5;
        const blocks = data[off..][0 .. nb * g.blockBytes()];
        off += blocks.len;
        const out = try std.testing.allocator.alloc(f32, nb * g.qk());
        defer std.testing.allocator.free(out);
        decodeRow(g, blocks, &cbs, out);
        for (out) |v| {
            const want: u32 = std.mem.readInt(u32, data[off..][0..4], .little);
            off += 4;
            try std.testing.expectEqual(want, @as(u32, @bitCast(v)));
        }
        cases += 1;
        values += out.len;
    }
    try std.testing.expect(cases >= 5);
    std.debug.print("ts_gears: {d} cases, {d} values bit-identical to the C references\n", .{ cases, values });
}
