//! experts_ts.bin: the routed experts of a tritspeed-format Qwen4, one aligned record per expert, as ts_pack.py
//! writes them (the layout is documented there). This file reads the header and the index and decodes a record;
//! the expert cache reads records with one direct read each.

const std = @import("std");
const gears = @import("ts_gears.zig");

pub const magic = "TFVTSPK1".*;
pub const version: u32 = 1;
pub const header_bytes: usize = 4096;
pub const index_entry_bytes: usize = 24;

pub const Header = struct {
    n_layers: u32,
    n_experts: u32,
    d_model: u32,
    d_ff: u32,
    alignment: u32,
    index_off: u64,
    index_bytes: u64,
    data_off: u64,
    file_bytes: u64,
    codebooks: gears.Codebooks,
    rot_in_dim: u32,
    rot_mid_dim: u32,
    rot_in_off: u64,
    rot_mid_off: u64,
    source_sig: [32]u8,
};

pub const Entry = struct {
    off: u64,
    gate_up_bytes: u32,
    down_bytes: u32,
    gate_up_gear: gears.Gear,
    down_gear: gears.Gear,

    pub fn recordBytes(e: Entry) usize {
        return @as(usize, e.gate_up_bytes) + e.down_bytes;
    }
};

pub const Error = error{ BadMagic, BadVersion, BadHeader, BadIndex, ShortRead, OpenFailed };

fn rd32(b: []const u8, at: usize) u32 {
    return std.mem.readInt(u32, b[at..][0..4], .little);
}
fn rd64(b: []const u8, at: usize) u64 {
    return std.mem.readInt(u64, b[at..][0..8], .little);
}
fn rdf32(b: []const u8, at: usize) f32 {
    return @bitCast(rd32(b, at));
}

/// Parse and check the 4096-byte header. `file_bytes` is the file's real size.
pub fn parseHeader(b: []const u8, file_bytes: u64) Error!Header {
    if (b.len < header_bytes) return error.ShortRead;
    if (!std.mem.eql(u8, b[0..8], &magic)) return error.BadMagic;
    if (rd32(b, 8) != version) return error.BadVersion;
    var h: Header = .{
        .n_layers = rd32(b, 12),
        .n_experts = rd32(b, 16),
        .d_model = rd32(b, 20),
        .d_ff = rd32(b, 24),
        .alignment = rd32(b, 28),
        .index_off = rd64(b, 32),
        .index_bytes = rd64(b, 40),
        .data_off = rd64(b, 48),
        .file_bytes = rd64(b, 56),
        .codebooks = .{},
        .rot_in_dim = rd32(b, 164),
        .rot_mid_dim = rd32(b, 168),
        .rot_in_off = rd64(b, 172),
        .rot_mid_off = rd64(b, 180),
        .source_sig = b[188..220].*,
    };
    for (0..9) |i| h.codebooks.lm9[i] = rdf32(b, 64 + 4 * i);
    for (0..16) |i| h.codebooks.lm16[i] = rdf32(b, 100 + 4 * i);
    for (h.codebooks.lm9) |v| if (!std.math.isFinite(v)) return error.BadHeader;
    for (h.codebooks.lm16) |v| if (!std.math.isFinite(v)) return error.BadHeader;
    const entries = @as(u64, h.n_layers) * h.n_experts;
    if (h.n_layers == 0 or h.n_experts == 0 or h.d_model == 0 or h.d_ff == 0) return error.BadHeader;
    if (h.d_model % gears.QK != 0 or h.d_ff % gears.QK != 0) return error.BadHeader;
    if (h.alignment == 0 or h.alignment % 4096 != 0) return error.BadHeader;
    if (h.file_bytes != file_bytes) return error.BadHeader;
    // Every range check below is written so it cannot overflow: end = off + len is never formed unchecked.
    const want_index = std.math.mul(u64, entries, index_entry_bytes) catch return error.BadHeader;
    if (h.index_off < header_bytes or h.index_bytes != want_index) return error.BadHeader;
    if (!inRange(h.index_off, h.index_bytes, h.file_bytes)) return error.BadHeader;
    const index_end = h.index_off + h.index_bytes;
    if (h.data_off % h.alignment != 0 or h.data_off < index_end or h.data_off > h.file_bytes) return error.BadHeader;
    // Signs: offset 0 means "none", and then the dimension must be 0 too; a dimension needs a real range.
    if ((h.rot_in_off == 0) != (h.rot_in_dim == 0)) return error.BadHeader;
    if ((h.rot_mid_off == 0) != (h.rot_mid_dim == 0)) return error.BadHeader;
    if (h.rot_in_off != 0 and (h.rot_in_off < index_end or !inRange(h.rot_in_off, h.rot_in_dim, h.data_off)))
        return error.BadHeader;
    if (h.rot_mid_off != 0 and (h.rot_mid_off < index_end or !inRange(h.rot_mid_off, h.rot_mid_dim, h.data_off)))
        return error.BadHeader;
    return h;
}

/// True when [off, off + len) lies inside [0, limit), without forming off + len.
fn inRange(off: u64, len: u64, limit: u64) bool {
    return off <= limit and len <= limit - off;
}

/// Parse and check index entry `i` (layer-major: i = layer * n_experts + expert).
pub fn parseEntry(h: *const Header, index: []const u8, i: usize) Error!Entry {
    const at = i * index_entry_bytes;
    if (at + index_entry_bytes > index.len) return error.BadIndex;
    const gu_g = std.enums.fromInt(gears.Gear, index[at + 16]) orelse return error.BadIndex;
    const dn_g = std.enums.fromInt(gears.Gear, index[at + 17]) orelse return error.BadIndex;
    const e: Entry = .{
        .off = rd64(index, at),
        .gate_up_bytes = rd32(index, at + 8),
        .down_bytes = rd32(index, at + 12),
        .gate_up_gear = gu_g,
        .down_gear = dn_g,
    };
    for (index[at + 18 .. at + 24]) |z| if (z != 0) return error.BadIndex;
    const want_gu = std.math.mul(u64, @as(u64, gu_g.rowBytes(h.d_model)), 2 * @as(u64, h.d_ff)) catch return error.BadIndex;
    const want_dn = std.math.mul(u64, @as(u64, dn_g.rowBytes(h.d_ff)), h.d_model) catch return error.BadIndex;
    if (e.gate_up_bytes != want_gu or e.down_bytes != want_dn) return error.BadIndex;
    if (e.off % h.alignment != 0 or e.off < h.data_off or !inRange(e.off, e.recordBytes(), h.file_bytes))
        return error.BadIndex;
    return e;
}

/// Decode one expert's record: gate_up into `gate_up` (2*d_ff rows of d_model), down into `down` (d_model rows of
/// d_ff), row-major, as the GGUF stores them.
pub fn decodeRecord(h: *const Header, e: Entry, rec: []const u8, gate_up: []f32, down: []f32) void {
    std.debug.assert(rec.len >= e.recordBytes());
    std.debug.assert(gate_up.len == 2 * @as(usize, h.d_ff) * h.d_model and down.len == @as(usize, h.d_model) * h.d_ff);
    gears.decodeRow(e.gate_up_gear, rec[0..e.gate_up_bytes], &h.codebooks, gate_up);
    gears.decodeRow(e.down_gear, rec[e.gate_up_bytes..][0..e.down_bytes], &h.codebooks, down);
}

// ---------------------------------------------------------------- tests

fn synthHeader(buf: *[header_bytes]u8, file_bytes: u64) void {
    @memset(buf, 0);
    @memcpy(buf[0..8], &magic);
    std.mem.writeInt(u32, buf[8..12], version, .little);
    std.mem.writeInt(u32, buf[12..16], 2, .little); // layers
    std.mem.writeInt(u32, buf[16..20], 4, .little); // experts
    std.mem.writeInt(u32, buf[20..24], 512, .little);
    std.mem.writeInt(u32, buf[24..28], 256, .little);
    std.mem.writeInt(u32, buf[28..32], 4096, .little);
    std.mem.writeInt(u64, buf[32..40], 4096, .little);
    std.mem.writeInt(u64, buf[40..48], 8 * index_entry_bytes, .little);
    std.mem.writeInt(u64, buf[48..56], 8192, .little);
    std.mem.writeInt(u64, buf[56..64], file_bytes, .little);
    for (0..9) |i| std.mem.writeInt(u32, buf[64 + 4 * i ..][0..4], @bitCast(gears.lm9_default[i]), .little);
    for (0..16) |i| std.mem.writeInt(u32, buf[100 + 4 * i ..][0..4], @bitCast(gears.lm16_default[i]), .little);
}

test "header checks refuse what they should" {
    var b: [header_bytes]u8 = undefined;
    synthHeader(&b, 1 << 20);
    const h = try parseHeader(&b, 1 << 20);
    try std.testing.expectEqual(@as(u32, 512), h.d_model);
    try std.testing.expectError(error.BadHeader, parseHeader(&b, (1 << 20) + 1)); // size differs from the file
    b[0] = 'X';
    try std.testing.expectError(error.BadMagic, parseHeader(&b, 1 << 20));
    synthHeader(&b, 1 << 20);
    std.mem.writeInt(u64, b[40..48], 7 * index_entry_bytes, .little); // index too short for 2 x 4 experts
    try std.testing.expectError(error.BadHeader, parseHeader(&b, 1 << 20));
    synthHeader(&b, 1 << 20);
    std.mem.writeInt(u64, b[48..56], 8192 + 512, .little); // data not aligned
    try std.testing.expectError(error.BadHeader, parseHeader(&b, 1 << 20));
    synthHeader(&b, 1 << 20);
    std.mem.writeInt(u32, b[64..68], 0x7fc00000, .little); // NaN in a codebook
    try std.testing.expectError(error.BadHeader, parseHeader(&b, 1 << 20));
}

test "index entries are checked against the dims" {
    var b: [header_bytes]u8 = undefined;
    synthHeader(&b, 1 << 22);
    const h = try parseHeader(&b, 1 << 22);
    var idx: [8 * index_entry_bytes]u8 = @splat(0);
    const gu: u32 = @intCast(gears.Gear.ptq1_0.rowBytes(512) * 2 * 256);
    const dn: u32 = @intCast(gears.Gear.ptq2_0.rowBytes(256) * 512);
    std.mem.writeInt(u64, idx[0..8], 8192, .little);
    std.mem.writeInt(u32, idx[8..12], gu, .little);
    std.mem.writeInt(u32, idx[12..16], dn, .little);
    idx[16] = @intFromEnum(gears.Gear.ptq1_0);
    idx[17] = @intFromEnum(gears.Gear.ptq2_0);
    const e = try parseEntry(&h, &idx, 0);
    try std.testing.expectEqual(gears.Gear.ptq2_0, e.down_gear);
    idx[17] = 9; // no such gear
    try std.testing.expectError(error.BadIndex, parseEntry(&h, &idx, 0));
    idx[17] = @intFromEnum(gears.Gear.lm9); // the length no longer fits the gear
    try std.testing.expectError(error.BadIndex, parseEntry(&h, &idx, 0));
    idx[17] = @intFromEnum(gears.Gear.ptq2_0);
    std.mem.writeInt(u64, idx[0..8], 8192 + 4, .little); // unaligned record
    try std.testing.expectError(error.BadIndex, parseEntry(&h, &idx, 0));
}

test "wrapping offsets and sizes are refused" {
    const big: u64 = std.math.maxInt(u64);
    var b: [header_bytes]u8 = undefined;
    // index range that wraps past 2^64
    synthHeader(&b, 1 << 20);
    std.mem.writeInt(u64, b[32..40], big - 15, .little);
    try std.testing.expectError(error.BadHeader, parseHeader(&b, 1 << 20));
    // entries * 24 that wraps: 2^32-1 layers and experts
    synthHeader(&b, 1 << 20);
    std.mem.writeInt(u32, b[12..16], 0xffff_ffff, .little);
    std.mem.writeInt(u32, b[16..20], 0xffff_ffff, .little);
    const wrapped = (@as(u64, 0xffff_ffff) * 0xffff_ffff) *% index_entry_bytes;
    std.mem.writeInt(u64, b[40..48], wrapped, .little);
    std.mem.writeInt(u64, b[32..40], 8192 -% wrapped, .little);
    try std.testing.expectError(error.BadHeader, parseHeader(&b, 1 << 20));
    // sign range that wraps
    synthHeader(&b, 1 << 20);
    std.mem.writeInt(u32, b[164..168], 768, .little);
    std.mem.writeInt(u64, b[172..180], big - 511, .little);
    try std.testing.expectError(error.BadHeader, parseHeader(&b, 1 << 20));
    // a sign dimension with offset 0, and an offset with dimension 0
    synthHeader(&b, 1 << 20);
    std.mem.writeInt(u32, b[168..172], 512, .little);
    try std.testing.expectError(error.BadHeader, parseHeader(&b, 1 << 20));
    synthHeader(&b, 1 << 20);
    std.mem.writeInt(u64, b[180..188], 4096 + 8 * index_entry_bytes, .little);
    try std.testing.expectError(error.BadHeader, parseHeader(&b, 1 << 20));
    // a record whose end wraps
    synthHeader(&b, 1 << 22);
    const h = try parseHeader(&b, 1 << 22);
    var idx: [8 * index_entry_bytes]u8 = @splat(0);
    const gu: u32 = @intCast(gears.Gear.tq1_0.rowBytes(512) * 2 * 256);
    const dn: u32 = @intCast(gears.Gear.tq1_0.rowBytes(256) * 512);
    const rec: u64 = @as(u64, gu) + dn;
    std.mem.writeInt(u64, idx[0..8], (0 -% rec) & ~@as(u64, 4095), .little);
    std.mem.writeInt(u32, idx[8..12], gu, .little);
    std.mem.writeInt(u32, idx[12..16], dn, .little);
    try std.testing.expectError(error.BadIndex, parseEntry(&h, &idx, 0));
    // gate_up size whose product overflows u64 (lm16, dims near 2^32)
    var h2 = h;
    h2.d_model = 4294967040;
    h2.d_ff = 4294967040;
    idx[16] = @intFromEnum(gears.Gear.lm16);
    try std.testing.expectError(error.BadIndex, parseEntry(&h2, &idx, 0));
}

// The pack ts_pack.py --self-test writes (TS_PACK_SYNTH=<dir>): every record must decode to exactly the floats
// the Python decoder wrote to expected.f32 from the GGUF.
test "synthetic pack decodes like the GGUF" {
    const dir = std.c.getenv("TS_PACK_SYNTH") orelse return error.SkipZigTest;
    const a = std.testing.allocator;
    var pbuf: [4096]u8 = undefined;
    const pack_path = try std.fmt.bufPrintSentinel(&pbuf, "{s}/experts_ts.bin", .{std.mem.span(dir)}, 0);
    const data = try gears.readWholeFile(a, pack_path.ptr);
    defer a.free(data);
    var ebuf: [4096]u8 = undefined;
    const exp_path = try std.fmt.bufPrintSentinel(&ebuf, "{s}/expected.f32", .{std.mem.span(dir)}, 0);
    const want = try gears.readWholeFile(a, exp_path.ptr);
    defer a.free(want);

    const h = try parseHeader(data, data.len);
    const index = data[h.index_off..][0..h.index_bytes];
    const gu = try a.alloc(f32, 2 * @as(usize, h.d_ff) * h.d_model);
    defer a.free(gu);
    const dn = try a.alloc(f32, @as(usize, h.d_model) * h.d_ff);
    defer a.free(dn);
    var off: usize = 0;
    var seen: [5]usize = @splat(0);
    for (0..@as(usize, h.n_layers) * h.n_experts) |i| {
        const e = try parseEntry(&h, index, i);
        seen[@intFromEnum(e.gate_up_gear)] += 1;
        seen[@intFromEnum(e.down_gear)] += 1;
        decodeRecord(&h, e, data[e.off..][0..e.recordBytes()], gu, dn);
        for ([2][]f32{ gu, dn }) |part| {
            try std.testing.expectEqualSlices(u8, want[off..][0 .. part.len * 4], std.mem.sliceAsBytes(part));
            off += part.len * 4;
        }
    }
    try std.testing.expectEqual(want.len, off);
    for (seen) |n| try std.testing.expect(n > 0); // every gear was exercised
    if (h.rot_in_off != 0) for (data[h.rot_in_off..][0..h.rot_in_dim]) |s| {
        try std.testing.expect(s == 1 or s == 0xFF);
    };
    std.debug.print("ts_pack: {d} experts decode identically to the GGUF\n", .{@as(usize, h.n_layers) * h.n_experts});
}
