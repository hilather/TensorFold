//! Shared PLE n-gram table format detection and row decoding (FP8 E4M3 and 4-bit NVFP4).
//! Modified for Cinder fork (2026-12-14): added 4-bit NVFP4 group-16 decode path.
const std = @import("std");
const qwen4 = @import("qwen4");
const reader_mod = qwen4.reader;
const tensor_bytes = @import("tensor_bytes.zig");

pub const PleFormat = enum {
    fp8,
    nvfp4,
};

pub const PleInfo = struct {
    format: PleFormat,
    scale: f32,
};

pub const E2M1_LUT: [16]f32 = .{
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
};

pub inline fn roundBf16(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    if ((bits & 0x7fff_ffff) > 0x7f80_0000) return @intCast((bits >> 16) | 0x40);
    return @truncate((bits +% 0x7fff +% ((bits >> 16) & 1)) >> 16);
}

pub const FP8_E4M3_LUT: [256]f32 = blk: {
    @setEvalBranchQuota(2000);
    var lut: [256]f32 = undefined;
    for (0..256) |code_usize| {
        const code: u8 = @intCast(code_usize);
        const e: u32 = (code >> 3) & 15;
        const m: u32 = code & 7;
        if (e == 15 and m == 7) {
            lut[code_usize] = @bitCast(@as(u32, 0x7fc0_0000));
        } else {
            const sign: u32 = @as(u32, code & 128) << 24;
            if (e == 0) {
                const v: f32 = @as(f32, @floatFromInt(m)) * (1.0 / 512.0);
                lut[code_usize] = @bitCast(@as(u32, @bitCast(v)) | sign);
            } else {
                lut[code_usize] = @bitCast(sign | ((e + 120) << 23) | (m << 20));
            }
        }
    }
    break :blk lut;
};

pub inline fn fp8E4M3(code: u8) f32 {
    return FP8_E4M3_LUT[code];
}

/// Decode one FP8 E4M3 PLE row (`raw.len == out.len`) into BF16 using global `weight_scale`.
pub fn decodeFp8Row(raw: []const u8, weight_scale: f32, out: []u16) void {
    std.debug.assert(raw.len == out.len);
    for (out, 0..) |*dst, i| {
        dst.* = roundBf16(fp8E4M3(raw[i]) * weight_scale);
    }
}

/// Decode one NVFP4 group-16 PLE row into BF16.
/// `raw_nibbles` has length `out.len / 2` (low nibble = even index, high nibble = odd index).
/// `raw_scales` has length `out.len / 16` (one F8_E4M3 scale per 16 values).
/// Output BF16[i] = roundBf16(E2M1(nibble) * fp8E4M3(raw_scales[i / 16]) * scale_2).
pub fn decodeNvfp4Row(raw_nibbles: []const u8, raw_scales: []const u8, scale_2: f32, out: []u16) void {
    std.debug.assert(out.len % 16 == 0);
    std.debug.assert(raw_nibbles.len == out.len / 2);
    std.debug.assert(raw_scales.len == out.len / 16);
    const groups = out.len / 16;
    for (0..groups) |g| {
        const gs = fp8E4M3(raw_scales[g]) * scale_2;
        const n_base = g * 8;
        const o_base = g * 16;
        for (0..8) |b| {
            const packed_byte = raw_nibbles[n_base + b];
            const lo = packed_byte & 0x0f;
            const hi = (packed_byte >> 4) & 0x0f;
            out[o_base + b * 2] = roundBf16(E2M1_LUT[lo] * gs);
            out[o_base + b * 2 + 1] = roundBf16(E2M1_LUT[hi] * gs);
        }
    }
}

/// Inspect `shard_0.weight` to detect FP8 vs 4-bit NVFP4 PLE format and read its global scale.
pub fn detectFormatAndScale(r: *reader_mod.Reader, stem: []const u8, head_w: usize) !PleInfo {
    var nb: [240]u8 = undefined;
    const first_name = try std.fmt.bufPrint(&nb, "{s}.shard_0.weight", .{stem});
    const first = r.header.get(first_name) orelse return error.MissingTensor;
    var scale_buf: [4]u8 = undefined;
    if (first.dtype == .f8_e4m3) {
        if (first.rank != 2 or first.shape[1] != head_w) return error.InvalidPleShape;
        const sc_name = try std.fmt.bufPrint(&nb, "{s}.weight_scale", .{stem});
        const sc_raw = try tensor_bytes.slice(r, sc_name, 0, 4, &scale_buf);
        const sc: f32 = @bitCast(std.mem.readInt(u32, sc_raw[0..4], .little));
        return .{ .format = .fp8, .scale = sc };
    } else if (first.dtype == .u8) {
        if (head_w % 16 != 0 or first.rank != 2 or first.shape[1] != head_w / 2) return error.InvalidPleShape;
        const first_sc_name = try std.fmt.bufPrint(&nb, "{s}.shard_0.weight_scale", .{stem});
        const first_sc = r.header.get(first_sc_name) orelse return error.MissingTensor;
        if (first_sc.dtype != .f8_e4m3 or first_sc.rank != 2 or first_sc.shape[1] != head_w / 16) {
            return error.InvalidPleShape;
        }
        const sc2_name = try std.fmt.bufPrint(&nb, "{s}.weight_scale_2", .{stem});
        const sc2_raw = try tensor_bytes.slice(r, sc2_name, 0, 4, &scale_buf);
        const sc2: f32 = @bitCast(std.mem.readInt(u32, sc2_raw[0..4], .little));
        return .{ .format = .nvfp4, .scale = sc2 };
    }
    return error.UnsupportedPleDtype;
}

/// Row-sized PLE lookup supporting both FP8 and NVFP4 tables without mapping whole shards.
pub fn lookupPleRow(r: *reader_mod.Reader, stem: []const u8, row_in: usize, out: []u16, info: PleInfo) !void {
    var name_buf: [240]u8 = undefined;
    var id = row_in;
    const first_name = try std.fmt.bufPrint(&name_buf, "{s}.shard_0.weight", .{stem});
    const first = r.header.get(first_name) orelse return error.MissingTensor;
    var shard = id / first.shape[0];
    id -= shard * first.shape[0];
    var wn = try std.fmt.bufPrint(&name_buf, "{s}.shard_{d}.weight", .{ stem, shard });
    var t = r.header.get(wn) orelse return error.TokenOutOfRange;
    while (id >= t.shape[0]) {
        id -= t.shape[0];
        shard += 1;
        wn = try std.fmt.bufPrint(&name_buf, "{s}.shard_{d}.weight", .{ stem, shard });
        t = r.header.get(wn) orelse return error.TokenOutOfRange;
    }
    switch (info.format) {
        .fp8 => {
            var tmp: [512]u8 = undefined;
            const raw = try tensor_bytes.slice(r, wn, id * out.len, out.len, tmp[0..out.len]);
            decodeFp8Row(raw, info.scale, out);
        },
        .nvfp4 => {
            const nib_bytes = out.len / 2;
            const sc_bytes = out.len / 16;
            var tmp_nib: [256]u8 = undefined;
            var tmp_sc: [64]u8 = undefined;
            var sc_name_buf: [240]u8 = undefined;
            const sn = try std.fmt.bufPrint(&sc_name_buf, "{s}.shard_{d}.weight_scale", .{ stem, shard });
            const raw_nib = try tensor_bytes.slice(r, wn, id * nib_bytes, nib_bytes, tmp_nib[0..nib_bytes]);
            const raw_sc = try tensor_bytes.slice(r, sn, id * sc_bytes, sc_bytes, tmp_sc[0..sc_bytes]);
            decodeNvfp4Row(raw_nib, raw_sc, info.scale, out);
        },
    }
}

test "decodeNvfp4Row basic values and sign nibbles" {
    var nibs: [64]u8 = @splat(0);
    var scales: [8]u8 = @splat(0x38); // E4M3 0x38 = e=7, m=0 -> 1.0
    // Pack lo=2 (+1.0), hi=10 (-1.0) into byte 0; lo=7 (+6.0), hi=15 (-6.0) into byte 1
    nibs[0] = 0xA2;
    nibs[1] = 0xF7;
    scales[0] = 0x40; // e=8, m=0 -> 2.0
    var out: [128]u16 = undefined;
    decodeNvfp4Row(&nibs, &scales, 0.5, &out);
    // group 0: gs = 2.0 * 0.5 = 1.0
    try std.testing.expectEqual(roundBf16(1.0), out[0]);
    try std.testing.expectEqual(roundBf16(-1.0), out[1]);
    try std.testing.expectEqual(roundBf16(6.0), out[2]);
    try std.testing.expectEqual(roundBf16(-6.0), out[3]);
    try std.testing.expectEqual(roundBf16(0.0), out[4]);
}
