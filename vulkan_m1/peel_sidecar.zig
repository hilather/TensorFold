//! peel_sidecar.bin (TFTSPL1): per-expert FP16 low-rank peel/residual sidecars for TritSpeed Vulkan MoE.
//! Layout (little-endian):
//!   [0..64)   Header:
//!     magic[8] = "TFTSPL1\0", version = 1 (u32), n_layers (u32), n_experts (u32),
//!     d_model (u32), d_ff (u32), flags (u32: bit0=rotated, bit1=1p_only), reserved[7] (u32)
//!   [64 .. 64 + n_layers * 32)  Per-layer table (32 bytes each):
//!     rank (u32, 0=absent), e_lr (u32), a_off_u16 (u64), b_off_u16 (u64), reserved (u64)
//!   Followed by A_blob (total_a_u16 * 2 bytes, FP16) and B_blob (total_b_u16 * 2 bytes, FP16).
//!   For each active layer L with rank r and e_lr experts:
//!     A_blob[a_off_u16 ..]: gate_A [e_lr, r, d_model], up_A [e_lr, r, d_model], down_A [e_lr, r, d_ff]
//!     B_blob[b_off_u16 ..]: gate_B [e_lr, d_ff, r],    up_B [e_lr, d_ff, r],    down_B [e_lr, d_model, r]

const std = @import("std");

pub const magic = "TFTSPL1\x00".*;
pub const version: u32 = 1;
pub const header_bytes: usize = 64;
pub const layer_entry_bytes: usize = 32;

pub const Header = struct {
    n_layers: u32,
    n_experts: u32,
    d_model: u32,
    d_ff: u32,
    flags: u32,

    pub fn isRotated(self: Header) bool {
        return (self.flags & 1) != 0;
    }
    pub fn is1pOnly(self: Header) bool {
        return (self.flags & 2) != 0;
    }
};

pub const LayerDesc = struct {
    rank: u32,
    e_lr: u32,
    ga_off: u32,
    ua_off: u32,
    da_off: u32,
    gb_off: u32,
    ub_off: u32,
    db_off: u32,
};

pub const PeelPack = struct {
    hdr: Header,
    layers: []LayerDesc,
    a_f16: []u16,
    b_f16: []u16,

    pub fn deinit(self: *PeelPack, a: std.mem.Allocator) void {
        a.free(self.layers);
        a.free(self.a_f16);
        a.free(self.b_f16);
    }

    pub fn layerFor(self: *const PeelPack, layer_idx: u32) ?LayerDesc {
        if (layer_idx >= self.layers.len) return null;
        const ld = self.layers[layer_idx];
        return if (ld.rank > 0) ld else null;
    }
};

pub const Error = error{
    BadMagic,
    BadVersion,
    BadHeader,
    BadLayerTable,
    Truncated,
    OpenFailed,
    ReadFailed,
    Overflow,
};

fn rd32(b: []const u8, at: usize) u32 {
    return std.mem.readInt(u32, b[at..][0..4], .little);
}
fn rd64(b: []const u8, at: usize) u64 {
    return std.mem.readInt(u64, b[at..][0..8], .little);
}

pub fn parseBytes(a: std.mem.Allocator, raw: []const u8) (Error || std.mem.Allocator.Error)!PeelPack {
    if (raw.len < header_bytes) return error.Truncated;
    if (!std.mem.eql(u8, raw[0..8], &magic)) return error.BadMagic;
    if (rd32(raw, 8) != version) return error.BadVersion;
    const hdr: Header = .{
        .n_layers = rd32(raw, 12),
        .n_experts = rd32(raw, 16),
        .d_model = rd32(raw, 20),
        .d_ff = rd32(raw, 24),
        .flags = rd32(raw, 28),
    };
    if (hdr.n_layers == 0 or hdr.n_experts == 0 or hdr.d_model == 0 or hdr.d_ff == 0) return error.BadHeader;

    const tbl_bytes = @as(usize, hdr.n_layers) * layer_entry_bytes;
    if (raw.len < header_bytes + tbl_bytes) return error.Truncated;

    const layers = try a.alloc(LayerDesc, hdr.n_layers);
    errdefer a.free(layers);

    var total_a: u64 = 0;
    var total_b: u64 = 0;
    for (0..hdr.n_layers) |li| {
        const at = header_bytes + li * layer_entry_bytes;
        const rank = rd32(raw, at);
        const e_lr = rd32(raw, at + 4);
        const a_off = rd64(raw, at + 8);
        const b_off = rd64(raw, at + 16);
        if (rank == 0) {
            layers[li] = .{ .rank = 0, .e_lr = 0, .ga_off = 0, .ua_off = 0, .da_off = 0, .gb_off = 0, .ub_off = 0, .db_off = 0 };
            continue;
        }
        if (e_lr == 0 or e_lr > hdr.n_experts) return error.BadLayerTable;
        const ga_n: u64 = @as(u64, e_lr) * rank * hdr.d_model;
        const da_n: u64 = @as(u64, e_lr) * rank * hdr.d_ff;
        const gb_n: u64 = @as(u64, e_lr) * hdr.d_ff * rank;
        const db_n: u64 = @as(u64, e_lr) * hdr.d_model * rank;
        const a_end = a_off + 2 * ga_n + da_n;
        const b_end = b_off + 2 * gb_n + db_n;
        if (a_end > std.math.maxInt(u32) or b_end > std.math.maxInt(u32)) return error.Overflow;
        if (a_end > total_a) total_a = a_end;
        if (b_end > total_b) total_b = b_end;
        layers[li] = .{
            .rank = rank,
            .e_lr = e_lr,
            .ga_off = @intCast(a_off),
            .ua_off = @intCast(a_off + ga_n),
            .da_off = @intCast(a_off + 2 * ga_n),
            .gb_off = @intCast(b_off),
            .ub_off = @intCast(b_off + gb_n),
            .db_off = @intCast(b_off + 2 * gb_n),
        };
    }

    const a_bytes: usize = @intCast(total_a * 2);
    const b_bytes: usize = @intCast(total_b * 2);
    const a_start = header_bytes + tbl_bytes;
    const b_start = a_start + a_bytes;
    if (raw.len < b_start + b_bytes) return error.Truncated;

    const a_f16 = try a.alloc(u16, @intCast(total_a));
    errdefer a.free(a_f16);
    const b_f16 = try a.alloc(u16, @intCast(total_b));
    errdefer a.free(b_f16);

    if (a_bytes > 0) @memcpy(std.mem.sliceAsBytes(a_f16), raw[a_start .. a_start + a_bytes]);
    if (b_bytes > 0) @memcpy(std.mem.sliceAsBytes(b_f16), raw[b_start .. b_start + b_bytes]);

    return .{ .hdr = hdr, .layers = layers, .a_f16 = a_f16, .b_f16 = b_f16 };
}

pub fn loadFile(a: std.mem.Allocator, path: []const u8) (Error || std.mem.Allocator.Error)!PeelPack {
    const path_z = try std.fmt.allocPrintSentinel(a, "{s}", .{path}, 0);
    defer a.free(path_z);
    const fd = std.c.open(path_z.ptr, .{ .ACCMODE = .RDONLY });
    if (fd < 0) return error.OpenFailed;
    defer _ = std.c.close(fd);
    const end_off = std.c.lseek(fd, 0, std.c.SEEK.END);
    if (end_off <= 0) return error.Truncated;
    _ = std.c.lseek(fd, 0, std.c.SEEK.SET);
    const sz: usize = @intCast(end_off);
    const raw = try a.alloc(u8, sz);
    defer a.free(raw);
    var got: usize = 0;
    while (got < sz) {
        const n = std.c.read(fd, raw[got..].ptr, sz - got);
        if (n <= 0) return error.ReadFailed;
        got += @intCast(n);
    }
    return parseBytes(a, raw);
}

test "TFTSPL1 round-trip parse and subset layer lookup" {
    const a = std.testing.allocator;
    const n_layers: u32 = 4;
    const E: u32 = 4;
    const D: u32 = 16;
    const MI: u32 = 8;
    const r: u32 = 2;

    const ga_n: usize = E * r * D;
    const da_n: usize = E * r * MI;
    const a_tot: usize = 2 * ga_n + da_n;
    const gb_n: usize = E * MI * r;
    const db_n: usize = E * D * r;
    const b_tot: usize = 2 * gb_n + db_n;

    var buf = try a.alloc(u8, header_bytes + n_layers * layer_entry_bytes + (a_tot + b_tot) * 2);
    defer a.free(buf);
    @memset(buf, 0);
    @memcpy(buf[0..8], &magic);
    std.mem.writeInt(u32, buf[8..12], version, .little);
    std.mem.writeInt(u32, buf[12..16], n_layers, .little);
    std.mem.writeInt(u32, buf[16..20], E, .little);
    std.mem.writeInt(u32, buf[20..24], D, .little);
    std.mem.writeInt(u32, buf[24..28], MI, .little);
    std.mem.writeInt(u32, buf[28..32], 1, .little); // rotated = true

    // Only layer 2 populated
    const l2 = header_bytes + 2 * layer_entry_bytes;
    std.mem.writeInt(u32, buf[l2..][0..4], r, .little);
    std.mem.writeInt(u32, buf[l2 + 4 ..][0..4], E, .little);
    std.mem.writeInt(u64, buf[l2 + 8 ..][0..8], 0, .little);
    std.mem.writeInt(u64, buf[l2 + 16 ..][0..8], 0, .little);

    // Put recognizable FP16 sentinel values at A[0] and B[0]
    const a_off = header_bytes + n_layers * layer_entry_bytes;
    std.mem.writeInt(u16, buf[a_off..][0..2], 0x3c00, .little); // 1.0
    std.mem.writeInt(u16, buf[a_off + a_tot * 2 ..][0..2], 0x4000, .little); // 2.0

    var pack = try parseBytes(a, buf);
    defer pack.deinit(a);
    try std.testing.expect(pack.hdr.isRotated());
    try std.testing.expect(!pack.hdr.is1pOnly());
    try std.testing.expect(pack.layerFor(0) == null);
    try std.testing.expect(pack.layerFor(1) == null);
    const ld = pack.layerFor(2).?;
    try std.testing.expectEqual(@as(u32, r), ld.rank);
    try std.testing.expectEqual(@as(u32, 0), ld.ga_off);
    try std.testing.expectEqual(@as(u32, ga_n), ld.ua_off);
    try std.testing.expectEqual(@as(u32, 2 * ga_n), ld.da_off);
    try std.testing.expectEqual(@as(u16, 0x3c00), pack.a_f16[0]);
    try std.testing.expectEqual(@as(u16, 0x4000), pack.b_f16[0]);
}
