// Compact `.tshe` v1 runtime loader and FP32 CPU reference for Heretic directional edits
// (applied at inference time without touching packed ternary expert planes).
//
// Binary layout (`.tshe` v1, little-endian):
//   Header (32 bytes):
//     magic[4]       = "TSHE"
//     version        = 1 (u32)
//     start_layer    = u32 (inclusive, e.g. 8)
//     end_layer      = u32 (exclusive, e.g. 34)
//     n_embd         = u32 (2048)
//     rank           = u32 (3, max 8)
//     n_expert       = u32 (256)
//     flags          = u32 (bit 0: attn_col_scale, bit 1: moe_col_scale)
//   Per layer li in [start_layer, end_layer):
//     alpha_attn     : f32
//     basis_U        : f32 [n_embd * rank]   (row-major [d, k])
//     routed_alpha   : f32 [n_expert]
//     [if bit 0] attn_in_dim (u32), attn_col_scale : f16 [attn_in_dim]
//     [if bit 1] moe_ff_dim  (u32), moe_col_scale  : f16 [n_expert * moe_ff_dim]

const std = @import("std");

pub const MAGIC = "TSHE";
pub const VERSION: u32 = 1;
pub const HEADER_BYTES: usize = 32;
pub const MAX_RANK: u32 = 8;

pub const FLAG_ATTN_COL_SCALE: u32 = 1 << 0;
pub const FLAG_MOE_COL_SCALE: u32 = 1 << 1;

pub const Header = struct {
    start_layer: u32,
    end_layer: u32,
    n_embd: u32,
    rank: u32,
    n_expert: u32,
    flags: u32,

    pub fn numLayers(self: Header) usize {
        return @intCast(self.end_layer - self.start_layer);
    }

    pub fn hasAttnColScale(self: Header) bool {
        return (self.flags & FLAG_ATTN_COL_SCALE) != 0;
    }

    pub fn hasMoeColScale(self: Header) bool {
        return (self.flags & FLAG_MOE_COL_SCALE) != 0;
    }
};

pub const LayerOffsets = struct {
    alpha_attn: f32,
    u_off: u32, // float offset in flat basis_u
    ra_off: u32, // float offset in flat routed_alpha
    attn_col_off: u32, // f16 element offset in flat attn_col_scales (0 if absent)
    attn_in_dim: u32,
    moe_col_off: u32, // f16 element offset in flat moe_col_scales (0 if absent)
    moe_ff_dim: u32,
};

pub const HereticPack = struct {
    hdr: Header,
    layers: []LayerOffsets,
    basis_u: []f32, // [n_layers * n_embd * rank]
    routed_alpha: []f32, // [n_layers * n_expert]
    attn_col_scales: []u16, // IEEE-754 f16 bits, concatenated across layers
    moe_col_scales: []u16, // IEEE-754 f16 bits, concatenated across layers

    pub fn deinit(self: *HereticPack, a: std.mem.Allocator) void {
        a.free(self.layers);
        a.free(self.basis_u);
        a.free(self.routed_alpha);
        if (self.attn_col_scales.len > 0) a.free(self.attn_col_scales);
        if (self.moe_col_scales.len > 0) a.free(self.moe_col_scales);
    }

    pub fn layerFor(self: *const HereticPack, layer_idx: usize) ?LayerOffsets {
        if (layer_idx < self.hdr.start_layer or layer_idx >= self.hdr.end_layer) return null;
        return self.layers[layer_idx - self.hdr.start_layer];
    }

    pub fn isExpertsOnly(self: *const HereticPack) bool {
        if (self.hdr.hasAttnColScale()) return false;
        for (self.layers) |lo| {
            if (lo.alpha_attn != 0.0) return false;
        }
        return true;
    }

    /// Zero out the attention component in-place (for phone builds whose dense weights already carry
    /// the attention edit, so only routed MoE experts receive the runtime directional projection).
    pub fn zeroAttention(self: *HereticPack) void {
        self.hdr.flags &= ~FLAG_ATTN_COL_SCALE;
        for (self.layers) |*lo| {
            lo.alpha_attn = 0.0;
            lo.attn_in_dim = 0;
        }
    }
};

fn readU32Le(bytes: []const u8, pos: *usize) !u32 {
    if (pos.* + 4 > bytes.len) return error.UnexpectedEof;
    const v = std.mem.readInt(u32, bytes[pos.*..][0..4], .little);
    pos.* += 4;
    return v;
}

fn readF32Le(bytes: []const u8, pos: *usize) !f32 {
    return @bitCast(try readU32Le(bytes, pos));
}

pub fn parseHeader(bytes: []const u8) !Header {
    if (bytes.len < HEADER_BYTES) return error.InvalidHeader;
    if (!std.mem.eql(u8, bytes[0..4], MAGIC)) return error.InvalidMagic;
    var pos: usize = 4;
    const ver = try readU32Le(bytes, &pos);
    if (ver != VERSION) return error.UnsupportedVersion;
    const start_layer = try readU32Le(bytes, &pos);
    const end_layer = try readU32Le(bytes, &pos);
    const n_embd = try readU32Le(bytes, &pos);
    const rank = try readU32Le(bytes, &pos);
    const n_expert = try readU32Le(bytes, &pos);
    const flags = try readU32Le(bytes, &pos);
    if (end_layer <= start_layer) return error.InvalidLayerRange;
    if (n_embd == 0 or rank == 0 or rank > MAX_RANK or n_expert == 0) return error.InvalidDimensions;
    if ((flags & ~(FLAG_ATTN_COL_SCALE | FLAG_MOE_COL_SCALE)) != 0) return error.UnsupportedFlags;
    return .{
        .start_layer = start_layer,
        .end_layer = end_layer,
        .n_embd = n_embd,
        .rank = rank,
        .n_expert = n_expert,
        .flags = flags,
    };
}

pub fn parseBytes(a: std.mem.Allocator, bytes: []const u8) !HereticPack {
    const hdr = try parseHeader(bytes);
    const n_layers = hdr.numLayers();
    const u_elems_per_layer: usize = @as(usize, hdr.n_embd) * @as(usize, hdr.rank);
    const ra_elems_per_layer: usize = @as(usize, hdr.n_expert);

    const layers = try a.alloc(LayerOffsets, n_layers);
    errdefer a.free(layers);
    const basis_u = try a.alloc(f32, n_layers * u_elems_per_layer);
    errdefer a.free(basis_u);
    const routed_alpha = try a.alloc(f32, n_layers * ra_elems_per_layer);
    errdefer a.free(routed_alpha);

    var attn_list: std.ArrayList(u16) = .empty;
    errdefer attn_list.deinit(a);
    var moe_list: std.ArrayList(u16) = .empty;
    errdefer moe_list.deinit(a);

    var pos: usize = HEADER_BYTES;
    for (0..n_layers) |li| {
        const alpha_attn = try readF32Le(bytes, &pos);
        const u_off: usize = li * u_elems_per_layer;
        if (pos + u_elems_per_layer * 4 > bytes.len) return error.UnexpectedEof;
        for (0..u_elems_per_layer) |i| {
            basis_u[u_off + i] = try readF32Le(bytes, &pos);
        }
        const ra_off: usize = li * ra_elems_per_layer;
        if (pos + ra_elems_per_layer * 4 > bytes.len) return error.UnexpectedEof;
        for (0..ra_elems_per_layer) |i| {
            routed_alpha[ra_off + i] = try readF32Le(bytes, &pos);
        }

        var attn_col_off: u32 = 0;
        var attn_in_dim: u32 = 0;
        if (hdr.hasAttnColScale()) {
            attn_in_dim = try readU32Le(bytes, &pos);
            const n_u16: usize = attn_in_dim;
            if (pos + n_u16 * 2 > bytes.len) return error.UnexpectedEof;
            attn_col_off = @intCast(attn_list.items.len);
            try attn_list.ensureUnusedCapacity(a, n_u16);
            for (0..n_u16) |_| {
                const h = std.mem.readInt(u16, bytes[pos..][0..2], .little);
                pos += 2;
                attn_list.appendAssumeCapacity(h);
            }
        }

        var moe_col_off: u32 = 0;
        var moe_ff_dim: u32 = 0;
        if (hdr.hasMoeColScale()) {
            moe_ff_dim = try readU32Le(bytes, &pos);
            const n_u16: usize = @as(usize, hdr.n_expert) * @as(usize, moe_ff_dim);
            if (pos + n_u16 * 2 > bytes.len) return error.UnexpectedEof;
            moe_col_off = @intCast(moe_list.items.len);
            try moe_list.ensureUnusedCapacity(a, n_u16);
            for (0..n_u16) |_| {
                const h = std.mem.readInt(u16, bytes[pos..][0..2], .little);
                pos += 2;
                moe_list.appendAssumeCapacity(h);
            }
        }

        layers[li] = .{
            .alpha_attn = alpha_attn,
            .u_off = @intCast(u_off),
            .ra_off = @intCast(ra_off),
            .attn_col_off = attn_col_off,
            .attn_in_dim = attn_in_dim,
            .moe_col_off = moe_col_off,
            .moe_ff_dim = moe_ff_dim,
        };
    }

    if (pos != bytes.len) return error.TrailingBytes;

    return .{
        .hdr = hdr,
        .layers = layers,
        .basis_u = basis_u,
        .routed_alpha = routed_alpha,
        .attn_col_scales = try attn_list.toOwnedSlice(a),
        .moe_col_scales = try moe_list.toOwnedSlice(a),
    };
}

pub fn loadFile(a: std.mem.Allocator, path: []const u8) !HereticPack {
    const path_z = try std.fmt.allocPrintSentinel(a, "{s}", .{path}, 0);
    defer a.free(path_z);
    const fd = std.c.open(path_z.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    if (fd < 0) return error.OpenFailed;
    defer _ = std.c.close(fd);

    const end_off = std.c.lseek(fd, 0, std.c.SEEK.END);
    if (end_off <= 0 or end_off > (256 << 20)) return error.InvalidFileSize;
    _ = std.c.lseek(fd, 0, std.c.SEEK.SET);

    const n_bytes: usize = @intCast(end_off);
    const buf = try a.alloc(u8, n_bytes);
    defer a.free(buf);

    var off: usize = 0;
    while (off < n_bytes) {
        const got = std.c.read(fd, buf.ptr + off, n_bytes - off);
        if (got <= 0) return error.ReadFailed;
        off += @intCast(got);
    }
    return try parseBytes(a, buf);
}

pub inline fn f16ToF32(bits: u16) f32 {
    return @floatCast(@as(f16, @bitCast(bits)));
}

pub inline fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

pub inline fn f32ToBf16(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    if ((bits & 0x7fff_ffff) > 0x7f80_0000) return @truncate((bits >> 16) | 0x40);
    return @truncate((bits +% 0x7fff +% ((bits >> 16) & 1)) >> 16);
}

/// Exact FP32 attention runtime edit in place: y <- y - alpha * U (U^T y).
pub fn applyAttnEditF32(y: []f32, u: []const f32, rank: usize, alpha: f32) void {
    const d = y.len;
    var coeff: [MAX_RANK]f32 = @splat(0.0);
    for (0..d) |i| {
        const yi = y[i];
        const row = u[i * rank ..][0..rank];
        for (0..rank) |k| coeff[k] += row[k] * yi;
    }
    for (0..d) |i| {
        const row = u[i * rank ..][0..rank];
        var proj: f32 = 0.0;
        for (0..rank) |k| proj += coeff[k] * row[k];
        y[i] -= alpha * proj;
    }
}

/// Exact BF16 attention runtime edit in place over `[n_tok, hidden]`.
pub fn applyAttnEditBf16Slice(y_bf16: []u16, n_tok: usize, hidden: usize, u: []const f32, rank: usize, alpha: f32) void {
    for (0..n_tok) |t| {
        const row_y = y_bf16[t * hidden ..][0..hidden];
        var coeff: [MAX_RANK]f32 = @splat(0.0);
        for (0..hidden) |i| {
            const yi = bf16ToF32(row_y[i]);
            const u_row = u[i * rank ..][0..rank];
            for (0..rank) |k| coeff[k] += u_row[k] * yi;
        }
        for (0..hidden) |i| {
            const u_row = u[i * rank ..][0..rank];
            var proj: f32 = 0.0;
            for (0..rank) |k| proj += coeff[k] * u_row[k];
            row_y[i] = f32ToBf16(bf16ToF32(row_y[i]) - alpha * proj);
        }
    }
}

/// Exact FP32 MoE combine + Heretic edit using dual-weighted sum:
///   out = sum_s w_s y_s - scale * U (U^T sum_s (w_s * a_{e_s}) y_s) + w_shared * shared_out
pub fn applyMoeCombineF32(
    ys: []const f32, // [topk * hidden]
    wts: []const f32, // [topk + 1] (last entry is shared weight)
    picks: []const u32, // [topk]
    shared_out: []const f32, // [hidden]
    u: []const f32, // [hidden * rank]
    routed_alpha: []const f32, // [n_expert]
    hidden: usize,
    topk: usize,
    rank: usize,
    scale: f32,
    out: []f32, // [hidden]
) void {
    var coeff: [MAX_RANK]f32 = @splat(0.0);
    for (0..hidden) |d| {
        var s0: f32 = 0.0;
        var s1: f32 = 0.0;
        for (0..topk) |s| {
            const ysd = ys[s * hidden + d];
            const ws = wts[s];
            const a_e = routed_alpha[picks[s]];
            s0 += ws * ysd;
            s1 += (ws * a_e) * ysd;
        }
        out[d] = s0;
        const u_row = u[d * rank ..][0..rank];
        for (0..rank) |k| coeff[k] += u_row[k] * s1;
    }
    const w_sh = wts[topk];
    for (0..hidden) |d| {
        const u_row = u[d * rank ..][0..rank];
        var proj: f32 = 0.0;
        for (0..rank) |k| proj += coeff[k] * u_row[k];
        out[d] = out[d] - scale * proj + w_sh * shared_out[d];
    }
}

// ---------- Unit tests ----------

fn orthonormalBasis3(d: usize, seed: u64, out: []f32) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    const r: usize = 3;
    for (0..d * r) |i| out[i] = rng.floatNorm(f32);
    // Modified Gram-Schmidt on columns k=0..r-1
    for (0..r) |k| {
        for (0..k) |j| {
            var dot: f64 = 0;
            for (0..d) |i| dot += @as(f64, out[i * r + j]) * @as(f64, out[i * r + k]);
            for (0..d) |i| out[i * r + k] -= @floatCast(dot * @as(f64, out[i * r + j]));
        }
        var n2: f64 = 0;
        for (0..d) |i| n2 += @as(f64, out[i * r + k]) * @as(f64, out[i * r + k]);
        const inv: f32 = @floatCast(1.0 / @sqrt(n2));
        for (0..d) |i| out[i * r + k] *= inv;
    }
}

test "heretic runtime exact parity on attention and MoE (including alpha > 2 and col_scale)" {
    const a = std.testing.allocator;
    const D: usize = 64;
    const I_ATTN: usize = 48;
    const I_MOE: usize = 32;
    const R: usize = 3;
    const NE: usize = 16;
    const TK: usize = 4;

    var prng = std.Random.DefaultPrng.init(20261220);
    const rng = prng.random();

    const u = try a.alloc(f32, D * R);
    defer a.free(u);
    orthonormalBasis3(D, 7, u);

    const alpha_attn: f32 = 1.35;
    // Include alpha > 2.0 (real Heretic has 11.2% > 2.0, max ~3.6)!
    var routed_alpha: [NE]f32 = undefined;
    for (0..NE) |e| routed_alpha[e] = 0.2 + 0.22 * @as(f32, @floatFromInt(e));

    // 1. Attention parity against explicit W_heretic = col_norm_restore((I - a U U^T) W)
    const w_attn = try a.alloc(f32, D * I_ATTN);
    defer a.free(w_attn);
    for (w_attn) |*v| v.* = rng.floatNorm(f32) * 0.2;
    const x_attn = try a.alloc(f32, I_ATTN);
    defer a.free(x_attn);
    for (x_attn) |*v| v.* = rng.floatNorm(f32);

    const w_attn_her = try a.alloc(f32, D * I_ATTN);
    defer a.free(w_attn_her);
    const attn_col = try a.alloc(f32, I_ATTN);
    defer a.free(attn_col);
    for (0..I_ATTN) |j| {
        var col: [D]f32 = undefined;
        var old_n2: f64 = 0;
        for (0..D) |i| {
            col[i] = w_attn[i * I_ATTN + j];
            old_n2 += @as(f64, col[i]) * @as(f64, col[i]);
        }
        applyAttnEditF32(&col, u, R, alpha_attn);
        var new_n2: f64 = 0;
        for (0..D) |i| new_n2 += @as(f64, col[i]) * @as(f64, col[i]);
        const c_j: f32 = @floatCast(@sqrt(old_n2 / new_n2));
        attn_col[j] = c_j;
        for (0..D) |i| w_attn_her[i * I_ATTN + j] = col[i] * c_j;
    }

    var y_explicit: [D]f32 = @splat(0.0);
    var y_runtime: [D]f32 = @splat(0.0);
    for (0..D) |i| {
        var s_exp: f32 = 0;
        var s_run: f32 = 0;
        for (0..I_ATTN) |j| {
            s_exp += w_attn_her[i * I_ATTN + j] * x_attn[j];
            s_run += w_attn[i * I_ATTN + j] * (x_attn[j] * attn_col[j]);
        }
        y_explicit[i] = s_exp;
        y_runtime[i] = s_run;
    }
    applyAttnEditF32(&y_runtime, u, R, alpha_attn);
    var max_attn_err: f32 = 0;
    for (0..D) |i| max_attn_err = @max(max_attn_err, @abs(y_explicit[i] - y_runtime[i]));
    try std.testing.expect(max_attn_err < 1e-5);

    // 2. MoE parity against explicit per-expert W_down_her[e] + shared expert
    const picks = [_]u32{ 1, 5, 11, 15 }; // includes e=15 with alpha=3.50 > 2.0
    const wts = [_]f32{ 0.35, 0.25, 0.25, 0.15, 0.7 }; // last is shared_weight
    var shared_out: [D]f32 = undefined;
    for (&shared_out) |*v| v.* = rng.floatNorm(f32);

    const ys = try a.alloc(f32, TK * D);
    defer a.free(ys);
    var moe_explicit: [D]f32 = @splat(0.0);
    for (0..D) |i| moe_explicit[i] = wts[TK] * shared_out[i];

    for (0..TK) |s| {
        const e = picks[s];
        const a_e = routed_alpha[e];
        const w_e = try a.alloc(f32, D * I_MOE);
        defer a.free(w_e);
        for (w_e) |*v| v.* = rng.floatNorm(f32) * 0.2;
        var h_e: [I_MOE]f32 = undefined;
        for (&h_e) |*v| v.* = rng.floatNorm(f32);

        var col_s: [I_MOE]f32 = undefined;
        var y_exp_e: [D]f32 = @splat(0.0);
        for (0..I_MOE) |j| {
            var col: [D]f32 = undefined;
            var old_n2: f64 = 0;
            for (0..D) |i| {
                col[i] = w_e[i * I_MOE + j];
                old_n2 += @as(f64, col[i]) * @as(f64, col[i]);
            }
            applyAttnEditF32(&col, u, R, a_e);
            var new_n2: f64 = 0;
            for (0..D) |i| new_n2 += @as(f64, col[i]) * @as(f64, col[i]);
            col_s[j] = @floatCast(@sqrt(old_n2 / new_n2));
            for (0..D) |i| y_exp_e[i] += (col[i] * col_s[j]) * h_e[j];
        }
        for (0..D) |i| {
            moe_explicit[i] += wts[s] * y_exp_e[i];
            var acc: f32 = 0;
            for (0..I_MOE) |j| acc += w_e[i * I_MOE + j] * (h_e[j] * col_s[j]);
            ys[s * D + i] = acc;
        }
    }

    var moe_runtime: [D]f32 = @splat(0.0);
    applyMoeCombineF32(ys, &wts, &picks, &shared_out, u, &routed_alpha, D, TK, R, 1.0, &moe_runtime);
    var max_moe_err: f32 = 0;
    for (0..D) |i| max_moe_err = @max(max_moe_err, @abs(moe_explicit[i] - moe_runtime[i]));
    try std.testing.expect(max_moe_err < 1e-5);
}

test "parse synthetic TSHE v1 binary with col scales" {
    const a = std.testing.allocator;
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(a);

    try buf.appendSlice(a, MAGIC);
    const hdr_u32 = [_]u32{ VERSION, 8, 10, 4, 2, 3, FLAG_ATTN_COL_SCALE | FLAG_MOE_COL_SCALE };
    for (hdr_u32) |v| {
        var b: [4]u8 = undefined;
        std.mem.writeInt(u32, &b, v, .little);
        try buf.appendSlice(a, &b);
    }

    for (0..2) |li| {
        var b4: [4]u8 = undefined;
        const alpha: f32 = 1.0 + 0.1 * @as(f32, @floatFromInt(li));
        std.mem.writeInt(u32, &b4, @bitCast(alpha), .little);
        try buf.appendSlice(a, &b4);
        for (0..8) |i| {
            const v: f32 = @floatFromInt(i + li * 10);
            std.mem.writeInt(u32, &b4, @bitCast(v), .little);
            try buf.appendSlice(a, &b4);
        }
        for (0..3) |e| {
            const v: f32 = 0.5 + @as(f32, @floatFromInt(e));
            std.mem.writeInt(u32, &b4, @bitCast(v), .little);
            try buf.appendSlice(a, &b4);
        }
        // attn_col_scale: dim=4
        std.mem.writeInt(u32, &b4, 4, .little);
        try buf.appendSlice(a, &b4);
        for (0..4) |_| {
            var b2: [2]u8 = undefined;
            std.mem.writeInt(u16, &b2, @bitCast(@as(f16, 1.25)), .little);
            try buf.appendSlice(a, &b2);
        }
        // moe_col_scale: dim=2 (n_expert=3 => 6 halves)
        std.mem.writeInt(u32, &b4, 2, .little);
        try buf.appendSlice(a, &b4);
        for (0..6) |_| {
            var b2: [2]u8 = undefined;
            std.mem.writeInt(u16, &b2, @bitCast(@as(f16, 0.9)), .little);
            try buf.appendSlice(a, &b2);
        }
    }

    var pack = try parseBytes(a, buf.items);
    defer pack.deinit(a);
    try std.testing.expectEqual(@as(u32, 8), pack.hdr.start_layer);
    try std.testing.expectEqual(@as(u32, 10), pack.hdr.end_layer);
    try std.testing.expect(pack.layerFor(7) == null);
    try std.testing.expect(pack.layerFor(10) == null);
    const l9 = pack.layerFor(9).?;
    try std.testing.expectApproxEqAbs(@as(f32, 1.1), l9.alpha_attn, 1e-6);
    try std.testing.expectEqual(@as(u32, 4), l9.attn_in_dim);
    try std.testing.expectEqual(@as(u32, 2), l9.moe_ff_dim);
    try std.testing.expectApproxEqAbs(@as(f32, 1.25), f16ToF32(pack.attn_col_scales[l9.attn_col_off]), 1e-3);
    try std.testing.expectApproxEqAbs(@as(f32, 0.9), f16ToF32(pack.moe_col_scales[l9.moe_col_off]), 1e-2);
    try std.testing.expect(!pack.isExpertsOnly());
    pack.zeroAttention();
    try std.testing.expect(pack.isExpertsOnly());
    try std.testing.expect(!pack.hdr.hasAttnColScale());
    try std.testing.expectEqual(@as(f32, 0.0), pack.layerFor(8).?.alpha_attn);
    try std.testing.expectEqual(@as(f32, 0.0), pack.layerFor(9).?.alpha_attn);
    try std.testing.expect(pack.hdr.hasMoeColScale());
}

test "experts-only pack preserves attention bit-identically and applies MoE edit" {
    const a = std.testing.allocator;
    const D: usize = 32;
    const R: usize = 3;
    const NE: usize = 8;
    const TK: usize = 2;

    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(a);
    try buf.appendSlice(a, MAGIC);
    for ([_]u32{ VERSION, 8, 9, D, R, NE, 0 }) |v| {
        var b4: [4]u8 = undefined;
        std.mem.writeInt(u32, &b4, v, .little);
        try buf.appendSlice(a, &b4);
    }
    var b4: [4]u8 = undefined;
    std.mem.writeInt(u32, &b4, @bitCast(@as(f32, 0.0)), .little);
    try buf.appendSlice(a, &b4);
    var u_buf: [D * R]f32 = undefined;
    orthonormalBasis3(D, 42, &u_buf);
    for (u_buf) |v| {
        std.mem.writeInt(u32, &b4, @bitCast(v), .little);
        try buf.appendSlice(a, &b4);
    }
    var ra_buf: [NE]f32 = undefined;
    for (0..NE) |e| {
        ra_buf[e] = 0.5 + 0.4 * @as(f32, @floatFromInt(e));
        std.mem.writeInt(u32, &b4, @bitCast(ra_buf[e]), .little);
        try buf.appendSlice(a, &b4);
    }

    var pack = try parseBytes(a, buf.items);
    defer pack.deinit(a);
    try std.testing.expect(pack.isExpertsOnly());
    const lo = pack.layerFor(8).?;
    try std.testing.expectEqual(@as(f32, 0.0), lo.alpha_attn);

    // Attention BF16 slice is bit-exact identity when alpha == 0.0.
    var y_bf16: [D]u16 = undefined;
    var y_orig: [D]u16 = undefined;
    for (0..D) |i| {
        const v = f32ToBf16(@as(f32, @floatFromInt(i)) * 0.125 - 1.5);
        y_bf16[i] = v;
        y_orig[i] = v;
    }
    applyAttnEditBf16Slice(&y_bf16, 1, D, pack.basis_u[lo.u_off..][0 .. D * R], R, lo.alpha_attn);
    try std.testing.expectEqualSlices(u16, &y_orig, &y_bf16);

    // MoE combine still applies the routed_alpha directional edit.
    var prng = std.Random.DefaultPrng.init(99);
    const rng = prng.random();
    var ys: [TK * D]f32 = undefined;
    for (&ys) |*v| v.* = rng.floatNorm(f32);
    var shared_out: [D]f32 = undefined;
    for (&shared_out) |*v| v.* = rng.floatNorm(f32);
    const picks = [_]u32{ 2, 6 };
    const wts = [_]f32{ 0.6, 0.4, 0.5 };
    var out_edit: [D]f32 = undefined;
    var out_base: [D]f32 = undefined;
    applyMoeCombineF32(&ys, &wts, &picks, &shared_out, pack.basis_u[lo.u_off..][0 .. D * R], pack.routed_alpha[lo.ra_off..][0..NE], D, TK, R, 1.0, &out_edit);
    applyMoeCombineF32(&ys, &wts, &picks, &shared_out, pack.basis_u[lo.u_off..][0 .. D * R], pack.routed_alpha[lo.ra_off..][0..NE], D, TK, R, 0.0, &out_base);
    var diff: f32 = 0.0;
    for (0..D) |i| diff = @max(diff, @abs(out_edit[i] - out_base[i]));
    try std.testing.expect(diff > 1e-3);
}

test "optional load real TSHE file from TF_HERETIC_TEST_FILE" {
    const ep = std.c.getenv("TF_HERETIC_TEST_FILE") orelse return error.SkipZigTest;
    const path = std.mem.span(ep);
    var pack = try loadFile(std.testing.allocator, path);
    defer pack.deinit(std.testing.allocator);
    try std.testing.expectEqual(@as(u32, 8), pack.hdr.start_layer);
    try std.testing.expectEqual(@as(u32, 34), pack.hdr.end_layer);
    try std.testing.expectEqual(@as(u32, 2048), pack.hdr.n_embd);
    try std.testing.expectEqual(@as(u32, 3), pack.hdr.rank);
    try std.testing.expectEqual(@as(u32, 256), pack.hdr.n_expert);
    // Verify U^T U = I on layer 20
    const l20 = pack.layerFor(20).?;
    const u = pack.basis_u[l20.u_off..][0 .. 2048 * 3];
    for (0..3) |i| {
        for (0..3) |j| {
            var dot: f64 = 0;
            for (0..2048) |d| dot += @as(f64, u[d * 3 + i]) * @as(f64, u[d * 3 + j]);
            const expect: f64 = if (i == j) 1.0 else 0.0;
            try std.testing.expect(@abs(dot - expect) < 1e-5);
        }
    }
}
