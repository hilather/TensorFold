threadlocal var bionic_tls_anchor: u8 align(64) = 0;

const std = @import("std");
const qwen4 = @import("qwen4");
const cfg = qwen4.config;
const reader_mod = qwen4.reader;
const tensor_bytes = @import("tensor_bytes.zig");
const ngram = @import("hybrid_ngram");
const ple_decode = @import("ple_decode.zig");

const c = struct {
    pub const VK_PIPE_HC_WB_NORM: u32 = 0;
    pub const VK_PIPE_Q8_GEMV: u32 = 1;
    pub const VK_PIPE_BF16_GEMV: u32 = 2;
    pub const VK_PIPE_HC_UP_MIX: u32 = 3;
    pub const VK_PIPE_GDN_FRONT: u32 = 4;
    pub const VK_PIPE_GDN_RECUR: u32 = 5;
    pub const VK_PIPE_WRITEBACK: u32 = 6;
    pub const VK_PIPE_ROUTER_ROUTE: u32 = 7;
    pub const VK_PIPE_MOE_NVFP4: u32 = 8;
    pub const VK_PIPE_SWIGLU: u32 = 9;
    pub const VK_PIPE_SHARED_GUA: u32 = 10;
    pub const VK_PIPE_MOE_COMBINE: u32 = 11;
    pub const VK_PIPE_QSA_PREP: u32 = 12;
    pub const VK_PIPE_QSA_ATTN: u32 = 13;
    pub const VK_PIPE_PLE_GATE: u32 = 14;
    pub const VK_PIPE_PLE_CONV: u32 = 15;
    pub const VK_PIPE_ROUTER_LOGITS: u32 = 16;
    pub const VK_PIPE_ROUTE_TOPK: u32 = 17;
    pub const VK_PIPE_MOE_GATE_UP_SILU: u32 = 18;
    pub const VK_PIPE_ARGMAX_P1: u32 = 19;
    pub const VK_PIPE_ARGMAX_P2: u32 = 20;
    pub const VK_PIPE_Q8_GEMV_SN: u32 = 21;
    pub const VK_PIPE_Q8_GEMV_M2: u32 = 22;
    pub const VK_PIPE_Q8_GEMV_SN_M2: u32 = 23;
    pub const VK_PIPE_GDN_FRONT_M2: u32 = 24;
    pub const VK_PIPE_GDN_RECUR_M2: u32 = 25;
    pub const VK_PIPE_PLE_CONV_M2: u32 = 26;
    pub const VK_PIPE_MTP_PRE_NORM: u32 = 27;
    pub const VK_PIPE_MTP_ADD_FE: u32 = 28;
    pub const VK_PIPE_Q4_GEMV: u32 = 29;
    pub const VK_PIPE_Q4_GEMV_SN: u32 = 30;
    pub const VK_PIPE_Q4_GEMV_M2: u32 = 31;
    pub const VK_PIPE_Q4_GEMV_SN_M2: u32 = 32;
    pub const VK_PIPE_MOE_GATE_UP_SILU_M2: u32 = 33;
    pub const VK_PIPE_MOE_NVFP4_M2: u32 = 34;
    pub const VK_PIPE_SHARED_GUA_Q4: u32 = 35;
    pub const VK_PIPE_SHARED_GUA_Q4_M2: u32 = 36;
    pub const VK_PIPE_HC_UP_MIX_Q4: u32 = 37;
    pub const VK_PIPE_HC_UP_MIX_Q4_M2: u32 = 38;
    pub const VK_PIPE_ROUTER_LOGITS_M2: u32 = 39;
    pub const VK_PIPE_HC_WB_NORM_M2: u32 = 40;
    pub const VK_PIPE_BF16_GEMV_M2: u32 = 41;
    pub const VK_PIPE_MOE_COMBINE_M2: u32 = 42;
    pub const VK_PIPE_WRITEBACK_M2: u32 = 43;

    pub const TfVkSpv = extern struct {
        words: [*]const u32,
        byte_len: usize,
        binding_count: u32,
        pc_bytes: u32,
    };

    pub extern "c" fn tf_vk_l0_open(pipes: [*]const TfVkSpv, pipe_count: u32) ?*anyopaque;
    pub extern "c" fn tf_vk_l0_close(ctx: *anyopaque) void;
    pub extern "c" fn tf_vk_l0_alloc(ctx: *anyopaque, bytes: usize, out_mapped: *?*anyopaque) i32;
    pub extern "c" fn tf_vk_l0_make_set(ctx: *anyopaque, pipe_id: u32, buf_ids: [*]const i32, count: u32) i32;
    pub extern "c" fn tf_vk_l0_make_set_ranged(ctx: *anyopaque, pipe_id: u32, buf_ids: [*]const i32, offsets: [*]const u64, ranges: [*]const u64, count: u32) i32;
    pub extern "c" fn tf_vk_l0_begin(ctx: *anyopaque) c_int;
    pub extern "c" fn tf_vk_l0_dispatch(ctx: *anyopaque, pipe_id: u32, set_id: i32, pc: *const anyopaque, pc_bytes: u32, gx: u32, gy: u32, gz: u32) void;
    pub extern "c" fn tf_vk_l0_dispatch_nb(ctx: *anyopaque, pipe_id: u32, set_id: i32, pc: *const anyopaque, pc_bytes: u32, gx: u32, gy: u32, gz: u32) void;
    pub extern "c" fn tf_vk_l0_barrier(ctx: *anyopaque) void;
    pub extern "c" fn tf_vk_l0_submit_wait(ctx: *anyopaque) c_int;
    pub extern "c" fn tf_vk_l0_submit_async(ctx: *anyopaque) c_int;
    pub extern "c" fn tf_vk_l0_wait(ctx: *anyopaque) c_int;
    pub extern "c" fn tf_vk_l0_rec_begin(ctx: *anyopaque, slot: u32) c_int;
    pub extern "c" fn tf_vk_l0_rec_end(ctx: *anyopaque) c_int;
    pub extern "c" fn tf_vk_l0_submit_static_wait(ctx: *anyopaque, slot: u32) c_int;
    pub extern "c" fn tf_vk_l0_ts_reset(ctx: *anyopaque, count: u32) void;
    pub extern "c" fn tf_vk_l0_ts(ctx: *anyopaque, idx: u32) void;
    pub extern "c" fn tf_vk_l0_ts_read(ctx: *anyopaque, count: u32, out_ms: [*]f64) c_int;
    pub extern "c" fn tf_vk_thermal_status() c_int;
    pub extern "c" fn tf_vk_install_sigusr1_noop() void;
    pub extern "c" fn tf_vk_sigusr1_count() u32;
};

const spv_hc_wb_norm align(4) = @embedFile("shaders/spv/hc_wb_norm.spv").*;
const spv_q8_gemv align(4) = @embedFile("shaders/spv/q8_gemv.spv").*;
const spv_bf16_gemv align(4) = @embedFile("shaders/spv/bf16_gemv.spv").*;
const spv_hc_up_mix align(4) = @embedFile("shaders/spv/hc_up_mix.spv").*;
const spv_gdn_front align(4) = @embedFile("shaders/spv/gdn_front.spv").*;
const spv_gdn_recur align(4) = @embedFile("shaders/spv/gdn_recur.spv").*;
const spv_writeback align(4) = @embedFile("shaders/spv/writeback.spv").*;
const spv_router_route align(4) = @embedFile("shaders/spv/router_route.spv").*;
const spv_moe_nvfp4 align(4) = @embedFile("shaders/spv/moe_nvfp4_tg32.spv").*;
const spv_moe_q2 align(4) = @embedFile("shaders/spv/moe_q2_tg32.spv").*;
const spv_moe_q3 align(4) = @embedFile("shaders/spv/moe_q3_tg32.spv").*;
const spv_swiglu align(4) = @embedFile("shaders/spv/swiglu.spv").*;
const spv_shared_gua align(4) = @embedFile("shaders/spv/shared_gate_up_act.spv").*;
const spv_moe_combine align(4) = @embedFile("shaders/spv/moe_combine_shared.spv").*;
const spv_qsa_prep align(4) = @embedFile("shaders/spv/qsa_prep.spv").*;
const spv_qsa_attn align(4) = @embedFile("shaders/spv/qsa_attn.spv").*;
const spv_ple_gate align(4) = @embedFile("shaders/spv/ple_gate.spv").*;
const spv_ple_conv align(4) = @embedFile("shaders/spv/ple_conv.spv").*;
const spv_router_logits align(4) = @embedFile("shaders/spv/router_logits.spv").*;
const spv_route_topk align(4) = @embedFile("shaders/spv/route_topk.spv").*;
const spv_moe_gate_up_silu align(4) = @embedFile("shaders/spv/moe_gate_up_silu.spv").*;
const spv_moe_gate_up_silu_q2 align(4) = @embedFile("shaders/spv/moe_gate_up_silu_q2.spv").*;
const spv_moe_gate_up_silu_q3 align(4) = @embedFile("shaders/spv/moe_gate_up_silu_q3.spv").*;
const spv_argmax_p1 align(4) = @embedFile("shaders/spv/argmax_p1.spv").*;
const spv_argmax_p2 align(4) = @embedFile("shaders/spv/argmax_p2.spv").*;
const spv_q8_gemv_sn align(4) = @embedFile("shaders/spv/q8_gemv_sn.spv").*;
const spv_q8_gemv_m2 align(4) = @embedFile("shaders/spv/q8_gemv_m2.spv").*;
const spv_q8_gemv_sn_m2 align(4) = @embedFile("shaders/spv/q8_gemv_sn_m2.spv").*;
const spv_gdn_front_m2 align(4) = @embedFile("shaders/spv/gdn_front_m2.spv").*;
const spv_gdn_recur_m2 align(4) = @embedFile("shaders/spv/gdn_recur_m2.spv").*;
const spv_ple_conv_m2 align(4) = @embedFile("shaders/spv/ple_conv_m2.spv").*;
const spv_mtp_pre_norm align(4) = @embedFile("shaders/spv/mtp_pre_norm.spv").*;
const spv_mtp_add_fe align(4) = @embedFile("shaders/spv/mtp_add_fe.spv").*;
const spv_q4_gemv align(4) = @embedFile("shaders/spv/q4_gemv.spv").*;
const spv_q4_gemv_sn align(4) = @embedFile("shaders/spv/q4_gemv_sn.spv").*;
const spv_q4_gemv_m2 align(4) = @embedFile("shaders/spv/q4_gemv_m2.spv").*;
const spv_q4_gemv_sn_m2 align(4) = @embedFile("shaders/spv/q4_gemv_sn_m2.spv").*;
const spv_moe_gate_up_silu_m2 align(4) = @embedFile("shaders/spv/moe_gate_up_silu_m2.spv").*;
const spv_moe_gate_up_silu_q2_m2 align(4) = @embedFile("shaders/spv/moe_gate_up_silu_q2_m2.spv").*;
const spv_moe_gate_up_silu_q3_m2 align(4) = @embedFile("shaders/spv/moe_gate_up_silu_q3_m2.spv").*;
const spv_moe_nvfp4_m2 align(4) = @embedFile("shaders/spv/moe_nvfp4_tg32_m2.spv").*;
const spv_moe_q2_m2 align(4) = @embedFile("shaders/spv/moe_q2_tg32_m2.spv").*;
const spv_moe_q3_m2 align(4) = @embedFile("shaders/spv/moe_q3_tg32_m2.spv").*;
const spv_shared_gua_q4 align(4) = @embedFile("shaders/spv/shared_gate_up_act_q4.spv").*;
const spv_shared_gua_q4_m2 align(4) = @embedFile("shaders/spv/shared_gate_up_act_q4_m2.spv").*;
const spv_hc_up_mix_q4 align(4) = @embedFile("shaders/spv/hc_up_mix_q4.spv").*;
const spv_hc_up_mix_q4_m2 align(4) = @embedFile("shaders/spv/hc_up_mix_q4_m2.spv").*;
const spv_router_logits_m2 align(4) = @embedFile("shaders/spv/router_logits_m2.spv").*;
const spv_hc_wb_norm_m2 align(4) = @embedFile("shaders/spv/hc_wb_norm_m2.spv").*;
const spv_bf16_gemv_m2 align(4) = @embedFile("shaders/spv/bf16_gemv_m2.spv").*;
const spv_moe_combine_m2 align(4) = @embedFile("shaders/spv/moe_combine_shared_m2.spv").*;
const spv_writeback_m2 align(4) = @embedFile("shaders/spv/writeback_m2.spv").*;

fn spv(bytes: anytype, bindings: u32, pc_bytes: u32) c.TfVkSpv {
    return .{ .words = @ptrCast(@alignCast(bytes)), .byte_len = bytes.len, .binding_count = bindings, .pc_bytes = pc_bytes };
}

fn nowNs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

inline fn bf(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

inline fn roundBf16(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    if ((bits & 0x7fff_ffff) > 0x7f80_0000) return @intCast((bits >> 16) | 0x40);
    return @truncate((bits +% 0x7fff +% ((bits >> 16) & 1)) >> 16);
}

inline fn fp8E4M3(code: u8) f32 {
    const e: u32 = (code >> 3) & 15;
    const m: u32 = code & 7;
    if (e == 15 and m == 7) return @bitCast(@as(u32, 0x7fc0_0000));
    const sign: u32 = @as(u32, code & 128) << 24;
    if (e == 0) {
        const v: f32 = @as(f32, @floatFromInt(m)) * (1.0 / 512.0);
        return @bitCast(@as(u32, @bitCast(v)) | sign);
    }
    return @bitCast(sign | ((e + 120) << 23) | (m << 20));
}

fn quantizeQ8Rows(src_bf16: []const u8, w_out: []u8, sc_out: []u16, bi_out: []u16, rows: usize, k: usize) void {
    const groups_per_row = k / 64;
    const total_groups = rows * groups_per_row;
    for (0..total_groups) |g| {
        const base = g * 64;
        var lo: f32 = std.math.inf(f32);
        var hi: f32 = -std.math.inf(f32);
        var vals: [64]f32 = undefined;
        for (0..64) |i| {
            const v = bf(std.mem.readInt(u16, src_bf16[(base + i) * 2 ..][0..2], .little));
            vals[i] = v;
            lo = @min(lo, v);
            hi = @max(hi, v);
        }
        const span = hi - lo;
        const scale = if (span > 0) span / 255.0 else 0.0;
        const sc_bf = roundBf16(scale);
        const bi_bf = roundBf16(lo);
        sc_out[g] = sc_bf;
        bi_out[g] = bi_bf;
        const sc_f = bf(sc_bf);
        const bi_f = bf(bi_bf);
        const inv = if (sc_f > 0) 1.0 / sc_f else 0.0;
        for (0..64) |i| {
            const qf = @round((vals[i] - bi_f) * inv);
            const clamped = @min(@max(qf, 0.0), 255.0);
            w_out[base + i] = @intFromFloat(clamped);
        }
    }
}

fn quantizeQ4Rows(src_bf16: []const u8, w_out: []u8, sc_out: []u16, bi_out: []u16, rows: usize, k: usize) void {
    const groups_per_row = k / 64;
    const total_groups = rows * groups_per_row;
    for (0..total_groups) |g| {
        const base = g * 64;
        var lo: f32 = std.math.inf(f32);
        var hi: f32 = -std.math.inf(f32);
        var vals: [64]f32 = undefined;
        for (0..64) |i| {
            const v = bf(std.mem.readInt(u16, src_bf16[(base + i) * 2 ..][0..2], .little));
            vals[i] = v;
            lo = @min(lo, v);
            hi = @max(hi, v);
        }
        const span = hi - lo;
        const scale = if (span > 0) span / 15.0 else 0.0;
        const sc_bf = roundBf16(scale);
        const bi_bf = roundBf16(lo);
        sc_out[g] = sc_bf;
        bi_out[g] = bi_bf;
        const sc_f = bf(sc_bf);
        const bi_f = bf(bi_bf);
        const inv = if (sc_f > 0) 1.0 / sc_f else 0.0;
        const wbase = base / 2;
        var i: usize = 0;
        while (i < 64) : (i += 2) {
            const q0: u8 = @intFromFloat(@min(@max(@round((vals[i] - bi_f) * inv), 0.0), 15.0));
            const q1: u8 = @intFromFloat(@min(@max(@round((vals[i + 1] - bi_f) * inv), 0.0), 15.0));
            w_out[wbase + (i / 2)] = q0 | (q1 << 4);
        }
    }
}

const VkBuf = struct {
    id: i32,
    ptr: [*]u8,
    len: usize,

    fn alloc(vk: *anyopaque, bytes: usize) !VkBuf {
        var mapped: ?*anyopaque = null;
        const id = c.tf_vk_l0_alloc(vk, bytes, &mapped);
        if (id < 0 or mapped == null) return error.VkAllocFailed;
        return .{ .id = id, .ptr = @ptrCast(mapped.?), .len = bytes };
    }

    fn asU16(b: VkBuf) []u16 {
        return std.mem.bytesAsSlice(u16, @as([]align(2) u8, @alignCast(b.ptr[0..b.len])));
    }
    fn asF32(b: VkBuf) []f32 {
        return std.mem.bytesAsSlice(f32, @as([]align(4) u8, @alignCast(b.ptr[0..b.len])));
    }
    fn asU32(b: VkBuf) []u32 {
        return std.mem.bytesAsSlice(u32, @as([]align(4) u8, @alignCast(b.ptr[0..b.len])));
    }
};

const Q8Mat = struct { n: u32, k: u32, w: VkBuf, s: VkBuf, b: VkBuf };

fn loadQ8Chunked(vk: *anyopaque, r: *reader_mod.Reader, name: []const u8, n: u32, k: u32, scratch: []u8) !Q8Mat {
    const elems: usize = @as(usize, n) * @as(usize, k);
    const groups = elems / 64;
    const wb = try VkBuf.alloc(vk, elems);
    const sb = try VkBuf.alloc(vk, groups * 2);
    const bb = try VkBuf.alloc(vk, groups * 2);
    const row_bytes: usize = @as(usize, k) * 2;
    const max_rows = @max(@as(usize, 1), scratch.len / row_bytes);
    const gpr = k / 64;
    var row: usize = 0;
    while (row < n) {
        const take = @min(max_rows, n - row);
        const bytes = take * row_bytes;
        const raw = try tensor_bytes.slice(r, name, row * row_bytes, bytes, scratch[0..bytes]);
        quantizeQ8Rows(
            raw,
            wb.ptr[row * k ..][0 .. take * k],
            sb.asU16()[row * gpr ..][0 .. take * gpr],
            bb.asU16()[row * gpr ..][0 .. take * gpr],
            take,
            k,
        );
        row += take;
    }
    return .{ .n = n, .k = k, .w = wb, .s = sb, .b = bb };
}

fn loadQ4Chunked(vk: *anyopaque, r: *reader_mod.Reader, name: []const u8, n: u32, k: u32, scratch: []u8) !Q8Mat {
    const elems: usize = @as(usize, n) * @as(usize, k);
    const groups = elems / 64;
    const wb = try VkBuf.alloc(vk, elems / 2);
    const sb = try VkBuf.alloc(vk, groups * 2);
    const bb = try VkBuf.alloc(vk, groups * 2);
    const row_bytes: usize = @as(usize, k) * 2;
    const max_rows = @max(@as(usize, 1), scratch.len / row_bytes);
    const gpr = k / 64;
    var row: usize = 0;
    while (row < n) {
        const take = @min(max_rows, n - row);
        const bytes = take * row_bytes;
        const raw = try tensor_bytes.slice(r, name, row * row_bytes, bytes, scratch[0..bytes]);
        quantizeQ4Rows(
            raw,
            wb.ptr[row * (k / 2) ..][0 .. take * (k / 2)],
            sb.asU16()[row * gpr ..][0 .. take * gpr],
            bb.asU16()[row * gpr ..][0 .. take * gpr],
            take,
            k,
        );
        row += take;
    }
    return .{ .n = n, .k = k, .w = wb, .s = sb, .b = bb };
}

fn loadDenseChunked(vk: *anyopaque, r: *reader_mod.Reader, name: []const u8, n: u32, k: u32, scratch: []u8, use_q4: bool) !Q8Mat {
    if (use_q4) return loadQ4Chunked(vk, r, name, n, k, scratch);
    return loadQ8Chunked(vk, r, name, n, k, scratch);
}

fn loadBf16(vk: *anyopaque, r: *reader_mod.Reader, name: []const u8, elems: usize, scratch: []u8) !VkBuf {
    const bytes = elems * 2;
    const b = try VkBuf.alloc(vk, bytes);
    const raw = try tensor_bytes.slice(r, name, 0, bytes, scratch[0..bytes]);
    @memcpy(b.ptr[0..bytes], raw);
    return b;
}

fn loadF32Vec(vk: *anyopaque, r: *reader_mod.Reader, name: []const u8, elems: usize, add_one: bool, scratch: []u8) !VkBuf {
    const entry = r.header.get(name) orelse return error.MissingTensor;
    const b = try VkBuf.alloc(vk, elems * 4);
    const dst = b.asF32();
    if (entry.dtype == .f32) {
        const bytes = elems * 4;
        const raw = try tensor_bytes.slice(r, name, 0, bytes, scratch[0..bytes]);
        for (0..elems) |i| {
            const v: f32 = @bitCast(std.mem.readInt(u32, raw[i * 4 ..][0..4], .little));
            dst[i] = if (add_one) v + 1.0 else v;
        }
    } else if (entry.dtype == .bf16) {
        const bytes = elems * 2;
        const raw = try tensor_bytes.slice(r, name, 0, bytes, scratch[0..bytes]);
        for (0..elems) |i| {
            const v = bf(std.mem.readInt(u16, raw[i * 2 ..][0..2], .little));
            dst[i] = if (add_one) v + 1.0 else v;
        }
    } else return error.UnsupportedDtype;
    return b;
}

const IoMode = enum {
    pread,     // direct pread() into mapped Vulkan memory (zero memcpy, zero page faults)
    pread_buf, // pread() into 4KB-aligned RAM buffer + memcpy to Vulkan memory
    odirect,   // O_DIRECT pread() into 4KB-aligned RAM buffer + memcpy to Vulkan memory
    mmap,      // legacy mmap + memcpy via r.slice
};

const ProjLoc = struct {
    file_idx: u16 = 0xffff,
    w_off: u64 = 0,
    s_off: u64 = 0,
    g_off: u64 = 0,
    gs_val: f32 = 0.0,
    has_gs: bool = false,
};

const MissProj = struct {
    layer: usize,
    eid: u32,
    pslot: usize,
    proj_idx: u8,  // 0=gate, 1=up, 2=down
    chunk_idx: u8, // 0..io_chunks-1 (chunk 0 also reads scale + gs)
    is_stage: bool = false,
};

fn cpuTimeMs() f64 {
    var ru: std.c.rusage = undefined;
    if (std.c.getrusage(std.c.rusage.SELF, &ru) != 0) return 0.0;
    const u = @as(f64, @floatFromInt(ru.utime.sec)) * 1000.0 + @as(f64, @floatFromInt(ru.utime.usec)) / 1000.0;
    const s = @as(f64, @floatFromInt(ru.stime.sec)) * 1000.0 + @as(f64, @floatFromInt(ru.stime.usec)) / 1000.0;
    return u + s;
}

fn futexWait(ptr: *const std.atomic.Value(u32), expected: u32) void {
    const linux = std.os.linux;
    _ = linux.syscall4(.futex, @intFromPtr(&ptr.raw), 128, expected, 0); // FUTEX_WAIT_PRIVATE
}

fn futexWakeAll(ptr: *std.atomic.Value(u32)) void {
    const linux = std.os.linux;
    _ = linux.syscall3(.futex, @intFromPtr(&ptr.raw), 129, 0x7fffffff); // FUTEX_WAKE_PRIVATE
}

var g_eintr_retries: std.atomic.Value(u32) = std.atomic.Value(u32).init(0);
var g_p_gemv: u32 = c.VK_PIPE_Q8_GEMV;
var g_p_gemv_sn: u32 = c.VK_PIPE_Q8_GEMV_SN;
var g_p_gemv_m2: u32 = c.VK_PIPE_Q8_GEMV_M2;
var g_p_gemv_sn_m2: u32 = c.VK_PIPE_Q8_GEMV_SN_M2;
var g_p_lm: u32 = c.VK_PIPE_Q8_GEMV;
var g_p_lm_m2: u32 = c.VK_PIPE_Q8_GEMV_M2;
var g_p_sh_gua: u32 = c.VK_PIPE_SHARED_GUA;
var g_p_sh_gua_m2: u32 = c.VK_PIPE_SHARED_GUA;
var g_p_hc_up: u32 = c.VK_PIPE_HC_UP_MIX;
var g_p_hc_up_m2: u32 = c.VK_PIPE_HC_UP_MIX;
const PcRouterLogitsM2 = extern struct { k: u32, experts: u32, out_stride: u32 };
const PcWbNormM2 = extern struct { hidden: u32, streams: u32, do_wb: u32, round_hf: u32, eps: f32, inj_stride: u32 };
const PcBf16M2 = extern struct { n: u32, k: u32, act: u32, streams: u32, y_stride: u32 };
const PcCombM2 = extern struct { hidden: u32, topk: u32, wt_stride: u32 };
const PcWbM2 = extern struct { hidden: u32, streams: u32, round_hf: u32, inj_stride: u32 };
const PcMoeGusM2 = extern struct { n_uniq: u32, topk: u32, n: u32, k: u32, w_stride: u32, s_stride: u32, up_w_off: u32, up_s_off: u32, half_slots: u32 };
const PcMoeM2 = extern struct { n_uniq: u32, topk: u32, n: u32, k: u32, w_stride: u32, s_stride: u32, w_off: u32, s_off: u32, half_slots: u32 };

fn preadAll(fd: std.c.fd_t, dst: []u8, off: u64) bool {
    var done: usize = 0;
    while (done < dst.len) {
        const n = std.c.pread(fd, dst.ptr + done, dst.len - done, @intCast(off + done));
        if (n < 0) {
            if (std.c._errno().* == @intFromEnum(std.c.E.INTR)) {
                _ = g_eintr_retries.fetchAdd(1, .monotonic);
                continue;
            }
            return false;
        }
        if (n == 0) return false;
        done += @intCast(n);
    }
    return true;
}

fn preadAligned(fd: std.c.fd_t, dst: []u8, off: u64, scratch: []align(4096) u8) bool {
    const lo = off & ~@as(u64, 4095);
    const lead: usize = @intCast(off - lo);
    const need = lead + dst.len;
    const total = (need + 4095) & ~@as(usize, 4095);
    if (total > scratch.len) return false;
    var done: usize = 0;
    while (done < total) {
        const n = std.c.pread(fd, scratch.ptr + done, total - done, @intCast(lo + done));
        if (n < 0) {
            if (std.c._errno().* == @intFromEnum(std.c.E.INTR)) {
                _ = g_eintr_retries.fetchAdd(1, .monotonic);
                continue;
            }
            return false;
        }
        if (n == 0) {
            if (done >= need) break;
            return false;
        }
        done += @intCast(n);
    }
    @memcpy(dst, scratch[lead..][0..dst.len]);
    return true;
}

const FP4_BYTE_TO_Q2_NIB: [256]u8 = blk: {
    @setEvalBranchQuota(4000);
    var t: [256]u8 = undefined;
    for (0..256) |b| {
        const lo: u8 = @intCast(b & 0xF);
        const hi: u8 = @intCast((b >> 4) & 0xF);
        const q_lo: u8 = if (lo < 8) (if (lo < 5) 0 else 1) else (if (lo < 13) 2 else 3);
        const q_hi: u8 = if (hi < 8) (if (hi < 5) 0 else 1) else (if (hi < 13) 2 else 3);
        t[b] = q_lo | (q_hi << 2);
    }
    break :blk t;
};

const FP4_NIB_TO_Q3 = [16]u32{ 0, 0, 0, 1, 1, 2, 2, 3, 4, 4, 4, 5, 5, 6, 6, 7 };

fn transcodeFp4ToQ2(dst: []u8, src: []const u8) void {
    for (0..dst.len) |i| {
        dst[i] = FP4_BYTE_TO_Q2_NIB[src[i * 2]] | (FP4_BYTE_TO_Q2_NIB[src[i * 2 + 1]] << 4);
    }
}

fn transcodeFp4ToQ3(dst: []u8, src: []const u8) void {
    const groups = dst.len / 3;
    for (0..groups) |g| {
        const s = src[g * 4 ..];
        const v: u32 = FP4_NIB_TO_Q3[s[0] & 0xF] |
            (FP4_NIB_TO_Q3[s[0] >> 4] << 3) |
            (FP4_NIB_TO_Q3[s[1] & 0xF] << 6) |
            (FP4_NIB_TO_Q3[s[1] >> 4] << 9) |
            (FP4_NIB_TO_Q3[s[2] & 0xF] << 12) |
            (FP4_NIB_TO_Q3[s[2] >> 4] << 15) |
            (FP4_NIB_TO_Q3[s[3] & 0xF] << 18) |
            (FP4_NIB_TO_Q3[s[3] >> 4] << 21);
        dst[g * 3] = @truncate(v);
        dst[g * 3 + 1] = @truncate(v >> 8);
        dst[g * 3 + 2] = @truncate(v >> 16);
    }
}

fn envExpBits() u8 {
    if (std.c.getenv("TF_VK_EXP_BITS")) |ep| {
        const sv = std.mem.span(ep);
        if (sv.len > 0) {
            if (sv[0] == '2') return 2;
            if (sv[0] == '3') return 3;
            return 4;
        }
    }
    if (std.c.getenv("TF_VK_EXP_Q3")) |ep| {
        const sv = std.mem.span(ep);
        if (sv.len > 0 and sv[0] != '0') return 3;
    }
    if (std.c.getenv("TF_VK_EXP_Q2")) |ep| {
        const sv = std.mem.span(ep);
        if (sv.len > 0 and sv[0] != '0') return 2;
    }
    return 4;
}

fn preadAlignedIntoScratch(fd: std.c.fd_t, len: usize, off: u64, scratch: []align(4096) u8) ?[]const u8 {
    const lo = off & ~@as(u64, 4095);
    const lead: usize = @intCast(off - lo);
    const need = lead + len;
    const total = (need + 4095) & ~@as(usize, 4095);
    if (total > scratch.len) return null;
    var done: usize = 0;
    while (done < total) {
        const n = std.c.pread(fd, scratch.ptr + done, total - done, @intCast(lo + done));
        if (n < 0) {
            if (std.c._errno().* == @intFromEnum(std.c.E.INTR)) continue;
            return null;
        }
        if (n == 0) {
            if (done >= need) break;
            return null;
        }
        done += @intCast(n);
    }
    return scratch[lead..][0..len];
}

const ExpertCache = struct {
    const max_bg_workers: usize = 15; // up to 16 total parallel UFS 4.0 pread threads
    const max_shards: usize = 64;
    const max_stage_slots: usize = 12;
    const scratch_bytes: usize = 540 * 1024; // > 512 KiB + 8 KiB alignment headroom

    slots: u32,
    half_slots: u32,
    exp_bits: u8 = 4,
    w_stride: u32,
    s_stride: u32,
    gate_w: u32,
    up_w: u32,
    down_w: u32,
    gate_s: u32,
    up_s: u32,
    down_s: u32,
    b_w0: VkBuf,
    b_w1: VkBuf,
    b_s: VkBuf,
    b_gs_gate: VkBuf,
    b_gs_up: VkBuf,
    b_gs_down: VkBuf,
    b_slot_map: VkBuf,
    b_union: VkBuf,
    // Exact O(1) LRU eviction: key = layer * 256 + eid (layers 0..39 main + layer 40 MTP sidecar)
    key_to_slot: [41 * 256]i32,
    heat: [41 * 256]u32 = @splat(0),
    heat_here: usize = 0,
    evict_lfu: bool = false,
    mtp_sidecar_fd: std.c.fd_t = -1,
    has_mtp_sidecar: bool = false,
    slot_key: []i32,
    lru_prev: []i32,
    lru_next: []i32,
    lru_head: i32,
    lru_tail: i32,
    hits: u64 = 0,
    misses: u64 = 0,
    pf_sub: u64 = 0,
    pf_bytes: u64 = 0,
    read_bytes: u64 = 0,
    spec_reads: u64 = 0,
    spec_used: u64 = 0,
    spec_wasted: u64 = 0,
    spec_bytes: u64 = 0,
    stage_w: []u8 = &.{},
    stage_s: []u8 = &.{},
    stage_gs: [max_stage_slots][3]f32 = @splat(.{ 0, 0, 0 }),
    stage_key: [max_stage_slots]i32 = @splat(-1),
    stage_count: usize = 0,
    last_protected: [8]i32 = @splat(-1),
    last_protected_m2: [16]i32 = @splat(-1),
    last_protected_m2_cnt: usize = 0,
    // Pre-indexed shard fds & tensor file offsets + parallel pread worker pool
    r_ptr: ?*reader_mod.Reader = null,
    io_mode: IoMode = .pread,
    io_chunks: usize = 1,
    n_shards: usize = 0,
    buf_fds: [max_shards]std.c.fd_t = @splat(-1),
    dir_fds: [max_shards]std.c.fd_t = @splat(-1),
    proj_locs: []ProjLoc = &.{},
    worker_scratch: [max_bg_workers + 1]?[]align(4096) u8 = @splat(null),
    miss_jobs: [256]MissProj = undefined,
    n_jobs: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
    job_state: std.atomic.Value(u64) = std.atomic.Value(u64).init(0xFFFF_FFFF),
    cur_gen: u32 = 0,
    done_cnt: std.atomic.Value(usize) = std.atomic.Value(usize).init(0),
    io_err: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
    gen: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
    stop: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    n_bg: usize = 7, // default 8 total threads
    workers: [max_bg_workers]?std.Thread = @splat(null),

    fn startWorkers(ec: *ExpertCache, a: std.mem.Allocator, dir: []const u8, r: *reader_mod.Reader) !void {
        ec.r_ptr = r;
        var total_th: usize = 8;
        if (std.c.getenv("TF_VK_IO_THREADS")) |e| {
            total_th = @max(@as(usize, 1), @min(@as(usize, 16), std.fmt.parseInt(usize, std.mem.span(e), 10) catch 8));
        }
        if (std.c.getenv("TF_VK_IO_CHUNKS")) |e| {
            const cval = std.fmt.parseInt(usize, std.mem.span(e), 10) catch 1;
            ec.io_chunks = if (cval >= 4) 4 else if (cval >= 2) 2 else 1;
        }
        if (std.c.getenv("TF_VK_IO_MODE")) |e| {
            const s = std.mem.span(e);
            if (std.mem.eql(u8, s, "mmap")) ec.io_mode = .mmap
            else if (std.mem.eql(u8, s, "pread_buf")) ec.io_mode = .pread_buf
            else if (std.mem.eql(u8, s, "odirect")) ec.io_mode = .odirect
            else ec.io_mode = .pread;
        }
        if (std.c.getenv("TF_VK_EVICT")) |e| {
            ec.evict_lfu = std.mem.eql(u8, std.mem.span(e), "lfu");
        }

        // Index shard fds & expert tensor file offsets once at init.
        const files = r.checkpoint.files.items;
        ec.n_shards = @min(files.len, max_shards);
        var odirect_ok: usize = 0;
        for (0..ec.n_shards) |i| {
            ec.buf_fds[i] = files[i].file.handle;
            if (ec.io_mode == .odirect) {
                const flags: std.c.O = .{ .ACCMODE = .RDONLY, .DIRECT = true };
                const fd = std.c.open(files[i].path.ptr, flags);
                if (fd >= 0) {
                    ec.dir_fds[i] = fd;
                    odirect_ok += 1;
                } else {
                    ec.dir_fds[i] = ec.buf_fds[i];
                }
            }
        }
        if (ec.io_mode != .mmap) {
            ec.proj_locs = try a.alloc(ProjLoc, 41 * 256 * 3);
            @memset(ec.proj_locs, .{});
            var name_buf: [160]u8 = undefined;
            const pnames = [_][]const u8{ "gate_proj", "up_proj", "down_proj" };
            for (0..40) |L| {
                for (0..256) |eid| {
                    for (0..3) |pidx| {
                        const wn = std.fmt.bufPrint(&name_buf, "model.language_model.layers.{d}.mlp.experts.{d}.{s}.weight", .{ L, eid, pnames[pidx] }) catch continue;
                        var loc: ProjLoc = .{};
                        for (0..ec.n_shards) |fi| {
                            if (files[fi].names.get(wn)) |ew| {
                                loc.file_idx = @intCast(fi);
                                loc.w_off = files[fi].data + ew.begin;
                                const sn = std.fmt.bufPrint(&name_buf, "model.language_model.layers.{d}.mlp.experts.{d}.{s}.weight_scale", .{ L, eid, pnames[pidx] }) catch break;
                                if (files[fi].names.get(sn)) |es| loc.s_off = files[fi].data + es.begin;
                                const gn = std.fmt.bufPrint(&name_buf, "model.language_model.layers.{d}.mlp.experts.{d}.{s}.weight_scale_2", .{ L, eid, pnames[pidx] }) catch break;
                                if (files[fi].names.get(gn)) |eg| loc.g_off = files[fi].data + eg.begin;
                                break;
                            }
                        }
                        ec.proj_locs[(L * 256 + eid) * 3 + pidx] = loc;
                    }
                }
            }
            // Optional layer 40: mtp_experts_nvfp4.safetensors sidecar (fixed-stride 256 experts x 3 projs)
            if (ec.n_shards < max_shards) {
                const sc_path = std.fmt.allocPrintSentinel(a, "{s}/mtp_experts_nvfp4.safetensors", .{dir}, 0) catch null;
                defer if (sc_path) |p| a.free(p);
                if (sc_path) |p| {
                    const bfd = std.c.open(p.ptr, .{ .ACCMODE = .RDONLY });
                    if (bfd >= 0) {
                        var hdr_len_buf: [8]u8 = undefined;
                        if (preadAll(bfd, &hdr_len_buf, 0)) {
                            const hlen = std.mem.readInt(u64, &hdr_len_buf, .little);
                            const base_off: u64 = 8 + hlen;
                            const fi = ec.n_shards;
                            ec.n_shards += 1;
                            ec.buf_fds[fi] = bfd;
                            ec.mtp_sidecar_fd = bfd;
                            if (ec.io_mode == .odirect) {
                                const dfd = std.c.open(p.ptr, .{ .ACCMODE = .RDONLY, .DIRECT = true });
                                if (dfd >= 0) {
                                    ec.dir_fds[fi] = dfd;
                                    odirect_ok += 1;
                                } else {
                                    ec.dir_fds[fi] = bfd;
                                }
                            }
                            const w_sz: u64 = (@as(u64, ec.gate_w) * 4) / @as(u64, ec.exp_bits);
                            const s_sz: u64 = ec.gate_s;
                            const p_stride: u64 = w_sz + s_sz + 4;
                            const e_stride: u64 = 3 * p_stride;
                            for (0..256) |eid| {
                                for (0..3) |pidx| {
                                    const poff = base_off + @as(u64, eid) * e_stride + @as(u64, pidx) * p_stride;
                                    ec.proj_locs[(40 * 256 + eid) * 3 + pidx] = .{
                                        .file_idx = @intCast(fi),
                                        .w_off = poff,
                                        .s_off = poff + w_sz,
                                        .g_off = poff + w_sz + s_sz,
                                    };
                                }
                            }
                            ec.has_mtp_sidecar = true;
                        } else {
                            _ = std.c.close(bfd);
                        }
                    }
                }
            }
        }
        if (ec.io_mode == .pread_buf or ec.io_mode == .odirect or ec.exp_bits != 4) {
            for (0..total_th) |ti| {
                ec.worker_scratch[ti] = try a.alignedAlloc(u8, .fromByteUnits(4096), scratch_bytes);
            }
        }
        ec.stage_w = try a.alloc(u8, max_stage_slots * ec.w_stride);
        ec.stage_s = try a.alloc(u8, max_stage_slots * ec.s_stride);
        std.debug.print("M2_IO mode={s} evict={s} threads={d} chunks={d} shards={d} odirect_fds={d}\n", .{
            @tagName(ec.io_mode), if (ec.evict_lfu) "lfu" else "lru", total_th, ec.io_chunks, ec.n_shards, odirect_ok,
        });

        ec.n_bg = total_th - 1;
        for (0..ec.n_bg) |i| {
            ec.workers[i] = try std.Thread.spawn(.{}, workerMain, .{ ec, i + 1 });
        }
    }

    fn stopWorkers(ec: *ExpertCache, a: std.mem.Allocator) void {
        ec.stop.store(true, .release);
        _ = ec.gen.fetchAdd(1, .release);
        futexWakeAll(&ec.gen);
        for (0..ec.n_bg) |i| {
            if (ec.workers[i]) |th| {
                th.join();
                ec.workers[i] = null;
            }
        }
        for (0..ec.n_shards) |i| {
            if (ec.dir_fds[i] >= 0 and ec.dir_fds[i] != ec.buf_fds[i]) {
                _ = std.c.close(ec.dir_fds[i]);
                ec.dir_fds[i] = -1;
            }
        }
        if (ec.mtp_sidecar_fd >= 0) {
            _ = std.c.close(ec.mtp_sidecar_fd);
            ec.mtp_sidecar_fd = -1;
        }
        for (0..max_bg_workers + 1) |ti| {
            if (ec.worker_scratch[ti]) |s| {
                a.free(s);
                ec.worker_scratch[ti] = null;
            }
        }
        if (ec.proj_locs.len > 0) {
            a.free(ec.proj_locs);
            ec.proj_locs = &.{};
        }
        if (ec.stage_w.len > 0) {
            a.free(ec.stage_w);
            ec.stage_w = &.{};
        }
        if (ec.stage_s.len > 0) {
            a.free(ec.stage_s);
            ec.stage_s = &.{};
        }
    }

    fn loadOneProj(ec: *ExpertCache, r: *reader_mod.Reader, m: MissProj, tid: usize) void {
        const sl = m.pslot;
        const w_off: u32 = switch (m.proj_idx) {
            0 => 0,
            1 => ec.gate_w,
            else => ec.gate_w + ec.up_w,
        };
        const w_len: u32 = switch (m.proj_idx) {
            0 => ec.gate_w,
            1 => ec.up_w,
            else => ec.down_w,
        };
        const s_off: u32 = switch (m.proj_idx) {
            0 => 0,
            1 => ec.gate_s,
            else => ec.gate_s + ec.up_s,
        };
        const s_len: u32 = switch (m.proj_idx) {
            0 => ec.gate_s,
            1 => ec.up_s,
            else => ec.down_s,
        };
        const gs_buf_vk = switch (m.proj_idx) {
            0 => ec.b_gs_gate,
            1 => ec.b_gs_up,
            else => ec.b_gs_down,
        };
        const is_scale_job = (m.chunk_idx == 255);
        const c_len: usize = w_len / ec.io_chunks;
        const c_off: usize = if (is_scale_job) 0 else @as(usize, m.chunk_idx) * c_len;
        const wdst: []u8 = if (m.is_stage)
            ec.stage_w[sl * ec.w_stride + w_off + c_off ..][0..c_len]
        else blk: {
            const wbuf = if (sl >= ec.half_slots) ec.b_w1 else ec.b_w0;
            const local_sl: usize = if (sl >= ec.half_slots) sl - ec.half_slots else sl;
            break :blk wbuf.ptr[local_sl * ec.w_stride + w_off + c_off ..][0..c_len];
        };
        const sdst_full: []u8 = if (m.is_stage)
            ec.stage_s[sl * ec.s_stride + s_off ..][0..s_len]
        else
            ec.b_s.ptr[sl * ec.s_stride + s_off ..][0..s_len];
        const gs_ptr: *f32 = if (m.is_stage) &ec.stage_gs[sl][m.proj_idx] else &gs_buf_vk.asF32()[sl];

        if (ec.io_mode != .mmap) {
            const loc = &ec.proj_locs[(m.layer * 256 + m.eid) * 3 + m.proj_idx];
            if (loc.file_idx < ec.n_shards) {
                const bfd = ec.buf_fds[loc.file_idx];
                if (is_scale_job) {
                    var ok_s = false;
                    if (ec.io_mode == .pread) {
                        ok_s = preadAll(bfd, sdst_full, loc.s_off);
                    } else {
                        const sc = ec.worker_scratch[tid].?;
                        if (ec.io_mode == .odirect) {
                            ok_s = preadAligned(ec.dir_fds[loc.file_idx], sdst_full, loc.s_off, sc);
                        } else {
                            ok_s = preadAll(bfd, sc[0..s_len], loc.s_off);
                            if (ok_s) @memcpy(sdst_full, sc[0..s_len]);
                        }
                        if (!ok_s) ok_s = preadAll(bfd, sdst_full, loc.s_off);
                    }
                    var ok_g = loc.has_gs;
                    if (!ok_g) {
                        var gbuf: [4]u8 = undefined;
                        ok_g = preadAll(bfd, &gbuf, loc.g_off);
                        if (ok_g) {
                            loc.gs_val = @bitCast(std.mem.readInt(u32, &gbuf, .little));
                            loc.has_gs = true;
                        }
                    }
                    if (ok_s and ok_g) {
                        gs_ptr.* = loc.gs_val;
                        return;
                    }
                    std.debug.print("FATAL: expert scale pread failed layer={d} eid={d} proj={d} ok=({},{})\n", .{ m.layer, m.eid, m.proj_idx, ok_s, ok_g });
                    ec.io_err.store(1, .release);
                    return;
                } else {
                    var ok_w = false;
                    if (ec.exp_bits != 4) {
                        const src_len = (c_len * 4) / @as(usize, ec.exp_bits);
                        const w_file_off = loc.w_off + (c_off * 4) / @as(usize, ec.exp_bits);
                        const sc = ec.worker_scratch[tid].?;
                        if (ec.io_mode == .odirect) {
                            if (preadAlignedIntoScratch(ec.dir_fds[loc.file_idx], src_len, w_file_off, sc)) |raw| {
                                if (ec.exp_bits == 2) transcodeFp4ToQ2(wdst, raw) else transcodeFp4ToQ3(wdst, raw);
                                ok_w = true;
                            }
                        }
                        if (!ok_w) {
                            const raw = sc[0..src_len];
                            if (preadAll(bfd, raw, w_file_off)) {
                                if (ec.exp_bits == 2) transcodeFp4ToQ2(wdst, raw) else transcodeFp4ToQ3(wdst, raw);
                                ok_w = true;
                            }
                        }
                    } else if (ec.io_mode == .pread) {
                        ok_w = preadAll(bfd, wdst, loc.w_off + c_off);
                    } else {
                        const sc = ec.worker_scratch[tid].?;
                        if (ec.io_mode == .odirect) {
                            ok_w = preadAligned(ec.dir_fds[loc.file_idx], wdst, loc.w_off + c_off, sc);
                        } else {
                            ok_w = preadAll(bfd, sc[0..c_len], loc.w_off + c_off);
                            if (ok_w) @memcpy(wdst, sc[0..c_len]);
                        }
                        if (!ok_w) ok_w = preadAll(bfd, wdst, loc.w_off + c_off);
                    }
                    if (ok_w) return;
                    std.debug.print("FATAL: expert weight pread failed layer={d} eid={d} proj={d} chunk={d}\n", .{ m.layer, m.eid, m.proj_idx, m.chunk_idx });
                    ec.io_err.store(1, .release);
                    return;
                }
            }
        }

        var name_buf: [160]u8 = undefined;
        var gs_buf: [4]u8 = undefined;
        const pname: []const u8 = switch (m.proj_idx) {
            0 => "gate_proj",
            1 => "up_proj",
            else => "down_proj",
        };
        if (is_scale_job) {
            const sn = std.fmt.bufPrint(&name_buf, "model.language_model.layers.{d}.mlp.experts.{d}.{s}.weight_scale", .{ m.layer, m.eid, pname }) catch return;
            const sdst = ec.b_s.ptr[sl * ec.s_stride + s_off ..][0..s_len];
            const sraw = tensor_bytes.slice(r, sn, 0, s_len, sdst) catch return;
            if (sraw.ptr != sdst.ptr) @memcpy(sdst, sraw);

            const gn = std.fmt.bufPrint(&name_buf, "model.language_model.layers.{d}.mlp.experts.{d}.{s}.weight_scale_2", .{ m.layer, m.eid, pname }) catch return;
            const graw = tensor_bytes.slice(r, gn, 0, 4, &gs_buf) catch return;
            gs_buf_vk.asF32()[sl] = @bitCast(std.mem.readInt(u32, graw[0..4], .little));
        } else {
            const wn = std.fmt.bufPrint(&name_buf, "model.language_model.layers.{d}.mlp.experts.{d}.{s}.weight", .{ m.layer, m.eid, pname }) catch return;
            const wraw = tensor_bytes.slice(r, wn, c_off, c_len, wdst) catch return;
            if (wraw.ptr != wdst.ptr) @memcpy(wdst, wraw);
        }
    }

    fn workerMain(ec: *ExpertCache, tid: usize) void {
        var last_gen: u32 = 0;
        while (true) {
            var cur = ec.gen.load(.acquire);
            var spins: u32 = 0;
            while (cur == last_gen) {
                if (ec.stop.load(.acquire)) return;
                spins += 1;
                if (spins > 400) {
                    futexWait(&ec.gen, last_gen);
                    spins = 0;
                } else {
                    std.atomic.spinLoopHint();
                }
                cur = ec.gen.load(.acquire);
            }
            if (ec.stop.load(.acquire)) return;
            last_gen = cur;
            const r = ec.r_ptr.?;
            while (true) {
                const s = ec.job_state.load(.acquire);
                const g: u32 = @intCast(s >> 32);
                const idx: u32 = @truncate(s);
                if (g != cur or idx == 0xFFFF_FFFF) break;
                const nj = ec.n_jobs.load(.acquire);
                if (idx >= nj) break;
                if (ec.job_state.cmpxchgWeak(s, s + 1, .acq_rel, .acquire) == null) {
                    ec.loadOneProj(r, ec.miss_jobs[idx], tid);
                    _ = ec.done_cnt.fetchAdd(1, .release);
                }
            }
        }
    }

    fn init(a: std.mem.Allocator, vk: *anyopaque, cache_mb: usize, mi: u32, d: u32, exp_bits: u8) !ExpertCache {
        const gate_w: u32 = (mi * (d / 8)) * @as(u32, exp_bits);
        const up_w: u32 = gate_w;
        const down_w: u32 = (d * (mi / 8)) * @as(u32, exp_bits);
        const w_stride: u32 = gate_w + up_w + down_w; // 1,572,864
        const gate_s: u32 = mi * (d / 16);
        const up_s: u32 = gate_s;
        const down_s: u32 = d * (mi / 16);
        const s_stride: u32 = gate_s + up_s + down_s; // 196,608
        const per_slot: usize = @as(usize, w_stride) + @as(usize, s_stride) + 12;
        const max_per_ssbo: u32 = @intCast((@as(usize, 2040) * 1024 * 1024) / w_stride);
        const max_slots: u32 = max_per_ssbo * 2;
        const want_slots: u32 = @intCast(@max(@as(usize, 16), (cache_mb * 1024 * 1024) / per_slot));
        const slots = @min(want_slots, max_slots);
        const half_slots: u32 = (slots + 1) / 2;
        const hi_slots: u32 = @max(@as(u32, 1), slots - half_slots);

        const b_w0 = try VkBuf.alloc(vk, @as(usize, half_slots) * w_stride);
        const b_w1 = try VkBuf.alloc(vk, @as(usize, hi_slots) * w_stride);
        const b_s = try VkBuf.alloc(vk, @as(usize, slots) * s_stride);
        const b_gs_gate = try VkBuf.alloc(vk, @as(usize, slots) * 4);
        const b_gs_up = try VkBuf.alloc(vk, @as(usize, slots) * 4);
        const b_gs_down = try VkBuf.alloc(vk, @as(usize, slots) * 4);
        const b_slot_map = try VkBuf.alloc(vk, 257 * 4);
        const b_union = try VkBuf.alloc(vk, 16 * 16);
        const slot_key = try a.alloc(i32, slots);
        const lru_prev = try a.alloc(i32, slots);
        const lru_next = try a.alloc(i32, slots);
        @memset(slot_key, -1);
        for (0..slots) |i| {
            lru_prev[i] = if (i == 0) -1 else @intCast(i - 1);
            lru_next[i] = if (i + 1 == slots) -1 else @intCast(i + 1);
        }
        return .{
            .slots = slots,
            .half_slots = half_slots,
            .exp_bits = exp_bits,
            .w_stride = w_stride,
            .s_stride = s_stride,
            .gate_w = gate_w,
            .up_w = up_w,
            .down_w = down_w,
            .gate_s = gate_s,
            .up_s = up_s,
            .down_s = down_s,
            .b_w0 = b_w0,
            .b_w1 = b_w1,
            .b_s = b_s,
            .b_gs_gate = b_gs_gate,
            .b_gs_up = b_gs_up,
            .b_gs_down = b_gs_down,
            .b_slot_map = b_slot_map,
            .b_union = b_union,
            .key_to_slot = @splat(-1),
            .slot_key = slot_key,
            .lru_prev = lru_prev,
            .lru_next = lru_next,
            .lru_head = 0,
            .lru_tail = @intCast(slots - 1),
        };
    }

    fn deinit(ec: *ExpertCache, a: std.mem.Allocator) void {
        ec.stopWorkers(a);
        a.free(ec.slot_key);
        a.free(ec.lru_prev);
        a.free(ec.lru_next);
    }

    inline fn touchLru(ec: *ExpertCache, s: i32) void {
        if (s == ec.lru_head) return;
        const su: usize = @intCast(s);
        const pr = ec.lru_prev[su];
        const nx = ec.lru_next[su];
        if (pr >= 0) ec.lru_next[@intCast(pr)] = nx;
        if (nx >= 0) ec.lru_prev[@intCast(nx)] = pr else ec.lru_tail = pr;
        ec.lru_prev[su] = -1;
        ec.lru_next[su] = ec.lru_head;
        if (ec.lru_head >= 0) ec.lru_prev[@intCast(ec.lru_head)] = s;
        ec.lru_head = s;
    }

    fn evictLru(ec: *ExpertCache, prot: []const i32) i32 {
        var cur = ec.lru_tail;
        while (cur >= 0) {
            var is_prot = false;
            for (prot) |ps| if (ps == cur) {
                is_prot = true;
                break;
            };
            if (!is_prot) {
                ec.touchLru(cur);
                return cur;
            }
            cur = ec.lru_prev[@intCast(cur)];
        }
        return 0;
    }

    fn ageHeat(ec: *ExpertCache, layer: usize) void {
        if (!ec.evict_lfu) return;
        if (layer < ec.heat_here) {
            for (&ec.heat) |*x| {
                if (x.* != 0) x.* = @intCast((@as(u64, x.*) * 9) / 10);
            }
        }
        ec.heat_here = layer;
    }

    fn evictVictim(ec: *ExpertCache, prot: []const i32) i32 {
        if (!ec.evict_lfu) return ec.evictLru(prot);
        var best: i32 = -1;
        var best_heat: u64 = 0;
        var best_wait: u64 = 1;
        const groups: u64 = 41;
        const here: u64 = ec.heat_here;
        for (0..ec.slots) |i| {
            const si: i32 = @intCast(i);
            var is_prot = false;
            for (prot) |ps| if (ps == si) {
                is_prot = true;
                break;
            };
            if (is_prot) continue;
            const k = ec.slot_key[i];
            if (k < 0) return si;
            const ku: usize = @intCast(k);
            const h: u64 = ec.heat[ku];
            const lk: u64 = ku / 256;
            const wait: u64 = groups + ((lk + groups - here - 1) % groups) + 1;
            if (best < 0 or h * best_wait < best_heat * wait) {
                best = si;
                best_heat = h;
                best_wait = wait;
            }
        }
        return if (best >= 0) best else 0;
    }

    fn demand8(ec: *ExpertCache, r: *reader_mod.Reader, layer: usize, picks: []const u32) !void {
        ec.ageHeat(layer);
        var protected: [8]i32 = @splat(-1);
        for (picks, 0..) |eid, i| {
            const key: usize = layer * 256 + eid;
            const s = ec.key_to_slot[key];
            if (s >= 0) {
                protected[i] = s;
                ec.touchLru(s);
                ec.hits += 1;
            }
        }
        const smap = ec.b_slot_map.asU32();
        var n_jobs: usize = 0;
        var used_stage: usize = 0;
        for (picks, 0..) |eid, i| {
            const key: usize = layer * 256 + eid;
            var pslot = protected[i];
            if (pslot < 0) {
                // Check dedicated staging buffer FIRST (promote on confirmed use, zero wasted LRU eviction!)
                var st_idx: ?usize = null;
                for (0..ec.stage_count) |si| {
                    if (ec.stage_key[si] == @as(i32, @intCast(key))) {
                        st_idx = si;
                        break;
                    }
                }
                pslot = ec.evictVictim(&protected);
                const psu: usize = @intCast(pslot);
                if (ec.slot_key[psu] >= 0) {
                    ec.key_to_slot[@intCast(ec.slot_key[psu])] = -1;
                }
                ec.slot_key[psu] = @intCast(key);
                ec.key_to_slot[key] = pslot;
                protected[i] = pslot;
                if (st_idx) |si| {
                    // Promote from staging buffer into Vulkan cache slot (in-RAM memcpy, NO flash read!)
                    const wbuf = if (psu >= ec.half_slots) ec.b_w1 else ec.b_w0;
                    const local_sl: usize = if (psu >= ec.half_slots) psu - ec.half_slots else psu;
                    @memcpy(wbuf.ptr[local_sl * ec.w_stride ..][0..ec.w_stride], ec.stage_w[si * ec.w_stride ..][0..ec.w_stride]);
                    @memcpy(ec.b_s.ptr[psu * ec.s_stride ..][0..ec.s_stride], ec.stage_s[si * ec.s_stride ..][0..ec.s_stride]);
                    ec.b_gs_gate.asF32()[psu] = ec.stage_gs[si][0];
                    ec.b_gs_up.asF32()[psu] = ec.stage_gs[si][1];
                    ec.b_gs_down.asF32()[psu] = ec.stage_gs[si][2];
                    ec.stage_key[si] = -1;
                    used_stage += 1;
                    ec.spec_used += 1;
                } else {
                    ec.misses += 1;
                    inline for (0..3) |pidx| {
                        for (0..ec.io_chunks) |cidx| {
                            ec.miss_jobs[n_jobs] = .{ .layer = layer, .eid = eid, .pslot = psu, .proj_idx = pidx, .chunk_idx = @intCast(cidx) };
                            n_jobs += 1;
                        }
                        ec.miss_jobs[n_jobs] = .{ .layer = layer, .eid = eid, .pslot = psu, .proj_idx = pidx, .chunk_idx = 255 };
                        n_jobs += 1;
                    }
                    ec.read_bytes += ec.w_stride + ec.s_stride + 12;
                }
            }
            smap[eid] = @intCast(pslot);
            if (ec.evict_lfu) ec.heat[key] +|= (1 << 16);
        }
        if (ec.stage_count > 0) {
            ec.spec_wasted += ec.stage_count - used_stage;
            ec.stage_count = 0;
        }
        ec.last_protected = protected;
        try ec.runJobs(r, n_jobs);
    }

    fn prepUnionM2(ec: *ExpertCache, layer: usize, picks0: []const u32, picks1: []const u32) struct { uniq: usize, shared: usize, n_jobs: usize, hit_mask0: u32, hit_mask1: u32 } {
        ec.ageHeat(layer);
        var uniq_eids: [16]u32 = undefined;
        var uniq_s0: [16]u32 = @splat(0xffffffff);
        var uniq_s1: [16]u32 = @splat(0xffffffff);
        var n_uniq: usize = 0;
        var n_shared: usize = 0;
        for (picks0, 0..) |eid, si| {
            uniq_eids[n_uniq] = eid;
            uniq_s0[n_uniq] = @intCast(si);
            n_uniq += 1;
        }
        for (picks1, 0..) |eid, si| {
            var found = false;
            for (uniq_eids[0..n_uniq], 0..) |u, ui| {
                if (u == eid) {
                    uniq_s1[ui] = @intCast(si);
                    found = true;
                    break;
                }
            }
            if (found) {
                n_shared += 1;
            } else {
                uniq_eids[n_uniq] = eid;
                uniq_s1[n_uniq] = @intCast(si);
                n_uniq += 1;
            }
        }
        var protected: [16]i32 = @splat(-1);
        for (uniq_eids[0..n_uniq], 0..) |eid, i| {
            const key: usize = layer * 256 + eid;
            const s = ec.key_to_slot[key];
            if (s >= 0) {
                protected[i] = s;
                ec.touchLru(s);
                ec.hits += 1;
            }
        }
        var hit_mask0: u32 = 0;
        for (picks0, 0..) |eid, i| {
            if (ec.key_to_slot[layer * 256 + eid] >= 0) hit_mask0 |= (@as(u32, 1) << @intCast(i));
        }
        var hit_mask1: u32 = 0;
        for (picks1, 0..) |eid, i| {
            if (ec.key_to_slot[layer * 256 + eid] >= 0) hit_mask1 |= (@as(u32, 1) << @intCast(i));
        }
        const smap = ec.b_slot_map.asU32();
        const umap = ec.b_union.asU32();
        var n_jobs: usize = 0;
        for (uniq_eids[0..n_uniq], 0..) |eid, i| {
            const key: usize = layer * 256 + eid;
            var pslot = protected[i];
            if (pslot < 0) {
                pslot = ec.evictVictim(protected[0..n_uniq]);
                const psu: usize = @intCast(pslot);
                if (ec.slot_key[psu] >= 0) {
                    ec.key_to_slot[@intCast(ec.slot_key[psu])] = -1;
                }
                ec.slot_key[psu] = @intCast(key);
                ec.key_to_slot[key] = pslot;
                protected[i] = pslot;
                ec.misses += 1;
                inline for (0..3) |pidx| {
                    for (0..ec.io_chunks) |cidx| {
                        ec.miss_jobs[n_jobs] = .{ .layer = layer, .eid = eid, .pslot = psu, .proj_idx = pidx, .chunk_idx = @intCast(cidx) };
                        n_jobs += 1;
                    }
                    ec.miss_jobs[n_jobs] = .{ .layer = layer, .eid = eid, .pslot = psu, .proj_idx = pidx, .chunk_idx = 255 };
                    n_jobs += 1;
                }
                ec.read_bytes += ec.w_stride + ec.s_stride + 12;
            }
            smap[eid] = @intCast(pslot);
            umap[i * 4 + 0] = @intCast(pslot);
            umap[i * 4 + 1] = uniq_s0[i];
            umap[i * 4 + 2] = uniq_s1[i];
            umap[i * 4 + 3] = 0;
            if (ec.evict_lfu) ec.heat[key] +|= (1 << 16);
        }
        for (0..n_uniq) |i| ec.last_protected_m2[i] = protected[i];
        ec.last_protected_m2_cnt = n_uniq;
        ec.stage_count = 0;
        return .{ .uniq = n_uniq, .shared = n_shared, .n_jobs = n_jobs, .hit_mask0 = hit_mask0, .hit_mask1 = hit_mask1 };
    }

    fn prefetchNextM2(ec: *ExpertCache, r: *reader_mod.Reader, next_layer: usize, pf0: []const u32, pf1: []const u32, max_pf: usize) void {
        if (max_pf == 0) return;
        var pf_prot: [32]i32 = @splat(-1);
        var pcnt: usize = ec.last_protected_m2_cnt;
        for (0..pcnt) |i| pf_prot[i] = ec.last_protected_m2[i];
        // Prioritize experts predicted by BOTH tok0 and tok1, then interleave deduplicated top-K
        var cands: [16]u32 = undefined;
        var nc: usize = 0;
        for (pf0) |e0| {
            for (pf1) |e1| {
                if (e0 == e1 and nc < 16) {
                    var dup = false;
                    for (cands[0..nc]) |c0| {
                        if (c0 == e0) { dup = true; break; }
                    }
                    if (!dup) {
                        cands[nc] = e0;
                        nc += 1;
                    }
                    break;
                }
            }
        }
        const pf_shared_only = blk_pf: {
            if (std.c.getenv("TF_VK_PF_SHARED_ONLY")) |ep| break :blk_pf std.mem.span(ep).len > 0 and std.mem.span(ep)[0] == '1';
            break :blk_pf false;
        };
        const mlen = if (pf_shared_only) 0 else @max(pf0.len, pf1.len);
        for (0..mlen) |i| {
            if (i < pf0.len and nc < 16) {
                var dup = false;
                for (cands[0..nc]) |c0| {
                    if (c0 == pf0[i]) { dup = true; break; }
                }
                if (!dup) {
                    cands[nc] = pf0[i];
                    nc += 1;
                }
            }
            if (i < pf1.len and nc < 16) {
                var dup = false;
                for (cands[0..nc]) |c0| {
                    if (c0 == pf1[i]) { dup = true; break; }
                }
                if (!dup) {
                    cands[nc] = pf1[i];
                    nc += 1;
                }
            }
        }
        var n_jobs: usize = 0;
        var n_pf: usize = 0;
        for (cands[0..nc]) |eid| {
            if (n_pf >= max_pf or eid >= 256) break;
            const key: usize = next_layer * 256 + eid;
            if (ec.key_to_slot[key] >= 0) continue;
            const pslot = ec.evictVictim(pf_prot[0..pcnt]);
            const psu: usize = @intCast(pslot);
            if (ec.slot_key[psu] >= 0) {
                ec.key_to_slot[@intCast(ec.slot_key[psu])] = -1;
            }
            ec.slot_key[psu] = @intCast(key);
            ec.key_to_slot[key] = pslot;
            ec.touchLru(pslot);
            if (ec.evict_lfu) ec.heat[key] +|= (1 << 14);
            if (pcnt < 32) {
                pf_prot[pcnt] = pslot;
                pcnt += 1;
            }
            inline for (0..3) |pidx| {
                for (0..ec.io_chunks) |cidx| {
                    ec.miss_jobs[n_jobs] = .{ .layer = next_layer, .eid = eid, .pslot = psu, .proj_idx = pidx, .chunk_idx = @intCast(cidx) };
                    n_jobs += 1;
                }
                ec.miss_jobs[n_jobs] = .{ .layer = next_layer, .eid = eid, .pslot = psu, .proj_idx = pidx, .chunk_idx = 255 };
                n_jobs += 1;
            }
            n_pf += 1;
            ec.pf_sub += 1;
            ec.pf_bytes += ec.w_stride + ec.s_stride + 12;
        }
        ec.runJobs(r, n_jobs) catch {};
    }

    fn prefetchStaging(ec: *ExpertCache, r: *reader_mod.Reader, next_layer: usize, pred_picks: []const u32, max_st: usize) void {
        ec.stage_count = 0;
        if (max_st == 0) return;
        const cap = @min(max_st, max_stage_slots);
        var n_jobs: usize = 0;
        for (pred_picks) |eid| {
            if (ec.stage_count >= cap) break;
            if (eid >= 256) continue;
            const key: usize = next_layer * 256 + eid;
            if (ec.key_to_slot[key] >= 0) continue; // already in main LRU cache!
            var dup = false;
            for (0..ec.stage_count) |si| if (ec.stage_key[si] == @as(i32, @intCast(key))) {
                dup = true;
                break;
            };
            if (dup) continue;
            const si = ec.stage_count;
            ec.stage_key[si] = @intCast(key);
            ec.stage_count += 1;
            inline for (0..3) |pidx| {
                for (0..ec.io_chunks) |cidx| {
                    ec.miss_jobs[n_jobs] = .{ .layer = next_layer, .eid = eid, .pslot = si, .proj_idx = pidx, .chunk_idx = @intCast(cidx), .is_stage = true };
                    n_jobs += 1;
                }
                ec.miss_jobs[n_jobs] = .{ .layer = next_layer, .eid = eid, .pslot = si, .proj_idx = pidx, .chunk_idx = 255, .is_stage = true };
                n_jobs += 1;
            }
            ec.spec_reads += 1;
            ec.spec_bytes += ec.w_stride + ec.s_stride + 12;
        }
        ec.runJobs(r, n_jobs) catch {
            ec.stage_count = 0;
        };
    }

    fn runJobs(ec: *ExpertCache, r: *reader_mod.Reader, n_jobs: usize) !void {
        if (n_jobs == 0) return;
        ec.io_err.store(0, .release);
        if (ec.n_bg == 0 or n_jobs == 1) {
            for (0..n_jobs) |i| ec.loadOneProj(r, ec.miss_jobs[i], 0);
            if (ec.io_err.load(.acquire) != 0) return error.ExpertReadFailed;
            return;
        }
        const nj32: u32 = @intCast(n_jobs);
        ec.cur_gen +%= 1;
        if (ec.cur_gen == 0) ec.cur_gen = 1;
        const g = ec.cur_gen;
        ec.n_jobs.store(nj32, .release);
        ec.done_cnt.store(0, .release);
        ec.job_state.store((@as(u64, g) << 32) | 0, .release);
        ec.gen.store(g, .release);
        futexWakeAll(&ec.gen);
        while (true) {
            const s = ec.job_state.load(.acquire);
            const sg: u32 = @intCast(s >> 32);
            const idx: u32 = @truncate(s);
            if (sg != g or idx >= nj32) break;
            if (ec.job_state.cmpxchgWeak(s, s + 1, .acq_rel, .acquire) == null) {
                ec.loadOneProj(r, ec.miss_jobs[idx], 0);
                _ = ec.done_cnt.fetchAdd(1, .release);
            }
        }
        while (ec.done_cnt.load(.acquire) < n_jobs) {
            std.atomic.spinLoopHint();
        }
        ec.job_state.store((@as(u64, g) << 32) | 0xFFFF_FFFF, .release);
        if (ec.io_err.load(.acquire) != 0) return error.ExpertReadFailed;
    }

    fn prefetchNext(ec: *ExpertCache, r: *reader_mod.Reader, next_layer: usize, pred_picks: []const u32, max_pf: usize) void {
        if (max_pf == 0) return;
        var pf_prot: [16]i32 = @splat(-1);
        for (0..8) |i| pf_prot[i] = ec.last_protected[i];
        var pcnt: usize = 8;
        var n_jobs: usize = 0;
        var n_pf: usize = 0;
        for (pred_picks) |eid| {
            if (n_pf >= max_pf or eid >= 256) break;
            const key: usize = next_layer * 256 + eid;
            if (ec.key_to_slot[key] >= 0) continue;
            const pslot = ec.evictVictim(pf_prot[0..pcnt]);
            const psu: usize = @intCast(pslot);
            if (ec.slot_key[psu] >= 0) {
                ec.key_to_slot[@intCast(ec.slot_key[psu])] = -1;
            }
            ec.slot_key[psu] = @intCast(key);
            ec.key_to_slot[key] = pslot;
            if (pcnt < 16) {
                pf_prot[pcnt] = pslot;
                pcnt += 1;
            }
            inline for (0..3) |pidx| {
                for (0..ec.io_chunks) |cidx| {
                    ec.miss_jobs[n_jobs] = .{ .layer = next_layer, .eid = eid, .pslot = psu, .proj_idx = pidx, .chunk_idx = @intCast(cidx) };
                    n_jobs += 1;
                }
                ec.miss_jobs[n_jobs] = .{ .layer = next_layer, .eid = eid, .pslot = psu, .proj_idx = pidx, .chunk_idx = 255 };
                n_jobs += 1;
            }
            n_pf += 1;
            ec.pf_sub += 1;
            ec.pf_bytes += ec.w_stride + ec.s_stride + 12;
        }
        ec.runJobs(r, n_jobs) catch {};
    }
};

const LayerSets = struct {
    is_linear: bool,
    has_ple: bool,
    // PLE (layer 1 only)
    s_ple_key: i32 = -1,
    s_ple_val: i32 = -1,
    s_ple_gate: i32 = -1,
    s_ple_conv: i32 = -1,
    // Attn HC
    s_attn_norm: i32,
    s_attn_down: i32,
    s_attn_inj: i32,
    s_attn_up: i32,
    // Linear mixer
    s_qkv: i32 = -1,
    s_z: i32 = -1,
    s_b: i32 = -1,
    s_a: i32 = -1,
    s_gdn_front: i32 = -1,
    s_gdn_recur: i32 = -1,
    // Indexed mixer (QSA)
    s_q: i32 = -1,
    s_k: i32 = -1,
    s_v: i32 = -1,
    s_qsa_prep: i32 = -1,
    s_qsa_attn: i32 = -1,
    // Output proj
    s_wout: i32,
    // MLP HC + Router + Shared
    s_mlp_wbnorm: i32,
    s_mlp_down: i32,
    s_mlp_inj: i32,
    s_mlp_up: i32,
    s_router_logits: i32,
    s_pf_router_logits: i32 = -1,
    s_sh_gua: i32,
    s_sh_down: i32,
    // Token-1 ranged sets for batch-2 (M=2) MTP-1 verify
    s_ple_gate_t1: i32 = -1,
    s_attn_norm_t1: i32 = -1,
    s_attn_inj_t1: i32 = -1,
    s_attn_up_t1: i32 = -1,
    s_qsa_prep_t1: i32 = -1,
    s_qsa_attn_t1: i32 = -1,
    s_mlp_wbnorm_t1: i32 = -1,
    s_mlp_inj_t1: i32 = -1,
    s_mlp_up_t1: i32 = -1,
    s_router_logits_t1: i32 = -1,
    s_pf_router_logits_t1: i32 = -1,
    s_sh_gua_t1: i32 = -1,
};

fn reportRss(io: std.Io, a: std.mem.Allocator) void {
    const txt = std.Io.Dir.cwd().readFileAlloc(io, "/proc/self/status", a, .limited(65536)) catch return;
    defer a.free(txt);
    var it = std.mem.splitScalar(u8, txt, '\n');
    while (it.next()) |line| {
        if (std.mem.startsWith(u8, line, "VmRSS:") or std.mem.startsWith(u8, line, "VmSwap:")) {
            std.debug.print("MEM {s}\n", .{line});
        }
    }
}

fn lookupPleRow(r: *reader_mod.Reader, stem: []const u8, row_in: usize, out: []u16, info: ple_decode.PleInfo) !void {
    return ple_decode.lookupPleRow(r, stem, row_in, out, info);
}

pub fn main(init: std.process.Init) !void {
    const tls: *volatile u8 = &bionic_tls_anchor;
    tls.* = 1;
    if (std.c.getenv("TF_VK_SIGTEST")) |ep| {
        if (std.mem.span(ep).len > 0 and std.mem.span(ep)[0] == '1') {
            c.tf_vk_install_sigusr1_noop();
        }
    }
    const a = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len < 2) {
        std.debug.print("usage: fold8-vk-model40 <model_dir> [steps=48] [cache_mb=1536] [start_token=760] [logits_out_path]\n", .{});
        return;
    }
    const dir = args[1];
    const steps: usize = if (args.len >= 3) try std.fmt.parseInt(usize, args[2], 10) else 48;
    const cache_mb: usize = if (args.len >= 4) try std.fmt.parseInt(usize, args[3], 10) else 1536;
    const start_tok: u32 = if (args.len >= 5) try std.fmt.parseInt(u32, args[4], 10) else 760;
    const logits_path: ?[]const u8 = if (args.len >= 6) args[5] else null;

    const exp_bits: u8 = envExpBits();
    const pipes = [_]c.TfVkSpv{
        spv(&spv_hc_wb_norm, 5, 20),
        spv(&spv_q8_gemv, 5, 20),
        spv(&spv_bf16_gemv, 3, 16),
        spv(&spv_hc_up_mix, 6, 12),
        spv(&spv_gdn_front, 4, 12),
        spv(&spv_gdn_recur, 7, 20),
        spv(&spv_writeback, 3, 12),
        spv(&spv_router_route, 5, 12),
        if (exp_bits == 2) spv(&spv_moe_q2, 8, 36) else if (exp_bits == 3) spv(&spv_moe_q3, 8, 36) else spv(&spv_moe_nvfp4, 8, 36),
        spv(&spv_swiglu, 3, 4),
        spv(&spv_shared_gua, 8, 8),
        spv(&spv_moe_combine, 3, 8),
        spv(&spv_qsa_prep, 6, 28),
        spv(&spv_qsa_attn, 5, 20),
        spv(&spv_ple_gate, 7, 12),
        spv(&spv_ple_conv, 5, 12),
        spv(&spv_router_logits, 4, 8),
        spv(&spv_route_topk, 3, 8),
        if (exp_bits == 2) spv(&spv_moe_gate_up_silu_q2, 9, 32) else if (exp_bits == 3) spv(&spv_moe_gate_up_silu_q3, 9, 32) else spv(&spv_moe_gate_up_silu, 9, 32),
        spv(&spv_argmax_p1, 4, 4),
        spv(&spv_argmax_p2, 4, 0),
        spv(&spv_q8_gemv_sn, 5, 20),
        spv(&spv_q8_gemv_m2, 5, 24),
        spv(&spv_q8_gemv_sn_m2, 5, 24),
        spv(&spv_gdn_front_m2, 4, 20),
        spv(&spv_gdn_recur_m2, 7, 28),
        spv(&spv_ple_conv_m2, 5, 16),
        spv(&spv_mtp_pre_norm, 6, 12),
        spv(&spv_mtp_add_fe, 2, 4),
        spv(&spv_q4_gemv, 5, 20),
        spv(&spv_q4_gemv_sn, 5, 20),
        spv(&spv_q4_gemv_m2, 5, 24),
        spv(&spv_q4_gemv_sn_m2, 5, 24),
        if (exp_bits == 2) spv(&spv_moe_gate_up_silu_q2_m2, 8, 36) else if (exp_bits == 3) spv(&spv_moe_gate_up_silu_q3_m2, 8, 36) else spv(&spv_moe_gate_up_silu_m2, 8, 36),
        if (exp_bits == 2) spv(&spv_moe_q2_m2, 7, 36) else if (exp_bits == 3) spv(&spv_moe_q3_m2, 7, 36) else spv(&spv_moe_nvfp4_m2, 7, 36),
        spv(&spv_shared_gua_q4, 8, 8),
        spv(&spv_shared_gua_q4_m2, 8, 8),
        spv(&spv_hc_up_mix_q4, 6, 12),
        spv(&spv_hc_up_mix_q4_m2, 6, 12),
        spv(&spv_router_logits_m2, 4, 12),
        spv(&spv_hc_wb_norm_m2, 5, 24),
        spv(&spv_bf16_gemv_m2, 3, 20),
        spv(&spv_moe_combine_m2, 3, 12),
        spv(&spv_writeback_m2, 3, 16),
    };
    const vk = c.tf_vk_l0_open(&pipes, pipes.len) orelse return error.VkOpenFailed;
    defer c.tf_vk_l0_close(vk);

    var pf_max: usize = 0;
    if (std.c.getenv("TF_VK_PF_MAX")) |env_p| {
        const s = std.mem.span(env_p);
        pf_max = std.fmt.parseInt(usize, s, 10) catch 0;
    }
    var teacher_ids: [256]u32 = undefined;
    var teacher_len: usize = 0;
    if (std.c.getenv("TF_VK_TEACHER_IDS")) |env_t| {
        const s = std.mem.span(env_t);
        var it = std.mem.splitScalar(u8, s, ',');
        while (it.next()) |tok_s| {
            const trimmed = std.mem.trim(u8, tok_s, " \t\r\n");
            if (trimmed.len == 0) continue;
            if (teacher_len < teacher_ids.len) {
                teacher_ids[teacher_len] = try std.fmt.parseInt(u32, trimmed, 10);
                teacher_len += 1;
            }
        }
    }

    const t_load0 = nowNs();
    var p: cfg.Problem = .{};
    const cfg_path = try std.fs.path.join(a, &.{ dir, "config.json" });
    defer a.free(cfg_path);
    const cfg_txt = try std.Io.Dir.cwd().readFileAlloc(io, cfg_path, a, .limited(1 << 24));
    defer a.free(cfg_txt);
    var mc = try cfg.parse(a, cfg_txt, &p);
    defer mc.deinit();

    var r = try reader_mod.Reader.open(a, io, dir, &mc, &p);
    defer r.close();

    const D: u32 = @intCast(mc.hidden); // 2048
    const S: u32 = @intCast(mc.streams); // 4
    const W: u32 = D * S; // 8192
    const LR: u32 = @intCast(mc.lowrank); // 256
    const CH: u32 = @intCast(mc.convWidth()); // 8192
    const VW: u32 = @intCast(mc.valueWidth()); // 4096
    const VH: u32 = @intCast(mc.value_heads); // 32
    const PW: u32 = CH + VW + 2 * VH; // 12352
    const NQ: u32 = @intCast(mc.heads); // 16
    const NKV: u32 = @intCast(mc.kv_heads); // 2
    const HD: u32 = @intCast(mc.head_dim); // 256
    const RD: u32 = @intCast(mc.rotary); // 64
    const QSA_PW: u32 = NQ * 2 * HD + 2 * NKV * HD; // 9216
    const MI: u32 = @intCast(mc.intermediate); // 512
    const NE: u32 = @intCast(mc.experts); // 256
    const TK: u32 = @intCast(mc.top_k); // 8
    const VOCAB: u32 = @intCast(mc.vocab); // 248320
    const MAX_CTX: u32 = @max(@as(u32, 256), @as(u32, @intCast(steps + 16)));
    const centered = mc.norm_weights == .hf_gamma;
    const conv_bf16 = (r.header.get("model.language_model.layers.0.linear_attn.conv1d.weight") orelse return error.MissingTensor).dtype == .bf16;
    const norm_mid_bf16 = (r.header.get("model.language_model.layers.0.linear_attn.norm.weight") orelse return error.MissingTensor).dtype == .bf16;
    const log2_theta: f32 = @floatCast(@log2(mc.theta));

    const q4_mode: bool = blk: {
        if (std.c.getenv("TF_VK_Q4")) |ep| break :blk std.mem.span(ep).len > 0 and std.mem.span(ep)[0] == '1';
        break :blk false;
    };
    const q4_lm: bool = blk: {
        if (std.c.getenv("TF_VK_Q4_LM")) |ep| break :blk std.mem.span(ep).len > 0 and std.mem.span(ep)[0] == '1';
        break :blk q4_mode;
    };
    const p_gemv: u32 = if (q4_mode) c.VK_PIPE_Q4_GEMV else c.VK_PIPE_Q8_GEMV;
    const p_gemv_sn: u32 = if (q4_mode) c.VK_PIPE_Q4_GEMV_SN else c.VK_PIPE_Q8_GEMV_SN;
    const p_gemv_m2: u32 = if (q4_mode) c.VK_PIPE_Q4_GEMV_M2 else c.VK_PIPE_Q8_GEMV_M2;
    const p_gemv_sn_m2: u32 = if (q4_mode) c.VK_PIPE_Q4_GEMV_SN_M2 else c.VK_PIPE_Q8_GEMV_SN_M2;
    const pipe_lm: u32 = if (q4_lm) c.VK_PIPE_Q4_GEMV else c.VK_PIPE_Q8_GEMV;
    const p_lm_m2: u32 = if (q4_lm) c.VK_PIPE_Q4_GEMV_M2 else c.VK_PIPE_Q8_GEMV_M2;
    g_p_gemv = p_gemv;
    g_p_gemv_sn = p_gemv_sn;
    g_p_gemv_m2 = p_gemv_m2;
    g_p_gemv_sn_m2 = p_gemv_sn_m2;
    g_p_lm = pipe_lm;
    g_p_lm_m2 = p_lm_m2;
    g_p_sh_gua = if (q4_mode) c.VK_PIPE_SHARED_GUA_Q4 else c.VK_PIPE_SHARED_GUA;
    g_p_sh_gua_m2 = if (q4_mode) c.VK_PIPE_SHARED_GUA_Q4_M2 else c.VK_PIPE_SHARED_GUA;
    g_p_hc_up = if (q4_mode) c.VK_PIPE_HC_UP_MIX_Q4 else c.VK_PIPE_HC_UP_MIX;
    g_p_hc_up_m2 = if (q4_mode) c.VK_PIPE_HC_UP_MIX_Q4_M2 else c.VK_PIPE_HC_UP_MIX;

    const mtp_mode: bool = blk: {
        if (std.c.getenv("TF_VK_MTP")) |ep| break :blk std.mem.span(ep).len > 0 and std.mem.span(ep)[0] == '1';
        break :blk false;
    };
    const m2_mode: bool = mtp_mode or blk: {
        if (std.c.getenv("TF_VK_M2")) |ep| break :blk std.mem.span(ep).len > 0 and std.mem.span(ep)[0] == '1';
        break :blk false;
    };
    const m2_mult: usize = if (m2_mode) 2 else 1;
    // 256-byte aligned per-token strides (elements / bytes) for batch-2 ranged descriptors
    const PW_STRIDE: u32 = ((PW + 127) / 128) * 128; // 12416 u16 = 24832 B
    const INJ_STRIDE_B: usize = 256;
    const RLOG_STRIDE_B: usize = 1280; // >= (256+1)*4
    const PICKS_STRIDE_B: usize = 256; // >= (8+1)*4

    // Shared scratch buffers across all 40 layers.
    const b_h = try VkBuf.alloc(vk, m2_mult * W * 2);
    const b_normed = try VkBuf.alloc(vk, m2_mult * W * 2);
    const b_low = try VkBuf.alloc(vk, m2_mult * LR * 2);
    const b_inj = try VkBuf.alloc(vk, if (m2_mode) 2 * INJ_STRIDE_B else S * 2);
    const b_mixed = try VkBuf.alloc(vk, m2_mult * D * 2);
    const b_gdn_in = try VkBuf.alloc(vk, if (m2_mode) 2 * PW_STRIDE * 2 else PW * 2);
    const b_gdn_front = try VkBuf.alloc(vk, m2_mult * CH * 4);
    const b_gdn_out = try VkBuf.alloc(vk, m2_mult * VW * 2);
    const b_qsa_in = try VkBuf.alloc(vk, m2_mult * QSA_PW * 2);
    const b_qsa_q = try VkBuf.alloc(vk, m2_mult * NQ * HD * 2);
    const b_qsa_out = try VkBuf.alloc(vk, m2_mult * NQ * HD * 2);
    const b_branch = try VkBuf.alloc(vk, m2_mult * D * 2);
    const b_rlog = try VkBuf.alloc(vk, if (m2_mode) 2 * RLOG_STRIDE_B else (NE + 1) * 4);
    const b_picks = try VkBuf.alloc(vk, if (m2_mode) 2 * PICKS_STRIDE_B else (TK + 1) * 4);
    const b_wts = try VkBuf.alloc(vk, if (m2_mode) 2 * PICKS_STRIDE_B else (TK + 1) * 4);
    const b_pf_logs = try VkBuf.alloc(vk, if (m2_mode) 2 * RLOG_STRIDE_B else (NE + 1) * 4);
    const b_pf_picks = try VkBuf.alloc(vk, if (m2_mode) 2 * PICKS_STRIDE_B else (TK + 1) * 4);
    const b_pf_wts = try VkBuf.alloc(vk, if (m2_mode) 2 * PICKS_STRIDE_B else (TK + 1) * 4);
    const b_moe_act = try VkBuf.alloc(vk, m2_mult * TK * MI * 2);
    const b_moe_ys = try VkBuf.alloc(vk, m2_mult * TK * D * 2);
    const b_sh_act = try VkBuf.alloc(vk, m2_mult * MI * 2);
    const b_mlp_out = try VkBuf.alloc(vk, m2_mult * D * 2);
    const b_ple_emb = try VkBuf.alloc(vk, m2_mult * mc.ple_dim * 2);
    const b_ple_kv = try VkBuf.alloc(vk, m2_mult * (W + D) * 2);
    const b_ple_gated = try VkBuf.alloc(vk, m2_mult * W * 2);
    const b_ple_normed = try VkBuf.alloc(vk, m2_mult * W * 2);
    const b_ple_tail = try VkBuf.alloc(vk, m2_mult * (mc.ple_conv - 1) * mc.ngram * W * 2);
    @memset(b_ple_tail.asU16(), 0);
    const b_logits = try VkBuf.alloc(vk, m2_mult * VOCAB * 2);

    // Expert cache in mapped GPU slot buffers (with 4-thread parallel pread pool).
    var ec = try ExpertCache.init(a, vk, cache_mb, MI, D, exp_bits);
    defer ec.deinit(a);
    try ec.startWorkers(a, dir, &r);

    // Reusable 34 MB CPU scratch for chunked weight loading (zero peak memory spike).
    const load_scratch = try a.alloc(u8, 34 * 1024 * 1024);
    defer a.free(load_scratch);

    // PLE policy + format/scale (layer 1).
    var ple_policy = try ngram.Policy.init(a, mc.ngram, mc.ngram_heads, mc.vocab, mc.ple_eos, mc.ngram_vocab, mc.seed, 0);
    defer ple_policy.deinit();
    const ple_heads = (mc.ngram - 1) * mc.ngram_heads;
    const ple_info = try ple_decode.detectFormatAndScale(&r, "model.language_model.layers.1.ple.ple_embedding.ngram_embedding", mc.ple_dim / ple_heads);
    var ple_tail_toks: [2]u32 = .{ @intCast(mc.ple_eos), @intCast(mc.ple_eos) };

    // Load all 40 layers into mapped GPU slabs + pre-bind descriptor sets.
    var layers: [40]LayerSets = undefined;
    var wr_ids: [40]i32 = @splat(-1);
    var wg_ids: [40]i32 = @splat(-1);
    var nb: [200]u8 = undefined;
    for (0..mc.layers) |L| {
        const is_lin = mc.kinds[L] == .linear_attention;
        const has_ple = mc.ple[L];
        var ls: LayerSets = .{
            .is_linear = is_lin,
            .has_ple = has_ple,
            .s_attn_norm = -1,
            .s_attn_down = -1,
            .s_attn_inj = -1,
            .s_attn_up = -1,
            .s_wout = -1,
            .s_mlp_wbnorm = -1,
            .s_mlp_down = -1,
            .s_mlp_inj = -1,
            .s_mlp_up = -1,
            .s_router_logits = -1,
            .s_sh_gua = -1,
            .s_sh_down = -1,
        };

        if (has_ple) {
            const pk = try loadDenseChunked(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.ple.key_proj.weight", .{L}), W, @intCast(mc.ple_dim), load_scratch, q4_mode);
            const pv = try loadDenseChunked(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.ple.value_proj.weight", .{L}), D, @intCast(mc.ple_dim), load_scratch, q4_mode);
            const pks = try loadF32Vec(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.ple.norm_key.weight", .{L}), W, centered, load_scratch);
            const pqs = try loadF32Vec(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.ple.norm_query.weight", .{L}), W, centered, load_scratch);
            const pcs = try loadF32Vec(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.ple.norm_conv.weight", .{L}), W, centered, load_scratch);
            const pcw = try loadF32Vec(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.ple.conv1d.weight", .{L}), W * mc.ple_conv, false, load_scratch);
            ls.s_ple_key = c.tf_vk_l0_make_set(vk, if (m2_mode) p_gemv_m2 else p_gemv, &[_]i32{ b_ple_emb.id, pk.w.id, pk.s.id, pk.b.id, b_ple_kv.id }, 5);
            ls.s_ple_val = c.tf_vk_l0_make_set(vk, if (m2_mode) p_gemv_m2 else p_gemv, &[_]i32{ b_ple_emb.id, pv.w.id, pv.s.id, pv.b.id, b_ple_kv.id }, 5);
            ls.s_ple_gate = c.tf_vk_l0_make_set(vk, c.VK_PIPE_PLE_GATE, &[_]i32{ b_ple_kv.id, b_h.id, pks.id, pqs.id, pcs.id, b_ple_gated.id, b_ple_normed.id }, 7);
            ls.s_ple_conv = c.tf_vk_l0_make_set(vk, if (m2_mode) c.VK_PIPE_PLE_CONV_M2 else c.VK_PIPE_PLE_CONV, &[_]i32{ b_ple_tail.id, b_ple_normed.id, pcw.id, b_ple_gated.id, b_h.id }, 5);
            if (m2_mode) {
                const o_pg = [_]u64{ (W + D) * 2, W * 2, 0, 0, 0, W * 2, W * 2 };
                const r_pg = [_]u64{ (W + D) * 2, W * 2, 0, 0, 0, W * 2, W * 2 };
                ls.s_ple_gate_t1 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_PLE_GATE, &[_]i32{ b_ple_kv.id, b_h.id, pks.id, pqs.id, pcs.id, b_ple_gated.id, b_ple_normed.id }, &o_pg, &r_pg, 7);
            }
        }

        const an = try loadF32Vec(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.attn_hyper_connection.hc_norm.weight", .{L}), W, centered, load_scratch);
        const ad = try loadDenseChunked(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.attn_hyper_connection.input_mix_weight_down.weight", .{L}), LR, W, load_scratch, q4_mode);
        const au = try loadDenseChunked(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.attn_hyper_connection.input_mix_weight_up.weight", .{L}), W, LR, load_scratch, q4_mode);
        const ai = try loadBf16(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.attn_hyper_connection.block_inject_weight.weight", .{L}), S * W, load_scratch);
        ls.s_attn_norm = c.tf_vk_l0_make_set(vk, if (m2_mode) c.VK_PIPE_HC_WB_NORM_M2 else c.VK_PIPE_HC_WB_NORM, &[_]i32{ b_h.id, b_branch.id, b_inj.id, an.id, b_normed.id }, 5);
        ls.s_attn_down = c.tf_vk_l0_make_set(vk, if (m2_mode) p_gemv_sn_m2 else p_gemv_sn, &[_]i32{ b_normed.id, ad.w.id, ad.s.id, ad.b.id, b_low.id }, 5);
        ls.s_attn_inj = c.tf_vk_l0_make_set(vk, if (m2_mode) c.VK_PIPE_BF16_GEMV_M2 else c.VK_PIPE_BF16_GEMV, &[_]i32{ b_normed.id, ai.id, b_inj.id }, 3);
        ls.s_attn_up = c.tf_vk_l0_make_set(vk, if (m2_mode) g_p_hc_up_m2 else g_p_hc_up, &[_]i32{ b_low.id, au.w.id, au.s.id, au.b.id, b_normed.id, b_mixed.id }, 6);
        if (m2_mode) {
            const o_an = [_]u64{ W * 2, D * 2, INJ_STRIDE_B, 0, W * 2 };
            const r_an = [_]u64{ W * 2, D * 2, INJ_STRIDE_B, 0, W * 2 };
            ls.s_attn_norm_t1 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_HC_WB_NORM, &[_]i32{ b_h.id, b_branch.id, b_inj.id, an.id, b_normed.id }, &o_an, &r_an, 5);
            const o_ai = [_]u64{ W * 2, 0, INJ_STRIDE_B };
            const r_ai = [_]u64{ W * 2, 0, INJ_STRIDE_B };
            ls.s_attn_inj_t1 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_BF16_GEMV, &[_]i32{ b_normed.id, ai.id, b_inj.id }, &o_ai, &r_ai, 3);
            const o_au = [_]u64{ LR * 2, 0, 0, 0, W * 2, D * 2 };
            const r_au = [_]u64{ LR * 2, 0, 0, 0, W * 2, D * 2 };
            ls.s_attn_up_t1 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_HC_UP_MIX, &[_]i32{ b_low.id, au.w.id, au.s.id, au.b.id, b_normed.id, b_mixed.id }, &o_au, &r_au, 6);
        }

        if (is_lin) {
            const wqkv = try loadDenseChunked(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.linear_attn.in_proj_qkv.weight", .{L}), CH, D, load_scratch, q4_mode);
            const wz = try loadDenseChunked(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.linear_attn.in_proj_z.weight", .{L}), VW, D, load_scratch, q4_mode);
            const wb = try loadDenseChunked(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.linear_attn.in_proj_b.weight", .{L}), VH, D, load_scratch, q4_mode);
            const wa = try loadDenseChunked(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.linear_attn.in_proj_a.weight", .{L}), VH, D, load_scratch, q4_mode);
            const wout = try loadDenseChunked(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.linear_attn.out_proj.weight", .{L}), D, VW, load_scratch, q4_mode);
            const cw = try loadF32Vec(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.linear_attn.conv1d.weight", .{L}), CH * 4, false, load_scratch);
            const alog = try loadF32Vec(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.linear_attn.A_log", .{L}), VH, false, load_scratch);
            const dt = try loadF32Vec(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.linear_attn.dt_bias", .{L}), VH, false, load_scratch);
            const gnorm = try loadF32Vec(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.linear_attn.norm.weight", .{L}), 128, false, load_scratch);
            const b_conv = try VkBuf.alloc(vk, m2_mult * 3 * CH * 2);
            const b_state = try VkBuf.alloc(vk, m2_mult * VH * 128 * 128 * 4);
            @memset(b_conv.asU16(), 0);
            @memset(b_state.asF32(), 0);
            const q8p = if (m2_mode) p_gemv_m2 else p_gemv;
            ls.s_qkv = c.tf_vk_l0_make_set(vk, q8p, &[_]i32{ b_mixed.id, wqkv.w.id, wqkv.s.id, wqkv.b.id, b_gdn_in.id }, 5);
            ls.s_z = c.tf_vk_l0_make_set(vk, q8p, &[_]i32{ b_mixed.id, wz.w.id, wz.s.id, wz.b.id, b_gdn_in.id }, 5);
            ls.s_b = c.tf_vk_l0_make_set(vk, q8p, &[_]i32{ b_mixed.id, wb.w.id, wb.s.id, wb.b.id, b_gdn_in.id }, 5);
            ls.s_a = c.tf_vk_l0_make_set(vk, q8p, &[_]i32{ b_mixed.id, wa.w.id, wa.s.id, wa.b.id, b_gdn_in.id }, 5);
            ls.s_gdn_front = c.tf_vk_l0_make_set(vk, if (m2_mode) c.VK_PIPE_GDN_FRONT_M2 else c.VK_PIPE_GDN_FRONT, &[_]i32{ b_gdn_in.id, b_conv.id, cw.id, b_gdn_front.id }, 4);
            ls.s_gdn_recur = c.tf_vk_l0_make_set(vk, if (m2_mode) c.VK_PIPE_GDN_RECUR_M2 else c.VK_PIPE_GDN_RECUR, &[_]i32{ b_gdn_in.id, b_gdn_front.id, b_state.id, alog.id, dt.id, gnorm.id, b_gdn_out.id }, 7);
            ls.s_wout = c.tf_vk_l0_make_set(vk, if (m2_mode) p_gemv_sn_m2 else p_gemv_sn, &[_]i32{ b_gdn_out.id, wout.w.id, wout.s.id, wout.b.id, b_branch.id }, 5);
        } else {
            const wq = try loadDenseChunked(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.self_attn.q_proj.weight", .{L}), NQ * 2 * HD, D, load_scratch, q4_mode);
            const wk = try loadDenseChunked(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.self_attn.k_proj.weight", .{L}), NKV * HD, D, load_scratch, q4_mode);
            const wv = try loadDenseChunked(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.self_attn.v_proj.weight", .{L}), NKV * HD, D, load_scratch, q4_mode);
            const wo = try loadDenseChunked(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.self_attn.o_proj.weight", .{L}), D, NQ * HD, load_scratch, q4_mode);
            const qn = try loadF32Vec(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.self_attn.q_norm.weight", .{L}), HD, centered, load_scratch);
            const kn = try loadF32Vec(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.self_attn.k_norm.weight", .{L}), HD, centered, load_scratch);
            const b_kc = try VkBuf.alloc(vk, MAX_CTX * NKV * HD * 2);
            const b_vc = try VkBuf.alloc(vk, MAX_CTX * NKV * HD * 2);
            const q8p = if (m2_mode) p_gemv_m2 else p_gemv;
            const q8s = if (m2_mode) p_gemv_sn_m2 else p_gemv_sn;
            ls.s_q = c.tf_vk_l0_make_set(vk, q8p, &[_]i32{ b_mixed.id, wq.w.id, wq.s.id, wq.b.id, b_qsa_in.id }, 5);
            ls.s_k = c.tf_vk_l0_make_set(vk, q8s, &[_]i32{ b_mixed.id, wk.w.id, wk.s.id, wk.b.id, b_qsa_in.id }, 5);
            ls.s_v = c.tf_vk_l0_make_set(vk, q8s, &[_]i32{ b_mixed.id, wv.w.id, wv.s.id, wv.b.id, b_qsa_in.id }, 5);
            ls.s_qsa_prep = c.tf_vk_l0_make_set(vk, c.VK_PIPE_QSA_PREP, &[_]i32{ b_qsa_in.id, qn.id, kn.id, b_qsa_q.id, b_kc.id, b_vc.id }, 6);
            ls.s_qsa_attn = c.tf_vk_l0_make_set(vk, c.VK_PIPE_QSA_ATTN, &[_]i32{ b_qsa_q.id, b_qsa_in.id, b_kc.id, b_vc.id, b_qsa_out.id }, 5);
            ls.s_wout = c.tf_vk_l0_make_set(vk, q8s, &[_]i32{ b_qsa_out.id, wo.w.id, wo.s.id, wo.b.id, b_branch.id }, 5);
            if (m2_mode) {
                const o_qp = [_]u64{ QSA_PW * 2, 0, 0, NQ * HD * 2, 0, 0 };
                const r_qp = [_]u64{ QSA_PW * 2, 0, 0, NQ * HD * 2, 0, 0 };
                ls.s_qsa_prep_t1 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_QSA_PREP, &[_]i32{ b_qsa_in.id, qn.id, kn.id, b_qsa_q.id, b_kc.id, b_vc.id }, &o_qp, &r_qp, 6);
                const o_qa = [_]u64{ NQ * HD * 2, QSA_PW * 2, 0, 0, NQ * HD * 2 };
                const r_qa = [_]u64{ NQ * HD * 2, QSA_PW * 2, 0, 0, NQ * HD * 2 };
                ls.s_qsa_attn_t1 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_QSA_ATTN, &[_]i32{ b_qsa_q.id, b_qsa_in.id, b_kc.id, b_vc.id, b_qsa_out.id }, &o_qa, &r_qa, 5);
            }
        }

        const mn = try loadF32Vec(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp_hyper_connection.hc_norm.weight", .{L}), W, centered, load_scratch);
        const md = try loadDenseChunked(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp_hyper_connection.input_mix_weight_down.weight", .{L}), LR, W, load_scratch, q4_mode);
        const mu = try loadDenseChunked(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp_hyper_connection.input_mix_weight_up.weight", .{L}), W, LR, load_scratch, q4_mode);
        const mi = try loadBf16(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp_hyper_connection.block_inject_weight.weight", .{L}), S * W, load_scratch);
        const wr = try loadBf16(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp.gate.weight", .{L}), NE * D, load_scratch);
        const wg = try loadBf16(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp.shared_expert_gate.weight", .{L}), D, load_scratch);
        const sg = try loadDenseChunked(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp.shared_expert.gate_proj.weight", .{L}), MI, D, load_scratch, q4_mode);
        const su = try loadDenseChunked(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp.shared_expert.up_proj.weight", .{L}), MI, D, load_scratch, q4_mode);
        const sd = try loadDenseChunked(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp.shared_expert.down_proj.weight", .{L}), D, MI, load_scratch, q4_mode);

        ls.s_mlp_wbnorm = c.tf_vk_l0_make_set(vk, if (m2_mode) c.VK_PIPE_HC_WB_NORM_M2 else c.VK_PIPE_HC_WB_NORM, &[_]i32{ b_h.id, b_branch.id, b_inj.id, mn.id, b_normed.id }, 5);
        ls.s_mlp_down = c.tf_vk_l0_make_set(vk, if (m2_mode) p_gemv_sn_m2 else p_gemv_sn, &[_]i32{ b_normed.id, md.w.id, md.s.id, md.b.id, b_low.id }, 5);
        ls.s_mlp_inj = c.tf_vk_l0_make_set(vk, if (m2_mode) c.VK_PIPE_BF16_GEMV_M2 else c.VK_PIPE_BF16_GEMV, &[_]i32{ b_normed.id, mi.id, b_inj.id }, 3);
        ls.s_mlp_up = c.tf_vk_l0_make_set(vk, if (m2_mode) g_p_hc_up_m2 else g_p_hc_up, &[_]i32{ b_low.id, mu.w.id, mu.s.id, mu.b.id, b_normed.id, b_mixed.id }, 6);
        wr_ids[L] = wr.id;
        wg_ids[L] = wg.id;
        ls.s_router_logits = c.tf_vk_l0_make_set(vk, if (m2_mode) c.VK_PIPE_ROUTER_LOGITS_M2 else c.VK_PIPE_ROUTER_LOGITS, &[_]i32{ b_mixed.id, wr.id, wg.id, b_rlog.id }, 4);
        ls.s_sh_gua = c.tf_vk_l0_make_set(vk, if (m2_mode) g_p_sh_gua_m2 else g_p_sh_gua, &[_]i32{ b_mixed.id, sg.w.id, sg.s.id, sg.b.id, su.w.id, su.s.id, su.b.id, b_sh_act.id }, 8);
        ls.s_sh_down = c.tf_vk_l0_make_set(vk, if (m2_mode) p_gemv_sn_m2 else p_gemv_sn, &[_]i32{ b_sh_act.id, sd.w.id, sd.s.id, sd.b.id, b_mlp_out.id }, 5);
        if (m2_mode) {
            const o_mn = [_]u64{ W * 2, D * 2, INJ_STRIDE_B, 0, W * 2 };
            const r_mn = [_]u64{ W * 2, D * 2, INJ_STRIDE_B, 0, W * 2 };
            ls.s_mlp_wbnorm_t1 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_HC_WB_NORM, &[_]i32{ b_h.id, b_branch.id, b_inj.id, mn.id, b_normed.id }, &o_mn, &r_mn, 5);
            const o_mi = [_]u64{ W * 2, 0, INJ_STRIDE_B };
            const r_mi = [_]u64{ W * 2, 0, INJ_STRIDE_B };
            ls.s_mlp_inj_t1 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_BF16_GEMV, &[_]i32{ b_normed.id, mi.id, b_inj.id }, &o_mi, &r_mi, 3);
            const o_mu = [_]u64{ LR * 2, 0, 0, 0, W * 2, D * 2 };
            const r_mu = [_]u64{ LR * 2, 0, 0, 0, W * 2, D * 2 };
            ls.s_mlp_up_t1 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_HC_UP_MIX, &[_]i32{ b_low.id, mu.w.id, mu.s.id, mu.b.id, b_normed.id, b_mixed.id }, &o_mu, &r_mu, 6);
            const o_rl = [_]u64{ D * 2, 0, 0, RLOG_STRIDE_B };
            const r_rl = [_]u64{ D * 2, 0, 0, RLOG_STRIDE_B };
            ls.s_router_logits_t1 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_ROUTER_LOGITS, &[_]i32{ b_mixed.id, wr.id, wg.id, b_rlog.id }, &o_rl, &r_rl, 4);
            const o_sg = [_]u64{ D * 2, 0, 0, 0, 0, 0, 0, MI * 2 };
            const r_sg = [_]u64{ D * 2, 0, 0, 0, 0, 0, 0, MI * 2 };
            ls.s_sh_gua_t1 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_SHARED_GUA, &[_]i32{ b_mixed.id, sg.w.id, sg.s.id, sg.b.id, su.w.id, su.s.id, su.b.id, b_sh_act.id }, &o_sg, &r_sg, 8);
        }
        layers[L] = ls;
    }
    for (0..mc.layers - 1) |L| {
        layers[L].s_pf_router_logits = c.tf_vk_l0_make_set(vk, if (m2_mode) c.VK_PIPE_ROUTER_LOGITS_M2 else c.VK_PIPE_ROUTER_LOGITS, &[_]i32{ b_mixed.id, wr_ids[L + 1], wg_ids[L + 1], b_pf_logs.id }, 4);
        if (m2_mode) {
            const o_prl = [_]u64{ D * 2, 0, 0, RLOG_STRIDE_B };
            const r_prl = [_]u64{ D * 2, 0, 0, RLOG_STRIDE_B };
            layers[L].s_pf_router_logits_t1 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_ROUTER_LOGITS, &[_]i32{ b_mixed.id, wr_ids[L + 1], wg_ids[L + 1], b_pf_logs.id }, &o_prl, &r_prl, 4);
        }
    }

    // Final readout HC + lm_head.
    const fn_norm = try loadF32Vec(vk, &r, "model.language_model.hyper_connection_mixer.hc_norm.weight", W, centered, load_scratch);
    const fn_down = try loadDenseChunked(vk, &r, "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight", LR, W, load_scratch, q4_mode);
    const fn_up = try loadDenseChunked(vk, &r, "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", W, LR, load_scratch, q4_mode);
    const w_lm = try loadDenseChunked(vk, &r, "lm_head.weight", VOCAB, D, load_scratch, q4_lm);

    const s_final_norm = c.tf_vk_l0_make_set(vk, if (m2_mode) c.VK_PIPE_HC_WB_NORM_M2 else c.VK_PIPE_HC_WB_NORM, &[_]i32{ b_h.id, b_branch.id, b_inj.id, fn_norm.id, b_normed.id }, 5);
    const s_final_down = c.tf_vk_l0_make_set(vk, if (m2_mode) p_gemv_m2 else p_gemv, &[_]i32{ b_normed.id, fn_down.w.id, fn_down.s.id, fn_down.b.id, b_low.id }, 5);
    const s_final_up = c.tf_vk_l0_make_set(vk, if (m2_mode) g_p_hc_up_m2 else g_p_hc_up, &[_]i32{ b_low.id, fn_up.w.id, fn_up.s.id, fn_up.b.id, b_normed.id, b_mixed.id }, 6);
    const s_lm_head = c.tf_vk_l0_make_set(vk, if (m2_mode) p_lm_m2 else pipe_lm, &[_]i32{ b_mixed.id, w_lm.w.id, w_lm.s.id, w_lm.b.id, b_logits.id }, 5);

    // Shared Router TopK + MoE + Combine + Writeback + GPU Argmax sets.
    const b_am_pv = try VkBuf.alloc(vk, m2_mult * 256 * 4);
    const b_am_pi = try VkBuf.alloc(vk, m2_mult * 256 * 4);
    const b_am_pnf = try VkBuf.alloc(vk, m2_mult * 256 * 4);
    const b_am_out = try VkBuf.alloc(vk, if (m2_mode) 512 else 8);
    const s_argmax_p1 = c.tf_vk_l0_make_set(vk, c.VK_PIPE_ARGMAX_P1, &[_]i32{ b_logits.id, b_am_pv.id, b_am_pi.id, b_am_pnf.id }, 4);
    const s_argmax_p2 = c.tf_vk_l0_make_set(vk, c.VK_PIPE_ARGMAX_P2, &[_]i32{ b_am_pv.id, b_am_pi.id, b_am_pnf.id, b_am_out.id }, 4);
    const s_route_topk = c.tf_vk_l0_make_set(vk, c.VK_PIPE_ROUTE_TOPK, &[_]i32{ b_rlog.id, b_picks.id, b_wts.id }, 3);
    const s_pf_topk = c.tf_vk_l0_make_set(vk, c.VK_PIPE_ROUTE_TOPK, &[_]i32{ b_pf_logs.id, b_pf_picks.id, b_pf_wts.id }, 3);
    const s_moe_gus = c.tf_vk_l0_make_set(vk, c.VK_PIPE_MOE_GATE_UP_SILU, &[_]i32{ b_mixed.id, ec.b_w0.id, ec.b_s.id, ec.b_gs_gate.id, ec.b_gs_up.id, b_picks.id, ec.b_slot_map.id, b_moe_act.id, ec.b_w1.id }, 9);
    const s_moe_down = c.tf_vk_l0_make_set(vk, c.VK_PIPE_MOE_NVFP4, &[_]i32{ b_moe_act.id, ec.b_w0.id, ec.b_s.id, ec.b_gs_down.id, b_picks.id, ec.b_slot_map.id, b_moe_ys.id, ec.b_w1.id }, 8);
    const s_combine = c.tf_vk_l0_make_set(vk, c.VK_PIPE_MOE_COMBINE, &[_]i32{ b_moe_ys.id, b_wts.id, b_mlp_out.id }, 3);
    const s_wb = c.tf_vk_l0_make_set(vk, c.VK_PIPE_WRITEBACK, &[_]i32{ b_h.id, b_mlp_out.id, b_inj.id }, 3);

    var s_final_norm_t1: i32 = -1;
    var s_final_up_t1: i32 = -1;
    var s_argmax_p1_t1: i32 = -1;
    var s_argmax_p2_t1: i32 = -1;
    var s_route_topk_t1: i32 = -1;
    var s_pf_topk_t1: i32 = -1;
    var s_moe_gus_t1: i32 = -1;
    var s_moe_down_t1: i32 = -1;
    var s_moe_gus_m2: i32 = -1;
    var s_moe_down_m2: i32 = -1;
    var s_combine_m2: i32 = -1;
    var s_wb_m2: i32 = -1;
    var s_combine_t1: i32 = -1;
    var s_wb_t1: i32 = -1;
    if (m2_mode) {
        const o_fn = [_]u64{ W * 2, D * 2, INJ_STRIDE_B, 0, W * 2 };
        const r_fn = [_]u64{ W * 2, D * 2, INJ_STRIDE_B, 0, W * 2 };
        s_final_norm_t1 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_HC_WB_NORM, &[_]i32{ b_h.id, b_branch.id, b_inj.id, fn_norm.id, b_normed.id }, &o_fn, &r_fn, 5);
        const o_fu = [_]u64{ LR * 2, 0, 0, 0, W * 2, D * 2 };
        const r_fu = [_]u64{ LR * 2, 0, 0, 0, W * 2, D * 2 };
        s_final_up_t1 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_HC_UP_MIX, &[_]i32{ b_low.id, fn_up.w.id, fn_up.s.id, fn_up.b.id, b_normed.id, b_mixed.id }, &o_fu, &r_fu, 6);
        const o_a1 = [_]u64{ VOCAB * 2, 256 * 4, 256 * 4, 256 * 4 };
        const r_a1 = [_]u64{ VOCAB * 2, 256 * 4, 256 * 4, 256 * 4 };
        s_argmax_p1_t1 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_ARGMAX_P1, &[_]i32{ b_logits.id, b_am_pv.id, b_am_pi.id, b_am_pnf.id }, &o_a1, &r_a1, 4);
        const o_a2 = [_]u64{ 256 * 4, 256 * 4, 256 * 4, 256 };
        const r_a2 = [_]u64{ 256 * 4, 256 * 4, 256 * 4, 256 };
        s_argmax_p2_t1 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_ARGMAX_P2, &[_]i32{ b_am_pv.id, b_am_pi.id, b_am_pnf.id, b_am_out.id }, &o_a2, &r_a2, 4);
        const o_rt = [_]u64{ RLOG_STRIDE_B, PICKS_STRIDE_B, PICKS_STRIDE_B };
        const r_rt = [_]u64{ RLOG_STRIDE_B, PICKS_STRIDE_B, PICKS_STRIDE_B };
        s_route_topk_t1 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_ROUTE_TOPK, &[_]i32{ b_rlog.id, b_picks.id, b_wts.id }, &o_rt, &r_rt, 3);
        s_pf_topk_t1 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_ROUTE_TOPK, &[_]i32{ b_pf_logs.id, b_pf_picks.id, b_pf_wts.id }, &o_rt, &r_rt, 3);
        const o_mg = [_]u64{ D * 2, 0, 0, 0, 0, PICKS_STRIDE_B, 0, TK * MI * 2, 0 };
        const r_mg = [_]u64{ D * 2, 0, 0, 0, 0, PICKS_STRIDE_B, 0, TK * MI * 2, 0 };
        s_moe_gus_t1 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_MOE_GATE_UP_SILU, &[_]i32{ b_mixed.id, ec.b_w0.id, ec.b_s.id, ec.b_gs_gate.id, ec.b_gs_up.id, b_picks.id, ec.b_slot_map.id, b_moe_act.id, ec.b_w1.id }, &o_mg, &r_mg, 9);
        const o_md = [_]u64{ TK * MI * 2, 0, 0, 0, PICKS_STRIDE_B, 0, TK * D * 2, 0 };
        const r_md = [_]u64{ TK * MI * 2, 0, 0, 0, PICKS_STRIDE_B, 0, TK * D * 2, 0 };
        s_moe_down_t1 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_MOE_NVFP4, &[_]i32{ b_moe_act.id, ec.b_w0.id, ec.b_s.id, ec.b_gs_down.id, b_picks.id, ec.b_slot_map.id, b_moe_ys.id, ec.b_w1.id }, &o_md, &r_md, 8);
        s_moe_gus_m2 = c.tf_vk_l0_make_set(vk, c.VK_PIPE_MOE_GATE_UP_SILU_M2, &[_]i32{ b_mixed.id, ec.b_w0.id, ec.b_s.id, ec.b_gs_gate.id, ec.b_gs_up.id, ec.b_union.id, b_moe_act.id, ec.b_w1.id }, 8);
        s_moe_down_m2 = c.tf_vk_l0_make_set(vk, c.VK_PIPE_MOE_NVFP4_M2, &[_]i32{ b_moe_act.id, ec.b_w0.id, ec.b_s.id, ec.b_gs_down.id, ec.b_union.id, b_moe_ys.id, ec.b_w1.id }, 7);
        s_combine_m2 = c.tf_vk_l0_make_set(vk, c.VK_PIPE_MOE_COMBINE_M2, &[_]i32{ b_moe_ys.id, b_wts.id, b_mlp_out.id }, 3);
        s_wb_m2 = c.tf_vk_l0_make_set(vk, c.VK_PIPE_WRITEBACK_M2, &[_]i32{ b_h.id, b_mlp_out.id, b_inj.id }, 3);
        const o_cb = [_]u64{ TK * D * 2, PICKS_STRIDE_B, D * 2 };
        const r_cb = [_]u64{ TK * D * 2, PICKS_STRIDE_B, D * 2 };
        s_combine_t1 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_MOE_COMBINE, &[_]i32{ b_moe_ys.id, b_wts.id, b_mlp_out.id }, &o_cb, &r_cb, 3);
        const o_wb = [_]u64{ W * 2, D * 2, INJ_STRIDE_B };
        const r_wb = [_]u64{ W * 2, D * 2, INJ_STRIDE_B };
        s_wb_t1 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_WRITEBACK, &[_]i32{ b_h.id, b_mlp_out.id, b_inj.id }, &o_wb, &r_wb, 3);
    }

    // Optional Vulkan MTP-1 head (layer 40 NVFP4 experts from mtp_experts_nvfp4.safetensors + Q8 dense projections).
    const MtpSets = struct {
        b_emb: VkBuf,
        s_pre_norm0: i32,
        s_pre_norm1: i32,
        s_pre_norm_self: i32,
        s_fc_emb: i32,
        s_fc_hid: [4]i32,
        s_add_fe: i32,
        s_attn_norm: i32,
        s_attn_down: i32,
        s_attn_inj: i32,
        s_attn_up: i32,
        s_q: i32,
        s_k: i32,
        s_v: i32,
        s_qsa_prep: i32,
        s_qsa_attn: i32,
        s_wout: i32,
        s_mlp_wbnorm: i32,
        s_mlp_down: i32,
        s_mlp_inj: i32,
        s_mlp_up: i32,
        s_router_logits: i32,
        s_sh_gua: i32,
        s_sh_down: i32,
        s_wb: i32,
        s_final_norm: i32,
        s_final_down: i32,
        s_final_up: i32,
        s_lm_head: i32,
    };
    var mtp_sets: ?MtpSets = null;
    if (mtp_mode) {
        if (!ec.has_mtp_sidecar) return error.MissingMtpSidecar;
        const b_mtp_emb = try VkBuf.alloc(vk, D * 2);
        const b_mtp_enorm = try VkBuf.alloc(vk, D * 2);
        const b_mtp_hnorm = try VkBuf.alloc(vk, W * 2);
        const b_mtp_fe = try VkBuf.alloc(vk, D * 2);
        const b_mtp_h = try VkBuf.alloc(vk, W * 2);
        const b_mtp_kc = try VkBuf.alloc(vk, MAX_CTX * NKV * HD * 2);
        const b_mtp_vc = try VkBuf.alloc(vk, MAX_CTX * NKV * HD * 2);

        const ne_w = try loadF32Vec(vk, &r, "mtp.pre_fc_norm_embedding.weight", D, centered, load_scratch);
        const nh_w = try loadF32Vec(vk, &r, "mtp.pre_fc_norm_hidden.weight", W, centered, load_scratch);
        const fc_emb = try loadDenseChunked(vk, &r, "mtp.fc_embedding.weight", D, D, load_scratch, q4_mode);
        const fc_hid = try loadDenseChunked(vk, &r, "mtp.fc_hidden.weight", D, D, load_scratch, q4_mode);

        const an = try loadF32Vec(vk, &r, "mtp.layers.0.attn_hyper_connection.hc_norm.weight", W, centered, load_scratch);
        const ad = try loadDenseChunked(vk, &r, "mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight", LR, W, load_scratch, q4_mode);
        const au = try loadDenseChunked(vk, &r, "mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight", W, LR, load_scratch, q4_mode);
        const ai = try loadBf16(vk, &r, "mtp.layers.0.attn_hyper_connection.block_inject_weight.weight", S * W, load_scratch);

        const wq = try loadDenseChunked(vk, &r, "mtp.layers.0.self_attn.q_proj.weight", NQ * 2 * HD, D, load_scratch, q4_mode);
        const wk = try loadDenseChunked(vk, &r, "mtp.layers.0.self_attn.k_proj.weight", NKV * HD, D, load_scratch, q4_mode);
        const wv = try loadDenseChunked(vk, &r, "mtp.layers.0.self_attn.v_proj.weight", NKV * HD, D, load_scratch, q4_mode);
        const wo = try loadDenseChunked(vk, &r, "mtp.layers.0.self_attn.o_proj.weight", D, NQ * HD, load_scratch, q4_mode);
        const qn = try loadF32Vec(vk, &r, "mtp.layers.0.self_attn.q_norm.weight", HD, centered, load_scratch);
        const kn = try loadF32Vec(vk, &r, "mtp.layers.0.self_attn.k_norm.weight", HD, centered, load_scratch);

        const mn = try loadF32Vec(vk, &r, "mtp.layers.0.mlp_hyper_connection.hc_norm.weight", W, centered, load_scratch);
        const md = try loadDenseChunked(vk, &r, "mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight", LR, W, load_scratch, q4_mode);
        const mu = try loadDenseChunked(vk, &r, "mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight", W, LR, load_scratch, q4_mode);
        const mi = try loadBf16(vk, &r, "mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight", S * W, load_scratch);
        const wr = try loadBf16(vk, &r, "mtp.layers.0.mlp.gate.weight", NE * D, load_scratch);
        const wg = try loadBf16(vk, &r, "mtp.layers.0.mlp.shared_expert_gate.weight", D, load_scratch);
        const sg = try loadDenseChunked(vk, &r, "mtp.layers.0.mlp.shared_expert.gate_proj.weight", MI, D, load_scratch, q4_mode);
        const su = try loadDenseChunked(vk, &r, "mtp.layers.0.mlp.shared_expert.up_proj.weight", MI, D, load_scratch, q4_mode);
        const sd = try loadDenseChunked(vk, &r, "mtp.layers.0.mlp.shared_expert.down_proj.weight", D, MI, load_scratch, q4_mode);

        const mfn = try loadF32Vec(vk, &r, "mtp.hyper_connection_mixer.hc_norm.weight", W, centered, load_scratch);
        const mfd = try loadDenseChunked(vk, &r, "mtp.hyper_connection_mixer.input_mix_weight_down.weight", LR, W, load_scratch, q4_mode);
        const mfu = try loadDenseChunked(vk, &r, "mtp.hyper_connection_mixer.input_mix_weight_up.weight", W, LR, load_scratch, q4_mode);

        const o_pn1 = [_]u64{ 0, W * 2, 0, 0, 0, 0 };
        const r_pn1 = [_]u64{ 0, W * 2, 0, 0, 0, 0 };
        var fc_hid_sets: [4]i32 = undefined;
        for (0..4) |s_idx| {
            const off_b: u64 = @as(u64, s_idx) * D * 2;
            const o_fh = [_]u64{ off_b, 0, 0, 0, off_b };
            const r_fh = [_]u64{ D * 2, 0, 0, 0, D * 2 };
            fc_hid_sets[s_idx] = c.tf_vk_l0_make_set_ranged(vk, p_gemv_sn, &[_]i32{ b_mtp_hnorm.id, fc_hid.w.id, fc_hid.s.id, fc_hid.b.id, b_mtp_h.id }, &o_fh, &r_fh, 5);
        }
        mtp_sets = .{
            .b_emb = b_mtp_emb,
            .s_pre_norm0 = c.tf_vk_l0_make_set(vk, c.VK_PIPE_MTP_PRE_NORM, &[_]i32{ b_mtp_emb.id, b_h.id, ne_w.id, nh_w.id, b_mtp_enorm.id, b_mtp_hnorm.id }, 6),
            .s_pre_norm1 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_MTP_PRE_NORM, &[_]i32{ b_mtp_emb.id, b_h.id, ne_w.id, nh_w.id, b_mtp_enorm.id, b_mtp_hnorm.id }, &o_pn1, &r_pn1, 6),
            .s_pre_norm_self = c.tf_vk_l0_make_set(vk, c.VK_PIPE_MTP_PRE_NORM, &[_]i32{ b_mtp_emb.id, b_mtp_h.id, ne_w.id, nh_w.id, b_mtp_enorm.id, b_mtp_hnorm.id }, 6),
            .s_fc_emb = c.tf_vk_l0_make_set(vk, p_gemv_sn, &[_]i32{ b_mtp_enorm.id, fc_emb.w.id, fc_emb.s.id, fc_emb.b.id, b_mtp_fe.id }, 5),
            .s_fc_hid = fc_hid_sets,
            .s_add_fe = c.tf_vk_l0_make_set(vk, c.VK_PIPE_MTP_ADD_FE, &[_]i32{ b_mtp_fe.id, b_mtp_h.id }, 2),
            .s_attn_norm = c.tf_vk_l0_make_set(vk, c.VK_PIPE_HC_WB_NORM, &[_]i32{ b_mtp_h.id, b_branch.id, b_inj.id, an.id, b_normed.id }, 5),
            .s_attn_down = c.tf_vk_l0_make_set(vk, p_gemv_sn, &[_]i32{ b_normed.id, ad.w.id, ad.s.id, ad.b.id, b_low.id }, 5),
            .s_attn_inj = c.tf_vk_l0_make_set(vk, c.VK_PIPE_BF16_GEMV, &[_]i32{ b_normed.id, ai.id, b_inj.id }, 3),
            .s_attn_up = c.tf_vk_l0_make_set(vk, g_p_hc_up, &[_]i32{ b_low.id, au.w.id, au.s.id, au.b.id, b_normed.id, b_mixed.id }, 6),
            .s_q = c.tf_vk_l0_make_set(vk, p_gemv, &[_]i32{ b_mixed.id, wq.w.id, wq.s.id, wq.b.id, b_qsa_in.id }, 5),
            .s_k = c.tf_vk_l0_make_set(vk, p_gemv_sn, &[_]i32{ b_mixed.id, wk.w.id, wk.s.id, wk.b.id, b_qsa_in.id }, 5),
            .s_v = c.tf_vk_l0_make_set(vk, p_gemv_sn, &[_]i32{ b_mixed.id, wv.w.id, wv.s.id, wv.b.id, b_qsa_in.id }, 5),
            .s_qsa_prep = c.tf_vk_l0_make_set(vk, c.VK_PIPE_QSA_PREP, &[_]i32{ b_qsa_in.id, qn.id, kn.id, b_qsa_q.id, b_mtp_kc.id, b_mtp_vc.id }, 6),
            .s_qsa_attn = c.tf_vk_l0_make_set(vk, c.VK_PIPE_QSA_ATTN, &[_]i32{ b_qsa_q.id, b_qsa_in.id, b_mtp_kc.id, b_mtp_vc.id, b_qsa_out.id }, 5),
            .s_wout = c.tf_vk_l0_make_set(vk, p_gemv_sn, &[_]i32{ b_qsa_out.id, wo.w.id, wo.s.id, wo.b.id, b_branch.id }, 5),
            .s_mlp_wbnorm = c.tf_vk_l0_make_set(vk, c.VK_PIPE_HC_WB_NORM, &[_]i32{ b_mtp_h.id, b_branch.id, b_inj.id, mn.id, b_normed.id }, 5),
            .s_mlp_down = c.tf_vk_l0_make_set(vk, p_gemv_sn, &[_]i32{ b_normed.id, md.w.id, md.s.id, md.b.id, b_low.id }, 5),
            .s_mlp_inj = c.tf_vk_l0_make_set(vk, c.VK_PIPE_BF16_GEMV, &[_]i32{ b_normed.id, mi.id, b_inj.id }, 3),
            .s_mlp_up = c.tf_vk_l0_make_set(vk, g_p_hc_up, &[_]i32{ b_low.id, mu.w.id, mu.s.id, mu.b.id, b_normed.id, b_mixed.id }, 6),
            .s_router_logits = c.tf_vk_l0_make_set(vk, c.VK_PIPE_ROUTER_LOGITS, &[_]i32{ b_mixed.id, wr.id, wg.id, b_rlog.id }, 4),
            .s_sh_gua = c.tf_vk_l0_make_set(vk, g_p_sh_gua, &[_]i32{ b_mixed.id, sg.w.id, sg.s.id, sg.b.id, su.w.id, su.s.id, su.b.id, b_sh_act.id }, 8),
            .s_sh_down = c.tf_vk_l0_make_set(vk, p_gemv_sn, &[_]i32{ b_sh_act.id, sd.w.id, sd.s.id, sd.b.id, b_mlp_out.id }, 5),
            .s_wb = c.tf_vk_l0_make_set(vk, c.VK_PIPE_WRITEBACK, &[_]i32{ b_mtp_h.id, b_mlp_out.id, b_inj.id }, 3),
            .s_final_norm = c.tf_vk_l0_make_set(vk, c.VK_PIPE_HC_WB_NORM, &[_]i32{ b_mtp_h.id, b_branch.id, b_inj.id, mfn.id, b_normed.id }, 5),
            .s_final_down = c.tf_vk_l0_make_set(vk, p_gemv_sn, &[_]i32{ b_normed.id, mfd.w.id, mfd.s.id, mfd.b.id, b_low.id }, 5),
            .s_final_up = c.tf_vk_l0_make_set(vk, g_p_hc_up, &[_]i32{ b_low.id, mfu.w.id, mfu.s.id, mfu.b.id, b_normed.id, b_mixed.id }, 6),
            .s_lm_head = c.tf_vk_l0_make_set(vk, pipe_lm, &[_]i32{ b_mixed.id, w_lm.w.id, w_lm.s.id, w_lm.b.id, b_logits.id }, 5),
        };
    }

    const load_s = @as(f64, @floatFromInt(nowNs() - t_load0)) / 1e9;
    std.debug.print("M2_LOAD s={d:.2} layers={d} cache_slots={d} cache_mb={d} steps={d} pf_max={d} teacher={d}\n", .{ load_s, mc.layers, ec.slots, cache_mb, steps, pf_max, teacher_len });
    reportRss(io, a);
    reportRss(io, a);

    // Push constant structs.
    const PcWbNorm = extern struct { hidden: u32, streams: u32, do_wb: u32, round_hf: u32, eps: f32 };
    const PcQ8 = extern struct { n: u32, k: u32, out_off: u32, act: u32, streams: u32 };
    const PcBf16 = extern struct { n: u32, k: u32, act: u32, streams: u32 };
    const PcUpMix = extern struct { hidden: u32, streams: u32, k: u32 };
    const PcGdnFront = extern struct { keys: u32, values: u32, conv_bf16: u32 };
    const PcGdnRecur = extern struct { keys: u32, values: u32, gate_sig: u32, norm_mid: u32, eps: f32 };
    const PcRouterLogits = extern struct { k: u32, experts: u32 };
    const PcRouteTopk = extern struct { experts: u32, topk: u32 };
    const PcMoe = extern struct { slots: u32, n: u32, k: u32, repeat: u32, w_stride: u32, s_stride: u32, w_off: u32, s_off: u32, half_slots: u32 };
    const PcMoeGus = extern struct { slots: u32, n: u32, k: u32, w_stride: u32, s_stride: u32, up_w_off: u32, up_s_off: u32, half_slots: u32 };
    const PcArgmax = extern struct { vocab: u32 };
    const PcSwiglu = extern struct { count: u32 };
    _ = PcSwiglu;
    const PcShGua = extern struct { n: u32, k: u32 };
    const PcComb = extern struct { hidden: u32, topk: u32 };
    const PcWb = extern struct { hidden: u32, streams: u32, round_hf: u32 };
    const PcQsaPrep = extern struct { nq: u32, nkv: u32, hd: u32, rd: u32, pos: u32, eps: f32, log2base: f32 };
    const PcQsaAttn = extern struct { nq: u32, nkv: u32, hd: u32, ntok: u32, scale: f32 };
    const PcPleGate = extern struct { hidden: u32, streams: u32, eps: f32 };
    const PcPleConv = extern struct { wide: u32, taps: u32, dil: u32 };

    const FrontCtx = struct {
        vk: *anyopaque,
        mc: *const cfg.Config,
        D: u32,
        S: u32,
        W: u32,
        LR: u32,
        CH: u32,
        VW: u32,
        VH: u32,
        NQ: u32,
        NKV: u32,
        HD: u32,
        RD: u32,
        NE: u32,
        TK: u32,
        conv_bf16: bool,
        norm_mid_bf16: bool,
        log2_theta: f32,
        s_route_topk: i32,
        s_pf_topk: i32,
        pf_max: usize,
        spec_topk: usize,
        pf_recall: bool,
        do_prof: bool,
        gdn_bd: bool,

        fn record(ctx: @This(), ls: LayerSets, step: usize, ts_base: u32) void {
            if (ls.has_ple) {
                const pc_pk: PcQ8 = .{ .n = ctx.W, .k = @intCast(ctx.mc.ple_dim), .out_off = 0, .act = 0, .streams = ctx.S };
                c.tf_vk_l0_dispatch_nb(ctx.vk, g_p_gemv, ls.s_ple_key, &pc_pk, @sizeOf(PcQ8), (ctx.W + 15) / 16, 1, 1);
                const pc_pv: PcQ8 = .{ .n = ctx.D, .k = @intCast(ctx.mc.ple_dim), .out_off = ctx.W, .act = 0, .streams = ctx.S };
                c.tf_vk_l0_dispatch_nb(ctx.vk, g_p_gemv, ls.s_ple_val, &pc_pv, @sizeOf(PcQ8), (ctx.D + 15) / 16, 1, 1);
                c.tf_vk_l0_barrier(ctx.vk);
                const pc_pg: PcPleGate = .{ .hidden = ctx.D, .streams = ctx.S, .eps = ctx.mc.eps };
                c.tf_vk_l0_dispatch(ctx.vk, c.VK_PIPE_PLE_GATE, ls.s_ple_gate, &pc_pg, @sizeOf(PcPleGate), ctx.S, 1, 1);
                const pc_pc: PcPleConv = .{ .wide = ctx.W, .taps = @intCast(ctx.mc.ple_conv), .dil = @intCast(ctx.mc.ngram) };
                c.tf_vk_l0_dispatch(ctx.vk, c.VK_PIPE_PLE_CONV, ls.s_ple_conv, &pc_pc, @sizeOf(PcPleConv), ctx.W / 256, 1, 1);
            }

            const pc_an: PcWbNorm = .{ .hidden = ctx.D, .streams = ctx.S, .do_wb = 0, .round_hf = 1, .eps = ctx.mc.eps };
            c.tf_vk_l0_dispatch(ctx.vk, c.VK_PIPE_HC_WB_NORM, ls.s_attn_norm, &pc_an, @sizeOf(PcWbNorm), 1, 1, 1);
            const pc_ad: PcQ8 = .{ .n = ctx.LR, .k = ctx.W, .out_off = 0, .act = 1, .streams = ctx.S };
            c.tf_vk_l0_dispatch_nb(ctx.vk, g_p_gemv_sn, ls.s_attn_down, &pc_ad, @sizeOf(PcQ8), (ctx.LR + 3) / 4, 1, 1);
            const pc_ai: PcBf16 = .{ .n = ctx.S, .k = ctx.W, .act = 2, .streams = ctx.S };
            c.tf_vk_l0_dispatch_nb(ctx.vk, c.VK_PIPE_BF16_GEMV, ls.s_attn_inj, &pc_ai, @sizeOf(PcBf16), ctx.S, 1, 1);
            c.tf_vk_l0_barrier(ctx.vk);
            const pc_au: PcUpMix = .{ .hidden = ctx.D, .streams = ctx.S, .k = ctx.LR };
            c.tf_vk_l0_dispatch(ctx.vk, g_p_hc_up, ls.s_attn_up, &pc_au, @sizeOf(PcUpMix), (ctx.D + 3) / 4, 1, 1);
            const bd = (ctx.gdn_bd and ts_base == 1 and ls.is_linear);
            if (bd) c.tf_vk_l0_ts(ctx.vk, 4);

            if (ls.is_linear) {
                const pc_qkv: PcQ8 = .{ .n = ctx.CH, .k = ctx.D, .out_off = 0, .act = 0, .streams = ctx.S };
                c.tf_vk_l0_dispatch_nb(ctx.vk, g_p_gemv, ls.s_qkv, &pc_qkv, @sizeOf(PcQ8), (ctx.CH + 15) / 16, 1, 1);
                const pc_z: PcQ8 = .{ .n = ctx.VW, .k = ctx.D, .out_off = ctx.CH, .act = 0, .streams = ctx.S };
                c.tf_vk_l0_dispatch_nb(ctx.vk, g_p_gemv, ls.s_z, &pc_z, @sizeOf(PcQ8), (ctx.VW + 15) / 16, 1, 1);
                const pc_b: PcQ8 = .{ .n = ctx.VH, .k = ctx.D, .out_off = ctx.CH + ctx.VW, .act = 0, .streams = ctx.S };
                c.tf_vk_l0_dispatch_nb(ctx.vk, g_p_gemv, ls.s_b, &pc_b, @sizeOf(PcQ8), (ctx.VH + 15) / 16, 1, 1);
                const pc_a: PcQ8 = .{ .n = ctx.VH, .k = ctx.D, .out_off = ctx.CH + ctx.VW + ctx.VH, .act = 0, .streams = ctx.S };
                c.tf_vk_l0_dispatch_nb(ctx.vk, g_p_gemv, ls.s_a, &pc_a, @sizeOf(PcQ8), (ctx.VH + 15) / 16, 1, 1);
                c.tf_vk_l0_barrier(ctx.vk);
                if (bd) c.tf_vk_l0_ts(ctx.vk, 5);
                const pc_gf: PcGdnFront = .{ .keys = @intCast(ctx.mc.key_heads), .values = ctx.VH, .conv_bf16 = @intFromBool(ctx.conv_bf16) };
                c.tf_vk_l0_dispatch(ctx.vk, c.VK_PIPE_GDN_FRONT, ls.s_gdn_front, &pc_gf, @sizeOf(PcGdnFront), ctx.CH / 128, 1, 1);
                if (bd) c.tf_vk_l0_ts(ctx.vk, 6);
                const pc_gr: PcGdnRecur = .{ .keys = @intCast(ctx.mc.key_heads), .values = ctx.VH, .gate_sig = @intFromBool(ctx.mc.gate == .sigmoid), .norm_mid = @intFromBool(ctx.norm_mid_bf16), .eps = ctx.mc.eps };
                c.tf_vk_l0_dispatch(ctx.vk, c.VK_PIPE_GDN_RECUR, ls.s_gdn_recur, &pc_gr, @sizeOf(PcGdnRecur), ctx.VH, 1, 1);
                if (bd) c.tf_vk_l0_ts(ctx.vk, 7);
                const pc_wo: PcQ8 = .{ .n = ctx.D, .k = ctx.VW, .out_off = 0, .act = 0, .streams = ctx.S };
                c.tf_vk_l0_dispatch(ctx.vk, g_p_gemv_sn, ls.s_wout, &pc_wo, @sizeOf(PcQ8), (ctx.D + 3) / 4, 1, 1);
            } else {
                const pc_q: PcQ8 = .{ .n = ctx.NQ * 2 * ctx.HD, .k = ctx.D, .out_off = 0, .act = 0, .streams = ctx.S };
                c.tf_vk_l0_dispatch_nb(ctx.vk, g_p_gemv, ls.s_q, &pc_q, @sizeOf(PcQ8), (ctx.NQ * 2 * ctx.HD + 15) / 16, 1, 1);
                const pc_k: PcQ8 = .{ .n = ctx.NKV * ctx.HD, .k = ctx.D, .out_off = ctx.NQ * 2 * ctx.HD, .act = 0, .streams = ctx.S };
                c.tf_vk_l0_dispatch_nb(ctx.vk, g_p_gemv_sn, ls.s_k, &pc_k, @sizeOf(PcQ8), (ctx.NKV * ctx.HD + 3) / 4, 1, 1);
                const pc_v: PcQ8 = .{ .n = ctx.NKV * ctx.HD, .k = ctx.D, .out_off = ctx.NQ * 2 * ctx.HD + ctx.NKV * ctx.HD, .act = 0, .streams = ctx.S };
                c.tf_vk_l0_dispatch_nb(ctx.vk, g_p_gemv_sn, ls.s_v, &pc_v, @sizeOf(PcQ8), (ctx.NKV * ctx.HD + 3) / 4, 1, 1);
                c.tf_vk_l0_barrier(ctx.vk);
                const pc_qp: PcQsaPrep = .{ .nq = ctx.NQ, .nkv = ctx.NKV, .hd = ctx.HD, .rd = ctx.RD, .pos = @intCast(step), .eps = ctx.mc.eps, .log2base = ctx.log2_theta };
                c.tf_vk_l0_dispatch(ctx.vk, c.VK_PIPE_QSA_PREP, ls.s_qsa_prep, &pc_qp, @sizeOf(PcQsaPrep), ctx.NQ + ctx.NKV, 1, 1);
                const pc_qa: PcQsaAttn = .{ .nq = ctx.NQ, .nkv = ctx.NKV, .hd = ctx.HD, .ntok = @intCast(step + 1), .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(ctx.HD))) };
                c.tf_vk_l0_dispatch(ctx.vk, c.VK_PIPE_QSA_ATTN, ls.s_qsa_attn, &pc_qa, @sizeOf(PcQsaAttn), ctx.NQ, 1, 1);
                const pc_wo: PcQ8 = .{ .n = ctx.D, .k = ctx.NQ * ctx.HD, .out_off = 0, .act = 0, .streams = ctx.S };
                c.tf_vk_l0_dispatch(ctx.vk, g_p_gemv_sn, ls.s_wout, &pc_wo, @sizeOf(PcQ8), (ctx.D + 3) / 4, 1, 1);
            }
            if (ctx.do_prof) c.tf_vk_l0_ts(ctx.vk, ts_base);

            const pc_mn: PcWbNorm = .{ .hidden = ctx.D, .streams = ctx.S, .do_wb = 1, .round_hf = 1, .eps = ctx.mc.eps };
            c.tf_vk_l0_dispatch(ctx.vk, c.VK_PIPE_HC_WB_NORM, ls.s_mlp_wbnorm, &pc_mn, @sizeOf(PcWbNorm), 1, 1, 1);
            const pc_md: PcQ8 = .{ .n = ctx.LR, .k = ctx.W, .out_off = 0, .act = 1, .streams = ctx.S };
            c.tf_vk_l0_dispatch_nb(ctx.vk, g_p_gemv_sn, ls.s_mlp_down, &pc_md, @sizeOf(PcQ8), (ctx.LR + 3) / 4, 1, 1);
            const pc_mi: PcBf16 = .{ .n = ctx.S, .k = ctx.W, .act = 2, .streams = ctx.S };
            c.tf_vk_l0_dispatch_nb(ctx.vk, c.VK_PIPE_BF16_GEMV, ls.s_mlp_inj, &pc_mi, @sizeOf(PcBf16), ctx.S, 1, 1);
            c.tf_vk_l0_barrier(ctx.vk);
            const pc_mu: PcUpMix = .{ .hidden = ctx.D, .streams = ctx.S, .k = ctx.LR };
            c.tf_vk_l0_dispatch(ctx.vk, g_p_hc_up, ls.s_mlp_up, &pc_mu, @sizeOf(PcUpMix), (ctx.D + 3) / 4, 1, 1);
            if (ctx.do_prof) c.tf_vk_l0_ts(ctx.vk, ts_base + 1);

            const pc_rl: PcRouterLogits = .{ .k = ctx.D, .experts = ctx.NE };
            const r_wg: u32 = (ctx.NE + 2) / 2;
            c.tf_vk_l0_dispatch_nb(ctx.vk, c.VK_PIPE_ROUTER_LOGITS, ls.s_router_logits, &pc_rl, @sizeOf(PcRouterLogits), r_wg, 1, 1);
            const do_pf = ((ctx.pf_max > 0 or ctx.spec_topk > 0 or ctx.pf_recall) and ls.s_pf_router_logits >= 0);
            if (do_pf) {
                c.tf_vk_l0_dispatch_nb(ctx.vk, c.VK_PIPE_ROUTER_LOGITS, ls.s_pf_router_logits, &pc_rl, @sizeOf(PcRouterLogits), r_wg, 1, 1);
            }
            c.tf_vk_l0_barrier(ctx.vk);
            const pc_tk: PcRouteTopk = .{ .experts = ctx.NE, .topk = ctx.TK };
            c.tf_vk_l0_dispatch_nb(ctx.vk, c.VK_PIPE_ROUTE_TOPK, ctx.s_route_topk, &pc_tk, @sizeOf(PcRouteTopk), 1, 1, 1);
            if ((ctx.pf_max > 0 or ctx.spec_topk == 8) and ls.s_pf_router_logits >= 0) {
                c.tf_vk_l0_dispatch_nb(ctx.vk, c.VK_PIPE_ROUTE_TOPK, ctx.s_pf_topk, &pc_tk, @sizeOf(PcRouteTopk), 1, 1, 1);
            }
            if (ctx.do_prof) c.tf_vk_l0_ts(ctx.vk, ts_base + 2);
        }
    };
    const do_prof = blk: {
        if (std.c.getenv("TF_VK_PROFILE")) |ep| break :blk std.mem.span(ep).len > 0 and std.mem.span(ep)[0] == '1';
        break :blk false;
    };
    const gdn_bd = blk: {
        if (std.c.getenv("TF_VK_GDN_BD")) |ep| break :blk std.mem.span(ep).len > 0 and std.mem.span(ep)[0] == '1';
        break :blk false;
    };
    const pf_recall = blk: {
        if (std.c.getenv("TF_VK_PF_RECALL")) |ep| break :blk std.mem.span(ep).len > 0 and std.mem.span(ep)[0] == '1';
        break :blk false;
    };
    const spec_topk: usize = blk: {
        if (std.c.getenv("TF_VK_SPEC_TOPK")) |ep| break :blk @min(@as(usize, 12), std.fmt.parseInt(usize, std.mem.span(ep), 10) catch 0);
        break :blk 0;
    };
    const spec_max: usize = blk: {
        if (std.c.getenv("TF_VK_SPEC_MAX")) |ep| break :blk @min(@as(usize, 12), std.fmt.parseInt(usize, std.mem.span(ep), 10) catch 2);
        break :blk 2;
    };
    const spec_margin: f32 = blk: {
        if (std.c.getenv("TF_VK_SPEC_MARGIN")) |ep| break :blk std.fmt.parseFloat(f32, std.mem.span(ep)) catch 0.0;
        break :blk 0.0;
    };
    if (spec_topk > 0) {
        std.debug.print("M2_SPEC topk={d} max_stage={d} margin={d:.3}\n", .{ spec_topk, spec_max, spec_margin });
    }
    const fctx: FrontCtx = .{
        .vk = vk,
        .mc = &mc,
        .D = D,
        .S = S,
        .W = W,
        .LR = LR,
        .CH = CH,
        .VW = VW,
        .VH = VH,
        .NQ = NQ,
        .NKV = NKV,
        .HD = HD,
        .RD = RD,
        .NE = NE,
        .TK = TK,
        .conv_bf16 = conv_bf16,
        .norm_mid_bf16 = norm_mid_bf16,
        .log2_theta = log2_theta,
        .s_route_topk = s_route_topk,
        .s_pf_topk = s_pf_topk,
        .pf_max = pf_max,
        .spec_topk = spec_topk,
        .pf_recall = pf_recall,
        .do_prof = do_prof,
        .gdn_bd = gdn_bd,
    };

    const logits_file: ?std.Io.File = if (logits_path) |lp| try std.Io.Dir.cwd().createFile(io, lp, .{}) else null;
    defer if (logits_file) |f| f.close(io);
    const router_dump_file: ?std.Io.File = if (std.c.getenv("TF_VK_ROUTER_DUMP")) |env_rd| try std.Io.Dir.cwd().createFile(io, std.mem.span(env_rd), .{}) else null;
    defer if (router_dump_file) |f| f.close(io);

    var tok = if (teacher_len > 0) teacher_ids[0] else start_tok;
    var emb_row: [4096]u8 = undefined;
    var ple_ids: [16]usize = undefined;
    var picked = try a.alloc(u32, steps);
    defer a.free(picked);

    var tot_gpu_ns: u64 = 0;
    var tot_io_ns: u64 = 0;
    var cool_wall_ns: u64 = 0;
    var cool_cnt: u64 = 0;
    var last24_wall_ns: u64 = 0;
    var last24_gpu_ns: u64 = 0;
    var last24_io_ns: u64 = 0;
    var last24_misses: u64 = 0;
    var last24_bytes: u64 = 0;
    var last24_pf_sub: u64 = 0;
    var last24_pf_bytes: u64 = 0;
    const ProfAcc = struct {
        n: f64 = 0,
        wall: f64 = 0,
        io: f64 = 0,
        gpu_wall: f64 = 0,
        gdn: f64 = 0,
        qsa: f64 = 0,
        mlp_hc: f64 = 0,
        router: f64 = 0,
        moe: f64 = 0,
        lm: f64 = 0,
        argmax: f64 = 0,
    };
    var prof_cool: ProfAcc = .{};
    var prof_last24: ProfAcc = .{};
    var prof_w24: ProfAcc = .{};
    const do_sha_m2 = blk_sha: {
        if (std.c.getenv("TF_VK_LOGITS_SHA")) |ep| break :blk_sha std.mem.span(ep).len > 0 and std.mem.span(ep)[0] == '1';
        break :blk_sha false;
    };
    var sha = std.crypto.hash.sha2.Sha256.init(.{});

    // Pre-record all 31 static command buffers (Submit 0 + 29 GDN-front submits + Layer 39 lm_head)!
    var is_static: [41]bool = @splat(false);
    if (!m2_mode and pf_max == 0 and spec_topk == 0 and !pf_recall and !gdn_bd) {
        if (c.tf_vk_l0_rec_begin(vk, 0) != 0) return error.VkBeginFailed;
        if (do_prof) {
            c.tf_vk_l0_ts_reset(vk, 4);
            c.tf_vk_l0_ts(vk, 0);
        }
        fctx.record(layers[0], 0, 1);
        if (c.tf_vk_l0_rec_end(vk) != 0) return error.VkSubmitFailed;
        is_static[0] = true;

        for (0..mc.layers) |L| {
            const can_static = (L + 1 == mc.layers) or layers[L + 1].is_linear;
            if (!can_static) continue;
            const ls = layers[L];
            const n_ts: u32 = if (L + 1 < mc.layers) 5 else 3;
            if (c.tf_vk_l0_rec_begin(vk, @intCast(L + 1)) != 0) return error.VkBeginFailed;
            if (do_prof) {
                c.tf_vk_l0_ts_reset(vk, n_ts);
                c.tf_vk_l0_ts(vk, 0);
            }
            const pc_gus: PcMoeGus = .{ .slots = TK, .n = MI, .k = D, .w_stride = ec.w_stride, .s_stride = ec.s_stride, .up_w_off = ec.gate_w, .up_s_off = ec.gate_s, .half_slots = ec.half_slots };
            c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_MOE_GATE_UP_SILU, s_moe_gus, &pc_gus, @sizeOf(PcMoeGus), (MI + 1) / 2, TK, 1);
            const pc_sg: PcShGua = .{ .n = MI, .k = D };
            c.tf_vk_l0_dispatch_nb(vk, g_p_sh_gua, ls.s_sh_gua, &pc_sg, @sizeOf(PcShGua), (MI + 7) / 8, 1, 1);
            c.tf_vk_l0_barrier(vk);
            const pc_md2: PcMoe = .{ .slots = TK, .n = D, .k = MI, .repeat = 1, .w_stride = ec.w_stride, .s_stride = ec.s_stride, .w_off = ec.gate_w + ec.up_w, .s_off = ec.gate_s + ec.up_s, .half_slots = ec.half_slots };
            c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_MOE_NVFP4, s_moe_down, &pc_md2, @sizeOf(PcMoe), (D + 3) / 4, TK, 1);
            const pc_sd: PcQ8 = .{ .n = D, .k = MI, .out_off = 0, .act = 0, .streams = S };
            c.tf_vk_l0_dispatch_nb(vk, g_p_gemv_sn, ls.s_sh_down, &pc_sd, @sizeOf(PcQ8), (D + 3) / 4, 1, 1);
            c.tf_vk_l0_barrier(vk);
            const pc_cb: PcComb = .{ .hidden = D, .topk = TK };
            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_MOE_COMBINE, s_combine, &pc_cb, @sizeOf(PcComb), D / 128, 1, 1);
            const pc_wb: PcWb = .{ .hidden = D, .streams = S, .round_hf = 1 };
            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_WRITEBACK, s_wb, &pc_wb, @sizeOf(PcWb), D / 128, S, 1);
            if (do_prof) c.tf_vk_l0_ts(vk, 1);
            if (L + 1 < mc.layers) {
                fctx.record(layers[L + 1], 0, 2);
            } else {
                const pc_fn: PcWbNorm = .{ .hidden = D, .streams = S, .do_wb = 0, .round_hf = 1, .eps = mc.eps };
                c.tf_vk_l0_dispatch(vk, c.VK_PIPE_HC_WB_NORM, s_final_norm, &pc_fn, @sizeOf(PcWbNorm), 1, 1, 1);
                const pc_fd: PcQ8 = .{ .n = LR, .k = W, .out_off = 0, .act = 1, .streams = S };
                c.tf_vk_l0_dispatch(vk, g_p_gemv, s_final_down, &pc_fd, @sizeOf(PcQ8), (LR + 15) / 16, 1, 1);
                const pc_fu: PcUpMix = .{ .hidden = D, .streams = S, .k = LR };
                c.tf_vk_l0_dispatch(vk, g_p_hc_up, s_final_up, &pc_fu, @sizeOf(PcUpMix), (D + 3) / 4, 1, 1);
                const pc_lm: PcQ8 = .{ .n = VOCAB, .k = D, .out_off = 0, .act = 0, .streams = S };
                c.tf_vk_l0_dispatch(vk, g_p_lm, s_lm_head, &pc_lm, @sizeOf(PcQ8), (VOCAB + 15) / 16, 1, 1);
                const pc_am: PcArgmax = .{ .vocab = VOCAB };
                c.tf_vk_l0_dispatch(vk, c.VK_PIPE_ARGMAX_P1, s_argmax_p1, &pc_am, @sizeOf(PcArgmax), 256, 1, 1);
                c.tf_vk_l0_dispatch(vk, c.VK_PIPE_ARGMAX_P2, s_argmax_p2, &pc_am, 0, 1, 1, 1);
                if (do_prof) c.tf_vk_l0_ts(vk, 2);
            }
            if (c.tf_vk_l0_rec_end(vk) != 0) return error.VkSubmitFailed;
            is_static[L + 1] = true;
        }
    }

    var tot_wall_ns: u64 = 0;
    var win48_wall_ns: u64 = 0;
    var win48_gpu_ns: u64 = 0;
    var win48_io_ns: u64 = 0;
    var win48_bytes: u64 = 0;
    var win48_misses: u64 = 0;
    var win48_spec_used: u64 = 0;
    var win48_spec_wasted: u64 = 0;
    var win48_spec_bytes: u64 = 0;
    var win48_cpu0: f64 = cpuTimeMs();
    var pf_rec8: u64 = 0;
    var pf_rec12: u64 = 0;
    var pf_rec16: u64 = 0;
    var pf_rec_tot: u64 = 0;
    var prev_pf_top16: [16]u32 = @splat(0);
    const do_sigtest: bool = blk: {
        if (std.c.getenv("TF_VK_SIGTEST")) |ep| break :blk std.mem.span(ep).len > 0 and std.mem.span(ep)[0] == '1';
        break :blk false;
    };
    const gpu_only: bool = blk: {
        if (std.c.getenv("TF_VK_GPU_ONLY")) |ep| break :blk std.mem.span(ep).len > 0 and std.mem.span(ep)[0] == '1';
        break :blk false;
    };
    const io_only: bool = blk: {
        if (std.c.getenv("TF_VK_IO_ONLY")) |ep| break :blk std.mem.span(ep).len > 0 and std.mem.span(ep)[0] == '1';
        break :blk false;
    };
    const cadence_ms: u64 = blk: {
        if (std.c.getenv("TF_VK_CADENCE_MS")) |ep| break :blk std.fmt.parseInt(u64, std.mem.span(ep), 10) catch 0;
        break :blk 0;
    };
    if (io_only) {
        const misses_per_step: usize = blk: {
            if (std.c.getenv("TF_VK_IO_ONLY_MISSES")) |ep| break :blk std.fmt.parseInt(usize, std.mem.span(ep), 10) catch 68;
            break :blk 68;
        };
        const t_io0 = nowNs();
        var tot_io_bytes: u64 = 0;
        var cursor: usize = 0;
        for (0..steps) |s_idx| {
            const st0 = nowNs();
            var rem = misses_per_step;
            while (rem > 0) {
                const take = @min(rem, TK);
                var fake_picks: [8]u32 = undefined;
                const layer = (cursor / 256) % mc.layers;
                for (0..take) |k| {
                    fake_picks[k] = @intCast((cursor + k) % 256);
                }
                const prev_b = ec.read_bytes;
                try ec.demand8(&r, layer, fake_picks[0..take]);
                tot_io_bytes += ec.read_bytes - prev_b;
                cursor += take;
                rem -= take;
            }
            if (cadence_ms > 0) {
                const elapsed_ns = nowNs() - st0;
                const target_ns = cadence_ms * 1_000_000;
                if (elapsed_ns < target_ns) {
                    const rem_ns = target_ns - elapsed_ns;
                    var ts = std.c.timespec{
                        .sec = @intCast(rem_ns / 1_000_000_000),
                        .nsec = @intCast(rem_ns % 1_000_000_000),
                    };
                    _ = std.c.nanosleep(&ts, null);
                }
            }
            if (s_idx % 24 == 23) {
                const cum_s = @as(f64, @floatFromInt(nowNs() - t_io0)) / 1e9;
                std.debug.print("M2_IO_ONLY_TICK step={d} cum_s={d:.2} read_mb={d:.1}\n", .{
                    s_idx, cum_s, @as(f64, @floatFromInt(tot_io_bytes)) / (1024.0 * 1024.0),
                });
            }
        }
        const tot_s = @as(f64, @floatFromInt(nowNs() - t_io0)) / 1e9;
        std.debug.print("M2_IO_ONLY_DONE steps={d} total_s={d:.2} read_mb={d:.1} avg_mbps={d:.1} misses={d}\n", .{
            steps, tot_s, @as(f64, @floatFromInt(tot_io_bytes)) / (1024.0 * 1024.0),
            (@as(f64, @floatFromInt(tot_io_bytes)) / (1024.0 * 1024.0)) / @max(0.001, tot_s), ec.misses,
        });
        return;
    }
    if (m2_mode) {
        const PcQ8M2 = extern struct { n: u32, k: u32, out_off: u32, act: u32, streams: u32, y_stride: u32 };
        const PcGdnFrontM2 = extern struct { keys: u32, values: u32, conv_bf16: u32, cur_bank: u32, x_stride: u32 };
        const PcGdnRecurM2 = extern struct { keys: u32, values: u32, gate_sig: u32, norm_mid: u32, eps: f32, cur_bank: u32, x_stride: u32 };
        const PcPleConvM2 = extern struct { wide: u32, taps: u32, dil: u32, cur_bank: u32 };

        const reject_every: usize = blk: {
            if (std.c.getenv("TF_VK_M2_REJECT_EVERY")) |ep| break :blk std.fmt.parseInt(usize, std.mem.span(ep), 10) catch 0;
            break :blk 0;
        };
        const recordFrontM2 = struct {
            fn run(
                vk_h: *anyopaque,
                ls: LayerSets,
                pos: usize,
                cur_bank: u32,
                mc_h: anytype,
                D_: u32,
                S_: u32,
                W_: u32,
                LR_: u32,
                CH_: u32,
                VW_: u32,
                VH_: u32,
                PW_S: u32,
                NQ_: u32,
                NKV_: u32,
                HD_: u32,
                RD_: u32,
                QSA_PW_: u32,
                NE_: u32,
                TK_: u32,
                conv_bf16_: bool,
                norm_mid_bf16_: bool,
                log2_theta_: f32,
                s_rt0: i32,
                s_rt1: i32,
                s_pf0: i32,
                s_pf1: i32,
                do_pf_: bool,
            ) void {
                if (ls.has_ple) {
                    const pc_pk: PcQ8M2 = .{ .n = W_, .k = @intCast(mc_h.ple_dim), .out_off = 0, .act = 0, .streams = S_, .y_stride = W_ + D_ };
                    c.tf_vk_l0_dispatch_nb(vk_h, g_p_gemv_m2, ls.s_ple_key, &pc_pk, @sizeOf(PcQ8M2), (W_ + 15) / 16, 1, 1);
                    const pc_pv: PcQ8M2 = .{ .n = D_, .k = @intCast(mc_h.ple_dim), .out_off = W_, .act = 0, .streams = S_, .y_stride = W_ + D_ };
                    c.tf_vk_l0_dispatch_nb(vk_h, g_p_gemv_m2, ls.s_ple_val, &pc_pv, @sizeOf(PcQ8M2), (D_ + 15) / 16, 1, 1);
                    c.tf_vk_l0_barrier(vk_h);
                    const pc_pg: PcPleGate = .{ .hidden = D_, .streams = S_, .eps = mc_h.eps };
                    c.tf_vk_l0_dispatch_nb(vk_h, c.VK_PIPE_PLE_GATE, ls.s_ple_gate, &pc_pg, @sizeOf(PcPleGate), S_, 1, 1);
                    c.tf_vk_l0_dispatch_nb(vk_h, c.VK_PIPE_PLE_GATE, ls.s_ple_gate_t1, &pc_pg, @sizeOf(PcPleGate), S_, 1, 1);
                    c.tf_vk_l0_barrier(vk_h);
                    const pc_pc: PcPleConvM2 = .{ .wide = W_, .taps = @intCast(mc_h.ple_conv), .dil = @intCast(mc_h.ngram), .cur_bank = cur_bank };
                    c.tf_vk_l0_dispatch(vk_h, c.VK_PIPE_PLE_CONV_M2, ls.s_ple_conv, &pc_pc, @sizeOf(PcPleConvM2), (W_ + 255) / 256, 1, 1);
                }
                const pc_an: PcWbNormM2 = .{ .hidden = D_, .streams = S_, .do_wb = 0, .round_hf = 1, .eps = mc_h.eps, .inj_stride = 128 };
                c.tf_vk_l0_dispatch(vk_h, c.VK_PIPE_HC_WB_NORM_M2, ls.s_attn_norm, &pc_an, @sizeOf(PcWbNormM2), S_, 2, 1);
                const pc_ad: PcQ8M2 = .{ .n = LR_, .k = W_, .out_off = 0, .act = 1, .streams = S_, .y_stride = LR_ };
                c.tf_vk_l0_dispatch_nb(vk_h, g_p_gemv_sn_m2, ls.s_attn_down, &pc_ad, @sizeOf(PcQ8M2), (LR_ + 3) / 4, 1, 1);
                const pc_ai: PcBf16M2 = .{ .n = S_, .k = W_, .act = 2, .streams = S_, .y_stride = 128 };
                c.tf_vk_l0_dispatch_nb(vk_h, c.VK_PIPE_BF16_GEMV_M2, ls.s_attn_inj, &pc_ai, @sizeOf(PcBf16M2), S_, 1, 1);
                c.tf_vk_l0_barrier(vk_h);
                const pc_au: PcUpMix = .{ .hidden = D_, .streams = S_, .k = LR_ };
                if (g_p_hc_up_m2 == c.VK_PIPE_HC_UP_MIX_Q4_M2) {
                    c.tf_vk_l0_dispatch(vk_h, c.VK_PIPE_HC_UP_MIX_Q4_M2, ls.s_attn_up, &pc_au, @sizeOf(PcUpMix), (D_ + 3) / 4, 1, 1);
                } else {
                    c.tf_vk_l0_dispatch_nb(vk_h, c.VK_PIPE_HC_UP_MIX, ls.s_attn_up, &pc_au, @sizeOf(PcUpMix), (D_ + 3) / 4, 1, 1);
                    c.tf_vk_l0_dispatch_nb(vk_h, c.VK_PIPE_HC_UP_MIX, ls.s_attn_up_t1, &pc_au, @sizeOf(PcUpMix), (D_ + 3) / 4, 1, 1);
                    c.tf_vk_l0_barrier(vk_h);
                }

                if (ls.is_linear) {
                    const pc_qkv: PcQ8M2 = .{ .n = CH_, .k = D_, .out_off = 0, .act = 0, .streams = S_, .y_stride = PW_S };
                    c.tf_vk_l0_dispatch_nb(vk_h, g_p_gemv_m2, ls.s_qkv, &pc_qkv, @sizeOf(PcQ8M2), (CH_ + 15) / 16, 1, 1);
                    const pc_z: PcQ8M2 = .{ .n = VW_, .k = D_, .out_off = CH_, .act = 0, .streams = S_, .y_stride = PW_S };
                    c.tf_vk_l0_dispatch_nb(vk_h, g_p_gemv_m2, ls.s_z, &pc_z, @sizeOf(PcQ8M2), (VW_ + 15) / 16, 1, 1);
                    const pc_b: PcQ8M2 = .{ .n = VH_, .k = D_, .out_off = CH_ + VW_, .act = 0, .streams = S_, .y_stride = PW_S };
                    c.tf_vk_l0_dispatch_nb(vk_h, g_p_gemv_m2, ls.s_b, &pc_b, @sizeOf(PcQ8M2), (VH_ + 15) / 16, 1, 1);
                    const pc_a: PcQ8M2 = .{ .n = VH_, .k = D_, .out_off = CH_ + VW_ + VH_, .act = 0, .streams = S_, .y_stride = PW_S };
                    c.tf_vk_l0_dispatch_nb(vk_h, g_p_gemv_m2, ls.s_a, &pc_a, @sizeOf(PcQ8M2), (VH_ + 15) / 16, 1, 1);
                    c.tf_vk_l0_barrier(vk_h);
                    const pc_gf: PcGdnFrontM2 = .{ .keys = @intCast(mc_h.key_heads), .values = VH_, .conv_bf16 = @intFromBool(conv_bf16_), .cur_bank = cur_bank, .x_stride = PW_S };
                    c.tf_vk_l0_dispatch(vk_h, c.VK_PIPE_GDN_FRONT_M2, ls.s_gdn_front, &pc_gf, @sizeOf(PcGdnFrontM2), CH_ / 128, 1, 1);
                    const pc_gr: PcGdnRecurM2 = .{ .keys = @intCast(mc_h.key_heads), .values = VH_, .gate_sig = @intFromBool(mc_h.gate == .sigmoid), .norm_mid = @intFromBool(norm_mid_bf16_), .eps = mc_h.eps, .cur_bank = cur_bank, .x_stride = PW_S };
                    c.tf_vk_l0_dispatch(vk_h, c.VK_PIPE_GDN_RECUR_M2, ls.s_gdn_recur, &pc_gr, @sizeOf(PcGdnRecurM2), VH_, 1, 1);
                    const pc_wo: PcQ8M2 = .{ .n = D_, .k = VW_, .out_off = 0, .act = 0, .streams = S_, .y_stride = D_ };
                    c.tf_vk_l0_dispatch(vk_h, g_p_gemv_m2, ls.s_wout, &pc_wo, @sizeOf(PcQ8M2), (D_ + 15) / 16, 1, 1);
                } else {
                    const pc_q: PcQ8M2 = .{ .n = NQ_ * 2 * HD_, .k = D_, .out_off = 0, .act = 0, .streams = S_, .y_stride = QSA_PW_ };
                    c.tf_vk_l0_dispatch_nb(vk_h, g_p_gemv_m2, ls.s_q, &pc_q, @sizeOf(PcQ8M2), (NQ_ * 2 * HD_ + 15) / 16, 1, 1);
                    const pc_k: PcQ8M2 = .{ .n = NKV_ * HD_, .k = D_, .out_off = NQ_ * 2 * HD_, .act = 0, .streams = S_, .y_stride = QSA_PW_ };
                    c.tf_vk_l0_dispatch_nb(vk_h, g_p_gemv_sn_m2, ls.s_k, &pc_k, @sizeOf(PcQ8M2), (NKV_ * HD_ + 3) / 4, 1, 1);
                    const pc_v: PcQ8M2 = .{ .n = NKV_ * HD_, .k = D_, .out_off = NQ_ * 2 * HD_ + NKV_ * HD_, .act = 0, .streams = S_, .y_stride = QSA_PW_ };
                    c.tf_vk_l0_dispatch_nb(vk_h, g_p_gemv_sn_m2, ls.s_v, &pc_v, @sizeOf(PcQ8M2), (NKV_ * HD_ + 3) / 4, 1, 1);
                    c.tf_vk_l0_barrier(vk_h);
                    const pc_qp0: PcQsaPrep = .{ .nq = NQ_, .nkv = NKV_, .hd = HD_, .rd = RD_, .pos = @intCast(pos), .eps = mc_h.eps, .log2base = log2_theta_ };
                    const pc_qp1: PcQsaPrep = .{ .nq = NQ_, .nkv = NKV_, .hd = HD_, .rd = RD_, .pos = @intCast(pos + 1), .eps = mc_h.eps, .log2base = log2_theta_ };
                    c.tf_vk_l0_dispatch_nb(vk_h, c.VK_PIPE_QSA_PREP, ls.s_qsa_prep, &pc_qp0, @sizeOf(PcQsaPrep), NQ_ + NKV_, 1, 1);
                    c.tf_vk_l0_dispatch_nb(vk_h, c.VK_PIPE_QSA_PREP, ls.s_qsa_prep_t1, &pc_qp1, @sizeOf(PcQsaPrep), NQ_ + NKV_, 1, 1);
                    c.tf_vk_l0_barrier(vk_h);
                    const sc = 1.0 / @sqrt(@as(f32, @floatFromInt(HD_)));
                    const pc_qa0: PcQsaAttn = .{ .nq = NQ_, .nkv = NKV_, .hd = HD_, .ntok = @intCast(pos + 1), .scale = sc };
                    const pc_qa1: PcQsaAttn = .{ .nq = NQ_, .nkv = NKV_, .hd = HD_, .ntok = @intCast(pos + 2), .scale = sc };
                    c.tf_vk_l0_dispatch_nb(vk_h, c.VK_PIPE_QSA_ATTN, ls.s_qsa_attn, &pc_qa0, @sizeOf(PcQsaAttn), NQ_, 1, 1);
                    c.tf_vk_l0_dispatch_nb(vk_h, c.VK_PIPE_QSA_ATTN, ls.s_qsa_attn_t1, &pc_qa1, @sizeOf(PcQsaAttn), NQ_, 1, 1);
                    c.tf_vk_l0_barrier(vk_h);
                    const pc_wo: PcQ8M2 = .{ .n = D_, .k = NQ_ * HD_, .out_off = 0, .act = 0, .streams = S_, .y_stride = D_ };
                    c.tf_vk_l0_dispatch(vk_h, g_p_gemv_m2, ls.s_wout, &pc_wo, @sizeOf(PcQ8M2), (D_ + 15) / 16, 1, 1);
                }

                const pc_mn: PcWbNormM2 = .{ .hidden = D_, .streams = S_, .do_wb = 1, .round_hf = 1, .eps = mc_h.eps, .inj_stride = 128 };
                c.tf_vk_l0_dispatch(vk_h, c.VK_PIPE_HC_WB_NORM_M2, ls.s_mlp_wbnorm, &pc_mn, @sizeOf(PcWbNormM2), S_, 2, 1);
                const pc_md: PcQ8M2 = .{ .n = LR_, .k = W_, .out_off = 0, .act = 1, .streams = S_, .y_stride = LR_ };
                c.tf_vk_l0_dispatch_nb(vk_h, g_p_gemv_sn_m2, ls.s_mlp_down, &pc_md, @sizeOf(PcQ8M2), (LR_ + 3) / 4, 1, 1);
                const pc_mi: PcBf16M2 = .{ .n = S_, .k = W_, .act = 2, .streams = S_, .y_stride = 128 };
                c.tf_vk_l0_dispatch_nb(vk_h, c.VK_PIPE_BF16_GEMV_M2, ls.s_mlp_inj, &pc_mi, @sizeOf(PcBf16M2), S_, 1, 1);
                c.tf_vk_l0_barrier(vk_h);
                const pc_mu: PcUpMix = .{ .hidden = D_, .streams = S_, .k = LR_ };
                if (g_p_hc_up_m2 == c.VK_PIPE_HC_UP_MIX_Q4_M2) {
                    c.tf_vk_l0_dispatch(vk_h, c.VK_PIPE_HC_UP_MIX_Q4_M2, ls.s_mlp_up, &pc_mu, @sizeOf(PcUpMix), (D_ + 3) / 4, 1, 1);
                } else {
                    c.tf_vk_l0_dispatch_nb(vk_h, c.VK_PIPE_HC_UP_MIX, ls.s_mlp_up, &pc_mu, @sizeOf(PcUpMix), (D_ + 3) / 4, 1, 1);
                    c.tf_vk_l0_dispatch_nb(vk_h, c.VK_PIPE_HC_UP_MIX, ls.s_mlp_up_t1, &pc_mu, @sizeOf(PcUpMix), (D_ + 3) / 4, 1, 1);
                    c.tf_vk_l0_barrier(vk_h);
                }
                const pc_rl_m2: PcRouterLogitsM2 = .{ .k = D_, .experts = NE_, .out_stride = 320 };
                const r_wg: u32 = (NE_ + 2) / 2;
                c.tf_vk_l0_dispatch_nb(vk_h, c.VK_PIPE_ROUTER_LOGITS_M2, ls.s_router_logits, &pc_rl_m2, @sizeOf(PcRouterLogitsM2), r_wg, 1, 1);
                const pf_this = do_pf_ and ls.s_pf_router_logits >= 0;
                if (pf_this) {
                    c.tf_vk_l0_dispatch_nb(vk_h, c.VK_PIPE_ROUTER_LOGITS_M2, ls.s_pf_router_logits, &pc_rl_m2, @sizeOf(PcRouterLogitsM2), r_wg, 1, 1);
                }
                c.tf_vk_l0_barrier(vk_h);
                const pc_tk: PcRouteTopk = .{ .experts = NE_, .topk = TK_ };
                c.tf_vk_l0_dispatch_nb(vk_h, c.VK_PIPE_ROUTE_TOPK, s_rt0, &pc_tk, @sizeOf(PcRouteTopk), 1, 1, 1);
                c.tf_vk_l0_dispatch_nb(vk_h, c.VK_PIPE_ROUTE_TOPK, s_rt1, &pc_tk, @sizeOf(PcRouteTopk), 1, 1, 1);
                if (pf_this) {
                    c.tf_vk_l0_dispatch_nb(vk_h, c.VK_PIPE_ROUTE_TOPK, s_pf0, &pc_tk, @sizeOf(PcRouteTopk), 1, 1, 1);
                    c.tf_vk_l0_dispatch_nb(vk_h, c.VK_PIPE_ROUTE_TOPK, s_pf1, &pc_tk, @sizeOf(PcRouteTopk), 1, 1, 1);
                }
            }
        }.run;

        const PcMtpPreNorm = extern struct { hidden: u32, wide: u32, eps: f32 };
        const PcMtpAddFe = extern struct { hidden: u32 };
        var cur_bank: u32 = 0;
        var pos: usize = 0;
        var pairs: usize = 0;
        var accepted: usize = 0;
        var rejected: usize = 0;
        var tot_uniq: u64 = 0;
        var tot_shared: u64 = 0;
        var m2_gpu_ns: u64 = 0;
        var m2_rec_ns: u64 = 0;
        var m2_pf_ns: u64 = 0;
        var m2_wait_ns: u64 = 0;
        var m2_ts_gus: f64 = 0;
        var m2_ts_down: f64 = 0;
        var m2_ts_cbwb: f64 = 0;
        var m2_ts_front_gdn: f64 = 0;
        var m2_ts_front_qsa: f64 = 0;
        var m2_ts_final: f64 = 0;
        var m2_io_ns: u64 = 0;
        var t_half_ns: u64 = 0;
        var pos_half: usize = 0;
        var m2_mtp_gpu_ns: u64 = 0;
        var m2_mtp_io_ns: u64 = 0;
        var mtp_pos: usize = 0;
        var has_draft: bool = false;
        var cur_draft: u32 = 0;
        var cur_draft2: u32 = 0;
        var acc2_ok: usize = 0;
        var acc2_tot: usize = 0;
        const probe_mtp2: bool = blk: {
            if (std.c.getenv("TF_VK_PROBE_MTP2")) |ep| break :blk std.mem.span(ep).len > 0 and std.mem.span(ep)[0] == '1';
            break :blk false;
        };
        const t_m2_0 = nowNs();
        var emb_row1: [4096]u8 = undefined;
        var ple_ids1: [16]usize = undefined;
        const picks_u32 = b_picks.asU32();
        const picks1_u32 = picks_u32[PICKS_STRIDE_B / 4 ..];
        const pf_picks_u32 = b_pf_picks.asU32();
        const pf_picks1_u32 = pf_picks_u32[PICKS_STRIDE_B / 4 ..];
        var saved_pf0: [8]u32 = undefined;
        var saved_pf1: [8]u32 = undefined;
        const am_out0 = b_am_out.asU32();
        const am_out1 = am_out0[256 / 4 ..];
        const logits_all = b_logits.asU16();

        const runMtp = struct {
            fn call(
                vk_h: *anyopaque,
                r_h: *reader_mod.Reader,
                ec_h: *ExpertCache,
                ms: MtpSets,
                stream_idx: u32,
                next_tok: u32,
                mpos: usize,
                do_draft: bool,
                D_: u32,
                S_: u32,
                W_: u32,
                LR_: u32,
                NQ_: u32,
                NKV_: u32,
                HD_: u32,
                RD_: u32,
                MI_: u32,
                NE_: u32,
                TK_: u32,
                VOCAB_: u32,
                eps_: f32,
                log2_theta_: f32,
                s_rt0: i32,
                s_mg0: i32,
                s_md0: i32,
                s_cb0: i32,
                s_am1: i32,
                s_am2: i32,
                picks0: []u32,
                am0: []u32,
                gpu_ns: *u64,
                io_ns: *u64,
            ) !u32 {
                const raw_e = try tensor_bytes.slice(r_h, "model.language_model.embed_tokens.weight", @as(usize, next_tok) * D_ * 2, D_ * 2, ms.b_emb.ptr[0 .. D_ * 2]);
                if (raw_e.ptr != ms.b_emb.ptr) @memcpy(ms.b_emb.ptr[0 .. D_ * 2], raw_e);

                const tg0 = nowNs();
                if (c.tf_vk_l0_begin(vk_h) != 0) return error.VkBeginFailed;
                const pc_pn: PcMtpPreNorm = .{ .hidden = D_, .wide = W_, .eps = eps_ };
                const pre_s = if (stream_idx == 0) ms.s_pre_norm0 else if (stream_idx == 1) ms.s_pre_norm1 else ms.s_pre_norm_self;
                c.tf_vk_l0_dispatch(vk_h, c.VK_PIPE_MTP_PRE_NORM, pre_s, &pc_pn, @sizeOf(PcMtpPreNorm), 2, 1, 1);
                const pc_fc: PcQ8 = .{ .n = D_, .k = D_, .out_off = 0, .act = 0, .streams = S_ };
                c.tf_vk_l0_dispatch_nb(vk_h, g_p_gemv_sn, ms.s_fc_emb, &pc_fc, @sizeOf(PcQ8), (D_ + 3) / 4, 1, 1);
                for (0..4) |si| {
                    c.tf_vk_l0_dispatch_nb(vk_h, g_p_gemv_sn, ms.s_fc_hid[si], &pc_fc, @sizeOf(PcQ8), (D_ + 3) / 4, 1, 1);
                }
                c.tf_vk_l0_barrier(vk_h);
                const pc_af: PcMtpAddFe = .{ .hidden = D_ };
                c.tf_vk_l0_dispatch(vk_h, c.VK_PIPE_MTP_ADD_FE, ms.s_add_fe, &pc_af, @sizeOf(PcMtpAddFe), D_ / 128, S_, 1);

                const pc_an: PcWbNorm = .{ .hidden = D_, .streams = S_, .do_wb = 0, .round_hf = 1, .eps = eps_ };
                c.tf_vk_l0_dispatch(vk_h, c.VK_PIPE_HC_WB_NORM, ms.s_attn_norm, &pc_an, @sizeOf(PcWbNorm), 1, 1, 1);
                const pc_ad: PcQ8 = .{ .n = LR_, .k = W_, .out_off = 0, .act = 1, .streams = S_ };
                c.tf_vk_l0_dispatch_nb(vk_h, g_p_gemv_sn, ms.s_attn_down, &pc_ad, @sizeOf(PcQ8), (LR_ + 3) / 4, 1, 1);
                const pc_ai: PcBf16 = .{ .n = S_, .k = W_, .act = 2, .streams = S_ };
                c.tf_vk_l0_dispatch_nb(vk_h, c.VK_PIPE_BF16_GEMV, ms.s_attn_inj, &pc_ai, @sizeOf(PcBf16), S_, 1, 1);
                c.tf_vk_l0_barrier(vk_h);
                const pc_au: PcUpMix = .{ .hidden = D_, .streams = S_, .k = LR_ };
                c.tf_vk_l0_dispatch(vk_h, g_p_hc_up, ms.s_attn_up, &pc_au, @sizeOf(PcUpMix), (D_ + 3) / 4, 1, 1);

                if (do_draft) {
                    const pc_q: PcQ8 = .{ .n = NQ_ * 2 * HD_, .k = D_, .out_off = 0, .act = 0, .streams = S_ };
                    c.tf_vk_l0_dispatch_nb(vk_h, g_p_gemv, ms.s_q, &pc_q, @sizeOf(PcQ8), (NQ_ * 2 * HD_ + 15) / 16, 1, 1);
                }
                const pc_k: PcQ8 = .{ .n = NKV_ * HD_, .k = D_, .out_off = NQ_ * 2 * HD_, .act = 0, .streams = S_ };
                c.tf_vk_l0_dispatch_nb(vk_h, g_p_gemv_sn, ms.s_k, &pc_k, @sizeOf(PcQ8), (NKV_ * HD_ + 3) / 4, 1, 1);
                const pc_v: PcQ8 = .{ .n = NKV_ * HD_, .k = D_, .out_off = NQ_ * 2 * HD_ + NKV_ * HD_, .act = 0, .streams = S_ };
                c.tf_vk_l0_dispatch_nb(vk_h, g_p_gemv_sn, ms.s_v, &pc_v, @sizeOf(PcQ8), (NKV_ * HD_ + 3) / 4, 1, 1);
                c.tf_vk_l0_barrier(vk_h);
                const pc_qp: PcQsaPrep = .{ .nq = NQ_, .nkv = NKV_, .hd = HD_, .rd = RD_, .pos = @intCast(mpos), .eps = eps_, .log2base = log2_theta_ };
                c.tf_vk_l0_dispatch(vk_h, c.VK_PIPE_QSA_PREP, ms.s_qsa_prep, &pc_qp, @sizeOf(PcQsaPrep), NQ_ + NKV_, 1, 1);

                if (!do_draft) {
                    if (c.tf_vk_l0_submit_wait(vk_h) != 0) return error.VkSubmitFailed;
                    gpu_ns.* += nowNs() - tg0;
                    return 0;
                }

                const pc_qa: PcQsaAttn = .{ .nq = NQ_, .nkv = NKV_, .hd = HD_, .ntok = @intCast(mpos + 1), .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(HD_))) };
                c.tf_vk_l0_dispatch(vk_h, c.VK_PIPE_QSA_ATTN, ms.s_qsa_attn, &pc_qa, @sizeOf(PcQsaAttn), NQ_, 1, 1);
                const pc_wo: PcQ8 = .{ .n = D_, .k = NQ_ * HD_, .out_off = 0, .act = 0, .streams = S_ };
                c.tf_vk_l0_dispatch(vk_h, g_p_gemv_sn, ms.s_wout, &pc_wo, @sizeOf(PcQ8), (D_ + 3) / 4, 1, 1);

                const pc_mn: PcWbNorm = .{ .hidden = D_, .streams = S_, .do_wb = 1, .round_hf = 1, .eps = eps_ };
                c.tf_vk_l0_dispatch(vk_h, c.VK_PIPE_HC_WB_NORM, ms.s_mlp_wbnorm, &pc_mn, @sizeOf(PcWbNorm), 1, 1, 1);
                const pc_md: PcQ8 = .{ .n = LR_, .k = W_, .out_off = 0, .act = 1, .streams = S_ };
                c.tf_vk_l0_dispatch_nb(vk_h, g_p_gemv_sn, ms.s_mlp_down, &pc_md, @sizeOf(PcQ8), (LR_ + 3) / 4, 1, 1);
                const pc_mi: PcBf16 = .{ .n = S_, .k = W_, .act = 2, .streams = S_ };
                c.tf_vk_l0_dispatch_nb(vk_h, c.VK_PIPE_BF16_GEMV, ms.s_mlp_inj, &pc_mi, @sizeOf(PcBf16), S_, 1, 1);
                c.tf_vk_l0_barrier(vk_h);
                const pc_mu: PcUpMix = .{ .hidden = D_, .streams = S_, .k = LR_ };
                c.tf_vk_l0_dispatch(vk_h, g_p_hc_up, ms.s_mlp_up, &pc_mu, @sizeOf(PcUpMix), (D_ + 3) / 4, 1, 1);

                const pc_rl: PcRouterLogits = .{ .k = D_, .experts = NE_ };
                c.tf_vk_l0_dispatch(vk_h, c.VK_PIPE_ROUTER_LOGITS, ms.s_router_logits, &pc_rl, @sizeOf(PcRouterLogits), (NE_ + 2) / 2, 1, 1);
                const pc_tk: PcRouteTopk = .{ .experts = NE_, .topk = TK_ };
                c.tf_vk_l0_dispatch(vk_h, c.VK_PIPE_ROUTE_TOPK, s_rt0, &pc_tk, @sizeOf(PcRouteTopk), 1, 1, 1);
                if (c.tf_vk_l0_submit_wait(vk_h) != 0) return error.VkSubmitFailed;
                const tg1 = nowNs();
                gpu_ns.* += tg1 - tg0;

                // Demand MTP head experts (layer 40 = mtp_experts_nvfp4.safetensors)
                try ec_h.demand8(r_h, 40, picks0[0..TK_]);
                const tio1 = nowNs();
                io_ns.* += tio1 - tg1;

                if (c.tf_vk_l0_begin(vk_h) != 0) return error.VkBeginFailed;
                const pc_gus: PcMoeGus = .{ .slots = TK_, .n = MI_, .k = D_, .w_stride = ec_h.w_stride, .s_stride = ec_h.s_stride, .up_w_off = ec_h.gate_w, .up_s_off = ec_h.gate_s, .half_slots = ec_h.half_slots };
                c.tf_vk_l0_dispatch_nb(vk_h, c.VK_PIPE_MOE_GATE_UP_SILU, s_mg0, &pc_gus, @sizeOf(PcMoeGus), (MI_ + 1) / 2, TK_, 1);
                const pc_sg: PcShGua = .{ .n = MI_, .k = D_ };
                c.tf_vk_l0_dispatch_nb(vk_h, g_p_sh_gua, ms.s_sh_gua, &pc_sg, @sizeOf(PcShGua), (MI_ + 7) / 8, 1, 1);
                c.tf_vk_l0_barrier(vk_h);
                const pc_md2: PcMoe = .{ .slots = TK_, .n = D_, .k = MI_, .repeat = 1, .w_stride = ec_h.w_stride, .s_stride = ec_h.s_stride, .w_off = ec_h.gate_w + ec_h.up_w, .s_off = ec_h.gate_s + ec_h.up_s, .half_slots = ec_h.half_slots };
                c.tf_vk_l0_dispatch_nb(vk_h, c.VK_PIPE_MOE_NVFP4, s_md0, &pc_md2, @sizeOf(PcMoe), (D_ + 3) / 4, TK_, 1);
                const pc_sd: PcQ8 = .{ .n = D_, .k = MI_, .out_off = 0, .act = 0, .streams = S_ };
                c.tf_vk_l0_dispatch_nb(vk_h, g_p_gemv_sn, ms.s_sh_down, &pc_sd, @sizeOf(PcQ8), (D_ + 3) / 4, 1, 1);
                c.tf_vk_l0_barrier(vk_h);
                const pc_cb: PcComb = .{ .hidden = D_, .topk = TK_ };
                c.tf_vk_l0_dispatch(vk_h, c.VK_PIPE_MOE_COMBINE, s_cb0, &pc_cb, @sizeOf(PcComb), D_ / 128, 1, 1);
                const pc_wb: PcWb = .{ .hidden = D_, .streams = S_, .round_hf = 1 };
                c.tf_vk_l0_dispatch(vk_h, c.VK_PIPE_WRITEBACK, ms.s_wb, &pc_wb, @sizeOf(PcWb), D_ / 128, S_, 1);

                const pc_fn: PcWbNorm = .{ .hidden = D_, .streams = S_, .do_wb = 0, .round_hf = 1, .eps = eps_ };
                c.tf_vk_l0_dispatch(vk_h, c.VK_PIPE_HC_WB_NORM, ms.s_final_norm, &pc_fn, @sizeOf(PcWbNorm), 1, 1, 1);
                const pc_fd: PcQ8 = .{ .n = LR_, .k = W_, .out_off = 0, .act = 1, .streams = S_ };
                c.tf_vk_l0_dispatch(vk_h, g_p_gemv_sn, ms.s_final_down, &pc_fd, @sizeOf(PcQ8), (LR_ + 3) / 4, 1, 1);
                const pc_fu: PcUpMix = .{ .hidden = D_, .streams = S_, .k = LR_ };
                c.tf_vk_l0_dispatch(vk_h, g_p_hc_up, ms.s_final_up, &pc_fu, @sizeOf(PcUpMix), (D_ + 3) / 4, 1, 1);
                const pc_lm: PcQ8 = .{ .n = VOCAB_, .k = D_, .out_off = 0, .act = 0, .streams = S_ };
                c.tf_vk_l0_dispatch(vk_h, g_p_lm, ms.s_lm_head, &pc_lm, @sizeOf(PcQ8), (VOCAB_ + 15) / 16, 1, 1);
                const pc_am: PcArgmax = .{ .vocab = VOCAB_ };
                c.tf_vk_l0_dispatch(vk_h, c.VK_PIPE_ARGMAX_P1, s_am1, &pc_am, @sizeOf(PcArgmax), 256, 1, 1);
                c.tf_vk_l0_dispatch(vk_h, c.VK_PIPE_ARGMAX_P2, s_am2, &pc_am, 0, 1, 1, 1);
                if (c.tf_vk_l0_submit_wait(vk_h) != 0) return error.VkSubmitFailed;
                gpu_ns.* += nowNs() - tio1;
                if (am0[1] != 0) return error.NonfiniteLogit;
                return am0[0];
            }
        }.call;

        while (pos < steps) {
            pairs += 1;
            const tok0 = if (pos < teacher_len) teacher_ids[pos] else tok;
            const want_reject = (reject_every > 0 and (pairs % reject_every == 0));
            const tok1_draft: u32 = if (mtp_mode)
                (if (has_draft) cur_draft else tok0)
            else blk: {
                const tok1_true: u32 = if (pos + 1 < teacher_len) teacher_ids[pos + 1] else tok0;
                break :blk if (want_reject) (tok1_true + 1) % VOCAB else tok1_true;
            };

            // 1. Embed tok0 and tok1_draft
            const raw0 = try tensor_bytes.slice(&r, "model.language_model.embed_tokens.weight", @as(usize, tok0) * D * 2, D * 2, emb_row[0 .. D * 2]);
            const raw1 = try tensor_bytes.slice(&r, "model.language_model.embed_tokens.weight", @as(usize, tok1_draft) * D * 2, D * 2, emb_row1[0 .. D * 2]);
            for (0..S) |s_idx| {
                @memcpy(b_h.ptr[s_idx * D * 2 ..][0 .. D * 2], raw0);
                @memcpy(b_h.ptr[W * 2 + s_idx * D * 2 ..][0 .. D * 2], raw1);
            }
            var saved_ple_tail = ple_tail_toks;
            if (mc.ple[1]) {
                const tio_p = nowNs();
                try ple_policy.step(&ple_tail_toks, tok0, &ple_ids);
                saved_ple_tail = ple_tail_toks;
                try ple_policy.step(&ple_tail_toks, tok1_draft, &ple_ids1);
                const head_w = mc.ple_dim / ple_ids.len;
                const ple_dst0 = b_ple_emb.asU16()[0..mc.ple_dim];
                const ple_dst1 = b_ple_emb.asU16()[mc.ple_dim .. 2 * mc.ple_dim];
                for (ple_ids, 0..) |pid, j| {
                    try lookupPleRow(&r, "model.language_model.layers.1.ple.ple_embedding.ngram_embedding", pid, ple_dst0[j * head_w ..][0..head_w], ple_info);
                }
                for (ple_ids1, 0..) |pid, j| {
                    try lookupPleRow(&r, "model.language_model.layers.1.ple.ple_embedding.ngram_embedding", pid, ple_dst1[j * head_w ..][0..head_w], ple_info);
                }
                m2_io_ns += nowNs() - tio_p;
            }

            // 2. Layer 0 front (M=2)
            {
                const tg0 = nowNs();
                if (c.tf_vk_l0_begin(vk) != 0) return error.VkBeginFailed;
                recordFrontM2(vk, layers[0], pos, cur_bank, mc, D, S, W, LR, CH, VW, VH, PW_STRIDE, NQ, NKV, HD, RD, QSA_PW, NE, TK, conv_bf16, norm_mid_bf16, log2_theta, s_route_topk, s_route_topk_t1, s_pf_topk, s_pf_topk_t1, pf_max > 0);
                if (c.tf_vk_l0_submit_wait(vk) != 0) return error.VkSubmitFailed;
                m2_gpu_ns += nowNs() - tg0;
            }

            // 3. Layers 0..39: demand union experts + MoE(t0, t1) + Front(L+1)
            for (0..mc.layers) |L| {
                const ls = layers[L];
                const do_pf_l = (pf_max > 0 and L + 1 < mc.layers);
                if (do_pf_l) {
                    @memcpy(&saved_pf0, pf_picks_u32[0..TK]);
                    @memcpy(&saved_pf1, pf_picks1_u32[0..TK]);
                }
                const tio0 = nowNs();
                const ures = ec.prepUnionM2(L, picks_u32[0..TK], picks1_u32[0..TK]);
                tot_uniq += ures.uniq;
                tot_shared += ures.shared;
                if (ures.n_jobs > 0) try ec.runJobs(&r, ures.n_jobs);
                const tio1 = nowNs();
                m2_io_ns += tio1 - tio0;

                const tg_b = nowNs();
                if (c.tf_vk_l0_begin(vk) != 0) return error.VkBeginFailed;
                if (do_prof) {
                    c.tf_vk_l0_ts_reset(vk, 5);
                    c.tf_vk_l0_ts(vk, 0);
                }
                const pc_gus_m2: PcMoeGusM2 = .{ .n_uniq = @intCast(ures.uniq), .topk = TK, .n = MI, .k = D, .w_stride = ec.w_stride, .s_stride = ec.s_stride, .up_w_off = ec.gate_w, .up_s_off = ec.gate_s, .half_slots = ec.half_slots };
                c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_MOE_GATE_UP_SILU_M2, s_moe_gus_m2, &pc_gus_m2, @sizeOf(PcMoeGusM2), (MI + 7) / 8, @intCast(ures.uniq), 1);
                const pc_sg: PcShGua = .{ .n = MI, .k = D };
                if (q4_mode) {
                    c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_SHARED_GUA_Q4_M2, ls.s_sh_gua, &pc_sg, @sizeOf(PcShGua), (MI + 7) / 8, 1, 1);
                } else {
                    c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_SHARED_GUA, ls.s_sh_gua, &pc_sg, @sizeOf(PcShGua), (MI + 7) / 8, 1, 1);
                    c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_SHARED_GUA, ls.s_sh_gua_t1, &pc_sg, @sizeOf(PcShGua), (MI + 7) / 8, 1, 1);
                }
                c.tf_vk_l0_barrier(vk);
                if (do_prof) c.tf_vk_l0_ts(vk, 1);
                const pc_md_m2: PcMoeM2 = .{ .n_uniq = @intCast(ures.uniq), .topk = TK, .n = D, .k = MI, .w_stride = ec.w_stride, .s_stride = ec.s_stride, .w_off = ec.gate_w + ec.up_w, .s_off = ec.gate_s + ec.up_s, .half_slots = ec.half_slots };
                c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_MOE_NVFP4_M2, s_moe_down_m2, &pc_md_m2, @sizeOf(PcMoeM2), (D + 15) / 16, @intCast(ures.uniq), 1);
                const pc_sd: PcQ8M2 = .{ .n = D, .k = MI, .out_off = 0, .act = 0, .streams = S, .y_stride = D };
                c.tf_vk_l0_dispatch_nb(vk, g_p_gemv_m2, ls.s_sh_down, &pc_sd, @sizeOf(PcQ8M2), (D + 15) / 16, 1, 1);
                c.tf_vk_l0_barrier(vk);
                if (do_prof) c.tf_vk_l0_ts(vk, 2);
                const pc_cb_m2: PcCombM2 = .{ .hidden = D, .topk = TK, .wt_stride = 64 };
                c.tf_vk_l0_dispatch(vk, c.VK_PIPE_MOE_COMBINE_M2, s_combine_m2, &pc_cb_m2, @sizeOf(PcCombM2), D / 128, 2, 1);
                const pc_wb_m2: PcWbM2 = .{ .hidden = D, .streams = S, .round_hf = 1, .inj_stride = 128 };
                c.tf_vk_l0_dispatch(vk, c.VK_PIPE_WRITEBACK_M2, s_wb_m2, &pc_wb_m2, @sizeOf(PcWbM2), D / 128, S, 2);
                if (do_prof) c.tf_vk_l0_ts(vk, 3);

                if (L + 1 < mc.layers) {
                    recordFrontM2(vk, layers[L + 1], pos, cur_bank, mc, D, S, W, LR, CH, VW, VH, PW_STRIDE, NQ, NKV, HD, RD, QSA_PW, NE, TK, conv_bf16, norm_mid_bf16, log2_theta, s_route_topk, s_route_topk_t1, s_pf_topk, s_pf_topk_t1, pf_max > 0);
                } else {
                    const pc_fn: PcWbNormM2 = .{ .hidden = D, .streams = S, .do_wb = 0, .round_hf = 1, .eps = mc.eps, .inj_stride = 128 };
                    c.tf_vk_l0_dispatch(vk, c.VK_PIPE_HC_WB_NORM_M2, s_final_norm, &pc_fn, @sizeOf(PcWbNormM2), S, 2, 1);
                    const pc_fd: PcQ8M2 = .{ .n = LR, .k = W, .out_off = 0, .act = 1, .streams = S, .y_stride = LR };
                    c.tf_vk_l0_dispatch(vk, g_p_gemv_m2, s_final_down, &pc_fd, @sizeOf(PcQ8M2), (LR + 15) / 16, 1, 1);
                    const pc_fu: PcUpMix = .{ .hidden = D, .streams = S, .k = LR };
                    if (g_p_hc_up_m2 == c.VK_PIPE_HC_UP_MIX_Q4_M2) {
                        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_HC_UP_MIX_Q4_M2, s_final_up, &pc_fu, @sizeOf(PcUpMix), (D + 3) / 4, 1, 1);
                    } else {
                        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_HC_UP_MIX, s_final_up, &pc_fu, @sizeOf(PcUpMix), (D + 3) / 4, 1, 1);
                        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_HC_UP_MIX, s_final_up_t1, &pc_fu, @sizeOf(PcUpMix), (D + 3) / 4, 1, 1);
                        c.tf_vk_l0_barrier(vk);
                    }
                    const pc_lm: PcQ8M2 = .{ .n = VOCAB, .k = D, .out_off = 0, .act = 0, .streams = S, .y_stride = VOCAB };
                    c.tf_vk_l0_dispatch(vk, g_p_lm_m2, s_lm_head, &pc_lm, @sizeOf(PcQ8M2), (VOCAB + 15) / 16, 1, 1);
                    const pc_am: PcArgmax = .{ .vocab = VOCAB };
                    c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_ARGMAX_P1, s_argmax_p1, &pc_am, @sizeOf(PcArgmax), 256, 1, 1);
                    c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_ARGMAX_P1, s_argmax_p1_t1, &pc_am, @sizeOf(PcArgmax), 256, 1, 1);
                    c.tf_vk_l0_barrier(vk);
                    c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_ARGMAX_P2, s_argmax_p2, &pc_am, 0, 1, 1, 1);
                    c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_ARGMAX_P2, s_argmax_p2_t1, &pc_am, 0, 1, 1, 1);
                }
                if (do_prof) c.tf_vk_l0_ts(vk, 4);
                const tg_sub = nowNs();
                m2_rec_ns += tg_sub - tg_b;
                if (do_pf_l) {
                    if (c.tf_vk_l0_submit_async(vk) != 0) return error.VkSubmitFailed;
                    const tg_pf0 = nowNs();
                    ec.prefetchNextM2(&r, L + 1, saved_pf0[0..TK], saved_pf1[0..TK], pf_max);
                    const tg_pf1 = nowNs();
                    m2_pf_ns += tg_pf1 - tg_pf0;
                    if (c.tf_vk_l0_wait(vk) != 0) return error.VkSubmitFailed;
                    m2_wait_ns += nowNs() - tg_pf1;
                } else {
                    if (c.tf_vk_l0_submit_wait(vk) != 0) return error.VkSubmitFailed;
                    m2_wait_ns += nowNs() - tg_sub;
                }
                m2_gpu_ns += nowNs() - tg_b;
                if (do_prof) {
                    var tms: [5]f64 = @splat(0);
                    if (c.tf_vk_l0_ts_read(vk, 5, &tms) == 0) {
                        m2_ts_gus += tms[1] - tms[0];
                        m2_ts_down += tms[2] - tms[1];
                        m2_ts_cbwb += tms[3] - tms[2];
                        const d34 = tms[4] - tms[3];
                        if (L + 1 < mc.layers) {
                            if (!layers[L + 1].is_linear) m2_ts_front_qsa += d34 else m2_ts_front_gdn += d34;
                        } else {
                            m2_ts_final += d34;
                        }
                    }
                }
            }

            const id0 = am_out0[0];
            const id1 = am_out1[0];
            if (am_out0[1] != 0 or am_out1[1] != 0) return error.NonfiniteLogit;
            if (do_sha_m2) sha.update(std.mem.sliceAsBytes(logits_all[0..VOCAB]));
            picked[pos] = id0;
            pos += 1;

            const is_accept = (!mtp_mode or has_draft) and (pos < steps) and (if (pos < teacher_len) (tok1_draft == teacher_ids[pos]) else (tok1_draft == id0));
            if (is_accept) {
                cur_bank ^= 1;
                if (do_sha_m2) sha.update(std.mem.sliceAsBytes(logits_all[VOCAB .. 2 * VOCAB]));
                picked[pos] = id1;
                pos += 1;
                tok = id1;
                accepted += 1;
                if (probe_mtp2 and has_draft) {
                    acc2_tot += 1;
                    if (cur_draft2 == id1) acc2_ok += 1;
                }
                if (mtp_mode and pos < steps) {
                    const ms = mtp_sets.?;
                    const next0 = if (pos - 1 < teacher_len) teacher_ids[pos - 1] else id0;
                    const next1 = if (pos < teacher_len) teacher_ids[pos] else id1;
                    _ = try runMtp(vk, &r, &ec, ms, 0, next0, mtp_pos, false, D, S, W, LR, NQ, NKV, HD, RD, MI, NE, TK, VOCAB, mc.eps, log2_theta, s_route_topk, s_moe_gus, s_moe_down, s_combine, s_argmax_p1, s_argmax_p2, picks_u32, am_out0, &m2_mtp_gpu_ns, &m2_mtp_io_ns);
                    mtp_pos += 1;
                    cur_draft = try runMtp(vk, &r, &ec, ms, 1, next1, mtp_pos, true, D, S, W, LR, NQ, NKV, HD, RD, MI, NE, TK, VOCAB, mc.eps, log2_theta, s_route_topk, s_moe_gus, s_moe_down, s_combine, s_argmax_p1, s_argmax_p2, picks_u32, am_out0, &m2_mtp_gpu_ns, &m2_mtp_io_ns);
                    mtp_pos += 1;
                    if (probe_mtp2) {
                        cur_draft2 = try runMtp(vk, &r, &ec, ms, 2, cur_draft, mtp_pos, true, D, S, W, LR, NQ, NKV, HD, RD, MI, NE, TK, VOCAB, mc.eps, log2_theta, s_route_topk, s_moe_gus, s_moe_down, s_combine, s_argmax_p1, s_argmax_p2, picks_u32, am_out0, &m2_mtp_gpu_ns, &m2_mtp_io_ns);
                    }
                    has_draft = true;
                }
            } else {
                ple_tail_toks = saved_ple_tail;
                tok = id0;
                if (!mtp_mode or has_draft) rejected += 1;
                if (mtp_mode and pos < steps) {
                    const ms = mtp_sets.?;
                    const next0 = if (pos < teacher_len) teacher_ids[pos] else id0;
                    cur_draft = try runMtp(vk, &r, &ec, ms, 0, next0, mtp_pos, true, D, S, W, LR, NQ, NKV, HD, RD, MI, NE, TK, VOCAB, mc.eps, log2_theta, s_route_topk, s_moe_gus, s_moe_down, s_combine, s_argmax_p1, s_argmax_p2, picks_u32, am_out0, &m2_mtp_gpu_ns, &m2_mtp_io_ns);
                    mtp_pos += 1;
                    if (probe_mtp2) {
                        cur_draft2 = try runMtp(vk, &r, &ec, ms, 2, cur_draft, mtp_pos, true, D, S, W, LR, NQ, NKV, HD, RD, MI, NE, TK, VOCAB, mc.eps, log2_theta, s_route_topk, s_moe_gus, s_moe_down, s_combine, s_argmax_p1, s_argmax_p2, picks_u32, am_out0, &m2_mtp_gpu_ns, &m2_mtp_io_ns);
                    }
                    has_draft = true;
                }
            }
            if (t_half_ns == 0 and pos >= steps / 2) {
                t_half_ns = nowNs();
                pos_half = pos;
            }
        }
        var digest: [32]u8 = undefined;
        sha.final(&digest);
        const t_end_ns = nowNs();
        const tot_s = @as(f64, @floatFromInt(t_end_ns - t_m2_0)) / 1e9;
        const steady_s = if (t_half_ns > 0 and t_end_ns > t_half_ns) @as(f64, @floatFromInt(t_end_ns - t_half_ns)) / 1e9 else tot_s;
        const steady_toks = if (t_half_ns > 0 and pos > pos_half) pos - pos_half else steps;
        const lp: f64 = @floatFromInt(pairs * mc.layers);
        const drafts = accepted + rejected;
        std.debug.print("M2_BATCH2_SUMMARY steps={d} pairs={d} accepted={d}/{d} ({d:.1}%) total_s={d:.2} avg_tps={d:.2} steady_tps={d:.2} pair_ms={d:.1} (gpu={d:.1} [rec={d:.1} pf={d:.1} wait={d:.1}] io={d:.1} mtp_gpu={d:.1} mtp_io={d:.1}) uniq_exp={d:.2}/layer shared_exp={d:.2}/layer hit={d:.1}% pf={d} logits_sha={x}\n", .{
            steps, pairs, accepted, drafts,
            100.0 * @as(f64, @floatFromInt(accepted)) / @as(f64, @floatFromInt(@max(@as(usize, 1), drafts))),
            tot_s, @as(f64, @floatFromInt(steps)) / tot_s,
            @as(f64, @floatFromInt(steady_toks)) / steady_s,
            (tot_s * 1000.0) / @as(f64, @floatFromInt(pairs)),
            (@as(f64, @floatFromInt(m2_gpu_ns)) / 1e6) / @as(f64, @floatFromInt(pairs)),
            (@as(f64, @floatFromInt(m2_rec_ns)) / 1e6) / @as(f64, @floatFromInt(pairs)),
            (@as(f64, @floatFromInt(m2_pf_ns)) / 1e6) / @as(f64, @floatFromInt(pairs)),
            (@as(f64, @floatFromInt(m2_wait_ns)) / 1e6) / @as(f64, @floatFromInt(pairs)),
            (@as(f64, @floatFromInt(m2_io_ns)) / 1e6) / @as(f64, @floatFromInt(pairs)),
            (@as(f64, @floatFromInt(m2_mtp_gpu_ns)) / 1e6) / @as(f64, @floatFromInt(pairs)),
            (@as(f64, @floatFromInt(m2_mtp_io_ns)) / 1e6) / @as(f64, @floatFromInt(pairs)),
            @as(f64, @floatFromInt(tot_uniq)) / lp,
            @as(f64, @floatFromInt(tot_shared)) / lp,
            100.0 * @as(f64, @floatFromInt(ec.hits)) / @as(f64, @floatFromInt(@max(@as(u64, 1), ec.hits + ec.misses))),
            ec.pf_sub,
            digest[0..8],
        });
        if (do_prof) {
            const fp: f64 = @floatFromInt(pairs);
            std.debug.print("M2_GPU_PROF gus={d:.1} down={d:.1} cbwb={d:.1} front_gdn={d:.1} front_qsa={d:.1} final_lm={d:.1} sum={d:.1} ms/pair\n", .{
                m2_ts_gus / fp, m2_ts_down / fp, m2_ts_cbwb / fp, m2_ts_front_gdn / fp, m2_ts_front_qsa / fp, m2_ts_final / fp,
                (m2_ts_gus + m2_ts_down + m2_ts_cbwb + m2_ts_front_gdn + m2_ts_front_qsa + m2_ts_final) / fp,
            });
        }
        if (probe_mtp2) {
            std.debug.print("MTP2_PROBE acc2_given_acc1={d}/{d} ({d:.1}%)\n", .{ acc2_ok, acc2_tot, 100.0 * @as(f64, @floatFromInt(acc2_ok)) / @as(f64, @floatFromInt(@max(@as(usize, 1), acc2_tot))) });
        }
        std.debug.print("M2_IDS=[", .{});
        for (picked, 0..) |id, i| std.debug.print("{s}{d}", .{ if (i == 0) "" else ",", id });
        std.debug.print("]\n", .{});
        return;
    }
    if (do_sigtest) {
        c.tf_vk_install_sigusr1_noop();
    }
    var thermal_st: c_int = 0;
    for (0..steps) |step| {
        if (step % 24 == 0) {
            thermal_st = c.tf_vk_thermal_status();
        }
        const ts0 = nowNs();
        const prev_misses = ec.misses;
        const prev_bytes = ec.read_bytes;
        const prev_pf_sub = ec.pf_sub;
        const prev_pf_bytes = ec.pf_bytes;
        const prev_spec_used = ec.spec_used;
        const prev_spec_wasted = ec.spec_wasted;
        const prev_spec_bytes = ec.spec_bytes;
        var step_gpu_ns: u64 = 0;
        var step_io_ns: u64 = 0;
        var p_gdn: f64 = 0;
        var p_qsa: f64 = 0;
        var p_mlp_hc: f64 = 0;
        var p_router: f64 = 0;
        var p_moe: f64 = 0;
        var p_lm: f64 = 0;
        var ts_ms: [8]f64 = @splat(0);

        // 1. Embed token -> replicate across S=4 streams into b_h, and pre-lookup Layer 1 PLE row.
        const raw_emb = try tensor_bytes.slice(&r, "model.language_model.embed_tokens.weight", @as(usize, tok) * D * 2, D * 2, emb_row[0 .. D * 2]);
        for (0..S) |s_idx| {
            @memcpy(b_h.ptr[s_idx * D * 2 ..][0 .. D * 2], raw_emb);
        }
        if (mc.ple[1]) {
            const tio_ple = nowNs();
            try ple_policy.step(&ple_tail_toks, tok, &ple_ids);
            const head_w = mc.ple_dim / ple_ids.len;
            const ple_dst = b_ple_emb.asU16();
            for (ple_ids, 0..) |pid, j| {
                try lookupPleRow(&r, "model.language_model.layers.1.ple.ple_embedding.ngram_embedding", pid, ple_dst[j * head_w ..][0..head_w], ple_info);
            }
            step_io_ns += nowNs() - tio_ple;
        }

        // 2. Submit 0: Layer 0 front half (static pre-recorded when pf_max==0!).
        {
            const tg0 = nowNs();
            if (is_static[0]) {
                if (c.tf_vk_l0_submit_static_wait(vk, 0) != 0) return error.VkSubmitFailed;
            } else {
                if (c.tf_vk_l0_begin(vk) != 0) return error.VkBeginFailed;
                if (do_prof) {
                    c.tf_vk_l0_ts_reset(vk, if (gdn_bd) 8 else 4);
                    c.tf_vk_l0_ts(vk, 0);
                }
                fctx.record(layers[0], step, 1);
                if (c.tf_vk_l0_submit_wait(vk) != 0) return error.VkSubmitFailed;
            }
            step_gpu_ns += nowNs() - tg0;
            if (do_prof and c.tf_vk_l0_ts_read(vk, if (gdn_bd) 8 else 4, &ts_ms) == 0) {
                if (layers[0].is_linear) p_gdn += ts_ms[1] else p_qsa += ts_ms[1];
                p_mlp_hc += ts_ms[2] - ts_ms[1];
                p_router += ts_ms[3] - ts_ms[2];
                if (gdn_bd and step >= 2 and step <= 11) {
                    std.debug.print("M2_GDN_L0 step={d} attn_hc={d:.3}ms in_proj={d:.3}ms front={d:.3}ms recur={d:.3}ms out_proj={d:.3}ms tot={d:.3}ms\n", .{
                        step, ts_ms[4], ts_ms[5] - ts_ms[4], ts_ms[6] - ts_ms[5], ts_ms[7] - ts_ms[6], ts_ms[1] - ts_ms[7], ts_ms[1],
                    });
                }
            }
        }

        // 3. Fused async loop: for each layer L = 0..39, demand L's missing experts, then launch
        //    [MoE(L) + Writeback(L) + Front(L+1)] asynchronously while CPU prefetches L+1's predicted experts!
        for (0..mc.layers) |L| {
            const ls = layers[L];
            if (pf_recall) {
                const true_picks = b_picks.asU32()[0..TK];
                if (L > 0) {
                    for (true_picks) |tp| {
                        pf_rec_tot += 1;
                        for (0..16) |k| {
                            if (prev_pf_top16[k] == tp) {
                                if (k < 8) pf_rec8 += 1;
                                if (k < 12) pf_rec12 += 1;
                                pf_rec16 += 1;
                                break;
                            }
                        }
                    }
                }
                if (L + 1 < mc.layers) {
                    const logs = b_pf_logs.asF32()[0..NE];
                    var used: [256]bool = @splat(false);
                    for (0..16) |k| {
                        var bv: f32 = -std.math.inf(f32);
                        var bi: u32 = 0;
                        for (0..NE) |e| {
                            if (!used[e] and logs[e] > bv) {
                                bv = logs[e];
                                bi = @intCast(e);
                            }
                        }
                        used[bi] = true;
                        prev_pf_top16[k] = bi;
                    }
                }
            }
            if (router_dump_file) |rf| {
                var hdr: [10]u32 = undefined;
                hdr[0] = @intCast(step);
                hdr[1] = @intCast(L);
                @memcpy(hdr[2..10], b_picks.asU32()[0..8]);
                try rf.writeStreamingAll(io, std.mem.sliceAsBytes(&hdr));
                try rf.writeStreamingAll(io, std.mem.sliceAsBytes(b_rlog.asF32()[0..NE]));
            }
            const tio0 = nowNs();
            if (gpu_only) {
                const fixed_picks = [_]u32{ 0, 1, 2, 3, 4, 5, 6, 7 };
                @memcpy(b_picks.asU32()[0..TK], fixed_picks[0..TK]);
                try ec.demand8(&r, L, fixed_picks[0..TK]);
            } else {
                try ec.demand8(&r, L, b_picks.asU32()[0..TK]);
            }
            const tio1 = nowNs();
            step_io_ns += tio1 - tio0;

            // Snapshot L+1 predicted expert IDs BEFORE GPU overwrites b_pf_picks/b_pf_logs with L+2 predictions!
            var pf_ids: [8]u32 = undefined;
            const do_pf = (!gpu_only and pf_max > 0 and L + 1 < mc.layers);
            if (do_pf) {
                @memcpy(&pf_ids, b_pf_picks.asU32()[0..8]);
            }
            var spec_ids: [12]u32 = undefined;
            var spec_n: usize = 0;
            const do_spec = (!gpu_only and spec_topk > 0 and thermal_st == 0 and L + 1 < mc.layers);
            if (do_spec) {
                const logs = b_pf_logs.asF32()[0..NE];
                const need = @max(spec_topk, 9);
                var used: [256]bool = @splat(false);
                var top_id: [12]u32 = undefined;
                var top_val: [12]f32 = undefined;
                for (0..need) |k| {
                    var bv: f32 = -std.math.inf(f32);
                    var bi: u32 = 0;
                    for (0..NE) |e| {
                        if (!used[e] and logs[e] > bv) {
                            bv = logs[e];
                            bi = @intCast(e);
                        }
                    }
                    used[bi] = true;
                    top_id[k] = bi;
                    top_val[k] = bv;
                }
                const s9 = top_val[8]; // 9th expert score
                for (0..spec_topk) |k| {
                    if (top_val[k] - s9 >= spec_margin) {
                        spec_ids[spec_n] = top_id[k];
                        spec_n += 1;
                    }
                }
            }

            const n_ts: u32 = if (L + 1 < mc.layers) 5 else 3;
            if (is_static[L + 1]) {
                if (c.tf_vk_l0_submit_static_wait(vk, @intCast(L + 1)) != 0) return error.VkSubmitFailed;
            } else {
                if (c.tf_vk_l0_begin(vk) != 0) return error.VkBeginFailed;
                if (do_prof) {
                    c.tf_vk_l0_ts_reset(vk, n_ts);
                    c.tf_vk_l0_ts(vk, 0);
                }
                const pc_gus: PcMoeGus = .{ .slots = TK, .n = MI, .k = D, .w_stride = ec.w_stride, .s_stride = ec.s_stride, .up_w_off = ec.gate_w, .up_s_off = ec.gate_s, .half_slots = ec.half_slots };
                c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_MOE_GATE_UP_SILU, s_moe_gus, &pc_gus, @sizeOf(PcMoeGus), (MI + 1) / 2, TK, 1);
                const pc_sg: PcShGua = .{ .n = MI, .k = D };
                c.tf_vk_l0_dispatch_nb(vk, g_p_sh_gua, ls.s_sh_gua, &pc_sg, @sizeOf(PcShGua), (MI + 7) / 8, 1, 1);
                c.tf_vk_l0_barrier(vk);
                const pc_md2: PcMoe = .{ .slots = TK, .n = D, .k = MI, .repeat = 1, .w_stride = ec.w_stride, .s_stride = ec.s_stride, .w_off = ec.gate_w + ec.up_w, .s_off = ec.gate_s + ec.up_s, .half_slots = ec.half_slots };
                c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_MOE_NVFP4, s_moe_down, &pc_md2, @sizeOf(PcMoe), (D + 3) / 4, TK, 1);
                const pc_sd: PcQ8 = .{ .n = D, .k = MI, .out_off = 0, .act = 0, .streams = S };
                c.tf_vk_l0_dispatch_nb(vk, g_p_gemv_sn, ls.s_sh_down, &pc_sd, @sizeOf(PcQ8), (D + 3) / 4, 1, 1);
                c.tf_vk_l0_barrier(vk);
                const pc_cb: PcComb = .{ .hidden = D, .topk = TK };
                c.tf_vk_l0_dispatch(vk, c.VK_PIPE_MOE_COMBINE, s_combine, &pc_cb, @sizeOf(PcComb), D / 128, 1, 1);
                const pc_wb: PcWb = .{ .hidden = D, .streams = S, .round_hf = 1 };
                c.tf_vk_l0_dispatch(vk, c.VK_PIPE_WRITEBACK, s_wb, &pc_wb, @sizeOf(PcWb), D / 128, S, 1);
                if (do_prof) c.tf_vk_l0_ts(vk, 1);

                if (L + 1 < mc.layers) {
                    fctx.record(layers[L + 1], step, 2);
                } else {
                    const pc_fn: PcWbNorm = .{ .hidden = D, .streams = S, .do_wb = 0, .round_hf = 1, .eps = mc.eps };
                    c.tf_vk_l0_dispatch(vk, c.VK_PIPE_HC_WB_NORM, s_final_norm, &pc_fn, @sizeOf(PcWbNorm), 1, 1, 1);
                    const pc_fd: PcQ8 = .{ .n = LR, .k = W, .out_off = 0, .act = 1, .streams = S };
                    c.tf_vk_l0_dispatch(vk, g_p_gemv, s_final_down, &pc_fd, @sizeOf(PcQ8), (LR + 15) / 16, 1, 1);
                    const pc_fu: PcUpMix = .{ .hidden = D, .streams = S, .k = LR };
                    c.tf_vk_l0_dispatch(vk, c.VK_PIPE_HC_UP_MIX, s_final_up, &pc_fu, @sizeOf(PcUpMix), (D + 3) / 4, 1, 1);
                    const pc_lm: PcQ8 = .{ .n = VOCAB, .k = D, .out_off = 0, .act = 0, .streams = S };
                    c.tf_vk_l0_dispatch(vk, g_p_lm, s_lm_head, &pc_lm, @sizeOf(PcQ8), (VOCAB + 15) / 16, 1, 1);
                    const pc_am: PcArgmax = .{ .vocab = VOCAB };
                    c.tf_vk_l0_dispatch(vk, c.VK_PIPE_ARGMAX_P1, s_argmax_p1, &pc_am, @sizeOf(PcArgmax), 256, 1, 1);
                    c.tf_vk_l0_dispatch(vk, c.VK_PIPE_ARGMAX_P2, s_argmax_p2, &pc_am, 0, 1, 1, 1);
                    if (do_prof) c.tf_vk_l0_ts(vk, 2);
                }

                if (c.tf_vk_l0_submit_async(vk) != 0) return error.VkSubmitFailed;
                if (do_spec) {
                    ec.prefetchStaging(&r, L + 1, spec_ids[0..spec_n], spec_max);
                } else if (do_pf) {
                    ec.prefetchNext(&r, L + 1, &pf_ids, pf_max);
                }
                if (c.tf_vk_l0_wait(vk) != 0) return error.VkSubmitFailed;
            }
            step_gpu_ns += nowNs() - tio1;
            if (do_prof and c.tf_vk_l0_ts_read(vk, n_ts, &ts_ms) == 0) {
                p_moe += ts_ms[1];
                if (L + 1 < mc.layers) {
                    if (layers[L + 1].is_linear) p_gdn += ts_ms[2] - ts_ms[1] else p_qsa += ts_ms[2] - ts_ms[1];
                    p_mlp_hc += ts_ms[3] - ts_ms[2];
                    p_router += ts_ms[4] - ts_ms[3];
                } else {
                    p_lm += ts_ms[2] - ts_ms[1];
                }
            }
        }

        const t_am0 = nowNs();
        const am_out = b_am_out.asU32();
        const best_id: u32 = am_out[0];
        if (am_out[1] != 0) return error.NonfiniteLogit;
        const do_sha = (std.c.getenv("TF_VK_NO_SHA") == null);
        if (do_sha or logits_file != null) {
            const logits = b_logits.asU16();
            if (do_sha) sha.update(std.mem.sliceAsBytes(logits));
            if (logits_file) |f| try f.writeStreamingAll(io, std.mem.sliceAsBytes(logits));
        }
        const p_argmax = @as(f64, @floatFromInt(nowNs() - t_am0)) / 1e6;
        picked[step] = best_id;
        tok = if (step + 1 < teacher_len) teacher_ids[step + 1] else best_id;

        if (cadence_ms > 0) {
            const elapsed_ns = nowNs() - ts0;
            const target_ns = cadence_ms * 1_000_000;
            if (elapsed_ns < target_ns) {
                const rem_ns = target_ns - elapsed_ns;
                var ts = std.c.timespec{
                    .sec = @intCast(rem_ns / 1_000_000_000),
                    .nsec = @intCast(rem_ns % 1_000_000_000),
                };
                _ = std.c.nanosleep(&ts, null);
            }
        }
        const wall_ns = nowNs() - ts0;
        const sm = ec.misses - prev_misses;
        const sb = ec.read_bytes - prev_bytes;
        const spf = ec.pf_sub - prev_pf_sub;
        const spfb = ec.pf_bytes - prev_pf_bytes;
        tot_gpu_ns += step_gpu_ns;
        tot_io_ns += step_io_ns;
        if (step >= 1 and step <= 10) {
            cool_wall_ns += wall_ns;
            cool_cnt += 1;
            if (do_prof) {
                prof_cool.n += 1;
                prof_cool.wall += @as(f64, @floatFromInt(wall_ns)) / 1e6;
                prof_cool.io += @as(f64, @floatFromInt(step_io_ns)) / 1e6;
                prof_cool.gpu_wall += @as(f64, @floatFromInt(step_gpu_ns)) / 1e6;
                prof_cool.gdn += p_gdn;
                prof_cool.qsa += p_qsa;
                prof_cool.mlp_hc += p_mlp_hc;
                prof_cool.router += p_router;
                prof_cool.moe += p_moe;
                prof_cool.lm += p_lm;
                prof_cool.argmax += p_argmax;
            }
        }
        if (steps >= 24 and step >= steps - 24) {
            last24_wall_ns += wall_ns;
            last24_gpu_ns += step_gpu_ns;
            last24_io_ns += step_io_ns;
            last24_misses += sm;
            last24_bytes += sb;
            last24_pf_sub += spf;
            last24_pf_bytes += spfb;
            if (do_prof) {
                prof_last24.n += 1;
                prof_last24.wall += @as(f64, @floatFromInt(wall_ns)) / 1e6;
                prof_last24.io += @as(f64, @floatFromInt(step_io_ns)) / 1e6;
                prof_last24.gpu_wall += @as(f64, @floatFromInt(step_gpu_ns)) / 1e6;
                prof_last24.gdn += p_gdn;
                prof_last24.qsa += p_qsa;
                prof_last24.mlp_hc += p_mlp_hc;
                prof_last24.router += p_router;
                prof_last24.moe += p_moe;
                prof_last24.lm += p_lm;
                prof_last24.argmax += p_argmax;
            }
        }
        tot_wall_ns += wall_ns;
        win48_wall_ns += wall_ns;
        win48_gpu_ns += step_gpu_ns;
        win48_io_ns += step_io_ns;
        win48_bytes += sb;
        win48_misses += sm;
        win48_spec_used += ec.spec_used - prev_spec_used;
        win48_spec_wasted += ec.spec_wasted - prev_spec_wasted;
        win48_spec_bytes += ec.spec_bytes - prev_spec_bytes;
        if (do_prof) {
            prof_w24.n += 1;
            prof_w24.wall += @as(f64, @floatFromInt(wall_ns)) / 1e6;
            prof_w24.io += @as(f64, @floatFromInt(step_io_ns)) / 1e6;
            prof_w24.gpu_wall += @as(f64, @floatFromInt(step_gpu_ns)) / 1e6;
            prof_w24.gdn += p_gdn;
            prof_w24.qsa += p_qsa;
            prof_w24.mlp_hc += p_mlp_hc;
            prof_w24.router += p_router;
            prof_w24.moe += p_moe;
            prof_w24.lm += p_lm;
            prof_w24.argmax += p_argmax;
        }
        if (step % 24 == 23) {
            if (do_prof and prof_w24.n > 0) {
                const n = prof_w24.n;
                const gk = (prof_w24.gdn + prof_w24.qsa + prof_w24.mlp_hc + prof_w24.router + prof_w24.moe + prof_w24.lm) / n;
                const sync_ms = prof_w24.gpu_wall / n - gk;
                std.debug.print("M2_TICK24 step={d} cum_s={d:.2} wall={d:.1}ms io={d:.1}ms gpu_kern={d:.1}ms (gdn={d:.1} qsa={d:.1} mlp={d:.1} rtr={d:.1} moe={d:.1} lm={d:.1}) submit={d:.1}ms\n", .{
                    step, @as(f64, @floatFromInt(tot_wall_ns)) / 1e9,
                    prof_w24.wall / n, prof_w24.io / n, gk,
                    prof_w24.gdn / n, prof_w24.qsa / n, prof_w24.mlp_hc / n, prof_w24.router / n, prof_w24.moe / n, prof_w24.lm / n,
                    sync_ms,
                });
                prof_w24 = .{};
            } else {
                std.debug.print("M2_TICK24 step={d} cum_s={d:.2}\n", .{ step, @as(f64, @floatFromInt(tot_wall_ns)) / 1e9 });
            }
        }
        if (step % 48 == 47) {
            const ww = @as(f64, @floatFromInt(win48_wall_ns)) / 1e6 / 48.0;
            const wg = @as(f64, @floatFromInt(win48_gpu_ns)) / 1e6 / 48.0;
            const wi = @as(f64, @floatFromInt(win48_io_ns)) / 1e6 / 48.0;
            const tot_mb = @as(f64, @floatFromInt(win48_bytes + win48_spec_bytes)) / (1024.0 * 1024.0) / 48.0;
            const gbps = if (wi > 0.0) (@as(f64, @floatFromInt(win48_bytes)) / 1e9) / (@as(f64, @floatFromInt(win48_io_ns)) / 1e9) else 0.0;
            const cpu1 = cpuTimeMs();
            const cpu_per_tok = (cpu1 - win48_cpu0) / 48.0;
            win48_cpu0 = cpu1;
            std.debug.print("M2_WIN48[{d}..{d}] wall={d:.1}ms ({d:.2} tok/s) gpu+pf={d:.1}ms io={d:.1}ms ({d:.2} GB/s) misses={d:.1}/tok spec_used={d:.1} wasted={d:.1} ({d:.1} MiB/tok) cpu={d:.1}ms/tok\n", .{
                step - 47, step, ww, 1000.0 / ww, wg, wi, gbps,
                @as(f64, @floatFromInt(win48_misses)) / 48.0,
                @as(f64, @floatFromInt(win48_spec_used)) / 48.0,
                @as(f64, @floatFromInt(win48_spec_wasted)) / 48.0,
                tot_mb, cpu_per_tok,
            });
            win48_wall_ns = 0;
            win48_gpu_ns = 0;
            win48_io_ns = 0;
            win48_bytes = 0;
            win48_misses = 0;
            win48_spec_used = 0;
            win48_spec_wasted = 0;
            win48_spec_bytes = 0;
        }
        if (step < 6 or step + 4 >= steps) {
            std.debug.print("STEP {d:2} next={d:6} wall={d:6.1}ms (gpu+pf={d:5.1} io={d:5.1}) misses={d:3} pf={d:3} read={d:5.1}MB\n", .{
                step,
                best_id,
                @as(f64, @floatFromInt(wall_ns)) / 1e6,
                @as(f64, @floatFromInt(step_gpu_ns)) / 1e6,
                @as(f64, @floatFromInt(step_io_ns)) / 1e6,
                sm,
                spf,
                @as(f64, @floatFromInt(sb + spfb)) / (1024.0 * 1024.0),
            });
        }
    }

    var digest: [32]u8 = undefined;
    sha.final(&digest);
    const n24: f64 = if (steps >= 24) 24.0 else @floatFromInt(steps);
    const cool_ms: f64 = if (cool_cnt > 0) @as(f64, @floatFromInt(cool_wall_ns)) / 1e6 / @as(f64, @floatFromInt(cool_cnt)) else 0.0;
    const cool_tps: f64 = if (cool_ms > 0.0) 1000.0 / cool_ms else 0.0;
    const w_ms = if (steps >= 24) @as(f64, @floatFromInt(last24_wall_ns)) / 1e6 / n24 else @as(f64, @floatFromInt(tot_gpu_ns + tot_io_ns)) / 1e6 / n24;
    const g_ms = if (steps >= 24) @as(f64, @floatFromInt(last24_gpu_ns)) / 1e6 / n24 else @as(f64, @floatFromInt(tot_gpu_ns)) / 1e6 / n24;
    const i_ms = if (steps >= 24) @as(f64, @floatFromInt(last24_io_ns)) / 1e6 / n24 else @as(f64, @floatFromInt(tot_io_ns)) / 1e6 / n24;
    const m24 = if (steps >= 24) @as(f64, @floatFromInt(last24_misses)) / n24 else @as(f64, @floatFromInt(ec.misses)) / n24;
    const pf24 = if (steps >= 24) @as(f64, @floatFromInt(last24_pf_sub)) / n24 else @as(f64, @floatFromInt(ec.pf_sub)) / n24;
    const mb24 = if (steps >= 24) @as(f64, @floatFromInt(last24_bytes + last24_pf_bytes)) / (1024.0 * 1024.0) / n24 else @as(f64, @floatFromInt(ec.read_bytes + ec.pf_bytes)) / (1024.0 * 1024.0) / n24;
    const hit_pct = 100.0 * @as(f64, @floatFromInt(ec.hits)) / @as(f64, @floatFromInt(@max(@as(u64, 1), ec.hits + ec.misses)));
    std.debug.print("M2_SUMMARY steps={d} cool1_10={d:.1}ms ({d:.2} tok/s) | last24_wall={d:.1}ms ({d:.2} tok/s) = gpu+pf {d:.1}ms + io {d:.1}ms | misses={d:.1}/tok pf={d:.1}/tok ({d:.1} MiB/tok) hit={d:.1}% | logits_sha={x}\n", .{
        steps, cool_ms, cool_tps, w_ms, 1000.0 / w_ms, g_ms, i_ms, m24, pf24, mb24, hit_pct, digest[0..8],
    });
    if (do_sigtest) {
        std.debug.print("M2_SIGTEST sigusr1={d} eintr_retries={d}\n", .{ c.tf_vk_sigusr1_count(), g_eintr_retries.load(.monotonic) });
    }
    if (pf_recall and pf_rec_tot > 0) {
        const tot_f: f64 = @floatFromInt(pf_rec_tot);
        std.debug.print("M2_PF_RECALL pairs={d} top8={d:.1}% top12={d:.1}% top16={d:.1}%\n", .{
            pf_rec_tot / TK,
            100.0 * @as(f64, @floatFromInt(pf_rec8)) / tot_f,
            100.0 * @as(f64, @floatFromInt(pf_rec12)) / tot_f,
            100.0 * @as(f64, @floatFromInt(pf_rec16)) / tot_f,
        });
    }
    if (do_prof) {
        for ([_]struct { tag: []const u8, acc: ProfAcc }{
            .{ .tag = "COOL1_10", .acc = prof_cool },
            .{ .tag = "LAST24", .acc = prof_last24 },
        }) |item| {
            const n = item.acc.n;
            if (n <= 0) continue;
            const gpu_sum = (item.acc.gdn + item.acc.qsa + item.acc.mlp_hc + item.acc.router + item.acc.moe + item.acc.lm) / n;
            const sync_ms = item.acc.gpu_wall / n - gpu_sum;
            std.debug.print("M2_PROFILE[{s}] wall={d:.2}ms | pread_io={d:.2}ms | gdn30={d:.2}ms qsa10={d:.2}ms mlp_hc={d:.2}ms router={d:.2}ms moe={d:.2}ms lm_head={d:.2}ms (gpu_kern={d:.2}ms) | submit_sync={d:.2}ms | cpu_argmax={d:.2}ms\n", .{
                item.tag,
                item.acc.wall / n,
                item.acc.io / n,
                item.acc.gdn / n,
                item.acc.qsa / n,
                item.acc.mlp_hc / n,
                item.acc.router / n,
                item.acc.moe / n,
                item.acc.lm / n,
                gpu_sum,
                sync_ms,
                item.acc.argmax / n,
            });
        }
    }
    std.debug.print("M2_IDS=[", .{});
    for (picked, 0..) |id, i| std.debug.print("{s}{d}", .{ if (i == 0) "" else ",", id });
    std.debug.print("]\n", .{});
    reportRss(io, a);
}
