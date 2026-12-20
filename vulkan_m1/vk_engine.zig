const std = @import("std");
const builtin = @import("builtin");
const qwen4 = @import("qwen4");
const cfg = qwen4.config;
const reader_mod = qwen4.reader;
const tensor_bytes = @import("tensor_bytes.zig");
const ngram = @import("hybrid_ngram");
const ple_decode = @import("ple_decode.zig");
const ts_pack = @import("ts_pack.zig");
const heretic = @import("heretic_edit.zig");
pub const dry = @import("dry.zig");
pub const perf_runtime = @import("perf_runtime.zig");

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
    pub const VK_PIPE_COPY_U32: u32 = 44;
    pub const VK_PIPE_MOE_GATE_UP_SILU_MB: u32 = 45;
    pub const VK_PIPE_MOE_DOWN_MB: u32 = 46;
    pub const VK_PIPE_QSA_PREP_MB: u32 = 47;
    pub const VK_PIPE_QSA_ATTN_MB: u32 = 48;
    pub const VK_PIPE_Q4_GEMV_SN_MB: u32 = 49;
    pub const VK_PIPE_BF16_GEMV_MB: u32 = 50;
    pub const VK_PIPE_HC_UP_MIX_Q4_MB: u32 = 51;
    pub const VK_PIPE_ROUTER_LOGITS_MB: u32 = 52;
    pub const VK_PIPE_ROUTE_TOPK_MB: u32 = 53;
    pub const VK_PIPE_GDN_FRONT_MB: u32 = 54;
    pub const VK_PIPE_GDN_RECUR_MB: u32 = 55;
    pub const VK_PIPE_SHARED_GUA_Q4_MB: u32 = 56;
    pub const VK_PIPE_DRY_PENALTY: u32 = 57;
    pub const VK_PIPE_TS_ROT_BF16: u32 = 58;
    pub const VK_PIPE_TS_ROT_F32: u32 = 59;
    pub const VK_PIPE_TS_GATE_UP_M2: u32 = 60;
    pub const VK_PIPE_TS_DOWN_M2: u32 = 61;
    pub const VK_PIPE_TS_GATE_UP_MB: u32 = 62;
    pub const VK_PIPE_TS_DOWN_MB: u32 = 63;
    pub const VK_PIPE_GDN_FRONT_SPEC: u32 = 64;
    pub const VK_PIPE_GDN_RECUR_SPEC: u32 = 65;
    pub const VK_PIPE_PLE_CONV_SPEC: u32 = 66;
    pub const VK_PIPE_TS_CHAIN_PLAN_M2: u32 = 67;
    pub const VK_PIPE_HERETIC_ATTN_PROJ: u32 = 68;
    pub const VK_PIPE_HERETIC_MOE_COMBINE: u32 = 69;
    pub const VK_PIPE_HERETIC_COL_SCALE: u32 = 70;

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
    pub extern "c" fn tf_vk_l0_begin_aux(ctx: *anyopaque) c_int;
    pub extern "c" fn tf_vk_l0_submit_aux(ctx: *anyopaque) c_int;
    pub extern "c" fn tf_vk_l0_dispatch(ctx: *anyopaque, pipe_id: u32, set_id: i32, pc: *const anyopaque, pc_bytes: u32, gx: u32, gy: u32, gz: u32) void;
    pub extern "c" fn tf_vk_l0_dispatch_nb(ctx: *anyopaque, pipe_id: u32, set_id: i32, pc: *const anyopaque, pc_bytes: u32, gx: u32, gy: u32, gz: u32) void;
    pub extern "c" fn tf_vk_l0_dispatch_ind(ctx: *anyopaque, pipe_id: u32, set_id: i32, pc: *const anyopaque, pc_bytes: u32, ind_buf_id: i32, ind_off: u64) void;
    pub extern "c" fn tf_vk_l0_dispatch_ind_nb(ctx: *anyopaque, pipe_id: u32, set_id: i32, pc: *const anyopaque, pc_bytes: u32, ind_buf_id: i32, ind_off: u64) void;
    pub extern "c" fn tf_vk_l0_barrier(ctx: *anyopaque) void;
    pub extern "c" fn tf_vk_l0_barrier_ind(ctx: *anyopaque) void;
    pub extern "c" fn tf_vk_l0_submit_wait(ctx: *anyopaque) c_int;
    pub extern "c" fn tf_vk_l0_submit_async(ctx: *anyopaque) c_int;
    pub extern "c" fn tf_vk_l0_wait(ctx: *anyopaque) c_int;
    pub extern "c" fn tf_vk_l0_ts_reset(ctx: *anyopaque, count: u32) void;
    pub extern "c" fn tf_vk_l0_ts(ctx: *anyopaque, idx: u32) void;
    pub extern "c" fn tf_vk_l0_ts_read(ctx: *anyopaque, count: u32, out_ms: [*]f64) c_int;
    pub extern "c" fn tf_vk_thermal_status() c_int;
    pub extern "c" fn tf_hmx_init() c_int;
    pub extern "c" fn tf_hmx_ready() c_int;
    pub extern "c" fn tf_hmx_shutdown() void;
    pub extern "c" fn tf_hmx_pack_q4_from_vk(w_q4: [*]const u8, sc_bf16: [*]const u16, bi_bf16: [*]const u16, n_out: u32, k_in: u32) ?*anyopaque;
    pub extern "c" fn tf_hmx_free_weight(ptr: ?*anyopaque) void;
    pub extern "c" fn tf_hmx_gemm_q4_bf16(a_bf16: [*]const u16, a_stride: u32, b_q4: ?*const anyopaque, c_bf16: [*]u16, c_stride: u32, c_col_off: u32, m: u32, k: u32, n: u32) c_int;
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
const spv_copy_u32 align(4) = @embedFile("shaders/spv/copy_u32.spv").*;
const spv_moe_gate_up_silu_q2_mb align(4) = @embedFile("shaders/spv/moe_gate_up_silu_q2_mb.spv").*;
const spv_moe_q2_down_mb align(4) = @embedFile("shaders/spv/moe_q2_down_mb.spv").*;
const spv_qsa_prep_mb align(4) = @embedFile("shaders/spv/qsa_prep_mb.spv").*;
const spv_qsa_attn_mb align(4) = @embedFile("shaders/spv/qsa_attn_mb.spv").*;
const spv_q4_gemv_sn_mb align(4) = @embedFile("shaders/spv/q4_gemv_sn_mb.spv").*;
const spv_bf16_gemv_mb align(4) = @embedFile("shaders/spv/bf16_gemv_mb.spv").*;
const spv_hc_up_mix_q4_mb align(4) = @embedFile("shaders/spv/hc_up_mix_q4_mb.spv").*;
const spv_router_logits_mb align(4) = @embedFile("shaders/spv/router_logits_mb.spv").*;
const spv_route_topk_mb align(4) = @embedFile("shaders/spv/route_topk_mb.spv").*;
const spv_gdn_front_mb align(4) = @embedFile("shaders/spv/gdn_front_mb.spv").*;
const spv_gdn_recur_mb align(4) = @embedFile("shaders/spv/gdn_recur_mb.spv").*;
const spv_shared_gua_q4_mb align(4) = @embedFile("shaders/spv/shared_gate_up_act_q4_mb.spv").*;
const spv_dry_penalty align(4) = @embedFile("shaders/spv/dry_penalty.spv").*;
const spv_ts_rot_bf16 align(4) = @embedFile("shaders/spv/ts_rot_bf16.spv").*;
const spv_ts_rot_f32 align(4) = @embedFile("shaders/spv/ts_rot.spv").*;
const spv_ts_gate_up_m2 align(4) = @embedFile("shaders/spv/moe_ptq_gate_up_m2.spv").*;
const spv_ts_down_m2 align(4) = @embedFile("shaders/spv/moe_ptq_down_m2.spv").*;
const spv_ts_gate_up_mb align(4) = @embedFile("shaders/spv/moe_ptq_gate_up_mb.spv").*;
const spv_ts_down_mb align(4) = @embedFile("shaders/spv/moe_ptq_down_mb.spv").*;
const spv_gdn_front_spec align(4) = @embedFile("shaders/spv/gdn_front_spec.spv").*;
const spv_gdn_recur_spec align(4) = @embedFile("shaders/spv/gdn_recur_spec.spv").*;
const spv_ple_conv_spec align(4) = @embedFile("shaders/spv/ple_conv_spec.spv").*;
const spv_ts_chain_plan_m2 align(4) = @embedFile("shaders/spv/ts_chain_plan_m2.spv").*;
const spv_heretic_attn_proj align(4) = @embedFile("shaders/spv/heretic_attn_proj.spv").*;
const spv_heretic_moe_combine align(4) = @embedFile("shaders/spv/heretic_moe_combine.spv").*;
const spv_heretic_col_scale align(4) = @embedFile("shaders/spv/heretic_col_scale.spv").*;

fn spv(bytes: anytype, bindings: u32, pc_bytes: u32) c.TfVkSpv {
    return .{ .words = @ptrCast(@alignCast(bytes)), .byte_len = bytes.len, .binding_count = bindings, .pc_bytes = pc_bytes };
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
    pub fn asU16(b: VkBuf) []u16 {
        return std.mem.bytesAsSlice(u16, @as([]align(2) u8, @alignCast(b.ptr[0..b.len])));
    }
    fn asF32(b: VkBuf) []f32 {
        return std.mem.bytesAsSlice(f32, @as([]align(4) u8, @alignCast(b.ptr[0..b.len])));
    }
    fn asU32(b: VkBuf) []u32 {
        return std.mem.bytesAsSlice(u32, @as([]align(4) u8, @alignCast(b.ptr[0..b.len])));
    }
    fn asI32(b: VkBuf) []i32 {
        return std.mem.bytesAsSlice(i32, @as([]align(4) u8, @alignCast(b.ptr[0..b.len])));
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
        quantizeQ8Rows(raw, wb.ptr[row * k ..][0 .. take * k], sb.asU16()[row * gpr ..][0 .. take * gpr], bb.asU16()[row * gpr ..][0 .. take * gpr], take, k);
        row += take;
    }
    return .{ .n = n, .k = k, .w = wb, .s = sb, .b = bb };
}

fn loadBf16(vk: *anyopaque, r: *reader_mod.Reader, name: []const u8, elems: usize, scratch: []u8) !VkBuf {
    const bytes = elems * 2;
    const b = try VkBuf.alloc(vk, bytes);
    const raw = try tensor_bytes.slice(r, name, 0, bytes, scratch[0..bytes]);
    @memcpy(b.ptr[0..bytes], raw);
    return b;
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
        const ng = take * gpr;
        const w_out = wb.ptr[row * (k / 2) ..][0 .. take * (k / 2)];
        const sc_out = sb.asU16()[row * gpr ..][0..ng];
        const bi_out = bb.asU16()[row * gpr ..][0..ng];
        for (0..ng) |g| {
            const base = g * 64;
            var lo: f32 = std.math.inf(f32);
            var hi: f32 = -std.math.inf(f32);
            var vals: [64]f32 = undefined;
            for (0..64) |i| {
                const v = bf(std.mem.readInt(u16, raw[(base + i) * 2 ..][0..2], .little));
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
        row += take;
    }
    return .{ .n = n, .k = k, .w = wb, .s = sb, .b = bb };
}

fn loadDenseChunked(vk: *anyopaque, r: *reader_mod.Reader, name: []const u8, n: u32, k: u32, scratch: []u8, use_q4: bool) !Q8Mat {
    if (use_q4) return loadQ4Chunked(vk, r, name, n, k, scratch);
    return loadQ8Chunked(vk, r, name, n, k, scratch);
}

/// Load hc_up [S*D, K] in stream-interleaved Q4 row order [j*S + s] so all 4 streams for hidden dim j
/// are contiguous in memory (eliminates 4x 256 KB-strided DRAM page thrashing in hc_up_mix_q4_*).
fn loadDenseHcUp(vk: *anyopaque, r: *reader_mod.Reader, name: []const u8, s_cnt: u32, d_hid: u32, k: u32, scratch: []u8, use_q4: bool) !Q8Mat {
    const n: u32 = s_cnt * d_hid;
    if (!use_q4) return loadQ8Chunked(vk, r, name, n, k, scratch);
    const elems: usize = @as(usize, n) * @as(usize, k);
    const groups = elems / 64;
    const wb = try VkBuf.alloc(vk, elems / 2);
    const sb = try VkBuf.alloc(vk, groups * 2);
    const bb = try VkBuf.alloc(vk, groups * 2);
    const row_bytes: usize = @as(usize, k) * 2;
    const max_rows = @max(@as(usize, 1), scratch.len / row_bytes);
    const gpr: usize = k / 64;
    const row_q4: usize = k / 2;
    const sc_all = sb.asU16();
    const bi_all = bb.asU16();
    var row: usize = 0;
    while (row < n) {
        const take = @min(max_rows, n - row);
        const bytes = take * row_bytes;
        const raw = try tensor_bytes.slice(r, name, row * row_bytes, bytes, scratch[0..bytes]);
        for (0..take) |ri| {
            const src_row = row + ri;
            const s_idx = src_row / d_hid;
            const j_idx = src_row % d_hid;
            const dst_row = j_idx * s_cnt + s_idx;
            const w_out = wb.ptr[dst_row * row_q4 ..][0..row_q4];
            const sc_out = sc_all[dst_row * gpr ..][0..gpr];
            const bi_out = bi_all[dst_row * gpr ..][0..gpr];
            const raw_row = raw[ri * row_bytes ..][0..row_bytes];
            for (0..gpr) |g| {
                const base = g * 64;
                var lo: f32 = std.math.inf(f32);
                var hi: f32 = -std.math.inf(f32);
                var vals: [64]f32 = undefined;
                for (0..64) |i| {
                    const v = bf(std.mem.readInt(u16, raw_row[(base + i) * 2 ..][0..2], .little));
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
        row += take;
    }
    return .{ .n = n, .k = k, .w = wb, .s = sb, .b = bb };
}

fn loadDenseConcat(vk: *anyopaque, r: *reader_mod.Reader, names: []const []const u8, ns: []const u32, k: u32, scratch: []u8, use_q4: bool) !Q8Mat {
    var total_n: u32 = 0;
    for (ns) |ni| total_n += ni;
    const elems: usize = @as(usize, total_n) * @as(usize, k);
    const groups = elems / 64;
    const wb = try VkBuf.alloc(vk, if (use_q4) elems / 2 else elems);
    const sb = try VkBuf.alloc(vk, groups * 2);
    const bb = try VkBuf.alloc(vk, groups * 2);
    const row_bytes: usize = @as(usize, k) * 2;
    const max_rows = @max(@as(usize, 1), scratch.len / row_bytes);
    const gpr = k / 64;
    var row_base: usize = 0;
    for (names, ns) |name, n| {
        var row: usize = 0;
        while (row < n) {
            const take = @min(max_rows, n - row);
            const bytes = take * row_bytes;
            const raw = try tensor_bytes.slice(r, name, row * row_bytes, bytes, scratch[0..bytes]);
            const dst_row = row_base + row;
            const ng = take * gpr;
            const sc_out = sb.asU16()[dst_row * gpr ..][0..ng];
            const bi_out = bb.asU16()[dst_row * gpr ..][0..ng];
            if (use_q4) {
                const w_out = wb.ptr[dst_row * (k / 2) ..][0 .. take * (k / 2)];
                for (0..ng) |g| {
                    const base = g * 64;
                    var lo: f32 = std.math.inf(f32);
                    var hi: f32 = -std.math.inf(f32);
                    var vals: [64]f32 = undefined;
                    for (0..64) |i| {
                        const v = bf(std.mem.readInt(u16, raw[(base + i) * 2 ..][0..2], .little));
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
            } else {
                quantizeQ8Rows(raw, wb.ptr[dst_row * k ..][0 .. take * k], sc_out, bi_out, take, k);
            }
            row += take;
        }
        row_base += n;
    }
    return .{ .n = total_n, .k = k, .w = wb, .s = sb, .b = bb };
}

fn loadF32Vec(vk: *anyopaque, r: *reader_mod.Reader, name: []const u8, elems: usize, add_one: bool, scratch: []u8) !VkBuf {
    const entry = r.header.get(name) orelse return error.MissingTensor;
    const b = try VkBuf.alloc(vk, elems * 4);
    const dst = b.asF32();
    if (entry.dtype == .f32) {
        const raw = try tensor_bytes.slice(r, name, 0, elems * 4, scratch[0 .. elems * 4]);
        for (0..elems) |i| {
            const v: f32 = @bitCast(std.mem.readInt(u32, raw[i * 4 ..][0..4], .little));
            dst[i] = if (add_one) v + 1.0 else v;
        }
    } else if (entry.dtype == .bf16) {
        const raw = try tensor_bytes.slice(r, name, 0, elems * 2, scratch[0 .. elems * 2]);
        for (0..elems) |i| {
            const v = bf(std.mem.readInt(u16, raw[i * 2 ..][0..2], .little));
            dst[i] = if (add_one) v + 1.0 else v;
        }
    } else return error.UnsupportedDtype;
    return b;
}

fn lookupPleRow(r: *reader_mod.Reader, stem: []const u8, row_in: usize, out: []u16, info: ple_decode.PleInfo) !void {
    return ple_decode.lookupPleRow(r, stem, row_in, out, info);
}

const ProjLoc = struct {
    file_idx: u16 = 0xffff,
    w_off: u64 = 0,
    s_off: u64 = 0,
    g_off: u64 = 0,
    gs_val: f32 = 0.0,
    has_gs: bool = false,
};

const TsEnt = struct { off: u64, gu: u32, dn: u32, two: bool };

/// The experts_ts.bin pack named by TF_VK_TS_PACK, read and checked: index entries and the slot stride it needs.
const TsPackInfo = struct {
    fd: std.c.fd_t,
    dir_fd: std.c.fd_t,
    ents: []TsEnt,
    stride: u32,
    part_max: usize,
    rot_in: u32,
    rot_mid: u32,
    signs_in: []i8,
    signs_mid: []i8,
    source_sig: [32]u8,
    /// No two-plane record: the whole expert cache can go to the one-plane pool.
    all_one_plane: bool = false,
};

fn openTsPack(a: std.mem.Allocator, d_model: u32, d_ff: u32, n_exp: u32) !?TsPackInfo {
    const ep = std.c.getenv("TF_VK_TS_PACK") orelse return null;
    const fd = std.c.open(ep, .{ .ACCMODE = .RDONLY });
    if (fd < 0) {
        std.debug.print("VK_TS_PACK open failed: {s}\n", .{std.mem.span(ep)});
        return error.TsPackOpen;
    }
    errdefer _ = std.c.close(fd);
    const fsz_raw = std.c.lseek(fd, 0, std.c.SEEK.END);
    if (fsz_raw <= 0) return error.TsPackOpen;
    var hb: [ts_pack.header_bytes]u8 = undefined;
    if (!preadAll(fd, &hb, 0)) return error.TsPackOpen;
    const h = try ts_pack.parseHeader(&hb, @intCast(fsz_raw));
    if (h.d_model != d_model or h.d_ff != d_ff or h.n_experts != n_exp or h.n_layers != 41) {
        // 41 layers: the 40 body layers and the draft head's layer 40, which the ternary path always runs.
        std.debug.print("VK_TS_PACK shape mismatch: {d}x{d}x{d} layers {d} (want 41 incl. the draft head)\n", .{ h.d_model, h.d_ff, h.n_experts, h.n_layers });
        return error.TsPackShape;
    }
    const idx = try a.alloc(u8, @intCast(h.index_bytes));
    defer a.free(idx);
    if (!preadAll(fd, idx, h.index_off)) return error.TsPackOpen;
    const n: usize = @as(usize, h.n_layers) * h.n_experts;
    const ents = try a.alloc(TsEnt, 41 * 256);
    errdefer a.free(ents);
    @memset(ents, .{ .off = 0, .gu = 0, .dn = 0, .two = false });
    var rec_max: usize = 0;
    var rec_max_one: usize = 0;
    var n_two: usize = 0;
    var part_max: usize = 0;
    for (0..n) |i| {
        const e = try ts_pack.parseEntry(&h, idx, i);
        const one = e.gate_up_gear == .ptq1_0 and e.down_gear == .ptq1_0;
        const two = e.gate_up_gear == .ptq2_0 and e.down_gear == .ptq2_0;
        if (!one and !two) {
            std.debug.print("VK_TS_PACK entry {d}: gears {s}/{s} not supported on the GPU (ts_ptq1_0 or ts_ptq2_0 only)\n", .{ i, @tagName(e.gate_up_gear), @tagName(e.down_gear) });
            return error.TsPackGear;
        }
        if (e.gate_up_bytes % 4096 != 0 or e.down_bytes % 4096 != 0) return error.TsPackAlign;
        ents[i] = .{ .off = e.off, .gu = e.gate_up_bytes, .dn = e.down_bytes, .two = two };
        rec_max = @max(rec_max, e.recordBytes());
        if (one) rec_max_one = @max(rec_max_one, e.recordBytes());
        if (two) n_two += 1;
        part_max = @max(part_max, @max(e.gate_up_bytes, e.down_bytes));
    }
    const signs_in = try a.alloc(i8, d_model);
    errdefer a.free(signs_in);
    const signs_mid = try a.alloc(i8, d_ff);
    errdefer a.free(signs_mid);
    @memset(signs_in, 1);
    @memset(signs_mid, 1);
    const rin: u32 = if (h.rot_in_dim == 0) 0 else h.rot_in_dim;
    const rmid: u32 = if (h.rot_mid_dim == 0) 0 else h.rot_mid_dim;
    if (rin == 0 or rmid == 0 or rin > 2048 or rmid > 2048 or !std.math.isPowerOfTwo(rin) or !std.math.isPowerOfTwo(rmid) or d_model % rin != 0 or d_ff % rmid != 0) return error.TsPackRotation;
    if (h.rot_in_off != 0 and !preadAll(fd, @ptrCast(signs_in[0..rin]), h.rot_in_off)) return error.TsPackOpen;
    if (h.rot_mid_off != 0 and !preadAll(fd, @ptrCast(signs_mid[0..rmid]), h.rot_mid_off)) return error.TsPackOpen;
    const dfd = openDirect(ep);
    std.debug.print("VK_TS_PACK {s}: {d} layers, slot {d} KB, rot {d}/{d}, odirect={}\n", .{ std.mem.span(ep), h.n_layers, (rec_max + 4095) / 4096 * 4, rin, rmid, dfd >= 0 });
    return .{
        .fd = fd,
        .dir_fd = if (dfd >= 0) dfd else fd,
        .ents = ents,
        // The 1-plane pool's slot stride is half of this (ExpertCache.init), so it must hold the largest 1-plane
        // record: an all-ptq1_0 pack has rec_max = one 1-plane record, and stride/2 would overlap slots.
        // A pack with no two-plane records uses one-plane records as full slots (see ExpertCache.init).
        .stride = @intCast(((if (n_two == 0) rec_max else @max(rec_max, 2 * rec_max_one)) + 4095) & ~@as(usize, 4095)),
        .part_max = part_max,
        .rot_in = rin,
        .rot_mid = rmid,
        .signs_in = signs_in,
        .signs_mid = signs_mid,
        .source_sig = h.source_sig,
        .all_one_plane = n_two == 0,
    };
}

const MissProj = struct { layer: usize, eid: u32, pslot: usize, proj_idx: u8, chunk_idx: u8 = 0, is_stage: bool = false };

fn futexWait(ptr: *const std.atomic.Value(u32), expected: u32) void {
    if (comptime builtin.os.tag.isDarwin()) {
        // Host test builds (MoltenVK); the phone build takes the Linux branch.
        _ = std.c.__ulock_wait(.{ .op = .COMPARE_AND_WAIT, .NO_ERRNO = true }, &ptr.raw, expected, 0);
        return;
    }
    const linux = std.os.linux;
    _ = linux.syscall4(.futex, @intFromPtr(&ptr.raw), 128, expected, 0); // FUTEX_WAIT_PRIVATE
}

fn futexWakeAll(ptr: *std.atomic.Value(u32)) void {
    if (comptime builtin.os.tag.isDarwin()) {
        _ = std.c.__ulock_wake(.{ .op = .COMPARE_AND_WAIT, .WAKE_ALL = true, .NO_ERRNO = true }, &ptr.raw, 0);
        return;
    }
    const linux = std.os.linux;
    _ = linux.syscall3(.futex, @intFromPtr(&ptr.raw), 129, 0x7fffffff); // FUTEX_WAKE_PRIVATE
}

// O_DIRECT open; -1 where the platform has no O_DIRECT (macOS host builds), which falls back to pread.
fn openDirect(path: [*:0]const u8) std.c.fd_t {
    if (comptime @hasField(std.c.O, "DIRECT")) {
        var flags: std.c.O = .{ .ACCMODE = .RDONLY };
        @field(flags, "DIRECT") = true;
        return std.c.open(path, flags);
    } else return -1;
}

fn preadAll(fd: std.c.fd_t, dst: []u8, off: u64) bool {
    var done: usize = 0;
    while (done < dst.len) {
        const n = std.c.pread(fd, dst.ptr + done, dst.len - done, @intCast(off + done));
        if (n < 0) {
            if (std.c._errno().* == @intFromEnum(std.c.E.INTR)) continue;
            return false;
        }
        if (n == 0) return false;
        done += @intCast(n);
    }
    return true;
}

fn pwriteAll(fd: std.c.fd_t, src: []const u8, off: u64) bool {
    var done: usize = 0;
    while (done < src.len) {
        const n = std.c.pwrite(fd, src.ptr + done, src.len - done, @intCast(off + done));
        if (n < 0) {
            if (std.c._errno().* == @intFromEnum(std.c.E.INTR)) continue;
            return false;
        }
        if (n == 0) return false;
        done += @intCast(n);
    }
    return true;
}

const Q2_PACK_MAGIC = "TFVQ2PK1".*;
const Q2_PACK_VERSION: u32 = 1;
const Q2_PACK_HEADER_BYTES: usize = 4096;

fn envBoolQ2Pack() bool {
    if (std.c.getenv("TF_VK_Q2_PACK")) |ep| {
        const sv = std.mem.span(ep);
        return sv.len > 0 and sv[0] != '0';
    }
    return false;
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
            if (std.c._errno().* == @intFromEnum(std.c.E.INTR)) continue;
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

pub fn envExpBits() u8 {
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

fn transcodeFp4ToQ2(dst: []u8, src: []const u8) void {
    for (0..dst.len) |i| {
        dst[i] = FP4_BYTE_TO_Q2_NIB[src[i * 2]] | (FP4_BYTE_TO_Q2_NIB[src[i * 2 + 1]] << 4);
    }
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
    const max_bg_workers: usize = 15;
    const max_shards: usize = 64;
    const max_stage_slots: usize = 4;
    const scratch_bytes: usize = 540 * 1024;
    const PleJob = struct {
        pid: usize,
        dst: [*]u16,
        head_w: usize,
        cache_idx: usize,
        info: ple_decode.PleInfo,
    };
    const PLE_CACHE_SIZE: usize = 16384;
    const EMB_CACHE_SIZE: usize = 1024;

    slots: u32,
    half_slots: u32,
    p2_w0_end: u32 = 0,
    p2_w1_end: u32 = 0,
    slots_p2: u32 = 0,
    exp_bits: u8 = 4,
    w_stride: u32,
    w_stride_p1: u32 = 0,
    s_stride: u32,
    gate_w: u32,
    up_w: u32,
    down_w: u32,
    gate_s: u32,
    up_s: u32,
    down_s: u32,
    b_w0: VkBuf,
    b_w1: VkBuf,
    b_w2: VkBuf = undefined,
    b_w3: VkBuf = undefined,
    b_s: VkBuf,
    b_gs_gate: VkBuf,
    b_gs_up: VkBuf,
    b_gs_down: VkBuf,
    b_slot_map: VkBuf,
    b_union: VkBuf,
    b_union_hit: VkBuf = undefined,
    b_k2s: VkBuf = undefined,
    last_protected_m2: [16]i32 = @splat(-1),
    last_protected_m2_cnt: usize = 0,
    key_to_slot: []i32,
    heat: [41 * 256]u32 = @splat(0),
    heat_here: usize = 0,
    evict_lfu: bool = true,
    mtp_sidecar_fd: std.c.fd_t = -1,
    has_mtp_sidecar: bool = false,
    // Ternary experts from an experts_ts.bin pack (TF_VK_TS_PACK):
    // 2-plane experts live in b_w0 / b_w1 (slots 0..slots_p2-1, stride w_stride = 1344 KB);
    // 1-plane experts live in b_w2 (slots slots_p2..slots-1, half-stride w_stride_p1 = 672 KB).
    // ts_sinfo[slot]: bits 0..28 word offset | 1<<29 W2 | 1<<30 two planes | 1<<31 W1 over W0.
    ts_on: bool = false,
    ts_fd: std.c.fd_t = -1,
    ts_dir_fd: std.c.fd_t = -1,
    ts_direct_vram_ok: std.atomic.Value(u8) = std.atomic.Value(u8).init(1),
    ts_ents: []TsEnt = &.{},
    ts_part_max: usize = 0,
    ts_source_sig: [32]u8 = @splat(0),
    b_ts_sinfo: VkBuf = undefined,
    slot_key: []i32,
    lru_prev: []i32,
    lru_next: []i32,
    lru_head: i32,
    lru_tail: i32,
    hits: u64 = 0,
    misses: u64 = 0,
    // Experts read from flash by any path (demand, union, prefetch, staging, chunk).
    loads: u64 = 0,
    stage_w: []u8 = &.{},
    stage_s: []u8 = &.{},
    stage_gs: [max_stage_slots][3]f32 = @splat(.{ 0, 0, 0 }),
    stage_key: [max_stage_slots]i32 = @splat(-1),
    stage_count: usize = 0,
    r_ptr: ?*reader_mod.Reader = null,
    n_shards: usize = 0,
    buf_fds: [max_shards]std.c.fd_t = @splat(-1),
    dir_fds: [max_shards]std.c.fd_t = @splat(-1),
    use_odirect: [max_shards]bool = @splat(false),
    q2_pack_buf_fd: std.c.fd_t = -1,
    q2_pack_dir_fd: std.c.fd_t = -1,
    q2_pack_odirect: bool = false,
    q2_pack_rec_stride: u32 = 0,
    q2_pack_layers: u32 = 0,
    proj_locs: []ProjLoc = &.{},
    worker_scratch: [max_bg_workers + 1]?[]align(4096) u8 = @splat(null),
    pack_scratch: [max_bg_workers + 1]?[]align(4096) u8 = @splat(null),
    miss_jobs: [256]MissProj = undefined,
    io_chunks: usize = 2,
    n_jobs: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
    job_state: std.atomic.Value(u64) = std.atomic.Value(u64).init(0xFFFF_FFFF),
    cur_gen: u32 = 0,
    done_cnt: std.atomic.Value(usize) = std.atomic.Value(usize).init(0),
    io_err: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
    gen: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
    stop: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    n_bg: usize = 7,
    // Slots the chunked prefill holds for the current layer; eviction skips them. Empty when chunking is off.
    pinned: []bool = &.{},
    // Permanent pinned slots loaded from expert_heat.bin (Section 5e); separate from per-chunk `pinned`.
    perm_pinned: []bool = &.{},
    perm_pinned_count: usize = 0,
    heat_total: [perf_runtime.HEAT_TOTAL_KEYS]u64 = @splat(0),
    heat_sig: u64 = 0,
    heat_sig_valid: bool = false,
    workers: [max_bg_workers]?std.Thread = @splat(null),
    // Non-blocking background prefetch state: slots stay unpublished (slot_key=-1, key_to_slot=-1)
    // until all background pread jobs finish, so GPU / chaining can never observe partial writes.
    bg_active: bool = false,
    bg_gen: u32 = 0,
    bg_n_jobs: usize = 0,
    bg_pf_cnt: usize = 0,
    bg_pf_keys: [8]usize = @splat(0),
    // 8-thread parallel PLE lookup + 4 MB PLE row cache (16384 x 256B) + 4 MB embed_tokens cache (1024 x 4KB):
    // eliminates 64 sequential pread() syscalls per step (~8.5 ms cold / ~3.6 ms warm -> ~0.3 ms!).
    ple_mode: std.atomic.Value(u8) = std.atomic.Value(u8).init(0),
    ple_jobs: [32]PleJob = undefined,
    ple_cache_keys: []u64 = &.{},
    ple_cache_vals: []u16 = &.{},
    emb_cache_keys: [EMB_CACHE_SIZE]u32 = @splat(0xffff_ffff),
    emb_cache_vals: []u8 = &.{},
    bg_pf_slots: [8]i32 = @splat(-1),

    fn startWorkers(ec: *ExpertCache, a: std.mem.Allocator, dir: []const u8, r: *reader_mod.Reader) !void {
        ec.r_ptr = r;
        var total_th: usize = 8;
        if (std.c.getenv("TF_VK_IO_THREADS")) |e| {
            total_th = @max(@as(usize, 1), @min(@as(usize, 16), std.fmt.parseInt(usize, std.mem.span(e), 10) catch 8));
        }
        var want_odirect = true;
        if (std.c.getenv("TF_VK_IO_MODE")) |e| {
            if (std.mem.eql(u8, std.mem.span(e), "pread")) want_odirect = false;
        }
        if (std.c.getenv("TF_VK_EVICT")) |e| {
            if (std.mem.eql(u8, std.mem.span(e), "lru")) ec.evict_lfu = false;
        }
        if (std.c.getenv("TF_VK_IO_CHUNKS")) |e| {
            ec.io_chunks = @max(@as(usize, 1), @min(@as(usize, 2), std.fmt.parseInt(usize, std.mem.span(e), 10) catch 2));
        }
        const files = r.checkpoint.files.items;
        ec.n_shards = @min(files.len, max_shards);
        var any_odirect = false;
        for (0..ec.n_shards) |i| {
            ec.buf_fds[i] = files[i].file.handle;
            if (want_odirect) {
                const fd = openDirect(files[i].path.ptr);
                if (fd >= 0) {
                    ec.dir_fds[i] = fd;
                    ec.use_odirect[i] = true;
                    any_odirect = true;
                } else {
                    ec.dir_fds[i] = ec.buf_fds[i];
                }
            }
        }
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
        // Optional layer 40: mtp_experts_nvfp4.safetensors sidecar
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
                        if (want_odirect) {
                            const dfd = openDirect(p.ptr);
                            if (dfd >= 0) {
                                ec.dir_fds[fi] = dfd;
                                ec.use_odirect[fi] = true;
                                any_odirect = true;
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
        if (any_odirect or ec.exp_bits != 4) {
            for (0..total_th) |ti| {
                ec.worker_scratch[ti] = try a.alignedAlloc(u8, .fromByteUnits(4096), scratch_bytes);
            }
        }
        if (ec.exp_bits == 2 and envBoolQ2Pack() and !ec.ts_on) {
            ec.tryOpenOrBuildQ2Pack(a, dir, total_th, want_odirect);
        }
        if (ec.ts_on) {
            const pscratch_sz = @max(ec.ts_part_max, ec.w_stride);
            for (0..total_th) |ti| {
                ec.pack_scratch[ti] = try a.alignedAlloc(u8, .fromByteUnits(4096), pscratch_sz);
            }
        }
        ec.stage_w = try a.alloc(u8, max_stage_slots * ec.w_stride);
        ec.stage_s = try a.alloc(u8, max_stage_slots * ec.s_stride);
        ec.n_bg = total_th - 1;
        for (0..ec.n_bg) |i| {
            ec.workers[i] = try std.Thread.spawn(.{}, workerMain, .{ ec, i + 1 });
        }
    }

    fn computeQ2PackSourceSig(ec: *const ExpertCache) u64 {
        var h: u64 = 0xcbf29ce484222325;
        const mix = struct {
            fn f(state: *u64, bytes: []const u8) void {
                for (bytes) |b| {
                    state.* ^= b;
                    state.* *%= 0x100000001b3;
                }
            }
        }.f;
        var meta: [24]u8 = undefined;
        std.mem.writeInt(u32, meta[0..4], @intCast(ec.n_shards), .little);
        std.mem.writeInt(u32, meta[4..8], if (ec.has_mtp_sidecar) 1 else 0, .little);
        std.mem.writeInt(u32, meta[8..12], ec.gate_w, .little);
        std.mem.writeInt(u32, meta[12..16], ec.down_w, .little);
        std.mem.writeInt(u32, meta[16..20], ec.gate_s, .little);
        std.mem.writeInt(u32, meta[20..24], ec.down_s, .little);
        mix(&h, &meta);
        if (ec.ts_on) {
            mix(&h, "TSPK1");
            mix(&h, &ec.ts_source_sig);
        }
        var sample_buf: [4096]u8 = undefined;
        var sz_buf: [8]u8 = undefined;
        for (0..ec.n_shards) |i| {
            const fd = ec.buf_fds[i];
            const sz_raw = std.c.lseek(fd, 0, std.c.SEEK.END);
            const sz: u64 = if (sz_raw > 0) @intCast(sz_raw) else 0;
            std.mem.writeInt(u64, &sz_buf, sz, .little);
            mix(&h, &sz_buf);
            // Sample 16 evenly-spaced 4 KB slices across the full shard (header, interior weights, tail)
            // so same-size shard replacements (e.g. abliterated weights) always invalidate stale packs.
            if (sz > 0) {
                const n_samples: u64 = 16;
                for (0..n_samples) |si| {
                    const max_off: u64 = if (sz > sample_buf.len) sz - sample_buf.len else 0;
                    const off: u64 = if (n_samples > 1) (max_off * si) / (n_samples - 1) else 0;
                    const want: usize = @intCast(@min(@as(u64, sample_buf.len), sz - off));
                    if (preadAll(fd, sample_buf[0..want], off)) mix(&h, sample_buf[0..want]);
                }
            }
        }
        return h;
    }

    fn tryOpenOrBuildQ2Pack(ec: *ExpertCache, a: std.mem.Allocator, dir: []const u8, total_th: usize, want_odirect: bool) void {
        const n_layers: u32 = if (ec.has_mtp_sidecar) 41 else 40;
        const rec_stride: u32 = (ec.w_stride + ec.s_stride + 12 + 4095) & ~@as(u32, 4095);
        const expected_size: u64 = Q2_PACK_HEADER_BYTES + @as(u64, n_layers) * 256 * @as(u64, rec_stride);
        const sig = ec.computeQ2PackSourceSig();

        const pack_path = std.fmt.allocPrintSentinel(a, "{s}/experts_q2.bin", .{dir}, 0) catch return;
        defer a.free(pack_path);

        var need_build = true;
        var bfd = std.c.open(pack_path.ptr, .{ .ACCMODE = .RDONLY });
        if (bfd >= 0) {
            var hdr: [40]u8 = undefined;
            const fsz_raw = std.c.lseek(bfd, 0, std.c.SEEK.END);
            const fsz: u64 = if (fsz_raw > 0) @intCast(fsz_raw) else 0;
            if (fsz == expected_size and preadAll(bfd, &hdr, 0)) {
                const ok = std.mem.eql(u8, hdr[0..8], &Q2_PACK_MAGIC) and
                    std.mem.readInt(u32, hdr[8..12], .little) == Q2_PACK_VERSION and
                    std.mem.readInt(u32, hdr[12..16], .little) == n_layers and
                    std.mem.readInt(u32, hdr[16..20], .little) == 256 and
                    std.mem.readInt(u32, hdr[20..24], .little) == ec.w_stride and
                    std.mem.readInt(u32, hdr[24..28], .little) == ec.s_stride and
                    std.mem.readInt(u32, hdr[28..32], .little) == rec_stride and
                    std.mem.readInt(u64, hdr[32..40], .little) == sig;
                if (ok) {
                    need_build = false;
                } else {
                    std.debug.print("[vk_q2_pack] existing experts_q2.bin header/sig mismatch, rebuilding...\n", .{});
                }
            } else {
                std.debug.print("[vk_q2_pack] existing experts_q2.bin size mismatch ({d} vs {d}), rebuilding...\n", .{ fsz, expected_size });
            }
            if (need_build) {
                _ = std.c.close(bfd);
                bfd = -1;
            }
        }

        if (need_build) {
            if (!ec.buildQ2Pack(a, dir, pack_path, n_layers, rec_stride, sig, total_th)) {
                return;
            }
            bfd = std.c.open(pack_path.ptr, .{ .ACCMODE = .RDONLY });
            if (bfd < 0) return;
        }

        for (0..total_th) |ti| {
            ec.pack_scratch[ti] = a.alignedAlloc(u8, .fromByteUnits(4096), rec_stride) catch {
                for (0..ti) |j| {
                    if (ec.pack_scratch[j]) |s| a.free(s);
                    ec.pack_scratch[j] = null;
                }
                _ = std.c.close(bfd);
                return;
            };
        }

        ec.q2_pack_buf_fd = bfd;
        ec.q2_pack_rec_stride = rec_stride;
        ec.q2_pack_layers = n_layers;
        if (want_odirect) {
            const dfd = openDirect(pack_path.ptr);
            if (dfd >= 0) {
                ec.q2_pack_dir_fd = dfd;
                ec.q2_pack_odirect = true;
            }
        }
        std.debug.print("[vk_q2_pack] active: {s} ({d} layers, rec={d}B, odirect={})\n", .{
            pack_path, n_layers, rec_stride, ec.q2_pack_odirect,
        });
    }

    fn buildQ2Pack(
        ec: *ExpertCache,
        a: std.mem.Allocator,
        dir: []const u8,
        pack_path: [:0]const u8,
        n_layers: u32,
        rec_stride: u32,
        sig: u64,
        total_th: usize,
    ) bool {
        const tmp_path = std.fmt.allocPrintSentinel(a, "{s}/experts_q2.bin.tmp", .{dir}, 0) catch return false;
        defer a.free(tmp_path);

        const t0 = nowNs();
        const tmp_fd = std.c.open(tmp_path.ptr, .{ .ACCMODE = .RDWR, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o644));
        if (tmp_fd < 0) {
            std.debug.print("[vk_q2_pack] cannot create {s} (errno={d}), falling back to safetensors\n", .{ tmp_path, std.c._errno().* });
            return false;
        }

        const total_experts: u32 = n_layers * 256;
        const n_workers: usize = @max(@as(usize, 1), @min(total_th, @as(usize, 8)));

        const PackCtx = struct {
            ec: *ExpertCache,
            tmp_fd: std.c.fd_t,
            rec_stride: u32,
            total_experts: u32,
            next_idx: std.atomic.Value(u32),
            err_flag: std.atomic.Value(u32),
            alloc: std.mem.Allocator,

            fn run(ctx: *@This()) void {
                const max_w: usize = @max(ctx.ec.gate_w, ctx.ec.down_w);
                const raw_buf = ctx.alloc.alloc(u8, max_w * 2) catch {
                    ctx.err_flag.store(1, .release);
                    return;
                };
                defer ctx.alloc.free(raw_buf);
                const rec_buf = ctx.alloc.alloc(u8, ctx.rec_stride) catch {
                    ctx.err_flag.store(1, .release);
                    return;
                };
                defer ctx.alloc.free(rec_buf);
                @memset(rec_buf, 0);

                while (true) {
                    if (ctx.err_flag.load(.acquire) != 0) return;
                    const idx = ctx.next_idx.fetchAdd(1, .acq_rel);
                    if (idx >= ctx.total_experts) return;
                    const layer: usize = idx / 256;
                    const eid: usize = idx % 256;
                    const w_offs = [3]usize{ 0, ctx.ec.gate_w, ctx.ec.gate_w + ctx.ec.up_w };
                    const w_lens = [3]usize{ ctx.ec.gate_w, ctx.ec.up_w, ctx.ec.down_w };
                    const s_offs = [3]usize{ 0, ctx.ec.gate_s, ctx.ec.gate_s + ctx.ec.up_s };
                    const s_lens = [3]usize{ ctx.ec.gate_s, ctx.ec.up_s, ctx.ec.down_s };
                    for (0..3) |pidx| {
                        const loc = &ctx.ec.proj_locs[(layer * 256 + eid) * 3 + pidx];
                        if (loc.file_idx >= ctx.ec.n_shards) {
                            ctx.err_flag.store(2, .release);
                            return;
                        }
                        const bfd = ctx.ec.buf_fds[loc.file_idx];
                        const src_len = w_lens[pidx] * 2;
                        if (!preadAll(bfd, raw_buf[0..src_len], loc.w_off)) {
                            ctx.err_flag.store(3, .release);
                            return;
                        }
                        transcodeFp4ToQ2(rec_buf[w_offs[pidx]..][0..w_lens[pidx]], raw_buf[0..src_len]);
                        if (!preadAll(bfd, rec_buf[ctx.ec.w_stride + s_offs[pidx] ..][0..s_lens[pidx]], loc.s_off)) {
                            ctx.err_flag.store(4, .release);
                            return;
                        }
                        if (!preadAll(bfd, rec_buf[ctx.ec.w_stride + ctx.ec.s_stride + pidx * 4 ..][0..4], loc.g_off)) {
                            ctx.err_flag.store(5, .release);
                            return;
                        }
                    }
                    const file_off: u64 = Q2_PACK_HEADER_BYTES + @as(u64, idx) * @as(u64, ctx.rec_stride);
                    if (!pwriteAll(ctx.tmp_fd, rec_buf, file_off)) {
                        ctx.err_flag.store(6, .release);
                        return;
                    }
                }
            }
        };

        var ctx = PackCtx{
            .ec = ec,
            .tmp_fd = tmp_fd,
            .rec_stride = rec_stride,
            .total_experts = total_experts,
            .next_idx = std.atomic.Value(u32).init(0),
            .err_flag = std.atomic.Value(u32).init(0),
            .alloc = a,
        };

        var threads: [8]?std.Thread = @splat(null);
        for (1..n_workers) |i| {
            threads[i] = std.Thread.spawn(.{}, PackCtx.run, .{&ctx}) catch null;
        }
        ctx.run();
        for (1..n_workers) |i| {
            if (threads[i]) |th| th.join();
        }

        if (ctx.err_flag.load(.acquire) != 0) {
            std.debug.print("[vk_q2_pack] build failed (code={d}, errno={d}), removing tmp and falling back\n", .{
                ctx.err_flag.load(.acquire), std.c._errno().*,
            });
            _ = std.c.close(tmp_fd);
            _ = std.c.unlink(tmp_path.ptr);
            return false;
        }

        var hdr: [Q2_PACK_HEADER_BYTES]u8 = @splat(0);
        @memcpy(hdr[0..8], &Q2_PACK_MAGIC);
        std.mem.writeInt(u32, hdr[8..12], Q2_PACK_VERSION, .little);
        std.mem.writeInt(u32, hdr[12..16], n_layers, .little);
        std.mem.writeInt(u32, hdr[16..20], 256, .little);
        std.mem.writeInt(u32, hdr[20..24], ec.w_stride, .little);
        std.mem.writeInt(u32, hdr[24..28], ec.s_stride, .little);
        std.mem.writeInt(u32, hdr[28..32], rec_stride, .little);
        std.mem.writeInt(u64, hdr[32..40], sig, .little);
        if (!pwriteAll(tmp_fd, &hdr, 0) or std.c.fsync(tmp_fd) != 0) {
            _ = std.c.close(tmp_fd);
            _ = std.c.unlink(tmp_path.ptr);
            return false;
        }
        _ = std.c.close(tmp_fd);
        if (std.c.rename(tmp_path.ptr, pack_path.ptr) != 0) {
            _ = std.c.unlink(tmp_path.ptr);
            return false;
        }
        const elapsed_ms: f64 = @as(f64, @floatFromInt(nowNs() - t0)) / 1e6;
        const mb: f64 = @as(f64, @floatFromInt(Q2_PACK_HEADER_BYTES + @as(u64, total_experts) * @as(u64, rec_stride))) / (1024.0 * 1024.0);
        std.debug.print("[vk_q2_pack] built {s} ({d:.0} MB, {d} layers) in {d:.2} s\n", .{
            pack_path, mb, n_layers, elapsed_ms / 1000.0,
        });
        return true;
    }

    fn stopWorkers(ec: *ExpertCache, a: std.mem.Allocator) void {
        if (ec.bg_active) {
            while (ec.done_cnt.load(.acquire) < ec.bg_n_jobs) {
                std.atomic.spinLoopHint();
            }
            ec.job_state.store((@as(u64, ec.bg_gen) << 32) | 0xFFFF_FFFF, .release);
            ec.bg_active = false;
            ec.bg_pf_cnt = 0;
        }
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
            if (ec.use_odirect[i] and ec.dir_fds[i] >= 0) {
                _ = std.c.close(ec.dir_fds[i]);
                ec.dir_fds[i] = -1;
                ec.use_odirect[i] = false;
            }
        }
        if (ec.mtp_sidecar_fd >= 0) {
            _ = std.c.close(ec.mtp_sidecar_fd);
            ec.mtp_sidecar_fd = -1;
        }
        if (ec.q2_pack_dir_fd >= 0) {
            _ = std.c.close(ec.q2_pack_dir_fd);
            ec.q2_pack_dir_fd = -1;
            ec.q2_pack_odirect = false;
        }
        if (ec.q2_pack_buf_fd >= 0) {
            _ = std.c.close(ec.q2_pack_buf_fd);
            ec.q2_pack_buf_fd = -1;
        }
        for (0..max_bg_workers + 1) |ti| {
            if (ec.worker_scratch[ti]) |s| {
                a.free(s);
                ec.worker_scratch[ti] = null;
            }
            if (ec.pack_scratch[ti]) |s| {
                a.free(s);
                ec.pack_scratch[ti] = null;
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
        if (m.chunk_idx == 253) {
            const e = ec.ts_ents[m.layer * 256 + m.eid];
            const tot: usize = @as(usize, e.gu) + @as(usize, e.dn);
            if (tot == 0) {
                std.debug.print("FATAL: ternary pack has no record for layer={d} eid={d}\n", .{ m.layer, m.eid });
                ec.io_err.store(1, .release);
                return;
            }
            // Even 4 KB-aligned split across n_chunks (proj_idx = ci | (n_chunks << 4)).
            const ci: usize = m.proj_idx & 0x0F;
            const nc: usize = @max(@as(usize, 1), @as(usize, m.proj_idx >> 4));
            const tot_pages = tot >> 12;
            const p0 = (tot_pages * ci) / nc;
            const p1 = (tot_pages * (ci + 1)) / nc;
            const part_off: usize = p0 << 12;
            const part_len: usize = (p1 - p0) << 12;
            if (part_len == 0) return;

            const is_p1_pool = (ec.slots_p2 < ec.slots and sl >= ec.slots_p2);
            const is_w3 = !is_p1_pool and (sl >= ec.p2_w1_end);
            const is_w1 = !is_p1_pool and !is_w3 and (sl >= ec.p2_w0_end);
            const local_sl: usize = if (is_p1_pool) sl - ec.slots_p2 else if (is_w3) sl - ec.p2_w1_end else if (is_w1) sl - ec.p2_w0_end else sl;
            const stride_u: usize = if (is_p1_pool) ec.w_stride_p1 else ec.w_stride;
            const wbuf = if (is_p1_pool) ec.b_w2 else if (is_w3) ec.b_w3 else if (is_w1) ec.b_w1 else ec.b_w0;
            const dst: []u8 = if (m.is_stage)
                ec.stage_w[sl * ec.w_stride + part_off ..][0..part_len]
            else
                wbuf.ptr[local_sl * stride_u + part_off ..][0..part_len];

            // True O_DIRECT flash read: try direct-to-VRAM once; on Android/Adreno KGSL VM_PFNMAP memory
            // O_DIRECT into VkDeviceMemory returns EFAULT, so immediately switch to aligned O_DIRECT into
            // pack_scratch[tid] + fast Oryon memcpy (2.3-3.1x faster than silent buffered pread fallback!).
            var ok = false;
            if (!m.is_stage and ec.ts_direct_vram_ok.load(.monotonic) != 0 and (@intFromPtr(dst.ptr) & 4095) == 0 and (part_len & 4095) == 0) {
                ok = preadAll(ec.ts_dir_fd, dst, e.off + part_off);
                if (!ok and ec.ts_dir_fd != ec.ts_fd) {
                    if (ec.ts_direct_vram_ok.swap(0, .acq_rel) != 0) {
                        std.debug.print("VK_TS_ODIRECT direct_vram=0 -> aligned O_DIRECT scratch+memcpy\n", .{});
                    }
                }
            }
            if (!ok) {
                const pbuf = ec.pack_scratch[tid].?[0..part_len];
                if ((part_len & 4095) == 0) {
                    ok = preadAll(ec.ts_dir_fd, pbuf, e.off + part_off);
                }
                if (!ok and ec.ts_dir_fd != ec.ts_fd) ok = preadAll(ec.ts_fd, pbuf, e.off + part_off);
                if (ok) @memcpy(dst, pbuf);
            }
            if (!ok) {
                std.debug.print("FATAL: ternary pack read failed layer={d} eid={d}\n", .{ m.layer, m.eid });
                ec.io_err.store(1, .release);
                return;
            }
            if (ci == 0 and !m.is_stage) {
                const words: u32 = @intCast((local_sl * stride_u) / 4);
                const flags: u32 = (if (is_p1_pool or is_w3) @as(u32, 1 << 29) else 0) |
                    (if (e.two) @as(u32, 1 << 30) else 0) |
                    (if (is_w1 or is_w3) @as(u32, 1 << 31) else 0);
                ec.b_ts_sinfo.asU32()[sl] = words | flags;
            }
            return;
        }
        if (m.chunk_idx == 254) {
            const pbuf = ec.pack_scratch[tid].?;
            const off: u64 = Q2_PACK_HEADER_BYTES + (@as(u64, m.layer) * 256 + m.eid) * @as(u64, ec.q2_pack_rec_stride);
            var ok = false;
            if (ec.q2_pack_odirect) {
                ok = preadAll(ec.q2_pack_dir_fd, pbuf, off);
            }
            if (!ok) ok = preadAll(ec.q2_pack_buf_fd, pbuf, off);
            if (!ok) {
                std.debug.print("FATAL: packed q2 expert pread failed layer={d} eid={d}\n", .{ m.layer, m.eid });
                ec.io_err.store(1, .release);
                return;
            }
            const wdst: []u8 = if (m.is_stage)
                ec.stage_w[sl * ec.w_stride ..][0..ec.w_stride]
            else blk: {
                const wbuf = if (sl >= ec.half_slots) ec.b_w1 else ec.b_w0;
                const local_sl: usize = if (sl >= ec.half_slots) sl - ec.half_slots else sl;
                break :blk wbuf.ptr[local_sl * ec.w_stride ..][0..ec.w_stride];
            };
            const sdst: []u8 = if (m.is_stage)
                ec.stage_s[sl * ec.s_stride ..][0..ec.s_stride]
            else
                ec.b_s.ptr[sl * ec.s_stride ..][0..ec.s_stride];
            @memcpy(wdst, pbuf[0..ec.w_stride]);
            @memcpy(sdst, pbuf[ec.w_stride..][0..ec.s_stride]);
            const gs_bytes = pbuf[ec.w_stride + ec.s_stride ..][0..12];
            const g0: f32 = @bitCast(std.mem.readInt(u32, gs_bytes[0..4], .little));
            const g1: f32 = @bitCast(std.mem.readInt(u32, gs_bytes[4..8], .little));
            const g2: f32 = @bitCast(std.mem.readInt(u32, gs_bytes[8..12], .little));
            if (m.is_stage) {
                ec.stage_gs[sl] = .{ g0, g1, g2 };
            } else {
                ec.b_gs_gate.asF32()[sl] = g0;
                ec.b_gs_up.asF32()[sl] = g1;
                ec.b_gs_down.asF32()[sl] = g2;
            }
            return;
        }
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
        const wdst: []u8 = if (m.is_stage)
            ec.stage_w[sl * ec.w_stride + w_off ..][0..w_len]
        else blk: {
            const wbuf = if (sl >= ec.half_slots) ec.b_w1 else ec.b_w0;
            const local_sl: usize = if (sl >= ec.half_slots) sl - ec.half_slots else sl;
            break :blk wbuf.ptr[local_sl * ec.w_stride + w_off ..][0..w_len];
        };
        const sdst: []u8 = if (m.is_stage)
            ec.stage_s[sl * ec.s_stride + s_off ..][0..s_len]
        else
            ec.b_s.ptr[sl * ec.s_stride + s_off ..][0..s_len];
        const gs_ptr: *f32 = if (m.is_stage) &ec.stage_gs[sl][m.proj_idx] else &gs_buf_vk.asF32()[sl];

        const loc = &ec.proj_locs[(m.layer * 256 + m.eid) * 3 + m.proj_idx];
        if (loc.file_idx < ec.n_shards) {
            const bfd = ec.buf_fds[loc.file_idx];
            if (m.chunk_idx == 255) {
                var ok_s = false;
                if (ec.use_odirect[loc.file_idx]) {
                    ok_s = preadAligned(ec.dir_fds[loc.file_idx], sdst, loc.s_off, ec.worker_scratch[tid].?);
                }
                if (!ok_s) ok_s = preadAll(bfd, sdst, loc.s_off);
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
            }
            const c_len = w_len / ec.io_chunks;
            const c_off = c_len * @as(usize, m.chunk_idx);
            const w_slice = wdst[c_off .. c_off + c_len];
            if (ec.exp_bits != 4) {
                const src_len = (c_len * 4) / @as(usize, ec.exp_bits);
                const w_file_off = loc.w_off + (c_off * 4) / @as(usize, ec.exp_bits);
                const scratch = ec.worker_scratch[tid].?;
                var ok_w = false;
                if (ec.use_odirect[loc.file_idx]) {
                    if (preadAlignedIntoScratch(ec.dir_fds[loc.file_idx], src_len, w_file_off, scratch)) |raw| {
                        if (ec.exp_bits == 2) transcodeFp4ToQ2(w_slice, raw) else transcodeFp4ToQ3(w_slice, raw);
                        ok_w = true;
                    }
                }
                if (!ok_w) {
                    const raw = scratch[0..src_len];
                    if (preadAll(bfd, raw, w_file_off)) {
                        if (ec.exp_bits == 2) transcodeFp4ToQ2(w_slice, raw) else transcodeFp4ToQ3(w_slice, raw);
                        ok_w = true;
                    }
                }
                if (ok_w) return;
                std.debug.print("FATAL: expert q{d} weight pread failed layer={d} eid={d} proj={d} chunk={d}\n", .{ ec.exp_bits, m.layer, m.eid, m.proj_idx, m.chunk_idx });
                ec.io_err.store(1, .release);
                return;
            }
            const w_file_off = loc.w_off + c_off;
            var ok_w = false;
            if (ec.use_odirect[loc.file_idx]) {
                ok_w = preadAligned(ec.dir_fds[loc.file_idx], w_slice, w_file_off, ec.worker_scratch[tid].?);
            }
            if (!ok_w) ok_w = preadAll(bfd, w_slice, w_file_off);
            if (ok_w) return;
            std.debug.print("FATAL: expert weight pread failed layer={d} eid={d} proj={d} chunk={d}\n", .{ m.layer, m.eid, m.proj_idx, m.chunk_idx });
            ec.io_err.store(1, .release);
            return;
        }
        std.debug.print("FATAL: missing expert shard index layer={d} eid={d} proj={d}\n", .{ m.layer, m.eid, m.proj_idx });
        ec.io_err.store(1, .release);
        _ = r;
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
                    if (ec.ple_mode.load(.acquire) != 0) {
                        ec.loadOnePle(r, ec.ple_jobs[idx]);
                    } else {
                        ec.loadOneProj(r, ec.miss_jobs[idx], tid);
                    }
                    _ = ec.done_cnt.fetchAdd(1, .release);
                }
            }
        }
    }

    fn init(a: std.mem.Allocator, vk: *anyopaque, cache_mb: usize, mi: u32, d: u32, exp_bits: u8, ts_stride: u32, all_one_plane: bool) !ExpertCache {
        const gate_w: u32 = (mi * (d / 8)) * @as(u32, exp_bits);
        const up_w: u32 = gate_w;
        const down_w: u32 = (d * (mi / 8)) * @as(u32, exp_bits);
        const w_stride: u32 = if (ts_stride > 0) ts_stride else gate_w + up_w + down_w;
        // All-one-plane pack: every slot is a one-plane record at full stride, spread over W0/W1/W3 like the
        // two-plane pool (three ~2 GB buffers instead of the single ~2 GB W2), and no half-stride pool.
        const w_stride_p1: u32 = if (ts_stride > 0 and !all_one_plane) ts_stride / 2 else 0;
        const gate_s: u32 = mi * (d / 16);
        const up_s: u32 = gate_s;
        const down_s: u32 = d * (mi / 16);
        // Ternary slots keep their scales inside the record; b_s stays a token size.
        const s_stride: u32 = if (ts_stride > 0) 256 else gate_s + up_s + down_s;
        const per_slot: usize = @as(usize, w_stride) + @as(usize, s_stride) + 12;
        const max_per_ssbo: u32 = @intCast((@as(usize, 2040) * 1024 * 1024) / w_stride);
        const max_slots_p2: u32 = if (ts_stride > 0) max_per_ssbo * 3 else max_per_ssbo * 2;

        var slots_p2: u32 = 0;
        var slots_p1: u32 = 0;
        if (ts_stride > 0 and w_stride_p1 > 0 and (w_stride_p1 % 4096) == 0) {
            // Split cache_mb into 89% 2-plane full slots (b_w0 + b_w1 + b_w3, hot experts) and
            // 11% 1-plane half slots (b_w2, matching the model's exact 80/20 slot ratio!).
            const total_bytes: usize = cache_mb * 1024 * 1024;
            const p2_target: usize = (total_bytes * 89) / 100;
            const want_p2: u32 = @intCast(@max(@as(usize, 16), p2_target / per_slot));
            slots_p2 = @min(want_p2, max_slots_p2);
            const used_p2: usize = @as(usize, slots_p2) * per_slot;
            const rem_bytes: usize = if (total_bytes > used_p2) total_bytes - used_p2 else 0;
            const max_p1_ssbo: u32 = @min(@as(u32, 2200), @as(u32, @intCast((@as(usize, 2040) * 1024 * 1024) / w_stride_p1)));
            const per_slot_p1: usize = @as(usize, w_stride_p1) + @as(usize, s_stride) + 12;
            const want_p1: u32 = @intCast(@max(@as(usize, 16), rem_bytes / per_slot_p1));
            slots_p1 = @min(want_p1, max_p1_ssbo);
        } else {
            const want_slots: u32 = @intCast(@max(@as(usize, 16), (cache_mb * 1024 * 1024) / per_slot));
            slots_p2 = @min(want_slots, max_slots_p2);
            slots_p1 = 0;
        }
        const slots: u32 = slots_p2 + slots_p1;
        var p2_w0_end: u32 = (slots_p2 + 1) / 2;
        var p2_w1_end: u32 = slots_p2;
        var w3_slots: u32 = 0;
        if (ts_stride > 0 and slots_p2 > max_per_ssbo * 2) {
            const s0: u32 = (slots_p2 + 2) / 3;
            const s1: u32 = (slots_p2 - s0 + 1) / 2;
            p2_w0_end = s0;
            p2_w1_end = s0 + s1;
            w3_slots = slots_p2 - p2_w1_end;
        }
        const half_slots: u32 = p2_w0_end;
        const w1_slots: u32 = @max(@as(u32, 1), p2_w1_end - p2_w0_end);

        const b_w0 = try VkBuf.alloc(vk, @as(usize, p2_w0_end) * w_stride);
        const b_w1 = try VkBuf.alloc(vk, @as(usize, w1_slots) * w_stride);
        const b_w2 = if (slots_p1 > 0) try VkBuf.alloc(vk, @as(usize, slots_p1) * w_stride_p1) else try VkBuf.alloc(vk, 4096);
        const b_w3 = if (w3_slots > 0) try VkBuf.alloc(vk, @as(usize, w3_slots) * w_stride) else try VkBuf.alloc(vk, 4096);
        const b_s = try VkBuf.alloc(vk, @as(usize, slots) * s_stride);
        const b_gs_gate = try VkBuf.alloc(vk, @as(usize, slots) * 4);
        const b_gs_up = try VkBuf.alloc(vk, @as(usize, slots) * 4);
        const b_gs_down = try VkBuf.alloc(vk, @as(usize, slots) * 4);
        const b_slot_map = try VkBuf.alloc(vk, 257 * 4);
        const b_union = try VkBuf.alloc(vk, 16 * 16);
        const b_union_hit = try VkBuf.alloc(vk, 16 * 16);
        const b_ts_sinfo = try VkBuf.alloc(vk, @as(usize, slots) * 4);
        @memset(b_ts_sinfo.asU32(), 0);
        const b_k2s = try VkBuf.alloc(vk, 41 * 256 * 4);
        const k2s_slice = b_k2s.asI32();
        @memset(k2s_slice, -1);
        const slot_key = try a.alloc(i32, slots);
        const lru_prev = try a.alloc(i32, slots);
        const lru_next = try a.alloc(i32, slots);
        @memset(slot_key, -1);
        for (0..slots) |i| {
            lru_prev[i] = if (i == 0) -1 else @intCast(i - 1);
            lru_next[i] = if (i + 1 == slots) -1 else @intCast(i + 1);
        }
        const ple_cache_keys = try a.alloc(u64, PLE_CACHE_SIZE);
        @memset(ple_cache_keys, std.math.maxInt(u64));
        const ple_cache_vals = try a.alloc(u16, PLE_CACHE_SIZE * 128);
        const emb_cache_vals = try a.alloc(u8, EMB_CACHE_SIZE * @as(usize, d) * 2);
        return .{
            .slots = slots,
            .half_slots = half_slots,
            .p2_w0_end = p2_w0_end,
            .p2_w1_end = p2_w1_end,
            .slots_p2 = slots_p2,
            .exp_bits = exp_bits,
            .w_stride = w_stride,
            .w_stride_p1 = w_stride_p1,
            .s_stride = s_stride,
            .gate_w = gate_w,
            .up_w = up_w,
            .down_w = down_w,
            .gate_s = gate_s,
            .up_s = up_s,
            .down_s = down_s,
            .b_w0 = b_w0,
            .b_w1 = b_w1,
            .b_w2 = b_w2,
            .b_w3 = b_w3,
            .b_s = b_s,
            .b_gs_gate = b_gs_gate,
            .b_gs_up = b_gs_up,
            .b_gs_down = b_gs_down,
            .b_slot_map = b_slot_map,
            .b_union = b_union,
            .b_union_hit = b_union_hit,
            .b_k2s = b_k2s,
            .b_ts_sinfo = b_ts_sinfo,
            .key_to_slot = k2s_slice,
            .slot_key = slot_key,
            .lru_prev = lru_prev,
            .lru_next = lru_next,
            .lru_head = 0,
            .lru_tail = @intCast(slots - 1),
            .ple_cache_keys = ple_cache_keys,
            .ple_cache_vals = ple_cache_vals,
            .emb_cache_vals = emb_cache_vals,
        };
    }

    fn deinit(ec: *ExpertCache, a: std.mem.Allocator) void {
        ec.stopWorkers(a);
        if (ec.ple_cache_keys.len > 0) a.free(ec.ple_cache_keys);
        if (ec.ple_cache_vals.len > 0) a.free(ec.ple_cache_vals);
        if (ec.emb_cache_vals.len > 0) a.free(ec.emb_cache_vals);
        if (ec.ts_dir_fd >= 0 and ec.ts_dir_fd != ec.ts_fd) _ = std.c.close(ec.ts_dir_fd);
        if (ec.ts_fd >= 0) _ = std.c.close(ec.ts_fd);
        ec.ts_fd = -1;
        ec.ts_dir_fd = -1;
        if (ec.ts_ents.len > 0) a.free(ec.ts_ents);
        if (ec.pinned.len > 0) a.free(ec.pinned);
        if (ec.perm_pinned.len > 0) a.free(ec.perm_pinned);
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
            const cu: usize = @intCast(cur);
            var is_prot = (ec.pinned.len > 0 and ec.pinned[cu]) or (ec.perm_pinned.len > 0 and ec.perm_pinned[cu]);
            for (prot) |ps| if (ps == cur) {
                is_prot = true;
                break;
            };
            if (!is_prot) {
                ec.touchLru(cur);
                return cur;
            }
            cur = ec.lru_prev[cu];
        }
        for (0..ec.slots) |i| {
            if (!(ec.perm_pinned.len > 0 and ec.perm_pinned[i])) return @intCast(i);
        }
        return 0;
    }

    fn ageHeat(ec: *ExpertCache, layer: usize) void {
        if (!ec.evict_lfu) return;
        if (layer < ec.heat_here) {
            // Keep MTP layer 40 (~150-256 experts, <5.5% of cache) resident on large caches so
            // single-submit GPU-chained MTP hits ~99%+ without flash stalls or second submits.
            const decay_end: usize = if (ec.slots >= 1024) 40 * 256 else ec.heat.len;
            if (ec.slots >= 2048) {
                // Large cache (45%+ of all experts): 63/64 decay (half-life ~44 steps) preserves
                // true Zipf-hot decode experts across long replies and turns without thrashing.
                for (ec.heat[0..decay_end]) |*x| {
                    if (x.* != 0) x.* -= @max(@as(u32, 1), x.* >> 6);
                }
            } else {
                for (ec.heat[0..decay_end]) |*x| {
                    if (x.* != 0) x.* = @intCast((@as(u64, x.*) * 9) / 10);
                }
            }
        }
        ec.heat_here = layer;
    }

    inline fn bumpHeat(ec: *ExpertCache, layer: usize, key: usize) void {
        if (!ec.evict_lfu) return;
        if (layer == 40) {
            if (ec.slots >= 1024) {
                ec.heat[key] = @as(u32, 1) << 30;
            } else {
                ec.heat[key] +|= (4 << 16);
            }
        } else {
            ec.heat[key] +|= (1 << 16);
        }
    }

    fn evictVictim(ec: *ExpertCache, prot: []const i32) i32 {
        if (!ec.evict_lfu) return ec.evictLru(prot);
        return perf_runtime.pickEvictVictimLfu(ec.slots, ec.slot_key, &ec.heat, ec.pinned, ec.perm_pinned, prot, ec.heat_here);
    }

    fn evictVictimForKey(ec: *ExpertCache, key: usize, prot: []const i32) i32 {
        if (ec.ts_on and ec.slots_p2 < ec.slots) {
            const is_two = ec.ts_ents[key].two;
            const lo: usize = if (is_two) 0 else ec.slots_p2;
            const hi: usize = if (is_two) ec.slots_p2 else ec.slots;
            if (ec.evict_lfu) {
                return perf_runtime.pickEvictVictimLfuRange(lo, hi, ec.slot_key, &ec.heat, ec.pinned, ec.perm_pinned, prot, ec.heat_here);
            }
            var cur = ec.lru_tail;
            while (cur >= 0) {
                const cu: usize = @intCast(cur);
                if (cu >= lo and cu < hi) {
                    var is_prot = (ec.pinned.len > 0 and ec.pinned[cu]) or (ec.perm_pinned.len > 0 and ec.perm_pinned[cu]);
                    for (prot) |ps| if (ps == cur) {
                        is_prot = true;
                        break;
                    };
                    if (!is_prot) {
                        ec.touchLru(cur);
                        return cur;
                    }
                }
                cur = ec.lru_prev[cu];
            }
            return @intCast(lo);
        }
        return ec.evictVictim(prot);
    }

    inline fn enqueueExpertChunks(ec: *ExpertCache, layer: usize, eid: u32, pslot: usize, is_stage: bool, ts_chunks: u8, n_jobs: *usize) void {
        if (ec.ts_on) {
            const nc: u8 = @max(@as(u8, 1), @min(@as(u8, 4), ts_chunks));
            for (0..nc) |ci| {
                ec.miss_jobs[n_jobs.*] = .{
                    .layer = layer,
                    .eid = eid,
                    .pslot = pslot,
                    .proj_idx = @intCast(ci | (@as(usize, nc) << 4)),
                    .chunk_idx = 253,
                    .is_stage = is_stage,
                };
                n_jobs.* += 1;
            }
            return;
        }
        if (ec.q2_pack_buf_fd >= 0 and layer < ec.q2_pack_layers) {
            ec.miss_jobs[n_jobs.*] = .{ .layer = layer, .eid = eid, .pslot = pslot, .proj_idx = 0, .chunk_idx = 254, .is_stage = is_stage };
            n_jobs.* += 1;
            return;
        }
        inline for (0..3) |pidx| {
            for (0..ec.io_chunks) |cidx| {
                ec.miss_jobs[n_jobs.*] = .{ .layer = layer, .eid = eid, .pslot = pslot, .proj_idx = pidx, .chunk_idx = @intCast(cidx), .is_stage = is_stage };
                n_jobs.* += 1;
            }
            ec.miss_jobs[n_jobs.*] = .{ .layer = layer, .eid = eid, .pslot = pslot, .proj_idx = pidx, .chunk_idx = 255, .is_stage = is_stage };
            n_jobs.* += 1;
        }
    }

    inline fn enqueueExpert(ec: *ExpertCache, layer: usize, eid: u32, pslot: usize, is_stage: bool, n_jobs: *usize) void {
        ec.enqueueExpertChunks(layer, eid, pslot, is_stage, 2, n_jobs);
    }

    fn demand8(ec: *ExpertCache, r: *reader_mod.Reader, layer: usize, picks: []const u32) !void {
        if (ec.bg_active) ec.waitBgPrefetch(r);
        ec.ageHeat(layer);
        var protected: [16]i32 = @splat(-1);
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
        for (picks, 0..) |eid, i| {
            const key: usize = layer * 256 + eid;
            var pslot = protected[i];
            if (pslot < 0) {
                var st_idx: ?usize = null;
                for (0..ec.stage_count) |si| {
                    if (ec.stage_key[si] == @as(i32, @intCast(key))) {
                        st_idx = si;
                        break;
                    }
                }
                pslot = ec.evictVictimForKey(key, protected[0..picks.len]);
                const psu: usize = @intCast(pslot);
                if (ec.slot_key[psu] >= 0) {
                    ec.key_to_slot[@intCast(ec.slot_key[psu])] = -1;
                }
                ec.slot_key[psu] = @intCast(key);
                ec.key_to_slot[key] = pslot;
                protected[i] = pslot;
                if (st_idx) |si| {
                    const is_p1_pool = (ec.slots_p2 < ec.slots and psu >= ec.slots_p2);
                    const is_w3 = !is_p1_pool and (psu >= ec.p2_w1_end);
                    const is_w1 = !is_p1_pool and !is_w3 and (psu >= ec.p2_w0_end);
                    const wbuf = if (is_p1_pool) ec.b_w2 else if (is_w3) ec.b_w3 else if (is_w1) ec.b_w1 else ec.b_w0;
                    const local_sl: usize = if (is_p1_pool) psu - ec.slots_p2 else if (is_w3) psu - ec.p2_w1_end else if (is_w1) psu - ec.p2_w0_end else psu;
                    const stride_u: usize = if (is_p1_pool) ec.w_stride_p1 else ec.w_stride;
                    @memcpy(wbuf.ptr[local_sl * stride_u ..][0..stride_u], ec.stage_w[si * ec.w_stride ..][0..stride_u]);
                    @memcpy(ec.b_s.ptr[psu * ec.s_stride ..][0..ec.s_stride], ec.stage_s[si * ec.s_stride ..][0..ec.s_stride]);
                    ec.b_gs_gate.asF32()[psu] = ec.stage_gs[si][0];
                    ec.b_gs_up.asF32()[psu] = ec.stage_gs[si][1];
                    ec.b_gs_down.asF32()[psu] = ec.stage_gs[si][2];
                    ec.stage_key[si] = -1;
                    ec.hits += 1;
                } else {
                    ec.misses += 1;
                    ec.loads += 1;
                    ec.enqueueExpert(layer, eid, psu, false, &n_jobs);
                }
            }
            smap[eid] = @intCast(pslot);
            ec.bumpHeat(layer, key);
            ec.heat_total[key] +|= 1;
        }
        ec.stage_count = 0;
        try ec.runJobs(r, n_jobs);
    }

    fn demandUnionM2(ec: *ExpertCache, r: *reader_mod.Reader, layer: usize, picks0: []const u32, picks1: []const u32) !usize {
        if (ec.bg_active) ec.waitBgPrefetch(r);
        ec.ageHeat(layer);
        var uniq_eids: [16]u32 = undefined;
        var uniq_s0: [16]u32 = @splat(0xffffffff);
        var uniq_s1: [16]u32 = @splat(0xffffffff);
        var n_uniq: usize = 0;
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
            if (!found) {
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
        const smap = ec.b_slot_map.asU32();
        const umap = ec.b_union.asU32();
        var n_jobs: usize = 0;
        var n_miss_est: usize = 0;
        for (0..n_uniq) |i| if (protected[i] < 0) {
            n_miss_est += 1;
        };
        const ts_chunks: u8 = if (n_miss_est == 1) 3 else 2;
        for (uniq_eids[0..n_uniq], 0..) |eid, i| {
            const key: usize = layer * 256 + eid;
            var pslot = protected[i];
            if (pslot < 0) {
                pslot = ec.evictVictimForKey(key, protected[0..n_uniq]);
                const psu: usize = @intCast(pslot);
                if (ec.slot_key[psu] >= 0) {
                    ec.key_to_slot[@intCast(ec.slot_key[psu])] = -1;
                }
                ec.slot_key[psu] = @intCast(key);
                ec.key_to_slot[key] = pslot;
                protected[i] = pslot;
                ec.misses += 1;
                ec.loads += 1;
                ec.enqueueExpertChunks(layer, eid, psu, false, ts_chunks, &n_jobs);
            }
            smap[eid] = @intCast(pslot);
            umap[i * 4 + 0] = @intCast(pslot);
            umap[i * 4 + 1] = uniq_s0[i];
            umap[i * 4 + 2] = uniq_s1[i];
            umap[i * 4 + 3] = 0;
            ec.bumpHeat(layer, key);
            ec.heat_total[key] +|= 1;
        }
        for (0..n_uniq) |i| ec.last_protected_m2[i] = protected[i];
        ec.last_protected_m2_cnt = n_uniq;
        ec.stage_count = 0;
        try ec.runJobs(r, n_jobs);
        return n_uniq;
    }

    const SplitPlan = struct { n_hit: usize, n_miss: usize, n_jobs: usize };

    /// Partition layer's unique experts into hits (b_union_hit) and misses (b_union) without issuing I/O yet,
    /// so the GPU can execute all hit experts + shared expert while CPU threads read misses from flash!
    fn planUnionM2Split(ec: *ExpertCache, layer: usize, picks0: []const u32, picks1: []const u32) SplitPlan {
        ec.ageHeat(layer);
        var uniq_eids: [16]u32 = undefined;
        var uniq_s0: [16]u32 = @splat(0xffffffff);
        var uniq_s1: [16]u32 = @splat(0xffffffff);
        var n_uniq: usize = 0;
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
            if (!found) {
                uniq_eids[n_uniq] = eid;
                uniq_s1[n_uniq] = @intCast(si);
                n_uniq += 1;
            }
        }
        var protected: [16]i32 = @splat(-1);
        var n_hit: usize = 0;
        var n_miss: usize = 0;
        for (uniq_eids[0..n_uniq], 0..) |eid, i| {
            const key: usize = layer * 256 + eid;
            const s = ec.key_to_slot[key];
            if (s >= 0) {
                protected[i] = s;
                ec.touchLru(s);
                ec.hits += 1;
                n_hit += 1;
            } else {
                n_miss += 1;
            }
        }
        const smap = ec.b_slot_map.asU32();
        const u_hit = ec.b_union_hit.asU32();
        const u_miss = ec.b_union.asU32();
        const ts_chunks: u8 = if (n_miss == 1) 4 else 2;
        var n_jobs: usize = 0;
        var hi_i: usize = 0;
        var mi_i: usize = 0;
        for (uniq_eids[0..n_uniq], 0..) |eid, i| {
            const key: usize = layer * 256 + eid;
            var pslot = protected[i];
            if (pslot >= 0) {
                smap[eid] = @intCast(pslot);
                u_hit[hi_i * 4 + 0] = @intCast(pslot);
                u_hit[hi_i * 4 + 1] = uniq_s0[i];
                u_hit[hi_i * 4 + 2] = uniq_s1[i];
                u_hit[hi_i * 4 + 3] = 0;
                hi_i += 1;
            } else {
                pslot = ec.evictVictimForKey(key, protected[0..n_uniq]);
                const psu: usize = @intCast(pslot);
                if (ec.slot_key[psu] >= 0) {
                    ec.key_to_slot[@intCast(ec.slot_key[psu])] = -1;
                }
                ec.slot_key[psu] = @intCast(key);
                ec.key_to_slot[key] = pslot;
                protected[i] = pslot;
                ec.misses += 1;
                ec.loads += 1;
                ec.enqueueExpertChunks(layer, eid, psu, false, ts_chunks, &n_jobs);
                smap[eid] = @intCast(pslot);
                u_miss[mi_i * 4 + 0] = @intCast(pslot);
                u_miss[mi_i * 4 + 1] = uniq_s0[i];
                u_miss[mi_i * 4 + 2] = uniq_s1[i];
                u_miss[mi_i * 4 + 3] = 0;
                mi_i += 1;
            }
            ec.bumpHeat(layer, key);
            ec.heat_total[key] +|= 1;
        }
        for (0..n_uniq) |i| ec.last_protected_m2[i] = protected[i];
        ec.last_protected_m2_cnt = n_uniq;
        ec.stage_count = 0;
        return .{ .n_hit = hi_i, .n_miss = mi_i, .n_jobs = n_jobs };
    }

    const BgOverlapState = struct {
        uniq_eids: [16]u32 = undefined,
        uniq_s0: [16]u32 = @splat(0xffffffff),
        uniq_s1: [16]u32 = @splat(0xffffffff),
        protected: [16]i32 = @splat(-1),
        phase1_mask: u16 = 0,
        n_uniq: usize = 0,
        n_hit: usize = 0,
        n_rem: usize = 0,
    };

    /// Phase 1 when background prefetch is still running: gather already-resident hits into b_union_hit
    /// so cmd_aux can start on the GPU immediately while waitBgPrefetch finishes on the host!
    fn planUnionM2HitsOnly(ec: *ExpertCache, layer: usize, picks0: []const u32, picks1: []const u32) BgOverlapState {
        ec.ageHeat(layer);
        var st: BgOverlapState = .{};
        for (picks0, 0..) |eid, si| {
            st.uniq_eids[st.n_uniq] = eid;
            st.uniq_s0[st.n_uniq] = @intCast(si);
            st.n_uniq += 1;
        }
        for (picks1, 0..) |eid, si| {
            var found = false;
            for (st.uniq_eids[0..st.n_uniq], 0..) |u, ui| {
                if (u == eid) {
                    st.uniq_s1[ui] = @intCast(si);
                    found = true;
                    break;
                }
            }
            if (!found) {
                st.uniq_eids[st.n_uniq] = eid;
                st.uniq_s1[st.n_uniq] = @intCast(si);
                st.n_uniq += 1;
            }
        }
        const smap = ec.b_slot_map.asU32();
        const u_hit = ec.b_union_hit.asU32();
        for (st.uniq_eids[0..st.n_uniq], 0..) |eid, i| {
            const key: usize = layer * 256 + eid;
            const s = ec.key_to_slot[key];
            if (s >= 0) {
                st.protected[i] = s;
                st.phase1_mask |= (@as(u16, 1) << @intCast(i));
                ec.touchLru(s);
                ec.hits += 1;
                smap[eid] = @intCast(s);
                u_hit[st.n_hit * 4 + 0] = @intCast(s);
                u_hit[st.n_hit * 4 + 1] = st.uniq_s0[i];
                u_hit[st.n_hit * 4 + 2] = st.uniq_s1[i];
                u_hit[st.n_hit * 4 + 3] = 0;
                st.n_hit += 1;
                if (ec.evict_lfu) ec.heat[key] +|= (if (layer == 40) @as(u32, 4 << 16) else @as(u32, 1 << 16));
                ec.heat_total[key] +|= 1;
            } else {
                st.n_rem += 1;
            }
        }
        if (st.n_rem == 0) {
            for (0..st.n_uniq) |i| ec.last_protected_m2[i] = st.protected[i];
            ec.last_protected_m2_cnt = st.n_uniq;
            ec.stage_count = 0;
        }
        return st;
    }

    /// Phase 2 after waitBgPrefetch completes: any experts just loaded by background prefetch become hits
    /// (zero UFS I/O!) and only true misses enqueue runJobs, all emitted into b_union for the main cmd!
    fn planUnionM2FinishMisses(ec: *ExpertCache, layer: usize, st: *BgOverlapState) SplitPlan {
        var n_true_miss: usize = 0;
        for (st.uniq_eids[0..st.n_uniq], 0..) |eid, i| {
            if ((st.phase1_mask & (@as(u16, 1) << @intCast(i))) != 0) continue;
            const key: usize = layer * 256 + eid;
            const s = ec.key_to_slot[key];
            if (s >= 0) {
                st.protected[i] = s;
                ec.touchLru(s);
                ec.hits += 1;
            } else {
                n_true_miss += 1;
            }
        }
        const smap = ec.b_slot_map.asU32();
        const u_miss = ec.b_union.asU32();
        const ts_chunks: u8 = if (n_true_miss == 1) 4 else 2;
        var n_jobs: usize = 0;
        var mi_i: usize = 0;
        for (st.uniq_eids[0..st.n_uniq], 0..) |eid, i| {
            if ((st.phase1_mask & (@as(u16, 1) << @intCast(i))) != 0) continue;
            const key: usize = layer * 256 + eid;
            var pslot = st.protected[i];
            if (pslot < 0) {
                pslot = ec.evictVictimForKey(key, st.protected[0..st.n_uniq]);
                const psu: usize = @intCast(pslot);
                if (ec.slot_key[psu] >= 0) {
                    ec.key_to_slot[@intCast(ec.slot_key[psu])] = -1;
                }
                ec.slot_key[psu] = @intCast(key);
                ec.key_to_slot[key] = pslot;
                st.protected[i] = pslot;
                ec.misses += 1;
                ec.loads += 1;
                ec.enqueueExpertChunks(layer, eid, psu, false, ts_chunks, &n_jobs);
            }
            smap[eid] = @intCast(pslot);
            u_miss[mi_i * 4 + 0] = @intCast(pslot);
            u_miss[mi_i * 4 + 1] = st.uniq_s0[i];
            u_miss[mi_i * 4 + 2] = st.uniq_s1[i];
            u_miss[mi_i * 4 + 3] = 0;
            mi_i += 1;
            ec.bumpHeat(layer, key);
            ec.heat_total[key] +|= 1;
        }
        for (0..st.n_uniq) |i| ec.last_protected_m2[i] = st.protected[i];
        ec.last_protected_m2_cnt = st.n_uniq;
        ec.stage_count = 0;
        return .{ .n_hit = st.n_hit, .n_miss = mi_i, .n_jobs = n_jobs };
    }

    /// Partition M <= 4 tokens' unique experts into hit tiles (b_tiles_hit, b_pairs_hit) and miss tiles
    /// (b_tiles_miss, b_pairs_miss) for batched ternary MoE (moe_ptq_*_mb) with Hit-First Async Overlap!
    fn planUnionMbSplit(
        ec: *ExpertCache,
        layer: usize,
        picks_all: []const u32,
        n_tok: u32,
        tk: u32,
        pick_stride_u32: usize,
        b_tiles_hit: VkBuf,
        b_pairs_hit: VkBuf,
        b_tiles_miss: VkBuf,
        b_pairs_miss: VkBuf,
    ) SplitPlan {
        ec.ageHeat(layer);
        var uniq_eids: [32]u32 = undefined;
        var uniq_cnt: [32]u8 = @splat(0);
        var uniq_tok: [32][4]u32 = undefined;
        var uniq_row: [32][4]u32 = undefined;
        var n_uniq: usize = 0;

        for (0..n_tok) |t| {
            const pb = t * pick_stride_u32;
            for (0..tk) |si| {
                const eid = picks_all[pb + si];
                const out_row: u32 = @intCast(t * tk + si);
                var found: ?usize = null;
                for (0..n_uniq) |ui| {
                    if (uniq_eids[ui] == eid) {
                        found = ui;
                        break;
                    }
                }
                const ui = found orelse blk: {
                    const idx = n_uniq;
                    uniq_eids[idx] = eid;
                    uniq_cnt[idx] = 0;
                    n_uniq += 1;
                    break :blk idx;
                };
                const c_idx = uniq_cnt[ui];
                if (c_idx < 4) {
                    uniq_tok[ui][c_idx] = @intCast(t);
                    uniq_row[ui][c_idx] = out_row;
                    uniq_cnt[ui] = c_idx + 1;
                }
            }
        }

        var protected: [32]i32 = @splat(-1);
        var n_miss: usize = 0;
        for (uniq_eids[0..n_uniq], 0..) |eid, i| {
            const key: usize = layer * 256 + eid;
            const s = ec.key_to_slot[key];
            if (s >= 0) {
                protected[i] = s;
                ec.touchLru(s);
                ec.hits += 1;
            } else {
                n_miss += 1;
            }
        }

        const smap = ec.b_slot_map.asU32();
        const th = b_tiles_hit.asU32();
        const ph = b_pairs_hit.asU32();
        const tm = b_tiles_miss.asU32();
        const pm = b_pairs_miss.asU32();
        const ts_chunks: u8 = if (n_miss == 1) 4 else 2;
        var n_jobs: usize = 0;
        var h_tiles: usize = 0;
        var h_pairs: usize = 0;
        var m_tiles: usize = 0;
        var m_pairs: usize = 0;

        for (uniq_eids[0..n_uniq], 0..) |eid, i| {
            const key: usize = layer * 256 + eid;
            var pslot = protected[i];
            const cnt: usize = uniq_cnt[i];
            if (pslot >= 0) {
                smap[eid] = @intCast(pslot);
                th[h_tiles * 4 + 0] = @intCast(pslot);
                th[h_tiles * 4 + 1] = @intCast(h_pairs);
                th[h_tiles * 4 + 2] = @intCast(cnt);
                th[h_tiles * 4 + 3] = 0;
                for (0..cnt) |ci| {
                    ph[(h_pairs + ci) * 2 + 0] = uniq_tok[i][ci];
                    ph[(h_pairs + ci) * 2 + 1] = uniq_row[i][ci];
                }
                h_tiles += 1;
                h_pairs += cnt;
            } else {
                pslot = ec.evictVictimForKey(key, protected[0..n_uniq]);
                const psu: usize = @intCast(pslot);
                if (ec.slot_key[psu] >= 0) {
                    ec.key_to_slot[@intCast(ec.slot_key[psu])] = -1;
                }
                ec.slot_key[psu] = @intCast(key);
                ec.key_to_slot[key] = pslot;
                protected[i] = pslot;
                ec.misses += 1;
                ec.loads += 1;
                ec.enqueueExpertChunks(layer, eid, psu, false, ts_chunks, &n_jobs);
                smap[eid] = @intCast(pslot);
                tm[m_tiles * 4 + 0] = @intCast(pslot);
                tm[m_tiles * 4 + 1] = @intCast(m_pairs);
                tm[m_tiles * 4 + 2] = @intCast(cnt);
                tm[m_tiles * 4 + 3] = 0;
                for (0..cnt) |ci| {
                    pm[(m_pairs + ci) * 2 + 0] = uniq_tok[i][ci];
                    pm[(m_pairs + ci) * 2 + 1] = uniq_row[i][ci];
                }
                m_tiles += 1;
                m_pairs += cnt;
            }
            if (ec.evict_lfu) ec.heat[key] +|= @as(u32, @intCast(cnt)) << 16;
            ec.heat_total[key] +|= cnt;
        }
        ec.last_protected_m2_cnt = 0;
        ec.stage_count = 0;
        return .{ .n_hit = h_tiles, .n_miss = m_tiles, .n_jobs = n_jobs };
    }

    // Chunked prefill: makes every expert in `eids` (one layer, unique ids) resident at the same time and
    // pins its slot until unpin(). `counts[eid]` is how many tokens of the chunk picked it (heat only).
    // Reads go out in batches that fit miss_jobs, so one call can load the whole layer union.
    fn demandChunk(ec: *ExpertCache, r: *reader_mod.Reader, layer: usize, eids: []const u32, counts: []const u16, pin_list: []i32) !usize {
        if (ec.bg_active) ec.waitBgPrefetch(r);
        ec.ageHeat(layer);
        ec.stage_count = 0;
        var n_pin: usize = 0;
        errdefer ec.unpin(pin_list[0..n_pin]);
        for (eids) |eid| {
            const key: usize = layer * 256 + eid;
            const s = ec.key_to_slot[key];
            if (s >= 0) {
                ec.pinned[@intCast(s)] = true;
                pin_list[n_pin] = s;
                n_pin += 1;
                ec.touchLru(s);
                ec.hits += 1;
            }
        }
        const per_exp: usize = if (ec.ts_on) 2 else if (ec.q2_pack_buf_fd >= 0 and layer < ec.q2_pack_layers) 1 else 3 * (ec.io_chunks + 1);
        const max_batch: usize = ec.miss_jobs.len / per_exp;
        var n_jobs: usize = 0;
        var in_batch: usize = 0;
        for (eids) |eid| {
            const key: usize = layer * 256 + eid;
            // Cap prefill heat boost so prompt-only experts don't evict hot decode working set on multi-turn chats.
            if (ec.evict_lfu) ec.heat[key] +|= @as(u32, @min(counts[eid], @as(u16, 2))) << 14;
            ec.heat_total[key] +|= counts[eid];
            if (ec.key_to_slot[key] >= 0) continue;
            const pslot = ec.evictVictimForKey(key, &.{});
            const psu: usize = @intCast(pslot);
            if (ec.pinned[psu] or (ec.perm_pinned.len > 0 and ec.perm_pinned[psu])) return error.ExpertCacheTooSmall;
            if (ec.slot_key[psu] >= 0) {
                ec.key_to_slot[@intCast(ec.slot_key[psu])] = -1;
            }
            ec.slot_key[psu] = @intCast(key);
            ec.key_to_slot[key] = pslot;
            ec.pinned[psu] = true;
            pin_list[n_pin] = pslot;
            n_pin += 1;
            ec.misses += 1;
            ec.loads += 1;
            ec.enqueueExpert(layer, eid, psu, false, &n_jobs);
            in_batch += 1;
            if (in_batch == max_batch) {
                try ec.runJobs(r, n_jobs);
                n_jobs = 0;
                in_batch = 0;
            }
        }
        try ec.runJobs(r, n_jobs);
        return n_pin;
    }

    fn unpin(ec: *ExpertCache, pin_list: []const i32) void {
        for (pin_list) |s| ec.pinned[@intCast(s)] = false;
    }

    fn finishBgPrefetch(ec: *ExpertCache) void {
        if (!ec.bg_active) return;
        ec.job_state.store((@as(u64, ec.bg_gen) << 32) | 0xFFFF_FFFF, .release);
        const ok = (ec.io_err.load(.acquire) == 0);
        if (ok) {
            for (0..ec.bg_pf_cnt) |i| {
                const key = ec.bg_pf_keys[i];
                const pslot = ec.bg_pf_slots[i];
                const psu: usize = @intCast(pslot);
                ec.slot_key[psu] = @intCast(key);
                ec.key_to_slot[key] = pslot;
                ec.touchLru(pslot);
                if (ec.evict_lfu) ec.heat[key] +|= (1 << 14);
            }
        }
        ec.bg_active = false;
        ec.bg_pf_cnt = 0;
        ec.bg_n_jobs = 0;
    }

    fn waitBgPrefetch(ec: *ExpertCache, r: *reader_mod.Reader) void {
        if (!ec.bg_active) return;
        const g = ec.bg_gen;
        const nj32: u32 = @intCast(ec.bg_n_jobs);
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
        while (ec.done_cnt.load(.acquire) < ec.bg_n_jobs) {
            std.atomic.spinLoopHint();
        }
        ec.finishBgPrefetch();
    }

    fn pollBgPrefetch(ec: *ExpertCache) bool {
        if (!ec.bg_active) return false;
        if (ec.done_cnt.load(.acquire) >= ec.bg_n_jobs) {
            ec.finishBgPrefetch();
            return false;
        }
        return true;
    }

    const PrefetchPlan = struct {
        pf_eids: [8]u32 = undefined,
        pf_slots: [8]i32 = undefined,
        n_enq: usize = 0,
        has_shared: bool = false,
    };

    /// Pure read-only prefetch planner: selects up to max_pf missing experts for `next_layer`
    /// that pass `pf_guard`, returning exact count + whether any shared-token pick missed.
    fn planPrefetchNextM2(ec: *ExpertCache, next_layer: usize, pf0: []const u32, pf1: []const u32, max_pf: usize, pf_guard: bool, shared_only: bool) PrefetchPlan {
        var out: PrefetchPlan = .{};
        if (max_pf == 0) return out;
        if (ec.bg_active) {
            if (ec.pollBgPrefetch()) return out;
        }
        var pf_prot: [32]i32 = @splat(-1);
        var pcnt: usize = ec.last_protected_m2_cnt;
        for (0..pcnt) |i| pf_prot[i] = ec.last_protected_m2[i];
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
        const n_shared = nc;
        if (!shared_only) {
            const mlen = @max(pf0.len, pf1.len);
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
        }
        var sel_eids: [8]u32 = undefined;
        var sel_shared: [8]bool = @splat(false);
        var n_sel: usize = 0;
        const cap_pf = @min(max_pf, 8);
        for (cands[0..nc], 0..) |eid, ci| {
            if (n_sel >= cap_pf or eid >= 256) break;
            const key: usize = next_layer * 256 + eid;
            if (ec.key_to_slot[key] >= 0) continue;
            sel_eids[n_sel] = eid;
            sel_shared[n_sel] = (ci < n_shared);
            n_sel += 1;
        }
        if (n_sel == 0) return out;

        // Pick victims first; when pf_guard is on, never evict a hot active expert (heat >= 1<<16)
        // for a low-confidence single-token prefetch guess (<45% accurate), preventing warm-cache thrashing!
        for (sel_eids[0..n_sel], 0..) |eid, si| {
            const key: usize = next_layer * 256 + eid;
            const pslot = ec.evictVictimForKey(key, pf_prot[0..pcnt]);
            const psu: usize = @intCast(pslot);
            if (pf_guard and !sel_shared[si] and ec.evict_lfu and ec.slot_key[psu] >= 0) {
                const vheat = ec.heat[@intCast(ec.slot_key[psu])];
                if (vheat >= (@as(u32, 1) << 16)) continue;
            }
            out.pf_eids[out.n_enq] = eid;
            out.pf_slots[out.n_enq] = pslot;
            if (sel_shared[si]) out.has_shared = true;
            out.n_enq += 1;
            if (pcnt < 32) {
                pf_prot[pcnt] = pslot;
                pcnt += 1;
            }
        }
        return out;
    }

    /// Launch non-blocking background flash reads for a pre-validated PrefetchPlan.
    /// Returns immediately (~2 us) without blocking the main thread or GPU wait!
    fn launchPrefetchPlan(ec: *ExpertCache, r: *reader_mod.Reader, next_layer: usize, plan: *const PrefetchPlan, async_bg: bool) void {
        if (plan.n_enq == 0) return;
        const n_enq = plan.n_enq;
        const ts_chunks: u8 = if (n_enq == 1) 3 else 2;
        var n_jobs: usize = 0;
        const use_async = async_bg and ec.n_bg > 0;
        for (0..n_enq) |si| {
            const eid = plan.pf_eids[si];
            const pslot = plan.pf_slots[si];
            const key: usize = next_layer * 256 + eid;
            const psu: usize = @intCast(pslot);
            if (ec.slot_key[psu] >= 0) {
                ec.key_to_slot[@intCast(ec.slot_key[psu])] = -1;
            }
            if (use_async) {
                // Keep slot unpublished until pread finishes so GPU/chaining can never observe partial data.
                ec.slot_key[psu] = -1;
                ec.bg_pf_keys[si] = key;
                ec.bg_pf_slots[si] = pslot;
            } else {
                ec.slot_key[psu] = @intCast(key);
                ec.key_to_slot[key] = pslot;
                ec.touchLru(pslot);
                if (ec.evict_lfu) ec.heat[key] +|= (1 << 14);
            }
            ec.enqueueExpertChunks(next_layer, eid, psu, false, ts_chunks, &n_jobs);
            ec.loads += 1;
        }
        if (use_async) {
            ec.io_err.store(0, .release);
            ec.cur_gen +%= 1;
            if (ec.cur_gen == 0) ec.cur_gen = 1;
            const g = ec.cur_gen;
            ec.bg_gen = g;
            ec.bg_n_jobs = n_jobs;
            ec.bg_pf_cnt = n_enq;
            ec.bg_active = true;
            ec.n_jobs.store(@intCast(n_jobs), .release);
            ec.done_cnt.store(0, .release);
            ec.job_state.store((@as(u64, g) << 32) | 0, .release);
            ec.gen.store(g, .release);
            futexWakeAll(&ec.gen);
        } else {
            ec.runJobs(r, n_jobs) catch {};
        }
    }

    fn runJobs(ec: *ExpertCache, r: *reader_mod.Reader, n_jobs: usize) !void {
        if (ec.bg_active) ec.waitBgPrefetch(r);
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

    inline fn pleCacheSlot(pid: usize) usize {
        return (@as(u64, pid) *% 0x9e3779b97f4a7c15) >> (64 - 14);
    }

    fn loadOnePle(ec: *ExpertCache, r: *reader_mod.Reader, j: PleJob) void {
        const dst = j.dst[0..j.head_w];
        lookupPleRow(r, "model.language_model.layers.1.ple.ple_embedding.ngram_embedding", j.pid, dst, j.info) catch {
            ec.io_err.store(1, .release);
            return;
        };
        if (j.cache_idx < PLE_CACHE_SIZE and ec.ple_cache_vals.len >= PLE_CACHE_SIZE * 128 and j.head_w <= 128) {
            @memcpy(ec.ple_cache_vals[j.cache_idx * 128 ..][0..j.head_w], dst);
            ec.ple_cache_keys[j.cache_idx] = j.pid;
        }
    }

    /// Cached + 8-thread parallel Layer-1 PLE lookup for a token pair (32 rows).
    /// Hits copy from 4 MB in-process cache in ~50 ns; cold misses run at UFS queue depth 8 across worker threads!
    fn lookupPlePairCached(
        ec: *ExpertCache,
        r: *reader_mod.Reader,
        ple_ids0: []const usize,
        ple_ids1: []const usize,
        ple_dst0: []u16,
        ple_dst1: []u16,
        head_w: usize,
        info: ple_decode.PleInfo,
    ) !void {
        var n_miss: usize = 0;
        const can_cache = (ec.ple_cache_keys.len == PLE_CACHE_SIZE and ec.ple_cache_vals.len >= PLE_CACHE_SIZE * 128 and head_w <= 128);
        const addRow = struct {
            fn f(cache: *ExpertCache, pid: usize, dst: []u16, hw: usize, pinfo: ple_decode.PleInfo, cc: bool, nm: *usize) void {
                if (cc) {
                    const ci = pleCacheSlot(pid);
                    if (cache.ple_cache_keys[ci] == pid) {
                        @memcpy(dst, cache.ple_cache_vals[ci * 128 ..][0..hw]);
                        return;
                    }
                    // Deduplicate cache_idx within the same batch so two threads never write the same slot.
                    var write_ci: usize = ci;
                    for (0..nm.*) |prev| {
                        if (cache.ple_jobs[prev].cache_idx == ci) {
                            write_ci = std.math.maxInt(usize);
                            break;
                        }
                    }
                    cache.ple_jobs[nm.*] = .{ .pid = pid, .dst = dst.ptr, .head_w = hw, .cache_idx = write_ci, .info = pinfo };
                    nm.* += 1;
                } else {
                    cache.ple_jobs[nm.*] = .{ .pid = pid, .dst = dst.ptr, .head_w = hw, .cache_idx = std.math.maxInt(usize), .info = pinfo };
                    nm.* += 1;
                }
            }
        }.f;
        for (ple_ids0, 0..) |pid, j| addRow(ec, pid, ple_dst0[j * head_w ..][0..head_w], head_w, info, can_cache, &n_miss);
        for (ple_ids1, 0..) |pid, j| addRow(ec, pid, ple_dst1[j * head_w ..][0..head_w], head_w, info, can_cache, &n_miss);
        if (n_miss == 0) return;

        if (ec.bg_active) ec.waitBgPrefetch(r);
        ec.io_err.store(0, .release);
        if (ec.n_bg == 0 or n_miss == 1) {
            for (0..n_miss) |i| ec.loadOnePle(r, ec.ple_jobs[i]);
            if (ec.io_err.load(.acquire) != 0) return error.ExpertReadFailed;
            return;
        }
        const nj32: u32 = @intCast(n_miss);
        ec.cur_gen +%= 1;
        if (ec.cur_gen == 0) ec.cur_gen = 1;
        const g = ec.cur_gen;
        ec.ple_mode.store(1, .release);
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
                ec.loadOnePle(r, ec.ple_jobs[idx]);
                _ = ec.done_cnt.fetchAdd(1, .release);
            }
        }
        while (ec.done_cnt.load(.acquire) < n_miss) {
            std.atomic.spinLoopHint();
        }
        ec.job_state.store((@as(u64, g) << 32) | 0xFFFF_FFFF, .release);
        ec.ple_mode.store(0, .release);
        if (ec.io_err.load(.acquire) != 0) return error.ExpertReadFailed;
    }

    fn lookupEmbCached(ec: *ExpertCache, r: *reader_mod.Reader, tok: u32, d_bytes: usize, fallback_buf: []u8) ![]const u8 {
        if (ec.emb_cache_vals.len >= EMB_CACHE_SIZE * d_bytes) {
            const idx: usize = (@as(u64, tok) *% 0x9e3779b97f4a7c15) >> (64 - 10);
            const slot = ec.emb_cache_vals[idx * d_bytes ..][0..d_bytes];
            if (ec.emb_cache_keys[idx] == tok) return slot;
            const raw = try tensor_bytes.slice(r, "model.language_model.embed_tokens.weight", @as(usize, tok) * d_bytes, d_bytes, slot);
            if (raw.ptr != slot.ptr) @memcpy(slot, raw);
            ec.emb_cache_keys[idx] = tok;
            return slot;
        }
        return try tensor_bytes.slice(r, "model.language_model.embed_tokens.weight", @as(usize, tok) * d_bytes, d_bytes, fallback_buf);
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
            if (ec.key_to_slot[key] >= 0) continue;
            var dup = false;
            for (0..ec.stage_count) |si| if (ec.stage_key[si] == @as(i32, @intCast(key))) {
                dup = true;
                break;
            };
            if (dup) continue;
            const si = ec.stage_count;
            ec.stage_key[si] = @intCast(key);
            ec.stage_count += 1;
            ec.loads += 1;
            ec.enqueueExpert(next_layer, eid, si, true, &n_jobs);
        }
        ec.runJobs(r, n_jobs) catch {
            ec.stage_count = 0;
        };
    }
};

fn nowNs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

const LayerSets = struct {
    layer_idx: u32 = 0,
    is_linear: bool,
    has_ple: bool,
    s_ple_key: i32 = -1,
    s_ple_val: i32 = -1,
    s_ple_gate: i32 = -1,
    s_ple_conv: i32 = -1,
    s_attn_norm: i32 = -1,
    s_attn_down: i32 = -1,
    s_attn_inj: i32 = -1,
    s_attn_up: i32 = -1,
    s_qkv: i32 = -1,
    s_z: i32 = -1,
    s_b: i32 = -1,
    s_a: i32 = -1,
    s_gdn_proj: i32 = -1,
    s_gdn_front: i32 = -1,
    s_gdn_recur: i32 = -1,
    s_q: i32 = -1,
    s_k: i32 = -1,
    s_v: i32 = -1,
    s_qsa_qkv: i32 = -1,
    s_qsa_prep: i32 = -1,
    s_qsa_attn: i32 = -1,
    s_qsa_prep_m2: i32 = -1,
    s_qsa_attn_m2: i32 = -1,
    s_wout: i32 = -1,
    s_mlp_wbnorm: i32 = -1,
    s_mlp_down: i32 = -1,
    s_mlp_inj: i32 = -1,
    s_mlp_up: i32 = -1,
    s_router_logits: i32 = -1,
    s_pf_router_logits: i32 = -1,
    s_sh_gua: i32 = -1,
    s_sh_down: i32 = -1,
    s_ple_gate_t1: i32 = -1,
    s_ple_gate_t2: i32 = -1,
    s_ple_gate_t3: i32 = -1,
    s_attn_norm_t1: i32 = -1,
    s_attn_inj_t1: i32 = -1,
    s_attn_up_t1: i32 = -1,
    s_qsa_prep_t1: i32 = -1,
    s_qsa_attn_t1: i32 = -1,
    s_mlp_wbnorm_t1: i32 = -1,
    s_mlp_inj_t1: i32 = -1,
    s_mlp_up_t1: i32 = -1,
    s_router_logits_t1: i32 = -1,
    s_sh_gua_t1: i32 = -1,
    b_conv: ?VkBuf = null,
    b_state: ?VkBuf = null,
    b_undo: ?VkBuf = null,
    hmx_qkv: ?*anyopaque = null,
    hmx_z: ?*anyopaque = null,
    hmx_wout: ?*anyopaque = null,
    hmx_q: ?*anyopaque = null,
    hmx_k: ?*anyopaque = null,
    hmx_v: ?*anyopaque = null,
    b_kc_id: i32 = -1,
    b_vc_id: i32 = -1,
    b_qn_id: i32 = -1,
    b_kn_id: i32 = -1,
    s_qsa_prep_mb: i32 = -1,
    s_qsa_attn_mb: i32 = -1,
    s_attn_norm_mb: i32 = -1,
    s_attn_down_mb: i32 = -1,
    s_attn_inj_mb: i32 = -1,
    s_attn_up_mb: i32 = -1,
    s_mlp_wbnorm_mb: i32 = -1,
    s_mlp_down_mb: i32 = -1,
    s_mlp_inj_mb: i32 = -1,
    s_mlp_up_mb: i32 = -1,
    s_router_logits_mb: i32 = -1,
    wb_w_id: i32 = -1,
    wb_s_id: i32 = -1,
    wb_b_id: i32 = -1,
    wa_w_id: i32 = -1,
    wa_s_id: i32 = -1,
    wa_b_id: i32 = -1,
    cw_id: i32 = -1,
    alog_id: i32 = -1,
    dt_id: i32 = -1,
    gnorm_id: i32 = -1,
    s_b_mb: i32 = -1,
    s_a_mb: i32 = -1,
    s_gdn_front_mb: i32 = -1,
    s_gdn_recur_mb: i32 = -1,
    sg_w_id: i32 = -1,
    sg_s_id: i32 = -1,
    sg_b_id: i32 = -1,
    su_w_id: i32 = -1,
    su_s_id: i32 = -1,
    su_b_id: i32 = -1,
    sd_w_id: i32 = -1,
    sd_s_id: i32 = -1,
    sd_b_id: i32 = -1,
    s_sh_gua_mb: i32 = -1,
    s_sh_down_mb: i32 = -1,
};

const MtpSets = struct {
    b_emb: VkBuf,
    b_saved_h: VkBuf,
    s_pre_norm0: i32,
    s_pre_norm1: i32,
    s_pre_norm1_t1: i32,
    s_pre_norm2: i32,
    s_pre_norm2_t1: i32,
    s_pre_norm3: i32,
    s_pre_norm3_t1: i32,
    s_pre_norm_saved: i32,
    s_pre_norm_self0: i32,
    s_pre_norm_self1: i32,
    s_fc_emb: i32,
    s_fc_emb_m2: i32,
    s_fc_hid: [4]i32,
    s_fc_hid_mb: i32,
    s_add_fe: i32,
    s_add_fe_t1: i32,
    s_attn_norm: i32,
    s_attn_down: i32,
    s_attn_down_m2: i32,
    s_attn_inj: i32,
    s_attn_up: i32,
    s_attn_up_m2: i32,
    s_qkv: i32,
    s_qkv_m2: i32,
    s_qsa_prep: i32,
    s_qsa_prep_m2: i32,
    s_qsa_attn: i32,
    s_qsa_attn_t1: i32,
    s_wout: i32,
    s_mlp_wbnorm: i32,
    s_mlp_wbnorm_t1: i32,
    s_mlp_down: i32,
    s_mlp_inj: i32,
    s_mlp_up: i32,
    s_router_logits: i32,
    s_sh_gua: i32,
    s_sh_down: i32,
    s_wb: i32,
    s_wb_t1: i32,
    s_final_norm: i32,
    s_final_norm_t1: i32,
    s_final_down: i32,
    s_final_up: i32,
    s_lm_head: i32,
};

const PcWbNorm = extern struct { hidden: u32, streams: u32, do_wb: u32, round_hf: u32, eps: f32 };
const PcQ8 = extern struct { n: u32, k: u32, out_off: u32, act: u32, streams: u32 };
const PcBf16 = extern struct { n: u32, k: u32, act: u32, streams: u32 };
const PcUpMix = extern struct { hidden: u32, streams: u32, k: u32 };
const PcGdnFront = extern struct { keys: u32, values: u32, conv_bf16: u32 };
const PcGdnRecur = extern struct { keys: u32, values: u32, gate_sig: u32, norm_mid: u32, eps: f32 };
const PcRouterLogits = extern struct { k: u32, experts: u32 };
const PcRouteTopk = extern struct { experts: u32, topk: u32, norm_k: u32 = 0 };
const PcMoe = extern struct { slots: u32, n: u32, k: u32, repeat: u32, w_stride: u32, s_stride: u32, w_off: u32, s_off: u32, half_slots: u32 };
const PcMoeGus = extern struct { slots: u32, n: u32, k: u32, w_stride: u32, s_stride: u32, up_w_off: u32, up_s_off: u32, half_slots: u32 };
const PcArgmax = extern struct { vocab: u32 };
const PcDry = extern struct { count: u32, vocab: u32 };
const PcShGua = extern struct { n: u32, k: u32 };
const PcComb = extern struct { hidden: u32, topk: u32 };
const PcWb = extern struct { hidden: u32, streams: u32, round_hf: u32 };
const PcQsaPrep = extern struct { nq: u32, nkv: u32, hd: u32, rd: u32, pos: u32, eps: f32, log2base: f32 };
const PcQsaAttn = extern struct { nq: u32, nkv: u32, hd: u32, ntok: u32, scale: f32 };
const PcPleGate = extern struct { hidden: u32, streams: u32, eps: f32 };
const PcPleConv = extern struct { wide: u32, taps: u32, dil: u32 };
const PcQ8M2 = extern struct { n: u32, k: u32, out_off: u32, act: u32, streams: u32, y_stride: u32 };
const PcGdnFrontM2 = extern struct { keys: u32, values: u32, conv_bf16: u32, cur_bank: u32, x_stride: u32 };
const PcGdnRecurM2 = extern struct { keys: u32, values: u32, gate_sig: u32, norm_mid: u32, eps: f32, cur_bank: u32, x_stride: u32, has_pending: u32 = 0 };
const PcPleConvM2 = extern struct { wide: u32, taps: u32, dil: u32, cur_bank: u32 };
const PcMtpPreNorm = extern struct { hidden: u32, wide: u32, eps: f32 };
const PcMtpAddFe = extern struct { hidden: u32 };
const PcMoeGusM2 = extern struct { n_uniq: u32, topk: u32, n: u32, k: u32, w_stride: u32, s_stride: u32, up_w_off: u32, up_s_off: u32, half_slots: u32 };
const PcMoeM2 = extern struct { n_uniq: u32, topk: u32, n: u32, k: u32, w_stride: u32, s_stride: u32, w_off: u32, s_off: u32, half_slots: u32 };
const PcMoeGusMb = extern struct { n_tiles: u32, n: u32, k: u32, w_stride: u32, s_stride: u32, up_w_off: u32, up_s_off: u32, half_slots: u32 };
const PcMoeDownMb = extern struct { n_tiles: u32, n: u32, k: u32, w_stride: u32, s_stride: u32, w_off: u32, s_off: u32, half_slots: u32 };
const PcQsaPrepMb = extern struct { nq: u32, nkv: u32, hd: u32, rd: u32, pos0: u32, n_tok: u32, qsa_pw: u32, eps: f32, log2base: f32, tok_off: u32 = 0 };
const PcQsaAttnMb = extern struct { nq: u32, nkv: u32, hd: u32, pos0: u32, n_tok: u32, qsa_pw: u32, scale: f32, tok_off: u32 = 0 };
const PcQ4SnMb = extern struct { n: u32, k: u32, out_off: u32, act: u32, streams: u32, y_stride: u32, n_tok: u32, tok_off: u32 = 0 };
const PcBf16Mb = extern struct { n: u32, k: u32, act: u32, streams: u32, y_stride: u32, n_tok: u32, tok_off: u32 = 0 };
const PcUpMixMb = extern struct { hidden: u32, streams: u32, k: u32, n_tok: u32, tok_off: u32 = 0 };
const PcRouterLogitsMb = extern struct { k: u32, experts: u32, out_stride: u32, n_tok: u32, tok_off: u32 = 0 };
const PcRouteTopkMb = extern struct { experts: u32, topk: u32, log_stride: u32, pick_stride: u32, n_tok: u32, tok_off: u32 = 0, norm_k: u32 = 0 };
const PcGdnFrontMb = extern struct { keys: u32, values: u32, conv_bf16: u32, cur_bank: u32, x_stride: u32, n_tok: u32, tok_off: u32 = 0 };
const PcGdnRecurMb = extern struct { keys: u32, values: u32, gate_sig: u32, norm_mid: u32, eps: f32, cur_bank: u32, x_stride: u32, n_tok: u32, tok_off: u32 = 0 };
const PcGdnFrontSpec = extern struct { keys: u32, values: u32, conv_bf16: u32, conv_bank: u32, x_stride: u32, n_tok: u32 };
const PcGdnRecurSpec = extern struct { keys: u32, values: u32, gate_sig: u32, norm_mid: u32, eps: f32, cur_bank: u32, x_stride: u32, pending_undo: u32, n_tok: u32 };
const PcPleConvSpec = extern struct { wide: u32, taps: u32, dil: u32, conv_bank: u32, n_tok: u32 };
const PcChainPlanM2 = extern struct {
    layer: u32,
    slot: u32,
    topk: u32,
    pick_stride: u32,
    D: u32,
    MI: u32,
    S: u32,
    LR: u32,
    CH: u32,
    VH: u32,
    NQ: u32,
    NKV: u32,
    NE: u32,
    gdn_proj_gx: u32,
    qsa_qkv_gx: u32,
    rot_in: u32,
    rot_mid: u32,
};
const PcShGuaMb = extern struct { n: u32, k: u32, n_tok: u32 };
const PcRouterLogitsM2 = extern struct { k: u32, experts: u32, out_stride: u32 };
const PcWbNormM2 = extern struct { hidden: u32, streams: u32, do_wb: u32, round_hf: u32, eps: f32, inj_stride: u32, tok_off: u32 = 0 };
const PcBf16M2 = extern struct { n: u32, k: u32, act: u32, streams: u32, y_stride: u32 };
const PcCombM2 = extern struct { hidden: u32, topk: u32, wt_stride: u32 };
const PcWbM2 = extern struct { hidden: u32, streams: u32, round_hf: u32, inj_stride: u32 };

const PcCopy = extern struct { src_off: u32, dst_off: u32, n: u32 };

const INJ_STRIDE_B: usize = 256;
const RLOG_STRIDE_B: usize = 1280;

// TF_VK_STEP_TIMING=1: host-side wall-clock split of two-position steps, printed every 32 steps. front = embedding
// and layer 0 attention; demand = waiting for this layer's experts (flash reads, uploads); record = building the
// layer's command buffer; gpu = submit to fence (minus nothing: prefetch issue time is inside it and also shown).
const StepTiming = struct {
    steps: u64 = 0,
    submits: u64 = 0,
    total_ns: u64 = 0,
    front_ns: u64 = 0,
    demand_ns: u64 = 0,
    record_ns: u64 = 0,
    gpu_ns: u64 = 0,
    prefetch_ns: u64 = 0,
    mtp_ns: u64 = 0,
    mtp_calls: u64 = 0,
    mtp_chain_hits: u64 = 0,
    loads: u64 = 0,
    misses: u64 = 0,
    // TF_VK_GPU_PROF=1: GPU timestamps per layer command buffer (ms summed over the layers of a step).
    gp_up: f64 = 0,
    gp_moe: f64 = 0,
    gp_front: f64 = 0,
    gp_pre: f64 = 0,
    gp_attn: f64 = 0,
    gp_mlpmix: f64 = 0,
    gp_router: f64 = 0,
    gp_steps: u64 = 0,
    fn report(t: *StepTiming) void {
        const n: f64 = @floatFromInt(t.steps);
        const ms = struct {
            fn f(v: u64, k: f64) f64 {
                return @as(f64, @floatFromInt(v)) / 1e6 / k;
            }
        }.f;
        const mtp_ms: f64 = if (t.mtp_calls > 0) @as(f64, @floatFromInt(t.mtp_ns)) / 1e6 / @as(f64, @floatFromInt(t.mtp_calls)) else 0.0;
        std.debug.print("VK_STEP_TIMING steps={d} per_step_ms total={d:.1} front={d:.1} demand={d:.1} record={d:.1} gpu_wait={d:.1} (prefetch_issue={d:.1}) mtp={d:.1} (chain={d}/{d}) submits_per_step={d:.1} demand_misses_per_step={d:.1} prefetch_loads_per_step={d:.1}\n", .{
            t.steps,                       ms(t.total_ns, n),  ms(t.front_ns, n), ms(t.demand_ns, n), ms(t.record_ns, n),
            ms(t.gpu_ns, n),               ms(t.prefetch_ns, n), mtp_ms, t.mtp_chain_hits, t.mtp_calls,
            @as(f64, @floatFromInt(t.submits)) / n,
            @as(f64, @floatFromInt(t.misses)) / n,
            @as(f64, @floatFromInt(t.loads -| t.misses)) / n,
        });
        if (t.gp_steps > 0) {
            const g: f64 = @floatFromInt(t.gp_steps);
            std.debug.print("VK_GPU_PROF steps={d} per_step_ms gpu_busy={d:.1} moe_up={d:.1} moe_down_combine={d:.1} front_attn_router={d:.1}\n", .{
                t.gp_steps, (t.gp_moe + t.gp_front) / g, t.gp_up / g, (t.gp_moe - t.gp_up) / g, t.gp_front / g,
            });
            std.debug.print("VK_GPU_PROF_FRONT per_step_ms pre_mix={d:.1} attention={d:.1} mlp_mix={d:.1} router_topk={d:.1}\n", .{ t.gp_pre / g, t.gp_attn / g, t.gp_mlpmix / g, t.gp_router / g });
        }
    }
};
var step_timing: StepTiming = .{};
var step_timing_on: i8 = -1;
var gpu_prof_on: i8 = -1;
fn gpuProfOn() bool {
    if (gpu_prof_on < 0) {
        const v = std.c.getenv("TF_VK_GPU_PROF");
        gpu_prof_on = if (v != null and v.?[0] == '1') 1 else 0;
    }
    return gpu_prof_on == 1;
}
fn stepTimingOn() bool {
    if (step_timing_on < 0) step_timing_on = if (std.c.getenv("TF_VK_STEP_TIMING") != null) 1 else 0;
    return step_timing_on == 1;
}

// TF_VK_ROUTE_TRACE=<path>: append each single-step layer's router logits (u32 pos, u32 layer, then the
// NE + 1 FP32 logits as the GPU wrote them) for offline routing studies. Off unless set.
var route_trace_fd: std.c.fd_t = -2;
fn traceRoute(pos: u32, layer: usize, logits: []const u8) void {
    if (route_trace_fd == -2) {
        route_trace_fd = -1;
        if (std.c.getenv("TF_VK_ROUTE_TRACE")) |p| {
            route_trace_fd = std.c.open(p, .{ .ACCMODE = .WRONLY, .CREAT = true, .APPEND = true }, @as(std.c.mode_t, 0o644));
        }
    }
    if (route_trace_fd < 0) return;
    var hdr: [8]u8 = undefined;
    std.mem.writeInt(u32, hdr[0..4], pos, .little);
    std.mem.writeInt(u32, hdr[4..8], @intCast(layer), .little);
    _ = std.c.write(route_trace_fd, &hdr, 8);
    _ = std.c.write(route_trace_fd, logits.ptr, logits.len);
}
const PICKS_STRIDE_B: usize = 256;

/// Units (token pairs) per GPU submit in chunked prefill's per-unit MoE stage. TF_VK_CK_SUBMIT_UNITS overrides.
var ck_submit_units: usize = 64;

/// TF_VK_PREFILL_CHUNK=N: prefill N prompt tokens per layer pass (layer-major), so each layer's routed
/// experts are read once per chunk instead of once per token pair. 0 or unset = off (token-major path).
pub fn envPrefillChunk() u32 {
    const ep = std.c.getenv("TF_VK_PREFILL_CHUNK") orelse return 0;
    const v = std.fmt.parseInt(u32, std.mem.span(ep), 10) catch return 0;
    if (v == 0) return 0;
    return @max(@as(u32, 2), @min(v, 1024));
}

pub fn envHmxPrefill() bool {
    const ep = std.c.getenv("TF_VK_HMX_PREFILL") orelse return false;
    const s = std.mem.span(ep);
    return std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true");
}

/// Enable grouped-by-expert batched 2-bit MoE GEMM in chunked prefill.
/// Controlled by TF_VK_PREFILL_MOE_MB=1 (or TF_VK_PREFILL_MB=1 unless TF_VK_PREFILL_MOE_MB=0).
pub fn envPrefillMoeMb() bool {
    if (std.c.getenv("TF_VK_PREFILL_MOE_MB")) |ep| {
        const s = std.mem.span(ep);
        return std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true");
    }
    if (std.c.getenv("TF_VK_PREFILL_MB")) |ep| {
        const s = std.mem.span(ep);
        return std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true");
    }
    return false;
}

/// Enable batched QSA prep+attn (4 query tokens/WG, 4x KV reuse, subgroupAdd) in HMX chunked prefill.
/// Controlled by TF_VK_PREFILL_QSA_MB=1 (or TF_VK_PREFILL_MB=1 unless TF_VK_PREFILL_QSA_MB=0).
pub fn envPrefillQsaMb() bool {
    if (std.c.getenv("TF_VK_PREFILL_QSA_MB")) |ep| {
        const s = std.mem.span(ep);
        return std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true");
    }
    if (std.c.getenv("TF_VK_PREFILL_MB")) |ep| {
        const s = std.mem.span(ep);
        return std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true");
    }
    return false;
}

/// Enable batched A1/A5 HC + router kernels in HMX chunked prefill.
/// Controlled by TF_VK_PREFILL_HC_MB=1 (or TF_VK_PREFILL_MB=1 unless TF_VK_PREFILL_HC_MB=0).
pub fn envPrefillHcMb() bool {
    if (std.c.getenv("TF_VK_PREFILL_HC_MB")) |ep| {
        const s = std.mem.span(ep);
        return std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true");
    }
    if (std.c.getenv("TF_VK_PREFILL_MB")) |ep| {
        const s = std.mem.span(ep);
        return std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true");
    }
    return false;
}

/// Enable batched GDN conv1d + L2-hot recurrence in HMX chunked prefill.
/// Controlled by TF_VK_PREFILL_GDN_MB=1 (or TF_VK_PREFILL_MB=1 unless TF_VK_PREFILL_GDN_MB=0).
pub fn envPrefillGdnMb() bool {
    if (std.c.getenv("TF_VK_PREFILL_GDN_MB")) |ep| {
        const s = std.mem.span(ep);
        return std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true");
    }
    if (std.c.getenv("TF_VK_PREFILL_MB")) |ep| {
        const s = std.mem.span(ep);
        return std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true");
    }
    return false;
}

/// Layer-major prefill state. A "unit" is what one decode pass carries: a token pair when the draft head
/// is loaded (M2 kernels), one token otherwise. Each unit's activations live here between layers and are
/// copied in and out of the fixed scratch buffers, so every unit runs the exact decode kernels.
const ChunkPrefill = struct {
    max_tok: u32,
    unit_tok: u32,
    max_units: u32,
    h_bytes: u32, // b_h per unit
    ple_bytes: u32, // b_ple_emb per unit
    snap_stride: u32,
    off_mixed: u32,
    off_picks: u32,
    off_wts: u32,
    off_inj: u32,
    sz_mixed: u32,
    sz_picks: u32,
    sz_inj: u32,
    b_h: VkBuf,
    b_snap: VkBuf,
    b_ple: VkBuf,
    b_umap: VkBuf,
    s_h_in: i32,
    s_h_out: i32,
    s_ple_in: i32,
    s_snap_h: i32,
    s_snap_mixed: i32,
    s_snap_picks: i32,
    s_snap_wts: i32,
    s_snap_inj: i32,
    s_rest_h: i32,
    s_rest_mixed: i32,
    s_rest_picks: i32,
    s_rest_wts: i32,
    s_rest_inj: i32,
    s_umap_in: i32,
    pin_list: []i32,
    n_uniq: []u32,
    flash_loads: u64 = 0,
    // Optional Hexagon v81 HMX dense-prefill staging (allocated only when TF_VK_HMX_PREFILL=1).
    hmx_on: bool = false,
    b_hmx_mixed: VkBuf = undefined,
    b_hmx_gdn_in: VkBuf = undefined,
    b_hmx_qsa_in: VkBuf = undefined,
    b_hmx_attn_out: VkBuf = undefined,
    b_hmx_branch: VkBuf = undefined,
    b_hmx_inj: VkBuf = undefined,
    s_hmx_mixed_out: i32 = -1,
    s_hmx_mixed_in: i32 = -1,
    s_hmx_gdn_in: i32 = -1,
    s_hmx_qsa_in: i32 = -1,
    s_hmx_gdn_out: i32 = -1,
    s_hmx_qsa_out: i32 = -1,
    s_hmx_branch_in: i32 = -1,
    s_hmx_inj_out: i32 = -1,
    s_hmx_inj_in: i32 = -1,
    // Optional grouped-by-expert batched 2-bit MoE prefill buffers (TF_VK_PREFILL_MOE_MB=1 / TF_VK_PREFILL_MB=1).
    moe_mb_on: bool = false,
    b_moe_x_mb: VkBuf = undefined,
    b_moe_act_mb: VkBuf = undefined,
    b_moe_ys_mb: VkBuf = undefined,
    b_moe_tiles: VkBuf = undefined,
    b_moe_tiles_alt: VkBuf = undefined,
    b_moe_pairs: VkBuf = undefined,
    s_moe_gus_mb: i32 = -1,
    s_moe_gus_mb_alt: i32 = -1,
    s_moe_down_mb: i32 = -1,
    s_moe_down_mb_alt: i32 = -1,
    s_moe_ys_in: i32 = -1,
    s_ts_rot_in_mb: i32 = -1,
    s_ts_rot_mid_mb: i32 = -1,
    // Optional batched QSA prefill (TF_VK_PREFILL_QSA_MB=1 / TF_VK_PREFILL_MB=1).
    qsa_mb_on: bool = false,
    b_qsa_q_mb: VkBuf = undefined,
    // Optional batched GDN prefill (TF_VK_PREFILL_GDN_MB=1 / TF_VK_PREFILL_MB=1).
    gdn_mb_on: bool = false,
    b_gdn_front_mb: VkBuf = undefined,
    // Single-submit MTP absorb staging (allocated when mtp != null).
    b_mtp_emb_ck: VkBuf = undefined,
    s_mtp_emb_in: i32 = -1,
    // Optional batched A1/A5 HC + router prefill (TF_VK_PREFILL_HC_MB=1 / TF_VK_PREFILL_MB=1).
    hc_mb_on: bool = false,
    b_hc_normed: VkBuf = undefined,
    b_hc_low: VkBuf = undefined,
    b_mlp_mixed_mb: VkBuf = undefined,
    b_mlp_inj_mb: VkBuf = undefined,
    b_rlog_mb: VkBuf = undefined,
    b_picks_mb: VkBuf = undefined,
    b_wts_mb: VkBuf = undefined,
    s_route_topk_mb: i32 = -1,
    // Batched c_moe rest (shared MLP + combine + writeback) when hc_mb_on & moe_mb_on.
    b_sh_act_mb: VkBuf = undefined,
    b_sh_out_mb: VkBuf = undefined,
    s_combine_mb: i32 = -1,
    s_wb_mb: i32 = -1,
};

const HereticState = struct {
    pack: heretic.HereticPack,
    scale: f32 = 1.0,
    s_attn_proj: i32 = -1,
    s_hmx_attn_proj: i32 = -1,
    s_moe_combine: i32 = -1,
    s_moe_combine_mb: i32 = -1,
    s_gdn_col: i32 = -1,
    s_qsa_col: i32 = -1,
    s_moe_ts_col: i32 = -1,
    s_moe_act_col: i32 = -1,
};

pub fn envCacheMb() ?usize {
    if (std.c.getenv("TF_VK_CACHE_MB")) |env| {
        if (std.fmt.parseInt(usize, std.mem.span(env), 10)) |v| return @max(@as(usize, 256), @min(v, 5500)) else |_| {}
    }
    return null;
}

pub fn envMtpAllowed() bool {
    if (std.c.getenv("TF_VK_MTP")) |ep| {
        const s = std.mem.span(ep);
        if (s.len > 0 and s[0] == '0') return false;
    }
    return true;
}

pub fn envPinPct() u32 {
    if (std.c.getenv("TF_VK_PIN_PCT")) |ep| {
        if (std.fmt.parseInt(u32, std.mem.span(ep), 10)) |v| return @min(v, 80) else |_| {}
    }
    return 0;
}

pub fn envHeatFile() ?[]const u8 {
    if (std.c.getenv("TF_VK_HEAT_FILE")) |ep| {
        const s = std.mem.span(ep);
        if (s.len > 0) return s;
    }
    return null;
}

fn pickSafeCacheMb(_: std.Io, _: std.mem.Allocator, q4_mode: bool, hmx_prefill: bool) usize {
    if (envCacheMb()) |v| return v;
    const fd = std.c.open("/proc/meminfo", .{ .ACCMODE = .RDONLY });
    if (fd < 0) return 1280;
    defer _ = std.c.close(fd);
    var buf: [4096]u8 = undefined;
    var used: usize = 0;
    while (used < buf.len) {
        const n = std.c.read(fd, buf[used..].ptr, buf.len - used);
        if (n <= 0) break;
        used += @intCast(n);
    }
    var total_mb: usize = 0;
    var avail_mb: usize = 0;
    var it = std.mem.splitScalar(u8, buf[0..used], '\n');
    while (it.next()) |line| {
        if (std.mem.startsWith(u8, line, "MemTotal:")) {
            var tok_it = std.mem.tokenizeScalar(u8, line["MemTotal:".len..], ' ');
            if (tok_it.next()) |kb_s| total_mb = (std.fmt.parseInt(usize, kb_s, 10) catch 0) / 1024;
        } else if (std.mem.startsWith(u8, line, "MemAvailable:")) {
            var tok_it = std.mem.tokenizeScalar(u8, line["MemAvailable:".len..], ' ');
            if (tok_it.next()) |kb_s| avail_mb = (std.fmt.parseInt(usize, kb_s, 10) catch 0) / 1024;
        }
    }
    if (avail_mb > 0) {
        // With Q4_ALL dense (~1.1 GB) + 2048-ctx KV (~180 MB) + tokenizer (~80 MB), 16 GB phones fit 4608 MB cleanly.
        // On 12 GB phones (total_mb < 13500) with HMX (+860 MB ION weights), cap expert cache at 3584 MB
        // so Android kswapd/zram never evicts engine RSS into swap and causes thermal spikes.
        // On 8 GB phones (total_mb < 9500, e.g. Galaxy S24), cap expert cache at 1280 MB and leave a larger reserve
        // so Android's LMK does not kill the process under memory pressure.
        const is_8gb = total_mb > 0 and total_mb < 9500;
        const cap: usize = if (is_8gb) (if (q4_mode) @as(usize, 1280) else 512) else if (total_mb >= 13500) 5458 else if (hmx_prefill) 3584 else if (q4_mode) 5458 else 2560;
        // The NPU's ~860 MB of ION weights are there whenever HMX prefill is on, whatever the phone's size.
        const hmx_res: usize = if (hmx_prefill) 900 else 0;
        const base_res: usize = if (is_8gb) (if (q4_mode) @as(usize, 1600) else 2500) else (if (q4_mode) @as(usize, 1500) else 2500);
        const reserve: usize = base_res + hmx_res;
        const floor_mb: usize = if (is_8gb) 384 else 512;
        if (avail_mb <= reserve + floor_mb) return floor_mb;
        return @min(cap, avail_mb - reserve);
    }
    return 1280;
}

pub const VkQwen4Engine = struct {
    a: std.mem.Allocator,
    model_dir: []u8,
    vk: *anyopaque,
    mc: cfg.Config,
    r: reader_mod.Reader,
    ec: ExpertCache,
    ple_policy: ngram.Policy,
    ple_info: ple_decode.PleInfo,
    ple_tail_toks: [2]u32,
    layers: [40]LayerSets,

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
    MI: u32,
    NE: u32,
    TK: u32,
    TOPK_NORM_K: u32,
    VOCAB: u32,
    MAX_CTX: u32,
    PW_STRIDE: u32,
    QSA_PW: u32,
    conv_bf16: bool,
    norm_mid_bf16: bool,
    log2_theta: f32,

    has_mtp: bool = false,
    q4_mode: bool = true,
    q4_lm: bool = true,
    p_gemv: u32 = c.VK_PIPE_Q4_GEMV,
    p_gemv_sn: u32 = c.VK_PIPE_Q4_GEMV_SN,
    p_gemv_m2: u32 = c.VK_PIPE_Q4_GEMV_M2,
    p_gemv_sn_m2: u32 = c.VK_PIPE_Q4_GEMV_SN_M2,
    p_lm: u32 = c.VK_PIPE_Q8_GEMV,
    p_lm_m2: u32 = c.VK_PIPE_Q8_GEMV_M2,
    p_sh_gua: u32 = c.VK_PIPE_SHARED_GUA_Q4,
    p_sh_gua_m2: u32 = c.VK_PIPE_SHARED_GUA_Q4_M2,
    p_hc_up: u32 = c.VK_PIPE_HC_UP_MIX_Q4,
    p_hc_up_m2: u32 = c.VK_PIPE_HC_UP_MIX_Q4_M2,
    pf_max: usize = 2,
    async_pf: bool = true,
    pf_guard: bool = true,
    pf_shared_only: bool = false,
    mtp: ?MtpSets = null,
    ck: ?ChunkPrefill = null,
    cur_bank: u32 = 0,
    conv_bank: u32 = 0,
    gdn_pending_undo: u32 = 0,
    mtp_pos: u32 = 0,
    mtp_accepted: u64 = 0,
    mtp_rejected: u64 = 0,

    b_h: VkBuf,
    b_picks: VkBuf,
    b_rlog: VkBuf,
    b_ple_emb: VkBuf,
    b_ple_tail: VkBuf,
    b_logits: VkBuf,
    b_am_out: VkBuf,
    b_dry: VkBuf,
    b_pf_logs: VkBuf,
    b_pf_picks: VkBuf,

    s_route_topk: i32,
    s_route_topk_m2: i32 = -1,
    s_pf_topk: i32 = -1,
    s_pf_topk_t1: i32 = -1,
    s_pf_topk_m2: i32 = -1,
    s_moe_gus: i32,
    s_moe_down: i32,
    s_moe_gus_m2: i32 = -1,
    s_moe_down_m2: i32 = -1,
    ts_on: bool = false,
    hit_overlap: bool = false,
    gdn_pending: bool = false,
    mtp_vocab_cfg: u32 = 65536,
    mtp_hi_misses: u32 = 0,
    last_draft_margin: f32 = 0.0,
    ts_rot_in: u32 = 0,
    ts_rot_mid: u32 = 0,
    s_ts_rot_in: i32 = -1,
    s_ts_gu: i32 = -1,
    s_ts_gu_hit: i32 = -1,
    s_ts_rot_mid: i32 = -1,
    s_ts_dn: i32 = -1,
    s_ts_dn_hit: i32 = -1,
    s_ts_gu_spec_hit: i32 = -1,
    s_ts_dn_spec_hit: i32 = -1,
    s_ts_gu_spec_miss: i32 = -1,
    s_ts_dn_spec_miss: i32 = -1,
    chain_layers_max: u32 = 4,
    b_union_chain: VkBuf = undefined,
    b_ind_chain: VkBuf = undefined,
    s_chain_plan: i32 = -1,
    s_ts_gu_chain: [6]i32 = @splat(-1),
    s_ts_dn_chain: [6]i32 = @splat(-1),
    b_spec_tiles_hit: VkBuf = undefined,
    b_spec_pairs_hit: VkBuf = undefined,
    b_spec_tiles_miss: VkBuf = undefined,
    b_spec_pairs_miss: VkBuf = undefined,
    b_ts_xr: VkBuf = undefined,
    b_ts_moe_ys: VkBuf = undefined,
    ts_check_left: u32 = 0,
    gp_front_armed: bool = false,
    ts_signs_in: []i8 = &.{},
    ts_signs_mid: []i8 = &.{},
    heretic_state: ?HereticState = null,
    s_combine: i32,
    s_wb: i32,
    s_final_norm: i32,
    s_final_down: i32,
    s_final_up: i32,
    s_lm_head: i32,
    s_argmax_p1: i32,
    s_argmax_p2: i32,
    s_dry_p0: i32 = -1,
    s_dry_p1: i32 = -1,
    s_dry_p2: i32 = -1,
    s_dry_p3: i32 = -1,

    dry_cfg: dry.Config = .{},
    dry_breakers: [16]u32 = @splat(0),
    dry_n_breakers: usize = 0,
    dry_scratch: ?*dry.Scratch = null,

    s_route_topk_t1: i32 = -1,
    s_moe_gus_t1: i32 = -1,
    s_moe_down_t1: i32 = -1,
    s_combine_t1: i32 = -1,
    s_wb_t1: i32 = -1,
    s_combine_m2: i32 = -1,
    s_wb_m2: i32 = -1,
    s_final_norm_t1: i32 = -1,
    s_final_up_t1: i32 = -1,
    s_argmax_p1_t1: i32 = -1,
    s_argmax_p2_t1: i32 = -1,
    s_argmax_p1_t2: i32 = -1,
    s_argmax_p2_t2: i32 = -1,
    s_argmax_p1_t3: i32 = -1,
    s_argmax_p2_t3: i32 = -1,

    spec_topk: usize = 8,
    spec_max: usize = 2,
    spec_margin: f32 = 0.10,
    hmx_prefill: bool = false,
    want_hmx_prefill: bool = false,
    want_prefill_chunk: u32 = 0,
    want_cache_mb: ?usize = null,
    want_mtp_allowed: bool = true,
    want_pin_pct: u32 = 0,
    thermal_st: c_int = 0,
    step_count: u64 = 0,
    pos: u32 = 0,
    stepped_ids: [4096]u32 = undefined,
    stepped_len: u32 = 0,

    pub fn open(a: std.mem.Allocator, io: std.Io, dir: []const u8, max_ctx_in: u32) !*VkQwen4Engine {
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
            spv(&spv_route_topk, 3, 12),
            if (exp_bits == 2) spv(&spv_moe_gate_up_silu_q2, 9, 32) else if (exp_bits == 3) spv(&spv_moe_gate_up_silu_q3, 9, 32) else spv(&spv_moe_gate_up_silu, 9, 32),
            spv(&spv_argmax_p1, 4, 4),
            spv(&spv_argmax_p2, 4, 0),
            spv(&spv_q8_gemv_sn, 5, 20),
            spv(&spv_q8_gemv_m2, 5, 24),
            spv(&spv_q8_gemv_sn_m2, 5, 24),
            spv(&spv_gdn_front_m2, 4, 20),
            spv(&spv_gdn_recur_m2, 8, 32),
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
            spv(&spv_hc_wb_norm_m2, 5, 28),
            spv(&spv_bf16_gemv_m2, 3, 20),
            spv(&spv_moe_combine_m2, 3, 12),
            spv(&spv_writeback_m2, 3, 16),
            spv(&spv_copy_u32, 2, 12),
            spv(&spv_moe_gate_up_silu_q2_mb, 9, 32),
            spv(&spv_moe_q2_down_mb, 8, 32),
            spv(&spv_qsa_prep_mb, 6, 40),
            spv(&spv_qsa_attn_mb, 5, 32),
            spv(&spv_q4_gemv_sn_mb, 5, 32),
            spv(&spv_bf16_gemv_mb, 3, 28),
            spv(&spv_hc_up_mix_q4_mb, 6, 20),
            spv(&spv_router_logits_mb, 4, 20),
            spv(&spv_route_topk_mb, 3, 28),
            spv(&spv_gdn_front_mb, 4, 28),
            spv(&spv_gdn_recur_mb, 7, 36),
            spv(&spv_shared_gua_q4_mb, 8, 12),
            spv(&spv_dry_penalty, 2, 8),
            spv(&spv_ts_rot_bf16, 3, 12),
            spv(&spv_ts_rot_f32, 3, 12),
            spv(&spv_ts_gate_up_m2, 8, 16),
            spv(&spv_ts_down_m2, 8, 16),
            spv(&spv_ts_gate_up_mb, 9, 16),
            spv(&spv_ts_down_mb, 9, 16),
            spv(&spv_gdn_front_spec, 4, 24),
            spv(&spv_gdn_recur_spec, 8, 36),
            spv(&spv_ple_conv_spec, 5, 20),
            spv(&spv_ts_chain_plan_m2, 4, 68),
            spv(&spv_heretic_attn_proj, 2, 20),
            spv(&spv_heretic_moe_combine, 6, 32),
            spv(&spv_heretic_col_scale, 3, 20),
        };
        const vk = c.tf_vk_l0_open(&pipes, pipes.len) orelse return error.VkOpenFailed;
        errdefer c.tf_vk_l0_close(vk);

        var p: cfg.Problem = .{};
        const cfg_path = try std.fs.path.join(a, &.{ dir, "config.json" });
        defer a.free(cfg_path);
        const cfg_txt = try std.Io.Dir.cwd().readFileAlloc(io, cfg_path, a, .limited(1 << 24));
        defer a.free(cfg_txt);
        var mc = try cfg.parse(a, cfg_txt, &p);
        errdefer mc.deinit();

        var r = try reader_mod.Reader.open(a, io, dir, &mc, &p);
        errdefer r.close();

        const q4_mode: bool = blk: {
            if (std.c.getenv("TF_VK_Q4")) |ep| {
                if (std.mem.span(ep).len > 0 and std.mem.span(ep)[0] == '0') break :blk false;
            }
            break :blk true;
        };
        const q4_lm: bool = blk: {
            if (std.c.getenv("TF_VK_Q4_LM")) |ep| {
                if (std.mem.span(ep).len > 0 and std.mem.span(ep)[0] == '0') break :blk false;
                if (std.mem.span(ep).len > 0 and std.mem.span(ep)[0] == '1') break :blk true;
            }
            break :blk q4_mode;
        };
        const p_gemv: u32 = if (q4_mode) c.VK_PIPE_Q4_GEMV else c.VK_PIPE_Q8_GEMV;
        const p_gemv_sn: u32 = if (q4_mode) c.VK_PIPE_Q4_GEMV_SN else c.VK_PIPE_Q8_GEMV_SN;
        const p_gemv_m2: u32 = if (q4_mode) c.VK_PIPE_Q4_GEMV_M2 else c.VK_PIPE_Q8_GEMV_M2;
        const p_gemv_sn_m2: u32 = if (q4_mode) c.VK_PIPE_Q4_GEMV_SN_M2 else c.VK_PIPE_Q8_GEMV_SN_M2;
        const p_lm: u32 = if (q4_lm) c.VK_PIPE_Q4_GEMV else c.VK_PIPE_Q8_GEMV;
        const p_lm_m2: u32 = if (q4_lm) c.VK_PIPE_Q4_GEMV_M2 else c.VK_PIPE_Q8_GEMV_M2;
        const p_sh_gua: u32 = if (q4_mode) c.VK_PIPE_SHARED_GUA_Q4 else c.VK_PIPE_SHARED_GUA;
        const p_sh_gua_m2: u32 = if (q4_mode) c.VK_PIPE_SHARED_GUA_Q4_M2 else c.VK_PIPE_SHARED_GUA;
        const p_hc_up: u32 = if (q4_mode) c.VK_PIPE_HC_UP_MIX_Q4 else c.VK_PIPE_HC_UP_MIX;
        const p_hc_up_m2: u32 = if (q4_mode) c.VK_PIPE_HC_UP_MIX_Q4_M2 else c.VK_PIPE_HC_UP_MIX;
        var pf_max: usize = 2;
        if (std.c.getenv("TF_VK_PF_MAX")) |ep| pf_max = @min(@as(usize, 8), std.fmt.parseInt(usize, std.mem.span(ep), 10) catch 2);
        var async_pf: bool = true;
        if (std.c.getenv("TF_VK_ASYNC_PF")) |ea| {
            if (std.mem.eql(u8, std.mem.span(ea), "0")) async_pf = false;
        }
        var pf_guard: bool = true;
        if (std.c.getenv("TF_VK_PF_GUARD")) |eg| {
            if (std.mem.eql(u8, std.mem.span(eg), "0")) pf_guard = false;
        }
        var pf_shared_only: bool = false;
        if (std.c.getenv("TF_VK_PF_SHARED_ONLY")) |es| {
            if (std.mem.span(es).len > 0 and std.mem.span(es)[0] != '0') pf_shared_only = true;
        }

        const cache_mb = pickSafeCacheMb(io, a, q4_mode, envHmxPrefill() and envPrefillChunk() > 0);
        const D: u32 = @intCast(mc.hidden);
        const S: u32 = @intCast(mc.streams);
        const W: u32 = D * S;
        const LR: u32 = @intCast(mc.lowrank);
        const CH: u32 = @intCast(mc.convWidth());
        const VW: u32 = @intCast(mc.valueWidth());
        const VH: u32 = @intCast(mc.value_heads);
        const PW: u32 = CH + VW + 2 * VH;
        const NQ: u32 = @intCast(mc.heads);
        const NKV: u32 = @intCast(mc.kv_heads);
        const HD: u32 = @intCast(mc.head_dim);
        const RD: u32 = @intCast(mc.rotary);
        const QSA_PW: u32 = NQ * 2 * HD + 2 * NKV * HD;
        const MI: u32 = @intCast(mc.intermediate);
        const NE: u32 = @intCast(mc.experts);
        const default_tk: u32 = @intCast(mc.top_k);
        const TK: u32 = blk_tk: {
            if (std.c.getenv("TF_VK_TOPK")) |ep| {
                if (std.fmt.parseInt(u32, std.mem.span(ep), 10)) |v| {
                    if (v >= 1 and v <= default_tk and v <= 16) break :blk_tk v;
                } else |_| {}
            }
            break :blk_tk default_tk;
        };
        // Optional wider denominator for top-k softmax weights (matches tritspeed PR 55 / TRITSPEED_TOPK_NORM_K):
        // e.g. TF_VK_TOPK=6 + TF_VK_TOPK_NORM_K=8 (or TRITSPEED_TOPK_NORM_K=8) divides kept top-6 weights by the top-8 sum.
        const TOPK_NORM_K: u32 = blk_nk: {
            const raw = std.c.getenv("TF_VK_TOPK_NORM_K") orelse std.c.getenv("TRITSPEED_TOPK_NORM_K");
            if (raw) |ep| {
                if (std.fmt.parseInt(u32, std.mem.span(ep), 10)) |v| {
                    if (v > TK and v <= NE) break :blk_nk v;
                } else |_| {}
            }
            break :blk_nk 0;
        };
        const VOCAB: u32 = @intCast(mc.vocab);
        const MAX_CTX: u32 = @max(@as(u32, 256), max_ctx_in);
        const centered = mc.norm_weights == .hf_gamma;
        const conv_bf16 = (r.header.get("model.language_model.layers.0.linear_attn.conv1d.weight") orelse return error.MissingTensor).dtype == .bf16;
        const norm_mid_bf16 = (r.header.get("model.language_model.layers.0.linear_attn.norm.weight") orelse return error.MissingTensor).dtype == .bf16;
        const log2_theta: f32 = @floatCast(@log2(mc.theta));

        const PW_STRIDE: u32 = ((PW + 127) / 128) * 128;
        const want_mtp: bool = blk: {
            if (std.c.getenv("TF_VK_MTP")) |ep| {
                if (std.mem.span(ep).len > 0 and std.mem.span(ep)[0] == '0') break :blk false;
            }
            const sc_path = std.fmt.allocPrintSentinel(a, "{s}/mtp_experts_nvfp4.safetensors", .{dir}, 0) catch break :blk false;
            defer a.free(sc_path);
            const fd = std.c.open(sc_path.ptr, .{ .ACCMODE = .RDONLY });
            if (fd >= 0) {
                _ = std.c.close(fd);
                break :blk true;
            }
            break :blk false;
        };
        const m2_mult: usize = if (want_mtp) 2 else 1;
        const m4_mult: usize = if (want_mtp) 4 else 1;

        const ck_tok_pre = envPrefillChunk();
        const req_hmx_prefill: bool = envHmxPrefill();
        const want_hmx_prefill: bool = (ck_tok_pre > 0 and q4_mode and req_hmx_prefill and c.tf_hmx_init() == 0);

        const b_h = try VkBuf.alloc(vk, m4_mult * W * 2);
        const b_normed = try VkBuf.alloc(vk, m4_mult * W * 2);
        const b_low = try VkBuf.alloc(vk, m4_mult * LR * 2);
        const b_inj = try VkBuf.alloc(vk, if (want_mtp) 4 * INJ_STRIDE_B else S * 2);
        const b_mixed = try VkBuf.alloc(vk, m4_mult * D * 2);
        const b_gdn_in = try VkBuf.alloc(vk, if (want_mtp) 4 * PW_STRIDE * 2 else PW * 2);
        const b_gdn_front = try VkBuf.alloc(vk, m4_mult * CH * 4);
        const b_gdn_out = try VkBuf.alloc(vk, m4_mult * VW * 2);
        const b_qsa_in = try VkBuf.alloc(vk, m4_mult * QSA_PW * 2);
        const b_qsa_q = try VkBuf.alloc(vk, m4_mult * NQ * HD * 2);
        const b_qsa_out = try VkBuf.alloc(vk, m4_mult * NQ * HD * 2);
        const b_branch = try VkBuf.alloc(vk, m4_mult * D * 2);
        const b_rlog = try VkBuf.alloc(vk, if (want_mtp) 4 * RLOG_STRIDE_B else (NE + 1) * 4);
        const b_picks = try VkBuf.alloc(vk, if (want_mtp) 4 * PICKS_STRIDE_B else (TK + 1) * 4);
        const b_wts = try VkBuf.alloc(vk, if (want_mtp) 4 * PICKS_STRIDE_B else (TK + 1) * 4);
        const b_am_pv = try VkBuf.alloc(vk, m4_mult * 256 * 4);
        const b_am_pi = try VkBuf.alloc(vk, m4_mult * 256 * 4);
        const b_am_pnf = try VkBuf.alloc(vk, m4_mult * 256 * 4);
        const b_am_out = try VkBuf.alloc(vk, if (want_mtp) 1024 else 16);
        const b_pf_logs = try VkBuf.alloc(vk, if (want_mtp) 2 * RLOG_STRIDE_B else (NE + 1) * 4);
        const b_pf_picks = try VkBuf.alloc(vk, if (want_mtp) 2 * PICKS_STRIDE_B else (TK + 1) * 4);
        const b_pf_wts = try VkBuf.alloc(vk, if (want_mtp) 2 * PICKS_STRIDE_B else (TK + 1) * 4);
        var wr_ids: [40]i32 = @splat(-1);
        var wg_ids: [40]i32 = @splat(-1);
        var an_ids: [40]i32 = @splat(-1);
        var ad_w_ids: [40]i32 = @splat(-1);
        var ad_s_ids: [40]i32 = @splat(-1);
        var ad_b_ids: [40]i32 = @splat(-1);
        var ai_ids: [40]i32 = @splat(-1);
        var au_w_ids: [40]i32 = @splat(-1);
        var au_s_ids: [40]i32 = @splat(-1);
        var au_b_ids: [40]i32 = @splat(-1);
        var mn_ids: [40]i32 = @splat(-1);
        var md_w_ids: [40]i32 = @splat(-1);
        var md_s_ids: [40]i32 = @splat(-1);
        var md_b_ids: [40]i32 = @splat(-1);
        var mi_ids: [40]i32 = @splat(-1);
        var mu_w_ids: [40]i32 = @splat(-1);
        var mu_s_ids: [40]i32 = @splat(-1);
        var mu_b_ids: [40]i32 = @splat(-1);
        const b_moe_act = try VkBuf.alloc(vk, m4_mult * TK * MI * 2);
        const b_moe_ys = try VkBuf.alloc(vk, m4_mult * TK * D * 2);
        const b_sh_act = try VkBuf.alloc(vk, m4_mult * MI * 2);
        const b_mlp_out = try VkBuf.alloc(vk, m4_mult * D * 2);
        const b_ple_emb = try VkBuf.alloc(vk, m4_mult * mc.ple_dim * 2);
        const b_ple_kv = try VkBuf.alloc(vk, m4_mult * (W + D) * 2);
        const b_ple_gated = try VkBuf.alloc(vk, m4_mult * W * 2);
        const b_ple_normed = try VkBuf.alloc(vk, m4_mult * W * 2);
        const b_ple_tail = try VkBuf.alloc(vk, (if (want_mtp) @as(usize, 5) else 1) * (mc.ple_conv - 1) * mc.ngram * W * 2);
        @memset(b_ple_tail.asU16(), 0);
        const b_logits = try VkBuf.alloc(vk, m4_mult * VOCAB * 2);
        // 4 slots * 64 entries * 8 bytes = 2048 bytes (each slot 512-byte aligned)
        const b_dry = try VkBuf.alloc(vk, 4 * dry.MAX_CANDIDATES * @sizeOf(dry.Candidate));

        const ts_info = try openTsPack(a, D, MI, NE);
        if (ts_info != null and exp_bits != 4) return error.TsPackNeedsDefaultBits;
        var ec = try ExpertCache.init(a, vk, cache_mb, MI, D, exp_bits, if (ts_info) |t| t.stride else 0, if (ts_info) |t| t.all_one_plane else false);
        var ts_sets: [10]i32 = @splat(-1);
        var ts_bufs: [2]VkBuf = undefined;
        var spec_tile_bufs: [4]VkBuf = undefined;
        var chain_bufs: [2]VkBuf = undefined;
        var s_chain_plan: i32 = -1;
        var s_ts_gu_chain: [6]i32 = @splat(-1);
        var s_ts_dn_chain: [6]i32 = @splat(-1);
        var ts_sin_id: i32 = -1;
        var ts_smid_id: i32 = -1;
        var b_ts_h_id: i32 = -1;
        if (ts_info) |t| {
            ec.ts_on = true;
            ec.ts_fd = t.fd;
            ec.ts_dir_fd = t.dir_fd;
            ec.ts_ents = t.ents;
            ec.ts_part_max = t.part_max;
            ec.ts_source_sig = t.source_sig;
            const b_ts_xr = try VkBuf.alloc(vk, 4 * D * 4);
            const b_ts_h = try VkBuf.alloc(vk, 4 * TK * MI * 4);
            b_ts_h_id = b_ts_h.id;
            const b_ts_hr = try VkBuf.alloc(vk, 4 * TK * MI * 4);
            const b_ts_sin = try VkBuf.alloc(vk, D);
            const b_ts_smid = try VkBuf.alloc(vk, MI);
            const b_st_hit = try VkBuf.alloc(vk, 32 * 16);
            const b_sp_hit = try VkBuf.alloc(vk, 32 * 8);
            const b_st_miss = try VkBuf.alloc(vk, 32 * 16);
            const b_sp_miss = try VkBuf.alloc(vk, 32 * 8);
            const b_union_chain = try VkBuf.alloc(vk, 6 * 16 * 16);
            const b_ind_chain = try VkBuf.alloc(vk, 6 * 128 * 4);
            @memset(b_ind_chain.asU32(), 0);
            chain_bufs = .{ b_union_chain, b_ind_chain };
            spec_tile_bufs = .{ b_st_hit, b_sp_hit, b_st_miss, b_sp_miss };
            ts_sin_id = b_ts_sin.id;
            ts_smid_id = b_ts_smid.id;
            @memcpy(b_ts_sin.ptr[0..D], @as([]const u8, @ptrCast(t.signs_in)));
            @memcpy(b_ts_smid.ptr[0..MI], @as([]const u8, @ptrCast(t.signs_mid)));
            ts_bufs = .{ b_ts_xr, b_moe_ys };
            ts_sets[0] = c.tf_vk_l0_make_set(vk, c.VK_PIPE_TS_ROT_BF16, &[_]i32{ b_mixed.id, b_ts_sin.id, b_ts_xr.id }, 3);
            ts_sets[1] = c.tf_vk_l0_make_set(vk, c.VK_PIPE_TS_GATE_UP_M2, &[_]i32{ b_ts_xr.id, ec.b_w0.id, ec.b_w1.id, ec.b_union.id, ec.b_ts_sinfo.id, b_ts_h.id, ec.b_w2.id, ec.b_w3.id }, 8);
            ts_sets[2] = c.tf_vk_l0_make_set(vk, c.VK_PIPE_TS_ROT_F32, &[_]i32{ b_ts_h.id, b_ts_smid.id, b_ts_hr.id }, 3);
            ts_sets[3] = c.tf_vk_l0_make_set(vk, c.VK_PIPE_TS_DOWN_M2, &[_]i32{ b_ts_hr.id, ec.b_w0.id, ec.b_w1.id, ec.b_union.id, ec.b_ts_sinfo.id, b_moe_ys.id, ec.b_w2.id, ec.b_w3.id }, 8);
            ts_sets[4] = c.tf_vk_l0_make_set(vk, c.VK_PIPE_TS_GATE_UP_M2, &[_]i32{ b_ts_xr.id, ec.b_w0.id, ec.b_w1.id, ec.b_union_hit.id, ec.b_ts_sinfo.id, b_ts_h.id, ec.b_w2.id, ec.b_w3.id }, 8);
            ts_sets[5] = c.tf_vk_l0_make_set(vk, c.VK_PIPE_TS_DOWN_M2, &[_]i32{ b_ts_hr.id, ec.b_w0.id, ec.b_w1.id, ec.b_union_hit.id, ec.b_ts_sinfo.id, b_moe_ys.id, ec.b_w2.id, ec.b_w3.id }, 8);
            ts_sets[6] = c.tf_vk_l0_make_set(vk, c.VK_PIPE_TS_GATE_UP_MB, &[_]i32{ b_ts_xr.id, ec.b_w0.id, ec.b_w1.id, b_st_hit.id, b_sp_hit.id, ec.b_ts_sinfo.id, b_ts_h.id, ec.b_w2.id, ec.b_w3.id }, 9);
            ts_sets[7] = c.tf_vk_l0_make_set(vk, c.VK_PIPE_TS_DOWN_MB, &[_]i32{ b_ts_hr.id, ec.b_w0.id, ec.b_w1.id, b_st_hit.id, b_sp_hit.id, ec.b_ts_sinfo.id, b_moe_ys.id, ec.b_w2.id, ec.b_w3.id }, 9);
            ts_sets[8] = c.tf_vk_l0_make_set(vk, c.VK_PIPE_TS_GATE_UP_MB, &[_]i32{ b_ts_xr.id, ec.b_w0.id, ec.b_w1.id, b_st_miss.id, b_sp_miss.id, ec.b_ts_sinfo.id, b_ts_h.id, ec.b_w2.id, ec.b_w3.id }, 9);
            ts_sets[9] = c.tf_vk_l0_make_set(vk, c.VK_PIPE_TS_DOWN_MB, &[_]i32{ b_ts_hr.id, ec.b_w0.id, ec.b_w1.id, b_st_miss.id, b_sp_miss.id, ec.b_ts_sinfo.id, b_moe_ys.id, ec.b_w2.id, ec.b_w3.id }, 9);
            s_chain_plan = c.tf_vk_l0_make_set(vk, c.VK_PIPE_TS_CHAIN_PLAN_M2, &[_]i32{ b_picks.id, ec.b_k2s.id, b_union_chain.id, b_ind_chain.id }, 4);
            for (0..6) |ci| {
                const u_off: u64 = @as(u64, ci) * 256;
                const o_c = [_]u64{ 0, 0, 0, u_off, 0, 0, 0, 0 };
                const r_c = [_]u64{ 0, 0, 0, 256, 0, 0, 0, 0 };
                s_ts_gu_chain[ci] = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_TS_GATE_UP_M2, &[_]i32{ b_ts_xr.id, ec.b_w0.id, ec.b_w1.id, b_union_chain.id, ec.b_ts_sinfo.id, b_ts_h.id, ec.b_w2.id, ec.b_w3.id }, &o_c, &r_c, 8);
                s_ts_dn_chain[ci] = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_TS_DOWN_M2, &[_]i32{ b_ts_hr.id, ec.b_w0.id, ec.b_w1.id, b_union_chain.id, ec.b_ts_sinfo.id, b_moe_ys.id, ec.b_w2.id, ec.b_w3.id }, &o_c, &r_c, 8);
            }
        }
        const load_scratch = try a.alloc(u8, 34 * 1024 * 1024);
        defer a.free(load_scratch);

        var ple_policy = try ngram.Policy.init(a, mc.ngram, mc.ngram_heads, mc.vocab, mc.ple_eos, mc.ngram_vocab, mc.seed, 0);
        errdefer ple_policy.deinit();
        const ple_heads = (mc.ngram - 1) * mc.ngram_heads;
        const ple_info = try ple_decode.detectFormatAndScale(&r, "model.language_model.layers.1.ple.ple_embedding.ngram_embedding", mc.ple_dim / ple_heads);

        var layers: [40]LayerSets = undefined;
        var nb: [200]u8 = undefined;
        for (0..mc.layers) |L| {
            const is_lin = mc.kinds[L] == .linear_attention;
            const has_ple = mc.ple[L];
            var ls: LayerSets = .{ .layer_idx = @intCast(L), .is_linear = is_lin, .has_ple = has_ple };

            if (has_ple) {
                const pk = try loadDenseChunked(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.ple.key_proj.weight", .{L}), W, @intCast(mc.ple_dim), load_scratch, q4_mode);
                const pv = try loadDenseChunked(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.ple.value_proj.weight", .{L}), D, @intCast(mc.ple_dim), load_scratch, q4_mode);
                const pks = try loadF32Vec(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.ple.norm_key.weight", .{L}), W, centered, load_scratch);
                const pqs = try loadF32Vec(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.ple.norm_query.weight", .{L}), W, centered, load_scratch);
                const pcs = try loadF32Vec(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.ple.norm_conv.weight", .{L}), W, centered, load_scratch);
                const pcw = try loadF32Vec(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.ple.conv1d.weight", .{L}), W * mc.ple_conv, false, load_scratch);
                ls.s_ple_key = c.tf_vk_l0_make_set(vk, if (want_mtp) p_gemv_m2 else p_gemv, &[_]i32{ b_ple_emb.id, pk.w.id, pk.s.id, pk.b.id, b_ple_kv.id }, 5);
                ls.s_ple_val = c.tf_vk_l0_make_set(vk, if (want_mtp) p_gemv_m2 else p_gemv, &[_]i32{ b_ple_emb.id, pv.w.id, pv.s.id, pv.b.id, b_ple_kv.id }, 5);
                ls.s_ple_gate = c.tf_vk_l0_make_set(vk, c.VK_PIPE_PLE_GATE, &[_]i32{ b_ple_kv.id, b_h.id, pks.id, pqs.id, pcs.id, b_ple_gated.id, b_ple_normed.id }, 7);
                ls.s_ple_conv = c.tf_vk_l0_make_set(vk, if (want_mtp) c.VK_PIPE_PLE_CONV_M2 else c.VK_PIPE_PLE_CONV, &[_]i32{ b_ple_tail.id, b_ple_normed.id, pcw.id, b_ple_gated.id, b_h.id }, 5);
                if (want_mtp) {
                    const r_pg = [_]u64{ (W + D) * 2, W * 2, 0, 0, 0, W * 2, W * 2 };
                    const o_pg1 = [_]u64{ (W + D) * 2, W * 2, 0, 0, 0, W * 2, W * 2 };
                    ls.s_ple_gate_t1 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_PLE_GATE, &[_]i32{ b_ple_kv.id, b_h.id, pks.id, pqs.id, pcs.id, b_ple_gated.id, b_ple_normed.id }, &o_pg1, &r_pg, 7);
                    const o_pg2 = [_]u64{ 2 * (W + D) * 2, 2 * W * 2, 0, 0, 0, 2 * W * 2, 2 * W * 2 };
                    ls.s_ple_gate_t2 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_PLE_GATE, &[_]i32{ b_ple_kv.id, b_h.id, pks.id, pqs.id, pcs.id, b_ple_gated.id, b_ple_normed.id }, &o_pg2, &r_pg, 7);
                    const o_pg3 = [_]u64{ 3 * (W + D) * 2, 3 * W * 2, 0, 0, 0, 3 * W * 2, 3 * W * 2 };
                    ls.s_ple_gate_t3 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_PLE_GATE, &[_]i32{ b_ple_kv.id, b_h.id, pks.id, pqs.id, pcs.id, b_ple_gated.id, b_ple_normed.id }, &o_pg3, &r_pg, 7);
                }
            }

            const an = try loadF32Vec(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.attn_hyper_connection.hc_norm.weight", .{L}), W, centered, load_scratch);
            const ad = try loadDenseChunked(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.attn_hyper_connection.input_mix_weight_down.weight", .{L}), LR, W, load_scratch, q4_mode);
            const au = try loadDenseHcUp(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.attn_hyper_connection.input_mix_weight_up.weight", .{L}), S, D, LR, load_scratch, q4_mode);
            const ai = try loadBf16(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.attn_hyper_connection.block_inject_weight.weight", .{L}), S * W, load_scratch);
            an_ids[L] = an.id;
            ad_w_ids[L] = ad.w.id; ad_s_ids[L] = ad.s.id; ad_b_ids[L] = ad.b.id;
            ai_ids[L] = ai.id;
            au_w_ids[L] = au.w.id; au_s_ids[L] = au.s.id; au_b_ids[L] = au.b.id;
            // Bind b_mlp_out on L>=1 (unused when do_wb=0; enables fused MLP writeback+attn_norm when do_wb=1!).
            const an_br_id = if (want_mtp and !has_ple and L > 0) b_mlp_out.id else b_branch.id;
            ls.s_attn_norm = c.tf_vk_l0_make_set(vk, if (want_mtp) c.VK_PIPE_HC_WB_NORM_M2 else c.VK_PIPE_HC_WB_NORM, &[_]i32{ b_h.id, an_br_id, b_inj.id, an.id, b_normed.id }, 5);
            ls.s_attn_down = c.tf_vk_l0_make_set(vk, if (want_mtp) p_gemv_sn_m2 else p_gemv_sn, &[_]i32{ b_normed.id, ad.w.id, ad.s.id, ad.b.id, b_low.id }, 5);
            ls.s_attn_inj = c.tf_vk_l0_make_set(vk, if (want_mtp) c.VK_PIPE_BF16_GEMV_M2 else c.VK_PIPE_BF16_GEMV, &[_]i32{ b_normed.id, ai.id, b_inj.id }, 3);
            ls.s_attn_up = c.tf_vk_l0_make_set(vk, if (want_mtp) p_hc_up_m2 else p_hc_up, &[_]i32{ b_low.id, au.w.id, au.s.id, au.b.id, b_normed.id, b_mixed.id }, 6);
            if (want_mtp) {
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
                const q8p = if (want_mtp) p_gemv_m2 else p_gemv;
                if (want_mtp) {
                    var nb0: [200]u8 = undefined;
                    var nb1: [200]u8 = undefined;
                    var nb2: [200]u8 = undefined;
                    var nb3: [200]u8 = undefined;
                    const names = [_][]const u8{
                        try std.fmt.bufPrint(&nb0, "model.language_model.layers.{d}.linear_attn.in_proj_qkv.weight", .{L}),
                        try std.fmt.bufPrint(&nb1, "model.language_model.layers.{d}.linear_attn.in_proj_z.weight", .{L}),
                        try std.fmt.bufPrint(&nb2, "model.language_model.layers.{d}.linear_attn.in_proj_b.weight", .{L}),
                        try std.fmt.bufPrint(&nb3, "model.language_model.layers.{d}.linear_attn.in_proj_a.weight", .{L}),
                    };
                    const ns = [_]u32{ CH, VW, VH, VH };
                    const wproj = try loadDenseConcat(vk, &r, &names, &ns, D, load_scratch, q4_mode);
                    ls.s_gdn_proj = c.tf_vk_l0_make_set(vk, q8p, &[_]i32{ b_mixed.id, wproj.w.id, wproj.s.id, wproj.b.id, b_gdn_in.id }, 5);
                    if (want_hmx_prefill) {
                        const row_b: usize = @as(usize, D) / 2;
                        ls.hmx_qkv = c.tf_hmx_pack_q4_from_vk(wproj.w.ptr, wproj.s.asU16().ptr, wproj.b.asU16().ptr, CH, D);
                        ls.hmx_z = c.tf_hmx_pack_q4_from_vk(wproj.w.ptr + @as(usize, CH) * row_b, wproj.s.asU16().ptr + CH, wproj.b.asU16().ptr + CH, VW, D);
                        // Tiny b/a projections (VH=32/48, ~32-48 KB each) needed separately for HMX prefill's GPU a/b pass.
                        const wb = try loadDenseChunked(vk, &r, names[2], VH, D, load_scratch, q4_mode);
                        const wa = try loadDenseChunked(vk, &r, names[3], VH, D, load_scratch, q4_mode);
                        ls.wb_w_id = wb.w.id;
                        ls.wb_s_id = wb.s.id;
                        ls.wb_b_id = wb.b.id;
                        ls.wa_w_id = wa.w.id;
                        ls.wa_s_id = wa.s.id;
                        ls.wa_b_id = wa.b.id;
                        ls.s_b = c.tf_vk_l0_make_set(vk, q8p, &[_]i32{ b_mixed.id, wb.w.id, wb.s.id, wb.b.id, b_gdn_in.id }, 5);
                        ls.s_a = c.tf_vk_l0_make_set(vk, q8p, &[_]i32{ b_mixed.id, wa.w.id, wa.s.id, wa.b.id, b_gdn_in.id }, 5);
                    }
                } else {
                    const wqkv = try loadDenseChunked(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.linear_attn.in_proj_qkv.weight", .{L}), CH, D, load_scratch, q4_mode);
                    const wz = try loadDenseChunked(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.linear_attn.in_proj_z.weight", .{L}), VW, D, load_scratch, q4_mode);
                    const wb = try loadDenseChunked(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.linear_attn.in_proj_b.weight", .{L}), VH, D, load_scratch, q4_mode);
                    const wa = try loadDenseChunked(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.linear_attn.in_proj_a.weight", .{L}), VH, D, load_scratch, q4_mode);
                    ls.wb_w_id = wb.w.id;
                    ls.wb_s_id = wb.s.id;
                    ls.wb_b_id = wb.b.id;
                    ls.wa_w_id = wa.w.id;
                    ls.wa_s_id = wa.s.id;
                    ls.wa_b_id = wa.b.id;
                    ls.s_qkv = c.tf_vk_l0_make_set(vk, q8p, &[_]i32{ b_mixed.id, wqkv.w.id, wqkv.s.id, wqkv.b.id, b_gdn_in.id }, 5);
                    ls.s_z = c.tf_vk_l0_make_set(vk, q8p, &[_]i32{ b_mixed.id, wz.w.id, wz.s.id, wz.b.id, b_gdn_in.id }, 5);
                    ls.s_b = c.tf_vk_l0_make_set(vk, q8p, &[_]i32{ b_mixed.id, wb.w.id, wb.s.id, wb.b.id, b_gdn_in.id }, 5);
                    ls.s_a = c.tf_vk_l0_make_set(vk, q8p, &[_]i32{ b_mixed.id, wa.w.id, wa.s.id, wa.b.id, b_gdn_in.id }, 5);
                    if (want_hmx_prefill) {
                        ls.hmx_qkv = c.tf_hmx_pack_q4_from_vk(wqkv.w.ptr, wqkv.s.asU16().ptr, wqkv.b.asU16().ptr, wqkv.n, wqkv.k);
                        ls.hmx_z = c.tf_hmx_pack_q4_from_vk(wz.w.ptr, wz.s.asU16().ptr, wz.b.asU16().ptr, wz.n, wz.k);
                    }
                }
                const wout = try loadDenseChunked(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.linear_attn.out_proj.weight", .{L}), D, VW, load_scratch, q4_mode);
                const cw = try loadF32Vec(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.linear_attn.conv1d.weight", .{L}), CH * 4, false, load_scratch);
                const alog = try loadF32Vec(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.linear_attn.A_log", .{L}), VH, false, load_scratch);
                const dt = try loadF32Vec(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.linear_attn.dt_bias", .{L}), VH, false, load_scratch);
                const gnorm = try loadF32Vec(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.linear_attn.norm.weight", .{L}), 128, false, load_scratch);
                const b_conv = try VkBuf.alloc(vk, (if (want_mtp) @as(usize, 5) else 1) * 3 * CH * 2);
                const b_state = try VkBuf.alloc(vk, m2_mult * VH * 128 * 128 * 4);
                const b_undo = try VkBuf.alloc(vk, (if (want_mtp) @as(usize, 3) else 1) * VH * 260 * 4);
                @memset(b_conv.asU16(), 0);
                @memset(b_state.asF32(), 0);
                @memset(b_undo.asF32(), 0);
                ls.b_conv = b_conv;
                ls.b_state = b_state;
                ls.b_undo = b_undo;
                ls.cw_id = cw.id;
                ls.alog_id = alog.id;
                ls.dt_id = dt.id;
                ls.gnorm_id = gnorm.id;
                ls.s_gdn_front = c.tf_vk_l0_make_set(vk, if (want_mtp) c.VK_PIPE_GDN_FRONT_M2 else c.VK_PIPE_GDN_FRONT, &[_]i32{ b_gdn_in.id, b_conv.id, cw.id, b_gdn_front.id }, 4);
                ls.s_gdn_recur = if (want_mtp)
                    c.tf_vk_l0_make_set(vk, c.VK_PIPE_GDN_RECUR_M2, &[_]i32{ b_gdn_in.id, b_gdn_front.id, b_state.id, alog.id, dt.id, gnorm.id, b_gdn_out.id, b_undo.id }, 8)
                else
                    c.tf_vk_l0_make_set(vk, c.VK_PIPE_GDN_RECUR, &[_]i32{ b_gdn_in.id, b_gdn_front.id, b_state.id, alog.id, dt.id, gnorm.id, b_gdn_out.id }, 7);
                ls.s_wout = c.tf_vk_l0_make_set(vk, if (want_mtp) p_gemv_sn_m2 else p_gemv_sn, &[_]i32{ b_gdn_out.id, wout.w.id, wout.s.id, wout.b.id, b_branch.id }, 5);
                if (want_hmx_prefill) {
                    ls.hmx_wout = c.tf_hmx_pack_q4_from_vk(wout.w.ptr, wout.s.asU16().ptr, wout.b.asU16().ptr, wout.n, wout.k);
                }
            } else {
                const q8p = if (want_mtp) p_gemv_m2 else p_gemv;
                const q8s = if (want_mtp) p_gemv_sn_m2 else p_gemv_sn;
                if (want_mtp) {
                    var nb0: [200]u8 = undefined;
                    var nb1: [200]u8 = undefined;
                    var nb2: [200]u8 = undefined;
                    const names = [_][]const u8{
                        try std.fmt.bufPrint(&nb0, "model.language_model.layers.{d}.self_attn.q_proj.weight", .{L}),
                        try std.fmt.bufPrint(&nb1, "model.language_model.layers.{d}.self_attn.k_proj.weight", .{L}),
                        try std.fmt.bufPrint(&nb2, "model.language_model.layers.{d}.self_attn.v_proj.weight", .{L}),
                    };
                    const nq2: u32 = NQ * 2 * HD;
                    const nkv: u32 = NKV * HD;
                    const ns = [_]u32{ nq2, nkv, nkv };
                    const wqkv = try loadDenseConcat(vk, &r, &names, &ns, D, load_scratch, q4_mode);
                    ls.s_qsa_qkv = c.tf_vk_l0_make_set(vk, q8p, &[_]i32{ b_mixed.id, wqkv.w.id, wqkv.s.id, wqkv.b.id, b_qsa_in.id }, 5);
                    if (want_hmx_prefill) {
                        const row_b: usize = @as(usize, D) / 2;
                        ls.hmx_q = c.tf_hmx_pack_q4_from_vk(wqkv.w.ptr, wqkv.s.asU16().ptr, wqkv.b.asU16().ptr, nq2, D);
                        ls.hmx_k = c.tf_hmx_pack_q4_from_vk(wqkv.w.ptr + @as(usize, nq2) * row_b, wqkv.s.asU16().ptr + nq2, wqkv.b.asU16().ptr + nq2, nkv, D);
                        ls.hmx_v = c.tf_hmx_pack_q4_from_vk(wqkv.w.ptr + @as(usize, nq2 + nkv) * row_b, wqkv.s.asU16().ptr + nq2 + nkv, wqkv.b.asU16().ptr + nq2 + nkv, nkv, D);
                    }
                } else {
                    const wq = try loadDenseChunked(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.self_attn.q_proj.weight", .{L}), NQ * 2 * HD, D, load_scratch, q4_mode);
                    const wk = try loadDenseChunked(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.self_attn.k_proj.weight", .{L}), NKV * HD, D, load_scratch, q4_mode);
                    const wv = try loadDenseChunked(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.self_attn.v_proj.weight", .{L}), NKV * HD, D, load_scratch, q4_mode);
                    ls.s_q = c.tf_vk_l0_make_set(vk, q8p, &[_]i32{ b_mixed.id, wq.w.id, wq.s.id, wq.b.id, b_qsa_in.id }, 5);
                    ls.s_k = c.tf_vk_l0_make_set(vk, q8s, &[_]i32{ b_mixed.id, wk.w.id, wk.s.id, wk.b.id, b_qsa_in.id }, 5);
                    ls.s_v = c.tf_vk_l0_make_set(vk, q8s, &[_]i32{ b_mixed.id, wv.w.id, wv.s.id, wv.b.id, b_qsa_in.id }, 5);
                    if (want_hmx_prefill) {
                        ls.hmx_q = c.tf_hmx_pack_q4_from_vk(wq.w.ptr, wq.s.asU16().ptr, wq.b.asU16().ptr, wq.n, wq.k);
                        ls.hmx_k = c.tf_hmx_pack_q4_from_vk(wk.w.ptr, wk.s.asU16().ptr, wk.b.asU16().ptr, wk.n, wk.k);
                        ls.hmx_v = c.tf_hmx_pack_q4_from_vk(wv.w.ptr, wv.s.asU16().ptr, wv.b.asU16().ptr, wv.n, wv.k);
                    }
                }
                const wo = try loadDenseChunked(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.self_attn.o_proj.weight", .{L}), D, NQ * HD, load_scratch, q4_mode);
                const qn = try loadF32Vec(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.self_attn.q_norm.weight", .{L}), HD, centered, load_scratch);
                const kn = try loadF32Vec(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.self_attn.k_norm.weight", .{L}), HD, centered, load_scratch);
                const b_kc = try VkBuf.alloc(vk, MAX_CTX * NKV * HD * 2);
                const b_vc = try VkBuf.alloc(vk, MAX_CTX * NKV * HD * 2);
                ls.b_kc_id = b_kc.id;
                ls.b_vc_id = b_vc.id;
                ls.b_qn_id = qn.id;
                ls.b_kn_id = kn.id;
                ls.s_qsa_prep = c.tf_vk_l0_make_set(vk, c.VK_PIPE_QSA_PREP, &[_]i32{ b_qsa_in.id, qn.id, kn.id, b_qsa_q.id, b_kc.id, b_vc.id }, 6);
                ls.s_qsa_attn = c.tf_vk_l0_make_set(vk, c.VK_PIPE_QSA_ATTN, &[_]i32{ b_qsa_q.id, b_qsa_in.id, b_kc.id, b_vc.id, b_qsa_out.id }, 5);
                ls.s_wout = c.tf_vk_l0_make_set(vk, q8s, &[_]i32{ b_qsa_out.id, wo.w.id, wo.s.id, wo.b.id, b_branch.id }, 5);
                if (want_hmx_prefill) {
                    ls.hmx_wout = c.tf_hmx_pack_q4_from_vk(wo.w.ptr, wo.s.asU16().ptr, wo.b.asU16().ptr, wo.n, wo.k);
                }
                if (want_mtp) {
                    ls.s_qsa_prep_m2 = c.tf_vk_l0_make_set(vk, c.VK_PIPE_QSA_PREP_MB, &[_]i32{ b_qsa_in.id, qn.id, kn.id, b_qsa_q.id, b_kc.id, b_vc.id }, 6);
                    ls.s_qsa_attn_m2 = c.tf_vk_l0_make_set(vk, c.VK_PIPE_QSA_ATTN_MB, &[_]i32{ b_qsa_q.id, b_qsa_in.id, b_kc.id, b_vc.id, b_qsa_out.id }, 5);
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
            const mu = try loadDenseHcUp(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp_hyper_connection.input_mix_weight_up.weight", .{L}), S, D, LR, load_scratch, q4_mode);
            const mi = try loadBf16(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp_hyper_connection.block_inject_weight.weight", .{L}), S * W, load_scratch);
            const wr = try loadBf16(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp.gate.weight", .{L}), NE * D, load_scratch);
            const wg = try loadBf16(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp.shared_expert_gate.weight", .{L}), D, load_scratch);
            const sg = try loadDenseChunked(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp.shared_expert.gate_proj.weight", .{L}), MI, D, load_scratch, q4_mode);
            const su = try loadDenseChunked(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp.shared_expert.up_proj.weight", .{L}), MI, D, load_scratch, q4_mode);
            const sd = try loadDenseChunked(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp.shared_expert.down_proj.weight", .{L}), D, MI, load_scratch, q4_mode);

            ls.s_mlp_wbnorm = c.tf_vk_l0_make_set(vk, if (want_mtp) c.VK_PIPE_HC_WB_NORM_M2 else c.VK_PIPE_HC_WB_NORM, &[_]i32{ b_h.id, b_branch.id, b_inj.id, mn.id, b_normed.id }, 5);
            ls.s_mlp_down = c.tf_vk_l0_make_set(vk, if (want_mtp) p_gemv_sn_m2 else p_gemv_sn, &[_]i32{ b_normed.id, md.w.id, md.s.id, md.b.id, b_low.id }, 5);
            ls.s_mlp_inj = c.tf_vk_l0_make_set(vk, if (want_mtp) c.VK_PIPE_BF16_GEMV_M2 else c.VK_PIPE_BF16_GEMV, &[_]i32{ b_normed.id, mi.id, b_inj.id }, 3);
            ls.s_mlp_up = c.tf_vk_l0_make_set(vk, if (want_mtp) p_hc_up_m2 else p_hc_up, &[_]i32{ b_low.id, mu.w.id, mu.s.id, mu.b.id, b_normed.id, b_mixed.id }, 6);
            ls.s_router_logits = c.tf_vk_l0_make_set(vk, if (want_mtp) c.VK_PIPE_ROUTER_LOGITS_M2 else c.VK_PIPE_ROUTER_LOGITS, &[_]i32{ b_mixed.id, wr.id, wg.id, b_rlog.id }, 4);
            wr_ids[L] = wr.id;
            wg_ids[L] = wg.id;
            mn_ids[L] = mn.id;
            md_w_ids[L] = md.w.id; md_s_ids[L] = md.s.id; md_b_ids[L] = md.b.id;
            mi_ids[L] = mi.id;
            mu_w_ids[L] = mu.w.id; mu_s_ids[L] = mu.s.id; mu_b_ids[L] = mu.b.id;
            ls.s_sh_gua = c.tf_vk_l0_make_set(vk, if (want_mtp) p_sh_gua_m2 else p_sh_gua, &[_]i32{ b_mixed.id, sg.w.id, sg.s.id, sg.b.id, su.w.id, su.s.id, su.b.id, b_sh_act.id }, 8);
            ls.s_sh_down = c.tf_vk_l0_make_set(vk, if (want_mtp) p_gemv_sn_m2 else p_gemv_sn, &[_]i32{ b_sh_act.id, sd.w.id, sd.s.id, sd.b.id, b_mlp_out.id }, 5);
            ls.sg_w_id = sg.w.id;
            ls.sg_s_id = sg.s.id;
            ls.sg_b_id = sg.b.id;
            ls.su_w_id = su.w.id;
            ls.su_s_id = su.s.id;
            ls.su_b_id = su.b.id;
            ls.sd_w_id = sd.w.id;
            ls.sd_s_id = sd.s.id;
            ls.sd_b_id = sd.b.id;
            if (want_mtp) {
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
            layers[L].s_pf_router_logits = c.tf_vk_l0_make_set(vk, if (want_mtp) c.VK_PIPE_ROUTER_LOGITS_M2 else c.VK_PIPE_ROUTER_LOGITS, &[_]i32{ b_mixed.id, wr_ids[L + 1], wg_ids[L + 1], b_pf_logs.id }, 4);
        }

        const fn_norm = try loadF32Vec(vk, &r, "model.language_model.hyper_connection_mixer.hc_norm.weight", W, centered, load_scratch);
        const fn_down = try loadDenseChunked(vk, &r, "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight", LR, W, load_scratch, q4_mode);
        const fn_up = try loadDenseHcUp(vk, &r, "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", S, D, LR, load_scratch, q4_mode);
        const w_lm = try loadDenseChunked(vk, &r, "lm_head.weight", VOCAB, D, load_scratch, q4_lm);

        var s_final_norm_t1: i32 = -1;
        var s_final_up_t1: i32 = -1;
        var s_argmax_p1_t1: i32 = -1;
        var s_argmax_p2_t1: i32 = -1;
        var s_argmax_p1_t2: i32 = -1;
        var s_argmax_p2_t2: i32 = -1;
        var s_argmax_p1_t3: i32 = -1;
        var s_argmax_p2_t3: i32 = -1;
        var s_dry_p1: i32 = -1;
        var s_dry_p2: i32 = -1;
        var s_dry_p3: i32 = -1;
        const dry_slot_bytes: u64 = dry.MAX_CANDIDATES * @sizeOf(dry.Candidate);
        const o_dry0 = [_]u64{ 0, 0 };
        const r_dry0 = [_]u64{ VOCAB * 2, dry_slot_bytes };
        const s_dry_p0 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_DRY_PENALTY, &[_]i32{ b_logits.id, b_dry.id }, &o_dry0, &r_dry0, 2);
        var s_route_topk_t1: i32 = -1;
        var s_pf_topk_t1: i32 = -1;
        var s_moe_gus_t1: i32 = -1;
        var s_moe_down_t1: i32 = -1;
        var s_moe_gus_m2: i32 = -1;
        var s_moe_down_m2: i32 = -1;
        var s_combine_t1: i32 = -1;
        var s_wb_t1: i32 = -1;
        var s_combine_m2: i32 = -1;
        var s_wb_m2: i32 = -1;
        var mtp_sets: ?MtpSets = null;

        if (want_mtp) {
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
            const o_a1_2 = [_]u64{ 2 * VOCAB * 2, 2 * 256 * 4, 2 * 256 * 4, 2 * 256 * 4 };
            s_argmax_p1_t2 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_ARGMAX_P1, &[_]i32{ b_logits.id, b_am_pv.id, b_am_pi.id, b_am_pnf.id }, &o_a1_2, &r_a1, 4);
            const o_a2_2 = [_]u64{ 2 * 256 * 4, 2 * 256 * 4, 2 * 256 * 4, 512 };
            s_argmax_p2_t2 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_ARGMAX_P2, &[_]i32{ b_am_pv.id, b_am_pi.id, b_am_pnf.id, b_am_out.id }, &o_a2_2, &r_a2, 4);
            const o_a1_3 = [_]u64{ 3 * VOCAB * 2, 3 * 256 * 4, 3 * 256 * 4, 3 * 256 * 4 };
            s_argmax_p1_t3 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_ARGMAX_P1, &[_]i32{ b_logits.id, b_am_pv.id, b_am_pi.id, b_am_pnf.id }, &o_a1_3, &r_a1, 4);
            const o_a2_3 = [_]u64{ 3 * 256 * 4, 3 * 256 * 4, 3 * 256 * 4, 768 };
            s_argmax_p2_t3 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_ARGMAX_P2, &[_]i32{ b_am_pv.id, b_am_pi.id, b_am_pnf.id, b_am_out.id }, &o_a2_3, &r_a2, 4);
            const o_dry1 = [_]u64{ VOCAB * 2, dry_slot_bytes };
            const r_dry1 = [_]u64{ VOCAB * 2, dry_slot_bytes };
            s_dry_p1 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_DRY_PENALTY, &[_]i32{ b_logits.id, b_dry.id }, &o_dry1, &r_dry1, 2);
            const o_dry2 = [_]u64{ 2 * VOCAB * 2, 2 * dry_slot_bytes };
            s_dry_p2 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_DRY_PENALTY, &[_]i32{ b_logits.id, b_dry.id }, &o_dry2, &r_dry1, 2);
            const o_dry3 = [_]u64{ 3 * VOCAB * 2, 3 * dry_slot_bytes };
            s_dry_p3 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_DRY_PENALTY, &[_]i32{ b_logits.id, b_dry.id }, &o_dry3, &r_dry1, 2);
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
            const o_cb = [_]u64{ TK * D * 2, PICKS_STRIDE_B, D * 2 };
            const r_cb = [_]u64{ TK * D * 2, PICKS_STRIDE_B, D * 2 };
            s_combine_t1 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_MOE_COMBINE, &[_]i32{ b_moe_ys.id, b_wts.id, b_mlp_out.id }, &o_cb, &r_cb, 3);
            const o_wb = [_]u64{ W * 2, D * 2, INJ_STRIDE_B };
            const r_wb = [_]u64{ W * 2, D * 2, INJ_STRIDE_B };
            s_wb_t1 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_WRITEBACK, &[_]i32{ b_h.id, b_mlp_out.id, b_inj.id }, &o_wb, &r_wb, 3);
            s_combine_m2 = c.tf_vk_l0_make_set(vk, c.VK_PIPE_MOE_COMBINE_M2, &[_]i32{ b_moe_ys.id, b_wts.id, b_mlp_out.id }, 3);
            s_wb_m2 = c.tf_vk_l0_make_set(vk, c.VK_PIPE_WRITEBACK_M2, &[_]i32{ b_h.id, b_mlp_out.id, b_inj.id }, 3);

            // Load MTP-1 head dense weights + KV cache (2-slot buffers for fused mtpAbsorbAndDraft!)
            const b_mtp_emb = try VkBuf.alloc(vk, 2 * D * 2);
            const b_mtp_saved_h = try VkBuf.alloc(vk, W * 2);
            const b_mtp_enorm = try VkBuf.alloc(vk, 2 * D * 2);
            const b_mtp_hnorm = try VkBuf.alloc(vk, 2 * W * 2);
            const b_mtp_fe = try VkBuf.alloc(vk, 2 * D * 2);
            const b_mtp_h = try VkBuf.alloc(vk, 2 * W * 2);
            const b_mtp_kc = try VkBuf.alloc(vk, MAX_CTX * NKV * HD * 2);
            const b_mtp_vc = try VkBuf.alloc(vk, MAX_CTX * NKV * HD * 2);

            const ne_w = try loadF32Vec(vk, &r, "mtp.pre_fc_norm_embedding.weight", D, centered, load_scratch);
            const nh_w = try loadF32Vec(vk, &r, "mtp.pre_fc_norm_hidden.weight", W, centered, load_scratch);
            const fc_emb = try loadDenseChunked(vk, &r, "mtp.fc_embedding.weight", D, D, load_scratch, q4_mode);
            const fc_hid = try loadDenseChunked(vk, &r, "mtp.fc_hidden.weight", D, D, load_scratch, q4_mode);
            const m_an = try loadF32Vec(vk, &r, "mtp.layers.0.attn_hyper_connection.hc_norm.weight", W, centered, load_scratch);
            const m_ad = try loadDenseChunked(vk, &r, "mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight", LR, W, load_scratch, q4_mode);
            const m_au = try loadDenseHcUp(vk, &r, "mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight", S, D, LR, load_scratch, q4_mode);
            const m_ai = try loadBf16(vk, &r, "mtp.layers.0.attn_hyper_connection.block_inject_weight.weight", S * W, load_scratch);
            const m_qkv_names = [_][]const u8{
                "mtp.layers.0.self_attn.q_proj.weight",
                "mtp.layers.0.self_attn.k_proj.weight",
                "mtp.layers.0.self_attn.v_proj.weight",
            };
            const m_qkv_ns = [_]u32{ NQ * 2 * HD, NKV * HD, NKV * HD };
            const m_wqkv = try loadDenseConcat(vk, &r, &m_qkv_names, &m_qkv_ns, D, load_scratch, q4_mode);
            const m_wo = try loadDenseChunked(vk, &r, "mtp.layers.0.self_attn.o_proj.weight", D, NQ * HD, load_scratch, q4_mode);
            const m_qn = try loadF32Vec(vk, &r, "mtp.layers.0.self_attn.q_norm.weight", HD, centered, load_scratch);
            const m_kn = try loadF32Vec(vk, &r, "mtp.layers.0.self_attn.k_norm.weight", HD, centered, load_scratch);
            const m_mn = try loadF32Vec(vk, &r, "mtp.layers.0.mlp_hyper_connection.hc_norm.weight", W, centered, load_scratch);
            const m_md = try loadDenseChunked(vk, &r, "mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight", LR, W, load_scratch, q4_mode);
            const m_mu = try loadDenseHcUp(vk, &r, "mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight", S, D, LR, load_scratch, q4_mode);
            const m_mi = try loadBf16(vk, &r, "mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight", S * W, load_scratch);
            const m_wr = try loadBf16(vk, &r, "mtp.layers.0.mlp.gate.weight", NE * D, load_scratch);
            const m_wg = try loadBf16(vk, &r, "mtp.layers.0.mlp.shared_expert_gate.weight", D, load_scratch);
            const m_sg = try loadDenseChunked(vk, &r, "mtp.layers.0.mlp.shared_expert.gate_proj.weight", MI, D, load_scratch, q4_mode);
            const m_su = try loadDenseChunked(vk, &r, "mtp.layers.0.mlp.shared_expert.up_proj.weight", MI, D, load_scratch, q4_mode);
            const m_sd = try loadDenseChunked(vk, &r, "mtp.layers.0.mlp.shared_expert.down_proj.weight", D, MI, load_scratch, q4_mode);
            const m_fn = try loadF32Vec(vk, &r, "mtp.hyper_connection_mixer.hc_norm.weight", W, centered, load_scratch);
            const m_fd = try loadDenseChunked(vk, &r, "mtp.hyper_connection_mixer.input_mix_weight_down.weight", LR, W, load_scratch, q4_mode);
            const m_fu = try loadDenseHcUp(vk, &r, "mtp.hyper_connection_mixer.input_mix_weight_up.weight", S, D, LR, load_scratch, q4_mode);

            const o_pn1 = [_]u64{ 0, W * 2, 0, 0, 0, 0 };
            const r_pn1 = [_]u64{ D * 2, W * 2, 0, 0, D * 2, W * 2 };
            const o_pn1_t1 = [_]u64{ D * 2, W * 2, 0, 0, D * 2, W * 2 };
            const r_pn1_t1 = [_]u64{ D * 2, W * 2, 0, 0, D * 2, W * 2 };
            const o_pn2 = [_]u64{ 0, 2 * W * 2, 0, 0, 0, 0 };
            const o_pn2_t1 = [_]u64{ D * 2, 2 * W * 2, 0, 0, D * 2, W * 2 };
            const o_pn3 = [_]u64{ 0, 3 * W * 2, 0, 0, 0, 0 };
            const o_pn3_t1 = [_]u64{ D * 2, 3 * W * 2, 0, 0, D * 2, W * 2 };
            const o_af_t1 = [_]u64{ D * 2, W * 2 };
            const r_af_t1 = [_]u64{ D * 2, W * 2 };
            const o_mqa_t1 = [_]u64{ NQ * HD * 2, QSA_PW * 2, 0, 0, 0 };
            const r_mqa_t1 = [_]u64{ NQ * HD * 2, QSA_PW * 2, 0, 0, NQ * HD * 2 };
            const o_mmn_t1 = [_]u64{ W * 2, 0, INJ_STRIDE_B, 0, 0 };
            const r_mmn_t1 = [_]u64{ W * 2, D * 2, INJ_STRIDE_B, 0, W * 2 };
            const o_mwb_t1 = [_]u64{ W * 2, 0, 0 };
            const r_mwb_t1 = [_]u64{ W * 2, D * 2, INJ_STRIDE_B };
            const o_mfn_t1 = [_]u64{ W * 2, 0, 0, 0, 0 };
            const r_mfn_t1 = [_]u64{ W * 2, D * 2, INJ_STRIDE_B, 0, W * 2 };
            var fc_hid_sets: [4]i32 = undefined;
            for (0..4) |s_idx| {
                const off_b: u64 = @as(u64, s_idx) * D * 2;
                const o_fh = [_]u64{ off_b, 0, 0, 0, off_b };
                const r_fh = [_]u64{ D * 2, 0, 0, 0, D * 2 };
                fc_hid_sets[s_idx] = c.tf_vk_l0_make_set_ranged(vk, p_gemv, &[_]i32{ b_mtp_hnorm.id, fc_hid.w.id, fc_hid.s.id, fc_hid.b.id, b_mtp_h.id }, &o_fh, &r_fh, 5);
            }
            mtp_sets = .{
                .b_emb = b_mtp_emb,
                .b_saved_h = b_mtp_saved_h,
                .s_pre_norm0 = c.tf_vk_l0_make_set(vk, c.VK_PIPE_MTP_PRE_NORM, &[_]i32{ b_mtp_emb.id, b_h.id, ne_w.id, nh_w.id, b_mtp_enorm.id, b_mtp_hnorm.id }, 6),
                .s_pre_norm1 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_MTP_PRE_NORM, &[_]i32{ b_mtp_emb.id, b_h.id, ne_w.id, nh_w.id, b_mtp_enorm.id, b_mtp_hnorm.id }, &o_pn1, &r_pn1, 6),
                .s_pre_norm1_t1 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_MTP_PRE_NORM, &[_]i32{ b_mtp_emb.id, b_h.id, ne_w.id, nh_w.id, b_mtp_enorm.id, b_mtp_hnorm.id }, &o_pn1_t1, &r_pn1_t1, 6),
                .s_pre_norm2 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_MTP_PRE_NORM, &[_]i32{ b_mtp_emb.id, b_h.id, ne_w.id, nh_w.id, b_mtp_enorm.id, b_mtp_hnorm.id }, &o_pn2, &r_pn1, 6),
                .s_pre_norm2_t1 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_MTP_PRE_NORM, &[_]i32{ b_mtp_emb.id, b_h.id, ne_w.id, nh_w.id, b_mtp_enorm.id, b_mtp_hnorm.id }, &o_pn2_t1, &r_pn1_t1, 6),
                .s_pre_norm3 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_MTP_PRE_NORM, &[_]i32{ b_mtp_emb.id, b_h.id, ne_w.id, nh_w.id, b_mtp_enorm.id, b_mtp_hnorm.id }, &o_pn3, &r_pn1, 6),
                .s_pre_norm3_t1 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_MTP_PRE_NORM, &[_]i32{ b_mtp_emb.id, b_h.id, ne_w.id, nh_w.id, b_mtp_enorm.id, b_mtp_hnorm.id }, &o_pn3_t1, &r_pn1_t1, 6),
                .s_pre_norm_saved = c.tf_vk_l0_make_set(vk, c.VK_PIPE_MTP_PRE_NORM, &[_]i32{ b_mtp_emb.id, b_mtp_saved_h.id, ne_w.id, nh_w.id, b_mtp_enorm.id, b_mtp_hnorm.id }, 6),
                .s_pre_norm_self0 = c.tf_vk_l0_make_set(vk, c.VK_PIPE_MTP_PRE_NORM, &[_]i32{ b_mtp_emb.id, b_mtp_h.id, ne_w.id, nh_w.id, b_mtp_enorm.id, b_mtp_hnorm.id }, 6),
                .s_pre_norm_self1 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_MTP_PRE_NORM, &[_]i32{ b_mtp_emb.id, b_mtp_h.id, ne_w.id, nh_w.id, b_mtp_enorm.id, b_mtp_hnorm.id }, &o_pn1, &r_pn1, 6),
                .s_fc_emb = c.tf_vk_l0_make_set(vk, p_gemv, &[_]i32{ b_mtp_enorm.id, fc_emb.w.id, fc_emb.s.id, fc_emb.b.id, b_mtp_fe.id }, 5),
                .s_fc_emb_m2 = c.tf_vk_l0_make_set(vk, p_gemv_m2, &[_]i32{ b_mtp_enorm.id, fc_emb.w.id, fc_emb.s.id, fc_emb.b.id, b_mtp_fe.id }, 5),
                .s_fc_hid = fc_hid_sets,
                .s_fc_hid_mb = if (q4_mode) c.tf_vk_l0_make_set(vk, c.VK_PIPE_Q4_GEMV_SN_MB, &[_]i32{ b_mtp_hnorm.id, fc_hid.w.id, fc_hid.s.id, fc_hid.b.id, b_mtp_h.id }, 5) else -1,
                .s_add_fe = c.tf_vk_l0_make_set(vk, c.VK_PIPE_MTP_ADD_FE, &[_]i32{ b_mtp_fe.id, b_mtp_h.id }, 2),
                .s_add_fe_t1 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_MTP_ADD_FE, &[_]i32{ b_mtp_fe.id, b_mtp_h.id }, &o_af_t1, &r_af_t1, 2),
                .s_attn_norm = c.tf_vk_l0_make_set(vk, c.VK_PIPE_HC_WB_NORM_M2, &[_]i32{ b_mtp_h.id, b_branch.id, b_inj.id, m_an.id, b_normed.id }, 5),
                .s_attn_down = c.tf_vk_l0_make_set(vk, p_gemv_sn, &[_]i32{ b_normed.id, m_ad.w.id, m_ad.s.id, m_ad.b.id, b_low.id }, 5),
                .s_attn_down_m2 = c.tf_vk_l0_make_set(vk, p_gemv_sn_m2, &[_]i32{ b_normed.id, m_ad.w.id, m_ad.s.id, m_ad.b.id, b_low.id }, 5),
                .s_attn_inj = c.tf_vk_l0_make_set(vk, c.VK_PIPE_BF16_GEMV_M2, &[_]i32{ b_normed.id, m_ai.id, b_inj.id }, 3),
                .s_attn_up = c.tf_vk_l0_make_set(vk, p_hc_up, &[_]i32{ b_low.id, m_au.w.id, m_au.s.id, m_au.b.id, b_normed.id, b_mixed.id }, 6),
                .s_attn_up_m2 = c.tf_vk_l0_make_set(vk, p_hc_up_m2, &[_]i32{ b_low.id, m_au.w.id, m_au.s.id, m_au.b.id, b_normed.id, b_mixed.id }, 6),
                .s_qkv = c.tf_vk_l0_make_set(vk, p_gemv, &[_]i32{ b_mixed.id, m_wqkv.w.id, m_wqkv.s.id, m_wqkv.b.id, b_qsa_in.id }, 5),
                .s_qkv_m2 = c.tf_vk_l0_make_set(vk, p_gemv_m2, &[_]i32{ b_mixed.id, m_wqkv.w.id, m_wqkv.s.id, m_wqkv.b.id, b_qsa_in.id }, 5),
                .s_qsa_prep = c.tf_vk_l0_make_set(vk, c.VK_PIPE_QSA_PREP, &[_]i32{ b_qsa_in.id, m_qn.id, m_kn.id, b_qsa_q.id, b_mtp_kc.id, b_mtp_vc.id }, 6),
                .s_qsa_prep_m2 = c.tf_vk_l0_make_set(vk, c.VK_PIPE_QSA_PREP_MB, &[_]i32{ b_qsa_in.id, m_qn.id, m_kn.id, b_qsa_q.id, b_mtp_kc.id, b_mtp_vc.id }, 6),
                .s_qsa_attn = c.tf_vk_l0_make_set(vk, c.VK_PIPE_QSA_ATTN, &[_]i32{ b_qsa_q.id, b_qsa_in.id, b_mtp_kc.id, b_mtp_vc.id, b_qsa_out.id }, 5),
                .s_qsa_attn_t1 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_QSA_ATTN, &[_]i32{ b_qsa_q.id, b_qsa_in.id, b_mtp_kc.id, b_mtp_vc.id, b_qsa_out.id }, &o_mqa_t1, &r_mqa_t1, 5),
                .s_wout = c.tf_vk_l0_make_set(vk, p_gemv, &[_]i32{ b_qsa_out.id, m_wo.w.id, m_wo.s.id, m_wo.b.id, b_branch.id }, 5),
                .s_mlp_wbnorm = c.tf_vk_l0_make_set(vk, c.VK_PIPE_HC_WB_NORM_M2, &[_]i32{ b_mtp_h.id, b_branch.id, b_inj.id, m_mn.id, b_normed.id }, 5),
                .s_mlp_wbnorm_t1 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_HC_WB_NORM_M2, &[_]i32{ b_mtp_h.id, b_branch.id, b_inj.id, m_mn.id, b_normed.id }, &o_mmn_t1, &r_mmn_t1, 5),
                .s_mlp_down = c.tf_vk_l0_make_set(vk, p_gemv_sn, &[_]i32{ b_normed.id, m_md.w.id, m_md.s.id, m_md.b.id, b_low.id }, 5),
                .s_mlp_inj = c.tf_vk_l0_make_set(vk, c.VK_PIPE_BF16_GEMV_M2, &[_]i32{ b_normed.id, m_mi.id, b_inj.id }, 3),
                .s_mlp_up = c.tf_vk_l0_make_set(vk, p_hc_up, &[_]i32{ b_low.id, m_mu.w.id, m_mu.s.id, m_mu.b.id, b_normed.id, b_mixed.id }, 6),
                .s_router_logits = c.tf_vk_l0_make_set(vk, c.VK_PIPE_ROUTER_LOGITS, &[_]i32{ b_mixed.id, m_wr.id, m_wg.id, b_rlog.id }, 4),
                .s_sh_gua = c.tf_vk_l0_make_set(vk, p_sh_gua, &[_]i32{ b_mixed.id, m_sg.w.id, m_sg.s.id, m_sg.b.id, m_su.w.id, m_su.s.id, m_su.b.id, b_sh_act.id }, 8),
                .s_sh_down = c.tf_vk_l0_make_set(vk, p_gemv, &[_]i32{ b_sh_act.id, m_sd.w.id, m_sd.s.id, m_sd.b.id, b_mlp_out.id }, 5),
                .s_wb = c.tf_vk_l0_make_set(vk, c.VK_PIPE_WRITEBACK, &[_]i32{ b_mtp_h.id, b_mlp_out.id, b_inj.id }, 3),
                .s_wb_t1 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_WRITEBACK, &[_]i32{ b_mtp_h.id, b_mlp_out.id, b_inj.id }, &o_mwb_t1, &r_mwb_t1, 3),
                .s_final_norm = c.tf_vk_l0_make_set(vk, c.VK_PIPE_HC_WB_NORM_M2, &[_]i32{ b_mtp_h.id, b_mlp_out.id, b_inj.id, m_fn.id, b_normed.id }, 5),
                .s_final_norm_t1 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_HC_WB_NORM_M2, &[_]i32{ b_mtp_h.id, b_mlp_out.id, b_inj.id, m_fn.id, b_normed.id }, &o_mfn_t1, &r_mfn_t1, 5),
                .s_final_down = c.tf_vk_l0_make_set(vk, p_gemv_sn, &[_]i32{ b_normed.id, m_fd.w.id, m_fd.s.id, m_fd.b.id, b_low.id }, 5),
                .s_final_up = c.tf_vk_l0_make_set(vk, p_hc_up, &[_]i32{ b_low.id, m_fu.w.id, m_fu.s.id, m_fu.b.id, b_normed.id, b_mixed.id }, 6),
                .s_lm_head = c.tf_vk_l0_make_set(vk, p_lm, &[_]i32{ b_mixed.id, w_lm.w.id, w_lm.s.id, w_lm.b.id, b_logits.id }, 5),
            };
        }

        var ck: ?ChunkPrefill = null;
        var ck_pinned: []bool = &.{};
        const ck_env = envPrefillChunk();
        const ck_tok: u32 = if (ck_env > 0) ck_env else if (ts_info != null and std.c.getenv("TF_VK_PREFILL_CHUNK") == null) 512 else 0;
        if (ck_tok > 0 and ec.slots < 256 + 64) {
            std.debug.print("VK_PREFILL_CHUNK off: expert cache has {d} slots, needs >= 320\n", .{ec.slots});
        } else if (ck_tok > 0) {
            const ut: u32 = if (want_mtp) 2 else 1;
            const units: u32 = @max(@as(u32, 1), ck_tok / ut);
            const h_bytes: u32 = ut * W * 2;
            const sz_mixed: u32 = ut * D * 2;
            const sz_picks: u32 = if (want_mtp) 2 * PICKS_STRIDE_B else (TK + 1) * 4;
            const sz_inj: u32 = if (want_mtp) 2 * INJ_STRIDE_B else S * 2;
            const off_mixed: u32 = h_bytes;
            const off_picks: u32 = off_mixed + sz_mixed;
            const off_wts: u32 = off_picks + sz_picks;
            const off_inj: u32 = off_wts + sz_picks;
            const snap_stride: u32 = ((off_inj + sz_inj + 255) / 256) * 256;
            const ple_bytes: u32 = ut * @as(u32, @intCast(mc.ple_dim)) * 2;
            const ck_h = try VkBuf.alloc(vk, @as(usize, units) * h_bytes);
            const ck_snap = try VkBuf.alloc(vk, @as(usize, units) * snap_stride);
            const ck_ple = try VkBuf.alloc(vk, @as(usize, units) * ple_bytes);
            const ck_umap = try VkBuf.alloc(vk, @as(usize, units) * 256);
            const P = c.VK_PIPE_COPY_U32;
            ck = .{
                .max_tok = units * ut,
                .unit_tok = ut,
                .max_units = units,
                .h_bytes = h_bytes,
                .ple_bytes = ple_bytes,
                .snap_stride = snap_stride,
                .off_mixed = off_mixed,
                .off_picks = off_picks,
                .off_wts = off_wts,
                .off_inj = off_inj,
                .sz_mixed = sz_mixed,
                .sz_picks = sz_picks,
                .sz_inj = sz_inj,
                .b_h = ck_h,
                .b_snap = ck_snap,
                .b_ple = ck_ple,
                .b_umap = ck_umap,
                .s_h_in = c.tf_vk_l0_make_set(vk, P, &[_]i32{ ck_h.id, b_h.id }, 2),
                .s_h_out = c.tf_vk_l0_make_set(vk, P, &[_]i32{ b_h.id, ck_h.id }, 2),
                .s_ple_in = c.tf_vk_l0_make_set(vk, P, &[_]i32{ ck_ple.id, b_ple_emb.id }, 2),
                .s_snap_h = c.tf_vk_l0_make_set(vk, P, &[_]i32{ b_h.id, ck_snap.id }, 2),
                .s_snap_mixed = c.tf_vk_l0_make_set(vk, P, &[_]i32{ b_mixed.id, ck_snap.id }, 2),
                .s_snap_picks = c.tf_vk_l0_make_set(vk, P, &[_]i32{ b_picks.id, ck_snap.id }, 2),
                .s_snap_wts = c.tf_vk_l0_make_set(vk, P, &[_]i32{ b_wts.id, ck_snap.id }, 2),
                .s_snap_inj = c.tf_vk_l0_make_set(vk, P, &[_]i32{ b_inj.id, ck_snap.id }, 2),
                .s_rest_h = c.tf_vk_l0_make_set(vk, P, &[_]i32{ ck_snap.id, b_h.id }, 2),
                .s_rest_mixed = c.tf_vk_l0_make_set(vk, P, &[_]i32{ ck_snap.id, b_mixed.id }, 2),
                .s_rest_picks = c.tf_vk_l0_make_set(vk, P, &[_]i32{ ck_snap.id, b_picks.id }, 2),
                .s_rest_wts = c.tf_vk_l0_make_set(vk, P, &[_]i32{ ck_snap.id, b_wts.id }, 2),
                .s_rest_inj = c.tf_vk_l0_make_set(vk, P, &[_]i32{ ck_snap.id, b_inj.id }, 2),
                .s_umap_in = c.tf_vk_l0_make_set(vk, P, &[_]i32{ ck_umap.id, ec.b_union.id }, 2),
                .pin_list = try a.alloc(i32, 256),
                .n_uniq = try a.alloc(u32, units),
            };
            if (mtp_sets) |ms_ck| {
                const max_t_mtp: usize = @as(usize, units) * ut;
                const b_mec = try VkBuf.alloc(vk, max_t_mtp * D * 2);
                ck.?.b_mtp_emb_ck = b_mec;
                ck.?.s_mtp_emb_in = c.tf_vk_l0_make_set(vk, P, &[_]i32{ b_mec.id, ms_ck.b_emb.id }, 2);
            }
            if (want_hmx_prefill and units * ut <= 1024) {
                const max_t: usize = @as(usize, units) * ut;
                const gdn_stride: usize = if (want_mtp) PW_STRIDE else PW;
                const attn_dim: usize = @max(@as(usize, VW), @as(usize, NQ * HD));
                const b_hm = try VkBuf.alloc(vk, max_t * D * 2);
                const b_hg = try VkBuf.alloc(vk, max_t * gdn_stride * 2);
                const b_hq = try VkBuf.alloc(vk, max_t * QSA_PW * 2);
                const b_ha = try VkBuf.alloc(vk, max_t * attn_dim * 2);
                const b_hb = try VkBuf.alloc(vk, max_t * D * 2);
                const b_hi = try VkBuf.alloc(vk, @as(usize, units) * sz_inj);
                ck.?.hmx_on = true;
                ck.?.b_hmx_mixed = b_hm;
                ck.?.b_hmx_gdn_in = b_hg;
                ck.?.b_hmx_qsa_in = b_hq;
                ck.?.b_hmx_attn_out = b_ha;
                ck.?.b_hmx_branch = b_hb;
                ck.?.b_hmx_inj = b_hi;
                ck.?.s_hmx_mixed_out = c.tf_vk_l0_make_set(vk, P, &[_]i32{ b_mixed.id, b_hm.id }, 2);
                ck.?.s_hmx_mixed_in = c.tf_vk_l0_make_set(vk, P, &[_]i32{ b_hm.id, b_mixed.id }, 2);
                ck.?.s_hmx_gdn_in = c.tf_vk_l0_make_set(vk, P, &[_]i32{ b_hg.id, b_gdn_in.id }, 2);
                ck.?.s_hmx_qsa_in = c.tf_vk_l0_make_set(vk, P, &[_]i32{ b_hq.id, b_qsa_in.id }, 2);
                ck.?.s_hmx_gdn_out = c.tf_vk_l0_make_set(vk, P, &[_]i32{ b_gdn_out.id, b_ha.id }, 2);
                ck.?.s_hmx_qsa_out = c.tf_vk_l0_make_set(vk, P, &[_]i32{ b_qsa_out.id, b_ha.id }, 2);
                ck.?.s_hmx_branch_in = c.tf_vk_l0_make_set(vk, P, &[_]i32{ b_hb.id, b_branch.id }, 2);
                ck.?.s_hmx_inj_out = c.tf_vk_l0_make_set(vk, P, &[_]i32{ b_inj.id, b_hi.id }, 2);
                ck.?.s_hmx_inj_in = c.tf_vk_l0_make_set(vk, P, &[_]i32{ b_hi.id, b_inj.id }, 2);
                if (envPrefillQsaMb()) {
                    const b_qm = try VkBuf.alloc(vk, max_t * NQ * HD * 2);
                    ck.?.qsa_mb_on = true;
                    ck.?.b_qsa_q_mb = b_qm;
                    for (&layers) |*ls_q| {
                        if (!ls_q.is_linear) {
                            ls_q.s_qsa_prep_mb = c.tf_vk_l0_make_set(vk, c.VK_PIPE_QSA_PREP_MB, &[_]i32{ b_hq.id, ls_q.b_qn_id, ls_q.b_kn_id, b_qm.id, ls_q.b_kc_id, ls_q.b_vc_id }, 6);
                            ls_q.s_qsa_attn_mb = c.tf_vk_l0_make_set(vk, c.VK_PIPE_QSA_ATTN_MB, &[_]i32{ b_qm.id, b_hq.id, ls_q.b_kc_id, ls_q.b_vc_id, b_ha.id }, 5);
                        }
                    }
                    std.debug.print("VK_PREFILL_QSA_MB on: max_tok={d} (4-tok KV-reuse + subgroupAdd)\n", .{max_t});
                }
                if (q4_mode and envPrefillGdnMb()) {
                    const b_gfm = try VkBuf.alloc(vk, max_t * CH * 4);
                    ck.?.gdn_mb_on = true;
                    ck.?.b_gdn_front_mb = b_gfm;
                    for (&layers) |*ls_g| {
                        if (ls_g.is_linear) {
                            ls_g.s_b_mb = c.tf_vk_l0_make_set(vk, c.VK_PIPE_Q4_GEMV_SN_MB, &[_]i32{ b_hm.id, ls_g.wb_w_id, ls_g.wb_s_id, ls_g.wb_b_id, b_hg.id }, 5);
                            ls_g.s_a_mb = c.tf_vk_l0_make_set(vk, c.VK_PIPE_Q4_GEMV_SN_MB, &[_]i32{ b_hm.id, ls_g.wa_w_id, ls_g.wa_s_id, ls_g.wa_b_id, b_hg.id }, 5);
                            ls_g.s_gdn_front_mb = c.tf_vk_l0_make_set(vk, c.VK_PIPE_GDN_FRONT_MB, &[_]i32{ b_hg.id, ls_g.b_conv.?.id, ls_g.cw_id, b_gfm.id }, 4);
                            ls_g.s_gdn_recur_mb = c.tf_vk_l0_make_set(vk, c.VK_PIPE_GDN_RECUR_MB, &[_]i32{ b_hg.id, b_gfm.id, ls_g.b_state.?.id, ls_g.alog_id, ls_g.dt_id, ls_g.gnorm_id, b_ha.id }, 7);
                        }
                    }
                    std.debug.print("VK_PREFILL_GDN_MB on: max_tok={d} (batched GDN conv + L2-hot recurrence)\n", .{max_t});
                }
                if (q4_mode and envPrefillHcMb()) {
                    const b_hcn = try VkBuf.alloc(vk, max_t * W * 2);
                    const b_hcl = try VkBuf.alloc(vk, max_t * LR * 2);
                    const b_mmx = try VkBuf.alloc(vk, max_t * D * 2);
                    const b_minj = try VkBuf.alloc(vk, max_t * INJ_STRIDE_B);
                    const b_mrl = try VkBuf.alloc(vk, max_t * RLOG_STRIDE_B);
                    const b_mpk = try VkBuf.alloc(vk, max_t * PICKS_STRIDE_B);
                    const b_mwt = try VkBuf.alloc(vk, max_t * PICKS_STRIDE_B);
                    ck.?.hc_mb_on = true;
                    ck.?.b_hc_normed = b_hcn;
                    ck.?.b_hc_low = b_hcl;
                    ck.?.b_mlp_mixed_mb = b_mmx;
                    ck.?.b_mlp_inj_mb = b_minj;
                    ck.?.b_rlog_mb = b_mrl;
                    ck.?.b_picks_mb = b_mpk;
                    ck.?.b_wts_mb = b_mwt;
                    ck.?.s_route_topk_mb = c.tf_vk_l0_make_set(vk, c.VK_PIPE_ROUTE_TOPK_MB, &[_]i32{ b_mrl.id, b_mpk.id, b_mwt.id }, 3);
                    for (0..mc.layers) |Li| {
                        layers[Li].s_attn_norm_mb = c.tf_vk_l0_make_set(vk, c.VK_PIPE_HC_WB_NORM_M2, &[_]i32{ ck_h.id, b_hb.id, b_hi.id, an_ids[Li], b_hcn.id }, 5);
                        layers[Li].s_attn_down_mb = c.tf_vk_l0_make_set(vk, c.VK_PIPE_Q4_GEMV_SN_MB, &[_]i32{ b_hcn.id, ad_w_ids[Li], ad_s_ids[Li], ad_b_ids[Li], b_hcl.id }, 5);
                        layers[Li].s_attn_inj_mb = c.tf_vk_l0_make_set(vk, c.VK_PIPE_BF16_GEMV_MB, &[_]i32{ b_hcn.id, ai_ids[Li], b_hi.id }, 3);
                        layers[Li].s_attn_up_mb = c.tf_vk_l0_make_set(vk, c.VK_PIPE_HC_UP_MIX_Q4_MB, &[_]i32{ b_hcl.id, au_w_ids[Li], au_s_ids[Li], au_b_ids[Li], b_hcn.id, b_hm.id }, 6);
                        layers[Li].s_mlp_wbnorm_mb = c.tf_vk_l0_make_set(vk, c.VK_PIPE_HC_WB_NORM_M2, &[_]i32{ ck_h.id, b_hb.id, b_hi.id, mn_ids[Li], b_hcn.id }, 5);
                        layers[Li].s_mlp_down_mb = c.tf_vk_l0_make_set(vk, c.VK_PIPE_Q4_GEMV_SN_MB, &[_]i32{ b_hcn.id, md_w_ids[Li], md_s_ids[Li], md_b_ids[Li], b_hcl.id }, 5);
                        layers[Li].s_mlp_inj_mb = c.tf_vk_l0_make_set(vk, c.VK_PIPE_BF16_GEMV_MB, &[_]i32{ b_hcn.id, mi_ids[Li], b_minj.id }, 3);
                        layers[Li].s_mlp_up_mb = c.tf_vk_l0_make_set(vk, c.VK_PIPE_HC_UP_MIX_Q4_MB, &[_]i32{ b_hcl.id, mu_w_ids[Li], mu_s_ids[Li], mu_b_ids[Li], b_hcn.id, b_mmx.id }, 6);
                        layers[Li].s_router_logits_mb = c.tf_vk_l0_make_set(vk, c.VK_PIPE_ROUTER_LOGITS_MB, &[_]i32{ b_mmx.id, wr_ids[Li], wg_ids[Li], b_mrl.id }, 4);
                    }
                    std.debug.print("VK_PREFILL_HC_MB on: max_tok={d} (batched A1/A5 HC + router)\n", .{max_t});
                }
            }
            const ts_moe_mb_default = (ts_info != null and std.c.getenv("TF_VK_PREFILL_MOE_MB") == null);
            if ((exp_bits == 2 or ts_info != null) and (envPrefillMoeMb() or ts_moe_mb_default)) {
                const max_t: usize = @as(usize, units) * ut;
                const b_mx = try VkBuf.alloc(vk, max_t * D * 2);
                const b_my = try VkBuf.alloc(vk, max_t * TK * D * 2);
                const b_mt = try VkBuf.alloc(vk, max_t * TK * 16);
                const b_mt_alt = try VkBuf.alloc(vk, max_t * TK * 16);
                const b_mp = try VkBuf.alloc(vk, max_t * TK * 8);
                ck.?.moe_mb_on = true;
                ck.?.b_moe_x_mb = b_mx;
                ck.?.b_moe_ys_mb = b_my;
                ck.?.b_moe_tiles = b_mt;
                ck.?.b_moe_tiles_alt = b_mt_alt;
                ck.?.b_moe_pairs = b_mp;
                if (ts_info != null) {
                    const b_ts_xr_mb = try VkBuf.alloc(vk, max_t * D * 4);
                    const b_ts_h_mb = try VkBuf.alloc(vk, max_t * TK * MI * 4);
                    const b_ts_hr_mb = try VkBuf.alloc(vk, max_t * TK * MI * 4);
                    ck.?.b_moe_act_mb = b_ts_h_mb;
                    ck.?.s_ts_rot_in_mb = c.tf_vk_l0_make_set(vk, c.VK_PIPE_TS_ROT_BF16, &[_]i32{ b_mx.id, ts_sin_id, b_ts_xr_mb.id }, 3);
                    ck.?.s_ts_rot_mid_mb = c.tf_vk_l0_make_set(vk, c.VK_PIPE_TS_ROT_F32, &[_]i32{ b_ts_h_mb.id, ts_smid_id, b_ts_hr_mb.id }, 3);
                    ck.?.s_moe_gus_mb = c.tf_vk_l0_make_set(vk, c.VK_PIPE_TS_GATE_UP_MB, &[_]i32{ b_ts_xr_mb.id, ec.b_w0.id, ec.b_w1.id, b_mt.id, b_mp.id, ec.b_ts_sinfo.id, b_ts_h_mb.id, ec.b_w2.id, ec.b_w3.id }, 9);
                    ck.?.s_moe_gus_mb_alt = c.tf_vk_l0_make_set(vk, c.VK_PIPE_TS_GATE_UP_MB, &[_]i32{ b_ts_xr_mb.id, ec.b_w0.id, ec.b_w1.id, b_mt_alt.id, b_mp.id, ec.b_ts_sinfo.id, b_ts_h_mb.id, ec.b_w2.id, ec.b_w3.id }, 9);
                    ck.?.s_moe_down_mb = c.tf_vk_l0_make_set(vk, c.VK_PIPE_TS_DOWN_MB, &[_]i32{ b_ts_hr_mb.id, ec.b_w0.id, ec.b_w1.id, b_mt.id, b_mp.id, ec.b_ts_sinfo.id, b_my.id, ec.b_w2.id, ec.b_w3.id }, 9);
                    ck.?.s_moe_down_mb_alt = c.tf_vk_l0_make_set(vk, c.VK_PIPE_TS_DOWN_MB, &[_]i32{ b_ts_hr_mb.id, ec.b_w0.id, ec.b_w1.id, b_mt_alt.id, b_mp.id, ec.b_ts_sinfo.id, b_my.id, ec.b_w2.id, ec.b_w3.id }, 9);
                } else {
                    const b_ma = try VkBuf.alloc(vk, max_t * TK * MI * 2);
                    ck.?.b_moe_act_mb = b_ma;
                    ck.?.s_moe_gus_mb = c.tf_vk_l0_make_set(vk, c.VK_PIPE_MOE_GATE_UP_SILU_MB, &[_]i32{ b_mx.id, ec.b_w0.id, ec.b_s.id, ec.b_gs_gate.id, ec.b_gs_up.id, b_mt.id, b_mp.id, b_ma.id, ec.b_w1.id }, 9);
                    ck.?.s_moe_gus_mb_alt = c.tf_vk_l0_make_set(vk, c.VK_PIPE_MOE_GATE_UP_SILU_MB, &[_]i32{ b_mx.id, ec.b_w0.id, ec.b_s.id, ec.b_gs_gate.id, ec.b_gs_up.id, b_mt_alt.id, b_mp.id, b_ma.id, ec.b_w1.id }, 9);
                    ck.?.s_moe_down_mb = c.tf_vk_l0_make_set(vk, c.VK_PIPE_MOE_DOWN_MB, &[_]i32{ b_ma.id, ec.b_w0.id, ec.b_s.id, ec.b_gs_down.id, b_mt.id, b_mp.id, b_my.id, ec.b_w1.id }, 8);
                    ck.?.s_moe_down_mb_alt = c.tf_vk_l0_make_set(vk, c.VK_PIPE_MOE_DOWN_MB, &[_]i32{ b_ma.id, ec.b_w0.id, ec.b_s.id, ec.b_gs_down.id, b_mt_alt.id, b_mp.id, b_my.id, ec.b_w1.id }, 8);
                }
                ck.?.s_moe_ys_in = c.tf_vk_l0_make_set(vk, P, &[_]i32{ b_my.id, b_moe_ys.id }, 2);
                if (ck.?.hc_mb_on and q4_mode) {
                    const b_sact = try VkBuf.alloc(vk, max_t * MI * 2);
                    const b_sout = try VkBuf.alloc(vk, max_t * D * 2);
                    ck.?.b_sh_act_mb = b_sact;
                    ck.?.b_sh_out_mb = b_sout;
                    ck.?.s_combine_mb = c.tf_vk_l0_make_set(vk, c.VK_PIPE_MOE_COMBINE_M2, &[_]i32{ b_my.id, ck.?.b_wts_mb.id, b_sout.id }, 3);
                    ck.?.s_wb_mb = c.tf_vk_l0_make_set(vk, c.VK_PIPE_WRITEBACK_M2, &[_]i32{ ck_h.id, b_sout.id, ck.?.b_mlp_inj_mb.id }, 3);
                    for (0..mc.layers) |Li| {
                        layers[Li].s_sh_gua_mb = c.tf_vk_l0_make_set(vk, c.VK_PIPE_SHARED_GUA_Q4_MB, &[_]i32{ ck.?.b_mlp_mixed_mb.id, layers[Li].sg_w_id, layers[Li].sg_s_id, layers[Li].sg_b_id, layers[Li].su_w_id, layers[Li].su_s_id, layers[Li].su_b_id, b_sact.id }, 8);
                        layers[Li].s_sh_down_mb = c.tf_vk_l0_make_set(vk, c.VK_PIPE_Q4_GEMV_SN_MB, &[_]i32{ b_sact.id, layers[Li].sd_w_id, layers[Li].sd_s_id, layers[Li].sd_b_id, b_sout.id }, 5);
                    }
                }
                std.debug.print("VK_PREFILL_MOE_MB on: max_tok={d} (grouped-by-expert {s} BM<=4)\n", .{ max_t, if (ts_info != null) "TS" else "Q2" });
            }
            ck_pinned = try a.alloc(bool, ec.slots);
            @memset(ck_pinned, false);
        }

        var spec_topk: usize = 8;
        if (std.c.getenv("TF_VK_SPEC_TOPK")) |ep| spec_topk = @min(@as(usize, 12), std.fmt.parseInt(usize, std.mem.span(ep), 10) catch 8);
        var spec_max: usize = 2;
        if (std.c.getenv("TF_VK_SPEC_MAX")) |ep| spec_max = @min(@as(usize, 4), std.fmt.parseInt(usize, std.mem.span(ep), 10) catch 2);
        var spec_margin: f32 = 0.10;
        if (std.c.getenv("TF_VK_SPEC_MARGIN")) |ep| spec_margin = std.fmt.parseFloat(f32, std.mem.span(ep)) catch 0.10;

        const eng = try a.create(VkQwen4Engine);
        eng.* = .{
            .a = a,
            .model_dir = try a.dupe(u8, dir),
            .vk = vk,
            .mc = mc,
            .r = r,
            .ec = ec,
            .ple_policy = ple_policy,
            .ple_info = ple_info,
            .ple_tail_toks = .{ @intCast(mc.ple_eos), @intCast(mc.ple_eos) },
            .layers = layers,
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
            .MI = MI,
            .NE = NE,
            .TK = TK,
            .TOPK_NORM_K = TOPK_NORM_K,
            .VOCAB = VOCAB,
            .MAX_CTX = MAX_CTX,
            .PW_STRIDE = PW_STRIDE,
            .QSA_PW = QSA_PW,
            .conv_bf16 = conv_bf16,
            .norm_mid_bf16 = norm_mid_bf16,
            .log2_theta = log2_theta,
            .has_mtp = want_mtp,
            .q4_mode = q4_mode,
            .q4_lm = q4_lm,
            .p_gemv = p_gemv,
            .p_gemv_sn = p_gemv_sn,
            .p_gemv_m2 = p_gemv_m2,
            .p_gemv_sn_m2 = p_gemv_sn_m2,
            .p_lm = p_lm,
            .p_lm_m2 = p_lm_m2,
            .p_sh_gua = p_sh_gua,
            .p_sh_gua_m2 = p_sh_gua_m2,
            .p_hc_up = p_hc_up,
            .p_hc_up_m2 = p_hc_up_m2,
            .pf_max = pf_max,
            .async_pf = async_pf,
            .pf_guard = pf_guard,
            .pf_shared_only = pf_shared_only,
            .mtp = mtp_sets,
            .ck = ck,
            .b_h = b_h,
            .b_picks = b_picks,
            .b_rlog = b_rlog,
            .b_ple_emb = b_ple_emb,
            .b_ple_tail = b_ple_tail,
            .b_logits = b_logits,
            .b_am_out = b_am_out,
            .b_dry = b_dry,
            .b_pf_logs = b_pf_logs,
            .b_pf_picks = b_pf_picks,
            .s_route_topk = c.tf_vk_l0_make_set(vk, c.VK_PIPE_ROUTE_TOPK, &[_]i32{ b_rlog.id, b_picks.id, b_wts.id }, 3),
            .s_route_topk_m2 = if (want_mtp) c.tf_vk_l0_make_set(vk, c.VK_PIPE_ROUTE_TOPK_MB, &[_]i32{ b_rlog.id, b_picks.id, b_wts.id }, 3) else -1,
            .s_pf_topk = c.tf_vk_l0_make_set(vk, c.VK_PIPE_ROUTE_TOPK, &[_]i32{ b_pf_logs.id, b_pf_picks.id, b_pf_wts.id }, 3),
            .s_pf_topk_t1 = s_pf_topk_t1,
            .s_pf_topk_m2 = if (want_mtp) c.tf_vk_l0_make_set(vk, c.VK_PIPE_ROUTE_TOPK_MB, &[_]i32{ b_pf_logs.id, b_pf_picks.id, b_pf_wts.id }, 3) else -1,
            .s_moe_gus = c.tf_vk_l0_make_set(vk, c.VK_PIPE_MOE_GATE_UP_SILU, &[_]i32{ b_mixed.id, ec.b_w0.id, ec.b_s.id, ec.b_gs_gate.id, ec.b_gs_up.id, b_picks.id, ec.b_slot_map.id, b_moe_act.id, ec.b_w1.id }, 9),
            .s_moe_down = c.tf_vk_l0_make_set(vk, c.VK_PIPE_MOE_NVFP4, &[_]i32{ b_moe_act.id, ec.b_w0.id, ec.b_s.id, ec.b_gs_down.id, b_picks.id, ec.b_slot_map.id, b_moe_ys.id, ec.b_w1.id }, 8),
            .s_moe_gus_m2 = s_moe_gus_m2,
            .s_moe_down_m2 = s_moe_down_m2,
            .s_combine = c.tf_vk_l0_make_set(vk, c.VK_PIPE_MOE_COMBINE, &[_]i32{ b_moe_ys.id, b_wts.id, b_mlp_out.id }, 3),
            .s_wb = c.tf_vk_l0_make_set(vk, c.VK_PIPE_WRITEBACK, &[_]i32{ b_h.id, b_mlp_out.id, b_inj.id }, 3),
            .s_final_norm = c.tf_vk_l0_make_set(vk, if (want_mtp) c.VK_PIPE_HC_WB_NORM_M2 else c.VK_PIPE_HC_WB_NORM, &[_]i32{ b_h.id, if (want_mtp) b_mlp_out.id else b_branch.id, b_inj.id, fn_norm.id, b_normed.id }, 5),
            .s_final_down = c.tf_vk_l0_make_set(vk, if (want_mtp) p_gemv_m2 else p_gemv, &[_]i32{ b_normed.id, fn_down.w.id, fn_down.s.id, fn_down.b.id, b_low.id }, 5),
            .s_final_up = c.tf_vk_l0_make_set(vk, if (want_mtp) p_hc_up_m2 else p_hc_up, &[_]i32{ b_low.id, fn_up.w.id, fn_up.s.id, fn_up.b.id, b_normed.id, b_mixed.id }, 6),
            .s_lm_head = c.tf_vk_l0_make_set(vk, if (want_mtp) p_lm_m2 else p_lm, &[_]i32{ b_mixed.id, w_lm.w.id, w_lm.s.id, w_lm.b.id, b_logits.id }, 5),
            .s_argmax_p1 = c.tf_vk_l0_make_set(vk, c.VK_PIPE_ARGMAX_P1, &[_]i32{ b_logits.id, b_am_pv.id, b_am_pi.id, b_am_pnf.id }, 4),
            .s_argmax_p2 = c.tf_vk_l0_make_set(vk, c.VK_PIPE_ARGMAX_P2, &[_]i32{ b_am_pv.id, b_am_pi.id, b_am_pnf.id, b_am_out.id }, 4),
            .s_dry_p0 = s_dry_p0,
            .s_dry_p1 = s_dry_p1,
            .s_dry_p2 = s_dry_p2,
            .s_dry_p3 = s_dry_p3,
            .s_route_topk_t1 = s_route_topk_t1,
            .s_moe_gus_t1 = s_moe_gus_t1,
            .s_moe_down_t1 = s_moe_down_t1,
            .s_combine_t1 = s_combine_t1,
            .s_wb_t1 = s_wb_t1,
            .s_combine_m2 = s_combine_m2,
            .s_wb_m2 = s_wb_m2,
            .s_final_norm_t1 = s_final_norm_t1,
            .s_final_up_t1 = s_final_up_t1,
            .s_argmax_p1_t1 = s_argmax_p1_t1,
            .s_argmax_p2_t1 = s_argmax_p2_t1,
            .s_argmax_p1_t2 = s_argmax_p1_t2,
            .s_argmax_p2_t2 = s_argmax_p2_t2,
            .s_argmax_p1_t3 = s_argmax_p1_t3,
            .s_argmax_p2_t3 = s_argmax_p2_t3,
            .spec_topk = spec_topk,
            .spec_max = spec_max,
            .spec_margin = spec_margin,
            .hmx_prefill = want_hmx_prefill and (ck != null) and ck.?.hmx_on,
            .want_hmx_prefill = req_hmx_prefill,
            .want_prefill_chunk = ck_tok_pre,
            .want_cache_mb = envCacheMb(),
            .want_mtp_allowed = envMtpAllowed(),
            .want_pin_pct = envPinPct(),
        };
        eng.ec.pinned = ck_pinned;
        if (ts_info) |t| {
            if (!want_mtp) return error.TsPackNeedsDraftHead;
            eng.ts_on = true;
            eng.hit_overlap = blk: {
                if (std.c.getenv("TF_VK_HIT_OVERLAP")) |v| {
                    const s = std.mem.span(v);
                    if (s.len > 0 and s[0] == '0') break :blk false;
                }
                break :blk true;
            };
            // Non-blocking async background prefetch + anti-thrash pf_guard pairs cleanly with hit_overlap;
            // keep default pf_max=2 (override via TF_VK_PF_MAX=0..8).
            eng.ts_rot_in = t.rot_in;
            eng.ts_rot_mid = t.rot_mid;
            eng.s_ts_rot_in = ts_sets[0];
            eng.s_ts_gu = ts_sets[1];
            eng.s_ts_rot_mid = ts_sets[2];
            eng.s_ts_dn = ts_sets[3];
            eng.s_ts_gu_hit = ts_sets[4];
            eng.s_ts_dn_hit = ts_sets[5];
            eng.s_ts_gu_spec_hit = ts_sets[6];
            eng.s_ts_dn_spec_hit = ts_sets[7];
            eng.s_ts_gu_spec_miss = ts_sets[8];
            eng.s_ts_dn_spec_miss = ts_sets[9];
            eng.b_union_chain = chain_bufs[0];
            eng.b_ind_chain = chain_bufs[1];
            eng.s_chain_plan = s_chain_plan;
            eng.s_ts_gu_chain = s_ts_gu_chain;
            eng.s_ts_dn_chain = s_ts_dn_chain;
            eng.chain_layers_max = blk_cl: {
                if (std.c.getenv("TF_VK_CHAIN_LAYERS")) |v| {
                    const parsed = std.fmt.parseInt(u32, std.mem.span(v), 10) catch 4;
                    break :blk_cl @min(@as(u32, 6), parsed);
                }
                break :blk_cl 4;
            };
            eng.b_spec_tiles_hit = spec_tile_bufs[0];
            eng.b_spec_pairs_hit = spec_tile_bufs[1];
            eng.b_spec_tiles_miss = spec_tile_bufs[2];
            eng.b_spec_pairs_miss = spec_tile_bufs[3];
            eng.b_ts_xr = ts_bufs[0];
            eng.b_ts_moe_ys = ts_bufs[1];
            eng.ts_signs_in = t.signs_in;
            eng.ts_signs_mid = t.signs_mid;
            if (std.c.getenv("TF_VK_TS_CHECK")) |v| eng.ts_check_left = std.fmt.parseInt(u32, std.mem.span(v), 10) catch 3;
            eng.spec_max = 0; // staged speculative loads copy NVFP4 records; not used with ternary slots
        }
        eng.mtp_vocab_cfg = blk: {
            if (std.c.getenv("TF_VK_MTP_VOCAB")) |v| {
                break :blk std.fmt.parseInt(u32, std.mem.span(v), 10) catch 49152;
            }
            break :blk 49152;
        };
        if (std.c.getenv("TF_VK_HERETIC_EDIT")) |hp| {
            const hpath = std.mem.span(hp);
            if (hpath.len > 0) {
                var hpack = try heretic.loadFile(a, hpath);
                errdefer hpack.deinit(a);
                if (hpack.hdr.n_embd != D or hpack.hdr.n_expert != NE) return error.HereticShapeMismatch;
                if (std.c.getenv("TF_VK_HERETIC_EXPERTS_ONLY")) |ev| {
                    const es = std.mem.span(ev);
                    if (es.len > 0 and es[0] != '0') hpack.zeroAttention();
                }
                const hscale: f32 = if (std.c.getenv("TF_VK_HERETIC_SCALE")) |sv|
                    std.fmt.parseFloat(f32, std.mem.span(sv)) catch 1.0
                else
                    1.0;
                const b_hu = try VkBuf.alloc(vk, hpack.basis_u.len * 4);
                @memcpy(b_hu.asF32()[0..hpack.basis_u.len], hpack.basis_u);
                const b_hra = try VkBuf.alloc(vk, hpack.routed_alpha.len * 4);
                @memcpy(b_hra.asF32()[0..hpack.routed_alpha.len], hpack.routed_alpha);

                var hs: HereticState = .{
                    .pack = hpack,
                    .scale = hscale,
                    .s_attn_proj = c.tf_vk_l0_make_set(vk, c.VK_PIPE_HERETIC_ATTN_PROJ, &[_]i32{ b_branch.id, b_hu.id }, 2),
                    .s_moe_combine = c.tf_vk_l0_make_set(vk, c.VK_PIPE_HERETIC_MOE_COMBINE, &[_]i32{ b_moe_ys.id, b_wts.id, b_picks.id, b_hu.id, b_hra.id, b_mlp_out.id }, 6),
                };
                if (eng.ck) |k| {
                    if (k.hmx_on) {
                        hs.s_hmx_attn_proj = c.tf_vk_l0_make_set(vk, c.VK_PIPE_HERETIC_ATTN_PROJ, &[_]i32{ k.b_hmx_branch.id, b_hu.id }, 2);
                    }
                    if (k.s_combine_mb >= 0) {
                        hs.s_moe_combine_mb = c.tf_vk_l0_make_set(vk, c.VK_PIPE_HERETIC_MOE_COMBINE, &[_]i32{ k.b_moe_ys_mb.id, k.b_wts_mb.id, k.b_picks_mb.id, b_hu.id, b_hra.id, k.b_sh_out_mb.id }, 6);
                    }
                }
                if (hpack.hdr.hasAttnColScale() and hpack.attn_col_scales.len > 0) {
                    const b_hac = try VkBuf.alloc(vk, hpack.attn_col_scales.len * 2);
                    @memcpy(b_hac.asU16()[0..hpack.attn_col_scales.len], hpack.attn_col_scales);
                    hs.s_gdn_col = c.tf_vk_l0_make_set(vk, c.VK_PIPE_HERETIC_COL_SCALE, &[_]i32{ b_gdn_out.id, b_hac.id, b_picks.id }, 3);
                    hs.s_qsa_col = c.tf_vk_l0_make_set(vk, c.VK_PIPE_HERETIC_COL_SCALE, &[_]i32{ b_qsa_out.id, b_hac.id, b_picks.id }, 3);
                }
                if (hpack.hdr.hasMoeColScale() and hpack.moe_col_scales.len > 0) {
                    const b_hmc = try VkBuf.alloc(vk, hpack.moe_col_scales.len * 2);
                    @memcpy(b_hmc.asU16()[0..hpack.moe_col_scales.len], hpack.moe_col_scales);
                    if (b_ts_h_id >= 0) {
                        hs.s_moe_ts_col = c.tf_vk_l0_make_set(vk, c.VK_PIPE_HERETIC_COL_SCALE, &[_]i32{ b_ts_h_id, b_hmc.id, b_picks.id }, 3);
                    }
                    hs.s_moe_act_col = c.tf_vk_l0_make_set(vk, c.VK_PIPE_HERETIC_COL_SCALE, &[_]i32{ b_moe_act.id, b_hmc.id, b_picks.id }, 3);
                    if (eng.ck) |*k| k.moe_mb_on = false;
                }
                std.debug.print("VK_HERETIC_READY layers={d}..{d} rank={d} scale={d:.3} experts_only={d} attn_col={d} moe_col={d}\n", .{
                    hpack.hdr.start_layer,
                    hpack.hdr.end_layer,
                    hpack.hdr.rank,
                    hscale,
                    @intFromBool(hpack.isExpertsOnly()),
                    @intFromBool(hpack.hdr.hasAttnColScale()),
                    @intFromBool(hpack.hdr.hasMoeColScale()),
                });
                eng.heretic_state = hs;
            }
        }
        try eng.ec.startWorkers(a, dir, &eng.r);
        eng.initHeatAndPin(a, dir);
        var rss_mb: usize = 0;
        var swap_mb: usize = 0;
        {
            const sfd = std.c.open("/proc/self/status", .{ .ACCMODE = .RDONLY });
            if (sfd >= 0) {
                defer _ = std.c.close(sfd);
                var sbuf: [4096]u8 = undefined;
                var sused: usize = 0;
                while (sused < sbuf.len) {
                    const sn = std.c.read(sfd, sbuf[sused..].ptr, sbuf.len - sused);
                    if (sn <= 0) break;
                    sused += @intCast(sn);
                }
                var sit = std.mem.splitScalar(u8, sbuf[0..sused], '\n');
                while (sit.next()) |line| {
                    if (std.mem.startsWith(u8, line, "VmRSS:")) {
                        var ti = std.mem.tokenizeAny(u8, line["VmRSS:".len..], " \t");
                        if (ti.next()) |kb| rss_mb = (std.fmt.parseInt(usize, kb, 10) catch 0) / 1024;
                    } else if (std.mem.startsWith(u8, line, "VmSwap:")) {
                        var ti = std.mem.tokenizeAny(u8, line["VmSwap:".len..], " \t");
                        if (ti.next()) |kb| swap_mb = (std.fmt.parseInt(usize, kb, 10) catch 0) / 1024;
                    }
                }
            }
        }
        std.debug.print("VK_ENGINE_READY layers={d} cache_slots={d} (p2={d} p1={d}) cache_mb={d} rss_mb={d} swap_mb={d} max_ctx={d} mtp={d} q4={d} exp_bits={d} topk={d} topk_norm_k={d} pf={d} overlap={d} chunks={d} evict={s} prefill_chunk={d} hmx_prefill={d}\n", .{ eng.mc.layers, eng.ec.slots, eng.ec.slots_p2, eng.ec.slots - eng.ec.slots_p2, cache_mb, rss_mb, swap_mb, MAX_CTX, @intFromBool(want_mtp), @intFromBool(q4_mode), exp_bits, eng.TK, if (eng.TOPK_NORM_K > eng.TK) eng.TOPK_NORM_K else eng.TK, eng.pf_max, @intFromBool(eng.hit_overlap), eng.ec.io_chunks, if (eng.ec.evict_lfu) "lfu" else "lru", if (eng.ck) |k| k.max_tok else 0, @intFromBool(eng.hmx_prefill) });
        return eng;
    }

    pub fn deinit(eng: *VkQwen4Engine) void {
        if (eng.hmx_prefill) {
            for (eng.layers) |ls| {
                c.tf_hmx_free_weight(ls.hmx_qkv);
                c.tf_hmx_free_weight(ls.hmx_z);
                c.tf_hmx_free_weight(ls.hmx_wout);
                c.tf_hmx_free_weight(ls.hmx_q);
                c.tf_hmx_free_weight(ls.hmx_k);
                c.tf_hmx_free_weight(ls.hmx_v);
            }
            c.tf_hmx_shutdown();
        }
        if (eng.ck) |k| {
            eng.a.free(k.pin_list);
            eng.a.free(k.n_uniq);
        }
        if (eng.heretic_state) |*hs| hs.pack.deinit(eng.a);
        if (eng.ts_signs_in.len > 0) eng.a.free(eng.ts_signs_in);
        if (eng.ts_signs_mid.len > 0) eng.a.free(eng.ts_signs_mid);
        if (eng.dry_scratch) |ds| eng.a.destroy(ds);
        eng.ec.deinit(eng.a);
        eng.ple_policy.deinit();
        eng.r.close();
        eng.mc.deinit();
        c.tf_vk_l0_close(eng.vk);
        eng.a.free(eng.model_dir);
        eng.a.destroy(eng);
    }

    pub fn reset(eng: *VkQwen4Engine) void {
        for (0..eng.mc.layers) |L| {
            if (eng.layers[L].b_conv) |b| @memset(b.asU16(), 0);
            if (eng.layers[L].b_state) |b| @memset(b.asF32(), 0);
            if (eng.layers[L].b_undo) |b| @memset(b.asF32(), 0);
        }
        @memset(eng.b_ple_tail.asU16(), 0);
        eng.ple_tail_toks = .{ @intCast(eng.mc.ple_eos), @intCast(eng.mc.ple_eos) };
        eng.ec.stage_count = 0;
        eng.pos = 0;
        eng.cur_bank = 0;
        eng.conv_bank = 0;
        eng.gdn_pending = false;
        eng.gdn_pending_undo = 0;
        eng.mtp_pos = 0;
        eng.mtp_hi_misses = 0;
        eng.stepped_len = 0;
    }

    inline fn snM2Grid(eng: *const VkQwen4Engine, n: u32) u32 {
        return if (eng.q4_mode) n else (n + 3) / 4;
    }

    inline fn gemvGrid(eng: *const VkQwen4Engine, n: u32) u32 {
        return if (eng.q4_mode) (n + 7) / 8 else (n + 15) / 16;
    }

    inline fn lmGrid(eng: *const VkQwen4Engine, n: u32) u32 {
        return if (eng.q4_lm) (n + 7) / 8 else (n + 15) / 16;
    }

    fn recordFront(eng: *VkQwen4Engine, ls: LayerSets, do_spec: bool) void {
        const vk = eng.vk;
        if (ls.has_ple) {
            const pc_pk: PcQ8 = .{ .n = eng.W, .k = @intCast(eng.mc.ple_dim), .out_off = 0, .act = 0, .streams = eng.S };
            c.tf_vk_l0_dispatch_nb(vk, eng.p_gemv, ls.s_ple_key, &pc_pk, @sizeOf(PcQ8), eng.gemvGrid(eng.W), 1, 1);
            const pc_pv: PcQ8 = .{ .n = eng.D, .k = @intCast(eng.mc.ple_dim), .out_off = eng.W, .act = 0, .streams = eng.S };
            c.tf_vk_l0_dispatch_nb(vk, eng.p_gemv, ls.s_ple_val, &pc_pv, @sizeOf(PcQ8), eng.gemvGrid(eng.D), 1, 1);
            c.tf_vk_l0_barrier(vk);
            const pc_pg: PcPleGate = .{ .hidden = eng.D, .streams = eng.S, .eps = eng.mc.eps };
            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_PLE_GATE, ls.s_ple_gate, &pc_pg, @sizeOf(PcPleGate), eng.S, 1, 1);
            const pc_pc: PcPleConv = .{ .wide = eng.W, .taps = @intCast(eng.mc.ple_conv), .dil = @intCast(eng.mc.ngram) };
            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_PLE_CONV, ls.s_ple_conv, &pc_pc, @sizeOf(PcPleConv), eng.W / 256, 1, 1);
        }

        const pc_an: PcWbNorm = .{ .hidden = eng.D, .streams = eng.S, .do_wb = 0, .round_hf = 1, .eps = eng.mc.eps };
        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_HC_WB_NORM, ls.s_attn_norm, &pc_an, @sizeOf(PcWbNorm), 1, 1, 1);
        const pc_ad: PcQ8 = .{ .n = eng.LR, .k = eng.W, .out_off = 0, .act = 1, .streams = eng.S };
        c.tf_vk_l0_dispatch_nb(vk, eng.p_gemv_sn, ls.s_attn_down, &pc_ad, @sizeOf(PcQ8), (eng.LR + 3) / 4, 1, 1);
        const pc_ai: PcBf16 = .{ .n = eng.S, .k = eng.W, .act = 2, .streams = eng.S };
        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_BF16_GEMV, ls.s_attn_inj, &pc_ai, @sizeOf(PcBf16), eng.S, 1, 1);
        c.tf_vk_l0_barrier(vk);
        const pc_au: PcUpMix = .{ .hidden = eng.D, .streams = eng.S, .k = eng.LR };
        c.tf_vk_l0_dispatch(vk, eng.p_hc_up, ls.s_attn_up, &pc_au, @sizeOf(PcUpMix), (eng.D + 3) / 4, 1, 1);

        if (ls.is_linear) {
            const pc_qkv: PcQ8 = .{ .n = eng.CH, .k = eng.D, .out_off = 0, .act = 0, .streams = eng.S };
            c.tf_vk_l0_dispatch_nb(vk, eng.p_gemv, ls.s_qkv, &pc_qkv, @sizeOf(PcQ8), eng.gemvGrid(eng.CH), 1, 1);
            const pc_z: PcQ8 = .{ .n = eng.VW, .k = eng.D, .out_off = eng.CH, .act = 0, .streams = eng.S };
            c.tf_vk_l0_dispatch_nb(vk, eng.p_gemv, ls.s_z, &pc_z, @sizeOf(PcQ8), eng.gemvGrid(eng.VW), 1, 1);
            const pc_b: PcQ8 = .{ .n = eng.VH, .k = eng.D, .out_off = eng.CH + eng.VW, .act = 0, .streams = eng.S };
            c.tf_vk_l0_dispatch_nb(vk, eng.p_gemv, ls.s_b, &pc_b, @sizeOf(PcQ8), eng.gemvGrid(eng.VH), 1, 1);
            const pc_a: PcQ8 = .{ .n = eng.VH, .k = eng.D, .out_off = eng.CH + eng.VW + eng.VH, .act = 0, .streams = eng.S };
            c.tf_vk_l0_dispatch_nb(vk, eng.p_gemv, ls.s_a, &pc_a, @sizeOf(PcQ8), eng.gemvGrid(eng.VH), 1, 1);
            c.tf_vk_l0_barrier(vk);
            const pc_gf: PcGdnFront = .{ .keys = @intCast(eng.mc.key_heads), .values = eng.VH, .conv_bf16 = @intFromBool(eng.conv_bf16) };
            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_GDN_FRONT, ls.s_gdn_front, &pc_gf, @sizeOf(PcGdnFront), eng.CH / 128, 1, 1);
            const pc_gr: PcGdnRecur = .{ .keys = @intCast(eng.mc.key_heads), .values = eng.VH, .gate_sig = @intFromBool(eng.mc.gate == .sigmoid), .norm_mid = @intFromBool(eng.norm_mid_bf16), .eps = eng.mc.eps };
            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_GDN_RECUR, ls.s_gdn_recur, &pc_gr, @sizeOf(PcGdnRecur), eng.VH, 1, 1);
            eng.dispatchHereticAttnCol(ls, 1);
            const pc_wo: PcQ8 = .{ .n = eng.D, .k = eng.VW, .out_off = 0, .act = 0, .streams = eng.S };
            c.tf_vk_l0_dispatch(vk, eng.p_gemv_sn, ls.s_wout, &pc_wo, @sizeOf(PcQ8), (eng.D + 3) / 4, 1, 1);
            eng.dispatchHereticAttnProj(ls, 1, 0, false);
        } else {
            const pc_q: PcQ8 = .{ .n = eng.NQ * 2 * eng.HD, .k = eng.D, .out_off = 0, .act = 0, .streams = eng.S };
            c.tf_vk_l0_dispatch_nb(vk, eng.p_gemv, ls.s_q, &pc_q, @sizeOf(PcQ8), eng.gemvGrid(eng.NQ * 2 * eng.HD), 1, 1);
            const pc_k: PcQ8 = .{ .n = eng.NKV * eng.HD, .k = eng.D, .out_off = eng.NQ * 2 * eng.HD, .act = 0, .streams = eng.S };
            c.tf_vk_l0_dispatch_nb(vk, eng.p_gemv_sn, ls.s_k, &pc_k, @sizeOf(PcQ8), (eng.NKV * eng.HD + 3) / 4, 1, 1);
            const pc_v: PcQ8 = .{ .n = eng.NKV * eng.HD, .k = eng.D, .out_off = eng.NQ * 2 * eng.HD + eng.NKV * eng.HD, .act = 0, .streams = eng.S };
            c.tf_vk_l0_dispatch_nb(vk, eng.p_gemv_sn, ls.s_v, &pc_v, @sizeOf(PcQ8), (eng.NKV * eng.HD + 3) / 4, 1, 1);
            c.tf_vk_l0_barrier(vk);
            const pc_qp: PcQsaPrep = .{ .nq = eng.NQ, .nkv = eng.NKV, .hd = eng.HD, .rd = eng.RD, .pos = eng.pos, .eps = eng.mc.eps, .log2base = eng.log2_theta };
            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_QSA_PREP, ls.s_qsa_prep, &pc_qp, @sizeOf(PcQsaPrep), eng.NQ + eng.NKV, 1, 1);
            const pc_qa: PcQsaAttn = .{ .nq = eng.NQ, .nkv = eng.NKV, .hd = eng.HD, .ntok = eng.pos + 1, .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(eng.HD))) };
            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_QSA_ATTN, ls.s_qsa_attn, &pc_qa, @sizeOf(PcQsaAttn), eng.NQ, 1, 1);
            eng.dispatchHereticAttnCol(ls, 1);
            const pc_wo: PcQ8 = .{ .n = eng.D, .k = eng.NQ * eng.HD, .out_off = 0, .act = 0, .streams = eng.S };
            c.tf_vk_l0_dispatch(vk, eng.p_gemv_sn, ls.s_wout, &pc_wo, @sizeOf(PcQ8), (eng.D + 3) / 4, 1, 1);
            eng.dispatchHereticAttnProj(ls, 1, 0, false);
        }

        const pc_mn: PcWbNorm = .{ .hidden = eng.D, .streams = eng.S, .do_wb = 1, .round_hf = 1, .eps = eng.mc.eps };
        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_HC_WB_NORM, ls.s_mlp_wbnorm, &pc_mn, @sizeOf(PcWbNorm), 1, 1, 1);
        const pc_md: PcQ8 = .{ .n = eng.LR, .k = eng.W, .out_off = 0, .act = 1, .streams = eng.S };
        c.tf_vk_l0_dispatch_nb(vk, eng.p_gemv_sn, ls.s_mlp_down, &pc_md, @sizeOf(PcQ8), (eng.LR + 3) / 4, 1, 1);
        const pc_mi: PcBf16 = .{ .n = eng.S, .k = eng.W, .act = 2, .streams = eng.S };
        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_BF16_GEMV, ls.s_mlp_inj, &pc_mi, @sizeOf(PcBf16), eng.S, 1, 1);
        c.tf_vk_l0_barrier(vk);
        const pc_mu: PcUpMix = .{ .hidden = eng.D, .streams = eng.S, .k = eng.LR };
        c.tf_vk_l0_dispatch(vk, eng.p_hc_up, ls.s_mlp_up, &pc_mu, @sizeOf(PcUpMix), (eng.D + 3) / 4, 1, 1);

        const pc_rl: PcRouterLogits = .{ .k = eng.D, .experts = eng.NE };
        const r_wg: u32 = (eng.NE + 2) / 2;
        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_ROUTER_LOGITS, ls.s_router_logits, &pc_rl, @sizeOf(PcRouterLogits), r_wg, 1, 1);
        if (do_spec and ls.s_pf_router_logits >= 0) {
            c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_ROUTER_LOGITS, ls.s_pf_router_logits, &pc_rl, @sizeOf(PcRouterLogits), r_wg, 1, 1);
        }
        c.tf_vk_l0_barrier(vk);
        const pc_tk: PcRouteTopk = .{ .experts = eng.NE, .topk = eng.TK, .norm_k = eng.TOPK_NORM_K };
        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_ROUTE_TOPK, eng.s_route_topk, &pc_tk, @sizeOf(PcRouteTopk), 1, 1, 1);
    }

    // Routed + shared expert MLP and the hidden writeback for one token (s_moe_* read b_picks/b_slot_map).
    fn recordMoe(eng: *VkQwen4Engine, ls: LayerSets) void {
        if (eng.ts_on) {
            eng.tsFillUnionSingle();
            eng.tsRecordUp(eng.TK, 1);
        } else {
            const pc_gus: PcMoeGus = .{ .slots = eng.TK, .n = eng.MI, .k = eng.D, .w_stride = eng.ec.w_stride, .s_stride = eng.ec.s_stride, .up_w_off = eng.ec.gate_w, .up_s_off = eng.ec.gate_s, .half_slots = eng.ec.half_slots };
            c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_MOE_GATE_UP_SILU, eng.s_moe_gus, &pc_gus, @sizeOf(PcMoeGus), (eng.MI + 1) / 2, eng.TK, 1);
        }
        const pc_sg: PcShGua = .{ .n = eng.MI, .k = eng.D };
        c.tf_vk_l0_dispatch_nb(eng.vk, eng.p_sh_gua, ls.s_sh_gua, &pc_sg, @sizeOf(PcShGua), (eng.MI + 7) / 8, 1, 1);
        c.tf_vk_l0_barrier(eng.vk);
        if (eng.ts_on) {
            eng.tsRecordDown(ls.layer_idx, eng.TK, 1);
        } else {
            eng.dispatchHereticMoeCol(ls.layer_idx, 1, false);
            const pc_md2: PcMoe = .{ .slots = eng.TK, .n = eng.D, .k = eng.MI, .repeat = 1, .w_stride = eng.ec.w_stride, .s_stride = eng.ec.s_stride, .w_off = eng.ec.gate_w + eng.ec.up_w, .s_off = eng.ec.gate_s + eng.ec.up_s, .half_slots = eng.ec.half_slots };
            c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_MOE_NVFP4, eng.s_moe_down, &pc_md2, @sizeOf(PcMoe), (eng.D + 3) / 4, eng.TK, 1);
        }
        const pc_sd: PcQ8 = .{ .n = eng.D, .k = eng.MI, .out_off = 0, .act = 0, .streams = eng.S };
        c.tf_vk_l0_dispatch_nb(eng.vk, eng.p_gemv_sn, ls.s_sh_down, &pc_sd, @sizeOf(PcQ8), (eng.D + 3) / 4, 1, 1);
        c.tf_vk_l0_barrier(eng.vk);
        eng.dispatchMoeCombine(ls.layer_idx, 1, false);
        const pc_wb: PcWb = .{ .hidden = eng.D, .streams = eng.S, .round_hf = 1 };
        c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_WRITEBACK, eng.s_wb, &pc_wb, @sizeOf(PcWb), eng.D / 128, eng.S, 1);
    }

    const PcHereticAttn = extern struct { hidden: u32, rank: u32, u_off: u32, tok_off: u32, alpha: f32 };
    const PcHereticMoeComb = extern struct { hidden: u32, topk: u32, rank: u32, wt_stride: u32, pick_stride: u32, u_off: u32, ra_off: u32, scale: f32 };
    const PcHereticCol = extern struct { dim: u32, topk: u32, pick_stride: u32, scale_off: u32, mode: u32 };

    inline fn hasHereticMoeCol(eng: *const VkQwen4Engine) bool {
        const hs = eng.heretic_state orelse return false;
        return hs.pack.hdr.hasMoeColScale();
    }

    inline fn hasHereticMoeColForLayer(eng: *const VkQwen4Engine, layer_idx: usize) bool {
        const hs = eng.heretic_state orelse return false;
        return hs.pack.hdr.hasMoeColScale() and hs.pack.layerFor(layer_idx) != null;
    }

    inline fn hasHereticAttnColForLayer(eng: *const VkQwen4Engine, layer_idx: usize) bool {
        const hs = eng.heretic_state orelse return false;
        return hs.pack.hdr.hasAttnColScale() and hs.pack.layerFor(layer_idx) != null;
    }

    fn dispatchHereticAttnCol(eng: *VkQwen4Engine, ls: LayerSets, n_tok: u32) void {
        const hs = &(eng.heretic_state orelse return);
        if (!hs.pack.hdr.hasAttnColScale()) return;
        const lo = hs.pack.layerFor(ls.layer_idx) orelse return;
        const dim: u32 = if (ls.is_linear) eng.VW else eng.NQ * eng.HD;
        const set_id: i32 = if (ls.is_linear) hs.s_gdn_col else hs.s_qsa_col;
        if (set_id < 0 or lo.attn_in_dim != dim) return;
        const pc: PcHereticCol = .{ .dim = dim, .topk = 1, .pick_stride = 0, .scale_off = lo.attn_col_off, .mode = 0 };
        c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_HERETIC_COL_SCALE, set_id, &pc, @sizeOf(PcHereticCol), ((dim >> 1) + 127) / 128, n_tok, 1);
    }

    fn applyHereticHmxAttnColCpu(eng: *VkQwen4Engine, ls: LayerSets, a_ptr: [*]u16, m: u32, out_k: u32) void {
        const hs = &(eng.heretic_state orelse return);
        if (!hs.pack.hdr.hasAttnColScale()) return;
        const lo = hs.pack.layerFor(ls.layer_idx) orelse return;
        if (lo.attn_in_dim != out_k) return;
        const sc = hs.pack.attn_col_scales[lo.attn_col_off..][0..out_k];
        for (0..m) |t| {
            const row = a_ptr[t * out_k ..][0..out_k];
            for (0..out_k) |d| {
                row[d] = heretic.f32ToBf16(heretic.bf16ToF32(row[d]) * heretic.f16ToF32(sc[d]));
            }
        }
    }

    fn dispatchHereticAttnProj(eng: *VkQwen4Engine, ls: LayerSets, n_tok: u32, tok_off: u32, use_hmx: bool) void {
        const hs = &(eng.heretic_state orelse return);
        const lo = hs.pack.layerFor(ls.layer_idx) orelse return;
        const alpha = lo.alpha_attn * hs.scale;
        if (alpha == 0.0) return;
        const set_id = if (use_hmx) hs.s_hmx_attn_proj else hs.s_attn_proj;
        if (set_id < 0) return;
        const pc: PcHereticAttn = .{
            .hidden = eng.D,
            .rank = hs.pack.hdr.rank,
            .u_off = lo.u_off,
            .tok_off = tok_off,
            .alpha = alpha,
        };
        c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_HERETIC_ATTN_PROJ, set_id, &pc, @sizeOf(PcHereticAttn), n_tok, 1, 1);
    }

    fn dispatchHereticAttnProjInd(eng: *VkQwen4Engine, ls: LayerSets, ibuf: i32, ind_off: u64) void {
        const hs = &(eng.heretic_state orelse return);
        const lo = hs.pack.layerFor(ls.layer_idx) orelse return;
        const alpha = lo.alpha_attn * hs.scale;
        if (alpha == 0.0) return;
        if (hs.s_attn_proj < 0) return;
        const pc: PcHereticAttn = .{
            .hidden = eng.D,
            .rank = hs.pack.hdr.rank,
            .u_off = lo.u_off,
            .tok_off = 0,
            .alpha = alpha,
        };
        c.tf_vk_l0_dispatch_ind(eng.vk, c.VK_PIPE_HERETIC_ATTN_PROJ, hs.s_attn_proj, &pc, @sizeOf(PcHereticAttn), ibuf, ind_off);
    }

    fn dispatchHereticMoeCol(eng: *VkQwen4Engine, layer_idx: u32, n_tok: u32, is_ts_f32: bool) void {
        const hs = &(eng.heretic_state orelse return);
        if (!hs.pack.hdr.hasMoeColScale()) return;
        const lo = hs.pack.layerFor(layer_idx) orelse return;
        if (lo.moe_ff_dim != eng.MI) return;
        const set_id = if (is_ts_f32) hs.s_moe_ts_col else hs.s_moe_act_col;
        if (set_id < 0) return;
        const pstride: u32 = if (n_tok > 1) PICKS_STRIDE_B / 4 else 0;
        const pc: PcHereticCol = .{
            .dim = eng.MI,
            .topk = eng.TK,
            .pick_stride = pstride,
            .scale_off = lo.moe_col_off,
            .mode = if (is_ts_f32) 1 else 2,
        };
        const gx: u32 = if (is_ts_f32) (eng.MI + 127) / 128 else ((eng.MI >> 1) + 127) / 128;
        c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_HERETIC_COL_SCALE, set_id, &pc, @sizeOf(PcHereticCol), gx, n_tok * eng.TK, 1);
    }

    fn dispatchMoeCombine(eng: *VkQwen4Engine, layer_idx: u32, n_tok: u32, use_mb: bool) void {
        if (eng.heretic_state) |*hs| {
            if (hs.scale != 0.0) {
                if (hs.pack.layerFor(layer_idx)) |lo| {
                    const set_id = if (use_mb) hs.s_moe_combine_mb else hs.s_moe_combine;
                    if (set_id >= 0) {
                        const stride: u32 = if (use_mb or n_tok > 1) PICKS_STRIDE_B / 4 else 0;
                        const pc: PcHereticMoeComb = .{
                            .hidden = eng.D,
                            .topk = eng.TK,
                            .rank = hs.pack.hdr.rank,
                            .wt_stride = stride,
                            .pick_stride = stride,
                            .u_off = lo.u_off,
                            .ra_off = lo.ra_off,
                            .scale = hs.scale,
                        };
                        c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_HERETIC_MOE_COMBINE, set_id, &pc, @sizeOf(PcHereticMoeComb), n_tok, 1, 1);
                        return;
                    }
                }
            }
        }
        if (use_mb) {
            const pc_cb_mb: PcCombM2 = .{ .hidden = eng.D, .topk = eng.TK, .wt_stride = PICKS_STRIDE_B / 4 };
            c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_MOE_COMBINE_M2, eng.ck.?.s_combine_mb, &pc_cb_mb, @sizeOf(PcCombM2), eng.D / 128, n_tok, 1);
        } else if (n_tok > 1) {
            const pc_cb: PcCombM2 = .{ .hidden = eng.D, .topk = eng.TK, .wt_stride = PICKS_STRIDE_B / 4 };
            c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_MOE_COMBINE_M2, eng.s_combine_m2, &pc_cb, @sizeOf(PcCombM2), eng.D / 128, n_tok, 1);
        } else {
            const pc_cb: PcComb = .{ .hidden = eng.D, .topk = eng.TK };
            c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_MOE_COMBINE, eng.s_combine, &pc_cb, @sizeOf(PcComb), eng.D / 128, 1, 1);
        }
    }

    fn dispatchMoeCombineInd(eng: *VkQwen4Engine, layer_idx: usize, ibuf: i32, sb: u64) void {
        if (eng.heretic_state) |*hs| {
            if (hs.scale != 0.0) {
                if (hs.pack.layerFor(layer_idx)) |lo| {
                    if (hs.s_moe_combine >= 0) {
                        const stride: u32 = PICKS_STRIDE_B / 4;
                        const pc: PcHereticMoeComb = .{
                            .hidden = eng.D,
                            .topk = eng.TK,
                            .rank = hs.pack.hdr.rank,
                            .wt_stride = stride,
                            .pick_stride = stride,
                            .u_off = lo.u_off,
                            .ra_off = lo.ra_off,
                            .scale = hs.scale,
                        };
                        // Indirect entry 18 is (2, 1, 1) when chained and (0, 0, 0) when aborted.
                        c.tf_vk_l0_dispatch_ind(eng.vk, c.VK_PIPE_HERETIC_MOE_COMBINE, hs.s_moe_combine, &pc, @sizeOf(PcHereticMoeComb), ibuf, sb + 18 * 16);
                        return;
                    }
                }
            }
        }
        const pc_cb: PcCombM2 = .{ .hidden = eng.D, .topk = eng.TK, .wt_stride = PICKS_STRIDE_B / 4 };
        c.tf_vk_l0_dispatch_ind(eng.vk, c.VK_PIPE_MOE_COMBINE_M2, eng.s_combine_m2, &pc_cb, @sizeOf(PcCombM2), ibuf, sb + 6 * 16);
    }

    // Ternary experts: rotation of the expert input, gate/up + SiLU, rotation of the SiLU product, down, for
    // `vectors` positions (1, or 2 for a token pair) over the union in ec.b_union. Output: b_moe_ys rows as the
    // NVFP4 kernels write them. Call tsRecordUp, then the shared-expert work, then tsRecordDown.
    const PcTsRot = extern struct { len: u32, n: u32, inv_sqrt_n: f32 };
    const PcTsM2 = extern struct { n_uniq: u32, topk: u32, n: u32, k: u32 };
const PcTsMb = extern struct { n_tiles: u32, n: u32, k: u32, _pad: u32 = 0 };
    fn tsRecordUpSet(eng: *VkQwen4Engine, set_gu: i32, n_uniq: usize, vectors: u32, do_rot: bool) void {
        const vk = eng.vk;
        if (do_rot) {
            const pr: PcTsRot = .{ .len = eng.D, .n = eng.ts_rot_in, .inv_sqrt_n = 1.0 / @sqrt(@as(f32, @floatFromInt(eng.ts_rot_in))) };
            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_TS_ROT_BF16, eng.s_ts_rot_in, &pr, @sizeOf(PcTsRot), eng.D / eng.ts_rot_in, vectors, 1);
        }
        if (n_uniq > 0) {
            const pg: PcTsM2 = .{ .n_uniq = @intCast(n_uniq), .topk = eng.TK, .n = eng.MI, .k = eng.D };
            c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_TS_GATE_UP_M2, set_gu, &pg, @sizeOf(PcTsM2), (eng.MI + 3) / 4, @intCast(n_uniq), 1);
        }
    }
    fn tsRecordDownSet(eng: *VkQwen4Engine, set_dn: i32, n_uniq: usize, vectors: u32) void {
        const vk = eng.vk;
        if (n_uniq == 0) return;
        const pr: PcTsRot = .{ .len = eng.MI, .n = eng.ts_rot_mid, .inv_sqrt_n = 1.0 / @sqrt(@as(f32, @floatFromInt(eng.ts_rot_mid))) };
        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_TS_ROT_F32, eng.s_ts_rot_mid, &pr, @sizeOf(PcTsRot), eng.MI / eng.ts_rot_mid, vectors * eng.TK, 1);
        const pd: PcTsM2 = .{ .n_uniq = @intCast(n_uniq), .topk = eng.TK, .n = eng.D, .k = eng.MI };
        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_TS_DOWN_M2, set_dn, &pd, @sizeOf(PcTsM2), (eng.D + 7) / 8, @intCast(n_uniq), 1);
    }
    fn tsRecordUp(eng: *VkQwen4Engine, n_uniq: usize, vectors: u32) void {
        eng.tsRecordUpSet(eng.s_ts_gu, n_uniq, vectors, true);
    }
    fn tsRecordDown(eng: *VkQwen4Engine, layer_idx: u32, n_uniq: usize, vectors: u32) void {
        // Optional Heretic column-norm restoration scales h_e BEFORE rot_mid!
        eng.dispatchHereticMoeCol(layer_idx, vectors, true);
        eng.tsRecordDownSet(eng.s_ts_dn, n_uniq, vectors);
    }
    // Single position: the union is the token's own picks (slot from b_slot_map, position slot i), written by the
    // host, so only call this where the picks are on the host already (after demand8).
    fn tsFillUnionSingle(eng: *VkQwen4Engine) void {
        const picks = eng.b_picks.asU32()[0..eng.TK];
        const smap = eng.ec.b_slot_map.asU32();
        const um = eng.ec.b_union.asU32();
        for (picks, 0..) |e, i| {
            um[i * 4 + 0] = smap[e];
            um[i * 4 + 1] = @intCast(i);
            um[i * 4 + 2] = 0xffff_ffff;
            um[i * 4 + 3] = 0;
        }
    }

    // TF_VK_TS_CHECK=N: for the first N token-pair steps, after layers 0, 20 and 39, recompute every routed
    // expert output of the pair on the CPU from the pack (double precision, from the GPU's rotated input) and
    // compare with the GPU's b_moe_ys rows. Checks the slot, union and record wiring end to end.
    fn tsCheckLayer(eng: *VkQwen4Engine, L: usize, um: []const u32, n_uniq: usize) void {
        if (n_uniq == 0) return;
        const a = std.heap.page_allocator;
        const D: usize = eng.D;
        const MI: usize = eng.MI;
        const gu = a.alloc(f32, 2 * MI * D) catch return;
        defer a.free(gu);
        const dn = a.alloc(f32, D * MI) catch return;
        defer a.free(dn);
        const rec = a.alloc(u8, eng.ec.w_stride) catch return;
        defer a.free(rec);
        var hb: [ts_pack.header_bytes]u8 = undefined;
        const fsz = std.c.lseek(eng.ec.ts_fd, 0, std.c.SEEK.END);
        if (!preadAll(eng.ec.ts_fd, &hb, 0)) return;
        const h = ts_pack.parseHeader(&hb, @intCast(fsz)) catch return;
        const xr = eng.b_ts_xr.asF32();
        const ys = eng.b_ts_moe_ys.asU16();
        var worst: f64 = 0;
        var n_rows: usize = 0;
        for (0..n_uniq) |u| {
            const slot: usize = um[u * 4];
            const key = eng.ec.slot_key[slot];
            if (key < 0) continue;
            const eid: usize = @as(usize, @intCast(key)) % 256;
            const e = eng.ec.ts_ents[L * 256 + eid];
            const ent: ts_pack.Entry = .{ .off = e.off, .gate_up_bytes = e.gu, .down_bytes = e.dn, .gate_up_gear = if (e.two) .ptq2_0 else .ptq1_0, .down_gear = if (e.two) .ptq2_0 else .ptq1_0 };
            if (!preadAll(eng.ec.ts_fd, rec[0 .. e.gu + e.dn], e.off)) return;
            ts_pack.decodeRecord(&h, ent, rec[0 .. e.gu + e.dn], gu, dn);
            for (0..2) |p| {
                const sl = um[u * 4 + 1 + p];
                if (sl == 0xffff_ffff) continue;
                const row: usize = if (p == 0) sl else eng.TK + sl;
                var hv: [512]f64 = undefined;
                for (0..MI) |cc| {
                    var g: f64 = 0;
                    var v: f64 = 0;
                    for (0..D) |i| {
                        g += @as(f64, gu[cc * D + i]) * xr[p * D + i];
                        v += @as(f64, gu[(MI + cc) * D + i]) * xr[p * D + i];
                    }
                    hv[cc] = g / (1.0 + @exp(-g)) * v;
                }
                // rot_mid: blockwise signed Hadamard, one sign vector of length n shared by every block.
                const n: usize = eng.ts_rot_mid;
                var b: usize = 0;
                while (b < MI) : (b += n) {
                    for (0..n) |i| hv[b + i] *= @floatFromInt(eng.ts_signs_mid[i]);
                    var hh: usize = 1;
                    while (hh < n) : (hh <<= 1) {
                        var i: usize = 0;
                        while (i < n) : (i += 1) {
                            if ((i & hh) == 0) {
                                const x0 = hv[b + i];
                                const x1 = hv[b + i + hh];
                                hv[b + i] = x0 + x1;
                                hv[b + i + hh] = x0 - x1;
                            }
                        }
                    }
                    for (0..n) |i| hv[b + i] /= @sqrt(@as(f64, @floatFromInt(n)));
                }
                var num: f64 = 0;
                var den: f64 = 0;
                for (0..D) |cc| {
                    var y: f64 = 0;
                    for (0..MI) |i| y += @as(f64, dn[cc * MI + i]) * hv[i];
                    const got: f64 = bf(ys[row * D + cc]);
                    num += (got - y) * (got - y);
                    den += y * y;
                }
                const rel = @sqrt(num / @max(den, 1e-30));
                worst = @max(worst, rel);
                n_rows += 1;
            }
        }
        std.debug.print("VK_TS_CHECK layer={d} rows={d} worst_rel_l2={e:.3} {s}\n", .{ L, n_rows, worst, if (worst < 1e-2) "OK" else "FAIL" });
    }

    // Same for a token pair (M2 kernels, expert union in ec.b_union).
    fn recordMoeM2(eng: *VkQwen4Engine, ls: LayerSets, n_uniq: usize) void {
        if (eng.ts_on) {
            eng.tsRecordUp(n_uniq, 2);
        } else {
            const pc_gus_m2: PcMoeGusM2 = .{ .n_uniq = @intCast(n_uniq), .topk = eng.TK, .n = eng.MI, .k = eng.D, .w_stride = eng.ec.w_stride, .s_stride = eng.ec.s_stride, .up_w_off = eng.ec.gate_w, .up_s_off = eng.ec.gate_s, .half_slots = eng.ec.half_slots };
            c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_MOE_GATE_UP_SILU_M2, eng.s_moe_gus_m2, &pc_gus_m2, @sizeOf(PcMoeGusM2), (eng.MI + 7) / 8, @intCast(n_uniq), 1);
        }
        const pc_sg: PcShGua = .{ .n = eng.MI, .k = eng.D };
        if (eng.q4_mode) {
            c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_SHARED_GUA_Q4_M2, ls.s_sh_gua, &pc_sg, @sizeOf(PcShGua), (eng.MI + 7) / 8, 1, 1);
        } else {
            c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_SHARED_GUA, ls.s_sh_gua, &pc_sg, @sizeOf(PcShGua), (eng.MI + 7) / 8, 1, 1);
            c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_SHARED_GUA, ls.s_sh_gua_t1, &pc_sg, @sizeOf(PcShGua), (eng.MI + 7) / 8, 1, 1);
        }
        c.tf_vk_l0_barrier(eng.vk);
        if (gpuProfOn()) c.tf_vk_l0_ts(eng.vk, 1);
        if (eng.ts_on) {
            eng.tsRecordDown(ls.layer_idx, n_uniq, 2);
        } else {
            eng.dispatchHereticMoeCol(ls.layer_idx, 2, false);
            const pc_md_m2: PcMoeM2 = .{ .n_uniq = @intCast(n_uniq), .topk = eng.TK, .n = eng.D, .k = eng.MI, .w_stride = eng.ec.w_stride, .s_stride = eng.ec.s_stride, .w_off = eng.ec.gate_w + eng.ec.up_w, .s_off = eng.ec.gate_s + eng.ec.up_s, .half_slots = eng.ec.half_slots };
            c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_MOE_NVFP4_M2, eng.s_moe_down_m2, &pc_md_m2, @sizeOf(PcMoeM2), (eng.D + 15) / 16, @intCast(n_uniq), 1);
        }
        const pc_sd: PcQ8M2 = .{ .n = eng.D, .k = eng.MI, .out_off = 0, .act = 0, .streams = eng.S, .y_stride = eng.D };
        c.tf_vk_l0_dispatch_nb(eng.vk, eng.p_gemv_m2, ls.s_sh_down, &pc_sd, @sizeOf(PcQ8M2), eng.gemvGrid(eng.D), 1, 1);
        c.tf_vk_l0_barrier(eng.vk);
        eng.dispatchMoeCombine(ls.layer_idx, 2, false);
        const pc_wb: PcWbM2 = .{ .hidden = eng.D, .streams = eng.S, .round_hf = 1, .inj_stride = INJ_STRIDE_B / 2 };
        c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_WRITEBACK_M2, eng.s_wb_m2, &pc_wb, @sizeOf(PcWbM2), eng.D / 128, eng.S, 2);
    }

    // Shared expert MLP + combine + writeback only (when routed expert outputs are precomputed in b_moe_ys).
    fn recordSharedCombineWb(eng: *VkQwen4Engine, ls: LayerSets) void {
        const pc_sg: PcShGua = .{ .n = eng.MI, .k = eng.D };
        c.tf_vk_l0_dispatch(eng.vk, eng.p_sh_gua, ls.s_sh_gua, &pc_sg, @sizeOf(PcShGua), (eng.MI + 7) / 8, 1, 1);
        const pc_sd: PcQ8 = .{ .n = eng.D, .k = eng.MI, .out_off = 0, .act = 0, .streams = eng.S };
        c.tf_vk_l0_dispatch(eng.vk, eng.p_gemv_sn, ls.s_sh_down, &pc_sd, @sizeOf(PcQ8), (eng.D + 3) / 4, 1, 1);
        eng.dispatchMoeCombine(ls.layer_idx, 1, false);
        const pc_wb: PcWb = .{ .hidden = eng.D, .streams = eng.S, .round_hf = 1 };
        c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_WRITEBACK, eng.s_wb, &pc_wb, @sizeOf(PcWb), eng.D / 128, eng.S, 1);
    }

    fn recordSharedCombineWbM2(eng: *VkQwen4Engine, ls: LayerSets) void {
        const pc_sg: PcShGua = .{ .n = eng.MI, .k = eng.D };
        if (eng.q4_mode) {
            c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_SHARED_GUA_Q4_M2, ls.s_sh_gua, &pc_sg, @sizeOf(PcShGua), (eng.MI + 7) / 8, 1, 1);
        } else {
            c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_SHARED_GUA, ls.s_sh_gua, &pc_sg, @sizeOf(PcShGua), (eng.MI + 7) / 8, 1, 1);
            c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_SHARED_GUA, ls.s_sh_gua_t1, &pc_sg, @sizeOf(PcShGua), (eng.MI + 7) / 8, 1, 1);
        }
        c.tf_vk_l0_barrier(eng.vk);
        const pc_sd: PcQ8M2 = .{ .n = eng.D, .k = eng.MI, .out_off = 0, .act = 0, .streams = eng.S, .y_stride = eng.D };
        c.tf_vk_l0_dispatch(eng.vk, eng.p_gemv_m2, ls.s_sh_down, &pc_sd, @sizeOf(PcQ8M2), eng.gemvGrid(eng.D), 1, 1);
        eng.dispatchMoeCombine(ls.layer_idx, 2, false);
        const pc_wb: PcWbM2 = .{ .hidden = eng.D, .streams = eng.S, .round_hf = 1, .inj_stride = INJ_STRIDE_B / 2 };
        c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_WRITEBACK_M2, eng.s_wb_m2, &pc_wb, @sizeOf(PcWbM2), eng.D / 128, eng.S, 2);
    }

    pub fn initHeatAndPin(eng: *VkQwen4Engine, a: std.mem.Allocator, dir: []const u8) void {
        const sig = eng.ec.computeQ2PackSourceSig();
        eng.ec.heat_sig = sig;
        eng.ec.heat_sig_valid = true;
        const heat_path = envHeatFile() orelse blk: {
            break :blk std.fmt.allocPrint(a, "{s}/expert_heat.bin", .{dir}) catch return;
        };
        const owned_path = envHeatFile() == null;
        defer if (owned_path) a.free(heat_path);

        const path_z = std.fmt.allocPrintSentinel(a, "{s}", .{heat_path}, 0) catch return;
        defer a.free(path_z);

        const loaded = perf_runtime.loadHeatFile(path_z.ptr, sig, &eng.ec.heat_total);
        const pin_pct = eng.want_pin_pct;
        if (!loaded or pin_pct == 0) return;

        // Reserve enough unpinned slots so chunked prefill or top-k demand never starves.
        const min_free: usize = if (eng.ck != null) 256 else 32;
        if (eng.ec.slots <= min_free) return;
        const max_pin = @min((@as(usize, eng.ec.slots) * pin_pct) / 100, @as(usize, eng.ec.slots) - min_free);
        if (max_pin == 0) return;

        const n_layers: usize = if (eng.ec.has_mtp_sidecar or (eng.ec.ts_on and eng.ec.ts_ents.len >= 41 * 256)) 41 else 40;
        var pin_scores = eng.ec.heat_total;
        if (n_layers >= 41 and eng.ec.slots >= 1024) {
            // Prioritize active MTP layer-40 experts (~150-256 slots, <5.5% of cache) so single-submit
            // GPU-chained MTP hits ~100% from token 1 on warm-pinned runs.
            for (pin_scores[40 * 256 .. 41 * 256]) |*v| {
                if (v.* > 0) v.* +|= (@as(u64, 1) << 40);
            }
        }
        const hot = perf_runtime.selectTopHotExperts(a, &pin_scores, n_layers, max_pin) catch return;
        defer a.free(hot);
        if (hot.len == 0) return;

        const perm = a.alloc(bool, eng.ec.slots) catch return;
        @memset(perm, false);
        eng.ec.perm_pinned = perm;

        // Conservative worst-case jobs per expert (covers non-packed layers including MTP layer 40).
        const max_jobs_per_exp: usize = 3 * @max(@as(usize, 1), eng.ec.io_chunks);
        var n_jobs: usize = 0;
        var pinned_n: usize = 0;
        var io_failed = false;

        const rollbackBatch = struct {
            fn run(ec: *ExpertCache, from: usize, to: usize) void {
                for (from..to) |sl| {
                    const k = ec.slot_key[sl];
                    if (k >= 0) ec.key_to_slot[@intCast(k)] = -1;
                    ec.slot_key[sl] = -1;
                    ec.perm_pinned[sl] = false;
                }
            }
        }.run;

        const split_pools = eng.ec.ts_on and eng.ec.slots_p2 < eng.ec.slots;
        var next_p2: usize = 0;
        var next_p1: usize = eng.ec.slots_p2;
        var batch_p2: usize = next_p2;
        var batch_p1: usize = next_p1;
        var batch_start: usize = 0;
        const lim_p2: usize = if (split_pools)
            (eng.ec.slots_p2 -| @min(min_free, eng.ec.slots_p2))
        else
            eng.ec.slots - min_free;
        const lim_p1: usize = eng.ec.slots -| @min(32, eng.ec.slots - eng.ec.slots_p2);

        for (hot) |entry| {
            const layer: usize = entry.key / 256;
            const eid: u32 = entry.key % 256;
            if (layer >= n_layers or eng.ec.key_to_slot[entry.key] >= 0) continue;
            var slot: usize = 0;
            if (split_pools) {
                if (eng.ec.ts_ents[entry.key].two) {
                    if (next_p2 >= lim_p2) continue;
                    slot = next_p2;
                    next_p2 += 1;
                } else {
                    if (next_p1 >= lim_p1) continue;
                    slot = next_p1;
                    next_p1 += 1;
                }
            } else {
                slot = pinned_n;
                if (slot >= eng.ec.slots - min_free) break;
            }
            if (n_jobs + max_jobs_per_exp > eng.ec.miss_jobs.len) {
                eng.ec.runJobs(&eng.r, n_jobs) catch {
                    if (split_pools) {
                        rollbackBatch(&eng.ec, batch_p2, next_p2);
                        rollbackBatch(&eng.ec, batch_p1, next_p1);
                    } else {
                        rollbackBatch(&eng.ec, batch_start, pinned_n);
                    }
                    pinned_n = batch_start;
                    io_failed = true;
                    break;
                };
                n_jobs = 0;
                batch_start = pinned_n;
                batch_p2 = next_p2;
                batch_p1 = next_p1;
            }
            eng.ec.slot_key[slot] = @intCast(entry.key);
            eng.ec.key_to_slot[entry.key] = @intCast(slot);
            eng.ec.perm_pinned[slot] = true;
            eng.ec.enqueueExpert(layer, eid, slot, false, &n_jobs);
            pinned_n += 1;
        }
        if (!io_failed and n_jobs > 0) {
            eng.ec.runJobs(&eng.r, n_jobs) catch {
                if (split_pools) {
                    rollbackBatch(&eng.ec, batch_p2, next_p2);
                    rollbackBatch(&eng.ec, batch_p1, next_p1);
                } else {
                    rollbackBatch(&eng.ec, batch_start, pinned_n);
                }
                pinned_n = batch_start;
            };
        }
        eng.ec.perm_pinned_count = pinned_n;
        std.debug.print("[vk_pin] pinned {d}/{d} slots ({d}% cap) from {s}\n", .{ pinned_n, eng.ec.slots, pin_pct, heat_path });
    }

    pub fn saveHeatFile(eng: *VkQwen4Engine, a: std.mem.Allocator) void {
        if (!eng.ec.heat_sig_valid) return;
        const heat_path = envHeatFile() orelse blk: {
            break :blk std.fmt.allocPrint(a, "{s}/expert_heat.bin", .{eng.model_dir}) catch return;
        };
        const owned_path = envHeatFile() == null;
        defer if (owned_path) a.free(heat_path);
        _ = perf_runtime.saveHeatFileAtomic(a, heat_path, eng.ec.heat_sig, &eng.ec.heat_total);
    }

    pub fn setDryConfig(eng: *VkQwen4Engine, dcfg: dry.Config, breakers: []const u32) void {
        eng.dry_cfg = dcfg;
        const n = @min(breakers.len, eng.dry_breakers.len);
        if (n > 0) @memcpy(eng.dry_breakers[0..n], breakers[0..n]);
        eng.dry_n_breakers = n;
    }

    fn prepareDrySlot(eng: *VkQwen4Engine, slot: usize, extra: []const u32) u32 {
        if (!eng.dry_cfg.enabled()) return 0;
        const base_len: usize = @min(@as(usize, eng.pos), eng.stepped_ids.len);
        const need_total = base_len + extra.len;
        const win_cap = @min(@as(usize, eng.dry_cfg.penalty_last_n), dry.MAX_WINDOW);
        if (win_cap == 0 or need_total < eng.dry_cfg.allowed_length + 1) return 0;

        const scratch = eng.dry_scratch orelse blk: {
            const s = eng.a.create(dry.Scratch) catch return 0;
            s.* = .{};
            eng.dry_scratch = s;
            break :blk s;
        };
        const hist_buf = &scratch.hist_buf;
        const take_total = @min(need_total, win_cap);
        const start_total = need_total - take_total;
        var out_i: usize = 0;
        if (start_total < base_len) {
            const copy_base = base_len - start_total;
            @memcpy(hist_buf[0..copy_base], eng.stepped_ids[start_total..base_len]);
            out_i = copy_base;
        }
        const extra_start = if (start_total > base_len) start_total - base_len else 0;
        if (extra_start < extra.len) {
            const copy_extra = extra.len - extra_start;
            @memcpy(hist_buf[out_i .. out_i + copy_extra], extra[extra_start..]);
            out_i += copy_extra;
        }

        var cands: [dry.MAX_CANDIDATES]dry.Candidate = undefined;
        const list = dry.computeCandidatesWithScratch(hist_buf[0..out_i], eng.dry_breakers[0..eng.dry_n_breakers], eng.dry_cfg, &cands, scratch);
        if (list.len == 0) return 0;
        const slot_bytes = dry.MAX_CANDIDATES * @sizeOf(dry.Candidate);
        const dst_bytes = eng.b_dry.ptr[slot * slot_bytes ..][0 .. list.len * @sizeOf(dry.Candidate)];
        @memcpy(dst_bytes, std.mem.sliceAsBytes(list));
        return @intCast(list.len);
    }

    pub fn step(eng: *VkQwen4Engine, tok: u32, want_logits: bool) !u32 {
        if (eng.has_mtp) {
            const res = try eng.stepPair(tok, tok, false, want_logits);
            return res.id0;
        }
        if (eng.pos >= eng.MAX_CTX) return error.ContextOverflow;
        if (eng.step_count % 24 == 0) {
            eng.thermal_st = c.tf_vk_thermal_status();
        }
        eng.step_count += 1;
        const step_spec = (eng.spec_topk > 0 and eng.thermal_st == 0);
        const dry_n0: u32 = if (want_logits) eng.prepareDrySlot(0, &.{tok}) else 0;
        var emb_row: [4096]u8 = undefined;
        const raw_emb = try tensor_bytes.slice(&eng.r, "model.language_model.embed_tokens.weight", @as(usize, tok) * eng.D * 2, eng.D * 2, emb_row[0 .. eng.D * 2]);
        for (0..eng.S) |s_idx| {
            @memcpy(eng.b_h.ptr[s_idx * eng.D * 2 ..][0 .. eng.D * 2], raw_emb);
        }
        if (eng.mc.ple[1]) {
            var ple_ids: [16]usize = undefined;
            try eng.ple_policy.step(&eng.ple_tail_toks, tok, &ple_ids);
            const head_w = eng.mc.ple_dim / ple_ids.len;
            const ple_dst = eng.b_ple_emb.asU16();
            for (ple_ids, 0..) |pid, j| {
                try lookupPleRow(&eng.r, "model.language_model.layers.1.ple.ple_embedding.ngram_embedding", pid, ple_dst[j * head_w ..][0..head_w], eng.ple_info);
            }
        }

        if (c.tf_vk_l0_begin(eng.vk) != 0) return error.VkBeginFailed;
        eng.recordFront(eng.layers[0], step_spec);
        if (c.tf_vk_l0_submit_wait(eng.vk) != 0) {
                return error.VkSubmitFailed;
            }

        for (0..eng.mc.layers) |L| {
            const ls = eng.layers[L];
            traceRoute(eng.pos, L, eng.b_rlog.ptr[0 .. (eng.NE + 1) * 4]);
            try eng.ec.demand8(&eng.r, L, eng.b_picks.asU32()[0..eng.TK]);

            var spec_ids: [12]u32 = undefined;
            var spec_n: usize = 0;
            const do_spec = (step_spec and L + 1 < eng.mc.layers);
            if (do_spec) {
                const logs = eng.b_pf_logs.asF32()[0..eng.NE];
                const need = @max(eng.spec_topk, eng.TK + 1);
                var used: [256]bool = @splat(false);
                var top_id: [17]u32 = undefined;
                var top_val: [17]f32 = undefined;
                for (0..need) |k| {
                    var bv: f32 = -std.math.inf(f32);
                    var bi: u32 = 0;
                    for (0..eng.NE) |e| {
                        if (!used[e] and logs[e] > bv) {
                            bv = logs[e];
                            bi = @intCast(e);
                        }
                    }
                    used[bi] = true;
                    top_id[k] = bi;
                    top_val[k] = bv;
                }
                const s9 = top_val[eng.TK];
                for (0..eng.spec_topk) |k| {
                    if (top_val[k] - s9 >= eng.spec_margin) {
                        spec_ids[spec_n] = top_id[k];
                        spec_n += 1;
                    }
                }
            }

            if (c.tf_vk_l0_begin(eng.vk) != 0) return error.VkBeginFailed;
            eng.recordMoe(ls);

            if (L + 1 < eng.mc.layers) {
                eng.recordFront(eng.layers[L + 1], step_spec);
            } else if (want_logits) {
                const pc_fn: PcWbNorm = .{ .hidden = eng.D, .streams = eng.S, .do_wb = 0, .round_hf = 1, .eps = eng.mc.eps };
                c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_HC_WB_NORM, eng.s_final_norm, &pc_fn, @sizeOf(PcWbNorm), 1, 1, 1);
                const pc_fd: PcQ8 = .{ .n = eng.LR, .k = eng.W, .out_off = 0, .act = 1, .streams = eng.S };
                c.tf_vk_l0_dispatch(eng.vk, eng.p_gemv, eng.s_final_down, &pc_fd, @sizeOf(PcQ8), eng.gemvGrid(eng.LR), 1, 1);
                const pc_fu: PcUpMix = .{ .hidden = eng.D, .streams = eng.S, .k = eng.LR };
                c.tf_vk_l0_dispatch(eng.vk, eng.p_hc_up, eng.s_final_up, &pc_fu, @sizeOf(PcUpMix), (eng.D + 3) / 4, 1, 1);
                const pc_lm: PcQ8 = .{ .n = eng.VOCAB, .k = eng.D, .out_off = 0, .act = 0, .streams = eng.S };
                c.tf_vk_l0_dispatch(eng.vk, eng.p_lm, eng.s_lm_head, &pc_lm, @sizeOf(PcQ8), eng.lmGrid(eng.VOCAB), 1, 1);
                if (dry_n0 > 0) {
                    const pc_dry: PcDry = .{ .count = dry_n0, .vocab = eng.VOCAB };
                    c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_DRY_PENALTY, eng.s_dry_p0, &pc_dry, @sizeOf(PcDry), (dry_n0 + 63) / 64, 1, 1);
                }
                const pc_am: PcArgmax = .{ .vocab = eng.VOCAB };
                c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_ARGMAX_P1, eng.s_argmax_p1, &pc_am, @sizeOf(PcArgmax), 256, 1, 1);
                c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_ARGMAX_P2, eng.s_argmax_p2, &pc_am, 0, 1, 1, 1);
            }

            if (c.tf_vk_l0_submit_async(eng.vk) != 0) {
                return error.VkSubmitFailed;
            }
            if (do_spec and spec_n > 0) {
                eng.ec.prefetchStaging(&eng.r, L + 1, spec_ids[0..spec_n], eng.spec_max);
            }
            if (c.tf_vk_l0_wait(eng.vk) != 0) {
                return error.VkSubmitFailed;
            }
        }
        if (eng.pos < eng.stepped_ids.len) {
            eng.stepped_ids[eng.pos] = tok;
            eng.stepped_len = eng.pos + 1;
        }
        eng.pos += 1;

        if (!want_logits) return 0;
        const am_out = eng.b_am_out.asU32();
        if (am_out[1] != 0) return error.NonfiniteLogit;
        eng.last_draft_margin = @bitCast(am_out[2]);
        return am_out[0];
    }

    fn recordFrontM2(eng: *VkQwen4Engine, ls: LayerSets, do_wb: u32) void {
        const vk = eng.vk;
        if (ls.has_ple) {
            const pc_pk: PcQ8M2 = .{ .n = eng.W, .k = @intCast(eng.mc.ple_dim), .out_off = 0, .act = 0, .streams = eng.S, .y_stride = eng.W + eng.D };
            c.tf_vk_l0_dispatch_nb(vk, eng.p_gemv_m2, ls.s_ple_key, &pc_pk, @sizeOf(PcQ8M2), eng.gemvGrid(eng.W), 1, 1);
            const pc_pv: PcQ8M2 = .{ .n = eng.D, .k = @intCast(eng.mc.ple_dim), .out_off = eng.W, .act = 0, .streams = eng.S, .y_stride = eng.W + eng.D };
            c.tf_vk_l0_dispatch_nb(vk, eng.p_gemv_m2, ls.s_ple_val, &pc_pv, @sizeOf(PcQ8M2), eng.gemvGrid(eng.D), 1, 1);
            c.tf_vk_l0_barrier(vk);
            const pc_pg: PcPleGate = .{ .hidden = eng.D, .streams = eng.S, .eps = eng.mc.eps };
            c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_PLE_GATE, ls.s_ple_gate, &pc_pg, @sizeOf(PcPleGate), eng.S, 1, 1);
            c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_PLE_GATE, ls.s_ple_gate_t1, &pc_pg, @sizeOf(PcPleGate), eng.S, 1, 1);
            c.tf_vk_l0_barrier(vk);
            const pc_pc: PcPleConvM2 = .{ .wide = eng.W, .taps = @intCast(eng.mc.ple_conv), .dil = @intCast(eng.mc.ngram), .cur_bank = eng.cur_bank };
            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_PLE_CONV_M2, ls.s_ple_conv, &pc_pc, @sizeOf(PcPleConvM2), (eng.W + 255) / 256, 1, 1);
        }
        const pc_an: PcWbNormM2 = .{ .hidden = eng.D, .streams = eng.S, .do_wb = do_wb, .round_hf = 1, .eps = eng.mc.eps, .inj_stride = INJ_STRIDE_B / 2 };
        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_HC_WB_NORM_M2, ls.s_attn_norm, &pc_an, @sizeOf(PcWbNormM2), eng.S, 2, 1);
        const pc_ad: PcQ8M2 = .{ .n = eng.LR, .k = eng.W, .out_off = 0, .act = 1, .streams = eng.S, .y_stride = eng.LR };
        c.tf_vk_l0_dispatch_nb(vk, eng.p_gemv_sn_m2, ls.s_attn_down, &pc_ad, @sizeOf(PcQ8M2), eng.snM2Grid(eng.LR), 1, 1);
        const pc_ai: PcBf16M2 = .{ .n = eng.S, .k = eng.W, .act = 2, .streams = eng.S, .y_stride = INJ_STRIDE_B / 2 };
        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_BF16_GEMV_M2, ls.s_attn_inj, &pc_ai, @sizeOf(PcBf16M2), eng.S, 1, 1);
        c.tf_vk_l0_barrier(vk);
        const pc_au: PcUpMix = .{ .hidden = eng.D, .streams = eng.S, .k = eng.LR };
        if (eng.q4_mode) {
            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_HC_UP_MIX_Q4_M2, ls.s_attn_up, &pc_au, @sizeOf(PcUpMix), (eng.D + 3) / 4, 1, 1);
        } else {
            c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_HC_UP_MIX, ls.s_attn_up, &pc_au, @sizeOf(PcUpMix), (eng.D + 3) / 4, 1, 1);
            c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_HC_UP_MIX, ls.s_attn_up_t1, &pc_au, @sizeOf(PcUpMix), (eng.D + 3) / 4, 1, 1);
            c.tf_vk_l0_barrier(vk);
        }

        // Only inside stepPair's per-layer buffers, whose pool was reset in the same buffer (gp_front_armed).
        const gp = eng.gp_front_armed;
        if (gp) c.tf_vk_l0_ts(vk, 4);
        if (ls.is_linear) {
            if (ls.s_gdn_proj >= 0) {
                const n_proj = eng.CH + eng.VW + 2 * eng.VH;
                const pc_proj: PcQ8M2 = .{ .n = n_proj, .k = eng.D, .out_off = 0, .act = 0, .streams = eng.S, .y_stride = eng.PW_STRIDE };
                c.tf_vk_l0_dispatch(vk, eng.p_gemv_m2, ls.s_gdn_proj, &pc_proj, @sizeOf(PcQ8M2), eng.gemvGrid(n_proj), 1, 1);
            } else {
                const pc_qkv: PcQ8M2 = .{ .n = eng.CH, .k = eng.D, .out_off = 0, .act = 0, .streams = eng.S, .y_stride = eng.PW_STRIDE };
                c.tf_vk_l0_dispatch_nb(vk, eng.p_gemv_m2, ls.s_qkv, &pc_qkv, @sizeOf(PcQ8M2), eng.gemvGrid(eng.CH), 1, 1);
                const pc_z: PcQ8M2 = .{ .n = eng.VW, .k = eng.D, .out_off = eng.CH, .act = 0, .streams = eng.S, .y_stride = eng.PW_STRIDE };
                c.tf_vk_l0_dispatch_nb(vk, eng.p_gemv_m2, ls.s_z, &pc_z, @sizeOf(PcQ8M2), eng.gemvGrid(eng.VW), 1, 1);
                const pc_b: PcQ8M2 = .{ .n = eng.VH, .k = eng.D, .out_off = eng.CH + eng.VW, .act = 0, .streams = eng.S, .y_stride = eng.PW_STRIDE };
                c.tf_vk_l0_dispatch_nb(vk, eng.p_gemv_m2, ls.s_b, &pc_b, @sizeOf(PcQ8M2), eng.gemvGrid(eng.VH), 1, 1);
                const pc_a: PcQ8M2 = .{ .n = eng.VH, .k = eng.D, .out_off = eng.CH + eng.VW + eng.VH, .act = 0, .streams = eng.S, .y_stride = eng.PW_STRIDE };
                c.tf_vk_l0_dispatch_nb(vk, eng.p_gemv_m2, ls.s_a, &pc_a, @sizeOf(PcQ8M2), eng.gemvGrid(eng.VH), 1, 1);
                c.tf_vk_l0_barrier(vk);
            }
            const pc_gf: PcGdnFrontM2 = .{ .keys = @intCast(eng.mc.key_heads), .values = eng.VH, .conv_bf16 = @intFromBool(eng.conv_bf16), .cur_bank = eng.cur_bank, .x_stride = eng.PW_STRIDE };
            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_GDN_FRONT_M2, ls.s_gdn_front, &pc_gf, @sizeOf(PcGdnFrontM2), eng.CH / 128, 1, 1);
            const pc_gr: PcGdnRecurM2 = .{ .keys = @intCast(eng.mc.key_heads), .values = eng.VH, .gate_sig = @intFromBool(eng.mc.gate == .sigmoid), .norm_mid = @intFromBool(eng.norm_mid_bf16), .eps = eng.mc.eps, .cur_bank = eng.cur_bank, .x_stride = eng.PW_STRIDE, .has_pending = @intFromBool(eng.gdn_pending) };
            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_GDN_RECUR_M2, ls.s_gdn_recur, &pc_gr, @sizeOf(PcGdnRecurM2), eng.VH, 1, 1);
            eng.dispatchHereticAttnCol(ls, 2);
            const pc_wo: PcQ8M2 = .{ .n = eng.D, .k = eng.VW, .out_off = 0, .act = 0, .streams = eng.S, .y_stride = eng.D };
            c.tf_vk_l0_dispatch(vk, eng.p_gemv_m2, ls.s_wout, &pc_wo, @sizeOf(PcQ8M2), eng.gemvGrid(eng.D), 1, 1);
            eng.dispatchHereticAttnProj(ls, 2, 0, false);
        } else {
            if (ls.s_qsa_qkv >= 0) {
                const pc_qkv: PcQ8M2 = .{ .n = eng.QSA_PW, .k = eng.D, .out_off = 0, .act = 0, .streams = eng.S, .y_stride = eng.QSA_PW };
                c.tf_vk_l0_dispatch(vk, eng.p_gemv_m2, ls.s_qsa_qkv, &pc_qkv, @sizeOf(PcQ8M2), eng.gemvGrid(eng.QSA_PW), 1, 1);
            } else {
                const pc_q: PcQ8M2 = .{ .n = eng.NQ * 2 * eng.HD, .k = eng.D, .out_off = 0, .act = 0, .streams = eng.S, .y_stride = eng.QSA_PW };
                c.tf_vk_l0_dispatch_nb(vk, eng.p_gemv_m2, ls.s_q, &pc_q, @sizeOf(PcQ8M2), eng.gemvGrid(eng.NQ * 2 * eng.HD), 1, 1);
                const pc_k: PcQ8M2 = .{ .n = eng.NKV * eng.HD, .k = eng.D, .out_off = eng.NQ * 2 * eng.HD, .act = 0, .streams = eng.S, .y_stride = eng.QSA_PW };
                c.tf_vk_l0_dispatch_nb(vk, eng.p_gemv_sn_m2, ls.s_k, &pc_k, @sizeOf(PcQ8M2), eng.snM2Grid(eng.NKV * eng.HD), 1, 1);
                const pc_v: PcQ8M2 = .{ .n = eng.NKV * eng.HD, .k = eng.D, .out_off = eng.NQ * 2 * eng.HD + eng.NKV * eng.HD, .act = 0, .streams = eng.S, .y_stride = eng.QSA_PW };
                c.tf_vk_l0_dispatch_nb(vk, eng.p_gemv_sn_m2, ls.s_v, &pc_v, @sizeOf(PcQ8M2), eng.snM2Grid(eng.NKV * eng.HD), 1, 1);
                c.tf_vk_l0_barrier(vk);
            }
            const sc = 1.0 / @sqrt(@as(f32, @floatFromInt(eng.HD)));
            if (ls.s_qsa_prep_m2 >= 0 and ls.s_qsa_attn_m2 >= 0) {
                const pc_qp: PcQsaPrepMb = .{ .nq = eng.NQ, .nkv = eng.NKV, .hd = eng.HD, .rd = eng.RD, .pos0 = eng.pos, .n_tok = 2, .qsa_pw = eng.QSA_PW, .eps = eng.mc.eps, .log2base = eng.log2_theta, .tok_off = 0 };
                c.tf_vk_l0_dispatch(vk, c.VK_PIPE_QSA_PREP_MB, ls.s_qsa_prep_m2, &pc_qp, @sizeOf(PcQsaPrepMb), eng.NQ + eng.NKV, 2, 1);
                const pc_qa: PcQsaAttnMb = .{ .nq = eng.NQ, .nkv = eng.NKV, .hd = eng.HD, .pos0 = eng.pos, .n_tok = 2, .qsa_pw = eng.QSA_PW, .scale = sc, .tok_off = 0 };
                c.tf_vk_l0_dispatch(vk, c.VK_PIPE_QSA_ATTN_MB, ls.s_qsa_attn_m2, &pc_qa, @sizeOf(PcQsaAttnMb), eng.NQ, 1, 1);
            } else {
                const pc_qp0: PcQsaPrep = .{ .nq = eng.NQ, .nkv = eng.NKV, .hd = eng.HD, .rd = eng.RD, .pos = eng.pos, .eps = eng.mc.eps, .log2base = eng.log2_theta };
                const pc_qp1: PcQsaPrep = .{ .nq = eng.NQ, .nkv = eng.NKV, .hd = eng.HD, .rd = eng.RD, .pos = eng.pos + 1, .eps = eng.mc.eps, .log2base = eng.log2_theta };
                c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_QSA_PREP, ls.s_qsa_prep, &pc_qp0, @sizeOf(PcQsaPrep), eng.NQ + eng.NKV, 1, 1);
                c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_QSA_PREP, ls.s_qsa_prep_t1, &pc_qp1, @sizeOf(PcQsaPrep), eng.NQ + eng.NKV, 1, 1);
                c.tf_vk_l0_barrier(vk);
                const pc_qa0: PcQsaAttn = .{ .nq = eng.NQ, .nkv = eng.NKV, .hd = eng.HD, .ntok = eng.pos + 1, .scale = sc };
                const pc_qa1: PcQsaAttn = .{ .nq = eng.NQ, .nkv = eng.NKV, .hd = eng.HD, .ntok = eng.pos + 2, .scale = sc };
                c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_QSA_ATTN, ls.s_qsa_attn, &pc_qa0, @sizeOf(PcQsaAttn), eng.NQ, 1, 1);
                c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_QSA_ATTN, ls.s_qsa_attn_t1, &pc_qa1, @sizeOf(PcQsaAttn), eng.NQ, 1, 1);
                c.tf_vk_l0_barrier(vk);
            }
            eng.dispatchHereticAttnCol(ls, 2);
            const pc_wo: PcQ8M2 = .{ .n = eng.D, .k = eng.NQ * eng.HD, .out_off = 0, .act = 0, .streams = eng.S, .y_stride = eng.D };
            c.tf_vk_l0_dispatch(vk, eng.p_gemv_m2, ls.s_wout, &pc_wo, @sizeOf(PcQ8M2), eng.gemvGrid(eng.D), 1, 1);
            eng.dispatchHereticAttnProj(ls, 2, 0, false);
        }

        if (gp) c.tf_vk_l0_ts(vk, 5);
        const pc_mn: PcWbNormM2 = .{ .hidden = eng.D, .streams = eng.S, .do_wb = 1, .round_hf = 1, .eps = eng.mc.eps, .inj_stride = INJ_STRIDE_B / 2 };
        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_HC_WB_NORM_M2, ls.s_mlp_wbnorm, &pc_mn, @sizeOf(PcWbNormM2), eng.S, 2, 1);
        const pc_md: PcQ8M2 = .{ .n = eng.LR, .k = eng.W, .out_off = 0, .act = 1, .streams = eng.S, .y_stride = eng.LR };
        c.tf_vk_l0_dispatch_nb(vk, eng.p_gemv_sn_m2, ls.s_mlp_down, &pc_md, @sizeOf(PcQ8M2), eng.snM2Grid(eng.LR), 1, 1);
        const pc_mi: PcBf16M2 = .{ .n = eng.S, .k = eng.W, .act = 2, .streams = eng.S, .y_stride = INJ_STRIDE_B / 2 };
        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_BF16_GEMV_M2, ls.s_mlp_inj, &pc_mi, @sizeOf(PcBf16M2), eng.S, 1, 1);
        c.tf_vk_l0_barrier(vk);
        const pc_mu: PcUpMix = .{ .hidden = eng.D, .streams = eng.S, .k = eng.LR };
        if (eng.q4_mode) {
            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_HC_UP_MIX_Q4_M2, ls.s_mlp_up, &pc_mu, @sizeOf(PcUpMix), (eng.D + 3) / 4, 1, 1);
        } else {
            c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_HC_UP_MIX, ls.s_mlp_up, &pc_mu, @sizeOf(PcUpMix), (eng.D + 3) / 4, 1, 1);
            c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_HC_UP_MIX, ls.s_mlp_up_t1, &pc_mu, @sizeOf(PcUpMix), (eng.D + 3) / 4, 1, 1);
            c.tf_vk_l0_barrier(vk);
        }
        if (gp) c.tf_vk_l0_ts(vk, 6);
        const pc_rl_m2: PcRouterLogitsM2 = .{ .k = eng.D, .experts = eng.NE, .out_stride = RLOG_STRIDE_B / 4 };
        const r_wg: u32 = (eng.NE + 2) / 2;
        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_ROUTER_LOGITS_M2, ls.s_router_logits, &pc_rl_m2, @sizeOf(PcRouterLogitsM2), r_wg, 1, 1);
        const pf_this = (eng.pf_max > 0 and ls.s_pf_router_logits >= 0);
        if (pf_this) {
            c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_ROUTER_LOGITS_M2, ls.s_pf_router_logits, &pc_rl_m2, @sizeOf(PcRouterLogitsM2), r_wg, 1, 1);
        }
        c.tf_vk_l0_barrier(vk);
        if (eng.s_route_topk_m2 >= 0) {
            const pc_tk_m2: PcRouteTopkMb = .{ .experts = eng.NE, .topk = eng.TK, .log_stride = RLOG_STRIDE_B / 4, .pick_stride = PICKS_STRIDE_B / 4, .n_tok = 2, .tok_off = 0, .norm_k = eng.TOPK_NORM_K };
            c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_ROUTE_TOPK_MB, eng.s_route_topk_m2, &pc_tk_m2, @sizeOf(PcRouteTopkMb), 2, 1, 1);
            if (pf_this) {
                const pc_pf_m2: PcRouteTopkMb = .{ .experts = eng.NE, .topk = eng.TK, .log_stride = RLOG_STRIDE_B / 4, .pick_stride = PICKS_STRIDE_B / 4, .n_tok = 2, .tok_off = 0, .norm_k = 0 };
                c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_ROUTE_TOPK_MB, eng.s_pf_topk_m2, &pc_pf_m2, @sizeOf(PcRouteTopkMb), 2, 1, 1);
            }
        } else {
            const pc_tk: PcRouteTopk = .{ .experts = eng.NE, .topk = eng.TK, .norm_k = eng.TOPK_NORM_K };
            c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_ROUTE_TOPK, eng.s_route_topk, &pc_tk, @sizeOf(PcRouteTopk), 1, 1, 1);
            c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_ROUTE_TOPK, eng.s_route_topk_t1, &pc_tk, @sizeOf(PcRouteTopk), 1, 1, 1);
            if (pf_this) {
                const pc_pf: PcRouteTopk = .{ .experts = eng.NE, .topk = eng.TK, .norm_k = 0 };
                c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_ROUTE_TOPK, eng.s_pf_topk, &pc_pf, @sizeOf(PcRouteTopk), 1, 1, 1);
                c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_ROUTE_TOPK, eng.s_pf_topk_t1, &pc_pf, @sizeOf(PcRouteTopk), 1, 1, 1);
            }
        }
    }

    /// Speculatively chains one full zero-miss layer (moe[Lc] + front[Lc+1]) inside the current command buffer
    /// using vkCmdDispatchIndirect. If ANY expert of Lc misses in K2S, ts_chain_plan_m2 zeroes all indirect grids
    /// so every dispatch below executes 0 workgroups (100% hardware no-op, zero state mutation!).
    fn recordChainLayerM2(eng: *VkQwen4Engine, Lc: usize, slot: u32) void {
        const vk = eng.vk;
        const ls = eng.layers[Lc];
        const ls_next = eng.layers[Lc + 1];
        const ibuf = eng.b_ind_chain.id;
        const sb: u64 = @as(u64, slot) * 512;

        // Ensure route_topk_m2 of Lc finished writing b_picks before ts_chain_plan_m2 reads it.
        c.tf_vk_l0_barrier(vk);
        const pc_cp: PcChainPlanM2 = .{
            .layer = @intCast(Lc),
            .slot = slot,
            .topk = eng.TK,
            .pick_stride = PICKS_STRIDE_B / 4,
            .D = eng.D,
            .MI = eng.MI,
            .S = eng.S,
            .LR = eng.LR,
            .CH = eng.CH,
            .VH = eng.VH,
            .NQ = eng.NQ,
            .NKV = eng.NKV,
            .NE = eng.NE,
            .gdn_proj_gx = eng.gemvGrid(eng.CH + eng.VW + 2 * eng.VH),
            .qsa_qkv_gx = eng.gemvGrid(eng.QSA_PW),
            .rot_in = eng.ts_rot_in,
            .rot_mid = eng.ts_rot_mid,
        };
        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_TS_CHAIN_PLAN_M2, eng.s_chain_plan, &pc_cp, @sizeOf(PcChainPlanM2), 1, 1, 1);
        c.tf_vk_l0_barrier_ind(vk);

        // MoE of Lc (all indirect; fuses MLP writeback into front[Lc+1]'s hc_wb_norm_m2!)
        const pc_ri: PcTsRot = .{ .len = eng.D, .n = eng.ts_rot_in, .inv_sqrt_n = 1.0 / @sqrt(@as(f32, @floatFromInt(eng.ts_rot_in))) };
        c.tf_vk_l0_dispatch_ind(vk, c.VK_PIPE_TS_ROT_BF16, eng.s_ts_rot_in, &pc_ri, @sizeOf(PcTsRot), ibuf, sb + 0 * 16);
        const pc_gu: PcTsM2 = .{ .n_uniq = 16, .topk = eng.TK, .n = eng.MI, .k = eng.D };
        c.tf_vk_l0_dispatch_ind_nb(vk, c.VK_PIPE_TS_GATE_UP_M2, eng.s_ts_gu_chain[slot], &pc_gu, @sizeOf(PcTsM2), ibuf, sb + 1 * 16);
        const pc_sg: PcShGua = .{ .n = eng.MI, .k = eng.D };
        c.tf_vk_l0_dispatch_ind_nb(vk, c.VK_PIPE_SHARED_GUA_Q4_M2, ls.s_sh_gua, &pc_sg, @sizeOf(PcShGua), ibuf, sb + 2 * 16);
        c.tf_vk_l0_barrier(vk);
        const pc_rm: PcTsRot = .{ .len = eng.MI, .n = eng.ts_rot_mid, .inv_sqrt_n = 1.0 / @sqrt(@as(f32, @floatFromInt(eng.ts_rot_mid))) };
        c.tf_vk_l0_dispatch_ind(vk, c.VK_PIPE_TS_ROT_F32, eng.s_ts_rot_mid, &pc_rm, @sizeOf(PcTsRot), ibuf, sb + 3 * 16);
        const pc_dn: PcTsM2 = .{ .n_uniq = 16, .topk = eng.TK, .n = eng.D, .k = eng.MI };
        c.tf_vk_l0_dispatch_ind_nb(vk, c.VK_PIPE_TS_DOWN_M2, eng.s_ts_dn_chain[slot], &pc_dn, @sizeOf(PcTsM2), ibuf, sb + 4 * 16);
        const pc_sd: PcQ8M2 = .{ .n = eng.D, .k = eng.MI, .out_off = 0, .act = 0, .streams = eng.S, .y_stride = eng.D };
        c.tf_vk_l0_dispatch_ind_nb(vk, eng.p_gemv_m2, ls.s_sh_down, &pc_sd, @sizeOf(PcQ8M2), ibuf, sb + 5 * 16);
        c.tf_vk_l0_barrier(vk);
        eng.dispatchMoeCombineInd(Lc, ibuf, sb);

        // Front of Lc+1 (all indirect, starting with fused writeback+attn_norm do_wb=1!)
        const pc_an: PcWbNormM2 = .{ .hidden = eng.D, .streams = eng.S, .do_wb = 1, .round_hf = 1, .eps = eng.mc.eps, .inj_stride = INJ_STRIDE_B / 2 };
        c.tf_vk_l0_dispatch_ind(vk, c.VK_PIPE_HC_WB_NORM_M2, ls_next.s_attn_norm, &pc_an, @sizeOf(PcWbNormM2), ibuf, sb + 7 * 16);
        const pc_ad: PcQ8M2 = .{ .n = eng.LR, .k = eng.W, .out_off = 0, .act = 1, .streams = eng.S, .y_stride = eng.LR };
        c.tf_vk_l0_dispatch_ind_nb(vk, eng.p_gemv_sn_m2, ls_next.s_attn_down, &pc_ad, @sizeOf(PcQ8M2), ibuf, sb + 8 * 16);
        const pc_ai: PcBf16M2 = .{ .n = eng.S, .k = eng.W, .act = 2, .streams = eng.S, .y_stride = INJ_STRIDE_B / 2 };
        c.tf_vk_l0_dispatch_ind_nb(vk, c.VK_PIPE_BF16_GEMV_M2, ls_next.s_attn_inj, &pc_ai, @sizeOf(PcBf16M2), ibuf, sb + 9 * 16);
        c.tf_vk_l0_barrier(vk);
        const pc_au: PcUpMix = .{ .hidden = eng.D, .streams = eng.S, .k = eng.LR };
        c.tf_vk_l0_dispatch_ind(vk, c.VK_PIPE_HC_UP_MIX_Q4_M2, ls_next.s_attn_up, &pc_au, @sizeOf(PcUpMix), ibuf, sb + 10 * 16);

        if (ls_next.is_linear) {
            const n_proj = eng.CH + eng.VW + 2 * eng.VH;
            const pc_proj: PcQ8M2 = .{ .n = n_proj, .k = eng.D, .out_off = 0, .act = 0, .streams = eng.S, .y_stride = eng.PW_STRIDE };
            c.tf_vk_l0_dispatch_ind(vk, eng.p_gemv_m2, ls_next.s_gdn_proj, &pc_proj, @sizeOf(PcQ8M2), ibuf, sb + 11 * 16);
            const pc_gf: PcGdnFrontM2 = .{ .keys = @intCast(eng.mc.key_heads), .values = eng.VH, .conv_bf16 = @intFromBool(eng.conv_bf16), .cur_bank = eng.cur_bank, .x_stride = eng.PW_STRIDE };
            c.tf_vk_l0_dispatch_ind(vk, c.VK_PIPE_GDN_FRONT_M2, ls_next.s_gdn_front, &pc_gf, @sizeOf(PcGdnFrontM2), ibuf, sb + 12 * 16);
            const pc_gr: PcGdnRecurM2 = .{ .keys = @intCast(eng.mc.key_heads), .values = eng.VH, .gate_sig = @intFromBool(eng.mc.gate == .sigmoid), .norm_mid = @intFromBool(eng.norm_mid_bf16), .eps = eng.mc.eps, .cur_bank = eng.cur_bank, .x_stride = eng.PW_STRIDE, .has_pending = @intFromBool(eng.gdn_pending) };
            c.tf_vk_l0_dispatch_ind(vk, c.VK_PIPE_GDN_RECUR_M2, ls_next.s_gdn_recur, &pc_gr, @sizeOf(PcGdnRecurM2), ibuf, sb + 13 * 16);
            const pc_wo: PcQ8M2 = .{ .n = eng.D, .k = eng.VW, .out_off = 0, .act = 0, .streams = eng.S, .y_stride = eng.D };
            c.tf_vk_l0_dispatch_ind(vk, eng.p_gemv_m2, ls_next.s_wout, &pc_wo, @sizeOf(PcQ8M2), ibuf, sb + 5 * 16);
            eng.dispatchHereticAttnProjInd(ls_next, ibuf, sb + 18 * 16);
        } else {
            const pc_qkv: PcQ8M2 = .{ .n = eng.QSA_PW, .k = eng.D, .out_off = 0, .act = 0, .streams = eng.S, .y_stride = eng.QSA_PW };
            c.tf_vk_l0_dispatch_ind(vk, eng.p_gemv_m2, ls_next.s_qsa_qkv, &pc_qkv, @sizeOf(PcQ8M2), ibuf, sb + 14 * 16);
            const sc = 1.0 / @sqrt(@as(f32, @floatFromInt(eng.HD)));
            const pc_qp: PcQsaPrepMb = .{ .nq = eng.NQ, .nkv = eng.NKV, .hd = eng.HD, .rd = eng.RD, .pos0 = eng.pos, .n_tok = 2, .qsa_pw = eng.QSA_PW, .eps = eng.mc.eps, .log2base = eng.log2_theta, .tok_off = 0 };
            c.tf_vk_l0_dispatch_ind(vk, c.VK_PIPE_QSA_PREP_MB, ls_next.s_qsa_prep_m2, &pc_qp, @sizeOf(PcQsaPrepMb), ibuf, sb + 15 * 16);
            const pc_qa: PcQsaAttnMb = .{ .nq = eng.NQ, .nkv = eng.NKV, .hd = eng.HD, .pos0 = eng.pos, .n_tok = 2, .qsa_pw = eng.QSA_PW, .scale = sc, .tok_off = 0 };
            c.tf_vk_l0_dispatch_ind(vk, c.VK_PIPE_QSA_ATTN_MB, ls_next.s_qsa_attn_m2, &pc_qa, @sizeOf(PcQsaAttnMb), ibuf, sb + 16 * 16);
            const pc_wo: PcQ8M2 = .{ .n = eng.D, .k = eng.NQ * eng.HD, .out_off = 0, .act = 0, .streams = eng.S, .y_stride = eng.D };
            c.tf_vk_l0_dispatch_ind(vk, eng.p_gemv_m2, ls_next.s_wout, &pc_wo, @sizeOf(PcQ8M2), ibuf, sb + 5 * 16);
            eng.dispatchHereticAttnProjInd(ls_next, ibuf, sb + 18 * 16);
        }

        const pc_mn: PcWbNormM2 = .{ .hidden = eng.D, .streams = eng.S, .do_wb = 1, .round_hf = 1, .eps = eng.mc.eps, .inj_stride = INJ_STRIDE_B / 2 };
        c.tf_vk_l0_dispatch_ind(vk, c.VK_PIPE_HC_WB_NORM_M2, ls_next.s_mlp_wbnorm, &pc_mn, @sizeOf(PcWbNormM2), ibuf, sb + 7 * 16);
        const pc_md: PcQ8M2 = .{ .n = eng.LR, .k = eng.W, .out_off = 0, .act = 1, .streams = eng.S, .y_stride = eng.LR };
        c.tf_vk_l0_dispatch_ind_nb(vk, eng.p_gemv_sn_m2, ls_next.s_mlp_down, &pc_md, @sizeOf(PcQ8M2), ibuf, sb + 8 * 16);
        const pc_mi: PcBf16M2 = .{ .n = eng.S, .k = eng.W, .act = 2, .streams = eng.S, .y_stride = INJ_STRIDE_B / 2 };
        c.tf_vk_l0_dispatch_ind_nb(vk, c.VK_PIPE_BF16_GEMV_M2, ls_next.s_mlp_inj, &pc_mi, @sizeOf(PcBf16M2), ibuf, sb + 9 * 16);
        c.tf_vk_l0_barrier(vk);
        const pc_mu: PcUpMix = .{ .hidden = eng.D, .streams = eng.S, .k = eng.LR };
        c.tf_vk_l0_dispatch_ind(vk, c.VK_PIPE_HC_UP_MIX_Q4_M2, ls_next.s_mlp_up, &pc_mu, @sizeOf(PcUpMix), ibuf, sb + 10 * 16);

        const pc_rl_m2: PcRouterLogitsM2 = .{ .k = eng.D, .experts = eng.NE, .out_stride = RLOG_STRIDE_B / 4 };
        c.tf_vk_l0_dispatch_ind_nb(vk, c.VK_PIPE_ROUTER_LOGITS_M2, ls_next.s_router_logits, &pc_rl_m2, @sizeOf(PcRouterLogitsM2), ibuf, sb + 17 * 16);
        const pf_this = (eng.pf_max > 0 and ls_next.s_pf_router_logits >= 0 and eng.s_pf_topk_m2 >= 0);
        if (pf_this) {
            c.tf_vk_l0_dispatch_ind_nb(vk, c.VK_PIPE_ROUTER_LOGITS_M2, ls_next.s_pf_router_logits, &pc_rl_m2, @sizeOf(PcRouterLogitsM2), ibuf, sb + 17 * 16);
        }
        c.tf_vk_l0_barrier(vk);
        const pc_tk_m2: PcRouteTopkMb = .{ .experts = eng.NE, .topk = eng.TK, .log_stride = RLOG_STRIDE_B / 4, .pick_stride = PICKS_STRIDE_B / 4, .n_tok = 2, .tok_off = 0, .norm_k = eng.TOPK_NORM_K };
        c.tf_vk_l0_dispatch_ind_nb(vk, c.VK_PIPE_ROUTE_TOPK_MB, eng.s_route_topk_m2, &pc_tk_m2, @sizeOf(PcRouteTopkMb), ibuf, sb + 18 * 16);
        if (pf_this) {
            const pc_pf_m2: PcRouteTopkMb = .{ .experts = eng.NE, .topk = eng.TK, .log_stride = RLOG_STRIDE_B / 4, .pick_stride = PICKS_STRIDE_B / 4, .n_tok = 2, .tok_off = 0, .norm_k = 0 };
            c.tf_vk_l0_dispatch_ind_nb(vk, c.VK_PIPE_ROUTE_TOPK_MB, eng.s_pf_topk_m2, &pc_pf_m2, @sizeOf(PcRouteTopkMb), ibuf, sb + 18 * 16);
        }
    }

    /// Speculatively chains Layer 39 MoE + final HC + lm_head + argmax inside the current submit
    /// when all Layer 39 experts are hits and DRY penalties are inactive. Saves 1 full submit+wait!
    fn recordChainFinalM2(eng: *VkQwen4Engine, slot: u32) void {
        const vk = eng.vk;
        const ls = eng.layers[eng.mc.layers - 1];
        const ibuf = eng.b_ind_chain.id;
        const sb: u64 = @as(u64, slot) * 512;

        c.tf_vk_l0_barrier(vk);
        const pc_cp: PcChainPlanM2 = .{
            .layer = @intCast(eng.mc.layers - 1),
            .slot = slot,
            .topk = eng.TK,
            .pick_stride = PICKS_STRIDE_B / 4,
            .D = eng.D,
            .MI = eng.MI,
            .S = eng.S,
            .LR = eng.LR,
            .CH = eng.CH,
            .VH = eng.VH,
            .NQ = eng.NQ,
            .NKV = eng.NKV,
            .NE = eng.NE,
            .gdn_proj_gx = eng.gemvGrid(eng.CH + eng.VW + 2 * eng.VH),
            .qsa_qkv_gx = eng.lmGrid(eng.VOCAB),
            .rot_in = eng.ts_rot_in,
            .rot_mid = eng.ts_rot_mid,
        };
        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_TS_CHAIN_PLAN_M2, eng.s_chain_plan, &pc_cp, @sizeOf(PcChainPlanM2), 1, 1, 1);
        c.tf_vk_l0_barrier_ind(vk);

        const pc_ri: PcTsRot = .{ .len = eng.D, .n = eng.ts_rot_in, .inv_sqrt_n = 1.0 / @sqrt(@as(f32, @floatFromInt(eng.ts_rot_in))) };
        c.tf_vk_l0_dispatch_ind(vk, c.VK_PIPE_TS_ROT_BF16, eng.s_ts_rot_in, &pc_ri, @sizeOf(PcTsRot), ibuf, sb + 0 * 16);
        const pc_gu: PcTsM2 = .{ .n_uniq = 16, .topk = eng.TK, .n = eng.MI, .k = eng.D };
        c.tf_vk_l0_dispatch_ind_nb(vk, c.VK_PIPE_TS_GATE_UP_M2, eng.s_ts_gu_chain[slot], &pc_gu, @sizeOf(PcTsM2), ibuf, sb + 1 * 16);
        const pc_sg: PcShGua = .{ .n = eng.MI, .k = eng.D };
        c.tf_vk_l0_dispatch_ind_nb(vk, c.VK_PIPE_SHARED_GUA_Q4_M2, ls.s_sh_gua, &pc_sg, @sizeOf(PcShGua), ibuf, sb + 2 * 16);
        c.tf_vk_l0_barrier(vk);
        const pc_rm: PcTsRot = .{ .len = eng.MI, .n = eng.ts_rot_mid, .inv_sqrt_n = 1.0 / @sqrt(@as(f32, @floatFromInt(eng.ts_rot_mid))) };
        c.tf_vk_l0_dispatch_ind(vk, c.VK_PIPE_TS_ROT_F32, eng.s_ts_rot_mid, &pc_rm, @sizeOf(PcTsRot), ibuf, sb + 3 * 16);
        const pc_dn: PcTsM2 = .{ .n_uniq = 16, .topk = eng.TK, .n = eng.D, .k = eng.MI };
        c.tf_vk_l0_dispatch_ind_nb(vk, c.VK_PIPE_TS_DOWN_M2, eng.s_ts_dn_chain[slot], &pc_dn, @sizeOf(PcTsM2), ibuf, sb + 4 * 16);
        const pc_sd: PcQ8M2 = .{ .n = eng.D, .k = eng.MI, .out_off = 0, .act = 0, .streams = eng.S, .y_stride = eng.D };
        c.tf_vk_l0_dispatch_ind_nb(vk, eng.p_gemv_m2, ls.s_sh_down, &pc_sd, @sizeOf(PcQ8M2), ibuf, sb + 5 * 16);
        c.tf_vk_l0_barrier(vk);
        eng.dispatchMoeCombineInd(eng.mc.layers - 1, ibuf, sb);

        // Final HC norm (fused writeback do_wb=1) + down + up + lm_head + argmax
        const pc_fn: PcWbNormM2 = .{ .hidden = eng.D, .streams = eng.S, .do_wb = 1, .round_hf = 1, .eps = eng.mc.eps, .inj_stride = INJ_STRIDE_B / 2 };
        c.tf_vk_l0_dispatch_ind(vk, c.VK_PIPE_HC_WB_NORM_M2, eng.s_final_norm, &pc_fn, @sizeOf(PcWbNormM2), ibuf, sb + 7 * 16);
        const pc_fd: PcQ8M2 = .{ .n = eng.LR, .k = eng.W, .out_off = 0, .act = 1, .streams = eng.S, .y_stride = eng.LR };
        c.tf_vk_l0_dispatch_ind(vk, eng.p_gemv_sn_m2, eng.s_final_down, &pc_fd, @sizeOf(PcQ8M2), ibuf, sb + 8 * 16);
        const pc_fu: PcUpMix = .{ .hidden = eng.D, .streams = eng.S, .k = eng.LR };
        c.tf_vk_l0_dispatch_ind(vk, c.VK_PIPE_HC_UP_MIX_Q4_M2, eng.s_final_up, &pc_fu, @sizeOf(PcUpMix), ibuf, sb + 10 * 16);
        const pc_lm: PcQ8M2 = .{ .n = eng.VOCAB, .k = eng.D, .out_off = 0, .act = 0, .streams = eng.S, .y_stride = eng.VOCAB };
        c.tf_vk_l0_dispatch_ind(vk, eng.p_lm_m2, eng.s_lm_head, &pc_lm, @sizeOf(PcQ8M2), ibuf, sb + 14 * 16);
        const pc_am: PcArgmax = .{ .vocab = eng.VOCAB };
        c.tf_vk_l0_dispatch_ind_nb(vk, c.VK_PIPE_ARGMAX_P1, eng.s_argmax_p1, &pc_am, @sizeOf(PcArgmax), ibuf, sb + 15 * 16);
        c.tf_vk_l0_dispatch_ind_nb(vk, c.VK_PIPE_ARGMAX_P1, eng.s_argmax_p1_t1, &pc_am, @sizeOf(PcArgmax), ibuf, sb + 15 * 16);
        c.tf_vk_l0_barrier(vk);
        c.tf_vk_l0_dispatch_ind_nb(vk, c.VK_PIPE_ARGMAX_P2, eng.s_argmax_p2, &pc_am, 0, ibuf, sb + 16 * 16);
        c.tf_vk_l0_dispatch_ind_nb(vk, c.VK_PIPE_ARGMAX_P2, eng.s_argmax_p2_t1, &pc_am, 0, ibuf, sb + 16 * 16);
    }

    /// Sync speculative 5-bank conv_bank and multi-step gdn_pending_undo back to 2-bank cur_bank
    /// before entering stepPair or prefillChunk (e.g. on Turn 2 of multi-turn chat). Zero cost during decode.
    fn syncSpecToM2(eng: *VkQwen4Engine) void {
        if (eng.conv_bank != eng.cur_bank) {
            const bank_bytes: usize = 3 * @as(usize, eng.CH) * 2;
            const src_off = @as(usize, eng.conv_bank) * bank_bytes;
            const dst_off = @as(usize, eng.cur_bank) * bank_bytes;
            for (0..eng.mc.layers) |L| {
                if (eng.layers[L].b_conv) |b| {
                    @memcpy(b.ptr[dst_off..][0..bank_bytes], b.ptr[src_off..][0..bank_bytes]);
                }
            }
            if (eng.mc.ple[1]) {
                const ple_bank_bytes: usize = (eng.mc.ple_conv - 1) * eng.mc.ngram * @as(usize, eng.W) * 2;
                const p_src = @as(usize, eng.conv_bank) * ple_bank_bytes;
                const p_dst = @as(usize, eng.cur_bank) * ple_bank_bytes;
                @memcpy(eng.b_ple_tail.ptr[p_dst..][0..ple_bank_bytes], eng.b_ple_tail.ptr[p_src..][0..ple_bank_bytes]);
            }
            eng.conv_bank = eng.cur_bank;
        }
        if (eng.gdn_pending_undo > 1) {
            const bank_elems: usize = @as(usize, eng.VH) * 128 * 128;
            const undo_step_stride: usize = @as(usize, eng.VH) * 260;
            const cur_off = @as(usize, eng.cur_bank) * bank_elems;
            for (0..eng.mc.layers) |L| {
                if (eng.layers[L].b_state) |bs| {
                    if (eng.layers[L].b_undo) |bu| {
                        const st = bs.asF32()[cur_off..][0..bank_elems];
                        const un = bu.asF32();
                        for (0..eng.gdn_pending_undo) |u| {
                            const ubase = u * undo_step_stride;
                            for (0..eng.VH) |h| {
                                const h_off = h * 128 * 128;
                                const uh = ubase + h * 260;
                                const dec = un[uh];
                                const ks = un[uh + 1 ..][0..128];
                                const cs = un[uh + 129 ..][0..128];
                                for (0..128) |j| {
                                    const kj = ks[j];
                                    const row = st[h_off + j * 128 ..][0..128];
                                    for (0..128) |d| {
                                        row[d] = @mulAdd(f32, row[d], dec, kj * cs[d]);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            eng.gdn_pending_undo = 0;
            eng.gdn_pending = false;
        }
    }

    pub fn stepPair(eng: *VkQwen4Engine, tok0: u32, tok1: u32, force_accept: ?bool, want_logits: bool) !struct { id0: u32, id1: u32, accepted: bool } {
        eng.syncSpecToM2();
        if (eng.pos + 1 >= eng.MAX_CTX) return error.ContextOverflow;
        const dry_n0: u32 = if (want_logits) eng.prepareDrySlot(0, &.{tok0}) else 0;
        const need_slot1_dry = want_logits and (force_accept == null or force_accept.?);
        const dry_n1: u32 = if (need_slot1_dry) eng.prepareDrySlot(1, &.{ tok0, tok1 }) else 0;
        var emb0: [4096]u8 = undefined;
        var emb1: [4096]u8 = undefined;
        const raw0 = try eng.ec.lookupEmbCached(&eng.r, tok0, eng.D * 2, emb0[0 .. eng.D * 2]);
        const raw1 = try eng.ec.lookupEmbCached(&eng.r, tok1, eng.D * 2, emb1[0 .. eng.D * 2]);
        for (0..eng.S) |s_idx| {
            @memcpy(eng.b_h.ptr[s_idx * eng.D * 2 ..][0 .. eng.D * 2], raw0);
            @memcpy(eng.b_h.ptr[eng.W * 2 + s_idx * eng.D * 2 ..][0 .. eng.D * 2], raw1);
        }
        const st_on = stepTimingOn();
        const st_t0: u64 = if (st_on) nowNs() else 0;
        const st_loads0 = eng.ec.loads;
        const st_miss0 = eng.ec.misses;
        if (c.tf_vk_l0_begin(eng.vk) != 0) return error.VkBeginFailed;
        eng.recordFrontM2(eng.layers[0], 0);
        // Submit L=0 front asynchronously and overlap cached/8-thread-parallel Layer-1 PLE lookups with L=0 GPU execution!
        var saved_ple_tail = eng.ple_tail_toks;
        if (eng.mc.ple[1]) {
            if (c.tf_vk_l0_submit_async(eng.vk) != 0) return error.VkSubmitFailed;
            var ple_ids0: [16]usize = undefined;
            var ple_ids1: [16]usize = undefined;
            try eng.ple_policy.step(&eng.ple_tail_toks, tok0, &ple_ids0);
            saved_ple_tail = eng.ple_tail_toks;
            try eng.ple_policy.step(&eng.ple_tail_toks, tok1, &ple_ids1);
            const head_w = eng.mc.ple_dim / ple_ids0.len;
            const ple_dst0 = eng.b_ple_emb.asU16()[0..eng.mc.ple_dim];
            const ple_dst1 = eng.b_ple_emb.asU16()[eng.mc.ple_dim .. 2 * eng.mc.ple_dim];
            try eng.ec.lookupPlePairCached(&eng.r, &ple_ids0, &ple_ids1, ple_dst0, ple_dst1, head_w, eng.ple_info);
            if (c.tf_vk_l0_wait(eng.vk) != 0) return error.VkSubmitFailed;
        } else {
            if (c.tf_vk_l0_submit_wait(eng.vk) != 0) return error.VkSubmitFailed;
        }
        if (st_on) {
            step_timing.front_ns += nowNs() - st_t0;
            step_timing.submits += 1;
        }

        const picks_u32 = eng.b_picks.asU32();
        const picks1_u32 = picks_u32[PICKS_STRIDE_B / 4 ..];
        const pf_picks_u32 = eng.b_pf_picks.asU32();
        const pf_picks1_u32 = pf_picks_u32[PICKS_STRIDE_B / 4 ..];
        var saved_pf0: [16]u32 = undefined;
        var saved_pf1: [16]u32 = undefined;
        var L: usize = 0;
        while (L < eng.mc.layers) {
            const ls = eng.layers[L];
            var bg_still_running = false;
            if (eng.ec.bg_active) {
                bg_still_running = eng.ec.pollBgPrefetch();
            }
            const has_pf_cand = (eng.pf_max > 0 and L + 1 < eng.mc.layers);
            if (has_pf_cand) {
                @memcpy(saved_pf0[0..eng.TK], pf_picks_u32[0..eng.TK]);
                @memcpy(saved_pf1[0..eng.TK], pf_picks1_u32[0..eng.TK]);
            }
            const gp = st_on and gpuProfOn();
            const use_hit_overlap = eng.ts_on and eng.hit_overlap and !eng.hasHereticMoeCol();
            const fuse_wb = use_hit_overlap and ((L + 1 < eng.mc.layers and !eng.layers[L + 1].has_ple) or (L + 1 == eng.mc.layers and want_logits));
            var check_hit_n: usize = 0;
            var check_miss_n: usize = 0;
            var st_d1: u64 = 0;

            if (use_hit_overlap) {
                const st_d0: u64 = if (st_on) nowNs() else 0;
                var sp: ExpertCache.SplitPlan = undefined;
                var aux_submitted = false;
                if (bg_still_running) {
                    // Overlap GPU execution of already-resident hit experts + shared expert WITH waitBgPrefetch!
                    var bg_st = eng.ec.planUnionM2HitsOnly(L, picks_u32[0..eng.TK], picks1_u32[0..eng.TK]);
                    if (bg_st.n_rem == 0) {
                        // All layer-L experts are already hits: zero wait needed!
                        sp = .{ .n_hit = bg_st.n_hit, .n_miss = 0, .n_jobs = 0 };
                    } else if (bg_st.n_hit > 0) {
                        // Submit cmd_aux immediately so GPU runs hits + shared expert while waitBgPrefetch finishes!
                        if (c.tf_vk_l0_begin_aux(eng.vk) != 0) return error.VkBeginFailed;
                        eng.tsRecordUpSet(eng.s_ts_gu_hit, bg_st.n_hit, 2, true);
                        const pc_sg: PcShGua = .{ .n = eng.MI, .k = eng.D };
                        if (eng.q4_mode) {
                            c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_SHARED_GUA_Q4_M2, ls.s_sh_gua, &pc_sg, @sizeOf(PcShGua), (eng.MI + 7) / 8, 1, 1);
                        } else {
                            c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_SHARED_GUA, ls.s_sh_gua, &pc_sg, @sizeOf(PcShGua), (eng.MI + 7) / 8, 1, 1);
                            c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_SHARED_GUA, ls.s_sh_gua_t1, &pc_sg, @sizeOf(PcShGua), (eng.MI + 7) / 8, 1, 1);
                        }
                        c.tf_vk_l0_barrier(eng.vk);
                        eng.tsRecordDownSet(eng.s_ts_dn_hit, bg_st.n_hit, 2);
                        const pc_sd: PcQ8M2 = .{ .n = eng.D, .k = eng.MI, .out_off = 0, .act = 0, .streams = eng.S, .y_stride = eng.D };
                        c.tf_vk_l0_dispatch_nb(eng.vk, eng.p_gemv_m2, ls.s_sh_down, &pc_sd, @sizeOf(PcQ8M2), eng.gemvGrid(eng.D), 1, 1);
                        if (c.tf_vk_l0_submit_aux(eng.vk) != 0) return error.VkSubmitFailed;
                        aux_submitted = true;

                        eng.ec.waitBgPrefetch(&eng.r);
                        sp = eng.ec.planUnionM2FinishMisses(L, &bg_st);
                    } else {
                        eng.ec.waitBgPrefetch(&eng.r);
                        sp = eng.ec.planUnionM2Split(L, picks_u32[0..eng.TK], picks1_u32[0..eng.TK]);
                    }
                } else {
                    sp = eng.ec.planUnionM2Split(L, picks_u32[0..eng.TK], picks1_u32[0..eng.TK]);
                }
                check_hit_n = sp.n_hit;
                check_miss_n = sp.n_miss;

                if (sp.n_miss > 0 and sp.n_hit > 0) {
                    if (!aux_submitted) {
                        // Exact Hit-First Async Overlap: GPU runs hit experts + shared expert on cmd_aux
                        // WHILE CPU threads read the exact miss experts via O_DIRECT into disjoint VRAM slots!
                        if (c.tf_vk_l0_begin_aux(eng.vk) != 0) return error.VkBeginFailed;
                        eng.tsRecordUpSet(eng.s_ts_gu_hit, sp.n_hit, 2, true);
                        const pc_sg: PcShGua = .{ .n = eng.MI, .k = eng.D };
                        if (eng.q4_mode) {
                            c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_SHARED_GUA_Q4_M2, ls.s_sh_gua, &pc_sg, @sizeOf(PcShGua), (eng.MI + 7) / 8, 1, 1);
                        } else {
                            c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_SHARED_GUA, ls.s_sh_gua, &pc_sg, @sizeOf(PcShGua), (eng.MI + 7) / 8, 1, 1);
                            c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_SHARED_GUA, ls.s_sh_gua_t1, &pc_sg, @sizeOf(PcShGua), (eng.MI + 7) / 8, 1, 1);
                        }
                        c.tf_vk_l0_barrier(eng.vk);
                        eng.tsRecordDownSet(eng.s_ts_dn_hit, sp.n_hit, 2);
                        const pc_sd: PcQ8M2 = .{ .n = eng.D, .k = eng.MI, .out_off = 0, .act = 0, .streams = eng.S, .y_stride = eng.D };
                        c.tf_vk_l0_dispatch_nb(eng.vk, eng.p_gemv_m2, ls.s_sh_down, &pc_sd, @sizeOf(PcQ8M2), eng.gemvGrid(eng.D), 1, 1);
                        if (c.tf_vk_l0_submit_aux(eng.vk) != 0) return error.VkSubmitFailed;
                    }

                    if (sp.n_jobs > 0) try eng.ec.runJobs(&eng.r, sp.n_jobs);
                    st_d1 = if (st_on) nowNs() else 0;
                    if (st_on) step_timing.demand_ns += st_d1 - st_d0;

                    if (c.tf_vk_l0_begin(eng.vk) != 0) return error.VkBeginFailed;
                    if (gp) {
                        c.tf_vk_l0_ts_reset(eng.vk, 8);
                        c.tf_vk_l0_ts(eng.vk, 0);
                    }
                    eng.tsRecordUpSet(eng.s_ts_gu, sp.n_miss, 2, false);
                    c.tf_vk_l0_barrier(eng.vk);
                    if (gp) c.tf_vk_l0_ts(eng.vk, 1);
                    eng.tsRecordDownSet(eng.s_ts_dn, sp.n_miss, 2);
                    c.tf_vk_l0_barrier(eng.vk);
                    eng.dispatchMoeCombine(@intCast(L), 2, false);
                    if (!fuse_wb) {
                        const pc_wb: PcWbM2 = .{ .hidden = eng.D, .streams = eng.S, .round_hf = 1, .inj_stride = INJ_STRIDE_B / 2 };
                        c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_WRITEBACK_M2, eng.s_wb_m2, &pc_wb, @sizeOf(PcWbM2), eng.D / 128, eng.S, 2);
                    }
                    if (gp) c.tf_vk_l0_ts(eng.vk, 2);
                } else {
                    if (sp.n_miss > 0) try eng.ec.runJobs(&eng.r, sp.n_jobs);
                    st_d1 = if (st_on) nowNs() else 0;
                    if (st_on) step_timing.demand_ns += st_d1 - st_d0;

                    if (c.tf_vk_l0_begin(eng.vk) != 0) return error.VkBeginFailed;
                    if (gp) {
                        c.tf_vk_l0_ts_reset(eng.vk, 8);
                        c.tf_vk_l0_ts(eng.vk, 0);
                    }
                    const use_set_gu = if (sp.n_hit > 0) eng.s_ts_gu_hit else eng.s_ts_gu;
                    const use_set_dn = if (sp.n_hit > 0) eng.s_ts_dn_hit else eng.s_ts_dn;
                    const use_n = if (sp.n_hit > 0) sp.n_hit else sp.n_miss;
                    eng.tsRecordUpSet(use_set_gu, use_n, 2, true);
                    const pc_sg: PcShGua = .{ .n = eng.MI, .k = eng.D };
                    if (eng.q4_mode) {
                        c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_SHARED_GUA_Q4_M2, ls.s_sh_gua, &pc_sg, @sizeOf(PcShGua), (eng.MI + 7) / 8, 1, 1);
                    } else {
                        c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_SHARED_GUA, ls.s_sh_gua, &pc_sg, @sizeOf(PcShGua), (eng.MI + 7) / 8, 1, 1);
                        c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_SHARED_GUA, ls.s_sh_gua_t1, &pc_sg, @sizeOf(PcShGua), (eng.MI + 7) / 8, 1, 1);
                    }
                    c.tf_vk_l0_barrier(eng.vk);
                    if (gp) c.tf_vk_l0_ts(eng.vk, 1);
                    eng.tsRecordDownSet(use_set_dn, use_n, 2);
                    const pc_sd: PcQ8M2 = .{ .n = eng.D, .k = eng.MI, .out_off = 0, .act = 0, .streams = eng.S, .y_stride = eng.D };
                    c.tf_vk_l0_dispatch_nb(eng.vk, eng.p_gemv_m2, ls.s_sh_down, &pc_sd, @sizeOf(PcQ8M2), eng.gemvGrid(eng.D), 1, 1);
                    c.tf_vk_l0_barrier(eng.vk);
                    eng.dispatchMoeCombine(@intCast(L), 2, false);
                    if (!fuse_wb) {
                        const pc_wb: PcWbM2 = .{ .hidden = eng.D, .streams = eng.S, .round_hf = 1, .inj_stride = INJ_STRIDE_B / 2 };
                        c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_WRITEBACK_M2, eng.s_wb_m2, &pc_wb, @sizeOf(PcWbM2), eng.D / 128, eng.S, 2);
                    }
                    if (gp) c.tf_vk_l0_ts(eng.vk, 2);
                }
            } else {
                if (bg_still_running) eng.ec.waitBgPrefetch(&eng.r);
                const st_d0: u64 = if (st_on) nowNs() else 0;
                const n_uniq = try eng.ec.demandUnionM2(&eng.r, L, picks_u32[0..eng.TK], picks1_u32[0..eng.TK]);
                check_miss_n = n_uniq;
                st_d1 = if (st_on) nowNs() else 0;
                if (st_on) step_timing.demand_ns += st_d1 - st_d0;

                if (c.tf_vk_l0_begin(eng.vk) != 0) return error.VkBeginFailed;
                if (gp) {
                    c.tf_vk_l0_ts_reset(eng.vk, 8);
                    c.tf_vk_l0_ts(eng.vk, 0);
                }
                eng.recordMoeM2(ls, n_uniq);
                if (gp) c.tf_vk_l0_ts(eng.vk, 2);
            }

            const pf_plan = if (has_pf_cand and !eng.ec.bg_active)
                eng.ec.planPrefetchNextM2(L + 1, saved_pf0[0..eng.TK], saved_pf1[0..eng.TK], eng.pf_max, eng.pf_guard, eng.pf_shared_only)
            else
                ExpertCache.PrefetchPlan{};
            const do_pf_l = (pf_plan.n_enq > 0);
            var n_chained: u32 = 0;
            if (L + 1 < eng.mc.layers) {
                eng.gp_front_armed = gp;
                eng.recordFrontM2(eng.layers[L + 1], if (fuse_wb) 1 else 0);
                eng.gp_front_armed = false;

                // Adaptive Zero-Miss Multi-Layer GPU Chaining (vkCmdDispatchIndirect):
                // - Only cap chain depth when pf_plan actually enqueues prefetches (after pf_guard filtering!).
                // - High-confidence shared miss -> chain 1 layer; low-confidence single-token -> chain 2;
                //   zero prefetches -> full chain_layers_max (6) layers!
                const can_chain_pf = (!do_pf_l) or (eng.async_pf and eng.ec.n_bg > 0);
                const max_chain_here: u32 = if (!do_pf_l)
                    eng.chain_layers_max
                else if (pf_plan.has_shared)
                    @min(eng.chain_layers_max, @as(u32, 1))
                else
                    @min(eng.chain_layers_max, @as(u32, 2));
                if (use_hit_overlap and eng.q4_mode and can_chain_pf and !gp and eng.ts_check_left == 0 and max_chain_here > 0 and eng.s_chain_plan >= 0 and eng.s_route_topk_m2 >= 0) {
                    while (n_chained < max_chain_here) {
                        const Lc = L + 1 + n_chained;
                        if (Lc < 2 or Lc >= eng.mc.layers) break;
                        if (eng.hasHereticMoeColForLayer(Lc)) break;
                        if (Lc + 1 == eng.mc.layers) {
                            if (want_logits and dry_n0 == 0 and dry_n1 == 0 and !eng.layers[Lc].has_ple) {
                                eng.recordChainFinalM2(n_chained);
                                n_chained += 1;
                            }
                            break;
                        }
                        if (eng.layers[Lc].has_ple or eng.layers[Lc + 1].has_ple) break;
                        if (eng.hasHereticAttnColForLayer(Lc + 1)) break;
                        const lsn = eng.layers[Lc + 1];
                        if (lsn.is_linear and lsn.s_gdn_proj < 0) break;
                        if (!lsn.is_linear and (lsn.s_qsa_qkv < 0 or lsn.s_qsa_prep_m2 < 0 or lsn.s_qsa_attn_m2 < 0)) break;
                        eng.recordChainLayerM2(Lc, n_chained);
                        n_chained += 1;
                    }
                }
            } else if (want_logits) {
                const pc_fn: PcWbNormM2 = .{ .hidden = eng.D, .streams = eng.S, .do_wb = if (fuse_wb) 1 else 0, .round_hf = 1, .eps = eng.mc.eps, .inj_stride = INJ_STRIDE_B / 2 };
                c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_HC_WB_NORM_M2, eng.s_final_norm, &pc_fn, @sizeOf(PcWbNormM2), eng.S, 2, 1);
                const pc_fd: PcQ8M2 = .{ .n = eng.LR, .k = eng.W, .out_off = 0, .act = 1, .streams = eng.S, .y_stride = eng.LR };
                c.tf_vk_l0_dispatch(eng.vk, eng.p_gemv_sn_m2, eng.s_final_down, &pc_fd, @sizeOf(PcQ8M2), eng.snM2Grid(eng.LR), 1, 1);
                const pc_fu: PcUpMix = .{ .hidden = eng.D, .streams = eng.S, .k = eng.LR };
                if (eng.q4_mode) {
                    c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_HC_UP_MIX_Q4_M2, eng.s_final_up, &pc_fu, @sizeOf(PcUpMix), (eng.D + 3) / 4, 1, 1);
                } else {
                    c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_HC_UP_MIX, eng.s_final_up, &pc_fu, @sizeOf(PcUpMix), (eng.D + 3) / 4, 1, 1);
                    c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_HC_UP_MIX, eng.s_final_up_t1, &pc_fu, @sizeOf(PcUpMix), (eng.D + 3) / 4, 1, 1);
                    c.tf_vk_l0_barrier(eng.vk);
                }
                const pc_lm: PcQ8M2 = .{ .n = eng.VOCAB, .k = eng.D, .out_off = 0, .act = 0, .streams = eng.S, .y_stride = eng.VOCAB };
                c.tf_vk_l0_dispatch(eng.vk, eng.p_lm_m2, eng.s_lm_head, &pc_lm, @sizeOf(PcQ8M2), eng.lmGrid(eng.VOCAB), 1, 1);
                if (dry_n0 > 0 or dry_n1 > 0) {
                    if (dry_n0 > 0) {
                        const pc_d0: PcDry = .{ .count = dry_n0, .vocab = eng.VOCAB };
                        c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_DRY_PENALTY, eng.s_dry_p0, &pc_d0, @sizeOf(PcDry), (dry_n0 + 63) / 64, 1, 1);
                    }
                    if (dry_n1 > 0 and eng.s_dry_p1 >= 0) {
                        const pc_d1: PcDry = .{ .count = dry_n1, .vocab = eng.VOCAB };
                        c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_DRY_PENALTY, eng.s_dry_p1, &pc_d1, @sizeOf(PcDry), (dry_n1 + 63) / 64, 1, 1);
                    }
                    c.tf_vk_l0_barrier(eng.vk);
                }
                const pc_am: PcArgmax = .{ .vocab = eng.VOCAB };
                c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_ARGMAX_P1, eng.s_argmax_p1, &pc_am, @sizeOf(PcArgmax), 256, 1, 1);
                c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_ARGMAX_P1, eng.s_argmax_p1_t1, &pc_am, @sizeOf(PcArgmax), 256, 1, 1);
                c.tf_vk_l0_barrier(eng.vk);
                c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_ARGMAX_P2, eng.s_argmax_p2, &pc_am, 0, 1, 1, 1);
                c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_ARGMAX_P2, eng.s_argmax_p2_t1, &pc_am, 0, 1, 1, 1);
            }
            if (gp) c.tf_vk_l0_ts(eng.vk, 3);
            const st_s0: u64 = if (st_on) nowNs() else 0;
            if (st_on) step_timing.record_ns += st_s0 - st_d1;
            if (do_pf_l and eng.async_pf and eng.ec.n_bg > 0) {
                // Start background prefetch BEFORE submit_async so K2S[old_key]=-1 is visible to ts_chain_plan_m2!
                const st_p0: u64 = if (st_on) nowNs() else 0;
                eng.ec.launchPrefetchPlan(&eng.r, L + 1, &pf_plan, true);
                if (st_on) step_timing.prefetch_ns += nowNs() - st_p0;
                if (c.tf_vk_l0_submit_wait(eng.vk) != 0) return error.VkSubmitFailed;
            } else if (do_pf_l) {
                if (c.tf_vk_l0_submit_async(eng.vk) != 0) return error.VkSubmitFailed;
                const st_p0: u64 = if (st_on) nowNs() else 0;
                eng.ec.launchPrefetchPlan(&eng.r, L + 1, &pf_plan, false);
                if (st_on) step_timing.prefetch_ns += nowNs() - st_p0;
                if (c.tf_vk_l0_wait(eng.vk) != 0) return error.VkSubmitFailed;
            } else {
                if (c.tf_vk_l0_submit_wait(eng.vk) != 0) return error.VkSubmitFailed;
            }
            if (st_on) {
                step_timing.gpu_ns += nowNs() - st_s0;
                step_timing.submits += 1;
            }
            if (gp) {
                var tms: [8]f64 = undefined;
                const nq: u32 = if (L + 1 < eng.mc.layers) 7 else 4;
                if (c.tf_vk_l0_ts_read(eng.vk, nq, &tms) == 0) {
                    step_timing.gp_up += tms[1];
                    step_timing.gp_moe += tms[2];
                    step_timing.gp_front += tms[3] - tms[2];
                    if (nq == 7) {
                        step_timing.gp_pre += tms[4] - tms[2];
                        step_timing.gp_attn += tms[5] - tms[4];
                        step_timing.gp_mlpmix += tms[6] - tms[5];
                        step_timing.gp_router += tms[3] - tms[6];
                    }
                    if (L == 0) step_timing.gp_steps += 1;
                }
            }
            if (eng.ts_check_left > 0 and (L == 0 or L == 20 or L == 39)) {
                if (check_hit_n > 0) eng.tsCheckLayer(L, eng.ec.b_union_hit.asU32(), check_hit_n);
                if (check_miss_n > 0) eng.tsCheckLayer(L, eng.ec.b_union.asU32(), check_miss_n);
            }
            var advance: usize = 1;
            if (n_chained > 0) {
                const ind = eng.b_ind_chain.asU32();
                for (0..n_chained) |ci| {
                    const ok_u = ind[ci * 128 + 76];
                    if (ok_u == 0) break;
                    const Lc = L + 1 + ci;
                    eng.ec.ageHeat(Lc);
                    for (0..ok_u) |ui| {
                        const packed_e = ind[ci * 128 + 80 + ui];
                        const eid = packed_e & 0xffff;
                        const cnt = packed_e >> 16;
                        const key = Lc * 256 + eid;
                        const pslot = eng.ec.key_to_slot[key];
                        if (pslot >= 0) eng.ec.touchLru(pslot);
                        if (eng.ec.evict_lfu) eng.ec.heat[key] +|= cnt << 16;
                        eng.ec.heat_total[key] +|= cnt;
                        eng.ec.hits += 1;
                    }
                    advance += 1;
                }
            }
            L += advance;
        }
        if (eng.ec.bg_active) eng.ec.waitBgPrefetch(&eng.r);

        const am_out0 = eng.b_am_out.asU32();
        const am_out1 = am_out0[256 / 4 ..];
        var id0: u32 = 0;
        var id1: u32 = 0;
        if (want_logits) {
            if (am_out0[1] != 0 or am_out1[1] != 0) return error.NonfiniteLogit;
            id0 = am_out0[0];
            id1 = am_out1[0];
        }

        if (eng.pos < eng.stepped_ids.len) {
            eng.stepped_ids[eng.pos] = tok0;
            eng.stepped_len = eng.pos + 1;
        }
        eng.pos += 1;

        const is_accept = if (force_accept) |fa| fa else (tok1 == id0);
        if (is_accept) {
            eng.cur_bank ^= 1;
            eng.conv_bank = eng.cur_bank;
            eng.gdn_pending = false;
            eng.gdn_pending_undo = 0;
            if (eng.pos < eng.stepped_ids.len) {
                eng.stepped_ids[eng.pos] = tok1;
                eng.stepped_len = eng.pos + 1;
            }
            eng.pos += 1;
            if (force_accept == null) {
                eng.mtp_accepted += 1;
                if (eng.mtp_hi_misses > 0) eng.mtp_hi_misses -= 1;
            }
        } else {
            eng.conv_bank = eng.cur_bank;
            eng.gdn_pending = true;
            eng.gdn_pending_undo = 1;
            eng.ple_tail_toks = saved_ple_tail;
            if (force_accept == null) {
                eng.mtp_rejected += 1;
                if (eng.mtp_vocab_cfg > 0 and id0 >= eng.mtp_vocab_cfg) {
                    eng.mtp_hi_misses +|= 2;
                } else if (eng.mtp_hi_misses > 0) {
                    eng.mtp_hi_misses -= 1;
                }
            }
        }
        if (eng.ts_check_left > 0) eng.ts_check_left -= 1;
        if (st_on) {
            step_timing.total_ns += nowNs() - st_t0;
            step_timing.loads += eng.ec.loads - st_loads0;
            step_timing.misses += eng.ec.misses - st_miss0;
            step_timing.steps += 1;
            if (step_timing.steps % 32 == 0) step_timing.report();
        }
        return .{ .id0 = id0, .id1 = id1, .accepted = is_accept };
    }

    fn recordFrontSpec(eng: *VkQwen4Engine, ls: LayerSets, n_tok: u32) void {
        const vk = eng.vk;
        const gp = eng.gp_front_armed;

        if (ls.has_ple) {
            const pc_pk: PcQ4SnMb = .{ .n = eng.W, .k = @intCast(eng.mc.ple_dim), .out_off = 0, .act = 0, .streams = eng.S, .y_stride = eng.W + eng.D, .n_tok = n_tok };
            c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_Q4_GEMV_SN_MB, ls.s_ple_key, &pc_pk, @sizeOf(PcQ4SnMb), (eng.W + 3) / 4, 1, 1);
            const pc_pv: PcQ4SnMb = .{ .n = eng.D, .k = @intCast(eng.mc.ple_dim), .out_off = eng.W, .act = 0, .streams = eng.S, .y_stride = eng.W + eng.D, .n_tok = n_tok };
            c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_Q4_GEMV_SN_MB, ls.s_ple_val, &pc_pv, @sizeOf(PcQ4SnMb), (eng.D + 3) / 4, 1, 1);
            c.tf_vk_l0_barrier(vk);
            const pc_pg: PcPleGate = .{ .hidden = eng.D, .streams = eng.S, .eps = eng.mc.eps };
            const pg_sets = [4]i32{ ls.s_ple_gate, ls.s_ple_gate_t1, ls.s_ple_gate_t2, ls.s_ple_gate_t3 };
            for (0..n_tok) |t| {
                c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_PLE_GATE, pg_sets[t], &pc_pg, @sizeOf(PcPleGate), eng.S, 1, 1);
            }
            c.tf_vk_l0_barrier(vk);
            const pc_pc: PcPleConvSpec = .{ .wide = eng.W, .taps = @intCast(eng.mc.ple_conv), .dil = @intCast(eng.mc.ngram), .conv_bank = eng.conv_bank, .n_tok = n_tok };
            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_PLE_CONV_SPEC, ls.s_ple_conv, &pc_pc, @sizeOf(PcPleConvSpec), (eng.W + 255) / 256, 1, 1);
        }

        const pc_an: PcWbNormM2 = .{ .hidden = eng.D, .streams = eng.S, .do_wb = 0, .round_hf = 1, .eps = eng.mc.eps, .inj_stride = INJ_STRIDE_B / 2 };
        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_HC_WB_NORM_M2, ls.s_attn_norm, &pc_an, @sizeOf(PcWbNormM2), eng.S, n_tok, 1);
        const pc_ad: PcQ4SnMb = .{ .n = eng.LR, .k = eng.W, .out_off = 0, .act = 1, .streams = eng.S, .y_stride = eng.LR, .n_tok = n_tok };
        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_Q4_GEMV_SN_MB, ls.s_attn_down, &pc_ad, @sizeOf(PcQ4SnMb), (eng.LR + 3) / 4, 1, 1);
        const pc_ai: PcBf16Mb = .{ .n = eng.S, .k = eng.W, .act = 2, .streams = eng.S, .y_stride = INJ_STRIDE_B / 2, .n_tok = n_tok };
        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_BF16_GEMV_MB, ls.s_attn_inj, &pc_ai, @sizeOf(PcBf16Mb), eng.S, 1, 1);
        c.tf_vk_l0_barrier(vk);
        const pc_au: PcUpMixMb = .{ .hidden = eng.D, .streams = eng.S, .k = eng.LR, .n_tok = n_tok };
        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_HC_UP_MIX_Q4_MB, ls.s_attn_up, &pc_au, @sizeOf(PcUpMixMb), (eng.D + 3) / 4, 1, 1);
        if (gp) c.tf_vk_l0_ts(vk, 4);

        if (ls.is_linear) {
            if (n_tok == 2 and ls.s_gdn_proj >= 0) {
                const n_proj = eng.CH + eng.VW + 2 * eng.VH;
                const pc_proj: PcQ8M2 = .{ .n = n_proj, .k = eng.D, .out_off = 0, .act = 0, .streams = eng.S, .y_stride = eng.PW_STRIDE };
                c.tf_vk_l0_dispatch(vk, eng.p_gemv_m2, ls.s_gdn_proj, &pc_proj, @sizeOf(PcQ8M2), eng.gemvGrid(n_proj), 1, 1);
            } else if (ls.s_gdn_proj >= 0) {
                const n_proj = eng.CH + eng.VW + 2 * eng.VH;
                const pc_proj: PcQ4SnMb = .{ .n = n_proj, .k = eng.D, .out_off = 0, .act = 0, .streams = eng.S, .y_stride = eng.PW_STRIDE, .n_tok = n_tok };
                c.tf_vk_l0_dispatch(vk, c.VK_PIPE_Q4_GEMV_SN_MB, ls.s_gdn_proj, &pc_proj, @sizeOf(PcQ4SnMb), (n_proj + 3) / 4, 1, 1);
            } else {
                const pc_qkv: PcQ4SnMb = .{ .n = eng.CH, .k = eng.D, .out_off = 0, .act = 0, .streams = eng.S, .y_stride = eng.PW_STRIDE, .n_tok = n_tok };
                c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_Q4_GEMV_SN_MB, ls.s_qkv, &pc_qkv, @sizeOf(PcQ4SnMb), (eng.CH + 3) / 4, 1, 1);
                const pc_z: PcQ4SnMb = .{ .n = eng.VW, .k = eng.D, .out_off = eng.CH, .act = 0, .streams = eng.S, .y_stride = eng.PW_STRIDE, .n_tok = n_tok };
                c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_Q4_GEMV_SN_MB, ls.s_z, &pc_z, @sizeOf(PcQ4SnMb), (eng.VW + 3) / 4, 1, 1);
                const pc_b: PcQ4SnMb = .{ .n = eng.VH, .k = eng.D, .out_off = eng.CH + eng.VW, .act = 0, .streams = eng.S, .y_stride = eng.PW_STRIDE, .n_tok = n_tok };
                c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_Q4_GEMV_SN_MB, ls.s_b, &pc_b, @sizeOf(PcQ4SnMb), (eng.VH + 3) / 4, 1, 1);
                const pc_a: PcQ4SnMb = .{ .n = eng.VH, .k = eng.D, .out_off = eng.CH + eng.VW + eng.VH, .act = 0, .streams = eng.S, .y_stride = eng.PW_STRIDE, .n_tok = n_tok };
                c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_Q4_GEMV_SN_MB, ls.s_a, &pc_a, @sizeOf(PcQ4SnMb), (eng.VH + 3) / 4, 1, 1);
                c.tf_vk_l0_barrier(vk);
            }
            const pc_gf: PcGdnFrontSpec = .{
                .keys = @intCast(eng.mc.key_heads),
                .values = eng.VH,
                .conv_bf16 = @intFromBool(eng.conv_bf16),
                .conv_bank = eng.conv_bank,
                .x_stride = eng.PW_STRIDE,
                .n_tok = n_tok,
            };
            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_GDN_FRONT_SPEC, ls.s_gdn_front, &pc_gf, @sizeOf(PcGdnFrontSpec), eng.CH / 128, 1, 1);
            const pc_gr: PcGdnRecurSpec = .{
                .keys = @intCast(eng.mc.key_heads),
                .values = eng.VH,
                .gate_sig = @intFromBool(eng.mc.gate == .sigmoid),
                .norm_mid = @intFromBool(eng.norm_mid_bf16),
                .eps = eng.mc.eps,
                .cur_bank = eng.cur_bank,
                .x_stride = eng.PW_STRIDE,
                .pending_undo = eng.gdn_pending_undo,
                .n_tok = n_tok,
            };
            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_GDN_RECUR_SPEC, ls.s_gdn_recur, &pc_gr, @sizeOf(PcGdnRecurSpec), eng.VH, 1, 1);
            eng.dispatchHereticAttnCol(ls, n_tok);
            if (n_tok == 2) {
                const pc_wo2: PcQ8M2 = .{ .n = eng.D, .k = eng.VW, .out_off = 0, .act = 0, .streams = eng.S, .y_stride = eng.D };
                c.tf_vk_l0_dispatch(vk, eng.p_gemv_sn_m2, ls.s_wout, &pc_wo2, @sizeOf(PcQ8M2), eng.snM2Grid(eng.D), 1, 1);
            } else {
                const pc_wo: PcQ4SnMb = .{ .n = eng.D, .k = eng.VW, .out_off = 0, .act = 0, .streams = eng.S, .y_stride = eng.D, .n_tok = n_tok };
                c.tf_vk_l0_dispatch(vk, c.VK_PIPE_Q4_GEMV_SN_MB, ls.s_wout, &pc_wo, @sizeOf(PcQ4SnMb), (eng.D + 3) / 4, 1, 1);
            }
            eng.dispatchHereticAttnProj(ls, n_tok, 0, false);
        } else {
            if (n_tok == 2 and ls.s_qsa_qkv >= 0) {
                const pc_qkv2: PcQ8M2 = .{ .n = eng.QSA_PW, .k = eng.D, .out_off = 0, .act = 0, .streams = eng.S, .y_stride = eng.QSA_PW };
                c.tf_vk_l0_dispatch(vk, eng.p_gemv_m2, ls.s_qsa_qkv, &pc_qkv2, @sizeOf(PcQ8M2), eng.gemvGrid(eng.QSA_PW), 1, 1);
            } else if (ls.s_qsa_qkv >= 0) {
                const pc_qkv: PcQ4SnMb = .{ .n = eng.QSA_PW, .k = eng.D, .out_off = 0, .act = 0, .streams = eng.S, .y_stride = eng.QSA_PW, .n_tok = n_tok };
                c.tf_vk_l0_dispatch(vk, c.VK_PIPE_Q4_GEMV_SN_MB, ls.s_qsa_qkv, &pc_qkv, @sizeOf(PcQ4SnMb), (eng.QSA_PW + 3) / 4, 1, 1);
            } else {
                const pc_q: PcQ4SnMb = .{ .n = eng.NQ * 2 * eng.HD, .k = eng.D, .out_off = 0, .act = 0, .streams = eng.S, .y_stride = eng.QSA_PW, .n_tok = n_tok };
                c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_Q4_GEMV_SN_MB, ls.s_q, &pc_q, @sizeOf(PcQ4SnMb), (eng.NQ * 2 * eng.HD + 3) / 4, 1, 1);
                const pc_k: PcQ4SnMb = .{ .n = eng.NKV * eng.HD, .k = eng.D, .out_off = eng.NQ * 2 * eng.HD, .act = 0, .streams = eng.S, .y_stride = eng.QSA_PW, .n_tok = n_tok };
                c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_Q4_GEMV_SN_MB, ls.s_k, &pc_k, @sizeOf(PcQ4SnMb), (eng.NKV * eng.HD + 3) / 4, 1, 1);
                const pc_v: PcQ4SnMb = .{ .n = eng.NKV * eng.HD, .k = eng.D, .out_off = eng.NQ * 2 * eng.HD + eng.NKV * eng.HD, .act = 0, .streams = eng.S, .y_stride = eng.QSA_PW, .n_tok = n_tok };
                c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_Q4_GEMV_SN_MB, ls.s_v, &pc_v, @sizeOf(PcQ4SnMb), (eng.NKV * eng.HD + 3) / 4, 1, 1);
                c.tf_vk_l0_barrier(vk);
            }
            const sc = 1.0 / @sqrt(@as(f32, @floatFromInt(eng.HD)));
            const pc_qp: PcQsaPrepMb = .{ .nq = eng.NQ, .nkv = eng.NKV, .hd = eng.HD, .rd = eng.RD, .pos0 = eng.pos, .n_tok = n_tok, .qsa_pw = eng.QSA_PW, .eps = eng.mc.eps, .log2base = eng.log2_theta, .tok_off = 0 };
            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_QSA_PREP_MB, ls.s_qsa_prep_m2, &pc_qp, @sizeOf(PcQsaPrepMb), eng.NQ + eng.NKV, n_tok, 1);
            const pc_qa: PcQsaAttnMb = .{ .nq = eng.NQ, .nkv = eng.NKV, .hd = eng.HD, .pos0 = eng.pos, .n_tok = n_tok, .qsa_pw = eng.QSA_PW, .scale = sc, .tok_off = 0 };
            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_QSA_ATTN_MB, ls.s_qsa_attn_m2, &pc_qa, @sizeOf(PcQsaAttnMb), eng.NQ, 1, 1);
            eng.dispatchHereticAttnCol(ls, n_tok);
            if (n_tok == 2) {
                const pc_wo2: PcQ8M2 = .{ .n = eng.D, .k = eng.NQ * eng.HD, .out_off = 0, .act = 0, .streams = eng.S, .y_stride = eng.D };
                c.tf_vk_l0_dispatch(vk, eng.p_gemv_sn_m2, ls.s_wout, &pc_wo2, @sizeOf(PcQ8M2), eng.snM2Grid(eng.D), 1, 1);
            } else {
                const pc_wo: PcQ4SnMb = .{ .n = eng.D, .k = eng.NQ * eng.HD, .out_off = 0, .act = 0, .streams = eng.S, .y_stride = eng.D, .n_tok = n_tok };
                c.tf_vk_l0_dispatch(vk, c.VK_PIPE_Q4_GEMV_SN_MB, ls.s_wout, &pc_wo, @sizeOf(PcQ4SnMb), (eng.D + 3) / 4, 1, 1);
            }
            eng.dispatchHereticAttnProj(ls, n_tok, 0, false);
        }

        if (gp) c.tf_vk_l0_ts(vk, 5);
        const pc_mn: PcWbNormM2 = .{ .hidden = eng.D, .streams = eng.S, .do_wb = 1, .round_hf = 1, .eps = eng.mc.eps, .inj_stride = INJ_STRIDE_B / 2 };
        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_HC_WB_NORM_M2, ls.s_mlp_wbnorm, &pc_mn, @sizeOf(PcWbNormM2), eng.S, n_tok, 1);
        const pc_md: PcQ4SnMb = .{ .n = eng.LR, .k = eng.W, .out_off = 0, .act = 1, .streams = eng.S, .y_stride = eng.LR, .n_tok = n_tok };
        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_Q4_GEMV_SN_MB, ls.s_mlp_down, &pc_md, @sizeOf(PcQ4SnMb), (eng.LR + 3) / 4, 1, 1);
        const pc_mi: PcBf16Mb = .{ .n = eng.S, .k = eng.W, .act = 2, .streams = eng.S, .y_stride = INJ_STRIDE_B / 2, .n_tok = n_tok };
        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_BF16_GEMV_MB, ls.s_mlp_inj, &pc_mi, @sizeOf(PcBf16Mb), eng.S, 1, 1);
        c.tf_vk_l0_barrier(vk);
        const pc_mu: PcUpMixMb = .{ .hidden = eng.D, .streams = eng.S, .k = eng.LR, .n_tok = n_tok };
        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_HC_UP_MIX_Q4_MB, ls.s_mlp_up, &pc_mu, @sizeOf(PcUpMixMb), (eng.D + 3) / 4, 1, 1);
        if (gp) c.tf_vk_l0_ts(vk, 6);

        const pc_rl: PcRouterLogitsMb = .{ .k = eng.D, .experts = eng.NE, .out_stride = RLOG_STRIDE_B / 4, .n_tok = n_tok };
        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_ROUTER_LOGITS_MB, ls.s_router_logits, &pc_rl, @sizeOf(PcRouterLogitsMb), (eng.NE + 2) / 2, 1, 1);
        const pc_tk: PcRouteTopkMb = .{ .experts = eng.NE, .topk = eng.TK, .log_stride = RLOG_STRIDE_B / 4, .pick_stride = PICKS_STRIDE_B / 4, .n_tok = n_tok, .norm_k = eng.TOPK_NORM_K };
        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_ROUTE_TOPK_MB, eng.s_route_topk_m2, &pc_tk, @sizeOf(PcRouteTopkMb), n_tok, 1, 1);
    }

    pub const SpecResult = struct {
        ids: [4]u32,
        accepted: u32, // 1..n_tok (number of confirmed tokens advanced: 1 = only toks[0], k = toks[0..k-1])
    };

    /// Multi-token (M = 2..4) speculative verification step for twinplane ternary + Q4 dense model!
    /// Reads all dense weights (~1.48 GB), GDN state, shared experts, and lm_head ONCE for M tokens,
    /// batches shared ternary experts via moe_ptq_*_mb with Hit-First Async Overlap, and uses 5-bank conv
    /// + 3-step lazy GDN undo for exact partial-accept rollback (accepted in 1..n_tok).
    pub fn stepSpecM(eng: *VkQwen4Engine, toks: [4]u32, n_tok: u32, max_accept: u32, eos0: u32, eos1: u32) !SpecResult {
        std.debug.assert(n_tok >= 2 and n_tok <= 4);
        if (eng.pos + n_tok >= eng.MAX_CTX) return error.ContextOverflow;
        if (!eng.ts_on or !eng.q4_mode or !eng.q4_lm) return error.SpecMUnsupported;

        var dry_n: [4]u32 = .{ 0, 0, 0, 0 };
        for (0..n_tok) |t| {
            dry_n[t] = eng.prepareDrySlot(t, toks[0 .. t + 1]);
        }

        var emb: [4096]u8 = undefined;
        for (0..n_tok) |t| {
            const raw = try tensor_bytes.slice(&eng.r, "model.language_model.embed_tokens.weight", @as(usize, toks[t]) * eng.D * 2, eng.D * 2, emb[0 .. eng.D * 2]);
            const t_off = t * eng.W * 2;
            for (0..eng.S) |s_idx| {
                @memcpy(eng.b_h.ptr[t_off + s_idx * eng.D * 2 ..][0 .. eng.D * 2], raw);
            }
        }
        var saved_ple_tails: [4][2]u32 = .{ eng.ple_tail_toks, eng.ple_tail_toks, eng.ple_tail_toks, eng.ple_tail_toks };
        if (eng.mc.ple[1]) {
            const head_w = eng.mc.ple_dim / 16;
            const ple_all = eng.b_ple_emb.asU16();
            for (0..n_tok) |t| {
                var ple_ids: [16]usize = undefined;
                try eng.ple_policy.step(&eng.ple_tail_toks, toks[t], &ple_ids);
                saved_ple_tails[t] = eng.ple_tail_toks;
                const ple_dst = ple_all[t * eng.mc.ple_dim ..][0..eng.mc.ple_dim];
                for (ple_ids, 0..) |pid, j| {
                    try lookupPleRow(&eng.r, "model.language_model.layers.1.ple.ple_embedding.ngram_embedding", pid, ple_dst[j * head_w ..][0..head_w], eng.ple_info);
                }
            }
        }

        const st_on = stepTimingOn();
        const gp = st_on and gpuProfOn();
        const st_t0: u64 = if (st_on) nowNs() else 0;
        const st_loads0 = eng.ec.loads;
        const st_miss0 = eng.ec.misses;

        if (c.tf_vk_l0_begin(eng.vk) != 0) return error.VkBeginFailed;
        eng.recordFrontSpec(eng.layers[0], n_tok);
        if (c.tf_vk_l0_submit_wait(eng.vk) != 0) return error.VkSubmitFailed;
        if (st_on) {
            step_timing.front_ns += nowNs() - st_t0;
            step_timing.submits += 1;
        }

        const picks_all = eng.b_picks.asU32();
        const pick_stride_u32: usize = PICKS_STRIDE_B / 4;
        const pc_ri: PcTsRot = .{ .len = eng.D, .n = eng.ts_rot_in, .inv_sqrt_n = 1.0 / @sqrt(@as(f32, @floatFromInt(eng.ts_rot_in))) };
        const pc_rm: PcTsRot = .{ .len = eng.MI, .n = eng.ts_rot_mid, .inv_sqrt_n = 1.0 / @sqrt(@as(f32, @floatFromInt(eng.ts_rot_mid))) };
        const pc_sg: PcShGuaMb = .{ .n = eng.MI, .k = eng.D, .n_tok = n_tok };
        const pc_sd: PcQ4SnMb = .{ .n = eng.D, .k = eng.MI, .out_off = 0, .act = 0, .streams = eng.S, .y_stride = eng.D, .n_tok = n_tok };
        const pc_wb: PcWbM2 = .{ .hidden = eng.D, .streams = eng.S, .round_hf = 1, .inj_stride = INJ_STRIDE_B / 2 };

        for (0..eng.mc.layers) |L| {
            const ls = eng.layers[L];
            const st_d0: u64 = if (st_on) nowNs() else 0;
            const sp = eng.ec.planUnionMbSplit(L, picks_all, n_tok, eng.TK, pick_stride_u32, eng.b_spec_tiles_hit, eng.b_spec_pairs_hit, eng.b_spec_tiles_miss, eng.b_spec_pairs_miss);
            var st_d1: u64 = 0;

            if (eng.hit_overlap and !eng.hasHereticMoeCol() and sp.n_hit > 0 and sp.n_miss > 0) {
                if (c.tf_vk_l0_begin_aux(eng.vk) != 0) return error.VkBeginFailed;
                c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_TS_ROT_BF16, eng.s_ts_rot_in, &pc_ri, @sizeOf(PcTsRot), eng.D / eng.ts_rot_in, n_tok, 1);
                const pc_gu_h: PcTsMb = .{ .n_tiles = @intCast(sp.n_hit), .n = eng.MI, .k = eng.D };
                c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_TS_GATE_UP_MB, eng.s_ts_gu_spec_hit, &pc_gu_h, @sizeOf(PcTsMb), (eng.MI + 1) / 2, @intCast(sp.n_hit), 1);
                c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_SHARED_GUA_Q4_MB, ls.s_sh_gua, &pc_sg, @sizeOf(PcShGuaMb), (eng.MI + 3) / 4, 1, 1);
                c.tf_vk_l0_barrier(eng.vk);
                c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_TS_ROT_F32, eng.s_ts_rot_mid, &pc_rm, @sizeOf(PcTsRot), eng.MI / eng.ts_rot_mid, n_tok * eng.TK, 1);
                const pc_dn_h: PcTsMb = .{ .n_tiles = @intCast(sp.n_hit), .n = eng.D, .k = eng.MI };
                c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_TS_DOWN_MB, eng.s_ts_dn_spec_hit, &pc_dn_h, @sizeOf(PcTsMb), (eng.D + 3) / 4, @intCast(sp.n_hit), 1);
                c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_Q4_GEMV_SN_MB, ls.s_sh_down, &pc_sd, @sizeOf(PcQ4SnMb), (eng.D + 3) / 4, 1, 1);
                if (c.tf_vk_l0_submit_aux(eng.vk) != 0) return error.VkSubmitFailed;

                try eng.ec.runJobs(&eng.r, sp.n_jobs);
                st_d1 = if (st_on) nowNs() else 0;
                if (st_on) step_timing.demand_ns += st_d1 - st_d0;

                if (c.tf_vk_l0_begin(eng.vk) != 0) return error.VkBeginFailed;
                if (gp) {
                    c.tf_vk_l0_ts_reset(eng.vk, 8);
                    c.tf_vk_l0_ts(eng.vk, 0);
                }
                const pc_gu_m: PcTsMb = .{ .n_tiles = @intCast(sp.n_miss), .n = eng.MI, .k = eng.D };
                c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_TS_GATE_UP_MB, eng.s_ts_gu_spec_miss, &pc_gu_m, @sizeOf(PcTsMb), (eng.MI + 1) / 2, @intCast(sp.n_miss), 1);
                if (gp) c.tf_vk_l0_ts(eng.vk, 1);
                c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_TS_ROT_F32, eng.s_ts_rot_mid, &pc_rm, @sizeOf(PcTsRot), eng.MI / eng.ts_rot_mid, n_tok * eng.TK, 1);
                const pc_dn_m: PcTsMb = .{ .n_tiles = @intCast(sp.n_miss), .n = eng.D, .k = eng.MI };
                c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_TS_DOWN_MB, eng.s_ts_dn_spec_miss, &pc_dn_m, @sizeOf(PcTsMb), (eng.D + 3) / 4, @intCast(sp.n_miss), 1);
                eng.dispatchMoeCombine(@intCast(L), n_tok, false);
                c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_WRITEBACK_M2, eng.s_wb_m2, &pc_wb, @sizeOf(PcWbM2), eng.D / 128, eng.S, n_tok);
                if (gp) c.tf_vk_l0_ts(eng.vk, 2);
            } else {
                if (sp.n_miss > 0) try eng.ec.runJobs(&eng.r, sp.n_jobs);
                st_d1 = if (st_on) nowNs() else 0;
                if (st_on) step_timing.demand_ns += st_d1 - st_d0;

                if (c.tf_vk_l0_begin(eng.vk) != 0) return error.VkBeginFailed;
                if (gp) {
                    c.tf_vk_l0_ts_reset(eng.vk, 8);
                    c.tf_vk_l0_ts(eng.vk, 0);
                }
                const use_gu = if (sp.n_hit > 0) eng.s_ts_gu_spec_hit else eng.s_ts_gu_spec_miss;
                const use_dn = if (sp.n_hit > 0) eng.s_ts_dn_spec_hit else eng.s_ts_dn_spec_miss;
                const use_n: u32 = @intCast(if (sp.n_hit > 0) sp.n_hit else sp.n_miss);
                c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_TS_ROT_BF16, eng.s_ts_rot_in, &pc_ri, @sizeOf(PcTsRot), eng.D / eng.ts_rot_in, n_tok, 1);
                const pc_gu: PcTsMb = .{ .n_tiles = use_n, .n = eng.MI, .k = eng.D };
                c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_TS_GATE_UP_MB, use_gu, &pc_gu, @sizeOf(PcTsMb), (eng.MI + 1) / 2, use_n, 1);
                c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_SHARED_GUA_Q4_MB, ls.s_sh_gua, &pc_sg, @sizeOf(PcShGuaMb), (eng.MI + 3) / 4, 1, 1);
                c.tf_vk_l0_barrier(eng.vk);
                if (gp) c.tf_vk_l0_ts(eng.vk, 1);
                eng.dispatchHereticMoeCol(@intCast(L), n_tok, true);
                c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_TS_ROT_F32, eng.s_ts_rot_mid, &pc_rm, @sizeOf(PcTsRot), eng.MI / eng.ts_rot_mid, n_tok * eng.TK, 1);
                const pc_dn: PcTsMb = .{ .n_tiles = use_n, .n = eng.D, .k = eng.MI };
                c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_TS_DOWN_MB, use_dn, &pc_dn, @sizeOf(PcTsMb), (eng.D + 3) / 4, use_n, 1);
                c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_Q4_GEMV_SN_MB, ls.s_sh_down, &pc_sd, @sizeOf(PcQ4SnMb), (eng.D + 3) / 4, 1, 1);
                c.tf_vk_l0_barrier(eng.vk);
                eng.dispatchMoeCombine(@intCast(L), n_tok, false);
                c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_WRITEBACK_M2, eng.s_wb_m2, &pc_wb, @sizeOf(PcWbM2), eng.D / 128, eng.S, n_tok);
                if (gp) c.tf_vk_l0_ts(eng.vk, 2);
            }

            if (L + 1 < eng.mc.layers) {
                eng.gp_front_armed = gp;
                eng.recordFrontSpec(eng.layers[L + 1], n_tok);
                eng.gp_front_armed = false;
            } else {
                const pc_fn: PcWbNormM2 = .{ .hidden = eng.D, .streams = eng.S, .do_wb = 0, .round_hf = 1, .eps = eng.mc.eps, .inj_stride = INJ_STRIDE_B / 2 };
                c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_HC_WB_NORM_M2, eng.s_final_norm, &pc_fn, @sizeOf(PcWbNormM2), eng.S, n_tok, 1);
                const pc_fd: PcQ4SnMb = .{ .n = eng.LR, .k = eng.W, .out_off = 0, .act = 1, .streams = eng.S, .y_stride = eng.LR, .n_tok = n_tok };
                c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_Q4_GEMV_SN_MB, eng.s_final_down, &pc_fd, @sizeOf(PcQ4SnMb), (eng.LR + 3) / 4, 1, 1);
                const pc_fu: PcUpMixMb = .{ .hidden = eng.D, .streams = eng.S, .k = eng.LR, .n_tok = n_tok };
                c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_HC_UP_MIX_Q4_MB, eng.s_final_up, &pc_fu, @sizeOf(PcUpMixMb), (eng.D + 3) / 4, 1, 1);
                const pc_lm: PcQ4SnMb = .{ .n = eng.VOCAB, .k = eng.D, .out_off = 0, .act = 0, .streams = eng.S, .y_stride = eng.VOCAB, .n_tok = n_tok };
                c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_Q4_GEMV_SN_MB, eng.s_lm_head, &pc_lm, @sizeOf(PcQ4SnMb), (eng.VOCAB + 3) / 4, 1, 1);

                const dry_sets = [4]i32{ eng.s_dry_p0, eng.s_dry_p1, eng.s_dry_p2, eng.s_dry_p3 };
                var any_dry = false;
                for (0..n_tok) |t| {
                    if (dry_n[t] > 0 and dry_sets[t] >= 0) {
                        const pc_d: PcDry = .{ .count = dry_n[t], .vocab = eng.VOCAB };
                        c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_DRY_PENALTY, dry_sets[t], &pc_d, @sizeOf(PcDry), (dry_n[t] + 63) / 64, 1, 1);
                        any_dry = true;
                    }
                }
                if (any_dry) c.tf_vk_l0_barrier(eng.vk);

                const am1_sets = [4]i32{ eng.s_argmax_p1, eng.s_argmax_p1_t1, eng.s_argmax_p1_t2, eng.s_argmax_p1_t3 };
                const am2_sets = [4]i32{ eng.s_argmax_p2, eng.s_argmax_p2_t1, eng.s_argmax_p2_t2, eng.s_argmax_p2_t3 };
                const pc_am: PcArgmax = .{ .vocab = eng.VOCAB };
                for (0..n_tok) |t| {
                    c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_ARGMAX_P1, am1_sets[t], &pc_am, @sizeOf(PcArgmax), 256, 1, 1);
                }
                c.tf_vk_l0_barrier(eng.vk);
                for (0..n_tok) |t| {
                    c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_ARGMAX_P2, am2_sets[t], &pc_am, 0, 1, 1, 1);
                }
            }

            if (gp) c.tf_vk_l0_ts(eng.vk, 3);
            const st_s0: u64 = if (st_on) nowNs() else 0;
            if (st_on) step_timing.record_ns += st_s0 - st_d1;
            if (c.tf_vk_l0_submit_wait(eng.vk) != 0) return error.VkSubmitFailed;
            if (st_on) {
                step_timing.gpu_ns += nowNs() - st_s0;
                step_timing.submits += 1;
            }
            if (gp) {
                var tms: [8]f64 = undefined;
                const nq: u32 = if (L + 1 < eng.mc.layers) 7 else 4;
                if (c.tf_vk_l0_ts_read(eng.vk, nq, &tms) == 0) {
                    step_timing.gp_up += tms[1];
                    step_timing.gp_moe += tms[2];
                    step_timing.gp_front += tms[3] - tms[2];
                    if (nq == 7) {
                        step_timing.gp_pre += tms[4] - tms[2];
                        step_timing.gp_attn += tms[5] - tms[4];
                        step_timing.gp_mlpmix += tms[6] - tms[5];
                        step_timing.gp_router += tms[3] - tms[6];
                    }
                    if (L == 0) step_timing.gp_steps += 1;
                }
            }
        }

        const am_all = eng.b_am_out.asU32();
        var ids: [4]u32 = .{ 0, 0, 0, 0 };
        for (0..n_tok) |t| {
            const ao = am_all[t * (256 / 4) ..];
            if (ao[1] != 0) return error.NonfiniteLogit;
            ids[t] = ao[0];
        }

        // Exact sequential greedy verification: accept toks[1..k-1] while toks[k] == ids[k-1] and non-EOS!
        var acc: u32 = 1;
        const lim: u32 = @min(n_tok, max_accept);
        while (acc < lim) : (acc += 1) {
            if (toks[acc] != ids[acc - 1]) break;
            if (toks[acc] == eos0 or toks[acc] == eos1) break;
        }
        for (0..acc) |t| {
            if (eng.pos + t < eng.stepped_ids.len) {
                eng.stepped_ids[eng.pos + t] = toks[t];
                eng.stepped_len = eng.pos + @as(u32, @intCast(t)) + 1;
            }
        }
        eng.pos += acc;
        eng.conv_bank = (eng.conv_bank + acc) % 5;
        if (eng.mc.ple[1]) eng.ple_tail_toks = saved_ple_tails[acc - 1];
        if (acc == n_tok) {
            eng.cur_bank ^= 1;
            eng.gdn_pending_undo = 0;
            eng.gdn_pending = false;
        } else {
            eng.gdn_pending_undo = acc;
            eng.gdn_pending = true;
            if (eng.mtp_vocab_cfg > 0 and ids[acc - 1] >= eng.mtp_vocab_cfg) eng.mtp_hi_misses += 1;
        }
        eng.mtp_accepted += acc - 1;
        if (acc < n_tok) eng.mtp_rejected += 1;

        if (st_on) {
            step_timing.total_ns += nowNs() - st_t0;
            step_timing.loads += eng.ec.loads - st_loads0;
            step_timing.misses += eng.ec.misses - st_miss0;
            step_timing.steps += 1;
            if (step_timing.steps % 32 == 0) step_timing.report();
        }
        return .{ .ids = ids, .accepted = acc };
    }

    fn copyBytes(eng: *VkQwen4Engine, set: i32, src_off: usize, dst_off: usize, bytes: usize) void {
        const pc: PcCopy = .{ .src_off = @intCast(src_off / 4), .dst_off = @intCast(dst_off / 4), .n = @intCast(bytes / 4) };
        c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_COPY_U32, set, &pc, @sizeOf(PcCopy), (pc.n + 255) / 256, 1, 1);
    }

    pub fn prefillChunkTokens(eng: *VkQwen4Engine) u32 {
        return if (eng.ck) |k| k.max_tok else 0;
    }

    /// Layer-major prefill of `toks` (no logits). Leaves the engine exactly where the token-major loop
    /// would: same KV / GDN / PLE state, pos, cur_bank and stepped ids; with the draft head loaded it also
    /// runs the same mtpAbsorb calls (stream 0 with the pair's second token, stream 1 with the token after
    /// the pair, `mtp_next` for the last pair). Every unit (pair with the draft head, token without) runs
    /// the identical decode kernels with identical inputs, so results are bit-identical to stepPair/step;
    /// only the expert reads change: per layer, the union of the chunk's picks is loaded once.
    /// toks.len must be a multiple of the unit size and <= prefillChunkTokens().
    pub fn prefillChunk(eng: *VkQwen4Engine, toks: []const u32, mtp_next: u32) !void {
        eng.syncSpecToM2();
        if (std.c.getenv("TF_VK_CK_SUBMIT_UNITS")) |v| ck_submit_units = @max(@as(usize, 1), std.fmt.parseInt(usize, std.mem.span(v), 10) catch 64);
        const ck: *ChunkPrefill = if (eng.ck) |*k| k else return error.PrefillChunkOff;
        if (toks.len == 0) return;
        const ut: usize = ck.unit_tok;
        if (toks.len % ut != 0 or toks.len > ck.max_tok) return error.BadPrefillChunk;
        if (eng.pos + toks.len >= eng.MAX_CTX) return error.ContextOverflow;
        const n_units = toks.len / ut;
        const pos0 = eng.pos;
        const bank0 = eng.cur_bank;
        const D2: usize = @as(usize, eng.D) * 2;
        const W2: usize = @as(usize, eng.W) * 2;
        const ple_dim: usize = eng.mc.ple_dim;

        const do_prof = (std.c.getenv("TF_VK_PROFILE") != null);
        const t_ple0: u64 = if (do_prof) nowNs() else 0;
        var t_ple_io_ns: u64 = 0;

        // Host side: compute sequential PLE n-gram IDs first, then load all embeddings + PLE rows in parallel.
        const n_tok_all: usize = toks.len;
        const max_ple_shards = 256;
        const want_ple_odirect: bool = blk: {
            if (std.c.getenv("TF_VK_PLE_ODIRECT")) |v| {
                const s = std.mem.span(v);
                if (s.len > 0 and s[0] == '0') break :blk false;
                if (s.len > 0 and s[0] == '1') break :blk true;
            }
            break :blk true;
        };
        const ple_threads_req: usize = blk: {
            if (std.c.getenv("TF_VK_PLE_THREADS")) |v| {
                const n = std.fmt.parseInt(usize, std.mem.span(v), 10) catch 16;
                break :blk @max(@as(usize, 1), @min(@as(usize, 16), n));
            }
            break :blk if (want_ple_odirect) 16 else 1;
        };
        const ShardLoc = struct {
            fd: std.c.fd_t = -1,
            dir_fd: std.c.fd_t = -1,
            use_odirect: bool = false,
            base: u64 = 0,
            rows: usize = 0,
            s_fd: std.c.fd_t = -1,
            s_dir_fd: std.c.fd_t = -1,
            s_use_odirect: bool = false,
            s_base: u64 = 0,
        };
        var emb_loc: ShardLoc = .{};
        var ple_locs: [max_ple_shards]ShardLoc = @splat(.{});
        var n_ple_shards: usize = 0;
        var ple_uniq_dbg: usize = 0;
        var ple_nth_dbg: usize = 0;
        var can_fast_pread = true;
        if (can_fast_pread) {
            const files = eng.r.checkpoint.files.items;
            for (files, 0..) |*f, fi| {
                if (f.names.get("model.language_model.embed_tokens.weight")) |ew| {
                    const use_od = want_ple_odirect and fi < eng.ec.n_shards and eng.ec.use_odirect[fi];
                    const dfd = if (use_od) eng.ec.dir_fds[fi] else f.file.handle;
                    emb_loc = .{ .fd = f.file.handle, .dir_fd = dfd, .use_odirect = use_od, .base = f.data + ew.begin, .rows = 0 };
                    break;
                }
            }
            if (emb_loc.fd < 0) can_fast_pread = false;
            if (can_fast_pread and eng.mc.ple[1]) {
                var nb_ple: [200]u8 = undefined;
                var nb_sc: [200]u8 = undefined;
                for (0..max_ple_shards) |si| {
                    const wn = std.fmt.bufPrint(&nb_ple, "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{d}.weight", .{si}) catch break;
                    const t_hdr = eng.r.header.get(wn) orelse break;
                    var found_fd: std.c.fd_t = -1;
                    var found_dfd: std.c.fd_t = -1;
                    var found_od: bool = false;
                    var found_base: u64 = 0;
                    for (files, 0..) |*f, fi| {
                        if (f.names.get(wn)) |ew| {
                            found_fd = f.file.handle;
                            found_od = want_ple_odirect and fi < eng.ec.n_shards and eng.ec.use_odirect[fi];
                            found_dfd = if (found_od) eng.ec.dir_fds[fi] else f.file.handle;
                            found_base = f.data + ew.begin;
                            break;
                        }
                    }
                    if (found_fd < 0) {
                        can_fast_pread = false;
                        break;
                    }
                    var loc: ShardLoc = .{ .fd = found_fd, .dir_fd = found_dfd, .use_odirect = found_od, .base = found_base, .rows = t_hdr.shape[0] };
                    if (eng.ple_info.format == .nvfp4) {
                        const sn = std.fmt.bufPrint(&nb_sc, "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{d}.weight_scale", .{si}) catch {
                            can_fast_pread = false;
                            break;
                        };
                        var s_found = false;
                        for (files, 0..) |*f, fi| {
                            if (f.names.get(sn)) |ew| {
                                loc.s_fd = f.file.handle;
                                loc.s_use_odirect = want_ple_odirect and fi < eng.ec.n_shards and eng.ec.use_odirect[fi];
                                loc.s_dir_fd = if (loc.s_use_odirect) eng.ec.dir_fds[fi] else f.file.handle;
                                loc.s_base = f.data + ew.begin;
                                s_found = true;
                                break;
                            }
                        }
                        if (!s_found) {
                            can_fast_pread = false;
                            break;
                        }
                    }
                    ple_locs[si] = loc;
                    n_ple_shards += 1;
                }
                if (n_ple_shards == 0) can_fast_pread = false;
            }
        }

        if (can_fast_pread) {
            const has_mtp_stage = (ut == 2 and eng.mtp != null and ck.s_mtp_emb_in >= 0);

            // 1. Embeddings: sort unique token IDs? Even simpler, read each tok once and reuse for mtp_emb[ti - 1].
            const EmbReq = struct { tok: u32, ti: u16, is_mtp_tail: bool };
            var emb_reqs: [1025]EmbReq = undefined;
            var n_emb_reqs: usize = 0;
            for (0..n_tok_all) |ti| {
                emb_reqs[n_emb_reqs] = .{ .tok = toks[ti], .ti = @intCast(ti), .is_mtp_tail = false };
                n_emb_reqs += 1;
            }
            if (has_mtp_stage) {
                emb_reqs[n_emb_reqs] = .{ .tok = mtp_next, .ti = @intCast(n_tok_all - 1), .is_mtp_tail = true };
                n_emb_reqs += 1;
            }
            std.mem.sortUnstable(EmbReq, emb_reqs[0..n_emb_reqs], {}, struct {
                fn lt(_: void, a: EmbReq, b: EmbReq) bool {
                    return a.tok < b.tok;
                }
            }.lt);
            var emb: [4096]u8 = undefined;
            var last_tok: u32 = 0xFFFF_FFFF;
            for (emb_reqs[0..n_emb_reqs]) |er| {
                if (er.tok != last_tok) {
                    const tio0: u64 = if (do_prof) nowNs() else 0;
                    if (!preadAll(emb_loc.fd, emb[0..D2], emb_loc.base + @as(u64, er.tok) * D2)) return error.ShortRead;
                    if (do_prof) t_ple_io_ns += nowNs() - tio0;
                    last_tok = er.tok;
                }
                if (er.is_mtp_tail) {
                    @memcpy(ck.b_mtp_emb_ck.ptr[@as(usize, er.ti) * D2 ..][0..D2], emb[0..D2]);
                } else {
                    const ti: usize = er.ti;
                    const u = ti / ut;
                    const j = ti % ut;
                    const dst = ck.b_h.ptr[u * ck.h_bytes + j * W2 ..][0..W2];
                    for (0..eng.S) |s_idx| @memcpy(dst[s_idx * D2 ..][0..D2], emb[0..D2]);
                    if (has_mtp_stage and ti > 0) {
                        @memcpy(ck.b_mtp_emb_ck.ptr[(ti - 1) * D2 ..][0..D2], emb[0..D2]);
                    }
                }
            }

            // 2. PLE n-gram rows: compute sequential IDs, deduplicate + sort by pid, and load via
            // O_DIRECT + multi-thread QD=8 (bypasses Android /sdcard FUSE page-cache lock) with a
            // 512-byte FP8->BF16 LUT (100% bit-exact).
            if (eng.mc.ple[1]) {
                const PleReq = struct { pid: usize, ti: u16, jj: u8 };
                const ple_reqs = try eng.a.alloc(PleReq, n_tok_all * 16);
                defer eng.a.free(ple_reqs);
                var n_ple_reqs: usize = 0;
                for (0..n_tok_all) |ti| {
                    var ple_ids: [16]usize = undefined;
                    try eng.ple_policy.step(&eng.ple_tail_toks, toks[ti], &ple_ids);
                    for (ple_ids, 0..) |pid, jj| {
                        ple_reqs[n_ple_reqs] = .{ .pid = pid, .ti = @intCast(ti), .jj = @intCast(jj) };
                        n_ple_reqs += 1;
                    }
                }
                std.mem.sortUnstable(PleReq, ple_reqs[0..n_ple_reqs], {}, struct {
                    fn lt(_: void, a: PleReq, b: PleReq) bool {
                        return a.pid < b.pid;
                    }
                }.lt);
                const uniq_off = try eng.a.alloc(u16, n_ple_reqs + 1);
                defer eng.a.free(uniq_off);
                var n_uniq: usize = 0;
                for (0..n_ple_reqs) |i| {
                    if (i == 0 or ple_reqs[i].pid != ple_reqs[i - 1].pid) {
                        uniq_off[n_uniq] = @intCast(i);
                        n_uniq += 1;
                    }
                }
                uniq_off[n_uniq] = @intCast(n_ple_reqs);

                var ple_lut: [256]u16 = undefined;
                for (0..256) |b| {
                    ple_lut[b] = roundBf16(fp8E4M3(@intCast(b)) * eng.ple_info.scale);
                }
                const head_w = ple_dim / 16;
                const rows0 = ple_locs[0].rows;

                const PleCtx = struct {
                    ple_reqs: []const PleReq,
                    uniq_off: []const u16,
                    ple_locs: []const ShardLoc,
                    ple_lut: *const [256]u16,
                    ple_info: ple_decode.PleInfo,
                    b_ple_ptr: [*]u8,
                    ple_bytes: usize,
                    ple_dim: usize,
                    head_w: usize,
                    rows0: usize,
                    ut: usize,
                    do_prof: bool,
                    io_ns: std.atomic.Value(u64),
                    err_flag: std.atomic.Value(u32),

                    fn run(self: *@This(), lo: usize, hi: usize) void {
                        var conv_row: [512]u16 = undefined;
                        var page_buf: [8192]u8 align(4096) = undefined;
                        var page_fd: std.c.fd_t = -1;
                        var page_off: u64 = std.math.maxInt(u64);
                        var page_valid: usize = 0;
                        var sc_page_buf: [4096]u8 = undefined;
                        var sc_page_fd: std.c.fd_t = -1;
                        var sc_page_off: u64 = std.math.maxInt(u64);
                        var sc_page_valid: usize = 0;
                        var tmp_raw: [512]u8 = undefined;
                        var tmp_sc: [64]u8 = undefined;
                        const row_bytes: usize = if (self.ple_info.format == .nvfp4) self.head_w / 2 else self.head_w;
                        const sc_bytes: usize = self.head_w / 16;
                        for (lo..hi) |ui| {
                            const r0: usize = self.uniq_off[ui];
                            const r1: usize = self.uniq_off[ui + 1];
                            const pid = self.ple_reqs[r0].pid;
                            var shard = pid / self.rows0;
                            var row = pid - shard * self.rows0;
                            while (shard < self.ple_locs.len and row >= self.ple_locs[shard].rows) {
                                row -= self.ple_locs[shard].rows;
                                shard += 1;
                            }
                            if (shard >= self.ple_locs.len) {
                                self.err_flag.store(1, .release);
                                return;
                            }
                            const sloc = self.ple_locs[shard];
                            const byte_off: u64 = sloc.base + @as(u64, row) * row_bytes;
                            const pg_off: u64 = byte_off & ~@as(u64, 4095);
                            const in_pg: usize = @intCast(byte_off - pg_off);
                            const need_len: usize = if (in_pg + row_bytes <= 4096) 4096 else 8192;
                            const rfd = if (sloc.use_odirect) sloc.dir_fd else sloc.fd;
                            var raw_slice: []const u8 = undefined;
                            if (rfd == page_fd and pg_off == page_off and need_len <= page_valid) {
                                raw_slice = page_buf[in_pg..][0..row_bytes];
                            } else if (rfd == page_fd and page_valid == 8192 and pg_off == page_off + 4096 and need_len == 4096) {
                                raw_slice = page_buf[4096 + in_pg ..][0..row_bytes];
                            } else {
                                const tio0: u64 = if (self.do_prof) nowNs() else 0;
                                if (preadAll(rfd, page_buf[0..need_len], pg_off)) {
                                    if (self.do_prof) _ = self.io_ns.fetchAdd(nowNs() - tio0, .monotonic);
                                    page_fd = rfd;
                                    page_off = pg_off;
                                    page_valid = need_len;
                                    raw_slice = page_buf[in_pg..][0..row_bytes];
                                } else {
                                    if (!preadAll(sloc.fd, tmp_raw[0..row_bytes], byte_off)) {
                                        self.err_flag.store(2, .release);
                                        return;
                                    }
                                    if (self.do_prof) _ = self.io_ns.fetchAdd(nowNs() - tio0, .monotonic);
                                    raw_slice = tmp_raw[0..row_bytes];
                                }
                            }
                            if (self.ple_info.format == .nvfp4) {
                                const sc_off: u64 = sloc.s_base + @as(u64, row) * sc_bytes;
                                const spg_off: u64 = sc_off & ~@as(u64, 4095);
                                const sc_in_pg: usize = @intCast(sc_off - spg_off);
                                var sc_slice: []const u8 = undefined;
                                if (sc_in_pg + sc_bytes <= 4096 and sloc.s_fd == sc_page_fd and spg_off == sc_page_off and sc_in_pg + sc_bytes <= sc_page_valid) {
                                    sc_slice = sc_page_buf[sc_in_pg..][0..sc_bytes];
                                } else if (sc_in_pg + sc_bytes <= 4096) {
                                    const tio1: u64 = if (self.do_prof) nowNs() else 0;
                                    if (preadAll(sloc.s_fd, &sc_page_buf, spg_off)) {
                                        if (self.do_prof) _ = self.io_ns.fetchAdd(nowNs() - tio1, .monotonic);
                                        sc_page_fd = sloc.s_fd;
                                        sc_page_off = spg_off;
                                        sc_page_valid = sc_page_buf.len;
                                        sc_slice = sc_page_buf[sc_in_pg..][0..sc_bytes];
                                    } else {
                                        if (!preadAll(sloc.s_fd, tmp_sc[0..sc_bytes], sc_off)) {
                                            self.err_flag.store(2, .release);
                                            return;
                                        }
                                        if (self.do_prof) _ = self.io_ns.fetchAdd(nowNs() - tio1, .monotonic);
                                        sc_slice = tmp_sc[0..sc_bytes];
                                    }
                                } else {
                                    const tio1: u64 = if (self.do_prof) nowNs() else 0;
                                    if (!preadAll(sloc.s_fd, tmp_sc[0..sc_bytes], sc_off)) {
                                        self.err_flag.store(2, .release);
                                        return;
                                    }
                                    if (self.do_prof) _ = self.io_ns.fetchAdd(nowNs() - tio1, .monotonic);
                                    sc_slice = tmp_sc[0..sc_bytes];
                                }
                                ple_decode.decodeNvfp4Row(raw_slice, sc_slice, self.ple_info.scale, conv_row[0..self.head_w]);
                            } else {
                                for (0..self.head_w) |k| {
                                    conv_row[k] = self.ple_lut[raw_slice[k]];
                                }
                            }
                            for (self.ple_reqs[r0..r1]) |pr| {
                                const ti: usize = pr.ti;
                                const u = ti / self.ut;
                                const j = ti % self.ut;
                                const pbytes: []align(2) u8 = @alignCast(self.b_ple_ptr[u * self.ple_bytes + j * self.ple_dim * 2 ..][0 .. self.ple_dim * 2]);
                                const pd = std.mem.bytesAsSlice(u16, pbytes);
                                @memcpy(pd[@as(usize, pr.jj) * self.head_w ..][0..self.head_w], conv_row[0..self.head_w]);
                            }
                        }
                    }
                };

                var pctx: PleCtx = .{
                    .ple_reqs = ple_reqs[0..n_ple_reqs],
                    .uniq_off = uniq_off[0 .. n_uniq + 1],
                    .ple_locs = ple_locs[0..n_ple_shards],
                    .ple_lut = &ple_lut,
                    .ple_info = eng.ple_info,
                    .b_ple_ptr = ck.b_ple.ptr,
                    .ple_bytes = ck.ple_bytes,
                    .ple_dim = ple_dim,
                    .head_w = head_w,
                    .rows0 = rows0,
                    .ut = ut,
                    .do_prof = do_prof,
                    .io_ns = std.atomic.Value(u64).init(0),
                    .err_flag = std.atomic.Value(u32).init(0),
                };
                const n_th: usize = if (n_uniq >= 32) @min(ple_threads_req, n_uniq) else 1;
                ple_uniq_dbg = n_uniq;
                ple_nth_dbg = n_th;
                if (n_th <= 1) {
                    pctx.run(0, n_uniq);
                } else {
                    var threads: [16]?std.Thread = @splat(null);
                    for (1..n_th) |t| {
                        const lo = (t * n_uniq) / n_th;
                        const hi = ((t + 1) * n_uniq) / n_th;
                        threads[t] = std.Thread.spawn(.{}, PleCtx.run, .{ &pctx, lo, hi }) catch null;
                        if (threads[t] == null) pctx.run(lo, hi);
                    }
                    pctx.run(0, n_uniq / n_th);
                    for (1..n_th) |t| {
                        if (threads[t]) |th| th.join();
                    }
                }
                const ef = pctx.err_flag.load(.acquire);
                if (ef == 1) return error.TokenOutOfRange;
                if (ef == 2) return error.ShortRead;
                if (do_prof) t_ple_io_ns += pctx.io_ns.load(.monotonic);
            }
        } else {
            for (0..n_units) |u| {
                for (0..ut) |j| {
                    const ti = u * ut + j;
                    const tok = toks[ti];
                    const dst = ck.b_h.ptr[u * ck.h_bytes + j * W2 ..][0..W2];
                    var emb: [4096]u8 = undefined;
                    const raw = try tensor_bytes.slice(&eng.r, "model.language_model.embed_tokens.weight", @as(usize, tok) * D2, D2, emb[0..D2]);
                    for (0..eng.S) |s_idx| @memcpy(dst[s_idx * D2 ..][0..D2], raw);
                    if (ut == 2 and eng.mtp != null and ck.s_mtp_emb_in >= 0) {
                        const next_t = if (ti + 1 < toks.len) toks[ti + 1] else mtp_next;
                        const mdst = ck.b_mtp_emb_ck.ptr[ti * D2 ..][0..D2];
                        const mraw = try tensor_bytes.slice(&eng.r, "model.language_model.embed_tokens.weight", @as(usize, next_t) * D2, D2, mdst);
                        if (mraw.ptr != mdst.ptr) @memcpy(mdst, mraw);
                    }
                    if (eng.mc.ple[1]) {
                        var ple_ids: [16]usize = undefined;
                        try eng.ple_policy.step(&eng.ple_tail_toks, tok, &ple_ids);
                        const head_w = ple_dim / ple_ids.len;
                        const pbytes: []align(2) u8 = @alignCast(ck.b_ple.ptr[u * ck.ple_bytes + j * ple_dim * 2 ..][0 .. ple_dim * 2]);
                        const pd = std.mem.bytesAsSlice(u16, pbytes);
                        try eng.ec.lookupPlePairCached(&eng.r, &ple_ids, &.{}, pd, &.{}, head_w, eng.ple_info);
                    }
                }
            }
        }
        const t_ple_ns: u64 = if (do_prof) nowNs() - t_ple0 else 0;

        const saved_pf = eng.pf_max;
        eng.pf_max = 0; // no next-layer prefetch inside a chunk (it only warms the cache)
        defer eng.pf_max = saved_pf;
        const vk = eng.vk;
        const tk: usize = eng.TK;
        const picks_tok_stride: usize = if (ut == 2) PICKS_STRIDE_B else 0;

        var t_a1_ns: u64 = 0;
        var t_a2_ns: u64 = 0;
        var t_a3_ns: u64 = 0;
        var t_a4_ns: u64 = 0;
        var t_a5_ns: u64 = 0;
        var t_b_ns: u64 = 0;
        var t_b_load_ns: u64 = 0;
        var t_b_gpu_wait_ns: u64 = 0;
        var t_c_ns: u64 = 0;
        var t_c_routed_ns: u64 = 0;

        for (0..eng.mc.layers) |L| {
            const ls = eng.layers[L];
            const tp0: u64 = if (do_prof) nowNs() else 0;

            // Phase A: attention / GDN half of layer L for every unit, in order (the recurrent state, the
            // KV cache and the conv banks advance unit by unit), then snapshot what the MLP half reads.
            if (eng.hmx_prefill and ck.hmx_on and ut == 2 and n_units >= 8) {
                const n_tok: u32 = @intCast(n_units * 2);
                // A1 (GPU): PLE + Attn HC mix -> b_hmx_mixed[n_tok, D]
                if (c.tf_vk_l0_begin(vk) != 0) return error.VkBeginFailed;
                if (!ls.has_ple and ck.hc_mb_on) {
                    const pc_an: PcWbNormM2 = .{ .hidden = eng.D, .streams = eng.S, .do_wb = 0, .round_hf = 1, .eps = eng.mc.eps, .inj_stride = INJ_STRIDE_B / 2 };
                    c.tf_vk_l0_dispatch(vk, c.VK_PIPE_HC_WB_NORM_M2, ls.s_attn_norm_mb, &pc_an, @sizeOf(PcWbNormM2), eng.S, n_tok, 1);
                    const pc_ad: PcQ4SnMb = .{ .n = eng.LR, .k = eng.W, .out_off = 0, .act = 1, .streams = eng.S, .y_stride = eng.LR, .n_tok = n_tok };
                    c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_Q4_GEMV_SN_MB, ls.s_attn_down_mb, &pc_ad, @sizeOf(PcQ4SnMb), (eng.LR + 3) / 4, (n_tok + 3) / 4, 1);
                    const pc_ai: PcBf16Mb = .{ .n = eng.S, .k = eng.W, .act = 2, .streams = eng.S, .y_stride = INJ_STRIDE_B / 2, .n_tok = n_tok };
                    c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_BF16_GEMV_MB, ls.s_attn_inj_mb, &pc_ai, @sizeOf(PcBf16Mb), eng.S, (n_tok + 3) / 4, 1);
                    c.tf_vk_l0_barrier(vk);
                    const pc_au: PcUpMixMb = .{ .hidden = eng.D, .streams = eng.S, .k = eng.LR, .n_tok = n_tok };
                    c.tf_vk_l0_dispatch(vk, c.VK_PIPE_HC_UP_MIX_Q4_MB, ls.s_attn_up_mb, &pc_au, @sizeOf(PcUpMixMb), (eng.D + 3) / 4, (n_tok + 3) / 4, 1);
                } else {
                    for (0..n_units) |u| {
                        eng.copyBytes(ck.s_h_in, u * ck.h_bytes, 0, ck.h_bytes);
                        if (ls.has_ple) eng.copyBytes(ck.s_ple_in, u * ck.ple_bytes, 0, ck.ple_bytes);
                        c.tf_vk_l0_barrier(vk);
                        eng.cur_bank = bank0 ^ @as(u32, @intCast(u & 1));
                        if (ls.has_ple) {
                            const pc_pk: PcQ8M2 = .{ .n = eng.W, .k = @intCast(eng.mc.ple_dim), .out_off = 0, .act = 0, .streams = eng.S, .y_stride = eng.W + eng.D };
                            c.tf_vk_l0_dispatch_nb(vk, eng.p_gemv_m2, ls.s_ple_key, &pc_pk, @sizeOf(PcQ8M2), eng.gemvGrid(eng.W), 1, 1);
                            const pc_pv: PcQ8M2 = .{ .n = eng.D, .k = @intCast(eng.mc.ple_dim), .out_off = eng.W, .act = 0, .streams = eng.S, .y_stride = eng.W + eng.D };
                            c.tf_vk_l0_dispatch_nb(vk, eng.p_gemv_m2, ls.s_ple_val, &pc_pv, @sizeOf(PcQ8M2), eng.gemvGrid(eng.D), 1, 1);
                            c.tf_vk_l0_barrier(vk);
                            const pc_pg: PcPleGate = .{ .hidden = eng.D, .streams = eng.S, .eps = eng.mc.eps };
                            c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_PLE_GATE, ls.s_ple_gate, &pc_pg, @sizeOf(PcPleGate), eng.S, 1, 1);
                            c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_PLE_GATE, ls.s_ple_gate_t1, &pc_pg, @sizeOf(PcPleGate), eng.S, 1, 1);
                            c.tf_vk_l0_barrier(vk);
                            const pc_pc: PcPleConvM2 = .{ .wide = eng.W, .taps = @intCast(eng.mc.ple_conv), .dil = @intCast(eng.mc.ngram), .cur_bank = eng.cur_bank };
                            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_PLE_CONV_M2, ls.s_ple_conv, &pc_pc, @sizeOf(PcPleConvM2), (eng.W + 255) / 256, 1, 1);
                        }
                        const pc_an: PcWbNormM2 = .{ .hidden = eng.D, .streams = eng.S, .do_wb = 0, .round_hf = 1, .eps = eng.mc.eps, .inj_stride = INJ_STRIDE_B / 2 };
                        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_HC_WB_NORM_M2, ls.s_attn_norm, &pc_an, @sizeOf(PcWbNormM2), eng.S, 2, 1);
                        const pc_ad: PcQ8M2 = .{ .n = eng.LR, .k = eng.W, .out_off = 0, .act = 1, .streams = eng.S, .y_stride = eng.LR };
                        c.tf_vk_l0_dispatch_nb(vk, eng.p_gemv_sn_m2, ls.s_attn_down, &pc_ad, @sizeOf(PcQ8M2), eng.snM2Grid(eng.LR), 1, 1);
                        const pc_ai: PcBf16M2 = .{ .n = eng.S, .k = eng.W, .act = 2, .streams = eng.S, .y_stride = INJ_STRIDE_B / 2 };
                        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_BF16_GEMV_M2, ls.s_attn_inj, &pc_ai, @sizeOf(PcBf16M2), eng.S, 1, 1);
                        c.tf_vk_l0_barrier(vk);
                        const pc_au: PcUpMix = .{ .hidden = eng.D, .streams = eng.S, .k = eng.LR };
                        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_HC_UP_MIX_Q4_M2, ls.s_attn_up, &pc_au, @sizeOf(PcUpMix), (eng.D + 3) / 4, 1, 1);
                        c.tf_vk_l0_barrier(vk);
                        eng.copyBytes(ck.s_snap_h, 0, u * ck.snap_stride, ck.h_bytes);
                        eng.copyBytes(ck.s_hmx_inj_out, 0, u * ck.sz_inj, ck.sz_inj);
                        eng.copyBytes(ck.s_hmx_mixed_out, 0, u * ck.sz_mixed, ck.sz_mixed);
                        c.tf_vk_l0_barrier(vk);
                    }
                }
                if (c.tf_vk_l0_submit_wait(vk) != 0) {
                return error.VkSubmitFailed;
            }
                const tp1: u64 = if (do_prof) nowNs() else 0;
                t_a1_ns += tp1 - tp0;

                // A2 (Hexagon v81 HMX) + A3 (Adreno GPU): pipeline in 128-token stripes so CDSP A2(s+1)
                // runs concurrently with GPU A3(s) (100% bit-exact, zero extra VRAM).
                const want_a23_pipe: bool = blk: {
                    if (std.c.getenv("TF_VK_A23_PIPE")) |v| {
                        if (std.mem.span(v).len > 0 and std.mem.span(v)[0] == '0') break :blk false;
                    }
                    break :blk true;
                };
                const can_a23_pipe = want_a23_pipe and n_tok > 128 and ((ls.is_linear and ck.gdn_mb_on and !eng.gdn_pending) or (!ls.is_linear and ck.qsa_mb_on));
                if (can_a23_pipe) {
                    const gdn_4tok = if (std.c.getenv("TF_VK_GDN_4TOK")) |v| (std.mem.span(v).len > 0 and std.mem.span(v)[0] == '1') else false;
                    const sc = 1.0 / @sqrt(@as(f32, @floatFromInt(eng.HD)));
                    var gpu_in_flight = false;
                    errdefer if (gpu_in_flight) {
                        _ = c.tf_vk_l0_wait(vk);
                    };
                    const TestFailA23 = struct {
                        var fired: bool = false;
                    };
                    const test_hmx_fail: bool = blk_tf: {
                        if (!TestFailA23.fired) {
                            if (std.c.getenv("TF_VK_TEST_HMX_FAIL")) |v| {
                                if (std.mem.span(v).len > 0 and std.mem.span(v)[0] == '1') break :blk_tf true;
                            }
                        }
                        break :blk_tf false;
                    };
                    var stripe_bank: u32 = bank0;
                    if (ls.is_linear) {
                        // Launch a/b projections for all n_tok tokens on GPU in parallel with CDSP stripe 0.
                        const ta3_0: u64 = if (do_prof) nowNs() else 0;
                        if (c.tf_vk_l0_begin(vk) != 0) return error.VkBeginFailed;
                        const pc_b_mb: PcQ4SnMb = .{ .n = eng.VH, .k = eng.D, .out_off = eng.CH + eng.VW, .act = 0, .streams = eng.S, .y_stride = eng.PW_STRIDE, .n_tok = n_tok };
                        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_Q4_GEMV_SN_MB, ls.s_b_mb, &pc_b_mb, @sizeOf(PcQ4SnMb), (eng.VH + 3) / 4, (n_tok + 3) / 4, 1);
                        const pc_a_mb: PcQ4SnMb = .{ .n = eng.VH, .k = eng.D, .out_off = eng.CH + eng.VW + eng.VH, .act = 0, .streams = eng.S, .y_stride = eng.PW_STRIDE, .n_tok = n_tok };
                        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_Q4_GEMV_SN_MB, ls.s_a_mb, &pc_a_mb, @sizeOf(PcQ4SnMb), (eng.VH + 3) / 4, (n_tok + 3) / 4, 1);
                        if (c.tf_vk_l0_submit_async(vk) != 0) {
                return error.VkSubmitFailed;
            }
                        if (do_prof) t_a3_ns += nowNs() - ta3_0;
                        gpu_in_flight = true;
                    }
                    var r0: u32 = 0;
                    while (r0 < n_tok) : (r0 += 128) {
                        const m: u32 = @min(@as(u32, 128), n_tok - r0);
                        if (test_hmx_fail and r0 == 128 and gpu_in_flight) {
                            TestFailA23.fired = true;
                            std.debug.print("VK_HMX_TEST_INJECT_FAIL stage=a23 L={d} r0={d} gpu_in_flight=1\n", .{ L, r0 });
                            return error.HmxGemmFailed;
                        }
                        const ta2_0: u64 = if (do_prof) nowNs() else 0;
                        const a_ptr = ck.b_hmx_mixed.asU16().ptr + @as(usize, r0) * eng.D;
                        if (ls.is_linear) {
                            const c_ptr = ck.b_hmx_gdn_in.asU16().ptr + @as(usize, r0) * eng.PW_STRIDE;
                            if (c.tf_hmx_gemm_q4_bf16(a_ptr, eng.D, ls.hmx_qkv, c_ptr, eng.PW_STRIDE, 0, m, eng.D, eng.CH) != 0) return error.HmxGemmFailed;
                            if (c.tf_hmx_gemm_q4_bf16(a_ptr, eng.D, ls.hmx_z, c_ptr, eng.PW_STRIDE, eng.CH, m, eng.D, eng.VW) != 0) return error.HmxGemmFailed;
                        } else {
                            const c_ptr = ck.b_hmx_qsa_in.asU16().ptr + @as(usize, r0) * eng.QSA_PW;
                            if (c.tf_hmx_gemm_q4_bf16(a_ptr, eng.D, ls.hmx_q, c_ptr, eng.QSA_PW, 0, m, eng.D, eng.NQ * 2 * eng.HD) != 0) return error.HmxGemmFailed;
                            if (c.tf_hmx_gemm_q4_bf16(a_ptr, eng.D, ls.hmx_k, c_ptr, eng.QSA_PW, eng.NQ * 2 * eng.HD, m, eng.D, eng.NKV * eng.HD) != 0) return error.HmxGemmFailed;
                            if (c.tf_hmx_gemm_q4_bf16(a_ptr, eng.D, ls.hmx_v, c_ptr, eng.QSA_PW, eng.NQ * 2 * eng.HD + eng.NKV * eng.HD, m, eng.D, eng.NKV * eng.HD) != 0) return error.HmxGemmFailed;
                        }
                        const ta3_1: u64 = if (do_prof) nowNs() else 0;
                        if (do_prof) t_a2_ns += ta3_1 - ta2_0;

                        if (gpu_in_flight) {
                            if (c.tf_vk_l0_wait(vk) != 0) {
                return error.VkSubmitFailed;
            }
                            gpu_in_flight = false;
                        }
                        if (c.tf_vk_l0_begin(vk) != 0) return error.VkBeginFailed;
                        if (ls.is_linear) {
                            const pc_gf_mb: PcGdnFrontMb = .{ .keys = @intCast(eng.mc.key_heads), .values = eng.VH, .conv_bf16 = @intFromBool(eng.conv_bf16), .cur_bank = stripe_bank, .x_stride = eng.PW_STRIDE, .n_tok = m, .tok_off = r0 };
                            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_GDN_FRONT_MB, ls.s_gdn_front_mb, &pc_gf_mb, @sizeOf(PcGdnFrontMb), eng.CH / 128, 1, 1);
                            const pc_gr_mb: PcGdnRecurMb = .{ .keys = @intCast(eng.mc.key_heads), .values = eng.VH, .gate_sig = @as(u32, @intFromBool(eng.mc.gate == .sigmoid)) | (if (gdn_4tok) @as(u32, 2) else 0), .norm_mid = @intFromBool(eng.norm_mid_bf16), .eps = eng.mc.eps, .cur_bank = stripe_bank, .x_stride = eng.PW_STRIDE, .n_tok = m, .tok_off = r0 };
                            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_GDN_RECUR_MB, ls.s_gdn_recur_mb, &pc_gr_mb, @sizeOf(PcGdnRecurMb), eng.VH, 1, 1);
                            stripe_bank ^= @as(u32, @intCast((m / 2) & 1));
                        } else {
                            const pc_qp_mb: PcQsaPrepMb = .{ .nq = eng.NQ, .nkv = eng.NKV, .hd = eng.HD, .rd = eng.RD, .pos0 = pos0 + r0, .n_tok = m, .qsa_pw = eng.QSA_PW, .eps = eng.mc.eps, .log2base = eng.log2_theta, .tok_off = r0 };
                            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_QSA_PREP_MB, ls.s_qsa_prep_mb, &pc_qp_mb, @sizeOf(PcQsaPrepMb), eng.NQ + eng.NKV, m, 1);
                            const pc_qa_mb: PcQsaAttnMb = .{ .nq = eng.NQ, .nkv = eng.NKV, .hd = eng.HD, .pos0 = pos0 + r0, .n_tok = m, .qsa_pw = eng.QSA_PW, .scale = sc, .tok_off = r0 };
                            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_QSA_ATTN_MB, ls.s_qsa_attn_mb, &pc_qa_mb, @sizeOf(PcQsaAttnMb), eng.NQ, (m + 3) / 4, 1);
                        }
                        if (c.tf_vk_l0_submit_async(vk) != 0) {
                return error.VkSubmitFailed;
            }
                        gpu_in_flight = true;
                        if (do_prof) t_a3_ns += nowNs() - ta3_1;
                    }
                    const ta3_end0: u64 = if (do_prof) nowNs() else 0;
                    if (gpu_in_flight) {
                        if (c.tf_vk_l0_wait(vk) != 0) {
                return error.VkSubmitFailed;
            }
                    }
                    if (ls.is_linear) {
                        eng.pos = @intCast(pos0 + (n_units - 1) * 2);
                        eng.cur_bank = bank0 ^ @as(u32, @intCast((n_units - 1) & 1));
                    }
                    if (do_prof) t_a3_ns += nowNs() - ta3_end0;
                } else {
                // A2 (Hexagon v81 HMX Q4->FP16): batched qkv/z (GDN) or q/k/v (QSA)
                if (ls.is_linear) {
                    if (c.tf_hmx_gemm_q4_bf16(ck.b_hmx_mixed.asU16().ptr, eng.D, ls.hmx_qkv, ck.b_hmx_gdn_in.asU16().ptr, eng.PW_STRIDE, 0, n_tok, eng.D, eng.CH) != 0) return error.HmxGemmFailed;
                    if (c.tf_hmx_gemm_q4_bf16(ck.b_hmx_mixed.asU16().ptr, eng.D, ls.hmx_z, ck.b_hmx_gdn_in.asU16().ptr, eng.PW_STRIDE, eng.CH, n_tok, eng.D, eng.VW) != 0) return error.HmxGemmFailed;
                } else {
                    if (c.tf_hmx_gemm_q4_bf16(ck.b_hmx_mixed.asU16().ptr, eng.D, ls.hmx_q, ck.b_hmx_qsa_in.asU16().ptr, eng.QSA_PW, 0, n_tok, eng.D, eng.NQ * 2 * eng.HD) != 0) return error.HmxGemmFailed;
                    if (c.tf_hmx_gemm_q4_bf16(ck.b_hmx_mixed.asU16().ptr, eng.D, ls.hmx_k, ck.b_hmx_qsa_in.asU16().ptr, eng.QSA_PW, eng.NQ * 2 * eng.HD, n_tok, eng.D, eng.NKV * eng.HD) != 0) return error.HmxGemmFailed;
                    if (c.tf_hmx_gemm_q4_bf16(ck.b_hmx_mixed.asU16().ptr, eng.D, ls.hmx_v, ck.b_hmx_qsa_in.asU16().ptr, eng.QSA_PW, eng.NQ * 2 * eng.HD + eng.NKV * eng.HD, n_tok, eng.D, eng.NKV * eng.HD) != 0) return error.HmxGemmFailed;
                }

                // A3 (GPU): sequential Conv1D + GDN recurrence or QSA prep + attn -> b_hmx_attn_out
                const tp2: u64 = if (do_prof) nowNs() else 0;
                t_a2_ns += tp2 - tp1;
                if (c.tf_vk_l0_begin(vk) != 0) return error.VkBeginFailed;
                if (ls.is_linear and ck.gdn_mb_on and !eng.gdn_pending) {
                    const pc_b_mb: PcQ4SnMb = .{ .n = eng.VH, .k = eng.D, .out_off = eng.CH + eng.VW, .act = 0, .streams = eng.S, .y_stride = eng.PW_STRIDE, .n_tok = n_tok };
                    c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_Q4_GEMV_SN_MB, ls.s_b_mb, &pc_b_mb, @sizeOf(PcQ4SnMb), (eng.VH + 3) / 4, (n_tok + 3) / 4, 1);
                    const pc_a_mb: PcQ4SnMb = .{ .n = eng.VH, .k = eng.D, .out_off = eng.CH + eng.VW + eng.VH, .act = 0, .streams = eng.S, .y_stride = eng.PW_STRIDE, .n_tok = n_tok };
                    c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_Q4_GEMV_SN_MB, ls.s_a_mb, &pc_a_mb, @sizeOf(PcQ4SnMb), (eng.VH + 3) / 4, (n_tok + 3) / 4, 1);
                    c.tf_vk_l0_barrier(vk);
                    const pc_gf_mb: PcGdnFrontMb = .{ .keys = @intCast(eng.mc.key_heads), .values = eng.VH, .conv_bf16 = @intFromBool(eng.conv_bf16), .cur_bank = bank0, .x_stride = eng.PW_STRIDE, .n_tok = n_tok };
                    c.tf_vk_l0_dispatch(vk, c.VK_PIPE_GDN_FRONT_MB, ls.s_gdn_front_mb, &pc_gf_mb, @sizeOf(PcGdnFrontMb), eng.CH / 128, 1, 1);
                    const gdn_4tok = if (std.c.getenv("TF_VK_GDN_4TOK")) |v| (std.mem.span(v).len > 0 and std.mem.span(v)[0] == '1') else false;
                    const pc_gr_mb: PcGdnRecurMb = .{ .keys = @intCast(eng.mc.key_heads), .values = eng.VH, .gate_sig = @as(u32, @intFromBool(eng.mc.gate == .sigmoid)) | (if (gdn_4tok) @as(u32, 2) else 0), .norm_mid = @intFromBool(eng.norm_mid_bf16), .eps = eng.mc.eps, .cur_bank = bank0, .x_stride = eng.PW_STRIDE, .n_tok = n_tok };
                    c.tf_vk_l0_dispatch(vk, c.VK_PIPE_GDN_RECUR_MB, ls.s_gdn_recur_mb, &pc_gr_mb, @sizeOf(PcGdnRecurMb), eng.VH, 1, 1);
                    eng.pos = @intCast(pos0 + (n_units - 1) * 2);
                    eng.cur_bank = bank0 ^ @as(u32, @intCast((n_units - 1) & 1));
                } else if (!ls.is_linear and ck.qsa_mb_on) {
                    const pc_qp_mb: PcQsaPrepMb = .{
                        .nq = eng.NQ,
                        .nkv = eng.NKV,
                        .hd = eng.HD,
                        .rd = eng.RD,
                        .pos0 = pos0,
                        .n_tok = n_tok,
                        .qsa_pw = eng.QSA_PW,
                        .eps = eng.mc.eps,
                        .log2base = eng.log2_theta,
                    };
                    c.tf_vk_l0_dispatch(vk, c.VK_PIPE_QSA_PREP_MB, ls.s_qsa_prep_mb, &pc_qp_mb, @sizeOf(PcQsaPrepMb), eng.NQ + eng.NKV, n_tok, 1);
                    const sc = 1.0 / @sqrt(@as(f32, @floatFromInt(eng.HD)));
                    const pc_qa_mb: PcQsaAttnMb = .{
                        .nq = eng.NQ,
                        .nkv = eng.NKV,
                        .hd = eng.HD,
                        .pos0 = pos0,
                        .n_tok = n_tok,
                        .qsa_pw = eng.QSA_PW,
                        .scale = sc,
                    };
                    c.tf_vk_l0_dispatch(vk, c.VK_PIPE_QSA_ATTN_MB, ls.s_qsa_attn_mb, &pc_qa_mb, @sizeOf(PcQsaAttnMb), eng.NQ, (n_tok + 3) / 4, 1);
                } else {
                    for (0..n_units) |u| {
                        eng.pos = @intCast(pos0 + u * 2);
                        eng.cur_bank = bank0 ^ @as(u32, @intCast(u & 1));
                        if (ls.is_linear) {
                            const gdn_in_b: usize = 2 * @as(usize, eng.PW_STRIDE) * 2;
                            const gdn_out_b: usize = 2 * @as(usize, eng.VW) * 2;
                            eng.copyBytes(ck.s_hmx_gdn_in, u * gdn_in_b, 0, gdn_in_b);
                            eng.copyBytes(ck.s_hmx_mixed_in, u * ck.sz_mixed, 0, ck.sz_mixed);
                            c.tf_vk_l0_barrier(vk);
                            const pc_b: PcQ8M2 = .{ .n = eng.VH, .k = eng.D, .out_off = eng.CH + eng.VW, .act = 0, .streams = eng.S, .y_stride = eng.PW_STRIDE };
                            c.tf_vk_l0_dispatch_nb(vk, eng.p_gemv_m2, ls.s_b, &pc_b, @sizeOf(PcQ8M2), eng.gemvGrid(eng.VH), 1, 1);
                            const pc_a: PcQ8M2 = .{ .n = eng.VH, .k = eng.D, .out_off = eng.CH + eng.VW + eng.VH, .act = 0, .streams = eng.S, .y_stride = eng.PW_STRIDE };
                            c.tf_vk_l0_dispatch_nb(vk, eng.p_gemv_m2, ls.s_a, &pc_a, @sizeOf(PcQ8M2), eng.gemvGrid(eng.VH), 1, 1);
                            c.tf_vk_l0_barrier(vk);
                            const pc_gf: PcGdnFrontM2 = .{ .keys = @intCast(eng.mc.key_heads), .values = eng.VH, .conv_bf16 = @intFromBool(eng.conv_bf16), .cur_bank = eng.cur_bank, .x_stride = eng.PW_STRIDE };
                            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_GDN_FRONT_M2, ls.s_gdn_front, &pc_gf, @sizeOf(PcGdnFrontM2), eng.CH / 128, 1, 1);
                            const pc_gr: PcGdnRecurM2 = .{ .keys = @intCast(eng.mc.key_heads), .values = eng.VH, .gate_sig = @intFromBool(eng.mc.gate == .sigmoid), .norm_mid = @intFromBool(eng.norm_mid_bf16), .eps = eng.mc.eps, .cur_bank = eng.cur_bank, .x_stride = eng.PW_STRIDE, .has_pending = @intFromBool(u == 0 and eng.gdn_pending) };
                            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_GDN_RECUR_M2, ls.s_gdn_recur, &pc_gr, @sizeOf(PcGdnRecurM2), eng.VH, 1, 1);
                            c.tf_vk_l0_barrier(vk);
                            eng.copyBytes(ck.s_hmx_gdn_out, 0, u * gdn_out_b, gdn_out_b);
                        } else {
                            const qsa_in_b: usize = 2 * @as(usize, eng.QSA_PW) * 2;
                            const qsa_out_b: usize = 2 * @as(usize, eng.NQ * eng.HD) * 2;
                            eng.copyBytes(ck.s_hmx_qsa_in, u * qsa_in_b, 0, qsa_in_b);
                            c.tf_vk_l0_barrier(vk);
                            const pc_qp0: PcQsaPrep = .{ .nq = eng.NQ, .nkv = eng.NKV, .hd = eng.HD, .rd = eng.RD, .pos = eng.pos, .eps = eng.mc.eps, .log2base = eng.log2_theta };
                            const pc_qp1: PcQsaPrep = .{ .nq = eng.NQ, .nkv = eng.NKV, .hd = eng.HD, .rd = eng.RD, .pos = eng.pos + 1, .eps = eng.mc.eps, .log2base = eng.log2_theta };
                            c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_QSA_PREP, ls.s_qsa_prep, &pc_qp0, @sizeOf(PcQsaPrep), eng.NQ + eng.NKV, 1, 1);
                            c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_QSA_PREP, ls.s_qsa_prep_t1, &pc_qp1, @sizeOf(PcQsaPrep), eng.NQ + eng.NKV, 1, 1);
                            c.tf_vk_l0_barrier(vk);
                            const sc = 1.0 / @sqrt(@as(f32, @floatFromInt(eng.HD)));
                            const pc_qa0: PcQsaAttn = .{ .nq = eng.NQ, .nkv = eng.NKV, .hd = eng.HD, .ntok = eng.pos + 1, .scale = sc };
                            const pc_qa1: PcQsaAttn = .{ .nq = eng.NQ, .nkv = eng.NKV, .hd = eng.HD, .ntok = eng.pos + 2, .scale = sc };
                            c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_QSA_ATTN, ls.s_qsa_attn, &pc_qa0, @sizeOf(PcQsaAttn), eng.NQ, 1, 1);
                            c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_QSA_ATTN, ls.s_qsa_attn_t1, &pc_qa1, @sizeOf(PcQsaAttn), eng.NQ, 1, 1);
                            c.tf_vk_l0_barrier(vk);
                            eng.copyBytes(ck.s_hmx_qsa_out, 0, u * qsa_out_b, qsa_out_b);
                        }
                        c.tf_vk_l0_barrier(vk);
                    }
                }
                if (c.tf_vk_l0_submit_wait(vk) != 0) {
                return error.VkSubmitFailed;
            }
                const tp3: u64 = if (do_prof) nowNs() else 0;
                t_a3_ns += tp3 - tp2;
                }
                const tp3: u64 = if (do_prof) nowNs() else 0;

                // A4 (Hexagon v81 HMX) + A5 (Adreno GPU): pipeline in 128-token stripes so CDSP A4(s+1)
                // runs concurrently with GPU A5(s) (100% bit-exact, zero extra VRAM).
                const out_k: u32 = if (ls.is_linear) eng.VW else eng.NQ * eng.HD;
                const want_a45_pipe: bool = blk: {
                    if (std.c.getenv("TF_VK_A45_PIPE")) |v| {
                        if (std.mem.span(v).len > 0 and std.mem.span(v)[0] == '0') break :blk false;
                    }
                    break :blk true;
                };
                const can_a45_pipe = want_a45_pipe and n_tok > 128 and !ls.has_ple and ck.hc_mb_on;
                if (can_a45_pipe) {
                    const r_wg: u32 = (eng.NE + 2) / 2;
                    var gpu_in_flight = false;
                    errdefer if (gpu_in_flight) {
                        _ = c.tf_vk_l0_wait(vk);
                    };
                    const TestFailA45 = struct {
                        var fired: bool = false;
                    };
                    const test_hmx_fail_a45: bool = blk_tf2: {
                        if (!TestFailA45.fired) {
                            if (std.c.getenv("TF_VK_TEST_HMX_FAIL")) |v| {
                                if (std.mem.span(v).len > 0 and std.mem.span(v)[0] == '2') break :blk_tf2 true;
                            }
                        }
                        break :blk_tf2 false;
                    };
                    var r0: u32 = 0;
                    while (r0 < n_tok) : (r0 += 128) {
                        const m: u32 = @min(@as(u32, 128), n_tok - r0);
                        if (test_hmx_fail_a45 and r0 == 128 and gpu_in_flight) {
                            TestFailA45.fired = true;
                            std.debug.print("VK_HMX_TEST_INJECT_FAIL stage=a45 L={d} r0={d} gpu_in_flight=1\n", .{ L, r0 });
                            return error.HmxGemmFailed;
                        }
                        const ta4_0: u64 = if (do_prof) nowNs() else 0;
                        const a_ptr = ck.b_hmx_attn_out.asU16().ptr + @as(usize, r0) * out_k;
                        const c_ptr = ck.b_hmx_branch.asU16().ptr + @as(usize, r0) * eng.D;
                        eng.applyHereticHmxAttnColCpu(ls, a_ptr, m, out_k);
                        if (c.tf_hmx_gemm_q4_bf16(a_ptr, out_k, ls.hmx_wout, c_ptr, eng.D, 0, m, out_k, eng.D) != 0) return error.HmxGemmFailed;
                        const ta5_0: u64 = if (do_prof) nowNs() else 0;
                        if (do_prof) t_a4_ns += ta5_0 - ta4_0;

                        if (gpu_in_flight) {
                            if (c.tf_vk_l0_wait(vk) != 0) {
                return error.VkSubmitFailed;
            }
                            gpu_in_flight = false;
                        }
                        if (c.tf_vk_l0_begin(vk) != 0) return error.VkBeginFailed;
                        eng.dispatchHereticAttnProj(ls, m, r0, true);
                        const pc_mn: PcWbNormM2 = .{ .hidden = eng.D, .streams = eng.S, .do_wb = 1, .round_hf = 1, .eps = eng.mc.eps, .inj_stride = INJ_STRIDE_B / 2, .tok_off = r0 };
                        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_HC_WB_NORM_M2, ls.s_mlp_wbnorm_mb, &pc_mn, @sizeOf(PcWbNormM2), eng.S, m, 1);
                        const pc_md: PcQ4SnMb = .{ .n = eng.LR, .k = eng.W, .out_off = 0, .act = 1, .streams = eng.S, .y_stride = eng.LR, .n_tok = m, .tok_off = r0 };
                        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_Q4_GEMV_SN_MB, ls.s_mlp_down_mb, &pc_md, @sizeOf(PcQ4SnMb), (eng.LR + 3) / 4, (m + 3) / 4, 1);
                        const pc_mi: PcBf16Mb = .{ .n = eng.S, .k = eng.W, .act = 2, .streams = eng.S, .y_stride = INJ_STRIDE_B / 2, .n_tok = m, .tok_off = r0 };
                        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_BF16_GEMV_MB, ls.s_mlp_inj_mb, &pc_mi, @sizeOf(PcBf16Mb), eng.S, (m + 3) / 4, 1);
                        c.tf_vk_l0_barrier(vk);
                        const pc_mu: PcUpMixMb = .{ .hidden = eng.D, .streams = eng.S, .k = eng.LR, .n_tok = m, .tok_off = r0 };
                        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_HC_UP_MIX_Q4_MB, ls.s_mlp_up_mb, &pc_mu, @sizeOf(PcUpMixMb), (eng.D + 3) / 4, (m + 3) / 4, 1);
                        const pc_rl_mb: PcRouterLogitsMb = .{ .k = eng.D, .experts = eng.NE, .out_stride = RLOG_STRIDE_B / 4, .n_tok = m, .tok_off = r0 };
                        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_ROUTER_LOGITS_MB, ls.s_router_logits_mb, &pc_rl_mb, @sizeOf(PcRouterLogitsMb), r_wg, (m + 3) / 4, 1);
                        const pc_tk_mb: PcRouteTopkMb = .{ .experts = eng.NE, .topk = eng.TK, .log_stride = RLOG_STRIDE_B / 4, .pick_stride = PICKS_STRIDE_B / 4, .n_tok = m, .tok_off = r0, .norm_k = eng.TOPK_NORM_K };
                        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_ROUTE_TOPK_MB, ck.s_route_topk_mb, &pc_tk_mb, @sizeOf(PcRouteTopkMb), m, 1, 1);
                        if (c.tf_vk_l0_submit_async(vk) != 0) {
                return error.VkSubmitFailed;
            }
                        gpu_in_flight = true;
                        if (do_prof) t_a5_ns += nowNs() - ta5_0;
                    }
                    const ta5_end0: u64 = if (do_prof) nowNs() else 0;
                    if (gpu_in_flight) {
                        if (c.tf_vk_l0_wait(vk) != 0) {
                return error.VkSubmitFailed;
            }
                    }
                    if (do_prof) t_a5_ns += nowNs() - ta5_end0;
                } else {
                // A4 (Hexagon v81 HMX Q4->FP16): batched out_proj -> b_hmx_branch[n_tok, D]
                eng.applyHereticHmxAttnColCpu(ls, ck.b_hmx_attn_out.asU16().ptr, n_tok, out_k);
                if (c.tf_hmx_gemm_q4_bf16(ck.b_hmx_attn_out.asU16().ptr, out_k, ls.hmx_wout, ck.b_hmx_branch.asU16().ptr, eng.D, 0, n_tok, out_k, eng.D) != 0) return error.HmxGemmFailed;

                // A5 (GPU): Attn writeback + MLP HC mix + Router -> snapshot
                const tp4: u64 = if (do_prof) nowNs() else 0;
                t_a4_ns += tp4 - tp3;
                if (c.tf_vk_l0_begin(vk) != 0) return error.VkBeginFailed;
                eng.dispatchHereticAttnProj(ls, n_tok, 0, true);
                if (!ls.has_ple and ck.hc_mb_on) {
                    const pc_mn: PcWbNormM2 = .{ .hidden = eng.D, .streams = eng.S, .do_wb = 1, .round_hf = 1, .eps = eng.mc.eps, .inj_stride = INJ_STRIDE_B / 2 };
                    c.tf_vk_l0_dispatch(vk, c.VK_PIPE_HC_WB_NORM_M2, ls.s_mlp_wbnorm_mb, &pc_mn, @sizeOf(PcWbNormM2), eng.S, n_tok, 1);
                    const pc_md: PcQ4SnMb = .{ .n = eng.LR, .k = eng.W, .out_off = 0, .act = 1, .streams = eng.S, .y_stride = eng.LR, .n_tok = n_tok };
                    c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_Q4_GEMV_SN_MB, ls.s_mlp_down_mb, &pc_md, @sizeOf(PcQ4SnMb), (eng.LR + 3) / 4, (n_tok + 3) / 4, 1);
                    const pc_mi: PcBf16Mb = .{ .n = eng.S, .k = eng.W, .act = 2, .streams = eng.S, .y_stride = INJ_STRIDE_B / 2, .n_tok = n_tok };
                    c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_BF16_GEMV_MB, ls.s_mlp_inj_mb, &pc_mi, @sizeOf(PcBf16Mb), eng.S, (n_tok + 3) / 4, 1);
                    c.tf_vk_l0_barrier(vk);
                    const pc_mu: PcUpMixMb = .{ .hidden = eng.D, .streams = eng.S, .k = eng.LR, .n_tok = n_tok };
                    c.tf_vk_l0_dispatch(vk, c.VK_PIPE_HC_UP_MIX_Q4_MB, ls.s_mlp_up_mb, &pc_mu, @sizeOf(PcUpMixMb), (eng.D + 3) / 4, (n_tok + 3) / 4, 1);
                    const pc_rl_mb: PcRouterLogitsMb = .{ .k = eng.D, .experts = eng.NE, .out_stride = RLOG_STRIDE_B / 4, .n_tok = n_tok };
                    const r_wg: u32 = (eng.NE + 2) / 2;
                    c.tf_vk_l0_dispatch(vk, c.VK_PIPE_ROUTER_LOGITS_MB, ls.s_router_logits_mb, &pc_rl_mb, @sizeOf(PcRouterLogitsMb), r_wg, (n_tok + 3) / 4, 1);
                    const pc_tk_mb: PcRouteTopkMb = .{ .experts = eng.NE, .topk = eng.TK, .log_stride = RLOG_STRIDE_B / 4, .pick_stride = PICKS_STRIDE_B / 4, .n_tok = n_tok, .norm_k = eng.TOPK_NORM_K };
                    c.tf_vk_l0_dispatch(vk, c.VK_PIPE_ROUTE_TOPK_MB, ck.s_route_topk_mb, &pc_tk_mb, @sizeOf(PcRouteTopkMb), n_tok, 1, 1);
                } else {
                    for (0..n_units) |u| {
                        const sb = u * ck.snap_stride;
                        eng.copyBytes(ck.s_rest_h, sb, 0, ck.h_bytes);
                        eng.copyBytes(ck.s_hmx_inj_in, u * ck.sz_inj, 0, ck.sz_inj);
                        eng.copyBytes(ck.s_hmx_branch_in, u * ck.sz_mixed, 0, ck.sz_mixed);
                        c.tf_vk_l0_barrier(vk);
                        const pc_mn: PcWbNormM2 = .{ .hidden = eng.D, .streams = eng.S, .do_wb = 1, .round_hf = 1, .eps = eng.mc.eps, .inj_stride = INJ_STRIDE_B / 2 };
                        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_HC_WB_NORM_M2, ls.s_mlp_wbnorm, &pc_mn, @sizeOf(PcWbNormM2), eng.S, 2, 1);
                        const pc_md: PcQ8M2 = .{ .n = eng.LR, .k = eng.W, .out_off = 0, .act = 1, .streams = eng.S, .y_stride = eng.LR };
                        c.tf_vk_l0_dispatch_nb(vk, eng.p_gemv_sn_m2, ls.s_mlp_down, &pc_md, @sizeOf(PcQ8M2), eng.snM2Grid(eng.LR), 1, 1);
                        const pc_mi: PcBf16M2 = .{ .n = eng.S, .k = eng.W, .act = 2, .streams = eng.S, .y_stride = INJ_STRIDE_B / 2 };
                        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_BF16_GEMV_M2, ls.s_mlp_inj, &pc_mi, @sizeOf(PcBf16M2), eng.S, 1, 1);
                        c.tf_vk_l0_barrier(vk);
                        const pc_mu: PcUpMix = .{ .hidden = eng.D, .streams = eng.S, .k = eng.LR };
                        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_HC_UP_MIX_Q4_M2, ls.s_mlp_up, &pc_mu, @sizeOf(PcUpMix), (eng.D + 3) / 4, 1, 1);
                        const pc_rl_m2: PcRouterLogitsM2 = .{ .k = eng.D, .experts = eng.NE, .out_stride = RLOG_STRIDE_B / 4 };
                        const r_wg: u32 = (eng.NE + 2) / 2;
                        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_ROUTER_LOGITS_M2, ls.s_router_logits, &pc_rl_m2, @sizeOf(PcRouterLogitsM2), r_wg, 1, 1);
                        c.tf_vk_l0_barrier(vk);
                        const pc_tk: PcRouteTopk = .{ .experts = eng.NE, .topk = eng.TK, .norm_k = eng.TOPK_NORM_K };
                        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_ROUTE_TOPK, eng.s_route_topk, &pc_tk, @sizeOf(PcRouteTopk), 1, 1, 1);
                        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_ROUTE_TOPK, eng.s_route_topk_t1, &pc_tk, @sizeOf(PcRouteTopk), 1, 1, 1);
                        c.tf_vk_l0_barrier(vk);
                        eng.copyBytes(ck.s_snap_h, 0, sb, ck.h_bytes);
                        eng.copyBytes(ck.s_snap_mixed, 0, sb + ck.off_mixed, ck.sz_mixed);
                        eng.copyBytes(ck.s_snap_picks, 0, sb + ck.off_picks, ck.sz_picks);
                        eng.copyBytes(ck.s_snap_wts, 0, sb + ck.off_wts, ck.sz_picks);
                        eng.copyBytes(ck.s_snap_inj, 0, sb + ck.off_inj, ck.sz_inj);
                        c.tf_vk_l0_barrier(vk);
                    }
                }
                if (c.tf_vk_l0_submit_wait(vk) != 0) {
                return error.VkSubmitFailed;
            }
                if (do_prof) t_a5_ns += nowNs() - tp4;
                }
            } else {
                if (c.tf_vk_l0_begin(vk) != 0) return error.VkBeginFailed;
                const saved_pending = eng.gdn_pending;
                for (0..n_units) |u| {
                    eng.copyBytes(ck.s_h_in, u * ck.h_bytes, 0, ck.h_bytes);
                    if (ls.has_ple) eng.copyBytes(ck.s_ple_in, u * ck.ple_bytes, 0, ck.ple_bytes);
                    c.tf_vk_l0_barrier(vk);
                    eng.pos = @intCast(pos0 + u * ut);
                    if (ut == 2) {
                        eng.cur_bank = bank0 ^ @as(u32, @intCast(u & 1));
                        eng.gdn_pending = (u == 0 and saved_pending);
                        eng.recordFrontM2(ls, 0);
                    } else {
                        eng.recordFront(ls, false);
                    }
                    c.tf_vk_l0_barrier(vk);
                    const sb = u * ck.snap_stride;
                    eng.copyBytes(ck.s_snap_h, 0, sb, ck.h_bytes);
                    eng.copyBytes(ck.s_snap_mixed, 0, sb + ck.off_mixed, ck.sz_mixed);
                    eng.copyBytes(ck.s_snap_picks, 0, sb + ck.off_picks, ck.sz_picks);
                    eng.copyBytes(ck.s_snap_wts, 0, sb + ck.off_wts, ck.sz_picks);
                    eng.copyBytes(ck.s_snap_inj, 0, sb + ck.off_inj, ck.sz_inj);
                    c.tf_vk_l0_barrier(vk);
                }
                eng.gdn_pending = saved_pending;
                if (c.tf_vk_l0_submit_wait(vk) != 0) {
                return error.VkSubmitFailed;
            }
            }

            // Phase B: union of the chunk's routed experts for layer L, loaded once and pinned.
            const tpb0: u64 = if (do_prof) nowNs() else 0;
            const fast_a5 = eng.hmx_prefill and ck.hmx_on and ut == 2 and n_units >= 8 and !ls.has_ple and ck.hc_mb_on;
            var counts: [256]u16 = @splat(0);
            var order: [256]u32 = undefined;
            var n_u: usize = 0;
            for (0..n_units) |u| {
                for (0..ut) |j| {
                    const pb: []align(4) u8 = if (fast_a5)
                        @alignCast(ck.b_picks_mb.ptr[u * ck.sz_picks + j * picks_tok_stride ..][0 .. tk * 4])
                    else
                        @alignCast(ck.b_snap.ptr[u * ck.snap_stride + ck.off_picks + j * picks_tok_stride ..][0 .. tk * 4]);
                    for (std.mem.bytesAsSlice(u32, pb)) |e| {
                        if (e >= 256) return error.BadExpertPick;
                        if (counts[e] == 0) {
                            order[n_u] = e;
                            n_u += 1;
                        }
                        counts[e] += 1;
                    }
                }
            }
            const use_overlap = ck.moe_mb_on and fast_a5 and ck.s_combine_mb >= 0 and n_u >= 16;
            if (fast_a5 and !use_overlap) {
                for (0..n_units) |u| {
                    const sb = u * ck.snap_stride;
                    @memcpy(ck.b_snap.ptr[sb..][0..ck.h_bytes], ck.b_h.ptr[u * ck.h_bytes ..][0..ck.h_bytes]);
                    @memcpy(ck.b_snap.ptr[sb + ck.off_mixed ..][0..ck.sz_mixed], ck.b_mlp_mixed_mb.ptr[u * ck.sz_mixed ..][0..ck.sz_mixed]);
                    @memcpy(ck.b_snap.ptr[sb + ck.off_picks ..][0..ck.sz_picks], ck.b_picks_mb.ptr[u * ck.sz_picks ..][0..ck.sz_picks]);
                    @memcpy(ck.b_snap.ptr[sb + ck.off_wts ..][0..ck.sz_picks], ck.b_wts_mb.ptr[u * ck.sz_picks ..][0..ck.sz_picks]);
                    @memcpy(ck.b_snap.ptr[sb + ck.off_inj ..][0..ck.sz_inj], ck.b_mlp_inj_mb.ptr[u * ck.sz_inj ..][0..ck.sz_inj]);
                }
            }
            const misses0 = eng.ec.misses;
            const k2s = eng.ec.key_to_slot[L * 256 ..][0..256];
            if (use_overlap) {
                // Overlapped 4-batch ping-pong Phase B + Phase C (100% bit-exact):
                // Step 0: Launch shared MLP async on GPU while CPU+UFS loads Batch 0 experts.
                // Step b (0..3): Wait previous GPU batch, launch Batch b routed MoE async while loading Batch b+1.
                // Final batch appends combine_mb + wb_mb and waits.
                const n_tok_c: u32 = @intCast(n_units * 2);
                var exp_off: [256]u32 = @splat(0);
                var exp_cur: [256]u32 = @splat(0);
                var running: u32 = 0;
                for (order[0..n_u]) |e| {
                    exp_off[e] = running;
                    exp_cur[e] = running;
                    running += counts[e];
                }
                const pairs_u32 = ck.b_moe_pairs.asU32();
                @memcpy(ck.b_moe_x_mb.ptr[0 .. n_units * ck.sz_mixed], ck.b_mlp_mixed_mb.ptr[0 .. n_units * ck.sz_mixed]);
                for (0..n_units) |u| {
                    for (0..ut) |j| {
                        const tok_idx: u32 = @intCast(u * ut + j);
                        const pb: []align(4) u8 = @alignCast(ck.b_picks_mb.ptr[u * ck.sz_picks + j * picks_tok_stride ..][0 .. tk * 4]);
                        for (std.mem.bytesAsSlice(u32, pb), 0..) |e, si| {
                            const idx = exp_cur[e];
                            exp_cur[e] = idx + 1;
                            pairs_u32[idx * 2 + 0] = tok_idx;
                            pairs_u32[idx * 2 + 1] = tok_idx * @as(u32, @intCast(tk)) + @as(u32, @intCast(si));
                        }
                    }
                }

                // Launch shared MLP (+ ternary input rotation if ts_on) async before Batch 0 b_io starts!
                if (c.tf_vk_l0_begin(vk) != 0) return error.VkBeginFailed;
                if (eng.ts_on) {
                    const pr_in: PcTsRot = .{ .len = eng.D, .n = eng.ts_rot_in, .inv_sqrt_n = 1.0 / @sqrt(@as(f32, @floatFromInt(eng.ts_rot_in))) };
                    c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_TS_ROT_BF16, ck.s_ts_rot_in_mb, &pr_in, @sizeOf(PcTsRot), eng.D / eng.ts_rot_in, n_tok_c, 1);
                }
                const pc_sg_mb: PcShGuaMb = .{ .n = eng.MI, .k = eng.D, .n_tok = n_tok_c };
                c.tf_vk_l0_dispatch(vk, c.VK_PIPE_SHARED_GUA_Q4_MB, ls.s_sh_gua_mb, &pc_sg_mb, @sizeOf(PcShGuaMb), (eng.MI + 3) / 4, (n_tok_c + 3) / 4, 1);
                const pc_sd_mb: PcQ4SnMb = .{ .n = eng.D, .k = eng.MI, .out_off = 0, .act = 0, .streams = eng.S, .y_stride = eng.D, .n_tok = n_tok_c };
                c.tf_vk_l0_dispatch(vk, c.VK_PIPE_Q4_GEMV_SN_MB, ls.s_sh_down_mb, &pc_sd_mb, @sizeOf(PcQ4SnMb), (eng.D + 3) / 4, (n_tok_c + 3) / 4, 1);
                if (c.tf_vk_l0_submit_async(vk) != 0) {
                return error.VkSubmitFailed;
            }

                var total_pin: usize = 0;
                defer eng.ec.unpin(ck.pin_list[0..total_pin]);
                var gpu_in_flight = true;
                errdefer if (gpu_in_flight) {
                    _ = c.tf_vk_l0_wait(vk);
                };

                const n_batches: usize = blk: {
                    if (std.c.getenv("TF_VK_OVERLAP_BATCHES")) |v| {
                        const nb = std.fmt.parseInt(usize, std.mem.span(v), 10) catch 4;
                        break :blk @max(@as(usize, 2), @min(@as(usize, 16), nb));
                    }
                    break :blk 4;
                };
                for (0..n_batches) |bi| {
                    const b0 = (bi * n_u) / n_batches;
                    const b1 = ((bi + 1) * n_u) / n_batches;
                    const tbl0: u64 = if (do_prof) nowNs() else 0;
                    const np = try eng.ec.demandChunk(&eng.r, L, order[b0..b1], &counts, ck.pin_list[total_pin..]);
                    if (do_prof) t_b_load_ns += nowNs() - tbl0;
                    total_pin += np;

                    const use_alt = (bi & 1) == 1;
                    const tiles_u32 = if (use_alt) ck.b_moe_tiles_alt.asU32() else ck.b_moe_tiles.asU32();
                    const s_gus = if (use_alt) ck.s_moe_gus_mb_alt else ck.s_moe_gus_mb;
                    const s_down = if (use_alt) ck.s_moe_down_mb_alt else ck.s_moe_down_mb;
                    var nb_tiles: u32 = 0;
                    for (order[b0..b1]) |e| {
                        const sl = k2s[e];
                        if (sl < 0) return error.ExpertNotResident;
                        var pos_e: u32 = exp_off[e];
                        var rem_e: u32 = counts[e];
                        while (rem_e > 0) {
                            const cnt: u32 = @min(rem_e, 4);
                            tiles_u32[nb_tiles * 4 + 0] = @intCast(sl);
                            tiles_u32[nb_tiles * 4 + 1] = pos_e;
                            tiles_u32[nb_tiles * 4 + 2] = cnt;
                            tiles_u32[nb_tiles * 4 + 3] = 0;
                            nb_tiles += 1;
                            pos_e += cnt;
                            rem_e -= cnt;
                        }
                    }

                    if (gpu_in_flight) {
                        const tgw0: u64 = if (do_prof) nowNs() else 0;
                        if (c.tf_vk_l0_wait(vk) != 0) {
                return error.VkSubmitFailed;
            }
                        if (do_prof) t_b_gpu_wait_ns += nowNs() - tgw0;
                        gpu_in_flight = false;
                    }
                    if (c.tf_vk_l0_begin(vk) != 0) return error.VkBeginFailed;
                    if (nb_tiles > 0) {
                        if (eng.ts_on) {
                            const pc_gu: PcTsMb = .{ .n_tiles = nb_tiles, .n = eng.MI, .k = eng.D };
                            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_TS_GATE_UP_MB, s_gus, &pc_gu, @sizeOf(PcTsMb), (eng.MI + 1) / 2, nb_tiles, 1);
                            const pr_mid: PcTsRot = .{ .len = eng.MI, .n = eng.ts_rot_mid, .inv_sqrt_n = 1.0 / @sqrt(@as(f32, @floatFromInt(eng.ts_rot_mid))) };
                            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_TS_ROT_F32, ck.s_ts_rot_mid_mb, &pr_mid, @sizeOf(PcTsRot), eng.MI / eng.ts_rot_mid, n_tok_c * eng.TK, 1);
                            const pc_dn: PcTsMb = .{ .n_tiles = nb_tiles, .n = eng.D, .k = eng.MI };
                            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_TS_DOWN_MB, s_down, &pc_dn, @sizeOf(PcTsMb), (eng.D + 3) / 4, nb_tiles, 1);
                        } else {
                            const pc_gus_mb: PcMoeGusMb = .{
                                .n_tiles = nb_tiles,
                                .n = eng.MI,
                                .k = eng.D,
                                .w_stride = eng.ec.w_stride,
                                .s_stride = eng.ec.s_stride,
                                .up_w_off = eng.ec.gate_w,
                                .up_s_off = eng.ec.gate_s,
                                .half_slots = eng.ec.half_slots,
                            };
                            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_MOE_GATE_UP_SILU_MB, s_gus, &pc_gus_mb, @sizeOf(PcMoeGusMb), (eng.MI + 3) / 4, nb_tiles, 1);
                            const pc_md_mb: PcMoeDownMb = .{
                                .n_tiles = nb_tiles,
                                .n = eng.D,
                                .k = eng.MI,
                                .w_stride = eng.ec.w_stride,
                                .s_stride = eng.ec.s_stride,
                                .w_off = eng.ec.gate_w + eng.ec.up_w,
                                .s_off = eng.ec.gate_s + eng.ec.up_s,
                                .half_slots = eng.ec.half_slots,
                            };
                            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_MOE_DOWN_MB, s_down, &pc_md_mb, @sizeOf(PcMoeDownMb), (eng.D + 3) / 4, nb_tiles, 1);
                        }
                    }
                    if (bi + 1 < n_batches) {
                        if (c.tf_vk_l0_submit_async(vk) != 0) {
                return error.VkSubmitFailed;
            }
                        gpu_in_flight = true;
                    } else {
                        eng.dispatchMoeCombine(ls.layer_idx, n_tok_c, true);
                        const pc_wb_mb: PcWbM2 = .{ .hidden = eng.D, .streams = eng.S, .round_hf = 1, .inj_stride = INJ_STRIDE_B / 2 };
                        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_WRITEBACK_M2, ck.s_wb_mb, &pc_wb_mb, @sizeOf(PcWbM2), eng.D / 128, eng.S, n_tok_c);
                        const tgw1: u64 = if (do_prof) nowNs() else 0;
                        if (c.tf_vk_l0_submit_wait(vk) != 0) {
                return error.VkSubmitFailed;
            }
                        if (do_prof) t_b_gpu_wait_ns += nowNs() - tgw1;
                    }
                }
                ck.flash_loads += eng.ec.misses - misses0;
                if (do_prof) t_b_ns += nowNs() - tpb0;
            } else {
                const n_pin = try eng.ec.demandChunk(&eng.r, L, order[0..n_u], &counts, ck.pin_list);
                defer eng.ec.unpin(ck.pin_list[0..n_pin]);
                ck.flash_loads += eng.ec.misses - misses0;
                var n_moe_tiles: u32 = 0;
                if (ck.moe_mb_on) {
                    // Group all (tok_idx, out_row = tok_idx * tk + slot) pairs across the chunk by expert id,
                    // then split each expert's list into tiles of <= 8 tokens so weights are read once per tile.
                    var exp_off: [256]u32 = @splat(0);
                    var exp_cur: [256]u32 = @splat(0);
                    var running: u32 = 0;
                    for (order[0..n_u]) |e| {
                        exp_off[e] = running;
                        exp_cur[e] = running;
                        running += counts[e];
                    }
                    const pairs_u32 = ck.b_moe_pairs.asU32();
                    for (0..n_units) |u| {
                        @memcpy(ck.b_moe_x_mb.ptr[u * ck.sz_mixed ..][0..ck.sz_mixed], ck.b_snap.ptr[u * ck.snap_stride + ck.off_mixed ..][0..ck.sz_mixed]);
                        for (0..ut) |j| {
                            const tok_idx: u32 = @intCast(u * ut + j);
                            const pb: []align(4) u8 = @alignCast(ck.b_snap.ptr[u * ck.snap_stride + ck.off_picks + j * picks_tok_stride ..][0 .. tk * 4]);
                            for (std.mem.bytesAsSlice(u32, pb), 0..) |e, si| {
                                const idx = exp_cur[e];
                                exp_cur[e] = idx + 1;
                                pairs_u32[idx * 2 + 0] = tok_idx;
                                pairs_u32[idx * 2 + 1] = tok_idx * @as(u32, @intCast(tk)) + @as(u32, @intCast(si));
                            }
                        }
                    }
                    const tiles_u32 = ck.b_moe_tiles.asU32();
                    for (order[0..n_u]) |e| {
                        const sl = k2s[e];
                        if (sl < 0) return error.ExpertNotResident;
                        var pos_e: u32 = exp_off[e];
                        var rem_e: u32 = counts[e];
                        while (rem_e > 0) {
                            const cnt: u32 = @min(rem_e, 4);
                            tiles_u32[n_moe_tiles * 4 + 0] = @intCast(sl);
                            tiles_u32[n_moe_tiles * 4 + 1] = pos_e;
                            tiles_u32[n_moe_tiles * 4 + 2] = cnt;
                            tiles_u32[n_moe_tiles * 4 + 3] = 0;
                            n_moe_tiles += 1;
                            pos_e += cnt;
                            rem_e -= cnt;
                        }
                    }
                } else if (ut == 2) {
                    // Per pair: the same unique-expert table demandUnionM2 builds (tok0 picks in order, then
                    // tok1's new ones), staged per unit and copied into ec.b_union before its MoE.
                    for (0..n_units) |u| {
                        const base = ck.b_snap.ptr[u * ck.snap_stride + ck.off_picks ..];
                        const p0 = std.mem.bytesAsSlice(u32, @as([]align(4) u8, @alignCast(base[0 .. tk * 4])));
                        const p1 = std.mem.bytesAsSlice(u32, @as([]align(4) u8, @alignCast(base[PICKS_STRIDE_B..][0 .. tk * 4])));
                        var ue: [16]u32 = undefined;
                        var us0: [16]u32 = @splat(0xffffffff);
                        var us1: [16]u32 = @splat(0xffffffff);
                        var nu: usize = 0;
                        for (p0, 0..) |eid, si| {
                            ue[nu] = eid;
                            us0[nu] = @intCast(si);
                            nu += 1;
                        }
                        for (p1, 0..) |eid, si| {
                            var found = false;
                            for (ue[0..nu], 0..) |x, ui| {
                                if (x == eid) {
                                    us1[ui] = @intCast(si);
                                    found = true;
                                    break;
                                }
                            }
                            if (!found) {
                                ue[nu] = eid;
                                us1[nu] = @intCast(si);
                                nu += 1;
                            }
                        }
                        const um = std.mem.bytesAsSlice(u32, @as([]align(4) u8, @alignCast(ck.b_umap.ptr[u * 256 ..][0..256])));
                        for (0..nu) |i| {
                            const sl = k2s[ue[i]];
                            if (sl < 0) return error.ExpertNotResident;
                            um[i * 4 + 0] = @intCast(sl);
                            um[i * 4 + 1] = us0[i];
                            um[i * 4 + 2] = us1[i];
                            um[i * 4 + 3] = 0;
                        }
                        ck.n_uniq[u] = @intCast(nu);
                    }
                } else {
                    // Single-token kernels look experts up by id, so one map covers the whole chunk.
                    const smap = eng.ec.b_slot_map.asU32();
                    for (order[0..n_u]) |e| {
                        const sl = k2s[e];
                        if (sl < 0) return error.ExpertNotResident;
                        smap[e] = @intCast(sl);
                    }
                }

                // Phase C: MLP half of layer L for every unit from its snapshot; the new hidden goes back.
                const tpc0: u64 = if (do_prof) nowNs() else 0;
                t_b_ns += tpc0 - tpb0;
                if (c.tf_vk_l0_begin(vk) != 0) return error.VkBeginFailed;
                if (ck.moe_mb_on) {
                    if (eng.ts_on) {
                        const n_tok_ts: u32 = @intCast(n_units * ut);
                        const pr_in: PcTsRot = .{ .len = eng.D, .n = eng.ts_rot_in, .inv_sqrt_n = 1.0 / @sqrt(@as(f32, @floatFromInt(eng.ts_rot_in))) };
                        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_TS_ROT_BF16, ck.s_ts_rot_in_mb, &pr_in, @sizeOf(PcTsRot), eng.D / eng.ts_rot_in, n_tok_ts, 1);
                        const pc_gu: PcTsMb = .{ .n_tiles = n_moe_tiles, .n = eng.MI, .k = eng.D };
                        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_TS_GATE_UP_MB, ck.s_moe_gus_mb, &pc_gu, @sizeOf(PcTsMb), (eng.MI + 1) / 2, n_moe_tiles, 1);
                        const pr_mid: PcTsRot = .{ .len = eng.MI, .n = eng.ts_rot_mid, .inv_sqrt_n = 1.0 / @sqrt(@as(f32, @floatFromInt(eng.ts_rot_mid))) };
                        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_TS_ROT_F32, ck.s_ts_rot_mid_mb, &pr_mid, @sizeOf(PcTsRot), eng.MI / eng.ts_rot_mid, n_tok_ts * eng.TK, 1);
                        const pc_dn: PcTsMb = .{ .n_tiles = n_moe_tiles, .n = eng.D, .k = eng.MI };
                        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_TS_DOWN_MB, ck.s_moe_down_mb, &pc_dn, @sizeOf(PcTsMb), (eng.D + 3) / 4, n_moe_tiles, 1);
                    } else {
                        const pc_gus_mb: PcMoeGusMb = .{
                            .n_tiles = n_moe_tiles,
                            .n = eng.MI,
                            .k = eng.D,
                            .w_stride = eng.ec.w_stride,
                            .s_stride = eng.ec.s_stride,
                            .up_w_off = eng.ec.gate_w,
                            .up_s_off = eng.ec.gate_s,
                            .half_slots = eng.ec.half_slots,
                        };
                        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_MOE_GATE_UP_SILU_MB, ck.s_moe_gus_mb, &pc_gus_mb, @sizeOf(PcMoeGusMb), (eng.MI + 3) / 4, n_moe_tiles, 1);
                        const pc_md_mb: PcMoeDownMb = .{
                            .n_tiles = n_moe_tiles,
                            .n = eng.D,
                            .k = eng.MI,
                            .w_stride = eng.ec.w_stride,
                            .s_stride = eng.ec.s_stride,
                            .w_off = eng.ec.gate_w + eng.ec.up_w,
                            .s_off = eng.ec.gate_s + eng.ec.up_s,
                            .half_slots = eng.ec.half_slots,
                        };
                        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_MOE_DOWN_MB, ck.s_moe_down_mb, &pc_md_mb, @sizeOf(PcMoeDownMb), (eng.D + 3) / 4, n_moe_tiles, 1);
                    }
                    if (do_prof) {
                        if (c.tf_vk_l0_submit_wait(vk) != 0) {
                return error.VkSubmitFailed;
            }
                        t_c_routed_ns += nowNs() - tpc0;
                        if (c.tf_vk_l0_begin(vk) != 0) return error.VkBeginFailed;
                    }
                    if (ck.hc_mb_on and !ls.has_ple and ck.s_combine_mb >= 0 and ut == 2 and eng.hmx_prefill and ck.hmx_on and n_units >= 8) {
                        const n_tok_c: u32 = @intCast(n_units * 2);
                        const pc_sg_mb: PcShGuaMb = .{ .n = eng.MI, .k = eng.D, .n_tok = n_tok_c };
                        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_SHARED_GUA_Q4_MB, ls.s_sh_gua_mb, &pc_sg_mb, @sizeOf(PcShGuaMb), (eng.MI + 3) / 4, (n_tok_c + 3) / 4, 1);
                        const pc_sd_mb: PcQ4SnMb = .{ .n = eng.D, .k = eng.MI, .out_off = 0, .act = 0, .streams = eng.S, .y_stride = eng.D, .n_tok = n_tok_c };
                        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_Q4_GEMV_SN_MB, ls.s_sh_down_mb, &pc_sd_mb, @sizeOf(PcQ4SnMb), (eng.D + 3) / 4, (n_tok_c + 3) / 4, 1);
                        eng.dispatchMoeCombine(ls.layer_idx, n_tok_c, true);
                        const pc_wb_mb: PcWbM2 = .{ .hidden = eng.D, .streams = eng.S, .round_hf = 1, .inj_stride = INJ_STRIDE_B / 2 };
                        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_WRITEBACK_M2, ck.s_wb_mb, &pc_wb_mb, @sizeOf(PcWbM2), eng.D / 128, eng.S, n_tok_c);
                    } else {
                        const unit_ys_bytes: usize = ut * @as(usize, eng.TK) * @as(usize, eng.D) * 2;
                        for (0..n_units) |u| {
                            const sb = u * ck.snap_stride;
                            eng.copyBytes(ck.s_rest_h, sb, 0, ck.h_bytes);
                            eng.copyBytes(ck.s_rest_mixed, sb + ck.off_mixed, 0, ck.sz_mixed);
                            if (eng.heretic_state != null) eng.copyBytes(ck.s_rest_picks, sb + ck.off_picks, 0, ck.sz_picks);
                            eng.copyBytes(ck.s_rest_wts, sb + ck.off_wts, 0, ck.sz_picks);
                            eng.copyBytes(ck.s_rest_inj, sb + ck.off_inj, 0, ck.sz_inj);
                            eng.copyBytes(ck.s_moe_ys_in, u * unit_ys_bytes, 0, unit_ys_bytes);
                            c.tf_vk_l0_barrier(vk);
                            if (ut == 2) eng.recordSharedCombineWbM2(ls) else eng.recordSharedCombineWb(ls);
                            eng.copyBytes(ck.s_h_out, 0, u * ck.h_bytes, ck.h_bytes);
                            c.tf_vk_l0_barrier(vk);
                            // Keep each GPU submit short: very long per-unit command buffers lose the device
                            // on Adreno (VK_ERROR_DEVICE_LOST at 512+ token chunks).
                            if ((u + 1) % ck_submit_units == 0 and u + 1 < n_units) {
                                if (c.tf_vk_l0_submit_wait(vk) != 0) return error.VkSubmitFailed;
                                if (c.tf_vk_l0_begin(vk) != 0) return error.VkBeginFailed;
                            }
                        }
                    }
                } else {
                    for (0..n_units) |u| {
                        const sb = u * ck.snap_stride;
                        eng.copyBytes(ck.s_rest_h, sb, 0, ck.h_bytes);
                        eng.copyBytes(ck.s_rest_mixed, sb + ck.off_mixed, 0, ck.sz_mixed);
                        eng.copyBytes(ck.s_rest_wts, sb + ck.off_wts, 0, ck.sz_picks);
                        eng.copyBytes(ck.s_rest_inj, sb + ck.off_inj, 0, ck.sz_inj);
                        if (ut == 2) {
                            eng.copyBytes(ck.s_umap_in, u * 256, 0, 256);
                            if (eng.heretic_state != null) eng.copyBytes(ck.s_rest_picks, sb + ck.off_picks, 0, ck.sz_picks);
                        } else {
                            eng.copyBytes(ck.s_rest_picks, sb + ck.off_picks, 0, ck.sz_picks);
                        }
                        c.tf_vk_l0_barrier(vk);
                        if (ut == 2) eng.recordMoeM2(ls, ck.n_uniq[u]) else eng.recordMoe(ls);
                        eng.copyBytes(ck.s_h_out, 0, u * ck.h_bytes, ck.h_bytes);
                        c.tf_vk_l0_barrier(vk);
                            // Keep each GPU submit short: very long per-unit command buffers lose the device
                            // on Adreno (VK_ERROR_DEVICE_LOST at 512+ token chunks).
                            if ((u + 1) % ck_submit_units == 0 and u + 1 < n_units) {
                                if (c.tf_vk_l0_submit_wait(vk) != 0) return error.VkSubmitFailed;
                                if (c.tf_vk_l0_begin(vk) != 0) return error.VkBeginFailed;
                            }
                    }
                }
                if (c.tf_vk_l0_submit_wait(vk) != 0) {
                return error.VkSubmitFailed;
            }
                if (do_prof) t_c_ns += nowNs() - tpc0;
            }
        }
        eng.pos = @intCast(pos0 + toks.len);
        if (ut == 2) eng.cur_bank = bank0 ^ @as(u32, @intCast(n_units & 1));
        eng.conv_bank = eng.cur_bank;
        eng.gdn_pending = false;
        eng.gdn_pending_undo = 0;
        eng.gdn_pending = false;
        for (toks, 0..) |t, k| {
            const p = pos0 + k;
            if (p < eng.stepped_ids.len) {
                eng.stepped_ids[p] = t;
                eng.stepped_len = @intCast(p + 1);
            }
        }

        const t_mtp0: u64 = if (do_prof) nowNs() else 0;
        if (ut == 2 and eng.mtp != null) {
            if (ck.s_mtp_emb_in >= 0) {
                const ms = eng.mtp.?;
                if (eng.mtp_pos + toks.len > eng.MAX_CTX) return error.ContextOverflow;
                if (c.tf_vk_l0_begin(vk) != 0) return error.VkBeginFailed;
                for (0..n_units) |u| {
                    eng.copyBytes(ck.s_h_in, u * ck.h_bytes, 0, ck.h_bytes);
                    eng.copyBytes(ck.s_mtp_emb_in, (2 * u) * D2, 0, D2);
                    c.tf_vk_l0_barrier(vk);
                    eng.recordMtpAbsorb(ms.s_pre_norm0);
                    eng.mtp_pos += 1;
                    c.tf_vk_l0_barrier(vk);
                    eng.copyBytes(ck.s_mtp_emb_in, (2 * u + 1) * D2, 0, D2);
                    c.tf_vk_l0_barrier(vk);
                    eng.recordMtpAbsorb(ms.s_pre_norm1);
                    eng.mtp_pos += 1;
                    c.tf_vk_l0_barrier(vk);
                }
                if (c.tf_vk_l0_submit_wait(vk) != 0) {
                return error.VkSubmitFailed;
            }
            } else {
                for (0..n_units) |u| {
                    @memcpy(eng.b_h.ptr[0..ck.h_bytes], ck.b_h.ptr[u * ck.h_bytes ..][0..ck.h_bytes]);
                    try eng.mtpAbsorb(0, toks[2 * u + 1]);
                    try eng.mtpAbsorb(1, if (2 * u + 2 < toks.len) toks[2 * u + 2] else mtp_next);
                }
            }
        } else if (ut == 1) {
            @memcpy(eng.b_h.ptr[0..ck.h_bytes], ck.b_h.ptr[(n_units - 1) * ck.h_bytes ..][0..ck.h_bytes]);
        }
        if (do_prof) {
            const t_mtp_ns: u64 = nowNs() - t_mtp0;
            std.debug.print("VK_PREFILL_PROF tok={d} ple={d}ms (fast={d} shards={d} uniq={d} th={d} od={d} io_sum={d}ms) a1_gpu={d}ms a2_hmx={d}ms a3_gpu={d}ms a4_hmx={d}ms a5_gpu={d}ms b_io={d}ms (b_load={d}ms b_gpu_wait={d}ms) c_moe={d}ms (routed={d}ms rest={d}ms) mtp={d}ms\n", .{
                toks.len,
                t_ple_ns / 1_000_000,
                @as(u32, if (can_fast_pread) 1 else 0),
                n_ple_shards,
                ple_uniq_dbg,
                ple_nth_dbg,
                @as(u32, if (want_ple_odirect) 1 else 0),
                t_ple_io_ns / 1_000_000,
                t_a1_ns / 1_000_000,
                t_a2_ns / 1_000_000,
                t_a3_ns / 1_000_000,
                t_a4_ns / 1_000_000,
                t_a5_ns / 1_000_000,
                t_b_ns / 1_000_000,
                t_b_load_ns / 1_000_000,
                t_b_gpu_wait_ns / 1_000_000,
                t_c_ns / 1_000_000,
                t_c_routed_ns / 1_000_000,
                (t_c_ns -| t_c_routed_ns) / 1_000_000,
                t_mtp_ns / 1_000_000,
            });
        }
    }

    pub fn mtpSaveLastStreams(eng: *VkQwen4Engine, stream_idx: u32) void {
        const ms = eng.mtp orelse return;
        const off: usize = @as(usize, stream_idx) * eng.W * 2;
        @memcpy(ms.b_saved_h.ptr[0 .. eng.W * 2], eng.b_h.ptr[off..][0 .. eng.W * 2]);
    }

    inline fn mtpPreSet(ms: MtpSets, slot: u32, is_t1: bool) i32 {
        return switch (slot) {
            0 => ms.s_pre_norm0,
            1 => if (is_t1) ms.s_pre_norm1_t1 else ms.s_pre_norm1,
            2 => if (is_t1) ms.s_pre_norm2_t1 else ms.s_pre_norm2,
            else => if (is_t1) ms.s_pre_norm3_t1 else ms.s_pre_norm3,
        };
    }

    fn recordMtpAbsorb(eng: *VkQwen4Engine, pre_set: i32) void {
        const ms = eng.mtp orelse return;
        const vk = eng.vk;
        const pc_pn: PcMtpPreNorm = .{ .hidden = eng.D, .wide = eng.W, .eps = eng.mc.eps };
        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_MTP_PRE_NORM, pre_set, &pc_pn, @sizeOf(PcMtpPreNorm), 2, 1, 1);
        const pc_fc: PcQ8 = .{ .n = eng.D, .k = eng.D, .out_off = 0, .act = 0, .streams = eng.S };
        c.tf_vk_l0_dispatch_nb(vk, eng.p_gemv, ms.s_fc_emb, &pc_fc, @sizeOf(PcQ8), eng.gemvGrid(eng.D), 1, 1);
        if (ms.s_fc_hid_mb >= 0) {
            const pc_fh: PcQ4SnMb = .{ .n = eng.D, .k = eng.D, .out_off = 0, .act = 0, .streams = eng.S, .y_stride = eng.D, .n_tok = 4 };
            c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_Q4_GEMV_SN_MB, ms.s_fc_hid_mb, &pc_fh, @sizeOf(PcQ4SnMb), (eng.D + 3) / 4, 1, 1);
        } else {
            for (0..4) |si| {
                c.tf_vk_l0_dispatch_nb(vk, eng.p_gemv, ms.s_fc_hid[si], &pc_fc, @sizeOf(PcQ8), eng.gemvGrid(eng.D), 1, 1);
            }
        }
        c.tf_vk_l0_barrier(vk);
        const pc_af: PcMtpAddFe = .{ .hidden = eng.D };
        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_MTP_ADD_FE, ms.s_add_fe, &pc_af, @sizeOf(PcMtpAddFe), eng.D / 128, eng.S, 1);

        const pc_an: PcWbNormM2 = .{ .hidden = eng.D, .streams = eng.S, .do_wb = 0, .round_hf = 1, .eps = eng.mc.eps, .inj_stride = INJ_STRIDE_B / 2 };
        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_HC_WB_NORM_M2, ms.s_attn_norm, &pc_an, @sizeOf(PcWbNormM2), eng.S, 1, 1);
        const pc_ad: PcQ8 = .{ .n = eng.LR, .k = eng.W, .out_off = 0, .act = 1, .streams = eng.S };
        c.tf_vk_l0_dispatch_nb(vk, eng.p_gemv_sn, ms.s_attn_down, &pc_ad, @sizeOf(PcQ8), (eng.LR + 3) / 4, 1, 1);
        const pc_ai: PcBf16M2 = .{ .n = eng.S, .k = eng.W, .act = 2, .streams = eng.S, .y_stride = INJ_STRIDE_B / 2 };
        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_BF16_GEMV_M2, ms.s_attn_inj, &pc_ai, @sizeOf(PcBf16M2), eng.S, 1, 1);
        c.tf_vk_l0_barrier(vk);
        const pc_au: PcUpMix = .{ .hidden = eng.D, .streams = eng.S, .k = eng.LR };
        c.tf_vk_l0_dispatch(vk, eng.p_hc_up, ms.s_attn_up, &pc_au, @sizeOf(PcUpMix), (eng.D + 3) / 4, 1, 1);

        const pc_qkv: PcQ8 = .{ .n = eng.QSA_PW, .k = eng.D, .out_off = 0, .act = 0, .streams = eng.S };
        c.tf_vk_l0_dispatch(vk, eng.p_gemv, ms.s_qkv, &pc_qkv, @sizeOf(PcQ8), eng.gemvGrid(eng.QSA_PW), 1, 1);
        const pc_qp: PcQsaPrep = .{ .nq = eng.NQ, .nkv = eng.NKV, .hd = eng.HD, .rd = eng.RD, .pos = eng.mtp_pos, .eps = eng.mc.eps, .log2base = eng.log2_theta };
        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_QSA_PREP, ms.s_qsa_prep, &pc_qp, @sizeOf(PcQsaPrep), eng.NQ + eng.NKV, 1, 1);
    }

    /// Execute layer-40 MoE (with optional hit-first async overlap) + final HC + adaptive-shortlist lm_head + argmax.
    fn mtpFinishDraft(eng: *VkQwen4Engine, ms: MtpSets, is_t1: bool) !u32 {
        const vk = eng.vk;
        const wb_set = if (is_t1) ms.s_wb_t1 else ms.s_wb;
        const fn_set = if (is_t1) ms.s_final_norm_t1 else ms.s_final_norm;
        const pc_sg: PcShGua = .{ .n = eng.MI, .k = eng.D };
        const pc_sd: PcQ8 = .{ .n = eng.D, .k = eng.MI, .out_off = 0, .act = 0, .streams = eng.S };

        if (eng.ts_on and eng.hit_overlap) {
            const sp = eng.ec.planUnionM2Split(40, eng.b_picks.asU32()[0..eng.TK], &.{});
            if (sp.n_miss > 0 and sp.n_hit > 0) {
                if (c.tf_vk_l0_begin_aux(vk) != 0) return error.VkBeginFailed;
                eng.tsRecordUpSet(eng.s_ts_gu_hit, sp.n_hit, 1, true);
                c.tf_vk_l0_dispatch_nb(vk, eng.p_sh_gua, ms.s_sh_gua, &pc_sg, @sizeOf(PcShGua), (eng.MI + 7) / 8, 1, 1);
                c.tf_vk_l0_barrier(vk);
                eng.tsRecordDownSet(eng.s_ts_dn_hit, sp.n_hit, 1);
                c.tf_vk_l0_dispatch_nb(vk, eng.p_gemv, ms.s_sh_down, &pc_sd, @sizeOf(PcQ8), eng.gemvGrid(eng.D), 1, 1);
                if (c.tf_vk_l0_submit_aux(vk) != 0) return error.VkSubmitFailed;

                try eng.ec.runJobs(&eng.r, sp.n_jobs);

                if (c.tf_vk_l0_begin(vk) != 0) return error.VkBeginFailed;
                eng.tsRecordUpSet(eng.s_ts_gu, sp.n_miss, 1, false);
                c.tf_vk_l0_barrier(vk);
                eng.tsRecordDownSet(eng.s_ts_dn, sp.n_miss, 1);
                c.tf_vk_l0_barrier(vk);
            } else {
                if (sp.n_miss > 0) try eng.ec.runJobs(&eng.r, sp.n_jobs);
                if (c.tf_vk_l0_begin(vk) != 0) return error.VkBeginFailed;
                const use_gu = if (sp.n_hit > 0) eng.s_ts_gu_hit else eng.s_ts_gu;
                const use_dn = if (sp.n_hit > 0) eng.s_ts_dn_hit else eng.s_ts_dn;
                const use_n = if (sp.n_hit > 0) sp.n_hit else sp.n_miss;
                eng.tsRecordUpSet(use_gu, use_n, 1, true);
                c.tf_vk_l0_dispatch_nb(vk, eng.p_sh_gua, ms.s_sh_gua, &pc_sg, @sizeOf(PcShGua), (eng.MI + 7) / 8, 1, 1);
                c.tf_vk_l0_barrier(vk);
                eng.tsRecordDownSet(use_dn, use_n, 1);
                c.tf_vk_l0_dispatch_nb(vk, eng.p_gemv, ms.s_sh_down, &pc_sd, @sizeOf(PcQ8), eng.gemvGrid(eng.D), 1, 1);
                c.tf_vk_l0_barrier(vk);
            }
        } else {
            try eng.ec.demand8(&eng.r, 40, eng.b_picks.asU32()[0..eng.TK]);
            if (c.tf_vk_l0_begin(vk) != 0) return error.VkBeginFailed;
            if (eng.ts_on) {
                eng.tsFillUnionSingle();
                eng.tsRecordUp(eng.TK, 1);
            } else {
                const pc_gus: PcMoeGus = .{ .slots = eng.TK, .n = eng.MI, .k = eng.D, .w_stride = eng.ec.w_stride, .s_stride = eng.ec.s_stride, .up_w_off = eng.ec.gate_w, .up_s_off = eng.ec.gate_s, .half_slots = eng.ec.half_slots };
                c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_MOE_GATE_UP_SILU, eng.s_moe_gus, &pc_gus, @sizeOf(PcMoeGus), (eng.MI + 1) / 2, eng.TK, 1);
            }
            c.tf_vk_l0_dispatch_nb(vk, eng.p_sh_gua, ms.s_sh_gua, &pc_sg, @sizeOf(PcShGua), (eng.MI + 7) / 8, 1, 1);
            c.tf_vk_l0_barrier(vk);
            if (eng.ts_on) {
                eng.tsRecordDown(@intCast(eng.mc.layers), eng.TK, 1);
            } else {
                const pc_md2: PcMoe = .{ .slots = eng.TK, .n = eng.D, .k = eng.MI, .repeat = 1, .w_stride = eng.ec.w_stride, .s_stride = eng.ec.s_stride, .w_off = eng.ec.gate_w + eng.ec.up_w, .s_off = eng.ec.gate_s + eng.ec.up_s, .half_slots = eng.ec.half_slots };
                c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_MOE_NVFP4, eng.s_moe_down, &pc_md2, @sizeOf(PcMoe), (eng.D + 3) / 4, eng.TK, 1);
            }
            c.tf_vk_l0_dispatch_nb(vk, eng.p_gemv, ms.s_sh_down, &pc_sd, @sizeOf(PcQ8), eng.gemvGrid(eng.D), 1, 1);
            c.tf_vk_l0_barrier(vk);
        }

        const pc_cb: PcComb = .{ .hidden = eng.D, .topk = eng.TK };
        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_MOE_COMBINE, eng.s_combine, &pc_cb, @sizeOf(PcComb), eng.D / 128, 1, 1);
        // Fused MTP MLP writeback + final HC norm (eliminates VK_PIPE_WRITEBACK + barrier + b_mtp_h round-trip!).
        const pc_fn: PcWbNormM2 = .{ .hidden = eng.D, .streams = eng.S, .do_wb = 1, .round_hf = 1, .eps = eng.mc.eps, .inj_stride = INJ_STRIDE_B / 2 };
        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_HC_WB_NORM_M2, fn_set, &pc_fn, @sizeOf(PcWbNormM2), eng.S, 1, 1);
        _ = wb_set;
        const pc_fd: PcQ8 = .{ .n = eng.LR, .k = eng.W, .out_off = 0, .act = 1, .streams = eng.S };
        c.tf_vk_l0_dispatch(vk, eng.p_gemv_sn, ms.s_final_down, &pc_fd, @sizeOf(PcQ8), (eng.LR + 3) / 4, 1, 1);
        const pc_fu: PcUpMix = .{ .hidden = eng.D, .streams = eng.S, .k = eng.LR };
        c.tf_vk_l0_dispatch(vk, eng.p_hc_up, ms.s_final_up, &pc_fu, @sizeOf(PcUpMix), (eng.D + 3) / 4, 1, 1);

        // Adaptive vocab-shortlist for speculative draft ONLY: 100% exact final output (stepPair always verifies
        // with full VOCAB), auto-expands to full VOCAB if >= 3 rejected tokens had id >= mtp_vocab_cfg (e.g. CJK).
        const draft_v: u32 = if (eng.mtp_vocab_cfg > 0 and eng.mtp_vocab_cfg < eng.VOCAB and eng.mtp_hi_misses < 6)
            eng.mtp_vocab_cfg
        else
            eng.VOCAB;
        const pc_lm: PcQ8 = .{ .n = draft_v, .k = eng.D, .out_off = 0, .act = 0, .streams = eng.S };
        c.tf_vk_l0_dispatch(vk, eng.p_lm, ms.s_lm_head, &pc_lm, @sizeOf(PcQ8), eng.lmGrid(draft_v), 1, 1);
        const pc_am: PcArgmax = .{ .vocab = draft_v };
        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_ARGMAX_P1, eng.s_argmax_p1, &pc_am, @sizeOf(PcArgmax), 256, 1, 1);
        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_ARGMAX_P2, eng.s_argmax_p2, &pc_am, 0, 1, 1, 1);
        if (c.tf_vk_l0_submit_wait(vk) != 0) return error.VkSubmitFailed;
        const am_out = eng.b_am_out.asU32();
        if (am_out[1] != 0) return error.NonfiniteLogit;
        eng.last_draft_margin = @bitCast(am_out[2]);
        return am_out[0];
    }

    /// Speculatively chains Layer-40 MTP MoE + final HC + shortlist lm_head + argmax inside the same submit!
    /// Eliminates the second submit+wait and host sync whenever all 8 Layer-40 experts are resident (~98% of steps).
    fn recordChainMtp40(eng: *VkQwen4Engine, ms: MtpSets, is_t1: bool) void {
        const vk = eng.vk;
        const ibuf = eng.b_ind_chain.id;
        const draft_v: u32 = if (eng.mtp_vocab_cfg > 0 and eng.mtp_vocab_cfg < eng.VOCAB and eng.mtp_hi_misses < 6)
            eng.mtp_vocab_cfg
        else
            eng.VOCAB;
        const fn_set = if (is_t1) ms.s_final_norm_t1 else ms.s_final_norm;

        const pc_cp: PcChainPlanM2 = .{
            .layer = 40,
            .slot = 0,
            .topk = eng.TK,
            .pick_stride = PICKS_STRIDE_B / 4,
            .D = eng.D,
            .MI = eng.MI,
            .S = eng.S,
            .LR = eng.LR,
            .CH = eng.CH,
            .VH = eng.VH,
            .NQ = eng.NQ,
            .NKV = eng.NKV,
            .NE = eng.NE,
            .gdn_proj_gx = eng.gemvGrid(eng.D),
            .qsa_qkv_gx = eng.lmGrid(draft_v),
            .rot_in = eng.ts_rot_in,
            .rot_mid = eng.ts_rot_mid,
        };
        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_TS_CHAIN_PLAN_M2, eng.s_chain_plan, &pc_cp, @sizeOf(PcChainPlanM2), 1, 1, 1);
        c.tf_vk_l0_barrier_ind(vk);

        const pc_ri: PcTsRot = .{ .len = eng.D, .n = eng.ts_rot_in, .inv_sqrt_n = 1.0 / @sqrt(@as(f32, @floatFromInt(eng.ts_rot_in))) };
        c.tf_vk_l0_dispatch_ind(vk, c.VK_PIPE_TS_ROT_BF16, eng.s_ts_rot_in, &pc_ri, @sizeOf(PcTsRot), ibuf, 0 * 16);
        const pc_gu: PcTsM2 = .{ .n_uniq = 16, .topk = eng.TK, .n = eng.MI, .k = eng.D };
        c.tf_vk_l0_dispatch_ind_nb(vk, c.VK_PIPE_TS_GATE_UP_M2, eng.s_ts_gu_chain[0], &pc_gu, @sizeOf(PcTsM2), ibuf, 1 * 16);
        const pc_sg: PcShGua = .{ .n = eng.MI, .k = eng.D };
        c.tf_vk_l0_dispatch_ind_nb(vk, eng.p_sh_gua, ms.s_sh_gua, &pc_sg, @sizeOf(PcShGua), ibuf, 2 * 16);
        c.tf_vk_l0_barrier(vk);
        const pc_rm: PcTsRot = .{ .len = eng.MI, .n = eng.ts_rot_mid, .inv_sqrt_n = 1.0 / @sqrt(@as(f32, @floatFromInt(eng.ts_rot_mid))) };
        c.tf_vk_l0_dispatch_ind(vk, c.VK_PIPE_TS_ROT_F32, eng.s_ts_rot_mid, &pc_rm, @sizeOf(PcTsRot), ibuf, 3 * 16);
        const pc_dn: PcTsM2 = .{ .n_uniq = 16, .topk = eng.TK, .n = eng.D, .k = eng.MI };
        c.tf_vk_l0_dispatch_ind_nb(vk, c.VK_PIPE_TS_DOWN_M2, eng.s_ts_dn_chain[0], &pc_dn, @sizeOf(PcTsM2), ibuf, 4 * 16);
        const pc_sd: PcQ8 = .{ .n = eng.D, .k = eng.MI, .out_off = 0, .act = 0, .streams = eng.S };
        c.tf_vk_l0_dispatch_ind_nb(vk, eng.p_gemv, ms.s_sh_down, &pc_sd, @sizeOf(PcQ8), ibuf, 5 * 16);
        c.tf_vk_l0_barrier(vk);
        const pc_cb: PcComb = .{ .hidden = eng.D, .topk = eng.TK };
        c.tf_vk_l0_dispatch_ind(vk, c.VK_PIPE_MOE_COMBINE, eng.s_combine, &pc_cb, @sizeOf(PcComb), ibuf, 6 * 16);
        const pc_fn: PcWbNormM2 = .{ .hidden = eng.D, .streams = eng.S, .do_wb = 1, .round_hf = 1, .eps = eng.mc.eps, .inj_stride = INJ_STRIDE_B / 2 };
        c.tf_vk_l0_dispatch_ind(vk, c.VK_PIPE_HC_WB_NORM_M2, fn_set, &pc_fn, @sizeOf(PcWbNormM2), ibuf, 7 * 16);
        const pc_fd: PcQ8 = .{ .n = eng.LR, .k = eng.W, .out_off = 0, .act = 1, .streams = eng.S };
        c.tf_vk_l0_dispatch_ind(vk, eng.p_gemv_sn, ms.s_final_down, &pc_fd, @sizeOf(PcQ8), ibuf, 8 * 16);
        const pc_fu: PcUpMix = .{ .hidden = eng.D, .streams = eng.S, .k = eng.LR };
        c.tf_vk_l0_dispatch_ind(vk, eng.p_hc_up, ms.s_final_up, &pc_fu, @sizeOf(PcUpMix), ibuf, 9 * 16);
        const pc_lm: PcQ8 = .{ .n = draft_v, .k = eng.D, .out_off = 0, .act = 0, .streams = eng.S };
        c.tf_vk_l0_dispatch_ind(vk, eng.p_lm, ms.s_lm_head, &pc_lm, @sizeOf(PcQ8), ibuf, 10 * 16);
        const pc_am: PcArgmax = .{ .vocab = draft_v };
        c.tf_vk_l0_dispatch_ind(vk, c.VK_PIPE_ARGMAX_P1, eng.s_argmax_p1, &pc_am, @sizeOf(PcArgmax), ibuf, 11 * 16);
        c.tf_vk_l0_dispatch_ind(vk, c.VK_PIPE_ARGMAX_P2, eng.s_argmax_p2, &pc_am, 0, ibuf, 12 * 16);
    }

    fn checkChainMtp40(eng: *VkQwen4Engine) !?u32 {
        const ind = eng.b_ind_chain.asU32();
        const ok_u = ind[76];
        if (ok_u == 0) return null;
        eng.ec.ageHeat(40);
        for (0..ok_u) |ui| {
            const packed_e = ind[80 + ui];
            const eid = packed_e & 0xffff;
            const key = 40 * 256 + eid;
            const pslot = eng.ec.key_to_slot[key];
            if (pslot >= 0) eng.ec.touchLru(pslot);
            eng.ec.bumpHeat(40, key);
            eng.ec.heat_total[key] +|= 1;
            eng.ec.hits += 1;
        }
        const am_out = eng.b_am_out.asU32();
        if (am_out[1] != 0) return error.NonfiniteLogit;
        eng.last_draft_margin = @bitCast(am_out[2]);
        return am_out[0];
    }

    /// Fused M=2 MTP run on arbitrary main-model hidden slots (slot0 -> absorb, slot1 -> absorb or draft):
    /// reads fc_emb, fc_hid, attn_hc, qkv ONCE for both tokens and removes 1 full submit+wait!
    pub fn mtpRunPairSlots(eng: *VkQwen4Engine, slot0: u32, tok0: u32, slot1: u32, tok1: u32, do_draft: bool) !u32 {
        const ms = eng.mtp orelse return 0;
        if (ms.s_fc_hid_mb < 0) {
            try eng.mtpAbsorb(slot0, tok0);
            if (do_draft) return try eng.mtpDraft(slot1, tok1);
            try eng.mtpAbsorb(slot1, tok1);
            return 0;
        }
        if (eng.mtp_pos + 1 >= eng.MAX_CTX) return error.ContextOverflow;
        const st_on = stepTimingOn();
        const mt_t0: u64 = if (st_on and do_draft) nowNs() else 0;
        const D2: usize = @as(usize, eng.D) * 2;
        const raw0 = try eng.ec.lookupEmbCached(&eng.r, tok0, D2, ms.b_emb.ptr[0..D2]);
        if (raw0.ptr != ms.b_emb.ptr) @memcpy(ms.b_emb.ptr[0..D2], raw0);
        const raw1 = try eng.ec.lookupEmbCached(&eng.r, tok1, D2, ms.b_emb.ptr[D2..][0..D2]);
        if (raw1.ptr != ms.b_emb.ptr + D2) @memcpy(ms.b_emb.ptr[D2..][0..D2], raw1);

        const vk = eng.vk;
        if (c.tf_vk_l0_begin(vk) != 0) return error.VkBeginFailed;
        const pc_pn: PcMtpPreNorm = .{ .hidden = eng.D, .wide = eng.W, .eps = eng.mc.eps };
        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_MTP_PRE_NORM, mtpPreSet(ms, slot0, false), &pc_pn, @sizeOf(PcMtpPreNorm), 2, 1, 1);
        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_MTP_PRE_NORM, mtpPreSet(ms, slot1, true), &pc_pn, @sizeOf(PcMtpPreNorm), 2, 1, 1);
        c.tf_vk_l0_barrier(vk);

        const pc_fce: PcQ8M2 = .{ .n = eng.D, .k = eng.D, .out_off = 0, .act = 0, .streams = eng.S, .y_stride = eng.D };
        c.tf_vk_l0_dispatch_nb(vk, eng.p_gemv_m2, ms.s_fc_emb_m2, &pc_fce, @sizeOf(PcQ8M2), eng.gemvGrid(eng.D), 1, 1);
        const pc_fh: PcQ4SnMb = .{ .n = eng.D, .k = eng.D, .out_off = 0, .act = 0, .streams = eng.S, .y_stride = eng.D, .n_tok = 8 };
        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_Q4_GEMV_SN_MB, ms.s_fc_hid_mb, &pc_fh, @sizeOf(PcQ4SnMb), (eng.D + 3) / 4, 2, 1);
        c.tf_vk_l0_barrier(vk);
        const pc_af: PcMtpAddFe = .{ .hidden = eng.D };
        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_MTP_ADD_FE, ms.s_add_fe, &pc_af, @sizeOf(PcMtpAddFe), eng.D / 128, eng.S, 1);
        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_MTP_ADD_FE, ms.s_add_fe_t1, &pc_af, @sizeOf(PcMtpAddFe), eng.D / 128, eng.S, 1);
        c.tf_vk_l0_barrier(vk);

        const pc_an: PcWbNormM2 = .{ .hidden = eng.D, .streams = eng.S, .do_wb = 0, .round_hf = 1, .eps = eng.mc.eps, .inj_stride = INJ_STRIDE_B / 2 };
        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_HC_WB_NORM_M2, ms.s_attn_norm, &pc_an, @sizeOf(PcWbNormM2), eng.S, 2, 1);
        const pc_ad: PcQ8M2 = .{ .n = eng.LR, .k = eng.W, .out_off = 0, .act = 1, .streams = eng.S, .y_stride = eng.LR };
        c.tf_vk_l0_dispatch_nb(vk, eng.p_gemv_sn_m2, ms.s_attn_down_m2, &pc_ad, @sizeOf(PcQ8M2), eng.snM2Grid(eng.LR), 1, 1);
        const pc_ai: PcBf16M2 = .{ .n = eng.S, .k = eng.W, .act = 2, .streams = eng.S, .y_stride = INJ_STRIDE_B / 2 };
        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_BF16_GEMV_M2, ms.s_attn_inj, &pc_ai, @sizeOf(PcBf16M2), eng.S, 1, 1);
        c.tf_vk_l0_barrier(vk);
        const pc_au: PcUpMix = .{ .hidden = eng.D, .streams = eng.S, .k = eng.LR };
        c.tf_vk_l0_dispatch(vk, eng.p_hc_up_m2, ms.s_attn_up_m2, &pc_au, @sizeOf(PcUpMix), (eng.D + 3) / 4, 1, 1);

        const pc_qkv: PcQ8M2 = .{ .n = eng.QSA_PW, .k = eng.D, .out_off = 0, .act = 0, .streams = eng.S, .y_stride = eng.QSA_PW };
        c.tf_vk_l0_dispatch(vk, eng.p_gemv_m2, ms.s_qkv_m2, &pc_qkv, @sizeOf(PcQ8M2), eng.gemvGrid(eng.QSA_PW), 1, 1);
        const pc_qp: PcQsaPrepMb = .{ .nq = eng.NQ, .nkv = eng.NKV, .hd = eng.HD, .rd = eng.RD, .pos0 = eng.mtp_pos, .n_tok = 2, .qsa_pw = eng.QSA_PW, .eps = eng.mc.eps, .log2base = eng.log2_theta, .tok_off = 0 };
        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_QSA_PREP_MB, ms.s_qsa_prep_m2, &pc_qp, @sizeOf(PcQsaPrepMb), eng.NQ + eng.NKV, 2, 1);

        if (!do_draft) {
            if (c.tf_vk_l0_submit_wait(vk) != 0) return error.VkSubmitFailed;
            eng.mtp_pos += 2;
            return 0;
        }

        // Only tok1 needs attention, MLP, router, and LM head to produce the next draft token!
        const pc_qa: PcQsaAttn = .{ .nq = eng.NQ, .nkv = eng.NKV, .hd = eng.HD, .ntok = eng.mtp_pos + 2, .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(eng.HD))) };
        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_QSA_ATTN, ms.s_qsa_attn_t1, &pc_qa, @sizeOf(PcQsaAttn), eng.NQ, 1, 1);
        const pc_wo: PcQ8 = .{ .n = eng.D, .k = eng.NQ * eng.HD, .out_off = 0, .act = 0, .streams = eng.S };
        c.tf_vk_l0_dispatch(vk, eng.p_gemv, ms.s_wout, &pc_wo, @sizeOf(PcQ8), eng.gemvGrid(eng.D), 1, 1);
        const pc_mn: PcWbNormM2 = .{ .hidden = eng.D, .streams = eng.S, .do_wb = 1, .round_hf = 1, .eps = eng.mc.eps, .inj_stride = INJ_STRIDE_B / 2 };
        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_HC_WB_NORM_M2, ms.s_mlp_wbnorm_t1, &pc_mn, @sizeOf(PcWbNormM2), eng.S, 1, 1);
        const pc_md: PcQ8 = .{ .n = eng.LR, .k = eng.W, .out_off = 0, .act = 1, .streams = eng.S };
        c.tf_vk_l0_dispatch_nb(vk, eng.p_gemv_sn, ms.s_mlp_down, &pc_md, @sizeOf(PcQ8), (eng.LR + 3) / 4, 1, 1);
        const pc_mi: PcBf16M2 = .{ .n = eng.S, .k = eng.W, .act = 2, .streams = eng.S, .y_stride = INJ_STRIDE_B / 2 };
        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_BF16_GEMV_M2, ms.s_mlp_inj, &pc_mi, @sizeOf(PcBf16M2), eng.S, 1, 1);
        c.tf_vk_l0_barrier(vk);
        const pc_mu: PcUpMix = .{ .hidden = eng.D, .streams = eng.S, .k = eng.LR };
        c.tf_vk_l0_dispatch(vk, eng.p_hc_up, ms.s_mlp_up, &pc_mu, @sizeOf(PcUpMix), (eng.D + 3) / 4, 1, 1);
        const pc_rl: PcRouterLogits = .{ .k = eng.D, .experts = eng.NE };
        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_ROUTER_LOGITS, ms.s_router_logits, &pc_rl, @sizeOf(PcRouterLogits), (eng.NE + 2) / 2, 1, 1);
        const pc_tk: PcRouteTopk = .{ .experts = eng.NE, .topk = eng.TK, .norm_k = eng.TOPK_NORM_K };
        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_ROUTE_TOPK, eng.s_route_topk, &pc_tk, @sizeOf(PcRouteTopk), 1, 1, 1);

        const can_chain_mtp = eng.ts_on and eng.q4_mode and eng.s_chain_plan >= 0;
        if (can_chain_mtp) eng.recordChainMtp40(ms, true);
        if (c.tf_vk_l0_submit_wait(vk) != 0) return error.VkSubmitFailed;

        var draft_id: u32 = 0;
        if (can_chain_mtp) {
            if (try eng.checkChainMtp40()) |cid| {
                draft_id = cid;
                if (st_on) step_timing.mtp_chain_hits += 1;
            } else {
                draft_id = try eng.mtpFinishDraft(ms, true);
            }
        } else {
            draft_id = try eng.mtpFinishDraft(ms, true);
        }
        eng.mtp_pos += 2;
        if (st_on) {
            step_timing.mtp_ns += nowNs() - mt_t0;
            step_timing.mtp_calls += 1;
        }
        return draft_id;
    }

    pub fn mtpAbsorbAndDraft(eng: *VkQwen4Engine, tok0: u32, tok1: u32) !u32 {
        return try eng.mtpRunPairSlots(0, tok0, 1, tok1, true);
    }

    fn mtpRun(eng: *VkQwen4Engine, pre_set: i32, next_tok: u32, do_draft: bool) !u32 {
        const ms = eng.mtp orelse return 0;
        if (eng.mtp_pos >= eng.MAX_CTX) return error.ContextOverflow;
        const st_on = stepTimingOn();
        const mt_t0: u64 = if (st_on and do_draft) nowNs() else 0;
        const raw_e = try eng.ec.lookupEmbCached(&eng.r, next_tok, eng.D * 2, ms.b_emb.ptr[0 .. eng.D * 2]);
        if (raw_e.ptr != ms.b_emb.ptr) @memcpy(ms.b_emb.ptr[0 .. eng.D * 2], raw_e);

        const vk = eng.vk;
        if (c.tf_vk_l0_begin(vk) != 0) return error.VkBeginFailed;
        eng.recordMtpAbsorb(pre_set);

        if (!do_draft) {
            if (c.tf_vk_l0_submit_wait(vk) != 0) return error.VkSubmitFailed;
            eng.mtp_pos += 1;
            return 0;
        }

        const pc_qa: PcQsaAttn = .{ .nq = eng.NQ, .nkv = eng.NKV, .hd = eng.HD, .ntok = eng.mtp_pos + 1, .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(eng.HD))) };
        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_QSA_ATTN, ms.s_qsa_attn, &pc_qa, @sizeOf(PcQsaAttn), eng.NQ, 1, 1);
        const pc_wo: PcQ8 = .{ .n = eng.D, .k = eng.NQ * eng.HD, .out_off = 0, .act = 0, .streams = eng.S };
        c.tf_vk_l0_dispatch(vk, eng.p_gemv, ms.s_wout, &pc_wo, @sizeOf(PcQ8), eng.gemvGrid(eng.D), 1, 1);
        const pc_mn: PcWbNormM2 = .{ .hidden = eng.D, .streams = eng.S, .do_wb = 1, .round_hf = 1, .eps = eng.mc.eps, .inj_stride = INJ_STRIDE_B / 2 };
        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_HC_WB_NORM_M2, ms.s_mlp_wbnorm, &pc_mn, @sizeOf(PcWbNormM2), eng.S, 1, 1);
        const pc_md: PcQ8 = .{ .n = eng.LR, .k = eng.W, .out_off = 0, .act = 1, .streams = eng.S };
        c.tf_vk_l0_dispatch_nb(vk, eng.p_gemv_sn, ms.s_mlp_down, &pc_md, @sizeOf(PcQ8), (eng.LR + 3) / 4, 1, 1);
        const pc_mi: PcBf16M2 = .{ .n = eng.S, .k = eng.W, .act = 2, .streams = eng.S, .y_stride = INJ_STRIDE_B / 2 };
        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_BF16_GEMV_M2, ms.s_mlp_inj, &pc_mi, @sizeOf(PcBf16M2), eng.S, 1, 1);
        c.tf_vk_l0_barrier(vk);
        const pc_mu: PcUpMix = .{ .hidden = eng.D, .streams = eng.S, .k = eng.LR };
        c.tf_vk_l0_dispatch(vk, eng.p_hc_up, ms.s_mlp_up, &pc_mu, @sizeOf(PcUpMix), (eng.D + 3) / 4, 1, 1);
        const pc_rl: PcRouterLogits = .{ .k = eng.D, .experts = eng.NE };
        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_ROUTER_LOGITS, ms.s_router_logits, &pc_rl, @sizeOf(PcRouterLogits), (eng.NE + 2) / 2, 1, 1);
        const pc_tk: PcRouteTopk = .{ .experts = eng.NE, .topk = eng.TK, .norm_k = eng.TOPK_NORM_K };
        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_ROUTE_TOPK, eng.s_route_topk, &pc_tk, @sizeOf(PcRouteTopk), 1, 1, 1);

        const can_chain_mtp = eng.ts_on and eng.q4_mode and eng.s_chain_plan >= 0;
        if (can_chain_mtp) eng.recordChainMtp40(ms, false);
        if (c.tf_vk_l0_submit_wait(vk) != 0) return error.VkSubmitFailed;

        var draft_id: u32 = 0;
        if (can_chain_mtp) {
            if (try eng.checkChainMtp40()) |cid| {
                draft_id = cid;
                if (st_on) step_timing.mtp_chain_hits += 1;
            } else {
                draft_id = try eng.mtpFinishDraft(ms, false);
            }
        } else {
            draft_id = try eng.mtpFinishDraft(ms, false);
        }
        eng.mtp_pos += 1;
        if (st_on) {
            step_timing.mtp_ns += nowNs() - mt_t0;
            step_timing.mtp_calls += 1;
        }
        return draft_id;
    }

    pub fn mtpAbsorb(eng: *VkQwen4Engine, stream_idx: u32, next_tok: u32) !void {
        const ms = eng.mtp orelse return;
        _ = try eng.mtpRun(mtpPreSet(ms, stream_idx, false), next_tok, false);
    }

    pub fn mtpAbsorbSaved(eng: *VkQwen4Engine, next_tok: u32) !void {
        const ms = eng.mtp orelse return;
        _ = try eng.mtpRun(ms.s_pre_norm_saved, next_tok, false);
    }

    pub fn mtpDraft(eng: *VkQwen4Engine, stream_idx: u32, next_tok: u32) !u32 {
        const ms = eng.mtp orelse return 0;
        return try eng.mtpRun(mtpPreSet(ms, stream_idx, false), next_tok, true);
    }

    /// Chained autoregressive MTP draft from the previous MTP output hidden state (for measuring/running M=3/M=4!).
    /// Restores mtp_pos after drafting if restore_pos is true (non-destructive probe mode).
    pub fn mtpDraftSelf(eng: *VkQwen4Engine, from_t1: bool, next_tok: u32, restore_pos: bool) !u32 {
        const ms = eng.mtp orelse return 0;
        const saved_pos = eng.mtp_pos;
        const tok = try eng.mtpRun(if (from_t1) ms.s_pre_norm_self1 else ms.s_pre_norm_self0, next_tok, true);
        if (restore_pos) eng.mtp_pos = saved_pos;
        return tok;
    }
};
