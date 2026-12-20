const std = @import("std");
const tok = @import("tokenizer");
const template = @import("template");
const engine_mod = @import("vk_engine.zig");
const think_template = @import("think_template.zig");
const perf = @import("perf_runtime.zig");

threadlocal var tls_anchor: u8 align(64) = 0;
var stopped = std.atomic.Value(bool).init(false);
var cached_engine: ?*engine_mod.VkQwen4Engine = null;
var cached_load_sig: u64 = 0;

/// Load-time settings the cached-engine check below does not otherwise compare: the expert pack, the Heretic
/// edit and the expert count. A change in any of them needs a fresh engine (e.g. a settings toggle in the app).
fn loadSig() u64 {
    const names = [_][*:0]const u8{ "TF_VK_TS_PACK", "TF_VK_HERETIC_EDIT", "TF_VK_HERETIC_EXPERTS_ONLY", "TF_VK_HERETIC_SCALE", "TF_VK_TOPK", "TF_VK_TOPK_NORM_K", "TRITSPEED_TOPK_NORM_K" };
    var h = std.hash.Wyhash.init(0x7f5c);
    for (names) |n| {
        if (std.c.getenv(n)) |v| {
            h.update(&[_]u8{1});
            h.update(std.mem.span(v));
        } else h.update(&[_]u8{0});
        h.update(&[_]u8{0xff});
    }
    return h.final();
}
var live_stats: perf.LiveStats = .{};
/// Largest window the app may ask for (TF_VK_MAX_CTX). KV cache: 11 attention layers x 2 KV heads x 256 x 2 (K, V) x f16.
const MAX_CTX_LIMIT: u32 = 32768;
const KV_BYTES_PER_TOKEN: u32 = 11 * 2 * 256 * 2 * 2;
var prompt_total: u32 = 0;

const Callback = *const fn (?*anyopaque, [*]const u8, usize) callconv(.c) void;

fn nowNs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

const RenderedPrompt = struct {
    s: []u8,
    spans: []template.Span,
    effort: think_template.ReasoningEffort,
    fn deinit(p: *RenderedPrompt, a: std.mem.Allocator) void {
        a.free(p.s);
        a.free(p.spans);
    }
};

fn renderMessages(a: std.mem.Allocator, io: std.Io, dir: []const u8, json: []const u8) !RenderedPrompt {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const temp = arena.allocator();
    const text = blk: {
        for ([_][]const u8{ "chat_template.jinja", "tokenizer-compat/chat_template.jinja" }) |name| {
            const path = try std.fs.path.join(temp, &.{ dir, name });
            if (std.Io.Dir.cwd().readFileAlloc(io, path, temp, .limited(16 << 20))) |v| break :blk v else |_| {}
        }
        return error.NoChatTemplate;
    };
    const config_path = try std.fs.path.join(temp, &.{ dir, "tokenizer_config.json" });
    const config = try std.Io.Dir.cwd().readFileAlloc(io, config_path, temp, .limited(16 << 20));
    const effort = think_template.ReasoningEffort.fromEnv();
    const rendered = try think_template.renderWithEffort(a, text, config, json, effort);
    return .{ .s = rendered.s, .spans = rendered.spans, .effort = rendered.effort };
}

export fn tf_chat_stop() void {
    stopped.store(true, .release);
}

export fn tf_vk_chat_stop() void {
    stopped.store(true, .release);
}

export fn tf_vk_chat_set_pace(tps: f32) void {
    perf.setGlobalPace(tps);
}

export fn tf_vk_chat_stats(out: ?*perf.TfStats) void {
    if (out) |dst| {
        dst.* = live_stats.load();
    }
}

/// Engine capabilities as JSON (app handoff section 4.2). Returns the length written, or -1 if it does not fit.
export fn tf_vk_caps(model: [*:0]const u8, out: [*]u8, cap: usize) c_int {
    _ = model;
    var buf: [256]u8 = undefined;
    const s = std.fmt.bufPrint(&buf, "{{\"vision\":false,\"image_max_pixels\":1003520,\"image_multiple\":32,\"max_ctx_limit\":{d},\"kv_bytes_per_token\":{d},\"vision_weight_bytes\":893142496}}", .{ MAX_CTX_LIMIT, KV_BYTES_PER_TOKEN }) catch return -1;
    if (s.len > cap) return -1;
    @memcpy(out[0..s.len], s);
    return @intCast(s.len);
}

/// Exact prompt length the engine would build for these messages (template, thinking setting from the
/// environment). Tokenizer only, no GPU; safe while a generation runs. Negative on error.
export fn tf_vk_count_tokens(model: [*:0]const u8, messages: [*]const u8, len: usize) i64 {
    const a = std.heap.c_allocator;
    var threaded = std.Io.Threaded.init(a, .{});
    defer threaded.deinit();
    const io = threaded.io();
    var prompt = renderMessages(a, io, std.mem.span(model), messages[0..len]) catch return -2;
    defer prompt.deinit(a);
    var tokenizer = tok.loadTokenizer(io, a, std.mem.span(model)) catch return -3;
    defer tokenizer.deinit();
    const ids = (if (prompt.spans.len == 0) tokenizer.encode(a, prompt.s) else tokenizer.encodeMasked(a, prompt.s, prompt.spans)) catch return -4;
    defer a.free(ids);
    return @intCast(ids.len);
}

export fn tf_chat_generate(model: [*:0]const u8, prompt: [*]const u8, len: usize, callback: Callback, ctx: ?*anyopaque) c_int {
    return generateEntry(model, prompt[0..len], &.{}, false, callback, ctx, false);
}

export fn tf_chat_generate_messages(model: [*:0]const u8, messages: [*]const u8, len: usize, callback: Callback, ctx: ?*anyopaque) c_int {
    return generateMessagesEntry(model, messages, len, callback, ctx, false);
}

export fn tf_vk_chat_generate_messages(model: [*:0]const u8, messages: [*]const u8, len: usize, callback: Callback, ctx: ?*anyopaque) c_int {
    return generateMessagesEntry(model, messages, len, callback, ctx, true);
}

fn generateMessagesEntry(model: [*:0]const u8, messages: [*]const u8, len: usize, callback: Callback, ctx: ?*anyopaque, silent_on_vk_fail: bool) c_int {
    const a = std.heap.c_allocator;
    var threaded = std.Io.Threaded.init(a, .{});
    defer threaded.deinit();
    var prompt = renderMessages(a, threaded.io(), std.mem.span(model), messages[0..len]) catch |err| {
        const name = @errorName(err);
        std.debug.print("VK_CHAT_TEMPLATE_ERROR {s}\n", .{name});
        if (!silent_on_vk_fail) callback(ctx, name.ptr, name.len);
        return 1;
    };
    defer prompt.deinit(a);
    return generateEntry(model, prompt.s, prompt.spans, prompt.effort.enabled(), callback, ctx, silent_on_vk_fail);
}

fn generateEntry(model: [*:0]const u8, prompt: []const u8, spans: []const template.Span, thinking_enabled: bool, callback: Callback, ctx: ?*anyopaque, silent_on_vk_fail: bool) c_int {
    // Clear the previous reply's stats so pollers never show its numbers while this one loads.
    prompt_total = 0;
    live_stats.store(.{ .pace_tps = perf.getGlobalPace() });
    const tls: *volatile u8 = &tls_anchor;
    tls.* = 1;
    stopped.store(false, .release);
    run(std.mem.span(model), prompt, spans, thinking_enabled, callback, ctx) catch |err| {
        const name = @errorName(err);
        std.debug.print("VK_CHAT_ERROR {s}\n", .{name});
        if (cached_engine) |existing| {
            if (err == error.HmxGemmFailed or err == error.VkSubmitFailed or err == error.VkBeginFailed) {
                existing.deinit();
                cached_engine = null;
            } else {
                existing.stepped_len = 0;
                existing.reset();
            }
        }
        if (silent_on_vk_fail and (err == error.VkOpenFailed or err == error.VkAllocFailed)) return -2;
        callback(ctx, name.ptr, name.len);
        return 1;
    };
    return 0;
}

fn run(model: []const u8, prompt: []const u8, spans: []const template.Span, thinking_enabled: bool, callback: Callback, ctx: ?*anyopaque) !void {
    const a = std.heap.c_allocator;
    var threaded = std.Io.Threaded.init(a, .{});
    defer threaded.deinit();
    const io = threaded.io();

    var tokenizer = try tok.loadTokenizer(io, a, model);
    defer tokenizer.deinit();
    const ids = if (spans.len == 0) try tokenizer.encode(a, prompt) else try tokenizer.encodeMasked(a, prompt, spans);
    defer a.free(ids);
    const want_max_ctx: u32 = blk: {
        if (std.c.getenv("TF_VK_MAX_CTX")) |v| {
            const parsed = std.fmt.parseInt(u32, std.mem.span(v), 10) catch 2048;
            break :blk @max(@as(u32, 256), @min(MAX_CTX_LIMIT, parsed));
        }
        break :blk 2048;
    };
    const prompt_cap: usize = @as(usize, want_max_ctx) -| 256;
    if (ids.len == 0 or ids.len > prompt_cap) return error.PromptTooLong;

    // TF_VK_PACE_TPS: decode pace cap for command-line runs (the app sets it with tf_vk_chat_set_pace).
    if (std.c.getenv("TF_VK_PACE_TPS")) |v| perf.setGlobalPace(std.fmt.parseFloat(f32, std.mem.span(v)) catch 0);
    const max_tokens_req: usize = if (std.c.getenv("TF_VK_CHAT_MAX_TOKENS")) |v|
        try std.fmt.parseInt(usize, std.mem.span(v), 10)
    else if (std.c.getenv("TF_CPU_CHAT_MAX_TOKENS")) |v|
        try std.fmt.parseInt(usize, std.mem.span(v), 10)
    else
        256;
    if (max_tokens_req == 0 or max_tokens_req > 2048) return error.InvalidSteps;
    const ctx_room: usize = if (@as(usize, want_max_ctx) > ids.len + 2) @as(usize, want_max_ctx) - ids.len - 2 else 1;
    const max_tokens: usize = @min(max_tokens_req, ctx_room);

    const want_exp_bits: u8 = engine_mod.envExpBits();
    const want_hmx: bool = engine_mod.envHmxPrefill();
    const want_chunk: u32 = engine_mod.envPrefillChunk();
    const want_cache_mb: ?usize = engine_mod.envCacheMb();
    const want_mtp_allowed: bool = engine_mod.envMtpAllowed();
    const want_pin_pct: u32 = engine_mod.envPinPct();
    const want_load_sig: u64 = loadSig();
    const t_load0 = nowNs();
    const eng = blk: {
        if (cached_engine) |existing| {
            if (std.mem.eql(u8, existing.model_dir, model) and
                existing.MAX_CTX == want_max_ctx and
                existing.ec.exp_bits == want_exp_bits and
                existing.want_hmx_prefill == want_hmx and
                existing.want_prefill_chunk == want_chunk and
                existing.want_cache_mb == want_cache_mb and
                existing.want_mtp_allowed == want_mtp_allowed and
                existing.want_pin_pct == want_pin_pct and
                cached_load_sig == want_load_sig)
            {
                break :blk existing;
            }
            existing.deinit();
            cached_engine = null;
        }
        const created = try engine_mod.VkQwen4Engine.open(a, io, model, want_max_ctx);
        cached_engine = created;
        cached_load_sig = want_load_sig;
        break :blk created;
    };
    const t_loaded = nowNs();
    const hits0 = eng.ec.hits;
    const misses0 = eng.ec.misses;
    prompt_total = @intCast(ids.len);
    live_stats.store(.{
        .pace_tps = perf.getGlobalPace(),
        .pinned_slots = @intCast(eng.ec.perm_pinned_count),
        .cache_slots = eng.ec.slots,
        .prompt_tokens_total = prompt_total,
    });

    // Configure DRY repetition sampler from environment (mult=0/unset = off, zero GPU dispatch).
    const dry_cfg = engine_mod.dry.Config.fromEnv(want_max_ctx);
    var dry_breakers: [16]u32 = undefined;
    var n_dry_breakers: usize = 0;
    if (dry_cfg.enabled()) {
        const breaker_strs = [_][]const u8{ "\n", ":", "\"", "*", " :", " \"", " *" };
        for (breaker_strs) |bs| {
            const b_ids = tokenizer.encode(a, bs) catch continue;
            defer a.free(b_ids);
            if (b_ids.len == 1 and n_dry_breakers < dry_breakers.len) {
                var dup = false;
                for (dry_breakers[0..n_dry_breakers]) |prev| {
                    if (prev == b_ids[0]) {
                        dup = true;
                        break;
                    }
                }
                if (!dup) {
                    dry_breakers[n_dry_breakers] = b_ids[0];
                    n_dry_breakers += 1;
                }
            }
        }
    }
    eng.setDryConfig(dry_cfg, dry_breakers[0..n_dry_breakers]);

    // Multi-turn KV/GDN prefix reuse: if the new prompt extends the exact stepped token history,
    // skip reset() and only prefill the new suffix tokens!
    var prefill_start: usize = 0;
    const prev_len: usize = eng.stepped_len;
    const disable_reuse = blk: {
        if (std.c.getenv("TF_VK_DISABLE_PREFIX_REUSE")) |v| break :blk std.mem.span(v).len > 0 and std.mem.span(v)[0] == '1';
        break :blk false;
    };
    if (!disable_reuse and prev_len > 0 and ids.len > prev_len and std.mem.eql(u32, ids[0..prev_len], eng.stepped_ids[0..prev_len]) and (!eng.has_mtp or eng.mtp_pos + 1 == prev_len)) {
        prefill_start = prev_len;
        if (eng.has_mtp) {
            try eng.mtpAbsorbSaved(ids[prefill_start]);
        }
    } else {
        eng.reset();
    }

    const eos_im_end = tokenizer.specialTokenId("<|im_end|>");
    const eos_eot = tokenizer.specialTokenId("<|endoftext|>");
    const isEos = struct {
        fn check(t: u32, e1: ?u32, e2: ?u32) bool {
            if (e1) |v| if (t == v) return true;
            if (e2) |v| if (t == v) return true;
            return false;
        }
    }.check;

    // Optional teacher-forced prefill+decode quality gate: prefill first 128 ids via prefillChunk,
    // then step remaining ids[128..] with want_logits=true and write BF16 logits to TF_VK_TEACHER_LOGITS_OUT.
    if (std.c.getenv("TF_VK_TEACHER_IDS")) |ep_t| {
        if (std.c.getenv("TF_VK_TEACHER_LOGITS_OUT")) |ep_out| {
            var tids: [256]u32 = undefined;
            var tlen: usize = 0;
            var tit = std.mem.splitScalar(u8, std.mem.span(ep_t), ',');
            while (tit.next()) |tok_s| {
                const tr = std.mem.trim(u8, tok_s, " \t\r\n");
                if (tr.len == 0) continue;
                if (tlen < tids.len) {
                    tids[tlen] = std.fmt.parseInt(u32, tr, 10) catch 0;
                    tlen += 1;
                }
            }
            if (tlen >= 130) {
                const pf_n: usize = 128;
                try eng.prefillChunk(tids[0..pf_n], tids[pf_n]);
                const out_path = std.mem.span(ep_out);
                const fd = std.c.open(out_path.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o644));
                if (fd < 0) return error.TeacherOutOpenFailed;
                defer _ = std.c.close(fd);
                var i: usize = pf_n;
                while (i + 1 < tlen) : (i += 2) {
                    _ = try eng.stepPair(tids[i], tids[i + 1], true, true);
                    const bytes = std.mem.sliceAsBytes(eng.b_logits.asU16()[0 .. 2 * eng.VOCAB]);
                    var off: usize = 0;
                    while (off < bytes.len) {
                        const nw = std.c.write(fd, bytes[off..].ptr, bytes.len - off);
                        if (nw <= 0) return error.TeacherOutWriteFailed;
                        off += @intCast(nw);
                    }
                }
                std.debug.print("VK_TEACHER_GATE_DONE prefill={d} eval={d} hmx={d}\n", .{ pf_n, tlen - pf_n, @intFromBool(eng.hmx_prefill) });
                return;
            }
        }
    }

    // Prefill new prompt tokens (2 per pass when MTP is active; skipping lm_head until final token!).
    var next_tok: u32 = 0;
    var last_stream_idx: u32 = 0;
    var draft_tok: u32 = 0;
    var has_draft = false;
    var sha = std.crypto.hash.sha2.Sha256.init(.{});
    const do_sha: bool = blk: {
        if (std.c.getenv("TF_VK_LOGITS_SHA")) |ep| break :blk std.mem.span(ep).len > 0 and std.mem.span(ep)[0] == '1';
        break :blk false;
    };

    // Layer-major chunks (TF_VK_PREFILL_CHUNK) cover every prompt token except the final step, which
    // still goes through stepPair/step below for its logits; the chunk leaves the same state behind.
    const loads_pre = eng.ec.loads;
    var chunked_tokens: usize = 0;
    const chunk_max: usize = eng.prefillChunkTokens();
    var ck_i: usize = prefill_start;
    if (chunk_max > 0 and ids.len > prefill_start) {
        const n_new = ids.len - prefill_start;
        const body = if (eng.has_mtp) 2 * ((n_new - 1) / 2) else n_new - 1;
        const body_end = prefill_start + body;
        while (ck_i < body_end) {
            if (stopped.load(.acquire)) return;
            const n = @min(chunk_max, body_end - ck_i);
            try eng.prefillChunk(ids[ck_i .. ck_i + n], ids[ck_i + n]);
            ck_i += n;
            // Prompt progress for the app's "Reading the file: X of N tokens" line, once per chunk.
            var ps = live_stats.load();
            ps.prompt_tokens_done = @intCast(ck_i);
            ps.prompt_tokens_total = prompt_total;
            live_stats.store(ps);
        }
        chunked_tokens = body;
    }

    if (eng.has_mtp) {
        var i: usize = ck_i;
        while (i < ids.len) {
            if (stopped.load(.acquire)) return;
            if (i + 1 < ids.len) {
                const is_last = (i + 2 == ids.len);
                const pr = try eng.stepPair(ids[i], ids[i + 1], true, is_last);
                try eng.mtpAbsorb(0, ids[i + 1]);
                if (is_last) {
                    next_tok = pr.id1;
                    last_stream_idx = 1;
                    if (do_sha) sha.update(std.mem.sliceAsBytes(eng.b_logits.asU16()[eng.VOCAB .. 2 * eng.VOCAB]));
                } else {
                    try eng.mtpAbsorb(1, ids[i + 2]);
                }
                i += 2;
            } else {
                const pr = try eng.stepPair(ids[i], ids[i], false, true);
                next_tok = pr.id0;
                last_stream_idx = 0;
                if (do_sha) sha.update(std.mem.sliceAsBytes(eng.b_logits.asU16()[0..eng.VOCAB]));
                i += 1;
            }
        }
        if (!isEos(next_tok, eos_im_end, eos_eot) and max_tokens > 1) {
            draft_tok = try eng.mtpDraft(last_stream_idx, next_tok);
            has_draft = true;
        } else {
            eng.mtpSaveLastStreams(last_stream_idx);
        }
    } else {
        for (ids[ck_i..], ck_i..) |pid, i| {
            if (stopped.load(.acquire)) return;
            const is_last = (i + 1 == ids.len);
            next_tok = try eng.step(pid, is_last);
        }
        if (do_sha) sha.update(std.mem.sliceAsBytes(eng.b_logits.asU16()[0..eng.VOCAB]));
    }
    const t_prefilled = nowNs();
    const prefill_toks: u32 = @intCast(ids.len - prefill_start);
    const prefill_ms = (t_prefilled - t_loaded) / 1_000_000;
    const prefill_tps: f64 = if (prefill_ms > 0) @as(f64, @floatFromInt(prefill_toks)) * 1000.0 / @as(f64, @floatFromInt(prefill_ms)) else 0.0;
    std.debug.print("VK_CHAT_PROFILE load_ms={d} prefill_tokens={d} prefix_reused={d} prefill_ms={d} prefill_tps={d:.2} mtp={d} prefill_chunk={d} chunked_tokens={d} prefill_expert_loads={d}\n", .{
        (t_loaded - t_load0) / 1_000_000,
        prefill_toks,
        prefill_start,
        prefill_ms,
        prefill_tps,
        @intFromBool(eng.has_mtp),
        chunk_max,
        chunked_tokens,
        eng.ec.loads - loads_pre,
    });

    var generated: std.ArrayList(u32) = .empty;
    defer generated.deinit(a);
    var stream_dec = think_template.StreamDecoder.init(&tokenizer, thinking_enabled);
    defer stream_dec.deinit(a);
    var pacer: perf.Pacer = .{};

    var t_first: u64 = 0;
    var t_last: u64 = 0;
    var tok_ns: [2049]u64 = undefined;
    var n_tok_ns: usize = 0;
    const acc0 = eng.mtp_accepted;
    const rej0 = eng.mtp_rejected;
    // Thinking split: where </think> lands, and draft acceptance before / after it (VK_THINK_SPLIT).
    const think_end_id = tokenizer.specialTokenId("</think>");
    var think_at: ?usize = null;
    var acc_think: @TypeOf(eng.mtp_accepted) = 0;
    var rej_think: @TypeOf(eng.mtp_rejected) = 0;

    const publishStats = struct {
        fn call(
            gen_count: usize,
            first_ns: u64,
            last_ns: u64,
            pf_toks: u32,
            pf_ms: u64,
            acc_delta: u64,
            rej_delta: u64,
            hits_delta: u64,
            misses_delta: u64,
            tns: []const u64,
            pinned_n: usize,
            slots_n: u32,
        ) void {
            const dec_ms_u: u32 = if (last_ns > first_ns) @intCast(@min((last_ns - first_ns) / 1_000_000, std.math.maxInt(u32))) else 0;
            var f256: f32 = 0.0;
            var l256: f32 = 0.0;
            if (tns.len >= 256) {
                const dt_f = @as(f64, @floatFromInt(tns[255] -| tns[0])) / 1e9;
                if (dt_f > 0) f256 = @floatCast(255.0 / dt_f);
                const dt_l = @as(f64, @floatFromInt(tns[tns.len - 1] -| tns[tns.len - 256])) / 1e9;
                if (dt_l > 0) l256 = @floatCast(255.0 / dt_l);
            }
            live_stats.store(.{
                .generated = @intCast(gen_count),
                .decode_ms = dec_ms_u,
                .prefill_tokens = pf_toks,
                .prefill_ms = @intCast(@min(pf_ms, std.math.maxInt(u32))),
                .mtp_accepted = @intCast(acc_delta),
                .mtp_drafted = @intCast(acc_delta + rej_delta),
                .cache_hits = hits_delta,
                .cache_misses = misses_delta,
                .first256_tps = f256,
                .last256_tps = l256,
                .pace_tps = perf.getGlobalPace(),
                .pinned_slots = @intCast(pinned_n),
                .cache_slots = slots_n,
                .prompt_tokens_done = prompt_total,
                .prompt_tokens_total = prompt_total,
            });
        }
    }.call;

    publishStats(0, 0, 0, prefill_toks, prefill_ms, 0, 0, eng.ec.hits -| hits0, eng.ec.misses -| misses0, tok_ns[0..0], eng.ec.perm_pinned_count, eng.ec.slots);

    if (eng.has_mtp) {
        const spec_m_cfg: u32 = blk_sm: {
            if (!eng.ts_on or !eng.q4_mode or !eng.q4_lm) break :blk_sm 2;
            if (std.c.getenv("TF_VK_SPEC_M")) |v| {
                const parsed = std.fmt.parseInt(u32, std.mem.span(v), 10) catch 2;
                break :blk_sm @max(@as(u32, 2), @min(@as(u32, 4), parsed));
            }
            break :blk_sm 2;
        };
        const ngram_draft: bool = blk_ng: {
            if (std.c.getenv("TF_VK_NGRAM_DRAFT")) |v| {
                const s = std.mem.span(v);
                if (s.len > 0 and s[0] != '0') break :blk_ng true;
            }
            break :blk_ng false;
        };
        const spec_gate2: f32 = blk_g2: {
            if (std.c.getenv("TF_VK_SPEC_GATE2")) |v| {
                break :blk_g2 std.fmt.parseFloat(f32, std.mem.span(v)) catch 0.0;
            }
            break :blk_g2 0.0;
        };
        const spec_gate3: f32 = blk_g3: {
            if (std.c.getenv("TF_VK_SPEC_GATE3")) |v| {
                break :blk_g3 std.fmt.parseFloat(f32, std.mem.span(v)) catch 0.0;
            }
            break :blk_g3 0.0;
        };
        const chain_probe: bool = blk_cp: {
            if (std.c.getenv("TF_VK_CHAIN_PROBE")) |v| {
                const s = std.mem.span(v);
                if (s.len > 0 and s[0] != '0') break :blk_cp true;
            }
            break :blk_cp false;
        };

        if (spec_m_cfg > 2) {
            const ngramFind = struct {
                fn lookup(pmt: []const u32, gen: []const u32, tail: []const u32) ?u32 {
                    if (tail.len < 3) return null;
                    const n_len = @min(@as(usize, 4), tail.len);
                    const pat = tail[tail.len - n_len ..];
                    // Search generated history backwards (most recent match first)
                    if (gen.len > n_len) {
                        var i: usize = gen.len - n_len;
                        while (i > 0) {
                            i -= 1;
                            if (std.mem.eql(u32, gen[i .. i + n_len], pat)) return gen[i + n_len];
                        }
                    }
                    // Search prompt backwards
                    if (pmt.len > n_len) {
                        var i: usize = pmt.len - n_len;
                        while (i > 0) {
                            i -= 1;
                            if (std.mem.eql(u32, pmt[i .. i + n_len], pat)) return pmt[i + n_len];
                        }
                    }
                    return null;
                }
            }.lookup;

            var drafts: [3]u32 = .{ draft_tok, 0, 0 };
            var n_drafts: u32 = if (has_draft and !isEos(draft_tok, eos_im_end, eos_eot)) 1 else 0;
            if (n_drafts == 1 and spec_m_cfg >= 3 and eng.mtp_pos + 2 < eng.MAX_CTX) {
                const saved_mp = eng.mtp_pos;
                const d2 = try eng.mtpDraftSelf(false, drafts[0], false);
                if (!isEos(d2, eos_im_end, eos_eot)) {
                    drafts[1] = d2;
                    n_drafts = 2;
                    if (spec_m_cfg >= 4 and eng.mtp_pos + 1 < eng.MAX_CTX) {
                        const d3 = try eng.mtpDraftSelf(false, d2, false);
                        if (!isEos(d3, eos_im_end, eos_eot)) {
                            drafts[2] = d3;
                            n_drafts = 3;
                        }
                    }
                }
                eng.mtp_pos = saved_mp;
            }

            var spec_steps: u64 = 0;
            var spec_toks_emitted: u64 = 0;
            var accept_hist: [4]u64 = .{ 0, 0, 0, 0 };
            var m_hist: [3]u64 = .{ 0, 0, 0 }; // steps run at n_tok = 2, 3, 4
            var ngram_hits: u64 = 0;
            var spec_mtp_ns: u64 = 0;
            var spec_step_ns: u64 = 0;

            while (generated.items.len < max_tokens) {
                if (stopped.load(.acquire)) break;
                if (isEos(next_tok, eos_im_end, eos_eot)) break;
                if (think_at == null) if (think_end_id) |te| if (std.mem.indexOfScalar(u32, generated.items, te)) |i| {
                    think_at = i;
                    acc_think = eng.mtp_accepted - acc0;
                    rej_think = eng.mtp_rejected - rej0;
                };

                try generated.append(a, next_tok);
                const text0 = try stream_dec.decode(a, generated.items);
                callback(ctx, text0.ptr, text0.len);
                t_last = nowNs();
                if (t_first == 0) t_first = t_last;
                if (n_tok_ns < tok_ns.len) {
                    tok_ns[n_tok_ns] = t_last;
                    n_tok_ns += 1;
                }
                publishStats(generated.items.len, t_first, t_last, prefill_toks, prefill_ms, eng.mtp_accepted - acc0, eng.mtp_rejected - rej0, eng.ec.hits -| hits0, eng.ec.misses -| misses0, tok_ns[0..n_tok_ns], eng.ec.perm_pinned_count, eng.ec.slots);
                if (generated.items.len >= max_tokens) break;
                if (eng.pos + 2 >= eng.MAX_CTX) break;

                const rem_ctx: u32 = @intCast(eng.MAX_CTX - eng.pos - 1);
                const rem_tok: u32 = @intCast(max_tokens - generated.items.len);
                const use_d: u32 = @min(n_drafts, @min(spec_m_cfg - 1, @min(rem_ctx, rem_tok)));
                if (use_d == 0) {
                    const pr = try eng.stepPair(next_tok, next_tok, false, true);
                    if (do_sha) sha.update(std.mem.sliceAsBytes(eng.b_logits.asU16()[0..eng.VOCAB]));
                    next_tok = pr.id0;
                    n_drafts = 0;
                    eng.mtpSaveLastStreams(0);
                    continue;
                }

                const toks_in: [4]u32 = .{ next_tok, drafts[0], drafts[1], drafts[2] };
                const n_tok: u32 = 1 + use_d;
                m_hist[n_tok - 2] += 1;
                const max_acc: u32 = @min(n_tok, rem_tok + 1);
                const t_st0 = nowNs();
                const sr = try eng.stepSpecM(toks_in, n_tok, max_acc, eos_im_end orelse std.math.maxInt(u32), eos_eot orelse std.math.maxInt(u32));
                spec_step_ns += nowNs() - t_st0;
                const k: u32 = sr.accepted; // 1..n_tok
                spec_steps += 1;
                spec_toks_emitted += k;
                accept_hist[k - 1] += 1;

                const logits_all = eng.b_logits.asU16();
                if (do_sha) {
                    for (0..k) |ti| {
                        sha.update(std.mem.sliceAsBytes(logits_all[ti * eng.VOCAB .. (ti + 1) * eng.VOCAB]));
                    }
                }

                for (1..k) |ti| {
                    try generated.append(a, toks_in[ti]);
                    const txt = try stream_dec.decode(a, generated.items);
                    callback(ctx, txt.ptr, txt.len);
                    t_last = nowNs();
                    if (n_tok_ns < tok_ns.len) {
                        tok_ns[n_tok_ns] = t_last;
                        n_tok_ns += 1;
                    }
                }

                next_tok = sr.ids[k - 1];
                const t_mt0 = nowNs();
                if (!isEos(next_tok, eos_im_end, eos_eot) and generated.items.len + 1 < max_tokens) {
                    var d1: u32 = 0;
                    var d1_from_t1 = false;
                    switch (k) {
                        1 => {
                            d1 = try eng.mtpDraft(0, next_tok);
                            d1_from_t1 = false;
                        },
                        2 => {
                            d1 = try eng.mtpRunPairSlots(0, toks_in[1], 1, next_tok, true);
                            d1_from_t1 = true;
                        },
                        3 => {
                            try eng.mtpAbsorb(0, toks_in[1]);
                            d1 = try eng.mtpRunPairSlots(1, toks_in[2], 2, next_tok, true);
                            d1_from_t1 = true;
                        },
                        else => {
                            _ = try eng.mtpRunPairSlots(0, toks_in[1], 1, toks_in[2], false);
                            d1 = try eng.mtpRunPairSlots(2, toks_in[3], 3, next_tok, true);
                            d1_from_t1 = true;
                        },
                    }
                    if (!isEos(d1, eos_im_end, eos_eot)) {
                        drafts[0] = d1;
                        n_drafts = 1;
                        const saved_mp = eng.mtp_pos;
                        var used_ng2 = false;
                        const d1_margin = eng.last_draft_margin;
                        if (spec_m_cfg >= 3 and eng.mtp_pos + 2 < eng.MAX_CTX and d1_margin >= spec_gate2) {
                            var d2: u32 = 0;
                            if (ngram_draft and generated.items.len >= 2) {
                                var tail4 = [4]u32{ generated.items[generated.items.len - 2], generated.items[generated.items.len - 1], next_tok, d1 };
                                if (ngramFind(ids, generated.items, &tail4)) |ng2| {
                                    d2 = ng2;
                                    used_ng2 = true;
                                    ngram_hits += 1;
                                }
                            }
                            if (!used_ng2) d2 = try eng.mtpDraftSelf(d1_from_t1, d1, false);
                            const d2_margin = if (used_ng2) 99.0 else eng.last_draft_margin;
                            if (!isEos(d2, eos_im_end, eos_eot)) {
                                drafts[1] = d2;
                                n_drafts = 2;
                                if (spec_m_cfg >= 4 and eng.mtp_pos + 1 < eng.MAX_CTX and d2_margin >= spec_gate3) {
                                    var d3: u32 = 0;
                                    var used_ng3 = false;
                                    if (ngram_draft and generated.items.len >= 1) {
                                        var tail4b = [4]u32{ generated.items[generated.items.len - 1], next_tok, d1, d2 };
                                        if (ngramFind(ids, generated.items, &tail4b)) |ng3| {
                                            d3 = ng3;
                                            used_ng3 = true;
                                            ngram_hits += 1;
                                        }
                                    }
                                    if (!used_ng3) {
                                        if (used_ng2) {
                                            // Advance MTP through d1 first so d3 sees d1+d2
                                            _ = try eng.mtpDraftSelf(d1_from_t1, d1, false);
                                        }
                                        d3 = try eng.mtpDraftSelf(false, d2, false);
                                    }
                                    if (!isEos(d3, eos_im_end, eos_eot)) {
                                        drafts[2] = d3;
                                        n_drafts = 3;
                                    }
                                }
                            }
                        }
                        eng.mtp_pos = saved_mp;
                    } else {
                        n_drafts = 0;
                    }
                } else {
                    for (1..k) |ti| {
                        try eng.mtpAbsorb(@intCast(ti - 1), toks_in[ti]);
                    }
                    eng.mtpSaveLastStreams(k - 1);
                    n_drafts = 0;
                }
                spec_mtp_ns += nowNs() - t_mt0;

                if (generated.items.len < max_tokens and !isEos(next_tok, eos_im_end, eos_eot)) {
                    pacer.paceAfterEmit(k, &stopped, &perf.global_pace_tps_bits, {}, perf.monotonicNowNs, perf.posixSleepNs);
                }
                t_last = nowNs();
                publishStats(generated.items.len, t_first, t_last, prefill_toks, prefill_ms, eng.mtp_accepted - acc0, eng.mtp_rejected - rej0, eng.ec.hits -| hits0, eng.ec.misses -| misses0, tok_ns[0..n_tok_ns], eng.ec.perm_pinned_count, eng.ec.slots);
            }
            const mean_t: f64 = if (spec_steps > 0) @as(f64, @floatFromInt(spec_toks_emitted)) / @as(f64, @floatFromInt(spec_steps)) else 0.0;
            const st_ms: f64 = if (spec_steps > 0) @as(f64, @floatFromInt(spec_step_ns)) / @as(f64, @floatFromInt(spec_steps)) / 1e6 else 0.0;
            const mt_ms: f64 = if (spec_steps > 0) @as(f64, @floatFromInt(spec_mtp_ns)) / @as(f64, @floatFromInt(spec_steps)) / 1e6 else 0.0;
            std.debug.print("VK_SPEC_M m={d} steps={d} mean_tok_per_step={d:.2} m_hist=[{d},{d},{d}] accept_hist=[{d},{d},{d},{d}] ngram_hits={d} step_ms={d:.1} mtp_ms={d:.1}\n", .{
                spec_m_cfg, spec_steps, mean_t, m_hist[0], m_hist[1], m_hist[2], accept_hist[0], accept_hist[1], accept_hist[2], accept_hist[3], ngram_hits, st_ms, mt_ms,
            });
        } else {
        var chain_d2: u32 = 0;
        var has_d2: bool = false;
        var chain_d2_hit: u64 = 0;
        var chain_d2_tot: u64 = 0;
        while (generated.items.len < max_tokens) {
            if (stopped.load(.acquire)) break;
            if (isEos(next_tok, eos_im_end, eos_eot)) break;
            if (think_at == null) if (think_end_id) |te| if (std.mem.indexOfScalar(u32, generated.items, te)) |i| {
                think_at = i;
                acc_think = eng.mtp_accepted - acc0;
                rej_think = eng.mtp_rejected - rej0;
            };

            try generated.append(a, next_tok);
            const text0 = try stream_dec.decode(a, generated.items);
            callback(ctx, text0.ptr, text0.len);
            t_last = nowNs();
            if (t_first == 0) t_first = t_last;
            if (n_tok_ns < tok_ns.len) {
                tok_ns[n_tok_ns] = t_last;
                n_tok_ns += 1;
            }
            publishStats(generated.items.len, t_first, t_last, prefill_toks, prefill_ms, eng.mtp_accepted - acc0, eng.mtp_rejected - rej0, eng.ec.hits -| hits0, eng.ec.misses -| misses0, tok_ns[0..n_tok_ns], eng.ec.perm_pinned_count, eng.ec.slots);
            if (generated.items.len >= max_tokens) break;
            if (eng.pos + 2 >= eng.MAX_CTX) break;

            const can_spec = has_draft and !isEos(draft_tok, eos_im_end, eos_eot) and (generated.items.len + 1 < max_tokens);
            const pr = if (can_spec)
                try eng.stepPair(next_tok, draft_tok, null, true)
            else
                try eng.stepPair(next_tok, next_tok, false, true);

            const logits_all = eng.b_logits.asU16();
            if (do_sha) sha.update(std.mem.sliceAsBytes(logits_all[0..eng.VOCAB]));

            if (pr.accepted) {
                // draft_tok == pr.id0 (already verified non-EOS and within max_tokens!)
                try generated.append(a, pr.id0);
                const text1 = try stream_dec.decode(a, generated.items);
                callback(ctx, text1.ptr, text1.len);
                t_last = nowNs();
                if (n_tok_ns < tok_ns.len) {
                    tok_ns[n_tok_ns] = t_last;
                    n_tok_ns += 1;
                }
                if (do_sha) sha.update(std.mem.sliceAsBytes(logits_all[eng.VOCAB .. 2 * eng.VOCAB]));
                if (chain_probe and has_d2) {
                    chain_d2_tot += 1;
                    if (chain_d2 == pr.id1) chain_d2_hit += 1;
                }
                next_tok = pr.id1;
                if (!isEos(next_tok, eos_im_end, eos_eot) and generated.items.len + 1 < max_tokens) {
                    draft_tok = try eng.mtpAbsorbAndDraft(pr.id0, next_tok);
                    has_draft = true;
                    if (chain_probe and !isEos(draft_tok, eos_im_end, eos_eot)) {
                        chain_d2 = try eng.mtpDraftSelf(true, draft_tok, true);
                        has_d2 = true;
                    } else {
                        has_d2 = false;
                    }
                } else {
                    try eng.mtpAbsorb(0, pr.id0);
                    eng.mtpSaveLastStreams(1);
                    has_draft = false;
                    has_d2 = false;
                }
                if (generated.items.len < max_tokens and !isEos(next_tok, eos_im_end, eos_eot)) {
                    pacer.paceAfterEmit(2, &stopped, &perf.global_pace_tps_bits, {}, perf.monotonicNowNs, perf.posixSleepNs);
                }
                t_last = nowNs();
                publishStats(generated.items.len, t_first, t_last, prefill_toks, prefill_ms, eng.mtp_accepted - acc0, eng.mtp_rejected - rej0, eng.ec.hits -| hits0, eng.ec.misses -| misses0, tok_ns[0..n_tok_ns], eng.ec.perm_pinned_count, eng.ec.slots);
            } else {
                next_tok = pr.id0;
                if (!isEos(next_tok, eos_im_end, eos_eot) and generated.items.len + 1 < max_tokens) {
                    draft_tok = try eng.mtpDraft(0, next_tok);
                    has_draft = true;
                    if (chain_probe and !isEos(draft_tok, eos_im_end, eos_eot)) {
                        chain_d2 = try eng.mtpDraftSelf(false, draft_tok, true);
                        has_d2 = true;
                    } else {
                        has_d2 = false;
                    }
                } else {
                    eng.mtpSaveLastStreams(0);
                    has_draft = false;
                    has_d2 = false;
                }
                if (generated.items.len < max_tokens and !isEos(next_tok, eos_im_end, eos_eot)) {
                    pacer.paceAfterEmit(1, &stopped, &perf.global_pace_tps_bits, {}, perf.monotonicNowNs, perf.posixSleepNs);
                }
                t_last = nowNs();
                publishStats(generated.items.len, t_first, t_last, prefill_toks, prefill_ms, eng.mtp_accepted - acc0, eng.mtp_rejected - rej0, eng.ec.hits -| hits0, eng.ec.misses -| misses0, tok_ns[0..n_tok_ns], eng.ec.perm_pinned_count, eng.ec.slots);
            }
        }
        if (chain_probe) {
            std.debug.print("VK_CHAIN_PROBE d2_acc={d}/{d} ({d:.1}%)\n", .{ chain_d2_hit, chain_d2_tot, if (chain_d2_tot > 0) @as(f64, @floatFromInt(chain_d2_hit)) * 100.0 / @as(f64, @floatFromInt(chain_d2_tot)) else 0.0 });
        }
        }
    } else {
        for (0..max_tokens) |step_idx| {
            if (stopped.load(.acquire)) break;
            if (isEos(next_tok, eos_im_end, eos_eot)) break;

            try generated.append(a, next_tok);
            const text = try stream_dec.decode(a, generated.items);
            callback(ctx, text.ptr, text.len);
            t_last = nowNs();
            if (t_first == 0) t_first = t_last;
            if (n_tok_ns < tok_ns.len) {
                tok_ns[n_tok_ns] = t_last;
                n_tok_ns += 1;
            }
            publishStats(generated.items.len, t_first, t_last, prefill_toks, prefill_ms, 0, 0, eng.ec.hits -| hits0, eng.ec.misses -| misses0, tok_ns[0..n_tok_ns], eng.ec.perm_pinned_count, eng.ec.slots);
            if (step_idx + 1 == max_tokens) break;
            if (eng.pos + 1 >= eng.MAX_CTX) break;
            pacer.paceAfterEmit(1, &stopped, &perf.global_pace_tps_bits, {}, perf.monotonicNowNs, perf.posixSleepNs);
            if (stopped.load(.acquire)) break;
            next_tok = try eng.step(next_tok, true);
            if (do_sha) sha.update(std.mem.sliceAsBytes(eng.b_logits.asU16()[0..eng.VOCAB]));
        }
    }
    if (generated.items.len > 0 or prefill_toks > 0) {
        eng.saveHeatFile(a);
    }
    var digest: [32]u8 = undefined;
    sha.final(&digest);
    if (std.c.getenv("TF_VK_PRINT_IDS")) |ep| {
        if (std.mem.span(ep).len > 0 and std.mem.span(ep)[0] == '1') std.debug.print("VK_CHAT_IDS {any}\n", .{generated.items});
    }
    const gen_n = generated.items.len;
    const dec_ms = if (t_last > t_first) (t_last - t_first) / 1_000_000 else 0;
    const dec_tps: f64 = if (gen_n > 1 and dec_ms > 0) @as(f64, @floatFromInt(gen_n - 1)) * 1000.0 / @as(f64, @floatFromInt(dec_ms)) else 0.0;
    const t_acc = eng.mtp_accepted - acc0;
    const t_rej = eng.mtp_rejected - rej0;
    const reply_hits = eng.ec.hits -| hits0;
    const reply_misses = eng.ec.misses -| misses0;
    publishStats(gen_n, t_first, t_last, prefill_toks, prefill_ms, t_acc, t_rej, reply_hits, reply_misses, tok_ns[0..n_tok_ns], eng.ec.perm_pinned_count, eng.ec.slots);
    if (n_tok_ns >= 512) {
        const dt_first = @as(f64, @floatFromInt(tok_ns[255] -| tok_ns[0])) / 1e9;
        const dt_last = @as(f64, @floatFromInt(tok_ns[n_tok_ns - 1] -| tok_ns[n_tok_ns - 256])) / 1e9;
        const f256_tps = if (dt_first > 0) 255.0 / dt_first else 0.0;
        const l256_tps = if (dt_last > 0) 255.0 / dt_last else 0.0;
        std.debug.print("VK_CHAT_WINDOW first256_tps={d:.2} last256_tps={d:.2} n={d}\n", .{ f256_tps, l256_tps, n_tok_ns });
    }
    if (think_at == null) if (think_end_id) |te| if (std.mem.indexOfScalar(u32, generated.items, te)) |i| {
        think_at = i;
        acc_think = t_acc;
        rej_think = t_rej;
    };
    if (think_at) |i| {
        const ans_i = @min(i + 1, n_tok_ns -| 1);
        const think_ms = if (n_tok_ns > 0) (tok_ns[i] -| t_first) / 1_000_000 else 0;
        const first_answer_ms = if (n_tok_ns > 0) (tok_ns[ans_i] -| t_first) / 1_000_000 else 0;
        std.debug.print("VK_THINK_SPLIT think_tokens={d} think_ms={d} first_answer_ms_after_prefill={d} prefill_ms={d} acc_think={d}/{d} acc_answer={d}/{d}\n", .{
            i, think_ms, first_answer_ms, prefill_ms, acc_think, acc_think + rej_think, t_acc - acc_think, (t_acc + t_rej) - (acc_think + rej_think),
        });
    } else std.debug.print("VK_THINK_SPLIT think_tokens=none generated={d}\n", .{gen_n});
    std.debug.print("VK_CHAT_DONE generated={d} decode_ms={d} ({d:.2} tok/s) mtp_acc={d}/{d} hits={d} misses={d} logits_sha={x}\n", .{
        gen_n, dec_ms, dec_tps, t_acc, t_acc + t_rej, reply_hits, reply_misses, digest[0..8],
    });
}
