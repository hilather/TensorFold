const std = @import("std");
const tok = @import("tokenizer");
const template = @import("template");
const engine_mod = @import("vk_engine.zig");
const think_template = @import("think_template.zig");

threadlocal var tls_anchor: u8 align(64) = 0;
var stopped = std.atomic.Value(bool).init(false);
var cached_engine: ?*engine_mod.VkQwen4Engine = null;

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
            break :blk @max(@as(u32, 256), @min(@as(u32, 4096), parsed));
        }
        break :blk 2048;
    };
    const prompt_cap: usize = @as(usize, want_max_ctx) -| 256;
    if (ids.len == 0 or ids.len > prompt_cap) return error.PromptTooLong;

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
    const t_load0 = nowNs();
    const eng = blk: {
        if (cached_engine) |existing| {
            if (std.mem.eql(u8, existing.model_dir, model) and
                existing.MAX_CTX == want_max_ctx and
                existing.ec.exp_bits == want_exp_bits and
                existing.want_hmx_prefill == want_hmx and
                existing.want_prefill_chunk == want_chunk and
                existing.want_cache_mb == want_cache_mb)
            {
                break :blk existing;
            }
            existing.deinit();
            cached_engine = null;
        }
        const created = try engine_mod.VkQwen4Engine.open(a, io, model, want_max_ctx);
        cached_engine = created;
        break :blk created;
    };
    const t_loaded = nowNs();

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
    const prefill_ms = (t_prefilled - t_loaded) / 1_000_000;
    const prefill_tps: f64 = if (prefill_ms > 0) @as(f64, @floatFromInt(ids.len - prefill_start)) * 1000.0 / @as(f64, @floatFromInt(prefill_ms)) else 0.0;
    std.debug.print("VK_CHAT_PROFILE load_ms={d} prefill_tokens={d} prefix_reused={d} prefill_ms={d} prefill_tps={d:.2} mtp={d} prefill_chunk={d} chunked_tokens={d} prefill_expert_loads={d}\n", .{
        (t_loaded - t_load0) / 1_000_000,
        ids.len - prefill_start,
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

    var t_first: u64 = 0;
    var t_last: u64 = 0;
    var tok_ns: [2049]u64 = undefined;
    var n_tok_ns: usize = 0;
    const acc0 = eng.mtp_accepted;
    const rej0 = eng.mtp_rejected;

    if (eng.has_mtp) {
        while (generated.items.len < max_tokens) {
            if (stopped.load(.acquire)) break;
            if (isEos(next_tok, eos_im_end, eos_eot)) break;

            try generated.append(a, next_tok);
            const text0 = try think_template.decodePreservingThink(a, &tokenizer, generated.items, thinking_enabled);
            defer a.free(text0);
            callback(ctx, text0.ptr, text0.len);
            t_last = nowNs();
            if (t_first == 0) t_first = t_last;
            if (n_tok_ns < tok_ns.len) {
                tok_ns[n_tok_ns] = t_last;
                n_tok_ns += 1;
            }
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
                const text1 = try think_template.decodePreservingThink(a, &tokenizer, generated.items, thinking_enabled);
                defer a.free(text1);
                callback(ctx, text1.ptr, text1.len);
                t_last = nowNs();
                if (n_tok_ns < tok_ns.len) {
                    tok_ns[n_tok_ns] = t_last;
                    n_tok_ns += 1;
                }
                if (do_sha) sha.update(std.mem.sliceAsBytes(logits_all[eng.VOCAB .. 2 * eng.VOCAB]));
                next_tok = pr.id1;
                try eng.mtpAbsorb(0, pr.id0);
                if (!isEos(next_tok, eos_im_end, eos_eot) and generated.items.len + 1 < max_tokens) {
                    draft_tok = try eng.mtpDraft(1, next_tok);
                    has_draft = true;
                } else {
                    eng.mtpSaveLastStreams(1);
                    has_draft = false;
                }
            } else {
                next_tok = pr.id0;
                if (!isEos(next_tok, eos_im_end, eos_eot) and generated.items.len + 1 < max_tokens) {
                    draft_tok = try eng.mtpDraft(0, next_tok);
                    has_draft = true;
                } else {
                    eng.mtpSaveLastStreams(0);
                    has_draft = false;
                }
            }
        }
    } else {
        for (0..max_tokens) |step_idx| {
            if (stopped.load(.acquire)) break;
            if (isEos(next_tok, eos_im_end, eos_eot)) break;

            try generated.append(a, next_tok);
            const text = try think_template.decodePreservingThink(a, &tokenizer, generated.items, thinking_enabled);
            defer a.free(text);
            callback(ctx, text.ptr, text.len);
            t_last = nowNs();
            if (t_first == 0) t_first = t_last;
            if (n_tok_ns < tok_ns.len) {
                tok_ns[n_tok_ns] = t_last;
                n_tok_ns += 1;
            }
            if (step_idx + 1 == max_tokens) break;
            if (eng.pos + 1 >= eng.MAX_CTX) break;
            next_tok = try eng.step(next_tok, true);
            if (do_sha) sha.update(std.mem.sliceAsBytes(eng.b_logits.asU16()[0..eng.VOCAB]));
        }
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
    if (n_tok_ns >= 512) {
        const dt_first = @as(f64, @floatFromInt(tok_ns[255] -| tok_ns[0])) / 1e9;
        const dt_last = @as(f64, @floatFromInt(tok_ns[n_tok_ns - 1] -| tok_ns[n_tok_ns - 256])) / 1e9;
        const f256_tps = if (dt_first > 0) 255.0 / dt_first else 0.0;
        const l256_tps = if (dt_last > 0) 255.0 / dt_last else 0.0;
        std.debug.print("VK_CHAT_WINDOW first256_tps={d:.2} last256_tps={d:.2} n={d}\n", .{ f256_tps, l256_tps, n_tok_ns });
    }
    std.debug.print("VK_CHAT_DONE generated={d} decode_ms={d} ({d:.2} tok/s) mtp_acc={d}/{d} hits={d} misses={d} logits_sha={x}\n", .{
        gen_n, dec_ms, dec_tps, t_acc, t_acc + t_rej, eng.ec.hits, eng.ec.misses, digest[0..8],
    });
}
