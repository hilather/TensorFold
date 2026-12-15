//! DRY (Don't Repeat Yourself) repetition penalty candidate finder (llama.cpp formulation).
//! Added for Cinder fork (2026-12-14).
//!
//! Runs on the CPU before each decode/prefill-final logits step. Produces up to MAX_CANDIDATES (64)
//! `(token_id, penalty)` entries uploaded to a small host-visible Vulkan buffer for `dry_penalty.comp`.
//! When `multiplier <= 0`, returns 0 candidates so zero GPU work is dispatched.
const std = @import("std");

pub const MAX_CANDIDATES: usize = 64;
pub const MAX_WINDOW: usize = 4096;
/// Finite ceiling so `logit - penalty` never underflows BF16 to `-inf` (which trips NonfiniteLogit).
pub const MAX_PENALTY: f32 = 1.0e6;

pub const Candidate = extern struct {
    token_id: u32,
    penalty: f32,
};

pub const Config = struct {
    multiplier: f32 = 0.0,
    base: f32 = 1.75,
    allowed_length: u32 = 8,
    penalty_last_n: u32 = 1024,

    pub fn enabled(self: Config) bool {
        return self.multiplier > 0.0 and std.math.isFinite(self.multiplier) and self.base >= 1.0 and self.allowed_length >= 1;
    }

    pub fn fromEnv(max_ctx: u32) Config {
        var cfg: Config = .{};
        if (std.c.getenv("TF_VK_DRY_MULT")) |v| {
            const parsed = std.fmt.parseFloat(f32, std.mem.span(v)) catch 0.0;
            if (std.math.isFinite(parsed) and parsed > 0.0) {
                cfg.multiplier = @min(parsed, 10.0);
            }
        }
        if (std.c.getenv("TF_VK_DRY_BASE")) |v| {
            const parsed = std.fmt.parseFloat(f32, std.mem.span(v)) catch 1.75;
            if (std.math.isFinite(parsed) and parsed >= 1.0 and parsed <= 10.0) {
                cfg.base = parsed;
            }
        }
        if (std.c.getenv("TF_VK_DRY_ALLOWED")) |v| {
            const parsed = std.fmt.parseInt(u32, std.mem.span(v), 10) catch 8;
            cfg.allowed_length = @max(@as(u32, 1), @min(@as(u32, 256), parsed));
        }
        if (std.c.getenv("TF_VK_DRY_LAST_N")) |v| {
            const parsed = std.fmt.parseInt(u32, std.mem.span(v), 10) catch 1024;
            cfg.penalty_last_n = @min(max_ctx, parsed);
        } else {
            cfg.penalty_last_n = @min(max_ctx, cfg.penalty_last_n);
        }
        return cfg;
    }
};

/// Reusable heap-friendly scratch buffer for `computeCandidatesWithScratch`.
/// Eliminates ~100 KB of per-token stack usage and turns candidate deduplication from O(N*K) to O(N)
/// via a generation-stamped open-addressed hash table (zero full-table clears per token).
pub const Scratch = struct {
    pub const HT_SIZE: usize = 8192; // power of 2, > 2 * MAX_WINDOW
    pub const HT_MASK: usize = HT_SIZE - 1;

    hist_buf: [MAX_WINDOW]u32 = undefined,
    rev: [MAX_WINDOW]u32 = undefined,
    z: [MAX_WINDOW]u32 = undefined,
    cand_ids: [MAX_WINDOW]u32 = undefined,
    cand_lens: [MAX_WINDOW]u32 = undefined,
    ht_gen: [HT_SIZE]u32 = @splat(0),
    ht_idx: [HT_SIZE]u16 = undefined,
    gen: u32 = 0,
    all: [MAX_WINDOW]Candidate = undefined,

    fn nextGen(self: *Scratch) u32 {
        self.gen +%= 1;
        if (self.gen == 0) {
            @memset(&self.ht_gen, 0);
            self.gen = 1;
        }
        return self.gen;
    }
};

fn isBreaker(tok: u32, breakers: []const u32) bool {
    for (breakers) |b| {
        if (b == tok) return true;
    }
    return false;
}

/// Convenience wrapper for tests/host callers without a persistent `Scratch`.
pub fn computeCandidates(
    history: []const u32,
    breakers: []const u32,
    cfg: Config,
    out: *[MAX_CANDIDATES]Candidate,
) []Candidate {
    var scratch: Scratch = .{};
    return computeCandidatesWithScratch(history, breakers, cfg, out, &scratch);
}

/// Compute DRY penalty candidates for the next token after `history` (using the last `cfg.penalty_last_n` tokens).
/// Uses the Z-algorithm on the reversed window, stopping matches at any sequence breaker token.
/// A token `cand` that would extend a repeated suffix of length `L >= cfg.allowed_length` receives
/// `penalty = min(MAX_PENALTY, cfg.multiplier * cfg.base^(L - cfg.allowed_length))` using the
/// longest matching suffix `L` for that `cand`.
/// Returns the slice of `out` populated (at most `MAX_CANDIDATES`), sorted by `token_id` ascending.
pub fn computeCandidatesWithScratch(
    history: []const u32,
    breakers: []const u32,
    cfg: Config,
    out: *[MAX_CANDIDATES]Candidate,
    scratch: *Scratch,
) []Candidate {
    if (!cfg.enabled() or cfg.penalty_last_n == 0) return out[0..0];
    if (history.len < cfg.allowed_length + 1) return out[0..0];

    const win_len = @min(history.len, @min(@as(usize, cfg.penalty_last_n), MAX_WINDOW));
    const win = history[history.len - win_len ..];
    if (win.len < cfg.allowed_length + 1) return out[0..0];

    // If the most recent token is a sequence breaker, no non-breaking suffix exists.
    if (isBreaker(win[win.len - 1], breakers)) return out[0..0];

    // Reversed window `rev[0] = win[win.len - 1]`, `rev[k] = win[win.len - 1 - k]`.
    // Find max suffix length without a breaker starting from rev[0].
    const rev = &scratch.rev;
    var max_pat: usize = win.len;
    for (0..win.len) |k| {
        const t = win[win.len - 1 - k];
        rev[k] = t;
        if (max_pat == win.len and isBreaker(t, breakers)) max_pat = k;
    }
    if (max_pat < cfg.allowed_length) return out[0..0];

    // Z-algorithm on `rev[0..win.len]`, bounded by `max_pat` so matches never cross a breaker.
    const z = &scratch.z;
    z[0] = 0;
    var l: usize = 0;
    var r: usize = 0;
    for (1..win.len) |i| {
        var k: usize = 0;
        if (i < r) {
            k = @min(r - i, @as(usize, z[i - l]));
        }
        while (k < max_pat and i + k < win.len and rev[k] == rev[i + k]) {
            k += 1;
        }
        z[i] = @intCast(k);
        if (i + k > r) {
            l = i;
            r = i + k;
        }
    }

    // Collect max match length per candidate following token in O(1) via generation-stamped hash table.
    const gen = scratch.nextGen();
    const cand_ids = &scratch.cand_ids;
    const cand_lens = &scratch.cand_lens;
    const ht_gen = &scratch.ht_gen;
    const ht_idx = &scratch.ht_idx;
    var n_cands: usize = 0;

    for (1..win.len) |i| {
        const match_len = z[i];
        if (match_len < cfg.allowed_length) continue;
        const cand = rev[i - 1];
        if (isBreaker(cand, breakers)) continue;
        var slot: usize = @as(usize, (cand *% 2654435761) >> 19) & Scratch.HT_MASK;
        while (true) {
            if (ht_gen[slot] != gen) {
                ht_gen[slot] = gen;
                ht_idx[slot] = @intCast(n_cands);
                cand_ids[n_cands] = cand;
                cand_lens[n_cands] = match_len;
                n_cands += 1;
                break;
            }
            const ci: usize = ht_idx[slot];
            if (cand_ids[ci] == cand) {
                if (match_len > cand_lens[ci]) cand_lens[ci] = match_len;
                break;
            }
            slot = (slot + 1) & Scratch.HT_MASK;
        }
    }

    if (n_cands == 0) return out[0..0];

    const all = &scratch.all;
    for (0..n_cands) |ci| {
        const exp_u: u32 = cand_lens[ci] - cfg.allowed_length;
        const raw_pen: f64 = @as(f64, cfg.multiplier) * std.math.pow(f64, @as(f64, cfg.base), @as(f64, @floatFromInt(exp_u)));
        const clamped: f32 = if (!std.math.isFinite(raw_pen) or raw_pen > MAX_PENALTY) MAX_PENALTY else @floatCast(raw_pen);
        all[ci] = .{ .token_id = cand_ids[ci], .penalty = clamped };
    }

    // If more than MAX_CANDIDATES, keep the top MAX_CANDIDATES by highest penalty (tie-break: smaller token_id).
    var take = n_cands;
    if (take > MAX_CANDIDATES) {
        std.mem.sort(Candidate, all[0..n_cands], {}, struct {
            fn lt(_: void, a: Candidate, b: Candidate) bool {
                if (a.penalty != b.penalty) return a.penalty > b.penalty;
                return a.token_id < b.token_id;
            }
        }.lt);
        take = MAX_CANDIDATES;
    }

    @memcpy(out[0..take], all[0..take]);
    // Canonical order: ascending token_id
    std.mem.sort(Candidate, out[0..take], {}, struct {
        fn lt(_: void, a: Candidate, b: Candidate) bool {
            return a.token_id < b.token_id;
        }
    }.lt);
    return out[0..take];
}

test "DRY disabled returns empty" {
    var out: [MAX_CANDIDATES]Candidate = undefined;
    const seq = [_]u32{ 1, 2, 3, 4, 1, 2, 3, 4 };
    const res = computeCandidates(&seq, &.{}, .{ .multiplier = 0.0, .allowed_length = 2 }, &out);
    try std.testing.expectEqual(@as(usize, 0), res.len);
}

test "DRY finds repeat and respects breakers" {
    var out: [MAX_CANDIDATES]Candidate = undefined;
    // Sequence: [10, 11, 12, 99, 10, 11, 12] -> match length 3, candidate 99
    const seq = [_]u32{ 10, 11, 12, 99, 10, 11, 12 };
    const res = computeCandidates(&seq, &.{500}, .{ .multiplier = 0.70, .base = 1.75, .allowed_length = 3 }, &out);
    try std.testing.expectEqual(@as(usize, 1), res.len);
    try std.testing.expectEqual(@as(u32, 99), res[0].token_id);
    try std.testing.expectApproxEqAbs(@as(f32, 0.70), res[0].penalty, 1e-5);

    // With breaker 11, suffix before breaker has length 1 (< 3), so no candidate
    const res_brk = computeCandidates(&seq, &.{11}, .{ .multiplier = 0.70, .base = 1.75, .allowed_length = 3 }, &out);
    try std.testing.expectEqual(@as(usize, 0), res_brk.len);
}
