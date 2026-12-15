//! Host verification CLI for Cinder fork cross-checks:
//!   - `think <template> <specials> <messages> <effort>`
//!   - `dry <mult> <base> <allowed> <last_n> <breakers_csv> <tokens_csv>`
//!   - `ple-decode <q4_bin> <scale_bin> <scale2_f32> <rows> <out_bf16_bin>`
//!   - `ple-checkpoint <model_dir> <stem> <head_w> <row_indices_csv> <out_bf16_bin>`
const std = @import("std");
const qwen4 = @import("qwen4");
const core = @import("core");
const ple_decode = @import("ple_decode.zig");
const dry = @import("dry.zig");
const think_template = @import("think_template.zig");

fn readFileAlloc(a: std.mem.Allocator, io: std.Io, path: []const u8) ![]u8 {
    return std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(64 * 1024 * 1024));
}

fn writeFile(io: std.Io, path: []const u8, data: []const u8) !void {
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = data });
}

fn parseCsvU32(a: std.mem.Allocator, s: []const u8) ![]u32 {
    var list: std.ArrayList(u32) = .empty;
    if (s.len == 0 or std.mem.eql(u8, s, "-")) return list.toOwnedSlice(a);
    var it = std.mem.splitScalar(u8, s, ',');
    while (it.next()) |tok| {
        if (tok.len == 0) continue;
        try list.append(a, try std.fmt.parseInt(u32, tok, 10));
    }
    return list.toOwnedSlice(a);
}

pub fn main(init: std.process.Init) !void {
    const a = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(a);
    defer a.free(args);

    if (args.len < 2) return error.MissingSubcommand;
    const cmd = args[1];

    var stdout_buf: [65536]u8 = undefined;
    var stdout_w = std.Io.File.stdout().writer(io, &stdout_buf);
    const out = &stdout_w.interface;

    if (std.mem.eql(u8, cmd, "think")) {
        if (args.len < 6) return error.BadArgs;
        const tpl = try readFileAlloc(a, io, args[2]);
        defer a.free(tpl);
        const specials = try readFileAlloc(a, io, args[3]);
        defer a.free(specials);
        const msgs = try readFileAlloc(a, io, args[4]);
        defer a.free(msgs);
        const eff = think_template.ReasoningEffort.parse(args[5]);
        var rendered = try think_template.renderWithEffort(a, tpl, specials, msgs, eff);
        defer rendered.deinit(a);
        try out.writeAll(rendered.s);
        try out.flush();
    } else if (std.mem.eql(u8, cmd, "dry")) {
        if (args.len < 8) return error.BadArgs;
        const mult = try std.fmt.parseFloat(f32, args[2]);
        const base = try std.fmt.parseFloat(f32, args[3]);
        const allowed = try std.fmt.parseInt(u32, args[4], 10);
        const last_n = try std.fmt.parseInt(u32, args[5], 10);
        const breakers = try parseCsvU32(a, args[6]);
        defer a.free(breakers);
        const tokens = try parseCsvU32(a, args[7]);
        defer a.free(tokens);

        var cands: [dry.MAX_CANDIDATES]dry.Candidate = undefined;
        const res = dry.computeCandidates(tokens, breakers, .{
            .multiplier = mult,
            .base = base,
            .allowed_length = allowed,
            .penalty_last_n = last_n,
        }, &cands);
        for (res) |c| {
            try out.print("{d}:{d:.6}\n", .{ c.token_id, c.penalty });
        }
        try out.flush();
    } else if (std.mem.eql(u8, cmd, "ple-decode")) {
        if (args.len < 7) return error.BadArgs;
        const q4 = try readFileAlloc(a, io, args[2]);
        defer a.free(q4);
        const sc = try readFileAlloc(a, io, args[3]);
        defer a.free(sc);
        const scale2 = try std.fmt.parseFloat(f32, args[4]);
        const rows = try std.fmt.parseInt(usize, args[5], 10);
        const out_path = args[6];
        const head_w: usize = 128;

        const bf16 = try a.alloc(u16, rows * head_w);
        defer a.free(bf16);
        for (0..rows) |r| {
            ple_decode.decodeNvfp4Row(
                q4[r * 64 .. (r + 1) * 64],
                sc[r * 8 .. (r + 1) * 8],
                scale2,
                bf16[r * head_w .. (r + 1) * head_w],
            );
        }
        try writeFile(io, out_path, std.mem.sliceAsBytes(bf16));
    } else if (std.mem.eql(u8, cmd, "ple-checkpoint")) {
        if (args.len < 7) return error.BadArgs;
        const model_dir = args[2];
        const stem = args[3];
        const head_w = try std.fmt.parseInt(usize, args[4], 10);
        const row_ids = try parseCsvU32(a, args[5]);
        defer a.free(row_ids);
        const out_path = args[6];

        var ck = try core.checkpoint.Checkpoint.openModel(a, io, model_dir);
        defer ck.close();
        var header: core.safetensors.Header = .empty;
        defer header.deinit(a);
        for (ck.files.items) |file| {
            var it = file.names.iterator();
            while (it.next()) |e| {
                try header.put(a, e.key_ptr.*, e.value_ptr.*);
            }
        }
        var r: qwen4.reader.Reader = .{
            .a = a,
            .checkpoint = ck,
            .header = header,
            .namespace = .conditional,
            .stats = .{},
            .lazy = false,
        };
        const info = try ple_decode.detectFormatAndScale(&r, stem, head_w);
        try out.print("format={s} scale={d:.9}\n", .{ @tagName(info.format), info.scale });
        try out.flush();

        const bf16 = try a.alloc(u16, row_ids.len * head_w);
        defer a.free(bf16);
        for (row_ids, 0..) |rid, idx| {
            try ple_decode.lookupPleRow(&r, stem, rid, bf16[idx * head_w .. (idx + 1) * head_w], info);
        }
        try writeFile(io, out_path, std.mem.sliceAsBytes(bf16));
    } else {
        return error.UnknownSubcommand;
    }
}
