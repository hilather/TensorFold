//! Reasoning effort handling and <think>/</think> special-token-preserving decode.
//! Added for Cinder fork (2026-12-14).
const std = @import("std");
const template = @import("template");
const tok = @import("tokenizer");

pub const ReasoningEffort = enum {
    off,
    low,
    high,
    xhigh,

    pub fn name(self: ReasoningEffort) []const u8 {
        return switch (self) {
            .off => "off",
            .low => "low",
            .high => "high",
            .xhigh => "xhigh",
        };
    }

    pub fn enabled(self: ReasoningEffort) bool {
        return self != .off;
    }

    pub fn parse(raw: ?[]const u8) ReasoningEffort {
        const s = raw orelse return .off;
        const trimmed = std.mem.trim(u8, s, " \t\r\n");
        if (trimmed.len == 0 or std.mem.eql(u8, trimmed, "off")) return .off;
        if (std.mem.eql(u8, trimmed, "low")) return .low;
        if (std.mem.eql(u8, trimmed, "high")) return .high;
        if (std.mem.eql(u8, trimmed, "xhigh")) return .xhigh;
        std.debug.print("VK_CHAT_WARN unknown TF_VK_REASONING_EFFORT='{s}', falling back to off\n", .{trimmed});
        return .off;
    }

    pub fn fromEnv() ReasoningEffort {
        if (std.c.getenv("TF_VK_REASONING_EFFORT")) |v| {
            return parse(std.mem.span(v));
        }
        return .off;
    }
};

pub const Rendered = struct {
    s: []u8,
    spans: []template.Span,
    effort: ReasoningEffort,

    pub fn deinit(self: *Rendered, a: std.mem.Allocator) void {
        a.free(self.s);
        a.free(self.spans);
    }
};

/// Render messages JSON against a Qwen4 chat template with explicit `effort` and `preserve_thinking=false`.
pub fn renderWithEffort(
    a: std.mem.Allocator,
    template_src: []const u8,
    specials_json: []const u8,
    messages_json: []const u8,
    effort: ReasoningEffort,
) !Rendered {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const temp = arena.allocator();

    const messages = try std.json.parseFromSlice(std.json.Value, temp, messages_json, .{ .allocate = .alloc_always });
    if (messages.value != .array) return error.InvalidChatMessages;
    const specials = try std.json.parseFromSlice(std.json.Value, temp, specials_json, .{ .allocate = .alloc_always });

    var compiled = try template.compile(temp, template_src, null);
    defer compiled.deinit();

    var context: std.json.ObjectMap = .empty;
    defer context.deinit(temp);
    try context.put(temp, "preserve_thinking", .{ .bool = false });
    if (effort == .off) {
        try context.put(temp, "enable_thinking", .{ .bool = false });
    } else {
        try context.put(temp, "enable_thinking", .{ .bool = true });
        try context.put(temp, "reasoning_effort", .{ .string = effort.name() });
    }

    const result = try template.renderMarked(temp, &compiled, messages.value, .null, .{ .object = context }, specials.value, true, null, null);
    const own = try a.dupe(u8, result.s);
    errdefer a.free(own);
    return .{
        .s = own,
        .spans = try a.dupe(template.Span, result.spans),
        .effort = effort,
    };
}

/// Decode generated token IDs with `skip_special_tokens=true` EXCEPT preserving `<think>` and `</think>`
/// delimiters (which are special tokens in Qwen4's tokenizer and would otherwise be stripped).
/// When `thinking_enabled` is true, prepends `<think>` because Qwen4's generation prompt already ends with `<think>`.
/// When `thinking_enabled` is false and no `<think>`/`</think>` token appears, output is byte-identical
/// to `tokenizer.decode(a, ids, true)`.
pub fn decodePreservingThink(
    a: std.mem.Allocator,
    tokenizer: *const tok.Tokenizer,
    ids: []const u32,
    thinking_enabled: bool,
) ![]u8 {
    const think_start = tokenizer.specialTokenId("<think>");
    const think_end = tokenizer.specialTokenId("</think>");

    var has_think_tok = false;
    if (think_start != null or think_end != null) {
        for (ids) |id| {
            if ((think_start != null and id == think_start.?) or (think_end != null and id == think_end.?)) {
                has_think_tok = true;
                break;
            }
        }
    }

    if (!thinking_enabled and !has_think_tok) {
        return tokenizer.decode(a, ids, true);
    }

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);

    if (thinking_enabled) {
        // Only prepend <think> if the model didn't emit one as its very first token.
        const starts_with_think = ids.len > 0 and think_start != null and ids[0] == think_start.?;
        if (!starts_with_think) {
            try out.appendSlice(a, "<think>");
        }
    }

    var seg_start: usize = 0;
    for (ids, 0..) |id, idx| {
        const is_start = think_start != null and id == think_start.?;
        const is_end = think_end != null and id == think_end.?;
        if (is_start or is_end) {
            if (idx > seg_start) {
                const seg = try tokenizer.decode(a, ids[seg_start..idx], true);
                defer a.free(seg);
                try out.appendSlice(a, seg);
            }
            try out.appendSlice(a, if (is_start) "<think>" else "</think>");
            seg_start = idx + 1;
        }
    }
    if (seg_start < ids.len) {
        const tail = try tokenizer.decode(a, ids[seg_start..], true);
        defer a.free(tail);
        try out.appendSlice(a, tail);
    }

    return out.toOwnedSlice(a);
}

/// Incremental streaming decoder that caches everything up through the last `<think>` or `</think>`
/// boundary, avoiding O(N^2) re-decoding of a long thinking block once the answer begins streaming.
pub const StreamDecoder = struct {
    tokenizer: *const tok.Tokenizer,
    think_start: ?u32,
    think_end: ?u32,
    thinking_enabled: bool,
    prefix: std.ArrayList(u8) = .empty,
    prefix_tok_end: usize = 0,
    started: bool = false,
    out_buf: std.ArrayList(u8) = .empty,

    pub fn init(tokenizer: *const tok.Tokenizer, thinking_enabled: bool) StreamDecoder {
        return .{
            .tokenizer = tokenizer,
            .think_start = tokenizer.specialTokenId("<think>"),
            .think_end = tokenizer.specialTokenId("</think>"),
            .thinking_enabled = thinking_enabled,
        };
    }

    pub fn deinit(self: *StreamDecoder, a: std.mem.Allocator) void {
        self.prefix.deinit(a);
        self.out_buf.deinit(a);
    }

    /// Returns a borrowed slice of the full cumulative UTF-8 text for `ids[0..n]` (valid until next call).
    pub fn decode(self: *StreamDecoder, a: std.mem.Allocator, ids: []const u32) ![]const u8 {
        if (!self.started and self.thinking_enabled) {
            self.started = true;
            const starts_with_think = ids.len > 0 and self.think_start != null and ids[0] == self.think_start.?;
            if (!starts_with_think) {
                try self.prefix.appendSlice(a, "<think>");
            }
        }
        // Advance cached prefix across any newly arrived <think> or </think> token boundaries.
        var idx = self.prefix_tok_end;
        while (idx < ids.len) : (idx += 1) {
            const id = ids[idx];
            const is_start = self.think_start != null and id == self.think_start.?;
            const is_end = self.think_end != null and id == self.think_end.?;
            if (is_start or is_end) {
                if (idx > self.prefix_tok_end) {
                    const seg = try self.tokenizer.decode(a, ids[self.prefix_tok_end..idx], true);
                    defer a.free(seg);
                    try self.prefix.appendSlice(a, seg);
                }
                try self.prefix.appendSlice(a, if (is_start) "<think>" else "</think>");
                self.prefix_tok_end = idx + 1;
            }
        }
        self.out_buf.clearRetainingCapacity();
        try self.out_buf.appendSlice(a, self.prefix.items);
        if (self.prefix_tok_end < ids.len) {
            const tail = try self.tokenizer.decode(a, ids[self.prefix_tok_end..], true);
            defer a.free(tail);
            try self.out_buf.appendSlice(a, tail);
        }
        return self.out_buf.items;
    }
};

test "ReasoningEffort.parse handles valid and invalid values" {
    try std.testing.expectEqual(ReasoningEffort.off, ReasoningEffort.parse(null));
    try std.testing.expectEqual(ReasoningEffort.off, ReasoningEffort.parse(""));
    try std.testing.expectEqual(ReasoningEffort.off, ReasoningEffort.parse("off"));
    try std.testing.expectEqual(ReasoningEffort.low, ReasoningEffort.parse("low"));
    try std.testing.expectEqual(ReasoningEffort.high, ReasoningEffort.parse("high"));
    try std.testing.expectEqual(ReasoningEffort.xhigh, ReasoningEffort.parse("xhigh"));
    try std.testing.expectEqual(ReasoningEffort.off, ReasoningEffort.parse("extreme"));
    try std.testing.expectEqual(ReasoningEffort.off, ReasoningEffort.parse("HIGH"));
}
