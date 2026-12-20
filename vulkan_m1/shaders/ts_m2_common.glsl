// Token-pair ternary expert GEMV helpers (moe_ptq_gate_up_m2 / moe_ptq_down_m2).
// A plane block is 7 words: bytes 0..25 hold 128 trits, bytes 26..27 the fp16 scale. Trit n of byte b is
// ((uint8(b * 3^n) * 3) >> 8) - 1 and sits at weight n*16 + b (b < 16), 80 + n*8 + (b - 16) (b < 24) or
// 120 + n*2 + (b - 24). A 32-lane group takes one block per step and lane L takes the 4 contiguous weights
// 4L .. 4L+3: they always come from one word (bytes q, or q % 2 for the last two lanes), so each lane does one
// word load and one vec4 load per input, and every lane is busy.
// Needs: uint W(uint word), vec4 XV(uint vec4_index).

struct LaneMap { uint word; uint sh[4]; uint mul[4]; uint emask; uint mpk; };

LaneMap lane_map(uint L) {
    LaneMap m;
    const uint pow3[5] = uint[5](1u, 3u, 9u, 27u, 81u);
    for (uint q = 0u; q < 4u; ++q) {
        uint byte_, n;
        if (L < 20u) { byte_ = 4u * (L & 3u) + q; n = L >> 2u; }
        else if (L < 30u) { uint j = L - 20u; byte_ = 16u + 4u * (j & 1u) + q; n = j >> 1u; }
        else { uint j = L - 30u; byte_ = 24u + (q & 1u); n = 2u * j + (q >> 1u); }
        m.word = byte_ >> 2u;
        m.sh[q] = 8u * (byte_ & 3u);
        m.mul[q] = pow3[n];
    }
    // SWAR decode (lane_trits_swar): the even bytes (q0, q2) and odd bytes (q1, q3) sit in 16-bit fields and are
    // multiplied by 3^n field-wise. Lanes 0..29 take bytes 0..3 of their word at one n; lanes 30, 31 take byte 24
    // (even) and 25 (odd) twice, at n = 2j and 2j + 1, so the byte is not split and the multiplier is.
    if (L < 30u) { m.emask = 0x00FF00FFu; m.mpk = m.mul[0]; }
    else { m.emask = 0x000000FFu; m.mpk = m.mul[0] | (m.mul[2] << 16u); }
    return m;
}

// The lane's 4 trits as 0..2 (not -1..1): (dot with x) minus (the sum of x) is the dot with the -1..1 trits.
// Each field's trit lands in bits 0..1 of its field (bytes 0 and 2), the odd bytes' shifted into bytes 1 and 3.
vec4 lane_trits_swar(uint wv, LaneMap m) {
    uint e = ((((wv & m.emask) * m.mpk) & 0x00FF00FFu) * 3u >> 8u) & 0x00030003u;
    uint o = (((((wv >> 8u) & m.emask) * m.mpk) & 0x00FF00FFu) * 3u >> 8u) & 0x00030003u;
    return vec4(unpack8(e | (o << 8u)));
}

vec4 lane_trits(uint wv, LaneMap m) {
    vec4 t;
    for (uint q = 0u; q < 4u; ++q) {
        uint b = (wv >> m.sh[q]) & 255u;
        t[q] = float(int((((b * m.mul[q]) & 255u) * 3u) >> 8u) - 1);
    }
    return t;
}

// Four rows at once (row_w[r] = each row's first word): all four rows' words are loaded before any is used, so
// each lane keeps several loads in flight, and each input vec4 serves four rows. Specialised on the plane count
// (PL) and on how many positions use the expert: rows4_two_* take both inputs (xa4, xb4), rows4_one_* one (xa4),
// which is two thirds of a pair's experts. Both conditions are uniform over a workgroup.
#define TS_ROWS4_BODY(PL, TWO)                                                                                     \
    uint bw = 7u * PL;                                                                                              \
    for (uint blk = 0u; blk < nb; ++blk) {                                                                          \
        vec4 xa = XV(xa4 + blk * 32u + lane);                                                                        \
        vec4 xb = TWO ? XV(xb4 + blk * 32u + lane) : vec4(0.0);                                                      \
        float sa = xa.x + xa.y + xa.z + xa.w;                                                                       \
        float sb = xb.x + xb.y + xb.z + xb.w;                                                                       \
        for (uint p = 0u; p < PL; ++p) {                                                                            \
            uvec4 w0 = row_w + uvec4(blk * bw + 7u * p);                                                            \
            uvec4 wv = uvec4(W(w0.x + m.word), W(w0.y + m.word), W(w0.z + m.word), W(w0.w + m.word));               \
            uvec4 ws = uvec4(W(w0.x + 6u), W(w0.y + 6u), W(w0.z + 6u), W(w0.w + 6u));                               \
            vec4 d = vec4(unpackHalf2x16(ws.x >> 16u).x, unpackHalf2x16(ws.y >> 16u).x,                             \
                          unpackHalf2x16(ws.z >> 16u).x, unpackHalf2x16(ws.w >> 16u).x);                            \
            vec4 t0 = lane_trits_swar(wv.x, m), t1 = lane_trits_swar(wv.y, m), t2 = lane_trits_swar(wv.z, m),       \
                 t3 = lane_trits_swar(wv.w, m);                                                                     \
            ra = fma(vec4(dot(t0, xa), dot(t1, xa), dot(t2, xa), dot(t3, xa)) - sa, d, ra);                         \
            if (TWO) rb = fma(vec4(dot(t0, xb), dot(t1, xb), dot(t2, xb), dot(t3, xb)) - sb, d, rb);                \
        }                                                                                                           \
    }

void rows4_two_p1(uvec4 row_w, uint nb, LaneMap m, uint lane, uint xa4, uint xb4, inout vec4 ra, inout vec4 rb) { TS_ROWS4_BODY(1u, true) }
void rows4_two_p2(uvec4 row_w, uint nb, LaneMap m, uint lane, uint xa4, uint xb4, inout vec4 ra, inout vec4 rb) { TS_ROWS4_BODY(2u, true) }
void rows4_one_p1(uvec4 row_w, uint nb, LaneMap m, uint lane, uint xa4, uint xb4, inout vec4 ra, inout vec4 rb) { TS_ROWS4_BODY(1u, false) }
void rows4_one_p2(uvec4 row_w, uint nb, LaneMap m, uint lane, uint xa4, uint xb4, inout vec4 ra, inout vec4 rb) { TS_ROWS4_BODY(2u, false) }

// ra (and rb when `two`) = the four rows' dots with input a (and b).
void rows4_dot(uvec4 row_w, uint nb, uint planes, bool two, LaneMap m, uint lane, uint xa4, uint xb4, out vec4 ra, out vec4 rb) {
    ra = vec4(0.0);
    rb = vec4(0.0);
    if (two) {
        if (planes == 2u) rows4_two_p2(row_w, nb, m, lane, xa4, xb4, ra, rb);
        else rows4_two_p1(row_w, nb, m, lane, xa4, xb4, ra, rb);
    } else {
        if (planes == 2u) rows4_one_p2(row_w, nb, m, lane, xa4, xb4, ra, rb);
        else rows4_one_p1(row_w, nb, m, lane, xa4, xb4, ra, rb);
    }
}
