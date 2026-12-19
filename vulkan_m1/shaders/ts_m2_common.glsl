// Token-pair ternary expert GEMV helpers (moe_ptq_gate_up_m2 / moe_ptq_down_m2).
// A plane block is 7 words: bytes 0..25 hold 128 trits, bytes 26..27 the fp16 scale. Trit n of byte b is
// ((uint8(b * 3^n) * 3) >> 8) - 1 and sits at weight n*16 + b (b < 16), 80 + n*8 + (b - 16) (b < 24) or
// 120 + n*2 + (b - 24). A 32-lane group takes one block per step and lane L takes the 4 contiguous weights
// 4L .. 4L+3: they always come from one word (bytes q, or q % 2 for the last two lanes), so each lane does one
// word load and one vec4 load per input, and every lane is busy.
// Needs: uint W(uint word), vec4 XV(uint vec4_index).

struct LaneMap { uint word; uint sh[4]; uint mul[4]; };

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
    return m;
}

// Row dot with two inputs (vec4 offsets xa4 / xb4 of the row's first weight): nb blocks, `planes` 1 or 2.
vec2 row_dot2_v4(uint row_w, uint nb, uint planes, LaneMap m, uint lane, uint xa4, uint xb4) {
    vec2 acc = vec2(0.0);
    uint bw = 7u * planes;
    for (uint blk = 0u; blk < nb; ++blk) {
        vec4 xa = XV(xa4 + blk * 32u + lane);
        vec4 xb = XV(xb4 + blk * 32u + lane);
        for (uint p = 0u; p < planes; ++p) {
            uint w0 = row_w + blk * bw + 7u * p;
            uint wv = W(w0 + m.word);
            float d = unpackHalf2x16(W(w0 + 6u) >> 16u).x;
            vec4 t;
            for (uint q = 0u; q < 4u; ++q) {
                uint b = (wv >> m.sh[q]) & 255u;
                t[q] = float(int((((b * m.mul[q]) & 255u) * 3u) >> 8u) - 1);
            }
            acc.x = fma(dot(t, xa), d, acc.x);
            acc.y = fma(dot(t, xb), d, acc.y);
        }
    }
    return acc;
}

vec4 lane_trits(uint wv, LaneMap m) {
    vec4 t;
    for (uint q = 0u; q < 4u; ++q) {
        uint b = (wv >> m.sh[q]) & 255u;
        t[q] = float(int((((b * m.mul[q]) & 255u) * 3u) >> 8u) - 1);
    }
    return t;
}

// Four rows at once (row_w[r] = each row's first word), two inputs: all four rows' words are loaded before any
// is used, so each lane keeps several loads in flight, and each input vec4 serves four rows.
void rows4_dot2(uvec4 row_w, uint nb, uint planes, LaneMap m, uint lane, uint xa4, uint xb4, out vec4 ra, out vec4 rb) {
    ra = vec4(0.0);
    rb = vec4(0.0);
    uint bw = 7u * planes;
    for (uint blk = 0u; blk < nb; ++blk) {
        vec4 xa = XV(xa4 + blk * 32u + lane);
        vec4 xb = XV(xb4 + blk * 32u + lane);
        for (uint p = 0u; p < planes; ++p) {
            uvec4 w0 = row_w + uvec4(blk * bw + 7u * p);
            uvec4 wv = uvec4(W(w0.x + m.word), W(w0.y + m.word), W(w0.z + m.word), W(w0.w + m.word));
            uvec4 ws = uvec4(W(w0.x + 6u), W(w0.y + 6u), W(w0.z + 6u), W(w0.w + 6u));
            vec4 d = vec4(unpackHalf2x16(ws.x >> 16u).x, unpackHalf2x16(ws.y >> 16u).x,
                          unpackHalf2x16(ws.z >> 16u).x, unpackHalf2x16(ws.w >> 16u).x);
            vec4 t0 = lane_trits(wv.x, m), t1 = lane_trits(wv.y, m), t2 = lane_trits(wv.z, m), t3 = lane_trits(wv.w, m);
            ra = fma(vec4(dot(t0, xa), dot(t1, xa), dot(t2, xa), dot(t3, xa)), d, ra);
            rb = fma(vec4(dot(t0, xb), dot(t1, xb), dot(t2, xb), dot(t3, xb)), d, rb);
        }
    }
}

