// Ternary-plane (tritspeed ts_ptq1_0 / ts_ptq2_0) expert helpers shared by the moe_ptq_* kernels.
// A ts_ptq1_0 block is 7 words: bytes 0..25 hold 128 trits (16 x 5, 8 x 5, 2 x 4), bytes 26..27 the fp16 scale d.
// Trit n of byte b is ((uint8(b * 3^n) * 3) >> 8) - 1, and lands at weight n*16+m, 80+n*8+m or 120+n*2+m.
// A ts_ptq2_0 block is two such blocks (plane 1, then plane 2), 14 words.

#ifndef PLANES
#define PLANES 1
#endif
#define BLOCK_WORDS (7u * PLANES)

// Lane roles inside a block, fixed for the whole row so X reads are contiguous across lanes:
// lanes 0..15 take bytes 0..15 (5 trits at weight n*16 + m), lanes 16..23 bytes 16..23 (5 trits at 80 + n*8 + m),
// lanes 24..25 bytes 24..25 (4 trits at 120 + n*2 + m); lanes 26..31 sit out (on = false).
struct LaneRole { uint byte_; uint base; uint stride; uint ntrits; bool on; };

LaneRole lane_role(uint lane) {
    LaneRole r;
    r.on = lane < 26u;
    r.byte_ = min(lane, 25u);
    if (lane < 16u) { r.base = lane; r.stride = 16u; r.ntrits = 5u; }
    else if (lane < 24u) { r.base = 80u + (lane - 16u); r.stride = 8u; r.ntrits = 5u; }
    else { r.base = 120u + (min(lane, 25u) - 24u); r.stride = 2u; r.ntrits = 4u; }
    return r;
}

// This lane's share of one plane at word w0, times the plane's scale.
float plane_part(uint w0, LaneRole r, uint xb) {
    uint b = (W(w0 + (r.byte_ >> 2u)) >> (8u * (r.byte_ & 3u))) & 255u;
    // t * x with t in {-1, 0, 1} is exact as an FMA, so this is still add-only arithmetic.
    float s = 0.0;
    const uint pow3[5] = uint[5](1u, 3u, 9u, 27u, 81u);
    for (uint n = 0u; n < 4u; ++n) {
        float t = float(int((((b * pow3[n]) & 255u) * 3u) >> 8u) - 1);
        s = fma(t, XS(xb + r.base + n * r.stride), s);
    }
    if (r.ntrits == 5u) {
        float t = float(int((((b * 81u) & 255u) * 3u) >> 8u) - 1);
        s = fma(t, XS(xb + r.base + 4u * r.stride), s);
    }
    float d = unpackHalf2x16(W(w0 + 6u) >> 16u).x;
    return s * d;
}

// Dot of one row (nb blocks of 128) with X: a 32-lane group walks the blocks, each lane keeping its byte role.
float row_dot(uint row_w, uint nb, uint lane, uint xbase) {
    LaneRole r = lane_role(lane);
    float acc = 0.0;
    if (r.on) {
        for (uint blk = 0u; blk < nb; ++blk) {
            uint w0 = row_w + blk * BLOCK_WORDS;
            acc += plane_part(w0, r, xbase + blk * 128u);
#if PLANES == 2
            acc += plane_part(w0 + 7u, r, xbase + blk * 128u);
#endif
        }
    }
    return acc;
}

// Two-input forms for the token-pair (draft head) step: one read of the weights serves both positions.
// Plane count comes at run time (1 or 2), from the slot's info word.
vec2 plane_part2(uint w0, LaneRole r, uint xa, uint xb) {
    uint b = (W(w0 + (r.byte_ >> 2u)) >> (8u * (r.byte_ & 3u))) & 255u;
    vec2 s = vec2(0.0);
    const uint pow3[5] = uint[5](1u, 3u, 9u, 27u, 81u);
    for (uint n = 0u; n < 4u; ++n) {
        float t = float(int((((b * pow3[n]) & 255u) * 3u) >> 8u) - 1);
        uint o = r.base + n * r.stride;
        s.x = fma(t, XS(xa + o), s.x);
        s.y = fma(t, XS(xb + o), s.y);
    }
    if (r.ntrits == 5u) {
        float t = float(int((((b * 81u) & 255u) * 3u) >> 8u) - 1);
        uint o = r.base + 4u * r.stride;
        s.x = fma(t, XS(xa + o), s.x);
        s.y = fma(t, XS(xb + o), s.y);
    }
    float d = unpackHalf2x16(W(w0 + 6u) >> 16u).x;
    return s * d;
}

vec2 row_dot2(uint row_w, uint nb, uint planes, uint lane, uint xa, uint xb) {
    LaneRole r = lane_role(lane);
    vec2 acc = vec2(0.0);
    uint bw = 7u * planes;
    if (r.on) {
        for (uint blk = 0u; blk < nb; ++blk) {
            uint w0 = row_w + blk * bw;
            acc += plane_part2(w0, r, xa + blk * 128u, xb + blk * 128u);
            if (planes == 2u) acc += plane_part2(w0 + 7u, r, xa + blk * 128u, xb + blk * 128u);
        }
    }
    return acc;
}
