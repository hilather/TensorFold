// Ternary-plane (tritspeed ts_ptq1_0 / ts_ptq2_0) expert helpers shared by the moe_ptq_* kernels.
// A ts_ptq1_0 block is 7 words: bytes 0..25 hold 128 trits (16 x 5, 8 x 5, 2 x 4), bytes 26..27 the fp16 scale d.
// Trit n of byte b is ((uint8(b * 3^n) * 3) >> 8) - 1, and lands at weight n*16+m, 80+n*8+m or 120+n*2+m.
// A ts_ptq2_0 block is two such blocks (plane 1, then plane 2), 14 words.

#ifndef PLANES
#define PLANES 1
#endif
#define BLOCK_WORDS (7u * PLANES)

// Sum over the 5 trits of byte b (index base + n*stride) of t * x, with t in {-1, 0, 1}.
float trit5(uint b, uint base, uint stride, uint ntrits) {
    float s = 0.0;
    uint p = 1u;
    for (uint n = 0u; n < ntrits; ++n) {
        uint q = (b * p) & 255u;
        int t = int((q * 3u) >> 8u) - 1;
        s += (t > 0) ? XS(base + n * stride) : ((t < 0) ? -XS(base + n * stride) : 0.0);
        p *= 3u;
    }
    return s;
}

// One lane's share of one plane of one block: half 0 is bytes 0..15 (weights 0..79), half 1 bytes 16..25
// (weights 80..127). Returns the plane's partial times its scale.
float plane_half(uint w0, uint half_, uint xb) {
    float s = 0.0;
    if (half_ == 0u) {
        for (uint wi = 0u; wi < 4u; ++wi) {
            uint w = W(w0 + wi);
            for (uint k = 0u; k < 4u; ++k) s += trit5((w >> (8u * k)) & 255u, xb + wi * 4u + k, 16u, 5u);
        }
    } else {
        for (uint wi = 0u; wi < 2u; ++wi) {
            uint w = W(w0 + 4u + wi);
            for (uint k = 0u; k < 4u; ++k) s += trit5((w >> (8u * k)) & 255u, xb + 80u + wi * 4u + k, 8u, 5u);
        }
        uint w6 = W(w0 + 6u);
        s += trit5(w6 & 255u, xb + 120u, 2u, 4u);
        s += trit5((w6 >> 8u) & 255u, xb + 121u, 2u, 4u);
    }
    float d = unpackHalf2x16(W(w0 + 6u) >> 16u).x;
    return s * d;
}

// Dot of one row (nb blocks of 128) with X, lanes [0, lpr) of a group of lpr lanes; lane j takes block j/2, half j%2.
float row_dot(uint row_w, uint nb, uint lane, uint lpr, uint xbase) {
    float acc = 0.0;
    for (uint j = lane; j < 2u * nb; j += lpr) {
        uint blk = j >> 1u;
        uint h = j & 1u;
        uint w0 = row_w + blk * BLOCK_WORDS;
        float v = plane_half(w0, h, xbase + blk * 128u);
#if PLANES == 2
        v += plane_half(w0 + 7u, h, xbase + blk * 128u);
#endif
        acc += v;
    }
    return acc;
}

float group_reduce(float v, uint lpr) {
    for (uint o = lpr >> 1u; o > 0u; o >>= 1u) v += subgroupShuffleXor(v, o);
    return v;
}
