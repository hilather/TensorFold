// Reference decoders for the tritspeed v2 expert gears, and a generator of test vectors for ts_gears.zig.
//
// dequantize_row_tq1_0 is llama.cpp's (ggml/src/ggml-quants.c, MIT, Copyright (c) 2023-2026 The ggml authors).
// dequantize_row_ts_{lm9,lm16,ptq1_0,ptq2_0}, ggml_ts_dequant_ptq1_0_block and the default codebooks are tritspeed's (patch 0010 of
// github.com/hilather/tritspeed, MIT, Copyright (c) 2026 Matt Brewer). They are copied unchanged apart from the
// fp16 conversion, which uses the compiler's _Float16 in place of GGML_FP16_TO_FP32 (both are exact).
//
// Usage: ts_gears_ref <out file> [seed]
// Writes, per case: u8 gear (0 tq1_0, 1 lm9, 2 lm16, 3 ptq1_0, 4 ptq2_0), u32 block count, the raw blocks, then the decoded floats.

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef uint16_t ggml_half;
#define QK_K 256

static float fp16_to_fp32(ggml_half h) {
    _Float16 f;
    memcpy(&f, &h, 2);
    return (float) f;
}
#define GGML_FP16_TO_FP32(x) fp16_to_fp32(x)

typedef struct {
    uint8_t qs[(QK_K - 4 * QK_K / 64) / 5];
    uint8_t qh[QK_K / 64];
    ggml_half d;
} block_tq1_0;
_Static_assert(sizeof(block_tq1_0) == 54, "tq1_0");

#define QK_TS_LM9 256
typedef struct {
    uint16_t qs[48];
    uint8_t qh[8];
    ggml_half d;
} block_ts_lm9;
_Static_assert(sizeof(block_ts_lm9) == 106, "lm9");

#define QK_TS_LM16 256
typedef struct {
    uint8_t qs[128];
    ggml_half d;
} block_ts_lm16;
_Static_assert(sizeof(block_ts_lm16) == 130, "lm16");

#define QK_TS_PTQ1_0 128
typedef struct {
    uint8_t qs[26];
    ggml_half d;
} block_ts_ptq1_0;
_Static_assert(sizeof(block_ts_ptq1_0) == 28, "ptq1_0");

#define QK_TS_PTQ2_0 128
typedef struct {
    block_ts_ptq1_0 p1;
    block_ts_ptq1_0 p2;
} block_ts_ptq2_0;
_Static_assert(sizeof(block_ts_ptq2_0) == 56, "ptq2_0");

static const float g_ts_lm9_cb[9] = {
    -2.2515f, -1.4738f, -0.9171f, -0.4424f, 0.0f,
     0.4424f,  0.9171f,  1.4738f,  2.2515f
};
static const float g_ts_lm16_cb[16] = {
    -2.7326f, -2.0690f, -1.6180f, -1.2562f, -0.9424f, -0.6568f, -0.3881f, -0.1284f,
     0.1284f,  0.3881f,  0.6568f,  0.9424f,  1.2562f,  1.6180f,  2.0690f,  2.7326f
};

// ---- llama.cpp, verbatim
static void dequantize_row_tq1_0(const block_tq1_0 * x, float * y, int64_t k) {
    const int64_t nb = k / QK_K;
    const uint8_t pow3[6] = {1, 3, 9, 27, 81, 243};
    for (int64_t i = 0; i < nb; ++i) {
        const float d = GGML_FP16_TO_FP32(x[i].d);
        for (size_t j = 0; j < sizeof(x->qs) - sizeof(x->qs) % 32; j += 32) {
            for (size_t n = 0; n < 5; ++n) {
                for (size_t m = 0; m < 32; ++m) {
                    uint8_t q = x[i].qs[j + m] * pow3[n];
                    int16_t xi = ((uint16_t) q * 3) >> 8;
                    *y++ = (float) (xi - 1) * d;
                }
            }
        }
        for (size_t j = sizeof(x->qs) - sizeof(x->qs) % 32; j < sizeof(x->qs); j += 16) {
            for (size_t n = 0; n < 5; ++n) {
                for (size_t m = 0; m < 16; ++m) {
                    uint8_t q = x[i].qs[j + m] * pow3[n];
                    int16_t xi = ((uint16_t) q * 3) >> 8;
                    *y++ = (float) (xi - 1) * d;
                }
            }
        }
        for (size_t n = 0; n < 4; ++n) {
            for (size_t j = 0; j < sizeof(x->qh); ++j) {
                uint8_t q = x[i].qh[j] * pow3[n];
                int16_t xi = ((uint16_t) q * 3) >> 8;
                *y++ = (float) (xi - 1) * d;
            }
        }
    }
}

// ---- tritspeed patch 0010, verbatim
static void dequantize_row_ts_lm9(const block_ts_lm9 * x, float * y, int64_t k) {
    const int64_t nb = k / QK_TS_LM9;
    const float * cb = g_ts_lm9_cb;
    for (int64_t i = 0; i < nb; ++i) {
        const float d = GGML_FP16_TO_FP32(x[i].d);
        float * yo = y + i * QK_TS_LM9;
        for (int m = 0; m < 32; ++m) {
            uint32_t w = (uint32_t) x[i].qs[m];
            for (int n = 0; n < 5; ++n) {
                const uint32_t p = w * 9u;
                const uint8_t dig = (uint8_t)(p >> 16);
                w = p & 0xFFFFu;
                yo[n * 32 + m] = cb[dig < 9u ? dig : 4u] * d;
            }
        }
        for (int m = 0; m < 16; ++m) {
            uint32_t w = (uint32_t) x[i].qs[32 + m];
            for (int n = 0; n < 5; ++n) {
                const uint32_t p = w * 9u;
                const uint8_t dig = (uint8_t)(p >> 16);
                w = p & 0xFFFFu;
                yo[160 + n * 16 + m] = cb[dig < 9u ? dig : 4u] * d;
            }
        }
        for (int j = 0; j < 8; ++j) {
            const uint8_t lo = (uint8_t)(x[i].qh[j] & 0x0Fu);
            const uint8_t hi = (uint8_t)(x[i].qh[j] >> 4);
            yo[240 + j] = cb[lo < 9u ? lo : 4u] * d;
            yo[248 + j] = cb[hi < 9u ? hi : 4u] * d;
        }
    }
}

static void dequantize_row_ts_lm16(const block_ts_lm16 * x, float * y, int64_t k) {
    const int64_t nb = k / QK_TS_LM16;
    const float * cb = g_ts_lm16_cb;
    for (int64_t i = 0; i < nb; ++i) {
        const float d = GGML_FP16_TO_FP32(x[i].d);
        float * yo = y + i * QK_TS_LM16;
        for (int g = 0; g < 8; ++g) {
            for (int j = 0; j < 16; ++j) {
                const uint8_t b = x[i].qs[16 * g + j];
                yo[32 * g + j]      = cb[b & 0x0Fu] * d;
                yo[32 * g + 16 + j] = cb[b >> 4]    * d;
            }
        }
    }
}

static void ggml_ts_dequant_ptq1_0_block(const block_ts_ptq1_0 * src, float * yo, bool accumulate) {
    static const uint8_t pow3[5] = { 1, 3, 9, 27, 81 };
    const float d = GGML_FP16_TO_FP32(src->d);

    for (int n = 0; n < 5; ++n) {
        for (int m = 0; m < 16; ++m) {
            const uint8_t q = (uint8_t)(src->qs[m] * pow3[n]);
            const int t = (int)(((uint16_t) q * 3u) >> 8) - 1;
            const float val = (float) t * d;
            if (accumulate) yo[n * 16 + m] += val; else yo[n * 16 + m] = val;
        }
    }
    for (int n = 0; n < 5; ++n) {
        for (int m = 0; m < 8; ++m) {
            const uint8_t q = (uint8_t)(src->qs[16 + m] * pow3[n]);
            const int t = (int)(((uint16_t) q * 3u) >> 8) - 1;
            const float val = (float) t * d;
            if (accumulate) yo[80 + n * 8 + m] += val; else yo[80 + n * 8 + m] = val;
        }
    }
    for (int n = 0; n < 4; ++n) {
        for (int m = 0; m < 2; ++m) {
            const uint8_t q = (uint8_t)(src->qs[24 + m] * pow3[n]);
            const int t = (int)(((uint16_t) q * 3u) >> 8) - 1;
            const float val = (float) t * d;
            if (accumulate) yo[120 + n * 2 + m] += val; else yo[120 + n * 2 + m] = val;
        }
    }
}

static void dequantize_row_ts_ptq1_0(const block_ts_ptq1_0 * x, float * y, int64_t k) {
    const int64_t nb = k / QK_TS_PTQ1_0;
    for (int64_t i = 0; i < nb; ++i) {
        ggml_ts_dequant_ptq1_0_block(&x[i], y + i * 128, false);
    }
}

static void dequantize_row_ts_ptq2_0(const block_ts_ptq2_0 * x, float * y, int64_t k) {
    const int64_t nb = k / QK_TS_PTQ2_0;
    for (int64_t i = 0; i < nb; ++i) {
        ggml_ts_dequant_ptq1_0_block(&x[i].p1, y + i * 128, false);
        ggml_ts_dequant_ptq1_0_block(&x[i].p2, y + i * 128, true);
    }
}

// ---- vector generator
static uint64_t rng_state;
static uint32_t rnd(void) {
    rng_state = rng_state * 6364136223846793005ULL + 1442695040888963407ULL;
    return (uint32_t) (rng_state >> 33);
}

// A finite fp16 scale, positive or negative, over a wide range of magnitudes (zero and subnormals included).
static ggml_half rnd_scale(void) {
    for (;;) {
        ggml_half h = (ggml_half) rnd();
        if (((h >> 10) & 0x1F) != 0x1F) return h;
    }
}

static void emit(FILE * f, uint8_t gear, const void * blocks, size_t bsize, uint32_t nb, size_t qk, const float * vals) {
    fwrite(&gear, 1, 1, f);
    fwrite(&nb, 4, 1, f);
    fwrite(blocks, bsize, nb, f);
    fwrite(vals, 4, (size_t) nb * qk, f);
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <out file> [seed]\n", argv[0]);
        return 2;
    }
    rng_state = argc > 2 ? strtoull(argv[2], NULL, 10) : 404;
    FILE * f = fopen(argv[1], "wb");
    if (!f) {
        perror(argv[1]);
        return 1;
    }
    enum { NB = 512 };
    static float vals[NB * QK_K];

    for (int rep = 0; rep < 4; ++rep) {
        static block_tq1_0 t[NB];
        for (int i = 0; i < NB; ++i) {
            for (size_t j = 0; j < sizeof t[i].qs; ++j) t[i].qs[j] = (uint8_t) rnd();
            for (size_t j = 0; j < sizeof t[i].qh; ++j) t[i].qh[j] = (uint8_t) rnd();
            t[i].d = rnd_scale();
        }
        dequantize_row_tq1_0(t, vals, (int64_t) NB * QK_K);
        emit(f, 0, t, sizeof t[0], NB, QK_K, vals);

        static block_ts_lm9 l9[NB];
        for (int i = 0; i < NB; ++i) {
            for (int j = 0; j < 48; ++j) l9[i].qs[j] = (uint16_t) rnd();
            for (int j = 0; j < 8; ++j) l9[i].qh[j] = (uint8_t) rnd();  // nibbles 9..15 exercise the clamp to 4
            l9[i].d = rnd_scale();
        }
        dequantize_row_ts_lm9(l9, vals, (int64_t) NB * QK_K);
        emit(f, 1, l9, sizeof l9[0], NB, QK_K, vals);

        static block_ts_lm16 l16[NB];
        for (int i = 0; i < NB; ++i) {
            for (int j = 0; j < 128; ++j) l16[i].qs[j] = (uint8_t) rnd();
            l16[i].d = rnd_scale();
        }
        dequantize_row_ts_lm16(l16, vals, (int64_t) NB * QK_K);
        emit(f, 2, l16, sizeof l16[0], NB, QK_K, vals);

        static block_ts_ptq1_0 p1[NB];
        for (int i = 0; i < NB; ++i) {
            for (int j = 0; j < 26; ++j) p1[i].qs[j] = (uint8_t) rnd();
            p1[i].d = rnd_scale();
        }
        dequantize_row_ts_ptq1_0(p1, vals, (int64_t) NB * 128);
        emit(f, 3, p1, sizeof p1[0], NB, 128, vals);

        static block_ts_ptq2_0 p2[NB];
        for (int i = 0; i < NB; ++i) {
            for (int j = 0; j < 26; ++j) p2[i].p1.qs[j] = (uint8_t) rnd();
            for (int j = 0; j < 26; ++j) p2[i].p2.qs[j] = (uint8_t) rnd();
            p2[i].p1.d = rnd_scale();
            p2[i].p2.d = rnd_scale();
        }
        dequantize_row_ts_ptq2_0(p2, vals, (int64_t) NB * 128);
        emit(f, 4, p2, sizeof p2[0], NB, 128, vals);
    }
    if (fclose(f) != 0) {
        perror("fclose");
        return 1;
    }
    return 0;
}
