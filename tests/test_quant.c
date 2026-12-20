#include "quant.h"
#include "kv_tq4.h"
#include "gguf.h"
#include "gpu.h"
#include "engine_int.h"
#include "pool.h"
#include "check.h"
#include <math.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

static uint64_t rs = 88172645463325252ull;
static uint64_t rnd64(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs; }
static float frand(void) { return (float)(rnd64() >> 40) / 16777216.0f * 2.0f - 1.0f; }

static void test_f16(void) {
    const float vals[] = { 0.0f, 1.0f, -2.0f, 0.5f, 65504.0f, -65504.0f, 6.1e-5f, 1e-7f, 3.14159f, 1234.5f };
    for (unsigned i = 0; i < sizeof vals / sizeof *vals; i++) {
        float r = lf_f16_to_f32(lf_f32_to_f16(vals[i]));
        CHECK_MSG(fabsf(r - vals[i]) <= fabsf(vals[i]) * 1.0f / 1024.0f + 6e-8f, "%g -> %g", vals[i], r);
    }
    CHECK(isinf(lf_f16_to_f32(lf_f32_to_f16(1e6f))));
    for (int i = 0; i < 20000; i++) {
        float x = frand() * 100.0f, r = lf_f16_to_f32(lf_f32_to_f16(x));
        CHECK(fabsf(r - x) <= fabsf(x) / 2048.0f + 6e-8f);
    }
    for (uint32_t h = 0; h < 0x7c00; h += 7) {                      /* exact round trip of all finite halves */
        float f = lf_f16_to_f32((uint16_t)h);
        if (lf_f32_to_f16(f) != h) { CHECK_MSG(0, "half %04x did not round-trip", h); break; }
    }
}

static void test_q8(void) {
    float x[64]; block_q8 q[2];
    for (int i = 0; i < 64; i++) x[i] = frand() * 3.0f;
    x[5] = 7.0f;
    quantize_q8(x, q, 64);
    CHECK(q[0].qs[5] == 127);
    for (int b = 0; b < 2; b++) for (int j = 0; j < QK; j++)
        CHECK(fabsf(x[b * QK + j] - q[b].d * q[b].qs[j]) <= q[b].d * 0.5f + 1e-6f);
    float z[32] = { 0 }; block_q8 zq; quantize_q8(z, &zq, 32);
    CHECK(zq.d == 0.0f);
    for (int j = 0; j < QK; j++) CHECK(zq.qs[j] == 0);
}

static void test_q4_roundtrip(void) {
    enum { N = 256 };
    float x[N], y[N]; block_q4_0 b[N / QK];
    for (int i = 0; i < N; i++) x[i] = frand() * 2.0f;
    quantize_row_q4_0(x, b, N);
    dequant_row_q4_0(b, y, N);
    for (int k = 0; k < N / QK; k++) {
        float d = fabsf(lf_f16_to_f32(b[k].d));
        for (int j = 0; j < QK; j++) CHECK_MSG(fabsf(x[k * QK + j] - y[k * QK + j]) <= d * 1.01f + 1e-6f, "blk %d el %d", k, j);
    }
}

static void test_dot_kernels(void) {
    for (int nb = 1; nb <= 70; nb += (nb < 10 ? 1 : 9)) {
        for (int trial = 0; trial < 30; trial++) {
            block_q4_0 w[70]; block_q8 a[70];
            for (int i = 0; i < nb; i++) {
                w[i].d = lf_f32_to_f16(frand() * 0.2f);
                for (int j = 0; j < 16; j++) w[i].qs[j] = (uint8_t)rnd64();
                a[i].d = frand() * 0.1f;
                for (int j = 0; j < QK; j++) a[i].qs[j] = (int8_t)(trial % 3 == 0 ? (rnd64() & 1 ? 127 : -127) : (int)(rnd64() % 255) - 127);
            }
            if (trial == 1) for (int i = 0; i < nb; i++) memset(w[i].qs, 0xFF, 16);   /* all +7 */
            if (trial == 2) for (int i = 0; i < nb; i++) memset(w[i].qs, 0x00, 16);   /* all -8 */
            float r = dot_q4_0_ref(nb, w, a), v2 = dot_q4_0_avx2(nb, w, a), v3 = dot_q4_0_vnni(nb, w, a);
            CHECK_MSG(memcmp(&r, &v2, 4) == 0, "ref=%a avx2=%a nb=%d", r, v2, nb);
            CHECK_MSG(memcmp(&r, &v3, 4) == 0, "ref=%a vnni=%a nb=%d", r, v3, nb);
            double ex = 0, mag = 0;
            for (int i = 0; i < nb; i++) {
                double wd = lf_f16_to_f32(w[i].d);
                for (int j = 0; j < QK; j++) {
                    int q = j < 16 ? (w[i].qs[j] & 15) - 8 : (w[i].qs[j - 16] >> 4) - 8;
                    double term = wd * q * (double)a[i].d * a[i].qs[j];
                    ex += term; mag += fabs(term);
                }
            }
            /* integer block sums are exact; only float accumulation rounds, bounded by the term magnitude */
            CHECK_MSG(fabs((double)r - ex) <= 2e-6 * mag + 1e-9, "ref=%g exact=%g mag=%g", r, ex, mag);
        }
    }
    const char *nm; dot_q4_fn f = quant_pick_q4_kernel(&nm);
    CHECK(f != NULL && nm != NULL);
}

static void test_dot4(void) {
    for (int nb = 1; nb <= 70; nb += (nb < 6 ? 1 : 11)) {
        for (int trial = 0; trial < 20; trial++) {
            block_q4_0 w[4 * 70]; block_q8 a[70];
            for (int i = 0; i < 4 * nb; i++) {
                w[i].d = lf_f32_to_f16(frand() * 0.2f);
                for (int j = 0; j < 16; j++) w[i].qs[j] = (uint8_t)rnd64();
            }
            for (int i = 0; i < nb; i++) { a[i].d = frand() * 0.1f; for (int j = 0; j < QK; j++) a[i].qs[j] = (int8_t)((int)(rnd64() % 255) - 127); }
            float o_ref[4], o2[4], o3[4], o4[4];
            dot4_q4_0_ref(nb, w, nb, a, o_ref); dot4_q4_0_avx2(nb, w, nb, a, o2); dot4_q4_0_vnni(nb, w, nb, a, o3);
            quant_pick_q4_kernel4()(nb, w, nb, a, o4);
            for (int r = 0; r < 4; r++) {
                float single = dot_q4_0_ref(nb, w + (size_t)r * nb, a);     /* each row == the 1-row kernel, bit for bit */
                CHECK(memcmp(&single, &o_ref[r], 4) == 0);
                CHECK_MSG(memcmp(&single, &o2[r], 4) == 0, "avx2 x4 row %d nb=%d", r, nb);
                CHECK_MSG(memcmp(&single, &o3[r], 4) == 0, "vnni x4 row %d nb=%d", r, nb);
                CHECK(memcmp(&single, &o4[r], 4) == 0);
            }
        }
    }
}

static void test_dot8_repack(void) {
    for (int nb = 1; nb <= 64; nb += (nb < 6 ? 1 : 13)) {
        for (int trial = 0; trial < 15; trial++) {
            block_q4_0 w[8 * 64]; uint8_t wqs[64 * 128]; uint16_t wd[64 * 8];
            float x[4 * 64 * QK]; block_q8 a[4 * 64];
            for (int i = 0; i < 8 * nb; i++) {
                w[i].d = lf_f32_to_f16(frand() * 0.2f);
                for (int j = 0; j < 16; j++) w[i].qs[j] = (uint8_t)rnd64();
            }
            for (int i = 0; i < 4 * nb * QK; i++) x[i] = frand() * 2.0f;
            quantize_q8(x, a, 4 * nb * QK);
            repack_q4_0(w, nb, 8, wqs, wd);
            float o_ref[8], o2[8], o3[8];
            dot8_q4_0_ref(nb, wqs, wd, a, o_ref);
            dot8_q4_0_avx2(nb, wqs, wd, a, o2);
            dot8_q4_0_vnni(nb, wqs, wd, a, o3);
            for (int r = 0; r < 8; r++) {
                CHECK_MSG(memcmp(&o_ref[r], &o2[r], 4) == 0, "dot8 avx2 row %d nb=%d", r, nb);
                CHECK_MSG(memcmp(&o_ref[r], &o3[r], 4) == 0, "dot8 vnni row %d nb=%d", r, nb);
                float s1 = dot_q4_0_ref(nb, w + (size_t)r * nb, a);
                CHECK_MSG(fabsf(o_ref[r] - s1) <= fabsf(s1) * 1e-4f + 5e-5f, "dot8=%g s1=%g", o_ref[r], s1);
            }
            float m_ref[4][8], m2[4][8], m3[4][8];
            dot8x4_q4_0_ref(nb, wqs, wd, a, nb, m_ref);
            dot8x4_q4_0_avx2(nb, wqs, wd, a, nb, m2);
            dot8x4_q4_0_vnni(nb, wqs, wd, a, nb, m3);
            for (int t = 0; t < 4; t++) {
                float ot[8];
                dot8_q4_0_ref(nb, wqs, wd, a + (size_t)t * nb, ot);
                for (int r = 0; r < 8; r++) {
                    CHECK(memcmp(&ot[r], &m_ref[t][r], 4) == 0);
                    CHECK(memcmp(&ot[r], &m2[t][r], 4) == 0);
                    CHECK(memcmp(&ot[r], &m3[t][r], 4) == 0);
                }
            }
            /* test gemm8 across odd token count (ntok=9 -> exercises 6-tok + 2-tok + 1-tok paths) */
            {
                float xg[9 * 64 * QK]; block_q8 ag[9 * 64];
                for (int i = 0; i < 9 * nb * QK; i++) xg[i] = frand() * 2.0f;
                quantize_q8(xg, ag, 9 * nb * QK);
                float g_ref[9][8], g2[9][8], g3[9][8];
                gemm8_q4_0_ref(nb, wqs, wd, ag, nb, 9, &g_ref[0][0], 8, 0, 8);
                gemm8_q4_0_avx2(nb, wqs, wd, ag, nb, 9, &g2[0][0], 8, 0, 8);
                gemm8_q4_0_vnni(nb, wqs, wd, ag, nb, 9, &g3[0][0], 8, 0, 8);
                for (int t = 0; t < 9; t++) {
                    float ot[8];
                    dot8_q4_0_ref(nb, wqs, wd, ag + (size_t)t * nb, ot);
                    for (int r = 0; r < 8; r++) {
                        CHECK(memcmp(&ot[r], &g_ref[t][r], 4) == 0);
                        CHECK(memcmp(&ot[r], &g2[t][r], 4) == 0);
                        CHECK(memcmp(&ot[r], &g3[t][r], 4) == 0);
                    }
                }
            }
            /* test dot16 */
            {
                block_q4_0 w16[16 * 64]; uint8_t wqs16[2 * 64 * 128]; uint16_t wd16[2 * 64 * 8];
                for (int i = 0; i < 16 * nb; i++) {
                    w16[i].d = lf_f32_to_f16(frand() * 0.2f);
                    for (int j = 0; j < 16; j++) w16[i].qs[j] = (uint8_t)rnd64();
                }
                repack_q4_0(w16, nb, 16, wqs16, wd16);
                float d16_ref[16], d16_2[16], d16_3[16];
                dot16_q4_0_ref(nb, wqs16, wd16, wqs16 + nb * 128, wd16 + nb * 8, a, d16_ref);
                dot16_q4_0_avx2(nb, wqs16, wd16, wqs16 + nb * 128, wd16 + nb * 8, a, d16_2);
                dot16_q4_0_vnni(nb, wqs16, wd16, wqs16 + nb * 128, wd16 + nb * 8, a, d16_3);
                for (int r = 0; r < 16; r++) {
                    CHECK(memcmp(&d16_ref[r], &d16_2[r], 4) == 0);
                    CHECK(memcmp(&d16_ref[r], &d16_3[r], 4) == 0);
                }
            }
        }
    }
}

static void test_small_batch_q4(void) {
    for (int nb = 1; nb <= 40; nb += (nb < 6 ? 1 : 11)) {
        block_q4_0 w16[16 * 40]; uint8_t wqs16[2 * 40 * 128]; uint16_t wd16[2 * 40 * 8];
        for (int i = 0; i < 16 * nb; i++) {
            w16[i].d = lf_f32_to_f16(frand() * 0.2f);
            for (int j = 0; j < 16; j++) w16[i].qs[j] = (uint8_t)rnd64();
        }
        repack_q4_0(w16, nb, 16, wqs16, wd16);
        float x[8 * 40 * QK]; block_q8 a[8 * 40];
        for (int i = 0; i < 8 * nb * QK; i++) x[i] = frand() * 2.0f;
        quantize_q8(x, a, 8 * nb * QK);

        for (int ntok = 1; ntok <= 8; ntok++) {
            float g8_ref[8][8], g8_2[8][8], g8_3[8][8];
            gemm8_q4_0_ref(nb, wqs16, wd16, a, nb, ntok, &g8_ref[0][0], 8, 0, 8);
            gemm8_q4_0_avx2(nb, wqs16, wd16, a, nb, ntok, &g8_2[0][0], 8, 0, 8);
            gemm8_q4_0_vnni(nb, wqs16, wd16, a, nb, ntok, &g8_3[0][0], 8, 0, 8);
            for (int t = 0; t < ntok; t++) {
                for (int r = 0; r < 8; r++) {
                    CHECK_MSG(memcmp(&g8_ref[t][r], &g8_2[t][r], 4) == 0, "gemm8 avx2 ntok=%d t=%d r=%d", ntok, t, r);
                    CHECK_MSG(memcmp(&g8_ref[t][r], &g8_3[t][r], 4) == 0, "gemm8 vnni ntok=%d t=%d r=%d", ntok, t, r);
                }
            }
            /* partial r_off / nout slice */
            float gp_ref[8][5], gp_3[8][5];
            gemm8_q4_0_ref(nb, wqs16, wd16, a, nb, ntok, &gp_ref[0][0], 5, 2, 5);
            gemm8_q4_0_vnni(nb, wqs16, wd16, a, nb, ntok, &gp_3[0][0], 5, 2, 5);
            for (int t = 0; t < ntok; t++)
                for (int r = 0; r < 5; r++)
                    CHECK_MSG(memcmp(&gp_ref[t][r], &gp_3[t][r], 4) == 0, "gemm8 partial ntok=%d t=%d r=%d", ntok, t, r);

            float g16_ref[8][16], g16_2[8][16], g16_3[8][16];
            gemm16_q4_0_ref(nb, wqs16, wd16, wqs16 + nb * 128, wd16 + nb * 8, a, nb, ntok, &g16_ref[0][0], 16);
            gemm16_q4_0_avx2(nb, wqs16, wd16, wqs16 + nb * 128, wd16 + nb * 8, a, nb, ntok, &g16_2[0][0], 16);
            gemm16_q4_0_vnni(nb, wqs16, wd16, wqs16 + nb * 128, wd16 + nb * 8, a, nb, ntok, &g16_3[0][0], 16);
            for (int t = 0; t < ntok; t++) {
                for (int r = 0; r < 16; r++) {
                    CHECK_MSG(memcmp(&g16_ref[t][r], &g16_2[t][r], 4) == 0, "gemm16 avx2 ntok=%d t=%d r=%d", ntok, t, r);
                    CHECK_MSG(memcmp(&g16_ref[t][r], &g16_3[t][r], 4) == 0, "gemm16 vnni ntok=%d t=%d r=%d", ntok, t, r);
                }
            }

            float d2_ref[8][2], d2_2[8][2], d2_3[8][2], d2_p[8][2];
            dot2xN_q4_0_ref(nb, w16, nb, a, nb, ntok, d2_ref);
            dot2xN_q4_0_avx2(nb, w16, nb, a, nb, ntok, d2_2);
            dot2xN_q4_0_vnni(nb, w16, nb, a, nb, ntok, d2_3);
            quant_pick_q4_kernel2xN()(nb, w16, nb, a, nb, ntok, d2_p);
            for (int t = 0; t < ntok; t++) {
                for (int r = 0; r < 2; r++) {
                    CHECK_MSG(memcmp(&d2_ref[t][r], &d2_2[t][r], 4) == 0, "dot2xN avx2 ntok=%d t=%d r=%d", ntok, t, r);
                    CHECK_MSG(memcmp(&d2_ref[t][r], &d2_3[t][r], 4) == 0, "dot2xN vnni ntok=%d t=%d r=%d", ntok, t, r);
                    CHECK_MSG(memcmp(&d2_ref[t][r], &d2_p[t][r], 4) == 0, "dot2xN pick ntok=%d t=%d r=%d", ntok, t, r);
                }
            }
        }
    }
}

/* inverse of the Q6_K layout: pack chosen values (0..63 means q-32) and scales into a block */
static void pack_q6(block_q6_K *b, const int v[256], const int8_t sc[16], float d) {
    memset(b, 0, sizeof *b);
    for (int h = 0; h < 2; h++)
        for (int l = 0; l < 32; l++) {
            const int *y = v + h * 128;
            int v1 = y[l], v2 = y[l + 32], v3 = y[l + 64], v4 = y[l + 96];
            b->ql[h * 64 + l] = (uint8_t)((v1 & 15) | ((v3 & 15) << 4));
            b->ql[h * 64 + l + 32] = (uint8_t)((v2 & 15) | ((v4 & 15) << 4));
            b->qh[h * 32 + l] = (uint8_t)((v1 >> 4) | ((v2 >> 4) << 2) | ((v3 >> 4) << 4) | ((v4 >> 4) << 6));
        }
    memcpy(b->sc, sc, 16);
    b->d = lf_f32_to_f16(d);
}
static void test_q6k(void) {
    for (int trial = 0; trial < 50; trial++) {
        int v[256]; int8_t sc[16]; block_q6_K b; float y[256];
        for (int i = 0; i < 256; i++) v[i] = (int)(rnd64() % 64);
        for (int i = 0; i < 16; i++) sc[i] = (int8_t)((int)(rnd64() % 255) - 127);
        float d = 0.01f + 0.01f * (trial % 7);
        pack_q6(&b, v, sc, d);
        dequant_row_q6_K(&b, y, 256);
        float dd = lf_f16_to_f32(b.d);
        for (int h = 0; h < 2; h++) for (int l = 0; l < 32; l++) {
            int is = l / 16;
            for (int sub = 0; sub < 4; sub++) {
                float ex = dd * (float)sc[h * 8 + is + 2 * sub] * (float)(v[h * 128 + l + 32 * sub] - 32);
                CHECK_MSG(y[h * 128 + l + 32 * sub] == ex, "h=%d l=%d sub=%d", h, l, sub);
            }
        }
    }
}

static void test_q6k_dot(void) {
    for (int nb = 1; nb <= 9; nb++) for (int trial = 0; trial < 40; trial++) {
        block_q6_K w[9]; block_q8K a[9]; float x[9 * 256];
        for (int b = 0; b < nb; b++) {
            for (unsigned i = 0; i < sizeof w[b].ql; i++) w[b].ql[i] = (uint8_t)rnd64();
            for (unsigned i = 0; i < sizeof w[b].qh; i++) w[b].qh[i] = (uint8_t)rnd64();
            for (int i = 0; i < 16; i++) w[b].sc[i] = (int8_t)(trial == 0 ? 127 : trial == 1 ? -128 : (int)(rnd64() % 255) - 127);
            w[b].d = lf_f32_to_f16(0.001f + 0.002f * (trial % 5));
        }
        for (int i = 0; i < nb * 256; i++) x[i] = frand() * (trial % 2 ? 5.0f : 0.1f);
        if (trial == 2) for (int i = 0; i < nb * 256; i++) x[i] = (i & 1) ? 3.0f : -3.0f;       /* saturating +-127 */
        quantize_q8K(x, a, nb * 256);
        float r = dot_q6_K_q8K_ref(nb, w, a), f = dot_q6_K_q8K(nb, w, a);
        CHECK_MSG(memcmp(&r, &f, 4) == 0, "ref=%a simd=%a nb=%d trial=%d", r, f, nb, trial);
        if (nb <= 2) {
            block_q6_K w4[4 * 2];
            for (int rr = 0; rr < 4; rr++) for (int b = 0; b < nb; b++) {
                w4[rr * nb + b] = w[b];
                w4[rr * nb + b].sc[0] = (int8_t)(w[b].sc[0] ^ rr);
            }
            float o4[4];
            dot4_q6_K_q8K(nb, w4, nb, a, o4);
            for (int rr = 0; rr < 4; rr++) {
                float r1 = dot_q6_K_q8K_ref(nb, w4 + rr * nb, a);
                CHECK(memcmp(&r1, &o4[rr], 4) == 0);
            }
        }
        double ex = 0, mag = 0; float row[256];
        for (int b = 0; b < nb; b++) {
            dequant_row_q6_K(&w[b], row, 256);
            for (int i = 0; i < 256; i++) { double t = (double)row[i] * a[b].d * a[b].qs[i]; ex += t; mag += fabs(t); }
        }
        CHECK_MSG(fabs((double)r - ex) <= 2e-6 * mag + 1e-9, "q6k dot %g vs exact %g (mag %g)", r, ex, mag);
        for (int b = 0; b < nb; b++) for (int g = 0; g < 16; g++) { int s = 0; for (int j = 0; j < 16; j++) s += a[b].qs[g * 16 + j]; CHECK(s == a[b].bsums[g]); }
    }
}

static void test_dot_f32(void) {
    for (int n = 1; n <= 300; n += 13) {
        float a[300], b[300]; double ex = 0;
        for (int i = 0; i < n; i++) { a[i] = frand(); b[i] = frand(); ex += (double)a[i] * b[i]; }
        CHECK(fabs(dot_f32(a, b, n) - ex) <= 1e-5 * (fabs(ex) + 1.0));
        float w4[4 * 300], o4[4];
        for (int r = 0; r < 4; r++)
            for (int i = 0; i < n; i++) w4[r * n + i] = frand();
        dot4_f32(n, w4, n, a, o4);
        for (int r = 0; r < 4; r++) {
            double ex4 = 0;
            for (int i = 0; i < n; i++) ex4 += (double)w4[r * n + i] * a[i];
            CHECK_MSG(fabs(o4[r] - ex4) <= 1e-5 * (fabs(ex4) + 1.0), "dot4_f32 n=%d r=%d", n, r);
        }
    }
}

/* ---- thread pool ---- */
static _Atomic int hits[8];
static void bump(void *ctx, int tid, int nt) { (void)nt; atomic_fetch_add(&hits[tid], *(int *)ctx); }

static void check_pool_runs(int nt) {
    enum { RUNS = 5000 };
    pool *p = pool_create(nt, 0);
    CHECK(p && pool_size(p) == nt);
    for (int i = 0; i < nt; i++) atomic_store(&hits[i], 0);
    int one = 1;
    for (int it = 0; it < RUNS; it++) {
        if (it == RUNS / 3) pool_set_spin(p, 0);
        if (it == 2 * RUNS / 3) pool_set_spin(p, 1);
        pool_run(p, bump, &one);
    }
    for (int i = 0; i < nt; i++)
        CHECK_MSG(atomic_load(&hits[i]) == RUNS, "nt=%d tid=%d hits=%d", nt, i, atomic_load(&hits[i]));
    pool_destroy(p);
}

static void test_pool(void) {
    for (int nt = 1; nt <= 4; nt++) check_pool_runs(nt);

    const char *env = getenv("XELLM_SPIN_ITERS");
    char *saved = env ? strdup(env) : NULL;
    CHECK(!env || saved);
    CHECK(setenv("XELLM_SPIN_ITERS", "0", 1) == 0);
    check_pool_runs(4);
    if (saved) {
        CHECK(setenv("XELLM_SPIN_ITERS", saved, 1) == 0);
        free(saved);
    } else {
        CHECK(unsetenv("XELLM_SPIN_ITERS") == 0);
    }

    for (int n = 0; n < 70; n++) for (int nt = 1; nt <= 5; nt++) for (int g = 1; g <= 4; g++) {
        int next = 0, ok = 1;
        for (int t = 0; t < nt; t++) { int lo, hi; pool_range(n, t, nt, g, &lo, &hi); if (lo != next && lo < hi) ok = 0; if (hi > lo) next = hi; }
        CHECK_MSG(ok && next == n, "n=%d nt=%d g=%d next=%d", n, nt, g, next);
    }
}

static void test_q8_0_kernels(void) {
    enum { NB = 4, N = NB * QK, R = 16, K = 6 };
    block_q8_0 w[R * NB];
    for (int r = 0; r < R; r++) for (int b = 0; b < NB; b++) {
        w[r * NB + b].d = lf_f32_to_f16(0.05f + 0.02f * ((r + b) % 7));
        for (int i = 0; i < QK; i++) w[r * NB + b].qs[i] = (int8_t)((int)(rnd64() % 255) - 127);
    }
    float x[K][N];
    block_q8 qx[K][NB];
    for (int t = 0; t < K; t++) {
        for (int i = 0; i < N; i++) x[t][i] = frand() * 2.0f;
        quantize_q8(x[t], qx[t], N);
    }

    /* dequant_row_q8_0 + dot_q8_0_f32 + dot4_q8_0_f32 */
    for (int r = 0; r < R; r++) {
        float row[N];
        dequant_row_q8_0(w + r * NB, row, N);
        double ex = 0;
        for (int i = 0; i < N; i++) ex += (double)row[i] * x[0][i];
        float d1 = dot_q8_0_f32(NB, w + r * NB, x[0]);
        CHECK_MSG(fabs((double)d1 - ex) <= 1e-4 * (fabs(ex) + 1.0), "dot_q8_0_f32 r=%d", r);
    }
    float o4[4];
    dot4_q8_0_f32(NB, w, NB, x[0], o4);
    for (int r = 0; r < 4; r++) {
        float d1 = dot_q8_0_f32(NB, w + r * NB, x[0]);
        CHECK_MSG(fabs(o4[r] - d1) <= 1e-5f * (fabsf(d1) + 1.0f), "dot4_q8_0_f32 r=%d", r);
    }

    /* repack_q8_0 + dot8_q8_0 / dot16_q8_0 / gemm8_q8_0 / gemm16_q8_0 */
    uint8_t *qs = aligned_alloc(64, (size_t)(R / 8) * NB * 256);
    uint16_t *d = aligned_alloc(64, (size_t)(R / 8) * NB * 8 * sizeof(uint16_t));
    repack_q8_0(w, NB, R, qs, d);
    float ref[K][R];
    for (int t = 0; t < K; t++) for (int r = 0; r < R; r++) {
        ref[t][r] = dot_q8_0_q8(NB, w + r * NB, qx[t]);
    }

    float y8[8];
    dot8_q8_0(NB, qs, d, qx[0], y8);
    for (int r = 0; r < 8; r++) CHECK_MSG(fabsf(y8[r] - ref[0][r]) <= 1e-4f * (fabsf(ref[0][r]) + 1.0f), "dot8_q8_0 r=%d", r);

    float y16[16];
    dot16_q8_0(NB, qs, d, qs + NB * 256, d + NB * 8, qx[0], y16);
    for (int r = 0; r < 16; r++) CHECK_MSG(fabsf(y16[r] - ref[0][r]) <= 1e-4f * (fabsf(ref[0][r]) + 1.0f), "dot16_q8_0 r=%d", r);

    float g8[K * 8], g16[K * 16];
    gemm8_q8_0(NB, qs, d, &qx[0][0], NB, K, g8, 8, 0, 8);
    gemm16_q8_0(NB, qs, d, qs + NB * 256, d + NB * 8, &qx[0][0], NB, K, g16, 16);
    for (int t = 0; t < K; t++) {
        for (int r = 0; r < 8; r++)  CHECK_MSG(fabsf(g8[t * 8 + r] - ref[t][r]) <= 1e-4f * (fabsf(ref[t][r]) + 1.0f), "gemm8_q8_0 t=%d r=%d", t, r);
        for (int r = 0; r < 16; r++) CHECK_MSG(fabsf(g16[t * 16 + r] - ref[t][r]) <= 1e-4f * (fabsf(ref[t][r]) + 1.0f), "gemm16_q8_0 t=%d r=%d", t, r);
    }
    free(qs);
    free(d);
}

static void test_q4_1_kernels(void) {
    enum { NB = 8, N = NB * QK, R = 16, K = 6 };
    block_q4_1 w[R * NB];
    for (int r = 0; r < R; r++) {
        float wf[N];
        for (int i = 0; i < N; i++) wf[i] = frand() * 2.5f + 0.3f * ((r % 3) - 1);
        quantize_row_q4_1(wf, w + r * NB, N);
        float dq[N], dq2[N];
        dequant_row_q4_1(w + r * NB, dq, N);
        quant_dequant_row(GT_Q4_1, w + r * NB, dq2, N);
        CHECK(memcmp(dq, dq2, sizeof dq) == 0);
        for (int b = 0; b < NB; b++) {
            float d = fabsf(lf_f16_to_f32(w[r * NB + b].d));
            for (int j = 0; j < QK; j++)
                CHECK_MSG(fabsf(wf[b * QK + j] - dq[b * QK + j]) <= d * 0.55f + 1e-5f,
                          "q4_1 roundtrip r=%d b=%d j=%d", r, b, j);
        }
    }

    float x[K][N];
    block_q8 qx[K][NB];
    for (int t = 0; t < K; t++) {
        for (int i = 0; i < N; i++) x[t][i] = frand() * 2.0f;
        quantize_q8(x[t], qx[t], N);
    }

    for (int r = 0; r < R; r++) {
        float row[N];
        dequant_row_q4_1(w + r * NB, row, N);
        double ex = 0;
        for (int i = 0; i < N; i++) ex += (double)row[i] * x[0][i];
        float d1 = dot_q4_1_f32(NB, w + r * NB, x[0]);
        CHECK_MSG(fabs((double)d1 - ex) <= 1e-4 * (fabs(ex) + 1.0), "dot_q4_1_f32 r=%d", r);
    }
    float o4[4];
    dot4_q4_1_f32(NB, w, NB, x[0], o4);
    for (int r = 0; r < 4; r++) {
        float d1 = dot_q4_1_f32(NB, w + r * NB, x[0]);
        CHECK_MSG(fabsf(o4[r] - d1) <= 1e-4f * (fabsf(d1) + 1.0f), "dot4_q4_1_f32 r=%d", r);
    }

    uint8_t *qs = aligned_alloc(64, (size_t)(R / 8) * NB * 128);
    uint16_t *d = aligned_alloc(64, (size_t)(R / 8) * NB * 16 * sizeof(uint16_t));
    repack_q4_1(w, NB, R, qs, d);

    float ref[K][R];
    for (int r = 0; r < R; r++) {
        float row[N];
        dequant_row_q4_1(w + r * NB, row, N);
        for (int t = 0; t < K; t++) {
            double s = 0;
            for (int b = 0; b < NB; b++) {
                float qd = qx[t][b].d;
                for (int j = 0; j < QK; j++)
                    s += (double)row[b * QK + j] * (qd * (float)qx[t][b].qs[j]);
            }
            ref[t][r] = (float)s;
        }
    }

    float y8[8];
    dot8_q4_1(NB, qs, d, qx[0], y8);
    for (int r = 0; r < 8; r++)
        CHECK_MSG(fabsf(y8[r] - ref[0][r]) <= 1e-4f * (fabsf(ref[0][r]) + 1.0f), "dot8_q4_1 r=%d", r);

    float y16[16];
    dot16_q4_1(NB, qs, d, qs + NB * 128, d + NB * 16, qx[0], y16);
    for (int r = 0; r < 16; r++)
        CHECK_MSG(fabsf(y16[r] - ref[0][r]) <= 1e-4f * (fabsf(ref[0][r]) + 1.0f), "dot16_q4_1 r=%d", r);

    float g8[K * 8], g16[K * 16];
    gemm8_q4_1(NB, qs, d, &qx[0][0], NB, K, g8, 8, 0, 8);
    gemm16_q4_1(NB, qs, d, qs + NB * 128, d + NB * 16, &qx[0][0], NB, K, g16, 16);
    for (int t = 0; t < K; t++) {
        for (int r = 0; r < 8; r++)
            CHECK_MSG(fabsf(g8[t * 8 + r] - ref[t][r]) <= 1e-4f * (fabsf(ref[t][r]) + 1.0f), "gemm8_q4_1 t=%d r=%d", t, r);
        for (int r = 0; r < 16; r++)
            CHECK_MSG(fabsf(g16[t * 16 + r] - ref[t][r]) <= 1e-4f * (fabsf(ref[t][r]) + 1.0f), "gemm16_q4_1 t=%d r=%d", t, r);
    }
    free(qs);
    free(d);
}

static void test_q5_K_kernels(void) {
    enum { QK_K = 256, NB_K = 2, N = NB_K * QK_K, NB = N / QK, R = 16, K = 6 };
    block_q5_K w[R * NB_K];
    for (int r = 0; r < R; r++) for (int b = 0; b < NB_K; b++) {
        block_q5_K *blk = &w[r * NB_K + b];
        blk->d = lf_f32_to_f16(0.06f + 0.01f * ((r + b) % 5));
        blk->dmin = lf_f32_to_f16(0.03f + 0.008f * ((r * 3 + b) % 5));
        for (int i = 0; i < 12; i++) blk->scales[i] = (uint8_t)(rnd64() & 0xff);
        for (int i = 0; i < QK_K / 8; i++) blk->qh[i] = (uint8_t)(rnd64() & 0xff);
        for (int i = 0; i < QK_K / 2; i++) blk->qs[i] = (uint8_t)(rnd64() & 0xff);
    }

    float x[K][N];
    block_q8 qx[K][NB];
    for (int t = 0; t < K; t++) {
        for (int i = 0; i < N; i++) x[t][i] = frand() * 2.0f;
        quantize_q8(x[t], qx[t], N);
    }

    for (int r = 0; r < R; r++) {
        float row[N], row2[N];
        dequant_row_q5_K(w + r * NB_K, row, N);
        quant_dequant_row(GT_Q5_K, w + r * NB_K, row2, N);
        CHECK(memcmp(row, row2, sizeof row) == 0);
        double ex = 0;
        for (int i = 0; i < N; i++) ex += (double)row[i] * x[0][i];
        float d1 = dot_q5_K_f32(NB, w + r * NB_K, x[0]);
        CHECK_MSG(fabs((double)d1 - ex) <= 1e-4 * (fabs(ex) + 1.0), "dot_q5_K_f32 r=%d", r);
    }
    float o4[4];
    dot4_q5_K_f32(NB, w, NB, x[0], o4);
    for (int r = 0; r < 4; r++) {
        float d1 = dot_q5_K_f32(NB, w + r * NB_K, x[0]);
        CHECK_MSG(fabsf(o4[r] - d1) <= 1e-4f * (fabsf(d1) + 1.0f), "dot4_q5_K_f32 r=%d", r);
    }

    uint8_t *qs = aligned_alloc(64, (size_t)(R / 8) * NB * 160);
    uint16_t *d = aligned_alloc(64, (size_t)(R / 8) * NB * 10 * sizeof(uint16_t));
    repack_q5_K(w, NB, R, qs, d);

    float ref[K][R];
    for (int r = 0; r < R; r++) {
        float row[N];
        dequant_row_q5_K(w + r * NB_K, row, N);
        for (int t = 0; t < K; t++) {
            double s = 0;
            for (int b = 0; b < NB; b++) {
                float qd = qx[t][b].d;
                for (int j = 0; j < QK; j++)
                    s += (double)row[b * QK + j] * (qd * (float)qx[t][b].qs[j]);
            }
            ref[t][r] = (float)s;
        }
    }

    float y8[8];
    dot8_q5_K(NB, qs, d, qx[0], y8);
    for (int r = 0; r < 8; r++)
        CHECK_MSG(fabsf(y8[r] - ref[0][r]) <= 1e-4f * (fabsf(ref[0][r]) + 1.0f), "dot8_q5_K r=%d", r);

    float y16[16];
    dot16_q5_K(NB, qs, d, qs + NB * 160, d + NB * 10, qx[0], y16);
    for (int r = 0; r < 16; r++)
        CHECK_MSG(fabsf(y16[r] - ref[0][r]) <= 1e-4f * (fabsf(ref[0][r]) + 1.0f), "dot16_q5_K r=%d", r);

    float g8[K * 8], g16[K * 16];
    gemm8_q5_K(NB, qs, d, &qx[0][0], NB, K, g8, 8, 0, 8);
    gemm16_q5_K(NB, qs, d, qs + NB * 160, d + NB * 10, &qx[0][0], NB, K, g16, 16);
    for (int t = 0; t < K; t++) {
        for (int r = 0; r < 8; r++)
            CHECK_MSG(fabsf(g8[t * 8 + r] - ref[t][r]) <= 1e-4f * (fabsf(ref[t][r]) + 1.0f), "gemm8_q5_K t=%d r=%d", t, r);
        for (int r = 0; r < 16; r++)
            CHECK_MSG(fabsf(g16[t * 16 + r] - ref[t][r]) <= 1e-4f * (fabsf(ref[t][r]) + 1.0f), "gemm16_q5_K t=%d r=%d", t, r);
    }
    free(qs);
    free(d);
}

/* Exercise the complete speculative head, including preserved MTP hidden rows,
 * CPU fallback, lazy GPU logits growth, and softcap. */
static void test_gpu_head(xellm_gpu *g, const qmat *qm) {
    const int E = qm->in, V = qm->out, N = 8;
    xellm_model m = { 0 };
    m.cfg.n_embd = E; m.cfg.n_vocab = V; m.cfg.eps = 1e-5f;
    m.output_qm = *qm; m.output_w = qm->w; m.output_type = qm->type;
    m.repack_is_gpu = 1; m.vec_is_gpu = 1;
    xellm_engine e = { 0 };
    e.model = &m; e.gpu = g; e.gpu_min_n = 4; e.gpu_head = 1;
    e.dot8 = quant_pick_q4_kernel8();
    e.dot16 = quant_pick_q4_kernel16();
    e.gemm8 = quant_pick_q4_gemm8();
    e.gemm16 = quant_pick_q4_gemm16();
    e.pool = pool_create(2, 0);
    CHECK(e.pool != NULL);
    int norm_gpu = 0;
    float *norm = xellm_gpu_alloc_host(sizeof(float) * E, 4096, &norm_gpu);
    e.act_x = xellm_gpu_alloc_host(sizeof(float) * N * E, 4096, &e.x_is_gpu);
    e.hlast = xellm_gpu_alloc_host(sizeof(float) * N * E, 4096, &e.hlast_is_gpu);
    e.head_q8 = xellm_gpu_alloc_host(sizeof(block_q8) * N * (E / QK), 4096, &e.hq_is_gpu);
    e.tmp = malloc(sizeof(float) * 2 * E);
    float *ref = malloc(sizeof(float) * N * V), *got = malloc(sizeof(float) * N * V);
    float *hidden = malloc(sizeof(float) * N * E);
    CHECK(norm && e.act_x && e.hlast && e.head_q8 && e.tmp && ref && got && hidden);
    CHECK(norm_gpu && e.x_is_gpu && e.hlast_is_gpu && e.hq_is_gpu);
    /* The head only needs x/hq; alias the unused trunk scratch so the engine's
     * GPU availability predicate reflects these actual USM allocations. */
    e.act_q8 = e.head_q8; e.qa_is_gpu = e.hq_is_gpu;
    for (int i = 0; i < 4; i++) { e.scratch_b[i] = e.act_x; e.b_is_gpu[i] = e.x_is_gpu; }
    m.out_norm = norm;
    for (int i = 0; i < E; i++) norm[i] = 1.0f + 0.2f * frand();
    for (int i = 0; i < N * E; i++) e.act_x[i] = frand();
    xellm_fwd_ctx f = { .engine = &e, .model = &m, .cfg = &m.cfg, .all_logits = 1 };
    const int sizes[] = { 2, 3, 4, 5, 6, 8 };
    for (int mode = 1; mode <= 2; mode++) for (int cap = 0; cap < 2; cap++) {
        m.cfg.final_logit_softcap = cap ? 7.0f : 0.0f;
        for (unsigned ni = 0; ni < sizeof sizes / sizeof *sizes; ni++) {
            f.n_tok = sizes[ni];
            e.gpu_mode = 0;
            ops_head(&f, ref);
            memcpy(hidden, e.hlast, sizeof(float) * f.n_tok * E);
            e.gpu_mode = mode;
            ops_head(&f, got);
            if (mode == 2 || f.n_tok >= 4) CHECK(e.head_logits_cap >= (size_t)f.n_tok * V);
            for (int i = 0; i < f.n_tok * E; i++)
                CHECK_MSG(fabsf(hidden[i] - e.hlast[i]) < 3e-5f,
                          "head hidden type=%d n=%d i=%d", qm->type, f.n_tok, i);
            for (int i = 0; i < f.n_tok * V; i++)
                CHECK_MSG(fabsf(ref[i] - got[i]) < 2e-2f * (1.0f + fabsf(ref[i])),
                          "head logits type=%d n=%d cap=%d i=%d cpu=%g gpu=%g",
                          qm->type, f.n_tok, cap, i, ref[i], got[i]);
        }
    }
    xellm_gpu_free_host(e.act_x, e.x_is_gpu);
    xellm_gpu_free_host(e.hlast, e.hlast_is_gpu);
    xellm_gpu_free_host(e.head_q8, e.hq_is_gpu);
    xellm_gpu_free_host(e.head_logits, e.head_logits_is_gpu);
    xellm_gpu_free_host(norm, norm_gpu);
    pool_destroy(e.pool);
    free(e.tmp); free(ref); free(got); free(hidden);
}

static void test_gpu_fused_add_rmsnorm_q8(xellm_gpu *g) {
    enum { N_TOK = 4, E = 256, NB = E / QK };
    int ig_x = 0, ig_r = 0, ig_pw = 0, ig_nw = 0, ig_qa = 0;
    float *x   = xellm_gpu_alloc_host((size_t)N_TOK * E * sizeof(float), 64, &ig_x);
    float *res = xellm_gpu_alloc_host((size_t)N_TOK * E * sizeof(float), 64, &ig_r);
    float *pw  = xellm_gpu_alloc_host((size_t)E * sizeof(float), 64, &ig_pw);
    float *nw  = xellm_gpu_alloc_host((size_t)E * sizeof(float), 64, &ig_nw);
    block_q8 *qa = xellm_gpu_alloc_host((size_t)N_TOK * NB * sizeof(block_q8), 64, &ig_qa);
    float x_ref[N_TOK * E];
    const float eps = 1e-5f;

    for (int i = 0; i < E; i++) {
        pw[i] = 0.8f + 0.4f * sinf((float)i * 0.13f);
        nw[i] = 1.1f - 0.3f * cosf((float)i * 0.07f);
    }

    for (int mode = 0; mode < 2; mode++) {
        const float *post_w = (mode == 0) ? pw : NULL;
        const float out_scale = (mode == 0) ? 0.75f : 1.0f;
        for (int t = 0; t < N_TOK; t++) {
            for (int i = 0; i < E; i++) {
                x[t * E + i]   = 0.5f * cosf((float)(t * 31 + i) * 0.11f);
                res[t * E + i] = 0.3f * sinf((float)(t * 17 + i) * 0.19f);
                x_ref[t * E + i] = x[t * E + i];
            }
        }
        CHECK(xellm_gpu_fused_add_rmsnorm_q8(g, x, E, res, E, post_w, nw, qa, NB, N_TOK, E, eps, out_scale) == 0);
        xellm_gpu_sync(g);

        for (int t = 0; t < N_TOK; t++) {
            double inv_rms_res = 1.0;
            if (post_w) {
                double sr = 0.0;
                for (int i = 0; i < E; i++) sr += (double)res[t * E + i] * res[t * E + i];
                inv_rms_res = 1.0 / sqrt(sr / (double)E + (double)eps);
            }
            double sx = 0.0;
            for (int i = 0; i < E; i++) {
                double rn = post_w ? ((double)res[t * E + i] * inv_rms_res) * (double)post_w[i] : (double)res[t * E + i];
                double xn = ((double)x_ref[t * E + i] + rn) * (double)out_scale;
                x_ref[t * E + i] = (float)xn;
                sx += xn * xn;
                CHECK_MSG(fabsf(x[t * E + i] - x_ref[t * E + i]) <= 1e-4f, "fused x mode=%d t=%d i=%d", mode, t, i);
            }
            double inv_rms_x = 1.0 / sqrt(sx / (double)E + (double)eps);
            for (int b = 0; b < NB; b++) {
                float qd = qa[t * NB + b].d;
                for (int j = 0; j < QK; j++) {
                    int i = b * QK + j;
                    float v_ref = (float)((double)x_ref[t * E + i] * inv_rms_x * (double)nw[i]);
                    float v_q = qd * (float)qa[t * NB + b].qs[j];
                    CHECK_MSG(fabsf(v_q - v_ref) <= 2e-2f * (fabsf(v_ref) + 1.0f),
                              "fused q8 mode=%d t=%d i=%d q=%g ref=%g", mode, t, i, v_q, v_ref);
                }
            }
        }
    }

    xellm_gpu_free_host(x, ig_x);
    xellm_gpu_free_host(res, ig_r);
    xellm_gpu_free_host(pw, ig_pw);
    xellm_gpu_free_host(nw, ig_nw);
    xellm_gpu_free_host(qa, ig_qa);
}

static void fill_ptq1_0_blocks(block_ptq1_0 *w, int rows, int nb128) {
    for (int r = 0; r < rows; r++) {
        for (int b = 0; b < nb128; b++) {
            block_ptq1_0 *blk = &w[(size_t)r * nb128 + b];
            float sc = ((r + b) % 7 == 0) ? -0.125f : (0.0625f * (1 + ((r * 3 + b) % 5)));
            blk->d = lf_f32_to_f16(sc);
            for (int j = 0; j < 24; j++) blk->qs[j] = (uint8_t)(((rnd64() % 243) * 256 + 242) / 243);
            for (int j = 0; j < 2; j++)  blk->qh[j] = (uint8_t)(((rnd64() % 81) * 3 * 256 + 242) / 243);
        }
    }
}

static void test_gpu_ptq1_0_parity(xellm_gpu *g) {
    const int K = 256, nb128 = K / QK_PTQ1_0, nb32 = K / QK;
    const int ld_a = K + 16, qstride = nb128 + 2;
    const int out_list[4] = { 261, 13, 5, 32 };
    const int nt_list[5] = { 1, 7, 16, 65, 128 };
    const int max_tok = 128;

    int ig_ha = 0, ig_fa = 0, ig_qa = 0;
    uint16_t *ha = xellm_gpu_alloc_host((size_t)max_tok * ld_a * sizeof(uint16_t), 64, &ig_ha);
    float *fa = xellm_gpu_alloc_host((size_t)max_tok * ld_a * sizeof(float), 64, &ig_fa);
    block_q8_128 *qa = xellm_gpu_alloc_host((size_t)max_tok * qstride * sizeof(block_q8_128), 64, &ig_qa);
    CHECK(ha && fa && qa && ig_ha && ig_fa && ig_qa);
    for (int t = 0; t < max_tok; t++) {
        for (int i = 0; i < K; i++) {
            float v = frand() * 1.5f;
            fa[(size_t)t * ld_a + i] = v;
            ha[(size_t)t * ld_a + i] = lf_f32_to_f16(v);
        }
        for (int i = K; i < ld_a; i++) {
            fa[(size_t)t * ld_a + i] = -123.0f;
            ha[(size_t)t * ld_a + i] = lf_f32_to_f16(-123.0f);
        }
        for (int b = 0; b < nb128; b++) {
            float amax = 0.0f;
            for (int i = 0; i < QK_PTQ1_0; i++) {
                float av = fabsf(fa[(size_t)t * ld_a + b * QK_PTQ1_0 + i]);
                if (av > amax) amax = av;
            }
            float d = amax / 127.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
            block_q8_128 *qb = &qa[(size_t)t * qstride + b];
            qb->d = d;
            for (int i = 0; i < QK_PTQ1_0; i++)
                qb->qs[i] = (int8_t)lroundf(fa[(size_t)t * ld_a + b * QK_PTQ1_0 + i] * id);
        }
    }

    block_ptq1_0 *w_raw[4];
    uint8_t *w_qs[4];
    uint16_t *w_d[4];
    float *y_ptq[4];
    int ig_qs[4] = {0}, ig_d[4] = {0}, ig_y[4] = {0};
    qmat qms[4];
    mm_task tasks[4];
    for (int ti = 0; ti < 4; ti++) {
        int out = out_list[ti], groups = (out + 7) / 8, ldy = out + 3;
        w_raw[ti] = malloc((size_t)out * nb128 * sizeof(block_ptq1_0));
        w_qs[ti] = xellm_gpu_alloc_host((size_t)groups * nb32 * 64, 64, &ig_qs[ti]);
        w_d[ti] = xellm_gpu_alloc_host((size_t)groups * nb128 * 8 * sizeof(uint16_t), 64, &ig_d[ti]);
        y_ptq[ti] = xellm_gpu_alloc_host((size_t)max_tok * ldy * sizeof(float), 64, &ig_y[ti]);
        CHECK(w_raw[ti] && w_qs[ti] && w_d[ti] && y_ptq[ti]);
        CHECK(ig_qs[ti] && ig_d[ti] && ig_y[ti]);
        fill_ptq1_0_blocks(w_raw[ti], out, nb128);
        repack_ptq1_0(w_raw[ti], nb32, out, w_qs[ti], w_d[ti]);
        qms[ti] = (qmat){ .w = w_raw[ti], .qs = w_qs[ti], .d = w_d[ti], .in = K, .out = out, .type = GT_PTQ1_0 };
        tasks[ti] = (mm_task){ .m = &qms[ti], .y = y_ptq[ti], .ld = ldy };
    }

    float *qa_deq = malloc((size_t)max_tok * K * sizeof(float));
    CHECK(qa_deq != NULL);
    for (int t = 0; t < max_tok; t++) {
        for (int b = 0; b < nb128; b++) {
            const block_q8_128 *qb = &qa[(size_t)t * qstride + b];
            for (int i = 0; i < QK_PTQ1_0; i++)
                qa_deq[(size_t)t * K + b * QK_PTQ1_0 + i] = qb->d * (float)qb->qs[i];
        }
    }

    double max_diff[3] = { 0.0, 0.0, 0.0 };
    for (int mode = 0; mode < 3; mode++) {
        const float rtol = mode == 1 ? 1e-3f : (mode == 2 ? 1e-4f : 2e-2f);
        for (int batch_mode = 0; batch_mode < 3; batch_mode++) {
            int t0 = (batch_mode == 1) ? 2 : 0;
            int nt_cnt = (batch_mode == 2) ? 4 : 1;
            for (int ni = 0; ni < 5; ni++) {
                int nt = nt_list[ni];
                for (int ti = t0; ti < t0 + nt_cnt; ti++) {
                    int ldy = tasks[ti].ld;
                    for (int i = 0; i < nt * ldy; i++) y_ptq[ti][i] = -777.0f;
                }
                int rc = (mode == 2)
                    ? xellm_gpu_mm_async(g, &tasks[t0], nt_cnt, (const block_q8 *)qa, qstride, nt)
                    : (mode == 1
                        ? xellm_gpu_mm_q_f32_async(g, &tasks[t0], nt_cnt, fa, ld_a, nt)
                        : xellm_gpu_mm_q_f16_async(g, &tasks[t0], nt_cnt, ha, ld_a, nt));
                const char *mname = mode == 2 ? "q8" : (mode == 1 ? "f32" : "f16");
                CHECK_MSG(rc == 0 && xellm_gpu_sync(g) == 0,
                          "gpu_mm_%s ptq1_0 batch=%d nt=%d", mname, batch_mode, nt);
                for (int ti = t0; ti < t0 + nt_cnt; ti++) {
                    int out = out_list[ti], ldy = tasks[ti].ld;
                    for (int t = 0; t < nt; t++) {
                        for (int r = 0; r < out; r++) {
                            const float *a_ref = (mode == 2) ? (qa_deq + (size_t)t * K) : (fa + (size_t)t * ld_a);
                            float ref = dot_ptq1_0_f32_ref(nb128, w_raw[ti] + (size_t)r * nb128, a_ref);
                            float got = y_ptq[ti][(size_t)t * ldy + r];
                            double d = fabs((double)got - (double)ref);
                            if (d > max_diff[mode]) max_diff[mode] = d;
                            CHECK_MSG(fabsf(got - ref) <= rtol * (fabsf(ref) + 1.0f),
                                      "gpu_mm_%s ptq1_0 batch=%d ti=%d nt=%d t=%d r=%d gpu=%g ref=%g",
                                      mname, batch_mode, ti, nt, t, r, got, ref);
                        }
                        for (int r = out; r < ldy; r++)
                            CHECK(y_ptq[ti][(size_t)t * ldy + r] == -777.0f);
                    }
                }
            }
        }
    }
    printf("  gpu_mm_q_f16 PTQ1_0 (1/7/16/65/128, multi-task + tail): max_diff=%.3e\n", max_diff[0]);
    printf("  gpu_mm_q_f32 PTQ1_0 (1/7/16/65/128, multi-task + tail): max_diff=%.3e\n", max_diff[1]);
    printf("  gpu_mm_q8    PTQ1_0 (1/7/16/65/128, multi-task + tail): max_diff=%.3e\n", max_diff[2]);

    for (int ti = 0; ti < 4; ti++) {
        free(w_raw[ti]);
        xellm_gpu_free_host(w_qs[ti], ig_qs[ti]);
        xellm_gpu_free_host(w_d[ti], ig_d[ti]);
        xellm_gpu_free_host(y_ptq[ti], ig_y[ti]);
    }
    xellm_gpu_free_host(ha, ig_ha);
    xellm_gpu_free_host(fa, ig_fa);
    xellm_gpu_free_host(qa, ig_qa);
    free(qa_deq);
}

static void test_gpu_hadamard_parity(xellm_gpu *g) {
    struct had_cfg { int width, block_size, nk, rep, hd, n_tok, with_sign; };
    const struct had_cfg cfgs[] = {
        { 512,  128,  0, 0,   0, 7, 1 },
        { 512,  128,  0, 0,   0, 7, 0 },
        { 2048, 1024, 0, 0,   0, 5, 1 },
        { 2048, 1024, 0, 0,   0, 5, 0 },
        { 768,  128,  2, 3, 128, 7, 1 },
        { 768,  128,  2, 3, 128, 7, 0 },
        { 1536, 128,  4, 3, 128, 5, 1 },
        { 1536, 128,  4, 3, 128, 5, 0 },
        { 1024, 1024, 2, 4, 128, 5, 1 },
        { 1024, 1024, 2, 4, 128, 5, 0 },
    };
    double max_hf32 = 0.0, max_hf16 = 0.0, max_hq8 = 0.0;
    for (unsigned ci = 0; ci < sizeof cfgs / sizeof *cfgs; ci++) {
        const int W = cfgs[ci].width, BS = cfgs[ci].block_size;
        const int nk = cfgs[ci].nk, rep = cfgs[ci].rep, hd = cfgs[ci].hd;
        const int ntok = cfgs[ci].n_tok, ld_src = W + 16, ld_dst = W + 8, qstride = W / QK_PTQ1_0 + 2;
        int ig_sf = 0, ig_df = 0, ig_sh = 0, ig_dh = 0, ig_dq = 0, ig_sg = 0;
        float *src_f32 = xellm_gpu_alloc_host((size_t)ntok * ld_src * sizeof(float), 64, &ig_sf);
        float *dst_f32 = xellm_gpu_alloc_host((size_t)ntok * ld_dst * sizeof(float), 64, &ig_df);
        uint16_t *src_f16 = xellm_gpu_alloc_host((size_t)ntok * ld_src * sizeof(uint16_t), 64, &ig_sh);
        uint16_t *dst_f16 = xellm_gpu_alloc_host((size_t)ntok * ld_dst * sizeof(uint16_t), 64, &ig_dh);
        block_q8_128 *dst_q8 = xellm_gpu_alloc_host((size_t)ntok * qstride * sizeof(block_q8_128), 64, &ig_dq);
        int8_t *sign = cfgs[ci].with_sign ? xellm_gpu_alloc_host((size_t)W, 64, &ig_sg) : NULL;
        CHECK(src_f32 && dst_f32 && src_f16 && dst_f16 && dst_q8 && ig_sf && ig_df && ig_sh && ig_dh && ig_dq);
        if (cfgs[ci].with_sign) CHECK(sign && ig_sg);

        for (int t = 0; t < ntok; t++) {
            for (int i = 0; i < W; i++) {
                float v = frand() * 1.5f;
                src_f32[(size_t)t * ld_src + i] = v;
                src_f16[(size_t)t * ld_src + i] = lf_f32_to_f16(v);
            }
            for (int i = 0; i < ld_dst; i++) {
                dst_f32[(size_t)t * ld_dst + i] = -555.0f;
                dst_f16[(size_t)t * ld_dst + i] = lf_f32_to_f16(-555.0f);
            }
        }
        if (sign) {
            for (int i = 0; i < W; i++) sign[i] = (rnd64() & 1) ? 1 : -1;
        }

        CHECK_MSG(xellm_gpu_hadamard_f32(g, src_f32, ld_src, dst_f32, ld_dst,
                                       sign, W, BS, nk, rep, hd, ntok) == 0 &&
                  xellm_gpu_hadamard_f16(g, src_f16, ld_src, dst_f16, ld_dst,
                                       sign, W, BS, nk, rep, hd, ntok) == 0 &&
                  xellm_gpu_hadamard_f16_q8(g, src_f16, ld_src, (block_q8 *)dst_q8, qstride,
                                          sign, W, BS, nk, rep, hd, ntok) == 0 &&
                  xellm_gpu_sync(g) == 0,
                  "gpu_hadamard ci=%u", ci);

        float *ref_f32 = malloc((size_t)W * sizeof(float));
        float *ref_f16 = malloc((size_t)W * sizeof(float));
        for (int t = 0; t < ntok; t++) {
            const float *sf = src_f32 + (size_t)t * ld_src;
            const uint16_t *sh = src_f16 + (size_t)t * ld_src;
            if (rep > 1) {
                for (int k = 0; k < nk; k++) {
                    for (int r = 0; r < rep; r++) {
                        size_t dst_off = (size_t)(k * rep + r) * hd;
                        size_t src_off = (size_t)(r * nk + k) * hd;
                        memcpy(ref_f32 + dst_off, sf + src_off, (size_t)hd * sizeof(float));
                        for (int d = 0; d < hd; d++)
                            ref_f16[dst_off + d] = lf_f16_to_f32(sh[src_off + d]);
                    }
                }
            } else {
                memcpy(ref_f32, sf, (size_t)W * sizeof(float));
                for (int i = 0; i < W; i++) ref_f16[i] = lf_f16_to_f32(sh[i]);
            }
            xellm_hadamard(ref_f32, W, BS, sign, 0);
            xellm_hadamard(ref_f16, W, BS, sign, 0);

            for (int i = 0; i < W; i++) {
                float gf32 = dst_f32[(size_t)t * ld_dst + i];
                float gf16 = lf_f16_to_f32(dst_f16[(size_t)t * ld_dst + i]);
                double d32 = fabs((double)gf32 - (double)ref_f32[i]);
                double d16 = fabs((double)gf16 - (double)ref_f16[i]);
                if (d32 > max_hf32) max_hf32 = d32;
                if (d16 > max_hf16) max_hf16 = d16;
                CHECK_MSG(fabsf(gf32 - ref_f32[i]) <= 1e-4f * (fabsf(ref_f32[i]) + 1.0f),
                          "had_f32 ci=%u t=%d i=%d gpu=%g ref=%g", ci, t, i, gf32, ref_f32[i]);
                CHECK_MSG(fabsf(gf16 - ref_f16[i]) <= 1e-2f * (fabsf(ref_f16[i]) + 1.0f),
                          "had_f16 ci=%u t=%d i=%d gpu=%g ref=%g", ci, t, i, gf16, ref_f16[i]);
                const block_q8_128 *qb = &dst_q8[(size_t)t * qstride + (i / QK_PTQ1_0)];
                float gq8 = qb->d * (float)qb->qs[i % QK_PTQ1_0];
                double dq8 = fabs((double)gq8 - (double)ref_f16[i]);
                if (dq8 > max_hq8) max_hq8 = dq8;
                CHECK_MSG(fabsf(gq8 - ref_f16[i]) <= 3e-2f * (fabsf(ref_f16[i]) + 1.0f),
                          "had_f16_q8 ci=%u t=%d i=%d gpu=%g ref=%g", ci, t, i, gq8, ref_f16[i]);
            }
            for (int i = W; i < ld_dst; i++) {
                CHECK(dst_f32[(size_t)t * ld_dst + i] == -555.0f);
                CHECK(dst_f16[(size_t)t * ld_dst + i] == lf_f32_to_f16(-555.0f));
            }
        }
        free(ref_f32);
        free(ref_f16);
        xellm_gpu_free_host(src_f32, ig_sf);
        xellm_gpu_free_host(dst_f32, ig_df);
        xellm_gpu_free_host(src_f16, ig_sh);
        xellm_gpu_free_host(dst_f16, ig_dh);
        xellm_gpu_free_host(dst_q8, ig_dq);
        if (sign) xellm_gpu_free_host(sign, ig_sg);
    }
    printf("  gpu_hadamard (bs=128/1024, sign+/-, grouped): max_f32=%.3e max_f16=%.3e max_q8=%.3e\n",
           max_hf32, max_hf16, max_hq8);
}

static void test_gpu_had128_fusion_parity(xellm_gpu *g) {
    /* 1. Fused gemm_ptq1_0_q8_gate_up_silu_had128 vs unfused mm_q8 + act_mul_f16 + hadamard_f16_q8 */
    enum { K = 256, FF = 256, N_TOK = 70, NB_IN = K / QK, NB128_IN = K / QK_PTQ1_0, NB128_OUT = FF / QK_PTQ1_0 };
    int ig_qa = 0, ig_qfus = 0, ig_qunf = 0, ig_b0 = 0, ig_b1 = 0, ig_hb = 0, ig_sg = 0;
    block_q8_128 *qa = xellm_gpu_alloc_host((size_t)N_TOK * NB128_IN * sizeof(block_q8_128), 64, &ig_qa);
    block_q8_128 *q_fus = xellm_gpu_alloc_host((size_t)N_TOK * NB128_OUT * sizeof(block_q8_128), 64, &ig_qfus);
    block_q8_128 *q_unf = xellm_gpu_alloc_host((size_t)N_TOK * NB128_OUT * sizeof(block_q8_128), 64, &ig_qunf);
    float *b0 = xellm_gpu_alloc_host((size_t)N_TOK * FF * sizeof(float), 64, &ig_b0);
    float *b1 = xellm_gpu_alloc_host((size_t)N_TOK * FF * sizeof(float), 64, &ig_b1);
    uint16_t *hb = xellm_gpu_alloc_host((size_t)N_TOK * FF * sizeof(uint16_t), 64, &ig_hb);
    int8_t *sign = xellm_gpu_alloc_host(FF, 64, &ig_sg);
    for (int i = 0; i < FF; i++) sign[i] = (frand() >= 0.0f) ? 1 : -1;

    for (int t = 0; t < N_TOK; t++) {
        for (int b = 0; b < NB128_IN; b++) {
            float blk[QK_PTQ1_0];
            float amax = 0.0f;
            for (int i = 0; i < QK_PTQ1_0; i++) {
                blk[i] = frand() * 0.5f;
                float av = fabsf(blk[i]);
                if (av > amax) amax = av;
            }
            float d = amax / 127.0f;
            float id = d != 0.0f ? 1.0f / d : 0.0f;
            block_q8_128 *qb = &qa[(size_t)t * NB128_IN + b];
            qb->d = d;
            for (int i = 0; i < QK_PTQ1_0; i++) qb->qs[i] = (int8_t)lroundf(blk[i] * id);
        }
    }

    int groups = (FF + 7) / 8;
    int ig_wgq = 0, ig_wgd = 0, ig_wuq = 0, ig_wud = 0;
    uint8_t *wg_qs = xellm_gpu_alloc_host((size_t)groups * NB_IN * 64, 64, &ig_wgq);
    uint16_t *wg_d = xellm_gpu_alloc_host((size_t)groups * NB128_IN * 8 * sizeof(uint16_t), 64, &ig_wgd);
    uint8_t *wu_qs = xellm_gpu_alloc_host((size_t)groups * NB_IN * 64, 64, &ig_wuq);
    uint16_t *wu_d = xellm_gpu_alloc_host((size_t)groups * NB128_IN * 8 * sizeof(uint16_t), 64, &ig_wud);
    block_ptq1_0 *raw_g = malloc((size_t)FF * NB128_IN * sizeof(block_ptq1_0));
    block_ptq1_0 *raw_u = malloc((size_t)FF * NB128_IN * sizeof(block_ptq1_0));
    fill_ptq1_0_blocks(raw_g, FF, NB128_IN);
    fill_ptq1_0_blocks(raw_u, FF, NB128_IN);
    repack_ptq1_0(raw_g, NB_IN, FF, wg_qs, wg_d);
    repack_ptq1_0(raw_u, NB_IN, FF, wu_qs, wu_d);
    qmat gate = { .type = GT_PTQ1_0, .in = K, .out = FF, .w = raw_g, .qs = wg_qs, .d = wg_d };
    qmat up   = { .type = GT_PTQ1_0, .in = K, .out = FF, .w = raw_u, .qs = wu_qs, .d = wu_d };

    double max_gu = 0.0;
    for (int act_type = 0; act_type <= 1; act_type++) {
        CHECK(xellm_gpu_mm_ptq1_0_q8_gate_up_silu_had128_async(
                  g, &gate, &up, (const block_q8 *)qa, NB128_IN,
                  (block_q8 *)q_fus, NB128_OUT, sign, N_TOK, act_type) == 0);
        mm_task t3[] = { { &gate, b0, FF }, { &up, b1, FF } };
        CHECK(xellm_gpu_mm_async(g, t3, 2, (const block_q8 *)qa, NB128_IN, N_TOK) == 0);
        CHECK(xellm_gpu_act_mul_f16(g, b0, FF, b1, FF, hb, FF, N_TOK, FF, act_type) == 0);
        CHECK(xellm_gpu_hadamard_f16_q8(g, hb, FF, (block_q8 *)q_unf, NB128_OUT,
                                      sign, FF, 128, 0, 0, 0, N_TOK) == 0);
        CHECK(xellm_gpu_sync(g) == 0);
        for (int t = 0; t < N_TOK; t++) {
            for (int i = 0; i < FF; i++) {
                const block_q8_128 *bf = &q_fus[(size_t)t * NB128_OUT + (i / 128)];
                const block_q8_128 *bu = &q_unf[(size_t)t * NB128_OUT + (i / 128)];
                float vf = bf->d * (float)bf->qs[i % 128];
                float vu = bu->d * (float)bu->qs[i % 128];
                double diff = fabs((double)vf - (double)vu);
                if (diff > max_gu) max_gu = diff;
                CHECK_MSG(fabsf(vf - vu) <= 3e-2f * (fabsf(vu) + 1.0f),
                          "ptq_gu_had128 act=%d t=%d i=%d fus=%g unf=%g", act_type, t, i, vf, vu);
            }
        }
    }

    /* 2. Fused rmsnorm_f16_had128_q8 & fused_add_rmsnorm_scale_f16_had128_q8 */
    enum { RN_TOK = 5, E = 256, NB128_E = E / QK_PTQ1_0 };
    int ig_rx = 0, ig_rx2 = 0, ig_rr = 0, ig_rw = 0, ig_rpw = 0, ig_rha = 0, ig_rqf = 0, ig_rqu = 0, ig_rsg = 0;
    float *rx  = xellm_gpu_alloc_host((size_t)RN_TOK * E * sizeof(float), 64, &ig_rx);
    float *rx2 = xellm_gpu_alloc_host((size_t)RN_TOK * E * sizeof(float), 64, &ig_rx2);
    float *rr  = xellm_gpu_alloc_host((size_t)RN_TOK * E * sizeof(float), 64, &ig_rr);
    float *rw  = xellm_gpu_alloc_host(E * sizeof(float), 64, &ig_rw);
    float *rpw = xellm_gpu_alloc_host(E * sizeof(float), 64, &ig_rpw);
    uint16_t *rha = xellm_gpu_alloc_host((size_t)RN_TOK * E * sizeof(uint16_t), 64, &ig_rha);
    block_q8_128 *rq_fus = xellm_gpu_alloc_host((size_t)RN_TOK * NB128_E * sizeof(block_q8_128), 64, &ig_rqf);
    block_q8_128 *rq_unf = xellm_gpu_alloc_host((size_t)RN_TOK * NB128_E * sizeof(block_q8_128), 64, &ig_rqu);
    int8_t *rsign = xellm_gpu_alloc_host(E, 64, &ig_rsg);
    for (int i = 0; i < E; i++) {
        rw[i] = 0.5f + frand();
        rpw[i] = 0.5f + frand();
        rsign[i] = (frand() >= 0.0f) ? 1 : -1;
    }
    for (int i = 0; i < RN_TOK * E; i++) {
        rx[i] = frand();
        rx2[i] = rx[i];
        rr[i] = frand();
    }
    double max_rn = 0.0;
    CHECK(xellm_gpu_rmsnorm_f16_had128_q8(g, rx, E, rw, NULL, E,
                                        (block_q8 *)rq_fus, NB128_E, rsign, RN_TOK, E, 1e-5f) == 0);
    CHECK(xellm_gpu_rmsnorm_f16(g, rx, E, rw, rha, E, RN_TOK, E, 1e-5f) == 0);
    CHECK(xellm_gpu_hadamard_f16_q8(g, rha, E, (block_q8 *)rq_unf, NB128_E, rsign, E, 128, 0, 0, 0, RN_TOK) == 0);
    CHECK(xellm_gpu_sync(g) == 0);
    for (int t = 0; t < RN_TOK; t++) {
        for (int i = 0; i < E; i++) {
            float vf = rq_fus[t * NB128_E + i / 128].d * (float)rq_fus[t * NB128_E + i / 128].qs[i % 128];
            float vu = rq_unf[t * NB128_E + i / 128].d * (float)rq_unf[t * NB128_E + i / 128].qs[i % 128];
            double diff = fabs((double)vf - (double)vu);
            if (diff > max_rn) max_rn = diff;
            CHECK_MSG(fabsf(vf - vu) <= 3e-2f * (fabsf(vu) + 1.0f),
                      "rmsnorm_had128 t=%d i=%d fus=%g unf=%g", t, i, vf, vu);
        }
    }
    CHECK(xellm_gpu_fused_add_rmsnorm_scale_f16_had128_q8(
              g, rx, E, rr, E, rpw, rw, NULL, E,
              (block_q8 *)rq_fus, NB128_E, rsign, RN_TOK, E, 1e-5f, 0.85f) == 0);
    CHECK(xellm_gpu_fused_add_rmsnorm_scale_f16(
              g, rx2, E, rr, E, rpw, rw, rha, E, RN_TOK, E, 1e-5f, 0.85f) == 0);
    CHECK(xellm_gpu_hadamard_f16_q8(g, rha, E, (block_q8 *)rq_unf, NB128_E, rsign, E, 128, 0, 0, 0, RN_TOK) == 0);
    CHECK(xellm_gpu_sync(g) == 0);
    for (int t = 0; t < RN_TOK; t++) {
        for (int i = 0; i < E; i++) {
            float vf = rq_fus[t * NB128_E + i / 128].d * (float)rq_fus[t * NB128_E + i / 128].qs[i % 128];
            float vu = rq_unf[t * NB128_E + i / 128].d * (float)rq_unf[t * NB128_E + i / 128].qs[i % 128];
            double diff = fabs((double)vf - (double)vu);
            if (diff > max_rn) max_rn = diff;
            CHECK_MSG(fabsf(vf - vu) <= 3e-2f * (fabsf(vu) + 1.0f),
                      "fused_add_rmsnorm_had128 t=%d i=%d fus=%g unf=%g", t, i, vf, vu);
        }
    }

    /* 3. Fused gdn_norm_gate_had128_q8 (with gdn_v_grouped rep=4, nk=2) */
    enum { HV = 8, NK = 2, REP = 4, S = 128, DI = HV * S, NB128_DI = DI / QK_PTQ1_0 };
    int ig_go = 0, ig_gz = 0, ig_gnw = 0, ig_gha = 0, ig_gqf = 0, ig_gqu = 0, ig_gsg = 0;
    float *go  = xellm_gpu_alloc_host((size_t)RN_TOK * DI * sizeof(float), 64, &ig_go);
    float *gz  = xellm_gpu_alloc_host((size_t)RN_TOK * DI * sizeof(float), 64, &ig_gz);
    float *gnw = xellm_gpu_alloc_host(S * sizeof(float), 64, &ig_gnw);
    uint16_t *gha = xellm_gpu_alloc_host((size_t)RN_TOK * DI * sizeof(uint16_t), 64, &ig_gha);
    block_q8_128 *gq_fus = xellm_gpu_alloc_host((size_t)RN_TOK * NB128_DI * sizeof(block_q8_128), 64, &ig_gqf);
    block_q8_128 *gq_unf = xellm_gpu_alloc_host((size_t)RN_TOK * NB128_DI * sizeof(block_q8_128), 64, &ig_gqu);
    int8_t *gsign = xellm_gpu_alloc_host(DI, 64, &ig_gsg);
    for (int i = 0; i < S; i++) gnw[i] = 0.5f + frand();
    for (int i = 0; i < DI; i++) gsign[i] = (frand() >= 0.0f) ? 1 : -1;
    for (int i = 0; i < RN_TOK * DI; i++) { go[i] = frand(); gz[i] = frand(); }
    double max_gdn = 0.0;
    CHECK(xellm_gpu_gdn_norm_gate_had128_q8(g, go, DI, gz, DI, gnw,
                                          (block_q8 *)gq_fus, NB128_DI, gsign,
                                          RN_TOK, HV, NK, REP, 1e-5f) == 0);
    CHECK(xellm_gpu_gdn_norm_gate(g, go, DI, gz, DI, gnw, gha, DI, NULL, 0, NULL, 0,
                                RN_TOK, HV, S, 1e-5f) == 0);
    CHECK(xellm_gpu_hadamard_f16_q8(g, gha, DI, (block_q8 *)gq_unf, NB128_DI, gsign,
                                  DI, 128, NK, REP, S, RN_TOK) == 0);
    CHECK(xellm_gpu_sync(g) == 0);
    for (int t = 0; t < RN_TOK; t++) {
        for (int i = 0; i < DI; i++) {
            float vf = gq_fus[t * NB128_DI + i / 128].d * (float)gq_fus[t * NB128_DI + i / 128].qs[i % 128];
            float vu = gq_unf[t * NB128_DI + i / 128].d * (float)gq_unf[t * NB128_DI + i / 128].qs[i % 128];
            double diff = fabs((double)vf - (double)vu);
            if (diff > max_gdn) max_gdn = diff;
            CHECK_MSG(fabsf(vf - vu) <= 3e-2f * (fabsf(vu) + 1.0f),
                      "gdn_norm_gate_had128 t=%d i=%d fus=%g unf=%g", t, i, vf, vu);
        }
    }
    printf("  gpu_had128_fusion (ptq_gu, rmsnorm, gdn_norm_gate): max_gu=%.3e max_rn=%.3e max_gdn=%.3e\n",
           max_gu, max_rn, max_gdn);

    free(raw_g); free(raw_u);
    xellm_gpu_free_host(wg_qs, ig_wgq); xellm_gpu_free_host(wg_d, ig_wgd);
    xellm_gpu_free_host(wu_qs, ig_wuq); xellm_gpu_free_host(wu_d, ig_wud);
    xellm_gpu_free_host(qa, ig_qa); xellm_gpu_free_host(q_fus, ig_qfus); xellm_gpu_free_host(q_unf, ig_qunf);
    xellm_gpu_free_host(b0, ig_b0); xellm_gpu_free_host(b1, ig_b1); xellm_gpu_free_host(hb, ig_hb);
    xellm_gpu_free_host(sign, ig_sg);
    xellm_gpu_free_host(rx, ig_rx); xellm_gpu_free_host(rx2, ig_rx2); xellm_gpu_free_host(rr, ig_rr);
    xellm_gpu_free_host(rw, ig_rw); xellm_gpu_free_host(rpw, ig_rpw); xellm_gpu_free_host(rha, ig_rha);
    xellm_gpu_free_host(rq_fus, ig_rqf); xellm_gpu_free_host(rq_unf, ig_rqu); xellm_gpu_free_host(rsign, ig_rsg);
    xellm_gpu_free_host(go, ig_go); xellm_gpu_free_host(gz, ig_gz); xellm_gpu_free_host(gnw, ig_gnw);
    xellm_gpu_free_host(gha, ig_gha); xellm_gpu_free_host(gq_fus, ig_gqf); xellm_gpu_free_host(gq_unf, ig_gqu);
    xellm_gpu_free_host(gsign, ig_gsg);
}

static void test_gpu_quant_parity(void) {
    if (!xellm_gpu_available()) return;
    xellm_gpu *g = xellm_gpu_new();
    if (!g) return;
    test_gpu_fused_add_rmsnorm_q8(g);

    enum { QK_K = 256, K = 256, NB = K / QK, NB_K = K / QK_K, R = 64, R_F16 = R, N_TOK = 70 };
    int ig_qa = 0, ig_ha = 0, ig_y = 0;
    block_q8 *qa = xellm_gpu_alloc_host((size_t)N_TOK * NB * sizeof(block_q8), 64, &ig_qa);
    uint16_t *ha = xellm_gpu_alloc_host((size_t)N_TOK * K * sizeof(uint16_t), 64, &ig_ha);
    float *y_gpu = xellm_gpu_alloc_host((size_t)N_TOK * R * sizeof(float), 64, &ig_y);
    float x[N_TOK][K];
    for (int t = 0; t < N_TOK; t++) {
        for (int i = 0; i < K; i++) {
            x[t][i] = frand() * 1.5f;
            ha[t * K + i] = lf_f32_to_f16(x[t][i]);
        }
        quantize_q8(x[t], qa + t * NB, K);
    }

    /* Q4_0, Q4_1, Q5_K, Q8_0 */
    const int types[4] = { GT_Q4_0, GT_Q4_1, GT_Q5_K, GT_Q8_0 };
    const char *tnames[4] = { "Q4_0", "Q4_1", "Q5_K", "Q8_0" };
    const int nt_list[4] = { 8, 16, 32, 70 };
    for (int ti = 0; ti < 4; ti++) {
        int tp = types[ti];
        int qs_b = tp == GT_Q8_0 ? 256 : tp == GT_Q5_K ? 160 : 128;
        int d_u16 = tp == GT_Q4_1 ? 16 : tp == GT_Q5_K ? 10 : 8;
        int ig_qs = 0, ig_d = 0, ig_fp16 = 0;
        uint8_t *rqs = xellm_gpu_alloc_host((size_t)(R / 8) * NB * qs_b, 64, &ig_qs);
        uint16_t *rd = xellm_gpu_alloc_host((size_t)(R / 8) * NB * d_u16 * sizeof(uint16_t), 64, &ig_d);
        uint32_t *fp16_b = xellm_gpu_alloc_host((size_t)R_F16 * K / 2 * sizeof(uint32_t), 64, &ig_fp16);
        float *w_ref = malloc((size_t)R * K * sizeof(float));
        void *w_raw = calloc((size_t)R * (tp == GT_Q5_K ? NB_K : NB),
                             tp == GT_Q4_0 ? sizeof(block_q4_0) :
                             tp == GT_Q4_1 ? sizeof(block_q4_1) :
                             tp == GT_Q5_K ? sizeof(block_q5_K) : sizeof(block_q8_0));
        for (int r = 0; r < R; r++) {
            float wf[K];
            for (int i = 0; i < K; i++) wf[i] = frand() * 2.0f + 0.1f;
            if (tp == GT_Q4_0) {
                block_q4_0 *w = (block_q4_0 *)w_raw + r * NB;
                quantize_row_q4_0(wf, w, K);
                dequant_row_q4_0(w, w_ref + r * K, K);
            } else if (tp == GT_Q4_1) {
                block_q4_1 *w = (block_q4_1 *)w_raw + r * NB;
                quantize_row_q4_1(wf, w, K);
                dequant_row_q4_1(w, w_ref + r * K, K);
            } else if (tp == GT_Q5_K) {
                block_q5_K *blk = (block_q5_K *)w_raw + r * NB_K;
                blk->d = lf_f32_to_f16(0.05f);
                blk->dmin = lf_f32_to_f16(0.02f);
                for (int i = 0; i < 12; i++) blk->scales[i] = (uint8_t)(rnd64() & 0xff);
                for (int i = 0; i < QK_K / 8; i++) blk->qh[i] = (uint8_t)(rnd64() & 0xff);
                for (int i = 0; i < QK_K / 2; i++) blk->qs[i] = (uint8_t)(rnd64() & 0xff);
                dequant_row_q5_K(blk, w_ref + r * K, K);
            } else {
                block_q8_0 *w = (block_q8_0 *)w_raw + r * NB;
                for (int b = 0; b < NB; b++) {
                    w[b].d = lf_f32_to_f16(0.04f);
                    for (int j = 0; j < QK; j++) w[b].qs[j] = (int8_t)((int)(rnd64() % 255) - 127);
                }
                dequant_row_q8_0(w, w_ref + r * K, K);
            }
        }
        if (tp == GT_Q4_0) {
            repack_q4_0(w_raw, NB, R, rqs, rd);
            repack_q4_0_f16(w_raw, NB, R, 0, fp16_b);
        } else if (tp == GT_Q4_1) {
            repack_q4_1(w_raw, NB, R, rqs, rd);
            repack_q4_1_f16(w_raw, NB, R, 0, fp16_b);
        } else if (tp == GT_Q5_K) {
            repack_q5_K(w_raw, NB, R, rqs, rd);
            repack_q5_K_f16(w_raw, NB, R, 0, fp16_b);
        } else {
            repack_q8_0(w_raw, NB, R, rqs, rd);
            repack_q8_0_f16(w_raw, NB, R, 0, fp16_b);
        }

        qmat qm = { .w = w_raw, .qs = rqs, .d = rd, .fp16_b = fp16_b, .in = K, .out = R, .type = tp };
        mm_task task = { .m = &qm, .y = y_gpu, .ld = R };
        test_gpu_head(g, &qm);

        double max_diff = 0.0;
        for (int ni = 0; ni < 4; ni++) {
            int nt = nt_list[ni];
            CHECK_MSG(xellm_gpu_mm(g, &task, 1, qa, NB, nt) == 0, "gpu_mm type=%d nt=%d", tp, nt);
            for (int t = 0; t < nt; t++) for (int r = 0; r < R; r++) {
                double ref = 0;
                for (int b = 0; b < NB; b++) {
                    float qd = qa[t * NB + b].d;
                    for (int j = 0; j < QK; j++)
                        ref += (double)w_ref[r * K + b * QK + j] * (qd * (float)qa[t * NB + b].qs[j]);
                }
                double d = fabs((double)y_gpu[t * R + r] - ref);
                if (d > max_diff) max_diff = d;
                CHECK_MSG(fabsf(y_gpu[t * R + r] - (float)ref) <= 2e-2f * (fabsf((float)ref) + 1.0f),
                          "gpu_mm parity type=%d nt=%d t=%d r=%d gpu=%g ref=%g", tp, nt, t, r, y_gpu[t * R + r], (float)ref);
            }
        }
        printf("  gpu_mm %s (R=%d, n=8/16/32/70): max_diff=%.3e\n", tnames[ti], R, max_diff);

        CHECK_MSG(xellm_gpu_mm_f16(g, &task, 1, ha, K, 8) == 0, "gpu_mm_f16 type=%d", tp);
        for (int t = 0; t < 8; t++) for (int r = 0; r < R; r++) {
            double ref = 0;
            for (int i = 0; i < K; i++)
                ref += (double)w_ref[r * K + i] * lf_f16_to_f32(ha[t * K + i]);
            CHECK_MSG(fabsf(y_gpu[t * R + r] - (float)ref) <= 5e-2f * (fabsf((float)ref) + 1.0f),
                      "gpu_mm_f16 parity type=%d t=%d r=%d gpu=%g ref=%g", tp, t, r, y_gpu[t * R + r], (float)ref);
        }

        double max_qf16 = 0.0;
        for (int ni = 0; ni < 4; ni++) {
            int nt = nt_list[ni];
            CHECK_MSG(xellm_gpu_mm_q_f16(g, &task, 1, ha, K, nt) == 0, "gpu_mm_q_f16 type=%d nt=%d", tp, nt);
            for (int t = 0; t < nt; t++) for (int r = 0; r < R; r++) {
                double ref = 0;
                for (int i = 0; i < K; i++)
                    ref += (double)w_ref[r * K + i] * lf_f16_to_f32(ha[t * K + i]);
                double d = fabs((double)y_gpu[t * R + r] - ref);
                if (d > max_qf16) max_qf16 = d;
                CHECK_MSG(fabsf(y_gpu[t * R + r] - (float)ref) <= 2e-2f * (fabsf((float)ref) + 1.0f),
                          "gpu_mm_q_f16 parity type=%d nt=%d t=%d r=%d gpu=%g ref=%g", tp, nt, t, r, y_gpu[t * R + r], (float)ref);
            }
        }
        printf("  gpu_mm_q_f16 %s (R=%d, n=8/16/32/70): max_diff=%.3e\n", tnames[ti], R, max_qf16);
        if (tp == GT_Q4_0 || tp == GT_Q8_0) {
            /* Fused gate+up+act -> f16 (2D SLM kernels; Q4_0 and Q8_0), aligned + tail n and tail rows. */
            const int gu_n[6] = { 8, 16, 32, 64, 70, 128 };
            const int gu_rows[2] = { R, 40 };   /* 40 = partial 32-col tile */
            int ig_hb = 0;
            enum { GU_TOK = 128 };
            int ig_gha = 0;
            uint16_t *gha = xellm_gpu_alloc_host((size_t)GU_TOK * K * sizeof(uint16_t), 64, &ig_gha);
            for (int t = 0; t < GU_TOK; t++)   /* reuse the existing activations (no extra RNG draws) */
                memcpy(gha + (size_t)t * K, ha + (size_t)(t % N_TOK) * K, K * sizeof(uint16_t));
            uint16_t *hb = xellm_gpu_alloc_host((size_t)GU_TOK * R * sizeof(uint16_t), 64, &ig_hb);
            for (int gmode = 0; gmode <= 2; gmode++) {   /* 0 = old 1D (Q4_0 only), 1 = default, 2 = force 2D */
            if (gmode == 0 && tp != GT_Q4_0) continue;
            xellm_gpu_set_gu_2d(g, gmode);
            for (int ri = 0; ri < 2; ri++) {
                qmat qg = qm;
                qg.out = gu_rows[ri];
                for (int act_type = 0; act_type <= 1; act_type++) {
                    double max_gu = 0.0;
                    for (int ni = 0; ni < 6; ni++) {
                        const int n = gu_n[ni];
                        memset(hb, 0, (size_t)GU_TOK * R * sizeof(uint16_t));
                        CHECK_MSG(xellm_gpu_mm_q4_f16_gate_up_act_async(g, &qg, &qg, gha, K, hb, R, n, act_type) == 0 &&
                                  xellm_gpu_sync(g) == 0, "gpu_mm_gate_up_act type=%d act=%d n=%d", tp, act_type, n);
                        for (int t = 0; t < n; t++) for (int r = 0; r < gu_rows[ri]; r++) {
                            double ref = 0;
                            for (int i = 0; i < K; i++)
                                ref += (double)w_ref[r * K + i] * lf_f16_to_f32(gha[t * K + i]);
                            float gv = (float)ref, uv = (float)ref, av;
                            if (act_type == 0) av = (gv / (1.0f + expf(-gv))) * uv;
                            else av = (0.5f * gv * (1.0f + tanhf(0.7978845608f * (gv + 0.044715f * gv * gv * gv)))) * uv;
                            float got = lf_f16_to_f32(hb[t * R + r]);
                            double d = fabs((double)got - av) / (fabs((double)av) + 1.0);
                            if (d > max_gu) max_gu = d;
                            CHECK_MSG(fabsf(got - av) <= 5e-2f * (fabsf(av) + 1.0f),
                                      "gpu_mm_gate_up_act parity type=%d act=%d n=%d t=%d r=%d gpu=%g ref=%g",
                                      tp, act_type, n, t, r, got, av);
                        }
                        /* columns beyond `out` and tokens beyond n must stay untouched */
                        for (int t = 0; t < n; t++) for (int r = gu_rows[ri]; r < R; r++)
                            CHECK_MSG(hb[t * R + r] == 0, "gate_up_act wrote past out type=%d n=%d t=%d r=%d", tp, n, t, r);
                        for (int t = n; t < GU_TOK; t++) for (int r = 0; r < R; r++)
                            CHECK_MSG(hb[t * R + r] == 0, "gate_up_act wrote past n type=%d n=%d t=%d r=%d", tp, n, t, r);
                    }
                    printf("  gpu_gate_up_act %s mode=%d act=%d rows=%d (n=8/16/32/64/70/128): max_rel_diff=%.3e\n",
                           tnames[ti], gmode, act_type, gu_rows[ri], max_gu);
                }
            }
            }
            xellm_gpu_set_gu_2d(g, 1);
            xellm_gpu_free_host(hb, ig_hb);
            xellm_gpu_free_host(gha, ig_gha);
        }

        int ig_fa = 0;
        float *fa = xellm_gpu_alloc_host((size_t)70 * K * sizeof(float), 64, &ig_fa);
        for (int i = 0; i < 70 * K; i++)
            fa[i] = frand() * 2.0f;
        double max_qf32 = 0.0;
        for (int ni = 0; ni < 4; ni++) {
            int nt = nt_list[ni];
            CHECK_MSG(xellm_gpu_mm_q_f32(g, &task, 1, fa, K, nt) == 0, "gpu_mm_q_f32 type=%d nt=%d", tp, nt);
            for (int t = 0; t < nt; t++) for (int r = 0; r < R; r++) {
                double ref = 0;
                for (int i = 0; i < K; i++)
                    ref += (double)w_ref[r * K + i] * (double)fa[t * K + i];
                double d = fabs((double)y_gpu[t * R + r] - ref);
                if (d > max_qf32) max_qf32 = d;
                CHECK_MSG(fabsf(y_gpu[t * R + r] - (float)ref) <= 1e-3f * (fabsf((float)ref) + 1.0f),
                          "gpu_mm_q_f32 parity type=%d nt=%d t=%d r=%d gpu=%g ref=%g", tp, nt, t, r, y_gpu[t * R + r], (float)ref);
            }
        }
        printf("  gpu_mm_q_f32 %s (R=%d, n=8/16/32/70): max_diff=%.3e\n", tnames[ti], R, max_qf32);
        if (tp == GT_Q4_0) {
            int ig_fb = 0;
            float *fb = xellm_gpu_alloc_host((size_t)70 * R * sizeof(float), 64, &ig_fb);
            for (int act_type = 0; act_type <= 1; act_type++) {
                CHECK_MSG(xellm_gpu_mm_q4_f32_gate_up_act_async(g, &qm, &qm, fa, K, fb, R, 70, act_type) == 0 &&
                          xellm_gpu_sync(g) == 0, "gpu_mm_q4_f32_gate_up_act act=%d", act_type);
                double max_act_diff = 0.0;
                for (int t = 0; t < 70; t++) for (int r = 0; r < R; r++) {
                    double ref = 0;
                    for (int i = 0; i < K; i++)
                        ref += (double)w_ref[r * K + i] * (double)fa[t * K + i];
                    float gv = (float)ref, uv = (float)ref, av;
                    if (act_type == 0) av = (gv / (1.0f + expf(-gv))) * uv;
                    else av = (0.5f * gv * (1.0f + tanhf(0.7978845608f * (gv + 0.044715f * gv * gv * gv)))) * uv;
                    float got = fb[t * R + r];
                    double d = fabs((double)got - (double)av);
                    if (d > max_act_diff) max_act_diff = d;
                    CHECK_MSG(fabsf(got - av) <= 1e-3f * (fabsf(av) + 1.0f),
                              "gpu_mm_q4_f32_gate_up_act parity act=%d t=%d r=%d gpu=%g ref=%g", act_type, t, r, got, av);
                }
                printf("  gpu_mm_q4_f32_gate_up_act act=%d (R=%d, n=70): max_diff=%.3e\n", act_type, R, max_act_diff);
            }
            xellm_gpu_free_host(fb, ig_fb);
        }
        xellm_gpu_free_host(fa, ig_fa);

        free(w_raw);
        free(w_ref);
        xellm_gpu_free_host(rqs, ig_qs);
        xellm_gpu_free_host(rd, ig_d);
        xellm_gpu_free_host(fp16_b, ig_fp16);
    }

    /* Stage 1 activation parity: xellm_gpu_act_mul_quant (SiLU=0, GELU_tanh=1) */
    {
        enum { N_ACT = 4, FF = 128, QNB = FF / QK };
        int ig_g = 0, ig_u = 0, ig_qa2 = 0;
        float *gate = xellm_gpu_alloc_host((size_t)N_ACT * FF * sizeof(float), 64, &ig_g);
        float *up   = xellm_gpu_alloc_host((size_t)N_ACT * FF * sizeof(float), 64, &ig_u);
        block_q8 *qa2 = xellm_gpu_alloc_host((size_t)N_ACT * QNB * sizeof(block_q8), 64, &ig_qa2);
        for (int i = 0; i < N_ACT * FF; i++) {
            gate[i] = frand() * 3.0f;
            up[i] = frand() * 2.0f;
        }
        const float k_gelu = 0.7978845608f;
        for (int act_type = 0; act_type <= 1; act_type++) {
            CHECK_MSG(xellm_gpu_act_mul_quant(g, gate, FF, up, FF, qa2, QNB, N_ACT, FF, act_type) == 0 &&
                      xellm_gpu_sync(g) == 0,
                      "gpu_act_mul_quant act=%d", act_type);
            for (int t = 0; t < N_ACT; t++) {
                float dq[FF];
                for (int b = 0; b < QNB; b++) {
                    float d = qa2[t * QNB + b].d;
                    for (int j = 0; j < QK; j++)
                        dq[b * QK + j] = d * (float)qa2[t * QNB + b].qs[j];
                }
                for (int i = 0; i < FF; i++) {
                    float gx = gate[t * FF + i], ux = up[t * FF + i];
                    float act = act_type == 0
                        ? gx / (1.0f + expf(-gx))
                        : 0.5f * gx * (1.0f + tanhf(k_gelu * (gx + 0.044715f * gx * gx * gx)));
                    float ref = act * ux;
                    CHECK_MSG(fabsf(dq[i] - ref) <= 2.5e-2f * (fabsf(ref) + 1.0f),
                              "gpu_act_mul_quant act=%d t=%d i=%d got=%g ref=%g",
                              act_type, t, i, dq[i], ref);
                }
            }
        }
        xellm_gpu_free_host(gate, ig_g);
        xellm_gpu_free_host(up, ig_u);
        xellm_gpu_free_host(qa2, ig_qa2);
    }

    /* Stage 1 attention parity: D=256 (null norm/gate, f32+f16 out) & D=512 (norm/gate/win, prefill+gen) */
    const int attn_dims[2] = { 256, 512 };
    for (int di = 0; di < 2; di++) {
        int D = attn_dims[di];
        int H = di == 0 ? 4 : 2;
        int KV = di == 0 ? 2 : 1;
        int cap_a = 32;
        int win = di == 0 ? 0 : 4;
        int n_prefill = 6;
        int n_total = n_prefill + 1;
        int use_norm_gate = (di == 1);
        float scale = 1.0f / sqrtf((float)D);
        float eps = 1e-6f;
        int kv_stride = KV * D;
        int h2 = D / 2;

        int ig_q = 0, ig_k = 0, ig_v = 0, ig_qn = 0, ig_kn = 0, ig_if = 0;
        int ig_kc = 0, ig_vc = 0, ig_gt = 0, ig_out = 0, ig_of16 = 0;
        float *q = xellm_gpu_alloc_host((size_t)n_total * H * D * sizeof(float), 64, &ig_q);
        float *k = xellm_gpu_alloc_host((size_t)n_total * KV * D * sizeof(float), 64, &ig_k);
        float *v = xellm_gpu_alloc_host((size_t)n_total * KV * D * sizeof(float), 64, &ig_v);
        float *qn = use_norm_gate ? xellm_gpu_alloc_host((size_t)D * sizeof(float), 64, &ig_qn) : NULL;
        float *kn = use_norm_gate ? xellm_gpu_alloc_host((size_t)D * sizeof(float), 64, &ig_kn) : NULL;
        float *ifreq = xellm_gpu_alloc_host((size_t)h2 * sizeof(float), 64, &ig_if);
        uint16_t *kc = xellm_gpu_alloc_host((size_t)cap_a * kv_stride * sizeof(uint16_t), 64, &ig_kc);
        uint16_t *vc = xellm_gpu_alloc_host((size_t)cap_a * kv_stride * sizeof(uint16_t), 64, &ig_vc);
        float *gate = use_norm_gate ? xellm_gpu_alloc_host((size_t)n_total * H * sizeof(float), 64, &ig_gt) : NULL;
        float *out = xellm_gpu_alloc_host((size_t)n_total * H * D * sizeof(float), 64, &ig_out);
        uint16_t *out_f16 = xellm_gpu_alloc_host((size_t)n_total * H * D * sizeof(uint16_t), 64, &ig_of16);

        float *q_orig = malloc((size_t)n_total * H * D * sizeof(float));
        float *k_orig = malloc((size_t)n_total * KV * D * sizeof(float));
        for (int i = 0; i < n_total * H * D; i++) {
            q[i] = frand() * 0.5f;
            q_orig[i] = q[i];
        }
        if (gate) {
            for (int i = 0; i < n_total * H; i++) gate[i] = frand() * 1.2f;
        }
        for (int i = 0; i < n_total * KV * D; i++) {
            k[i] = frand() * 0.5f;
            k_orig[i] = k[i];
            v[i] = frand() * 0.5f;
        }
        if (qn && kn) {
            for (int d = 0; d < D; d++) {
                qn[d] = 0.8f + 0.4f * frand();
                kn[d] = 0.8f + 0.4f * frand();
            }
        }
        for (int d = 0; d < h2; d++)
            ifreq[d] = powf(10000.0f, -2.0f * (float)d / (float)D);
        memset(kc, 0, (size_t)cap_a * kv_stride * sizeof(uint16_t));
        memset(vc, 0, (size_t)cap_a * kv_stride * sizeof(uint16_t));

        /* Prefill batch of n_prefill, then single-token decode (n_tok=1 -> attn_flash_gen) */
        CHECK_MSG(xellm_gpu_attn_qk_prep(g, q, H * D, k, KV * D, v, KV * D, qn, kn, ifreq,
                                       kc, vc, 0, win, cap_a, n_prefill, H, KV, D, eps) == 0,
                  "attn_qk_prep prefill D=%d", D);
        CHECK_MSG(xellm_gpu_attn_flash(g, q, H * D, kc, vc, gate, gate ? H : 0,
                                     out, H * D, NULL, 0, win, cap_a, scale,
                                     n_prefill, H, KV, D) == 0,
                  "attn_flash prefill D=%d", D);
        /* Also test out_f16 path on prefill */
        CHECK_MSG(xellm_gpu_attn_flash(g, q, H * D, kc, vc, gate, gate ? H : 0,
                                     out, H * D, out_f16, 0, win, cap_a, scale,
                                     n_prefill, H, KV, D) == 0,
                  "attn_flash prefill f16 D=%d", D);
        CHECK_MSG(xellm_gpu_attn_qk_prep(g, q + n_prefill * H * D, H * D,
                                       k + n_prefill * KV * D, KV * D,
                                       v + n_prefill * KV * D, KV * D,
                                       qn, kn, ifreq, kc, vc, n_prefill, win, cap_a,
                                       1, H, KV, D, eps) == 0,
                  "attn_qk_prep gen D=%d", D);
        CHECK_MSG(xellm_gpu_attn_flash(g, q + n_prefill * H * D, H * D, kc, vc,
                                     gate ? gate + n_prefill * H : NULL, gate ? H : 0,
                                     out + n_prefill * H * D, H * D,
                                     NULL,
                                     n_prefill, win, cap_a, scale, 1, H, KV, D) == 0 &&
                  xellm_gpu_sync(g) == 0,
                  "attn_flash gen D=%d", D);

        /* Scalar CPU reference for Q/K norm + RoPE + causal/SWA attention + optional sigmoid gate */
        float *qr = malloc((size_t)n_total * H * D * sizeof(float));
        float *kr = malloc((size_t)n_total * KV * D * sizeof(float));
        memcpy(qr, q_orig, (size_t)n_total * H * D * sizeof(float));
        memcpy(kr, k_orig, (size_t)n_total * KV * D * sizeof(float));
        for (int t = 0; t < n_total; t++) {
            float pos = (float)t;
            for (int h = 0; h < H; h++) {
                float *vh = qr + (size_t)t * H * D + h * D;
                if (qn) {
                    double ss = 0;
                    for (int d = 0; d < D; d++) ss += (double)vh[d] * vh[d];
                    float inv = 1.0f / sqrtf((float)(ss / D) + eps);
                    for (int d = 0; d < D; d++) vh[d] *= inv * qn[d];
                }
                for (int d = 0; d < h2; d++) {
                    float a = pos * ifreq[d], cs = cosf(a), sn = sinf(a);
                    float x0 = vh[d], x1 = vh[d + h2];
                    vh[d] = x0 * cs - x1 * sn;
                    vh[d + h2] = x0 * sn + x1 * cs;
                }
            }
            for (int kv = 0; kv < KV; kv++) {
                float *vh = kr + (size_t)t * KV * D + kv * D;
                if (kn) {
                    double ss = 0;
                    for (int d = 0; d < D; d++) ss += (double)vh[d] * vh[d];
                    float inv = 1.0f / sqrtf((float)(ss / D) + eps);
                    for (int d = 0; d < D; d++) vh[d] *= inv * kn[d];
                }
                for (int d = 0; d < h2; d++) {
                    float a = pos * ifreq[d], cs = cosf(a), sn = sinf(a);
                    float x0 = vh[d], x1 = vh[d + h2];
                    vh[d] = x0 * cs - x1 * sn;
                    vh[d + h2] = x0 * sn + x1 * cs;
                }
            }
        }
        int gqa = H / KV;
        for (int t = 0; t < n_total; t++) {
            int s0 = (win > 0 && t >= win) ? t - win + 1 : 0;
            for (int h = 0; h < H; h++) {
                int kv = h / gqa;
                const float *qh = qr + (size_t)t * H * D + h * D;
                float sc[16];
                float mx = -1e30f;
                for (int s = s0; s <= t; s++) {
                    const float *kh = kr + (size_t)s * KV * D + kv * D;
                    double dot = 0;
                    for (int d = 0; d < D; d++) dot += (double)qh[d] * kh[d];
                    sc[s - s0] = (float)(dot * scale);
                    if (sc[s - s0] > mx) mx = sc[s - s0];
                }
                double sum = 0;
                for (int s = s0; s <= t; s++) {
                    sc[s - s0] = expf(sc[s - s0] - mx);
                    sum += sc[s - s0];
                }
                float invs = 1.0f / (float)sum;
                for (int d = 0; d < D; d++) {
                    double acc = 0;
                    for (int s = s0; s <= t; s++) {
                        float vh = lf_f16_to_f32(lf_f32_to_f16(v[(size_t)s * KV * D + kv * D + d]));
                        acc += (double)(sc[s - s0] * invs) * vh;
                    }
                    float ref = (float)acc;
                    if (gate) {
                        float gx = gate[(size_t)t * H + h];
                        ref *= 1.0f / (1.0f + expf(-gx));
                    }
                    float got = out[(size_t)t * H * D + h * D + d];
                    CHECK_MSG(fabsf(got - ref) <= 6e-3f * (fabsf(ref) + 1.0f),
                              "attn D=%d t=%d h=%d d=%d got=%g ref=%g", D, t, h, d, got, ref);
                    if (t < n_prefill) {
                        float got16 = lf_f16_to_f32(out_f16[(size_t)t * H * D + h * D + d]);
                        CHECK_MSG(fabsf(got16 - ref) <= 6e-3f * (fabsf(ref) + 1.0f),
                                  "attn_f16 D=%d t=%d h=%d d=%d got=%g ref=%g", D, t, h, d, got16, ref);
                    }
                }
            }
        }
        free(qr); free(kr); free(q_orig); free(k_orig);
        xellm_gpu_free_host(q, ig_q); xellm_gpu_free_host(k, ig_k); xellm_gpu_free_host(v, ig_v);
        if (qn) xellm_gpu_free_host(qn, ig_qn);
        if (kn) xellm_gpu_free_host(kn, ig_kn);
        xellm_gpu_free_host(ifreq, ig_if);
        xellm_gpu_free_host(kc, ig_kc); xellm_gpu_free_host(vc, ig_vc);
        if (gate) xellm_gpu_free_host(gate, ig_gt);
        xellm_gpu_free_host(out, ig_out);
        if (out_f16) xellm_gpu_free_host(out_f16, ig_of16);
    }

    xellm_gpu_free_host(qa, ig_qa);
    xellm_gpu_free_host(ha, ig_ha);
    xellm_gpu_free_host(y_gpu, ig_y);

    test_gpu_ptq1_0_parity(g);
    test_gpu_hadamard_parity(g);
    test_gpu_had128_fusion_parity(g);

    xellm_gpu_free(g);
}

static void test_ffn_fused(void) {
    uint64_t saved_rs = rs;
    enum { K = 256, NB = K / QK, R = 128 };
    const int types[] = { GT_Q4_0, GT_Q4_1, GT_Q5_K, GT_Q8_0 };
    float input[K], g[R], u[R]; block_q8 qa[NB], original[NB], ref[R / QK], out[R / QK];
    for (int i = 0; i < K; i++) input[i] = frand();
    quantize_q8(input, qa, K); memcpy(original, qa, sizeof qa);
    xellm_config c = {0}; c.n_ff = R;
    xellm_model model = {0};
    xellm_engine e = {0}; e.model = &model; e.act_q8 = qa; e.dot8 = quant_pick_q4_kernel8(); e.dot16 = quant_pick_q4_kernel16();
    xellm_fwd_ctx f = { .engine = &e, .model = &model, .cfg = &c, .n_tok = 1, .qstride = NB };
    for (int threads = 1; threads <= 4; threads += 3) {
        e.pool = pool_create(threads, 0);
        for (int t = 0; t < 4; t++) {
            int type = types[t], qsstep = type == GT_Q8_0 ? 256 : type == GT_Q5_K ? 160 : 128;
            int dstep = type == GT_Q4_1 ? 16 : type == GT_Q5_K ? 10 : 8;
            size_t bs = type == GT_Q4_0 ? sizeof(block_q4_0) : type == GT_Q4_1 ? sizeof(block_q4_1) : type == GT_Q5_K ? sizeof(block_q5_K) : sizeof(block_q8_0);
            size_t count = (size_t)R * (type == GT_Q5_K ? 1 : NB);
            qmat mats[2] = {0}; void *raw[2]; uint8_t *qs[2]; uint16_t *d[2];
            for (int m = 0; m < 2; m++) {
                raw[m] = calloc(count, bs); qs[m] = malloc((R / 8) * NB * qsstep); d[m] = malloc((R / 8) * NB * dstep * sizeof(uint16_t));
                for (int r = 0; r < R; r++) {
                    float w[K]; for (int i = 0; i < K; i++) w[i] = frand() * 0.2f;
                    if (type == GT_Q4_0) quantize_row_q4_0(w, (block_q4_0 *)raw[m] + r * NB, K);
                    else if (type == GT_Q4_1) quantize_row_q4_1(w, (block_q4_1 *)raw[m] + r * NB, K);
                    else if (type == GT_Q8_0) { block_q8_0 *b = (block_q8_0 *)raw[m] + r * NB; for (int k = 0; k < NB; k++) { b[k].d = lf_f32_to_f16(0.001f); for (int i = 0; i < QK; i++) b[k].qs[i] = (int8_t)((int)(rnd64() % 255) - 127); } }
                    else { block_q5_K *b = (block_q5_K *)raw[m] + r; b->d = lf_f32_to_f16(0.001f); b->dmin = lf_f32_to_f16(0.001f); for (int i = 0; i < 12; i++) b->scales[i] = (uint8_t)rnd64(); for (int i = 0; i < 256 / 8; i++) b->qh[i] = (uint8_t)rnd64(); for (int i = 0; i < 256 / 2; i++) b->qs[i] = (uint8_t)rnd64(); }
                }
                if (type == GT_Q4_0) repack_q4_0(raw[m], NB, R, qs[m], d[m]);
                else if (type == GT_Q4_1) repack_q4_1(raw[m], NB, R, qs[m], d[m]);
                else if (type == GT_Q5_K) repack_q5_K(raw[m], NB, R, qs[m], d[m]);
                else repack_q8_0(raw[m], NB, R, qs[m], d[m]);
                mats[m] = (qmat){ .w = raw[m], .qs = qs[m], .d = d[m], .in = K, .out = R, .type = type };
            }
            for (int a = 0; a < 2; a++) {
                xellm_act act = a ? XELLM_ACT_GELU_TANH : XELLM_ACT_SILU;
                mm_task tasks[] = { { &mats[0], g, R }, { &mats[1], u, R } };
                memcpy(qa, original, sizeof qa); f.qstride = NB; ops_mm(&f, tasks, 2); ops_act_mul_quant(&f, g, u, R, act); memcpy(ref, qa, sizeof ref);
                memcpy(qa, original, sizeof qa); f.qstride = NB;
                CHECK(ops_ffn_gate_up_quant(&f, &mats[0], &mats[1], act, out) == 0);
                for (int b = 0; b < R / QK; b++) { CHECK(ref[b].d == out[b].d); CHECK(ref[b].sigma == out[b].sigma); CHECK(memcmp(ref[b].qs, out[b].qs, QK) == 0); }
                CHECK(memcmp(qa, original, sizeof qa) == 0);
                CHECK(ops_ffn_gate_up_quant(&f, &mats[0], &mats[1], act, qa) != 0);
            }
            for (int m = 0; m < 2; m++) { free(raw[m]); free(qs[m]); free(d[m]); }
        }
        pool_destroy(e.pool);
    }
    rs = saved_rs;
}

static void test_iq4_nl_kernels(void) {
    static const int8_t kval[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };
    CHECK(gguf_type_block(GT_IQ4_NL) == 32);
    CHECK(gguf_row_bytes(GT_IQ4_NL, 32) == 18);
    CHECK(gguf_row_bytes(GT_IQ4_NL, 64) == 36);
    CHECK(gguf_row_bytes(GT_IQ4_NL, 33) == 0);
    CHECK(strcmp(gguf_type_name(GT_IQ4_NL), "IQ4_NL") == 0);

    /* dequant_row_iq4_nl & quant_dequant_row */
    {
        block_iq4_nl b[4]; float y[128], y2[128];
        for (int k = 0; k < 4; k++) {
            b[k].d = lf_f32_to_f16(0.05f * (float)(k + 1));
            for (int j = 0; j < 16; j++) b[k].qs[j] = (uint8_t)(((j + k) & 15) | (((15 - j + k) & 15) << 4));
        }
        dequant_row_iq4_nl(b, y, 128);
        quant_dequant_row(GT_IQ4_NL, b, y2, 128);
        CHECK(memcmp(y, y2, sizeof y) == 0);
        for (int k = 0; k < 4; k++) {
            float d = lf_f16_to_f32(b[k].d);
            for (int j = 0; j < 16; j++) {
                CHECK(y[k * 32 + j] == (float)kval[b[k].qs[j] & 15] * d);
                CHECK(y[k * 32 + j + 16] == (float)kval[b[k].qs[j] >> 4] * d);
            }
        }
    }

    /* dot_iq4_nl_f32, dot4_iq4_nl_f32, dot_iq4_nl_q8, dot4_iq4_nl_q8, dot2xN_iq4_nl_q8 */
    const int nbs[] = { 1, 2, 7, 17, 64 };
    for (unsigned ni = 0; ni < sizeof nbs / sizeof *nbs; ni++) {
        int nb = nbs[ni];
        for (int trial = 0; trial < 12; trial++) {
            block_iq4_nl w[4 * 64]; float xf[64 * QK]; block_q8 a[8 * 64];
            for (int r = 0; r < 4; r++) {
                for (int b = 0; b < nb; b++) {
                    w[r * nb + b].d = lf_f32_to_f16(frand() * 0.15f);
                    for (int j = 0; j < 16; j++) {
                        w[r * nb + b].qs[j] = trial == 0 ? 0x00 : trial == 1 ? 0xFF : (uint8_t)rnd64();
                    }
                }
            }
            for (int i = 0; i < nb * QK; i++) xf[i] = frand() * 1.5f;
            for (int t = 0; t < 8; t++) {
                for (int b = 0; b < nb; b++) {
                    a[t * nb + b].d = frand() * 0.1f;
                    int sig = 0;
                    for (int j = 0; j < QK; j++) {
                        int8_t v = (int8_t)(trial == 0 ? -128 : trial == 1 ? 127 : (int)(rnd64() % 255) - 127);
                        a[t * nb + b].qs[j] = v;
                        sig += v;
                    }
                    a[t * nb + b].sigma = (int16_t)sig;
                }
            }

            /* f32 dots */
            float o4f[4];
            dot4_iq4_nl_f32(nb, w, nb, xf, o4f);
            for (int r = 0; r < 4; r++) {
                float r1 = dot_iq4_nl_f32(nb, w + (size_t)r * nb, xf);
                CHECK_MSG(memcmp(&r1, &o4f[r], 4) == 0, "iq4_nl f32 x4 mismatch r=%d nb=%d", r, nb);
                double ex = 0, mag = 0;
                for (int b = 0; b < nb; b++) {
                    double wd = lf_f16_to_f32(w[r * nb + b].d);
                    for (int j = 0; j < 16; j++) {
                        double t0 = wd * kval[w[r * nb + b].qs[j] & 15] * xf[b * QK + j];
                        double t1 = wd * kval[w[r * nb + b].qs[j] >> 4] * xf[b * QK + j + 16];
                        ex += t0 + t1; mag += fabs(t0) + fabs(t1);
                    }
                }
                CHECK_MSG(fabs((double)r1 - ex) <= 2e-6 * mag + 1e-8, "iq4_nl_f32 %g vs %g", r1, ex);
            }

            /* q8 dots: 1-row, 4-row */
            float o4q[4];
            dot4_iq4_nl_q8(nb, w, nb, a, o4q);
            for (int r = 0; r < 4; r++) {
                float r1 = dot_iq4_nl_q8(nb, w + (size_t)r * nb, a);
                float scalar = 0.0f; double ex = 0, mag = 0;
                for (int b = 0; b < nb; b++) {
                    int s = 0;
                    for (int j = 0; j < 16; j++) {
                        s += (int)kval[w[r * nb + b].qs[j] & 15] * (int)a[b].qs[j];
                        s += (int)kval[w[r * nb + b].qs[j] >> 4] * (int)a[b].qs[j + 16];
                    }
                    float wd = lf_f16_to_f32(w[r * nb + b].d);
                    scalar = fmaf(wd * a[b].d, (float)s, scalar);
                    double term = (double)wd * (double)a[b].d * (double)s;
                    ex += term; mag += fabs(term);
                }
                CHECK_MSG(memcmp(&r1, &scalar, 4) == 0, "iq4_nl_q8 r=%d nb=%d %a vs %a", r, nb, r1, scalar);
                CHECK_MSG(memcmp(&o4q[r], &scalar, 4) == 0, "dot4_iq4_nl_q8 r=%d nb=%d", r, nb);
                CHECK(fabs((double)r1 - ex) <= 2e-6 * mag + 1e-9);
            }

            /* dot2xN_iq4_nl_q8 for n = 1..8 */
            for (int ntok = 1; ntok <= 8; ntok++) {
                float out2[8][2];
                dot2xN_iq4_nl_q8(nb, w, nb, a, nb, ntok, out2);
                for (int t = 0; t < ntok; t++) {
                    for (int r = 0; r < 2; r++) {
                        float r1 = dot_iq4_nl_q8(nb, w + (size_t)r * nb, a + (size_t)t * nb);
                        CHECK_MSG(memcmp(&out2[t][r], &r1, 4) == 0,
                                  "dot2xN_iq4_nl_q8 ntok=%d t=%d r=%d nb=%d", ntok, t, r, nb);
                    }
                }
            }
        }
    }
}

static void test_dot2xN_q8_0_q8(void) {
    const int nbs[] = { 1, 3, 16, 48 };
    for (unsigned ni = 0; ni < sizeof nbs / sizeof *nbs; ni++) {
        int nb = nbs[ni];
        for (int trial = 0; trial < 8; trial++) {
            block_q8_0 w[2 * 48]; block_q8 a[8 * 48];
            for (int r = 0; r < 2; r++) {
                for (int b = 0; b < nb; b++) {
                    w[r * nb + b].d = lf_f32_to_f16(frand() * 0.1f);
                    for (int j = 0; j < QK; j++)
                        w[r * nb + b].qs[j] = (int8_t)(trial == 0 ? -128 : trial == 1 ? 127 : (int)(rnd64() % 255) - 127);
                }
            }
            for (int t = 0; t < 8; t++) {
                for (int b = 0; b < nb; b++) {
                    a[t * nb + b].d = frand() * 0.1f;
                    int sig = 0;
                    for (int j = 0; j < QK; j++) {
                        int8_t v = (int8_t)(trial == 0 ? -128 : trial == 1 ? 127 : (int)(rnd64() % 255) - 127);
                        a[t * nb + b].qs[j] = v;
                        sig += v;
                    }
                    a[t * nb + b].sigma = (int16_t)sig;
                }
            }
            for (int ntok = 1; ntok <= 8; ntok++) {
                float out2[8][2];
                dot2xN_q8_0_q8(nb, w, nb, a, nb, ntok, out2);
                for (int t = 0; t < ntok; t++) {
                    for (int r = 0; r < 2; r++) {
                        double ex = 0, mag = 0;
                        for (int b = 0; b < nb; b++) {
                            int s = 0;
                            for (int j = 0; j < QK; j++) s += (int)w[r * nb + b].qs[j] * (int)a[t * nb + b].qs[j];
                            double term = (double)lf_f16_to_f32(w[r * nb + b].d) * (double)a[t * nb + b].d * (double)s;
                            ex += term; mag += fabs(term);
                        }
                        CHECK_MSG(fabs((double)out2[t][r] - ex) <= 2e-6 * mag + 1e-9,
                                  "dot2xN_q8_0_q8 ntok=%d t=%d r=%d nb=%d: %g vs %g",
                                  ntok, t, r, nb, out2[t][r], ex);
                    }
                }
            }
        }
    }
}

static void test_ptq1_0(void) {
    CHECK(gguf_type_block(GT_PTQ1_0) == 128);
    CHECK(gguf_row_bytes(GT_PTQ1_0, 5120) == 1120);
    CHECK(gguf_row_bytes(GT_PTQ1_0, 127) == 0);
    CHECK(strcmp(gguf_type_name(GT_PTQ1_0), "PTQ1_0") == 0);
    CHECK(offsetof(block_ptq1_0, d) == 26);
    /* Known byte fixture: 0x00 = five -1s, 0x80 = five zeros,
     * 0xff = five +1s; scale 0x4000 = 2. */
    block_ptq1_0 fixed = { .qs = {0}, .qh = {0x00, 0xff}, .d = 0x4000 };
    memset(fixed.qs + 8, 0x80, 8); memset(fixed.qs + 16, 0xff, 8);
    float y[256], a[256];
    dequant_row_ptq1_0(&fixed, y, 128);
    for (int p = 0; p < 5; p++) {
        for (int j = 0; j < 16; j++) CHECK(y[p * 16 + j] == (j < 8 ? -2.0f : 0.0f));
        for (int j = 0; j < 8; j++) CHECK(y[80 + p * 8 + j] == 2.0f);
    }
    for (int j = 0; j < 8; j++) CHECK(y[120 + j] == (j % 2 ? 2.0f : -2.0f));
    /* Construct every valid five-trit codeword by integer base-three digits,
     * independently of the decoder's modulo-256 arithmetic. */
    for (int code = 0; code < 243; code++) {
        block_ptq1_0 w[2]; float expected[256];
        for (int b = 0; b < 2; b++) {
            float scale = code % 5 == 0 ? 0 : b ? -0.25f : 2.0f;
            w[b].d = lf_f32_to_f16(scale);
            for (int j = 0; j < 26; j++) {
                int digits = (code + 17 * j + b) % (j < 24 ? 243 : 81);
                int packed = j < 24 ? digits : digits * 3;
                uint8_t byte = (uint8_t)((packed * 256 + 242) / 243);
                if (j < 24) w[b].qs[j] = byte; else w[b].qh[j - 24] = byte;
                int width = j < 16 ? 16 : j < 24 ? 8 : 2;
                int base = j < 16 ? j : j < 24 ? 80 + j - 16 : 120 + j - 24;
                int divisor = j < 24 ? 81 : 27;
                for (int p = 0; divisor; p++, divisor /= 3)
                    expected[b * 128 + base + p * width] = scale * (digits / divisor % 3 - 1);
            }
        }
        quant_dequant_row(GT_PTQ1_0, w, y, 256);
        double dot = 0, mag = 0;
        for (int i = 0; i < 256; i++) {
            CHECK(y[i] == expected[i]);
            a[i] = frand() * (i % 3 ? 0.125f : 32.0f);
            dot += (double)expected[i] * a[i]; mag += fabs((double)expected[i] * a[i]);
        }
        CHECK(fabs(dot_ptq1_0_f32_ref(2, w, a) - dot) < 2e-6 * mag + 1e-8);
        CHECK(fabs(dot_ptq1_0_f32(2, w, a) - dot) < 2e-6 * mag + 1e-8);
    }
    CHECK(dot_ptq1_0_f32(0, &fixed, a) == 0);

    /* Multi-width dot_ptq1_0_f32 optimization parity vs dot_ptq1_0_f32_ref */
    const int nbs128[] = { 1, 2, 3, 7, 16 };
    for (unsigned ni = 0; ni < sizeof nbs128 / sizeof *nbs128; ni++) {
        int nb = nbs128[ni], K = nb * QK_PTQ1_0;
        block_ptq1_0 *wb = malloc((size_t)nb * sizeof *wb);
        float *xa = malloc((size_t)K * sizeof *xa);
        float *wdq = malloc((size_t)K * sizeof *wdq);
        CHECK(wb && xa && wdq);
        for (int trial = 0; trial < 8; trial++) {
            fill_ptq1_0_blocks(wb, 1, nb);
            if (trial == 0) wb[0].d = 0;
            for (int i = 0; i < K; i++) xa[i] = frand() * 2.5f;
            dequant_row_ptq1_0(wb, wdq, K);
            double mag = 0.0;
            for (int i = 0; i < K; i++) mag += fabs((double)wdq[i] * xa[i]);
            float ref = dot_ptq1_0_f32_ref(nb, wb, xa);
            float opt = dot_ptq1_0_f32(nb, wb, xa);
            CHECK_MSG(fabs((double)opt - (double)ref) <= 2e-6 * mag + 1e-8,
                      "dot_ptq1_0_f32 nb=%d trial=%d opt=%g ref=%g", nb, trial, opt, ref);
        }
        free(wb); free(xa); free(wdq);
    }
}

static void test_ptq1_0_repack(void) {
    const int nbs128[] = { 1, 2, 5, 16 };
    const int outs[] = { 1, 5, 13, 19, 24 };
    const int ntoks[] = { 1, 2, 3, 4, 5, 7, 8, 9, 17 };
    const int max_tok = 17;

    for (unsigned ni = 0; ni < sizeof nbs128 / sizeof *nbs128; ni++) {
        int nb128 = nbs128[ni], nb32 = nb128 * 4, K = nb128 * QK_PTQ1_0;
        int astride = nb32 + 2;
        float *x = malloc((size_t)max_tok * K * sizeof *x);
        block_q8 *qa = malloc((size_t)max_tok * astride * sizeof *qa);
        CHECK(x && qa);
        memset(qa, 0, (size_t)max_tok * astride * sizeof *qa);
        for (int t = 0; t < max_tok; t++) {
            for (int i = 0; i < K; i++) x[(size_t)t * K + i] = frand() * 1.5f;
            quantize_q8(x + (size_t)t * K, qa + (size_t)t * astride, K);
        }

        for (unsigned oi = 0; oi < sizeof outs / sizeof *outs; oi++) {
            int out = outs[oi], groups = (out + 7) / 8;
            block_ptq1_0 *w = malloc((size_t)out * nb128 * sizeof *w);
            float *wdq = malloc((size_t)out * K * sizeof *wdq);
            uint8_t *wqs = malloc((size_t)groups * nb32 * 64);
            uint16_t *wd = malloc((size_t)groups * nb128 * 8 * sizeof(uint16_t));
            CHECK(w && wdq && wqs && wd);
            memset(wqs, 0xA5, (size_t)groups * nb32 * 64);
            memset(wd, 0x5A, (size_t)groups * nb128 * 8 * sizeof(uint16_t));

            fill_ptq1_0_blocks(w, out, nb128);
            for (int r = 0; r < out; r++)
                dequant_row_ptq1_0(w + (size_t)r * nb128, wdq + (size_t)r * K, K);

            repack_ptq1_0(w, nb32, out, wqs, wd);

            /* Verify tail-row zeroing in last repacked group */
            if (out % 8 != 0) {
                int lg = groups - 1;
                for (int b128 = 0; b128 < nb128; b128++) {
                    const uint16_t *dp = wd + ((size_t)lg * nb128 + b128) * 8;
                    for (int r = out % 8; r < 8; r++) {
                        CHECK(dp[r] == 0);
                        for (int s = 0; s < 4; s++) {
                            const uint8_t *qp = wqs + ((size_t)lg * nb32 + b128 * 4 + s) * 64;
                            for (int k = 0; k < 4; k++) {
                                CHECK(qp[r * 4 + k] == 0);
                                CHECK(qp[32 + r * 4 + k] == 0);
                            }
                        }
                    }
                }
            }

            float *ref_f32 = malloc((size_t)max_tok * out * sizeof(float));
            float *ref_q8  = malloc((size_t)max_tok * out * sizeof(float));
            float *q8_bnd  = malloc((size_t)max_tok * out * sizeof(float));
            CHECK(ref_f32 && ref_q8 && q8_bnd);
            for (int t = 0; t < max_tok; t++) {
                const block_q8 *at = qa + (size_t)t * astride;
                for (int r = 0; r < out; r++) {
                    ref_f32[(size_t)t * out + r] = dot_ptq1_0_f32_ref(nb128, w + (size_t)r * nb128, x + (size_t)t * K);
                    double dq_dot = 0.0, err_bnd = 0.0, mag = 0.0;
                    for (int b = 0; b < nb32; b++) {
                        double ad = at[b].d;
                        double b_l1 = 0.0;
                        for (int j = 0; j < QK; j++) {
                            double wv = wdq[(size_t)r * K + b * QK + j];
                            double av = ad * (double)at[b].qs[j];
                            dq_dot += wv * av;
                            b_l1 += fabs(wv);
                            mag += fabs(wv * (double)x[(size_t)t * K + b * QK + j]);
                        }
                        err_bnd += b_l1 * (0.52 * fabs(ad) + 1e-6);
                    }
                    ref_q8[(size_t)t * out + r] = (float)dq_dot;
                    q8_bnd[(size_t)t * out + r] = (float)(err_bnd + 1e-4 * mag + 1e-5);
                }
            }

            /* dot8_ptq1_0 & dot16_ptq1_0 on t = 0 */
            for (int g = 0; g < groups; g++) {
                float o8[8];
                dot8_ptq1_0(nb32, wqs + (size_t)g * nb32 * 64, wd + (size_t)g * nb128 * 8, qa, o8);
                for (int r = 0; r < 8; r++) {
                    int row = g * 8 + r;
                    if (row < out) {
                        float rq = ref_q8[row], rf = ref_f32[row];
                        CHECK_MSG(fabsf(o8[r] - rq) <= 2e-4f * (fabsf(rq) + 1.0f),
                                  "dot8_ptq1_0 nb32=%d out=%d row=%d got=%g q8=%g", nb32, out, row, o8[r], rq);
                        CHECK_MSG(fabsf(o8[r] - rf) <= q8_bnd[row],
                                  "dot8_ptq1_0 vs f32 nb32=%d out=%d row=%d got=%g ref=%g bnd=%g",
                                  nb32, out, row, o8[r], rf, q8_bnd[row]);
                    } else {
                        CHECK(o8[r] == 0.0f);
                    }
                }
            }
            if (out >= 16) {
                float o16[16], o8_0[8], o8_1[8];
                dot8_ptq1_0(nb32, wqs, wd, qa, o8_0);
                dot8_ptq1_0(nb32, wqs + (size_t)nb32 * 64, wd + (size_t)nb128 * 8, qa, o8_1);
                dot16_ptq1_0(nb32, wqs, wd, wqs + (size_t)nb32 * 64, wd + (size_t)nb128 * 8, qa, o16);
                for (int r = 0; r < 8; r++) {
                    CHECK_MSG(fabsf(o16[r] - o8_0[r]) <= 1e-6f, "dot16 lo nb32=%d r=%d", nb32, r);
                    CHECK_MSG(fabsf(o16[8 + r] - o8_1[r]) <= 1e-6f, "dot16 hi nb32=%d r=%d", nb32, r);
                }
            }

            /* gemm8_ptq1_0 (including tail groups and partial r_off/nout slices) */
            int ldy = out + 3;
            float *yg = malloc((size_t)max_tok * ldy * sizeof *yg);
            CHECK(yg);
            for (unsigned ti = 0; ti < sizeof ntoks / sizeof *ntoks; ti++) {
                int ntok = ntoks[ti];
                for (int i = 0; i < ntok * ldy; i++) yg[i] = -999.0f;
                for (int g = 0; g < groups; g++) {
                    int nout = out - g * 8 < 8 ? out - g * 8 : 8;
                    gemm8_ptq1_0(nb32, wqs + (size_t)g * nb32 * 64, wd + (size_t)g * nb128 * 8,
                                 qa, astride, ntok, yg + g * 8, ldy, 0, nout);
                }
                for (int t = 0; t < ntok; t++) {
                    if (ntok == 1) {
                        for (int g = 0; g < groups; g++) {
                            float o8[8];
                            dot8_ptq1_0(nb32, wqs + (size_t)g * nb32 * 64, wd + (size_t)g * nb128 * 8, qa, o8);
                            int nout = out - g * 8 < 8 ? out - g * 8 : 8;
                            for (int r = 0; r < nout; r++)
                                CHECK_MSG(memcmp(&yg[g * 8 + r], &o8[r], 4) == 0,
                                          "gemm8 ntok=1 bitwise nb32=%d out=%d row=%d", nb32, out, g * 8 + r);
                        }
                    }
                    for (int r = 0; r < out; r++) {
                        float got = yg[(size_t)t * ldy + r];
                        float rq = ref_q8[(size_t)t * out + r], rf = ref_f32[(size_t)t * out + r];
                        CHECK_MSG(fabsf(got - rq) <= 2e-4f * (fabsf(rq) + 1.0f),
                                  "gemm8 q8 nb32=%d out=%d ntok=%d t=%d r=%d got=%g rq=%g",
                                  nb32, out, ntok, t, r, got, rq);
                        CHECK_MSG(fabsf(got - rf) <= q8_bnd[(size_t)t * out + r],
                                  "gemm8 f32 nb32=%d out=%d ntok=%d t=%d r=%d got=%g rf=%g",
                                  nb32, out, ntok, t, r, got, rf);
                    }
                    for (int r = out; r < ldy; r++)
                        CHECK(yg[(size_t)t * ldy + r] == -999.0f);
                }

                /* Partial r_off / nout slices */
                if (out >= 5) {
                    const int r_off = (out >= 8) ? 2 : 1;
                    const int nout  = (out >= 8) ? 5 : 3;
                    const int pld   = 7;
                    float yp[17 * 7];
                    for (int i = 0; i < ntok * pld; i++) yp[i] = -888.0f;
                    gemm8_ptq1_0(nb32, wqs, wd, qa, astride, ntok, yp, pld, r_off, nout);
                    for (int t = 0; t < ntok; t++) {
                        for (int r = 0; r < nout; r++) {
                            float got = yp[(size_t)t * pld + r];
                            float rq = ref_q8[(size_t)t * out + r_off + r];
                            float rf = ref_f32[(size_t)t * out + r_off + r];
                            CHECK_MSG(fabsf(got - rq) <= 2e-4f * (fabsf(rq) + 1.0f),
                                      "gemm8 slice q8 nb32=%d ntok=%d t=%d r=%d", nb32, ntok, t, r);
                            CHECK_MSG(fabsf(got - rf) <= q8_bnd[(size_t)t * out + r_off + r],
                                      "gemm8 slice f32 nb32=%d ntok=%d t=%d r=%d", nb32, ntok, t, r);
                        }
                        for (int r = nout; r < pld; r++)
                            CHECK(yp[(size_t)t * pld + r] == -888.0f);
                    }
                }
            }
            free(yg);

            /* gemm16_ptq1_0 */
            if (out >= 16) {
                const int ldy16 = 20;
                float *y16 = malloc((size_t)max_tok * ldy16 * sizeof *y16);
                CHECK(y16);
                for (unsigned ti = 0; ti < sizeof ntoks / sizeof *ntoks; ti++) {
                    int ntok = ntoks[ti];
                    for (int i = 0; i < ntok * ldy16; i++) y16[i] = -666.0f;
                    gemm16_ptq1_0(nb32, wqs, wd, wqs + (size_t)nb32 * 64, wd + (size_t)nb128 * 8,
                                  qa, astride, ntok, y16, ldy16);
                    if (ntok == 1) {
                        float o16[16];
                        dot16_ptq1_0(nb32, wqs, wd, wqs + (size_t)nb32 * 64, wd + (size_t)nb128 * 8, qa, o16);
                        for (int r = 0; r < 16; r++)
                            CHECK_MSG(memcmp(&y16[r], &o16[r], 4) == 0,
                                      "gemm16 ntok=1 bitwise nb32=%d out=%d r=%d", nb32, out, r);
                    }
                    for (int t = 0; t < ntok; t++) {
                        for (int r = 0; r < 16; r++) {
                            float got = y16[(size_t)t * ldy16 + r];
                            float rq = ref_q8[(size_t)t * out + r];
                            float rf = ref_f32[(size_t)t * out + r];
                            CHECK_MSG(fabsf(got - rq) <= 2e-4f * (fabsf(rq) + 1.0f),
                                      "gemm16 q8 nb32=%d out=%d ntok=%d t=%d r=%d", nb32, out, ntok, t, r);
                            CHECK_MSG(fabsf(got - rf) <= q8_bnd[(size_t)t * out + r],
                                      "gemm16 f32 nb32=%d out=%d ntok=%d t=%d r=%d", nb32, out, ntok, t, r);
                        }
                        for (int r = 16; r < ldy16; r++)
                            CHECK(y16[(size_t)t * ldy16 + r] == -666.0f);
                    }
                }
                free(y16);
            }

            free(ref_f32); free(ref_q8); free(q8_bnd);
            free(w); free(wdq); free(wqs); free(wd);
        }
        free(x); free(qa);
    }
}

static float ref_ue4m3(uint8_t x) {
    if (x == 0 || x == 0x7F) return 0.0f;
    int exp = (x >> 3) & 0xF;
    int man = x & 0x7;
    float raw = (exp == 0) ? ldexpf((float)man, -9) : ldexpf(1.0f + (float)man / 8.0f, exp - 7);
    return raw * 0.5f;
}

static void test_nvfp4_kernels(void) {
    static const int8_t kval[16] = { 0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12 };
    CHECK(gguf_type_block(GT_NVFP4) == 64);
    CHECK(gguf_row_bytes(GT_NVFP4, 64) == 36);
    CHECK(gguf_row_bytes(GT_NVFP4, 128) == 72);
    CHECK(gguf_row_bytes(GT_NVFP4, 32) == 0);
    CHECK(strcmp(gguf_type_name(GT_NVFP4), "NVFP4") == 0);

    /* ue4m3_to_f32 across all 256 byte values */
    for (int i = 0; i < 256; i++) {
        float got = ue4m3_to_f32((uint8_t)i);
        float exp = ref_ue4m3((uint8_t)i);
        CHECK_MSG(memcmp(&got, &exp, 4) == 0, "ue4m3(%d): got=%g exp=%g", i, got, exp);
    }

    /* dequant_row_nvfp4 & quant_dequant_row */
    {
        block_nvfp4 b[2]; float y[128], y2[128];
        for (int k = 0; k < 2; k++) {
            for (int s = 0; s < 4; s++) b[k].d[s] = (uint8_t)(0x20 + k * 7 + s * 5);
            for (int j = 0; j < 32; j++) b[k].qs[j] = (uint8_t)(((j + k) & 15) | (((15 - j + k) & 15) << 4));
        }
        dequant_row_nvfp4(b, y, 128);
        quant_dequant_row(GT_NVFP4, b, y2, 128);
        CHECK(memcmp(y, y2, sizeof y) == 0);
        for (int k = 0; k < 2; k++) {
            for (int s = 0; s < 4; s++) {
                float d = ue4m3_to_f32(b[k].d[s]);
                for (int j = 0; j < 8; j++) {
                    uint8_t q = b[k].qs[s * 8 + j];
                    CHECK(y[k * 64 + s * 16 + j]     == (float)kval[q & 15] * d);
                    CHECK(y[k * 64 + s * 16 + j + 8] == (float)kval[q >> 4] * d);
                }
            }
        }
    }

    /* dot_nvfp4_f32, dot4_nvfp4_f32, dot_nvfp4_q8, dot4_nvfp4_q8, dot2xN_nvfp4_q8 */
    const int nb64s[] = { 1, 2, 5, 18 };
    for (unsigned ni = 0; ni < sizeof nb64s / sizeof *nb64s; ni++) {
        int nb64 = nb64s[ni], nb32 = nb64 * 2;
        for (int trial = 0; trial < 8; trial++) {
            block_nvfp4 w[4 * 18]; float xf[18 * 64]; block_q8 a[8 * 36];
            for (int r = 0; r < 4; r++) {
                for (int b = 0; b < nb64; b++) {
                    for (int s = 0; s < 4; s++)
                        w[r * nb64 + b].d[s] = (uint8_t)(0x18 + ((r * 13 + b * 7 + s * 5 + trial) % 0x48));
                    for (int j = 0; j < 32; j++)
                        w[r * nb64 + b].qs[j] = trial == 0 ? 0x00 : trial == 1 ? 0x77 : (uint8_t)rnd64();
                }
            }
            for (int i = 0; i < nb64 * 64; i++) xf[i] = frand() * 1.5f;
            for (int t = 0; t < 8; t++) {
                for (int b = 0; b < nb32; b++) {
                    a[t * nb32 + b].d = frand() * 0.1f;
                    int sig = 0;
                    for (int j = 0; j < QK; j++) {
                        int8_t v = (int8_t)(trial == 0 ? -128 : trial == 1 ? 127 : (int)(rnd64() % 255) - 127);
                        a[t * nb32 + b].qs[j] = v;
                        sig += v;
                    }
                    a[t * nb32 + b].sigma = (int16_t)sig;
                }
            }
            float wdq[4 * 18 * 64];
            for (int r = 0; r < 4; r++) dequant_row_nvfp4(w + r * nb64, wdq + r * nb64 * 64, nb64 * 64);

            float out4_f32[4];
            dot4_nvfp4_f32(nb64, w, nb64, xf, out4_f32);
            for (int r = 0; r < 4; r++) {
                double ref = 0;
                for (int i = 0; i < nb64 * 64; i++) ref += (double)wdq[r * nb64 * 64 + i] * (double)xf[i];
                float d1 = dot_nvfp4_f32(nb64, w + r * nb64, xf);
                CHECK_MSG(fabsf(d1 - (float)ref) <= 1e-4f * (fabsf((float)ref) + 1.0f),
                          "dot_nvfp4_f32 nb64=%d r=%d got=%g ref=%g", nb64, r, d1, (float)ref);
                CHECK_MSG(fabsf(out4_f32[r] - (float)ref) <= 1e-4f * (fabsf((float)ref) + 1.0f),
                          "dot4_nvfp4_f32 nb64=%d r=%d got=%g ref=%g", nb64, r, out4_f32[r], (float)ref);
            }

            float out4_q8[4];
            dot4_nvfp4_q8(nb64, w, nb64, a, out4_q8);
            for (int r = 0; r < 4; r++) {
                double ref = 0;
                for (int b = 0; b < nb32; b++) {
                    for (int j = 0; j < QK; j++)
                        ref += (double)wdq[r * nb64 * 64 + b * QK + j] * (double)(a[b].d * (float)a[b].qs[j]);
                }
                float d1 = dot_nvfp4_q8(nb64, w + r * nb64, a);
                CHECK_MSG(fabsf(d1 - (float)ref) <= 1e-4f * (fabsf((float)ref) + 1.0f),
                          "dot_nvfp4_q8 nb64=%d r=%d got=%g ref=%g", nb64, r, d1, (float)ref);
                CHECK_MSG(fabsf(out4_q8[r] - (float)ref) <= 1e-4f * (fabsf((float)ref) + 1.0f),
                          "dot4_nvfp4_q8 nb64=%d r=%d got=%g ref=%g", nb64, r, out4_q8[r], (float)ref);
            }

            for (int ntok = 1; ntok <= 6; ntok++) {
                float out2n[6][2];
                dot2xN_nvfp4_q8(nb64, w, nb64, a, nb32, ntok, out2n);
                for (int t = 0; t < ntok; t++) {
                    for (int r = 0; r < 2; r++) {
                        float r1 = dot_nvfp4_q8(nb64, w + r * nb64, a + t * nb32);
                        CHECK_MSG(fabsf(out2n[t][r] - r1) <= 1e-4f * (fabsf(r1) + 1.0f),
                                  "dot2xN_nvfp4_q8 nb64=%d ntok=%d t=%d r=%d", nb64, ntok, t, r);
                    }
                }
            }
        }
    }

    /* repack_nvfp4, dot8_nvfp4, dot16_nvfp4, gemm8_nvfp4, gemm16_nvfp4 (tail rows + n=1,2,3,4,8,17) */
    {
        const int nb64 = 4, nb32 = 8, out = 17, max_tok = 17, astride = nb32;
        const int ntoks[] = { 1, 2, 3, 4, 8, 17 };
        block_nvfp4 *w = malloc((size_t)out * nb64 * sizeof *w);
        block_q8 *qa = malloc((size_t)max_tok * astride * sizeof *qa);
        int groups = (out + 7) / 8;
        uint8_t *wqs = malloc((size_t)groups * nb32 * 128);
        uint16_t *wd = malloc((size_t)groups * nb32 * 8 * sizeof(uint16_t));
        CHECK(w && qa && wqs && wd);
        for (int r = 0; r < out; r++) {
            for (int b = 0; b < nb64; b++) {
                for (int s = 0; s < 4; s++) w[r * nb64 + b].d[s] = (uint8_t)(0x20 + ((r * 5 + b * 3 + s) & 0x3F));
                for (int j = 0; j < 32; j++) w[r * nb64 + b].qs[j] = (uint8_t)rnd64();
            }
        }
        for (int t = 0; t < max_tok; t++) {
            for (int b = 0; b < nb32; b++) {
                qa[t * astride + b].d = frand() * 0.1f;
                int sig = 0;
                for (int j = 0; j < QK; j++) {
                    int8_t v = (int8_t)((int)(rnd64() % 255) - 127);
                    qa[t * astride + b].qs[j] = v;
                    sig += v;
                }
                qa[t * astride + b].sigma = (int16_t)sig;
            }
        }
        repack_nvfp4(w, nb64, out, wqs, wd);

        const int ldy = 20;
        float *yg = malloc((size_t)max_tok * ldy * sizeof *yg);
        CHECK(yg);
        for (unsigned ti = 0; ti < sizeof ntoks / sizeof *ntoks; ti++) {
            int ntok = ntoks[ti];
            for (int g = 0; g < groups; g++) {
                int take = out - g * 8;
                if (take > 8) take = 8;
                gemm8_nvfp4(nb32, wqs + (size_t)g * nb32 * 128, wd + (size_t)g * nb32 * 8,
                            qa, astride, ntok, yg + g * 8, ldy, 0, take);
            }
            for (int t = 0; t < ntok; t++) {
                for (int r = 0; r < out; r++) {
                    float ref = dot_nvfp4_q8(nb64, w + (size_t)r * nb64, qa + (size_t)t * astride);
                    float got = yg[(size_t)t * ldy + r];
                    CHECK_MSG(fabsf(got - ref) <= 1e-4f * (fabsf(ref) + 1.0f),
                              "gemm8_nvfp4 ntok=%d t=%d r=%d got=%g ref=%g", ntok, t, r, got, ref);
                }
            }
            gemm16_nvfp4(nb32, wqs, wd, wqs + (size_t)nb32 * 128, wd + (size_t)nb32 * 8,
                         qa, astride, ntok, yg, ldy);
            for (int t = 0; t < ntok; t++) {
                for (int r = 0; r < 16; r++) {
                    float ref = dot_nvfp4_q8(nb64, w + (size_t)r * nb64, qa + (size_t)t * astride);
                    float got = yg[(size_t)t * ldy + r];
                    CHECK_MSG(fabsf(got - ref) <= 1e-4f * (fabsf(ref) + 1.0f),
                              "gemm16_nvfp4 ntok=%d t=%d r=%d got=%g ref=%g", ntok, t, r, got, ref);
                }
            }
        }
        free(yg); free(w); free(qa); free(wqs); free(wd);
    }

    /* GPU XMX gpu_mm_q_f16 NVFP4 parity test (when GPU is available) */
    xellm_gpu *g = xellm_gpu_available() ? xellm_gpu_new() : NULL;
    if (g) {
        enum { K = 256, R = 264, NB64 = K / 64, NB32 = K / 32 };
        int ig_w = 0, ig_d = 0, ig_a = 0, ig_y = 0;
        uint8_t  *rqs = xellm_gpu_alloc_host((size_t)((R + 7) / 8) * NB32 * 128, 64, &ig_w);
        uint16_t *rd  = xellm_gpu_alloc_host((size_t)((R + 7) / 8) * NB32 * 8 * sizeof(uint16_t), 64, &ig_d);
        uint16_t *ha  = xellm_gpu_alloc_host((size_t)33 * K * sizeof(uint16_t), 64, &ig_a);
        float    *y_gpu = xellm_gpu_alloc_host((size_t)33 * R * sizeof(float), 64, &ig_y);
        block_nvfp4 *w_raw = malloc((size_t)R * NB64 * sizeof *w_raw);
        float *w_ref = malloc((size_t)R * K * sizeof(float));
        CHECK(rqs && rd && ha && y_gpu && w_raw && w_ref);
        for (int r = 0; r < R; r++) {
            for (int b = 0; b < NB64; b++) {
                for (int s = 0; s < 4; s++) w_raw[r * NB64 + b].d[s] = (uint8_t)(0x24 + ((r * 3 + b * 5 + s) & 0x1F));
                for (int j = 0; j < 32; j++) w_raw[r * NB64 + b].qs[j] = (uint8_t)rnd64();
            }
            dequant_row_nvfp4(w_raw + (size_t)r * NB64, w_ref + (size_t)r * K, K);
        }
        for (int t = 0; t < 33; t++)
            for (int i = 0; i < K; i++) ha[t * K + i] = lf_f32_to_f16(frand() * 0.5f);
        repack_nvfp4(w_raw, NB64, R, rqs, rd);
        qmat qm = { .w = w_raw, .qs = rqs, .d = rd, .in = K, .out = R, .type = GT_NVFP4 };
        mm_task task = { .m = &qm, .y = y_gpu, .ld = R };
        const int nts[] = { 1, 8, 17, 33 };
        for (int ni = 0; ni < 4; ni++) {
            int nt = nts[ni];
            CHECK_MSG(xellm_gpu_mm_q_f16(g, &task, 1, ha, K, nt) == 0, "gpu_mm_q_f16 NVFP4 nt=%d", nt);
            for (int t = 0; t < nt; t++) {
                for (int r = 0; r < R; r++) {
                    double ref = 0;
                    for (int i = 0; i < K; i++) ref += (double)w_ref[r * K + i] * lf_f16_to_f32(ha[t * K + i]);
                    CHECK_MSG(fabsf(y_gpu[t * R + r] - (float)ref) <= 2e-2f * (fabsf((float)ref) + 1.0f),
                              "gpu_mm_q_f16 NVFP4 nt=%d t=%d r=%d gpu=%g ref=%g", nt, t, r, y_gpu[t * R + r], (float)ref);
                }
            }
        }
        xellm_gpu_free_host(rqs, ig_w); xellm_gpu_free_host(rd, ig_d);
        xellm_gpu_free_host(ha, ig_a);   xellm_gpu_free_host(y_gpu, ig_y);
        free(w_raw); free(w_ref);
        xellm_gpu_free(g);
    }
}

static void test_bf16_kernels(void) {
    enum { K = 128, NB = K / QK, R = 16, NT = 3 };
    uint16_t w[R * K];
    float w_f32[R * K], x_f32[NT * K];
    block_q8 x_q8[NT * NB];

    for (int r = 0; r < R; r++) {
        for (int i = 0; i < K; i++) {
            float v = ((i % 17) - 8) * 0.125f + (r - 7) * 0.0625f;
            if (i == 0) v = 1024.0f * ((r & 1) ? -1.0f : 1.0f); /* outlier that Q8_0 would crush */
            if (i == 1) v = 0.0009765625f; /* small value in same 32-element block */
            uint32_t u;
            memcpy(&u, &v, 4);
            w[r * K + i] = (uint16_t)(u >> 16);
            u = (uint32_t)w[r * K + i] << 16;
            memcpy(&w_f32[r * K + i], &u, 4);
        }
        float deq[K];
        quant_dequant_row(GT_BF16, w + r * K, deq, K);
        for (int i = 0; i < K; i++) CHECK(deq[i] == w_f32[r * K + i]);
    }

    for (int t = 0; t < NT; t++) {
        for (int i = 0; i < K; i++) x_f32[t * K + i] = ((i + t * 5) % 13 - 6) * 0.25f;
        quantize_q8(x_f32 + t * K, x_q8 + t * NB, K);
    }

    /* dot_bf16_f32 and dot4_bf16_f32 */
    float o4[4];
    dot4_bf16_f32(K, w, K, x_f32, o4);
    for (int r = 0; r < 4; r++) {
        float ref = 0.0f;
        for (int i = 0; i < K; i++) ref += w_f32[r * K + i] * x_f32[i];
        float d1 = dot_bf16_f32(K, w + r * K, x_f32);
        CHECK_MSG(fabsf(d1 - ref) < 1e-3f, "dot_bf16_f32 r=%d got=%g ref=%g", r, d1, ref);
        CHECK_MSG(fabsf(o4[r] - ref) < 1e-3f, "dot4_bf16_f32 r=%d got=%g ref=%g", r, o4[r], ref);
    }

    /* dot8_bf16 and dot16_bf16 */
    float o8[8], o16[16];
    dot8_bf16(NB, (const uint8_t *)w, NULL, x_q8, o8);
    dot16_bf16(NB, (const uint8_t *)w, NULL, (const uint8_t *)(w + 8 * K), NULL, x_q8, o16);
    for (int r = 0; r < R; r++) {
        float ref = 0.0f;
        for (int b = 0; b < NB; b++) {
            float bd = 0.0f;
            for (int j = 0; j < QK; j++) bd += w_f32[r * K + b * QK + j] * (float)x_q8[b].qs[j];
            ref += bd * x_q8[b].d;
        }
        if (r < 8) CHECK_MSG(fabsf(o8[r] - ref) < 1e-2f, "dot8_bf16 r=%d got=%g ref=%g", r, o8[r], ref);
        CHECK_MSG(fabsf(o16[r] - ref) < 1e-2f, "dot16_bf16 r=%d got=%g ref=%g", r, o16[r], ref);
    }

    /* gemm8_bf16 and gemm16_bf16 */
    float y8[NT * 8], y16[NT * 16];
    gemm8_bf16(NB, (const uint8_t *)w, NULL, x_q8, NB, NT, y8, 8, 0, 8);
    gemm16_bf16(NB, (const uint8_t *)w, NULL, (const uint8_t *)(w + 8 * K), NULL, x_q8, NB, NT, y16, 16);
    for (int t = 0; t < NT; t++) {
        for (int r = 0; r < R; r++) {
            float ref = 0.0f;
            for (int b = 0; b < NB; b++) {
                float bd = 0.0f;
                for (int j = 0; j < QK; j++) bd += w_f32[r * K + b * QK + j] * (float)x_q8[t * NB + b].qs[j];
                ref += bd * x_q8[t * NB + b].d;
            }
            if (r < 8) CHECK_MSG(fabsf(y8[t * 8 + r] - ref) < 1e-2f, "gemm8_bf16 t=%d r=%d", t, r);
            CHECK_MSG(fabsf(y16[t * 16 + r] - ref) < 1e-2f, "gemm16_bf16 t=%d r=%d", t, r);
        }
    }

    /* GPU XMX gpu_mm_q_f16 GT_BF16 parity test at M=1,8,16,64 and N=24,128,512 */
    xellm_gpu *g = xellm_gpu_available() ? xellm_gpu_new() : NULL;
    if (g) {
        const int K_gpu = 256;
        const int Ns[] = { 24, 128, 512 };
        const int Ms[] = { 1, 8, 16, 64 };
        for (int ni = 0; ni < 3; ni++) {
            const int N_gpu = Ns[ni];
            const int N_pad = (N_gpu + 7) & ~7;
            int ig_w = 0, ig_a = 0, ig_y = 0;
            uint16_t *w_qs  = xellm_gpu_alloc_host((size_t)N_pad * K_gpu * sizeof(uint16_t), 64, &ig_w);
            uint16_t *ha    = xellm_gpu_alloc_host((size_t)64 * K_gpu * sizeof(uint16_t), 64, &ig_a);
            float    *y_gpu = xellm_gpu_alloc_host((size_t)64 * N_gpu * sizeof(float), 64, &ig_y);
            float    *w_ref = malloc((size_t)N_gpu * K_gpu * sizeof(float));
            CHECK(w_qs && ha && y_gpu && w_ref);
            memset(w_qs, 0, (size_t)N_pad * K_gpu * sizeof(uint16_t));
            for (int r = 0; r < N_gpu; r++) {
                for (int i = 0; i < K_gpu; i++) {
                    float v = (((r * 13 + i * 7) % 31) - 15) * 0.0625f;
                    uint32_t u;
                    memcpy(&u, &v, 4);
                    w_qs[(size_t)r * K_gpu + i] = (uint16_t)(u >> 16);
                    u = (uint32_t)w_qs[(size_t)r * K_gpu + i] << 16;
                    memcpy(&w_ref[(size_t)r * K_gpu + i], &u, 4);
                }
            }
            for (int t = 0; t < 64; t++)
                for (int i = 0; i < K_gpu; i++)
                    ha[(size_t)t * K_gpu + i] = lf_f32_to_f16((((t * 11 + i * 3) % 23) - 11) * 0.125f);
            qmat qm = { .w = w_qs, .qs = (uint8_t *)w_qs, .d = NULL, .in = K_gpu, .out = N_gpu, .type = GT_BF16 };
            mm_task task = { .m = &qm, .y = y_gpu, .ld = N_gpu };
            for (int mi = 0; mi < 4; mi++) {
                int mt = Ms[mi];
                CHECK_MSG(xellm_gpu_mm_q_f16(g, &task, 1, ha, K_gpu, mt) == 0,
                          "gpu_mm_q_f16 BF16 N=%d M=%d", N_gpu, mt);
                for (int t = 0; t < mt; t++) {
                    for (int r = 0; r < N_gpu; r++) {
                        double ref = 0.0;
                        for (int i = 0; i < K_gpu; i++)
                            ref += (double)w_ref[(size_t)r * K_gpu + i] * lf_f16_to_f32(ha[(size_t)t * K_gpu + i]);
                        CHECK_MSG(fabsf(y_gpu[(size_t)t * N_gpu + r] - (float)ref) <= 2e-2f * (fabsf((float)ref) + 1.0f),
                                  "gpu_mm_q_f16 BF16 N=%d M=%d t=%d r=%d gpu=%g ref=%g",
                                  N_gpu, mt, t, r, y_gpu[(size_t)t * N_gpu + r], (float)ref);
                    }
                }
            }
            xellm_gpu_free_host(w_qs, ig_w);
            xellm_gpu_free_host(ha, ig_a);
            xellm_gpu_free_host(y_gpu, ig_y);
            free(w_ref);
        }
        xellm_gpu_free(g);
    }
}

static void test_iq4_xs_kernels(void) {
    CHECK(gguf_type_block(GT_IQ4_XS) == 256);
    CHECK(gguf_row_bytes(GT_IQ4_XS, 256) == 136);
    CHECK(gguf_row_bytes(GT_IQ4_XS, 512) == 272);
    CHECK(strcmp(gguf_type_name(GT_IQ4_XS), "IQ4_XS") == 0);

    enum { K = 512, NB = K / QK, NB_K = K / 256, R = 19, NT = 8 };
    block_iq4_xs w[R * NB_K];
    float w_ref[R * K], xf[K];
    block_q8 qa[NT * NB];
    for (int r = 0; r < R; r++) {
        for (int kb = 0; kb < NB_K; kb++) {
            w[r * NB_K + kb].d = lf_f32_to_f16(0.01f * (1.0f + (float)((r + kb) % 5)));
            w[r * NB_K + kb].scales_h = (uint16_t)rnd64();
            for (int i = 0; i < 4; i++) w[r * NB_K + kb].scales_l[i] = (uint8_t)rnd64();
            for (int j = 0; j < 128; j++) w[r * NB_K + kb].qs[j] = (uint8_t)rnd64();
        }
        dequant_row_iq4_xs(w + r * NB_K, w_ref + r * K, K);
        float dq2[K];
        quant_dequant_row(GT_IQ4_XS, w + r * NB_K, dq2, K);
        CHECK(memcmp(w_ref + r * K, dq2, sizeof dq2) == 0);
    }
    for (int i = 0; i < K; i++) xf[i] = frand();
    for (int t = 0; t < NT; t++) {
        float tmp[K];
        for (int i = 0; i < K; i++) tmp[i] = frand();
        quantize_q8(tmp, qa + t * NB, K);
    }

    /* f32 dots */
    float o4f[4];
    dot4_iq4_xs_f32(NB, w, NB, xf, o4f);
    for (int r = 0; r < 4; r++) {
        float d1 = dot_iq4_xs_f32(NB, w + r * NB_K, xf);
        double ex = 0, mag = 0;
        for (int i = 0; i < K; i++) {
            double term = (double)w_ref[r * K + i] * (double)xf[i];
            ex += term; mag += fabs(term);
        }
        CHECK_MSG(fabs((double)d1 - ex) <= 2e-6 * mag + 1e-8, "dot_iq4_xs_f32 r=%d", r);
        CHECK_MSG(fabs((double)o4f[r] - ex) <= 2e-6 * mag + 1e-8, "dot4_iq4_xs_f32 r=%d", r);
    }

    /* q8 dots: 1-row, 4-row, 2xN */
    float o4q[4];
    dot4_iq4_xs_q8(NB, w, NB, qa, o4q);
    for (int r = 0; r < 4; r++) {
        float d1 = dot_iq4_xs_q8(NB, w + r * NB_K, qa);
        double ex = 0, mag = 0;
        for (int b = 0; b < NB; b++) {
            double bd = 0;
            for (int j = 0; j < QK; j++) bd += (double)w_ref[r * K + b * QK + j] * (double)qa[b].qs[j];
            double term = bd * (double)qa[b].d;
            ex += term; mag += fabs(term);
        }
        CHECK_MSG(fabs((double)d1 - ex) <= 3e-6 * mag + 1e-8, "dot_iq4_xs_q8 r=%d", r);
        CHECK_MSG(fabs((double)o4q[r] - ex) <= 3e-6 * mag + 1e-8, "dot4_iq4_xs_q8 r=%d", r);
    }
    for (int ntok = 1; ntok <= 8; ntok++) {
        float out2[8][2];
        dot2xN_iq4_xs_q8(NB, w, NB, qa, NB, ntok, out2);
        for (int t = 0; t < ntok; t++) {
            for (int r = 0; r < 2; r++) {
                float r1 = dot_iq4_xs_q8(NB, w + r * NB_K, qa + t * NB);
                CHECK_MSG(fabsf(out2[t][r] - r1) <= 1e-5f * (fabsf(r1) + 1.0f),
                          "dot2xN_iq4_xs_q8 ntok=%d t=%d r=%d", ntok, t, r);
            }
        }
    }

    /* repack_iq4_xs + dot8/dot16/gemm8/gemm16 */
    int groups = (R + 7) / 8;
    uint8_t  *wqs = calloc((size_t)groups * NB * 128, 1);
    uint16_t *wd  = calloc((size_t)groups * NB * 8, sizeof(uint16_t));
    CHECK(wqs && wd);
    repack_iq4_xs(w, NB, R, wqs, wd);

    float o8[8], o16[16];
    dot8_iq4_nl(NB, wqs, wd, qa, o8);
    dot16_iq4_nl(NB, wqs, wd, wqs + (size_t)NB * 128, wd + (size_t)NB * 8, qa, o16);
    for (int r = 0; r < 16; r++) {
        float ref = dot_iq4_xs_q8(NB, w + r * NB_K, qa);
        if (r < 8) CHECK_MSG(fabsf(o8[r] - ref) <= 2e-3f * (fabsf(ref) + 1.0f), "dot8_iq4_nl r=%d", r);
        CHECK_MSG(fabsf(o16[r] - ref) <= 2e-3f * (fabsf(ref) + 1.0f), "dot16_iq4_nl r=%d", r);
    }

    const int nts[] = { 1, 2, 3, 6, 8 };
    float yg[8 * 24];
    for (unsigned ti = 0; ti < sizeof nts / sizeof *nts; ti++) {
        int ntok = nts[ti];
        for (int g = 0; g < groups; g++) {
            int take = R - g * 8;
            if (take > 8) take = 8;
            gemm8_iq4_nl(NB, wqs + (size_t)g * NB * 128, wd + (size_t)g * NB * 8,
                         qa, NB, ntok, yg + g * 8, 24, 0, take);
        }
        for (int t = 0; t < ntok; t++) {
            for (int g = 0; g < groups; g++) {
                float d8[8];
                dot8_iq4_nl(NB, wqs + (size_t)g * NB * 128, wd + (size_t)g * NB * 8, qa + t * NB, d8);
                int take = R - g * 8; if (take > 8) take = 8;
                for (int r = 0; r < take; r++)
                    CHECK_MSG(fabsf(yg[t * 24 + g * 8 + r] - d8[r]) <= 1e-5f * (fabsf(d8[r]) + 1.0f),
                              "gemm8_iq4_nl vs dot8 ntok=%d t=%d r=%d", ntok, t, g * 8 + r);
            }
        }
        gemm16_iq4_nl(NB, wqs, wd, wqs + (size_t)NB * 128, wd + (size_t)NB * 8, qa, NB, ntok, yg, 24);
        for (int t = 0; t < ntok; t++) {
            float d16[16];
            dot16_iq4_nl(NB, wqs, wd, wqs + (size_t)NB * 128, wd + (size_t)NB * 8, qa + t * NB, d16);
            for (int r = 0; r < 16; r++)
                CHECK_MSG(fabsf(yg[t * 24 + r] - d16[r]) <= 1e-5f * (fabsf(d16[r]) + 1.0f),
                          "gemm16_iq4_nl vs dot16 ntok=%d t=%d r=%d", ntok, t, r);
        }
    }
    free(wqs); free(wd);

    /* GPU XMX parity for GT_IQ4_XS (slm8, slm16, slm64) */
    xellm_gpu *g = xellm_gpu_available() ? xellm_gpu_new() : NULL;
    if (g) {
        enum { GR = 264, GNB = K / QK, GNB_K = K / 256 };
        int ig_w = 0, ig_d = 0, ig_a = 0, ig_y = 0;
        uint8_t  *rqs = xellm_gpu_alloc_host((size_t)((GR + 7) / 8) * GNB * 128, 64, &ig_w);
        uint16_t *rd  = xellm_gpu_alloc_host((size_t)((GR + 7) / 8) * GNB * 8 * sizeof(uint16_t), 64, &ig_d);
        uint16_t *ha  = xellm_gpu_alloc_host((size_t)53 * K * sizeof(uint16_t), 64, &ig_a);
        float    *y_gpu = xellm_gpu_alloc_host((size_t)53 * GR * sizeof(float), 64, &ig_y);
        block_iq4_xs *gw = malloc((size_t)GR * GNB_K * sizeof *gw);
        float *gref = malloc((size_t)GR * K * sizeof(float));
        CHECK(rqs && rd && ha && y_gpu && gw && gref);
        for (int r = 0; r < GR; r++) {
            for (int kb = 0; kb < GNB_K; kb++) {
                gw[r * GNB_K + kb].d = lf_f32_to_f16(0.01f * (1.0f + (float)((r + kb) % 4)));
                gw[r * GNB_K + kb].scales_h = (uint16_t)rnd64();
                for (int i = 0; i < 4; i++) gw[r * GNB_K + kb].scales_l[i] = (uint8_t)rnd64();
                for (int j = 0; j < 128; j++) gw[r * GNB_K + kb].qs[j] = (uint8_t)rnd64();
            }
            dequant_row_iq4_xs(gw + (size_t)r * GNB_K, gref + (size_t)r * K, K);
        }
        for (int t = 0; t < 53; t++)
            for (int i = 0; i < K; i++) ha[t * K + i] = lf_f32_to_f16(frand() * 0.5f);
        repack_iq4_xs(gw, GNB, GR, rqs, rd);
        qmat qm = { .w = gw, .qs = rqs, .d = rd, .in = K, .out = GR, .type = GT_IQ4_XS };
        mm_task task = { .m = &qm, .y = y_gpu, .ld = GR };
        const int gnts[] = { 1, 8, 16, 33 };
        for (int ni = 0; ni < 4; ni++) {
            int nt = gnts[ni];
            CHECK_MSG(xellm_gpu_mm_q_f16(g, &task, 1, ha, K, nt) == 0, "gpu_mm_q_f16 IQ4_XS nt=%d", nt);
            for (int t = 0; t < nt; t++) {
                for (int r = 0; r < GR; r++) {
                    double ref = 0, mag = 0;
                    for (int i = 0; i < K; i++) {
                        double term = (double)gref[r * K + i] * lf_f16_to_f32(ha[t * K + i]);
                        ref += term; mag += fabs(term);
                    }
                    CHECK_MSG(fabsf(y_gpu[t * GR + r] - (float)ref) <= 2e-3f * ((float)mag + 1.0f),
                              "gpu_mm_q_f16 IQ4_XS nt=%d t=%d r=%d gpu=%g ref=%g", nt, t, r, y_gpu[t * GR + r], (float)ref);
                }
            }
        }
        {
            int ig_t = 0, ig_nt = 0;
            int32_t *tiles = xellm_gpu_alloc_host(4 * 4 * sizeof(int32_t), 64, &ig_t);
            int32_t *ntiles = xellm_gpu_alloc_host(64, 64, &ig_nt);
            CHECK(tiles && ntiles);
            const int g_tms[2] = { 8, 16 };
            const int g_nts[2] = { 5, 13 };
            for (int mi = 0; mi < 2; mi++) {
                int tm = g_tms[mi], nt = g_nts[mi];
                tiles[0] = 0; tiles[1] = 0; tiles[2] = nt; tiles[3] = 0;
                ntiles[0] = 1;
                memset(y_gpu, 0, (size_t)nt * GR * sizeof(float));
                CHECK_MSG(xellm_gpu_mm_q_f16_grouped(g, GT_IQ4_XS, rqs, rd, 0, 0, y_gpu, ha,
                                                   tiles, ntiles, 1, GR, GR, K, tm) == 0,
                          "gpu_mm_q_f16_grouped IQ4_XS tm=%d", tm);
                xellm_gpu_sync(g);
                for (int t = 0; t < nt; t++) {
                    for (int r = 0; r < GR; r++) {
                        double ref = 0, mag = 0;
                        for (int i = 0; i < K; i++) {
                            double term = (double)gref[r * K + i] * lf_f16_to_f32(ha[t * K + i]);
                            ref += term; mag += fabs(term);
                        }
                        CHECK_MSG(fabsf(y_gpu[t * GR + r] - (float)ref) <= 2e-3f * ((float)mag + 1.0f),
                                  "gpu_mm_q_f16_grouped IQ4_XS tm=%d t=%d r=%d gpu=%g ref=%g",
                                  tm, t, r, y_gpu[t * GR + r], (float)ref);
                    }
                }
            }
            xellm_gpu_free_host(tiles, ig_t); xellm_gpu_free_host(ntiles, ig_nt);
        }
        {
            int ig_t = 0, ig_nt = 0, ig_h = 0, ig_hs = 0;
            int32_t *tiles = xellm_gpu_alloc_host(4 * 4 * sizeof(int32_t), 64, &ig_t);
            int32_t *ntiles = xellm_gpu_alloc_host(64, 64, &ig_nt);
            uint16_t *h_gpu = xellm_gpu_alloc_host((size_t)53 * GR * sizeof(uint16_t), 64, &ig_h);
            uint16_t *ha_s  = xellm_gpu_alloc_host((size_t)53 * K * sizeof(uint16_t), 64, &ig_hs);
            CHECK(tiles && ntiles && h_gpu && ha_s);
            for (int t = 0; t < 53; t++)
                for (int i = 0; i < K; i++) ha_s[t * K + i] = lf_f32_to_f16(lf_f16_to_f32(ha[t * K + i]) * 0.05f);
            const int g_tms[4] = { 8, 16, 32, 64 };
            const int g_nts[4] = { 5, 13, 27, 53 };
            for (int mi = 0; mi < 4; mi++) {
                int tm = g_tms[mi], nt = g_nts[mi];
                tiles[0] = 0; tiles[1] = 0; tiles[2] = nt; tiles[3] = 0;
                ntiles[0] = 1;
                memset(h_gpu, 0, (size_t)nt * GR * sizeof(uint16_t));
                CHECK_MSG(xellm_gpu_mm_iq4_nl_f16_grouped_gu_silu(g, rqs, rd, rqs, rd, 0, 0,
                                                                h_gpu, ha_s, tiles, ntiles, 1, GR, GR, K, tm) == 0,
                          "gpu_mm_iq4_nl_f16_grouped_gu_silu tm=%d", tm);
                xellm_gpu_sync(g);
                for (int t = 0; t < nt; t++) {
                    for (int r = 0; r < GR; r++) {
                        double ref = 0, mag = 0;
                        for (int i = 0; i < K; i++) {
                            double term = (double)gref[r * K + i] * lf_f16_to_f32(ha_s[t * K + i]);
                            ref += term; mag += fabs(term);
                        }
                        float rv = (float)ref;
                        float expected = (rv / (1.0f + expf(-rv))) * rv;
                        float got = lf_f16_to_f32(h_gpu[t * GR + r]);
                        CHECK_MSG(fabsf(got - expected) <= 5e-3f * (fabsf(expected) + (float)mag * 0.2f + 1.0f),
                                  "gpu_mm_iq4_nl_f16_grouped_gu_silu tm=%d t=%d r=%d gpu=%g ref=%g",
                                  tm, t, r, got, expected);
                    }
                }
            }
            xellm_gpu_free_host(tiles, ig_t); xellm_gpu_free_host(ntiles, ig_nt);
            xellm_gpu_free_host(h_gpu, ig_h);  xellm_gpu_free_host(ha_s, ig_hs);
        }
        xellm_gpu_free_host(rqs, ig_w); xellm_gpu_free_host(rd, ig_d);
        xellm_gpu_free_host(ha, ig_a);   xellm_gpu_free_host(y_gpu, ig_y);
        free(gw); free(gref);
        xellm_gpu_free(g);
    }
}

static void test_q4_K_kernels(void) {
    CHECK(gguf_type_block(GT_Q4_K) == 256);
    CHECK(gguf_row_bytes(GT_Q4_K, 256) == 144);
    CHECK(gguf_row_bytes(GT_Q4_K, 512) == 288);
    CHECK(strcmp(gguf_type_name(GT_Q4_K), "Q4_K") == 0);

    enum { K = 512, NB = K / QK, NB_K = K / 256, R = 19, NT = 8 };
    block_q4_K w[R * NB_K];
    float w_ref[R * K], xf[K];
    block_q8 qa[NT * NB];
    for (int r = 0; r < R; r++) {
        for (int kb = 0; kb < NB_K; kb++) {
            w[r * NB_K + kb].d = lf_f32_to_f16(0.01f * (1.0f + (float)((r + kb) % 5)));
            w[r * NB_K + kb].dmin = lf_f32_to_f16(0.008f * (1.0f + (float)((r * 2 + kb) % 4)));
            for (int i = 0; i < 12; i++) w[r * NB_K + kb].scales[i] = (uint8_t)rnd64();
            for (int j = 0; j < 128; j++) w[r * NB_K + kb].qs[j] = (uint8_t)rnd64();
        }
        dequant_row_q4_K(w + r * NB_K, w_ref + r * K, K);
        float dq2[K];
        quant_dequant_row(GT_Q4_K, w + r * NB_K, dq2, K);
        CHECK(memcmp(w_ref + r * K, dq2, sizeof dq2) == 0);
    }
    for (int i = 0; i < K; i++) xf[i] = frand();
    for (int t = 0; t < NT; t++) {
        float tmp[K];
        for (int i = 0; i < K; i++) tmp[i] = frand();
        quantize_q8(tmp, qa + t * NB, K);
    }

    /* f32 dots */
    float o4f[4];
    dot4_q4_K_f32(NB, w, NB, xf, o4f);
    for (int r = 0; r < 4; r++) {
        float d1 = dot_q4_K_f32(NB, w + r * NB_K, xf);
        double ex = 0, mag = 0;
        for (int i = 0; i < K; i++) {
            double term = (double)w_ref[r * K + i] * (double)xf[i];
            ex += term; mag += fabs(term);
        }
        CHECK_MSG(fabs((double)d1 - ex) <= 2e-6 * mag + 1e-8, "dot_q4_K_f32 r=%d", r);
        CHECK_MSG(fabs((double)o4f[r] - ex) <= 2e-6 * mag + 1e-8, "dot4_q4_K_f32 r=%d", r);
    }

    /* q8 dots: 1-row, 4-row, 2xN */
    float o4q[4];
    dot4_q4_K_q8(NB, w, NB, qa, o4q);
    for (int r = 0; r < 4; r++) {
        float d1 = dot_q4_K_q8(NB, w + r * NB_K, qa);
        double ex = 0, mag = 0;
        for (int b = 0; b < NB; b++) {
            double bd = 0;
            for (int j = 0; j < QK; j++) bd += (double)w_ref[r * K + b * QK + j] * (double)qa[b].qs[j];
            double term = bd * (double)qa[b].d;
            ex += term; mag += fabs(term);
        }
        CHECK_MSG(fabs((double)d1 - ex) <= 3e-6 * mag + 1e-8, "dot_q4_K_q8 r=%d", r);
        CHECK_MSG(fabs((double)o4q[r] - ex) <= 3e-6 * mag + 1e-8, "dot4_q4_K_q8 r=%d", r);
    }
    for (int ntok = 1; ntok <= 8; ntok++) {
        float out2[8][2];
        dot2xN_q4_K_q8(NB, w, NB, qa, NB, ntok, out2);
        for (int t = 0; t < ntok; t++) {
            for (int r = 0; r < 2; r++) {
                float r1 = dot_q4_K_q8(NB, w + r * NB_K, qa + t * NB);
                CHECK_MSG(fabsf(out2[t][r] - r1) <= 1e-5f * (fabsf(r1) + 1.0f),
                          "dot2xN_q4_K_q8 ntok=%d t=%d r=%d", ntok, t, r);
            }
        }
    }

    /* repack_q4_K (into Q4_1 layout) + dot8_q4_1/dot16_q4_1/gemm8_q4_1/gemm16_q4_1 */
    int groups = (R + 7) / 8;
    uint8_t  *wqs = calloc((size_t)groups * NB * 128, 1);
    uint16_t *wd  = calloc((size_t)groups * NB * 16, sizeof(uint16_t));
    CHECK(wqs && wd);
    repack_q4_K(w, NB, R, wqs, wd);

    float o8[8], o16[16];
    dot8_q4_1(NB, wqs, wd, qa, o8);
    dot16_q4_1(NB, wqs, wd, wqs + (size_t)NB * 128, wd + (size_t)NB * 16, qa, o16);
    for (int r = 0; r < 16; r++) {
        float ref = dot_q4_K_q8(NB, w + r * NB_K, qa);
        double mag = 0;
        for (int b = 0; b < NB; b++)
            for (int j = 0; j < QK; j++)
                mag += fabs((double)w_ref[r * K + b * QK + j] * (double)qa[b].qs[j] * (double)qa[b].d);
        if (r < 8) CHECK_MSG(fabsf(o8[r] - ref) <= 2e-3f * ((float)mag + 1.0f), "dot8_q4_1(q4_K) r=%d", r);
        CHECK_MSG(fabsf(o16[r] - ref) <= 2e-3f * ((float)mag + 1.0f), "dot16_q4_1(q4_K) r=%d", r);
    }

    const int nts[] = { 1, 2, 3, 6, 8 };
    float yg[8 * 24];
    for (unsigned ti = 0; ti < sizeof nts / sizeof *nts; ti++) {
        int ntok = nts[ti];
        for (int g = 0; g < groups; g++) {
            int take = R - g * 8;
            if (take > 8) take = 8;
            gemm8_q4_1(NB, wqs + (size_t)g * NB * 128, wd + (size_t)g * NB * 16,
                       qa, NB, ntok, yg + g * 8, 24, 0, take);
        }
        for (int t = 0; t < ntok; t++) {
            for (int g = 0; g < groups; g++) {
                float d8[8];
                dot8_q4_1(NB, wqs + (size_t)g * NB * 128, wd + (size_t)g * NB * 16, qa + t * NB, d8);
                int take = R - g * 8; if (take > 8) take = 8;
                for (int r = 0; r < take; r++)
                    CHECK_MSG(fabsf(yg[t * 24 + g * 8 + r] - d8[r]) <= 1e-5f * (fabsf(d8[r]) + 1.0f),
                              "gemm8_q4_1(q4_K) vs dot8 ntok=%d t=%d r=%d", ntok, t, g * 8 + r);
            }
        }
        gemm16_q4_1(NB, wqs, wd, wqs + (size_t)NB * 128, wd + (size_t)NB * 16, qa, NB, ntok, yg, 24);
        for (int t = 0; t < ntok; t++) {
            float d16[16];
            dot16_q4_1(NB, wqs, wd, wqs + (size_t)NB * 128, wd + (size_t)NB * 16, qa + t * NB, d16);
            for (int r = 0; r < 16; r++)
                CHECK_MSG(fabsf(yg[t * 24 + r] - d16[r]) <= 1e-5f * (fabsf(d16[r]) + 1.0f),
                          "gemm16_q4_1(q4_K) vs dot16 ntok=%d t=%d r=%d", ntok, t, r);
        }
    }
    free(wqs); free(wd);

    /* GPU XMX parity for GT_Q4_K (slm8, slm16, slm64) */
    xellm_gpu *g = xellm_gpu_available() ? xellm_gpu_new() : NULL;
    if (g) {
        enum { GR = 264, GNB = K / QK, GNB_K = K / 256 };
        int ig_w = 0, ig_d = 0, ig_a = 0, ig_y = 0;
        uint8_t  *rqs = xellm_gpu_alloc_host((size_t)((GR + 7) / 8) * GNB * 128, 64, &ig_w);
        uint16_t *rd  = xellm_gpu_alloc_host((size_t)((GR + 7) / 8) * GNB * 16 * sizeof(uint16_t), 64, &ig_d);
        uint16_t *ha  = xellm_gpu_alloc_host((size_t)53 * K * sizeof(uint16_t), 64, &ig_a);
        float    *y_gpu = xellm_gpu_alloc_host((size_t)53 * GR * sizeof(float), 64, &ig_y);
        block_q4_K *gw = malloc((size_t)GR * GNB_K * sizeof *gw);
        float *gref = malloc((size_t)GR * K * sizeof(float));
        CHECK(rqs && rd && ha && y_gpu && gw && gref);
        for (int r = 0; r < GR; r++) {
            for (int kb = 0; kb < GNB_K; kb++) {
                gw[r * GNB_K + kb].d = lf_f32_to_f16(0.01f * (1.0f + (float)((r + kb) % 4)));
                gw[r * GNB_K + kb].dmin = lf_f32_to_f16(0.008f * (1.0f + (float)((r * 2 + kb) % 3)));
                for (int i = 0; i < 12; i++) gw[r * GNB_K + kb].scales[i] = (uint8_t)rnd64();
                for (int j = 0; j < 128; j++) gw[r * GNB_K + kb].qs[j] = (uint8_t)rnd64();
            }
            dequant_row_q4_K(gw + (size_t)r * GNB_K, gref + (size_t)r * K, K);
        }
        for (int t = 0; t < 53; t++)
            for (int i = 0; i < K; i++) ha[t * K + i] = lf_f32_to_f16(frand() * 0.5f);
        repack_q4_K(gw, GNB, GR, rqs, rd);
        qmat qm = { .w = gw, .qs = rqs, .d = rd, .in = K, .out = GR, .type = GT_Q4_K };
        mm_task task = { .m = &qm, .y = y_gpu, .ld = GR };
        const int gnts[] = { 1, 8, 16, 33 };
        for (int ni = 0; ni < 4; ni++) {
            int nt = gnts[ni];
            CHECK_MSG(xellm_gpu_mm_q_f16(g, &task, 1, ha, K, nt) == 0, "gpu_mm_q_f16 Q4_K nt=%d", nt);
            for (int t = 0; t < nt; t++) {
                for (int r = 0; r < GR; r++) {
                    double ref = 0, mag = 0;
                    for (int i = 0; i < K; i++) {
                        double term = (double)gref[r * K + i] * lf_f16_to_f32(ha[t * K + i]);
                        ref += term; mag += fabs(term);
                    }
                    CHECK_MSG(fabsf(y_gpu[t * GR + r] - (float)ref) <= 2e-3f * ((float)mag + 1.0f),
                              "gpu_mm_q_f16 Q4_K nt=%d t=%d r=%d gpu=%g ref=%g", nt, t, r, y_gpu[t * GR + r], (float)ref);
                }
            }
        }
        {
            int ig_t = 0, ig_nt = 0;
            int32_t *tiles = xellm_gpu_alloc_host(4 * 4 * sizeof(int32_t), 64, &ig_t);
            int32_t *ntiles = xellm_gpu_alloc_host(64, 64, &ig_nt);
            CHECK(tiles && ntiles);
            const int g_tms[4] = { 8, 16, 32, 64 };
            const int g_nts[4] = { 5, 13, 27, 53 };
            for (int mi = 0; mi < 4; mi++) {
                int tm = g_tms[mi], nt = g_nts[mi];
                tiles[0] = 0; tiles[1] = 0; tiles[2] = nt; tiles[3] = 0;
                ntiles[0] = 1;
                memset(y_gpu, 0, (size_t)nt * GR * sizeof(float));
                CHECK_MSG(xellm_gpu_mm_q_f16_grouped(g, GT_Q4_K, rqs, rd, 0, 0, y_gpu, ha,
                                                   tiles, ntiles, 1, GR, GR, K, tm) == 0,
                          "gpu_mm_q_f16_grouped Q4_K tm=%d", tm);
                xellm_gpu_sync(g);
                for (int t = 0; t < nt; t++) {
                    for (int r = 0; r < GR; r++) {
                        double ref = 0, mag = 0;
                        for (int i = 0; i < K; i++) {
                            double term = (double)gref[r * K + i] * lf_f16_to_f32(ha[t * K + i]);
                            ref += term; mag += fabs(term);
                        }
                        CHECK_MSG(fabsf(y_gpu[t * GR + r] - (float)ref) <= 2e-3f * ((float)mag + 1.0f),
                                  "gpu_mm_q_f16_grouped Q4_K tm=%d t=%d r=%d gpu=%g ref=%g",
                                  tm, t, r, y_gpu[t * GR + r], (float)ref);
                    }
                }
            }
            xellm_gpu_free_host(tiles, ig_t); xellm_gpu_free_host(ntiles, ig_nt);
        }
        xellm_gpu_free_host(rqs, ig_w); xellm_gpu_free_host(rd, ig_d);
        xellm_gpu_free_host(ha, ig_a);   xellm_gpu_free_host(y_gpu, ig_y);
        free(gw); free(gref);
        xellm_gpu_free(g);
    }
}

static void test_kv_tq4(void) {
    const int dims[4] = { 64, 128, 256, 512 };
    for (int di = 0; di < 4; di++) {
        int D = dims[di];
        float x[512], x_rec[512], q[512], q_had[512];
        uint8_t k0_buf[258], k1_buf[258], v_buf[258];
        for (int i = 0; i < D; i++) {
            x[i] = frand() * 1.5f;
            q[i] = frand() * 1.5f;
        }
        /* 1. FWHT orthogonality */
        float w[512];
        memcpy(w, x, (size_t)D * sizeof(float));
        xellm_tq4_fwht(w, D);
        xellm_tq4_fwht(w, D);
        for (int i = 0; i < D; i++)
            CHECK_MSG(fabsf(w[i] - x[i]) < 1e-4f, "fwht involutory D=%d i=%d", D, i);

        /* 2. Pack / unpack round-trip cosine >= 0.985 */
        xellm_tq4_pack_head(x, k0_buf, 3, 2, D);
        xellm_tq4_unpack_head(k0_buf, x_rec, 3, 2, D);
        double dot = 0, nx = 0, nr = 0;
        for (int i = 0; i < D; i++) {
            dot += (double)x[i] * x_rec[i];
            nx += (double)x[i] * x[i];
            nr += (double)x_rec[i] * x_rec[i];
        }
        double cos_sim = dot / sqrt(nx * nr);
        CHECK_MSG(cos_sim >= 0.985, "tq4 roundtrip D=%d cos=%.4f", D, cos_sim);

        /* 3. Hadamard-domain Q*K dot product parity (4q and 1q) */
        float x1[512], x1_rec[512];
        for (int i = 0; i < D; i++) x1[i] = frand() * 1.5f;
        xellm_tq4_pack_head(x1, k1_buf, 3, 2, D);
        xellm_tq4_unpack_head(k1_buf, x1_rec, 3, 2, D);

        memcpy(q_had, q, (size_t)D * sizeof(float));
        xellm_tq4_transform_q(q_had, 3, 2, D);
        float out0[4], out1[4], out_single[4];
        float scale = 1.0f / sqrtf((float)D);
        xellm_tq4_dot_k_4q(q_had, q_had, q_had, q_had, 4, k0_buf, k1_buf, D, scale, out0, out1);
        xellm_tq4_dot_k_1q(q_had, q_had, q_had, q_had, 4, k0_buf, D, scale, out_single);
        double ref0 = 0, ref1 = 0;
        for (int i = 0; i < D; i++) {
            ref0 += (double)q[i] * x_rec[i];
            ref1 += (double)q[i] * x1_rec[i];
        }
        ref0 *= scale; ref1 *= scale;
        for (int r = 0; r < 4; r++) {
            CHECK_MSG(fabs((double)out0[r] - ref0) < 2e-2, "tq4 dot4q_0 D=%d got=%g ref=%g", D, out0[r], ref0);
            CHECK_MSG(fabs((double)out1[r] - ref1) < 2e-2, "tq4 dot4q_1 D=%d got=%g ref=%g", D, out1[r], ref1);
            CHECK_MSG(fabs((double)out_single[r] - ref0) < 2e-2, "tq4 dot1q D=%d got=%g ref=%g", D, out_single[r], ref0);
        }

        /* 4. Hadamard-domain V accumulation + untransform parity */
        float acc[512] = {0}, v_rec[512];
        xellm_tq4_pack_head(x, v_buf, 3, 2, D);
        xellm_tq4_unpack_head(v_buf, v_rec, 3, 2, D);
        xellm_tq4_accum_v(v_buf, 0.75f, acc, D);
        xellm_tq4_untransform_o(acc, 3, 2, D);
        for (int i = 0; i < D; i++)
            CHECK_MSG(fabsf(acc[i] - 0.75f * v_rec[i]) < 1e-2f, "tq4 accum_v D=%d i=%d", D, i);
    }
    printf("  kv_tq4: D=64/128/256/512 roundtrip & Hadamard dot/accum OK\n");
}

static void test_gpu_gemv_kernels(void) {
#if defined(XELLM_HAVE_GPU)
    if (!xellm_gpu_available()) return;
    xellm_gpu *g = xellm_gpu_new();
    CHECK(g);
    const int E = 256, FF = 64, K_EXP = 4;
    const int nb_e = E / QK, nb_ff = FF / QK;
    const int ng_e = (E + 7) / 8, ng_ff = (FF + 7) / 8;
    int ig_a = 0, ig_h = 0, ig_y = 0, ig_w = 0, ig_wg = 0, ig_dg = 0, ig_wu = 0, ig_du = 0, ig_wd = 0, ig_dd = 0;

    uint16_t *x_f16 = xellm_gpu_alloc_host((size_t)E * sizeof(uint16_t), 64, &ig_a);
    uint16_t *h_f16 = xellm_gpu_alloc_host((size_t)K_EXP * FF * sizeof(uint16_t), 64, &ig_h);
    float *y_gpu = xellm_gpu_alloc_host((size_t)E * sizeof(float), 64, &ig_y);
    float *weights = xellm_gpu_alloc_host((size_t)K_EXP * sizeof(float), 64, &ig_w);
    CHECK(x_f16 && h_f16 && y_gpu && weights);
    for (int i = 0; i < E; i++) x_f16[i] = lf_f32_to_f16(0.25f * sinf(0.11f * (float)i));
    for (int k = 0; k < K_EXP; k++) weights[k] = 0.15f + 0.1f * (float)k;

    /* 1. IQ4_XS (repacked iq4_nl) single + grouped gu_silu + grouped down_acc */
    {
        const size_t gu_qs_b = (size_t)ng_ff * nb_e * 128u, gu_d_b = (size_t)ng_ff * nb_e * 8u * sizeof(uint16_t);
        const size_t dn_qs_b = (size_t)ng_e * nb_ff * 128u, dn_d_b = (size_t)ng_e * nb_ff * 8u * sizeof(uint16_t);
        uint8_t *g_qs = xellm_gpu_alloc_host(K_EXP * gu_qs_b, 64, &ig_wg);
        uint16_t *g_d = xellm_gpu_alloc_host(K_EXP * gu_d_b, 64, &ig_dg);
        uint8_t *u_qs = xellm_gpu_alloc_host(K_EXP * gu_qs_b, 64, &ig_wu);
        uint16_t *u_d = xellm_gpu_alloc_host(K_EXP * gu_d_b, 64, &ig_du);
        uint8_t *d_qs = xellm_gpu_alloc_host(K_EXP * dn_qs_b, 64, &ig_wd);
        uint16_t *d_d = xellm_gpu_alloc_host(K_EXP * dn_d_b, 64, &ig_dd);
        block_iq4_xs *gw = malloc((size_t)K_EXP * FF * (nb_e / 8) * sizeof(block_iq4_xs));
        block_iq4_xs *uw = malloc((size_t)K_EXP * FF * (nb_e / 8) * sizeof(block_iq4_xs));
        block_iq4_xs *dw = malloc((size_t)K_EXP * E * (nb_ff / 8) * sizeof(block_iq4_xs));
        float *gref = malloc((size_t)K_EXP * FF * E * sizeof(float));
        float *uref = malloc((size_t)K_EXP * FF * E * sizeof(float));
        float *dref = malloc((size_t)K_EXP * E * FF * sizeof(float));
        CHECK(g_qs && g_d && u_qs && u_d && d_qs && d_d && gw && uw && dw && gref && uref && dref);
        for (int k = 0; k < K_EXP; k++) {
            fill_iq4_xs(gw + (size_t)k * FF * (nb_e / 8), FF, E, 100u + (unsigned)k * 17u);
            fill_iq4_xs(uw + (size_t)k * FF * (nb_e / 8), FF, E, 200u + (unsigned)k * 19u);
            fill_iq4_xs(dw + (size_t)k * E * (nb_ff / 8), E, FF, 300u + (unsigned)k * 23u);
            dequant_mat_iq4_xs(gw + (size_t)k * FF * (nb_e / 8), FF, E, gref + (size_t)k * FF * E);
            dequant_mat_iq4_xs(uw + (size_t)k * FF * (nb_e / 8), FF, E, uref + (size_t)k * FF * E);
            dequant_mat_iq4_xs(dw + (size_t)k * E * (nb_ff / 8), E, FF, dref + (size_t)k * E * FF);
            repack_iq4_xs(gw + (size_t)k * FF * (nb_e / 8), nb_e, FF, g_qs + (size_t)k * gu_qs_b, (uint16_t *)((uint8_t *)g_d + (size_t)k * gu_d_b));
            repack_iq4_xs(uw + (size_t)k * FF * (nb_e / 8), nb_e, FF, u_qs + (size_t)k * gu_qs_b, (uint16_t *)((uint8_t *)u_d + (size_t)k * gu_d_b));
            repack_iq4_xs(dw + (size_t)k * E * (nb_ff / 8), nb_ff, E, d_qs + (size_t)k * dn_qs_b, (uint16_t *)((uint8_t *)d_d + (size_t)k * dn_d_b));
        }

        CHECK(xellm_gpu_gemv_q_f16_async(g, GT_IQ4_XS, g_qs, g_d, y_gpu, x_f16, FF, E) == 0);
        xellm_gpu_sync(g);
        for (int r = 0; r < FF; r++) {
            double ref = 0.0, mag = 0.0;
            for (int i = 0; i < E; i++) {
                double t = (double)gref[r * E + i] * lf_f16_to_f32(x_f16[i]);
                ref += t; mag += fabs(t);
            }
            CHECK_MSG(fabsf(y_gpu[r] - (float)ref) <= 2e-3f * ((float)mag + 1.0f),
                      "gemv_iq4_nl_f16 r=%d gpu=%g ref=%g", r, y_gpu[r], (float)ref);
        }

        CHECK(xellm_gpu_gemv_grouped_gu_silu_async(g, GT_IQ4_XS, g_qs, g_d, u_qs, u_d,
                                                 gu_qs_b, gu_d_b / sizeof(uint16_t), h_f16, x_f16, FF, FF, E, K_EXP) == 0);
        xellm_gpu_sync(g);
        for (int k = 0; k < K_EXP; k++) {
            for (int r = 0; r < FF; r++) {
                double gv = 0.0, uv = 0.0;
                for (int i = 0; i < E; i++) {
                    double xv = lf_f16_to_f32(x_f16[i]);
                    gv += (double)gref[((size_t)k * FF + r) * E + i] * xv;
                    uv += (double)uref[((size_t)k * FF + r) * E + i] * xv;
                }
                float ref = (float)((gv / (1.0 + exp(-gv))) * uv);
                float got = lf_f16_to_f32(h_f16[(size_t)k * FF + r]);
                CHECK_MSG(fabsf(got - ref) <= 5e-3f * (fabsf(ref) + 1.0f),
                          "gemv_iq4_nl_grouped_gu_silu k=%d r=%d gpu=%g ref=%g", k, r, got, ref);
            }
        }

        CHECK(xellm_gpu_gemv_grouped_down_acc_async(g, GT_IQ4_XS, d_qs, d_d,
                                                  dn_qs_b, dn_d_b / sizeof(uint16_t), y_gpu, h_f16, weights, E, FF, FF, K_EXP) == 0);
        xellm_gpu_sync(g);
        for (int r = 0; r < E; r++) {
            double ref = 0.0, mag = 0.0;
            for (int k = 0; k < K_EXP; k++) {
                double ev = 0.0;
                for (int i = 0; i < FF; i++) {
                    double t = (double)dref[((size_t)k * E + r) * FF + i] * lf_f16_to_f32(h_f16[(size_t)k * FF + i]);
                    ev += t; mag += fabs(weights[k] * t);
                }
                ref += (double)weights[k] * ev;
            }
            CHECK_MSG(fabsf(y_gpu[r] - (float)ref) <= 3e-3f * ((float)mag + 1.0f),
                      "gemv_iq4_nl_grouped_down_acc r=%d gpu=%g ref=%g", r, y_gpu[r], (float)ref);
        }
        xellm_gpu_free_host(g_qs, ig_wg); xellm_gpu_free_host(g_d, ig_dg);
        xellm_gpu_free_host(u_qs, ig_wu); xellm_gpu_free_host(u_d, ig_du);
        xellm_gpu_free_host(d_qs, ig_wd); xellm_gpu_free_host(d_d, ig_dd);
        free(gw); free(uw); free(dw); free(gref); free(uref); free(dref);
    }

    /* 2. Q4_K (repacked q4_1) single + grouped gu_silu + grouped down_acc */
    {
        const size_t gu_qs_b = (size_t)ng_ff * nb_e * 128u, gu_d_b = (size_t)ng_ff * nb_e * 16u * sizeof(uint16_t);
        const size_t dn_qs_b = (size_t)ng_e * nb_ff * 128u, dn_d_b = (size_t)ng_e * nb_ff * 16u * sizeof(uint16_t);
        uint8_t *g_qs = xellm_gpu_alloc_host(K_EXP * gu_qs_b, 64, &ig_wg);
        uint16_t *g_d = xellm_gpu_alloc_host(K_EXP * gu_d_b, 64, &ig_dg);
        uint8_t *u_qs = xellm_gpu_alloc_host(K_EXP * gu_qs_b, 64, &ig_wu);
        uint16_t *u_d = xellm_gpu_alloc_host(K_EXP * gu_d_b, 64, &ig_du);
        uint8_t *d_qs = xellm_gpu_alloc_host(K_EXP * dn_qs_b, 64, &ig_wd);
        uint16_t *d_d = xellm_gpu_alloc_host(K_EXP * dn_d_b, 64, &ig_dd);
        block_q4_K *gw = malloc((size_t)K_EXP * FF * (nb_e / 8) * sizeof(block_q4_K));
        block_q4_K *uw = malloc((size_t)K_EXP * FF * (nb_e / 8) * sizeof(block_q4_K));
        block_q4_K *dw = malloc((size_t)K_EXP * E * (nb_ff / 8) * sizeof(block_q4_K));
        float *gref = malloc((size_t)K_EXP * FF * E * sizeof(float));
        float *uref = malloc((size_t)K_EXP * FF * E * sizeof(float));
        float *dref = malloc((size_t)K_EXP * E * FF * sizeof(float));
        CHECK(g_qs && g_d && u_qs && u_d && d_qs && d_d && gw && uw && dw && gref && uref && dref);
        for (int k = 0; k < K_EXP; k++) {
            fill_q4_K(gw + (size_t)k * FF * (nb_e / 8), FF, E, 400u + (unsigned)k * 13u);
            fill_q4_K(uw + (size_t)k * FF * (nb_e / 8), FF, E, 500u + (unsigned)k * 17u);
            fill_q4_K(dw + (size_t)k * E * (nb_ff / 8), E, FF, 600u + (unsigned)k * 29u);
            dequant_mat_q4_K(gw + (size_t)k * FF * (nb_e / 8), FF, E, gref + (size_t)k * FF * E);
            dequant_mat_q4_K(uw + (size_t)k * FF * (nb_e / 8), FF, E, uref + (size_t)k * FF * E);
            dequant_mat_q4_K(dw + (size_t)k * E * (nb_ff / 8), E, FF, dref + (size_t)k * E * FF);
            repack_q4_K(gw + (size_t)k * FF * (nb_e / 8), nb_e, FF, g_qs + (size_t)k * gu_qs_b, (uint16_t *)((uint8_t *)g_d + (size_t)k * gu_d_b));
            repack_q4_K(uw + (size_t)k * FF * (nb_e / 8), nb_e, FF, u_qs + (size_t)k * gu_qs_b, (uint16_t *)((uint8_t *)u_d + (size_t)k * gu_d_b));
            repack_q4_K(dw + (size_t)k * E * (nb_ff / 8), nb_ff, E, d_qs + (size_t)k * dn_qs_b, (uint16_t *)((uint8_t *)d_d + (size_t)k * dn_d_b));
        }

        CHECK(xellm_gpu_gemv_q_f16_async(g, GT_Q4_K, g_qs, g_d, y_gpu, x_f16, FF, E) == 0);
        xellm_gpu_sync(g);
        for (int r = 0; r < FF; r++) {
            double ref = 0.0, mag = 0.0;
            for (int i = 0; i < E; i++) {
                double t = (double)gref[r * E + i] * lf_f16_to_f32(x_f16[i]);
                ref += t; mag += fabs(t);
            }
            CHECK_MSG(fabsf(y_gpu[r] - (float)ref) <= 2e-3f * ((float)mag + 1.0f),
                      "gemv_q4_1_f16 r=%d gpu=%g ref=%g", r, y_gpu[r], (float)ref);
        }

        CHECK(xellm_gpu_gemv_grouped_gu_silu_async(g, GT_Q4_K, g_qs, g_d, u_qs, u_d,
                                                 gu_qs_b, gu_d_b / sizeof(uint16_t), h_f16, x_f16, FF, FF, E, K_EXP) == 0);
        xellm_gpu_sync(g);
        for (int k = 0; k < K_EXP; k++) {
            for (int r = 0; r < FF; r++) {
                double gv = 0.0, uv = 0.0;
                for (int i = 0; i < E; i++) {
                    double xv = lf_f16_to_f32(x_f16[i]);
                    gv += (double)gref[((size_t)k * FF + r) * E + i] * xv;
                    uv += (double)uref[((size_t)k * FF + r) * E + i] * xv;
                }
                float ref = (float)((gv / (1.0 + exp(-gv))) * uv);
                float got = lf_f16_to_f32(h_f16[(size_t)k * FF + r]);
                CHECK_MSG(fabsf(got - ref) <= 5e-3f * (fabsf(ref) + 1.0f),
                          "gemv_q4_1_grouped_gu_silu k=%d r=%d gpu=%g ref=%g", k, r, got, ref);
            }
        }

        CHECK(xellm_gpu_gemv_grouped_down_acc_async(g, GT_Q4_K, d_qs, d_d,
                                                  dn_qs_b, dn_d_b / sizeof(uint16_t), y_gpu, h_f16, weights, E, FF, FF, K_EXP) == 0);
        xellm_gpu_sync(g);
        for (int r = 0; r < E; r++) {
            double ref = 0.0, mag = 0.0;
            for (int k = 0; k < K_EXP; k++) {
                double ev = 0.0;
                for (int i = 0; i < FF; i++) {
                    double t = (double)dref[((size_t)k * E + r) * FF + i] * lf_f16_to_f32(h_f16[(size_t)k * FF + i]);
                    ev += t; mag += fabs(weights[k] * t);
                }
                ref += (double)weights[k] * ev;
            }
            CHECK_MSG(fabsf(y_gpu[r] - (float)ref) <= 3e-3f * ((float)mag + 1.0f),
                      "gemv_q4_1_grouped_down_acc r=%d gpu=%g ref=%g", r, y_gpu[r], (float)ref);
        }
        xellm_gpu_free_host(g_qs, ig_wg); xellm_gpu_free_host(g_d, ig_dg);
        xellm_gpu_free_host(u_qs, ig_wu); xellm_gpu_free_host(u_d, ig_du);
        xellm_gpu_free_host(d_qs, ig_wd); xellm_gpu_free_host(d_d, ig_dd);
        free(gw); free(uw); free(dw); free(gref); free(uref); free(dref);
    }

    /* 3. Q8_0 single GEMV + gu_silu (shared expert) */
    {
        const size_t qs_b = (size_t)ng_ff * nb_e * 256u, d_b = (size_t)ng_ff * nb_e * 8u * sizeof(uint16_t);
        uint8_t *g_qs = xellm_gpu_alloc_host(qs_b, 64, &ig_wg);
        uint16_t *g_d = xellm_gpu_alloc_host(d_b, 64, &ig_dg);
        uint8_t *u_qs = xellm_gpu_alloc_host(qs_b, 64, &ig_wu);
        uint16_t *u_d = xellm_gpu_alloc_host(d_b, 64, &ig_du);
        block_q8_0 *gw = malloc((size_t)FF * nb_e * sizeof(block_q8_0));
        block_q8_0 *uw = malloc((size_t)FF * nb_e * sizeof(block_q8_0));
        float *gref = malloc((size_t)FF * E * sizeof(float));
        float *uref = malloc((size_t)FF * E * sizeof(float));
        CHECK(g_qs && g_d && u_qs && u_d && gw && uw && gref && uref);
        for (int r = 0; r < FF; r++) {
            for (int b = 0; b < nb_e; b++) {
                float fg[QK], fu[QK];
                for (int i = 0; i < QK; i++) {
                    fg[i] = 0.4f * sinf(0.07f * (float)(r * E + b * QK + i));
                    fu[i] = 0.4f * cosf(0.05f * (float)(r * E + b * QK + i));
                }
                quantize_q8_0(fg, &gw[(size_t)r * nb_e + b], QK);
                quantize_q8_0(fu, &uw[(size_t)r * nb_e + b], QK);
            }
        }
        dequant_row_q8_0(gw, gref, FF * E);
        dequant_row_q8_0(uw, uref, FF * E);
        repack_q8_0(gw, nb_e, FF, g_qs, g_d);
        repack_q8_0(uw, nb_e, FF, u_qs, u_d);

        CHECK(xellm_gpu_gemv_q_f16_async(g, GT_Q8_0, g_qs, g_d, y_gpu, x_f16, FF, E) == 0);
        xellm_gpu_sync(g);
        for (int r = 0; r < FF; r++) {
            double ref = 0.0, mag = 0.0;
            for (int i = 0; i < E; i++) {
                double t = (double)gref[r * E + i] * lf_f16_to_f32(x_f16[i]);
                ref += t; mag += fabs(t);
            }
            CHECK_MSG(fabsf(y_gpu[r] - (float)ref) <= 2e-3f * ((float)mag + 1.0f),
                      "gemv_q8_0_f16 r=%d gpu=%g ref=%g", r, y_gpu[r], (float)ref);
        }

        CHECK(xellm_gpu_gemv_q8_0_f16_gu_silu_async(g, g_qs, g_d, u_qs, u_d, h_f16, x_f16, FF, E) == 0);
        xellm_gpu_sync(g);
        for (int r = 0; r < FF; r++) {
            double gv = 0.0, uv = 0.0;
            for (int i = 0; i < E; i++) {
                double xv = lf_f16_to_f32(x_f16[i]);
                gv += (double)gref[r * E + i] * xv;
                uv += (double)uref[r * E + i] * xv;
            }
            float ref = (float)((gv / (1.0 + exp(-gv))) * uv);
            float got = lf_f16_to_f32(h_f16[r]);
            CHECK_MSG(fabsf(got - ref) <= 5e-3f * (fabsf(ref) + 1.0f),
                      "gemv_q8_0_f16_gu_silu r=%d gpu=%g ref=%g", r, got, ref);
        }
        xellm_gpu_free_host(g_qs, ig_wg); xellm_gpu_free_host(g_d, ig_dg);
        xellm_gpu_free_host(u_qs, ig_wu); xellm_gpu_free_host(u_d, ig_du);
        free(gw); free(uw); free(gref); free(uref);
    }

    xellm_gpu_free_host(x_f16, ig_a); xellm_gpu_free_host(h_f16, ig_h);
    xellm_gpu_free_host(y_gpu, ig_y); xellm_gpu_free_host(weights, ig_w);
    xellm_gpu_free(g);
    printf("  gpu_gemv (iq4_nl, q4_1, q8_0, grouped gu_silu + down_acc): OK\n");
#endif
}

static void test_q5_0_dequant(void) {
    CHECK(gguf_type_block(GT_Q5_0) == 32);
    CHECK(gguf_row_bytes(GT_Q5_0, 64) == 44);
    CHECK(gguf_row_bytes(GT_Q5_0, 33) == 0);
    CHECK(strcmp(gguf_type_name(GT_Q5_0), "Q5_0") == 0);

    block_q5_0 blks[2];
    for (int b = 0; b < 2; b++) {
        blks[b].d = lf_f32_to_f16(b == 0 ? 0.25f : 0.125f);
        uint32_t qh = b == 0 ? 0xA55A3C69u : 0x5AA5C396u;
        memcpy(blks[b].qh, &qh, 4);
        for (int j = 0; j < 16; j++)
            blks[b].qs[j] = (uint8_t)(((j + b * 3) & 15) | ((((15 - j) + b * 5) & 15) << 4));
    }
    float out_a[64], out_b[64];
    dequant_row_q5_0(blks, out_a, 64);
    quant_dequant_row(GT_Q5_0, blks, out_b, 64);
    for (int b = 0; b < 2; b++) {
        float d = lf_f16_to_f32(blks[b].d);
        uint32_t qh;
        memcpy(&qh, blks[b].qh, 4);
        for (int j = 0; j < 16; j++) {
            int q0 = (int)(blks[b].qs[j] & 15) | (int)(((qh >> j) & 1u) << 4);
            int q1 = (int)(blks[b].qs[j] >> 4) | (int)(((qh >> (j + 16)) & 1u) << 4);
            float e0 = (float)(q0 - 16) * d;
            float e1 = (float)(q1 - 16) * d;
            CHECK(fabsf(out_a[b * 32 + j] - e0) == 0.0f);
            CHECK(fabsf(out_a[b * 32 + j + 16] - e1) == 0.0f);
            CHECK(fabsf(out_b[b * 32 + j] - e0) == 0.0f);
            CHECK(fabsf(out_b[b * 32 + j + 16] - e1) == 0.0f);
        }
    }
}

static void test_q5_1_dequant(void) {
    CHECK(gguf_type_block(GT_Q5_1) == 32);
    CHECK(gguf_row_bytes(GT_Q5_1, 64) == 48);
    CHECK(gguf_row_bytes(GT_Q5_1, 33) == 0);
    CHECK(strcmp(gguf_type_name(GT_Q5_1), "Q5_1") == 0);

    block_q5_1 blks[2];
    for (int b = 0; b < 2; b++) {
        blks[b].d = lf_f32_to_f16(b == 0 ? 0.25f : 0.125f);
        blks[b].m = lf_f32_to_f16(b == 0 ? -1.5f : 0.75f);
        uint32_t qh = b == 0 ? 0xA55A3C69u : 0x5AA5C396u;
        memcpy(blks[b].qh, &qh, 4);
        for (int j = 0; j < 16; j++)
            blks[b].qs[j] = (uint8_t)(((j + b * 3) & 15) | ((((15 - j) + b * 5) & 15) << 4));
    }
    float out_a[64], out_b[64];
    dequant_row_q5_1(blks, out_a, 64);
    quant_dequant_row(GT_Q5_1, blks, out_b, 64);
    for (int b = 0; b < 2; b++) {
        float d = lf_f16_to_f32(blks[b].d), m = lf_f16_to_f32(blks[b].m);
        uint32_t qh;
        memcpy(&qh, blks[b].qh, 4);
        for (int j = 0; j < 16; j++) {
            int q0 = (int)(blks[b].qs[j] & 15) | (int)(((qh >> j) & 1u) << 4);
            int q1 = (int)(blks[b].qs[j] >> 4) | (int)(((qh >> (j + 16)) & 1u) << 4);
            float e0 = (float)q0 * d + m;
            float e1 = (float)q1 * d + m;
            CHECK(fabsf(out_a[b * 32 + j] - e0) == 0.0f);
            CHECK(fabsf(out_a[b * 32 + j + 16] - e1) == 0.0f);
            CHECK(fabsf(out_b[b * 32 + j] - e0) == 0.0f);
            CHECK(fabsf(out_b[b * 32 + j + 16] - e1) == 0.0f);
        }
    }
}

int main(void) {
    test_ffn_fused(); test_f16(); test_q8(); test_q4_roundtrip(); test_dot_kernels(); test_dot4(); test_dot8_repack();
    test_small_batch_q4();
    test_q8_0_kernels(); test_q4_1_kernels(); test_q5_0_dequant(); test_q5_1_dequant(); test_q5_K_kernels(); test_gpu_quant_parity();
    test_iq4_nl_kernels(); test_dot2xN_q8_0_q8();
    test_nvfp4_kernels();
    test_bf16_kernels();
    test_iq4_xs_kernels(); test_q4_K_kernels();
    test_gpu_gemv_kernels();
    test_q6k(); test_q6k_dot(); test_dot_f32(); test_pool();
    test_ptq1_0(); test_ptq1_0_repack();
    test_kv_tq4();
    DONE("test_quant");
}
