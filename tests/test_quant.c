#include "../src/quant.h"
#include "../src/pool.h"
#include "check.h"
#include <math.h>
#include <stdatomic.h>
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
    }
}

/* ---- thread pool ---- */
static _Atomic int hits[8];
static void bump(void *ctx, int tid, int nt) { (void)nt; atomic_fetch_add(&hits[tid], *(int *)ctx); }
static void test_pool(void) {
    for (int nt = 1; nt <= 4; nt++) {
        pool *p = pool_create(nt, 0);
        CHECK(p && pool_size(p) == nt);
        for (int i = 0; i < 8; i++) atomic_store(&hits[i], 0);
        int one = 1;
        for (int it = 0; it < 5000; it++) pool_run(p, bump, &one);
        for (int i = 0; i < nt; i++) CHECK_MSG(atomic_load(&hits[i]) == 5000, "nt=%d tid=%d hits=%d", nt, i, atomic_load(&hits[i]));
        pool_destroy(p);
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

int main(void) {
    test_f16(); test_q8(); test_q4_roundtrip(); test_dot_kernels(); test_dot4(); test_dot8_repack(); test_q8_0_kernels(); test_q6k(); test_q6k_dot(); test_dot_f32(); test_pool();
    DONE("test_quant");
}
