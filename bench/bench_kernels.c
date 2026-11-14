/* Micro-benchmarks: memory read bandwidth, Q4_0 dot kernels (cache-resident and streaming),
 * repacked 8-row Q4_0 kernels, Q6_K head row cost, and fork-join barrier latency. */
#define _GNU_SOURCE
#include "quant.h"
#include "gpu.h"
#include "pool.h"
#include <immintrin.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static volatile float sink;

static int pick_thread_list(int out[8]) {
    int def = pool_default_threads();
    int onln = (int)sysconf(_SC_NPROCESSORS_ONLN);
    const int cand[] = { 1, 2, 6, def, onln };
    int n = 0;
    for (int i = 0; i < 5; i++) {
        int c = cand[i];
        if (c < 1 || c > onln || c > 64) continue;
        int dup = 0;
        for (int j = 0; j < n; j++) if (out[j] == c) dup = 1;
        if (!dup) out[n++] = c;
    }
    return n;
}

/* ---- memory read bandwidth (dynamic stealing across 64 KiB tiles) ---- */
typedef struct { const float *buf; size_t n; pool *p; double *res; } bw_t;
static void bw_job(void *c, int tid, int nt) {
    (void)nt;
    bw_t *b = c;
    int tiles = (int)(b->n / 16384), lo, hi;
    __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
    while (pool_next(b->p, tiles, 1, &lo, &hi)) {
        size_t i0 = (size_t)lo * 16384, i1 = (size_t)hi * 16384;
        for (size_t i = i0; i + 32 <= i1; i += 32) {
            a0 = _mm256_add_ps(a0, _mm256_load_ps(b->buf + i));
            a1 = _mm256_add_ps(a1, _mm256_load_ps(b->buf + i + 8));
            a2 = _mm256_add_ps(a2, _mm256_load_ps(b->buf + i + 16));
            a3 = _mm256_add_ps(a3, _mm256_load_ps(b->buf + i + 24));
        }
    }
    float t[8]; _mm256_storeu_ps(t, _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
    b->res[tid] = t[0] + t[7];
}
static void bench_bandwidth(void) {
    size_t n = (size_t)512 << 20 >> 2;   /* 512 MiB of floats: larger than the L3 here */
    float *buf = aligned_alloc(64, n * 4); memset(buf, 1, n * 4);
    int ths[8], nth = pick_thread_list(ths);
    for (int ti = 0; ti < nth; ti++) {
        int nt = ths[ti];
        pool *p = pool_create(nt, 1); double res[64] = { 0 }; bw_t b = { buf, n, p, res };
        pool_run(p, bw_job, &b);
        double best = 1e9;
        for (int r = 0; r < 5; r++) { double t0 = now(); pool_run(p, bw_job, &b); double dt = now() - t0; if (dt < best) best = dt; }
        printf("  read bandwidth, %2d thread(s): %6.2f GB/s\n", nt, (double)n * 4 / best / 1e9);
        pool_destroy(p);
    }
    free(buf);
}

/* ---- Q4_0 dot ---- */
static void fill(block_q4_0 *w, size_t nb, block_q8 *a, int na) {
    uint64_t s = 88172645463325252ull;
    for (size_t i = 0; i < nb; i++) { w[i].d = lf_f32_to_f16(0.01f); for (int j = 0; j < 16; j++) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; w[i].qs[j] = (uint8_t)s; } }
    for (int i = 0; i < na; i++) {
        a[i].d = 0.02f;
        int sig = 0;
        for (int j = 0; j < QK; j++) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; a[i].qs[j] = (int8_t)s; sig += a[i].qs[j]; }
        a[i].sigma = (int16_t)sig;
    }
}
static void bench_dot_cached(void) {
    enum { NB = 64 };                          /* one 2048-wide row */
    block_q4_0 *w = aligned_alloc(64, 8 * NB * sizeof(block_q4_0));
    block_q8 *a = aligned_alloc(64, 8 * NB * sizeof(block_q8));
    uint8_t *wqs = aligned_alloc(64, NB * 128);
    uint16_t *wd = aligned_alloc(64, NB * 8 * sizeof(uint16_t));
    fill(w, 8 * NB, a, 8 * NB);
    repack_q4_0(w, NB, 8, wqs, wd);

    struct { const char *n; dot_q4_fn f; int ok; } k[] = { { "ref", dot_q4_0_ref, 1 }, { "avx2", dot_q4_0_avx2, quant_have_avx2() }, { "vnni", dot_q4_0_vnni, quant_have_vnni() } };
    for (int i = 0; i < 3; i++) {
        if (!k[i].ok) continue;
        const int iters = k[i].f == dot_q4_0_ref ? 200000 : 2000000;
        float acc = 0; double t0 = now();
        for (int r = 0; r < iters; r++) { acc += k[i].f(NB, w, a); a[r & 7].qs[0] ^= 1; }
        double dt = now() - t0; sink = acc;
        printf("  q4_0 dot, L1-resident row (2048): %-5s %7.1f ns/row  %6.2f GB/s weights  %6.2f GMAC/s\n",
               k[i].n, dt / iters * 1e9, (double)iters * NB * 18 / dt / 1e9, (double)iters * 2048 / dt / 1e9);
    }
    {   /* 8 repacked rows x 1 token */
        const int iters = 500000; float acc = 0, o[8]; dot8_q4_fn f8 = quant_pick_q4_kernel8(); double t0 = now();
        for (int r = 0; r < iters; r++) { f8(NB, wqs, wd, a, o); acc += o[0] + o[7]; a[r & 7].qs[0] ^= 1; }
        double dt = now() - t0; sink = acc;
        printf("  q4_0 dot8 (repack), L1-resident:  best  %7.1f ns/row  %6.2f GB/s weights  %6.2f GMAC/s\n",
               dt / iters / 8 * 1e9, (double)iters * 8 * NB * 18 / dt / 1e9, (double)iters * 8 * 2048 / dt / 1e9);
    }
    {   /* 8 repacked rows x 4 tokens */
        const int iters = 250000; float acc = 0, o[4][8]; dot8x4_q4_fn f8x4 = quant_pick_q4_kernel8x4(); double t0 = now();
        for (int r = 0; r < iters; r++) { f8x4(NB, wqs, wd, a, NB, o); acc += o[0][0] + o[3][7]; a[r & 7].qs[0] ^= 1; }
        double dt = now() - t0; sink = acc;
        printf("  q4_0 dot8x4 (repack), L1-res:     best  %7.1f ns/mac8 %6.2f GMAC/s\n",
               dt / iters * 1e9, (double)iters * 4 * 8 * 2048 / dt / 1e9);
    }
    {   /* L1 K-tiled pre-unpacked gemm16 across 128 tokens */
        block_q8 *a128 = aligned_alloc(64, 128 * NB * sizeof(block_q8));
        uint8_t *wqs2 = aligned_alloc(64, 2 * NB * 128);
        uint16_t *wd2 = aligned_alloc(64, 2 * NB * 8 * sizeof(uint16_t));
        float *y128 = aligned_alloc(64, 128 * 16 * sizeof(float));
        fill(w, NB, a128, 128 * NB);
        memcpy(wqs2, wqs, NB * 128); memcpy(wqs2 + NB * 128, wqs, NB * 128);
        memcpy(wd2, wd, NB * 16);    memcpy(wd2 + NB * 8, wd, NB * 16);
        const int iters = 10000; float acc = 0; gemm16_q4_fn fg = quant_pick_q4_gemm16(); double t0 = now();
        for (int r = 0; r < iters; r++) { fg(NB, wqs2, wd2, wqs2 + NB * 128, wd2 + NB * 8, a128, NB, 128, y128, 16); acc += y128[0] + y128[127 * 16 + 15]; a128[r & 7].qs[0] ^= 1; }
        double dt = now() - t0; sink = acc;
        printf("  q4_0 gemm16 (ntok=128), L1-tiled: best  %7.1f ns/row  %6.2f GMAC/s\n",
               dt / iters / 128 / 16 * 1e9, (double)iters * 128 * 16 * 2048 / dt / 1e9);
        free(y128); free(wd2); free(wqs2); free(a128);
    }
    free(wqs); free(wd); free(w); free(a);
}

typedef struct { const uint8_t *wqs; const uint16_t *wd; const block_q8 *a; int groups, nb; pool *p; dot8_q4_fn f8; float *out; } st8_t;
static void stream8_job(void *c, int tid, int nt) {
    (void)nt;
    st8_t *s = c; int lo, hi; float acc = 0;
    while (pool_next(s->p, s->groups, 4, &lo, &hi)) {
        for (int g = lo; g < hi; g++) {
            float o[8];
            s->f8(s->nb, s->wqs + (size_t)g * s->nb * 128, s->wd + (size_t)g * s->nb * 8, s->a, o);
            acc += o[0] + o[7];
        }
    }
    s->out[tid] = acc;
}
static void bench_dot_stream(void) {
    const int nb = 64, rows = 96000, groups = rows / 8;                /* 96000 rows x 1152 B = 110.6 MB */
    block_q4_0 *w = aligned_alloc(64, (size_t)rows * nb * sizeof(block_q4_0));
    block_q8 *a = aligned_alloc(64, 4096);
    uint8_t *wqs = aligned_alloc(64, (size_t)groups * nb * 128);
    uint16_t *wd = aligned_alloc(64, (size_t)groups * nb * 8 * sizeof(uint16_t));
    fill(w, (size_t)rows * nb, a, nb);
    repack_q4_0(w, nb, rows, wqs, wd);
    free(w);

    const char *nm; quant_pick_q4_kernel(&nm);
    int ths[8], nth = pick_thread_list(ths);
    for (int ti = 0; ti < nth; ti++) {
        int nt = ths[ti];
        pool *p = pool_create(nt, 1); float out[64] = { 0 };
        st8_t s = { wqs, wd, a, groups, nb, p, quant_pick_q4_kernel8(), out };
        pool_run(p, stream8_job, &s);
        double best = 1e9;
        for (int r = 0; r < 5; r++) { double t0 = now(); pool_run(p, stream8_job, &s); double dt = now() - t0; if (dt < best) best = dt; }
        printf("  q4_0 dot8 streaming 111 MB (%s), %2d thread(s): %6.2f GB/s weights  (%.2f ms)\n",
               nm, nt, (double)rows * nb * 18 / best / 1e9, best * 1e3);
        pool_destroy(p);
    }
    free(wqs); free(wd); free(a);
}

static void bench_q6k_row(void) {
    enum { E = 2048, NB = E / 256 };
    block_q6_K *b = aligned_alloc(64, 4096); float *y = aligned_alloc(64, E * 4), *x = aligned_alloc(64, E * 4);
    block_q8K *xq = aligned_alloc(64, NB * sizeof(block_q8K));
    memset(b, 0x5a, NB * sizeof *b);
    for (int i = 0; i < NB; i++) { b[i].d = lf_f32_to_f16(0.01f); for (int j = 0; j < 16; j++) b[i].sc[j] = (int8_t)(j - 8); }
    for (int i = 0; i < E; i++) x[i] = 0.001f * (float)i;
    quantize_q8K(x, xq, E);
    {
        const int iters = 100000; float acc = 0; double t0 = now();
        for (int r = 0; r < iters; r++) { dequant_row_q6_K(b, y, E); acc += dot_f32(x, y, E); }
        double dt = now() - t0; sink = acc;
        double per_row = dt / iters;
        printf("  q6_K head row (dequant+f32, E=2048): %5.0f ns/row  -> 128000 rows = %5.1f ms 1T\n", per_row * 1e9, per_row * 128000 * 1e3);
    }
    {
        const int iters = 200000; float acc = 0; double t0 = now();
        for (int r = 0; r < iters; r++) { acc += dot_q6_K_q8K(NB, b, xq); xq[r & 7].qs[0] ^= 1; }
        double dt = now() - t0; sink = acc;
        double per_row = dt / iters;
        printf("  q6_K head row (dot_q6_K_q8K, E=2048): %4.0f ns/row  -> 128000 rows = %5.1f ms 1T\n", per_row * 1e9, per_row * 128000 * 1e3);
    }
    {
        block_q6_K *b4 = aligned_alloc(64, 4 * NB * sizeof(block_q6_K));
        for (int r = 0; r < 4; r++) memcpy(b4 + r * NB, b, NB * sizeof(block_q6_K));
        const int iters = 100000; float acc = 0, o[4]; double t0 = now();
        for (int r = 0; r < iters; r++) { dot4_q6_K_q8K(NB, b4, NB, xq, o); acc += o[0] + o[3]; xq[r & 7].qs[0] ^= 1; }
        double dt = now() - t0; sink = acc;
        double per_row = dt / iters / 4;
        printf("  q6_K head row (dot4_q6_K_q8K, E=2048): %4.1f ns/row  -> 128000 rows = %5.1f ms 1T\n", per_row * 1e9, per_row * 128000 * 1e3);
        free(b4);
    }
    free(xq); free(b); free(y); free(x);
}

typedef struct { const block_q6_K *w; const block_q8K *a; int V, nbk, use4; pool *p; float *out; } q6s_t;
static void q6k_stream_job(void *c, int tid, int nt) {
    (void)nt;
    q6s_t *s = c; int lo, hi; float acc = 0;
    while (pool_next_guided(s->p, s->V, 256, 16, &lo, &hi)) {
        if (s->use4) {
            int r = lo;
            for (; r + 4 <= hi; r += 4) {
                float o[4];
                dot4_q6_K_q8K(s->nbk, s->w + (size_t)r * s->nbk, s->nbk, s->a, o);
                acc += o[0] + o[3];
            }
            for (; r < hi; r++) acc += dot_q6_K_q8K(s->nbk, s->w + (size_t)r * s->nbk, s->a);
        } else {
            for (int r = lo; r < hi; r++) acc += dot_q6_K_q8K(s->nbk, s->w + (size_t)r * s->nbk, s->a);
        }
    }
    s->out[tid] = acc;
}
static void bench_q6k_stream(void) {
    enum { V = 128000, E = 2048, NBK = E / 256 };
    block_q6_K *w = aligned_alloc(64, (size_t)V * NBK * sizeof(block_q6_K));
    float *x = aligned_alloc(64, E * 4);
    block_q8K *xq = aligned_alloc(64, NBK * sizeof(block_q8K));
    memset(w, 0x5a, (size_t)V * NBK * sizeof(block_q6_K));
    for (int i = 0; i < E; i++) x[i] = 0.001f * (float)i;
    quantize_q8K(x, xq, E);
    int nt = pool_default_threads();
    pool *p = pool_create(nt, 1);
    for (int use4 = 0; use4 <= 1; use4++) {
        float out[64] = { 0 };
        q6s_t s = { w, xq, V, NBK, use4, p, out };
        pool_run(p, q6k_stream_job, &s);
        double best = 1e9;
        for (int r = 0; r < 5; r++) { double t0 = now(); pool_run(p, q6k_stream_job, &s); double dt = now() - t0; if (dt < best) best = dt; }
        double bytes = (double)V * NBK * sizeof(block_q6_K);
        printf("  q6_K head stream 128k (%s), %2d threads: %6.2f GB/s  (%.2f ms)\n",
               use4 ? "dot4" : "dot1", nt, bytes / best / 1e9, best * 1e3);
    }
    pool_destroy(p); free(xq); free(x); free(w);
}

static void empty(void *c, int tid, int nt) { (void)c; (void)tid; (void)nt; }
static void bench_barrier(void) {
    int ths[8], nth = pick_thread_list(ths);
    for (int ti = 0; ti < nth; ti++) {
        int nt = ths[ti];
        pool *p = pool_create(nt, 1); const int iters = 100000;
        for (int i = 0; i < 1000; i++) pool_run(p, empty, NULL);
        double t0 = now(); for (int i = 0; i < iters; i++) pool_run(p, empty, NULL);
        printf("  fork-join round trip, %2d thread(s): %5.2f us\n", nt, (now() - t0) / iters * 1e6);
        pool_destroy(p);
    }
}

#include <immintrin.h>

typedef struct {
    int H_k, H_v, S, n_tok, avx;
    const float *q, *k, *v, *decay, *beta;
    float *state, *out;
} gdn_bench_t;

static void gdn_bench_job(void *ctx, int tid, int nt) {
    (void)tid; (void)nt;
    gdn_bench_t *g = ctx;
    const int S = g->S, H_k = g->H_k, H_v = g->H_v, n_tok = g->n_tok;
    const float q_scale = 1.0f / sqrtf((float)S);
    for (int hv = tid; hv < H_v; hv += nt) {
        const int hk = hv % H_k;
        float *M = g->state + (size_t)hv * S * S;
        for (int t = 0; t < n_tok; t++) {
            const float *kt = g->k + ((size_t)t * H_k + hk) * S;
            const float *qt = g->q + ((size_t)t * H_k + hk) * S;
            const float *vt = g->v + ((size_t)t * H_v + hv) * S;
            const float dec = expf(g->decay[(size_t)t * H_v + hv]);
            const float bet = g->beta[(size_t)t * H_v + hv];
            float *ot = g->out + ((size_t)t * H_v + hv) * S;
            if (g->avx) {
                __m256 vdec = _mm256_set1_ps(dec), vqsc = _mm256_set1_ps(q_scale);
                for (int j = 0; j < S; j++) {
                    float *row = M + (size_t)j * S;
                    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
                    for (int i = 0; i < S; i += 16) {
                        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(row + i),     _mm256_loadu_ps(kt + i),     s0);
                        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(row + i + 8), _mm256_loadu_ps(kt + i + 8), s1);
                    }
                    __m256 hs = _mm256_add_ps(s0, s1);
                    __m128 h4 = _mm_add_ps(_mm256_castps256_ps128(hs), _mm256_extractf128_ps(hs, 1));
                    h4 = _mm_hadd_ps(h4, h4); h4 = _mm_hadd_ps(h4, h4);
                    float mk = _mm_cvtss_f32(h4);
                    float dj = (vt[j] - dec * mk) * bet;
                    __m256 vdj = _mm256_set1_ps(dj);
                    __m256 q0 = _mm256_setzero_ps(), q1 = _mm256_setzero_ps();
                    for (int i = 0; i < S; i += 16) {
                        __m256 r0 = _mm256_fmadd_ps(vdec, _mm256_loadu_ps(row + i),     _mm256_mul_ps(vdj, _mm256_loadu_ps(kt + i)));
                        __m256 r1 = _mm256_fmadd_ps(vdec, _mm256_loadu_ps(row + i + 8), _mm256_mul_ps(vdj, _mm256_loadu_ps(kt + i + 8)));
                        _mm256_storeu_ps(row + i,     r0);
                        _mm256_storeu_ps(row + i + 8, r1);
                        q0 = _mm256_fmadd_ps(r0, _mm256_loadu_ps(qt + i),     q0);
                        q1 = _mm256_fmadd_ps(r1, _mm256_loadu_ps(qt + i + 8), q1);
                    }
                    __m256 hq = _mm256_mul_ps(_mm256_add_ps(q0, q1), vqsc);
                    __m128 q4 = _mm_add_ps(_mm256_castps256_ps128(hq), _mm256_extractf128_ps(hq, 1));
                    q4 = _mm_hadd_ps(q4, q4); q4 = _mm_hadd_ps(q4, q4);
                    ot[j] = _mm_cvtss_f32(q4);
                }
            } else {
                for (int j = 0; j < S; j++) {
                    float *row = M + (size_t)j * S;
                    float mk = 0.0f;
                    for (int i = 0; i < S; i++) mk += row[i] * kt[i];
                    float dj = (vt[j] - dec * mk) * bet;
                    float oq = 0.0f;
                    for (int i = 0; i < S; i++) {
                        float r = dec * row[i] + dj * kt[i];
                        row[i] = r;
                        oq += r * qt[i];
                    }
                    ot[j] = oq * q_scale;
                }
            }
        }
    }
}

static void bench_gdn_cpu(void) {
    enum { HK = 16, HV = 32, S = 128, MAXT = 128 };
    int nt = pool_default_threads();
    pool *p = pool_create(nt, 1);
    float *q = aligned_alloc(64, (size_t)MAXT * HK * S * 4);
    float *k = aligned_alloc(64, (size_t)MAXT * HK * S * 4);
    float *v = aligned_alloc(64, (size_t)MAXT * HV * S * 4);
    float *dec = aligned_alloc(64, (size_t)MAXT * HV * 4);
    float *bet = aligned_alloc(64, (size_t)MAXT * HV * 4);
    float *st  = aligned_alloc(64, (size_t)HV * S * S * 4);
    float *out = aligned_alloc(64, (size_t)MAXT * HV * S * 4);
    for (int i = 0; i < MAXT * HK * S; i++) { q[i] = 0.05f * ((i % 19) - 9); k[i] = 0.05f * ((i % 17) - 8); }
    for (int i = 0; i < MAXT * HV * S; i++) v[i] = 0.05f * ((i % 23) - 11);
    for (int i = 0; i < MAXT * HV; i++) { dec[i] = -0.05f; bet[i] = 0.3f; }
    memset(st, 0, (size_t)HV * S * S * 4);

    const int nts[2] = { 1, 128 };
    for (int ni = 0; ni < 2; ni++) {
        for (int avx = 0; avx < 2; avx++) {
            gdn_bench_t g = { HK, HV, S, nts[ni], avx, q, k, v, dec, bet, st, out };
            pool_run(p, gdn_bench_job, &g);
            double best = 1e9;
            for (int r = 0; r < 6; r++) {
                double t0 = now();
                pool_run(p, gdn_bench_job, &g);
                double dt = now() - t0;
                if (dt < best) best = dt;
            }
            sink += out[0];
            double state_rw_mb = 2.0 * HV * S * S * 4.0 / 1e6;
            printf("  GDN CPU (Hv=32,S=128,n=%3d,%s), %dT: %6.2f us/layer (%5.2f ms x24)  | state_eq %5.1f GB/s\n",
                   nts[ni], avx ? "avx2" : "ref ", nt, best * 1e6, best * 24e3,
                   (state_rw_mb * 1e6 * nts[ni]) / (best * 1e9));
        }
    }
    pool_destroy(p); free(q); free(k); free(v); free(dec); free(bet); free(st); free(out);
}

typedef struct {
    int tp, use4, V, nb;
    const void *w;
    const block_q8 *a;
    float *out;
    dot_q4_fn f1;
    dot4_q4_fn f4;
} head_q4_q8_job_t;

static void head_q4_q8_job(void *ctx, int tid, int nt) {
    head_q4_q8_job_t *j = ctx;
    int lo, hi, nb = j->nb;
    pool_range(j->V, tid, nt, 4, &lo, &hi);
    if (j->tp == GT_Q4_0) {
        const block_q4_0 *w = j->w;
        int r = lo;
        if (j->use4) {
            for (; r + 4 <= hi; r += 4) j->f4(nb, w + (size_t)r * nb, nb, j->a, j->out + r);
        }
        for (; r < hi; r++) j->out[r] = j->f1(nb, w + (size_t)r * nb, j->a);
    } else {
        const block_q8_0 *w = j->w;
        int r = lo;
        if (j->use4) {
            for (; r + 4 <= hi; r += 4) dot4_q8_0_q8(nb, w + (size_t)r * nb, nb, j->a, j->out + r);
        }
        for (; r < hi; r++) j->out[r] = dot_q8_0_q8(nb, w + (size_t)r * nb, j->a);
    }
}

static void bench_head_q4_q8(void) {
    enum { V = 262144, E = 3840, NB = E / 32 };
    int nt = pool_default_threads();
    pool *p = pool_create(nt, 1);
    float *x = aligned_alloc(64, (size_t)E * sizeof(float));
    for (int i = 0; i < E; i++) x[i] = 0.01f * (float)((i % 64) - 32);
    block_q8 *xq = aligned_alloc(64, (size_t)NB * sizeof(block_q8));
    quantize_q8(x, xq, E);
    float *out = aligned_alloc(64, (size_t)V * sizeof(float));

    for (int ti = 0; ti < 2; ti++) {
        int tp = ti == 0 ? GT_Q4_0 : GT_Q8_0;
        size_t bsz = tp == GT_Q4_0 ? sizeof(block_q4_0) : sizeof(block_q8_0);
        size_t bytes = (size_t)V * NB * bsz;
        void *w = aligned_alloc(64, bytes);
        memset(w, 0x2a, bytes);
        head_q4_q8_job_t j = { tp, 0, V, NB, w, xq, out, quant_pick_q4_kernel(NULL), quant_pick_q4_kernel4() };
        for (int use4 = 0; use4 < 2; use4++) {
            j.use4 = use4;
            pool_run(p, head_q4_q8_job, &j);
            double best = 1e9;
            for (int r = 0; r < 5; r++) {
                double t0 = now();
                pool_run(p, head_q4_q8_job, &j);
                double dt = now() - t0;
                if (dt < best) best = dt;
            }
            sink += out[0] + out[V - 1];
            printf("  %s head stream 262k E=3840 (%s), %d threads: %6.2f GB/s  (%.2f ms)\n",
                   tp == GT_Q4_0 ? "q4_0" : "q8_0", use4 ? "dot4" : "dot1", nt,
                   (double)bytes / best / 1e9, best * 1e3);
        }
        free(w);
    }
    pool_destroy(p); free(x); free(xq); free(out);
}

typedef struct {
    int type;
    const uint8_t *qs;
    const uint16_t *d;
    const block_q8 *a;
    float *y;
    int R, nb, ntok;
    pool *p;
} qtype_stream_t;

static size_t qtype_rp_strides(int type, int nb, size_t *qs_b, size_t *d_u16) {
    if (type == GT_Q4_0) { *qs_b = (size_t)nb * 128; *d_u16 = (size_t)nb * 8;  return 18; }
    if (type == GT_Q4_1) { *qs_b = (size_t)nb * 128; *d_u16 = (size_t)nb * 16; return 20; }
    if (type == GT_Q5_K) { *qs_b = (size_t)nb * 160; *d_u16 = (size_t)nb * 10; return 22; }
    *qs_b = (size_t)nb * 256; *d_u16 = (size_t)nb * 8; return 34; /* Q8_0: 176/8 = 22 B/32-el equivalent */
}

static void qtype_stream_job(void *ctx, int tid, int nt) {
    qtype_stream_t *s = ctx;
    size_t qs_b, d_u16;
    qtype_rp_strides(s->type, s->nb, &qs_b, &d_u16);
    int ng = s->R / 8, lo, hi;
    pool_range(ng, tid, nt, 2, &lo, &hi);
    lo *= 8; hi *= 8;
    if (s->ntok == 1) {
        dot16_q4_fn f16 = quant_pick_q4_kernel16();
        dot8_q4_fn f8 = quant_pick_q4_kernel8();
        int r = lo;
        for (; r + 16 <= hi; r += 16) {
            const uint8_t *qs0 = s->qs + (size_t)(r / 8) * qs_b, *qs1 = qs0 + qs_b;
            const uint16_t *d0 = s->d + (size_t)(r / 8) * d_u16, *d1 = d0 + d_u16;
            if (s->type == GT_Q4_0) f16(s->nb, qs0, d0, qs1, d1, s->a, s->y + r);
            else if (s->type == GT_Q4_1) dot16_q4_1(s->nb, qs0, d0, qs1, d1, s->a, s->y + r);
            else if (s->type == GT_Q5_K) dot16_q5_K(s->nb, qs0, d0, qs1, d1, s->a, s->y + r);
            else dot16_q8_0(s->nb, qs0, d0, qs1, d1, s->a, s->y + r);
        }
        for (; r + 8 <= hi; r += 8) {
            const uint8_t *qs0 = s->qs + (size_t)(r / 8) * qs_b;
            const uint16_t *d0 = s->d + (size_t)(r / 8) * d_u16;
            if (s->type == GT_Q4_0) f8(s->nb, qs0, d0, s->a, s->y + r);
            else if (s->type == GT_Q4_1) dot8_q4_1(s->nb, qs0, d0, s->a, s->y + r);
            else if (s->type == GT_Q5_K) dot8_q5_K(s->nb, qs0, d0, s->a, s->y + r);
            else dot8_q8_0(s->nb, qs0, d0, s->a, s->y + r);
        }
    } else {
        gemm16_q4_fn g16 = quant_pick_q4_gemm16();
        gemm8_q4_fn g8 = quant_pick_q4_gemm8();
        int r = lo;
        for (; r + 16 <= hi; r += 16) {
            const uint8_t *qs0 = s->qs + (size_t)(r / 8) * qs_b, *qs1 = qs0 + qs_b;
            const uint16_t *d0 = s->d + (size_t)(r / 8) * d_u16, *d1 = d0 + d_u16;
            if (s->type == GT_Q4_0) g16(s->nb, qs0, d0, qs1, d1, s->a, s->nb, s->ntok, s->y + r, s->R);
            else if (s->type == GT_Q4_1) gemm16_q4_1(s->nb, qs0, d0, qs1, d1, s->a, s->nb, s->ntok, s->y + r, s->R);
            else if (s->type == GT_Q5_K) gemm16_q5_K(s->nb, qs0, d0, qs1, d1, s->a, s->nb, s->ntok, s->y + r, s->R);
            else gemm16_q8_0(s->nb, qs0, d0, qs1, d1, s->a, s->nb, s->ntok, s->y + r, s->R);
        }
        for (; r + 8 <= hi; r += 8) {
            const uint8_t *qs0 = s->qs + (size_t)(r / 8) * qs_b;
            const uint16_t *d0 = s->d + (size_t)(r / 8) * d_u16;
            if (s->type == GT_Q4_0) g8(s->nb, qs0, d0, s->a, s->nb, s->ntok, s->y + r, s->R, 0, 8);
            else if (s->type == GT_Q4_1) gemm8_q4_1(s->nb, qs0, d0, s->a, s->nb, s->ntok, s->y + r, s->R, 0, 8);
            else if (s->type == GT_Q5_K) gemm8_q5_K(s->nb, qs0, d0, s->a, s->nb, s->ntok, s->y + r, s->R, 0, 8);
            else gemm8_q8_0(s->nb, qs0, d0, s->a, s->nb, s->ntok, s->y + r, s->R, 0, 8);
        }
    }
}

static void bench_new_cpu_kernels(void) {
    enum { R = 4096, K = 4096, NB = K / 32, MAX_TOK = 8 };
    const int types[4] = { GT_Q4_0, GT_Q4_1, GT_Q5_K, GT_Q8_0 };
    const char *names[4] = { "Q4_0", "Q4_1", "Q5_K", "Q8_0" };
    int nt = pool_default_threads();
    pool *p = pool_create(nt, 1);
    float *x = aligned_alloc(64, (size_t)MAX_TOK * K * 4);
    block_q8 *qa = aligned_alloc(64, (size_t)MAX_TOK * NB * sizeof(block_q8));
    float *y = aligned_alloc(64, (size_t)MAX_TOK * R * 4);
    for (int t = 0; t < MAX_TOK; t++) {
        for (int i = 0; i < K; i++) x[t * K + i] = 0.001f * (float)((i + t) % 64);
        quantize_q8(x + t * K, qa + t * NB, K);
    }
    printf("CPU repacked matmul (4096x4096, %d threads):\n", nt);
    for (int ti = 0; ti < 4; ti++) {
        int tp = types[ti];
        size_t qs_b, d_u16, raw_b = qtype_rp_strides(tp, NB, &qs_b, &d_u16);
        uint8_t *rqs = aligned_alloc(64, (size_t)(R / 8) * qs_b);
        uint16_t *rd = aligned_alloc(64, (size_t)(R / 8) * d_u16 * sizeof(uint16_t));
        memset(rqs, 0x5a, (size_t)(R / 8) * qs_b);
        memset(rd, 0x3c, (size_t)(R / 8) * d_u16 * sizeof(uint16_t));
        const int toks[2] = { 1, 8 };
        for (int k = 0; k < 2; k++) {
            qtype_stream_t s = { tp, rqs, rd, qa, y, R, NB, toks[k], p };
            pool_run(p, qtype_stream_job, &s);
            double best = 1e9;
            for (int r = 0; r < 6; r++) {
                double t0 = now();
                pool_run(p, qtype_stream_job, &s);
                double dt = now() - t0;
                if (dt < best) best = dt;
            }
            double wbytes = (double)(R / 8) * ((double)qs_b + (double)d_u16 * 2.0);
            double gf = 2.0 * (double)R * K * toks[k] / best / 1e9;
            printf("  %s n=%d (%4.1f MB): %6.2f GB/s | %6.1f GFLOP/s  (%.3f ms)\n",
                   names[ti], toks[k], (double)R * NB * raw_b / 1e6, wbytes / best / 1e9, gf, best * 1e3);
            sink += y[0];
        }
        free(rqs); free(rd);
    }
    pool_destroy(p); free(x); free(qa); free(y);
}

static void bench_act_cpu(void) {
    enum { FF = 16384, NTOK = 8 };
    float *g = aligned_alloc(64, (size_t)NTOK * FF * 4);
    float *u = aligned_alloc(64, (size_t)NTOK * FF * 4);
    float *o = aligned_alloc(64, (size_t)NTOK * FF * 4);
    for (int i = 0; i < NTOK * FF; i++) { g[i] = 0.01f * (float)((i % 127) - 63); u[i] = 0.02f * (float)((i % 97) - 48); }
    for (int mode = 0; mode < 2; mode++) {
        double best = 1e9;
        for (int r = 0; r < 20; r++) {
            double t0 = now();
            if (mode == 0) {
                for (int i = 0; i < NTOK * FF; i++) {
                    float v = g[i];
                    o[i] = (v / (1.0f + expf(-v))) * u[i];
                }
            } else {
                const float k = 0.7978845608f;
                for (int i = 0; i < NTOK * FF; i++) {
                    float v = g[i];
                    float gelu = 0.5f * v * (1.0f + tanhf(k * v * (1.0f + 0.044715f * v * v)));
                    o[i] = gelu * u[i];
                }
            }
            double dt = now() - t0;
            if (dt < best) best = dt;
        }
        sink += o[0];
        printf("  act+mul %s (FF=%d, n=%d): %.1f us (%.2f GB/s)\n",
               mode == 0 ? "SiLU     " : "GELU_tanh", FF, NTOK, best * 1e6, (double)NTOK * FF * 12.0 / best / 1e9);
    }
    free(g); free(u); free(o);
}

static void bench_gpu_xmx(void) {
    if (!lfm_gpu_available()) { printf("GPU XMX: unavailable\n"); return; }
    lfm_gpu *g = lfm_gpu_new();
    if (!g) { printf("GPU XMX: init failed\n"); return; }
    enum { R = 4096, K = 4096, NB = K / 32, MAX_TOK = 512 };
    const int types[4] = { GT_Q4_0, GT_Q4_1, GT_Q5_K, GT_Q8_0 };
    const char *names[4] = { "Q4_0", "Q4_1", "Q5_K", "Q8_0" };
    int ig_qa = 0, ig_ha = 0, ig_y = 0;
    block_q8 *qa = lfm_gpu_alloc_host((size_t)MAX_TOK * NB * sizeof(block_q8), 64, &ig_qa);
    uint16_t *ha = lfm_gpu_alloc_host((size_t)MAX_TOK * K * sizeof(uint16_t), 64, &ig_ha);
    float *y = lfm_gpu_alloc_host((size_t)MAX_TOK * R * sizeof(float), 64, &ig_y);
    memset(qa, 1, (size_t)MAX_TOK * NB * sizeof(block_q8));
    for (int i = 0; i < MAX_TOK * K; i++) ha[i] = lf_f32_to_f16(0.01f * (float)(i & 31));
    printf("GPU XMX DPAS (4096x4096):\n");
    {   /* Warm GPU clocks before timing the first kernel family */
        size_t qs_w, d_w;
        qtype_rp_strides(GT_Q8_0, NB, &qs_w, &d_w);
        int ig0 = 0, ig1 = 0;
        uint8_t *wqs = lfm_gpu_alloc_host((size_t)(R / 8) * qs_w, 64, &ig0);
        uint16_t *wd = lfm_gpu_alloc_host((size_t)(R / 8) * d_w * sizeof(uint16_t), 64, &ig1);
        memset(wqs, 0x01, (size_t)(R / 8) * qs_w);
        memset(wd, 0x3c, (size_t)(R / 8) * d_w * sizeof(uint16_t));
        qmat qw = { .qs = wqs, .d = wd, .in = K, .out = R, .type = GT_Q8_0 };
        mm_task tw = { .m = &qw, .y = y, .ld = R };
        for (int r = 0; r < 10; r++) lfm_gpu_mm(g, &tw, 1, qa, NB, 512);
        lfm_gpu_free_host(wqs, ig0);
        lfm_gpu_free_host(wd, ig1);
    }
    for (int ti = 0; ti < 4; ti++) {
        int tp = types[ti];
        size_t qs_b, d_u16;
        qtype_rp_strides(tp, NB, &qs_b, &d_u16);
        int ig_qs = 0, ig_d = 0, ig_fp16 = 0;
        uint8_t *rqs = lfm_gpu_alloc_host((size_t)(R / 8) * qs_b, 64, &ig_qs);
        uint16_t *rd = lfm_gpu_alloc_host((size_t)(R / 8) * d_u16 * sizeof(uint16_t), 64, &ig_d);
        uint32_t *fp16_b = lfm_gpu_alloc_host((size_t)R * K / 2 * sizeof(uint32_t), 64, &ig_fp16);
        memset(rqs, 0x5a, (size_t)(R / 8) * qs_b);
        memset(rd, 0x3c, (size_t)(R / 8) * d_u16 * sizeof(uint16_t));
        memset(fp16_b, 0x3c, (size_t)R * K / 2 * sizeof(uint32_t));
        qmat qm = { .qs = rqs, .d = rd, .fp16_b = fp16_b, .in = K, .out = R, .type = tp };
        mm_task task = { .m = &qm, .y = y, .ld = R };
        const int n_q8[7] = { 1, 8, 32, 64, 128, 256, 512 };
        for (int k = 0; k < 7; k++) {
            lfm_gpu_mm(g, &task, 1, qa, NB, n_q8[k]);
            double best = 1e9;
            for (int r = 0; r < 5; r++) {
                double t0 = now();
                lfm_gpu_mm(g, &task, 1, qa, NB, n_q8[k]);
                double dt = now() - t0;
                if (dt < best) best = dt;
            }
            double wbytes = (double)(R / 8) * ((double)qs_b + (double)d_u16 * 2.0);
            double gf = 2.0 * (double)R * K * n_q8[k] / best / 1e9;
            printf("  %s xmx_q8  n=%3d: %6.2f GB/s | %6.1f GFLOP/s  (%.3f ms)\n",
                   names[ti], n_q8[k], wbytes / best / 1e9, gf, best * 1e3);
        }
        const int n_f16[4] = { 64, 128, 256, 512 };
        for (int k = 0; k < 4; k++) {
            lfm_gpu_mm_f16(g, &task, 1, ha, K, n_f16[k]);
            double best = 1e9;
            for (int r = 0; r < 5; r++) {
                double t0 = now();
                lfm_gpu_mm_f16(g, &task, 1, ha, K, n_f16[k]);
                double dt = now() - t0;
                if (dt < best) best = dt;
            }
            double gf = 2.0 * (double)R * K * n_f16[k] / best / 1e9;
            printf("  %s xmx_f16 n=%3d: %6.2f GB/s | %6.1f GFLOP/s  (%.3f ms)\n",
                   names[ti], n_f16[k], (double)R * K * 2.0 / best / 1e9, gf, best * 1e3);
        }
        lfm_gpu_free_host(rqs, ig_qs);
        lfm_gpu_free_host(rd, ig_d);
        lfm_gpu_free_host(fp16_b, ig_fp16);
    }
    /* Fused Q4_0 gate+up+act parity & speed vs unfused mm(2)+act_mul_quant (Qwen3.5-9B shape: K=4096, FF=12288) */
    {
        enum { GK = 4096, GFF = 12288, GNB = GK / 32, GNT = 512 };
        int ig0 = 0, ig1 = 0, ig2 = 0, ig3 = 0, ig4 = 0, ig5 = 0, ig6 = 0, ig7 = 0;
        size_t qs_b = (size_t)(GFF / 8) * GNB * 128;
        size_t d_b  = (size_t)(GFF / 8) * GNB * 8 * sizeof(uint16_t);
        uint8_t  *gqs = lfm_gpu_alloc_host(qs_b, 64, &ig0);
        uint16_t *gd  = lfm_gpu_alloc_host(d_b,  64, &ig1);
        uint8_t  *uqs = lfm_gpu_alloc_host(qs_b, 64, &ig2);
        uint16_t *ud  = lfm_gpu_alloc_host(d_b,  64, &ig3);
        float *yb0 = lfm_gpu_alloc_host((size_t)GNT * GFF * sizeof(float), 64, &ig4);
        float *yb1 = lfm_gpu_alloc_host((size_t)GNT * GFF * sizeof(float), 64, &ig5);
        block_q8 *qa_in  = lfm_gpu_alloc_host((size_t)GNT * GNB * sizeof(block_q8), 64, &ig6);
        block_q8 *qa_out = lfm_gpu_alloc_host((size_t)GNT * (GFF / 32) * sizeof(block_q8), 64, &ig7);
        memset(gqs, 0x5a, qs_b); memset(gd, 0x3c, d_b);
        memset(uqs, 0x37, qs_b); memset(ud, 0x38, d_b);
        memset(qa_in, 1, (size_t)GNT * GNB * sizeof(block_q8));

        /* Parity check at n=70 (tests partial WG + both SiLU=0 and GELU=1) */
        qmat mg = { .qs = gqs, .d = gd, .in = GK, .out = GFF, .type = GT_Q4_0 };
        qmat mu = { .qs = uqs, .d = ud, .in = GK, .out = GFF, .type = GT_Q4_0 };
        mm_task t2[2] = { { &mg, yb0, GFF }, { &mu, yb1, GFF } };
        block_q8 *qa_ref = malloc((size_t)70 * (GFF / 32) * sizeof(block_q8));
        for (int act = 0; act <= 1; act++) {
            lfm_gpu_mm_async(g, t2, 2, qa_in, GNB, 70);
            lfm_gpu_act_mul_quant(g, yb0, GFF, yb1, GFF, qa_out, GFF / 32, 70, GFF, act);
            lfm_gpu_sync(g);
            memcpy(qa_ref, qa_out, (size_t)70 * (GFF / 32) * sizeof(block_q8));

            lfm_gpu_gemm_q4_gate_up_act_async(g, gqs, gd, uqs, ud, qa_in, GNB, yb0, GFF, 70, GK, GFF, act);
            lfm_gpu_quant(g, yb0, GFF, qa_out, GFF / 32, 70, GFF);
            lfm_gpu_sync(g);
            double max_diff = 0.0;
            for (int t = 0; t < 70; t++) {
                for (int b = 0; b < GFF / 32; b++) {
                    const block_q8 *r = &qa_ref[t * (GFF / 32) + b];
                    const block_q8 *got = &qa_out[t * (GFF / 32) + b];
                    for (int j = 0; j < 32; j++) {
                        double d = fabs((double)(got->d * got->qs[j]) - (double)(r->d * r->qs[j]));
                        if (d > max_diff) max_diff = d;
                    }
                }
            }
            printf("  Q4_0 gate+up+act parity (n=70, act=%d): max_diff=%.3e\n", act, max_diff);
        }
        free(qa_ref);

        const int nts[3] = { 32, 64, 512 };
        for (int ni = 0; ni < 3; ni++) {
            int nt = nts[ni];
            lfm_gpu_mm_async(g, t2, 2, qa_in, GNB, nt);
            lfm_gpu_act_mul_quant(g, yb0, GFF, yb1, GFF, qa_out, GFF / 32, nt, GFF, 0);
            lfm_gpu_sync(g);
            double best_u = 1e9;
            for (int r = 0; r < 5; r++) {
                double t0 = now();
                lfm_gpu_mm_async(g, t2, 2, qa_in, GNB, nt);
                lfm_gpu_act_mul_quant(g, yb0, GFF, yb1, GFF, qa_out, GFF / 32, nt, GFF, 0);
                lfm_gpu_sync(g);
                double dt = now() - t0;
                if (dt < best_u) best_u = dt;
            }
            lfm_gpu_gemm_q4_gate_up_act_async(g, gqs, gd, uqs, ud, qa_in, GNB, yb0, GFF, nt, GK, GFF, 0);
            lfm_gpu_quant(g, yb0, GFF, qa_out, GFF / 32, nt, GFF);
            lfm_gpu_sync(g);
            double best_f = 1e9;
            for (int r = 0; r < 5; r++) {
                double t0 = now();
                lfm_gpu_gemm_q4_gate_up_act_async(g, gqs, gd, uqs, ud, qa_in, GNB, yb0, GFF, nt, GK, GFF, 0);
                lfm_gpu_quant(g, yb0, GFF, qa_out, GFF / 32, nt, GFF);
                lfm_gpu_sync(g);
                double dt = now() - t0;
                if (dt < best_f) best_f = dt;
            }
            printf("  FFN Q4_0 (K=%d,FF=%d,n=%3d): unfused=%.3f ms vs fused=%.3f ms (%.2fx)\n",
                   GK, GFF, nt, best_u * 1e3, best_f * 1e3, best_u / best_f);
        }
        lfm_gpu_free_host(gqs, ig0); lfm_gpu_free_host(gd, ig1);
        lfm_gpu_free_host(uqs, ig2); lfm_gpu_free_host(ud, ig3);
        lfm_gpu_free_host(yb0, ig4); lfm_gpu_free_host(yb1, ig5);
        lfm_gpu_free_host(qa_in, ig6); lfm_gpu_free_host(qa_out, ig7);
    }
    lfm_gpu_free_host(qa, ig_qa);
    lfm_gpu_free_host(ha, ig_ha);
    lfm_gpu_free_host(y, ig_y);
    lfm_gpu_free(g);
}

static void bench_gdn_gpu(void) {
    if (!lfm_gpu_available()) return;
    lfm_gpu *g = lfm_gpu_new();
    if (!g) return;
    enum { HK = 16, HV = 32, S = 128, MAXT = 128 };
    int ig[8] = {0};
    float *q   = lfm_gpu_alloc_host((size_t)MAXT * HK * S * 4, 64, &ig[0]);
    float *k   = lfm_gpu_alloc_host((size_t)MAXT * HK * S * 4, 64, &ig[1]);
    float *v   = lfm_gpu_alloc_host((size_t)MAXT * HV * S * 4, 64, &ig[2]);
    float *dec = lfm_gpu_alloc_host((size_t)MAXT * HV * 4,     64, &ig[3]);
    float *bet = lfm_gpu_alloc_host((size_t)MAXT * HV * 4,     64, &ig[4]);
    float *st_gpu = lfm_gpu_alloc_host((size_t)HV * S * S * 4, 64, &ig[5]);
    float *out_g  = lfm_gpu_alloc_host((size_t)MAXT * HV * S * 4, 64, &ig[6]);
    float *st_cpu = aligned_alloc(64, (size_t)HV * S * S * 4);
    float *out_c  = aligned_alloc(64, (size_t)MAXT * HV * S * 4);
    float *dec_log = aligned_alloc(64, (size_t)MAXT * HV * 4);
    float *q_unsc  = aligned_alloc(64, (size_t)MAXT * HK * S * 4);
    const float qsc = 1.0f / sqrtf((float)S);
    for (int i = 0; i < MAXT * HK * S; i++) {
        q_unsc[i] = 0.05f * ((i % 19) - 9);
        q[i] = q_unsc[i] * qsc;
        k[i] = 0.05f * ((i % 17) - 8);
    }
    for (int i = 0; i < MAXT * HV * S; i++) v[i] = 0.05f * ((i % 23) - 11);
    for (int i = 0; i < MAXT * HV; i++) { dec_log[i] = -0.05f; dec[i] = expf(-0.05f); bet[i] = 0.3f; }

    /* Parity check n=8 vs CPU reference */
    memset(st_cpu, 0, (size_t)HV * S * S * 4);
    memset(st_gpu, 0, (size_t)HV * S * S * 4);
    pool *p = pool_create(pool_default_threads(), 1);
    gdn_bench_t cg = { HK, HV, S, 8, 1, q_unsc, k, v, dec_log, bet, st_cpu, out_c };
    pool_run(p, gdn_bench_job, &cg);
    pool_destroy(p);
    if (lfm_gpu_gdn_recurrence(g, q, HK * S, k, HK * S, v, HV * S, dec, bet,
                               st_gpu, out_g, HV * S, 8, HK, HV, S) != 0 ||
        lfm_gpu_sync(g) != 0) {
        fprintf(stderr, "FAIL: lfm_gpu_gdn_recurrence failed\n");
        exit(1);
    }
    double max_o = 0.0, max_s = 0.0;
    for (int i = 0; i < 8 * HV * S; i++) {
        double d = fabs((double)out_g[i] - (double)out_c[i]);
        if (d > max_o) max_o = d;
    }
    for (int i = 0; i < HV * S * S; i++) {
        double d = fabs((double)st_gpu[i] - (double)st_cpu[i]);
        if (d > max_s) max_s = d;
    }
    printf("GDN GPU recurrence (Hk=%d Hv=%d S=%d): parity max_out=%.2e max_state=%.2e\n",
           HK, HV, S, max_o, max_s);
    if (max_o > 1e-4 || max_s > 1e-4) {
        fprintf(stderr, "FAIL: GDN GPU parity mismatch!\n");
        exit(1);
    }

    const int nts[2] = { 1, 128 };
    for (int ni = 0; ni < 2; ni++) {
        int nt = nts[ni];
        lfm_gpu_gdn_recurrence(g, q, HK * S, k, HK * S, v, HV * S, dec, bet,
                               st_gpu, out_g, HV * S, nt, HK, HV, S);
        lfm_gpu_sync(g);
        double best = 1e9;
        for (int r = 0; r < 10; r++) {
            double t0 = now();
            lfm_gpu_gdn_recurrence(g, q, HK * S, k, HK * S, v, HV * S, dec, bet,
                                   st_gpu, out_g, HV * S, nt, HK, HV, S);
            lfm_gpu_sync(g);
            double dt = now() - t0;
            if (dt < best) best = dt;
        }
        double bytes = (double)HV * S * S * 4.0 * 2.0;
        printf("  n=%3d gpu : %7.2f us/layer (%5.2f ms x24) | %6.1f GB/s\n",
               nt, best * 1e6, best * 24.0 * 1e3, bytes / best / 1e9);
    }
    lfm_gpu_free_host(q, ig[0]); lfm_gpu_free_host(k, ig[1]); lfm_gpu_free_host(v, ig[2]);
    lfm_gpu_free_host(dec, ig[3]); lfm_gpu_free_host(bet, ig[4]);
    lfm_gpu_free_host(st_gpu, ig[5]); lfm_gpu_free_host(out_g, ig[6]);
    free(st_cpu); free(out_c); free(dec_log); free(q_unsc);
    lfm_gpu_free(g);
}

int main(void) {
    printf("lfmx kernel micro-benchmarks (cpus online: %ld, default fast: %d)\n", sysconf(_SC_NPROCESSORS_ONLN), pool_default_threads());
    bench_bandwidth(); bench_dot_cached(); bench_dot_stream(); bench_q6k_row(); bench_q6k_stream();
    bench_gdn_cpu(); bench_gdn_gpu(); bench_head_q4_q8(); bench_new_cpu_kernels(); bench_act_cpu(); bench_gpu_xmx(); bench_barrier();
    return 0;
}
