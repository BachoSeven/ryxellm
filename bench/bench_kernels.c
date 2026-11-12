/* Micro-benchmarks: memory read bandwidth, Q4_0 dot kernels (cache-resident and streaming),
 * repacked 8-row Q4_0 kernels, Q6_K head row cost, and fork-join barrier latency. */
#define _GNU_SOURCE
#include "quant.h"
#include "pool.h"
#include <immintrin.h>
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

int main(void) {
    printf("lfmx kernel micro-benchmarks (cpus online: %ld, default fast: %d)\n", sysconf(_SC_NPROCESSORS_ONLN), pool_default_threads());
    bench_bandwidth(); bench_dot_cached(); bench_dot_stream(); bench_q6k_row(); bench_q6k_stream(); bench_barrier();
    return 0;
}
