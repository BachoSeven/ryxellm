/* Micro-benchmarks: memory read bandwidth, Q4_0 dot kernels (cache-resident and streaming),
 * Q6_K head row cost, and fork-join barrier latency. Numbers describe THIS machine only. */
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

/* ---- memory read bandwidth ---- */
typedef struct { const float *buf; size_t n; double *res; } bw_t;
static void bw_job(void *c, int tid, int nt) {
    bw_t *b = c; size_t chunk = b->n / (size_t)nt, lo = chunk * (size_t)tid;
    __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
    for (size_t i = lo; i + 32 <= lo + chunk; i += 32) {
        a0 = _mm256_add_ps(a0, _mm256_load_ps(b->buf + i));      a1 = _mm256_add_ps(a1, _mm256_load_ps(b->buf + i + 8));
        a2 = _mm256_add_ps(a2, _mm256_load_ps(b->buf + i + 16)); a3 = _mm256_add_ps(a3, _mm256_load_ps(b->buf + i + 24));
    }
    float t[8]; _mm256_storeu_ps(t, _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
    b->res[tid] = t[0] + t[7];
}
static void bench_bandwidth(void) {
    size_t n = (size_t)512 << 20 >> 2;   /* 512 MiB of floats: larger than the L3 here */
    float *buf = aligned_alloc(64, n * 4); memset(buf, 1, n * 4);
    for (int nt = 1; nt <= 2; nt++) {
        pool *p = pool_create(nt, 0); double res[8] = { 0 }; bw_t b = { buf, n, res };
        pool_run(p, bw_job, &b);
        double best = 1e9;
        for (int r = 0; r < 5; r++) { double t0 = now(); pool_run(p, bw_job, &b); double dt = now() - t0; if (dt < best) best = dt; }
        printf("  read bandwidth, %d thread(s): %6.2f GB/s\n", nt, (double)n * 4 / best / 1e9);
        pool_destroy(p);
    }
    free(buf);
}

/* ---- Q4_0 dot ---- */
static void fill(block_q4_0 *w, size_t nb, block_q8 *a, int na) {
    uint64_t s = 88172645463325252ull;
    for (size_t i = 0; i < nb; i++) { w[i].d = lf_f32_to_f16(0.01f); for (int j = 0; j < 16; j++) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; w[i].qs[j] = (uint8_t)s; } }
    for (int i = 0; i < na; i++) { a[i].d = 0.02f; for (int j = 0; j < QK; j++) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; a[i].qs[j] = (int8_t)s; } }
}
static void bench_dot_cached(void) {
    enum { NB = 64 };                          /* one 2048-wide row */
    block_q4_0 *w = aligned_alloc(64, 4096); block_q8 *a = aligned_alloc(64, 4096);
    fill(w, NB, a, NB);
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
    {   /* 4 rows, L1-resident: 4 x 1152 B of weights */
        block_q4_0 *w4 = aligned_alloc(64, 8192); fill(w4, 4 * NB, a, NB);
        const int iters = 1000000; float acc = 0, o[4]; dot4_q4_fn f4 = quant_pick_q4_kernel4(); double t0 = now();
        for (int r = 0; r < iters; r++) { f4(NB, w4, NB, a, o); acc += o[0] + o[3]; a[r & 7].qs[0] ^= 1; }
        double dt = now() - t0; sink = acc;
        printf("  q4_0 dot x4, L1-resident rows:    best  %7.1f ns/row  %6.2f GB/s weights  %6.2f GMAC/s\n",
               dt / iters / 4 * 1e9, (double)iters * 4 * NB * 18 / dt / 1e9, (double)iters * 4 * 2048 / dt / 1e9);
        free(w4);
    }
    free(w); free(a);
}

typedef struct { const block_q4_0 *w; const block_q8 *a; size_t rows; int nb; dot_q4_fn f; dot4_q4_fn f4; float *out; } st_t;
static void stream_job(void *c, int tid, int nt) {
    st_t *s = c; size_t per = s->rows / (size_t)nt, lo = per * (size_t)tid; float acc = 0;
    if (s->f4) {
        for (size_t r = lo; r + 4 <= lo + per; r += 4) { float o[4]; s->f4(s->nb, s->w + r * (size_t)s->nb, s->nb, s->a, o); acc += o[0] + o[1] + o[2] + o[3]; }
    } else {
        for (size_t r = lo; r < lo + per; r++) acc += s->f(s->nb, s->w + r * (size_t)s->nb, s->a);
    }
    s->out[tid] = acc;
}
static void bench_dot_stream(void) {
    const int nb = 64; const size_t rows = 100000;                    /* 100000 rows x 1152 B = 110 MB */
    block_q4_0 *w = aligned_alloc(64, rows * nb * sizeof(block_q4_0) + 64); block_q8 *a = aligned_alloc(64, 4096);
    fill(w, rows * nb, a, nb);
    for (int variant = 0; variant < 2; variant++)
    for (int nt = 1; nt <= 2; nt++) {
        pool *p = pool_create(nt, 0); float out[8];
        st_t s = { w, a, rows, nb, quant_pick_q4_kernel(NULL), variant ? quant_pick_q4_kernel4() : NULL, out };
        const char *nm; quant_pick_q4_kernel(&nm);
        pool_run(p, stream_job, &s);
        double best = 1e9;
        for (int r = 0; r < 5; r++) { double t0 = now(); pool_run(p, stream_job, &s); double dt = now() - t0; if (dt < best) best = dt; }
        printf("  q4_0 matvec streaming 110 MB (%s, %s), %d thread(s): %6.2f GB/s weights  (%.2f ms)\n", nm, variant ? "4-row" : "1-row", nt, (double)rows * nb * 18 / best / 1e9, best * 1e3);
        pool_destroy(p);
    }
    free(w); free(a);
}

static void bench_q6k_row(void) {
    enum { E = 2048 }; block_q6_K *b = aligned_alloc(64, 4096); float *y = aligned_alloc(64, E * 4), *x = aligned_alloc(64, E * 4);
    memset(b, 0x5a, 8 * sizeof *b); for (int i = 0; i < 8; i++) { b[i].d = lf_f32_to_f16(0.01f); for (int j = 0; j < 16; j++) b[i].sc[j] = (int8_t)(j - 8); }
    for (int i = 0; i < E; i++) x[i] = 0.001f * (float)i;
    const int iters = 100000; float acc = 0; double t0 = now();
    for (int r = 0; r < iters; r++) { dequant_row_q6_K(b, y, E); acc += dot_f32(x, y, E); }
    double dt = now() - t0; sink = acc;
    double per_row = dt / iters;
    printf("  q6_K head row (dequant+dot, E=2048): %.0f ns/row  -> 128000 rows = %.1f ms single-thread\n", per_row * 1e9, per_row * 128000 * 1e3);
    free(b); free(y); free(x);
}

static void empty(void *c, int tid, int nt) { (void)c; (void)tid; (void)nt; }
static void bench_barrier(void) {
    for (int nt = 1; nt <= 2; nt++) {
        pool *p = pool_create(nt, 0); const int iters = 200000;
        for (int i = 0; i < 1000; i++) pool_run(p, empty, NULL);
        double t0 = now(); for (int i = 0; i < iters; i++) pool_run(p, empty, NULL);
        printf("  fork-join round trip, %d thread(s): %.2f us\n", nt, (now() - t0) / iters * 1e6);
        pool_destroy(p);
    }
}

int main(void) {
    printf("lfmx kernel micro-benchmarks (cpus online: %ld)\n", sysconf(_SC_NPROCESSORS_ONLN));
    bench_bandwidth(); bench_dot_cached(); bench_dot_stream(); bench_q6k_row(); bench_barrier();
    return 0;
}
