#define _GNU_SOURCE
#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "gpu.h"
#include "model.h"
#include "pool.h"
#include "quant.h"

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

static double median_double(double *v, int n) {
    qsort(v, (size_t)n, sizeof(double), cmp_double);
    if (n % 2 == 1) return v[n / 2];
    return 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

typedef struct {
    const uint8_t *buf;
    size_t         nbytes;
    uint64_t       sink[64];
} cpu_bw_ctx;

static void cpu_bw_worker(void *arg, int tid, int nt) {
    cpu_bw_ctx *ctx = (cpu_bw_ctx *)arg;
    size_t vecs = ctx->nbytes / 32;
    int lo, hi;
    pool_range((int)vecs, tid, nt, 4, &lo, &hi);
    const __m256i *p = (const __m256i *)ctx->buf + lo;
    size_t count = (size_t)(hi - lo);

    __m256i a0 = _mm256_setzero_si256();
    __m256i a1 = _mm256_setzero_si256();
    __m256i a2 = _mm256_setzero_si256();
    __m256i a3 = _mm256_setzero_si256();
    size_t i = 0;
    for (; i + 4 <= count; i += 4) {
        a0 = _mm256_add_epi64(a0, _mm256_load_si256(p + i + 0));
        a1 = _mm256_add_epi64(a1, _mm256_load_si256(p + i + 1));
        a2 = _mm256_add_epi64(a2, _mm256_load_si256(p + i + 2));
        a3 = _mm256_add_epi64(a3, _mm256_load_si256(p + i + 3));
    }
    for (; i < count; i++) {
        a0 = _mm256_add_epi64(a0, _mm256_load_si256(p + i));
    }
    __m256i sum = _mm256_add_epi64(_mm256_add_epi64(a0, a1), _mm256_add_epi64(a2, a3));
    uint64_t lanes[4];
    _mm256_storeu_si256((__m256i *)lanes, sum);
    ctx->sink[tid] = lanes[0] + lanes[1] + lanes[2] + lanes[3];
}

static double bench_cpu_read_bw(int nthreads, size_t nbytes, int runs) {
    uint8_t *buf = aligned_alloc(64, nbytes);
    if (!buf) {
        fprintf(stderr, "aligned_alloc(%zu) failed\n", nbytes);
        exit(1);
    }
    /* Touch every page to fault in physical memory before timing */
    for (size_t i = 0; i < nbytes; i += 4096) {
        buf[i] = (uint8_t)(i >> 12);
    }

    pool *p = pool_create(nthreads, 1);
    if (!p) {
        fprintf(stderr, "pool_create(%d) failed\n", nthreads);
        exit(1);
    }

    cpu_bw_ctx ctx = { .buf = buf, .nbytes = nbytes };
    /* Warmup */
    pool_run(p, cpu_bw_worker, &ctx);

    double *bws = malloc((size_t)runs * sizeof(double));
    volatile uint64_t guard = 0;
    for (int r = 0; r < runs; r++) {
        double t0 = now_sec();
        pool_run(p, cpu_bw_worker, &ctx);
        double dt = now_sec() - t0;
        for (int t = 0; t < nthreads; t++) guard += ctx.sink[t];
        bws[r] = ((double)nbytes / 1e9) / dt;
    }
    (void)guard;
    double med = median_double(bws, runs);

    printf("CPU Read BW (-t %d, %.0f MiB, %d runs):", nthreads, (double)nbytes / (1024.0 * 1024.0), runs);
    for (int r = 0; r < runs; r++) printf(" %.2f", bws[r]);
    printf(" | median = %.2f GB/s\n", med);

    free(bws);
    pool_destroy(p);
    free(buf);
    return med;
}

static double bench_gpu_q8_f16_xmx(int M, int N, int K, int runs) {
    if (!xellm_gpu_available()) {
        fprintf(stderr, "GPU not available\n");
        return 0.0;
    }
    xellm_gpu *g = xellm_gpu_new();
    if (!g) {
        fprintf(stderr, "xellm_gpu_new failed\n");
        return 0.0;
    }

    int ig_qs = 0, ig_d = 0, ig_ha = 0, ig_y = 0;
    size_t qs_bytes = (size_t)N * (size_t)K;
    size_t d_bytes  = (size_t)N * (size_t)(K / QK) * sizeof(uint16_t);
    size_t ha_bytes = (size_t)M * (size_t)K * sizeof(uint16_t);
    size_t y_bytes  = (size_t)M * (size_t)N * sizeof(float);

    uint8_t  *qs = xellm_gpu_alloc_host(qs_bytes, 64, &ig_qs);
    uint16_t *d  = xellm_gpu_alloc_host(d_bytes,  64, &ig_d);
    uint16_t *ha = xellm_gpu_alloc_host(ha_bytes, 64, &ig_ha);
    float    *y  = xellm_gpu_alloc_host(y_bytes,  64, &ig_y);
    if (!qs || !d || !ha || !y) {
        fprintf(stderr, "xellm_gpu_alloc_host failed\n");
        exit(1);
    }
    memset(qs, 1, qs_bytes);
    for (size_t i = 0; i < d_bytes / 2; i++) d[i] = 0x3800; /* 0.5 in fp16 */
    for (size_t i = 0; i < ha_bytes / 2; i++) ha[i] = 0x3800;
    memset(y, 0, y_bytes);

    qmat m = { .qs = qs, .d = d, .in = K, .out = N, .type = GT_Q8_0 };
    mm_task task = { .m = &m, .y = y, .ld = N };

    /* Warmup */
    for (int w = 0; w < 2; w++) {
        if (xellm_gpu_mm_q_f16(g, &task, 1, ha, K, M) != 0) {
            fprintf(stderr, "xellm_gpu_mm_q_f16 warmup failed\n");
            exit(1);
        }
    }

    double flops = 2.0 * (double)M * (double)N * (double)K;
    double *tflops = malloc((size_t)runs * sizeof(double));
    for (int r = 0; r < runs; r++) {
        double t0 = now_sec();
        if (xellm_gpu_mm_q_f16(g, &task, 1, ha, K, M) != 0) {
            fprintf(stderr, "xellm_gpu_mm_q_f16 failed\n");
            exit(1);
        }
        double dt = now_sec() - t0;
        tflops[r] = (flops / 1e12) / dt;
    }
    double med = median_double(tflops, runs);

    printf("GPU XMX Q8xF16 GEMM (M=%d, N=%d, K=%d, %d runs):", M, N, K, runs);
    for (int r = 0; r < runs; r++) printf(" %.2f", tflops[r]);
    printf(" | median = %.2f TFLOPS\n", med);

    free(tflops);
    xellm_gpu_free_host(qs, ig_qs);
    xellm_gpu_free_host(d, ig_d);
    xellm_gpu_free_host(ha, ig_ha);
    xellm_gpu_free_host(y, ig_y);
    xellm_gpu_free(g);
    return med;
}

int main(void) {
    const int runs = 7;
    double bw_gbs = bench_cpu_read_bw(8, 256ULL * 1024 * 1024, runs);
    double xmx_tflops = bench_gpu_q8_f16_xmx(512, 4096, 4096, runs);

    double b1_tok_s = bw_gbs / 2.659;
    double b2_mtp_tok_s = (bw_gbs / 3.76) * 1.70;
    double pp_tok_s = (xmx_tflops * 1000.0) / 6.4;

    printf("\n--- Qwen4-35B-A3B-UD-IQ4_XS Theoretical Ceilings ---\n");
    printf("  B=1 decode (2.659 GB/tok @ %.2f GB/s):      %.2f tok/s\n", bw_gbs, b1_tok_s);
    printf("  B=2 NextN MTP (3.76 GB/rnd @ 70%% acc):       %.2f tok/s\n", b2_mtp_tok_s);
    printf("  pp compute ceiling (~6.4 GFLOP/tok @ %.2f TFLOPS): %.1f tok/s\n", xmx_tflops, pp_tok_s);
    return 0;
}
