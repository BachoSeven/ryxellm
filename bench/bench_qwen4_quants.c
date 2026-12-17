/* Micro-benchmark for Qwen4-35B-A3B-UD-IQ4_XS kernels:
 *   - IQ4_XS [512 x 2048] (MoE gate/up shape)
 *   - Q4_K   [2048 x 512] (MoE down shape)
 * Measures CPU direct-mmap (dot4_*_q8) + repacked (dot16_*) in GB/s (% of 74.79 GB/s)
 * and GPU XMX (M = 8, 16, 64, 512) in GB/s & TFLOPS (% of 4.89 TFLOPS), median of 7 runs. */
#define _GNU_SOURCE
#include "quant.h"
#include "gpu.h"
#include "model.h"
#include "pool.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define CPU_BW_CEIL_GBS   74.79
#define GPU_XMX_CEIL_TF   4.89
#define N_RUNS            7

static double now_sec(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da > db) - (da < db);
}

static double median_of(double *v, int n) {
    qsort(v, (size_t)n, sizeof(double), cmp_double);
    return v[n / 2];
}

typedef struct {
    int type;
    int repacked;
    int in, out, n_bank;
    size_t raw_bytes, qs_bytes, d_bytes;
    const uint8_t *raw;
    const uint8_t *rqs;
    const uint16_t *rd;
    const block_q8 *qa;
    float *y;
    pool *p;
} cpu_job_t;

static void cpu_bench_job(void *arg, int tid, int nt) {
    (void)tid; (void)nt;
    cpu_job_t *j = arg;
    const int nb = j->in / QK;
    const int total_g = j->n_bank * (j->out / 16);
    int lo, hi;
    while (pool_next_guided(j->p, total_g, 8, 1, &lo, &hi)) {
        for (int g = lo; g < hi; g++) {
            int bi = g / (j->out / 16);
            int r = (g % (j->out / 16)) * 16;
            if (!j->repacked) {
                const uint8_t *w = j->raw + (size_t)bi * j->raw_bytes;
                float *yo = j->y + (size_t)r;
                if (j->type == GT_IQ4_XS) {
                    const block_iq4_xs *wp = (const block_iq4_xs *)w + (size_t)r * (nb / 8);
                    for (int k = 0; k < 16; k += 4)
                        dot4_iq4_xs_q8(nb, wp + (size_t)k * (nb / 8), nb, j->qa, yo + k);
                } else {
                    const block_q4_K *wp = (const block_q4_K *)w + (size_t)r * (nb / 8);
                    for (int k = 0; k < 16; k += 4)
                        dot4_q4_K_q8(nb, wp + (size_t)k * (nb / 8), nb, j->qa, yo + k);
                }
            } else {
                int rg = r >> 3;
                const uint8_t *wqs = j->rqs + (size_t)bi * j->qs_bytes + (size_t)rg * nb * 128;
                size_t d_stride = (j->type == GT_Q4_K) ? (size_t)nb * 16 : (size_t)nb * 8;
                const uint16_t *wd = j->rd + (size_t)bi * j->d_bytes + (size_t)rg * d_stride;
                if (j->type == GT_IQ4_XS)
                    dot16_iq4_nl(nb, wqs, wd, wqs + (size_t)nb * 128, wd + d_stride, j->qa, j->y + r);
                else
                    dot16_q4_1(nb, wqs, wd, wqs + (size_t)nb * 128, wd + d_stride, j->qa, j->y + r);
            }
        }
    }
}

static void run_cpu_bench(pool *p, int type, const char *name, int out, int in) {
    const int nb = in / QK, nb_k = in / 256;
    const size_t blk_b = (type == GT_IQ4_XS) ? sizeof(block_iq4_xs) : sizeof(block_q4_K);
    const size_t raw_bytes = (size_t)out * nb_k * blk_b;
    const int n_bank = (int)((48ULL << 20) / raw_bytes) + 1; /* > 48 MiB to stream from DRAM */
    const size_t qs_bytes = (size_t)(out / 8) * nb * 128;
    const size_t d_u16 = (size_t)(out / 8) * nb * (type == GT_Q4_K ? 16 : 8);

    uint8_t *raw = aligned_alloc(64, (size_t)n_bank * raw_bytes);
    uint8_t *rqs = aligned_alloc(64, (size_t)n_bank * qs_bytes);
    uint16_t *rd = aligned_alloc(64, (size_t)n_bank * d_u16 * sizeof(uint16_t));
    block_q8 *qa = aligned_alloc(64, (size_t)nb * sizeof(block_q8));
    float *y = aligned_alloc(64, (size_t)out * sizeof(float));
    memset(raw, 0x3A, (size_t)n_bank * raw_bytes);
    for (int b = 0; b < nb; b++) {
        qa[b].d = 0.05f; qa[b].sigma = 32;
        for (int i = 0; i < QK; i++) qa[b].qs[i] = (int8_t)((i & 7) - 3);
    }
    for (int bi = 0; bi < n_bank; bi++) {
        if (type == GT_IQ4_XS)
            repack_iq4_xs((const block_iq4_xs *)(raw + (size_t)bi * raw_bytes), nb, out,
                          rqs + (size_t)bi * qs_bytes, rd + (size_t)bi * d_u16);
        else
            repack_q4_K((const block_q4_K *)(raw + (size_t)bi * raw_bytes), nb, out,
                        rqs + (size_t)bi * qs_bytes, rd + (size_t)bi * d_u16);
    }

    for (int repacked = 0; repacked <= 1; repacked++) {
        cpu_job_t job = {
            .type = type, .repacked = repacked, .in = in, .out = out, .n_bank = n_bank,
            .raw_bytes = raw_bytes, .qs_bytes = qs_bytes, .d_bytes = d_u16,
            .raw = raw, .rqs = rqs, .rd = rd, .qa = qa, .y = y, .p = p
        };
        pool_run(p, cpu_bench_job, &job); /* warmup */
        double times[N_RUNS];
        for (int r = 0; r < N_RUNS; r++) {
            double t0 = now_sec();
            pool_run(p, cpu_bench_job, &job);
            times[r] = now_sec() - t0;
        }
        double dt = median_of(times, N_RUNS);
        double bytes = (double)n_bank * (repacked ? (double)(qs_bytes + d_u16 * 2) : (double)raw_bytes);
        double gbs = bytes / dt / 1e9;
        printf("CPU %-6s [%4d x %4d] %-11s: %6.2f GB/s (%5.1f%% of %.2f GB/s)\n",
               name, out, in, repacked ? "repacked" : "direct-mmap",
               gbs, 100.0 * gbs / CPU_BW_CEIL_GBS, CPU_BW_CEIL_GBS);
    }
    free(raw); free(rqs); free(rd); free(qa); free(y);
}

static void run_gpu_bench(xellm_gpu *g, int type, const char *name, int out, int in) {
    const int nb = in / QK, nb_k = in / 256;
    const int n_tasks = 4; /* 4-task batch keeps all Xe cores busy while measuring per-matrix shape */
    const size_t blk_b = (type == GT_IQ4_XS) ? sizeof(block_iq4_xs) : sizeof(block_q4_K);
    const size_t raw_bytes = (size_t)out * nb_k * blk_b;
    const size_t qs_bytes = (size_t)((out + 7) / 8) * nb * 128;
    const size_t d_u16 = (size_t)((out + 7) / 8) * nb * (type == GT_Q4_K ? 16 : 8);

    uint8_t *raw = malloc(raw_bytes);
    memset(raw, 0x3A, raw_bytes);
    int ig_qs[4], ig_d[4], ig_y[4], ig_a = 0;
    uint8_t *rqs[4]; uint16_t *rd[4]; float *yg[4];
    qmat qm[4]; mm_task tasks[4];
    for (int k = 0; k < n_tasks; k++) {
        rqs[k] = xellm_gpu_alloc_host(qs_bytes, 64, &ig_qs[k]);
        rd[k]  = xellm_gpu_alloc_host(d_u16 * sizeof(uint16_t), 64, &ig_d[k]);
        yg[k]  = xellm_gpu_alloc_host((size_t)512 * out * sizeof(float), 64, &ig_y[k]);
        if (type == GT_IQ4_XS) repack_iq4_xs((const block_iq4_xs *)raw, nb, out, rqs[k], rd[k]);
        else                   repack_q4_K((const block_q4_K *)raw, nb, out, rqs[k], rd[k]);
        qm[k] = (qmat){ .w = raw, .qs = rqs[k], .d = rd[k], .in = in, .out = out, .type = type };
        tasks[k] = (mm_task){ .m = &qm[k], .y = yg[k], .ld = out };
    }
    uint16_t *ha = xellm_gpu_alloc_host((size_t)512 * in * sizeof(uint16_t), 64, &ig_a);
    for (size_t i = 0; i < (size_t)512 * in; i++) ha[i] = lf_f32_to_f16(0.05f);

    const int ms[] = { 8, 16, 64, 512 };
    for (unsigned mi = 0; mi < sizeof ms / sizeof *ms; mi++) {
        int m = ms[mi];
        xellm_gpu_mm_q_f16(g, tasks, n_tasks, ha, in, m); /* warmup */
        double times[N_RUNS];
        int iters = (m <= 16) ? 20 : 10;
        for (int r = 0; r < N_RUNS; r++) {
            double t0 = now_sec();
            for (int it = 0; it < iters; it++)
                xellm_gpu_mm_q_f16(g, tasks, n_tasks, ha, in, m);
            times[r] = (now_sec() - t0) / iters;
        }
        double dt = median_of(times, N_RUNS);
        double w_bytes = (double)n_tasks * (double)(qs_bytes + d_u16 * 2);
        double flops = (double)n_tasks * 2.0 * (double)m * (double)out * (double)in;
        double gbs = w_bytes / dt / 1e9;
        double tflops = flops / dt / 1e12;
        printf("GPU %-6s [%4d x %4d] x4 M=%3d  : %6.2f GB/s (%5.1f%% BW), %5.2f TFLOPS (%5.1f%% of %.2f TF)\n",
               name, out, in, m, gbs, 100.0 * gbs / CPU_BW_CEIL_GBS,
               tflops, 100.0 * tflops / GPU_XMX_CEIL_TF, GPU_XMX_CEIL_TF);
    }

    xellm_gpu_free_host(ha, ig_a);
    for (int k = 0; k < n_tasks; k++) {
        xellm_gpu_free_host(rqs[k], ig_qs[k]);
        xellm_gpu_free_host(rd[k], ig_d[k]);
        xellm_gpu_free_host(yg[k], ig_y[k]);
    }
    free(raw);
}

int main(void) {
    int nt = pool_default_threads();
    pool *p = pool_create(nt, 1);
    printf("=== Qwen4 Quants Micro-Benchmark (threads=%d, median of %d runs) ===\n", nt, N_RUNS);
    run_cpu_bench(p, GT_IQ4_XS, "IQ4_XS", 512, 2048);
    run_cpu_bench(p, GT_Q4_K,   "Q4_K",   2048, 512);
    pool_destroy(p);

    if (xellm_gpu_available()) {
        xellm_gpu *g = xellm_gpu_new();
        if (g) {
            run_gpu_bench(g, GT_IQ4_XS, "IQ4_XS", 512, 2048);
            run_gpu_bench(g, GT_Q4_K,   "Q4_K",   2048, 512);
            xellm_gpu_free(g);
        }
    } else {
        printf("GPU not available; skipped GPU XMX benchmarks.\n");
    }
    return 0;
}
