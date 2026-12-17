/* A/B micro-benchmark of the fused gate+up+act -> f16 GEMM: old 1D kernel (XELLM_GPU_GU_2D=0)
 * vs the 2D SLM-staged kernel (XELLM_GPU_GU_2D=1). Emits one JSON line per (type, M, K, N).
 * usage: bench_gate_up [reps_per_sample=20] [samples=3] */
#define _GNU_SOURCE
#include "gpu.h"
#include "gguf.h"
#include "quant.h"
#include "engine_int.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static int cmpd(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }


/* One gate+up+silu -> f16 pass as the engine runs it for the current mode. */
static void run_one(xellm_gpu *g, const qmat *qm, void *ha, void *hb, float *hf, int M) {
    if (xellm_gpu_gu_2d_enabled(g) && xellm_gpu_mm_q4_f16_gate_up_act_async(g, qm, qm, ha, qm->in, hb, qm->out, M, 0) == 0)
        return;
    if (qm->type == GT_Q4_0) { xellm_gpu_mm_q4_f16_gate_up_act_async(g, qm, qm, ha, qm->in, hb, qm->out, M, 0); return; }
    /* Q8_0 old path: 2 GEMMs (f32) + silu_mul */
    mm_task ts[2] = { { qm, hf, qm->out }, { qm, hf + (size_t)512 * qm->out, qm->out } };
    xellm_gpu_mm_q_f16_async(g, ts, 2, ha, qm->in, M);
    xellm_gpu_silu_mul_f16(g, hf, qm->out, hf + (size_t)512 * qm->out, qm->out, hb, qm->out, M, qm->out);
}

static double time_once(xellm_gpu *g, const qmat *qm, void *ha, void *hb, float *hf, int M, int reps) {
    for (int i = 0; i < 3; i++) run_one(g, qm, ha, hb, hf, M);
    xellm_gpu_sync(g);
    double t0 = now();
    for (int i = 0; i < reps; i++) run_one(g, qm, ha, hb, hf, M);
    xellm_gpu_sync(g);
    return (now() - t0) / reps;
}

int main(int argc, char **argv) {
    int reps = argc > 1 ? atoi(argv[1]) : 20, samples = argc > 2 ? atoi(argv[2]) : 3;
    const int Ms[] = { 8, 16, 32, 64, 128, 256, 512 };
    const struct { int type; int K, N; const char *name; } cfg[] = {
        { GT_Q4_0, 2048, 6144, "lfm3_q4_0" },
        { GT_Q8_0, 2048, 512,  "qwen4_shexp_q8_0" },
    };
    for (size_t ci = 0; ci < sizeof cfg / sizeof cfg[0]; ci++) {
        const int K = cfg[ci].K, N = cfg[ci].N, nb = K / QK, q8 = cfg[ci].type == GT_Q8_0;
        double med[3][8];
        for (int mode = 0; mode < 3; mode++) {
            setenv("XELLM_GPU_GU_2D", mode == 0 ? "0" : mode == 1 ? "1" : "2", 1);
            xellm_gpu *g = xellm_gpu_new();
            if (!g) { fprintf(stderr, "no gpu\n"); return 1; }
            int ig1, ig2, ig3, ig4, ig5;
            size_t qs_bytes = (size_t)N * nb * (q8 ? 32 : 16);
            uint8_t *qs = xellm_gpu_alloc_host(qs_bytes, 64, &ig1);
            uint16_t *d = xellm_gpu_alloc_host((size_t)N * nb * 2, 64, &ig2);
            uint16_t *ha = xellm_gpu_alloc_host((size_t)512 * K * 2, 64, &ig3);
            uint16_t *hb = xellm_gpu_alloc_host((size_t)512 * N * 2, 64, &ig4);
            srand(1);
            for (size_t i = 0; i < qs_bytes; i++) qs[i] = (uint8_t)rand();
            for (size_t i = 0; i < (size_t)N * nb; i++) d[i] = 0x2400;   /* ~0.0039 */
            for (size_t i = 0; i < (size_t)512 * K; i++) ha[i] = (uint16_t)(0x3000 + (rand() & 0x3ff));
            float *hf = xellm_gpu_alloc_host((size_t)2 * 512 * N * 4, 64, &ig5);
            qmat qm = { .qs = qs, .d = d, .in = K, .out = N, .type = cfg[ci].type };
            for (size_t mi = 0; mi < sizeof Ms / sizeof Ms[0]; mi++) {
                double s[16];
                for (int k = 0; k < samples && k < 16; k++) s[k] = time_once(g, &qm, ha, hb, hf, Ms[mi], reps);
                qsort(s, samples, sizeof(double), cmpd);
                med[mode][mi] = s[samples / 2];
            }
            xellm_gpu_free_host(hf, ig5); xellm_gpu_free_host(qs, ig1); xellm_gpu_free_host(d, ig2);
            xellm_gpu_free_host(ha, ig3); xellm_gpu_free_host(hb, ig4);
            xellm_gpu_free(g);
        }
        for (size_t mi = 0; mi < sizeof Ms / sizeof Ms[0]; mi++) {
            double fl = 2.0 * 2.0 * Ms[mi] * (double)K * N;   /* gate + up */
            /* old = XELLM_GPU_GU_2D=0, new = default (=1), forced2d = XELLM_GPU_GU_2D=2 */
            printf("{\"cfg\":\"%s\",\"M\":%d,\"K\":%d,\"N\":%d,\"ms_old\":%.4f,\"ms_new\":%.4f,\"ms_forced2d\":%.4f,"
                   "\"tflops_old\":%.3f,\"tflops_new\":%.3f,\"tflops_forced2d\":%.3f,\"speedup_new\":%.3f}\n",
                   cfg[ci].name, Ms[mi], K, N, med[0][mi] * 1e3, med[1][mi] * 1e3, med[2][mi] * 1e3,
                   fl / med[0][mi] * 1e-12, fl / med[1][mi] * 1e-12, fl / med[2][mi] * 1e-12, med[0][mi] / med[1][mi]);
        }
    }
    return 0;
}
