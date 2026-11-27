#define _POSIX_C_SOURCE 200809L
#include "../src/quant.h"
#include "../src/model.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now(void) {
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static void *alloc64(size_t bytes) {
    void *p = NULL;
    if (posix_memalign(&p, 64, bytes ? bytes : 64) != 0) return NULL;
    return p;
}

static double bench_mode(int mode, int n, int nb, int nb32, int rows, int repeats,
                         const block_ptq1_0 *w, const uint8_t *wqs, const uint16_t *wd,
                         const float *a, const block_q8 *qa, float *tmp, volatile float *sink) {
    enum { TRIALS = 5, WARMUP = 32 };
    const size_t qs_step = (size_t)nb32 * 64;
    const size_t d_step  = (size_t)nb * 8;
    double trial_ns[TRIALS];

    for (int tr = -1; tr < TRIALS; tr++) {
        int nreps = (tr < 0) ? WARMUP : repeats;
        double start = now();
        float acc = 0.0f;
        for (int rep = 0; rep < nreps; rep++) {
            if (mode == 3) {
                for (int r = 0; r < rows; r += 16) {
                    int g = r >> 3;
                    float out[16];
                    dot16_ptq1_0(nb32,
                                 wqs + (size_t)g * qs_step, wd + (size_t)g * d_step,
                                 wqs + (size_t)(g + 1) * qs_step, wd + (size_t)(g + 1) * d_step,
                                 qa, out);
                    acc += out[0] + out[8] + out[15];
                }
            } else {
                for (int r = 0; r < rows; r++) {
                    if (mode == 1) {
                        acc += dot_ptq1_0_f32(nb, w + (size_t)r * nb, a);
                    } else {
                        dequant_row_ptq1_0(w + (size_t)r * nb, tmp, n);
                        acc += (mode == 2) ? dot_f32(tmp, a, n) : tmp[rep % n];
                    }
                }
            }
        }
        double elapsed = now() - start;
        *sink += acc;
        if (tr >= 0) trial_ns[tr] = elapsed * 1e9 / ((double)rows * nreps);
    }

    for (int i = 1; i < TRIALS; i++) {
        double v = trial_ns[i];
        int j = i - 1;
        while (j >= 0 && trial_ns[j] > v) {
            trial_ns[j + 1] = trial_ns[j];
            j--;
        }
        trial_ns[j + 1] = v;
    }
    return trial_ns[TRIALS / 2];
}

/* Single-thread, cached 256-row working set; not a model throughput claim. */
int main(void) {
    const int widths[] = {5120, 6144, 17408};
    const int rows = 256, repeats = 400;
    volatile float sink = 0;
    puts("width,decoder_ns_per_row,native_dot_ns_per_row,dequant_dot_ns_per_row,repack_dot16_ns_per_row,speedup,dot16_speedup");
    for (unsigned s = 0; s < sizeof widths / sizeof *widths; s++) {
        int n = widths[s], nb = n / QK_PTQ1_0, nb32 = n / QK, groups = (rows + 7) / 8;
        block_ptq1_0 *w = malloc((size_t)rows * nb * sizeof *w);
        float *a = malloc((size_t)n * sizeof *a), *tmp = malloc((size_t)n * sizeof *tmp);
        block_q8 *qa = alloc64((size_t)nb32 * sizeof *qa);
        uint8_t *wqs = alloc64((size_t)groups * nb32 * 64);
        uint16_t *wd = alloc64((size_t)groups * nb * 8 * sizeof *wd);
        if (!w || !a || !tmp || !qa || !wqs || !wd) {
            free(w); free(a); free(tmp); free(qa); free(wqs); free(wd);
            return 1;
        }
        for (int i = 0; i < rows * nb; i++) {
            w[i].d = lf_f32_to_f16(0.015625f * (1 + i % 9));
            for (int j = 0; j < 24; j++) w[i].qs[j] = (uint8_t)((((i * 17 + j * 23) % 243) * 256 + 242) / 243);
            for (int j = 0; j < 2; j++) w[i].qh[j] = (uint8_t)((((i * 11 + j * 7) % 81) * 768 + 242) / 243);
        }
        for (int i = 0; i < n; i++) a[i] = sinf((float)i);
        quantize_q8(a, qa, n);
        repack_ptq1_0(w, nb32, rows, wqs, wd);

        double times[4];
        for (int mode = 0; mode < 4; mode++)
            times[mode] = bench_mode(mode, n, nb, nb32, rows, repeats, w, wqs, wd, a, qa, tmp, &sink);
        printf("%d,%.1f,%.1f,%.1f,%.1f,%.2f,%.2f\n",
               n, times[0], times[1], times[2], times[3], times[2] / times[1], times[2] / times[3]);
        free(w); free(a); free(tmp); free(qa); free(wqs); free(wd);
    }

    puts("\n# gemm16_ptq1_0 (single-threaded, cached 256 rows)");
    puts("width,ntok,ns_per_row,ns_per_row_per_tok");
    const int ntoks[] = {1, 2, 3, 4, 8};
    for (unsigned s = 0; s < sizeof widths / sizeof *widths; s++) {
        int n = widths[s], nb = n / QK_PTQ1_0, nb32 = n / QK, groups = (rows + 7) / 8;
        block_ptq1_0 *w = malloc((size_t)rows * nb * sizeof *w);
        float *a = malloc((size_t)8 * n * sizeof *a);
        block_q8 *qa = alloc64((size_t)8 * nb32 * sizeof *qa);
        uint8_t *wqs = alloc64((size_t)groups * nb32 * 64);
        uint16_t *wd = alloc64((size_t)groups * nb * 8 * sizeof *wd);
        float *y = alloc64((size_t)8 * rows * sizeof *y);
        if (!w || !a || !qa || !wqs || !wd || !y) {
            free(w); free(a); free(qa); free(wqs); free(wd); free(y);
            return 1;
        }
        for (int i = 0; i < rows * nb; i++) {
            w[i].d = lf_f32_to_f16(0.015625f * (1 + i % 9));
            for (int j = 0; j < 24; j++) w[i].qs[j] = (uint8_t)((((i * 17 + j * 23) % 243) * 256 + 242) / 243);
            for (int j = 0; j < 2; j++) w[i].qh[j] = (uint8_t)((((i * 11 + j * 7) % 81) * 768 + 242) / 243);
        }
        for (int t = 0; t < 8; t++) {
            for (int i = 0; i < n; i++) a[t * n + i] = sinf((float)(i + t * 13));
            quantize_q8(a + t * n, qa + (size_t)t * nb32, n);
        }
        repack_ptq1_0(w, nb32, rows, wqs, wd);

        const size_t qs_step = (size_t)nb32 * 64, d_step = (size_t)nb * 8;
        for (unsigned ti = 0; ti < sizeof ntoks / sizeof *ntoks; ti++) {
            int ntok = ntoks[ti];
            double trial_ns[5];
            for (int tr = -1; tr < 5; tr++) {
                int nreps = (tr < 0) ? 32 : repeats;
                double start = now();
                float acc = 0.0f;
                for (int rep = 0; rep < nreps; rep++) {
                    for (int r = 0; r < rows; r += 16) {
                        int g = r >> 3;
                        gemm16_ptq1_0(nb32,
                                      wqs + (size_t)g * qs_step, wd + (size_t)g * d_step,
                                      wqs + (size_t)(g + 1) * qs_step, wd + (size_t)(g + 1) * d_step,
                                      qa, nb32, ntok, y + r, rows);
                        acc += y[r] + y[(size_t)(ntok - 1) * rows + r + 15];
                    }
                }
                double elapsed = now() - start;
                sink += acc;
                if (tr >= 0) trial_ns[tr] = elapsed * 1e9 / ((double)rows * nreps);
            }
            for (int i = 1; i < 5; i++) {
                double v = trial_ns[i]; int j = i - 1;
                while (j >= 0 && trial_ns[j] > v) { trial_ns[j + 1] = trial_ns[j]; j--; }
                trial_ns[j + 1] = v;
            }
            double med = trial_ns[2];
            printf("%d,%d,%.2f,%.2f\n", n, ntok, med, med / ntok);
        }
        free(w); free(a); free(qa); free(wqs); free(wd); free(y);
    }

    puts("\n# lfm_hadamard (block=1024) + quantize_q8 (single-threaded)");
    puts("width,hadamard_ns,quant_q8_ns,had_plus_quant_ns");
    for (unsigned s = 0; s < sizeof widths / sizeof *widths; s++) {
        int n = widths[s], nb32 = n / QK;
        float *src = alloc64((size_t)n * sizeof *src);
        float *dst = alloc64((size_t)n * sizeof *dst);
        int8_t *sign = malloc((size_t)n * sizeof *sign);
        block_q8 *qa = alloc64((size_t)nb32 * sizeof *qa);
        if (!src || !dst || !sign || !qa) {
            free(src); free(dst); free(sign); free(qa);
            return 1;
        }
        for (int i = 0; i < n; i++) {
            src[i] = sinf((float)i * 0.13f);
            sign[i] = (i & 1) ? 1 : -1;
        }
        const int hreps = 4000;
        double times[3];
        for (int mode = 0; mode < 3; mode++) {
            double trial_ns[5];
            for (int tr = -1; tr < 5; tr++) {
                int nreps = (tr < 0) ? 200 : hreps;
                double start = now();
                float acc = 0.0f;
                for (int rep = 0; rep < nreps; rep++) {
                    if (mode == 0 || mode == 2) {
                        memcpy(dst, src, (size_t)n * sizeof(float));
                        lfm_hadamard(dst, n, 1024, sign, 0);
                        acc += dst[rep % n];
                    }
                    if (mode == 1 || mode == 2) {
                        quantize_q8(mode == 1 ? src : dst, qa, n);
                        acc += qa[rep % nb32].d;
                    }
                }
                double elapsed = now() - start;
                sink += acc;
                if (tr >= 0) trial_ns[tr] = elapsed * 1e9 / nreps;
            }
            for (int i = 1; i < 5; i++) {
                double v = trial_ns[i]; int j = i - 1;
                while (j >= 0 && trial_ns[j] > v) { trial_ns[j + 1] = trial_ns[j]; j--; }
                trial_ns[j + 1] = v;
            }
            times[mode] = trial_ns[2];
        }
        printf("%d,%.1f,%.1f,%.1f\n", n, times[0], times[1], times[2]);
        free(src); free(dst); free(sign); free(qa);
    }
    return !isfinite(sink);
}
