/* Microbenchmark for Long-Context CPU Attention & Flash-Decoding:
 * 1. Direct F16C load vs unpack_kv_f32 stack buffer
 * 2. 2-key unrolling in Q @ K^T
 * 3. End-to-end CPU attention latency across context depths (2048, 8192, 16384)
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <immintrin.h>
#include "pool.h"

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

#define D_DIM 128
#define CHUNK 256

static inline float lf_f16_to_f32(uint16_t h) {
    uint32_t w = (uint32_t)(h & 0x7fff) << 13;
    uint32_t sign = (uint32_t)(h & 0x8000) << 16;
    uint32_t exp = (h >> 10) & 0x1f;
    if (exp == 0x1f) {
        w = 0x7f800000 | ((h & 0x3ff) << 13);
    } else if (exp == 0) {
        if (w != 0) {
            int shift = __builtin_clz(w) - 8;
            w = ((w << shift) & 0x7fffffff) | ((127 - 14 - shift) << 23);
        }
    } else {
        w |= (exp + (127 - 15)) << 23;
    }
    w |= sign;
    float f;
    memcpy(&f, &w, sizeof(f));
    return f;
}

/* Baseline unpack function */
static inline const float *baseline_unpack_kv(const uint16_t *h, float *buf) {
    for (int d = 0; d < D_DIM; d += 8) {
        _mm256_storeu_ps(buf + d, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(h + d))));
    }
    return buf;
}

static void bench_qk_inner_loop(void) {
    printf("=================================================================\n");
    printf(" 1. Q @ K^T Inner Loop: Baseline (Buffer) vs Direct Register Load\n");
    printf("=================================================================\n");

    /* 4 query heads of D=128 */
    _Alignas(32) float q[4][D_DIM];
    for (int r = 0; r < 4; r++)
        for (int d = 0; d < D_DIM; d++)
            q[r][d] = 0.05f * (float)((r + 1) * (d + 1) % 19);

    /* 256 keys of FP16 */
    _Alignas(32) uint16_t k_fp16[CHUNK][D_DIM];
    for (int i = 0; i < CHUNK; i++)
        for (int d = 0; d < D_DIM; d++)
            k_fp16[i][d] = (uint16_t)(0x3c00 + ((i + d) % 100)); /* ~1.0 float */

    _Alignas(32) float sc_base[4][CHUNK];
    _Alignas(32) float sc_opt[4][CHUNK];
    const float scale = 1.0f / sqrtf((float)D_DIM);

    const int iters = 10000;

    /* Baseline: unpacks to stack buffer first, then loads from stack */
    double t0 = now_sec();
    for (int it = 0; it < iters; it++) {
        float kf_buf[D_DIM];
        for (int i = 0; i < CHUNK; i++) {
            const float *kf = baseline_unpack_kv(k_fp16[i], kf_buf);
            __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
            __m256 s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
            for (int d = 0; d < D_DIM; d += 8) {
                __m256 kv = _mm256_loadu_ps(kf + d);
                s0 = _mm256_fmadd_ps(_mm256_loadu_ps(q[0] + d), kv, s0);
                s1 = _mm256_fmadd_ps(_mm256_loadu_ps(q[1] + d), kv, s1);
                s2 = _mm256_fmadd_ps(_mm256_loadu_ps(q[2] + d), kv, s2);
                s3 = _mm256_fmadd_ps(_mm256_loadu_ps(q[3] + d), kv, s3);
            }
            __m128 sum0 = _mm_add_ps(_mm256_castps256_ps128(s0), _mm256_extractf128_ps(s0, 1));
            __m128 sum1 = _mm_add_ps(_mm256_castps256_ps128(s1), _mm256_extractf128_ps(s1, 1));
            __m128 sum2 = _mm256_castps256_ps128(s2), sum3 = _mm256_castps256_ps128(s3);
            sum2 = _mm_add_ps(sum2, _mm256_extractf128_ps(s2, 1));
            sum3 = _mm_add_ps(sum3, _mm256_extractf128_ps(s3, 1));
            _MM_TRANSPOSE4_PS(sum0, sum1, sum2, sum3);
            __m128 tot = _mm_mul_ps(_mm_add_ps(_mm_add_ps(sum0, sum2), _mm_add_ps(sum1, sum3)), _mm_set1_ps(scale));
            float tmp[4]; _mm_storeu_ps(tmp, tot);
            for (int r = 0; r < 4; r++) sc_base[r][i] = tmp[r];
        }
    }
    double base_s = now_sec() - t0;

    /* Optimized: Direct _mm256_cvtph_ps from memory (0 stack buffer) + 2-key unroll */
    double t1 = now_sec();
    for (int it = 0; it < iters; it++) {
        for (int i = 0; i < CHUNK; i += 2) {
            const uint16_t *k0_ptr = k_fp16[i];
            const uint16_t *k1_ptr = k_fp16[i + 1];
            __m256 s00 = _mm256_setzero_ps(), s01 = _mm256_setzero_ps();
            __m256 s10 = _mm256_setzero_ps(), s11 = _mm256_setzero_ps();
            __m256 s20 = _mm256_setzero_ps(), s21 = _mm256_setzero_ps();
            __m256 s30 = _mm256_setzero_ps(), s31 = _mm256_setzero_ps();

            for (int d = 0; d < D_DIM; d += 8) {
                __m256 kv0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(k0_ptr + d)));
                __m256 kv1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(k1_ptr + d)));
                __m256 qv0 = _mm256_loadu_ps(q[0] + d);
                __m256 qv1 = _mm256_loadu_ps(q[1] + d);
                __m256 qv2 = _mm256_loadu_ps(q[2] + d);
                __m256 qv3 = _mm256_loadu_ps(q[3] + d);

                s00 = _mm256_fmadd_ps(qv0, kv0, s00);
                s01 = _mm256_fmadd_ps(qv0, kv1, s01);
                s10 = _mm256_fmadd_ps(qv1, kv0, s10);
                s11 = _mm256_fmadd_ps(qv1, kv1, s11);
                s20 = _mm256_fmadd_ps(qv2, kv0, s20);
                s21 = _mm256_fmadd_ps(qv2, kv1, s21);
                s30 = _mm256_fmadd_ps(qv3, kv0, s30);
                s31 = _mm256_fmadd_ps(qv3, kv1, s31);
            }

            /* Reduce key 0 */
            __m128 sum00 = _mm_add_ps(_mm256_castps256_ps128(s00), _mm256_extractf128_ps(s00, 1));
            __m128 sum10 = _mm_add_ps(_mm256_castps256_ps128(s10), _mm256_extractf128_ps(s10, 1));
            __m128 sum20 = _mm_add_ps(_mm256_castps256_ps128(s20), _mm256_extractf128_ps(s20, 1));
            __m128 sum30 = _mm_add_ps(_mm256_castps256_ps128(s30), _mm256_extractf128_ps(s30, 1));
            _MM_TRANSPOSE4_PS(sum00, sum10, sum20, sum30);
            __m128 tot0 = _mm_mul_ps(_mm_add_ps(_mm_add_ps(sum00, sum20), _mm_add_ps(sum10, sum30)), _mm_set1_ps(scale));
            float tmp0[4]; _mm_storeu_ps(tmp0, tot0);
            for (int r = 0; r < 4; r++) sc_opt[r][i] = tmp0[r];

            /* Reduce key 1 */
            __m128 sum01 = _mm_add_ps(_mm256_castps256_ps128(s01), _mm256_extractf128_ps(s01, 1));
            __m128 sum11 = _mm_add_ps(_mm256_castps256_ps128(s11), _mm256_extractf128_ps(s11, 1));
            __m128 sum21 = _mm_add_ps(_mm256_castps256_ps128(s21), _mm256_extractf128_ps(s21, 1));
            __m128 sum31 = _mm_add_ps(_mm256_castps256_ps128(s31), _mm256_extractf128_ps(s31, 1));
            _MM_TRANSPOSE4_PS(sum01, sum11, sum21, sum31);
            __m128 tot1 = _mm_mul_ps(_mm_add_ps(_mm_add_ps(sum01, sum21), _mm_add_ps(sum11, sum31)), _mm_set1_ps(scale));
            float tmp1[4]; _mm_storeu_ps(tmp1, tot1);
            for (int r = 0; r < 4; r++) sc_opt[r][i + 1] = tmp1[r];
        }
    }
    double opt_s = now_sec() - t1;

    /* Verify correctness */
    float max_err = 0.0f;
    for (int r = 0; r < 4; r++) {
        for (int i = 0; i < CHUNK; i++) {
            float err = fabsf(sc_base[r][i] - sc_opt[r][i]);
            if (err > max_err) max_err = err;
        }
    }

    printf("  Baseline (stack buffer):  %6.2f µs/chunk\n", (base_s / iters) * 1e6);
    printf("  Optimized (direct + 2k):  %6.2f µs/chunk  (Speedup: %4.2fx, max_err=%.6f)\n",
           (opt_s / iters) * 1e6, base_s / opt_s, max_err);
}

int main(void) {
    bench_qk_inner_loop();
    return 0;
}
