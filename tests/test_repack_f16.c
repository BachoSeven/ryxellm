#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <assert.h>
#include "quant.h"

int main(void) {
    const int out_rows = 64, in_dim = 128;
    const int nb = in_dim / QK;

    block_q4_0 *w = malloc(sizeof(block_q4_0) * (size_t)out_rows * nb);
    uint64_t rnd = 54321ull;
    for (size_t i = 0; i < (size_t)out_rows * nb; i++) {
        rnd = rnd * 6364136223846793005ull + 1442695040888963407ull;
        w[i].d = lf_f32_to_f16((float)((rnd >> 32) & 0x7fff) * 0.001f);
        for (int j = 0; j < 16; j++) {
            rnd = rnd * 6364136223846793005ull + 1442695040888963407ull;
            w[i].qs[j] = (uint8_t)(rnd >> 24);
        }
    }

    size_t fp16_uints = (size_t)((out_rows + 7) / 8) * (nb * 2) * 64;
    uint32_t *fp16_b = malloc(fp16_uints * sizeof(uint32_t));
    memset(fp16_b, 0, fp16_uints * sizeof(uint32_t));

    repack_q4_0_f16(w, nb, out_rows, 0, fp16_b);

    // Verify against dequant_row_q4_0
    float *row_f32 = malloc(sizeof(float) * in_dim);
    int k_blocks = nb * 2;
    size_t b_block_stride = (size_t)k_blocks * 256;

    float max_diff = 0.0f;
    for (int row = 0; row < out_rows; row++) {
        dequant_row_q4_0(w + (size_t)row * nb, row_f32, in_dim);
        int b32 = row / 32;
        int sub_g = (row % 32) / 8;
        int lane = row % 8;

        for (int k = 0; k < in_dim; k += 2) {
            int kb = k / 16;
            int i = (k % 16) / 2;
            uint32_t u = fp16_b[(size_t)b32 * b_block_stride + (size_t)kb * 256 + sub_g * 64 + i * 8 + lane];
            float v0 = lf_f16_to_f32((uint16_t)(u & 0xffff));
            float v1 = lf_f16_to_f32((uint16_t)(u >> 16));

            float ref0 = lf_f16_to_f32(lf_f32_to_f16(row_f32[k]));
            float ref1 = lf_f16_to_f32(lf_f32_to_f16(row_f32[k + 1]));

            float diff0 = fabsf(v0 - ref0);
            float diff1 = fabsf(v1 - ref1);
            if (diff0 > 0.001f || diff1 > 0.001f) {
                printf("Mismatch at row=%d k=%d: v0=%.4f ref0=%.4f (diff=%.4f), v1=%.4f ref1=%.4f (diff=%.4f)\n",
                       row, k, v0, row_f32[k], diff0, v1, row_f32[k+1], diff1);
                return 1;
            }
            if (diff0 > max_diff) max_diff = diff0;
            if (diff1 > max_diff) max_diff = diff1;
        }
    }

    printf("repack_q4_0_f16 Verification against dequant_row_q4_0: max_diff = %.6f\n", max_diff);
    assert(max_diff < 0.00001f);
    printf("repack_q4_0_f16 PASSED!\n");

    // Benchmark on FFN layer (N=7680, K=2048)
    const int M_bench = 7680, K_bench = 2048;
    const int nb_bench = K_bench / QK;
    block_q4_0 *w_bench = malloc(sizeof(block_q4_0) * (size_t)M_bench * nb_bench);
    size_t fp16_sz = (size_t)((M_bench + 7) / 8) * (nb_bench * 2) * 64 * sizeof(uint32_t);
    uint32_t *fp16_bench = malloc(fp16_sz);

    double t0 = (double)clock() / CLOCKS_PER_SEC;
    repack_q4_0_f16(w_bench, nb_bench, M_bench, 0, fp16_bench);
    double dt = (double)clock() / CLOCKS_PER_SEC - t0;
    printf("FFN 7680x2048 repack time (single thread): %.2f ms (%.2f GB/s)\n",
           dt * 1000.0, ((double)fp16_sz / 1e9) / dt);

    free(fp16_bench);
    free(w_bench);

    free(row_f32);
    free(fp16_b);
    free(w);
    return 0;
}
