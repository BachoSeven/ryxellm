#define _GNU_SOURCE
#include "quant.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_s(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static volatile float sink;

static void bench_shape(int in, int out, int ntok, int streaming) {
    const int nb64 = in / QK_NVFP4, nb32 = in / QK;
    const int n_copies = streaming ? 64 : 1; /* > 64 MiB when streaming */
    const size_t row_blocks = (size_t)nb64;
    const size_t mat_blocks = (size_t)out * row_blocks;
    block_nvfp4 *w = aligned_alloc(64, (size_t)n_copies * mat_blocks * sizeof(block_nvfp4));
    block_q8 *a = aligned_alloc(64, (size_t)ntok * nb32 * sizeof(block_q8));
    if (!w || !a) { fprintf(stderr, "alloc failed\n"); exit(1); }

    uint64_t s = 0x123456789abcdef0ULL;
    for (size_t i = 0; i < (size_t)n_copies * mat_blocks; i++) {
        for (int k = 0; k < 4; k++) w[i].d[k] = (uint8_t)(0x28 + (i + k) % 16);
        for (int j = 0; j < 32; j++) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; w[i].qs[j] = (uint8_t)s; }
    }
    for (int i = 0; i < ntok * nb32; i++) {
        a[i].d = 0.02f;
        int sig = 0;
        for (int j = 0; j < QK; j++) {
            s ^= s << 13; s ^= s >> 7; s ^= s << 17;
            a[i].qs[j] = (int8_t)s;
            sig += a[i].qs[j];
        }
        a[i].sigma = (int16_t)sig;
    }

    const int iters = streaming ? 200 : 1000;
    float acc = 0.0f;
    double t0 = now_s();
    for (int it = 0; it < iters; it++) {
        const block_nvfp4 *wm = w + (size_t)(it % n_copies) * mat_blocks;
        if (ntok == 1) {
            for (int r = 0; r + 4 <= out; r += 4) {
                float o[4];
                dot4_nvfp4_q8(nb64, wm + (size_t)r * nb64, nb64, a, o);
                acc += o[0] + o[3];
            }
        } else {
            for (int r = 0; r + 2 <= out; r += 2) {
                float o[8][2];
                dot2xN_nvfp4_q8(nb64, wm + (size_t)r * nb64, nb64, a, nb32, ntok, o);
                acc += o[0][0] + o[ntok - 1][1];
            }
        }
    }
    double dt = now_s() - t0;
    sink = acc;

    double total_rows = (double)iters * out;
    double weight_bytes = (double)iters * mat_blocks * sizeof(block_nvfp4);
    double ns_per_row = (dt / total_rows) * 1e9;
    double gbps = weight_bytes / dt / 1e9;
    printf("  NVFP4 %-9s %4d -> %4d  n=%d: %6.1f ns/row  %6.2f GB/s weights\n",
           streaming ? "streaming" : "cached", in, out, ntok, ns_per_row, gbps);

    free(w);
    free(a);
}

int main(void) {
    printf("NVFP4 MoE kernel microbenchmark (single-thread):\n");
    bench_shape(2304, 1152, 1, 0);
    bench_shape(1152, 2304, 1, 0);
    bench_shape(2304, 1152, 8, 0);
    bench_shape(1152, 2304, 8, 0);
    bench_shape(2304, 1152, 1, 1);
    bench_shape(1152, 2304, 1, 1);
    bench_shape(2304, 1152, 8, 1);
    bench_shape(1152, 2304, 8, 1);
    return 0;
}
