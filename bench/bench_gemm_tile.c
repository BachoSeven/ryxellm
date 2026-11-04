#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <level_zero/ze_api.h>
#include "quant.h"
#include "gemm_tile_spv.h"

#define CHECK_ZE(call) do { \
    ze_result_t r = (call); \
    if (r != ZE_RESULT_SUCCESS) { \
        fprintf(stderr, "Level Zero error 0x%x at %s:%d: %s\n", (int)r, __FILE__, __LINE__, #call); \
        exit(1); \
    } \
} while (0)

static double get_time_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

typedef struct {
    ze_driver_handle_t drv;
    ze_device_handle_t dev;
    ze_context_handle_t ctx;
    ze_command_list_handle_t cl;
    ze_module_handle_t mod;
    ze_kernel_handle_t krn[7]; /* 32, 64, 64_opt, 64_r64, 64_tokfirst, 128, 256 */
} gpu_bench_ctx;

static void init_gpu(gpu_bench_ctx *g) {
    CHECK_ZE(zeInit(ZE_INIT_FLAG_GPU_ONLY));
    uint32_t ndrv = 1;
    CHECK_ZE(zeDriverGet(&ndrv, &g->drv));
    uint32_t ndev = 1;
    CHECK_ZE(zeDeviceGet(g->drv, &ndev, &g->dev));

    ze_context_desc_t cd = { .stype = ZE_STRUCTURE_TYPE_CONTEXT_DESC };
    CHECK_ZE(zeContextCreate(g->drv, &cd, &g->ctx));

    ze_command_queue_desc_t qd = {
        .stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC,
        .mode = ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS
    };
    CHECK_ZE(zeCommandListCreateImmediate(g->ctx, g->dev, &qd, &g->cl));

    ze_module_desc_t md = {
        .stype = ZE_STRUCTURE_TYPE_MODULE_DESC,
        .format = ZE_MODULE_FORMAT_IL_SPIRV,
        .inputSize = sizeof(gemm_tile_spv),
        .pInputModule = gemm_tile_spv,
        .pBuildFlags = "-cl-std=CL2.0 -ze-opt-large-register-file"
    };
    CHECK_ZE(zeModuleCreate(g->ctx, g->dev, &md, &g->mod, NULL));

    const char *k_names[7] = { "gemm_q4_tile32", "gemm_q4_tile64", "gemm_q4_tile64_opt", "gemm_q4_tile64_r64", "gemm_q4_tile64_tokfirst", "gemm_q4_tile128", "gemm_q4_tile256" };
    for (int i = 0; i < 7; i++) {
        ze_kernel_desc_t kd = { .stype = ZE_STRUCTURE_TYPE_KERNEL_DESC, .pKernelName = k_names[i] };
        CHECK_ZE(zeKernelCreate(g->mod, &kd, &g->krn[i]));
        int lsize = (i == 3) ? 32 : 64;
        CHECK_ZE(zeKernelSetGroupSize(g->krn[i], lsize, 1, 1));
    }
}

static void free_gpu(gpu_bench_ctx *g) {
    for (int i = 0; i < 7; i++) {
        if (g->krn[i]) zeKernelDestroy(g->krn[i]);
    }
    if (g->mod) zeModuleDestroy(g->mod);
    if (g->cl) zeCommandListDestroy(g->cl);
    if (g->ctx) zeContextDestroy(g->ctx);
}

static void *alloc_usm_host(gpu_bench_ctx *g, size_t size) {
    ze_host_mem_alloc_desc_t hd = {
        .stype = ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC,
        .flags = ZE_HOST_MEM_ALLOC_FLAG_BIAS_CACHED
    };
    void *ptr = NULL;
    CHECK_ZE(zeMemAllocHost(g->ctx, &hd, size, 64, &ptr));
    CHECK_ZE(zeContextMakeMemoryResident(g->ctx, g->dev, ptr, size));
    return ptr;
}

static void free_usm_host(gpu_bench_ctx *g, void *ptr) {
    if (ptr) zeMemFree(g->ctx, ptr);
}

static void fill_data(block_q4_0 *w, size_t nw_blocks, block_q8 *a, size_t na_blocks) {
    uint64_t s = 123456789ull;
    for (size_t i = 0; i < nw_blocks; i++) {
        w[i].d = lf_f32_to_f16(0.0125f + (float)(i % 17) * 0.001f);
        for (int j = 0; j < 16; j++) {
            s = s * 6364136223846793005ull + 1442695040888963407ull;
            w[i].qs[j] = (uint8_t)(s >> 32);
        }
    }
    for (size_t i = 0; i < na_blocks; i++) {
        a[i].d = 0.025f + (float)(i % 13) * 0.001f;
        int sig = 0;
        for (int j = 0; j < QK; j++) {
            s = s * 6364136223846793005ull + 1442695040888963407ull;
            int8_t v = (int8_t)((s >> 32) % 127);
            a[i].qs[j] = v;
            sig += v;
        }
        a[i].sigma = (int16_t)sig;
    }
}

static void run_cpu_reference(int M, int K, int B, const uint8_t *wqs, const uint16_t *wd,
                              const block_q8 *qa, float *y_cpu) {
    const int nb = K / QK;
    const int num_groups = (M + 7) / 8;
    for (int t = 0; t < B; t++) {
        const block_q8 *qa_tok = qa + (size_t)t * nb;
        float *y_row = y_cpu + (size_t)t * M;
        for (int g = 0; g < num_groups; g++) {
            const uint8_t *g_qs = wqs + (size_t)g * nb * 128;
            const uint16_t *g_d = wd + (size_t)g * nb * 8;
            float out8[8];
            dot8_q4_0_ref(nb, g_qs, g_d, qa_tok, out8);
            int valid_rows = M - g * 8 < 8 ? M - g * 8 : 8;
            for (int r = 0; r < valid_rows; r++) {
                y_row[g * 8 + r] = out8[r];
            }
        }
    }
}

static void test_gemm_config(gpu_bench_ctx *g, int M, int K, int B) {
    const int nb = K / QK;
    const int num_groups = (M + 7) / 8;
    const size_t w_blocks = (size_t)M * nb;
    const size_t a_blocks = (size_t)B * nb;
    const size_t wqs_bytes = (size_t)num_groups * nb * 128;
    const size_t wd_bytes = (size_t)num_groups * nb * 8 * sizeof(uint16_t);
    const size_t y_bytes = (size_t)B * M * sizeof(float);
    const size_t qa_bytes_total = a_blocks * sizeof(block_q8);

    printf("\n=== GEMM Config: M = %d (out), K = %d (in), B = %d (tokens) ===\n", M, K, B);
    printf("Weight size: %.2f MB repacked Q4_0 | Act size: %.2f MB Q8_0\n",
           (double)(wqs_bytes + wd_bytes) / 1024.0 / 1024.0,
           (double)qa_bytes_total / 1024.0 / 1024.0);

    block_q4_0 *w_raw = aligned_alloc(64, w_blocks * sizeof(block_q4_0));
    block_q8 *qa = alloc_usm_host(g, qa_bytes_total);
    uint8_t *wqs = alloc_usm_host(g, wqs_bytes);
    uint16_t *wd = alloc_usm_host(g, wd_bytes);
    float *y_gpu = alloc_usm_host(g, y_bytes);
    float *y_cpu = aligned_alloc(64, y_bytes);

    fill_data(w_raw, w_blocks, qa, a_blocks);
    repack_q4_0(w_raw, nb, M, wqs, wd);
    free(w_raw);

    /* Run CPU reference */
    printf("Computing CPU reference (dot8_q4_0_ref)... ");
    fflush(stdout);
    double t_cpu0 = get_time_sec();
    run_cpu_reference(M, K, B, wqs, wd, qa, y_cpu);
    double t_cpu = (get_time_sec() - t_cpu0) * 1000.0;
    printf("done in %.1f ms.\n", t_cpu);

    const int tile_sizes[7] = { 32, 64, 64, 64, 64, 128, 256 };
    const char *tile_names[7] = { "Tile 32  ", "Tile 64  ", "Tile 64opt", "Tile 64r64", "Tile 64tokf", "Tile 128 ", "Tile 256 " };

    printf("%-11s | %9s | %10s | %10s | %10s | %11s | %10s\n",
           "Kernel", "Latency", "Speedup", "DRAM Read", "Eff. BW", "Throughput", "Max Error");
    printf("------------|-----------|------------|------------|------------|-------------|-----------\n");

    double baseline_ms = 0.0;

    for (int k_idx = 0; k_idx < 7; k_idx++) {
        const int ttile = tile_sizes[k_idx];
        ze_kernel_handle_t krn = g->krn[k_idx];

        int32_t out_rows = M;
        int32_t ldy = M;
        int32_t nb_arg = nb;
        int32_t qstride_bytes = nb * (int32_t)sizeof(block_q8);
        int32_t n_tok = B;

        CHECK_ZE(zeKernelSetArgumentValue(krn, 0, sizeof(void *), &wqs));
        CHECK_ZE(zeKernelSetArgumentValue(krn, 1, sizeof(void *), &wd));
        CHECK_ZE(zeKernelSetArgumentValue(krn, 2, sizeof(void *), &y_gpu));
        CHECK_ZE(zeKernelSetArgumentValue(krn, 3, sizeof(void *), &qa));
        CHECK_ZE(zeKernelSetArgumentValue(krn, 4, sizeof(out_rows), &out_rows));
        CHECK_ZE(zeKernelSetArgumentValue(krn, 5, sizeof(ldy), &ldy));
        CHECK_ZE(zeKernelSetArgumentValue(krn, 6, sizeof(nb_arg), &nb_arg));
        CHECK_ZE(zeKernelSetArgumentValue(krn, 7, sizeof(qstride_bytes), &qstride_bytes));
        CHECK_ZE(zeKernelSetArgumentValue(krn, 8, sizeof(n_tok), &n_tok));

        int rtile = (k_idx == 3) ? 64 : 128;
        ze_group_count_t gc;
        if (k_idx == 4) {
            /* tokfirst: X = tokens, Y = rows */
            gc.groupCountX = (uint32_t)((B + ttile - 1) / ttile);
            gc.groupCountY = (uint32_t)((M + rtile - 1) / rtile);
            gc.groupCountZ = 1;
        } else {
            gc.groupCountX = (uint32_t)((M + rtile - 1) / rtile);
            gc.groupCountY = (uint32_t)((B + ttile - 1) / ttile);
            gc.groupCountZ = 1;
        }

        /* Correctness check */
        memset(y_gpu, 0, y_bytes);
        CHECK_ZE(zeCommandListAppendLaunchKernel(g->cl, krn, &gc, NULL, 0, NULL));
        CHECK_ZE(zeCommandListHostSynchronize(g->cl, UINT64_MAX));

        float max_diff = 0.0f;
        for (size_t i = 0; i < (size_t)B * M; i++) {
            float diff = fabsf(y_gpu[i] - y_cpu[i]);
            if (diff > max_diff) max_diff = diff;
        }

        /* Warmup */
        for (int w = 0; w < 3; w++) {
            CHECK_ZE(zeCommandListAppendLaunchKernel(g->cl, krn, &gc, NULL, 0, NULL));
        }
        CHECK_ZE(zeCommandListHostSynchronize(g->cl, UINT64_MAX));

        /* Timed benchmark */
        const int iters = 20;
        double t0 = get_time_sec();
        for (int it = 0; it < iters; it++) {
            CHECK_ZE(zeCommandListAppendLaunchKernel(g->cl, krn, &gc, NULL, 0, NULL));
        }
        CHECK_ZE(zeCommandListHostSynchronize(g->cl, UINT64_MAX));
        double dt = (get_time_sec() - t0) / iters;
        double latency_ms = dt * 1000.0;

        if (k_idx == 0) baseline_ms = latency_ms;

        /* Total weights read = Weight_Size * passes */
        int passes = (B + ttile - 1) / ttile;
        double total_w_read_mb = (double)(wqs_bytes + wd_bytes) * passes / (1024.0 * 1024.0);
        double eff_bw_gbs = ((double)(wqs_bytes + wd_bytes) * passes) / dt / 1e9;
        double tops = (2.0 * (double)M * (double)K * (double)B) / dt / 1e12;
        double speedup = baseline_ms / latency_ms;

        printf("%-10s | %6.2f ms | %9.2fx | %7.1f MB  | %7.1f GB/s | %7.2f TOPs | %9.2e %s\n",
               tile_names[k_idx], latency_ms, speedup, total_w_read_mb, eff_bw_gbs, tops, max_diff,
               max_diff < 0.05f ? "✓" : "FAIL");
    }

    free(y_cpu);
    free_usm_host(g, y_gpu);
    free_usm_host(g, wd);
    free_usm_host(g, wqs);
    free_usm_host(g, qa);
}

int main(int argc, char **argv) {
    (void)argc; (void)argv;
    gpu_bench_ctx g = { 0 };
    init_gpu(&g);

    printf("========================================================================\n");
    printf("   XMX DPAS Q4_0 Matrix Multiplication Tile-Size Microbenchmark        \n");
    printf("========================================================================\n");

    /* Test 1: Standard FFN intermediate layer (M = 7680, K = 2048) at B = 128 */
    test_gemm_config(&g, 7680, 2048, 128);

    /* Test 2: Standard FFN intermediate layer (M = 7680, K = 2048) at B = 256 */
    test_gemm_config(&g, 7680, 2048, 256);

    /* Test 3: Standard FFN intermediate layer (M = 7680, K = 2048) at B = 512 */
    test_gemm_config(&g, 7680, 2048, 512);

    /* Test 4: Square projection layer (M = 2048, K = 2048) at B = 512 */
    test_gemm_config(&g, 2048, 2048, 512);

    /* Test 5: FFN Down projection (M = 2048, K = 7680) at B = 512 */
    test_gemm_config(&g, 2048, 7680, 512);

    free_gpu(&g);
    return 0;
}
