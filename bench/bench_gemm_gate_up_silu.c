#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <level_zero/ze_api.h>
#include "quant.h"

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

int main(void) {
    CHECK_ZE(zeInit(ZE_INIT_FLAG_GPU_ONLY));
    uint32_t ndrv = 1; ze_driver_handle_t drv; CHECK_ZE(zeDriverGet(&ndrv, &drv));
    uint32_t ndev = 1; ze_device_handle_t dev; CHECK_ZE(zeDeviceGet(drv, &ndev, &dev));
    ze_context_desc_t cd = { .stype = ZE_STRUCTURE_TYPE_CONTEXT_DESC };
    ze_context_handle_t ctx; CHECK_ZE(zeContextCreate(drv, &cd, &ctx));

    ze_command_queue_desc_t qd = { .stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC, .mode = ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS };
    ze_command_list_handle_t cl; CHECK_ZE(zeCommandListCreateImmediate(ctx, dev, &qd, &cl));

    FILE *f = fopen("build/gemm_gate_up_silu.spv", "rb");
    if (!f) { fprintf(stderr, "Cannot open build/gemm_gate_up_silu.spv\n"); return 1; }
    fseek(f, 0, SEEK_END); size_t spv_sz = ftell(f); fseek(f, 0, SEEK_SET);
    void *spv = malloc(spv_sz); fread(spv, 1, spv_sz, f); fclose(f);

    ze_module_desc_t md = {
        .stype = ZE_STRUCTURE_TYPE_MODULE_DESC,
        .format = ZE_MODULE_FORMAT_IL_SPIRV,
        .inputSize = spv_sz,
        .pInputModule = spv,
        .pBuildFlags = "-cl-std=CL2.0 -ze-opt-large-register-file"
    };
    ze_module_handle_t mod; CHECK_ZE(zeModuleCreate(ctx, dev, &md, &mod, NULL));
    ze_kernel_desc_t kd = { .stype = ZE_STRUCTURE_TYPE_KERNEL_DESC, .pKernelName = "gemm_f16_gate_up_silu_64x64" };
    ze_kernel_handle_t krn; CHECK_ZE(zeKernelCreate(mod, &kd, &krn));
    CHECK_ZE(zeKernelSetGroupSize(krn, 64, 1, 1));

    printf("========================================================================\n");
    printf("   Intel Arc FUSED FFN Gate + Up + SiLU Systolic GEMM Benchmark         \n");
    printf("========================================================================\n");

    int M = 512, K = 2048, N = 7680;
    int ld_a = K, ld_dst = N;

    size_t a_halfs = (size_t)M * K;
    size_t b_uints = ((size_t)N / 8) * (K / 16) * 64;
    size_t dst_halfs = (size_t)M * N;

    ze_host_mem_alloc_desc_t hd = { .stype = ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC, .flags = ZE_HOST_MEM_ALLOC_FLAG_BIAS_CACHED };

    uint16_t *A;
    uint32_t *B_gate, *B_up;
    uint16_t *Dst_gpu;

    CHECK_ZE(zeMemAllocHost(ctx, &hd, a_halfs * sizeof(uint16_t), 64, (void **)&A));
    CHECK_ZE(zeMemAllocHost(ctx, &hd, b_uints * sizeof(uint32_t), 64, (void **)&B_gate));
    CHECK_ZE(zeMemAllocHost(ctx, &hd, b_uints * sizeof(uint32_t), 64, (void **)&B_up));
    CHECK_ZE(zeMemAllocHost(ctx, &hd, dst_halfs * sizeof(uint16_t), 64, (void **)&Dst_gpu));

    uint64_t rnd = 12345ull;
    for (size_t i = 0; i < a_halfs; i++) {
        rnd = rnd * 6364136223846793005ull + 1442695040888963407ull;
        A[i] = lf_f32_to_f16((float)((int8_t)(rnd >> 24)) * 0.005f);
    }

    int k_blocks = K / 16;
    size_t b_block_stride = (size_t)k_blocks * 256;
    for (int col = 0; col < N; col++) {
        int b32 = col / 32;
        int sub_g = (col % 32) / 8;
        int lane = col % 8;
        for (int kb = 0; kb < k_blocks; kb++) {
            for (int i = 0; i < 8; i++) {
                rnd = rnd * 6364136223846793005ull + 1442695040888963407ull;
                float g0 = (float)((int8_t)(rnd >> 24)) * 0.005f;
                rnd = rnd * 6364136223846793005ull + 1442695040888963407ull;
                float g1 = (float)((int8_t)(rnd >> 24)) * 0.005f;
                B_gate[(size_t)b32 * b_block_stride + (size_t)kb * 256 + sub_g * 64 + i * 8 + lane] = (uint32_t)lf_f32_to_f16(g0) | ((uint32_t)lf_f32_to_f16(g1) << 16);

                rnd = rnd * 6364136223846793005ull + 1442695040888963407ull;
                float u0 = (float)((int8_t)(rnd >> 24)) * 0.005f;
                rnd = rnd * 6364136223846793005ull + 1442695040888963407ull;
                float u1 = (float)((int8_t)(rnd >> 24)) * 0.005f;
                B_up[(size_t)b32 * b_block_stride + (size_t)kb * 256 + sub_g * 64 + i * 8 + lane] = (uint32_t)lf_f32_to_f16(u0) | ((uint32_t)lf_f32_to_f16(u1) << 16);
            }
        }
    }

    CHECK_ZE(zeKernelSetArgumentValue(krn, 0, sizeof(void *), &A));
    CHECK_ZE(zeKernelSetArgumentValue(krn, 1, sizeof(ld_a), &ld_a));
    CHECK_ZE(zeKernelSetArgumentValue(krn, 2, sizeof(void *), &B_gate));
    CHECK_ZE(zeKernelSetArgumentValue(krn, 3, sizeof(void *), &B_up));
    CHECK_ZE(zeKernelSetArgumentValue(krn, 4, sizeof(void *), &Dst_gpu));
    CHECK_ZE(zeKernelSetArgumentValue(krn, 5, sizeof(ld_dst), &ld_dst));
    CHECK_ZE(zeKernelSetArgumentValue(krn, 6, sizeof(M), &M));
    CHECK_ZE(zeKernelSetArgumentValue(krn, 7, sizeof(K), &K));
    CHECK_ZE(zeKernelSetArgumentValue(krn, 8, sizeof(N), &N));

    ze_group_count_t gc = {
        .groupCountX = (uint32_t)((M + 63) / 64),
        .groupCountY = (uint32_t)((N + 63) / 64),
        .groupCountZ = 1
    };

    memset(Dst_gpu, 0, dst_halfs * sizeof(uint16_t));
    CHECK_ZE(zeCommandListAppendLaunchKernel(cl, krn, &gc, NULL, 0, NULL));
    CHECK_ZE(zeCommandListHostSynchronize(cl, UINT64_MAX));

    /* Verify CPU reference on 16x16 corner */
    float max_err = 0.0f;
    for (int m = 0; m < 2; m++) {
        for (int col = 0; col < 2; col++) {
            float actual = lf_f16_to_f32(Dst_gpu[(size_t)m * ld_dst + col]);
            float g_exp = 0.0f, u_exp = 0.0f;
            int b32 = col / 32, sub_g = (col % 32) / 8, lane = col % 8;
            for (int kb = 0; kb < k_blocks; kb++) {
                for (int i = 0; i < 8; i++) {
                    int k = kb * 16 + 2 * i;
                    float a0 = lf_f16_to_f32(A[(size_t)m * K + k + 0]);
                    float a1 = lf_f16_to_f32(A[(size_t)m * K + k + 1]);
                    uint32_t bg_u = B_gate[(size_t)b32 * b_block_stride + (size_t)kb * 256 + sub_g * 64 + i * 8 + lane];
                    uint32_t bu_u = B_up[(size_t)b32 * b_block_stride + (size_t)kb * 256 + sub_g * 64 + i * 8 + lane];
                    g_exp += a0 * lf_f16_to_f32((uint16_t)(bg_u & 0xffff)) + a1 * lf_f16_to_f32((uint16_t)(bg_u >> 16));
                    u_exp += a0 * lf_f16_to_f32((uint16_t)(bu_u & 0xffff)) + a1 * lf_f16_to_f32((uint16_t)(bu_u >> 16));
                }
            }
            printf("m=%d col=%d g_exp=%f u_exp=%f actual=%f expected=%f\n",
                   m, col, g_exp, u_exp, actual, (g_exp / (1.0f + expf(-g_exp))) * u_exp);
        }
    }
    for (int m = 0; m < 16; m++) {
        for (int col = 0; col < 16; col++) {
            float g_exp = 0.0f, u_exp = 0.0f;
            int b32 = col / 32;
            int sub_g = (col % 32) / 8;
            int lane = col % 8;
            for (int kb = 0; kb < k_blocks; kb++) {
                for (int i = 0; i < 8; i++) {
                    int k = kb * 16 + 2 * i;
                    float a0 = lf_f16_to_f32(A[(size_t)m * K + k + 0]);
                    float a1 = lf_f16_to_f32(A[(size_t)m * K + k + 1]);

                    uint32_t bg_u = B_gate[(size_t)b32 * b_block_stride + (size_t)kb * 256 + sub_g * 64 + i * 8 + lane];
                    float bg0 = lf_f16_to_f32((uint16_t)(bg_u & 0xffff));
                    float bg1 = lf_f16_to_f32((uint16_t)(bg_u >> 16));
                    g_exp += a0 * bg0 + a1 * bg1;

                    uint32_t bu_u = B_up[(size_t)b32 * b_block_stride + (size_t)kb * 256 + sub_g * 64 + i * 8 + lane];
                    float bu0 = lf_f16_to_f32((uint16_t)(bu_u & 0xffff));
                    float bu1 = lf_f16_to_f32((uint16_t)(bu_u >> 16));
                    u_exp += a0 * bu0 + a1 * bu1;
                }
            }
            float silu_g = g_exp / (1.0f + expf(-g_exp));
            float expected = silu_g * u_exp;
            float actual = lf_f16_to_f32(Dst_gpu[(size_t)m * ld_dst + col]);
            float err = fabsf(actual - expected);
            if (err > max_err) max_err = err;
        }
    }
    printf("Verification (16x16 corner): Max Error = %.5f (%s)\n",
           max_err, max_err < 0.1f ? "PASSED" : "FAILED");

    /* Warmup */
    for (int r = 0; r < 5; r++) {
        CHECK_ZE(zeCommandListAppendLaunchKernel(cl, krn, &gc, NULL, 0, NULL));
    }
    CHECK_ZE(zeCommandListHostSynchronize(cl, UINT64_MAX));

    /* Benchmark */
    int reps = 30;
    double t0 = get_time_sec();
    for (int r = 0; r < reps; r++) {
        CHECK_ZE(zeCommandListAppendLaunchKernel(cl, krn, &gc, NULL, 0, NULL));
    }
    CHECK_ZE(zeCommandListHostSynchronize(cl, UINT64_MAX));
    double t1 = get_time_sec();

    double avg_ms = ((t1 - t0) / reps) * 1000.0;
    /* Total FLOPs = 2 * M * K * N (gate) + 2 * M * K * N (up) + 4 * M * N (silu_mul) */
    double flops = 4.0 * (double)M * K * N;
    double tflops = (flops / 1e12) / (avg_ms * 1e-3);

    printf("Latency: %6.2f ms | Throughput: %6.2f TFLOPs (Combined Gate + Up + SiLU)\n", avg_ms, tflops);
    printf("Compared to unfused (Gate + Up + SiLU = 5.09 + 5.09 + 0.9 = 11.08 ms)\n");

    zeMemFree(ctx, A); zeMemFree(ctx, B_gate); zeMemFree(ctx, B_up); zeMemFree(ctx, Dst_gpu);
    zeKernelDestroy(krn); zeModuleDestroy(mod); zeCommandListDestroy(cl); zeContextDestroy(ctx);
    free(spv);
    return 0;
}
