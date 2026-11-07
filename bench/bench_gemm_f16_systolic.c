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

    FILE *f = fopen("build/gemm_f16_systolic.spv", "rb");
    if (!f) { fprintf(stderr, "Cannot open build/gemm_f16_systolic.spv\n"); return 1; }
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
    ze_kernel_desc_t kd128 = { .stype = ZE_STRUCTURE_TYPE_KERNEL_DESC, .pKernelName = "gemm_f16_systolic_64x128_db" };
    ze_kernel_handle_t krn128; CHECK_ZE(zeKernelCreate(mod, &kd128, &krn128));
    CHECK_ZE(zeKernelSetGroupSize(krn128, 64, 1, 1));

    ze_kernel_desc_t kd64 = { .stype = ZE_STRUCTURE_TYPE_KERNEL_DESC, .pKernelName = "gemm_f16_systolic_64x64_db" };
    ze_kernel_handle_t krn64; CHECK_ZE(zeKernelCreate(mod, &kd64, &krn64));
    CHECK_ZE(zeKernelSetGroupSize(krn64, 64, 1, 1));

    printf("========================================================================\n");
    printf("   Intel Arc FP16 Hardware Systolic GEMM Microbenchmark                 \n");
    printf("========================================================================\n");

    struct { int M, K, N; const char *name; } tests[] = {
        { 512, 2048, 7680, "FFN Gate / Up (M=512, K=2048, N=7680)" },
        { 512, 7680, 2048, "FFN Down      (M=512, K=7680, N=2048)" },
        { 512, 2048, 2048, "Attention QKV (M=512, K=2048, N=2048)" },
    };

    ze_host_mem_alloc_desc_t hd = { .stype = ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC, .flags = ZE_HOST_MEM_ALLOC_FLAG_BIAS_CACHED };

    for (int t = 0; t < 3; t++) {
        int M = tests[t].M;
        int K = tests[t].K;
        int N = tests[t].N;
        int ldc = N;

        printf("\nConfig: %s\n", tests[t].name);

        size_t a_halfs = (size_t)M * K;
        size_t b_uints = ((size_t)N / 8) * (K / 16) * 64;
        size_t c_floats = (size_t)M * N;

        uint16_t *A_row_major;
        uint32_t *B_packed;
        float *C_gpu;

        CHECK_ZE(zeMemAllocHost(ctx, &hd, a_halfs * sizeof(uint16_t), 64, (void **)&A_row_major));
        CHECK_ZE(zeMemAllocHost(ctx, &hd, b_uints * sizeof(uint32_t), 64, (void **)&B_packed));
        CHECK_ZE(zeMemAllocHost(ctx, &hd, c_floats * sizeof(float), 64, (void **)&C_gpu));

        uint64_t rnd = 12345ull;
        for (size_t i = 0; i < a_halfs; i++) {
            rnd = rnd * 6364136223846793005ull + 1442695040888963407ull;
            float val = (float)((int8_t)(rnd >> 24)) * 0.05f;
            A_row_major[i] = lf_f32_to_f16(val);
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
                    float v0 = (float)((int8_t)(rnd >> 24)) * 0.02f;
                    rnd = rnd * 6364136223846793005ull + 1442695040888963407ull;
                    float v1 = (float)((int8_t)(rnd >> 24)) * 0.02f;

                    uint16_t h0 = lf_f32_to_f16(v0);
                    uint16_t h1 = lf_f32_to_f16(v1);
                    B_packed[(size_t)b32 * b_block_stride + (size_t)kb * 256 + sub_g * 64 + i * 8 + lane] = (uint32_t)h0 | ((uint32_t)h1 << 16);
                }
            }
        }

        ze_kernel_handle_t krns[2] = { krn128, krn64 };
        int ntiles[2] = { 128, 64 };
        const char *knames[2] = { "64x128_db", "64x64_db " };

        for (int ki = 0; ki < 2; ki++) {
            ze_kernel_handle_t krn = krns[ki];
            int ntile = ntiles[ki];
            CHECK_ZE(zeKernelSetArgumentValue(krn, 0, sizeof(void *), &A_row_major));
            CHECK_ZE(zeKernelSetArgumentValue(krn, 1, sizeof(void *), &B_packed));
            CHECK_ZE(zeKernelSetArgumentValue(krn, 2, sizeof(void *), &C_gpu));
            CHECK_ZE(zeKernelSetArgumentValue(krn, 3, sizeof(M), &M));
            CHECK_ZE(zeKernelSetArgumentValue(krn, 4, sizeof(K), &K));
            CHECK_ZE(zeKernelSetArgumentValue(krn, 5, sizeof(N), &N));
            CHECK_ZE(zeKernelSetArgumentValue(krn, 6, sizeof(ldc), &ldc));

            ze_group_count_t gc = {
                .groupCountX = (uint32_t)((M + 63) / 64),
                .groupCountY = (uint32_t)((N + ntile - 1) / ntile),
                .groupCountZ = 1
            };

            memset(C_gpu, 0, c_floats * sizeof(float));
            CHECK_ZE(zeCommandListAppendLaunchKernel(cl, krn, &gc, NULL, 0, NULL));
            CHECK_ZE(zeCommandListHostSynchronize(cl, UINT64_MAX));

            float max_err = 0.0f;
            for (int m = 0; m < 16; m++) {
                for (int col = 0; col < 16; col++) {
                    float expected = 0.0f;
                    int b32 = col / 32;
                    int sub_g = (col % 32) / 8;
                    int lane = col % 8;
                    for (int kb = 0; kb < k_blocks; kb++) {
                        for (int i = 0; i < 8; i++) {
                            int k = kb * 16 + 2 * i;
                            float a0 = lf_f16_to_f32(A_row_major[(size_t)m * K + k + 0]);
                            float a1 = lf_f16_to_f32(A_row_major[(size_t)m * K + k + 1]);

                            uint32_t b_u = B_packed[(size_t)b32 * b_block_stride + (size_t)kb * 256 + sub_g * 64 + i * 8 + lane];
                            float b0 = lf_f16_to_f32((uint16_t)(b_u & 0xffff));
                            float b1 = lf_f16_to_f32((uint16_t)(b_u >> 16));

                            expected += a0 * b0 + a1 * b1;
                        }
                    }
                    float actual = C_gpu[(size_t)m * ldc + col];
                    float err = fabsf(actual - expected);
                    if (err > max_err) max_err = err;
                }
            }

            for (int w = 0; w < 5; w++) {
                CHECK_ZE(zeCommandListAppendLaunchKernel(cl, krn, &gc, NULL, 0, NULL));
            }
            CHECK_ZE(zeCommandListHostSynchronize(cl, UINT64_MAX));

            const int iters = 50;
            double t0 = get_time_sec();
            for (int it = 0; it < iters; it++) {
                CHECK_ZE(zeCommandListAppendLaunchKernel(cl, krn, &gc, NULL, 0, NULL));
            }
            CHECK_ZE(zeCommandListHostSynchronize(cl, UINT64_MAX));
            double dt = (get_time_sec() - t0) / iters;
            double latency_ms = dt * 1000.0;
            double tflops = (2.0 * (double)M * (double)K * (double)N) / dt / 1e12;

            printf("  [%s] MaxErr=%.5f (%s) | Latency: %6.2f ms | Throughput: %6.2f TFLOPs\n",
                   knames[ki], max_err, max_err < 0.1f ? "PASS" : "FAIL", latency_ms, tflops);
        }

        zeMemFree(ctx, C_gpu);
        zeMemFree(ctx, B_packed);
        zeMemFree(ctx, A_row_major);
    }

    zeKernelDestroy(krn128);
    zeKernelDestroy(krn64);
    zeModuleDestroy(mod);
    zeCommandListDestroy(cl);
    zeContextDestroy(ctx);
    free(spv);
    return 0;
}
