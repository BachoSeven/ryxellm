#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <level_zero/ze_api.h>
#include "quant.h"

#define CHECK_ZE(call) do { \
    ze_result_t r = (call); \
    if (r != ZE_RESULT_SUCCESS) { \
        fprintf(stderr, "Level Zero error 0x%x at %s:%d: %s\n", (int)r, __FILE__, __LINE__, #call); \
        exit(1); \
    } \
} while (0)

int main(void) {
    CHECK_ZE(zeInit(ZE_INIT_FLAG_GPU_ONLY));
    uint32_t ndrv = 1; ze_driver_handle_t drv; CHECK_ZE(zeDriverGet(&ndrv, &drv));
    uint32_t ndev = 1; ze_device_handle_t dev; CHECK_ZE(zeDeviceGet(drv, &ndev, &dev));
    ze_context_desc_t cd = { .stype = ZE_STRUCTURE_TYPE_CONTEXT_DESC };
    ze_context_handle_t ctx; CHECK_ZE(zeContextCreate(drv, &cd, &ctx));

    ze_command_queue_desc_t qd = { .stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC, .mode = ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS };
    ze_command_list_handle_t cl; CHECK_ZE(zeCommandListCreateImmediate(ctx, dev, &qd, &cl));

    FILE *f = fopen("build/test_dpas_block_read.spv", "rb");
    if (!f) { fprintf(stderr, "Cannot open build/test_dpas_block_read.spv\n"); return 1; }
    fseek(f, 0, SEEK_END); size_t spv_sz = ftell(f); fseek(f, 0, SEEK_SET);
    void *spv = malloc(spv_sz); fread(spv, 1, spv_sz, f); fclose(f);

    ze_module_desc_t md = {
        .stype = ZE_STRUCTURE_TYPE_MODULE_DESC,
        .format = ZE_MODULE_FORMAT_IL_SPIRV,
        .inputSize = spv_sz,
        .pInputModule = spv,
        .pBuildFlags = "-cl-std=CL2.0"
    };
    ze_module_handle_t mod; CHECK_ZE(zeModuleCreate(ctx, dev, &md, &mod, NULL));
    ze_kernel_desc_t kd = { .stype = ZE_STRUCTURE_TYPE_KERNEL_DESC, .pKernelName = "test_dpas_block_read_kernel" };
    ze_kernel_handle_t krn; CHECK_ZE(zeKernelCreate(mod, &kd, &krn));
    CHECK_ZE(zeKernelSetGroupSize(krn, 8, 1, 1));

    ze_host_mem_alloc_desc_t hd = { .stype = ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC, .flags = ZE_HOST_MEM_ALLOC_FLAG_BIAS_CACHED };
    uint16_t *A, *B;
    float *C;
    CHECK_ZE(zeMemAllocHost(ctx, &hd, 8 * 16 * 2, 64, (void **)&A));
    CHECK_ZE(zeMemAllocHost(ctx, &hd, 8 * 16 * 2, 64, (void **)&B));
    CHECK_ZE(zeMemAllocHost(ctx, &hd, 8 * 8 * 4, 64, (void **)&C));

    CHECK_ZE(zeKernelSetArgumentValue(krn, 0, sizeof(void *), &A));
    CHECK_ZE(zeKernelSetArgumentValue(krn, 1, sizeof(void *), &B));
    CHECK_ZE(zeKernelSetArgumentValue(krn, 2, sizeof(void *), &C));

    float A_log[8][16], B_log[16][8];
    for (int m = 0; m < 8; m++) {
        for (int k = 0; k < 16; k++) {
            A_log[m][k] = (float)(m + 1) * 0.3f - (float)k * 0.15f;
            A[m * 16 + k] = lf_f32_to_f16(A_log[m][k]); // Standard row-major!
        }
    }
    for (int k = 0; k < 16; k++) {
        for (int n = 0; n < 8; n++) {
            B_log[k][n] = (float)(n + 1) * 0.4f + (float)k * 0.1f;
        }
    }
    // B_packed layout for block_read8:
    // intel_sub_group_block_read8 reads 8 uints per lane.
    // The hardware block_read layout:
    // For 8 lanes reading 8 uints (total 64 uints = 128 halfs):
    // In memory, row 0..7 or col 0..7? Let's check!
    // Lane n gets uints: B_packed + n * 8 .. n * 8 + 7!
    // That's uint32_t B_u[8][8]: B_u[lane][i] where lane=col, i=k_pair.
    uint32_t *B_u = (uint32_t *)B;
    for (int n = 0; n < 8; n++) {
        for (int i = 0; i < 8; i++) {
            uint16_t h0 = lf_f32_to_f16(B_log[2 * i + 0][n]);
            uint16_t h1 = lf_f32_to_f16(B_log[2 * i + 1][n]);
            // Notice: block_read8: lane l reads element l from each row or block?
            // On Intel GPUs, intel_sub_group_block_read8 reads 8 consecutive 32-byte cachelines:
            // Cacheline r (r in 0..7) is distributed across lanes: lane l gets uint r!
            // Wait: intel_sub_group_block_read8 on pointer P:
            // uint8 res = block_read8(P):
            // res.s0 is from P[0..7] (lane l gets P[l])
            // res.s1 is from P[8..15] (lane l gets P[8 + l])
            // ...
            // res.s7 is from P[56..63] (lane l gets P[56 + l])
            // That means: lane l gets P[i * 8 + l]!
            // If lane l needs column l, then P[i * 8 + l] is column l, k_pair i!
            B_u[i * 8 + n] = (uint32_t)h0 | ((uint32_t)h1 << 16);
        }
    }

    ze_group_count_t gc = { 1, 1, 1 };
    CHECK_ZE(zeCommandListAppendLaunchKernel(cl, krn, &gc, NULL, 0, NULL));
    CHECK_ZE(zeCommandListHostSynchronize(cl, UINT64_MAX));

    float max_err = 0.0f;
    for (int m = 0; m < 8; m++) {
        for (int n = 0; n < 8; n++) {
            float expected = 0.0f;
            for (int k = 0; k < 16; k++) {
                expected += A_log[m][k] * B_log[k][n];
            }
            float actual = C[m * 8 + n];
            float err = fabsf(actual - expected);
            if (err > max_err) max_err = err;
        }
    }
    printf("Block-Read DPAS Verification: Max Error = %.6f (%s)\n",
           max_err, max_err < 0.01f ? "PASSED" : "FAILED");

    zeMemFree(ctx, C);
    zeMemFree(ctx, B);
    zeMemFree(ctx, A);
    zeKernelDestroy(krn);
    zeModuleDestroy(mod);
    zeCommandListDestroy(cl);
    zeContextDestroy(ctx);
    free(spv);
    return 0;
}
