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

    FILE *f = fopen("build/test_dpas_f16.spv", "rb");
    if (!f) { fprintf(stderr, "Cannot open build/test_dpas_f16.spv\n"); return 1; }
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
    ze_kernel_desc_t kd = { .stype = ZE_STRUCTURE_TYPE_KERNEL_DESC, .pKernelName = "test_dpas_f16_layout" };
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

    // Arbitrary test matrices in logical format:
    // A_logical[m, k]: 8 rows, 16 cols
    // B_logical[k, n]: 16 rows, 8 cols
    float A_log[8][16], B_log[16][8];
    for (int m = 0; m < 8; m++) {
        for (int k = 0; k < 16; k++) {
            A_log[m][k] = (float)(m + 1) * 0.3f - (float)k * 0.15f;
        }
    }
    for (int k = 0; k < 16; k++) {
        for (int n = 0; n < 8; n++) {
            B_log[k][n] = (float)(n + 1) * 0.4f + (float)k * 0.1f;
        }
    }

    // Pack into GPU layout:
    // Matrix A: For lane l in 0..7, row m in 0..7:
    // elem 2*m + 0 = A_log[m][2*l + 0]
    // elem 2*m + 1 = A_log[m][2*l + 1]
    for (int l = 0; l < 8; l++) {
        for (int m = 0; m < 8; m++) {
            A[l * 16 + 2 * m + 0] = lf_f32_to_f16(A_log[m][2 * l + 0]);
            A[l * 16 + 2 * m + 1] = lf_f32_to_f16(A_log[m][2 * l + 1]);
        }
    }

    // Matrix B: For lane n in 0..7, k in 0..15:
    // B[n * 16 + k] = B_log[k][n]
    for (int n = 0; n < 8; n++) {
        for (int k = 0; k < 16; k++) {
            B[n * 16 + k] = lf_f32_to_f16(B_log[k][n]);
        }
    }

    ze_group_count_t gc = { 1, 1, 1 };
    CHECK_ZE(zeCommandListAppendLaunchKernel(cl, krn, &gc, NULL, 0, NULL));
    CHECK_ZE(zeCommandListHostSynchronize(cl, UINT64_MAX));

    // Verify against CPU reference C_ref[m, n] = sum_k A_log[m][k] * B_log[k][n]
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

    printf("DPAS FP16 Full Matrix Verification: Max Error = %.6f (%s)\n",
           max_err, max_err < 0.05f ? "PASSED" : "FAILED");

    zeMemFree(ctx, C); zeMemFree(ctx, B); zeMemFree(ctx, A);
    zeKernelDestroy(krn); zeModuleDestroy(mod); zeCommandListDestroy(cl); zeContextDestroy(ctx);
    free(spv);
    return max_err < 0.05f ? 0 : 1;
}
