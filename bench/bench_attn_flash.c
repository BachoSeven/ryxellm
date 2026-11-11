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

static inline float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// CPU Reference for Causal Multi-Head / GQA Attention
static void cpu_attn_reference(
    const float *q, int ld_q,
    const uint16_t *kc,
    const uint16_t *vc,
    const float *gate, int ld_gate,
    uint16_t *out_f16, int ld_out,
    int pos0, int win, int cap_a, float scale,
    int n_tok, int H, int KV, int D)
{
    int grp = H / KV;
    for (int t = 0; t < n_tok; t++) {
        int p = pos0 + t;
        int k_start = (win > 0 && p + 1 > win) ? p + 1 - win : 0;
        int k_end   = p + 1;

        for (int h = 0; h < H; h++) {
            int kvh = h / grp;
            const float *qh = q + (size_t)t * ld_q + (size_t)h * D;

            float m = -INFINITY;
            float l = 0.0f;
            float acc[256] = { 0 };

            for (int k = k_start; k < k_end; k++) {
                int slot = win > 0 ? (k % cap_a) : k;
                const uint16_t *kh = kc + ((size_t)slot * KV + kvh) * D;
                const uint16_t *vh = vc + ((size_t)slot * KV + kvh) * D;

                float score = 0.0f;
                for (int d = 0; d < D; d++) {
                    score += qh[d] * lf_f16_to_f32(kh[d]);
                }
                score *= scale;

                float m_new = score > m ? score : m;
                float alpha = expf(m - m_new);
                float beta  = expf(score - m_new);
                l = l * alpha + beta;
                m = m_new;

                for (int d = 0; d < D; d++) {
                    acc[d] = acc[d] * alpha + beta * lf_f16_to_f32(vh[d]);
                }
            }

            float g = sigmoid(gate[(size_t)t * ld_gate + h]);
            float inv_l = l > 0.0f ? 1.0f / l : 0.0f;
            uint16_t *out_h = out_f16 + (size_t)t * ld_out + (size_t)h * D;
            for (int d = 0; d < D; d++) {
                out_h[d] = lf_f32_to_f16(acc[d] * inv_l * g);
            }
        }
    }
}

int main(int argc, char **argv) {
    (void)argc; (void)argv;
    CHECK_ZE(zeInit(ZE_INIT_FLAG_GPU_ONLY));
    uint32_t ndrv = 1; ze_driver_handle_t drv; CHECK_ZE(zeDriverGet(&ndrv, &drv));
    uint32_t ndev = 1; ze_device_handle_t dev; CHECK_ZE(zeDeviceGet(drv, &ndev, &dev));
    ze_context_desc_t cd = { .stype = ZE_STRUCTURE_TYPE_CONTEXT_DESC };
    ze_context_handle_t ctx; CHECK_ZE(zeContextCreate(drv, &cd, &ctx));

    ze_command_queue_desc_t qd = { .stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC, .mode = ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS };
    ze_command_list_handle_t cl; CHECK_ZE(zeCommandListCreateImmediate(ctx, dev, &qd, &cl));

    FILE *f = fopen("build/attn_flash_xmx.spv", "rb");
    if (!f) { fprintf(stderr, "Cannot open build/attn_flash_xmx.spv\n"); return 1; }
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

    ze_kernel_desc_t kd_base = { .stype = ZE_STRUCTURE_TYPE_KERNEL_DESC, .pKernelName = "attn_flash_baseline" };
    ze_kernel_handle_t krn_base; CHECK_ZE(zeKernelCreate(mod, &kd_base, &krn_base));
    CHECK_ZE(zeKernelSetGroupSize(krn_base, 64, 1, 1));

    ze_kernel_desc_t kd_xmx = { .stype = ZE_STRUCTURE_TYPE_KERNEL_DESC, .pKernelName = "attn_flash_xmx" };
    ze_kernel_handle_t krn_xmx;
    ze_result_t res_xmx = zeKernelCreate(mod, &kd_xmx, &krn_xmx);
    if (res_xmx == ZE_RESULT_SUCCESS) {
        CHECK_ZE(zeKernelSetGroupSize(krn_xmx, 64, 1, 1));
    } else {
        krn_xmx = NULL;
    }

    printf("=================================================================================\n");
    printf("   Intel Arc Level Zero FlashAttention Microbenchmark (Baseline vs XMX DPAS)    \n");
    printf("=================================================================================\n");

    const int H = 16, KV = 4, D = 128;
    const int n_tok = 512;
    const float scale = 1.0f / sqrtf((float)D);

    struct { int depth; int win; int cap; const char *desc; } configs[] = {
        { 0,     0,   16384 + 512, "Short-Context (depth=0)" },
        { 2048,  0,   16384 + 512, "Mid-Context   (depth=2048)" },
        { 8192,  0,   16384 + 512, "Long-Context  (depth=8192)" },
        { 16384, 0,   16384 + 512, "Max-Context   (depth=16384)" },
        { 2048,  256, 512,         "SWA Ring      (depth=2048, win=256)" },
    };
    int n_configs = sizeof(configs) / sizeof(configs[0]);

    ze_host_mem_alloc_desc_t hd = { .stype = ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC, .flags = ZE_HOST_MEM_ALLOC_FLAG_BIAS_CACHED };

    size_t q_sz = (size_t)n_tok * H * D * sizeof(float);
    size_t gate_sz = (size_t)n_tok * H * sizeof(float);
    size_t max_kv_slots = 16384 + 512;
    size_t kv_sz = (size_t)max_kv_slots * KV * D * sizeof(uint16_t);
    size_t out_sz = (size_t)n_tok * H * D * sizeof(uint16_t);

    float *q, *gate;
    uint16_t *kc, *vc, *out_base, *out_xmx, *out_ref;

    CHECK_ZE(zeMemAllocHost(ctx, &hd, q_sz, 64, (void **)&q));
    CHECK_ZE(zeMemAllocHost(ctx, &hd, gate_sz, 64, (void **)&gate));
    CHECK_ZE(zeMemAllocHost(ctx, &hd, kv_sz, 64, (void **)&kc));
    CHECK_ZE(zeMemAllocHost(ctx, &hd, kv_sz, 64, (void **)&vc));
    CHECK_ZE(zeMemAllocHost(ctx, &hd, out_sz, 64, (void **)&out_base));
    CHECK_ZE(zeMemAllocHost(ctx, &hd, out_sz, 64, (void **)&out_xmx));
    out_ref = (uint16_t *)malloc(out_sz);

    // Initialize inputs with pseudo-random values
    uint64_t rnd = 123456789ull;
    for (size_t i = 0; i < (size_t)n_tok * H * D; i++) {
        rnd = rnd * 6364136223846793005ull + 1442695040888963407ull;
        q[i] = (float)((int8_t)(rnd >> 24)) * 0.05f;
    }
    for (size_t i = 0; i < (size_t)n_tok * H; i++) {
        rnd = rnd * 6364136223846793005ull + 1442695040888963407ull;
        gate[i] = (float)((int8_t)(rnd >> 24)) * 0.05f;
    }
    for (size_t i = 0; i < (size_t)max_kv_slots * KV * D; i++) {
        rnd = rnd * 6364136223846793005ull + 1442695040888963407ull;
        kc[i] = lf_f32_to_f16((float)((int8_t)(rnd >> 24)) * 0.05f);
        rnd = rnd * 6364136223846793005ull + 1442695040888963407ull;
        vc[i] = lf_f32_to_f16((float)((int8_t)(rnd >> 24)) * 0.05f);
    }

    printf("%-28s | %-12s | %-12s | %-8s | %-10s\n",
           "Config", "Baseline", "XMX DPAS", "Speedup", "Accuracy");
    printf("---------------------------------------------------------------------------------\n");

    for (int ci = 0; ci < n_configs; ci++) {
        int depth = configs[ci].depth;
        int win   = configs[ci].win;
        int cap_a = configs[ci].cap;
        int ld_q = H * D;
        int ld_gate = H;
        int ld_out = H * D;
        float *null_out_f32 = NULL;

        // CPU reference for verification (first 64 tokens only for speed)
        int ref_toks = 64;
        cpu_attn_reference(q, ld_q, kc, vc, gate, ld_gate, out_ref, ld_out,
                           depth, win, cap_a, scale, ref_toks, H, KV, D);

        // Calculate FLOPs for n_tok
        double total_flops = 0.0;
        for (int t = 0; t < n_tok; t++) {
            int p = depth + t;
            int k_start = (win > 0 && p + 1 > win) ? p + 1 - win : 0;
            int k_len = p + 1 - k_start;
            total_flops += 4.0 * (double)D * (double)k_len * (double)H;
        }

        // --- Run Baseline ---
        ze_group_count_t gc_base = { (uint32_t)((H + 1) / 2), (uint32_t)((n_tok + 15) / 16), 1 };
        CHECK_ZE(zeKernelSetArgumentValue(krn_base, 0, sizeof(void *), &q));
        CHECK_ZE(zeKernelSetArgumentValue(krn_base, 1, sizeof(ld_q), &ld_q));
        CHECK_ZE(zeKernelSetArgumentValue(krn_base, 2, sizeof(void *), &kc));
        CHECK_ZE(zeKernelSetArgumentValue(krn_base, 3, sizeof(void *), &vc));
        CHECK_ZE(zeKernelSetArgumentValue(krn_base, 4, sizeof(void *), &gate));
        CHECK_ZE(zeKernelSetArgumentValue(krn_base, 5, sizeof(ld_gate), &ld_gate));
        CHECK_ZE(zeKernelSetArgumentValue(krn_base, 6, sizeof(void *), &null_out_f32));
        CHECK_ZE(zeKernelSetArgumentValue(krn_base, 7, sizeof(ld_out), &ld_out));
        CHECK_ZE(zeKernelSetArgumentValue(krn_base, 8, sizeof(void *), &out_base));
        CHECK_ZE(zeKernelSetArgumentValue(krn_base, 9, sizeof(depth), &depth));
        CHECK_ZE(zeKernelSetArgumentValue(krn_base, 10, sizeof(win), &win));
        CHECK_ZE(zeKernelSetArgumentValue(krn_base, 11, sizeof(cap_a), &cap_a));
        CHECK_ZE(zeKernelSetArgumentValue(krn_base, 12, sizeof(scale), &scale));
        CHECK_ZE(zeKernelSetArgumentValue(krn_base, 13, sizeof(n_tok), &n_tok));
        CHECK_ZE(zeKernelSetArgumentValue(krn_base, 14, sizeof(H), &H));
        CHECK_ZE(zeKernelSetArgumentValue(krn_base, 15, sizeof(KV), &KV));
        CHECK_ZE(zeKernelSetArgumentValue(krn_base, 16, sizeof(D), &D));

        // Warmup
        CHECK_ZE(zeCommandListAppendLaunchKernel(cl, krn_base, &gc_base, NULL, 0, NULL));
        CHECK_ZE(zeCommandListHostSynchronize(cl, UINT64_MAX));

        int reps = depth >= 8192 ? 5 : 10;
        double t0 = get_time_sec();
        for (int r = 0; r < reps; r++) {
            CHECK_ZE(zeCommandListAppendLaunchKernel(cl, krn_base, &gc_base, NULL, 0, NULL));
        }
        CHECK_ZE(zeCommandListHostSynchronize(cl, UINT64_MAX));
        double base_ms = (get_time_sec() - t0) * 1000.0 / reps;

        // Verify baseline vs CPU ref
        float base_max_err = 0.0f;
        for (size_t i = 0; i < (size_t)ref_toks * H * D; i++) {
            float err = fabsf(lf_f16_to_f32(out_base[i]) - lf_f16_to_f32(out_ref[i]));
            if (err > base_max_err) base_max_err = err;
        }

        // --- Run XMX Kernel if available ---
        double xmx_ms = 0.0;
        float xmx_max_err = 0.0f;
        char xmx_str[32] = "N/A";
        char spdup_str[32] = "N/A";
        char acc_str[32] = "N/A";

        if (krn_xmx) {
            ze_group_count_t gc_xmx = { (uint32_t)KV, (uint32_t)((n_tok + 15) / 16), 1 };
            CHECK_ZE(zeKernelSetArgumentValue(krn_xmx, 0, sizeof(void *), &q));
            CHECK_ZE(zeKernelSetArgumentValue(krn_xmx, 1, sizeof(ld_q), &ld_q));
            CHECK_ZE(zeKernelSetArgumentValue(krn_xmx, 2, sizeof(void *), &kc));
            CHECK_ZE(zeKernelSetArgumentValue(krn_xmx, 3, sizeof(void *), &vc));
            CHECK_ZE(zeKernelSetArgumentValue(krn_xmx, 4, sizeof(void *), &gate));
            CHECK_ZE(zeKernelSetArgumentValue(krn_xmx, 5, sizeof(ld_gate), &ld_gate));
            CHECK_ZE(zeKernelSetArgumentValue(krn_xmx, 6, sizeof(void *), &null_out_f32));
            CHECK_ZE(zeKernelSetArgumentValue(krn_xmx, 7, sizeof(ld_out), &ld_out));
            CHECK_ZE(zeKernelSetArgumentValue(krn_xmx, 8, sizeof(void *), &out_xmx));
            CHECK_ZE(zeKernelSetArgumentValue(krn_xmx, 9, sizeof(depth), &depth));
            CHECK_ZE(zeKernelSetArgumentValue(krn_xmx, 10, sizeof(win), &win));
            CHECK_ZE(zeKernelSetArgumentValue(krn_xmx, 11, sizeof(cap_a), &cap_a));
            CHECK_ZE(zeKernelSetArgumentValue(krn_xmx, 12, sizeof(scale), &scale));
            CHECK_ZE(zeKernelSetArgumentValue(krn_xmx, 13, sizeof(n_tok), &n_tok));
            CHECK_ZE(zeKernelSetArgumentValue(krn_xmx, 14, sizeof(H), &H));
            CHECK_ZE(zeKernelSetArgumentValue(krn_xmx, 15, sizeof(KV), &KV));
            CHECK_ZE(zeKernelSetArgumentValue(krn_xmx, 16, sizeof(D), &D));

            // Warmup
            CHECK_ZE(zeCommandListAppendLaunchKernel(cl, krn_xmx, &gc_xmx, NULL, 0, NULL));
            CHECK_ZE(zeCommandListHostSynchronize(cl, UINT64_MAX));

            t0 = get_time_sec();
            for (int r = 0; r < reps; r++) {
                CHECK_ZE(zeCommandListAppendLaunchKernel(cl, krn_xmx, &gc_xmx, NULL, 0, NULL));
            }
            CHECK_ZE(zeCommandListHostSynchronize(cl, UINT64_MAX));
            xmx_ms = (get_time_sec() - t0) * 1000.0 / reps;

            for (size_t i = 0; i < (size_t)ref_toks * H * D; i++) {
                float err = fabsf(lf_f16_to_f32(out_xmx[i]) - lf_f16_to_f32(out_ref[i]));
                if (err > xmx_max_err) xmx_max_err = err;
            }

            double xmx_tflops = (total_flops / (xmx_ms * 1e-3)) * 1e-12;
            snprintf(xmx_str, sizeof(xmx_str), "%.2f ms (%.1fT)", xmx_ms, xmx_tflops);
            snprintf(spdup_str, sizeof(spdup_str), "%.2fx", base_ms / xmx_ms);
            snprintf(acc_str, sizeof(acc_str), "err=%.4f", xmx_max_err);
        }

        double base_tflops = (total_flops / (base_ms * 1e-3)) * 1e-12;
        char base_str[32];
        snprintf(base_str, sizeof(base_str), "%.2f ms (%.1fT)", base_ms, base_tflops);

        printf("%-28s | %-12s | %-12s | %-8s | %-10s\n",
               configs[ci].desc, base_str, xmx_str, spdup_str, acc_str);
    }

    free(out_ref);
    zeMemFree(ctx, out_xmx);
    zeMemFree(ctx, out_base);
    zeMemFree(ctx, vc);
    zeMemFree(ctx, kc);
    zeMemFree(ctx, gate);
    zeMemFree(ctx, q);
    if (krn_xmx) zeKernelDestroy(krn_xmx);
    zeKernelDestroy(krn_base);
    zeModuleDestroy(mod);
    zeCommandListDestroy(cl);
    zeContextDestroy(ctx);
    free(spv);
    return 0;
}
