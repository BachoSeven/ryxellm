#define _GNU_SOURCE
#include "gpu.h"
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <time.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/mman.h>

#if defined(LFMX_HAVE_GPU)
#include <dlfcn.h>
#include <level_zero/ze_api.h>
#include "gpu_spv.h"

typedef ze_result_t (*pfn_zeInit)(ze_init_flags_t);
typedef ze_result_t (*pfn_zeDriverGet)(uint32_t *, ze_driver_handle_t *);
typedef ze_result_t (*pfn_zeDeviceGet)(ze_driver_handle_t, uint32_t *, ze_device_handle_t *);
typedef ze_result_t (*pfn_zeDeviceGetProperties)(ze_device_handle_t, ze_device_properties_t *);
typedef ze_result_t (*pfn_zeContextCreate)(ze_driver_handle_t, const ze_context_desc_t *, ze_context_handle_t *);
typedef ze_result_t (*pfn_zeContextMakeMemoryResident)(ze_context_handle_t, ze_device_handle_t, void *, size_t);
typedef ze_result_t (*pfn_zeMemAllocHost)(ze_context_handle_t, const ze_host_mem_alloc_desc_t *, size_t, size_t, void **);
typedef ze_result_t (*pfn_zeMemFree)(ze_context_handle_t, void *);
typedef ze_result_t (*pfn_zeModuleCreate)(ze_context_handle_t, ze_device_handle_t, const ze_module_desc_t *, ze_module_handle_t *, ze_module_build_log_handle_t *);
typedef ze_result_t (*pfn_zeCommandListCreateImmediate)(ze_context_handle_t, ze_device_handle_t, const ze_command_queue_desc_t *, ze_command_list_handle_t *);
typedef ze_result_t (*pfn_zeCommandListDestroy)(ze_command_list_handle_t);
typedef ze_result_t (*pfn_zeCommandListAppendLaunchKernel)(ze_command_list_handle_t, ze_kernel_handle_t, const ze_group_count_t *, ze_event_handle_t, uint32_t, ze_event_handle_t *);
typedef ze_result_t (*pfn_zeCommandListAppendBarrier)(ze_command_list_handle_t, ze_event_handle_t, uint32_t, ze_event_handle_t *);
typedef ze_result_t (*pfn_zeCommandListHostSynchronize)(ze_command_list_handle_t, uint64_t);
typedef ze_result_t (*pfn_zeKernelCreate)(ze_module_handle_t, const ze_kernel_desc_t *, ze_kernel_handle_t *);
typedef ze_result_t (*pfn_zeKernelDestroy)(ze_kernel_handle_t);
typedef ze_result_t (*pfn_zeKernelSetGroupSize)(ze_kernel_handle_t, uint32_t, uint32_t, uint32_t);
typedef ze_result_t (*pfn_zeKernelSetArgumentValue)(ze_kernel_handle_t, uint32_t, size_t, const void *);
typedef ze_result_t (*pfn_zeEventPoolCreate)(ze_context_handle_t, const ze_event_pool_desc_t *, uint32_t, ze_device_handle_t *, ze_event_pool_handle_t *);
typedef ze_result_t (*pfn_zeEventPoolDestroy)(ze_event_pool_handle_t);
typedef ze_result_t (*pfn_zeEventCreate)(ze_event_pool_handle_t, const ze_event_desc_t *, ze_event_handle_t *);
typedef ze_result_t (*pfn_zeEventDestroy)(ze_event_handle_t);
typedef ze_result_t (*pfn_zeEventHostReset)(ze_event_handle_t);
typedef ze_result_t (*pfn_zeEventHostSynchronize)(ze_event_handle_t, uint64_t);
typedef ze_result_t (*pfn_zeEventQueryStatus)(ze_event_handle_t);
typedef ze_result_t (*pfn_zeCommandListAppendSignalEvent)(ze_command_list_handle_t, ze_event_handle_t);

static struct {
    int ok;
    void *lib;
    ze_driver_handle_t drv;
    ze_device_handle_t dev;
    ze_context_handle_t ctx;
    ze_module_handle_t mod;
    ze_module_handle_t mod_fast;
    pfn_zeInit Init;
    pfn_zeDriverGet DriverGet;
    pfn_zeDeviceGet DeviceGet;
    pfn_zeDeviceGetProperties DeviceGetProperties;
    pfn_zeContextCreate ContextCreate;
    pfn_zeContextMakeMemoryResident ContextMakeMemoryResident;
    pfn_zeMemAllocHost MemAllocHost;
    pfn_zeMemFree MemFree;
    pfn_zeModuleCreate ModuleCreate;
    pfn_zeCommandListCreateImmediate CommandListCreateImmediate;
    pfn_zeCommandListDestroy CommandListDestroy;
    pfn_zeCommandListAppendLaunchKernel CommandListAppendLaunchKernel;
    pfn_zeCommandListAppendBarrier CommandListAppendBarrier;
    pfn_zeCommandListHostSynchronize CommandListHostSynchronize;
    pfn_zeKernelCreate KernelCreate;
    pfn_zeKernelDestroy KernelDestroy;
    pfn_zeKernelSetGroupSize KernelSetGroupSize;
    pfn_zeKernelSetArgumentValue KernelSetArgumentValue;
    pfn_zeEventPoolCreate EventPoolCreate;
    pfn_zeEventPoolDestroy EventPoolDestroy;
    pfn_zeEventCreate EventCreate;
    pfn_zeEventDestroy EventDestroy;
    pfn_zeEventHostReset EventHostReset;
    pfn_zeEventHostSynchronize EventHostSynchronize;
    pfn_zeEventQueryStatus EventQueryStatus;
    ze_result_t (*EventQueryKernelTimestamp)(ze_event_handle_t, ze_kernel_timestamp_result_t *);
    pfn_zeCommandListAppendSignalEvent CommandListAppendSignalEvent;
} g_ze;

static pthread_once_t g_ze_once = PTHREAD_ONCE_INIT;

struct lfm_gpu {
    ze_command_list_handle_t cl;
    ze_kernel_handle_t krn8, krn16, krn32, krn64;
    ze_kernel_handle_t krn_q4_1_8, krn_q5_k_8, krn_q8_8;
    ze_kernel_handle_t krn_norm_quant, krn_head_softcap;
    ze_kernel_handle_t krn_silu_mul_quant;
    ze_kernel_handle_t krn_postnorm_res;
    ze_kernel_handle_t krn_fused_add_rmsnorm_q8;
    ze_kernel_handle_t krn_quant_q8;
    ze_kernel_handle_t krn_short_conv;
    ze_kernel_handle_t krn_attn_qk_prep;
    ze_kernel_handle_t krn_attn_flash;
    ze_kernel_handle_t krn_attn_flash_gen;
    ze_kernel_handle_t krn_attn_flash_xmx;
    ze_kernel_handle_t krn_attn_flash_xmx_d256;
    ze_kernel_handle_t krn_attn_flash_xmx_d512;
    ze_kernel_handle_t krn_q4_1_16, krn_q4_1_32, krn_q4_1_64;
    ze_kernel_handle_t krn_q5_k_16, krn_q5_k_32, krn_q5_k_64;
    ze_kernel_handle_t krn_q8_16, krn_q8_32, krn_q8_64;
    ze_kernel_handle_t krn_q4_gate_up_act_8;
    ze_kernel_handle_t krn_q4_gate_up_act_64;
    ze_kernel_handle_t krn_f16_systolic;
    ze_kernel_handle_t krn_rmsnorm_f16;
    ze_kernel_handle_t krn_fused_add_rmsnorm_f16;
    ze_kernel_handle_t krn_silu_mul_f16;
    ze_kernel_handle_t krn_gemm_gate_up_silu_f16;
    ze_kernel_handle_t krn_quant_f16;
    ze_kernel_handle_t krn_split_q_gate;
    ze_kernel_handle_t krn_gdn_prep;
    ze_kernel_handle_t krn_gdn_prep_q8;
    ze_kernel_handle_t krn_gdn_conv;
    ze_kernel_handle_t krn_gdn_l2;
    ze_kernel_handle_t krn_gdn_rec;
    ze_kernel_handle_t krn_gdn_norm;
    ze_kernel_handle_t krn_q4_f16_64;
    ze_kernel_handle_t krn_q4_1_f16_8;
    ze_kernel_handle_t krn_q4_1_f16_16;
    ze_kernel_handle_t krn_q4_1_f16_64;
    ze_kernel_handle_t krn_q5_k_f16_64;
    ze_kernel_handle_t krn_q6_k_f16_64;
    ze_kernel_handle_t krn_q6_k_q8_gemv, krn_q6_k_compact, krn_q6_k_two_rows;
    const void *compact_source;
    void *compact_weights;
    int compact_in, compact_out;
    int head_variant, head_timing;
    unsigned head_calls;
    ze_event_pool_handle_t head_event_pool;
    ze_event_handle_t head_event;
    ze_device_properties_t head_properties;
    ze_kernel_handle_t krn_q8_f16_8;
    ze_kernel_handle_t krn_q8_f16_16;
    ze_kernel_handle_t krn_q8_f16_64;
    ze_kernel_handle_t krn_q4_f16_gate_up_act_64;
    ze_kernel_handle_t krn_q4_f16_gu_2d;
    ze_kernel_handle_t krn_q8_f16_gu_2d;
    int gu_2d_min;  /* LFMX_GPU_GU_2D_MIN: min n_tok for the 2D kernels */
    int gu_2d;   /* LFMX_GPU_GU_2D: 1 = 2D SLM fused gate+up+act kernels (default) */
    ze_kernel_handle_t krn_q4_f32_64;
    ze_kernel_handle_t krn_q4_1_f32_64;
    ze_kernel_handle_t krn_q5_k_f32_64;
    ze_kernel_handle_t krn_q8_f32_64;
    ze_kernel_handle_t krn_q4_f32_gate_up_act_64;
    ze_kernel_handle_t krn_rmsnorm_f32;
    ze_kernel_handle_t krn_fused_add_rmsnorm_f32;
    ze_kernel_handle_t krn_silu_mul_f32;
    ze_kernel_handle_t krn_gdn_prep_f32;
    ze_kernel_handle_t krn_gdn_prep_beta_alpha_proj;
    ze_kernel_handle_t krn_iq4_nl_f16_8;
    ze_kernel_handle_t krn_iq4_nl_f16_16;
    ze_kernel_handle_t krn_iq4_nl_f16_64;
    ze_kernel_handle_t krn_nvfp4_f16_8;
    ze_kernel_handle_t krn_nvfp4_f16_16;
    ze_kernel_handle_t krn_nvfp4_f16_64;
    ze_kernel_handle_t krn_bf16_f16;
    ze_kernel_handle_t krn_bf16_f16_8;
    ze_kernel_handle_t krn_bf16_f16_16;
    ze_kernel_handle_t krn_bf16_f16_64;
    ze_kernel_handle_t krn_ptq1_0_f16_64, krn_ptq1_0_f32_64, krn_ptq1_0_64;
    ze_kernel_handle_t krn_ptq1_0_gate_up_had128;
    ze_kernel_handle_t krn_hadamard_f16, krn_hadamard_f16_q8, krn_hadamard128_f16_q8, krn_hadamard_f32;
    ze_kernel_handle_t krn_rmsnorm_had128_q8, krn_fused_add_rmsnorm_had128_q8, krn_gdn_norm_gate_had128_q8;
    ze_kernel_handle_t krn_ink_copy, krn_ink_add, krn_ink_mix;
    ze_kernel_handle_t krn_ink_ctrl_norm, krn_ink_ctrl_down, krn_ink_ctrl_apply;
    ze_kernel_handle_t krn_ink_conv1d, krn_ink_clip_tau, krn_ink_kv_store;
    ze_kernel_handle_t krn_ink_rel_table, krn_ink_attn, krn_ink_situ, krn_ink_scatter;
    ze_kernel_handle_t krn_ink_moe_route, krn_ink_moe_plan, krn_ink_moe_scatter_in, krn_ink_moe_scatter_in_h;
    ze_kernel_handle_t krn_nvfp4_f16_grouped_8, krn_nvfp4_f16_grouped_16;
    ze_kernel_handle_t krn_q8_f16_grouped_8, krn_q8_f16_grouped_16;
    ze_kernel_handle_t krn_iq4_nl_f16_grouped_8, krn_iq4_nl_f16_grouped_16, krn_iq4_nl_f16_grouped_32;
    ze_kernel_handle_t krn_iq4_nl_f16_grouped_gu_silu_8, krn_iq4_nl_f16_grouped_gu_silu_16, krn_iq4_nl_f16_grouped_gu_silu_32, krn_iq4_nl_f16_grouped_gu_silu_64;
    ze_kernel_handle_t krn_q4_1_f16_grouped_8, krn_q4_1_f16_grouped_16, krn_q4_1_f16_grouped_32, krn_q4_1_f16_grouped_64;
    ze_kernel_handle_t krn_q4_hc_norm_f16, krn_q4_hc_silu_split_f16, krn_q4_hc_mix_out;
    ze_kernel_handle_t krn_q4_hc_combine, krn_q4_shexp_gate_add;
    ze_kernel_handle_t krn_q4_qsa_copy_kraw, krn_q4_qsa_pool_norm_rope;
    ze_kernel_handle_t krn_vis_layernorm_f16, krn_vis_bias_gelu_f16;
    ze_kernel_handle_t krn_vis_bias_add_res, krn_vis_add_bias_f32;
    ze_kernel_handle_t krn_vis_qkv_prep_rope, krn_vis_attn_bidir_f16, krn_vis_attn_bidir_xmx_f16;
    ze_kernel_handle_t krn_vis_conv2d_spatial_f16, krn_vis_merge_norm_f16;
    ze_event_pool_handle_t ev_pool;
    ze_event_handle_t ev[LFM_MAX_LAYERS];
    ze_event_handle_t moe_ev[2];
    int ev_count;
};

static int env_explicitly_off(void) {
    const char *s = getenv("LFMX_GPU");
    if (!s || !*s) return 0;
    return !strcmp(s, "0") || !strcasecmp(s, "off") || !strcasecmp(s, "false") || !strcasecmp(s, "no");
}

static void ze_global_init(void) {
    if (env_explicitly_off()) return;
#if defined(__SANITIZE_ADDRESS__)
    const char *s = getenv("LFMX_GPU");
    if (!s || strcasecmp(s, "force") != 0) return;
#endif
    void *lib = dlopen("libze_loader.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!lib) return;
    g_ze.lib = lib;
#define LOAD(fn) do { *(void **)(&g_ze.fn) = dlsym(lib, "ze" #fn); if (!g_ze.fn) return; } while (0)
    LOAD(Init); LOAD(DriverGet); LOAD(DeviceGet); LOAD(DeviceGetProperties);
    LOAD(ContextCreate); LOAD(ContextMakeMemoryResident); LOAD(MemAllocHost); LOAD(MemFree);
    LOAD(ModuleCreate); LOAD(CommandListCreateImmediate); LOAD(CommandListDestroy);
    LOAD(CommandListAppendLaunchKernel); LOAD(CommandListAppendBarrier); LOAD(CommandListHostSynchronize);
    LOAD(KernelCreate); LOAD(KernelDestroy); LOAD(KernelSetGroupSize); LOAD(KernelSetArgumentValue);
#undef LOAD
    *(void **)(&g_ze.EventPoolCreate) = dlsym(lib, "zeEventPoolCreate");
    *(void **)(&g_ze.EventPoolDestroy) = dlsym(lib, "zeEventPoolDestroy");
    *(void **)(&g_ze.EventCreate) = dlsym(lib, "zeEventCreate");
    *(void **)(&g_ze.EventDestroy) = dlsym(lib, "zeEventDestroy");
    *(void **)(&g_ze.EventHostReset) = dlsym(lib, "zeEventHostReset");
    *(void **)(&g_ze.EventHostSynchronize) = dlsym(lib, "zeEventHostSynchronize");
    *(void **)(&g_ze.EventQueryKernelTimestamp) = dlsym(lib, "zeEventQueryKernelTimestamp");
    *(void **)(&g_ze.EventQueryStatus) = dlsym(lib, "zeEventQueryStatus");
    *(void **)(&g_ze.CommandListAppendSignalEvent) = dlsym(lib, "zeCommandListAppendSignalEvent");

    if (g_ze.Init(ZE_INIT_FLAG_GPU_ONLY) != ZE_RESULT_SUCCESS) return;
    uint32_t ndrv = 0;
    if (g_ze.DriverGet(&ndrv, NULL) != ZE_RESULT_SUCCESS || ndrv == 0) return;
    if (ndrv > 8) ndrv = 8;
    ze_driver_handle_t drvs[8];
    if (g_ze.DriverGet(&ndrv, drvs) != ZE_RESULT_SUCCESS) return;

    ze_driver_handle_t picked_drv = NULL;
    ze_device_handle_t picked_dev = NULL;
    for (uint32_t d = 0; d < ndrv && !picked_dev; d++) {
        uint32_t ndev = 0;
        if (g_ze.DeviceGet(drvs[d], &ndev, NULL) != ZE_RESULT_SUCCESS || ndev == 0) continue;
        if (ndev > 8) ndev = 8;
        ze_device_handle_t devs[8];
        if (g_ze.DeviceGet(drvs[d], &ndev, devs) != ZE_RESULT_SUCCESS) continue;
        for (uint32_t i = 0; i < ndev; i++) {
            ze_device_properties_t prop = { .stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES };
            if (g_ze.DeviceGetProperties(devs[i], &prop) != ZE_RESULT_SUCCESS) continue;
            if (prop.type == ZE_DEVICE_TYPE_GPU && prop.vendorId == 0x8086) {
                picked_drv = drvs[d];
                picked_dev = devs[i];
                break;
            }
        }
    }
    if (!picked_dev) return;

    ze_context_desc_t cdesc = { .stype = ZE_STRUCTURE_TYPE_CONTEXT_DESC };
    ze_context_handle_t ctx = NULL;
    if (g_ze.ContextCreate(picked_drv, &cdesc, &ctx) != ZE_RESULT_SUCCESS) return;

    ze_module_desc_t mdesc = {
        .stype = ZE_STRUCTURE_TYPE_MODULE_DESC,
        .format = ZE_MODULE_FORMAT_IL_SPIRV,
        .inputSize = sizeof(lfm_gpu_spv),
        .pInputModule = lfm_gpu_spv,
        .pBuildFlags = "-cl-std=CL2.0 -ze-opt-large-register-file"
    };
    ze_module_handle_t mod = NULL;
    if (g_ze.ModuleCreate(ctx, picked_dev, &mdesc, &mod, NULL) != ZE_RESULT_SUCCESS) return;

    ze_module_desc_t mdesc_fast = {
        .stype = ZE_STRUCTURE_TYPE_MODULE_DESC,
        .format = ZE_MODULE_FORMAT_IL_SPIRV,
        .inputSize = sizeof(lfm_gpu_spv),
        .pInputModule = lfm_gpu_spv,
        .pBuildFlags = "-cl-std=CL2.0"
    };
    ze_module_handle_t mod_fast = NULL;
    if (g_ze.ModuleCreate(ctx, picked_dev, &mdesc_fast, &mod_fast, NULL) != ZE_RESULT_SUCCESS)
        mod_fast = mod;

    g_ze.drv = picked_drv;
    g_ze.dev = picked_dev;
    g_ze.ctx = ctx;
    g_ze.mod = mod;
    g_ze.mod_fast = mod_fast;
    g_ze.ok  = 1;
}

int lfm_gpu_available(void) {
    pthread_once(&g_ze_once, ze_global_init);
    return g_ze.ok;
}

void *lfm_gpu_alloc_host(size_t size, size_t align, int *is_gpu) {
    if (is_gpu) *is_gpu = 0;
    size_t sz = size ? size : 64;
    if (lfm_gpu_available()) {
        size_t ze_align = align < 64 ? 64 : (align > 65536 ? 65536 : align);
        ze_host_mem_alloc_desc_t hd = {
            .stype = ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC,
            .flags = ZE_HOST_MEM_ALLOC_FLAG_BIAS_CACHED
        };
        void *p = NULL;
        if (g_ze.MemAllocHost(g_ze.ctx, &hd, sz, ze_align, &p) == ZE_RESULT_SUCCESS && p) {
            if (sz >= (2u << 20)) madvise(p, sz, MADV_HUGEPAGE);
            if (sz >= (1u << 20)) (void)g_ze.ContextMakeMemoryResident(g_ze.ctx, g_ze.dev, p, sz);
            if (is_gpu) *is_gpu = 1;
            return p;
        }
    }
    void *p = NULL;
    size_t ca = align < 64 ? 64 : align;
    if (sz >= (2u << 20) && ca < (2u << 20)) ca = (2u << 20);
    if (posix_memalign(&p, ca, sz)) return NULL;
    if (sz >= (2u << 20)) madvise(p, sz, MADV_HUGEPAGE);
    return p;
}

void lfm_gpu_free_host(void *ptr, int is_gpu) {
    if (!ptr) return;
    if (is_gpu && g_ze.ok) {
        (void)g_ze.MemFree(g_ze.ctx, ptr);
    } else {
        free(ptr);
    }
}

lfm_gpu *lfm_gpu_new(void) {
    if (!lfm_gpu_available()) return NULL;
    lfm_gpu *g = calloc(1, sizeof *g);
    if (!g) return NULL;
    {
        const char *e2 = getenv("LFMX_GPU_GU_2D");
        g->gu_2d = e2 ? atoi(e2) : 1;   /* 0 = old kernels, 1 = 2D where it wins (Q8_0), 2 = force 2D (Q4_0 too) */
        const char *em = getenv("LFMX_GPU_GU_2D_MIN");
        g->gu_2d_min = em ? atoi(em) : 1;
    }
    ze_command_queue_desc_t qd = {
        .stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC,
        .flags = ZE_COMMAND_QUEUE_FLAG_IN_ORDER,
        .mode = ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS
    };
    if (g_ze.CommandListCreateImmediate(g_ze.ctx, g_ze.dev, &qd, &g->cl) != ZE_RESULT_SUCCESS) {
        free(g); return NULL;
    }
    ze_kernel_desc_t kd8   = { .stype = ZE_STRUCTURE_TYPE_KERNEL_DESC, .pKernelName = "gemm_q4_xmx_slm8" };
    ze_kernel_desc_t kd_q4_1_8 = { .stype = ZE_STRUCTURE_TYPE_KERNEL_DESC, .pKernelName = "gemm_q4_1_xmx_slm8" };
    ze_kernel_desc_t kd_q5_k_8 = { .stype = ZE_STRUCTURE_TYPE_KERNEL_DESC, .pKernelName = "gemm_q5_k_xmx_slm8" };
    ze_kernel_desc_t kd_q8_8 = { .stype = ZE_STRUCTURE_TYPE_KERNEL_DESC, .pKernelName = "gemm_q8_xmx_slm8" };
    ze_kernel_desc_t kd16  = { .stype = ZE_STRUCTURE_TYPE_KERNEL_DESC, .pKernelName = "gemm_q4_xmx_slm16" };
    ze_kernel_desc_t kd32  = { .stype = ZE_STRUCTURE_TYPE_KERNEL_DESC, .pKernelName = "gemm_q4_xmx_slm32" };
    ze_kernel_desc_t kd64  = { .stype = ZE_STRUCTURE_TYPE_KERNEL_DESC, .pKernelName = "gemm_q4_xmx_slm64" };
    ze_kernel_desc_t k_norm  = { .stype = ZE_STRUCTURE_TYPE_KERNEL_DESC, .pKernelName = "rmsnorm_quant" };
    ze_kernel_desc_t k_head_cap = { .stype = ZE_STRUCTURE_TYPE_KERNEL_DESC, .pKernelName = "head_softcap" };
    ze_kernel_desc_t k_silu  = { .stype = ZE_STRUCTURE_TYPE_KERNEL_DESC, .pKernelName = "silu_mul_quant" };
    ze_kernel_desc_t k_post  = { .stype = ZE_STRUCTURE_TYPE_KERNEL_DESC, .pKernelName = "postnorm_res" };
    ze_kernel_desc_t k_quant = { .stype = ZE_STRUCTURE_TYPE_KERNEL_DESC, .pKernelName = "quant_q8" };
    ze_kernel_desc_t k_conv  = { .stype = ZE_STRUCTURE_TYPE_KERNEL_DESC, .pKernelName = "short_conv_1d" };
    ze_kernel_desc_t k_qk    = { .stype = ZE_STRUCTURE_TYPE_KERNEL_DESC, .pKernelName = "attn_qk_prep" };
    ze_kernel_desc_t k_fa    = { .stype = ZE_STRUCTURE_TYPE_KERNEL_DESC, .pKernelName = "attn_flash" };
    ze_kernel_desc_t k_fa_g  = { .stype = ZE_STRUCTURE_TYPE_KERNEL_DESC, .pKernelName = "attn_flash_gen" };
    ze_kernel_desc_t k_fa_xmx = { .stype = ZE_STRUCTURE_TYPE_KERNEL_DESC, .pKernelName = "attn_flash_xmx" };
    ze_kernel_desc_t k_f16   = { .stype = ZE_STRUCTURE_TYPE_KERNEL_DESC, .pKernelName = "gemm_f16_systolic_64x128" };
    ze_kernel_desc_t k_norm_f16 = { .stype = ZE_STRUCTURE_TYPE_KERNEL_DESC, .pKernelName = "rmsnorm_to_f16" };
    ze_kernel_desc_t k_fused_norm = { .stype = ZE_STRUCTURE_TYPE_KERNEL_DESC, .pKernelName = "fused_add_rmsnorm_f16" };
    ze_kernel_desc_t k_silu_f16 = { .stype = ZE_STRUCTURE_TYPE_KERNEL_DESC, .pKernelName = "silu_mul_to_f16" };
    ze_kernel_desc_t k_gu_silu  = { .stype = ZE_STRUCTURE_TYPE_KERNEL_DESC, .pKernelName = "gemm_f16_gate_up_silu_64x64" };
    ze_kernel_desc_t k_q_f16    = { .stype = ZE_STRUCTURE_TYPE_KERNEL_DESC, .pKernelName = "quant_to_f16" };
    ze_kernel_desc_t k_split_q  = { .stype = ZE_STRUCTURE_TYPE_KERNEL_DESC, .pKernelName = "split_q_gate" };
    ze_kernel_desc_t k_gdn_prep = { .stype = ZE_STRUCTURE_TYPE_KERNEL_DESC, .pKernelName = "gdn_prep_alpha_beta" };
    ze_kernel_desc_t k_gdn_prep_q8 = { .stype = ZE_STRUCTURE_TYPE_KERNEL_DESC, .pKernelName = "gdn_prep_alpha_beta_q8" };
    ze_kernel_desc_t k_gdn_conv = { .stype = ZE_STRUCTURE_TYPE_KERNEL_DESC, .pKernelName = "gdn_conv_silu" };
    ze_kernel_desc_t k_gdn_l2   = { .stype = ZE_STRUCTURE_TYPE_KERNEL_DESC, .pKernelName = "gdn_l2_norm_qk" };
    ze_kernel_desc_t k_gdn_rec  = { .stype = ZE_STRUCTURE_TYPE_KERNEL_DESC, .pKernelName = "gdn_recurrence_v2" };
    ze_kernel_desc_t k_gdn_norm = { .stype = ZE_STRUCTURE_TYPE_KERNEL_DESC, .pKernelName = "gdn_norm_gate" };
    struct { ze_kernel_handle_t *dst; const char *name; } extra_krns[] = {
        { &g->krn_fused_add_rmsnorm_q8, "fused_add_rmsnorm_q8" },
        { &g->krn_attn_flash_xmx_d256, "attn_flash_xmx_d256" },
        { &g->krn_attn_flash_xmx_d512, "attn_flash_xmx_d512" },
        { &g->krn_q4_1_16,             "gemm_q4_1_xmx_slm16" },
        { &g->krn_q4_1_32,             "gemm_q4_1_xmx_slm32" },
        { &g->krn_q4_1_64,             "gemm_q4_1_xmx_slm64" },
        { &g->krn_q5_k_16,             "gemm_q5_k_xmx_slm16" },
        { &g->krn_q5_k_32,             "gemm_q5_k_xmx_slm32" },
        { &g->krn_q5_k_64,             "gemm_q5_k_xmx_slm64" },
        { &g->krn_q8_16,               "gemm_q8_0_xmx_slm16" },
        { &g->krn_q8_32,               "gemm_q8_0_xmx_slm32" },
        { &g->krn_q8_64,               "gemm_q8_0_xmx_slm64" },
        { &g->krn_q4_gate_up_act_8,    "gemm_q4_gate_up_act_slm8" },
        { &g->krn_q4_gate_up_act_64,   "gemm_q4_gate_up_act_slm64" },
        { &g->krn_q4_f16_64,           "gemm_q4_f16_xmx_slm64" },
        { &g->krn_q4_1_f16_8,          "gemm_q4_1_f16_xmx_slm8" },
        { &g->krn_q4_1_f16_16,         "gemm_q4_1_f16_xmx_slm16" },
        { &g->krn_q4_1_f16_64,         "gemm_q4_1_f16_xmx_slm64" },
        { &g->krn_q5_k_f16_64,         "gemm_q5_k_f16_xmx_slm64" },
        { &g->krn_q6_k_f16_64,         "gemm_q6_k_f16_xmx_slm64" },
        { &g->krn_q6_k_compact,         "gemv_q6_k_compact" },
        { &g->krn_q6_k_two_rows,        "gemv_q6_k_two_rows" },
        { &g->krn_q6_k_q8_gemv,        "gemv_q6_k_q8" },
        { &g->krn_q8_f16_8,            "gemm_q8_f16_xmx_slm8" },
        { &g->krn_q8_f16_16,           "gemm_q8_f16_xmx_slm16" },
        { &g->krn_q8_f16_64,           "gemm_q8_f16_xmx_slm64" },
        { &g->krn_q4_f16_gate_up_act_64, "gemm_q4_f16_gate_up_act_slm64" },
        { &g->krn_q4_f16_gu_2d,    "gemm_q4_f16_gate_up_act_2d" },
        { &g->krn_q8_f16_gu_2d,    "gemm_q8_f16_gate_up_act_2d" },
        { &g->krn_q4_f32_64,           "gemm_q4_f32_xmx_slm64" },
        { &g->krn_q4_1_f32_64,         "gemm_q4_1_f32_xmx_slm64" },
        { &g->krn_q5_k_f32_64,         "gemm_q5_k_f32_xmx_slm64" },
        { &g->krn_q8_f32_64,           "gemm_q8_f32_xmx_slm64" },
        { &g->krn_q4_f32_gate_up_act_64, "gemm_q4_f32_gate_up_act_slm64" },
        { &g->krn_rmsnorm_f32,         "rmsnorm_to_f32" },
        { &g->krn_fused_add_rmsnorm_f32, "fused_add_rmsnorm_f32" },
        { &g->krn_silu_mul_f32,        "silu_mul_to_f32" },
        { &g->krn_gdn_prep_f32,        "gdn_prep_alpha_beta_f32" },
        { &g->krn_gdn_prep_beta_alpha_proj, "gdn_prep_beta_alpha_proj" },
        { &g->krn_iq4_nl_f16_8,        "gemm_iq4_nl_f16_xmx_slm8" },
        { &g->krn_iq4_nl_f16_16,       "gemm_iq4_nl_f16_xmx_slm16" },
        { &g->krn_iq4_nl_f16_64,       "gemm_iq4_nl_f16_xmx_slm64" },
        { &g->krn_nvfp4_f16_8,         "gemm_nvfp4_f16_xmx_slm8" },
        { &g->krn_nvfp4_f16_16,        "gemm_nvfp4_f16_xmx_slm16" },
        { &g->krn_nvfp4_f16_64,        "gemm_nvfp4_f16_xmx_slm64" },
        { &g->krn_bf16_f16,            "gemm_bf16_f16" },
        { &g->krn_bf16_f16_8,          "gemm_bf16_f16_xmx_slm8" },
        { &g->krn_bf16_f16_16,         "gemm_bf16_f16_xmx_slm16" },
        { &g->krn_bf16_f16_64,         "gemm_bf16_f16_xmx_slm64" },
        { &g->krn_ptq1_0_f16_64,       "gemm_ptq1_0_f16_xmx_slm64" },
        { &g->krn_ptq1_0_f32_64,       "gemm_ptq1_0_f32_xmx_slm64" },
        { &g->krn_ptq1_0_64,           "gemm_ptq1_0_q8_xmx_slm64" },
        { &g->krn_ptq1_0_gate_up_had128, "gemm_ptq1_0_q8_gate_up_silu_had128" },
        { &g->krn_hadamard_f16,        "hadamard_f16" },
        { &g->krn_hadamard_f16_q8,     "hadamard_f16_q8" },
        { &g->krn_hadamard128_f16_q8,  "hadamard128_f16_q8_128" },
        { &g->krn_rmsnorm_had128_q8,   "rmsnorm_f16_had128_q8" },
        { &g->krn_fused_add_rmsnorm_had128_q8, "fused_add_rmsnorm_f16_had128_q8" },
        { &g->krn_gdn_norm_gate_had128_q8, "gdn_norm_gate_had128_q8" },
        { &g->krn_hadamard_f32,        "hadamard_f32" },
        { &g->krn_ink_copy,            "inkling_copy_f32" },
        { &g->krn_ink_add,             "inkling_add_f32" },
        { &g->krn_ink_mix,             "inkling_mix_f32" },
        { &g->krn_ink_ctrl_norm,       "inkling_ctrl_norm_f32" },
        { &g->krn_ink_ctrl_down,       "inkling_ctrl_down_f32" },
        { &g->krn_ink_ctrl_apply,      "inkling_ctrl_apply_f32" },
        { &g->krn_ink_conv1d,          "inkling_conv1d_f32" },
        { &g->krn_ink_clip_tau,        "inkling_l2_clip_tau_f32" },
        { &g->krn_ink_kv_store,        "inkling_kv_store_f16" },
        { &g->krn_ink_rel_table,       "inkling_rel_table_f32" },
        { &g->krn_ink_attn,            "attn_flash_rel_xmx_d128" },
        { &g->krn_ink_situ,            "inkling_situ_f16" },
        { &g->krn_ink_scatter,         "inkling_moe_scatter_add_f32" },
        { &g->krn_ink_moe_route,       "inkling_moe_route_top8" },
        { &g->krn_ink_moe_plan,        "inkling_moe_bucket_plan" },
        { &g->krn_ink_moe_scatter_in,  "inkling_moe_scatter_in_f16" },
        { &g->krn_ink_moe_scatter_in_h,"inkling_moe_scatter_in_f16_h" },
        { &g->krn_nvfp4_f16_grouped_8, "gemm_nvfp4_f16_xmx_grouped_slm8" },
        { &g->krn_nvfp4_f16_grouped_16,"gemm_nvfp4_f16_xmx_grouped_slm16" },
        { &g->krn_q8_f16_grouped_8,    "gemm_q8_f16_xmx_grouped_slm8" },
        { &g->krn_q8_f16_grouped_16,   "gemm_q8_f16_xmx_grouped_slm16" },
        { &g->krn_iq4_nl_f16_grouped_8, "gemm_iq4_nl_f16_xmx_grouped_slm8" },
        { &g->krn_iq4_nl_f16_grouped_16,"gemm_iq4_nl_f16_xmx_grouped_slm16" },
        { &g->krn_iq4_nl_f16_grouped_32,"gemm_iq4_nl_f16_xmx_grouped_slm32" },
        { &g->krn_iq4_nl_f16_grouped_gu_silu_8, "gemm_iq4_nl_f16_xmx_grouped_gu_silu_slm8" },
        { &g->krn_iq4_nl_f16_grouped_gu_silu_16,"gemm_iq4_nl_f16_xmx_grouped_gu_silu_slm16" },
        { &g->krn_iq4_nl_f16_grouped_gu_silu_32,"gemm_iq4_nl_f16_xmx_grouped_gu_silu_slm32" },
        { &g->krn_iq4_nl_f16_grouped_gu_silu_64,"gemm_iq4_nl_f16_xmx_grouped_gu_silu_slm64" },
        { &g->krn_q4_1_f16_grouped_8,   "gemm_q4_1_f16_xmx_grouped_slm8" },
        { &g->krn_q4_1_f16_grouped_16,  "gemm_q4_1_f16_xmx_grouped_slm16" },
        { &g->krn_q4_1_f16_grouped_32,  "gemm_q4_1_f16_xmx_grouped_slm32" },
        { &g->krn_q4_1_f16_grouped_64,  "gemm_q4_1_f16_xmx_grouped_slm64" },
        { &g->krn_q4_hc_norm_f16,       "q4_hc_norm_f16" },
        { &g->krn_q4_hc_silu_split_f16, "q4_hc_silu_split_f16" },
        { &g->krn_q4_hc_mix_out,        "q4_hc_mix_out" },
        { &g->krn_q4_hc_combine,        "q4_hc_combine" },
        { &g->krn_q4_shexp_gate_add,    "q4_shexp_gate_add" },
        { &g->krn_q4_qsa_copy_kraw,     "q4_qsa_copy_kraw" },
        { &g->krn_q4_qsa_pool_norm_rope,"q4_qsa_pool_norm_rope" },
        { &g->krn_vis_layernorm_f16,    "vis_layernorm_f16" },
        { &g->krn_vis_bias_gelu_f16,    "vis_bias_gelu_f16" },
        { &g->krn_vis_bias_add_res,     "vis_bias_add_res" },
        { &g->krn_vis_add_bias_f32,     "vis_add_bias_f32" },
        { &g->krn_vis_qkv_prep_rope,    "vis_qkv_prep_rope" },
        { &g->krn_vis_attn_bidir_f16,   "vis_attn_bidir_f16" },
        { &g->krn_vis_attn_bidir_xmx_f16, "vis_attn_bidir_xmx_f16" },
        { &g->krn_vis_conv2d_spatial_f16,"vis_conv2d_spatial_f16" },
        { &g->krn_vis_merge_norm_f16,   "vis_merge_norm_f16" },
    };

    if (g_ze.KernelCreate(g_ze.mod_fast, &kd8,   &g->krn8)  != ZE_RESULT_SUCCESS ||
        g_ze.KernelCreate(g_ze.mod_fast, &kd_q4_1_8, &g->krn_q4_1_8) != ZE_RESULT_SUCCESS ||
        g_ze.KernelCreate(g_ze.mod_fast, &kd_q5_k_8, &g->krn_q5_k_8) != ZE_RESULT_SUCCESS ||
        g_ze.KernelCreate(g_ze.mod_fast, &kd_q8_8, &g->krn_q8_8) != ZE_RESULT_SUCCESS ||
        g_ze.KernelCreate(g_ze.mod, &kd16,  &g->krn16) != ZE_RESULT_SUCCESS ||
        g_ze.KernelCreate(g_ze.mod, &kd32,  &g->krn32) != ZE_RESULT_SUCCESS ||
        g_ze.KernelCreate(g_ze.mod, &kd64,  &g->krn64) != ZE_RESULT_SUCCESS ||
        g_ze.KernelCreate(g_ze.mod_fast, &k_norm,  &g->krn_norm_quant)  != ZE_RESULT_SUCCESS ||
        g_ze.KernelCreate(g_ze.mod_fast, &k_head_cap, &g->krn_head_softcap) != ZE_RESULT_SUCCESS ||
        g_ze.KernelCreate(g_ze.mod_fast, &k_silu,  &g->krn_silu_mul_quant) != ZE_RESULT_SUCCESS ||
        g_ze.KernelCreate(g_ze.mod_fast, &k_post,  &g->krn_postnorm_res) != ZE_RESULT_SUCCESS ||
        g_ze.KernelCreate(g_ze.mod_fast, &k_quant, &g->krn_quant_q8) != ZE_RESULT_SUCCESS ||
        g_ze.KernelCreate(g_ze.mod_fast, &k_conv,  &g->krn_short_conv) != ZE_RESULT_SUCCESS ||
        g_ze.KernelCreate(g_ze.mod_fast, &k_qk,    &g->krn_attn_qk_prep) != ZE_RESULT_SUCCESS ||
        g_ze.KernelCreate(g_ze.mod, &k_fa,    &g->krn_attn_flash) != ZE_RESULT_SUCCESS ||
        g_ze.KernelCreate(g_ze.mod, &k_fa_g,  &g->krn_attn_flash_gen) != ZE_RESULT_SUCCESS ||
        g_ze.KernelCreate(g_ze.mod, &k_fa_xmx, &g->krn_attn_flash_xmx) != ZE_RESULT_SUCCESS ||
        g_ze.KernelCreate(g_ze.mod, &k_f16,   &g->krn_f16_systolic) != ZE_RESULT_SUCCESS ||
        g_ze.KernelCreate(g_ze.mod, &k_norm_f16, &g->krn_rmsnorm_f16) != ZE_RESULT_SUCCESS ||
        g_ze.KernelCreate(g_ze.mod, &k_fused_norm, &g->krn_fused_add_rmsnorm_f16) != ZE_RESULT_SUCCESS ||
        g_ze.KernelCreate(g_ze.mod, &k_silu_f16, &g->krn_silu_mul_f16) != ZE_RESULT_SUCCESS ||
        g_ze.KernelCreate(g_ze.mod, &k_gu_silu,  &g->krn_gemm_gate_up_silu_f16) != ZE_RESULT_SUCCESS ||
        g_ze.KernelCreate(g_ze.mod, &k_q_f16,    &g->krn_quant_f16) != ZE_RESULT_SUCCESS ||
        g_ze.KernelCreate(g_ze.mod_fast, &k_split_q,  &g->krn_split_q_gate) != ZE_RESULT_SUCCESS ||
        g_ze.KernelCreate(g_ze.mod_fast, &k_gdn_prep, &g->krn_gdn_prep) != ZE_RESULT_SUCCESS ||
        g_ze.KernelCreate(g_ze.mod_fast, &k_gdn_prep_q8, &g->krn_gdn_prep_q8) != ZE_RESULT_SUCCESS ||
        g_ze.KernelCreate(g_ze.mod_fast, &k_gdn_conv, &g->krn_gdn_conv) != ZE_RESULT_SUCCESS ||
        g_ze.KernelCreate(g_ze.mod_fast, &k_gdn_l2,   &g->krn_gdn_l2)   != ZE_RESULT_SUCCESS ||
        g_ze.KernelCreate(g_ze.mod_fast, &k_gdn_rec,  &g->krn_gdn_rec)  != ZE_RESULT_SUCCESS ||
        g_ze.KernelCreate(g_ze.mod_fast, &k_gdn_norm, &g->krn_gdn_norm) != ZE_RESULT_SUCCESS ||
        g_ze.KernelSetGroupSize(g->krn8,  32, 1, 1) != ZE_RESULT_SUCCESS ||
        g_ze.KernelSetGroupSize(g->krn_q4_1_8, 32, 1, 1) != ZE_RESULT_SUCCESS ||
        g_ze.KernelSetGroupSize(g->krn_q5_k_8, 32, 1, 1) != ZE_RESULT_SUCCESS ||
        g_ze.KernelSetGroupSize(g->krn_q8_8, 32, 1, 1) != ZE_RESULT_SUCCESS ||
        g_ze.KernelSetGroupSize(g->krn16, 64, 1, 1) != ZE_RESULT_SUCCESS ||
        g_ze.KernelSetGroupSize(g->krn32, 64, 1, 1) != ZE_RESULT_SUCCESS ||
        g_ze.KernelSetGroupSize(g->krn64, 128, 1, 1) != ZE_RESULT_SUCCESS ||
        g_ze.KernelSetGroupSize(g->krn_norm_quant,  64, 1, 1) != ZE_RESULT_SUCCESS ||
        g_ze.KernelSetGroupSize(g->krn_head_softcap, 64, 1, 1) != ZE_RESULT_SUCCESS ||
        g_ze.KernelSetGroupSize(g->krn_silu_mul_quant, 64, 1, 1) != ZE_RESULT_SUCCESS ||
        g_ze.KernelSetGroupSize(g->krn_postnorm_res, 64, 1, 1) != ZE_RESULT_SUCCESS ||
        g_ze.KernelSetGroupSize(g->krn_quant_q8, 64, 1, 1) != ZE_RESULT_SUCCESS ||
        g_ze.KernelSetGroupSize(g->krn_short_conv, 64, 1, 1) != ZE_RESULT_SUCCESS ||
        g_ze.KernelSetGroupSize(g->krn_attn_qk_prep, 64, 1, 1) != ZE_RESULT_SUCCESS ||
        g_ze.KernelSetGroupSize(g->krn_attn_flash,   64, 1, 1) != ZE_RESULT_SUCCESS ||
        g_ze.KernelSetGroupSize(g->krn_attn_flash_gen, 64, 1, 1) != ZE_RESULT_SUCCESS ||
        g_ze.KernelSetGroupSize(g->krn_attn_flash_xmx, 64, 1, 1) != ZE_RESULT_SUCCESS ||
        g_ze.KernelSetGroupSize(g->krn_f16_systolic, 64, 1, 1) != ZE_RESULT_SUCCESS ||
        g_ze.KernelSetGroupSize(g->krn_rmsnorm_f16,  64, 1, 1) != ZE_RESULT_SUCCESS ||
        g_ze.KernelSetGroupSize(g->krn_fused_add_rmsnorm_f16, 64, 1, 1) != ZE_RESULT_SUCCESS ||
        g_ze.KernelSetGroupSize(g->krn_silu_mul_f16, 64, 1, 1) != ZE_RESULT_SUCCESS ||
        g_ze.KernelSetGroupSize(g->krn_gemm_gate_up_silu_f16, 64, 1, 1) != ZE_RESULT_SUCCESS ||
        g_ze.KernelSetGroupSize(g->krn_quant_f16,    64, 1, 1) != ZE_RESULT_SUCCESS ||
        g_ze.KernelSetGroupSize(g->krn_split_q_gate, 64, 1, 1) != ZE_RESULT_SUCCESS ||
        g_ze.KernelSetGroupSize(g->krn_gdn_prep,     64, 1, 1) != ZE_RESULT_SUCCESS ||
        g_ze.KernelSetGroupSize(g->krn_gdn_prep_q8,  64, 1, 1) != ZE_RESULT_SUCCESS ||
        g_ze.KernelSetGroupSize(g->krn_gdn_conv,     64, 1, 1) != ZE_RESULT_SUCCESS ||
        g_ze.KernelSetGroupSize(g->krn_gdn_l2,       64, 1, 1) != ZE_RESULT_SUCCESS ||
        g_ze.KernelSetGroupSize(g->krn_gdn_rec,      64, 1, 1) != ZE_RESULT_SUCCESS ||
        g_ze.KernelSetGroupSize(g->krn_gdn_norm,     64, 1, 1) != ZE_RESULT_SUCCESS) {
        lfm_gpu_free(g);
        return NULL;
    }
    for (size_t i = 0; i < sizeof(extra_krns) / sizeof(extra_krns[0]); i++) {
        ze_kernel_desc_t kd = { .stype = ZE_STRUCTURE_TYPE_KERNEL_DESC, .pKernelName = extra_krns[i].name };
        uint32_t gx = (extra_krns[i].dst == &g->krn_attn_flash_xmx_d256 ||
                       extra_krns[i].dst == &g->krn_attn_flash_xmx_d512 ||
                       extra_krns[i].dst == &g->krn_q4_1_64 ||
                       extra_krns[i].dst == &g->krn_q5_k_64 ||
                       extra_krns[i].dst == &g->krn_q8_64 ||
                       extra_krns[i].dst == &g->krn_q4_gate_up_act_64 ||
                       extra_krns[i].dst == &g->krn_q4_f16_64 ||
                       extra_krns[i].dst == &g->krn_q4_1_f16_64 ||
                       extra_krns[i].dst == &g->krn_q5_k_f16_64 ||
                       extra_krns[i].dst == &g->krn_q6_k_f16_64 ||
                       extra_krns[i].dst == &g->krn_q8_f16_64 ||
                       extra_krns[i].dst == &g->krn_q4_f16_gate_up_act_64 ||
                       extra_krns[i].dst == &g->krn_q4_f16_gu_2d ||
                       extra_krns[i].dst == &g->krn_q8_f16_gu_2d ||
                       extra_krns[i].dst == &g->krn_q4_f32_64 ||
                       extra_krns[i].dst == &g->krn_q4_1_f32_64 ||
                       extra_krns[i].dst == &g->krn_q5_k_f32_64 ||
                       extra_krns[i].dst == &g->krn_q8_f32_64 ||
                       extra_krns[i].dst == &g->krn_q4_f32_gate_up_act_64 ||
                       extra_krns[i].dst == &g->krn_iq4_nl_f16_64 ||
                       extra_krns[i].dst == &g->krn_nvfp4_f16_64 ||
                       extra_krns[i].dst == &g->krn_bf16_f16 ||
                       extra_krns[i].dst == &g->krn_bf16_f16_64 ||
                       extra_krns[i].dst == &g->krn_ptq1_0_f16_64 ||
                       extra_krns[i].dst == &g->krn_ptq1_0_f32_64 ||
                       extra_krns[i].dst == &g->krn_ptq1_0_64 ||
                       extra_krns[i].dst == &g->krn_ptq1_0_gate_up_had128 ||
                       extra_krns[i].dst == &g->krn_hadamard_f16_q8 ||
                       extra_krns[i].dst == &g->krn_hadamard128_f16_q8 ||
                       extra_krns[i].dst == &g->krn_rmsnorm_had128_q8 ||
                       extra_krns[i].dst == &g->krn_fused_add_rmsnorm_had128_q8 ||
                       extra_krns[i].dst == &g->krn_gdn_norm_gate_had128_q8 ||
                       extra_krns[i].dst == &g->krn_iq4_nl_f16_grouped_gu_silu_64 ||
                       extra_krns[i].dst == &g->krn_q4_1_f16_grouped_64 ||
                       extra_krns[i].dst == &g->krn_ink_moe_route) ? 128 :
                      (extra_krns[i].dst == &g->krn_ink_mix ||
                       extra_krns[i].dst == &g->krn_ink_ctrl_norm ||
                       extra_krns[i].dst == &g->krn_ink_ctrl_down ||
                       extra_krns[i].dst == &g->krn_hadamard_f16 ||
                       extra_krns[i].dst == &g->krn_hadamard_f32 ||
                       extra_krns[i].dst == &g->krn_ink_moe_plan) ? 256 :
                      (extra_krns[i].dst == &g->krn_ink_clip_tau ||
                       extra_krns[i].dst == &g->krn_ink_kv_store ||
                       extra_krns[i].dst == &g->krn_q4_1_f16_8 ||
                       extra_krns[i].dst == &g->krn_q8_f16_8 ||
                       extra_krns[i].dst == &g->krn_iq4_nl_f16_8 ||
                       extra_krns[i].dst == &g->krn_nvfp4_f16_8 ||
                       extra_krns[i].dst == &g->krn_bf16_f16_8 ||
                       extra_krns[i].dst == &g->krn_nvfp4_f16_grouped_8 ||
                       extra_krns[i].dst == &g->krn_q8_f16_grouped_8 ||
                       extra_krns[i].dst == &g->krn_iq4_nl_f16_grouped_8 ||
                       extra_krns[i].dst == &g->krn_iq4_nl_f16_grouped_gu_silu_8 ||
                       extra_krns[i].dst == &g->krn_q4_1_f16_grouped_8) ? 32 : 64;
        ze_module_handle_t mod = (extra_krns[i].dst == &g->krn_q4_gate_up_act_8 ||
                                  extra_krns[i].dst == &g->krn_fused_add_rmsnorm_q8 ||
                                  extra_krns[i].dst == &g->krn_hadamard128_f16_q8 ||
                                  extra_krns[i].dst == &g->krn_rmsnorm_had128_q8 ||
                                  extra_krns[i].dst == &g->krn_fused_add_rmsnorm_had128_q8 ||
                                  extra_krns[i].dst == &g->krn_gdn_norm_gate_had128_q8) ? g_ze.mod_fast : g_ze.mod;
        if (g_ze.KernelCreate(mod, &kd, extra_krns[i].dst) != ZE_RESULT_SUCCESS ||
            g_ze.KernelSetGroupSize(*extra_krns[i].dst, gx, 1, 1) != ZE_RESULT_SUCCESS) {
            lfm_gpu_free(g);
            return NULL;
        }
    }
    if (g_ze.EventPoolCreate && g_ze.EventPoolDestroy && g_ze.EventCreate &&
        g_ze.EventDestroy && g_ze.EventHostReset && g_ze.EventQueryStatus &&
        g_ze.CommandListAppendSignalEvent) {
        ze_event_pool_desc_t epd = {
            .stype = ZE_STRUCTURE_TYPE_EVENT_POOL_DESC,
            .flags = ZE_EVENT_POOL_FLAG_HOST_VISIBLE,
            .count = LFM_MAX_LAYERS + 2
        };
        if (g_ze.EventPoolCreate(g_ze.ctx, &epd, 1, &g_ze.dev, &g->ev_pool) == ZE_RESULT_SUCCESS) {
            for (int i = 0; i < LFM_MAX_LAYERS; i++) {
                ze_event_desc_t ed = {
                    .stype = ZE_STRUCTURE_TYPE_EVENT_DESC,
                    .index = (uint32_t)i,
                    .signal = ZE_EVENT_SCOPE_FLAG_HOST,
                    .wait = ZE_EVENT_SCOPE_FLAG_HOST
                };
                if (g_ze.EventCreate(g->ev_pool, &ed, &g->ev[i]) != ZE_RESULT_SUCCESS) {
                    g->ev[i] = NULL;
                }
            }
            for (int i = 0; i < 2; i++) {
                ze_event_desc_t ed = {
                    .stype = ZE_STRUCTURE_TYPE_EVENT_DESC,
                    .index = (uint32_t)(LFM_MAX_LAYERS + i),
                    .signal = ZE_EVENT_SCOPE_FLAG_HOST,
                    .wait = ZE_EVENT_SCOPE_FLAG_HOST
                };
                if (g_ze.EventCreate(g->ev_pool, &ed, &g->moe_ev[i]) != ZE_RESULT_SUCCESS) {
                    g->moe_ev[i] = NULL;
                }
            }
        }
    }
    return g;
}

void lfm_gpu_free(lfm_gpu *g) {
    if (!g) return;
    if (g->krn8)  g_ze.KernelDestroy(g->krn8);
    if (g->krn_q4_1_8) g_ze.KernelDestroy(g->krn_q4_1_8);
    if (g->krn_q5_k_8) g_ze.KernelDestroy(g->krn_q5_k_8);
    if (g->krn_q8_8) g_ze.KernelDestroy(g->krn_q8_8);
    if (g->krn16) g_ze.KernelDestroy(g->krn16);
    if (g->krn32) g_ze.KernelDestroy(g->krn32);
    if (g->krn64) g_ze.KernelDestroy(g->krn64);
    if (g->krn_norm_quant)     g_ze.KernelDestroy(g->krn_norm_quant);
    if (g->krn_head_softcap) g_ze.KernelDestroy(g->krn_head_softcap);
    if (g->krn_silu_mul_quant) g_ze.KernelDestroy(g->krn_silu_mul_quant);
    if (g->krn_postnorm_res)   g_ze.KernelDestroy(g->krn_postnorm_res);
    if (g->krn_fused_add_rmsnorm_q8) g_ze.KernelDestroy(g->krn_fused_add_rmsnorm_q8);
    if (g->krn_quant_q8)       g_ze.KernelDestroy(g->krn_quant_q8);
    if (g->krn_short_conv)     g_ze.KernelDestroy(g->krn_short_conv);
    if (g->krn_attn_qk_prep)   g_ze.KernelDestroy(g->krn_attn_qk_prep);
    if (g->krn_attn_flash)     g_ze.KernelDestroy(g->krn_attn_flash);
    if (g->krn_attn_flash_gen) g_ze.KernelDestroy(g->krn_attn_flash_gen);
    if (g->krn_attn_flash_xmx) g_ze.KernelDestroy(g->krn_attn_flash_xmx);
    if (g->krn_attn_flash_xmx_d256) g_ze.KernelDestroy(g->krn_attn_flash_xmx_d256);
    if (g->krn_attn_flash_xmx_d512) g_ze.KernelDestroy(g->krn_attn_flash_xmx_d512);
    if (g->krn_q4_1_16)        g_ze.KernelDestroy(g->krn_q4_1_16);
    if (g->krn_q4_1_32)        g_ze.KernelDestroy(g->krn_q4_1_32);
    if (g->krn_q4_1_64)        g_ze.KernelDestroy(g->krn_q4_1_64);
    if (g->krn_q5_k_16)        g_ze.KernelDestroy(g->krn_q5_k_16);
    if (g->krn_q5_k_32)        g_ze.KernelDestroy(g->krn_q5_k_32);
    if (g->krn_q5_k_64)        g_ze.KernelDestroy(g->krn_q5_k_64);
    if (g->krn_q8_16)          g_ze.KernelDestroy(g->krn_q8_16);
    if (g->krn_q8_32)          g_ze.KernelDestroy(g->krn_q8_32);
    if (g->krn_q8_64)          g_ze.KernelDestroy(g->krn_q8_64);
    if (g->krn_q4_gate_up_act_8)  g_ze.KernelDestroy(g->krn_q4_gate_up_act_8);
    if (g->krn_q4_gate_up_act_64) g_ze.KernelDestroy(g->krn_q4_gate_up_act_64);
    if (g->krn_f16_systolic)   g_ze.KernelDestroy(g->krn_f16_systolic);
    if (g->krn_rmsnorm_f16)    g_ze.KernelDestroy(g->krn_rmsnorm_f16);
    if (g->krn_fused_add_rmsnorm_f16) g_ze.KernelDestroy(g->krn_fused_add_rmsnorm_f16);
    if (g->krn_silu_mul_f16)   g_ze.KernelDestroy(g->krn_silu_mul_f16);
    if (g->krn_gemm_gate_up_silu_f16) g_ze.KernelDestroy(g->krn_gemm_gate_up_silu_f16);
    if (g->krn_quant_f16)      g_ze.KernelDestroy(g->krn_quant_f16);
    if (g->krn_split_q_gate)   g_ze.KernelDestroy(g->krn_split_q_gate);
    if (g->krn_gdn_prep)       g_ze.KernelDestroy(g->krn_gdn_prep);
    if (g->krn_gdn_prep_q8)    g_ze.KernelDestroy(g->krn_gdn_prep_q8);
    if (g->krn_gdn_conv)       g_ze.KernelDestroy(g->krn_gdn_conv);
    if (g->krn_gdn_l2)         g_ze.KernelDestroy(g->krn_gdn_l2);
    if (g->krn_gdn_rec)        g_ze.KernelDestroy(g->krn_gdn_rec);
    if (g->krn_gdn_norm)       g_ze.KernelDestroy(g->krn_gdn_norm);
    if (g->krn_q4_f16_64)      g_ze.KernelDestroy(g->krn_q4_f16_64);
    if (g->krn_q4_1_f16_8)     g_ze.KernelDestroy(g->krn_q4_1_f16_8);
    if (g->krn_q4_1_f16_16)    g_ze.KernelDestroy(g->krn_q4_1_f16_16);
    if (g->krn_q4_1_f16_64)    g_ze.KernelDestroy(g->krn_q4_1_f16_64);
    if (g->krn_q5_k_f16_64)    g_ze.KernelDestroy(g->krn_q5_k_f16_64);
    if (g->krn_q6_k_f16_64)    g_ze.KernelDestroy(g->krn_q6_k_f16_64);
    if (g->krn_q6_k_compact) g_ze.KernelDestroy(g->krn_q6_k_compact);
    if (g->krn_q6_k_two_rows) g_ze.KernelDestroy(g->krn_q6_k_two_rows);
    if (g->compact_weights) g_ze.MemFree(g_ze.ctx, g->compact_weights);
    if (g->head_event) g_ze.EventDestroy(g->head_event);
    if (g->head_event_pool) g_ze.EventPoolDestroy(g->head_event_pool);
    if (g->krn_q6_k_q8_gemv)   g_ze.KernelDestroy(g->krn_q6_k_q8_gemv);
    if (g->krn_q8_f16_8)       g_ze.KernelDestroy(g->krn_q8_f16_8);
    if (g->krn_q8_f16_16)      g_ze.KernelDestroy(g->krn_q8_f16_16);
    if (g->krn_q8_f16_64)      g_ze.KernelDestroy(g->krn_q8_f16_64);
    if (g->krn_q4_f16_gate_up_act_64) g_ze.KernelDestroy(g->krn_q4_f16_gate_up_act_64);
    if (g->krn_q4_f16_gu_2d) g_ze.KernelDestroy(g->krn_q4_f16_gu_2d);
    if (g->krn_q8_f16_gu_2d) g_ze.KernelDestroy(g->krn_q8_f16_gu_2d);
    if (g->krn_q4_f32_64)      g_ze.KernelDestroy(g->krn_q4_f32_64);
    if (g->krn_q4_1_f32_64)    g_ze.KernelDestroy(g->krn_q4_1_f32_64);
    if (g->krn_q5_k_f32_64)    g_ze.KernelDestroy(g->krn_q5_k_f32_64);
    if (g->krn_q8_f32_64)      g_ze.KernelDestroy(g->krn_q8_f32_64);
    if (g->krn_q4_f32_gate_up_act_64) g_ze.KernelDestroy(g->krn_q4_f32_gate_up_act_64);
    if (g->krn_rmsnorm_f32)    g_ze.KernelDestroy(g->krn_rmsnorm_f32);
    if (g->krn_fused_add_rmsnorm_f32) g_ze.KernelDestroy(g->krn_fused_add_rmsnorm_f32);
    if (g->krn_silu_mul_f32)   g_ze.KernelDestroy(g->krn_silu_mul_f32);
    if (g->krn_gdn_prep_f32)   g_ze.KernelDestroy(g->krn_gdn_prep_f32);
    if (g->krn_gdn_prep_beta_alpha_proj) g_ze.KernelDestroy(g->krn_gdn_prep_beta_alpha_proj);
    if (g->krn_iq4_nl_f16_8)   g_ze.KernelDestroy(g->krn_iq4_nl_f16_8);
    if (g->krn_iq4_nl_f16_16)  g_ze.KernelDestroy(g->krn_iq4_nl_f16_16);
    if (g->krn_iq4_nl_f16_64)  g_ze.KernelDestroy(g->krn_iq4_nl_f16_64);
    if (g->krn_nvfp4_f16_8)    g_ze.KernelDestroy(g->krn_nvfp4_f16_8);
    if (g->krn_nvfp4_f16_16)   g_ze.KernelDestroy(g->krn_nvfp4_f16_16);
    if (g->krn_nvfp4_f16_64)   g_ze.KernelDestroy(g->krn_nvfp4_f16_64);
    if (g->krn_bf16_f16)       g_ze.KernelDestroy(g->krn_bf16_f16);
    if (g->krn_bf16_f16_8)     g_ze.KernelDestroy(g->krn_bf16_f16_8);
    if (g->krn_bf16_f16_16)    g_ze.KernelDestroy(g->krn_bf16_f16_16);
    if (g->krn_bf16_f16_64)    g_ze.KernelDestroy(g->krn_bf16_f16_64);
    if (g->krn_ptq1_0_f16_64)  g_ze.KernelDestroy(g->krn_ptq1_0_f16_64);
    if (g->krn_ptq1_0_f32_64)  g_ze.KernelDestroy(g->krn_ptq1_0_f32_64);
    if (g->krn_ptq1_0_64)      g_ze.KernelDestroy(g->krn_ptq1_0_64);
    if (g->krn_ptq1_0_gate_up_had128) g_ze.KernelDestroy(g->krn_ptq1_0_gate_up_had128);
    if (g->krn_hadamard_f16)   g_ze.KernelDestroy(g->krn_hadamard_f16);
    if (g->krn_hadamard_f16_q8) g_ze.KernelDestroy(g->krn_hadamard_f16_q8);
    if (g->krn_hadamard128_f16_q8) g_ze.KernelDestroy(g->krn_hadamard128_f16_q8);
    if (g->krn_rmsnorm_had128_q8) g_ze.KernelDestroy(g->krn_rmsnorm_had128_q8);
    if (g->krn_fused_add_rmsnorm_had128_q8) g_ze.KernelDestroy(g->krn_fused_add_rmsnorm_had128_q8);
    if (g->krn_gdn_norm_gate_had128_q8) g_ze.KernelDestroy(g->krn_gdn_norm_gate_had128_q8);
    if (g->krn_hadamard_f32)   g_ze.KernelDestroy(g->krn_hadamard_f32);
    if (g->krn_ink_copy)       g_ze.KernelDestroy(g->krn_ink_copy);
    if (g->krn_ink_add)        g_ze.KernelDestroy(g->krn_ink_add);
    if (g->krn_ink_mix)        g_ze.KernelDestroy(g->krn_ink_mix);
    if (g->krn_ink_ctrl_norm)  g_ze.KernelDestroy(g->krn_ink_ctrl_norm);
    if (g->krn_ink_ctrl_down)  g_ze.KernelDestroy(g->krn_ink_ctrl_down);
    if (g->krn_ink_ctrl_apply) g_ze.KernelDestroy(g->krn_ink_ctrl_apply);
    if (g->krn_ink_conv1d)     g_ze.KernelDestroy(g->krn_ink_conv1d);
    if (g->krn_ink_clip_tau)   g_ze.KernelDestroy(g->krn_ink_clip_tau);
    if (g->krn_ink_kv_store)   g_ze.KernelDestroy(g->krn_ink_kv_store);
    if (g->krn_ink_rel_table)  g_ze.KernelDestroy(g->krn_ink_rel_table);
    if (g->krn_ink_attn)       g_ze.KernelDestroy(g->krn_ink_attn);
    if (g->krn_ink_situ)       g_ze.KernelDestroy(g->krn_ink_situ);
    if (g->krn_ink_scatter)    g_ze.KernelDestroy(g->krn_ink_scatter);
    if (g->krn_ink_moe_route)  g_ze.KernelDestroy(g->krn_ink_moe_route);
    if (g->krn_ink_moe_plan)   g_ze.KernelDestroy(g->krn_ink_moe_plan);
    if (g->krn_ink_moe_scatter_in) g_ze.KernelDestroy(g->krn_ink_moe_scatter_in);
    if (g->krn_ink_moe_scatter_in_h) g_ze.KernelDestroy(g->krn_ink_moe_scatter_in_h);
    if (g->krn_nvfp4_f16_grouped_8)  g_ze.KernelDestroy(g->krn_nvfp4_f16_grouped_8);
    if (g->krn_nvfp4_f16_grouped_16) g_ze.KernelDestroy(g->krn_nvfp4_f16_grouped_16);
    if (g->krn_q8_f16_grouped_8)     g_ze.KernelDestroy(g->krn_q8_f16_grouped_8);
    if (g->krn_q8_f16_grouped_16)    g_ze.KernelDestroy(g->krn_q8_f16_grouped_16);
    if (g->krn_iq4_nl_f16_grouped_8)  g_ze.KernelDestroy(g->krn_iq4_nl_f16_grouped_8);
    if (g->krn_iq4_nl_f16_grouped_16) g_ze.KernelDestroy(g->krn_iq4_nl_f16_grouped_16);
    if (g->krn_iq4_nl_f16_grouped_32) g_ze.KernelDestroy(g->krn_iq4_nl_f16_grouped_32);
    if (g->krn_iq4_nl_f16_grouped_gu_silu_8)  g_ze.KernelDestroy(g->krn_iq4_nl_f16_grouped_gu_silu_8);
    if (g->krn_iq4_nl_f16_grouped_gu_silu_16) g_ze.KernelDestroy(g->krn_iq4_nl_f16_grouped_gu_silu_16);
    if (g->krn_iq4_nl_f16_grouped_gu_silu_32) g_ze.KernelDestroy(g->krn_iq4_nl_f16_grouped_gu_silu_32);
    if (g->krn_iq4_nl_f16_grouped_gu_silu_64) g_ze.KernelDestroy(g->krn_iq4_nl_f16_grouped_gu_silu_64);
    if (g->krn_q4_hc_norm_f16)        g_ze.KernelDestroy(g->krn_q4_hc_norm_f16);
    if (g->krn_q4_hc_silu_split_f16)  g_ze.KernelDestroy(g->krn_q4_hc_silu_split_f16);
    if (g->krn_q4_hc_mix_out)         g_ze.KernelDestroy(g->krn_q4_hc_mix_out);
    if (g->krn_q4_hc_combine)         g_ze.KernelDestroy(g->krn_q4_hc_combine);
    if (g->krn_q4_shexp_gate_add)     g_ze.KernelDestroy(g->krn_q4_shexp_gate_add);
    if (g->krn_q4_qsa_copy_kraw)      g_ze.KernelDestroy(g->krn_q4_qsa_copy_kraw);
    if (g->krn_q4_qsa_pool_norm_rope) g_ze.KernelDestroy(g->krn_q4_qsa_pool_norm_rope);
    if (g->krn_vis_layernorm_f16)     g_ze.KernelDestroy(g->krn_vis_layernorm_f16);
    if (g->krn_vis_bias_gelu_f16)     g_ze.KernelDestroy(g->krn_vis_bias_gelu_f16);
    if (g->krn_vis_bias_add_res)      g_ze.KernelDestroy(g->krn_vis_bias_add_res);
    if (g->krn_vis_add_bias_f32)      g_ze.KernelDestroy(g->krn_vis_add_bias_f32);
    if (g->krn_vis_qkv_prep_rope)     g_ze.KernelDestroy(g->krn_vis_qkv_prep_rope);
    if (g->krn_vis_attn_bidir_f16)    g_ze.KernelDestroy(g->krn_vis_attn_bidir_f16);
    if (g->krn_vis_attn_bidir_xmx_f16) g_ze.KernelDestroy(g->krn_vis_attn_bidir_xmx_f16);
    if (g->krn_vis_conv2d_spatial_f16) g_ze.KernelDestroy(g->krn_vis_conv2d_spatial_f16);
    if (g->krn_vis_merge_norm_f16)    g_ze.KernelDestroy(g->krn_vis_merge_norm_f16);
    if (g->krn_q4_1_f16_grouped_8)    g_ze.KernelDestroy(g->krn_q4_1_f16_grouped_8);
    if (g->krn_q4_1_f16_grouped_16)   g_ze.KernelDestroy(g->krn_q4_1_f16_grouped_16);
    if (g->krn_q4_1_f16_grouped_32)   g_ze.KernelDestroy(g->krn_q4_1_f16_grouped_32);
    if (g->krn_q4_1_f16_grouped_64)   g_ze.KernelDestroy(g->krn_q4_1_f16_grouped_64);
    for (int i = 0; i < LFM_MAX_LAYERS; i++) {
        if (g->ev[i] && g_ze.EventDestroy) g_ze.EventDestroy(g->ev[i]);
    }
    for (int i = 0; i < 2; i++) {
        if (g->moe_ev[i] && g_ze.EventDestroy) g_ze.EventDestroy(g->moe_ev[i]);
    }
    if (g->ev_pool && g_ze.EventPoolDestroy) g_ze.EventPoolDestroy(g->ev_pool);
    if (g->cl)    g_ze.CommandListDestroy(g->cl);
    free(g);
}

void lfm_gpu_events_reset(lfm_gpu *g, int n) {
    if (!g) return;
    if (n < 0) n = 0;
    if (n > LFM_MAX_LAYERS) n = LFM_MAX_LAYERS;
    g->ev_count = n;
    if (!g->ev_pool || !g_ze.EventHostReset) return;
    for (int i = 0; i < n; i++) {
        if (g->ev[i]) (void)g_ze.EventHostReset(g->ev[i]);
    }
}

void lfm_gpu_signal_layer(lfm_gpu *g, int layer) {
    if (!g || layer < 0 || layer >= LFM_MAX_LAYERS || !g->ev[layer] || !g_ze.CommandListAppendSignalEvent) return;
    (void)g_ze.CommandListAppendSignalEvent(g->cl, g->ev[layer]);
}

int lfm_gpu_completed_layers(lfm_gpu *g, int n) {
    if (!g || !g->ev_pool || !g_ze.EventQueryStatus) return 0;
    if (n > LFM_MAX_LAYERS) n = LFM_MAX_LAYERS;
    int done = 0;
    for (int i = 0; i < n; i++) {
        if (!g->ev[i]) break;
        if (g_ze.EventQueryStatus(g->ev[i]) == ZE_RESULT_SUCCESS) done = i + 1;
        else break;
    }
    return done;
}

int lfm_gpu_sync(lfm_gpu *g) {
    if (!g) return -1;
    return g_ze.CommandListHostSynchronize(g->cl, UINT64_MAX) == ZE_RESULT_SUCCESS ? 0 : -1;
}

int lfm_gpu_sync_cb(lfm_gpu *g, void (*cb)(void *user, int cur_layer, int n_layers), void *user,
                    const volatile sig_atomic_t *abort_flag) {
    if (!g) return -1;
    if (cb && g->ev_pool && g->ev_count > 0 && g_ze.EventHostSynchronize) {
        int n = g->ev_count;
        for (int i = 0; i < n; i++) {
            if (!g->ev[i]) break;
            if (abort_flag && *abort_flag) return -2;
            ze_result_t r;
            while ((r = g_ze.EventHostSynchronize(g->ev[i], 50000000ULL)) == ZE_RESULT_NOT_READY) {
                if (abort_flag && *abort_flag) return -2;
            }
            if (r != ZE_RESULT_SUCCESS) return -1;
            cb(user, i + 1, n);
        }
    }
    if (abort_flag && *abort_flag) return -2;
    return lfm_gpu_sync(g);
}

int lfm_gpu_barrier(lfm_gpu *g) {
    /* Immediate command list is created with ZE_COMMAND_QUEUE_FLAG_IN_ORDER. */
    (void)g;
    return 0;
}

void lfm_gpu_moe_signal(lfm_gpu *g, int slot) {
    if (!g || (unsigned)slot >= 2 || !g->moe_ev[slot] || !g_ze.CommandListAppendSignalEvent) return;
    if (g_ze.EventHostReset) (void)g_ze.EventHostReset(g->moe_ev[slot]);
    (void)g_ze.CommandListAppendSignalEvent(g->cl, g->moe_ev[slot]);
}

int lfm_gpu_moe_wait(lfm_gpu *g, int slot) {
    if (!g) return -1;
    if ((unsigned)slot < 2 && g->moe_ev[slot] && g_ze.EventHostSynchronize) {
        return g_ze.EventHostSynchronize(g->moe_ev[slot], UINT64_MAX) == ZE_RESULT_SUCCESS ? 0 : -1;
    }
    return lfm_gpu_sync(g);
}

static int gpu_mm_same_type(lfm_gpu *g, const mm_task *tasks, int n_tasks,
                            const block_q8 *qa, int qstride, int n_tok) {
    int mtype = tasks[0].m->type;
    ze_kernel_handle_t krn;
    int rtile, ttile;
    if (mtype == GT_Q8_0) {
        if (n_tok <= 8)       { krn = g->krn_q8_8;  rtile = 64;  ttile = 8; }
        else if (n_tok <= 16) { krn = g->krn_q8_16; rtile = 128; ttile = 16; }
        else if (n_tok <= 32) { krn = g->krn_q8_32; rtile = 128; ttile = 32; }
        else                  { krn = g->krn_q8_64; rtile = 256; ttile = 64; }
    } else if (mtype == GT_Q4_1 || mtype == GT_Q4_K) {
        if (n_tok <= 8)       { krn = g->krn_q4_1_8;  rtile = 64;  ttile = 8; }
        else if (n_tok <= 16) { krn = g->krn_q4_1_16; rtile = 128; ttile = 16; }
        else if (n_tok <= 32) { krn = g->krn_q4_1_32; rtile = 128; ttile = 32; }
        else                  { krn = g->krn_q4_1_64; rtile = 256; ttile = 64; }
    } else if (mtype == GT_Q5_K) {
        if (n_tok <= 8)       { krn = g->krn_q5_k_8;  rtile = 64;  ttile = 8; }
        else if (n_tok <= 16) { krn = g->krn_q5_k_16; rtile = 128; ttile = 16; }
        else if (n_tok <= 32) { krn = g->krn_q5_k_32; rtile = 128; ttile = 32; }
        else                  { krn = g->krn_q5_k_64; rtile = 256; ttile = 64; }
    } else if (mtype == GT_Q4_0) {
        if (n_tok <= 8)       { krn = g->krn8;  rtile = 64;  ttile = 8; }
        else if (n_tok <= 16) { krn = g->krn16; rtile = 128; ttile = 16; }
        else if (n_tok <= 32) { krn = g->krn32; rtile = 128; ttile = 32; }
        else                  { krn = g->krn64; rtile = 256; ttile = 64; }
    } else if (mtype == GT_PTQ1_0) {
        krn = g->krn_ptq1_0_64; rtile = 256; ttile = 64;
    } else {
        return -1;
    }

    const void *wqs[4], *wd[4];
    void *y[4];
    int32_t wg_end[4], out_rows[4], ldy[4];
    int32_t cum_wg = 0;
    for (int i = 0; i < 4; i++) {
        const mm_task *t = &tasks[i < n_tasks ? i : 0];
        wqs[i] = t->m->qs;
        wd[i]  = t->m->d;
        y[i]   = t->y;
        out_rows[i] = i < n_tasks ? t->m->out : 0;
        ldy[i]      = t->ld;
        if (i < n_tasks) cum_wg += (t->m->out + rtile - 1) / rtile;
        wg_end[i] = cum_wg;
    }
    if (cum_wg <= 0) return 0;

    int32_t nb = tasks[0].m->in / QK;
    int32_t qsb = qstride * (int32_t)(mtype == GT_PTQ1_0 ? sizeof(block_q8_128) : sizeof(block_q8));
    int32_t nt = n_tok;

    for (uint32_t i = 0; i < 4; i++) {
        g_ze.KernelSetArgumentValue(krn, i * 3 + 0, sizeof(void *), &wqs[i]);
        g_ze.KernelSetArgumentValue(krn, i * 3 + 1, sizeof(void *), &wd[i]);
        g_ze.KernelSetArgumentValue(krn, i * 3 + 2, sizeof(void *), &y[i]);
    }
    g_ze.KernelSetArgumentValue(krn, 12, sizeof(void *), &qa);
    g_ze.KernelSetArgumentValue(krn, 13, sizeof(wg_end), wg_end);
    g_ze.KernelSetArgumentValue(krn, 14, sizeof(out_rows), out_rows);
    g_ze.KernelSetArgumentValue(krn, 15, sizeof(ldy), ldy);
    g_ze.KernelSetArgumentValue(krn, 16, sizeof(nb), &nb);
    g_ze.KernelSetArgumentValue(krn, 17, sizeof(qsb), &qsb);
    g_ze.KernelSetArgumentValue(krn, 18, sizeof(nt), &nt);

    ze_group_count_t gc = (ttile == 64)
        ? (ze_group_count_t){ (uint32_t)((n_tok + ttile - 1) / ttile), (uint32_t)cum_wg, 1 }
        : (ze_group_count_t){ (uint32_t)cum_wg, (uint32_t)((n_tok + ttile - 1) / ttile), 1 };
    if (g_ze.CommandListAppendLaunchKernel(g->cl, krn, &gc, NULL, 0, NULL) != ZE_RESULT_SUCCESS)
        return -1;
    return lfm_gpu_barrier(g);
}

int lfm_gpu_mm_async(lfm_gpu *g, const mm_task *tasks, int n_tasks,
                     const block_q8 *qa, int qstride, int n_tok) {
    if (!g || n_tasks < 1 || n_tasks > 4 || n_tok < 1) return -1;
    int mtype = tasks[0].m->type, all_same = 1;
    for (int i = 1; i < n_tasks; i++) {
        if (tasks[i].m->type != mtype) { all_same = 0; break; }
    }
    if (all_same)
        return gpu_mm_same_type(g, tasks, n_tasks, qa, qstride, n_tok);

    /* Mixed types (e.g. Q5_K + Q4_0): batch tasks sharing each type cleanly */
    int done[4] = { 0 };
    for (int i = 0; i < n_tasks; i++) {
        if (done[i]) continue;
        mm_task sub[4];
        int ns = 0;
        for (int j = i; j < n_tasks; j++) {
            if (!done[j] && tasks[j].m->type == tasks[i].m->type) {
                sub[ns++] = tasks[j];
                done[j] = 1;
            }
        }
        if (gpu_mm_same_type(g, sub, ns, qa, qstride, n_tok) != 0) return -1;
    }
    return 0;
}

int lfm_gpu_mm(lfm_gpu *g, const mm_task *tasks, int n_tasks,
               const block_q8 *qa, int qstride, int n_tok) {
    if (lfm_gpu_mm_async(g, tasks, n_tasks, qa, qstride, n_tok) != 0) return -1;
    return lfm_gpu_sync(g);
}

int lfm_gpu_gemm_q4_gate_up_act_async(lfm_gpu *g,
                                      const void *wqs_gate, const void *wd_gate,
                                      const void *wqs_up,   const void *wd_up,
                                      const block_q8 *qa, int qstride,
                                      block_q8 *qa_out, int qstride_out,
                                      int n_tok, int K, int FF, int act_type) {
    const int use8 = (n_tok <= 8 && g->krn_q4_gate_up_act_8 != NULL);
    ze_kernel_handle_t krn = use8 ? g->krn_q4_gate_up_act_8 : g->krn_q4_gate_up_act_64;
    if (!g || !krn || n_tok < 1 || (K % QK) != 0 || FF < 1 || (FF % QK) != 0) return -1;
    int32_t qsb_out = qstride_out * (int32_t)sizeof(block_q8);
    int32_t qsb = qstride * (int32_t)sizeof(block_q8);
    int32_t nt = n_tok, nb = K / QK, ff = FF, act = act_type;
    g_ze.KernelSetArgumentValue(krn, 0, sizeof(void *), &wqs_gate);
    g_ze.KernelSetArgumentValue(krn, 1, sizeof(void *), &wd_gate);
    g_ze.KernelSetArgumentValue(krn, 2, sizeof(void *), &wqs_up);
    g_ze.KernelSetArgumentValue(krn, 3, sizeof(void *), &wd_up);
    g_ze.KernelSetArgumentValue(krn, 4, sizeof(void *), &qa);
    g_ze.KernelSetArgumentValue(krn, 5, sizeof(void *), &qa_out);
    g_ze.KernelSetArgumentValue(krn, 6, sizeof(qsb_out), &qsb_out);
    g_ze.KernelSetArgumentValue(krn, 7, sizeof(qsb), &qsb);
    g_ze.KernelSetArgumentValue(krn, 8, sizeof(nt), &nt);
    g_ze.KernelSetArgumentValue(krn, 9, sizeof(nb), &nb);
    g_ze.KernelSetArgumentValue(krn, 10, sizeof(ff), &ff);
    g_ze.KernelSetArgumentValue(krn, 11, sizeof(act), &act);
    ze_group_count_t gc = use8
        ? (ze_group_count_t){ .groupCountX = (uint32_t)((n_tok + 7) / 8),  .groupCountY = (uint32_t)((FF + 63) / 64),   .groupCountZ = 1 }
        : (ze_group_count_t){ .groupCountX = (uint32_t)((n_tok + 63) / 64), .groupCountY = (uint32_t)((FF + 127) / 128), .groupCountZ = 1 };
    if (g_ze.CommandListAppendLaunchKernel(g->cl, krn, &gc, NULL, 0, NULL) != ZE_RESULT_SUCCESS)
        return -1;
    return lfm_gpu_barrier(g);
}

static int gpu_norm_quant(lfm_gpu *g, const float *x, int ldx, const float *w,
                          block_q8 *qa, int qstride, int n_tok, int E, float eps, float *hidden) {
    if (!g || !g->krn_norm_quant || n_tok < 1) return -1;
    int32_t qsb = qstride * (int32_t)sizeof(block_q8);
    int32_t nt = n_tok, e_dim = E, ld = ldx;
    g_ze.KernelSetArgumentValue(g->krn_norm_quant, 0, sizeof(void *), &x);
    g_ze.KernelSetArgumentValue(g->krn_norm_quant, 1, sizeof(ld), &ld);
    g_ze.KernelSetArgumentValue(g->krn_norm_quant, 2, sizeof(void *), &w);
    g_ze.KernelSetArgumentValue(g->krn_norm_quant, 3, sizeof(void *), &qa);
    g_ze.KernelSetArgumentValue(g->krn_norm_quant, 4, sizeof(qsb), &qsb);
    g_ze.KernelSetArgumentValue(g->krn_norm_quant, 5, sizeof(nt), &nt);
    g_ze.KernelSetArgumentValue(g->krn_norm_quant, 6, sizeof(e_dim), &e_dim);
    g_ze.KernelSetArgumentValue(g->krn_norm_quant, 7, sizeof(eps), &eps);
    g_ze.KernelSetArgumentValue(g->krn_norm_quant, 8, sizeof(void *), &hidden);
    ze_group_count_t gc = { (uint32_t)n_tok, 1, 1 };
    if (g_ze.CommandListAppendLaunchKernel(g->cl, g->krn_norm_quant, &gc, NULL, 0, NULL) != ZE_RESULT_SUCCESS)
        return -1;
    return lfm_gpu_barrier(g);
}

int lfm_gpu_rmsnorm_quant(lfm_gpu *g, const float *x, int ldx, const float *w,
                          block_q8 *qa, int qstride, int n_tok, int E, float eps) {
    return gpu_norm_quant(g, x, ldx, w, qa, qstride, n_tok, E, eps, NULL);
}

int lfm_gpu_head_norm_quant(lfm_gpu *g, const float *x, int ldx, const float *w,
                            block_q8 *qa, float *hidden, int n_tok, int E, float eps) {
    return gpu_norm_quant(g, x, ldx, w, qa, E / QK, n_tok, E, eps, hidden);
}

static double head_clock_ms(void) {
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    return now.tv_sec * 1e3 + now.tv_nsec * 1e-6;
}

static int prepare_compact_head(lfm_gpu *g, const qmat *m) {
    if (g->compact_weights)
        return g->compact_source == m->w && g->compact_in == m->in && g->compact_out == m->out;
    if (!m->w) return 0;
    const int blocks = m->in / 256;
    const size_t groups = ((size_t)m->out + 7) / 8;
    const size_t bytes = groups * blocks * 384 * sizeof(uint32_t);
    ze_host_mem_alloc_desc_t desc = { .stype = ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC };
    void *storage = NULL;
    if (g_ze.MemAllocHost(g_ze.ctx, &desc, bytes, 4096, &storage) != ZE_RESULT_SUCCESS)
        return 0;
    const block_q6_K *src = m->w;
    uint32_t *dst = storage;
    for (size_t group = 0; group < groups; group++) {
        for (int b = 0; b < blocks; b++) {
            for (int lane = 0; lane < 8; lane++) {
                const size_t row = group * 8 + lane;
                if (row >= (size_t)m->out) continue;
                const block_q6_K *block = src + row * blocks + b;
                const uint8_t *bits = (const uint8_t *)block;
                for (int word = 0; word < 48; word++)
                    memcpy(dst + word * 8 + lane, bits + word * 4, 4);
            }
            dst += 384;
        }
    }
    g->compact_weights = storage;
    g->compact_source = m->w;
    g->compact_in = m->in;
    g->compact_out = m->out;
    return 1;
}

static void init_head_timing(lfm_gpu *g) {
    if (!g_ze.EventQueryKernelTimestamp || !g_ze.EventPoolCreate || !g_ze.EventPoolDestroy ||
        !g_ze.EventCreate || !g_ze.EventDestroy || !g_ze.EventHostReset) return;
    g->head_properties.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES_1_2;
    if (g_ze.DeviceGetProperties(g_ze.dev, &g->head_properties) != ZE_RESULT_SUCCESS ||
        !g->head_properties.timerResolution || !g->head_properties.kernelTimestampValidBits) return;
    ze_event_pool_desc_t pool = { .stype = ZE_STRUCTURE_TYPE_EVENT_POOL_DESC,
        .flags = ZE_EVENT_POOL_FLAG_HOST_VISIBLE | ZE_EVENT_POOL_FLAG_KERNEL_TIMESTAMP, .count = 1 };
    if (g_ze.EventPoolCreate(g_ze.ctx, &pool, 1, &g_ze.dev, &g->head_event_pool) != ZE_RESULT_SUCCESS) return;
    ze_event_desc_t event = { .stype = ZE_STRUCTURE_TYPE_EVENT_DESC, .signal = ZE_EVENT_SCOPE_FLAG_HOST };
    g_ze.EventCreate(g->head_event_pool, &event, &g->head_event);
}

int lfm_gpu_gemv_q6_k_q8(lfm_gpu *g, const qmat *m, const block_q8 *qa, float *y) {
    if (!g || !m || m->type != GT_Q6_K || !m->qs || !m->d ||
        !qa || !y || m->in <= 0 || m->in % 256 != 0 || m->out <= 0) return -1;
    if (g->head_calls++ == 0) {
        const char *variant = getenv("LFMX_QWEN4_HEAD_VARIANT");
        if (variant && strcmp(variant, "compact") == 0) g->head_variant = 1;
        if (variant && strcmp(variant, "two-rows") == 0) g->head_variant = 2;
        const char *timing = getenv("LFMX_QWEN4_HEAD_TIMING");
        if (timing && strcmp(timing, "1") == 0) {
            g->head_timing = 1;
            init_head_timing(g);
        }
    }
    ze_kernel_handle_t krn = g->krn_q6_k_q8_gemv;
    const void *weights = m->qs;
    unsigned rows_per_wg = 64;
    if (g->head_variant == 1) {
        if (!g->krn_q6_k_compact || !prepare_compact_head(g, m)) return -1;
        krn = g->krn_q6_k_compact;
        weights = g->compact_weights;
    } else if (g->head_variant == 2) {
        krn = g->krn_q6_k_two_rows;
        rows_per_wg = 128;
    }
    if (!krn) return -1;
    const int32_t nb = m->in / QK, rows = m->out;
    if (g_ze.KernelSetArgumentValue(krn, 0, sizeof(weights), &weights) != ZE_RESULT_SUCCESS ||
        g_ze.KernelSetArgumentValue(krn, 1, sizeof(m->d), &m->d) != ZE_RESULT_SUCCESS ||
        g_ze.KernelSetArgumentValue(krn, 2, sizeof(qa), &qa) != ZE_RESULT_SUCCESS ||
        g_ze.KernelSetArgumentValue(krn, 3, sizeof(y), &y) != ZE_RESULT_SUCCESS ||
        g_ze.KernelSetArgumentValue(krn, 4, sizeof(nb), &nb) != ZE_RESULT_SUCCESS ||
        g_ze.KernelSetArgumentValue(krn, 5, sizeof(rows), &rows) != ZE_RESULT_SUCCESS) return -1;
    ze_group_count_t gc = { ((uint32_t)rows + rows_per_wg - 1) / rows_per_wg, 1, 1 };
    /* Sample a second dispatch while the same weights and GPU are warm. */
    const int sample = g->head_timing && g->head_calls % 64 == 0;
    for (int pass = 0; pass < (sample ? 2 : 1); pass++) {
        ze_event_handle_t event = sample ? g->head_event : NULL;
        if (event && g_ze.EventHostReset(event) != ZE_RESULT_SUCCESS) event = NULL;
        const double start = sample ? head_clock_ms() : 0.0;
        if (g_ze.CommandListAppendLaunchKernel(g->cl, krn, &gc, event, 0, NULL) != ZE_RESULT_SUCCESS ||
            lfm_gpu_sync(g) != 0) return -1;
        if (sample) {
            const double wall = head_clock_ms() - start;
            ze_kernel_timestamp_result_t timestamps;
            double kernel = -1.0;
            if (event && g_ze.EventQueryKernelTimestamp(event, &timestamps) == ZE_RESULT_SUCCESS) {
                const unsigned bits = g->head_properties.kernelTimestampValidBits;
                const uint64_t mask = bits >= 64 ? UINT64_MAX : (UINT64_C(1) << bits) - 1;
                const uint64_t ticks = (timestamps.global.kernelEnd - timestamps.global.kernelStart) & mask;
                kernel = (double)ticks * 1e3 / g->head_properties.timerResolution;
            }
            fprintf(stderr, "head timing pass=%d kernel_ms=%.4f submit_wait_ms=%.4f\n", pass, kernel, wall);
        }
    }
    return 0;
}

int lfm_gpu_softcap(lfm_gpu *g, float *logits, int n_tok, int vocab, float softcap) {
    if (!g || !g->krn_head_softcap || n_tok < 1 || vocab < 1) return -1;
    if (softcap <= 0.0f) return 0;
    int32_t nt = n_tok, v = vocab;
    g_ze.KernelSetArgumentValue(g->krn_head_softcap, 0, sizeof(void *), &logits);
    g_ze.KernelSetArgumentValue(g->krn_head_softcap, 1, sizeof(v), &v);
    g_ze.KernelSetArgumentValue(g->krn_head_softcap, 2, sizeof(nt), &nt);
    g_ze.KernelSetArgumentValue(g->krn_head_softcap, 3, sizeof(softcap), &softcap);
    ze_group_count_t gc = { (uint32_t)((vocab + 63) / 64), (uint32_t)n_tok, 1 };
    if (g_ze.CommandListAppendLaunchKernel(g->cl, g->krn_head_softcap, &gc, NULL, 0, NULL) != ZE_RESULT_SUCCESS)
        return -1;
    return lfm_gpu_barrier(g);
}

int lfm_gpu_act_mul_quant(lfm_gpu *g, const float *gate, int ld_gate, const float *up, int ld_up,
                          block_q8 *qa, int qstride, int n_tok, int FF, int act_type) {
    if (!g || !g->krn_silu_mul_quant || n_tok < 1) return -1;
    int32_t qsb = qstride * (int32_t)sizeof(block_q8);
    int32_t nt = n_tok, ff_dim = FF, ldg = ld_gate, ldu = ld_up, act = act_type;
    g_ze.KernelSetArgumentValue(g->krn_silu_mul_quant, 0, sizeof(void *), &gate);
    g_ze.KernelSetArgumentValue(g->krn_silu_mul_quant, 1, sizeof(ldg), &ldg);
    g_ze.KernelSetArgumentValue(g->krn_silu_mul_quant, 2, sizeof(void *), &up);
    g_ze.KernelSetArgumentValue(g->krn_silu_mul_quant, 3, sizeof(ldu), &ldu);
    g_ze.KernelSetArgumentValue(g->krn_silu_mul_quant, 4, sizeof(void *), &qa);
    g_ze.KernelSetArgumentValue(g->krn_silu_mul_quant, 5, sizeof(qsb), &qsb);
    g_ze.KernelSetArgumentValue(g->krn_silu_mul_quant, 6, sizeof(nt), &nt);
    g_ze.KernelSetArgumentValue(g->krn_silu_mul_quant, 7, sizeof(ff_dim), &ff_dim);
    g_ze.KernelSetArgumentValue(g->krn_silu_mul_quant, 8, sizeof(act), &act);
    ze_group_count_t gc = { (uint32_t)n_tok, 1, 1 };
    if (g_ze.CommandListAppendLaunchKernel(g->cl, g->krn_silu_mul_quant, &gc, NULL, 0, NULL) != ZE_RESULT_SUCCESS)
        return -1;
    return lfm_gpu_barrier(g);
}

int lfm_gpu_silu_mul_quant(lfm_gpu *g, const float *gate, int ld_gate, const float *up, int ld_up,
                           block_q8 *qa, int qstride, int n_tok, int FF) {
    return lfm_gpu_act_mul_quant(g, gate, ld_gate, up, ld_up, qa, qstride, n_tok, FF, 0);
}

int lfm_gpu_postnorm_res_scale(lfm_gpu *g, float *x, int ldx, const float *res, int ld_res,
                               const float *w, int n_tok, int E, float eps, float out_scale) {
    if (!g || !g->krn_postnorm_res || n_tok < 1) return -1;
    int32_t nt = n_tok, e_dim = E, ld_x = ldx, ldr = ld_res;
    g_ze.KernelSetArgumentValue(g->krn_postnorm_res, 0, sizeof(void *), &x);
    g_ze.KernelSetArgumentValue(g->krn_postnorm_res, 1, sizeof(ld_x), &ld_x);
    g_ze.KernelSetArgumentValue(g->krn_postnorm_res, 2, sizeof(void *), &res);
    g_ze.KernelSetArgumentValue(g->krn_postnorm_res, 3, sizeof(ldr), &ldr);
    g_ze.KernelSetArgumentValue(g->krn_postnorm_res, 4, sizeof(void *), &w);
    g_ze.KernelSetArgumentValue(g->krn_postnorm_res, 5, sizeof(nt), &nt);
    g_ze.KernelSetArgumentValue(g->krn_postnorm_res, 6, sizeof(e_dim), &e_dim);
    g_ze.KernelSetArgumentValue(g->krn_postnorm_res, 7, sizeof(eps), &eps);
    g_ze.KernelSetArgumentValue(g->krn_postnorm_res, 8, sizeof(out_scale), &out_scale);
    ze_group_count_t gc = { (uint32_t)n_tok, 1, 1 };
    if (g_ze.CommandListAppendLaunchKernel(g->cl, g->krn_postnorm_res, &gc, NULL, 0, NULL) != ZE_RESULT_SUCCESS)
        return -1;
    return lfm_gpu_barrier(g);
}

int lfm_gpu_postnorm_res(lfm_gpu *g, float *x, int ldx, const float *res, int ld_res,
                         const float *w, int n_tok, int E, float eps) {
    return lfm_gpu_postnorm_res_scale(g, x, ldx, res, ld_res, w, n_tok, E, eps, 1.0f);
}

int lfm_gpu_fused_add_rmsnorm_q8(lfm_gpu *g, float *x, int ldx, const float *res, int ld_res,
                                 const float *post_w, const float *next_w,
                                 block_q8 *qa, int qstride, int n_tok, int E, float eps, float out_scale) {
    if ((E & 31) != 0 || !g || !g->krn_fused_add_rmsnorm_q8 || n_tok < 1) return -1;
    int ld_x = ldx, ldr = ld_res, qs_bytes = qstride * (int)sizeof(block_q8), nt = n_tok, e_dim = E;
    g_ze.KernelSetArgumentValue(g->krn_fused_add_rmsnorm_q8, 0, sizeof(void *), &x);
    g_ze.KernelSetArgumentValue(g->krn_fused_add_rmsnorm_q8, 1, sizeof(ld_x), &ld_x);
    g_ze.KernelSetArgumentValue(g->krn_fused_add_rmsnorm_q8, 2, sizeof(void *), &res);
    g_ze.KernelSetArgumentValue(g->krn_fused_add_rmsnorm_q8, 3, sizeof(ldr), &ldr);
    g_ze.KernelSetArgumentValue(g->krn_fused_add_rmsnorm_q8, 4, sizeof(void *), &post_w);
    g_ze.KernelSetArgumentValue(g->krn_fused_add_rmsnorm_q8, 5, sizeof(void *), &next_w);
    g_ze.KernelSetArgumentValue(g->krn_fused_add_rmsnorm_q8, 6, sizeof(void *), &qa);
    g_ze.KernelSetArgumentValue(g->krn_fused_add_rmsnorm_q8, 7, sizeof(qs_bytes), &qs_bytes);
    g_ze.KernelSetArgumentValue(g->krn_fused_add_rmsnorm_q8, 8, sizeof(nt), &nt);
    g_ze.KernelSetArgumentValue(g->krn_fused_add_rmsnorm_q8, 9, sizeof(e_dim), &e_dim);
    g_ze.KernelSetArgumentValue(g->krn_fused_add_rmsnorm_q8, 10, sizeof(eps), &eps);
    g_ze.KernelSetArgumentValue(g->krn_fused_add_rmsnorm_q8, 11, sizeof(out_scale), &out_scale);
    ze_group_count_t gc = { (uint32_t)n_tok, 1, 1 };
    if (g_ze.CommandListAppendLaunchKernel(g->cl, g->krn_fused_add_rmsnorm_q8, &gc, NULL, 0, NULL) != ZE_RESULT_SUCCESS)
        return -1;
    return 0;
}

int lfm_gpu_quant(lfm_gpu *g, const float *src, int ld_src,
                  block_q8 *qa, int qstride, int n_tok, int K) {
    if (!g || !g->krn_quant_q8 || n_tok < 1) return -1;
    int32_t qsb = qstride * (int32_t)sizeof(block_q8);
    int32_t nt = n_tok, k_dim = K, ld = ld_src;
    g_ze.KernelSetArgumentValue(g->krn_quant_q8, 0, sizeof(void *), &src);
    g_ze.KernelSetArgumentValue(g->krn_quant_q8, 1, sizeof(ld), &ld);
    g_ze.KernelSetArgumentValue(g->krn_quant_q8, 2, sizeof(void *), &qa);
    g_ze.KernelSetArgumentValue(g->krn_quant_q8, 3, sizeof(qsb), &qsb);
    g_ze.KernelSetArgumentValue(g->krn_quant_q8, 4, sizeof(nt), &nt);
    g_ze.KernelSetArgumentValue(g->krn_quant_q8, 5, sizeof(k_dim), &k_dim);
    ze_group_count_t gc = { (uint32_t)n_tok, 1, 1 };
    if (g_ze.CommandListAppendLaunchKernel(g->cl, g->krn_quant_q8, &gc, NULL, 0, NULL) != ZE_RESULT_SUCCESS)
        return -1;
    return lfm_gpu_barrier(g);
}

static int gpu_short_conv_impl(lfm_gpu *g, const float *in, int ld_in, void *out, int ld_out,
                               float *conv_state, const float *conv_w, int n_tok, int E, int K,
                               int out_f32) {
    if (!g || !g->krn_short_conv || n_tok < 1) return -1;
    int32_t nt = n_tok, e_dim = E, k_dim = K, ldi = ld_in, ldo = ld_out, f32_flag = out_f32;
    g_ze.KernelSetArgumentValue(g->krn_short_conv, 0, sizeof(void *), &in);
    g_ze.KernelSetArgumentValue(g->krn_short_conv, 1, sizeof(ldi), &ldi);
    g_ze.KernelSetArgumentValue(g->krn_short_conv, 2, sizeof(void *), &out);
    g_ze.KernelSetArgumentValue(g->krn_short_conv, 3, sizeof(ldo), &ldo);
    g_ze.KernelSetArgumentValue(g->krn_short_conv, 4, sizeof(void *), &conv_state);
    g_ze.KernelSetArgumentValue(g->krn_short_conv, 5, sizeof(void *), &conv_w);
    g_ze.KernelSetArgumentValue(g->krn_short_conv, 6, sizeof(nt), &nt);
    g_ze.KernelSetArgumentValue(g->krn_short_conv, 7, sizeof(e_dim), &e_dim);
    g_ze.KernelSetArgumentValue(g->krn_short_conv, 8, sizeof(k_dim), &k_dim);
    g_ze.KernelSetArgumentValue(g->krn_short_conv, 9, sizeof(f32_flag), &f32_flag);
    uint32_t wg = (uint32_t)((E + 63) / 64);
    ze_group_count_t gc = { wg, (uint32_t)((n_tok + 15) / 16), 1 };
    if (g_ze.CommandListAppendLaunchKernel(g->cl, g->krn_short_conv, &gc, NULL, 0, NULL) != ZE_RESULT_SUCCESS)
        return -1;
    return lfm_gpu_barrier(g);
}

int lfm_gpu_short_conv(lfm_gpu *g, const float *in, int ld_in, void *out, int ld_out,
                       float *conv_state, const float *conv_w, int n_tok, int E, int K) {
    return gpu_short_conv_impl(g, in, ld_in, out, ld_out, conv_state, conv_w, n_tok, E, K, 0);
}

int lfm_gpu_short_conv_f32(lfm_gpu *g, const float *in, int ld_in, float *out, int ld_out,
                           float *conv_state, const float *conv_w, int n_tok, int E, int K) {
    return gpu_short_conv_impl(g, in, ld_in, out, ld_out, conv_state, conv_w, n_tok, E, K, 1);
}

int lfm_gpu_attn_qk_prep_rope(lfm_gpu *g, float *q, int ld_q, float *k, int ld_k,
                              const float *v, int ld_v, const float *q_norm, const float *k_norm,
                              const float *ifreq, void *kc, void *vc,
                              int pos0, int win, int cap_a,
                              int n_tok, int H, int KV, int D, float eps, int v_norm, int r_dim) {
    if (!g || !g->krn_attn_qk_prep || n_tok < 1) return -1;
    int32_t ldq = ld_q, ldk = ld_k, ldv = ld_v;
    int32_t p0 = pos0, w = win, cap = cap_a;
    int32_t nt = n_tok, h_dim = H, kv_dim = KV, d_dim = D, vn = v_norm, rd = r_dim;
    g_ze.KernelSetArgumentValue(g->krn_attn_qk_prep, 0, sizeof(void *), &q);
    g_ze.KernelSetArgumentValue(g->krn_attn_qk_prep, 1, sizeof(ldq), &ldq);
    g_ze.KernelSetArgumentValue(g->krn_attn_qk_prep, 2, sizeof(void *), &k);
    g_ze.KernelSetArgumentValue(g->krn_attn_qk_prep, 3, sizeof(ldk), &ldk);
    g_ze.KernelSetArgumentValue(g->krn_attn_qk_prep, 4, sizeof(void *), &v);
    g_ze.KernelSetArgumentValue(g->krn_attn_qk_prep, 5, sizeof(ldv), &ldv);
    g_ze.KernelSetArgumentValue(g->krn_attn_qk_prep, 6, sizeof(void *), &q_norm);
    g_ze.KernelSetArgumentValue(g->krn_attn_qk_prep, 7, sizeof(void *), &k_norm);
    g_ze.KernelSetArgumentValue(g->krn_attn_qk_prep, 8, sizeof(void *), &ifreq);
    g_ze.KernelSetArgumentValue(g->krn_attn_qk_prep, 9, sizeof(void *), &kc);
    g_ze.KernelSetArgumentValue(g->krn_attn_qk_prep, 10, sizeof(void *), &vc);
    g_ze.KernelSetArgumentValue(g->krn_attn_qk_prep, 11, sizeof(p0), &p0);
    g_ze.KernelSetArgumentValue(g->krn_attn_qk_prep, 12, sizeof(w), &w);
    g_ze.KernelSetArgumentValue(g->krn_attn_qk_prep, 13, sizeof(cap), &cap);
    g_ze.KernelSetArgumentValue(g->krn_attn_qk_prep, 14, sizeof(nt), &nt);
    g_ze.KernelSetArgumentValue(g->krn_attn_qk_prep, 15, sizeof(h_dim), &h_dim);
    g_ze.KernelSetArgumentValue(g->krn_attn_qk_prep, 16, sizeof(kv_dim), &kv_dim);
    g_ze.KernelSetArgumentValue(g->krn_attn_qk_prep, 17, sizeof(d_dim), &d_dim);
    g_ze.KernelSetArgumentValue(g->krn_attn_qk_prep, 18, sizeof(eps), &eps);
    g_ze.KernelSetArgumentValue(g->krn_attn_qk_prep, 19, sizeof(vn), &vn);
    g_ze.KernelSetArgumentValue(g->krn_attn_qk_prep, 20, sizeof(rd), &rd);
    ze_group_count_t gc = { (uint32_t)n_tok, 1, 1 };
    if (g_ze.CommandListAppendLaunchKernel(g->cl, g->krn_attn_qk_prep, &gc, NULL, 0, NULL) != ZE_RESULT_SUCCESS)
        return -1;
    return lfm_gpu_barrier(g);
}

int lfm_gpu_attn_qk_prep_ex(lfm_gpu *g, float *q, int ld_q, float *k, int ld_k,
                            const float *v, int ld_v, const float *q_norm, const float *k_norm,
                            const float *ifreq, void *kc, void *vc,
                            int pos0, int win, int cap_a,
                            int n_tok, int H, int KV, int D, float eps, int v_norm) {
    return lfm_gpu_attn_qk_prep_rope(g, q, ld_q, k, ld_k, v, ld_v, q_norm, k_norm,
                                     ifreq, kc, vc, pos0, win, cap_a, n_tok, H, KV, D, eps, v_norm, D);
}

int lfm_gpu_attn_qk_prep(lfm_gpu *g, float *q, int ld_q, float *k, int ld_k,
                         const float *v, int ld_v, const float *q_norm, const float *k_norm,
                         const float *ifreq, void *kc, void *vc,
                         int pos0, int win, int cap_a,
                         int n_tok, int H, int KV, int D, float eps) {
    return lfm_gpu_attn_qk_prep_ex(g, q, ld_q, k, ld_k, v, ld_v, q_norm, k_norm,
                                   ifreq, kc, vc, pos0, win, cap_a, n_tok, H, KV, D, eps, 0);
}

int lfm_gpu_attn_flash_q8(lfm_gpu *g, const float *q, int ld_q,
                          const void *kc, const void *vc,
                          const float *gate, int ld_gate,
                          float *out, int ld_out, void *out_f16,
                          void *out_q8, int qstride,
                          int pos0, int win, int cap_a, float scale,
                          int n_tok, int H, int KV, int D) {
    if (!g || !g->krn_attn_flash || n_tok < 1) return -1;
    int32_t ldq = ld_q, ldg = ld_gate, ldo = ld_out;
    int32_t p0 = pos0, w = win, cap = cap_a;
    int32_t nt = n_tok, h_dim = H, kv_dim = KV, d_dim = D;
    int32_t qsb = qstride * (int32_t)sizeof(block_q8);

    if (g->krn_attn_flash_xmx && H == 16 && KV == 4 && D == 128) {
        g_ze.KernelSetArgumentValue(g->krn_attn_flash_xmx, 0, sizeof(void *), &q);
        g_ze.KernelSetArgumentValue(g->krn_attn_flash_xmx, 1, sizeof(ldq), &ldq);
        g_ze.KernelSetArgumentValue(g->krn_attn_flash_xmx, 2, sizeof(void *), &kc);
        g_ze.KernelSetArgumentValue(g->krn_attn_flash_xmx, 3, sizeof(void *), &vc);
        g_ze.KernelSetArgumentValue(g->krn_attn_flash_xmx, 4, sizeof(void *), &gate);
        g_ze.KernelSetArgumentValue(g->krn_attn_flash_xmx, 5, sizeof(ldg), &ldg);
        void *out_f32 = out_q8 ? NULL : out;
        g_ze.KernelSetArgumentValue(g->krn_attn_flash_xmx, 6, sizeof(void *), &out_f32);
        g_ze.KernelSetArgumentValue(g->krn_attn_flash_xmx, 7, sizeof(ldo), &ldo);
        g_ze.KernelSetArgumentValue(g->krn_attn_flash_xmx, 8, sizeof(void *), &out_f16);
        g_ze.KernelSetArgumentValue(g->krn_attn_flash_xmx, 9, sizeof(p0), &p0);
        g_ze.KernelSetArgumentValue(g->krn_attn_flash_xmx, 10, sizeof(w), &w);
        g_ze.KernelSetArgumentValue(g->krn_attn_flash_xmx, 11, sizeof(cap), &cap);
        g_ze.KernelSetArgumentValue(g->krn_attn_flash_xmx, 12, sizeof(scale), &scale);
        g_ze.KernelSetArgumentValue(g->krn_attn_flash_xmx, 13, sizeof(nt), &nt);
        g_ze.KernelSetArgumentValue(g->krn_attn_flash_xmx, 14, sizeof(h_dim), &h_dim);
        g_ze.KernelSetArgumentValue(g->krn_attn_flash_xmx, 15, sizeof(kv_dim), &kv_dim);
        g_ze.KernelSetArgumentValue(g->krn_attn_flash_xmx, 16, sizeof(d_dim), &d_dim);
        g_ze.KernelSetArgumentValue(g->krn_attn_flash_xmx, 17, sizeof(void *), &out_q8);
        g_ze.KernelSetArgumentValue(g->krn_attn_flash_xmx, 18, sizeof(qsb), &qsb);
        ze_group_count_t gc = { (uint32_t)KV, (uint32_t)((n_tok + 15) / 16), 1 };
        if (g_ze.CommandListAppendLaunchKernel(g->cl, g->krn_attn_flash_xmx, &gc, NULL, 0, NULL) != ZE_RESULT_SUCCESS)
            return -1;
        return lfm_gpu_barrier(g);
    }

    if (((D == 256 && g->krn_attn_flash_xmx_d256) || (D == 512 && g->krn_attn_flash_xmx_d512)) &&
        KV > 0 && (H % KV) == 0) {
        ze_kernel_handle_t krn = (D == 256) ? g->krn_attn_flash_xmx_d256 : g->krn_attn_flash_xmx_d512;
        int gqa = H / KV;
        int tiles_per_wg = (D == 256) ? 8 : 4;
        int32_t hpw = (tiles_per_wg >= 4 && gqa % 4 == 0) ? 4 : ((gqa % 2 == 0) ? 2 : 1);
        int head_tiles = gqa / hpw;
        int tok_per_wg = (tiles_per_wg / hpw) * 8;
        g_ze.KernelSetArgumentValue(krn, 0, sizeof(void *), &q);
        g_ze.KernelSetArgumentValue(krn, 1, sizeof(ldq), &ldq);
        g_ze.KernelSetArgumentValue(krn, 2, sizeof(void *), &kc);
        g_ze.KernelSetArgumentValue(krn, 3, sizeof(void *), &vc);
        g_ze.KernelSetArgumentValue(krn, 4, sizeof(void *), &gate);
        g_ze.KernelSetArgumentValue(krn, 5, sizeof(ldg), &ldg);
        void *out_f32 = out_q8 ? NULL : out;
        g_ze.KernelSetArgumentValue(krn, 6, sizeof(void *), &out_f32);
        g_ze.KernelSetArgumentValue(krn, 7, sizeof(ldo), &ldo);
        g_ze.KernelSetArgumentValue(krn, 8, sizeof(void *), &out_f16);
        g_ze.KernelSetArgumentValue(krn, 9, sizeof(p0), &p0);
        g_ze.KernelSetArgumentValue(krn, 10, sizeof(w), &w);
        g_ze.KernelSetArgumentValue(krn, 11, sizeof(cap), &cap);
        g_ze.KernelSetArgumentValue(krn, 12, sizeof(scale), &scale);
        g_ze.KernelSetArgumentValue(krn, 13, sizeof(nt), &nt);
        g_ze.KernelSetArgumentValue(krn, 14, sizeof(h_dim), &h_dim);
        g_ze.KernelSetArgumentValue(krn, 15, sizeof(kv_dim), &kv_dim);
        g_ze.KernelSetArgumentValue(krn, 16, sizeof(d_dim), &d_dim);
        g_ze.KernelSetArgumentValue(krn, 17, sizeof(hpw), &hpw);
        g_ze.KernelSetArgumentValue(krn, 18, sizeof(void *), &out_q8);
        g_ze.KernelSetArgumentValue(krn, 19, sizeof(qsb), &qsb);
        ze_group_count_t gc = {
            (uint32_t)(KV * head_tiles),
            (uint32_t)((n_tok + tok_per_wg - 1) / tok_per_wg),
            1
        };
        if (g_ze.CommandListAppendLaunchKernel(g->cl, krn, &gc, NULL, 0, NULL) != ZE_RESULT_SUCCESS)
            return -1;
        return lfm_gpu_barrier(g);
    }

    ze_kernel_handle_t krn = (D == 128) ? g->krn_attn_flash : g->krn_attn_flash_gen;
    if (!krn) return -1;
    g_ze.KernelSetArgumentValue(krn, 0, sizeof(void *), &q);
    g_ze.KernelSetArgumentValue(krn, 1, sizeof(ldq), &ldq);
    g_ze.KernelSetArgumentValue(krn, 2, sizeof(void *), &kc);
    g_ze.KernelSetArgumentValue(krn, 3, sizeof(void *), &vc);
    g_ze.KernelSetArgumentValue(krn, 4, sizeof(void *), &gate);
    g_ze.KernelSetArgumentValue(krn, 5, sizeof(ldg), &ldg);
    g_ze.KernelSetArgumentValue(krn, 6, sizeof(void *), &out);
    g_ze.KernelSetArgumentValue(krn, 7, sizeof(ldo), &ldo);
    g_ze.KernelSetArgumentValue(krn, 8, sizeof(void *), &out_f16);
    g_ze.KernelSetArgumentValue(krn, 9, sizeof(p0), &p0);
    g_ze.KernelSetArgumentValue(krn, 10, sizeof(w), &w);
    g_ze.KernelSetArgumentValue(krn, 11, sizeof(cap), &cap);
    g_ze.KernelSetArgumentValue(krn, 12, sizeof(scale), &scale);
    g_ze.KernelSetArgumentValue(krn, 13, sizeof(nt), &nt);
    g_ze.KernelSetArgumentValue(krn, 14, sizeof(h_dim), &h_dim);
    g_ze.KernelSetArgumentValue(krn, 15, sizeof(kv_dim), &kv_dim);
    g_ze.KernelSetArgumentValue(krn, 16, sizeof(d_dim), &d_dim);
    ze_group_count_t gc = (D == 128)
        ? (ze_group_count_t){ (uint32_t)((H + 1) / 2), (uint32_t)((n_tok + 15) / 16), 1 }
        : (ze_group_count_t){ (uint32_t)H, (uint32_t)((n_tok + 7) / 8), 1 };
    if (g_ze.CommandListAppendLaunchKernel(g->cl, krn, &gc, NULL, 0, NULL) != ZE_RESULT_SUCCESS)
        return -1;
    if (lfm_gpu_barrier(g) != 0) return -1;
    if (out_q8 && out) {
        return lfm_gpu_quant(g, out, ld_out, out_q8, qstride, n_tok, H * D);
    }
    return 0;
}

int lfm_gpu_attn_flash(lfm_gpu *g, const float *q, int ld_q,
                       const void *kc, const void *vc,
                       const float *gate, int ld_gate,
                       float *out, int ld_out, void *out_f16,
                       int pos0, int win, int cap_a, float scale,
                       int n_tok, int H, int KV, int D) {
    return lfm_gpu_attn_flash_q8(g, q, ld_q, kc, vc, gate, ld_gate,
                                 out, ld_out, out_f16, NULL, 0,
                                 pos0, win, cap_a, scale, n_tok, H, KV, D);
}

int lfm_gpu_mm_f16_async(lfm_gpu *g, const mm_task *tasks, int n_tasks,
                         const void *ha, int ld_ha, int n_tok) {
    if (!g || !g->krn_f16_systolic || n_tasks < 1 || n_tasks > 4 || n_tok < 1) return -1;
    for (int i = 0; i < n_tasks; i++)
        if (!tasks[i].m->fp16_b) return -1;

    const int rtile = 128;
    const void *b_ptr[4] = { NULL, NULL, NULL, NULL };
    void *y[4] = { NULL, NULL, NULL, NULL };
    int32_t wg_end[4] = { 0 }, out_rows[4] = { 0 }, ldy[4] = { 0 };
    int32_t cum_wg = 0;
    for (int i = 0; i < 4; i++) {
        const mm_task *t = &tasks[i < n_tasks ? i : 0];
        b_ptr[i] = t->m->fp16_b;
        y[i] = t->y;
        out_rows[i] = i < n_tasks ? t->m->out : 0;
        ldy[i] = t->ld;
        if (i < n_tasks) cum_wg += (t->m->out + rtile - 1) / rtile;
        wg_end[i] = cum_wg;
    }
    if (cum_wg <= 0) return 0;
    int32_t K = tasks[0].m->in;
    int32_t nt = n_tok, ld = ld_ha;

    for (uint32_t i = 0; i < 4; i++) {
        g_ze.KernelSetArgumentValue(g->krn_f16_systolic, i * 2 + 0, sizeof(void *), &b_ptr[i]);
        g_ze.KernelSetArgumentValue(g->krn_f16_systolic, i * 2 + 1, sizeof(void *), &y[i]);
    }
    g_ze.KernelSetArgumentValue(g->krn_f16_systolic, 8, sizeof(void *), &ha);
    g_ze.KernelSetArgumentValue(g->krn_f16_systolic, 9, sizeof(ld), &ld);
    g_ze.KernelSetArgumentValue(g->krn_f16_systolic, 10, sizeof(int32_t) * 4, wg_end);
    g_ze.KernelSetArgumentValue(g->krn_f16_systolic, 11, sizeof(int32_t) * 4, out_rows);
    g_ze.KernelSetArgumentValue(g->krn_f16_systolic, 12, sizeof(int32_t) * 4, ldy);
    g_ze.KernelSetArgumentValue(g->krn_f16_systolic, 13, sizeof(K), &K);
    g_ze.KernelSetArgumentValue(g->krn_f16_systolic, 14, sizeof(nt), &nt);

    ze_group_count_t gc = {
        .groupCountX = (uint32_t)((n_tok + 63) / 64),
        .groupCountY = (uint32_t)cum_wg,
        .groupCountZ = 1
    };
    if (g_ze.CommandListAppendLaunchKernel(g->cl, g->krn_f16_systolic, &gc, NULL, 0, NULL) != ZE_RESULT_SUCCESS)
        return -1;
    return lfm_gpu_barrier(g);
}

int lfm_gpu_mm_f16(lfm_gpu *g, const mm_task *tasks, int n_tasks,
                   const void *ha, int ld_ha, int n_tok) {
    if (lfm_gpu_mm_f16_async(g, tasks, n_tasks, ha, ld_ha, n_tok) != 0) return -1;
    return lfm_gpu_sync(g);
}

static int gpu_mm_q_f16_batch(lfm_gpu *g, const mm_task *tasks, int n_tasks,
                              const void *ha, int ld_ha, int n_tok, int do_barrier) {
    if (!g || n_tasks < 1 || n_tasks > 4 || n_tok < 1) return -1;
    int type = tasks[0].m->type;
    int bf16_xmx_ok = 0;
    if (type == GT_BF16) {
        bf16_xmx_ok = (g->krn_bf16_f16_8 && g->krn_bf16_f16_16 && g->krn_bf16_f16_64);
        for (int i = 0; i < n_tasks && bf16_xmx_ok; i++) {
            if (tasks[i].m->in % QK != 0) bf16_xmx_ok = 0;
        }
        if (!bf16_xmx_ok) {
            ze_kernel_handle_t krn = g->krn_bf16_f16;
            if (!krn) return -1;
            for (int i = 0; i < n_tasks; i++) {
                const mm_task *t = &tasks[i];
                if (!t->m->qs) return -1;
                int32_t out_rows = t->m->out;
                int32_t k_dim = t->m->in;
                int32_t ld = ld_ha;
                int32_t ldy = t->ld;
                int32_t nt = n_tok;
                if (out_rows <= 0) continue;
                g_ze.KernelSetArgumentValue(krn, 0, sizeof(void *), &t->m->qs);
                g_ze.KernelSetArgumentValue(krn, 1, sizeof(void *), &ha);
                g_ze.KernelSetArgumentValue(krn, 2, sizeof(void *), &t->y);
                g_ze.KernelSetArgumentValue(krn, 3, sizeof(out_rows), &out_rows);
                g_ze.KernelSetArgumentValue(krn, 4, sizeof(k_dim), &k_dim);
                g_ze.KernelSetArgumentValue(krn, 5, sizeof(ld), &ld);
                g_ze.KernelSetArgumentValue(krn, 6, sizeof(ldy), &ldy);
                g_ze.KernelSetArgumentValue(krn, 7, sizeof(nt), &nt);
                ze_group_count_t gc = {
                    .groupCountX = (uint32_t)((out_rows + 7) / 8),
                    .groupCountY = (uint32_t)n_tok,
                    .groupCountZ = 1
                };
                if (g_ze.CommandListAppendLaunchKernel(g->cl, krn, &gc, NULL, 0, NULL) != ZE_RESULT_SUCCESS)
                    return -1;
            }
            return do_barrier ? lfm_gpu_barrier(g) : 0;
        }
    }
    ze_kernel_handle_t krn = NULL;
    int rtile = 256, ttile = 64;
    if (type == GT_BF16) {
        if (n_tok <= 8)       { krn = g->krn_bf16_f16_8;  rtile = 64;  ttile = 8; }
        else if (n_tok <= 16) { krn = g->krn_bf16_f16_16; rtile = 128; ttile = 16; }
        else                  { krn = g->krn_bf16_f16_64; }
    }
    else if (type == GT_Q4_0) krn = g->krn_q4_f16_64;
    else if (type == GT_Q4_1 || type == GT_Q4_K) {
        if (n_tok <= 8)       { krn = g->krn_q4_1_f16_8;  rtile = 64;  ttile = 8; }
        else if (n_tok <= 16) { krn = g->krn_q4_1_f16_16; rtile = 128; ttile = 16; }
        else                  { krn = g->krn_q4_1_f16_64; }
    }
    else if (type == GT_Q5_K) krn = g->krn_q5_k_f16_64;
    else if (type == GT_Q6_K) krn = g->krn_q6_k_f16_64;
    else if (type == GT_Q8_0) {
        if (n_tok <= 8)       { krn = g->krn_q8_f16_8;  rtile = 64;  ttile = 8; }
        else if (n_tok <= 16) { krn = g->krn_q8_f16_16; rtile = 128; ttile = 16; }
        else                  { krn = g->krn_q8_f16_64; }
    }
    else if (type == GT_IQ4_NL || type == GT_IQ4_XS) {
        if (n_tok <= 8)       { krn = g->krn_iq4_nl_f16_8;  rtile = 64;  ttile = 8; }
        else if (n_tok <= 16) { krn = g->krn_iq4_nl_f16_16; rtile = 128; ttile = 16; }
        else                  { krn = g->krn_iq4_nl_f16_64; }
    }
    else if (type == GT_NVFP4) {
        if (n_tok <= 8)       { krn = g->krn_nvfp4_f16_8;  rtile = 64;  ttile = 8; }
        else if (n_tok <= 16) { krn = g->krn_nvfp4_f16_16; rtile = 128; ttile = 16; }
        else                  { krn = g->krn_nvfp4_f16_64; }
    }
    else if (type == GT_PTQ1_0) krn = g->krn_ptq1_0_f16_64;
    if (!krn) return -1;

    const void *wqs[4] = { NULL, NULL, NULL, NULL };
    const void *wd[4]  = { NULL, NULL, NULL, NULL };
    void *y[4]         = { NULL, NULL, NULL, NULL };
    int32_t wg_end[4] = { 0 }, out_rows[4] = { 0 }, ldy[4] = { 0 };
    int32_t cum_wg = 0;
    for (int i = 0; i < 4; i++) {
        const mm_task *t = &tasks[i < n_tasks ? i : 0];
        if (i < n_tasks && (!t->m->qs || (type != GT_BF16 && !t->m->d))) return -1;
        wqs[i] = t->m->qs;
        wd[i]  = t->m->d;
        y[i]   = t->y;
        out_rows[i] = i < n_tasks ? t->m->out : 0;
        ldy[i] = t->ld;
        if (i < n_tasks) cum_wg += (t->m->out + rtile - 1) / rtile;
        wg_end[i] = cum_wg;
    }
    if (cum_wg <= 0) return 0;
    int32_t nb = tasks[0].m->in / QK;
    int32_t ld = ld_ha, nt = n_tok;

    for (uint32_t i = 0; i < 4; i++) {
        g_ze.KernelSetArgumentValue(krn, i * 3 + 0, sizeof(void *), &wqs[i]);
        g_ze.KernelSetArgumentValue(krn, i * 3 + 1, sizeof(void *), &wd[i]);
        g_ze.KernelSetArgumentValue(krn, i * 3 + 2, sizeof(void *), &y[i]);
    }
    g_ze.KernelSetArgumentValue(krn, 12, sizeof(void *), &ha);
    g_ze.KernelSetArgumentValue(krn, 13, sizeof(int32_t) * 4, wg_end);
    g_ze.KernelSetArgumentValue(krn, 14, sizeof(int32_t) * 4, out_rows);
    g_ze.KernelSetArgumentValue(krn, 15, sizeof(int32_t) * 4, ldy);
    g_ze.KernelSetArgumentValue(krn, 16, sizeof(nb), &nb);
    g_ze.KernelSetArgumentValue(krn, 17, sizeof(ld), &ld);
    g_ze.KernelSetArgumentValue(krn, 18, sizeof(nt), &nt);

    ze_group_count_t gc = (type == GT_PTQ1_0)
        ? (ze_group_count_t){ .groupCountX = (uint32_t)((n_tok + 63) / 64), .groupCountY = (uint32_t)cum_wg, .groupCountZ = 1 }
        : (ze_group_count_t){ .groupCountX = (uint32_t)cum_wg, .groupCountY = (uint32_t)((n_tok + ttile - 1) / ttile), .groupCountZ = 1 };
    if (g_ze.CommandListAppendLaunchKernel(g->cl, krn, &gc, NULL, 0, NULL) != ZE_RESULT_SUCCESS)
        return -1;
    return do_barrier ? lfm_gpu_barrier(g) : 0;
}

static int gpu_mm_q_f16_async_ex(lfm_gpu *g, const mm_task *tasks, int n_tasks,
                                 const void *ha, int ld_ha, int n_tok, int do_barrier) {
    if (!g || n_tasks < 1 || n_tasks > 4 || n_tok < 1) return -1;
    int all_same = 1;
    for (int i = 1; i < n_tasks; i++) {
        if (tasks[i].m->type != tasks[0].m->type) { all_same = 0; break; }
    }
    if (all_same) return gpu_mm_q_f16_batch(g, tasks, n_tasks, ha, ld_ha, n_tok, do_barrier);
    for (int i = 0; i < n_tasks; i++) {
        if (gpu_mm_q_f16_batch(g, &tasks[i], 1, ha, ld_ha, n_tok, do_barrier) != 0) return -1;
    }
    return 0;
}

int lfm_gpu_mm_q_f16_async(lfm_gpu *g, const mm_task *tasks, int n_tasks,
                           const void *ha, int ld_ha, int n_tok) {
    return gpu_mm_q_f16_async_ex(g, tasks, n_tasks, ha, ld_ha, n_tok, 1);
}

int lfm_gpu_mm_q_f16_nobarrier_async(lfm_gpu *g, const mm_task *tasks, int n_tasks,
                                     const void *ha, int ld_ha, int n_tok) {
    return gpu_mm_q_f16_async_ex(g, tasks, n_tasks, ha, ld_ha, n_tok, 0);
}

int lfm_gpu_mm_q_f16(lfm_gpu *g, const mm_task *tasks, int n_tasks,
                     const void *ha, int ld_ha, int n_tok) {
    if (lfm_gpu_mm_q_f16_async(g, tasks, n_tasks, ha, ld_ha, n_tok) != 0) return -1;
    return lfm_gpu_sync(g);
}

int lfm_gpu_gu_2d_enabled(const lfm_gpu *g) { return g && g->gu_2d != 0; }
void lfm_gpu_set_gu_2d(lfm_gpu *g, int mode) { if (g) g->gu_2d = mode; }

/* 2D kernel tile: 16 subgroups = GU2D_MSG token x (16/GU2D_MSG) column subgroups of 8 cols. */
/* Keep in sync with GU2D_MSG/GU2D_TT in gpu.cl. */
#define GU2D_MSG 2
#define GU2D_TT  4
#define GU2D_COL_TILE (8 * 16 / GU2D_MSG)
#define GU2D_TOKW (8 * GU2D_MSG * GU2D_TT)
int lfm_gpu_mm_q4_f16_gate_up_act_async(lfm_gpu *g, const qmat *gate, const qmat *up,
                                        const void *ha, int ld_ha,
                                        void *dst_f16, int ld_dst, int n_tok, int act_type) {
    if (!g || !gate || !up || !ha || !dst_f16 || n_tok < 1) return -1;
    if (gate->type != up->type || (gate->type != GT_Q4_0 && gate->type != GT_Q8_0)) return -1;
    if (!gate->qs || !gate->d || !up->qs || !up->d) return -1;
    if (gate->in != up->in || gate->out != up->out) return -1;
    const int is_q8 = gate->type == GT_Q8_0;
    ze_kernel_handle_t krn = NULL;
    uint32_t col_tile = 128, tok_tile = 64;
    /* Q8_0 has no 1D fused kernel, so the 2D one is always used (vs. 2 GEMMs + silu_mul);
     * Q4_0 keeps the faster 1D kernel unless LFMX_GPU_GU_2D=2 forces 2D (A/B experiments). */
    if (g->gu_2d && n_tok >= g->gu_2d_min && (is_q8 || g->gu_2d >= 2)) {
        krn = is_q8 ? g->krn_q8_f16_gu_2d : g->krn_q4_f16_gu_2d;
        col_tile = GU2D_COL_TILE;
        tok_tile = GU2D_TOKW;
    }
    if (!krn) {
        if (is_q8) return -1;
        krn = g->krn_q4_f16_gate_up_act_64;
        col_tile = 128; tok_tile = 64;
    }
    if (!krn) return -1;
    int32_t ldd = ld_dst, lda = ld_ha, nt = n_tok, nb = gate->in / QK, ff = gate->out, at = act_type;
    g_ze.KernelSetArgumentValue(krn, 0, sizeof(void *), &gate->qs);
    g_ze.KernelSetArgumentValue(krn, 1, sizeof(void *), &gate->d);
    g_ze.KernelSetArgumentValue(krn, 2, sizeof(void *), &up->qs);
    g_ze.KernelSetArgumentValue(krn, 3, sizeof(void *), &up->d);
    g_ze.KernelSetArgumentValue(krn, 4, sizeof(void *), &ha);
    g_ze.KernelSetArgumentValue(krn, 5, sizeof(void *), &dst_f16);
    g_ze.KernelSetArgumentValue(krn, 6, sizeof(ldd), &ldd);
    g_ze.KernelSetArgumentValue(krn, 7, sizeof(lda), &lda);
    g_ze.KernelSetArgumentValue(krn, 8, sizeof(nt), &nt);
    g_ze.KernelSetArgumentValue(krn, 9, sizeof(nb), &nb);
    g_ze.KernelSetArgumentValue(krn, 10, sizeof(ff), &ff);
    g_ze.KernelSetArgumentValue(krn, 11, sizeof(at), &at);
    ze_group_count_t gc = {
        .groupCountX = (uint32_t)((n_tok + tok_tile - 1) / tok_tile),
        .groupCountY = (uint32_t)((ff + col_tile - 1) / col_tile),
        .groupCountZ = 1
    };
    if (g_ze.CommandListAppendLaunchKernel(g->cl, krn, &gc, NULL, 0, NULL) != ZE_RESULT_SUCCESS)
        return -1;
    return lfm_gpu_barrier(g);
}

static int gpu_mm_q_f32_batch(lfm_gpu *g, const mm_task *tasks, int n_tasks,
                              const float *fa, int ld_fa, int n_tok) {
    if (!g || n_tasks < 1 || n_tasks > 4 || n_tok < 1) return -1;
    int type = tasks[0].m->type;
    ze_kernel_handle_t krn = NULL;
    if (type == GT_Q4_0)      krn = g->krn_q4_f32_64;
    else if (type == GT_Q4_1 || type == GT_Q4_K) krn = g->krn_q4_1_f32_64;
    else if (type == GT_Q5_K) krn = g->krn_q5_k_f32_64;
    else if (type == GT_Q8_0) krn = g->krn_q8_f32_64;
    else if (type == GT_PTQ1_0) krn = g->krn_ptq1_0_f32_64;
    if (!krn) return -1;

    const int rtile = 256;
    const void *wqs[4] = { NULL, NULL, NULL, NULL };
    const void *wd[4]  = { NULL, NULL, NULL, NULL };
    void *y[4]         = { NULL, NULL, NULL, NULL };
    int32_t wg_end[4] = { 0 }, out_rows[4] = { 0 }, ldy[4] = { 0 };
    int32_t cum_wg = 0;
    for (int i = 0; i < 4; i++) {
        const mm_task *t = &tasks[i < n_tasks ? i : 0];
        if (i < n_tasks && (!t->m->qs || (type != GT_BF16 && !t->m->d))) return -1;
        wqs[i] = t->m->qs;
        wd[i]  = t->m->d;
        y[i]   = t->y;
        out_rows[i] = i < n_tasks ? t->m->out : 0;
        ldy[i] = t->ld;
        if (i < n_tasks) cum_wg += (t->m->out + rtile - 1) / rtile;
        wg_end[i] = cum_wg;
    }
    if (cum_wg <= 0) return 0;
    int32_t nb = tasks[0].m->in / QK;
    int32_t ld = ld_fa, nt = n_tok;

    for (uint32_t i = 0; i < 4; i++) {
        g_ze.KernelSetArgumentValue(krn, i * 3 + 0, sizeof(void *), &wqs[i]);
        g_ze.KernelSetArgumentValue(krn, i * 3 + 1, sizeof(void *), &wd[i]);
        g_ze.KernelSetArgumentValue(krn, i * 3 + 2, sizeof(void *), &y[i]);
    }
    g_ze.KernelSetArgumentValue(krn, 12, sizeof(void *), &fa);
    g_ze.KernelSetArgumentValue(krn, 13, sizeof(int32_t) * 4, wg_end);
    g_ze.KernelSetArgumentValue(krn, 14, sizeof(int32_t) * 4, out_rows);
    g_ze.KernelSetArgumentValue(krn, 15, sizeof(int32_t) * 4, ldy);
    g_ze.KernelSetArgumentValue(krn, 16, sizeof(nb), &nb);
    g_ze.KernelSetArgumentValue(krn, 17, sizeof(ld), &ld);
    g_ze.KernelSetArgumentValue(krn, 18, sizeof(nt), &nt);

    ze_group_count_t gc = {
        .groupCountX = (uint32_t)cum_wg,
        .groupCountY = (uint32_t)((n_tok + 63) / 64),
        .groupCountZ = 1
    };
    if (g_ze.CommandListAppendLaunchKernel(g->cl, krn, &gc, NULL, 0, NULL) != ZE_RESULT_SUCCESS)
        return -1;
    return lfm_gpu_barrier(g);
}

int lfm_gpu_mm_q_f32_async(lfm_gpu *g, const mm_task *tasks, int n_tasks,
                           const float *fa, int ld_fa, int n_tok) {
    if (!g || n_tasks < 1 || n_tasks > 4 || n_tok < 1) return -1;
    int all_same = 1;
    for (int i = 1; i < n_tasks; i++) {
        if (tasks[i].m->type != tasks[0].m->type) { all_same = 0; break; }
    }
    if (all_same) return gpu_mm_q_f32_batch(g, tasks, n_tasks, fa, ld_fa, n_tok);
    for (int i = 0; i < n_tasks; i++) {
        if (gpu_mm_q_f32_batch(g, &tasks[i], 1, fa, ld_fa, n_tok) != 0) return -1;
    }
    return 0;
}

int lfm_gpu_mm_q_f32(lfm_gpu *g, const mm_task *tasks, int n_tasks,
                     const float *fa, int ld_fa, int n_tok) {
    if (lfm_gpu_mm_q_f32_async(g, tasks, n_tasks, fa, ld_fa, n_tok) != 0) return -1;
    return lfm_gpu_sync(g);
}

int lfm_gpu_mm_q4_f32_gate_up_act_async(lfm_gpu *g, const qmat *gate, const qmat *up,
                                        const float *fa, int ld_fa,
                                        float *dst_f32, int ld_dst, int n_tok, int act_type) {
    if (!g || !g->krn_q4_f32_gate_up_act_64 || !gate || !up || !fa || !dst_f32 || n_tok < 1) return -1;
    if (gate->type != GT_Q4_0 || up->type != GT_Q4_0 || !gate->qs || !gate->d || !up->qs || !up->d) return -1;
    if (gate->in != up->in || gate->out != up->out) return -1;
    int32_t ldd = ld_dst, lda = ld_fa, nt = n_tok, nb = gate->in / QK, ff = gate->out, at = act_type;
    ze_kernel_handle_t krn = g->krn_q4_f32_gate_up_act_64;
    g_ze.KernelSetArgumentValue(krn, 0, sizeof(void *), &gate->qs);
    g_ze.KernelSetArgumentValue(krn, 1, sizeof(void *), &gate->d);
    g_ze.KernelSetArgumentValue(krn, 2, sizeof(void *), &up->qs);
    g_ze.KernelSetArgumentValue(krn, 3, sizeof(void *), &up->d);
    g_ze.KernelSetArgumentValue(krn, 4, sizeof(void *), &fa);
    g_ze.KernelSetArgumentValue(krn, 5, sizeof(void *), &dst_f32);
    g_ze.KernelSetArgumentValue(krn, 6, sizeof(ldd), &ldd);
    g_ze.KernelSetArgumentValue(krn, 7, sizeof(lda), &lda);
    g_ze.KernelSetArgumentValue(krn, 8, sizeof(nt), &nt);
    g_ze.KernelSetArgumentValue(krn, 9, sizeof(nb), &nb);
    g_ze.KernelSetArgumentValue(krn, 10, sizeof(ff), &ff);
    g_ze.KernelSetArgumentValue(krn, 11, sizeof(at), &at);
    ze_group_count_t gc = {
        .groupCountX = (uint32_t)((n_tok + 63) / 64),
        .groupCountY = (uint32_t)((ff + 127) / 128),
        .groupCountZ = 1
    };
    if (g_ze.CommandListAppendLaunchKernel(g->cl, krn, &gc, NULL, 0, NULL) != ZE_RESULT_SUCCESS)
        return -1;
    return lfm_gpu_barrier(g);
}

int lfm_gpu_rmsnorm_f32(lfm_gpu *g, const float *x, int ldx, const float *w,
                        float *dst, int ld_dst, int n_tok, int E, float eps) {
    if (!g || !g->krn_rmsnorm_f32 || n_tok < 1) return -1;
    int32_t nt = n_tok, e_dim = E, ld_x = ldx, ld_d = ld_dst;
    ze_kernel_handle_t krn = g->krn_rmsnorm_f32;
    g_ze.KernelSetArgumentValue(krn, 0, sizeof(void *), &x);
    g_ze.KernelSetArgumentValue(krn, 1, sizeof(ld_x), &ld_x);
    g_ze.KernelSetArgumentValue(krn, 2, sizeof(void *), &w);
    g_ze.KernelSetArgumentValue(krn, 3, sizeof(void *), &dst);
    g_ze.KernelSetArgumentValue(krn, 4, sizeof(ld_d), &ld_d);
    g_ze.KernelSetArgumentValue(krn, 5, sizeof(nt), &nt);
    g_ze.KernelSetArgumentValue(krn, 6, sizeof(e_dim), &e_dim);
    g_ze.KernelSetArgumentValue(krn, 7, sizeof(eps), &eps);
    ze_group_count_t gc = { (uint32_t)n_tok, 1, 1 };
    if (g_ze.CommandListAppendLaunchKernel(g->cl, krn, &gc, NULL, 0, NULL) != ZE_RESULT_SUCCESS)
        return -1;
    return lfm_gpu_barrier(g);
}

int lfm_gpu_fused_add_rmsnorm_scale_f32(lfm_gpu *g, float *x, int ldx,
                                        const float *res, int ld_res,
                                        const float *post_w, const float *next_w,
                                        float *dst, int ld_dst, int n_tok, int E, float eps, float out_scale) {
    if (!g || !g->krn_fused_add_rmsnorm_f32 || n_tok < 1) return -1;
    int32_t nt = n_tok, e_dim = E, ld_x = ldx, ld_r = ld_res, ld_d = ld_dst;
    ze_kernel_handle_t krn = g->krn_fused_add_rmsnorm_f32;
    g_ze.KernelSetArgumentValue(krn, 0, sizeof(void *), &x);
    g_ze.KernelSetArgumentValue(krn, 1, sizeof(ld_x), &ld_x);
    g_ze.KernelSetArgumentValue(krn, 2, sizeof(void *), &res);
    g_ze.KernelSetArgumentValue(krn, 3, sizeof(ld_r), &ld_r);
    g_ze.KernelSetArgumentValue(krn, 4, sizeof(void *), &post_w);
    g_ze.KernelSetArgumentValue(krn, 5, sizeof(void *), &next_w);
    g_ze.KernelSetArgumentValue(krn, 6, sizeof(void *), &dst);
    g_ze.KernelSetArgumentValue(krn, 7, sizeof(ld_d), &ld_d);
    g_ze.KernelSetArgumentValue(krn, 8, sizeof(nt), &nt);
    g_ze.KernelSetArgumentValue(krn, 9, sizeof(e_dim), &e_dim);
    g_ze.KernelSetArgumentValue(krn, 10, sizeof(eps), &eps);
    g_ze.KernelSetArgumentValue(krn, 11, sizeof(out_scale), &out_scale);
    ze_group_count_t gc = { (uint32_t)n_tok, 1, 1 };
    if (g_ze.CommandListAppendLaunchKernel(g->cl, krn, &gc, NULL, 0, NULL) != ZE_RESULT_SUCCESS)
        return -1;
    return lfm_gpu_barrier(g);
}

int lfm_gpu_fused_add_rmsnorm_f32(lfm_gpu *g, float *x, int ldx,
                                  const float *res, int ld_res,
                                  const float *post_w, const float *next_w,
                                  float *dst, int ld_dst, int n_tok, int E, float eps) {
    return lfm_gpu_fused_add_rmsnorm_scale_f32(g, x, ldx, res, ld_res, post_w, next_w, dst, ld_dst, n_tok, E, eps, 1.0f);
}

int lfm_gpu_act_mul_f32(lfm_gpu *g, const float *gate, int ld_gate, const float *up, int ld_up,
                        float *dst, int ld_dst, int n_tok, int FF, int act_type) {
    if (!g || !g->krn_silu_mul_f32 || n_tok < 1) return -1;
    int32_t ldg = ld_gate, ldu = ld_up, ldd = ld_dst, nt = n_tok, ff = FF, at = act_type;
    ze_kernel_handle_t krn = g->krn_silu_mul_f32;
    g_ze.KernelSetArgumentValue(krn, 0, sizeof(void *), &gate);
    g_ze.KernelSetArgumentValue(krn, 1, sizeof(ldg), &ldg);
    g_ze.KernelSetArgumentValue(krn, 2, sizeof(void *), &up);
    g_ze.KernelSetArgumentValue(krn, 3, sizeof(ldu), &ldu);
    g_ze.KernelSetArgumentValue(krn, 4, sizeof(void *), &dst);
    g_ze.KernelSetArgumentValue(krn, 5, sizeof(ldd), &ldd);
    g_ze.KernelSetArgumentValue(krn, 6, sizeof(nt), &nt);
    g_ze.KernelSetArgumentValue(krn, 7, sizeof(ff), &ff);
    g_ze.KernelSetArgumentValue(krn, 8, sizeof(at), &at);
    ze_group_count_t gc = { (uint32_t)n_tok, 1, 1 };
    if (g_ze.CommandListAppendLaunchKernel(g->cl, krn, &gc, NULL, 0, NULL) != ZE_RESULT_SUCCESS)
        return -1;
    return lfm_gpu_barrier(g);
}

int lfm_gpu_gdn_prep_alpha_beta_f32(lfm_gpu *g, const float *fa, int ld_fa,
                                    const float *alpha_w, const float *beta_w,
                                    const float *ssm_dt, const float *ssm_a,
                                    float *decay_out, float *beta_out,
                                    int n_tok, int E, int H_v) {
    if (!g || !g->krn_gdn_prep_f32 || n_tok < 1) return -1;
    int32_t ldf = ld_fa, nt = n_tok, e_dim = E, hv = H_v;
    ze_kernel_handle_t krn = g->krn_gdn_prep_f32;
    g_ze.KernelSetArgumentValue(krn, 0, sizeof(void *), &fa);
    g_ze.KernelSetArgumentValue(krn, 1, sizeof(ldf), &ldf);
    g_ze.KernelSetArgumentValue(krn, 2, sizeof(void *), &alpha_w);
    g_ze.KernelSetArgumentValue(krn, 3, sizeof(void *), &beta_w);
    g_ze.KernelSetArgumentValue(krn, 4, sizeof(void *), &ssm_dt);
    g_ze.KernelSetArgumentValue(krn, 5, sizeof(void *), &ssm_a);
    g_ze.KernelSetArgumentValue(krn, 6, sizeof(void *), &decay_out);
    g_ze.KernelSetArgumentValue(krn, 7, sizeof(void *), &beta_out);
    g_ze.KernelSetArgumentValue(krn, 8, sizeof(nt), &nt);
    g_ze.KernelSetArgumentValue(krn, 9, sizeof(e_dim), &e_dim);
    g_ze.KernelSetArgumentValue(krn, 10, sizeof(hv), &hv);
    ze_group_count_t gc = { (uint32_t)H_v, (uint32_t)n_tok, 1 };
    if (g_ze.CommandListAppendLaunchKernel(g->cl, krn, &gc, NULL, 0, NULL) != ZE_RESULT_SUCCESS)
        return -1;
    return lfm_gpu_barrier(g);
}

int lfm_gpu_rmsnorm_f16(lfm_gpu *g, const float *x, int ldx, const float *w,
                        void *dst, int ld_dst, int n_tok, int E, float eps) {
    if (!g || !g->krn_rmsnorm_f16 || n_tok < 1) return -1;
    int32_t nt = n_tok, e_dim = E, ld_x = ldx, ld_d = ld_dst;
    g_ze.KernelSetArgumentValue(g->krn_rmsnorm_f16, 0, sizeof(void *), &x);
    g_ze.KernelSetArgumentValue(g->krn_rmsnorm_f16, 1, sizeof(ld_x), &ld_x);
    g_ze.KernelSetArgumentValue(g->krn_rmsnorm_f16, 2, sizeof(void *), &w);
    g_ze.KernelSetArgumentValue(g->krn_rmsnorm_f16, 3, sizeof(void *), &dst);
    g_ze.KernelSetArgumentValue(g->krn_rmsnorm_f16, 4, sizeof(ld_d), &ld_d);
    g_ze.KernelSetArgumentValue(g->krn_rmsnorm_f16, 5, sizeof(nt), &nt);
    g_ze.KernelSetArgumentValue(g->krn_rmsnorm_f16, 6, sizeof(e_dim), &e_dim);
    g_ze.KernelSetArgumentValue(g->krn_rmsnorm_f16, 7, sizeof(eps), &eps);
    ze_group_count_t gc = { (uint32_t)n_tok, 1, 1 };
    if (g_ze.CommandListAppendLaunchKernel(g->cl, g->krn_rmsnorm_f16, &gc, NULL, 0, NULL) != ZE_RESULT_SUCCESS)
        return -1;
    return lfm_gpu_barrier(g);
}

int lfm_gpu_fused_add_rmsnorm_scale_f16(lfm_gpu *g, float *x, int ldx,
                                        const float *res, int ld_res,
                                        const float *post_w, const float *next_w,
                                        void *dst, int ld_dst, int n_tok, int E, float eps, float out_scale) {
    if (!g || !g->krn_fused_add_rmsnorm_f16 || n_tok < 1) return -1;
    int32_t lx = ldx, lr = ld_res, ld = ld_dst, nt = n_tok, e_dim = E;
    g_ze.KernelSetArgumentValue(g->krn_fused_add_rmsnorm_f16, 0, sizeof(void *), &x);
    g_ze.KernelSetArgumentValue(g->krn_fused_add_rmsnorm_f16, 1, sizeof(lx), &lx);
    g_ze.KernelSetArgumentValue(g->krn_fused_add_rmsnorm_f16, 2, sizeof(void *), &res);
    g_ze.KernelSetArgumentValue(g->krn_fused_add_rmsnorm_f16, 3, sizeof(lr), &lr);
    g_ze.KernelSetArgumentValue(g->krn_fused_add_rmsnorm_f16, 4, sizeof(void *), &post_w);
    g_ze.KernelSetArgumentValue(g->krn_fused_add_rmsnorm_f16, 5, sizeof(void *), &next_w);
    g_ze.KernelSetArgumentValue(g->krn_fused_add_rmsnorm_f16, 6, sizeof(void *), &dst);
    g_ze.KernelSetArgumentValue(g->krn_fused_add_rmsnorm_f16, 7, sizeof(ld), &ld);
    g_ze.KernelSetArgumentValue(g->krn_fused_add_rmsnorm_f16, 8, sizeof(nt), &nt);
    g_ze.KernelSetArgumentValue(g->krn_fused_add_rmsnorm_f16, 9, sizeof(e_dim), &e_dim);
    g_ze.KernelSetArgumentValue(g->krn_fused_add_rmsnorm_f16, 10, sizeof(eps), &eps);
    g_ze.KernelSetArgumentValue(g->krn_fused_add_rmsnorm_f16, 11, sizeof(out_scale), &out_scale);
    ze_group_count_t gc = { (uint32_t)n_tok, 1, 1 };
    if (g_ze.CommandListAppendLaunchKernel(g->cl, g->krn_fused_add_rmsnorm_f16, &gc, NULL, 0, NULL) != ZE_RESULT_SUCCESS)
        return -1;
    return lfm_gpu_barrier(g);
}

int lfm_gpu_fused_add_rmsnorm_f16(lfm_gpu *g, float *x, int ldx,
                                  const float *res, int ld_res,
                                  const float *post_w, const float *next_w,
                                  void *dst, int ld_dst, int n_tok, int E, float eps) {
    return lfm_gpu_fused_add_rmsnorm_scale_f16(g, x, ldx, res, ld_res, post_w, next_w,
                                               dst, ld_dst, n_tok, E, eps, 1.0f);
}

int lfm_gpu_act_mul_f16(lfm_gpu *g, const float *gate, int ld_gate, const float *up, int ld_up,
                        void *dst, int ld_dst, int n_tok, int FF, int act_type) {
    if (!g || !g->krn_silu_mul_f16 || n_tok < 1) return -1;
    int32_t nt = n_tok, ff_dim = FF, ldg = ld_gate, ldu = ld_up, ldd = ld_dst, act = act_type;
    g_ze.KernelSetArgumentValue(g->krn_silu_mul_f16, 0, sizeof(void *), &gate);
    g_ze.KernelSetArgumentValue(g->krn_silu_mul_f16, 1, sizeof(ldg), &ldg);
    g_ze.KernelSetArgumentValue(g->krn_silu_mul_f16, 2, sizeof(void *), &up);
    g_ze.KernelSetArgumentValue(g->krn_silu_mul_f16, 3, sizeof(ldu), &ldu);
    g_ze.KernelSetArgumentValue(g->krn_silu_mul_f16, 4, sizeof(void *), &dst);
    g_ze.KernelSetArgumentValue(g->krn_silu_mul_f16, 5, sizeof(ldd), &ldd);
    g_ze.KernelSetArgumentValue(g->krn_silu_mul_f16, 6, sizeof(nt), &nt);
    g_ze.KernelSetArgumentValue(g->krn_silu_mul_f16, 7, sizeof(ff_dim), &ff_dim);
    g_ze.KernelSetArgumentValue(g->krn_silu_mul_f16, 8, sizeof(act), &act);
    ze_group_count_t gc = { (uint32_t)n_tok, 1, 1 };
    if (g_ze.CommandListAppendLaunchKernel(g->cl, g->krn_silu_mul_f16, &gc, NULL, 0, NULL) != ZE_RESULT_SUCCESS)
        return -1;
    return lfm_gpu_barrier(g);
}

int lfm_gpu_silu_mul_f16(lfm_gpu *g, const float *gate, int ld_gate, const float *up, int ld_up,
                         void *dst, int ld_dst, int n_tok, int FF) {
    return lfm_gpu_act_mul_f16(g, gate, ld_gate, up, ld_up, dst, ld_dst, n_tok, FF, 0);
}

int lfm_gpu_gemm_gate_up_act_f16_async(lfm_gpu *g, const void *ha, int ld_ha,
                                      const void *b_gate, const void *b_up,
                                      void *dst, int ld_dst, int n_tok, int K, int FF, int act_type) {
    if (!g || !g->krn_gemm_gate_up_silu_f16 || n_tok < 1) return -1;
    int32_t ld_a = ld_ha, ldd = ld_dst, nt = n_tok, k_dim = K, ff_dim = FF, act = act_type;
    g_ze.KernelSetArgumentValue(g->krn_gemm_gate_up_silu_f16, 0, sizeof(void *), &ha);
    g_ze.KernelSetArgumentValue(g->krn_gemm_gate_up_silu_f16, 1, sizeof(ld_a), &ld_a);
    g_ze.KernelSetArgumentValue(g->krn_gemm_gate_up_silu_f16, 2, sizeof(void *), &b_gate);
    g_ze.KernelSetArgumentValue(g->krn_gemm_gate_up_silu_f16, 3, sizeof(void *), &b_up);
    g_ze.KernelSetArgumentValue(g->krn_gemm_gate_up_silu_f16, 4, sizeof(void *), &dst);
    g_ze.KernelSetArgumentValue(g->krn_gemm_gate_up_silu_f16, 5, sizeof(ldd), &ldd);
    g_ze.KernelSetArgumentValue(g->krn_gemm_gate_up_silu_f16, 6, sizeof(nt), &nt);
    g_ze.KernelSetArgumentValue(g->krn_gemm_gate_up_silu_f16, 7, sizeof(k_dim), &k_dim);
    g_ze.KernelSetArgumentValue(g->krn_gemm_gate_up_silu_f16, 8, sizeof(ff_dim), &ff_dim);
    g_ze.KernelSetArgumentValue(g->krn_gemm_gate_up_silu_f16, 9, sizeof(act), &act);
    ze_group_count_t gc = {
        .groupCountX = (uint32_t)((n_tok + 63) / 64),
        .groupCountY = (uint32_t)((FF + 63) / 64),
        .groupCountZ = 1
    };
    if (g_ze.CommandListAppendLaunchKernel(g->cl, g->krn_gemm_gate_up_silu_f16, &gc, NULL, 0, NULL) != ZE_RESULT_SUCCESS)
        return -1;
    return lfm_gpu_barrier(g);
}

int lfm_gpu_gemm_gate_up_silu_f16_async(lfm_gpu *g, const void *ha, int ld_ha,
                                       const void *b_gate, const void *b_up,
                                       void *dst, int ld_dst, int n_tok, int K, int FF) {
    return lfm_gpu_gemm_gate_up_act_f16_async(g, ha, ld_ha, b_gate, b_up, dst, ld_dst, n_tok, K, FF, 0);
}

int lfm_gpu_quant_f16(lfm_gpu *g, const float *src, int ld_src,
                      void *dst, int ld_dst, int n_tok, int K) {
    if (!g || !g->krn_quant_f16 || n_tok < 1) return -1;
    int32_t nt = n_tok, k_dim = K, lds = ld_src, ldd = ld_dst;
    g_ze.KernelSetArgumentValue(g->krn_quant_f16, 0, sizeof(void *), &src);
    g_ze.KernelSetArgumentValue(g->krn_quant_f16, 1, sizeof(lds), &lds);
    g_ze.KernelSetArgumentValue(g->krn_quant_f16, 2, sizeof(void *), &dst);
    g_ze.KernelSetArgumentValue(g->krn_quant_f16, 3, sizeof(ldd), &ldd);
    g_ze.KernelSetArgumentValue(g->krn_quant_f16, 4, sizeof(nt), &nt);
    g_ze.KernelSetArgumentValue(g->krn_quant_f16, 5, sizeof(k_dim), &k_dim);
    ze_group_count_t gc = { (uint32_t)n_tok, 1, 1 };
    if (g_ze.CommandListAppendLaunchKernel(g->cl, g->krn_quant_f16, &gc, NULL, 0, NULL) != ZE_RESULT_SUCCESS)
        return -1;
    return lfm_gpu_barrier(g);
}

int lfm_gpu_split_q_gate(lfm_gpu *g, const float *src, int ld_src, float *dst, int ld_dst,
                         int n_tok, int H, int D) {
    if (!g || !g->krn_split_q_gate || n_tok < 1) return -1;
    int32_t lds = ld_src, ldd = ld_dst, nt = n_tok, h_dim = H, d_dim = D;
    g_ze.KernelSetArgumentValue(g->krn_split_q_gate, 0, sizeof(void *), &src);
    g_ze.KernelSetArgumentValue(g->krn_split_q_gate, 1, sizeof(lds), &lds);
    g_ze.KernelSetArgumentValue(g->krn_split_q_gate, 2, sizeof(void *), &dst);
    g_ze.KernelSetArgumentValue(g->krn_split_q_gate, 3, sizeof(ldd), &ldd);
    g_ze.KernelSetArgumentValue(g->krn_split_q_gate, 4, sizeof(nt), &nt);
    g_ze.KernelSetArgumentValue(g->krn_split_q_gate, 5, sizeof(h_dim), &h_dim);
    g_ze.KernelSetArgumentValue(g->krn_split_q_gate, 6, sizeof(d_dim), &d_dim);
    ze_group_count_t gc = { (uint32_t)(n_tok * H), 1, 1 };
    if (g_ze.CommandListAppendLaunchKernel(g->cl, g->krn_split_q_gate, &gc, NULL, 0, NULL) != ZE_RESULT_SUCCESS)
        return -1;
    return lfm_gpu_barrier(g);
}

static int launch_gdn_prep(lfm_gpu *g, ze_kernel_handle_t krn, const void *act, int32_t stride,
                           const float *alpha_w, const float *beta_w,
                           const float *ssm_dt, const float *ssm_a,
                           float *decay_out, float *beta_out,
                           int n_tok, int E, int H_v, uint32_t grid_x, uint32_t grid_y) {
    int32_t nt = n_tok, e_dim = E, hv = H_v;
    g_ze.KernelSetArgumentValue(krn, 0, sizeof(void *), &act);
    g_ze.KernelSetArgumentValue(krn, 1, sizeof(stride), &stride);
    g_ze.KernelSetArgumentValue(krn, 2, sizeof(void *), &alpha_w);
    g_ze.KernelSetArgumentValue(krn, 3, sizeof(void *), &beta_w);
    g_ze.KernelSetArgumentValue(krn, 4, sizeof(void *), &ssm_dt);
    g_ze.KernelSetArgumentValue(krn, 5, sizeof(void *), &ssm_a);
    g_ze.KernelSetArgumentValue(krn, 6, sizeof(void *), &decay_out);
    g_ze.KernelSetArgumentValue(krn, 7, sizeof(void *), &beta_out);
    g_ze.KernelSetArgumentValue(krn, 8, sizeof(nt), &nt);
    g_ze.KernelSetArgumentValue(krn, 9, sizeof(e_dim), &e_dim);
    g_ze.KernelSetArgumentValue(krn, 10, sizeof(hv), &hv);
    ze_group_count_t gc = { grid_x, grid_y, 1 };
    if (g_ze.CommandListAppendLaunchKernel(g->cl, krn, &gc, NULL, 0, NULL) != ZE_RESULT_SUCCESS)
        return -1;
    return lfm_gpu_barrier(g);
}

int lfm_gpu_gdn_prep_alpha_beta(lfm_gpu *g, const void *ha, int ld_ha,
                                const float *alpha_w, const float *beta_w,
                                const float *ssm_dt, const float *ssm_a,
                                float *decay_out, float *beta_out,
                                int n_tok, int E, int H_v) {
    if (!g || !g->krn_gdn_prep || n_tok < 1) return -1;
    return launch_gdn_prep(g, g->krn_gdn_prep, ha, (int32_t)ld_ha, alpha_w, beta_w,
                           ssm_dt, ssm_a, decay_out, beta_out, n_tok, E, H_v,
                           (uint32_t)H_v, (uint32_t)n_tok);
}

int lfm_gpu_gdn_prep_alpha_beta_q8(lfm_gpu *g, const block_q8 *qa, int qstride,
                                   const float *alpha_w, const float *beta_w,
                                   const float *ssm_dt, const float *ssm_a,
                                   float *decay_out, float *beta_out,
                                   int n_tok, int E, int H_v) {
    if (!g || !g->krn_gdn_prep_q8 || n_tok < 1) return -1;
    int32_t qsb = qstride * (int32_t)sizeof(block_q8);
    return launch_gdn_prep(g, g->krn_gdn_prep_q8, qa, qsb, alpha_w, beta_w,
                           ssm_dt, ssm_a, decay_out, beta_out, n_tok, E, H_v,
                           (uint32_t)((n_tok + 7) / 8), (uint32_t)((H_v + 15) / 16));
}

int lfm_gpu_gdn_prep_beta_alpha_proj(lfm_gpu *g, const float *ba,
                                     const float *ssm_dt, const float *ssm_a,
                                     float *decay_out, float *beta_out,
                                     int n_tok, int H_v) {
    if (!g || !g->krn_gdn_prep_beta_alpha_proj || n_tok < 1 || H_v < 1) return -1;
    int32_t nt = n_tok, hv = H_v;
    ze_kernel_handle_t krn = g->krn_gdn_prep_beta_alpha_proj;
    g_ze.KernelSetArgumentValue(krn, 0, sizeof(void *), &ba);
    g_ze.KernelSetArgumentValue(krn, 1, sizeof(void *), &ssm_dt);
    g_ze.KernelSetArgumentValue(krn, 2, sizeof(void *), &ssm_a);
    g_ze.KernelSetArgumentValue(krn, 3, sizeof(void *), &decay_out);
    g_ze.KernelSetArgumentValue(krn, 4, sizeof(void *), &beta_out);
    g_ze.KernelSetArgumentValue(krn, 5, sizeof(nt), &nt);
    g_ze.KernelSetArgumentValue(krn, 6, sizeof(hv), &hv);
    ze_group_count_t gc = { (uint32_t)((n_tok * H_v + 63) / 64), 1, 1 };
    if (g_ze.CommandListAppendLaunchKernel(g->cl, krn, &gc, NULL, 0, NULL) != ZE_RESULT_SUCCESS)
        return -1;
    return lfm_gpu_barrier(g);
}

int lfm_gpu_gdn_conv_silu(lfm_gpu *g, float *qkv, int ld_qkv,
                          float *conv_state, const float *conv_wt,
                          int n_tok, int C, int K) {
    if (!g || !g->krn_gdn_conv || n_tok < 1) return -1;
    int32_t ld = ld_qkv, nt = n_tok, c_dim = C, k_dim = K;
    g_ze.KernelSetArgumentValue(g->krn_gdn_conv, 0, sizeof(void *), &qkv);
    g_ze.KernelSetArgumentValue(g->krn_gdn_conv, 1, sizeof(ld), &ld);
    g_ze.KernelSetArgumentValue(g->krn_gdn_conv, 2, sizeof(void *), &conv_state);
    g_ze.KernelSetArgumentValue(g->krn_gdn_conv, 3, sizeof(void *), &conv_wt);
    g_ze.KernelSetArgumentValue(g->krn_gdn_conv, 4, sizeof(nt), &nt);
    g_ze.KernelSetArgumentValue(g->krn_gdn_conv, 5, sizeof(c_dim), &c_dim);
    g_ze.KernelSetArgumentValue(g->krn_gdn_conv, 6, sizeof(k_dim), &k_dim);
    ze_group_count_t gc = { (uint32_t)((C + 63) / 64), 1, 1 };
    if (g_ze.CommandListAppendLaunchKernel(g->cl, g->krn_gdn_conv, &gc, NULL, 0, NULL) != ZE_RESULT_SUCCESS)
        return -1;
    return lfm_gpu_barrier(g);
}

int lfm_gpu_gdn_l2_norm_qk(lfm_gpu *g, float *qkv, int ld_qkv,
                           int n_tok, int H_k, int S, float eps, float q_scale) {
    if (!g || !g->krn_gdn_l2 || n_tok < 1) return -1;
    int32_t ld = ld_qkv, nt = n_tok, hk = H_k, s_dim = S;
    g_ze.KernelSetArgumentValue(g->krn_gdn_l2, 0, sizeof(void *), &qkv);
    g_ze.KernelSetArgumentValue(g->krn_gdn_l2, 1, sizeof(ld), &ld);
    g_ze.KernelSetArgumentValue(g->krn_gdn_l2, 2, sizeof(nt), &nt);
    g_ze.KernelSetArgumentValue(g->krn_gdn_l2, 3, sizeof(hk), &hk);
    g_ze.KernelSetArgumentValue(g->krn_gdn_l2, 4, sizeof(s_dim), &s_dim);
    g_ze.KernelSetArgumentValue(g->krn_gdn_l2, 5, sizeof(eps), &eps);
    g_ze.KernelSetArgumentValue(g->krn_gdn_l2, 6, sizeof(q_scale), &q_scale);
    ze_group_count_t gc = { (uint32_t)((n_tok * 2 * H_k + 7) / 8), 1, 1 };
    if (g_ze.CommandListAppendLaunchKernel(g->cl, g->krn_gdn_l2, &gc, NULL, 0, NULL) != ZE_RESULT_SUCCESS)
        return -1;
    return lfm_gpu_barrier(g);
}

int lfm_gpu_gdn_recurrence(lfm_gpu *g, const float *q_in, int ld_q,
                           const float *k_in, int ld_k,
                           const float *v_in, int ld_v,
                           const float *decay, const float *beta,
                           float *state, float *out, int ld_out,
                           int n_tok, int H_k, int H_v, int S) {
    if (!g || !g->krn_gdn_rec || n_tok < 1) return -1;
    int32_t ldq = ld_q, ldk = ld_k, ldv = ld_v, ldo = ld_out;
    int32_t nt = n_tok, hk = H_k, hv = H_v, s_dim = S;
    g_ze.KernelSetArgumentValue(g->krn_gdn_rec, 0, sizeof(void *), &q_in);
    g_ze.KernelSetArgumentValue(g->krn_gdn_rec, 1, sizeof(ldq), &ldq);
    g_ze.KernelSetArgumentValue(g->krn_gdn_rec, 2, sizeof(void *), &k_in);
    g_ze.KernelSetArgumentValue(g->krn_gdn_rec, 3, sizeof(ldk), &ldk);
    g_ze.KernelSetArgumentValue(g->krn_gdn_rec, 4, sizeof(void *), &v_in);
    g_ze.KernelSetArgumentValue(g->krn_gdn_rec, 5, sizeof(ldv), &ldv);
    g_ze.KernelSetArgumentValue(g->krn_gdn_rec, 6, sizeof(void *), &decay);
    g_ze.KernelSetArgumentValue(g->krn_gdn_rec, 7, sizeof(void *), &beta);
    g_ze.KernelSetArgumentValue(g->krn_gdn_rec, 8, sizeof(void *), &state);
    g_ze.KernelSetArgumentValue(g->krn_gdn_rec, 9, sizeof(void *), &out);
    g_ze.KernelSetArgumentValue(g->krn_gdn_rec, 10, sizeof(ldo), &ldo);
    g_ze.KernelSetArgumentValue(g->krn_gdn_rec, 11, sizeof(nt), &nt);
    g_ze.KernelSetArgumentValue(g->krn_gdn_rec, 12, sizeof(hk), &hk);
    g_ze.KernelSetArgumentValue(g->krn_gdn_rec, 13, sizeof(hv), &hv);
    g_ze.KernelSetArgumentValue(g->krn_gdn_rec, 14, sizeof(s_dim), &s_dim);
    uint32_t rb = (S == 128) ? (uint32_t)((S + 15) / 16) : (uint32_t)((S + 7) / 8);
    ze_group_count_t gc = { (uint32_t)H_v * rb, 1, 1 };
    if (g_ze.CommandListAppendLaunchKernel(g->cl, g->krn_gdn_rec, &gc, NULL, 0, NULL) != ZE_RESULT_SUCCESS)
        return -1;
    return lfm_gpu_barrier(g);
}

int lfm_gpu_gdn_norm_gate_ex(lfm_gpu *g, const float *o, int ld_o,
                             const float *z, int ld_z, const float *nw,
                             void *ha, int ld_ha, float *out_f32, int ld_f32,
                             block_q8 *qa_out, int qstride,
                             int n_tok, int H_v, int S, float eps, int use_sigmoid) {
    if (!g || !g->krn_gdn_norm || n_tok < 1) return -1;
    int32_t ldo = ld_o, ldz = ld_z, ldh = ld_ha, ldf = ld_f32;
    int32_t qsb = qstride * (int32_t)sizeof(block_q8);
    int32_t nt = n_tok, hv = H_v, s_dim = S, us = use_sigmoid ? 1 : 0;
    g_ze.KernelSetArgumentValue(g->krn_gdn_norm, 0, sizeof(void *), &o);
    g_ze.KernelSetArgumentValue(g->krn_gdn_norm, 1, sizeof(ldo), &ldo);
    g_ze.KernelSetArgumentValue(g->krn_gdn_norm, 2, sizeof(void *), &z);
    g_ze.KernelSetArgumentValue(g->krn_gdn_norm, 3, sizeof(ldz), &ldz);
    g_ze.KernelSetArgumentValue(g->krn_gdn_norm, 4, sizeof(void *), &nw);
    g_ze.KernelSetArgumentValue(g->krn_gdn_norm, 5, sizeof(void *), &ha);
    g_ze.KernelSetArgumentValue(g->krn_gdn_norm, 6, sizeof(ldh), &ldh);
    g_ze.KernelSetArgumentValue(g->krn_gdn_norm, 7, sizeof(void *), &out_f32);
    g_ze.KernelSetArgumentValue(g->krn_gdn_norm, 8, sizeof(ldf), &ldf);
    g_ze.KernelSetArgumentValue(g->krn_gdn_norm, 9, sizeof(void *), &qa_out);
    g_ze.KernelSetArgumentValue(g->krn_gdn_norm, 10, sizeof(qsb), &qsb);
    g_ze.KernelSetArgumentValue(g->krn_gdn_norm, 11, sizeof(nt), &nt);
    g_ze.KernelSetArgumentValue(g->krn_gdn_norm, 12, sizeof(hv), &hv);
    g_ze.KernelSetArgumentValue(g->krn_gdn_norm, 13, sizeof(s_dim), &s_dim);
    g_ze.KernelSetArgumentValue(g->krn_gdn_norm, 14, sizeof(eps), &eps);
    g_ze.KernelSetArgumentValue(g->krn_gdn_norm, 15, sizeof(us), &us);
    ze_group_count_t gc = { (uint32_t)((n_tok * H_v + 7) / 8), 1, 1 };
    if (g_ze.CommandListAppendLaunchKernel(g->cl, g->krn_gdn_norm, &gc, NULL, 0, NULL) != ZE_RESULT_SUCCESS)
        return -1;
    return lfm_gpu_barrier(g);
}

int lfm_gpu_gdn_norm_gate(lfm_gpu *g, const float *o, int ld_o,
                          const float *z, int ld_z, const float *nw,
                          void *ha, int ld_ha, float *out_f32, int ld_f32,
                          block_q8 *qa_out, int qstride,
                          int n_tok, int H_v, int S, float eps) {
    return lfm_gpu_gdn_norm_gate_ex(g, o, ld_o, z, ld_z, nw, ha, ld_ha,
                                    out_f32, ld_f32, qa_out, qstride,
                                    n_tok, H_v, S, eps, 0);
}

int lfm_gpu_copy_f32(lfm_gpu *g, float *dst, const float *src, size_t count) {
    if (!g || !g->krn_ink_copy) return -1;
    if (count == 0) return 0;
    uint32_t cnt = (uint32_t)count;
    g_ze.KernelSetArgumentValue(g->krn_ink_copy, 0, sizeof(void *), &dst);
    g_ze.KernelSetArgumentValue(g->krn_ink_copy, 1, sizeof(void *), &src);
    g_ze.KernelSetArgumentValue(g->krn_ink_copy, 2, sizeof(cnt), &cnt);
    ze_group_count_t gc = { (cnt + 63u) / 64u, 1, 1 };
    if (g_ze.CommandListAppendLaunchKernel(g->cl, g->krn_ink_copy, &gc, NULL, 0, NULL) != ZE_RESULT_SUCCESS)
        return -1;
    return lfm_gpu_barrier(g);
}

int lfm_gpu_add_f32(lfm_gpu *g, float *dst, const float *a, const float *b, size_t count) {
    if (!g || !g->krn_ink_add) return -1;
    if (count == 0) return 0;
    uint32_t cnt = (uint32_t)count;
    g_ze.KernelSetArgumentValue(g->krn_ink_add, 0, sizeof(void *), &dst);
    g_ze.KernelSetArgumentValue(g->krn_ink_add, 1, sizeof(void *), &a);
    g_ze.KernelSetArgumentValue(g->krn_ink_add, 2, sizeof(void *), &b);
    g_ze.KernelSetArgumentValue(g->krn_ink_add, 3, sizeof(cnt), &cnt);
    ze_group_count_t gc = { (cnt + 63u) / 64u, 1, 1 };
    if (g_ze.CommandListAppendLaunchKernel(g->cl, g->krn_ink_add, &gc, NULL, 0, NULL) != ZE_RESULT_SUCCESS)
        return -1;
    return lfm_gpu_barrier(g);
}

int lfm_gpu_ink_mix(lfm_gpu *g, const float *blocks_base, int n_blocks, const float *cur,
                    const float *query, int n_q, float *out, int n_tok, int E) {
    if (!g || !g->krn_ink_mix || n_tok < 1 || n_q < 1 || n_q > 4 || n_blocks + 1 > 64) return -1;
    int32_t nb = n_blocks, nq = n_q, nt = n_tok, e = E;
    g_ze.KernelSetArgumentValue(g->krn_ink_mix, 0, sizeof(void *), &blocks_base);
    g_ze.KernelSetArgumentValue(g->krn_ink_mix, 1, sizeof(nb), &nb);
    g_ze.KernelSetArgumentValue(g->krn_ink_mix, 2, sizeof(void *), &cur);
    g_ze.KernelSetArgumentValue(g->krn_ink_mix, 3, sizeof(void *), &query);
    g_ze.KernelSetArgumentValue(g->krn_ink_mix, 4, sizeof(nq), &nq);
    g_ze.KernelSetArgumentValue(g->krn_ink_mix, 5, sizeof(void *), &out);
    g_ze.KernelSetArgumentValue(g->krn_ink_mix, 6, sizeof(nt), &nt);
    g_ze.KernelSetArgumentValue(g->krn_ink_mix, 7, sizeof(e), &e);
    ze_group_count_t gc = { (uint32_t)n_tok, 1, 1 };
    if (g_ze.CommandListAppendLaunchKernel(g->cl, g->krn_ink_mix, &gc, NULL, 0, NULL) != ZE_RESULT_SUCCESS)
        return -1;
    return lfm_gpu_barrier(g);
}

int lfm_gpu_ink_control(lfm_gpu *g, const float *cur, const float *msg,
                        const float *w_down, const float *w_gain, const float *w_fgt,
                        float *out, float *gate_tmp, float *gf_tmp,
                        int n_tok, int E, int rank) {
    if (!g || !g->krn_ink_ctrl_norm || !g->krn_ink_ctrl_down || !g->krn_ink_ctrl_apply || n_tok < 1 || rank > 128) return -1;
    int32_t nt = n_tok, e = E, rk = rank;

    g_ze.KernelSetArgumentValue(g->krn_ink_ctrl_norm, 0, sizeof(void *), &cur);
    g_ze.KernelSetArgumentValue(g->krn_ink_ctrl_norm, 1, sizeof(void *), &msg);
    g_ze.KernelSetArgumentValue(g->krn_ink_ctrl_norm, 2, sizeof(void *), &gf_tmp);
    g_ze.KernelSetArgumentValue(g->krn_ink_ctrl_norm, 3, sizeof(nt), &nt);
    g_ze.KernelSetArgumentValue(g->krn_ink_ctrl_norm, 4, sizeof(e), &e);
    ze_group_count_t gc0 = { (uint32_t)n_tok, 1, 1 };
    if (g_ze.CommandListAppendLaunchKernel(g->cl, g->krn_ink_ctrl_norm, &gc0, NULL, 0, NULL) != ZE_RESULT_SUCCESS)
        return -1;
    if (lfm_gpu_barrier(g) != 0) return -1;

    g_ze.KernelSetArgumentValue(g->krn_ink_ctrl_down, 0, sizeof(void *), &gf_tmp);
    g_ze.KernelSetArgumentValue(g->krn_ink_ctrl_down, 1, sizeof(void *), &w_down);
    g_ze.KernelSetArgumentValue(g->krn_ink_ctrl_down, 2, sizeof(void *), &gate_tmp);
    g_ze.KernelSetArgumentValue(g->krn_ink_ctrl_down, 3, sizeof(nt), &nt);
    g_ze.KernelSetArgumentValue(g->krn_ink_ctrl_down, 4, sizeof(e), &e);
    g_ze.KernelSetArgumentValue(g->krn_ink_ctrl_down, 5, sizeof(rk), &rk);
    ze_group_count_t gc1 = { (uint32_t)rank, (uint32_t)n_tok, 1 };
    if (g_ze.CommandListAppendLaunchKernel(g->cl, g->krn_ink_ctrl_down, &gc1, NULL, 0, NULL) != ZE_RESULT_SUCCESS)
        return -1;
    if (lfm_gpu_barrier(g) != 0) return -1;

    g_ze.KernelSetArgumentValue(g->krn_ink_ctrl_apply, 0, sizeof(void *), &cur);
    g_ze.KernelSetArgumentValue(g->krn_ink_ctrl_apply, 1, sizeof(void *), &msg);
    g_ze.KernelSetArgumentValue(g->krn_ink_ctrl_apply, 2, sizeof(void *), &gate_tmp);
    g_ze.KernelSetArgumentValue(g->krn_ink_ctrl_apply, 3, sizeof(void *), &w_gain);
    g_ze.KernelSetArgumentValue(g->krn_ink_ctrl_apply, 4, sizeof(void *), &w_fgt);
    g_ze.KernelSetArgumentValue(g->krn_ink_ctrl_apply, 5, sizeof(void *), &out);
    g_ze.KernelSetArgumentValue(g->krn_ink_ctrl_apply, 6, sizeof(nt), &nt);
    g_ze.KernelSetArgumentValue(g->krn_ink_ctrl_apply, 7, sizeof(e), &e);
    g_ze.KernelSetArgumentValue(g->krn_ink_ctrl_apply, 8, sizeof(rk), &rk);
    ze_group_count_t gc2 = { (uint32_t)((E + 63) / 64), (uint32_t)n_tok, 1 };
    if (g_ze.CommandListAppendLaunchKernel(g->cl, g->krn_ink_ctrl_apply, &gc2, NULL, 0, NULL) != ZE_RESULT_SUCCESS)
        return -1;
    return lfm_gpu_barrier(g);
}

int lfm_gpu_ink_convolve(lfm_gpu *g, float *cur, int C, const float *weight, const float *dynamic,
                         int n_heads, float *state, int sconv_stride, int ch_off, int n_tok, int K,
                         float *snaps, size_t snap_stride, size_t snap_layer_off) {
    if (!g || !g->krn_ink_conv1d || n_tok < 1 || K < 2 || K > 16) return -1;
    int32_t c_dim = C, nh = n_heads, ss = sconv_stride, co = ch_off, nt = n_tok, k_dim = K;
    uint64_t ss_stride = (uint64_t)snap_stride, ss_off = (uint64_t)snap_layer_off;
    g_ze.KernelSetArgumentValue(g->krn_ink_conv1d, 0, sizeof(void *), &cur);
    g_ze.KernelSetArgumentValue(g->krn_ink_conv1d, 1, sizeof(c_dim), &c_dim);
    g_ze.KernelSetArgumentValue(g->krn_ink_conv1d, 2, sizeof(void *), &weight);
    g_ze.KernelSetArgumentValue(g->krn_ink_conv1d, 3, sizeof(void *), &dynamic);
    g_ze.KernelSetArgumentValue(g->krn_ink_conv1d, 4, sizeof(nh), &nh);
    g_ze.KernelSetArgumentValue(g->krn_ink_conv1d, 5, sizeof(void *), &state);
    g_ze.KernelSetArgumentValue(g->krn_ink_conv1d, 6, sizeof(ss), &ss);
    g_ze.KernelSetArgumentValue(g->krn_ink_conv1d, 7, sizeof(co), &co);
    g_ze.KernelSetArgumentValue(g->krn_ink_conv1d, 8, sizeof(nt), &nt);
    g_ze.KernelSetArgumentValue(g->krn_ink_conv1d, 9, sizeof(k_dim), &k_dim);
    g_ze.KernelSetArgumentValue(g->krn_ink_conv1d, 10, sizeof(void *), &snaps);
    g_ze.KernelSetArgumentValue(g->krn_ink_conv1d, 11, sizeof(ss_stride), &ss_stride);
    g_ze.KernelSetArgumentValue(g->krn_ink_conv1d, 12, sizeof(ss_off), &ss_off);
    ze_group_count_t gc = { (uint32_t)((C + 63) / 64), 1, 1 };
    if (g_ze.CommandListAppendLaunchKernel(g->cl, g->krn_ink_conv1d, &gc, NULL, 0, NULL) != ZE_RESULT_SUCCESS)
        return -1;
    return lfm_gpu_barrier(g);
}

int lfm_gpu_ink_clip_tau(lfm_gpu *g, float *cur, int dim, int n_heads, const float *scale,
                         float threshold, int apply_tau, int pos0, float alpha, float inv_floor, int n_tok) {
    if (!g || !g->krn_ink_clip_tau || n_tok < 1) return -1;
    int32_t d = dim, nh = n_heads, at = apply_tau, p0 = pos0, nt = n_tok;
    g_ze.KernelSetArgumentValue(g->krn_ink_clip_tau, 0, sizeof(void *), &cur);
    g_ze.KernelSetArgumentValue(g->krn_ink_clip_tau, 1, sizeof(d), &d);
    g_ze.KernelSetArgumentValue(g->krn_ink_clip_tau, 2, sizeof(nh), &nh);
    g_ze.KernelSetArgumentValue(g->krn_ink_clip_tau, 3, sizeof(void *), &scale);
    g_ze.KernelSetArgumentValue(g->krn_ink_clip_tau, 4, sizeof(threshold), &threshold);
    g_ze.KernelSetArgumentValue(g->krn_ink_clip_tau, 5, sizeof(at), &at);
    g_ze.KernelSetArgumentValue(g->krn_ink_clip_tau, 6, sizeof(p0), &p0);
    g_ze.KernelSetArgumentValue(g->krn_ink_clip_tau, 7, sizeof(alpha), &alpha);
    g_ze.KernelSetArgumentValue(g->krn_ink_clip_tau, 8, sizeof(inv_floor), &inv_floor);
    g_ze.KernelSetArgumentValue(g->krn_ink_clip_tau, 9, sizeof(nt), &nt);
    ze_group_count_t gc = { (uint32_t)n_heads, (uint32_t)n_tok, 1 };
    if (g_ze.CommandListAppendLaunchKernel(g->cl, g->krn_ink_clip_tau, &gc, NULL, 0, NULL) != ZE_RESULT_SUCCESS)
        return -1;
    return lfm_gpu_barrier(g);
}

int lfm_gpu_ink_kv_store_f16(lfm_gpu *g, const float *k, float *v, void *kc, void *vc,
                             int pos0, int win, int cap_a, float eps, int n_tok, int KV, int D) {
    if (!g || !g->krn_ink_kv_store || n_tok < 1) return -1;
    int32_t p0 = pos0, w = win, ca = cap_a, nt = n_tok, kv = KV, d = D;
    g_ze.KernelSetArgumentValue(g->krn_ink_kv_store, 0, sizeof(void *), &k);
    g_ze.KernelSetArgumentValue(g->krn_ink_kv_store, 1, sizeof(void *), &v);
    g_ze.KernelSetArgumentValue(g->krn_ink_kv_store, 2, sizeof(void *), &kc);
    g_ze.KernelSetArgumentValue(g->krn_ink_kv_store, 3, sizeof(void *), &vc);
    g_ze.KernelSetArgumentValue(g->krn_ink_kv_store, 4, sizeof(p0), &p0);
    g_ze.KernelSetArgumentValue(g->krn_ink_kv_store, 5, sizeof(w), &w);
    g_ze.KernelSetArgumentValue(g->krn_ink_kv_store, 6, sizeof(ca), &ca);
    g_ze.KernelSetArgumentValue(g->krn_ink_kv_store, 7, sizeof(eps), &eps);
    g_ze.KernelSetArgumentValue(g->krn_ink_kv_store, 8, sizeof(nt), &nt);
    g_ze.KernelSetArgumentValue(g->krn_ink_kv_store, 9, sizeof(kv), &kv);
    g_ze.KernelSetArgumentValue(g->krn_ink_kv_store, 10, sizeof(d), &d);
    ze_group_count_t gc = { (uint32_t)KV, (uint32_t)n_tok, 1 };
    if (g_ze.CommandListAppendLaunchKernel(g->cl, g->krn_ink_kv_store, &gc, NULL, 0, NULL) != ZE_RESULT_SUCCESS)
        return -1;
    return lfm_gpu_barrier(g);
}

int lfm_gpu_ink_rel_table(lfm_gpu *g, const float *r, const float *rel_bias, const float *sinks,
                          float *table_tmp, int pos0, int n_tok, int H, int n_rel, int n_ext) {
    if (!g || !g->krn_ink_rel_table || n_tok < 1 || n_rel > 32) return -1;
    int32_t p0 = pos0, nt = n_tok, h = H, nr = n_rel, ne = n_ext;
    g_ze.KernelSetArgumentValue(g->krn_ink_rel_table, 0, sizeof(void *), &r);
    g_ze.KernelSetArgumentValue(g->krn_ink_rel_table, 1, sizeof(void *), &rel_bias);
    g_ze.KernelSetArgumentValue(g->krn_ink_rel_table, 2, sizeof(void *), &sinks);
    g_ze.KernelSetArgumentValue(g->krn_ink_rel_table, 3, sizeof(void *), &table_tmp);
    g_ze.KernelSetArgumentValue(g->krn_ink_rel_table, 4, sizeof(p0), &p0);
    g_ze.KernelSetArgumentValue(g->krn_ink_rel_table, 5, sizeof(nt), &nt);
    g_ze.KernelSetArgumentValue(g->krn_ink_rel_table, 6, sizeof(h), &h);
    g_ze.KernelSetArgumentValue(g->krn_ink_rel_table, 7, sizeof(nr), &nr);
    g_ze.KernelSetArgumentValue(g->krn_ink_rel_table, 8, sizeof(ne), &ne);
    ze_group_count_t gc = { (uint32_t)H, (uint32_t)n_tok, 1 };
    if (g_ze.CommandListAppendLaunchKernel(g->cl, g->krn_ink_rel_table, &gc, NULL, 0, NULL) != ZE_RESULT_SUCCESS)
        return -1;
    return lfm_gpu_barrier(g);
}

int lfm_gpu_ink_attn_flash(lfm_gpu *g, const float *q, int ld_q, const void *kc, const void *vc,
                           const float *table_tmp, int n_ext, const float *sinks,
                           const float *gate, int ld_gate, float *out, int ld_out, void *out_f16,
                           int pos0, int win, int cap_a, float scale,
                           int n_tok, int H, int KV, int D) {
    if (!g || !g->krn_ink_attn || n_tok < 1 || D != 128) return -1;
    int32_t ldq = ld_q, ne = n_ext, ldg = ld_gate, ldo = ld_out;
    int32_t p0 = pos0, w = win, ca = cap_a, nt = n_tok, h = H, kv = KV, d = D;
    g_ze.KernelSetArgumentValue(g->krn_ink_attn, 0, sizeof(void *), &q);
    g_ze.KernelSetArgumentValue(g->krn_ink_attn, 1, sizeof(ldq), &ldq);
    g_ze.KernelSetArgumentValue(g->krn_ink_attn, 2, sizeof(void *), &kc);
    g_ze.KernelSetArgumentValue(g->krn_ink_attn, 3, sizeof(void *), &vc);
    g_ze.KernelSetArgumentValue(g->krn_ink_attn, 4, sizeof(void *), &table_tmp);
    g_ze.KernelSetArgumentValue(g->krn_ink_attn, 5, sizeof(ne), &ne);
    g_ze.KernelSetArgumentValue(g->krn_ink_attn, 6, sizeof(void *), &sinks);
    g_ze.KernelSetArgumentValue(g->krn_ink_attn, 7, sizeof(void *), &gate);
    g_ze.KernelSetArgumentValue(g->krn_ink_attn, 8, sizeof(ldg), &ldg);
    g_ze.KernelSetArgumentValue(g->krn_ink_attn, 9, sizeof(void *), &out);
    g_ze.KernelSetArgumentValue(g->krn_ink_attn, 10, sizeof(ldo), &ldo);
    g_ze.KernelSetArgumentValue(g->krn_ink_attn, 11, sizeof(void *), &out_f16);
    g_ze.KernelSetArgumentValue(g->krn_ink_attn, 12, sizeof(p0), &p0);
    g_ze.KernelSetArgumentValue(g->krn_ink_attn, 13, sizeof(w), &w);
    g_ze.KernelSetArgumentValue(g->krn_ink_attn, 14, sizeof(ca), &ca);
    g_ze.KernelSetArgumentValue(g->krn_ink_attn, 15, sizeof(scale), &scale);
    g_ze.KernelSetArgumentValue(g->krn_ink_attn, 16, sizeof(nt), &nt);
    g_ze.KernelSetArgumentValue(g->krn_ink_attn, 17, sizeof(h), &h);
    g_ze.KernelSetArgumentValue(g->krn_ink_attn, 18, sizeof(kv), &kv);
    g_ze.KernelSetArgumentValue(g->krn_ink_attn, 19, sizeof(d), &d);
    int grp = H / KV;
    int grp_chunks = (grp + 3) / 4;
    ze_group_count_t gc = { (uint32_t)(KV * grp_chunks), (uint32_t)((n_tok + 15) / 16), 1 };
    if (g_ze.CommandListAppendLaunchKernel(g->cl, g->krn_ink_attn, &gc, NULL, 0, NULL) != ZE_RESULT_SUCCESS)
        return -1;
    return lfm_gpu_barrier(g);
}

int lfm_gpu_ink_situ_f16(lfm_gpu *g, const float *gu, void *dst_f16,
                         const float *pair_scales, int n_pairs, int FF,
                         float beta, float linear_beta) {
    if (!g || !g->krn_ink_situ || n_pairs < 1) return -1;
    int32_t np = n_pairs, ff = FF;
    g_ze.KernelSetArgumentValue(g->krn_ink_situ, 0, sizeof(void *), &gu);
    g_ze.KernelSetArgumentValue(g->krn_ink_situ, 1, sizeof(void *), &dst_f16);
    g_ze.KernelSetArgumentValue(g->krn_ink_situ, 2, sizeof(void *), &pair_scales);
    g_ze.KernelSetArgumentValue(g->krn_ink_situ, 3, sizeof(np), &np);
    g_ze.KernelSetArgumentValue(g->krn_ink_situ, 4, sizeof(ff), &ff);
    g_ze.KernelSetArgumentValue(g->krn_ink_situ, 5, sizeof(beta), &beta);
    g_ze.KernelSetArgumentValue(g->krn_ink_situ, 6, sizeof(linear_beta), &linear_beta);
    ze_group_count_t gc = { (uint32_t)((FF + 63) / 64), (uint32_t)n_pairs, 1 };
    if (g_ze.CommandListAppendLaunchKernel(g->cl, g->krn_ink_situ, &gc, NULL, 0, NULL) != ZE_RESULT_SUCCESS)
        return -1;
    return lfm_gpu_barrier(g);
}

int lfm_gpu_ink_moe_scatter_add(lfm_gpu *g, float *moe_out, const float *dn_out,
                                const int32_t *tok_batch_slot, const float *weights,
                                int n_tok, int K, int E, int zero_init) {
    if (!g || !g->krn_ink_scatter || n_tok < 1) return -1;
    int32_t nt = n_tok, k = K, e = E, zi = zero_init;
    g_ze.KernelSetArgumentValue(g->krn_ink_scatter, 0, sizeof(void *), &moe_out);
    g_ze.KernelSetArgumentValue(g->krn_ink_scatter, 1, sizeof(void *), &dn_out);
    g_ze.KernelSetArgumentValue(g->krn_ink_scatter, 2, sizeof(void *), &tok_batch_slot);
    g_ze.KernelSetArgumentValue(g->krn_ink_scatter, 3, sizeof(void *), &weights);
    g_ze.KernelSetArgumentValue(g->krn_ink_scatter, 4, sizeof(nt), &nt);
    g_ze.KernelSetArgumentValue(g->krn_ink_scatter, 5, sizeof(k), &k);
    g_ze.KernelSetArgumentValue(g->krn_ink_scatter, 6, sizeof(e), &e);
    g_ze.KernelSetArgumentValue(g->krn_ink_scatter, 7, sizeof(zi), &zi);
    ze_group_count_t gc = { (uint32_t)((E + 63) / 64), (uint32_t)n_tok, 1 };
    if (g_ze.CommandListAppendLaunchKernel(g->cl, g->krn_ink_scatter, &gc, NULL, 0, NULL) != ZE_RESULT_SUCCESS)
        return -1;
    return lfm_gpu_barrier(g);
}

int lfm_gpu_ink_moe_route_top8(lfm_gpu *g, const float *x_norm, const float *gate_w,
                               const float *exp_b, const float *dn_scale,
                               int32_t *moe_ids, float *scaled_weights,
                               int n_tok, int E, int n_exp, int K, float w_scale) {
    if (!g || !g->krn_ink_moe_route || n_tok < 1 || n_exp > 256) return -1;
    int32_t ev = E, nev = n_exp, kv = K;
    g_ze.KernelSetArgumentValue(g->krn_ink_moe_route, 0, sizeof(void *), &x_norm);
    g_ze.KernelSetArgumentValue(g->krn_ink_moe_route, 1, sizeof(void *), &gate_w);
    g_ze.KernelSetArgumentValue(g->krn_ink_moe_route, 2, sizeof(void *), &exp_b);
    g_ze.KernelSetArgumentValue(g->krn_ink_moe_route, 3, sizeof(void *), &dn_scale);
    g_ze.KernelSetArgumentValue(g->krn_ink_moe_route, 4, sizeof(void *), &moe_ids);
    g_ze.KernelSetArgumentValue(g->krn_ink_moe_route, 5, sizeof(void *), &scaled_weights);
    g_ze.KernelSetArgumentValue(g->krn_ink_moe_route, 6, sizeof(ev), &ev);
    g_ze.KernelSetArgumentValue(g->krn_ink_moe_route, 7, sizeof(nev), &nev);
    g_ze.KernelSetArgumentValue(g->krn_ink_moe_route, 8, sizeof(kv), &kv);
    g_ze.KernelSetArgumentValue(g->krn_ink_moe_route, 9, sizeof(w_scale), &w_scale);
    ze_group_count_t gc = { (uint32_t)n_tok, 1, 1 };
    if (g_ze.CommandListAppendLaunchKernel(g->cl, g->krn_ink_moe_route, &gc, NULL, 0, NULL) != ZE_RESULT_SUCCESS)
        return -1;
    return lfm_gpu_barrier(g);
}

int lfm_gpu_ink_moe_bucket_plan(lfm_gpu *g, const int32_t *moe_ids, const float *gu_scale,
                                int32_t *tok_batch_slot, int32_t *pair_src_tok,
                                float *pair_scales, int32_t *tiles, int32_t *n_tiles_out,
                                int n_pairs, int K, int n_exp, int tile_m) {
    if (!g || !g->krn_ink_moe_plan || n_pairs < 1 || n_exp > 256) return -1;
    int32_t np = n_pairs, kv = K, nev = n_exp, tm = tile_m;
    g_ze.KernelSetArgumentValue(g->krn_ink_moe_plan, 0, sizeof(void *), &moe_ids);
    g_ze.KernelSetArgumentValue(g->krn_ink_moe_plan, 1, sizeof(void *), &gu_scale);
    g_ze.KernelSetArgumentValue(g->krn_ink_moe_plan, 2, sizeof(void *), &tok_batch_slot);
    g_ze.KernelSetArgumentValue(g->krn_ink_moe_plan, 3, sizeof(void *), &pair_src_tok);
    g_ze.KernelSetArgumentValue(g->krn_ink_moe_plan, 4, sizeof(void *), &pair_scales);
    g_ze.KernelSetArgumentValue(g->krn_ink_moe_plan, 5, sizeof(void *), &tiles);
    g_ze.KernelSetArgumentValue(g->krn_ink_moe_plan, 6, sizeof(void *), &n_tiles_out);
    g_ze.KernelSetArgumentValue(g->krn_ink_moe_plan, 7, sizeof(np), &np);
    g_ze.KernelSetArgumentValue(g->krn_ink_moe_plan, 8, sizeof(kv), &kv);
    g_ze.KernelSetArgumentValue(g->krn_ink_moe_plan, 9, sizeof(nev), &nev);
    g_ze.KernelSetArgumentValue(g->krn_ink_moe_plan, 10, sizeof(tm), &tm);
    ze_group_count_t gc = { 1, 1, 1 };
    if (g_ze.CommandListAppendLaunchKernel(g->cl, g->krn_ink_moe_plan, &gc, NULL, 0, NULL) != ZE_RESULT_SUCCESS)
        return -1;
    return lfm_gpu_barrier(g);
}

int lfm_gpu_ink_moe_scatter_in_f16(lfm_gpu *g, const float *x_norm, const int32_t *pair_src_tok,
                                   void *moe_in_f16, int E, int n_pairs) {
    if (!g || !g->krn_ink_moe_scatter_in || n_pairs < 1) return -1;
    int32_t ev = E, np = n_pairs;
    g_ze.KernelSetArgumentValue(g->krn_ink_moe_scatter_in, 0, sizeof(void *), &x_norm);
    g_ze.KernelSetArgumentValue(g->krn_ink_moe_scatter_in, 1, sizeof(void *), &pair_src_tok);
    g_ze.KernelSetArgumentValue(g->krn_ink_moe_scatter_in, 2, sizeof(void *), &moe_in_f16);
    g_ze.KernelSetArgumentValue(g->krn_ink_moe_scatter_in, 3, sizeof(ev), &ev);
    g_ze.KernelSetArgumentValue(g->krn_ink_moe_scatter_in, 4, sizeof(np), &np);
    ze_group_count_t gc = { (uint32_t)((E + 63) / 64), (uint32_t)n_pairs, 1 };
    if (g_ze.CommandListAppendLaunchKernel(g->cl, g->krn_ink_moe_scatter_in, &gc, NULL, 0, NULL) != ZE_RESULT_SUCCESS)
        return -1;
    return lfm_gpu_barrier(g);
}

int lfm_gpu_ink_moe_scatter_in_f16_h(lfm_gpu *g, const void *x_f16, const int32_t *pair_src_tok,
                                     void *moe_in_f16, int E, int n_pairs) {
    if (!g || !g->krn_ink_moe_scatter_in_h || n_pairs < 1) return -1;
    int32_t ev = E, np = n_pairs;
    g_ze.KernelSetArgumentValue(g->krn_ink_moe_scatter_in_h, 0, sizeof(void *), &x_f16);
    g_ze.KernelSetArgumentValue(g->krn_ink_moe_scatter_in_h, 1, sizeof(void *), &pair_src_tok);
    g_ze.KernelSetArgumentValue(g->krn_ink_moe_scatter_in_h, 2, sizeof(void *), &moe_in_f16);
    g_ze.KernelSetArgumentValue(g->krn_ink_moe_scatter_in_h, 3, sizeof(ev), &ev);
    g_ze.KernelSetArgumentValue(g->krn_ink_moe_scatter_in_h, 4, sizeof(np), &np);
    ze_group_count_t gc = { (uint32_t)((E + 255) / 256), (uint32_t)n_pairs, 1 };
    if (g_ze.CommandListAppendLaunchKernel(g->cl, g->krn_ink_moe_scatter_in_h, &gc, NULL, 0, NULL) != ZE_RESULT_SUCCESS)
        return -1;
    return lfm_gpu_barrier(g);
}

int lfm_gpu_mm_q_f16_grouped_async(lfm_gpu *g, int qtype, const void *wqs_base, const void *wd_base,
                                   uint64_t wqs_stride, uint64_t wd_stride, float *y, const void *A,
                                   const int32_t *tiles, const int32_t *n_tiles_ptr, int max_tiles,
                                   int out_rows, int ldy, int in_dim, int tile_m) {
    if (!g || max_tiles < 1 || out_rows < 1 || (in_dim % QK) != 0) return -1;
    ze_kernel_handle_t krn = NULL;
    int wg_rows = 64;
    if (tile_m == 64) {
        wg_rows = 256;
        if (qtype == GT_Q4_1 || qtype == GT_Q4_K) krn = g->krn_q4_1_f16_grouped_64;
    } else if (tile_m == 32) {
        wg_rows = 128;
        if (qtype == GT_IQ4_NL || qtype == GT_IQ4_XS) krn = g->krn_iq4_nl_f16_grouped_32;
        else if (qtype == GT_Q4_1 || qtype == GT_Q4_K) krn = g->krn_q4_1_f16_grouped_32;
    } else if (tile_m == 16) {
        wg_rows = 128;
        if (qtype == GT_NVFP4) krn = g->krn_nvfp4_f16_grouped_16;
        else if (qtype == GT_Q8_0) krn = g->krn_q8_f16_grouped_16;
        else if (qtype == GT_IQ4_NL || qtype == GT_IQ4_XS) krn = g->krn_iq4_nl_f16_grouped_16;
        else if (qtype == GT_Q4_1 || qtype == GT_Q4_K) krn = g->krn_q4_1_f16_grouped_16;
    } else if (tile_m == 8) {
        wg_rows = 64;
        if (qtype == GT_NVFP4) krn = g->krn_nvfp4_f16_grouped_8;
        else if (qtype == GT_Q8_0) krn = g->krn_q8_f16_grouped_8;
        else if (qtype == GT_IQ4_NL || qtype == GT_IQ4_XS) krn = g->krn_iq4_nl_f16_grouped_8;
        else if (qtype == GT_Q4_1 || qtype == GT_Q4_K) krn = g->krn_q4_1_f16_grouped_8;
    }
    if (!krn) return -1;
    int32_t orow = out_rows, ldyv = ldy, nb = in_dim / QK, ldav = in_dim;
    g_ze.KernelSetArgumentValue(krn, 0, sizeof(void *), &wqs_base);
    g_ze.KernelSetArgumentValue(krn, 1, sizeof(void *), &wd_base);
    g_ze.KernelSetArgumentValue(krn, 2, sizeof(void *), &y);
    g_ze.KernelSetArgumentValue(krn, 3, sizeof(void *), &A);
    g_ze.KernelSetArgumentValue(krn, 4, sizeof(void *), &tiles);
    g_ze.KernelSetArgumentValue(krn, 5, sizeof(void *), &n_tiles_ptr);
    g_ze.KernelSetArgumentValue(krn, 6, sizeof(wqs_stride), &wqs_stride);
    g_ze.KernelSetArgumentValue(krn, 7, sizeof(wd_stride), &wd_stride);
    g_ze.KernelSetArgumentValue(krn, 8, sizeof(orow), &orow);
    g_ze.KernelSetArgumentValue(krn, 9, sizeof(ldyv), &ldyv);
    g_ze.KernelSetArgumentValue(krn, 10, sizeof(nb), &nb);
    g_ze.KernelSetArgumentValue(krn, 11, sizeof(ldav), &ldav);
    ze_group_count_t gc = { (uint32_t)((out_rows + wg_rows - 1) / wg_rows), (uint32_t)max_tiles, 1 };
    if (g_ze.CommandListAppendLaunchKernel(g->cl, krn, &gc, NULL, 0, NULL) != ZE_RESULT_SUCCESS)
        return -1;
    return 0;
}

int lfm_gpu_mm_q_f16_grouped(lfm_gpu *g, int qtype, const void *wqs_base, const void *wd_base,
                             uint64_t wqs_stride, uint64_t wd_stride, float *y, const void *A,
                             const int32_t *tiles, const int32_t *n_tiles_ptr, int max_tiles,
                             int out_rows, int ldy, int in_dim, int tile_m) {
    if (lfm_gpu_mm_q_f16_grouped_async(g, qtype, wqs_base, wd_base, wqs_stride, wd_stride,
                                       y, A, tiles, n_tiles_ptr, max_tiles, out_rows, ldy, in_dim, tile_m) != 0)
        return -1;
    return lfm_gpu_barrier(g);
}

int lfm_gpu_mm_iq4_nl_f16_grouped_gu_silu_async(lfm_gpu *g,
                                                const void *g_wqs, const void *g_wd,
                                                const void *u_wqs, const void *u_wd,
                                                uint64_t wqs_stride, uint64_t wd_stride,
                                                void *h_out, const void *A,
                                                const int32_t *tiles, const int32_t *n_tiles_ptr, int max_tiles,
                                                int out_rows, int ldy, int in_dim, int tile_m) {
    if (!g || max_tiles < 1 || out_rows < 1 || (in_dim % QK) != 0) return -1;
    ze_kernel_handle_t krn = NULL;
    int wg_rows = 64;
    if (tile_m == 64)      { wg_rows = 256; krn = g->krn_iq4_nl_f16_grouped_gu_silu_64; }
    else if (tile_m == 32) { wg_rows = 128; krn = g->krn_iq4_nl_f16_grouped_gu_silu_32; }
    else if (tile_m == 16) { wg_rows = 128; krn = g->krn_iq4_nl_f16_grouped_gu_silu_16; }
    else if (tile_m == 8)  { wg_rows = 64;  krn = g->krn_iq4_nl_f16_grouped_gu_silu_8; }
    if (!krn) return -1;
    int32_t orow = out_rows, ldyv = ldy, nb = in_dim / QK, ldav = in_dim;
    g_ze.KernelSetArgumentValue(krn, 0, sizeof(void *), &g_wqs);
    g_ze.KernelSetArgumentValue(krn, 1, sizeof(void *), &g_wd);
    g_ze.KernelSetArgumentValue(krn, 2, sizeof(void *), &u_wqs);
    g_ze.KernelSetArgumentValue(krn, 3, sizeof(void *), &u_wd);
    g_ze.KernelSetArgumentValue(krn, 4, sizeof(void *), &h_out);
    g_ze.KernelSetArgumentValue(krn, 5, sizeof(void *), &A);
    g_ze.KernelSetArgumentValue(krn, 6, sizeof(void *), &tiles);
    g_ze.KernelSetArgumentValue(krn, 7, sizeof(void *), &n_tiles_ptr);
    g_ze.KernelSetArgumentValue(krn, 8, sizeof(wqs_stride), &wqs_stride);
    g_ze.KernelSetArgumentValue(krn, 9, sizeof(wd_stride), &wd_stride);
    g_ze.KernelSetArgumentValue(krn, 10, sizeof(orow), &orow);
    g_ze.KernelSetArgumentValue(krn, 11, sizeof(ldyv), &ldyv);
    g_ze.KernelSetArgumentValue(krn, 12, sizeof(nb), &nb);
    g_ze.KernelSetArgumentValue(krn, 13, sizeof(ldav), &ldav);
    ze_group_count_t gc = { (uint32_t)((out_rows + wg_rows - 1) / wg_rows), (uint32_t)max_tiles, 1 };
    if (g_ze.CommandListAppendLaunchKernel(g->cl, krn, &gc, NULL, 0, NULL) != ZE_RESULT_SUCCESS)
        return -1;
    return 0;
}

int lfm_gpu_mm_iq4_nl_f16_grouped_gu_silu(lfm_gpu *g,
                                          const void *g_wqs, const void *g_wd,
                                          const void *u_wqs, const void *u_wd,
                                          uint64_t wqs_stride, uint64_t wd_stride,
                                          void *h_out, const void *A,
                                          const int32_t *tiles, const int32_t *n_tiles_ptr, int max_tiles,
                                          int out_rows, int ldy, int in_dim, int tile_m) {
    if (lfm_gpu_mm_iq4_nl_f16_grouped_gu_silu_async(g, g_wqs, g_wd, u_wqs, u_wd, wqs_stride, wd_stride,
                                                    h_out, A, tiles, n_tiles_ptr, max_tiles,
                                                    out_rows, ldy, in_dim, tile_m) != 0)
        return -1;
    return lfm_gpu_barrier(g);
}

static int gpu_launch_hadamard(lfm_gpu *g, ze_kernel_handle_t krn, const void *src, int ld_src,
                               void *dst, int ld_dst, const int8_t *sign,
                               int width, int block_size, int nk, int rep, int hd, int n_tok) {
    if (!g || !krn || !src || !dst || n_tok < 1 || block_size < 2 || block_size > 4096 ||
        (block_size & (block_size - 1)) || width <= 0 || (width % block_size))
        return -1;
    int32_t lds = ld_src, ldd = ld_dst, bs = block_size, nkv = nk, repv = rep, hdv = hd;
    g_ze.KernelSetArgumentValue(krn, 0, sizeof(void *), &src);
    g_ze.KernelSetArgumentValue(krn, 1, sizeof(void *), &dst);
    g_ze.KernelSetArgumentValue(krn, 2, sizeof(void *), &sign);
    g_ze.KernelSetArgumentValue(krn, 3, sizeof(lds), &lds);
    g_ze.KernelSetArgumentValue(krn, 4, sizeof(ldd), &ldd);
    g_ze.KernelSetArgumentValue(krn, 5, sizeof(bs), &bs);
    g_ze.KernelSetArgumentValue(krn, 6, sizeof(nkv), &nkv);
    g_ze.KernelSetArgumentValue(krn, 7, sizeof(repv), &repv);
    g_ze.KernelSetArgumentValue(krn, 8, sizeof(hdv), &hdv);
    ze_group_count_t gc = { (uint32_t)(width / block_size), (uint32_t)n_tok, 1 };
    if (g_ze.CommandListAppendLaunchKernel(g->cl, krn, &gc, NULL, 0, NULL) != ZE_RESULT_SUCCESS)
        return -1;
    return lfm_gpu_barrier(g);
}

int lfm_gpu_hadamard_f16(lfm_gpu *g, const void *src, int ld_src, void *dst, int ld_dst,
                         const int8_t *sign, int width, int block_size,
                         int nk, int rep, int hd, int n_tok) {
    return gpu_launch_hadamard(g, g ? g->krn_hadamard_f16 : NULL, src, ld_src, dst, ld_dst,
                               sign, width, block_size, nk, rep, hd, n_tok);
}

int lfm_gpu_hadamard_f16_q8(lfm_gpu *g, const void *src, int ld_src,
                            block_q8 *dst_qa, int qstride,
                            const int8_t *sign, int width, int block_size,
                            int nk, int rep, int hd, int n_tok) {
    if (!g || !dst_qa || (block_size & 127)) return -1;
    int32_t qsb = qstride * (int32_t)sizeof(block_q8_128);
    if (block_size == 128 && g->krn_hadamard128_f16_q8 && n_tok >= 1 && width > 0 && (width % 128) == 0) {
        int32_t lds = ld_src, n_blk = width >> 7, nkv = nk, repv = rep, hdv = hd;
        ze_kernel_handle_t krn = g->krn_hadamard128_f16_q8;
        g_ze.KernelSetArgumentValue(krn, 0, sizeof(void *), &src);
        g_ze.KernelSetArgumentValue(krn, 1, sizeof(void *), &dst_qa);
        g_ze.KernelSetArgumentValue(krn, 2, sizeof(void *), &sign);
        g_ze.KernelSetArgumentValue(krn, 3, sizeof(lds), &lds);
        g_ze.KernelSetArgumentValue(krn, 4, sizeof(qsb), &qsb);
        g_ze.KernelSetArgumentValue(krn, 5, sizeof(n_blk), &n_blk);
        g_ze.KernelSetArgumentValue(krn, 6, sizeof(nkv), &nkv);
        g_ze.KernelSetArgumentValue(krn, 7, sizeof(repv), &repv);
        g_ze.KernelSetArgumentValue(krn, 8, sizeof(hdv), &hdv);
        ze_group_count_t gc = { (uint32_t)((n_blk + 7) / 8), (uint32_t)n_tok, 1 };
        if (g_ze.CommandListAppendLaunchKernel(g->cl, krn, &gc, NULL, 0, NULL) != ZE_RESULT_SUCCESS)
            return -1;
        return lfm_gpu_barrier(g);
    }
    return gpu_launch_hadamard(g, g->krn_hadamard_f16_q8, src, ld_src, dst_qa, qsb,
                               sign, width, block_size, nk, rep, hd, n_tok);
}

int lfm_gpu_hadamard_f32(lfm_gpu *g, const float *src, int ld_src, float *dst, int ld_dst,
                         const int8_t *sign, int width, int block_size,
                         int nk, int rep, int hd, int n_tok) {
    return gpu_launch_hadamard(g, g ? g->krn_hadamard_f32 : NULL, src, ld_src, dst, ld_dst,
                               sign, width, block_size, nk, rep, hd, n_tok);
}

int lfm_gpu_rmsnorm_f16_had128_q8(lfm_gpu *g, const float *x, int ldx,
                                  const float *w, void *ha, int ld_ha,
                                  block_q8 *dst_qa, int qstride, const int8_t *sign,
                                  int n_tok, int E, float eps) {
    if (!g || !g->krn_rmsnorm_had128_q8 || !x || !w || !dst_qa || n_tok < 1 || (E & 127)) return -1;
    int32_t lx = ldx, lh = ld_ha, qsb = qstride * (int32_t)sizeof(block_q8_128), nt = n_tok, e_dim = E;
    ze_kernel_handle_t krn = g->krn_rmsnorm_had128_q8;
    g_ze.KernelSetArgumentValue(krn, 0, sizeof(void *), &x);
    g_ze.KernelSetArgumentValue(krn, 1, sizeof(lx), &lx);
    g_ze.KernelSetArgumentValue(krn, 2, sizeof(void *), &w);
    g_ze.KernelSetArgumentValue(krn, 3, sizeof(void *), &ha);
    g_ze.KernelSetArgumentValue(krn, 4, sizeof(lh), &lh);
    g_ze.KernelSetArgumentValue(krn, 5, sizeof(void *), &dst_qa);
    g_ze.KernelSetArgumentValue(krn, 6, sizeof(qsb), &qsb);
    g_ze.KernelSetArgumentValue(krn, 7, sizeof(void *), &sign);
    g_ze.KernelSetArgumentValue(krn, 8, sizeof(nt), &nt);
    g_ze.KernelSetArgumentValue(krn, 9, sizeof(e_dim), &e_dim);
    g_ze.KernelSetArgumentValue(krn, 10, sizeof(eps), &eps);
    ze_group_count_t gc = { (uint32_t)n_tok, 1, 1 };
    if (g_ze.CommandListAppendLaunchKernel(g->cl, krn, &gc, NULL, 0, NULL) != ZE_RESULT_SUCCESS)
        return -1;
    return lfm_gpu_barrier(g);
}

int lfm_gpu_fused_add_rmsnorm_scale_f16_had128_q8(lfm_gpu *g, float *x, int ldx,
                                                  const float *res, int ld_res,
                                                  const float *post_w, const float *next_w,
                                                  void *ha, int ld_ha,
                                                  block_q8 *dst_qa, int qstride, const int8_t *sign,
                                                  int n_tok, int E, float eps, float out_scale) {
    if (!g || !g->krn_fused_add_rmsnorm_had128_q8 || !x || !res || !next_w || !dst_qa || n_tok < 1 || (E & 127))
        return -1;
    int32_t lx = ldx, lr = ld_res, lh = ld_ha, qsb = qstride * (int32_t)sizeof(block_q8_128), nt = n_tok, e_dim = E;
    ze_kernel_handle_t krn = g->krn_fused_add_rmsnorm_had128_q8;
    g_ze.KernelSetArgumentValue(krn, 0, sizeof(void *), &x);
    g_ze.KernelSetArgumentValue(krn, 1, sizeof(lx), &lx);
    g_ze.KernelSetArgumentValue(krn, 2, sizeof(void *), &res);
    g_ze.KernelSetArgumentValue(krn, 3, sizeof(lr), &lr);
    g_ze.KernelSetArgumentValue(krn, 4, sizeof(void *), &post_w);
    g_ze.KernelSetArgumentValue(krn, 5, sizeof(void *), &next_w);
    g_ze.KernelSetArgumentValue(krn, 6, sizeof(void *), &ha);
    g_ze.KernelSetArgumentValue(krn, 7, sizeof(lh), &lh);
    g_ze.KernelSetArgumentValue(krn, 8, sizeof(void *), &dst_qa);
    g_ze.KernelSetArgumentValue(krn, 9, sizeof(qsb), &qsb);
    g_ze.KernelSetArgumentValue(krn, 10, sizeof(void *), &sign);
    g_ze.KernelSetArgumentValue(krn, 11, sizeof(nt), &nt);
    g_ze.KernelSetArgumentValue(krn, 12, sizeof(e_dim), &e_dim);
    g_ze.KernelSetArgumentValue(krn, 13, sizeof(eps), &eps);
    g_ze.KernelSetArgumentValue(krn, 14, sizeof(out_scale), &out_scale);
    ze_group_count_t gc = { (uint32_t)n_tok, 1, 1 };
    if (g_ze.CommandListAppendLaunchKernel(g->cl, krn, &gc, NULL, 0, NULL) != ZE_RESULT_SUCCESS)
        return -1;
    return lfm_gpu_barrier(g);
}

int lfm_gpu_gdn_norm_gate_had128_q8(lfm_gpu *g, const float *o, int ld_o,
                                    const float *z, int ld_z, const float *nw,
                                    block_q8 *dst_qa, int qstride, const int8_t *sign,
                                    int n_tok, int H_v, int nk, int rep, float eps) {
    if (!g || !g->krn_gdn_norm_gate_had128_q8 || !o || !z || !nw || !dst_qa || n_tok < 1 || H_v < 1)
        return -1;
    int32_t lo = ld_o, lz = ld_z, qsb = qstride * (int32_t)sizeof(block_q8_128);
    int32_t nt = n_tok, hv = H_v, nkv = nk, repv = rep;
    ze_kernel_handle_t krn = g->krn_gdn_norm_gate_had128_q8;
    g_ze.KernelSetArgumentValue(krn, 0, sizeof(void *), &o);
    g_ze.KernelSetArgumentValue(krn, 1, sizeof(lo), &lo);
    g_ze.KernelSetArgumentValue(krn, 2, sizeof(void *), &z);
    g_ze.KernelSetArgumentValue(krn, 3, sizeof(lz), &lz);
    g_ze.KernelSetArgumentValue(krn, 4, sizeof(void *), &nw);
    g_ze.KernelSetArgumentValue(krn, 5, sizeof(void *), &dst_qa);
    g_ze.KernelSetArgumentValue(krn, 6, sizeof(qsb), &qsb);
    g_ze.KernelSetArgumentValue(krn, 7, sizeof(void *), &sign);
    g_ze.KernelSetArgumentValue(krn, 8, sizeof(nt), &nt);
    g_ze.KernelSetArgumentValue(krn, 9, sizeof(hv), &hv);
    g_ze.KernelSetArgumentValue(krn, 10, sizeof(nkv), &nkv);
    g_ze.KernelSetArgumentValue(krn, 11, sizeof(repv), &repv);
    g_ze.KernelSetArgumentValue(krn, 12, sizeof(eps), &eps);
    ze_group_count_t gc = { (uint32_t)((n_tok * H_v + 7) / 8), 1, 1 };
    if (g_ze.CommandListAppendLaunchKernel(g->cl, krn, &gc, NULL, 0, NULL) != ZE_RESULT_SUCCESS)
        return -1;
    return lfm_gpu_barrier(g);
}

int lfm_gpu_mm_ptq1_0_q8_gate_up_silu_had128_async(lfm_gpu *g, const qmat *gate, const qmat *up,
                                                   const block_q8 *qa, int qstride_in,
                                                   block_q8 *dst_qa, int qstride_out,
                                                   const int8_t *sign, int n_tok, int act_type) {
    if (!g || !g->krn_ptq1_0_gate_up_had128 || !gate || !up || !qa || !dst_qa || n_tok < 1) return -1;
    if (gate->type != GT_PTQ1_0 || up->type != GT_PTQ1_0 || !gate->qs || !gate->d || !up->qs || !up->d)
        return -1;
    if (gate->in != up->in || gate->out != up->out || (gate->in & 127) || (gate->out & 127))
        return -1;
    int32_t qs_in = qstride_in * (int32_t)sizeof(block_q8_128);
    int32_t qs_out = qstride_out * (int32_t)sizeof(block_q8_128);
    int32_t nt = n_tok, nb = gate->in / QK, ff = gate->out, at = act_type;
    ze_kernel_handle_t krn = g->krn_ptq1_0_gate_up_had128;
    g_ze.KernelSetArgumentValue(krn, 0, sizeof(void *), &gate->qs);
    g_ze.KernelSetArgumentValue(krn, 1, sizeof(void *), &gate->d);
    g_ze.KernelSetArgumentValue(krn, 2, sizeof(void *), &up->qs);
    g_ze.KernelSetArgumentValue(krn, 3, sizeof(void *), &up->d);
    g_ze.KernelSetArgumentValue(krn, 4, sizeof(void *), &qa);
    g_ze.KernelSetArgumentValue(krn, 5, sizeof(void *), &dst_qa);
    g_ze.KernelSetArgumentValue(krn, 6, sizeof(void *), &sign);
    g_ze.KernelSetArgumentValue(krn, 7, sizeof(qs_in), &qs_in);
    g_ze.KernelSetArgumentValue(krn, 8, sizeof(qs_out), &qs_out);
    g_ze.KernelSetArgumentValue(krn, 9, sizeof(nt), &nt);
    g_ze.KernelSetArgumentValue(krn, 10, sizeof(nb), &nb);
    g_ze.KernelSetArgumentValue(krn, 11, sizeof(ff), &ff);
    g_ze.KernelSetArgumentValue(krn, 12, sizeof(at), &at);
    ze_group_count_t gc = {
        .groupCountX = (uint32_t)((n_tok + 63) / 64),
        .groupCountY = (uint32_t)((ff + 127) / 128),
        .groupCountZ = 1
    };
    if (g_ze.CommandListAppendLaunchKernel(g->cl, krn, &gc, NULL, 0, NULL) != ZE_RESULT_SUCCESS)
        return -1;
    return lfm_gpu_barrier(g);
}

int lfm_gpu_q4_hc_norm_f16(lfm_gpu *g, const float *res_hc, const float *w_norm,
                           float *xn, void *ha, int n_tok, int E, int hc, float eps) {
    if (!g || !g->krn_q4_hc_norm_f16 || !res_hc || !w_norm || !xn || !ha || n_tok < 1 || E < 1 || hc < 1)
        return -1;
    int32_t nt = n_tok, e_dim = E, hc_cnt = hc;
    ze_kernel_handle_t krn = g->krn_q4_hc_norm_f16;
    g_ze.KernelSetArgumentValue(krn, 0, sizeof(void *), &res_hc);
    g_ze.KernelSetArgumentValue(krn, 1, sizeof(void *), &w_norm);
    g_ze.KernelSetArgumentValue(krn, 2, sizeof(void *), &xn);
    g_ze.KernelSetArgumentValue(krn, 3, sizeof(void *), &ha);
    g_ze.KernelSetArgumentValue(krn, 4, sizeof(nt), &nt);
    g_ze.KernelSetArgumentValue(krn, 5, sizeof(e_dim), &e_dim);
    g_ze.KernelSetArgumentValue(krn, 6, sizeof(hc_cnt), &hc_cnt);
    g_ze.KernelSetArgumentValue(krn, 7, sizeof(eps), &eps);
    ze_group_count_t gc = { (uint32_t)(n_tok * hc), 1, 1 };
    if (g_ze.CommandListAppendLaunchKernel(g->cl, krn, &gc, NULL, 0, NULL) != ZE_RESULT_SUCCESS)
        return -1;
    return lfm_gpu_barrier(g);
}

int lfm_gpu_q4_hc_silu_split_f16(lfm_gpu *g, const float *lo_ij, int ld_lo,
                                 void *ha, float *inject_out,
                                 int n_tok, int lr, int hc, float inv_hc) {
    if (!g || !g->krn_q4_hc_silu_split_f16 || !lo_ij || !ha || n_tok < 1 || lr < 1)
        return -1;
    int32_t ldl = ld_lo, nt = n_tok, low_r = lr, hc_cnt = hc;
    ze_kernel_handle_t krn = g->krn_q4_hc_silu_split_f16;
    g_ze.KernelSetArgumentValue(krn, 0, sizeof(void *), &lo_ij);
    g_ze.KernelSetArgumentValue(krn, 1, sizeof(ldl), &ldl);
    g_ze.KernelSetArgumentValue(krn, 2, sizeof(void *), &ha);
    g_ze.KernelSetArgumentValue(krn, 3, sizeof(void *), &inject_out);
    g_ze.KernelSetArgumentValue(krn, 4, sizeof(nt), &nt);
    g_ze.KernelSetArgumentValue(krn, 5, sizeof(low_r), &low_r);
    g_ze.KernelSetArgumentValue(krn, 6, sizeof(hc_cnt), &hc_cnt);
    g_ze.KernelSetArgumentValue(krn, 7, sizeof(inv_hc), &inv_hc);
    ze_group_count_t gc = { (uint32_t)n_tok, 1, 1 };
    if (g_ze.CommandListAppendLaunchKernel(g->cl, krn, &gc, NULL, 0, NULL) != ZE_RESULT_SUCCESS)
        return -1;
    return lfm_gpu_barrier(g);
}

int lfm_gpu_q4_hc_mix_out(lfm_gpu *g, const float *xn, const float *gate,
                          float *mixed_out, void *ha_out,
                          int n_tok, int E, int hc, float inv_hc) {
    if (!g || !g->krn_q4_hc_mix_out || !xn || !gate || !mixed_out || n_tok < 1 || E < 1 || hc < 1)
        return -1;
    int32_t nt = n_tok, e_dim = E, hc_cnt = hc;
    ze_kernel_handle_t krn = g->krn_q4_hc_mix_out;
    g_ze.KernelSetArgumentValue(krn, 0, sizeof(void *), &xn);
    g_ze.KernelSetArgumentValue(krn, 1, sizeof(void *), &gate);
    g_ze.KernelSetArgumentValue(krn, 2, sizeof(void *), &mixed_out);
    g_ze.KernelSetArgumentValue(krn, 3, sizeof(void *), &ha_out);
    g_ze.KernelSetArgumentValue(krn, 4, sizeof(nt), &nt);
    g_ze.KernelSetArgumentValue(krn, 5, sizeof(e_dim), &e_dim);
    g_ze.KernelSetArgumentValue(krn, 6, sizeof(hc_cnt), &hc_cnt);
    g_ze.KernelSetArgumentValue(krn, 7, sizeof(inv_hc), &inv_hc);
    ze_group_count_t gc = { (uint32_t)((n_tok * E + 63) / 64), 1, 1 };
    if (g_ze.CommandListAppendLaunchKernel(g->cl, krn, &gc, NULL, 0, NULL) != ZE_RESULT_SUCCESS)
        return -1;
    return lfm_gpu_barrier(g);
}

int lfm_gpu_q4_hc_combine(lfm_gpu *g, float *res_hc, const float *block_out,
                          const float *inject, int n_tok, int E, int hc) {
    if (!g || !g->krn_q4_hc_combine || !res_hc || !block_out || !inject || n_tok < 1 || E < 1 || hc < 1)
        return -1;
    int32_t nt = n_tok, e_dim = E, hc_cnt = hc;
    ze_kernel_handle_t krn = g->krn_q4_hc_combine;
    g_ze.KernelSetArgumentValue(krn, 0, sizeof(void *), &res_hc);
    g_ze.KernelSetArgumentValue(krn, 1, sizeof(void *), &block_out);
    g_ze.KernelSetArgumentValue(krn, 2, sizeof(void *), &inject);
    g_ze.KernelSetArgumentValue(krn, 3, sizeof(nt), &nt);
    g_ze.KernelSetArgumentValue(krn, 4, sizeof(e_dim), &e_dim);
    g_ze.KernelSetArgumentValue(krn, 5, sizeof(hc_cnt), &hc_cnt);
    ze_group_count_t gc = { (uint32_t)((n_tok * E + 63) / 64), 1, 1 };
    if (g_ze.CommandListAppendLaunchKernel(g->cl, krn, &gc, NULL, 0, NULL) != ZE_RESULT_SUCCESS)
        return -1;
    return lfm_gpu_barrier(g);
}

int lfm_gpu_q4_shexp_gate_add(lfm_gpu *g, float *out, const float *cur,
                              const float *gate_inp, const float *sh_out,
                              int n_tok, int E) {
    if (!g || !g->krn_q4_shexp_gate_add || !out || !cur || !gate_inp || !sh_out || n_tok < 1 || E < 1)
        return -1;
    int32_t nt = n_tok, e_dim = E;
    ze_kernel_handle_t krn = g->krn_q4_shexp_gate_add;
    g_ze.KernelSetArgumentValue(krn, 0, sizeof(void *), &out);
    g_ze.KernelSetArgumentValue(krn, 1, sizeof(void *), &cur);
    g_ze.KernelSetArgumentValue(krn, 2, sizeof(void *), &gate_inp);
    g_ze.KernelSetArgumentValue(krn, 3, sizeof(void *), &sh_out);
    g_ze.KernelSetArgumentValue(krn, 4, sizeof(nt), &nt);
    g_ze.KernelSetArgumentValue(krn, 5, sizeof(e_dim), &e_dim);
    ze_group_count_t gc = { (uint32_t)n_tok, 1, 1 };
    if (g_ze.CommandListAppendLaunchKernel(g->cl, krn, &gc, NULL, 0, NULL) != ZE_RESULT_SUCCESS)
        return -1;
    return lfm_gpu_barrier(g);
}

int lfm_gpu_q4_qsa_update_kpool(lfm_gpu *g, const float *idx_k,
                                float *k_raw, float *k_pool,
                                const float *w_norm, const float *inv_freq,
                                int pos0, int n_tok, int KP, int ID, int r_dim, float eps) {
    if (!g || !g->krn_q4_qsa_copy_kraw || !g->krn_q4_qsa_pool_norm_rope ||
        !idx_k || !k_raw || !k_pool || !w_norm || !inv_freq ||
        n_tok < 1 || KP < 1 || ID < 1 || ID > 256)
        return -1;

    int32_t p0 = pos0, nt = n_tok, id_dim = ID;
    ze_kernel_handle_t kcp = g->krn_q4_qsa_copy_kraw;
    g_ze.KernelSetArgumentValue(kcp, 0, sizeof(void *), &idx_k);
    g_ze.KernelSetArgumentValue(kcp, 1, sizeof(void *), &k_raw);
    g_ze.KernelSetArgumentValue(kcp, 2, sizeof(p0), &p0);
    g_ze.KernelSetArgumentValue(kcp, 3, sizeof(nt), &nt);
    g_ze.KernelSetArgumentValue(kcp, 4, sizeof(id_dim), &id_dim);
    ze_group_count_t gc_cp = { (uint32_t)((n_tok * ID + 63) / 64), 1, 1 };
    if (g_ze.CommandListAppendLaunchKernel(g->cl, kcp, &gc_cp, NULL, 0, NULL) != ZE_RESULT_SUCCESS)
        return -1;
    if (lfm_gpu_barrier(g) != 0) return -1;

    const int b0 = pos0 / KP;
    const int n_pools = (pos0 + n_tok) / KP - b0;
    if (n_pools <= 0) return 0;

    int32_t b0_arg = b0, kp_arg = KP, r_arg = r_dim;
    float eps_arg = eps;
    ze_kernel_handle_t kp_krn = g->krn_q4_qsa_pool_norm_rope;
    g_ze.KernelSetArgumentValue(kp_krn, 0, sizeof(void *), &k_raw);
    g_ze.KernelSetArgumentValue(kp_krn, 1, sizeof(void *), &k_pool);
    g_ze.KernelSetArgumentValue(kp_krn, 2, sizeof(void *), &w_norm);
    g_ze.KernelSetArgumentValue(kp_krn, 3, sizeof(void *), &inv_freq);
    g_ze.KernelSetArgumentValue(kp_krn, 4, sizeof(b0_arg), &b0_arg);
    g_ze.KernelSetArgumentValue(kp_krn, 5, sizeof(kp_arg), &kp_arg);
    g_ze.KernelSetArgumentValue(kp_krn, 6, sizeof(id_dim), &id_dim);
    g_ze.KernelSetArgumentValue(kp_krn, 7, sizeof(r_arg), &r_arg);
    g_ze.KernelSetArgumentValue(kp_krn, 8, sizeof(eps_arg), &eps_arg);
    ze_group_count_t gc_kp = { (uint32_t)n_pools, 1, 1 };
    if (g_ze.CommandListAppendLaunchKernel(g->cl, kp_krn, &gc_kp, NULL, 0, NULL) != ZE_RESULT_SUCCESS)
        return -1;
    return lfm_gpu_barrier(g);
}

int lfm_gpu_vis_layernorm_f16(lfm_gpu *g, const float *x, const float *w, const float *b,
                              void *dst_f16, int n_tok, int E, float eps) {
    if (!g || !g->krn_vis_layernorm_f16 || !x || !w || !b || !dst_f16 || n_tok < 1 || E < 1) return -1;
    ze_kernel_handle_t k = g->krn_vis_layernorm_f16;
    int32_t nt = n_tok, e = E;
    g_ze.KernelSetArgumentValue(k, 0, sizeof(void *), &x);
    g_ze.KernelSetArgumentValue(k, 1, sizeof(void *), &w);
    g_ze.KernelSetArgumentValue(k, 2, sizeof(void *), &b);
    g_ze.KernelSetArgumentValue(k, 3, sizeof(void *), &dst_f16);
    g_ze.KernelSetArgumentValue(k, 4, sizeof(nt), &nt);
    g_ze.KernelSetArgumentValue(k, 5, sizeof(e), &e);
    g_ze.KernelSetArgumentValue(k, 6, sizeof(eps), &eps);
    ze_group_count_t gc = { (uint32_t)n_tok, 1, 1 };
    if (g_ze.CommandListAppendLaunchKernel(g->cl, k, &gc, NULL, 0, NULL) != ZE_RESULT_SUCCESS) return -1;
    return lfm_gpu_barrier(g);
}

int lfm_gpu_vis_bias_gelu_f16(lfm_gpu *g, const float *src, const float *bias,
                              void *dst_f16, int n_tok, int D, int use_erf) {
    if (!g || !g->krn_vis_bias_gelu_f16 || !src || !dst_f16 || n_tok < 1 || D < 1) return -1;
    ze_kernel_handle_t k = g->krn_vis_bias_gelu_f16;
    int32_t nt = n_tok, d = D, ue = use_erf ? 1 : 0;
    g_ze.KernelSetArgumentValue(k, 0, sizeof(void *), &src);
    g_ze.KernelSetArgumentValue(k, 1, sizeof(void *), &bias);
    g_ze.KernelSetArgumentValue(k, 2, sizeof(void *), &dst_f16);
    g_ze.KernelSetArgumentValue(k, 3, sizeof(nt), &nt);
    g_ze.KernelSetArgumentValue(k, 4, sizeof(d), &d);
    g_ze.KernelSetArgumentValue(k, 5, sizeof(ue), &ue);
    ze_group_count_t gc = { (uint32_t)(((size_t)n_tok * D + 63) / 64), 1, 1 };
    if (g_ze.CommandListAppendLaunchKernel(g->cl, k, &gc, NULL, 0, NULL) != ZE_RESULT_SUCCESS) return -1;
    return lfm_gpu_barrier(g);
}

int lfm_gpu_vis_bias_add_res(lfm_gpu *g, float *x, const float *src, const float *bias,
                             int n_tok, int E) {
    if (!g || !g->krn_vis_bias_add_res || !x || !src || n_tok < 1 || E < 1) return -1;
    ze_kernel_handle_t k = g->krn_vis_bias_add_res;
    int32_t nt = n_tok, e = E;
    g_ze.KernelSetArgumentValue(k, 0, sizeof(void *), &x);
    g_ze.KernelSetArgumentValue(k, 1, sizeof(void *), &src);
    g_ze.KernelSetArgumentValue(k, 2, sizeof(void *), &bias);
    g_ze.KernelSetArgumentValue(k, 3, sizeof(nt), &nt);
    g_ze.KernelSetArgumentValue(k, 4, sizeof(e), &e);
    ze_group_count_t gc = { (uint32_t)(((size_t)n_tok * E + 63) / 64), 1, 1 };
    if (g_ze.CommandListAppendLaunchKernel(g->cl, k, &gc, NULL, 0, NULL) != ZE_RESULT_SUCCESS) return -1;
    return lfm_gpu_barrier(g);
}

int lfm_gpu_vis_add_bias_f32(lfm_gpu *g, float *dst, const float *bias, int n_tok, int D) {
    if (!g || !g->krn_vis_add_bias_f32 || !dst || !bias || n_tok < 1 || D < 1) return -1;
    ze_kernel_handle_t k = g->krn_vis_add_bias_f32;
    int32_t nt = n_tok, d = D;
    g_ze.KernelSetArgumentValue(k, 0, sizeof(void *), &dst);
    g_ze.KernelSetArgumentValue(k, 1, sizeof(void *), &bias);
    g_ze.KernelSetArgumentValue(k, 2, sizeof(nt), &nt);
    g_ze.KernelSetArgumentValue(k, 3, sizeof(d), &d);
    ze_group_count_t gc = { (uint32_t)(((size_t)n_tok * D + 63) / 64), 1, 1 };
    if (g_ze.CommandListAppendLaunchKernel(g->cl, k, &gc, NULL, 0, NULL) != ZE_RESULT_SUCCESS) return -1;
    return lfm_gpu_barrier(g);
}

int lfm_gpu_vis_qkv_prep_rope(lfm_gpu *g, const float *qkv_in, const float *qkv_b,
                              float *q, float *k, float *v,
                              const float *q_norm, const float *k_norm,
                              int np, int wp, int H, int KV, int D, float eps, int is_fused) {
    if (!g || !g->krn_vis_qkv_prep_rope || !q || !k || np < 1 || wp < 1 || H < 1 || KV < 1 || D < 1 || D > 128)
        return -1;
    ze_kernel_handle_t krn = g->krn_vis_qkv_prep_rope;
    int32_t a_np = np, a_wp = wp, a_H = H, a_KV = KV, a_D = D, a_f = is_fused ? 1 : 0;
    g_ze.KernelSetArgumentValue(krn, 0, sizeof(void *), &qkv_in);
    g_ze.KernelSetArgumentValue(krn, 1, sizeof(void *), &qkv_b);
    g_ze.KernelSetArgumentValue(krn, 2, sizeof(void *), &q);
    g_ze.KernelSetArgumentValue(krn, 3, sizeof(void *), &k);
    g_ze.KernelSetArgumentValue(krn, 4, sizeof(void *), &v);
    g_ze.KernelSetArgumentValue(krn, 5, sizeof(void *), &q_norm);
    g_ze.KernelSetArgumentValue(krn, 6, sizeof(void *), &k_norm);
    g_ze.KernelSetArgumentValue(krn, 7, sizeof(a_np), &a_np);
    g_ze.KernelSetArgumentValue(krn, 8, sizeof(a_wp), &a_wp);
    g_ze.KernelSetArgumentValue(krn, 9, sizeof(a_H), &a_H);
    g_ze.KernelSetArgumentValue(krn, 10, sizeof(a_KV), &a_KV);
    g_ze.KernelSetArgumentValue(krn, 11, sizeof(a_D), &a_D);
    g_ze.KernelSetArgumentValue(krn, 12, sizeof(eps), &eps);
    g_ze.KernelSetArgumentValue(krn, 13, sizeof(a_f), &a_f);
    ze_group_count_t gc = { (uint32_t)np, (uint32_t)H, 1 };
    if (g_ze.CommandListAppendLaunchKernel(g->cl, krn, &gc, NULL, 0, NULL) != ZE_RESULT_SUCCESS) return -1;
    return lfm_gpu_barrier(g);
}

int lfm_gpu_vis_attn_bidir_f16(lfm_gpu *g, const float *q, const float *k, const float *v,
                               void *out_f16, int np, int H, int KV, int D, float scale) {
    if (!g || !g->krn_vis_attn_bidir_f16 || !q || !k || !v || !out_f16 ||
        np < 1 || H < 1 || KV < 1 || (H % KV) != 0 || D < 1 || D > 128)
        return -1;
    int use_xmx = (g->krn_vis_attn_bidir_xmx_f16 && (D % 16) == 0);
    ze_kernel_handle_t krn = use_xmx ? g->krn_vis_attn_bidir_xmx_f16 : g->krn_vis_attn_bidir_f16;
    int32_t a_np = np, a_H = H, a_KV = KV, a_D = D;
    g_ze.KernelSetArgumentValue(krn, 0, sizeof(void *), &q);
    g_ze.KernelSetArgumentValue(krn, 1, sizeof(void *), &k);
    g_ze.KernelSetArgumentValue(krn, 2, sizeof(void *), &v);
    g_ze.KernelSetArgumentValue(krn, 3, sizeof(void *), &out_f16);
    g_ze.KernelSetArgumentValue(krn, 4, sizeof(a_np), &a_np);
    g_ze.KernelSetArgumentValue(krn, 5, sizeof(a_H), &a_H);
    g_ze.KernelSetArgumentValue(krn, 6, sizeof(a_KV), &a_KV);
    g_ze.KernelSetArgumentValue(krn, 7, sizeof(a_D), &a_D);
    g_ze.KernelSetArgumentValue(krn, 8, sizeof(scale), &scale);
    ze_group_count_t gc = { (uint32_t)(use_xmx ? (np + 63) / 64 : (np + 7) / 8), (uint32_t)H, 1 };
    if (g_ze.CommandListAppendLaunchKernel(g->cl, krn, &gc, NULL, 0, NULL) != ZE_RESULT_SUCCESS) return -1;
    return lfm_gpu_barrier(g);
}

int lfm_gpu_vis_conv2d_spatial_f16(lfm_gpu *g, const float *in, const float *w,
                                   void *out_f16, int hp, int wp, int E) {
    if (!g || !g->krn_vis_conv2d_spatial_f16 || !in || !w || !out_f16 || hp < 1 || wp < 1 || E < 1)
        return -1;
    ze_kernel_handle_t krn = g->krn_vis_conv2d_spatial_f16;
    int32_t a_hp = hp, a_wp = wp, a_E = E;
    g_ze.KernelSetArgumentValue(krn, 0, sizeof(void *), &in);
    g_ze.KernelSetArgumentValue(krn, 1, sizeof(void *), &w);
    g_ze.KernelSetArgumentValue(krn, 2, sizeof(void *), &out_f16);
    g_ze.KernelSetArgumentValue(krn, 3, sizeof(a_hp), &a_hp);
    g_ze.KernelSetArgumentValue(krn, 4, sizeof(a_wp), &a_wp);
    g_ze.KernelSetArgumentValue(krn, 5, sizeof(a_E), &a_E);
    ze_group_count_t gc = { (uint32_t)(((size_t)hp * wp * E + 63) / 64), 1, 1 };
    if (g_ze.CommandListAppendLaunchKernel(g->cl, krn, &gc, NULL, 0, NULL) != ZE_RESULT_SUCCESS) return -1;
    return lfm_gpu_barrier(g);
}

int lfm_gpu_vis_merge_norm_f16(lfm_gpu *g, const float *x, const float *norm_w, const float *norm_b,
                               void *out_f16, int hp, int wp, int E, int ms, float eps) {
    if (!g || !g->krn_vis_merge_norm_f16 || !x || !norm_w || !norm_b || !out_f16 ||
        hp < 1 || wp < 1 || E < 1 || ms < 1)
        return -1;
    ze_kernel_handle_t krn = g->krn_vis_merge_norm_f16;
    int32_t a_hp = hp, a_wp = wp, a_E = E, a_ms = ms;
    g_ze.KernelSetArgumentValue(krn, 0, sizeof(void *), &x);
    g_ze.KernelSetArgumentValue(krn, 1, sizeof(void *), &norm_w);
    g_ze.KernelSetArgumentValue(krn, 2, sizeof(void *), &norm_b);
    g_ze.KernelSetArgumentValue(krn, 3, sizeof(void *), &out_f16);
    g_ze.KernelSetArgumentValue(krn, 4, sizeof(a_hp), &a_hp);
    g_ze.KernelSetArgumentValue(krn, 5, sizeof(a_wp), &a_wp);
    g_ze.KernelSetArgumentValue(krn, 6, sizeof(a_E), &a_E);
    g_ze.KernelSetArgumentValue(krn, 7, sizeof(a_ms), &a_ms);
    g_ze.KernelSetArgumentValue(krn, 8, sizeof(eps), &eps);
    ze_group_count_t gc = { (uint32_t)((size_t)hp * wp), 1, 1 };
    if (g_ze.CommandListAppendLaunchKernel(g->cl, krn, &gc, NULL, 0, NULL) != ZE_RESULT_SUCCESS) return -1;
    return lfm_gpu_barrier(g);
}

#else /* !LFMX_HAVE_GPU */

int lfm_gpu_available(void) { return 0; }
void *lfm_gpu_alloc_host(size_t size, size_t align, int *is_gpu) {
    if (is_gpu) *is_gpu = 0;
    void *p = NULL;
    size_t sz = size ? size : 64, ca = align < 64 ? 64 : align;
    if (posix_memalign(&p, ca, sz)) return NULL;
    if (ca >= (2u << 20)) madvise(p, sz, MADV_HUGEPAGE);
    return p;
}
void lfm_gpu_free_host(void *ptr, int is_gpu) { (void)is_gpu; free(ptr); }
lfm_gpu *lfm_gpu_new(void) { return NULL; }
void lfm_gpu_free(lfm_gpu *g) { (void)g; }
int lfm_gpu_mm(lfm_gpu *g, const mm_task *tasks, int n_tasks,
               const block_q8 *qa, int qstride, int n_tok) {
    (void)g; (void)tasks; (void)n_tasks; (void)qa; (void)qstride; (void)n_tok;
    return -1;
}
int lfm_gpu_sync(lfm_gpu *g) { (void)g; return -1; }
int lfm_gpu_sync_cb(lfm_gpu *g, void (*cb)(void *user, int cur_layer, int n_layers), void *user,
                    const volatile sig_atomic_t *abort_flag) {
    (void)g; (void)cb; (void)user; (void)abort_flag;
    return -1;
}
int lfm_gpu_barrier(lfm_gpu *g) { (void)g; return -1; }
void lfm_gpu_moe_signal(lfm_gpu *g, int slot) { (void)g; (void)slot; }
int lfm_gpu_moe_wait(lfm_gpu *g, int slot) { (void)g; (void)slot; return -1; }
int lfm_gpu_mm_async(lfm_gpu *g, const mm_task *tasks, int n_tasks,
                     const block_q8 *qa, int qstride, int n_tok) {
    (void)g; (void)tasks; (void)n_tasks; (void)qa; (void)qstride; (void)n_tok;
    return -1;
}
int lfm_gpu_gemm_q4_gate_up_act_async(lfm_gpu *g,
                                      const void *wqs_gate, const void *wd_gate,
                                      const void *wqs_up,   const void *wd_up,
                                      const block_q8 *qa, int qstride,
                                      block_q8 *qa_out, int qstride_out,
                                      int n_tok, int K, int FF, int act_type) {
    (void)g; (void)wqs_gate; (void)wd_gate; (void)wqs_up; (void)wd_up;
    (void)qa; (void)qstride; (void)qa_out; (void)qstride_out; (void)n_tok; (void)K; (void)FF; (void)act_type;
    return -1;
}
int lfm_gpu_head_norm_quant(lfm_gpu *g, const float *x, int ldx, const float *w,
                            block_q8 *qa, float *hidden, int n_tok, int E, float eps) {
    (void)g; (void)x; (void)ldx; (void)w; (void)qa; (void)hidden; (void)n_tok; (void)E; (void)eps;
    return -1;
}
int lfm_gpu_gemv_q6_k_q8(lfm_gpu *g, const qmat *m, const block_q8 *qa, float *y) {
    (void)g; (void)m; (void)qa; (void)y;
    return -1;
}
int lfm_gpu_softcap(lfm_gpu *g, float *logits, int n_tok, int vocab, float softcap) {
    (void)g; (void)logits; (void)n_tok; (void)vocab; (void)softcap;
    return -1;
}
int lfm_gpu_rmsnorm_quant(lfm_gpu *g, const float *x, int ldx, const float *w,
                          block_q8 *qa, int qstride, int n_tok, int E, float eps) {
    (void)g; (void)x; (void)ldx; (void)w; (void)qa; (void)qstride; (void)n_tok; (void)E; (void)eps;
    return -1;
}
int lfm_gpu_silu_mul_quant(lfm_gpu *g, const float *gate, int ld_gate, const float *up, int ld_up,
                           block_q8 *qa, int qstride, int n_tok, int FF) {
    (void)g; (void)gate; (void)ld_gate; (void)up; (void)ld_up; (void)qa; (void)qstride; (void)n_tok; (void)FF;
    return -1;
}
int lfm_gpu_act_mul_quant(lfm_gpu *g, const float *gate, int ld_gate, const float *up, int ld_up,
                          block_q8 *qa, int qstride, int n_tok, int FF, int act_type) {
    (void)g; (void)gate; (void)ld_gate; (void)up; (void)ld_up; (void)qa; (void)qstride; (void)n_tok; (void)FF; (void)act_type;
    return -1;
}
int lfm_gpu_postnorm_res_scale(lfm_gpu *g, float *x, int ldx, const float *res, int ld_res,
                               const float *w, int n_tok, int E, float eps, float out_scale) {
    (void)g; (void)x; (void)ldx; (void)res; (void)ld_res; (void)w; (void)n_tok; (void)E; (void)eps; (void)out_scale;
    return -1;
}
int lfm_gpu_postnorm_res(lfm_gpu *g, float *x, int ldx, const float *res, int ld_res,
                         const float *w, int n_tok, int E, float eps) {
    (void)g; (void)x; (void)ldx; (void)res; (void)ld_res; (void)w; (void)n_tok; (void)E; (void)eps;
    return -1;
}
int lfm_gpu_fused_add_rmsnorm_q8(lfm_gpu *g, float *x, int ldx, const float *res, int ld_res,
                                 const float *post_w, const float *next_w,
                                 block_q8 *qa, int qstride, int n_tok, int E, float eps, float out_scale) {
    (void)g; (void)x; (void)ldx; (void)res; (void)ld_res; (void)post_w; (void)next_w;
    (void)qa; (void)qstride; (void)n_tok; (void)E; (void)eps; (void)out_scale;
    return -1;
}
int lfm_gpu_quant(lfm_gpu *g, const float *src, int ld_src,
                  block_q8 *qa, int qstride, int n_tok, int K) {
    (void)g; (void)src; (void)ld_src; (void)qa; (void)qstride; (void)n_tok; (void)K;
    return -1;
}
int lfm_gpu_short_conv(lfm_gpu *g, const float *in, int ld_in, void *out, int ld_out,
                       float *conv_state, const float *conv_w, int n_tok, int E, int K) {
    (void)g; (void)in; (void)ld_in; (void)out; (void)ld_out; (void)conv_state; (void)conv_w; (void)n_tok; (void)E; (void)K;
    return -1;
}
int lfm_gpu_short_conv_f32(lfm_gpu *g, const float *in, int ld_in, float *out, int ld_out,
                           float *conv_state, const float *conv_w, int n_tok, int E, int K) {
    (void)g; (void)in; (void)ld_in; (void)out; (void)ld_out; (void)conv_state; (void)conv_w; (void)n_tok; (void)E; (void)K;
    return -1;
}
int lfm_gpu_attn_qk_prep_rope(lfm_gpu *g, float *q, int ld_q, float *k, int ld_k,
                              const float *v, int ld_v, const float *q_norm, const float *k_norm,
                              const float *ifreq, void *kc, void *vc,
                              int pos0, int win, int cap_a,
                              int n_tok, int H, int KV, int D, float eps, int v_norm, int r_dim) {
    (void)g; (void)q; (void)ld_q; (void)k; (void)ld_k; (void)v; (void)ld_v; (void)q_norm; (void)k_norm;
    (void)ifreq; (void)kc; (void)vc; (void)pos0; (void)win; (void)cap_a; (void)n_tok; (void)H; (void)KV;
    (void)D; (void)eps; (void)v_norm; (void)r_dim;
    return -1;
}
int lfm_gpu_attn_qk_prep_ex(lfm_gpu *g, float *q, int ld_q, float *k, int ld_k,
                            const float *v, int ld_v, const float *q_norm, const float *k_norm,
                            const float *ifreq, void *kc, void *vc,
                            int pos0, int win, int cap_a,
                            int n_tok, int H, int KV, int D, float eps, int v_norm) {
    (void)g; (void)q; (void)ld_q; (void)k; (void)ld_k; (void)v; (void)ld_v; (void)q_norm; (void)k_norm;
    (void)ifreq; (void)kc; (void)vc; (void)pos0; (void)win; (void)cap_a; (void)n_tok; (void)H; (void)KV; (void)D; (void)eps; (void)v_norm;
    return -1;
}
int lfm_gpu_attn_qk_prep(lfm_gpu *g, float *q, int ld_q, float *k, int ld_k,
                         const float *v, int ld_v, const float *q_norm, const float *k_norm,
                         const float *ifreq, void *kc, void *vc,
                         int pos0, int win, int cap_a,
                         int n_tok, int H, int KV, int D, float eps) {
    (void)g; (void)q; (void)ld_q; (void)k; (void)ld_k; (void)v; (void)ld_v; (void)q_norm; (void)k_norm;
    (void)ifreq; (void)kc; (void)vc; (void)pos0; (void)win; (void)cap_a; (void)n_tok; (void)H; (void)KV; (void)D; (void)eps;
    return -1;
}
int lfm_gpu_attn_flash_q8(lfm_gpu *g, const float *q, int ld_q,
                          const void *kc, const void *vc,
                          const float *gate, int ld_gate,
                          float *out, int ld_out, void *out_f16,
                          void *out_q8, int qstride,
                          int pos0, int win, int cap_a, float scale,
                          int n_tok, int H, int KV, int D) {
    (void)g; (void)q; (void)ld_q; (void)kc; (void)vc; (void)gate; (void)ld_gate; (void)out; (void)ld_out; (void)out_f16;
    (void)out_q8; (void)qstride; (void)pos0; (void)win; (void)cap_a; (void)scale; (void)n_tok; (void)H; (void)KV; (void)D;
    return -1;
}
int lfm_gpu_attn_flash(lfm_gpu *g, const float *q, int ld_q,
                       const void *kc, const void *vc,
                       const float *gate, int ld_gate,
                       float *out, int ld_out, void *out_f16,
                       int pos0, int win, int cap_a, float scale,
                       int n_tok, int H, int KV, int D) {
    (void)g; (void)q; (void)ld_q; (void)kc; (void)vc; (void)gate; (void)ld_gate; (void)out; (void)ld_out; (void)out_f16;
    (void)pos0; (void)win; (void)cap_a; (void)scale; (void)n_tok; (void)H; (void)KV; (void)D;
    return -1;
}
int lfm_gpu_mm_f16_async(lfm_gpu *g, const mm_task *tasks, int n_tasks,
                         const void *ha, int ld_ha, int n_tok) {
    (void)g; (void)tasks; (void)n_tasks; (void)ha; (void)ld_ha; (void)n_tok;
    return -1;
}
int lfm_gpu_mm_f16(lfm_gpu *g, const mm_task *tasks, int n_tasks,
                   const void *ha, int ld_ha, int n_tok) {
    (void)g; (void)tasks; (void)n_tasks; (void)ha; (void)ld_ha; (void)n_tok;
    return -1;
}
int lfm_gpu_mm_q_f16_async(lfm_gpu *g, const mm_task *tasks, int n_tasks,
                           const void *ha, int ld_ha, int n_tok) {
    (void)g; (void)tasks; (void)n_tasks; (void)ha; (void)ld_ha; (void)n_tok;
    return -1;
}
int lfm_gpu_mm_q_f16_nobarrier_async(lfm_gpu *g, const mm_task *tasks, int n_tasks,
                                     const void *ha, int ld_ha, int n_tok) {
    (void)g; (void)tasks; (void)n_tasks; (void)ha; (void)ld_ha; (void)n_tok;
    return -1;
}
int lfm_gpu_mm_q_f16(lfm_gpu *g, const mm_task *tasks, int n_tasks,
                     const void *ha, int ld_ha, int n_tok) {
    (void)g; (void)tasks; (void)n_tasks; (void)ha; (void)ld_ha; (void)n_tok;
    return -1;
}
int lfm_gpu_gu_2d_enabled(const lfm_gpu *g) { (void)g; return 0; }
void lfm_gpu_set_gu_2d(lfm_gpu *g, int mode) { (void)g; (void)mode; }
int lfm_gpu_mm_q4_f16_gate_up_act_async(lfm_gpu *g, const qmat *gate, const qmat *up,
                                        const void *ha, int ld_ha,
                                        void *dst_f16, int ld_dst, int n_tok, int act_type) {
    (void)g; (void)gate; (void)up; (void)ha; (void)ld_ha; (void)dst_f16; (void)ld_dst; (void)n_tok; (void)act_type;
    return -1;
}
int lfm_gpu_mm_q_f32_async(lfm_gpu *g, const mm_task *tasks, int n_tasks,
                           const float *fa, int ld_fa, int n_tok) {
    (void)g; (void)tasks; (void)n_tasks; (void)fa; (void)ld_fa; (void)n_tok;
    return -1;
}
int lfm_gpu_mm_q_f32(lfm_gpu *g, const mm_task *tasks, int n_tasks,
                     const float *fa, int ld_fa, int n_tok) {
    (void)g; (void)tasks; (void)n_tasks; (void)fa; (void)ld_fa; (void)n_tok;
    return -1;
}
int lfm_gpu_mm_q4_f32_gate_up_act_async(lfm_gpu *g, const qmat *gate, const qmat *up,
                                        const float *fa, int ld_fa,
                                        float *dst_f32, int ld_dst, int n_tok, int act_type) {
    (void)g; (void)gate; (void)up; (void)fa; (void)ld_fa; (void)dst_f32; (void)ld_dst; (void)n_tok; (void)act_type;
    return -1;
}
int lfm_gpu_rmsnorm_f32(lfm_gpu *g, const float *x, int ldx, const float *w,
                        float *dst, int ld_dst, int n_tok, int E, float eps) {
    (void)g; (void)x; (void)ldx; (void)w; (void)dst; (void)ld_dst; (void)n_tok; (void)E; (void)eps;
    return -1;
}
int lfm_gpu_fused_add_rmsnorm_scale_f32(lfm_gpu *g, float *x, int ldx,
                                        const float *res, int ld_res,
                                        const float *post_w, const float *next_w,
                                        float *dst, int ld_dst, int n_tok, int E, float eps, float out_scale) {
    (void)g; (void)x; (void)ldx; (void)res; (void)ld_res; (void)post_w; (void)next_w;
    (void)dst; (void)ld_dst; (void)n_tok; (void)E; (void)eps; (void)out_scale;
    return -1;
}
int lfm_gpu_fused_add_rmsnorm_f32(lfm_gpu *g, float *x, int ldx,
                                  const float *res, int ld_res,
                                  const float *post_w, const float *next_w,
                                  float *dst, int ld_dst, int n_tok, int E, float eps) {
    (void)g; (void)x; (void)ldx; (void)res; (void)ld_res; (void)post_w; (void)next_w;
    (void)dst; (void)ld_dst; (void)n_tok; (void)E; (void)eps;
    return -1;
}
int lfm_gpu_act_mul_f32(lfm_gpu *g, const float *gate, int ld_gate, const float *up, int ld_up,
                        float *dst, int ld_dst, int n_tok, int FF, int act_type) {
    (void)g; (void)gate; (void)ld_gate; (void)up; (void)ld_up; (void)dst; (void)ld_dst; (void)n_tok; (void)FF; (void)act_type;
    return -1;
}
int lfm_gpu_gdn_prep_alpha_beta_f32(lfm_gpu *g, const float *fa, int ld_fa,
                                    const float *alpha_w, const float *beta_w,
                                    const float *ssm_dt, const float *ssm_a,
                                    float *decay_out, float *beta_out,
                                    int n_tok, int E, int H_v) {
    (void)g; (void)fa; (void)ld_fa; (void)alpha_w; (void)beta_w; (void)ssm_dt; (void)ssm_a;
    (void)decay_out; (void)beta_out; (void)n_tok; (void)E; (void)H_v;
    return -1;
}
int lfm_gpu_rmsnorm_f16(lfm_gpu *g, const float *x, int ldx, const float *w,
                        void *dst, int ld_dst, int n_tok, int E, float eps) {
    (void)g; (void)x; (void)ldx; (void)w; (void)dst; (void)ld_dst; (void)n_tok; (void)E; (void)eps;
    return -1;
}
int lfm_gpu_fused_add_rmsnorm_scale_f16(lfm_gpu *g, float *x, int ldx,
                                        const float *res, int ld_res,
                                        const float *post_w, const float *next_w,
                                        void *dst, int ld_dst, int n_tok, int E, float eps, float out_scale) {
    (void)g; (void)x; (void)ldx; (void)res; (void)ld_res; (void)post_w; (void)next_w;
    (void)dst; (void)ld_dst; (void)n_tok; (void)E; (void)eps; (void)out_scale;
    return -1;
}
int lfm_gpu_fused_add_rmsnorm_f16(lfm_gpu *g, float *x, int ldx,
                                  const float *res, int ld_res,
                                  const float *post_w, const float *next_w,
                                  void *dst, int ld_dst, int n_tok, int E, float eps) {
    (void)g; (void)x; (void)ldx; (void)res; (void)ld_res; (void)post_w; (void)next_w;
    (void)dst; (void)ld_dst; (void)n_tok; (void)E; (void)eps;
    return -1;
}
int lfm_gpu_silu_mul_f16(lfm_gpu *g, const float *gate, int ld_gate, const float *up, int ld_up,
                         void *dst, int ld_dst, int n_tok, int FF) {
    (void)g; (void)gate; (void)ld_gate; (void)up; (void)ld_up; (void)dst; (void)ld_dst; (void)n_tok; (void)FF;
    return -1;
}
int lfm_gpu_act_mul_f16(lfm_gpu *g, const float *gate, int ld_gate, const float *up, int ld_up,
                        void *dst, int ld_dst, int n_tok, int FF, int act_type) {
    (void)g; (void)gate; (void)ld_gate; (void)up; (void)ld_up; (void)dst; (void)ld_dst; (void)n_tok; (void)FF; (void)act_type;
    return -1;
}
int lfm_gpu_gemm_gate_up_silu_f16_async(lfm_gpu *g, const void *ha, int ld_ha,
                                       const void *b_gate, const void *b_up,
                                       void *dst, int ld_dst, int n_tok, int K, int FF) {
    (void)g; (void)ha; (void)ld_ha; (void)b_gate; (void)b_up; (void)dst; (void)ld_dst; (void)n_tok; (void)K; (void)FF;
    return -1;
}
int lfm_gpu_gemm_gate_up_act_f16_async(lfm_gpu *g, const void *ha, int ld_ha,
                                      const void *b_gate, const void *b_up,
                                      void *dst, int ld_dst, int n_tok, int K, int FF, int act_type) {
    (void)g; (void)ha; (void)ld_ha; (void)b_gate; (void)b_up; (void)dst; (void)ld_dst; (void)n_tok; (void)K; (void)FF; (void)act_type;
    return -1;
}
int lfm_gpu_quant_f16(lfm_gpu *g, const float *src, int ld_src,
                      void *dst, int ld_dst, int n_tok, int K) {
    (void)g; (void)src; (void)ld_src; (void)dst; (void)ld_dst; (void)n_tok; (void)K;
    return -1;
}
int lfm_gpu_split_q_gate(lfm_gpu *g, const float *src, int ld_src, float *dst, int ld_dst,
                         int n_tok, int H, int D) {
    (void)g; (void)src; (void)ld_src; (void)dst; (void)ld_dst; (void)n_tok; (void)H; (void)D;
    return -1;
}
int lfm_gpu_gdn_prep_alpha_beta(lfm_gpu *g, const void *ha, int ld_ha,
                                const float *alpha_w, const float *beta_w,
                                const float *ssm_dt, const float *ssm_a,
                                float *decay_out, float *beta_out,
                                int n_tok, int E, int H_v) {
    (void)g; (void)ha; (void)ld_ha; (void)alpha_w; (void)beta_w; (void)ssm_dt; (void)ssm_a;
    (void)decay_out; (void)beta_out; (void)n_tok; (void)E; (void)H_v;
    return -1;
}
int lfm_gpu_gdn_prep_alpha_beta_q8(lfm_gpu *g, const block_q8 *qa, int qstride,
                                   const float *alpha_w, const float *beta_w,
                                   const float *ssm_dt, const float *ssm_a,
                                   float *decay_out, float *beta_out,
                                   int n_tok, int E, int H_v) {
    (void)g; (void)qa; (void)qstride; (void)alpha_w; (void)beta_w; (void)ssm_dt; (void)ssm_a;
    (void)decay_out; (void)beta_out; (void)n_tok; (void)E; (void)H_v;
    return -1;
}
int lfm_gpu_gdn_prep_beta_alpha_proj(lfm_gpu *g, const float *ba,
                                     const float *ssm_dt, const float *ssm_a,
                                     float *decay_out, float *beta_out,
                                     int n_tok, int H_v) {
    (void)g; (void)ba; (void)ssm_dt; (void)ssm_a; (void)decay_out; (void)beta_out; (void)n_tok; (void)H_v;
    return -1;
}
int lfm_gpu_gdn_conv_silu(lfm_gpu *g, float *qkv, int ld_qkv,
                          float *conv_state, const float *conv_wt,
                          int n_tok, int C, int K) {
    (void)g; (void)qkv; (void)ld_qkv; (void)conv_state; (void)conv_wt; (void)n_tok; (void)C; (void)K;
    return -1;
}
int lfm_gpu_gdn_l2_norm_qk(lfm_gpu *g, float *qkv, int ld_qkv,
                           int n_tok, int H_k, int S, float eps, float q_scale) {
    (void)g; (void)qkv; (void)ld_qkv; (void)n_tok; (void)H_k; (void)S; (void)eps; (void)q_scale;
    return -1;
}
int lfm_gpu_gdn_recurrence(lfm_gpu *g, const float *q_in, int ld_q,
                           const float *k_in, int ld_k,
                           const float *v_in, int ld_v,
                           const float *decay, const float *beta,
                           float *state, float *out, int ld_out,
                           int n_tok, int H_k, int H_v, int S) {
    (void)g; (void)q_in; (void)ld_q; (void)k_in; (void)ld_k; (void)v_in; (void)ld_v;
    (void)decay; (void)beta; (void)state; (void)out; (void)ld_out; (void)n_tok; (void)H_k; (void)H_v; (void)S;
    return -1;
}
int lfm_gpu_gdn_norm_gate_ex(lfm_gpu *g, const float *o, int ld_o,
                             const float *z, int ld_z, const float *nw,
                             void *ha, int ld_ha, float *out_f32, int ld_f32,
                             block_q8 *qa_out, int qstride,
                             int n_tok, int H_v, int S, float eps, int use_sigmoid) {
    (void)g; (void)o; (void)ld_o; (void)z; (void)ld_z; (void)nw; (void)ha; (void)ld_ha;
    (void)out_f32; (void)ld_f32; (void)qa_out; (void)qstride; (void)n_tok; (void)H_v; (void)S; (void)eps; (void)use_sigmoid;
    return -1;
}
int lfm_gpu_gdn_norm_gate(lfm_gpu *g, const float *o, int ld_o,
                          const float *z, int ld_z, const float *nw,
                          void *ha, int ld_ha, float *out_f32, int ld_f32,
                          block_q8 *qa_out, int qstride,
                          int n_tok, int H_v, int S, float eps) {
    (void)g; (void)o; (void)ld_o; (void)z; (void)ld_z; (void)nw; (void)ha; (void)ld_ha;
    (void)out_f32; (void)ld_f32; (void)qa_out; (void)qstride; (void)n_tok; (void)H_v; (void)S; (void)eps;
    return -1;
}
int lfm_gpu_rmsnorm_f16_had128_q8(lfm_gpu *g, const float *x, int ldx,
                                  const float *w, void *ha, int ld_ha,
                                  block_q8 *dst_qa, int qstride, const int8_t *sign,
                                  int n_tok, int E, float eps) {
    (void)g; (void)x; (void)ldx; (void)w; (void)ha; (void)ld_ha; (void)dst_qa;
    (void)qstride; (void)sign; (void)n_tok; (void)E; (void)eps;
    return -1;
}
int lfm_gpu_fused_add_rmsnorm_scale_f16_had128_q8(lfm_gpu *g, float *x, int ldx,
                                                  const float *res, int ld_res,
                                                  const float *post_w, const float *next_w,
                                                  void *ha, int ld_ha,
                                                  block_q8 *dst_qa, int qstride, const int8_t *sign,
                                                  int n_tok, int E, float eps, float out_scale) {
    (void)g; (void)x; (void)ldx; (void)res; (void)ld_res; (void)post_w; (void)next_w;
    (void)ha; (void)ld_ha; (void)dst_qa; (void)qstride; (void)sign; (void)n_tok; (void)E;
    (void)eps; (void)out_scale;
    return -1;
}
int lfm_gpu_gdn_norm_gate_had128_q8(lfm_gpu *g, const float *o, int ld_o,
                                    const float *z, int ld_z, const float *nw,
                                    block_q8 *dst_qa, int qstride, const int8_t *sign,
                                    int n_tok, int H_v, int nk, int rep, float eps) {
    (void)g; (void)o; (void)ld_o; (void)z; (void)ld_z; (void)nw; (void)dst_qa;
    (void)qstride; (void)sign; (void)n_tok; (void)H_v; (void)nk; (void)rep; (void)eps;
    return -1;
}
int lfm_gpu_mm_ptq1_0_q8_gate_up_silu_had128_async(lfm_gpu *g, const qmat *gate, const qmat *up,
                                                   const block_q8 *qa, int qstride_in,
                                                   block_q8 *dst_qa, int qstride_out,
                                                   const int8_t *sign, int n_tok, int act_type) {
    (void)g; (void)gate; (void)up; (void)qa; (void)qstride_in; (void)dst_qa;
    (void)qstride_out; (void)sign; (void)n_tok; (void)act_type;
    return -1;
}
void lfm_gpu_events_reset(lfm_gpu *g, int n) { (void)g; (void)n; }
void lfm_gpu_signal_layer(lfm_gpu *g, int layer) { (void)g; (void)layer; }
int  lfm_gpu_completed_layers(lfm_gpu *g, int n) { (void)g; (void)n; return 0; }
int lfm_gpu_copy_f32(lfm_gpu *g, float *dst, const float *src, size_t count) {
    (void)g; (void)dst; (void)src; (void)count; return -1;
}
int lfm_gpu_add_f32(lfm_gpu *g, float *dst, const float *a, const float *b, size_t count) {
    (void)g; (void)dst; (void)a; (void)b; (void)count; return -1;
}
int lfm_gpu_ink_mix(lfm_gpu *g, const float *blocks_base, int n_blocks, const float *cur,
                    const float *query, int n_q, float *out, int n_tok, int E) {
    (void)g; (void)blocks_base; (void)n_blocks; (void)cur; (void)query; (void)n_q; (void)out; (void)n_tok; (void)E;
    return -1;
}
int lfm_gpu_ink_control(lfm_gpu *g, const float *cur, const float *msg,
                        const float *w_down, const float *w_gain, const float *w_fgt,
                        float *out, float *gate_tmp, float *gf_tmp,
                        int n_tok, int E, int rank) {
    (void)g; (void)cur; (void)msg; (void)w_down; (void)w_gain; (void)w_fgt;
    (void)out; (void)gate_tmp; (void)gf_tmp; (void)n_tok; (void)E; (void)rank;
    return -1;
}
int lfm_gpu_ink_convolve(lfm_gpu *g, float *cur, int C, const float *weight, const float *dynamic,
                         int n_heads, float *state, int sconv_stride, int ch_off, int n_tok, int K,
                         float *snaps, size_t snap_stride, size_t snap_layer_off) {
    (void)g; (void)cur; (void)C; (void)weight; (void)dynamic; (void)n_heads;
    (void)state; (void)sconv_stride; (void)ch_off; (void)n_tok; (void)K;
    (void)snaps; (void)snap_stride; (void)snap_layer_off;
    return -1;
}
int lfm_gpu_ink_clip_tau(lfm_gpu *g, float *cur, int dim, int n_heads, const float *scale,
                         float threshold, int apply_tau, int pos0, float alpha, float inv_floor, int n_tok) {
    (void)g; (void)cur; (void)dim; (void)n_heads; (void)scale; (void)threshold;
    (void)apply_tau; (void)pos0; (void)alpha; (void)inv_floor; (void)n_tok;
    return -1;
}
int lfm_gpu_ink_kv_store_f16(lfm_gpu *g, const float *k, float *v, void *kc, void *vc,
                             int pos0, int win, int cap_a, float eps, int n_tok, int KV, int D) {
    (void)g; (void)k; (void)v; (void)kc; (void)vc; (void)pos0; (void)win;
    (void)cap_a; (void)eps; (void)n_tok; (void)KV; (void)D;
    return -1;
}
int lfm_gpu_ink_rel_table(lfm_gpu *g, const float *r, const float *rel_bias, const float *sinks,
                          float *table_tmp, int pos0, int n_tok, int H, int n_rel, int n_ext) {
    (void)g; (void)r; (void)rel_bias; (void)sinks; (void)table_tmp;
    (void)pos0; (void)n_tok; (void)H; (void)n_rel; (void)n_ext;
    return -1;
}
int lfm_gpu_ink_attn_flash(lfm_gpu *g, const float *q, int ld_q, const void *kc, const void *vc,
                           const float *table_tmp, int n_ext, const float *sinks,
                           const float *gate, int ld_gate, float *out, int ld_out, void *out_f16,
                           int pos0, int win, int cap_a, float scale,
                           int n_tok, int H, int KV, int D) {
    (void)g; (void)q; (void)ld_q; (void)kc; (void)vc; (void)table_tmp; (void)n_ext;
    (void)sinks; (void)gate; (void)ld_gate; (void)out; (void)ld_out; (void)out_f16;
    (void)pos0; (void)win; (void)cap_a; (void)scale; (void)n_tok; (void)H; (void)KV; (void)D;
    return -1;
}
int lfm_gpu_ink_situ_f16(lfm_gpu *g, const float *gu, void *dst_f16,
                         const float *pair_scales, int n_pairs, int FF,
                         float beta, float linear_beta) {
    (void)g; (void)gu; (void)dst_f16; (void)pair_scales; (void)n_pairs; (void)FF; (void)beta; (void)linear_beta;
    return -1;
}
int lfm_gpu_ink_moe_scatter_add(lfm_gpu *g, float *moe_out, const float *dn_out,
                                const int32_t *tok_batch_slot, const float *weights,
                                int n_tok, int K, int E, int zero_init) {
    (void)g; (void)moe_out; (void)dn_out; (void)tok_batch_slot; (void)weights;
    (void)n_tok; (void)K; (void)E; (void)zero_init;
    return -1;
}
int lfm_gpu_ink_moe_route_top8(lfm_gpu *g, const float *x_norm, const float *gate_w,
                               const float *exp_b, const float *dn_scale,
                               int32_t *moe_ids, float *scaled_weights,
                               int n_tok, int E, int n_exp, int K, float w_scale) {
    (void)g; (void)x_norm; (void)gate_w; (void)exp_b; (void)dn_scale;
    (void)moe_ids; (void)scaled_weights; (void)n_tok; (void)E; (void)n_exp; (void)K; (void)w_scale;
    return -1;
}
int lfm_gpu_ink_moe_bucket_plan(lfm_gpu *g, const int32_t *moe_ids, const float *gu_scale,
                                int32_t *tok_batch_slot, int32_t *pair_src_tok,
                                float *pair_scales, int32_t *tiles, int32_t *n_tiles_out,
                                int n_pairs, int K, int n_exp, int tile_m) {
    (void)g; (void)moe_ids; (void)gu_scale; (void)tok_batch_slot; (void)pair_src_tok;
    (void)pair_scales; (void)tiles; (void)n_tiles_out; (void)n_pairs; (void)K; (void)n_exp; (void)tile_m;
    return -1;
}
int lfm_gpu_ink_moe_scatter_in_f16(lfm_gpu *g, const float *x_norm, const int32_t *pair_src_tok,
                                   void *moe_in_f16, int E, int n_pairs) {
    (void)g; (void)x_norm; (void)pair_src_tok; (void)moe_in_f16; (void)E; (void)n_pairs;
    return -1;
}
int lfm_gpu_ink_moe_scatter_in_f16_h(lfm_gpu *g, const void *x_f16, const int32_t *pair_src_tok,
                                     void *moe_in_f16, int E, int n_pairs) {
    (void)g; (void)x_f16; (void)pair_src_tok; (void)moe_in_f16; (void)E; (void)n_pairs;
    return -1;
}
int lfm_gpu_mm_q_f16_grouped_async(lfm_gpu *g, int qtype, const void *wqs_base, const void *wd_base,
                                   uint64_t wqs_stride, uint64_t wd_stride, float *y, const void *A,
                                   const int32_t *tiles, const int32_t *n_tiles_ptr, int max_tiles,
                                   int out_rows, int ldy, int in_dim, int tile_m) {
    (void)g; (void)qtype; (void)wqs_base; (void)wd_base; (void)wqs_stride; (void)wd_stride;
    (void)y; (void)A; (void)tiles; (void)n_tiles_ptr; (void)max_tiles;
    (void)out_rows; (void)ldy; (void)in_dim; (void)tile_m;
    return -1;
}
int lfm_gpu_mm_q_f16_grouped(lfm_gpu *g, int qtype, const void *wqs_base, const void *wd_base,
                             uint64_t wqs_stride, uint64_t wd_stride, float *y, const void *A,
                             const int32_t *tiles, const int32_t *n_tiles_ptr, int max_tiles,
                             int out_rows, int ldy, int in_dim, int tile_m) {
    (void)g; (void)qtype; (void)wqs_base; (void)wd_base; (void)wqs_stride; (void)wd_stride;
    (void)y; (void)A; (void)tiles; (void)n_tiles_ptr; (void)max_tiles;
    (void)out_rows; (void)ldy; (void)in_dim; (void)tile_m;
    return -1;
}
int lfm_gpu_mm_iq4_nl_f16_grouped_gu_silu_async(lfm_gpu *g,
                                                const void *g_wqs, const void *g_wd,
                                                const void *u_wqs, const void *u_wd,
                                                uint64_t wqs_stride, uint64_t wd_stride,
                                                void *h_out, const void *A,
                                                const int32_t *tiles, const int32_t *n_tiles_ptr, int max_tiles,
                                                int out_rows, int ldy, int in_dim, int tile_m) {
    (void)g; (void)g_wqs; (void)g_wd; (void)u_wqs; (void)u_wd; (void)wqs_stride; (void)wd_stride;
    (void)h_out; (void)A; (void)tiles; (void)n_tiles_ptr; (void)max_tiles;
    (void)out_rows; (void)ldy; (void)in_dim; (void)tile_m;
    return -1;
}
int lfm_gpu_mm_iq4_nl_f16_grouped_gu_silu(lfm_gpu *g,
                                          const void *g_wqs, const void *g_wd,
                                          const void *u_wqs, const void *u_wd,
                                          uint64_t wqs_stride, uint64_t wd_stride,
                                          void *h_out, const void *A,
                                          const int32_t *tiles, const int32_t *n_tiles_ptr, int max_tiles,
                                          int out_rows, int ldy, int in_dim, int tile_m) {
    (void)g; (void)g_wqs; (void)g_wd; (void)u_wqs; (void)u_wd; (void)wqs_stride; (void)wd_stride;
    (void)h_out; (void)A; (void)tiles; (void)n_tiles_ptr; (void)max_tiles;
    (void)out_rows; (void)ldy; (void)in_dim; (void)tile_m;
    return -1;
}
int lfm_gpu_hadamard_f16(lfm_gpu *g, const void *src, int ld_src, void *dst, int ld_dst,
                         const int8_t *sign, int width, int block_size,
                         int nk, int rep, int hd, int n_tok) {
    (void)g; (void)src; (void)ld_src; (void)dst; (void)ld_dst; (void)sign;
    (void)width; (void)block_size; (void)nk; (void)rep; (void)hd; (void)n_tok;
    return -1;
}
int lfm_gpu_hadamard_f16_q8(lfm_gpu *g, const void *src, int ld_src,
                            block_q8 *dst_qa, int qstride,
                            const int8_t *sign, int width, int block_size,
                            int nk, int rep, int hd, int n_tok) {
    (void)g; (void)src; (void)ld_src; (void)dst_qa; (void)qstride; (void)sign;
    (void)width; (void)block_size; (void)nk; (void)rep; (void)hd; (void)n_tok;
    return -1;
}
int lfm_gpu_hadamard_f32(lfm_gpu *g, const float *src, int ld_src, float *dst, int ld_dst,
                         const int8_t *sign, int width, int block_size,
                         int nk, int rep, int hd, int n_tok) {
    (void)g; (void)src; (void)ld_src; (void)dst; (void)ld_dst; (void)sign;
    (void)width; (void)block_size; (void)nk; (void)rep; (void)hd; (void)n_tok;
    return -1;
}

int lfm_gpu_q4_hc_norm_f16(lfm_gpu *g, const float *res_hc, const float *w_norm,
                           float *xn, void *ha, int n_tok, int E, int hc, float eps) {
    (void)g; (void)res_hc; (void)w_norm; (void)xn; (void)ha; (void)n_tok; (void)E; (void)hc; (void)eps;
    return -1;
}

int lfm_gpu_q4_hc_silu_split_f16(lfm_gpu *g, const float *lo_ij, int ld_lo,
                                 void *ha, float *inject_out,
                                 int n_tok, int lr, int hc, float inv_hc) {
    (void)g; (void)lo_ij; (void)ld_lo; (void)ha; (void)inject_out; (void)n_tok; (void)lr; (void)hc; (void)inv_hc;
    return -1;
}

int lfm_gpu_q4_hc_mix_out(lfm_gpu *g, const float *xn, const float *gate,
                          float *mixed_out, void *ha_out,
                          int n_tok, int E, int hc, float inv_hc) {
    (void)g; (void)xn; (void)gate; (void)mixed_out; (void)ha_out; (void)n_tok; (void)E; (void)hc; (void)inv_hc;
    return -1;
}

int lfm_gpu_q4_hc_combine(lfm_gpu *g, float *res_hc, const float *block_out,
                          const float *inject, int n_tok, int E, int hc) {
    (void)g; (void)res_hc; (void)block_out; (void)inject; (void)n_tok; (void)E; (void)hc;
    return -1;
}

int lfm_gpu_q4_shexp_gate_add(lfm_gpu *g, float *out, const float *cur,
                              const float *gate_inp, const float *sh_out,
                              int n_tok, int E) {
    (void)g; (void)out; (void)cur; (void)gate_inp; (void)sh_out; (void)n_tok; (void)E;
    return -1;
}

int lfm_gpu_q4_qsa_update_kpool(lfm_gpu *g, const float *idx_k,
                                float *k_raw, float *k_pool,
                                const float *w_norm, const float *inv_freq,
                                int pos0, int n_tok, int KP, int ID, int r_dim, float eps) {
    (void)g; (void)idx_k; (void)k_raw; (void)k_pool; (void)w_norm; (void)inv_freq;
    (void)pos0; (void)n_tok; (void)KP; (void)ID; (void)r_dim; (void)eps;
    return -1;
}

int lfm_gpu_vis_layernorm_f16(lfm_gpu *g, const float *x, const float *w, const float *b,
                              void *dst_f16, int n_tok, int E, float eps) {
    (void)g; (void)x; (void)w; (void)b; (void)dst_f16; (void)n_tok; (void)E; (void)eps; return -1;
}
int lfm_gpu_vis_bias_gelu_f16(lfm_gpu *g, const float *src, const float *bias,
                              void *dst_f16, int n_tok, int D, int use_erf) {
    (void)g; (void)src; (void)bias; (void)dst_f16; (void)n_tok; (void)D; (void)use_erf; return -1;
}
int lfm_gpu_vis_bias_add_res(lfm_gpu *g, float *x, const float *src, const float *bias,
                             int n_tok, int E) {
    (void)g; (void)x; (void)src; (void)bias; (void)n_tok; (void)E; return -1;
}
int lfm_gpu_vis_add_bias_f32(lfm_gpu *g, float *dst, const float *bias, int n_tok, int D) {
    (void)g; (void)dst; (void)bias; (void)n_tok; (void)D; return -1;
}
int lfm_gpu_vis_qkv_prep_rope(lfm_gpu *g, const float *qkv_in, const float *qkv_b,
                              float *q, float *k, float *v,
                              const float *q_norm, const float *k_norm,
                              int np, int wp, int H, int KV, int D, float eps, int is_fused) {
    (void)g; (void)qkv_in; (void)qkv_b; (void)q; (void)k; (void)v; (void)q_norm; (void)k_norm;
    (void)np; (void)wp; (void)H; (void)KV; (void)D; (void)eps; (void)is_fused; return -1;
}
int lfm_gpu_vis_attn_bidir_f16(lfm_gpu *g, const float *q, const float *k, const float *v,
                               void *out_f16, int np, int H, int KV, int D, float scale) {
    (void)g; (void)q; (void)k; (void)v; (void)out_f16; (void)np; (void)H; (void)KV; (void)D; (void)scale; return -1;
}
int lfm_gpu_vis_conv2d_spatial_f16(lfm_gpu *g, const float *in, const float *w,
                                   void *out_f16, int hp, int wp, int E) {
    (void)g; (void)in; (void)w; (void)out_f16; (void)hp; (void)wp; (void)E; return -1;
}
int lfm_gpu_vis_merge_norm_f16(lfm_gpu *g, const float *x, const float *norm_w, const float *norm_b,
                               void *out_f16, int hp, int wp, int E, int ms, float eps) {
    (void)g; (void)x; (void)norm_w; (void)norm_b; (void)out_f16; (void)hp; (void)wp; (void)E; (void)ms; (void)eps; return -1;
}

#endif /* LFMX_HAVE_GPU */

int lfm_gpu_env_mode(void) {
    const char *s = getenv("LFMX_GPU");
    if (s && *s) {
        if (!strcmp(s, "0") || !strcasecmp(s, "off") || !strcasecmp(s, "false") || !strcasecmp(s, "no")) return 0;
        if (!strcmp(s, "3") || !strcasecmp(s, "pipeline")) return 3;
        if (!strcmp(s, "2") || !strcasecmp(s, "force") || !strcasecmp(s, "always")) return 2;
        return 1;
    }
    if (getenv("LFMX_KERNEL")) return 0;
    return 1;
}

int lfm_gpu_min_n(void) {
    const char *s = getenv("LFMX_GPU_MIN_N");
    if (s && *s) {
        int v = atoi(s);
        if (v >= 1) return v;
    }
    return LFM_GPU_MIN_N;
}
