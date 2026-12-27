#ifndef XELLM_GPU_INT_H
#define XELLM_GPU_INT_H

#define _GNU_SOURCE
#include "gpu.h"
#include "gguf.h"

#ifndef XELLM_MAX_LAYERS
#define XELLM_MAX_LAYERS 64
#endif
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <time.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/mman.h>

#if defined(XELLM_HAVE_GPU)
#include <dlfcn.h>
#include <level_zero/ze_api.h>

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


typedef struct {
    int ok;
    int has_xmx;
    int use_ngen;
    void *lib;
    ze_driver_handle_t drv;
    ze_device_handle_t dev;
    ze_context_handle_t ctx;
    ze_module_handle_t mod_base;
    ze_module_handle_t mod_base_fast;
    ze_module_handle_t mod_xmx;
    ze_module_handle_t mod_xmx_fast;
    ze_module_handle_t mod_ngen;
    ze_module_handle_t mod_ngen_q4_1_32;
    ze_module_handle_t mod_ngen_q4_0;
    ze_module_handle_t mod_ngen_q4_0_32;
    ze_module_handle_t mod_ngen_q8_0_64;
    ze_module_handle_t mod_ngen_q8_0_32;
    ze_module_handle_t mod_ngen_ptq1_0_64;
    ze_module_handle_t mod_ngen_ptq1_0_32;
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
} xellm_gpu_ze;
extern xellm_gpu_ze g_ze;


enum { MOD_STD = 0, MOD_FAST = 1 };

#define XELLM_GPU_KERNELS(X) \
    X(krn8, "gemm_q4_xmx_slm8", 32, MOD_FAST, 1) \
    X(krn_q4_1_8, "gemm_q4_1_xmx_slm8", 32, MOD_FAST, 1) \
    X(krn_q5_k_8, "gemm_q5_k_xmx_slm8", 32, MOD_FAST, 1) \
    X(krn_q8_8, "gemm_q8_xmx_slm8", 32, MOD_FAST, 1) \
    X(krn16, "gemm_q4_xmx_slm16", 64, MOD_STD, 1) \
    X(krn32, "gemm_q4_xmx_slm32", 64, MOD_STD, 1) \
    X(krn64, "gemm_q4_xmx_slm64", 128, MOD_STD, 1) \
    X(krn_norm_quant, "rmsnorm_quant", 64, MOD_FAST, 0) \
    X(krn_head_softcap, "head_softcap", 64, MOD_FAST, 0) \
    X(krn_silu_mul_quant, "silu_mul_quant", 64, MOD_FAST, 0) \
    X(krn_postnorm_res, "postnorm_res", 64, MOD_FAST, 0) \
    X(krn_quant_q8, "quant_q8", 64, MOD_FAST, 0) \
    X(krn_short_conv, "short_conv_1d", 64, MOD_FAST, 0) \
    X(krn_attn_qk_prep, "attn_qk_prep", 64, MOD_FAST, 0) \
    X(krn_attn_qk_prep_tq4, "attn_qk_prep_tq4", 64, MOD_STD, 0) \
    X(krn_attn_flash, "attn_flash", 64, MOD_STD, 0) \
    X(krn_attn_flash_tq4, "attn_flash_tq4", 64, MOD_STD, 0) \
    X(krn_attn_flash_gen, "attn_flash_gen", 64, MOD_STD, 0) \
    X(krn_attn_flash_xmx, "attn_flash_xmx", 64, MOD_STD, 1) \
    X(krn_f16_systolic, "gemm_f16_systolic_64x128", 64, MOD_STD, 1) \
    X(krn_rmsnorm_f16, "rmsnorm_to_f16", 64, MOD_STD, 0) \
    X(krn_fused_add_rmsnorm_f16, "fused_add_rmsnorm_f16", 64, MOD_STD, 0) \
    X(krn_silu_mul_f16, "silu_mul_to_f16", 64, MOD_STD, 0) \
    X(krn_gemm_gate_up_silu_f16, "gemm_f16_gate_up_silu_64x64", 64, MOD_STD, 1) \
    X(krn_quant_f16, "quant_to_f16", 64, MOD_STD, 0) \
    X(krn_split_q_gate, "split_q_gate", 64, MOD_FAST, 0) \
    X(krn_gdn_prep, "gdn_prep_alpha_beta", 64, MOD_FAST, 0) \
    X(krn_gdn_prep_q8, "gdn_prep_alpha_beta_q8", 64, MOD_FAST, 0) \
    X(krn_gdn_conv, "gdn_conv_silu", 64, MOD_FAST, 0) \
    X(krn_gdn_l2, "gdn_l2_norm_qk", 64, MOD_FAST, 0) \
    X(krn_gdn_rec, "gdn_recurrence_v2", 64, MOD_FAST, 0) \
    X(krn_gdn_norm, "gdn_norm_gate", 64, MOD_FAST, 0) \
    X(krn_fused_add_rmsnorm_q8, "fused_add_rmsnorm_q8", 64, MOD_FAST, 0) \
    X(krn_attn_flash_xmx_d256, "attn_flash_xmx_d256", 128, MOD_STD, 1) \
    X(krn_attn_flash_xmx_d512, "attn_flash_xmx_d512", 128, MOD_STD, 1) \
    X(krn_q4_1_16, "gemm_q4_1_xmx_slm16", 64, MOD_STD, 1) \
    X(krn_q4_1_32, "gemm_q4_1_xmx_slm32", 64, MOD_STD, 1) \
    X(krn_q4_1_64, "gemm_q4_1_xmx_slm64", 128, MOD_STD, 1) \
    X(krn_q5_k_16, "gemm_q5_k_xmx_slm16", 64, MOD_STD, 1) \
    X(krn_q5_k_32, "gemm_q5_k_xmx_slm32", 64, MOD_STD, 1) \
    X(krn_q5_k_64, "gemm_q5_k_xmx_slm64", 128, MOD_STD, 1) \
    X(krn_q8_16, "gemm_q8_0_xmx_slm16", 64, MOD_STD, 1) \
    X(krn_q8_32, "gemm_q8_0_xmx_slm32", 64, MOD_STD, 1) \
    X(krn_q8_64, "gemm_q8_0_xmx_slm64", 128, MOD_STD, 1) \
    X(krn_q4_gate_up_act_8, "gemm_q4_gate_up_act_slm8", 64, MOD_FAST, 1) \
    X(krn_q4_gate_up_act_64, "gemm_q4_gate_up_act_slm64", 128, MOD_STD, 1) \
    X(krn_q4_f16_64, "gemm_q4_f16_xmx_slm64", 128, MOD_STD, 1) \
    X(krn_q4_1_f16_8, "gemm_q4_1_f16_xmx_slm8", 32, MOD_STD, 1) \
    X(krn_q4_1_f16_16, "gemm_q4_1_f16_xmx_slm16", 64, MOD_STD, 1) \
    X(krn_q4_1_f16_64, "gemm_q4_1_f16_xmx_slm64", 128, MOD_STD, 1) \
    X(krn_q5_k_f16_64, "gemm_q5_k_f16_xmx_slm64", 128, MOD_STD, 1) \
    X(krn_q6_k_f16_8, "gemm_q6_k_f16_xmx_slm8", 32, MOD_STD, 1) \
    X(krn_q6_k_f16_16, "gemm_q6_k_f16_xmx_slm16", 64, MOD_STD, 1) \
    X(krn_q6_k_f16_64, "gemm_q6_k_f16_xmx_slm64", 128, MOD_STD, 1) \
    X(krn_q6_k_compact, "gemv_q6_k_compact", 64, MOD_STD, 0) \
    X(krn_q6_k_two_rows, "gemv_q6_k_two_rows", 64, MOD_STD, 0) \
    X(krn_q6_k_q8_gemv, "gemv_q6_k_q8", 64, MOD_STD, 0) \
    X(krn_q8_f16_8, "gemm_q8_f16_xmx_slm8", 32, MOD_STD, 1) \
    X(krn_q8_f16_16, "gemm_q8_f16_xmx_slm16", 64, MOD_STD, 1) \
    X(krn_q8_f16_64, "gemm_q8_f16_xmx_slm64", 128, MOD_STD, 1) \
    X(krn_q4_f16_gate_up_act_64, "gemm_q4_f16_gate_up_act_slm64", 128, MOD_STD, 1) \
    X(krn_q4_f16_gu_2d, "gemm_q4_f16_gate_up_act_2d", 128, MOD_STD, 1) \
    X(krn_q8_f16_gu_2d, "gemm_q8_f16_gate_up_act_2d", 128, MOD_STD, 1) \
    X(krn_q4_f32_64, "gemm_q4_f32_xmx_slm64", 128, MOD_STD, 1) \
    X(krn_q4_1_f32_64, "gemm_q4_1_f32_xmx_slm64", 128, MOD_STD, 1) \
    X(krn_q5_k_f32_64, "gemm_q5_k_f32_xmx_slm64", 128, MOD_STD, 1) \
    X(krn_q8_f32_64, "gemm_q8_f32_xmx_slm64", 128, MOD_STD, 1) \
    X(krn_q4_f32_gate_up_act_64, "gemm_q4_f32_gate_up_act_slm64", 128, MOD_STD, 1) \
    X(krn_rmsnorm_f32, "rmsnorm_to_f32", 64, MOD_STD, 0) \
    X(krn_fused_add_rmsnorm_f32, "fused_add_rmsnorm_f32", 64, MOD_STD, 0) \
    X(krn_silu_mul_f32, "silu_mul_to_f32", 64, MOD_STD, 0) \
    X(krn_gdn_prep_f32, "gdn_prep_alpha_beta_f32", 64, MOD_STD, 0) \
    X(krn_gdn_prep_beta_alpha_proj, "gdn_prep_beta_alpha_proj", 64, MOD_STD, 0) \
    X(krn_iq4_nl_f16_8, "gemm_iq4_nl_f16_xmx_slm8", 32, MOD_STD, 1) \
    X(krn_iq4_nl_f16_16, "gemm_iq4_nl_f16_xmx_slm16", 64, MOD_STD, 1) \
    X(krn_iq4_nl_f16_64, "gemm_iq4_nl_f16_xmx_slm64", 128, MOD_STD, 1) \
    X(krn_nvfp4_f16_8, "gemm_nvfp4_f16_xmx_slm8", 32, MOD_STD, 1) \
    X(krn_nvfp4_f16_16, "gemm_nvfp4_f16_xmx_slm16", 64, MOD_STD, 1) \
    X(krn_nvfp4_f16_64, "gemm_nvfp4_f16_xmx_slm64", 128, MOD_STD, 1) \
    X(krn_bf16_f16, "gemm_bf16_f16", 128, MOD_STD, 0) \
    X(krn_bf16_f16_8, "gemm_bf16_f16_xmx_slm8", 32, MOD_STD, 1) \
    X(krn_bf16_f16_16, "gemm_bf16_f16_xmx_slm16", 64, MOD_STD, 1) \
    X(krn_bf16_f16_64, "gemm_bf16_f16_xmx_slm64", 128, MOD_STD, 1) \
    X(krn_ptq1_0_f16_64, "gemm_ptq1_0_f16_xmx_slm64", 128, MOD_STD, 1) \
    X(krn_ptq1_0_f32_64, "gemm_ptq1_0_f32_xmx_slm64", 128, MOD_STD, 1) \
    X(krn_ptq1_0_64, "gemm_ptq1_0_q8_xmx_slm64", 128, MOD_STD, 1) \
    X(krn_ptq1_0_gate_up_had128, "gemm_ptq1_0_q8_gate_up_silu_had128", 128, MOD_STD, 1) \
    X(krn_hadamard_f16, "hadamard_f16", 256, MOD_STD, 0) \
    X(krn_hadamard_f16_q8, "hadamard_f16_q8", 128, MOD_STD, 0) \
    X(krn_hadamard128_f16_q8, "hadamard128_f16_q8_128", 128, MOD_FAST, 0) \
    X(krn_hadamard1024_f16_q8, "hadamard1024_f16_q8", 128, MOD_FAST, 0) \
    X(krn_rmsnorm_had128_q8, "rmsnorm_f16_had128_q8", 128, MOD_FAST, 0) \
    X(krn_rmsnorm_had1024_q8, "rmsnorm_f16_had1024_q8", 128, MOD_FAST, 0) \
    X(krn_fused_add_rmsnorm_had128_q8, "fused_add_rmsnorm_f16_had128_q8", 128, MOD_FAST, 0) \
    X(krn_fused_add_rmsnorm_had1024_q8, "fused_add_rmsnorm_f16_had1024_q8", 128, MOD_FAST, 0) \
    X(krn_gdn_norm_gate_had128_q8, "gdn_norm_gate_had128_q8", 128, MOD_FAST, 0) \
    X(krn_gdn_norm_gate_had1024_q8, "gdn_norm_gate_had1024_q8", 128, MOD_FAST, 0) \
    X(krn_hadamard_f32, "hadamard_f32", 256, MOD_STD, 0) \
    X(krn_ink_copy, "inkling_copy_f32", 64, MOD_STD, 0) \
    X(krn_ink_add, "inkling_add_f32", 64, MOD_STD, 0) \
    X(krn_ink_mix, "inkling_mix_f32", 256, MOD_STD, 0) \
    X(krn_ink_ctrl_norm, "inkling_ctrl_norm_f32", 256, MOD_STD, 0) \
    X(krn_ink_ctrl_down, "inkling_ctrl_down_f32", 256, MOD_STD, 0) \
    X(krn_ink_ctrl_apply, "inkling_ctrl_apply_f32", 64, MOD_STD, 0) \
    X(krn_ink_conv1d, "inkling_conv1d_f32", 64, MOD_STD, 0) \
    X(krn_ink_clip_tau, "inkling_l2_clip_tau_f32", 32, MOD_STD, 0) \
    X(krn_ink_kv_store, "inkling_kv_store_f16", 32, MOD_STD, 0) \
    X(krn_ink_rel_table, "inkling_rel_table_f32", 64, MOD_STD, 0) \
    X(krn_ink_attn, "attn_flash_rel_xmx_d128", 64, MOD_STD, 1) \
    X(krn_ink_situ, "inkling_situ_f16", 64, MOD_STD, 0) \
    X(krn_ink_scatter, "inkling_moe_scatter_add_f32", 64, MOD_STD, 0) \
    X(krn_ink_moe_route, "inkling_moe_route_top8", 128, MOD_STD, 0) \
    X(krn_ink_moe_plan, "inkling_moe_bucket_plan", 256, MOD_STD, 0) \
    X(krn_ink_moe_scatter_in, "inkling_moe_scatter_in_f16", 64, MOD_STD, 0) \
    X(krn_ink_moe_scatter_in_h, "inkling_moe_scatter_in_f16_h", 64, MOD_STD, 0) \
    X(krn_nvfp4_f16_grouped_8, "gemm_nvfp4_f16_xmx_grouped_slm8", 32, MOD_STD, 1) \
    X(krn_nvfp4_f16_grouped_16, "gemm_nvfp4_f16_xmx_grouped_slm16", 64, MOD_STD, 1) \
    X(krn_q8_f16_grouped_8, "gemm_q8_f16_xmx_grouped_slm8", 32, MOD_STD, 1) \
    X(krn_q8_f16_grouped_16, "gemm_q8_f16_xmx_grouped_slm16", 64, MOD_STD, 1) \
    X(krn_iq4_nl_f16_grouped_8, "gemm_iq4_nl_f16_xmx_grouped_slm8", 32, MOD_STD, 1) \
    X(krn_iq4_nl_f16_grouped_16, "gemm_iq4_nl_f16_xmx_grouped_slm16", 64, MOD_STD, 1) \
    X(krn_iq4_nl_f16_grouped_32, "gemm_iq4_nl_f16_xmx_grouped_slm32", 64, MOD_STD, 1) \
    X(krn_iq4_nl_f16_grouped_gu_silu_8, "gemm_iq4_nl_f16_xmx_grouped_gu_silu_slm8", 32, MOD_STD, 1) \
    X(krn_iq4_nl_f16_grouped_gu_silu_16, "gemm_iq4_nl_f16_xmx_grouped_gu_silu_slm16", 64, MOD_STD, 1) \
    X(krn_iq4_nl_f16_grouped_gu_silu_32, "gemm_iq4_nl_f16_xmx_grouped_gu_silu_slm32", 64, MOD_STD, 1) \
    X(krn_iq4_nl_f16_grouped_gu_silu_64, "gemm_iq4_nl_f16_xmx_grouped_gu_silu_slm64", 128, MOD_STD, 1) \
    X(krn_iq4_nl_f16_grouped_gu_situ_8, "gemm_iq4_nl_f16_xmx_grouped_gu_situ_slm8", 32, MOD_STD, 1) \
    X(krn_iq4_nl_f16_grouped_gu_situ_16, "gemm_iq4_nl_f16_xmx_grouped_gu_situ_slm16", 64, MOD_STD, 1) \
    X(krn_iq4_nl_f16_grouped_gu_situ_32, "gemm_iq4_nl_f16_xmx_grouped_gu_situ_slm32", 64, MOD_STD, 1) \
    X(krn_q4_1_f16_grouped_8, "gemm_q4_1_f16_xmx_grouped_slm8", 32, MOD_STD, 1) \
    X(krn_q4_1_f16_grouped_16, "gemm_q4_1_f16_xmx_grouped_slm16", 64, MOD_STD, 1) \
    X(krn_q4_1_f16_grouped_32, "gemm_q4_1_f16_xmx_grouped_slm32", 64, MOD_STD, 1) \
    X(krn_q4_1_f16_grouped_64, "gemm_q4_1_f16_xmx_grouped_slm64", 128, MOD_STD, 1) \
    X(krn_q4_hc_norm_f16, "q4_hc_norm_f16", 64, MOD_STD, 0) \
    X(krn_q4_hc_silu_split_f16, "q4_hc_silu_split_f16", 64, MOD_STD, 0) \
    X(krn_q4_hc_mix_out, "q4_hc_mix_out", 64, MOD_STD, 0) \
    X(krn_q4_hc_combine, "q4_hc_combine", 64, MOD_STD, 0) \
    X(krn_q4_shexp_gate_add, "q4_shexp_gate_add", 64, MOD_STD, 0) \
    X(krn_q4_qsa_copy_kraw, "q4_qsa_copy_kraw", 64, MOD_STD, 0) \
    X(krn_q4_qsa_pool_norm_rope, "q4_qsa_pool_norm_rope", 64, MOD_STD, 0) \
    X(krn_vis_layernorm_f16, "vis_layernorm_f16", 64, MOD_STD, 0) \
    X(krn_vis_bias_gelu_f16, "vis_bias_gelu_f16", 64, MOD_STD, 0) \
    X(krn_vis_bias_add_res, "vis_bias_add_res", 64, MOD_STD, 0) \
    X(krn_vis_bias_ls_add_res, "vis_bias_ls_add_res", 64, MOD_STD, 0) \
    X(krn_vis_add_bias_f32, "vis_add_bias_f32", 64, MOD_STD, 0) \
    X(krn_vis_qkv_prep_rope, "vis_qkv_prep_rope", 64, MOD_STD, 0) \
    X(krn_vis_attn_bidir_f16, "vis_attn_bidir_f16", 64, MOD_STD, 0) \
    X(krn_vis_attn_bidir_xmx_f16, "vis_attn_bidir_xmx_f16", 64, MOD_STD, 1) \
    X(krn_vis_conv2d_spatial_f16, "vis_conv2d_spatial_f16", 64, MOD_STD, 0) \
    X(krn_vis_merge_norm_f16, "vis_merge_norm_f16", 64, MOD_STD, 0) \
    X(krn_gemv_iq4_nl_f16_grouped_gu_silu, "gemv_iq4_nl_f16_grouped_gu_silu", 64, MOD_STD, 0) \
    X(krn_gemv_q4_1_f16_grouped_gu_silu, "gemv_q4_1_f16_grouped_gu_silu", 64, MOD_STD, 0) \
    X(krn_gemv_iq4_nl_f16_grouped_down_acc, "gemv_iq4_nl_f16_grouped_down_acc", 64, MOD_STD, 0) \
    X(krn_gemv_q4_1_f16_grouped_down_acc, "gemv_q4_1_f16_grouped_down_acc", 64, MOD_STD, 0) \
    X(krn_gemv_iq4_nl_f16, "gemv_iq4_nl_f16", 64, MOD_STD, 0) \
    X(krn_gemv_q4_1_f16, "gemv_q4_1_f16", 64, MOD_STD, 0) \
    X(krn_gemv_q8_0_f16_gu_silu, "gemv_q8_0_f16_gu_silu", 64, MOD_STD, 0) \
    X(krn_gemv_q8_0_f16, "gemv_q8_0_f16", 64, MOD_STD, 0)

struct xellm_gpu {
    ze_command_list_handle_t cl;
#define X_FIELD(field, cl_name, gx, mk, xmx) ze_kernel_handle_t field;
    XELLM_GPU_KERNELS(X_FIELD)
#undef X_FIELD
    ze_kernel_handle_t krn_q4_1_ngen_64;
    ze_kernel_handle_t krn_q4_1_ngen_32;
    ze_kernel_handle_t krn_q4_0_ngen_64;
    ze_kernel_handle_t krn_q4_0_ngen_32;
    ze_kernel_handle_t krn_q8_0_ngen_64;
    ze_kernel_handle_t krn_q8_0_ngen_32;
    ze_kernel_handle_t krn_ptq1_0_ngen_64;
    ze_kernel_handle_t krn_ptq1_0_ngen_32;
    const void *compact_source;
    void *compact_weights;
    int compact_in, compact_out;
    int head_variant, head_timing;
    unsigned head_calls;
    ze_event_pool_handle_t head_event_pool;
    ze_event_handle_t head_event;
    ze_device_properties_t head_properties;
    int gu_2d_min;
    int gu_2d;
    int ngen_q8;
    ze_event_pool_handle_t ev_pool;
    ze_event_handle_t ev[XELLM_MAX_LAYERS];
    ze_event_handle_t moe_ev[2];
    int ev_count;
};

#define ZE_ARG(k, idx, val) do { \
    __typeof__(val) _v = (val); \
    if (g_ze.KernelSetArgumentValue((k), (idx), sizeof(_v), &_v) != ZE_RESULT_SUCCESS) return -1; \
} while (0)

#define ZE_PTR(k, idx, ptr) do { \
    const void *_p = (ptr); \
    if (g_ze.KernelSetArgumentValue((k), (idx), sizeof(_p), &_p) != ZE_RESULT_SUCCESS) return -1; \
} while (0)

#define ZE_LAUNCH(g, k, gx, gy, gz) do { \
    ze_group_count_t _gc = { (uint32_t)(gx), (uint32_t)(gy), (uint32_t)(gz) }; \
    if (g_ze.CommandListAppendLaunchKernel((g)->cl, (k), &_gc, NULL, 0, NULL) != ZE_RESULT_SUCCESS) return -1; \
} while (0)

#define ZE_LAUNCH_B(g, k, gx, gy, gz) do { \
    ZE_LAUNCH(g, k, gx, gy, gz); \
    return xellm_gpu_barrier(g); \
} while (0)

#endif /* XELLM_HAVE_GPU */

#endif /* XELLM_GPU_INT_H */
