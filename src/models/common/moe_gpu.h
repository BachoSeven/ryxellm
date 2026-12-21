/* Unified 2-slot double-buffered async MoE GPU pipeline (Inkling2 & Qwen4). */
#ifndef XELLM_MOE_GPU_H
#define XELLM_MOE_GPU_H

#include "engine_int.h"

#define XELLM_MOE_STAGE_BYTES (256u << 20)

typedef struct {
    const qexps *gate_up;      /* fused gate_up_exps (when fused_gu == 1) */
    const qexps *gate_exp;     /* separate gate_exps (when fused_gu == 0) */
    const qexps *up_exp;       /* separate up_exps   (when fused_gu == 0) */
    const qexps *down_exp;     /* down_exps */
    const int32_t *ids;        /* [n * K] selected expert ids */
    const float *weights;      /* [n * K] router weights */
    int fused_gu;              /* 1 = fused gate_up + SiTU (Inkling2), 0 = separate gate/up + SiLU (Qwen4) */
    int ha_ready;              /* 1 = e->act_f16_buf already holds FP16 activations */
    int apply_gu_scale;        /* 1 = multiply gate_up by gu->scale[exp_id] (Inkling2) */
    int apply_dn_scale;        /* 1 = multiply weights by dn->scale[exp_id] (Inkling2) */
    int zero_empty;            /* 1 = memset out to 0 if n_active == 0 */
    int use_grouped;           /* 1 = use grouped GEMM tiles when supported */
    int use_grouped_gu_silu;   /* 1 = use fused iq4_nl grouped_gu_silu */
    int allow_pre_rp;          /* 1 = allow pre-repacked GPU expert weights */
    int max_batch_pairs_cap;   /* 1024 for Inkling2, 4096 for Qwen4 */
    int first_batch_exp_cap;   /* 0 = none, 16 = cap first batch when n_active > 32 */
    int max_batch_exp_cap;     /* 0 = default (256) */
    float situ_beta;
    float situ_linear_beta;
} xellm_moe_gpu_cfg;

int xellm_moe_gpu_ensure_stage(xellm_engine *e);
void xellm_moe_exp_rp_sizes(int type, int in_dim, int out_dim, size_t *qs_b, size_t *d_b);
void xellm_moe_repack_expert(int type, const uint8_t *src, int in_dim, int out_dim, uint8_t *qs, uint16_t *d);
int xellm_moe_gpu_run(xellm_fwd_ctx *f, const float *x_in, float *out, const xellm_moe_gpu_cfg *cfg);

#endif
