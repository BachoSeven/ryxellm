#include "qwen4/qwen4.h"
#include "moe_gpu.h"
#include "mtp.h"
#include "ops_simd.h"
#include "arena.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

static size_t q4_scratch_alloc(const xellm_engine *e, const xellm_config *c, int n, int pos_end,
                               void *base, float **res_hc, float **cur, float **block_out,
                               float **inject, float **ws) {
    const int E = c->n_embd, hc = c->hc_count > 0 ? c->hc_count : 1, hc_dim = hc * E;
    const int ple_in = c->ple_n_heads * c->ple_dim;
    const size_t ws_hc  = (size_t)n * (2 * hc_dim + c->hc_low_rank + hc);
    const size_t ws_ple = ple_in > 0 ? (size_t)n * (ple_in + 4 * hc_dim + E) : 0;
    const size_t ws_qsa = (size_t)n * (c->indexer_n_head * c->indexer_head_dim + c->indexer_head_dim)
                        + (size_t)pos_end * 3;
    const size_t ws_moe = (size_t)n * (c->n_expert + c->n_expert_used * 2 + 2 * c->n_ff_shared + E)
                        + (size_t)n * c->n_expert_used * (size_t)(c->n_ff_exp / QK + 1) * ((sizeof(block_q8) + 3) / 4)
                        + (e->fp16 ? (size_t)n * c->n_expert_used * c->n_ff_exp : (size_t)c->n_ff_exp);
    size_t ws_max = ws_hc;
    if (ws_ple > ws_max) ws_max = ws_ple;
    if (ws_qsa > ws_max) ws_max = ws_qsa;
    if (ws_moe > ws_max) ws_max = ws_moe;
    xellm_arena a = xellm_arena_init(base, base ? SIZE_MAX : 0);
    float *p_res = XELLM_ARENA_ALLOC(&a, (size_t)n * hc_dim, float);
    float *p_cur = XELLM_ARENA_ALLOC(&a, (size_t)n * E, float);
    float *p_blk = XELLM_ARENA_ALLOC(&a, (size_t)n * E, float);
    float *p_inj = XELLM_ARENA_ALLOC(&a, (size_t)n * hc, float);
    float *p_ws  = XELLM_ARENA_ALLOC(&a, ws_max, float);
    if (res_hc)    *res_hc    = p_res;
    if (cur)       *cur       = p_cur;
    if (block_out) *block_out = p_blk;
    if (inject)    *inject    = p_inj;
    if (ws)        *ws        = p_ws;
    return xellm_arena_size(&a);
}

size_t xellm_q4_buf_per_tok(const xellm_engine *e) {
    if (e->model->cfg.arch != ARCH_QWEN4EXP) return 0;
    return q4_scratch_alloc(e, &e->model->cfg, 1, 65, NULL, NULL, NULL, NULL, NULL, NULL);
}

static int ensure_q4_buf(xellm_engine *e, size_t need_bytes) {
    if (need_bytes <= e->q4_buf_bytes && e->q4_buf) return 0;
    size_t alloc_b = (need_bytes + 4095u) & ~(size_t)4095u;
    if (e->gpu) {
        int is_gpu = 0;
        float *nb = xellm_gpu_alloc_host(alloc_b, 4096, &is_gpu);
        if (!nb) return -1;
        xellm_gpu_free_host(e->q4_buf, e->q4_buf_is_gpu);
        e->q4_buf = nb;
        e->q4_buf_bytes = alloc_b;
        e->q4_buf_is_gpu = is_gpu;
        return 0;
    }
    float *nb = realloc(e->q4_buf, alloc_b);
    if (!nb) return -1;
    e->q4_buf = nb;
    e->q4_buf_bytes = alloc_b;
    e->q4_buf_is_gpu = 0;
    return 0;
}

static int q4_moe_type_ok(int type) {
    return type == GT_IQ4_XS || type == GT_Q4_K || type == GT_Q5_K ||
           type == GT_IQ4_NL || type == GT_Q4_0 || type == GT_Q4_1 || type == GT_Q8_0;
}

static int q4_moe_grouped_type_ok(int type) {
    return type == GT_IQ4_XS || type == GT_IQ4_NL ||
           type == GT_Q4_K || type == GT_Q4_1 || type == GT_Q8_0;
}

int qwen4_moe_gpu(xellm_fwd_ctx *f, const float *cur, float *out, const int32_t *ids, const float *weights, int ha_ready) {
    const xellm_layer *L = f->layer_w;
    const qexps *ge = &L->ffn_gate_exps;
    const qexps *ue = &L->ffn_up_exps;
    const qexps *de = &L->ffn_down_exps;
    if (!q4_moe_type_ok(ge->type) || !q4_moe_type_ok(ue->type) || !q4_moe_type_ok(de->type))
        return -1;
    const int use_grouped = q4_moe_grouped_type_ok(ge->type) &&
                            q4_moe_grouped_type_ok(ue->type) &&
                            q4_moe_grouped_type_ok(de->type);
    const int use_grouped_gu_silu = use_grouped &&
                                    (ge->type == GT_IQ4_XS || ge->type == GT_IQ4_NL) &&
                                    (ue->type == GT_IQ4_XS || ue->type == GT_IQ4_NL);
    xellm_moe_gpu_cfg cfg = {
        .gate_exp            = ge,
        .up_exp              = ue,
        .down_exp            = de,
        .ids                 = ids,
        .weights             = weights,
        .fused_gu            = 0,
        .ha_ready            = ha_ready,
        .zero_empty          = 1,
        .use_grouped         = use_grouped,
        .use_grouped_gu_silu = use_grouped_gu_silu,
        .max_batch_pairs_cap = 4096,
        .first_batch_exp_cap = 16,
        .max_batch_exp_cap   = 32,
    };
    return xellm_moe_gpu_run(f, cur, out, &cfg);
}

static inline int q4_tg_type_group(int type) {
    if (type == GT_IQ4_XS || type == GT_IQ4_NL) return 1;
    if (type == GT_Q4_K   || type == GT_Q4_1)   return 2;
    return 0;
}

typedef struct {
    const qexps *gate_exp;
    const qexps *up_exp;
    const qexps *down_exp;
    const int32_t *expert_ids;
    int n_expert_used;
    int n_embd;
    int n_ff_exp;
    uint8_t *gate_qs;
    uint16_t *gate_d;
    uint8_t *up_qs;
    uint16_t *up_d;
    uint8_t *down_qs;
    uint16_t *down_d;
    size_t gu_qs_bytes;
    size_t gu_d_bytes;
    size_t dn_qs_bytes;
    size_t dn_d_bytes;
} q4_tg_stage_ctx;

static void q4_tg_stage_job(void *ctx, int tid, int nth) {
    const q4_tg_stage_ctx *st = ctx;
    const int K = st->n_expert_used;
    const int total = 3 * K;
    const int lo = (total * tid) / nth;
    const int hi = (total * (tid + 1)) / nth;
    for (int task = lo; task < hi; task++) {
        const int kind = task / K;
        const int k = task % K;
        const int exp_id = st->expert_ids[k];
        if (kind == 0) {
            const uint8_t *src = (const uint8_t *)st->gate_exp->w + (size_t)exp_id * st->gate_exp->expert_bytes;
            xellm_moe_repack_expert(st->gate_exp->type, src, st->n_embd, st->n_ff_exp,
                                  st->gate_qs + (size_t)k * st->gu_qs_bytes,
                                  (uint16_t *)((uint8_t *)st->gate_d + (size_t)k * st->gu_d_bytes));
        } else if (kind == 1) {
            const uint8_t *src = (const uint8_t *)st->up_exp->w + (size_t)exp_id * st->up_exp->expert_bytes;
            xellm_moe_repack_expert(st->up_exp->type, src, st->n_embd, st->n_ff_exp,
                                  st->up_qs + (size_t)k * st->gu_qs_bytes,
                                  (uint16_t *)((uint8_t *)st->up_d + (size_t)k * st->gu_d_bytes));
        } else {
            const uint8_t *src = (const uint8_t *)st->down_exp->w + (size_t)exp_id * st->down_exp->expert_bytes;
            xellm_moe_repack_expert(st->down_exp->type, src, st->n_ff_exp, st->n_embd,
                                  st->down_qs + (size_t)k * st->dn_qs_bytes,
                                  (uint16_t *)((uint8_t *)st->down_d + (size_t)k * st->dn_d_bytes));
        }
    }
}

int qwen4_moe_gpu_tg(xellm_fwd_ctx *f, const float *cur, float *out, const int32_t *ids, const float *weights, int ha_ready) {
    xellm_engine *e = f->engine;
    const xellm_config *c = f->cfg;
    const xellm_layer *L = f->layer_w;
    const qexps *ge = &L->ffn_gate_exps;
    const qexps *ue = &L->ffn_up_exps;
    const qexps *de = &L->ffn_down_exps;
    const int E = c->n_embd, FF = c->n_ff_exp, K = c->n_expert_used;
    if (!e->gpu || !e->ha_is_gpu || !e->q4_buf_is_gpu || K < 1 || K > 16 || (E % QK) != 0 || (FF % QK) != 0)
        return -1;
    const int gu_grp = q4_tg_type_group(ge->type);
    if (gu_grp == 0 || gu_grp != q4_tg_type_group(ue->type) || q4_tg_type_group(de->type) == 0)
        return -1;
    if (xellm_moe_gpu_ensure_stage(e) != 0)
        return -1;

    size_t gu_qs_b = 0, gu_d_b = 0, dn_qs_b = 0, dn_d_b = 0;
    xellm_moe_exp_rp_sizes(ge->type, E, FF, &gu_qs_b, &gu_d_b);
    xellm_moe_exp_rp_sizes(de->type, FF, E, &dn_qs_b, &dn_d_b);

    xellm_arena ma = xellm_arena_init(e->moe_stage, e->moe_stage_bytes);
    uint16_t *h_f16   = XELLM_ARENA_ALLOC_ALIGN(&ma, (size_t)K * FF, uint16_t, 64);
    float    *w_usm   = XELLM_ARENA_ALLOC_ALIGN(&ma, (size_t)K, float, 64);
    uint8_t  *gate_qs = XELLM_ARENA_ALLOC_ALIGN(&ma, (size_t)K * gu_qs_b, uint8_t, 64);
    uint16_t *gate_d  = XELLM_ARENA_ALLOC_ALIGN(&ma, ((size_t)K * gu_d_b) / sizeof(uint16_t), uint16_t, 64);
    uint8_t  *up_qs   = XELLM_ARENA_ALLOC_ALIGN(&ma, (size_t)K * gu_qs_b, uint8_t, 64);
    uint16_t *up_d    = XELLM_ARENA_ALLOC_ALIGN(&ma, ((size_t)K * gu_d_b) / sizeof(uint16_t), uint16_t, 64);
    uint8_t  *down_qs = XELLM_ARENA_ALLOC_ALIGN(&ma, (size_t)K * dn_qs_b, uint8_t, 64);
    uint16_t *down_d  = XELLM_ARENA_ALLOC_ALIGN(&ma, ((size_t)K * dn_d_b) / sizeof(uint16_t), uint16_t, 64);
    if (xellm_arena_size(&ma) > e->moe_stage_bytes) return -1;

    if (!ha_ready) {
        uint16_t *x_f16 = (uint16_t *)e->act_f16_buf;
        for (int i = 0; i < E; i++) x_f16[i] = lf_f32_to_f16(cur[i]);
    }
    memcpy(w_usm, weights, (size_t)K * sizeof(float));

    q4_tg_stage_ctx st = {
        .gate_exp = ge, .up_exp = ue, .down_exp = de,
        .expert_ids = ids, .n_expert_used = K, .n_embd = E, .n_ff_exp = FF,
        .gate_qs = gate_qs, .gate_d = gate_d,
        .up_qs = up_qs, .up_d = up_d,
        .down_qs = down_qs, .down_d = down_d,
        .gu_qs_bytes = gu_qs_b, .gu_d_bytes = gu_d_b,
        .dn_qs_bytes = dn_qs_b, .dn_d_bytes = dn_d_b,
    };
    pool_run(e->pool, q4_tg_stage_job, &st);

    if (xellm_gpu_gemv_grouped_gu_silu_async(e->gpu, ge->type, gate_qs, gate_d, up_qs, up_d,
                                           (uint64_t)gu_qs_b, (uint64_t)(gu_d_b / sizeof(uint16_t)),
                                           h_f16, e->act_f16_buf, FF, FF, E, K) != 0)
        return -1;
    if (xellm_gpu_barrier(e->gpu) != 0) return -1;
    if (xellm_gpu_gemv_grouped_down_acc_async(e->gpu, de->type, down_qs, down_d,
                                            (uint64_t)dn_qs_b, (uint64_t)(dn_d_b / sizeof(uint16_t)),
                                            out, h_f16, w_usm, E, FF, FF, K) != 0)
        return -1;
    return 0;
}

int run_q4_hc_mix_gpu(xellm_fwd_ctx *f, const float *res_hc, const float *w_norm,
                      const qmat *w_di, const qmat *w_dn, const qmat *w_ij, const qmat *w_up,
                      float *mixed_out, void *ha_out, float *inject_out, float *ws) {
    xellm_engine *e = f->engine; const xellm_config *c = f->cfg;
    const int n = f->n_tok, E = c->n_embd, hc = c->hc_count, hc_dim = hc * E, lr = c->hc_low_rank;
    const float inv_hc = 1.0f / (float)hc;
    float *xn    = ws;
    float *lo_ij = xn + (size_t)n * hc_dim;
    float *gate  = lo_ij + (size_t)n * (lr + hc);

    if (xellm_gpu_q4_hc_norm_f16(e->gpu, res_hc, w_norm, xn, e->act_f16_buf, n, E, hc, c->eps) != 0)
        return -1;
    if (w_di && w_di->w) {
        mm_task t1[] = { { w_di, lo_ij, lr + hc } };
        if (xellm_gpu_mm_q_f16_async(e->gpu, t1, 1, e->act_f16_buf, hc_dim, n) != 0) return -1;
        if (xellm_gpu_q4_hc_silu_split_f16(e->gpu, lo_ij, lr + hc, e->act_f16_buf, inject_out, n, lr, hc, inv_hc) != 0)
            return -1;
    } else {
        mm_task t1[2];
        int nt1 = 0;
        t1[nt1++] = (mm_task){ w_dn, lo_ij, lr };
        if (w_ij && w_ij->w && inject_out) t1[nt1++] = (mm_task){ w_ij, inject_out, hc };
        if (xellm_gpu_mm_q_f16_async(e->gpu, t1, nt1, e->act_f16_buf, hc_dim, n) != 0) return -1;
        if (xellm_gpu_q4_hc_silu_split_f16(e->gpu, lo_ij, lr, e->act_f16_buf,
                                         (w_ij && w_ij->w) ? inject_out : NULL, n, lr, hc, inv_hc) != 0)
            return -1;
    }
    mm_task t2[] = { { w_up, gate, hc_dim } };
    if (xellm_gpu_mm_q_f16_async(e->gpu, t2, 1, e->act_f16_buf, lr, n) != 0) return -1;
    return xellm_gpu_q4_hc_mix_out(e->gpu, xn, gate, mixed_out, ha_out, n, E, hc, inv_hc);
}

static int run_q4_gdn_gpu_ex(xellm_fwd_ctx *f, const float *cur, float *block_out, int ha_ready, int sync) {
    xellm_engine *e = f->engine; const xellm_config *c = f->cfg; const xellm_layer *L = f->layer_w;
    const int n = f->n_tok, E = c->n_embd, l = f->layer;
    const int CC = c->ssm_conv_channels, DI = c->ssm_d_inner;
    const int Hk = c->ssm_n_group, Hv = c->ssm_dt_rank, S = c->ssm_d_state;
    float *b0 = e->scratch_b[0], *b1 = e->scratch_b[1], *b2 = e->scratch_b[2], *b3 = e->scratch_b[3];
    if (!ha_ready && xellm_gpu_quant_f16(e->gpu, cur, E, e->act_f16_buf, E, n, E) != 0) return -1;

    float *dec = b3, *bet = b3 + (size_t)n * Hv, *ba = bet + (size_t)n * Hv;
    int ld_qkv = CC, ld_z = DI;
    const float *z_ptr = b1;
    if (L->attn_qkv_gate.w) {
        mm_task t1[2]; int nt1 = 0;
        t1[nt1++] = (mm_task){ &L->attn_qkv_gate, b0, CC + DI };
        if (L->ssm_beta_alpha.w) t1[nt1++] = (mm_task){ &L->ssm_beta_alpha, ba, 2 * Hv };
        if (xellm_gpu_mm_q_f16_async(e->gpu, t1, nt1, e->act_f16_buf, E, n) != 0) return -1;
        ld_qkv = CC + DI;
        z_ptr = b0 + CC;
        ld_z = CC + DI;
    } else {
        mm_task t1[3] = { { &L->in_proj, b0, CC }, { &L->gate, b1, DI } };
        int nt1 = 2;
        if (L->ssm_beta_alpha.w) t1[nt1++] = (mm_task){ &L->ssm_beta_alpha, ba, 2 * Hv };
        if (xellm_gpu_mm_q_f16_async(e->gpu, t1, nt1, e->act_f16_buf, E, n) != 0) return -1;
    }
    if (L->ssm_beta_alpha.w) {
        if (xellm_gpu_gdn_prep_beta_alpha_proj(e->gpu, ba, L->ssm_dt, L->ssm_a, dec, bet, n, Hv) != 0)
            return -1;
    } else {
        if (xellm_gpu_gdn_prep_alpha_beta(e->gpu, e->act_f16_buf, E, L->ssm_alpha, L->ssm_beta,
                                        L->ssm_dt, L->ssm_a, dec, bet, n, E, Hv) != 0)
            return -1;
    }
    const int gi = f->session->gdn_idx[l];
    float *g_conv = f->session->gdn_conv + (size_t)gi * (c->conv_k - 1) * CC;
    float *g_st   = f->session->gdn + (size_t)gi * Hv * S * S;
    if (xellm_gpu_gdn_conv_silu(e->gpu, b0, ld_qkv, g_conv, L->conv_t, n, CC, c->conv_k) != 0) return -1;
    if (xellm_gpu_gdn_l2_norm_qk(e->gpu, b0, ld_qkv, n, Hk, S, c->eps, 1.0f / sqrtf((float)S)) != 0) return -1;
    if (xellm_gpu_gdn_recurrence(e->gpu, b0, ld_qkv, b0 + Hk * S, ld_qkv, b0 + 2 * Hk * S, ld_qkv,
                               dec, bet, g_st, b2, DI, n, Hk, Hv, S) != 0) return -1;
    if (xellm_gpu_gdn_norm_gate_ex(e->gpu, b2, DI, z_ptr, ld_z, L->ssm_norm,
                                 e->act_f16_buf, DI, NULL, 0, NULL, 0, n, Hv, S, c->eps, c->gdn_sigmoid_gate) != 0)
        return -1;
    mm_task t2[] = { { &L->out_proj, block_out, E } };
    if (xellm_gpu_mm_q_f16_async(e->gpu, t2, 1, e->act_f16_buf, DI, n) != 0) return -1;
    return sync ? xellm_gpu_sync(e->gpu) : 0;
}

int run_q4_gdn_gpu(xellm_fwd_ctx *f, const float *cur, float *block_out) {
    return run_q4_gdn_gpu_ex(f, cur, block_out, 0, 1);
}

static int run_q4_attn_dense_gpu_ex(xellm_fwd_ctx *f, const float *cur, float *block_out, float *ws,
                                    int ha_ready, int sync, int *pending_out) {
    xellm_engine *e = f->engine; const xellm_config *c = f->cfg; const xellm_layer *L = f->layer_w;
    const int n = f->n_tok, E = c->n_embd, l = f->layer;
    const int kv_l = xellm_layer_kv_head(c, l), d_l = xellm_layer_head_dim(c, l);
    const int hd_l = c->n_head * d_l, kvd_l = kv_l * d_l;
    const int q_mult = c->q_gate[l] ? 2 : 1;
    const int a = f->session->attn_idx[l];
    const int has_idx_k = (c->indexer_kpool > 0 && L->index_k_proj.w && f->session->idx_k_raw && f->session->idx_k_pool);
    float *b0 = e->scratch_b[0], *b1 = e->scratch_b[1], *b2 = e->scratch_b[2], *b3 = e->scratch_b[3];

    if (!ha_ready && xellm_gpu_quant_f16(e->gpu, cur, E, e->act_f16_buf, E, n, E) != 0) return -1;
    mm_task t1[4] = {
        { &L->q, b0, q_mult * hd_l },
        { &L->k, b1, kvd_l },
        { &L->v, b2, kvd_l }
    };
    int nt1 = 3;
    if (has_idx_k) t1[nt1++] = (mm_task){ &L->index_k_proj, ws, c->indexer_head_dim };
    if (xellm_gpu_mm_q_f16_async(e->gpu, t1, nt1, e->act_f16_buf, E, n) != 0) return -1;

    float *q_ptr = b0;
    const float *g_in = NULL;
    int ld_gate = c->n_head;
    if (c->q_gate[l]) {
        if (xellm_gpu_split_q_gate(e->gpu, b0, 2 * hd_l, b3, hd_l, n, c->n_head, d_l) != 0) return -1;
        q_ptr = b3; g_in = b0; ld_gate = 2 * hd_l;
    }
    const int r_dim = c->rope_dim > 0 ? c->rope_dim : d_l;
    if (xellm_gpu_attn_qk_prep_rope(e->gpu, q_ptr, hd_l, b1, kvd_l, b2, kvd_l, L->q_norm, L->k_norm,
                                  e->inv_freq_f32, f->session->k_cache[a], f->session->v_cache[a],
                                  f->pos0, c->window[l], f->session->cap_a[a],
                                  n, c->n_head, kv_l, d_l, c->eps, c->v_norm, r_dim) != 0)
        return -1;
    float sc = c->attn_scale > 0.0f ? c->attn_scale : 1.0f / sqrtf((float)d_l);
    if (xellm_gpu_attn_flash(e->gpu, q_ptr, hd_l, f->session->k_cache[a], f->session->v_cache[a], g_in, ld_gate,
                           NULL, hd_l, e->act_f16_buf, f->pos0, c->window[l], f->session->cap_a[a], sc,
                           n, c->n_head, kv_l, d_l) != 0)
        return -1;
    mm_task t2[] = { { &L->o, block_out, E } };
    if (xellm_gpu_mm_q_f16_async(e->gpu, t2, 1, e->act_f16_buf, hd_l, n) != 0) return -1;
    int idx_k_cpu_fallback = 0;
    if (has_idx_k) {
        const int idx_gpu_ok = f->session->idx_k_raw_is_gpu && f->session->idx_k_pool_is_gpu &&
                               f->session->idx_k_raw_is_gpu[a] && f->session->idx_k_pool_is_gpu[a] &&
                               L->index_k_norm && e->inv_freq_f32;
        if (!idx_gpu_ok ||
            xellm_gpu_q4_qsa_update_kpool(e->gpu, ws, f->session->idx_k_raw[a], f->session->idx_k_pool[a],
                                        L->index_k_norm, e->inv_freq_f32,
                                        f->pos0, n, c->indexer_kpool, c->indexer_head_dim,
                                        r_dim, c->eps) != 0) {
            idx_k_cpu_fallback = 1;
        }
    }
    if (sync || idx_k_cpu_fallback) {
        if (xellm_gpu_sync(e->gpu) != 0) return -1;
        if (idx_k_cpu_fallback) ops_q4_qsa_update_kpool(f, a, ws);
        if (pending_out) *pending_out = 0;
    } else if (pending_out) {
        *pending_out = 1;
    }
    return 0;
}

int run_q4_attn_dense_gpu(xellm_fwd_ctx *f, const float *cur, float *block_out, float *ws) {
    return run_q4_attn_dense_gpu_ex(f, cur, block_out, ws, 0, 1, NULL);
}

static int q4_gpu_sync_abort(xellm_gpu *g, const xellm_fwd_ctx *f) {
    const volatile sig_atomic_t *af =
        (f->session && f->session->abort_flag &&
         ((f->n_tok > 1 && !f->conv_snaps) ? *f->session->abort_flag != 0 : *f->session->abort_flag >= 2))
            ? f->session->abort_flag : NULL;
    int rc = xellm_gpu_sync_cb(g, NULL, NULL, af);
    return rc == -2 ? -3 : rc;
}

#define Q4_SYNC_PENDING() do { if (gpu_pending) { if (q4_gpu_sync_abort(e->gpu, f) != 0) return -3; gpu_pending = 0; } } while (0)

static int q4_hc_mix_auto(xellm_fwd_ctx *f, int gpu_q4, int *gpu_pending,
                          const float *res_hc, const float *w_norm,
                          const qmat *w_di, const qmat *w_dn, const qmat *w_ij, const qmat *w_up,
                          float *mixed_out, float *inject_out, float *ws) {
    xellm_engine *e = f->engine;
    if (gpu_q4 && run_q4_hc_mix_gpu(f, res_hc, w_norm, w_di, w_dn, w_ij, w_up,
                                    mixed_out, e->act_f16_buf, inject_out, ws) == 0) {
        *gpu_pending = 1;
        return 1;
    }
    if (*gpu_pending) {
        if (q4_gpu_sync_abort(e->gpu, f) != 0) return -1;
        *gpu_pending = 0;
    }
    ops_q4_hc_mix(f, res_hc, w_norm, w_di, w_dn, w_ij, w_up, mixed_out, inject_out, ws);
    return 0;
}

static int q4_hc_combine_auto(xellm_fwd_ctx *f, int gpu_q4, int *gpu_pending,
                              float *res_hc, const float *block_out, const float *inject) {
    xellm_engine *e = f->engine;
    if (gpu_q4 && xellm_gpu_q4_hc_combine(e->gpu, res_hc, block_out, inject, f->n_tok, f->cfg->n_embd, f->cfg->hc_count) == 0) {
        *gpu_pending = 1;
        return 0;
    }
    if (*gpu_pending) {
        if (q4_gpu_sync_abort(e->gpu, f) != 0) return -3;
        *gpu_pending = 0;
    }
    ops_q4_hc_combine(f, res_hc, block_out, inject);
    return 0;
}

static void q4_attn_cpu(xellm_fwd_ctx *f, const float *cur, float *block_out, float *ws) {
    xellm_engine *e = f->engine;
    const xellm_config *c = f->cfg;
    const xellm_layer *L = f->layer_w;
    const int l = f->layer, E = c->n_embd;
    const int kv_l = xellm_layer_kv_head(c, l), d_l = xellm_layer_head_dim(c, l);
    const int hd_l = c->n_head * d_l, kvd_l = kv_l * d_l;
    const int q_mult = c->q_gate[l] ? 2 : 1;
    float *b0 = e->scratch_b[0], *b1 = e->scratch_b[1], *b2 = e->scratch_b[2], *b3 = e->scratch_b[3];
    ops_quant(f, cur, E, E);
    mm_task t1[3] = {
        { &L->q, b0, q_mult * hd_l },
        { &L->k, b1, kvd_l },
        { &L->v, b2, kvd_l }
    };
    ops_mm(f, t1, 3);
    float *q_ptr = b0;
    const float *g_in = NULL;
    int ld_gate = c->n_head;
    if (c->q_gate[l]) {
        ops_split_q_gate(f, b0, b3, hd_l);
        q_ptr = b3; g_in = b0; ld_gate = 2 * hd_l;
    }
    ops_qk_prep(f, q_ptr, b1, b2);
    if (c->indexer_kpool > 0)
        ops_q4_qsa_attention(f, cur, q_ptr, g_in, b2, ws);
    else
        ops_attention_ex(f, q_ptr, g_in, ld_gate, b2);
    ops_quant(f, b2, hd_l, hd_l);
    mm_task t2[] = { { &L->o, block_out, E } };
    ops_mm(f, t2, 1);
}

int run_chunk_qwen4exp(xellm_fwd_ctx *f, const int32_t *tok, const float *embd, float *logits) {
    xellm_engine *e = f->engine; const xellm_model *m = f->model; const xellm_config *c = f->cfg;
    const int n = f->n_tok, E = c->n_embd, hc = c->hc_count, hc_dim = hc * E;

    const size_t need_bytes = q4_scratch_alloc(e, c, n, f->pos0 + n + 64, NULL, NULL, NULL, NULL, NULL, NULL);
    if (ensure_q4_buf(e, need_bytes) != 0) return -1;
    float *res_hc, *cur, *block_out, *inject, *ws;
    q4_scratch_alloc(e, c, n, f->pos0 + n + 64, e->q4_buf, &res_hc, &cur, &block_out, &inject, &ws);
    float *b0 = e->scratch_b[0], *b1 = e->scratch_b[1], *b2 = e->scratch_b[2], *b3 = e->scratch_b[3];

    if (f->session->tok_hist) {
        for (int t = 0; t < n; t++)
            f->session->tok_hist[f->pos0 + t] = tok ? tok[t] : c->ple_image_id;
    }
    if (embd) memcpy(e->act_x, embd, (size_t)n * E * sizeof(float));
    else      ops_embed(f, tok);

    for (int t = 0; t < n; t++) {
        const float *xp = e->act_x + (size_t)t * E;
        for (int s = 0; s < hc; s++)
            memcpy(res_hc + ((size_t)t * hc + s) * E, xp, (size_t)E * sizeof(float));
    }

    const int pr = e->prof_on, pm = n > 1 ? 1 : 0;
    const int gpu_q4 = xellm_engine_gpu_active(e) && e->act_f16 && !e->fp16 &&
                       e->ha_is_gpu && e->q4_buf_is_gpu && !fw_had_block(f) &&
                       (e->gpu_mode == 2 || n >= e->gpu_min_n);
    pool_set_spin(e->pool, !gpu_q4);
    if (gpu_q4) pool_park(e->pool);
    int gpu_pending = 0;
    double pt = pr ? xellm_prof_now() : 0.0;
#define Q4PT(fld) do { if (pr) { double _n = xellm_prof_now(); e->q4_prof[pm].fld += _n - pt; pt = _n; } } while (0)

    for (int l = 0; l < c->n_layer; l++) {
        if (f->session && f->session->abort_flag &&
            (*f->session->abort_flag >= 2 || (f->n_tok > 1 && !f->conv_snaps && *f->session->abort_flag))) {
            if (gpu_pending) (void)q4_gpu_sync_abort(e->gpu, f);
            return -3;
        }
        const xellm_layer *L = &m->layer[l];
        f->layer_w = L; f->layer = l;

        if (l == c->ple_layer) {
            Q4_SYNC_PENDING();
            if (pr) pt = xellm_prof_now();
            ops_q4_ple(f, tok, res_hc, ws);
            Q4PT(ple);
        }

        if (pr) pt = xellm_prof_now();
        int hc_attn_gpu_ok = q4_hc_mix_auto(f, gpu_q4, &gpu_pending, res_hc, L->hc_attn_norm,
                                            &L->hc_attn_down_inject, &L->hc_attn_down,
                                            &L->hc_attn_inject, &L->hc_attn_up, cur, inject, ws);
        if (hc_attn_gpu_ok < 0) return -3;
        Q4PT(hc);

        if (c->kind[l] == L_GDN) {
            if (gpu_q4 && !f->conv_snaps && f->session->gdn_is_gpu &&
                run_q4_gdn_gpu_ex(f, cur, block_out, hc_attn_gpu_ok, 0) == 0) {
                gpu_pending = 1;
                Q4PT(gdn);
            } else {
                Q4_SYNC_PENDING();
                const int CC = c->ssm_conv_channels, DI = c->ssm_d_inner;
                const int Hv = c->ssm_dt_rank, S = c->ssm_d_state;
                ops_quant(f, cur, E, E);
                if (L->attn_qkv_gate.w) {
                    mm_task t1[] = { { &L->attn_qkv_gate, b0, CC + DI } };
                    ops_mm(f, t1, 1);
                    for (int t = 0; t < n; t++) {
                        memcpy(b1 + (size_t)t * DI, b0 + (size_t)t * (CC + DI) + CC, (size_t)DI * sizeof(float));
                        if (t > 0) memmove(b0 + (size_t)t * CC, b0 + (size_t)t * (CC + DI), (size_t)CC * sizeof(float));
                    }
                } else {
                    mm_task t1[] = { { &L->in_proj, b0, CC }, { &L->gate, b1, DI } };
                    ops_mm(f, t1, 2);
                }
                float *dec = b3, *bet = b3 + (size_t)n * Hv;
                if (L->ssm_beta_alpha.w) {
                    float *ba = bet + (size_t)n * Hv;
                    mm_task tba[] = { { &L->ssm_beta_alpha, ba, 2 * Hv } };
                    ops_mm(f, tba, 1);
                    ops_gdn_prep_beta_alpha_proj(f, ba, dec, bet);
                } else {
                    ops_gdn_prep_from_norm(f, cur, E, dec, bet);
                }
                const int gi = f->session->gdn_idx[l];
                float *g_conv = f->session->gdn_conv + (size_t)gi * (c->conv_k - 1) * CC;
                float *g_st   = f->session->gdn + (size_t)gi * Hv * S * S;
                ops_gdn_conv_silu_qk(f, b0, g_conv);
                ops_gdn_step(f, b0, dec, bet, g_st, b2);
                ops_gdn_norm_gate(f, b2, b1, b0);
                ops_quant(f, b0, DI, DI);
                mm_task t2[] = { { &L->out_proj, block_out, E } };
                ops_mm(f, t2, 1);
                Q4PT(gdn);
            }
        } else {
            const int a = f->kc_override ? -1 : f->session->attn_idx[l];
            const int attn_gpu_ok = gpu_q4 && !f->conv_snaps && a >= 0 &&
                                    !(f->session && f->session->n_images > 0) &&
                                    f->session->kc_is_gpu && f->session->vc_is_gpu &&
                                    f->session->kc_is_gpu[a] && f->session->vc_is_gpu[a] &&
                                    !f->kv_readonly && f->session->kv_eb == 2 &&
                                    (c->indexer_kpool == 0 || f->pos0 + n <= c->indexer_top_k);
            if (attn_gpu_ok &&
                run_q4_attn_dense_gpu_ex(f, cur, block_out, ws, hc_attn_gpu_ok, 0, &gpu_pending) == 0) {
                Q4PT(qsa);
            } else {
                Q4_SYNC_PENDING();
                q4_attn_cpu(f, cur, block_out, ws);
                Q4PT(qsa);
            }
        }

        if (q4_hc_combine_auto(f, gpu_q4, &gpu_pending, res_hc, block_out, inject) != 0) return -3;
        int hc_ffn_gpu_ok = q4_hc_mix_auto(f, gpu_q4, &gpu_pending, res_hc, L->hc_ffn_norm,
                                           &L->hc_ffn_down_inject, &L->hc_ffn_down,
                                           &L->hc_ffn_inject, &L->hc_ffn_up, cur, inject, ws);
        if (hc_ffn_gpu_ok < 0) return -3;
        Q4PT(hc);
        Q4_SYNC_PENDING();
        gpu_pending = ops_q4_moe_ex(f, cur, block_out, ws, hc_ffn_gpu_ok, !gpu_q4);
        if (pr) pt = xellm_prof_now();
        if (q4_hc_combine_auto(f, gpu_q4, &gpu_pending, res_hc, block_out, inject) != 0) return -3;
        Q4PT(hc);

        if (f->n_tok > 1 && !f->conv_snaps && f->session && f->session->layer_cb)
            f->session->layer_cb(f->session->layer_cb_user, l + 1, c->n_layer);
    }

    if (f->mtp_h_out) {
        Q4_SYNC_PENDING();
        memcpy(f->mtp_h_out, res_hc, (size_t)n * hc_dim * sizeof(float));
    }
    if (pr) pt = xellm_prof_now();
    int head_hc_rc = q4_hc_mix_auto(f, gpu_q4, &gpu_pending, res_hc, m->hc_head_norm,
                                    NULL, &m->hc_head_down, NULL, &m->hc_head_up, e->act_x, NULL, ws);
    if (head_hc_rc < 0) return -3;
    Q4_SYNC_PENDING();
#undef Q4_SYNC_PENDING
    Q4PT(hc);
    if (logits) ops_head(f, logits);
    Q4PT(head);
    if (pr) { e->q4_prof[pm].calls++; e->q4_prof[pm].toks += n; }
#undef Q4PT
    if (f->session && f->session->abort_flag && *f->session->abort_flag >= 2) return -3;
    return 0;
}

int mtp_run_qwen4exp(xellm_session *s, const int32_t *tok, const float *h_prev, int n,
                     int pos0, float *logits, float *h_next_out) {
    if (n < 1) return 0;
    if (xellm_mtp_reserve_kv(s, pos0 + n)) return -1;
    xellm_engine *e = s->engine;
    double prof_start = e->prof_on ? xellm_prof_now() : 0;
    const xellm_model *m = e->model;
    const xellm_mtp *mtp = &m->mtp;
    const xellm_config *c = &m->cfg;
    const int E = mtp->n_embd, hc = c->hc_count, hc_dim = hc * E;
    xellm_config mc = *c;
    mc.n_layer = 1;
    mc.kind[0] = L_ATTN;
    mc.window[0] = 0;
    mc.kv_head[0] = mtp->kv_head[0];
    mc.head_dim_l[0] = mtp->head_dim[0];
    mc.n_kv_head = mtp->kv_head[0];
    mc.head_dim = mtp->head_dim[0];
    mc.rope_dim = mtp->rope_dim[0];
    mc.rope_base = mtp->rope_base[0];
    mc.q_gate[0] = mtp->q_gate[0];
    mc.ffn_act = mtp->ffn_act;
    mc.attn_scale = mtp->attn_scale[0];
    mc.final_logit_softcap = 0.0f;

    const xellm_layer *L = &mtp->layer[0];
    float *b0 = e->scratch_b[0], *b1 = e->scratch_b[1], *b3 = e->scratch_b[3];
    pool_set_spin(e->pool, 1);

    for (int off = 0; off < n; off += e->max_batch) {
        int cn = n - off < e->max_batch ? n - off : e->max_batch;
        const size_t need_bytes = q4_scratch_alloc(e, &mc, cn, pos0 + off + cn + 64, NULL, NULL, NULL, NULL, NULL, NULL);
        if (ensure_q4_buf(e, need_bytes) != 0) return -1;
        float *res_hc, *cur, *block_out, *inject, *ws;
        q4_scratch_alloc(e, &mc, cn, pos0 + off + cn + 64, e->q4_buf, &res_hc, &cur, &block_out, &inject, &ws);

        xellm_fwd_ctx mf = { 0 };
        mf.engine = e; mf.session = s; mf.model = m; mf.cfg = &mc; mf.n_tok = cn; mf.pos0 = pos0 + off;
        mf.layer_w = L; mf.layer = 0;
        mf.kc_override = s->mtp_kc; mf.vc_override = s->mtp_vc; mf.kv_cap_override = s->mtp_cap;
        mf.kv_override_fmt_set = 1; mf.kv_override_fmt = (s->mtp_kv_eb == 4) ? XELLM_KV_FMT_F32 : XELLM_KV_FMT_F16;
        mf.ifreq_override = s->mtp_inv_freq;
        mf.idx_k_raw_override = s->mtp_idx_k_raw;
        mf.idx_k_pool_override = s->mtp_idx_k_pool;
        mf.no_had = 1;

        ops_embed_to(m, tok + off, cn, 1.0f, b0, E);
        for (int t = 0; t < cn; t++)
            ops_rmsnorm(b0 + (size_t)t * E, mtp->enorm, cur + (size_t)t * E, E, mc.eps);
        for (int s_i = 0; s_i < hc; s_i++) {
            for (int t = 0; t < cn; t++) {
                float *row = b3 + (size_t)t * (2 * E);
                memcpy(row, cur + (size_t)t * E, (size_t)E * sizeof(float));
                ops_rmsnorm(h_prev + ((size_t)(off + t) * hc + s_i) * E,
                            mtp->hnorm + (size_t)s_i * E, row + E, E, mc.eps);
            }
            ops_quant(&mf, b3, 2 * E, 2 * E);
            mm_task tp[] = { { &mtp->eh_proj, b1, E } };
            ops_mm(&mf, tp, 1);
            for (int t = 0; t < cn; t++)
                memcpy(res_hc + ((size_t)t * hc + s_i) * E, b1 + (size_t)t * E, (size_t)E * sizeof(float));
        }

        ops_q4_hc_mix(&mf, res_hc, L->hc_attn_norm,
                      &L->hc_attn_down_inject, &L->hc_attn_down, &L->hc_attn_inject, &L->hc_attn_up,
                      cur, inject, ws);
        q4_attn_cpu(&mf, cur, block_out, ws);
        ops_q4_hc_combine(&mf, res_hc, block_out, inject);

        ops_q4_hc_mix(&mf, res_hc, L->hc_ffn_norm,
                      &L->hc_ffn_down_inject, &L->hc_ffn_down, &L->hc_ffn_inject, &L->hc_ffn_up,
                      cur, inject, ws);
        ops_q4_moe(&mf, cur, block_out, ws);
        ops_q4_hc_combine(&mf, res_hc, block_out, inject);

        if (off + cn == n) {
            const float *last_res = res_hc + (size_t)(cn - 1) * hc_dim;
            if (h_next_out)
                memcpy(h_next_out, last_res, (size_t)hc_dim * sizeof(float));
            if (logits) {
                xellm_fwd_ctx hf = mf;
                hf.n_tok = 1;
                ops_q4_hc_mix(&hf, last_res, mtp->hc_head_norm, NULL, &mtp->hc_head_down, NULL, &mtp->hc_head_up,
                              e->act_x, NULL, ws);
                hf.head_w = m->output_w;
                hf.head_qm = &m->output_qm;
                hf.head_type = m->output_type;
                hf.head_norm = NULL;
                double head_start = e->prof_on ? xellm_prof_now() : 0;
                ops_head(&hf, logits);
                if (e->prof_on) e->mtp_prof.qwen_head += xellm_prof_now() - head_start;
            }
        }
    }
    if (e->prof_on) { e->mtp_prof.qwen_total += xellm_prof_now() - prof_start; if (n <= 16) e->mtp_prof.qwen_batch[n]++; }
    return 0;
}
