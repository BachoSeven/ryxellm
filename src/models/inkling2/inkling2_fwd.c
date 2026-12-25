#include "inkling2/inkling2.h"
#include "moe_gpu.h"
#include "ops_simd.h"
#include "arena.h"
#include <math.h>
#include <string.h>

typedef struct {
    float *blocks_buf, *prelude, *prelude_blocks_buf, *bank_buf, *bank_out;
    float *messages, *inputs, *cur_save, *table_tmp, *moe_logits;
    int32_t *moe_ids;
    float *moe_weights, *moe_h;
    block_q8 *moe_hq;
    float *moe_out, *ctrl_gate, *ctrl_gf;
    float *conv_snaps;
    size_t conv_floats;
    int max_blocks, sconv_stride, eff_step;
} inkling_workspace;

static int imax(int a, int b) { return a > b ? a : b; }

static size_t ink_ws_alloc(const xellm_config *c, int n, void *base, inkling_workspace *ws) {
    const int E = c->n_embd;
    const int n_phys = c->n_phys_layer > 0 ? c->n_phys_layer : c->n_layer;
    const int blk_sz = c->attn_res_block_size > 0 ? c->attn_res_block_size : 6;
    const int max_blocks = (n_phys + blk_sz - 1) / blk_sz + 2;
    const int n_ext = c->n_rel_extent > 0 ? c->n_rel_extent : 1024;
    const int hd = c->n_head * c->head_dim, kvd = c->n_kv_head * c->head_dim;
    const int gf_sz = imax(2 * E, c->n_head + hd + 2 * kvd);
    const int nb_ff = c->n_ff_exp / QK;
    xellm_arena a = xellm_arena_init(base, base ? SIZE_MAX : 0);
    inkling_workspace tmp = { 0 };
    tmp.blocks_buf         = XELLM_ARENA_ALLOC(&a, (size_t)max_blocks * n * E, float);
    tmp.prelude            = XELLM_ARENA_ALLOC(&a, (size_t)n * E, float);
    tmp.prelude_blocks_buf = XELLM_ARENA_ALLOC(&a, (size_t)max_blocks * n * E, float);
    tmp.bank_buf           = XELLM_ARENA_ALLOC(&a, (size_t)max_blocks * n * E, float);
    tmp.bank_out           = XELLM_ARENA_ALLOC(&a, (size_t)n * E, float);
    tmp.messages           = XELLM_ARENA_ALLOC(&a, (size_t)4 * n * E, float);
    tmp.inputs             = XELLM_ARENA_ALLOC(&a, (size_t)3 * n * E, float);
    tmp.cur_save           = XELLM_ARENA_ALLOC(&a, (size_t)n * E, float);
    tmp.ctrl_gf            = XELLM_ARENA_ALLOC(&a, (size_t)n * gf_sz, float);
    tmp.table_tmp          = XELLM_ARENA_ALLOC(&a, (size_t)n * c->n_head * n_ext, float);
    tmp.moe_logits         = XELLM_ARENA_ALLOC(&a, (size_t)n * c->n_expert, float);
    tmp.moe_ids            = XELLM_ARENA_ALLOC(&a, (size_t)n * c->n_expert_used, int32_t);
    tmp.moe_weights        = XELLM_ARENA_ALLOC(&a, (size_t)n * c->n_expert_used, float);
    tmp.moe_h              = XELLM_ARENA_ALLOC(&a, (size_t)n * c->n_expert_used * c->n_ff_exp, float);
    tmp.moe_hq             = XELLM_ARENA_ALLOC(&a, (size_t)n * c->n_expert_used * nb_ff, block_q8);
    tmp.moe_out            = XELLM_ARENA_ALLOC(&a, (size_t)n * E, float);
    tmp.ctrl_gate          = XELLM_ARENA_ALLOC(&a, (size_t)n * (E + c->loop_gate_rank), float);
    if (ws) *ws = tmp;
    return xellm_arena_size(&a);
}

size_t xellm_ink_buf_per_tok(const xellm_config *c) {
    if (c->arch != ARCH_INKLING2 && c->arch != ARCH_INKLING2_LOOP) return 0;
    return ink_ws_alloc(c, 1, NULL, NULL) + 64 * sizeof(float);
}

size_t xellm_ink_buf_per_tok_engine(const xellm_engine *e) {
    return xellm_ink_buf_per_tok(&e->model->cfg);
}

int xellm_ink_sconv_stride(const xellm_config *c) {
    int max_kvd = c->n_kv_head * c->head_dim;
    for (int l = 0; l < c->n_layer; l++) {
        int kvd = xellm_layer_kv_head(c, l) * xellm_layer_head_dim(c, l);
        if (kvd > max_kvd) max_kvd = kvd;
    }
    return 2 * max_kvd + 2 * c->n_embd;
}

static inline void ink_emit_moe_trace(const xellm_fwd_ctx *f, int phys_layer, const inkling_workspace *ws) {
    if (f->session && f->session->moe_trace_cb)
        f->session->moe_trace_cb(f->session->moe_trace_user, f->pos0, f->n_tok, phys_layer, ws->eff_step,
                           f->cfg->n_expert, f->cfg->n_expert_used, ws->moe_ids, ws->moe_weights);
}

static void run_ink_layer(xellm_fwd_ctx *f, int il, int ip, float *cur, float **blocks, int *n_blocks,
                          const float *messages, inkling_workspace *ws) {
    xellm_engine *e = f->engine;
    const xellm_config *c = f->cfg;
    const xellm_layer *L = &f->model->layer[ip];
    const int n = f->n_tok, E = c->n_embd;
    const int is_swa = c->window[il] > 0;
    const int H = c->n_head, KV = xellm_layer_kv_head(c, il), D = xellm_layer_head_dim(c, il);
    const int HD = H * D, KVD = KV * D;
    float *b0 = e->scratch_b[0], *b1 = e->scratch_b[1], *b2 = e->scratch_b[2], *b3 = e->scratch_b[3];
    float *sconv_st = f->session->conv + (size_t)il * (size_t)(c->conv_k - 1) * (size_t)ws->sconv_stride;

    f->layer = il;
    f->layer_w = L;
    memcpy(ws->cur_save, cur, (size_t)n * E * sizeof(float));

    float *in0 = ws->inputs;
    float *in1 = ws->inputs + (size_t)n * E;
    float *in2 = ws->inputs + (size_t)2 * n * E;
    if (L->attn_res_query) {
        if (is_swa) {
            ops_ink_mix(f, (const float *const *)blocks, *n_blocks, cur, L->attn_res_query, 1, in0);
            if (messages) {
                memcpy(in1, in0, (size_t)n * E * sizeof(float));
                memcpy(in2, in0, (size_t)n * E * sizeof(float));
            }
        } else {
            ops_ink_mix(f, (const float *const *)blocks, *n_blocks, cur, L->attn_res_query, 3, ws->inputs);
        }
    } else {
        memcpy(in0, cur, (size_t)n * E * sizeof(float));
        if (messages) {
            memcpy(in1, cur, (size_t)n * E * sizeof(float));
            memcpy(in2, cur, (size_t)n * E * sizeof(float));
        }
    }

    if (messages) {
        ops_ink_control(f, in0, messages,                    0, in0, ws->ctrl_gate, ws->ctrl_gf);
        ops_ink_control(f, in1, messages + (size_t)n * E,     1, in1, ws->ctrl_gate, ws->ctrl_gf);
        ops_ink_control(f, in2, messages + (size_t)2 * n * E, 2, in2, ws->ctrl_gate, ws->ctrl_gf);
    }

    if (is_swa && messages) {
        for (int t = 0; t < n; t++) {
            ops_rmsnorm(in0 + (size_t)t * E, L->attn_norm, in0 + (size_t)t * E, E, c->eps);
            ops_rmsnorm(in1 + (size_t)t * E, L->attn_norm, in1 + (size_t)t * E, E, c->eps);
            ops_rmsnorm(in2 + (size_t)t * E, L->attn_norm, in2 + (size_t)t * E, E, c->eps);
        }
    } else if (is_swa) {
        for (int t = 0; t < n; t++)
            ops_rmsnorm(in0 + (size_t)t * E, L->attn_norm, in0 + (size_t)t * E, E, c->eps);
        in1 = in0;
        in2 = in0;
    } else {
        for (int t = 0; t < n; t++) {
            ops_rmsnorm(in0 + (size_t)t * E, L->q_inp_norm, in0 + (size_t)t * E, E, c->eps);
            ops_rmsnorm(in1 + (size_t)t * E, L->k_inp_norm, in1 + (size_t)t * E, E, c->eps);
            ops_rmsnorm(in2 + (size_t)t * E, L->v_inp_norm, in2 + (size_t)t * E, E, c->eps);
        }
    }

    ops_quant(f, in0, E, E);
    mm_task t_q[] = {
        { &L->q,         b0, HD },
        { &L->attn_rel,  b1, c->n_rel * H },
        { &L->sink_proj, b2, H },
        { &L->gate,      b3, HD },
    };
    ops_mm(f, t_q, 4);
    float *sinks_save = ws->ctrl_gf;
    float *gate_save  = ws->ctrl_gf + (size_t)n * H;
    memcpy(sinks_save, b2, (size_t)n * H * sizeof(float));
    memcpy(gate_save,  b3, (size_t)n * HD * sizeof(float));

    ops_quant(f, in1, E, E);
    if (is_swa) {
        mm_task t_k[] = { { &L->k, b2, KVD } };
        ops_mm(f, t_k, 1);
    } else {
        mm_task t_k[] = { { &L->k, b2, KVD }, { &L->k_conv_proj, b3, c->conv_k * KV } };
        ops_mm(f, t_k, 2);
    }
    ops_ink_convolve(f, b2, KVD, L->k_conv, is_swa ? NULL : b3, KV, sconv_st, ws->sconv_stride, 0);
    ops_ink_clip_tau(f, b2, D, KV, NULL, c->qk_clip, 0);

    ops_quant(f, in2, E, E);
    if (is_swa) {
        mm_task t_v[] = { { &L->v, b3, KVD } };
        ops_mm(f, t_v, 1);
    } else {
        mm_task t_v[] = { { &L->v, b3, KVD }, { &L->v_conv_proj, cur, c->conv_k * KV } };
        ops_mm(f, t_v, 2);
    }
    ops_ink_convolve(f, b3, KVD, L->v_conv, is_swa ? NULL : cur, KV, sconv_st, ws->sconv_stride, KVD);
    ops_ink_kv_store(f, b2, b3);

    ops_ink_clip_tau(f, b0, D, H, L->q_clip, c->qk_clip, !is_swa);
    ops_ink_clip_tau(f, b1, c->n_rel, H, L->rel_clip, c->rel_clip, !is_swa);
    ops_ink_attn(f, b0, b1, sinks_save, gate_save, b2, ws->table_tmp);

    ops_quant(f, b2, HD, HD);
    mm_task t_o[] = { { &L->o, b0, E } };
    ops_mm(f, t_o, 1);
    ops_ink_convolve(f, b0, E, L->attn_post_conv, NULL, 0, sconv_st, ws->sconv_stride, 2 * KVD);

    if (ip % c->attn_res_block_size == 0) {
        float *blk_dst = ws->blocks_buf + (size_t)(*n_blocks) * n * E;
        memcpy(blk_dst, ws->cur_save, (size_t)n * E * sizeof(float));
        blocks[*n_blocks] = blk_dst;
        (*n_blocks)++;
        memcpy(cur, b0, (size_t)n * E * sizeof(float));
    } else {
        for (int i = 0; i < n * E; i++) cur[i] = ws->cur_save[i] + b0[i];
    }

    memcpy(ws->cur_save, cur, (size_t)n * E * sizeof(float));
    ops_ink_mix(f, (const float *const *)blocks, *n_blocks, cur, L->ffn_res_query, 1, b0);
    if (messages)
        ops_ink_control(f, b0, messages + (size_t)3 * n * E, 3, b0, ws->ctrl_gate, ws->ctrl_gf);
    for (int t = 0; t < n; t++)
        ops_rmsnorm(b0 + (size_t)t * E, L->ffn_norm, b1 + (size_t)t * E, E, c->eps);
    ops_ink_moe(f, b1, ws->moe_out, ws->moe_logits, ws->moe_ids, ws->moe_weights, ws->moe_h, ws->moe_hq);
    ink_emit_moe_trace(f, ip, ws);
    ops_ink_convolve(f, ws->moe_out, E, L->ffn_post_conv, NULL, 0, sconv_st, ws->sconv_stride, 2 * KVD + E);
    for (int i = 0; i < n * E; i++) cur[i] = ws->cur_save[i] + ws->moe_out[i];
}

static int ink_moe_gpu_grouped(xellm_fwd_ctx *f, const float *x_norm, float *out) {
    xellm_engine *e = f->engine;
    const xellm_config *c = f->cfg;
    const xellm_layer *L = f->layer_w;
    const qexps *gu = &L->ffn_gate_up_exps;
    const qexps *dn = &L->ffn_down_exps;
    const int n = f->n_tok, E = c->n_embd, FF = c->n_ff_exp, n_exp = c->n_expert, K = c->n_expert_used;

    if (!gu->rp_qs || !gu->rp_d || !dn->rp_qs || !dn->rp_d || !e->model->exp_rp_is_gpu)
        return -1;
    if ((gu->type != GT_NVFP4 && gu->type != GT_Q8_0 && gu->type != GT_IQ4_NL) ||
        (dn->type != GT_NVFP4 && dn->type != GT_Q8_0 && dn->type != GT_IQ4_NL) ||
        n_exp > 256 || !L->ffn_gate_inp)
        return -1;
    if (xellm_moe_gpu_ensure_stage(e) != 0) return -1;

    const int total_pairs = n * K;
    const int allow_tm32 = (gu->type == GT_IQ4_NL && dn->type == GT_IQ4_NL);
    const int tile_m = (allow_tm32 && total_pairs >= 2048) ? 32 : (total_pairs >= 1024) ? 16 : 8;
    const int a_max = n_exp < total_pairs ? n_exp : total_pairs;
    const int max_tiles = (total_pairs - a_max) / tile_m + a_max;

    xellm_arena ma = xellm_arena_init(e->moe_stage, e->moe_stage_bytes);
    uint16_t *moe_in_f16     = XELLM_ARENA_ALLOC_ALIGN(&ma, (size_t)total_pairs * E, uint16_t, 64);
    float    *moe_gu_out     = XELLM_ARENA_ALLOC_ALIGN(&ma, (size_t)total_pairs * 2 * FF, float, 64);
    uint16_t *moe_h_f16      = XELLM_ARENA_ALLOC_ALIGN(&ma, (size_t)total_pairs * FF, uint16_t, 64);
    float    *moe_dn_out     = XELLM_ARENA_ALLOC_ALIGN(&ma, (size_t)total_pairs * E, float, 64);
    float    *pair_scales    = XELLM_ARENA_ALLOC_ALIGN(&ma, total_pairs, float, 64);
    float    *scaled_weights = XELLM_ARENA_ALLOC_ALIGN(&ma, total_pairs, float, 64);
    int32_t  *moe_ids        = XELLM_ARENA_ALLOC_ALIGN(&ma, total_pairs, int32_t, 64);
    int32_t  *tok_batch_slot = XELLM_ARENA_ALLOC_ALIGN(&ma, total_pairs, int32_t, 64);
    int32_t  *pair_src_tok   = XELLM_ARENA_ALLOC_ALIGN(&ma, total_pairs, int32_t, 64);
    int32_t  *tiles          = XELLM_ARENA_ALLOC_ALIGN(&ma, (size_t)max_tiles * 4, int32_t, 64);
    int32_t  *n_tiles_ptr    = XELLM_ARENA_ALLOC_ALIGN(&ma, 1, int32_t, 64);
    if (!n_tiles_ptr) return -1;

    if (xellm_gpu_ink_moe_route_top8(e->gpu, x_norm, L->ffn_gate_inp, L->exp_probs_b, dn->scale,
                                   moe_ids, scaled_weights, n, E, n_exp, K, c->expert_weights_scale) != 0)
        return -1;
    if (xellm_gpu_ink_moe_bucket_plan(e->gpu, moe_ids, gu->scale, tok_batch_slot, pair_src_tok,
                                    pair_scales, tiles, n_tiles_ptr, total_pairs, K, n_exp, tile_m) != 0)
        return -1;
    if (xellm_gpu_ink_moe_scatter_in_f16(e->gpu, x_norm, pair_src_tok, moe_in_f16, E, total_pairs) != 0)
        return -1;
    if (gu->type == GT_IQ4_NL && (FF & 7) == 0 && (E % QK) == 0) {
        const size_t nb = (size_t)(E / QK);
        const uint8_t *u_wqs = (const uint8_t *)gu->rp_qs + (size_t)(FF / 8) * nb * 128;
        const uint16_t *u_wd = (const uint16_t *)gu->rp_d + (size_t)(FF / 8) * nb * 8;
        if (xellm_gpu_mm_iq4_nl_f16_grouped_gu_situ(e->gpu, gu->rp_qs, gu->rp_d, u_wqs, u_wd,
                                                   (uint64_t)gu->rp_qs_stride, (uint64_t)gu->rp_d_stride,
                                                   moe_h_f16, moe_in_f16, tiles, n_tiles_ptr, max_tiles,
                                                   FF, FF, E, tile_m,
                                                   pair_scales, c->situ_beta, c->situ_linear_beta) != 0)
            return -1;
    } else {
        if (xellm_gpu_mm_q_f16_grouped(e->gpu, gu->type, gu->rp_qs, gu->rp_d,
                                     (uint64_t)gu->rp_qs_stride, (uint64_t)gu->rp_d_stride,
                                     moe_gu_out, moe_in_f16, tiles, n_tiles_ptr, max_tiles,
                                     2 * FF, 2 * FF, E, tile_m) != 0)
            return -1;
        if (xellm_gpu_ink_situ_f16(e->gpu, moe_gu_out, moe_h_f16, pair_scales, total_pairs, FF,
                                 c->situ_beta, c->situ_linear_beta) != 0)
            return -1;
    }
    if (xellm_gpu_mm_q_f16_grouped(e->gpu, dn->type, dn->rp_qs, dn->rp_d,
                                 (uint64_t)dn->rp_qs_stride, (uint64_t)dn->rp_d_stride,
                                 moe_dn_out, moe_h_f16, tiles, n_tiles_ptr, max_tiles,
                                 E, E, FF, tile_m) != 0)
        return -1;
    if (xellm_gpu_ink_moe_scatter_add(e->gpu, out, moe_dn_out, tok_batch_slot, scaled_weights,
                                    n, K, E, 1) != 0)
        return -1;

    if (e->prof_on) {
        e->ink_moe_prof.calls++;
        e->ink_moe_prof.n_batches++;
    }
    return 0;
}

static int ink_moe_gpu(xellm_fwd_ctx *f, const float *x_norm, float *out, inkling_workspace *ws) {
    const qexps *gu = &f->layer_w->ffn_gate_up_exps;
    const qexps *dn = &f->layer_w->ffn_down_exps;
    if ((gu->type != GT_IQ4_NL && gu->type != GT_Q8_0 && gu->type != GT_Q4_0 && gu->type != GT_NVFP4) ||
        (dn->type != GT_IQ4_NL && dn->type != GT_Q8_0 && dn->type != GT_Q4_0 && dn->type != GT_NVFP4))
        return -1;

    ops_ink_moe_route(f, x_norm, ws->moe_logits, ws->moe_ids, ws->moe_weights);

    xellm_moe_gpu_cfg cfg = {
        .gate_up             = gu,
        .down_exp            = dn,
        .ids                 = ws->moe_ids,
        .weights             = ws->moe_weights,
        .fused_gu            = 1,
        .apply_gu_scale      = 1,
        .apply_dn_scale      = 1,
        .allow_pre_rp        = 1,
        .max_batch_pairs_cap = 1024,
        .situ_beta           = f->cfg->situ_beta,
        .situ_linear_beta    = f->cfg->situ_linear_beta,
    };
    return xellm_moe_gpu_run(f, x_norm, out, &cfg);
}

static int run_ink_layer_gpu(xellm_fwd_ctx *f, int il, int ip, float *cur, float **blocks, int *n_blocks,
                             const float *messages, inkling_workspace *ws) {
    xellm_engine *e = f->engine;
    const xellm_config *c = f->cfg;
    const xellm_layer *L = &f->model->layer[ip];
    const int n = f->n_tok, E = c->n_embd;
    const int is_swa = c->window[il] > 0;
    const int H = c->n_head, KV = xellm_layer_kv_head(c, il), D = xellm_layer_head_dim(c, il);
    const int HD = H * D, KVD = KV * D;
    const int a = f->session->attn_idx[il];
    float *b0 = e->scratch_b[0], *b1 = e->scratch_b[1], *b2 = e->scratch_b[2], *b3 = e->scratch_b[3];
    float *sconv_st = f->session->conv + (size_t)il * (size_t)(c->conv_k - 1) * (size_t)ws->sconv_stride;
    const size_t snap_layer_off = (size_t)il * (size_t)(c->conv_k - 1) * (size_t)ws->sconv_stride;
    const float inv_floor = 1.0f / (float)c->log_scale_floor;

    f->layer = il;
    f->layer_w = L;
    xellm_gpu_copy_f32(e->gpu, ws->cur_save, cur, (size_t)n * E);

    float *in0 = ws->inputs;
    float *in1 = ws->inputs + (size_t)n * E;
    float *in2 = ws->inputs + (size_t)2 * n * E;
    if (L->attn_res_query) {
        if (is_swa) {
            xellm_gpu_ink_mix(e->gpu, ws->blocks_buf, *n_blocks, cur, L->attn_res_query, 1, in0, n, E);
            if (messages) {
                xellm_gpu_copy_f32(e->gpu, in1, in0, (size_t)n * E);
                xellm_gpu_copy_f32(e->gpu, in2, in0, (size_t)n * E);
            }
        } else {
            xellm_gpu_ink_mix(e->gpu, ws->blocks_buf, *n_blocks, cur, L->attn_res_query, 3, ws->inputs, n, E);
        }
    } else {
        xellm_gpu_copy_f32(e->gpu, in0, cur, (size_t)n * E);
        if (messages) {
            xellm_gpu_copy_f32(e->gpu, in1, cur, (size_t)n * E);
            xellm_gpu_copy_f32(e->gpu, in2, cur, (size_t)n * E);
        }
    }

    if (messages) {
        xellm_gpu_ink_control(e->gpu, in0, messages,                    L->loop_ctrl_down[0], L->loop_ctrl_gain[0], L->loop_ctrl_forget[0], in0, ws->ctrl_gate, ws->ctrl_gf, n, E, c->loop_gate_rank);
        xellm_gpu_ink_control(e->gpu, in1, messages + (size_t)n * E,     L->loop_ctrl_down[1], L->loop_ctrl_gain[1], L->loop_ctrl_forget[1], in1, ws->ctrl_gate, ws->ctrl_gf, n, E, c->loop_gate_rank);
        xellm_gpu_ink_control(e->gpu, in2, messages + (size_t)2 * n * E, L->loop_ctrl_down[2], L->loop_ctrl_gain[2], L->loop_ctrl_forget[2], in2, ws->ctrl_gate, ws->ctrl_gf, n, E, c->loop_gate_rank);
    } else if (is_swa) {
        in1 = in0;
        in2 = in0;
    }

    xellm_gpu_rmsnorm_f16(e->gpu, in0, E, is_swa ? L->attn_norm : L->q_inp_norm, e->act_f16_buf, E, n, E, c->eps);
    mm_task t_q[] = {
        { &L->q,         b0, HD },
        { &L->attn_rel,  b1, c->n_rel * H },
        { &L->sink_proj, b2, H },
        { &L->gate,      b3, HD },
    };
    xellm_gpu_mm_q_f16_async(e->gpu, t_q, 4, e->act_f16_buf, E, n);
    float *sinks_save = ws->ctrl_gf;
    float *gate_save  = ws->ctrl_gf + (size_t)n * H;
    xellm_gpu_copy_f32(e->gpu, sinks_save, b2, (size_t)n * H);
    xellm_gpu_copy_f32(e->gpu, gate_save,  b3, (size_t)n * HD);

    if (!is_swa || messages)
        xellm_gpu_rmsnorm_f16(e->gpu, in1, E, is_swa ? L->attn_norm : L->k_inp_norm, e->act_f16_buf, E, n, E, c->eps);
    if (is_swa) {
        mm_task t_k[] = { { &L->k, b2, KVD } };
        xellm_gpu_mm_q_f16_async(e->gpu, t_k, 1, e->act_f16_buf, E, n);
    } else {
        mm_task t_k[] = { { &L->k, b2, KVD }, { &L->k_conv_proj, b3, c->conv_k * KV } };
        xellm_gpu_mm_q_f16_async(e->gpu, t_k, 2, e->act_f16_buf, E, n);
    }
    xellm_gpu_ink_convolve(e->gpu, b2, KVD, L->k_conv, is_swa ? NULL : b3, KV, sconv_st, ws->sconv_stride, 0, n, c->conv_k,
                         ws->conv_snaps, ws->conv_floats, snap_layer_off);
    xellm_gpu_ink_clip_tau(e->gpu, b2, D, KV, NULL, c->qk_clip, 0, f->pos0, c->log_scale_alpha, inv_floor, n);

    if (!is_swa || messages)
        xellm_gpu_rmsnorm_f16(e->gpu, in2, E, is_swa ? L->attn_norm : L->v_inp_norm, e->act_f16_buf, E, n, E, c->eps);
    if (is_swa) {
        mm_task t_v[] = { { &L->v, b3, KVD } };
        xellm_gpu_mm_q_f16_async(e->gpu, t_v, 1, e->act_f16_buf, E, n);
    } else {
        mm_task t_v[] = { { &L->v, b3, KVD }, { &L->v_conv_proj, cur, c->conv_k * KV } };
        xellm_gpu_mm_q_f16_async(e->gpu, t_v, 2, e->act_f16_buf, E, n);
    }
    xellm_gpu_ink_convolve(e->gpu, b3, KVD, L->v_conv, is_swa ? NULL : cur, KV, sconv_st, ws->sconv_stride, KVD, n, c->conv_k,
                         ws->conv_snaps, ws->conv_floats, snap_layer_off + (size_t)KVD);
    xellm_gpu_ink_kv_store_f16(e->gpu, b2, b3, f->session->k_cache[a], f->session->v_cache[a], f->pos0, f->session->win_a[a], f->session->cap_a[a], c->eps, n, KV, D);

    xellm_gpu_ink_clip_tau(e->gpu, b0, D, H, L->q_clip, c->qk_clip, !is_swa, f->pos0, c->log_scale_alpha, inv_floor, n);
    xellm_gpu_ink_clip_tau(e->gpu, b1, c->n_rel, H, L->rel_clip, c->rel_clip, !is_swa, f->pos0, c->log_scale_alpha, inv_floor, n);
    const int n_ext = c->window[il] > 0 ? c->window[il] : c->n_rel_extent;
    xellm_gpu_ink_rel_table(e->gpu, b1, L->rel_bias, sinks_save, ws->table_tmp, f->pos0, n, H, c->n_rel, n_ext);
    xellm_gpu_ink_attn_flash(e->gpu, b0, HD, f->session->k_cache[a], f->session->v_cache[a], ws->table_tmp, n_ext, sinks_save,
                           gate_save, HD, NULL, HD, e->act_f16_buf, f->pos0, f->session->win_a[a], f->session->cap_a[a],
                           1.0f / sqrtf((float)D), n, H, KV, D);

    mm_task t_o[] = { { &L->o, b0, E } };
    xellm_gpu_mm_q_f16_async(e->gpu, t_o, 1, e->act_f16_buf, HD, n);
    xellm_gpu_ink_convolve(e->gpu, b0, E, L->attn_post_conv, NULL, 0, sconv_st, ws->sconv_stride, 2 * KVD, n, c->conv_k,
                         ws->conv_snaps, ws->conv_floats, snap_layer_off + (size_t)2 * KVD);

    if (ip % c->attn_res_block_size == 0) {
        float *blk_dst = ws->blocks_buf + (size_t)(*n_blocks) * n * E;
        xellm_gpu_copy_f32(e->gpu, blk_dst, ws->cur_save, (size_t)n * E);
        blocks[*n_blocks] = blk_dst;
        (*n_blocks)++;
        xellm_gpu_copy_f32(e->gpu, cur, b0, (size_t)n * E);
    } else {
        xellm_gpu_add_f32(e->gpu, cur, ws->cur_save, b0, (size_t)n * E);
    }

    xellm_gpu_copy_f32(e->gpu, ws->cur_save, cur, (size_t)n * E);
    xellm_gpu_ink_mix(e->gpu, ws->blocks_buf, *n_blocks, cur, L->ffn_res_query, 1, b0, n, E);
    if (messages)
        xellm_gpu_ink_control(e->gpu, b0, messages + (size_t)3 * n * E, L->loop_ctrl_down[3], L->loop_ctrl_gain[3], L->loop_ctrl_forget[3], b0, ws->ctrl_gate, ws->ctrl_gf, n, E, c->loop_gate_rank);
    xellm_gpu_rmsnorm_f32(e->gpu, b0, E, L->ffn_norm, b1, E, n, E, c->eps);

    if (ink_moe_gpu_grouped(f, b1, ws->moe_out) != 0) {
        xellm_gpu_sync(e->gpu);
        if (ink_moe_gpu(f, b1, ws->moe_out, ws) != 0) {
            ops_ink_moe(f, b1, ws->moe_out, ws->moe_logits, ws->moe_ids, ws->moe_weights, ws->moe_h, ws->moe_hq);
        }
    }
    ink_emit_moe_trace(f, ip, ws);
    xellm_gpu_ink_convolve(e->gpu, ws->moe_out, E, L->ffn_post_conv, NULL, 0, sconv_st, ws->sconv_stride, 2 * KVD + E, n, c->conv_k,
                         ws->conv_snaps, ws->conv_floats, snap_layer_off + (size_t)2 * KVD + E);
    xellm_gpu_add_f32(e->gpu, cur, ws->cur_save, ws->moe_out, (size_t)n * E);
    return 0;
}

static void dspark_tap_step(xellm_fwd_ctx *f, int eff_step, const float *cur, int gpu_ink) {
    if (!f->dspark_tap) return;
    const int n_taps = f->dspark_n_taps;
    const int E = f->cfg->n_embd, n = f->n_tok;
    int synced = 0;
    for (int k = 0; k < n_taps; k++) {
        if (f->dspark_target_layers[k] == eff_step) {
            if (gpu_ink && !synced) { xellm_gpu_sync(f->engine->gpu); synced = 1; }
            for (int t = 0; t < n; t++) {
                memcpy(f->dspark_tap + ((size_t)t * n_taps + k) * E,
                       cur + (size_t)t * E, (size_t)E * sizeof(float));
            }
        }
    }
}

int run_chunk_inkling2(xellm_fwd_ctx *f, const int32_t *tok, const float *embd, float *logits) {
    xellm_engine *e = f->engine;
    const xellm_config *c = f->cfg;
    const int n = f->n_tok, E = c->n_embd;
    const int has_trace = (f->session && f->session->trace_cb != NULL);
    int gpu_ink = !has_trace && !f->kv_readonly && !f->kc_override &&
                  xellm_engine_gpu_active(e) && e->act_f16 && !e->fp16 &&
                  (e->gpu_mode == 2 || f->n_tok >= e->gpu_min_n) &&
                  f->session->kv_eb == 2 && c->head_dim == 128 &&
                  (E % QK) == 0 && (c->n_ff_exp % QK) == 0 &&
                  f->model->vec_is_gpu && e->ink_is_gpu && e->ha_is_gpu;
    if (gpu_ink && f->conv_snaps && f->conv_bytes > 0) {
        size_t need_snaps = (size_t)n * f->conv_bytes;
        if (need_snaps > f->session->conv_snaps_gpu_bytes) {
            int is_gpu = 0;
            float *buf = xellm_gpu_alloc_host(need_snaps, 4096, &is_gpu);
            if (buf && is_gpu) {
                xellm_gpu_free_host(f->session->conv_snaps_gpu, f->session->conv_snaps_gpu_is_gpu);
                f->session->conv_snaps_gpu = buf;
                f->session->conv_snaps_gpu_bytes = need_snaps;
                f->session->conv_snaps_gpu_is_gpu = is_gpu;
            } else {
                xellm_gpu_free_host(buf, is_gpu);
                gpu_ink = 0;
            }
        }
    }
    pool_set_spin(e->pool, !gpu_ink);
    const int n_phys = c->n_phys_layer > 0 ? c->n_phys_layer : c->n_layer;
    const int blk_sz = c->attn_res_block_size > 0 ? c->attn_res_block_size : 6;
    const int max_blocks = (n_phys + blk_sz - 1) / blk_sz + 2;

    inkling_workspace ws;
    ink_ws_alloc(c, n, e->ink_buf, &ws);
    ws.conv_snaps         = (gpu_ink && f->conv_snaps && f->conv_bytes > 0) ? f->session->conv_snaps_gpu : NULL;
    ws.conv_floats        = f->conv_bytes / sizeof(float);
    ws.max_blocks         = max_blocks;
    ws.sconv_stride       = xellm_ink_sconv_stride(c);

    if (embd) {
        memcpy(e->act_x, embd, (size_t)n * E * sizeof(float));
        if (f->model->tok_embd_norm) {
            for (int t = 0; t < n; t++)
                rmsnorm(e->act_x + (size_t)t * E, f->model->tok_embd_norm,
                        e->act_x + (size_t)t * E, E, c->eps);
        }
    } else {
        ops_embed(f, tok);
    }

    float *cur = e->act_x;
    float *blocks[64];
    int n_blocks = 0;

    const int is_loop = (c->arch == ARCH_INKLING2_LOOP);
    const int start = is_loop ? c->loop_start : n_phys;
    const int end   = is_loop ? c->loop_end   : n_phys;
    const int n_passes = is_loop ? c->loop_count : 1;

    for (int il = 0; il < start; il++) {
        if (f->session && f->session->abort_flag && *f->session->abort_flag >= 2) {
            if (gpu_ink) xellm_gpu_sync(e->gpu);
            return -3;
        }
        ws.eff_step = il;
        dspark_tap_step(f, ws.eff_step, cur, gpu_ink);
        if (gpu_ink) run_ink_layer_gpu(f, il, il, cur, blocks, &n_blocks, NULL, &ws);
        else         run_ink_layer(f, il, il, cur, blocks, &n_blocks, NULL, &ws);
        if (f->n_tok > 1 && !f->conv_snaps && f->session && f->session->layer_cb)
            f->session->layer_cb(f->session->layer_cb_user, il + 1, c->n_layer);
    }

    if (is_loop) {
        if (gpu_ink) xellm_gpu_copy_f32(e->gpu, ws.prelude, cur, (size_t)n * E);
        else         memcpy(ws.prelude, cur, (size_t)n * E * sizeof(float));
        int prelude_nb = n_blocks;
        if (gpu_ink) {
            if (prelude_nb > 0) xellm_gpu_copy_f32(e->gpu, ws.prelude_blocks_buf, ws.blocks_buf, (size_t)prelude_nb * n * E);
        } else {
            for (int b = 0; b < prelude_nb; b++)
                memcpy(ws.prelude_blocks_buf + (size_t)b * n * E, blocks[b], (size_t)n * E * sizeof(float));
        }

        for (int pass = 0; pass < n_passes; pass++) {
            float *bank[64];
            int n_bank = 0;
            if (pass > 0) {
                n_bank = n_blocks - (prelude_nb + 1);
                if (gpu_ink) {
                    if (n_bank > 0)
                        xellm_gpu_copy_f32(e->gpu, ws.bank_buf, ws.blocks_buf + (size_t)(prelude_nb + 1) * n * E, (size_t)n_bank * n * E);
                    xellm_gpu_copy_f32(e->gpu, ws.bank_out, cur, (size_t)n * E);
                    xellm_gpu_copy_f32(e->gpu, cur, ws.prelude, (size_t)n * E);
                    n_blocks = prelude_nb;
                    if (prelude_nb > 0)
                        xellm_gpu_copy_f32(e->gpu, ws.blocks_buf, ws.prelude_blocks_buf, (size_t)prelude_nb * n * E);
                    for (int b = 0; b < prelude_nb; b++) blocks[b] = ws.blocks_buf + (size_t)b * n * E;
                } else {
                    for (int b = 0; b < n_bank; b++) {
                        float *bd = ws.bank_buf + (size_t)b * n * E;
                        memcpy(bd, blocks[prelude_nb + 1 + b], (size_t)n * E * sizeof(float));
                        bank[b] = bd;
                    }
                    memcpy(ws.bank_out, cur, (size_t)n * E * sizeof(float));
                    memcpy(cur, ws.prelude, (size_t)n * E * sizeof(float));
                    n_blocks = prelude_nb;
                    for (int b = 0; b < prelude_nb; b++) {
                        float *bd = ws.blocks_buf + (size_t)b * n * E;
                        memcpy(bd, ws.prelude_blocks_buf + (size_t)b * n * E, (size_t)n * E * sizeof(float));
                        blocks[b] = bd;
                    }
                }
            }
            for (int ip = start; ip < end; ip++) {
                if (f->session && f->session->abort_flag && *f->session->abort_flag >= 2) {
                    if (gpu_ink) xellm_gpu_sync(e->gpu);
                    return -3;
                }
                int il = (pass == 0) ? ip : n_phys + (pass - 1) * (end - start) + (ip - start);
                const float *msgs = NULL;
                if (pass > 0) {
                    if (gpu_ink) xellm_gpu_ink_mix(e->gpu, ws.bank_buf, n_bank, ws.bank_out,
                                                 f->model->layer[ip].loop_msg_query, 4, ws.messages, n, E);
                    else         ops_ink_mix(f, (const float *const *)bank, n_bank, ws.bank_out,
                                             f->model->layer[ip].loop_msg_query, 4, ws.messages);
                    msgs = ws.messages;
                }
                ws.eff_step = start + pass * (end - start) + (ip - start);
                dspark_tap_step(f, ws.eff_step, cur, gpu_ink);
                if (gpu_ink) run_ink_layer_gpu(f, il, ip, cur, blocks, &n_blocks, msgs, &ws);
                else         run_ink_layer(f, il, ip, cur, blocks, &n_blocks, msgs, &ws);
                if (f->n_tok > 1 && !f->conv_snaps && f->session && f->session->layer_cb) {
                    int done = start + pass * (end - start) + (ip - start) + 1;
                    f->session->layer_cb(f->session->layer_cb_user, done, c->n_layer);
                }
            }
        }
    }

    for (int ip = end; ip < n_phys; ip++) {
        if (f->session && f->session->abort_flag && *f->session->abort_flag >= 2) {
            if (gpu_ink) xellm_gpu_sync(e->gpu);
            return -3;
        }
        ws.eff_step = is_loop ? start + n_passes * (end - start) + (ip - end) : ip;
        dspark_tap_step(f, ws.eff_step, cur, gpu_ink);
        if (gpu_ink) run_ink_layer_gpu(f, ip, ip, cur, blocks, &n_blocks, NULL, &ws);
        else         run_ink_layer(f, ip, ip, cur, blocks, &n_blocks, NULL, &ws);
        if (f->n_tok > 1 && !f->conv_snaps && f->session && f->session->layer_cb) {
            int done = (is_loop ? start + n_passes * (end - start) + (ip - end) : ip) + 1;
            f->session->layer_cb(f->session->layer_cb_user, done, c->n_layer);
        }
    }

    if (gpu_ink) {
        xellm_gpu_ink_mix(e->gpu, ws.blocks_buf, n_blocks, cur, f->model->output_res_query, 1, e->scratch_b[0], n, E);
        xellm_gpu_copy_f32(e->gpu, e->act_x, e->scratch_b[0], (size_t)n * E);
        xellm_gpu_sync(e->gpu);
        if (ws.conv_snaps) memcpy(f->conv_snaps, ws.conv_snaps, (size_t)n * f->conv_bytes);
    } else {
        ops_ink_mix(f, (const float *const *)blocks, n_blocks, cur, f->model->output_res_query, 1, e->scratch_b[0]);
        memcpy(e->act_x, e->scratch_b[0], (size_t)n * E * sizeof(float));
    }
    if (f->dspark_tap) {
        for (int k = 0; k < f->dspark_n_taps; k++) {
            if (f->dspark_target_layers[k] == c->n_layer) {
                for (int t = 0; t < n; t++) {
                    ops_rmsnorm(e->act_x + (size_t)t * E, f->model->out_norm,
                                f->dspark_tap + ((size_t)t * f->dspark_n_taps + k) * E, E, c->eps);
                }
            }
        }
    }
    if (f->session && f->session->abort_flag && *f->session->abort_flag >= 2) return -3;
    if (logits) ops_head(f, logits);
    if (f->session && f->session->abort_flag && *f->session->abort_flag >= 2) return -3;
    return 0;
}
