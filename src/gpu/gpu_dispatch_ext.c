#include "gpu_int.h"

#if defined(XELLM_HAVE_GPU)


int xellm_gpu_copy_f32(xellm_gpu *g, float *dst, const float *src, size_t count) {
    if (!g || !g->krn_ink_copy) return -1;
    if (count == 0) return 0;
    uint32_t cnt = (uint32_t)count;
    ZE_PTR(g->krn_ink_copy, 0, dst);
    ZE_PTR(g->krn_ink_copy, 1, src);
    ZE_ARG(g->krn_ink_copy, 2, cnt);
    ZE_LAUNCH_B(g, g->krn_ink_copy, (cnt + 63u) / 64u, 1, 1);
}

int xellm_gpu_add_f32(xellm_gpu *g, float *dst, const float *a, const float *b, size_t count) {
    if (!g || !g->krn_ink_add) return -1;
    if (count == 0) return 0;
    uint32_t cnt = (uint32_t)count;
    ZE_PTR(g->krn_ink_add, 0, dst);
    ZE_PTR(g->krn_ink_add, 1, a);
    ZE_PTR(g->krn_ink_add, 2, b);
    ZE_ARG(g->krn_ink_add, 3, cnt);
    ZE_LAUNCH_B(g, g->krn_ink_add, (cnt + 63u) / 64u, 1, 1);
}

int xellm_gpu_ink_mix(xellm_gpu *g, const float *blocks_base, int n_blocks, const float *cur,
                    const float *query, int n_q, float *out, int n_tok, int E) {
    if (!g || !g->krn_ink_mix || n_tok < 1 || n_q < 1 || n_q > 4 || n_blocks + 1 > 64) return -1;
    int32_t nb = n_blocks, nq = n_q, nt = n_tok, e = E;
    ZE_PTR(g->krn_ink_mix, 0, blocks_base);
    ZE_ARG(g->krn_ink_mix, 1, nb);
    ZE_PTR(g->krn_ink_mix, 2, cur);
    ZE_PTR(g->krn_ink_mix, 3, query);
    ZE_ARG(g->krn_ink_mix, 4, nq);
    ZE_PTR(g->krn_ink_mix, 5, out);
    ZE_ARG(g->krn_ink_mix, 6, nt);
    ZE_ARG(g->krn_ink_mix, 7, e);
    ZE_LAUNCH_B(g, g->krn_ink_mix, (uint32_t)n_tok, 1, 1);
}

int xellm_gpu_ink_control(xellm_gpu *g, const float *cur, const float *msg,
                        const float *w_down, const float *w_gain, const float *w_fgt,
                        float *out, float *gate_tmp, float *gf_tmp,
                        int n_tok, int E, int rank) {
    if (!g || !g->krn_ink_ctrl_norm || !g->krn_ink_ctrl_down || !g->krn_ink_ctrl_apply || n_tok < 1 || rank > 128) return -1;
    int32_t nt = n_tok, e = E, rk = rank;

    ZE_PTR(g->krn_ink_ctrl_norm, 0, cur);
    ZE_PTR(g->krn_ink_ctrl_norm, 1, msg);
    ZE_PTR(g->krn_ink_ctrl_norm, 2, gf_tmp);
    ZE_ARG(g->krn_ink_ctrl_norm, 3, nt);
    ZE_ARG(g->krn_ink_ctrl_norm, 4, e);
    ze_group_count_t gc0 = { (uint32_t)n_tok, 1, 1 };
    if (g_ze.CommandListAppendLaunchKernel(g->cl, g->krn_ink_ctrl_norm, &gc0, NULL, 0, NULL) != ZE_RESULT_SUCCESS)
        return -1;
    if (xellm_gpu_barrier(g) != 0) return -1;

    ZE_PTR(g->krn_ink_ctrl_down, 0, gf_tmp);
    ZE_PTR(g->krn_ink_ctrl_down, 1, w_down);
    ZE_PTR(g->krn_ink_ctrl_down, 2, gate_tmp);
    ZE_ARG(g->krn_ink_ctrl_down, 3, nt);
    ZE_ARG(g->krn_ink_ctrl_down, 4, e);
    ZE_ARG(g->krn_ink_ctrl_down, 5, rk);
    ze_group_count_t gc1 = { (uint32_t)rank, (uint32_t)n_tok, 1 };
    if (g_ze.CommandListAppendLaunchKernel(g->cl, g->krn_ink_ctrl_down, &gc1, NULL, 0, NULL) != ZE_RESULT_SUCCESS)
        return -1;
    if (xellm_gpu_barrier(g) != 0) return -1;

    ZE_PTR(g->krn_ink_ctrl_apply, 0, cur);
    ZE_PTR(g->krn_ink_ctrl_apply, 1, msg);
    ZE_PTR(g->krn_ink_ctrl_apply, 2, gate_tmp);
    ZE_PTR(g->krn_ink_ctrl_apply, 3, w_gain);
    ZE_PTR(g->krn_ink_ctrl_apply, 4, w_fgt);
    ZE_PTR(g->krn_ink_ctrl_apply, 5, out);
    ZE_ARG(g->krn_ink_ctrl_apply, 6, nt);
    ZE_ARG(g->krn_ink_ctrl_apply, 7, e);
    ZE_ARG(g->krn_ink_ctrl_apply, 8, rk);
    ze_group_count_t gc2 = { (uint32_t)((E + 63) / 64), (uint32_t)n_tok, 1 };
    if (g_ze.CommandListAppendLaunchKernel(g->cl, g->krn_ink_ctrl_apply, &gc2, NULL, 0, NULL) != ZE_RESULT_SUCCESS)
        return -1;
    return xellm_gpu_barrier(g);
}

int xellm_gpu_ink_convolve(xellm_gpu *g, float *cur, int C, const float *weight, const float *dynamic,
                         int n_heads, float *state, int sconv_stride, int ch_off, int n_tok, int K,
                         float *snaps, size_t snap_stride, size_t snap_layer_off) {
    if (!g || !g->krn_ink_conv1d || n_tok < 1 || K < 2 || K > 16) return -1;
    int32_t c_dim = C, nh = n_heads, ss = sconv_stride, co = ch_off, nt = n_tok, k_dim = K;
    uint64_t ss_stride = (uint64_t)snap_stride, ss_off = (uint64_t)snap_layer_off;
    ZE_PTR(g->krn_ink_conv1d, 0, cur);
    ZE_ARG(g->krn_ink_conv1d, 1, c_dim);
    ZE_PTR(g->krn_ink_conv1d, 2, weight);
    ZE_PTR(g->krn_ink_conv1d, 3, dynamic);
    ZE_ARG(g->krn_ink_conv1d, 4, nh);
    ZE_PTR(g->krn_ink_conv1d, 5, state);
    ZE_ARG(g->krn_ink_conv1d, 6, ss);
    ZE_ARG(g->krn_ink_conv1d, 7, co);
    ZE_ARG(g->krn_ink_conv1d, 8, nt);
    ZE_ARG(g->krn_ink_conv1d, 9, k_dim);
    ZE_PTR(g->krn_ink_conv1d, 10, snaps);
    ZE_ARG(g->krn_ink_conv1d, 11, ss_stride);
    ZE_ARG(g->krn_ink_conv1d, 12, ss_off);
    ZE_LAUNCH_B(g, g->krn_ink_conv1d, (uint32_t)((C + 63) / 64), 1, 1);
}

int xellm_gpu_ink_clip_tau(xellm_gpu *g, float *cur, int dim, int n_heads, const float *scale,
                         float threshold, int apply_tau, int pos0, float alpha, float inv_floor, int n_tok) {
    if (!g || !g->krn_ink_clip_tau || n_tok < 1) return -1;
    int32_t d = dim, nh = n_heads, at = apply_tau, p0 = pos0, nt = n_tok;
    ZE_PTR(g->krn_ink_clip_tau, 0, cur);
    ZE_ARG(g->krn_ink_clip_tau, 1, d);
    ZE_ARG(g->krn_ink_clip_tau, 2, nh);
    ZE_PTR(g->krn_ink_clip_tau, 3, scale);
    ZE_ARG(g->krn_ink_clip_tau, 4, threshold);
    ZE_ARG(g->krn_ink_clip_tau, 5, at);
    ZE_ARG(g->krn_ink_clip_tau, 6, p0);
    ZE_ARG(g->krn_ink_clip_tau, 7, alpha);
    ZE_ARG(g->krn_ink_clip_tau, 8, inv_floor);
    ZE_ARG(g->krn_ink_clip_tau, 9, nt);
    ZE_LAUNCH_B(g, g->krn_ink_clip_tau, (uint32_t)n_heads, (uint32_t)n_tok, 1);
}

int xellm_gpu_ink_kv_store_f16(xellm_gpu *g, const float *k, float *v, void *kc, void *vc,
                             int pos0, int win, int cap_a, float eps, int n_tok, int KV, int D) {
    if (!g || !g->krn_ink_kv_store || n_tok < 1) return -1;
    int32_t p0 = pos0, w = win, ca = cap_a, nt = n_tok, kv = KV, d = D;
    ZE_PTR(g->krn_ink_kv_store, 0, k);
    ZE_PTR(g->krn_ink_kv_store, 1, v);
    ZE_PTR(g->krn_ink_kv_store, 2, kc);
    ZE_PTR(g->krn_ink_kv_store, 3, vc);
    ZE_ARG(g->krn_ink_kv_store, 4, p0);
    ZE_ARG(g->krn_ink_kv_store, 5, w);
    ZE_ARG(g->krn_ink_kv_store, 6, ca);
    ZE_ARG(g->krn_ink_kv_store, 7, eps);
    ZE_ARG(g->krn_ink_kv_store, 8, nt);
    ZE_ARG(g->krn_ink_kv_store, 9, kv);
    ZE_ARG(g->krn_ink_kv_store, 10, d);
    ZE_LAUNCH_B(g, g->krn_ink_kv_store, (uint32_t)KV, (uint32_t)n_tok, 1);
}

int xellm_gpu_ink_rel_table(xellm_gpu *g, const float *r, const float *rel_bias, const float *sinks,
                          float *table_tmp, int pos0, int n_tok, int H, int n_rel, int n_ext) {
    if (!g || !g->krn_ink_rel_table || n_tok < 1 || n_rel > 32) return -1;
    int32_t p0 = pos0, nt = n_tok, h = H, nr = n_rel, ne = n_ext;
    ZE_PTR(g->krn_ink_rel_table, 0, r);
    ZE_PTR(g->krn_ink_rel_table, 1, rel_bias);
    ZE_PTR(g->krn_ink_rel_table, 2, sinks);
    ZE_PTR(g->krn_ink_rel_table, 3, table_tmp);
    ZE_ARG(g->krn_ink_rel_table, 4, p0);
    ZE_ARG(g->krn_ink_rel_table, 5, nt);
    ZE_ARG(g->krn_ink_rel_table, 6, h);
    ZE_ARG(g->krn_ink_rel_table, 7, nr);
    ZE_ARG(g->krn_ink_rel_table, 8, ne);
    ZE_LAUNCH_B(g, g->krn_ink_rel_table, (uint32_t)H, (uint32_t)n_tok, 1);
}

int xellm_gpu_ink_attn_flash(xellm_gpu *g, const float *q, int ld_q, const void *kc, const void *vc,
                           const float *table_tmp, int n_ext, const float *sinks,
                           const float *gate, int ld_gate, float *out, int ld_out, void *out_f16,
                           int pos0, int win, int cap_a, float scale,
                           int n_tok, int H, int KV, int D) {
    if (!g || !g->krn_ink_attn || n_tok < 1 || D != 128) return -1;
    int32_t ldq = ld_q, ne = n_ext, ldg = ld_gate, ldo = ld_out;
    int32_t p0 = pos0, w = win, ca = cap_a, nt = n_tok, h = H, kv = KV, d = D;
    ZE_PTR(g->krn_ink_attn, 0, q);
    ZE_ARG(g->krn_ink_attn, 1, ldq);
    ZE_PTR(g->krn_ink_attn, 2, kc);
    ZE_PTR(g->krn_ink_attn, 3, vc);
    ZE_PTR(g->krn_ink_attn, 4, table_tmp);
    ZE_ARG(g->krn_ink_attn, 5, ne);
    ZE_PTR(g->krn_ink_attn, 6, sinks);
    ZE_PTR(g->krn_ink_attn, 7, gate);
    ZE_ARG(g->krn_ink_attn, 8, ldg);
    ZE_PTR(g->krn_ink_attn, 9, out);
    ZE_ARG(g->krn_ink_attn, 10, ldo);
    ZE_PTR(g->krn_ink_attn, 11, out_f16);
    ZE_ARG(g->krn_ink_attn, 12, p0);
    ZE_ARG(g->krn_ink_attn, 13, w);
    ZE_ARG(g->krn_ink_attn, 14, ca);
    ZE_ARG(g->krn_ink_attn, 15, scale);
    ZE_ARG(g->krn_ink_attn, 16, nt);
    ZE_ARG(g->krn_ink_attn, 17, h);
    ZE_ARG(g->krn_ink_attn, 18, kv);
    ZE_ARG(g->krn_ink_attn, 19, d);
    int grp = H / KV;
    int grp_chunks = (grp + 3) / 4;
    ZE_LAUNCH_B(g, g->krn_ink_attn, (uint32_t)(KV * grp_chunks), (uint32_t)((n_tok + 15) / 16), 1);
}

int xellm_gpu_ink_situ_f16(xellm_gpu *g, const float *gu, void *dst_f16,
                         const float *pair_scales, int n_pairs, int FF,
                         float beta, float linear_beta) {
    if (!g || !g->krn_ink_situ || n_pairs < 1) return -1;
    int32_t np = n_pairs, ff = FF;
    ZE_PTR(g->krn_ink_situ, 0, gu);
    ZE_PTR(g->krn_ink_situ, 1, dst_f16);
    ZE_PTR(g->krn_ink_situ, 2, pair_scales);
    ZE_ARG(g->krn_ink_situ, 3, np);
    ZE_ARG(g->krn_ink_situ, 4, ff);
    ZE_ARG(g->krn_ink_situ, 5, beta);
    ZE_ARG(g->krn_ink_situ, 6, linear_beta);
    ZE_LAUNCH_B(g, g->krn_ink_situ, (uint32_t)((FF + 63) / 64), (uint32_t)n_pairs, 1);
}

int xellm_gpu_ink_moe_scatter_add(xellm_gpu *g, float *moe_out, const float *dn_out,
                                const int32_t *tok_batch_slot, const float *weights,
                                int n_tok, int K, int E, int zero_init) {
    if (!g || !g->krn_ink_scatter || n_tok < 1) return -1;
    int32_t nt = n_tok, k = K, e = E, zi = zero_init;
    ZE_PTR(g->krn_ink_scatter, 0, moe_out);
    ZE_PTR(g->krn_ink_scatter, 1, dn_out);
    ZE_PTR(g->krn_ink_scatter, 2, tok_batch_slot);
    ZE_PTR(g->krn_ink_scatter, 3, weights);
    ZE_ARG(g->krn_ink_scatter, 4, nt);
    ZE_ARG(g->krn_ink_scatter, 5, k);
    ZE_ARG(g->krn_ink_scatter, 6, e);
    ZE_ARG(g->krn_ink_scatter, 7, zi);
    ZE_LAUNCH_B(g, g->krn_ink_scatter, (uint32_t)((E + 63) / 64), (uint32_t)n_tok, 1);
}

int xellm_gpu_ink_moe_route_top8(xellm_gpu *g, const float *x_norm, const float *gate_w,
                               const float *exp_b, const float *dn_scale,
                               int32_t *moe_ids, float *scaled_weights,
                               int n_tok, int E, int n_exp, int K, float w_scale) {
    if (!g || !g->krn_ink_moe_route || n_tok < 1 || n_exp > 256) return -1;
    int32_t ev = E, nev = n_exp, kv = K;
    ZE_PTR(g->krn_ink_moe_route, 0, x_norm);
    ZE_PTR(g->krn_ink_moe_route, 1, gate_w);
    ZE_PTR(g->krn_ink_moe_route, 2, exp_b);
    ZE_PTR(g->krn_ink_moe_route, 3, dn_scale);
    ZE_PTR(g->krn_ink_moe_route, 4, moe_ids);
    ZE_PTR(g->krn_ink_moe_route, 5, scaled_weights);
    ZE_ARG(g->krn_ink_moe_route, 6, ev);
    ZE_ARG(g->krn_ink_moe_route, 7, nev);
    ZE_ARG(g->krn_ink_moe_route, 8, kv);
    ZE_ARG(g->krn_ink_moe_route, 9, w_scale);
    ZE_LAUNCH_B(g, g->krn_ink_moe_route, (uint32_t)n_tok, 1, 1);
}

int xellm_gpu_ink_moe_bucket_plan(xellm_gpu *g, const int32_t *moe_ids, const float *gu_scale,
                                int32_t *tok_batch_slot, int32_t *pair_src_tok,
                                float *pair_scales, int32_t *tiles, int32_t *n_tiles_out,
                                int n_pairs, int K, int n_exp, int tile_m) {
    if (!g || !g->krn_ink_moe_plan || n_pairs < 1 || n_exp > 256) return -1;
    int32_t np = n_pairs, kv = K, nev = n_exp, tm = tile_m;
    ZE_PTR(g->krn_ink_moe_plan, 0, moe_ids);
    ZE_PTR(g->krn_ink_moe_plan, 1, gu_scale);
    ZE_PTR(g->krn_ink_moe_plan, 2, tok_batch_slot);
    ZE_PTR(g->krn_ink_moe_plan, 3, pair_src_tok);
    ZE_PTR(g->krn_ink_moe_plan, 4, pair_scales);
    ZE_PTR(g->krn_ink_moe_plan, 5, tiles);
    ZE_PTR(g->krn_ink_moe_plan, 6, n_tiles_out);
    ZE_ARG(g->krn_ink_moe_plan, 7, np);
    ZE_ARG(g->krn_ink_moe_plan, 8, kv);
    ZE_ARG(g->krn_ink_moe_plan, 9, nev);
    ZE_ARG(g->krn_ink_moe_plan, 10, tm);
    ZE_LAUNCH_B(g, g->krn_ink_moe_plan, 1, 1, 1);
}

int xellm_gpu_ink_moe_scatter_in_f16(xellm_gpu *g, const float *x_norm, const int32_t *pair_src_tok,
                                   void *moe_in_f16, int E, int n_pairs) {
    if (!g || !g->krn_ink_moe_scatter_in || n_pairs < 1) return -1;
    int32_t ev = E, np = n_pairs;
    ZE_PTR(g->krn_ink_moe_scatter_in, 0, x_norm);
    ZE_PTR(g->krn_ink_moe_scatter_in, 1, pair_src_tok);
    ZE_PTR(g->krn_ink_moe_scatter_in, 2, moe_in_f16);
    ZE_ARG(g->krn_ink_moe_scatter_in, 3, ev);
    ZE_ARG(g->krn_ink_moe_scatter_in, 4, np);
    ZE_LAUNCH_B(g, g->krn_ink_moe_scatter_in, (uint32_t)((E + 63) / 64), (uint32_t)n_pairs, 1);
}

int xellm_gpu_ink_moe_scatter_in_f16_h(xellm_gpu *g, const void *x_f16, const int32_t *pair_src_tok,
                                     void *moe_in_f16, int E, int n_pairs) {
    if (!g || !g->krn_ink_moe_scatter_in_h || n_pairs < 1) return -1;
    int32_t ev = E, np = n_pairs;
    ZE_PTR(g->krn_ink_moe_scatter_in_h, 0, x_f16);
    ZE_PTR(g->krn_ink_moe_scatter_in_h, 1, pair_src_tok);
    ZE_PTR(g->krn_ink_moe_scatter_in_h, 2, moe_in_f16);
    ZE_ARG(g->krn_ink_moe_scatter_in_h, 3, ev);
    ZE_ARG(g->krn_ink_moe_scatter_in_h, 4, np);
    ZE_LAUNCH_B(g, g->krn_ink_moe_scatter_in_h, (uint32_t)((E + 255) / 256), (uint32_t)n_pairs, 1);
}

typedef struct {
    int qtype;
    int tile_m;
    size_t krn_off;
    int wg_rows;
} gpu_mm_grouped_entry;

#define MM_GRP(qt, tm, fld, wr) { (qt), (tm), offsetof(struct xellm_gpu, fld), (wr) }

static const gpu_mm_grouped_entry g_mm_grouped_f16_tbl[] = {
    MM_GRP(GT_Q4_1,   64, krn_q4_1_f16_grouped_64,   256),
    MM_GRP(GT_Q4_K,   64, krn_q4_1_f16_grouped_64,   256),
    MM_GRP(GT_IQ4_NL, 32, krn_iq4_nl_f16_grouped_32, 128),
    MM_GRP(GT_IQ4_XS, 32, krn_iq4_nl_f16_grouped_32, 128),
    MM_GRP(GT_Q4_1,   32, krn_q4_1_f16_grouped_32,   128),
    MM_GRP(GT_Q4_K,   32, krn_q4_1_f16_grouped_32,   128),
    MM_GRP(GT_NVFP4,  16, krn_nvfp4_f16_grouped_16,  128),
    MM_GRP(GT_Q8_0,   16, krn_q8_f16_grouped_16,     128),
    MM_GRP(GT_IQ4_NL, 16, krn_iq4_nl_f16_grouped_16, 128),
    MM_GRP(GT_IQ4_XS, 16, krn_iq4_nl_f16_grouped_16, 128),
    MM_GRP(GT_Q4_1,   16, krn_q4_1_f16_grouped_16,   128),
    MM_GRP(GT_Q4_K,   16, krn_q4_1_f16_grouped_16,   128),
    MM_GRP(GT_NVFP4,  8,  krn_nvfp4_f16_grouped_8,   64),
    MM_GRP(GT_Q8_0,   8,  krn_q8_f16_grouped_8,      64),
    MM_GRP(GT_IQ4_NL, 8,  krn_iq4_nl_f16_grouped_8,  64),
    MM_GRP(GT_IQ4_XS, 8,  krn_iq4_nl_f16_grouped_8,  64),
    MM_GRP(GT_Q4_1,   8,  krn_q4_1_f16_grouped_8,    64),
    MM_GRP(GT_Q4_K,   8,  krn_q4_1_f16_grouped_8,    64),
};

static const gpu_mm_grouped_entry g_mm_grouped_gu_silu_tbl[] = {
    MM_GRP(0, 64, krn_iq4_nl_f16_grouped_gu_silu_64, 256),
    MM_GRP(0, 32, krn_iq4_nl_f16_grouped_gu_silu_32, 128),
    MM_GRP(0, 16, krn_iq4_nl_f16_grouped_gu_silu_16, 128),
    MM_GRP(0, 8,  krn_iq4_nl_f16_grouped_gu_silu_8,  64),
};

static const gpu_mm_grouped_entry g_mm_grouped_gu_situ_tbl[] = {
    MM_GRP(0, 32, krn_iq4_nl_f16_grouped_gu_situ_32, 128),
    MM_GRP(0, 16, krn_iq4_nl_f16_grouped_gu_situ_16, 128),
    MM_GRP(0, 8,  krn_iq4_nl_f16_grouped_gu_situ_8,  64),
};

static ze_kernel_handle_t gpu_mm_grouped_lookup(const xellm_gpu *g, const gpu_mm_grouped_entry *tbl,
                                                size_t n, int qtype, int tile_m, int *wg_rows) {
    for (size_t i = 0; i < n; i++) {
        if (tbl[i].qtype == qtype && tbl[i].tile_m == tile_m) {
            *wg_rows = tbl[i].wg_rows;
            return *(const ze_kernel_handle_t *)((const char *)g + tbl[i].krn_off);
        }
    }
    return NULL;
}

int xellm_gpu_mm_q_f16_grouped_async(xellm_gpu *g, int qtype, const void *wqs_base, const void *wd_base,
                                   uint64_t wqs_stride, uint64_t wd_stride, float *y, const void *A,
                                   const int32_t *tiles, const int32_t *n_tiles_ptr, int max_tiles,
                                   int out_rows, int ldy, int in_dim, int tile_m) {
    if (!g || max_tiles < 1 || out_rows < 1 || (in_dim % QK) != 0) return -1;
    int wg_rows = 64;
    ze_kernel_handle_t krn = gpu_mm_grouped_lookup(g, g_mm_grouped_f16_tbl,
                                                   sizeof(g_mm_grouped_f16_tbl) / sizeof(g_mm_grouped_f16_tbl[0]),
                                                   qtype, tile_m, &wg_rows);
    if (!krn) return -1;
    int32_t orow = out_rows, ldyv = ldy, nb = in_dim / QK, ldav = in_dim;
    ZE_PTR(krn, 0, wqs_base);
    ZE_PTR(krn, 1, wd_base);
    ZE_PTR(krn, 2, y);
    ZE_PTR(krn, 3, A);
    ZE_PTR(krn, 4, tiles);
    ZE_PTR(krn, 5, n_tiles_ptr);
    ZE_ARG(krn, 6, wqs_stride);
    ZE_ARG(krn, 7, wd_stride);
    ZE_ARG(krn, 8, orow);
    ZE_ARG(krn, 9, ldyv);
    ZE_ARG(krn, 10, nb);
    ZE_ARG(krn, 11, ldav);
    ZE_LAUNCH(g, krn, (uint32_t)((out_rows + wg_rows - 1) / wg_rows), (uint32_t)max_tiles, 1);
    return 0;
}

int xellm_gpu_mm_q_f16_grouped(xellm_gpu *g, int qtype, const void *wqs_base, const void *wd_base,
                             uint64_t wqs_stride, uint64_t wd_stride, float *y, const void *A,
                             const int32_t *tiles, const int32_t *n_tiles_ptr, int max_tiles,
                             int out_rows, int ldy, int in_dim, int tile_m) {
    if (xellm_gpu_mm_q_f16_grouped_async(g, qtype, wqs_base, wd_base, wqs_stride, wd_stride,
                                       y, A, tiles, n_tiles_ptr, max_tiles, out_rows, ldy, in_dim, tile_m) != 0)
        return -1;
    return xellm_gpu_barrier(g);
}

int xellm_gpu_mm_iq4_nl_f16_grouped_gu_silu_async(xellm_gpu *g,
                                                const void *g_wqs, const void *g_wd,
                                                const void *u_wqs, const void *u_wd,
                                                uint64_t wqs_stride, uint64_t wd_stride,
                                                void *h_out, const void *A,
                                                const int32_t *tiles, const int32_t *n_tiles_ptr, int max_tiles,
                                                int out_rows, int ldy, int in_dim, int tile_m) {
    if (!g || max_tiles < 1 || out_rows < 1 || (in_dim % QK) != 0) return -1;
    int wg_rows = 64;
    ze_kernel_handle_t krn = gpu_mm_grouped_lookup(g, g_mm_grouped_gu_silu_tbl,
                                                   sizeof(g_mm_grouped_gu_silu_tbl) / sizeof(g_mm_grouped_gu_silu_tbl[0]),
                                                   0, tile_m, &wg_rows);
    if (!krn) return -1;
    int32_t orow = out_rows, ldyv = ldy, nb = in_dim / QK, ldav = in_dim;
    ZE_PTR(krn, 0, g_wqs);
    ZE_PTR(krn, 1, g_wd);
    ZE_PTR(krn, 2, u_wqs);
    ZE_PTR(krn, 3, u_wd);
    ZE_PTR(krn, 4, h_out);
    ZE_PTR(krn, 5, A);
    ZE_PTR(krn, 6, tiles);
    ZE_PTR(krn, 7, n_tiles_ptr);
    ZE_ARG(krn, 8, wqs_stride);
    ZE_ARG(krn, 9, wd_stride);
    ZE_ARG(krn, 10, orow);
    ZE_ARG(krn, 11, ldyv);
    ZE_ARG(krn, 12, nb);
    ZE_ARG(krn, 13, ldav);
    ZE_LAUNCH(g, krn, (uint32_t)((out_rows + wg_rows - 1) / wg_rows), (uint32_t)max_tiles, 1);
    return 0;
}

int xellm_gpu_mm_iq4_nl_f16_grouped_gu_silu(xellm_gpu *g,
                                          const void *g_wqs, const void *g_wd,
                                          const void *u_wqs, const void *u_wd,
                                          uint64_t wqs_stride, uint64_t wd_stride,
                                          void *h_out, const void *A,
                                          const int32_t *tiles, const int32_t *n_tiles_ptr, int max_tiles,
                                          int out_rows, int ldy, int in_dim, int tile_m) {
    if (xellm_gpu_mm_iq4_nl_f16_grouped_gu_silu_async(g, g_wqs, g_wd, u_wqs, u_wd, wqs_stride, wd_stride,
                                                    h_out, A, tiles, n_tiles_ptr, max_tiles,
                                                    out_rows, ldy, in_dim, tile_m) != 0)
        return -1;
    return xellm_gpu_barrier(g);
}

int xellm_gpu_mm_iq4_nl_f16_grouped_gu_situ(xellm_gpu *g,
                                          const void *g_wqs, const void *g_wd,
                                          const void *u_wqs, const void *u_wd,
                                          uint64_t wqs_stride, uint64_t wd_stride,
                                          void *h_out, const void *A,
                                          const int32_t *tiles, const int32_t *n_tiles_ptr, int max_tiles,
                                          int out_rows, int ldy, int in_dim, int tile_m,
                                          const float *pair_scales, float beta, float linear_beta) {
    if (!g || max_tiles < 1 || out_rows < 1 || (in_dim % QK) != 0) return -1;
    int wg_rows = 64;
    ze_kernel_handle_t krn = gpu_mm_grouped_lookup(g, g_mm_grouped_gu_situ_tbl,
                                                   sizeof(g_mm_grouped_gu_situ_tbl) / sizeof(g_mm_grouped_gu_situ_tbl[0]),
                                                   0, tile_m, &wg_rows);
    if (!krn) return -1;
    int32_t orow = out_rows, ldyv = ldy, nb = in_dim / QK, ldav = in_dim;
    ZE_PTR(krn, 0, g_wqs);
    ZE_PTR(krn, 1, g_wd);
    ZE_PTR(krn, 2, u_wqs);
    ZE_PTR(krn, 3, u_wd);
    ZE_PTR(krn, 4, h_out);
    ZE_PTR(krn, 5, A);
    ZE_PTR(krn, 6, tiles);
    ZE_PTR(krn, 7, n_tiles_ptr);
    ZE_ARG(krn, 8, wqs_stride);
    ZE_ARG(krn, 9, wd_stride);
    ZE_ARG(krn, 10, orow);
    ZE_ARG(krn, 11, ldyv);
    ZE_ARG(krn, 12, nb);
    ZE_ARG(krn, 13, ldav);
    ZE_PTR(krn, 14, pair_scales);
    ZE_ARG(krn, 15, beta);
    ZE_ARG(krn, 16, linear_beta);
    ZE_LAUNCH_B(g, krn, (uint32_t)((out_rows + wg_rows - 1) / wg_rows), (uint32_t)max_tiles, 1);
}

static int gpu_launch_hadamard(xellm_gpu *g, ze_kernel_handle_t krn, const void *src, int ld_src,
                               void *dst, int ld_dst, const int8_t *sign,
                               int width, int block_size, int nk, int rep, int hd, int n_tok) {
    if (!g || !krn || !src || !dst || n_tok < 1 || block_size < 2 || block_size > 4096 ||
        (block_size & (block_size - 1)) || width <= 0 || (width % block_size))
        return -1;
    int32_t lds = ld_src, ldd = ld_dst, bs = block_size, nkv = nk, repv = rep, hdv = hd;
    ZE_PTR(krn, 0, src);
    ZE_PTR(krn, 1, dst);
    ZE_PTR(krn, 2, sign);
    ZE_ARG(krn, 3, lds);
    ZE_ARG(krn, 4, ldd);
    ZE_ARG(krn, 5, bs);
    ZE_ARG(krn, 6, nkv);
    ZE_ARG(krn, 7, repv);
    ZE_ARG(krn, 8, hdv);
    ZE_LAUNCH_B(g, krn, (uint32_t)(width / block_size), (uint32_t)n_tok, 1);
}

int xellm_gpu_hadamard_f16(xellm_gpu *g, const void *src, int ld_src, void *dst, int ld_dst,
                         const int8_t *sign, int width, int block_size,
                         int nk, int rep, int hd, int n_tok) {
    return gpu_launch_hadamard(g, g ? g->krn_hadamard_f16 : NULL, src, ld_src, dst, ld_dst,
                               sign, width, block_size, nk, rep, hd, n_tok);
}

int xellm_gpu_hadamard_f16_q8(xellm_gpu *g, const void *src, int ld_src,
                            block_q8 *dst_qa, int qstride,
                            const int8_t *sign, int width, int block_size,
                            int nk, int rep, int hd, int n_tok) {
    if (!g || !dst_qa || (block_size & 127)) return -1;
    int32_t qsb = qstride * (int32_t)sizeof(block_q8_128);
    if (block_size == 128 && g->krn_hadamard128_f16_q8 && n_tok >= 1 && width > 0 && (width % 128) == 0) {
        int32_t lds = ld_src, n_blk = width >> 7, nkv = nk, repv = rep, hdv = hd;
        ze_kernel_handle_t krn = g->krn_hadamard128_f16_q8;
        ZE_PTR(krn, 0, src);
        ZE_PTR(krn, 1, dst_qa);
        ZE_PTR(krn, 2, sign);
        ZE_ARG(krn, 3, lds);
        ZE_ARG(krn, 4, qsb);
        ZE_ARG(krn, 5, n_blk);
        ZE_ARG(krn, 6, nkv);
        ZE_ARG(krn, 7, repv);
        ZE_ARG(krn, 8, hdv);
        ZE_LAUNCH_B(g, krn, (uint32_t)((n_blk + 7) / 8), (uint32_t)n_tok, 1);
    }
    if (block_size == 1024 && g->krn_hadamard1024_f16_q8 && n_tok >= 1 && width > 0 && (width % 1024) == 0) {
        int32_t lds = ld_src, nkv = nk, repv = rep, hdv = hd;
        ze_kernel_handle_t krn = g->krn_hadamard1024_f16_q8;
        ZE_PTR(krn, 0, src);
        ZE_PTR(krn, 1, dst_qa);
        ZE_PTR(krn, 2, sign);
        ZE_ARG(krn, 3, lds);
        ZE_ARG(krn, 4, qsb);
        ZE_ARG(krn, 5, nkv);
        ZE_ARG(krn, 6, repv);
        ZE_ARG(krn, 7, hdv);
        ZE_LAUNCH_B(g, krn, (uint32_t)(width >> 10), (uint32_t)n_tok, 1);
    }
    return gpu_launch_hadamard(g, g->krn_hadamard_f16_q8, src, ld_src, dst_qa, qsb,
                               sign, width, block_size, nk, rep, hd, n_tok);
}

int xellm_gpu_hadamard_f32(xellm_gpu *g, const float *src, int ld_src, float *dst, int ld_dst,
                         const int8_t *sign, int width, int block_size,
                         int nk, int rep, int hd, int n_tok) {
    return gpu_launch_hadamard(g, g ? g->krn_hadamard_f32 : NULL, src, ld_src, dst, ld_dst,
                               sign, width, block_size, nk, rep, hd, n_tok);
}

static int gpu_launch_rmsnorm_had_q8(xellm_gpu *g, ze_kernel_handle_t krn, const float *x, int ldx,
                                     const float *w, void *ha, int ld_ha,
                                     block_q8 *dst_qa, int qstride, const int8_t *sign,
                                     int n_tok, int E, float eps, int align_mask) {
    if (!g || !krn || !x || !w || !dst_qa || n_tok < 1 || (E & align_mask)) return -1;
    int32_t lx = ldx, lh = ld_ha, qsb = qstride * (int32_t)sizeof(block_q8_128), nt = n_tok, e_dim = E;
    ZE_PTR(krn, 0, x);
    ZE_ARG(krn, 1, lx);
    ZE_PTR(krn, 2, w);
    ZE_PTR(krn, 3, ha);
    ZE_ARG(krn, 4, lh);
    ZE_PTR(krn, 5, dst_qa);
    ZE_ARG(krn, 6, qsb);
    ZE_PTR(krn, 7, sign);
    ZE_ARG(krn, 8, nt);
    ZE_ARG(krn, 9, e_dim);
    ZE_ARG(krn, 10, eps);
    ZE_LAUNCH_B(g, krn, (uint32_t)n_tok, 1, 1);
}

int xellm_gpu_rmsnorm_f16_had128_q8(xellm_gpu *g, const float *x, int ldx,
                                  const float *w, void *ha, int ld_ha,
                                  block_q8 *dst_qa, int qstride, const int8_t *sign,
                                  int n_tok, int E, float eps) {
    return gpu_launch_rmsnorm_had_q8(g, g ? g->krn_rmsnorm_had128_q8 : NULL, x, ldx, w, ha, ld_ha,
                                     dst_qa, qstride, sign, n_tok, E, eps, 127);
}

int xellm_gpu_rmsnorm_f16_had1024_q8(xellm_gpu *g, const float *x, int ldx,
                                   const float *w, void *ha, int ld_ha,
                                   block_q8 *dst_qa, int qstride, const int8_t *sign,
                                   int n_tok, int E, float eps) {
    return gpu_launch_rmsnorm_had_q8(g, g ? g->krn_rmsnorm_had1024_q8 : NULL, x, ldx, w, ha, ld_ha,
                                     dst_qa, qstride, sign, n_tok, E, eps, 1023);
}

static int gpu_launch_fused_add_rmsnorm_had_q8(xellm_gpu *g, ze_kernel_handle_t krn, float *x, int ldx,
                                               const float *res, int ld_res,
                                               const float *post_w, const float *next_w,
                                               void *ha, int ld_ha,
                                               block_q8 *dst_qa, int qstride, const int8_t *sign,
                                               int n_tok, int E, float eps, float out_scale, int align_mask) {
    if (!g || !krn || !x || !res || !next_w || !dst_qa || n_tok < 1 || (E & align_mask))
        return -1;
    int32_t lx = ldx, lr = ld_res, lh = ld_ha, qsb = qstride * (int32_t)sizeof(block_q8_128), nt = n_tok, e_dim = E;
    ZE_PTR(krn, 0, x);
    ZE_ARG(krn, 1, lx);
    ZE_PTR(krn, 2, res);
    ZE_ARG(krn, 3, lr);
    ZE_PTR(krn, 4, post_w);
    ZE_PTR(krn, 5, next_w);
    ZE_PTR(krn, 6, ha);
    ZE_ARG(krn, 7, lh);
    ZE_PTR(krn, 8, dst_qa);
    ZE_ARG(krn, 9, qsb);
    ZE_PTR(krn, 10, sign);
    ZE_ARG(krn, 11, nt);
    ZE_ARG(krn, 12, e_dim);
    ZE_ARG(krn, 13, eps);
    ZE_ARG(krn, 14, out_scale);
    ZE_LAUNCH_B(g, krn, (uint32_t)n_tok, 1, 1);
}

int xellm_gpu_fused_add_rmsnorm_scale_f16_had128_q8(xellm_gpu *g, float *x, int ldx,
                                                  const float *res, int ld_res,
                                                  const float *post_w, const float *next_w,
                                                  void *ha, int ld_ha,
                                                  block_q8 *dst_qa, int qstride, const int8_t *sign,
                                                  int n_tok, int E, float eps, float out_scale) {
    return gpu_launch_fused_add_rmsnorm_had_q8(g, g ? g->krn_fused_add_rmsnorm_had128_q8 : NULL,
                                               x, ldx, res, ld_res, post_w, next_w, ha, ld_ha,
                                               dst_qa, qstride, sign, n_tok, E, eps, out_scale, 127);
}

int xellm_gpu_fused_add_rmsnorm_scale_f16_had1024_q8(xellm_gpu *g, float *x, int ldx,
                                                   const float *res, int ld_res,
                                                   const float *post_w, const float *next_w,
                                                   void *ha, int ld_ha,
                                                   block_q8 *dst_qa, int qstride, const int8_t *sign,
                                                   int n_tok, int E, float eps, float out_scale) {
    return gpu_launch_fused_add_rmsnorm_had_q8(g, g ? g->krn_fused_add_rmsnorm_had1024_q8 : NULL,
                                               x, ldx, res, ld_res, post_w, next_w, ha, ld_ha,
                                               dst_qa, qstride, sign, n_tok, E, eps, out_scale, 1023);
}

int xellm_gpu_gdn_norm_gate_had128_q8(xellm_gpu *g, const float *o, int ld_o,
                                    const float *z, int ld_z, const float *nw,
                                    block_q8 *dst_qa, int qstride, const int8_t *sign,
                                    int n_tok, int H_v, int nk, int rep, float eps) {
    if (!g || !g->krn_gdn_norm_gate_had128_q8 || !o || !z || !nw || !dst_qa || n_tok < 1 || H_v < 1)
        return -1;
    int32_t lo = ld_o, lz = ld_z, qsb = qstride * (int32_t)sizeof(block_q8_128);
    int32_t nt = n_tok, hv = H_v, nkv = nk, repv = rep;
    ze_kernel_handle_t krn = g->krn_gdn_norm_gate_had128_q8;
    ZE_PTR(krn, 0, o);
    ZE_ARG(krn, 1, lo);
    ZE_PTR(krn, 2, z);
    ZE_ARG(krn, 3, lz);
    ZE_PTR(krn, 4, nw);
    ZE_PTR(krn, 5, dst_qa);
    ZE_ARG(krn, 6, qsb);
    ZE_PTR(krn, 7, sign);
    ZE_ARG(krn, 8, nt);
    ZE_ARG(krn, 9, hv);
    ZE_ARG(krn, 10, nkv);
    ZE_ARG(krn, 11, repv);
    ZE_ARG(krn, 12, eps);
    ZE_LAUNCH_B(g, krn, (uint32_t)((n_tok * H_v + 7) / 8), 1, 1);
}

int xellm_gpu_gdn_norm_gate_had1024_q8(xellm_gpu *g, const float *o, int ld_o,
                                     const float *z, int ld_z, const float *nw,
                                     block_q8 *dst_qa, int qstride, const int8_t *sign,
                                     int n_tok, int H_v, int nk, int rep, float eps) {
    if (!g || !g->krn_gdn_norm_gate_had1024_q8 || !o || !z || !nw || !dst_qa || n_tok < 1 || H_v < 1 || (H_v & 7))
        return -1;
    int32_t lo = ld_o, lz = ld_z, qsb = qstride * (int32_t)sizeof(block_q8_128);
    int32_t nt = n_tok, hv = H_v, nkv = nk, repv = rep;
    ze_kernel_handle_t krn = g->krn_gdn_norm_gate_had1024_q8;
    ZE_PTR(krn, 0, o);
    ZE_ARG(krn, 1, lo);
    ZE_PTR(krn, 2, z);
    ZE_ARG(krn, 3, lz);
    ZE_PTR(krn, 4, nw);
    ZE_PTR(krn, 5, dst_qa);
    ZE_ARG(krn, 6, qsb);
    ZE_PTR(krn, 7, sign);
    ZE_ARG(krn, 8, nt);
    ZE_ARG(krn, 9, hv);
    ZE_ARG(krn, 10, nkv);
    ZE_ARG(krn, 11, repv);
    ZE_ARG(krn, 12, eps);
    ZE_LAUNCH_B(g, krn, (uint32_t)(H_v >> 3), (uint32_t)n_tok, 1);
}

static int gpu_launch_ptq1_0_gate_up_silu(xellm_gpu *g, const qmat *gate, const qmat *up,
                                          const block_q8 *qa, int qstride_in,
                                          void *dst, int32_t qs_out_bytes,
                                          const int8_t *sign, int n_tok, int act_type, int32_t out_f16) {
    if (!g || !g->krn_ptq1_0_gate_up_had128 || !gate || !up || !qa || !dst || n_tok < 1) return -1;
    if (gate->type != GT_PTQ1_0 || up->type != GT_PTQ1_0 || !gate->qs || !gate->d || !up->qs || !up->d)
        return -1;
    if (gate->in != up->in || gate->out != up->out || (gate->in & 127) || (gate->out & 127))
        return -1;
    int32_t qs_in = qstride_in * (int32_t)sizeof(block_q8_128);
    int32_t nt = n_tok, nb = gate->in / QK, ff = gate->out, at = act_type;
    ze_kernel_handle_t krn = g->krn_ptq1_0_gate_up_had128;
    g_ze.KernelSetArgumentValue(krn, 0, sizeof(void *), &gate->qs);
    g_ze.KernelSetArgumentValue(krn, 1, sizeof(void *), &gate->d);
    g_ze.KernelSetArgumentValue(krn, 2, sizeof(void *), &up->qs);
    g_ze.KernelSetArgumentValue(krn, 3, sizeof(void *), &up->d);
    ZE_PTR(krn, 4, qa);
    ZE_PTR(krn, 5, dst);
    ZE_PTR(krn, 6, sign);
    ZE_ARG(krn, 7, qs_in);
    ZE_ARG(krn, 8, qs_out_bytes);
    ZE_ARG(krn, 9, nt);
    ZE_ARG(krn, 10, nb);
    ZE_ARG(krn, 11, ff);
    ZE_ARG(krn, 12, at);
    ZE_ARG(krn, 13, out_f16);
    ZE_LAUNCH_B(g, krn, (uint32_t)((n_tok + 63) / 64), (uint32_t)((ff + 127) / 128), 1);
}

int xellm_gpu_mm_ptq1_0_q8_gate_up_silu_had128_async(xellm_gpu *g, const qmat *gate, const qmat *up,
                                                   const block_q8 *qa, int qstride_in,
                                                   block_q8 *dst_qa, int qstride_out,
                                                   const int8_t *sign, int n_tok, int act_type) {
    return gpu_launch_ptq1_0_gate_up_silu(g, gate, up, qa, qstride_in,
                                          dst_qa, qstride_out * (int32_t)sizeof(block_q8_128),
                                          sign, n_tok, act_type, 0);
}

int xellm_gpu_mm_ptq1_0_q8_gate_up_silu_f16_async(xellm_gpu *g, const qmat *gate, const qmat *up,
                                                const block_q8 *qa, int qstride_in,
                                                void *dst_ha, int ld_out,
                                                const int8_t *sign, int n_tok, int act_type) {
    return gpu_launch_ptq1_0_gate_up_silu(g, gate, up, qa, qstride_in,
                                          dst_ha, ld_out * (int32_t)sizeof(uint16_t),
                                          sign, n_tok, act_type, 1);
}

int xellm_gpu_q4_hc_norm_f16(xellm_gpu *g, const float *res_hc, const float *w_norm,
                           float *xn, void *ha, int n_tok, int E, int hc, float eps) {
    if (!g || !g->krn_q4_hc_norm_f16 || !res_hc || !w_norm || !xn || !ha || n_tok < 1 || E < 1 || hc < 1)
        return -1;
    int32_t nt = n_tok, e_dim = E, hc_cnt = hc;
    ze_kernel_handle_t krn = g->krn_q4_hc_norm_f16;
    ZE_PTR(krn, 0, res_hc);
    ZE_PTR(krn, 1, w_norm);
    ZE_PTR(krn, 2, xn);
    ZE_PTR(krn, 3, ha);
    ZE_ARG(krn, 4, nt);
    ZE_ARG(krn, 5, e_dim);
    ZE_ARG(krn, 6, hc_cnt);
    ZE_ARG(krn, 7, eps);
    ZE_LAUNCH_B(g, krn, (uint32_t)(n_tok * hc), 1, 1);
}

int xellm_gpu_q4_hc_silu_split_f16(xellm_gpu *g, const float *lo_ij, int ld_lo,
                                 void *ha, float *inject_out,
                                 int n_tok, int lr, int hc, float inv_hc) {
    if (!g || !g->krn_q4_hc_silu_split_f16 || !lo_ij || !ha || n_tok < 1 || lr < 1)
        return -1;
    int32_t ldl = ld_lo, nt = n_tok, low_r = lr, hc_cnt = hc;
    ze_kernel_handle_t krn = g->krn_q4_hc_silu_split_f16;
    ZE_PTR(krn, 0, lo_ij);
    ZE_ARG(krn, 1, ldl);
    ZE_PTR(krn, 2, ha);
    ZE_PTR(krn, 3, inject_out);
    ZE_ARG(krn, 4, nt);
    ZE_ARG(krn, 5, low_r);
    ZE_ARG(krn, 6, hc_cnt);
    ZE_ARG(krn, 7, inv_hc);
    ZE_LAUNCH_B(g, krn, (uint32_t)n_tok, 1, 1);
}

int xellm_gpu_q4_hc_mix_out(xellm_gpu *g, const float *xn, const float *gate,
                          float *mixed_out, void *ha_out,
                          int n_tok, int E, int hc, float inv_hc) {
    if (!g || !g->krn_q4_hc_mix_out || !xn || !gate || !mixed_out || n_tok < 1 || E < 1 || hc < 1)
        return -1;
    int32_t nt = n_tok, e_dim = E, hc_cnt = hc;
    ze_kernel_handle_t krn = g->krn_q4_hc_mix_out;
    ZE_PTR(krn, 0, xn);
    ZE_PTR(krn, 1, gate);
    ZE_PTR(krn, 2, mixed_out);
    ZE_PTR(krn, 3, ha_out);
    ZE_ARG(krn, 4, nt);
    ZE_ARG(krn, 5, e_dim);
    ZE_ARG(krn, 6, hc_cnt);
    ZE_ARG(krn, 7, inv_hc);
    ZE_LAUNCH_B(g, krn, (uint32_t)((n_tok * E + 63) / 64), 1, 1);
}

int xellm_gpu_q4_hc_combine(xellm_gpu *g, float *res_hc, const float *block_out,
                          const float *inject, int n_tok, int E, int hc) {
    if (!g || !g->krn_q4_hc_combine || !res_hc || !block_out || !inject || n_tok < 1 || E < 1 || hc < 1)
        return -1;
    int32_t nt = n_tok, e_dim = E, hc_cnt = hc;
    ze_kernel_handle_t krn = g->krn_q4_hc_combine;
    ZE_PTR(krn, 0, res_hc);
    ZE_PTR(krn, 1, block_out);
    ZE_PTR(krn, 2, inject);
    ZE_ARG(krn, 3, nt);
    ZE_ARG(krn, 4, e_dim);
    ZE_ARG(krn, 5, hc_cnt);
    ZE_LAUNCH_B(g, krn, (uint32_t)((n_tok * E + 63) / 64), 1, 1);
}

int xellm_gpu_q4_shexp_gate_add(xellm_gpu *g, float *out, const float *cur,
                              const float *gate_inp, const float *sh_out,
                              int n_tok, int E) {
    if (!g || !g->krn_q4_shexp_gate_add || !out || !cur || !gate_inp || !sh_out || n_tok < 1 || E < 1)
        return -1;
    int32_t nt = n_tok, e_dim = E;
    ze_kernel_handle_t krn = g->krn_q4_shexp_gate_add;
    ZE_PTR(krn, 0, out);
    ZE_PTR(krn, 1, cur);
    ZE_PTR(krn, 2, gate_inp);
    ZE_PTR(krn, 3, sh_out);
    ZE_ARG(krn, 4, nt);
    ZE_ARG(krn, 5, e_dim);
    ZE_LAUNCH_B(g, krn, (uint32_t)n_tok, 1, 1);
}

int xellm_gpu_q4_qsa_update_kpool(xellm_gpu *g, const float *idx_k,
                                float *k_raw, float *k_pool,
                                const float *w_norm, const float *inv_freq,
                                int pos0, int n_tok, int KP, int ID, int r_dim, float eps) {
    if (!g || !g->krn_q4_qsa_copy_kraw || !g->krn_q4_qsa_pool_norm_rope ||
        !idx_k || !k_raw || !k_pool || !w_norm || !inv_freq ||
        n_tok < 1 || KP < 1 || ID < 1 || ID > 256)
        return -1;

    int32_t p0 = pos0, nt = n_tok, id_dim = ID;
    ze_kernel_handle_t kcp = g->krn_q4_qsa_copy_kraw;
    ZE_PTR(kcp, 0, idx_k);
    ZE_PTR(kcp, 1, k_raw);
    ZE_ARG(kcp, 2, p0);
    ZE_ARG(kcp, 3, nt);
    ZE_ARG(kcp, 4, id_dim);
    ze_group_count_t gc_cp = { (uint32_t)((n_tok * ID + 63) / 64), 1, 1 };
    if (g_ze.CommandListAppendLaunchKernel(g->cl, kcp, &gc_cp, NULL, 0, NULL) != ZE_RESULT_SUCCESS)
        return -1;
    if (xellm_gpu_barrier(g) != 0) return -1;

    const int b0 = pos0 / KP;
    const int n_pools = (pos0 + n_tok) / KP - b0;
    if (n_pools <= 0) return 0;

    int32_t b0_arg = b0, kp_arg = KP, r_arg = r_dim;
    float eps_arg = eps;
    ze_kernel_handle_t kp_krn = g->krn_q4_qsa_pool_norm_rope;
    ZE_PTR(kp_krn, 0, k_raw);
    ZE_PTR(kp_krn, 1, k_pool);
    ZE_PTR(kp_krn, 2, w_norm);
    ZE_PTR(kp_krn, 3, inv_freq);
    ZE_ARG(kp_krn, 4, b0_arg);
    ZE_ARG(kp_krn, 5, kp_arg);
    ZE_ARG(kp_krn, 6, id_dim);
    ZE_ARG(kp_krn, 7, r_arg);
    ZE_ARG(kp_krn, 8, eps_arg);
    ze_group_count_t gc_kp = { (uint32_t)n_pools, 1, 1 };
    if (g_ze.CommandListAppendLaunchKernel(g->cl, kp_krn, &gc_kp, NULL, 0, NULL) != ZE_RESULT_SUCCESS)
        return -1;
    return xellm_gpu_barrier(g);
}

int xellm_gpu_vis_layernorm_f16(xellm_gpu *g, const float *x, const float *w, const float *b,
                              void *dst_f16, int n_tok, int E, float eps) {
    if (!g || !g->krn_vis_layernorm_f16 || !x || !w || !b || !dst_f16 || n_tok < 1 || E < 1) return -1;
    ze_kernel_handle_t k = g->krn_vis_layernorm_f16;
    int32_t nt = n_tok, e = E;
    ZE_PTR(k, 0, x);
    ZE_PTR(k, 1, w);
    ZE_PTR(k, 2, b);
    ZE_PTR(k, 3, dst_f16);
    ZE_ARG(k, 4, nt);
    ZE_ARG(k, 5, e);
    ZE_ARG(k, 6, eps);
    ZE_LAUNCH_B(g, k, (uint32_t)n_tok, 1, 1);
}

int xellm_gpu_vis_bias_gelu_f16(xellm_gpu *g, const float *src, const float *bias,
                              void *dst_f16, int n_tok, int D, int use_erf) {
    if (!g || !g->krn_vis_bias_gelu_f16 || !src || !dst_f16 || n_tok < 1 || D < 1) return -1;
    ze_kernel_handle_t k = g->krn_vis_bias_gelu_f16;
    int32_t nt = n_tok, d = D, ue = use_erf ? 1 : 0;
    ZE_PTR(k, 0, src);
    ZE_PTR(k, 1, bias);
    ZE_PTR(k, 2, dst_f16);
    ZE_ARG(k, 3, nt);
    ZE_ARG(k, 4, d);
    ZE_ARG(k, 5, ue);
    ZE_LAUNCH_B(g, k, (uint32_t)(((size_t)n_tok * D + 63) / 64), 1, 1);
}

int xellm_gpu_vis_bias_add_res(xellm_gpu *g, float *x, const float *src, const float *bias,
                             int n_tok, int E) {
    if (!g || !g->krn_vis_bias_add_res || !x || !src || n_tok < 1 || E < 1) return -1;
    ze_kernel_handle_t k = g->krn_vis_bias_add_res;
    int32_t nt = n_tok, e = E;
    ZE_PTR(k, 0, x);
    ZE_PTR(k, 1, src);
    ZE_PTR(k, 2, bias);
    ZE_ARG(k, 3, nt);
    ZE_ARG(k, 4, e);
    ZE_LAUNCH_B(g, k, (uint32_t)(((size_t)n_tok * E + 63) / 64), 1, 1);
}

int xellm_gpu_vis_bias_ls_add_res(xellm_gpu *g, float *x, const float *src, const float *bias,
                                  const float *ls, int n_tok, int E) {
    if (!g || !g->krn_vis_bias_ls_add_res || !x || !src || n_tok < 1 || E < 1) return -1;
    ze_kernel_handle_t k = g->krn_vis_bias_ls_add_res;
    int32_t nt = n_tok, e = E;
    ZE_PTR(k, 0, x);
    ZE_PTR(k, 1, src);
    ZE_PTR(k, 2, bias);
    ZE_PTR(k, 3, ls);
    ZE_ARG(k, 4, nt);
    ZE_ARG(k, 5, e);
    ZE_LAUNCH_B(g, k, (uint32_t)(((size_t)n_tok * E + 63) / 64), 1, 1);
}

int xellm_gpu_vis_add_bias_f32(xellm_gpu *g, float *dst, const float *bias, int n_tok, int D) {
    if (!g || !g->krn_vis_add_bias_f32 || !dst || !bias || n_tok < 1 || D < 1) return -1;
    ze_kernel_handle_t k = g->krn_vis_add_bias_f32;
    int32_t nt = n_tok, d = D;
    ZE_PTR(k, 0, dst);
    ZE_PTR(k, 1, bias);
    ZE_ARG(k, 2, nt);
    ZE_ARG(k, 3, d);
    ZE_LAUNCH_B(g, k, (uint32_t)(((size_t)n_tok * D + 63) / 64), 1, 1);
}

int xellm_gpu_vis_qkv_prep_rope(xellm_gpu *g, const float *qkv_in, const float *qkv_b,
                              float *q, float *k, float *v,
                              const float *q_norm, const float *k_norm,
                              int np, int wp, int H, int KV, int D, float eps, int is_fused) {
    if (!g || !g->krn_vis_qkv_prep_rope || !q || !k || np < 1 || wp < 1 || H < 1 || KV < 1 || D < 1 || D > 128)
        return -1;
    ze_kernel_handle_t krn = g->krn_vis_qkv_prep_rope;
    int32_t a_np = np, a_wp = wp, a_H = H, a_KV = KV, a_D = D, a_f = is_fused ? 1 : 0;
    ZE_PTR(krn, 0, qkv_in);
    ZE_PTR(krn, 1, qkv_b);
    ZE_PTR(krn, 2, q);
    ZE_PTR(krn, 3, k);
    ZE_PTR(krn, 4, v);
    ZE_PTR(krn, 5, q_norm);
    ZE_PTR(krn, 6, k_norm);
    ZE_ARG(krn, 7, a_np);
    ZE_ARG(krn, 8, a_wp);
    ZE_ARG(krn, 9, a_H);
    ZE_ARG(krn, 10, a_KV);
    ZE_ARG(krn, 11, a_D);
    ZE_ARG(krn, 12, eps);
    ZE_ARG(krn, 13, a_f);
    ZE_LAUNCH_B(g, krn, (uint32_t)np, (uint32_t)H, 1);
}

int xellm_gpu_vis_attn_bidir_f16(xellm_gpu *g, const float *q, const float *k, const float *v,
                               void *out_f16, int np, int H, int KV, int D, float scale) {
    if (!g || !g->krn_vis_attn_bidir_f16 || !q || !k || !v || !out_f16 ||
        np < 1 || H < 1 || KV < 1 || (H % KV) != 0 || D < 1 || D > 128)
        return -1;
    int use_xmx = (g->krn_vis_attn_bidir_xmx_f16 && (D % 16) == 0);
    ze_kernel_handle_t krn = use_xmx ? g->krn_vis_attn_bidir_xmx_f16 : g->krn_vis_attn_bidir_f16;
    int32_t a_np = np, a_H = H, a_KV = KV, a_D = D;
    ZE_PTR(krn, 0, q);
    ZE_PTR(krn, 1, k);
    ZE_PTR(krn, 2, v);
    ZE_PTR(krn, 3, out_f16);
    ZE_ARG(krn, 4, a_np);
    ZE_ARG(krn, 5, a_H);
    ZE_ARG(krn, 6, a_KV);
    ZE_ARG(krn, 7, a_D);
    ZE_ARG(krn, 8, scale);
    ZE_LAUNCH_B(g, krn, (uint32_t)(use_xmx ? (np + 63) / 64 : (np + 7) / 8), (uint32_t)H, 1);
}

int xellm_gpu_vis_conv2d_spatial_f16(xellm_gpu *g, const float *in, const float *w,
                                   void *out_f16, int hp, int wp, int E) {
    if (!g || !g->krn_vis_conv2d_spatial_f16 || !in || !w || !out_f16 || hp < 1 || wp < 1 || E < 1)
        return -1;
    ze_kernel_handle_t krn = g->krn_vis_conv2d_spatial_f16;
    int32_t a_hp = hp, a_wp = wp, a_E = E;
    ZE_PTR(krn, 0, in);
    ZE_PTR(krn, 1, w);
    ZE_PTR(krn, 2, out_f16);
    ZE_ARG(krn, 3, a_hp);
    ZE_ARG(krn, 4, a_wp);
    ZE_ARG(krn, 5, a_E);
    ZE_LAUNCH_B(g, krn, (uint32_t)(((size_t)hp * wp * E + 63) / 64), 1, 1);
}

int xellm_gpu_vis_merge_norm_f16(xellm_gpu *g, const float *x, const float *norm_w, const float *norm_b,
                               void *out_f16, int hp, int wp, int E, int ms, float eps) {
    if (!g || !g->krn_vis_merge_norm_f16 || !x || (norm_w && !norm_b) || !out_f16 ||
        hp < 1 || wp < 1 || E < 1 || ms < 1)
        return -1;
    ze_kernel_handle_t krn = g->krn_vis_merge_norm_f16;
    int32_t a_hp = hp, a_wp = wp, a_E = E, a_ms = ms;
    ZE_PTR(krn, 0, x);
    ZE_PTR(krn, 1, norm_w);
    ZE_PTR(krn, 2, norm_b);
    ZE_PTR(krn, 3, out_f16);
    ZE_ARG(krn, 4, a_hp);
    ZE_ARG(krn, 5, a_wp);
    ZE_ARG(krn, 6, a_E);
    ZE_ARG(krn, 7, a_ms);
    ZE_ARG(krn, 8, eps);
    ZE_LAUNCH_B(g, krn, (uint32_t)((size_t)hp * wp), 1, 1);
}

static inline int gemv_is_iq4(int qtype) {
    return qtype == GT_IQ4_NL || qtype == GT_IQ4_XS;
}

static inline int gemv_is_q4_1(int qtype) {
    return qtype == GT_Q4_1 || qtype == GT_Q4_K;
}

int xellm_gpu_gemv_grouped_gu_silu_async(xellm_gpu *g, int qtype,
                                       const void *g_wqs, const void *g_wd,
                                       const void *u_wqs, const void *u_wd,
                                       uint64_t wqs_stride, uint64_t wd_stride,
                                       void *h_out, const void *x_f16,
                                       int out_rows, int ldy, int in_dim, int n_exp_used) {
    if (!g || out_rows < 1 || in_dim < QK || (in_dim % QK) != 0 || n_exp_used < 1) return -1;
    ze_kernel_handle_t krn = gemv_is_iq4(qtype) ? g->krn_gemv_iq4_nl_f16_grouped_gu_silu
                           : gemv_is_q4_1(qtype) ? g->krn_gemv_q4_1_f16_grouped_gu_silu : NULL;
    if (!krn) return -1;
    int32_t orow = out_rows, ldyv = ldy, nb = in_dim / QK;
    ZE_PTR(krn, 0, g_wqs);
    ZE_PTR(krn, 1, g_wd);
    ZE_PTR(krn, 2, u_wqs);
    ZE_PTR(krn, 3, u_wd);
    ZE_PTR(krn, 4, h_out);
    ZE_PTR(krn, 5, x_f16);
    ZE_ARG(krn, 6, wqs_stride);
    ZE_ARG(krn, 7, wd_stride);
    ZE_ARG(krn, 8, orow);
    ZE_ARG(krn, 9, ldyv);
    ZE_ARG(krn, 10, nb);
    ZE_LAUNCH(g, krn, (uint32_t)((out_rows + 7) / 8), (uint32_t)n_exp_used, 1);
    return 0;
}

int xellm_gpu_gemv_grouped_down_acc_async(xellm_gpu *g, int qtype,
                                        const void *d_wqs, const void *d_wd,
                                        uint64_t wqs_stride, uint64_t wd_stride,
                                        float *out, const void *h_in, const float *weights,
                                        int out_rows, int ld_in, int in_dim, int n_exp_used) {
    if (!g || out_rows < 1 || in_dim < QK || (in_dim % QK) != 0 || n_exp_used < 1) return -1;
    ze_kernel_handle_t krn = gemv_is_iq4(qtype) ? g->krn_gemv_iq4_nl_f16_grouped_down_acc
                           : gemv_is_q4_1(qtype) ? g->krn_gemv_q4_1_f16_grouped_down_acc : NULL;
    if (!krn) return -1;
    int32_t orow = out_rows, ldi = ld_in, nb = in_dim / QK, nexp = n_exp_used;
    ZE_PTR(krn, 0, d_wqs);
    ZE_PTR(krn, 1, d_wd);
    ZE_PTR(krn, 2, out);
    ZE_PTR(krn, 3, h_in);
    ZE_PTR(krn, 4, weights);
    ZE_ARG(krn, 5, wqs_stride);
    ZE_ARG(krn, 6, wd_stride);
    ZE_ARG(krn, 7, orow);
    ZE_ARG(krn, 8, ldi);
    ZE_ARG(krn, 9, nb);
    ZE_ARG(krn, 10, nexp);
    ZE_LAUNCH(g, krn, (uint32_t)((out_rows + 7) / 8), 1, 1);
    return 0;
}

int xellm_gpu_gemv_q_f16_async(xellm_gpu *g, int qtype,
                             const void *wqs, const void *wd,
                             float *out, const void *x_f16,
                             int out_rows, int in_dim) {
    if (!g || out_rows < 1 || in_dim < QK || (in_dim % QK) != 0) return -1;
    ze_kernel_handle_t krn = gemv_is_iq4(qtype) ? g->krn_gemv_iq4_nl_f16
                           : gemv_is_q4_1(qtype) ? g->krn_gemv_q4_1_f16
                           : (qtype == GT_Q8_0)  ? g->krn_gemv_q8_0_f16 : NULL;
    if (!krn) return -1;
    int32_t orow = out_rows, nb = in_dim / QK;
    ZE_PTR(krn, 0, wqs);
    ZE_PTR(krn, 1, wd);
    ZE_PTR(krn, 2, out);
    ZE_PTR(krn, 3, x_f16);
    ZE_ARG(krn, 4, orow);
    ZE_ARG(krn, 5, nb);
    ZE_LAUNCH(g, krn, (uint32_t)((out_rows + 7) / 8), 1, 1);
    return 0;
}

int xellm_gpu_gemv_q8_0_f16_gu_silu_async(xellm_gpu *g,
                                        const void *g_wqs, const void *g_wd,
                                        const void *u_wqs, const void *u_wd,
                                        void *h_out, const void *x_f16,
                                        int out_rows, int in_dim) {
    if (!g || !g->krn_gemv_q8_0_f16_gu_silu || out_rows < 1 || in_dim < QK || (in_dim % QK) != 0)
        return -1;
    ze_kernel_handle_t krn = g->krn_gemv_q8_0_f16_gu_silu;
    int32_t orow = out_rows, nb = in_dim / QK;
    ZE_PTR(krn, 0, g_wqs);
    ZE_PTR(krn, 1, g_wd);
    ZE_PTR(krn, 2, u_wqs);
    ZE_PTR(krn, 3, u_wd);
    ZE_PTR(krn, 4, h_out);
    ZE_PTR(krn, 5, x_f16);
    ZE_ARG(krn, 6, orow);
    ZE_ARG(krn, 7, nb);
    ZE_LAUNCH(g, krn, (uint32_t)((out_rows + 7) / 8), 1, 1);
    return 0;
}

#endif /* XELLM_HAVE_GPU */
