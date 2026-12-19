#include "qwen4/qwen4.h"
#include "ops_simd.h"
#include "ops_mm_dispatch.h"
#include "arena.h"
#include <stdlib.h>
#include <string.h>

typedef struct {
    xellm_fwd_ctx *fwd;
    const float *cur;
    float *out;
    float *logits;
    float *weights;
    int32_t *ids;
    block_q8 *hq;
    int e_blocks;
    int n_ff_blk;
    int e_out_blk;
    int n_uniq;
    const int16_t *u_exp;
    const int16_t *u_off;
    const int16_t *u_tok;
    const int16_t *u_k;
    block_q8 *shared_act;
    float *shared_out;
} qwen4_moe_job;

static void q4_moe_route_proj_job(void *c, int tid, int nth) {
    (void)tid; (void)nth;
    qwen4_moe_job *j = c;
    xellm_fwd_ctx *f = j->fwd;
    const int E = f->cfg->n_embd, n_exp = f->cfg->n_expert, n = f->n_tok, e_blocks = j->e_blocks;
    const float *gate_w = f->layer_w->ffn_gate_inp;
#if defined(__AVX2__) && defined(__FMA__)
    if (n >= 4 && (E & 7) == 0) {
        const int n4 = n / 4, e2 = (n_exp + 1) / 2;
        const int total = n4 * e2;
        const int grain = total >= 256 ? 16 : (total >= 64 ? 4 : 1);
        int lo, hi;
        while (pool_next(f->engine->pool, total, grain, &lo, &hi)) {
            for (int idx = lo; idx < hi; idx++) {
                int t0 = (idx / e2) * 4;
                int e0 = (idx % e2) * 2;
                const float *x0 = j->cur + (size_t)(t0 + 0) * E;
                const float *x1 = j->cur + (size_t)(t0 + 1) * E;
                const float *x2 = j->cur + (size_t)(t0 + 2) * E;
                const float *x3 = j->cur + (size_t)(t0 + 3) * E;
                const float *w0 = gate_w + (size_t)e0 * E;
                if (e0 + 1 < n_exp) {
                    const float *w1 = w0 + E;
                    __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps(), a02 = _mm256_setzero_ps(), a03 = _mm256_setzero_ps();
                    __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps(), a12 = _mm256_setzero_ps(), a13 = _mm256_setzero_ps();
                    for (int k = 0; k < E; k += 8) {
                        __m256 xv0 = _mm256_loadu_ps(x0 + k), xv1 = _mm256_loadu_ps(x1 + k);
                        __m256 xv2 = _mm256_loadu_ps(x2 + k), xv3 = _mm256_loadu_ps(x3 + k);
                        __m256 wv0 = _mm256_loadu_ps(w0 + k), wv1 = _mm256_loadu_ps(w1 + k);
                        a00 = _mm256_fmadd_ps(xv0, wv0, a00); a01 = _mm256_fmadd_ps(xv1, wv0, a01);
                        a02 = _mm256_fmadd_ps(xv2, wv0, a02); a03 = _mm256_fmadd_ps(xv3, wv0, a03);
                        a10 = _mm256_fmadd_ps(xv0, wv1, a10); a11 = _mm256_fmadd_ps(xv1, wv1, a11);
                        a12 = _mm256_fmadd_ps(xv2, wv1, a12); a13 = _mm256_fmadd_ps(xv3, wv1, a13);
                    }
                    __m256 s0 = _mm256_hadd_ps(_mm256_hadd_ps(a00, a01), _mm256_hadd_ps(a02, a03));
                    __m256 s1 = _mm256_hadd_ps(_mm256_hadd_ps(a10, a11), _mm256_hadd_ps(a12, a13));
                    __m128 r0 = _mm_add_ps(_mm256_castps256_ps128(s0), _mm256_extractf128_ps(s0, 1));
                    __m128 r1 = _mm_add_ps(_mm256_castps256_ps128(s1), _mm256_extractf128_ps(s1, 1));
                    float f0[4], f1[4];
                    _mm_storeu_ps(f0, r0); _mm_storeu_ps(f1, r1);
                    for (int t = 0; t < 4; t++) {
                        j->logits[(size_t)(t0 + t) * n_exp + e0]     = f0[t];
                        j->logits[(size_t)(t0 + t) * n_exp + e0 + 1] = f1[t];
                    }
                } else {
                    for (int t = 0; t < 4; t++)
                        j->logits[(size_t)(t0 + t) * n_exp + e0] = dot_f32(j->cur + (size_t)(t0 + t) * E, w0, E);
                }
            }
        }
        const int rem_t0 = n4 * 4;
        if (rem_t0 < n) {
            for (int t = rem_t0; t < n; t++) {
                const float *xp = j->cur + (size_t)t * E;
                float *lp = j->logits + (size_t)t * n_exp;
                for (int e_id = 0; e_id < n_exp; e_id++)
                    lp[e_id] = dot_f32(xp, gate_w + (size_t)e_id * E, E);
            }
        }
        return;
    }
#endif
    const int total = n * e_blocks;
    const int grain = total >= 64 ? 2 : 1;
    int lo, hi;
    while (pool_next(f->engine->pool, total, grain, &lo, &hi)) {
        for (int idx = lo; idx < hi; idx++) {
            int t = idx / e_blocks;
            int e0 = (idx % e_blocks) * 4;
            const float *xp = j->cur + (size_t)t * E;
            float *lp = j->logits + (size_t)t * n_exp;
            if (e0 + 4 <= n_exp) {
                float lg[4];
                dot4_f32(E, gate_w + (size_t)e0 * E, E, xp, lg);
                for (int r = 0; r < 4; r++) lp[e0 + r] = lg[r];
            } else {
                for (int e_id = e0; e_id < n_exp; e_id++)
                    lp[e_id] = dot_f32(xp, gate_w + (size_t)e_id * E, E);
            }
        }
    }
}

static inline void q4_moe_route_topk_tok(int n_exp, int K, float *lp, int32_t *t_ids, float *t_w) {
    uint8_t used[512] = { 0 };
    for (int k = 0; k < K; k++) {
        int best = 0; float best_l = -INFINITY;
        for (int e_id = 0; e_id < n_exp; e_id++) {
            if (!used[e_id] && lp[e_id] > best_l) { best_l = lp[e_id]; best = e_id; }
        }
        used[best] = 1;
        t_ids[k] = best;
    }
    const float mx = lp[t_ids[0]];
    float w_sum = 0.0f;
    for (int k = 0; k < K; k++) {
        float w = expf(lp[t_ids[k]] - mx);
        t_w[k] = w;
        w_sum += w;
    }
    const float inv_w = 1.0f / (w_sum + 1e-20f);
    for (int k = 0; k < K; k++) t_w[k] *= inv_w;
}

static void q4_moe_route_topk_job(void *c, int tid, int nth) {
    (void)tid; (void)nth;
    qwen4_moe_job *j = c;
    xellm_fwd_ctx *f = j->fwd;
    const int n_exp = f->cfg->n_expert, K = f->cfg->n_expert_used, n = f->n_tok;
    const int grain = n >= 128 ? 8 : 1;
    int lo, hi;
    while (pool_next(f->engine->pool, n, grain, &lo, &hi)) {
        for (int t = lo; t < hi; t++)
            q4_moe_route_topk_tok(n_exp, K, j->logits + (size_t)t * n_exp,
                                  j->ids + (size_t)t * K, j->weights + (size_t)t * K);
    }
}

static void q4_shared_dot8(xellm_engine *e, const qmat *m, const block_q8 *aq, int row, float y[8]) {
    const int nb = m->in / QK;
    const int group = row / 8;
    size_t qs_step, d_step;
    mm_repack_steps(m->type, nb, &qs_step, &d_step);
    mm_dot8(e, m->type, nb, m->qs + group * qs_step, m->d + group * d_step, aq, y);
}

static void q4_shared_gate_up(qwen4_moe_job *j, int block) {
    const xellm_layer *L = j->fwd->layer_w;
    xellm_engine *e = j->fwd->engine;
    float gate[QK], up[QK];
    for (int r = 0; r < QK; r += 8) {
        q4_shared_dot8(e, &L->ffn_gate_shexp, e->act_q8, block * QK + r, gate + r);
        q4_shared_dot8(e, &L->ffn_up_shexp, e->act_q8, block * QK + r, up + r);
    }
#if defined(__AVX2__)
    __m256 act[4];
    for (int i = 0; i < 4; i++)
        act[i] = _mm256_mul_ps(silu256_ps(_mm256_loadu_ps(gate + i * 8)), _mm256_loadu_ps(up + i * 8));
    quantize_4ymm_q8(act[0], act[1], act[2], act[3], j->shared_act + block);
#else
    for (int i = 0; i < QK; i++) gate[i] = silu(gate[i]) * up[i];
    quantize_q8(gate, j->shared_act + block, QK);
#endif
}

static inline void q4_moe_gu_blk(int ge_type, int ue_type, int nb_e,
                                 size_t rb_ge, size_t rb_ue,
                                 const uint8_t *gw, const uint8_t *uw,
                                 const block_q8 *aq, int r0, int r_end,
                                 block_q8 *hq_dst) {
    float go[QK], uo[QK], act[QK];
    int r = r0;
    for (; r + 4 <= r_end; r += 4)
        moe_dot4_q8(ge_type, nb_e, gw + (size_t)r * rb_ge, aq, go + (r - r0));
    for (; r < r_end; r++)
        go[r - r0] = moe_dot1_q8(ge_type, nb_e, gw + (size_t)r * rb_ge, aq);
    r = r0;
    for (; r + 4 <= r_end; r += 4)
        moe_dot4_q8(ue_type, nb_e, uw + (size_t)r * rb_ue, aq, uo + (r - r0));
    for (; r < r_end; r++)
        uo[r - r0] = moe_dot1_q8(ue_type, nb_e, uw + (size_t)r * rb_ue, aq);
    const int cnt_r = r_end - r0;
    for (int i = 0; i < cnt_r; i++) act[i] = silu(go[i]) * uo[i];
    quantize_q8(act, hq_dst, cnt_r);
}

static void q4_moe_gu_job(void *c, int tid, int nth) {
    qwen4_moe_job *j = c;
    xellm_fwd_ctx *f = j->fwd;
    const xellm_layer *L = f->layer_w;
    const int E = f->cfg->n_embd, FF = f->cfg->n_ff_exp, K = f->cfg->n_expert_used, n = f->n_tok;
    const int nb_e = E / QK, n_ff_blk = j->n_ff_blk;
    const qexps *ge = &L->ffn_gate_exps;
    const qexps *ue = &L->ffn_up_exps;
    const size_t rb_ge = gguf_row_bytes(ge->type, E);
    const size_t rb_ue = gguf_row_bytes(ue->type, E);
    if (n == 1) {
        const int routed = K * n_ff_blk;
        const int total = routed + (j->shared_act ? f->cfg->n_ff_shared / QK : 0);
        const int lo = (total * tid) / nth;
        const int hi = (total * (tid + 1)) / nth;
        const block_q8 *aq = f->engine->act_q8;
        for (int idx = lo; idx < hi; idx++) {
            if (idx >= routed) {
                q4_shared_gate_up(j, idx - routed);
                continue;
            }
            int k = idx / n_ff_blk, blk = idx % n_ff_blk;
            int exp_id = j->ids[k];
            int r0 = blk * QK, r_end = r0 + QK <= FF ? r0 + QK : FF;
            q4_moe_gu_blk(ge->type, ue->type, nb_e, rb_ge, rb_ue,
                          (const uint8_t *)ge->w + (size_t)exp_id * ge->expert_bytes,
                          (const uint8_t *)ue->w + (size_t)exp_id * ue->expert_bytes,
                          aq, r0, r_end, j->hq + (size_t)k * n_ff_blk + blk);
        }
        return;
    }
    if (j->n_uniq > 0) {
        const int total = j->n_uniq * n_ff_blk;
        const int lo = (total * tid) / nth;
        const int hi = (total * (tid + 1)) / nth;
        for (int idx = lo; idx < hi; idx++) {
                int u = idx / n_ff_blk, blk = idx % n_ff_blk;
                int exp_id = j->u_exp[u], off = j->u_off[u], cnt = j->u_off[u + 1] - off;
                int r0 = blk * QK, r_end = r0 + QK <= FF ? r0 + QK : FF;
                const uint8_t *gw = (const uint8_t *)ge->w + (size_t)exp_id * ge->expert_bytes;
                const uint8_t *uw = (const uint8_t *)ue->w + (size_t)exp_id * ue->expert_bytes;
                const int cnt_r = r_end - r0;
                if (cnt == 1) {
                    int t = j->u_tok[off], k = j->u_k[off];
                    q4_moe_gu_blk(ge->type, ue->type, nb_e, rb_ge, rb_ue, gw, uw,
                                  f->engine->act_q8 + (size_t)t * f->qstride, r0, r_end,
                                  j->hq + ((size_t)t * K + k) * n_ff_blk + blk);
                    continue;
                }
                if (moe_dot2xN_supported(ge->type) && moe_dot2xN_supported(ue->type)) {
                    for (int c0 = 0; c0 < cnt; c0 += 4) {
                        int n_c = cnt - c0 < 4 ? cnt - c0 : 4;
                        if (n_c == 1) {
                            int t = j->u_tok[off + c0], k = j->u_k[off + c0];
                            q4_moe_gu_blk(ge->type, ue->type, nb_e, rb_ge, rb_ue, gw, uw,
                                          f->engine->act_q8 + (size_t)t * f->qstride, r0, r_end,
                                          j->hq + ((size_t)t * K + k) * n_ff_blk + blk);
                            continue;
                        }
                        int contig = 1;
                        int t0 = j->u_tok[off + c0];
                        for (int c = 1; c < n_c; c++) {
                            if (j->u_tok[off + c0 + c] != t0 + c) { contig = 0; break; }
                        }
                        block_q8 aq_buf[4 * 128];
                        const block_q8 *aq_ptr = NULL;
                        int astride = f->qstride;
                        if (contig) {
                            aq_ptr = f->engine->act_q8 + (size_t)t0 * f->qstride;
                        } else if (nb_e <= 128) {
                            for (int c = 0; c < n_c; c++) {
                                int t = j->u_tok[off + c0 + c];
                                memcpy(aq_buf + (size_t)c * nb_e,
                                       f->engine->act_q8 + (size_t)t * f->qstride,
                                       (size_t)nb_e * sizeof(block_q8));
                            }
                            aq_ptr = aq_buf;
                            astride = nb_e;
                        }
                        if (aq_ptr) {
                            float go[4][QK], uo[4][QK];
                            int r = r0;
                            for (; r + 2 <= r_end; r += 2) {
                                float og[4][2], ou[4][2];
                                moe_dot2xN_q8(f->engine, ge->type, nb_e, gw + (size_t)r * rb_ge, aq_ptr, astride, n_c, og);
                                moe_dot2xN_q8(f->engine, ue->type, nb_e, uw + (size_t)r * rb_ue, aq_ptr, astride, n_c, ou);
                                for (int c = 0; c < n_c; c++) {
                                    go[c][r - r0 + 0] = og[c][0];
                                    go[c][r - r0 + 1] = og[c][1];
                                    uo[c][r - r0 + 0] = ou[c][0];
                                    uo[c][r - r0 + 1] = ou[c][1];
                                }
                            }
                            for (; r < r_end; r++) {
                                for (int c = 0; c < n_c; c++) {
                                    const block_q8 *aq_c = aq_ptr + (size_t)c * astride;
                                    go[c][r - r0] = moe_dot1_q8(ge->type, nb_e, gw + (size_t)r * rb_ge, aq_c);
                                    uo[c][r - r0] = moe_dot1_q8(ue->type, nb_e, uw + (size_t)r * rb_ue, aq_c);
                                }
                            }
                            for (int c = 0; c < n_c; c++) {
                                float act[QK];
                                for (int i = 0; i < cnt_r; i++) act[i] = silu(go[c][i]) * uo[c][i];
                                int t = j->u_tok[off + c0 + c], k = j->u_k[off + c0 + c];
                                quantize_q8(act, j->hq + ((size_t)t * K + k) * n_ff_blk + blk, cnt_r);
                            }
                            continue;
                        }
                        for (int c = 0; c < n_c; c++) {
                            int t = j->u_tok[off + c0 + c], k = j->u_k[off + c0 + c];
                            q4_moe_gu_blk(ge->type, ue->type, nb_e, rb_ge, rb_ue, gw, uw,
                                          f->engine->act_q8 + (size_t)t * f->qstride, r0, r_end,
                                          j->hq + ((size_t)t * K + k) * n_ff_blk + blk);
                        }
                    }
                    continue;
                }
                for (int c = 0; c < cnt; c++) {
                    int t = j->u_tok[off + c], k = j->u_k[off + c];
                    q4_moe_gu_blk(ge->type, ue->type, nb_e, rb_ge, rb_ue, gw, uw,
                                  f->engine->act_q8 + (size_t)t * f->qstride, r0, r_end,
                                  j->hq + ((size_t)t * K + k) * n_ff_blk + blk);
                }
        }
        return;
    }
    const int total = n * K * n_ff_blk;
    int lo, hi;
    while (pool_next(f->engine->pool, total, 1, &lo, &hi)) {
        for (int idx = lo; idx < hi; idx++) {
            int tk = idx / n_ff_blk, blk = idx % n_ff_blk;
            int t = tk / K, k = tk % K;
            int exp_id = j->ids[(size_t)t * K + k];
            int r0 = blk * QK, r_end = r0 + QK <= FF ? r0 + QK : FF;
            q4_moe_gu_blk(ge->type, ue->type, nb_e, rb_ge, rb_ue,
                          (const uint8_t *)ge->w + (size_t)exp_id * ge->expert_bytes,
                          (const uint8_t *)ue->w + (size_t)exp_id * ue->expert_bytes,
                          f->engine->act_q8 + (size_t)t * f->qstride, r0, r_end,
                          j->hq + ((size_t)t * K + k) * n_ff_blk + blk);
        }
    }
}

static inline void q4_moe_down_accum(int de_type, int nb_ff, size_t rb_de,
                                     const uint8_t *dw_base, const block_q8 *hq_k,
                                     float w_k, int r0, int r1, float *op, int init) {
    int r = r0;
    for (; r + 4 <= r1; r += 4) {
        float do4[4];
        moe_dot4_q8(de_type, nb_ff, dw_base + (size_t)r * rb_de, hq_k, do4);
        for (int i = 0; i < 4; i++) op[r + i] = (init ? 0.0f : op[r + i]) + w_k * do4[i];
    }
    for (; r < r1; r++) {
        float v = w_k * moe_dot1_q8(de_type, nb_ff, dw_base + (size_t)r * rb_de, hq_k);
        op[r] = init ? v : op[r] + v;
    }
}

static void q4_moe_down_job(void *c, int tid, int nth) {
    qwen4_moe_job *j = c;
    xellm_fwd_ctx *f = j->fwd;
    const xellm_layer *L = f->layer_w;
    const int E = f->cfg->n_embd, FF = f->cfg->n_ff_exp, K = f->cfg->n_expert_used, n = f->n_tok;
    const int nb_ff = FF / QK, n_ff_blk = j->n_ff_blk, e_out_blk = j->e_out_blk;
    const qexps *de = &L->ffn_down_exps;
    const size_t rb_de = gguf_row_bytes(de->type, FF);
    if (n == 1) {
        const int n4 = (E + 3) / 4;
        const int r0 = ((n4 * tid) / nth) * 4;
        int r1 = ((n4 * (tid + 1)) / nth) * 4;
        if (r1 > E) r1 = E;
        if (r0 >= r1) return;
        float *op = j->out;
        for (int k = 0; k < K; k++) {
            const int exp_id = j->ids[k];
            q4_moe_down_accum(de->type, nb_ff, rb_de,
                              (const uint8_t *)de->w + (size_t)exp_id * de->expert_bytes,
                              j->hq + (size_t)k * n_ff_blk, j->weights[k], r0, r1, op, k == 0);
        }
        if (j->shared_act) {
            const int groups = E / 8;
            for (int g = groups * tid / nth; g < groups * (tid + 1) / nth; g++)
                q4_shared_dot8(f->engine, &L->ffn_down_shexp, j->shared_act, g * 8, j->shared_out + g * 8);
        }
        return;
    }
    if (j->n_uniq > 0) {
        const int n4 = (E + 3) / 4;
        const int r0 = ((n4 * tid) / nth) * 4;
        int r1 = ((n4 * (tid + 1)) / nth) * 4;
        if (r1 > E) r1 = E;
        if (r0 >= r1) return;
        if (n <= 4 && K <= 8) {
            /* Preserve exact k=0..K-1 float summation order for lossless MTP/greedy parity. */
            float tmp[4][8][256];
            for (int rb = r0; rb < r1; rb += 256) {
                int re = rb + 256 <= r1 ? rb + 256 : r1;
                int nr = re - rb;
                for (int u = 0; u < j->n_uniq; u++) {
                    const int exp_id = j->u_exp[u];
                    const int off = j->u_off[u], cnt = j->u_off[u + 1] - off;
                    const uint8_t *dw_base = (const uint8_t *)de->w + (size_t)exp_id * de->expert_bytes;
                    if (cnt >= 2 && moe_dot2xN_supported(de->type) && n_ff_blk <= 32) {
                        block_q8 hq_buf[4 * 32];
                        for (int c = 0; c < cnt; c++) {
                            int t = j->u_tok[off + c], k = j->u_k[off + c];
                            memcpy(hq_buf + (size_t)c * n_ff_blk,
                                   j->hq + ((size_t)t * K + k) * n_ff_blk,
                                   (size_t)n_ff_blk * sizeof(block_q8));
                        }
                        int r = rb;
                        for (; r + 2 <= re; r += 2) {
                            float do2[4][2];
                            moe_dot2xN_q8(f->engine, de->type, nb_ff, dw_base + (size_t)r * rb_de, hq_buf, n_ff_blk, cnt, do2);
                            for (int c = 0; c < cnt; c++) {
                                int t = j->u_tok[off + c], k = j->u_k[off + c];
                                tmp[t][k][r - rb + 0] = do2[c][0];
                                tmp[t][k][r - rb + 1] = do2[c][1];
                            }
                        }
                        for (; r < re; r++) {
                            for (int c = 0; c < cnt; c++) {
                                int t = j->u_tok[off + c], k = j->u_k[off + c];
                                tmp[t][k][r - rb] = moe_dot1_q8(de->type, nb_ff, dw_base + (size_t)r * rb_de, hq_buf + (size_t)c * n_ff_blk);
                            }
                        }
                    } else {
                        for (int c = 0; c < cnt; c++) {
                            int t = j->u_tok[off + c], k = j->u_k[off + c];
                            const block_q8 *hq_k = j->hq + ((size_t)t * K + k) * n_ff_blk;
                            int r = rb;
                            for (; r + 4 <= re; r += 4)
                                moe_dot4_q8(de->type, nb_ff, dw_base + (size_t)r * rb_de, hq_k, &tmp[t][k][r - rb]);
                            for (; r < re; r++)
                                tmp[t][k][r - rb] = moe_dot1_q8(de->type, nb_ff, dw_base + (size_t)r * rb_de, hq_k);
                        }
                    }
                }
                for (int t = 0; t < n; t++) {
                    float *op = j->out + (size_t)t * E + rb;
                    const float *t_w = j->weights + (size_t)t * K;
                    for (int i = 0; i < nr; i++) {
                        float acc = 0.0f;
                        for (int k = 0; k < K; k++) acc += t_w[k] * tmp[t][k][i];
                        op[i] = acc;
                    }
                }
            }
            return;
        }
        for (int u = 0; u < j->n_uniq; u++) {
            const int exp_id = j->u_exp[u];
            const int off = j->u_off[u], cnt = j->u_off[u + 1] - off;
            const uint8_t *dw_base = (const uint8_t *)de->w + (size_t)exp_id * de->expert_bytes;
            if (cnt >= 2 && moe_dot2xN_supported(de->type) && n_ff_blk <= 32) {
                for (int c0 = 0; c0 < cnt; c0 += 8) {
                    int n_c = cnt - c0 < 8 ? cnt - c0 : 8;
                    if (n_c == 1) {
                        int t = j->u_tok[off + c0], k = j->u_k[off + c0];
                        q4_moe_down_accum(de->type, nb_ff, rb_de, dw_base,
                                          j->hq + ((size_t)t * K + k) * n_ff_blk,
                                          j->weights[(size_t)t * K + k], r0, r1, j->out + (size_t)t * E, 0);
                        continue;
                    }
                    block_q8 hq_buf[8 * 32];
                    for (int c = 0; c < n_c; c++) {
                        int t = j->u_tok[off + c0 + c], k = j->u_k[off + c0 + c];
                        memcpy(hq_buf + (size_t)c * n_ff_blk,
                               j->hq + ((size_t)t * K + k) * n_ff_blk,
                               (size_t)n_ff_blk * sizeof(block_q8));
                    }
                    int r = r0;
                    for (; r + 2 <= r1; r += 2) {
                        float do2[8][2];
                        moe_dot2xN_q8(f->engine, de->type, nb_ff, dw_base + (size_t)r * rb_de, hq_buf, n_ff_blk, n_c, do2);
                        for (int c = 0; c < n_c; c++) {
                            int t = j->u_tok[off + c0 + c], k = j->u_k[off + c0 + c];
                            float w_k = j->weights[(size_t)t * K + k];
                            float *op = j->out + (size_t)t * E;
                            op[r + 0] += w_k * do2[c][0];
                            op[r + 1] += w_k * do2[c][1];
                        }
                    }
                    for (; r < r1; r++) {
                        for (int c = 0; c < n_c; c++) {
                            int t = j->u_tok[off + c0 + c], k = j->u_k[off + c0 + c];
                            float w_k = j->weights[(size_t)t * K + k];
                            j->out[(size_t)t * E + r] += w_k * moe_dot1_q8(de->type, nb_ff, dw_base + (size_t)r * rb_de, hq_buf + (size_t)c * n_ff_blk);
                        }
                    }
                }
                continue;
            }
            for (int c = 0; c < cnt; c++) {
                int t = j->u_tok[off + c], k = j->u_k[off + c];
                q4_moe_down_accum(de->type, nb_ff, rb_de, dw_base,
                                  j->hq + ((size_t)t * K + k) * n_ff_blk,
                                  j->weights[(size_t)t * K + k], r0, r1, j->out + (size_t)t * E, 0);
            }
        }
        return;
    }
    const int total = n * e_out_blk;
    int lo, hi;
    while (pool_next(f->engine->pool, total, 1, &lo, &hi)) {
        for (int idx = lo; idx < hi; idx++) {
            int t = idx / e_out_blk;
            int r0 = (idx % e_out_blk) * 16;
            int r1 = r0 + 16 <= E ? r0 + 16 : E;
            float *op = j->out + (size_t)t * E;
            const int32_t *t_ids = j->ids + (size_t)t * K;
            const float *t_w = j->weights + (size_t)t * K;
            const block_q8 *t_hq = j->hq + (size_t)t * K * n_ff_blk;
            int r = r0;
            for (; r + 4 <= r1; r += 4) {
                float acc[4] = { 0 };
                for (int k = 0; k < K; k++) {
                    const int exp_id = t_ids[k];
                    const float w_k = t_w[k];
                    const uint8_t *dw = (const uint8_t *)de->w + (size_t)exp_id * de->expert_bytes + (size_t)r * rb_de;
                    float do4[4];
                    moe_dot4_q8(de->type, nb_ff, dw, t_hq + (size_t)k * n_ff_blk, do4);
                    for (int i = 0; i < 4; i++) acc[i] += w_k * do4[i];
                }
                for (int i = 0; i < 4; i++) op[r + i] = acc[i];
            }
            for (; r < r1; r++) {
                float acc = 0.0f;
                for (int k = 0; k < K; k++) {
                    const int exp_id = t_ids[k];
                    const float w_k = t_w[k];
                    const uint8_t *dw = (const uint8_t *)de->w + (size_t)exp_id * de->expert_bytes + (size_t)r * rb_de;
                    acc += w_k * moe_dot1_q8(de->type, nb_ff, dw, t_hq + (size_t)k * n_ff_blk);
                }
                op[r] = acc;
            }
        }
    }
}

static int run_q4_shexp_gpu(xellm_fwd_ctx *f, const float *cur, float *out,
                     float *sh_g, float *sh_u, float *sh_out,
                     int ha_ready, int sync) {
    xellm_engine *e = f->engine; const xellm_config *c = f->cfg; const xellm_layer *L = f->layer_w;
    const int n = f->n_tok, E = c->n_embd, FF_sh = c->n_ff_shared;
    if (!e->gpu || !e->ha_is_gpu || !e->q4_buf_is_gpu) return -1;
    if (!ha_ready && xellm_gpu_quant_f16(e->gpu, cur, E, e->act_f16_buf, E, n, E) != 0) return -1;
    if (n == 1 && e->gpu_tg && e->act_f16_buf_b &&
        L->ffn_gate_shexp.type == GT_Q8_0 && L->ffn_gate_shexp.qs && L->ffn_gate_shexp.d &&
        L->ffn_up_shexp.type == GT_Q8_0 && L->ffn_up_shexp.qs && L->ffn_up_shexp.d &&
        L->ffn_down_shexp.type == GT_Q8_0 && L->ffn_down_shexp.qs && L->ffn_down_shexp.d &&
        (E % QK) == 0 && (FF_sh % QK) == 0) {
        if (xellm_gpu_gemv_q8_0_f16_gu_silu_async(e->gpu, L->ffn_gate_shexp.qs, L->ffn_gate_shexp.d,
                                                L->ffn_up_shexp.qs, L->ffn_up_shexp.d,
                                                e->act_f16_buf_b, e->act_f16_buf, FF_sh, E) != 0)
            return -1;
        if (xellm_gpu_barrier(e->gpu) != 0) return -1;
        if (xellm_gpu_gemv_q_f16_async(e->gpu, GT_Q8_0, L->ffn_down_shexp.qs, L->ffn_down_shexp.d,
                                     sh_out, e->act_f16_buf_b, E, FF_sh) != 0)
            return -1;
        if (xellm_gpu_barrier(e->gpu) != 0) return -1;
        if (xellm_gpu_q4_shexp_gate_add(e->gpu, out, cur, L->ffn_gate_inp_shexp, sh_out, n, E) != 0)
            return -1;
        return sync ? xellm_gpu_sync(e->gpu) : 0;
    }
    /* Fused 2D SLM gate+up+silu -> f16 into e->act_f16_buf_b (XELLM_GPU_GU_2D=0: 2 GEMMs + silu_mul into e->act_f16_buf). */
    const void *act_buf = e->act_f16_buf;
    if (xellm_gpu_gu_2d_enabled(e->gpu) && e->act_f16_buf_b &&
        xellm_gpu_mm_q4_f16_gate_up_act_async(e->gpu, &L->ffn_gate_shexp, &L->ffn_up_shexp,
                                            e->act_f16_buf, E, e->act_f16_buf_b, FF_sh, n, 0) == 0) {
        act_buf = e->act_f16_buf_b;
    } else {
        mm_task ts1[] = { { &L->ffn_gate_shexp, sh_g, FF_sh }, { &L->ffn_up_shexp, sh_u, FF_sh } };
        if (xellm_gpu_mm_q_f16_async(e->gpu, ts1, 2, e->act_f16_buf, E, n) != 0) return -1;
        if (xellm_gpu_silu_mul_f16(e->gpu, sh_g, FF_sh, sh_u, FF_sh, e->act_f16_buf, FF_sh, n, FF_sh) != 0) return -1;
    }
    mm_task ts2[] = { { &L->ffn_down_shexp, sh_out, E } };
    if (xellm_gpu_mm_q_f16_async(e->gpu, ts2, 1, act_buf, FF_sh, n) != 0) return -1;
    if (xellm_gpu_q4_shexp_gate_add(e->gpu, out, cur, L->ffn_gate_inp_shexp, sh_out, n, E) != 0) return -1;
    return sync ? xellm_gpu_sync(e->gpu) : 0;
}

int ops_q4_moe_ex(xellm_fwd_ctx *f, const float *cur, float *out, float *ws, int ha_ready, int sync_out) {
    const xellm_config *c = f->cfg;
    const xellm_layer *L = f->layer_w;
    const int n = f->n_tok, E = c->n_embd, FF = c->n_ff_exp, FF_sh = c->n_ff_shared;
    const int n_exp = c->n_expert, K = c->n_expert_used;
    const int n_ff_blk = (FF + QK - 1) / QK;

    xellm_arena a = xellm_arena_init(ws, SIZE_MAX);
    float *logits  = XELLM_ARENA_ALLOC(&a, (size_t)n * n_exp, float);
    float *weights = XELLM_ARENA_ALLOC(&a, (size_t)n * K, float);
    float *sh_g    = XELLM_ARENA_ALLOC(&a, (size_t)n * FF_sh, float);
    float *sh_u    = XELLM_ARENA_ALLOC(&a, (size_t)n * FF_sh, float);
    float *sh_out  = XELLM_ARENA_ALLOC(&a, (size_t)n * E, float);
    int32_t *ids   = XELLM_ARENA_ALLOC(&a, (size_t)n * K, int32_t);
    block_q8 *hq   = XELLM_ARENA_ALLOC(&a, (size_t)n * K * n_ff_blk, block_q8);

    const int pr = f->engine->prof_on, pm = n > 1 ? 1 : 0;
    double pt = pr ? xellm_prof_now() : 0.0;

    qwen4_moe_job j = {
        f, cur, out, logits, weights, ids, hq,
        (n_exp + 3) / 4, n_ff_blk, (E + 15) / 16,
        0, NULL, NULL, NULL, NULL, NULL, NULL
    };

    /* 1. Softmax router + top-K + normalize */
    pool_run(f->engine->pool, q4_moe_route_proj_job, &j);
    if (n == 1) {
        q4_moe_route_topk_tok(n_exp, K, logits, ids, weights);
    } else {
        pool_run(f->engine->pool, q4_moe_route_topk_job, &j);
    }
    if (pr) { double now = xellm_prof_now(); f->engine->q4_prof[pm].moe_route += now - pt; pt = now; }

    const int use_gpu_moe = q4_gpu_f16_active(f) && f->engine->q4_buf_is_gpu;
    const int use_gpu_tg = !use_gpu_moe && n == 1 && f->engine->gpu_tg &&
                           xellm_engine_gpu_active(f->engine) && f->engine->ha_is_gpu &&
                           f->engine->q4_buf_is_gpu && !fw_had_block(f);
    int gpu_tg_active = 0;
    int cpu_quant_done = 0;
    if (use_gpu_moe && qwen4_moe_gpu(f, cur, out, ids, weights, ha_ready) == 0) {
        if (pr) { double now = xellm_prof_now(); f->engine->q4_prof[pm].moe_exps += now - pt; pt = now; }
        goto shared_expert;
    }
    if (use_gpu_tg && qwen4_moe_gpu_tg(f, cur, out, ids, weights, ha_ready) == 0) {
        gpu_tg_active = 1;
        if (pr) { double now = xellm_prof_now(); f->engine->q4_prof[pm].moe_exps += now - pt; pt = now; }
        goto shared_expert;
    }

    /* 2. Routed experts from mmap */
    ops_quant(f, cur, E, E);
    cpu_quant_done = 1;
    ha_ready = 0;
    if (f->ha_ready || f->engine->fp16) {
        for (int t = 0; t < n; t++)
            quantize_q8(cur + (size_t)t * E, f->engine->act_q8 + (size_t)t * (E / QK), E);
        f->qstride = E / QK;
    }
    int16_t u_exp_s[512], u_off_s[513], u_tok_s[512], u_k_s[512];
    int16_t *u_tok_heap = NULL, *u_k_heap = NULL;
    if (n >= 2 && n_exp <= 512) {
        int16_t cnt[512], pos[512];
        memset(cnt, 0, (size_t)n_exp * sizeof(int16_t));
        int n_uniq = 0;
        const int nk = n * K;
        for (int i = 0; i < nk; i++) {
            int e = ids[i];
            if (cnt[e] == 0) u_exp_s[n_uniq++] = (int16_t)e;
            cnt[e]++;
        }
        u_off_s[0] = 0;
        for (int u = 0; u < n_uniq; u++) {
            int e = u_exp_s[u];
            pos[e] = u_off_s[u];
            u_off_s[u + 1] = u_off_s[u] + cnt[e];
        }
        int16_t *ut = u_tok_s, *uk = u_k_s;
        if (nk > 512) {
            u_tok_heap = malloc((size_t)nk * sizeof(int16_t));
            u_k_heap   = malloc((size_t)nk * sizeof(int16_t));
            if (u_tok_heap && u_k_heap) { ut = u_tok_heap; uk = u_k_heap; }
            else { free(u_tok_heap); free(u_k_heap); u_tok_heap = u_k_heap = NULL; n_uniq = 0; }
        }
        if (n_uniq > 0) {
            for (int i = 0; i < nk; i++) {
                int e = ids[i];
                int p = pos[e]++;
                ut[p] = (int16_t)(i / K);
                uk[p] = (int16_t)(i % K);
            }
            j.n_uniq = n_uniq;
            j.u_exp = u_exp_s;
            j.u_off = u_off_s;
            j.u_tok = ut;
            j.u_k   = uk;
            memset(out, 0, (size_t)n * E * sizeof(float));
        }
    }
    if (n == 1 && !use_gpu_moe && !f->engine->fp16 && !fw_had_block(f) &&
        FF_sh > 0 && FF_sh % QK == 0 && E % QK == 0 && c->n_ff == FF_sh) {
        if (f->engine->qwen4_shared_fusion &&
            L->ffn_gate_shexp.qs && L->ffn_gate_shexp.d && !L->ffn_gate_shexp.had_block &&
            L->ffn_up_shexp.qs && L->ffn_up_shexp.d && !L->ffn_up_shexp.had_block &&
            L->ffn_down_shexp.qs && L->ffn_down_shexp.d && !L->ffn_down_shexp.had_block) {
            /* The fused path needs only Q8 blocks in the shared up scratch. */
            j.shared_act = (block_q8 *)sh_u;
            j.shared_out = sh_out;
        }
    }
    pool_run(f->engine->pool, q4_moe_gu_job, &j);
    pool_run(f->engine->pool, q4_moe_down_job, &j);
    free(u_tok_heap);
    free(u_k_heap);
    if (pr) { double now = xellm_prof_now(); f->engine->q4_prof[pm].moe_exps += now - pt; pt = now; }

    /* 3. Shared expert */
shared_expert:;
    if (gpu_tg_active) pool_set_spin(f->engine->pool, 0);
    if ((use_gpu_moe || gpu_tg_active) && f->engine->ha_is_gpu &&
        run_q4_shexp_gpu(f, cur, out, sh_g, sh_u, sh_out, ha_ready || gpu_tg_active, sync_out) == 0) {
        if (gpu_tg_active) pool_set_spin(f->engine->pool, 1);
        if (pr) f->engine->q4_prof[pm].shexp += xellm_prof_now() - pt;
        return !sync_out;
    }
    if (use_gpu_moe || gpu_tg_active) xellm_gpu_sync(f->engine->gpu);
    if (gpu_tg_active) pool_set_spin(f->engine->pool, 1);
    if (!j.shared_act) {
        if (!cpu_quant_done) ops_quant(f, cur, E, E);
        mm_task ts1[] = { { &L->ffn_gate_shexp, sh_g, FF_sh }, { &L->ffn_up_shexp, sh_u, FF_sh } };
        ops_mm(f, ts1, 2);
        ops_act_mul_quant(f, sh_g, sh_u, FF_sh, XELLM_ACT_SILU);
        mm_task ts2[] = { { &L->ffn_down_shexp, sh_out, E } };
        ops_mm(f, ts2, 1);
    }

    for (int t = 0; t < n; t++) {
        const float *xp = cur + (size_t)t * E;
        const float *sp = sh_out + (size_t)t * E;
        float *op = out + (size_t)t * E;
        float s = dot_f32(L->ffn_gate_inp_shexp, xp, E);
        float sg = q4_sigmoid(s);
        int i = 0;
#if defined(__AVX2__)
        __m256 vsg = _mm256_set1_ps(sg);
        for (; i + 8 <= E; i += 8)
            _mm256_storeu_ps(op + i, _mm256_fmadd_ps(vsg, _mm256_loadu_ps(sp + i), _mm256_loadu_ps(op + i)));
#endif
        for (; i < E; i++) op[i] += sg * sp[i];
    }
    if (pr) f->engine->q4_prof[pm].shexp += xellm_prof_now() - pt;
    return 0;
}

void ops_q4_moe(xellm_fwd_ctx *f, const float *cur, float *out, float *ws) {
    ops_q4_moe_ex(f, cur, out, ws, 0, 1);
}
