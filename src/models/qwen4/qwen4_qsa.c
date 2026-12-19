#include "qwen4/qwen4.h"
#include "ops_simd.h"
#include "kv_tq4.h"
#include "arena.h"
#include <stdlib.h>
#include <string.h>

static void q4_rope_vec(float *x, int dim, int r_dim, int pos, const double *ifreq) {
    const int r2 = r_dim / 2;
    for (int j = 0; j < r2; j++) {
        double ang = (double)pos * ifreq[j];
        float cs = (float)cos(ang), sn = (float)sin(ang);
        float x0 = x[j], x1 = x[j + r2];
        x[j]      = x0 * cs - x1 * sn;
        x[j + r2] = x0 * sn + x1 * cs;
    }
    (void)dim;
}

void ops_q4_qsa_update_kpool(xellm_fwd_ctx *f, int a, const float *idx_k) {
    const xellm_config *c = f->cfg;
    const xellm_layer *L = f->layer_w;
    const int n = f->n_tok, KP = c->indexer_kpool, ID = c->indexer_head_dim;
    const int D = xellm_layer_head_dim(c, f->layer);
    const int r_dim = c->rope_dim > 0 ? c->rope_dim : D;
    const double *ifreq = f->ifreq_override ? f->ifreq_override : f->engine->inv_freq;
    float *k_raw_cache  = f->idx_k_raw_override  ? f->idx_k_raw_override  : (a >= 0 && f->session->idx_k_raw  ? f->session->idx_k_raw[a]  : NULL);
    float *k_pool_cache = f->idx_k_pool_override ? f->idx_k_pool_override : (a >= 0 && f->session->idx_k_pool ? f->session->idx_k_pool[a] : NULL);
    if (!k_raw_cache || !k_pool_cache || KP <= 0) return;

    const float inv_kp = 1.0f / (float)KP;
    for (int t = 0; t < n; t++) {
        const int p = f->pos0 + t;
        memcpy(k_raw_cache + (size_t)p * ID, idx_k + (size_t)t * ID, (size_t)ID * sizeof(float));
        if ((p + 1) % KP == 0) {
            const int b = p / KP;
            float *dst = k_pool_cache + (size_t)b * ID;
            memset(dst, 0, (size_t)ID * sizeof(float));
            for (int m = 0; m < KP; m++) {
                const float *kr = k_raw_cache + (size_t)(b * KP + m) * ID;
                for (int i = 0; i < ID; i++) dst[i] += kr[i];
            }
            for (int i = 0; i < ID; i++) dst[i] *= inv_kp;
            rmsnorm(dst, L->index_k_norm, dst, ID, c->eps);
            q4_rope_vec(dst, ID, r_dim, b * KP, ifreq);
        }
    }
}

typedef struct {
    const xellm_fwd_ctx *fwd;
    const float *query;
    const float *gate;
    float *out;
    float *idx_q;
    const float *k_pool_cache;
    const void *k_cache;
    const void *v_cache;
    const double *ifreq;
    int *sel_all;
    int *n_sel_arr;
    float *scores_all;
    int *pids_all;
    size_t max_sel_per_tok;
    int max_full_p;
    int n_top_pool;
    int r_dim;
    int kv_elem_bytes;
    float scale;
    float idx_scale;
} qsa_sparse_job;

static void qsa_select_tok(const qsa_sparse_job *j, int t, int *sel_pos, int *n_sel_out,
                           float *scores, int *pool_ids) {
    const xellm_fwd_ctx *f = j->fwd;
    const xellm_config *c = f->cfg;
    const xellm_layer *L = f->layer_w;
    const int KP = c->indexer_kpool, ID = c->indexer_head_dim, IH = c->indexer_n_head;
    const int p = f->pos0 + t;
    const int n_full_p = (p + 1) / KP;
    const int tail_start = n_full_p * KP;
    int n_sel = 0;

    if (p + 1 <= c->indexer_top_k) {
        for (int kp = 0; kp <= p; kp++) sel_pos[n_sel++] = kp;
        *n_sel_out = n_sel;
        return;
    }

    float *iq_t = j->idx_q + (size_t)t * IH * ID;
    for (int h = 0; h < IH; h++) {
        rmsnorm(iq_t + (size_t)h * ID, L->index_q_norm, iq_t + (size_t)h * ID, ID, c->eps);
        q4_rope_vec(iq_t + (size_t)h * ID, ID, j->r_dim, p, j->ifreq);
    }
    for (int b = 0; b < n_full_p; b++) {
        const float *kp_v = j->k_pool_cache + (size_t)b * ID;
        float sc = 0.0f;
        for (int h = 0; h < IH; h++) {
            const float *qh = iq_t + (size_t)h * ID;
            float d = 0.0f;
            int i = 0;
#if defined(__AVX2__)
            __m256 vd = _mm256_setzero_ps();
            for (; i + 8 <= ID; i += 8)
                vd = _mm256_fmadd_ps(_mm256_loadu_ps(qh + i), _mm256_loadu_ps(kp_v + i), vd);
            d = hsum256_ps(vd);
#endif
            for (; i < ID; i++) d += qh[i] * kp_v[i];
            if (d > 0.0f) sc += d;
        }
        scores[b] = sc * j->idx_scale;
        pool_ids[b] = b;
    }
    int take_p = j->n_top_pool < n_full_p ? j->n_top_pool : n_full_p;
    for (int k = 0; k < take_p; k++) {
        int best = k;
        for (int b = k + 1; b < n_full_p; b++) {
            if (scores[pool_ids[b]] > scores[pool_ids[best]]) best = b;
        }
        int tmp = pool_ids[k]; pool_ids[k] = pool_ids[best]; pool_ids[best] = tmp;
        int b_id = pool_ids[k];
        for (int m = 0; m < KP; m++) sel_pos[n_sel++] = b_id * KP + m;
    }
    for (int kp = tail_start; kp <= p; kp++) sel_pos[n_sel++] = kp;
    *n_sel_out = n_sel;
}

static void qsa_mha_one(const qsa_sparse_job *j, int t, int h, const int *sel_pos, int n_sel) {
    const xellm_config *c = j->fwd->cfg;
    const int H = c->n_head, KV = xellm_layer_kv_head(c, j->fwd->layer);
    const int D = xellm_layer_head_dim(c, j->fwd->layer);
    const int gqa = H / KV, kvh = h / gqa;
    const size_t kvd = (size_t)KV * D;
    const float *qp = j->query + ((size_t)t * H + h) * D;
    const float *gp = j->gate + (size_t)t * (2 * H * D) + (size_t)(2 * h + 1) * D;
    float *op = j->out + ((size_t)t * H + h) * D;
    memset(op, 0, (size_t)D * sizeof(float));
    float m_val = -INFINITY, l_val = 0.0f;

    for (int si = 0; si < n_sel; si++) {
        const int kp = sel_pos[si];
        float sc = 0.0f;
        if (j->kv_elem_bytes == 1) {
            const size_t hb = XELLM_TQ4_HEAD_BYTES(D);
            const uint8_t *k_ptr = (const uint8_t *)j->k_cache + ((size_t)kp * KV + kvh) * hb;
            float kf[XELLM_MAX_HEAD_DIM];
            xellm_tq4_unpack_head(k_ptr, kf, j->fwd->layer, kvh, D);
            for (int d = 0; d < D; d++) sc += qp[d] * kf[d];
        } else if (j->kv_elem_bytes == 2) {
            const uint16_t *k_ptr = (const uint16_t *)j->k_cache + (size_t)kp * kvd + (size_t)kvh * D;
            int d = 0;
#if defined(__F16C__) && defined(__AVX2__)
            __m256 vsum = _mm256_setzero_ps();
            for (; d + 8 <= D; d += 8) {
                __m256 vk = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(k_ptr + d)));
                vsum = _mm256_fmadd_ps(_mm256_loadu_ps(qp + d), vk, vsum);
            }
            sc = hsum256_ps(vsum);
#endif
            for (; d < D; d++) sc += qp[d] * lf_f16_to_f32(k_ptr[d]);
        } else {
            const float *k_ptr = (const float *)j->k_cache + (size_t)kp * kvd + (size_t)kvh * D;
            int d = 0;
#if defined(__AVX2__)
            __m256 vsum = _mm256_setzero_ps();
            for (; d + 8 <= D; d += 8)
                vsum = _mm256_fmadd_ps(_mm256_loadu_ps(qp + d), _mm256_loadu_ps(k_ptr + d), vsum);
            sc = hsum256_ps(vsum);
#endif
            for (; d < D; d++) sc += qp[d] * k_ptr[d];
        }
        sc *= j->scale;
        float m_new = sc > m_val ? sc : m_val;
        float alpha = m_val == -INFINITY ? 0.0f : expf(m_val - m_new);
        float w = expf(sc - m_new);
        l_val = l_val * alpha + w;
        if (j->kv_elem_bytes == 1) {
            const size_t hb = XELLM_TQ4_HEAD_BYTES(D);
            const uint8_t *v_ptr = (const uint8_t *)j->v_cache + ((size_t)kp * KV + kvh) * hb;
            float vf[XELLM_MAX_HEAD_DIM];
            xellm_tq4_unpack_head(v_ptr, vf, j->fwd->layer, kvh, D);
            for (int d = 0; d < D; d++) op[d] = op[d] * alpha + w * vf[d];
        } else if (j->kv_elem_bytes == 2) {
            const uint16_t *v_ptr = (const uint16_t *)j->v_cache + (size_t)kp * kvd + (size_t)kvh * D;
            int d = 0;
#if defined(__F16C__) && defined(__AVX2__)
            __m256 valpha = _mm256_set1_ps(alpha), vw = _mm256_set1_ps(w);
            for (; d + 8 <= D; d += 8) {
                __m256 vv = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(v_ptr + d)));
                __m256 vo = _mm256_mul_ps(_mm256_loadu_ps(op + d), valpha);
                _mm256_storeu_ps(op + d, _mm256_fmadd_ps(vw, vv, vo));
            }
#endif
            for (; d < D; d++) op[d] = op[d] * alpha + w * lf_f16_to_f32(v_ptr[d]);
        } else {
            const float *v_ptr = (const float *)j->v_cache + (size_t)kp * kvd + (size_t)kvh * D;
            int d = 0;
#if defined(__AVX2__)
            __m256 valpha = _mm256_set1_ps(alpha), vw = _mm256_set1_ps(w);
            for (; d + 8 <= D; d += 8) {
                __m256 vo = _mm256_mul_ps(_mm256_loadu_ps(op + d), valpha);
                _mm256_storeu_ps(op + d, _mm256_fmadd_ps(vw, _mm256_loadu_ps(v_ptr + d), vo));
            }
#endif
            for (; d < D; d++) op[d] = op[d] * alpha + w * v_ptr[d];
        }
        m_val = m_new;
    }
    const float inv_l = l_val > 0.0f ? 1.0f / l_val : 0.0f;
    for (int d = 0; d < D; d++) op[d] = (op[d] * inv_l) * q4_sigmoid(gp[d]);
}

static void qsa_select_job(void *ctx, int tid, int nth) {
    (void)tid; (void)nth;
    const qsa_sparse_job *j = ctx;
    const int n = j->fwd->n_tok;
    int lo, hi;
    while (pool_next(j->fwd->engine->pool, n, 1, &lo, &hi)) {
        for (int t = lo; t < hi; t++) {
            qsa_select_tok(j, t,
                           j->sel_all + (size_t)t * j->max_sel_per_tok,
                           &j->n_sel_arr[t],
                           j->scores_all + (size_t)t * j->max_full_p,
                           j->pids_all + (size_t)t * j->max_full_p);
        }
    }
}

static void qsa_mha_job(void *ctx, int tid, int nth) {
    (void)tid; (void)nth;
    const qsa_sparse_job *j = ctx;
    const int n = j->fwd->n_tok, H = j->fwd->cfg->n_head;
    const int total = n * H;
    int lo, hi;
    while (pool_next(j->fwd->engine->pool, total, 1, &lo, &hi)) {
        for (int idx = lo; idx < hi; idx++) {
            int t = idx / H;
            int h = idx - t * H;
            qsa_mha_one(j, t, h,
                        j->sel_all + (size_t)t * j->max_sel_per_tok,
                        j->n_sel_arr[t]);
        }
    }
}

void ops_q4_qsa_attention(xellm_fwd_ctx *f, const float *cur, const float *q, const float *gate,
                          float *out, float *ws) {
    const xellm_config *c = f->cfg;
    const xellm_layer *L = f->layer_w;
    const int n = f->n_tok, E = c->n_embd, H = c->n_head;
    const int D = xellm_layer_head_dim(c, f->layer);
    const int a = f->kc_override ? -1 : f->session->attn_idx[f->layer];
    const int KP = c->indexer_kpool, ID = c->indexer_head_dim, IH = c->indexer_n_head;
    const int r_dim = c->rope_dim > 0 ? c->rope_dim : D;
    const double *ifreq = f->ifreq_override ? f->ifreq_override : f->engine->inv_freq;

    float *k_raw_cache  = f->idx_k_raw_override  ? f->idx_k_raw_override  : (a >= 0 && f->session->idx_k_raw  ? f->session->idx_k_raw[a]  : NULL);
    float *k_pool_cache = f->idx_k_pool_override ? f->idx_k_pool_override : (a >= 0 && f->session->idx_k_pool ? f->session->idx_k_pool[a] : NULL);
    if (KP > 0 && L->index_q_proj.w && L->index_k_proj.w && k_raw_cache && k_pool_cache) {
        xellm_arena wa = xellm_arena_init(ws, SIZE_MAX);
        float *idx_q = XELLM_ARENA_ALLOC(&wa, (size_t)n * IH * ID, float);
        float *idx_k = XELLM_ARENA_ALLOC(&wa, (size_t)n * ID, float);
        ops_quant(f, cur, E, E);
        mm_task t1[] = { { &L->index_q_proj, idx_q, IH * ID }, { &L->index_k_proj, idx_k, ID } };
        ops_mm(f, t1, 2);
        ops_q4_qsa_update_kpool(f, a, idx_k);

        int need_sparse = (f->pos0 + n) > c->indexer_top_k;
        if (!need_sparse) {
            ops_attention_ex(f, q, gate, 2 * H * D, out);
            return;
        }

        const float scale = c->attn_scale > 0.0f ? c->attn_scale : 1.0f / sqrtf((float)D);
        const float idx_scale = 1.0f / sqrtf((float)ID);
        const int n_top_pool = c->indexer_top_k / KP;
        const void *kc = f->kc_override ? f->kc_override : f->session->k_cache[a];
        const void *vc = f->vc_override ? f->vc_override : f->session->v_cache[a];
        const xellm_kv_fmt kv_fmt = f->kv_override_fmt_set ? f->kv_override_fmt : f->session->kv_fmt;
        const int eb = (kv_fmt == XELLM_KV_FMT_F32) ? 4 : (kv_fmt == XELLM_KV_FMT_F16 ? 2 : 1);

        if (n == 1) {
            int max_sel = c->indexer_top_k + KP;
            int max_full_p = (f->pos0 + 1) / KP;
            int *sel_pos  = XELLM_ARENA_ALLOC(&wa, max_sel, int);
            float *scores = XELLM_ARENA_ALLOC(&wa, max_full_p, float);
            int *pool_ids = XELLM_ARENA_ALLOC(&wa, max_full_p, int);
            int n_sel = 0;
            qsa_sparse_job j = {
                f, q, gate, out, idx_q, k_pool_cache, kc, vc, ifreq,
                sel_pos, &n_sel, scores, pool_ids, (size_t)max_sel, max_full_p,
                n_top_pool, r_dim, eb, scale, idx_scale
            };
            qsa_select_tok(&j, 0, sel_pos, &n_sel, scores, pool_ids);
            if (pool_size(f->engine->pool) > 1 && H >= 4) {
                pool_run(f->engine->pool, qsa_mha_job, &j);
            } else {
                for (int h = 0; h < H; h++) qsa_mha_one(&j, 0, h, sel_pos, n_sel);
            }
            return;
        }

        const size_t max_sel_per_tok = (size_t)(c->indexer_top_k + KP);
        const int max_full_p = (f->pos0 + n) / KP + 1;
        uint8_t *scratch = NULL;
        int *sel_all = NULL, *n_sel_arr = NULL, *pids_all = NULL;
        float *scores_all = NULL;
        for (int pass = 0; pass < 2; pass++) {
            xellm_arena sa = xellm_arena_init(scratch, scratch ? SIZE_MAX : 0);
            sel_all    = XELLM_ARENA_ALLOC(&sa, (size_t)n * max_sel_per_tok, int);
            n_sel_arr  = XELLM_ARENA_ALLOC(&sa, n, int);
            scores_all = XELLM_ARENA_ALLOC(&sa, (size_t)n * (size_t)max_full_p, float);
            pids_all   = XELLM_ARENA_ALLOC(&sa, (size_t)n * (size_t)max_full_p, int);
            if (pass == 0 && !(scratch = malloc(xellm_arena_size(&sa)))) return;
        }

        qsa_sparse_job j = {
            f, q, gate, out, idx_q, k_pool_cache, kc, vc, ifreq,
            sel_all, n_sel_arr, scores_all, pids_all, max_sel_per_tok, max_full_p,
            n_top_pool, r_dim, eb, scale, idx_scale
        };
        if (pool_size(f->engine->pool) > 1) {
            pool_run(f->engine->pool, qsa_select_job, &j);
            pool_run(f->engine->pool, qsa_mha_job, &j);
        } else {
            for (int t = 0; t < n; t++) {
                qsa_select_tok(&j, t, sel_all + (size_t)t * max_sel_per_tok, &n_sel_arr[t],
                               scores_all + (size_t)t * max_full_p, pids_all + (size_t)t * max_full_p);
                for (int h = 0; h < H; h++)
                    qsa_mha_one(&j, t, h, sel_all + (size_t)t * max_sel_per_tok, n_sel_arr[t]);
            }
        }
        free(scratch);
        return;
    }
    ops_attention_ex(f, q, gate, 2 * H * D, out);
}
