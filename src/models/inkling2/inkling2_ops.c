#include "inkling2/inkling2.h"
#include "ops_simd.h"
#include "kv_tq4.h"
#include "ops_mm_dispatch.h"
#include "arena.h"
#include <stdlib.h>
#include <string.h>

/* ---------- Inkling2 / Inkling2-Loop operators ---------- */

#define INK_MAX_STATES 64

typedef struct {
    xellm_fwd_ctx *fwd;
    const float *const *blocks;
    int n_blocks;
    const float *cur;
    const float *query;
    int n_q;
    float *out;
} inkling_mix_job;

static void ink_mix_job(void *c, int tid, int nth) {
    (void)tid; (void)nth;
    inkling_mix_job *j = c;
    xellm_fwd_ctx *f = j->fwd;
    const int E = f->cfg->n_embd, n = f->n_tok, S = j->n_blocks + 1;
    const float qscale = 1.0f / sqrtf((float)E);
    int lo, hi;
    while (pool_next(f->engine->pool, n, 1, &lo, &hi)) {
        for (int t = lo; t < hi; t++) {
            float norm_s[8192];
            float *heap_s = NULL;
            float *ns_base = (S * E <= 8192) ? norm_s : (heap_s = malloc((size_t)S * E * sizeof(float)));
            float *ns_ptr[INK_MAX_STATES];
            for (int s = 0; s < S; s++) ns_ptr[s] = ns_base + (size_t)s * E;
            for (int b = 0; b < j->n_blocks; b++)
                rmsnorm(j->blocks[b] + (size_t)t * E, NULL, ns_ptr[b], E, 1e-6f);
            rmsnorm(j->cur + (size_t)t * E, NULL, ns_ptr[j->n_blocks], E, 1e-6f);

            for (int q_idx = 0; q_idx < j->n_q; q_idx++) {
                const float *qv = j->query + (size_t)q_idx * E;
                float sc[INK_MAX_STATES];
                float mx = -INFINITY;
                for (int s = 0; s < S; s++) {
                    sc[s] = dot_f32(ns_ptr[s], qv, E) * qscale;
                    if (sc[s] > mx) mx = sc[s];
                }
                float sum = 0.0f;
                for (int s = 0; s < S; s++) {
                    sc[s] = expf(sc[s] - mx);
                    sum += sc[s];
                }
                const float inv_sum = 1.0f / sum;
                float *dst = j->out + ((size_t)q_idx * n + t) * E;
                memset(dst, 0, (size_t)E * sizeof(float));
                for (int s = 0; s < S; s++) {
                    const float w = sc[s] * inv_sum;
                    const float *src = ns_ptr[s];
                    int i = 0;
                #if defined(__AVX2__)
                    __m256 vw = _mm256_set1_ps(w);
                    for (; i + 8 <= E; i += 8) {
                        __m256 d = _mm256_loadu_ps(dst + i);
                        d = _mm256_fmadd_ps(vw, _mm256_loadu_ps(src + i), d);
                        _mm256_storeu_ps(dst + i, d);
                    }
                #endif
                    for (; i < E; i++) dst[i] = fmaf(w, src[i], dst[i]);
                }
            }
            free(heap_s);
        }
    }
}

void ops_ink_mix(xellm_fwd_ctx *f, const float *const *blocks, int n_blocks, const float *cur,
                 const float *query, int n_q, float *out) {
    if (n_blocks + 1 > INK_MAX_STATES) return;
    inkling_mix_job j = { f, blocks, n_blocks, cur, query, n_q, out };
    if (f->n_tok == 1 || pool_size(f->engine->pool) == 1) {
        const int E = f->cfg->n_embd, n = f->n_tok, S = n_blocks + 1;
        const float qscale = 1.0f / sqrtf((float)E);
        float norm_s[8192];
        float *heap_s = NULL;
        float *ns_base = (S * E <= 8192) ? norm_s : (heap_s = malloc((size_t)S * E * sizeof(float)));
        float *ns_ptr[INK_MAX_STATES];
        for (int s = 0; s < S; s++) ns_ptr[s] = ns_base + (size_t)s * E;
        for (int t = 0; t < n; t++) {
            for (int b = 0; b < n_blocks; b++)
                rmsnorm(blocks[b] + (size_t)t * E, NULL, ns_ptr[b], E, 1e-6f);
            rmsnorm(cur + (size_t)t * E, NULL, ns_ptr[n_blocks], E, 1e-6f);
            for (int q_idx = 0; q_idx < n_q; q_idx++) {
                const float *qv = query + (size_t)q_idx * E;
                float sc[INK_MAX_STATES], mx = -INFINITY;
                for (int s = 0; s < S; s++) {
                    sc[s] = dot_f32(ns_ptr[s], qv, E) * qscale;
                    if (sc[s] > mx) mx = sc[s];
                }
                float sum = 0.0f;
                for (int s = 0; s < S; s++) { sc[s] = expf(sc[s] - mx); sum += sc[s]; }
                const float inv_sum = 1.0f / sum;
                float *dst = out + ((size_t)q_idx * n + t) * E;
                memset(dst, 0, (size_t)E * sizeof(float));
                for (int s = 0; s < S; s++) {
                    const float w = sc[s] * inv_sum;
                    const float *src = ns_ptr[s];
                    int i = 0;
                #if defined(__AVX2__)
                    __m256 vw = _mm256_set1_ps(w);
                    for (; i + 8 <= E; i += 8) {
                        __m256 d = _mm256_loadu_ps(dst + i);
                        d = _mm256_fmadd_ps(vw, _mm256_loadu_ps(src + i), d);
                        _mm256_storeu_ps(dst + i, d);
                    }
                #endif
                    for (; i < E; i++) dst[i] = fmaf(w, src[i], dst[i]);
                }
            }
        }
        free(heap_s);
        return;
    }
    pool_run(f->engine->pool, ink_mix_job, &j);
}

typedef struct {
    xellm_fwd_ctx *fwd;
    const float *cur;
    const float *msg;
    int ctrl;
    float *out;
    float *gate_tmp;
    float *gf_tmp;
} inkling_ctrl_job;

static void ink_ctrl_down_job(void *c, int tid, int nth) {
    (void)tid; (void)nth;
    inkling_ctrl_job *j = c;
    xellm_fwd_ctx *f = j->fwd;
    const int E = f->cfg->n_embd, rank = f->cfg->loop_gate_rank, n = f->n_tok;
    const float *w_down = f->layer_w->loop_ctrl_down[j->ctrl];
    int lo, hi;
    while (pool_next(f->engine->pool, n * rank, 8, &lo, &hi)) {
        for (int idx = lo; idx < hi; idx++) {
            int t = idx / rank, r = idx % rank;
            const float *in = j->gf_tmp + (size_t)t * 2 * E;
            j->gate_tmp[(size_t)t * rank + r] = dot_f32(in, w_down + (size_t)r * 2 * E, 2 * E);
        }
    }
}

static void ink_ctrl_apply_job(void *c, int tid, int nth) {
    (void)tid; (void)nth;
    inkling_ctrl_job *j = c;
    xellm_fwd_ctx *f = j->fwd;
    const int E = f->cfg->n_embd, rank = f->cfg->loop_gate_rank, n = f->n_tok;
    const float *w_gain = f->layer_w->loop_ctrl_gain[j->ctrl];
    const float *w_fgt  = f->layer_w->loop_ctrl_forget[j->ctrl];
    int lo, hi;
    while (pool_next(f->engine->pool, n * E, 64, &lo, &hi)) {
        for (int idx = lo; idx < hi; idx++) {
            int t = idx / E, i = idx % E;
            const float *g = j->gate_tmp + (size_t)t * rank;
            float gain = tanhf(dot_f32(g, w_gain + (size_t)i * rank, rank));
            float fgt  = tanhf(dot_f32(g, w_fgt  + (size_t)i * rank, rank));
            float cv = j->cur[idx], mv = j->msg[idx];
            j->out[idx] = cv - fgt * cv + gain * mv;
        }
    }
}

void ops_ink_control(xellm_fwd_ctx *f, const float *cur, const float *msg, int ctrl, float *out,
                     float *gate_tmp, float *gf_tmp) {
    const int E = f->cfg->n_embd, n = f->n_tok;
    for (int t = 0; t < n; t++) {
        rmsnorm(cur + (size_t)t * E, NULL, gf_tmp + (size_t)t * 2 * E, E, 1e-6f);
        rmsnorm(msg + (size_t)t * E, NULL, gf_tmp + (size_t)t * 2 * E + E, E, 1e-6f);
    }
    inkling_ctrl_job j = { f, cur, msg, ctrl, out, gate_tmp, gf_tmp };
    pool_run(f->engine->pool, ink_ctrl_down_job, &j);
    pool_run(f->engine->pool, ink_ctrl_apply_job, &j);
}

typedef struct {
    xellm_fwd_ctx *fwd;
    float *cur;
    int channels;
    const float *weight;
    const float *dynamic;
    int n_heads;
    float *state;
    int sconv_stride;
    int ch_off;
} inkling_conv_job;

static void ink_conv_range(xellm_fwd_ctx *f, float *cur, int C, const float *weight, const float *dynamic,
                           int n_heads, float *state, int sconv_stride, int ch_off, int lo, int hi) {
    const int K = f->cfg->conv_k, n = f->n_tok;
    const int hd = n_heads > 0 ? C / n_heads : C;
    const float scale = 1.0f / sqrtf((float)((dynamic ? 2 : 1) * K + 1));
    const size_t conv_floats = f->conv_bytes / sizeof(float);
    const size_t layer_off = (size_t)f->layer * (size_t)(K - 1) * (size_t)sconv_stride + (size_t)ch_off;
    float *st_ch = state + ch_off;
    for (int ch = lo; ch < hi; ch++) {
        float hist[64];
        const float *w = weight + (size_t)ch * K;
        for (int k = 0; k < K - 1; k++) hist[k] = st_ch[(size_t)k * sconv_stride + ch];
        const int h = dynamic ? (ch / hd) : 0;
        for (int t = 0; t < n; t++) {
            float x_cur = cur[(size_t)t * C + ch];
            float acc = x_cur;
            for (int k = 0; k < K - 1; k++) acc = fmaf(w[k], hist[k], acc);
            acc = fmaf(w[K - 1], x_cur, acc);
            if (dynamic) {
                const float *tap = dynamic + ((size_t)t * n_heads + h) * K;
                acc = fmaf(tap[0], x_cur, acc);
                for (int lag = 1; lag < K; lag++)
                    acc = fmaf(tap[lag], hist[K - 1 - lag], acc);
            }
            cur[(size_t)t * C + ch] = acc * scale;
            for (int k = 0; k < K - 2; k++) hist[k] = hist[k + 1];
            hist[K - 2] = x_cur;
            if (f->conv_snaps) {
                float *st_t = f->conv_snaps + (size_t)t * conv_floats + layer_off;
                for (int k = 0; k < K - 1; k++) st_t[(size_t)k * sconv_stride + ch] = hist[k];
            }
        }
        for (int k = 0; k < K - 1; k++) st_ch[(size_t)k * sconv_stride + ch] = hist[k];
    }
}

static void ink_conv_job(void *c, int tid, int nth) {
    (void)tid; (void)nth;
    inkling_conv_job *j = c;
    int lo, hi;
    while (pool_next(j->fwd->engine->pool, j->channels, 64, &lo, &hi))
        ink_conv_range(j->fwd, j->cur, j->channels, j->weight, j->dynamic, j->n_heads,
                       j->state, j->sconv_stride, j->ch_off, lo, hi);
}

void ops_ink_convolve(xellm_fwd_ctx *f, float *cur, int C, const float *weight, const float *dynamic,
                      int n_heads, float *state, int sconv_stride, int ch_off) {
    if (f->n_tok <= 2 || pool_size(f->engine->pool) == 1) {
        ink_conv_range(f, cur, C, weight, dynamic, n_heads, state, sconv_stride, ch_off, 0, C);
        return;
    }
    inkling_conv_job j = { f, cur, C, weight, dynamic, n_heads, state, sconv_stride, ch_off };
    pool_run(f->engine->pool, ink_conv_job, &j);
}

void ops_ink_clip_tau(xellm_fwd_ctx *f, float *cur, int dim, int n_heads, const float *scale,
                      float threshold, int apply_tau) {
    const int n = f->n_tok;
    const float alpha = f->cfg->log_scale_alpha;
    const float inv_floor = 1.0f / (float)f->cfg->log_scale_floor;
    for (int t = 0; t < n; t++) {
        float tau = 1.0f;
        if (apply_tau) {
            float ratio = (float)(f->pos0 + t + 1) * inv_floor;
            if (ratio < 1.0f) ratio = 1.0f;
            tau = 1.0f + alpha * logf(ratio);
        }
        for (int h = 0; h < n_heads; h++) {
            float *v = cur + ((size_t)t * n_heads + h) * dim;
            if (scale) {
                const float *sc = scale + (size_t)h * dim;
                for (int i = 0; i < dim; i++) v[i] *= sc[i];
            }
            float norm = sqrtf(sumsq(v, dim)) + 1e-6f;
            float factor = threshold / norm;
            if (factor > 1.0f) factor = 1.0f;
            else if (factor < 0.0f) factor = 0.0f;
            factor *= tau;
            for (int i = 0; i < dim; i++) v[i] *= factor;
        }
    }
}

void ops_ink_kv_store(xellm_fwd_ctx *f, const float *k, float *v) {
    const int KV = xellm_layer_kv_head(f->cfg, f->layer);
    const int D  = xellm_layer_head_dim(f->cfg, f->layer);
    const int kvd = KV * D;
    const int a = f->session->attn_idx[f->layer];
    const int win = f->session->win_a[a], cap_a = f->session->cap_a[a], kv_eb = f->session->kv_eb;
    for (int t = 0; t < f->n_tok; t++) {
        float *vt = v + (size_t)t * kvd;
        for (int h = 0; h < KV; h++)
            rmsnorm(vt + (size_t)h * D, NULL, vt + (size_t)h * D, D, f->cfg->eps);
        if (f->kv_readonly) continue;
        int pos = f->pos0 + t;
        int slot = win ? (pos % cap_a) : pos;
        const float *kt = k + (size_t)t * kvd;
        if (kv_eb == 1) {
            const size_t hb = XELLM_TQ4_HEAD_BYTES(D);
            uint8_t *kd = (uint8_t *)f->session->k_cache[a] + (size_t)slot * KV * hb;
            uint8_t *vd = (uint8_t *)f->session->v_cache[a] + (size_t)slot * KV * hb;
            for (int h = 0; h < KV; h++) {
                xellm_tq4_pack_head(kt + (size_t)h * D, kd + (size_t)h * hb, f->layer, h, D);
                xellm_tq4_pack_head(vt + (size_t)h * D, vd + (size_t)h * hb, f->layer, h, D);
            }
        } else if (kv_eb == 2) {
            uint16_t *kd = (uint16_t *)f->session->k_cache[a] + (size_t)slot * kvd;
            uint16_t *vd = (uint16_t *)f->session->v_cache[a] + (size_t)slot * kvd;
            for (int i = 0; i < kvd; i++) {
                kd[i] = lf_f32_to_f16(kt[i]);
                vd[i] = lf_f32_to_f16(vt[i]);
            }
        } else {
            memcpy((float *)f->session->k_cache[a] + (size_t)slot * kvd, kt, (size_t)kvd * sizeof(float));
            memcpy((float *)f->session->v_cache[a] + (size_t)slot * kvd, vt, (size_t)kvd * sizeof(float));
        }
    }
}

typedef struct {
    xellm_fwd_ctx *fwd;
    const float *query, *rel, *sinks, *gate;
    float *out, *table_tmp;
    int n_extent;
} inkling_attn_job;

static void ink_attn_table_job(void *c, int tid, int nth) {
    (void)tid; (void)nth;
    inkling_attn_job *j = c;
    xellm_fwd_ctx *f = j->fwd;
    const int H = f->cfg->n_head, n_rel = f->cfg->n_rel, n = f->n_tok, n_ext = j->n_extent;
    const float *rb = f->layer_w->rel_bias;
    int lo, hi;
    while (pool_next(f->engine->pool, n * H, 1, &lo, &hi)) {
        for (int idx = lo; idx < hi; idx++) {
            int t = idx / H, h = idx % H;
            int qpos = f->pos0 + t;
            int dmax = qpos + 1 < n_ext ? qpos + 1 : n_ext;
            const float *rh = j->rel + ((size_t)t * H + h) * n_rel;
            const float sink = j->sinks[idx];
            float *tbl = j->table_tmp + (size_t)idx * n_ext;
            for (int d = 0; d < dmax; d++)
                tbl[d] = dot_f32(rb + (size_t)d * n_rel, rh, n_rel) - sink;
        }
    }
}

static void ink_attn_head_job(void *c, int tid, int nth) {
    (void)tid; (void)nth;
    inkling_attn_job *j = c;
    xellm_fwd_ctx *f = j->fwd;
    const int H = f->cfg->n_head, KV = xellm_layer_kv_head(f->cfg, f->layer);
    const int D = xellm_layer_head_dim(f->cfg, f->layer), grp = H / KV;
    const int n = f->n_tok, a = f->session->attn_idx[f->layer];
    const int win = f->session->win_a[a], cap_a = f->session->cap_a[a], kv_eb = f->session->kv_eb;
    const int n_ext = j->n_extent;
    const float qscale = 1.0f / sqrtf((float)D);
    const void *kc = f->session->k_cache[a], *vc = f->session->v_cache[a];
    int lo, hi;
    while (pool_next(f->engine->pool, n * H, 1, &lo, &hi)) {
        float kf[XELLM_MAX_HEAD_DIM], vf[XELLM_MAX_HEAD_DIM];
        float acc[XELLM_MAX_HEAD_DIM];
        for (int idx = lo; idx < hi; idx++) {
            int t = idx / H, h = idx % H, kvh = h / grp;
            int qpos = f->pos0 + t;
            int kv_end = f->kv_limit > 0 ? f->kv_limit : (qpos + 1);
            int start = (win && kv_end > win) ? kv_end - win : 0;
            const float *qh = j->query + ((size_t)t * H + h) * D;
            const float *tbl = j->table_tmp + (size_t)idx * n_ext;
            const float neg_sink = -j->sinks[idx];
            float m = 0.0f, l = 1.0f;
            memset(acc, 0, (size_t)D * sizeof(float));
            for (int p = start; p < kv_end; p++) {
                int slot = win ? (p % cap_a) : p;
                const float *kp, *vp;
                if (kv_eb == 1) {
                    const size_t hb = XELLM_TQ4_HEAD_BYTES(D);
                    const uint8_t *k_tq = (const uint8_t *)kc + ((size_t)slot * KV + kvh) * hb;
                    const uint8_t *v_tq = (const uint8_t *)vc + ((size_t)slot * KV + kvh) * hb;
                    xellm_tq4_unpack_head(k_tq, kf, f->layer, kvh, D);
                    xellm_tq4_unpack_head(v_tq, vf, f->layer, kvh, D);
                    kp = kf; vp = vf;
                } else if (kv_eb == 2) {
                    const uint16_t *k16 = (const uint16_t *)kc + ((size_t)slot * KV + kvh) * D;
                    const uint16_t *v16 = (const uint16_t *)vc + ((size_t)slot * KV + kvh) * D;
                #if defined(__AVX2__) && defined(__F16C__)
                    for (int d = 0; d < D; d += 8) {
                        _mm256_storeu_ps(kf + d, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(k16 + d))));
                        _mm256_storeu_ps(vf + d, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(v16 + d))));
                    }
                #else
                    for (int d = 0; d < D; d++) { kf[d] = lf_f16_to_f32(k16[d]); vf[d] = lf_f16_to_f32(v16[d]); }
                #endif
                    kp = kf; vp = vf;
                } else {
                    kp = (const float *)kc + ((size_t)slot * KV + kvh) * D;
                    vp = (const float *)vc + ((size_t)slot * KV + kvh) * D;
                }
                int dist = qpos - p;
                float bias = (dist >= 0 && dist < n_ext) ? tbl[dist] : neg_sink;
                float sc = dot_f32(qh, kp, D) * qscale + bias;
                if (sc > m) {
                    float alpha = expf(m - sc);
                    m = sc;
                    l = l * alpha + 1.0f;
                    int d = 0;
                #if defined(__AVX2__)
                    __m256 va = _mm256_set1_ps(alpha);
                    for (; d + 8 <= D; d += 8) {
                        __m256 a0 = _mm256_loadu_ps(acc + d);
                        _mm256_storeu_ps(acc + d, _mm256_fmadd_ps(a0, va, _mm256_loadu_ps(vp + d)));
                    }
                #endif
                    for (; d < D; d++) acc[d] = fmaf(acc[d], alpha, vp[d]);
                } else {
                    float w = expf(sc - m);
                    l += w;
                    int d = 0;
                #if defined(__AVX2__)
                    __m256 vw = _mm256_set1_ps(w);
                    for (; d + 8 <= D; d += 8) {
                        __m256 a0 = _mm256_loadu_ps(acc + d);
                        _mm256_storeu_ps(acc + d, _mm256_fmadd_ps(vw, _mm256_loadu_ps(vp + d), a0));
                    }
                #endif
                    for (; d < D; d++) acc[d] = fmaf(w, vp[d], acc[d]);
                }
            }
            const float inv_l = 1.0f / l;
            const float *gh = j->gate + ((size_t)t * H + h) * D;
            float *oh = j->out + ((size_t)t * H + h) * D;
            for (int d = 0; d < D; d++) {
                float sig = 1.0f / (1.0f + expf(-gh[d]));
                oh[d] = (acc[d] * inv_l) * sig;
            }
        }
    }
}

void ops_ink_attn(xellm_fwd_ctx *f, const float *q, const float *r, const float *sinks, const float *gate,
                  float *out, float *table_tmp) {
    const int win = f->cfg->window[f->layer];
    const int n_ext = win > 0 ? win : f->cfg->n_rel_extent;
    inkling_attn_job j = { f, q, r, sinks, gate, out, table_tmp, n_ext };
    pool_run(f->engine->pool, ink_attn_table_job, &j);
    pool_run(f->engine->pool, ink_attn_head_job, &j);
}

static inline float situ_act(float g, float u, float beta, float lb) {
    float act = beta * tanhf(g / beta) * (1.0f / (1.0f + expf(-g)));
    if (lb > 0.0f) u = lb * tanhf(u / lb);
    return act * u;
}

typedef struct {
    xellm_fwd_ctx *fwd;
    const float *x_norm;
    float *out;
    float *logits_tmp;
    int32_t *ids_tmp;
    float *weights_tmp;
    float *h_tmp;
    block_q8 *hq_tmp;
    /* prefill grouping */
    int *exp_off, *exp_cnt, *pair_list, *active_exps, n_active;
} inkling_moe_job;

static void ink_moe_tg_gu_job(void *c, int tid, int nth) {
    (void)tid; (void)nth;
    inkling_moe_job *j = c;
    xellm_fwd_ctx *f = j->fwd;
    const int E = f->cfg->n_embd, FF = f->cfg->n_ff_exp, K = f->cfg->n_expert_used;
    const int nb_e = E / QK, nb_ff = FF / QK;
    const qexps *gu = &f->layer_w->ffn_gate_up_exps;
    const size_t rb = gguf_row_bytes(gu->type, E);
    const float beta = f->cfg->situ_beta, lb = f->cfg->situ_linear_beta;
    const block_q8 *aq = f->engine->act_q8;
    const int use_rp = !f->engine->fp16 && gu->rp_qs && gu->rp_d && gu->type != GT_IQ4_NL;
    size_t qs_step = 0, d_step = 0;
    if (use_rp) mm_repack_steps(gu->type, nb_e, &qs_step, &d_step);
    int lo, hi;
    while (pool_next(f->engine->pool, K * nb_ff, 1, &lo, &hi)) {
        for (int idx = lo; idx < hi; idx++) {
            int k = idx / nb_ff, blk = idx % nb_ff;
            int exp_id = j->ids_tmp[k];
            const float g_scale = gu->scale ? gu->scale[exp_id] : 1.0f;
            int r0 = blk * QK;
            float act[QK];
            if (f->engine->fp16) {
                const uint8_t *ew = (const uint8_t *)gu->w + (size_t)exp_id * gu->expert_bytes;
                float tmp_g[4096], tmp_u[4096];
                for (int r = 0; r < QK; r++) {
                    quant_dequant_row(gu->type, ew + (size_t)(r0 + r) * rb, tmp_g, E);
                    quant_dequant_row(gu->type, ew + (size_t)(FF + r0 + r) * rb, tmp_u, E);
                    float g = dot_f32(tmp_g, j->x_norm, E) * g_scale;
                    float u = dot_f32(tmp_u, j->x_norm, E) * g_scale;
                    act[r] = situ_act(g, u, beta, lb);
                }
                memcpy(j->h_tmp + (size_t)k * FF + r0, act, QK * sizeof(float));
            } else if (use_rp) {
                const uint8_t *ew_qs = gu->rp_qs + (size_t)exp_id * gu->rp_qs_stride;
                const uint16_t *ew_d = gu->rp_d  + (size_t)exp_id * gu->rp_d_stride;
                for (int r = 0; r < QK; r += 16) {
                    int gg = (r0 + r) >> 3, ug = (FF + r0 + r) >> 3;
                    float g[16], u[16];
                    mm_dot16(f->engine, gu->type, nb_e,
                             ew_qs + (size_t)gg * qs_step, ew_d + (size_t)gg * d_step,
                             ew_qs + (size_t)(gg + 1) * qs_step, ew_d + (size_t)(gg + 1) * d_step,
                             aq, g);
                    mm_dot16(f->engine, gu->type, nb_e,
                             ew_qs + (size_t)ug * qs_step, ew_d + (size_t)ug * d_step,
                             ew_qs + (size_t)(ug + 1) * qs_step, ew_d + (size_t)(ug + 1) * d_step,
                             aq, u);
                    for (int i = 0; i < 16; i++)
                        act[r + i] = situ_act(g[i] * g_scale, u[i] * g_scale, beta, lb);
                }
                quantize_q8(act, j->hq_tmp + (size_t)k * nb_ff + blk, QK);
            } else {
                const uint8_t *ew = (const uint8_t *)gu->w + (size_t)exp_id * gu->expert_bytes;
                for (int r = 0; r < QK; r += 4) {
                    float g[4], u[4];
                    moe_dot4_q8(gu->type, nb_e, ew + (size_t)(r0 + r) * rb, aq, g);
                    moe_dot4_q8(gu->type, nb_e, ew + (size_t)(FF + r0 + r) * rb, aq, u);
                    for (int i = 0; i < 4; i++)
                        act[r + i] = situ_act(g[i] * g_scale, u[i] * g_scale, beta, lb);
                }
                quantize_q8(act, j->hq_tmp + (size_t)k * nb_ff + blk, QK);
            }
        }
    }
}

static void ink_moe_tg_down_job(void *c, int tid, int nth) {
    (void)tid; (void)nth;
    inkling_moe_job *j = c;
    xellm_fwd_ctx *f = j->fwd;
    const int E = f->cfg->n_embd, FF = f->cfg->n_ff_exp, K = f->cfg->n_expert_used;
    const int nb_ff = FF / QK;
    const qexps *dn = &f->layer_w->ffn_down_exps;
    const size_t rb = gguf_row_bytes(dn->type, FF);
    const int use_rp = !f->engine->fp16 && dn->rp_qs && dn->rp_d && dn->type != GT_IQ4_NL;
    size_t qs_step = 0, d_step = 0;
    if (use_rp) mm_repack_steps(dn->type, nb_ff, &qs_step, &d_step);
    int lo, hi;
    while (pool_next(f->engine->pool, E, 16, &lo, &hi)) {
        if (use_rp) {
            for (int r = lo; r < hi;) {
                int avail = hi - r;
                if ((r & 7) == 0 && avail >= 16) {
                    float acc[16] = { 0 };
                    int g = r >> 3;
                    for (int k = 0; k < K; k++) {
                        int exp_id = j->ids_tmp[k];
                        float w = j->weights_tmp[k] * (dn->scale ? dn->scale[exp_id] : 1.0f);
                        const uint8_t *wqs = dn->rp_qs + (size_t)exp_id * dn->rp_qs_stride + (size_t)g * qs_step;
                        const uint16_t *wd = dn->rp_d  + (size_t)exp_id * dn->rp_d_stride  + (size_t)g * d_step;
                        float o[16];
                        mm_dot16(f->engine, dn->type, nb_ff, wqs, wd, wqs + qs_step, wd + d_step, j->hq_tmp + (size_t)k * nb_ff, o);
                        for (int i = 0; i < 16; i++) acc[i] = fmaf(w, o[i], acc[i]);
                    }
                    for (int i = 0; i < 16; i++) j->out[r + i] = acc[i];
                    r += 16;
                } else {
                    int take = (r & 7) == 0 && avail >= 8 ? 8 : (avail < 8 - (r & 7) ? avail : 8 - (r & 7));
                    float acc[8] = { 0 };
                    int g = r >> 3, off = r & 7;
                    for (int k = 0; k < K; k++) {
                        int exp_id = j->ids_tmp[k];
                        float w = j->weights_tmp[k] * (dn->scale ? dn->scale[exp_id] : 1.0f);
                        const uint8_t *wqs = dn->rp_qs + (size_t)exp_id * dn->rp_qs_stride + (size_t)g * qs_step;
                        const uint16_t *wd = dn->rp_d  + (size_t)exp_id * dn->rp_d_stride  + (size_t)g * d_step;
                        float o[8];
                        mm_dot8(f->engine, dn->type, nb_ff, wqs, wd, j->hq_tmp + (size_t)k * nb_ff, o);
                        for (int i = 0; i < take; i++) acc[i] = fmaf(w, o[off + i], acc[i]);
                    }
                    for (int i = 0; i < take; i++) j->out[r + i] = acc[i];
                    r += take;
                }
            }
            continue;
        }
        for (int r = lo; r + 4 <= hi; r += 4) {
            float acc[4] = { 0 };
            for (int k = 0; k < K; k++) {
                int exp_id = j->ids_tmp[k];
                float w = j->weights_tmp[k] * (dn->scale ? dn->scale[exp_id] : 1.0f);
                const uint8_t *ew = (const uint8_t *)dn->w + (size_t)exp_id * dn->expert_bytes + (size_t)r * rb;
                float o[4];
                if (f->engine->fp16) {
                    float tmp_d[4096];
                    for (int i = 0; i < 4; i++) {
                        quant_dequant_row(dn->type, ew + (size_t)i * rb, tmp_d, FF);
                        o[i] = dot_f32(tmp_d, j->h_tmp + (size_t)k * FF, FF);
                    }
                } else {
                    moe_dot4_q8(dn->type, nb_ff, ew, j->hq_tmp + (size_t)k * nb_ff, o);
                }
                for (int i = 0; i < 4; i++) acc[i] = fmaf(w, o[i], acc[i]);
            }
            for (int i = 0; i < 4; i++) j->out[r + i] = acc[i];
        }
        for (int r = (hi & ~3); r < hi; r++) {
            float acc = 0.0f;
            for (int k = 0; k < K; k++) {
                int exp_id = j->ids_tmp[k];
                float w = j->weights_tmp[k] * (dn->scale ? dn->scale[exp_id] : 1.0f);
                const uint8_t *ew = (const uint8_t *)dn->w + (size_t)exp_id * dn->expert_bytes + (size_t)r * rb;
                float o = 0.0f;
                if (f->engine->fp16) {
                    float tmp_d[4096];
                    quant_dequant_row(dn->type, ew, tmp_d, FF);
                    o = dot_f32(tmp_d, j->h_tmp + (size_t)k * FF, FF);
                } else {
                    o = moe_dot1_q8(dn->type, nb_ff, ew, j->hq_tmp + (size_t)k * nb_ff);
                }
                acc = fmaf(w, o, acc);
            }
            j->out[r] = acc;
        }
    }
}

static void ink_moe_pp_gu_job(void *c, int tid, int nth) {
    (void)tid; (void)nth;
    inkling_moe_job *j = c;
    xellm_fwd_ctx *f = j->fwd;
    const int E = f->cfg->n_embd, FF = f->cfg->n_ff_exp, K = f->cfg->n_expert_used;
    const int nb_e = E / QK, nb_ff = FF / QK;
    const qexps *gu = &f->layer_w->ffn_gate_up_exps;
    const size_t rb = gguf_row_bytes(gu->type, E);
    const float beta = f->cfg->situ_beta, lb = f->cfg->situ_linear_beta;
    const int use_rp = !f->engine->fp16 && gu->rp_qs && gu->rp_d && gu->type != GT_IQ4_NL;
    size_t qs_step = 0, d_step = 0;
    if (use_rp) mm_repack_steps(gu->type, nb_e, &qs_step, &d_step);
    int lo, hi;
    while (pool_next(f->engine->pool, j->n_active, 1, &lo, &hi)) {
        for (int ai = lo; ai < hi; ai++) {
            int exp_id = j->active_exps[ai];
            const float g_scale = gu->scale ? gu->scale[exp_id] : 1.0f;
            int off = j->exp_off[exp_id], cnt = j->exp_cnt[exp_id];
            const uint8_t *ew = (const uint8_t *)gu->w + (size_t)exp_id * gu->expert_bytes;
            const uint8_t *ew_qs = use_rp ? gu->rp_qs + (size_t)exp_id * gu->rp_qs_stride : NULL;
            const uint16_t *ew_d = use_rp ? gu->rp_d  + (size_t)exp_id * gu->rp_d_stride  : NULL;
            for (int p = 0; p < cnt; p += 6) {
                int ntok = cnt - p < 6 ? cnt - p : 6;
                block_q8 aq_pack[6 * (32768 / QK)];
                float g_buf[6 * 4096], u_buf[6 * 4096];
                if (!f->engine->fp16) {
                    for (int u = 0; u < ntok; u++) {
                        int t = j->pair_list[off + p + u] / K;
                        memcpy(aq_pack + (size_t)u * nb_e, f->engine->act_q8 + (size_t)t * f->qstride, (size_t)nb_e * sizeof(block_q8));
                    }
                    if (use_rp) {
                        for (int r = 0; r < FF; r += 16) {
                            int gg = r >> 3, ug = (FF + r) >> 3;
                            if (ntok >= 2) {
                                mm_gemm16(f->engine, gu->type, nb_e,
                                          ew_qs + (size_t)gg * qs_step, ew_d + (size_t)gg * d_step,
                                          ew_qs + (size_t)(gg + 1) * qs_step, ew_d + (size_t)(gg + 1) * d_step,
                                          aq_pack, nb_e, ntok, g_buf + r, FF);
                                mm_gemm16(f->engine, gu->type, nb_e,
                                          ew_qs + (size_t)ug * qs_step, ew_d + (size_t)ug * d_step,
                                          ew_qs + (size_t)(ug + 1) * qs_step, ew_d + (size_t)(ug + 1) * d_step,
                                          aq_pack, nb_e, ntok, u_buf + r, FF);
                            } else {
                                mm_dot16(f->engine, gu->type, nb_e,
                                         ew_qs + (size_t)gg * qs_step, ew_d + (size_t)gg * d_step,
                                         ew_qs + (size_t)(gg + 1) * qs_step, ew_d + (size_t)(gg + 1) * d_step,
                                         aq_pack, g_buf + r);
                                mm_dot16(f->engine, gu->type, nb_e,
                                         ew_qs + (size_t)ug * qs_step, ew_d + (size_t)ug * d_step,
                                         ew_qs + (size_t)(ug + 1) * qs_step, ew_d + (size_t)(ug + 1) * d_step,
                                         aq_pack, u_buf + r);
                            }
                        }
                    } else if (ntok >= 2 && moe_dot2xN_supported(gu->type)) {
                        for (int r = 0; r + 2 <= FF; r += 2) {
                            float og[6][2], ou[6][2];
                            moe_dot2xN_q8(f->engine, gu->type, nb_e, ew + (size_t)r * rb, aq_pack, nb_e, ntok, og);
                            moe_dot2xN_q8(f->engine, gu->type, nb_e, ew + (size_t)(FF + r) * rb, aq_pack, nb_e, ntok, ou);
                            for (int u = 0; u < ntok; u++) {
                                g_buf[(size_t)u * FF + r]     = og[u][0];
                                g_buf[(size_t)u * FF + r + 1] = og[u][1];
                                u_buf[(size_t)u * FF + r]     = ou[u][0];
                                u_buf[(size_t)u * FF + r + 1] = ou[u][1];
                            }
                        }
                    } else {
                        for (int u = 0; u < ntok; u++) {
                            const block_q8 *au = aq_pack + (size_t)u * nb_e;
                            for (int r = 0; r + 4 <= FF; r += 4) {
                                moe_dot4_q8(gu->type, nb_e, ew + (size_t)r * rb, au, &g_buf[(size_t)u * FF + r]);
                                moe_dot4_q8(gu->type, nb_e, ew + (size_t)(FF + r) * rb, au, &u_buf[(size_t)u * FF + r]);
                            }
                        }
                    }
                    for (int u = 0; u < ntok; u++) {
                        int pk = j->pair_list[off + p + u];
                        float act[4096];
                        for (int r = 0; r < FF; r++)
                            act[r] = situ_act(g_buf[(size_t)u * FF + r] * g_scale,
                                              u_buf[(size_t)u * FF + r] * g_scale, beta, lb);
                        quantize_q8(act, j->hq_tmp + (size_t)pk * nb_ff, FF);
                    }
                } else {
                    float tmp_g[4096], tmp_u[4096];
                    for (int u = 0; u < ntok; u++) {
                        int pk = j->pair_list[off + p + u];
                        int t = pk / K;
                        const float *xn = j->x_norm + (size_t)t * E;
                        float *hd = j->h_tmp + (size_t)pk * FF;
                        for (int r = 0; r < FF; r++) {
                            quant_dequant_row(gu->type, ew + (size_t)r * rb, tmp_g, E);
                            quant_dequant_row(gu->type, ew + (size_t)(FF + r) * rb, tmp_u, E);
                            hd[r] = situ_act(dot_f32(tmp_g, xn, E) * g_scale,
                                             dot_f32(tmp_u, xn, E) * g_scale, beta, lb);
                        }
                    }
                }
            }
        }
    }
}

static void ink_moe_pp_down_job(void *c, int tid, int nth) {
    (void)tid; (void)nth;
    inkling_moe_job *j = c;
    xellm_fwd_ctx *f = j->fwd;
    const int E = f->cfg->n_embd, FF = f->cfg->n_ff_exp, K = f->cfg->n_expert_used, n = f->n_tok;
    const int nb_ff = FF / QK;
    const qexps *dn = &f->layer_w->ffn_down_exps;
    const size_t rb = gguf_row_bytes(dn->type, FF);
    const int row_blocks = (E + 63) / 64;
    const int use_rp = !f->engine->fp16 && dn->rp_qs && dn->rp_d && dn->type != GT_IQ4_NL;
    size_t qs_step = 0, d_step = 0;
    if (use_rp) mm_repack_steps(dn->type, nb_ff, &qs_step, &d_step);
    int lo, hi;
    while (pool_next(f->engine->pool, n * row_blocks, 1, &lo, &hi)) {
        for (int idx = lo; idx < hi; idx++) {
            int t = idx / row_blocks, rb_i = idx % row_blocks;
            int r0 = rb_i * 64, r1 = r0 + 64 < E ? r0 + 64 : E;
            float *ot = j->out + (size_t)t * E;
            if (use_rp) {
                for (int r = r0; r < r1;) {
                    int avail = r1 - r;
                    if ((r & 7) == 0 && avail >= 16) {
                        float acc[16] = { 0 };
                        int g = r >> 3;
                        for (int k = 0; k < K; k++) {
                            int pk = t * K + k;
                            int exp_id = j->ids_tmp[pk];
                            float w = j->weights_tmp[pk] * (dn->scale ? dn->scale[exp_id] : 1.0f);
                            const uint8_t *wqs = dn->rp_qs + (size_t)exp_id * dn->rp_qs_stride + (size_t)g * qs_step;
                            const uint16_t *wd = dn->rp_d  + (size_t)exp_id * dn->rp_d_stride  + (size_t)g * d_step;
                            float o[16];
                            mm_dot16(f->engine, dn->type, nb_ff, wqs, wd, wqs + qs_step, wd + d_step, j->hq_tmp + (size_t)pk * nb_ff, o);
                            for (int i = 0; i < 16; i++) acc[i] = fmaf(w, o[i], acc[i]);
                        }
                        for (int i = 0; i < 16; i++) ot[r + i] = acc[i];
                        r += 16;
                    } else {
                        int take = (r & 7) == 0 && avail >= 8 ? 8 : (avail < 8 - (r & 7) ? avail : 8 - (r & 7));
                        float acc[8] = { 0 };
                        int g = r >> 3, off = r & 7;
                        for (int k = 0; k < K; k++) {
                            int pk = t * K + k;
                            int exp_id = j->ids_tmp[pk];
                            float w = j->weights_tmp[pk] * (dn->scale ? dn->scale[exp_id] : 1.0f);
                            const uint8_t *wqs = dn->rp_qs + (size_t)exp_id * dn->rp_qs_stride + (size_t)g * qs_step;
                            const uint16_t *wd = dn->rp_d  + (size_t)exp_id * dn->rp_d_stride  + (size_t)g * d_step;
                            float o[8];
                            mm_dot8(f->engine, dn->type, nb_ff, wqs, wd, j->hq_tmp + (size_t)pk * nb_ff, o);
                            for (int i = 0; i < take; i++) acc[i] = fmaf(w, o[off + i], acc[i]);
                        }
                        for (int i = 0; i < take; i++) ot[r + i] = acc[i];
                        r += take;
                    }
                }
                continue;
            }
            for (int r = r0; r + 4 <= r1; r += 4) {
                float acc[4] = { 0 };
                for (int k = 0; k < K; k++) {
                    int pk = t * K + k;
                    int exp_id = j->ids_tmp[pk];
                    float w = j->weights_tmp[pk] * (dn->scale ? dn->scale[exp_id] : 1.0f);
                    const uint8_t *ew = (const uint8_t *)dn->w + (size_t)exp_id * dn->expert_bytes + (size_t)r * rb;
                    float o[4];
                    if (f->engine->fp16) {
                        float tmp_d[4096];
                        for (int i = 0; i < 4; i++) {
                            quant_dequant_row(dn->type, ew + (size_t)i * rb, tmp_d, FF);
                            o[i] = dot_f32(tmp_d, j->h_tmp + (size_t)pk * FF, FF);
                        }
                    } else {
                        moe_dot4_q8(dn->type, nb_ff, ew, j->hq_tmp + (size_t)pk * nb_ff, o);
                    }
                    for (int i = 0; i < 4; i++) acc[i] = fmaf(w, o[i], acc[i]);
                }
                for (int i = 0; i < 4; i++) ot[r + i] = acc[i];
            }
            for (int r = (r1 & ~3); r < r1; r++) {
                if (r < r0) continue;
                float acc = 0.0f;
                for (int k = 0; k < K; k++) {
                    int pk = t * K + k;
                    int exp_id = j->ids_tmp[pk];
                    float w = j->weights_tmp[pk] * (dn->scale ? dn->scale[exp_id] : 1.0f);
                    const uint8_t *ew = (const uint8_t *)dn->w + (size_t)exp_id * dn->expert_bytes + (size_t)r * rb;
                    float o = 0.0f;
                    if (f->engine->fp16) {
                        float tmp_d[4096];
                        quant_dequant_row(dn->type, ew, tmp_d, FF);
                        o = dot_f32(tmp_d, j->h_tmp + (size_t)pk * FF, FF);
                    } else {
                        o = moe_dot1_q8(dn->type, nb_ff, ew, j->hq_tmp + (size_t)pk * nb_ff);
                    }
                    acc = fmaf(w, o, acc);
                }
                ot[r] = acc;
            }
        }
    }
}

typedef struct {
    xellm_fwd_ctx *fwd;
    const float *x_norm;
    float *logits_tmp;
    int32_t *ids_tmp;
    float *weights_tmp;
    int e_blocks;
} inkling_moe_route_job;

static void ink_moe_route_proj_job(void *c, int tid, int nth) {
    (void)tid; (void)nth;
    inkling_moe_route_job *j = c;
    xellm_fwd_ctx *f = j->fwd;
    const int E = f->cfg->n_embd, n_exp = f->cfg->n_expert, n = f->n_tok, e_blocks = j->e_blocks;
    const float *gate_w = f->layer_w->ffn_gate_inp;
    const int total = n * e_blocks;
    const int grain = total >= 64 ? 2 : 1;
    int lo, hi;
    while (pool_next(f->engine->pool, total, grain, &lo, &hi)) {
        for (int idx = lo; idx < hi; idx++) {
            int t = idx / e_blocks;
            int e0 = (idx % e_blocks) * 4;
            const float *xn = j->x_norm + (size_t)t * E;
            float *probs = j->logits_tmp + (size_t)t * n_exp;
            if (e0 + 4 <= n_exp) {
                float lg[4];
                dot4_f32(E, gate_w + (size_t)e0 * E, E, xn, lg);
                for (int r = 0; r < 4; r++)
                    probs[e0 + r] = 1.0f / (1.0f + expf(-lg[r]));
            } else {
                for (int e_id = e0; e_id < n_exp; e_id++) {
                    float lg = dot_f32(xn, gate_w + (size_t)e_id * E, E);
                    probs[e_id] = 1.0f / (1.0f + expf(-lg));
                }
            }
        }
    }
}

static inline void ink_moe_route_topk_tok(int n_exp, int K, const float *probs, const float *exp_b,
                                          float w_scale, int32_t *t_ids, float *t_w) {
    uint8_t used[256] = { 0 };
    float w_sum = 0.0f;
    for (int k = 0; k < K; k++) {
        int best = -1;
        float best_sc = -INFINITY;
        for (int e_id = 0; e_id < n_exp; e_id++) {
            if (used[e_id]) continue;
            float sc = probs[e_id] + (exp_b ? exp_b[e_id] : 0.0f);
            if (sc > best_sc) { best_sc = sc; best = e_id; }
        }
        used[best] = 1;
        t_ids[k] = best;
        t_w[k] = probs[best];
        w_sum += probs[best];
    }
    const float inv = w_scale / (w_sum + 1e-20f);
    for (int k = 0; k < K; k++) t_w[k] *= inv;
}

static void ink_moe_route_topk_job(void *c, int tid, int nth) {
    (void)tid; (void)nth;
    inkling_moe_route_job *j = c;
    xellm_fwd_ctx *f = j->fwd;
    const int n_exp = f->cfg->n_expert, K = f->cfg->n_expert_used, n = f->n_tok;
    const float *exp_b = f->layer_w->exp_probs_b;
    const float w_scale = f->cfg->expert_weights_scale;
    int lo, hi;
    while (pool_next(f->engine->pool, n, 1, &lo, &hi)) {
        for (int t = lo; t < hi; t++) {
            ink_moe_route_topk_tok(n_exp, K, j->logits_tmp + (size_t)t * n_exp, exp_b, w_scale,
                                   j->ids_tmp + (size_t)t * K, j->weights_tmp + (size_t)t * K);
        }
    }
}

void ops_ink_moe_route(xellm_fwd_ctx *f, const float *x_norm, float *logits_tmp, int32_t *ids_tmp, float *weights_tmp) {
    const int n_exp = f->cfg->n_expert, K = f->cfg->n_expert_used, n = f->n_tok;
    const float *exp_b = f->layer_w->exp_probs_b;
    const float w_scale = f->cfg->expert_weights_scale;

    /* 1. Router: F32 logits -> sigmoid -> + exp_probs_b -> top-K -> normalize * w_scale */
    inkling_moe_route_job j = { f, x_norm, logits_tmp, ids_tmp, weights_tmp, (n_exp + 3) / 4 };
    pool_run(f->engine->pool, ink_moe_route_proj_job, &j);
    if (n == 1) {
        ink_moe_route_topk_tok(n_exp, K, logits_tmp, exp_b, w_scale, ids_tmp, weights_tmp);
    } else {
        pool_run(f->engine->pool, ink_moe_route_topk_job, &j);
    }
}

void ops_ink_moe(xellm_fwd_ctx *f, const float *x_norm, float *out, float *logits_tmp, int32_t *ids_tmp,
                 float *weights_tmp, float *h_tmp, block_q8 *hq_tmp) {
    const int E = f->cfg->n_embd, n_exp = f->cfg->n_expert, K = f->cfg->n_expert_used, n = f->n_tok;
    ops_ink_moe_route(f, x_norm, logits_tmp, ids_tmp, weights_tmp);

    if (!f->engine->fp16) ops_quant(f, x_norm, E, E);

    inkling_moe_job j = { f, x_norm, out, logits_tmp, ids_tmp, weights_tmp, h_tmp, hq_tmp, NULL, NULL, NULL, NULL, 0 };
    if (n == 1) {
        pool_run(f->engine->pool, ink_moe_tg_gu_job, &j);
        pool_run(f->engine->pool, ink_moe_tg_down_job, &j);
        return;
    }

    /* Group (t, k) pairs by expert ID for prefill */
    int exp_cnt[256] = { 0 }, exp_off[256] = { 0 }, exp_cur[256] = { 0 }, active_exps[256];
    int n_active = 0;
    for (int pk = 0; pk < n * K; pk++) exp_cnt[ids_tmp[pk]]++;
    int off = 0;
    for (int e_id = 0; e_id < n_exp; e_id++) {
        exp_off[e_id] = off;
        exp_cur[e_id] = off;
        off += exp_cnt[e_id];
        if (exp_cnt[e_id] > 0) active_exps[n_active++] = e_id;
    }
    int *pair_list = malloc((size_t)n * K * sizeof(int));
    for (int pk = 0; pk < n * K; pk++) {
        int e_id = ids_tmp[pk];
        pair_list[exp_cur[e_id]++] = pk;
    }
    j.exp_off = exp_off; j.exp_cnt = exp_cnt; j.pair_list = pair_list;
    j.active_exps = active_exps; j.n_active = n_active;
    pool_run(f->engine->pool, ink_moe_pp_gu_job, &j);
    pool_run(f->engine->pool, ink_moe_pp_down_job, &j);
    free(pair_list);
}
