#include "qwen4/qwen4.h"
#include "ops_simd.h"
#include "kv_tq4.h"
#include "ops_mm_dispatch.h"
#include "arena.h"
#include <stdlib.h>
#include <string.h>

static inline float q4_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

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

typedef struct {
    const xellm_config *cfg;
    const float *res_hc, *w_norm, *xn, *gate, *block_out, *inject;
    float *xn_out, *mixed_out, *res_hc_out;
    int n_tok;
    pool *pool;
} qwen4_hc_job;

static void q4_hc_norm_job(void *ctx, int tid, int nth) {
    (void)tid; (void)nth;
    qwen4_hc_job *j = ctx;
    const int E = j->cfg->n_embd, hc = j->cfg->hc_count, hc_dim = hc * E;
    const float eps = j->cfg->eps;
    int lo, hi;
    while (pool_next(j->pool, j->n_tok, 4, &lo, &hi)) {
        for (int t = lo; t < hi; t++) {
            for (int s = 0; s < hc; s++) {
                rmsnorm(j->res_hc + ((size_t)t * hc + s) * E, j->w_norm + (size_t)s * E,
                        j->xn_out + ((size_t)t * hc + s) * E, E, eps);
            }
        }
    }
    (void)hc_dim;
}

static void q4_hc_mix_tok(int t, int E, int hc, int hc_dim, float inv_hc,
                          const float *xn, const float *gate, float *mixed_out) {
    float *dst = mixed_out + (size_t)t * E;
    const float *x_base = xn   + (size_t)t * hc_dim;
    const float *g_base = gate + (size_t)t * hc_dim;
    if (hc == 4) {
        const float *x0 = x_base, *x1 = x_base + E, *x2 = x_base + 2 * E, *x3 = x_base + 3 * E;
        const float *g0 = g_base, *g1 = g_base + E, *g2 = g_base + 2 * E, *g3 = g_base + 3 * E;
        int i = 0;
#if defined(__AVX2__)
        __m256 vinv = _mm256_set1_ps(inv_hc);
        for (; i + 8 <= E; i += 8) {
            __m256 a0 = _mm256_mul_ps(_mm256_loadu_ps(x0 + i), sigmoid256_ps(_mm256_loadu_ps(g0 + i)));
            __m256 a1 = _mm256_mul_ps(_mm256_loadu_ps(x1 + i), sigmoid256_ps(_mm256_loadu_ps(g1 + i)));
            __m256 a2 = _mm256_mul_ps(_mm256_loadu_ps(x2 + i), sigmoid256_ps(_mm256_loadu_ps(g2 + i)));
            __m256 a3 = _mm256_mul_ps(_mm256_loadu_ps(x3 + i), sigmoid256_ps(_mm256_loadu_ps(g3 + i)));
            __m256 sum = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
            _mm256_storeu_ps(dst + i, _mm256_mul_ps(sum, vinv));
        }
#endif
        for (; i < E; i++) {
            dst[i] = (x0[i] * q4_sigmoid(g0[i]) + x1[i] * q4_sigmoid(g1[i]) +
                      x2[i] * q4_sigmoid(g2[i]) + x3[i] * q4_sigmoid(g3[i])) * inv_hc;
        }
    } else {
        memset(dst, 0, (size_t)E * sizeof(float));
        for (int s = 0; s < hc; s++) {
            const float *xp = x_base + (size_t)s * E;
            const float *gp = g_base + (size_t)s * E;
            int i = 0;
#if defined(__AVX2__)
            for (; i + 8 <= E; i += 8) {
                __m256 acc = _mm256_fmadd_ps(_mm256_loadu_ps(xp + i),
                                             sigmoid256_ps(_mm256_loadu_ps(gp + i)),
                                             _mm256_loadu_ps(dst + i));
                _mm256_storeu_ps(dst + i, acc);
            }
#endif
            for (; i < E; i++) dst[i] += xp[i] * q4_sigmoid(gp[i]);
        }
        int i = 0;
#if defined(__AVX2__)
        __m256 vinv = _mm256_set1_ps(inv_hc);
        for (; i + 8 <= E; i += 8)
            _mm256_storeu_ps(dst + i, _mm256_mul_ps(_mm256_loadu_ps(dst + i), vinv));
#endif
        for (; i < E; i++) dst[i] *= inv_hc;
    }
}

static void q4_hc_mix_out_job(void *ctx, int tid, int nth) {
    (void)tid; (void)nth;
    qwen4_hc_job *j = ctx;
    const int E = j->cfg->n_embd, hc = j->cfg->hc_count, hc_dim = hc * E;
    const float inv_hc = 1.0f / (float)hc;
    int lo, hi;
    while (pool_next(j->pool, j->n_tok, 4, &lo, &hi)) {
        for (int t = lo; t < hi; t++)
            q4_hc_mix_tok(t, E, hc, hc_dim, inv_hc, j->xn, j->gate, j->mixed_out);
    }
}

static void q4_hc_combine_tok(int t, int E, int hc, float *res_hc, const float *block_out, const float *inject) {
    const float *bo = block_out + (size_t)t * E;
    if (hc == 4) {
        const float sc0 = 2.0f * q4_sigmoid(inject[(size_t)t * 4 + 0]);
        const float sc1 = 2.0f * q4_sigmoid(inject[(size_t)t * 4 + 1]);
        const float sc2 = 2.0f * q4_sigmoid(inject[(size_t)t * 4 + 2]);
        const float sc3 = 2.0f * q4_sigmoid(inject[(size_t)t * 4 + 3]);
        float *r0 = res_hc + ((size_t)t * 4 + 0) * E;
        float *r1 = res_hc + ((size_t)t * 4 + 1) * E;
        float *r2 = res_hc + ((size_t)t * 4 + 2) * E;
        float *r3 = res_hc + ((size_t)t * 4 + 3) * E;
        int i = 0;
#if defined(__AVX2__)
        __m256 vs0 = _mm256_set1_ps(sc0), vs1 = _mm256_set1_ps(sc1);
        __m256 vs2 = _mm256_set1_ps(sc2), vs3 = _mm256_set1_ps(sc3);
        for (; i + 8 <= E; i += 8) {
            __m256 bv = _mm256_loadu_ps(bo + i);
            _mm256_storeu_ps(r0 + i, _mm256_fmadd_ps(bv, vs0, _mm256_loadu_ps(r0 + i)));
            _mm256_storeu_ps(r1 + i, _mm256_fmadd_ps(bv, vs1, _mm256_loadu_ps(r1 + i)));
            _mm256_storeu_ps(r2 + i, _mm256_fmadd_ps(bv, vs2, _mm256_loadu_ps(r2 + i)));
            _mm256_storeu_ps(r3 + i, _mm256_fmadd_ps(bv, vs3, _mm256_loadu_ps(r3 + i)));
        }
#endif
        for (; i < E; i++) {
            float b = bo[i];
            r0[i] += b * sc0; r1[i] += b * sc1; r2[i] += b * sc2; r3[i] += b * sc3;
        }
    } else {
        for (int s = 0; s < hc; s++) {
            const float sc = 2.0f * q4_sigmoid(inject[(size_t)t * hc + s]);
            float *rp = res_hc + ((size_t)t * hc + s) * E;
            int i = 0;
#if defined(__AVX2__)
            __m256 vs = _mm256_set1_ps(sc);
            for (; i + 8 <= E; i += 8)
                _mm256_storeu_ps(rp + i, _mm256_fmadd_ps(_mm256_loadu_ps(bo + i), vs, _mm256_loadu_ps(rp + i)));
#endif
            for (; i < E; i++) rp[i] += bo[i] * sc;
        }
    }
}

static void q4_hc_combine_job(void *ctx, int tid, int nth) {
    (void)tid; (void)nth;
    qwen4_hc_job *j = ctx;
    const int E = j->cfg->n_embd, hc = j->cfg->hc_count;
    int lo, hi;
    while (pool_next(j->pool, j->n_tok, 4, &lo, &hi)) {
        for (int t = lo; t < hi; t++)
            q4_hc_combine_tok(t, E, hc, j->res_hc_out, j->block_out, j->inject);
    }
}

void ops_q4_hc_mix(xellm_fwd_ctx *f, const float *res_hc, const float *w_norm,
                   const qmat *w_di, const qmat *w_dn, const qmat *w_ij, const qmat *w_up,
                   float *mixed_out, float *inject_out, float *ws) {
    const xellm_config *c = f->cfg;
    const int n = f->n_tok, E = c->n_embd, hc = c->hc_count, hc_dim = hc * E, lr = c->hc_low_rank;
    const float inv_hc = 1.0f / (float)hc;
    xellm_arena a = xellm_arena_init(ws, SIZE_MAX);
    float *xn    = XELLM_ARENA_ALLOC(&a, (size_t)n * hc_dim, float);
    float *lo_ij = XELLM_ARENA_ALLOC(&a, (size_t)n * (lr + hc), float);
    float *gate  = XELLM_ARENA_ALLOC(&a, (size_t)n * hc, float);

    if (n >= 8 && pool_size(f->engine->pool) > 1) {
        qwen4_hc_job hj = { c, res_hc, w_norm, xn, gate, NULL, NULL, xn, mixed_out, NULL, n, f->engine->pool };
        pool_run(f->engine->pool, q4_hc_norm_job, &hj);
    } else {
        for (int t = 0; t < n; t++) {
            for (int s = 0; s < hc; s++) {
                rmsnorm(res_hc + ((size_t)t * hc + s) * E, w_norm + (size_t)s * E,
                        xn + ((size_t)t * hc + s) * E, E, c->eps);
            }
        }
    }

    ops_quant(f, xn, hc_dim, hc_dim);
    if (w_di && w_di->w) {
        mm_task t1[] = { { w_di, lo_ij, lr + hc } };
        ops_mm(f, t1, 1);
        for (int t = 0; t < n; t++) {
            float *row = lo_ij + (size_t)t * (lr + hc);
            for (int i = 0; i < lr; i++) row[i] = silu(row[i] * inv_hc);
            if (inject_out) {
                for (int s = 0; s < hc; s++) inject_out[(size_t)t * hc + s] = row[lr + s] * inv_hc;
            }
        }
        ops_quant(f, lo_ij, lr + hc, lr);
    } else {
        mm_task t1[2];
        int nt1 = 0;
        t1[nt1++] = (mm_task){ w_dn, lo_ij, lr };
        if (w_ij && w_ij->w && inject_out) t1[nt1++] = (mm_task){ w_ij, inject_out, hc };
        ops_mm(f, t1, nt1);
        for (int t = 0; t < n; t++) {
            float *row = lo_ij + (size_t)t * lr;
            for (int i = 0; i < lr; i++) row[i] = silu(row[i] * inv_hc);
            if (w_ij && w_ij->w && inject_out) {
                for (int s = 0; s < hc; s++) inject_out[(size_t)t * hc + s] *= inv_hc;
            }
        }
        ops_quant(f, lo_ij, lr, lr);
    }

    mm_task t2[] = { { w_up, gate, hc_dim } };
    ops_mm(f, t2, 1);

    if (n >= 8 && pool_size(f->engine->pool) > 1) {
        qwen4_hc_job hj = { c, res_hc, w_norm, xn, gate, NULL, NULL, xn, mixed_out, NULL, n, f->engine->pool };
        pool_run(f->engine->pool, q4_hc_mix_out_job, &hj);
    } else {
        for (int t = 0; t < n; t++)
            q4_hc_mix_tok(t, E, hc, hc_dim, inv_hc, xn, gate, mixed_out);
    }
}

void ops_q4_hc_combine(xellm_fwd_ctx *f, float *res_hc, const float *block_out, const float *inject) {
    const int n = f->n_tok, E = f->cfg->n_embd, hc = f->cfg->hc_count;
    if (n >= 8 && pool_size(f->engine->pool) > 1) {
        qwen4_hc_job hj = { f->cfg, NULL, NULL, NULL, NULL, block_out, inject, NULL, NULL, res_hc, n, f->engine->pool };
        pool_run(f->engine->pool, q4_hc_combine_job, &hj);
    } else {
        for (int t = 0; t < n; t++)
            q4_hc_combine_tok(t, E, hc, res_hc, block_out, inject);
    }
}

typedef struct {
    xellm_fwd_ctx *fwd;
    const int32_t *tok;
    float *emb, *key, *val, *gated, *conv_in, *query, *res_hc;
    size_t row_bytes;
} qwen4_ple_job;

static void q4_ple_embed_tok(const qwen4_ple_job *j, int t) {
    const xellm_fwd_ctx *f = j->fwd;
    const xellm_config *c = f->cfg;
    const xellm_model *m = f->model;
    const int n_gram = c->ple_ngram_size, per_gram = c->ple_heads_per_ngram;
    const int n_heads = c->ple_n_heads, pdim = c->ple_dim, ple_in = n_heads * pdim;
    const int p = f->pos0 + t;
    int64_t ctx[XELLM_MAX_PLE_NGRAM];
    ctx[0] = (j->tok && j->tok[t] >= 0) ? (int64_t)j->tok[t] : (int64_t)c->ple_image_id;
    int cut = 0;
    for (int s = 1; s < n_gram; s++) {
        int32_t prev_t = (p - s >= 0 && f->session->tok_hist) ? f->session->tok_hist[p - s] : -1;
        if (prev_t < 0 || prev_t == c->ple_eos_id) cut = 1;
        ctx[s] = cut ? (int64_t)c->ple_eos_id : (int64_t)prev_t;
    }
    const uint8_t *srcs[XELLM_MAX_PLE_NGRAM * 16];
    const int can_prefetch = n_heads <= (int)(sizeof(srcs) / sizeof(srcs[0]));
    float *ep = j->emb + (size_t)t * ple_in;
    for (int ng = 2; ng <= n_gram; ng++) {
        uint64_t mixed = (uint64_t)ctx[0] * c->ple_multipliers[0];
        for (int k = 1; k < ng; k++) mixed ^= (uint64_t)ctx[k] * c->ple_multipliers[k];
        const int base = (ng - 2) * per_gram;
        for (int g = 0; g < per_gram; g++) {
            const int h_i = base + g;
            const uint32_t vsz = c->ple_head_vocab_sizes[h_i] ? c->ple_head_vocab_sizes[h_i] : 1;
            const int64_t row = (int64_t)(mixed % vsz) + (int64_t)c->ple_head_offsets[h_i];
            const uint8_t *src = (const uint8_t *)m->ple_tok_embd + (size_t)row * j->row_bytes;
            if (can_prefetch) {
                srcs[h_i] = src;
#if defined(__AVX2__)
                _mm_prefetch((const char *)src, _MM_HINT_T0);
#endif
            } else {
                dequant_row_iq4_nl((const block_iq4_nl *)src, ep + (size_t)h_i * pdim, pdim);
            }
        }
    }
    if (can_prefetch) {
        for (int h_i = 0; h_i < n_heads; h_i++)
            dequant_row_iq4_nl((const block_iq4_nl *)srcs[h_i], ep + (size_t)h_i * pdim, pdim);
    }
}

static void q4_ple_embed_job(void *ctx, int tid, int nth) {
    (void)tid; (void)nth;
    const qwen4_ple_job *j = ctx;
    int lo, hi;
    while (pool_next(j->fwd->engine->pool, j->fwd->n_tok, 2, &lo, &hi)) {
        for (int t = lo; t < hi; t++) q4_ple_embed_tok(j, t);
    }
}

static void q4_ple_gate_tok(const qwen4_ple_job *j, int t, float inv_sqE) {
    const xellm_config *c = j->fwd->cfg;
    const xellm_layer *L = j->fwd->layer_w;
    const int E = c->n_embd, hc = c->hc_count;
    const float *vp = j->val + (size_t)t * E;
    for (int s = 0; s < hc; s++) {
        float *kp = j->key   + ((size_t)t * hc + s) * E;
        float *qp = j->query + ((size_t)t * hc + s) * E;
        rmsnorm(kp, L->ple_norm_key + (size_t)s * E, kp, E, c->eps);
        rmsnorm(j->res_hc + ((size_t)t * hc + s) * E, L->ple_norm_query + (size_t)s * E, qp, E, c->eps);
        float dot = 0.0f;
        int i = 0;
#if defined(__AVX2__)
        __m256 acc = _mm256_setzero_ps();
        for (; i + 8 <= E; i += 8)
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(kp + i), _mm256_loadu_ps(qp + i), acc);
        dot = hsum256_ps(acc);
#endif
        for (; i < E; i++) dot += kp[i] * qp[i];
        dot *= inv_sqE;
        float sgn = dot > 0.0f ? 1.0f : (dot < 0.0f ? -1.0f : 0.0f);
        float gate = q4_sigmoid(sgn * sqrtf(fmaxf(fabsf(dot), 1e-6f)));
        float *gp = j->gated + ((size_t)t * hc + s) * E;
        i = 0;
#if defined(__AVX2__)
        __m256 vg = _mm256_set1_ps(gate);
        for (; i + 8 <= E; i += 8)
            _mm256_storeu_ps(gp + i, _mm256_mul_ps(_mm256_loadu_ps(vp + i), vg));
#endif
        for (; i < E; i++) gp[i] = vp[i] * gate;
        rmsnorm(gp, L->ple_norm_conv + (size_t)s * E, j->conv_in + ((size_t)t * hc + s) * E, E, c->eps);
    }
}

static void q4_ple_gate_job(void *ctx, int tid, int nth) {
    (void)tid; (void)nth;
    const qwen4_ple_job *j = ctx;
    const float inv_sqE = 1.0f / sqrtf((float)j->fwd->cfg->n_embd);
    int lo, hi;
    while (pool_next(j->fwd->engine->pool, j->fwd->n_tok, 4, &lo, &hi)) {
        for (int t = lo; t < hi; t++) q4_ple_gate_tok(j, t, inv_sqE);
    }
}

static void q4_ple_conv_range(const qwen4_ple_job *j, int ch_lo, int ch_hi) {
    const xellm_fwd_ctx *f = j->fwd;
    const xellm_config *c = f->cfg;
    const xellm_layer *L = f->layer_w;
    const int n = f->n_tok, hc_dim = c->hc_count * c->n_embd;
    const int K = c->ple_conv_k, dil = c->ple_ngram_size, hist = (K - 1) * dil;
    float *st = f->session->ple_conv; /* [hist][hc_dim] */

    for (int t = 0; t < n; t++) {
        const float *gp = j->gated + (size_t)t * hc_dim;
        float *rp = j->res_hc + (size_t)t * hc_dim;
        int ch = ch_lo;
#if defined(__AVX2__)
        if (K == 4) {
            const int st0 = t - 3 * dil, st1 = t - 2 * dil, st2 = t - dil, st3 = t;
            const float *s0 = (st0 >= 0) ? j->conv_in + (size_t)st0 * hc_dim : st + (size_t)(hist + st0) * hc_dim;
            const float *s1 = (st1 >= 0) ? j->conv_in + (size_t)st1 * hc_dim : st + (size_t)(hist + st1) * hc_dim;
            const float *s2 = (st2 >= 0) ? j->conv_in + (size_t)st2 * hc_dim : st + (size_t)(hist + st2) * hc_dim;
            const float *s3 = j->conv_in + (size_t)st3 * hc_dim;
            for (; ch + 8 <= ch_hi; ch += 8) {
                const float *w = L->ple_conv + (size_t)ch * 4;
                __m256 vw0 = _mm256_set_ps(w[28], w[24], w[20], w[16], w[12], w[8], w[4], w[0]);
                __m256 vw1 = _mm256_set_ps(w[29], w[25], w[21], w[17], w[13], w[9], w[5], w[1]);
                __m256 vw2 = _mm256_set_ps(w[30], w[26], w[22], w[18], w[14], w[10], w[6], w[2]);
                __m256 vw3 = _mm256_set_ps(w[31], w[27], w[23], w[19], w[15], w[11], w[7], w[3]);
                __m256 vsum = _mm256_mul_ps(vw0, _mm256_loadu_ps(s0 + ch));
                vsum = _mm256_fmadd_ps(vw1, _mm256_loadu_ps(s1 + ch), vsum);
                vsum = _mm256_fmadd_ps(vw2, _mm256_loadu_ps(s2 + ch), vsum);
                vsum = _mm256_fmadd_ps(vw3, _mm256_loadu_ps(s3 + ch), vsum);
                __m256 vres = _mm256_add_ps(_mm256_loadu_ps(gp + ch), silu256_ps(vsum));
                _mm256_storeu_ps(rp + ch, _mm256_add_ps(_mm256_loadu_ps(rp + ch), vres));
            }
        }
#endif
        for (; ch < ch_hi; ch++) {
            float sum = 0.0f;
            const float *w = L->ple_conv + (size_t)ch * K;
            for (int k = 0; k < K; k++) {
                int src_t = t - (K - 1 - k) * dil;
                float xv = (src_t >= 0) ? j->conv_in[(size_t)src_t * hc_dim + ch]
                                        : st[(size_t)(hist + src_t) * hc_dim + ch];
                sum += w[k] * xv;
            }
            rp[ch] += gp[ch] + silu(sum);
        }
    }

    if (f->conv_snaps && hist > 0) {
        const size_t conv_floats = f->conv_bytes / sizeof(float);
        const size_t ck = c->conv_k > 1 ? (size_t)(c->conv_k - 1) : 0;
        const size_t ple_off = (size_t)f->session->n_conv * ck * c->n_embd +
                               (size_t)f->session->n_gdn * ck * c->ssm_conv_channels;
        const size_t span = (size_t)(ch_hi - ch_lo) * sizeof(float);
        for (int t = 0; t < n; t++) {
            float *dst_t = f->conv_snaps + (size_t)t * conv_floats + ple_off;
            for (int h = 0; h < hist; h++) {
                int src_t = t - (hist - 1 - h);
                const float *src = (src_t >= 0) ? (j->conv_in + (size_t)src_t * hc_dim + ch_lo)
                                                : (st + (size_t)(hist + src_t) * hc_dim + ch_lo);
                memcpy(dst_t + (size_t)h * hc_dim + ch_lo, src, span);
            }
        }
    }

    if (hist > 0) {
        const size_t span = (size_t)(ch_hi - ch_lo) * sizeof(float);
        if (n >= hist) {
            for (int h = 0; h < hist; h++) {
                memcpy(st + (size_t)h * hc_dim + ch_lo,
                       j->conv_in + (size_t)(n - hist + h) * hc_dim + ch_lo, span);
            }
        } else {
            for (int h = 0; h < hist - n; h++) {
                memcpy(st + (size_t)h * hc_dim + ch_lo,
                       st + (size_t)(h + n) * hc_dim + ch_lo, span);
            }
            for (int h = 0; h < n; h++) {
                memcpy(st + (size_t)(hist - n + h) * hc_dim + ch_lo,
                       j->conv_in + (size_t)h * hc_dim + ch_lo, span);
            }
        }
    }
}

static void q4_ple_conv_job(void *ctx, int tid, int nth) {
    (void)tid; (void)nth;
    const qwen4_ple_job *j = ctx;
    const int hc_dim = j->fwd->cfg->hc_count * j->fwd->cfg->n_embd;
    int ch_lo, ch_hi;
    while (pool_next(j->fwd->engine->pool, hc_dim, 256, &ch_lo, &ch_hi))
        q4_ple_conv_range(j, ch_lo, ch_hi);
}

void ops_q4_ple(xellm_fwd_ctx *f, const int32_t *tok, float *res_hc, float *ws) {
    const xellm_config *c = f->cfg;
    const xellm_layer *L = f->layer_w;
    const xellm_model *m = f->model;
    const int n = f->n_tok, E = c->n_embd, hc = c->hc_count, hc_dim = hc * E;
    const int ple_in = c->ple_n_heads * c->ple_dim;
    const int par = (n > 1 && pool_size(f->engine->pool) > 1);

    xellm_arena a = xellm_arena_init(ws, SIZE_MAX);
    float *emb     = XELLM_ARENA_ALLOC(&a, (size_t)n * ple_in, float);
    float *key     = XELLM_ARENA_ALLOC(&a, (size_t)n * hc_dim, float);
    float *val     = XELLM_ARENA_ALLOC(&a, (size_t)n * E, float);
    float *gated   = XELLM_ARENA_ALLOC(&a, (size_t)n * hc_dim, float);
    float *conv_in = XELLM_ARENA_ALLOC(&a, (size_t)n * hc_dim, float);
    float *query   = XELLM_ARENA_ALLOC(&a, (size_t)n * hc_dim, float);

    qwen4_ple_job j = {
        f, tok, emb, key, val, gated, conv_in, query, res_hc,
        gguf_row_bytes(m->ple_tok_embd_type, c->ple_dim)
    };

    if (par) {
        pool_run(f->engine->pool, q4_ple_embed_job, &j);
    } else {
        for (int t = 0; t < n; t++) q4_ple_embed_tok(&j, t);
    }

    ops_quant(f, emb, ple_in, ple_in);
    mm_task t1[] = { { &L->ple_key, key, hc_dim }, { &L->ple_val, val, E } };
    ops_mm(f, t1, 2);

    if (par) {
        pool_run(f->engine->pool, q4_ple_gate_job, &j);
        pool_run(f->engine->pool, q4_ple_conv_job, &j);
    } else {
        const float inv_sqE = 1.0f / sqrtf((float)E);
        for (int t = 0; t < n; t++) q4_ple_gate_tok(&j, t, inv_sqE);
        q4_ple_conv_range(&j, 0, hc_dim);
    }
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

