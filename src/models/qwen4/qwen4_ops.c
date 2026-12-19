/* Hyper-connection mixing and per-layer embeddings. */
#include "qwen4/qwen4.h"
#include "ops_simd.h"
#include "arena.h"
#include <stdlib.h>
#include <string.h>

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
