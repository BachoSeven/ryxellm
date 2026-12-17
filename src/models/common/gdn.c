#include "ops_simd.h"
#include "arena.h"
#include <stdlib.h>
#include <string.h>

static void gdn_prep_dot(const float *xn, const float *aw, const float *bw, int E,
                         float dt, float a, float *dec_out, float *bet_out) {
    double sa = 0.0, sb = 0.0;
    int i = 0;
#if defined(__AVX2__)
    __m256 va0 = _mm256_setzero_ps(), va1 = _mm256_setzero_ps();
    __m256 vb0 = _mm256_setzero_ps(), vb1 = _mm256_setzero_ps();
    for (; i + 16 <= E; i += 16) {
        __m256 x0 = _mm256_loadu_ps(xn + i), x1 = _mm256_loadu_ps(xn + i + 8);
        va0 = _mm256_fmadd_ps(_mm256_loadu_ps(aw + i),     x0, va0);
        va1 = _mm256_fmadd_ps(_mm256_loadu_ps(aw + i + 8), x1, va1);
        vb0 = _mm256_fmadd_ps(_mm256_loadu_ps(bw + i),     x0, vb0);
        vb1 = _mm256_fmadd_ps(_mm256_loadu_ps(bw + i + 8), x1, vb1);
    }
    __m256 ha = _mm256_add_ps(va0, va1), hb = _mm256_add_ps(vb0, vb1);
    __m128 ha4 = _mm_add_ps(_mm256_castps256_ps128(ha), _mm256_extractf128_ps(ha, 1));
    __m128 hb4 = _mm_add_ps(_mm256_castps256_ps128(hb), _mm256_extractf128_ps(hb, 1));
    ha4 = _mm_hadd_ps(ha4, ha4); ha4 = _mm_hadd_ps(ha4, ha4);
    hb4 = _mm_hadd_ps(hb4, hb4); hb4 = _mm_hadd_ps(hb4, hb4);
    sa = (double)_mm_cvtss_f32(ha4); sb = (double)_mm_cvtss_f32(hb4);
#endif
    for (; i < E; i++) { sa += (double)aw[i] * xn[i]; sb += (double)bw[i] * xn[i]; }
    float ab = (float)sa + dt;
    float sp = ab > 20.0f ? ab : log1pf(expf(ab));
    *dec_out = expf(sp * a);
    *bet_out = 1.0f / (1.0f + expf(-(float)sb));
}
/* Internal oracle/candidate interface for exact projection microbenchmarks. */
static void gdn_project_strided(const float *xn, const float *aw, const float *bw, int E,
                     int n, float dt, float a, float *dec, float *bet, int stride, int batched, int xn_stride) {
#if defined(__AVX2__)
    if (batched && n >= 2 && n <= 4 && E % 16 == 0) {
        /* Separate alpha/beta passes bound register pressure at n=4. */
        float sums[2][4];
        for (int which = 0; which < 2; which++) {
            const float *w = which ? bw : aw;
            __m256 acc0[4], acc1[4];
            for (int t = 0; t < n; t++) acc0[t] = acc1[t] = _mm256_setzero_ps();
            for (int i = 0; i < E; i += 16) {
                __m256 w0 = _mm256_loadu_ps(w+i), w1 = _mm256_loadu_ps(w+i+8);
                for (int t = 0; t < n; t++) {
                    const float *x = xn + (size_t)t * xn_stride + i;
                    acc0[t] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x), acc0[t]);
                    acc1[t] = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x+8), acc1[t]);
                }
            }
            for (int t = 0; t < n; t++) {
                __m256 h = _mm256_add_ps(acc0[t], acc1[t]);
                __m128 v = _mm_add_ps(_mm256_castps256_ps128(h), _mm256_extractf128_ps(h,1));
                v = _mm_hadd_ps(v,v); v = _mm_hadd_ps(v,v);
                sums[which][t] = _mm_cvtss_f32(v);
            }
        }
        for (int t = 0; t < n; t++) {
            float ab = sums[0][t] + dt;
            float sp = ab > 20.0f ? ab : log1pf(expf(ab));
            dec[(size_t)t*stride] = expf(sp*a);
            bet[(size_t)t*stride] = 1.0f/(1.0f+expf(-sums[1][t]));
        }
        return;
    }
#else
    (void)batched;
#endif
    for (int t=0;t<n;t++)
        gdn_prep_dot(xn+(size_t)t*xn_stride,aw,bw,E,dt,a,dec+(size_t)t*stride,bet+(size_t)t*stride);
}

void ops_gdn_project(const float *xn, const float *aw, const float *bw, int E,
                     int n, float dt, float a, float *dec, float *bet, int stride, int batched) {
    gdn_project_strided(xn, aw, bw, E, n, dt, a, dec, bet, stride, batched, E);
}

static void job_gdn_prep_xn(xellm_fwd_ctx *f, int t) {
    const int E = f->cfg->n_embd;
    rmsnorm(f->engine->act_x + (size_t)t * E, f->layer_w->attn_norm, f->dst + (size_t)t * E, E, f->cfg->eps);
}
typedef struct { xellm_fwd_ctx *fwd; const float *xn; float *dec, *bet; int xn_stride; } gdn_prep_job;
static void gdn_prep_worker(void *ctx, int tid, int nth) {
    (void)tid; (void)nth;
    gdn_prep_job *j = ctx; xellm_fwd_ctx *f = j->fwd;
    const xellm_config *c = f->cfg; const xellm_layer *L = f->layer_w;
    const int E = c->n_embd, Hv = c->ssm_dt_rank, n = f->n_tok;
    int lo, hi;
    while (pool_next_guided(f->engine->pool, Hv, 2, 1, &lo, &hi)) {
        for (int hv = lo; hv < hi; hv++) {
            const float *aw = L->ssm_alpha + (size_t)hv * E;
            const float *bw = L->ssm_beta  + (size_t)hv * E;
            const float dt = L->ssm_dt[hv], a = L->ssm_a[hv];
            gdn_project_strided(j->xn, aw, bw, E, n, dt, a,
                                j->dec + hv, j->bet + hv, Hv, 1, j->xn_stride);
        }
    }
}
void ops_gdn_prep_alpha_beta(xellm_fwd_ctx *f, float *dec, float *bet) {
    const int n = f->n_tok, Hv = f->cfg->ssm_dt_rank, E = f->cfg->n_embd;
    if (n <= 0 || Hv <= 0) return;
    float *xn_buf = f->engine->scratch_b[2];
    if (n >= 4 && pool_size(f->engine->pool) > 1) {
        f->dst = xn_buf;
        run_tokens(f, job_gdn_prep_xn);
    } else {
        for (int t = 0; t < n; t++)
            rmsnorm(f->engine->act_x + (size_t)t * E, f->layer_w->attn_norm, xn_buf + (size_t)t * E, E, f->cfg->eps);
    }
    gdn_prep_job j = { f, xn_buf, dec, bet, E };
    pool_run(f->engine->pool, gdn_prep_worker, &j);
}

/* Caller supplies the unrotated RMS-normalized input, with explicit row stride. */
void ops_gdn_prep_from_norm(xellm_fwd_ctx *f, const float *xn, int xn_stride, float *dec, float *bet) {
    if (f->n_tok <= 0 || f->cfg->ssm_dt_rank <= 0) return;
    gdn_prep_job j = { f, xn, dec, bet, xn_stride };
    pool_run(f->engine->pool, gdn_prep_worker, &j);
}

typedef struct { xellm_fwd_ctx *fwd; float *qkv, *state; } gdn_conv_job;
static void gdn_conv_range(xellm_fwd_ctx *f, float *qkv, float *st, int lo, int hi) {
    const xellm_config *c = f->cfg;
    const int n = f->n_tok, K = c->conv_k, C = c->ssm_conv_channels;
    const size_t conv_floats = f->conv_bytes / sizeof(float);
    const size_t layer_off = (size_t)f->session->n_conv * (K - 1) * c->n_embd +
                             (size_t)f->session->gdn_idx[f->layer] * (K - 1) * C;
    const float *cwt = f->layer_w->conv_t;
    int ch = lo;
#if defined(__AVX2__)
    if (cwt) {
        for (; ch + 8 <= hi; ch += 8) {
            __m256 hist[16], wv[16];
            for (int k = 0; k < K; k++) wv[k] = _mm256_loadu_ps(cwt + (size_t)k * C + ch);
            for (int k = 0; k < K - 1; k++) hist[k] = _mm256_loadu_ps(st + (size_t)k * C + ch);
            for (int t = 0; t < n; t++) {
                float *row = qkv + (size_t)t * C + ch;
                __m256 cur = _mm256_loadu_ps(row);
                __m256 acc = _mm256_setzero_ps();
                for (int k = 0; k < K - 1; k++) acc = _mm256_fmadd_ps(wv[k], hist[k], acc);
                acc = _mm256_fmadd_ps(wv[K - 1], cur, acc);
                _mm256_storeu_ps(row, silu256_ps(acc));
                for (int k = 0; k < K - 2; k++) hist[k] = hist[k + 1];
                hist[K - 2] = cur;
                if (f->conv_snaps) {
                    float *st_t = f->conv_snaps + (size_t)t * conv_floats + layer_off;
                    for (int k = 0; k < K - 1; k++) _mm256_storeu_ps(st_t + (size_t)k * C + ch, hist[k]);
                }
            }
            for (int k = 0; k < K - 1; k++) _mm256_storeu_ps(st + (size_t)k * C + ch, hist[k]);
        }
    }
#endif
    const float *cw = f->layer_w->conv;
    for (; ch < hi; ch++) {
        float hist[16]; const float *w = cw + (size_t)ch * K;
        for (int k = 0; k < K - 1; k++) hist[k] = st[(size_t)k * C + ch];
        for (int t = 0; t < n; t++) {
            float cur = qkv[(size_t)t * C + ch], acc = 0.0f;
            for (int k = 0; k < K - 1; k++) acc = fmaf(w[k], hist[k], acc);
            acc = fmaf(w[K - 1], cur, acc);
            qkv[(size_t)t * C + ch] = silu(acc);
            for (int k = 0; k < K - 2; k++) hist[k] = hist[k + 1];
            hist[K - 2] = cur;
            if (f->conv_snaps) {
                float *st_t = f->conv_snaps + (size_t)t * conv_floats + layer_off;
                for (int k = 0; k < K - 1; k++) st_t[(size_t)k * C + ch] = hist[k];
            }
        }
        for (int k = 0; k < K - 1; k++) st[(size_t)k * C + ch] = hist[k];
    }
}
static void gdn_conv_worker(void *ctx, int tid, int nth) {
    (void)tid; (void)nth;
    gdn_conv_job *j = ctx;
    const int C = j->fwd->cfg->ssm_conv_channels;
    int lo, hi;
    while (pool_next(j->fwd->engine->pool, C, 256, &lo, &hi))
        gdn_conv_range(j->fwd, j->qkv, j->state, lo, hi);
}
static void gdn_l2_qk_vec(float *row, int Hk, int S, float qsc, float eps, int lo, int hi) {
    for (int hk2 = lo; hk2 < hi; hk2++) {
        float *vec = row + (size_t)hk2 * S;
        float inv = (1.0f / sqrtf(sumsq(vec, S) + eps)) * (hk2 < Hk ? qsc : 1.0f);
        int i = 0;
#if defined(__AVX2__)
        __m256 vi = _mm256_set1_ps(inv);
        for (; i + 8 <= S; i += 8) _mm256_storeu_ps(vec + i, _mm256_mul_ps(_mm256_loadu_ps(vec + i), vi));
#endif
        for (; i < S; i++) vec[i] *= inv;
    }
}
static void job_gdn_l2_qk(xellm_fwd_ctx *f, int t) {
    const xellm_config *c = f->cfg;
    const int Hk = c->ssm_n_group, S = c->ssm_d_state, C = c->ssm_conv_channels;
    const float qsc = 1.0f / sqrtf((float)S), eps = c->eps;
    gdn_l2_qk_vec(f->dst + (size_t)t * C, Hk, S, qsc, eps, 0, 2 * Hk);
}
static void gdn_l2_qk_hk_job(void *ctx, int tid, int nth) {
    (void)tid; (void)nth;
    xellm_fwd_ctx *f = ctx;
    const xellm_config *c = f->cfg;
    const int Hk = c->ssm_n_group, S = c->ssm_d_state;
    const float qsc = 1.0f / sqrtf((float)S), eps = c->eps;
    int lo, hi;
    while (pool_next(f->engine->pool, 2 * Hk, 4, &lo, &hi))
        gdn_l2_qk_vec(f->dst, Hk, S, qsc, eps, lo, hi);
}
void ops_gdn_conv_silu_qk(xellm_fwd_ctx *f, float *qkv, float *conv_state) {
    if (pool_size(f->engine->pool) == 1) {
        gdn_conv_range(f, qkv, conv_state, 0, f->cfg->ssm_conv_channels);
    } else {
        gdn_conv_job j = { f, qkv, conv_state };
        pool_run(f->engine->pool, gdn_conv_worker, &j);
    }
    f->dst = qkv;
    if (f->n_tok == 1 && pool_size(f->engine->pool) > 1) {
        pool_run(f->engine->pool, gdn_l2_qk_hk_job, f);
    } else {
        run_tokens(f, job_gdn_l2_qk);
    }
}

typedef struct { xellm_fwd_ctx *fwd; const float *qkv, *dec, *bet; float *state, *out; } gdn_step_job;
static void gdn_step_worker(void *ctx, int tid, int nth) {
    (void)tid; (void)nth;
    gdn_step_job *j = ctx; xellm_fwd_ctx *f = j->fwd; const xellm_config *c = f->cfg;
    const int Hk = c->ssm_n_group, Hv = c->ssm_dt_rank, S = c->ssm_d_state, C = c->ssm_conv_channels;
    const int n = f->n_tok, qk_off = Hk * S, v_off = 2 * Hk * S;
    const size_t gi_off = (f->gdn_in_state || f->gdn_verify)
        ? (size_t)f->session->gdn_idx[f->layer] * Hv * S * S : 0;
    const float *src_state = f->gdn_in_state ? (f->gdn_in_state + gi_off) : j->state;
    float *dst_state = f->gdn_verify ? (f->gdn_verify + gi_off) : j->state;
    const int RB = 8;
    int lo, hi;
    while (pool_next_guided(f->engine->pool, Hv, 2, 1, &lo, &hi)) {
        for (int hv = lo; hv < hi; hv++) {
            const int hk = hv % Hk;
            const float *src_M = src_state + (size_t)hv * S * S;
            float *dst_M = dst_state + (size_t)hv * S * S;
            for (int r0 = 0; r0 < S; r0 += RB) {
                const int r1 = r0 + RB < S ? r0 + RB : S;
                for (int t = 0; t < n; t++) {
                    const float *qt  = j->qkv + (size_t)t * C + (size_t)hk * S;
                    const float *kt  = j->qkv + (size_t)t * C + qk_off + (size_t)hk * S;
                    const float *vt  = j->qkv + (size_t)t * C + v_off + (size_t)hv * S;
                    const float dec  = j->dec[(size_t)t * Hv + hv];
                    const float bet  = j->bet[(size_t)t * Hv + hv];
                    float *ot = j->out + ((size_t)t * Hv + hv) * S;
                    for (int r = r0; r < r1; r++) {
                        const float *in_row = (t == 0 ? src_M : dst_M) + (size_t)r * S;
                        float *out_row = dst_M + (size_t)r * S;
                        float mk = 0.0f, dj, oq = 0.0f;
#if defined(__AVX2__)
                        __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
                        int i = 0;
                        for (; i + 16 <= S; i += 16) {
                            s0 = _mm256_fmadd_ps(_mm256_loadu_ps(in_row + i),     _mm256_loadu_ps(kt + i),     s0);
                            s1 = _mm256_fmadd_ps(_mm256_loadu_ps(in_row + i + 8), _mm256_loadu_ps(kt + i + 8), s1);
                        }
                        __m256 hs = _mm256_add_ps(s0, s1);
                        __m128 h4 = _mm_add_ps(_mm256_castps256_ps128(hs), _mm256_extractf128_ps(hs, 1));
                        h4 = _mm_hadd_ps(h4, h4); h4 = _mm_hadd_ps(h4, h4);
                        mk = _mm_cvtss_f32(h4);
                        for (; i < S; i++) mk += in_row[i] * kt[i];
                        dj = (vt[r] - dec * mk) * bet;
                        __m256 vdec = _mm256_set1_ps(dec), vdj = _mm256_set1_ps(dj);
                        __m256 q0 = _mm256_setzero_ps(), q1 = _mm256_setzero_ps();
                        i = 0;
                        for (; i + 16 <= S; i += 16) {
                            __m256 r0v = _mm256_fmadd_ps(vdec, _mm256_loadu_ps(in_row + i),     _mm256_mul_ps(vdj, _mm256_loadu_ps(kt + i)));
                            __m256 r1v = _mm256_fmadd_ps(vdec, _mm256_loadu_ps(in_row + i + 8), _mm256_mul_ps(vdj, _mm256_loadu_ps(kt + i + 8)));
                            _mm256_storeu_ps(out_row + i,     r0v);
                            _mm256_storeu_ps(out_row + i + 8, r1v);
                            q0 = _mm256_fmadd_ps(r0v, _mm256_loadu_ps(qt + i),     q0);
                            q1 = _mm256_fmadd_ps(r1v, _mm256_loadu_ps(qt + i + 8), q1);
                        }
                        __m256 hq = _mm256_add_ps(q0, q1);
                        __m128 q4 = _mm_add_ps(_mm256_castps256_ps128(hq), _mm256_extractf128_ps(hq, 1));
                        q4 = _mm_hadd_ps(q4, q4); q4 = _mm_hadd_ps(q4, q4);
                        oq = _mm_cvtss_f32(q4);
                        for (; i < S; i++) {
                            float rv = dec * in_row[i] + dj * kt[i];
                            out_row[i] = rv; oq += rv * qt[i];
                        }
#else
                        for (int i = 0; i < S; i++) mk += in_row[i] * kt[i];
                        dj = (vt[r] - dec * mk) * bet;
                        for (int i = 0; i < S; i++) {
                            float rv = dec * in_row[i] + dj * kt[i];
                            out_row[i] = rv; oq += rv * qt[i];
                        }
#endif
                        ot[r] = oq;
                    }
                }
            }
        }
    }
}
void ops_gdn_step(xellm_fwd_ctx *f, const float *qkv, const float *dec, const float *bet, float *state, float *out) {
    if (f->gdn_log && f->n_tok > 0) {
        const xellm_config *c = f->cfg;
        const int C = c->ssm_conv_channels, Hv = c->ssm_dt_rank;
        const int gi = f->session->gdn_idx[f->layer];
        const int cap = f->gdn_log_cap;
        const size_t layer_stride = (size_t)cap * (size_t)(C + 2 * Hv);
        float *base = f->gdn_log + (size_t)gi * layer_stride;
        float *lq = base + (size_t)f->gdn_log_t0 * C;
        float *ld = base + (size_t)cap * C + (size_t)f->gdn_log_t0 * Hv;
        float *lb = base + (size_t)cap * (C + Hv) + (size_t)f->gdn_log_t0 * Hv;
        memcpy(lq, qkv, (size_t)f->n_tok * C * sizeof(float));
        memcpy(ld, dec, (size_t)f->n_tok * Hv * sizeof(float));
        memcpy(lb, bet, (size_t)f->n_tok * Hv * sizeof(float));
    }
    gdn_step_job j = { f, qkv, dec, bet, state, out };
    pool_run(f->engine->pool, gdn_step_worker, &j);
}

static void gdn_norm_gate_hv(const xellm_config *c, const xellm_layer *L,
                             const float *op, const float *zp, float *dp, int lo, int hi) {
    const int S = c->ssm_d_state;
    const float *nw = L->ssm_norm;
    for (int hv = lo; hv < hi; hv++) {
        const float *o = op + (size_t)hv * S, *z = zp + (size_t)hv * S;
        float *d = dp + (size_t)hv * S;
        float inv = 1.0f / sqrtf(sumsq(o, S) / (float)S + c->eps);
        int i = 0;
#if defined(__AVX2__)
        __m256 vinv = _mm256_set1_ps(inv);
        if (c->gdn_sigmoid_gate) {
            for (; i + 8 <= S; i += 8) {
                __m256 ov = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(o + i), vinv), _mm256_loadu_ps(nw + i));
                __m256 zv = sigmoid256_ps(_mm256_loadu_ps(z + i));
                _mm256_storeu_ps(d + i, _mm256_mul_ps(ov, zv));
            }
        } else {
            for (; i + 8 <= S; i += 8) {
                __m256 ov = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(o + i), vinv), _mm256_loadu_ps(nw + i));
                __m256 zv = silu256_ps(_mm256_loadu_ps(z + i));
                _mm256_storeu_ps(d + i, _mm256_mul_ps(ov, zv));
            }
        }
#endif
        if (c->gdn_sigmoid_gate) {
            for (; i < S; i++) d[i] = (o[i] * inv) * nw[i] * (1.0f / (1.0f + expf(-z[i])));
        } else {
            for (; i < S; i++) d[i] = (o[i] * inv) * nw[i] * silu(z[i]);
        }
    }
}
static void job_gdn_norm_gate(xellm_fwd_ctx *f, int t) {
    const xellm_config *c = f->cfg;
    const int Hv = c->ssm_dt_rank, DI = c->ssm_d_inner;
    gdn_norm_gate_hv(c, f->layer_w, f->src + (size_t)t * DI, f->src2 + (size_t)t * DI,
                     f->dst + (size_t)t * DI, 0, Hv);
}
static void gdn_norm_gate_hv_job(void *ctx, int tid, int nth) {
    (void)tid; (void)nth;
    xellm_fwd_ctx *f = ctx;
    const int Hv = f->cfg->ssm_dt_rank;
    int lo, hi;
    while (pool_next(f->engine->pool, Hv, 4, &lo, &hi))
        gdn_norm_gate_hv(f->cfg, f->layer_w, f->src, f->src2, f->dst, lo, hi);
}
void ops_gdn_norm_gate(xellm_fwd_ctx *f, const float *o, const float *z, float *dst) {
    f->src = o; f->src2 = z; f->dst = dst;
    if (f->n_tok == 1 && pool_size(f->engine->pool) > 1) {
        pool_run(f->engine->pool, gdn_norm_gate_hv_job, f);
    } else {
        run_tokens(f, job_gdn_norm_gate);
    }
}

void ops_gdn_prep_beta_alpha_proj(xellm_fwd_ctx *f, const float *ba, float *dec, float *bet) {
    const xellm_config *c = f->cfg;
    const xellm_layer *L = f->layer_w;
    const int n = f->n_tok, Hv = c->ssm_dt_rank;
    for (int t = 0; t < n; t++) {
        const float *row = ba + (size_t)t * (2 * Hv);
        float *dp = dec + (size_t)t * Hv;
        float *bp = bet + (size_t)t * Hv;
        for (int hv = 0; hv < Hv; hv++) {
            bp[hv] = 1.0f / (1.0f + expf(-row[hv]));
            float ab = row[Hv + hv] + L->ssm_dt[hv];
            float sp = ab > 20.0f ? ab : log1pf(expf(ab));
            dp[hv] = expf(sp * L->ssm_a[hv]);
        }
    }
}

void xellm_gdn_verify_commit(xellm_session *s) {
    if (!s || !s->gdn_verify_pending) return;
    xellm_engine *e = s->engine;
    double commit_start = e && e->prof_on ? xellm_prof_now() : 0;
    if (e && e->gdn_verify && e->gdn_verify_owner == s) {
        float *tmp = s->gdn; s->gdn = e->gdn_verify; e->gdn_verify = tmp;
        int tg = s->gdn_is_gpu; s->gdn_is_gpu = e->gdn_verify_is_gpu; e->gdn_verify_is_gpu = tg;
        e->gdn_verify_owner = NULL;
    }
    s->gdn_verify_pending = 0;
    if (e && e->prof_on) e->mtp_prof.commit += xellm_prof_now() - commit_start;
}

int xellm_gdn_verify_ensure(xellm_session *s, int n) {
    if (!s || s->n_gdn <= 0) return 0;
    xellm_engine *e = s->engine;
    if (e->gdn_verify_owner && e->gdn_verify_owner != s && e->gdn_verify_owner->gdn_verify_pending)
        xellm_gdn_verify_commit(e->gdn_verify_owner);
    const size_t gm = xellm_gdn_mat_bytes(s);
    if (gm > e->gdn_verify_bytes) {
        int is_gpu = 0;
        float *nb = xellm_gpu_alloc_host(gm, 4096, &is_gpu);
        if (!nb) return -1;
        xellm_gpu_free_host(e->gdn_verify, e->gdn_verify_is_gpu);
        e->gdn_verify = nb;
        e->gdn_verify_is_gpu = is_gpu;
        e->gdn_verify_bytes = gm;
    }
    if (n > e->gdn_log_cap) {
        const xellm_config *c = &e->model->cfg;
        int ncap = n < 16 ? 16 : n;
        size_t per_tok = (size_t)c->ssm_conv_channels + 2 * (size_t)c->ssm_dt_rank;
        float *nl = realloc(e->gdn_log, (size_t)s->n_gdn * (size_t)ncap * per_tok * sizeof(float));
        if (!nl) return -1;
        e->gdn_log = nl;
        e->gdn_log_cap = ncap;
    }
    return 0;
}
