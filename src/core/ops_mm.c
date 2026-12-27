#include "ops_simd.h"
#include "ops_mm_dispatch.h"
#include "arena.h"
#include <stdlib.h>
#include <string.h>

#define MAXK 32768     /* stack scratch bound for any activation row (checked in engine_new) */
#define TB 32          /* token tile in matmul */

typedef struct { xellm_fwd_ctx *fwd; void (*fn)(xellm_fwd_ctx *, int); } tok_job_ctx;
static void tj_tramp(void *c, int tid, int nt) {
    (void)tid; (void)nt;
    tok_job_ctx *j = c; int lo, hi;
    while (pool_next(j->fwd->engine->pool, j->fwd->n_tok, 2, &lo, &hi))
        for (int t = lo; t < hi; t++) j->fn(j->fwd, t);
}
void ops_run_tokens(xellm_fwd_ctx *f, void (*fn)(xellm_fwd_ctx *, int)) {
    if (f->n_tok < 4 || pool_size(f->engine->pool) == 1) { for (int t = 0; t < f->n_tok; t++) fn(f, t); return; }
    tok_job_ctx j = { f, fn };
    pool_run(f->engine->pool, tj_tramp, &j);
}

void ops_rmsnorm(const float *x, const float *w, float *y, int n, float eps) {
    rmsnorm(x, w, y, n, eps);
}

void ops_embed_raw_to(const xellm_model *m, const int32_t *tok, int n, float scale, float *dst_base, int ld) {
    const int E = m->cfg.n_embd;
    const size_t row_b = gguf_row_bytes(m->embd_type, E);
    for (int t = 0; t < n; t++) {
        float *dst = dst_base + (size_t)t * ld;
        const void *row = (const uint8_t *)m->embd + (size_t)tok[t] * row_b;
        quant_dequant_row(m->embd_type, row, dst, E);
        if (m->embd_had_sign)
            xellm_hadamard(dst, E, m->had_block, m->embd_had_sign, 1);
        if (scale > 0.0f && scale != 1.0f) {
            int i = 0;
#if defined(__AVX2__)
            __m256 vs = _mm256_set1_ps(scale);
            for (; i + 8 <= E; i += 8)
                _mm256_storeu_ps(dst + i, _mm256_mul_ps(_mm256_loadu_ps(dst + i), vs));
#endif
            for (; i < E; i++) dst[i] *= scale;
        }
    }
}

void ops_embed_to(const xellm_model *m, const int32_t *tok, int n, float scale, float *dst_base, int ld) {
    ops_embed_raw_to(m, tok, n, scale, dst_base, ld);
    if (m->tok_embd_norm) {
        const int E = m->cfg.n_embd;
        for (int t = 0; t < n; t++) {
            float *dst = dst_base + (size_t)t * ld;
            rmsnorm(dst, m->tok_embd_norm, dst, E, m->cfg.eps);
        }
    }
}

void ops_embed(xellm_fwd_ctx *f, const int32_t *tok) {
    ops_embed_to(f->model, tok, f->n_tok, f->cfg->embd_scale, f->engine->act_x, f->cfg->n_embd);
}

static void job_norm_quant(xellm_fwd_ctx *f, int t) {
    const int E = f->cfg->n_embd;
    const float *src = f->src + (size_t)t * f->ld_src, *w = f->weights;
    if (f->engine->fp16 || fw_had_block(f)) {
        rmsnorm(src, w, f->engine->act_f32_buf + (size_t)t * f->engine->maxk, E, f->cfg->eps);
    } else {
        block_q8 *yb = f->engine->act_q8 + (size_t)t * f->qstride;
#if defined(__AVX2__)
        float s = 1.0f / sqrtf(sumsq(src, E) / (float)E + f->cfg->eps);
        __m256 vs = _mm256_set1_ps(s);
        for (int b = 0; b < E / QK; b++) {
            const float *px = src + b * QK, *pw = w + b * QK;
            __m256 v0 = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(px),      vs), _mm256_loadu_ps(pw));
            __m256 v1 = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(px + 8),  vs), _mm256_loadu_ps(pw + 8));
            __m256 v2 = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(px + 16), vs), _mm256_loadu_ps(pw + 16));
            __m256 v3 = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(px + 24), vs), _mm256_loadu_ps(pw + 24));
            quantize_4ymm_q8(v0, v1, v2, v3, &yb[b]);
        }
#else
        float buf[MAXK];
        rmsnorm(src, w, buf, E, f->cfg->eps);
        quantize_q8(buf, yb, E);
#endif
    }
}
void ops_norm_quant(xellm_fwd_ctx *f, const float *src, int ld, const float *w) {
    xellm_engine *e = f->engine;
    if (gpu_pipeline_active(f)) {
        if (xellm_gpu_rmsnorm_quant(e->gpu, src, ld, w, e->act_q8, f->cfg->n_embd / QK, f->n_tok, f->cfg->n_embd, f->cfg->eps) == 0) {
            f->qstride = f->cfg->n_embd / QK;
            return;
        }
        xellm_gpu_sync(e->gpu);
    }
    f->src = src; f->ld_src = ld; f->weights = w; f->qstride = f->cfg->n_embd / QK;
    run_tokens(f, job_norm_quant);
}

static void job_quant(xellm_fwd_ctx *f, int t) {
    if (f->engine->fp16 || fw_had_block(f)) {
        memcpy(f->engine->act_f32_buf + (size_t)t * f->engine->maxk, f->src + (size_t)t * f->ld_src, sizeof(float) * (size_t)f->k_dim);
    } else {
        quantize_q8(f->src + (size_t)t * f->ld_src, f->engine->act_q8 + (size_t)t * f->qstride, f->k_dim);
    }
}
static inline void q4_pack_ha_f16_row(const float *sp, uint16_t *dp, int k) {
    int i = 0;
#if defined(__F16C__) && defined(__AVX2__)
    for (; i + 8 <= k; i += 8) {
        _mm_storeu_si128((__m128i *)(dp + i),
                         _mm256_cvtps_ph(_mm256_loadu_ps(sp + i), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    }
#endif
    for (; i < k; i++) dp[i] = lf_f32_to_f16(sp[i]);
}

static void job_q4_pack_ha_f16(xellm_fwd_ctx *f, int t) {
    q4_pack_ha_f16_row(f->src + (size_t)t * f->ld_src, (uint16_t *)f->engine->act_f16_buf + (size_t)t * f->k_dim, f->k_dim);
}

static void q4_pack_ha_f16(const float *src, int ld, int n, int k, uint16_t *dst) {
    for (int t = 0; t < n; t++)
        q4_pack_ha_f16_row(src + (size_t)t * ld, dst + (size_t)t * k, k);
}

static void q4_ha_to_qa(xellm_engine *e, int n, int k, int *qstride_out) {
    const int qs = k / QK;
    float tmp[4096];
    for (int t = 0; t < n; t++) {
        const uint16_t *hp = (const uint16_t *)e->act_f16_buf + (size_t)t * k;
        for (int i = 0; i < k; i += 4096) {
            int chunk = k - i < 4096 ? k - i : 4096;
            for (int j = 0; j < chunk; j++) tmp[j] = lf_f16_to_f32(hp[i + j]);
            quantize_q8(tmp, e->act_q8 + (size_t)t * qs + (size_t)(i / QK), chunk);
        }
    }
    *qstride_out = qs;
}

void ops_quant(xellm_fwd_ctx *f, const float *src, int ld, int k) {
    xellm_engine *e = f->engine;
    if (q4_gpu_f16_active(f) && e->ha_is_gpu) {
        if (f->n_tok >= 8 && k >= 1024) {
            f->src = src; f->ld_src = ld; f->k_dim = k;
            run_tokens(f, job_q4_pack_ha_f16);
        } else {
            q4_pack_ha_f16(src, ld, f->n_tok, k, (uint16_t *)e->act_f16_buf);
        }
        f->ha_ready = 1;
        f->ha_ld = k;
        f->qstride = k / QK;
        return;
    }
    f->ha_ready = 0;
    if (gpu_pipeline_active(f)) {
        if (xellm_gpu_quant(e->gpu, src, ld, e->act_q8, k / QK, f->n_tok, k) == 0) {
            f->qstride = k / QK;
            return;
        }
        xellm_gpu_sync(e->gpu);
    }
    f->src = src; f->ld_src = ld; f->k_dim = k; f->qstride = k / QK;
    run_tokens(f, job_quant);
}

static void job_postnorm_res(xellm_fwd_ctx *f, int t) {
    const int E = f->cfg->n_embd;
    const float *src = f->src + (size_t)t * f->ld_src, *w = f->weights;
    float *x = f->engine->act_x + (size_t)t * E;
    const float os = f->scale;
    if (!w) {
        int i = 0;
#if defined(__AVX2__)
        if (os == 1.0f) {
            for (; i + 8 <= E; i += 8)
                _mm256_storeu_ps(x + i, _mm256_add_ps(_mm256_loadu_ps(x + i), _mm256_loadu_ps(src + i)));
        } else {
            __m256 vos = _mm256_set1_ps(os);
            for (; i + 8 <= E; i += 8)
                _mm256_storeu_ps(x + i, _mm256_mul_ps(_mm256_add_ps(_mm256_loadu_ps(x + i), _mm256_loadu_ps(src + i)), vos));
        }
#endif
        if (os == 1.0f) { for (; i < E; i++) x[i] += src[i]; }
        else             { for (; i < E; i++) x[i] = (x[i] + src[i]) * os; }
        return;
    }
    float s = 1.0f / sqrtf(sumsq(src, E) / (float)E + f->cfg->eps);
    int i = 0;
#if defined(__AVX2__)
    __m256 vs = _mm256_set1_ps(s);
    if (os == 1.0f) {
        for (; i + 8 <= E; i += 8) {
            __m256 vn = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(src + i), vs), _mm256_loadu_ps(w + i));
            _mm256_storeu_ps(x + i, _mm256_add_ps(_mm256_loadu_ps(x + i), vn));
        }
    } else {
        __m256 vos = _mm256_set1_ps(os);
        for (; i + 8 <= E; i += 8) {
            __m256 vn = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(src + i), vs), _mm256_loadu_ps(w + i));
            _mm256_storeu_ps(x + i, _mm256_mul_ps(_mm256_add_ps(_mm256_loadu_ps(x + i), vn), vos));
        }
    }
#endif
    if (os == 1.0f) {
        for (; i < E; i++) x[i] += (src[i] * s) * w[i];
    } else {
        for (; i < E; i++) x[i] = (x[i] + (src[i] * s) * w[i]) * os;
    }
}
void ops_postnorm_res_scale(xellm_fwd_ctx *f, const float *src, int ld, const float *w, float scale) {
    xellm_engine *e = f->engine;
    if (gpu_pipeline_active(f)) {
        if (xellm_gpu_postnorm_res_scale(e->gpu, e->act_x, f->cfg->n_embd, src, ld, w, f->n_tok, f->cfg->n_embd, f->cfg->eps, scale) == 0) {
            return;
        }
        xellm_gpu_sync(e->gpu);
    }
    f->src = src; f->ld_src = ld; f->weights = w; f->scale = scale; run_tokens(f, job_postnorm_res);
}
void ops_postnorm_res(xellm_fwd_ctx *f, const float *src, int ld, const float *w) {
    ops_postnorm_res_scale(f, src, ld, w, 1.0f);
}

static void job_act_mul_quant(xellm_fwd_ctx *f, int t) {
    const int FF = f->cfg->n_ff, is_gelu = (f->k_dim == XELLM_ACT_GELU_TANH);
    const float *g = f->src + (size_t)t * f->ld_src, *u = f->src2 + (size_t)t * f->ld_src;
    if (f->engine->fp16 || fw_had_block(f)) {
        float *dst = f->engine->act_f32_buf + (size_t)t * f->engine->maxk;
        int i = 0;
#if defined(__AVX2__)
        if (is_gelu) {
            for (; i + 8 <= FF; i += 8)
                _mm256_storeu_ps(dst + i, _mm256_mul_ps(gelu256_ps(_mm256_loadu_ps(g + i)), _mm256_loadu_ps(u + i)));
        } else {
            for (; i + 8 <= FF; i += 8)
                _mm256_storeu_ps(dst + i, _mm256_mul_ps(silu256_ps(_mm256_loadu_ps(g + i)), _mm256_loadu_ps(u + i)));
        }
#endif
        for (; i < FF; i++) dst[i] = (is_gelu ? gelu_tanh(g[i]) : silu(g[i])) * u[i];
    } else {
        block_q8 *yb = f->engine->act_q8 + (size_t)t * f->qstride;
#if defined(__AVX2__)
        if (is_gelu) {
            for (int b = 0; b < FF / QK; b++) {
                const float *pg = g + b * QK, *pu = u + b * QK;
                __m256 v0 = _mm256_mul_ps(gelu256_ps(_mm256_loadu_ps(pg)),      _mm256_loadu_ps(pu));
                __m256 v1 = _mm256_mul_ps(gelu256_ps(_mm256_loadu_ps(pg + 8)),  _mm256_loadu_ps(pu + 8));
                __m256 v2 = _mm256_mul_ps(gelu256_ps(_mm256_loadu_ps(pg + 16)), _mm256_loadu_ps(pu + 16));
                __m256 v3 = _mm256_mul_ps(gelu256_ps(_mm256_loadu_ps(pg + 24)), _mm256_loadu_ps(pu + 24));
                quantize_4ymm_q8(v0, v1, v2, v3, &yb[b]);
            }
        } else {
            for (int b = 0; b < FF / QK; b++) {
                const float *pg = g + b * QK, *pu = u + b * QK;
                __m256 v0 = _mm256_mul_ps(silu256_ps(_mm256_loadu_ps(pg)),      _mm256_loadu_ps(pu));
                __m256 v1 = _mm256_mul_ps(silu256_ps(_mm256_loadu_ps(pg + 8)),  _mm256_loadu_ps(pu + 8));
                __m256 v2 = _mm256_mul_ps(silu256_ps(_mm256_loadu_ps(pg + 16)), _mm256_loadu_ps(pu + 16));
                __m256 v3 = _mm256_mul_ps(silu256_ps(_mm256_loadu_ps(pg + 24)), _mm256_loadu_ps(pu + 24));
                quantize_4ymm_q8(v0, v1, v2, v3, &yb[b]);
            }
        }
#else
        float buf[MAXK];
        for (int i = 0; i < FF; i++) buf[i] = (is_gelu ? gelu_tanh(g[i]) : silu(g[i])) * u[i];
        quantize_q8(buf, yb, FF);
#endif
    }
}
void ops_act_mul_quant(xellm_fwd_ctx *f, const float *g, const float *u, int ld, xellm_act act) {
    xellm_engine *e = f->engine;
    if (q4_gpu_f16_active(f) && e->ha_is_gpu) {
        const int FF = f->cfg->n_ff;
        const int is_gelu = (act == XELLM_ACT_GELU_TANH);
        uint16_t *dst = (uint16_t *)e->act_f16_buf;
        for (int t = 0; t < f->n_tok; t++) {
            const float *gp = g + (size_t)t * ld;
            const float *up = u + (size_t)t * ld;
            uint16_t *dp = dst + (size_t)t * FF;
            for (int i = 0; i < FF; i++) {
                float v = (is_gelu ? gelu_tanh(gp[i]) : silu(gp[i])) * up[i];
                dp[i] = lf_f32_to_f16(v);
            }
        }
        f->ha_ready = 1;
        f->ha_ld = FF;
        f->qstride = FF / QK;
        return;
    }
    f->ha_ready = 0;
    if (gpu_pipeline_active(f)) {
        if (xellm_gpu_act_mul_quant(e->gpu, g, ld, u, ld, e->act_q8, f->cfg->n_ff / QK, f->n_tok, f->cfg->n_ff, (int)act) == 0) {
            f->qstride = f->cfg->n_ff / QK;
            return;
        }
        xellm_gpu_sync(e->gpu);
    }
    f->src = g; f->src2 = u; f->ld_src = ld; f->k_dim = (int)act; f->qstride = f->cfg->n_ff / QK;
    run_tokens(f, job_act_mul_quant);
}
void ops_silu_mul_quant(xellm_fwd_ctx *f, const float *g, const float *u, int ld) {
    ops_act_mul_quant(f, g, u, ld, XELLM_ACT_SILU);
}

/* ---------- matmul: Y[t][row] = dot(W[row], qa[t]) for several weight matrices sharing qa ---------- */
typedef struct { xellm_fwd_ctx *fwd; const mm_task *tasks; int n_tasks, total; const float *input; } mm_job_ctx;

static inline float mm_dot_unrepacked_q8(const qmat *m, int row, int nb, const block_q8 *aq) {
    float tmp[4096];
    const size_t rb = gguf_row_bytes(m->type, nb * QK);
    quant_dequant_row(m->type, (const uint8_t *)m->w + (size_t)row * rb, tmp, nb * QK);
    float s = 0.0f;
    for (int b = 0; b < nb; b++) {
        float bd = 0.0f;
        for (int i = 0; i < QK; i++) bd += tmp[b * QK + i] * aq[b].qs[i];
        s += bd * aq[b].d;
    }
    return s;
}

static inline void mm_dot_f32_4(const qmat *m, int row, int nb, const float *a, float o[4]) {
    switch (m->type) {
    case GT_Q8_0:   dot4_q8_0_f32(nb, (const block_q8_0 *)m->w + (size_t)row * nb, nb, a, o); break;
    case GT_BF16:   dot4_bf16_f32(nb * QK, (const uint16_t *)m->w + (size_t)row * (nb * QK), nb * QK, a, o); break;
    case GT_Q4_1:   dot4_q4_1_f32(nb, (const block_q4_1 *)m->w + (size_t)row * nb, nb, a, o); break;
    case GT_Q4_K:   dot4_q4_K_f32(nb, (const block_q4_K *)m->w + (size_t)row * (nb / 8), nb, a, o); break;
    case GT_Q5_K:   dot4_q5_K_f32(nb, (const block_q5_K *)m->w + (size_t)row * (nb / 8), nb, a, o); break;
    case GT_Q6_K: {
        float tmp[4096];
        const size_t rb = gguf_row_bytes(GT_Q6_K, nb * QK);
        for (int k = 0; k < 4; k++) {
            dequant_row_q6_K((const block_q6_K *)((const uint8_t *)m->w + (size_t)(row + k) * rb), tmp, nb * QK);
            float s = 0.0f;
            for (int i = 0; i < nb * QK; i++) s += tmp[i] * a[i];
            o[k] = s;
        }
        break;
    }
    case GT_IQ4_NL: dot4_iq4_nl_f32(nb, (const block_iq4_nl *)m->w + (size_t)row * nb, nb, a, o); break;
    case GT_IQ4_XS: dot4_iq4_xs_f32(nb, (const block_iq4_xs *)m->w + (size_t)row * (nb / 8), nb, a, o); break;
    case GT_NVFP4:  dot4_nvfp4_f32(nb / 2, (const block_nvfp4 *)m->w + (size_t)row * (nb / 2), nb / 2, a, o); break;
    default:        dot4_q4_0_f32(nb, (const block_q4_0 *)m->w + (size_t)row * nb, nb, a, o); break;
    }
}

static inline float mm_dot_f32_1(const qmat *m, int row, int nb, const float *a) {
    switch (m->type) {
    case GT_Q8_0:   return dot_q8_0_f32(nb, (const block_q8_0 *)m->w + (size_t)row * nb, a);
    case GT_BF16:   return dot_bf16_f32(nb * QK, (const uint16_t *)m->w + (size_t)row * (nb * QK), a);
    case GT_Q4_1:   return dot_q4_1_f32(nb, (const block_q4_1 *)m->w + (size_t)row * nb, a);
    case GT_Q4_K:   return dot_q4_K_f32(nb, (const block_q4_K *)m->w + (size_t)row * (nb / 8), a);
    case GT_Q5_K:   return dot_q5_K_f32(nb, (const block_q5_K *)m->w + (size_t)row * (nb / 8), a);
    case GT_Q6_K: {
        float tmp[4096];
        const size_t rb = gguf_row_bytes(GT_Q6_K, nb * QK);
        dequant_row_q6_K((const block_q6_K *)((const uint8_t *)m->w + (size_t)row * rb), tmp, nb * QK);
        float s = 0.0f;
        for (int i = 0; i < nb * QK; i++) s += tmp[i] * a[i];
        return s;
    }
    case GT_IQ4_NL: return dot_iq4_nl_f32(nb, (const block_iq4_nl *)m->w + (size_t)row * nb, a);
    case GT_IQ4_XS: return dot_iq4_xs_f32(nb, (const block_iq4_xs *)m->w + (size_t)row * (nb / 8), a);
    case GT_NVFP4:  return dot_nvfp4_f32(nb / 2, (const block_nvfp4 *)m->w + (size_t)row * (nb / 2), a);
    default:        return dot_q4_0_f32(nb, (const block_q4_0 *)m->w + (size_t)row * nb, a);
    }
}

static inline int mm_repack_tile_tg(const xellm_engine *e, int type, int nb, size_t qs_step, size_t d_step,
                                      const uint8_t *qs, const uint16_t *d, const block_q8 *aq,
                                      int row, int avail, float *y) {
    const int g = row >> 3;
    const uint8_t *wqs = qs + (size_t)g * qs_step;
    const uint16_t *wd = d + (size_t)g * d_step;
    if ((row & 7) == 0 && avail >= 16) {
        mm_dot16(e, type, nb, wqs, wd, wqs + qs_step, wd + d_step, aq, y);
        return 16;
    }
    if ((row & 7) == 0 && avail >= 8) {
        mm_dot8(e, type, nb, wqs, wd, aq, y);
        return 8;
    }
    int take = avail < 8 - (row & 7) ? avail : 8 - (row & 7);
    float o[8];
    mm_dot8(e, type, nb, wqs, wd, aq, o);
    memcpy(y, o + (row & 7), (size_t)take * sizeof(float));
    return take;
}

static inline int mm_repack_tile_pp(const xellm_engine *e, int type, int nb, size_t qs_step, size_t d_step,
                                      const uint8_t *qs, const uint16_t *d, const block_q8 *aq, int qstride,
                                      int nbt, int row, int avail, float *yt, int ld) {
    const int g = row >> 3;
    const uint8_t *wqs = qs + (size_t)g * qs_step;
    const uint16_t *wd = d + (size_t)g * d_step;
    if ((row & 7) == 0 && avail >= 16) {
        mm_gemm16(e, type, nb, wqs, wd, wqs + qs_step, wd + d_step, aq, qstride, nbt, yt, ld);
        return 16;
    }
    if ((row & 7) == 0 && avail >= 8) {
        mm_gemm8(e, type, nb, wqs, wd, aq, qstride, nbt, yt, ld, 0, 8);
        return 8;
    }
    int take = avail < 8 - (row & 7) ? avail : 8 - (row & 7);
    mm_gemm8(e, type, nb, wqs, wd, aq, qstride, nbt, yt, ld, row & 7, take);
    return take;
}

static void mm_job(void *c, int tid, int nth) {
    (void)tid; (void)nth;
    mm_job_ctx *j = c; xellm_fwd_ctx *f = j->fwd; xellm_engine *e = f->engine;
    const int is_tg = (f->n_tok == 1);
    const int max_g = 64, min_g = 16;
    int use_f32 = e->fp16;
    int lo, hi;
    while (pool_next_guided(e->pool, j->total, max_g, min_g, &lo, &hi)) {
        if (f->session && f->session->abort_flag && *f->session->abort_flag >= 2) break;
        if (use_f32) {
            for (int tb = 0; tb < f->n_tok; tb += TB) {
                int nbt = f->n_tok - tb < TB ? f->n_tok - tb : TB;
                int base = 0, ti = 0;
                for (int r = lo; r < hi;) {
                    while (r >= base + j->tasks[ti].m->out) { base += j->tasks[ti].m->out; ti++; }
                    const mm_task *tk = &j->tasks[ti]; int row = r - base, nb = tk->m->in / QK;
                    int avail = tk->m->out - row; if (hi - r < avail) avail = hi - r;
                    if (tk->m->type == GT_PTQ1_0) {
                        const block_ptq1_0 *wr = (const block_ptq1_0 *)tk->m->w +
                                                (size_t)row * (tk->m->in / QK_PTQ1_0);
                        for (int t = 0; t < nbt; t++)
                            tk->y[(size_t)(tb + t) * tk->ld + row] =
                                dot_ptq1_0_f32(tk->m->in / QK_PTQ1_0, wr,
                                              j->input + (size_t)(tb + t) * e->maxk);
                        r++;
                    } else if (avail >= 4) {
                        for (int t = 0; t < nbt; t++) {
                            float o[4];
                            mm_dot_f32_4(tk->m, row, nb, j->input + (size_t)(tb + t) * e->maxk, o);
                            float *y = tk->y + (size_t)(tb + t) * tk->ld + row;
                            y[0] = o[0]; y[1] = o[1]; y[2] = o[2]; y[3] = o[3];
                        }
                        r += 4;
                    } else {
                        for (int t = 0; t < nbt; t++)
                            tk->y[(size_t)(tb + t) * tk->ld + row] =
                                mm_dot_f32_1(tk->m, row, nb, j->input + (size_t)(tb + t) * e->maxk);
                        r += 1;
                    }
                }
            }
        } else if (is_tg) {
            int base = 0, ti = 0;
            for (int r = lo; r < hi;) {
                while (r >= base + j->tasks[ti].m->out) { base += j->tasks[ti].m->out; ti++; }
                const mm_task *tk = &j->tasks[ti]; int row = r - base, nb = tk->m->in / QK;
                int avail = tk->m->out - row; if (hi - r < avail) avail = hi - r;
                if (!tk->m->qs || !tk->m->d) {
                    tk->y[row] = mm_dot_unrepacked_q8(tk->m, row, nb, e->act_q8);
                    r += 1;
                    continue;
                }
                size_t qs_step, d_step;
                mm_repack_steps(tk->m->type, nb, &qs_step, &d_step);
                r += mm_repack_tile_tg(e, tk->m->type, nb, qs_step, d_step,
                                       tk->m->qs, tk->m->d, e->act_q8, row, avail, tk->y + row);
            }
        } else {
            for (int tb = 0; tb < f->n_tok; tb += 32) {
                int nbt = f->n_tok - tb < 32 ? f->n_tok - tb : 32;
                const block_q8 *aq = e->act_q8 + (size_t)tb * f->qstride;
                int base = 0, ti = 0;
                for (int r = lo; r < hi;) {
                    while (r >= base + j->tasks[ti].m->out) { base += j->tasks[ti].m->out; ti++; }
                    const mm_task *tk = &j->tasks[ti]; int row = r - base, nb = tk->m->in / QK;
                    int avail = tk->m->out - row; if (hi - r < avail) avail = hi - r;
                    if (!tk->m->qs || !tk->m->d) {
                        for (int t = 0; t < nbt; t++)
                            tk->y[(size_t)(tb + t) * tk->ld + row] = mm_dot_unrepacked_q8(tk->m, row, nb, aq + (size_t)t * f->qstride);
                        r += 1;
                        continue;
                    }
                    size_t qs_step, d_step;
                    mm_repack_steps(tk->m->type, nb, &qs_step, &d_step);
                    r += mm_repack_tile_pp(e, tk->m->type, nb, qs_step, d_step,
                                           tk->m->qs, tk->m->d, aq, f->qstride, nbt,
                                           row, avail, tk->y + (size_t)tb * tk->ld + row, tk->ld);
                }
            }
        }
    }
}
static inline int mm_task_grouped(const xellm_fwd_ctx *f, const qmat *m) {
    return f->cfg && f->cfg->gdn_v_grouped && f->layer_w &&
           f->cfg->kind[f->layer] == L_GDN && m == &f->layer_w->out_proj;
}

typedef struct {
    xellm_fwd_ctx *fwd;
    const qmat *mat;
    int grouped;
    int do_quant;
} mm_prep_job;

static void mm_prep_tok(const mm_prep_job *j, int tok) {
    xellm_fwd_ctx *f = j->fwd;
    xellm_engine *e = f->engine;
    const qmat *m = j->mat;
    const float *src = e->act_f32_buf + (size_t)tok * e->maxk;
    if (m->had_block) {
        float *dst = e->had + (size_t)tok * e->maxk;
        if (j->grouped) {
            const int nk = f->cfg->ssm_n_group, nv = f->cfg->ssm_dt_rank;
            const int rep = nv / nk, hd = m->in / nv;
            /* Recurrence uses tiled heads; ssm_out was folded in grouped order. */
            for (int k = 0; k < nk; k++)
                for (int r = 0; r < rep; r++)
                    memcpy(dst + (size_t)(k * rep + r) * hd,
                           src + (size_t)(r * nk + k) * hd, (size_t)hd * sizeof(float));
        } else {
            memcpy(dst, src, (size_t)m->in * sizeof(float));
        }
        xellm_hadamard(dst, m->in, m->had_block, m->had_sign, 0);
        if (j->do_quant)
            quantize_q8(dst, e->act_q8 + (size_t)tok * f->qstride, m->in);
    } else if (j->do_quant) {
        quantize_q8(src, e->act_q8 + (size_t)tok * f->qstride, m->in);
    }
}

static void mm_prep_worker(void *ctx, int tid, int nth) {
    (void)tid; (void)nth;
    mm_prep_job *j = ctx;
    int lo, hi;
    while (pool_next(j->fwd->engine->pool, j->fwd->n_tok, 1, &lo, &hi))
        for (int tok = lo; tok < hi; tok++) mm_prep_tok(j, tok);
}

static double ops_profile_now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

void ops_mm(xellm_fwd_ctx *f, const mm_task *t, int nt) {
    xellm_engine *e = f->engine;
    if (fw_had_block(f)) {
        for (int i0 = 0; i0 < nt;) {
            const qmat *m = t[i0].m;
            const int grouped = mm_task_grouped(f, m);
            const int has_repack = (m->qs && m->d);
            int total = m->out;
            int i1 = i0 + 1;
            while (i1 < nt) {
                const qmat *m2 = t[i1].m;
                const int grouped2 = mm_task_grouped(f, m2);
                const int has_repack2 = (m2->qs && m2->d);
                if (m2->in != m->in || m2->had_block != m->had_block ||
                    m2->had_sign != m->had_sign || grouped2 != grouped ||
                    has_repack2 != has_repack)
                    break;
                total += m2->out;
                i1++;
            }
            int role = -1;
            if (e->prof_on && f->layer_w && f->n_tok >= 1 && f->n_tok <= 16) {
                if (m == &f->layer_w->ffn_gate || m == &f->layer_w->ffn_up) role = 0;
                if (m == &f->layer_w->ffn_down) role = 1;
                for (int i = i0; i < i1 && role >= 0; i++) {
                    const qmat *other = t[i].m;
                    if ((role == 0 && other != &f->layer_w->ffn_gate && other != &f->layer_w->ffn_up) ||
                        (role == 1 && other != &f->layer_w->ffn_down)) role = -1;
                }
            }
            double prep_start = role >= 0 ? ops_profile_now() : 0;
            const int do_quant = (!e->fp16 && has_repack);
            if (do_quant) f->qstride = m->in / QK;
            if (m->had_block || do_quant) {
                mm_prep_job pj = { f, m, grouped, do_quant };
                if (f->n_tok >= 2 && pool_size(e->pool) > 1)
                    pool_run(e->pool, mm_prep_worker, &pj);
                else
                    for (int tok = 0; tok < f->n_tok; tok++) mm_prep_tok(&pj, tok);
            }
            mm_job_ctx j = { f, t + i0, i1 - i0, total, m->had_block ? e->had : e->act_f32_buf };
            double gemm_start = role >= 0 ? ops_profile_now() : 0;
            pool_run(e->pool, mm_job, &j);
            if (role >= 0) {
                e->ffn_prof[role][f->n_tok].prep += gemm_start - prep_start;
                e->ffn_prof[role][f->n_tok].gemm += ops_profile_now() - gemm_start;
                e->ffn_prof[role][f->n_tok].calls++;
                e->ffn_prof[role][f->n_tok].matrices += i1 - i0;
                e->ffn_prof[role][f->n_tok].in = m->in;
                e->ffn_prof[role][f->n_tok].out = total;
                for (int i = i0; i < i1; i++) {
                    size_t qs_step, d_step;
                    mm_repack_steps(t[i].m->type, t[i].m->in / QK, &qs_step, &d_step);
                    e->ffn_prof[role][f->n_tok].weight_bytes += do_quant
                        ? (unsigned long long)((t[i].m->out + 7) / 8) * (qs_step + 2 * d_step)
                        : (unsigned long long)t[i].m->out * gguf_row_bytes(t[i].m->type, t[i].m->in);
                }
            }
            i0 = i1;
        }
        return;
    }
    if (q4_gpu_f16_active(f) && f->ha_ready) {
        if (xellm_gpu_mm_q_f16(e->gpu, t, nt, e->act_f16_buf, f->ha_ld, f->n_tok) == 0)
            return;
        xellm_gpu_sync(e->gpu);
        q4_ha_to_qa(e, f->n_tok, f->ha_ld, &f->qstride);
    }
    if (xellm_engine_gpu_active(e) && (e->gpu_mode == 2 || f->n_tok >= e->gpu_min_n)) {
        if (gpu_pipeline_active(f)) {
            if (xellm_gpu_mm_async(e->gpu, t, nt, e->act_q8, f->qstride, f->n_tok) == 0)
                return;
            xellm_gpu_sync(e->gpu);
        } else {
            if (xellm_gpu_mm(e->gpu, t, nt, e->act_q8, f->qstride, f->n_tok) == 0)
                return;
        }
    }
    mm_job_ctx j = { f, t, nt, 0, e->act_f32_buf };
    for (int i = 0; i < nt; i++) j.total += t[i].m->out;
    pool_run(e->pool, mm_job, &j);
}

/* One output block per worker claim keeps input qa read-only until all dots finish. */
typedef struct { xellm_fwd_ctx *fwd; const qmat *gate, *up; xellm_act act; block_q8 *out; } ffn_quant_job;
static void ffnq_job(void *ctx, int tid, int nth) {
    (void)tid; (void)nth;
    ffn_quant_job *j = ctx; xellm_engine *e = j->fwd->engine;
    int nb = j->gate->in / QK, lo, hi;
    size_t gqs, gd, uqs, ud;
    mm_repack_steps(j->gate->type, nb, &gqs, &gd);
    mm_repack_steps(j->up->type, nb, &uqs, &ud);
    while (pool_next_guided(e->pool, j->gate->out / QK, 4, 1, &lo, &hi)) {
        if (j->fwd->session && j->fwd->session->abort_flag && *j->fwd->session->abort_flag >= 2) break;
        for (int b = lo; b < hi; b++) {
            float g[QK], u[QK];
            for (int k = 0; k < 2; k++) {
                size_t group = (size_t)b * 4 + (size_t)k * 2;
                const uint8_t *gq = j->gate->qs + group * gqs, *uq = j->up->qs + group * uqs;
                const uint16_t *gw = j->gate->d + group * gd, *uw = j->up->d + group * ud;
                mm_dot16(e, j->gate->type, nb, gq, gw, gq + gqs, gw + gd, e->act_q8, g + k * 16);
                mm_dot16(e, j->up->type, nb, uq, uw, uq + uqs, uw + ud, e->act_q8, u + k * 16);
            }
#if defined(__AVX2__)
            __m256 v[4];
            for (int k = 0; k < 4; k++) {
                __m256 x = _mm256_loadu_ps(g + k * 8);
                x = j->act == XELLM_ACT_GELU_TANH ? gelu256_ps(x) : silu256_ps(x);
                v[k] = _mm256_mul_ps(x, _mm256_loadu_ps(u + k * 8));
            }
            quantize_4ymm_q8(v[0], v[1], v[2], v[3], j->out + b);
#else
            float v[QK];
            for (int k = 0; k < QK; k++) v[k] = (j->act == XELLM_ACT_GELU_TANH ? gelu_tanh(g[k]) : silu(g[k])) * u[k];
            quantize_q8(v, j->out + b, QK);
#endif
        }
    }
}
int ops_ffn_gate_up_quant(xellm_fwd_ctx *f, const qmat *gate, const qmat *up, xellm_act act, block_q8 *out) {
    xellm_engine *e = f->engine;
    if (f->n_tok != 1 || e->fp16 || !out || out == e->act_q8 ||
        fw_had_block(f) || gate->had_block || up->had_block ||
        (xellm_engine_gpu_active(e) && (e->gpu_mode == 2 || f->n_tok >= e->gpu_min_n)) ||
        (act != XELLM_ACT_GELU_TANH && act != XELLM_ACT_SILU) ||
        gate->in <= 0 || gate->in % QK || gate->in != up->in ||
        gate->out <= 0 || gate->out % QK || gate->out != up->out || gate->out != f->cfg->n_ff ||
        !gate->qs || !gate->d || !up->qs || !up->d) return -1;
    const int types[] = { GT_Q4_0, GT_Q4_1, GT_Q5_K, GT_Q8_0 };
    int gok = 0, uok = 0;
    for (unsigned i = 0; i < sizeof(types) / sizeof(types[0]); i++) {
        gok |= gate->type == types[i]; uok |= up->type == types[i];
    }
    if (!gok || !uok || ((gate->type == GT_Q5_K || up->type == GT_Q5_K) && gate->in % 256)) return -1;
    ffn_quant_job j = { f, gate, up, act, out };
    pool_run(e->pool, ffnq_job, &j);
    f->qstride = gate->out / QK;
    return 0;
}

/* ---------- output head (tied embedding or output.weight) ---------- */
typedef struct { xellm_fwd_ctx *fwd; float *logits; int n_toks; const float *input; int input_stride; } head_job_ctx;
static void head_job(void *c, int tid, int nth) {
    (void)nth;
    head_job_ctx *j = c; xellm_engine *e = j->fwd->engine; const int V = j->fwd->cfg->n_vocab, E = j->fwd->cfg->n_embd, nbk = E / 256, nb = E / QK;
    float *row_tmp = e->tmp + (size_t)tid * E;
    int lo, hi;
    int n_toks = j->n_toks;
    const void *out_w = j->fwd->head_w ? j->fwd->head_w : (j->fwd->model->output_w ? j->fwd->model->output_w : j->fwd->model->embd);
    const int etype = j->fwd->head_w ? j->fwd->head_type : (j->fwd->model->output_w ? j->fwd->model->output_type : j->fwd->model->embd_type);
    const qmat *hqm = j->fwd->head_qm ? j->fwd->head_qm : (j->fwd->head_w ? NULL : &j->fwd->model->output_qm);
    const int use_qm = (!e->fp16 && hqm && hqm->qs && hqm->d && hqm->in == E && hqm->out >= V);
    const size_t row_b = gguf_row_bytes(etype, E);
    const float softcap = j->fwd->cfg->final_logit_softcap;
    const int max_g = use_qm ? 64 : 256;
    while (pool_next_guided(e->pool, V, max_g, 16, &lo, &hi)) {
        if (j->fwd->session && j->fwd->session->abort_flag && *j->fwd->session->abort_flag >= 2) break;
        if (use_qm) {
            size_t qs_step, d_step;
            mm_repack_steps(etype, nb, &qs_step, &d_step);
            if (n_toks == 1) {
                const block_q8 *aq = (const block_q8 *)e->head_q8;
                for (int r = lo; r < hi;)
                    r += mm_repack_tile_tg(e, etype, nb, qs_step, d_step,
                                           hqm->qs, hqm->d, aq, r, hi - r, j->logits + r);
            } else {
                for (int tb = 0; tb < n_toks; tb += 32) {
                    int nbt = n_toks - tb < 32 ? n_toks - tb : 32;
                    const block_q8 *aq = (const block_q8 *)e->head_q8 + (size_t)tb * nb;
                    for (int r = lo; r < hi;)
                        r += mm_repack_tile_pp(e, etype, nb, qs_step, d_step,
                                               hqm->qs, hqm->d, aq, nb, nbt,
                                               r, hi - r, j->logits + (size_t)tb * V + r, V);
                }
            }
        } else if (etype == GT_PTQ1_0) {
            for (int r = lo; r < hi; r++) {
                const block_ptq1_0 *row = (const block_ptq1_0 *)((const uint8_t *)out_w + (size_t)r * row_b);
                for (int t = 0; t < n_toks; t++)
                    j->logits[(size_t)t * V + r] = dot_ptq1_0_f32(E / QK_PTQ1_0, row,
                        j->input + (size_t)t * j->input_stride);
            }
        } else if (e->fp16 || (etype != GT_Q8_0 && etype != GT_Q4_0 && etype != GT_Q6_K && etype != GT_IQ4_NL && etype != GT_NVFP4)) {
            for (int r = lo; r < hi; r++) {
                const void *row = (const uint8_t *)out_w + (size_t)r * row_b;
                quant_dequant_row(etype, row, row_tmp, E);
                for (int t = 0; t < n_toks; t++)
                    j->logits[(size_t)t * V + r] = dot_f32(row_tmp, j->input + (size_t)t * j->input_stride, E);
            }
        } else if (etype == GT_IQ4_NL) {
            int r = lo;
            if (n_toks >= 2 && n_toks <= 6) {
                for (; r + 2 <= hi; r += 2) {
                    const block_iq4_nl *wr = (const block_iq4_nl *)out_w + (size_t)r * nb;
                    float o[6][2];
                    dot2xN_iq4_nl_q8(nb, wr, nb, (const block_q8 *)e->head_q8, nb, n_toks, o);
                    for (int k = 0; k < n_toks; k++) {
                        float *dst = j->logits + (size_t)k * V + r;
                        dst[0] = o[k][0];
                        dst[1] = o[k][1];
                    }
                }
            } else {
                for (; r + 4 <= hi; r += 4) {
                    const block_iq4_nl *wr = (const block_iq4_nl *)out_w + (size_t)r * nb;
                    for (int t = 0; t < n_toks; t++) {
                        float o[4];
                        dot4_iq4_nl_q8(nb, wr, nb, (const block_q8 *)e->head_q8 + (size_t)t * nb, o);
                        for (int k = 0; k < 4; k++) j->logits[(size_t)t * V + r + k] = o[k];
                    }
                }
            }
            for (; r < hi; r++) {
                const block_iq4_nl *wr = (const block_iq4_nl *)out_w + (size_t)r * nb;
                for (int t = 0; t < n_toks; t++)
                    j->logits[(size_t)t * V + r] = dot_iq4_nl_q8(nb, wr, (const block_q8 *)e->head_q8 + (size_t)t * nb);
            }
        } else if (etype == GT_NVFP4) {
            const int nb64 = E / QK_NVFP4;
            int r = lo;
            if (n_toks >= 2 && n_toks <= 6) {
                for (; r + 2 <= hi; r += 2) {
                    const block_nvfp4 *wr = (const block_nvfp4 *)out_w + (size_t)r * nb64;
                    float o[6][2];
                    dot2xN_nvfp4_q8(nb64, wr, nb64, (const block_q8 *)e->head_q8, nb, n_toks, o);
                    for (int k = 0; k < n_toks; k++) {
                        float *dst = j->logits + (size_t)k * V + r;
                        dst[0] = o[k][0];
                        dst[1] = o[k][1];
                    }
                }
            } else {
                for (; r + 4 <= hi; r += 4) {
                    const block_nvfp4 *wr = (const block_nvfp4 *)out_w + (size_t)r * nb64;
                    for (int t = 0; t < n_toks; t++) {
                        float o[4];
                        dot4_nvfp4_q8(nb64, wr, nb64, (const block_q8 *)e->head_q8 + (size_t)t * nb, o);
                        for (int k = 0; k < 4; k++) j->logits[(size_t)t * V + r + k] = o[k];
                    }
                }
            }
            for (; r < hi; r++) {
                const block_nvfp4 *wr = (const block_nvfp4 *)out_w + (size_t)r * nb64;
                for (int t = 0; t < n_toks; t++)
                    j->logits[(size_t)t * V + r] = dot_nvfp4_q8(nb64, wr, (const block_q8 *)e->head_q8 + (size_t)t * nb);
            }
        } else if (etype == GT_Q8_0) {
            for (int r = lo; r < hi; r++) {
                const block_q8_0 *wr = (const block_q8_0 *)out_w + (size_t)r * nb;
                for (int t = 0; t < n_toks; t++)
                    j->logits[(size_t)t * V + r] = dot_q8_0_q8(nb, wr, (const block_q8 *)e->head_q8 + (size_t)t * nb);
            }
        } else if (etype == GT_Q4_0) {
            int r = lo;
            if (n_toks >= 2 && n_toks <= 6) {
                for (; r + 2 <= hi; r += 2) {
                    const block_q4_0 *wr = (const block_q4_0 *)out_w + (size_t)r * nb;
                    float o[6][2];
                    e->dot2xN(nb, wr, nb, (const block_q8 *)e->head_q8, nb, n_toks, o);
                    for (int k = 0; k < n_toks; k++) {
                        float *dst = j->logits + (size_t)k * V + r;
                        dst[0] = o[k][0];
                        dst[1] = o[k][1];
                    }
                }
            } else {
                for (; r + 4 <= hi; r += 4) {
                    const block_q4_0 *wr = (const block_q4_0 *)out_w + (size_t)r * nb;
                    int t = 0;
                    for (; t + 4 <= n_toks; t += 4) {
                        const block_q8 *hq_t = (const block_q8 *)e->head_q8 + (size_t)t * nb;
                        float o0[4][2], o1[4][2];
                        e->dot2x4(nb, wr,          nb, hq_t, nb, o0);
                        e->dot2x4(nb, wr + 2 * nb, nb, hq_t, nb, o1);
                        for (int k = 0; k < 4; k++) {
                            float *dst = j->logits + (size_t)(t + k) * V + r;
                            dst[0] = o0[k][0]; dst[1] = o0[k][1];
                            dst[2] = o1[k][0]; dst[3] = o1[k][1];
                        }
                    }
                    if (n_toks - t >= 2) {
                        int rem = n_toks - t; /* 2 or 3 */
                        const block_q8 *hq_t = (const block_q8 *)e->head_q8 + (size_t)t * nb;
                        float o0[3][2], o1[3][2];
                        e->dot2xN(nb, wr,          nb, hq_t, nb, rem, o0);
                        e->dot2xN(nb, wr + 2 * nb, nb, hq_t, nb, rem, o1);
                        for (int k = 0; k < rem; k++) {
                            float *dst = j->logits + (size_t)(t + k) * V + r;
                            dst[0] = o0[k][0]; dst[1] = o0[k][1];
                            dst[2] = o1[k][0]; dst[3] = o1[k][1];
                        }
                        t += rem;
                    }
                    for (; t < n_toks; t++) {
                        float o[4];
                        e->dot4(nb, wr, nb, (const block_q8 *)e->head_q8 + (size_t)t * nb, o);
                        for (int k = 0; k < 4; k++) j->logits[(size_t)t * V + r + k] = o[k];
                    }
                }
            }
            for (; r < hi; r++) {
                const block_q4_0 *wr = (const block_q4_0 *)out_w + (size_t)r * nb;
                for (int t = 0; t < n_toks; t++)
                    j->logits[(size_t)t * V + r] = e->dot(nb, wr, (const block_q8 *)e->head_q8 + (size_t)t * nb);
            }
        } else {
            int r = lo;
            for (; r + 4 <= hi; r += 4) {
                const block_q6_K *wr = (const block_q6_K *)out_w + (size_t)r * nbk;
                for (int t = 0; t < n_toks; t++) {
                    float o[4];
                    dot4_q6_K_q8K(nbk, wr, nbk, (const block_q8K *)e->head_q8 + (size_t)t * nbk, o);
                    for (int k = 0; k < 4; k++) j->logits[(size_t)t * V + r + k] = o[k];
                }
            }
            for (; r < hi; r++) {
                const block_q6_K *wr = (const block_q6_K *)out_w + (size_t)r * nbk;
                for (int t = 0; t < n_toks; t++)
                    j->logits[(size_t)t * V + r] = dot_q6_K_q8K(nbk, wr, (const block_q8K *)e->head_q8 + (size_t)t * nbk);
            }
        }
        if (softcap > 0.0f) {
            const float inv_sc = 1.0f / softcap;
        #if defined(__AVX2__)
            const __m256 vsc = _mm256_set1_ps(softcap);
            const __m256 v_neg2_isc = _mm256_set1_ps(-2.0f * inv_sc);
            for (int t = 0; t < n_toks; t++) {
                float *row = j->logits + (size_t)t * V;
                int r = lo;
                for (; r + 8 <= hi; r += 8)
                    _mm256_storeu_ps(row + r, softcap256_ps(_mm256_loadu_ps(row + r), vsc, v_neg2_isc));
                for (; r < hi; r++) row[r] = softcap * tanhf(row[r] * inv_sc);
            }
        #else
            for (int t = 0; t < n_toks; t++) {
                float *row = j->logits + (size_t)t * V;
                for (int r = lo; r < hi; r++) row[r] = softcap * tanhf(row[r] * inv_sc);
            }
        #endif
        }
    }
}
static inline void head_quantize_row(int etype, int use_qm, const float *src, void *hq, int t, int nb, int nbk, int E) {
    if (etype == GT_PTQ1_0 || etype == GT_Q8_0 || etype == GT_Q4_0 ||
        etype == GT_Q4_1 || etype == GT_Q4_K || etype == GT_Q5_K ||
        etype == GT_IQ4_NL || etype == GT_IQ4_XS || etype == GT_NVFP4 ||
        (etype == GT_Q6_K && use_qm)) {
        quantize_q8(src, (block_q8 *)hq + (size_t)t * nb, E);
    } else if (etype == GT_Q6_K) {
        quantize_q8K(src, (block_q8K *)hq + (size_t)t * nbk, E);
    }
}

static int reserve_gpu_head_logits(xellm_engine *e, size_t count) {
    if (count <= e->head_logits_cap) return 1;
    if (count > SIZE_MAX / sizeof(float)) return 0;
    int is_gpu = 0;
    float *buf = xellm_gpu_alloc_host(count * sizeof(float), 4096, &is_gpu);
    if (!buf || !is_gpu) {
        xellm_gpu_free_host(buf, is_gpu);
        return 0;
    }
    xellm_gpu_free_host(e->head_logits, e->head_logits_is_gpu);
    e->head_logits = buf;
    e->head_logits_is_gpu = is_gpu;
    e->head_logits_cap = count;
    return 1;
}

void ops_head(xellm_fwd_ctx *f, float *logits) {
    const int E = f->cfg->n_embd, nbk = E / 256, nb = E / QK;
    const int etype = f->head_w ? f->head_type : (f->model->output_w ? f->model->output_type : f->model->embd_type);
    const float *norm_w = f->head_norm ? f->head_norm : f->model->out_norm;
    int n_toks = f->all_logits ? f->n_tok : 1;
    xellm_engine *e = f->engine;
    const qmat *qm = &f->model->output_qm;
    if (e->gpu_head && f->cfg->arch == ARCH_QWEN4EXP && f->n_tok == 1 && etype == GT_Q6_K &&
        !norm_w && !f->head_w && !f->head_qm && !qm->had_block && f->cfg->final_logit_softcap <= 0.0f &&
        xellm_engine_gpu_active(e) && e->hq_is_gpu && qm->qs && qm->d && qm->in == E && E % 256 == 0 &&
        qm->out == f->cfg->n_vocab && reserve_gpu_head_logits(e, (size_t)qm->out)) {
        const int timed = e->qwen4_head_timing;
        const double start = timed ? ops_profile_now() : 0;
        memcpy(e->hlast, e->act_x, (size_t)E * sizeof(float));
        quantize_q8(e->hlast, (block_q8 *)e->head_q8, E);
        const double packed = timed ? ops_profile_now() : 0;
        if (xellm_gpu_gemv_q6_k_q8(e->gpu, qm, e->head_q8, e->head_logits) == 0) {
            const double copy_start = timed ? ops_profile_now() : 0;
            memcpy(logits, e->head_logits, (size_t)qm->out * sizeof(float));
            if (timed)
                fprintf(stderr, "head host quant_ms=%.4f copy_ms=%.4f\n",
                        (packed - start) * 1e3, (ops_profile_now() - copy_start) * 1e3);
            return;
        }
    }
    if (f->cfg->arch == ARCH_QWEN4EXP && !norm_w && !qm->had_block && !f->head_w && !e->fp16 &&
        e->act_f16 && xellm_engine_gpu_active(e) && (e->gpu_mode == 2 || n_toks >= e->gpu_min_n) &&
        e->x_is_gpu && e->ha_is_gpu && f->model->repack_is_gpu && qm->qs && qm->d &&
        qm->in == E && qm->out == f->cfg->n_vocab) {
        const size_t count = (size_t)n_toks * f->cfg->n_vocab;
        if (reserve_gpu_head_logits(e, count)) {
            const float *x_src = f->all_logits ? e->act_x : (e->act_x + (size_t)(f->n_tok - 1) * E);
            q4_pack_ha_f16(x_src, E, n_toks, E, (uint16_t *)e->act_f16_buf);
            mm_task task = { qm, e->head_logits, f->cfg->n_vocab };
            if (xellm_gpu_mm_q_f16(e->gpu, &task, 1, e->act_f16_buf, E, n_toks) == 0) {
                if (f->cfg->final_logit_softcap > 0.0f) {
                    xellm_gpu_softcap(e->gpu, e->head_logits, n_toks, f->cfg->n_vocab, f->cfg->final_logit_softcap);
                    xellm_gpu_sync(e->gpu);
                }
                memcpy(logits, e->head_logits, count * sizeof(float));
                return;
            }
        }
    }
    if (e->gpu_head && !qm->had_block && f->all_logits && f->n_tok > 1 && !f->head_w && !e->fp16 &&
        e->act_f16 && etype == GT_Q6_K && xellm_engine_gpu_active(e) &&
        e->x_is_gpu && e->ha_is_gpu && f->model->repack_is_gpu && qm->qs && qm->d &&
        qm->in == E && qm->out == f->cfg->n_vocab && n_toks <= e->max_batch && E <= e->maxk) {
        const size_t count = (size_t)n_toks * f->cfg->n_vocab;
        if (reserve_gpu_head_logits(e, count)) {
            uint16_t *ha = (uint16_t *)e->act_f16_buf;
            for (int t = 0; t < n_toks; t++) {
                float *hl = e->hlast + (size_t)t * E;
                if (f->cfg->arch == ARCH_QWEN4EXP && !norm_w)
                    memcpy(hl, e->act_x + (size_t)t * E, (size_t)E * sizeof(float));
                else
                    rmsnorm(e->act_x + (size_t)t * E, norm_w, hl, E, f->cfg->eps);
                q4_pack_ha_f16(hl, E, 1, E, ha + (size_t)t * E);
            }
            mm_task task = { qm, e->head_logits, f->cfg->n_vocab };
            if (xellm_gpu_mm_q_f16_async(e->gpu, &task, 1, e->act_f16_buf, E, n_toks) == 0 &&
                (f->cfg->final_logit_softcap <= 0.0f ||
                 xellm_gpu_softcap(e->gpu, e->head_logits, n_toks, f->cfg->n_vocab,
                                   f->cfg->final_logit_softcap) == 0) &&
                xellm_gpu_sync(e->gpu) == 0) {
                memcpy(logits, e->head_logits, count * sizeof(float));
                return;
            }
        }
    }
    if (e->gpu_head && !qm->had_block && f->all_logits && f->n_tok > 1 && !f->head_w && !e->fp16 &&
        xellm_engine_gpu_active(e) && (e->gpu_mode == 2 || f->n_tok >= e->gpu_min_n) &&
        e->x_is_gpu && e->hlast_is_gpu && e->hq_is_gpu && f->model->vec_is_gpu &&
        f->model->repack_is_gpu && qm->qs && qm->d && qm->in == E && qm->out == f->cfg->n_vocab &&
        (etype == GT_Q4_0 || etype == GT_Q4_1 || etype == GT_Q4_K || etype == GT_Q5_K || etype == GT_Q8_0)) {
        const size_t count = (size_t)n_toks * f->cfg->n_vocab;
        if (reserve_gpu_head_logits(e, count)) {
            mm_task task = { qm, e->head_logits, f->cfg->n_vocab };
            if (xellm_gpu_head_norm_quant(e->gpu, e->act_x, E, norm_w, e->head_q8, e->hlast,
                                       n_toks, E, f->cfg->eps) == 0 &&
                xellm_gpu_mm_async(e->gpu, &task, 1, e->head_q8, nb, n_toks) == 0 &&
                xellm_gpu_softcap(e->gpu, e->head_logits, n_toks, f->cfg->n_vocab,
                                f->cfg->final_logit_softcap) == 0 &&
                xellm_gpu_sync(e->gpu) == 0) {
                memcpy(logits, e->head_logits, count * sizeof(float));
                return;
            }
        }
    }
    /* The trunk or a failed head launch may still have queued work. */
    if (e->gpu_head && f->all_logits && xellm_engine_gpu_active(e) &&
        (e->gpu_mode == 2 || f->n_tok >= e->gpu_min_n)) xellm_gpu_sync(e->gpu);
    const qmat *hqm = f->head_qm ? f->head_qm : (f->head_w ? NULL : &f->model->output_qm);
    const int had_head = (hqm && hqm->had_block);
    const int use_qm = (!e->fp16 && hqm && hqm->qs && hqm->d && hqm->in == E && hqm->out >= f->cfg->n_vocab);
    for (int t = 0; t < n_toks; t++) {
        int src_tok = f->all_logits ? t : (f->n_tok - 1);
        float *hl = f->engine->hlast + (size_t)t * E;
        if (f->cfg->arch == ARCH_QWEN4EXP && !norm_w)
            memcpy(hl, f->engine->act_x + (size_t)src_tok * E, (size_t)E * sizeof(float));
        else
            rmsnorm(f->engine->act_x + (size_t)src_tok * E, norm_w, hl, E, f->cfg->eps);
        if (!f->engine->fp16 && !had_head)
            head_quantize_row(etype, use_qm, hl, f->engine->head_q8, t, nb, nbk, E);
    }
    const float *head_input = e->hlast;
    int head_stride = E;
    if (had_head) {
        for (int t = 0; t < n_toks; t++) {
            float *dst = e->had + (size_t)t * e->maxk;
            memcpy(dst, e->hlast + (size_t)t * E, (size_t)E * sizeof(float));
            xellm_hadamard(dst, E, hqm->had_block, hqm->had_sign, 0);
            if (!e->fp16)
                head_quantize_row(etype, use_qm, dst, e->head_q8, t, nb, nbk, E);
        }
        head_input = e->had; head_stride = e->maxk;
    }
    head_job_ctx j = { f, logits, n_toks, head_input, head_stride };
    pool_run(f->engine->pool, head_job, &j);
}

static void job_split_q_gate(xellm_fwd_ctx *f, int t) {
    const int H = f->cfg->n_head, D = xellm_layer_head_dim(f->cfg, f->layer);
    const float *sp = f->src + (size_t)t * 2 * H * D;
    float *dp = f->dst + (size_t)t * f->ld_dst;
    for (int h = 0; h < H; h++)
        memcpy(dp + (size_t)h * D, sp + (size_t)h * 2 * D, (size_t)D * sizeof(float));
}
void ops_split_q_gate(xellm_fwd_ctx *f, const float *src, float *dst, int ld_dst) {
    if (gpu_pipeline_active(f)) {
        const int H = f->cfg->n_head, D = xellm_layer_head_dim(f->cfg, f->layer);
        if (xellm_gpu_split_q_gate(f->engine->gpu, src, 2 * H * D, dst, ld_dst, f->n_tok, H, D) == 0) return;
    }
    f->src = src; f->dst = dst; f->ld_dst = ld_dst;
    run_tokens(f, job_split_q_gate);
}
