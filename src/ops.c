#include "engine_int.h"
#include <math.h>
#include <string.h>
#include <time.h>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

#define MAXK 32768     /* stack scratch bound for any activation row (checked in engine_new) */
#define TB 32          /* token tile in matmul */

/* ---------- small helpers ---------- */
#if defined(__AVX2__)
static inline float hsum256_ps(__m256 v) {
    __m128 l = _mm256_castps256_ps128(v), h = _mm256_extractf128_ps(v, 1);
    l = _mm_add_ps(l, h);
    l = _mm_add_ps(l, _mm_movehl_ps(l, l));
    l = _mm_add_ss(l, _mm_shuffle_ps(l, l, 1));
    return _mm_cvtss_f32(l);
}

static inline __m256 exp256_ps(__m256 x) {
    const __m256 vmin = _mm256_set1_ps(-87.33654475f);
    const __m256 vmax = _mm256_set1_ps(88.02969193f);
    __m256 xc = _mm256_min_ps(_mm256_max_ps(x, vmin), vmax);
    __m256 fx = _mm256_round_ps(_mm256_mul_ps(xc, _mm256_set1_ps(1.44269504088896341f)),
                                _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(fx, _mm256_set1_ps(0.693145751953125f), xc);
    r = _mm256_fnmadd_ps(fx, _mm256_set1_ps(1.428606765330187045e-6f), r);
    __m256 p = _mm256_set1_ps(1.9875691500e-4f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.3981999507e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.3334519073e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.1665795894e-2f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.6666665459e-1f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.0000001201e-1f));
    p = _mm256_fmadd_ps(p, _mm256_mul_ps(r, r), _mm256_add_ps(r, _mm256_set1_ps(1.0f)));
    __m256 pow2n = _mm256_castsi256_ps(_mm256_slli_epi32(
        _mm256_add_epi32(_mm256_cvtps_epi32(fx), _mm256_set1_epi32(127)), 23));
    __m256 res = _mm256_mul_ps(p, pow2n);
    res = _mm256_and_ps(res, _mm256_cmp_ps(x, vmin, _CMP_GE_OQ));
    return _mm256_blendv_ps(res, _mm256_set1_ps(INFINITY), _mm256_cmp_ps(x, vmax, _CMP_GT_OQ));
}

static inline __m256 silu256_ps(__m256 v) {
    __m256 neg = _mm256_xor_ps(v, _mm256_set1_ps(-0.0f));
    return _mm256_div_ps(v, _mm256_add_ps(_mm256_set1_ps(1.0f), exp256_ps(neg)));
}

static inline __m256 sigmoid256_ps(__m256 v) {
    __m256 neg = _mm256_xor_ps(v, _mm256_set1_ps(-0.0f));
    return _mm256_div_ps(_mm256_set1_ps(1.0f), _mm256_add_ps(_mm256_set1_ps(1.0f), exp256_ps(neg)));
}

static inline void quantize_4ymm_q8(__m256 v0, __m256 v1, __m256 v2, __m256 v3, block_q8 *yb) {
    const __m256 mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    __m256 m01 = _mm256_max_ps(_mm256_and_ps(v0, mask), _mm256_and_ps(v1, mask));
    __m256 m23 = _mm256_max_ps(_mm256_and_ps(v2, mask), _mm256_and_ps(v3, mask));
    __m256 m = _mm256_max_ps(m01, m23);
    __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
    m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
    m128 = _mm_max_ss(m128, _mm_shuffle_ps(m128, m128, 1));
    float amax = _mm_cvtss_f32(m128);
    float d = amax / 127.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
    yb->d = d;
    __m256 vid = _mm256_set1_ps(id);
    __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(v0, vid));
    __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(v1, vid));
    __m256i i2 = _mm256_cvtps_epi32(_mm256_mul_ps(v2, vid));
    __m256i i3 = _mm256_cvtps_epi32(_mm256_mul_ps(v3, vid));
    __m256i s0 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8);
    __m256i s1 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i2, i3), 0xD8);
    __m256i q = _mm256_permute4x64_epi64(_mm256_packs_epi16(s0, s1), 0xD8);
    _mm256_storeu_si256((__m256i *)yb->qs, q);
    __m256i sum16 = _mm256_add_epi16(s0, s1);
    __m256i sum32 = _mm256_madd_epi16(sum16, _mm256_set1_epi16(1));
    __m128i t = _mm_add_epi32(_mm256_castsi256_si128(sum32), _mm256_extracti128_si256(sum32, 1));
    t = _mm_add_epi32(t, _mm_shuffle_epi32(t, 0x4E));
    t = _mm_add_epi32(t, _mm_shuffle_epi32(t, 0xB1));
    yb->sigma = (int16_t)_mm_cvtsi128_si32(t);
}
#endif

static inline float sumsq(const float *x, int n) {
#if defined(__AVX2__)
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 32 <= n; i += 32) {
        __m256 v0 = _mm256_loadu_ps(x + i),      v1 = _mm256_loadu_ps(x + i + 8);
        __m256 v2 = _mm256_loadu_ps(x + i + 16), v3 = _mm256_loadu_ps(x + i + 24);
        a0 = _mm256_fmadd_ps(v0, v0, a0); a1 = _mm256_fmadd_ps(v1, v1, a1);
        a2 = _mm256_fmadd_ps(v2, v2, a2); a3 = _mm256_fmadd_ps(v3, v3, a3);
    }
    a0 = _mm256_add_ps(_mm256_add_ps(a0, a2), _mm256_add_ps(a1, a3));
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_loadu_ps(x + i);
        a0 = _mm256_fmadd_ps(v, v, a0);
    }
    float s = hsum256_ps(a0);
    for (; i < n; i++) s = fmaf(x[i], x[i], s);
    return s;
#else
    float a[8] = { 0 };
    int i = 0;
    for (; i + 8 <= n; i += 8) for (int j = 0; j < 8; j++) a[j] = fmaf(x[i + j], x[i + j], a[j]);
    float s = ((a[0] + a[4]) + (a[2] + a[6])) + ((a[1] + a[5]) + (a[3] + a[7]));
    for (; i < n; i++) s = fmaf(x[i], x[i], s);
    return s;
#endif
}

static inline void rmsnorm(const float *x, const float *w, float *y, int n, float eps) {
    float s = 1.0f / sqrtf(sumsq(x, n) / (float)n + eps);
    int i = 0;
#if defined(__AVX2__)
    __m256 vs = _mm256_set1_ps(s);
    if (w) {
        for (; i + 8 <= n; i += 8) {
            __m256 vx = _mm256_loadu_ps(x + i), vw = _mm256_loadu_ps(w + i);
            _mm256_storeu_ps(y + i, _mm256_mul_ps(_mm256_mul_ps(vx, vs), vw));
        }
    } else {
        for (; i + 8 <= n; i += 8) {
            __m256 vx = _mm256_loadu_ps(x + i);
            _mm256_storeu_ps(y + i, _mm256_mul_ps(vx, vs));
        }
    }
#endif
    if (w) { for (; i < n; i++) y[i] = (x[i] * s) * w[i]; }
    else   { for (; i < n; i++) y[i] = x[i] * s; }
}
static inline float silu(float v) { return v / (1.0f + expf(-v)); }
static inline float gelu_tanh(float v) {
    float t = tanhf(0.7978845608f * v * (1.0f + 0.044715f * v * v));
    return 0.5f * v * (1.0f + t);
}
#if defined(__AVX2__)
static inline __m256 gelu256_ps(__m256 v) {
    __m256 v2 = _mm256_mul_ps(v, v);
    __m256 poly = _mm256_fmadd_ps(_mm256_set1_ps(0.044715f), v2, _mm256_set1_ps(1.0f));
    __m256 neg2z = _mm256_mul_ps(_mm256_set1_ps(-1.5957691216f), _mm256_mul_ps(v, poly));
    return _mm256_div_ps(v, _mm256_add_ps(_mm256_set1_ps(1.0f), exp256_ps(neg2z)));
}
static inline __m256 softcap256_ps(__m256 x, __m256 vsc, __m256 v_neg2_inv_sc) {
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    const __m256 one = _mm256_set1_ps(1.0f);
    __m256 sgn = _mm256_and_ps(x, sign_mask);
    __m256 ax = _mm256_andnot_ps(sign_mask, x);
    __m256 e = exp256_ps(_mm256_mul_ps(ax, v_neg2_inv_sc));
    __m256 t = _mm256_div_ps(_mm256_sub_ps(one, e), _mm256_add_ps(one, e));
    return _mm256_mul_ps(_mm256_or_ps(t, sgn), vsc);
}
#endif

typedef struct { fw_t *f; void (*fn)(fw_t *, int); } tj_t;
static void tj_tramp(void *c, int tid, int nt) {
    (void)tid; (void)nt;
    tj_t *j = c; int lo, hi;
    while (pool_next(j->f->e->pool, j->f->n, 2, &lo, &hi))
        for (int t = lo; t < hi; t++) j->fn(j->f, t);
}
static void run_tokens(fw_t *f, void (*fn)(fw_t *, int)) {
    if (f->n < 4 || pool_size(f->e->pool) == 1) { for (int t = 0; t < f->n; t++) fn(f, t); return; }
    tj_t j = { f, fn };
    pool_run(f->e->pool, tj_tramp, &j);
}

/* ---------- token jobs ---------- */
static inline int gpu_pipeline_active(fw_t *f) {
    if (f->s && f->s->image_width) return 0;
    lfm_engine *e = f->e;
    const lfm_config *c = f->c;
    return !fw_had_block(f) && !f->kc_override && !f->kv_readonly && lfm_engine_gpu_active(e) && !e->fp16 &&
           (e->gpu_mode == 2 || f->n >= e->gpu_min_n) && c->head_dim >= 128 && c->head_dim <= LFM_MAX_HEAD_DIM &&
           e->gpu_mode >= 1;
}

void ops_rmsnorm(const float *x, const float *w, float *y, int n, float eps) {
    rmsnorm(x, w, y, n, eps);
}

void ops_embed_raw_to(const lfm_model *m, const int32_t *tok, int n, float scale, float *dst_base, int ld) {
    const int E = m->cfg.n_embd;
    const size_t row_b = gguf_row_bytes(m->embd_type, E);
    for (int t = 0; t < n; t++) {
        float *dst = dst_base + (size_t)t * ld;
        const void *row = (const uint8_t *)m->embd + (size_t)tok[t] * row_b;
        quant_dequant_row(m->embd_type, row, dst, E);
        if (m->embd_had_sign)
            lfm_hadamard(dst, E, m->had_block, m->embd_had_sign, 1);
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

void ops_embed_to(const lfm_model *m, const int32_t *tok, int n, float scale, float *dst_base, int ld) {
    ops_embed_raw_to(m, tok, n, scale, dst_base, ld);
    if (m->tok_embd_norm) {
        const int E = m->cfg.n_embd;
        for (int t = 0; t < n; t++) {
            float *dst = dst_base + (size_t)t * ld;
            rmsnorm(dst, m->tok_embd_norm, dst, E, m->cfg.eps);
        }
    }
}

void ops_embed(fw_t *f, const int32_t *tok) {
    ops_embed_to(f->m, tok, f->n, f->c->embd_scale, f->e->x, f->c->n_embd);
}

static void job_norm_quant(fw_t *f, int t) {
    const int E = f->c->n_embd;
    const float *src = f->src + (size_t)t * f->ld_src, *w = f->w;
    if (f->e->fp16 || fw_had_block(f)) {
        rmsnorm(src, w, f->e->fa + (size_t)t * f->e->maxk, E, f->c->eps);
    } else {
        block_q8 *yb = f->e->qa + (size_t)t * f->qstride;
#if defined(__AVX2__)
        float s = 1.0f / sqrtf(sumsq(src, E) / (float)E + f->c->eps);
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
        rmsnorm(src, w, buf, E, f->c->eps);
        quantize_q8(buf, yb, E);
#endif
    }
}
void ops_norm_quant(fw_t *f, const float *src, int ld, const float *w) {
    lfm_engine *e = f->e;
    if (gpu_pipeline_active(f)) {
        if (lfm_gpu_rmsnorm_quant(e->gpu, src, ld, w, e->qa, f->c->n_embd / QK, f->n, f->c->n_embd, f->c->eps) == 0) {
            f->qstride = f->c->n_embd / QK;
            return;
        }
        lfm_gpu_sync(e->gpu);
    }
    f->src = src; f->ld_src = ld; f->w = w; f->qstride = f->c->n_embd / QK;
    run_tokens(f, job_norm_quant);
}

static void job_quant(fw_t *f, int t) {
    if (f->e->fp16 || fw_had_block(f)) {
        memcpy(f->e->fa + (size_t)t * f->e->maxk, f->src + (size_t)t * f->ld_src, sizeof(float) * (size_t)f->k);
    } else {
        quantize_q8(f->src + (size_t)t * f->ld_src, f->e->qa + (size_t)t * f->qstride, f->k);
    }
}
static inline int q4_gpu_f16_active(const fw_t *f) {
    return f->c->arch == ARCH_QWEN4EXP && !fw_had_block(f) &&
           lfm_engine_gpu_active(f->e) && f->e->act_f16 && !f->e->fp16 &&
           (f->e->gpu_mode == 2 || f->n >= f->e->gpu_min_n);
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

static void job_q4_pack_ha_f16(fw_t *f, int t) {
    q4_pack_ha_f16_row(f->src + (size_t)t * f->ld_src, (uint16_t *)f->e->ha + (size_t)t * f->k, f->k);
}

static void q4_pack_ha_f16(const float *src, int ld, int n, int k, uint16_t *dst) {
    for (int t = 0; t < n; t++)
        q4_pack_ha_f16_row(src + (size_t)t * ld, dst + (size_t)t * k, k);
}

static void q4_ha_to_qa(lfm_engine *e, int n, int k, int *qstride_out) {
    const int qs = k / QK;
    float tmp[4096];
    for (int t = 0; t < n; t++) {
        const uint16_t *hp = (const uint16_t *)e->ha + (size_t)t * k;
        for (int i = 0; i < k; i += 4096) {
            int chunk = k - i < 4096 ? k - i : 4096;
            for (int j = 0; j < chunk; j++) tmp[j] = lf_f16_to_f32(hp[i + j]);
            quantize_q8(tmp, e->qa + (size_t)t * qs + (size_t)(i / QK), chunk);
        }
    }
    *qstride_out = qs;
}

void ops_quant(fw_t *f, const float *src, int ld, int k) {
    lfm_engine *e = f->e;
    if (q4_gpu_f16_active(f) && e->ha_is_gpu) {
        if (f->n >= 8 && k >= 1024) {
            f->src = src; f->ld_src = ld; f->k = k;
            run_tokens(f, job_q4_pack_ha_f16);
        } else {
            q4_pack_ha_f16(src, ld, f->n, k, (uint16_t *)e->ha);
        }
        f->ha_ready = 1;
        f->ha_ld = k;
        f->qstride = k / QK;
        return;
    }
    f->ha_ready = 0;
    if (gpu_pipeline_active(f)) {
        if (lfm_gpu_quant(e->gpu, src, ld, e->qa, k / QK, f->n, k) == 0) {
            f->qstride = k / QK;
            return;
        }
        lfm_gpu_sync(e->gpu);
    }
    f->src = src; f->ld_src = ld; f->k = k; f->qstride = k / QK;
    run_tokens(f, job_quant);
}

static void job_postnorm_res(fw_t *f, int t) {
    const int E = f->c->n_embd;
    const float *src = f->src + (size_t)t * f->ld_src, *w = f->w;
    float *x = f->e->x + (size_t)t * E;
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
    float s = 1.0f / sqrtf(sumsq(src, E) / (float)E + f->c->eps);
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
void ops_postnorm_res_scale(fw_t *f, const float *src, int ld, const float *w, float scale) {
    lfm_engine *e = f->e;
    if (gpu_pipeline_active(f)) {
        if (lfm_gpu_postnorm_res_scale(e->gpu, e->x, f->c->n_embd, src, ld, w, f->n, f->c->n_embd, f->c->eps, scale) == 0) {
            return;
        }
        lfm_gpu_sync(e->gpu);
    }
    f->src = src; f->ld_src = ld; f->w = w; f->scale = scale; run_tokens(f, job_postnorm_res);
}
void ops_postnorm_res(fw_t *f, const float *src, int ld, const float *w) {
    ops_postnorm_res_scale(f, src, ld, w, 1.0f);
}

static void job_act_mul_quant(fw_t *f, int t) {
    const int FF = f->c->n_ff, is_gelu = (f->k == LFM_ACT_GELU_TANH);
    const float *g = f->src + (size_t)t * f->ld_src, *u = f->src2 + (size_t)t * f->ld_src;
    if (f->e->fp16 || fw_had_block(f)) {
        float *dst = f->e->fa + (size_t)t * f->e->maxk;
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
        block_q8 *yb = f->e->qa + (size_t)t * f->qstride;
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
void ops_act_mul_quant(fw_t *f, const float *g, const float *u, int ld, lfm_act act) {
    lfm_engine *e = f->e;
    if (q4_gpu_f16_active(f) && e->ha_is_gpu) {
        const int FF = f->c->n_ff;
        const int is_gelu = (act == LFM_ACT_GELU_TANH);
        uint16_t *dst = (uint16_t *)e->ha;
        for (int t = 0; t < f->n; t++) {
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
        if (lfm_gpu_act_mul_quant(e->gpu, g, ld, u, ld, e->qa, f->c->n_ff / QK, f->n, f->c->n_ff, (int)act) == 0) {
            f->qstride = f->c->n_ff / QK;
            return;
        }
        lfm_gpu_sync(e->gpu);
    }
    f->src = g; f->src2 = u; f->ld_src = ld; f->k = (int)act; f->qstride = f->c->n_ff / QK;
    run_tokens(f, job_act_mul_quant);
}
void ops_silu_mul_quant(fw_t *f, const float *g, const float *u, int ld) {
    ops_act_mul_quant(f, g, u, ld, LFM_ACT_SILU);
}

/* ---------- matmul: Y[t][row] = dot(W[row], qa[t]) for several weight matrices sharing qa ---------- */
typedef struct { fw_t *f; const mm_task *t; int nt, total; const float *input; } mmj_t;

static inline void mm_repack_steps(int type, int nb, size_t *qs_step, size_t *d_step) {
    switch (type) {
    case GT_Q8_0:   *qs_step = (size_t)nb * 256; *d_step = (size_t)nb * 8;       break;
    case GT_BF16:   *qs_step = (size_t)nb * QK * 8 * sizeof(uint16_t); *d_step = 0; break;
    case GT_Q4_1:   *qs_step = (size_t)nb * 128; *d_step = (size_t)nb * 16;      break;
    case GT_Q4_K:   *qs_step = (size_t)nb * 128; *d_step = (size_t)nb * 16;      break;
    case GT_Q5_K:   *qs_step = (size_t)nb * 160; *d_step = (size_t)nb * 10;      break;
    case GT_Q6_K:   *qs_step = (size_t)nb * 256; *d_step = (size_t)(nb / 8) * 72; break;
    case GT_PTQ1_0: *qs_step = (size_t)nb * 64;  *d_step = (size_t)(nb / 4) * 8; break;
    case GT_NVFP4:  *qs_step = (size_t)nb * 128; *d_step = (size_t)nb * 8;       break;
    case GT_IQ4_NL:
    case GT_IQ4_XS: *qs_step = (size_t)nb * 128; *d_step = (size_t)nb * 8;       break;
    default:        *qs_step = (size_t)nb * 128; *d_step = (size_t)nb * 8;       break; /* GT_Q4_0 */
    }
}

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
    case GT_IQ4_XS: return dot_iq4_xs_f32(nb, (const block_iq4_xs *)m->w + (size_t)row * (nb / 8), a);
    case GT_NVFP4:  return dot_nvfp4_f32(nb / 2, (const block_nvfp4 *)m->w + (size_t)row * (nb / 2), a);
    default:        return dot_q4_0_f32(nb, (const block_q4_0 *)m->w + (size_t)row * nb, a);
    }
}

static inline void mm_dot8(const lfm_engine *e, int type, int nb, const uint8_t *wqs, const uint16_t *wd,
                           const block_q8 *qa, float out[8]) {
    switch (type) {
    case GT_Q8_0:   dot8_q8_0(nb, wqs, wd, qa, out);   break;
    case GT_BF16:   dot8_bf16(nb, wqs, wd, qa, out);   break;
    case GT_Q4_1:
    case GT_Q4_K:   dot8_q4_1(nb, wqs, wd, qa, out);   break;
    case GT_Q5_K:   dot8_q5_K(nb, wqs, wd, qa, out);   break;
    case GT_Q6_K:   dot8_q6_K(nb, wqs, wd, qa, out);   break;
    case GT_PTQ1_0: dot8_ptq1_0(nb, wqs, wd, qa, out); break;
    case GT_NVFP4:  dot8_nvfp4(nb, wqs, wd, qa, out);  break;
    case GT_IQ4_NL:
    case GT_IQ4_XS: dot8_iq4_nl(nb, wqs, wd, qa, out); break;
    default:        e->dot8(nb, wqs, wd, qa, out);     break;
    }
}

static inline void mm_dot16(const lfm_engine *e, int type, int nb, const uint8_t *wqs0, const uint16_t *wd0,
                            const uint8_t *wqs1, const uint16_t *wd1, const block_q8 *qa, float out[16]) {
    switch (type) {
    case GT_Q8_0:   dot16_q8_0(nb, wqs0, wd0, wqs1, wd1, qa, out);   break;
    case GT_BF16:   dot16_bf16(nb, wqs0, wd0, wqs1, wd1, qa, out);   break;
    case GT_Q4_1:
    case GT_Q4_K:   dot16_q4_1(nb, wqs0, wd0, wqs1, wd1, qa, out);   break;
    case GT_Q5_K:   dot16_q5_K(nb, wqs0, wd0, wqs1, wd1, qa, out);   break;
    case GT_Q6_K:   dot16_q6_K(nb, wqs0, wd0, wqs1, wd1, qa, out);   break;
    case GT_PTQ1_0: dot16_ptq1_0(nb, wqs0, wd0, wqs1, wd1, qa, out); break;
    case GT_NVFP4:  dot16_nvfp4(nb, wqs0, wd0, wqs1, wd1, qa, out);  break;
    case GT_IQ4_NL:
    case GT_IQ4_XS: dot16_iq4_nl(nb, wqs0, wd0, wqs1, wd1, qa, out); break;
    default:        e->dot16(nb, wqs0, wd0, wqs1, wd1, qa, out);     break;
    }
}

static inline void mm_gemm8(const lfm_engine *e, int type, int nb, const uint8_t *wqs, const uint16_t *wd,
                            const block_q8 *qa, int qstride, int nbt, float *yt, int ld, int r_off, int take) {
    switch (type) {
    case GT_Q8_0:   gemm8_q8_0(nb, wqs, wd, qa, qstride, nbt, yt, ld, r_off, take);   break;
    case GT_BF16:   gemm8_bf16(nb, wqs, wd, qa, qstride, nbt, yt, ld, r_off, take);   break;
    case GT_Q4_1:
    case GT_Q4_K:   gemm8_q4_1(nb, wqs, wd, qa, qstride, nbt, yt, ld, r_off, take);   break;
    case GT_Q5_K:   gemm8_q5_K(nb, wqs, wd, qa, qstride, nbt, yt, ld, r_off, take);   break;
    case GT_Q6_K:   gemm8_q6_K(nb, wqs, wd, qa, qstride, nbt, yt, ld, r_off, take);   break;
    case GT_PTQ1_0: gemm8_ptq1_0(nb, wqs, wd, qa, qstride, nbt, yt, ld, r_off, take); break;
    case GT_NVFP4:  gemm8_nvfp4(nb, wqs, wd, qa, qstride, nbt, yt, ld, r_off, take);  break;
    case GT_IQ4_NL:
    case GT_IQ4_XS: gemm8_iq4_nl(nb, wqs, wd, qa, qstride, nbt, yt, ld, r_off, take); break;
    default:        e->gemm8(nb, wqs, wd, qa, qstride, nbt, yt, ld, r_off, take);     break;
    }
}

static inline void mm_gemm16(const lfm_engine *e, int type, int nb, const uint8_t *wqs0, const uint16_t *wd0,
                             const uint8_t *wqs1, const uint16_t *wd1,
                             const block_q8 *qa, int qstride, int nbt, float *yt, int ld) {
    switch (type) {
    case GT_Q8_0:   gemm16_q8_0(nb, wqs0, wd0, wqs1, wd1, qa, qstride, nbt, yt, ld);   break;
    case GT_BF16:   gemm16_bf16(nb, wqs0, wd0, wqs1, wd1, qa, qstride, nbt, yt, ld);   break;
    case GT_Q4_1:
    case GT_Q4_K:   gemm16_q4_1(nb, wqs0, wd0, wqs1, wd1, qa, qstride, nbt, yt, ld);   break;
    case GT_Q5_K:   gemm16_q5_K(nb, wqs0, wd0, wqs1, wd1, qa, qstride, nbt, yt, ld);   break;
    case GT_Q6_K:   gemm16_q6_K(nb, wqs0, wd0, wqs1, wd1, qa, qstride, nbt, yt, ld);   break;
    case GT_PTQ1_0: gemm16_ptq1_0(nb, wqs0, wd0, wqs1, wd1, qa, qstride, nbt, yt, ld); break;
    case GT_NVFP4:  gemm16_nvfp4(nb, wqs0, wd0, wqs1, wd1, qa, qstride, nbt, yt, ld);  break;
    case GT_IQ4_NL:
    case GT_IQ4_XS: gemm16_iq4_nl(nb, wqs0, wd0, wqs1, wd1, qa, qstride, nbt, yt, ld); break;
    default:        e->gemm16(nb, wqs0, wd0, wqs1, wd1, qa, qstride, nbt, yt, ld);     break;
    }
}

static void mm_job(void *c, int tid, int nth) {
    (void)tid; (void)nth;
    mmj_t *j = c; fw_t *f = j->f; lfm_engine *e = f->e;
    const int is_tg = (f->n == 1);
    const int max_g = 64, min_g = 16;
    int use_f32 = e->fp16;
    int lo, hi;
    while (pool_next_guided(e->pool, j->total, max_g, min_g, &lo, &hi)) {
        if (f->s && f->s->abort_flag && *f->s->abort_flag >= 2) break;
        if (use_f32) {
            for (int tb = 0; tb < f->n; tb += TB) {
                int nbt = f->n - tb < TB ? f->n - tb : TB;
                int base = 0, ti = 0;
                for (int r = lo; r < hi;) {
                    while (r >= base + j->t[ti].m->out) { base += j->t[ti].m->out; ti++; }
                    const mm_task *tk = &j->t[ti]; int row = r - base, nb = tk->m->in / QK;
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
                while (r >= base + j->t[ti].m->out) { base += j->t[ti].m->out; ti++; }
                const mm_task *tk = &j->t[ti]; int row = r - base, nb = tk->m->in / QK;
                int avail = tk->m->out - row; if (hi - r < avail) avail = hi - r;
                if (!tk->m->qs || !tk->m->d) {
                    tk->y[row] = mm_dot_unrepacked_q8(tk->m, row, nb, e->qa);
                    r += 1;
                    continue;
                }
                const int g = row >> 3;
                size_t qs_step, d_step;
                mm_repack_steps(tk->m->type, nb, &qs_step, &d_step);
                const uint8_t *wqs = tk->m->qs + (size_t)g * qs_step;
                const uint16_t *wd = tk->m->d + (size_t)g * d_step;
                if ((row & 7) == 0 && avail >= 16) {
                    mm_dot16(e, tk->m->type, nb, wqs, wd, wqs + qs_step, wd + d_step, e->qa, tk->y + row);
                    r += 16;
                } else if ((row & 7) == 0 && avail >= 8) {
                    mm_dot8(e, tk->m->type, nb, wqs, wd, e->qa, tk->y + row);
                    r += 8;
                } else {
                    int take = avail < 8 - (row & 7) ? avail : 8 - (row & 7);
                    float o[8];
                    mm_dot8(e, tk->m->type, nb, wqs, wd, e->qa, o);
                    memcpy(tk->y + row, o + (row & 7), (size_t)take * sizeof(float));
                    r += take;
                }
            }
        } else {
            for (int tb = 0; tb < f->n; tb += 32) {
                int nbt = f->n - tb < 32 ? f->n - tb : 32;
                const block_q8 *aq = e->qa + (size_t)tb * f->qstride;
                int base = 0, ti = 0;
                for (int r = lo; r < hi;) {
                    while (r >= base + j->t[ti].m->out) { base += j->t[ti].m->out; ti++; }
                    const mm_task *tk = &j->t[ti]; int row = r - base, nb = tk->m->in / QK;
                    int avail = tk->m->out - row; if (hi - r < avail) avail = hi - r;
                    if (!tk->m->qs || !tk->m->d) {
                        for (int t = 0; t < nbt; t++)
                            tk->y[(size_t)(tb + t) * tk->ld + row] = mm_dot_unrepacked_q8(tk->m, row, nb, aq + (size_t)t * f->qstride);
                        r += 1;
                        continue;
                    }
                    const int g = row >> 3;
                    size_t qs_step, d_step;
                    mm_repack_steps(tk->m->type, nb, &qs_step, &d_step);
                    const uint8_t *wqs = tk->m->qs + (size_t)g * qs_step;
                    const uint16_t *wd = tk->m->d + (size_t)g * d_step;
                    float *yt = tk->y + (size_t)tb * tk->ld + row;
                    if ((row & 7) == 0 && avail >= 16) {
                        mm_gemm16(e, tk->m->type, nb, wqs, wd, wqs + qs_step, wd + d_step, aq, f->qstride, nbt, yt, tk->ld);
                        r += 16;
                    } else if ((row & 7) == 0 && avail >= 8) {
                        mm_gemm8(e, tk->m->type, nb, wqs, wd, aq, f->qstride, nbt, yt, tk->ld, 0, 8);
                        r += 8;
                    } else {
                        int take = avail < 8 - (row & 7) ? avail : 8 - (row & 7);
                        mm_gemm8(e, tk->m->type, nb, wqs, wd, aq, f->qstride, nbt, yt, tk->ld, row & 7, take);
                        r += take;
                    }
                }
            }
        }
    }
}
static inline int mm_task_grouped(const fw_t *f, const qmat *m) {
    return f->c && f->c->gdn_v_grouped && f->L &&
           f->c->kind[f->layer] == L_GDN && m == &f->L->out_proj;
}

typedef struct {
    fw_t *f;
    const qmat *m;
    int grouped;
    int do_quant;
} mm_prep_j_t;

static void mm_prep_tok(const mm_prep_j_t *j, int tok) {
    fw_t *f = j->f;
    lfm_engine *e = f->e;
    const qmat *m = j->m;
    const float *src = e->fa + (size_t)tok * e->maxk;
    if (m->had_block) {
        float *dst = e->had + (size_t)tok * e->maxk;
        if (j->grouped) {
            const int nk = f->c->ssm_n_group, nv = f->c->ssm_dt_rank;
            const int rep = nv / nk, hd = m->in / nv;
            /* Recurrence uses tiled heads; ssm_out was folded in grouped order. */
            for (int k = 0; k < nk; k++)
                for (int r = 0; r < rep; r++)
                    memcpy(dst + (size_t)(k * rep + r) * hd,
                           src + (size_t)(r * nk + k) * hd, (size_t)hd * sizeof(float));
        } else {
            memcpy(dst, src, (size_t)m->in * sizeof(float));
        }
        lfm_hadamard(dst, m->in, m->had_block, m->had_sign, 0);
        if (j->do_quant)
            quantize_q8(dst, e->qa + (size_t)tok * f->qstride, m->in);
    } else if (j->do_quant) {
        quantize_q8(src, e->qa + (size_t)tok * f->qstride, m->in);
    }
}

static void mm_prep_job(void *ctx, int tid, int nth) {
    (void)tid; (void)nth;
    mm_prep_j_t *j = ctx;
    int lo, hi;
    while (pool_next(j->f->e->pool, j->f->n, 1, &lo, &hi))
        for (int tok = lo; tok < hi; tok++) mm_prep_tok(j, tok);
}

static double ops_profile_now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

void ops_mm(fw_t *f, const mm_task *t, int nt) {
    lfm_engine *e = f->e;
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
            if (e->prof_on && f->L && f->n >= 1 && f->n <= 16) {
                if (m == &f->L->ffn_gate || m == &f->L->ffn_up) role = 0;
                if (m == &f->L->ffn_down) role = 1;
                for (int i = i0; i < i1 && role >= 0; i++) {
                    const qmat *other = t[i].m;
                    if ((role == 0 && other != &f->L->ffn_gate && other != &f->L->ffn_up) ||
                        (role == 1 && other != &f->L->ffn_down)) role = -1;
                }
            }
            double prep_start = role >= 0 ? ops_profile_now() : 0;
            const int do_quant = (!e->fp16 && has_repack);
            if (do_quant) f->qstride = m->in / QK;
            if (m->had_block || do_quant) {
                mm_prep_j_t pj = { f, m, grouped, do_quant };
                if (f->n >= 2 && pool_size(e->pool) > 1)
                    pool_run(e->pool, mm_prep_job, &pj);
                else
                    for (int tok = 0; tok < f->n; tok++) mm_prep_tok(&pj, tok);
            }
            mmj_t j = { f, t + i0, i1 - i0, total, m->had_block ? e->had : e->fa };
            double gemm_start = role >= 0 ? ops_profile_now() : 0;
            pool_run(e->pool, mm_job, &j);
            if (role >= 0) {
                e->ffn_prof[role][f->n].prep += gemm_start - prep_start;
                e->ffn_prof[role][f->n].gemm += ops_profile_now() - gemm_start;
                e->ffn_prof[role][f->n].calls++;
                e->ffn_prof[role][f->n].matrices += i1 - i0;
                e->ffn_prof[role][f->n].in = m->in;
                e->ffn_prof[role][f->n].out = total;
                for (int i = i0; i < i1; i++) {
                    size_t qs_step, d_step;
                    mm_repack_steps(t[i].m->type, t[i].m->in / QK, &qs_step, &d_step);
                    e->ffn_prof[role][f->n].weight_bytes += do_quant
                        ? (unsigned long long)((t[i].m->out + 7) / 8) * (qs_step + 2 * d_step)
                        : (unsigned long long)t[i].m->out * gguf_row_bytes(t[i].m->type, t[i].m->in);
                }
            }
            i0 = i1;
        }
        return;
    }
    if (q4_gpu_f16_active(f) && f->ha_ready) {
        if (lfm_gpu_mm_q_f16(e->gpu, t, nt, e->ha, f->ha_ld, f->n) == 0)
            return;
        lfm_gpu_sync(e->gpu);
        q4_ha_to_qa(e, f->n, f->ha_ld, &f->qstride);
    }
    if (lfm_engine_gpu_active(e) && (e->gpu_mode == 2 || f->n >= e->gpu_min_n)) {
        if (gpu_pipeline_active(f)) {
            if (lfm_gpu_mm_async(e->gpu, t, nt, e->qa, f->qstride, f->n) == 0)
                return;
            lfm_gpu_sync(e->gpu);
        } else {
            if (lfm_gpu_mm(e->gpu, t, nt, e->qa, f->qstride, f->n) == 0)
                return;
        }
    }
    mmj_t j = { f, t, nt, 0, e->fa };
    for (int i = 0; i < nt; i++) j.total += t[i].m->out;
    pool_run(e->pool, mm_job, &j);
}

/* One output block per worker claim keeps input qa read-only until all dots finish. */
typedef struct { fw_t *f; const qmat *gate, *up; lfm_act act; block_q8 *out; } ffnq_job_t;
static void ffnq_job(void *ctx, int tid, int nth) {
    (void)tid; (void)nth;
    ffnq_job_t *j = ctx; lfm_engine *e = j->f->e;
    int nb = j->gate->in / QK, lo, hi;
    size_t gqs, gd, uqs, ud;
    mm_repack_steps(j->gate->type, nb, &gqs, &gd);
    mm_repack_steps(j->up->type, nb, &uqs, &ud);
    while (pool_next_guided(e->pool, j->gate->out / QK, 4, 1, &lo, &hi)) {
        if (j->f->s && j->f->s->abort_flag && *j->f->s->abort_flag >= 2) break;
        for (int b = lo; b < hi; b++) {
            float g[QK], u[QK];
            for (int k = 0; k < 2; k++) {
                size_t group = (size_t)b * 4 + (size_t)k * 2;
                const uint8_t *gq = j->gate->qs + group * gqs, *uq = j->up->qs + group * uqs;
                const uint16_t *gw = j->gate->d + group * gd, *uw = j->up->d + group * ud;
                mm_dot16(e, j->gate->type, nb, gq, gw, gq + gqs, gw + gd, e->qa, g + k * 16);
                mm_dot16(e, j->up->type, nb, uq, uw, uq + uqs, uw + ud, e->qa, u + k * 16);
            }
#if defined(__AVX2__)
            __m256 v[4];
            for (int k = 0; k < 4; k++) {
                __m256 x = _mm256_loadu_ps(g + k * 8);
                x = j->act == LFM_ACT_GELU_TANH ? gelu256_ps(x) : silu256_ps(x);
                v[k] = _mm256_mul_ps(x, _mm256_loadu_ps(u + k * 8));
            }
            quantize_4ymm_q8(v[0], v[1], v[2], v[3], j->out + b);
#else
            float v[QK];
            for (int k = 0; k < QK; k++) v[k] = (j->act == LFM_ACT_GELU_TANH ? gelu_tanh(g[k]) : silu(g[k])) * u[k];
            quantize_q8(v, j->out + b, QK);
#endif
        }
    }
}
int ops_ffn_gate_up_quant(fw_t *f, const qmat *gate, const qmat *up, lfm_act act, block_q8 *out) {
    lfm_engine *e = f->e;
    if (f->n != 1 || e->fp16 || !out || out == e->qa ||
        fw_had_block(f) || gate->had_block || up->had_block ||
        (lfm_engine_gpu_active(e) && (e->gpu_mode == 2 || f->n >= e->gpu_min_n)) ||
        (act != LFM_ACT_GELU_TANH && act != LFM_ACT_SILU) ||
        gate->in <= 0 || gate->in % QK || gate->in != up->in ||
        gate->out <= 0 || gate->out % QK || gate->out != up->out || gate->out != f->c->n_ff ||
        !gate->qs || !gate->d || !up->qs || !up->d) return -1;
    const int types[] = { GT_Q4_0, GT_Q4_1, GT_Q5_K, GT_Q8_0 };
    int gok = 0, uok = 0;
    for (unsigned i = 0; i < sizeof(types) / sizeof(types[0]); i++) {
        gok |= gate->type == types[i]; uok |= up->type == types[i];
    }
    if (!gok || !uok || ((gate->type == GT_Q5_K || up->type == GT_Q5_K) && gate->in % 256)) return -1;
    ffnq_job_t j = { f, gate, up, act, out };
    pool_run(e->pool, ffnq_job, &j);
    f->qstride = gate->out / QK;
    return 0;
}

/* ---------- output head (tied embedding or output.weight) ---------- */
typedef struct { fw_t *f; float *logits; int n_toks; const float *input; int input_stride; } hj_t;
static void head_job(void *c, int tid, int nth) {
    (void)nth;
    hj_t *j = c; lfm_engine *e = j->f->e; const int V = j->f->c->n_vocab, E = j->f->c->n_embd, nbk = E / 256, nb = E / QK;
    float *row_tmp = e->tmp + (size_t)tid * E;
    int lo, hi;
    int n_toks = j->n_toks;
    const void *out_w = j->f->head_w ? j->f->head_w : (j->f->m->output_w ? j->f->m->output_w : j->f->m->embd);
    const int etype = j->f->head_w ? j->f->head_type : (j->f->m->output_w ? j->f->m->output_type : j->f->m->embd_type);
    const qmat *hqm = j->f->head_qm ? j->f->head_qm : (j->f->head_w ? NULL : &j->f->m->output_qm);
    const int use_qm = (!e->fp16 && hqm && hqm->qs && hqm->d && hqm->in == E && hqm->out >= V);
    const size_t row_b = gguf_row_bytes(etype, E);
    const float softcap = j->f->c->final_logit_softcap;
    const int max_g = use_qm ? 64 : 256;
    while (pool_next_guided(e->pool, V, max_g, 16, &lo, &hi)) {
        if (j->f->s && j->f->s->abort_flag && *j->f->s->abort_flag >= 2) break;
        if (use_qm) {
            size_t qs_step, d_step;
            mm_repack_steps(etype, nb, &qs_step, &d_step);
            if (n_toks == 1) {
                const block_q8 *aq = (const block_q8 *)e->hq;
                for (int r = lo; r < hi;) {
                    int avail = hi - r;
                    int g = r >> 3;
                    const uint8_t *wqs = hqm->qs + (size_t)g * qs_step;
                    const uint16_t *wd = hqm->d + (size_t)g * d_step;
                    if ((r & 7) == 0 && avail >= 16) {
                        mm_dot16(e, etype, nb, wqs, wd, wqs + qs_step, wd + d_step, aq, j->logits + r);
                        r += 16;
                    } else if ((r & 7) == 0 && avail >= 8) {
                        mm_dot8(e, etype, nb, wqs, wd, aq, j->logits + r);
                        r += 8;
                    } else {
                        int take = avail < 8 - (r & 7) ? avail : 8 - (r & 7);
                        float o[8];
                        mm_dot8(e, etype, nb, wqs, wd, aq, o);
                        memcpy(j->logits + r, o + (r & 7), (size_t)take * sizeof(float));
                        r += take;
                    }
                }
            } else {
                for (int tb = 0; tb < n_toks; tb += 32) {
                    int nbt = n_toks - tb < 32 ? n_toks - tb : 32;
                    const block_q8 *aq = (const block_q8 *)e->hq + (size_t)tb * nb;
                    for (int r = lo; r < hi;) {
                        int avail = hi - r;
                        int g = r >> 3;
                        const uint8_t *wqs = hqm->qs + (size_t)g * qs_step;
                        const uint16_t *wd = hqm->d + (size_t)g * d_step;
                        float *yt = j->logits + (size_t)tb * V + r;
                        if ((r & 7) == 0 && avail >= 16) {
                            mm_gemm16(e, etype, nb, wqs, wd, wqs + qs_step, wd + d_step, aq, nb, nbt, yt, V);
                            r += 16;
                        } else if ((r & 7) == 0 && avail >= 8) {
                            mm_gemm8(e, etype, nb, wqs, wd, aq, nb, nbt, yt, V, 0, 8);
                            r += 8;
                        } else {
                            int take = avail < 8 - (r & 7) ? avail : 8 - (r & 7);
                            mm_gemm8(e, etype, nb, wqs, wd, aq, nb, nbt, yt, V, r & 7, take);
                            r += take;
                        }
                    }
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
                    dot2xN_iq4_nl_q8(nb, wr, nb, (const block_q8 *)e->hq, nb, n_toks, o);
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
                        dot4_iq4_nl_q8(nb, wr, nb, (const block_q8 *)e->hq + (size_t)t * nb, o);
                        for (int k = 0; k < 4; k++) j->logits[(size_t)t * V + r + k] = o[k];
                    }
                }
            }
            for (; r < hi; r++) {
                const block_iq4_nl *wr = (const block_iq4_nl *)out_w + (size_t)r * nb;
                for (int t = 0; t < n_toks; t++)
                    j->logits[(size_t)t * V + r] = dot_iq4_nl_q8(nb, wr, (const block_q8 *)e->hq + (size_t)t * nb);
            }
        } else if (etype == GT_NVFP4) {
            const int nb64 = E / QK_NVFP4;
            int r = lo;
            if (n_toks >= 2 && n_toks <= 6) {
                for (; r + 2 <= hi; r += 2) {
                    const block_nvfp4 *wr = (const block_nvfp4 *)out_w + (size_t)r * nb64;
                    float o[6][2];
                    dot2xN_nvfp4_q8(nb64, wr, nb64, (const block_q8 *)e->hq, nb, n_toks, o);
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
                        dot4_nvfp4_q8(nb64, wr, nb64, (const block_q8 *)e->hq + (size_t)t * nb, o);
                        for (int k = 0; k < 4; k++) j->logits[(size_t)t * V + r + k] = o[k];
                    }
                }
            }
            for (; r < hi; r++) {
                const block_nvfp4 *wr = (const block_nvfp4 *)out_w + (size_t)r * nb64;
                for (int t = 0; t < n_toks; t++)
                    j->logits[(size_t)t * V + r] = dot_nvfp4_q8(nb64, wr, (const block_q8 *)e->hq + (size_t)t * nb);
            }
        } else if (etype == GT_Q8_0) {
            for (int r = lo; r < hi; r++) {
                const block_q8_0 *wr = (const block_q8_0 *)out_w + (size_t)r * nb;
                for (int t = 0; t < n_toks; t++)
                    j->logits[(size_t)t * V + r] = dot_q8_0_q8(nb, wr, (const block_q8 *)e->hq + (size_t)t * nb);
            }
        } else if (etype == GT_Q4_0) {
            int r = lo;
            if (n_toks >= 2 && n_toks <= 6) {
                for (; r + 2 <= hi; r += 2) {
                    const block_q4_0 *wr = (const block_q4_0 *)out_w + (size_t)r * nb;
                    float o[6][2];
                    e->dot2xN(nb, wr, nb, (const block_q8 *)e->hq, nb, n_toks, o);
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
                        const block_q8 *hq_t = (const block_q8 *)e->hq + (size_t)t * nb;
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
                        const block_q8 *hq_t = (const block_q8 *)e->hq + (size_t)t * nb;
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
                        e->dot4(nb, wr, nb, (const block_q8 *)e->hq + (size_t)t * nb, o);
                        for (int k = 0; k < 4; k++) j->logits[(size_t)t * V + r + k] = o[k];
                    }
                }
            }
            for (; r < hi; r++) {
                const block_q4_0 *wr = (const block_q4_0 *)out_w + (size_t)r * nb;
                for (int t = 0; t < n_toks; t++)
                    j->logits[(size_t)t * V + r] = e->dot(nb, wr, (const block_q8 *)e->hq + (size_t)t * nb);
            }
        } else {
            int r = lo;
            for (; r + 4 <= hi; r += 4) {
                const block_q6_K *wr = (const block_q6_K *)out_w + (size_t)r * nbk;
                for (int t = 0; t < n_toks; t++) {
                    float o[4];
                    dot4_q6_K_q8K(nbk, wr, nbk, (const block_q8K *)e->hq + (size_t)t * nbk, o);
                    for (int k = 0; k < 4; k++) j->logits[(size_t)t * V + r + k] = o[k];
                }
            }
            for (; r < hi; r++) {
                const block_q6_K *wr = (const block_q6_K *)out_w + (size_t)r * nbk;
                for (int t = 0; t < n_toks; t++)
                    j->logits[(size_t)t * V + r] = dot_q6_K_q8K(nbk, wr, (const block_q8K *)e->hq + (size_t)t * nbk);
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
        etype == GT_Q4_1 || etype == GT_Q5_K || etype == GT_IQ4_NL || etype == GT_NVFP4 ||
        (etype == GT_Q6_K && use_qm)) {
        quantize_q8(src, (block_q8 *)hq + (size_t)t * nb, E);
    } else if (etype == GT_Q6_K) {
        quantize_q8K(src, (block_q8K *)hq + (size_t)t * nbk, E);
    }
}

static int reserve_gpu_head_logits(lfm_engine *e, size_t count) {
    if (count <= e->head_logits_cap) return 1;
    if (count > SIZE_MAX / sizeof(float)) return 0;
    int is_gpu = 0;
    float *buf = lfm_gpu_alloc_host(count * sizeof(float), 4096, &is_gpu);
    if (!buf || !is_gpu) {
        lfm_gpu_free_host(buf, is_gpu);
        return 0;
    }
    lfm_gpu_free_host(e->head_logits, e->head_logits_is_gpu);
    e->head_logits = buf;
    e->head_logits_is_gpu = is_gpu;
    e->head_logits_cap = count;
    return 1;
}

void ops_head(fw_t *f, float *logits) {
    const int E = f->c->n_embd, nbk = E / 256, nb = E / QK;
    const int etype = f->head_w ? f->head_type : (f->m->output_w ? f->m->output_type : f->m->embd_type);
    const float *norm_w = f->head_norm ? f->head_norm : f->m->out_norm;
    int n_toks = f->all_logits ? f->n : 1;
    lfm_engine *e = f->e;
    const qmat *qm = &f->m->output_qm;
    if (e->gpu_head && f->c->arch == ARCH_QWEN4EXP && f->n == 1 && etype == GT_Q6_K &&
        !norm_w && !f->head_w && !f->head_qm && !qm->had_block && f->c->final_logit_softcap <= 0.0f &&
        lfm_engine_gpu_active(e) && e->hq_is_gpu && qm->qs && qm->d && qm->in == E && E % 256 == 0 &&
        qm->out == f->c->n_vocab && reserve_gpu_head_logits(e, (size_t)qm->out)) {
        const char *timing = getenv("LFMX_QWEN4_HEAD_TIMING");
        const int timed = timing && strcmp(timing, "1") == 0;
        const double start = timed ? ops_profile_now() : 0;
        memcpy(e->hlast, e->x, (size_t)E * sizeof(float));
        quantize_q8(e->hlast, (block_q8 *)e->hq, E);
        const double packed = timed ? ops_profile_now() : 0;
        if (lfm_gpu_gemv_q6_k_q8(e->gpu, qm, e->hq, e->head_logits) == 0) {
            const double copy_start = timed ? ops_profile_now() : 0;
            memcpy(logits, e->head_logits, (size_t)qm->out * sizeof(float));
            if (timed)
                fprintf(stderr, "head host quant_ms=%.4f copy_ms=%.4f\n",
                        (packed - start) * 1e3, (ops_profile_now() - copy_start) * 1e3);
            return;
        }
    }
    if (f->c->arch == ARCH_QWEN4EXP && !norm_w && !qm->had_block && !f->head_w && !e->fp16 &&
        e->act_f16 && lfm_engine_gpu_active(e) && (e->gpu_mode == 2 || n_toks >= e->gpu_min_n) &&
        e->x_is_gpu && e->ha_is_gpu && f->m->repack_is_gpu && qm->qs && qm->d &&
        qm->in == E && qm->out == f->c->n_vocab) {
        const size_t count = (size_t)n_toks * f->c->n_vocab;
        if (reserve_gpu_head_logits(e, count)) {
            const float *x_src = f->all_logits ? e->x : (e->x + (size_t)(f->n - 1) * E);
            q4_pack_ha_f16(x_src, E, n_toks, E, (uint16_t *)e->ha);
            mm_task task = { qm, e->head_logits, f->c->n_vocab };
            if (lfm_gpu_mm_q_f16(e->gpu, &task, 1, e->ha, E, n_toks) == 0) {
                if (f->c->final_logit_softcap > 0.0f) {
                    lfm_gpu_softcap(e->gpu, e->head_logits, n_toks, f->c->n_vocab, f->c->final_logit_softcap);
                    lfm_gpu_sync(e->gpu);
                }
                memcpy(logits, e->head_logits, count * sizeof(float));
                return;
            }
        }
    }
    if (e->gpu_head && !qm->had_block && f->all_logits && f->n > 1 && !f->head_w && !e->fp16 &&
        lfm_engine_gpu_active(e) && (e->gpu_mode == 2 || f->n >= e->gpu_min_n) &&
        e->x_is_gpu && e->hlast_is_gpu && e->hq_is_gpu && f->m->vec_is_gpu &&
        f->m->repack_is_gpu && qm->qs && qm->d && qm->in == E && qm->out == f->c->n_vocab &&
        (etype == GT_Q4_0 || etype == GT_Q4_1 || etype == GT_Q5_K || etype == GT_Q8_0)) {
        const size_t count = (size_t)n_toks * f->c->n_vocab;
        if (reserve_gpu_head_logits(e, count)) {
            mm_task task = { qm, e->head_logits, f->c->n_vocab };
            if (lfm_gpu_head_norm_quant(e->gpu, e->x, E, norm_w, e->hq, e->hlast,
                                       n_toks, E, f->c->eps) == 0 &&
                lfm_gpu_mm_async(e->gpu, &task, 1, e->hq, nb, n_toks) == 0 &&
                lfm_gpu_softcap(e->gpu, e->head_logits, n_toks, f->c->n_vocab,
                                f->c->final_logit_softcap) == 0 &&
                lfm_gpu_sync(e->gpu) == 0) {
                memcpy(logits, e->head_logits, count * sizeof(float));
                return;
            }
        }
    }
    /* The trunk or a failed head launch may still have queued work. */
    if (e->gpu_head && f->all_logits && lfm_engine_gpu_active(e) &&
        (e->gpu_mode == 2 || f->n >= e->gpu_min_n)) lfm_gpu_sync(e->gpu);
    const qmat *hqm = f->head_qm ? f->head_qm : (f->head_w ? NULL : &f->m->output_qm);
    const int had_head = (hqm && hqm->had_block);
    const int use_qm = (!e->fp16 && hqm && hqm->qs && hqm->d && hqm->in == E && hqm->out >= f->c->n_vocab);
    for (int t = 0; t < n_toks; t++) {
        int src_tok = f->all_logits ? t : (f->n - 1);
        float *hl = f->e->hlast + (size_t)t * E;
        if (f->c->arch == ARCH_QWEN4EXP && !norm_w)
            memcpy(hl, f->e->x + (size_t)src_tok * E, (size_t)E * sizeof(float));
        else
            rmsnorm(f->e->x + (size_t)src_tok * E, norm_w, hl, E, f->c->eps);
        if (!f->e->fp16 && !had_head)
            head_quantize_row(etype, use_qm, hl, f->e->hq, t, nb, nbk, E);
    }
    const float *head_input = e->hlast;
    int head_stride = E;
    if (had_head) {
        for (int t = 0; t < n_toks; t++) {
            float *dst = e->had + (size_t)t * e->maxk;
            memcpy(dst, e->hlast + (size_t)t * E, (size_t)E * sizeof(float));
            lfm_hadamard(dst, E, hqm->had_block, hqm->had_sign, 0);
            if (!e->fp16)
                head_quantize_row(etype, use_qm, dst, e->hq, t, nb, nbk, E);
        }
        head_input = e->had; head_stride = e->maxk;
    }
    hj_t j = { f, logits, n_toks, head_input, head_stride };
    pool_run(f->e->pool, head_job, &j);
}

/* ---------- gated short convolution ----------
 * in_proj output per token is [B | C | X] (3E). Bx = B*X, conv is causal depthwise with kernel K
 * over Bx, output = C * conv(Bx). State: the previous K-1 Bx rows per channel (time-major). */
static void conv_range(fw_t *f, const float *in, float *out, int lo, int hi) {
    const int E = f->c->n_embd, K = f->c->conv_k, n = f->n;
    const size_t conv_floats = (size_t)f->s->n_conv * (K - 1) * E;
    const size_t layer_off = (size_t)f->s->conv_idx[f->layer] * (K - 1) * E;
    float *st = f->s->conv + layer_off;
    const float *cwt = f->L->conv_t;
    int ch = lo;
#if defined(__AVX2__)
    if (cwt && K == 3) {
        for (; ch + 32 <= hi; ch += 32) {
            __m256 w00 = _mm256_loadu_ps(cwt + ch),      w01 = _mm256_loadu_ps(cwt + ch + 8);
            __m256 w02 = _mm256_loadu_ps(cwt + ch + 16), w03 = _mm256_loadu_ps(cwt + ch + 24);
            __m256 w10 = _mm256_loadu_ps(cwt + E + ch),      w11 = _mm256_loadu_ps(cwt + E + ch + 8);
            __m256 w12 = _mm256_loadu_ps(cwt + E + ch + 16), w13 = _mm256_loadu_ps(cwt + E + ch + 24);
            __m256 w20 = _mm256_loadu_ps(cwt + 2 * E + ch),      w21 = _mm256_loadu_ps(cwt + 2 * E + ch + 8);
            __m256 w22 = _mm256_loadu_ps(cwt + 2 * E + ch + 16), w23 = _mm256_loadu_ps(cwt + 2 * E + ch + 24);
            __m256 h00 = _mm256_loadu_ps(st + ch),      h01 = _mm256_loadu_ps(st + ch + 8);
            __m256 h02 = _mm256_loadu_ps(st + ch + 16), h03 = _mm256_loadu_ps(st + ch + 24);
            __m256 h10 = _mm256_loadu_ps(st + E + ch),      h11 = _mm256_loadu_ps(st + E + ch + 8);
            __m256 h12 = _mm256_loadu_ps(st + E + ch + 16), h13 = _mm256_loadu_ps(st + E + ch + 24);
            for (int t = 0; t < n; t++) {
                const float *row = in + (size_t)t * 3 * E + ch;
                float *orow = out + (size_t)t * E + ch;
                __m256 c0 = _mm256_mul_ps(_mm256_loadu_ps(row),      _mm256_loadu_ps(row + 2 * E));
                __m256 c1 = _mm256_mul_ps(_mm256_loadu_ps(row + 8),  _mm256_loadu_ps(row + 2 * E + 8));
                __m256 c2 = _mm256_mul_ps(_mm256_loadu_ps(row + 16), _mm256_loadu_ps(row + 2 * E + 16));
                __m256 c3 = _mm256_mul_ps(_mm256_loadu_ps(row + 24), _mm256_loadu_ps(row + 2 * E + 24));
                __m256 a0 = _mm256_fmadd_ps(w20, c0, _mm256_fmadd_ps(w10, h10, _mm256_mul_ps(w00, h00)));
                __m256 a1 = _mm256_fmadd_ps(w21, c1, _mm256_fmadd_ps(w11, h11, _mm256_mul_ps(w01, h01)));
                __m256 a2 = _mm256_fmadd_ps(w22, c2, _mm256_fmadd_ps(w12, h12, _mm256_mul_ps(w02, h02)));
                __m256 a3 = _mm256_fmadd_ps(w23, c3, _mm256_fmadd_ps(w13, h13, _mm256_mul_ps(w03, h03)));
                _mm256_storeu_ps(orow,      _mm256_mul_ps(_mm256_loadu_ps(row + E),      a0));
                _mm256_storeu_ps(orow + 8,  _mm256_mul_ps(_mm256_loadu_ps(row + E + 8),  a1));
                _mm256_storeu_ps(orow + 16, _mm256_mul_ps(_mm256_loadu_ps(row + E + 16), a2));
                _mm256_storeu_ps(orow + 24, _mm256_mul_ps(_mm256_loadu_ps(row + E + 24), a3));
                h00 = h10; h01 = h11; h02 = h12; h03 = h13;
                h10 = c0;  h11 = c1;  h12 = c2;  h13 = c3;
                if (f->conv_snaps) {
                    float *st_t = f->conv_snaps + (size_t)t * conv_floats + layer_off;
                    _mm256_storeu_ps(st_t + ch,          h00); _mm256_storeu_ps(st_t + ch + 8,      h01);
                    _mm256_storeu_ps(st_t + ch + 16,     h02); _mm256_storeu_ps(st_t + ch + 24,     h03);
                    _mm256_storeu_ps(st_t + E + ch,      h10); _mm256_storeu_ps(st_t + E + ch + 8,  h11);
                    _mm256_storeu_ps(st_t + E + ch + 16, h12); _mm256_storeu_ps(st_t + E + ch + 24, h13);
                }
            }
            _mm256_storeu_ps(st + ch,      h00); _mm256_storeu_ps(st + ch + 8,      h01);
            _mm256_storeu_ps(st + ch + 16, h02); _mm256_storeu_ps(st + ch + 24,     h03);
            _mm256_storeu_ps(st + E + ch,      h10); _mm256_storeu_ps(st + E + ch + 8,  h11);
            _mm256_storeu_ps(st + E + ch + 16, h12); _mm256_storeu_ps(st + E + ch + 24, h13);
        }
    }
    if (cwt) {
        for (; ch + 8 <= hi; ch += 8) {
            __m256 hist[16], wv[16];
            for (int k = 0; k < K; k++) wv[k] = _mm256_loadu_ps(cwt + (size_t)k * E + ch);
            for (int k = 0; k < K - 1; k++) hist[k] = _mm256_loadu_ps(st + (size_t)k * E + ch);
            for (int t = 0; t < n; t++) {
                const float *row = in + (size_t)t * 3 * E + ch;
                __m256 cur = _mm256_mul_ps(_mm256_loadu_ps(row), _mm256_loadu_ps(row + 2 * E));
                __m256 acc = _mm256_setzero_ps();
                for (int k = 0; k < K - 1; k++) acc = _mm256_fmadd_ps(wv[k], hist[k], acc);
                acc = _mm256_fmadd_ps(wv[K - 1], cur, acc);
                _mm256_storeu_ps(out + (size_t)t * E + ch, _mm256_mul_ps(_mm256_loadu_ps(row + E), acc));
                for (int k = 0; k < K - 2; k++) hist[k] = hist[k + 1];
                hist[K - 2] = cur;
                if (f->conv_snaps) {
                    float *st_t = f->conv_snaps + (size_t)t * conv_floats + layer_off;
                    for (int k = 0; k < K - 1; k++) _mm256_storeu_ps(st_t + (size_t)k * E + ch, hist[k]);
                }
            }
            for (int k = 0; k < K - 1; k++) _mm256_storeu_ps(st + (size_t)k * E + ch, hist[k]);
        }
    }
#endif
    const float *cw = f->L->conv;
    for (; ch < hi; ch++) {
        float hist[16]; const float *w = cw + (size_t)ch * K;
        for (int k = 0; k < K - 1; k++) hist[k] = st[(size_t)k * E + ch];
        for (int t = 0; t < n; t++) {
            const float *row = in + (size_t)t * 3 * E;
            float cur = row[ch] * row[2 * E + ch], acc = 0.0f;
            for (int k = 0; k < K - 1; k++) acc = fmaf(w[k], hist[k], acc);
            acc = fmaf(w[K - 1], cur, acc);
            out[(size_t)t * E + ch] = row[E + ch] * acc;
            for (int k = 0; k < K - 2; k++) hist[k] = hist[k + 1];
            hist[K - 2] = cur;
            if (f->conv_snaps) {
                float *st_t = f->conv_snaps + (size_t)t * conv_floats + layer_off;
                for (int k = 0; k < K - 1; k++) st_t[(size_t)k * E + ch] = hist[k];
            }
        }
        for (int k = 0; k < K - 1; k++) st[(size_t)k * E + ch] = hist[k];
    }
}

typedef struct { fw_t *f; const float *in; float *out; } cj_t;
static void conv_job(void *c, int tid, int nth) {
    (void)tid; (void)nth;
    cj_t *j = c; fw_t *f = j->f; const int E = f->c->n_embd;
    int lo, hi;
    while (pool_next(f->e->pool, E, 64, &lo, &hi))
        conv_range(f, j->in, j->out, lo, hi);
}
void ops_conv(fw_t *f, const float *in, float *out) {
    if (f->n <= 2 || pool_size(f->e->pool) == 1) {
        conv_range(f, in, out, 0, f->c->n_embd);
        return;
    }
    cj_t j = { f, in, out };
    pool_run(f->e->pool, conv_job, &j);
}

/* ---------- Qwen3.5 split_q_gate & Gated DeltaNet (GDN) ---------- */
static void job_split_q_gate(fw_t *f, int t) {
    const int H = f->c->n_head, D = lfm_layer_head_dim(f->c, f->layer);
    const float *sp = f->src + (size_t)t * 2 * H * D;
    float *dp = f->dst + (size_t)t * f->ld_dst;
    for (int h = 0; h < H; h++)
        memcpy(dp + (size_t)h * D, sp + (size_t)h * 2 * D, (size_t)D * sizeof(float));
}
void ops_split_q_gate(fw_t *f, const float *src, float *dst, int ld_dst) {
    if (gpu_pipeline_active(f)) {
        const int H = f->c->n_head, D = lfm_layer_head_dim(f->c, f->layer);
        if (lfm_gpu_split_q_gate(f->e->gpu, src, 2 * H * D, dst, ld_dst, f->n, H, D) == 0) return;
    }
    f->src = src; f->dst = dst; f->ld_dst = ld_dst;
    run_tokens(f, job_split_q_gate);
}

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

static void job_gdn_prep_xn(fw_t *f, int t) {
    const int E = f->c->n_embd;
    rmsnorm(f->e->x + (size_t)t * E, f->L->attn_norm, f->dst + (size_t)t * E, E, f->c->eps);
}
typedef struct { fw_t *f; const float *xn; float *dec, *bet; int xn_stride; } gdn_prep_j_t;
static void gdn_prep_job(void *ctx, int tid, int nth) {
    (void)tid; (void)nth;
    gdn_prep_j_t *j = ctx; fw_t *f = j->f;
    const lfm_config *c = f->c; const lfm_layer *L = f->L;
    const int E = c->n_embd, Hv = c->ssm_dt_rank, n = f->n;
    int lo, hi;
    while (pool_next_guided(f->e->pool, Hv, 2, 1, &lo, &hi)) {
        for (int hv = lo; hv < hi; hv++) {
            const float *aw = L->ssm_alpha + (size_t)hv * E;
            const float *bw = L->ssm_beta  + (size_t)hv * E;
            const float dt = L->ssm_dt[hv], a = L->ssm_a[hv];
            gdn_project_strided(j->xn, aw, bw, E, n, dt, a,
                                j->dec + hv, j->bet + hv, Hv, 1, j->xn_stride);
        }
    }
}
void ops_gdn_prep_alpha_beta(fw_t *f, float *dec, float *bet) {
    const int n = f->n, Hv = f->c->ssm_dt_rank, E = f->c->n_embd;
    if (n <= 0 || Hv <= 0) return;
    float *xn_buf = f->e->b[2];
    if (n >= 4 && pool_size(f->e->pool) > 1) {
        f->dst = xn_buf;
        run_tokens(f, job_gdn_prep_xn);
    } else {
        for (int t = 0; t < n; t++)
            rmsnorm(f->e->x + (size_t)t * E, f->L->attn_norm, xn_buf + (size_t)t * E, E, f->c->eps);
    }
    gdn_prep_j_t j = { f, xn_buf, dec, bet, E };
    pool_run(f->e->pool, gdn_prep_job, &j);
}

/* Caller supplies the unrotated RMS-normalized input, with explicit row stride. */
void ops_gdn_prep_from_norm(fw_t *f, const float *xn, int xn_stride, float *dec, float *bet) {
    if (f->n <= 0 || f->c->ssm_dt_rank <= 0) return;
    gdn_prep_j_t j = { f, xn, dec, bet, xn_stride };
    pool_run(f->e->pool, gdn_prep_job, &j);
}

typedef struct { fw_t *f; float *qkv, *st; } gdn_conv_j_t;
static void gdn_conv_range(fw_t *f, float *qkv, float *st, int lo, int hi) {
    const lfm_config *c = f->c;
    const int n = f->n, K = c->conv_k, C = c->ssm_conv_channels;
    const size_t conv_floats = f->conv_bytes / sizeof(float);
    const size_t layer_off = (size_t)f->s->n_conv * (K - 1) * c->n_embd +
                             (size_t)f->s->gdn_idx[f->layer] * (K - 1) * C;
    const float *cwt = f->L->conv_t;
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
    const float *cw = f->L->conv;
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
static void gdn_conv_job(void *ctx, int tid, int nth) {
    (void)tid; (void)nth;
    gdn_conv_j_t *j = ctx;
    const int C = j->f->c->ssm_conv_channels;
    int lo, hi;
    while (pool_next(j->f->e->pool, C, 256, &lo, &hi))
        gdn_conv_range(j->f, j->qkv, j->st, lo, hi);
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
static void job_gdn_l2_qk(fw_t *f, int t) {
    const lfm_config *c = f->c;
    const int Hk = c->ssm_n_group, S = c->ssm_d_state, C = c->ssm_conv_channels;
    const float qsc = 1.0f / sqrtf((float)S), eps = c->eps;
    gdn_l2_qk_vec(f->dst + (size_t)t * C, Hk, S, qsc, eps, 0, 2 * Hk);
}
static void gdn_l2_qk_hk_job(void *ctx, int tid, int nth) {
    (void)tid; (void)nth;
    fw_t *f = ctx;
    const lfm_config *c = f->c;
    const int Hk = c->ssm_n_group, S = c->ssm_d_state;
    const float qsc = 1.0f / sqrtf((float)S), eps = c->eps;
    int lo, hi;
    while (pool_next(f->e->pool, 2 * Hk, 4, &lo, &hi))
        gdn_l2_qk_vec(f->dst, Hk, S, qsc, eps, lo, hi);
}
void ops_gdn_conv_silu_qk(fw_t *f, float *qkv, float *conv_state) {
    if (pool_size(f->e->pool) == 1) {
        gdn_conv_range(f, qkv, conv_state, 0, f->c->ssm_conv_channels);
    } else {
        gdn_conv_j_t j = { f, qkv, conv_state };
        pool_run(f->e->pool, gdn_conv_job, &j);
    }
    f->dst = qkv;
    if (f->n == 1 && pool_size(f->e->pool) > 1) {
        pool_run(f->e->pool, gdn_l2_qk_hk_job, f);
    } else {
        run_tokens(f, job_gdn_l2_qk);
    }
}

typedef struct { fw_t *f; const float *qkv, *dec, *bet; float *state, *out; } gdn_step_j_t;
static void gdn_step_job(void *ctx, int tid, int nth) {
    (void)tid; (void)nth;
    gdn_step_j_t *j = ctx; fw_t *f = j->f; const lfm_config *c = f->c;
    const int Hk = c->ssm_n_group, Hv = c->ssm_dt_rank, S = c->ssm_d_state, C = c->ssm_conv_channels;
    const int n = f->n, qk_off = Hk * S, v_off = 2 * Hk * S;
    const size_t gi_off = (f->gdn_in_state || f->gdn_verify)
        ? (size_t)f->s->gdn_idx[f->layer] * Hv * S * S : 0;
    const float *src_state = f->gdn_in_state ? (f->gdn_in_state + gi_off) : j->state;
    float *dst_state = f->gdn_verify ? (f->gdn_verify + gi_off) : j->state;
    const int RB = 8;
    int lo, hi;
    while (pool_next_guided(f->e->pool, Hv, 2, 1, &lo, &hi)) {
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
void ops_gdn_step(fw_t *f, const float *qkv, const float *dec, const float *bet, float *state, float *out) {
    if (f->gdn_log && f->n > 0) {
        const lfm_config *c = f->c;
        const int C = c->ssm_conv_channels, Hv = c->ssm_dt_rank;
        const int gi = f->s->gdn_idx[f->layer];
        const int cap = f->gdn_log_cap;
        const size_t layer_stride = (size_t)cap * (size_t)(C + 2 * Hv);
        float *base = f->gdn_log + (size_t)gi * layer_stride;
        float *lq = base + (size_t)f->gdn_log_t0 * C;
        float *ld = base + (size_t)cap * C + (size_t)f->gdn_log_t0 * Hv;
        float *lb = base + (size_t)cap * (C + Hv) + (size_t)f->gdn_log_t0 * Hv;
        memcpy(lq, qkv, (size_t)f->n * C * sizeof(float));
        memcpy(ld, dec, (size_t)f->n * Hv * sizeof(float));
        memcpy(lb, bet, (size_t)f->n * Hv * sizeof(float));
    }
    gdn_step_j_t j = { f, qkv, dec, bet, state, out };
    pool_run(f->e->pool, gdn_step_job, &j);
}

static void gdn_norm_gate_hv(const lfm_config *c, const lfm_layer *L,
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
static void job_gdn_norm_gate(fw_t *f, int t) {
    const lfm_config *c = f->c;
    const int Hv = c->ssm_dt_rank, DI = c->ssm_d_inner;
    gdn_norm_gate_hv(c, f->L, f->src + (size_t)t * DI, f->src2 + (size_t)t * DI,
                     f->dst + (size_t)t * DI, 0, Hv);
}
static void gdn_norm_gate_hv_job(void *ctx, int tid, int nth) {
    (void)tid; (void)nth;
    fw_t *f = ctx;
    const int Hv = f->c->ssm_dt_rank;
    int lo, hi;
    while (pool_next(f->e->pool, Hv, 4, &lo, &hi))
        gdn_norm_gate_hv(f->c, f->L, f->src, f->src2, f->dst, lo, hi);
}
void ops_gdn_norm_gate(fw_t *f, const float *o, const float *z, float *dst) {
    f->src = o; f->src2 = z; f->dst = dst;
    if (f->n == 1 && pool_size(f->e->pool) > 1) {
        pool_run(f->e->pool, gdn_norm_gate_hv_job, f);
    } else {
        run_tokens(f, job_gdn_norm_gate);
    }
}

/* ---------- attention ---------- */
static void job_qk(fw_t *f, int t) {
    const lfm_config *c = f->c; const lfm_layer *L = f->L;
    const int H = c->n_head, KV = lfm_layer_kv_head(c, f->layer), D = lfm_layer_head_dim(c, f->layer), p = f->pos0 + t;
    const int rd = c->window[f->layer] ? (c->rope_dim_swa > 0 ? c->rope_dim_swa : D) : (c->rope_dim > 0 ? c->rope_dim : D);
    const int r2 = rd / 2;
    float *q = (float *)f->src + (size_t)t * H * D;
    float *k = f->kv_readonly ? NULL : (f->dst + (size_t)t * KV * D);
    const float *v = f->kv_readonly ? NULL : (f->src2 + (size_t)t * KV * D);
    void *kc_buf = NULL, *vc_buf = NULL;
    int slot = 0;
    const size_t kvd = (size_t)KV * D;
    if (!f->kv_readonly) {
        const int a = f->kc_override ? 0 : f->s->attn_idx[f->layer];
        const int win = c->window[f->layer];
        const int cap_a = f->kc_override ? f->kv_cap_override : f->s->cap_a[a];
        kc_buf = f->kc_override ? (void *)f->kc_override : f->s->kc[a];
        vc_buf = f->vc_override ? (void *)f->vc_override : f->s->vc[a];
        slot = win ? (p % cap_a) : p;
        /* Write V to vc BEFORE mutating k in-place (supports k_eq_v where v == k). */
        if (c->v_norm) {
            float vn_buf[LFM_MAX_HEAD_DIM];
            if (f->s->kv_eb == 2) {
                uint16_t *vd = (uint16_t *)vc_buf + (size_t)slot * kvd;
                for (int kvh = 0; kvh < KV; kvh++) {
                    rmsnorm(v + (size_t)kvh * D, NULL, vn_buf, D, c->eps);
                    for (int d = 0; d < D; d++) vd[(size_t)kvh * D + d] = lf_f32_to_f16(vn_buf[d]);
                }
            } else {
                float *vd = (float *)vc_buf + (size_t)slot * kvd;
                for (int kvh = 0; kvh < KV; kvh++)
                    rmsnorm(v + (size_t)kvh * D, NULL, vd + (size_t)kvh * D, D, c->eps);
            }
        } else if (f->s->kv_eb == 2) {
            uint16_t *vd = (uint16_t *)vc_buf + (size_t)slot * kvd;
            size_t i = 0;
#if defined(__F16C__) && defined(__AVX2__)
            for (; i + 8 <= kvd; i += 8)
                _mm_storeu_si128((__m128i *)(vd + i), _mm256_cvtps_ph(_mm256_loadu_ps(v + i), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
#endif
            for (; i < kvd; i++) vd[i] = lf_f32_to_f16(v[i]);
        } else {
            memcpy((float *)vc_buf + (size_t)slot * kvd, v, sizeof(float) * kvd);
        }
    }

    const double *ifreq = f->ifreq_override ? f->ifreq_override : (c->window[f->layer] ? f->e->inv_freq_swa : f->e->inv_freq);
    float cs[LFM_MAX_HEAD_DIM / 2], sn[LFM_MAX_HEAD_DIM / 2];
    int rope_base = p, image_row = 0, image_col = 0;
    if (f->s && f->s->image_width && p >= f->s->image_start) {
        const int start = f->s->image_start, width = f->s->image_width, height = f->s->image_height;
        const int i = p - start;
        if (i < width * height) {
            rope_base = start;
            image_row = i / width;
            image_col = i % width;
        } else {
            rope_base -= width * height - (width > height ? width : height);
        }
    }
    for (int j = 0; j < r2; j++) {
        int position = rope_base;
        if (image_row && j % 3 == 1 && j / 3 < c->mrope_sections[1]) position += image_row;
        if (image_col && j % 3 == 2 && j / 3 < c->mrope_sections[2]) position += image_col;
        double angle = (double)position * ifreq[j];
        cs[j] = (float)cos(angle);
        sn[j] = (float)sin(angle);
    }
    const int n_hh = f->kv_readonly ? H : (H + KV);
    for (int hh = 0; hh < n_hh; hh++) {
        float *x = hh < H ? q + (size_t)hh * D : k + (size_t)(hh - H) * D;
        const float *nw = hh < H ? L->q_norm : L->k_norm;
        if (nw) rmsnorm(x, nw, x, D, c->eps);
        int j = 0;
#if defined(__AVX2__)
        for (; j + 8 <= r2; j += 8) {
            __m256 x0 = _mm256_loadu_ps(x + j), x1 = _mm256_loadu_ps(x + j + r2);
            __m256 c0 = _mm256_loadu_ps(cs + j), s0 = _mm256_loadu_ps(sn + j);
            _mm256_storeu_ps(x + j,      _mm256_sub_ps(_mm256_mul_ps(x0, c0), _mm256_mul_ps(x1, s0)));
            _mm256_storeu_ps(x + j + r2, _mm256_add_ps(_mm256_mul_ps(x0, s0), _mm256_mul_ps(x1, c0)));
        }
#endif
        for (; j < r2; j++) {
            float x0 = x[j], x1 = x[j + r2];
            x[j] = x0 * cs[j] - x1 * sn[j];
            x[j + r2] = x0 * sn[j] + x1 * cs[j];
        }
    }
    if (!f->kv_readonly) {
        if (f->s->kv_eb == 2) {
            uint16_t *kd = (uint16_t *)kc_buf + (size_t)slot * kvd;
            size_t i = 0;
#if defined(__F16C__) && defined(__AVX2__)
            for (; i + 8 <= kvd; i += 8)
                _mm_storeu_si128((__m128i *)(kd + i), _mm256_cvtps_ph(_mm256_loadu_ps(k + i), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
#endif
            for (; i < kvd; i++) kd[i] = lf_f32_to_f16(k[i]);
        } else {
            memcpy((float *)kc_buf + (size_t)slot * kvd, k, sizeof(float) * kvd);
        }
    }
}
void ops_qk_prep(fw_t *f, float *q, float *k, const float *v) {
    f->src = q; f->dst = k; f->src2 = v;
    run_tokens(f, job_qk);
}

/* ---------- 1-pass Online Softmax FlashAttention & Flash-Decoding ---------- */
#define ATTN_BT 8

#if defined(__AVX2__)
static inline __m128 hsum4_256_ps(__m256 s0, __m256 s1, __m256 s2, __m256 s3) {
    __m128 t0 = _mm_add_ps(_mm256_castps256_ps128(s0), _mm256_extractf128_ps(s0, 1));
    __m128 t1 = _mm_add_ps(_mm256_castps256_ps128(s1), _mm256_extractf128_ps(s1, 1));
    __m128 t2 = _mm_add_ps(_mm256_castps256_ps128(s2), _mm256_extractf128_ps(s2, 1));
    __m128 t3 = _mm_add_ps(_mm256_castps256_ps128(s3), _mm256_extractf128_ps(s3, 1));
    _MM_TRANSPOSE4_PS(t0, t1, t2, t3);
    return _mm_add_ps(_mm_add_ps(t0, t2), _mm_add_ps(t1, t3));
}
#endif

static inline const float *unpack_kv_f32(const void *base, size_t off, int D, int kv_eb, float *buf) {
    if (kv_eb == 4) return (const float *)base + off;
    const uint16_t *h = (const uint16_t *)base + off;
    int d = 0;
#if defined(__F16C__) && defined(__AVX2__)
    for (; d + 8 <= D; d += 8)
        _mm256_storeu_ps(buf + d, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(h + d))));
#endif
    for (; d < D; d++) buf[d] = lf_f16_to_f32(h[d]);
    return buf;
}

static inline float exp_fast1(float x) {
#if defined(__AVX2__)
    return _mm256_cvtss_f32(exp256_ps(_mm256_set1_ps(x)));
#else
    return expf(x);
#endif
}

/* Computes 256-key L1-tiled FlashAttention-2 chunk [kp_lo, kp_hi) for bt tokens (1..ATTN_BT) and nh heads (1..4). */
static void attn_chunk_tile(const fw_t *f, int a, int win, int cap_a, int kvh, int h0, int nh,
                            int tb, int bt, int kp_lo, int kp_hi, const float *q_all, float scale,
                            float m_out[][4], float l_out[][4], float acc_out[][4][LFM_MAX_HEAD_DIM], int has_out[]) {
    const int H = f->c->n_head, KV = lfm_layer_kv_head(f->c, f->layer), D = lfm_layer_head_dim(f->c, f->layer), kv_eb = f->s->kv_eb;
    const void *kc = f->kc_override ? f->kc_override : f->s->kc[a];
    const void *vc = f->vc_override ? f->vc_override : f->s->vc[a];
    const int clen = kp_hi - kp_lo;
    int vlen[ATTN_BT];
    const float *qp[ATTN_BT][4];
    for (int u = 0; u < bt; u++) {
        int lim = f->kv_limit > 0 ? f->kv_limit : (f->pos0 + tb + u + 1);
        if (lim > kp_hi) lim = kp_hi;
        vlen[u] = lim > kp_lo ? lim - kp_lo : 0;
        has_out[u] = vlen[u] > 0;
        for (int r = 0; r < 4; r++) {
            int hr = r < nh ? r : 0;
            qp[u][r] = q_all + ((size_t)(tb + u) * H + h0 + hr) * D;
        }
    }

    /* 1. Q @ K^T -> sc[u][r][0..clen-1], reading & unpacking each K row once across all bt * nh queries */
    _Alignas(32) float sc[ATTN_BT][4][LFM_KV_CHUNK];
    float kf_buf[LFM_MAX_HEAD_DIM];
    const __m128 vscale = _mm_set1_ps(scale);

    int i = 0;
#if defined(__AVX2__) && defined(__F16C__)
    if (kv_eb == 2 && bt == 1) {
        const float *q0 = qp[0][0], *q1 = qp[0][1], *q2 = qp[0][2], *q3 = qp[0][3];
        for (; i + 2 <= clen; i += 2) {
            if (i >= vlen[0]) {
                sc[0][0][i] = -INFINITY; sc[0][1][i] = -INFINITY;
                sc[0][2][i] = -INFINITY; sc[0][3][i] = -INFINITY;
                sc[0][0][i + 1] = -INFINITY; sc[0][1][i + 1] = -INFINITY;
                sc[0][2][i + 1] = -INFINITY; sc[0][3][i + 1] = -INFINITY;
                continue;
            }
            const int kp0 = kp_lo + i, slot0 = win ? (kp0 % cap_a) : kp0;
            const int kp1 = kp_lo + i + 1, slot1 = win ? (kp1 % cap_a) : kp1;
            const uint16_t *k0_ptr = (const uint16_t *)kc + ((size_t)slot0 * KV + kvh) * D;
            const uint16_t *k1_ptr = (const uint16_t *)kc + ((size_t)slot1 * KV + kvh) * D;

            __m256 s00 = _mm256_setzero_ps(), s01 = _mm256_setzero_ps();
            __m256 s10 = _mm256_setzero_ps(), s11 = _mm256_setzero_ps();
            __m256 s20 = _mm256_setzero_ps(), s21 = _mm256_setzero_ps();
            __m256 s30 = _mm256_setzero_ps(), s31 = _mm256_setzero_ps();

            for (int d = 0; d < D; d += 8) {
                __m256 kv0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(k0_ptr + d)));
                __m256 kv1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(k1_ptr + d)));
                __m256 qv0 = _mm256_loadu_ps(q0 + d);
                __m256 qv1 = _mm256_loadu_ps(q1 + d);
                __m256 qv2 = _mm256_loadu_ps(q2 + d);
                __m256 qv3 = _mm256_loadu_ps(q3 + d);

                s00 = _mm256_fmadd_ps(qv0, kv0, s00);
                s01 = _mm256_fmadd_ps(qv0, kv1, s01);
                s10 = _mm256_fmadd_ps(qv1, kv0, s10);
                s11 = _mm256_fmadd_ps(qv1, kv1, s11);
                s20 = _mm256_fmadd_ps(qv2, kv0, s20);
                s21 = _mm256_fmadd_ps(qv2, kv1, s21);
                s30 = _mm256_fmadd_ps(qv3, kv0, s30);
                s31 = _mm256_fmadd_ps(qv3, kv1, s31);
            }

            __m128 sum00 = _mm_add_ps(_mm256_castps256_ps128(s00), _mm256_extractf128_ps(s00, 1));
            __m128 sum10 = _mm_add_ps(_mm256_castps256_ps128(s10), _mm256_extractf128_ps(s10, 1));
            __m128 sum20 = _mm256_castps256_ps128(s20), sum30 = _mm256_castps256_ps128(s30);
            sum20 = _mm_add_ps(sum20, _mm256_extractf128_ps(s20, 1));
            sum30 = _mm_add_ps(sum30, _mm256_extractf128_ps(s30, 1));
            _MM_TRANSPOSE4_PS(sum00, sum10, sum20, sum30);
            __m128 tot0 = _mm_mul_ps(_mm_add_ps(_mm_add_ps(sum00, sum20), _mm_add_ps(sum10, sum30)), vscale);
            float tmp0[4]; _mm_storeu_ps(tmp0, tot0);
            for (int r = 0; r < nh; r++) sc[0][r][i] = tmp0[r];

            if (i + 1 < vlen[0]) {
                __m128 sum01 = _mm_add_ps(_mm256_castps256_ps128(s01), _mm256_extractf128_ps(s01, 1));
                __m128 sum11 = _mm_add_ps(_mm256_castps256_ps128(s11), _mm256_extractf128_ps(s11, 1));
                __m128 sum21 = _mm256_castps256_ps128(s21), sum31 = _mm256_castps256_ps128(s31);
                sum21 = _mm_add_ps(sum21, _mm256_extractf128_ps(s21, 1));
                sum31 = _mm_add_ps(sum31, _mm256_extractf128_ps(s31, 1));
                _MM_TRANSPOSE4_PS(sum01, sum11, sum21, sum31);
                __m128 tot1 = _mm_mul_ps(_mm_add_ps(_mm_add_ps(sum01, sum21), _mm_add_ps(sum11, sum31)), vscale);
                float tmp1[4]; _mm_storeu_ps(tmp1, tot1);
                for (int r = 0; r < nh; r++) sc[0][r][i + 1] = tmp1[r];
            } else {
                for (int r = 0; r < nh; r++) sc[0][r][i + 1] = -INFINITY;
            }
        }
    }
#endif

    for (; i < clen; i++) {
        const int kp = kp_lo + i, slot = win ? (kp % cap_a) : kp;
        const float *kf = unpack_kv_f32(kc, ((size_t)slot * KV + kvh) * D, D, kv_eb, kf_buf);
#if defined(__AVX2__)
        for (int u = 0; u < bt; u++) {
            if (i >= vlen[u]) continue;
            const float *q0 = qp[u][0], *q1 = qp[u][1], *q2 = qp[u][2], *q3 = qp[u][3];
            __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
            __m256 s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
            for (int d = 0; d < D; d += 8) {
                __m256 kv = _mm256_loadu_ps(kf + d);
                s0 = _mm256_fmadd_ps(_mm256_loadu_ps(q0 + d), kv, s0);
                s1 = _mm256_fmadd_ps(_mm256_loadu_ps(q1 + d), kv, s1);
                s2 = _mm256_fmadd_ps(_mm256_loadu_ps(q2 + d), kv, s2);
                s3 = _mm256_fmadd_ps(_mm256_loadu_ps(q3 + d), kv, s3);
            }
            __m128 vs = _mm_mul_ps(hsum4_256_ps(s0, s1, s2, s3), vscale);
            float tmp[4]; _mm_storeu_ps(tmp, vs);
            for (int r = 0; r < nh; r++) sc[u][r][i] = tmp[r];
        }
#else
        for (int u = 0; u < bt; u++) {
            if (i >= vlen[u]) continue;
            for (int r = 0; r < nh; r++) sc[u][r][i] = dot_f32(qp[u][r], kf, D) * scale;
        }
#endif
    }

    /* 2. Vectorized block softmax: m_out, sc <- exp(sc - m_out), l_out = sum(sc) */
    for (int u = 0; u < bt; u++) {
        const int vl = vlen[u];
        if (vl <= 0) continue;
        for (int r = 0; r < nh; r++) {
            float *sr = sc[u][r];
#if defined(__AVX2__)
            __m256 vmax = _mm256_set1_ps(-INFINITY);
            int i = 0;
            for (; i + 8 <= vl; i += 8) vmax = _mm256_max_ps(vmax, _mm256_load_ps(sr + i));
            __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
            m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
            m128 = _mm_max_ss(m128, _mm_shuffle_ps(m128, m128, 1));
            float mx = _mm_cvtss_f32(m128);
            for (; i < vl; i++) if (sr[i] > mx) mx = sr[i];
            for (int pad = vl; pad < ((vl + 7) & ~7); pad++) sr[pad] = -INFINITY;
            __m256 vmx = _mm256_set1_ps(mx), vsum = _mm256_setzero_ps();
            for (i = 0; i < vl; i += 8) {
                __m256 p = exp256_ps(_mm256_sub_ps(_mm256_load_ps(sr + i), vmx));
                _mm256_store_ps(sr + i, p);
                vsum = _mm256_add_ps(vsum, p);
            }
            m_out[u][r] = mx;
            l_out[u][r] = hsum256_ps(vsum);
#else
            float mx = -INFINITY;
            for (int i = 0; i < vl; i++) if (sr[i] > mx) mx = sr[i];
            float sum = 0.0f;
            for (int i = 0; i < vl; i++) { sr[i] = exp_fast1(sr[i] - mx); sum += sr[i]; }
            m_out[u][r] = mx;
            l_out[u][r] = sum;
#endif
        }
    }

    /* 3. Register-resident P @ V: unpack V in 64-row sub-tiles (16 KiB for D=64) so each query keeps 8 YMMs in regs */
#if defined(__AVX2__)
    float vf_tile[64][LFM_MAX_HEAD_DIM];
    for (int u = 0; u < bt; u++)
        if (has_out[u])
            for (int r = 0; r < nh; r++)
                memset(acc_out[u][r], 0, sizeof(float) * (size_t)D);
    for (int i0 = 0; i0 < clen; i0 += 64) {
        const int ilim = clen - i0 < 64 ? clen - i0 : 64;
        for (int ii = 0; ii < ilim; ii++) {
            const int kp = kp_lo + i0 + ii, slot = win ? (kp % cap_a) : kp;
            const size_t off = ((size_t)slot * KV + kvh) * D;
            if (kv_eb == 4) memcpy(vf_tile[ii], (const float *)vc + off, sizeof(float) * (size_t)D);
            else unpack_kv_f32(vc, off, D, kv_eb, vf_tile[ii]);
        }
        for (int u = 0; u < bt; u++) {
            int ulim = vlen[u] - i0;
            if (ulim <= 0) continue;
            if (ulim > ilim) ulim = ilim;
            for (int r = 0; r < nh; r++) {
                const float *sr = sc[u][r] + i0;
                for (int d0 = 0; d0 < D; d0 += 64) {
                    const int drem = D - d0;
                    if (drem >= 64) {
                        __m256 a0 = _mm256_loadu_ps(acc_out[u][r] + d0);
                        __m256 a1 = _mm256_loadu_ps(acc_out[u][r] + d0 + 8);
                        __m256 a2 = _mm256_loadu_ps(acc_out[u][r] + d0 + 16);
                        __m256 a3 = _mm256_loadu_ps(acc_out[u][r] + d0 + 24);
                        __m256 a4 = _mm256_loadu_ps(acc_out[u][r] + d0 + 32);
                        __m256 a5 = _mm256_loadu_ps(acc_out[u][r] + d0 + 40);
                        __m256 a6 = _mm256_loadu_ps(acc_out[u][r] + d0 + 48);
                        __m256 a7 = _mm256_loadu_ps(acc_out[u][r] + d0 + 56);
                        for (int ii = 0; ii < ulim; ii++) {
                            float w = sr[ii];
                            if (w == 0.0f) continue;
                            __m256 vw = _mm256_set1_ps(w);
                            const float *vp = vf_tile[ii] + d0;
                            a0 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vp),      a0);
                            a1 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vp + 8),  a1);
                            a2 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vp + 16), a2);
                            a3 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vp + 24), a3);
                            a4 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vp + 32), a4);
                            a5 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vp + 40), a5);
                            a6 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vp + 48), a6);
                            a7 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vp + 56), a7);
                        }
                        _mm256_storeu_ps(acc_out[u][r] + d0,      a0);
                        _mm256_storeu_ps(acc_out[u][r] + d0 + 8,  a1);
                        _mm256_storeu_ps(acc_out[u][r] + d0 + 16, a2);
                        _mm256_storeu_ps(acc_out[u][r] + d0 + 24, a3);
                        _mm256_storeu_ps(acc_out[u][r] + d0 + 32, a4);
                        _mm256_storeu_ps(acc_out[u][r] + d0 + 40, a5);
                        _mm256_storeu_ps(acc_out[u][r] + d0 + 48, a6);
                        _mm256_storeu_ps(acc_out[u][r] + d0 + 56, a7);
                    } else {
                        /* D == 32 tail */
                        __m256 a0 = _mm256_loadu_ps(acc_out[u][r] + d0);
                        __m256 a1 = _mm256_loadu_ps(acc_out[u][r] + d0 + 8);
                        __m256 a2 = _mm256_loadu_ps(acc_out[u][r] + d0 + 16);
                        __m256 a3 = _mm256_loadu_ps(acc_out[u][r] + d0 + 24);
                        for (int ii = 0; ii < ulim; ii++) {
                            float w = sr[ii];
                            if (w == 0.0f) continue;
                            __m256 vw = _mm256_set1_ps(w);
                            const float *vp = vf_tile[ii] + d0;
                            a0 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vp),      a0);
                            a1 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vp + 8),  a1);
                            a2 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vp + 16), a2);
                            a3 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vp + 24), a3);
                        }
                        _mm256_storeu_ps(acc_out[u][r] + d0,      a0);
                        _mm256_storeu_ps(acc_out[u][r] + d0 + 8,  a1);
                        _mm256_storeu_ps(acc_out[u][r] + d0 + 16, a2);
                        _mm256_storeu_ps(acc_out[u][r] + d0 + 24, a3);
                    }
                }
            }
        }
    }
#else
    float vf_buf[LFM_MAX_HEAD_DIM];
    for (int u = 0; u < bt; u++)
        if (has_out[u])
            for (int r = 0; r < nh; r++)
                memset(acc_out[u][r], 0, sizeof(float) * (size_t)D);
    for (int i = 0; i < clen; i++) {
        const int kp = kp_lo + i, slot = win ? (kp % cap_a) : kp;
        const float *vf = unpack_kv_f32(vc, ((size_t)slot * KV + kvh) * D, D, kv_eb, vf_buf);
        for (int u = 0; u < bt; u++) {
            if (i >= vlen[u]) continue;
            for (int r = 0; r < nh; r++) {
                float w = sc[u][r][i];
                if (w == 0.0f) continue;
                for (int d = 0; d < D; d++) acc_out[u][r][d] = fmaf(w, vf[d], acc_out[u][r][d]);
            }
        }
    }
#endif
}

static inline void attn_merge_4h(int nh, int D, float *m_tot, float *l_tot, float acc_tot[][LFM_MAX_HEAD_DIM],
                                 const float *m_c, const float *l_c, float acc_c[][LFM_MAX_HEAD_DIM], int *init) {
    if (!*init) {
        *init = 1;
        for (int r = 0; r < nh; r++) {
            m_tot[r] = m_c[r]; l_tot[r] = l_c[r];
            memcpy(acc_tot[r], acc_c[r], sizeof(float) * (size_t)D);
        }
        return;
    }
    for (int r = 0; r < nh; r++) {
        float mo = m_tot[r], mc = m_c[r], mn = mo > mc ? mo : mc;
        float sp = exp_fast1(mo - mn), sc = exp_fast1(mc - mn);
        m_tot[r] = mn;
        l_tot[r] = l_tot[r] * sp + l_c[r] * sc;
        int d = 0;
#if defined(__AVX2__)
        __m256 vsp = _mm256_set1_ps(sp), vsc = _mm256_set1_ps(sc);
        for (; d + 8 <= D; d += 8) {
            __m256 a0 = _mm256_mul_ps(_mm256_loadu_ps(acc_tot[r] + d), vsp);
            _mm256_storeu_ps(acc_tot[r] + d, _mm256_fmadd_ps(_mm256_loadu_ps(acc_c[r] + d), vsc, a0));
        }
#endif
        for (; d < D; d++) acc_tot[r][d] = fmaf(acc_c[r][d], sc, acc_tot[r][d] * sp);
    }
}

static inline void attn_write_out_4h(int H, int D, int t, int h0, int nh, const float *gate, int ld_gate,
                                     const float *l_tot, float acc_tot[][LFM_MAX_HEAD_DIM], float *out) {
    const int elem_gate = (gate && ld_gate > H);
    for (int r = 0; r < nh; r++) {
        float *o = out + ((size_t)t * H + h0 + r) * D;
        if (elem_gate) {
            const float sc = 1.0f / l_tot[r];
            const float *gp = gate + (size_t)t * ld_gate + (size_t)(h0 + r) * 2 * D + D;
            for (int d = 0; d < D; d++)
                o[d] = acc_tot[r][d] * sc * (1.0f / (1.0f + expf(-gp[d])));
        } else {
            const float g = gate ? (1.0f / (1.0f + expf(-gate[(size_t)t * H + h0 + r]))) : 1.0f;
            const float sc = g / l_tot[r];
            int d = 0;
#if defined(__AVX2__)
            __m256 vsc = _mm256_set1_ps(sc);
            for (; d + 8 <= D; d += 8)
                _mm256_storeu_ps(o + d, _mm256_mul_ps(_mm256_loadu_ps(acc_tot[r] + d), vsc));
#endif
            for (; d < D; d++) o[d] = acc_tot[r][d] * sc;
        }
    }
}

typedef struct {
    fw_t *f; const float *q, *gate; float *out;
    int a, win, cap_a, gpk, NG, n_chunks, n_tb, ld_gate, kv_start, chunk_sz;
    float scale;
} aj_t;

/* Single-token (bt == 1) 256-key FlashAttention-2 chunk: 4 KiB stack (no vf_tile[64][512]). */
static void attn_chunk_tile_tg1(const fw_t *f, int a, int win, int cap_a, int kvh, int h0, int nh,
                                int kp_lo, int kp_hi, const float *q_all, float scale,
                                float m_out[4], float l_out[4], float acc_out[4][LFM_MAX_HEAD_DIM], int *has_out) {
    const int KV = lfm_layer_kv_head(f->c, f->layer), D = lfm_layer_head_dim(f->c, f->layer), kv_eb = f->s->kv_eb;
    const void *kc = f->kc_override ? f->kc_override : f->s->kc[a];
    const void *vc = f->vc_override ? f->vc_override : f->s->vc[a];
    const int clen = kp_hi - kp_lo;
    int lim = f->kv_limit > 0 ? f->kv_limit : (f->pos0 + 1);
    if (lim > kp_hi) lim = kp_hi;
    const int vl = lim > kp_lo ? lim - kp_lo : 0;
    *has_out = vl > 0;
    if (vl <= 0) return;

    const float *qp[4];
    for (int r = 0; r < 4; r++) {
        int hr = r < nh ? r : 0;
        qp[r] = q_all + (size_t)(h0 + hr) * D;
    }

    _Alignas(32) float sc[4][LFM_KV_CHUNK];
    int i = 0;
#if defined(__AVX2__) && defined(__F16C__)
    const __m128 vscale = _mm_set1_ps(scale);
    if (kv_eb == 2) {
        const float *q0 = qp[0], *q1 = qp[1], *q2 = qp[2], *q3 = qp[3];
        for (; i + 2 <= vl; i += 2) {
            const int kp0 = kp_lo + i, slot0 = win ? (kp0 % cap_a) : kp0;
            const int kp1 = kp_lo + i + 1, slot1 = win ? (kp1 % cap_a) : kp1;
            const uint16_t *k0_ptr = (const uint16_t *)kc + ((size_t)slot0 * KV + kvh) * D;
            const uint16_t *k1_ptr = (const uint16_t *)kc + ((size_t)slot1 * KV + kvh) * D;
            __m256 s00 = _mm256_setzero_ps(), s01 = _mm256_setzero_ps();
            __m256 s10 = _mm256_setzero_ps(), s11 = _mm256_setzero_ps();
            __m256 s20 = _mm256_setzero_ps(), s21 = _mm256_setzero_ps();
            __m256 s30 = _mm256_setzero_ps(), s31 = _mm256_setzero_ps();
            for (int d = 0; d < D; d += 8) {
                __m256 kv0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(k0_ptr + d)));
                __m256 kv1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(k1_ptr + d)));
                __m256 qv0 = _mm256_loadu_ps(q0 + d);
                s00 = _mm256_fmadd_ps(qv0, kv0, s00);
                s01 = _mm256_fmadd_ps(qv0, kv1, s01);
                if (nh > 1) {
                    __m256 qv1 = _mm256_loadu_ps(q1 + d);
                    s10 = _mm256_fmadd_ps(qv1, kv0, s10);
                    s11 = _mm256_fmadd_ps(qv1, kv1, s11);
                }
                if (nh > 2) {
                    __m256 qv2 = _mm256_loadu_ps(q2 + d);
                    s20 = _mm256_fmadd_ps(qv2, kv0, s20);
                    s21 = _mm256_fmadd_ps(qv2, kv1, s21);
                }
                if (nh > 3) {
                    __m256 qv3 = _mm256_loadu_ps(q3 + d);
                    s30 = _mm256_fmadd_ps(qv3, kv0, s30);
                    s31 = _mm256_fmadd_ps(qv3, kv1, s31);
                }
            }
            __m128 sum00 = _mm_add_ps(_mm256_castps256_ps128(s00), _mm256_extractf128_ps(s00, 1));
            __m128 sum10 = _mm_add_ps(_mm256_castps256_ps128(s10), _mm256_extractf128_ps(s10, 1));
            __m128 sum20 = _mm_add_ps(_mm256_castps256_ps128(s20), _mm256_extractf128_ps(s20, 1));
            __m128 sum30 = _mm_add_ps(_mm256_castps256_ps128(s30), _mm256_extractf128_ps(s30, 1));
            _MM_TRANSPOSE4_PS(sum00, sum10, sum20, sum30);
            __m128 vs0 = _mm_mul_ps(_mm_add_ps(_mm_add_ps(sum00, sum20), _mm_add_ps(sum10, sum30)), vscale);

            __m128 sum01 = _mm_add_ps(_mm256_castps256_ps128(s01), _mm256_extractf128_ps(s01, 1));
            __m128 sum11 = _mm_add_ps(_mm256_castps256_ps128(s11), _mm256_extractf128_ps(s11, 1));
            __m128 sum21 = _mm_add_ps(_mm256_castps256_ps128(s21), _mm256_extractf128_ps(s21, 1));
            __m128 sum31 = _mm_add_ps(_mm256_castps256_ps128(s31), _mm256_extractf128_ps(s31, 1));
            _MM_TRANSPOSE4_PS(sum01, sum11, sum21, sum31);
            __m128 vs1 = _mm_mul_ps(_mm_add_ps(_mm_add_ps(sum01, sum21), _mm_add_ps(sum11, sum31)), vscale);

            float t0[4], t1[4];
            _mm_storeu_ps(t0, vs0); _mm_storeu_ps(t1, vs1);
            for (int r = 0; r < nh; r++) { sc[r][i] = t0[r]; sc[r][i + 1] = t1[r]; }
        }
    }
#endif
    for (; i < vl; i++) {
        const int kp = kp_lo + i, slot = win ? (kp % cap_a) : kp;
        const size_t off = ((size_t)slot * KV + kvh) * D;
        float kf_buf[LFM_MAX_HEAD_DIM];
        const float *kf;
        if (kv_eb == 4) kf = (const float *)kc + off;
        else { unpack_kv_f32(kc, off, D, kv_eb, kf_buf); kf = kf_buf; }
#if defined(__AVX2__)
        const float *q0 = qp[0], *q1 = qp[1], *q2 = qp[2], *q3 = qp[3];
        __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
        __m256 s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
        for (int d = 0; d < D; d += 8) {
            __m256 kv = _mm256_loadu_ps(kf + d);
            s0 = _mm256_fmadd_ps(_mm256_loadu_ps(q0 + d), kv, s0);
            s1 = _mm256_fmadd_ps(_mm256_loadu_ps(q1 + d), kv, s1);
            s2 = _mm256_fmadd_ps(_mm256_loadu_ps(q2 + d), kv, s2);
            s3 = _mm256_fmadd_ps(_mm256_loadu_ps(q3 + d), kv, s3);
        }
        __m128 vs = _mm_mul_ps(hsum4_256_ps(s0, s1, s2, s3), vscale);
        float tmp[4]; _mm_storeu_ps(tmp, vs);
        for (int r = 0; r < nh; r++) sc[r][i] = tmp[r];
#else
        for (int r = 0; r < nh; r++) sc[r][i] = dot_f32(qp[r], kf, D) * scale;
#endif
    }

    for (int r = 0; r < nh; r++) {
        float *sr = sc[r];
#if defined(__AVX2__)
        __m256 vmax = _mm256_set1_ps(-INFINITY);
        int k = 0;
        for (; k + 8 <= vl; k += 8) vmax = _mm256_max_ps(vmax, _mm256_load_ps(sr + k));
        __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
        m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
        m128 = _mm_max_ss(m128, _mm_shuffle_ps(m128, m128, 1));
        float mx = _mm_cvtss_f32(m128);
        for (; k < vl; k++) if (sr[k] > mx) mx = sr[k];
        for (int pad = vl; pad < ((vl + 7) & ~7); pad++) sr[pad] = -INFINITY;
        __m256 vmx = _mm256_set1_ps(mx), vsum = _mm256_setzero_ps();
        for (k = 0; k < vl; k += 8) {
            __m256 p = exp256_ps(_mm256_sub_ps(_mm256_load_ps(sr + k), vmx));
            _mm256_store_ps(sr + k, p);
            vsum = _mm256_add_ps(vsum, p);
        }
        m_out[r] = mx;
        l_out[r] = hsum256_ps(vsum);
#else
        float mx = -INFINITY;
        for (int k = 0; k < vl; k++) if (sr[k] > mx) mx = sr[k];
        float sum = 0.0f;
        for (int k = 0; k < vl; k++) { sr[k] = exp_fast1(sr[k] - mx); sum += sr[k]; }
        m_out[r] = mx;
        l_out[r] = sum;
#endif
    }

    for (int r = 0; r < nh; r++) memset(acc_out[r], 0, sizeof(float) * (size_t)D);
#if defined(__AVX2__) && defined(__F16C__)
    if (kv_eb == 2) {
        for (int k = 0; k < vl; k++) {
            const int kp = kp_lo + k, slot = win ? (kp % cap_a) : kp;
            const uint16_t *vp = (const uint16_t *)vc + ((size_t)slot * KV + kvh) * D;
            for (int r = 0; r < nh; r++) {
                float w = sc[r][k];
                if (w == 0.0f) continue;
                __m256 vw = _mm256_set1_ps(w);
                float *ao = acc_out[r];
                int d = 0;
                for (; d + 16 <= D; d += 16) {
                    __m256 v0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(vp + d)));
                    __m256 v1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(vp + d + 8)));
                    _mm256_storeu_ps(ao + d,     _mm256_fmadd_ps(vw, v0, _mm256_loadu_ps(ao + d)));
                    _mm256_storeu_ps(ao + d + 8, _mm256_fmadd_ps(vw, v1, _mm256_loadu_ps(ao + d + 8)));
                }
                for (; d < D; d++) ao[d] += w * lf_f16_to_f32(vp[d]);
            }
        }
        return;
    }
#endif
    (void)clen;
    for (int k = 0; k < vl; k++) {
        const int kp = kp_lo + k, slot = win ? (kp % cap_a) : kp;
        const size_t off = ((size_t)slot * KV + kvh) * D;
        float vf_buf[LFM_MAX_HEAD_DIM];
        const float *vp;
        if (kv_eb == 4) vp = (const float *)vc + off;
        else { unpack_kv_f32(vc, off, D, kv_eb, vf_buf); vp = vf_buf; }
        for (int r = 0; r < nh; r++) {
            float w = sc[r][k];
            if (w == 0.0f) continue;
            for (int d = 0; d < D; d++) acc_out[r][d] += w * vp[d];
        }
    }
}

/* Mode 1: TG long-context Flash-Decoding across (hg, chunk) on all fast cores */
static void attn_tg_decode_job(void *c, int tid, int nth) {
    (void)tid; (void)nth;
    aj_t *j = c; fw_t *f = j->f;
    const int H = f->c->n_head, KV = lfm_layer_kv_head(f->c, f->layer), D = lfm_layer_head_dim(f->c, f->layer), grp = H / KV;
    const int kv_end = f->kv_limit > 0 ? f->kv_limit : (f->pos0 + 1);
    const int stride_p = D + 2, total = j->NG * j->n_chunks;
    int lo, hi;
    while (pool_next(f->e->pool, total, 1, &lo, &hi)) {
        if (f->s && f->s->abort_flag && *f->s->abort_flag >= 2) break;
        for (int idx = lo; idx < hi; idx++) {
            const int hg = idx / j->n_chunks, ch = idx % j->n_chunks;
            const int kvh = hg / j->gpk, g0 = (hg % j->gpk) * 4;
            const int h0 = kvh * grp + g0, nh = grp - g0 < 4 ? grp - g0 : 4;
            const int kp_lo = j->kv_start + ch * j->chunk_sz;
            const int kp_hi = kp_lo + j->chunk_sz < kv_end ? kp_lo + j->chunk_sz : kv_end;
            float mc[4], lc[4], acc_c[4][LFM_MAX_HEAD_DIM]; int has = 0;
            attn_chunk_tile_tg1(f, j->a, j->win, j->cap_a, kvh, h0, nh, kp_lo, kp_hi, j->q, j->scale, mc, lc, acc_c, &has);
            for (int r = 0; r < nh; r++) {
                float *dst = f->s->attn_part + ((size_t)ch * H + h0 + r) * stride_p;
                dst[0] = mc[r]; dst[1] = lc[r];
                memcpy(dst + 2, acc_c[r], sizeof(float) * (size_t)D);
            }
        }
    }
}

/* Mode 2: PP global attention tiled across [ATTN_BT tokens x 4 GQA heads] per KV pass */
static void attn_pp_global_job(void *c, int tid, int nth) {
    (void)tid; (void)nth;
    aj_t *j = c; fw_t *f = j->f;
    const int H = f->c->n_head, KV = lfm_layer_kv_head(f->c, f->layer), D = lfm_layer_head_dim(f->c, f->layer), grp = H / KV, n = f->n;
    const int total = j->n_tb * j->NG;
    int lo, hi;
    while (pool_next(f->e->pool, total, 1, &lo, &hi)) {
        if (f->s && f->s->abort_flag && *f->s->abort_flag >= 2) break;
        for (int idx = lo; idx < hi; idx++) {
            const int tb = (idx % j->n_tb) * ATTN_BT, hg = idx / j->n_tb;
            const int bt = n - tb < ATTN_BT ? n - tb : ATTN_BT;
            const int kvh = hg / j->gpk, g0 = (hg % j->gpk) * 4;
            const int h0 = kvh * grp + g0, nh = grp - g0 < 4 ? grp - g0 : 4;
            const int p_max = f->pos0 + tb + bt - 1;
            const int nch = (p_max + 1 + LFM_KV_CHUNK - 1) / LFM_KV_CHUNK;
            float m_tot[ATTN_BT][4], l_tot[ATTN_BT][4], acc_tot[ATTN_BT][4][LFM_MAX_HEAD_DIM];
            float m_c[ATTN_BT][4], l_c[ATTN_BT][4], acc_c[ATTN_BT][4][LFM_MAX_HEAD_DIM];
            int init[ATTN_BT] = { 0 }, has[ATTN_BT];
            for (int ch = 0; ch < nch; ch++) {
                const int kp_lo = ch * LFM_KV_CHUNK;
                const int kp_hi = kp_lo + LFM_KV_CHUNK < p_max + 1 ? kp_lo + LFM_KV_CHUNK : p_max + 1;
                attn_chunk_tile(f, j->a, 0, j->cap_a, kvh, h0, nh, tb, bt, kp_lo, kp_hi, j->q, j->scale, m_c, l_c, acc_c, has);
                for (int u = 0; u < bt; u++)
                    if (has[u]) attn_merge_4h(nh, D, m_tot[u], l_tot[u], acc_tot[u], m_c[u], l_c[u], acc_c[u], &init[u]);
            }
            for (int u = 0; u < bt; u++)
                attn_write_out_4h(H, D, tb + u, h0, nh, j->gate, j->ld_gate, l_tot[u], acc_tot[u], j->out);
        }
    }
}

/* Mode 3: SWA layers (all n) & short global TG (n == 1, n_chunks == 1), ordered hg-outer for L1/L2 reuse */
static void attn_local_job(void *c, int tid, int nth) {
    (void)tid; (void)nth;
    aj_t *j = c; fw_t *f = j->f;
    const int H = f->c->n_head, KV = lfm_layer_kv_head(f->c, f->layer), D = lfm_layer_head_dim(f->c, f->layer), grp = H / KV, n = f->n;
    const int total = j->NG * n, grain = n > 1 ? 8 : 1;
    int lo, hi;
    while (pool_next(f->e->pool, total, grain, &lo, &hi)) {
        if (f->s && f->s->abort_flag && *f->s->abort_flag >= 2) break;
        for (int idx = lo; idx < hi; idx++) {
            const int hg = idx / n, t = idx % n;
            const int kvh = hg / j->gpk, g0 = (hg % j->gpk) * 4;
            const int h0 = kvh * grp + g0, nh = grp - g0 < 4 ? grp - g0 : 4;
            const int kv_end = f->kv_limit > 0 ? f->kv_limit : (f->pos0 + t + 1);
            const int start = (j->win && kv_end > j->win) ? kv_end - j->win : 0;
            const int len = kv_end - start, nch = (len + LFM_KV_CHUNK - 1) / LFM_KV_CHUNK;
            float m_tot[4], l_tot[4], acc_tot[4][LFM_MAX_HEAD_DIM];
            int init = 0;
            if (n == 1) {
                float mc[4], lc[4], acc_c[4][LFM_MAX_HEAD_DIM];
                int has = 0;
                for (int ch = 0; ch < nch; ch++) {
                    const int kp_lo = start + ch * LFM_KV_CHUNK;
                    const int kp_hi = kp_lo + LFM_KV_CHUNK < kv_end ? kp_lo + LFM_KV_CHUNK : kv_end;
                    attn_chunk_tile_tg1(f, j->a, j->win, j->cap_a, kvh, h0, nh, kp_lo, kp_hi, j->q, j->scale, mc, lc, acc_c, &has);
                    if (has) attn_merge_4h(nh, D, m_tot, l_tot, acc_tot, mc, lc, acc_c, &init);
                }
            } else {
                float m_c[1][4], l_c[1][4], acc_c[1][4][LFM_MAX_HEAD_DIM];
                int has[1];
                for (int ch = 0; ch < nch; ch++) {
                    const int kp_lo = start + ch * LFM_KV_CHUNK;
                    const int kp_hi = kp_lo + LFM_KV_CHUNK < kv_end ? kp_lo + LFM_KV_CHUNK : kv_end;
                    attn_chunk_tile(f, j->a, j->win, j->cap_a, kvh, h0, nh, t, 1, kp_lo, kp_hi, j->q, j->scale, m_c, l_c, acc_c, has);
                    if (has[0]) attn_merge_4h(nh, D, m_tot, l_tot, acc_tot, m_c[0], l_c[0], acc_c[0], &init);
                }
            }
            attn_write_out_4h(H, D, t, h0, nh, j->gate, j->ld_gate, l_tot, acc_tot, j->out);
        }
    }
}

static void attn_tg_reduce_job(void *c, int tid, int nth) {
    (void)tid; (void)nth;
    aj_t *j = c; fw_t *f = j->f;
    const int H = f->c->n_head, KV = lfm_layer_kv_head(f->c, f->layer), D = lfm_layer_head_dim(f->c, f->layer), grp = H / KV;
    const int stride_p = D + 2;
    int lo, hi;
    while (pool_next(f->e->pool, j->NG, 1, &lo, &hi)) {
        for (int hg = lo; hg < hi; hg++) {
            const int kvh = hg / j->gpk, g0 = (hg % j->gpk) * 4;
            const int h0 = kvh * grp + g0, nh = grp - g0 < 4 ? grp - g0 : 4;
            float m_tot[4], l_tot[4], acc_tot[4][LFM_MAX_HEAD_DIM], m_c[4], l_c[4], acc_c[4][LFM_MAX_HEAD_DIM];
            int init = 0;
            for (int ch = 0; ch < j->n_chunks; ch++) {
                for (int r = 0; r < nh; r++) {
                    const float *src = f->s->attn_part + ((size_t)ch * H + h0 + r) * stride_p;
                    m_c[r] = src[0]; l_c[r] = src[1];
                    memcpy(acc_c[r], src + 2, sizeof(float) * (size_t)D);
                }
                attn_merge_4h(nh, D, m_tot, l_tot, acc_tot, m_c, l_c, acc_c, &init);
            }
            attn_write_out_4h(H, D, 0, h0, nh, j->gate, j->ld_gate, l_tot, acc_tot, j->out);
        }
    }
}

void ops_attention_ex(fw_t *f, const float *q, const float *gate, int ld_gate, float *out) {
    const lfm_config *cf = f->c;
    const int H = cf->n_head, KV = lfm_layer_kv_head(cf, f->layer), D = lfm_layer_head_dim(cf, f->layer), grp = H / KV;
    const int a = f->kc_override ? 0 : f->s->attn_idx[f->layer], win = cf->window[f->layer];
    const int cap_a = f->kc_override ? f->kv_cap_override : f->s->cap_a[a];
    const int gpk = (grp + 3) / 4, NG = KV * gpk;
    const float scale = cf->attn_scale > 0.0f ? cf->attn_scale : 1.0f / sqrtf((float)D);
    const int kv_end = f->kv_limit > 0 ? f->kv_limit : (f->pos0 + 1);
    const int kv_start = (win && kv_end > win) ? kv_end - win : 0;
    aj_t j = { f, q, gate, out, a, win, cap_a, gpk, NG, 0, 0, ld_gate, kv_start, LFM_KV_CHUNK, scale };
    if (f->kv_limit > 0 && kv_end <= 0) {
        memset(out, 0, sizeof(float) * (size_t)f->n * H * D);
        return;
    }
    if (f->n == 1) {
        const int kv_len = kv_end - kv_start;
        int chunk_sz = (NG < pool_size(f->e->pool) && D >= 256) ? LFM_KV_MIN_CHUNK : LFM_KV_CHUNK;
        int nch = (kv_len + chunk_sz - 1) / chunk_sz;
        if (nch > f->s->max_chunks) {
            chunk_sz = LFM_KV_CHUNK;
            nch = (kv_len + chunk_sz - 1) / chunk_sz;
        }
        j.chunk_sz = chunk_sz;
        if (nch > 1 && pool_size(f->e->pool) > 1) {
            j.n_chunks = nch;
            pool_run(f->e->pool, attn_tg_decode_job, &j);
            pool_run(f->e->pool, attn_tg_reduce_job, &j);
            return;
        }
    }
    if (win == 0 && f->n > 1) {
        j.n_tb = (f->n + ATTN_BT - 1) / ATTN_BT;
        pool_run(f->e->pool, attn_pp_global_job, &j);
        return;
    }
    pool_run(f->e->pool, attn_local_job, &j);
}

void ops_attention(fw_t *f, const float *q, const float *gate, float *out) {
    ops_attention_ex(f, q, gate, f->c->n_head, out);
}

/* ---------- Inkling2 / Inkling2-Loop operators ---------- */

#define INK_MAX_STATES 64

typedef struct {
    fw_t *f;
    const float *const *blocks;
    int n_blocks;
    const float *cur;
    const float *query;
    int n_q;
    float *out;
} ink_mix_j_t;

static void ink_mix_job(void *c, int tid, int nth) {
    (void)tid; (void)nth;
    ink_mix_j_t *j = c;
    fw_t *f = j->f;
    const int E = f->c->n_embd, n = f->n, S = j->n_blocks + 1;
    const float qscale = 1.0f / sqrtf((float)E);
    int lo, hi;
    while (pool_next(f->e->pool, n, 1, &lo, &hi)) {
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

void ops_ink_mix(fw_t *f, const float *const *blocks, int n_blocks, const float *cur,
                 const float *query, int n_q, float *out) {
    if (n_blocks + 1 > INK_MAX_STATES) return;
    ink_mix_j_t j = { f, blocks, n_blocks, cur, query, n_q, out };
    if (f->n == 1 || pool_size(f->e->pool) == 1) {
        const int E = f->c->n_embd, n = f->n, S = n_blocks + 1;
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
    pool_run(f->e->pool, ink_mix_job, &j);
}

typedef struct {
    fw_t *f;
    const float *cur;
    const float *msg;
    int ctrl;
    float *out;
    float *gate_tmp;
    float *gf_tmp;
} ink_ctrl_j_t;

static void ink_ctrl_down_job(void *c, int tid, int nth) {
    (void)tid; (void)nth;
    ink_ctrl_j_t *j = c;
    fw_t *f = j->f;
    const int E = f->c->n_embd, rank = f->c->loop_gate_rank, n = f->n;
    const float *w_down = f->L->loop_ctrl_down[j->ctrl];
    int lo, hi;
    while (pool_next(f->e->pool, n * rank, 8, &lo, &hi)) {
        for (int idx = lo; idx < hi; idx++) {
            int t = idx / rank, r = idx % rank;
            const float *in = j->gf_tmp + (size_t)t * 2 * E;
            j->gate_tmp[(size_t)t * rank + r] = dot_f32(in, w_down + (size_t)r * 2 * E, 2 * E);
        }
    }
}

static void ink_ctrl_apply_job(void *c, int tid, int nth) {
    (void)tid; (void)nth;
    ink_ctrl_j_t *j = c;
    fw_t *f = j->f;
    const int E = f->c->n_embd, rank = f->c->loop_gate_rank, n = f->n;
    const float *w_gain = f->L->loop_ctrl_gain[j->ctrl];
    const float *w_fgt  = f->L->loop_ctrl_forget[j->ctrl];
    int lo, hi;
    while (pool_next(f->e->pool, n * E, 64, &lo, &hi)) {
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

void ops_ink_control(fw_t *f, const float *cur, const float *msg, int ctrl, float *out,
                     float *gate_tmp, float *gf_tmp) {
    const int E = f->c->n_embd, n = f->n;
    for (int t = 0; t < n; t++) {
        rmsnorm(cur + (size_t)t * E, NULL, gf_tmp + (size_t)t * 2 * E, E, 1e-6f);
        rmsnorm(msg + (size_t)t * E, NULL, gf_tmp + (size_t)t * 2 * E + E, E, 1e-6f);
    }
    ink_ctrl_j_t j = { f, cur, msg, ctrl, out, gate_tmp, gf_tmp };
    pool_run(f->e->pool, ink_ctrl_down_job, &j);
    pool_run(f->e->pool, ink_ctrl_apply_job, &j);
}

typedef struct {
    fw_t *f;
    float *cur;
    int C;
    const float *weight;
    const float *dynamic;
    int n_heads;
    float *state;
    int sconv_stride;
    int ch_off;
} ink_conv_j_t;

static void ink_conv_range(fw_t *f, float *cur, int C, const float *weight, const float *dynamic,
                           int n_heads, float *state, int sconv_stride, int ch_off, int lo, int hi) {
    const int K = f->c->conv_k, n = f->n;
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
    ink_conv_j_t *j = c;
    int lo, hi;
    while (pool_next(j->f->e->pool, j->C, 64, &lo, &hi))
        ink_conv_range(j->f, j->cur, j->C, j->weight, j->dynamic, j->n_heads,
                       j->state, j->sconv_stride, j->ch_off, lo, hi);
}

void ops_ink_convolve(fw_t *f, float *cur, int C, const float *weight, const float *dynamic,
                      int n_heads, float *state, int sconv_stride, int ch_off) {
    if (f->n <= 2 || pool_size(f->e->pool) == 1) {
        ink_conv_range(f, cur, C, weight, dynamic, n_heads, state, sconv_stride, ch_off, 0, C);
        return;
    }
    ink_conv_j_t j = { f, cur, C, weight, dynamic, n_heads, state, sconv_stride, ch_off };
    pool_run(f->e->pool, ink_conv_job, &j);
}

void ops_ink_clip_tau(fw_t *f, float *cur, int dim, int n_heads, const float *scale,
                      float threshold, int apply_tau) {
    const int n = f->n;
    const float alpha = f->c->log_scale_alpha;
    const float inv_floor = 1.0f / (float)f->c->log_scale_floor;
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

void ops_ink_kv_store(fw_t *f, const float *k, float *v) {
    const int KV = lfm_layer_kv_head(f->c, f->layer);
    const int D  = lfm_layer_head_dim(f->c, f->layer);
    const int kvd = KV * D;
    const int a = f->s->attn_idx[f->layer];
    const int win = f->s->win_a[a], cap_a = f->s->cap_a[a], kv_eb = f->s->kv_eb;
    for (int t = 0; t < f->n; t++) {
        float *vt = v + (size_t)t * kvd;
        for (int h = 0; h < KV; h++)
            rmsnorm(vt + (size_t)h * D, NULL, vt + (size_t)h * D, D, f->c->eps);
        if (f->kv_readonly) continue;
        int pos = f->pos0 + t;
        int slot = win ? (pos % cap_a) : pos;
        const float *kt = k + (size_t)t * kvd;
        if (kv_eb == 2) {
            uint16_t *kd = (uint16_t *)f->s->kc[a] + (size_t)slot * kvd;
            uint16_t *vd = (uint16_t *)f->s->vc[a] + (size_t)slot * kvd;
            for (int i = 0; i < kvd; i++) {
                kd[i] = lf_f32_to_f16(kt[i]);
                vd[i] = lf_f32_to_f16(vt[i]);
            }
        } else {
            memcpy((float *)f->s->kc[a] + (size_t)slot * kvd, kt, (size_t)kvd * sizeof(float));
            memcpy((float *)f->s->vc[a] + (size_t)slot * kvd, vt, (size_t)kvd * sizeof(float));
        }
    }
}

typedef struct {
    fw_t *f;
    const float *q, *r, *sinks, *gate;
    float *out, *table_tmp;
    int n_extent;
} ink_attn_j_t;

static void ink_attn_table_job(void *c, int tid, int nth) {
    (void)tid; (void)nth;
    ink_attn_j_t *j = c;
    fw_t *f = j->f;
    const int H = f->c->n_head, n_rel = f->c->n_rel, n = f->n, n_ext = j->n_extent;
    const float *rb = f->L->rel_bias;
    int lo, hi;
    while (pool_next(f->e->pool, n * H, 1, &lo, &hi)) {
        for (int idx = lo; idx < hi; idx++) {
            int t = idx / H, h = idx % H;
            int qpos = f->pos0 + t;
            int dmax = qpos + 1 < n_ext ? qpos + 1 : n_ext;
            const float *rh = j->r + ((size_t)t * H + h) * n_rel;
            const float sink = j->sinks[idx];
            float *tbl = j->table_tmp + (size_t)idx * n_ext;
            for (int d = 0; d < dmax; d++)
                tbl[d] = dot_f32(rb + (size_t)d * n_rel, rh, n_rel) - sink;
        }
    }
}

static void ink_attn_head_job(void *c, int tid, int nth) {
    (void)tid; (void)nth;
    ink_attn_j_t *j = c;
    fw_t *f = j->f;
    const int H = f->c->n_head, KV = lfm_layer_kv_head(f->c, f->layer);
    const int D = lfm_layer_head_dim(f->c, f->layer), grp = H / KV;
    const int n = f->n, a = f->s->attn_idx[f->layer];
    const int win = f->s->win_a[a], cap_a = f->s->cap_a[a], kv_eb = f->s->kv_eb;
    const int n_ext = j->n_extent;
    const float qscale = 1.0f / sqrtf((float)D);
    const void *kc = f->s->kc[a], *vc = f->s->vc[a];
    int lo, hi;
    while (pool_next(f->e->pool, n * H, 1, &lo, &hi)) {
        float kf[LFM_MAX_HEAD_DIM], vf[LFM_MAX_HEAD_DIM];
        float acc[LFM_MAX_HEAD_DIM];
        for (int idx = lo; idx < hi; idx++) {
            int t = idx / H, h = idx % H, kvh = h / grp;
            int qpos = f->pos0 + t;
            int kv_end = f->kv_limit > 0 ? f->kv_limit : (qpos + 1);
            int start = (win && kv_end > win) ? kv_end - win : 0;
            const float *qh = j->q + ((size_t)t * H + h) * D;
            const float *tbl = j->table_tmp + (size_t)idx * n_ext;
            const float neg_sink = -j->sinks[idx];
            float m = 0.0f, l = 1.0f;
            memset(acc, 0, (size_t)D * sizeof(float));
            for (int p = start; p < kv_end; p++) {
                int slot = win ? (p % cap_a) : p;
                const float *kp, *vp;
                if (kv_eb == 2) {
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

void ops_ink_attn(fw_t *f, const float *q, const float *r, const float *sinks, const float *gate,
                  float *out, float *table_tmp) {
    const int win = f->c->window[f->layer];
    const int n_ext = win > 0 ? win : f->c->n_rel_extent;
    ink_attn_j_t j = { f, q, r, sinks, gate, out, table_tmp, n_ext };
    pool_run(f->e->pool, ink_attn_table_job, &j);
    pool_run(f->e->pool, ink_attn_head_job, &j);
}

static inline float situ_act(float g, float u, float beta, float lb) {
    float act = beta * tanhf(g / beta) * (1.0f / (1.0f + expf(-g)));
    if (lb > 0.0f) u = lb * tanhf(u / lb);
    return act * u;
}

static inline int moe_dot2xN_supported(int type) {
    return type == GT_IQ4_NL || type == GT_IQ4_XS || type == GT_Q4_K ||
           type == GT_NVFP4  || type == GT_Q8_0   || type == GT_Q4_0;
}

static inline void moe_dot2xN_q8(const lfm_engine *e, int type, int nb, const void *w_row,
                                 const block_q8 *aq, int astride, int ntok, float out[][2]) {
    if (type == GT_IQ4_NL) {
        dot2xN_iq4_nl_q8(nb, (const block_iq4_nl *)w_row, nb, aq, astride, ntok, out);
    } else if (type == GT_IQ4_XS) {
        dot2xN_iq4_xs_q8(nb, (const block_iq4_xs *)w_row, nb, aq, astride, ntok, out);
    } else if (type == GT_Q4_K) {
        dot2xN_q4_K_q8(nb, (const block_q4_K *)w_row, nb, aq, astride, ntok, out);
    } else if (type == GT_NVFP4) {
        dot2xN_nvfp4_q8(nb / 2, (const block_nvfp4 *)w_row, nb / 2, aq, astride, ntok, out);
    } else if (type == GT_Q8_0) {
        dot2xN_q8_0_q8(nb, (const block_q8_0 *)w_row, nb, aq, astride, ntok, out);
    } else {
        e->dot2xN(nb, (const block_q4_0 *)w_row, nb, aq, astride, ntok, out);
    }
}

static inline void moe_dot4_q8(int type, int nb, const void *w_row, const block_q8 *aq, float out[4]) {
    if (type == GT_IQ4_NL) {
        dot4_iq4_nl_q8(nb, (const block_iq4_nl *)w_row, nb, aq, out);
    } else if (type == GT_IQ4_XS) {
        dot4_iq4_xs_q8(nb, (const block_iq4_xs *)w_row, nb, aq, out);
    } else if (type == GT_Q4_K) {
        dot4_q4_K_q8(nb, (const block_q4_K *)w_row, nb, aq, out);
    } else if (type == GT_NVFP4) {
        dot4_nvfp4_q8(nb / 2, (const block_nvfp4 *)w_row, nb / 2, aq, out);
    } else if (type == GT_Q8_0) {
        dot4_q8_0_q8(nb, (const block_q8_0 *)w_row, nb, aq, out);
    } else if (type == GT_Q4_0) {
        dot4_q4_0_avx2(nb, (const block_q4_0 *)w_row, nb, aq, out);
    } else {
        size_t rb = gguf_row_bytes(type, nb * QK);
        float tmp[4096];
        for (int k = 0; k < 4; k++) {
            quant_dequant_row(type, (const uint8_t *)w_row + (size_t)k * rb, tmp, nb * QK);
            float s = 0.0f;
            for (int b = 0; b < nb; b++) {
                float bd = 0.0f;
                for (int i = 0; i < QK; i++) bd += tmp[b * QK + i] * aq[b].qs[i];
                s += bd * aq[b].d;
            }
            out[k] = s;
        }
    }
}

static inline float moe_dot1_q8(int type, int nb, const void *w_row, const block_q8 *aq) {
    if (type == GT_IQ4_NL) return dot_iq4_nl_q8(nb, (const block_iq4_nl *)w_row, aq);
    if (type == GT_IQ4_XS) return dot_iq4_xs_q8(nb, (const block_iq4_xs *)w_row, aq);
    if (type == GT_Q4_K)   return dot_q4_K_q8(nb, (const block_q4_K *)w_row, aq);
    if (type == GT_NVFP4)  return dot_nvfp4_q8(nb / 2, (const block_nvfp4 *)w_row, aq);
    if (type == GT_Q8_0)   return dot_q8_0_q8(nb, (const block_q8_0 *)w_row, aq);
    if (type == GT_Q4_0)   return dot_q4_0_ref(nb, (const block_q4_0 *)w_row, aq);
    float tmp[4096];
    quant_dequant_row(type, w_row, tmp, nb * QK);
    float s = 0.0f;
    for (int b = 0; b < nb; b++) {
        float bd = 0.0f;
        for (int i = 0; i < QK; i++) bd += tmp[b * QK + i] * aq[b].qs[i];
        s += bd * aq[b].d;
    }
    return s;
}

typedef struct {
    fw_t *f;
    const float *x_norm;
    float *out;
    float *logits_tmp;
    int32_t *ids_tmp;
    float *weights_tmp;
    float *h_tmp;
    block_q8 *hq_tmp;
    /* prefill grouping */
    int *exp_off, *exp_cnt, *pair_list, *active_exps, n_active;
} ink_moe_j_t;

static void ink_moe_tg_gu_job(void *c, int tid, int nth) {
    (void)tid; (void)nth;
    ink_moe_j_t *j = c;
    fw_t *f = j->f;
    const int E = f->c->n_embd, FF = f->c->n_ff_exp, K = f->c->n_expert_used;
    const int nb_e = E / QK, nb_ff = FF / QK;
    const qexps *gu = &f->L->ffn_gate_up_exps;
    const size_t rb = gguf_row_bytes(gu->type, E);
    const float beta = f->c->situ_beta, lb = f->c->situ_linear_beta;
    const block_q8 *aq = f->e->qa;
    const int use_rp = !f->e->fp16 && gu->rp_qs && gu->rp_d && gu->type != GT_IQ4_NL;
    size_t qs_step = 0, d_step = 0;
    if (use_rp) mm_repack_steps(gu->type, nb_e, &qs_step, &d_step);
    int lo, hi;
    while (pool_next(f->e->pool, K * nb_ff, 1, &lo, &hi)) {
        for (int idx = lo; idx < hi; idx++) {
            int k = idx / nb_ff, blk = idx % nb_ff;
            int exp_id = j->ids_tmp[k];
            const float g_scale = gu->scale ? gu->scale[exp_id] : 1.0f;
            int r0 = blk * QK;
            float act[QK];
            if (f->e->fp16) {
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
                    mm_dot16(f->e, gu->type, nb_e,
                             ew_qs + (size_t)gg * qs_step, ew_d + (size_t)gg * d_step,
                             ew_qs + (size_t)(gg + 1) * qs_step, ew_d + (size_t)(gg + 1) * d_step,
                             aq, g);
                    mm_dot16(f->e, gu->type, nb_e,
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
    ink_moe_j_t *j = c;
    fw_t *f = j->f;
    const int E = f->c->n_embd, FF = f->c->n_ff_exp, K = f->c->n_expert_used;
    const int nb_ff = FF / QK;
    const qexps *dn = &f->L->ffn_down_exps;
    const size_t rb = gguf_row_bytes(dn->type, FF);
    const int use_rp = !f->e->fp16 && dn->rp_qs && dn->rp_d && dn->type != GT_IQ4_NL;
    size_t qs_step = 0, d_step = 0;
    if (use_rp) mm_repack_steps(dn->type, nb_ff, &qs_step, &d_step);
    int lo, hi;
    while (pool_next(f->e->pool, E, 16, &lo, &hi)) {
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
                        mm_dot16(f->e, dn->type, nb_ff, wqs, wd, wqs + qs_step, wd + d_step, j->hq_tmp + (size_t)k * nb_ff, o);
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
                        mm_dot8(f->e, dn->type, nb_ff, wqs, wd, j->hq_tmp + (size_t)k * nb_ff, o);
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
                if (f->e->fp16) {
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
                if (f->e->fp16) {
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
    ink_moe_j_t *j = c;
    fw_t *f = j->f;
    const int E = f->c->n_embd, FF = f->c->n_ff_exp, K = f->c->n_expert_used;
    const int nb_e = E / QK, nb_ff = FF / QK;
    const qexps *gu = &f->L->ffn_gate_up_exps;
    const size_t rb = gguf_row_bytes(gu->type, E);
    const float beta = f->c->situ_beta, lb = f->c->situ_linear_beta;
    const int use_rp = !f->e->fp16 && gu->rp_qs && gu->rp_d && gu->type != GT_IQ4_NL;
    size_t qs_step = 0, d_step = 0;
    if (use_rp) mm_repack_steps(gu->type, nb_e, &qs_step, &d_step);
    int lo, hi;
    while (pool_next(f->e->pool, j->n_active, 1, &lo, &hi)) {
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
                if (!f->e->fp16) {
                    for (int u = 0; u < ntok; u++) {
                        int t = j->pair_list[off + p + u] / K;
                        memcpy(aq_pack + (size_t)u * nb_e, f->e->qa + (size_t)t * f->qstride, (size_t)nb_e * sizeof(block_q8));
                    }
                    if (use_rp) {
                        for (int r = 0; r < FF; r += 16) {
                            int gg = r >> 3, ug = (FF + r) >> 3;
                            if (ntok >= 2) {
                                mm_gemm16(f->e, gu->type, nb_e,
                                          ew_qs + (size_t)gg * qs_step, ew_d + (size_t)gg * d_step,
                                          ew_qs + (size_t)(gg + 1) * qs_step, ew_d + (size_t)(gg + 1) * d_step,
                                          aq_pack, nb_e, ntok, g_buf + r, FF);
                                mm_gemm16(f->e, gu->type, nb_e,
                                          ew_qs + (size_t)ug * qs_step, ew_d + (size_t)ug * d_step,
                                          ew_qs + (size_t)(ug + 1) * qs_step, ew_d + (size_t)(ug + 1) * d_step,
                                          aq_pack, nb_e, ntok, u_buf + r, FF);
                            } else {
                                mm_dot16(f->e, gu->type, nb_e,
                                         ew_qs + (size_t)gg * qs_step, ew_d + (size_t)gg * d_step,
                                         ew_qs + (size_t)(gg + 1) * qs_step, ew_d + (size_t)(gg + 1) * d_step,
                                         aq_pack, g_buf + r);
                                mm_dot16(f->e, gu->type, nb_e,
                                         ew_qs + (size_t)ug * qs_step, ew_d + (size_t)ug * d_step,
                                         ew_qs + (size_t)(ug + 1) * qs_step, ew_d + (size_t)(ug + 1) * d_step,
                                         aq_pack, u_buf + r);
                            }
                        }
                    } else if (ntok >= 2 && moe_dot2xN_supported(gu->type)) {
                        for (int r = 0; r + 2 <= FF; r += 2) {
                            float og[6][2], ou[6][2];
                            moe_dot2xN_q8(f->e, gu->type, nb_e, ew + (size_t)r * rb, aq_pack, nb_e, ntok, og);
                            moe_dot2xN_q8(f->e, gu->type, nb_e, ew + (size_t)(FF + r) * rb, aq_pack, nb_e, ntok, ou);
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
    ink_moe_j_t *j = c;
    fw_t *f = j->f;
    const int E = f->c->n_embd, FF = f->c->n_ff_exp, K = f->c->n_expert_used, n = f->n;
    const int nb_ff = FF / QK;
    const qexps *dn = &f->L->ffn_down_exps;
    const size_t rb = gguf_row_bytes(dn->type, FF);
    const int row_blocks = (E + 63) / 64;
    const int use_rp = !f->e->fp16 && dn->rp_qs && dn->rp_d && dn->type != GT_IQ4_NL;
    size_t qs_step = 0, d_step = 0;
    if (use_rp) mm_repack_steps(dn->type, nb_ff, &qs_step, &d_step);
    int lo, hi;
    while (pool_next(f->e->pool, n * row_blocks, 1, &lo, &hi)) {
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
                            mm_dot16(f->e, dn->type, nb_ff, wqs, wd, wqs + qs_step, wd + d_step, j->hq_tmp + (size_t)pk * nb_ff, o);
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
                            mm_dot8(f->e, dn->type, nb_ff, wqs, wd, j->hq_tmp + (size_t)pk * nb_ff, o);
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
                    if (f->e->fp16) {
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
                    if (f->e->fp16) {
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
    fw_t *f;
    const float *x_norm;
    float *logits_tmp;
    int32_t *ids_tmp;
    float *weights_tmp;
    int e_blocks;
} ink_moe_route_j_t;

static void ink_moe_route_proj_job(void *c, int tid, int nth) {
    (void)tid; (void)nth;
    ink_moe_route_j_t *j = c;
    fw_t *f = j->f;
    const int E = f->c->n_embd, n_exp = f->c->n_expert, n = f->n, e_blocks = j->e_blocks;
    const float *gate_w = f->L->ffn_gate_inp;
    const int total = n * e_blocks;
    const int grain = total >= 64 ? 2 : 1;
    int lo, hi;
    while (pool_next(f->e->pool, total, grain, &lo, &hi)) {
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
    ink_moe_route_j_t *j = c;
    fw_t *f = j->f;
    const int n_exp = f->c->n_expert, K = f->c->n_expert_used, n = f->n;
    const float *exp_b = f->L->exp_probs_b;
    const float w_scale = f->c->expert_weights_scale;
    int lo, hi;
    while (pool_next(f->e->pool, n, 1, &lo, &hi)) {
        for (int t = lo; t < hi; t++) {
            ink_moe_route_topk_tok(n_exp, K, j->logits_tmp + (size_t)t * n_exp, exp_b, w_scale,
                                   j->ids_tmp + (size_t)t * K, j->weights_tmp + (size_t)t * K);
        }
    }
}

void ops_ink_moe_route(fw_t *f, const float *x_norm, float *logits_tmp, int32_t *ids_tmp, float *weights_tmp) {
    const int n_exp = f->c->n_expert, K = f->c->n_expert_used, n = f->n;
    const float *exp_b = f->L->exp_probs_b;
    const float w_scale = f->c->expert_weights_scale;

    /* 1. Router: F32 logits -> sigmoid -> + exp_probs_b -> top-K -> normalize * w_scale */
    ink_moe_route_j_t j = { f, x_norm, logits_tmp, ids_tmp, weights_tmp, (n_exp + 3) / 4 };
    pool_run(f->e->pool, ink_moe_route_proj_job, &j);
    if (n == 1) {
        ink_moe_route_topk_tok(n_exp, K, logits_tmp, exp_b, w_scale, ids_tmp, weights_tmp);
    } else {
        pool_run(f->e->pool, ink_moe_route_topk_job, &j);
    }
}

void ops_ink_moe(fw_t *f, const float *x_norm, float *out, float *logits_tmp, int32_t *ids_tmp,
                 float *weights_tmp, float *h_tmp, block_q8 *hq_tmp) {
    const int E = f->c->n_embd, n_exp = f->c->n_expert, K = f->c->n_expert_used, n = f->n;
    ops_ink_moe_route(f, x_norm, logits_tmp, ids_tmp, weights_tmp);

    if (!f->e->fp16) ops_quant(f, x_norm, E, E);

    ink_moe_j_t j = { f, x_norm, out, logits_tmp, ids_tmp, weights_tmp, h_tmp, hq_tmp, NULL, NULL, NULL, NULL, 0 };
    if (n == 1) {
        pool_run(f->e->pool, ink_moe_tg_gu_job, &j);
        pool_run(f->e->pool, ink_moe_tg_down_job, &j);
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
    pool_run(f->e->pool, ink_moe_pp_gu_job, &j);
    pool_run(f->e->pool, ink_moe_pp_down_job, &j);
    free(pair_list);
}

/* ---------- Qwen4exp operators ---------- */
void ops_gdn_prep_beta_alpha_proj(fw_t *f, const float *ba, float *dec, float *bet) {
    const lfm_config *c = f->c;
    const lfm_layer *L = f->L;
    const int n = f->n, Hv = c->ssm_dt_rank;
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
    const lfm_config *c;
    const float *res_hc, *w_norm, *xn, *gate, *block_out, *inject;
    float *xn_out, *mixed_out, *res_hc_out;
    int n;
    pool *p;
} q4_hc_j_t;

static void q4_hc_norm_job(void *ctx, int tid, int nth) {
    (void)tid; (void)nth;
    q4_hc_j_t *j = ctx;
    const int E = j->c->n_embd, hc = j->c->hc_count, hc_dim = hc * E;
    const float eps = j->c->eps;
    int lo, hi;
    while (pool_next(j->p, j->n, 4, &lo, &hi)) {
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
    q4_hc_j_t *j = ctx;
    const int E = j->c->n_embd, hc = j->c->hc_count, hc_dim = hc * E;
    const float inv_hc = 1.0f / (float)hc;
    int lo, hi;
    while (pool_next(j->p, j->n, 4, &lo, &hi)) {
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
    q4_hc_j_t *j = ctx;
    const int E = j->c->n_embd, hc = j->c->hc_count;
    int lo, hi;
    while (pool_next(j->p, j->n, 4, &lo, &hi)) {
        for (int t = lo; t < hi; t++)
            q4_hc_combine_tok(t, E, hc, j->res_hc_out, j->block_out, j->inject);
    }
}

void ops_q4_hc_mix(fw_t *f, const float *res_hc, const float *w_norm,
                   const qmat *w_di, const qmat *w_dn, const qmat *w_ij, const qmat *w_up,
                   float *mixed_out, float *inject_out, float *ws) {
    const lfm_config *c = f->c;
    const int n = f->n, E = c->n_embd, hc = c->hc_count, hc_dim = hc * E, lr = c->hc_low_rank;
    const float inv_hc = 1.0f / (float)hc;
    float *xn    = ws;
    float *lo_ij = xn + (size_t)n * hc_dim;
    float *gate  = lo_ij + (size_t)n * (lr + hc);

    if (n >= 8 && pool_size(f->e->pool) > 1) {
        q4_hc_j_t hj = { c, res_hc, w_norm, xn, gate, NULL, NULL, xn, mixed_out, NULL, n, f->e->pool };
        pool_run(f->e->pool, q4_hc_norm_job, &hj);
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

    if (n >= 8 && pool_size(f->e->pool) > 1) {
        q4_hc_j_t hj = { c, res_hc, w_norm, xn, gate, NULL, NULL, xn, mixed_out, NULL, n, f->e->pool };
        pool_run(f->e->pool, q4_hc_mix_out_job, &hj);
    } else {
        for (int t = 0; t < n; t++)
            q4_hc_mix_tok(t, E, hc, hc_dim, inv_hc, xn, gate, mixed_out);
    }
}

void ops_q4_hc_combine(fw_t *f, float *res_hc, const float *block_out, const float *inject) {
    const int n = f->n, E = f->c->n_embd, hc = f->c->hc_count;
    if (n >= 8 && pool_size(f->e->pool) > 1) {
        q4_hc_j_t hj = { f->c, NULL, NULL, NULL, NULL, block_out, inject, NULL, NULL, res_hc, n, f->e->pool };
        pool_run(f->e->pool, q4_hc_combine_job, &hj);
    } else {
        for (int t = 0; t < n; t++)
            q4_hc_combine_tok(t, E, hc, res_hc, block_out, inject);
    }
}

typedef struct {
    fw_t *f;
    const int32_t *tok;
    float *emb, *key, *val, *gated, *conv_in, *query, *res_hc;
    size_t row_bytes;
} q4_ple_j_t;

static void q4_ple_embed_tok(const q4_ple_j_t *j, int t) {
    const fw_t *f = j->f;
    const lfm_config *c = f->c;
    const lfm_model *m = f->m;
    const int n_gram = c->ple_ngram_size, per_gram = c->ple_heads_per_ngram;
    const int n_heads = c->ple_n_heads, pdim = c->ple_dim, ple_in = n_heads * pdim;
    const int p = f->pos0 + t;
    int64_t ctx[LFM_MAX_PLE_NGRAM];
    ctx[0] = (j->tok && j->tok[t] >= 0) ? (int64_t)j->tok[t] : (int64_t)c->ple_image_id;
    int cut = 0;
    for (int s = 1; s < n_gram; s++) {
        int32_t prev_t = (p - s >= 0 && f->s->tok_hist) ? f->s->tok_hist[p - s] : -1;
        if (prev_t < 0 || prev_t == c->ple_eos_id) cut = 1;
        ctx[s] = cut ? (int64_t)c->ple_eos_id : (int64_t)prev_t;
    }
    const uint8_t *srcs[LFM_MAX_PLE_NGRAM * 16];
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
    const q4_ple_j_t *j = ctx;
    int lo, hi;
    while (pool_next(j->f->e->pool, j->f->n, 2, &lo, &hi)) {
        for (int t = lo; t < hi; t++) q4_ple_embed_tok(j, t);
    }
}

static void q4_ple_gate_tok(const q4_ple_j_t *j, int t, float inv_sqE) {
    const lfm_config *c = j->f->c;
    const lfm_layer *L = j->f->L;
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
    const q4_ple_j_t *j = ctx;
    const float inv_sqE = 1.0f / sqrtf((float)j->f->c->n_embd);
    int lo, hi;
    while (pool_next(j->f->e->pool, j->f->n, 4, &lo, &hi)) {
        for (int t = lo; t < hi; t++) q4_ple_gate_tok(j, t, inv_sqE);
    }
}

static void q4_ple_conv_range(const q4_ple_j_t *j, int ch_lo, int ch_hi) {
    const fw_t *f = j->f;
    const lfm_config *c = f->c;
    const lfm_layer *L = f->L;
    const int n = f->n, hc_dim = c->hc_count * c->n_embd;
    const int K = c->ple_conv_k, dil = c->ple_ngram_size, hist = (K - 1) * dil;
    float *st = f->s->ple_conv; /* [hist][hc_dim] */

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
        const size_t ple_off = (size_t)f->s->n_conv * ck * c->n_embd +
                               (size_t)f->s->n_gdn * ck * c->ssm_conv_channels;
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
    const q4_ple_j_t *j = ctx;
    const int hc_dim = j->f->c->hc_count * j->f->c->n_embd;
    int ch_lo, ch_hi;
    while (pool_next(j->f->e->pool, hc_dim, 256, &ch_lo, &ch_hi))
        q4_ple_conv_range(j, ch_lo, ch_hi);
}

void ops_q4_ple(fw_t *f, const int32_t *tok, float *res_hc, float *ws) {
    const lfm_config *c = f->c;
    const lfm_layer *L = f->L;
    const lfm_model *m = f->m;
    const int n = f->n, E = c->n_embd, hc = c->hc_count, hc_dim = hc * E;
    const int ple_in = c->ple_n_heads * c->ple_dim;
    const int par = (n > 1 && pool_size(f->e->pool) > 1);

    float *emb     = ws;
    float *key     = emb + (size_t)n * ple_in;
    float *val     = key + (size_t)n * hc_dim;
    float *gated   = val + (size_t)n * E;
    float *conv_in = gated + (size_t)n * hc_dim;
    float *query   = conv_in + (size_t)n * hc_dim;

    q4_ple_j_t j = {
        f, tok, emb, key, val, gated, conv_in, query, res_hc,
        gguf_row_bytes(m->ple_tok_embd_type, c->ple_dim)
    };

    if (par) {
        pool_run(f->e->pool, q4_ple_embed_job, &j);
    } else {
        for (int t = 0; t < n; t++) q4_ple_embed_tok(&j, t);
    }

    ops_quant(f, emb, ple_in, ple_in);
    mm_task t1[] = { { &L->ple_key, key, hc_dim }, { &L->ple_val, val, E } };
    ops_mm(f, t1, 2);

    if (par) {
        pool_run(f->e->pool, q4_ple_gate_job, &j);
        pool_run(f->e->pool, q4_ple_conv_job, &j);
    } else {
        const float inv_sqE = 1.0f / sqrtf((float)E);
        for (int t = 0; t < n; t++) q4_ple_gate_tok(&j, t, inv_sqE);
        q4_ple_conv_range(&j, 0, hc_dim);
    }
}

void ops_q4_qsa_update_kpool(fw_t *f, int a, const float *idx_k) {
    const lfm_config *c = f->c;
    const lfm_layer *L = f->L;
    const int n = f->n, KP = c->indexer_kpool, ID = c->indexer_head_dim;
    const int D = lfm_layer_head_dim(c, f->layer);
    const int r_dim = c->rope_dim > 0 ? c->rope_dim : D;
    const double *ifreq = f->ifreq_override ? f->ifreq_override : f->e->inv_freq;
    float *k_raw_cache  = f->idx_k_raw_override  ? f->idx_k_raw_override  : (a >= 0 && f->s->idx_k_raw  ? f->s->idx_k_raw[a]  : NULL);
    float *k_pool_cache = f->idx_k_pool_override ? f->idx_k_pool_override : (a >= 0 && f->s->idx_k_pool ? f->s->idx_k_pool[a] : NULL);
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
    const fw_t *f;
    const float *q;
    const float *gate;
    float *out;
    float *idx_q;
    const float *k_pool_cache;
    const void *kc;
    const void *vc;
    const double *ifreq;
    int *sel_all;
    int *n_sel_arr;
    float *scores_all;
    int *pids_all;
    size_t max_sel_per_tok;
    int max_full_p;
    int n_top_pool;
    int r_dim;
    int eb;
    float scale;
    float idx_scale;
} qsa_sparse_j_t;

static void qsa_select_tok(const qsa_sparse_j_t *j, int t, int *sel_pos, int *n_sel_out,
                           float *scores, int *pool_ids) {
    const fw_t *f = j->f;
    const lfm_config *c = f->c;
    const lfm_layer *L = f->L;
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

static void qsa_mha_one(const qsa_sparse_j_t *j, int t, int h, const int *sel_pos, int n_sel) {
    const lfm_config *c = j->f->c;
    const int H = c->n_head, KV = lfm_layer_kv_head(c, j->f->layer);
    const int D = lfm_layer_head_dim(c, j->f->layer);
    const int gqa = H / KV, kvh = h / gqa;
    const size_t kvd = (size_t)KV * D;
    const float *qp = j->q + ((size_t)t * H + h) * D;
    const float *gp = j->gate + (size_t)t * (2 * H * D) + (size_t)(2 * h + 1) * D;
    float *op = j->out + ((size_t)t * H + h) * D;
    memset(op, 0, (size_t)D * sizeof(float));
    float m_val = -INFINITY, l_val = 0.0f;

    for (int si = 0; si < n_sel; si++) {
        const int kp = sel_pos[si];
        float sc = 0.0f;
        if (j->eb == 2) {
            const uint16_t *k_ptr = (const uint16_t *)j->kc + (size_t)kp * kvd + (size_t)kvh * D;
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
            const float *k_ptr = (const float *)j->kc + (size_t)kp * kvd + (size_t)kvh * D;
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
        if (j->eb == 2) {
            const uint16_t *v_ptr = (const uint16_t *)j->vc + (size_t)kp * kvd + (size_t)kvh * D;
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
            const float *v_ptr = (const float *)j->vc + (size_t)kp * kvd + (size_t)kvh * D;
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
    const qsa_sparse_j_t *j = ctx;
    const int n = j->f->n;
    int lo, hi;
    while (pool_next(j->f->e->pool, n, 1, &lo, &hi)) {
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
    const qsa_sparse_j_t *j = ctx;
    const int n = j->f->n, H = j->f->c->n_head;
    const int total = n * H;
    int lo, hi;
    while (pool_next(j->f->e->pool, total, 1, &lo, &hi)) {
        for (int idx = lo; idx < hi; idx++) {
            int t = idx / H;
            int h = idx - t * H;
            qsa_mha_one(j, t, h,
                        j->sel_all + (size_t)t * j->max_sel_per_tok,
                        j->n_sel_arr[t]);
        }
    }
}

void ops_q4_qsa_attention(fw_t *f, const float *cur, const float *q, const float *gate,
                          float *out, float *ws) {
    const lfm_config *c = f->c;
    const lfm_layer *L = f->L;
    const int n = f->n, E = c->n_embd, H = c->n_head;
    const int D = lfm_layer_head_dim(c, f->layer);
    const int a = f->kc_override ? -1 : f->s->attn_idx[f->layer];
    const int KP = c->indexer_kpool, ID = c->indexer_head_dim, IH = c->indexer_n_head;
    const int r_dim = c->rope_dim > 0 ? c->rope_dim : D;
    const double *ifreq = f->ifreq_override ? f->ifreq_override : f->e->inv_freq;

    float *k_raw_cache  = f->idx_k_raw_override  ? f->idx_k_raw_override  : (a >= 0 && f->s->idx_k_raw  ? f->s->idx_k_raw[a]  : NULL);
    float *k_pool_cache = f->idx_k_pool_override ? f->idx_k_pool_override : (a >= 0 && f->s->idx_k_pool ? f->s->idx_k_pool[a] : NULL);
    if (KP > 0 && L->index_q_proj.w && L->index_k_proj.w && k_raw_cache && k_pool_cache) {
        float *idx_q = ws;
        float *idx_k = idx_q + (size_t)n * IH * ID;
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
        const void *kc = f->kc_override ? f->kc_override : f->s->kc[a];
        const void *vc = f->vc_override ? f->vc_override : f->s->vc[a];
        const int eb = f->s->kv_eb;

        if (n == 1) {
            int *sel_pos = (int *)(idx_k + (size_t)n * ID);
            int max_sel = c->indexer_top_k + KP;
            float *scores = (float *)(sel_pos + max_sel);
            int max_full_p = (f->pos0 + 1) / KP;
            int *pool_ids = (int *)(scores + max_full_p);
            int n_sel = 0;
            qsa_sparse_j_t j = {
                f, q, gate, out, idx_q, k_pool_cache, kc, vc, ifreq,
                sel_pos, &n_sel, scores, pool_ids, (size_t)max_sel, max_full_p,
                n_top_pool, r_dim, eb, scale, idx_scale
            };
            qsa_select_tok(&j, 0, sel_pos, &n_sel, scores, pool_ids);
            if (pool_size(f->e->pool) > 1 && H >= 4) {
                pool_run(f->e->pool, qsa_mha_job, &j);
            } else {
                for (int h = 0; h < H; h++) qsa_mha_one(&j, 0, h, sel_pos, n_sel);
            }
            return;
        }

        const size_t max_sel_per_tok = (size_t)(c->indexer_top_k + KP);
        const int max_full_p = (f->pos0 + n) / KP + 1;
        size_t sel_bytes    = (size_t)n * max_sel_per_tok * sizeof(int);
        size_t nsel_bytes   = (size_t)n * sizeof(int);
        size_t scores_bytes = (size_t)n * (size_t)max_full_p * sizeof(float);
        size_t pids_bytes   = (size_t)n * (size_t)max_full_p * sizeof(int);
        uint8_t *scratch = malloc(sel_bytes + nsel_bytes + scores_bytes + pids_bytes);
        if (!scratch) return;
        int   *sel_all    = (int *)scratch;
        int   *n_sel_arr  = (int *)(scratch + sel_bytes);
        float *scores_all = (float *)(scratch + sel_bytes + nsel_bytes);
        int   *pids_all   = (int *)(scratch + sel_bytes + nsel_bytes + scores_bytes);

        qsa_sparse_j_t j = {
            f, q, gate, out, idx_q, k_pool_cache, kc, vc, ifreq,
            sel_all, n_sel_arr, scores_all, pids_all, max_sel_per_tok, max_full_p,
            n_top_pool, r_dim, eb, scale, idx_scale
        };
        if (pool_size(f->e->pool) > 1) {
            pool_run(f->e->pool, qsa_select_job, &j);
            pool_run(f->e->pool, qsa_mha_job, &j);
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
    fw_t *f;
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
} q4_moe_j_t;

static void q4_moe_route_proj_job(void *c, int tid, int nth) {
    (void)tid; (void)nth;
    q4_moe_j_t *j = c;
    fw_t *f = j->f;
    const int E = f->c->n_embd, n_exp = f->c->n_expert, n = f->n, e_blocks = j->e_blocks;
    const float *gate_w = f->L->ffn_gate_inp;
#if defined(__AVX2__) && defined(__FMA__)
    if (n >= 4 && (E & 7) == 0) {
        const int n4 = n / 4, e2 = (n_exp + 1) / 2;
        const int total = n4 * e2;
        const int grain = total >= 256 ? 16 : (total >= 64 ? 4 : 1);
        int lo, hi;
        while (pool_next(f->e->pool, total, grain, &lo, &hi)) {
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
    while (pool_next(f->e->pool, total, grain, &lo, &hi)) {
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
    q4_moe_j_t *j = c;
    fw_t *f = j->f;
    const int n_exp = f->c->n_expert, K = f->c->n_expert_used, n = f->n;
    const int grain = n >= 128 ? 8 : 1;
    int lo, hi;
    while (pool_next(f->e->pool, n, grain, &lo, &hi)) {
        for (int t = lo; t < hi; t++)
            q4_moe_route_topk_tok(n_exp, K, j->logits + (size_t)t * n_exp,
                                  j->ids + (size_t)t * K, j->weights + (size_t)t * K);
    }
}

static void q4_shared_dot8(lfm_engine *e, const qmat *m, const block_q8 *aq, int row, float y[8]) {
    const int nb = m->in / QK;
    const int group = row / 8;
    size_t qs_step, d_step;
    mm_repack_steps(m->type, nb, &qs_step, &d_step);
    mm_dot8(e, m->type, nb, m->qs + group * qs_step, m->d + group * d_step, aq, y);
}

static void q4_shared_gate_up(q4_moe_j_t *j, int block) {
    const lfm_layer *L = j->f->L;
    lfm_engine *e = j->f->e;
    float gate[QK], up[QK];
    for (int r = 0; r < QK; r += 8) {
        q4_shared_dot8(e, &L->ffn_gate_shexp, e->qa, block * QK + r, gate + r);
        q4_shared_dot8(e, &L->ffn_up_shexp, e->qa, block * QK + r, up + r);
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

static void q4_moe_gu_job(void *c, int tid, int nth) {
    q4_moe_j_t *j = c;
    fw_t *f = j->f;
    const lfm_layer *L = f->L;
    const int E = f->c->n_embd, FF = f->c->n_ff_exp, K = f->c->n_expert_used, n = f->n;
    const int nb_e = E / QK, n_ff_blk = j->n_ff_blk;
    const qexps *ge = &L->ffn_gate_exps;
    const qexps *ue = &L->ffn_up_exps;
    const size_t rb_ge = gguf_row_bytes(ge->type, E);
    const size_t rb_ue = gguf_row_bytes(ue->type, E);
    if (n == 1) {
        const int routed = K * n_ff_blk;
        const int total = routed + (j->shared_act ? f->c->n_ff_shared / QK : 0);
        const int lo = (total * tid) / nth;
        const int hi = (total * (tid + 1)) / nth;
        const block_q8 *aq = f->e->qa;
        for (int idx = lo; idx < hi; idx++) {
            if (idx >= routed) {
                q4_shared_gate_up(j, idx - routed);
                continue;
            }
            int k = idx / n_ff_blk, blk = idx % n_ff_blk;
            int exp_id = j->ids[k];
            int r0 = blk * QK;
            int r_end = r0 + QK <= FF ? r0 + QK : FF;
            const uint8_t *gw = (const uint8_t *)ge->w + (size_t)exp_id * ge->expert_bytes;
            const uint8_t *uw = (const uint8_t *)ue->w + (size_t)exp_id * ue->expert_bytes;
            float go[QK], uo[QK], act[QK];
            int r = r0;
            for (; r + 4 <= r_end; r += 4)
                moe_dot4_q8(ge->type, nb_e, gw + (size_t)r * rb_ge, aq, go + (r - r0));
            for (; r < r_end; r++)
                go[r - r0] = moe_dot1_q8(ge->type, nb_e, gw + (size_t)r * rb_ge, aq);
            r = r0;
            for (; r + 4 <= r_end; r += 4)
                moe_dot4_q8(ue->type, nb_e, uw + (size_t)r * rb_ue, aq, uo + (r - r0));
            for (; r < r_end; r++)
                uo[r - r0] = moe_dot1_q8(ue->type, nb_e, uw + (size_t)r * rb_ue, aq);
            const int cnt_r = r_end - r0;
            for (int i = 0; i < cnt_r; i++) act[i] = silu(go[i]) * uo[i];
            quantize_q8(act, j->hq + (size_t)k * n_ff_blk + blk, cnt_r);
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
                    const block_q8 *aq = f->e->qa + (size_t)t * f->qstride;
                    float go[QK], uo[QK], act[QK];
                    int r = r0;
                    for (; r + 4 <= r_end; r += 4)
                        moe_dot4_q8(ge->type, nb_e, gw + (size_t)r * rb_ge, aq, go + (r - r0));
                    for (; r < r_end; r++)
                        go[r - r0] = moe_dot1_q8(ge->type, nb_e, gw + (size_t)r * rb_ge, aq);
                    r = r0;
                    for (; r + 4 <= r_end; r += 4)
                        moe_dot4_q8(ue->type, nb_e, uw + (size_t)r * rb_ue, aq, uo + (r - r0));
                    for (; r < r_end; r++)
                        uo[r - r0] = moe_dot1_q8(ue->type, nb_e, uw + (size_t)r * rb_ue, aq);
                    for (int i = 0; i < cnt_r; i++) act[i] = silu(go[i]) * uo[i];
                    quantize_q8(act, j->hq + ((size_t)t * K + k) * n_ff_blk + blk, cnt_r);
                    continue;
                }
                if (moe_dot2xN_supported(ge->type) && moe_dot2xN_supported(ue->type)) {
                    for (int c0 = 0; c0 < cnt; c0 += 4) {
                        int n_c = cnt - c0 < 4 ? cnt - c0 : 4;
                        if (n_c == 1) {
                            int t = j->u_tok[off + c0], k = j->u_k[off + c0];
                            const block_q8 *aq = f->e->qa + (size_t)t * f->qstride;
                            float go[QK], uo[QK], act[QK];
                            int r = r0;
                            for (; r + 4 <= r_end; r += 4)
                                moe_dot4_q8(ge->type, nb_e, gw + (size_t)r * rb_ge, aq, go + (r - r0));
                            for (; r < r_end; r++)
                                go[r - r0] = moe_dot1_q8(ge->type, nb_e, gw + (size_t)r * rb_ge, aq);
                            r = r0;
                            for (; r + 4 <= r_end; r += 4)
                                moe_dot4_q8(ue->type, nb_e, uw + (size_t)r * rb_ue, aq, uo + (r - r0));
                            for (; r < r_end; r++)
                                uo[r - r0] = moe_dot1_q8(ue->type, nb_e, uw + (size_t)r * rb_ue, aq);
                            for (int i = 0; i < cnt_r; i++) act[i] = silu(go[i]) * uo[i];
                            quantize_q8(act, j->hq + ((size_t)t * K + k) * n_ff_blk + blk, cnt_r);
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
                            aq_ptr = f->e->qa + (size_t)t0 * f->qstride;
                        } else if (nb_e <= 128) {
                            for (int c = 0; c < n_c; c++) {
                                int t = j->u_tok[off + c0 + c];
                                memcpy(aq_buf + (size_t)c * nb_e,
                                       f->e->qa + (size_t)t * f->qstride,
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
                                moe_dot2xN_q8(f->e, ge->type, nb_e, gw + (size_t)r * rb_ge, aq_ptr, astride, n_c, og);
                                moe_dot2xN_q8(f->e, ue->type, nb_e, uw + (size_t)r * rb_ue, aq_ptr, astride, n_c, ou);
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
                            const block_q8 *aq = f->e->qa + (size_t)t * f->qstride;
                            float go[QK], uo[QK], act[QK];
                            int r = r0;
                            for (; r + 4 <= r_end; r += 4)
                                moe_dot4_q8(ge->type, nb_e, gw + (size_t)r * rb_ge, aq, go + (r - r0));
                            for (; r < r_end; r++)
                                go[r - r0] = moe_dot1_q8(ge->type, nb_e, gw + (size_t)r * rb_ge, aq);
                            r = r0;
                            for (; r + 4 <= r_end; r += 4)
                                moe_dot4_q8(ue->type, nb_e, uw + (size_t)r * rb_ue, aq, uo + (r - r0));
                            for (; r < r_end; r++)
                                uo[r - r0] = moe_dot1_q8(ue->type, nb_e, uw + (size_t)r * rb_ue, aq);
                            for (int i = 0; i < cnt_r; i++) act[i] = silu(go[i]) * uo[i];
                            quantize_q8(act, j->hq + ((size_t)t * K + k) * n_ff_blk + blk, cnt_r);
                        }
                    }
                    continue;
                }
                for (int c = 0; c < cnt; c++) {
                    int t = j->u_tok[off + c], k = j->u_k[off + c];
                    const block_q8 *aq = f->e->qa + (size_t)t * f->qstride;
                    float act[QK] = { 0 };
                    int r = r0;
                    for (; r + 4 <= r_end; r += 4) {
                        float go[4], uo[4];
                        moe_dot4_q8(ge->type, nb_e, gw + (size_t)r * rb_ge, aq, go);
                        moe_dot4_q8(ue->type, nb_e, uw + (size_t)r * rb_ue, aq, uo);
                        for (int i = 0; i < 4; i++) act[r - r0 + i] = silu(go[i]) * uo[i];
                    }
                    for (; r < r_end; r++) {
                        float go = moe_dot1_q8(ge->type, nb_e, gw + (size_t)r * rb_ge, aq);
                        float uo = moe_dot1_q8(ue->type, nb_e, uw + (size_t)r * rb_ue, aq);
                        act[r - r0] = silu(go) * uo;
                    }
                    quantize_q8(act, j->hq + ((size_t)t * K + k) * n_ff_blk + blk, cnt_r);
                }
        }
        return;
    }
    const int total = n * K * n_ff_blk;
    int lo, hi;
    while (pool_next(f->e->pool, total, 1, &lo, &hi)) {
        for (int idx = lo; idx < hi; idx++) {
            int tk = idx / n_ff_blk, blk = idx % n_ff_blk;
            int t = tk / K, k = tk % K;
            int exp_id = j->ids[(size_t)t * K + k];
            int r0 = blk * QK;
            int r_end = r0 + QK <= FF ? r0 + QK : FF;
            const block_q8 *aq = f->e->qa + (size_t)t * f->qstride;
            const uint8_t *gw = (const uint8_t *)ge->w + (size_t)exp_id * ge->expert_bytes;
            const uint8_t *uw = (const uint8_t *)ue->w + (size_t)exp_id * ue->expert_bytes;
            float act[QK] = { 0 };
            int r = r0;
            for (; r + 4 <= r_end; r += 4) {
                float go[4], uo[4];
                moe_dot4_q8(ge->type, nb_e, gw + (size_t)r * rb_ge, aq, go);
                moe_dot4_q8(ue->type, nb_e, uw + (size_t)r * rb_ue, aq, uo);
                for (int i = 0; i < 4; i++) act[r - r0 + i] = silu(go[i]) * uo[i];
            }
            for (; r < r_end; r++) {
                float go = moe_dot1_q8(ge->type, nb_e, gw + (size_t)r * rb_ge, aq);
                float uo = moe_dot1_q8(ue->type, nb_e, uw + (size_t)r * rb_ue, aq);
                act[r - r0] = silu(go) * uo;
            }
            quantize_q8(act, j->hq + ((size_t)t * K + k) * n_ff_blk + blk, r_end - r0);
        }
    }
}

static void q4_moe_down_job(void *c, int tid, int nth) {
    q4_moe_j_t *j = c;
    fw_t *f = j->f;
    const lfm_layer *L = f->L;
    const int E = f->c->n_embd, FF = f->c->n_ff_exp, K = f->c->n_expert_used, n = f->n;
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
            const float w_k = j->weights[k];
            const uint8_t *dw_base = (const uint8_t *)de->w + (size_t)exp_id * de->expert_bytes;
            const block_q8 *hq_k = j->hq + (size_t)k * n_ff_blk;
            int r = r0;
            if (k == 0) {
                for (; r + 4 <= r1; r += 4) {
                    float do4[4];
                    moe_dot4_q8(de->type, nb_ff, dw_base + (size_t)r * rb_de, hq_k, do4);
                    for (int i = 0; i < 4; i++) op[r + i] = w_k * do4[i];
                }
                for (; r < r1; r++)
                    op[r] = w_k * moe_dot1_q8(de->type, nb_ff, dw_base + (size_t)r * rb_de, hq_k);
            } else {
                for (; r + 4 <= r1; r += 4) {
                    float do4[4];
                    moe_dot4_q8(de->type, nb_ff, dw_base + (size_t)r * rb_de, hq_k, do4);
                    for (int i = 0; i < 4; i++) op[r + i] += w_k * do4[i];
                }
                for (; r < r1; r++)
                    op[r] += w_k * moe_dot1_q8(de->type, nb_ff, dw_base + (size_t)r * rb_de, hq_k);
            }
        }
        if (j->shared_act) {
            const int groups = E / 8;
            for (int g = groups * tid / nth; g < groups * (tid + 1) / nth; g++)
                q4_shared_dot8(f->e, &L->ffn_down_shexp, j->shared_act, g * 8, j->shared_out + g * 8);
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
                            moe_dot2xN_q8(f->e, de->type, nb_ff, dw_base + (size_t)r * rb_de, hq_buf, n_ff_blk, cnt, do2);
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
                        float w_k = j->weights[(size_t)t * K + k];
                        float *op = j->out + (size_t)t * E;
                        const block_q8 *hq_k = j->hq + ((size_t)t * K + k) * n_ff_blk;
                        int r = r0;
                        for (; r + 4 <= r1; r += 4) {
                            float do4[4];
                            moe_dot4_q8(de->type, nb_ff, dw_base + (size_t)r * rb_de, hq_k, do4);
                            for (int i = 0; i < 4; i++) op[r + i] += w_k * do4[i];
                        }
                        for (; r < r1; r++)
                            op[r] += w_k * moe_dot1_q8(de->type, nb_ff, dw_base + (size_t)r * rb_de, hq_k);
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
                        moe_dot2xN_q8(f->e, de->type, nb_ff, dw_base + (size_t)r * rb_de, hq_buf, n_ff_blk, n_c, do2);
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
                float w_k = j->weights[(size_t)t * K + k];
                float *op = j->out + (size_t)t * E;
                const block_q8 *hq_k = j->hq + ((size_t)t * K + k) * n_ff_blk;
                int r = r0;
                for (; r + 4 <= r1; r += 4) {
                    float do4[4];
                    moe_dot4_q8(de->type, nb_ff, dw_base + (size_t)r * rb_de, hq_k, do4);
                    for (int i = 0; i < 4; i++) op[r + i] += w_k * do4[i];
                }
                for (; r < r1; r++)
                    op[r] += w_k * moe_dot1_q8(de->type, nb_ff, dw_base + (size_t)r * rb_de, hq_k);
            }
        }
        return;
    }
    const int total = n * e_out_blk;
    int lo, hi;
    while (pool_next(f->e->pool, total, 1, &lo, &hi)) {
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

int run_q4_shexp_gpu(fw_t *f, const float *cur, float *out,
                     float *sh_g, float *sh_u, float *sh_out,
                     int ha_ready, int sync) {
    lfm_engine *e = f->e; const lfm_config *c = f->c; const lfm_layer *L = f->L;
    const int n = f->n, E = c->n_embd, FF_sh = c->n_ff_shared;
    if (!e->gpu || !e->ha_is_gpu || !e->q4_buf_is_gpu) return -1;
    if (!ha_ready && lfm_gpu_quant_f16(e->gpu, cur, E, e->ha, E, n, E) != 0) return -1;
    /* Fused 2D SLM gate+up+silu -> f16 into e->hb (LFMX_GPU_GU_2D=0: 2 GEMMs + silu_mul into e->ha). */
    const void *act_buf = e->ha;
    if (lfm_gpu_gu_2d_enabled(e->gpu) && e->hb &&
        lfm_gpu_mm_q4_f16_gate_up_act_async(e->gpu, &L->ffn_gate_shexp, &L->ffn_up_shexp,
                                            e->ha, E, e->hb, FF_sh, n, 0) == 0) {
        act_buf = e->hb;
    } else {
        mm_task ts1[] = { { &L->ffn_gate_shexp, sh_g, FF_sh }, { &L->ffn_up_shexp, sh_u, FF_sh } };
        if (lfm_gpu_mm_q_f16_async(e->gpu, ts1, 2, e->ha, E, n) != 0) return -1;
        if (lfm_gpu_silu_mul_f16(e->gpu, sh_g, FF_sh, sh_u, FF_sh, e->ha, FF_sh, n, FF_sh) != 0) return -1;
    }
    mm_task ts2[] = { { &L->ffn_down_shexp, sh_out, E } };
    if (lfm_gpu_mm_q_f16_async(e->gpu, ts2, 1, act_buf, FF_sh, n) != 0) return -1;
    if (lfm_gpu_q4_shexp_gate_add(e->gpu, out, cur, L->ffn_gate_inp_shexp, sh_out, n, E) != 0) return -1;
    return sync ? lfm_gpu_sync(e->gpu) : 0;
}

int ops_q4_moe_ex(fw_t *f, const float *cur, float *out, float *ws, int ha_ready, int sync_out) {
    const lfm_config *c = f->c;
    const lfm_layer *L = f->L;
    const int n = f->n, E = c->n_embd, FF = c->n_ff_exp, FF_sh = c->n_ff_shared;
    const int n_exp = c->n_expert, K = c->n_expert_used;
    const int n_ff_blk = (FF + QK - 1) / QK;

    float *logits  = ws;
    float *weights = logits + (size_t)n * n_exp;
    float *sh_g    = weights + (size_t)n * K;
    float *sh_u    = sh_g + (size_t)n * FF_sh;
    float *sh_out  = sh_u + (size_t)n * FF_sh;
    int32_t *ids   = (int32_t *)(sh_out + (size_t)n * E);
    block_q8 *hq   = (block_q8 *)(ids + (size_t)n * K);

    const int pr = f->e->prof_on, pm = n > 1 ? 1 : 0;
    double pt = pr ? ops_profile_now() : 0.0;

    q4_moe_j_t j = {
        f, cur, out, logits, weights, ids, hq,
        (n_exp + 3) / 4, n_ff_blk, (E + 15) / 16,
        0, NULL, NULL, NULL, NULL, NULL, NULL
    };

    /* 1. Softmax router + top-K + normalize */
    pool_run(f->e->pool, q4_moe_route_proj_job, &j);
    if (n == 1) {
        q4_moe_route_topk_tok(n_exp, K, logits, ids, weights);
    } else {
        pool_run(f->e->pool, q4_moe_route_topk_job, &j);
    }
    if (pr) { double now = ops_profile_now(); f->e->q4_prof[pm].moe_route += now - pt; pt = now; }

    const int use_gpu_moe = q4_gpu_f16_active(f) && f->e->q4_buf_is_gpu;
    int cpu_quant_done = 0;
    if (use_gpu_moe && qwen4_moe_gpu(f, cur, out, ids, weights, ha_ready) == 0) {
        if (pr) { double now = ops_profile_now(); f->e->q4_prof[pm].moe_exps += now - pt; pt = now; }
        goto shared_expert;
    }

    /* 2. Routed experts from mmap */
    ops_quant(f, cur, E, E);
    cpu_quant_done = 1;
    ha_ready = 0;
    if (f->ha_ready || f->e->fp16) {
        for (int t = 0; t < n; t++)
            quantize_q8(cur + (size_t)t * E, f->e->qa + (size_t)t * (E / QK), E);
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
    if (n == 1 && !use_gpu_moe && !f->e->fp16 && !fw_had_block(f) &&
        FF_sh > 0 && FF_sh % QK == 0 && E % QK == 0 && c->n_ff == FF_sh) {
        const char *fuse = getenv("LFMX_QWEN4_SHARED_FUSION");
        if (fuse && strcmp(fuse, "1") == 0 &&
            L->ffn_gate_shexp.qs && L->ffn_gate_shexp.d && !L->ffn_gate_shexp.had_block &&
            L->ffn_up_shexp.qs && L->ffn_up_shexp.d && !L->ffn_up_shexp.had_block &&
            L->ffn_down_shexp.qs && L->ffn_down_shexp.d && !L->ffn_down_shexp.had_block) {
            /* The fused path needs only Q8 blocks in the shared up scratch. */
            j.shared_act = (block_q8 *)sh_u;
            j.shared_out = sh_out;
        }
    }
    pool_run(f->e->pool, q4_moe_gu_job, &j);
    pool_run(f->e->pool, q4_moe_down_job, &j);
    free(u_tok_heap);
    free(u_k_heap);
    if (pr) { double now = ops_profile_now(); f->e->q4_prof[pm].moe_exps += now - pt; pt = now; }

    /* 3. Shared expert */
shared_expert:;
    if (use_gpu_moe && f->e->ha_is_gpu &&
        run_q4_shexp_gpu(f, cur, out, sh_g, sh_u, sh_out, ha_ready, sync_out) == 0) {
        if (pr) f->e->q4_prof[pm].shexp += ops_profile_now() - pt;
        return !sync_out;
    }
    if (use_gpu_moe) lfm_gpu_sync(f->e->gpu);
    if (!j.shared_act) {
        if (!cpu_quant_done) ops_quant(f, cur, E, E);
        mm_task ts1[] = { { &L->ffn_gate_shexp, sh_g, FF_sh }, { &L->ffn_up_shexp, sh_u, FF_sh } };
        ops_mm(f, ts1, 2);
        ops_act_mul_quant(f, sh_g, sh_u, FF_sh, LFM_ACT_SILU);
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
    if (pr) f->e->q4_prof[pm].shexp += ops_profile_now() - pt;
    return 0;
}

void ops_q4_moe(fw_t *f, const float *cur, float *out, float *ws) {
    ops_q4_moe_ex(f, cur, out, ws, 0, 1);
}

