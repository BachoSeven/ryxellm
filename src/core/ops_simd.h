/* Shared SIMD math, quantization, and RMSNorm inline helpers for core & model ops. */
#ifndef XELLM_OPS_SIMD_H
#define XELLM_OPS_SIMD_H

#include "engine_int.h"
#include <math.h>
#include <time.h>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

static inline double xellm_prof_now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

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

static inline int gpu_pipeline_active(xellm_fwd_ctx *f) {
    if (f->session && f->session->n_images > 0) return 0;
    xellm_engine *e = f->engine;
    const xellm_config *c = f->cfg;
    if (c->arch == ARCH_QWEN4EXP || c->arch == ARCH_INKLING2 || c->arch == ARCH_INKLING2_LOOP)
        return 0;
    return !fw_had_block(f) && !f->kc_override && !f->kv_readonly && xellm_engine_gpu_active(e) && !e->fp16 &&
           (e->gpu_mode == 2 || f->n_tok >= e->gpu_min_n) && c->head_dim >= 128 && c->head_dim <= XELLM_MAX_HEAD_DIM &&
           e->gpu_mode >= 1;
}

#define run_tokens ops_run_tokens

#endif
