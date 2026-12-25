#include "kv_tq4.h"
#include "quant.h"
#include <math.h>
#include <string.h>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

/* Optimal 16-level (4-bit) Gaussian Lloyd-Max codebook for N(0, 1). */
const float xellm_tq4_centroids[16] = {
    -2.73316633f, -2.06967329f, -1.61873319f, -1.25688789f,
    -0.94292430f, -0.65724577f, -0.38839055f, -0.12852205f,
     0.12852205f,  0.38839055f,  0.65724577f,  0.94292430f,
     1.25688789f,  1.61873319f,  2.06967329f,  2.73316633f
};

const float xellm_tq4_bounds[15] = {
    -2.40141981f, -1.84420324f, -1.43781054f, -1.09990609f,
    -0.80008503f, -0.52281816f, -0.25845630f,  0.00000000f,
     0.25845630f,  0.52281816f,  0.80008503f,  1.09990609f,
     1.43781054f,  1.84420324f,  2.40141981f
};

const uint16_t xellm_tq4_centroids_f16[16] = {
    0xc177, 0xc024, 0xbe7a, 0xbd07, 0xbb8b, 0xb942, 0xb637, 0xb01d,
    0x301d, 0x3637, 0x3942, 0x3b8b, 0x3d07, 0x3e7a, 0x4024, 0x4177
};

#if defined(__AVX2__) && defined(__F16C__)
/* Low and high byte tables for vpshufb 16-entry FP16 LUT unpack. */
static const uint8_t g_tq4_lut_lo[16] = {
    0x77, 0x24, 0x7a, 0x07, 0x8b, 0x42, 0x37, 0x1d,
    0x1d, 0x37, 0x42, 0x8b, 0x07, 0x7a, 0x24, 0x77
};
static const uint8_t g_tq4_lut_hi[16] = {
    0xc1, 0xc0, 0xbe, 0xbd, 0xbb, 0xb9, 0xb6, 0xb0,
    0x30, 0x36, 0x39, 0x3b, 0x3d, 0x3e, 0x40, 0x41
};
#endif

static inline uint32_t splitmix32(uint64_t x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return (uint32_t)(x ^ (x >> 31));
}

void xellm_tq4_apply_signs(float *vec, int layer, int kv_head, int dim) {
    uint64_t seed = ((uint64_t)(uint32_t)layer << 32) | (uint64_t)(uint32_t)kv_head;
    uint32_t *bits = (uint32_t *)vec;
    for (int i = 0; i < dim; i += 32) {
        uint32_t mask = splitmix32(seed ^ ((uint64_t)(uint32_t)i * 0x9e3779b97f4a7c15ull));
        int lim = dim - i < 32 ? dim - i : 32;
        for (int j = 0; j < lim; j++) {
            bits[i + j] ^= ((mask >> j) & 1u) << 31;
        }
    }
}

void xellm_tq4_fwht(float *vec, int dim) {
    if (dim <= 1) return;
#if defined(__AVX2__)
    /* Butterfly stages h = 1, 2, 4 within 8-float YMM registers for dim >= 8. */
    if (dim >= 8) {
        for (int i = 0; i < dim; i += 8) {
            __m256 v = _mm256_loadu_ps(vec + i);
            /* h = 1: permute pairs (0<->1, 2<->3, 4<->5, 6<->7) */
            __m256 p1 = _mm256_permute_ps(v, 0xB1);
            __m256 s1 = _mm256_mul_ps(v, _mm256_set_ps(-1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f));
            v = _mm256_add_ps(p1, s1);
            /* wait: for [a, b]: out[0]=a+b, out[1]=a-b.
             * With v=[a,b], p1=[b,a], s1=[a,-b]: p1+s1 = [b+a, a-b]. Exact! */

            /* h = 2: permute pairs of 2 (0,1 <-> 2,3) */
            __m256 p2 = _mm256_permute_ps(v, 0x4E);
            __m256 s2 = _mm256_mul_ps(v, _mm256_set_ps(-1.0f, -1.0f, 1.0f, 1.0f, -1.0f, -1.0f, 1.0f, 1.0f));
            v = _mm256_add_ps(p2, s2);

            /* h = 4: permute 128-bit lanes */
            __m256 p4 = _mm256_permute2f128_ps(v, v, 0x01);
            __m256 s4 = _mm256_mul_ps(v, _mm256_set_ps(-1.0f, -1.0f, -1.0f, -1.0f, 1.0f, 1.0f, 1.0f, 1.0f));
            v = _mm256_add_ps(p4, s4);

            _mm256_storeu_ps(vec + i, v);
        }
        for (int h = 8; h < dim; h <<= 1) {
            for (int i = 0; i < dim; i += h << 1) {
                for (int j = i; j < i + h; j += 8) {
                    __m256 a = _mm256_loadu_ps(vec + j);
                    __m256 b = _mm256_loadu_ps(vec + j + h);
                    _mm256_storeu_ps(vec + j, _mm256_add_ps(a, b));
                    _mm256_storeu_ps(vec + j + h, _mm256_sub_ps(a, b));
                }
            }
        }
        float inv_sqrt = 1.0f / sqrtf((float)dim);
        __m256 vscale = _mm256_set1_ps(inv_sqrt);
        for (int i = 0; i < dim; i += 8) {
            _mm256_storeu_ps(vec + i, _mm256_mul_ps(_mm256_loadu_ps(vec + i), vscale));
        }
        return;
    }
#endif
    for (int h = 1; h < dim; h <<= 1) {
        for (int i = 0; i < dim; i += h << 1) {
            for (int j = i; j < i + h; j++) {
                float a = vec[j];
                float b = vec[j + h];
                vec[j] = a + b;
                vec[j + h] = a - b;
            }
        }
    }
    float inv_sqrt = 1.0f / sqrtf((float)dim);
    for (int i = 0; i < dim; i++) vec[i] *= inv_sqrt;
}

void xellm_tq4_transform_q(float *q, int layer, int kv_head, int dim) {
    xellm_tq4_apply_signs(q, layer, kv_head, dim);
    xellm_tq4_fwht(q, dim);
}

void xellm_tq4_untransform_o(float *out, int layer, int kv_head, int dim) {
    xellm_tq4_fwht(out, dim);
    xellm_tq4_apply_signs(out, layer, kv_head, dim);
}

static inline uint8_t quantize_scalar_lloyd_max(float z) {
    int idx = 0;
    if (z >= xellm_tq4_bounds[7])  idx += 8;
    if (z >= xellm_tq4_bounds[idx + 3]) idx += 4;
    if (z >= xellm_tq4_bounds[idx + 1]) idx += 2;
    if (z >= xellm_tq4_bounds[idx])     idx += 1;
    return (uint8_t)idx;
}

void xellm_tq4_pack_head(const float *src, void *dst, int layer, int kv_head, int dim) {
    float buf[512];
    memcpy(buf, src, (size_t)dim * sizeof(float));
    xellm_tq4_apply_signs(buf, layer, kv_head, dim);
    xellm_tq4_fwht(buf, dim);

    float sum_sq = 0.0f;
#if defined(__AVX2__)
    if (dim >= 8) {
        __m256 acc = _mm256_setzero_ps();
        for (int i = 0; i < dim; i += 8) {
            __m256 v = _mm256_loadu_ps(buf + i);
            acc = _mm256_fmadd_ps(v, v, acc);
        }
        __m128 h = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
        h = _mm_add_ps(h, _mm_movehl_ps(h, h));
        h = _mm_add_ss(h, _mm_shuffle_ps(h, h, 1));
        sum_sq = _mm_cvtss_f32(h);
    } else
#endif
    {
        for (int i = 0; i < dim; i++) sum_sq += buf[i] * buf[i];
    }

    float rms = sqrtf(sum_sq / (float)dim);
    uint16_t scale_f16 = lf_f32_to_f16(rms);
    float scale_val = lf_f16_to_f32(scale_f16);
    uint8_t *out = (uint8_t *)dst;
    if (scale_val == 0.0f) {
        memset(out, 0, XELLM_TQ4_HEAD_BYTES(dim));
        return;
    }

    float inv_rms = 1.0f / scale_val;
#if defined(__AVX2__)
    if (dim >= 32) {
        __m256 vinv = _mm256_set1_ps(inv_rms);
        __m256 vb[15];
        for (int k = 0; k < 15; k++) vb[k] = _mm256_set1_ps(xellm_tq4_bounds[k]);
        for (int b = 0; b < dim; b += 32) {
            __m256 z0 = _mm256_mul_ps(_mm256_loadu_ps(buf + b),      vinv);
            __m256 z1 = _mm256_mul_ps(_mm256_loadu_ps(buf + b + 8),  vinv);
            __m256 z2 = _mm256_mul_ps(_mm256_loadu_ps(buf + b + 16), vinv);
            __m256 z3 = _mm256_mul_ps(_mm256_loadu_ps(buf + b + 24), vinv);
            __m256i c0 = _mm256_setzero_si256();
            __m256i c1 = _mm256_setzero_si256();
            __m256i c2 = _mm256_setzero_si256();
            __m256i c3 = _mm256_setzero_si256();
            for (int k = 0; k < 15; k++) {
                c0 = _mm256_sub_epi32(c0, _mm256_castps_si256(_mm256_cmp_ps(z0, vb[k], _CMP_GE_OQ)));
                c1 = _mm256_sub_epi32(c1, _mm256_castps_si256(_mm256_cmp_ps(z1, vb[k], _CMP_GE_OQ)));
                c2 = _mm256_sub_epi32(c2, _mm256_castps_si256(_mm256_cmp_ps(z2, vb[k], _CMP_GE_OQ)));
                c3 = _mm256_sub_epi32(c3, _mm256_castps_si256(_mm256_cmp_ps(z3, vb[k], _CMP_GE_OQ)));
            }
            __m256i p02 = _mm256_or_si256(c0, _mm256_slli_epi32(c2, 4));
            __m256i p13 = _mm256_or_si256(c1, _mm256_slli_epi32(c3, 4));
            __m256i p16 = _mm256_permute4x64_epi64(_mm256_packus_epi32(p02, p13), 0xD8);
            __m256i p8  = _mm256_packus_epi16(p16, _mm256_setzero_si256());
            __m128i packed = _mm_unpacklo_epi64(_mm256_castsi256_si128(p8), _mm256_extracti128_si256(p8, 1));
            _mm_storeu_si128((__m128i *)(out + (b >> 1)), packed);
        }
        memcpy(out + (dim >> 1), &scale_f16, sizeof(scale_f16));
        return;
    }
#endif
    uint8_t q[512];
    for (int i = 0; i < dim; i++) {
        q[i] = quantize_scalar_lloyd_max(buf[i] * inv_rms);
    }
    for (int b = 0; b < dim; b += 32) {
        uint8_t *p = out + (b >> 1);
        for (int j = 0; j < 16; j++) {
            p[j] = (uint8_t)(q[b + j] | (q[b + 16 + j] << 4));
        }
    }
    memcpy(out + (dim >> 1), &scale_f16, sizeof(scale_f16));
}

void xellm_tq4_unpack_had(const void *src, float *dst, int dim) {
    const uint8_t *p = (const uint8_t *)src;
    uint16_t scale_f16;
    memcpy(&scale_f16, p + (dim >> 1), sizeof(scale_f16));
    float scale = lf_f16_to_f32(scale_f16);
    if (scale == 0.0f) {
        memset(dst, 0, (size_t)dim * sizeof(float));
        return;
    }
#if defined(__AVX2__) && defined(__F16C__)
    const __m128i lut_lo = _mm_loadu_si128((const __m128i *)g_tq4_lut_lo);
    const __m128i lut_hi = _mm_loadu_si128((const __m128i *)g_tq4_lut_hi);
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m256 vscale = _mm256_set1_ps(scale);
    for (int b = 0; b < dim; b += 32) {
        __m128i packed = _mm_loadu_si128((const __m128i *)(p + (b >> 1)));
        __m128i lo_idx = _mm_and_si128(packed, mask0f);
        __m128i hi_idx = _mm_and_si128(_mm_srli_epi16(packed, 4), mask0f);

        __m128i lo_b0 = _mm_shuffle_epi8(lut_lo, lo_idx);
        __m128i lo_b1 = _mm_shuffle_epi8(lut_hi, lo_idx);
        __m128i f16_0 = _mm_unpacklo_epi8(lo_b0, lo_b1);
        __m128i f16_1 = _mm_unpackhi_epi8(lo_b0, lo_b1);

        __m128i hi_b0 = _mm_shuffle_epi8(lut_lo, hi_idx);
        __m128i hi_b1 = _mm_shuffle_epi8(lut_hi, hi_idx);
        __m128i f16_2 = _mm_unpacklo_epi8(hi_b0, hi_b1);
        __m128i f16_3 = _mm_unpackhi_epi8(hi_b0, hi_b1);

        _mm256_storeu_ps(dst + b,      _mm256_mul_ps(_mm256_cvtph_ps(f16_0), vscale));
        _mm256_storeu_ps(dst + b + 8,  _mm256_mul_ps(_mm256_cvtph_ps(f16_1), vscale));
        _mm256_storeu_ps(dst + b + 16, _mm256_mul_ps(_mm256_cvtph_ps(f16_2), vscale));
        _mm256_storeu_ps(dst + b + 24, _mm256_mul_ps(_mm256_cvtph_ps(f16_3), vscale));
    }
#else
    for (int b = 0; b < dim; b += 32) {
        const uint8_t *blk = p + (b >> 1);
        for (int j = 0; j < 16; j++) {
            uint8_t byte = blk[j];
            dst[b + j]      = xellm_tq4_centroids[byte & 0x0Fu] * scale;
            dst[b + 16 + j] = xellm_tq4_centroids[byte >> 4]    * scale;
        }
    }
#endif
}

void xellm_tq4_unpack_head(const void *src, float *dst, int layer, int kv_head, int dim) {
    xellm_tq4_unpack_had(src, dst, dim);
    xellm_tq4_fwht(dst, dim);
    xellm_tq4_apply_signs(dst, layer, kv_head, dim);
}

#if defined(__AVX2__)
static inline __m128 tq4_hsum4_256(__m256 s0, __m256 s1, __m256 s2, __m256 s3) {
    __m128 t0 = _mm_add_ps(_mm256_castps256_ps128(s0), _mm256_extractf128_ps(s0, 1));
    __m128 t1 = _mm_add_ps(_mm256_castps256_ps128(s1), _mm256_extractf128_ps(s1, 1));
    __m128 t2 = _mm_add_ps(_mm256_castps256_ps128(s2), _mm256_extractf128_ps(s2, 1));
    __m128 t3 = _mm_add_ps(_mm256_castps256_ps128(s3), _mm256_extractf128_ps(s3, 1));
    _MM_TRANSPOSE4_PS(t0, t1, t2, t3);
    return _mm_add_ps(_mm_add_ps(t0, t2), _mm_add_ps(t1, t3));
}
#endif

void xellm_tq4_dot_k_4q(const float *q0, const float *q1, const float *q2, const float *q3, int nh,
                      const void *k0_tq4, const void *k1_tq4, int dim, float attn_scale,
                      float out0[4], float out1[4]) {
    const uint8_t *p0 = (const uint8_t *)k0_tq4;
    const uint8_t *p1 = (const uint8_t *)k1_tq4;
    uint16_t s0_f16, s1_f16;
    memcpy(&s0_f16, p0 + (dim >> 1), sizeof(s0_f16));
    memcpy(&s1_f16, p1 + (dim >> 1), sizeof(s1_f16));
    float sc0 = lf_f16_to_f32(s0_f16) * attn_scale;
    float sc1 = lf_f16_to_f32(s1_f16) * attn_scale;

#if defined(__AVX2__) && defined(__F16C__)
    const __m128i lut_lo = _mm_loadu_si128((const __m128i *)g_tq4_lut_lo);
    const __m128i lut_hi = _mm_loadu_si128((const __m128i *)g_tq4_lut_hi);
    const __m128i mask0f = _mm_set1_epi8(0x0F);

    __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps();
    __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps();
    __m256 a20 = _mm256_setzero_ps(), a21 = _mm256_setzero_ps();
    __m256 a30 = _mm256_setzero_ps(), a31 = _mm256_setzero_ps();

    for (int b = 0; b < dim; b += 32) {
        __m128i pk0 = _mm_loadu_si128((const __m128i *)(p0 + (b >> 1)));
        __m128i pk1 = _mm_loadu_si128((const __m128i *)(p1 + (b >> 1)));

        __m128i l0 = _mm_and_si128(pk0, mask0f), h0 = _mm_and_si128(_mm_srli_epi16(pk0, 4), mask0f);
        __m128i l1 = _mm_and_si128(pk1, mask0f), h1 = _mm_and_si128(_mm_srli_epi16(pk1, 4), mask0f);

        __m128i k0_lo_b0 = _mm_shuffle_epi8(lut_lo, l0), k0_lo_b1 = _mm_shuffle_epi8(lut_hi, l0);
        __m128i k0_hi_b0 = _mm_shuffle_epi8(lut_lo, h0), k0_hi_b1 = _mm_shuffle_epi8(lut_hi, h0);
        __m128i k1_lo_b0 = _mm_shuffle_epi8(lut_lo, l1), k1_lo_b1 = _mm_shuffle_epi8(lut_hi, l1);
        __m128i k1_hi_b0 = _mm_shuffle_epi8(lut_lo, h1), k1_hi_b1 = _mm_shuffle_epi8(lut_hi, h1);

        __m256 k0_v[4] = {
            _mm256_cvtph_ps(_mm_unpacklo_epi8(k0_lo_b0, k0_lo_b1)),
            _mm256_cvtph_ps(_mm_unpackhi_epi8(k0_lo_b0, k0_lo_b1)),
            _mm256_cvtph_ps(_mm_unpacklo_epi8(k0_hi_b0, k0_hi_b1)),
            _mm256_cvtph_ps(_mm_unpackhi_epi8(k0_hi_b0, k0_hi_b1))
        };
        __m256 k1_v[4] = {
            _mm256_cvtph_ps(_mm_unpacklo_epi8(k1_lo_b0, k1_lo_b1)),
            _mm256_cvtph_ps(_mm_unpackhi_epi8(k1_lo_b0, k1_lo_b1)),
            _mm256_cvtph_ps(_mm_unpacklo_epi8(k1_hi_b0, k1_hi_b1)),
            _mm256_cvtph_ps(_mm_unpackhi_epi8(k1_hi_b0, k1_hi_b1))
        };

        for (int s = 0; s < 4; s++) {
            int off = b + s * 8;
            __m256 qv0 = _mm256_loadu_ps(q0 + off);
            a00 = _mm256_fmadd_ps(qv0, k0_v[s], a00);
            a01 = _mm256_fmadd_ps(qv0, k1_v[s], a01);
            if (nh > 1) {
                __m256 qv1 = _mm256_loadu_ps(q1 + off);
                a10 = _mm256_fmadd_ps(qv1, k0_v[s], a10);
                a11 = _mm256_fmadd_ps(qv1, k1_v[s], a11);
            }
            if (nh > 2) {
                __m256 qv2 = _mm256_loadu_ps(q2 + off);
                a20 = _mm256_fmadd_ps(qv2, k0_v[s], a20);
                a21 = _mm256_fmadd_ps(qv2, k1_v[s], a21);
            }
            if (nh > 3) {
                __m256 qv3 = _mm256_loadu_ps(q3 + off);
                a30 = _mm256_fmadd_ps(qv3, k0_v[s], a30);
                a31 = _mm256_fmadd_ps(qv3, k1_v[s], a31);
            }
        }
    }

    __m128 vs0 = _mm_mul_ps(tq4_hsum4_256(a00, a10, a20, a30), _mm_set1_ps(sc0));
    __m128 vs1 = _mm_mul_ps(tq4_hsum4_256(a01, a11, a21, a31), _mm_set1_ps(sc1));
    _mm_storeu_ps(out0, vs0);
    _mm_storeu_ps(out1, vs1);
#else
    float buf0[512], buf1[512];
    xellm_tq4_unpack_had(k0_tq4, buf0, dim);
    xellm_tq4_unpack_had(k1_tq4, buf1, dim);
    const float *qs[4] = { q0, q1, q2, q3 };
    for (int r = 0; r < nh; r++) {
        float s0 = 0.0f, s1 = 0.0f;
        for (int d = 0; d < dim; d++) {
            s0 += qs[r][d] * buf0[d];
            s1 += qs[r][d] * buf1[d];
        }
        out0[r] = s0 * attn_scale;
        out1[r] = s1 * attn_scale;
    }
    (void)sc0; (void)sc1;
#endif
}

void xellm_tq4_dot_k_1q(const float *q0, const float *q1, const float *q2, const float *q3, int nh,
                      const void *k_tq4, int dim, float attn_scale, float out[4]) {
    const uint8_t *p = (const uint8_t *)k_tq4;
    uint16_t s_f16;
    memcpy(&s_f16, p + (dim >> 1), sizeof(s_f16));
    float sc = lf_f16_to_f32(s_f16) * attn_scale;

#if defined(__AVX2__) && defined(__F16C__)
    const __m128i lut_lo = _mm_loadu_si128((const __m128i *)g_tq4_lut_lo);
    const __m128i lut_hi = _mm_loadu_si128((const __m128i *)g_tq4_lut_hi);
    const __m128i mask0f = _mm_set1_epi8(0x0F);

    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();

    for (int b = 0; b < dim; b += 32) {
        __m128i pk = _mm_loadu_si128((const __m128i *)(p + (b >> 1)));
        __m128i l = _mm_and_si128(pk, mask0f), h = _mm_and_si128(_mm_srli_epi16(pk, 4), mask0f);
        __m128i lo_b0 = _mm_shuffle_epi8(lut_lo, l), lo_b1 = _mm_shuffle_epi8(lut_hi, l);
        __m128i hi_b0 = _mm_shuffle_epi8(lut_lo, h), hi_b1 = _mm_shuffle_epi8(lut_hi, h);

        __m256 kv[4] = {
            _mm256_cvtph_ps(_mm_unpacklo_epi8(lo_b0, lo_b1)),
            _mm256_cvtph_ps(_mm_unpackhi_epi8(lo_b0, lo_b1)),
            _mm256_cvtph_ps(_mm_unpacklo_epi8(hi_b0, hi_b1)),
            _mm256_cvtph_ps(_mm_unpackhi_epi8(hi_b0, hi_b1))
        };
        for (int s = 0; s < 4; s++) {
            int off = b + s * 8;
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(q0 + off), kv[s], a0);
            if (nh > 1) a1 = _mm256_fmadd_ps(_mm256_loadu_ps(q1 + off), kv[s], a1);
            if (nh > 2) a2 = _mm256_fmadd_ps(_mm256_loadu_ps(q2 + off), kv[s], a2);
            if (nh > 3) a3 = _mm256_fmadd_ps(_mm256_loadu_ps(q3 + off), kv[s], a3);
        }
    }
    __m128 vs = _mm_mul_ps(tq4_hsum4_256(a0, a1, a2, a3), _mm_set1_ps(sc));
    _mm_storeu_ps(out, vs);
#else
    float buf[512];
    xellm_tq4_unpack_had(k_tq4, buf, dim);
    const float *qs[4] = { q0, q1, q2, q3 };
    for (int r = 0; r < nh; r++) {
        float s = 0.0f;
        for (int d = 0; d < dim; d++) s += qs[r][d] * buf[d];
        out[r] = s * attn_scale;
    }
    (void)sc;
#endif
}

void xellm_tq4_accum_v(const void *v_tq4, float weight, float *acc, int dim) {
    const uint8_t *p = (const uint8_t *)v_tq4;
    uint16_t s_f16;
    memcpy(&s_f16, p + (dim >> 1), sizeof(s_f16));
    float w = weight * lf_f16_to_f32(s_f16);
    if (w == 0.0f) return;

#if defined(__AVX2__) && defined(__F16C__)
    const __m128i lut_lo = _mm_loadu_si128((const __m128i *)g_tq4_lut_lo);
    const __m128i lut_hi = _mm_loadu_si128((const __m128i *)g_tq4_lut_hi);
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m256 vw = _mm256_set1_ps(w);

    for (int b = 0; b < dim; b += 32) {
        __m128i pk = _mm_loadu_si128((const __m128i *)(p + (b >> 1)));
        __m128i l = _mm_and_si128(pk, mask0f), h = _mm_and_si128(_mm_srli_epi16(pk, 4), mask0f);
        __m128i lo_b0 = _mm_shuffle_epi8(lut_lo, l), lo_b1 = _mm_shuffle_epi8(lut_hi, l);
        __m128i hi_b0 = _mm_shuffle_epi8(lut_lo, h), hi_b1 = _mm_shuffle_epi8(lut_hi, h);

        __m256 v0 = _mm256_cvtph_ps(_mm_unpacklo_epi8(lo_b0, lo_b1));
        __m256 v1 = _mm256_cvtph_ps(_mm_unpackhi_epi8(lo_b0, lo_b1));
        __m256 v2 = _mm256_cvtph_ps(_mm_unpacklo_epi8(hi_b0, hi_b1));
        __m256 v3 = _mm256_cvtph_ps(_mm_unpackhi_epi8(hi_b0, hi_b1));

        _mm256_storeu_ps(acc + b,      _mm256_fmadd_ps(vw, v0, _mm256_loadu_ps(acc + b)));
        _mm256_storeu_ps(acc + b + 8,  _mm256_fmadd_ps(vw, v1, _mm256_loadu_ps(acc + b + 8)));
        _mm256_storeu_ps(acc + b + 16, _mm256_fmadd_ps(vw, v2, _mm256_loadu_ps(acc + b + 16)));
        _mm256_storeu_ps(acc + b + 24, _mm256_fmadd_ps(vw, v3, _mm256_loadu_ps(acc + b + 24)));
    }
#else
    float buf[512];
    xellm_tq4_unpack_had(v_tq4, buf, dim);
    for (int d = 0; d < dim; d++) acc[d] += weight * buf[d];
#endif
}

void xellm_tq4_accum_v_gqa(const void *v_tq4, const float *weights, float *const *accs, int nh, int dim) {
    if (nh <= 0) return;
    if (nh == 1) {
        xellm_tq4_accum_v(v_tq4, weights[0], accs[0], dim);
        return;
    }
    const uint8_t *p = (const uint8_t *)v_tq4;
    uint16_t s_f16;
    memcpy(&s_f16, p + (dim >> 1), sizeof(s_f16));
    float sv = lf_f16_to_f32(s_f16);
    if (sv == 0.0f) return;

    float w[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    int any_nz = 0;
    for (int r = 0; r < nh; r++) {
        w[r] = weights[r] * sv;
        if (w[r] != 0.0f) any_nz = 1;
    }
    if (!any_nz) return;

#if defined(__AVX2__) && defined(__F16C__)
    const __m128i lut_lo = _mm_loadu_si128((const __m128i *)g_tq4_lut_lo);
    const __m128i lut_hi = _mm_loadu_si128((const __m128i *)g_tq4_lut_hi);
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m256 vw0 = _mm256_set1_ps(w[0]);
    const __m256 vw1 = _mm256_set1_ps(w[1]);
    const __m256 vw2 = _mm256_set1_ps(w[2]);
    const __m256 vw3 = _mm256_set1_ps(w[3]);

    for (int b = 0; b < dim; b += 32) {
        __m128i pk = _mm_loadu_si128((const __m128i *)(p + (b >> 1)));
        __m128i l = _mm_and_si128(pk, mask0f), h = _mm_and_si128(_mm_srli_epi16(pk, 4), mask0f);
        __m128i lo_b0 = _mm_shuffle_epi8(lut_lo, l), lo_b1 = _mm_shuffle_epi8(lut_hi, l);
        __m128i hi_b0 = _mm_shuffle_epi8(lut_lo, h), hi_b1 = _mm_shuffle_epi8(lut_hi, h);

        __m256 v0 = _mm256_cvtph_ps(_mm_unpacklo_epi8(lo_b0, lo_b1));
        __m256 v1 = _mm256_cvtph_ps(_mm_unpackhi_epi8(lo_b0, lo_b1));
        __m256 v2 = _mm256_cvtph_ps(_mm_unpacklo_epi8(hi_b0, hi_b1));
        __m256 v3 = _mm256_cvtph_ps(_mm_unpackhi_epi8(hi_b0, hi_b1));

        float *a0 = accs[0] + b;
        _mm256_storeu_ps(a0,      _mm256_fmadd_ps(vw0, v0, _mm256_loadu_ps(a0)));
        _mm256_storeu_ps(a0 + 8,  _mm256_fmadd_ps(vw0, v1, _mm256_loadu_ps(a0 + 8)));
        _mm256_storeu_ps(a0 + 16, _mm256_fmadd_ps(vw0, v2, _mm256_loadu_ps(a0 + 16)));
        _mm256_storeu_ps(a0 + 24, _mm256_fmadd_ps(vw0, v3, _mm256_loadu_ps(a0 + 24)));

        float *a1 = accs[1] + b;
        _mm256_storeu_ps(a1,      _mm256_fmadd_ps(vw1, v0, _mm256_loadu_ps(a1)));
        _mm256_storeu_ps(a1 + 8,  _mm256_fmadd_ps(vw1, v1, _mm256_loadu_ps(a1 + 8)));
        _mm256_storeu_ps(a1 + 16, _mm256_fmadd_ps(vw1, v2, _mm256_loadu_ps(a1 + 16)));
        _mm256_storeu_ps(a1 + 24, _mm256_fmadd_ps(vw1, v3, _mm256_loadu_ps(a1 + 24)));

        if (nh > 2) {
            float *a2 = accs[2] + b;
            _mm256_storeu_ps(a2,      _mm256_fmadd_ps(vw2, v0, _mm256_loadu_ps(a2)));
            _mm256_storeu_ps(a2 + 8,  _mm256_fmadd_ps(vw2, v1, _mm256_loadu_ps(a2 + 8)));
            _mm256_storeu_ps(a2 + 16, _mm256_fmadd_ps(vw2, v2, _mm256_loadu_ps(a2 + 16)));
            _mm256_storeu_ps(a2 + 24, _mm256_fmadd_ps(vw2, v3, _mm256_loadu_ps(a2 + 24)));
        }
        if (nh > 3) {
            float *a3 = accs[3] + b;
            _mm256_storeu_ps(a3,      _mm256_fmadd_ps(vw3, v0, _mm256_loadu_ps(a3)));
            _mm256_storeu_ps(a3 + 8,  _mm256_fmadd_ps(vw3, v1, _mm256_loadu_ps(a3 + 8)));
            _mm256_storeu_ps(a3 + 16, _mm256_fmadd_ps(vw3, v2, _mm256_loadu_ps(a3 + 16)));
            _mm256_storeu_ps(a3 + 24, _mm256_fmadd_ps(vw3, v3, _mm256_loadu_ps(a3 + 24)));
        }
    }
#else
    float buf[512];
    xellm_tq4_unpack_had(v_tq4, buf, dim);
    for (int r = 0; r < nh; r++) {
        float wr = weights[r];
        if (wr == 0.0f) continue;
        float *ar = accs[r];
        for (int d = 0; d < dim; d++) ar[d] += wr * buf[d];
    }
#endif
}
