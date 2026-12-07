#include "quant.h"
#include "gguf.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

/* ---------- f16 ---------- */
float lf_f16_to_f32(uint16_t h) {
#if defined(__F16C__)
    return _cvtsh_ss(h);
#else
    uint32_t s = (uint32_t)(h & 0x8000) << 16, e = (h >> 10) & 0x1f, m = (h & 0x3ff), u;
    if (e == 0) {
        if (!m) u = s;
        else { int sh = 0; while (!(m & 0x400)) { m <<= 1; sh++; } m &= 0x3ff; u = s | ((uint32_t)(113 - sh) << 23) | (m << 13); }
    } else if (e == 31) u = s | 0x7f800000u | (m << 13);
    else u = s | ((e + 112) << 23) | (m << 13);
    float f; memcpy(&f, &u, 4); return f;
#endif
}
uint16_t lf_f32_to_f16(float f) {
#if defined(__F16C__)
    return _cvtss_sh(f, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
#else
    uint32_t x; memcpy(&x, &f, 4);
    uint32_t s = (x >> 16) & 0x8000, a = x & 0x7fffffffu;
    if (a >= 0x7f800000u) return (uint16_t)(s | 0x7c00 | (a > 0x7f800000u ? 0x200 : 0));
    if (a >= 0x477ff000u) return (uint16_t)(s | 0x7c00);
    if (a < 0x33000001u) return (uint16_t)s;
    int e = (int)(a >> 23) - 127 + 15; uint32_t m = a & 0x7fffffu;
    if (e <= 0) {
        m |= 0x800000u;
        int sh = 14 - e;
        uint32_t r = m >> sh, rem = m & ((1u << sh) - 1), half = 1u << (sh - 1);
        if (rem > half || (rem == half && (r & 1))) r++;
        return (uint16_t)(s | r);
    }
    uint32_t r = ((uint32_t)e << 10) | (m >> 13), rem = m & 0x1fff;
    if (rem > 0x1000 || (rem == 0x1000 && (r & 1))) r++;
    return (uint16_t)(s | r);
#endif
}

/* ---------- activation quantization ---------- */
void quantize_q8(const float *x, block_q8 *y, int n) {
    for (int b = 0; b < n / QK; b++) {
        const float *p = x + b * QK;
#if defined(__AVX2__)
        const __m256 mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
        __m256 v0 = _mm256_loadu_ps(p), v1 = _mm256_loadu_ps(p + 8);
        __m256 v2 = _mm256_loadu_ps(p + 16), v3 = _mm256_loadu_ps(p + 24);
        __m256 m01 = _mm256_max_ps(_mm256_and_ps(v0, mask), _mm256_and_ps(v1, mask));
        __m256 m23 = _mm256_max_ps(_mm256_and_ps(v2, mask), _mm256_and_ps(v3, mask));
        __m256 m = _mm256_max_ps(m01, m23);
        __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
        m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
        m128 = _mm_max_ss(m128, _mm_shuffle_ps(m128, m128, 1));
        float amax = _mm_cvtss_f32(m128);
        float d = amax / 127.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
        y[b].d = d;
        __m256 vid = _mm256_set1_ps(id);
        __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(v0, vid));
        __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(v1, vid));
        __m256i i2 = _mm256_cvtps_epi32(_mm256_mul_ps(v2, vid));
        __m256i i3 = _mm256_cvtps_epi32(_mm256_mul_ps(v3, vid));
        __m256i s0 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8);
        __m256i s1 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i2, i3), 0xD8);
        __m256i q = _mm256_permute4x64_epi64(_mm256_packs_epi16(s0, s1), 0xD8);
        _mm256_storeu_si256((__m256i *)y[b].qs, q);
        __m256i sum16 = _mm256_add_epi16(s0, s1);
        __m256i sum32 = _mm256_madd_epi16(sum16, _mm256_set1_epi16(1));
        __m128i t = _mm_add_epi32(_mm256_castsi256_si128(sum32), _mm256_extracti128_si256(sum32, 1));
        t = _mm_add_epi32(t, _mm_shuffle_epi32(t, 0x4E));
        t = _mm_add_epi32(t, _mm_shuffle_epi32(t, 0xB1));
        y[b].sigma = (int16_t)_mm_cvtsi128_si32(t);
#else
        float amax = 0;
        for (int j = 0; j < QK; j++) { float a = fabsf(p[j]); if (a > amax) amax = a; }
        float d = amax / 127.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
        y[b].d = d;
        int sig = 0;
        for (int j = 0; j < QK; j++) { int8_t v = (int8_t)lrintf(p[j] * id); y[b].qs[j] = v; sig += v; }
        y[b].sigma = (int16_t)sig;
#endif
    }
}

/* ---------- Q4_0 ---------- */
void quantize_row_q4_0(const float *x, block_q4_0 *y, int n) {
    for (int b = 0; b < n / QK; b++) {
        const float *p = x + b * QK;
        float amax = 0, mx = 0;
        for (int j = 0; j < QK; j++) if (fabsf(p[j]) > amax) { amax = fabsf(p[j]); mx = p[j]; }
        float d = mx / -8.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
        y[b].d = lf_f32_to_f16(d);
        for (int j = 0; j < 16; j++) {
            int a = (int)(p[j] * id + 8.5f), c = (int)(p[j + 16] * id + 8.5f);
            if (a > 15) a = 15;
            if (c > 15) c = 15;
            y[b].qs[j] = (uint8_t)(a | (c << 4));
        }
    }
}
void dequant_row_q4_0(const block_q4_0 *x, float *y, int n) {
    for (int b = 0; b < n / QK; b++) {
        float d = lf_f16_to_f32(x[b].d);
        for (int j = 0; j < 16; j++) {
            y[b * QK + j]      = (float)((x[b].qs[j] & 15) - 8) * d;
            y[b * QK + j + 16] = (float)((x[b].qs[j] >> 4) - 8) * d;
        }
    }
}

/* ---------- Q4_1 ---------- */
void quantize_row_q4_1(const float *x, block_q4_1 *y, int n) {
    for (int b = 0; b < n / QK; b++) {
        const float *p = x + b * QK;
        float vmin = p[0], vmax = p[0];
        for (int j = 1; j < QK; j++) {
            if (p[j] < vmin) vmin = p[j];
            if (p[j] > vmax) vmax = p[j];
        }
        float d = (vmax - vmin) / 15.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
        y[b].d = lf_f32_to_f16(d);
        y[b].m = lf_f32_to_f16(vmin);
        for (int j = 0; j < 16; j++) {
            int a = (int)lrintf((p[j] - vmin) * id);
            int c = (int)lrintf((p[j + 16] - vmin) * id);
            if (a < 0) a = 0; else if (a > 15) a = 15;
            if (c < 0) c = 0; else if (c > 15) c = 15;
            y[b].qs[j] = (uint8_t)(a | (c << 4));
        }
    }
}
void dequant_row_q4_1(const block_q4_1 *x, float *y, int n) {
    for (int b = 0; b < n / QK; b++) {
        float d = lf_f16_to_f32(x[b].d), m = lf_f16_to_f32(x[b].m);
        for (int j = 0; j < 16; j++) {
            y[b * QK + j]      = (float)(x[b].qs[j] & 15) * d + m;
            y[b * QK + j + 16] = (float)(x[b].qs[j] >> 4) * d + m;
        }
    }
}

/* ---------- Q4_K / Q5_K ---------- */
static inline void unpack_scale_min_k4(int j, const uint8_t scales[12], uint8_t *sc, uint8_t *m) {
    if (j < 4) {
        *sc = scales[j] & 63;
        *m  = scales[j + 4] & 63;
    } else {
        *sc = (uint8_t)((scales[j + 4] & 0xF) | ((scales[j - 4] >> 6) << 4));
        *m  = (uint8_t)((scales[j + 4] >>  4) | ((scales[j - 0] >> 6) << 4));
    }
}
void dequant_row_q4_K(const block_q4_K *x, float *y, int n) {
    for (int b = 0; b < n / 256; b++) {
        const uint8_t *ql = x[b].qs;
        float d = lf_f16_to_f32(x[b].d), dmin = lf_f16_to_f32(x[b].dmin);
        float *o = y + b * 256;
        for (int p = 0; p < 4; p++, ql += 32, o += 64) {
            uint8_t sc0, m0, sc1, m1;
            unpack_scale_min_k4(2 * p + 0, x[b].scales, &sc0, &m0);
            unpack_scale_min_k4(2 * p + 1, x[b].scales, &sc1, &m1);
            float d0 = d * (float)sc0, min0 = dmin * (float)m0;
            float d1 = d * (float)sc1, min1 = dmin * (float)m1;
            for (int l = 0; l < 32; l++) o[l]      = d0 * (float)(ql[l] & 0xF) - min0;
            for (int l = 0; l < 32; l++) o[l + 32] = d1 * (float)(ql[l] >>  4) - min1;
        }
    }
}
void dequant_row_q5_K(const block_q5_K *x, float *y, int n) {
    for (int b = 0; b < n / 256; b++) {
        const uint8_t *ql = x[b].qs, *qh = x[b].qh;
        float d = lf_f16_to_f32(x[b].d), dmin = lf_f16_to_f32(x[b].dmin);
        float *o = y + b * 256;
        uint8_t u1 = 1, u2 = 2;
        for (int p = 0; p < 4; p++, ql += 32, u1 <<= 2, u2 <<= 2) {
            uint8_t sc0, m0, sc1, m1;
            unpack_scale_min_k4(2 * p + 0, x[b].scales, &sc0, &m0);
            unpack_scale_min_k4(2 * p + 1, x[b].scales, &sc1, &m1);
            float d0 = d * (float)sc0, min0 = dmin * (float)m0;
            float d1 = d * (float)sc1, min1 = dmin * (float)m1;
            for (int l = 0; l < 32; l++)
                o[l] = d0 * (float)((ql[l] & 0xF) + ((qh[l] & u1) ? 16 : 0)) - min0;
            for (int l = 0; l < 32; l++)
                o[l + 32] = d1 * (float)((ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0)) - min1;
            o += 64;
        }
    }
}

/* ---------- Q6_K ---------- */
void dequant_row_q6_K(const block_q6_K *x, float *y, int n) {
    for (int b = 0; b < n / 256; b++) {
        const uint8_t *ql = x[b].ql, *qh = x[b].qh;
        const int8_t *sc = x[b].sc;
        float d = lf_f16_to_f32(x[b].d);
        float *o = y + b * 256;
        for (int h = 0; h < 2; h++) {
            for (int l = 0; l < 32; l++) {
                int is = l / 16;
                int q1 = ((ql[l] & 15)      | (((qh[l] >> 0) & 3) << 4)) - 32;
                int q2 = ((ql[l + 32] & 15) | (((qh[l] >> 2) & 3) << 4)) - 32;
                int q3 = ((ql[l] >> 4)      | (((qh[l] >> 4) & 3) << 4)) - 32;
                int q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                o[l]      = d * (float)sc[is + 0] * (float)q1;
                o[l + 32] = d * (float)sc[is + 2] * (float)q2;
                o[l + 64] = d * (float)sc[is + 4] * (float)q3;
                o[l + 96] = d * (float)sc[is + 6] * (float)q4;
            }
            o += 128; ql += 64; qh += 32; sc += 8;
        }
    }
}

/* ---------- IQ4_NL ---------- */
static const int8_t kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

void dequant_row_iq4_nl(const block_iq4_nl *x, float *y, int n) {
    for (int b = 0; b < n / QK; b++) {
        float d = lf_f16_to_f32(x[b].d);
        for (int j = 0; j < 16; j++) {
            y[b * QK + j]      = (float)kvalues_iq4nl[x[b].qs[j] & 15] * d;
            y[b * QK + j + 16] = (float)kvalues_iq4nl[x[b].qs[j] >> 4] * d;
        }
    }
}

/* ---------- IQ4_XS ---------- */
static inline int iq4_xs_scale(const block_iq4_xs *x, int ib) {
    return ((x->scales_l[ib >> 1] >> (4 * (ib & 1))) & 0xF) | (((x->scales_h >> (2 * ib)) & 3) << 4);
}

void dequant_row_iq4_xs(const block_iq4_xs *x, float *y, int n) {
    for (int b = 0; b < n / 256; b++) {
        float d = lf_f16_to_f32(x[b].d);
        for (int ib = 0; ib < 8; ib++) {
            float dl = d * (float)(iq4_xs_scale(&x[b], ib) - 32);
            const uint8_t *qs = x[b].qs + ib * 16;
            float *o = y + b * 256 + ib * 32;
            for (int j = 0; j < 16; j++) {
                o[j]      = (float)kvalues_iq4nl[qs[j] & 15] * dl;
                o[j + 16] = (float)kvalues_iq4nl[qs[j] >> 4] * dl;
            }
        }
    }
}

/* ---------- NVFP4 ---------- */
static const int8_t kvalues_fp4[16] = {
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12
};

static inline float ue4m3_fast(uint8_t x) {
    if (x == 0 || x == 0x7F) return 0.0f;
    int exp = (x >> 3) & 0xF;
    int man = x & 0x7;
    if (exp == 0) return (float)man * (1.0f / 1024.0f);
    uint32_t bits = ((uint32_t)(exp + 119) << 23) | ((uint32_t)man << 20);
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

float ue4m3_to_f32(uint8_t x) {
    return ue4m3_fast(x);
}

void dequant_row_nvfp4(const block_nvfp4 *x, float *y, int n) {
    for (int b = 0; b < n / QK_NVFP4; b++) {
        for (int s = 0; s < 4; s++) {
            float d = ue4m3_fast(x[b].d[s]);
            float *yb = y + (size_t)b * QK_NVFP4 + (size_t)s * QK_NVFP4_SUB;
            const uint8_t *qs = x[b].qs + s * (QK_NVFP4_SUB / 2);
            for (int j = 0; j < QK_NVFP4_SUB / 2; j++) {
                yb[j]                    = (float)kvalues_fp4[qs[j] & 15] * d;
                yb[j + QK_NVFP4_SUB / 2] = (float)kvalues_fp4[qs[j] >> 4] * d;
            }
        }
    }
}

/* PTQ1_0 bytes encode base-three digits rescaled onto [0,256). Multiplying
 * modulo 256 selects a digit; its third of that interval gives -1, 0, or 1.
 * The format's 128-value layout is 5x16, 5x8, then 4x2 values. */
static inline int ptq_trit(unsigned byte, unsigned power) {
    return (int)(((byte * power & 255u) * 3u) >> 8) - 1;
}

void dequant_row_ptq1_0(const block_ptq1_0 *x, float *y, int n) {
    for (int b = 0; b < n / QK_PTQ1_0; b++) {
        float d = lf_f16_to_f32(x[b].d);
        unsigned power = 1;
        for (int p = 0; p < 5; p++, power *= 3) {
            for (int j = 0; j < 16; j++) y[p * 16 + j] = d * ptq_trit(x[b].qs[j], power);
            for (int j = 0; j < 8; j++) y[80 + p * 8 + j] = d * ptq_trit(x[b].qs[16 + j], power);
            if (p < 4) for (int j = 0; j < 2; j++) y[120 + p * 2 + j] = d * ptq_trit(x[b].qh[j], power);
        }
        y += QK_PTQ1_0;
    }
}

float dot_ptq1_0_f32_ref(int nb, const block_ptq1_0 *w, const float *a) {
    float sum = 0;
    for (int b = 0; b < nb; b++, a += QK_PTQ1_0) {
        float v = 0;
        unsigned power = 1;
        for (int p = 0; p < 5; p++, power *= 3) {
            for (int j = 0; j < 16; j++) v += a[p * 16 + j] * ptq_trit(w[b].qs[j], power);
            for (int j = 0; j < 8; j++) v += a[80 + p * 8 + j] * ptq_trit(w[b].qs[16 + j], power);
            if (p < 4) for (int j = 0; j < 2; j++) v += a[120 + p * 2 + j] * ptq_trit(w[b].qh[j], power);
        }
        sum += lf_f16_to_f32(w[b].d) * v;
    }
    return sum;
}

float dot_ptq1_0_f32(int nb, const block_ptq1_0 *w, const float *a) {
#if defined(__AVX2__)
    __m256 total = _mm256_setzero_ps();
    float tail = 0.0f;
    const __m256i mask16 = _mm256_set1_epi16(255), one16 = _mm256_set1_epi16(1);
    const __m128i mask16_lo = _mm_set1_epi16(255), one16_lo = _mm_set1_epi16(1);
    for (int b = 0; b < nb; b++, a += QK_PTQ1_0) {
        __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps(), acc2 = _mm256_setzero_ps();
        __m256i v16 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)w[b].qs));
        __m128i v8  = _mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i *)(w[b].qs + 16)));
        unsigned h0 = w[b].qh[0], h1 = w[b].qh[1];
        float last = 0.0f, d = lf_f16_to_f32(w[b].d);
        for (int p = 0; p < 5; p++) {
            __m256i v16_3 = _mm256_add_epi16(v16, _mm256_slli_epi16(v16, 1));
            __m256i t16   = _mm256_sub_epi16(_mm256_srli_epi16(v16_3, 8), one16);
            v16 = _mm256_and_si256(v16_3, mask16);
            __m128i v8_3  = _mm_add_epi16(v8, _mm_slli_epi16(v8, 1));
            __m128i t8    = _mm_sub_epi16(_mm_srli_epi16(v8_3, 8), one16_lo);
            v8 = _mm_and_si128(v8_3, mask16_lo);

            __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(t16)));
            __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(t16, 1)));
            __m256 f2 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(t8));
            acc0 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(a + p * 16), acc0);
            acc1 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(a + p * 16 + 8), acc1);
            acc2 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(a + 80 + p * 8), acc2);
            if (p < 4) {
                unsigned s0 = h0 * 3u, s1 = h1 * 3u;
                last += a[120 + p * 2 + 0] * (float)((int)(s0 >> 8) - 1);
                last += a[120 + p * 2 + 1] * (float)((int)(s1 >> 8) - 1);
                h0 = s0 & 255u; h1 = s1 & 255u;
            }
        }
        __m256 blk = _mm256_add_ps(_mm256_add_ps(acc0, acc1), acc2);
        total = _mm256_fmadd_ps(blk, _mm256_set1_ps(d), total);
        tail += last * d;
    }
    float lanes[8]; _mm256_storeu_ps(lanes, total);
    for (int i = 0; i < 8; i++) tail += lanes[i];
    return tail;
#else
    return dot_ptq1_0_f32_ref(nb, w, a);
#endif
}

void quant_dequant_row(int type, const void *x, float *y, int n) {
    switch (type) {
    case GT_F32:    memcpy(y, x, (size_t)n * sizeof(float)); break;
    case GT_F16:    for (int i = 0; i < n; i++) y[i] = lf_f16_to_f32(((const uint16_t *)x)[i]); break;
    case GT_BF16:   for (int i = 0; i < n; i++) { uint32_t u = (uint32_t)((const uint16_t *)x)[i] << 16; float v; memcpy(&v, &u, 4); y[i] = v; } break;
    case GT_Q4_0:   dequant_row_q4_0((const block_q4_0 *)x, y, n); break;
    case GT_Q4_1:   dequant_row_q4_1((const block_q4_1 *)x, y, n); break;
    case GT_Q8_0:   dequant_row_q8_0((const block_q8_0 *)x, y, n); break;
    case GT_Q4_K:   dequant_row_q4_K((const block_q4_K *)x, y, n); break;
    case GT_Q5_K:   dequant_row_q5_K((const block_q5_K *)x, y, n); break;
    case GT_Q6_K:   dequant_row_q6_K((const block_q6_K *)x, y, n); break;
    case GT_IQ4_NL: dequant_row_iq4_nl((const block_iq4_nl *)x, y, n); break;
    case GT_IQ4_XS: dequant_row_iq4_xs((const block_iq4_xs *)x, y, n); break;
    case GT_NVFP4:  dequant_row_nvfp4((const block_nvfp4 *)x, y, n); break;
    case GT_PTQ1_0: dequant_row_ptq1_0((const block_ptq1_0 *)x, y, n); break;
    default:        memset(y, 0, (size_t)n * sizeof(float)); break;
    }
}

/* ---------- Q4_0 x Q8 dot kernels ----------
 * All three kernels produce bit-identical results: the per-block integer sums are exact
 * and the float accumulation uses the same 8-lane layout, fma, and reduction order. */
static inline float lane_hsum(const float a[8]) {
    float t[4] = { a[0] + a[4], a[1] + a[5], a[2] + a[6], a[3] + a[7] };
    float u0 = t[0] + t[2], u1 = t[1] + t[3];
    return u0 + u1;
}

float dot_q4_0_ref(int nb, const block_q4_0 *w, const block_q8 *a) {
    float acc[8] = { 0 };
    for (int b = 0; b < nb; b++) {
        int8_t q[QK];
        for (int j = 0; j < 16; j++) { q[j] = (int8_t)((w[b].qs[j] & 15) - 8); q[j + 16] = (int8_t)((w[b].qs[j] >> 4) - 8); }
        float d = lf_f16_to_f32(w[b].d) * a[b].d;
        for (int l = 0; l < 8; l++) {
            int s = 0;
            for (int k = 0; k < 4; k++) s += (int)q[4 * l + k] * (int)a[b].qs[4 * l + k];
            acc[l] = fmaf((float)s, d, acc[l]);
        }
    }
    return lane_hsum(acc);
}

#if defined(__AVX2__)
static inline float hsum256(__m256 v) {
    __m128 t = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    __m128 u = _mm_add_ps(t, _mm_movehl_ps(t, t));
    __m128 w = _mm_add_ss(u, _mm_shuffle_ps(u, u, 1));
    return _mm_cvtss_f32(w);
}
static inline __m256i load_w(const block_q4_0 *w, __m256i *ax_out, const block_q8 *a, __m256i *sy_out) {
    __m128i raw = _mm_loadu_si128((const __m128i *)w->qs);
    __m128i m = _mm_set1_epi8(15);
    __m128i lo = _mm_and_si128(raw, m), hi = _mm_and_si128(_mm_srli_epi16(raw, 4), m);
    __m256i qx = _mm256_sub_epi8(_mm256_set_m128i(hi, lo), _mm256_set1_epi8(8));
    __m256i qy = _mm256_loadu_si256((const __m256i *)a->qs);
    *ax_out = _mm256_sign_epi8(qx, qx);
    *sy_out = _mm256_sign_epi8(qy, qx);
    return qx;
}
float dot_q4_0_avx2(int nb, const block_q4_0 *w, const block_q8 *a) {
    __m256 acc = _mm256_setzero_ps();
    const __m256i ones = _mm256_set1_epi16(1);
    for (int b = 0; b < nb; b++) {
        __m256i ax, sy; load_w(&w[b], &ax, &a[b], &sy);
        __m256i p = _mm256_madd_epi16(_mm256_maddubs_epi16(ax, sy), ones);
        __m256 d = _mm256_set1_ps(lf_f16_to_f32(w[b].d) * a[b].d);
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), d, acc);
    }
    return hsum256(acc);
}
int quant_have_avx2(void) { return 1; }
#else
float dot_q4_0_avx2(int nb, const block_q4_0 *w, const block_q8 *a) { return dot_q4_0_ref(nb, w, a); }
int quant_have_avx2(void) { return 0; }
#endif

#if defined(__AVX2__) && (defined(__AVXVNNI__) || (defined(__AVX512VNNI__) && defined(__AVX512VL__)))
float dot_q4_0_vnni(int nb, const block_q4_0 *w, const block_q8 *a) {
    __m256 acc = _mm256_setzero_ps();
    for (int b = 0; b < nb; b++) {
        __m256i ax, sy; load_w(&w[b], &ax, &a[b], &sy);
#if defined(__AVXVNNI__)
        __m256i p = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), ax, sy);
#else
        __m256i p = _mm256_dpbusd_epi32(_mm256_setzero_si256(), ax, sy);
#endif
        __m256 d = _mm256_set1_ps(lf_f16_to_f32(w[b].d) * a[b].d);
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), d, acc);
    }
    return hsum256(acc);
}
int quant_have_vnni(void) { return 1; }
#else
float dot_q4_0_vnni(int nb, const block_q4_0 *w, const block_q8 *a) { return dot_q4_0_avx2(nb, w, a); }
int quant_have_vnni(void) { return 0; }
#endif

/* ---- 4-row kernels ---- */
void dot4_q4_0_ref(int nb, const block_q4_0 *w, int stride, const block_q8 *a, float out[4]) {
    for (int r = 0; r < 4; r++) out[r] = dot_q4_0_ref(nb, w + (size_t)r * stride, a);
}
#if defined(__AVX2__)
#define Q4_PF_BLOCKS 16
#define X4_ROW(R, DP) do { \
        const block_q4_0 *wr = w + (size_t)(R) * stride + b; \
        _mm_prefetch((const char *)(wr + Q4_PF_BLOCKS), _MM_HINT_T0); \
        __m256i ax, sy; load_w(wr, &ax, &a[b], &sy); \
        __m256i p = DP; \
        acc##R = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_set1_ps(lf_f16_to_f32(wr->d) * a[b].d), acc##R); \
    } while (0)
#define MADD_DP _mm256_madd_epi16(_mm256_maddubs_epi16(ax, sy), ones)
void dot4_q4_0_avx2(int nb, const block_q4_0 *w, int stride, const block_q8 *a, float out[4]) {
    __m256 acc0 = _mm256_setzero_ps(), acc1 = acc0, acc2 = acc0, acc3 = acc0;
    const __m256i ones = _mm256_set1_epi16(1);
    for (int b = 0; b < nb; b++) { X4_ROW(0, MADD_DP); X4_ROW(1, MADD_DP); X4_ROW(2, MADD_DP); X4_ROW(3, MADD_DP); }
    out[0] = hsum256(acc0); out[1] = hsum256(acc1); out[2] = hsum256(acc2); out[3] = hsum256(acc3);
}
#else
void dot4_q4_0_avx2(int nb, const block_q4_0 *w, int stride, const block_q8 *a, float out[4]) { dot4_q4_0_ref(nb, w, stride, a, out); }
#endif
#if defined(__AVX2__) && (defined(__AVXVNNI__) || (defined(__AVX512VNNI__) && defined(__AVX512VL__)))
#if defined(__AVXVNNI__)
#define VNNI_DP _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), ax, sy)
#else
#define VNNI_DP _mm256_dpbusd_epi32(_mm256_setzero_si256(), ax, sy)
#endif
void dot4_q4_0_vnni(int nb, const block_q4_0 *w, int stride, const block_q8 *a, float out[4]) {
    __m256 acc0 = _mm256_setzero_ps(), acc1 = acc0, acc2 = acc0, acc3 = acc0;
    for (int b = 0; b < nb; b++) { X4_ROW(0, VNNI_DP); X4_ROW(1, VNNI_DP); X4_ROW(2, VNNI_DP); X4_ROW(3, VNNI_DP); }
    out[0] = hsum256(acc0); out[1] = hsum256(acc1); out[2] = hsum256(acc2); out[3] = hsum256(acc3);
}
#else
void dot4_q4_0_vnni(int nb, const block_q4_0 *w, int stride, const block_q8 *a, float out[4]) { dot4_q4_0_avx2(nb, w, stride, a, out); }
#endif

dot4_q4_fn quant_pick_q4_kernel4(void) {
    const char *nm; dot_q4_fn f = quant_pick_q4_kernel(&nm);
    return f == dot_q4_0_ref ? dot4_q4_0_ref : f == dot_q4_0_avx2 ? dot4_q4_0_avx2 : dot4_q4_0_vnni;
}

/* ---- 2-row x 4-token prefill kernels ---- */
void dot2x4_q4_0_ref(int nb, const block_q4_0 *w, int wstride, const block_q8 *a, int astride, float out[4][2]) {
    for (int t = 0; t < 4; t++)
        for (int r = 0; r < 2; r++)
            out[t][r] = dot_q4_0_ref(nb, w + (size_t)r * wstride, a + (size_t)t * astride);
}
#if defined(__AVX2__)
static inline void unpack_q4(const block_q4_0 *w, __m256i *qx_out, __m256i *ax_out) {
    __m128i raw = _mm_loadu_si128((const __m128i *)w->qs);
    __m128i m = _mm_set1_epi8(15);
    __m128i lo = _mm_and_si128(raw, m), hi = _mm_and_si128(_mm_srli_epi16(raw, 4), m);
    __m256i qx = _mm256_sub_epi8(_mm256_set_m128i(hi, lo), _mm256_set1_epi8(8));
    *qx_out = qx;
    *ax_out = _mm256_sign_epi8(qx, qx);
}
#define X2X4_TOK(R, T, DP) do { \
        __m256i sy = _mm256_sign_epi8(qy##T, qx); \
        __m256i p = DP; \
        acc##T##R = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_set1_ps(dw * da##T), acc##T##R); \
    } while (0)
#define X2X4_ROW(R, DP) do { \
        const block_q4_0 *wr = w + (size_t)(R) * wstride + b; \
        _mm_prefetch((const char *)(wr + Q4_PF_BLOCKS), _MM_HINT_T0); \
        __m256i qx, ax; unpack_q4(wr, &qx, &ax); \
        float dw = lf_f16_to_f32(wr->d); \
        X2X4_TOK(R, 0, DP); X2X4_TOK(R, 1, DP); X2X4_TOK(R, 2, DP); X2X4_TOK(R, 3, DP); \
    } while (0)
void dot2x4_q4_0_avx2(int nb, const block_q4_0 *w, int wstride, const block_q8 *a, int astride, float out[4][2]) {
    __m256 acc00 = _mm256_setzero_ps(), acc01 = acc00, acc10 = acc00, acc11 = acc00;
    __m256 acc20 = acc00, acc21 = acc00, acc30 = acc00, acc31 = acc00;
    const __m256i ones = _mm256_set1_epi16(1);
    const block_q8 *a0 = a, *a1 = a + astride, *a2 = a + 2 * (size_t)astride, *a3 = a + 3 * (size_t)astride;
    for (int b = 0; b < nb; b++) {
        __m256i qy0 = _mm256_loadu_si256((const __m256i *)a0[b].qs);
        __m256i qy1 = _mm256_loadu_si256((const __m256i *)a1[b].qs);
        __m256i qy2 = _mm256_loadu_si256((const __m256i *)a2[b].qs);
        __m256i qy3 = _mm256_loadu_si256((const __m256i *)a3[b].qs);
        float da0 = a0[b].d, da1 = a1[b].d, da2 = a2[b].d, da3 = a3[b].d;
        X2X4_ROW(0, MADD_DP);
        X2X4_ROW(1, MADD_DP);
    }
    out[0][0] = hsum256(acc00); out[0][1] = hsum256(acc01);
    out[1][0] = hsum256(acc10); out[1][1] = hsum256(acc11);
    out[2][0] = hsum256(acc20); out[2][1] = hsum256(acc21);
    out[3][0] = hsum256(acc30); out[3][1] = hsum256(acc31);
}
#else
void dot2x4_q4_0_avx2(int nb, const block_q4_0 *w, int wstride, const block_q8 *a, int astride, float out[4][2]) {
    dot2x4_q4_0_ref(nb, w, wstride, a, astride, out);
}
#endif
#if defined(__AVX2__) && (defined(__AVXVNNI__) || (defined(__AVX512VNNI__) && defined(__AVX512VL__)))
void dot2x4_q4_0_vnni(int nb, const block_q4_0 *w, int wstride, const block_q8 *a, int astride, float out[4][2]) {
    __m256 acc00 = _mm256_setzero_ps(), acc01 = acc00, acc10 = acc00, acc11 = acc00;
    __m256 acc20 = acc00, acc21 = acc00, acc30 = acc00, acc31 = acc00;
    const block_q8 *a0 = a, *a1 = a + astride, *a2 = a + 2 * (size_t)astride, *a3 = a + 3 * (size_t)astride;
    for (int b = 0; b < nb; b++) {
        __m256i qy0 = _mm256_loadu_si256((const __m256i *)a0[b].qs);
        __m256i qy1 = _mm256_loadu_si256((const __m256i *)a1[b].qs);
        __m256i qy2 = _mm256_loadu_si256((const __m256i *)a2[b].qs);
        __m256i qy3 = _mm256_loadu_si256((const __m256i *)a3[b].qs);
        float da0 = a0[b].d, da1 = a1[b].d, da2 = a2[b].d, da3 = a3[b].d;
        X2X4_ROW(0, VNNI_DP);
        X2X4_ROW(1, VNNI_DP);
    }
    out[0][0] = hsum256(acc00); out[0][1] = hsum256(acc01);
    out[1][0] = hsum256(acc10); out[1][1] = hsum256(acc11);
    out[2][0] = hsum256(acc20); out[2][1] = hsum256(acc21);
    out[3][0] = hsum256(acc30); out[3][1] = hsum256(acc31);
}
#else
void dot2x4_q4_0_vnni(int nb, const block_q4_0 *w, int wstride, const block_q8 *a, int astride, float out[4][2]) {
    dot2x4_q4_0_avx2(nb, w, wstride, a, astride, out);
}
#endif

dot2x4_q4_fn quant_pick_q4_kernel2x4(void) {
    const char *nm; dot_q4_fn f = quant_pick_q4_kernel(&nm);
    return f == dot_q4_0_ref ? dot2x4_q4_0_ref : f == dot_q4_0_avx2 ? dot2x4_q4_0_avx2 : dot2x4_q4_0_vnni;
}

/* ---- 2-row x N-token (1..6) single-pass kernels ---- */
void dot2xN_q4_0_ref(int nb, const block_q4_0 *w, int wstride, const block_q8 *a, int astride, int ntok, float out[][2]) {
    for (int t = 0; t < ntok; t++)
        for (int r = 0; r < 2; r++)
            out[t][r] = dot_q4_0_ref(nb, w + (size_t)r * wstride, a + (size_t)t * astride);
}
void dot2xN_q4_0_avx2(int nb, const block_q4_0 *w, int wstride, const block_q8 *a, int astride, int ntok, float out[][2]) {
    int t = 0;
    for (; t + 4 <= ntok; t += 4)
        dot2x4_q4_0_avx2(nb, w, wstride, a + (size_t)t * astride, astride, out + t);
    for (; t < ntok; t++) {
        out[t][0] = dot_q4_0_avx2(nb, w,           a + (size_t)t * astride);
        out[t][1] = dot_q4_0_avx2(nb, w + wstride, a + (size_t)t * astride);
    }
}
#if defined(__AVX2__) && (defined(__AVXVNNI__) || (defined(__AVX512VNNI__) && defined(__AVX512VL__)))
#define DOT2XN_TOK(R, T) do { \
        __m256i qy = _mm256_loadu_si256((const __m256i *)a##T[b].qs); \
        __m256i sy = _mm256_sign_epi8(qy, qx); \
        __m256i p = VNNI_DP; \
        acc##T##R = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_set1_ps(dw * a##T[b].d), acc##T##R); \
    } while (0)
#define DOT2XN_ROW(R, N) do { \
        const block_q4_0 *wr = w + (size_t)(R) * wstride + b; \
        _mm_prefetch((const char *)(wr + Q4_PF_BLOCKS), _MM_HINT_T0); \
        __m256i qx, ax; unpack_q4(wr, &qx, &ax); \
        float dw = lf_f16_to_f32(wr->d); \
        DOT2XN_TOK(R, 0); \
        if ((N) > 1) DOT2XN_TOK(R, 1); \
        if ((N) > 2) DOT2XN_TOK(R, 2); \
        if ((N) > 3) DOT2XN_TOK(R, 3); \
        if ((N) > 4) DOT2XN_TOK(R, 4); \
        if ((N) > 5) DOT2XN_TOK(R, 5); \
    } while (0)
#define DOT2XN_FN(N) \
static __attribute__((noinline)) void dot2x##N##_q4_0_vnni(int nb, const block_q4_0 *w, int wstride, const block_q8 *a, int astride, float out[][2]) { \
    __m256 acc00 = _mm256_setzero_ps(), acc10 = acc00, acc20 = acc00, acc30 = acc00, acc40 = acc00, acc50 = acc00; \
    __m256 acc01 = acc00, acc11 = acc00, acc21 = acc00, acc31 = acc00, acc41 = acc00, acc51 = acc00; \
    const block_q8 *a0 = a; \
    const block_q8 *a1 = (N) > 1 ? a + 1 * (size_t)astride : a; \
    const block_q8 *a2 = (N) > 2 ? a + 2 * (size_t)astride : a; \
    const block_q8 *a3 = (N) > 3 ? a + 3 * (size_t)astride : a; \
    const block_q8 *a4 = (N) > 4 ? a + 4 * (size_t)astride : a; \
    const block_q8 *a5 = (N) > 5 ? a + 5 * (size_t)astride : a; \
    for (int b = 0; b < nb; b++) { \
        DOT2XN_ROW(0, N); \
        DOT2XN_ROW(1, N); \
    } \
    out[0][0] = hsum256(acc00); out[0][1] = hsum256(acc01); \
    if ((N) > 1) { out[1][0] = hsum256(acc10); out[1][1] = hsum256(acc11); } \
    if ((N) > 2) { out[2][0] = hsum256(acc20); out[2][1] = hsum256(acc21); } \
    if ((N) > 3) { out[3][0] = hsum256(acc30); out[3][1] = hsum256(acc31); } \
    if ((N) > 4) { out[4][0] = hsum256(acc40); out[4][1] = hsum256(acc41); } \
    if ((N) > 5) { out[5][0] = hsum256(acc50); out[5][1] = hsum256(acc51); } \
}
DOT2XN_FN(2)
DOT2XN_FN(3)
DOT2XN_FN(5)
DOT2XN_FN(6)
void dot2xN_q4_0_vnni(int nb, const block_q4_0 *w, int wstride, const block_q8 *a, int astride, int ntok, float out[][2]) {
    switch (ntok) {
    case 2: dot2x2_q4_0_vnni(nb, w, wstride, a, astride, out); return;
    case 3: dot2x3_q4_0_vnni(nb, w, wstride, a, astride, out); return;
    case 4: dot2x4_q4_0_vnni(nb, w, wstride, a, astride, out); return;
    case 5: dot2x5_q4_0_vnni(nb, w, wstride, a, astride, out); return;
    case 6: dot2x6_q4_0_vnni(nb, w, wstride, a, astride, out); return;
    default:
        for (int t = 0; t < ntok; t++) {
            out[t][0] = dot_q4_0_vnni(nb, w,           a + (size_t)t * astride);
            out[t][1] = dot_q4_0_vnni(nb, w + wstride, a + (size_t)t * astride);
        }
        return;
    }
}
#else
void dot2xN_q4_0_vnni(int nb, const block_q4_0 *w, int wstride, const block_q8 *a, int astride, int ntok, float out[][2]) {
    dot2xN_q4_0_avx2(nb, w, wstride, a, astride, ntok, out);
}
#endif

dot2xN_q4_fn quant_pick_q4_kernel2xN(void) {
    const char *nm; dot_q4_fn f = quant_pick_q4_kernel(&nm);
    return f == dot_q4_0_ref ? dot2xN_q4_0_ref : f == dot_q4_0_avx2 ? dot2xN_q4_0_avx2 : dot2xN_q4_0_vnni;
}

/* ---- 8-row repacked Q4_0 kernels (unsigned nibbles + Q8 sigma correction) ---- */
void repack_q4_0(const block_q4_0 *w, int nb, int out, uint8_t *qs_dst, uint16_t *d_dst) {
    int groups = (out + 7) / 8;
    for (int g = 0; g < groups; g++) {
        for (int b = 0; b < nb; b++) {
            uint8_t *qs = qs_dst + ((size_t)g * nb + b) * 128;
            uint16_t *d = d_dst + ((size_t)g * nb + b) * 8;
            for (int r = 0; r < 8; r++) {
                int row = g * 8 + r;
                if (row < out) {
                    const block_q4_0 *blk = &w[(size_t)row * nb + b];
                    d[r] = blk->d;
                    for (int c = 0; c < 4; c++)
                        memcpy(qs + c * 32 + r * 4, blk->qs + c * 4, 4);
                } else {
                    d[r] = 0;
                    for (int c = 0; c < 4; c++)
                        memset(qs + c * 32 + r * 4, 0, 4);
                }
            }
        }
    }
}

void repack_q4_0_f16(const block_q4_0 *w, int nb, int rows, int row0, uint32_t *fp16_b_base) {
    int k_blocks = nb * 2; /* nb * 32 / 16 */
    size_t b_block_stride = (size_t)k_blocks * 256;

    for (int r = 0; r < rows; r++) {
        int global_row = row0 + r;
        int b32 = global_row / 32;
        int sub_g = (global_row % 32) / 8;
        int lane = global_row % 8;

        uint32_t *dst = fp16_b_base + (size_t)b32 * b_block_stride + sub_g * 64 + lane;
        const block_q4_0 *row_w = w + (size_t)r * nb;

        for (int b = 0; b < nb; b++) {
            float d = lf_f16_to_f32(row_w[b].d);
            const uint8_t *qs = row_w[b].qs;

            int kb0 = 2 * b;
            uint32_t *d0 = dst + (size_t)kb0 * 256;
            for (int i = 0; i < 8; i++) {
                float v0 = ((float)(qs[2 * i + 0] & 15) - 8.0f) * d;
                float v1 = ((float)(qs[2 * i + 1] & 15) - 8.0f) * d;
                uint16_t h0 = lf_f32_to_f16(v0);
                uint16_t h1 = lf_f32_to_f16(v1);
                d0[i * 8] = (uint32_t)h0 | ((uint32_t)h1 << 16);
            }

            int kb1 = 2 * b + 1;
            uint32_t *d1 = dst + (size_t)kb1 * 256;
            for (int i = 0; i < 8; i++) {
                float v0 = ((float)(qs[2 * i + 0] >> 4) - 8.0f) * d;
                float v1 = ((float)(qs[2 * i + 1] >> 4) - 8.0f) * d;
                uint16_t h0 = lf_f32_to_f16(v0);
                uint16_t h1 = lf_f32_to_f16(v1);
                d1[i * 8] = (uint32_t)h0 | ((uint32_t)h1 << 16);
            }
        }
    }
}

void dot8_q4_0_ref(int nb, const uint8_t *wqs, const uint16_t *wd, const block_q8 *a, float out[8]) {
    float sum[8] = { 0 };
    for (int b = 0; b < nb; b++) {
        const uint8_t *qs = wqs + (size_t)b * 128;
        const uint16_t *d = wd + (size_t)b * 8;
        const int8_t *qa = a[b].qs;
        const int bias = 8 * (int)a[b].sigma;
        for (int r = 0; r < 8; r++) {
            int acc = -bias;
            for (int c = 0; c < 4; c++) {
                const uint8_t *p = qs + c * 32 + r * 4;
                for (int k = 0; k < 4; k++) {
                    acc += (int)(p[k] & 15) * (int)qa[c * 4 + k];
                    acc += (int)(p[k] >> 4) * (int)qa[16 + c * 4 + k];
                }
            }
            float scale = lf_f16_to_f32(d[r]) * a[b].d;
            sum[r] = fmaf((float)acc, scale, sum[r]);
        }
    }
    for (int r = 0; r < 8; r++) out[r] = sum[r];
}

void dot16_q4_0_ref(int nb, const uint8_t *wqs0, const uint16_t *wd0,
                    const uint8_t *wqs1, const uint16_t *wd1, const block_q8 *a, float out[16]) {
    dot8_q4_0_ref(nb, wqs0, wd0, a, out);
    dot8_q4_0_ref(nb, wqs1, wd1, a, out + 8);
}

void dot8x4_q4_0_ref(int nb, const uint8_t *wqs, const uint16_t *wd, const block_q8 *a, int astride, float out[4][8]) {
    for (int t = 0; t < 4; t++)
        dot8_q4_0_ref(nb, wqs, wd, a + (size_t)t * astride, out[t]);
}

void gemm8_q4_0_ref(int nb, const uint8_t *wqs, const uint16_t *wd,
                    const block_q8 *a, int astride, int ntok, float *y, int ldy, int r_off, int nout) {
    for (int t = 0; t < ntok; t++) {
        float o[8];
        dot8_q4_0_ref(nb, wqs, wd, a + (size_t)t * astride, o);
        memcpy(y + (size_t)t * ldy, o + r_off, (size_t)nout * sizeof(float));
    }
}

void gemm16_q4_0_ref(int nb, const uint8_t *wqs0, const uint16_t *wd0,
                     const uint8_t *wqs1, const uint16_t *wd1,
                     const block_q8 *a, int astride, int ntok, float *y, int ldy) {
    gemm8_q4_0_ref(nb, wqs0, wd0, a, astride, ntok, y, ldy, 0, 8);
    gemm8_q4_0_ref(nb, wqs1, wd1, a, astride, ntok, y + 8, ldy, 0, 8);
}

#if defined(__AVX2__)
#define RP_PF_BLK 12   /* 12 * 128 = 1536 B (~125 ns ahead at P-core streaming rate) */

static inline __m256 load_f16x8(const uint16_t *d) {
#if defined(__F16C__)
    return _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)d));
#else
    float tmp[8];
    for (int r = 0; r < 8; r++) tmp[r] = lf_f16_to_f32(d[r]);
    return _mm256_loadu_ps(tmp);
#endif
}
static inline int32_t load_i32(const int8_t *p) { int32_t v; memcpy(&v, p, 4); return v; }

void dot8_q4_0_avx2(int nb, const uint8_t *wqs, const uint16_t *wd, const block_q8 *a, float out[8]) {
    __m256 sum = _mm256_setzero_ps();
    const __m256i m4 = _mm256_set1_epi8(15), ones = _mm256_set1_epi16(1);
    for (int b = 0; b < nb; b++) {
        const uint8_t *qs = wqs + (size_t)b * 128;
        _mm_prefetch((const char *)(qs + RP_PF_BLK * 128), _MM_HINT_T0);
        _mm_prefetch((const char *)(qs + RP_PF_BLK * 128 + 64), _MM_HINT_T0);
        if ((b & 3) == 0) _mm_prefetch((const char *)(wd + (size_t)(b + RP_PF_BLK) * 8), _MM_HINT_T0);
        const int8_t *qa = a[b].qs;
        __m256i acc = _mm256_set1_epi32(-8 * (int32_t)a[b].sigma);
        for (int c = 0; c < 4; c++) {
            __m256i pk = _mm256_loadu_si256((const __m256i *)(qs + c * 32));
            __m256i lo = _mm256_and_si256(pk, m4);
            __m256i hi = _mm256_and_si256(_mm256_srli_epi16(pk, 4), m4);
            __m256i p = _mm256_add_epi16(_mm256_maddubs_epi16(lo, _mm256_set1_epi32(load_i32(qa + c * 4))),
                                         _mm256_maddubs_epi16(hi, _mm256_set1_epi32(load_i32(qa + 16 + c * 4))));
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p, ones));
        }
        __m256 scale = _mm256_mul_ps(load_f16x8(wd + (size_t)b * 8), _mm256_set1_ps(a[b].d));
        sum = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc), scale, sum);
    }
    _mm256_storeu_ps(out, sum);
}

void dot16_q4_0_avx2(int nb, const uint8_t *wqs0, const uint16_t *wd0,
                     const uint8_t *wqs1, const uint16_t *wd1, const block_q8 *a, float out[16]) {
    __m256 sum0 = _mm256_setzero_ps(), sum1 = _mm256_setzero_ps();
    const __m256i m4 = _mm256_set1_epi8(15), ones = _mm256_set1_epi16(1);
    for (int b = 0; b < nb; b++) {
        const uint8_t *qs0 = wqs0 + (size_t)b * 128, *qs1 = wqs1 + (size_t)b * 128;
        _mm_prefetch((const char *)(qs0 + RP_PF_BLK * 128), _MM_HINT_T0);
        _mm_prefetch((const char *)(qs0 + RP_PF_BLK * 128 + 64), _MM_HINT_T0);
        _mm_prefetch((const char *)(qs1 + RP_PF_BLK * 128), _MM_HINT_T0);
        _mm_prefetch((const char *)(qs1 + RP_PF_BLK * 128 + 64), _MM_HINT_T0);
        if ((b & 3) == 0) {
            _mm_prefetch((const char *)(wd0 + (size_t)(b + RP_PF_BLK) * 8), _MM_HINT_T0);
            _mm_prefetch((const char *)(wd1 + (size_t)(b + RP_PF_BLK) * 8), _MM_HINT_T0);
        }
        const int8_t *qa = a[b].qs;
        __m256i acc0 = _mm256_set1_epi32(-8 * (int32_t)a[b].sigma);
        __m256i acc1 = acc0;
        for (int c = 0; c < 4; c++) {
            __m256i qal = _mm256_set1_epi32(load_i32(qa + c * 4));
            __m256i qah = _mm256_set1_epi32(load_i32(qa + 16 + c * 4));
            __m256i pk0 = _mm256_loadu_si256((const __m256i *)(qs0 + c * 32));
            __m256i pk1 = _mm256_loadu_si256((const __m256i *)(qs1 + c * 32));
            acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_add_epi16(
                _mm256_maddubs_epi16(_mm256_and_si256(pk0, m4), qal),
                _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(pk0, 4), m4), qah)), ones));
            acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(_mm256_add_epi16(
                _mm256_maddubs_epi16(_mm256_and_si256(pk1, m4), qal),
                _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(pk1, 4), m4), qah)), ones));
        }
        __m256 vda = _mm256_set1_ps(a[b].d);
        sum0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc0), _mm256_mul_ps(load_f16x8(wd0 + (size_t)b * 8), vda), sum0);
        sum1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc1), _mm256_mul_ps(load_f16x8(wd1 + (size_t)b * 8), vda), sum1);
    }
    _mm256_storeu_ps(out, sum0);
    _mm256_storeu_ps(out + 8, sum1);
}

void dot8x4_q4_0_avx2(int nb, const uint8_t *wqs, const uint16_t *wd, const block_q8 *a, int astride, float out[4][8]) {
    __m256 sum0 = _mm256_setzero_ps(), sum1 = sum0, sum2 = sum0, sum3 = sum0;
    const __m256i m4 = _mm256_set1_epi8(15), ones = _mm256_set1_epi16(1);
    const block_q8 *a0 = a, *a1 = a + astride, *a2 = a + 2 * (size_t)astride, *a3 = a + 3 * (size_t)astride;
    for (int b = 0; b < nb; b++) {
        const uint8_t *qs = wqs + (size_t)b * 128;
        _mm_prefetch((const char *)(qs + RP_PF_BLK * 128), _MM_HINT_T0);
        _mm_prefetch((const char *)(qs + RP_PF_BLK * 128 + 64), _MM_HINT_T0);
        __m256i acc0 = _mm256_set1_epi32(-8 * (int32_t)a0[b].sigma);
        __m256i acc1 = _mm256_set1_epi32(-8 * (int32_t)a1[b].sigma);
        __m256i acc2 = _mm256_set1_epi32(-8 * (int32_t)a2[b].sigma);
        __m256i acc3 = _mm256_set1_epi32(-8 * (int32_t)a3[b].sigma);
        for (int c = 0; c < 4; c++) {
            __m256i pk = _mm256_loadu_si256((const __m256i *)(qs + c * 32));
            __m256i lo = _mm256_and_si256(pk, m4);
            __m256i hi = _mm256_and_si256(_mm256_srli_epi16(pk, 4), m4);
            acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_add_epi16(
                _mm256_maddubs_epi16(lo, _mm256_set1_epi32(load_i32(a0[b].qs + c * 4))),
                _mm256_maddubs_epi16(hi, _mm256_set1_epi32(load_i32(a0[b].qs + 16 + c * 4)))), ones));
            acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(_mm256_add_epi16(
                _mm256_maddubs_epi16(lo, _mm256_set1_epi32(load_i32(a1[b].qs + c * 4))),
                _mm256_maddubs_epi16(hi, _mm256_set1_epi32(load_i32(a1[b].qs + 16 + c * 4)))), ones));
            acc2 = _mm256_add_epi32(acc2, _mm256_madd_epi16(_mm256_add_epi16(
                _mm256_maddubs_epi16(lo, _mm256_set1_epi32(load_i32(a2[b].qs + c * 4))),
                _mm256_maddubs_epi16(hi, _mm256_set1_epi32(load_i32(a2[b].qs + 16 + c * 4)))), ones));
            acc3 = _mm256_add_epi32(acc3, _mm256_madd_epi16(_mm256_add_epi16(
                _mm256_maddubs_epi16(lo, _mm256_set1_epi32(load_i32(a3[b].qs + c * 4))),
                _mm256_maddubs_epi16(hi, _mm256_set1_epi32(load_i32(a3[b].qs + 16 + c * 4)))), ones));
        }
        __m256 wscale = load_f16x8(wd + (size_t)b * 8);
        sum0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc0), _mm256_mul_ps(wscale, _mm256_set1_ps(a0[b].d)), sum0);
        sum1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc1), _mm256_mul_ps(wscale, _mm256_set1_ps(a1[b].d)), sum1);
        sum2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc2), _mm256_mul_ps(wscale, _mm256_set1_ps(a2[b].d)), sum2);
        sum3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc3), _mm256_mul_ps(wscale, _mm256_set1_ps(a3[b].d)), sum3);
    }
    _mm256_storeu_ps(out[0], sum0);
    _mm256_storeu_ps(out[1], sum1);
    _mm256_storeu_ps(out[2], sum2);
    _mm256_storeu_ps(out[3], sum3);
}

#define GEMM_ACC_AVX2(AC, AB) \
    AC = _mm256_add_epi32(AC, _mm256_madd_epi16(_mm256_add_epi16( \
        _mm256_maddubs_epi16(lo, _mm256_set1_epi32(load_i32((AB).qs + c * 4))), \
        _mm256_maddubs_epi16(hi, _mm256_set1_epi32(load_i32((AB).qs + 16 + c * 4)))), ones))

void gemm8_q4_0_avx2(int nb, const uint8_t *wqs, const uint16_t *wd,
                     const block_q8 *a, int astride, int ntok, float *y, int ldy, int r_off, int nout) {
    const __m256i m4 = _mm256_set1_epi8(15), ones = _mm256_set1_epi16(1);
    _Alignas(32) uint8_t u_qs[32][256];
    _Alignas(32) float u_d[32][8];
    _Alignas(32) float sum[128][8];

    for (int tb = 0; tb < ntok; tb += 128) {
        int nbt = ntok - tb < 128 ? ntok - tb : 128;
        for (int t = 0; t < nbt; t++) _mm256_store_ps(sum[t], _mm256_setzero_ps());
        const block_q8 *ab = a + (size_t)tb * astride;

        for (int b0 = 0; b0 < nb; b0 += 32) {
            int bk = nb - b0 < 32 ? nb - b0 : 32;
            for (int b = 0; b < bk; b++) {
                const uint8_t *qs = wqs + (size_t)(b0 + b) * 128;
                uint8_t *u = u_qs[b];
                for (int c = 0; c < 4; c++) {
                    __m256i pk = _mm256_loadu_si256((const __m256i *)(qs + c * 32));
                    _mm256_store_si256((__m256i *)(u + c * 64),      _mm256_and_si256(pk, m4));
                    _mm256_store_si256((__m256i *)(u + c * 64 + 32), _mm256_and_si256(_mm256_srli_epi16(pk, 4), m4));
                }
                _mm256_store_ps(u_d[b], load_f16x8(wd + (size_t)(b0 + b) * 8));
            }

            int t = 0;
            for (; t + 6 <= nbt; t += 6) {
                __m256 s0 = _mm256_load_ps(sum[t + 0]), s1 = _mm256_load_ps(sum[t + 1]);
                __m256 s2 = _mm256_load_ps(sum[t + 2]), s3 = _mm256_load_ps(sum[t + 3]);
                __m256 s4 = _mm256_load_ps(sum[t + 4]), s5 = _mm256_load_ps(sum[t + 5]);
                const block_q8 *a0 = ab + (size_t)(t + 0) * astride + b0, *a1 = ab + (size_t)(t + 1) * astride + b0;
                const block_q8 *a2 = ab + (size_t)(t + 2) * astride + b0, *a3 = ab + (size_t)(t + 3) * astride + b0;
                const block_q8 *a4 = ab + (size_t)(t + 4) * astride + b0, *a5 = ab + (size_t)(t + 5) * astride + b0;
                for (int b = 0; b < bk; b++) {
                    __m256i ac0 = _mm256_set1_epi32(-8 * (int32_t)a0[b].sigma), ac1 = _mm256_set1_epi32(-8 * (int32_t)a1[b].sigma);
                    __m256i ac2 = _mm256_set1_epi32(-8 * (int32_t)a2[b].sigma), ac3 = _mm256_set1_epi32(-8 * (int32_t)a3[b].sigma);
                    __m256i ac4 = _mm256_set1_epi32(-8 * (int32_t)a4[b].sigma), ac5 = _mm256_set1_epi32(-8 * (int32_t)a5[b].sigma);
                    const uint8_t *u = u_qs[b];
                    for (int c = 0; c < 4; c++) {
                        __m256i lo = _mm256_load_si256((const __m256i *)(u + c * 64));
                        __m256i hi = _mm256_load_si256((const __m256i *)(u + c * 64 + 32));
                        GEMM_ACC_AVX2(ac0, a0[b]); GEMM_ACC_AVX2(ac1, a1[b]);
                        GEMM_ACC_AVX2(ac2, a2[b]); GEMM_ACC_AVX2(ac3, a3[b]);
                        GEMM_ACC_AVX2(ac4, a4[b]); GEMM_ACC_AVX2(ac5, a5[b]);
                    }
                    __m256 ws = _mm256_load_ps(u_d[b]);
                    s0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ac0), _mm256_mul_ps(ws, _mm256_set1_ps(a0[b].d)), s0);
                    s1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ac1), _mm256_mul_ps(ws, _mm256_set1_ps(a1[b].d)), s1);
                    s2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ac2), _mm256_mul_ps(ws, _mm256_set1_ps(a2[b].d)), s2);
                    s3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ac3), _mm256_mul_ps(ws, _mm256_set1_ps(a3[b].d)), s3);
                    s4 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ac4), _mm256_mul_ps(ws, _mm256_set1_ps(a4[b].d)), s4);
                    s5 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ac5), _mm256_mul_ps(ws, _mm256_set1_ps(a5[b].d)), s5);
                }
                _mm256_store_ps(sum[t + 0], s0); _mm256_store_ps(sum[t + 1], s1);
                _mm256_store_ps(sum[t + 2], s2); _mm256_store_ps(sum[t + 3], s3);
                _mm256_store_ps(sum[t + 4], s4); _mm256_store_ps(sum[t + 5], s5);
            }
            for (; t < nbt; t++) {
                __m256 s0 = _mm256_load_ps(sum[t]);
                const block_q8 *a0 = ab + (size_t)t * astride + b0;
                for (int b = 0; b < bk; b++) {
                    __m256i ac0 = _mm256_set1_epi32(-8 * (int32_t)a0[b].sigma);
                    const uint8_t *u = u_qs[b];
                    for (int c = 0; c < 4; c++) {
                        __m256i lo = _mm256_load_si256((const __m256i *)(u + c * 64));
                        __m256i hi = _mm256_load_si256((const __m256i *)(u + c * 64 + 32));
                        GEMM_ACC_AVX2(ac0, a0[b]);
                    }
                    s0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ac0), _mm256_mul_ps(_mm256_load_ps(u_d[b]), _mm256_set1_ps(a0[b].d)), s0);
                }
                _mm256_store_ps(sum[t], s0);
            }
        }
        if (r_off == 0 && nout == 8) {
            for (int t = 0; t < nbt; t++) _mm256_storeu_ps(y + (size_t)(tb + t) * ldy, _mm256_load_ps(sum[t]));
        } else {
            for (int t = 0; t < nbt; t++) memcpy(y + (size_t)(tb + t) * ldy, sum[t] + r_off, (size_t)nout * sizeof(float));
        }
    }
}

void gemm16_q4_0_avx2(int nb, const uint8_t *wqs0, const uint16_t *wd0,
                      const uint8_t *wqs1, const uint16_t *wd1,
                      const block_q8 *a, int astride, int ntok, float *y, int ldy) {
    gemm8_q4_0_avx2(nb, wqs0, wd0, a, astride, ntok, y, ldy, 0, 8);
    gemm8_q4_0_avx2(nb, wqs1, wd1, a, astride, ntok, y + 8, ldy, 0, 8);
}
#else
void dot8_q4_0_avx2(int nb, const uint8_t *wqs, const uint16_t *wd, const block_q8 *a, float out[8]) {
    dot8_q4_0_ref(nb, wqs, wd, a, out);
}
void dot16_q4_0_avx2(int nb, const uint8_t *wqs0, const uint16_t *wd0,
                     const uint8_t *wqs1, const uint16_t *wd1, const block_q8 *a, float out[16]) {
    dot16_q4_0_ref(nb, wqs0, wd0, wqs1, wd1, a, out);
}
void dot8x4_q4_0_avx2(int nb, const uint8_t *wqs, const uint16_t *wd, const block_q8 *a, int astride, float out[4][8]) {
    dot8x4_q4_0_ref(nb, wqs, wd, a, astride, out);
}
void gemm8_q4_0_avx2(int nb, const uint8_t *wqs, const uint16_t *wd,
                     const block_q8 *a, int astride, int ntok, float *y, int ldy, int r_off, int nout) {
    gemm8_q4_0_ref(nb, wqs, wd, a, astride, ntok, y, ldy, r_off, nout);
}
void gemm16_q4_0_avx2(int nb, const uint8_t *wqs0, const uint16_t *wd0,
                      const uint8_t *wqs1, const uint16_t *wd1,
                      const block_q8 *a, int astride, int ntok, float *y, int ldy) {
    gemm16_q4_0_ref(nb, wqs0, wd0, wqs1, wd1, a, astride, ntok, y, ldy);
}
#endif

#if defined(__AVX2__) && (defined(__AVXVNNI__) || (defined(__AVX512VNNI__) && defined(__AVX512VL__)))
#if defined(__AVXVNNI__)
#define DP8(acc, u, s) _mm256_dpbusd_avx_epi32((acc), (u), (s))
#else
#define DP8(acc, u, s) _mm256_dpbusd_epi32((acc), (u), (s))
#endif

void dot8_q4_0_vnni(int nb, const uint8_t *wqs, const uint16_t *wd, const block_q8 *a, float out[8]) {
    __m256 sum = _mm256_setzero_ps();
    const __m256i m4 = _mm256_set1_epi8(15);
#pragma GCC unroll 2
    for (int b = 0; b < nb; b++) {
        const uint8_t *qs = wqs + (size_t)b * 128;
        _mm_prefetch((const char *)(qs + RP_PF_BLK * 128), _MM_HINT_T0);
        _mm_prefetch((const char *)(qs + RP_PF_BLK * 128 + 64), _MM_HINT_T0);
        if ((b & 3) == 0) _mm_prefetch((const char *)(wd + (size_t)(b + RP_PF_BLK) * 8), _MM_HINT_T0);
        const int8_t *qa = a[b].qs;
        __m256i acc0 = _mm256_set1_epi32(-8 * (int32_t)a[b].sigma);
        __m256i acc1 = _mm256_setzero_si256();
#pragma GCC unroll 4
        for (int c = 0; c < 4; c++) {
            __m256i pk = _mm256_loadu_si256((const __m256i *)(qs + c * 32));
            __m256i lo = _mm256_and_si256(pk, m4);
            __m256i hi = _mm256_and_si256(_mm256_srli_epi16(pk, 4), m4);
            acc0 = DP8(acc0, lo, _mm256_set1_epi32(load_i32(qa + c * 4)));
            acc1 = DP8(acc1, hi, _mm256_set1_epi32(load_i32(qa + 16 + c * 4)));
        }
        __m256i acc = _mm256_add_epi32(acc0, acc1);
        __m256 scale = _mm256_mul_ps(load_f16x8(wd + (size_t)b * 8), _mm256_set1_ps(a[b].d));
        sum = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc), scale, sum);
    }
    _mm256_storeu_ps(out, sum);
}

void dot16_q4_0_vnni(int nb, const uint8_t *wqs0, const uint16_t *wd0,
                     const uint8_t *wqs1, const uint16_t *wd1, const block_q8 *a, float out[16]) {
    __m256 sum0 = _mm256_setzero_ps(), sum1 = _mm256_setzero_ps();
    const __m256i m4 = _mm256_set1_epi8(15);
#pragma GCC unroll 2
    for (int b = 0; b < nb; b++) {
        const uint8_t *qs0 = wqs0 + (size_t)b * 128, *qs1 = wqs1 + (size_t)b * 128;
        _mm_prefetch((const char *)(qs0 + RP_PF_BLK * 128), _MM_HINT_T0);
        _mm_prefetch((const char *)(qs0 + RP_PF_BLK * 128 + 64), _MM_HINT_T0);
        _mm_prefetch((const char *)(qs1 + RP_PF_BLK * 128), _MM_HINT_T0);
        _mm_prefetch((const char *)(qs1 + RP_PF_BLK * 128 + 64), _MM_HINT_T0);
        if ((b & 3) == 0) {
            _mm_prefetch((const char *)(wd0 + (size_t)(b + RP_PF_BLK) * 8), _MM_HINT_T0);
            _mm_prefetch((const char *)(wd1 + (size_t)(b + RP_PF_BLK) * 8), _MM_HINT_T0);
        }
        const int8_t *qa = a[b].qs;
        __m256i acc0_l = _mm256_set1_epi32(-8 * (int32_t)a[b].sigma), acc0_h = _mm256_setzero_si256();
        __m256i acc1_l = acc0_l,                                      acc1_h = _mm256_setzero_si256();
#pragma GCC unroll 4
        for (int c = 0; c < 4; c++) {
            __m256i qal = _mm256_set1_epi32(load_i32(qa + c * 4));
            __m256i qah = _mm256_set1_epi32(load_i32(qa + 16 + c * 4));
            __m256i pk0 = _mm256_loadu_si256((const __m256i *)(qs0 + c * 32));
            __m256i pk1 = _mm256_loadu_si256((const __m256i *)(qs1 + c * 32));
            acc0_l = DP8(acc0_l, _mm256_and_si256(pk0, m4), qal);
            acc0_h = DP8(acc0_h, _mm256_and_si256(_mm256_srli_epi16(pk0, 4), m4), qah);
            acc1_l = DP8(acc1_l, _mm256_and_si256(pk1, m4), qal);
            acc1_h = DP8(acc1_h, _mm256_and_si256(_mm256_srli_epi16(pk1, 4), m4), qah);
        }
        __m256 vda = _mm256_set1_ps(a[b].d);
        __m256i acc0 = _mm256_add_epi32(acc0_l, acc0_h);
        __m256i acc1 = _mm256_add_epi32(acc1_l, acc1_h);
        sum0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc0), _mm256_mul_ps(load_f16x8(wd0 + (size_t)b * 8), vda), sum0);
        sum1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc1), _mm256_mul_ps(load_f16x8(wd1 + (size_t)b * 8), vda), sum1);
    }
    _mm256_storeu_ps(out, sum0);
    _mm256_storeu_ps(out + 8, sum1);
}

void dot8x4_q4_0_vnni(int nb, const uint8_t *wqs, const uint16_t *wd, const block_q8 *a, int astride, float out[4][8]) {
    __m256 sum0 = _mm256_setzero_ps(), sum1 = sum0, sum2 = sum0, sum3 = sum0;
    const __m256i m4 = _mm256_set1_epi8(15);
    const block_q8 *a0 = a, *a1 = a + astride, *a2 = a + 2 * (size_t)astride, *a3 = a + 3 * (size_t)astride;
    for (int b = 0; b < nb; b++) {
        const uint8_t *qs = wqs + (size_t)b * 128;
        _mm_prefetch((const char *)(qs + RP_PF_BLK * 128), _MM_HINT_T0);
        _mm_prefetch((const char *)(qs + RP_PF_BLK * 128 + 64), _MM_HINT_T0);
        __m256i acc0 = _mm256_set1_epi32(-8 * (int32_t)a0[b].sigma);
        __m256i acc1 = _mm256_set1_epi32(-8 * (int32_t)a1[b].sigma);
        __m256i acc2 = _mm256_set1_epi32(-8 * (int32_t)a2[b].sigma);
        __m256i acc3 = _mm256_set1_epi32(-8 * (int32_t)a3[b].sigma);
        for (int c = 0; c < 4; c++) {
            __m256i pk = _mm256_loadu_si256((const __m256i *)(qs + c * 32));
            __m256i lo = _mm256_and_si256(pk, m4);
            __m256i hi = _mm256_and_si256(_mm256_srli_epi16(pk, 4), m4);
            acc0 = DP8(acc0, lo, _mm256_set1_epi32(load_i32(a0[b].qs + c * 4)));
            acc0 = DP8(acc0, hi, _mm256_set1_epi32(load_i32(a0[b].qs + 16 + c * 4)));
            acc1 = DP8(acc1, lo, _mm256_set1_epi32(load_i32(a1[b].qs + c * 4)));
            acc1 = DP8(acc1, hi, _mm256_set1_epi32(load_i32(a1[b].qs + 16 + c * 4)));
            acc2 = DP8(acc2, lo, _mm256_set1_epi32(load_i32(a2[b].qs + c * 4)));
            acc2 = DP8(acc2, hi, _mm256_set1_epi32(load_i32(a2[b].qs + 16 + c * 4)));
            acc3 = DP8(acc3, lo, _mm256_set1_epi32(load_i32(a3[b].qs + c * 4)));
            acc3 = DP8(acc3, hi, _mm256_set1_epi32(load_i32(a3[b].qs + 16 + c * 4)));
        }
        __m256 wscale = load_f16x8(wd + (size_t)b * 8);
        sum0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc0), _mm256_mul_ps(wscale, _mm256_set1_ps(a0[b].d)), sum0);
        sum1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc1), _mm256_mul_ps(wscale, _mm256_set1_ps(a1[b].d)), sum1);
        sum2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc2), _mm256_mul_ps(wscale, _mm256_set1_ps(a2[b].d)), sum2);
        sum3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc3), _mm256_mul_ps(wscale, _mm256_set1_ps(a3[b].d)), sum3);
    }
    _mm256_storeu_ps(out[0], sum0);
    _mm256_storeu_ps(out[1], sum1);
    _mm256_storeu_ps(out[2], sum2);
    _mm256_storeu_ps(out[3], sum3);
}

#define GEMM8_SMALL_FN(N) \
static __attribute__((noinline)) void gemm8_q4_0_vnni_##N(int nb, const uint8_t *wqs, const uint16_t *wd, \
                                                          const block_q8 *a, int astride, float *y, int ldy, int r_off, int nout) { \
    const __m256i m4 = _mm256_set1_epi8(15); \
    __m256 s0 = _mm256_setzero_ps(), s1 = s0, s2 = s0, s3 = s0, s4 = s0, s5 = s0; \
    const block_q8 *a0 = a; \
    const block_q8 *a1 = (N) > 1 ? a + 1 * (size_t)astride : a; \
    const block_q8 *a2 = (N) > 2 ? a + 2 * (size_t)astride : a; \
    const block_q8 *a3 = (N) > 3 ? a + 3 * (size_t)astride : a; \
    const block_q8 *a4 = (N) > 4 ? a + 4 * (size_t)astride : a; \
    const block_q8 *a5 = (N) > 5 ? a + 5 * (size_t)astride : a; \
    for (int b = 0; b < nb; b++) { \
        const uint8_t *qs = wqs + (size_t)b * 128; \
        _mm_prefetch((const char *)(qs + RP_PF_BLK * 128), _MM_HINT_T0); \
        _mm_prefetch((const char *)(qs + RP_PF_BLK * 128 + 64), _MM_HINT_T0); \
        if ((b & 3) == 0) _mm_prefetch((const char *)(wd + (size_t)(b + RP_PF_BLK) * 8), _MM_HINT_T0); \
        __m256i ac0 = _mm256_set1_epi32(-8 * (int32_t)a0[b].sigma); \
        __m256i ac1 = (N) > 1 ? _mm256_set1_epi32(-8 * (int32_t)a1[b].sigma) : _mm256_setzero_si256(); \
        __m256i ac2 = (N) > 2 ? _mm256_set1_epi32(-8 * (int32_t)a2[b].sigma) : _mm256_setzero_si256(); \
        __m256i ac3 = (N) > 3 ? _mm256_set1_epi32(-8 * (int32_t)a3[b].sigma) : _mm256_setzero_si256(); \
        __m256i ac4 = (N) > 4 ? _mm256_set1_epi32(-8 * (int32_t)a4[b].sigma) : _mm256_setzero_si256(); \
        __m256i ac5 = (N) > 5 ? _mm256_set1_epi32(-8 * (int32_t)a5[b].sigma) : _mm256_setzero_si256(); \
        for (int c = 0; c < 4; c++) { \
            __m256i pk = _mm256_loadu_si256((const __m256i *)(qs + c * 32)); \
            __m256i lo = _mm256_and_si256(pk, m4); \
            ac0 = DP8(ac0, lo, _mm256_set1_epi32(load_i32(a0[b].qs + c * 4))); \
            if ((N) > 1) ac1 = DP8(ac1, lo, _mm256_set1_epi32(load_i32(a1[b].qs + c * 4))); \
            if ((N) > 2) ac2 = DP8(ac2, lo, _mm256_set1_epi32(load_i32(a2[b].qs + c * 4))); \
            if ((N) > 3) ac3 = DP8(ac3, lo, _mm256_set1_epi32(load_i32(a3[b].qs + c * 4))); \
            if ((N) > 4) ac4 = DP8(ac4, lo, _mm256_set1_epi32(load_i32(a4[b].qs + c * 4))); \
            if ((N) > 5) ac5 = DP8(ac5, lo, _mm256_set1_epi32(load_i32(a5[b].qs + c * 4))); \
            __m256i hi = _mm256_and_si256(_mm256_srli_epi16(pk, 4), m4); \
            ac0 = DP8(ac0, hi, _mm256_set1_epi32(load_i32(a0[b].qs + 16 + c * 4))); \
            if ((N) > 1) ac1 = DP8(ac1, hi, _mm256_set1_epi32(load_i32(a1[b].qs + 16 + c * 4))); \
            if ((N) > 2) ac2 = DP8(ac2, hi, _mm256_set1_epi32(load_i32(a2[b].qs + 16 + c * 4))); \
            if ((N) > 3) ac3 = DP8(ac3, hi, _mm256_set1_epi32(load_i32(a3[b].qs + 16 + c * 4))); \
            if ((N) > 4) ac4 = DP8(ac4, hi, _mm256_set1_epi32(load_i32(a4[b].qs + 16 + c * 4))); \
            if ((N) > 5) ac5 = DP8(ac5, hi, _mm256_set1_epi32(load_i32(a5[b].qs + 16 + c * 4))); \
        } \
        __m256 wscale = load_f16x8(wd + (size_t)b * 8); \
        s0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ac0), _mm256_mul_ps(wscale, _mm256_set1_ps(a0[b].d)), s0); \
        if ((N) > 1) s1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ac1), _mm256_mul_ps(wscale, _mm256_set1_ps(a1[b].d)), s1); \
        if ((N) > 2) s2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ac2), _mm256_mul_ps(wscale, _mm256_set1_ps(a2[b].d)), s2); \
        if ((N) > 3) s3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ac3), _mm256_mul_ps(wscale, _mm256_set1_ps(a3[b].d)), s3); \
        if ((N) > 4) s4 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ac4), _mm256_mul_ps(wscale, _mm256_set1_ps(a4[b].d)), s4); \
        if ((N) > 5) s5 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ac5), _mm256_mul_ps(wscale, _mm256_set1_ps(a5[b].d)), s5); \
    } \
    if (r_off == 0 && nout == 8) { \
        _mm256_storeu_ps(y + (size_t)0 * ldy, s0); \
        if ((N) > 1) _mm256_storeu_ps(y + (size_t)1 * ldy, s1); \
        if ((N) > 2) _mm256_storeu_ps(y + (size_t)2 * ldy, s2); \
        if ((N) > 3) _mm256_storeu_ps(y + (size_t)3 * ldy, s3); \
        if ((N) > 4) _mm256_storeu_ps(y + (size_t)4 * ldy, s4); \
        if ((N) > 5) _mm256_storeu_ps(y + (size_t)5 * ldy, s5); \
    } else { \
        float tmp[8]; \
        _mm256_storeu_ps(tmp, s0); memcpy(y + (size_t)0 * ldy, tmp + r_off, (size_t)nout * sizeof(float)); \
        if ((N) > 1) { _mm256_storeu_ps(tmp, s1); memcpy(y + (size_t)1 * ldy, tmp + r_off, (size_t)nout * sizeof(float)); } \
        if ((N) > 2) { _mm256_storeu_ps(tmp, s2); memcpy(y + (size_t)2 * ldy, tmp + r_off, (size_t)nout * sizeof(float)); } \
        if ((N) > 3) { _mm256_storeu_ps(tmp, s3); memcpy(y + (size_t)3 * ldy, tmp + r_off, (size_t)nout * sizeof(float)); } \
        if ((N) > 4) { _mm256_storeu_ps(tmp, s4); memcpy(y + (size_t)4 * ldy, tmp + r_off, (size_t)nout * sizeof(float)); } \
        if ((N) > 5) { _mm256_storeu_ps(tmp, s5); memcpy(y + (size_t)5 * ldy, tmp + r_off, (size_t)nout * sizeof(float)); } \
    } \
}
GEMM8_SMALL_FN(2)
GEMM8_SMALL_FN(3)
GEMM8_SMALL_FN(4)
GEMM8_SMALL_FN(5)
GEMM8_SMALL_FN(6)

static __attribute__((noinline)) void gemm8_q4_0_vnni_large(int nb, const uint8_t *wqs, const uint16_t *wd,
                     const block_q8 *a, int astride, int ntok, float *y, int ldy, int r_off, int nout) {
    const __m256i m4 = _mm256_set1_epi8(15);
    _Alignas(32) uint8_t u_qs[16][256];
    _Alignas(32) float u_d[16][8];
    _Alignas(32) float sum[36][8];

    for (int tb = 0; tb < ntok; tb += 36) {
        int nbt = ntok - tb < 36 ? ntok - tb : 36;
        for (int t = 0; t < nbt; t++) _mm256_store_ps(sum[t], _mm256_setzero_ps());
        const block_q8 *ab = a + (size_t)tb * astride;

        for (int b0 = 0; b0 < nb; b0 += 16) {
            int bk = nb - b0 < 16 ? nb - b0 : 16;
            for (int b = 0; b < bk; b++) {
                const uint8_t *qs = wqs + (size_t)(b0 + b) * 128;
                uint8_t *u = u_qs[b];
                for (int c = 0; c < 4; c++) {
                    __m256i pk = _mm256_loadu_si256((const __m256i *)(qs + c * 32));
                    _mm256_store_si256((__m256i *)(u + c * 64),      _mm256_and_si256(pk, m4));
                    _mm256_store_si256((__m256i *)(u + c * 64 + 32), _mm256_and_si256(_mm256_srli_epi16(pk, 4), m4));
                }
                _mm256_store_ps(u_d[b], load_f16x8(wd + (size_t)(b0 + b) * 8));
            }

            int t = 0;
            for (; t + 6 <= nbt; t += 6) {
                __m256 s0 = _mm256_load_ps(sum[t + 0]), s1 = _mm256_load_ps(sum[t + 1]);
                __m256 s2 = _mm256_load_ps(sum[t + 2]), s3 = _mm256_load_ps(sum[t + 3]);
                __m256 s4 = _mm256_load_ps(sum[t + 4]), s5 = _mm256_load_ps(sum[t + 5]);
                const block_q8 *a0 = ab + (size_t)(t + 0) * astride + b0, *a1 = ab + (size_t)(t + 1) * astride + b0;
                const block_q8 *a2 = ab + (size_t)(t + 2) * astride + b0, *a3 = ab + (size_t)(t + 3) * astride + b0;
                const block_q8 *a4 = ab + (size_t)(t + 4) * astride + b0, *a5 = ab + (size_t)(t + 5) * astride + b0;
                for (int b = 0; b < bk; b++) {
                    __m256i ac0 = _mm256_set1_epi32(-8 * (int32_t)a0[b].sigma), ac1 = _mm256_set1_epi32(-8 * (int32_t)a1[b].sigma);
                    __m256i ac2 = _mm256_set1_epi32(-8 * (int32_t)a2[b].sigma), ac3 = _mm256_set1_epi32(-8 * (int32_t)a3[b].sigma);
                    __m256i ac4 = _mm256_set1_epi32(-8 * (int32_t)a4[b].sigma), ac5 = _mm256_set1_epi32(-8 * (int32_t)a5[b].sigma);
                    const uint8_t *u = u_qs[b];
                    for (int c = 0; c < 4; c++) {
                        __m256i lo = _mm256_load_si256((const __m256i *)(u + c * 64));
                        ac0 = DP8(ac0, lo, _mm256_set1_epi32(load_i32(a0[b].qs + c * 4)));
                        ac1 = DP8(ac1, lo, _mm256_set1_epi32(load_i32(a1[b].qs + c * 4)));
                        ac2 = DP8(ac2, lo, _mm256_set1_epi32(load_i32(a2[b].qs + c * 4)));
                        ac3 = DP8(ac3, lo, _mm256_set1_epi32(load_i32(a3[b].qs + c * 4)));
                        ac4 = DP8(ac4, lo, _mm256_set1_epi32(load_i32(a4[b].qs + c * 4)));
                        ac5 = DP8(ac5, lo, _mm256_set1_epi32(load_i32(a5[b].qs + c * 4)));
                        __m256i hi = _mm256_load_si256((const __m256i *)(u + c * 64 + 32));
                        ac0 = DP8(ac0, hi, _mm256_set1_epi32(load_i32(a0[b].qs + 16 + c * 4)));
                        ac1 = DP8(ac1, hi, _mm256_set1_epi32(load_i32(a1[b].qs + 16 + c * 4)));
                        ac2 = DP8(ac2, hi, _mm256_set1_epi32(load_i32(a2[b].qs + 16 + c * 4)));
                        ac3 = DP8(ac3, hi, _mm256_set1_epi32(load_i32(a3[b].qs + 16 + c * 4)));
                        ac4 = DP8(ac4, hi, _mm256_set1_epi32(load_i32(a4[b].qs + 16 + c * 4)));
                        ac5 = DP8(ac5, hi, _mm256_set1_epi32(load_i32(a5[b].qs + 16 + c * 4)));
                    }
                    __m256 ws = _mm256_load_ps(u_d[b]);
                    s0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ac0), _mm256_mul_ps(ws, _mm256_set1_ps(a0[b].d)), s0);
                    s1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ac1), _mm256_mul_ps(ws, _mm256_set1_ps(a1[b].d)), s1);
                    s2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ac2), _mm256_mul_ps(ws, _mm256_set1_ps(a2[b].d)), s2);
                    s3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ac3), _mm256_mul_ps(ws, _mm256_set1_ps(a3[b].d)), s3);
                    s4 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ac4), _mm256_mul_ps(ws, _mm256_set1_ps(a4[b].d)), s4);
                    s5 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ac5), _mm256_mul_ps(ws, _mm256_set1_ps(a5[b].d)), s5);
                }
                _mm256_store_ps(sum[t + 0], s0); _mm256_store_ps(sum[t + 1], s1);
                _mm256_store_ps(sum[t + 2], s2); _mm256_store_ps(sum[t + 3], s3);
                _mm256_store_ps(sum[t + 4], s4); _mm256_store_ps(sum[t + 5], s5);
            }
            for (; t + 2 <= nbt; t += 2) {
                __m256 s0 = _mm256_load_ps(sum[t + 0]), s1 = _mm256_load_ps(sum[t + 1]);
                const block_q8 *a0 = ab + (size_t)(t + 0) * astride + b0, *a1 = ab + (size_t)(t + 1) * astride + b0;
                for (int b = 0; b < bk; b++) {
                    __m256i ac0l = _mm256_set1_epi32(-8 * (int32_t)a0[b].sigma), ac0h = _mm256_setzero_si256();
                    __m256i ac1l = _mm256_set1_epi32(-8 * (int32_t)a1[b].sigma), ac1h = _mm256_setzero_si256();
                    const uint8_t *u = u_qs[b];
                    for (int c = 0; c < 4; c++) {
                        __m256i lo = _mm256_load_si256((const __m256i *)(u + c * 64));
                        __m256i hi = _mm256_load_si256((const __m256i *)(u + c * 64 + 32));
                        ac0l = DP8(ac0l, lo, _mm256_set1_epi32(load_i32(a0[b].qs + c * 4)));
                        ac0h = DP8(ac0h, hi, _mm256_set1_epi32(load_i32(a0[b].qs + 16 + c * 4)));
                        ac1l = DP8(ac1l, lo, _mm256_set1_epi32(load_i32(a1[b].qs + c * 4)));
                        ac1h = DP8(ac1h, hi, _mm256_set1_epi32(load_i32(a1[b].qs + 16 + c * 4)));
                    }
                    __m256 ws = _mm256_load_ps(u_d[b]);
                    s0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_add_epi32(ac0l, ac0h)), _mm256_mul_ps(ws, _mm256_set1_ps(a0[b].d)), s0);
                    s1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_add_epi32(ac1l, ac1h)), _mm256_mul_ps(ws, _mm256_set1_ps(a1[b].d)), s1);
                }
                _mm256_store_ps(sum[t + 0], s0); _mm256_store_ps(sum[t + 1], s1);
            }
            for (; t < nbt; t++) {
                __m256 s0 = _mm256_load_ps(sum[t]);
                const block_q8 *a0 = ab + (size_t)t * astride + b0;
                for (int b = 0; b < bk; b++) {
                    __m256i acl = _mm256_set1_epi32(-8 * (int32_t)a0[b].sigma), ach = _mm256_setzero_si256();
                    const uint8_t *u = u_qs[b];
                    for (int c = 0; c < 4; c++) {
                        __m256i lo = _mm256_load_si256((const __m256i *)(u + c * 64));
                        __m256i hi = _mm256_load_si256((const __m256i *)(u + c * 64 + 32));
                        acl = DP8(acl, lo, _mm256_set1_epi32(load_i32(a0[b].qs + c * 4)));
                        ach = DP8(ach, hi, _mm256_set1_epi32(load_i32(a0[b].qs + 16 + c * 4)));
                    }
                    s0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_add_epi32(acl, ach)), _mm256_mul_ps(_mm256_load_ps(u_d[b]), _mm256_set1_ps(a0[b].d)), s0);
                }
                _mm256_store_ps(sum[t], s0);
            }
        }
        if (r_off == 0 && nout == 8) {
            for (int t = 0; t < nbt; t++) _mm256_storeu_ps(y + (size_t)(tb + t) * ldy, _mm256_load_ps(sum[t]));
        } else {
            for (int t = 0; t < nbt; t++) memcpy(y + (size_t)(tb + t) * ldy, sum[t] + r_off, (size_t)nout * sizeof(float));
        }
    }
}

void gemm8_q4_0_vnni(int nb, const uint8_t *wqs, const uint16_t *wd,
                     const block_q8 *a, int astride, int ntok, float *y, int ldy, int r_off, int nout) {
    if (ntok <= 0) return;
    if (ntok == 1) {
        if (r_off == 0 && nout == 8) {
            dot8_q4_0_vnni(nb, wqs, wd, a, y);
        } else {
            float tmp[8];
            dot8_q4_0_vnni(nb, wqs, wd, a, tmp);
            memcpy(y, tmp + r_off, (size_t)nout * sizeof(float));
        }
        return;
    }
    if (ntok <= 6) {
        switch (ntok) {
        case 2: gemm8_q4_0_vnni_2(nb, wqs, wd, a, astride, y, ldy, r_off, nout); return;
        case 3: gemm8_q4_0_vnni_3(nb, wqs, wd, a, astride, y, ldy, r_off, nout); return;
        case 4: gemm8_q4_0_vnni_4(nb, wqs, wd, a, astride, y, ldy, r_off, nout); return;
        case 5: gemm8_q4_0_vnni_5(nb, wqs, wd, a, astride, y, ldy, r_off, nout); return;
        case 6: gemm8_q4_0_vnni_6(nb, wqs, wd, a, astride, y, ldy, r_off, nout); return;
        }
    }
    gemm8_q4_0_vnni_large(nb, wqs, wd, a, astride, ntok, y, ldy, r_off, nout);
}

static __attribute__((noinline)) void gemm16_q4_0_vnni_large(int nb, const uint8_t *wqs0, const uint16_t *wd0,
                      const uint8_t *wqs1, const uint16_t *wd1,
                      const block_q8 *a, int astride, int ntok, float *y, int ldy) {
    const __m256i m4 = _mm256_set1_epi8(15);
    _Alignas(32) uint8_t u_qs0[16][256], u_qs1[16][256];
    _Alignas(32) float u_d0[16][8], u_d1[16][8];
    _Alignas(32) float sum[32][16];

    for (int tb = 0; tb < ntok; tb += 32) {
        int nbt = ntok - tb < 32 ? ntok - tb : 32;
        for (int t = 0; t < nbt; t++) {
            _mm256_store_ps(sum[t],     _mm256_setzero_ps());
            _mm256_store_ps(sum[t] + 8, _mm256_setzero_ps());
        }
        const block_q8 *ab = a + (size_t)tb * astride;

        for (int b0 = 0; b0 < nb; b0 += 16) {
            int bk = nb - b0 < 16 ? nb - b0 : 16;
            for (int b = 0; b < bk; b++) {
                const uint8_t *qs0 = wqs0 + (size_t)(b0 + b) * 128, *qs1 = wqs1 + (size_t)(b0 + b) * 128;
                uint8_t *u0 = u_qs0[b], *u1 = u_qs1[b];
                for (int c = 0; c < 4; c++) {
                    __m256i pk0 = _mm256_loadu_si256((const __m256i *)(qs0 + c * 32));
                    __m256i pk1 = _mm256_loadu_si256((const __m256i *)(qs1 + c * 32));
                    _mm256_store_si256((__m256i *)(u0 + c * 64),      _mm256_and_si256(pk0, m4));
                    _mm256_store_si256((__m256i *)(u0 + c * 64 + 32), _mm256_and_si256(_mm256_srli_epi16(pk0, 4), m4));
                    _mm256_store_si256((__m256i *)(u1 + c * 64),      _mm256_and_si256(pk1, m4));
                    _mm256_store_si256((__m256i *)(u1 + c * 64 + 32), _mm256_and_si256(_mm256_srli_epi16(pk1, 4), m4));
                }
                _mm256_store_ps(u_d0[b], load_f16x8(wd0 + (size_t)(b0 + b) * 8));
                _mm256_store_ps(u_d1[b], load_f16x8(wd1 + (size_t)(b0 + b) * 8));
            }

            int t = 0;
            for (; t + 4 <= nbt; t += 4) {
                const block_q8 *a0 = ab + (size_t)(t + 0) * astride + b0, *a1 = ab + (size_t)(t + 1) * astride + b0;
                const block_q8 *a2 = ab + (size_t)(t + 2) * astride + b0, *a3 = ab + (size_t)(t + 3) * astride + b0;
                for (int b = 0; b < bk; b++) {
                    __m256i ac00 = _mm256_set1_epi32(-8 * (int32_t)a0[b].sigma), ac01 = _mm256_set1_epi32(-8 * (int32_t)a1[b].sigma);
                    __m256i ac02 = _mm256_set1_epi32(-8 * (int32_t)a2[b].sigma), ac03 = _mm256_set1_epi32(-8 * (int32_t)a3[b].sigma);
                    __m256i ac10 = ac00, ac11 = ac01, ac12 = ac02, ac13 = ac03;
                    const uint8_t *u0 = u_qs0[b], *u1 = u_qs1[b];
                    for (int c = 0; c < 4; c++) {
                        __m256i q0 = _mm256_set1_epi32(load_i32(a0[b].qs + c * 4));
                        __m256i q1 = _mm256_set1_epi32(load_i32(a1[b].qs + c * 4));
                        __m256i q2 = _mm256_set1_epi32(load_i32(a2[b].qs + c * 4));
                        __m256i q3 = _mm256_set1_epi32(load_i32(a3[b].qs + c * 4));
                        __m256i lo0 = _mm256_load_si256((const __m256i *)(u0 + c * 64));
                        __m256i lo1 = _mm256_load_si256((const __m256i *)(u1 + c * 64));
                        ac00 = DP8(ac00, lo0, q0); ac01 = DP8(ac01, lo0, q1); ac02 = DP8(ac02, lo0, q2); ac03 = DP8(ac03, lo0, q3);
                        ac10 = DP8(ac10, lo1, q0); ac11 = DP8(ac11, lo1, q1); ac12 = DP8(ac12, lo1, q2); ac13 = DP8(ac13, lo1, q3);
                        q0 = _mm256_set1_epi32(load_i32(a0[b].qs + 16 + c * 4));
                        q1 = _mm256_set1_epi32(load_i32(a1[b].qs + 16 + c * 4));
                        q2 = _mm256_set1_epi32(load_i32(a2[b].qs + 16 + c * 4));
                        q3 = _mm256_set1_epi32(load_i32(a3[b].qs + 16 + c * 4));
                        __m256i hi0 = _mm256_load_si256((const __m256i *)(u0 + c * 64 + 32));
                        __m256i hi1 = _mm256_load_si256((const __m256i *)(u1 + c * 64 + 32));
                        ac00 = DP8(ac00, hi0, q0); ac01 = DP8(ac01, hi0, q1); ac02 = DP8(ac02, hi0, q2); ac03 = DP8(ac03, hi0, q3);
                        ac10 = DP8(ac10, hi1, q0); ac11 = DP8(ac11, hi1, q1); ac12 = DP8(ac12, hi1, q2); ac13 = DP8(ac13, hi1, q3);
                    }
                    __m256 ws0 = _mm256_load_ps(u_d0[b]), ws1 = _mm256_load_ps(u_d1[b]);
                    __m256 da0 = _mm256_set1_ps(a0[b].d), da1 = _mm256_set1_ps(a1[b].d);
                    __m256 da2 = _mm256_set1_ps(a2[b].d), da3 = _mm256_set1_ps(a3[b].d);
                    _mm256_store_ps(sum[t + 0],     _mm256_fmadd_ps(_mm256_cvtepi32_ps(ac00), _mm256_mul_ps(ws0, da0), _mm256_load_ps(sum[t + 0])));
                    _mm256_store_ps(sum[t + 0] + 8, _mm256_fmadd_ps(_mm256_cvtepi32_ps(ac10), _mm256_mul_ps(ws1, da0), _mm256_load_ps(sum[t + 0] + 8)));
                    _mm256_store_ps(sum[t + 1],     _mm256_fmadd_ps(_mm256_cvtepi32_ps(ac01), _mm256_mul_ps(ws0, da1), _mm256_load_ps(sum[t + 1])));
                    _mm256_store_ps(sum[t + 1] + 8, _mm256_fmadd_ps(_mm256_cvtepi32_ps(ac11), _mm256_mul_ps(ws1, da1), _mm256_load_ps(sum[t + 1] + 8)));
                    _mm256_store_ps(sum[t + 2],     _mm256_fmadd_ps(_mm256_cvtepi32_ps(ac02), _mm256_mul_ps(ws0, da2), _mm256_load_ps(sum[t + 2])));
                    _mm256_store_ps(sum[t + 2] + 8, _mm256_fmadd_ps(_mm256_cvtepi32_ps(ac12), _mm256_mul_ps(ws1, da2), _mm256_load_ps(sum[t + 2] + 8)));
                    _mm256_store_ps(sum[t + 3],     _mm256_fmadd_ps(_mm256_cvtepi32_ps(ac03), _mm256_mul_ps(ws0, da3), _mm256_load_ps(sum[t + 3])));
                    _mm256_store_ps(sum[t + 3] + 8, _mm256_fmadd_ps(_mm256_cvtepi32_ps(ac13), _mm256_mul_ps(ws1, da3), _mm256_load_ps(sum[t + 3] + 8)));
                }
            }
            for (; t < nbt; t++) {
                __m256 s0 = _mm256_load_ps(sum[t]), s1 = _mm256_load_ps(sum[t] + 8);
                const block_q8 *a0 = ab + (size_t)t * astride + b0;
                for (int b = 0; b < bk; b++) {
                    __m256i ac0l = _mm256_set1_epi32(-8 * (int32_t)a0[b].sigma), ac0h = _mm256_setzero_si256();
                    __m256i ac1l = ac0l,                                          ac1h = _mm256_setzero_si256();
                    const uint8_t *u0 = u_qs0[b], *u1 = u_qs1[b];
                    for (int c = 0; c < 4; c++) {
                        __m256i ql = _mm256_set1_epi32(load_i32(a0[b].qs + c * 4));
                        __m256i qh = _mm256_set1_epi32(load_i32(a0[b].qs + 16 + c * 4));
                        ac0l = DP8(ac0l, _mm256_load_si256((const __m256i *)(u0 + c * 64)), ql);
                        ac0h = DP8(ac0h, _mm256_load_si256((const __m256i *)(u0 + c * 64 + 32)), qh);
                        ac1l = DP8(ac1l, _mm256_load_si256((const __m256i *)(u1 + c * 64)), ql);
                        ac1h = DP8(ac1h, _mm256_load_si256((const __m256i *)(u1 + c * 64 + 32)), qh);
                    }
                    __m256 da = _mm256_set1_ps(a0[b].d);
                    s0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_add_epi32(ac0l, ac0h)), _mm256_mul_ps(_mm256_load_ps(u_d0[b]), da), s0);
                    s1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_add_epi32(ac1l, ac1h)), _mm256_mul_ps(_mm256_load_ps(u_d1[b]), da), s1);
                }
                _mm256_store_ps(sum[t],     s0);
                _mm256_store_ps(sum[t] + 8, s1);
            }
        }
        for (int t = 0; t < nbt; t++) {
            float *yt = y + (size_t)(tb + t) * ldy;
            _mm256_storeu_ps(yt,     _mm256_load_ps(sum[t]));
            _mm256_storeu_ps(yt + 8, _mm256_load_ps(sum[t] + 8));
        }
    }
}

void gemm16_q4_0_vnni(int nb, const uint8_t *wqs0, const uint16_t *wd0,
                      const uint8_t *wqs1, const uint16_t *wd1,
                      const block_q8 *a, int astride, int ntok, float *y, int ldy) {
    if (ntok <= 6) {
        gemm8_q4_0_vnni(nb, wqs0, wd0, a, astride, ntok, y,     ldy, 0, 8);
        gemm8_q4_0_vnni(nb, wqs1, wd1, a, astride, ntok, y + 8, ldy, 0, 8);
        return;
    }
    gemm16_q4_0_vnni_large(nb, wqs0, wd0, wqs1, wd1, a, astride, ntok, y, ldy);
}
#else
void dot8_q4_0_vnni(int nb, const uint8_t *wqs, const uint16_t *wd, const block_q8 *a, float out[8]) {
    dot8_q4_0_avx2(nb, wqs, wd, a, out);
}
void dot16_q4_0_vnni(int nb, const uint8_t *wqs0, const uint16_t *wd0,
                     const uint8_t *wqs1, const uint16_t *wd1, const block_q8 *a, float out[16]) {
    dot16_q4_0_avx2(nb, wqs0, wd0, wqs1, wd1, a, out);
}
void dot8x4_q4_0_vnni(int nb, const uint8_t *wqs, const uint16_t *wd, const block_q8 *a, int astride, float out[4][8]) {
    dot8x4_q4_0_avx2(nb, wqs, wd, a, astride, out);
}
void gemm8_q4_0_vnni(int nb, const uint8_t *wqs, const uint16_t *wd,
                     const block_q8 *a, int astride, int ntok, float *y, int ldy, int r_off, int nout) {
    gemm8_q4_0_avx2(nb, wqs, wd, a, astride, ntok, y, ldy, r_off, nout);
}
void gemm16_q4_0_vnni(int nb, const uint8_t *wqs0, const uint16_t *wd0,
                      const uint8_t *wqs1, const uint16_t *wd1,
                      const block_q8 *a, int astride, int ntok, float *y, int ldy) {
    gemm16_q4_0_avx2(nb, wqs0, wd0, wqs1, wd1, a, astride, ntok, y, ldy);
}
#endif

dot8_q4_fn quant_pick_q4_kernel8(void) {
    const char *nm; dot_q4_fn f = quant_pick_q4_kernel(&nm);
    return f == dot_q4_0_ref ? dot8_q4_0_ref : f == dot_q4_0_avx2 ? dot8_q4_0_avx2 : dot8_q4_0_vnni;
}

dot16_q4_fn quant_pick_q4_kernel16(void) {
    const char *nm; dot_q4_fn f = quant_pick_q4_kernel(&nm);
    return f == dot_q4_0_ref ? dot16_q4_0_ref : f == dot_q4_0_avx2 ? dot16_q4_0_avx2 : dot16_q4_0_vnni;
}

dot8x4_q4_fn quant_pick_q4_kernel8x4(void) {
    const char *nm; dot_q4_fn f = quant_pick_q4_kernel(&nm);
    return f == dot_q4_0_ref ? dot8x4_q4_0_ref : f == dot_q4_0_avx2 ? dot8x4_q4_0_avx2 : dot8x4_q4_0_vnni;
}

gemm8_q4_fn quant_pick_q4_gemm8(void) {
    const char *nm; dot_q4_fn f = quant_pick_q4_kernel(&nm);
    return f == dot_q4_0_ref ? gemm8_q4_0_ref : f == dot_q4_0_avx2 ? gemm8_q4_0_avx2 : gemm8_q4_0_vnni;
}

gemm16_q4_fn quant_pick_q4_gemm16(void) {
    const char *nm; dot_q4_fn f = quant_pick_q4_kernel(&nm);
    return f == dot_q4_0_ref ? gemm16_q4_0_ref : f == dot_q4_0_avx2 ? gemm16_q4_0_avx2 : gemm16_q4_0_vnni;
}

dot_q4_fn quant_pick_q4_kernel(const char **name) {
    const char *env = getenv("LFMX_KERNEL");
    const char *n = "ref"; dot_q4_fn f = dot_q4_0_ref;
    if (quant_have_avx2()) { n = "avx2"; f = dot_q4_0_avx2; }
    if (quant_have_vnni()) { n = "vnni"; f = dot_q4_0_vnni; }
    if (env) {
        if (!strcmp(env, "ref")) { n = "ref"; f = dot_q4_0_ref; }
        else if (!strcmp(env, "avx2") && quant_have_avx2()) { n = "avx2"; f = dot_q4_0_avx2; }
        else if (!strcmp(env, "vnni") && quant_have_vnni()) { n = "vnni"; f = dot_q4_0_vnni; }
    }
    if (name) *name = n;
    return f;
}

/* ---------- f32 dot (fixed 4x8-lane accumulation order) ---------- */
float dot_f32(const float *a, const float *b, int n) {
#if defined(__AVX2__)
    __m256 s0 = _mm256_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
    int i = 0;
    for (; i + 32 <= n; i += 32) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i),      _mm256_loadu_ps(b + i),      s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8),  _mm256_loadu_ps(b + i + 8),  s1);
        s2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16), s2);
        s3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24), s3);
    }
    float r = hsum256(_mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3)));
    for (; i < n; i++) r = fmaf(a[i], b[i], r);
    return r;
#else
    float r = 0; for (int i = 0; i < n; i++) r = fmaf(a[i], b[i], r); return r;
#endif
}

void dot4_f32(int n, const float *w, int stride, const float *x, float out[4]) {
    const float *w0 = w, *w1 = w + stride, *w2 = w + 2 * stride, *w3 = w + 3 * stride;
#if defined(__AVX2__)
    __m256 a00 = _mm256_setzero_ps(), a01 = a00;
    __m256 a10 = a00, a11 = a00;
    __m256 a20 = a00, a21 = a00;
    __m256 a30 = a00, a31 = a00;
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        __m256 xv0 = _mm256_loadu_ps(x + i);
        __m256 xv1 = _mm256_loadu_ps(x + i + 8);
        a00 = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + i),     xv0, a00);
        a10 = _mm256_fmadd_ps(_mm256_loadu_ps(w1 + i),     xv0, a10);
        a20 = _mm256_fmadd_ps(_mm256_loadu_ps(w2 + i),     xv0, a20);
        a30 = _mm256_fmadd_ps(_mm256_loadu_ps(w3 + i),     xv0, a30);
        a01 = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + i + 8), xv1, a01);
        a11 = _mm256_fmadd_ps(_mm256_loadu_ps(w1 + i + 8), xv1, a11);
        a21 = _mm256_fmadd_ps(_mm256_loadu_ps(w2 + i + 8), xv1, a21);
        a31 = _mm256_fmadd_ps(_mm256_loadu_ps(w3 + i + 8), xv1, a31);
    }
    for (; i + 8 <= n; i += 8) {
        __m256 xv = _mm256_loadu_ps(x + i);
        a00 = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + i), xv, a00);
        a10 = _mm256_fmadd_ps(_mm256_loadu_ps(w1 + i), xv, a10);
        a20 = _mm256_fmadd_ps(_mm256_loadu_ps(w2 + i), xv, a20);
        a30 = _mm256_fmadd_ps(_mm256_loadu_ps(w3 + i), xv, a30);
    }
    out[0] = hsum256(_mm256_add_ps(a00, a01));
    out[1] = hsum256(_mm256_add_ps(a10, a11));
    out[2] = hsum256(_mm256_add_ps(a20, a21));
    out[3] = hsum256(_mm256_add_ps(a30, a31));
    for (; i < n; i++) {
        float xv = x[i];
        out[0] = fmaf(w0[i], xv, out[0]);
        out[1] = fmaf(w1[i], xv, out[1]);
        out[2] = fmaf(w2[i], xv, out[2]);
        out[3] = fmaf(w3[i], xv, out[3]);
    }
#else
    out[0] = dot_f32(w0, x, n);
    out[1] = dot_f32(w1, x, n);
    out[2] = dot_f32(w2, x, n);
    out[3] = dot_f32(w3, x, n);
#endif
}

float dot_f16_f32(int n, const uint16_t *w, const float *x) {
#if defined(__AVX2__) && defined(__F16C__)
    __m256 s0 = _mm256_setzero_ps(), s1 = s0;
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        __m256 w0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w + i)));
        __m256 w1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w + i + 8)));
        s0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x + i), s0);
        s1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x + i + 8), s1);
    }
    float r = hsum256(_mm256_add_ps(s0, s1));
    for (; i < n; i++) r = fmaf(lf_f16_to_f32(w[i]), x[i], r);
    return r;
#else
    float r = 0; for (int i = 0; i < n; i++) r = fmaf(lf_f16_to_f32(w[i]), x[i], r); return r;
#endif
}

void dot4_f16_f32(int n, const uint16_t *w, int stride, const float *x, float out[4]) {
    const uint16_t *w0 = w, *w1 = w + stride, *w2 = w + 2 * stride, *w3 = w + 3 * stride;
#if defined(__AVX2__) && defined(__F16C__)
    __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 xv = _mm256_loadu_ps(x + i);
        a0 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w0 + i))), xv, a0);
        a1 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w1 + i))), xv, a1);
        a2 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w2 + i))), xv, a2);
        a3 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w3 + i))), xv, a3);
    }
    out[0] = hsum256(a0); out[1] = hsum256(a1); out[2] = hsum256(a2); out[3] = hsum256(a3);
    for (; i < n; i++) {
        float xv = x[i];
        out[0] = fmaf(lf_f16_to_f32(w0[i]), xv, out[0]);
        out[1] = fmaf(lf_f16_to_f32(w1[i]), xv, out[1]);
        out[2] = fmaf(lf_f16_to_f32(w2[i]), xv, out[2]);
        out[3] = fmaf(lf_f16_to_f32(w3[i]), xv, out[3]);
    }
#else
    out[0] = dot_f16_f32(n, w0, x);
    out[1] = dot_f16_f32(n, w1, x);
    out[2] = dot_f16_f32(n, w2, x);
    out[3] = dot_f16_f32(n, w3, x);
#endif
}

#if defined(__AVX2__)
static inline __m256 q4_block_dot_f32(const block_q4_0 *wb, __m256 x0, __m256 x1, __m256 x2, __m256 x3) {
    __m128i raw = _mm_loadu_si128((const __m128i *)wb->qs);
    __m128i m = _mm_set1_epi8(15), b8 = _mm_set1_epi8(8);
    __m128i lo = _mm_sub_epi8(_mm_and_si128(raw, m), b8);
    __m128i hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), m), b8);
    __m256 q0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo));
    __m256 q1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_bsrli_si128(lo, 8)));
    __m256 q2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi));
    __m256 q3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_bsrli_si128(hi, 8)));
    __m256 s = _mm256_add_ps(_mm256_fmadd_ps(q0, x0, _mm256_mul_ps(q1, x1)),
                             _mm256_fmadd_ps(q2, x2, _mm256_mul_ps(q3, x3)));
    return _mm256_mul_ps(s, _mm256_set1_ps(lf_f16_to_f32(wb->d)));
}
#endif

float dot_q4_0_f32(int nb, const block_q4_0 *w, const float *a) {
#if defined(__AVX2__)
    __m256 acc = _mm256_setzero_ps();
    for (int b = 0; b < nb; b++) {
        const float *x = a + (size_t)b * QK;
        acc = _mm256_add_ps(acc, q4_block_dot_f32(&w[b], _mm256_loadu_ps(x), _mm256_loadu_ps(x + 8),
                                                  _mm256_loadu_ps(x + 16), _mm256_loadu_ps(x + 24)));
    }
    return hsum256(acc);
#else
    float acc = 0.0f;
    for (int b = 0; b < nb; b++) {
        float d = lf_f16_to_f32(w[b].d), s = 0.0f;
        const float *x = a + (size_t)b * QK;
        for (int j = 0; j < 16; j++) {
            s = fmaf((float)((w[b].qs[j] & 15) - 8), x[j], s);
            s = fmaf((float)((w[b].qs[j] >> 4) - 8), x[j + 16], s);
        }
        acc = fmaf(s, d, acc);
    }
    return acc;
#endif
}

void dot4_q4_0_f32(int nb, const block_q4_0 *w, int stride, const float *a, float out[4]) {
#if defined(__AVX2__)
    __m256 acc0 = _mm256_setzero_ps(), acc1 = acc0, acc2 = acc0, acc3 = acc0;
    const block_q4_0 *w0 = w, *w1 = w + stride, *w2 = w + 2 * (size_t)stride, *w3 = w + 3 * (size_t)stride;
    for (int b = 0; b < nb; b++) {
        const float *x = a + (size_t)b * QK;
        __m256 x0 = _mm256_loadu_ps(x), x1 = _mm256_loadu_ps(x + 8), x2 = _mm256_loadu_ps(x + 16), x3 = _mm256_loadu_ps(x + 24);
        _mm_prefetch((const char *)(w0 + b + Q4_PF_BLOCKS), _MM_HINT_T0);
        _mm_prefetch((const char *)(w1 + b + Q4_PF_BLOCKS), _MM_HINT_T0);
        _mm_prefetch((const char *)(w2 + b + Q4_PF_BLOCKS), _MM_HINT_T0);
        _mm_prefetch((const char *)(w3 + b + Q4_PF_BLOCKS), _MM_HINT_T0);
        acc0 = _mm256_add_ps(acc0, q4_block_dot_f32(&w0[b], x0, x1, x2, x3));
        acc1 = _mm256_add_ps(acc1, q4_block_dot_f32(&w1[b], x0, x1, x2, x3));
        acc2 = _mm256_add_ps(acc2, q4_block_dot_f32(&w2[b], x0, x1, x2, x3));
        acc3 = _mm256_add_ps(acc3, q4_block_dot_f32(&w3[b], x0, x1, x2, x3));
    }
    out[0] = hsum256(acc0); out[1] = hsum256(acc1); out[2] = hsum256(acc2); out[3] = hsum256(acc3);
#else
    for (int r = 0; r < 4; r++) out[r] = dot_q4_0_f32(nb, w + (size_t)r * stride, a);
#endif
}

/* ---------- Q6_K x Q8_K ---------- */
void quantize_q8K(const float *x, block_q8K *y, int n) {
    for (int b = 0; b < n / 256; b++) {
        const float *p = x + b * 256;
#if defined(__AVX2__)
        const __m256 mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
        __m256 m = _mm256_setzero_ps();
        for (int j = 0; j < 256; j += 32) {
            __m256 m01 = _mm256_max_ps(_mm256_and_ps(_mm256_loadu_ps(p + j), mask),
                                       _mm256_and_ps(_mm256_loadu_ps(p + j + 8), mask));
            __m256 m23 = _mm256_max_ps(_mm256_and_ps(_mm256_loadu_ps(p + j + 16), mask),
                                       _mm256_and_ps(_mm256_loadu_ps(p + j + 24), mask));
            m = _mm256_max_ps(m, _mm256_max_ps(m01, m23));
        }
        float amax = _mm_cvtss_f32(_mm_max_ss(
            _mm_max_ps(_mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1)),
                       _mm_movehl_ps(_mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1)),
                                     _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1)))),
            _mm_shuffle_ps(_mm_max_ps(_mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1)),
                                      _mm_movehl_ps(_mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1)),
                                                    _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1)))),
                           _mm_max_ps(_mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1)),
                                      _mm_movehl_ps(_mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1)),
                                                    _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1)))), 1)));
        float d = amax / 127.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
        y[b].d = d;
        __m256 vid = _mm256_set1_ps(id);
        for (int g = 0; g < 8; g++) {
            const float *pg = p + g * 32;
            __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(pg), vid));
            __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(pg + 8), vid));
            __m256i i2 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(pg + 16), vid));
            __m256i i3 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(pg + 24), vid));
            __m256i s0 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8);
            __m256i s1 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i2, i3), 0xD8);
            _mm256_storeu_si256((__m256i *)(y[b].qs + g * 32), _mm256_permute4x64_epi64(_mm256_packs_epi16(s0, s1), 0xD8));
            __m128i lo16 = _mm256_castsi256_si128(s0), hi16 = _mm256_extracti128_si256(s0, 1);
            __m128i sum0 = _mm_madd_epi16(_mm_add_epi16(lo16, hi16), _mm_set1_epi16(1));
            sum0 = _mm_add_epi32(sum0, _mm_shuffle_epi32(sum0, 0x4E));
            sum0 = _mm_add_epi32(sum0, _mm_shuffle_epi32(sum0, 0xB1));
            y[b].bsums[2 * g] = (int16_t)_mm_cvtsi128_si32(sum0);
            __m128i lo16b = _mm256_castsi256_si128(s1), hi16b = _mm256_extracti128_si256(s1, 1);
            __m128i sum1 = _mm_madd_epi16(_mm_add_epi16(lo16b, hi16b), _mm_set1_epi16(1));
            sum1 = _mm_add_epi32(sum1, _mm_shuffle_epi32(sum1, 0x4E));
            sum1 = _mm_add_epi32(sum1, _mm_shuffle_epi32(sum1, 0xB1));
            y[b].bsums[2 * g + 1] = (int16_t)_mm_cvtsi128_si32(sum1);
        }
#else
        float amax = 0;
        for (int j = 0; j < 256; j++) { float a = fabsf(p[j]); if (a > amax) amax = a; }
        float d = amax / 127.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
        y[b].d = d;
        for (int j = 0; j < 256; j++) y[b].qs[j] = (int8_t)lrintf(p[j] * id);
        for (int g = 0; g < 16; g++) { int s = 0; for (int j = 0; j < 16; j++) s += y[b].qs[g * 16 + j]; y[b].bsums[g] = (int16_t)s; }
#endif
    }
}

float dot_q6_K_q8K_ref(int nb, const block_q6_K *w, const block_q8K *a) {
    float acc = 0.0f;
    for (int b = 0; b < nb; b++) {
        int total = 0;
        for (int h = 0; h < 2; h++)
            for (int sub = 0; sub < 4; sub++)
                for (int l = 0; l < 32; l++) {
                    const uint8_t ql = w[b].ql[64 * h + l + (sub & 1) * 32], qh = w[b].qh[32 * h + l];
                    int q = ((sub < 2 ? (ql & 15) : (ql >> 4)) | (((qh >> (2 * sub)) & 3) << 4)) - 32;
                    total += (int)w[b].sc[8 * h + 2 * sub + l / 16] * q * (int)a[b].qs[128 * h + 32 * sub + l];
                }
        acc += lf_f16_to_f32(w[b].d) * a[b].d * (float)total;
    }
    return acc;
}

#if defined(__AVX2__)
static inline int hsum_epi32(__m256i v) {
    __m128i t = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    t = _mm_add_epi32(t, _mm_shuffle_epi32(t, 0x4E));
    t = _mm_add_epi32(t, _mm_shuffle_epi32(t, 0xB1));
    return _mm_cvtsi128_si32(t);
}
#if defined(__AVXVNNI__)
#define DPW16(acc, a16, b16) _mm256_dpwssd_avx_epi32((acc), (a16), (b16))
#elif defined(__AVX512VNNI__) && defined(__AVX512VL__)
#define DPW16(acc, a16, b16) _mm256_dpwssd_epi32((acc), (a16), (b16))
#else
#define DPW16(acc, a16, b16) _mm256_add_epi32((acc), _mm256_madd_epi16((a16), (b16)))
#endif

static inline int q6k_block_int32(const block_q6_K *wb, __m256i bsums,
                                  __m256i q8_00, __m256i q8_01, __m256i q8_02, __m256i q8_03,
                                  __m256i q8_10, __m256i q8_11, __m256i q8_12, __m256i q8_13,
                                  __m256i m4, __m256i m3) {
    __m256i sc16 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)wb->sc));
    int off = hsum_epi32(_mm256_madd_epi16(bsums, sc16));
    __m256i sumi = _mm256_setzero_si256();
    const int8_t *sc = wb->sc;
    {
        __m256i QL0 = _mm256_loadu_si256((const __m256i *)(wb->ql));
        __m256i QL1 = _mm256_loadu_si256((const __m256i *)(wb->ql + 32));
        __m256i QH  = _mm256_loadu_si256((const __m256i *)(wb->qh));
        __m256i v0 = _mm256_or_si256(_mm256_and_si256(QL0, m4), _mm256_slli_epi16(_mm256_and_si256(QH, m3), 4));
        __m256i v1 = _mm256_or_si256(_mm256_and_si256(QL1, m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(QH, 2), m3), 4));
        __m256i v2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(QL0, 4), m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(QH, 4), m3), 4));
        __m256i v3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(QL1, 4), m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(QH, 6), m3), 4));
        sumi = DPW16(sumi, _mm256_maddubs_epi16(v0, q8_00), _mm256_set_m128i(_mm_set1_epi16(sc[1]), _mm_set1_epi16(sc[0])));
        sumi = DPW16(sumi, _mm256_maddubs_epi16(v1, q8_01), _mm256_set_m128i(_mm_set1_epi16(sc[3]), _mm_set1_epi16(sc[2])));
        sumi = DPW16(sumi, _mm256_maddubs_epi16(v2, q8_02), _mm256_set_m128i(_mm_set1_epi16(sc[5]), _mm_set1_epi16(sc[4])));
        sumi = DPW16(sumi, _mm256_maddubs_epi16(v3, q8_03), _mm256_set_m128i(_mm_set1_epi16(sc[7]), _mm_set1_epi16(sc[6])));
    }
    {
        __m256i QL0 = _mm256_loadu_si256((const __m256i *)(wb->ql + 64));
        __m256i QL1 = _mm256_loadu_si256((const __m256i *)(wb->ql + 96));
        __m256i QH  = _mm256_loadu_si256((const __m256i *)(wb->qh + 32));
        __m256i v0 = _mm256_or_si256(_mm256_and_si256(QL0, m4), _mm256_slli_epi16(_mm256_and_si256(QH, m3), 4));
        __m256i v1 = _mm256_or_si256(_mm256_and_si256(QL1, m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(QH, 2), m3), 4));
        __m256i v2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(QL0, 4), m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(QH, 4), m3), 4));
        __m256i v3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(QL1, 4), m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(QH, 6), m3), 4));
        sumi = DPW16(sumi, _mm256_maddubs_epi16(v0, q8_10), _mm256_set_m128i(_mm_set1_epi16(sc[9]),  _mm_set1_epi16(sc[8])));
        sumi = DPW16(sumi, _mm256_maddubs_epi16(v1, q8_11), _mm256_set_m128i(_mm_set1_epi16(sc[11]), _mm_set1_epi16(sc[10])));
        sumi = DPW16(sumi, _mm256_maddubs_epi16(v2, q8_12), _mm256_set_m128i(_mm_set1_epi16(sc[13]), _mm_set1_epi16(sc[12])));
        sumi = DPW16(sumi, _mm256_maddubs_epi16(v3, q8_13), _mm256_set_m128i(_mm_set1_epi16(sc[15]), _mm_set1_epi16(sc[14])));
    }
    return hsum_epi32(sumi) - 32 * off;
}

float dot_q6_K_q8K(int nb, const block_q6_K *w, const block_q8K *a) {
    const __m256i m4 = _mm256_set1_epi8(15), m3 = _mm256_set1_epi8(3);
    const __m256i sh0 = _mm256_set_m128i(_mm_set1_epi16(0x0302), _mm_set1_epi16(0x0100));
    const __m256i sh1 = _mm256_set_m128i(_mm_set1_epi16(0x0706), _mm_set1_epi16(0x0504));
    const __m256i sh2 = _mm256_set_m128i(_mm_set1_epi16(0x0b0a), _mm_set1_epi16(0x0908));
    const __m256i sh3 = _mm256_set_m128i(_mm_set1_epi16(0x0f0e), _mm_set1_epi16(0x0d0c));
    float acc = 0.0f;
    for (int b = 0; b < nb; b++) {
        _mm_prefetch((const char *)(w + b + 3), _MM_HINT_T0);
        _mm_prefetch((const char *)(w + b + 3) + 64, _MM_HINT_T0);
        _mm_prefetch((const char *)(w + b + 3) + 128, _MM_HINT_T0);
        _mm_prefetch((const char *)(w + b + 3) + 192, _MM_HINT_T0);
        const uint8_t *ql = w[b].ql, *qh = w[b].qh;
        const int8_t *q8 = a[b].qs;
        __m256i sc16 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)w[b].sc));
        int off = hsum_epi32(_mm256_madd_epi16(_mm256_loadu_si256((const __m256i *)a[b].bsums), sc16));
        __m256i sumi0 = _mm256_setzero_si256(), sumi1 = _mm256_setzero_si256();
        for (int h = 0; h < 2; h++) {
            __m256i sh = _mm256_broadcastsi128_si256(h ? _mm256_extracti128_si256(sc16, 1) : _mm256_castsi256_si128(sc16));
            __m256i QL0 = _mm256_loadu_si256((const __m256i *)(ql + 64 * h));
            __m256i QL1 = _mm256_loadu_si256((const __m256i *)(ql + 64 * h + 32));
            __m256i QH  = _mm256_loadu_si256((const __m256i *)(qh + 32 * h));
            __m256i v0 = _mm256_or_si256(_mm256_and_si256(QL0, m4), _mm256_slli_epi16(_mm256_and_si256(QH, m3), 4));
            __m256i v1 = _mm256_or_si256(_mm256_and_si256(QL1, m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(QH, 2), m3), 4));
            __m256i v2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(QL0, 4), m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(QH, 4), m3), 4));
            __m256i v3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(QL1, 4), m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(QH, 6), m3), 4));
            const int8_t *qh8 = q8 + 128 * h;
            sumi0 = DPW16(sumi0, _mm256_maddubs_epi16(v0, _mm256_loadu_si256((const __m256i *)(qh8 + 0))),  _mm256_shuffle_epi8(sh, sh0));
            sumi1 = DPW16(sumi1, _mm256_maddubs_epi16(v1, _mm256_loadu_si256((const __m256i *)(qh8 + 32))), _mm256_shuffle_epi8(sh, sh1));
            sumi0 = DPW16(sumi0, _mm256_maddubs_epi16(v2, _mm256_loadu_si256((const __m256i *)(qh8 + 64))), _mm256_shuffle_epi8(sh, sh2));
            sumi1 = DPW16(sumi1, _mm256_maddubs_epi16(v3, _mm256_loadu_si256((const __m256i *)(qh8 + 96))), _mm256_shuffle_epi8(sh, sh3));
        }
        int total = hsum_epi32(_mm256_add_epi32(sumi0, sumi1)) - 32 * off;
        acc += lf_f16_to_f32(w[b].d) * a[b].d * (float)total;
    }
    return acc;
}

void dot4_q6_K_q8K(int nb, const block_q6_K *w, int stride, const block_q8K *a, float out[4]) {
    const __m256i m4 = _mm256_set1_epi8(15), m3 = _mm256_set1_epi8(3);
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    const block_q6_K *w0 = w, *w1 = w + stride, *w2 = w + 2 * (size_t)stride, *w3 = w + 3 * (size_t)stride;
    for (int b = 0; b < nb; b++) {
        _mm_prefetch((const char *)(w0 + b + 3), _MM_HINT_T0); _mm_prefetch((const char *)(w0 + b + 3) + 128, _MM_HINT_T0);
        _mm_prefetch((const char *)(w1 + b + 3), _MM_HINT_T0); _mm_prefetch((const char *)(w1 + b + 3) + 128, _MM_HINT_T0);
        _mm_prefetch((const char *)(w2 + b + 3), _MM_HINT_T0); _mm_prefetch((const char *)(w2 + b + 3) + 128, _MM_HINT_T0);
        _mm_prefetch((const char *)(w3 + b + 3), _MM_HINT_T0); _mm_prefetch((const char *)(w3 + b + 3) + 128, _MM_HINT_T0);
        const int8_t *q8 = a[b].qs;
        __m256i bs    = _mm256_loadu_si256((const __m256i *)a[b].bsums);
        __m256i q8_00 = _mm256_loadu_si256((const __m256i *)(q8)),       q8_01 = _mm256_loadu_si256((const __m256i *)(q8 + 32));
        __m256i q8_02 = _mm256_loadu_si256((const __m256i *)(q8 + 64)),  q8_03 = _mm256_loadu_si256((const __m256i *)(q8 + 96));
        __m256i q8_10 = _mm256_loadu_si256((const __m256i *)(q8 + 128)), q8_11 = _mm256_loadu_si256((const __m256i *)(q8 + 160));
        __m256i q8_12 = _mm256_loadu_si256((const __m256i *)(q8 + 192)), q8_13 = _mm256_loadu_si256((const __m256i *)(q8 + 224));
        float da = a[b].d;
        int t0 = q6k_block_int32(&w0[b], bs, q8_00, q8_01, q8_02, q8_03, q8_10, q8_11, q8_12, q8_13, m4, m3);
        int t1 = q6k_block_int32(&w1[b], bs, q8_00, q8_01, q8_02, q8_03, q8_10, q8_11, q8_12, q8_13, m4, m3);
        int t2 = q6k_block_int32(&w2[b], bs, q8_00, q8_01, q8_02, q8_03, q8_10, q8_11, q8_12, q8_13, m4, m3);
        int t3 = q6k_block_int32(&w3[b], bs, q8_00, q8_01, q8_02, q8_03, q8_10, q8_11, q8_12, q8_13, m4, m3);
        acc0 += lf_f16_to_f32(w0[b].d) * da * (float)t0;
        acc1 += lf_f16_to_f32(w1[b].d) * da * (float)t1;
        acc2 += lf_f16_to_f32(w2[b].d) * da * (float)t2;
        acc3 += lf_f16_to_f32(w3[b].d) * da * (float)t3;
    }
    out[0] = acc0; out[1] = acc1; out[2] = acc2; out[3] = acc3;
}
#else
float dot_q6_K_q8K(int nb, const block_q6_K *w, const block_q8K *a) { return dot_q6_K_q8K_ref(nb, w, a); }
void dot4_q6_K_q8K(int nb, const block_q6_K *w, int stride, const block_q8K *a, float out[4]) {
    for (int r = 0; r < 4; r++) out[r] = dot_q6_K_q8K_ref(nb, w + (size_t)r * stride, a);
}
#endif

/* ---------- Q8_0 weights x Q8 activations ---------- */
#if !defined(__AVX2__)
static float dot_q8_0_q8_ref(int nb, const block_q8_0 *w, const block_q8 *a) {
    float acc = 0.0f;
    for (int b = 0; b < nb; b++) {
        int s = 0;
        for (int i = 0; i < QK; i++) s += (int)w[b].qs[i] * (int)a[b].qs[i];
        acc += lf_f16_to_f32(w[b].d) * a[b].d * (float)s;
    }
    return acc;
}
#endif
#if defined(__AVX2__)
float dot_q8_0_q8(int nb, const block_q8_0 *w, const block_q8 *a) {
    float acc = 0.0f;
    for (int b = 0; b < nb; b++) {
        __m256i w0 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)w[b].qs));
        __m256i w1 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(w[b].qs + 16)));
        __m256i a0 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)a[b].qs));
        __m256i a1 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(a[b].qs + 16)));
        __m256i sum = _mm256_add_epi32(_mm256_madd_epi16(w0, a0), _mm256_madd_epi16(w1, a1));
        acc += lf_f16_to_f32(w[b].d) * a[b].d * (float)hsum_epi32(sum);
    }
    return acc;
}
void dot4_q8_0_q8(int nb, const block_q8_0 *w, int stride, const block_q8 *a, float out[4]) {
    const block_q8_0 *w0 = w, *w1 = w + stride, *w2 = w + 2 * (size_t)stride, *w3 = w + 3 * (size_t)stride;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int b = 0; b < nb; b++) {
        __m256i a0 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)a[b].qs));
        __m256i a1 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(a[b].qs + 16)));
        float da = a[b].d;
        __m256i s0 = _mm256_add_epi32(
            _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)w0[b].qs)), a0),
            _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(w0[b].qs + 16))), a1));
        __m256i s1 = _mm256_add_epi32(
            _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)w1[b].qs)), a0),
            _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(w1[b].qs + 16))), a1));
        __m256i s2 = _mm256_add_epi32(
            _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)w2[b].qs)), a0),
            _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(w2[b].qs + 16))), a1));
        __m256i s3 = _mm256_add_epi32(
            _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)w3[b].qs)), a0),
            _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(w3[b].qs + 16))), a1));
        acc0 += lf_f16_to_f32(w0[b].d) * da * (float)hsum_epi32(s0);
        acc1 += lf_f16_to_f32(w1[b].d) * da * (float)hsum_epi32(s1);
        acc2 += lf_f16_to_f32(w2[b].d) * da * (float)hsum_epi32(s2);
        acc3 += lf_f16_to_f32(w3[b].d) * da * (float)hsum_epi32(s3);
    }
    out[0] = acc0; out[1] = acc1; out[2] = acc2; out[3] = acc3;
}
#else
float dot_q8_0_q8(int nb, const block_q8_0 *w, const block_q8 *a) { return dot_q8_0_q8_ref(nb, w, a); }
void dot4_q8_0_q8(int nb, const block_q8_0 *w, int stride, const block_q8 *a, float out[4]) {
    for (int r = 0; r < 4; r++) out[r] = dot_q8_0_q8_ref(nb, w + (size_t)r * stride, a);
}
#endif

static inline float bf16_to_f32(uint16_t x) {
    uint32_t u = (uint32_t)x << 16;
    float v;
    memcpy(&v, &u, 4);
    return v;
}

#if defined(__AVX2__)
static inline __m256 bf16x8_to_f32(const uint16_t *p) {
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)p)), 16));
}
#endif

float dot_bf16_f32(int n, const uint16_t *w, const float *x) {
#if defined(__AVX2__)
    __m256 s0 = _mm256_setzero_ps(), s1 = s0;
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        s0 = _mm256_fmadd_ps(bf16x8_to_f32(w + i), _mm256_loadu_ps(x + i), s0);
        s1 = _mm256_fmadd_ps(bf16x8_to_f32(w + i + 8), _mm256_loadu_ps(x + i + 8), s1);
    }
    float r = hsum256(_mm256_add_ps(s0, s1));
    for (; i < n; i++) r = fmaf(bf16_to_f32(w[i]), x[i], r);
    return r;
#else
    float r = 0.0f;
    for (int i = 0; i < n; i++) r = fmaf(bf16_to_f32(w[i]), x[i], r);
    return r;
#endif
}

void dot4_bf16_f32(int n, const uint16_t *w, int stride, const float *x, float out[4]) {
    const uint16_t *w0 = w, *w1 = w + stride, *w2 = w + 2 * stride, *w3 = w + 3 * stride;
#if defined(__AVX2__)
    __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 xv = _mm256_loadu_ps(x + i);
        a0 = _mm256_fmadd_ps(bf16x8_to_f32(w0 + i), xv, a0);
        a1 = _mm256_fmadd_ps(bf16x8_to_f32(w1 + i), xv, a1);
        a2 = _mm256_fmadd_ps(bf16x8_to_f32(w2 + i), xv, a2);
        a3 = _mm256_fmadd_ps(bf16x8_to_f32(w3 + i), xv, a3);
    }
    out[0] = hsum256(a0); out[1] = hsum256(a1); out[2] = hsum256(a2); out[3] = hsum256(a3);
    for (; i < n; i++) {
        float xv = x[i];
        out[0] = fmaf(bf16_to_f32(w0[i]), xv, out[0]);
        out[1] = fmaf(bf16_to_f32(w1[i]), xv, out[1]);
        out[2] = fmaf(bf16_to_f32(w2[i]), xv, out[2]);
        out[3] = fmaf(bf16_to_f32(w3[i]), xv, out[3]);
    }
#else
    out[0] = dot_bf16_f32(n, w0, x);
    out[1] = dot_bf16_f32(n, w1, x);
    out[2] = dot_bf16_f32(n, w2, x);
    out[3] = dot_bf16_f32(n, w3, x);
#endif
}

void dot8_bf16(int nb, const uint8_t *wqs, const uint16_t *wd, const block_q8 *a, float out[8]) {
    (void)wd;
    const uint16_t *w = (const uint16_t *)wqs;
    const size_t K = (size_t)nb * QK;
#if defined(__AVX2__)
    __m256 s0 = _mm256_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
    __m256 s4 = s0, s5 = s0, s6 = s0, s7 = s0;
    for (int b = 0; b < nb; b++) {
        __m256 da = _mm256_set1_ps(a[b].d);
        __m128i qlo = _mm_loadu_si128((const __m128i *)a[b].qs);
        __m128i qhi = _mm_loadu_si128((const __m128i *)(a[b].qs + 16));
        __m256 a0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(qlo)), da);
        __m256 a1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_bsrli_si128(qlo, 8))), da);
        __m256 a2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(qhi)), da);
        __m256 a3 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_bsrli_si128(qhi, 8))), da);
        const size_t off = (size_t)b * QK;
        #define BF16_ROW_ACC(r, sr) do { \
            const uint16_t *wr = w + (size_t)(r) * K + off; \
            sr = _mm256_fmadd_ps(bf16x8_to_f32(wr + 0),  a0, sr); \
            sr = _mm256_fmadd_ps(bf16x8_to_f32(wr + 8),  a1, sr); \
            sr = _mm256_fmadd_ps(bf16x8_to_f32(wr + 16), a2, sr); \
            sr = _mm256_fmadd_ps(bf16x8_to_f32(wr + 24), a3, sr); \
        } while (0)
        BF16_ROW_ACC(0, s0); BF16_ROW_ACC(1, s1); BF16_ROW_ACC(2, s2); BF16_ROW_ACC(3, s3);
        BF16_ROW_ACC(4, s4); BF16_ROW_ACC(5, s5); BF16_ROW_ACC(6, s6); BF16_ROW_ACC(7, s7);
        #undef BF16_ROW_ACC
    }
    out[0] = hsum256(s0); out[1] = hsum256(s1); out[2] = hsum256(s2); out[3] = hsum256(s3);
    out[4] = hsum256(s4); out[5] = hsum256(s5); out[6] = hsum256(s6); out[7] = hsum256(s7);
#else
    float s[8] = { 0 };
    for (int b = 0; b < nb; b++) {
        float da = a[b].d;
        const size_t off = (size_t)b * QK;
        for (int r = 0; r < 8; r++) {
            const uint16_t *wr = w + (size_t)r * K + off;
            float bd = 0.0f;
            for (int j = 0; j < QK; j++) bd = fmaf(bf16_to_f32(wr[j]), (float)a[b].qs[j], bd);
            s[r] = fmaf(da, bd, s[r]);
        }
    }
    for (int r = 0; r < 8; r++) out[r] = s[r];
#endif
}

void dot16_bf16(int nb, const uint8_t *wqs0, const uint16_t *wd0,
                const uint8_t *wqs1, const uint16_t *wd1, const block_q8 *a, float out[16]) {
    dot8_bf16(nb, wqs0, wd0, a, out);
    dot8_bf16(nb, wqs1, wd1, a, out + 8);
}

void gemm8_bf16(int nb, const uint8_t *wqs, const uint16_t *wd,
                const block_q8 *a, int astride, int ntok, float *y, int ldy, int r_off, int nout) {
    for (int t = 0; t < ntok; t++) {
        float o[8];
        dot8_bf16(nb, wqs, wd, a + (size_t)t * astride, o);
        memcpy(y + (size_t)t * ldy, o + r_off, (size_t)nout * sizeof(float));
    }
}

void gemm16_bf16(int nb, const uint8_t *wqs0, const uint16_t *wd0,
                 const uint8_t *wqs1, const uint16_t *wd1,
                 const block_q8 *a, int astride, int ntok, float *y, int ldy) {
    gemm8_bf16(nb, wqs0, wd0, a, astride, ntok, y, ldy, 0, 8);
    gemm8_bf16(nb, wqs1, wd1, a, astride, ntok, y + 8, ldy, 0, 8);
}

void dequant_row_q8_0(const block_q8_0 *x, float *y, int n) {
    int nb = n / QK;
    for (int b = 0; b < nb; b++) {
        float d = lf_f16_to_f32(x[b].d);
        for (int i = 0; i < QK; i++) y[b * QK + i] = (float)x[b].qs[i] * d;
    }
}

float dot_q8_0_f32(int nb, const block_q8_0 *w, const float *a) {
    float acc = 0.0f;
    for (int b = 0; b < nb; b++) {
        float d = lf_f16_to_f32(w[b].d), s = 0.0f;
        const float *ap = a + (size_t)b * QK;
        for (int i = 0; i < QK; i++) s += (float)w[b].qs[i] * ap[i];
        acc += d * s;
    }
    return acc;
}

void dot4_q8_0_f32(int nb, const block_q8_0 *w, int stride, const float *a, float out[4]) {
    for (int r = 0; r < 4; r++) out[r] = dot_q8_0_f32(nb, w + (size_t)r * stride, a);
}

void repack_q8_0(const block_q8_0 *w, int nb, int out, uint8_t *qs_dst, uint16_t *d_dst) {
    int ng = (out + 7) / 8;
    for (int g = 0; g < ng; g++) {
        uint8_t *gd_qs = qs_dst + (size_t)g * nb * 256;
        uint16_t *gd_d = d_dst + (size_t)g * nb * 8;
        for (int b = 0; b < nb; b++) {
            uint8_t *bd_qs = gd_qs + (size_t)b * 256;
            uint16_t *bd_d = gd_d + (size_t)b * 8;
            for (int r = 0; r < 8; r++) {
                int row = g * 8 + r;
                if (row < out) {
                    const block_q8_0 *blk = &w[(size_t)row * nb + b];
                    bd_d[r] = blk->d;
                    for (int c = 0; c < 8; c++)
                        memcpy(bd_qs + (c * 8 + r) * 4, blk->qs + c * 4, 4);
                } else {
                    bd_d[r] = 0;
                    for (int c = 0; c < 8; c++)
                        memset(bd_qs + (c * 8 + r) * 4, 0, 4);
                }
            }
        }
    }
}

static inline void pack_f16_16(uint32_t *dst, const float vals[16]) {
    for (int i = 0; i < 8; i++) {
        uint16_t h0 = lf_f32_to_f16(vals[2 * i + 0]);
        uint16_t h1 = lf_f32_to_f16(vals[2 * i + 1]);
        dst[i * 8] = (uint32_t)h0 | ((uint32_t)h1 << 16);
    }
}

void repack_q8_0_f16(const block_q8_0 *w, int nb, int rows, int row0, uint32_t *fp16_b_base) {
    int k_blocks = nb * 2;
    size_t b_block_stride = (size_t)k_blocks * 256;
    for (int r = 0; r < rows; r++) {
        int global_row = row0 + r;
        int b32 = global_row / 32;
        int sub_g = (global_row % 32) / 8;
        int lane = global_row % 8;
        uint32_t *dst = fp16_b_base + (size_t)b32 * b_block_stride + sub_g * 64 + lane;
        const block_q8_0 *row_w = w + (size_t)r * nb;
        for (int b = 0; b < nb; b++) {
            float d = lf_f16_to_f32(row_w[b].d);
            const int8_t *qs = row_w[b].qs;
            float tmp[16];
            for (int i = 0; i < 16; i++) tmp[i] = (float)qs[i] * d;
            pack_f16_16(dst + (size_t)(2 * b) * 256, tmp);
            for (int i = 0; i < 16; i++) tmp[i] = (float)qs[16 + i] * d;
            pack_f16_16(dst + (size_t)(2 * b + 1) * 256, tmp);
        }
    }
}

#if defined(__AVX2__) && (defined(__AVXVNNI__) || (defined(__AVX512VNNI__) && defined(__AVX512VL__)))
#if defined(__AVXVNNI__)
#define Q_DP8(acc, u, s) _mm256_dpbusd_avx_epi32((acc), (u), (s))
#else
#define Q_DP8(acc, u, s) _mm256_dpbusd_epi32((acc), (u), (s))
#endif
#define Q_HAVE_VNNI 1
#else
#define Q_HAVE_VNNI 0
#endif

#if defined(__AVX2__)
static inline __m256i q_dp_u8_i8(__m256i acc, __m256i u, __m256i s) {
#if Q_HAVE_VNNI
    return Q_DP8(acc, u, s);
#else
    return _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(u, s), _mm256_set1_epi16(1)));
#endif
}
#endif

void dot8_q8_0(int nb, const uint8_t *wqs, const uint16_t *wd, const block_q8 *a, float out[8]) {
#if defined(__AVX2__) && Q_HAVE_VNNI
    __m256 sum = _mm256_setzero_ps();
    const __m256i x80 = _mm256_set1_epi8((char)-128);
    for (int b = 0; b < nb; b++) {
        const uint8_t *qs = wqs + (size_t)b * 256;
        _mm_prefetch((const char *)(qs + RP_PF_BLK * 256), _MM_HINT_T0);
        _mm_prefetch((const char *)(qs + RP_PF_BLK * 256 + 64), _MM_HINT_T0);
        _mm_prefetch((const char *)(qs + RP_PF_BLK * 256 + 128), _MM_HINT_T0);
        _mm_prefetch((const char *)(qs + RP_PF_BLK * 256 + 192), _MM_HINT_T0);
        if ((b & 3) == 0) _mm_prefetch((const char *)(wd + (size_t)(b + RP_PF_BLK) * 8), _MM_HINT_T0);
        __m256i acc = _mm256_set1_epi32(-128 * (int32_t)a[b].sigma);
        for (int c = 0; c < 8; c++) {
            __m256i wu = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(qs + c * 32)), x80);
            acc = Q_DP8(acc, wu, _mm256_set1_epi32(load_i32(a[b].qs + c * 4)));
        }
        __m256 sc = _mm256_mul_ps(load_f16x8(wd + (size_t)b * 8), _mm256_set1_ps(a[b].d));
        sum = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc), sc, sum);
    }
    _mm256_storeu_ps(out, sum);
#else
    float s[8] = { 0 };
    for (int b = 0; b < nb; b++) {
        const uint8_t *bq = wqs + (size_t)b * 256;
        const uint16_t *bd = wd + (size_t)b * 8;
        float da = a[b].d;
        for (int r = 0; r < 8; r++) {
            int isum = 0;
            for (int c = 0; c < 8; c++) {
                const int8_t *wc = (const int8_t *)(bq + (c * 8 + r) * 4);
                const int8_t *ac = a[b].qs + c * 4;
                isum += (int)wc[0] * ac[0] + (int)wc[1] * ac[1] + (int)wc[2] * ac[2] + (int)wc[3] * ac[3];
            }
            s[r] += lf_f16_to_f32(bd[r]) * da * (float)isum;
        }
    }
    for (int r = 0; r < 8; r++) out[r] = s[r];
#endif
}

void dot16_q8_0(int nb, const uint8_t *wqs0, const uint16_t *wd0,
                const uint8_t *wqs1, const uint16_t *wd1, const block_q8 *a, float out[16]) {
#if defined(__AVX2__) && Q_HAVE_VNNI
    __m256 sum0 = _mm256_setzero_ps(), sum1 = _mm256_setzero_ps();
    const __m256i x80 = _mm256_set1_epi8((char)-128);
    for (int b = 0; b < nb; b++) {
        const uint8_t *qs0 = wqs0 + (size_t)b * 256, *qs1 = wqs1 + (size_t)b * 256;
        _mm_prefetch((const char *)(qs0 + RP_PF_BLK * 256), _MM_HINT_T0);
        _mm_prefetch((const char *)(qs1 + RP_PF_BLK * 256), _MM_HINT_T0);
        __m256i acc0 = _mm256_set1_epi32(-128 * (int32_t)a[b].sigma), acc1 = acc0;
        for (int c = 0; c < 8; c++) {
            __m256i qa = _mm256_set1_epi32(load_i32(a[b].qs + c * 4));
            acc0 = Q_DP8(acc0, _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(qs0 + c * 32)), x80), qa);
            acc1 = Q_DP8(acc1, _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(qs1 + c * 32)), x80), qa);
        }
        __m256 vda = _mm256_set1_ps(a[b].d);
        sum0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc0), _mm256_mul_ps(load_f16x8(wd0 + (size_t)b * 8), vda), sum0);
        sum1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc1), _mm256_mul_ps(load_f16x8(wd1 + (size_t)b * 8), vda), sum1);
    }
    _mm256_storeu_ps(out, sum0);
    _mm256_storeu_ps(out + 8, sum1);
#else
    dot8_q8_0(nb, wqs0, wd0, a, out);
    dot8_q8_0(nb, wqs1, wd1, a, out + 8);
#endif
}

void gemm8_q8_0(int nb, const uint8_t *wqs, const uint16_t *wd,
                const block_q8 *a, int astride, int ntok, float *y, int ldy, int r_off, int nout) {
#if defined(__AVX2__) && Q_HAVE_VNNI
    _Alignas(32) float sum[64][8];
    const __m256i x80 = _mm256_set1_epi8((char)-128);
    for (int tb = 0; tb < ntok; tb += 64) {
        int nbt = ntok - tb < 64 ? ntok - tb : 64;
        for (int t = 0; t < nbt; t++) _mm256_store_ps(sum[t], _mm256_setzero_ps());
        const block_q8 *ab = a + (size_t)tb * astride;
        for (int b = 0; b < nb; b++) {
            const uint8_t *qs = wqs + (size_t)b * 256;
            __m256 ws = load_f16x8(wd + (size_t)b * 8);
            __m256i w0 = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(qs + 0)), x80);
            __m256i w1 = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(qs + 32)), x80);
            __m256i w2 = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(qs + 64)), x80);
            __m256i w3 = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(qs + 96)), x80);
            __m256i w4 = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(qs + 128)), x80);
            __m256i w5 = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(qs + 160)), x80);
            __m256i w6 = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(qs + 192)), x80);
            __m256i w7 = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(qs + 224)), x80);
            for (int t = 0; t < nbt; t++) {
                const block_q8 *at = &ab[(size_t)t * astride + b];
                __m256i ac = _mm256_set1_epi32(-128 * (int32_t)at->sigma);
                ac = Q_DP8(ac, w0, _mm256_set1_epi32(load_i32(at->qs + 0)));
                ac = Q_DP8(ac, w1, _mm256_set1_epi32(load_i32(at->qs + 4)));
                ac = Q_DP8(ac, w2, _mm256_set1_epi32(load_i32(at->qs + 8)));
                ac = Q_DP8(ac, w3, _mm256_set1_epi32(load_i32(at->qs + 12)));
                ac = Q_DP8(ac, w4, _mm256_set1_epi32(load_i32(at->qs + 16)));
                ac = Q_DP8(ac, w5, _mm256_set1_epi32(load_i32(at->qs + 20)));
                ac = Q_DP8(ac, w6, _mm256_set1_epi32(load_i32(at->qs + 24)));
                ac = Q_DP8(ac, w7, _mm256_set1_epi32(load_i32(at->qs + 28)));
                __m256 s = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ac), _mm256_mul_ps(ws, _mm256_set1_ps(at->d)), _mm256_load_ps(sum[t]));
                _mm256_store_ps(sum[t], s);
            }
        }
        for (int t = 0; t < nbt; t++) memcpy(y + (size_t)(tb + t) * ldy, sum[t] + r_off, (size_t)nout * sizeof(float));
    }
#else
    for (int t = 0; t < ntok; t++) {
        float o[8];
        dot8_q8_0(nb, wqs, wd, a + (size_t)t * astride, o);
        memcpy(y + (size_t)t * ldy, o + r_off, (size_t)nout * sizeof(float));
    }
#endif
}

void gemm16_q8_0(int nb, const uint8_t *wqs0, const uint16_t *wd0,
                 const uint8_t *wqs1, const uint16_t *wd1,
                 const block_q8 *a, int astride, int ntok, float *y, int ldy) {
    gemm8_q8_0(nb, wqs0, wd0, a, astride, ntok, y, ldy, 0, 8);
    gemm8_q8_0(nb, wqs1, wd1, a, astride, ntok, y + 8, ldy, 0, 8);
}

/* ---------- Q4_1 weights (w = d * q + m) ---------- */
void repack_q4_1(const block_q4_1 *w, int nb, int out, uint8_t *qs_dst, uint16_t *d_dst) {
    int groups = (out + 7) / 8;
    for (int g = 0; g < groups; g++) {
        for (int b = 0; b < nb; b++) {
            uint8_t *qs = qs_dst + ((size_t)g * nb + b) * 128;
            uint16_t *d = d_dst + ((size_t)g * nb + b) * 16;
            for (int r = 0; r < 8; r++) {
                int row = g * 8 + r;
                if (row < out) {
                    const block_q4_1 *blk = &w[(size_t)row * nb + b];
                    d[r] = blk->d;
                    d[8 + r] = blk->m;
                    for (int c = 0; c < 4; c++)
                        memcpy(qs + c * 32 + r * 4, blk->qs + c * 4, 4);
                } else {
                    d[r] = 0; d[8 + r] = 0;
                    for (int c = 0; c < 4; c++)
                        memset(qs + c * 32 + r * 4, 0, 4);
                }
            }
        }
    }
}

void repack_q4_1_f16(const block_q4_1 *w, int nb, int rows, int row0, uint32_t *fp16_b_base) {
    int k_blocks = nb * 2;
    size_t b_block_stride = (size_t)k_blocks * 256;
    for (int r = 0; r < rows; r++) {
        int global_row = row0 + r;
        int b32 = global_row / 32, sub_g = (global_row % 32) / 8, lane = global_row % 8;
        uint32_t *dst = fp16_b_base + (size_t)b32 * b_block_stride + sub_g * 64 + lane;
        const block_q4_1 *row_w = w + (size_t)r * nb;
        for (int b = 0; b < nb; b++) {
            float d = lf_f16_to_f32(row_w[b].d), m = lf_f16_to_f32(row_w[b].m);
            const uint8_t *qs = row_w[b].qs;
            float tmp[16];
            for (int i = 0; i < 16; i++) tmp[i] = (float)(qs[i] & 15) * d + m;
            pack_f16_16(dst + (size_t)(2 * b) * 256, tmp);
            for (int i = 0; i < 16; i++) tmp[i] = (float)(qs[i] >> 4) * d + m;
            pack_f16_16(dst + (size_t)(2 * b + 1) * 256, tmp);
        }
    }
}

float dot_q4_1_f32(int nb, const block_q4_1 *w, const float *a) {
    float acc = 0.0f;
    for (int b = 0; b < nb; b++) {
        float d = lf_f16_to_f32(w[b].d), m = lf_f16_to_f32(w[b].m), sq = 0.0f, sa = 0.0f;
        const float *ap = a + (size_t)b * QK;
        for (int j = 0; j < 16; j++) {
            sq += (float)(w[b].qs[j] & 15) * ap[j] + (float)(w[b].qs[j] >> 4) * ap[j + 16];
            sa += ap[j] + ap[j + 16];
        }
        acc += d * sq + m * sa;
    }
    return acc;
}
void dot4_q4_1_f32(int nb, const block_q4_1 *w, int stride, const float *a, float out[4]) {
    for (int r = 0; r < 4; r++) out[r] = dot_q4_1_f32(nb, w + (size_t)r * stride, a);
}

void dot8_q4_1(int nb, const uint8_t *wqs, const uint16_t *wd, const block_q8 *a, float out[8]) {
#if defined(__AVX2__)
    __m256 sum = _mm256_setzero_ps();
    const __m256i m4 = _mm256_set1_epi8(15);
    for (int b = 0; b < nb; b++) {
        const uint8_t *qs = wqs + (size_t)b * 128;
        _mm_prefetch((const char *)(qs + RP_PF_BLK * 128), _MM_HINT_T0);
        _mm_prefetch((const char *)(qs + RP_PF_BLK * 128 + 64), _MM_HINT_T0);
        const int8_t *qa = a[b].qs;
        __m256i acc0 = _mm256_setzero_si256(), acc1 = _mm256_setzero_si256();
        for (int c = 0; c < 4; c++) {
            __m256i pk = _mm256_loadu_si256((const __m256i *)(qs + c * 32));
            acc0 = q_dp_u8_i8(acc0, _mm256_and_si256(pk, m4), _mm256_set1_epi32(load_i32(qa + c * 4)));
            acc1 = q_dp_u8_i8(acc1, _mm256_and_si256(_mm256_srli_epi16(pk, 4), m4), _mm256_set1_epi32(load_i32(qa + 16 + c * 4)));
        }
        __m256i acc = _mm256_add_epi32(acc0, acc1);
        float da = a[b].d;
        __m256 vd = _mm256_mul_ps(load_f16x8(wd + (size_t)b * 16), _mm256_set1_ps(da));
        __m256 vm = _mm256_mul_ps(load_f16x8(wd + (size_t)b * 16 + 8), _mm256_set1_ps(da * (float)a[b].sigma));
        sum = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc), vd, _mm256_add_ps(sum, vm));
    }
    _mm256_storeu_ps(out, sum);
#else
    float s[8] = { 0 };
    for (int b = 0; b < nb; b++) {
        const uint8_t *qs = wqs + (size_t)b * 128;
        const uint16_t *bd = wd + (size_t)b * 16;
        float da = a[b].d, msc = da * (float)a[b].sigma;
        for (int r = 0; r < 8; r++) {
            int isum = 0;
            for (int c = 0; c < 4; c++)
                for (int k = 0; k < 4; k++) {
                    uint8_t byte = qs[c * 32 + r * 4 + k];
                    isum += (int)(byte & 15) * a[b].qs[c * 4 + k] + (int)(byte >> 4) * a[b].qs[16 + c * 4 + k];
                }
            s[r] += lf_f16_to_f32(bd[r]) * da * (float)isum + lf_f16_to_f32(bd[8 + r]) * msc;
        }
    }
    for (int r = 0; r < 8; r++) out[r] = s[r];
#endif
}

void dot16_q4_1(int nb, const uint8_t *wqs0, const uint16_t *wd0,
                const uint8_t *wqs1, const uint16_t *wd1, const block_q8 *a, float out[16]) {
    dot8_q4_1(nb, wqs0, wd0, a, out);
    dot8_q4_1(nb, wqs1, wd1, a, out + 8);
}

void gemm8_q4_1(int nb, const uint8_t *wqs, const uint16_t *wd,
                const block_q8 *a, int astride, int ntok, float *y, int ldy, int r_off, int nout) {
#if defined(__AVX2__)
    const __m256i m4 = _mm256_set1_epi8(15);
    _Alignas(32) float sum[64][8];
    for (int tb = 0; tb < ntok; tb += 64) {
        int nbt = ntok - tb < 64 ? ntok - tb : 64;
        for (int t = 0; t < nbt; t++) _mm256_store_ps(sum[t], _mm256_setzero_ps());
        const block_q8 *ab = a + (size_t)tb * astride;
        for (int b = 0; b < nb; b++) {
            const uint8_t *qs = wqs + (size_t)b * 128;
            __m256 vd = load_f16x8(wd + (size_t)b * 16);
            __m256 vm = load_f16x8(wd + (size_t)b * 16 + 8);
            __m256i lo[4], hi[4];
            for (int c = 0; c < 4; c++) {
                __m256i pk = _mm256_loadu_si256((const __m256i *)(qs + c * 32));
                lo[c] = _mm256_and_si256(pk, m4);
                hi[c] = _mm256_and_si256(_mm256_srli_epi16(pk, 4), m4);
            }
            for (int t = 0; t < nbt; t++) {
                const block_q8 *at = &ab[(size_t)t * astride + b];
                __m256i ac0 = _mm256_setzero_si256(), ac1 = _mm256_setzero_si256();
                for (int c = 0; c < 4; c++) {
                    ac0 = q_dp_u8_i8(ac0, lo[c], _mm256_set1_epi32(load_i32(at->qs + c * 4)));
                    ac1 = q_dp_u8_i8(ac1, hi[c], _mm256_set1_epi32(load_i32(at->qs + 16 + c * 4)));
                }
                __m256i ac = _mm256_add_epi32(ac0, ac1);
                float da = at->d;
                __m256 s = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ac), _mm256_mul_ps(vd, _mm256_set1_ps(da)),
                                           _mm256_fmadd_ps(vm, _mm256_set1_ps(da * (float)at->sigma), _mm256_load_ps(sum[t])));
                _mm256_store_ps(sum[t], s);
            }
        }
        for (int t = 0; t < nbt; t++) memcpy(y + (size_t)(tb + t) * ldy, sum[t] + r_off, (size_t)nout * sizeof(float));
    }
#else
    for (int t = 0; t < ntok; t++) {
        float o[8];
        dot8_q4_1(nb, wqs, wd, a + (size_t)t * astride, o);
        memcpy(y + (size_t)t * ldy, o + r_off, (size_t)nout * sizeof(float));
    }
#endif
}

void gemm16_q4_1(int nb, const uint8_t *wqs0, const uint16_t *wd0,
                 const uint8_t *wqs1, const uint16_t *wd1,
                 const block_q8 *a, int astride, int ntok, float *y, int ldy) {
    gemm8_q4_1(nb, wqs0, wd0, a, astride, ntok, y, ldy, 0, 8);
    gemm8_q4_1(nb, wqs1, wd1, a, astride, ntok, y + 8, ldy, 0, 8);
}

/* ---------- Q5_K weights (w = d*sc*q5 - dmin*m) ----------
 * 8-row repack layout per 256-elem superblock kb (nb_k = nb / 8):
 *   wqs: 8 sub-blocks of 160 B: [0..127] = nibbles (repack_q4_0 order), [128..159] = uint32_t qh[8]
 *   wd : 80 uint16_t: [0..7] = d[8], [8..15] = dmin[8], [16 + sb*8 + r] = sc | (m << 8). */
void repack_q5_K(const block_q5_K *w, int nb, int out, uint8_t *qs_dst, uint16_t *d_dst) {
    int groups = (out + 7) / 8, nb_k = nb / 8;
    for (int g = 0; g < groups; g++) {
        for (int kb = 0; kb < nb_k; kb++) {
            uint16_t *wd_kb = d_dst + ((size_t)g * nb_k + kb) * 80;
            for (int r = 0; r < 8; r++) {
                int row = g * 8 + r;
                if (row < out) {
                    const block_q5_K *blk = &w[(size_t)row * nb_k + kb];
                    wd_kb[r] = blk->d;
                    wd_kb[8 + r] = blk->dmin;
                    for (int sb = 0; sb < 8; sb++) {
                        uint8_t sc, m;
                        unpack_scale_min_k4(sb, blk->scales, &sc, &m);
                        wd_kb[16 + sb * 8 + r] = (uint16_t)sc | ((uint16_t)m << 8);
                    }
                    for (int sb = 0; sb < 8; sb++) {
                        int p = sb >> 1, is_hi = sb & 1, sh = is_hi * 4;
                        uint8_t *qs = qs_dst + ((size_t)g * nb + kb * 8 + sb) * 160;
                        const uint8_t *bqs = blk->qs + p * 32;
                        for (int c = 0; c < 4; c++) {
                            uint8_t pk4[4];
                            for (int k = 0; k < 4; k++) {
                                uint8_t ql = (bqs[c * 4 + k] >> sh) & 0xF;
                                uint8_t qh_top = (bqs[16 + c * 4 + k] >> sh) & 0xF;
                                pk4[k] = (uint8_t)(ql | (qh_top << 4));
                            }
                            memcpy(qs + c * 32 + r * 4, pk4, 4);
                        }
                        uint32_t hmask = 0;
                        uint8_t u = (uint8_t)(1u << sb);
                        for (int l = 0; l < 32; l++)
                            if (blk->qh[l] & u) hmask |= (1u << l);
                        memcpy(qs + 128 + r * 4, &hmask, 4);
                    }
                } else {
                    wd_kb[r] = 0;
                    wd_kb[8 + r] = 0;
                    for (int sb = 0; sb < 8; sb++) {
                        wd_kb[16 + sb * 8 + r] = 0;
                        uint8_t *qs = qs_dst + ((size_t)g * nb + kb * 8 + sb) * 160;
                        for (int c = 0; c < 4; c++) memset(qs + c * 32 + r * 4, 0, 4);
                        memset(qs + 128 + r * 4, 0, 4);
                    }
                }
            }
        }
    }
}

void repack_q5_K_f16(const block_q5_K *w, int nb, int rows, int row0, uint32_t *fp16_b_base) {
    int k_blocks = nb * 2, nb_k = nb / 8;
    size_t b_block_stride = (size_t)k_blocks * 256;
    for (int r = 0; r < rows; r++) {
        int global_row = row0 + r;
        int b32 = global_row / 32, sub_g = (global_row % 32) / 8, lane = global_row % 8;
        uint32_t *dst = fp16_b_base + (size_t)b32 * b_block_stride + sub_g * 64 + lane;
        const block_q5_K *row_w = w + (size_t)r * nb_k;
        float vals[256];
        for (int kb = 0; kb < nb_k; kb++) {
            dequant_row_q5_K(&row_w[kb], vals, 256);
            for (int sb = 0; sb < 8; sb++) {
                int b = kb * 8 + sb;
                pack_f16_16(dst + (size_t)(2 * b) * 256, vals + sb * 32);
                pack_f16_16(dst + (size_t)(2 * b + 1) * 256, vals + sb * 32 + 16);
            }
        }
    }
}

float dot_q5_K_f32(int nb, const block_q5_K *w, const float *a) {
    float acc = 0.0f;
    int nb_k = nb / 8;
    for (int kb = 0; kb < nb_k; kb++) {
        float tmp[256];
        dequant_row_q5_K(&w[kb], tmp, 256);
        acc += dot_f32(tmp, a + (size_t)kb * 256, 256);
    }
    return acc;
}
void dot4_q5_K_f32(int nb, const block_q5_K *w, int stride, const float *a, float out[4]) {
    int stride_k = stride / 8;
    for (int r = 0; r < 4; r++) out[r] = dot_q5_K_f32(nb, w + (size_t)r * stride_k, a);
}

void dot8_q5_K(int nb, const uint8_t *wqs, const uint16_t *wd, const block_q8 *a, float out[8]) {
    int nb_k = nb / 8;
#if defined(__AVX2__)
    __m256 sum = _mm256_setzero_ps();
    const __m256i m4 = _mm256_set1_epi8(15), mul_b = _mm256_set1_epi32(0x02040810), mask_b = _mm256_set1_epi32(0x10101010), mf = _mm256_set1_epi32(0xF), mff = _mm256_set1_epi32(0xFF);
    for (int kb = 0; kb < nb_k; kb++) {
        const uint16_t *wd_kb = wd + (size_t)kb * 80;
        __m256 vd = load_f16x8(wd_kb), vdm = load_f16x8(wd_kb + 8);
        for (int sb = 0; sb < 8; sb++) {
            const int b = kb * 8 + sb;
            const uint8_t *qs = wqs + (size_t)b * 160;
            _mm_prefetch((const char *)(qs + RP_PF_BLK * 160), _MM_HINT_T0);
            _mm_prefetch((const char *)(qs + RP_PF_BLK * 160 + 64), _MM_HINT_T0);
            _mm_prefetch((const char *)(qs + RP_PF_BLK * 160 + 128), _MM_HINT_T0);
            __m256i qh = _mm256_loadu_si256((const __m256i *)(qs + 128));
            __m256i qh_hi = _mm256_srli_epi32(qh, 16);
            __m256i acc0 = _mm256_setzero_si256(), acc1 = _mm256_setzero_si256();
            const int8_t *qa = a[b].qs;
            for (int c = 0; c < 4; c++) {
                __m256i pk = _mm256_loadu_si256((const __m256i *)(qs + c * 32));
                __m256i hlo = _mm256_and_si256(_mm256_mullo_epi32(_mm256_and_si256(qh, mf), mul_b), mask_b);
                __m256i hhi = _mm256_and_si256(_mm256_mullo_epi32(_mm256_and_si256(qh_hi, mf), mul_b), mask_b);
                __m256i q5_lo = _mm256_or_si256(_mm256_and_si256(pk, m4), hlo);
                __m256i q5_hi = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(pk, 4), m4), hhi);
                acc0 = q_dp_u8_i8(acc0, q5_lo, _mm256_set1_epi32(load_i32(qa + c * 4)));
                acc1 = q_dp_u8_i8(acc1, q5_hi, _mm256_set1_epi32(load_i32(qa + 16 + c * 4)));
                qh = _mm256_srli_epi32(qh, 4);
                qh_hi = _mm256_srli_epi32(qh_hi, 4);
            }
            __m256i scm = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(wd_kb + 16 + sb * 8)));
            __m256 vs = _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_and_si256(scm, mff)));
            __m256 vm = _mm256_mul_ps(vdm, _mm256_cvtepi32_ps(_mm256_srli_epi32(scm, 8)));
            float da = a[b].d;
            __m256i acc = _mm256_add_epi32(acc0, acc1);
            sum = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc), _mm256_mul_ps(vs, _mm256_set1_ps(da)),
                                  _mm256_fnmadd_ps(vm, _mm256_set1_ps(da * (float)a[b].sigma), sum));
        }
    }
    _mm256_storeu_ps(out, sum);
#else
    float s[8] = { 0 };
    for (int kb = 0; kb < nb_k; kb++) {
        const uint16_t *wd_kb = wd + (size_t)kb * 80;
        for (int sb = 0; sb < 8; sb++) {
            const int b = kb * 8 + sb;
            const uint8_t *qs = wqs + (size_t)b * 160;
            float da = a[b].d, sig_d = da * (float)a[b].sigma;
            for (int r = 0; r < 8; r++) {
                uint32_t hmask; memcpy(&hmask, qs + 128 + r * 4, 4);
                uint16_t scm = wd_kb[16 + sb * 8 + r];
                float d_eff = lf_f16_to_f32(wd_kb[r]) * (float)(scm & 0xFF);
                float m_eff = lf_f16_to_f32(wd_kb[8 + r]) * (float)(scm >> 8);
                int isum = 0;
                for (int c = 0; c < 4; c++)
                    for (int k = 0; k < 4; k++) {
                        uint8_t byte = qs[c * 32 + r * 4 + k];
                        int qlo = (byte & 15) + (((hmask >> (c * 4 + k)) & 1) << 4);
                        int qhi = (byte >> 4) + (((hmask >> (16 + c * 4 + k)) & 1) << 4);
                        isum += qlo * a[b].qs[c * 4 + k] + qhi * a[b].qs[16 + c * 4 + k];
                    }
                s[r] += d_eff * da * (float)isum - m_eff * sig_d;
            }
        }
    }
    for (int r = 0; r < 8; r++) out[r] = s[r];
#endif
}

void dot16_q5_K(int nb, const uint8_t *wqs0, const uint16_t *wd0,
                const uint8_t *wqs1, const uint16_t *wd1, const block_q8 *a, float out[16]) {
    dot8_q5_K(nb, wqs0, wd0, a, out);
    dot8_q5_K(nb, wqs1, wd1, a, out + 8);
}

void gemm8_q5_K(int nb, const uint8_t *wqs, const uint16_t *wd,
                const block_q8 *a, int astride, int ntok, float *y, int ldy, int r_off, int nout) {
#if defined(__AVX2__)
    const __m256i m4 = _mm256_set1_epi8(15), mul_b = _mm256_set1_epi32(0x02040810), mask_b = _mm256_set1_epi32(0x10101010), mf = _mm256_set1_epi32(0xF), mff = _mm256_set1_epi32(0xFF);
    _Alignas(32) float sum[64][8];
    int nb_k = nb / 8;
    for (int tb = 0; tb < ntok; tb += 64) {
        int nbt = ntok - tb < 64 ? ntok - tb : 64;
        for (int t = 0; t < nbt; t++) _mm256_store_ps(sum[t], _mm256_setzero_ps());
        const block_q8 *ab = a + (size_t)tb * astride;
        for (int kb = 0; kb < nb_k; kb++) {
            const uint16_t *wd_kb = wd + (size_t)kb * 80;
            __m256 vd = load_f16x8(wd_kb), vdm = load_f16x8(wd_kb + 8);
            for (int sb = 0; sb < 8; sb++) {
                const int b = kb * 8 + sb;
                const uint8_t *qs = wqs + (size_t)b * 160;
                __m256i qh = _mm256_loadu_si256((const __m256i *)(qs + 128));
                __m256i qh_hi = _mm256_srli_epi32(qh, 16);
                __m256i lo[4], hi[4];
                for (int c = 0; c < 4; c++) {
                    __m256i pk = _mm256_loadu_si256((const __m256i *)(qs + c * 32));
                    lo[c] = _mm256_or_si256(_mm256_and_si256(pk, m4),
                        _mm256_and_si256(_mm256_mullo_epi32(_mm256_and_si256(qh, mf), mul_b), mask_b));
                    hi[c] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(pk, 4), m4),
                        _mm256_and_si256(_mm256_mullo_epi32(_mm256_and_si256(qh_hi, mf), mul_b), mask_b));
                    qh = _mm256_srli_epi32(qh, 4); qh_hi = _mm256_srli_epi32(qh_hi, 4);
                }
                __m256i scm = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(wd_kb + 16 + sb * 8)));
                __m256 vs = _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_and_si256(scm, mff)));
                __m256 vm = _mm256_mul_ps(vdm, _mm256_cvtepi32_ps(_mm256_srli_epi32(scm, 8)));
                for (int t = 0; t < nbt; t++) {
                    const block_q8 *at = &ab[(size_t)t * astride + b];
                    __m256i ac0 = _mm256_setzero_si256(), ac1 = _mm256_setzero_si256();
                    for (int c = 0; c < 4; c++) {
                        ac0 = q_dp_u8_i8(ac0, lo[c], _mm256_set1_epi32(load_i32(at->qs + c * 4)));
                        ac1 = q_dp_u8_i8(ac1, hi[c], _mm256_set1_epi32(load_i32(at->qs + 16 + c * 4)));
                    }
                    __m256i ac = _mm256_add_epi32(ac0, ac1);
                    float da = at->d;
                    __m256 s = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ac), _mm256_mul_ps(vs, _mm256_set1_ps(da)),
                                               _mm256_fnmadd_ps(vm, _mm256_set1_ps(da * (float)at->sigma), _mm256_load_ps(sum[t])));
                    _mm256_store_ps(sum[t], s);
                }
            }
        }
        for (int t = 0; t < nbt; t++) memcpy(y + (size_t)(tb + t) * ldy, sum[t] + r_off, (size_t)nout * sizeof(float));
    }
#else
    for (int t = 0; t < ntok; t++) {
        float o[8];
        dot8_q5_K(nb, wqs, wd, a + (size_t)t * astride, o);
        memcpy(y + (size_t)t * ldy, o + r_off, (size_t)nout * sizeof(float));
    }
#endif
}

void gemm16_q5_K(int nb, const uint8_t *wqs0, const uint16_t *wd0,
                 const uint8_t *wqs1, const uint16_t *wd1,
                 const block_q8 *a, int astride, int ntok, float *y, int ldy) {
    gemm8_q5_K(nb, wqs0, wd0, a, astride, ntok, y, ldy, 0, 8);
    gemm8_q5_K(nb, wqs1, wd1, a, astride, ntok, y + 8, ldy, 0, 8);
}

/* ---------- Q6_K weights (w = d*sc*q6) ----------
 * 8-row repack layout per 256-elem superblock kb (nb_k = nb / 8):
 *   wqs: 8 sub-blocks of 256 B int8_t q6 in [-32..31] (same 8-row interleaved layout as repack_q8_0)
 *   wd : 72 uint16_t: [0..7] = d[8], [8 + sb*8 + r] = (uint8_t)sc[2*sb] | ((uint8_t)sc[2*sb+1] << 8). */
void repack_q6_K(const block_q6_K *w, int nb, int out, uint8_t *qs_dst, uint16_t *d_dst) {
    int groups = (out + 7) / 8, nb_k = nb / 8;
    for (int g = 0; g < groups; g++) {
        for (int kb = 0; kb < nb_k; kb++) {
            uint16_t *wd_kb = d_dst + ((size_t)g * nb_k + kb) * 72;
            for (int r = 0; r < 8; r++) {
                int row = g * 8 + r;
                if (row < out) {
                    const block_q6_K *blk = &w[(size_t)row * nb_k + kb];
                    wd_kb[r] = blk->d;
                    for (int sb = 0; sb < 8; sb++) {
                        wd_kb[8 + sb * 8 + r] = (uint16_t)(uint8_t)blk->sc[2 * sb] |
                                                ((uint16_t)(uint8_t)blk->sc[2 * sb + 1] << 8);
                    }
                    int8_t q[256];
                    const uint8_t *ql = blk->ql, *qh = blk->qh;
                    for (int h = 0; h < 2; h++) {
                        int8_t *qo = q + h * 128;
                        for (int l = 0; l < 32; l++) {
                            qo[l]      = (int8_t)(((ql[l] & 15)      | (((qh[l] >> 0) & 3) << 4)) - 32);
                            qo[l + 32] = (int8_t)(((ql[l + 32] & 15) | (((qh[l] >> 2) & 3) << 4)) - 32);
                            qo[l + 64] = (int8_t)(((ql[l] >> 4)      | (((qh[l] >> 4) & 3) << 4)) - 32);
                            qo[l + 96] = (int8_t)(((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32);
                        }
                        ql += 64; qh += 32;
                    }
                    for (int sb = 0; sb < 8; sb++) {
                        uint8_t *qs = qs_dst + ((size_t)g * nb + kb * 8 + sb) * 256;
                        for (int c = 0; c < 8; c++)
                            memcpy(qs + c * 32 + r * 4, q + sb * 32 + c * 4, 4);
                    }
                } else {
                    wd_kb[r] = 0;
                    for (int sb = 0; sb < 8; sb++) {
                        wd_kb[8 + sb * 8 + r] = 0;
                        uint8_t *qs = qs_dst + ((size_t)g * nb + kb * 8 + sb) * 256;
                        for (int c = 0; c < 8; c++) memset(qs + c * 32 + r * 4, 0, 4);
                    }
                }
            }
        }
    }
}

void dot8_q6_K(int nb, const uint8_t *wqs, const uint16_t *wd, const block_q8 *a, float out[8]) {
    const int nb_k = nb / 8;
#if defined(__AVX2__) && Q_HAVE_VNNI
    __m256 sum = _mm256_setzero_ps();
    for (int kb = 0; kb < nb_k; kb++) {
        const uint16_t *wd_kb = wd + (size_t)kb * 72;
        __m256 vd = load_f16x8(wd_kb);
        for (int sb = 0; sb < 8; sb++) {
            const int b = kb * 8 + sb;
            const uint8_t *qs = wqs + (size_t)b * 256;
            _mm_prefetch((const char *)(qs + RP_PF_BLK * 256), _MM_HINT_T0);
            _mm_prefetch((const char *)(qs + RP_PF_BLK * 256 + 128), _MM_HINT_T0);
            __m256i acc_lo = _mm256_setzero_si256(), acc_hi = _mm256_setzero_si256();
            const int8_t *qa = a[b].qs;
            for (int c = 0; c < 4; c++) {
                __m256i w_lo = _mm256_loadu_si256((const __m256i *)(qs + c * 32));
                __m256i w_hi = _mm256_loadu_si256((const __m256i *)(qs + (c + 4) * 32));
                __m256i a_lo = _mm256_set1_epi32(load_i32(qa + c * 4));
                __m256i a_hi = _mm256_set1_epi32(load_i32(qa + 16 + c * 4));
                acc_lo = Q_DP8(acc_lo, _mm256_abs_epi8(w_lo), _mm256_sign_epi8(a_lo, w_lo));
                acc_hi = Q_DP8(acc_hi, _mm256_abs_epi8(w_hi), _mm256_sign_epi8(a_hi, w_hi));
            }
            __m256i scm = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(wd_kb + 8 + sb * 8)));
            __m256i sc_lo = _mm256_srai_epi32(_mm256_slli_epi32(scm, 24), 24);
            __m256i sc_hi = _mm256_srai_epi32(_mm256_slli_epi32(scm, 16), 24);
            __m256 vda = _mm256_set1_ps(a[b].d);
            __m256 v_lo = _mm256_mul_ps(_mm256_mul_ps(vd, _mm256_cvtepi32_ps(sc_lo)), vda);
            __m256 v_hi = _mm256_mul_ps(_mm256_mul_ps(vd, _mm256_cvtepi32_ps(sc_hi)), vda);
            sum = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc_lo), v_lo, sum);
            sum = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc_hi), v_hi, sum);
        }
    }
    _mm256_storeu_ps(out, sum);
#else
    float s[8] = { 0 };
    for (int kb = 0; kb < nb_k; kb++) {
        const uint16_t *wd_kb = wd + (size_t)kb * 72;
        for (int sb = 0; sb < 8; sb++) {
            const int b = kb * 8 + sb;
            const uint8_t *qs = wqs + (size_t)b * 256;
            float da = a[b].d;
            for (int r = 0; r < 8; r++) {
                uint16_t scm = wd_kb[8 + sb * 8 + r];
                float d_base = lf_f16_to_f32(wd_kb[r]) * da;
                float s_lo = d_base * (float)(int8_t)(scm & 0xFFu);
                float s_hi = d_base * (float)(int8_t)(scm >> 8);
                int ilo = 0, ihi = 0;
                for (int c = 0; c < 4; c++) {
                    const int8_t *w0 = (const int8_t *)(qs + c * 32 + r * 4);
                    const int8_t *w1 = (const int8_t *)(qs + (c + 4) * 32 + r * 4);
                    const int8_t *a0 = a[b].qs + c * 4;
                    const int8_t *a1 = a[b].qs + 16 + c * 4;
                    for (int k = 0; k < 4; k++) {
                        ilo += (int)w0[k] * (int)a0[k];
                        ihi += (int)w1[k] * (int)a1[k];
                    }
                }
                s[r] += s_lo * (float)ilo + s_hi * (float)ihi;
            }
        }
    }
    for (int r = 0; r < 8; r++) out[r] = s[r];
#endif
}

void dot16_q6_K(int nb, const uint8_t *wqs0, const uint16_t *wd0,
                const uint8_t *wqs1, const uint16_t *wd1, const block_q8 *a, float out[16]) {
    dot8_q6_K(nb, wqs0, wd0, a, out);
    dot8_q6_K(nb, wqs1, wd1, a, out + 8);
}

void gemm8_q6_K(int nb, const uint8_t *wqs, const uint16_t *wd,
                const block_q8 *a, int astride, int ntok, float *y, int ldy, int r_off, int nout) {
#if defined(__AVX2__) && Q_HAVE_VNNI
    _Alignas(32) float sum[64][8];
    const int nb_k = nb / 8;
    for (int tb = 0; tb < ntok; tb += 64) {
        int nbt = ntok - tb < 64 ? ntok - tb : 64;
        for (int t = 0; t < nbt; t++) _mm256_store_ps(sum[t], _mm256_setzero_ps());
        const block_q8 *ab = a + (size_t)tb * astride;
        for (int kb = 0; kb < nb_k; kb++) {
            const uint16_t *wd_kb = wd + (size_t)kb * 72;
            __m256 vd = load_f16x8(wd_kb);
            for (int sb = 0; sb < 8; sb++) {
                const int b = kb * 8 + sb;
                const uint8_t *qs = wqs + (size_t)b * 256;
                __m256i w_raw[8], w_abs[8];
                for (int c = 0; c < 8; c++) {
                    w_raw[c] = _mm256_loadu_si256((const __m256i *)(qs + c * 32));
                    w_abs[c] = _mm256_abs_epi8(w_raw[c]);
                }
                __m256i scm = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(wd_kb + 8 + sb * 8)));
                __m256i sc_lo = _mm256_srai_epi32(_mm256_slli_epi32(scm, 24), 24);
                __m256i sc_hi = _mm256_srai_epi32(_mm256_slli_epi32(scm, 16), 24);
                __m256 v_lo = _mm256_mul_ps(vd, _mm256_cvtepi32_ps(sc_lo));
                __m256 v_hi = _mm256_mul_ps(vd, _mm256_cvtepi32_ps(sc_hi));
                for (int t = 0; t < nbt; t++) {
                    const block_q8 *at = &ab[(size_t)t * astride + b];
                    __m256i ac_lo = _mm256_setzero_si256(), ac_hi = _mm256_setzero_si256();
                    for (int c = 0; c < 4; c++) {
                        __m256i a_lo = _mm256_set1_epi32(load_i32(at->qs + c * 4));
                        __m256i a_hi = _mm256_set1_epi32(load_i32(at->qs + 16 + c * 4));
                        ac_lo = Q_DP8(ac_lo, w_abs[c],     _mm256_sign_epi8(a_lo, w_raw[c]));
                        ac_hi = Q_DP8(ac_hi, w_abs[c + 4], _mm256_sign_epi8(a_hi, w_raw[c + 4]));
                    }
                    __m256 vda = _mm256_set1_ps(at->d);
                    __m256 s = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ac_lo), _mm256_mul_ps(v_lo, vda), _mm256_load_ps(sum[t]));
                    s = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ac_hi), _mm256_mul_ps(v_hi, vda), s);
                    _mm256_store_ps(sum[t], s);
                }
            }
        }
        for (int t = 0; t < nbt; t++) memcpy(y + (size_t)(tb + t) * ldy, sum[t] + r_off, (size_t)nout * sizeof(float));
    }
#else
    for (int t = 0; t < ntok; t++) {
        float o[8];
        dot8_q6_K(nb, wqs, wd, a + (size_t)t * astride, o);
        memcpy(y + (size_t)t * ldy, o + r_off, (size_t)nout * sizeof(float));
    }
#endif
}

void gemm16_q6_K(int nb, const uint8_t *wqs0, const uint16_t *wd0,
                 const uint8_t *wqs1, const uint16_t *wd1,
                 const block_q8 *a, int astride, int ntok, float *y, int ldy) {
    gemm8_q6_K(nb, wqs0, wd0, a, astride, ntok, y, ldy, 0, 8);
    gemm8_q6_K(nb, wqs1, wd1, a, astride, ntok, y + 8, ldy, 0, 8);
}

/* ---------- IQ4_NL direct-mmap kernels ---------- */
#if defined(__AVX2__)
static inline __m256 iq4_nl_block_dot_f32(const block_iq4_nl *wb, __m128i lut,
                                          __m256 x0, __m256 x1, __m256 x2, __m256 x3) {
    __m128i raw = _mm_loadu_si128((const __m128i *)wb->qs);
    __m128i m = _mm_set1_epi8(15);
    __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(raw, m));
    __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), m));
    __m256 q0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo));
    __m256 q1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_bsrli_si128(lo, 8)));
    __m256 q2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi));
    __m256 q3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_bsrli_si128(hi, 8)));
    __m256 s = _mm256_add_ps(_mm256_fmadd_ps(q0, x0, _mm256_mul_ps(q1, x1)),
                             _mm256_fmadd_ps(q2, x2, _mm256_mul_ps(q3, x3)));
    return _mm256_mul_ps(s, _mm256_set1_ps(lf_f16_to_f32(wb->d)));
}
#endif

float dot_iq4_nl_f32(int nb, const block_iq4_nl *w, const float *a) {
#if defined(__AVX2__)
    __m256 acc = _mm256_setzero_ps();
    const __m128i lut = _mm_loadu_si128((const __m128i *)kvalues_iq4nl);
    for (int b = 0; b < nb; b++) {
        const float *x = a + (size_t)b * QK;
        acc = _mm256_add_ps(acc, iq4_nl_block_dot_f32(&w[b], lut,
                                                      _mm256_loadu_ps(x), _mm256_loadu_ps(x + 8),
                                                      _mm256_loadu_ps(x + 16), _mm256_loadu_ps(x + 24)));
    }
    return hsum256(acc);
#else
    float acc = 0.0f;
    for (int b = 0; b < nb; b++) {
        float d = lf_f16_to_f32(w[b].d), s = 0.0f;
        const float *x = a + (size_t)b * QK;
        for (int j = 0; j < 16; j++) {
            s = fmaf((float)kvalues_iq4nl[w[b].qs[j] & 15], x[j], s);
            s = fmaf((float)kvalues_iq4nl[w[b].qs[j] >> 4], x[j + 16], s);
        }
        acc = fmaf(s, d, acc);
    }
    return acc;
#endif
}

void dot4_iq4_nl_f32(int nb, const block_iq4_nl *w, int stride, const float *a, float out[4]) {
#if defined(__AVX2__)
    __m256 acc0 = _mm256_setzero_ps(), acc1 = acc0, acc2 = acc0, acc3 = acc0;
    const __m128i lut = _mm_loadu_si128((const __m128i *)kvalues_iq4nl);
    const block_iq4_nl *w0 = w, *w1 = w + stride, *w2 = w + 2 * (size_t)stride, *w3 = w + 3 * (size_t)stride;
    for (int b = 0; b < nb; b++) {
        const float *x = a + (size_t)b * QK;
        __m256 x0 = _mm256_loadu_ps(x), x1 = _mm256_loadu_ps(x + 8);
        __m256 x2 = _mm256_loadu_ps(x + 16), x3 = _mm256_loadu_ps(x + 24);
        _mm_prefetch((const char *)(w0 + b + Q4_PF_BLOCKS), _MM_HINT_T0);
        _mm_prefetch((const char *)(w1 + b + Q4_PF_BLOCKS), _MM_HINT_T0);
        _mm_prefetch((const char *)(w2 + b + Q4_PF_BLOCKS), _MM_HINT_T0);
        _mm_prefetch((const char *)(w3 + b + Q4_PF_BLOCKS), _MM_HINT_T0);
        acc0 = _mm256_add_ps(acc0, iq4_nl_block_dot_f32(&w0[b], lut, x0, x1, x2, x3));
        acc1 = _mm256_add_ps(acc1, iq4_nl_block_dot_f32(&w1[b], lut, x0, x1, x2, x3));
        acc2 = _mm256_add_ps(acc2, iq4_nl_block_dot_f32(&w2[b], lut, x0, x1, x2, x3));
        acc3 = _mm256_add_ps(acc3, iq4_nl_block_dot_f32(&w3[b], lut, x0, x1, x2, x3));
    }
    out[0] = hsum256(acc0); out[1] = hsum256(acc1); out[2] = hsum256(acc2); out[3] = hsum256(acc3);
#else
    for (int r = 0; r < 4; r++) out[r] = dot_iq4_nl_f32(nb, w + (size_t)r * stride, a);
#endif
}

/* IQ4_NL x Q8: on VNNI, map nibbles to uint8 (kvalues + 128 in 1..241) and subtract 128 * sigma;
 * on plain AVX2, map nibbles to int8 kvalues and use exact 16-bit multiply-add (avoids maddubs saturation). */
#if defined(__AVX2__)
#if Q_HAVE_VNNI
static const uint8_t iq4nl_u8_lut[16] = {
    1, 24, 45, 63, 79, 93, 106, 118, 129, 141, 153, 166, 181, 197, 217, 241
};
static inline __m256i iq4_nl_lut256(void) {
    return _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)iq4nl_u8_lut));
}
static inline __m256i iq4_nl_unpack_w(const block_iq4_nl *w, __m256i lut256) {
    __m128i raw = _mm_loadu_si128((const __m128i *)w->qs);
    __m128i m = _mm_set1_epi8(15);
    __m256i idx = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(raw, 4), m), _mm_and_si128(raw, m));
    return _mm256_shuffle_epi8(lut256, idx);
}
static inline int32_t iq4_nl_block_sum(__m256i wu, const block_q8 *a) {
    __m256i qa = _mm256_loadu_si256((const __m256i *)a->qs);
    __m256i p = Q_DP8(_mm256_setzero_si256(), wu, qa);
    return hsum_epi32(p) - 128 * (int32_t)a->sigma;
}
#else
static inline __m256i iq4_nl_lut256(void) {
    return _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)kvalues_iq4nl));
}
static inline __m256i iq4_nl_unpack_w(const block_iq4_nl *w, __m256i lut256) {
    __m128i raw = _mm_loadu_si128((const __m128i *)w->qs);
    __m128i m = _mm_set1_epi8(15);
    __m256i idx = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(raw, 4), m), _mm_and_si128(raw, m));
    return _mm256_shuffle_epi8(lut256, idx);
}
static inline int32_t iq4_nl_block_sum(__m256i wx, const block_q8 *a) {
    __m256i w0 = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(wx));
    __m256i w1 = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(wx, 1));
    __m256i a0 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)a->qs));
    __m256i a1 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(a->qs + 16)));
    return hsum_epi32(_mm256_add_epi32(_mm256_madd_epi16(w0, a0), _mm256_madd_epi16(w1, a1)));
}
#endif
#endif

#if !defined(__AVX2__)
static float dot_iq4_nl_q8_ref(int nb, const block_iq4_nl *w, const block_q8 *a) {
    float acc = 0.0f;
    for (int b = 0; b < nb; b++) {
        int s = 0;
        for (int j = 0; j < 16; j++) {
            s += (int)kvalues_iq4nl[w[b].qs[j] & 15] * (int)a[b].qs[j];
            s += (int)kvalues_iq4nl[w[b].qs[j] >> 4] * (int)a[b].qs[j + 16];
        }
        acc = fmaf(lf_f16_to_f32(w[b].d) * a[b].d, (float)s, acc);
    }
    return acc;
}
#endif

float dot_iq4_nl_q8(int nb, const block_iq4_nl *w, const block_q8 *a) {
#if defined(__AVX2__)
    float acc = 0.0f;
    const __m256i lut256 = iq4_nl_lut256();
    for (int b = 0; b < nb; b++) {
        __m256i wu = iq4_nl_unpack_w(&w[b], lut256);
        int32_t s = iq4_nl_block_sum(wu, &a[b]);
        acc = fmaf(lf_f16_to_f32(w[b].d) * a[b].d, (float)s, acc);
    }
    return acc;
#else
    return dot_iq4_nl_q8_ref(nb, w, a);
#endif
}

void dot4_iq4_nl_q8(int nb, const block_iq4_nl *w, int stride, const block_q8 *a, float out[4]) {
#if defined(__AVX2__)
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    const __m256i lut256 = iq4_nl_lut256();
    const block_iq4_nl *w0 = w, *w1 = w + stride, *w2 = w + 2 * (size_t)stride, *w3 = w + 3 * (size_t)stride;
    for (int b = 0; b < nb; b++) {
        _mm_prefetch((const char *)(w0 + b + Q4_PF_BLOCKS), _MM_HINT_T0);
        _mm_prefetch((const char *)(w1 + b + Q4_PF_BLOCKS), _MM_HINT_T0);
        _mm_prefetch((const char *)(w2 + b + Q4_PF_BLOCKS), _MM_HINT_T0);
        _mm_prefetch((const char *)(w3 + b + Q4_PF_BLOCKS), _MM_HINT_T0);
        float da = a[b].d;
        int32_t s0 = iq4_nl_block_sum(iq4_nl_unpack_w(&w0[b], lut256), &a[b]);
        int32_t s1 = iq4_nl_block_sum(iq4_nl_unpack_w(&w1[b], lut256), &a[b]);
        int32_t s2 = iq4_nl_block_sum(iq4_nl_unpack_w(&w2[b], lut256), &a[b]);
        int32_t s3 = iq4_nl_block_sum(iq4_nl_unpack_w(&w3[b], lut256), &a[b]);
        acc0 = fmaf(lf_f16_to_f32(w0[b].d) * da, (float)s0, acc0);
        acc1 = fmaf(lf_f16_to_f32(w1[b].d) * da, (float)s1, acc1);
        acc2 = fmaf(lf_f16_to_f32(w2[b].d) * da, (float)s2, acc2);
        acc3 = fmaf(lf_f16_to_f32(w3[b].d) * da, (float)s3, acc3);
    }
    out[0] = acc0; out[1] = acc1; out[2] = acc2; out[3] = acc3;
#else
    for (int r = 0; r < 4; r++) out[r] = dot_iq4_nl_q8_ref(nb, w + (size_t)r * stride, a);
#endif
}

void dot2xN_iq4_nl_q8(int nb, const block_iq4_nl *w, int wstride, const block_q8 *a, int astride, int ntok, float out[][2]) {
#if defined(__AVX2__)
    const __m256i lut256 = iq4_nl_lut256();
    const block_iq4_nl *w0 = w, *w1 = w + wstride;
    for (int t0 = 0; t0 < ntok; t0 += 8) {
        int n = ntok - t0;
        if (n > 8) n = 8;
        float acc0[8] = {0}, acc1[8] = {0};
        for (int b = 0; b < nb; b++) {
            _mm_prefetch((const char *)(w0 + b + Q4_PF_BLOCKS), _MM_HINT_T0);
            _mm_prefetch((const char *)(w1 + b + Q4_PF_BLOCKS), _MM_HINT_T0);
            __m256i wu0 = iq4_nl_unpack_w(&w0[b], lut256);
            __m256i wu1 = iq4_nl_unpack_w(&w1[b], lut256);
            float dw0 = lf_f16_to_f32(w0[b].d), dw1 = lf_f16_to_f32(w1[b].d);
            for (int t = 0; t < n; t++) {
                const block_q8 *at = a + (size_t)(t0 + t) * astride + b;
                int32_t s0 = iq4_nl_block_sum(wu0, at);
                int32_t s1 = iq4_nl_block_sum(wu1, at);
                acc0[t] = fmaf(dw0 * at->d, (float)s0, acc0[t]);
                acc1[t] = fmaf(dw1 * at->d, (float)s1, acc1[t]);
            }
        }
        for (int t = 0; t < n; t++) {
            out[t0 + t][0] = acc0[t];
            out[t0 + t][1] = acc1[t];
        }
    }
#else
    for (int t = 0; t < ntok; t++) {
        out[t][0] = dot_iq4_nl_q8_ref(nb, w,           a + (size_t)t * astride);
        out[t][1] = dot_iq4_nl_q8_ref(nb, w + wstride, a + (size_t)t * astride);
    }
#endif
}

void dot2xN_q8_0_q8(int nb, const block_q8_0 *w, int wstride, const block_q8 *a, int astride, int ntok, float out[][2]) {
#if defined(__AVX2__)
    const block_q8_0 *w0 = w, *w1 = w + wstride;
#if Q_HAVE_VNNI
    const __m256i x80 = _mm256_set1_epi8((char)-128);
#endif
    for (int t0 = 0; t0 < ntok; t0 += 8) {
        int n = ntok - t0;
        if (n > 8) n = 8;
        float acc0[8] = {0}, acc1[8] = {0};
        for (int b = 0; b < nb; b++) {
            _mm_prefetch((const char *)(w0 + b + 8), _MM_HINT_T0);
            _mm_prefetch((const char *)(w1 + b + 8), _MM_HINT_T0);
            float dw0 = lf_f16_to_f32(w0[b].d), dw1 = lf_f16_to_f32(w1[b].d);
#if Q_HAVE_VNNI
            __m256i wu0 = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)w0[b].qs), x80);
            __m256i wu1 = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)w1[b].qs), x80);
            for (int t = 0; t < n; t++) {
                const block_q8 *at = a + (size_t)(t0 + t) * astride + b;
                __m256i qa = _mm256_loadu_si256((const __m256i *)at->qs);
                int32_t off = 128 * (int32_t)at->sigma;
                int32_t s0 = hsum_epi32(Q_DP8(_mm256_setzero_si256(), wu0, qa)) - off;
                int32_t s1 = hsum_epi32(Q_DP8(_mm256_setzero_si256(), wu1, qa)) - off;
                acc0[t] = fmaf(dw0 * at->d, (float)s0, acc0[t]);
                acc1[t] = fmaf(dw1 * at->d, (float)s1, acc1[t]);
            }
#else
            __m256i w0_lo = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)w0[b].qs));
            __m256i w0_hi = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(w0[b].qs + 16)));
            __m256i w1_lo = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)w1[b].qs));
            __m256i w1_hi = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(w1[b].qs + 16)));
            for (int t = 0; t < n; t++) {
                const block_q8 *at = a + (size_t)(t0 + t) * astride + b;
                __m256i a_lo = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)at->qs));
                __m256i a_hi = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(at->qs + 16)));
                int32_t s0 = hsum_epi32(_mm256_add_epi32(_mm256_madd_epi16(w0_lo, a_lo), _mm256_madd_epi16(w0_hi, a_hi)));
                int32_t s1 = hsum_epi32(_mm256_add_epi32(_mm256_madd_epi16(w1_lo, a_lo), _mm256_madd_epi16(w1_hi, a_hi)));
                acc0[t] = fmaf(dw0 * at->d, (float)s0, acc0[t]);
                acc1[t] = fmaf(dw1 * at->d, (float)s1, acc1[t]);
            }
#endif
        }
        for (int t = 0; t < n; t++) {
            out[t0 + t][0] = acc0[t];
            out[t0 + t][1] = acc1[t];
        }
    }
#else
    for (int t = 0; t < ntok; t++) {
        out[t][0] = dot_q8_0_q8(nb, w,           a + (size_t)t * astride);
        out[t][1] = dot_q8_0_q8(nb, w + wstride, a + (size_t)t * astride);
    }
#endif
}

/* ---------- 8-row repacked 2-bit ternary PTQ1_0 x Q8 kernels ----------
 * nb32 = input_width / 32 (multiple of 4). For each 8-row group and 128-weight block b128:
 *   - wd[((size_t)g * nb128 + b128) * 8 + r] holds f16 scale d.
 *   - For sub-block s in 0..3 (b = b128 * 4 + s), qs = wqs + ((size_t)g * nb32 + b) * 64 holds:
 *     c=0 (0..31):  bytes r*4+k pack trits u[s*32 + k + {0,8,16,24}] at bit shifts {0,2,4,6}
 *     c=1 (32..63): bytes r*4+k pack trits u[s*32 + 4+k + {0,8,16,24}] at bit shifts {0,2,4,6}
 * where u = trit + 1 in {0, 1, 2}. */
void repack_ptq1_0(const block_ptq1_0 *w, int nb32, int out, uint8_t *qs_dst, uint16_t *d_dst) {
    const int nb128 = nb32 / 4;
    const int groups = (out + 7) / 8;
    for (int g = 0; g < groups; g++) {
        for (int b128 = 0; b128 < nb128; b128++) {
            uint16_t *d = d_dst + ((size_t)g * nb128 + b128) * 8;
            for (int r = 0; r < 8; r++) {
                int row = g * 8 + r;
                if (row >= out) {
                    d[r] = 0;
                    for (int s = 0; s < 4; s++) {
                        uint8_t *qs = qs_dst + ((size_t)g * nb32 + b128 * 4 + s) * 64;
                        memset(qs + r * 4, 0, 4);
                        memset(qs + 32 + r * 4, 0, 4);
                    }
                    continue;
                }
                const block_ptq1_0 *blk = &w[(size_t)row * nb128 + b128];
                d[r] = blk->d;
                uint8_t u[QK_PTQ1_0];
                unsigned power = 1;
                for (int p = 0; p < 5; p++, power *= 3) {
                    for (int j = 0; j < 16; j++) u[p * 16 + j]      = (uint8_t)(ptq_trit(blk->qs[j], power) + 1);
                    for (int j = 0; j < 8; j++)  u[80 + p * 8 + j]  = (uint8_t)(ptq_trit(blk->qs[16 + j], power) + 1);
                    if (p < 4) for (int j = 0; j < 2; j++) u[120 + p * 2 + j] = (uint8_t)(ptq_trit(blk->qh[j], power) + 1);
                }
                for (int s = 0; s < 4; s++) {
                    const uint8_t *us = u + s * 32;
                    uint8_t *qs = qs_dst + ((size_t)g * nb32 + b128 * 4 + s) * 64;
                    for (int k = 0; k < 4; k++) {
                        qs[r * 4 + k]      = (uint8_t)(us[k]     | (us[8 + k] << 2)  | (us[16 + k] << 4) | (us[24 + k] << 6));
                        qs[32 + r * 4 + k] = (uint8_t)(us[4 + k] | (us[12 + k] << 2) | (us[20 + k] << 4) | (us[28 + k] << 6));
                    }
                }
            }
        }
    }
}

static inline int32_t ptq_rep_row_dot32(const uint8_t *qs, int r, const block_q8 *a) {
    int32_t acc = -(int32_t)a->sigma;
    for (int k = 0; k < 4; k++) {
        uint8_t b0 = qs[r * 4 + k], b1 = qs[32 + r * 4 + k];
        acc += (int32_t)(b0 & 3)        * a->qs[0 + k]  + (int32_t)((b0 >> 2) & 3) * a->qs[8 + k]
             + (int32_t)((b0 >> 4) & 3) * a->qs[16 + k] + (int32_t)((b0 >> 6) & 3) * a->qs[24 + k]
             + (int32_t)(b1 & 3)        * a->qs[4 + k]  + (int32_t)((b1 >> 2) & 3) * a->qs[12 + k]
             + (int32_t)((b1 >> 4) & 3) * a->qs[20 + k] + (int32_t)((b1 >> 6) & 3) * a->qs[28 + k];
    }
    return acc;
}

void dot8_ptq1_0(int nb32, const uint8_t *wqs, const uint16_t *wd, const block_q8 *a, float out[8]) {
    const int nb128 = nb32 / 4;
#if defined(__AVX2__)
    __m256 sum = _mm256_setzero_ps();
    const __m256i m2 = _mm256_set1_epi8(3);
    for (int b128 = 0; b128 < nb128; b128++) {
        __m256 bsum = _mm256_setzero_ps();
        if ((b128 & 1) == 0) _mm_prefetch((const char *)(wd + (size_t)(b128 + 4) * 8), _MM_HINT_T0);
        for (int s = 0; s < 4; s++) {
            int b = b128 * 4 + s;
            const uint8_t *qs = wqs + (size_t)b * 64;
            _mm_prefetch((const char *)(qs + RP_PF_BLK * 64), _MM_HINT_T0);
            const int8_t *qa = a[b].qs;
            __m256i pk0 = _mm256_loadu_si256((const __m256i *)qs);
            __m256i pk1 = _mm256_loadu_si256((const __m256i *)(qs + 32));
            __m256i acc0 = _mm256_set1_epi32(-(int32_t)a[b].sigma);
            __m256i acc1 = _mm256_setzero_si256();
            acc0 = q_dp_u8_i8(acc0, _mm256_and_si256(pk0, m2),                        _mm256_set1_epi32(load_i32(qa + 0)));
            acc1 = q_dp_u8_i8(acc1, _mm256_and_si256(pk1, m2),                        _mm256_set1_epi32(load_i32(qa + 4)));
            acc0 = q_dp_u8_i8(acc0, _mm256_and_si256(_mm256_srli_epi16(pk0, 2), m2), _mm256_set1_epi32(load_i32(qa + 8)));
            acc1 = q_dp_u8_i8(acc1, _mm256_and_si256(_mm256_srli_epi16(pk1, 2), m2), _mm256_set1_epi32(load_i32(qa + 12)));
            acc0 = q_dp_u8_i8(acc0, _mm256_and_si256(_mm256_srli_epi16(pk0, 4), m2), _mm256_set1_epi32(load_i32(qa + 16)));
            acc1 = q_dp_u8_i8(acc1, _mm256_and_si256(_mm256_srli_epi16(pk1, 4), m2), _mm256_set1_epi32(load_i32(qa + 20)));
            acc0 = q_dp_u8_i8(acc0, _mm256_and_si256(_mm256_srli_epi16(pk0, 6), m2), _mm256_set1_epi32(load_i32(qa + 24)));
            acc1 = q_dp_u8_i8(acc1, _mm256_and_si256(_mm256_srli_epi16(pk1, 6), m2), _mm256_set1_epi32(load_i32(qa + 28)));
            bsum = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_add_epi32(acc0, acc1)), _mm256_set1_ps(a[b].d), bsum);
        }
        sum = _mm256_fmadd_ps(bsum, load_f16x8(wd + (size_t)b128 * 8), sum);
    }
    _mm256_storeu_ps(out, sum);
#else
    float sum[8] = {0};
    for (int b128 = 0; b128 < nb128; b128++) {
        float bsum[8] = {0};
        for (int s = 0; s < 4; s++) {
            int b = b128 * 4 + s;
            const uint8_t *qs = wqs + (size_t)b * 64;
            for (int r = 0; r < 8; r++) bsum[r] += (float)ptq_rep_row_dot32(qs, r, &a[b]) * a[b].d;
        }
        for (int r = 0; r < 8; r++) sum[r] += bsum[r] * lf_f16_to_f32(wd[(size_t)b128 * 8 + r]);
    }
    memcpy(out, sum, sizeof sum);
#endif
}

void dot16_ptq1_0(int nb32, const uint8_t *wqs0, const uint16_t *wd0,
                  const uint8_t *wqs1, const uint16_t *wd1, const block_q8 *a, float out[16]) {
    const int nb128 = nb32 / 4;
#if defined(__AVX2__)
    __m256 sum0 = _mm256_setzero_ps(), sum1 = _mm256_setzero_ps();
    const __m256i m2 = _mm256_set1_epi8(3);
    for (int b128 = 0; b128 < nb128; b128++) {
        __m256 bsum0 = _mm256_setzero_ps(), bsum1 = _mm256_setzero_ps();
        if ((b128 & 1) == 0) {
            _mm_prefetch((const char *)(wd0 + (size_t)(b128 + 4) * 8), _MM_HINT_T0);
            _mm_prefetch((const char *)(wd1 + (size_t)(b128 + 4) * 8), _MM_HINT_T0);
        }
        for (int s = 0; s < 4; s++) {
            int b = b128 * 4 + s;
            const uint8_t *qs0 = wqs0 + (size_t)b * 64, *qs1 = wqs1 + (size_t)b * 64;
            _mm_prefetch((const char *)(qs0 + RP_PF_BLK * 64), _MM_HINT_T0);
            _mm_prefetch((const char *)(qs1 + RP_PF_BLK * 64), _MM_HINT_T0);
            const int8_t *qa = a[b].qs;
            __m256i a00 = _mm256_set1_epi32(-(int32_t)a[b].sigma), a01 = _mm256_setzero_si256();
            __m256i a10 = a00, a11 = a01;

            __m256i p0l = _mm256_loadu_si256((const __m256i *)qs0);
            __m256i p1l = _mm256_loadu_si256((const __m256i *)qs1);
            for (int k = 0; k < 4; k++) {
                __m256i q = _mm256_set1_epi32(load_i32(qa + k * 8));
                __m256i u0 = _mm256_and_si256(k ? _mm256_srli_epi16(p0l, k * 2) : p0l, m2);
                __m256i u1 = _mm256_and_si256(k ? _mm256_srli_epi16(p1l, k * 2) : p1l, m2);
                a00 = q_dp_u8_i8(a00, u0, q);
                a10 = q_dp_u8_i8(a10, u1, q);
            }
            __m256i p0h = _mm256_loadu_si256((const __m256i *)(qs0 + 32));
            __m256i p1h = _mm256_loadu_si256((const __m256i *)(qs1 + 32));
            for (int k = 0; k < 4; k++) {
                __m256i q = _mm256_set1_epi32(load_i32(qa + k * 8 + 4));
                __m256i u0 = _mm256_and_si256(k ? _mm256_srli_epi16(p0h, k * 2) : p0h, m2);
                __m256i u1 = _mm256_and_si256(k ? _mm256_srli_epi16(p1h, k * 2) : p1h, m2);
                a01 = q_dp_u8_i8(a01, u0, q);
                a11 = q_dp_u8_i8(a11, u1, q);
            }

            __m256 ad = _mm256_set1_ps(a[b].d);
            bsum0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_add_epi32(a00, a01)), ad, bsum0);
            bsum1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_add_epi32(a10, a11)), ad, bsum1);
        }
        sum0 = _mm256_fmadd_ps(bsum0, load_f16x8(wd0 + (size_t)b128 * 8), sum0);
        sum1 = _mm256_fmadd_ps(bsum1, load_f16x8(wd1 + (size_t)b128 * 8), sum1);
    }
    _mm256_storeu_ps(out, sum0);
    _mm256_storeu_ps(out + 8, sum1);
#else
    dot8_ptq1_0(nb32, wqs0, wd0, a, out);
    dot8_ptq1_0(nb32, wqs1, wd1, a, out + 8);
#endif
}

void gemm8_ptq1_0(int nb32, const uint8_t *wqs, const uint16_t *wd,
                  const block_q8 *a, int astride, int ntok, float *y, int ldy, int r_off, int nout) {
    if (ntok <= 0) return;
    if (ntok == 1) {
        if (r_off == 0 && nout == 8) {
            dot8_ptq1_0(nb32, wqs, wd, a, y);
        } else {
            float tmp[8];
            dot8_ptq1_0(nb32, wqs, wd, a, tmp);
            memcpy(y, tmp + r_off, (size_t)nout * sizeof(float));
        }
        return;
    }
    const int nb128 = nb32 / 4;
#if defined(__AVX2__)
    const __m256i m2 = _mm256_set1_epi8(3);
    for (int tb = 0; tb < ntok; tb += 4) {
        int nbt = ntok - tb < 4 ? ntok - tb : 4;
        __m256 sum[4];
        for (int t = 0; t < nbt; t++) sum[t] = _mm256_setzero_ps();
        const block_q8 *ab = a + (size_t)tb * astride;
        for (int b128 = 0; b128 < nb128; b128++) {
            __m256 bsum[4];
            for (int t = 0; t < nbt; t++) bsum[t] = _mm256_setzero_ps();
            if ((b128 & 1) == 0) _mm_prefetch((const char *)(wd + (size_t)(b128 + 4) * 8), _MM_HINT_T0);
            for (int s = 0; s < 4; s++) {
                int b = b128 * 4 + s;
                const uint8_t *qs = wqs + (size_t)b * 64;
                _mm_prefetch((const char *)(qs + RP_PF_BLK * 64), _MM_HINT_T0);
                __m256i ac[4];
                for (int t = 0; t < nbt; t++)
                    ac[t] = _mm256_set1_epi32(-(int32_t)ab[(size_t)t * astride + b].sigma);
                __m256i p = _mm256_loadu_si256((const __m256i *)qs);
                for (int k = 0; k < 4; k++) {
                    __m256i u = _mm256_and_si256(k ? _mm256_srli_epi16(p, k * 2) : p, m2);
                    int off = k * 8;
                    for (int t = 0; t < nbt; t++)
                        ac[t] = q_dp_u8_i8(ac[t], u, _mm256_set1_epi32(load_i32(ab[(size_t)t * astride + b].qs + off)));
                }
                p = _mm256_loadu_si256((const __m256i *)(qs + 32));
                for (int k = 0; k < 4; k++) {
                    __m256i u = _mm256_and_si256(k ? _mm256_srli_epi16(p, k * 2) : p, m2);
                    int off = k * 8 + 4;
                    for (int t = 0; t < nbt; t++)
                        ac[t] = q_dp_u8_i8(ac[t], u, _mm256_set1_epi32(load_i32(ab[(size_t)t * astride + b].qs + off)));
                }
                for (int t = 0; t < nbt; t++)
                    bsum[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ac[t]),
                                              _mm256_set1_ps(ab[(size_t)t * astride + b].d), bsum[t]);
            }
            __m256 wd_v = load_f16x8(wd + (size_t)b128 * 8);
            for (int t = 0; t < nbt; t++) sum[t] = _mm256_fmadd_ps(bsum[t], wd_v, sum[t]);
        }
        if (r_off == 0 && nout == 8) {
            for (int t = 0; t < nbt; t++) _mm256_storeu_ps(y + (size_t)(tb + t) * ldy, sum[t]);
        } else {
            for (int t = 0; t < nbt; t++) {
                float tmp[8]; _mm256_storeu_ps(tmp, sum[t]);
                memcpy(y + (size_t)(tb + t) * ldy, tmp + r_off, (size_t)nout * sizeof(float));
            }
        }
    }
#else
    for (int t = 0; t < ntok; t++) {
        float tmp[8];
        dot8_ptq1_0(nb32, wqs, wd, a + (size_t)t * astride, tmp);
        memcpy(y + (size_t)t * ldy, tmp + r_off, (size_t)nout * sizeof(float));
    }
#endif
}

#if defined(__AVX2__)
static void gemm16_ptq1_0_2(int nb32, const uint8_t *wqs0, const uint16_t *wd0,
                            const uint8_t *wqs1, const uint16_t *wd1,
                            const block_q8 *a0, const block_q8 *a1,
                            float *y0, float *y1) {
    const int nb128 = nb32 / 4;
    const __m256i m2 = _mm256_set1_epi8(3);
    __m256 sum00 = _mm256_setzero_ps(), sum01 = _mm256_setzero_ps();
    __m256 sum10 = _mm256_setzero_ps(), sum11 = _mm256_setzero_ps();
    for (int b128 = 0; b128 < nb128; b128++) {
        __m256 bsum00 = _mm256_setzero_ps(), bsum01 = _mm256_setzero_ps();
        __m256 bsum10 = _mm256_setzero_ps(), bsum11 = _mm256_setzero_ps();
        if ((b128 & 1) == 0) {
            _mm_prefetch((const char *)(wd0 + (size_t)(b128 + 4) * 8), _MM_HINT_T0);
            _mm_prefetch((const char *)(wd1 + (size_t)(b128 + 4) * 8), _MM_HINT_T0);
        }
        for (int s = 0; s < 4; s++) {
            int b = b128 * 4 + s;
            const uint8_t *qs0 = wqs0 + (size_t)b * 64, *qs1 = wqs1 + (size_t)b * 64;
            _mm_prefetch((const char *)(qs0 + RP_PF_BLK * 64), _MM_HINT_T0);
            _mm_prefetch((const char *)(qs1 + RP_PF_BLK * 64), _MM_HINT_T0);
            const block_q8 *at0 = a0 + b, *at1 = a1 + b;
            const int8_t *qa0 = at0->qs, *qa1 = at1->qs;
            __m256i ac00 = _mm256_set1_epi32(-(int32_t)at0->sigma), ac10 = ac00;
            __m256i ac01 = _mm256_set1_epi32(-(int32_t)at1->sigma), ac11 = ac01;
            __m256 ad0 = _mm256_set1_ps(at0->d);
            __m256 ad1 = _mm256_set1_ps(at1->d);

            __m256i p0 = _mm256_loadu_si256((const __m256i *)qs0);
            __m256i p1 = _mm256_loadu_si256((const __m256i *)qs1);
            for (int k = 0; k < 4; k++) {
                int off = k * 8;
                __m256i u0 = _mm256_and_si256(k ? _mm256_srli_epi16(p0, k * 2) : p0, m2);
                __m256i u1 = _mm256_and_si256(k ? _mm256_srli_epi16(p1, k * 2) : p1, m2);
                __m256i q = _mm256_set1_epi32(load_i32(qa0 + off));
                ac00 = q_dp_u8_i8(ac00, u0, q); ac10 = q_dp_u8_i8(ac10, u1, q);
                q = _mm256_set1_epi32(load_i32(qa1 + off));
                ac01 = q_dp_u8_i8(ac01, u0, q); ac11 = q_dp_u8_i8(ac11, u1, q);
            }
            p0 = _mm256_loadu_si256((const __m256i *)(qs0 + 32));
            p1 = _mm256_loadu_si256((const __m256i *)(qs1 + 32));
            for (int k = 0; k < 4; k++) {
                int off = k * 8 + 4;
                __m256i u0 = _mm256_and_si256(k ? _mm256_srli_epi16(p0, k * 2) : p0, m2);
                __m256i u1 = _mm256_and_si256(k ? _mm256_srli_epi16(p1, k * 2) : p1, m2);
                __m256i q = _mm256_set1_epi32(load_i32(qa0 + off));
                ac00 = q_dp_u8_i8(ac00, u0, q); ac10 = q_dp_u8_i8(ac10, u1, q);
                q = _mm256_set1_epi32(load_i32(qa1 + off));
                ac01 = q_dp_u8_i8(ac01, u0, q); ac11 = q_dp_u8_i8(ac11, u1, q);
            }

            bsum00 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ac00), ad0, bsum00);
            bsum01 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ac01), ad1, bsum01);
            bsum10 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ac10), ad0, bsum10);
            bsum11 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ac11), ad1, bsum11);
        }
        __m256 w0 = load_f16x8(wd0 + (size_t)b128 * 8);
        __m256 w1 = load_f16x8(wd1 + (size_t)b128 * 8);
        sum00 = _mm256_fmadd_ps(bsum00, w0, sum00);
        sum01 = _mm256_fmadd_ps(bsum01, w0, sum01);
        sum10 = _mm256_fmadd_ps(bsum10, w1, sum10);
        sum11 = _mm256_fmadd_ps(bsum11, w1, sum11);
    }
    _mm256_storeu_ps(y0,     sum00);
    _mm256_storeu_ps(y0 + 8, sum10);
    _mm256_storeu_ps(y1,     sum01);
    _mm256_storeu_ps(y1 + 8, sum11);
}

static void gemm16_ptq1_0_3(int nb32, const uint8_t *wqs0, const uint16_t *wd0,
                            const uint8_t *wqs1, const uint16_t *wd1,
                            const block_q8 *a, int astride, float *y, int ldy) {
    const int nb128 = nb32 / 4;
    const __m256i m2 = _mm256_set1_epi8(3);
    __m256 sum0[3], sum1[3];
    for (int t = 0; t < 3; t++) { sum0[t] = _mm256_setzero_ps(); sum1[t] = _mm256_setzero_ps(); }
    const block_q8 *a0 = a, *a1 = a + astride, *a2 = a + 2 * astride;
    for (int b128 = 0; b128 < nb128; b128++) {
        __m256 bsum00 = _mm256_setzero_ps(), bsum01 = _mm256_setzero_ps(), bsum02 = _mm256_setzero_ps();
        __m256 bsum10 = _mm256_setzero_ps(), bsum11 = _mm256_setzero_ps(), bsum12 = _mm256_setzero_ps();
        if ((b128 & 1) == 0) {
            _mm_prefetch((const char *)(wd0 + (size_t)(b128 + 4) * 8), _MM_HINT_T0);
            _mm_prefetch((const char *)(wd1 + (size_t)(b128 + 4) * 8), _MM_HINT_T0);
        }
        for (int s = 0; s < 4; s++) {
            int b = b128 * 4 + s;
            const uint8_t *qs0 = wqs0 + (size_t)b * 64, *qs1 = wqs1 + (size_t)b * 64;
            _mm_prefetch((const char *)(qs0 + RP_PF_BLK * 64), _MM_HINT_T0);
            _mm_prefetch((const char *)(qs1 + RP_PF_BLK * 64), _MM_HINT_T0);
            const int8_t *qa0 = a0[b].qs, *qa1 = a1[b].qs, *qa2 = a2[b].qs;
            __m256i ac00 = _mm256_set1_epi32(-(int32_t)a0[b].sigma), ac10 = ac00;
            __m256i ac01 = _mm256_set1_epi32(-(int32_t)a1[b].sigma), ac11 = ac01;
            __m256i ac02 = _mm256_set1_epi32(-(int32_t)a2[b].sigma), ac12 = ac02;

            __m256i p0 = _mm256_loadu_si256((const __m256i *)qs0);
            __m256i p1 = _mm256_loadu_si256((const __m256i *)qs1);
            for (int k = 0; k < 4; k++) {
                int off = k * 8;
                __m256i u0 = _mm256_and_si256(k ? _mm256_srli_epi16(p0, k * 2) : p0, m2);
                __m256i u1 = _mm256_and_si256(k ? _mm256_srli_epi16(p1, k * 2) : p1, m2);
                __m256i q = _mm256_set1_epi32(load_i32(qa0 + off));
                ac00 = q_dp_u8_i8(ac00, u0, q); ac10 = q_dp_u8_i8(ac10, u1, q);
                q = _mm256_set1_epi32(load_i32(qa1 + off));
                ac01 = q_dp_u8_i8(ac01, u0, q); ac11 = q_dp_u8_i8(ac11, u1, q);
                q = _mm256_set1_epi32(load_i32(qa2 + off));
                ac02 = q_dp_u8_i8(ac02, u0, q); ac12 = q_dp_u8_i8(ac12, u1, q);
            }
            p0 = _mm256_loadu_si256((const __m256i *)(qs0 + 32));
            p1 = _mm256_loadu_si256((const __m256i *)(qs1 + 32));
            for (int k = 0; k < 4; k++) {
                int off = k * 8 + 4;
                __m256i u0 = _mm256_and_si256(k ? _mm256_srli_epi16(p0, k * 2) : p0, m2);
                __m256i u1 = _mm256_and_si256(k ? _mm256_srli_epi16(p1, k * 2) : p1, m2);
                __m256i q = _mm256_set1_epi32(load_i32(qa0 + off));
                ac00 = q_dp_u8_i8(ac00, u0, q); ac10 = q_dp_u8_i8(ac10, u1, q);
                q = _mm256_set1_epi32(load_i32(qa1 + off));
                ac01 = q_dp_u8_i8(ac01, u0, q); ac11 = q_dp_u8_i8(ac11, u1, q);
                q = _mm256_set1_epi32(load_i32(qa2 + off));
                ac02 = q_dp_u8_i8(ac02, u0, q); ac12 = q_dp_u8_i8(ac12, u1, q);
            }
            __m256 d0 = _mm256_set1_ps(a0[b].d), d1 = _mm256_set1_ps(a1[b].d), d2 = _mm256_set1_ps(a2[b].d);
            bsum00 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ac00), d0, bsum00);
            bsum01 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ac01), d1, bsum01);
            bsum02 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ac02), d2, bsum02);
            bsum10 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ac10), d0, bsum10);
            bsum11 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ac11), d1, bsum11);
            bsum12 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ac12), d2, bsum12);
        }
        __m256 w0 = load_f16x8(wd0 + (size_t)b128 * 8), w1 = load_f16x8(wd1 + (size_t)b128 * 8);
        sum0[0] = _mm256_fmadd_ps(bsum00, w0, sum0[0]); sum1[0] = _mm256_fmadd_ps(bsum10, w1, sum1[0]);
        sum0[1] = _mm256_fmadd_ps(bsum01, w0, sum0[1]); sum1[1] = _mm256_fmadd_ps(bsum11, w1, sum1[1]);
        sum0[2] = _mm256_fmadd_ps(bsum02, w0, sum0[2]); sum1[2] = _mm256_fmadd_ps(bsum12, w1, sum1[2]);
    }
    for (int t = 0; t < 3; t++) {
        _mm256_storeu_ps(y + (size_t)t * ldy, sum0[t]);
        _mm256_storeu_ps(y + (size_t)t * ldy + 8, sum1[t]);
    }
}

static void gemm16_ptq1_0_4(int nb32, const uint8_t *wqs0, const uint16_t *wd0,
                            const uint8_t *wqs1, const uint16_t *wd1,
                            const block_q8 *a, int astride, float *y, int ldy) {
    const int nb128 = nb32 / 4;
    const __m256i m2 = _mm256_set1_epi8(3);
    __m256 sum0[4], sum1[4];
    for (int t = 0; t < 4; t++) { sum0[t] = _mm256_setzero_ps(); sum1[t] = _mm256_setzero_ps(); }
    const block_q8 *a0 = a, *a1 = a + astride, *a2 = a + 2 * astride, *a3 = a + 3 * astride;
    for (int b128 = 0; b128 < nb128; b128++) {
        __m256 bsum00 = _mm256_setzero_ps(), bsum01 = _mm256_setzero_ps(), bsum02 = _mm256_setzero_ps(), bsum03 = _mm256_setzero_ps();
        __m256 bsum10 = _mm256_setzero_ps(), bsum11 = _mm256_setzero_ps(), bsum12 = _mm256_setzero_ps(), bsum13 = _mm256_setzero_ps();
        if ((b128 & 1) == 0) {
            _mm_prefetch((const char *)(wd0 + (size_t)(b128 + 4) * 8), _MM_HINT_T0);
            _mm_prefetch((const char *)(wd1 + (size_t)(b128 + 4) * 8), _MM_HINT_T0);
        }
        for (int s = 0; s < 4; s++) {
            int b = b128 * 4 + s;
            const uint8_t *qs0 = wqs0 + (size_t)b * 64, *qs1 = wqs1 + (size_t)b * 64;
            _mm_prefetch((const char *)(qs0 + RP_PF_BLK * 64), _MM_HINT_T0);
            _mm_prefetch((const char *)(qs1 + RP_PF_BLK * 64), _MM_HINT_T0);
            const int8_t *qa0 = a0[b].qs, *qa1 = a1[b].qs, *qa2 = a2[b].qs, *qa3 = a3[b].qs;
            __m256i ac00 = _mm256_set1_epi32(-(int32_t)a0[b].sigma), ac10 = ac00;
            __m256i ac01 = _mm256_set1_epi32(-(int32_t)a1[b].sigma), ac11 = ac01;
            __m256i ac02 = _mm256_set1_epi32(-(int32_t)a2[b].sigma), ac12 = ac02;
            __m256i ac03 = _mm256_set1_epi32(-(int32_t)a3[b].sigma), ac13 = ac03;
            __m256i p0 = _mm256_loadu_si256((const __m256i *)qs0);
            __m256i p1 = _mm256_loadu_si256((const __m256i *)qs1);
            for (int k = 0; k < 4; k++) {
                int off = k * 8;
                __m256i u0 = _mm256_and_si256(k ? _mm256_srli_epi16(p0, k * 2) : p0, m2);
                __m256i u1 = _mm256_and_si256(k ? _mm256_srli_epi16(p1, k * 2) : p1, m2);
                __m256i q = _mm256_set1_epi32(load_i32(qa0 + off));
                ac00 = q_dp_u8_i8(ac00, u0, q); ac10 = q_dp_u8_i8(ac10, u1, q);
                q = _mm256_set1_epi32(load_i32(qa1 + off));
                ac01 = q_dp_u8_i8(ac01, u0, q); ac11 = q_dp_u8_i8(ac11, u1, q);
                q = _mm256_set1_epi32(load_i32(qa2 + off));
                ac02 = q_dp_u8_i8(ac02, u0, q); ac12 = q_dp_u8_i8(ac12, u1, q);
                q = _mm256_set1_epi32(load_i32(qa3 + off));
                ac03 = q_dp_u8_i8(ac03, u0, q); ac13 = q_dp_u8_i8(ac13, u1, q);
            }
            p0 = _mm256_loadu_si256((const __m256i *)(qs0 + 32));
            p1 = _mm256_loadu_si256((const __m256i *)(qs1 + 32));
            for (int k = 0; k < 4; k++) {
                int off = k * 8 + 4;
                __m256i u0 = _mm256_and_si256(k ? _mm256_srli_epi16(p0, k * 2) : p0, m2);
                __m256i u1 = _mm256_and_si256(k ? _mm256_srli_epi16(p1, k * 2) : p1, m2);
                __m256i q = _mm256_set1_epi32(load_i32(qa0 + off));
                ac00 = q_dp_u8_i8(ac00, u0, q); ac10 = q_dp_u8_i8(ac10, u1, q);
                q = _mm256_set1_epi32(load_i32(qa1 + off));
                ac01 = q_dp_u8_i8(ac01, u0, q); ac11 = q_dp_u8_i8(ac11, u1, q);
                q = _mm256_set1_epi32(load_i32(qa2 + off));
                ac02 = q_dp_u8_i8(ac02, u0, q); ac12 = q_dp_u8_i8(ac12, u1, q);
                q = _mm256_set1_epi32(load_i32(qa3 + off));
                ac03 = q_dp_u8_i8(ac03, u0, q); ac13 = q_dp_u8_i8(ac13, u1, q);
            }
            __m256 d0 = _mm256_set1_ps(a0[b].d), d1 = _mm256_set1_ps(a1[b].d);
            __m256 d2 = _mm256_set1_ps(a2[b].d), d3 = _mm256_set1_ps(a3[b].d);
            bsum00 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ac00), d0, bsum00);
            bsum01 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ac01), d1, bsum01);
            bsum02 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ac02), d2, bsum02);
            bsum03 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ac03), d3, bsum03);
            bsum10 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ac10), d0, bsum10);
            bsum11 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ac11), d1, bsum11);
            bsum12 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ac12), d2, bsum12);
            bsum13 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ac13), d3, bsum13);
        }
        __m256 w0 = load_f16x8(wd0 + (size_t)b128 * 8), w1 = load_f16x8(wd1 + (size_t)b128 * 8);
        sum0[0] = _mm256_fmadd_ps(bsum00, w0, sum0[0]); sum1[0] = _mm256_fmadd_ps(bsum10, w1, sum1[0]);
        sum0[1] = _mm256_fmadd_ps(bsum01, w0, sum0[1]); sum1[1] = _mm256_fmadd_ps(bsum11, w1, sum1[1]);
        sum0[2] = _mm256_fmadd_ps(bsum02, w0, sum0[2]); sum1[2] = _mm256_fmadd_ps(bsum12, w1, sum1[2]);
        sum0[3] = _mm256_fmadd_ps(bsum03, w0, sum0[3]); sum1[3] = _mm256_fmadd_ps(bsum13, w1, sum1[3]);
    }
    for (int t = 0; t < 4; t++) {
        _mm256_storeu_ps(y + (size_t)t * ldy, sum0[t]);
        _mm256_storeu_ps(y + (size_t)t * ldy + 8, sum1[t]);
    }
}
#endif

void gemm16_ptq1_0(int nb32, const uint8_t *wqs0, const uint16_t *wd0,
                   const uint8_t *wqs1, const uint16_t *wd1,
                   const block_q8 *a, int astride, int ntok, float *y, int ldy) {
    if (ntok <= 0) return;
    if (ntok == 1) { dot16_ptq1_0(nb32, wqs0, wd0, wqs1, wd1, a, y); return; }
#if defined(__AVX2__)
    if (ntok == 2) { gemm16_ptq1_0_2(nb32, wqs0, wd0, wqs1, wd1, a, a + astride, y, y + ldy); return; }
    if (ntok == 3) { gemm16_ptq1_0_3(nb32, wqs0, wd0, wqs1, wd1, a, astride, y, ldy); return; }
    int tb = 0;
    for (; tb + 4 <= ntok; tb += 4)
        gemm16_ptq1_0_4(nb32, wqs0, wd0, wqs1, wd1, a + (size_t)tb * astride, astride, y + (size_t)tb * ldy, ldy);
    if (ntok - tb == 3) {
        gemm16_ptq1_0_3(nb32, wqs0, wd0, wqs1, wd1, a + (size_t)tb * astride, astride, y + (size_t)tb * ldy, ldy);
        tb += 3;
    } else if (ntok - tb >= 2) {
        gemm16_ptq1_0_2(nb32, wqs0, wd0, wqs1, wd1,
                        a + (size_t)tb * astride, a + (size_t)(tb + 1) * astride,
                        y + (size_t)tb * ldy, y + (size_t)(tb + 1) * ldy);
        tb += 2;
    }
    if (tb < ntok)
        dot16_ptq1_0(nb32, wqs0, wd0, wqs1, wd1, a + (size_t)tb * astride, y + (size_t)tb * ldy);
#else
    gemm8_ptq1_0(nb32, wqs0, wd0, a, astride, ntok, y, ldy, 0, 8);
    gemm8_ptq1_0(nb32, wqs1, wd1, a, astride, ntok, y + 8, ldy, 0, 8);
#endif
}

/* ---------- NVFP4 direct-mmap & 8-row repacked kernels ---------- */
void repack_nvfp4(const block_nvfp4 *w, int nb64, int out, uint8_t *qs_dst, uint16_t *d_dst) {
    const int nb32 = nb64 * 2;
    const int groups = (out + 7) / 8;
    for (int g = 0; g < groups; g++) {
        for (int b32 = 0; b32 < nb32; b32++) {
            int b64 = b32 >> 1;
            int half = b32 & 1;
            uint8_t *qp = qs_dst + ((size_t)g * nb32 + b32) * 128;
            uint16_t *dp = d_dst + ((size_t)g * nb32 + b32) * 8;
            for (int r = 0; r < 8; r++) {
                int row = g * 8 + r;
                if (row < out) {
                    const block_nvfp4 *blk = &w[(size_t)row * nb64 + b64];
                    const uint8_t *src = blk->qs + half * 16;
                    for (int c = 0; c < 4; c++)
                        memcpy(qp + (size_t)c * 32 + r * 4, src + c * 4, 4);
                    dp[r] = (uint16_t)blk->d[half * 2] | ((uint16_t)blk->d[half * 2 + 1] << 8);
                } else {
                    for (int c = 0; c < 4; c++)
                        memset(qp + (size_t)c * 32 + r * 4, 0, 4);
                    dp[r] = 0;
                }
            }
        }
    }
}

#if defined(__AVX2__)
static inline __m256 nvfp4_half_dot_f32(const uint8_t *qs16, uint8_t d0_u8, uint8_t d1_u8,
                                        __m128i lut, __m256 x0, __m256 x1, __m256 x2, __m256 x3) {
    __m128i raw = _mm_loadu_si128((const __m128i *)qs16);
    __m128i m = _mm_set1_epi8(15);
    __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(raw, m));
    __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), m));
    /* sub0 = [lo[0..7], hi[0..7]], sub1 = [lo[8..15], hi[8..15]] */
    __m128i sub0 = _mm_unpacklo_epi64(lo, hi);
    __m128i sub1 = _mm_unpackhi_epi64(lo, hi);
    __m256 q0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(sub0));
    __m256 q1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_bsrli_si128(sub0, 8)));
    __m256 q2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(sub1));
    __m256 q3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_bsrli_si128(sub1, 8)));
    __m256 s0 = _mm256_fmadd_ps(q0, x0, _mm256_mul_ps(q1, x1));
    __m256 s1 = _mm256_fmadd_ps(q2, x2, _mm256_mul_ps(q3, x3));
    return _mm256_fmadd_ps(s0, _mm256_set1_ps(ue4m3_fast(d0_u8)),
                           _mm256_mul_ps(s1, _mm256_set1_ps(ue4m3_fast(d1_u8))));
}
#endif

float dot_nvfp4_f32(int nb64, const block_nvfp4 *w, const float *a) {
#if defined(__AVX2__)
    __m256 acc = _mm256_setzero_ps();
    const __m128i lut = _mm_loadu_si128((const __m128i *)kvalues_fp4);
    for (int b = 0; b < nb64; b++) {
        const float *x = a + (size_t)b * QK_NVFP4;
        acc = _mm256_add_ps(acc, nvfp4_half_dot_f32(w[b].qs, w[b].d[0], w[b].d[1], lut,
                                                      _mm256_loadu_ps(x), _mm256_loadu_ps(x + 8),
                                                      _mm256_loadu_ps(x + 16), _mm256_loadu_ps(x + 24)));
        acc = _mm256_add_ps(acc, nvfp4_half_dot_f32(w[b].qs + 16, w[b].d[2], w[b].d[3], lut,
                                                      _mm256_loadu_ps(x + 32), _mm256_loadu_ps(x + 40),
                                                      _mm256_loadu_ps(x + 48), _mm256_loadu_ps(x + 56)));
    }
    return hsum256(acc);
#else
    float acc = 0.0f;
    for (int b = 0; b < nb64; b++) {
        for (int s = 0; s < 4; s++) {
            float d = ue4m3_fast(w[b].d[s]), sum = 0.0f;
            const float *x = a + (size_t)b * QK_NVFP4 + (size_t)s * QK_NVFP4_SUB;
            const uint8_t *qs = w[b].qs + s * (QK_NVFP4_SUB / 2);
            for (int j = 0; j < QK_NVFP4_SUB / 2; j++) {
                sum = fmaf((float)kvalues_fp4[qs[j] & 15], x[j], sum);
                sum = fmaf((float)kvalues_fp4[qs[j] >> 4], x[j + QK_NVFP4_SUB / 2], sum);
            }
            acc = fmaf(sum, d, acc);
        }
    }
    return acc;
#endif
}

void dot4_nvfp4_f32(int nb64, const block_nvfp4 *w, int stride, const float *a, float out[4]) {
#if defined(__AVX2__)
    __m256 acc0 = _mm256_setzero_ps(), acc1 = acc0, acc2 = acc0, acc3 = acc0;
    const __m128i lut = _mm_loadu_si128((const __m128i *)kvalues_fp4);
    const block_nvfp4 *w0 = w, *w1 = w + stride, *w2 = w + 2 * (size_t)stride, *w3 = w + 3 * (size_t)stride;
    for (int b = 0; b < nb64; b++) {
        const float *x = a + (size_t)b * QK_NVFP4;
        _mm_prefetch((const char *)(w0 + b + 4), _MM_HINT_T0);
        _mm_prefetch((const char *)(w1 + b + 4), _MM_HINT_T0);
        _mm_prefetch((const char *)(w2 + b + 4), _MM_HINT_T0);
        _mm_prefetch((const char *)(w3 + b + 4), _MM_HINT_T0);
        __m256 x0 = _mm256_loadu_ps(x), x1 = _mm256_loadu_ps(x + 8);
        __m256 x2 = _mm256_loadu_ps(x + 16), x3 = _mm256_loadu_ps(x + 24);
        acc0 = _mm256_add_ps(acc0, nvfp4_half_dot_f32(w0[b].qs, w0[b].d[0], w0[b].d[1], lut, x0, x1, x2, x3));
        acc1 = _mm256_add_ps(acc1, nvfp4_half_dot_f32(w1[b].qs, w1[b].d[0], w1[b].d[1], lut, x0, x1, x2, x3));
        acc2 = _mm256_add_ps(acc2, nvfp4_half_dot_f32(w2[b].qs, w2[b].d[0], w2[b].d[1], lut, x0, x1, x2, x3));
        acc3 = _mm256_add_ps(acc3, nvfp4_half_dot_f32(w3[b].qs, w3[b].d[0], w3[b].d[1], lut, x0, x1, x2, x3));
        x0 = _mm256_loadu_ps(x + 32); x1 = _mm256_loadu_ps(x + 40);
        x2 = _mm256_loadu_ps(x + 48); x3 = _mm256_loadu_ps(x + 56);
        acc0 = _mm256_add_ps(acc0, nvfp4_half_dot_f32(w0[b].qs + 16, w0[b].d[2], w0[b].d[3], lut, x0, x1, x2, x3));
        acc1 = _mm256_add_ps(acc1, nvfp4_half_dot_f32(w1[b].qs + 16, w1[b].d[2], w1[b].d[3], lut, x0, x1, x2, x3));
        acc2 = _mm256_add_ps(acc2, nvfp4_half_dot_f32(w2[b].qs + 16, w2[b].d[2], w2[b].d[3], lut, x0, x1, x2, x3));
        acc3 = _mm256_add_ps(acc3, nvfp4_half_dot_f32(w3[b].qs + 16, w3[b].d[2], w3[b].d[3], lut, x0, x1, x2, x3));
    }
    out[0] = hsum256(acc0); out[1] = hsum256(acc1); out[2] = hsum256(acc2); out[3] = hsum256(acc3);
#else
    for (int r = 0; r < 4; r++) out[r] = dot_nvfp4_f32(nb64, w + (size_t)r * stride, a);
#endif
}

#if defined(__AVX2__)
#if Q_HAVE_VNNI
static const uint8_t fp4_u8_lut[16] = {
    12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0
};
static inline __m128i nvfp4_lut128(void) {
    return _mm_loadu_si128((const __m128i *)fp4_u8_lut);
}
static inline __m256i nvfp4_unpack_half_vec(__m128i raw, __m128i lut) {
    __m128i m = _mm_set1_epi8(15);
    __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(raw, m));
    __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), m));
    return _mm256_set_m128i(_mm_unpackhi_epi64(lo, hi), _mm_unpacklo_epi64(lo, hi));
}
static inline __m256i nvfp4_unpack_half(const uint8_t *qs16, __m128i lut) {
    return nvfp4_unpack_half_vec(_mm_loadu_si128((const __m128i *)qs16), lut);
}
static inline __m256i nvfp4_a_bias(const block_q8 *a) {
    __m256i qa = _mm256_loadu_si256((const __m256i *)a->qs);
    return Q_DP8(_mm256_setzero_si256(), _mm256_set1_epi8(12), qa);
}
static inline void nvfp4_half_sums(__m256i wu, const block_q8 *a, __m256i abias, int32_t *s0, int32_t *s1) {
    __m256i qa = _mm256_loadu_si256((const __m256i *)a->qs);
    __m256i diff = _mm256_sub_epi32(Q_DP8(_mm256_setzero_si256(), wu, qa), abias);
    __m128i d_lo = _mm256_castsi256_si128(diff);
    __m128i d_hi = _mm256_extracti128_si256(diff, 1);
    __m128i sum2 = _mm_hadd_epi32(d_lo, d_hi);
    __m128i sum4 = _mm_hadd_epi32(sum2, sum2);
    *s0 = _mm_cvtsi128_si32(sum4);
    *s1 = _mm_extract_epi32(sum4, 1);
}
#else
static inline __m128i nvfp4_lut128(void) {
    return _mm_loadu_si128((const __m128i *)kvalues_fp4);
}
static inline __m256i nvfp4_unpack_half_vec(__m128i raw, __m128i lut) {
    __m128i m = _mm_set1_epi8(15);
    __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(raw, m));
    __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), m));
    return _mm256_set_m128i(_mm_unpackhi_epi64(lo, hi), _mm_unpacklo_epi64(lo, hi));
}
static inline __m256i nvfp4_unpack_half(const uint8_t *qs16, __m128i lut) {
    return nvfp4_unpack_half_vec(_mm_loadu_si128((const __m128i *)qs16), lut);
}
static inline __m256i nvfp4_a_bias(const block_q8 *a) {
    (void)a;
    return _mm256_setzero_si256();
}
static inline void nvfp4_half_sums(__m256i wx, const block_q8 *a, __m256i abias, int32_t *s0, int32_t *s1) {
    (void)abias;
    __m256i w0 = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(wx));
    __m256i w1 = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(wx, 1));
    __m256i a0 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)a->qs));
    __m256i a1 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(a->qs + 16)));
    *s0 = hsum_epi32(_mm256_madd_epi16(w0, a0));
    *s1 = hsum_epi32(_mm256_madd_epi16(w1, a1));
}
#endif
#endif

#if !defined(__AVX2__)
static float dot_nvfp4_q8_ref(int nb64, const block_nvfp4 *w, const block_q8 *a) {
    float acc = 0.0f;
    for (int b = 0; b < nb64; b++) {
        for (int s = 0; s < 4; s++) {
            int q8_idx = 2 * b + (s >> 1);
            int q8_off = (s & 1) * QK_NVFP4_SUB;
            const uint8_t *qs = w[b].qs + s * (QK_NVFP4_SUB / 2);
            int sumi = 0;
            for (int j = 0; j < QK_NVFP4_SUB / 2; j++) {
                sumi += (int)kvalues_fp4[qs[j] & 15] * (int)a[q8_idx].qs[q8_off + j];
                sumi += (int)kvalues_fp4[qs[j] >> 4] * (int)a[q8_idx].qs[q8_off + j + QK_NVFP4_SUB / 2];
            }
            acc = fmaf(ue4m3_fast(w[b].d[s]) * a[q8_idx].d, (float)sumi, acc);
        }
    }
    return acc;
}
#endif

float dot_nvfp4_q8(int nb64, const block_nvfp4 *w, const block_q8 *a) {
#if defined(__AVX2__)
    float acc = 0.0f;
    const __m128i lut = nvfp4_lut128();
    for (int b = 0; b < nb64; b++) {
        const block_q8 *a0 = &a[2 * b], *a1 = &a[2 * b + 1];
        int32_t s0, s1, s2, s3;
        nvfp4_half_sums(nvfp4_unpack_half(w[b].qs, lut), a0, nvfp4_a_bias(a0), &s0, &s1);
        nvfp4_half_sums(nvfp4_unpack_half(w[b].qs + 16, lut), a1, nvfp4_a_bias(a1), &s2, &s3);
        acc = fmaf(a0->d, fmaf(ue4m3_fast(w[b].d[0]), (float)s0, ue4m3_fast(w[b].d[1]) * (float)s1), acc);
        acc = fmaf(a1->d, fmaf(ue4m3_fast(w[b].d[2]), (float)s2, ue4m3_fast(w[b].d[3]) * (float)s3), acc);
    }
    return acc;
#else
    return dot_nvfp4_q8_ref(nb64, w, a);
#endif
}

void dot4_nvfp4_q8(int nb64, const block_nvfp4 *w, int stride, const block_q8 *a, float out[4]) {
#if defined(__AVX2__)
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    const __m128i lut = nvfp4_lut128();
    const block_nvfp4 *w0 = w, *w1 = w + stride, *w2 = w + 2 * (size_t)stride, *w3 = w + 3 * (size_t)stride;
    for (int b = 0; b < nb64; b++) {
        _mm_prefetch((const char *)(w0 + b + 4), _MM_HINT_T0);
        _mm_prefetch((const char *)(w1 + b + 4), _MM_HINT_T0);
        _mm_prefetch((const char *)(w2 + b + 4), _MM_HINT_T0);
        _mm_prefetch((const char *)(w3 + b + 4), _MM_HINT_T0);
        const block_q8 *a0 = &a[2 * b], *a1 = &a[2 * b + 1];
        __m256i ab0 = nvfp4_a_bias(a0), ab1 = nvfp4_a_bias(a1);
        float da0 = a0->d, da1 = a1->d;
        int32_t s0, s1;

        nvfp4_half_sums(nvfp4_unpack_half(w0[b].qs, lut), a0, ab0, &s0, &s1);
        acc0 = fmaf(da0, fmaf(ue4m3_fast(w0[b].d[0]), (float)s0, ue4m3_fast(w0[b].d[1]) * (float)s1), acc0);
        nvfp4_half_sums(nvfp4_unpack_half(w0[b].qs + 16, lut), a1, ab1, &s0, &s1);
        acc0 = fmaf(da1, fmaf(ue4m3_fast(w0[b].d[2]), (float)s0, ue4m3_fast(w0[b].d[3]) * (float)s1), acc0);

        nvfp4_half_sums(nvfp4_unpack_half(w1[b].qs, lut), a0, ab0, &s0, &s1);
        acc1 = fmaf(da0, fmaf(ue4m3_fast(w1[b].d[0]), (float)s0, ue4m3_fast(w1[b].d[1]) * (float)s1), acc1);
        nvfp4_half_sums(nvfp4_unpack_half(w1[b].qs + 16, lut), a1, ab1, &s0, &s1);
        acc1 = fmaf(da1, fmaf(ue4m3_fast(w1[b].d[2]), (float)s0, ue4m3_fast(w1[b].d[3]) * (float)s1), acc1);

        nvfp4_half_sums(nvfp4_unpack_half(w2[b].qs, lut), a0, ab0, &s0, &s1);
        acc2 = fmaf(da0, fmaf(ue4m3_fast(w2[b].d[0]), (float)s0, ue4m3_fast(w2[b].d[1]) * (float)s1), acc2);
        nvfp4_half_sums(nvfp4_unpack_half(w2[b].qs + 16, lut), a1, ab1, &s0, &s1);
        acc2 = fmaf(da1, fmaf(ue4m3_fast(w2[b].d[2]), (float)s0, ue4m3_fast(w2[b].d[3]) * (float)s1), acc2);

        nvfp4_half_sums(nvfp4_unpack_half(w3[b].qs, lut), a0, ab0, &s0, &s1);
        acc3 = fmaf(da0, fmaf(ue4m3_fast(w3[b].d[0]), (float)s0, ue4m3_fast(w3[b].d[1]) * (float)s1), acc3);
        nvfp4_half_sums(nvfp4_unpack_half(w3[b].qs + 16, lut), a1, ab1, &s0, &s1);
        acc3 = fmaf(da1, fmaf(ue4m3_fast(w3[b].d[2]), (float)s0, ue4m3_fast(w3[b].d[3]) * (float)s1), acc3);
    }
    out[0] = acc0; out[1] = acc1; out[2] = acc2; out[3] = acc3;
#else
    for (int r = 0; r < 4; r++) out[r] = dot_nvfp4_q8_ref(nb64, w + (size_t)r * stride, a);
#endif
}

void dot2xN_nvfp4_q8(int nb64, const block_nvfp4 *w, int wstride, const block_q8 *a, int astride, int ntok, float out[][2]) {
#if defined(__AVX2__)
    const __m128i lut = nvfp4_lut128();
    const block_nvfp4 *w0 = w, *w1 = w + wstride;
    for (int t0 = 0; t0 < ntok; t0 += 8) {
        int n = ntok - t0;
        if (n > 8) n = 8;
        float acc0[8] = {0}, acc1[8] = {0};
        for (int b = 0; b < nb64; b++) {
            _mm_prefetch((const char *)(w0 + b + 4), _MM_HINT_T0);
            _mm_prefetch((const char *)(w1 + b + 4), _MM_HINT_T0);
            __m256i w0_lo = nvfp4_unpack_half(w0[b].qs, lut);
            __m256i w0_hi = nvfp4_unpack_half(w0[b].qs + 16, lut);
            __m256i w1_lo = nvfp4_unpack_half(w1[b].qs, lut);
            __m256i w1_hi = nvfp4_unpack_half(w1[b].qs + 16, lut);
            float d00 = ue4m3_fast(w0[b].d[0]), d01 = ue4m3_fast(w0[b].d[1]);
            float d02 = ue4m3_fast(w0[b].d[2]), d03 = ue4m3_fast(w0[b].d[3]);
            float d10 = ue4m3_fast(w1[b].d[0]), d11 = ue4m3_fast(w1[b].d[1]);
            float d12 = ue4m3_fast(w1[b].d[2]), d13 = ue4m3_fast(w1[b].d[3]);
            for (int t = 0; t < n; t++) {
                const block_q8 *at0 = a + (size_t)(t0 + t) * astride + 2 * b;
                const block_q8 *at1 = at0 + 1;
                __m256i ab0 = nvfp4_a_bias(at0), ab1 = nvfp4_a_bias(at1);
                int32_t s0, s1;
                nvfp4_half_sums(w0_lo, at0, ab0, &s0, &s1);
                acc0[t] = fmaf(at0->d, fmaf(d00, (float)s0, d01 * (float)s1), acc0[t]);
                nvfp4_half_sums(w0_hi, at1, ab1, &s0, &s1);
                acc0[t] = fmaf(at1->d, fmaf(d02, (float)s0, d03 * (float)s1), acc0[t]);

                nvfp4_half_sums(w1_lo, at0, ab0, &s0, &s1);
                acc1[t] = fmaf(at0->d, fmaf(d10, (float)s0, d11 * (float)s1), acc1[t]);
                nvfp4_half_sums(w1_hi, at1, ab1, &s0, &s1);
                acc1[t] = fmaf(at1->d, fmaf(d12, (float)s0, d13 * (float)s1), acc1[t]);
            }
        }
        for (int t = 0; t < n; t++) {
            out[t0 + t][0] = acc0[t];
            out[t0 + t][1] = acc1[t];
        }
    }
#else
    for (int t = 0; t < ntok; t++) {
        out[t][0] = dot_nvfp4_q8_ref(nb64, w,           a + (size_t)t * astride);
        out[t][1] = dot_nvfp4_q8_ref(nb64, w + wstride, a + (size_t)t * astride);
    }
#endif
}

#if defined(__AVX2__)
static inline void nvfp4_transpose_8rows(const uint8_t *qp, __m128i rows[8]) {
    __m256i c0 = _mm256_loadu_si256((const __m256i *)(qp + 0));
    __m256i c1 = _mm256_loadu_si256((const __m256i *)(qp + 32));
    __m256i c2 = _mm256_loadu_si256((const __m256i *)(qp + 64));
    __m256i c3 = _mm256_loadu_si256((const __m256i *)(qp + 96));
    __m256i t0 = _mm256_unpacklo_epi32(c0, c1);
    __m256i t1 = _mm256_unpackhi_epi32(c0, c1);
    __m256i t2 = _mm256_unpacklo_epi32(c2, c3);
    __m256i t3 = _mm256_unpackhi_epi32(c2, c3);
    __m256i r04 = _mm256_unpacklo_epi64(t0, t2);
    __m256i r15 = _mm256_unpackhi_epi64(t0, t2);
    __m256i r26 = _mm256_unpacklo_epi64(t1, t3);
    __m256i r37 = _mm256_unpackhi_epi64(t1, t3);
    rows[0] = _mm256_castsi256_si128(r04);
    rows[1] = _mm256_castsi256_si128(r15);
    rows[2] = _mm256_castsi256_si128(r26);
    rows[3] = _mm256_castsi256_si128(r37);
    rows[4] = _mm256_extracti128_si256(r04, 1);
    rows[5] = _mm256_extracti128_si256(r15, 1);
    rows[6] = _mm256_extracti128_si256(r26, 1);
    rows[7] = _mm256_extracti128_si256(r37, 1);
}
#endif

void dot8_nvfp4(int nb32, const uint8_t *wqs, const uint16_t *wd, const block_q8 *a, float out[8]) {
    float acc[8] = {0};
#if defined(__AVX2__)
    const __m128i lut = nvfp4_lut128();
    for (int b = 0; b < nb32; b++) {
        const uint8_t *qp = wqs + (size_t)b * 128;
        _mm_prefetch((const char *)(qp + 512), _MM_HINT_T0);
        const uint16_t *dp = wd + (size_t)b * 8;
        const block_q8 *ab = &a[b];
        __m256i abias = nvfp4_a_bias(ab);
        float da = ab->d;
        __m128i rows[8];
        nvfp4_transpose_8rows(qp, rows);
        for (int r = 0; r < 8; r++) {
            int32_t s0, s1;
            nvfp4_half_sums(nvfp4_unpack_half_vec(rows[r], lut), ab, abias, &s0, &s1);
            acc[r] = fmaf(da, fmaf(ue4m3_fast((uint8_t)(dp[r] & 0xFF)), (float)s0,
                                   ue4m3_fast((uint8_t)(dp[r] >> 8)) * (float)s1), acc[r]);
        }
    }
#else
    for (int b = 0; b < nb32; b++) {
        const uint8_t *qp = wqs + (size_t)b * 128;
        const uint16_t *dp = wd + (size_t)b * 8;
        for (int r = 0; r < 8; r++) {
            uint8_t rq[16];
            for (int c = 0; c < 4; c++) memcpy(rq + c * 4, qp + (size_t)c * 32 + r * 4, 4);
            int s0 = 0, s1 = 0;
            for (int j = 0; j < 8; j++) {
                s0 += (int)kvalues_fp4[rq[j] & 15] * (int)a[b].qs[j];
                s0 += (int)kvalues_fp4[rq[j] >> 4] * (int)a[b].qs[j + 8];
                s1 += (int)kvalues_fp4[rq[j + 8] & 15] * (int)a[b].qs[j + 16];
                s1 += (int)kvalues_fp4[rq[j + 8] >> 4] * (int)a[b].qs[j + 24];
            }
            acc[r] = fmaf(a[b].d, fmaf(ue4m3_fast((uint8_t)(dp[r] & 0xFF)), (float)s0,
                                       ue4m3_fast((uint8_t)(dp[r] >> 8)) * (float)s1), acc[r]);
        }
    }
#endif
    memcpy(out, acc, sizeof acc);
}

void dot16_nvfp4(int nb32, const uint8_t *wqs0, const uint16_t *wd0,
                 const uint8_t *wqs1, const uint16_t *wd1, const block_q8 *a, float out[16]) {
#if defined(__AVX2__)
    float acc[16] = {0};
    const __m128i lut = nvfp4_lut128();
    for (int b = 0; b < nb32; b++) {
        const uint8_t *qp0 = wqs0 + (size_t)b * 128;
        const uint8_t *qp1 = wqs1 + (size_t)b * 128;
        _mm_prefetch((const char *)(qp0 + 512), _MM_HINT_T0);
        _mm_prefetch((const char *)(qp1 + 512), _MM_HINT_T0);
        const uint16_t *dp0 = wd0 + (size_t)b * 8;
        const uint16_t *dp1 = wd1 + (size_t)b * 8;
        const block_q8 *ab = &a[b];
        __m256i abias = nvfp4_a_bias(ab);
        float da = ab->d;
        __m128i rows0[8], rows1[8];
        nvfp4_transpose_8rows(qp0, rows0);
        nvfp4_transpose_8rows(qp1, rows1);
        for (int r = 0; r < 8; r++) {
            int32_t s0, s1;
            nvfp4_half_sums(nvfp4_unpack_half_vec(rows0[r], lut), ab, abias, &s0, &s1);
            acc[r] = fmaf(da, fmaf(ue4m3_fast((uint8_t)(dp0[r] & 0xFF)), (float)s0,
                                   ue4m3_fast((uint8_t)(dp0[r] >> 8)) * (float)s1), acc[r]);
            nvfp4_half_sums(nvfp4_unpack_half_vec(rows1[r], lut), ab, abias, &s0, &s1);
            acc[8 + r] = fmaf(da, fmaf(ue4m3_fast((uint8_t)(dp1[r] & 0xFF)), (float)s0,
                                       ue4m3_fast((uint8_t)(dp1[r] >> 8)) * (float)s1), acc[8 + r]);
        }
    }
    memcpy(out, acc, sizeof acc);
#else
    dot8_nvfp4(nb32, wqs0, wd0, a, out);
    dot8_nvfp4(nb32, wqs1, wd1, a, out + 8);
#endif
}

void gemm8_nvfp4(int nb32, const uint8_t *wqs, const uint16_t *wd,
                 const block_q8 *a, int astride, int ntok, float *y, int ldy, int r_off, int nout) {
    if (ntok <= 0 || nout <= 0) return;
    if (ntok == 1 && r_off == 0 && nout == 8) { dot8_nvfp4(nb32, wqs, wd, a, y); return; }
#if defined(__AVX2__)
    const __m128i lut = nvfp4_lut128();
    for (int t0 = 0; t0 < ntok; t0 += 8) {
        int n = ntok - t0;
        if (n > 8) n = 8;
        float acc[8][8] = {{0}};
        for (int b = 0; b < nb32; b++) {
            const uint8_t *qp = wqs + (size_t)b * 128;
            const uint16_t *dp = wd + (size_t)b * 8;
            __m256i wu[8];
            float d0[8], d1[8];
            for (int r = 0; r < nout; r++) {
                int rr = r_off + r;
                uint8_t rq[16];
                for (int c = 0; c < 4; c++) memcpy(rq + c * 4, qp + (size_t)c * 32 + rr * 4, 4);
                wu[r] = nvfp4_unpack_half(rq, lut);
                d0[r] = ue4m3_fast((uint8_t)(dp[rr] & 0xFF));
                d1[r] = ue4m3_fast((uint8_t)(dp[rr] >> 8));
            }
            for (int t = 0; t < n; t++) {
                const block_q8 *at = a + (size_t)(t0 + t) * astride + b;
                __m256i abias = nvfp4_a_bias(at);
                float da = at->d;
                for (int r = 0; r < nout; r++) {
                    int32_t s0, s1;
                    nvfp4_half_sums(wu[r], at, abias, &s0, &s1);
                    acc[t][r] = fmaf(da, fmaf(d0[r], (float)s0, d1[r] * (float)s1), acc[t][r]);
                }
            }
        }
        for (int t = 0; t < n; t++)
            memcpy(y + (size_t)(t0 + t) * ldy, acc[t], (size_t)nout * sizeof(float));
    }
#else
    for (int t = 0; t < ntok; t++) {
        float o[8];
        dot8_nvfp4(nb32, wqs, wd, a + (size_t)t * astride, o);
        memcpy(y + (size_t)t * ldy, o + r_off, (size_t)nout * sizeof(float));
    }
#endif
}

void gemm16_nvfp4(int nb32, const uint8_t *wqs0, const uint16_t *wd0,
                  const uint8_t *wqs1, const uint16_t *wd1,
                  const block_q8 *a, int astride, int ntok, float *y, int ldy) {
    gemm8_nvfp4(nb32, wqs0, wd0, a, astride, ntok, y, ldy, 0, 8);
    gemm8_nvfp4(nb32, wqs1, wd1, a, astride, ntok, y + 8, ldy, 0, 8);
}

/* ---------- 8-row repacked IQ4_NL (and IQ4_XS) x Q8 kernels ---------- */
void dot8_iq4_nl(int nb, const uint8_t *wqs, const uint16_t *wd, const block_q8 *a, float out[8]) {
#if defined(__AVX2__)
    __m256 sum = _mm256_setzero_ps();
    const __m256i m4 = _mm256_set1_epi8(15);
#if Q_HAVE_VNNI
    const __m256i lut256 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)iq4nl_u8_lut));
#else
    const __m256i lut256 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)kvalues_iq4nl));
#endif
    for (int b = 0; b < nb; b++) {
        const uint8_t *qp = wqs + (size_t)b * 128;
#if Q_HAVE_VNNI
        __m256i ac = _mm256_set1_epi32(-128 * (int32_t)a[b].sigma);
        for (int c = 0; c < 4; c++) {
            __m256i pk = _mm256_loadu_si256((const __m256i *)(qp + c * 32));
            __m256i lo = _mm256_shuffle_epi8(lut256, _mm256_and_si256(pk, m4));
            __m256i hi = _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_srli_epi16(pk, 4), m4));
            ac = Q_DP8(ac, lo, _mm256_set1_epi32(load_i32(a[b].qs + c * 4)));
            ac = Q_DP8(ac, hi, _mm256_set1_epi32(load_i32(a[b].qs + 16 + c * 4)));
        }
#else
        __m256i ac0 = _mm256_setzero_si256(), ac1 = _mm256_setzero_si256();
        for (int c = 0; c < 4; c++) {
            __m256i pk = _mm256_loadu_si256((const __m256i *)(qp + c * 32));
            __m256i lo = _mm256_shuffle_epi8(lut256, _mm256_and_si256(pk, m4));
            __m256i hi = _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_srli_epi16(pk, 4), m4));
            __m256i al = _mm256_cvtepi8_epi16(_mm_set1_epi32(load_i32(a[b].qs + c * 4)));
            __m256i ah = _mm256_cvtepi8_epi16(_mm_set1_epi32(load_i32(a[b].qs + 16 + c * 4)));
            ac0 = _mm256_add_epi32(ac0, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm256_castsi256_si128(lo)), al));
            ac0 = _mm256_add_epi32(ac0, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm256_castsi256_si128(hi)), ah));
            ac1 = _mm256_add_epi32(ac1, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm256_extracti128_si256(lo, 1)), al));
            ac1 = _mm256_add_epi32(ac1, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm256_extracti128_si256(hi, 1)), ah));
        }
        __m256i h = _mm256_hadd_epi32(ac0, ac1);
        __m256i ac = _mm256_permute4x64_epi64(h, 0xD8);
#endif
        __m256 ws = _mm256_mul_ps(load_f16x8(wd + (size_t)b * 8), _mm256_set1_ps(a[b].d));
        sum = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ac), ws, sum);
    }
    _mm256_storeu_ps(out, sum);
#else
    for (int r = 0; r < 8; r++) {
        float acc = 0.0f;
        for (int b = 0; b < nb; b++) {
            const uint8_t *qp = wqs + (size_t)b * 128;
            int s = 0;
            for (int c = 0; c < 4; c++) {
                for (int k = 0; k < 4; k++) {
                    uint8_t byte = qp[c * 32 + r * 4 + k];
                    s += (int)kvalues_iq4nl[byte & 15] * (int)a[b].qs[c * 4 + k];
                    s += (int)kvalues_iq4nl[byte >> 4] * (int)a[b].qs[16 + c * 4 + k];
                }
            }
            acc = fmaf(lf_f16_to_f32(wd[(size_t)b * 8 + r]) * a[b].d, (float)s, acc);
        }
        out[r] = acc;
    }
#endif
}

void dot16_iq4_nl(int nb, const uint8_t *wqs0, const uint16_t *wd0,
                  const uint8_t *wqs1, const uint16_t *wd1, const block_q8 *a, float out[16]) {
#if defined(__AVX2__) && Q_HAVE_VNNI
    __m256 sum0 = _mm256_setzero_ps(), sum1 = _mm256_setzero_ps();
    const __m256i m4 = _mm256_set1_epi8(15);
    const __m256i lut256 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)iq4nl_u8_lut));
    for (int b = 0; b < nb; b++) {
        const uint8_t *qp0 = wqs0 + (size_t)b * 128;
        const uint8_t *qp1 = wqs1 + (size_t)b * 128;
        __m256i ac0 = _mm256_set1_epi32(-128 * (int32_t)a[b].sigma), ac1 = ac0;
        for (int c = 0; c < 4; c++) {
            __m256i pk0 = _mm256_loadu_si256((const __m256i *)(qp0 + c * 32));
            __m256i pk1 = _mm256_loadu_si256((const __m256i *)(qp1 + c * 32));
            __m256i al = _mm256_set1_epi32(load_i32(a[b].qs + c * 4));
            __m256i ah = _mm256_set1_epi32(load_i32(a[b].qs + 16 + c * 4));
            ac0 = Q_DP8(ac0, _mm256_shuffle_epi8(lut256, _mm256_and_si256(pk0, m4)), al);
            ac0 = Q_DP8(ac0, _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_srli_epi16(pk0, 4), m4)), ah);
            ac1 = Q_DP8(ac1, _mm256_shuffle_epi8(lut256, _mm256_and_si256(pk1, m4)), al);
            ac1 = Q_DP8(ac1, _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_srli_epi16(pk1, 4), m4)), ah);
        }
        __m256 da = _mm256_set1_ps(a[b].d);
        sum0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ac0), _mm256_mul_ps(load_f16x8(wd0 + (size_t)b * 8), da), sum0);
        sum1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ac1), _mm256_mul_ps(load_f16x8(wd1 + (size_t)b * 8), da), sum1);
    }
    _mm256_storeu_ps(out, sum0);
    _mm256_storeu_ps(out + 8, sum1);
#else
    dot8_iq4_nl(nb, wqs0, wd0, a, out);
    dot8_iq4_nl(nb, wqs1, wd1, a, out + 8);
#endif
}

void gemm8_iq4_nl(int nb, const uint8_t *wqs, const uint16_t *wd,
                  const block_q8 *a, int astride, int ntok, float *y, int ldy, int r_off, int nout) {
    if (ntok <= 0) return;
    if (ntok == 1) {
        if (r_off == 0 && nout == 8) {
            dot8_iq4_nl(nb, wqs, wd, a, y);
        } else {
            float tmp[8];
            dot8_iq4_nl(nb, wqs, wd, a, tmp);
            memcpy(y, tmp + r_off, (size_t)nout * sizeof(float));
        }
        return;
    }
#if defined(__AVX2__) && Q_HAVE_VNNI
    const __m256i m4 = _mm256_set1_epi8(15);
    const __m256i lut256 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)iq4nl_u8_lut));
    for (int t0 = 0; t0 < ntok; t0 += 6) {
        int n = ntok - t0;
        if (n > 6) n = 6;
        __m256 sum[6];
        for (int t = 0; t < n; t++) sum[t] = _mm256_setzero_ps();
        for (int b = 0; b < nb; b++) {
            const uint8_t *qp = wqs + (size_t)b * 128;
            __m256i ac[6];
            for (int t = 0; t < n; t++)
                ac[t] = _mm256_set1_epi32(-128 * (int32_t)a[(size_t)(t0 + t) * astride + b].sigma);
            for (int c = 0; c < 4; c++) {
                __m256i pk = _mm256_loadu_si256((const __m256i *)(qp + c * 32));
                __m256i lo = _mm256_shuffle_epi8(lut256, _mm256_and_si256(pk, m4));
                __m256i hi = _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_srli_epi16(pk, 4), m4));
                for (int t = 0; t < n; t++) {
                    const block_q8 *at = a + (size_t)(t0 + t) * astride + b;
                    ac[t] = Q_DP8(ac[t], lo, _mm256_set1_epi32(load_i32(at->qs + c * 4)));
                    ac[t] = Q_DP8(ac[t], hi, _mm256_set1_epi32(load_i32(at->qs + 16 + c * 4)));
                }
            }
            __m256 wd_v = load_f16x8(wd + (size_t)b * 8);
            for (int t = 0; t < n; t++) {
                float da = a[(size_t)(t0 + t) * astride + b].d;
                sum[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ac[t]), _mm256_mul_ps(wd_v, _mm256_set1_ps(da)), sum[t]);
            }
        }
        if (r_off == 0 && nout == 8) {
            for (int t = 0; t < n; t++) _mm256_storeu_ps(y + (size_t)(t0 + t) * ldy, sum[t]);
        } else {
            float tmp[8];
            for (int t = 0; t < n; t++) {
                _mm256_storeu_ps(tmp, sum[t]);
                memcpy(y + (size_t)(t0 + t) * ldy, tmp + r_off, (size_t)nout * sizeof(float));
            }
        }
    }
#else
    for (int t = 0; t < ntok; t++) {
        float tmp[8];
        dot8_iq4_nl(nb, wqs, wd, a + (size_t)t * astride, tmp);
        memcpy(y + (size_t)t * ldy, tmp + r_off, (size_t)nout * sizeof(float));
    }
#endif
}

void gemm16_iq4_nl(int nb, const uint8_t *wqs0, const uint16_t *wd0,
                   const uint8_t *wqs1, const uint16_t *wd1,
                   const block_q8 *a, int astride, int ntok, float *y, int ldy) {
    gemm8_iq4_nl(nb, wqs0, wd0, a, astride, ntok, y, ldy, 0, 8);
    gemm8_iq4_nl(nb, wqs1, wd1, a, astride, ntok, y + 8, ldy, 0, 8);
}

/* ---------- IQ4_XS direct-mmap & 8-row repacked (into IQ4_NL layout) ---------- */
#if defined(__AVX2__) && defined(__F16C__)
static inline void transpose8x8_u16(const __m128i in[8], __m128i out[8]) {
    __m128i t0 = _mm_unpacklo_epi16(in[0], in[1]), t1 = _mm_unpackhi_epi16(in[0], in[1]);
    __m128i t2 = _mm_unpacklo_epi16(in[2], in[3]), t3 = _mm_unpackhi_epi16(in[2], in[3]);
    __m128i t4 = _mm_unpacklo_epi16(in[4], in[5]), t5 = _mm_unpackhi_epi16(in[4], in[5]);
    __m128i t6 = _mm_unpacklo_epi16(in[6], in[7]), t7 = _mm_unpackhi_epi16(in[6], in[7]);
    __m128i u0 = _mm_unpacklo_epi32(t0, t2), u1 = _mm_unpackhi_epi32(t0, t2);
    __m128i u2 = _mm_unpacklo_epi32(t1, t3), u3 = _mm_unpackhi_epi32(t1, t3);
    __m128i u4 = _mm_unpacklo_epi32(t4, t6), u5 = _mm_unpackhi_epi32(t4, t6);
    __m128i u6 = _mm_unpacklo_epi32(t5, t7), u7 = _mm_unpackhi_epi32(t5, t7);
    out[0] = _mm_unpacklo_epi64(u0, u4); out[1] = _mm_unpackhi_epi64(u0, u4);
    out[2] = _mm_unpacklo_epi64(u1, u5); out[3] = _mm_unpackhi_epi64(u1, u5);
    out[4] = _mm_unpacklo_epi64(u2, u6); out[5] = _mm_unpackhi_epi64(u2, u6);
    out[6] = _mm_unpacklo_epi64(u3, u7); out[7] = _mm_unpackhi_epi64(u3, u7);
}

static inline void transpose8x4_u32_store(const __m128i q[8], uint8_t *dst) {
    __m128i t0 = _mm_unpacklo_epi32(q[0], q[1]), t1 = _mm_unpackhi_epi32(q[0], q[1]);
    __m128i t2 = _mm_unpacklo_epi32(q[2], q[3]), t3 = _mm_unpackhi_epi32(q[2], q[3]);
    __m128i t4 = _mm_unpacklo_epi32(q[4], q[5]), t5 = _mm_unpackhi_epi32(q[4], q[5]);
    __m128i t6 = _mm_unpacklo_epi32(q[6], q[7]), t7 = _mm_unpackhi_epi32(q[6], q[7]);
    __m256i c0 = _mm256_set_m128i(_mm_unpacklo_epi64(t4, t6), _mm_unpacklo_epi64(t0, t2));
    __m256i c1 = _mm256_set_m128i(_mm_unpackhi_epi64(t4, t6), _mm_unpackhi_epi64(t0, t2));
    __m256i c2 = _mm256_set_m128i(_mm_unpacklo_epi64(t5, t7), _mm_unpacklo_epi64(t1, t3));
    __m256i c3 = _mm256_set_m128i(_mm_unpackhi_epi64(t5, t7), _mm_unpackhi_epi64(t1, t3));
    _mm256_storeu_si256((__m256i *)(dst +  0), c0);
    _mm256_storeu_si256((__m256i *)(dst + 32), c1);
    _mm256_storeu_si256((__m256i *)(dst + 64), c2);
    _mm256_storeu_si256((__m256i *)(dst + 96), c3);
}
#endif

void repack_iq4_xs(const block_iq4_xs *w, int nb, int out, uint8_t *qs_dst, uint16_t *d_dst) {
    int groups = (out + 7) / 8, nb_k = nb / 8;
    for (int g = 0; g < groups; g++) {
        uint8_t  *g_qs = qs_dst + (size_t)g * nb * 128;
        uint16_t *g_d  = d_dst  + (size_t)g * nb * 8;
#if defined(__AVX2__) && defined(__F16C__)
        if (g * 8 + 7 < out) {
            const block_iq4_xs *rows[8];
            for (int r = 0; r < 8; r++) rows[r] = w + (size_t)(g * 8 + r) * nb_k;
            const __m256i sh_l = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28);
            const __m256i sh_h = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
            const __m256i m0f  = _mm256_set1_epi32(0xF);
            const __m256i m3   = _mm256_set1_epi32(3);
            const __m256i c32  = _mm256_set1_epi32(32);
            for (int kb = 0; kb < nb_k; kb++) {
                if (kb + 2 < nb_k) {
                    for (int r = 0; r < 8; r++) _mm_prefetch((const char *)(rows[r] + kb + 2), _MM_HINT_T0);
                }
                __m128i d_rows[8];
                for (int r = 0; r < 8; r++) {
                    const block_iq4_xs *blk = &rows[r][kb];
                    __m256 vd = _mm256_cvtph_ps(_mm_set1_epi16((short)blk->d));
                    uint32_t sl32;
                    memcpy(&sl32, blk->scales_l, 4);
                    __m256i vsl = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32((int)sl32), sh_l), m0f);
                    __m256i vsh = _mm256_slli_epi32(_mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32((int)blk->scales_h), sh_h), m3), 4);
                    __m256i sc = _mm256_sub_epi32(_mm256_or_si256(vsl, vsh), c32);
                    __m256 fsc = _mm256_mul_ps(vd, _mm256_cvtepi32_ps(sc));
                    d_rows[r] = _mm256_cvtps_ph(fsc, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
                }
                __m128i d_cols[8];
                transpose8x8_u16(d_rows, d_cols);
                uint16_t *gd = g_d + (size_t)kb * 64;
                for (int ib = 0; ib < 8; ib++) _mm_storeu_si128((__m128i *)(gd + ib * 8), d_cols[ib]);
                for (int ib = 0; ib < 8; ib++) {
                    __m128i q[8];
                    for (int r = 0; r < 8; r++) q[r] = _mm_loadu_si128((const __m128i *)(rows[r][kb].qs + ib * 16));
                    transpose8x4_u32_store(q, g_qs + (size_t)(kb * 8 + ib) * 128);
                }
            }
            continue;
        }
#endif
        for (int r = 0; r < 8; r++) {
            int row = g * 8 + r;
            if (row < out) {
                const block_iq4_xs *row_w = w + (size_t)row * nb_k;
                for (int kb = 0; kb < nb_k; kb++) {
                    const block_iq4_xs *blk = &row_w[kb];
                    float d = lf_f16_to_f32(blk->d);
                    for (int ib = 0; ib < 8; ib++) {
                        int b = kb * 8 + ib;
                        uint8_t *qs = g_qs + (size_t)b * 128;
                        g_d[(size_t)b * 8 + r] = lf_f32_to_f16(d * (float)(iq4_xs_scale(blk, ib) - 32));
                        const uint8_t *bqs = blk->qs + ib * 16;
                        for (int c = 0; c < 4; c++)
                            memcpy(qs + c * 32 + r * 4, bqs + c * 4, 4);
                    }
                }
            } else {
                for (int b = 0; b < nb; b++) {
                    uint8_t *qs = g_qs + (size_t)b * 128;
                    g_d[(size_t)b * 8 + r] = 0;
                    for (int c = 0; c < 4; c++)
                        memset(qs + c * 32 + r * 4, 0, 4);
                }
            }
        }
    }
}

float dot_iq4_xs_f32(int nb, const block_iq4_xs *w, const float *a) {
    int nb_k = nb / 8;
#if defined(__AVX2__)
    __m256 acc = _mm256_setzero_ps();
    const __m128i lut = _mm_loadu_si128((const __m128i *)kvalues_iq4nl);
    const __m128i m = _mm_set1_epi8(15);
    for (int kb = 0; kb < nb_k; kb++) {
        float d = lf_f16_to_f32(w[kb].d);
        for (int ib = 0; ib < 8; ib++) {
            float dl = d * (float)(iq4_xs_scale(&w[kb], ib) - 32);
            const uint8_t *qs = w[kb].qs + ib * 16;
            const float *x = a + (size_t)kb * 256 + (size_t)ib * 32;
            __m128i raw = _mm_loadu_si128((const __m128i *)qs);
            __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(raw, m));
            __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), m));
            __m256 q0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo));
            __m256 q1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_bsrli_si128(lo, 8)));
            __m256 q2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi));
            __m256 q3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_bsrli_si128(hi, 8)));
            __m256 s = _mm256_add_ps(
                _mm256_fmadd_ps(q0, _mm256_loadu_ps(x),      _mm256_mul_ps(q1, _mm256_loadu_ps(x + 8))),
                _mm256_fmadd_ps(q2, _mm256_loadu_ps(x + 16), _mm256_mul_ps(q3, _mm256_loadu_ps(x + 24))));
            acc = _mm256_fmadd_ps(s, _mm256_set1_ps(dl), acc);
        }
    }
    return hsum256(acc);
#else
    float acc = 0.0f;
    for (int kb = 0; kb < nb_k; kb++) {
        float d = lf_f16_to_f32(w[kb].d);
        for (int ib = 0; ib < 8; ib++) {
            float dl = d * (float)(iq4_xs_scale(&w[kb], ib) - 32), s = 0.0f;
            const uint8_t *qs = w[kb].qs + ib * 16;
            const float *x = a + (size_t)kb * 256 + (size_t)ib * 32;
            for (int j = 0; j < 16; j++) {
                s = fmaf((float)kvalues_iq4nl[qs[j] & 15], x[j], s);
                s = fmaf((float)kvalues_iq4nl[qs[j] >> 4], x[j + 16], s);
            }
            acc = fmaf(s, dl, acc);
        }
    }
    return acc;
#endif
}

void dot4_iq4_xs_f32(int nb, const block_iq4_xs *w, int stride, const float *a, float out[4]) {
    int stride_k = stride / 8;
    for (int r = 0; r < 4; r++) out[r] = dot_iq4_xs_f32(nb, w + (size_t)r * stride_k, a);
}

#if defined(__AVX2__)
static inline __m256i iq4_xs_unpack_sub(const uint8_t *qs, __m256i lut256) {
    __m128i raw = _mm_loadu_si128((const __m128i *)qs);
    __m128i m = _mm_set1_epi8(15);
    __m256i idx = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(raw, 4), m), _mm_and_si128(raw, m));
    return _mm256_shuffle_epi8(lut256, idx);
}
#endif

float dot_iq4_xs_q8(int nb, const block_iq4_xs *w, const block_q8 *a) {
    int nb_k = nb / 8;
#if defined(__AVX2__)
    float acc = 0.0f;
    const __m256i lut256 = iq4_nl_lut256();
    for (int kb = 0; kb < nb_k; kb++) {
        float d = lf_f16_to_f32(w[kb].d);
        for (int ib = 0; ib < 8; ib++) {
            float dl = d * (float)(iq4_xs_scale(&w[kb], ib) - 32);
            __m256i wu = iq4_xs_unpack_sub(w[kb].qs + ib * 16, lut256);
            int32_t s = iq4_nl_block_sum(wu, &a[kb * 8 + ib]);
            acc = fmaf(dl * a[kb * 8 + ib].d, (float)s, acc);
        }
    }
    return acc;
#else
    float acc = 0.0f;
    for (int kb = 0; kb < nb_k; kb++) {
        float d = lf_f16_to_f32(w[kb].d);
        for (int ib = 0; ib < 8; ib++) {
            float dl = d * (float)(iq4_xs_scale(&w[kb], ib) - 32);
            const uint8_t *qs = w[kb].qs + ib * 16;
            const block_q8 *ab = &a[kb * 8 + ib];
            int s = 0;
            for (int j = 0; j < 16; j++) {
                s += (int)kvalues_iq4nl[qs[j] & 15] * (int)ab->qs[j];
                s += (int)kvalues_iq4nl[qs[j] >> 4] * (int)ab->qs[j + 16];
            }
            acc = fmaf(dl * ab->d, (float)s, acc);
        }
    }
    return acc;
#endif
}

void dot4_iq4_xs_q8(int nb, const block_iq4_xs *w, int stride, const block_q8 *a, float out[4]) {
    int stride_k = stride / 8, nb_k = nb / 8;
#if defined(__AVX2__)
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    const __m256i lut256 = iq4_nl_lut256();
    const block_iq4_xs *w0 = w, *w1 = w + stride_k, *w2 = w + 2 * (size_t)stride_k, *w3 = w + 3 * (size_t)stride_k;
    for (int kb = 0; kb < nb_k; kb++) {
        _mm_prefetch((const char *)(w0 + kb + 2), _MM_HINT_T0);
        _mm_prefetch((const char *)(w1 + kb + 2), _MM_HINT_T0);
        _mm_prefetch((const char *)(w2 + kb + 2), _MM_HINT_T0);
        _mm_prefetch((const char *)(w3 + kb + 2), _MM_HINT_T0);
        float d0 = lf_f16_to_f32(w0[kb].d), d1 = lf_f16_to_f32(w1[kb].d);
        float d2 = lf_f16_to_f32(w2[kb].d), d3 = lf_f16_to_f32(w3[kb].d);
        for (int ib = 0; ib < 8; ib++) {
            const block_q8 *ab = &a[kb * 8 + ib];
            float da = ab->d;
            int32_t s0 = iq4_nl_block_sum(iq4_xs_unpack_sub(w0[kb].qs + ib * 16, lut256), ab);
            int32_t s1 = iq4_nl_block_sum(iq4_xs_unpack_sub(w1[kb].qs + ib * 16, lut256), ab);
            int32_t s2 = iq4_nl_block_sum(iq4_xs_unpack_sub(w2[kb].qs + ib * 16, lut256), ab);
            int32_t s3 = iq4_nl_block_sum(iq4_xs_unpack_sub(w3[kb].qs + ib * 16, lut256), ab);
            acc0 = fmaf(d0 * (float)(iq4_xs_scale(&w0[kb], ib) - 32) * da, (float)s0, acc0);
            acc1 = fmaf(d1 * (float)(iq4_xs_scale(&w1[kb], ib) - 32) * da, (float)s1, acc1);
            acc2 = fmaf(d2 * (float)(iq4_xs_scale(&w2[kb], ib) - 32) * da, (float)s2, acc2);
            acc3 = fmaf(d3 * (float)(iq4_xs_scale(&w3[kb], ib) - 32) * da, (float)s3, acc3);
        }
    }
    out[0] = acc0; out[1] = acc1; out[2] = acc2; out[3] = acc3;
#else
    for (int r = 0; r < 4; r++) out[r] = dot_iq4_xs_q8(nb, w + (size_t)r * stride_k, a);
#endif
}

void dot2xN_iq4_xs_q8(int nb, const block_iq4_xs *w, int wstride, const block_q8 *a, int astride, int ntok, float out[][2]) {
    int stride_k = wstride / 8, nb_k = nb / 8;
#if defined(__AVX2__)
    const __m256i lut256 = iq4_nl_lut256();
    const block_iq4_xs *w0 = w, *w1 = w + stride_k;
    for (int t0 = 0; t0 < ntok; t0 += 8) {
        int n = ntok - t0;
        if (n > 8) n = 8;
        float acc0[8] = {0}, acc1[8] = {0};
        for (int kb = 0; kb < nb_k; kb++) {
            _mm_prefetch((const char *)(w0 + kb + 2), _MM_HINT_T0);
            _mm_prefetch((const char *)(w1 + kb + 2), _MM_HINT_T0);
            float d0 = lf_f16_to_f32(w0[kb].d), d1 = lf_f16_to_f32(w1[kb].d);
            for (int ib = 0; ib < 8; ib++) {
                float dl0 = d0 * (float)(iq4_xs_scale(&w0[kb], ib) - 32);
                float dl1 = d1 * (float)(iq4_xs_scale(&w1[kb], ib) - 32);
                __m256i wu0 = iq4_xs_unpack_sub(w0[kb].qs + ib * 16, lut256);
                __m256i wu1 = iq4_xs_unpack_sub(w1[kb].qs + ib * 16, lut256);
                int b = kb * 8 + ib;
                for (int t = 0; t < n; t++) {
                    const block_q8 *at = a + (size_t)(t0 + t) * astride + b;
                    int32_t s0 = iq4_nl_block_sum(wu0, at);
                    int32_t s1 = iq4_nl_block_sum(wu1, at);
                    acc0[t] = fmaf(dl0 * at->d, (float)s0, acc0[t]);
                    acc1[t] = fmaf(dl1 * at->d, (float)s1, acc1[t]);
                }
            }
        }
        for (int t = 0; t < n; t++) {
            out[t0 + t][0] = acc0[t];
            out[t0 + t][1] = acc1[t];
        }
    }
#else
    for (int t = 0; t < ntok; t++) {
        out[t][0] = dot_iq4_xs_q8(nb, w,            a + (size_t)t * astride);
        out[t][1] = dot_iq4_xs_q8(nb, w + stride_k, a + (size_t)t * astride);
    }
#endif
}

/* ---------- Q4_K direct-mmap & 8-row repacked (into Q4_1 layout with -m) ---------- */
void repack_q4_K(const block_q4_K *w, int nb, int out, uint8_t *qs_dst, uint16_t *d_dst) {
    int groups = (out + 7) / 8, nb_k = nb / 8;
    for (int g = 0; g < groups; g++) {
        uint8_t  *g_qs = qs_dst + (size_t)g * nb * 128;
        uint16_t *g_d  = d_dst  + (size_t)g * nb * 16;
#if defined(__AVX2__) && defined(__F16C__)
        if (g * 8 + 7 < out) {
            const block_q4_K *rows[8];
            for (int r = 0; r < 8; r++) rows[r] = w + (size_t)(g * 8 + r) * nb_k;
            const __m128i m0f = _mm_set1_epi8(0x0F);
            const __m128i mf0 = _mm_set1_epi8((char)0xF0);
            for (int kb = 0; kb < nb_k; kb++) {
                if (kb + 2 < nb_k) {
                    for (int r = 0; r < 8; r++) _mm_prefetch((const char *)(rows[r] + kb + 2), _MM_HINT_T0);
                }
                __m128i d_rows[8], m_rows[8];
                for (int r = 0; r < 8; r++) {
                    const block_q4_K *blk = &rows[r][kb];
                    __m256 vd    = _mm256_cvtph_ps(_mm_set1_epi16((short)blk->d));
                    __m256 vdmin = _mm256_sub_ps(_mm256_setzero_ps(), _mm256_cvtph_ps(_mm_set1_epi16((short)blk->dmin)));
                    uint32_t s0, s1, s2;
                    memcpy(&s0, blk->scales + 0, 4);
                    memcpy(&s1, blk->scales + 4, 4);
                    memcpy(&s2, blk->scales + 8, 4);
                    uint64_t sc_u64 = (uint64_t)(s0 & 0x3f3f3f3fu) |
                                      ((uint64_t)((s2 & 0x0f0f0f0fu) | ((s0 >> 2) & 0x30303030u)) << 32);
                    uint64_t m_u64  = (uint64_t)(s1 & 0x3f3f3f3fu) |
                                      ((uint64_t)(((s2 >> 4) & 0x0f0f0f0fu) | ((s1 >> 2) & 0x30303030u)) << 32);
                    __m256 fsc = _mm256_mul_ps(vd,    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long)sc_u64))));
                    __m256 fm  = _mm256_mul_ps(vdmin, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long)m_u64))));
                    d_rows[r] = _mm256_cvtps_ph(fsc, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
                    m_rows[r] = _mm256_cvtps_ph(fm,  _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
                }
                __m128i d_cols[8], m_cols[8];
                transpose8x8_u16(d_rows, d_cols);
                transpose8x8_u16(m_rows, m_cols);
                for (int sb = 0; sb < 8; sb++) {
                    uint16_t *dp = g_d + (size_t)(kb * 8 + sb) * 16;
                    _mm_storeu_si128((__m128i *)(dp + 0), d_cols[sb]);
                    _mm_storeu_si128((__m128i *)(dp + 8), m_cols[sb]);
                }
                for (int p = 0; p < 4; p++) {
                    __m128i q_even[8], q_odd[8];
                    for (int r = 0; r < 8; r++) {
                        const uint8_t *bqs = rows[r][kb].qs + p * 32;
                        __m128i lo = _mm_loadu_si128((const __m128i *)bqs);
                        __m128i hi = _mm_loadu_si128((const __m128i *)(bqs + 16));
                        q_even[r] = _mm_or_si128(_mm_and_si128(lo, m0f), _mm_slli_epi16(_mm_and_si128(hi, m0f), 4));
                        q_odd[r]  = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(lo, 4), m0f), _mm_and_si128(hi, mf0));
                    }
                    transpose8x4_u32_store(q_even, g_qs + (size_t)(kb * 8 + 2 * p)     * 128);
                    transpose8x4_u32_store(q_odd,  g_qs + (size_t)(kb * 8 + 2 * p + 1) * 128);
                }
            }
            continue;
        }
#endif
        for (int r = 0; r < 8; r++) {
            int row = g * 8 + r;
            if (row < out) {
                const block_q4_K *row_w = w + (size_t)row * nb_k;
                for (int kb = 0; kb < nb_k; kb++) {
                    const block_q4_K *blk = &row_w[kb];
                    float d_val = lf_f16_to_f32(blk->d), dmin_val = lf_f16_to_f32(blk->dmin);
                    for (int sb = 0; sb < 8; sb++) {
                        uint8_t sc, m_val;
                        unpack_scale_min_k4(sb, blk->scales, &sc, &m_val);
                        int b = kb * 8 + sb;
                        uint8_t *qs = g_qs + (size_t)b * 128;
                        uint16_t *dp = g_d + (size_t)b * 16;
                        dp[r]     = lf_f32_to_f16(d_val * (float)sc);
                        dp[8 + r] = lf_f32_to_f16(-dmin_val * (float)m_val);
                        int p = sb >> 1, sh = (sb & 1) * 4;
                        const uint8_t *bqs = blk->qs + p * 32;
                        for (int c = 0; c < 4; c++) {
                            uint32_t lo_w, hi_w;
                            memcpy(&lo_w, bqs + c * 4, 4);
                            memcpy(&hi_w, bqs + 16 + c * 4, 4);
                            if (sh) { lo_w >>= 4; hi_w >>= 4; }
                            uint32_t pk = (lo_w & 0x0f0f0f0fu) | ((hi_w & 0x0f0f0f0fu) << 4);
                            memcpy(qs + c * 32 + r * 4, &pk, 4);
                        }
                    }
                }
            } else {
                for (int b = 0; b < nb; b++) {
                    uint8_t *qs = g_qs + (size_t)b * 128;
                    uint16_t *dp = g_d + (size_t)b * 16;
                    dp[r] = 0; dp[8 + r] = 0;
                    for (int c = 0; c < 4; c++) memset(qs + c * 32 + r * 4, 0, 4);
                }
            }
        }
    }
}

float dot_q4_K_f32(int nb, const block_q4_K *w, const float *a) {
    float acc = 0.0f;
    int nb_k = nb / 8;
    for (int kb = 0; kb < nb_k; kb++) {
        float d = lf_f16_to_f32(w[kb].d), dmin = lf_f16_to_f32(w[kb].dmin);
        for (int p = 0; p < 4; p++) {
            uint8_t sc0, m0, sc1, m1;
            unpack_scale_min_k4(2 * p + 0, w[kb].scales, &sc0, &m0);
            unpack_scale_min_k4(2 * p + 1, w[kb].scales, &sc1, &m1);
            const uint8_t *ql = w[kb].qs + p * 32;
            const float *ap0 = a + (size_t)kb * 256 + (size_t)p * 64;
            const float *ap1 = ap0 + 32;
            float sq0 = 0.0f, sa0 = 0.0f, sq1 = 0.0f, sa1 = 0.0f;
            for (int l = 0; l < 32; l++) {
                sq0 = fmaf((float)(ql[l] & 0xF), ap0[l], sq0); sa0 += ap0[l];
                sq1 = fmaf((float)(ql[l] >>  4), ap1[l], sq1); sa1 += ap1[l];
            }
            acc = fmaf(d * (float)sc0, sq0, fmaf(-dmin * (float)m0, sa0, acc));
            acc = fmaf(d * (float)sc1, sq1, fmaf(-dmin * (float)m1, sa1, acc));
        }
    }
    return acc;
}

void dot4_q4_K_f32(int nb, const block_q4_K *w, int stride, const float *a, float out[4]) {
    int stride_k = stride / 8;
    for (int r = 0; r < 4; r++) out[r] = dot_q4_K_f32(nb, w + (size_t)r * stride_k, a);
}

#if defined(__AVX2__)
static inline int32_t q4_K_sub_dot_q8(__m256i q_u4, const block_q8 *a) {
    __m256i qa = _mm256_loadu_si256((const __m256i *)a->qs);
#if Q_HAVE_VNNI
    return hsum_epi32(Q_DP8(_mm256_setzero_si256(), q_u4, qa));
#else
    __m256i p16 = _mm256_maddubs_epi16(q_u4, qa);
    return hsum_epi32(_mm256_madd_epi16(p16, _mm256_set1_epi16(1)));
#endif
}
#endif

float dot_q4_K_q8(int nb, const block_q4_K *w, const block_q8 *a) {
    int nb_k = nb / 8;
    float acc = 0.0f;
#if defined(__AVX2__)
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    for (int kb = 0; kb < nb_k; kb++) {
        float d = lf_f16_to_f32(w[kb].d), dmin = lf_f16_to_f32(w[kb].dmin);
        for (int p = 0; p < 4; p++) {
            uint8_t sc0, m0, sc1, m1;
            unpack_scale_min_k4(2 * p + 0, w[kb].scales, &sc0, &m0);
            unpack_scale_min_k4(2 * p + 1, w[kb].scales, &sc1, &m1);
            __m256i raw = _mm256_loadu_si256((const __m256i *)(w[kb].qs + p * 32));
            __m256i q0 = _mm256_and_si256(raw, m4);
            __m256i q1 = _mm256_and_si256(_mm256_srli_epi16(raw, 4), m4);
            const block_q8 *a0 = &a[kb * 8 + 2 * p + 0];
            const block_q8 *a1 = &a[kb * 8 + 2 * p + 1];
            int32_t s0 = q4_K_sub_dot_q8(q0, a0);
            int32_t s1 = q4_K_sub_dot_q8(q1, a1);
            acc = fmaf(d * (float)sc0 * a0->d, (float)s0, fmaf(-dmin * (float)m0 * a0->d, (float)a0->sigma, acc));
            acc = fmaf(d * (float)sc1 * a1->d, (float)s1, fmaf(-dmin * (float)m1 * a1->d, (float)a1->sigma, acc));
        }
    }
#else
    for (int kb = 0; kb < nb_k; kb++) {
        float d = lf_f16_to_f32(w[kb].d), dmin = lf_f16_to_f32(w[kb].dmin);
        for (int p = 0; p < 4; p++) {
            uint8_t sc0, m0, sc1, m1;
            unpack_scale_min_k4(2 * p + 0, w[kb].scales, &sc0, &m0);
            unpack_scale_min_k4(2 * p + 1, w[kb].scales, &sc1, &m1);
            const uint8_t *ql = w[kb].qs + p * 32;
            const block_q8 *a0 = &a[kb * 8 + 2 * p + 0];
            const block_q8 *a1 = &a[kb * 8 + 2 * p + 1];
            int s0 = 0, s1 = 0;
            for (int l = 0; l < 32; l++) {
                s0 += (int)(ql[l] & 0xF) * (int)a0->qs[l];
                s1 += (int)(ql[l] >>  4) * (int)a1->qs[l];
            }
            acc = fmaf(d * (float)sc0 * a0->d, (float)s0, fmaf(-dmin * (float)m0 * a0->d, (float)a0->sigma, acc));
            acc = fmaf(d * (float)sc1 * a1->d, (float)s1, fmaf(-dmin * (float)m1 * a1->d, (float)a1->sigma, acc));
        }
    }
#endif
    return acc;
}

void dot4_q4_K_q8(int nb, const block_q4_K *w, int stride, const block_q8 *a, float out[4]) {
    int stride_k = stride / 8, nb_k = nb / 8;
#if defined(__AVX2__)
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const block_q4_K *w0 = w, *w1 = w + stride_k, *w2 = w + 2 * (size_t)stride_k, *w3 = w + 3 * (size_t)stride_k;
    for (int kb = 0; kb < nb_k; kb++) {
        _mm_prefetch((const char *)(w0 + kb + 2), _MM_HINT_T0);
        _mm_prefetch((const char *)(w1 + kb + 2), _MM_HINT_T0);
        _mm_prefetch((const char *)(w2 + kb + 2), _MM_HINT_T0);
        _mm_prefetch((const char *)(w3 + kb + 2), _MM_HINT_T0);
        float d0 = lf_f16_to_f32(w0[kb].d), dm0 = lf_f16_to_f32(w0[kb].dmin);
        float d1 = lf_f16_to_f32(w1[kb].d), dm1 = lf_f16_to_f32(w1[kb].dmin);
        float d2 = lf_f16_to_f32(w2[kb].d), dm2 = lf_f16_to_f32(w2[kb].dmin);
        float d3 = lf_f16_to_f32(w3[kb].d), dm3 = lf_f16_to_f32(w3[kb].dmin);
        for (int p = 0; p < 4; p++) {
            const block_q8 *a0 = &a[kb * 8 + 2 * p + 0], *a1 = &a[kb * 8 + 2 * p + 1];
            uint8_t sc, mv;
            __m256i raw0 = _mm256_loadu_si256((const __m256i *)(w0[kb].qs + p * 32));
            __m256i raw1 = _mm256_loadu_si256((const __m256i *)(w1[kb].qs + p * 32));
            __m256i raw2 = _mm256_loadu_si256((const __m256i *)(w2[kb].qs + p * 32));
            __m256i raw3 = _mm256_loadu_si256((const __m256i *)(w3[kb].qs + p * 32));
            unpack_scale_min_k4(2 * p + 0, w0[kb].scales, &sc, &mv);
            acc0 = fmaf(d0 * (float)sc * a0->d, (float)q4_K_sub_dot_q8(_mm256_and_si256(raw0, m4), a0), fmaf(-dm0 * (float)mv * a0->d, (float)a0->sigma, acc0));
            unpack_scale_min_k4(2 * p + 1, w0[kb].scales, &sc, &mv);
            acc0 = fmaf(d0 * (float)sc * a1->d, (float)q4_K_sub_dot_q8(_mm256_and_si256(_mm256_srli_epi16(raw0, 4), m4), a1), fmaf(-dm0 * (float)mv * a1->d, (float)a1->sigma, acc0));
            unpack_scale_min_k4(2 * p + 0, w1[kb].scales, &sc, &mv);
            acc1 = fmaf(d1 * (float)sc * a0->d, (float)q4_K_sub_dot_q8(_mm256_and_si256(raw1, m4), a0), fmaf(-dm1 * (float)mv * a0->d, (float)a0->sigma, acc1));
            unpack_scale_min_k4(2 * p + 1, w1[kb].scales, &sc, &mv);
            acc1 = fmaf(d1 * (float)sc * a1->d, (float)q4_K_sub_dot_q8(_mm256_and_si256(_mm256_srli_epi16(raw1, 4), m4), a1), fmaf(-dm1 * (float)mv * a1->d, (float)a1->sigma, acc1));
            unpack_scale_min_k4(2 * p + 0, w2[kb].scales, &sc, &mv);
            acc2 = fmaf(d2 * (float)sc * a0->d, (float)q4_K_sub_dot_q8(_mm256_and_si256(raw2, m4), a0), fmaf(-dm2 * (float)mv * a0->d, (float)a0->sigma, acc2));
            unpack_scale_min_k4(2 * p + 1, w2[kb].scales, &sc, &mv);
            acc2 = fmaf(d2 * (float)sc * a1->d, (float)q4_K_sub_dot_q8(_mm256_and_si256(_mm256_srli_epi16(raw2, 4), m4), a1), fmaf(-dm2 * (float)mv * a1->d, (float)a1->sigma, acc2));
            unpack_scale_min_k4(2 * p + 0, w3[kb].scales, &sc, &mv);
            acc3 = fmaf(d3 * (float)sc * a0->d, (float)q4_K_sub_dot_q8(_mm256_and_si256(raw3, m4), a0), fmaf(-dm3 * (float)mv * a0->d, (float)a0->sigma, acc3));
            unpack_scale_min_k4(2 * p + 1, w3[kb].scales, &sc, &mv);
            acc3 = fmaf(d3 * (float)sc * a1->d, (float)q4_K_sub_dot_q8(_mm256_and_si256(_mm256_srli_epi16(raw3, 4), m4), a1), fmaf(-dm3 * (float)mv * a1->d, (float)a1->sigma, acc3));
        }
    }
    out[0] = acc0; out[1] = acc1; out[2] = acc2; out[3] = acc3;
#else
    for (int r = 0; r < 4; r++) out[r] = dot_q4_K_q8(nb, w + (size_t)r * stride_k, a);
#endif
}

void dot2xN_q4_K_q8(int nb, const block_q4_K *w, int wstride, const block_q8 *a, int astride, int ntok, float out[][2]) {
    int stride_k = wstride / 8, nb_k = nb / 8;
#if defined(__AVX2__)
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const block_q4_K *w0 = w, *w1 = w + stride_k;
    for (int t0 = 0; t0 < ntok; t0 += 8) {
        int n = ntok - t0;
        if (n > 8) n = 8;
        float acc0[8] = {0}, acc1[8] = {0};
        for (int kb = 0; kb < nb_k; kb++) {
            _mm_prefetch((const char *)(w0 + kb + 2), _MM_HINT_T0);
            _mm_prefetch((const char *)(w1 + kb + 2), _MM_HINT_T0);
            float d0 = lf_f16_to_f32(w0[kb].d), dm0 = lf_f16_to_f32(w0[kb].dmin);
            float d1 = lf_f16_to_f32(w1[kb].d), dm1 = lf_f16_to_f32(w1[kb].dmin);
            for (int p = 0; p < 4; p++) {
                uint8_t sc0a, m0a, sc0b, m0b, sc1a, m1a, sc1b, m1b;
                unpack_scale_min_k4(2 * p + 0, w0[kb].scales, &sc0a, &m0a);
                unpack_scale_min_k4(2 * p + 1, w0[kb].scales, &sc0b, &m0b);
                unpack_scale_min_k4(2 * p + 0, w1[kb].scales, &sc1a, &m1a);
                unpack_scale_min_k4(2 * p + 1, w1[kb].scales, &sc1b, &m1b);
                __m256i raw0 = _mm256_loadu_si256((const __m256i *)(w0[kb].qs + p * 32));
                __m256i raw1 = _mm256_loadu_si256((const __m256i *)(w1[kb].qs + p * 32));
                __m256i q0a = _mm256_and_si256(raw0, m4), q0b = _mm256_and_si256(_mm256_srli_epi16(raw0, 4), m4);
                __m256i q1a = _mm256_and_si256(raw1, m4), q1b = _mm256_and_si256(_mm256_srli_epi16(raw1, 4), m4);
                for (int t = 0; t < n; t++) {
                    const block_q8 *at0 = a + (size_t)(t0 + t) * astride + kb * 8 + 2 * p + 0;
                    const block_q8 *at1 = at0 + 1;
                    acc0[t] = fmaf(d0 * (float)sc0a * at0->d, (float)q4_K_sub_dot_q8(q0a, at0), fmaf(-dm0 * (float)m0a * at0->d, (float)at0->sigma, acc0[t]));
                    acc0[t] = fmaf(d0 * (float)sc0b * at1->d, (float)q4_K_sub_dot_q8(q0b, at1), fmaf(-dm0 * (float)m0b * at1->d, (float)at1->sigma, acc0[t]));
                    acc1[t] = fmaf(d1 * (float)sc1a * at0->d, (float)q4_K_sub_dot_q8(q1a, at0), fmaf(-dm1 * (float)m1a * at0->d, (float)at0->sigma, acc1[t]));
                    acc1[t] = fmaf(d1 * (float)sc1b * at1->d, (float)q4_K_sub_dot_q8(q1b, at1), fmaf(-dm1 * (float)m1b * at1->d, (float)at1->sigma, acc1[t]));
                }
            }
        }
        for (int t = 0; t < n; t++) {
            out[t0 + t][0] = acc0[t];
            out[t0 + t][1] = acc1[t];
        }
    }
#else
    for (int t = 0; t < ntok; t++) {
        out[t][0] = dot_q4_K_q8(nb, w,            a + (size_t)t * astride);
        out[t][1] = dot_q4_K_q8(nb, w + stride_k, a + (size_t)t * astride);
    }
#endif
}
