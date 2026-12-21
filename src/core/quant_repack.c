#include "quant_int.h"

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
void dequant_row_q5_1(const block_q5_1 *x, float *y, int n) {
    for (int b = 0; b < n / QK; b++) {
        float d = lf_f16_to_f32(x[b].d), m = lf_f16_to_f32(x[b].m);
        uint32_t qh;
        memcpy(&qh, x[b].qh, sizeof qh);
        for (int j = 0; j < 16; j++) {
            int q0 = (int)(x[b].qs[j] & 15) | (int)(((qh >> j) & 1u) << 4);
            int q1 = (int)(x[b].qs[j] >> 4) | (int)(((qh >> (j + 16)) & 1u) << 4);
            y[b * QK + j]      = (float)q0 * d + m;
            y[b * QK + j + 16] = (float)q1 * d + m;
        }
    }
}

/* ---------- Q4_K / Q5_K ---------- */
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

void dequant_row_q5_0(const block_q5_0 *x, float *y, int n) {
    for (int b = 0; b < n / QK; b++) {
        float d = lf_f16_to_f32(x[b].d);
        uint32_t qh;
        memcpy(&qh, x[b].qh, 4);
        for (int j = 0; j < QK / 2; j++) {
            int xh0 = (int)(((qh >> j) & 1u) << 4);
            int xh1 = (int)(((qh >> (j + 16)) & 1u) << 4);
            int lo = (x[b].qs[j] & 0x0f) | xh0;
            int hi = (x[b].qs[j] >> 4) | xh1;
            y[j]          = (float)(lo - 16) * d;
            y[j + QK / 2] = (float)(hi - 16) * d;
        }
        y += QK;
    }
}

void quant_dequant_row(int type, const void *x, float *y, int n) {
    switch (type) {
    case GT_F32:    memcpy(y, x, (size_t)n * sizeof(float)); break;
    case GT_F16:    for (int i = 0; i < n; i++) y[i] = lf_f16_to_f32(((const uint16_t *)x)[i]); break;
    case GT_BF16:   for (int i = 0; i < n; i++) { uint32_t u = (uint32_t)((const uint16_t *)x)[i] << 16; float v; memcpy(&v, &u, 4); y[i] = v; } break;
    case GT_Q4_0:   dequant_row_q4_0((const block_q4_0 *)x, y, n); break;
    case GT_Q4_1:   dequant_row_q4_1((const block_q4_1 *)x, y, n); break;
    case GT_Q5_0:   dequant_row_q5_0((const block_q5_0 *)x, y, n); break;
    case GT_Q5_1:   dequant_row_q5_1((const block_q5_1 *)x, y, n); break;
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
    for (int r = 0; r < rows; r++) {
        uint32_t *dst = repack_f16_row_dst(nb, row0, r, fp16_b_base);
        const block_q4_0 *row_w = w + (size_t)r * nb;
        for (int b = 0; b < nb; b++) {
            float d = lf_f16_to_f32(row_w[b].d);
            const uint8_t *qs = row_w[b].qs;
            uint32_t *d0 = dst + (size_t)(2 * b) * 256;
            uint32_t *d1 = dst + (size_t)(2 * b + 1) * 256;
            for (int i = 0; i < 8; i++) {
                d0[i * 8] = (uint32_t)lf_f32_to_f16(((float)(qs[2 * i + 0] & 15) - 8.0f) * d) |
                           ((uint32_t)lf_f32_to_f16(((float)(qs[2 * i + 1] & 15) - 8.0f) * d) << 16);
                d1[i * 8] = (uint32_t)lf_f32_to_f16(((float)(qs[2 * i + 0] >> 4) - 8.0f) * d) |
                           ((uint32_t)lf_f32_to_f16(((float)(qs[2 * i + 1] >> 4) - 8.0f) * d) << 16);
            }
        }
    }
}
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
void dequant_row_q8_0(const block_q8_0 *x, float *y, int n) {
    int nb = n / QK;
    for (int b = 0; b < nb; b++) {
        float d = lf_f16_to_f32(x[b].d);
        for (int i = 0; i < QK; i++) y[b * QK + i] = (float)x[b].qs[i] * d;
    }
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

void repack_q8_0_f16(const block_q8_0 *w, int nb, int rows, int row0, uint32_t *fp16_b_base) {
    for (int r = 0; r < rows; r++) {
        uint32_t *dst = repack_f16_row_dst(nb, row0, r, fp16_b_base);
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
    for (int r = 0; r < rows; r++) {
        uint32_t *dst = repack_f16_row_dst(nb, row0, r, fp16_b_base);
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
    int nb_k = nb / 8;
    for (int r = 0; r < rows; r++) {
        uint32_t *dst = repack_f16_row_dst(nb, row0, r, fp16_b_base);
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
            const int nt_qs = (((uintptr_t)g_qs & 31u) == 0);
            const int nt_d  = (((uintptr_t)g_d  & 15u) == 0);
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
                if (nt_d) {
                    for (int ib = 0; ib < 8; ib++) _mm_stream_si128((__m128i *)(gd + ib * 8), d_cols[ib]);
                } else {
                    for (int ib = 0; ib < 8; ib++) _mm_storeu_si128((__m128i *)(gd + ib * 8), d_cols[ib]);
                }
                for (int ib = 0; ib < 8; ib++) {
                    __m128i q[8];
                    for (int r = 0; r < 8; r++) q[r] = _mm_loadu_si128((const __m128i *)(rows[r][kb].qs + ib * 16));
                    if (nt_qs) transpose8x4_u32_stream(q, g_qs + (size_t)(kb * 8 + ib) * 128);
                    else       transpose8x4_u32_store(q, g_qs + (size_t)(kb * 8 + ib) * 128);
                }
            }
            if (nt_qs || nt_d) _mm_sfence();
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
