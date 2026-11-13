#include "quant.h"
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
    for (int b = 0; b < nb; b++) {
        const uint8_t *qs = wqs + (size_t)b * 128;
        _mm_prefetch((const char *)(qs + RP_PF_BLK * 128), _MM_HINT_T0);
        _mm_prefetch((const char *)(qs + RP_PF_BLK * 128 + 64), _MM_HINT_T0);
        if ((b & 3) == 0) _mm_prefetch((const char *)(wd + (size_t)(b + RP_PF_BLK) * 8), _MM_HINT_T0);
        const int8_t *qa = a[b].qs;
        __m256i acc0 = _mm256_set1_epi32(-8 * (int32_t)a[b].sigma);
        __m256i acc1 = _mm256_setzero_si256();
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

void gemm8_q4_0_vnni(int nb, const uint8_t *wqs, const uint16_t *wd,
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

void gemm16_q4_0_vnni(int nb, const uint8_t *wqs0, const uint16_t *wd0,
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
            uint32_t *d0 = dst + (size_t)(2 * b) * 256;
            for (int i = 0; i < 8; i++) {
                uint16_t h0 = lf_f32_to_f16((float)qs[2 * i + 0] * d);
                uint16_t h1 = lf_f32_to_f16((float)qs[2 * i + 1] * d);
                d0[i * 8] = (uint32_t)h0 | ((uint32_t)h1 << 16);
            }
            uint32_t *d1 = dst + (size_t)(2 * b + 1) * 256;
            for (int i = 0; i < 8; i++) {
                uint16_t h0 = lf_f32_to_f16((float)qs[16 + 2 * i + 0] * d);
                uint16_t h1 = lf_f32_to_f16((float)qs[16 + 2 * i + 1] * d);
                d1[i * 8] = (uint32_t)h0 | ((uint32_t)h1 << 16);
            }
        }
    }
}

void dot8_q8_0(int nb, const uint8_t *wqs, const uint16_t *wd, const block_q8 *a, float out[8]) {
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
}

void dot16_q8_0(int nb, const uint8_t *wqs0, const uint16_t *wd0,
                const uint8_t *wqs1, const uint16_t *wd1, const block_q8 *a, float out[16]) {
    dot8_q8_0(nb, wqs0, wd0, a, out);
    dot8_q8_0(nb, wqs1, wd1, a, out + 8);
}

void gemm8_q8_0(int nb, const uint8_t *wqs, const uint16_t *wd,
                const block_q8 *a, int astride, int ntok, float *y, int ldy, int r_off, int nout) {
    for (int t = 0; t < ntok; t++) {
        float o[8];
        dot8_q8_0(nb, wqs, wd, a + (size_t)t * astride, o);
        float *yt = y + (size_t)t * ldy;
        for (int r = 0; r < nout; r++) yt[r] = o[r_off + r];
    }
}

void gemm16_q8_0(int nb, const uint8_t *wqs0, const uint16_t *wd0,
                 const uint8_t *wqs1, const uint16_t *wd1,
                 const block_q8 *a, int astride, int ntok, float *y, int ldy) {
    gemm8_q8_0(nb, wqs0, wd0, a, astride, ntok, y, ldy, 0, 8);
    gemm8_q8_0(nb, wqs1, wd1, a, astride, ntok, y + 8, ldy, 0, 8);
}
