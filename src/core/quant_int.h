#ifndef XELLM_QUANT_INT_H
#define XELLM_QUANT_INT_H

#define RP_PF_BLK 12   /* 12 * 128 = 1536 B (~125 ns ahead at P-core streaming rate) */

#include "quant.h"
#include "gguf.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#if defined(__AVX2__)
#include <immintrin.h>
#endif
/* Shared wrapper macros & helpers for repacked 8/16-row and 4-row f32 kernels. */
static inline uint32_t *repack_f16_row_dst(int nb, int row0, int r, uint32_t *fp16_b_base) {
    int global_row = row0 + r;
    size_t b_block_stride = (size_t)(nb * 2) * 256;
    return fp16_b_base + (size_t)(global_row / 32) * b_block_stride
                       + ((global_row % 32) / 8) * 64 + (global_row % 8);
}
#if defined(__AVX2__)
static inline __m256 i8_x2_dot_f32(__m128i lo, __m128i hi, __m256 x0, __m256 x1, __m256 x2, __m256 x3) {
    __m256 q0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo));
    __m256 q1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_bsrli_si128(lo, 8)));
    __m256 q2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi));
    __m256 q3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_bsrli_si128(hi, 8)));
    return _mm256_add_ps(_mm256_fmadd_ps(q0, x0, _mm256_mul_ps(q1, x1)),
                         _mm256_fmadd_ps(q2, x2, _mm256_mul_ps(q3, x3)));
}
#endif
#define Q_DEFINE_DOT16(FMT) \
void dot16_##FMT(int nb, const uint8_t *wqs0, const uint16_t *wd0, \
                 const uint8_t *wqs1, const uint16_t *wd1, const block_q8 *a, float out[16]) { \
    dot8_##FMT(nb, wqs0, wd0, a, out); \
    dot8_##FMT(nb, wqs1, wd1, a, out + 8); \
}
#define Q_DEFINE_GEMM16(FMT, NB_ARG) \
void gemm16_##FMT(int NB_ARG, const uint8_t *wqs0, const uint16_t *wd0, \
                  const uint8_t *wqs1, const uint16_t *wd1, \
                  const block_q8 *a, int astride, int ntok, float *y, int ldy) { \
    gemm8_##FMT(NB_ARG, wqs0, wd0, a, astride, ntok, y,     ldy, 0, 8); \
    gemm8_##FMT(NB_ARG, wqs1, wd1, a, astride, ntok, y + 8, ldy, 0, 8); \
}
#define Q_GEMM8_SCALAR_LOOP(DOT8_FN, NB, WQS, WD, A, ASTRIDE, NTOK, Y, LDY, R_OFF, NOUT) do { \
    for (int t = 0; t < (NTOK); t++) { \
        float o_[8]; \
        DOT8_FN((NB), (WQS), (WD), (A) + (size_t)t * (ASTRIDE), o_); \
        memcpy((Y) + (size_t)t * (LDY), o_ + (R_OFF), (size_t)(NOUT) * sizeof(float)); \
    } \
} while (0)
#define Q_DEFINE_DOT4_F32(FMT, BLOCK_T, STRIDE_EXPR) \
void dot4_##FMT##_f32(int nb, const BLOCK_T *w, int stride, const float *a, float out[4]) { \
    int st = (STRIDE_EXPR); \
    for (int r = 0; r < 4; r++) out[r] = dot_##FMT##_f32(nb, w + (size_t)r * st, a); \
}

static inline void unpack_scale_min_k4(int j, const uint8_t scales[12], uint8_t *sc, uint8_t *m) {
    if (j < 4) {
        *sc = scales[j] & 63;
        *m  = scales[j + 4] & 63;
    } else {
        *sc = (uint8_t)((scales[j + 4] & 0xF) | ((scales[j - 4] >> 6) << 4));
        *m  = (uint8_t)((scales[j + 4] >>  4) | ((scales[j - 0] >> 6) << 4));
    }
}
static const int8_t kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

static inline int iq4_xs_scale(const block_iq4_xs *x, int ib) {
    return ((x->scales_l[ib >> 1] >> (4 * (ib & 1))) & 0xF) | (((x->scales_h >> (2 * ib)) & 3) << 4);
}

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

static inline int ptq_trit(unsigned byte, unsigned power) {
    return (int)(((byte * power & 255u) * 3u) >> 8) - 1;
}

#if defined(__AVX2__)
static inline float hsum256(__m256 v) {
    __m128 t = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    __m128 u = _mm_add_ps(t, _mm_movehl_ps(t, t));
    __m128 w = _mm_add_ss(u, _mm_shuffle_ps(u, u, 1));
    return _mm_cvtss_f32(w);
}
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

static inline int hsum_epi32(__m256i v) {
    __m128i t = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    t = _mm_add_epi32(t, _mm_shuffle_epi32(t, 0x4E));
    t = _mm_add_epi32(t, _mm_shuffle_epi32(t, 0xB1));
    return _mm_cvtsi128_si32(t);
}
#endif
#if defined(__AVXVNNI__)
#define DPW16(acc, a16, b16) _mm256_dpwssd_avx_epi32((acc), (a16), (b16))
#elif defined(__AVX512VNNI__) && defined(__AVX512VL__)
#define DPW16(acc, a16, b16) _mm256_dpwssd_epi32((acc), (a16), (b16))
#else
#define DPW16(acc, a16, b16) _mm256_add_epi32((acc), _mm256_madd_epi16((a16), (b16)))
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

static inline void pack_f16_16(uint32_t *dst, const float vals[16]) {
    for (int i = 0; i < 8; i++) {
        uint16_t h0 = lf_f32_to_f16(vals[2 * i + 0]);
        uint16_t h1 = lf_f32_to_f16(vals[2 * i + 1]);
        dst[i * 8] = (uint32_t)h0 | ((uint32_t)h1 << 16);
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

static inline void transpose8x4_u32_stream(const __m128i q[8], uint8_t *dst) {
    __m128i t0 = _mm_unpacklo_epi32(q[0], q[1]), t1 = _mm_unpackhi_epi32(q[0], q[1]);
    __m128i t2 = _mm_unpacklo_epi32(q[2], q[3]), t3 = _mm_unpackhi_epi32(q[2], q[3]);
    __m128i t4 = _mm_unpacklo_epi32(q[4], q[5]), t5 = _mm_unpackhi_epi32(q[4], q[5]);
    __m128i t6 = _mm_unpacklo_epi32(q[6], q[7]), t7 = _mm_unpackhi_epi32(q[6], q[7]);
    __m256i c0 = _mm256_set_m128i(_mm_unpacklo_epi64(t4, t6), _mm_unpacklo_epi64(t0, t2));
    __m256i c1 = _mm256_set_m128i(_mm_unpackhi_epi64(t4, t6), _mm_unpackhi_epi64(t0, t2));
    __m256i c2 = _mm256_set_m128i(_mm_unpacklo_epi64(t5, t7), _mm_unpacklo_epi64(t1, t3));
    __m256i c3 = _mm256_set_m128i(_mm_unpackhi_epi64(t5, t7), _mm_unpackhi_epi64(t1, t3));
    _mm256_stream_si256((__m256i *)(dst +  0), c0);
    _mm256_stream_si256((__m256i *)(dst + 32), c1);
    _mm256_stream_si256((__m256i *)(dst + 64), c2);
    _mm256_stream_si256((__m256i *)(dst + 96), c3);
}
#endif


#endif /* XELLM_QUANT_INT_H */
