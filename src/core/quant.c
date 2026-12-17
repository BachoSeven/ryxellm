#include "quant_int.h"

/* ---------- f16 ---------- */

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
#define Q4_PF_BLOCKS 16
static inline void unpack_q4(const block_q4_0 *w, __m256i *qx_out, __m256i *ax_out) {
    __m128i raw = _mm_loadu_si128((const __m128i *)w->qs);
    __m128i m = _mm_set1_epi8(15);
    __m128i lo = _mm_and_si128(raw, m), hi = _mm_and_si128(_mm_srli_epi16(raw, 4), m);
    __m256i qx = _mm256_sub_epi8(_mm256_set_m128i(hi, lo), _mm256_set1_epi8(8));
    *qx_out = qx;
    *ax_out = _mm256_sign_epi8(qx, qx);
}
#endif

void dot4_q4_0_ref(int nb, const block_q4_0 *w, int stride, const block_q8 *a, float out[4]) {
    for (int r = 0; r < 4; r++) out[r] = dot_q4_0_ref(nb, w + (size_t)r * stride, a);
}
void dot2x4_q4_0_ref(int nb, const block_q4_0 *w, int wstride, const block_q8 *a, int astride, float out[4][2]) {
    for (int t = 0; t < 4; t++)
        for (int r = 0; r < 2; r++)
            out[t][r] = dot_q4_0_ref(nb, w + (size_t)r * wstride, a + (size_t)t * astride);
}
void dot2xN_q4_0_ref(int nb, const block_q4_0 *w, int wstride, const block_q8 *a, int astride, int ntok, float out[][2]) {
    for (int t = 0; t < ntok; t++)
        for (int r = 0; r < 2; r++)
            out[t][r] = dot_q4_0_ref(nb, w + (size_t)r * wstride, a + (size_t)t * astride);
}

/* ---- 8-row repacked Q4_0 kernels (unsigned nibbles + Q8 sigma correction) ---- */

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

Q_DEFINE_DOT16(q4_0_ref)

void dot8x4_q4_0_ref(int nb, const uint8_t *wqs, const uint16_t *wd, const block_q8 *a, int astride, float out[4][8]) {
    for (int t = 0; t < 4; t++)
        dot8_q4_0_ref(nb, wqs, wd, a + (size_t)t * astride, out[t]);
}

void gemm8_q4_0_ref(int nb, const uint8_t *wqs, const uint16_t *wd,
                    const block_q8 *a, int astride, int ntok, float *y, int ldy, int r_off, int nout) {
    Q_GEMM8_SCALAR_LOOP(dot8_q4_0_ref, nb, wqs, wd, a, astride, ntok, y, ldy, r_off, nout);
}

Q_DEFINE_GEMM16(q4_0_ref, nb)

#if defined(__AVX2__)
#undef Q_DP8
#define Q_ISA avx2
#define Q_DP8(acc, u, s) _mm256_add_epi32((acc), _mm256_madd_epi16(_mm256_maddubs_epi16((u), (s)), ones))
#define Q_DP8_ZERO(u, s) _mm256_madd_epi16(_mm256_maddubs_epi16((u), (s)), ones)
#define Q_ONES_DECL const __m256i ones = _mm256_set1_epi16(1); (void)ones
#include "quant_q4_0_isa.tmpl.inc"
#undef Q_ISA
#undef Q_DP8
#undef Q_DP8_ZERO
#undef Q_ONES_DECL
int quant_have_avx2(void) { return 1; }
#else
int quant_have_avx2(void) { return 0; }
#define Q4_FALLBACK_WRAP(ISA, TGT) \
float dot_q4_0_##ISA(int nb, const block_q4_0 *w, const block_q8 *a) { return dot_q4_0_##TGT(nb, w, a); } \
void dot4_q4_0_##ISA(int nb, const block_q4_0 *w, int stride, const block_q8 *a, float out[4]) { dot4_q4_0_##TGT(nb, w, stride, a, out); } \
void dot2x4_q4_0_##ISA(int nb, const block_q4_0 *w, int wstride, const block_q8 *a, int astride, float out[4][2]) { dot2x4_q4_0_##TGT(nb, w, wstride, a, astride, out); } \
void dot2xN_q4_0_##ISA(int nb, const block_q4_0 *w, int wstride, const block_q8 *a, int astride, int ntok, float out[][2]) { dot2xN_q4_0_##TGT(nb, w, wstride, a, astride, ntok, out); } \
void dot8_q4_0_##ISA(int nb, const uint8_t *wqs, const uint16_t *wd, const block_q8 *a, float out[8]) { dot8_q4_0_##TGT(nb, wqs, wd, a, out); } \
void dot16_q4_0_##ISA(int nb, const uint8_t *wqs0, const uint16_t *wd0, const uint8_t *wqs1, const uint16_t *wd1, const block_q8 *a, float out[16]) { dot16_q4_0_##TGT(nb, wqs0, wd0, wqs1, wd1, a, out); } \
void dot8x4_q4_0_##ISA(int nb, const uint8_t *wqs, const uint16_t *wd, const block_q8 *a, int astride, float out[4][8]) { dot8x4_q4_0_##TGT(nb, wqs, wd, a, astride, out); } \
void gemm8_q4_0_##ISA(int nb, const uint8_t *wqs, const uint16_t *wd, const block_q8 *a, int astride, int ntok, float *y, int ldy, int r_off, int nout) { gemm8_q4_0_##TGT(nb, wqs, wd, a, astride, ntok, y, ldy, r_off, nout); } \
void gemm16_q4_0_##ISA(int nb, const uint8_t *wqs0, const uint16_t *wd0, const uint8_t *wqs1, const uint16_t *wd1, const block_q8 *a, int astride, int ntok, float *y, int ldy) { gemm16_q4_0_##TGT(nb, wqs0, wd0, wqs1, wd1, a, astride, ntok, y, ldy); }
Q4_FALLBACK_WRAP(avx2, ref)
#endif

#if defined(__AVX2__) && (defined(__AVXVNNI__) || (defined(__AVX512VNNI__) && defined(__AVX512VL__)))
#define Q_ISA vnni
#if defined(__AVXVNNI__)
#define Q_DP8(acc, u, s) _mm256_dpbusd_avx_epi32((acc), (u), (s))
#else
#define Q_DP8(acc, u, s) _mm256_dpbusd_epi32((acc), (u), (s))
#endif
#define Q_DP8_ZERO(u, s) Q_DP8(_mm256_setzero_si256(), (u), (s))
#define Q_ONES_DECL (void)0
#include "quant_q4_0_isa.tmpl.inc"
#undef Q_ISA
#undef Q_DP8
#undef Q_DP8_ZERO
#undef Q_ONES_DECL
#if defined(__AVXVNNI__)
#define Q_DP8(acc, u, s) _mm256_dpbusd_avx_epi32((acc), (u), (s))
#else
#define Q_DP8(acc, u, s) _mm256_dpbusd_epi32((acc), (u), (s))
#endif
int quant_have_vnni(void) { return 1; }
#else
int quant_have_vnni(void) { return 0; }
#ifndef Q4_FALLBACK_WRAP
#define Q4_FALLBACK_WRAP(ISA, TGT) \
float dot_q4_0_##ISA(int nb, const block_q4_0 *w, const block_q8 *a) { return dot_q4_0_##TGT(nb, w, a); } \
void dot4_q4_0_##ISA(int nb, const block_q4_0 *w, int stride, const block_q8 *a, float out[4]) { dot4_q4_0_##TGT(nb, w, stride, a, out); } \
void dot2x4_q4_0_##ISA(int nb, const block_q4_0 *w, int wstride, const block_q8 *a, int astride, float out[4][2]) { dot2x4_q4_0_##TGT(nb, w, wstride, a, astride, out); } \
void dot2xN_q4_0_##ISA(int nb, const block_q4_0 *w, int wstride, const block_q8 *a, int astride, int ntok, float out[][2]) { dot2xN_q4_0_##TGT(nb, w, wstride, a, astride, ntok, out); } \
void dot8_q4_0_##ISA(int nb, const uint8_t *wqs, const uint16_t *wd, const block_q8 *a, float out[8]) { dot8_q4_0_##TGT(nb, wqs, wd, a, out); } \
void dot16_q4_0_##ISA(int nb, const uint8_t *wqs0, const uint16_t *wd0, const uint8_t *wqs1, const uint16_t *wd1, const block_q8 *a, float out[16]) { dot16_q4_0_##TGT(nb, wqs0, wd0, wqs1, wd1, a, out); } \
void dot8x4_q4_0_##ISA(int nb, const uint8_t *wqs, const uint16_t *wd, const block_q8 *a, int astride, float out[4][8]) { dot8x4_q4_0_##TGT(nb, wqs, wd, a, astride, out); } \
void gemm8_q4_0_##ISA(int nb, const uint8_t *wqs, const uint16_t *wd, const block_q8 *a, int astride, int ntok, float *y, int ldy, int r_off, int nout) { gemm8_q4_0_##TGT(nb, wqs, wd, a, astride, ntok, y, ldy, r_off, nout); } \
void gemm16_q4_0_##ISA(int nb, const uint8_t *wqs0, const uint16_t *wd0, const uint8_t *wqs1, const uint16_t *wd1, const block_q8 *a, int astride, int ntok, float *y, int ldy) { gemm16_q4_0_##TGT(nb, wqs0, wd0, wqs1, wd1, a, astride, ntok, y, ldy); }
#endif
Q4_FALLBACK_WRAP(vnni, avx2)
#endif
#undef Q4_FALLBACK_WRAP

#define Q4_PICK_FN(RET, PICK_NAME, STEM) \
RET PICK_NAME(void) { \
    const char *nm; dot_q4_fn f = quant_pick_q4_kernel(&nm); \
    return f == dot_q4_0_ref ? STEM##_ref : f == dot_q4_0_avx2 ? STEM##_avx2 : STEM##_vnni; \
}
Q4_PICK_FN(dot4_q4_fn,   quant_pick_q4_kernel4,   dot4_q4_0)
Q4_PICK_FN(dot2x4_q4_fn, quant_pick_q4_kernel2x4, dot2x4_q4_0)
Q4_PICK_FN(dot2xN_q4_fn, quant_pick_q4_kernel2xN, dot2xN_q4_0)
Q4_PICK_FN(dot8_q4_fn,   quant_pick_q4_kernel8,   dot8_q4_0)
Q4_PICK_FN(dot16_q4_fn,  quant_pick_q4_kernel16,  dot16_q4_0)
Q4_PICK_FN(dot8x4_q4_fn, quant_pick_q4_kernel8x4, dot8x4_q4_0)
Q4_PICK_FN(gemm8_q4_fn,  quant_pick_q4_gemm8,     gemm8_q4_0)
Q4_PICK_FN(gemm16_q4_fn, quant_pick_q4_gemm16,    gemm16_q4_0)
#undef Q4_PICK_FN

dot_q4_fn quant_pick_q4_kernel(const char **name) {
    const char *env = getenv("XELLM_KERNEL");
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
    return _mm256_mul_ps(i8_x2_dot_f32(lo, hi, x0, x1, x2, x3), _mm256_set1_ps(lf_f16_to_f32(wb->d)));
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

Q_DEFINE_DOT4_F32(q8_0, block_q8_0, stride)


/* ---------- Q4_1 weights (w = d * q + m) ---------- */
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
Q_DEFINE_DOT4_F32(q4_1, block_q4_1, stride)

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
Q_DEFINE_DOT4_F32(q5_K, block_q5_K, stride / 8)

/* ---------- IQ4_NL direct-mmap kernels ---------- */
#if defined(__AVX2__)
static inline __m256 iq4_nl_block_dot_f32(const block_iq4_nl *wb, __m128i lut,
                                          __m256 x0, __m256 x1, __m256 x2, __m256 x3) {
    __m128i raw = _mm_loadu_si128((const __m128i *)wb->qs);
    __m128i m = _mm_set1_epi8(15);
    __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(raw, m));
    __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), m));
    return _mm256_mul_ps(i8_x2_dot_f32(lo, hi, x0, x1, x2, x3), _mm256_set1_ps(lf_f16_to_f32(wb->d)));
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

/* ---------- NVFP4 direct-mmap & 8-row repacked kernels ---------- */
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
#define NVFP4_ROW(WR, ACC) do { \
            nvfp4_half_sums(nvfp4_unpack_half((WR)[b].qs, lut), a0, ab0, &s0, &s1); \
            (ACC) = fmaf(da0, fmaf(ue4m3_fast((WR)[b].d[0]), (float)s0, ue4m3_fast((WR)[b].d[1]) * (float)s1), (ACC)); \
            nvfp4_half_sums(nvfp4_unpack_half((WR)[b].qs + 16, lut), a1, ab1, &s0, &s1); \
            (ACC) = fmaf(da1, fmaf(ue4m3_fast((WR)[b].d[2]), (float)s0, ue4m3_fast((WR)[b].d[3]) * (float)s1), (ACC)); \
        } while (0)
        NVFP4_ROW(w0, acc0); NVFP4_ROW(w1, acc1); NVFP4_ROW(w2, acc2); NVFP4_ROW(w3, acc3);
#undef NVFP4_ROW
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

/* ---------- IQ4_XS direct-mmap & 8-row repacked (into IQ4_NL layout) ---------- */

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
            __m256 s = i8_x2_dot_f32(lo, hi, _mm256_loadu_ps(x), _mm256_loadu_ps(x + 8),
                                     _mm256_loadu_ps(x + 16), _mm256_loadu_ps(x + 24));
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

Q_DEFINE_DOT4_F32(iq4_xs, block_iq4_xs, stride / 8)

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

Q_DEFINE_DOT4_F32(q4_K, block_q4_K, stride / 8)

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
#define Q4K_ROW(WR, D, DM, ACC) do { \
                __m256i raw = _mm256_loadu_si256((const __m256i *)((WR)[kb].qs + p * 32)); \
                unpack_scale_min_k4(2 * p + 0, (WR)[kb].scales, &sc, &mv); \
                (ACC) = fmaf((D) * (float)sc * a0->d, (float)q4_K_sub_dot_q8(_mm256_and_si256(raw, m4), a0), fmaf(-(DM) * (float)mv * a0->d, (float)a0->sigma, (ACC))); \
                unpack_scale_min_k4(2 * p + 1, (WR)[kb].scales, &sc, &mv); \
                (ACC) = fmaf((D) * (float)sc * a1->d, (float)q4_K_sub_dot_q8(_mm256_and_si256(_mm256_srli_epi16(raw, 4), m4), a1), fmaf(-(DM) * (float)mv * a1->d, (float)a1->sigma, (ACC))); \
            } while (0)
            Q4K_ROW(w0, d0, dm0, acc0); Q4K_ROW(w1, d1, dm1, acc1);
            Q4K_ROW(w2, d2, dm2, acc2); Q4K_ROW(w3, d3, dm3, acc3);
#undef Q4K_ROW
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
