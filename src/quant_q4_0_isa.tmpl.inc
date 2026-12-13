/* Pure C template for Q4_0 AVX2 / AVX-VNNI kernels.
 * Required macros before #include:
 *   Q_ISA              : avx2 | vnni
 *   Q_DP8(acc, u, s)   : accumulate uint8*int8 -> int32x8
 *   Q_DP8_ZERO(u, s)   : uint8*int8 -> int32x8 (fresh accumulator)
 *   Q_ONES_DECL        : const __m256i ones = ...; (or empty for VNNI)
 */

#ifndef Q_CAT_
#define Q_CAT_(a, b) a##b
#define Q_CAT(a, b) Q_CAT_(a, b)
#endif
#define Q_FN(base) Q_CAT(base##_, Q_ISA)

#define Q4_FOR6(N, FN) do { \
    FN(0); \
    if ((N) > 1) FN(1); \
    if ((N) > 2) FN(2); \
    if ((N) > 3) FN(3); \
    if ((N) > 4) FN(4); \
    if ((N) > 5) FN(5); \
} while (0)

float Q_FN(dot_q4_0)(int nb, const block_q4_0 *w, const block_q8 *a) {
    __m256 acc = _mm256_setzero_ps();
    Q_ONES_DECL;
    for (int b = 0; b < nb; b++) {
        __m256i ax, sy;
        load_w(&w[b], &ax, &a[b], &sy);
        __m256 d = _mm256_set1_ps(lf_f16_to_f32(w[b].d) * a[b].d);
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(Q_DP8_ZERO(ax, sy)), d, acc);
    }
    return hsum256(acc);
}

void Q_FN(dot4_q4_0)(int nb, const block_q4_0 *w, int stride, const block_q8 *a, float out[4]) {
    __m256 acc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    Q_ONES_DECL;
    for (int b = 0; b < nb; b++) {
        float da = a[b].d;
        for (int r = 0; r < 4; r++) {
            const block_q4_0 *wr = w + (size_t)r * stride + b;
            _mm_prefetch((const char *)(wr + Q4_PF_BLOCKS), _MM_HINT_T0);
            __m256i ax, sy;
            load_w(wr, &ax, &a[b], &sy);
            acc[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(Q_DP8_ZERO(ax, sy)),
                                     _mm256_set1_ps(lf_f16_to_f32(wr->d) * da), acc[r]);
        }
    }
    for (int r = 0; r < 4; r++) out[r] = hsum256(acc[r]);
}

void Q_FN(dot2x4_q4_0)(int nb, const block_q4_0 *w, int wstride, const block_q8 *a, int astride, float out[4][2]) {
    __m256 acc[4][2];
    for (int t = 0; t < 4; t++)
        for (int r = 0; r < 2; r++)
            acc[t][r] = _mm256_setzero_ps();
    Q_ONES_DECL;
    const block_q8 *ap[4] = {a, a + astride, a + 2 * (size_t)astride, a + 3 * (size_t)astride};
    for (int b = 0; b < nb; b++) {
        __m256i qy[4];
        float da[4];
        for (int t = 0; t < 4; t++) {
            qy[t] = _mm256_loadu_si256((const __m256i *)ap[t][b].qs);
            da[t] = ap[t][b].d;
        }
        for (int r = 0; r < 2; r++) {
            const block_q4_0 *wr = w + (size_t)r * wstride + b;
            _mm_prefetch((const char *)(wr + Q4_PF_BLOCKS), _MM_HINT_T0);
            __m256i qx, ax;
            unpack_q4(wr, &qx, &ax);
            float dw = lf_f16_to_f32(wr->d);
            for (int t = 0; t < 4; t++) {
                __m256i p = Q_DP8_ZERO(ax, _mm256_sign_epi8(qy[t], qx));
                acc[t][r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_set1_ps(dw * da[t]), acc[t][r]);
            }
        }
    }
    for (int t = 0; t < 4; t++)
        for (int r = 0; r < 2; r++)
            out[t][r] = hsum256(acc[t][r]);
}

#define Q4_DOT2XN_FN(N) \
static __attribute__((noinline)) void Q_CAT(dot2x##N##_q4_0_, Q_ISA)(int nb, const block_q4_0 *w, int wstride, const block_q8 *a, int astride, float out[][2]) { \
    __m256 acc0[6] = {0}, acc1[6] = {0}; \
    Q_ONES_DECL; \
    const block_q8 *ap[6]; \
    for (int t = 0; t < (N); t++) ap[t] = a + (size_t)t * astride; \
    for (int b = 0; b < nb; b++) { \
        for (int r = 0; r < 2; r++) { \
            const block_q4_0 *wr = w + (size_t)r * wstride + b; \
            _mm_prefetch((const char *)(wr + Q4_PF_BLOCKS), _MM_HINT_T0); \
            __m256i qx, ax; unpack_q4(wr, &qx, &ax); \
            float dw = lf_f16_to_f32(wr->d); \
            for (int t = 0; t < (N); t++) { \
                __m256i sy = _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)ap[t][b].qs), qx); \
                __m256 p = _mm256_cvtepi32_ps(Q_DP8_ZERO(ax, sy)); \
                __m256 sc = _mm256_set1_ps(dw * ap[t][b].d); \
                if (r == 0) acc0[t] = _mm256_fmadd_ps(p, sc, acc0[t]); \
                else        acc1[t] = _mm256_fmadd_ps(p, sc, acc1[t]); \
            } \
        } \
    } \
    for (int t = 0; t < (N); t++) { out[t][0] = hsum256(acc0[t]); out[t][1] = hsum256(acc1[t]); } \
}
Q4_DOT2XN_FN(2)
Q4_DOT2XN_FN(3)
Q4_DOT2XN_FN(5)
Q4_DOT2XN_FN(6)
#undef Q4_DOT2XN_FN

void Q_FN(dot2xN_q4_0)(int nb, const block_q4_0 *w, int wstride, const block_q8 *a, int astride, int ntok, float out[][2]) {
    switch (ntok) {
    case 2: Q_CAT(dot2x2_q4_0_, Q_ISA)(nb, w, wstride, a, astride, out); return;
    case 3: Q_CAT(dot2x3_q4_0_, Q_ISA)(nb, w, wstride, a, astride, out); return;
    case 4: Q_FN(dot2x4_q4_0)(nb, w, wstride, a, astride, out); return;
    case 5: Q_CAT(dot2x5_q4_0_, Q_ISA)(nb, w, wstride, a, astride, out); return;
    case 6: Q_CAT(dot2x6_q4_0_, Q_ISA)(nb, w, wstride, a, astride, out); return;
    default:
        for (int t = 0; t < ntok; t++) {
            out[t][0] = Q_FN(dot_q4_0)(nb, w,           a + (size_t)t * astride);
            out[t][1] = Q_FN(dot_q4_0)(nb, w + wstride, a + (size_t)t * astride);
        }
        return;
    }
}

void Q_FN(dot8_q4_0)(int nb, const uint8_t *wqs, const uint16_t *wd, const block_q8 *a, float out[8]) {
    __m256 sum = _mm256_setzero_ps();
    const __m256i m4 = _mm256_set1_epi8(15);
    Q_ONES_DECL;
#pragma GCC unroll 2
    for (int b = 0; b < nb; b++) {
        const uint8_t *qs = wqs + (size_t)b * 128;
        _mm_prefetch((const char *)(qs + RP_PF_BLK * 128), _MM_HINT_T0);
        _mm_prefetch((const char *)(qs + RP_PF_BLK * 128 + 64), _MM_HINT_T0);
        if ((b & 3) == 0) _mm_prefetch((const char *)(wd + (size_t)(b + RP_PF_BLK) * 8), _MM_HINT_T0);
        const int8_t *qa = a[b].qs;
        __m256i acc0 = _mm256_set1_epi32(-8 * (int32_t)a[b].sigma), acc1 = _mm256_setzero_si256();
#pragma GCC unroll 4
        for (int c = 0; c < 4; c++) {
            __m256i pk = _mm256_loadu_si256((const __m256i *)(qs + c * 32));
            acc0 = Q_DP8(acc0, _mm256_and_si256(pk, m4), _mm256_set1_epi32(load_i32(qa + c * 4)));
            acc1 = Q_DP8(acc1, _mm256_and_si256(_mm256_srli_epi16(pk, 4), m4), _mm256_set1_epi32(load_i32(qa + 16 + c * 4)));
        }
        __m256 scale = _mm256_mul_ps(load_f16x8(wd + (size_t)b * 8), _mm256_set1_ps(a[b].d));
        sum = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_add_epi32(acc0, acc1)), scale, sum);
    }
    _mm256_storeu_ps(out, sum);
}

void Q_FN(dot16_q4_0)(int nb, const uint8_t *wqs0, const uint16_t *wd0,
                      const uint8_t *wqs1, const uint16_t *wd1, const block_q8 *a, float out[16]) {
    __m256 sum0 = _mm256_setzero_ps(), sum1 = _mm256_setzero_ps();
    const __m256i m4 = _mm256_set1_epi8(15);
    Q_ONES_DECL;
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
        __m256i acc1_l = acc0_l, acc1_h = _mm256_setzero_si256();
#pragma GCC unroll 4
        for (int c = 0; c < 4; c++) {
            __m256i qal = _mm256_set1_epi32(load_i32(qa + c * 4));
            __m256i qah = _mm256_set1_epi32(load_i32(qa + 16 + c * 4));
            __m256i pk0 = _mm256_loadu_si256((const __m256i *)(qs0 + c * 32));
            __m256i pk1 = _mm256_loadu_si256((const __m256i *)(qs1 + c * 32));
            acc0_l = Q_DP8(acc0_l, _mm256_and_si256(pk0, m4), qal);
            acc0_h = Q_DP8(acc0_h, _mm256_and_si256(_mm256_srli_epi16(pk0, 4), m4), qah);
            acc1_l = Q_DP8(acc1_l, _mm256_and_si256(pk1, m4), qal);
            acc1_h = Q_DP8(acc1_h, _mm256_and_si256(_mm256_srli_epi16(pk1, 4), m4), qah);
        }
        __m256 vda = _mm256_set1_ps(a[b].d);
        sum0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_add_epi32(acc0_l, acc0_h)),
                               _mm256_mul_ps(load_f16x8(wd0 + (size_t)b * 8), vda), sum0);
        sum1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_add_epi32(acc1_l, acc1_h)),
                               _mm256_mul_ps(load_f16x8(wd1 + (size_t)b * 8), vda), sum1);
    }
    _mm256_storeu_ps(out, sum0);
    _mm256_storeu_ps(out + 8, sum1);
}

void Q_FN(dot8x4_q4_0)(int nb, const uint8_t *wqs, const uint16_t *wd, const block_q8 *a, int astride, float out[4][8]) {
    __m256 sum[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    const __m256i m4 = _mm256_set1_epi8(15);
    Q_ONES_DECL;
    const block_q8 *ap[4] = {a, a + astride, a + 2 * (size_t)astride, a + 3 * (size_t)astride};
    for (int b = 0; b < nb; b++) {
        const uint8_t *qs = wqs + (size_t)b * 128;
        _mm_prefetch((const char *)(qs + RP_PF_BLK * 128), _MM_HINT_T0);
        _mm_prefetch((const char *)(qs + RP_PF_BLK * 128 + 64), _MM_HINT_T0);
        __m256i acc[4];
        for (int t = 0; t < 4; t++) acc[t] = _mm256_set1_epi32(-8 * (int32_t)ap[t][b].sigma);
        for (int c = 0; c < 4; c++) {
            __m256i pk = _mm256_loadu_si256((const __m256i *)(qs + c * 32));
            __m256i lo = _mm256_and_si256(pk, m4);
            __m256i hi = _mm256_and_si256(_mm256_srli_epi16(pk, 4), m4);
            for (int t = 0; t < 4; t++) {
                acc[t] = Q_DP8(acc[t], lo, _mm256_set1_epi32(load_i32(ap[t][b].qs + c * 4)));
                acc[t] = Q_DP8(acc[t], hi, _mm256_set1_epi32(load_i32(ap[t][b].qs + 16 + c * 4)));
            }
        }
        __m256 wscale = load_f16x8(wd + (size_t)b * 8);
        for (int t = 0; t < 4; t++)
            sum[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc[t]), _mm256_mul_ps(wscale, _mm256_set1_ps(ap[t][b].d)), sum[t]);
    }
    for (int t = 0; t < 4; t++) _mm256_storeu_ps(out[t], sum[t]);
}

#define Q4_GEMM8_SMALL_FN(N) \
static __attribute__((noinline)) void Q_CAT(Q_FN(gemm8_q4_0), _##N)(int nb, const uint8_t *wqs, const uint16_t *wd, \
                                                                     const block_q8 *a, int astride, float *y, int ldy, int r_off, int nout) { \
    const __m256i m4 = _mm256_set1_epi8(15); \
    Q_ONES_DECL; \
    __m256 s[6] = {0}; \
    const block_q8 *ap[6]; \
    for (int t = 0; t < (N); t++) ap[t] = a + (size_t)t * astride; \
    for (int b = 0; b < nb; b++) { \
        const uint8_t *qs = wqs + (size_t)b * 128; \
        _mm_prefetch((const char *)(qs + RP_PF_BLK * 128), _MM_HINT_T0); \
        _mm_prefetch((const char *)(qs + RP_PF_BLK * 128 + 64), _MM_HINT_T0); \
        if ((b & 3) == 0) _mm_prefetch((const char *)(wd + (size_t)(b + RP_PF_BLK) * 8), _MM_HINT_T0); \
        __m256i ac[6]; \
        for (int t = 0; t < (N); t++) ac[t] = _mm256_set1_epi32(-8 * (int32_t)ap[t][b].sigma); \
        for (int c = 0; c < 4; c++) { \
            __m256i pk = _mm256_loadu_si256((const __m256i *)(qs + c * 32)); \
            __m256i lo = _mm256_and_si256(pk, m4); \
            __m256i hi = _mm256_and_si256(_mm256_srli_epi16(pk, 4), m4); \
            for (int t = 0; t < (N); t++) { \
                ac[t] = Q_DP8(ac[t], lo, _mm256_set1_epi32(load_i32(ap[t][b].qs + c * 4))); \
                ac[t] = Q_DP8(ac[t], hi, _mm256_set1_epi32(load_i32(ap[t][b].qs + 16 + c * 4))); \
            } \
        } \
        __m256 wscale = load_f16x8(wd + (size_t)b * 8); \
        for (int t = 0; t < (N); t++) \
            s[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ac[t]), _mm256_mul_ps(wscale, _mm256_set1_ps(ap[t][b].d)), s[t]); \
    } \
    if (r_off == 0 && nout == 8) { \
        for (int t = 0; t < (N); t++) _mm256_storeu_ps(y + (size_t)t * ldy, s[t]); \
    } else { \
        float tmp[8]; \
        for (int t = 0; t < (N); t++) { _mm256_storeu_ps(tmp, s[t]); memcpy(y + (size_t)t * ldy, tmp + r_off, (size_t)nout * sizeof(float)); } \
    } \
}
Q4_GEMM8_SMALL_FN(2)
Q4_GEMM8_SMALL_FN(3)
Q4_GEMM8_SMALL_FN(4)
Q4_GEMM8_SMALL_FN(5)
Q4_GEMM8_SMALL_FN(6)
#undef Q4_GEMM8_SMALL_FN

#define Q4_G8_LARGE_STEP(NT) do { \
    __m256 s[NT]; \
    const block_q8 *ap[NT]; \
    for (int k = 0; k < (NT); k++) { s[k] = _mm256_load_ps(sum[t + k]); ap[k] = ab + (size_t)(t + k) * astride + b0; } \
    for (int b = 0; b < bk; b++) { \
        __m256i ac[NT]; \
        for (int k = 0; k < (NT); k++) ac[k] = _mm256_set1_epi32(-8 * (int32_t)ap[k][b].sigma); \
        const uint8_t *u = u_qs[b]; \
        for (int c = 0; c < 4; c++) { \
            __m256i lo = _mm256_load_si256((const __m256i *)(u + c * 64)); \
            __m256i hi = _mm256_load_si256((const __m256i *)(u + c * 64 + 32)); \
            for (int k = 0; k < (NT); k++) { \
                ac[k] = Q_DP8(ac[k], lo, _mm256_set1_epi32(load_i32(ap[k][b].qs + c * 4))); \
                ac[k] = Q_DP8(ac[k], hi, _mm256_set1_epi32(load_i32(ap[k][b].qs + 16 + c * 4))); \
            } \
        } \
        __m256 ws = _mm256_load_ps(u_d[b]); \
        for (int k = 0; k < (NT); k++) \
            s[k] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ac[k]), _mm256_mul_ps(ws, _mm256_set1_ps(ap[k][b].d)), s[k]); \
    } \
    for (int k = 0; k < (NT); k++) _mm256_store_ps(sum[t + k], s[k]); \
} while (0)

static __attribute__((noinline)) void Q_FN(gemm8_q4_0_large)(int nb, const uint8_t *wqs, const uint16_t *wd,
                     const block_q8 *a, int astride, int ntok, float *y, int ldy, int r_off, int nout) {
    const __m256i m4 = _mm256_set1_epi8(15);
    Q_ONES_DECL;
    _Alignas(32) uint8_t u_qs[32][256];
    _Alignas(32) float u_d[32][8], sum[128][8];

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
            for (; t + 6 <= nbt; t += 6) Q4_G8_LARGE_STEP(6);
            for (; t < nbt; t++)         Q4_G8_LARGE_STEP(1);
        }
        if (r_off == 0 && nout == 8) {
            for (int t = 0; t < nbt; t++) _mm256_storeu_ps(y + (size_t)(tb + t) * ldy, _mm256_load_ps(sum[t]));
        } else {
            for (int t = 0; t < nbt; t++) memcpy(y + (size_t)(tb + t) * ldy, sum[t] + r_off, (size_t)nout * sizeof(float));
        }
    }
}
#undef Q4_G8_LARGE_STEP

void Q_FN(gemm8_q4_0)(int nb, const uint8_t *wqs, const uint16_t *wd,
                       const block_q8 *a, int astride, int ntok, float *y, int ldy, int r_off, int nout) {
    if (ntok <= 0) return;
    if (ntok == 1) {
        if (r_off == 0 && nout == 8) {
            Q_FN(dot8_q4_0)(nb, wqs, wd, a, y);
        } else {
            float tmp[8];
            Q_FN(dot8_q4_0)(nb, wqs, wd, a, tmp);
            memcpy(y, tmp + r_off, (size_t)nout * sizeof(float));
        }
        return;
    }
    if (ntok <= 6) {
        switch (ntok) {
        case 2: Q_CAT(Q_FN(gemm8_q4_0), _2)(nb, wqs, wd, a, astride, y, ldy, r_off, nout); return;
        case 3: Q_CAT(Q_FN(gemm8_q4_0), _3)(nb, wqs, wd, a, astride, y, ldy, r_off, nout); return;
        case 4: Q_CAT(Q_FN(gemm8_q4_0), _4)(nb, wqs, wd, a, astride, y, ldy, r_off, nout); return;
        case 5: Q_CAT(Q_FN(gemm8_q4_0), _5)(nb, wqs, wd, a, astride, y, ldy, r_off, nout); return;
        case 6: Q_CAT(Q_FN(gemm8_q4_0), _6)(nb, wqs, wd, a, astride, y, ldy, r_off, nout); return;
        }
    }
    Q_FN(gemm8_q4_0_large)(nb, wqs, wd, a, astride, ntok, y, ldy, r_off, nout);
}

#define Q4_G16_LARGE_STEP(NT) do { \
    const block_q8 *ap[NT]; \
    for (int k = 0; k < (NT); k++) ap[k] = ab + (size_t)(t + k) * astride + b0; \
    for (int b = 0; b < bk; b++) { \
        __m256i ac0[NT], ac1[NT]; \
        for (int k = 0; k < (NT); k++) { ac0[k] = _mm256_set1_epi32(-8 * (int32_t)ap[k][b].sigma); ac1[k] = ac0[k]; } \
        const uint8_t *u0 = u_qs0[b], *u1 = u_qs1[b]; \
        for (int c = 0; c < 4; c++) { \
            __m256i lo0 = _mm256_load_si256((const __m256i *)(u0 + c * 64)); \
            __m256i lo1 = _mm256_load_si256((const __m256i *)(u1 + c * 64)); \
            for (int k = 0; k < (NT); k++) { \
                __m256i q = _mm256_set1_epi32(load_i32(ap[k][b].qs + c * 4)); \
                ac0[k] = Q_DP8(ac0[k], lo0, q); ac1[k] = Q_DP8(ac1[k], lo1, q); \
            } \
            __m256i hi0 = _mm256_load_si256((const __m256i *)(u0 + c * 64 + 32)); \
            __m256i hi1 = _mm256_load_si256((const __m256i *)(u1 + c * 64 + 32)); \
            for (int k = 0; k < (NT); k++) { \
                __m256i q = _mm256_set1_epi32(load_i32(ap[k][b].qs + 16 + c * 4)); \
                ac0[k] = Q_DP8(ac0[k], hi0, q); ac1[k] = Q_DP8(ac1[k], hi1, q); \
            } \
        } \
        __m256 ws0 = _mm256_load_ps(u_d0[b]), ws1 = _mm256_load_ps(u_d1[b]); \
        for (int k = 0; k < (NT); k++) { \
            __m256 da = _mm256_set1_ps(ap[k][b].d); \
            _mm256_store_ps(sum[t + k],     _mm256_fmadd_ps(_mm256_cvtepi32_ps(ac0[k]), _mm256_mul_ps(ws0, da), _mm256_load_ps(sum[t + k]))); \
            _mm256_store_ps(sum[t + k] + 8, _mm256_fmadd_ps(_mm256_cvtepi32_ps(ac1[k]), _mm256_mul_ps(ws1, da), _mm256_load_ps(sum[t + k] + 8))); \
        } \
    } \
} while (0)

static __attribute__((noinline)) void Q_FN(gemm16_q4_0_large)(int nb, const uint8_t *wqs0, const uint16_t *wd0,
                      const uint8_t *wqs1, const uint16_t *wd1,
                      const block_q8 *a, int astride, int ntok, float *y, int ldy) {
    const __m256i m4 = _mm256_set1_epi8(15);
    Q_ONES_DECL;
    _Alignas(32) uint8_t u_qs0[16][256], u_qs1[16][256];
    _Alignas(32) float u_d0[16][8], u_d1[16][8], sum[32][16];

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
            for (; t + 4 <= nbt; t += 4) Q4_G16_LARGE_STEP(4);
            for (; t < nbt; t++)         Q4_G16_LARGE_STEP(1);
        }
        for (int t = 0; t < nbt; t++) {
            float *yt = y + (size_t)(tb + t) * ldy;
            _mm256_storeu_ps(yt,     _mm256_load_ps(sum[t]));
            _mm256_storeu_ps(yt + 8, _mm256_load_ps(sum[t] + 8));
        }
    }
}
#undef Q4_G16_LARGE_STEP

void Q_FN(gemm16_q4_0)(int nb, const uint8_t *wqs0, const uint16_t *wd0,
                        const uint8_t *wqs1, const uint16_t *wd1,
                        const block_q8 *a, int astride, int ntok, float *y, int ldy) {
    if (ntok <= 6) {
        Q_FN(gemm8_q4_0)(nb, wqs0, wd0, a, astride, ntok, y,     ldy, 0, 8);
        Q_FN(gemm8_q4_0)(nb, wqs1, wd1, a, astride, ntok, y + 8, ldy, 0, 8);
        return;
    }
    Q_FN(gemm16_q4_0_large)(nb, wqs0, wd0, wqs1, wd1, a, astride, ntok, y, ldy);
}

#undef Q4_FOR6
#undef Q_FN
