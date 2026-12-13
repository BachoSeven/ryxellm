/* Pure C template for PTQ1_0 16-row GEMM (PTQ_NT = 2, 3, 4 tokens).
 * Required macro before #include: PTQ_NT (2, 3, or 4).
 */
#ifndef Q_CAT_
#define Q_CAT_(a, b) a##b
#define Q_CAT(a, b) Q_CAT_(a, b)
#endif

static void Q_CAT(gemm16_ptq1_0_, PTQ_NT)(int nb32, const uint8_t *wqs0, const uint16_t *wd0,
                                          const uint8_t *wqs1, const uint16_t *wd1,
                                          const block_q8 *a, int astride, float *y, int ldy) {
    const int nb128 = nb32 / 4;
    const __m256i m2 = _mm256_set1_epi8(3);
    __m256 sum0[PTQ_NT], sum1[PTQ_NT];
    const block_q8 *ap[PTQ_NT];
    for (int t = 0; t < PTQ_NT; t++) {
        sum0[t] = _mm256_setzero_ps();
        sum1[t] = _mm256_setzero_ps();
        ap[t] = a + (size_t)t * astride;
    }
    for (int b128 = 0; b128 < nb128; b128++) {
        __m256 bsum0[PTQ_NT], bsum1[PTQ_NT];
        for (int t = 0; t < PTQ_NT; t++) {
            bsum0[t] = _mm256_setzero_ps();
            bsum1[t] = _mm256_setzero_ps();
        }
        if ((b128 & 1) == 0) {
            _mm_prefetch((const char *)(wd0 + (size_t)(b128 + 4) * 8), _MM_HINT_T0);
            _mm_prefetch((const char *)(wd1 + (size_t)(b128 + 4) * 8), _MM_HINT_T0);
        }
        for (int s = 0; s < 4; s++) {
            int b = b128 * 4 + s;
            const uint8_t *qs0 = wqs0 + (size_t)b * 64, *qs1 = wqs1 + (size_t)b * 64;
            _mm_prefetch((const char *)(qs0 + RP_PF_BLK * 64), _MM_HINT_T0);
            _mm_prefetch((const char *)(qs1 + RP_PF_BLK * 64), _MM_HINT_T0);
            __m256i ac0[PTQ_NT], ac1[PTQ_NT];
            for (int t = 0; t < PTQ_NT; t++) {
                ac0[t] = _mm256_set1_epi32(-(int32_t)ap[t][b].sigma);
                ac1[t] = ac0[t];
            }
            for (int half = 0; half < 2; half++) {
                __m256i p0 = _mm256_loadu_si256((const __m256i *)(qs0 + half * 32));
                __m256i p1 = _mm256_loadu_si256((const __m256i *)(qs1 + half * 32));
                for (int k = 0; k < 4; k++) {
                    int off = k * 8 + half * 4;
                    __m256i u0 = _mm256_and_si256(k ? _mm256_srli_epi16(p0, k * 2) : p0, m2);
                    __m256i u1 = _mm256_and_si256(k ? _mm256_srli_epi16(p1, k * 2) : p1, m2);
                    for (int t = 0; t < PTQ_NT; t++) {
                        __m256i q = _mm256_set1_epi32(load_i32(ap[t][b].qs + off));
                        ac0[t] = q_dp_u8_i8(ac0[t], u0, q);
                        ac1[t] = q_dp_u8_i8(ac1[t], u1, q);
                    }
                }
            }
            for (int t = 0; t < PTQ_NT; t++) {
                __m256 ad = _mm256_set1_ps(ap[t][b].d);
                bsum0[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ac0[t]), ad, bsum0[t]);
                bsum1[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ac1[t]), ad, bsum1[t]);
            }
        }
        __m256 w0 = load_f16x8(wd0 + (size_t)b128 * 8);
        __m256 w1 = load_f16x8(wd1 + (size_t)b128 * 8);
        for (int t = 0; t < PTQ_NT; t++) {
            sum0[t] = _mm256_fmadd_ps(bsum0[t], w0, sum0[t]);
            sum1[t] = _mm256_fmadd_ps(bsum1[t], w1, sum1[t]);
        }
    }
    for (int t = 0; t < PTQ_NT; t++) {
        _mm256_storeu_ps(y + (size_t)t * ldy,     sum0[t]);
        _mm256_storeu_ps(y + (size_t)t * ldy + 8, sum1[t]);
    }
}
