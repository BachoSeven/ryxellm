#include "quant_int.h"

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

Q_DEFINE_DOT16(bf16)
void gemm8_bf16(int nb, const uint8_t *wqs, const uint16_t *wd,
                const block_q8 *a, int astride, int ntok, float *y, int ldy, int r_off, int nout) {
    Q_GEMM8_SCALAR_LOOP(dot8_bf16, nb, wqs, wd, a, astride, ntok, y, ldy, r_off, nout);
}
Q_DEFINE_GEMM16(bf16, nb)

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
    Q_GEMM8_SCALAR_LOOP(dot8_q8_0, nb, wqs, wd, a, astride, ntok, y, ldy, r_off, nout);
#endif
}

Q_DEFINE_GEMM16(q8_0, nb)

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

Q_DEFINE_DOT16(q4_1)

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
    Q_GEMM8_SCALAR_LOOP(dot8_q4_1, nb, wqs, wd, a, astride, ntok, y, ldy, r_off, nout);
#endif
}

Q_DEFINE_GEMM16(q4_1, nb)

/* ---------- Q5_K weights (w = d*sc*q5 - dmin*m) ----------
 * 8-row repack layout per 256-elem superblock kb (nb_k = nb / 8):
 *   wqs: 8 sub-blocks of 160 B: [0..127] = nibbles (repack_q4_0 order), [128..159] = uint32_t qh[8]
 *   wd : 80 uint16_t: [0..7] = d[8], [8..15] = dmin[8], [16 + sb*8 + r] = sc | (m << 8). */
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

Q_DEFINE_DOT16(q5_K)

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
    Q_GEMM8_SCALAR_LOOP(dot8_q5_K, nb, wqs, wd, a, astride, ntok, y, ldy, r_off, nout);
#endif
}

Q_DEFINE_GEMM16(q5_K, nb)

/* ---------- Q6_K weights (w = d*sc*q6) ----------
 * 8-row repack layout per 256-elem superblock kb (nb_k = nb / 8):
 *   wqs: 8 sub-blocks of 256 B int8_t q6 in [-32..31] (same 8-row interleaved layout as repack_q8_0)
 *   wd : 72 uint16_t: [0..7] = d[8], [8 + sb*8 + r] = (uint8_t)sc[2*sb] | ((uint8_t)sc[2*sb+1] << 8). */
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

Q_DEFINE_DOT16(q6_K)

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
    Q_GEMM8_SCALAR_LOOP(dot8_q6_K, nb, wqs, wd, a, astride, ntok, y, ldy, r_off, nout);
#endif
}

Q_DEFINE_GEMM16(q6_K, nb)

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
    Q_GEMM8_SCALAR_LOOP(dot8_ptq1_0, nb32, wqs, wd, a, astride, ntok, y, ldy, r_off, nout);
#endif
}

#if defined(__AVX2__)
#define PTQ_NT 2
#include "quant_ptq_gemm16.tmpl.inc"
#undef PTQ_NT
#define PTQ_NT 3
#include "quant_ptq_gemm16.tmpl.inc"
#undef PTQ_NT
#define PTQ_NT 4
#include "quant_ptq_gemm16.tmpl.inc"
#undef PTQ_NT
#endif

void gemm16_ptq1_0(int nb32, const uint8_t *wqs0, const uint16_t *wd0,
                   const uint8_t *wqs1, const uint16_t *wd1,
                   const block_q8 *a, int astride, int ntok, float *y, int ldy) {
    if (ntok <= 0) return;
    if (ntok == 1) { dot16_ptq1_0(nb32, wqs0, wd0, wqs1, wd1, a, y); return; }
#if defined(__AVX2__)
    if (ntok == 2) { gemm16_ptq1_0_2(nb32, wqs0, wd0, wqs1, wd1, a, astride, y, ldy); return; }
    if (ntok == 3) { gemm16_ptq1_0_3(nb32, wqs0, wd0, wqs1, wd1, a, astride, y, ldy); return; }
    int tb = 0;
    for (; tb + 4 <= ntok; tb += 4)
        gemm16_ptq1_0_4(nb32, wqs0, wd0, wqs1, wd1, a + (size_t)tb * astride, astride, y + (size_t)tb * ldy, ldy);
    if (ntok - tb == 3) {
        gemm16_ptq1_0_3(nb32, wqs0, wd0, wqs1, wd1, a + (size_t)tb * astride, astride, y + (size_t)tb * ldy, ldy);
        tb += 3;
    } else if (ntok - tb >= 2) {
        gemm16_ptq1_0_2(nb32, wqs0, wd0, wqs1, wd1, a + (size_t)tb * astride, astride, y + (size_t)tb * ldy, ldy);
        tb += 2;
    }
    if (tb < ntok)
        dot16_ptq1_0(nb32, wqs0, wd0, wqs1, wd1, a + (size_t)tb * astride, y + (size_t)tb * ldy);
#else
    gemm8_ptq1_0(nb32, wqs0, wd0, a, astride, ntok, y, ldy, 0, 8);
    gemm8_ptq1_0(nb32, wqs1, wd1, a, astride, ntok, y + 8, ldy, 0, 8);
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
    Q_GEMM8_SCALAR_LOOP(dot8_nvfp4, nb32, wqs, wd, a, astride, ntok, y, ldy, r_off, nout);
#endif
}

Q_DEFINE_GEMM16(nvfp4, nb32)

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
    Q_GEMM8_SCALAR_LOOP(dot8_iq4_nl, nb, wqs, wd, a, astride, ntok, y, ldy, r_off, nout);
#endif
}

Q_DEFINE_GEMM16(iq4_nl, nb)

