#include "ops_simd.h"
#include "kv_tq4.h"
#include "arena.h"
#include <stdlib.h>
#include <string.h>

static inline xellm_kv_fmt fwd_kv_fmt(const xellm_fwd_ctx *f) {
    return f->kv_override_fmt_set ? f->kv_override_fmt : f->session->kv_fmt;
}
static inline int fwd_kv_eb(xellm_kv_fmt fmt) {
    return (fmt == XELLM_KV_FMT_F32) ? 4 : (fmt == XELLM_KV_FMT_F16 ? 2 : 1);
}

/* ---------- attention ---------- */
static void job_qk(xellm_fwd_ctx *f, int t) {
    const xellm_config *c = f->cfg; const xellm_layer *L = f->layer_w;
    const int H = c->n_head, KV = xellm_layer_kv_head(c, f->layer), D = xellm_layer_head_dim(c, f->layer), p = f->pos0 + t;
    const int rd = c->window[f->layer] ? (c->rope_dim_swa > 0 ? c->rope_dim_swa : D) : (c->rope_dim > 0 ? c->rope_dim : D);
    const int r2 = rd / 2;
    float *q = (float *)f->src + (size_t)t * H * D;
    float *k = f->kv_readonly ? NULL : (f->dst + (size_t)t * KV * D);
    const float *v = f->kv_readonly ? NULL : (f->src2 + (size_t)t * KV * D);
    void *kc_buf = NULL, *vc_buf = NULL;
    int slot = 0;
    const size_t kvd = (size_t)KV * D;
    if (!f->kv_readonly) {
        const int a = f->kc_override ? 0 : f->session->attn_idx[f->layer];
        const int win = c->window[f->layer];
        const int cap_a = f->kc_override ? f->kv_cap_override : f->session->cap_a[a];
        kc_buf = f->kc_override ? (void *)f->kc_override : f->session->k_cache[a];
        vc_buf = f->vc_override ? (void *)f->vc_override : f->session->v_cache[a];
        slot = win ? (p % cap_a) : p;
        /* Write V to vc BEFORE mutating k in-place (supports k_eq_v where v == k). */
        const xellm_kv_fmt kv_fmt = fwd_kv_fmt(f);
        const int kv_eb = fwd_kv_eb(kv_fmt);
        if (kv_fmt == XELLM_KV_FMT_TQ4) {
            const size_t hb = XELLM_TQ4_HEAD_BYTES(D);
            uint8_t *vd = (uint8_t *)vc_buf + (size_t)slot * KV * hb;
            float vn_buf[XELLM_MAX_HEAD_DIM];
            for (int kvh = 0; kvh < KV; kvh++) {
                const float *vp = v + (size_t)kvh * D;
                if (c->v_norm) {
                    rmsnorm(vp, NULL, vn_buf, D, c->eps);
                    vp = vn_buf;
                }
                xellm_tq4_pack_head(vp, vd + (size_t)kvh * hb, f->layer, kvh, D);
            }
        } else if (c->v_norm) {
            float vn_buf[XELLM_MAX_HEAD_DIM];
            if (kv_eb == 2) {
                uint16_t *vd = (uint16_t *)vc_buf + (size_t)slot * kvd;
                for (int kvh = 0; kvh < KV; kvh++) {
                    rmsnorm(v + (size_t)kvh * D, NULL, vn_buf, D, c->eps);
                    for (int d = 0; d < D; d++) vd[(size_t)kvh * D + d] = lf_f32_to_f16(vn_buf[d]);
                }
            } else {
                float *vd = (float *)vc_buf + (size_t)slot * kvd;
                for (int kvh = 0; kvh < KV; kvh++)
                    rmsnorm(v + (size_t)kvh * D, NULL, vd + (size_t)kvh * D, D, c->eps);
            }
        } else if (kv_eb == 2) {
            uint16_t *vd = (uint16_t *)vc_buf + (size_t)slot * kvd;
            size_t i = 0;
#if defined(__F16C__) && defined(__AVX2__)
            for (; i + 8 <= kvd; i += 8)
                _mm_storeu_si128((__m128i *)(vd + i), _mm256_cvtps_ph(_mm256_loadu_ps(v + i), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
#endif
            for (; i < kvd; i++) vd[i] = lf_f32_to_f16(v[i]);
        } else {
            memcpy((float *)vc_buf + (size_t)slot * kvd, v, sizeof(float) * kvd);
        }
    }

    const double *ifreq = f->ifreq_override ? f->ifreq_override : (c->window[f->layer] ? f->engine->inv_freq_swa : f->engine->inv_freq);
    float cs[XELLM_MAX_HEAD_DIM / 2], sn[XELLM_MAX_HEAD_DIM / 2];
    int rope_base = p, image_row = 0, image_col = 0;
    if (f->session && f->session->n_images > 0) {
        for (int ii = 0; ii < f->session->n_images; ii++) {
            const xellm_image_span *sp = &f->session->images[ii];
            if (p < sp->start) break;
            const int n_img = sp->width * sp->height;
            const int idx = p - sp->start;
            if (idx < n_img) {
                rope_base -= idx;
                image_row = idx / sp->width;
                image_col = idx % sp->width;
                break;
            }
            rope_base -= n_img - (sp->width > sp->height ? sp->width : sp->height);
        }
    }
    for (int j = 0; j < r2; j++) {
        int position = rope_base;
        if (image_row && j % 3 == 1 && j / 3 < c->mrope_sections[1]) position += image_row;
        if (image_col && j % 3 == 2 && j / 3 < c->mrope_sections[2]) position += image_col;
        double angle = (double)position * ifreq[j];
        cs[j] = (float)cos(angle);
        sn[j] = (float)sin(angle);
    }
    const int n_hh = f->kv_readonly ? H : (H + KV);
    for (int hh = 0; hh < n_hh; hh++) {
        float *x = hh < H ? q + (size_t)hh * D : k + (size_t)(hh - H) * D;
        const float *nw = hh < H ? L->q_norm : L->k_norm;
        if (nw) rmsnorm(x, nw, x, D, c->eps);
        int j = 0;
#if defined(__AVX2__)
        for (; j + 8 <= r2; j += 8) {
            __m256 x0 = _mm256_loadu_ps(x + j), x1 = _mm256_loadu_ps(x + j + r2);
            __m256 c0 = _mm256_loadu_ps(cs + j), s0 = _mm256_loadu_ps(sn + j);
            _mm256_storeu_ps(x + j,      _mm256_sub_ps(_mm256_mul_ps(x0, c0), _mm256_mul_ps(x1, s0)));
            _mm256_storeu_ps(x + j + r2, _mm256_add_ps(_mm256_mul_ps(x0, s0), _mm256_mul_ps(x1, c0)));
        }
#endif
        for (; j < r2; j++) {
            float x0 = x[j], x1 = x[j + r2];
            x[j] = x0 * cs[j] - x1 * sn[j];
            x[j + r2] = x0 * sn[j] + x1 * cs[j];
        }
    }
    if (!f->kv_readonly) {
        const xellm_kv_fmt kv_fmt = fwd_kv_fmt(f);
        const int kv_eb = fwd_kv_eb(kv_fmt);
        if (kv_fmt == XELLM_KV_FMT_TQ4) {
            const size_t hb = XELLM_TQ4_HEAD_BYTES(D);
            uint8_t *kd = (uint8_t *)kc_buf + (size_t)slot * KV * hb;
            for (int kvh = 0; kvh < KV; kvh++)
                xellm_tq4_pack_head(k + (size_t)kvh * D, kd + (size_t)kvh * hb, f->layer, kvh, D);
        } else if (kv_eb == 2) {
            uint16_t *kd = (uint16_t *)kc_buf + (size_t)slot * kvd;
            size_t i = 0;
#if defined(__F16C__) && defined(__AVX2__)
            for (; i + 8 <= kvd; i += 8)
                _mm_storeu_si128((__m128i *)(kd + i), _mm256_cvtps_ph(_mm256_loadu_ps(k + i), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
#endif
            for (; i < kvd; i++) kd[i] = lf_f32_to_f16(k[i]);
        } else {
            memcpy((float *)kc_buf + (size_t)slot * kvd, k, sizeof(float) * kvd);
        }
    }
}
void ops_qk_prep(xellm_fwd_ctx *f, float *q, float *k, const float *v) {
    f->src = q; f->dst = k; f->src2 = v;
    run_tokens(f, job_qk);
}

/* ---------- 1-pass Online Softmax FlashAttention & Flash-Decoding ---------- */
#define ATTN_BT 8

#if defined(__AVX2__)
static inline __m128 hsum4_256_ps(__m256 s0, __m256 s1, __m256 s2, __m256 s3) {
    __m128 t0 = _mm_add_ps(_mm256_castps256_ps128(s0), _mm256_extractf128_ps(s0, 1));
    __m128 t1 = _mm_add_ps(_mm256_castps256_ps128(s1), _mm256_extractf128_ps(s1, 1));
    __m128 t2 = _mm_add_ps(_mm256_castps256_ps128(s2), _mm256_extractf128_ps(s2, 1));
    __m128 t3 = _mm_add_ps(_mm256_castps256_ps128(s3), _mm256_extractf128_ps(s3, 1));
    _MM_TRANSPOSE4_PS(t0, t1, t2, t3);
    return _mm_add_ps(_mm_add_ps(t0, t2), _mm_add_ps(t1, t3));
}
#endif

static inline const float *unpack_kv_f32(const void *base, size_t off, int D, int kv_eb, float *buf) {
    if (kv_eb == 4) return (const float *)base + off;
    const uint16_t *h = (const uint16_t *)base + off;
    int d = 0;
#if defined(__F16C__) && defined(__AVX2__)
    for (; d + 8 <= D; d += 8)
        _mm256_storeu_ps(buf + d, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(h + d))));
#endif
    for (; d < D; d++) buf[d] = lf_f16_to_f32(h[d]);
    return buf;
}

static inline float exp_fast1(float x) {
#if defined(__AVX2__)
    return _mm256_cvtss_f32(exp256_ps(_mm256_set1_ps(x)));
#else
    return expf(x);
#endif
}

/* Computes 256-key L1-tiled FlashAttention-2 chunk [kp_lo, kp_hi) for bt tokens (1..ATTN_BT) and nh heads (1..4). */
static void attn_chunk_tile(const xellm_fwd_ctx *f, int a, int win, int cap_a, int kvh, int h0, int nh,
                            int tb, int bt, int kp_lo, int kp_hi, const float *q_all, float scale,
                            float m_out[][4], float l_out[][4], float acc_out[][4][XELLM_MAX_HEAD_DIM], int has_out[]) {
    const xellm_kv_fmt kv_fmt = fwd_kv_fmt(f);
    const int H = f->cfg->n_head, KV = xellm_layer_kv_head(f->cfg, f->layer), D = xellm_layer_head_dim(f->cfg, f->layer), kv_eb = fwd_kv_eb(kv_fmt);
    const void *kc = f->kc_override ? f->kc_override : f->session->k_cache[a];
    const void *vc = f->vc_override ? f->vc_override : f->session->v_cache[a];
    const int clen = kp_hi - kp_lo;
    int vlen[ATTN_BT];
    const float *qp[ATTN_BT][4];
    for (int u = 0; u < bt; u++) {
        int lim = f->kv_limit > 0 ? f->kv_limit : (f->pos0 + tb + u + 1);
        if (lim > kp_hi) lim = kp_hi;
        vlen[u] = lim > kp_lo ? lim - kp_lo : 0;
        has_out[u] = vlen[u] > 0;
        for (int r = 0; r < 4; r++) {
            int hr = r < nh ? r : 0;
            qp[u][r] = q_all + ((size_t)(tb + u) * H + h0 + hr) * D;
        }
    }

    /* 1. Q @ K^T -> sc[u][r][0..clen-1], reading & unpacking each K row once across all bt * nh queries */
    _Alignas(32) float sc[ATTN_BT][4][XELLM_KV_CHUNK];
    float kf_buf[XELLM_MAX_HEAD_DIM];
    const __m128 vscale = _mm_set1_ps(scale);

    int i = 0;
    if (kv_fmt == XELLM_KV_FMT_TQ4) {
        const size_t hb = XELLM_TQ4_HEAD_BYTES(D);
        float q_had[ATTN_BT][4][XELLM_MAX_HEAD_DIM];
        for (int u = 0; u < bt; u++) {
            if (!has_out[u]) continue;
            for (int r = 0; r < nh; r++) {
                memcpy(q_had[u][r], qp[u][r], sizeof(float) * (size_t)D);
                xellm_tq4_transform_q(q_had[u][r], f->layer, kvh, D);
            }
        }
        for (int k = 0; k < clen; k++) {
            const int kp = kp_lo + k, slot = win ? (kp % cap_a) : kp;
            const uint8_t *kp_tq4 = (const uint8_t *)kc + ((size_t)slot * KV + kvh) * hb;
            for (int u = 0; u < bt; u++) {
                if (k >= vlen[u]) continue;
                float tmp[4] = {0, 0, 0, 0};
                xellm_tq4_dot_k_1q(q_had[u][0], q_had[u][1], q_had[u][2], q_had[u][3], nh, kp_tq4, D, scale, tmp);
                for (int r = 0; r < nh; r++) sc[u][r][k] = tmp[r];
            }
        }
        i = clen;
    }
#if defined(__AVX2__) && defined(__F16C__)
    if (kv_eb == 2 && bt == 1) {
        const float *q0 = qp[0][0], *q1 = qp[0][1], *q2 = qp[0][2], *q3 = qp[0][3];
        for (; i + 2 <= clen; i += 2) {
            if (i >= vlen[0]) {
                sc[0][0][i] = -INFINITY; sc[0][1][i] = -INFINITY;
                sc[0][2][i] = -INFINITY; sc[0][3][i] = -INFINITY;
                sc[0][0][i + 1] = -INFINITY; sc[0][1][i + 1] = -INFINITY;
                sc[0][2][i + 1] = -INFINITY; sc[0][3][i + 1] = -INFINITY;
                continue;
            }
            const int kp0 = kp_lo + i, slot0 = win ? (kp0 % cap_a) : kp0;
            const int kp1 = kp_lo + i + 1, slot1 = win ? (kp1 % cap_a) : kp1;
            const uint16_t *k0_ptr = (const uint16_t *)kc + ((size_t)slot0 * KV + kvh) * D;
            const uint16_t *k1_ptr = (const uint16_t *)kc + ((size_t)slot1 * KV + kvh) * D;

            __m256 s00 = _mm256_setzero_ps(), s01 = _mm256_setzero_ps();
            __m256 s10 = _mm256_setzero_ps(), s11 = _mm256_setzero_ps();
            __m256 s20 = _mm256_setzero_ps(), s21 = _mm256_setzero_ps();
            __m256 s30 = _mm256_setzero_ps(), s31 = _mm256_setzero_ps();

            for (int d = 0; d < D; d += 8) {
                __m256 kv0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(k0_ptr + d)));
                __m256 kv1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(k1_ptr + d)));
                __m256 qv0 = _mm256_loadu_ps(q0 + d);
                __m256 qv1 = _mm256_loadu_ps(q1 + d);
                __m256 qv2 = _mm256_loadu_ps(q2 + d);
                __m256 qv3 = _mm256_loadu_ps(q3 + d);

                s00 = _mm256_fmadd_ps(qv0, kv0, s00);
                s01 = _mm256_fmadd_ps(qv0, kv1, s01);
                s10 = _mm256_fmadd_ps(qv1, kv0, s10);
                s11 = _mm256_fmadd_ps(qv1, kv1, s11);
                s20 = _mm256_fmadd_ps(qv2, kv0, s20);
                s21 = _mm256_fmadd_ps(qv2, kv1, s21);
                s30 = _mm256_fmadd_ps(qv3, kv0, s30);
                s31 = _mm256_fmadd_ps(qv3, kv1, s31);
            }

            __m128 sum00 = _mm_add_ps(_mm256_castps256_ps128(s00), _mm256_extractf128_ps(s00, 1));
            __m128 sum10 = _mm_add_ps(_mm256_castps256_ps128(s10), _mm256_extractf128_ps(s10, 1));
            __m128 sum20 = _mm256_castps256_ps128(s20), sum30 = _mm256_castps256_ps128(s30);
            sum20 = _mm_add_ps(sum20, _mm256_extractf128_ps(s20, 1));
            sum30 = _mm_add_ps(sum30, _mm256_extractf128_ps(s30, 1));
            _MM_TRANSPOSE4_PS(sum00, sum10, sum20, sum30);
            __m128 tot0 = _mm_mul_ps(_mm_add_ps(_mm_add_ps(sum00, sum20), _mm_add_ps(sum10, sum30)), vscale);
            float tmp0[4]; _mm_storeu_ps(tmp0, tot0);
            for (int r = 0; r < nh; r++) sc[0][r][i] = tmp0[r];

            if (i + 1 < vlen[0]) {
                __m128 sum01 = _mm_add_ps(_mm256_castps256_ps128(s01), _mm256_extractf128_ps(s01, 1));
                __m128 sum11 = _mm_add_ps(_mm256_castps256_ps128(s11), _mm256_extractf128_ps(s11, 1));
                __m128 sum21 = _mm256_castps256_ps128(s21), sum31 = _mm256_castps256_ps128(s31);
                sum21 = _mm_add_ps(sum21, _mm256_extractf128_ps(s21, 1));
                sum31 = _mm_add_ps(sum31, _mm256_extractf128_ps(s31, 1));
                _MM_TRANSPOSE4_PS(sum01, sum11, sum21, sum31);
                __m128 tot1 = _mm_mul_ps(_mm_add_ps(_mm_add_ps(sum01, sum21), _mm_add_ps(sum11, sum31)), vscale);
                float tmp1[4]; _mm_storeu_ps(tmp1, tot1);
                for (int r = 0; r < nh; r++) sc[0][r][i + 1] = tmp1[r];
            } else {
                for (int r = 0; r < nh; r++) sc[0][r][i + 1] = -INFINITY;
            }
        }
    }
#endif

    for (; i < clen; i++) {
        const int kp = kp_lo + i, slot = win ? (kp % cap_a) : kp;
        const float *kf = unpack_kv_f32(kc, ((size_t)slot * KV + kvh) * D, D, kv_eb, kf_buf);
#if defined(__AVX2__)
        for (int u = 0; u < bt; u++) {
            if (i >= vlen[u]) continue;
            const float *q0 = qp[u][0], *q1 = qp[u][1], *q2 = qp[u][2], *q3 = qp[u][3];
            __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
            __m256 s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
            for (int d = 0; d < D; d += 8) {
                __m256 kv = _mm256_loadu_ps(kf + d);
                s0 = _mm256_fmadd_ps(_mm256_loadu_ps(q0 + d), kv, s0);
                s1 = _mm256_fmadd_ps(_mm256_loadu_ps(q1 + d), kv, s1);
                s2 = _mm256_fmadd_ps(_mm256_loadu_ps(q2 + d), kv, s2);
                s3 = _mm256_fmadd_ps(_mm256_loadu_ps(q3 + d), kv, s3);
            }
            __m128 vs = _mm_mul_ps(hsum4_256_ps(s0, s1, s2, s3), vscale);
            float tmp[4]; _mm_storeu_ps(tmp, vs);
            for (int r = 0; r < nh; r++) sc[u][r][i] = tmp[r];
        }
#else
        for (int u = 0; u < bt; u++) {
            if (i >= vlen[u]) continue;
            for (int r = 0; r < nh; r++) sc[u][r][i] = dot_f32(qp[u][r], kf, D) * scale;
        }
#endif
    }

    /* 2. Vectorized block softmax: m_out, sc <- exp(sc - m_out), l_out = sum(sc) */
    for (int u = 0; u < bt; u++) {
        const int vl = vlen[u];
        if (vl <= 0) continue;
        for (int r = 0; r < nh; r++) {
            float *sr = sc[u][r];
#if defined(__AVX2__)
            __m256 vmax = _mm256_set1_ps(-INFINITY);
            int i = 0;
            for (; i + 8 <= vl; i += 8) vmax = _mm256_max_ps(vmax, _mm256_load_ps(sr + i));
            __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
            m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
            m128 = _mm_max_ss(m128, _mm_shuffle_ps(m128, m128, 1));
            float mx = _mm_cvtss_f32(m128);
            for (; i < vl; i++) if (sr[i] > mx) mx = sr[i];
            for (int pad = vl; pad < ((vl + 7) & ~7); pad++) sr[pad] = -INFINITY;
            __m256 vmx = _mm256_set1_ps(mx), vsum = _mm256_setzero_ps();
            for (i = 0; i < vl; i += 8) {
                __m256 p = exp256_ps(_mm256_sub_ps(_mm256_load_ps(sr + i), vmx));
                _mm256_store_ps(sr + i, p);
                vsum = _mm256_add_ps(vsum, p);
            }
            m_out[u][r] = mx;
            l_out[u][r] = hsum256_ps(vsum);
#else
            float mx = -INFINITY;
            for (int i = 0; i < vl; i++) if (sr[i] > mx) mx = sr[i];
            float sum = 0.0f;
            for (int i = 0; i < vl; i++) { sr[i] = exp_fast1(sr[i] - mx); sum += sr[i]; }
            m_out[u][r] = mx;
            l_out[u][r] = sum;
#endif
        }
    }

    /* 3. Register-resident P @ V */
    if (kv_fmt == XELLM_KV_FMT_TQ4) {
        const size_t hb = XELLM_TQ4_HEAD_BYTES(D);
        for (int u = 0; u < bt; u++)
            if (has_out[u])
                for (int r = 0; r < nh; r++)
                    memset(acc_out[u][r], 0, sizeof(float) * (size_t)D);
        for (int k = 0; k < clen; k++) {
            const int kp = kp_lo + k, slot = win ? (kp % cap_a) : kp;
            const uint8_t *vp_tq4 = (const uint8_t *)vc + ((size_t)slot * KV + kvh) * hb;
            for (int u = 0; u < bt; u++) {
                if (k >= vlen[u]) continue;
                for (int r = 0; r < nh; r++)
                    xellm_tq4_accum_v(vp_tq4, sc[u][r][k], acc_out[u][r], D);
            }
        }
        for (int u = 0; u < bt; u++)
            if (has_out[u])
                for (int r = 0; r < nh; r++)
                    xellm_tq4_untransform_o(acc_out[u][r], f->layer, kvh, D);
        return;
    }
#if defined(__AVX2__)
    float vf_tile[64][XELLM_MAX_HEAD_DIM];
    for (int u = 0; u < bt; u++)
        if (has_out[u])
            for (int r = 0; r < nh; r++)
                memset(acc_out[u][r], 0, sizeof(float) * (size_t)D);
    for (int i0 = 0; i0 < clen; i0 += 64) {
        const int ilim = clen - i0 < 64 ? clen - i0 : 64;
        for (int ii = 0; ii < ilim; ii++) {
            const int kp = kp_lo + i0 + ii, slot = win ? (kp % cap_a) : kp;
            const size_t off = ((size_t)slot * KV + kvh) * D;
            if (kv_eb == 4) memcpy(vf_tile[ii], (const float *)vc + off, sizeof(float) * (size_t)D);
            else unpack_kv_f32(vc, off, D, kv_eb, vf_tile[ii]);
        }
        for (int u = 0; u < bt; u++) {
            int ulim = vlen[u] - i0;
            if (ulim <= 0) continue;
            if (ulim > ilim) ulim = ilim;
            for (int r = 0; r < nh; r++) {
                const float *sr = sc[u][r] + i0;
                for (int d0 = 0; d0 < D; d0 += 64) {
                    const int drem = D - d0;
                    if (drem >= 64) {
                        __m256 a0 = _mm256_loadu_ps(acc_out[u][r] + d0);
                        __m256 a1 = _mm256_loadu_ps(acc_out[u][r] + d0 + 8);
                        __m256 a2 = _mm256_loadu_ps(acc_out[u][r] + d0 + 16);
                        __m256 a3 = _mm256_loadu_ps(acc_out[u][r] + d0 + 24);
                        __m256 a4 = _mm256_loadu_ps(acc_out[u][r] + d0 + 32);
                        __m256 a5 = _mm256_loadu_ps(acc_out[u][r] + d0 + 40);
                        __m256 a6 = _mm256_loadu_ps(acc_out[u][r] + d0 + 48);
                        __m256 a7 = _mm256_loadu_ps(acc_out[u][r] + d0 + 56);
                        for (int ii = 0; ii < ulim; ii++) {
                            float w = sr[ii];
                            if (w == 0.0f) continue;
                            __m256 vw = _mm256_set1_ps(w);
                            const float *vp = vf_tile[ii] + d0;
                            a0 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vp),      a0);
                            a1 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vp + 8),  a1);
                            a2 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vp + 16), a2);
                            a3 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vp + 24), a3);
                            a4 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vp + 32), a4);
                            a5 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vp + 40), a5);
                            a6 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vp + 48), a6);
                            a7 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vp + 56), a7);
                        }
                        _mm256_storeu_ps(acc_out[u][r] + d0,      a0);
                        _mm256_storeu_ps(acc_out[u][r] + d0 + 8,  a1);
                        _mm256_storeu_ps(acc_out[u][r] + d0 + 16, a2);
                        _mm256_storeu_ps(acc_out[u][r] + d0 + 24, a3);
                        _mm256_storeu_ps(acc_out[u][r] + d0 + 32, a4);
                        _mm256_storeu_ps(acc_out[u][r] + d0 + 40, a5);
                        _mm256_storeu_ps(acc_out[u][r] + d0 + 48, a6);
                        _mm256_storeu_ps(acc_out[u][r] + d0 + 56, a7);
                    } else {
                        /* D == 32 tail */
                        __m256 a0 = _mm256_loadu_ps(acc_out[u][r] + d0);
                        __m256 a1 = _mm256_loadu_ps(acc_out[u][r] + d0 + 8);
                        __m256 a2 = _mm256_loadu_ps(acc_out[u][r] + d0 + 16);
                        __m256 a3 = _mm256_loadu_ps(acc_out[u][r] + d0 + 24);
                        for (int ii = 0; ii < ulim; ii++) {
                            float w = sr[ii];
                            if (w == 0.0f) continue;
                            __m256 vw = _mm256_set1_ps(w);
                            const float *vp = vf_tile[ii] + d0;
                            a0 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vp),      a0);
                            a1 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vp + 8),  a1);
                            a2 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vp + 16), a2);
                            a3 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vp + 24), a3);
                        }
                        _mm256_storeu_ps(acc_out[u][r] + d0,      a0);
                        _mm256_storeu_ps(acc_out[u][r] + d0 + 8,  a1);
                        _mm256_storeu_ps(acc_out[u][r] + d0 + 16, a2);
                        _mm256_storeu_ps(acc_out[u][r] + d0 + 24, a3);
                    }
                }
            }
        }
    }
#else
    float vf_buf[XELLM_MAX_HEAD_DIM];
    for (int u = 0; u < bt; u++)
        if (has_out[u])
            for (int r = 0; r < nh; r++)
                memset(acc_out[u][r], 0, sizeof(float) * (size_t)D);
    for (int i = 0; i < clen; i++) {
        const int kp = kp_lo + i, slot = win ? (kp % cap_a) : kp;
        const float *vf = unpack_kv_f32(vc, ((size_t)slot * KV + kvh) * D, D, kv_eb, vf_buf);
        for (int u = 0; u < bt; u++) {
            if (i >= vlen[u]) continue;
            for (int r = 0; r < nh; r++) {
                float w = sc[u][r][i];
                if (w == 0.0f) continue;
                for (int d = 0; d < D; d++) acc_out[u][r][d] = fmaf(w, vf[d], acc_out[u][r][d]);
            }
        }
    }
#endif
}

static inline void attn_merge_4h(int nh, int D, float *m_tot, float *l_tot, float acc_tot[][XELLM_MAX_HEAD_DIM],
                                 const float *m_c, const float *l_c, float acc_c[][XELLM_MAX_HEAD_DIM], int *init) {
    if (!*init) {
        *init = 1;
        for (int r = 0; r < nh; r++) {
            m_tot[r] = m_c[r]; l_tot[r] = l_c[r];
            memcpy(acc_tot[r], acc_c[r], sizeof(float) * (size_t)D);
        }
        return;
    }
    for (int r = 0; r < nh; r++) {
        float mo = m_tot[r], mc = m_c[r], mn = mo > mc ? mo : mc;
        float sp = exp_fast1(mo - mn), sc = exp_fast1(mc - mn);
        m_tot[r] = mn;
        l_tot[r] = l_tot[r] * sp + l_c[r] * sc;
        int d = 0;
#if defined(__AVX2__)
        __m256 vsp = _mm256_set1_ps(sp), vsc = _mm256_set1_ps(sc);
        for (; d + 8 <= D; d += 8) {
            __m256 a0 = _mm256_mul_ps(_mm256_loadu_ps(acc_tot[r] + d), vsp);
            _mm256_storeu_ps(acc_tot[r] + d, _mm256_fmadd_ps(_mm256_loadu_ps(acc_c[r] + d), vsc, a0));
        }
#endif
        for (; d < D; d++) acc_tot[r][d] = fmaf(acc_c[r][d], sc, acc_tot[r][d] * sp);
    }
}

static inline void attn_write_out_4h(int H, int D, int t, int h0, int nh, const float *gate, int ld_gate,
                                     const float *l_tot, float acc_tot[][XELLM_MAX_HEAD_DIM], float *out) {
    const int elem_gate = (gate && ld_gate > H);
    for (int r = 0; r < nh; r++) {
        float *o = out + ((size_t)t * H + h0 + r) * D;
        if (elem_gate) {
            const float sc = 1.0f / l_tot[r];
            const float *gp = gate + (size_t)t * ld_gate + (size_t)(h0 + r) * 2 * D + D;
            for (int d = 0; d < D; d++)
                o[d] = acc_tot[r][d] * sc * (1.0f / (1.0f + expf(-gp[d])));
        } else {
            const float g = gate ? (1.0f / (1.0f + expf(-gate[(size_t)t * H + h0 + r]))) : 1.0f;
            const float sc = g / l_tot[r];
            int d = 0;
#if defined(__AVX2__)
            __m256 vsc = _mm256_set1_ps(sc);
            for (; d + 8 <= D; d += 8)
                _mm256_storeu_ps(o + d, _mm256_mul_ps(_mm256_loadu_ps(acc_tot[r] + d), vsc));
#endif
            for (; d < D; d++) o[d] = acc_tot[r][d] * sc;
        }
    }
}

typedef struct {
    xellm_fwd_ctx *fwd; const float *query, *gate; float *out;
    int attn_idx, win, cap_a, gpk, n_groups, n_chunks, n_tb, ld_gate, kv_start, chunk_sz;
    float scale;
} attn_job_ctx;

/* Single-token (bt == 1) 256-key FlashAttention-2 chunk: 4 KiB stack (no vf_tile[64][512]). */
static void attn_chunk_tile_tg1(const xellm_fwd_ctx *f, int a, int win, int cap_a, int kvh, int h0, int nh,
                                int kp_lo, int kp_hi, const float *q_all, float scale,
                                float m_out[4], float l_out[4], float acc_out[4][XELLM_MAX_HEAD_DIM], int *has_out) {
    const xellm_kv_fmt kv_fmt = fwd_kv_fmt(f);
    const int KV = xellm_layer_kv_head(f->cfg, f->layer), D = xellm_layer_head_dim(f->cfg, f->layer), kv_eb = fwd_kv_eb(kv_fmt);
    const void *kc = f->kc_override ? f->kc_override : f->session->k_cache[a];
    const void *vc = f->vc_override ? f->vc_override : f->session->v_cache[a];
    const int clen = kp_hi - kp_lo;
    int lim = f->kv_limit > 0 ? f->kv_limit : (f->pos0 + 1);
    if (lim > kp_hi) lim = kp_hi;
    const int vl = lim > kp_lo ? lim - kp_lo : 0;
    *has_out = vl > 0;
    if (vl <= 0) return;

    const float *qp[4];
    for (int r = 0; r < 4; r++) {
        int hr = r < nh ? r : 0;
        qp[r] = q_all + (size_t)(h0 + hr) * D;
    }

    _Alignas(32) float sc[4][XELLM_KV_CHUNK];
    int i = 0;
    if (kv_fmt == XELLM_KV_FMT_TQ4) {
        const size_t hb = XELLM_TQ4_HEAD_BYTES(D);
        float q_had[4][XELLM_MAX_HEAD_DIM];
        for (int r = 0; r < nh; r++) {
            memcpy(q_had[r], qp[r], sizeof(float) * (size_t)D);
            xellm_tq4_transform_q(q_had[r], f->layer, kvh, D);
        }
        for (; i + 2 <= vl; i += 2) {
            const int kp0 = kp_lo + i, slot0 = win ? (kp0 % cap_a) : kp0;
            const int kp1 = kp_lo + i + 1, slot1 = win ? (kp1 % cap_a) : kp1;
            const uint8_t *k0_ptr = (const uint8_t *)kc + ((size_t)slot0 * KV + kvh) * hb;
            const uint8_t *k1_ptr = (const uint8_t *)kc + ((size_t)slot1 * KV + kvh) * hb;
            float t0[4] = {0, 0, 0, 0}, t1[4] = {0, 0, 0, 0};
            xellm_tq4_dot_k_4q(q_had[0], q_had[1], q_had[2], q_had[3], nh, k0_ptr, k1_ptr, D, scale, t0, t1);
            for (int r = 0; r < nh; r++) { sc[r][i] = t0[r]; sc[r][i + 1] = t1[r]; }
        }
        if (i < vl) {
            const int kp = kp_lo + i, slot = win ? (kp % cap_a) : kp;
            const uint8_t *k_ptr = (const uint8_t *)kc + ((size_t)slot * KV + kvh) * hb;
            float t[4] = {0, 0, 0, 0};
            xellm_tq4_dot_k_1q(q_had[0], q_had[1], q_had[2], q_had[3], nh, k_ptr, D, scale, t);
            for (int r = 0; r < nh; r++) sc[r][i] = t[r];
            i++;
        }
    }
#if defined(__AVX2__) && defined(__F16C__)
    const __m128 vscale = _mm_set1_ps(scale);
    if (kv_eb == 2) {
        const float *q0 = qp[0], *q1 = qp[1], *q2 = qp[2], *q3 = qp[3];
        for (; i + 2 <= vl; i += 2) {
            const int kp0 = kp_lo + i, slot0 = win ? (kp0 % cap_a) : kp0;
            const int kp1 = kp_lo + i + 1, slot1 = win ? (kp1 % cap_a) : kp1;
            const uint16_t *k0_ptr = (const uint16_t *)kc + ((size_t)slot0 * KV + kvh) * D;
            const uint16_t *k1_ptr = (const uint16_t *)kc + ((size_t)slot1 * KV + kvh) * D;
            __m256 s00 = _mm256_setzero_ps(), s01 = _mm256_setzero_ps();
            __m256 s10 = _mm256_setzero_ps(), s11 = _mm256_setzero_ps();
            __m256 s20 = _mm256_setzero_ps(), s21 = _mm256_setzero_ps();
            __m256 s30 = _mm256_setzero_ps(), s31 = _mm256_setzero_ps();
            for (int d = 0; d < D; d += 8) {
                __m256 kv0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(k0_ptr + d)));
                __m256 kv1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(k1_ptr + d)));
                __m256 qv0 = _mm256_loadu_ps(q0 + d);
                s00 = _mm256_fmadd_ps(qv0, kv0, s00);
                s01 = _mm256_fmadd_ps(qv0, kv1, s01);
                if (nh > 1) {
                    __m256 qv1 = _mm256_loadu_ps(q1 + d);
                    s10 = _mm256_fmadd_ps(qv1, kv0, s10);
                    s11 = _mm256_fmadd_ps(qv1, kv1, s11);
                }
                if (nh > 2) {
                    __m256 qv2 = _mm256_loadu_ps(q2 + d);
                    s20 = _mm256_fmadd_ps(qv2, kv0, s20);
                    s21 = _mm256_fmadd_ps(qv2, kv1, s21);
                }
                if (nh > 3) {
                    __m256 qv3 = _mm256_loadu_ps(q3 + d);
                    s30 = _mm256_fmadd_ps(qv3, kv0, s30);
                    s31 = _mm256_fmadd_ps(qv3, kv1, s31);
                }
            }
            __m128 sum00 = _mm_add_ps(_mm256_castps256_ps128(s00), _mm256_extractf128_ps(s00, 1));
            __m128 sum10 = _mm_add_ps(_mm256_castps256_ps128(s10), _mm256_extractf128_ps(s10, 1));
            __m128 sum20 = _mm_add_ps(_mm256_castps256_ps128(s20), _mm256_extractf128_ps(s20, 1));
            __m128 sum30 = _mm_add_ps(_mm256_castps256_ps128(s30), _mm256_extractf128_ps(s30, 1));
            _MM_TRANSPOSE4_PS(sum00, sum10, sum20, sum30);
            __m128 vs0 = _mm_mul_ps(_mm_add_ps(_mm_add_ps(sum00, sum20), _mm_add_ps(sum10, sum30)), vscale);

            __m128 sum01 = _mm_add_ps(_mm256_castps256_ps128(s01), _mm256_extractf128_ps(s01, 1));
            __m128 sum11 = _mm_add_ps(_mm256_castps256_ps128(s11), _mm256_extractf128_ps(s11, 1));
            __m128 sum21 = _mm_add_ps(_mm256_castps256_ps128(s21), _mm256_extractf128_ps(s21, 1));
            __m128 sum31 = _mm_add_ps(_mm256_castps256_ps128(s31), _mm256_extractf128_ps(s31, 1));
            _MM_TRANSPOSE4_PS(sum01, sum11, sum21, sum31);
            __m128 vs1 = _mm_mul_ps(_mm_add_ps(_mm_add_ps(sum01, sum21), _mm_add_ps(sum11, sum31)), vscale);

            float t0[4], t1[4];
            _mm_storeu_ps(t0, vs0); _mm_storeu_ps(t1, vs1);
            for (int r = 0; r < nh; r++) { sc[r][i] = t0[r]; sc[r][i + 1] = t1[r]; }
        }
    }
#endif
    for (; i < vl; i++) {
        const int kp = kp_lo + i, slot = win ? (kp % cap_a) : kp;
        const size_t off = ((size_t)slot * KV + kvh) * D;
        float kf_buf[XELLM_MAX_HEAD_DIM];
        const float *kf;
        if (kv_eb == 4) kf = (const float *)kc + off;
        else { unpack_kv_f32(kc, off, D, kv_eb, kf_buf); kf = kf_buf; }
#if defined(__AVX2__)
        const float *q0 = qp[0], *q1 = qp[1], *q2 = qp[2], *q3 = qp[3];
        __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
        __m256 s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
        for (int d = 0; d < D; d += 8) {
            __m256 kv = _mm256_loadu_ps(kf + d);
            s0 = _mm256_fmadd_ps(_mm256_loadu_ps(q0 + d), kv, s0);
            s1 = _mm256_fmadd_ps(_mm256_loadu_ps(q1 + d), kv, s1);
            s2 = _mm256_fmadd_ps(_mm256_loadu_ps(q2 + d), kv, s2);
            s3 = _mm256_fmadd_ps(_mm256_loadu_ps(q3 + d), kv, s3);
        }
        __m128 vs = _mm_mul_ps(hsum4_256_ps(s0, s1, s2, s3), vscale);
        float tmp[4]; _mm_storeu_ps(tmp, vs);
        for (int r = 0; r < nh; r++) sc[r][i] = tmp[r];
#else
        for (int r = 0; r < nh; r++) sc[r][i] = dot_f32(qp[r], kf, D) * scale;
#endif
    }

    for (int r = 0; r < nh; r++) {
        float *sr = sc[r];
#if defined(__AVX2__)
        __m256 vmax = _mm256_set1_ps(-INFINITY);
        int k = 0;
        for (; k + 8 <= vl; k += 8) vmax = _mm256_max_ps(vmax, _mm256_load_ps(sr + k));
        __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
        m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
        m128 = _mm_max_ss(m128, _mm_shuffle_ps(m128, m128, 1));
        float mx = _mm_cvtss_f32(m128);
        for (; k < vl; k++) if (sr[k] > mx) mx = sr[k];
        for (int pad = vl; pad < ((vl + 7) & ~7); pad++) sr[pad] = -INFINITY;
        __m256 vmx = _mm256_set1_ps(mx), vsum = _mm256_setzero_ps();
        for (k = 0; k < vl; k += 8) {
            __m256 p = exp256_ps(_mm256_sub_ps(_mm256_load_ps(sr + k), vmx));
            _mm256_store_ps(sr + k, p);
            vsum = _mm256_add_ps(vsum, p);
        }
        m_out[r] = mx;
        l_out[r] = hsum256_ps(vsum);
#else
        float mx = -INFINITY;
        for (int k = 0; k < vl; k++) if (sr[k] > mx) mx = sr[k];
        float sum = 0.0f;
        for (int k = 0; k < vl; k++) { sr[k] = exp_fast1(sr[k] - mx); sum += sr[k]; }
        m_out[r] = mx;
        l_out[r] = sum;
#endif
    }

    for (int r = 0; r < nh; r++) memset(acc_out[r], 0, sizeof(float) * (size_t)D);
    if (kv_fmt == XELLM_KV_FMT_TQ4) {
        const size_t hb = XELLM_TQ4_HEAD_BYTES(D);
        float *acc_ptrs[4] = { acc_out[0], acc_out[1], acc_out[2], acc_out[3] };
        for (int k = 0; k < vl; k++) {
            const int kp = kp_lo + k, slot = win ? (kp % cap_a) : kp;
            const uint8_t *vp = (const uint8_t *)vc + ((size_t)slot * KV + kvh) * hb;
            float w[4] = {
                sc[0][k],
                nh > 1 ? sc[1][k] : 0.0f,
                nh > 2 ? sc[2][k] : 0.0f,
                nh > 3 ? sc[3][k] : 0.0f
            };
            xellm_tq4_accum_v_gqa(vp, w, acc_ptrs, nh, D);
        }
        for (int r = 0; r < nh; r++)
            xellm_tq4_untransform_o(acc_out[r], f->layer, kvh, D);
        return;
    }
#if defined(__AVX2__) && defined(__F16C__)
    if (kv_eb == 2) {
        for (int k = 0; k < vl; k++) {
            const int kp = kp_lo + k, slot = win ? (kp % cap_a) : kp;
            const uint16_t *vp = (const uint16_t *)vc + ((size_t)slot * KV + kvh) * D;
            for (int r = 0; r < nh; r++) {
                float w = sc[r][k];
                if (w == 0.0f) continue;
                __m256 vw = _mm256_set1_ps(w);
                float *ao = acc_out[r];
                int d = 0;
                for (; d + 16 <= D; d += 16) {
                    __m256 v0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(vp + d)));
                    __m256 v1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(vp + d + 8)));
                    _mm256_storeu_ps(ao + d,     _mm256_fmadd_ps(vw, v0, _mm256_loadu_ps(ao + d)));
                    _mm256_storeu_ps(ao + d + 8, _mm256_fmadd_ps(vw, v1, _mm256_loadu_ps(ao + d + 8)));
                }
                for (; d < D; d++) ao[d] += w * lf_f16_to_f32(vp[d]);
            }
        }
        return;
    }
#endif
    (void)clen;
    for (int k = 0; k < vl; k++) {
        const int kp = kp_lo + k, slot = win ? (kp % cap_a) : kp;
        const size_t off = ((size_t)slot * KV + kvh) * D;
        float vf_buf[XELLM_MAX_HEAD_DIM];
        const float *vp;
        if (kv_eb == 4) vp = (const float *)vc + off;
        else { unpack_kv_f32(vc, off, D, kv_eb, vf_buf); vp = vf_buf; }
        for (int r = 0; r < nh; r++) {
            float w = sc[r][k];
            if (w == 0.0f) continue;
            for (int d = 0; d < D; d++) acc_out[r][d] += w * vp[d];
        }
    }
}

/* Mode 1: TG long-context Flash-Decoding across (hg, chunk) on all fast cores */
static void attn_tg_decode_job(void *c, int tid, int nth) {
    (void)tid; (void)nth;
    attn_job_ctx *j = c; xellm_fwd_ctx *f = j->fwd;
    const int H = f->cfg->n_head, KV = xellm_layer_kv_head(f->cfg, f->layer), D = xellm_layer_head_dim(f->cfg, f->layer), grp = H / KV;
    const int kv_end = f->kv_limit > 0 ? f->kv_limit : (f->pos0 + 1);
    const int stride_p = D + 2, total = j->n_groups * j->n_chunks;
    int lo, hi;
    while (pool_next(f->engine->pool, total, 1, &lo, &hi)) {
        if (f->session && f->session->abort_flag && *f->session->abort_flag >= 2) break;
        for (int idx = lo; idx < hi; idx++) {
            const int hg = idx / j->n_chunks, ch = idx % j->n_chunks;
            const int kvh = hg / j->gpk, g0 = (hg % j->gpk) * 4;
            const int h0 = kvh * grp + g0, nh = grp - g0 < 4 ? grp - g0 : 4;
            const int kp_lo = j->kv_start + ch * j->chunk_sz;
            const int kp_hi = kp_lo + j->chunk_sz < kv_end ? kp_lo + j->chunk_sz : kv_end;
            float mc[4], lc[4], acc_c[4][XELLM_MAX_HEAD_DIM]; int has = 0;
            attn_chunk_tile_tg1(f, j->attn_idx, j->win, j->cap_a, kvh, h0, nh, kp_lo, kp_hi, j->query, j->scale, mc, lc, acc_c, &has);
            for (int r = 0; r < nh; r++) {
                float *dst = f->session->attn_part + ((size_t)ch * H + h0 + r) * stride_p;
                dst[0] = mc[r]; dst[1] = lc[r];
                memcpy(dst + 2, acc_c[r], sizeof(float) * (size_t)D);
            }
        }
    }
}

/* Mode 2: PP global attention tiled across [ATTN_BT tokens x 4 GQA heads] per KV pass */
static void attn_pp_global_job(void *c, int tid, int nth) {
    (void)tid; (void)nth;
    attn_job_ctx *j = c; xellm_fwd_ctx *f = j->fwd;
    const int H = f->cfg->n_head, KV = xellm_layer_kv_head(f->cfg, f->layer), D = xellm_layer_head_dim(f->cfg, f->layer), grp = H / KV, n = f->n_tok;
    const int total = j->n_tb * j->n_groups;
    int lo, hi;
    while (pool_next(f->engine->pool, total, 1, &lo, &hi)) {
        if (f->session && f->session->abort_flag && *f->session->abort_flag >= 2) break;
        for (int idx = lo; idx < hi; idx++) {
            const int tb = (idx % j->n_tb) * ATTN_BT, hg = idx / j->n_tb;
            const int bt = n - tb < ATTN_BT ? n - tb : ATTN_BT;
            const int kvh = hg / j->gpk, g0 = (hg % j->gpk) * 4;
            const int h0 = kvh * grp + g0, nh = grp - g0 < 4 ? grp - g0 : 4;
            const int p_max = f->pos0 + tb + bt - 1;
            const int nch = (p_max + 1 + XELLM_KV_CHUNK - 1) / XELLM_KV_CHUNK;
            float m_tot[ATTN_BT][4], l_tot[ATTN_BT][4], acc_tot[ATTN_BT][4][XELLM_MAX_HEAD_DIM];
            float m_c[ATTN_BT][4], l_c[ATTN_BT][4], acc_c[ATTN_BT][4][XELLM_MAX_HEAD_DIM];
            int init[ATTN_BT] = { 0 }, has[ATTN_BT];
            for (int ch = 0; ch < nch; ch++) {
                const int kp_lo = ch * XELLM_KV_CHUNK;
                const int kp_hi = kp_lo + XELLM_KV_CHUNK < p_max + 1 ? kp_lo + XELLM_KV_CHUNK : p_max + 1;
                attn_chunk_tile(f, j->attn_idx, 0, j->cap_a, kvh, h0, nh, tb, bt, kp_lo, kp_hi, j->query, j->scale, m_c, l_c, acc_c, has);
                for (int u = 0; u < bt; u++)
                    if (has[u]) attn_merge_4h(nh, D, m_tot[u], l_tot[u], acc_tot[u], m_c[u], l_c[u], acc_c[u], &init[u]);
            }
            for (int u = 0; u < bt; u++)
                attn_write_out_4h(H, D, tb + u, h0, nh, j->gate, j->ld_gate, l_tot[u], acc_tot[u], j->out);
        }
    }
}

/* Mode 3: SWA layers (all n) & short global TG (n == 1, n_chunks == 1), ordered hg-outer for L1/L2 reuse */
static void attn_local_job(void *c, int tid, int nth) {
    (void)tid; (void)nth;
    attn_job_ctx *j = c; xellm_fwd_ctx *f = j->fwd;
    const int H = f->cfg->n_head, KV = xellm_layer_kv_head(f->cfg, f->layer), D = xellm_layer_head_dim(f->cfg, f->layer), grp = H / KV, n = f->n_tok;
    const int total = j->n_groups * n, grain = n > 1 ? 8 : 1;
    int lo, hi;
    while (pool_next(f->engine->pool, total, grain, &lo, &hi)) {
        if (f->session && f->session->abort_flag && *f->session->abort_flag >= 2) break;
        for (int idx = lo; idx < hi; idx++) {
            const int hg = idx / n, t = idx % n;
            const int kvh = hg / j->gpk, g0 = (hg % j->gpk) * 4;
            const int h0 = kvh * grp + g0, nh = grp - g0 < 4 ? grp - g0 : 4;
            const int kv_end = f->kv_limit > 0 ? f->kv_limit : (f->pos0 + t + 1);
            const int start = (j->win && kv_end > j->win) ? kv_end - j->win : 0;
            const int len = kv_end - start, nch = (len + XELLM_KV_CHUNK - 1) / XELLM_KV_CHUNK;
            float m_tot[4], l_tot[4], acc_tot[4][XELLM_MAX_HEAD_DIM];
            int init = 0;
            if (n == 1) {
                float mc[4], lc[4], acc_c[4][XELLM_MAX_HEAD_DIM];
                int has = 0;
                for (int ch = 0; ch < nch; ch++) {
                    const int kp_lo = start + ch * XELLM_KV_CHUNK;
                    const int kp_hi = kp_lo + XELLM_KV_CHUNK < kv_end ? kp_lo + XELLM_KV_CHUNK : kv_end;
                    attn_chunk_tile_tg1(f, j->attn_idx, j->win, j->cap_a, kvh, h0, nh, kp_lo, kp_hi, j->query, j->scale, mc, lc, acc_c, &has);
                    if (has) attn_merge_4h(nh, D, m_tot, l_tot, acc_tot, mc, lc, acc_c, &init);
                }
            } else {
                float m_c[1][4], l_c[1][4], acc_c[1][4][XELLM_MAX_HEAD_DIM];
                int has[1];
                for (int ch = 0; ch < nch; ch++) {
                    const int kp_lo = start + ch * XELLM_KV_CHUNK;
                    const int kp_hi = kp_lo + XELLM_KV_CHUNK < kv_end ? kp_lo + XELLM_KV_CHUNK : kv_end;
                    attn_chunk_tile(f, j->attn_idx, j->win, j->cap_a, kvh, h0, nh, t, 1, kp_lo, kp_hi, j->query, j->scale, m_c, l_c, acc_c, has);
                    if (has[0]) attn_merge_4h(nh, D, m_tot, l_tot, acc_tot, m_c[0], l_c[0], acc_c[0], &init);
                }
            }
            attn_write_out_4h(H, D, t, h0, nh, j->gate, j->ld_gate, l_tot, acc_tot, j->out);
        }
    }
}

static void attn_tg_reduce_job(void *c, int tid, int nth) {
    (void)tid; (void)nth;
    attn_job_ctx *j = c; xellm_fwd_ctx *f = j->fwd;
    const int H = f->cfg->n_head, KV = xellm_layer_kv_head(f->cfg, f->layer), D = xellm_layer_head_dim(f->cfg, f->layer), grp = H / KV;
    const int stride_p = D + 2;
    int lo, hi;
    while (pool_next(f->engine->pool, j->n_groups, 1, &lo, &hi)) {
        for (int hg = lo; hg < hi; hg++) {
            const int kvh = hg / j->gpk, g0 = (hg % j->gpk) * 4;
            const int h0 = kvh * grp + g0, nh = grp - g0 < 4 ? grp - g0 : 4;
            float m_tot[4], l_tot[4], acc_tot[4][XELLM_MAX_HEAD_DIM], m_c[4], l_c[4], acc_c[4][XELLM_MAX_HEAD_DIM];
            int init = 0;
            for (int ch = 0; ch < j->n_chunks; ch++) {
                for (int r = 0; r < nh; r++) {
                    const float *src = f->session->attn_part + ((size_t)ch * H + h0 + r) * stride_p;
                    m_c[r] = src[0]; l_c[r] = src[1];
                    memcpy(acc_c[r], src + 2, sizeof(float) * (size_t)D);
                }
                attn_merge_4h(nh, D, m_tot, l_tot, acc_tot, m_c, l_c, acc_c, &init);
            }
            attn_write_out_4h(H, D, 0, h0, nh, j->gate, j->ld_gate, l_tot, acc_tot, j->out);
        }
    }
}

void ops_attention_ex(xellm_fwd_ctx *f, const float *q, const float *gate, int ld_gate, float *out) {
    const xellm_config *cf = f->cfg;
    const int H = cf->n_head, KV = xellm_layer_kv_head(cf, f->layer), D = xellm_layer_head_dim(cf, f->layer), grp = H / KV;
    const int a = f->kc_override ? 0 : f->session->attn_idx[f->layer], win = cf->window[f->layer];
    const int cap_a = f->kc_override ? f->kv_cap_override : f->session->cap_a[a];
    const int gpk = (grp + 3) / 4, NG = KV * gpk;
    const float scale = cf->attn_scale > 0.0f ? cf->attn_scale : 1.0f / sqrtf((float)D);
    const int kv_end = f->kv_limit > 0 ? f->kv_limit : (f->pos0 + 1);
    const int kv_start = (win && kv_end > win) ? kv_end - win : 0;
    attn_job_ctx j = { f, q, gate, out, a, win, cap_a, gpk, NG, 0, 0, ld_gate, kv_start, XELLM_KV_CHUNK, scale };
    if (f->kv_limit > 0 && kv_end <= 0) {
        memset(out, 0, sizeof(float) * (size_t)f->n_tok * H * D);
        return;
    }
    if (f->n_tok == 1) {
        const int kv_len = kv_end - kv_start;
        int chunk_sz = (NG < pool_size(f->engine->pool) && D >= 256) ? XELLM_KV_MIN_CHUNK : XELLM_KV_CHUNK;
        int nch = (kv_len + chunk_sz - 1) / chunk_sz;
        if (nch > f->session->max_chunks) {
            chunk_sz = XELLM_KV_CHUNK;
            nch = (kv_len + chunk_sz - 1) / chunk_sz;
        }
        j.chunk_sz = chunk_sz;
        if (nch > 1 && pool_size(f->engine->pool) > 1) {
            j.n_chunks = nch;
            pool_run(f->engine->pool, attn_tg_decode_job, &j);
            pool_run(f->engine->pool, attn_tg_reduce_job, &j);
            return;
        }
    }
    if (win == 0 && f->n_tok > 1) {
        j.n_tb = (f->n_tok + ATTN_BT - 1) / ATTN_BT;
        pool_run(f->engine->pool, attn_pp_global_job, &j);
        return;
    }
    pool_run(f->engine->pool, attn_local_job, &j);
}

void ops_attention(xellm_fwd_ctx *f, const float *q, const float *gate, float *out) {
    ops_attention_ex(f, q, gate, f->cfg->n_head, out);
}
