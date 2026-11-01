#include "engine_int.h"
#include <math.h>
#include <string.h>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

#define MAXK 8192      /* stack scratch bound for any activation row (checked in engine_new) */
#define TB 32          /* token tile in matmul */

/* ---------- small helpers ---------- */
#if defined(__AVX2__)
static inline float hsum256_ps(__m256 v) {
    __m128 l = _mm256_castps256_ps128(v), h = _mm256_extractf128_ps(v, 1);
    l = _mm_add_ps(l, h);
    l = _mm_add_ps(l, _mm_movehl_ps(l, l));
    l = _mm_add_ss(l, _mm_shuffle_ps(l, l, 1));
    return _mm_cvtss_f32(l);
}

static inline __m256 exp256_ps(__m256 x) {
    const __m256 vmin = _mm256_set1_ps(-87.33654475f);
    const __m256 vmax = _mm256_set1_ps(88.02969193f);
    __m256 xc = _mm256_min_ps(_mm256_max_ps(x, vmin), vmax);
    __m256 fx = _mm256_round_ps(_mm256_mul_ps(xc, _mm256_set1_ps(1.44269504088896341f)),
                                _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(fx, _mm256_set1_ps(0.693145751953125f), xc);
    r = _mm256_fnmadd_ps(fx, _mm256_set1_ps(1.428606765330187045e-6f), r);
    __m256 p = _mm256_set1_ps(1.9875691500e-4f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.3981999507e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.3334519073e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.1665795894e-2f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.6666665459e-1f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.0000001201e-1f));
    p = _mm256_fmadd_ps(p, _mm256_mul_ps(r, r), _mm256_add_ps(r, _mm256_set1_ps(1.0f)));
    __m256 pow2n = _mm256_castsi256_ps(_mm256_slli_epi32(
        _mm256_add_epi32(_mm256_cvtps_epi32(fx), _mm256_set1_epi32(127)), 23));
    __m256 res = _mm256_mul_ps(p, pow2n);
    res = _mm256_and_ps(res, _mm256_cmp_ps(x, vmin, _CMP_GE_OQ));
    return _mm256_blendv_ps(res, _mm256_set1_ps(INFINITY), _mm256_cmp_ps(x, vmax, _CMP_GT_OQ));
}

static inline __m256 silu256_ps(__m256 v) {
    __m256 neg = _mm256_xor_ps(v, _mm256_set1_ps(-0.0f));
    return _mm256_div_ps(v, _mm256_add_ps(_mm256_set1_ps(1.0f), exp256_ps(neg)));
}

static inline void quantize_4ymm_q8(__m256 v0, __m256 v1, __m256 v2, __m256 v3, block_q8 *yb) {
    const __m256 mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    __m256 m01 = _mm256_max_ps(_mm256_and_ps(v0, mask), _mm256_and_ps(v1, mask));
    __m256 m23 = _mm256_max_ps(_mm256_and_ps(v2, mask), _mm256_and_ps(v3, mask));
    __m256 m = _mm256_max_ps(m01, m23);
    __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
    m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
    m128 = _mm_max_ss(m128, _mm_shuffle_ps(m128, m128, 1));
    float amax = _mm_cvtss_f32(m128);
    float d = amax / 127.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
    yb->d = d;
    __m256 vid = _mm256_set1_ps(id);
    __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(v0, vid));
    __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(v1, vid));
    __m256i i2 = _mm256_cvtps_epi32(_mm256_mul_ps(v2, vid));
    __m256i i3 = _mm256_cvtps_epi32(_mm256_mul_ps(v3, vid));
    __m256i s0 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8);
    __m256i s1 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i2, i3), 0xD8);
    __m256i q = _mm256_permute4x64_epi64(_mm256_packs_epi16(s0, s1), 0xD8);
    _mm256_storeu_si256((__m256i *)yb->qs, q);
    __m256i sum16 = _mm256_add_epi16(s0, s1);
    __m256i sum32 = _mm256_madd_epi16(sum16, _mm256_set1_epi16(1));
    __m128i t = _mm_add_epi32(_mm256_castsi256_si128(sum32), _mm256_extracti128_si256(sum32, 1));
    t = _mm_add_epi32(t, _mm_shuffle_epi32(t, 0x4E));
    t = _mm_add_epi32(t, _mm_shuffle_epi32(t, 0xB1));
    yb->sigma = (int16_t)_mm_cvtsi128_si32(t);
}
#endif

static inline float sumsq(const float *x, int n) {
#if defined(__AVX2__)
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 32 <= n; i += 32) {
        __m256 v0 = _mm256_loadu_ps(x + i),      v1 = _mm256_loadu_ps(x + i + 8);
        __m256 v2 = _mm256_loadu_ps(x + i + 16), v3 = _mm256_loadu_ps(x + i + 24);
        a0 = _mm256_fmadd_ps(v0, v0, a0); a1 = _mm256_fmadd_ps(v1, v1, a1);
        a2 = _mm256_fmadd_ps(v2, v2, a2); a3 = _mm256_fmadd_ps(v3, v3, a3);
    }
    a0 = _mm256_add_ps(_mm256_add_ps(a0, a2), _mm256_add_ps(a1, a3));
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_loadu_ps(x + i);
        a0 = _mm256_fmadd_ps(v, v, a0);
    }
    float s = hsum256_ps(a0);
    for (; i < n; i++) s = fmaf(x[i], x[i], s);
    return s;
#else
    float a[8] = { 0 };
    int i = 0;
    for (; i + 8 <= n; i += 8) for (int j = 0; j < 8; j++) a[j] = fmaf(x[i + j], x[i + j], a[j]);
    float s = ((a[0] + a[4]) + (a[2] + a[6])) + ((a[1] + a[5]) + (a[3] + a[7]));
    for (; i < n; i++) s = fmaf(x[i], x[i], s);
    return s;
#endif
}

static inline void rmsnorm(const float *x, const float *w, float *y, int n, float eps) {
    float s = 1.0f / sqrtf(sumsq(x, n) / (float)n + eps);
    int i = 0;
#if defined(__AVX2__)
    __m256 vs = _mm256_set1_ps(s);
    for (; i + 8 <= n; i += 8) {
        __m256 vx = _mm256_loadu_ps(x + i), vw = _mm256_loadu_ps(w + i);
        _mm256_storeu_ps(y + i, _mm256_mul_ps(_mm256_mul_ps(vx, vs), vw));
    }
#endif
    for (; i < n; i++) y[i] = (x[i] * s) * w[i];
}
static inline float silu(float v) { return v / (1.0f + expf(-v)); }

typedef struct { fw_t *f; void (*fn)(fw_t *, int); } tj_t;
static void tj_tramp(void *c, int tid, int nt) {
    (void)tid; (void)nt;
    tj_t *j = c; int lo, hi;
    while (pool_next(j->f->e->pool, j->f->n, 2, &lo, &hi))
        for (int t = lo; t < hi; t++) j->fn(j->f, t);
}
static void run_tokens(fw_t *f, void (*fn)(fw_t *, int)) {
    if (f->n < 4 || pool_size(f->e->pool) == 1) { for (int t = 0; t < f->n; t++) fn(f, t); return; }
    tj_t j = { f, fn };
    pool_run(f->e->pool, tj_tramp, &j);
}

/* ---------- token jobs ---------- */
void ops_embed(fw_t *f, const int32_t *tok) {
    const int E = f->c->n_embd, nbk = E / 256;
    for (int t = 0; t < f->n; t++)
        dequant_row_q6_K(f->m->embd + (size_t)tok[t] * nbk, f->e->x + (size_t)t * E, E);
}

static void job_norm_quant(fw_t *f, int t) {
    const int E = f->c->n_embd;
    const float *src = f->src + (size_t)t * f->ld_src, *w = f->w;
    if (f->e->fp16) {
        rmsnorm(src, w, f->e->fa + (size_t)t * f->e->maxk, E, f->c->eps);
    } else {
        block_q8 *yb = f->e->qa + (size_t)t * f->qstride;
#if defined(__AVX2__)
        float s = 1.0f / sqrtf(sumsq(src, E) / (float)E + f->c->eps);
        __m256 vs = _mm256_set1_ps(s);
        for (int b = 0; b < E / QK; b++) {
            const float *px = src + b * QK, *pw = w + b * QK;
            __m256 v0 = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(px),      vs), _mm256_loadu_ps(pw));
            __m256 v1 = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(px + 8),  vs), _mm256_loadu_ps(pw + 8));
            __m256 v2 = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(px + 16), vs), _mm256_loadu_ps(pw + 16));
            __m256 v3 = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(px + 24), vs), _mm256_loadu_ps(pw + 24));
            quantize_4ymm_q8(v0, v1, v2, v3, &yb[b]);
        }
#else
        float buf[MAXK];
        rmsnorm(src, w, buf, E, f->c->eps);
        quantize_q8(buf, yb, E);
#endif
    }
}
void ops_norm_quant(fw_t *f, const float *src, int ld, const float *w) {
    f->src = src; f->ld_src = ld; f->w = w; f->qstride = f->c->n_embd / QK;
    run_tokens(f, job_norm_quant);
}

static void job_quant(fw_t *f, int t) {
    if (f->e->fp16) {
        memcpy(f->e->fa + (size_t)t * f->e->maxk, f->src + (size_t)t * f->ld_src, sizeof(float) * (size_t)f->k);
    } else {
        quantize_q8(f->src + (size_t)t * f->ld_src, f->e->qa + (size_t)t * f->qstride, f->k);
    }
}
void ops_quant(fw_t *f, const float *src, int ld, int k) {
    f->src = src; f->ld_src = ld; f->k = k; f->qstride = k / QK;
    run_tokens(f, job_quant);
}

static void job_postnorm_res(fw_t *f, int t) {
    const int E = f->c->n_embd;
    const float *src = f->src + (size_t)t * f->ld_src, *w = f->w;
    float *x = f->e->x + (size_t)t * E;
    float s = 1.0f / sqrtf(sumsq(src, E) / (float)E + f->c->eps);
    int i = 0;
#if defined(__AVX2__)
    __m256 vs = _mm256_set1_ps(s);
    for (; i + 8 <= E; i += 8) {
        __m256 vn = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(src + i), vs), _mm256_loadu_ps(w + i));
        _mm256_storeu_ps(x + i, _mm256_add_ps(_mm256_loadu_ps(x + i), vn));
    }
#endif
    for (; i < E; i++) x[i] += (src[i] * s) * w[i];
}
void ops_postnorm_res(fw_t *f, const float *src, int ld, const float *w) {
    f->src = src; f->ld_src = ld; f->w = w; run_tokens(f, job_postnorm_res);
}

static void job_silu_mul_quant(fw_t *f, int t) {
    const int FF = f->c->n_ff;
    const float *g = f->src + (size_t)t * f->ld_src, *u = f->src2 + (size_t)t * f->ld_src;
    if (f->e->fp16) {
        float *dst = f->e->fa + (size_t)t * f->e->maxk;
        int i = 0;
#if defined(__AVX2__)
        for (; i + 8 <= FF; i += 8)
            _mm256_storeu_ps(dst + i, _mm256_mul_ps(silu256_ps(_mm256_loadu_ps(g + i)), _mm256_loadu_ps(u + i)));
#endif
        for (; i < FF; i++) dst[i] = silu(g[i]) * u[i];
    } else {
        block_q8 *yb = f->e->qa + (size_t)t * f->qstride;
#if defined(__AVX2__)
        for (int b = 0; b < FF / QK; b++) {
            const float *pg = g + b * QK, *pu = u + b * QK;
            __m256 v0 = _mm256_mul_ps(silu256_ps(_mm256_loadu_ps(pg)),      _mm256_loadu_ps(pu));
            __m256 v1 = _mm256_mul_ps(silu256_ps(_mm256_loadu_ps(pg + 8)),  _mm256_loadu_ps(pu + 8));
            __m256 v2 = _mm256_mul_ps(silu256_ps(_mm256_loadu_ps(pg + 16)), _mm256_loadu_ps(pu + 16));
            __m256 v3 = _mm256_mul_ps(silu256_ps(_mm256_loadu_ps(pg + 24)), _mm256_loadu_ps(pu + 24));
            quantize_4ymm_q8(v0, v1, v2, v3, &yb[b]);
        }
#else
        float buf[MAXK];
        for (int i = 0; i < FF; i++) buf[i] = silu(g[i]) * u[i];
        quantize_q8(buf, yb, FF);
#endif
    }
}
void ops_silu_mul_quant(fw_t *f, const float *g, const float *u, int ld) {
    f->src = g; f->src2 = u; f->ld_src = ld; f->qstride = f->c->n_ff / QK;
    run_tokens(f, job_silu_mul_quant);
}

/* ---------- matmul: Y[t][row] = dot(W[row], qa[t]) for several weight matrices sharing qa ---------- */
typedef struct { fw_t *f; const mm_task *t; int nt, total; } mmj_t;

static void mm_job(void *c, int tid, int nth) {
    (void)tid; (void)nth;
    mmj_t *j = c; fw_t *f = j->f; lfm_engine *e = f->e;
    const int is_tg = (f->n == 1);
    const int max_g = 64, min_g = 16;
    int lo, hi;
    while (pool_next_guided(e->pool, j->total, max_g, min_g, &lo, &hi)) {
        if (e->fp16) {
            for (int tb = 0; tb < f->n; tb += TB) {
                int nbt = f->n - tb < TB ? f->n - tb : TB;
                int base = 0, ti = 0;
                for (int r = lo; r < hi;) {
                    while (r >= base + j->t[ti].m->out) { base += j->t[ti].m->out; ti++; }
                    const mm_task *tk = &j->t[ti]; int row = r - base, nb = tk->m->in / QK;
                    int avail = tk->m->out - row; if (hi - r < avail) avail = hi - r;
                    const block_q4_0 *w = tk->m->w + (size_t)row * nb;
                    if (avail >= 4) {
                        for (int t = 0; t < nbt; t++) {
                            float o[4];
                            dot4_q4_0_f32(nb, w, nb, e->fa + (size_t)(tb + t) * e->maxk, o);
                            float *y = tk->y + (size_t)(tb + t) * tk->ld + row;
                            y[0] = o[0]; y[1] = o[1]; y[2] = o[2]; y[3] = o[3];
                        }
                        r += 4;
                    } else {
                        for (int t = 0; t < nbt; t++)
                            tk->y[(size_t)(tb + t) * tk->ld + row] = dot_q4_0_f32(nb, w, e->fa + (size_t)(tb + t) * e->maxk);
                        r += 1;
                    }
                }
            }
        } else if (is_tg) {
            int base = 0, ti = 0;
            for (int r = lo; r < hi;) {
                while (r >= base + j->t[ti].m->out) { base += j->t[ti].m->out; ti++; }
                const mm_task *tk = &j->t[ti]; int row = r - base, nb = tk->m->in / QK;
                int avail = tk->m->out - row; if (hi - r < avail) avail = hi - r;
                const int g = row >> 3;
                const uint8_t *wqs = tk->m->qs + (size_t)g * nb * 128;
                const uint16_t *wd = tk->m->d + (size_t)g * nb * 8;
                if ((row & 7) == 0 && avail >= 16) {
                    e->dot16(nb, wqs, wd, wqs + (size_t)nb * 128, wd + (size_t)nb * 8, e->qa, tk->y + row);
                    r += 16;
                } else if ((row & 7) == 0 && avail >= 8) {
                    e->dot8(nb, wqs, wd, e->qa, tk->y + row);
                    r += 8;
                } else {
                    int take = avail < 8 - (row & 7) ? avail : 8 - (row & 7);
                    float o[8];
                    e->dot8(nb, wqs, wd, e->qa, o);
                    memcpy(tk->y + row, o + (row & 7), (size_t)take * sizeof(float));
                    r += take;
                }
            }
        } else {
            for (int tb = 0; tb < f->n; tb += 32) {
                int nbt = f->n - tb < 32 ? f->n - tb : 32;
                const block_q8 *aq = e->qa + (size_t)tb * f->qstride;
                int base = 0, ti = 0;
                for (int r = lo; r < hi;) {
                    while (r >= base + j->t[ti].m->out) { base += j->t[ti].m->out; ti++; }
                    const mm_task *tk = &j->t[ti]; int row = r - base, nb = tk->m->in / QK;
                    int avail = tk->m->out - row; if (hi - r < avail) avail = hi - r;
                    const int g = row >> 3;
                    const uint8_t *wqs = tk->m->qs + (size_t)g * nb * 128;
                    const uint16_t *wd = tk->m->d + (size_t)g * nb * 8;
                    float *yt = tk->y + (size_t)tb * tk->ld + row;
                    if ((row & 7) == 0 && avail >= 16) {
                        e->gemm16(nb, wqs, wd, wqs + (size_t)nb * 128, wd + (size_t)nb * 8, aq, f->qstride, nbt, yt, tk->ld);
                        r += 16;
                    } else if ((row & 7) == 0 && avail >= 8) {
                        e->gemm8(nb, wqs, wd, aq, f->qstride, nbt, yt, tk->ld, 0, 8);
                        r += 8;
                    } else {
                        int take = avail < 8 - (row & 7) ? avail : 8 - (row & 7);
                        e->gemm8(nb, wqs, wd, aq, f->qstride, nbt, yt, tk->ld, row & 7, take);
                        r += take;
                    }
                }
            }
        }
    }
}
void ops_mm(fw_t *f, const mm_task *t, int nt) {
    mmj_t j = { f, t, nt, 0 };
    for (int i = 0; i < nt; i++) j.total += t[i].m->out;
    pool_run(f->e->pool, mm_job, &j);
}

/* ---------- output head (tied Q6_K embedding) ---------- */
typedef struct { fw_t *f; float *logits; } hj_t;
static void head_job(void *c, int tid, int nth) {
    (void)nth;
    hj_t *j = c; lfm_engine *e = j->f->e; const int V = j->f->c->n_vocab, E = j->f->c->n_embd, nbk = E / 256;
    float *row_tmp = e->tmp + (size_t)tid * E;
    int lo, hi;
    while (pool_next_guided(e->pool, V, 256, 16, &lo, &hi)) {
        if (e->fp16) {
            for (int r = lo; r < hi; r++) {
                dequant_row_q6_K(j->f->m->embd + (size_t)r * nbk, row_tmp, E);
                j->logits[r] = dot_f32(row_tmp, e->hlast, E);
            }
        } else {
            for (int r = lo; r < hi; r++)
                j->logits[r] = dot_q6_K_q8K(nbk, j->f->m->embd + (size_t)r * nbk, e->hq);
        }
    }
}
void ops_head(fw_t *f, float *logits) {
    const int E = f->c->n_embd;
    rmsnorm(f->e->x + (size_t)(f->n - 1) * E, f->m->out_norm, f->e->hlast, E, f->c->eps);
    if (!f->e->fp16) quantize_q8K(f->e->hlast, f->e->hq, E);
    hj_t j = { f, logits };
    pool_run(f->e->pool, head_job, &j);
}

/* ---------- gated short convolution ----------
 * in_proj output per token is [B | C | X] (3E). Bx = B*X, conv is causal depthwise with kernel K
 * over Bx, output = C * conv(Bx). State: the previous K-1 Bx rows per channel (time-major). */
static void conv_range(fw_t *f, const float *in, float *out, int lo, int hi) {
    const int E = f->c->n_embd, K = f->c->conv_k, n = f->n;
    float *st = f->s->conv + (size_t)f->s->conv_idx[f->layer] * (K - 1) * E;
    const float *cwt = f->L->conv_t;
    int ch = lo;
#if defined(__AVX2__)
    if (cwt && K == 3) {
        for (; ch + 32 <= hi; ch += 32) {
            __m256 w00 = _mm256_loadu_ps(cwt + ch),      w01 = _mm256_loadu_ps(cwt + ch + 8);
            __m256 w02 = _mm256_loadu_ps(cwt + ch + 16), w03 = _mm256_loadu_ps(cwt + ch + 24);
            __m256 w10 = _mm256_loadu_ps(cwt + E + ch),      w11 = _mm256_loadu_ps(cwt + E + ch + 8);
            __m256 w12 = _mm256_loadu_ps(cwt + E + ch + 16), w13 = _mm256_loadu_ps(cwt + E + ch + 24);
            __m256 w20 = _mm256_loadu_ps(cwt + 2 * E + ch),      w21 = _mm256_loadu_ps(cwt + 2 * E + ch + 8);
            __m256 w22 = _mm256_loadu_ps(cwt + 2 * E + ch + 16), w23 = _mm256_loadu_ps(cwt + 2 * E + ch + 24);
            __m256 h00 = _mm256_loadu_ps(st + ch),      h01 = _mm256_loadu_ps(st + ch + 8);
            __m256 h02 = _mm256_loadu_ps(st + ch + 16), h03 = _mm256_loadu_ps(st + ch + 24);
            __m256 h10 = _mm256_loadu_ps(st + E + ch),      h11 = _mm256_loadu_ps(st + E + ch + 8);
            __m256 h12 = _mm256_loadu_ps(st + E + ch + 16), h13 = _mm256_loadu_ps(st + E + ch + 24);
            for (int t = 0; t < n; t++) {
                const float *row = in + (size_t)t * 3 * E + ch;
                float *orow = out + (size_t)t * E + ch;
                __m256 c0 = _mm256_mul_ps(_mm256_loadu_ps(row),      _mm256_loadu_ps(row + 2 * E));
                __m256 c1 = _mm256_mul_ps(_mm256_loadu_ps(row + 8),  _mm256_loadu_ps(row + 2 * E + 8));
                __m256 c2 = _mm256_mul_ps(_mm256_loadu_ps(row + 16), _mm256_loadu_ps(row + 2 * E + 16));
                __m256 c3 = _mm256_mul_ps(_mm256_loadu_ps(row + 24), _mm256_loadu_ps(row + 2 * E + 24));
                __m256 a0 = _mm256_fmadd_ps(w20, c0, _mm256_fmadd_ps(w10, h10, _mm256_mul_ps(w00, h00)));
                __m256 a1 = _mm256_fmadd_ps(w21, c1, _mm256_fmadd_ps(w11, h11, _mm256_mul_ps(w01, h01)));
                __m256 a2 = _mm256_fmadd_ps(w22, c2, _mm256_fmadd_ps(w12, h12, _mm256_mul_ps(w02, h02)));
                __m256 a3 = _mm256_fmadd_ps(w23, c3, _mm256_fmadd_ps(w13, h13, _mm256_mul_ps(w03, h03)));
                _mm256_storeu_ps(orow,      _mm256_mul_ps(_mm256_loadu_ps(row + E),      a0));
                _mm256_storeu_ps(orow + 8,  _mm256_mul_ps(_mm256_loadu_ps(row + E + 8),  a1));
                _mm256_storeu_ps(orow + 16, _mm256_mul_ps(_mm256_loadu_ps(row + E + 16), a2));
                _mm256_storeu_ps(orow + 24, _mm256_mul_ps(_mm256_loadu_ps(row + E + 24), a3));
                h00 = h10; h01 = h11; h02 = h12; h03 = h13;
                h10 = c0;  h11 = c1;  h12 = c2;  h13 = c3;
            }
            _mm256_storeu_ps(st + ch,      h00); _mm256_storeu_ps(st + ch + 8,      h01);
            _mm256_storeu_ps(st + ch + 16, h02); _mm256_storeu_ps(st + ch + 24,     h03);
            _mm256_storeu_ps(st + E + ch,      h10); _mm256_storeu_ps(st + E + ch + 8,  h11);
            _mm256_storeu_ps(st + E + ch + 16, h12); _mm256_storeu_ps(st + E + ch + 24, h13);
        }
    }
    if (cwt) {
        for (; ch + 8 <= hi; ch += 8) {
            __m256 hist[16], wv[16];
            for (int k = 0; k < K; k++) wv[k] = _mm256_loadu_ps(cwt + (size_t)k * E + ch);
            for (int k = 0; k < K - 1; k++) hist[k] = _mm256_loadu_ps(st + (size_t)k * E + ch);
            for (int t = 0; t < n; t++) {
                const float *row = in + (size_t)t * 3 * E + ch;
                __m256 cur = _mm256_mul_ps(_mm256_loadu_ps(row), _mm256_loadu_ps(row + 2 * E));
                __m256 acc = _mm256_setzero_ps();
                for (int k = 0; k < K - 1; k++) acc = _mm256_fmadd_ps(wv[k], hist[k], acc);
                acc = _mm256_fmadd_ps(wv[K - 1], cur, acc);
                _mm256_storeu_ps(out + (size_t)t * E + ch, _mm256_mul_ps(_mm256_loadu_ps(row + E), acc));
                for (int k = 0; k < K - 2; k++) hist[k] = hist[k + 1];
                hist[K - 2] = cur;
            }
            for (int k = 0; k < K - 1; k++) _mm256_storeu_ps(st + (size_t)k * E + ch, hist[k]);
        }
    }
#endif
    const float *cw = f->L->conv;
    for (; ch < hi; ch++) {
        float hist[16]; const float *w = cw + (size_t)ch * K;
        for (int k = 0; k < K - 1; k++) hist[k] = st[(size_t)k * E + ch];
        for (int t = 0; t < n; t++) {
            const float *row = in + (size_t)t * 3 * E;
            float cur = row[ch] * row[2 * E + ch], acc = 0.0f;
            for (int k = 0; k < K - 1; k++) acc = fmaf(w[k], hist[k], acc);
            acc = fmaf(w[K - 1], cur, acc);
            out[(size_t)t * E + ch] = row[E + ch] * acc;
            for (int k = 0; k < K - 2; k++) hist[k] = hist[k + 1];
            hist[K - 2] = cur;
        }
        for (int k = 0; k < K - 1; k++) st[(size_t)k * E + ch] = hist[k];
    }
}

typedef struct { fw_t *f; const float *in; float *out; } cj_t;
static void conv_job(void *c, int tid, int nth) {
    (void)tid; (void)nth;
    cj_t *j = c; fw_t *f = j->f; const int E = f->c->n_embd;
    int lo, hi;
    while (pool_next(f->e->pool, E, 64, &lo, &hi))
        conv_range(f, j->in, j->out, lo, hi);
}
void ops_conv(fw_t *f, const float *in, float *out) {
    if (f->n <= 2 || pool_size(f->e->pool) == 1) {
        conv_range(f, in, out, 0, f->c->n_embd);
        return;
    }
    cj_t j = { f, in, out };
    pool_run(f->e->pool, conv_job, &j);
}

/* ---------- attention ---------- */
static void job_qk(fw_t *f, int t) {
    const lfm_config *c = f->c; const lfm_layer *L = f->L;
    const int H = c->n_head, KV = c->n_kv_head, D = c->head_dim, h2 = D / 2, p = f->pos0 + t;
    float *q = (float *)f->src + (size_t)t * H * D, *k = f->dst + (size_t)t * KV * D;
    const float *v = f->src2 + (size_t)t * KV * D;
    const double *ifreq = c->window[f->layer] ? f->e->inv_freq_swa : f->e->inv_freq;
    float cs[256], sn[256];
    for (int j = 0; j < h2; j++) { double a = (double)p * ifreq[j]; cs[j] = (float)cos(a); sn[j] = (float)sin(a); }
    for (int hh = 0; hh < H + KV; hh++) {
        float *x = hh < H ? q + (size_t)hh * D : k + (size_t)(hh - H) * D;
        rmsnorm(x, hh < H ? L->q_norm : L->k_norm, x, D, c->eps);
        int j = 0;
#if defined(__AVX2__)
        for (; j + 8 <= h2; j += 8) {
            __m256 x0 = _mm256_loadu_ps(x + j), x1 = _mm256_loadu_ps(x + j + h2);
            __m256 c0 = _mm256_loadu_ps(cs + j), s0 = _mm256_loadu_ps(sn + j);
            _mm256_storeu_ps(x + j,      _mm256_sub_ps(_mm256_mul_ps(x0, c0), _mm256_mul_ps(x1, s0)));
            _mm256_storeu_ps(x + j + h2, _mm256_add_ps(_mm256_mul_ps(x0, s0), _mm256_mul_ps(x1, c0)));
        }
#endif
        for (; j < h2; j++) {
            float x0 = x[j], x1 = x[j + h2];
            x[j] = x0 * cs[j] - x1 * sn[j];
            x[j + h2] = x0 * sn[j] + x1 * cs[j];
        }
    }
    const int a = f->s->attn_idx[f->layer];
    memcpy(f->s->kc[a] + (size_t)p * KV * D, k, sizeof(float) * (size_t)KV * D);
    memcpy(f->s->vc[a] + (size_t)p * KV * D, v, sizeof(float) * (size_t)KV * D);
}
void ops_qk_prep(fw_t *f, float *q, float *k, const float *v) {
    f->src = q; f->dst = k; f->src2 = v;
    run_tokens(f, job_qk);
}

typedef struct { fw_t *f; const float *q, *gate; float *out; } aj_t;
static void attn_job(void *c, int tid, int nth) {
    (void)nth;
    aj_t *j = c; fw_t *f = j->f; const lfm_config *cf = f->c;
    const int H = cf->n_head, KV = cf->n_kv_head, D = cf->head_dim, grp = H / KV, n = f->n;
    const int a = f->s->attn_idx[f->layer], win = cf->window[f->layer];
    const float scale = 1.0f / sqrtf((float)D);
    float *sc_base = f->s->scores + 4 * (size_t)tid * f->s->cap;
    const float *kc = f->s->kc[a], *vc = f->s->vc[a];
    const int grain = (n > 1 && grp >= 4) ? 4 : (grp >= 2 && !(grp & 1) ? 2 : 1);
    int lo, hi;
    while (pool_next(f->e->pool, n * H, grain, &lo, &hi)) {
        for (int idx = lo; idx < hi;) {
            const int t = idx / H, h0 = idx % H, kvh = h0 / grp, p = f->pos0 + t;
            const int start = (win && p + 1 > win) ? p + 1 - win : 0, len = p + 1 - start;
            int nh = hi - idx;
            if (nh > 4) nh = 4;
            if ((h0 % grp) + nh > grp) nh = grp - (h0 % grp);

            float mx[4] = { -INFINITY, -INFINITY, -INFINITY, -INFINITY };
            const float *q[4];
            float *sc[4];
            for (int r = 0; r < nh; r++) {
                q[r] = j->q + ((size_t)t * H + h0 + r) * D;
                sc[r] = sc_base + (size_t)r * f->s->cap;
            }
            for (int i = 0; i < len; i++) {
                const float *k = kc + ((size_t)(start + i) * KV + kvh) * D;
                for (int r = 0; r < nh; r++) {
                    float s = dot_f32(q[r], k, D) * scale;
                    sc[r][i] = s; if (s > mx[r]) mx[r] = s;
                }
            }
            float inv_sum[4];
            for (int r = 0; r < nh; r++) {
                float sum = 0.0f;
                for (int i = 0; i < len; i++) { sc[r][i] = expf(sc[r][i] - mx[r]); sum += sc[r][i]; }
                inv_sum[r] = 1.0f / sum;
            }
            float acc[4][256] = { { 0 } };
            for (int i = 0; i < len; i++) {
                const float *v = vc + ((size_t)(start + i) * KV + kvh) * D;
                for (int r = 0; r < nh; r++) {
                    const float w = sc[r][i] * inv_sum[r];
                    for (int d = 0; d < D; d++) acc[r][d] = fmaf(w, v[d], acc[r][d]);
                }
            }
            for (int r = 0; r < nh; r++) {
                const float g = 1.0f / (1.0f + expf(-j->gate[(size_t)t * H + h0 + r]));
                float *o = j->out + ((size_t)t * H + h0 + r) * D;
                for (int d = 0; d < D; d++) o[d] = acc[r][d] * g;
            }
            idx += nh;
        }
    }
}
void ops_attention(fw_t *f, const float *q, const float *gate, float *out) {
    aj_t j = { f, q, gate, out };
    pool_run(f->e->pool, attn_job, &j);
}
