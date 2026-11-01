#include "engine_int.h"
#include <math.h>
#include <string.h>

#define MAXK 8192      /* stack scratch bound for any activation row (checked in engine_new) */
#define TB 32          /* token tile in matmul */

/* ---------- small helpers ---------- */
static inline float sumsq(const float *x, int n) {
    float a[8] = { 0 };
    int i = 0;
    for (; i + 8 <= n; i += 8) for (int j = 0; j < 8; j++) a[j] = fmaf(x[i + j], x[i + j], a[j]);
    float s = ((a[0] + a[4]) + (a[2] + a[6])) + ((a[1] + a[5]) + (a[3] + a[7]));
    for (; i < n; i++) s = fmaf(x[i], x[i], s);
    return s;
}
static inline void rmsnorm(const float *x, const float *w, float *y, int n, float eps) {
    float s = 1.0f / sqrtf(sumsq(x, n) / (float)n + eps);
    for (int i = 0; i < n; i++) y[i] = (x[i] * s) * w[i];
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
    if (f->n <= 1 || pool_size(f->e->pool) == 1) { for (int t = 0; t < f->n; t++) fn(f, t); return; }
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
    if (f->e->fp16) {
        rmsnorm(f->src + (size_t)t * f->ld_src, f->w, f->e->fa + (size_t)t * f->e->maxk, E, f->c->eps);
    } else {
        float buf[MAXK];
        rmsnorm(f->src + (size_t)t * f->ld_src, f->w, buf, E, f->c->eps);
        quantize_q8(buf, f->e->qa + (size_t)t * f->qstride, E);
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
    float buf[MAXK]; const int E = f->c->n_embd;
    rmsnorm(f->src + (size_t)t * f->ld_src, f->w, buf, E, f->c->eps);
    float *x = f->e->x + (size_t)t * E;
    for (int i = 0; i < E; i++) x[i] += buf[i];
}
void ops_postnorm_res(fw_t *f, const float *src, int ld, const float *w) {
    f->src = src; f->ld_src = ld; f->w = w; run_tokens(f, job_postnorm_res);
}

static void job_silu_mul_quant(fw_t *f, int t) {
    const int FF = f->c->n_ff;
    const float *g = f->src + (size_t)t * f->ld_src, *u = f->src2 + (size_t)t * f->ld_src;
    if (f->e->fp16) {
        float *dst = f->e->fa + (size_t)t * f->e->maxk;
        for (int i = 0; i < FF; i++) dst[i] = silu(g[i]) * u[i];
    } else {
        float buf[MAXK];
        for (int i = 0; i < FF; i++) buf[i] = silu(g[i]) * u[i];
        quantize_q8(buf, f->e->qa + (size_t)t * f->qstride, FF);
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
typedef struct { fw_t *f; const float *in; float *out; } cj_t;
static void conv_job(void *c, int tid, int nth) {
    (void)tid; (void)nth;
    cj_t *j = c; fw_t *f = j->f; const int E = f->c->n_embd, K = f->c->conv_k, n = f->n;
    float *st = f->s->conv + (size_t)f->s->conv_idx[f->layer] * (K - 1) * E;
    const float *cw = f->L->conv;
    int lo, hi;
    while (pool_next(f->e->pool, E, 64, &lo, &hi)) {
        for (int ch = lo; ch < hi; ch++) {
            float hist[16]; const float *w = cw + (size_t)ch * K;
            for (int k = 0; k < K - 1; k++) hist[k] = st[(size_t)k * E + ch];
            for (int t = 0; t < n; t++) {
                const float *row = j->in + (size_t)t * 3 * E;
                float cur = row[ch] * row[2 * E + ch], acc = 0.0f;
                for (int k = 0; k < K - 1; k++) acc = fmaf(w[k], hist[k], acc);
                acc = fmaf(w[K - 1], cur, acc);
                j->out[(size_t)t * E + ch] = row[E + ch] * acc;
                for (int k = 0; k < K - 2; k++) hist[k] = hist[k + 1];
                hist[K - 2] = cur;
            }
            for (int k = 0; k < K - 1; k++) st[(size_t)k * E + ch] = hist[k];
        }
    }
}
void ops_conv(fw_t *f, const float *in, float *out) {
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
        for (int j = 0; j < h2; j++) {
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
