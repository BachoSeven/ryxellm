#include "ops_simd.h"
#include "arena.h"
#include <stdlib.h>
#include <string.h>

/* ---------- gated short convolution ----------
 * in_proj output per token is [B | C | X] (3E). Bx = B*X, conv is causal depthwise with kernel K
 * over Bx, output = C * conv(Bx). State: the previous K-1 Bx rows per channel (time-major). */
static void conv_range(xellm_fwd_ctx *f, const float *in, float *out, int lo, int hi) {
    const int E = f->cfg->n_embd, K = f->cfg->conv_k, n = f->n_tok;
    const size_t conv_floats = (size_t)f->session->n_conv * (K - 1) * E;
    const size_t layer_off = (size_t)f->session->conv_idx[f->layer] * (K - 1) * E;
    float *st = f->session->conv + layer_off;
    const float *cwt = f->layer_w->conv_t;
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
                if (f->conv_snaps) {
                    float *st_t = f->conv_snaps + (size_t)t * conv_floats + layer_off;
                    _mm256_storeu_ps(st_t + ch,          h00); _mm256_storeu_ps(st_t + ch + 8,      h01);
                    _mm256_storeu_ps(st_t + ch + 16,     h02); _mm256_storeu_ps(st_t + ch + 24,     h03);
                    _mm256_storeu_ps(st_t + E + ch,      h10); _mm256_storeu_ps(st_t + E + ch + 8,  h11);
                    _mm256_storeu_ps(st_t + E + ch + 16, h12); _mm256_storeu_ps(st_t + E + ch + 24, h13);
                }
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
                if (f->conv_snaps) {
                    float *st_t = f->conv_snaps + (size_t)t * conv_floats + layer_off;
                    for (int k = 0; k < K - 1; k++) _mm256_storeu_ps(st_t + (size_t)k * E + ch, hist[k]);
                }
            }
            for (int k = 0; k < K - 1; k++) _mm256_storeu_ps(st + (size_t)k * E + ch, hist[k]);
        }
    }
#endif
    const float *cw = f->layer_w->conv;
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
            if (f->conv_snaps) {
                float *st_t = f->conv_snaps + (size_t)t * conv_floats + layer_off;
                for (int k = 0; k < K - 1; k++) st_t[(size_t)k * E + ch] = hist[k];
            }
        }
        for (int k = 0; k < K - 1; k++) st[(size_t)k * E + ch] = hist[k];
    }
}

typedef struct { xellm_fwd_ctx *fwd; const float *in; float *out; } conv_job_ctx;
static void conv_job(void *c, int tid, int nth) {
    (void)tid; (void)nth;
    conv_job_ctx *j = c; xellm_fwd_ctx *f = j->fwd; const int E = f->cfg->n_embd;
    int lo, hi;
    while (pool_next(f->engine->pool, E, 64, &lo, &hi))
        conv_range(f, j->in, j->out, lo, hi);
}
void ops_conv(xellm_fwd_ctx *f, const float *in, float *out) {
    if (f->n_tok <= 2 || pool_size(f->engine->pool) == 1) {
        conv_range(f, in, out, 0, f->cfg->n_embd);
        return;
    }
    conv_job_ctx j = { f, in, out };
    pool_run(f->engine->pool, conv_job, &j);
}
