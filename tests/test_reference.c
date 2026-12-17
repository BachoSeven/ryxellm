/* Independent, deliberately naive forward pass (double precision, dequantized weights, no int8
 * activations, no batching, full recomputation of attention) compared with the engine.
 * It checks the implementation against the written spec (see docs/NOTES.md); it cannot validate
 * the spec itself -- that needs the real model and a trusted reference. */
#include "engine.h"
#include "synth.h"
#include "check.h"
#include <math.h>
#include <string.h>
#include <sys/stat.h>

typedef struct { float *w; int in, out; } fmat;
static fmat deq(const qmat *q) {
    fmat m = { malloc(sizeof(float) * (size_t)q->in * q->out), q->in, q->out };
    for (int r = 0; r < q->out; r++) dequant_row_q4_0((const block_q4_0 *)q->w + (size_t)r * (q->in / QK), m.w + (size_t)r * q->in, q->in);
    return m;
}
static void mv(const fmat *m, const double *x, double *y) {
    for (int r = 0; r < m->out; r++) { double s = 0; const float *w = m->w + (size_t)r * m->in; for (int i = 0; i < m->in; i++) s += (double)w[i] * x[i]; y[r] = s; }
}
static void rms(const double *x, const float *w, double *y, int n, double eps) {
    double ss = 0; for (int i = 0; i < n; i++) ss += x[i] * x[i];
    double s = 1.0 / sqrt(ss / n + eps);
    for (int i = 0; i < n; i++) y[i] = x[i] * s * w[i];
}

typedef struct { int ignore_window; double rope_base_scale; int rope_interleaved; } variant;

static void reference_logits(const xellm_model *m, const int32_t *tok, int T, variant var, double *logits) {
    const xellm_config *c = &m->cfg;
    const int E = c->n_embd, FF = c->n_ff, H = c->n_head, KV = c->n_kv_head, D = c->head_dim, K = c->conv_k, L = c->n_layer;
    const int HD = H * D, KVD = KV * D;
    fmat *g = calloc((size_t)L * 8, sizeof(fmat));   /* per layer: 0 gate 1 up 2 down 3 inproj/q 4 outproj/k 5 v 6 o 7 attn_gate */
    for (int l = 0; l < L; l++) {
        const xellm_layer *y = &m->layer[l];
        g[l * 8 + 0] = deq(&y->ffn_gate); g[l * 8 + 1] = deq(&y->ffn_up); g[l * 8 + 2] = deq(&y->ffn_down);
        if (c->kind[l] == L_CONV) { g[l * 8 + 3] = deq(&y->in_proj); g[l * 8 + 4] = deq(&y->out_proj); }
        else { g[l * 8 + 3] = deq(&y->q); g[l * 8 + 4] = deq(&y->k); g[l * 8 + 5] = deq(&y->v); g[l * 8 + 6] = deq(&y->o); g[l * 8 + 7] = deq(&y->gate); }
    }
    double *bx = calloc((size_t)L * T * E, sizeof(double)), *kk = calloc((size_t)L * T * KVD, sizeof(double)), *vv = calloc((size_t)L * T * KVD, sizeof(double));
    double *x = malloc(sizeof(double) * E), *h = malloc(sizeof(double) * E), *t1 = malloc(sizeof(double) * 3 * E + 8 * FF);
    double *t2 = malloc(sizeof(double) * (3 * E + FF + 8 * HD)), *t3 = malloc(sizeof(double) * (E + FF + HD));
    float *rowf = malloc(sizeof(float) * E);
    double eps = c->eps;
    for (int t = 0; t < T; t++) {
        dequant_row_q6_K((const block_q6_K *)m->embd + (size_t)tok[t] * (E / 256), rowf, E);
        for (int i = 0; i < E; i++) x[i] = rowf[i];
        for (int l = 0; l < L; l++) {
            const xellm_layer *y = &m->layer[l]; fmat *w = &g[l * 8];
            rms(x, y->attn_norm, h, E, eps);
            double *o = t3;                                       /* operator output, length E */
            if (c->kind[l] == L_CONV) {
                double *p = t1; mv(&w[3], h, p);                  /* [B | C | X] */
                double *cur = bx + ((size_t)l * T + t) * E; double *z = t2;
                for (int ch = 0; ch < E; ch++) cur[ch] = p[ch] * p[2 * E + ch];
                for (int ch = 0; ch < E; ch++) {
                    double acc = 0;
                    for (int k = 0; k < K; k++) { int idx = t - (K - 1) + k; if (idx >= 0) acc += (double)y->conv[(size_t)ch * K + k] * bx[((size_t)l * T + idx) * E + ch]; }
                    z[ch] = p[E + ch] * acc;
                }
                mv(&w[4], z, o);
            } else {
                double *q = t1, *k = t1 + HD, *v = t1 + HD + KVD, *gt = t1 + HD + 2 * KVD, *att = t2;
                mv(&w[3], h, q); mv(&w[4], h, k); mv(&w[5], h, v); mv(&w[7], h, gt);
                int win = var.ignore_window ? 0 : c->window[l];
                for (int hh = 0; hh < H + KV; hh++) {
                    double *vec = hh < H ? q + hh * D : k + (hh - H) * D, tmp[256];
                    rms(vec, hh < H ? y->q_norm : y->k_norm, tmp, D, eps);
                    for (int j = 0; j < D / 2; j++) {
                        double f = win ? 1.0 : (m->rope_freqs[j] > 0 ? m->rope_freqs[j] : 1.0);
                        double base = win ? c->rope_base_swa : c->rope_base;
                        double ang = t * pow(base * var.rope_base_scale, -2.0 * j / D) / f;
                        int ia = var.rope_interleaved ? 2 * j : j, ib = var.rope_interleaved ? 2 * j + 1 : j + D / 2;
                        double x0 = tmp[ia], x1 = tmp[ib];
                        vec[ia] = x0 * cos(ang) - x1 * sin(ang); vec[ib] = x0 * sin(ang) + x1 * cos(ang);
                    }
                }
                memcpy(kk + ((size_t)l * T + t) * KVD, k, sizeof(double) * KVD);
                memcpy(vv + ((size_t)l * T + t) * KVD, v, sizeof(double) * KVD);
                for (int hh = 0; hh < H; hh++) {
                    int kvh = hh / (H / KV), s0 = (win && t + 1 > win) ? t + 1 - win : 0, n = t + 1 - s0;
                    double sc[128], mx = -1e300, sum = 0;
                    for (int i = 0; i < n; i++) {
                        double d = 0; const double *kr = kk + (((size_t)l * T + s0 + i) * KV + kvh) * D;
                        for (int j = 0; j < D; j++) d += q[hh * D + j] * kr[j];
                        sc[i] = d / sqrt((double)D); if (sc[i] > mx) mx = sc[i];
                    }
                    for (int i = 0; i < n; i++) { sc[i] = exp(sc[i] - mx); sum += sc[i]; }
                    double gate = 1.0 / (1.0 + exp(-gt[hh]));
                    for (int j = 0; j < D; j++) {
                        double a = 0; for (int i = 0; i < n; i++) a += sc[i] / sum * vv[(((size_t)l * T + s0 + i) * KV + kvh) * D + j];
                        att[hh * D + j] = a * gate;
                    }
                }
                mv(&w[6], att, o);
            }
            double pn[4096]; rms(o, y->post_attn_norm, pn, E, eps);
            for (int i = 0; i < E; i++) x[i] += pn[i];
            rms(x, y->ffn_norm, h, E, eps);
            double *a = t1, *b = t1 + FF, *mm = t2, *f = t3;
            mv(&w[0], h, a); mv(&w[1], h, b);
            for (int i = 0; i < FF; i++) mm[i] = a[i] / (1.0 + exp(-a[i])) * b[i];
            mv(&w[2], mm, f);
            rms(f, y->post_ffn_norm, pn, E, eps);
            for (int i = 0; i < E; i++) x[i] += pn[i];
        }
    }
    rms(x, m->out_norm, h, E, eps);
    for (int r = 0; r < c->n_vocab; r++) {
        dequant_row_q6_K((const block_q6_K *)m->embd + (size_t)r * (E / 256), rowf, E);
        double s = 0; for (int i = 0; i < E; i++) s += (double)rowf[i] * h[i];
        logits[r] = s;
    }
    for (int i = 0; i < L * 8; i++) free(g[i].w);
    free(g); free(bx); free(kk); free(vv); free(x); free(h); free(t1); free(t2); free(t3); free(rowf);
}

static void compare(const float *a, const double *b, int n, double *rel, double *cosv, int *top) {
    double d = 0, nb = 0, na = 0, ab = 0; int ta = 0, tb = 0;
    for (int i = 0; i < n; i++) {
        d += ((double)a[i] - b[i]) * ((double)a[i] - b[i]); nb += b[i] * b[i]; na += (double)a[i] * a[i]; ab += (double)a[i] * b[i];
        if (a[i] > a[ta]) ta = i;
        if (b[i] > b[tb]) tb = i;
    }
    *rel = sqrt(d / nb); *cosv = ab / sqrt(na * nb); *top = ta == tb;
}

int main(void) {
    mkdir("build", 0777);
    const char *path = "build/test-reference.gguf"; char err[256];
    synth_spec sp = synth_spec_tiny();
    xellm_model M;
    if (synth_write(path, &sp, err, sizeof err) || xellm_model_open(&M, path, err, sizeof err)) { fprintf(stderr, "setup: %s\n", err); return 1; }
    for (int l = 0; l < M.cfg.n_layer; l++) if (M.cfg.kind[l] == L_ATTN && M.cfg.window[l]) M.cfg.window[l] = 8;   /* make masking matter */

    enum { T = 40, V = 512 };
    int32_t tok[T]; for (int i = 0; i < T; i++) tok[i] = (int32_t)((i * 104729u + 7u) % V);
    xellm_engine *e = xellm_engine_new(&M, 2, 16, 0); xellm_session *s = xellm_session_new(e, 64);
    float lg[V]; CHECK(xellm_forward(s, tok, T, lg) == 0);

    double ref[V], rel, cs; int top;
    reference_logits(&M, tok, T, (variant){ 0, 1.0, 0 }, ref);
    compare(lg, ref, V, &rel, &cs, &top);
    printf("engine vs reference:      rel-RMS %.4f  cosine %.5f  argmax-match %d\n", rel, cs, top);
    CHECK_MSG(rel < 0.05 && cs > 0.998, "rel=%g cos=%g", rel, cs);   /* int8 activation quantization noise only */

    xellm_session_reset(s);
    xellm_engine_set_fp16(e, 1);
    float lg_fp[V]; double rel_fp, cs_fp; int top_fp;
    CHECK(xellm_forward(s, tok, T, lg_fp) == 0);
    compare(lg_fp, ref, V, &rel_fp, &cs_fp, &top_fp);
    printf("engine(--fp16) vs ref:    rel-RMS %.6f  cosine %.7f  argmax-match %d\n", rel_fp, cs_fp, top_fp);
    CHECK_MSG(rel_fp < 1e-4 && cs_fp > 0.999999 && top_fp, "fp16 rel=%g cos=%g", rel_fp, cs_fp);
    xellm_engine_set_fp16(e, 0);

    /* negative controls: the comparison must be able to see the mistakes it exists to catch */
    double r2, c2, r3, c3; int t2, t3; double ref2[V], ref3[V];
    reference_logits(&M, tok, T, (variant){ 1, 1.0, 0 }, ref2);       compare(lg, ref2, V, &r2, &c2, &t2);
    reference_logits(&M, tok, T, (variant){ 0, 1.0, 1 }, ref3);       compare(lg, ref3, V, &r3, &c3, &t3);
    printf("control (no SWA window):  rel-RMS %.4f  cosine %.5f\n", r2, c2);
    printf("control (interleaved RoPE pairing): rel-RMS %.4f  cosine %.5f\n", r3, c3);
    CHECK_MSG(r2 > 2.0 * rel, "window mask not detectable (%g vs %g)", r2, rel);
    CHECK_MSG(r3 > 2.0 * rel, "RoPE pairing mistake not detectable (%g vs %g)", r3, rel);

    xellm_session_free(s); xellm_engine_free(e); xellm_model_close(&M); remove(path);
    DONE("test_reference");
}
