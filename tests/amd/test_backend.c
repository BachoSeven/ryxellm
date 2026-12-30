/* AMD backend through the public API, on a real model: tests/amd/test_backend MODEL.gguf [TOKENS.txt]
 * Loads the model once. All comparisons are of exact bits: taking tokens back, checkpoints and drafts must not change
 * a single logit compared with reading the same text from the start. */
#include "engine.h"
#include "../check.h"
#include <math.h>
#include <signal.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec; }
static int V;
static int argmax(const float *l) { int b = 0; for (int i = 1; i < V; i++) if (l[i] > l[b]) b = i; return b; }
static int same(const float *a, const float *b) { return !memcmp(a, b, (size_t)V * sizeof *a); }
/* logits after tok[0..n) read from an empty session */
static void fresh(xellm_session *s, const int32_t *tok, int n, float *lg) { xellm_session_reset(s); CHECK(xellm_forward(s, tok, n, lg) == 0); CHECK(xellm_session_pos(s) == n); }
#define STEP(name) (printf("  %-58s %6.2f s\n", name, now() - t0), fflush(stdout), t0 = now())

/* greedy text of n tokens after lg; k = drafts per step; other = wrong drafts now and then, to force taking tokens back */
static int generate(xellm_session *s, float *lg, int32_t *out, int n, int k, int wrong) {
    float *many = malloc((size_t)(k + 1) * (size_t)V * sizeof *many); int cnt = 0, steps = 0;
    int32_t next = argmax(lg);
    while (cnt < n) {
        int32_t batch[16] = { next }; const int pos = xellm_session_pos(s);
        int d = k ? xellm_mtp_draft(s, next, k, 0.0f, batch + 1) : 0, ok = 0;
        if (wrong && d && steps % 3 == 0) batch[1 + steps % d] = (batch[1 + steps % d] + 17) % 1000;
        CHECK(xellm_forward_spec(s, batch, d + 1, many, NULL) == 0);
        out[cnt++] = next;
        while (ok < d && argmax(many + (size_t)ok * V) == batch[ok + 1]) { if (cnt < n) out[cnt++] = batch[ok + 1]; ok++; }
        xellm_session_rollback(s, pos + 1 + ok, NULL); xellm_mtp_on_accept(s, batch, ok + 1);
        next = argmax(many + (size_t)ok * V); steps++;
    }
    free(many); return steps;
}

int main(int argc, char **argv) {
    if (argc < 2) { printf("usage: %s MODEL.gguf [TOKENS.txt]\n", argv[0]); return 2; }
    static xellm_model m; char err[512]; double t0 = now(); setvbuf(stdout, NULL, _IOLBF, 0);
    if (xellm_model_open(&m, argv[1], err, sizeof err)) { printf("%s\n", err); return 1; }
    CHECK(m.amd_only); V = m.cfg.n_vocab;
    int32_t tok[4096]; int n = 0; FILE *f = argc > 2 ? fopen(argv[2], "r") : NULL;
    if (f) { while (n < 700 && fscanf(f, "%d", &tok[n]) == 1) n++; fclose(f); }
    while (n < 700) { tok[n] = (n * 7919 + 13) % 50000; n++; }
    xellm_engine_cfg cfg = xellm_engine_cfg_default(); xellm_engine *e = xellm_engine_create(&m, &cfg); xellm_session *s = e ? xellm_session_new(e, 2048) : NULL;
    CHECK(s != NULL); if (!s) return 1;
    xellm_session_set_mtp(s, 1); CHECK(xellm_session_has_mtp(s));
    float *a = malloc((size_t)V * 4), *b = malloc((size_t)V * 4), *c = malloc((size_t)V * 4 * 24); STEP("model loaded");

    fresh(s, tok, 300, a);
    xellm_session_reset(s); for (int i = 0; i < 300;) { const int k = i < 200 ? 97 : 1 + i % 9, l = i + k > 300 ? 300 - i : k; CHECK(xellm_forward(s, tok + i, l, b) == 0); i += l; }
    CHECK(same(a, b)); STEP("read whole and in pieces");
    CHECK(xellm_forward_spec(s, tok + 300, 20, c, NULL) == 0); fresh(s, tok, 305, a); CHECK(same(a, c + (size_t)4 * V)); fresh(s, tok, 320, a); CHECK(same(a, c + (size_t)19 * V)); STEP("logits of 20 tokens at once");

    /* taking back: within the last 8, further back without a mark, and across the end of a prompt */
    for (int back = 1; back <= 12; back += back < 8 ? 7 : 4) {
        fresh(s, tok, 310, NULL); CHECK(xellm_forward_spec(s, tok + 500, 8, c, NULL) == 0); CHECK(xellm_forward_spec(s, tok + 600, 6, c, NULL) == 0);
        xellm_session_rollback(s, 324 - back, NULL); CHECK(xellm_session_pos(s) == 324 - back); CHECK(xellm_forward(s, tok + 40, 3, a) == 0);
        int32_t t[340]; memcpy(t, tok, 310 * 4); memcpy(t + 310, tok + 500, 32); memcpy(t + 318, tok + 600, 24); memcpy(t + 324 - back, tok + 40, 12); fresh(s, t, 327 - back, b); CHECK(same(a, b));
    }
    STEP("rollback by 1, 8 and 12 tokens");

    /* checkpoints: more of them than the backend keeps, with other text after each, restored newest to oldest */
    xellm_ckpt *k[7]; int at[7]; xellm_session_reset(s);
    for (int i = 0; i < 7; i++) { CHECK(xellm_forward(s, tok + xellm_session_pos(s), 30 + 7 * i, NULL) == 0); for (int j = 0; j < i % 4; j++) CHECK(xellm_forward(s, tok + xellm_session_pos(s), 1, NULL) == 0); at[i] = xellm_session_pos(s); k[i] = xellm_ckpt_save(s); }
    for (int i = 6; i >= 0; i--) {
        CHECK(xellm_ckpt_restore(s, k[i]) == 0); CHECK(xellm_session_pos(s) == at[i] && xellm_ckpt_pos(k[i]) == at[i]); CHECK(xellm_forward(s, tok + 640, 5, a) == 0);
        if (i < 6) CHECK(xellm_ckpt_restore(s, k[6]) != 0);       /* its text is gone */
        CHECK(xellm_ckpt_restore(s, k[i]) == 0); CHECK(xellm_forward(s, tok + 640, 5, b) == 0); CHECK(same(a, b));
        int32_t t[700]; memcpy(t, tok, (size_t)at[i] * 4); memcpy(t + at[i], tok + 640, 20);
        xellm_session *o = i % 3 == 0 ? xellm_session_new(e, 1024) : NULL; if (o) { fresh(o, t, at[i] + 5, b); CHECK(same(a, b)); xellm_session_free(o); }      /* two sessions at once */
    }
    for (int i = 0; i < 7; i++) xellm_ckpt_free(k[i]);
    STEP("7 checkpoints, restored newest to oldest");

    /* the same text with and without drafts, also when drafts are wrong, and after a checkpoint in the middle */
    int32_t g0[64], g1[64]; double t; fresh(s, tok, 300, a); memcpy(b, a, (size_t)V * 4); generate(s, b, g0, 64, 0, 0);
    for (int d = 1; d <= 7; d += d < 2 ? 1 : 5) for (int wrong = 0; wrong < 2; wrong++) {
        fresh(s, tok, 300, b); CHECK(same(a, b)); t = now(); const int steps = generate(s, b, g1, 64, d, wrong); CHECK(!memcmp(g0, g1, sizeof g0)); printf("    %d drafts%s: 64 tokens in %d steps, %.1f tok/s\n", d, wrong ? ", some made wrong" : "", steps, 64 / (now() - t));
    }
    fresh(s, tok, 300, b); generate(s, b, g1, 20, 2, 0); const int pos = xellm_session_pos(s); xellm_ckpt *mid = xellm_ckpt_save(s); CHECK(xellm_forward(s, tok, 50, NULL) == 0); CHECK(xellm_ckpt_restore(s, mid) == 0); xellm_ckpt_free(mid);
    int32_t t2[400]; memcpy(t2, tok, 1200); memcpy(t2 + 300, g0, 256); CHECK(pos >= 319); int32_t dr[4]; CHECK(xellm_mtp_draft(s, g0[pos - 300], 2, 0.0f, dr) == 2);
    CHECK(xellm_forward_spec(s, t2 + pos, 2, c, NULL) == 0); fresh(s, t2, pos + 2, b); CHECK(same(b, c + V)); STEP("drafts");

    /* refusals */
    volatile sig_atomic_t stop = 1; xellm_session_set_abort(s, &stop); CHECK(xellm_forward(s, tok, 4, NULL) == -3); xellm_session_set_abort(s, NULL);
    const int32_t bad = V; CHECK(xellm_forward(s, &bad, 1, NULL) == -1);
    xellm_session *small = xellm_session_new(e, 16); CHECK(xellm_forward(small, tok, 17, NULL) == -2); CHECK(xellm_forward(small, tok, 16, a) == 0); fresh(s, tok, 16, b); CHECK(same(a, b)); xellm_session_free(small);
    CHECK(xellm_forward_embd(s, a, 1, NULL) == -1); CHECK(isfinite(b[0])); STEP("limits");
    xellm_session_free(s); xellm_engine_free(e); xellm_model_close(&m); free(a); free(b); free(c);
    DONE("test_backend");
}
