#include "check.h"
#include "../src/synth.h"
#include "../src/model.h"
#include "../src/engine.h"
#include "../src/engine_int.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static float max_abs_diff(const float *a, const float *b, int n) {
    float mx = 0.0f;
    for (int i = 0; i < n; i++) {
        float d = fabsf(a[i] - b[i]);
        if (d > mx) mx = d;
    }
    return mx;
}

static int all_finite(const float *a, int n) {
    for (int i = 0; i < n; i++) {
        if (!isfinite(a[i])) return 0;
    }
    return 1;
}

static void test_load_and_parity(int fp16_mode) {
    const char *path = "/tmp/test_qwen4_synth.gguf";
    char err[256] = "";
    CHECK_MSG(synth_write_qwen4exp(path, 42, 2048, err, sizeof err) == 0, "%s", err);

    lfm_model m;
    CHECK_MSG(lfm_model_open(&m, path, err, sizeof err) == 0, "%s", err);
    CHECK(m.cfg.arch == ARCH_QWEN4EXP);
    CHECK(m.cfg.n_layer == 4);
    CHECK(m.cfg.hc_count == 4);
    CHECK(m.cfg.hc_low_rank == 64);
    CHECK(m.cfg.ple_layer == 1);
    CHECK(m.cfg.ple_n_heads == 8);
    CHECK(m.cfg.indexer_kpool == 4);
    CHECK(m.cfg.gdn_sigmoid_gate == 1);
    CHECK(m.repack_exps_mode == LFM_REPACK_EXPS_OFF);
    CHECK(m.layer[1].ple_conv != NULL);

    lfm_engine *e = lfm_engine_new(&m, 2, 16, 0);
    CHECK(e != NULL);
    lfm_engine_set_gpu(e, 0);
    lfm_engine_set_fp16(e, fp16_mode);

    const int V = m.cfg.n_vocab;
    const int32_t toks[8] = { 10, 25, 510, 42, 7, 99, 123, 5 }; /* includes ple_eos_id=510 */

    /* 1. Multi-token prefill (n=8) */
    lfm_session *s_pp = lfm_session_new(e, 64);
    CHECK(s_pp != NULL);
    float *logits_pp = malloc(sizeof(float) * 8 * (size_t)V);
    CHECK(lfm_forward_spec(s_pp, toks, 8, logits_pp, NULL) == 0);
    CHECK(all_finite(logits_pp, 8 * V));

    /* 2. 8x single-token decode */
    lfm_session *s_tg = lfm_session_new(e, 64);
    CHECK(s_tg != NULL);
    float *logits_tg = malloc(sizeof(float) * 8 * (size_t)V);
    for (int i = 0; i < 8; i++) {
        CHECK(lfm_forward(s_tg, &toks[i], 1, logits_tg + (size_t)i * V) == 0);
    }
    CHECK(all_finite(logits_tg, 8 * V));

    float diff = max_abs_diff(logits_pp, logits_tg, 8 * V);
    float tol = fp16_mode ? 1e-3f : 5e-2f;
    CHECK_MSG(diff < tol, "fp16=%d pp vs 8x tg max_diff=%g", fp16_mode, diff);

    /* 3. Speculative forward + rollback parity */
    lfm_session_reset(s_tg);
    const int32_t prefix[4] = { 10, 25, 510, 42 };
    const int32_t draft[4]  = { 7, 99, 123, 5 };
    const int32_t real_tail[3] = { 88, 17, 200 };
    for (int i = 0; i < 4; i++) CHECK(lfm_forward(s_tg, &prefix[i], 1, logits_tg) == 0);

    size_t cbytes = lfm_session_conv_bytes(s_tg);
    CHECK(cbytes > 0);
    float *snaps = malloc(cbytes * 4);
    float *spec_logits = malloc(sizeof(float) * 4 * (size_t)V);
    CHECK(lfm_forward_spec(s_tg, draft, 4, spec_logits, snaps) == 0);
    CHECK(all_finite(spec_logits, 4 * V));
    /* Accept draft[0] (pos=5), rollback draft[1..3] */
    lfm_session_rollback(s_tg, 5, snaps);
    CHECK(lfm_session_pos(s_tg) == 5);
    float *rb_logits = malloc(sizeof(float) * 3 * (size_t)V);
    for (int i = 0; i < 3; i++) CHECK(lfm_forward(s_tg, &real_tail[i], 1, rb_logits + (size_t)i * V) == 0);

    /* Ground truth: 4 prefix + draft[0] + real_tail[0..2] */
    lfm_session_reset(s_pp);
    const int32_t gt_toks[8] = { 10, 25, 510, 42, 7, 88, 17, 200 };
    float *gt_logits = malloc(sizeof(float) * 3 * (size_t)V);
    for (int i = 0; i < 5; i++) CHECK(lfm_forward(s_pp, &gt_toks[i], 1, gt_logits) == 0);
    for (int i = 0; i < 3; i++) CHECK(lfm_forward(s_pp, &gt_toks[5 + i], 1, gt_logits + (size_t)i * V) == 0);

    float rb_diff = max_abs_diff(rb_logits, gt_logits, 3 * V);
    CHECK_MSG(rb_diff < tol, "fp16=%d rollback max_diff=%g", fp16_mode, rb_diff);

    free(logits_pp); free(logits_tg); free(snaps); free(spec_logits); free(rb_logits); free(gt_logits);
    lfm_session_free(s_pp); lfm_session_free(s_tg);
    lfm_engine_free(e);
    lfm_model_close(&m);
    remove(path);
}

static void test_qsa_sparse(void) {
    const char *path = "/tmp/test_qwen4_qsa.gguf";
    char err[256] = "";
    CHECK_MSG(synth_write_qwen4exp(path, 77, 8, err, sizeof err) == 0, "%s", err);

    lfm_model m;
    CHECK_MSG(lfm_model_open(&m, path, err, sizeof err) == 0, "%s", err);
    CHECK(m.cfg.indexer_top_k == 8);

    lfm_engine *e = lfm_engine_new(&m, 2, 16, 0);
    CHECK(e != NULL);
    lfm_engine_set_gpu(e, 0);
    lfm_engine_set_fp16(e, 1);

    const int V = m.cfg.n_vocab;
    int32_t toks[20];
    for (int i = 0; i < 20; i++) toks[i] = (i * 13 + 3) % (V - 2);

    lfm_session *s_pp = lfm_session_new(e, 64);
    lfm_session *s_tg = lfm_session_new(e, 64);
    float *l_pp = malloc(sizeof(float) * 20 * (size_t)V);
    float *l_tg = malloc(sizeof(float) * 20 * (size_t)V);

    CHECK(lfm_forward_spec(s_pp, toks, 20, l_pp, NULL) == 0);
    for (int i = 0; i < 20; i++) CHECK(lfm_forward(s_tg, &toks[i], 1, l_tg + (size_t)i * V) == 0);
    CHECK(all_finite(l_pp, 20 * V));
    CHECK(all_finite(l_tg, 20 * V));

    float diff = max_abs_diff(l_pp, l_tg, 20 * V);
    CHECK_MSG(diff < 1e-3f, "QSA sparse pp vs tg max_diff=%g", diff);

    free(l_pp); free(l_tg);
    lfm_session_free(s_pp); lfm_session_free(s_tg);
    lfm_engine_free(e);
    lfm_model_close(&m);
    remove(path);
}

int main(void) {
    test_load_and_parity(1);
    test_load_and_parity(0);
    test_qsa_sparse();
    DONE("test_qwen4");
}
