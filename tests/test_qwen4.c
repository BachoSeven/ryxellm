#include "check.h"
#include "model_spec.h"
#include "synth.h"
#include "model.h"
#include "engine.h"
#include "engine_int.h"
#include "qwen4/qwen4.h"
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

    xellm_model m;
    CHECK_MSG(xellm_model_open(&m, path, err, sizeof err) == 0, "%s", err);
    CHECK(m.cfg.arch == ARCH_QWEN4EXP);
    CHECK(m.cfg.n_layer == 4);
    CHECK(m.cfg.hc_count == 4);
    CHECK(m.cfg.hc_low_rank == 64);
    CHECK(m.cfg.ple_layer == 1);
    CHECK(m.cfg.ple_n_heads == 8);
    CHECK(m.cfg.indexer_kpool == 4);
    CHECK(m.cfg.gdn_sigmoid_gate == 1);
    CHECK(m.repack_exps_mode == XELLM_REPACK_EXPS_OFF);
    CHECK(m.layer[1].ple_conv != NULL);

    xellm_engine *e = xellm_engine_new(&m, 2, 16, 0);
    CHECK(e != NULL);
    xellm_engine_set_gpu(e, 0);
    xellm_engine_set_fp16(e, fp16_mode);

    const int V = m.cfg.n_vocab;
    const int32_t toks[8] = { 10, 25, 510, 42, 7, 99, 123, 5 }; /* includes ple_eos_id=510 */

    /* 1. Multi-token prefill (n=8) */
    xellm_session *s_pp = xellm_session_new(e, 64);
    CHECK(s_pp != NULL);
    float *logits_pp = malloc(sizeof(float) * 8 * (size_t)V);
    CHECK(xellm_forward_spec(s_pp, toks, 8, logits_pp, NULL) == 0);
    CHECK(all_finite(logits_pp, 8 * V));

    /* 2. 8x single-token decode */
    xellm_session *s_tg = xellm_session_new(e, 64);
    CHECK(s_tg != NULL);
    float *logits_tg = malloc(sizeof(float) * 8 * (size_t)V);
    for (int i = 0; i < 8; i++) {
        CHECK(xellm_forward(s_tg, &toks[i], 1, logits_tg + (size_t)i * V) == 0);
    }
    CHECK(all_finite(logits_tg, 8 * V));

    float diff = max_abs_diff(logits_pp, logits_tg, 8 * V);
    float tol = fp16_mode ? 1e-3f : 5e-2f;
    CHECK_MSG(diff < tol, "fp16=%d pp vs 8x tg max_diff=%g", fp16_mode, diff);

    /* 3. Speculative forward + rollback parity */
    xellm_session_reset(s_tg);
    const int32_t prefix[4] = { 10, 25, 510, 42 };
    const int32_t draft[4]  = { 7, 99, 123, 5 };
    const int32_t real_tail[3] = { 88, 17, 200 };
    for (int i = 0; i < 4; i++) CHECK(xellm_forward(s_tg, &prefix[i], 1, logits_tg) == 0);

    size_t cbytes = xellm_session_conv_bytes(s_tg);
    CHECK(cbytes > 0);
    float *snaps = malloc(cbytes * 4);
    float *spec_logits = malloc(sizeof(float) * 4 * (size_t)V);
    CHECK(xellm_forward_spec(s_tg, draft, 4, spec_logits, snaps) == 0);
    CHECK(all_finite(spec_logits, 4 * V));
    /* Accept draft[0] (pos=5), rollback draft[1..3] */
    xellm_session_rollback(s_tg, 5, snaps);
    CHECK(xellm_session_pos(s_tg) == 5);
    float *rb_logits = malloc(sizeof(float) * 3 * (size_t)V);
    for (int i = 0; i < 3; i++) CHECK(xellm_forward(s_tg, &real_tail[i], 1, rb_logits + (size_t)i * V) == 0);

    /* Ground truth: 4 prefix + draft[0] + real_tail[0..2] */
    xellm_session_reset(s_pp);
    const int32_t gt_toks[8] = { 10, 25, 510, 42, 7, 88, 17, 200 };
    float *gt_logits = malloc(sizeof(float) * 3 * (size_t)V);
    for (int i = 0; i < 5; i++) CHECK(xellm_forward(s_pp, &gt_toks[i], 1, gt_logits) == 0);
    for (int i = 0; i < 3; i++) CHECK(xellm_forward(s_pp, &gt_toks[5 + i], 1, gt_logits + (size_t)i * V) == 0);

    float rb_diff = max_abs_diff(rb_logits, gt_logits, 3 * V);
    CHECK_MSG(rb_diff < tol, "fp16=%d rollback max_diff=%g", fp16_mode, rb_diff);

    free(logits_pp); free(logits_tg); free(snaps); free(spec_logits); free(rb_logits); free(gt_logits);
    xellm_session_free(s_pp); xellm_session_free(s_tg);
    xellm_engine_free(e);
    xellm_model_close(&m);
    remove(path);
}

static void test_qsa_sparse(void) {
    const char *path = "/tmp/test_qwen4_qsa.gguf";
    char err[256] = "";
    CHECK_MSG(synth_write_qwen4exp(path, 77, 8, err, sizeof err) == 0, "%s", err);

    xellm_model m;
    CHECK_MSG(xellm_model_open(&m, path, err, sizeof err) == 0, "%s", err);
    CHECK(m.cfg.indexer_top_k == 8);

    xellm_engine *e = xellm_engine_new(&m, 2, 16, 0);
    CHECK(e != NULL);
    xellm_engine_set_gpu(e, 0);
    xellm_engine_set_fp16(e, 1);

    const int V = m.cfg.n_vocab;
    int32_t toks[20];
    for (int i = 0; i < 20; i++) toks[i] = (i * 13 + 3) % (V - 2);

    xellm_session *s_pp = xellm_session_new(e, 64);
    xellm_session *s_tg = xellm_session_new(e, 64);
    float *l_pp = malloc(sizeof(float) * 20 * (size_t)V);
    float *l_tg = malloc(sizeof(float) * 20 * (size_t)V);

    CHECK(xellm_forward_spec(s_pp, toks, 20, l_pp, NULL) == 0);
    for (int i = 0; i < 20; i++) CHECK(xellm_forward(s_tg, &toks[i], 1, l_tg + (size_t)i * V) == 0);
    CHECK(all_finite(l_pp, 20 * V));
    CHECK(all_finite(l_tg, 20 * V));

    float diff = max_abs_diff(l_pp, l_tg, 20 * V);
    CHECK_MSG(diff < 1e-3f, "QSA sparse pp vs tg max_diff=%g", diff);

    free(l_pp); free(l_tg);
    xellm_session_free(s_pp); xellm_session_free(s_tg);
    xellm_engine_free(e);
    xellm_model_close(&m);
    remove(path);
}

static void test_qsa_sparse_tq4_multichunk(void) {
    const char *path = "/tmp/test_qwen4_qsa_tq4.gguf";
    char err[256] = "";
    /* indexer_top_k=280 with seq_len=300 exercises:
     * - O(N) min-heap top-K selection + ascending sort
     * - Multi-chunk (n_chunks=2 > 1) Flash-Decoding qsa_mha_tg1_job + merge
     * - Hadamard-domain TQ4 Q/K/V/O across GQA groups */
    CHECK_MSG(synth_write_qwen4exp(path, 79, 280, err, sizeof err) == 0, "%s", err);

    xellm_model m;
    CHECK_MSG(xellm_model_open(&m, path, err, sizeof err) == 0, "%s", err);
    CHECK(m.cfg.indexer_top_k == 280);

    xellm_engine *e = xellm_engine_new(&m, 4, 32, 0);
    CHECK(e != NULL);
    xellm_engine_set_gpu(e, 0);
    xellm_engine_set_fp16(e, 1);

    const int V = m.cfg.n_vocab;
    const int N = 300;
    int32_t toks[300];
    for (int i = 0; i < N; i++) toks[i] = (i * 17 + 5) % (V - 2);

    const char *names[2] = { "F16", "TQ4" };
    for (int fi = 0; fi < 2; fi++) {
        xellm_engine_set_kv_f16(e, 1);
        xellm_engine_set_kv_tq4(e, fi == 1);
        xellm_session *s_pp = xellm_session_new(e, 320);
        xellm_session *s_tg = xellm_session_new(e, 320);
        CHECK(s_pp && s_tg);
        float *l_pp = malloc(sizeof(float) * (size_t)N * (size_t)V);
        float *l_tg = malloc(sizeof(float) * (size_t)N * (size_t)V);
        CHECK(l_pp && l_tg);

        CHECK(xellm_forward_spec(s_pp, toks, N, l_pp, NULL) == 0);
        for (int i = 0; i < N; i++)
            CHECK(xellm_forward(s_tg, &toks[i], 1, l_tg + (size_t)i * V) == 0);
        CHECK(all_finite(l_pp, N * V));
        CHECK(all_finite(l_tg, N * V));

        float diff_dense = max_abs_diff(l_pp, l_tg, 280 * V);
        float diff_sparse = max_abs_diff(l_pp + (size_t)280 * V, l_tg + (size_t)280 * V, (N - 280) * V);
        printf("  QSA multichunk %s pp vs tg: dense_max=%g sparse_max=%g\n",
               names[fi], diff_dense, diff_sparse);
        CHECK_MSG(diff_sparse < 1e-4f, "QSA multichunk %s pp vs tg sparse max_diff=%g", names[fi], diff_sparse);

        free(l_pp); free(l_tg);
        xellm_session_free(s_pp); xellm_session_free(s_tg);
    }

    xellm_engine_free(e);
    xellm_model_close(&m);
    remove(path);
}

static void test_nextn_mtp(void) {
    const char *path = "/tmp/test_qwen4_mtp.gguf";
    char err[256] = "";
    CHECK_MSG(synth_write_qwen4exp(path, 123, 2048, err, sizeof err) == 0, "%s", err);

    xellm_model m;
    CHECK_MSG(xellm_model_open(&m, path, err, sizeof err) == 0, "%s", err);
    CHECK(m.cfg.nextn_layer == 4);
    CHECK_MSG(xellm_model_load_mtp(&m, NULL, err, sizeof err) == 0, "%s", err);
    CHECK(m.mtp.kind == XELLM_MTP_QWEN4EXP_NEXTN);
    CHECK(xellm_mtp_default_draft(&m) == 1);

    xellm_engine *e = xellm_engine_new(&m, 2, 16, 0);
    CHECK(e != NULL);
    xellm_engine_set_gpu(e, 0);
    xellm_engine_set_fp16(e, 0);

    const int V = m.cfg.n_vocab;
    xellm_session *s = xellm_session_new(e, 64);
    xellm_session *s_ref = xellm_session_new(e, 64);
    CHECK(s && s_ref);
    xellm_session_set_mtp(s, 1);
    xellm_session_set_mtp(s_ref, 1);
    CHECK(xellm_session_has_mtp(s) == 1);

    const int32_t prompt[4] = { 10, 25, 42, 7 };
    float *logits = malloc(sizeof(float) * (size_t)V);
    float *ref_logits = malloc(sizeof(float) * (size_t)V);
    CHECK(xellm_forward(s, prompt, 4, logits) == 0);
    CHECK(all_finite(logits, V));

    /* Draft 2 tokens with NextN */
    int32_t draft1[2] = { -1, -1 };
    int nd1 = xellm_mtp_draft(s, prompt[3], 2, -1.0f, draft1);
    CHECK(nd1 == 2);
    CHECK(draft1[0] >= 0 && draft1[0] < V);
    CHECK(draft1[1] >= 0 && draft1[1] < V);

    /* Save checkpoint before speculative verify */
    xellm_ckpt *ck = xellm_ckpt_save(s);
    CHECK(ck != NULL);

    /* Speculative verify: [last_tok=99, draft1[0], draft1[1]] */
    int32_t cand[3] = { 99, draft1[0], draft1[1] };
    size_t cbytes = xellm_session_conv_bytes(s);
    float *snaps = malloc(cbytes * 3);
    float *spec_logits = malloc(sizeof(float) * 3 * (size_t)V);
    CHECK(xellm_forward_spec(s, cand, 3, spec_logits, snaps) == 0);
    CHECK(all_finite(spec_logits, 3 * V));

    /* Accept 2 tokens (99, draft1[0]), rollback token 2 (draft1[1]) */
    xellm_session_rollback(s, 6, snaps + (cbytes / sizeof(float)));
    xellm_mtp_on_accept(s, cand, 2);
    CHECK(xellm_session_pos(s) == 6);

    /* Draft again after accept + rollback */
    int32_t draft2[2] = { -1, -1 };
    int nd2 = xellm_mtp_draft(s, cand[1], 2, -1.0f, draft2);
    CHECK(nd2 == 2);
    CHECK(draft2[0] >= 0 && draft2[0] < V);

    /* Compare against clean forward of [prompt[0..3], 99, draft1[0]] */
    const int32_t full_seq[6] = { 10, 25, 42, 7, 99, draft1[0] };
    CHECK(xellm_forward(s_ref, full_seq, 6, ref_logits) == 0);
    int32_t draft_ref[2] = { -1, -1 };
    CHECK(xellm_mtp_draft(s_ref, full_seq[5], 2, -1.0f, draft_ref) == 2);
    CHECK_MSG(draft2[0] == draft_ref[0] && draft2[1] == draft_ref[1],
              "MTP draft mismatch after accept+rollback: (%d,%d) vs (%d,%d)",
              draft2[0], draft2[1], draft_ref[0], draft_ref[1]);

    /* Verify checkpoint restore parity */
    CHECK(xellm_ckpt_restore(s, ck) == 0);
    CHECK(xellm_session_pos(s) == 4);
    int32_t draft_ck[2] = { -1, -1 };
    CHECK(xellm_mtp_draft(s, prompt[3], 2, -1.0f, draft_ck) == 2);
    CHECK_MSG(draft_ck[0] == draft1[0] && draft_ck[1] == draft1[1],
              "MTP draft mismatch after ckpt restore: (%d,%d) vs (%d,%d)",
              draft_ck[0], draft_ck[1], draft1[0], draft1[1]);

    xellm_ckpt_free(ck);
    free(logits); free(ref_logits); free(snaps); free(spec_logits);
    xellm_session_free(s); xellm_session_free(s_ref);
    xellm_engine_free(e);
    xellm_model_close(&m);
    remove(path);
}

static void test_shared_expert_fusion(void) {
    const char *path = "/tmp/test_qwen4_shared_fusion.gguf";
    char err[256] = "";
    CHECK_MSG(synth_write_qwen4exp(path, 98, 2048, err, sizeof err) == 0, "%s", err);
    xellm_model m;
    CHECK_MSG(xellm_model_open(&m, path, err, sizeof err) == 0, "%s", err);
    {
        xellm_model_mem_stats ms;
        xellm_model_mem_breakdown(&m, &ms);
        CHECK(ms.mmap_ple_bytes > 0);
        CHECK(ms.mmap_moe_bytes > 0);
        CHECK(ms.moe_n_expert > 0);
        CHECK(ms.moe_n_active > 0);
        CHECK(ms.mmap_moe_active_bytes > 0 && ms.mmap_moe_active_bytes < ms.mmap_moe_bytes);
        CHECK(ms.ram_total_bytes == ms.ram_trunk_bytes + ms.ram_head_bytes + ms.ram_moe_bytes + ms.ram_mtp_bytes);
        CHECK(ms.mmap_total_bytes == ms.mmap_embd_bytes + ms.mmap_ple_bytes + ms.mmap_moe_bytes + ms.mmap_other_bytes);
    }
    xellm_engine *e = xellm_engine_new(&m, 2, 16, 0);
    CHECK(e);
    xellm_engine_set_gpu(e, 0);
    xellm_engine_set_fp16(e, 0);
    xellm_session *base = xellm_session_new(e, 16), *fused = xellm_session_new(e, 16);
    CHECK(base && fused);
    const int vocab = m.cfg.n_vocab;
    float *want = malloc((size_t)vocab * sizeof(float));
    float *got = malloc((size_t)vocab * sizeof(float));
    CHECK(want && got);
    const int32_t tokens[] = { 10, 25, 510, 42 };
    for (int i = 0; i < 4; i++) {
        CHECK(unsetenv("XELLM_QWEN4_SHARED_FUSION") == 0);
        CHECK(xellm_forward(base, &tokens[i], 1, want) == 0);
        CHECK(setenv("XELLM_QWEN4_SHARED_FUSION", "1", 1) == 0);
        CHECK(xellm_forward(fused, &tokens[i], 1, got) == 0);
        CHECK_MSG(memcmp(want, got, (size_t)vocab * sizeof(float)) == 0,
                  "shared expert fusion step %d max_diff=%g", i, max_abs_diff(want, got, vocab));
    }
    CHECK(unsetenv("XELLM_QWEN4_SHARED_FUSION") == 0);
    free(want);
    free(got);
    xellm_session_free(base);
    xellm_session_free(fused);
    xellm_engine_free(e);
    xellm_model_close(&m);
    remove(path);
}

static void test_gpu_parity(void) {
    if (!xellm_gpu_available()) {
        printf("  [skip] test_gpu_parity (no Level Zero GPU)\n");
        return;
    }
    const char *path = "/tmp/test_qwen4_gpu.gguf";
    char err[256] = "";
    CHECK_MSG(synth_write_qwen4exp(path, 99, 2048, err, sizeof err) == 0, "%s", err);

    xellm_model m;
    CHECK_MSG(xellm_model_open(&m, path, err, sizeof err) == 0, "%s", err);

    xellm_engine *e_cpu = xellm_engine_new(&m, 2, 16, 0);
    xellm_engine *e_gpu = xellm_engine_new(&m, 2, 16, 0);
    CHECK(e_cpu && e_gpu);
    xellm_engine_set_gpu(e_cpu, 0);
    xellm_engine_set_fp16(e_cpu, 0);
    xellm_engine_set_gpu(e_gpu, 1);
    xellm_engine_set_gpu_min_n(e_gpu, 48);
    xellm_engine_set_fp16(e_gpu, 0);

    const int V = m.cfg.n_vocab;
    const int32_t toks[8] = { 10, 25, 510, 42, 7, 99, 123, 5 };

    /* Exercise head-only dispatch below the trunk's GPU threshold. The USM
     * output must also match, so a silent CPU fallback fails this test. */
    const char *variants[] = { "packed", "compact", "two-rows" };
    for (int variant = 0; variant < 3; variant++) {
        CHECK(setenv("XELLM_QWEN4_HEAD_VARIANT", variants[variant], 1) == 0);
        xellm_engine *head_engine = xellm_engine_new(&m, 2, 16, 0);
        CHECK(head_engine);
        xellm_engine_set_gpu(head_engine, 1);
        xellm_engine_set_gpu_min_n(head_engine, 48);
        xellm_engine_set_fp16(head_engine, 0);
        xellm_engine_set_gpu_head(head_engine, 1);
        xellm_session *sc_head = xellm_session_new(e_cpu, 64);
        xellm_session *sg_head = xellm_session_new(head_engine, 64);
        float *lc_head = malloc((size_t)V * sizeof(float));
        float *lg_head = malloc((size_t)V * sizeof(float));
        for (int i = 0; i < 4; i++) {
            CHECK(xellm_forward(sc_head, &toks[i], 1, lc_head) == 0);
            CHECK(xellm_forward(sg_head, &toks[i], 1, lg_head) == 0);
            CHECK(head_engine->head_logits_is_gpu && head_engine->head_logits_cap == (size_t)V &&
                  memcmp(head_engine->head_logits, lg_head, (size_t)V * sizeof(float)) == 0);
            CHECK_MSG(max_abs_diff(lc_head, lg_head, V) < 1e-6f,
                      "%s head step %d max_diff=%g", variants[variant], i,
                      max_abs_diff(lc_head, lg_head, V));
        }
        free(lc_head);
        free(lg_head);
        xellm_session_free(sc_head);
        xellm_session_free(sg_head);
        xellm_engine_free(head_engine);
    }
    CHECK(unsetenv("XELLM_QWEN4_HEAD_VARIANT") == 0);

    /* 0b. GPU TG n=1 MoE GEMV parity against CPU */
    {
        xellm_engine *tg_engine = xellm_engine_new(&m, 2, 16, 0);
        CHECK(tg_engine);
        xellm_engine_set_gpu(tg_engine, 1);
        xellm_engine_set_gpu_min_n(tg_engine, 48);
        xellm_engine_set_fp16(tg_engine, 0);
        xellm_engine_set_gpu_tg(tg_engine, 1);
        xellm_session *sc_tg0 = xellm_session_new(e_cpu, 64);
        xellm_session *sg_tg0 = xellm_session_new(tg_engine, 64);
        float *lc_tg0 = malloc((size_t)V * sizeof(float));
        float *lg_tg0 = malloc((size_t)V * sizeof(float));
        CHECK(sc_tg0 && sg_tg0 && lc_tg0 && lg_tg0);
        for (int i = 0; i < 4; i++) {
            CHECK(xellm_forward(sc_tg0, &toks[i], 1, lc_tg0) == 0);
            CHECK(xellm_forward(sg_tg0, &toks[i], 1, lg_tg0) == 0);
            float dmax = max_abs_diff(lc_tg0, lg_tg0, V);
            double num = 0.0, den = 0.0;
            int arg_c = 0, arg_g = 0;
            for (int v = 0; v < V; v++) {
                double d = (double)lc_tg0[v] - (double)lg_tg0[v];
                num += d * d;
                den += (double)lc_tg0[v] * (double)lc_tg0[v];
                if (lc_tg0[v] > lc_tg0[arg_c]) arg_c = v;
                if (lg_tg0[v] > lg_tg0[arg_g]) arg_g = v;
            }
            double rel = sqrt(num / (den + 1e-12));
            CHECK_MSG(rel < 6e-2 && dmax < 0.25f && arg_c == arg_g,
                      "gpu_tg step %d max_diff=%g rel_rms=%g arg_c=%d arg_g=%d",
                      i, dmax, rel, arg_c, arg_g);
        }
        printf("  GPU TG n=1 MoE GEMV parity (4 steps): OK\n");
        free(lc_tg0); free(lg_tg0);
        xellm_session_free(sc_tg0); xellm_session_free(sg_tg0);
        xellm_engine_free(tg_engine);
    }

    xellm_engine_set_gpu_head(e_gpu, 0);
    xellm_engine_set_gpu(e_gpu, 2);
    xellm_engine_set_gpu_min_n(e_gpu, 1);

    /* 1. n=8 prefill parity */
    xellm_session *sc_pp = xellm_session_new(e_cpu, 64);
    xellm_session *sg_pp = xellm_session_new(e_gpu, 64);
    float *lc_pp = malloc(sizeof(float) * 8 * (size_t)V);
    float *lg_pp = malloc(sizeof(float) * 8 * (size_t)V);
    CHECK(xellm_forward_spec(sc_pp, toks, 8, lc_pp, NULL) == 0);
    CHECK(xellm_forward_spec(sg_pp, toks, 8, lg_pp, NULL) == 0);
    CHECK(all_finite(lc_pp, 8 * V));
    CHECK(all_finite(lg_pp, 8 * V));
    float diff_pp = max_abs_diff(lc_pp, lg_pp, 8 * V);
    double num_pp = 0.0, den_pp = 0.0;
    for (int i = 0; i < 8 * V; i++) {
        double d = (double)lc_pp[i] - (double)lg_pp[i];
        num_pp += d * d;
        den_pp += (double)lc_pp[i] * (double)lc_pp[i];
    }
    double rel_pp = sqrt(num_pp / (den_pp + 1e-12));
    printf("  GPU vs CPU n=8 pp: max_diff=%g rel_rms=%.6f\n", diff_pp, rel_pp);
    CHECK_MSG(rel_pp < 5e-2 && diff_pp < 0.25f, "GPU vs CPU n=8 pp max_diff=%g rel_rms=%g", diff_pp, rel_pp);

    /* 2. n=1 decode parity */
    xellm_session *sc_tg = xellm_session_new(e_cpu, 64);
    xellm_session *sg_tg = xellm_session_new(e_gpu, 64);
    float *lc_tg = malloc(sizeof(float) * 4 * (size_t)V);
    float *lg_tg = malloc(sizeof(float) * 4 * (size_t)V);
    for (int i = 0; i < 4; i++) {
        CHECK(xellm_forward(sc_tg, &toks[i], 1, lc_tg + (size_t)i * V) == 0);
        CHECK(xellm_forward(sg_tg, &toks[i], 1, lg_tg + (size_t)i * V) == 0);
    }
    CHECK(all_finite(lc_tg, 4 * V));
    CHECK(all_finite(lg_tg, 4 * V));
    float diff_tg = max_abs_diff(lc_tg, lg_tg, 4 * V);
    double num_tg = 0.0, den_tg = 0.0;
    for (int i = 0; i < 4 * V; i++) {
        double d = (double)lc_tg[i] - (double)lg_tg[i];
        num_tg += d * d;
        den_tg += (double)lc_tg[i] * (double)lc_tg[i];
    }
    double rel_tg = sqrt(num_tg / (den_tg + 1e-12));
    printf("  GPU vs CPU n=1 tg: max_diff=%g rel_rms=%.6f\n", diff_tg, rel_tg);
    CHECK_MSG(rel_tg < 5e-2 && diff_tg < 0.25f, "GPU vs CPU n=1 tg max_diff=%g rel_rms=%g", diff_tg, rel_tg);

    /* 3. n=16 prefill parity */
    xellm_session_reset(sc_pp);
    xellm_session_reset(sg_pp);
    const int32_t toks16[16] = { 10, 25, 510, 42, 7, 99, 123, 5, 11, 26, 43, 8, 100, 124, 6, 33 };
    float *lc_16 = malloc(sizeof(float) * 16 * (size_t)V);
    float *lg_16 = malloc(sizeof(float) * 16 * (size_t)V);
    CHECK(xellm_forward_spec(sc_pp, toks16, 16, lc_16, NULL) == 0);
    CHECK(xellm_forward_spec(sg_pp, toks16, 16, lg_16, NULL) == 0);
    CHECK(all_finite(lc_16, 16 * V));
    CHECK(all_finite(lg_16, 16 * V));
    float diff_16 = max_abs_diff(lc_16, lg_16, 16 * V);
    double num_16 = 0.0, den_16 = 0.0;
    for (int i = 0; i < 16 * V; i++) {
        double d = (double)lc_16[i] - (double)lg_16[i];
        num_16 += d * d;
        den_16 += (double)lc_16[i] * (double)lc_16[i];
    }
    double rel_16 = sqrt(num_16 / (den_16 + 1e-12));
    printf("  GPU vs CPU n=16 pp: max_diff=%g rel_rms=%.6f\n", diff_16, rel_16);
    CHECK_MSG(rel_16 < 5e-2 && diff_16 < 0.25f, "GPU vs CPU n=16 pp max_diff=%g rel_rms=%g", diff_16, rel_16);

    /* 4. --act-q8 (act_f16=0) GPU vs CPU n=16 prefill parity */
    xellm_engine_set_act_f16(e_gpu, 0);
    xellm_session_reset(sc_pp);
    xellm_session_reset(sg_pp);
    CHECK(xellm_forward_spec(sc_pp, toks16, 16, lc_16, NULL) == 0);
    CHECK(xellm_forward_spec(sg_pp, toks16, 16, lg_16, NULL) == 0);
    CHECK(all_finite(lc_16, 16 * V));
    CHECK(all_finite(lg_16, 16 * V));
    float diff_q8 = max_abs_diff(lc_16, lg_16, 16 * V);
    double num_q8 = 0.0, den_q8 = 0.0;
    for (int i = 0; i < 16 * V; i++) {
        double d = (double)lc_16[i] - (double)lg_16[i];
        num_q8 += d * d;
        den_q8 += (double)lc_16[i] * (double)lc_16[i];
    }
    double rel_q8 = sqrt(num_q8 / (den_q8 + 1e-12));
    printf("  GPU (--act-q8) vs CPU n=16 pp: max_diff=%g rel_rms=%.6f\n", diff_q8, rel_q8);
    CHECK_MSG(rel_q8 < 5e-2 && diff_q8 < 0.25f, "GPU (--act-q8) vs CPU n=16 pp max_diff=%g rel_rms=%g", diff_q8, rel_q8);
    xellm_engine_set_act_f16(e_gpu, 1);

    free(lc_16); free(lg_16);
    free(lc_pp); free(lg_pp); free(lc_tg); free(lg_tg);
    xellm_session_free(sc_pp); xellm_session_free(sg_pp);
    xellm_session_free(sc_tg); xellm_session_free(sg_tg);
    xellm_engine_free(e_cpu); xellm_engine_free(e_gpu);
    xellm_model_close(&m);
    remove(path);
}

static void test_gpu_dense_to_sparse_qsa(void) {
    if (!xellm_gpu_available()) {
        printf("  [skip] test_gpu_dense_to_sparse_qsa (no Level Zero GPU)\n");
        return;
    }
    const char *path = "/tmp/test_qwen4_gpu_qsa.gguf";
    char err[256] = "";
    CHECK_MSG(synth_write_qwen4exp(path, 101, 8, err, sizeof err) == 0, "%s", err);

    xellm_model m;
    CHECK_MSG(xellm_model_open(&m, path, err, sizeof err) == 0, "%s", err);
    CHECK(m.cfg.indexer_top_k == 8);

    xellm_engine *e_cpu = xellm_engine_new(&m, 2, 16, 0);
    xellm_engine *e_gpu = xellm_engine_new(&m, 2, 16, 0);
    CHECK(e_cpu && e_gpu);
    xellm_engine_set_gpu(e_cpu, 0);
    xellm_engine_set_fp16(e_cpu, 0);
    xellm_engine_set_gpu(e_gpu, 2);
    xellm_engine_set_gpu_min_n(e_gpu, 1);
    xellm_engine_set_fp16(e_gpu, 0);

    const int V = m.cfg.n_vocab;
    int32_t toks[16];
    for (int i = 0; i < 16; i++) toks[i] = (i * 19 + 5) % (V - 2);

    xellm_session *sc = xellm_session_new(e_cpu, 64);
    xellm_session *sg = xellm_session_new(e_gpu, 64);
    float *lc = malloc(sizeof(float) * 16 * (size_t)V);
    float *lg = malloc(sizeof(float) * 16 * (size_t)V);

    /* Dense phase: pos0=0, n=8 <= indexer_top_k(8) -> runs GPU dense QSA + populates k_pool */
    CHECK(xellm_forward_spec(sc, toks, 8, lc, NULL) == 0);
    CHECK(xellm_forward_spec(sg, toks, 8, lg, NULL) == 0);
    /* Sparse phase: pos0=8, n=8 -> crosses indexer_top_k(8) -> CPU sparse QSA using k_pool */
    CHECK(xellm_forward_spec(sc, toks + 8, 8, lc + 8 * (size_t)V, NULL) == 0);
    CHECK(xellm_forward_spec(sg, toks + 8, 8, lg + 8 * (size_t)V, NULL) == 0);
    CHECK(all_finite(lc, 16 * V));
    CHECK(all_finite(lg, 16 * V));

    float diff = max_abs_diff(lc, lg, 16 * V);
    double num = 0.0, den = 0.0;
    for (int i = 0; i < 16 * V; i++) {
        double d = (double)lc[i] - (double)lg[i];
        num += d * d;
        den += (double)lc[i] * (double)lc[i];
    }
    double rel = sqrt(num / (den + 1e-12));
    printf("  GPU->CPU QSA dense->sparse: max_diff=%g rel_rms=%.6f\n", diff, rel);
    CHECK_MSG(rel < 5e-2 && diff < 0.25f, "QSA dense->sparse max_diff=%g rel_rms=%g", diff, rel);

    free(lc); free(lg);
    xellm_session_free(sc); xellm_session_free(sg);
    xellm_engine_free(e_cpu); xellm_engine_free(e_gpu);
    xellm_model_close(&m);
    remove(path);
}

static void test_arch_profiles(void) {
    xellm_model m;
    memset(&m, 0, sizeof m);

    m.cfg.arch = ARCH_LFM2;
    const xellm_arch_profile *p = xellm_arch_profile_for(&m);
    CHECK(strcmp(p->name, "lfm2") == 0);
    CHECK(p->chat_style == XELLM_CHAT_CHATML);
    CHECK(p->gpu_batch_cap == 1024);
    CHECK(p->gpu_min_n == 32);
    CHECK(p->default_act_f16 == 1);
    CHECK(p->repack_exps_auto == XELLM_REPACK_EXPS_OFF);
    CHECK(p->has_embedded_nextn == 0);
    CHECK(p->mtp_default_draft == 0);

    m.cfg.arch = ARCH_QWEN35;
    p = xellm_arch_profile_for(&m);
    CHECK(strcmp(p->name, "qwen35") == 0);
    CHECK(p->chat_style == XELLM_CHAT_QWEN35);
    CHECK(p->gpu_batch_cap == 512);
    CHECK(p->has_embedded_nextn == 1);
    CHECK(p->mtp_default_draft == 1);

    m.had_block = 128;
    p = xellm_arch_profile_for(&m);
    CHECK(p->gpu_batch_cap == 512);
    CHECK(p->gpu_min_n == 20);
    CHECK(p->default_act_f16 == 0);
    CHECK(p->mtp_default_draft == 3);
    m.had_block = 0;

    m.cfg.arch = ARCH_GEMMA4;
    p = xellm_arch_profile_for(&m);
    CHECK(strcmp(p->name, "gemma4") == 0);
    CHECK(p->chat_style == XELLM_CHAT_GEMMA4);
    CHECK(p->mtp_default_draft == 4);

    m.cfg.arch = ARCH_INKLING2;
    p = xellm_arch_profile_for(&m);
    CHECK(strcmp(p->name, "inkling2") == 0);
    CHECK(p->chat_style == XELLM_CHAT_INKLING2);
    CHECK(p->gpu_batch_cap == 512);
    CHECK(p->gpu_min_n == 48);
    CHECK(p->gpu_min_n_repacked == 32);
    CHECK(p->repack_exps_auto == XELLM_REPACK_EXPS_ALL);

    m.cfg.arch = ARCH_INKLING2_LOOP;
    p = xellm_arch_profile_for(&m);
    CHECK(strcmp(p->name, "inkling2_loop") == 0);
    CHECK(p->repack_exps_auto == XELLM_REPACK_EXPS_CORE);

    m.cfg.arch = ARCH_QWEN4EXP;
    p = xellm_arch_profile_for(&m);
    CHECK(strcmp(p->name, "qwen4exp") == 0);
    CHECK(p->chat_style == XELLM_CHAT_QWEN4);
    CHECK(p->gpu_batch_cap == 1024);
    CHECK(p->gpu_min_n == 48);
    CHECK(p->default_act_f16 == 1);
    CHECK(p->repack_exps_auto == XELLM_REPACK_EXPS_OFF);
    CHECK(p->has_embedded_nextn == 1);
    CHECK(p->mtp_default_draft == 1);

    CHECK(xellm_mtp_auto_p_min(0) == 0.0f);
    CHECK(xellm_mtp_auto_p_min(1) == 0.0f);
    CHECK(xellm_mtp_auto_p_min(3) == 0.5f);
}

static void test_qwen4_ckpt_ple_conv(void) {
    const char *path = "/tmp/test_qwen4_ckpt.gguf";
    char err[256] = "";
    CHECK_MSG(synth_write_qwen4exp(path, 42, 2048, err, sizeof err) == 0, "%s", err);

    xellm_model m;
    CHECK_MSG(xellm_model_open(&m, path, err, sizeof err) == 0, "%s", err);
    {
        xellm_model_mem_stats ms;
        xellm_model_mem_breakdown(&m, &ms);
        CHECK(ms.mmap_ple_bytes > 0);
        CHECK(ms.mmap_moe_bytes > 0);
        CHECK(ms.moe_n_expert > 0);
        CHECK(ms.moe_n_active > 0);
        CHECK(ms.mmap_moe_active_bytes > 0 && ms.mmap_moe_active_bytes < ms.mmap_moe_bytes);
        CHECK(ms.ram_total_bytes == ms.ram_trunk_bytes + ms.ram_head_bytes + ms.ram_moe_bytes + ms.ram_mtp_bytes);
        CHECK(ms.mmap_total_bytes == ms.mmap_embd_bytes + ms.mmap_ple_bytes + ms.mmap_moe_bytes + ms.mmap_other_bytes);
    }
    xellm_engine *e = xellm_engine_new(&m, 2, 16, 0);
    CHECK(e != NULL);
    xellm_engine_set_gpu(e, 0);
    xellm_engine_set_fp16(e, 1);

    const int V = m.cfg.n_vocab;
    const int32_t prefix[6] = { 10, 25, 510, 42, 7, 99 };
    const int32_t diverge[6] = { 123, 5, 88, 17, 200, 33 };
    const int32_t tail[4] = { 11, 22, 33, 44 };

    xellm_session *s_ref = xellm_session_new(e, 64);
    xellm_session *s_ck  = xellm_session_new(e, 64);
    CHECK(s_ref && s_ck);

    float *l_ref = malloc(sizeof(float) * 4 * (size_t)V);
    float *l_ck  = malloc(sizeof(float) * 4 * (size_t)V);
    CHECK(l_ref && l_ck);

    for (int i = 0; i < 6; i++) {
        CHECK(xellm_forward(s_ref, &prefix[i], 1, l_ref) == 0);
        CHECK(xellm_forward(s_ck,  &prefix[i], 1, l_ck) == 0);
    }
    CHECK(xellm_session_pos(s_ck) == 6);

    xellm_ckpt *ck = xellm_ckpt_save(s_ck);
    CHECK(ck != NULL);

    /* Advance s_ck further to pos=12, mutating s_ck->ple_conv and other state */
    for (int i = 0; i < 6; i++) {
        CHECK(xellm_forward(s_ck, &diverge[i], 1, l_ck) == 0);
    }
    CHECK(xellm_session_pos(s_ck) == 12);

    /* Restore checkpoint at pos=6 */
    CHECK(xellm_ckpt_restore(s_ck, ck) == 0);
    CHECK(xellm_session_pos(s_ck) == 6);

    /* Subsequent tokens must match untouched s_ref bit-for-bit */
    for (int i = 0; i < 4; i++) {
        CHECK(xellm_forward(s_ref, &tail[i], 1, l_ref + (size_t)i * V) == 0);
        CHECK(xellm_forward(s_ck,  &tail[i], 1, l_ck  + (size_t)i * V) == 0);
    }
    CHECK_MSG(memcmp(l_ref, l_ck, sizeof(float) * 4 * (size_t)V) == 0,
              "ckpt restore mismatch (max_diff=%g)", max_abs_diff(l_ref, l_ck, 4 * V));

    xellm_ckpt_free(ck);
    free(l_ref); free(l_ck);
    xellm_session_free(s_ref); xellm_session_free(s_ck);
    xellm_engine_free(e);
    xellm_model_close(&m);
    remove(path);
}

int main(void) {
    test_arch_profiles();
    test_qwen4_ckpt_ple_conv();
    test_load_and_parity(1);
    test_load_and_parity(0);
    test_qsa_sparse();
    test_qsa_sparse_tq4_multichunk();
    test_nextn_mtp();
    test_shared_expert_fusion();
    test_gpu_parity();
    test_gpu_dense_to_sparse_qsa();
    DONE("test_qwen4");
}
