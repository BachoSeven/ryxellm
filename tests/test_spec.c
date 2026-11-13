/* Unit test for speculative decoding:
 * 1. Prompt-lookup (n-gram) drafter invariants
 * 2. lfm_forward_spec multi-token logits bit-exactness vs sequential lfm_forward
 * 3. Exact session rollback bit-exactness vs clean forward
 * 4. Full greedy speculative decode bit-exactness vs sequential generation */
#include "../src/engine.h"
#include "../src/synth.h"
#include "check.h"
#include <math.h>
#include <string.h>
#include <sys/stat.h>

static lfm_model M;
static const char *PATH = "build/test-spec.gguf";
#define V 512

static void test_prompt_lookup(void) {
    int32_t seq[] = { 10, 20, 30, 40, 50, 20, 30, 40, 60, 20, 30 };
    int n = sizeof(seq) / sizeof(seq[0]);
    int32_t draft[8];

    /* Suffix is [20, 30]. Earlier occurrences:
     * - at index 1: followed by [30, 40, 50, ...]
     * - at index 5: followed by [40, 60, ...]
     * Backward search finds index 5 first -> drafts [40, 60, ...] */
    int k = lfm_prompt_lookup_draft(seq, n, 2, 4, draft);
    CHECK(k == 4);
    CHECK(draft[0] == 40);
    CHECK(draft[1] == 60);
    CHECK(draft[2] == 20);
    CHECK(draft[3] == 30);

    /* 3-gram: suffix [60, 20, 30] not seen earlier */
    k = lfm_prompt_lookup_draft(seq, n, 3, 4, draft);
    CHECK(k == 0);

    /* Suffix [20, 30, 40] in earlier sequence */
    int32_t seq2[] = { 10, 20, 30, 40, 77, 88, 99, 20, 30, 40 };
    k = lfm_prompt_lookup_draft(seq2, 10, 3, 3, draft);
    CHECK(k == 3);
    CHECK(draft[0] == 77);
    CHECK(draft[1] == 88);
    CHECK(draft[2] == 99);

    /* Edge cases: n < ngram + 1, negative ngram, null pointers */
    CHECK(lfm_prompt_lookup_draft(seq, 2, 2, 4, draft) == 0);
    CHECK(lfm_prompt_lookup_draft(seq, 0, 2, 4, draft) == 0);
    CHECK(lfm_prompt_lookup_draft(NULL, 10, 2, 4, draft) == 0);
    CHECK(lfm_prompt_lookup_draft(seq, 10, 0, 4, draft) == 0);

    /* Default 5-gram + 6-token draft window */
    int32_t seq5[] = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 99, 1, 2, 3, 4, 5 };
    k = lfm_prompt_lookup_draft(seq5, 17, 5, 6, draft);
    CHECK(k == 6);
    CHECK(draft[0] == 6 && draft[1] == 7 && draft[2] == 8 && draft[3] == 9 && draft[4] == 10 && draft[5] == 11);
}

static void test_mtp_api_defaults(void) {
    CHECK(lfm_mtp_default_draft(&M) == 0);
    CHECK(lfm_mtp_default_draft(NULL) == 0);
    lfm_engine *e = lfm_engine_new(&M, 1, 64, 0);
    lfm_session *s = lfm_session_new(e, 64);
    CHECK(e != NULL && s != NULL);
    lfm_session_set_mtp(s, 1);
    CHECK(lfm_session_has_mtp(s) == 0);
    int32_t draft[4] = { 0 };
    CHECK(lfm_mtp_draft(s, 1, 2, 0.5f, draft) == 0);
    lfm_mtp_on_accept(s, draft, 1);
    lfm_session_free(s);
    lfm_engine_free(e);
}

static void test_forward_spec_logits(void) {
    lfm_engine *e = lfm_engine_new(&M, 1, 64, 0);
    lfm_session *s_seq = lfm_session_new(e, 128);
    lfm_session *s_spec = lfm_session_new(e, 128);

    int32_t prompt[] = { 15, 27, 42, 88, 105, 120 };
    int n_prompt = sizeof(prompt) / sizeof(prompt[0]);

    float lg_seq[n_prompt][V];
    float lg_spec[n_prompt][V];

    /* Sequential execution: 1 token at a time */
    for (int t = 0; t < n_prompt; t++) {
        CHECK(lfm_forward(s_seq, &prompt[t], 1, lg_seq[t]) == 0);
    }

    /* Batched execution with lfm_forward_spec */
    CHECK(lfm_forward_spec(s_spec, prompt, n_prompt, (float *)lg_spec, NULL) == 0);

    /* Verify bit-exact equivalence for all tokens */
    for (int t = 0; t < n_prompt; t++) {
        int diff = memcmp(lg_seq[t], lg_spec[t], sizeof(float) * V);
        CHECK_MSG(diff == 0, "token %d logits differ between sequential and batched forward", t);
    }

    lfm_session_free(s_seq);
    lfm_session_free(s_spec);
    lfm_engine_free(e);
}

static void test_rollback_conv_exactness(void) {
    lfm_engine *e = lfm_engine_new(&M, 1, 64, 0);
    lfm_session *s_clean = lfm_session_new(e, 128);
    lfm_session *s_rolled = lfm_session_new(e, 128);

    int32_t prefix[] = { 10, 20, 30 };
    int32_t draft[] = { 40, 50, 60 };
    size_t conv_bytes = lfm_session_conv_bytes(s_clean);
    float *conv_snaps = malloc(conv_bytes * 3);

    /* Clean session: feeds prefix + only draft[0] (20 -> 40) */
    CHECK(lfm_forward(s_clean, prefix, 3, NULL) == 0);
    CHECK(lfm_forward(s_clean, &draft[0], 1, NULL) == 0);

    /* Rolled session: feeds prefix, then drafts all 3 [40, 50, 60] with snapshots */
    CHECK(lfm_forward(s_rolled, prefix, 3, NULL) == 0);
    CHECK(lfm_forward_spec(s_rolled, draft, 3, NULL, conv_snaps) == 0);

    /* Now rollback s_rolled to prefix + draft[0] (target_pos = 4) */
    lfm_session_rollback(s_rolled, 4, conv_snaps + 0 * (conv_bytes / sizeof(float)));

    /* Verify session positions match */
    CHECK(lfm_session_pos(s_clean) == lfm_session_pos(s_rolled));

    /* Next token forward on both must produce bit-exact identical logits */
    int32_t next_tok = 99;
    float lg_clean[V], lg_rolled[V];
    CHECK(lfm_forward(s_clean, &next_tok, 1, lg_clean) == 0);
    CHECK(lfm_forward(s_rolled, &next_tok, 1, lg_rolled) == 0);

    int diff = memcmp(lg_clean, lg_rolled, sizeof(float) * V);
    CHECK_MSG(diff == 0, "logits differ after session rollback vs clean forward");

    free(conv_snaps);
    lfm_session_free(s_clean);
    lfm_session_free(s_rolled);
    lfm_engine_free(e);
}

static void test_spec_greedy_generation(void) {
    lfm_engine *e = lfm_engine_new(&M, 1, 64, 0);
    lfm_session *s_ref = lfm_session_new(e, 128);
    lfm_session *s_spec = lfm_session_new(e, 128);

    /* Repetitive prompt so prompt lookup will trigger drafts */
    int32_t prompt[] = { 10, 20, 30, 40, 50, 10, 20, 30, 40, 50 };
    int n_prompt = 10;
    const int gen_len = 24;

    /* 1. Sequential reference greedy generation */
    int32_t ref_tokens[32];
    float lg[V];
    CHECK(lfm_forward(s_ref, prompt, n_prompt, lg) == 0);
    lfm_sampler sp_ref;
    lfm_sampler_init(&sp_ref, 0.0f, 0, 0.0f, 0.0f, 1.0f, 0, 0);

    for (int g = 0; g < gen_len; g++) {
        ref_tokens[g] = lfm_sample(&sp_ref, lg, V);
        if (g + 1 < gen_len) {
            CHECK(lfm_forward(s_ref, &ref_tokens[g], 1, lg) == 0);
        }
    }

    /* 2. Speculative greedy generation with prompt lookup */
    int32_t spec_tokens[32];
    int32_t history[128];
    memcpy(history, prompt, sizeof(prompt));
    int hist_len = n_prompt;

    CHECK(lfm_forward(s_spec, prompt, n_prompt, lg) == 0);
    lfm_sampler sp_spec;
    lfm_sampler_init(&sp_spec, 0.0f, 0, 0.0f, 0.0f, 1.0f, 0, 0);

    size_t conv_bytes = lfm_session_conv_bytes(s_spec);
    const int max_draft = 3;
    float *spec_lg = malloc(sizeof(float) * (size_t)V * (max_draft + 1));
    float *conv_snaps = malloc(conv_bytes * (max_draft + 1));

    int g = 0;
    while (g < gen_len) {
        int32_t x0 = lfm_sample(&sp_spec, lg, V);
        spec_tokens[g++] = x0;
        history[hist_len++] = x0;
        if (g >= gen_len) break;

        int32_t drafts[8];
        int K = lfm_prompt_lookup_draft(history, hist_len, 2, max_draft, drafts);
        if (K == 0) {
            CHECK(lfm_forward(s_spec, &x0, 1, lg) == 0);
            continue;
        }

        /* Forward batch: [x0, drafts[0] ... drafts[K-1]] */
        int32_t batch[16];
        batch[0] = x0;
        for (int k = 0; k < K; k++) batch[k + 1] = drafts[k];
        int batch_n = K + 1;
        int pos_before = lfm_session_pos(s_spec);

        CHECK(lfm_forward_spec(s_spec, batch, batch_n, spec_lg, conv_snaps) == 0);

        int accepted = 0;
        for (int i = 0; i < K; i++) {
            float *cur_lg = spec_lg + (size_t)i * V;
            int32_t pred = lfm_sample(&sp_spec, cur_lg, V);
            if (pred == drafts[i]) {
                accepted++;
                spec_tokens[g++] = pred;
                history[hist_len++] = pred;
                if (g >= gen_len) break;
            } else {
                /* Rollback to after accepted tokens */
                int last_idx = accepted; /* index in batch */
                lfm_session_rollback(s_spec, pos_before + last_idx + 1,
                                     conv_snaps + (size_t)last_idx * (conv_bytes / sizeof(float)));
                memcpy(lg, cur_lg, sizeof(float) * V);
                break;
            }
        }
        if (accepted == K) {
            memcpy(lg, spec_lg + (size_t)K * V, sizeof(float) * V);
        }
    }

    /* Verify bit-exact identical token output across all gen_len tokens */
    for (int i = 0; i < gen_len; i++) {
        CHECK_MSG(ref_tokens[i] == spec_tokens[i],
                  "token %d differs: ref=%d, spec=%d", i, ref_tokens[i], spec_tokens[i]);
    }

    free(spec_lg);
    free(conv_snaps);
    lfm_session_free(s_ref);
    lfm_session_free(s_spec);
    lfm_engine_free(e);
}

int main(void) {
    mkdir("build", 0777);
    char err[256]; synth_spec sp = synth_spec_tiny();
    if (synth_write(PATH, &sp, err, sizeof err) || lfm_model_open(&M, PATH, err, sizeof err)) {
        fprintf(stderr, "setup: %s\n", err);
        return 1;
    }
    test_prompt_lookup();
    test_mtp_api_defaults();
    test_forward_spec_logits();
    test_rollback_conv_exactness();
    test_spec_greedy_generation();
    lfm_model_close(&M);
    remove(PATH);
    DONE("test_spec");
}
