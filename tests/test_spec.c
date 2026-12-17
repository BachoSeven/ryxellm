/* Unit test for speculative decoding:
 * 1. Prompt-lookup (n-gram) drafter invariants
 * 2. xellm_forward_spec multi-token logits bit-exactness vs sequential xellm_forward
 * 3. Exact session rollback bit-exactness vs clean forward
 * 4. Full greedy speculative decode bit-exactness vs sequential generation */
#include "engine.h"
#include "engine_int.h"
#include "dspark.h"
#include "synth.h"
#include "check.h"
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static xellm_model M;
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
    int k = xellm_prompt_lookup_draft(seq, n, 2, 4, draft);
    CHECK(k == 4);
    CHECK(draft[0] == 40);
    CHECK(draft[1] == 60);
    CHECK(draft[2] == 20);
    CHECK(draft[3] == 30);

    /* 3-gram: suffix [60, 20, 30] not seen earlier */
    k = xellm_prompt_lookup_draft(seq, n, 3, 4, draft);
    CHECK(k == 0);

    /* Suffix [20, 30, 40] in earlier sequence */
    int32_t seq2[] = { 10, 20, 30, 40, 77, 88, 99, 20, 30, 40 };
    k = xellm_prompt_lookup_draft(seq2, 10, 3, 3, draft);
    CHECK(k == 3);
    CHECK(draft[0] == 77);
    CHECK(draft[1] == 88);
    CHECK(draft[2] == 99);

    /* Edge cases: n < ngram + 1, negative ngram, null pointers */
    CHECK(xellm_prompt_lookup_draft(seq, 2, 2, 4, draft) == 0);
    CHECK(xellm_prompt_lookup_draft(seq, 0, 2, 4, draft) == 0);
    CHECK(xellm_prompt_lookup_draft(NULL, 10, 2, 4, draft) == 0);
    CHECK(xellm_prompt_lookup_draft(seq, 10, 0, 4, draft) == 0);

    /* Default 5-gram + 6-token draft window */
    int32_t seq5[] = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 99, 1, 2, 3, 4, 5 };
    k = xellm_prompt_lookup_draft(seq5, 17, 5, 6, draft);
    CHECK(k == 6);
    CHECK(draft[0] == 6 && draft[1] == 7 && draft[2] == 8 && draft[3] == 9 && draft[4] == 10 && draft[5] == 11);
}

static void test_mtp_api_defaults(void) {
    CHECK(xellm_mtp_default_draft(&M) == 0);
    CHECK(xellm_mtp_default_draft(NULL) == 0);
    xellm_engine *e = xellm_engine_new(&M, 1, 64, 0);
    xellm_session *s = xellm_session_new(e, 64);
    CHECK(e != NULL && s != NULL);
    xellm_session_set_mtp(s, 1);
    CHECK(xellm_session_has_mtp(s) == 0);
    int32_t draft[4] = { 0 };
    CHECK(xellm_mtp_draft(s, 1, 2, 0.5f, draft) == 0);
    xellm_mtp_on_accept(s, draft, 1);
    xellm_session_free(s);
    xellm_engine_free(e);
}

static void test_forward_spec_logits(void) {
    xellm_engine *e = xellm_engine_new(&M, 1, 64, 0);
    xellm_session *s_seq = xellm_session_new(e, 128);
    xellm_session *s_spec = xellm_session_new(e, 128);

    int32_t prompt[] = { 15, 27, 42, 88, 105, 120 };
    int n_prompt = sizeof(prompt) / sizeof(prompt[0]);

    float lg_seq[n_prompt][V];
    float lg_spec[n_prompt][V];

    /* Sequential execution: 1 token at a time */
    for (int t = 0; t < n_prompt; t++) {
        CHECK(xellm_forward(s_seq, &prompt[t], 1, lg_seq[t]) == 0);
    }

    /* Batched execution with xellm_forward_spec */
    CHECK(xellm_forward_spec(s_spec, prompt, n_prompt, (float *)lg_spec, NULL) == 0);

    /* Verify bit-exact equivalence for all tokens */
    for (int t = 0; t < n_prompt; t++) {
        int diff = memcmp(lg_seq[t], lg_spec[t], sizeof(float) * V);
        CHECK_MSG(diff == 0, "token %d logits differ between sequential and batched forward", t);
    }

    xellm_session_free(s_seq);
    xellm_session_free(s_spec);
    xellm_engine_free(e);
}

static void test_rollback_conv_exactness(void) {
    xellm_engine *e = xellm_engine_new(&M, 1, 64, 0);
    xellm_session *s_clean = xellm_session_new(e, 128);
    xellm_session *s_rolled = xellm_session_new(e, 128);

    int32_t prefix[] = { 10, 20, 30 };
    int32_t draft[] = { 40, 50, 60 };
    size_t conv_bytes = xellm_session_conv_bytes(s_clean);
    float *conv_snaps = malloc(conv_bytes * 3);

    /* Clean session: feeds prefix + only draft[0] (20 -> 40) */
    CHECK(xellm_forward(s_clean, prefix, 3, NULL) == 0);
    CHECK(xellm_forward(s_clean, &draft[0], 1, NULL) == 0);

    /* Rolled session: feeds prefix, then drafts all 3 [40, 50, 60] with snapshots */
    CHECK(xellm_forward(s_rolled, prefix, 3, NULL) == 0);
    CHECK(xellm_forward_spec(s_rolled, draft, 3, NULL, conv_snaps) == 0);

    /* Now rollback s_rolled to prefix + draft[0] (target_pos = 4) */
    xellm_session_rollback(s_rolled, 4, conv_snaps + 0 * (conv_bytes / sizeof(float)));

    /* Verify session positions match */
    CHECK(xellm_session_pos(s_clean) == xellm_session_pos(s_rolled));

    /* Next token forward on both must produce bit-exact identical logits */
    int32_t next_tok = 99;
    float lg_clean[V], lg_rolled[V];
    CHECK(xellm_forward(s_clean, &next_tok, 1, lg_clean) == 0);
    CHECK(xellm_forward(s_rolled, &next_tok, 1, lg_rolled) == 0);

    int diff = memcmp(lg_clean, lg_rolled, sizeof(float) * V);
    CHECK_MSG(diff == 0, "logits differ after session rollback vs clean forward");

    free(conv_snaps);
    xellm_session_free(s_clean);
    xellm_session_free(s_rolled);
    xellm_engine_free(e);
}

static void test_spec_greedy_generation(void) {
    xellm_engine *e = xellm_engine_new(&M, 1, 64, 0);
    xellm_session *s_ref = xellm_session_new(e, 128);
    xellm_session *s_spec = xellm_session_new(e, 128);

    /* Repetitive prompt so prompt lookup will trigger drafts */
    int32_t prompt[] = { 10, 20, 30, 40, 50, 10, 20, 30, 40, 50 };
    int n_prompt = 10;
    const int gen_len = 24;

    /* 1. Sequential reference greedy generation */
    int32_t ref_tokens[32];
    float lg[V];
    CHECK(xellm_forward(s_ref, prompt, n_prompt, lg) == 0);
    xellm_sampler sp_ref;
    xellm_sampler_init(&sp_ref, 0.0f, 0, 0.0f, 0.0f, 1.0f, 0, 0);

    for (int g = 0; g < gen_len; g++) {
        ref_tokens[g] = xellm_sample(&sp_ref, lg, V);
        if (g + 1 < gen_len) {
            CHECK(xellm_forward(s_ref, &ref_tokens[g], 1, lg) == 0);
        }
    }

    /* 2. Speculative greedy generation with prompt lookup */
    int32_t spec_tokens[32];
    int32_t history[128];
    memcpy(history, prompt, sizeof(prompt));
    int hist_len = n_prompt;

    CHECK(xellm_forward(s_spec, prompt, n_prompt, lg) == 0);
    xellm_sampler sp_spec;
    xellm_sampler_init(&sp_spec, 0.0f, 0, 0.0f, 0.0f, 1.0f, 0, 0);

    size_t conv_bytes = xellm_session_conv_bytes(s_spec);
    const int max_draft = 3;
    float *spec_lg = malloc(sizeof(float) * (size_t)V * (max_draft + 1));
    float *conv_snaps = malloc(conv_bytes * (max_draft + 1));

    int g = 0;
    while (g < gen_len) {
        int32_t x0 = xellm_sample(&sp_spec, lg, V);
        spec_tokens[g++] = x0;
        history[hist_len++] = x0;
        if (g >= gen_len) break;

        int32_t drafts[8];
        int K = xellm_prompt_lookup_draft(history, hist_len, 2, max_draft, drafts);
        if (K == 0) {
            CHECK(xellm_forward(s_spec, &x0, 1, lg) == 0);
            continue;
        }

        /* Forward batch: [x0, drafts[0] ... drafts[K-1]] */
        int32_t batch[16];
        batch[0] = x0;
        for (int k = 0; k < K; k++) batch[k + 1] = drafts[k];
        int batch_n = K + 1;
        int pos_before = xellm_session_pos(s_spec);

        CHECK(xellm_forward_spec(s_spec, batch, batch_n, spec_lg, conv_snaps) == 0);

        int accepted = 0;
        for (int i = 0; i < K; i++) {
            float *cur_lg = spec_lg + (size_t)i * V;
            int32_t pred = xellm_sample(&sp_spec, cur_lg, V);
            if (pred == drafts[i]) {
                accepted++;
                spec_tokens[g++] = pred;
                history[hist_len++] = pred;
                if (g >= gen_len) break;
            } else {
                /* Rollback to after accepted tokens */
                int last_idx = accepted; /* index in batch */
                xellm_session_rollback(s_spec, pos_before + last_idx + 1,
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
    xellm_session_free(s_ref);
    xellm_session_free(s_spec);
    xellm_engine_free(e);
}

/* ---------- DSpark synthetic GGUF writer + tests ---------- */

static void wr_u32(FILE *f, uint32_t v) { fwrite(&v, 4, 1, f); }
static void wr_u64(FILE *f, uint64_t v) { fwrite(&v, 8, 1, f); }
static void wr_f32(FILE *f, float v) { fwrite(&v, 4, 1, f); }
static void wr_str(FILE *f, const char *s) {
    uint64_t n = strlen(s);
    wr_u64(f, n);
    fwrite(s, 1, (size_t)n, f);
}
static void wr_kv_str(FILE *f, const char *k, const char *v) {
    wr_str(f, k); wr_u32(f, 8); wr_str(f, v);
}
static void wr_kv_u32(FILE *f, const char *k, uint32_t v) {
    wr_str(f, k); wr_u32(f, 4); wr_u32(f, v);
}
static void wr_kv_f32(FILE *f, const char *k, float v) {
    wr_str(f, k); wr_u32(f, 6); wr_f32(f, v);
}
static void wr_kv_bool(FILE *f, const char *k, uint8_t v) {
    wr_str(f, k); wr_u32(f, 7); fwrite(&v, 1, 1, f);
}
static void wr_kv_i32_arr(FILE *f, const char *k, const int32_t *a, uint64_t n) {
    wr_str(f, k); wr_u32(f, 9); wr_u32(f, 5); wr_u64(f, n);
    for (uint64_t i = 0; i < n; i++) fwrite(&a[i], 4, 1, f);
}
static void wr_kv_bool_arr(FILE *f, const char *k, const uint8_t *a, uint64_t n) {
    wr_str(f, k); wr_u32(f, 9); wr_u32(f, 7); wr_u64(f, n);
    fwrite(a, 1, (size_t)n, f);
}

typedef struct {
    char name[96];
    int nd;
    int64_t ne[2];
    size_t nfloats;
    uint64_t off;
} dspark_tinfo;

static int write_synth_dspark_gguf_tl(const char *path, int E, int FF, int H, int KV, int D,
                                      int n_layer, int blk_sz, int n_vocab, int rank,
                                      int tl0, int tl1) {
    FILE *f = fopen(path, "wb");
    if (!f) return -1;

    dspark_tinfo ts[64];
    int nt = 0;
    uint64_t off = 0;
    #define ADD_T(nm, ndims, d0, d1) do { \
        snprintf(ts[nt].name, sizeof(ts[nt].name), "%s", (nm)); \
        ts[nt].nd = (ndims); ts[nt].ne[0] = (d0); ts[nt].ne[1] = (d1); \
        ts[nt].nfloats = (size_t)(d0) * (size_t)((ndims) == 2 ? (d1) : 1); \
        ts[nt].off = off; \
        off += ((ts[nt].nfloats * 4 + 31) / 32) * 32; \
        nt++; \
    } while (0)

    ADD_T("token_embd_norm.weight", 1, E, 1);
    ADD_T("mask_embd.weight", 2, E, blk_sz - 1);
    ADD_T("output_norm.weight", 1, E, 1);
    ADD_T("markov_ctx_mix.weight", 1, 2, 1);
    ADD_T("markov_ctx_norm.weight", 1, E, 1);
    ADD_T("joint_proj.weight", 2, 2 * E + 2 * rank, 3 * rank);
    ADD_T("joint_proj.bias", 1, 3 * rank, 1);
    ADD_T("markov_w1.weight", 2, rank, n_vocab);
    ADD_T("markov_w2.weight", 2, rank, n_vocab);
    ADD_T("markov_w2.bias", 1, n_vocab, 1);

    for (int l = 0; l < n_layer; l++) {
        char nm[96];
        snprintf(nm, sizeof(nm), "blk.%d.attn_norm.weight", l); ADD_T(nm, 1, E, 1);
        snprintf(nm, sizeof(nm), "blk.%d.attn_q_norm.weight", l); ADD_T(nm, 1, D, 1);
        snprintf(nm, sizeof(nm), "blk.%d.attn_k_norm.weight", l); ADD_T(nm, 1, D, 1);
        snprintf(nm, sizeof(nm), "blk.%d.ffn_norm.weight", l); ADD_T(nm, 1, E, 1);
        snprintf(nm, sizeof(nm), "blk.%d.ctx_mix.weight", l); ADD_T(nm, 1, 2, 1);
        snprintf(nm, sizeof(nm), "blk.%d.ctx_norm.weight", l); ADD_T(nm, 1, E, 1);
        snprintf(nm, sizeof(nm), "blk.%d.attn_k_ctx_norm.weight", l); ADD_T(nm, 1, D, 1);
        snprintf(nm, sizeof(nm), "blk.%d.attn_q.weight", l); ADD_T(nm, 2, E, H * D);
        snprintf(nm, sizeof(nm), "blk.%d.attn_k.weight", l); ADD_T(nm, 2, E, KV * D);
        snprintf(nm, sizeof(nm), "blk.%d.attn_v.weight", l); ADD_T(nm, 2, E, KV * D);
        snprintf(nm, sizeof(nm), "blk.%d.attn_output.weight", l); ADD_T(nm, 2, H * D, E);
        snprintf(nm, sizeof(nm), "blk.%d.attn_k_ctx.weight", l); ADD_T(nm, 2, E, KV * D);
        snprintf(nm, sizeof(nm), "blk.%d.attn_v_ctx.weight", l); ADD_T(nm, 2, E, KV * D);
        snprintf(nm, sizeof(nm), "blk.%d.ffn_gate.weight", l); ADD_T(nm, 2, E, FF);
        snprintf(nm, sizeof(nm), "blk.%d.ffn_up.weight", l); ADD_T(nm, 2, E, FF);
        snprintf(nm, sizeof(nm), "blk.%d.ffn_down.weight", l); ADD_T(nm, 2, FF, E);
    }
    #undef ADD_T

    fwrite("GGUF", 1, 4, f);
    wr_u32(f, 3);
    wr_u64(f, (uint64_t)nt);
    wr_u64(f, 18);

    wr_kv_str(f, "general.architecture", "dflash");
    wr_kv_u32(f, "dflash.block_count", (uint32_t)n_layer);
    wr_kv_u32(f, "dflash.embedding_length", (uint32_t)E);
    wr_kv_u32(f, "dflash.feed_forward_length", (uint32_t)FF);
    wr_kv_u32(f, "dflash.attention.head_count", (uint32_t)H);
    wr_kv_u32(f, "dflash.attention.head_count_kv", (uint32_t)KV);
    wr_kv_u32(f, "dflash.attention.key_length", (uint32_t)D);
    wr_kv_u32(f, "dflash.attention.value_length", (uint32_t)D);
    wr_kv_u32(f, "dflash.rope.dimension_count", (uint32_t)D);
    wr_kv_f32(f, "dflash.rope.freq_base", 1000000.0f);
    wr_kv_f32(f, "dflash.attention.layer_norm_rms_epsilon", 1e-6f);
    wr_kv_u32(f, "dflash.attention.sliding_window", 16);
    uint8_t swa_pat[2] = { 1, 0 };
    wr_kv_bool_arr(f, "dflash.attention.sliding_window_pattern", swa_pat, 2);
    wr_kv_f32(f, "dflash.final_logit_softcapping", 30.0f);
    wr_kv_u32(f, "dflash.block_size", (uint32_t)blk_sz);
    int32_t tl[2] = { tl0, tl1 };
    wr_kv_i32_arr(f, "dflash.target_layers", tl, 2);
    wr_kv_bool(f, "dflash.sample_from_anchor", 0);
    wr_kv_bool(f, "dflash.has_markov_context", 1);

    for (int i = 0; i < nt; i++) {
        wr_str(f, ts[i].name);
        wr_u32(f, (uint32_t)ts[i].nd);
        wr_u64(f, (uint64_t)ts[i].ne[0]);
        if (ts[i].nd == 2) wr_u64(f, (uint64_t)ts[i].ne[1]);
        wr_u32(f, 0); /* GT_F32 */
        wr_u64(f, ts[i].off);
    }

    long pos = ftell(f);
    long pad = ((pos + 31) / 32) * 32 - pos;
    for (long p = 0; p < pad; p++) fputc(0, f);

    uint32_t rng = 0x12345678u;
    for (int i = 0; i < nt; i++) {
        int is_norm = strstr(ts[i].name, "norm") != NULL || strstr(ts[i].name, "mix") != NULL;
        for (size_t k = 0; k < ts[i].nfloats; k++) {
            rng = rng * 1664525u + 1013904223u;
            float val = is_norm ? 1.0f : (((float)(rng >> 8) / 16777216.0f) - 0.5f) * 0.05f;
            wr_f32(f, val);
        }
        size_t rem = ((ts[i].nfloats * 4 + 31) / 32) * 32 - ts[i].nfloats * 4;
        for (size_t p = 0; p < rem; p++) fputc(0, f);
    }
    fclose(f);
    return 0;
}

static void test_dspark_real_gguf_load(void) {
    char err[256] = { 0 };
    CHECK(xellm_dspark_load("build/nonexistent-dspark.gguf", err, sizeof err) == NULL);
    CHECK(err[0] != '\0');

    const char *real_path = "/home/aziis98/.cache/huggingface/hub/models--unsloth--Inkling-2-Mini-GGUF/snapshots/8078d149286eec7193795413b9e0643da6d11fa1/dspark-Inkling-2-Mini-Q8_0.gguf";
    struct stat st;
    if (stat(real_path, &st) != 0) return;

    xellm_dspark_model *dm = xellm_dspark_load(real_path, err, sizeof err);
    CHECK_MSG(dm != NULL, "failed to load real DSpark GGUF: %s", err);
    if (!dm) return;
    CHECK(dm->n_layer == 3);
    CHECK(dm->n_embd == 2304);
    CHECK(dm->n_ff == 9216);
    CHECK(dm->n_head == 24);
    CHECK(dm->n_kv_head == 8);
    CHECK(dm->head_dim == 128);
    CHECK(dm->block_size == 8);
    CHECK(dm->n_target_layers == 4);
    CHECK(dm->target_layers[0] == 5 && dm->target_layers[1] == 23 &&
          dm->target_layers[2] == 41 && dm->target_layers[3] == 48);
    CHECK(dm->has_markov_context == 1);
    CHECK(dm->n_vocab == 200058);
    CHECK(dm->markov_rank == 256);

    xellm_dspark_state *ds = xellm_dspark_state_new(dm, 128);
    CHECK(ds != NULL);
    xellm_dspark_state_free(ds);
    xellm_dspark_free(dm);
}

static void test_dspark_synthetic_draft_and_rollback(void) {
    const char *dpath = "build/test-dspark.gguf";
    const int E = M.cfg.n_embd;
    CHECK(write_synth_dspark_gguf_tl(dpath, E, E * 2, 4, 2, E / 4, 2, 4, V, 16, 0, 1) == 0);

    char err[256] = { 0 };
    xellm_dspark_model *dm = xellm_dspark_load(dpath, err, sizeof err);
    CHECK_MSG(dm != NULL, "synth dspark load failed: %s", err);
    if (!dm) { remove(dpath); return; }

    xellm_engine *e = xellm_engine_new(&M, 2, 64, 0);
    xellm_session *s = xellm_session_new(e, 128);
    CHECK(xellm_session_attach_dspark(s, dm) == 0);
    CHECK(xellm_session_has_dspark(s) == 1);
    CHECK(xellm_dspark_default_draft(s) == 3);

    int32_t prefix[] = { 10, 20, 30 };
    float lg[V];
    CHECK(xellm_forward(s, prefix, 3, lg) == 0);

    /* Inject synthetic target hidden states for 3 committed tokens */
    float *feats = malloc((size_t)3 * 2 * (size_t)E * sizeof(float));
    for (int i = 0; i < 3 * 2 * E; i++) feats[i] = 0.01f * (float)((i % 17) - 8);
    CHECK(xellm_dspark_ingest_hidden(s, feats, 3, 0) == 0);

    int32_t drafts1[4] = { -1, -1, -1, -1 };
    int32_t drafts2[4] = { -1, -1, -1, -1 };
    int K1 = xellm_dspark_draft(s, 30, 3, drafts1);
    CHECK(K1 == 3);
    for (int i = 0; i < K1; i++) CHECK(drafts1[i] >= 0 && drafts1[i] < V);

    /* Determinism check */
    int K2 = xellm_dspark_draft(s, 30, 3, drafts2);
    CHECK(K2 == 3);
    CHECK(memcmp(drafts1, drafts2, sizeof(int32_t) * 3) == 0);

    /* Advance + rollback must restore identical draft tokens */
    int32_t extra[] = { 40, 50 };
    CHECK(xellm_forward(s, extra, 2, lg) == 0);
    CHECK(xellm_dspark_ingest_hidden(s, feats, 2, 3) == 0);
    xellm_session_rollback(s, 3, NULL);

    memset(drafts2, -1, sizeof(drafts2));
    K2 = xellm_dspark_draft(s, 30, 3, drafts2);
    CHECK(K2 == 3);
    CHECK(memcmp(drafts1, drafts2, sizeof(int32_t) * 3) == 0);

    free(feats);
    xellm_session_free(s);
    xellm_engine_free(e);
    xellm_dspark_free(dm);
    remove(dpath);
}

static void test_dspark_inkling2_loop_tapping(void) {
    const char *ipath = "build/test-ink-loop.gguf";
    const char *dpath = "build/test-dspark-ink.gguf";
    char err[256] = { 0 };
    CHECK(synth_write_inkling2(ipath, 42, 1, err, sizeof err) == 0);
    xellm_model mi;
    CHECK_MSG(xellm_model_open(&mi, ipath, err, sizeof err) == 0, "open inkling2_loop: %s", err);
    CHECK(mi.cfg.arch == ARCH_INKLING2_LOOP);

    const int E = mi.cfg.n_embd, V_ink = mi.cfg.n_vocab, NL = mi.cfg.n_layer;
    CHECK(write_synth_dspark_gguf_tl(dpath, E, E * 2, 4, 2, E / 4, 2, 4, V_ink, 16, 1, NL) == 0);
    xellm_dspark_model *dm = xellm_dspark_load(dpath, err, sizeof err);
    CHECK_MSG(dm != NULL, "dspark ink load: %s", err);

    xellm_engine *e = xellm_engine_new(&mi, 2, 64, 0);
    xellm_session *s = xellm_session_new(e, 128);
    CHECK(xellm_session_attach_dspark(s, dm) == 0);

    int32_t prefix[] = { 3, 7, 11 };
    float *lg = malloc((size_t)V_ink * sizeof(float));
    float *spec_lg = malloc((size_t)4 * V_ink * sizeof(float));
    CHECK(xellm_forward(s, prefix, 3, lg) == 0);
    CHECK(s->dspark->pos == 3);

    int32_t drafts[4] = { 0 };
    int K = xellm_dspark_draft(s, 11, 3, drafts);
    CHECK(K == 3);

    int32_t batch[4] = { 11, drafts[0], drafts[1], drafts[2] };
    CHECK(xellm_forward_spec(s, batch, 4, spec_lg, NULL) == 0);
    xellm_session_rollback(s, 5, NULL);
    xellm_dspark_on_accept(s, 2);
    CHECK(s->dspark->pos == 5);

    int32_t drafts2[4] = { 0 };
    CHECK(xellm_dspark_draft(s, drafts[0], 3, drafts2) == 3);

    free(lg);
    free(spec_lg);
    xellm_session_free(s);
    xellm_engine_free(e);
    xellm_dspark_free(dm);
    xellm_model_close(&mi);
    remove(dpath);
    remove(ipath);
}

static void test_dspark_anchor_no_double_norm(void) {
    const char *ipath = "build/test-ink-loop-dn.gguf";
    const char *dpath = "build/test-dspark-ink-dn.gguf";
    char err[256] = { 0 };
    CHECK(synth_write_inkling2(ipath, 42, 1, err, sizeof err) == 0);
    xellm_model mi;
    CHECK_MSG(xellm_model_open(&mi, ipath, err, sizeof err) == 0, "open inkling2_loop: %s", err);
    const int E = mi.cfg.n_embd, V_ink = mi.cfg.n_vocab, NL = mi.cfg.n_layer;
    CHECK(write_synth_dspark_gguf_tl(dpath, E, E * 2, 4, 2, E / 4, 2, 4, V_ink, 16, 1, NL) == 0);
    xellm_dspark_model *dm = xellm_dspark_load(dpath, err, sizeof err);
    CHECK_MSG(dm != NULL, "dspark ink load: %s", err);

    xellm_engine *e = xellm_engine_new(&mi, 2, 64, 0);
    xellm_session *s = xellm_session_new(e, 128);
    CHECK(xellm_session_attach_dspark(s, dm) == 0);

    int32_t prefix[] = { 3, 7, 11 };
    float *lg = malloc((size_t)V_ink * sizeof(float));
    CHECK(xellm_forward(s, prefix, 3, lg) == 0);

    float *non_unit_norm = malloc((size_t)E * sizeof(float));
    for (int i = 0; i < E; i++) non_unit_norm[i] = (i % 2 == 0) ? 3.5f : 0.25f;
    const float *orig_norm = mi.tok_embd_norm;

    mi.tok_embd_norm = non_unit_norm;
    int32_t drafts_with_tgt_norm[4] = { 0 };
    CHECK(xellm_dspark_draft(s, 11, 3, drafts_with_tgt_norm) == 3);
    float *logits_with_tgt_norm = malloc((size_t)3 * V_ink * sizeof(float));
    memcpy(logits_with_tgt_norm, s->dspark->base_logits, (size_t)3 * V_ink * sizeof(float));

    mi.tok_embd_norm = NULL;
    int32_t drafts_no_tgt_norm[4] = { 0 };
    CHECK(xellm_dspark_draft(s, 11, 3, drafts_no_tgt_norm) == 3);
    for (int i = 0; i < 3; i++)
        CHECK(drafts_with_tgt_norm[i] == drafts_no_tgt_norm[i]);
    for (int i = 0; i < 3 * V_ink; i++)
        CHECK(fabsf(logits_with_tgt_norm[i] - s->dspark->base_logits[i]) < 1e-6f);

    mi.tok_embd_norm = orig_norm;
    free(logits_with_tgt_norm);
    free(non_unit_norm);
    free(lg);
    xellm_session_free(s);
    xellm_engine_free(e);
    xellm_dspark_free(dm);
    xellm_model_close(&mi);
    remove(dpath);
    remove(ipath);
}

static void touch_file(const char *path) {
    FILE *f = fopen(path, "wb");
    CHECK(f != NULL);
    fclose(f);
}

static void test_find_spec_gguf(void) {
    const char *dir = "build/test_spec_autodisc";
    mkdir(dir, 0777);

    const char *files[] = {
        "build/test_spec_autodisc/Inkling-2-Mini-UD-Q4_K_XL.gguf",
        "build/test_spec_autodisc/dspark-OtherModel-Q8_0.gguf",
        "build/test_spec_autodisc/dspark-Inkling-2-Mini-BF16.gguf",
        "build/test_spec_autodisc/dspark-Inkling-2-Mini-Q8_0.gguf",
        "build/test_spec_autodisc/mtp-Other-Q8_0.gguf",
        "build/test_spec_autodisc/mtp-Gemma4-E2B-Q8_0.gguf",
        "build/test_spec_autodisc/Gemma4-E2B-Q4.gguf",
        "build/test_spec_autodisc/DSPARK-CaseTest-Q8_0.GGUF",
        "build/test_spec_autodisc/CaseTest-Q4.gguf",
        "build/test_spec_autodisc/LexTie-Q4.gguf",
        "build/test_spec_autodisc/dspark-LexTie-B.gguf",
        "build/test_spec_autodisc/dspark-LexTie-A.gguf",
    };
    for (size_t i = 0; i < sizeof(files) / sizeof(files[0]); i++) touch_file(files[i]);

    char out[512] = { 0 };
    CHECK(xellm_find_spec_gguf("build/test_spec_autodisc/Inkling-2-Mini-UD-Q4_K_XL.gguf",
                             "dspark-", out, sizeof out) == 0);
    CHECK(strcmp(out, "build/test_spec_autodisc/dspark-Inkling-2-Mini-Q8_0.gguf") == 0);

    CHECK(xellm_find_spec_gguf("build/test_spec_autodisc/Gemma4-E2B-Q4.gguf",
                             "mtp-", out, sizeof out) == 0);
    CHECK(strcmp(out, "build/test_spec_autodisc/mtp-Gemma4-E2B-Q8_0.gguf") == 0);

    CHECK(xellm_find_spec_gguf("build/test_spec_autodisc/CaseTest-Q4.gguf",
                             "dspark-", out, sizeof out) == 0);
    CHECK(strcmp(out, "build/test_spec_autodisc/DSPARK-CaseTest-Q8_0.GGUF") == 0);

    CHECK(xellm_find_spec_gguf("build/test_spec_autodisc/LexTie-Q4.gguf",
                             "dspark-", out, sizeof out) == 0);
    CHECK(strcmp(out, "build/test_spec_autodisc/dspark-LexTie-A.gguf") == 0);

    CHECK(xellm_find_spec_gguf("build/test_spec_autodisc/LexTie-Q4.gguf",
                             "nonexistent-", out, sizeof out) == -1);
    CHECK(xellm_find_spec_gguf("build/no_such_dir_xyz/Model.gguf",
                             "dspark-", out, sizeof out) == -1);

    for (size_t i = 0; i < sizeof(files) / sizeof(files[0]); i++) remove(files[i]);
    rmdir(dir);

    const char *real_model = "models/unsloth-inkling-2-mini-gguf/Inkling-2-Mini-UD-Q4_K_XL.gguf";
    if (access(real_model, R_OK) == 0) {
        CHECK(xellm_find_spec_gguf(real_model, "dspark-", out, sizeof out) == 0);
        CHECK(strcmp(out, "models/unsloth-inkling-2-mini-gguf/dspark-Inkling-2-Mini-Q8_0.gguf") == 0);
    }
}

static void test_resolve_spec_windows(void) {
    int n = 0, d = 0;

    xellm_resolve_spec_windows(0, 0, 0, &n, &d);
    CHECK(n == 4 && d == 4);

    xellm_resolve_spec_windows(1, 0, 0, &n, &d);
    CHECK(n == 4 && d == 4);

    xellm_resolve_spec_windows(2, 0, 0, &n, &d);
    CHECK(n == 4 && d == 4);

    xellm_resolve_spec_windows(3, 0, 0, &n, &d);
    CHECK(n == 6 && d == 4);

    xellm_resolve_spec_windows(4, 0, 0, &n, &d);
    CHECK(n == 8 && d == 6);

    xellm_resolve_spec_windows(7, 0, 0, &n, &d);
    CHECK(n == 14 && d == 10);

    xellm_resolve_spec_windows(7, 3, 8, &n, &d);
    CHECK(n == 3 && d == 8);

    xellm_resolve_spec_windows(12, 0, 0, &n, &d);
    CHECK(n == 24 && d == 15);

    xellm_resolve_spec_windows(0, 1, 20, &n, &d);
    CHECK(n == 2 && d == 15);
}

static void test_gpu_act_f16_conv_snaps_rollback(void) {
    /* head_dim=128 triggers GPU_ACT_F16 in run_chunk_default; verify conv_snaps are populated on GPU verify */
    const char *p128 = "build/test_spec_hd128.gguf";
    synth_spec sp = synth_spec_tiny();
    sp.n_layer = 4;
    sp.n_embd = 256;
    sp.n_ff = 512;
    sp.n_head = 2;
    sp.n_kv_head = 2; /* head_dim = 128 */
    char err[256];
    xellm_model m128;
    CHECK(synth_write(p128, &sp, err, sizeof err) == 0);
    CHECK(xellm_model_open(&m128, p128, err, sizeof err) == 0);

    xellm_engine *e = xellm_engine_new(&m128, 2, 16, 0);
    CHECK(e != NULL);
    xellm_engine_set_act_f16(e, 1);
    xellm_engine_set_gpu_min_n(e, 4);

    const int nv = m128.cfg.n_vocab;
    const int32_t pref[3] = { 1, 17, 42 };
    const int32_t spec5[5] = { 9, 23, 55, 77, 99 };
    const int32_t next_tok = 111;

    xellm_session *s_ref = xellm_session_new(e, 64);
    xellm_session *s_spec = xellm_session_new(e, 64);
    float *lg_ref = malloc(sizeof(float) * (size_t)nv);
    float *lg_spec = malloc(sizeof(float) * (size_t)nv * 5);
    size_t cb = xellm_session_conv_bytes(s_spec);
    CHECK(cb > 0);
    float *snaps = calloc(5, cb);
    CHECK(snaps != NULL);

    /* Reference: pref(3) + spec5[0..1] + next_tok */
    CHECK(xellm_forward(s_ref, pref, 3, NULL) == 0);
    CHECK(xellm_forward(s_ref, spec5, 2, NULL) == 0);
    CHECK(xellm_forward(s_ref, &next_tok, 1, lg_ref) == 0);

    /* Spec: pref(3) + xellm_forward_spec(spec5, 5, snaps) -> rollback to pos 5 (keep 2) -> next_tok */
    CHECK(xellm_forward(s_spec, pref, 3, NULL) == 0);
    CHECK(xellm_forward_spec(s_spec, spec5, 5, lg_spec, snaps) == 0);
    /* Verify conv_snaps[1] is non-zero (was actually populated, not skipped by GPU short_conv) */
    const float *snap1 = (const float *)((const char *)snaps + cb);
    float snap_norm = 0.0f;
    for (size_t i = 0; i < cb / sizeof(float); i++) snap_norm += snap1[i] * snap1[i];
    CHECK(snap_norm > 0.0f);

    xellm_session_rollback(s_spec, 5, snap1);
    CHECK(xellm_forward(s_spec, &next_tok, 1, lg_spec) == 0);

    double max_diff = 0.0;
    for (int i = 0; i < nv; i++) {
        double d = fabs((double)lg_ref[i] - (double)lg_spec[i]);
        if (d > max_diff) max_diff = d;
    }
    CHECK(max_diff < 0.05);

    free(snaps);
    free(lg_spec);
    free(lg_ref);
    xellm_session_free(s_spec);
    xellm_session_free(s_ref);
    xellm_engine_free(e);
    xellm_model_close(&m128);
    remove(p128);
}

int main(void) {
    mkdir("build", 0777);
    char err[256]; synth_spec sp = synth_spec_tiny();
    if (synth_write(PATH, &sp, err, sizeof err) || xellm_model_open(&M, PATH, err, sizeof err)) {
        fprintf(stderr, "setup: %s\n", err);
        return 1;
    }
    test_prompt_lookup();
    test_mtp_api_defaults();
    test_forward_spec_logits();
    test_rollback_conv_exactness();
    test_spec_greedy_generation();
    test_dspark_real_gguf_load();
    test_dspark_synthetic_draft_and_rollback();
    test_dspark_inkling2_loop_tapping();
    test_dspark_anchor_no_double_norm();
    test_find_spec_gguf();
    test_resolve_spec_windows();
    test_gpu_act_f16_conv_snaps_rollback();
    xellm_model_close(&M);
    remove(PATH);
    DONE("test_spec");
}
