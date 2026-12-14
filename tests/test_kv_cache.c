#define _POSIX_C_SOURCE 200809L
#include "kv_cache.h"
#include "kv_tq4.h"
#include "engine_int.h"
#include "synth.h"
#include "check.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static void rm_rf_cache(const char *dir) {
    char cmd[512];
    snprintf(cmd, sizeof(cmd), "rm -rf '%s'", dir);
    int rc = system(cmd);
    (void)rc;
}

static void test_parse_size(void) {
    uint64_t b = 0;
    CHECK(lfm_kv_cache_parse_size("0", &b) == 0 && b == 0);
    CHECK(lfm_kv_cache_parse_size("1024", &b) == 0 && b == 1024);
    CHECK(lfm_kv_cache_parse_size("512M", &b) == 0 && b == 512ull * 1024 * 1024);
    CHECK(lfm_kv_cache_parse_size("1G", &b) == 0 && b == 1024ull * 1024 * 1024);
    CHECK(lfm_kv_cache_parse_size("2.5G", &b) == 0 && b == (uint64_t)(2.5 * 1024.0 * 1024.0 * 1024.0));
    CHECK(lfm_kv_cache_parse_size("64KiB", &b) == 0 && b == 64ull * 1024);
    CHECK(lfm_kv_cache_parse_size("", &b) != 0);
    CHECK(lfm_kv_cache_parse_size("abc", &b) != 0);
    CHECK(lfm_kv_cache_parse_size("-1G", &b) != 0);
}

static void verify_model_roundtrip(const char *gguf_path, const char *cache_dir, int kv_tq4, const char *label) {
    lfm_model m;
    char err[256];
    CHECK_MSG(lfm_model_open(&m, gguf_path, err, sizeof(err)) == 0, "%s open: %s", label, err);

    lfm_engine_cfg cfg = lfm_engine_cfg_default();
    cfg.nthreads = 2;
    cfg.max_batch = 32;
    cfg.gpu_mode = 0;
    cfg.kv_f16 = kv_tq4 ? 0 : 1;
    cfg.kv_tq4 = kv_tq4;
    lfm_engine *e = lfm_engine_create(&m, &cfg);
    CHECK(e != NULL);

    const int V = m.cfg.n_vocab;
    const int n_prefix = 48;
    const int n_total = 64;
    int32_t toks[64];
    for (int i = 0; i < n_total; i++) toks[i] = (int32_t)((i * 131 + 7) % V);

    lfm_session *s_ref = lfm_session_new(e, 256);
    float *lg_ref = calloc((size_t)V, sizeof(float));
    float *lg_hit = calloc((size_t)V, sizeof(float));
    CHECK(s_ref && lg_ref && lg_hit);

    /* Fresh prefill reference */
    CHECK(lfm_forward(s_ref, toks, n_prefix, NULL) == 0);
    lfm_kv_cache *cache = lfm_kv_cache_open(&m, lfm_session_kv_fmt(s_ref), lfm_engine_kv_cache_flags(e), cache_dir, LFM_KV_CACHE_DEFAULT_MAX_BYTES);
    CHECK(cache != NULL);
    CHECK_MSG(lfm_kv_cache_save(cache, s_ref, toks, n_prefix) == 0, "%s save failed", label);
    CHECK(lfm_forward(s_ref, toks + n_prefix, n_total - n_prefix, lg_ref) == 0);

    /* Restore into a brand-new session and continue */
    lfm_session *s_hit = lfm_session_new(e, 256);
    CHECK(s_hit != NULL);
    int matched = lfm_kv_cache_restore(cache, s_hit, toks, n_total);
    CHECK_MSG(matched == n_prefix, "%s matched=%d expected %d", label, matched, n_prefix);
    CHECK(lfm_session_pos(s_hit) == n_prefix);
    CHECK(lfm_forward(s_hit, toks + matched, n_total - matched, lg_hit) == 0);

    CHECK_MSG(memcmp(lg_ref, lg_hit, (size_t)V * sizeof(float)) == 0,
              "%s bit-exact logit parity failed!", label);

    lfm_kv_cache_close(cache);
    free(lg_ref); free(lg_hit);
    lfm_session_free(s_ref);
    lfm_session_free(s_hit);
    lfm_engine_free(e);
    lfm_model_close(&m);
}

static void test_trie_sharing_and_format_isolation(const char *gguf_path, const char *cache_dir) {
    lfm_model m;
    char err[256];
    CHECK(lfm_model_open(&m, gguf_path, err, sizeof(err)) == 0);

    lfm_engine_cfg cfg = lfm_engine_cfg_default();
    cfg.nthreads = 2; cfg.max_batch = 32; cfg.gpu_mode = 0; cfg.kv_f16 = 1;
    lfm_engine *e = lfm_engine_create(&m, &cfg);
    lfm_session *s = lfm_session_new(e, 256);

    int32_t branch_a[72], branch_b[80];
    for (int i = 0; i < 40; i++) branch_a[i] = branch_b[i] = (i * 17 + 3) % m.cfg.n_vocab;
    for (int i = 40; i < 72; i++) branch_a[i] = (i * 31 + 5) % m.cfg.n_vocab;
    for (int i = 40; i < 80; i++) branch_b[i] = (i * 53 + 11) % m.cfg.n_vocab;

    lfm_kv_cache *cache = lfm_kv_cache_open(&m, LFM_KV_FMT_F16, lfm_engine_kv_cache_flags(e), cache_dir, LFM_KV_CACHE_DEFAULT_MAX_BYTES);
    CHECK(cache != NULL);

    /* Save common root [0..40) */
    CHECK(lfm_forward(s, branch_a, 40, NULL) == 0);
    CHECK(lfm_kv_cache_save(cache, s, branch_a, 40) == 0);

    /* Extend branch A [40..72) */
    CHECK(lfm_forward(s, branch_a + 40, 32, NULL) == 0);
    CHECK(lfm_kv_cache_save(cache, s, branch_a, 72) == 0);

    /* Restore root and extend branch B [40..80) */
    lfm_session_reset(s);
    CHECK(lfm_kv_cache_restore(cache, s, branch_b, 80) == 40);
    CHECK(lfm_forward(s, branch_b + 40, 40, NULL) == 0);
    CHECK(lfm_kv_cache_save(cache, s, branch_b, 80) == 0);

    uint32_t n_nodes = 0;
    uint64_t total_bytes = 0;
    CHECK(lfm_kv_cache_stats(cache, &n_nodes, &total_bytes) == 0);
    CHECK_MSG(n_nodes == 3, "expected 3 trie nodes (root + 2 branches), got %u", n_nodes);

    /* Both branches restore to full depth */
    lfm_session_reset(s);
    CHECK(lfm_kv_cache_restore(cache, s, branch_a, 72) == 72);
    lfm_session_reset(s);
    CHECK(lfm_kv_cache_restore(cache, s, branch_b, 80) == 80);

    /* Format isolation: TQ4 cache does NOT hit FP16 nodes */
    lfm_kv_cache *cache_tq4 = lfm_kv_cache_open(&m, LFM_KV_FMT_TQ4, lfm_engine_kv_cache_flags(e), cache_dir, LFM_KV_CACHE_DEFAULT_MAX_BYTES);
    lfm_engine_set_kv_tq4(e, 1);
    lfm_session *s_tq4 = lfm_session_new(e, 256);
    CHECK(lfm_kv_cache_restore(cache_tq4, s_tq4, branch_a, 72) == 0);

    lfm_kv_cache_close(cache_tq4);
    lfm_kv_cache_close(cache);
    lfm_session_free(s_tq4);
    lfm_session_free(s);
    lfm_engine_free(e);
    lfm_model_close(&m);
}

static void test_global_lru_eviction(const char *path_a, const char *path_b, const char *cache_dir) {
    lfm_model ma, mb;
    char err[256];
    CHECK(lfm_model_open(&ma, path_a, err, sizeof(err)) == 0);
    CHECK(lfm_model_open(&mb, path_b, err, sizeof(err)) == 0);

    lfm_engine_cfg cfg = lfm_engine_cfg_default();
    cfg.nthreads = 2; cfg.max_batch = 32; cfg.gpu_mode = 0; cfg.kv_f16 = 1;
    lfm_engine *ea = lfm_engine_create(&ma, &cfg);
    lfm_engine *eb = lfm_engine_create(&mb, &cfg);
    lfm_session *sa = lfm_session_new(ea, 256);
    lfm_session *sb = lfm_session_new(eb, 256);

    int32_t ta[48], tb[48];
    for (int i = 0; i < 48; i++) {
        ta[i] = (i * 11 + 1) % ma.cfg.n_vocab;
        tb[i] = (i * 13 + 2) % mb.cfg.n_vocab;
    }
    CHECK(lfm_forward(sa, ta, 48, NULL) == 0);
    CHECK(lfm_forward(sb, tb, 48, NULL) == 0);

    /* First measure size of model B's node */
    lfm_kv_cache *cb_probe = lfm_kv_cache_open(&mb, LFM_KV_FMT_F16, 0u, cache_dir, LFM_KV_CACHE_DEFAULT_MAX_BYTES);
    CHECK(lfm_kv_cache_save(cb_probe, sb, tb, 48) == 0);
    uint32_t nodes1 = 0; uint64_t bytes_b = 0;
    CHECK(lfm_kv_cache_stats(cb_probe, &nodes1, &bytes_b) == 0);
    CHECK(nodes1 == 1 && bytes_b > 0);
    lfm_kv_cache_close(cb_probe);
    rm_rf_cache(cache_dir);

    /* Now set tight cap = bytes_b + 1024 (enough for 1 model node, not both!) */
    uint64_t cap = bytes_b + 1024;
    lfm_kv_cache *ca = lfm_kv_cache_open(&ma, LFM_KV_FMT_F16, 0u, cache_dir, cap);
    lfm_kv_cache *cb = lfm_kv_cache_open(&mb, LFM_KV_FMT_F16, 0u, cache_dir, cap);
    CHECK(lfm_kv_cache_save(ca, sa, ta, 48) == 0);
    struct timespec ts = { .tv_sec = 0, .tv_nsec = 2000000L };
    nanosleep(&ts, NULL); /* ensure distinct last_used_ns */
    CHECK(lfm_kv_cache_save(cb, sb, tb, 48) == 0);

    uint32_t n_nodes = 0;
    uint64_t total_bytes = 0;
    CHECK(lfm_kv_cache_stats(cb, &n_nodes, &total_bytes) == 0);
    CHECK_MSG(total_bytes <= cap, "LRU cap violated: total=%llu > cap=%llu",
              (unsigned long long)total_bytes, (unsigned long long)cap);
    CHECK_MSG(n_nodes == 1, "expected 1 surviving node after eviction, got %u", n_nodes);

    /* Model A (older) was evicted; Model B (newer) survived */
    lfm_session_reset(sa);
    lfm_session_reset(sb);
    CHECK(lfm_kv_cache_restore(ca, sa, ta, 48) == 0);
    CHECK(lfm_kv_cache_restore(cb, sb, tb, 48) == 48);

    lfm_kv_cache_close(ca);
    lfm_kv_cache_close(cb);
    lfm_session_free(sa);
    lfm_session_free(sb);
    lfm_engine_free(ea);
    lfm_engine_free(eb);
    lfm_model_close(&ma);
    lfm_model_close(&mb);
}

static void test_qwen4_tq4_mtp_and_list_clear(const char *q4_path, const char *cache_dir) {
    char err[256];
    lfm_model m;
    CHECK_MSG(lfm_model_open(&m, q4_path, err, sizeof(err)) == 0, "open q4: %s", err);
    lfm_engine_cfg cfg = lfm_engine_cfg_default();
    cfg.nthreads = 2; cfg.gpu_mode = 0; cfg.kv_tq4 = 1;
    lfm_engine *e = lfm_engine_create(&m, &cfg);
    CHECK(e != NULL);

    lfm_session *s1 = lfm_session_new(e, 128);
    CHECK(s1 != NULL);
    lfm_session_set_mtp(s1, 1);
    lfm_kv_cache *c = lfm_kv_cache_open(&m, lfm_session_kv_fmt(s1), lfm_engine_kv_cache_flags(e), cache_dir, 64ULL * 1024ULL * 1024ULL);
    CHECK(c != NULL);

    int V = m.cfg.n_vocab;
    int32_t toks[40];
    for (int i = 0; i < 40; i++) toks[i] = (i * 11 + 3) % V;
    float *lg1 = malloc((size_t)V * sizeof(float));
    float *lg2 = malloc((size_t)V * sizeof(float));
    CHECK(lg1 && lg2);

    /* Prefill + MTP draft under TQ4 (regression test for kc_override + kv_eb == 1 crash) */
    CHECK(lfm_forward(s1, toks, 32, lg1) == 0);
    int32_t draft1[4] = {0};
    int nd1 = lfm_mtp_draft(s1, toks[31], 2, 0.0f, draft1);
    CHECK(nd1 >= 0);
    CHECK(lfm_kv_cache_save(c, s1, toks, 32) == 0);

    /* Verify list API reports the saved entry */
    lfm_kv_cache_entry_info *entries = NULL;
    uint32_t count = 0; uint64_t tbytes = 0;
    CHECK(lfm_kv_cache_list(cache_dir, &entries, &count, &tbytes) == 0);
    CHECK(count >= 1 && tbytes > 0);
    CHECK(entries && entries[0].kv_format == LFM_KV_FMT_TQ4);
    free(entries);

    /* Fresh session immediate restore + continued forward + MTP draft */
    lfm_session *s2 = lfm_session_new(e, 128);
    CHECK(s2 != NULL);
    lfm_session_set_mtp(s2, 1);
    CHECK(lfm_kv_cache_restore(c, s2, toks, 40) == 32);
    CHECK(lfm_forward(s1, toks + 32, 8, lg1) == 0);
    CHECK(lfm_forward(s2, toks + 32, 8, lg2) == 0);
    for (int i = 0; i < V; i++)
        CHECK_MSG(fabsf(lg1[i] - lg2[i]) < 1e-4f, "q4 tq4+mtp logit mismatch at %d", i);
    int32_t draft2[4] = {0};
    CHECK(lfm_mtp_draft(s2, toks[39], 2, 0.0f, draft2) >= 0);

    /* Clear cache and verify empty */
    uint32_t rem = 0; uint64_t freed = 0;
    CHECK(lfm_kv_cache_clear(cache_dir, &rem, &freed) == 0);
    CHECK(rem >= 1 && freed > 0);
    CHECK(lfm_kv_cache_list(cache_dir, &entries, &count, &tbytes) == 0);
    CHECK(count == 0 && tbytes == 0);
    free(entries);

    free(lg1); free(lg2);
    lfm_kv_cache_close(c);
    lfm_session_free(s1); lfm_session_free(s2);
    lfm_engine_free(e);
    lfm_model_close(&m);
}

static void test_radix_split_and_code_hash_invalidation(const char *lfm_path, const char *q4_path,
                                                        const char *cache_dir) {
    char err[256];
    /* 1. Verify stale manifest / wrong KV code hash auto-purges nodes on disk */
    lfm_model m;
    CHECK_MSG(lfm_model_open(&m, lfm_path, err, sizeof(err)) == 0, "open lfm: %s", err);
    lfm_engine_cfg cfg = lfm_engine_cfg_default();
    cfg.nthreads = 2; cfg.gpu_mode = 0;
    lfm_engine *e = lfm_engine_create(&m, &cfg);
    CHECK(e != NULL);
    lfm_session *s = lfm_session_new(e, 256);
    CHECK(s != NULL);
    lfm_kv_cache *c = lfm_kv_cache_open(&m, lfm_session_kv_fmt(s), lfm_engine_kv_cache_flags(e), cache_dir, 64ULL * 1024ULL * 1024ULL);
    CHECK(c != NULL);
    CHECK(lfm_kv_cache_code_hash() != 0);

    int V = m.cfg.n_vocab;
    int32_t branch_a[100], branch_b[100];
    for (int i = 0; i < 100; i++) branch_a[i] = (i * 7 + 5) % V;
    memcpy(branch_b, branch_a, sizeof(branch_b));
    /* Diverge at token 48 (> LFM ShortConv min_split = 32) */
    for (int i = 48; i < 100; i++) branch_b[i] = (i * 13 + 11) % V;

    float *lg_ref = malloc((size_t)V * sizeof(float));
    float *lg_a   = malloc((size_t)V * sizeof(float));
    float *lg_b   = malloc((size_t)V * sizeof(float));
    CHECK(lg_ref && lg_a && lg_b);

    /* Save [0..80) then child [80..100) on branch A */
    CHECK(lfm_forward(s, branch_a, 80, NULL) == 0);
    CHECK(lfm_kv_cache_save(c, s, branch_a, 80) == 0);
    CHECK(lfm_forward(s, branch_a + 80, 20, lg_ref) == 0);
    CHECK(lfm_kv_cache_save(c, s, branch_a, 100) == 0);

    /* Branch B arrives: split_hint should pinpoint exact divergence at 48 */
    lfm_session_reset(s);
    CHECK(lfm_kv_cache_restore(c, s, branch_b, 90) == 0);
    int split = lfm_kv_cache_split_hint(c, s, branch_b, 90, 0);
    CHECK_MSG(split == 48, "expected split_hint=48, got %d", split);
    CHECK(lfm_forward(s, branch_b, split, NULL) == 0);
    CHECK(lfm_kv_cache_save(c, s, branch_b, split) == 0);
    CHECK(lfm_forward(s, branch_b + split, 90 - split, lg_b) == 0);
    CHECK(lfm_kv_cache_save(c, s, branch_b, 90) == 0);

    /* Verify trie now has 4 non-overlapping nodes: [0..48), [48..80), [80..100), [48..90) */
    lfm_kv_cache_entry_info *ents = NULL;
    uint32_t cnt = 0; uint64_t tb = 0;
    CHECK(lfm_kv_cache_list(cache_dir, &ents, &cnt, &tb) == 0);
    CHECK_MSG(cnt == 4, "expected 4 radix nodes after split, got %u", cnt);
    int found_root48 = 0, found_a_mid = 0, found_a_leaf = 0, found_b_leaf = 0;
    uint64_t hash48 = 0, hash80 = 0;
    for (uint32_t i = 0; i < cnt; i++) {
        if (ents[i].pos_start == 0 && ents[i].pos_end == 48 && ents[i].parent_hash == 0) {
            found_root48 = 1; hash48 = ents[i].node_hash;
        }
    }
    for (uint32_t i = 0; i < cnt; i++) {
        if (ents[i].pos_start == 48 && ents[i].pos_end == 80 && ents[i].parent_hash == hash48) {
            found_a_mid = 1; hash80 = ents[i].node_hash;
        }
        if (ents[i].pos_start == 48 && ents[i].pos_end == 90 && ents[i].parent_hash == hash48) {
            found_b_leaf = 1;
        }
    }
    for (uint32_t i = 0; i < cnt; i++) {
        if (ents[i].pos_start == 80 && ents[i].pos_end == 100 && ents[i].parent_hash == hash80)
            found_a_leaf = 1;
    }
    CHECK(found_root48 && found_a_mid && found_a_leaf && found_b_leaf);
    free(ents);

    /* Restore branch A full chain [0..48)->[48..80)->[80..100) and verify exact logits on token 100 */
    lfm_session_reset(s);
    CHECK(lfm_kv_cache_restore(c, s, branch_a, 100) == 100);
    int32_t next_tok = 7 % V;
    CHECK(lfm_forward(s, &next_tok, 1, lg_a) == 0);
    lfm_session_reset(s);
    CHECK(lfm_forward(s, branch_a, 100, NULL) == 0);
    CHECK(lfm_forward(s, &next_tok, 1, lg_ref) == 0);
    for (int i = 0; i < V; i++)
        CHECK_MSG(fabsf(lg_a[i] - lg_ref[i]) < 1e-4f, "post-split branch A logit mismatch at %d", i);

    /* Verify stale index.bin with wrong code hash auto-purges nodes */
    char idx_path[512];
    snprintf(idx_path, sizeof(idx_path), "%s/index.bin", cache_dir);
    FILE *fp = fopen(idx_path, "r+b");
    CHECK(fp != NULL);
    uint64_t bad_hash = lfm_kv_cache_code_hash() ^ 0xdeadbeefULL;
    CHECK(fseek(fp, 24, SEEK_SET) == 0);
    CHECK(fwrite(&bad_hash, sizeof(bad_hash), 1, fp) == 1);
    fclose(fp);
    CHECK(lfm_kv_cache_list(cache_dir, &ents, &cnt, &tb) == 0);
    CHECK_MSG(cnt == 0 && tb == 0, "stale code hash should auto-purge cache (got cnt=%u)", cnt);
    free(ents);

    /* 2. Zero-recompute radix split directly inside restore() for pure-attention (1 SWA + 1 global, 0 recurrent state) */
    lfm_model mg;
    CHECK_MSG(lfm_model_open(&mg, lfm_path, err, sizeof(err)) == 0, "open lfm for attn-only: %s", err);
    int attn_l = -1;
    for (int l = 0; l < mg.cfg.n_layer; l++) {
        if (mg.cfg.kind[l] == L_ATTN) { attn_l = l; break; }
    }
    CHECK(attn_l >= 0);
    mg.layer[0] = mg.layer[attn_l];
    mg.layer[1] = mg.layer[attn_l];
    mg.cfg.n_layer = 2;
    mg.cfg.kind[0] = L_ATTN; mg.cfg.window[0] = 64;
    mg.cfg.kind[1] = L_ATTN; mg.cfg.window[1] = 0;
    mg.cfg.conv_k = 0;
    lfm_engine *eg = lfm_engine_create(&mg, &cfg);
    CHECK(eg != NULL);
    lfm_session *sg = lfm_session_new(eg, 128);
    CHECK(sg != NULL);
    lfm_kv_cache *cg = lfm_kv_cache_open(&mg, lfm_session_kv_fmt(sg), lfm_engine_kv_cache_flags(eg), cache_dir, 64ULL * 1024ULL * 1024ULL);
    CHECK(cg != NULL);

    int Vg = mg.cfg.n_vocab;
    int32_t ga[48], gb[40];
    for (int i = 0; i < 48; i++) ga[i] = (i * 5 + 3) % Vg;
    memcpy(gb, ga, 20 * sizeof(int32_t));
    for (int i = 20; i < 40; i++) gb[i] = (i * 9 + 1) % Vg;
    float *lgg_ref = malloc((size_t)Vg * sizeof(float));
    float *lgg_hit = malloc((size_t)Vg * sizeof(float));
    CHECK(lgg_ref && lgg_hit);

    CHECK(lfm_forward(sg, ga, 48, NULL) == 0);
    CHECK(lfm_kv_cache_save(cg, sg, ga, 48) == 0);

    /* Restore gb[0..40): pure-attention auto-splits [0..48) at 20 with ZERO recompute! */
    lfm_session_reset(sg);
    int ghit = lfm_kv_cache_restore(cg, sg, gb, 40);
    CHECK_MSG(ghit == 20, "expected pure-attn zero-recompute split hit=20, got %d", ghit);
    CHECK(lfm_forward(sg, gb + 20, 20, lgg_hit) == 0);
    lfm_session_reset(sg);
    CHECK(lfm_forward(sg, gb, 40, lgg_ref) == 0);
    for (int i = 0; i < Vg; i++)
        CHECK_MSG(fabsf(lgg_hit[i] - lgg_ref[i]) < 1e-4f, "attn-only split logit mismatch at %d", i);

    free(lgg_ref); free(lgg_hit);
    lfm_kv_cache_close(cg); lfm_session_free(sg); lfm_engine_free(eg);
    /* Restore original layers[0..1] pointer metadata? lfm_model_close only frees model-owned arrays, not layer clones. */
    mg.cfg.n_layer = 0;
    lfm_model_close(&mg);
    (void)q4_path;

    free(lg_ref); free(lg_a); free(lg_b);
    lfm_kv_cache_close(c); lfm_session_free(s); lfm_engine_free(e); lfm_model_close(&m);
}

static void test_precision_isolation_and_nan_guard(const char *lfm_path, const char *cache_dir) {
    lfm_model m;
    char err[256];
    CHECK_MSG(lfm_model_open(&m, lfm_path, err, sizeof(err)) == 0, "open lfm: %s", err);

    lfm_engine_cfg cfg_q8 = lfm_engine_cfg_default();
    cfg_q8.nthreads = 2; cfg_q8.max_batch = 32; cfg_q8.gpu_mode = 0; cfg_q8.kv_f16 = 1;
    cfg_q8.fp16 = 0; cfg_q8.act_f16 = 0; cfg_q8.act_f32 = 0;

    lfm_engine_cfg cfg_q8_alt = cfg_q8;
    cfg_q8_alt.nthreads = 1; cfg_q8_alt.max_batch = 16; /* non-precision settings share cache */

    lfm_engine_cfg cfg_f16a = cfg_q8; cfg_f16a.act_f16 = 1;
    lfm_engine_cfg cfg_f32a = cfg_q8; cfg_f32a.act_f32 = 1;
    lfm_engine_cfg cfg_fp16 = cfg_q8; cfg_fp16.fp16 = 1;

    lfm_engine *e_q8     = lfm_engine_create(&m, &cfg_q8);
    lfm_engine *e_q8_alt = lfm_engine_create(&m, &cfg_q8_alt);
    lfm_engine *e_f16a   = lfm_engine_create(&m, &cfg_f16a);
    lfm_engine *e_f32a   = lfm_engine_create(&m, &cfg_f32a);
    lfm_engine *e_fp16   = lfm_engine_create(&m, &cfg_fp16);
    CHECK(e_q8 && e_q8_alt && e_f16a && e_f32a && e_fp16);

    CHECK(lfm_engine_kv_cache_flags(e_q8) == lfm_engine_kv_cache_flags(e_q8_alt));
    CHECK(lfm_engine_kv_cache_flags(e_q8) != lfm_engine_kv_cache_flags(e_f16a));
    CHECK(lfm_engine_kv_cache_flags(e_q8) != lfm_engine_kv_cache_flags(e_f32a));
    CHECK(lfm_engine_kv_cache_flags(e_q8) != lfm_engine_kv_cache_flags(e_fp16));
    CHECK(lfm_engine_kv_cache_flags(e_f16a) != lfm_engine_kv_cache_flags(e_f32a));

    lfm_session *s_q8     = lfm_session_new(e_q8, 128);
    lfm_session *s_q8_alt = lfm_session_new(e_q8_alt, 128);
    lfm_session *s_f16a   = lfm_session_new(e_f16a, 128);
    lfm_session *s_f32a   = lfm_session_new(e_f32a, 128);
    lfm_session *s_fp16   = lfm_session_new(e_fp16, 128);
    CHECK(s_q8 && s_q8_alt && s_f16a && s_f32a && s_fp16);

    int32_t toks[48];
    for (int i = 0; i < 48; i++) toks[i] = (i * 19 + 5) % m.cfg.n_vocab;

    lfm_kv_cache *c_q8     = lfm_kv_cache_open(&m, lfm_session_kv_fmt(s_q8),     lfm_engine_kv_cache_flags(e_q8),     cache_dir, LFM_KV_CACHE_DEFAULT_MAX_BYTES);
    lfm_kv_cache *c_q8_alt = lfm_kv_cache_open(&m, lfm_session_kv_fmt(s_q8_alt), lfm_engine_kv_cache_flags(e_q8_alt), cache_dir, LFM_KV_CACHE_DEFAULT_MAX_BYTES);
    lfm_kv_cache *c_f16a   = lfm_kv_cache_open(&m, lfm_session_kv_fmt(s_f16a),   lfm_engine_kv_cache_flags(e_f16a),   cache_dir, LFM_KV_CACHE_DEFAULT_MAX_BYTES);
    lfm_kv_cache *c_f32a   = lfm_kv_cache_open(&m, lfm_session_kv_fmt(s_f32a),   lfm_engine_kv_cache_flags(e_f32a),   cache_dir, LFM_KV_CACHE_DEFAULT_MAX_BYTES);
    lfm_kv_cache *c_fp16   = lfm_kv_cache_open(&m, lfm_session_kv_fmt(s_fp16),   lfm_engine_kv_cache_flags(e_fp16),   cache_dir, LFM_KV_CACHE_DEFAULT_MAX_BYTES);
    CHECK(c_q8 && c_q8_alt && c_f16a && c_f32a && c_fp16);

    /* Save under q8 activation mode */
    CHECK(lfm_forward(s_q8, toks, 48, NULL) == 0);
    CHECK(lfm_kv_cache_save(c_q8, s_q8, toks, 48) == 0);

    /* Same precision with different nthreads/max_batch hits */
    CHECK(lfm_kv_cache_restore(c_q8_alt, s_q8_alt, toks, 48) == 48);

    /* Different precision modes miss */
    CHECK(lfm_kv_cache_restore(c_f16a, s_f16a, toks, 48) == 0);
    CHECK(lfm_kv_cache_restore(c_f32a, s_f32a, toks, 48) == 0);
    CHECK(lfm_kv_cache_restore(c_fp16, s_fp16, toks, 48) == 0);

    /* NaN/Inf guard: corrupt fp16 KV cache with NaN (0x7E00) and verify save fails without writing a node */
    uint32_t nodes_before = 0;
    uint64_t bytes_before = 0;
    CHECK(lfm_kv_cache_stats(c_f16a, &nodes_before, &bytes_before) == 0);
    CHECK(lfm_forward(s_f16a, toks, 48, NULL) == 0);
    uint16_t *k0 = (uint16_t *)s_f16a->k_cache[0];
    uint16_t saved_k0 = k0[0];
    k0[0] = 0x7E00u; /* fp16 NaN */
    CHECK(lfm_kv_cache_save(c_f16a, s_f16a, toks, 48) != 0);
    uint32_t nodes_after = 0;
    uint64_t bytes_after = 0;
    CHECK(lfm_kv_cache_stats(c_f16a, &nodes_after, &bytes_after) == 0);
    CHECK(nodes_after == nodes_before && bytes_after == bytes_before);

    /* Restore k0 and inject +Inf into recurrent conv state */
    k0[0] = saved_k0;
    if (s_f16a->conv && lfm_conv_state_bytes(s_f16a) > 0) {
        float saved_conv = s_f16a->conv[0];
        s_f16a->conv[0] = INFINITY;
        CHECK(lfm_kv_cache_save(c_f16a, s_f16a, toks, 48) != 0);
        CHECK(lfm_kv_cache_stats(c_f16a, &nodes_after, &bytes_after) == 0);
        CHECK(nodes_after == nodes_before && bytes_after == bytes_before);
        s_f16a->conv[0] = saved_conv;
    }

    /* Clean state saves normally */
    CHECK(lfm_kv_cache_save(c_f16a, s_f16a, toks, 48) == 0);
    CHECK(lfm_kv_cache_stats(c_f16a, &nodes_after, &bytes_after) == 0);
    CHECK(nodes_after == nodes_before + 1);

    lfm_kv_cache_close(c_q8); lfm_kv_cache_close(c_q8_alt);
    lfm_kv_cache_close(c_f16a); lfm_kv_cache_close(c_f32a); lfm_kv_cache_close(c_fp16);
    lfm_session_free(s_q8); lfm_session_free(s_q8_alt);
    lfm_session_free(s_f16a); lfm_session_free(s_f32a); lfm_session_free(s_fp16);
    lfm_engine_free(e_q8); lfm_engine_free(e_q8_alt);
    lfm_engine_free(e_f16a); lfm_engine_free(e_f32a); lfm_engine_free(e_fp16);
    lfm_model_close(&m);
}

int main(void) {
    mkdir("build", 0777);
    test_parse_size();

    const char *lfm_path = "build/test-kvcache-lfm.gguf";
    const char *q4_path  = "build/test-kvcache-q4.gguf";
    const char *ink_path = "build/test-kvcache-ink.gguf";
    const char *cache_dir = "build/test-kvcache-dir";
    rm_rf_cache(cache_dir);

    char err[256];
    synth_spec sp = synth_spec_tiny();
    sp.with_metadata = 1;
    CHECK_MSG(synth_write(lfm_path, &sp, err, sizeof(err)) == 0, "synth lfm: %s", err);
    CHECK_MSG(synth_write_qwen4exp(q4_path, 42, 32, err, sizeof(err)) == 0, "synth q4: %s", err);
    CHECK_MSG(synth_write_inkling2(ink_path, 77, 0, err, sizeof(err)) == 0, "synth ink: %s", err);

    verify_model_roundtrip(lfm_path, cache_dir, 0, "LFM-FP16");
    verify_model_roundtrip(lfm_path, cache_dir, 1, "LFM-TQ4");
    verify_model_roundtrip(q4_path,  cache_dir, 0, "Qwen4-FP16");
    verify_model_roundtrip(q4_path,  cache_dir, 1, "Qwen4-TQ4");
    verify_model_roundtrip(ink_path, cache_dir, 0, "Inkling2-FP16");

    rm_rf_cache(cache_dir);
    test_trie_sharing_and_format_isolation(lfm_path, cache_dir);

    rm_rf_cache(cache_dir);
    test_global_lru_eviction(lfm_path, q4_path, cache_dir);

    rm_rf_cache(cache_dir);
    test_qwen4_tq4_mtp_and_list_clear(q4_path, cache_dir);

    rm_rf_cache(cache_dir);
    test_radix_split_and_code_hash_invalidation(lfm_path, q4_path, cache_dir);

    rm_rf_cache(cache_dir);
    test_precision_isolation_and_nan_guard(lfm_path, cache_dir);

    rm_rf_cache(cache_dir);
    remove(lfm_path);
    remove(q4_path);
    remove(ink_path);
    DONE("test_kv_cache");
}
