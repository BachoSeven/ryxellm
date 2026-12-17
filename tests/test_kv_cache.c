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
    CHECK(xellm_kv_cache_parse_size("0", &b) == 0 && b == 0);
    CHECK(xellm_kv_cache_parse_size("1024", &b) == 0 && b == 1024);
    CHECK(xellm_kv_cache_parse_size("512M", &b) == 0 && b == 512ull * 1024 * 1024);
    CHECK(xellm_kv_cache_parse_size("1G", &b) == 0 && b == 1024ull * 1024 * 1024);
    CHECK(xellm_kv_cache_parse_size("2.5G", &b) == 0 && b == (uint64_t)(2.5 * 1024.0 * 1024.0 * 1024.0));
    CHECK(xellm_kv_cache_parse_size("64KiB", &b) == 0 && b == 64ull * 1024);
    CHECK(xellm_kv_cache_parse_size("", &b) != 0);
    CHECK(xellm_kv_cache_parse_size("abc", &b) != 0);
    CHECK(xellm_kv_cache_parse_size("-1G", &b) != 0);
}

static void verify_model_roundtrip(const char *gguf_path, const char *cache_dir, int kv_tq4, const char *label) {
    xellm_model m;
    char err[256];
    CHECK_MSG(xellm_model_open(&m, gguf_path, err, sizeof(err)) == 0, "%s open: %s", label, err);

    xellm_engine_cfg cfg = xellm_engine_cfg_default();
    cfg.nthreads = 2;
    cfg.max_batch = 32;
    cfg.gpu_mode = 0;
    cfg.kv_f16 = kv_tq4 ? 0 : 1;
    cfg.kv_tq4 = kv_tq4;
    xellm_engine *e = xellm_engine_create(&m, &cfg);
    CHECK(e != NULL);

    const int V = m.cfg.n_vocab;
    const int n_prefix = 48;
    const int n_total = 64;
    int32_t toks[64];
    for (int i = 0; i < n_total; i++) toks[i] = (int32_t)((i * 131 + 7) % V);

    xellm_session *s_ref = xellm_session_new(e, 256);
    float *lg_ref = calloc((size_t)V, sizeof(float));
    float *lg_hit = calloc((size_t)V, sizeof(float));
    CHECK(s_ref && lg_ref && lg_hit);

    /* Fresh prefill reference */
    CHECK(xellm_forward(s_ref, toks, n_prefix, NULL) == 0);
    xellm_kv_cache *cache = xellm_kv_cache_open(&m, xellm_session_kv_fmt(s_ref), xellm_engine_kv_cache_flags(e), cache_dir, XELLM_KV_CACHE_DEFAULT_MAX_BYTES);
    CHECK(cache != NULL);
    CHECK_MSG(xellm_kv_cache_save(cache, s_ref, toks, n_prefix) == 0, "%s save failed", label);
    CHECK(xellm_forward(s_ref, toks + n_prefix, n_total - n_prefix, lg_ref) == 0);

    /* Restore into a brand-new session and continue */
    xellm_session *s_hit = xellm_session_new(e, 256);
    CHECK(s_hit != NULL);
    int matched = xellm_kv_cache_restore(cache, s_hit, toks, n_total);
    CHECK_MSG(matched == n_prefix, "%s matched=%d expected %d", label, matched, n_prefix);
    CHECK(xellm_session_pos(s_hit) == n_prefix);
    CHECK(xellm_forward(s_hit, toks + matched, n_total - matched, lg_hit) == 0);

    CHECK_MSG(memcmp(lg_ref, lg_hit, (size_t)V * sizeof(float)) == 0,
              "%s bit-exact logit parity failed!", label);

    xellm_kv_cache_close(cache);
    free(lg_ref); free(lg_hit);
    xellm_session_free(s_ref);
    xellm_session_free(s_hit);
    xellm_engine_free(e);
    xellm_model_close(&m);
}

static void test_trie_sharing_and_format_isolation(const char *gguf_path, const char *cache_dir) {
    xellm_model m;
    char err[256];
    CHECK(xellm_model_open(&m, gguf_path, err, sizeof(err)) == 0);

    xellm_engine_cfg cfg = xellm_engine_cfg_default();
    cfg.nthreads = 2; cfg.max_batch = 32; cfg.gpu_mode = 0; cfg.kv_f16 = 1;
    xellm_engine *e = xellm_engine_create(&m, &cfg);
    xellm_session *s = xellm_session_new(e, 256);

    int32_t branch_a[72], branch_b[80];
    for (int i = 0; i < 40; i++) branch_a[i] = branch_b[i] = (i * 17 + 3) % m.cfg.n_vocab;
    for (int i = 40; i < 72; i++) branch_a[i] = (i * 31 + 5) % m.cfg.n_vocab;
    for (int i = 40; i < 80; i++) branch_b[i] = (i * 53 + 11) % m.cfg.n_vocab;

    xellm_kv_cache *cache = xellm_kv_cache_open(&m, XELLM_KV_FMT_F16, xellm_engine_kv_cache_flags(e), cache_dir, XELLM_KV_CACHE_DEFAULT_MAX_BYTES);
    CHECK(cache != NULL);

    /* Save common root [0..40) */
    CHECK(xellm_forward(s, branch_a, 40, NULL) == 0);
    CHECK(xellm_kv_cache_save(cache, s, branch_a, 40) == 0);

    /* Extend branch A [40..72) */
    CHECK(xellm_forward(s, branch_a + 40, 32, NULL) == 0);
    CHECK(xellm_kv_cache_save(cache, s, branch_a, 72) == 0);

    /* Restore root and extend branch B [40..80) */
    xellm_session_reset(s);
    CHECK(xellm_kv_cache_restore(cache, s, branch_b, 80) == 40);
    CHECK(xellm_forward(s, branch_b + 40, 40, NULL) == 0);
    CHECK(xellm_kv_cache_save(cache, s, branch_b, 80) == 0);

    uint32_t n_nodes = 0;
    uint64_t total_bytes = 0;
    CHECK(xellm_kv_cache_stats(cache, &n_nodes, &total_bytes) == 0);
    CHECK_MSG(n_nodes == 3, "expected 3 trie nodes (root + 2 branches), got %u", n_nodes);

    /* Both branches restore to full depth */
    xellm_session_reset(s);
    CHECK(xellm_kv_cache_restore(cache, s, branch_a, 72) == 72);
    xellm_session_reset(s);
    CHECK(xellm_kv_cache_restore(cache, s, branch_b, 80) == 80);

    /* Format isolation: TQ4 cache does NOT hit FP16 nodes */
    xellm_kv_cache *cache_tq4 = xellm_kv_cache_open(&m, XELLM_KV_FMT_TQ4, xellm_engine_kv_cache_flags(e), cache_dir, XELLM_KV_CACHE_DEFAULT_MAX_BYTES);
    xellm_engine_set_kv_tq4(e, 1);
    xellm_session *s_tq4 = xellm_session_new(e, 256);
    CHECK(xellm_kv_cache_restore(cache_tq4, s_tq4, branch_a, 72) == 0);

    xellm_kv_cache_close(cache_tq4);
    xellm_kv_cache_close(cache);
    xellm_session_free(s_tq4);
    xellm_session_free(s);
    xellm_engine_free(e);
    xellm_model_close(&m);
}

static void test_global_lru_eviction(const char *path_a, const char *path_b, const char *cache_dir) {
    xellm_model ma, mb;
    char err[256];
    CHECK(xellm_model_open(&ma, path_a, err, sizeof(err)) == 0);
    CHECK(xellm_model_open(&mb, path_b, err, sizeof(err)) == 0);

    xellm_engine_cfg cfg = xellm_engine_cfg_default();
    cfg.nthreads = 2; cfg.max_batch = 32; cfg.gpu_mode = 0; cfg.kv_f16 = 1;
    xellm_engine *ea = xellm_engine_create(&ma, &cfg);
    xellm_engine *eb = xellm_engine_create(&mb, &cfg);
    xellm_session *sa = xellm_session_new(ea, 256);
    xellm_session *sb = xellm_session_new(eb, 256);

    int32_t ta[48], tb[48];
    for (int i = 0; i < 48; i++) {
        ta[i] = (i * 11 + 1) % ma.cfg.n_vocab;
        tb[i] = (i * 13 + 2) % mb.cfg.n_vocab;
    }
    CHECK(xellm_forward(sa, ta, 48, NULL) == 0);
    CHECK(xellm_forward(sb, tb, 48, NULL) == 0);

    /* First measure size of model B's node */
    xellm_kv_cache *cb_probe = xellm_kv_cache_open(&mb, XELLM_KV_FMT_F16, 0u, cache_dir, XELLM_KV_CACHE_DEFAULT_MAX_BYTES);
    CHECK(xellm_kv_cache_save(cb_probe, sb, tb, 48) == 0);
    uint32_t nodes1 = 0; uint64_t bytes_b = 0;
    CHECK(xellm_kv_cache_stats(cb_probe, &nodes1, &bytes_b) == 0);
    CHECK(nodes1 == 1 && bytes_b > 0);
    xellm_kv_cache_close(cb_probe);
    rm_rf_cache(cache_dir);

    /* Now set tight cap = bytes_b + 1024 (enough for 1 model node, not both!) */
    uint64_t cap = bytes_b + 1024;
    xellm_kv_cache *ca = xellm_kv_cache_open(&ma, XELLM_KV_FMT_F16, 0u, cache_dir, cap);
    xellm_kv_cache *cb = xellm_kv_cache_open(&mb, XELLM_KV_FMT_F16, 0u, cache_dir, cap);
    CHECK(xellm_kv_cache_save(ca, sa, ta, 48) == 0);
    struct timespec ts = { .tv_sec = 0, .tv_nsec = 2000000L };
    nanosleep(&ts, NULL); /* ensure distinct last_used_ns */
    CHECK(xellm_kv_cache_save(cb, sb, tb, 48) == 0);

    uint32_t n_nodes = 0;
    uint64_t total_bytes = 0;
    CHECK(xellm_kv_cache_stats(cb, &n_nodes, &total_bytes) == 0);
    CHECK_MSG(total_bytes <= cap, "LRU cap violated: total=%llu > cap=%llu",
              (unsigned long long)total_bytes, (unsigned long long)cap);
    CHECK_MSG(n_nodes == 1, "expected 1 surviving node after eviction, got %u", n_nodes);

    /* Model A (older) was evicted; Model B (newer) survived */
    xellm_session_reset(sa);
    xellm_session_reset(sb);
    CHECK(xellm_kv_cache_restore(ca, sa, ta, 48) == 0);
    CHECK(xellm_kv_cache_restore(cb, sb, tb, 48) == 48);

    xellm_kv_cache_close(ca);
    xellm_kv_cache_close(cb);
    xellm_session_free(sa);
    xellm_session_free(sb);
    xellm_engine_free(ea);
    xellm_engine_free(eb);
    xellm_model_close(&ma);
    xellm_model_close(&mb);
}

static void test_qwen4_tq4_mtp_and_list_clear(const char *q4_path, const char *cache_dir) {
    char err[256];
    xellm_model m;
    CHECK_MSG(xellm_model_open(&m, q4_path, err, sizeof(err)) == 0, "open q4: %s", err);
    xellm_engine_cfg cfg = xellm_engine_cfg_default();
    cfg.nthreads = 2; cfg.gpu_mode = 0; cfg.kv_tq4 = 1;
    xellm_engine *e = xellm_engine_create(&m, &cfg);
    CHECK(e != NULL);

    xellm_session *s1 = xellm_session_new(e, 128);
    CHECK(s1 != NULL);
    xellm_session_set_mtp(s1, 1);
    xellm_kv_cache *c = xellm_kv_cache_open(&m, xellm_session_kv_fmt(s1), xellm_engine_kv_cache_flags(e), cache_dir, 64ULL * 1024ULL * 1024ULL);
    CHECK(c != NULL);

    int V = m.cfg.n_vocab;
    int32_t toks[40];
    for (int i = 0; i < 40; i++) toks[i] = (i * 11 + 3) % V;
    float *lg1 = malloc((size_t)V * sizeof(float));
    float *lg2 = malloc((size_t)V * sizeof(float));
    CHECK(lg1 && lg2);

    /* Prefill + MTP draft under TQ4 (regression test for kc_override + kv_eb == 1 crash) */
    CHECK(xellm_forward(s1, toks, 32, lg1) == 0);
    int32_t draft1[4] = {0};
    int nd1 = xellm_mtp_draft(s1, toks[31], 2, 0.0f, draft1);
    CHECK(nd1 >= 0);
    CHECK(xellm_kv_cache_save(c, s1, toks, 32) == 0);

    /* Verify list API reports the saved entry */
    xellm_kv_cache_entry_info *entries = NULL;
    uint32_t count = 0; uint64_t tbytes = 0;
    CHECK(xellm_kv_cache_list(cache_dir, &entries, &count, &tbytes) == 0);
    CHECK(count >= 1 && tbytes > 0);
    CHECK(entries && entries[0].kv_format == XELLM_KV_FMT_TQ4);
    free(entries);

    /* Fresh session immediate restore + continued forward + MTP draft */
    xellm_session *s2 = xellm_session_new(e, 128);
    CHECK(s2 != NULL);
    xellm_session_set_mtp(s2, 1);
    CHECK(xellm_kv_cache_restore(c, s2, toks, 40) == 32);
    CHECK(xellm_forward(s1, toks + 32, 8, lg1) == 0);
    CHECK(xellm_forward(s2, toks + 32, 8, lg2) == 0);
    for (int i = 0; i < V; i++)
        CHECK_MSG(fabsf(lg1[i] - lg2[i]) < 1e-4f, "q4 tq4+mtp logit mismatch at %d", i);
    int32_t draft2[4] = {0};
    CHECK(xellm_mtp_draft(s2, toks[39], 2, 0.0f, draft2) >= 0);

    /* Clear cache and verify empty */
    uint32_t rem = 0; uint64_t freed = 0;
    CHECK(xellm_kv_cache_clear(cache_dir, &rem, &freed) == 0);
    CHECK(rem >= 1 && freed > 0);
    CHECK(xellm_kv_cache_list(cache_dir, &entries, &count, &tbytes) == 0);
    CHECK(count == 0 && tbytes == 0);
    free(entries);

    free(lg1); free(lg2);
    xellm_kv_cache_close(c);
    xellm_session_free(s1); xellm_session_free(s2);
    xellm_engine_free(e);
    xellm_model_close(&m);
}

static void test_radix_split_and_code_hash_invalidation(const char *xellm_path, const char *q4_path,
                                                        const char *cache_dir) {
    char err[256];
    /* 1. Verify stale manifest / wrong KV code hash auto-purges nodes on disk */
    xellm_model m;
    CHECK_MSG(xellm_model_open(&m, xellm_path, err, sizeof(err)) == 0, "open lfm: %s", err);
    xellm_engine_cfg cfg = xellm_engine_cfg_default();
    cfg.nthreads = 2; cfg.gpu_mode = 0;
    xellm_engine *e = xellm_engine_create(&m, &cfg);
    CHECK(e != NULL);
    xellm_session *s = xellm_session_new(e, 256);
    CHECK(s != NULL);
    xellm_kv_cache *c = xellm_kv_cache_open(&m, xellm_session_kv_fmt(s), xellm_engine_kv_cache_flags(e), cache_dir, 64ULL * 1024ULL * 1024ULL);
    CHECK(c != NULL);
    CHECK(xellm_kv_cache_code_hash() != 0);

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
    CHECK(xellm_forward(s, branch_a, 80, NULL) == 0);
    CHECK(xellm_kv_cache_save(c, s, branch_a, 80) == 0);
    CHECK(xellm_forward(s, branch_a + 80, 20, lg_ref) == 0);
    CHECK(xellm_kv_cache_save(c, s, branch_a, 100) == 0);

    /* Branch B arrives: split_hint should pinpoint exact divergence at 48 */
    xellm_session_reset(s);
    CHECK(xellm_kv_cache_restore(c, s, branch_b, 90) == 0);
    int split = xellm_kv_cache_split_hint(c, s, branch_b, 90, 0);
    CHECK_MSG(split == 48, "expected split_hint=48, got %d", split);
    CHECK(xellm_forward(s, branch_b, split, NULL) == 0);
    CHECK(xellm_kv_cache_save(c, s, branch_b, split) == 0);
    CHECK(xellm_forward(s, branch_b + split, 90 - split, lg_b) == 0);
    CHECK(xellm_kv_cache_save(c, s, branch_b, 90) == 0);

    /* Verify trie now has 4 non-overlapping nodes: [0..48), [48..80), [80..100), [48..90) */
    xellm_kv_cache_entry_info *ents = NULL;
    uint32_t cnt = 0; uint64_t tb = 0;
    CHECK(xellm_kv_cache_list(cache_dir, &ents, &cnt, &tb) == 0);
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
    xellm_session_reset(s);
    CHECK(xellm_kv_cache_restore(c, s, branch_a, 100) == 100);
    int32_t next_tok = 7 % V;
    CHECK(xellm_forward(s, &next_tok, 1, lg_a) == 0);
    xellm_session_reset(s);
    CHECK(xellm_forward(s, branch_a, 100, NULL) == 0);
    CHECK(xellm_forward(s, &next_tok, 1, lg_ref) == 0);
    for (int i = 0; i < V; i++)
        CHECK_MSG(fabsf(lg_a[i] - lg_ref[i]) < 1e-4f, "post-split branch A logit mismatch at %d", i);

    /* Verify stale index.bin with wrong code hash auto-purges nodes */
    char idx_path[512];
    snprintf(idx_path, sizeof(idx_path), "%s/index.bin", cache_dir);
    FILE *fp = fopen(idx_path, "r+b");
    CHECK(fp != NULL);
    uint64_t bad_hash = xellm_kv_cache_code_hash() ^ 0xdeadbeefULL;
    CHECK(fseek(fp, 24, SEEK_SET) == 0);
    CHECK(fwrite(&bad_hash, sizeof(bad_hash), 1, fp) == 1);
    fclose(fp);
    CHECK(xellm_kv_cache_list(cache_dir, &ents, &cnt, &tb) == 0);
    CHECK_MSG(cnt == 0 && tb == 0, "stale code hash should auto-purge cache (got cnt=%u)", cnt);
    free(ents);

    /* 2. Zero-recompute radix split directly inside restore() for pure-attention (1 SWA + 1 global, 0 recurrent state) */
    xellm_model mg;
    CHECK_MSG(xellm_model_open(&mg, xellm_path, err, sizeof(err)) == 0, "open lfm for attn-only: %s", err);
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
    xellm_engine *eg = xellm_engine_create(&mg, &cfg);
    CHECK(eg != NULL);
    xellm_session *sg = xellm_session_new(eg, 128);
    CHECK(sg != NULL);
    xellm_kv_cache *cg = xellm_kv_cache_open(&mg, xellm_session_kv_fmt(sg), xellm_engine_kv_cache_flags(eg), cache_dir, 64ULL * 1024ULL * 1024ULL);
    CHECK(cg != NULL);

    int Vg = mg.cfg.n_vocab;
    int32_t ga[48], gb[40];
    for (int i = 0; i < 48; i++) ga[i] = (i * 5 + 3) % Vg;
    memcpy(gb, ga, 20 * sizeof(int32_t));
    for (int i = 20; i < 40; i++) gb[i] = (i * 9 + 1) % Vg;
    float *lgg_ref = malloc((size_t)Vg * sizeof(float));
    float *lgg_hit = malloc((size_t)Vg * sizeof(float));
    CHECK(lgg_ref && lgg_hit);

    CHECK(xellm_forward(sg, ga, 48, NULL) == 0);
    CHECK(xellm_kv_cache_save(cg, sg, ga, 48) == 0);

    /* Restore gb[0..40): pure-attention auto-splits [0..48) at 20 with ZERO recompute! */
    xellm_session_reset(sg);
    int ghit = xellm_kv_cache_restore(cg, sg, gb, 40);
    CHECK_MSG(ghit == 20, "expected pure-attn zero-recompute split hit=20, got %d", ghit);
    CHECK(xellm_forward(sg, gb + 20, 20, lgg_hit) == 0);
    xellm_session_reset(sg);
    CHECK(xellm_forward(sg, gb, 40, lgg_ref) == 0);
    for (int i = 0; i < Vg; i++)
        CHECK_MSG(fabsf(lgg_hit[i] - lgg_ref[i]) < 1e-4f, "attn-only split logit mismatch at %d", i);

    free(lgg_ref); free(lgg_hit);
    xellm_kv_cache_close(cg); xellm_session_free(sg); xellm_engine_free(eg);
    /* Restore original layers[0..1] pointer metadata? xellm_model_close only frees model-owned arrays, not layer clones. */
    mg.cfg.n_layer = 0;
    xellm_model_close(&mg);
    (void)q4_path;

    free(lg_ref); free(lg_a); free(lg_b);
    xellm_kv_cache_close(c); xellm_session_free(s); xellm_engine_free(e); xellm_model_close(&m);
}

static void test_precision_isolation_and_nan_guard(const char *xellm_path, const char *cache_dir) {
    xellm_model m;
    char err[256];
    CHECK_MSG(xellm_model_open(&m, xellm_path, err, sizeof(err)) == 0, "open lfm: %s", err);

    xellm_engine_cfg cfg_q8 = xellm_engine_cfg_default();
    cfg_q8.nthreads = 2; cfg_q8.max_batch = 32; cfg_q8.gpu_mode = 0; cfg_q8.kv_f16 = 1;
    cfg_q8.fp16 = 0; cfg_q8.act_f16 = 0; cfg_q8.act_f32 = 0;

    xellm_engine_cfg cfg_q8_alt = cfg_q8;
    cfg_q8_alt.nthreads = 1; cfg_q8_alt.max_batch = 16; /* non-precision settings share cache */

    xellm_engine_cfg cfg_f16a = cfg_q8; cfg_f16a.act_f16 = 1;
    xellm_engine_cfg cfg_f32a = cfg_q8; cfg_f32a.act_f32 = 1;
    xellm_engine_cfg cfg_fp16 = cfg_q8; cfg_fp16.fp16 = 1;

    xellm_engine *e_q8     = xellm_engine_create(&m, &cfg_q8);
    xellm_engine *e_q8_alt = xellm_engine_create(&m, &cfg_q8_alt);
    xellm_engine *e_f16a   = xellm_engine_create(&m, &cfg_f16a);
    xellm_engine *e_f32a   = xellm_engine_create(&m, &cfg_f32a);
    xellm_engine *e_fp16   = xellm_engine_create(&m, &cfg_fp16);
    CHECK(e_q8 && e_q8_alt && e_f16a && e_f32a && e_fp16);

    CHECK(xellm_engine_kv_cache_flags(e_q8) == xellm_engine_kv_cache_flags(e_q8_alt));
    CHECK(xellm_engine_kv_cache_flags(e_q8) != xellm_engine_kv_cache_flags(e_f16a));
    CHECK(xellm_engine_kv_cache_flags(e_q8) != xellm_engine_kv_cache_flags(e_f32a));
    CHECK(xellm_engine_kv_cache_flags(e_q8) != xellm_engine_kv_cache_flags(e_fp16));
    CHECK(xellm_engine_kv_cache_flags(e_f16a) != xellm_engine_kv_cache_flags(e_f32a));

    xellm_session *s_q8     = xellm_session_new(e_q8, 128);
    xellm_session *s_q8_alt = xellm_session_new(e_q8_alt, 128);
    xellm_session *s_f16a   = xellm_session_new(e_f16a, 128);
    xellm_session *s_f32a   = xellm_session_new(e_f32a, 128);
    xellm_session *s_fp16   = xellm_session_new(e_fp16, 128);
    CHECK(s_q8 && s_q8_alt && s_f16a && s_f32a && s_fp16);

    int32_t toks[48];
    for (int i = 0; i < 48; i++) toks[i] = (i * 19 + 5) % m.cfg.n_vocab;

    xellm_kv_cache *c_q8     = xellm_kv_cache_open(&m, xellm_session_kv_fmt(s_q8),     xellm_engine_kv_cache_flags(e_q8),     cache_dir, XELLM_KV_CACHE_DEFAULT_MAX_BYTES);
    xellm_kv_cache *c_q8_alt = xellm_kv_cache_open(&m, xellm_session_kv_fmt(s_q8_alt), xellm_engine_kv_cache_flags(e_q8_alt), cache_dir, XELLM_KV_CACHE_DEFAULT_MAX_BYTES);
    xellm_kv_cache *c_f16a   = xellm_kv_cache_open(&m, xellm_session_kv_fmt(s_f16a),   xellm_engine_kv_cache_flags(e_f16a),   cache_dir, XELLM_KV_CACHE_DEFAULT_MAX_BYTES);
    xellm_kv_cache *c_f32a   = xellm_kv_cache_open(&m, xellm_session_kv_fmt(s_f32a),   xellm_engine_kv_cache_flags(e_f32a),   cache_dir, XELLM_KV_CACHE_DEFAULT_MAX_BYTES);
    xellm_kv_cache *c_fp16   = xellm_kv_cache_open(&m, xellm_session_kv_fmt(s_fp16),   xellm_engine_kv_cache_flags(e_fp16),   cache_dir, XELLM_KV_CACHE_DEFAULT_MAX_BYTES);
    CHECK(c_q8 && c_q8_alt && c_f16a && c_f32a && c_fp16);

    /* Save under q8 activation mode */
    CHECK(xellm_forward(s_q8, toks, 48, NULL) == 0);
    CHECK(xellm_kv_cache_save(c_q8, s_q8, toks, 48) == 0);

    /* Same precision with different nthreads/max_batch hits */
    CHECK(xellm_kv_cache_restore(c_q8_alt, s_q8_alt, toks, 48) == 48);

    /* Different precision modes miss */
    CHECK(xellm_kv_cache_restore(c_f16a, s_f16a, toks, 48) == 0);
    CHECK(xellm_kv_cache_restore(c_f32a, s_f32a, toks, 48) == 0);
    CHECK(xellm_kv_cache_restore(c_fp16, s_fp16, toks, 48) == 0);

    /* NaN/Inf guard: corrupt fp16 KV cache with NaN (0x7E00) and verify save fails without writing a node */
    uint32_t nodes_before = 0;
    uint64_t bytes_before = 0;
    CHECK(xellm_kv_cache_stats(c_f16a, &nodes_before, &bytes_before) == 0);
    CHECK(xellm_forward(s_f16a, toks, 48, NULL) == 0);
    uint16_t *k0 = (uint16_t *)s_f16a->k_cache[0];
    uint16_t saved_k0 = k0[0];
    k0[0] = 0x7E00u; /* fp16 NaN */
    CHECK(xellm_kv_cache_save(c_f16a, s_f16a, toks, 48) != 0);
    uint32_t nodes_after = 0;
    uint64_t bytes_after = 0;
    CHECK(xellm_kv_cache_stats(c_f16a, &nodes_after, &bytes_after) == 0);
    CHECK(nodes_after == nodes_before && bytes_after == bytes_before);

    /* Restore k0 and inject +Inf into recurrent conv state */
    k0[0] = saved_k0;
    if (s_f16a->conv && xellm_conv_state_bytes(s_f16a) > 0) {
        float saved_conv = s_f16a->conv[0];
        s_f16a->conv[0] = INFINITY;
        CHECK(xellm_kv_cache_save(c_f16a, s_f16a, toks, 48) != 0);
        CHECK(xellm_kv_cache_stats(c_f16a, &nodes_after, &bytes_after) == 0);
        CHECK(nodes_after == nodes_before && bytes_after == bytes_before);
        s_f16a->conv[0] = saved_conv;
    }

    /* Clean state saves normally */
    CHECK(xellm_kv_cache_save(c_f16a, s_f16a, toks, 48) == 0);
    CHECK(xellm_kv_cache_stats(c_f16a, &nodes_after, &bytes_after) == 0);
    CHECK(nodes_after == nodes_before + 1);

    xellm_kv_cache_close(c_q8); xellm_kv_cache_close(c_q8_alt);
    xellm_kv_cache_close(c_f16a); xellm_kv_cache_close(c_f32a); xellm_kv_cache_close(c_fp16);
    xellm_session_free(s_q8); xellm_session_free(s_q8_alt);
    xellm_session_free(s_f16a); xellm_session_free(s_f32a); xellm_session_free(s_fp16);
    xellm_engine_free(e_q8); xellm_engine_free(e_q8_alt);
    xellm_engine_free(e_f16a); xellm_engine_free(e_f32a); xellm_engine_free(e_fp16);
    xellm_model_close(&m);
}

int main(void) {
    mkdir("build", 0777);
    test_parse_size();

    const char *xellm_path = "build/test-kvcache-lfm.gguf";
    const char *q4_path  = "build/test-kvcache-q4.gguf";
    const char *ink_path = "build/test-kvcache-ink.gguf";
    const char *cache_dir = "build/test-kvcache-dir";
    rm_rf_cache(cache_dir);

    char err[256];
    synth_spec sp = synth_spec_tiny();
    sp.with_metadata = 1;
    CHECK_MSG(synth_write(xellm_path, &sp, err, sizeof(err)) == 0, "synth lfm: %s", err);
    CHECK_MSG(synth_write_qwen4exp(q4_path, 42, 32, err, sizeof(err)) == 0, "synth q4: %s", err);
    CHECK_MSG(synth_write_inkling2(ink_path, 77, 0, err, sizeof(err)) == 0, "synth ink: %s", err);

    verify_model_roundtrip(xellm_path, cache_dir, 0, "LFM-FP16");
    verify_model_roundtrip(xellm_path, cache_dir, 1, "LFM-TQ4");
    verify_model_roundtrip(q4_path,  cache_dir, 0, "Qwen4-FP16");
    verify_model_roundtrip(q4_path,  cache_dir, 1, "Qwen4-TQ4");
    verify_model_roundtrip(ink_path, cache_dir, 0, "Inkling2-FP16");

    rm_rf_cache(cache_dir);
    test_trie_sharing_and_format_isolation(xellm_path, cache_dir);

    rm_rf_cache(cache_dir);
    test_global_lru_eviction(xellm_path, q4_path, cache_dir);

    rm_rf_cache(cache_dir);
    test_qwen4_tq4_mtp_and_list_clear(q4_path, cache_dir);

    rm_rf_cache(cache_dir);
    test_radix_split_and_code_hash_invalidation(xellm_path, q4_path, cache_dir);

    rm_rf_cache(cache_dir);
    test_precision_isolation_and_nan_guard(xellm_path, cache_dir);

    rm_rf_cache(cache_dir);
    remove(xellm_path);
    remove(q4_path);
    remove(ink_path);
    DONE("test_kv_cache");
}
