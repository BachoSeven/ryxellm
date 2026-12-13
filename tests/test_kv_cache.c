#define _POSIX_C_SOURCE 200809L
#include "kv_cache.h"
#include "kv_tq4.h"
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
    lfm_kv_cache *cache = lfm_kv_cache_open(&m, lfm_session_kv_fmt(s_ref), cache_dir, LFM_KV_CACHE_DEFAULT_MAX_BYTES);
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

    lfm_kv_cache *cache = lfm_kv_cache_open(&m, LFM_KV_FMT_F16, cache_dir, LFM_KV_CACHE_DEFAULT_MAX_BYTES);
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
    lfm_kv_cache *cache_tq4 = lfm_kv_cache_open(&m, LFM_KV_FMT_TQ4, cache_dir, LFM_KV_CACHE_DEFAULT_MAX_BYTES);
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
    lfm_kv_cache *cb_probe = lfm_kv_cache_open(&mb, LFM_KV_FMT_F16, cache_dir, LFM_KV_CACHE_DEFAULT_MAX_BYTES);
    CHECK(lfm_kv_cache_save(cb_probe, sb, tb, 48) == 0);
    uint32_t nodes1 = 0; uint64_t bytes_b = 0;
    CHECK(lfm_kv_cache_stats(cb_probe, &nodes1, &bytes_b) == 0);
    CHECK(nodes1 == 1 && bytes_b > 0);
    lfm_kv_cache_close(cb_probe);
    rm_rf_cache(cache_dir);

    /* Now set tight cap = bytes_b + 1024 (enough for 1 model node, not both!) */
    uint64_t cap = bytes_b + 1024;
    lfm_kv_cache *ca = lfm_kv_cache_open(&ma, LFM_KV_FMT_F16, cache_dir, cap);
    lfm_kv_cache *cb = lfm_kv_cache_open(&mb, LFM_KV_FMT_F16, cache_dir, cap);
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
    remove(lfm_path);
    remove(q4_path);
    remove(ink_path);
    DONE("test_kv_cache");
}
