/* Microbenchmark for Speculative Decoding:
 * 1. N-Gram Prompt Lookup Drafter (speed & hit rate)
 * 2. Multi-token Forward Pass Scaling (n=1..5)
 * 3. LM Head Multi-Token Scaling (m=1..5)
 * 4. Exact Checkpoint / Rollback Latency
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include "model.h"
#include "engine.h"
#include "quant.h"
#include "pool.h"

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* Prompt lookup drafter:
 * Searches backwards in tokens[0 .. n-2] for suffix tokens[n-ngram .. n-1].
 * Returns number of drafted tokens (up to max_draft). */
static int prompt_lookup_draft(const int32_t *tokens, int n, int ngram, int max_draft, int32_t *draft_out) {
    if (n < ngram + 1 || ngram <= 0 || max_draft <= 0) return 0;
    const int32_t *target = tokens + n - ngram;
    int best_match = -1;

    for (int i = n - ngram - 1; i >= 0; i--) {
        int match = 1;
        for (int k = 0; k < ngram; k++) {
            if (tokens[i + k] != target[k]) {
                match = 0;
                break;
            }
        }
        if (match) {
            best_match = i + ngram;
            break;
        }
    }

    if (best_match < 0) return 0;

    int avail = n - best_match;
    int cnt = avail < max_draft ? avail : max_draft;
    for (int k = 0; k < cnt; k++) {
        draft_out[k] = tokens[best_match + k];
    }
    return cnt;
}

static void bench_lookup(void) {
    printf("=================================================================\n");
    printf(" 1. Prompt-Lookup (N-Gram) Drafter Latency\n");
    printf("=================================================================\n");
    const int lens[] = { 256, 1024, 4096, 16384 };
    const int n_lens = sizeof(lens) / sizeof(lens[0]);

    for (int li = 0; li < n_lens; li++) {
        int seq_len = lens[li];
        int32_t *seq = malloc(sizeof(int32_t) * (size_t)seq_len);
        for (int i = 0; i < seq_len; i++) {
            seq[i] = (i % 37) ^ (i % 11);
        }

        int32_t draft[8];
        const int iters = 20000;
        double t0 = now_sec();
        int drafted = 0;
        for (int it = 0; it < iters; it++) {
            drafted += prompt_lookup_draft(seq, seq_len, 3, 4, draft);
        }
        (void)drafted;
        double elapsed = now_sec() - t0;
        double us_per_lookup = (elapsed / iters) * 1e6;
        printf("  Context %5d tokens | 3-gram -> draft 4: %6.2f µs/lookup (drafted=%d)\n",
               seq_len, us_per_lookup, draft[0]);
        free(seq);
    }
}

typedef struct {
    const block_q6_K *embd;
    const block_q8K *hq;
    float *logits;
    int V, nbk, m_toks;
    pool *p;
} head_bench_t;

static void head_bench_job(void *c, int tid, int nth) {
    (void)tid; (void)nth;
    head_bench_t *j = c;
    int lo, hi;
    while (pool_next_guided(j->p, j->V, 256, 16, &lo, &hi)) {
        for (int r = lo; r < hi; r++) {
            const block_q6_K *wr = j->embd + (size_t)r * j->nbk;
            for (int m = 0; m < j->m_toks; m++) {
                j->logits[(size_t)m * j->V + r] = dot_q6_K_q8K(j->nbk, wr, j->hq + (size_t)m * j->nbk);
            }
        }
    }
}

static void bench_head_scaling(xellm_model *m) {
    printf("\n=================================================================\n");
    printf(" 2. LM Head Multi-Token Scaling (m=1..5 tokens across V=%d)\n", m->cfg.n_vocab);
    printf("=================================================================\n");
    int V = m->cfg.n_vocab;
    int E = m->cfg.n_embd;
    int nbk = E / 256;
    pool *p = pool_create(pool_default_threads(), 1);

    block_q8K *hq = aligned_alloc(64, sizeof(block_q8K) * (size_t)nbk * 8);
    float *logits = aligned_alloc(64, sizeof(float) * (size_t)V * 8);
    memset(hq, 1, sizeof(block_q8K) * (size_t)nbk * 8);

    for (int mt = 1; mt <= 5; mt++) {
        head_bench_t hb = { m->embd, hq, logits, V, nbk, mt, p };
        /* Warmup */
        pool_run(p, head_bench_job, &hb);
        double best_t = 1e9;
        const int reps = 10;
        for (int r = 0; r < reps; r++) {
            double t0 = now_sec();
            pool_run(p, head_bench_job, &hb);
            double dt = now_sec() - t0;
            if (dt < best_t) best_t = dt;
        }
        double ms = best_t * 1e3;
        printf("  Head m=%d tokens: %6.2f ms  (%5.2f ms/token)\n", mt, ms, ms / mt);
    }

    free(logits);
    free(hq);
    pool_destroy(p);
}

static void bench_engine_scaling(const char *model_path) {
    xellm_model m;
    char err[256];
    if (xellm_model_open(&m, model_path, err, sizeof(err)) != 0) {
        printf("  [SKIP] Could not open model at %s: %s\n", model_path, err);
        return;
    }

    bench_head_scaling(&m);

    printf("\n=================================================================\n");
    printf(" 3. Full Engine Forward Pass Cost vs Single Token (n=1..5)\n");
    printf("=================================================================\n");
    xellm_engine *e = xellm_engine_new(&m, 0, 512, 1);
    xellm_session *s = xellm_session_new(e, 4096);
    float *lg = malloc(sizeof(float) * (size_t)m.cfg.n_vocab);

    /* Warm up context with 512 tokens */
    xellm_session_fake_fill(s, 512, 12345);

    int32_t tok_batch[8] = { 10, 25, 42, 88, 102, 150, 200, 300 };

    for (int k = 1; k <= 5; k++) {
        const int reps = 10;
        double best_t = 1e9;
        for (int r = 0; r < reps; r++) {
            xellm_ckpt *ckpt = xellm_ckpt_save(s);
            double t0 = now_sec();
            xellm_forward(s, tok_batch, k, lg);
            double dt = now_sec() - t0;
            if (dt < best_t) best_t = dt;
            xellm_ckpt_restore(s, ckpt);
            xellm_ckpt_free(ckpt);
        }
        double ms = best_t * 1e3;
        printf("  Forward n=%d tokens: %6.2f ms  (%5.1f ms/token)\n", k, ms, ms / k);
    }

    /* Checkpoint save/restore benchmark */
    printf("\n=================================================================\n");
    printf(" 4. Checkpoint Save / Restore Rollback Latency\n");
    printf("=================================================================\n");
    double best_save = 1e9, best_rest = 1e9;
    const int c_reps = 1000;
    for (int r = 0; r < c_reps; r++) {
        double t0 = now_sec();
        xellm_ckpt *ckpt = xellm_ckpt_save(s);
        double dt0 = now_sec() - t0;
        if (dt0 < best_save) best_save = dt0;

        double t1 = now_sec();
        xellm_ckpt_restore(s, ckpt);
        double dt1 = now_sec() - t1;
        if (dt1 < best_rest) best_rest = dt1;

        xellm_ckpt_free(ckpt);
    }
    printf("  xellm_ckpt_save():    %6.2f µs\n", best_save * 1e6);
    printf("  xellm_ckpt_restore(): %6.2f µs\n", best_rest * 1e6);

    free(lg);
    xellm_session_free(s);
    xellm_engine_free(e);
    xellm_model_close(&m);
}

int main(int argc, char **argv) {
    const char *model_path = argc > 1 ? argv[1] : "models/liquidai-lfm3-vl-2b-gguf/LFM3-VL-2B-QAD-Q4_0.gguf";
    bench_lookup();
    bench_engine_scaling(model_path);
    return 0;
}
