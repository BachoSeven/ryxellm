#include "cli_commands.h"

static int cmp_d(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double median(double *v, int n) {
    qsort(v, (size_t)n, sizeof *v, cmp_d);
    return v[n / 2];
}

int cmd_bench(xellm_model *m, const xellm_cli_opts *o) {
    xellm_engine *e = opts_create_engine(m, o);
    if (!e) { fprintf(stderr, "engine init failed\n"); return 1; }
    const int V = m->cfg.n_vocab;
    float *lg = malloc(sizeof(float) * (size_t)V);
    int32_t *tok = malloc(sizeof(int32_t) * (size_t)(o->pp > 1 ? o->pp : 1));
    for (int i = 0; i < o->pp; i++) tok[i] = (int32_t)((i * 2654435761u) % (unsigned)V);
    if (o->batch > 0)
        printf("kernel=%s threads=%d batch=%d  (synthetic/real weights; throughput only)\n",
               xellm_engine_kernel(e), xellm_engine_threads(e), xellm_engine_batch(e));
    else
        printf("kernel=%s threads=%d batch=auto(<=%d)  (synthetic/real weights; throughput only)\n",
               xellm_engine_kernel(e), xellm_engine_threads(e), xellm_engine_max_batch(e));
    for (const char *p = o->depth; *p;) {
        char *end; int depth = (int)strtol(p, &end, 10);
        if (end == p) break;
        p = *end == ',' ? end + 1 : end;
        int ctx = depth + o->pp + o->tg + 8;
        xellm_session *s = xellm_session_new(e, ctx);
        if (!s) { fprintf(stderr, "session alloc failed for ctx %d\n", ctx); break; }
        xellm_engine_reset_profile(e);
        double pp[16], tg[16]; int reps = o->reps > 16 ? 16 : o->reps < 1 ? 1 : o->reps;
        for (int r = 0; r < reps; r++) {
            xellm_session_reset(s); xellm_session_fake_fill(s, depth, 7);
            double t0 = cli_now();
            if (o->pp > 0) xellm_forward(s, tok, o->pp, lg);
            double t1 = cli_now();
            int32_t nt = 1;
            for (int i = 0; i < o->tg; i++) { xellm_forward(s, &nt, 1, lg); nt = (nt * 1103515245 + 12345) & 0x7fffffff; nt %= V; }
            double t2 = cli_now();
            pp[r] = o->pp > 0 ? o->pp / (t1 - t0) : 0.0;
            tg[r] = o->tg > 0 ? o->tg / (t2 - t1) : 0.0;
        }
        printf("depth %6d: pp%-4d %8.2f tok/s   tg%-3d %7.2f tok/s   (median of %d)\n", depth, o->pp, median(pp, reps), o->tg, median(tg, reps), reps);
        if (o->profile) xellm_engine_print_profile(e, stdout);
        xellm_session_free(s);
    }
    free(lg); free(tok); xellm_engine_free(e);
    return 0;
}
