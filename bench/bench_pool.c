#define _GNU_SOURCE
#include "pool.h"
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec * 1e9 + (double)t.tv_nsec;
}

static void noop_job(void *v, int tid, int nt) {
    (void)v; (void)tid; (void)nt;
}

struct skew_ctx {
    int base_iters;
    int slow_tid;
    int slow_iters;
};

static void skew_job(void *v, int tid, int nt) {
    const struct skew_ctx *c = v;
    (void)nt;
    int n = (tid == c->slow_tid) ? c->slow_iters : c->base_iters;
    volatile uint32_t acc = (uint32_t)tid;
    for (int i = 0; i < n; i++) acc = acc * 1664525u + 1013904223u;
    (void)acc;
}

int main(int argc, char **argv) {
    const char *cpu_list = argc > 1 ? argv[1] : NULL;
    int iters = argc > 2 ? atoi(argv[2]) : 20000;
    if (iters < 100) iters = 100;

    pool *p = pool_create_ex(0, 1, cpu_list);
    if (!p) { fprintf(stderr, "pool_create_ex failed\n"); return 1; }

    pool_enter(p);
    /* Warmup */
    for (int i = 0; i < 1000; i++) pool_run(p, noop_job, NULL);

    double t0 = now_ns();
    for (int i = 0; i < iters; i++) pool_run(p, noop_job, NULL);
    double empty_ns = (now_ns() - t0) / iters;

    struct skew_ctx sc = { 200, pool_size(p) - 1, 1200 };
    int siters = iters / 4;
    for (int i = 0; i < 200; i++) pool_run(p, skew_job, &sc);
    double t1 = now_ns();
    for (int i = 0; i < siters; i++) pool_run(p, skew_job, &sc);
    double skew_ns = (now_ns() - t1) / siters;
    pool_leave(p);

    printf("mode=%s nt=%d cpus=%s empty_ns=%.1f skew_ns=%.1f\n",
           pool_wait_mode_name(p), pool_size(p), cpu_list ? cpu_list : "auto",
           empty_ns, skew_ns);
    pool_destroy(p);
    return 0;
}
