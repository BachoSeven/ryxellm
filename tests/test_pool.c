#define _GNU_SOURCE
#include "check.h"
#include "../src/pool.h"
#include <sched.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

struct sum_ctx {
    _Atomic int total;
    _Atomic int seen_tids;
};

static void sum_job(void *v, int tid, int nt) {
    struct sum_ctx *c = v;
    atomic_fetch_add_explicit(&c->total, tid + 1, memory_order_relaxed);
    if (tid < 31) atomic_fetch_or_explicit(&c->seen_tids, 1 << tid, memory_order_relaxed);
    (void)nt;
}

static void test_modes_and_barriers(void) {
    const char *modes[] = { "pause", "umwait-c01", "umwait-c02" };
    for (int m = 0; m < 3; m++) {
        setenv("LFMX_WAIT", modes[m], 1);
        for (int nt = 1; nt <= 6; nt += (nt < 4 ? 1 : 2)) {
            pool *p = pool_create(nt, 0);
            CHECK(p != NULL);
            CHECK(pool_size(p) == nt);
            if (m == 0) {
                CHECK(strcmp(pool_wait_mode_name(p), "pause") == 0);
            } else if (pool_has_waitpkg()) {
                CHECK(strcmp(pool_wait_mode_name(p), modes[m]) == 0);
            } else {
                CHECK(strcmp(pool_wait_mode_name(p), "pause") == 0);
            }

            pool_enter(p);
            pool_enter(p); /* nested */
            const int iters = 400;
            struct sum_ctx sc = { 0, 0 };
            for (int it = 0; it < iters; it++) {
                if (it == 100) pool_set_spin(p, 0);
                if (it == 200) pool_park(p);
                if (it == 250) pool_set_spin(p, 1);
                pool_run(p, sum_job, &sc);
            }
            CHECK(atomic_load(&sc.total) == iters * (nt * (nt + 1) / 2));
            CHECK(atomic_load(&sc.seen_tids) == ((1 << nt) - 1));
            pool_leave(p);
            pool_leave(p);

            /* Post-leave run after park must still wake cleanly. */
            usleep(2000);
            struct sum_ctx sc2 = { 0, 0 };
            pool_run(p, sum_job, &sc2);
            CHECK(atomic_load(&sc2.total) == nt * (nt + 1) / 2);
            pool_destroy(p);
        }
    }
    unsetenv("LFMX_WAIT");
}

struct async_ctx {
    _Atomic int follower_sum;
    _Atomic int seen_mask;
    _Atomic int seen_nt;
};

static void async_job(void *v, int tid, int nt) {
    struct async_ctx *c = v;
    atomic_fetch_add_explicit(&c->follower_sum, tid + 1, memory_order_relaxed);
    if (tid < 31) atomic_fetch_or_explicit(&c->seen_mask, 1 << tid, memory_order_relaxed);
    atomic_store_explicit(&c->seen_nt, nt, memory_order_relaxed);
}

static void test_async_submit(void) {
    /* nt = 1: caller_participates=0 must still run on caller (tid=0, nt=1). */
    pool *p1 = pool_create(1, 0);
    CHECK(p1 != NULL);
    struct async_ctx a1 = { 0, 0, 0 };
    pool_submit(p1, async_job, &a1, 0);
    pool_wait(p1);
    CHECK(atomic_load(&a1.follower_sum) == 1);
    CHECK(atomic_load(&a1.seen_nt) == 1);
    pool_destroy(p1);

    /* nt = 4: followers run tid=0..2 of nt=3 while caller does concurrent work. */
    pool *p4 = pool_create(4, 0);
    CHECK(p4 != NULL);
    for (int it = 0; it < 200; it++) {
        struct async_ctx a4 = { 0, 0, 0 };
        pool_submit(p4, async_job, &a4, 0);
        volatile int caller_work = 0;
        for (int k = 0; k < 64; k++) caller_work += k;
        (void)caller_work;
        pool_wait(p4);
        CHECK(atomic_load(&a4.follower_sum) == 1 + 2 + 3);
        CHECK(atomic_load(&a4.seen_mask) == 0x7);
        CHECK(atomic_load(&a4.seen_nt) == 3);
    }
    pool_destroy(p4);
}

struct steal_ctx {
    pool *p;
    int n;
    int guided;
    _Atomic int *hits;
};

static void steal_job(void *v, int tid, int nt) {
    struct steal_ctx *c = v;
    (void)tid; (void)nt;
    int lo, hi;
    while (c->guided ? pool_next_guided(c->p, c->n, 64, 4, &lo, &hi)
                     : pool_next(c->p, c->n, 7, &lo, &hi)) {
        for (int i = lo; i < hi; i++)
            atomic_fetch_add_explicit(&c->hits[i], 1, memory_order_relaxed);
    }
}

static void test_work_stealing(void) {
    const int N = 1003;
    _Atomic int *hits = calloc((size_t)N, sizeof *hits);
    pool *p = pool_create(4, 0);
    CHECK(p != NULL && hits != NULL);
    for (int guided = 0; guided <= 1; guided++) {
        memset(hits, 0, (size_t)N * sizeof *hits);
        struct steal_ctx sc = { p, N, guided, hits };
        pool_run(p, steal_job, &sc);
        for (int i = 0; i < N; i++) CHECK(atomic_load(&hits[i]) == 1);
    }
    pool_destroy(p);
    free(hits);
}

static void test_cpulist_and_affinity(void) {
    cpu_set_t orig;
    CPU_ZERO(&orig);
    CHECK(sched_getaffinity(0, sizeof orig, &orig) == 0);
    int avail[256], n_avail = 0;
    for (int i = 0; i < 256; i++) {
        if (CPU_ISSET(i, &orig)) avail[n_avail++] = i;
    }
    CHECK(n_avail >= 1);

    /* Invalid syntax / disallowed inputs */
    CHECK(pool_parse_cpu_list(NULL, NULL, 0) < 0);
    CHECK(pool_parse_cpu_list("", NULL, 0) < 0);
    CHECK(pool_parse_cpu_list("abc", NULL, 0) < 0);
    CHECK(pool_parse_cpu_list("0,", NULL, 0) < 0);
    CHECK(pool_parse_cpu_list("3-1", NULL, 0) < 0);
    CHECK(pool_parse_cpu_list("99999", NULL, 0) < 0);
    CHECK(pool_create_ex(0, 1, "bad") == NULL);

    /* Valid single/multi CPU list + affinity restoration on pool_destroy */
    char spec[64];
    int parsed[16];
    if (n_avail >= 2) {
        snprintf(spec, sizeof spec, "%d,%d,%d", avail[0], avail[1], avail[0]);
        int cnt = pool_parse_cpu_list(spec, parsed, 16);
        CHECK(cnt == 2);
        CHECK(parsed[0] == avail[0] && parsed[1] == avail[1]);

        pool *p = pool_create_ex(0, 1, spec);
        CHECK(p != NULL);
        CHECK(pool_size(p) == 2);
        cpu_set_t during;
        CPU_ZERO(&during);
        CHECK(sched_getaffinity(0, sizeof during, &during) == 0);
        CHECK(CPU_COUNT(&during) == 1 && CPU_ISSET(avail[0], &during));
        pool_destroy(p);

        cpu_set_t after;
        CPU_ZERO(&after);
        CHECK(sched_getaffinity(0, sizeof after, &after) == 0);
        CHECK(CPU_EQUAL(&orig, &after));

        /* Restricted allowed cpuset should clamp pool_default_threads(). */
        cpu_set_t sub;
        CPU_ZERO(&sub);
        CPU_SET(avail[0], &sub);
        CPU_SET(avail[1], &sub);
        if (sched_setaffinity(0, sizeof sub, &sub) == 0) {
            int def = pool_default_threads();
            CHECK(def >= 1 && def <= 2);
            /* Disallowed CPU must be rejected */
            if (n_avail >= 3) {
                char dis[32];
                snprintf(dis, sizeof dis, "%d", avail[2]);
                CHECK(pool_parse_cpu_list(dis, NULL, 0) < 0);
            }
            sched_setaffinity(0, sizeof orig, &orig);
        }
    } else {
        snprintf(spec, sizeof spec, "%d", avail[0]);
        CHECK(pool_parse_cpu_list(spec, parsed, 16) == 1);
        CHECK(parsed[0] == avail[0]);
    }
}

int main(void) {
    test_modes_and_barriers();
    test_async_submit();
    test_work_stealing();
    test_cpulist_and_affinity();
    DONE("test_pool");
}
