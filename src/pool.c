#define _GNU_SOURCE
#include "pool.h"
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <unistd.h>
#if defined(__x86_64__)
#include <immintrin.h>
#define CPU_RELAX() _mm_pause()
#else
#define CPU_RELAX() ((void)0)
#endif

struct pool {
    int nt;
    pthread_t *th;
    struct warg { struct pool *p; int tid; } *args;
    _Atomic unsigned gen;
    _Atomic int next;
    _Atomic int done;
    _Atomic int quit;
    pool_fn fn; void *ctx;
};

int pool_default_threads(void) {
    int ncpu = (int)sysconf(_SC_NPROCESSORS_ONLN);
    if (ncpu <= 1) return 1;
    int max_perf = 0, perf[256] = { 0 };
    int lim = ncpu < 256 ? ncpu : 256;
    for (int i = 0; i < lim; i++) {
        char path[128];
        snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/acpi_cppc/highest_perf", i);
        FILE *f = fopen(path, "r");
        if (f) {
            if (fscanf(f, "%d", &perf[i]) == 1 && perf[i] > max_perf) max_perf = perf[i];
            fclose(f);
        }
    }
    if (max_perf <= 0) return ncpu;
    int fast = 0;
    for (int i = 0; i < lim; i++) if (perf[i] * 2 >= max_perf) fast++;
    return fast > 0 ? fast : ncpu;
}

static void wait_gen(struct pool *p, unsigned last) {
    int spins = 0;
    while (atomic_load_explicit(&p->gen, memory_order_acquire) == last) {
        if (spins < 4000) { CPU_RELAX(); spins++; }
        else if (spins < 4200) { sched_yield(); spins++; }
        else { struct timespec ts = { 0, 50000 }; nanosleep(&ts, NULL); }
    }
}

static void *worker(void *v) {
    struct warg *a = v; struct pool *p = a->p;
    unsigned last = 0;
    for (;;) {
        wait_gen(p, last);
        last = atomic_load_explicit(&p->gen, memory_order_acquire);
        if (atomic_load_explicit(&p->quit, memory_order_relaxed)) return NULL;
        p->fn(p->ctx, a->tid, p->nt);
        atomic_fetch_add_explicit(&p->done, 1, memory_order_release);
    }
}

pool *pool_create(int nt, int pin) {
    if (nt < 1) nt = 1;
    struct pool *p = calloc(1, sizeof *p);
    if (!p) return NULL;
    p->nt = nt;
    p->th = calloc((size_t)nt, sizeof(pthread_t));
    p->args = calloc((size_t)nt, sizeof *p->args);
    if (!p->th || !p->args) { free(p->th); free(p->args); free(p); return NULL; }
    if (pin) {
        cpu_set_t s; CPU_ZERO(&s); CPU_SET(0, &s);
        sched_setaffinity(0, sizeof s, &s);
    }
    for (int i = 1; i < nt; i++) {
        p->args[i].p = p; p->args[i].tid = i;
        pthread_create(&p->th[i], NULL, worker, &p->args[i]);
        if (pin) {
            cpu_set_t s; CPU_ZERO(&s); CPU_SET(i, &s);
            pthread_setaffinity_np(p->th[i], sizeof s, &s);
        }
    }
    return p;
}

void pool_destroy(pool *p) {
    if (!p) return;
    atomic_store(&p->quit, 1);
    atomic_fetch_add_explicit(&p->gen, 1, memory_order_release);
    for (int i = 1; i < p->nt; i++) pthread_join(p->th[i], NULL);
    free(p->th); free(p->args); free(p);
}

int pool_size(const pool *p) { return p->nt; }

void pool_run(pool *p, pool_fn fn, void *ctx) {
    p->fn = fn; p->ctx = ctx;
    atomic_store_explicit(&p->next, 0, memory_order_relaxed);
    if (p->nt == 1) { fn(ctx, 0, 1); return; }
    atomic_store_explicit(&p->done, 0, memory_order_relaxed);
    atomic_fetch_add_explicit(&p->gen, 1, memory_order_release);
    fn(ctx, 0, p->nt);
    int spins = 0;
    while (atomic_load_explicit(&p->done, memory_order_acquire) != p->nt - 1) {
        if (spins < 100000) { CPU_RELAX(); spins++; } else sched_yield();
    }
}

int pool_next(pool *p, int n, int grain, int *lo, int *hi) {
    int i = atomic_fetch_add_explicit(&p->next, grain, memory_order_relaxed);
    if (i >= n) return 0;
    *lo = i;
    *hi = i + grain < n ? i + grain : n;
    return 1;
}
