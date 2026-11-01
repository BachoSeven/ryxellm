#define _GNU_SOURCE
#include "pool.h"
#include <limits.h>
#include <linux/futex.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/syscall.h>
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
    pool_fn fn;
    void *ctx;
    _Atomic int quit;
    _Atomic int spin_iters;
    _Alignas(64) _Atomic unsigned gen;
    _Atomic int sleepers;
    _Alignas(64) _Atomic int next;
    _Alignas(64) _Atomic int done;
};

static inline void futex_wait(_Atomic unsigned *addr, unsigned val) {
    syscall(SYS_futex, (unsigned *)addr, FUTEX_WAIT_PRIVATE, val, NULL, NULL, 0);
}
static inline void futex_wake(_Atomic unsigned *addr) {
    syscall(SYS_futex, (unsigned *)addr, FUTEX_WAKE_PRIVATE, INT_MAX, NULL, NULL, 0);
}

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

/* Spin ~2.5 ms in user space across CPU operators; during GPU chunks spin ~10 us so back-to-back
 * CPU ops avoid futex syscalls while workers still sleep for >99% of each GPU XMX launch. */
#define WORKER_SPIN_ITERS     250000
#define WORKER_GPU_SPIN_ITERS 2500

static void wait_gen(struct pool *p, unsigned last) {
    int spins = 0;
    while (atomic_load_explicit(&p->gen, memory_order_acquire) == last) {
        if (spins < atomic_load_explicit(&p->spin_iters, memory_order_relaxed)) {
            CPU_RELAX();
            spins++;
        } else {
            atomic_fetch_add_explicit(&p->sleepers, 1, memory_order_seq_cst);
            if (atomic_load_explicit(&p->gen, memory_order_acquire) == last)
                futex_wait(&p->gen, last);
            atomic_fetch_sub_explicit(&p->sleepers, 1, memory_order_relaxed);
        }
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
    struct pool *p = NULL;
    if (posix_memalign((void **)&p, 64, sizeof *p)) return NULL;
    __builtin_memset(p, 0, sizeof *p);
    p->nt = nt;
    atomic_store_explicit(&p->spin_iters, WORKER_SPIN_ITERS, memory_order_relaxed);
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
    atomic_fetch_add_explicit(&p->gen, 1, memory_order_seq_cst);
    if (atomic_load_explicit(&p->sleepers, memory_order_seq_cst) > 0)
        futex_wake(&p->gen);
    for (int i = 1; i < p->nt; i++) pthread_join(p->th[i], NULL);
    free(p->th); free(p->args); free(p);
}

int pool_size(const pool *p) { return p->nt; }
void pool_set_spin(pool *p, int enable) {
    if (p) atomic_store_explicit(&p->spin_iters, enable ? WORKER_SPIN_ITERS : WORKER_GPU_SPIN_ITERS, memory_order_relaxed);
}

void pool_run(pool *p, pool_fn fn, void *ctx) {
    p->fn = fn; p->ctx = ctx;
    atomic_store_explicit(&p->next, 0, memory_order_relaxed);
    if (p->nt == 1) { fn(ctx, 0, 1); return; }
    atomic_store_explicit(&p->done, 0, memory_order_relaxed);
    atomic_fetch_add_explicit(&p->gen, 1, memory_order_seq_cst);
    if (atomic_load_explicit(&p->sleepers, memory_order_seq_cst) > 0)
        futex_wake(&p->gen);
    fn(ctx, 0, p->nt);
    int spins = 0;
    while (atomic_load_explicit(&p->done, memory_order_acquire) != p->nt - 1) {
        if (spins < 1000000) { CPU_RELAX(); spins++; } else sched_yield();
    }
}

int pool_next(pool *p, int n, int grain, int *lo, int *hi) {
    int i = atomic_fetch_add_explicit(&p->next, grain, memory_order_relaxed);
    if (i >= n) return 0;
    *lo = i;
    *hi = i + grain < n ? i + grain : n;
    return 1;
}

int pool_next_guided(pool *p, int n, int max_grain, int min_grain, int *lo, int *hi) {
    int cur = atomic_load_explicit(&p->next, memory_order_relaxed);
    for (;;) {
        if (cur >= n) return 0;
        int rem = n - cur;
        int g = rem / (4 * p->nt);
        if (min_grain > 1) g = (g / min_grain) * min_grain;
        if (g < min_grain) g = min_grain;
        if (g > max_grain) g = max_grain;
        if (g > rem) g = rem;
        if (atomic_compare_exchange_weak_explicit(&p->next, &cur, cur + g,
                                                  memory_order_relaxed, memory_order_relaxed)) {
            *lo = cur;
            *hi = cur + g;
            return 1;
        }
    }
}
