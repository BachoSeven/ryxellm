#define _GNU_SOURCE
#include "pool.h"
#include <errno.h>
#include <limits.h>
#include <linux/futex.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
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
    int cpu_spin_iters;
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

static int read_sysfs_int(const char *path, int *out) {
    FILE *f = fopen(path, "r");
    if (!f) return 0;
    int ok = (fscanf(f, "%d", out) == 1);
    fclose(f);
    return ok;
}

static pthread_once_t g_topo_once = PTHREAD_ONCE_INIT;
static int g_cpu_order[256];
static int g_cpu_count = 1;
static int g_default_nt = 1;

static void pool_discover_cpus_init(void) {
    int ncpu = (int)sysconf(_SC_NPROCESSORS_ONLN);
    if (ncpu <= 1) {
        g_cpu_order[0] = 0;
        g_cpu_count = 1;
        g_default_nt = 1;
        return;
    }
    int lim = ncpu < 256 ? ncpu : 256;
    int perf[256] = { 0 };
    int core_id[256], l2_id[256], has_l3[256] = { 0 }, is_smt[256] = { 0 };
    int max_perf = 0, any_l3 = 0;

    for (int i = 0; i < lim; i++) {
        char path[128];
        int l3_dummy = 0;
        core_id[i] = i;
        l2_id[i] = i;
        snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/acpi_cppc/highest_perf", i);
        if (read_sysfs_int(path, &perf[i]) && perf[i] > max_perf) max_perf = perf[i];
        snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/topology/core_id", i);
        read_sysfs_int(path, &core_id[i]);
        snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/cache/index2/id", i);
        read_sysfs_int(path, &l2_id[i]);
        snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/cache/index3/id", i);
        if (read_sysfs_int(path, &l3_dummy)) { has_l3[i] = 1; any_l3 = 1; }
    }
    if (!any_l3) {
        for (int i = 0; i < lim; i++) has_l3[i] = 1;
    }

    int n_primaries = 0;
    for (int i = 0; i < lim; i++) {
        for (int j = 0; j < i; j++) {
            if (!is_smt[j] && core_id[j] == core_id[i]) { is_smt[i] = 1; break; }
        }
        if (!is_smt[i]) n_primaries++;
    }

    int used[256] = { 0 };
    int pos = 0;
    if (max_perf > 0) {
        int n_pcores = 0, n_ecores = 0, n_e_l2_clusters = 0;
        for (int i = 0; i < lim; i++) {
            if (!is_smt[i] && has_l3[i] && perf[i] == max_perf) {
                g_cpu_order[pos++] = i;
                used[i] = 1;
                n_pcores++;
            }
        }
        int e_clusters[256];
        for (int i = 0; i < lim; i++) {
            if (!is_smt[i] && has_l3[i] && perf[i] < max_perf && perf[i] * 2 >= max_perf) {
                int seen = 0;
                for (int c = 0; c < n_e_l2_clusters; c++) {
                    if (e_clusters[c] == l2_id[i]) { seen = 1; break; }
                }
                if (!seen) e_clusters[n_e_l2_clusters++] = l2_id[i];
                n_ecores++;
            }
        }
        int added_e = 0;
        while (added_e < n_ecores) {
            for (int c = 0; c < n_e_l2_clusters; c++) {
                for (int i = 0; i < lim; i++) {
                    if (!used[i] && !is_smt[i] && has_l3[i] &&
                        perf[i] < max_perf && perf[i] * 2 >= max_perf && l2_id[i] == e_clusters[c]) {
                        g_cpu_order[pos++] = i;
                        used[i] = 1;
                        added_e++;
                        break;
                    }
                }
            }
        }
        for (int i = 0; i < lim; i++) {
            if (!used[i] && !is_smt[i]) { g_cpu_order[pos++] = i; used[i] = 1; }
        }
        for (int i = 0; i < lim; i++) {
            if (!used[i]) { g_cpu_order[pos++] = i; used[i] = 1; }
        }
        if (n_pcores >= 4 && n_ecores > 0 && n_e_l2_clusters > 0) {
            g_default_nt = n_pcores + n_e_l2_clusters;
        } else {
            g_default_nt = (n_pcores + n_ecores) > 0 ? (n_pcores + n_ecores) : lim;
        }
    } else {
        for (int i = 0; i < lim; i++) {
            if (!is_smt[i]) { g_cpu_order[pos++] = i; used[i] = 1; }
        }
        for (int i = 0; i < lim; i++) {
            if (!used[i]) { g_cpu_order[pos++] = i; used[i] = 1; }
        }
        g_default_nt = n_primaries > 0 ? n_primaries : lim;
    }
    g_cpu_count = pos;
}

static void pool_discover_cpus(const int **order_out, int *ncpu_out, int *default_nt_out) {
    pthread_once(&g_topo_once, pool_discover_cpus_init);
    if (order_out) *order_out = g_cpu_order;
    if (ncpu_out) *ncpu_out = g_cpu_count;
    if (default_nt_out) *default_nt_out = g_default_nt;
}

int pool_default_threads(void) {
    int ncpu = (int)sysconf(_SC_NPROCESSORS_ONLN);
    if (ncpu <= 1) return 1;
    int default_nt = 1;
    pool_discover_cpus(NULL, NULL, &default_nt);
    return default_nt;
}

/* Spin ~2.5 ms in user space across CPU operators; during GPU chunks spin ~10 us so back-to-back
 * CPU ops avoid futex syscalls while workers still sleep for >99% of each GPU XMX launch. */
#define WORKER_SPIN_ITERS     250000
#define WORKER_GPU_SPIN_ITERS 2500

static int worker_cpu_spin_iters(void) {
    const char *env = getenv("LFMX_SPIN_ITERS");
    if (!env || !*env || env[strspn(env, "0123456789")] != '\0')
        return WORKER_SPIN_ITERS;
    errno = 0;
    long iters = strtol(env, NULL, 10);
    if (errno == ERANGE || iters > INT_MAX) return WORKER_SPIN_ITERS;
    return (int)iters;
}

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
    p->cpu_spin_iters = worker_cpu_spin_iters();
    atomic_store_explicit(&p->spin_iters, p->cpu_spin_iters, memory_order_relaxed);
    p->th = calloc((size_t)nt, sizeof(pthread_t));
    p->args = calloc((size_t)nt, sizeof *p->args);
    if (!p->th || !p->args) { free(p->th); free(p->args); free(p); return NULL; }
    const int *order = NULL;
    int ord_n = 1;
    pool_discover_cpus(&order, &ord_n, NULL);
    if (pin) {
        cpu_set_t s; CPU_ZERO(&s); CPU_SET(order[0], &s);
        sched_setaffinity(0, sizeof s, &s);
    }
    for (int i = 1; i < nt; i++) {
        p->args[i].p = p; p->args[i].tid = i;
        pthread_create(&p->th[i], NULL, worker, &p->args[i]);
        if (pin) {
            cpu_set_t s; CPU_ZERO(&s); CPU_SET(order[i % ord_n], &s);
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
    if (!p) return;
    int iters = p->cpu_spin_iters;
    if (!enable && iters > WORKER_GPU_SPIN_ITERS) iters = WORKER_GPU_SPIN_ITERS;
    atomic_store_explicit(&p->spin_iters, iters, memory_order_relaxed);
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
