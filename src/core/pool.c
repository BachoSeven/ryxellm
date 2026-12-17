#define _GNU_SOURCE
#include "pool.h"
#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <linux/futex.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <unistd.h>
#if defined(__x86_64__)
#include <cpuid.h>
#include <immintrin.h>
#include <x86intrin.h>
#define CPU_RELAX() _mm_pause()
#else
#define CPU_RELAX() ((void)0)
#endif

enum pool_wait_mode {
    WAIT_PAUSE = 0,
    WAIT_UMWAIT_C01 = 1,
    WAIT_UMWAIT_C02 = 2
};

struct pool_lane {
    _Alignas(64) _Atomic unsigned done_gen;
};

struct pool {
    int n_threads;
    pthread_t *threads;
    struct pool_worker_arg { struct pool *pool; int tid; } *args;
    struct pool_lane *lanes;
    pool_fn work_fn;
    void *ctx;
    int caller_participates;
    int in_flight;
    int active_depth;
    int wait_mode;
    int cpu_spin_iters;
    int has_orig_mask;
    cpu_set_t orig_mask;
    unsigned target_gen;
    _Atomic int quit;
    _Atomic int spin_iters;
    _Atomic int park_req;
    _Alignas(64) _Atomic unsigned gen;
    _Atomic int sleepers;
    _Alignas(64) _Atomic int next;
};

static inline void futex_wait(_Atomic unsigned *addr, unsigned val) {
    syscall(SYS_futex, (unsigned *)addr, FUTEX_WAIT_PRIVATE, val, NULL, NULL, 0);
}
static inline void futex_wake(_Atomic unsigned *addr) {
    syscall(SYS_futex, (unsigned *)addr, FUTEX_WAKE_PRIVATE, INT_MAX, NULL, NULL, 0);
}

#if defined(__x86_64__)
static int detect_waitpkg_hw(void) {
    unsigned eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (__get_cpuid_max(0, NULL) < 7) return 0;
    __cpuid_count(7, 0, eax, ebx, ecx, edx);
    return (int)((ecx >> 5) & 1u);
}

__attribute__((target("waitpkg")))
static inline void waitpkg_wait_u32(const _Atomic unsigned *addr, unsigned expected,
                                    unsigned ctrl, uint64_t tsc_budget) {
    _umonitor((void *)addr);
    if (atomic_load_explicit(addr, memory_order_acquire) == expected) {
        (void)_umwait(ctrl, __rdtsc() + tsc_budget);
    }
}
#else
static int detect_waitpkg_hw(void) { return 0; }
#endif

int pool_has_waitpkg(void) {
    static int cached = -1;
    if (cached < 0) cached = detect_waitpkg_hw();
    return cached;
}

static int resolve_wait_mode(void) {
    const int hw = pool_has_waitpkg();
    const char *env = getenv("XELLM_WAIT");
    if (env && *env) {
        if (!strcmp(env, "pause") || !strcmp(env, "spin") || !strcmp(env, "0"))
            return WAIT_PAUSE;
        if (!strcmp(env, "umwait-c01") || !strcmp(env, "c01"))
            return hw ? WAIT_UMWAIT_C01 : WAIT_PAUSE;
        if (!strcmp(env, "umwait-c02") || !strcmp(env, "c02") || !strcmp(env, "umwait") || !strcmp(env, "1"))
            return hw ? WAIT_UMWAIT_C02 : WAIT_PAUSE;
    }
    return hw ? WAIT_UMWAIT_C02 : WAIT_PAUSE;
}

const char *pool_wait_mode_name(const pool *p) {
    int m = p ? p->wait_mode : resolve_wait_mode();
    if (m == WAIT_UMWAIT_C02) return "umwait-c02";
    if (m == WAIT_UMWAIT_C01) return "umwait-c01";
    return "pause";
}

static int read_sysfs_int(const char *path, int *out) {
    FILE *f = fopen(path, "r");
    if (!f) return 0;
    int ok = (fscanf(f, "%d", out) == 1);
    fclose(f);
    return ok;
}

static int parse_cpulist_raw(const char *spec, int *out, int cap, const cpu_set_t *allowed) {
    if (!spec || !*spec) return -1;
    unsigned char seen[CPU_SETSIZE];
    memset(seen, 0, sizeof seen);
    int count = 0;
    const char *s = spec;
    while (*s) {
        while (*s == ' ' || *s == '\t' || *s == '\n' || *s == '\r') s++;
        if (!*s) break;
        if (!isdigit((unsigned char)*s)) return -1;
        char *end = NULL;
        errno = 0;
        long a = strtol(s, &end, 10);
        if (errno == ERANGE || end == s || a < 0 || a >= CPU_SETSIZE) return -1;
        long b = a;
        s = end;
        if (*s == '-') {
            s++;
            if (!isdigit((unsigned char)*s)) return -1;
            errno = 0;
            b = strtol(s, &end, 10);
            if (errno == ERANGE || end == s || b < a || b >= CPU_SETSIZE) return -1;
            s = end;
        }
        while (*s == ' ' || *s == '\t' || *s == '\n' || *s == '\r') s++;
        if (*s == ',') {
            s++;
            while (*s == ' ' || *s == '\t' || *s == '\n' || *s == '\r') s++;
            if (!*s) return -1; /* reject trailing comma */
        } else if (*s != '\0') {
            return -1;
        }
        for (long cpu = a; cpu <= b; cpu++) {
            if (allowed && !CPU_ISSET((int)cpu, allowed)) return -1;
            if (!seen[cpu]) {
                seen[cpu] = 1;
                if (out && count < cap) out[count] = (int)cpu;
                count++;
            }
        }
    }
    return count > 0 ? count : -1;
}

static int read_sysfs_cpuset(const char *path, cpu_set_t *set) {
    FILE *f = fopen(path, "r");
    if (!f) return 0;
    char buf[256];
    int ok = (fgets(buf, sizeof buf, f) != NULL);
    fclose(f);
    if (!ok) return 0;
    int cpus[256];
    int n = parse_cpulist_raw(buf, cpus, 256, NULL);
    if (n <= 0) return 0;
    CPU_ZERO(set);
    for (int i = 0; i < n && i < 256; i++) CPU_SET(cpus[i], set);
    return 1;
}

int pool_parse_cpu_list(const char *spec, int *out, int cap) {
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    if (sched_getaffinity(0, sizeof allowed, &allowed) != 0)
        return parse_cpulist_raw(spec, out, cap, NULL);
    return parse_cpulist_raw(spec, out, cap, &allowed);
}

/* Cached hardware topology attributes per logical CPU (up to 256). */
enum { CORE_UNKNOWN = 0, CORE_LPE = 1, CORE_E = 2, CORE_P = 3 };

static pthread_once_t g_hw_once = PTHREAD_ONCE_INIT;
static int g_hw_ncpu = 1;
static int g_hw_type[256];
static int g_hw_l2[256];
static int g_hw_has_l3[256];
static int g_hw_is_smt[256];
static int g_hw_has_hybrid = 0;

static void pool_hw_topo_init(void) {
    int ncpu = (int)sysconf(_SC_NPROCESSORS_ONLN);
    if (ncpu < 1) ncpu = 1;
    if (ncpu > 256) ncpu = 256;
    g_hw_ncpu = ncpu;

    cpu_set_t pmu_core, pmu_atom;
    int has_pmu_core = read_sysfs_cpuset("/sys/devices/cpu_core/cpus", &pmu_core);
    int has_pmu_atom = read_sysfs_cpuset("/sys/devices/cpu_atom/cpus", &pmu_atom);
    int use_pmu = (has_pmu_core || has_pmu_atom);

    int perf[256] = { 0 };
    int core_id[256];
    int max_perf = 0, any_l3 = 0;

    for (int i = 0; i < ncpu; i++) {
        char path[128];
        int l3_dummy = 0;
        core_id[i] = i;
        g_hw_l2[i] = i;
        g_hw_has_l3[i] = 0;
        g_hw_is_smt[i] = 0;
        g_hw_type[i] = CORE_UNKNOWN;

        snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/acpi_cppc/highest_perf", i);
        if (read_sysfs_int(path, &perf[i]) && perf[i] > max_perf) max_perf = perf[i];
        snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/topology/core_id", i);
        read_sysfs_int(path, &core_id[i]);
        snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/cache/index2/id", i);
        read_sysfs_int(path, &g_hw_l2[i]);
        snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/cache/index3/id", i);
        if (read_sysfs_int(path, &l3_dummy)) { g_hw_has_l3[i] = 1; any_l3 = 1; }

        /* Primary SMT check via thread_siblings_list: lowest CPU in sibling group is primary. */
        cpu_set_t sibs;
        snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list", i);
        if (read_sysfs_cpuset(path, &sibs)) {
            for (int j = 0; j < i; j++) {
                if (CPU_ISSET(j, &sibs)) { g_hw_is_smt[i] = 1; break; }
            }
        }
    }
    if (!any_l3) {
        for (int i = 0; i < ncpu; i++) g_hw_has_l3[i] = 1;
    }
    /* Fallback SMT deduplication by core_id if thread_siblings_list wasn't present. */
    for (int i = 0; i < ncpu; i++) {
        if (g_hw_is_smt[i]) continue;
        for (int j = 0; j < i; j++) {
            if (!g_hw_is_smt[j] && core_id[j] == core_id[i]) {
                /* Only mark SMT if they also share L2 (avoids false hits across packages/clusters). */
                if (g_hw_l2[j] == g_hw_l2[i]) { g_hw_is_smt[i] = 1; break; }
            }
        }
    }

    if (use_pmu) {
        g_hw_has_hybrid = 1;
        for (int i = 0; i < ncpu; i++) {
            if (has_pmu_core && CPU_ISSET(i, &pmu_core))
                g_hw_type[i] = CORE_P;
            else if (has_pmu_atom && CPU_ISSET(i, &pmu_atom))
                g_hw_type[i] = g_hw_has_l3[i] ? CORE_E : CORE_LPE;
            else
                g_hw_type[i] = g_hw_has_l3[i] ? CORE_E : CORE_LPE;
        }
    } else if (max_perf > 0) {
        int distinct_tiers = 0;
        for (int i = 0; i < ncpu; i++) {
            if (g_hw_has_l3[i] && perf[i] == max_perf) {
                g_hw_type[i] = CORE_P;
            } else if (g_hw_has_l3[i] && perf[i] * 2 >= max_perf) {
                g_hw_type[i] = CORE_E;
                distinct_tiers = 1;
            } else {
                g_hw_type[i] = CORE_LPE;
                distinct_tiers = 1;
            }
        }
        g_hw_has_hybrid = distinct_tiers;
    } else {
        g_hw_has_hybrid = 0;
        for (int i = 0; i < ncpu; i++) g_hw_type[i] = CORE_P;
    }
}

static void pool_order_for_allowed(int order_out[256], int *count_out, int *default_nt_out) {
    pthread_once(&g_hw_once, pool_hw_topo_init);

    cpu_set_t allowed;
    int have_mask = (sched_getaffinity(0, sizeof allowed, &allowed) == 0);
    int allowed_list[256], n_allow = 0;
    for (int i = 0; i < g_hw_ncpu; i++) {
        if (!have_mask || CPU_ISSET(i, &allowed)) allowed_list[n_allow++] = i;
    }
    if (n_allow == 0) {
        order_out[0] = 0;
        if (count_out) *count_out = 1;
        if (default_nt_out) *default_nt_out = 1;
        return;
    }

    int used[256] = { 0 };
    int pos = 0;
    int n_p = 0, n_e = 0, n_e_clusters = 0, n_prim = 0;

    for (int k = 0; k < n_allow; k++) {
        int cpu = allowed_list[k];
        if (!g_hw_is_smt[cpu]) n_prim++;
    }

    if (g_hw_has_hybrid) {
        /* 1. Primary P-cores */
        for (int k = 0; k < n_allow; k++) {
            int cpu = allowed_list[k];
            if (!g_hw_is_smt[cpu] && g_hw_type[cpu] == CORE_P) {
                order_out[pos++] = cpu;
                used[cpu] = 1;
                n_p++;
            }
        }
        /* 2. Primary E-cores, round-robin across L2 clusters */
        int e_clusters[256];
        for (int k = 0; k < n_allow; k++) {
            int cpu = allowed_list[k];
            if (!g_hw_is_smt[cpu] && g_hw_type[cpu] == CORE_E) {
                int seen = 0;
                for (int c = 0; c < n_e_clusters; c++) {
                    if (e_clusters[c] == g_hw_l2[cpu]) { seen = 1; break; }
                }
                if (!seen) e_clusters[n_e_clusters++] = g_hw_l2[cpu];
                n_e++;
            }
        }
        int added_e = 0;
        while (added_e < n_e) {
            for (int c = 0; c < n_e_clusters; c++) {
                for (int k = 0; k < n_allow; k++) {
                    int cpu = allowed_list[k];
                    if (!used[cpu] && !g_hw_is_smt[cpu] && g_hw_type[cpu] == CORE_E &&
                        g_hw_l2[cpu] == e_clusters[c]) {
                        order_out[pos++] = cpu;
                        used[cpu] = 1;
                        added_e++;
                        break;
                    }
                }
            }
        }
        /* 3. Remaining primaries (LP-E), then SMT siblings */
        for (int k = 0; k < n_allow; k++) {
            int cpu = allowed_list[k];
            if (!used[cpu] && !g_hw_is_smt[cpu]) { order_out[pos++] = cpu; used[cpu] = 1; }
        }
        for (int k = 0; k < n_allow; k++) {
            int cpu = allowed_list[k];
            if (!used[cpu]) { order_out[pos++] = cpu; used[cpu] = 1; }
        }
        int def_nt;
        if (n_p >= 4 && n_e > 0 && n_e_clusters > 0)
            def_nt = n_p + n_e_clusters;
        else if (n_p + n_e > 0)
            def_nt = n_p + n_e;
        else
            def_nt = n_prim > 0 ? n_prim : n_allow;
        if (default_nt_out) *default_nt_out = def_nt;
    } else {
        for (int k = 0; k < n_allow; k++) {
            int cpu = allowed_list[k];
            if (!g_hw_is_smt[cpu]) { order_out[pos++] = cpu; used[cpu] = 1; }
        }
        for (int k = 0; k < n_allow; k++) {
            int cpu = allowed_list[k];
            if (!used[cpu]) { order_out[pos++] = cpu; used[cpu] = 1; }
        }
        if (default_nt_out) *default_nt_out = n_prim > 0 ? n_prim : n_allow;
    }
    if (count_out) *count_out = pos;
}

int pool_default_threads(void) {
    int order[256], count = 1, def_nt = 1;
    pool_order_for_allowed(order, &count, &def_nt);
    return def_nt > 0 ? def_nt : 1;
}

/* Spin ~2.5 ms in user space across CPU operators; during GPU chunks spin ~10-25 us so back-to-back
 * CPU ops avoid futex syscalls while workers still sleep for >99% of each GPU XMX launch. */
#define WORKER_SPIN_ITERS     250000
#define WORKER_GPU_SPIN_ITERS 2500

static int worker_cpu_spin_iters(void) {
    const char *env = getenv("XELLM_SPIN_ITERS");
    if (!env || !*env || env[strspn(env, "0123456789")] != '\0')
        return WORKER_SPIN_ITERS;
    errno = 0;
    long iters = strtol(env, NULL, 10);
    if (errno == ERANGE || iters > INT_MAX) return WORKER_SPIN_ITERS;
    return (int)iters;
}

static void wait_gen(struct pool *p, unsigned last) {
    int spins = 0;
#if defined(__x86_64__)
    const int wmode = p->wait_mode;
    const unsigned umwait_ctrl = (wmode == WAIT_UMWAIT_C01) ? 1u : 0u;
    uint64_t t0 = 0;
    int have_t0 = 0;
#endif
    while (atomic_load_explicit(&p->gen, memory_order_acquire) == last) {
        int budget = atomic_load_explicit(&p->spin_iters, memory_order_relaxed);
        int park = atomic_load_explicit(&p->park_req, memory_order_acquire);
        if (!park && budget > 0) {
#if defined(__x86_64__)
            if (wmode != WAIT_PAUSE) {
                if (spins < 64 && spins < budget) {
                    CPU_RELAX();
                    spins++;
                    continue;
                }
                if (!have_t0) { t0 = __rdtsc(); have_t0 = 1; }
                uint64_t budget_tsc = (uint64_t)budget * 30ULL;
                if ((__rdtsc() - t0) < budget_tsc) {
                    waitpkg_wait_u32(&p->gen, last, umwait_ctrl, 65536ULL);
                    continue;
                }
            } else
#endif
            if (spins < budget) {
                CPU_RELAX();
                spins++;
                continue;
            }
        }
        atomic_fetch_add_explicit(&p->sleepers, 1, memory_order_seq_cst);
        if (atomic_load_explicit(&p->gen, memory_order_acquire) == last)
            futex_wait(&p->gen, last);
        atomic_fetch_sub_explicit(&p->sleepers, 1, memory_order_relaxed);
        spins = 0;
#if defined(__x86_64__)
        have_t0 = 0;
#endif
    }
}

static void *worker(void *v) {
    struct pool_worker_arg *a = v;
    struct pool *p = a->pool;
    unsigned last = 0;
    for (;;) {
        wait_gen(p, last);
        last = atomic_load_explicit(&p->gen, memory_order_acquire);
        if (atomic_load_explicit(&p->quit, memory_order_relaxed)) return NULL;
        int cp = p->caller_participates;
        int w_tid = cp ? a->tid : (a->tid - 1);
        int w_nt  = cp ? p->n_threads : (p->n_threads - 1);
        p->work_fn(p->ctx, w_tid, w_nt);
        atomic_store_explicit(&p->lanes[a->tid].done_gen, last, memory_order_release);
    }
}

pool *pool_create_ex(int nt, int pin, const char *cpu_list) {
    int order[256];
    int ord_n = 0;
    int explicit_list = (cpu_list != NULL && cpu_list[0] != '\0');
    if (explicit_list) {
        ord_n = pool_parse_cpu_list(cpu_list, order, 256);
        if (ord_n <= 0) return NULL;
        if (nt <= 0) nt = ord_n;
        pin = 1; /* --cpu-list implies pinning to the requested CPUs */
    } else {
        int def_nt = 1;
        pool_order_for_allowed(order, &ord_n, &def_nt);
        if (nt <= 0) nt = def_nt;
    }
    if (nt < 1) nt = 1;

    struct pool *p = NULL;
    if (posix_memalign((void **)&p, 64, sizeof *p)) return NULL;
    memset(p, 0, sizeof *p);
    p->n_threads = nt;
    p->wait_mode = resolve_wait_mode();
    p->cpu_spin_iters = worker_cpu_spin_iters();
    atomic_store_explicit(&p->spin_iters, p->cpu_spin_iters, memory_order_relaxed);

    p->threads = calloc((size_t)nt, sizeof(pthread_t));
    p->args = calloc((size_t)nt, sizeof *p->args);
    if (posix_memalign((void **)&p->lanes, 64, (size_t)nt * sizeof(struct pool_lane)) != 0)
        p->lanes = NULL;
    if (!p->threads || !p->args || !p->lanes) {
        free(p->lanes); free(p->threads); free(p->args); free(p);
        return NULL;
    }
    memset(p->lanes, 0, (size_t)nt * sizeof(struct pool_lane));

    if (pin && ord_n > 0) {
        CPU_ZERO(&p->orig_mask);
        if (sched_getaffinity(0, sizeof p->orig_mask, &p->orig_mask) == 0)
            p->has_orig_mask = 1;
        cpu_set_t s; CPU_ZERO(&s); CPU_SET(order[0], &s);
        sched_setaffinity(0, sizeof s, &s);
    }
    for (int i = 1; i < nt; i++) {
        p->args[i].pool = p;
        p->args[i].tid = i;
        pthread_create(&p->threads[i], NULL, worker, &p->args[i]);
        if (pin && ord_n > 0) {
            cpu_set_t s; CPU_ZERO(&s); CPU_SET(order[i % ord_n], &s);
            pthread_setaffinity_np(p->threads[i], sizeof s, &s);
        }
    }
    return p;
}

pool *pool_create(int nt, int pin) {
    return pool_create_ex(nt, pin, NULL);
}

void pool_destroy(pool *p) {
    if (!p) return;
    if (p->in_flight) pool_wait(p);
    atomic_store_explicit(&p->quit, 1, memory_order_relaxed);
    atomic_store_explicit(&p->park_req, 0, memory_order_relaxed);
    atomic_fetch_add_explicit(&p->gen, 1, memory_order_seq_cst);
    if (atomic_load_explicit(&p->sleepers, memory_order_seq_cst) > 0)
        futex_wake(&p->gen);
    for (int i = 1; i < p->n_threads; i++) pthread_join(p->threads[i], NULL);
    if (p->has_orig_mask)
        sched_setaffinity(0, sizeof p->orig_mask, &p->orig_mask);
    free(p->lanes);
    free(p->threads);
    free(p->args);
    free(p);
}

int pool_size(const pool *p) { return p ? p->n_threads : 0; }

void pool_set_spin(pool *p, int enable) {
    if (!p) return;
    int iters = p->cpu_spin_iters;
    if (!enable && iters > WORKER_GPU_SPIN_ITERS) iters = WORKER_GPU_SPIN_ITERS;
    atomic_store_explicit(&p->spin_iters, iters, memory_order_relaxed);
}

void pool_enter(pool *p) {
    if (!p) return;
    if (p->active_depth++ == 0)
        atomic_store_explicit(&p->park_req, 0, memory_order_release);
}

void pool_leave(pool *p) {
    if (!p || p->active_depth <= 0) return;
    if (--p->active_depth == 0)
        atomic_store_explicit(&p->park_req, 1, memory_order_release);
}

void pool_park(pool *p) {
    if (!p) return;
    atomic_store_explicit(&p->park_req, 1, memory_order_release);
}

void pool_submit(pool *p, pool_fn fn, void *ctx, int caller_participates) {
    if (!p || !fn) return;
    if (p->in_flight) pool_wait(p);
    p->work_fn = fn;
    p->ctx = ctx;
    p->caller_participates = caller_participates ? 1 : 0;
    atomic_store_explicit(&p->next, 0, memory_order_relaxed);
    if (p->n_threads == 1) {
        fn(ctx, 0, 1);
        return;
    }
    atomic_store_explicit(&p->park_req, 0, memory_order_relaxed);
    unsigned next_gen = atomic_fetch_add_explicit(&p->gen, 1, memory_order_seq_cst) + 1u;
    p->target_gen = next_gen;
    p->in_flight = 1;
    if (atomic_load_explicit(&p->sleepers, memory_order_seq_cst) > 0)
        futex_wake(&p->gen);
    if (caller_participates)
        fn(ctx, 0, p->n_threads);
}

void pool_wait(pool *p) {
    if (!p || !p->in_flight) return;
    const unsigned want = p->target_gen;
#if defined(__x86_64__)
    const int wmode = p->wait_mode;
    const unsigned umwait_ctrl = (wmode == WAIT_UMWAIT_C01) ? 1u : 0u;
#endif
    for (int i = 1; i < p->n_threads; i++) {
        _Atomic unsigned *lane = &p->lanes[i].done_gen;
        int spins = 0;
        unsigned cur;
        while ((cur = atomic_load_explicit(lane, memory_order_acquire)) != want) {
#if defined(__x86_64__)
            if (wmode != WAIT_PAUSE && spins >= 64 && spins < 576) {
                waitpkg_wait_u32(lane, cur, umwait_ctrl, 32768ULL);
                spins++;
                continue;
            }
#endif
            if (spins < 1000000) {
                CPU_RELAX();
                spins++;
            } else {
                sched_yield();
            }
        }
    }
    p->in_flight = 0;
}

void pool_run(pool *p, pool_fn fn, void *ctx) {
    pool_submit(p, fn, ctx, 1);
    pool_wait(p);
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
    int nt = p->caller_participates ? p->n_threads : (p->n_threads > 1 ? p->n_threads - 1 : 1);
    for (;;) {
        if (cur >= n) return 0;
        int rem = n - cur;
        int g = rem / (4 * nt);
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
