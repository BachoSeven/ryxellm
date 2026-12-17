/* Fork-join thread pool: caller is worker 0; others wait via WAITPKG/pause then park on futex. */
#ifndef XELLM_POOL_H
#define XELLM_POOL_H

typedef void (*pool_fn)(void *ctx, int tid, int nt);
typedef struct pool pool;

pool *pool_create(int nthreads, int pin);   /* nthreads >= 1; pin != 0 pins worker i to CPU order[i] */
pool *pool_create_ex(int nthreads, int pin, const char *cpu_list);
void  pool_destroy(pool *p);
int   pool_size(const pool *p);
void  pool_set_spin(pool *p, int enable);   /* 1 = CPU spin budget, 0 = cap the budget at the lower GPU limit */
void  pool_enter(pool *p);                  /* begin active inference burst (nestable); disables idle park */
void  pool_leave(pool *p);                  /* end active inference burst; parks workers on futex when depth hits 0 */
void  pool_park(pool *p);                   /* hint workers to park on futex immediately (e.g. before long GPU phase) */
int   pool_default_threads(void);           /* online fast cores (skips LP-E island cores on hybrid CPUs) */
int   pool_has_waitpkg(void);               /* 1 if CPU supports WAITPKG (umonitor/umwait) */
const char *pool_wait_mode_name(const pool *p); /* "umwait-c02", "umwait-c01", or "pause" */
/* Parse a CPU list string like "0-5,6,10" against allowed process CPUs.
 * Returns number of CPUs written (<= cap), or -1 on invalid syntax / disallowed CPU. */
int   pool_parse_cpu_list(const char *spec, int *out, int cap);
/* Runs fn on every worker and returns when all are done. Not re-entrant, one caller thread only. */
void  pool_run(pool *p, pool_fn fn, void *ctx);
/* Async launch + join. If caller_participates != 0, caller runs tid=0 of nt;
 * if caller_participates == 0 and nt > 1, followers run tid=0..(nt-2) of (nt-1) concurrently with caller. */
void  pool_submit(pool *p, pool_fn fn, void *ctx, int caller_participates);
void  pool_wait(pool *p);
/* Dynamic work stealing within a pool_run callback: atomically claims [lo, hi) of size <= grain from [0, n).
 * Returns 1 if a chunk was claimed, 0 when all [0, n) have been claimed. */
int   pool_next(pool *p, int n, int grain, int *lo, int *hi);
/* Guided work stealing for hybrid P+E CPUs: claims larger chunks (up to max_grain) early for L2 prefetcher
 * efficiency and fewer atomic steals, tapering down to min_grain near the end to prevent E-core tail stalls. */
int   pool_next_guided(pool *p, int n, int max_grain, int min_grain, int *lo, int *hi);

/* static split of [0,n) into nt contiguous ranges, in units of `grain` */
static inline void pool_range(int n, int tid, int nt, int grain, int *lo, int *hi) {
    int units = (n + grain - 1) / grain;
    int per = units / nt, rem = units % nt;
    int u0 = tid * per + (tid < rem ? tid : rem);
    int u1 = u0 + per + (tid < rem ? 1 : 0);
    *lo = u0 * grain; *hi = u1 * grain; if (*hi > n) *hi = n; if (*lo > n) *lo = n;
}
#endif
