/* Tiny fork-join thread pool: the caller is worker 0; others spin, then yield. */
#ifndef LFMX_POOL_H
#define LFMX_POOL_H

typedef void (*pool_fn)(void *ctx, int tid, int nt);
typedef struct pool pool;

pool *pool_create(int nthreads, int pin);   /* nthreads >= 1; pin != 0 pins worker i to CPU i (best effort) */
void  pool_destroy(pool *p);
int   pool_size(const pool *p);
/* Runs fn on every worker and returns when all are done. Not re-entrant, one caller thread only. */
void  pool_run(pool *p, pool_fn fn, void *ctx);

/* static split of [0,n) into nt contiguous ranges, in units of `grain` */
static inline void pool_range(int n, int tid, int nt, int grain, int *lo, int *hi) {
    int units = (n + grain - 1) / grain;
    int per = units / nt, rem = units % nt;
    int u0 = tid * per + (tid < rem ? tid : rem);
    int u1 = u0 + per + (tid < rem ? 1 : 0);
    *lo = u0 * grain; *hi = u1 * grain; if (*hi > n) *hi = n; if (*lo > n) *lo = n;
}
#endif
