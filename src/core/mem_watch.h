/* Weight warmup and RAM residency watcher (2-primitive: mincore + /proc/meminfo). */
#ifndef XELLM_MEM_WATCH_H
#define XELLM_MEM_WATCH_H

#include "model.h"
#include <stddef.h>
#include <stdint.h>

#define MEMW_MAX_PIECES           64
#define MEMW_DEFAULT_PIECES       48
#define MEMW_HEADROOM_BYTES       ((size_t)2ULL << 30) /* 2 GiB MemAvailable safety floor */
#define MEMW_RESIDENT_THRESH_PCT  95
#define MEMW_COOLDOWN_SEC         30.0

typedef enum {
    MEMW_OK = 0,
    MEMW_EVICTED = 1,
    MEMW_LOW_HEADROOM = 2
} memw_result;

typedef struct {
    const void *base;
    size_t      len;
    int         is_anon;
} memw_range;

typedef struct {
    memw_result result;
    int         n_pieces;
    uint8_t     pieces[MEMW_MAX_PIECES]; /* 0..100% resident per piece */
    int         res_pct;                 /* 0..100% overall residency */
    size_t      resident_bytes;
    size_t      total_bytes;
    size_t      missing_bytes;
    size_t      avail_bytes;
} memw_status;

typedef struct {
    size_t      warmed_bytes;
    size_t      total_bytes;
    int         pieces_warmed;
    int         pieces_skipped;
    int         low_headroom;
    double      elapsed_sec;
    memw_status after;
} memw_rewarm_stats;

typedef void (*memw_progress_fn)(void *user, const uint8_t *pieces, int n_pieces,
                                 size_t done_bytes, size_t total_bytes);

typedef struct {
    memw_range *ranges;
    size_t     *range_offs; /* prefix byte offsets (n_ranges + 1 entries) */
    int         n_ranges;
    size_t      total_bytes;
    size_t      anon_bytes;
    size_t      file_bytes;
    int         n_pieces;

    uint8_t     pieces[MEMW_MAX_PIECES];

    double      cooldown_sec;
    int         has_last_rewarm;
    double      last_rewarm_t;
    int         has_last_spike;
    double      last_spike_t;

    /* Per-token latency watchdog state */
    int         tok_count;
    int         spike_consec;
    double      ewma_ms;
    double      recent_ms[16];
    int         recent_n;
    int         recent_head;

    /* Optional overrides for deterministic unit testing */
    int         use_avail_override;
    size_t      avail_bytes_override;
    int         use_now_override;
    double      now_override;
    int         nthreads;
} memw_state;

/* Parse XELLM_MEM_WATCH env var once at init (1 = on, 0 = off). Default ON on Linux. */
int         memw_env_default(void);

int         memw_init(memw_state *s, const memw_range *ranges, int n_ranges, int n_pieces);
int         memw_init_model(memw_state *s, const xellm_model *m, int n_pieces);
void        memw_free(memw_state *s);

memw_result memw_sample(memw_state *s, memw_status *out);

/* Per-token latency watchdog: warms up for 8 tokens, then returns 1 when 4 consecutive
 * tokens exceed 5.0 * baseline_ms and cooldown (30s) has elapsed. */
int         memw_observe_tok_ms(memw_state *s, double tok_ms);
void        memw_reset_watchdog(memw_state *s);

/* Cooldown gate (30s) so re-warms and notices never spam. */
int         memw_rewarm_allowed(const memw_state *s);
void        memw_mark_cooldown(memw_state *s);

/* Re-warm cold pieces (< 95% resident) via MADV_WILLNEED + multi-threaded 4 KiB-stride read. */
memw_result memw_rewarm(memw_state *s, memw_progress_fn cb, void *user, memw_rewarm_stats *stats);

/* Format a human-readable size (e.g. "1.82 GiB" or "512 MiB"). */
void        memw_format_size(size_t bytes, char *buf, size_t cap);

/* Deterministic test hooks. */
void        memw_set_avail_override(memw_state *s, int enable, size_t avail_bytes);
void        memw_set_now_override(memw_state *s, int enable, double now_sec);

#endif /* XELLM_MEM_WATCH_H */
