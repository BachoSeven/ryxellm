/* Unit and integration tests for src/core/mem_watch.c (mincore residency, re-warm, headroom, watchdog). */
#define _GNU_SOURCE
#include "mem_watch.h"
#include "synth.h"
#include "check.h"
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

typedef struct {
    int    calls;
    size_t last_done;
    size_t last_total;
    int    monotonic;
    int    n_pieces;
    uint8_t final_pieces[MEMW_MAX_PIECES];
} prog_audit;

static void on_prog(void *user, const uint8_t *pieces, int n_pieces,
                    size_t done_bytes, size_t total_bytes) {
    prog_audit *pa = (prog_audit *)user;
    if (pa->calls > 0 && done_bytes < pa->last_done) pa->monotonic = 0;
    pa->calls++;
    pa->last_done = done_bytes;
    pa->last_total = total_bytes;
    pa->n_pieces = n_pieces;
    if (pieces && n_pieces > 0 && n_pieces <= MEMW_MAX_PIECES) {
        memcpy(pa->final_pieces, pieces, (size_t)n_pieces);
    }
}

static void touch_all_pages(const void *p, size_t len) {
    const volatile uint8_t *b = (const volatile uint8_t *)p;
    volatile uint64_t sink = 0;
    for (size_t off = 0; off < len; off += 4096u) sink += b[off];
    if (len > 0) sink += b[len - 1u];
    (void)sink;
}

static void test_file_eviction_and_rewarm(void) {
#ifndef __linux__
    return;
#else
    const char *path = "build/test-mem-watch-file.bin";
    const size_t sz = 4u << 20; /* 4 MiB */
    const size_t half = sz / 2u;

    int fd = open(path, O_CREAT | O_RDWR | O_TRUNC, 0600);
    CHECK(fd >= 0);
    uint8_t *buf = malloc(65536u);
    CHECK(buf != NULL);
    for (size_t i = 0; i < 65536u; i++) buf[i] = (uint8_t)((i * 31u + 7u) & 0xffu);
    for (size_t off = 0; off < sz; off += 65536u) {
        ssize_t w = write(fd, buf, 65536u);
        CHECK(w == 65536);
    }
    free(buf);
    CHECK(fsync(fd) == 0);

    void *map = mmap(NULL, sz, PROT_READ, MAP_PRIVATE, fd, 0);
    CHECK(map != MAP_FAILED);

    memw_range r = { map, sz, 0 };
    memw_state mw;
    CHECK(memw_init(&mw, &r, 1, 48) == 0);
    memw_set_avail_override(&mw, 1, (size_t)8ULL << 30); /* 8 GiB headroom */

    /* 1. Touch all pages -> 100% resident (MEMW_OK) */
    touch_all_pages(map, sz);
    memw_status st;
    CHECK(memw_sample(&mw, &st) == MEMW_OK);
    CHECK_MSG(st.res_pct == 100, "expected 100%%, got %d%%", st.res_pct);
    CHECK(st.n_pieces == 48);
    CHECK(st.resident_bytes == sz);
    CHECK(st.missing_bytes == 0);
    for (int i = 0; i < 48; i++) CHECK(st.pieces[i] == 100);

    /* 2. Evict second half from page cache & PTEs -> ~50% resident (MEMW_EVICTED) */
    CHECK(madvise((uint8_t *)map + half, half, MADV_DONTNEED) == 0);
    CHECK(posix_fadvise(fd, (off_t)half, (off_t)half, POSIX_FADV_DONTNEED) == 0);

    memw_result mr = memw_sample(&mw, &st);
    CHECK_MSG(mr == MEMW_EVICTED, "expected MEMW_EVICTED, got %d (res_pct=%d)", mr, st.res_pct);
    CHECK_MSG(st.res_pct >= 45 && st.res_pct <= 55, "expected ~50%%, got %d%%", st.res_pct);
    for (int i = 0; i < 24; i++) {
        CHECK_MSG(st.pieces[i] == 100, "resident piece %d = %u", i, st.pieces[i]);
    }
    for (int i = 24; i < 48; i++) {
        CHECK_MSG(st.pieces[i] == 0, "evicted piece %d = %u", i, st.pieces[i]);
    }

    /* 3. Low headroom is advisory: sample flags MEMW_LOW_HEADROOM, rewarm still warms all cold pieces */
    memw_set_avail_override(&mw, 1, (size_t)1ULL << 30); /* 1 GiB < 2 GiB margin */
    CHECK(memw_sample(&mw, &st) == MEMW_LOW_HEADROOM);
    memw_set_avail_override(&mw, 1, (size_t)8ULL << 30);
    CHECK(memw_sample(&mw, &st) == MEMW_EVICTED);
    for (int i = 24; i < 48; i++) CHECK(st.pieces[i] == 0);

    /* 4. Re-warm with sufficient headroom: skips resident pieces, touches only cold half, reaches 100% */
    prog_audit pa = { .monotonic = 1 };
    memw_rewarm_stats ws;
    CHECK(memw_rewarm(&mw, on_prog, &pa, &ws) == MEMW_OK);
    CHECK(pa.monotonic == 1);
    CHECK_MSG(pa.calls == 25, "expected initial + 24 piece callbacks, got %d", pa.calls);
    CHECK(pa.last_done == sz && pa.last_total == sz);
    CHECK(ws.pieces_skipped == 24);
    CHECK(ws.pieces_warmed == 24);
    CHECK(ws.low_headroom == 0);
    CHECK(ws.warmed_bytes == half);
    CHECK(ws.after.result == MEMW_OK && ws.after.res_pct == 100);
    for (int i = 0; i < 48; i++) CHECK(pa.final_pieces[i] == 100);

    /* Post-warm sample returns 100% MEMW_OK */
    CHECK(memw_sample(&mw, &st) == MEMW_OK);
    CHECK(st.res_pct == 100);

    memw_free(&mw);
    munmap(map, sz);
    close(fd);
    remove(path);
#endif
}

static void test_anon_slab_and_low_headroom_fallback(void) {
#ifndef __linux__
    return;
#else
    const char *path = "build/test-mem-watch-mixed.bin";
    const size_t anon_sz = 2u << 20; /* 2 MiB anon */
    const size_t file_sz = 4u << 20; /* 4 MiB file */

    void *anon = mmap(NULL, anon_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    CHECK(anon != MAP_FAILED);
    memset(anon, 0x5a, anon_sz);

    int fd = open(path, O_CREAT | O_RDWR | O_TRUNC, 0600);
    CHECK(fd >= 0);
    uint8_t *buf = calloc(1, 65536u);
    CHECK(buf != NULL);
    for (size_t off = 0; off < file_sz; off += 65536u) CHECK(write(fd, buf, 65536u) == 65536);
    free(buf);
    CHECK(fsync(fd) == 0);
    void *fmap = mmap(NULL, file_sz, PROT_READ, MAP_PRIVATE, fd, 0);
    CHECK(fmap != MAP_FAILED);

    /* Evict both anon slab and file mapping */
    CHECK(madvise(anon, anon_sz, MADV_DONTNEED) == 0);
    CHECK(madvise(fmap, file_sz, MADV_DONTNEED) == 0);
    CHECK(posix_fadvise(fd, 0, (off_t)file_sz, POSIX_FADV_DONTNEED) == 0);

    memw_range ranges[2] = {
        { anon, anon_sz, 1 },
        { fmap, file_sz, 0 },
    };
    memw_state mw;
    CHECK(memw_init(&mw, ranges, 2, 24) == 0);

    /* Set headroom so anon (2 MiB) fits above 2 GiB floor, but anon+file (6 MiB) does NOT! */
    memw_set_avail_override(&mw, 1, MEMW_HEADROOM_BYTES + (3u << 20));

    memw_status st;
    CHECK(memw_sample(&mw, &st) == MEMW_LOW_HEADROOM);
    CHECK(st.res_pct == 0);

    memw_rewarm_stats ws;
    CHECK(memw_rewarm(&mw, NULL, NULL, &ws) == MEMW_LOW_HEADROOM);
    CHECK(ws.low_headroom == 1);
    CHECK(ws.pieces_warmed == 24);
    /* Both anon and file pieces should now be 100% resident despite tight headroom. */
    for (int i = 0; i < 24; i++) CHECK_MSG(ws.after.pieces[i] == 100, "piece %d = %u", i, ws.after.pieces[i]);

    memw_free(&mw);
    munmap(anon, anon_sz);
    munmap(fmap, file_sz);
    close(fd);
    remove(path);
#endif
}

static void test_latency_watchdog_and_cooldown(void) {
    memw_state mw;
    CHECK(memw_init(&mw, NULL, 0, 48) == 0);
    memw_set_now_override(&mw, 1, 100.0);

    /* 8-token warmup at 10 ms: never triggers */
    for (int i = 0; i < 8; i++) {
        CHECK(memw_observe_tok_ms(&mw, 10.0) == 0);
    }

    /* Single 5x+ spike does NOT trigger */
    CHECK(memw_observe_tok_ms(&mw, 60.0) == 0);
    CHECK(memw_observe_tok_ms(&mw, 10.0) == 0);

    /* 3 consecutive spikes interrupted by a normal token do NOT trigger */
    CHECK(memw_observe_tok_ms(&mw, 60.0) == 0);
    CHECK(memw_observe_tok_ms(&mw, 65.0) == 0);
    CHECK(memw_observe_tok_ms(&mw, 70.0) == 0);
    CHECK(memw_observe_tok_ms(&mw, 11.0) == 0);

    /* 4 consecutive >5x spikes DO trigger on the 4th */
    CHECK(memw_observe_tok_ms(&mw, 60.0) == 0);
    CHECK(memw_observe_tok_ms(&mw, 60.0) == 0);
    CHECK(memw_observe_tok_ms(&mw, 60.0) == 0);
    CHECK(memw_observe_tok_ms(&mw, 60.0) == 1);

    /* Repeat 4 consecutive spikes within 30s cooldown (at t=110s) are suppressed */
    memw_set_now_override(&mw, 1, 110.0);
    for (int i = 0; i < 4; i++) {
        CHECK(memw_observe_tok_ms(&mw, 60.0) == 0);
    }

    /* After 30s cooldown elapses (at t=131s), 4 consecutive spikes trigger again */
    memw_set_now_override(&mw, 1, 131.0);
    CHECK(memw_observe_tok_ms(&mw, 10.0) == 0); /* reset consec */
    CHECK(memw_observe_tok_ms(&mw, 60.0) == 0);
    CHECK(memw_observe_tok_ms(&mw, 60.0) == 0);
    CHECK(memw_observe_tok_ms(&mw, 60.0) == 0);
    CHECK(memw_observe_tok_ms(&mw, 60.0) == 1);

    /* Rewarm cooldown check */
    CHECK(memw_rewarm_allowed(&mw) == 1);
    memw_mark_cooldown(&mw);
    CHECK(memw_rewarm_allowed(&mw) == 0);
    memw_set_now_override(&mw, 1, 160.0);
    CHECK(memw_rewarm_allowed(&mw) == 0);
    memw_set_now_override(&mw, 1, 162.0);
    CHECK(memw_rewarm_allowed(&mw) == 1);

    memw_free(&mw);
}

static void test_model_range_registration(void) {
    const char *mpath = "build/test-mem-watch-q4.gguf";
    char err[256] = { 0 };
    CHECK(synth_write_qwen4exp(mpath, 42u, 0, err, sizeof err) == 0);

    xellm_model m;
    CHECK(xellm_model_open(&m, mpath, err, sizeof err) == 0);
    CHECK(m.n_repack_slabs > 0);
    size_t sum_slabs = 0;
    for (int i = 0; i < m.n_repack_slabs; i++) {
        CHECK(m.repack_slab_bytes[i] > 0);
        sum_slabs += m.repack_slab_bytes[i];
    }
    CHECK(sum_slabs == m.repack_bytes);

    memw_state mw;
    CHECK(memw_init_model(&mw, &m, 48) == 0);
    CHECK(mw.n_ranges > 0);
    CHECK(mw.anon_bytes >= m.repack_bytes);
    /* Verify ple_tok_embd is explicitly excluded from monitored ranges */
    if (m.ple_tok_embd) {
        uintptr_t ple_p = (uintptr_t)m.ple_tok_embd;
        for (int i = 0; i < mw.n_ranges; i++) {
            uintptr_t lo = (uintptr_t)mw.ranges[i].base;
            uintptr_t hi = lo + mw.ranges[i].len;
            CHECK(!(ple_p >= lo && ple_p < hi));
        }
    }

    memw_status st;
    memw_set_avail_override(&mw, 1, (size_t)8ULL << 30);
    memw_result mr = memw_sample(&mw, &st);
    CHECK(mr == MEMW_OK || mr == MEMW_EVICTED);
    if (mr == MEMW_EVICTED) {
        CHECK(memw_rewarm(&mw, NULL, NULL, NULL) == MEMW_OK);
        CHECK(memw_sample(&mw, &st) == MEMW_OK);
    }
    CHECK(st.res_pct >= MEMW_RESIDENT_THRESH_PCT);

    memw_free(&mw);
    xellm_model_close(&m);
    remove(mpath);
}

int main(void) {
    test_file_eviction_and_rewarm();
    test_anon_slab_and_low_headroom_fallback();
    test_latency_watchdog_and_cooldown();
    test_model_range_registration();
    DONE("test_mem_watch");
}
