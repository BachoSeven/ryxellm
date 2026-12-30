#define _GNU_SOURCE
#include "mem_watch.h"
#include "pool.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <time.h>

#ifdef __linux__
#include <sys/mman.h>
#include <unistd.h>
#endif

static double memw_now(const memw_state *s) {
    if (s && s->use_now_override) return s->now_override;
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static size_t memw_avail(const memw_state *s) {
    if (s && s->use_avail_override) return s->avail_bytes_override;
    return xellm_mem_available_bytes();
}

static int memw_fits_headroom(size_t need_bytes, size_t avail_bytes) {
    if (avail_bytes < MEMW_HEADROOM_BYTES) return 0;
    return need_bytes <= avail_bytes - MEMW_HEADROOM_BYTES;
}

int memw_env_default(void) {
    static int cached = -1;
    if (cached >= 0) return cached;
#ifdef __linux__
    int def = 1;
    const char *env = getenv("XELLM_MEM_WATCH");
    if (env && *env) {
        if (!strcmp(env, "0") || !strcasecmp(env, "false") ||
            !strcasecmp(env, "off") || !strcasecmp(env, "no")) {
            def = 0;
        } else if (!strcmp(env, "1") || !strcasecmp(env, "true") ||
                   !strcasecmp(env, "on") || !strcasecmp(env, "yes")) {
            def = 1;
        }
    }
    cached = def;
#else
    cached = 0;
#endif
    return cached;
}

void memw_format_size(size_t bytes, char *buf, size_t cap) {
    if (!buf || cap == 0) return;
    if (bytes >= (size_t)1ULL << 30) {
        double gib = (double)bytes / (1024.0 * 1024.0 * 1024.0);
        snprintf(buf, cap, "%.2f GiB", gib);
    } else if (bytes >= (size_t)1ULL << 20) {
        double mib = (double)bytes / (1024.0 * 1024.0);
        snprintf(buf, cap, mib >= 100.0 ? "%.0f MiB" : "%.1f MiB", mib);
    } else {
        double kib = (double)bytes / 1024.0;
        snprintf(buf, cap, "%.0f KiB", kib);
    }
}

static int cmp_range(const void *a, const void *b) {
    const memw_range *ra = (const memw_range *)a;
    const memw_range *rb = (const memw_range *)b;
    if (ra->is_anon != rb->is_anon) return rb->is_anon - ra->is_anon; /* anon first */
    uintptr_t pa = (uintptr_t)ra->base;
    uintptr_t pb = (uintptr_t)rb->base;
    if (pa < pb) return -1;
    if (pa > pb) return 1;
    if (ra->len < rb->len) return -1;
    if (ra->len > rb->len) return 1;
    return 0;
}

int memw_init(memw_state *s, const memw_range *ranges, int n_ranges, int n_pieces) {
    if (!s) return -1;
    memset(s, 0, sizeof *s);
    s->cooldown_sec = MEMW_COOLDOWN_SEC;

    if (n_pieces <= 0) n_pieces = MEMW_DEFAULT_PIECES;
    if (n_pieces > MEMW_MAX_PIECES) n_pieces = MEMW_MAX_PIECES;
    s->n_pieces = n_pieces;

    int valid = 0;
    for (int i = 0; i < n_ranges; i++) {
        if (ranges && ranges[i].base && ranges[i].len > 0) valid++;
    }
    if (valid == 0) {
        s->n_pieces = 0;
        return 0;
    }

    memw_range *tmp = malloc(sizeof(memw_range) * (size_t)valid);
    if (!tmp) return -1;
    int k = 0;
    for (int i = 0; i < n_ranges; i++) {
        if (ranges[i].base && ranges[i].len > 0) {
            tmp[k].base = ranges[i].base;
            tmp[k].len = ranges[i].len;
            tmp[k].is_anon = ranges[i].is_anon ? 1 : 0;
            k++;
        }
    }
    qsort(tmp, (size_t)k, sizeof(memw_range), cmp_range);

    /* Merge strictly overlapping or directly adjacent ranges of the same backing kind. */
    int m = 0;
    for (int i = 0; i < k; i++) {
        if (m > 0 && tmp[m - 1].is_anon == tmp[i].is_anon) {
            uintptr_t prev_end = (uintptr_t)tmp[m - 1].base + tmp[m - 1].len;
            uintptr_t cur_beg  = (uintptr_t)tmp[i].base;
            uintptr_t cur_end  = cur_beg + tmp[i].len;
            if (cur_beg <= prev_end) {
                if (cur_end > prev_end) tmp[m - 1].len = (size_t)(cur_end - (uintptr_t)tmp[m - 1].base);
                continue;
            }
        }
        tmp[m++] = tmp[i];
    }

    size_t *offs = malloc(sizeof(size_t) * (size_t)(m + 1));
    if (!offs) {
        free(tmp);
        return -1;
    }
    size_t cur_off = 0;
    for (int i = 0; i < m; i++) {
        offs[i] = cur_off;
        cur_off += tmp[i].len;
        if (tmp[i].is_anon) s->anon_bytes += tmp[i].len;
        else                s->file_bytes += tmp[i].len;
    }
    offs[m] = cur_off;

    s->ranges = tmp;
    s->range_offs = offs;
    s->n_ranges = m;
    s->total_bytes = cur_off;
    for (int p = 0; p < s->n_pieces; p++) s->pieces[p] = 100;
    return 0;
}

typedef struct {
    memw_range *arr;
    int         n;
    int         cap;
} range_vec;

static void rv_push(range_vec *v, const void *base, size_t len, int is_anon) {
    if (!base || len == 0) return;
    if (v->n >= v->cap) {
        int ncap = v->cap ? v->cap * 2 : 64;
        memw_range *na = realloc(v->arr, sizeof(memw_range) * (size_t)ncap);
        if (!na) return;
        v->arr = na;
        v->cap = ncap;
    }
    v->arr[v->n++] = (memw_range){ base, len, is_anon ? 1 : 0 };
}

static void rv_push_qmat_if_mmap(range_vec *v, const qmat *qm) {
    if (!qm || !qm->w || qm->qs) return;
    size_t nbytes = (size_t)qm->out * gguf_row_bytes(qm->type, qm->in);
    rv_push(v, qm->w, nbytes, 0);
}

static void rv_push_qexps_if_mmap(range_vec *v, const qexps *qe) {
    if (!qe || !qe->w || qe->rp_qs || qe->n_exp <= 0 || qe->expert_bytes == 0) return;
    rv_push(v, qe->w, (size_t)qe->n_exp * qe->expert_bytes, 0);
}

static void rv_collect_layer_mmap(range_vec *v, const xellm_layer *y) {
    rv_push_qexps_if_mmap(v, &y->ffn_gate_up_exps);
    rv_push_qexps_if_mmap(v, &y->ffn_gate_exps);
    rv_push_qexps_if_mmap(v, &y->ffn_up_exps);
    rv_push_qexps_if_mmap(v, &y->ffn_down_exps);

    /* Any un-repacked dense matrices (normally repacked, guarded by !qm->qs). */
    const qmat *mats[] = {
        &y->ffn_gate, &y->ffn_up, &y->ffn_down,
        &y->in_proj, &y->out_proj,
        &y->q, &y->k, &y->v, &y->o, &y->gate,
        &y->sink_proj, &y->attn_rel, &y->k_conv_proj, &y->v_conv_proj,
        &y->hc_attn_down_inject, &y->hc_attn_down, &y->hc_attn_inject, &y->hc_attn_up,
        &y->hc_ffn_down_inject, &y->hc_ffn_down, &y->hc_ffn_inject, &y->hc_ffn_up,
        &y->attn_qkv_gate, &y->ssm_beta_alpha, &y->index_q_proj, &y->index_k_proj,
        &y->ple_key, &y->ple_val,
        &y->ffn_gate_shexp, &y->ffn_up_shexp, &y->ffn_down_shexp,
    };
    for (size_t i = 0; i < sizeof(mats) / sizeof(mats[0]); i++) {
        rv_push_qmat_if_mmap(v, mats[i]);
    }
}

int memw_init_model(memw_state *s, const xellm_model *m, int n_pieces) {
    if (!s) return -1;
    if (!m) return memw_init(s, NULL, 0, n_pieces);
    if (m->amd_only) return -1;      /* the backend copies the weights and frees memory itself */

    range_vec rv = { 0 };

    /* 1. Anonymous weight slabs (repacked weights, FP16 shadows, copied norms/convs, MTP). */
    for (int i = 0; i < m->n_repack_slabs; i++) {
        if (m->repack_slabs[i] && m->repack_slab_bytes[i] > 0)
            rv_push(&rv, m->repack_slabs[i], m->repack_slab_bytes[i], 1);
    }
    for (int i = 0; i < m->n_exp_rp_slabs; i++) {
        if (m->exp_rp_slabs[i] && m->exp_rp_slab_bytes[i] > 0)
            rv_push(&rv, m->exp_rp_slabs[i], m->exp_rp_slab_bytes[i], 1);
    }
    if (m->fp16_b_buf && m->fp16_b_bytes > 0) rv_push(&rv, m->fp16_b_buf, m->fp16_b_bytes, 1);
    if (m->vec_buf && m->vec_bytes > 0)       rv_push(&rv, m->vec_buf, m->vec_bytes, 1);
    if (m->conv_buf && m->conv_bytes > 0)     rv_push(&rv, m->conv_buf, m->conv_bytes, 1);
    if (m->ple_conv_buf && m->ple_conv_bytes > 0) rv_push(&rv, m->ple_conv_buf, m->ple_conv_bytes, 1);
    if (m->mtp.repack_slab && m->mtp.repack_bytes > 0)
        rv_push(&rv, m->mtp.repack_slab, m->mtp.repack_bytes, 1);

    /* 2. Active file-backed GGUF mmap ranges (un-repacked MoE experts, un-repacked head, etc.).
     * Explicitly EXCLUDES per_layer_token_embd.weight (MADV_RANDOM) and repacked GGUF tensors
     * that model.c intentionally evicted with MADV_DONTNEED. */
    int n_phys = m->cfg.n_phys_layer > 0 ? m->cfg.n_phys_layer : m->cfg.n_layer;
    for (int l = 0; l < n_phys; l++) {
        rv_collect_layer_mmap(&rv, &m->layer[l]);
    }
    if (m->output_w && !m->output_qm.qs) {
        const gguf_tensor *out_t = gguf_find_tensor(&m->gguf, "output.weight");
        if (!out_t && m->output_w == m->embd)
            out_t = gguf_find_tensor(&m->gguf, "token_embd.weight");
        if (out_t && out_t->data && out_t->nbytes > 0 && out_t->data != m->ple_tok_embd)
            rv_push(&rv, out_t->data, out_t->nbytes, 0);
    }
    rv_push_qmat_if_mmap(&rv, &m->hc_head_down);
    rv_push_qmat_if_mmap(&rv, &m->hc_head_up);

    if (m->mtp.kind != XELLM_MTP_NONE) {
        for (int l = 0; l < m->mtp.n_layers && l < XELLM_MTP_MAX_LAYERS; l++) {
            rv_collect_layer_mmap(&rv, &m->mtp.layer[l]);
        }
        if (m->mtp.output_w && !m->mtp.output_qm.qs && m->mtp.owns_gguf) {
            const gguf_tensor *mout = gguf_find_tensor(&m->mtp.gguf, "output.weight");
            if (!mout) mout = gguf_find_tensor(&m->mtp.gguf, "token_embd.weight");
            if (mout && mout->data && mout->nbytes > 0)
                rv_push(&rv, mout->data, mout->nbytes, 0);
        }
    }

    int rc = memw_init(s, rv.arr, rv.n, n_pieces);
    free(rv.arr);
    return rc;
}

void memw_free(memw_state *s) {
    if (!s) return;
    free(s->ranges);
    free(s->range_offs);
    memset(s, 0, sizeof *s);
}

void memw_set_avail_override(memw_state *s, int enable, size_t avail_bytes) {
    if (!s) return;
    s->use_avail_override = enable ? 1 : 0;
    s->avail_bytes_override = avail_bytes;
}

void memw_set_now_override(memw_state *s, int enable, double now_sec) {
    if (!s) return;
    s->use_now_override = enable ? 1 : 0;
    s->now_override = now_sec;
}

void memw_reset_watchdog(memw_state *s) {
    if (!s) return;
    s->tok_count = 0;
    s->spike_consec = 0;
    s->ewma_ms = 0.0;
    s->recent_n = 0;
    s->recent_head = 0;
}

int memw_rewarm_allowed(const memw_state *s) {
    if (!s) return 0;
    if (!s->has_last_rewarm) return 1;
    double now = memw_now(s);
    return (now - s->last_rewarm_t) >= s->cooldown_sec;
}

void memw_mark_cooldown(memw_state *s) {
    if (!s) return;
    s->has_last_rewarm = 1;
    s->last_rewarm_t = memw_now(s);
}

static double median_recent(const double *arr, int n) {
    double tmp[16];
    if (n <= 0) return 0.0;
    if (n > 16) n = 16;
    for (int i = 0; i < n; i++) tmp[i] = arr[i];
    for (int i = 1; i < n; i++) {
        double v = tmp[i];
        int j = i - 1;
        while (j >= 0 && tmp[j] > v) {
            tmp[j + 1] = tmp[j];
            j--;
        }
        tmp[j + 1] = v;
    }
    if (n & 1) return tmp[n / 2];
    return 0.5 * (tmp[n / 2 - 1] + tmp[n / 2]);
}

int memw_observe_tok_ms(memw_state *s, double tok_ms) {
    if (!s || tok_ms <= 0.0) return 0;
    s->tok_count++;
    if (s->tok_count <= 8) {
        s->recent_ms[s->recent_head] = tok_ms;
        s->recent_head = (s->recent_head + 1) & 15;
        if (s->recent_n < 16) s->recent_n++;
        s->ewma_ms = (s->tok_count == 1) ? tok_ms : (0.8 * s->ewma_ms + 0.2 * tok_ms);
        s->spike_consec = 0;
        return 0;
    }

    double base = median_recent(s->recent_ms, s->recent_n);
    if (base <= 1e-6) base = s->ewma_ms;
    if (base > 1e-6 && tok_ms > 5.0 * base) {
        s->spike_consec++;
        if (s->spike_consec >= 4) {
            double now = memw_now(s);
            int spike_ok = !s->has_last_spike || (now - s->last_spike_t) >= s->cooldown_sec;
            int rewarm_ok = !s->has_last_rewarm || (now - s->last_rewarm_t) >= s->cooldown_sec;
            if (spike_ok && rewarm_ok) {
                s->has_last_spike = 1;
                s->last_spike_t = now;
                s->spike_consec = 0;
                return 1;
            }
        }
        return 0;
    }

    s->spike_consec = 0;
    s->recent_ms[s->recent_head] = tok_ms;
    s->recent_head = (s->recent_head + 1) & 15;
    if (s->recent_n < 16) s->recent_n++;
    s->ewma_ms = 0.85 * s->ewma_ms + 0.15 * tok_ms;
    return 0;
}

#ifdef __linux__

static size_t memw_page_size(void) {
    static size_t ps = 0;
    if (ps == 0) {
        long v = sysconf(_SC_PAGESIZE);
        ps = (v > 0) ? (size_t)v : 4096u;
    }
    return ps;
}

static int find_range_idx(const memw_state *s, size_t off) {
    int lo = 0, hi = s->n_ranges - 1;
    while (lo < hi) {
        int mid = lo + (hi - lo + 1) / 2;
        if (s->range_offs[mid] <= off) lo = mid;
        else hi = mid - 1;
    }
    return lo;
}

static void piece_bounds(const memw_state *s, int p, size_t *lo_out, size_t *hi_out) {
    size_t lo = (size_t)(((unsigned __int128)s->total_bytes * (unsigned)p) / (unsigned)s->n_pieces);
    size_t hi = (size_t)(((unsigned __int128)s->total_bytes * (unsigned)(p + 1)) / (unsigned)s->n_pieces);
    *lo_out = lo;
    *hi_out = hi;
}

static int sample_offset_resident(const memw_state *s, size_t off, size_t ps, int *is_anon_out) {
    int r = find_range_idx(s, off);
    size_t in_r = off - s->range_offs[r];
    const uint8_t *addr = (const uint8_t *)s->ranges[r].base + in_r;
    if (is_anon_out) *is_anon_out = s->ranges[r].is_anon;
    uintptr_t page = (uintptr_t)addr & ~(uintptr_t)(ps - 1u);
    unsigned char vec = 0;
    if (mincore((void *)page, ps, &vec) != 0) {
        /* Fail-safe: treat special/unqueryable mappings as resident to avoid false alarms. */
        return 1;
    }
    return (vec & 1u) ? 1 : 0;
}

static uint8_t sample_piece(const memw_state *s, int p, size_t ps,
                            size_t *piece_res_bytes, size_t *piece_missing_anon) {
    size_t lo = 0, hi = 0;
    piece_bounds(s, p, &lo, &hi);
    size_t plen = hi > lo ? (hi - lo) : 0;
    if (plen == 0) {
        if (piece_res_bytes) *piece_res_bytes = 0;
        if (piece_missing_anon) *piece_missing_anon = 0;
        return 100;
    }
    size_t n_pages = (plen + ps - 1u) / ps;
    size_t n_samp = n_pages < 16u ? n_pages : 16u;
    if (n_samp == 0) n_samp = 1;

    size_t res_cnt = 0;
    size_t anon_miss_cnt = 0;
    for (size_t k = 0; k < n_samp; k++) {
        size_t off = lo + (size_t)(((unsigned __int128)plen * (unsigned)(2u * k + 1u)) / (unsigned)(2u * n_samp));
        if (off >= hi) off = hi - 1u;
        int is_anon = 0;
        int res = sample_offset_resident(s, off, ps, &is_anon);
        if (res) res_cnt++;
        else if (is_anon) anon_miss_cnt++;
    }
    if (piece_res_bytes)
        *piece_res_bytes = (size_t)(((unsigned __int128)plen * res_cnt) / n_samp);
    if (piece_missing_anon)
        *piece_missing_anon = (size_t)(((unsigned __int128)plen * anon_miss_cnt) / n_samp);

    if (res_cnt == n_samp) return 100;
    if (res_cnt == 0) return 0;
    return (uint8_t)((res_cnt * 100u + n_samp / 2u) / n_samp);
}

static memw_result sample_internal(memw_state *s, memw_status *out, size_t *missing_anon_out) {
    memw_status st;
    memset(&st, 0, sizeof st);
    if (missing_anon_out) *missing_anon_out = 0;

    if (!s || s->n_ranges <= 0 || s->total_bytes == 0 || s->n_pieces <= 0) {
        st.result = MEMW_OK;
        st.res_pct = 100;
        if (out) *out = st;
        return MEMW_OK;
    }

    size_t ps = memw_page_size();
    st.n_pieces = s->n_pieces;
    st.total_bytes = s->total_bytes;

    size_t res_bytes = 0, miss_anon = 0;
    for (int p = 0; p < s->n_pieces; p++) {
        size_t pr = 0, pma = 0;
        uint8_t pct = sample_piece(s, p, ps, &pr, &pma);
        st.pieces[p] = pct;
        s->pieces[p] = pct;
        res_bytes += pr;
        miss_anon += pma;
    }
    if (res_bytes > st.total_bytes) res_bytes = st.total_bytes;
    st.resident_bytes = res_bytes;
    st.missing_bytes = st.total_bytes - res_bytes;
    st.res_pct = (int)(((unsigned __int128)res_bytes * 100u + st.total_bytes / 2u) / st.total_bytes);
    st.avail_bytes = memw_avail(s);
    if (missing_anon_out) *missing_anon_out = miss_anon;

    if (st.res_pct >= MEMW_RESIDENT_THRESH_PCT) {
        st.result = MEMW_OK;
    } else if (memw_fits_headroom(st.missing_bytes, st.avail_bytes)) {
        st.result = MEMW_EVICTED;
    } else {
        st.result = MEMW_LOW_HEADROOM;
    }

    if (out) *out = st;
    return st.result;
}

memw_result memw_sample(memw_state *s, memw_status *out) {
    return sample_internal(s, out, NULL);
}

typedef struct {
    const uint8_t *base;
    size_t         len;
} memw_slice;

typedef struct {
    const memw_slice *slices;
    int               n_slices;
    size_t            page_sz;
    volatile uint64_t sink;
} touch_job_ctx;

static void touch_slice_job(void *arg, int tid, int nt) {
    touch_job_ctx *ctx = (touch_job_ctx *)arg;
    const size_t ps = ctx->page_sz;
    uint64_t acc = 0;
    for (int si = 0; si < ctx->n_slices; si++) {
        const uint8_t *base = ctx->slices[si].base;
        size_t len = ctx->slices[si].len;
        if (len == 0) continue;
        size_t n_pages = (len + ps - 1u) / ps;
        int lo = 0, hi = 0;
        pool_range((int)n_pages, tid, nt, 1, &lo, &hi);
        for (int pg = lo; pg < hi; pg++) {
            size_t off = (size_t)pg * ps;
            if (off >= len) off = len - 1u;
            acc += *(const volatile uint8_t *)(base + off);
        }
        if (tid == nt - 1) {
            acc += *(const volatile uint8_t *)(base + len - 1u);
        }
    }
    __atomic_fetch_add(&ctx->sink, acc, __ATOMIC_RELAXED);
}

static int collect_piece_slices(const memw_state *s, int p, int anon_only,
                                memw_slice *out, int max_slices) {
    size_t lo = 0, hi = 0;
    piece_bounds(s, p, &lo, &hi);
    if (hi <= lo) return 0;

    int r = find_range_idx(s, lo);
    int n = 0;
    size_t cur = lo;
    while (cur < hi && r < s->n_ranges) {
        size_t r_beg = s->range_offs[r];
        size_t r_end = s->range_offs[r + 1];
        size_t seg_end = hi < r_end ? hi : r_end;
        if (seg_end > cur) {
            if (!anon_only || s->ranges[r].is_anon) {
                if (n < max_slices) {
                    out[n].base = (const uint8_t *)s->ranges[r].base + (cur - r_beg);
                    out[n].len = seg_end - cur;
                    n++;
                }
            }
            cur = seg_end;
        }
        r++;
    }
    return n;
}

static void advise_piece_willneed(const memw_state *s, int p, int anon_only, size_t ps) {
    memw_slice slices[64];
    int n = collect_piece_slices(s, p, anon_only, slices, 64);
    for (int i = 0; i < n; i++) {
        uintptr_t a = ((uintptr_t)slices[i].base + (ps - 1u)) & ~(uintptr_t)(ps - 1u);
        uintptr_t b = ((uintptr_t)(slices[i].base + slices[i].len)) & ~(uintptr_t)(ps - 1u);
        if (b > a) (void)madvise((void *)a, (size_t)(b - a), MADV_WILLNEED);
    }
}

memw_result memw_rewarm(memw_state *s, memw_progress_fn cb, void *user, memw_rewarm_stats *stats) {
    memw_rewarm_stats st_out;
    memset(&st_out, 0, sizeof st_out);
    if (!s || s->n_ranges <= 0 || s->total_bytes == 0 || s->n_pieces <= 0) {
        st_out.after.result = MEMW_OK;
        st_out.after.res_pct = 100;
        if (stats) *stats = st_out;
        return MEMW_OK;
    }

    double t0 = memw_now(s);
    memw_status before;
    size_t missing_anon = 0;
    sample_internal(s, &before, &missing_anon);
    st_out.total_bytes = before.total_bytes;

    int fits_all = memw_fits_headroom(before.missing_bytes, before.avail_bytes);
    int anon_only = 0;
    if (!fits_all) st_out.low_headroom = 1;

    int cold_pieces[MEMW_MAX_PIECES];
    int n_cold = 0;
    size_t cold_bytes = 0;
    for (int p = 0; p < s->n_pieces; p++) {
        if (before.pieces[p] >= MEMW_RESIDENT_THRESH_PCT) {
            st_out.pieces_skipped++;
        } else {
            size_t plo = 0, phi = 0;
            piece_bounds(s, p, &plo, &phi);
            cold_pieces[n_cold++] = p;
            cold_bytes += (phi > plo) ? (phi - plo) : 0;
        }
    }

    if (n_cold == 0) {
        st_out.after = before;
        st_out.elapsed_sec = memw_now(s) - t0;
        if (stats) *stats = st_out;
        return before.result;
    }

    size_t ps = memw_page_size();
    uint8_t live_pieces[MEMW_MAX_PIECES];
    memcpy(live_pieces, before.pieces, (size_t)s->n_pieces);
    size_t done_bytes = before.resident_bytes;
    if (cb) cb(user, live_pieces, s->n_pieces, done_bytes, before.total_bytes);

    /* Create a modest thread pool for multi-MB re-warming; fall back to single-threaded for tiny sets. */
    int nth = s->nthreads > 0 ? s->nthreads : pool_default_threads();
    if (nth > 8) nth = 8;
    pool *tp = (cold_bytes >= (size_t)(1u << 20) && nth > 1) ? pool_create(nth, 0) : NULL;

    /* Issue lookahead MADV_WILLNEED for the first couple of cold pieces to prime NVMe readahead. */
    for (int ci = 0; ci < n_cold && ci < 3; ci++) {
        advise_piece_willneed(s, cold_pieces[ci], anon_only, ps);
    }

    for (int ci = 0; ci < n_cold; ci++) {
        int p = cold_pieces[ci];
        if (ci + 3 < n_cold) advise_piece_willneed(s, cold_pieces[ci + 3], anon_only, ps);

        memw_slice slices[64];
        int ns = collect_piece_slices(s, p, anon_only, slices, 64);
        if (ns == 0) {
            st_out.pieces_skipped++;
            continue;
        }

        size_t slice_bytes = 0;
        for (int i = 0; i < ns; i++) slice_bytes += slices[i].len;

        touch_job_ctx jctx = { slices, ns, ps, 0 };
        if (tp && slice_bytes >= (size_t)(256u << 10)) {
            pool_run(tp, touch_slice_job, &jctx);
        } else {
            touch_slice_job(&jctx, 0, 1);
        }

        size_t plo = 0, phi = 0;
        piece_bounds(s, p, &plo, &phi);
        size_t plen = phi > plo ? (phi - plo) : 0;
        uint8_t old_pct = live_pieces[p];
        size_t added = 0;
        if (!anon_only) {
            live_pieces[p] = 100;
            s->pieces[p] = 100;
            added = (size_t)(((unsigned __int128)plen * (unsigned)(100u - old_pct) + 50u) / 100u);
        } else {
            size_t new_res = 0;
            uint8_t new_pct = sample_piece(s, p, ps, &new_res, NULL);
            live_pieces[p] = new_pct;
            s->pieces[p] = new_pct;
            if (new_pct > old_pct)
                added = (size_t)(((unsigned __int128)plen * (unsigned)(new_pct - old_pct) + 50u) / 100u);
        }
        st_out.warmed_bytes += added;
        done_bytes += added;
        if (done_bytes > before.total_bytes) done_bytes = before.total_bytes;
        st_out.pieces_warmed++;

        if (cb) cb(user, live_pieces, s->n_pieces, done_bytes, before.total_bytes);
    }

    if (tp) pool_destroy(tp);

    memw_mark_cooldown(s);
    memw_sample(s, &st_out.after);
    st_out.elapsed_sec = memw_now(s) - t0;
    if (st_out.elapsed_sec < 0.0) st_out.elapsed_sec = 0.0;
    if (stats) *stats = st_out;
    return st_out.low_headroom ? MEMW_LOW_HEADROOM : st_out.after.result;
}

#else /* !__linux__ */

memw_result memw_sample(memw_state *s, memw_status *out) {
    if (out) {
        memset(out, 0, sizeof *out);
        out->result = MEMW_OK;
        out->res_pct = 100;
        if (s) {
            out->n_pieces = s->n_pieces;
            out->total_bytes = s->total_bytes;
            out->resident_bytes = s->total_bytes;
            for (int p = 0; p < s->n_pieces; p++) out->pieces[p] = 100;
        }
    }
    return MEMW_OK;
}

memw_result memw_rewarm(memw_state *s, memw_progress_fn cb, void *user, memw_rewarm_stats *stats) {
    (void)cb; (void)user;
    if (stats) {
        memset(stats, 0, sizeof *stats);
        memw_sample(s, &stats->after);
        stats->total_bytes = stats->after.total_bytes;
    }
    return MEMW_OK;
}

#endif /* __linux__ */
