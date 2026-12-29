#define _GNU_SOURCE
#include "chat_int.h"
#include "terminal_image.h"
#include "model_spec.h"
#include "vendor/stb_ds.h"
#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

static void chat_block_free(chat_block *b) {
    if (!b) return;
    switch (b->type) {
    case BLK_USER:   free(b->u.user.text); break;
    case BLK_THINK:
        free(b->u.think.text);
        free(b->u.think.src);
        break;
    case BLK_TOOL:
        tool_call_free(&b->u.tool.tc);
        tool_renderer_free(&b->u.tool.tr);
        free(b->u.tool.resp);
        break;
    case BLK_TEXT:
        free(b->u.text.text);
        free(b->u.text.src);
        break;
    case BLK_NOTICE:
        free(b->u.notice.text);
        free(b->u.notice.img_rgb);
        break;
    case BLK_STATS:  break;
    case BLK_DIFF:   tools_vfs_diff_items_free(b->u.diff.items, b->u.diff.n_items); break;
    }
    memset(b, 0, sizeof *b);
}

void chat_log_clear(chat_log *log) {
    if (!log) return;
    for (int i = 0; i < log->n_blocks; i++) chat_block_free(&log->blocks[i]);
    log->n_blocks = 0;
    log->n_turns = 0;
}

void chat_log_free(chat_log *log) {
    if (!log) return;
    chat_log_clear(log);
    free(log->blocks);
    free(log->turn_starts);
    memset(log, 0, sizeof *log);
}

void chat_log_truncate(chat_log *log, int n_blocks) {
    if (!log || n_blocks < 0 || n_blocks >= log->n_blocks) return;
    for (int i = n_blocks; i < log->n_blocks; i++) chat_block_free(&log->blocks[i]);
    log->n_blocks = n_blocks;
}

void chat_log_push_turn(chat_log *log, int start_idx) {
    if (!log) return;
    XELLM_DA_RESERVE(log->turn_starts, log->cap_turns, log->n_turns + 1);
    if (log->n_turns < log->cap_turns) log->turn_starts[log->n_turns++] = start_idx;
}

static chat_block *chat_log_alloc_block(chat_log *log, chat_block_type type) {
    if (!log) return NULL;
    XELLM_DA_RESERVE(log->blocks, log->cap_blocks, log->n_blocks + 1);
    if (log->n_blocks >= log->cap_blocks) return NULL;
    chat_block *b = &log->blocks[log->n_blocks++];
    memset(b, 0, sizeof *b);
    b->type = type;
    return b;
}

void log_add_user(chat_log *log, const char *text) {
    chat_block *b = chat_log_alloc_block(log, BLK_USER);
    if (b) b->u.user.text = text ? strdup(text) : strdup("");
}

static void log_add_think_src(chat_log *log, const char *text, const uint8_t *src, int len, double duration) {
    chat_block *b = chat_log_alloc_block(log, BLK_THINK);
    if (!b) return;
    b->u.think.text = malloc((size_t)len + 1);
    if (b->u.think.text) {
        if (len > 0 && text) memcpy(b->u.think.text, text, (size_t)len);
        b->u.think.text[len] = 0;
        b->u.think.len = len;
        b->u.think.cap = len + 1;
    }
    if (src && len > 0) {
        b->u.think.src = malloc((size_t)len);
        if (b->u.think.src) memcpy(b->u.think.src, src, (size_t)len);
    }
    b->u.think.duration = duration;
}

void log_add_think(chat_log *log, const char *text, int len, double duration) {
    log_add_think_src(log, text, NULL, len, duration);
}

static chat_block *log_add_tool(chat_log *log, int in_flight) {
    chat_block *b = chat_log_alloc_block(log, BLK_TOOL);
    if (b) b->u.tool.in_flight = in_flight;
    return b;
}

static int is_all_whitespace(const char *s, int len) {
    for (int i = 0; i < len; i++) {
        if (!isspace((unsigned char)s[i])) return 0;
    }
    return 1;
}

static void log_add_text_src_arr(chat_log *log, const char *text, const uint8_t *src_arr, spec_src_t fill_src, int len) {
    if (!log || len <= 0) return;
    int need_src = (src_arr != NULL || fill_src != SPEC_SRC_NONE);
    chat_block *b = (log->n_blocks > 0 && log->blocks[log->n_blocks - 1].type == BLK_TEXT)
                  ? &log->blocks[log->n_blocks - 1]
                  : chat_log_alloc_block(log, BLK_TEXT);
    if (!b) return;
    if (b->u.text.len + len + 1 > b->u.text.cap) {
        int ncap = b->u.text.cap ? b->u.text.cap * 2 : (len + 64);
        while (ncap < b->u.text.len + len + 1) ncap *= 2;
        char *nb = realloc(b->u.text.text, (size_t)ncap);
        if (!nb) return;
        b->u.text.text = nb;
        if (b->u.text.src) {
            uint8_t *ns = realloc(b->u.text.src, (size_t)ncap);
            if (ns) b->u.text.src = ns;
        }
        b->u.text.cap = ncap;
    }
    if (!b->u.text.src && need_src) {
        b->u.text.src = malloc((size_t)b->u.text.cap);
        if (b->u.text.src && b->u.text.len > 0) memset(b->u.text.src, SPEC_SRC_NONE, (size_t)b->u.text.len);
    }
    memcpy(b->u.text.text + b->u.text.len, text, (size_t)len);
    if (b->u.text.src) {
        if (src_arr) memcpy(b->u.text.src + b->u.text.len, src_arr, (size_t)len);
        else memset(b->u.text.src + b->u.text.len, (uint8_t)fill_src, (size_t)len);
    }
    b->u.text.len += len;
    b->u.text.text[b->u.text.len] = 0;
}

static void log_add_text(chat_log *log, const char *text, int len) {
    log_add_text_src_arr(log, text, NULL, SPEC_SRC_NONE, len);
}

static void log_mark_recent_buf(uint8_t **src_p, int len, int cap, int n_bytes, spec_src_t src) {
    if (len <= 0 || n_bytes <= 0) return;
    if (!*src_p) {
        if (cap <= 0) return;
        *src_p = malloc((size_t)cap);
        if (!*src_p) return;
        memset(*src_p, SPEC_SRC_NONE, (size_t)len);
    }
    int start = len - n_bytes;
    if (start < 0) start = 0;
    for (int i = start; i < len; i++) {
        if ((*src_p)[i] == SPEC_SRC_NONE) (*src_p)[i] = (uint8_t)src;
    }
}

static void log_mark_recent_src(chat_log *log, int n_bytes, spec_src_t src) {
    if (!log || log->n_blocks <= 0 || n_bytes <= 0) return;
    int rem = n_bytes;
    for (int idx = log->n_blocks - 1; idx >= 0 && rem > 0; idx--) {
        chat_block *b = &log->blocks[idx];
        if (b->type == BLK_TEXT) {
            int take = rem < b->u.text.len ? rem : b->u.text.len;
            log_mark_recent_buf(&b->u.text.src, b->u.text.len, b->u.text.cap, take, src);
            rem -= take;
        } else if (b->type == BLK_THINK) {
            int take = rem < b->u.think.len ? rem : b->u.think.len;
            log_mark_recent_buf(&b->u.think.src, b->u.think.len, b->u.think.len + 1, take, src);
            rem -= take;
        } else {
            break;
        }
    }
}

void log_add_notice(chat_log *log, const char *text, int dim) {
    if (!log || !text) return;
    chat_block *b = chat_log_alloc_block(log, BLK_NOTICE);
    if (b) {
        b->u.notice.text = strdup(text);
        b->u.notice.dim = dim;
    }
}

void log_add_stats(chat_log *log, int pp_toks, double pp_speed, int gen_toks, double tg_speed,
                   int spec_draft, int spec_accept, int mtp_draft, int mtp_accept, int dspark,
                   int ctx_pos, int max_ctx) {
    chat_block *b = chat_log_alloc_block(log, BLK_STATS);
    if (!b) return;
    b->u.stats.pp_toks = pp_toks; b->u.stats.pp_speed = pp_speed;
    b->u.stats.gen_toks = gen_toks; b->u.stats.tg_speed = tg_speed;
    b->u.stats.spec_draft = spec_draft; b->u.stats.spec_accept = spec_accept;
    b->u.stats.mtp_draft = mtp_draft; b->u.stats.mtp_accept = mtp_accept;
    b->u.stats.dspark = dspark;
    b->u.stats.ctx_pos = ctx_pos; b->u.stats.max_ctx = max_ctx;
}

void log_add_diff(chat_log *log, tools_vfs_diff_item *items, int n_items) {
    if (!log || !items || n_items <= 0) {
        tools_vfs_diff_items_free(items, n_items);
        return;
    }
    chat_block *b = chat_log_alloc_block(log, BLK_DIFF);
    if (!b) { tools_vfs_diff_items_free(items, n_items); return; }
    b->u.diff.items = items;
    b->u.diff.n_items = n_items;
}

void live_footer_render(const live_footer *lf, chat_streamer *st) {
    if (!lf || !st || !st->tty || lf->type == FOOTER_NONE) return;
    st->stopping = lf->stopping;
    if (lf->type == FOOTER_WARMUP) {
        streamer_draw_warmup_progress(st, lf->u.warmup.pieces, lf->u.warmup.n_pieces,
                                      lf->u.warmup.done_bytes, lf->u.warmup.total_bytes, 0);
        return;
    }
    if (lf->type == FOOTER_PP) {
        st->pp_est_tps = lf->u.pp.est_tps;
        streamer_draw_pp_progress_ex(st, lf->u.pp.cur, lf->u.pp.total, lf->u.pp.t0,
                                     lf->u.pp.ctx_pos, lf->u.pp.max_ctx,
                                     lf->u.pp.chunk_off, lf->u.pp.chunk_n,
                                     lf->u.pp.cur_layer, lf->u.pp.n_layers,
                                     lf->u.pp.chunk_t0);
        return;
    }
    st->pp_toks = lf->u.gen.pp_toks;
    st->pp_speed = lf->u.gen.pp_speed;
    st->t_start = lf->u.gen.t_start;
    st->spec_draft = lf->u.gen.spec_draft;
    st->spec_accept = lf->u.gen.spec_accept;
    st->mtp_draft = lf->u.gen.mtp_draft;
    st->mtp_accept = lf->u.gen.mtp_accept;
    st->ctx = lf->u.gen.max_ctx;
    streamer_draw_footer_ex(st, lf->u.gen.gen, lf->u.gen.on_cur_line);
}

static void chat_emit_token_text(chat_streamer *st, chat_log *log, const char *buf, int bl,
                                 int in_tool_call, int n_pending_tools, spec_src_t src) {
    if (bl <= 0) return;
    int was_in_think = st->in_think;
    int has_text_cb = (st->on_text_cb != NULL || st->on_text_src_cb != NULL);
    int skip_ws = (!st->in_think && !in_tool_call && n_pending_tools > 0 && is_all_whitespace(buf, bl));
    if (!skip_ws) {
        if (!has_text_cb && !was_in_think && !in_tool_call) {
            log_add_text_src_arr(log, buf, NULL, src, bl);
        }
        streamer_write_ex(st, buf, bl, src);
        if (!has_text_cb && was_in_think && !st->in_think && !in_tool_call) {
            const char *tclose = streamer_think_close(st);
            size_t tclose_len = strlen(tclose);
            const char *ct = strstr(buf, tclose);
            const char *after = ct ? (ct + tclose_len) : NULL;
            if (!after) {
                const char *gt = memchr(buf, '>', (size_t)bl);
                if (gt) after = gt + 1;
            }
            if (after && after < buf + bl) {
                log_add_text_src_arr(log, after, NULL, src, (int)(buf + bl - after));
            }
        }
        if (*streamer_global_sync_depth() == 0) fflush(stdout);
    }
}

static double chat_estimate_pp_tps(const chat_state *cs, int total_toks, int ctx_pos) {
    if (!cs || !cs->model) return 0.0;
    double base = xellm_estimate_pp_tps(cs->model, cs->engine, total_toks, ctx_pos);
    double sc = cs->pp_speed_scale > 0.0 ? cs->pp_speed_scale : 1.0;
    return base * sc;
}

static int ui_get_pos(const void *p) { return p ? *(const int *)p : 0; }

static void fmt_commas_long(long v, char *buf, size_t cap) {
    char raw[32];
    snprintf(raw, sizeof raw, "%ld", v);
    int len = (int)strlen(raw), neg = (raw[0] == '-'), digits = neg ? len - 1 : len, out = 0;
    if (neg && out + 1 < (int)cap) buf[out++] = '-';
    const char *p = raw + (neg ? 1 : 0);
    for (int i = 0; i < digits && out + 2 < (int)cap; i++) {
        if (i > 0 && ((digits - i) % 3) == 0) buf[out++] = ',';
        buf[out++] = p[i];
    }
    buf[out] = 0;
}

static void utf8_trunc_cols(const char *s, int max_cols, char *out, size_t cap) {
    if (!out || cap == 0) return;
    if (!s || max_cols <= 0) { out[0] = 0; return; }
    int vis = utf8_visible_cols(s, (int)strlen(s));
    if (vis <= max_cols) { snprintf(out, cap, "%s", s); return; }
    int keep = max_cols > 1 ? max_cols - 1 : 1;
    int i = 0, cols = 0, len = (int)strlen(s);
    while (i < len && cols < keep) {
        int cl = utf8_char_len((unsigned char)s[i]);
        if (i + cl > len) cl = len - i;
        i += cl;
        cols++;
    }
    size_t n = (size_t)i;
    if (n + 4 > cap) n = cap > 4 ? cap - 4 : 0;
    if (n > 0) memcpy(out, s, n);
    if (max_cols > 1 && n + 3 < cap) {
        out[n++] = (char)0xe2; out[n++] = (char)0x80; out[n++] = (char)0xa6;
    }
    out[n] = 0;
}

static void card_print_row(int inner_w, const char *k1, const char *v1, const char *k2, const char *v2) {
    int left_w = inner_w / 2, right_w = inner_w - left_w;
    int kv1_w = left_w - 12, kv2_w = right_w - 10;
    if (kv1_w < 6) kv1_w = 6;
    if (kv2_w < 6) kv2_w = 6;
    char fv1[128], fv2[128];
    utf8_trunc_cols(v1, kv1_w, fv1, sizeof fv1);
    utf8_trunc_cols(v2, kv2_w, fv2, sizeof fv2);
    int pad1 = left_w - 10 - utf8_visible_cols(fv1, (int)strlen(fv1));
    int pad2 = right_w - 9 - utf8_visible_cols(fv2, (int)strlen(fv2));
    if (pad1 < 1) pad1 = 1;
    if (pad2 < 1) pad2 = 1;
    fprintf(stdout, "\033[2m│\033[0m \033[2m%-8s\033[0m %s%*s\033[2m%-8s\033[0m %s%*s\033[2m│\033[0m\n",
            k1, fv1, pad1, "", k2, fv2, pad2, "");
}

typedef enum {
    MEM_SEG_RAM_TRUNK = 0,
    MEM_SEG_RAM_HEAD,
    MEM_SEG_RAM_MOE,
    MEM_SEG_RAM_MTP,
    MEM_SEG_MMAP_EMBD,
    MEM_SEG_MMAP_PLE,
    MEM_SEG_MMAP_MOE_ACT,
    MEM_SEG_MMAP_MOE_COLD,
    MEM_SEG_MMAP_OTHER
} mem_seg_kind;

typedef struct {
    mem_seg_kind kind;
    const char *label;
    size_t bytes;
    uint8_t r, g, b;
    uint8_t is_ram;
} mem_bar_seg;

static void fmt_mem_size(size_t bytes, char *buf, size_t cap) {
    if (bytes < 1024u * 1024u) {
        double kib = (double)bytes / 1024.0;
        snprintf(buf, cap, kib < 1.0 && bytes > 0 ? "<1 KiB" : "%.0f KiB", kib);
    } else if (bytes < 1024u * 1024u * 1024u) {
        double mib = (double)bytes / (1024.0 * 1024.0);
        snprintf(buf, cap, mib >= 100.0 ? "%.0f MiB" : "%.1f MiB", mib);
    } else {
        double gib = (double)bytes / (1024.0 * 1024.0 * 1024.0);
        snprintf(buf, cap, gib >= 10.0 ? "%.1f GiB" : "%.2f GiB", gib);
    }
}

static void mem_bar_add_seg(mem_bar_seg *segs, int *n_seg, mem_seg_kind kind,
                            const char *label, size_t bytes,
                            int is_light, uint8_t lr, uint8_t lg, uint8_t lb,
                            uint8_t dr, uint8_t dg, uint8_t db, uint8_t is_ram) {
    if (bytes == 0 || *n_seg >= 9) return;
    mem_bar_seg *s = &segs[(*n_seg)++];
    s->kind = kind;
    s->label = label;
    s->bytes = bytes;
    s->r = is_light ? lr : dr;
    s->g = is_light ? lg : dg;
    s->b = is_light ? lb : db;
    s->is_ram = is_ram;
}

static void card_print_mem_tree_row(int max_leg, const char *prefix,
                                    const mem_bar_seg *swatch_seg, int use_color,
                                    int is_group, const char *label, size_t bytes) {
    char sz[24], lbl[128];
    fmt_mem_size(bytes, sz, sizeof sz);
    int pfx_c = prefix ? utf8_visible_cols(prefix, (int)strlen(prefix)) : 0;
    int sw_c = swatch_seg ? 2 : 0;
    int sz_c = utf8_visible_cols(sz, (int)strlen(sz));
    int max_lbl = max_leg - pfx_c - sw_c - 1 - sz_c;
    if (max_lbl < 4) max_lbl = 4;
    utf8_trunc_cols(label, max_lbl, lbl, sizeof lbl);
    int lbl_c = utf8_visible_cols(lbl, (int)strlen(lbl));
    int pad = max_leg - pfx_c - sw_c - lbl_c - sz_c;
    if (pad < 1) pad = 1;

    fputs("\033[2m│\033[0m ", stdout);
    if (pfx_c > 0) fprintf(stdout, "\033[2m%s\033[0m", prefix);
    if (swatch_seg) {
        if (use_color)
            fprintf(stdout, "\033[38;2;%u;%u;%um■\033[0m ", swatch_seg->r, swatch_seg->g, swatch_seg->b);
        else
            fputs(swatch_seg->is_ram ? "█ " : "░ ", stdout);
    }
    if (is_group)
        fprintf(stdout, "\033[1m%s\033[0m", lbl);
    else
        fputs(lbl, stdout);
    fprintf(stdout, "%*s%s \033[2m│\033[0m\n", pad, "", sz);
}

static void card_print_memory_bar(const xellm_model *m, int inner_w, int is_light) {
    xellm_model_mem_stats ms;
    xellm_model_mem_breakdown(m, &ms);
    size_t tot = ms.ram_total_bytes + ms.mmap_total_bytes;
    if (tot == 0 || inner_w < 12) return;

    fputs("\033[2m├", stdout);
    for (int i = 0; i < inner_w; i++) fputs("─", stdout);
    fputs("┤\033[0m\n", stdout);

    char tot_s[24], right[48];
    fmt_mem_size(tot, tot_s, sizeof tot_s);
    snprintf(right, sizeof right, "total %s", tot_s);
    int right_c = utf8_visible_cols(right, (int)strlen(right));
    int gap = inner_w - 2 - 6 - right_c;
    if (gap < 1) gap = 1;
    fprintf(stdout, "\033[2m│\033[0m \033[2mMemory\033[0m%*s\033[2m%s\033[0m \033[2m│\033[0m\n",
            gap, "", right);

    mem_bar_seg segs[9];
    int n_seg = 0;
    size_t mmap_moe_cold = ms.mmap_moe_bytes > ms.mmap_moe_active_bytes
                               ? (ms.mmap_moe_bytes - ms.mmap_moe_active_bytes) : 0;
    mem_bar_add_seg(segs, &n_seg, MEM_SEG_RAM_TRUNK,     "Transformer layers",        ms.ram_trunk_bytes,       is_light,  37, 118, 235,  77, 158, 255, 1);
    mem_bar_add_seg(segs, &n_seg, MEM_SEG_RAM_HEAD,      "Output projection",         ms.ram_head_bytes,        is_light, 105,  95, 238, 138, 130, 252, 1);
    mem_bar_add_seg(segs, &n_seg, MEM_SEG_RAM_MOE,       "MoE experts (repacked)",    ms.ram_moe_bytes,         is_light,  14, 165, 155,  45, 212, 196, 1);
    mem_bar_add_seg(segs, &n_seg, MEM_SEG_RAM_MTP,       "Speculative drafter (MTP)", ms.ram_mtp_bytes,         is_light, 158,  72, 228, 192, 125, 252, 1);
    mem_bar_add_seg(segs, &n_seg, MEM_SEG_MMAP_EMBD,     "Token embeddings",          ms.mmap_embd_bytes,       is_light, 230, 148,  20, 248, 172,  38, 0);
    mem_bar_add_seg(segs, &n_seg, MEM_SEG_MMAP_PLE,      "Per-layer embeddings",      ms.mmap_ple_bytes,        is_light, 226,  86,  82, 245, 114, 108, 0);
    mem_bar_add_seg(segs, &n_seg, MEM_SEG_MMAP_MOE_ACT,  "active per token",          ms.mmap_moe_active_bytes, is_light,  22, 178, 114,  52, 211, 148, 0);
    mem_bar_add_seg(segs, &n_seg, MEM_SEG_MMAP_MOE_COLD, "cold on disk",              mmap_moe_cold,            is_light, 162, 176, 194,  80,  92, 108, 0);
    mem_bar_add_seg(segs, &n_seg, MEM_SEG_MMAP_OTHER,    "Other weights",             ms.mmap_other_bytes,      is_light, 194, 202, 214, 104, 114, 128, 0);

    int bar_w = inner_w - 2;
    if (bar_w > 128) bar_w = 128;
    int total_eighths = bar_w * 8;
    int eighths[9] = {0};
    int sum_e = 0, largest = 0;
    for (int i = 0; i < n_seg; i++) {
        int e = (int)((double)segs[i].bytes * (double)total_eighths / (double)tot + 0.5);
        if (e < 2) e = 2; /* >= 1/4 cell so tiny slices stay visible */
        eighths[i] = e;
        sum_e += e;
        if (segs[i].bytes > segs[largest].bytes) largest = i;
    }
    while (sum_e > total_eighths) {
        int best = -1;
        for (int i = 0; i < n_seg; i++) {
            if (eighths[i] > 2 && (best < 0 || eighths[i] > eighths[best])) best = i;
        }
        if (best < 0) {
            for (int i = 0; i < n_seg; i++) {
                if (eighths[i] > 1 && (best < 0 || eighths[i] > eighths[best])) best = i;
            }
        }
        if (best < 0) break;
        eighths[best]--;
        sum_e--;
    }
    if (sum_e < total_eighths) eighths[largest] += (total_eighths - sum_e);

    uint8_t owner[128 * 8];
    int pos = 0;
    for (int i = 0; i < n_seg; i++) {
        for (int k = 0; k < eighths[i] && pos < total_eighths; k++)
            owner[pos++] = (uint8_t)i;
    }
    while (pos < total_eighths) owner[pos++] = (uint8_t)(n_seg - 1);

    static const char *const EIGHTHS[8] = { "", "▏", "▎", "▍", "▌", "▋", "▊", "▉" };
    int use_color = (getenv("NO_COLOR") == NULL);
    fputs("\033[2m│\033[0m ", stdout);
    for (int c = 0; c < bar_w; c++) {
        int ls = owner[c * 8];
        int k = 1;
        while (k < 8 && owner[c * 8 + k] == ls) k++;
        if (!use_color) {
            fputs(segs[ls].is_ram ? "█" : "░", stdout);
        } else if (k == 8) {
            fprintf(stdout, "\033[0;38;2;%u;%u;%um█", segs[ls].r, segs[ls].g, segs[ls].b);
        } else {
            int rs = owner[c * 8 + 7];
            if (rs == ls) rs = owner[c * 8 + k];
            fprintf(stdout, "\033[38;2;%u;%u;%u;48;2;%u;%u;%um%s",
                    segs[ls].r, segs[ls].g, segs[ls].b,
                    segs[rs].r, segs[rs].g, segs[rs].b,
                    EIGHTHS[k]);
        }
    }
    int bar_pad = inner_w - 2 - bar_w;
    if (bar_pad < 0) bar_pad = 0;
    fprintf(stdout, "\033[0m%*s \033[2m│\033[0m\n", bar_pad, "");

    /* Tree-grouped legend: RAM and Disk (mmap) with box-drawing connectors */
    int max_leg = inner_w - 2;
    const mem_bar_seg *ram_segs[9];
    int n_ram = 0;
    const mem_bar_seg *seg_embd = NULL, *seg_ple = NULL;
    const mem_bar_seg *seg_moe_act = NULL, *seg_moe_cold = NULL, *seg_other = NULL;
    for (int i = 0; i < n_seg; i++) {
        if (segs[i].is_ram) {
            ram_segs[n_ram++] = &segs[i];
        } else {
            switch (segs[i].kind) {
            case MEM_SEG_MMAP_EMBD:     seg_embd     = &segs[i]; break;
            case MEM_SEG_MMAP_PLE:      seg_ple      = &segs[i]; break;
            case MEM_SEG_MMAP_MOE_ACT:  seg_moe_act  = &segs[i]; break;
            case MEM_SEG_MMAP_MOE_COLD: seg_moe_cold = &segs[i]; break;
            case MEM_SEG_MMAP_OTHER:    seg_other    = &segs[i]; break;
            default: break;
            }
        }
    }

    if (n_ram > 0) {
        card_print_mem_tree_row(max_leg, "", NULL, use_color, 1, "RAM", ms.ram_total_bytes);
        for (int k = 0; k < n_ram; k++) {
            const mem_bar_seg *s = ram_segs[k];
            const char *pfx = (k + 1 < n_ram) ? "├─ " : "└─ ";
            card_print_mem_tree_row(max_leg, pfx, s, use_color, 0, s->label, s->bytes);
        }
    }

    int has_moe = (seg_moe_act != NULL || seg_moe_cold != NULL);
    int n_disk = (seg_embd != NULL) + (seg_ple != NULL) + has_moe + (seg_other != NULL);
    if (n_disk > 0) {
        card_print_mem_tree_row(max_leg, "", NULL, use_color, 1, "Disk (mmap)", ms.mmap_total_bytes);
        int idx = 0;
        if (seg_embd) {
            idx++;
            card_print_mem_tree_row(max_leg, idx < n_disk ? "├─ " : "└─ ",
                                    seg_embd, use_color, 0, seg_embd->label, seg_embd->bytes);
        }
        if (seg_ple) {
            idx++;
            card_print_mem_tree_row(max_leg, idx < n_disk ? "├─ " : "└─ ",
                                    seg_ple, use_color, 0, seg_ple->label, seg_ple->bytes);
        }
        if (has_moe) {
            idx++;
            int last_disk = (idx == n_disk);
            const char *br = last_disk ? "└─ " : "├─ ";
            if (seg_moe_act && seg_moe_cold) {
                card_print_mem_tree_row(max_leg, br, NULL, use_color, 0, "MoE experts", ms.mmap_moe_bytes);
                card_print_mem_tree_row(max_leg, last_disk ? "   ├─ " : "│  ├─ ",
                                        seg_moe_act, use_color, 0, "active per token", seg_moe_act->bytes);
                card_print_mem_tree_row(max_leg, last_disk ? "   └─ " : "│  └─ ",
                                        seg_moe_cold, use_color, 0, "cold on disk", seg_moe_cold->bytes);
            } else if (seg_moe_act) {
                card_print_mem_tree_row(max_leg, br, seg_moe_act, use_color, 0,
                                        "MoE experts (active/tok)", seg_moe_act->bytes);
            } else {
                card_print_mem_tree_row(max_leg, br, seg_moe_cold, use_color, 0,
                                        "MoE experts (cold on disk)", seg_moe_cold->bytes);
            }
        }
        if (seg_other) {
            idx++;
            card_print_mem_tree_row(max_leg, "└─ ",
                                    seg_other, use_color, 0, seg_other->label, seg_other->bytes);
        }
    }

    if (ms.moe_n_expert > 0 && ms.moe_n_active > 0) {
        double pct = 100.0 * (double)ms.moe_n_active / (double)ms.moe_n_expert;
        char note_raw[96], note[96];
        snprintf(note_raw, sizeof note_raw, "MoE: %d/%d experts active per token (%.1f%%)",
                 ms.moe_n_active, ms.moe_n_expert, pct);
        utf8_trunc_cols(note_raw, max_leg, note, sizeof note);
        int note_c = utf8_visible_cols(note, (int)strlen(note));
        int npad = max_leg - note_c;
        if (npad < 0) npad = 0;
        fprintf(stdout, "\033[2m│\033[0m \033[2m%s\033[0m%*s \033[2m│\033[0m\n",
                note, npad, "");
    }
}

void chat_print_startup_card(const xellm_model *m, const xellm_engine *e, const chat_renderer *r,
                             const char *model_path, int ctx, float temp, float topp,
                             int topk, float repeat_penalty, int cols) {
    if (!r || !r->tty || !m) return;
    int bw = (cols >= 76) ? 76 : (cols >= 58 ? cols : 58);
    int inner_w = bw - 2;

    const char *base = model_path ? strrchr(model_path, '/') : NULL;
    const char *mfile = (base && base[1]) ? (base + 1) : (model_path ? model_path : "model");
    char stem[96];
    snprintf(stem, sizeof stem, "%s", mfile);
    size_t slen = strlen(stem);
    if (slen > 5 && !strcasecmp(stem + slen - 5, ".gguf")) stem[slen - 5] = 0;

    const char *aname = xellm_arch_profile_for(m)->name;
    double gib = (double)xellm_model_weight_bytes(m) / (1024.0 * 1024.0 * 1024.0);
    char meta[48];
    snprintf(meta, sizeof meta, "(%s, %.1f GiB)", aname, gib);

    int max_name = inner_w - 16 - (int)strlen(meta);
    if (max_name < 10) max_name = 10;
    char short_stem[96];
    utf8_trunc_cols(stem, max_name, short_stem, sizeof short_stem);

    char hdr_plain[192];
    snprintf(hdr_plain, sizeof hdr_plain, "─ xellm · %s %s ", short_stem, meta);
    int hdr_cols = utf8_visible_cols(hdr_plain, (int)strlen(hdr_plain));
    fputs("\033[2m╭─\033[0m \033[1mxellm\033[0m · ", stdout);
    fprintf(stdout, "\033[1m%s\033[0m \033[2m%s ", short_stem, meta);
    for (int i = hdr_cols; i < inner_w; i++) fputs("─", stdout);
    fputs("╮\033[0m\n", stdout);

    char ctx_num[32], eng_buf[64], ctx_buf[48], samp_buf[64], pen_buf[64], sess_buf[64], disp_buf[64], th_buf[32];
    fmt_commas_long(ctx, ctx_num, sizeof ctx_num);
    snprintf(ctx_buf, sizeof ctx_buf, "%s tok", ctx_num);
    snprintf(samp_buf, sizeof samp_buf, "temp %g · top-p %g", temp, topp);
    snprintf(pen_buf, sizeof pen_buf, "top-k %d · rep %g", topk, repeat_penalty);
    xellm_think_format_short(&r->think_cfg, r->fmt ? r->fmt->style : XELLM_CHAT_CHATML, th_buf, sizeof th_buf);
    char tools_buf[96] = "";
    if (r->has_tools) {
        int tp = 0, first = 1;
        tp += snprintf(tools_buf + tp, sizeof tools_buf - (size_t)tp, " · tools: ");
        if (r->has_tools & XELLM_TOOLS_READ)  { tp += snprintf(tools_buf + tp, sizeof tools_buf - (size_t)tp, "%sread", first ? "" : ","); first = 0; }
        if (r->has_tools & XELLM_TOOLS_WRITE) { tp += snprintf(tools_buf + tp, sizeof tools_buf - (size_t)tp, "%swrite", first ? "" : ","); first = 0; }
        if (r->has_tools & XELLM_TOOLS_MEMTREE) {
            char max_buf[24] = "";
            if (r->memtree_max_ctx > 0) {
                if (r->memtree_max_ctx >= 1024 && (r->memtree_max_ctx % 1024) == 0)
                    snprintf(max_buf, sizeof max_buf, "<=%dk", r->memtree_max_ctx / 1024);
                else
                    snprintf(max_buf, sizeof max_buf, "<=%d", r->memtree_max_ctx);
            }
            if (r->memtree_mode != XELLM_MEMTREE_MODE_NORMAL && max_buf[0]) {
                tp += snprintf(tools_buf + tp, sizeof tools_buf - (size_t)tp, "%smemtree(%s, %s)",
                               first ? "" : ",", memtree_mode_name((xellm_memtree_mode)r->memtree_mode), max_buf);
            } else if (r->memtree_mode != XELLM_MEMTREE_MODE_NORMAL) {
                tp += snprintf(tools_buf + tp, sizeof tools_buf - (size_t)tp, "%smemtree(%s)",
                               first ? "" : ",", memtree_mode_name((xellm_memtree_mode)r->memtree_mode));
            } else if (max_buf[0]) {
                tp += snprintf(tools_buf + tp, sizeof tools_buf - (size_t)tp, "%smemtree(%s)",
                               first ? "" : ",", max_buf);
            } else {
                tp += snprintf(tools_buf + tp, sizeof tools_buf - (size_t)tp, "%smemtree", first ? "" : ",");
            }
        }
    }
    snprintf(sess_buf, sizeof sess_buf, "think %s%s", th_buf, tools_buf);
    snprintf(disp_buf, sizeof disp_buf, "%s%s", display_mode_name(r->mode), r->has_vision ? " · vis" : "");

    char mtp_buf[64], ngram_buf[64];
    if (r->dspark) snprintf(mtp_buf, sizeof mtp_buf, "on (k=%d)", r->mtp_draft);
    else if (r->mtp) snprintf(mtp_buf, sizeof mtp_buf, "on (k=%d, p_min=%g)", r->mtp_draft, r->mtp_p_min);
    else snprintf(mtp_buf, sizeof mtp_buf, "off");

    if (r->ngram) snprintf(ngram_buf, sizeof ngram_buf, "on (n=%d, d=%d)", r->ngram_n, r->ngram_draft);
    else snprintf(ngram_buf, sizeof ngram_buf, "off");

    const char *kern = e ? xellm_engine_kernel(e) : "cpu";
    int nthr = e ? xellm_engine_threads(e) : 1;
    snprintf(eng_buf, sizeof eng_buf, "%s · %d thr", kern, nthr);

    card_print_row(inner_w, "Engine", eng_buf, "Context", ctx_buf);
    card_print_row(inner_w, "Sampling", samp_buf, "Penalty", pen_buf);
    card_print_row(inner_w, "Session", sess_buf, "Display", disp_buf);
    const char *spec_lbl = (r->dspark || (r->has_dspark_avail && !r->has_mtp_avail)) ? "DSpark" : "MTP";
    card_print_row(inner_w, spec_lbl, mtp_buf, "N-gram", ngram_buf);
    card_print_memory_bar(m, inner_w, r->is_light);

    fputs("\033[2m╰", stdout);
    for (int i = 0; i < inner_w; i++) fputs("─", stdout);
    fputs("╯\033[0m\n", stdout);

    int is_ink = (r->fmt && r->fmt->style == XELLM_CHAT_INKLING2);
    size_t n_cmds = 0;
    const slash_command *cmds = chat_slash_cmds(&n_cmds);
    for (size_t i = 0; i < n_cmds; i++) {
        if (!cmds[i].card_sig) continue;
        if (!slash_vis_ok(cmds[i].vis, is_ink, r->has_dspark_avail, r->has_mtp_avail,
                          r->has_tools, r->has_vision)) continue;
        cmd_print_row(cmds[i].card_sig, cmds[i].card_desc, cmds[i].card_key);
    }
    if (!is_ink)
        cmd_print_row("/think [val]", "Show/set max think tokens (off|on|N)", NULL);
}

static void chat_streamer_write_src_runs(chat_streamer *st, const char *text, const uint8_t *src, int len) {
    if (!text || len <= 0) return;
    if (!src || !st->display_spec) { streamer_write(st, text, len); return; }
    int i = 0;
    while (i < len) {
        uint8_t cur = src[i];
        int j = i + 1;
        while (j < len && src[j] == cur) j++;
        streamer_write_ex(st, text + i, j - i, (spec_src_t)cur);
        i = j;
    }
}

static void chat_replay_text_block(chat_renderer *r, int cols, const char *text, const uint8_t *src, int len) {
    chat_streamer st_r;
    streamer_init(&st_r, stdout, 1, 0, 0, 0, 0.0, 4096, NULL, NULL, streamer_now());
    if (r && r->fmt) streamer_set_think_tags(&st_r, r->fmt->think_open, r->fmt->think_close);
    st_r.disp_mode = r->mode;
    st_r.cols = cols;
    st_r.is_light = r->is_light;
    st_r.display_spec = r->display_spec;
    st_r.lines = &r->lines;
    if (text) chat_streamer_write_src_runs(&st_r, text, src, len);
    streamer_finish(&st_r);
}

void chat_emit_notice(chat_state *cs, const char *msg, int dim, int record_in_log) {
    if (!cs || !msg) return;
    if (record_in_log) log_add_notice(&cs->log, msg, dim);
    if (cs->renderer.tty) {
        if (dim) fprintf(stderr, "\033[2m%s\033[0m\n", msg);
        else fprintf(stderr, "%s\n", msg);
        line_tracker_add_text(&cs->renderer.lines, msg, 0, cs->renderer.cols);
        cs->renderer.conv_lines = line_tracker_phys_rows(&cs->renderer.lines, cs->renderer.cols);
    }
}

void chat_emit_image_notice(chat_state *cs, const char *msg, const xellm_image *preview) {
    if (!cs || !msg) return;
    chat_block *b = chat_log_alloc_block(&cs->log, BLK_NOTICE);
    if (b) {
        b->u.notice.text = strdup(msg);
        b->u.notice.dim = 0;
        if (preview && preview->rgb && preview->width > 0 && preview->height > 0) {
            size_t nb = (size_t)preview->width * (size_t)preview->height * 3u;
            b->u.notice.img_rgb = malloc(nb);
            if (b->u.notice.img_rgb) {
                memcpy(b->u.notice.img_rgb, preview->rgb, nb);
                b->u.notice.img_w = preview->width;
                b->u.notice.img_h = preview->height;
            }
        }
    }
    if (cs->renderer.tty) {
        fprintf(stderr, "%s\n", msg);
        line_tracker_add_text(&cs->renderer.lines, msg, 0, cs->renderer.cols);
        if (preview && preview->rgb && preview->width > 0 && preview->height > 0) {
            int max_rows = (cs->renderer.mode == DISPLAY_MODE_COMPACT) ? 5 : 10;
            int img_rows = xellm_terminal_image(stderr, preview->rgb, preview->width,
                                                preview->height, preview->width * 3, max_rows, 1);
            for (int r = 0; r < img_rows; r++) line_tracker_push(&cs->renderer.lines, 1);
        }
        cs->renderer.conv_lines = line_tracker_phys_rows(&cs->renderer.lines, cs->renderer.cols);
    }
}

chat_block *chat_log_active_tool(chat_log *log) {
    if (!log || log->n_blocks <= 0) return NULL;
    chat_block *tail = &log->blocks[log->n_blocks - 1];
    return (tail->type == BLK_TOOL && tail->u.tool.in_flight) ? tail : NULL;
}

static void on_log_think_finish_src(void *user, const char *think_text, const uint8_t *think_src, int len, double duration) {
    log_add_think_src((chat_log *)user, think_text, think_src, len, duration);
}

static void on_log_text_src_append(void *user, const char *text, const uint8_t *src, int len) {
    log_add_text_src_arr((chat_log *)user, text, src, SPEC_SRC_NONE, len);
}

void chat_renderer_redraw(chat_state *cs, chat_ui_turn_state *ui) {
    if (!cs || !cs->renderer.tty) return;
    chat_renderer *r = &cs->renderer;
    if (r->raw || r->streamer.raw) return;

    int prev_cols = r->cols > 0 ? r->cols : 80;
    int cols = streamer_get_terminal_cols();
    if (cols < 10) cols = 80;
    r->cols = cols;
    int term_rows = streamer_get_terminal_rows();

    int active_rows = 0, cur_line_extra = 0;
    if (ui && ui->in_gen_phase) {
        if (r->streamer.in_think && !r->streamer.raw) active_rows = r->streamer.think_rendered_lines;
        else if (ui->in_tool_call && !r->streamer.raw) {
            chat_block *ab = chat_log_active_tool(&cs->log);
            if (ab) active_rows = ab->u.tool.tr.rendered_lines;
        } else if (r->streamer.col > 0 && cols > 0) cur_line_extra = (r->streamer.col - 1) / cols;
    }
    int active_prev_rows = active_rows;
    if (cols != prev_cols && active_rows > 0 && cols < prev_cols) {
        active_rows = (active_rows * prev_cols + cols - 1) / cols;
    }

    int phys_lines = line_tracker_phys_rows(&r->lines, cols) + r->extra_up + active_rows + cur_line_extra;
    int prev_phys_lines = line_tracker_phys_rows(&r->lines, prev_cols) + r->extra_up + active_prev_rows;
    r->extra_up = 0;
    if (term_rows > 1 && (phys_lines >= term_rows - 1 || prev_phys_lines >= term_rows - 1)) {
        r->scrolled_viewport = 1;
    }

    int tail_text_idx = -1;
    if (ui && ui->in_gen_phase && !r->streamer.in_think && !ui->in_tool_call &&
        cs->log.n_blocks > ui->turn_block0 &&
        cs->log.blocks[cs->log.n_blocks - 1].type == BLK_TEXT) {
        tail_text_idx = cs->log.n_blocks - 1;
    }

    term_sync_begin(stdout, r->sync_output);
    streamer_clear_for_redraw(stdout, phys_lines, r->scrolled_viewport);
    line_tracker_reset(&r->lines);

    chat_block *active_tool = (ui && ui->in_gen_phase && ui->in_tool_call && !r->streamer.raw)
                              ? chat_log_active_tool(&cs->log) : NULL;
    for (int i = 0; i < cs->log.n_blocks; i++) {
        if (i == tail_text_idx) continue;
        chat_block *b = &cs->log.blocks[i];
        switch (b->type) {
        case BLK_USER:
            fputs("\033[1;32m▶ \033[0m", stdout);
            if (b->u.user.text) fputs(b->u.user.text, stdout);
            fputc('\n', stdout);
            line_tracker_add_text(&r->lines, b->u.user.text, 2, cols);
            break;
        case BLK_THINK:
            streamer_render_think_block_ex_src(stdout, cols, r->is_light, r->mode,
                                               b->u.think.text, r->display_spec ? b->u.think.src : NULL,
                                               b->u.think.text ? b->u.think.len : 0,
                                               b->u.think.duration, &r->lines);
            break;
        case BLK_TOOL:
            if (i > 0 && cs->log.blocks[i - 1].type == BLK_TEXT &&
                cs->log.blocks[i - 1].u.text.text &&
                !is_all_whitespace(cs->log.blocks[i - 1].u.text.text, cs->log.blocks[i - 1].u.text.len)) {
                const char *pt = cs->log.blocks[i - 1].u.text.text;
                int pl = cs->log.blocks[i - 1].u.text.len;
                if (!(pl >= 2 && pt[pl - 1] == '\n' && pt[pl - 2] == '\n')) {
                    fputc('\n', stdout);
                    line_tracker_push(&r->lines, 0);
                }
            }
            if (!b->u.tool.in_flight) {
                streamer_render_tool_call_themed(stdout, cols, r->is_light, r->mode, &b->u.tool.tc, b->u.tool.resp, &r->lines);
            } else {
                r->streamer.disp_mode = r->mode; r->streamer.cols = cols; r->streamer.is_light = r->is_light;
                b->u.tool.tr.st = &r->streamer;
                b->u.tool.tr.rendered_lines = 0;
                int tlines = tool_renderer_render(&b->u.tool.tr);
                if (b != active_tool) {
                    b->u.tool.tr.rendered_lines = 0;
                    for (int k = 0; k < tlines; k++) line_tracker_push(&r->lines, cols > 4 ? cols / 2 : 40);
                }
            }
            break;
        case BLK_TEXT:
            if (i > 0 && i + 1 < cs->log.n_blocks &&
                cs->log.blocks[i - 1].type == BLK_THINK &&
                cs->log.blocks[i + 1].type == BLK_TOOL &&
                b->u.text.text && is_all_whitespace(b->u.text.text, b->u.text.len)) {
                break;
            }
            if (b->u.text.text && !is_all_whitespace(b->u.text.text, b->u.text.len) &&
                i > 0 && (cs->log.blocks[i - 1].type == BLK_THINK || cs->log.blocks[i - 1].type == BLK_TOOL)) {
                fputc('\n', stdout);
                line_tracker_push(&r->lines, 0);
            }
            chat_replay_text_block(r, cols, b->u.text.text, b->u.text.src, b->u.text.len);
            break;
        case BLK_NOTICE:
            if (b->u.notice.text) {
                if (b->u.notice.dim == 2) fprintf(stdout, "\033[35m%s\033[0m\n", b->u.notice.text);
                else if (b->u.notice.dim) fprintf(stdout, "\033[2m%s\033[0m\n", b->u.notice.text);
                else fprintf(stdout, "%s\n", b->u.notice.text);
                line_tracker_add_text(&r->lines, b->u.notice.text, 0, cols);
            }
            if (b->u.notice.img_rgb && b->u.notice.img_w > 0 && b->u.notice.img_h > 0) {
                int max_rows = (r->mode == DISPLAY_MODE_COMPACT) ? 5 : 10;
                int img_rows = xellm_terminal_image(stdout, b->u.notice.img_rgb, b->u.notice.img_w,
                                                    b->u.notice.img_h, b->u.notice.img_w * 3, max_rows, 1);
                for (int ir = 0; ir < img_rows; ir++) line_tracker_push(&r->lines, 1);
            }
            break;
        case BLK_STATS: {
            char sbuf[256];
            streamer_format_footer(sbuf, sizeof sbuf, b->u.stats.pp_toks, b->u.stats.pp_speed,
                                   b->u.stats.gen_toks, b->u.stats.tg_speed,
                                   b->u.stats.spec_accept, b->u.stats.spec_draft,
                                   b->u.stats.mtp_accept, b->u.stats.mtp_draft,
                                   b->u.stats.dspark ? "dspark" : "mtp",
                                   b->u.stats.ctx_pos, b->u.stats.max_ctx);
            fprintf(stdout, "\033[2m%s\033[0m\n", sbuf);
            line_tracker_push(&r->lines, utf8_visible_cols(sbuf, (int)strlen(sbuf)));
            break;
        }
        case BLK_DIFF:
            chat_render_diff_block(stdout, r->is_light, cols, b->u.diff.items, b->u.diff.n_items, &r->lines);
            break;
        }
    }

    if (!ui && r->show_mode_msg) {
        char mbuf[96];
        snprintf(mbuf, sizeof mbuf, "⚙ display mode changed to %s", display_mode_name(r->mode));
        fprintf(stdout, "\033[2m%s\033[0m\n", mbuf);
        line_tracker_push(&r->lines, utf8_visible_cols(mbuf, (int)strlen(mbuf)));
        r->show_mode_msg = 0;
    }
    if (!ui && r->show_theme_msg) {
        char tmbuf[96];
        snprintf(tmbuf, sizeof tmbuf, "⚙ theme: %s%s", r->is_light ? "light" : "dark", r->theme_override < 0 ? " (auto)" : "");
        fprintf(stdout, "\033[2m%s\033[0m\n", tmbuf);
        line_tracker_push(&r->lines, utf8_visible_cols(tmbuf, (int)strlen(tmbuf)));
        r->show_theme_msg = 0;
    }

    if (ui && ui->in_gen_phase) {
        if (r->streamer.in_think && !r->streamer.raw) {
            r->streamer.disp_mode = r->mode; r->streamer.cols = cols; r->streamer.is_light = r->is_light;
            r->streamer.lines = &r->lines; r->streamer.conv_lines = line_tracker_phys_rows(&r->lines, cols);
            r->streamer.think_rendered_lines = 0;
            if (ui->footer.type == FOOTER_GEN) {
                r->streamer.pp_toks = ui->footer.u.gen.pp_toks; r->streamer.pp_speed = ui->footer.u.gen.pp_speed;
                r->streamer.gen = ui->footer.u.gen.gen; r->streamer.spec_draft = ui->footer.u.gen.spec_draft;
                r->streamer.spec_accept = ui->footer.u.gen.spec_accept; r->streamer.mtp_draft = ui->footer.u.gen.mtp_draft;
                r->streamer.mtp_accept = ui->footer.u.gen.mtp_accept;
            }
            streamer_render_think(&r->streamer);
        } else if (active_tool) {
            r->streamer.disp_mode = r->mode; r->streamer.cols = cols; r->streamer.is_light = r->is_light;
            r->streamer.lines = &r->lines; r->streamer.conv_lines = line_tracker_phys_rows(&r->lines, cols);
            live_footer_render(&ui->footer, &r->streamer);
        } else {
            free(r->streamer.think_buf); r->streamer.think_buf = NULL;
            free(r->streamer.think_src); r->streamer.think_src = NULL;
            double pp_speed = (ui->gen_start > ui->prefill_start) ? (ui->pp_toks / (ui->gen_start - ui->prefill_start)) : 0.0;
            chat_streamer new_st;
            streamer_init_ex(&new_st, stdout, 1, 0, r->raw,
                             r->streamer.think_open ? r->streamer.think_open : (r->fmt ? r->fmt->think_open : NULL),
                             r->streamer.think_close ? r->streamer.think_close : (r->fmt ? r->fmt->think_close : NULL),
                             ui->pp_toks, pp_speed, ui->ctx, ui_get_pos, &ui->ui_ctx_pos, ui->gen_start);
            new_st.disp_mode = r->mode; new_st.cols = cols; new_st.is_light = r->is_light;
            new_st.display_spec = r->display_spec; new_st.lines = &r->lines;
            new_st.conv_lines = line_tracker_phys_rows(&r->lines, cols); new_st.total_lines = 0;
            new_st.gen = (ui->footer.type == FOOTER_GEN) ? ui->footer.u.gen.gen : 0;
            new_st.spec_draft = r->streamer.spec_draft; new_st.spec_accept = r->streamer.spec_accept;
            new_st.mtp_draft = r->streamer.mtp_draft; new_st.mtp_accept = r->streamer.mtp_accept;
            new_st.dspark = r->dspark;
            new_st.on_think_finish_cb = r->streamer.on_think_finish_cb;
            new_st.on_think_finish_src_cb = r->streamer.on_think_finish_src_cb;
            new_st.think_finish_user = r->streamer.think_finish_user;
            fputs("\r\n\033[A\r", stdout);
            if (tail_text_idx >= 0 && cs->log.blocks[tail_text_idx].u.text.text) {
                chat_streamer_write_src_runs(&new_st, cs->log.blocks[tail_text_idx].u.text.text,
                                             cs->log.blocks[tail_text_idx].u.text.src,
                                             cs->log.blocks[tail_text_idx].u.text.len);
            }
            new_st.on_text_cb = r->streamer.on_text_cb;
            new_st.on_text_src_cb = r->streamer.on_text_src_cb;
            new_st.text_user = r->streamer.text_user;
            r->streamer = new_st;
            if (ui->footer.type == FOOTER_NONE) streamer_clear_footer(&r->streamer);
            else live_footer_render(&ui->footer, &r->streamer);
        }
    } else if (ui && ((ui->footer.type == FOOTER_PP && ui->footer.u.pp.drawn) ||
                      (ui->footer.type == FOOTER_WARMUP && ui->footer.u.warmup.drawn))) {
        live_footer_render(&ui->footer, &r->streamer);
    }

    term_sync_end(stdout, r->sync_output);

    r->conv_lines = line_tracker_phys_rows(&r->lines, cols);
    int new_active = 0;
    if (ui && ui->in_gen_phase) {
        if (r->streamer.in_think && !r->streamer.raw) new_active = r->streamer.think_rendered_lines;
        else if (active_tool) new_active = active_tool->u.tool.tr.rendered_lines;
    }
    r->scrolled_viewport = (term_rows > 1 && (r->conv_lines + new_active) >= term_rows - 1) ? 1 : 0;
}

int chat_check_auto_theme(chat_state *cs) {
    if (!cs || !cs->renderer.tty || cs->renderer.theme_override >= 0) return 0;
    int nl = streamer_refresh_light_theme();
    if (nl != cs->renderer.is_light) {
        cs->renderer.is_light = nl;
        cs->renderer.streamer.is_light = nl;
        return 1;
    }
    return 0;
}

static void ui_raw_account_and_emit(chat_streamer *st, const char *s, int len,
                                    int tty, const char *sgr_prefix, const char *sgr_suffix) {
    if (!s || len <= 0) return;
    if (tty && st) streamer_update_cols(st);
    if (tty && sgr_prefix) fputs(sgr_prefix, stdout);
    for (int i = 0; i < len; i++) {
        unsigned char c = (unsigned char)s[i];
        if (c == '\n') {
            if (tty) {
                fputs("\033[0m\r\n\033[2K", stdout);
                if (sgr_prefix) fputs(sgr_prefix, stdout);
            } else fputc('\n', stdout);
            if (st) {
                if (st->lines) line_tracker_push(st->lines, st->col);
                st->total_lines++; st->conv_lines++; st->col = 0; st->at_line_start = 1;
            }
        } else {
            int is_lead = ((c & 0xc0) != 0x80);
            int wrapped = 0;
            if (tty && st && st->cols > 0 && st->col >= st->cols && is_lead) {
                st->col = 0;
                wrapped = 1;
            }
            fputc(s[i], stdout);
            if (wrapped && (c & 0x80) == 0) fputs("\033[K", stdout);
            if (st) { if (is_lead) st->col++; st->at_line_start = 0; }
        }
    }
    if (tty && sgr_suffix) fputs(sgr_suffix, stdout);
}

static void ui_emit_raw_asst_continue(chat_streamer *st, const xellm_chat_fmt *fmt, int think, int tty) {
    if (!fmt) return;
    if (fmt->style == XELLM_CHAT_GEMMA4) {
        static const char gm_turn[] = "<|turn>model\n";
        ui_raw_account_and_emit(st, gm_turn, (int)sizeof(gm_turn) - 1, tty, NULL, NULL);
        if (think) {
            const char *topen = fmt->think_open ? fmt->think_open : "<|channel>thought\n";
            ui_raw_account_and_emit(st, topen, (int)strlen(topen), tty, tty ? "\033[2m" : NULL, NULL);
        } else {
            static const char gm_nothink[] = "<|channel>thought\n<channel|>";
            ui_raw_account_and_emit(st, gm_nothink, (int)sizeof(gm_nothink) - 1, tty, NULL, NULL);
        }
        return;
    }
    const char *asst = chat_asst_continue(fmt, think);
    if (!asst) return;
    if (think && fmt->think_open && fmt->think_open[0]) {
        const char *tp = strstr(asst, fmt->think_open);
        if (tp) {
            int pfx_len = (int)(tp - asst);
            if (pfx_len > 0) ui_raw_account_and_emit(st, asst, pfx_len, tty, NULL, NULL);
            ui_raw_account_and_emit(st, tp, (int)strlen(tp), tty, tty ? "\033[2m" : NULL, NULL);
            return;
        }
    }
    ui_raw_account_and_emit(st, asst, (int)strlen(asst), tty, NULL, NULL);
}

static void ui_emit_raw_tool_responses(chat_ui_turn_state *ui, const chat_event_node *ev) {
    chat_renderer *r = &ui->state->renderer;
    const xellm_chat_fmt *fmt = ui->fmt;
    if (ui->tty) streamer_clear_footer(&r->streamer);

    xellm_sbuf tr_buf;
    xellm_sbuf_init(&tr_buf);
    if (fmt->style == XELLM_CHAT_INKLING2) {
        for (int pi = 0; pi < ev->n_tools; pi++) {
            xellm_sbuf_printf(&tr_buf, "<|message_tool|>%s<|content_text|>%s<|end_message|>",
                            ev->tools[pi].call.func_name ? ev->tools[pi].call.func_name : "",
                            ev->tools[pi].resp ? ev->tools[pi].resp : "");
        }
    } else {
        for (int pi = 0; pi < ev->n_tools; pi++) {
            xellm_format_tool_response(&tr_buf, fmt, ev->tools[pi].call.func_name,
                                     ev->tools[pi].resp, pi, ev->n_tools);
        }
    }
    if (tr_buf.len > 0) {
        ui_raw_account_and_emit(&r->streamer, tr_buf.data, (int)tr_buf.len,
                                ui->tty, ui->tty ? "\033[2m" : NULL, ui->tty ? "\033[0m" : NULL);
    }
    xellm_sbuf_free(&tr_buf);

    if (!ev->arg0) ui_emit_raw_asst_continue(&r->streamer, fmt, ui->think, ui->tty);
    fflush(stdout);
}

void ui_handle_event(chat_ui_turn_state *ui, const chat_event_node *ev) {
    chat_renderer *r = &ui->state->renderer;
    chat_log *log = &ui->state->log;
    switch (ev->type) {
    case CEV_PP_PROGRESS:
        if (ev->ctx_pos > 0) ui->ui_ctx_pos = ev->ctx_pos;
        ui->pp_chunk_off = ev->chunk_off; ui->pp_chunk_n = ev->chunk_n;
        ui->footer.type = FOOTER_PP;
        ui->footer.u.pp.cur = ev->arg0; ui->footer.u.pp.total = ev->arg1; ui->footer.u.pp.t0 = ev->fval0;
        ui->footer.u.pp.chunk_off = ev->chunk_off; ui->footer.u.pp.chunk_n = ev->chunk_n;
        ui->footer.u.pp.cur_layer = ev->cur_layer; ui->footer.u.pp.n_layers = ev->n_layers;
        ui->footer.u.pp.chunk_t0 = ev->chunk_t0;
        ui->footer.u.pp.est_tps = (ev->n_layers >= 0)
            ? chat_estimate_pp_tps(ui->state, ev->arg1, ui->ui_ctx_pos) : 0.0;
        ui->footer.u.pp.ctx_pos = ui->ui_ctx_pos; ui->footer.u.pp.max_ctx = ui->ctx; ui->footer.u.pp.drawn = 1;
        live_footer_render(&ui->footer, &r->streamer);
        break;
    case CEV_GEN_BEGIN: {
        ui->pp_toks = ev->arg0; ui->ui_ctx_pos = ev->ctx_pos; ui->prefill_start = ev->fval0; ui->gen_start = ev->fval1;
        double pp_speed0 = (ui->gen_start > ui->prefill_start) ? (ui->pp_toks / (ui->gen_start - ui->prefill_start)) : 0.0;
        if (ui->tty && ui->footer.type == FOOTER_PP && ui->footer.u.pp.drawn) streamer_clear_footer(&r->streamer);
        int init_think = (ui->fmt->style == XELLM_CHAT_GEMMA4 || ui->fmt->style == XELLM_CHAT_INKLING2) ? 0 : ui->think;
        streamer_init_ex(&r->streamer, stdout, ui->tty, init_think, ui->raw,
                         ui->fmt->think_open, ui->fmt->think_close,
                         ui->pp_toks, pp_speed0, ui->ctx, ui_get_pos, &ui->ui_ctx_pos, ui->gen_start);
        r->streamer.disp_mode = r->mode; r->streamer.display_spec = r->display_spec; r->streamer.dspark = r->dspark;
        r->streamer.lines = &r->lines; r->streamer.conv_lines = r->conv_lines;
        r->streamer.on_think_finish_src_cb = on_log_think_finish_src; r->streamer.think_finish_user = log;
        if (ui->tty && !ui->raw) { r->streamer.on_text_src_cb = on_log_text_src_append; r->streamer.text_user = log; }
        ui->in_gen_phase = 1; ui->n_pending_tools = 0; ui->tok_lens_head = 0; ui->tok_lens_count = 0;
        ui->footer.type = FOOTER_GEN;
        memset(&ui->footer.u.gen, 0, sizeof ui->footer.u.gen);
        ui->footer.u.gen.pp_toks = ui->pp_toks; ui->footer.u.gen.pp_speed = pp_speed0;
        ui->footer.u.gen.t_start = ui->gen_start; ui->footer.u.gen.ctx_pos = ui->ui_ctx_pos; ui->footer.u.gen.max_ctx = ui->ctx;
        break;
    }
    case CEV_THINK_FORCE_CLOSE:
        if (ui->in_gen_phase) streamer_finish_think(&r->streamer);
        break;
    case CEV_TOKEN_TEXT: {
        if (!ui->in_gen_phase) break;
        ui->ui_ctx_pos = ev->ctx_pos;
        ui->footer.type = FOOTER_GEN;
        ui->footer.u.gen.gen = ev->arg0 + 1;
        ui->footer.u.gen.spec_draft = ev->spec_draft; ui->footer.u.gen.spec_accept = ev->spec_accept;
        ui->footer.u.gen.mtp_draft = ev->mtp_draft; ui->footer.u.gen.mtp_accept = ev->mtp_accept;
        ui->footer.u.gen.ctx_pos = ev->ctx_pos;
        r->streamer.gen = ev->arg0 + 1;
        r->streamer.spec_draft = ev->spec_draft; r->streamer.spec_accept = ev->spec_accept;
        r->streamer.mtp_draft = ev->mtp_draft; r->streamer.mtp_accept = ev->mtp_accept;
        int prev_lines = r->streamer.total_lines;
        if (ui->tty) streamer_sync_begin(&r->streamer);
        chat_emit_token_text(&r->streamer, log, ev->text, ev->text_len, ev->arg1, ev->arg2, ev->spec_src);
        if (!ev->arg1 && !(ui->n_pending_tools > 0 && is_all_whitespace(ev->text, ev->text_len))) {
            ui->footer.u.gen.on_cur_line = 0;
            if (ev->text_len > 0) {
                ui->tok_lens[ui->tok_lens_head] = ev->text_len;
                ui->tok_lens_head = (ui->tok_lens_head + 1) & 15;
                if (ui->tok_lens_count < 16) ui->tok_lens_count++;
            }
        }
        if (ui->tty) {
            double tn = streamer_now();
            if (ev->arg0 == 0 || r->streamer.total_lines != prev_lines || tn - r->streamer.t_last_stat >= 0.08) {
                live_footer_render(&ui->footer, &r->streamer);
            }
            streamer_sync_end(&r->streamer);
        }
        break;
    }
    case CEV_NGRAM_MATCH: {
        if (!ui->in_gen_phase) break;
        int n = ev->arg0 < ui->tok_lens_count ? ev->arg0 : ui->tok_lens_count;
        if (n > 16) n = 16;
        int match_bytes = 0;
        for (int k = 0; k < n; k++) match_bytes += ui->tok_lens[(ui->tok_lens_head - 1 - k + 16) & 15];
        if (match_bytes > 0) {
            if (r->streamer.in_think) {
                streamer_mark_recent_src(&r->streamer, match_bytes, SPEC_SRC_NGRAM_MATCH);
            } else {
                log_mark_recent_src(log, match_bytes, SPEC_SRC_NGRAM_MATCH);
                streamer_mark_recent_src(&r->streamer, match_bytes, SPEC_SRC_NGRAM_MATCH);
                if (ui->tty) live_footer_render(&ui->footer, &r->streamer);
            }
        }
        break;
    }
    case CEV_STATS_TICK:
        if (!ui->in_gen_phase) break;
        ui->ui_ctx_pos = ev->ctx_pos;
        if (ui->footer.type == FOOTER_GEN) {
            ui->footer.u.gen.gen = ev->arg0;
            ui->footer.u.gen.spec_draft = ev->spec_draft; ui->footer.u.gen.spec_accept = ev->spec_accept;
            ui->footer.u.gen.mtp_draft = ev->mtp_draft; ui->footer.u.gen.mtp_accept = ev->mtp_accept;
            ui->footer.u.gen.ctx_pos = ev->ctx_pos;
        }
        r->streamer.gen = ev->arg0;
        r->streamer.spec_draft = ev->spec_draft; r->streamer.spec_accept = ev->spec_accept;
        r->streamer.mtp_draft = ev->mtp_draft; r->streamer.mtp_accept = ev->mtp_accept;
        if (ui->tty && ui->footer.type == FOOTER_GEN) {
            double tn = streamer_now();
            if (tn - r->streamer.t_last_stat >= 0.08) live_footer_render(&ui->footer, &r->streamer);
        }
        break;
    case CEV_TOOL_START: {
        if (!ui->in_gen_phase) break;
        ui->in_tool_call = 1;
        r->streamer.gen = ev->arg0 + 1;
        if (ui->footer.type == FOOTER_GEN) ui->footer.u.gen.gen = ev->arg0 + 1;
        if (ev->arg1 == 1 && ev->text2 && ev->text2_len > 0 && !r->streamer.in_think) {
            if (!(r->streamer.just_finished_think && is_all_whitespace(ev->text2, ev->text2_len))) {
                if (!r->streamer.on_text_cb && !r->streamer.on_text_src_cb) log_add_text(log, ev->text2, ev->text2_len);
                streamer_write(&r->streamer, ev->text2, ev->text2_len);
            }
        }
        if (r->streamer.in_think) {
            if (r->streamer.raw && ui->tty) streamer_clear_footer(&r->streamer);
            streamer_finish_think(&r->streamer);
        }
        streamer_on_tool_call_start(&r->streamer);
        chat_block *tb = log_add_tool(log, 1);
        if (!r->streamer.raw && ui->tty) {
            ui->footer.u.gen.on_cur_line = 1;
            if (tb) {
                streamer_sync_begin(&r->streamer);
                tool_renderer_init(&tb->u.tool.tr, &r->streamer);
                tb->u.tool.tr.in_flight = 1;
                if (ev->text && ev->text_len > 0) tool_renderer_update_stream(&tb->u.tool.tr, ev->text);
                if (ui->footer.type == FOOTER_GEN) live_footer_render(&ui->footer, &r->streamer);
                ui->t_last_tool_render = streamer_now();
                streamer_sync_end(&r->streamer);
            }
        } else {
            streamer_write_raw_tool(&r->streamer, ev->text, ev->text_len, SPEC_SRC_NONE);
            if (ui->tty && ui->footer.type == FOOTER_GEN) live_footer_render(&ui->footer, &r->streamer);
        }
        break;
    }
    case CEV_TOOL_STREAM: {
        if (!ui->in_gen_phase) break;
        if (ev->arg0 > 0) {
            r->streamer.gen = ev->arg0;
            if (ui->footer.type == FOOTER_GEN) ui->footer.u.gen.gen = ev->arg0;
        }
        chat_block *tb = chat_log_active_tool(log);
        if (!r->streamer.raw && ui->tty) {
            if (tb && ev->text) {
                double tn = streamer_now();
                if (tn - ui->t_last_tool_render >= 0.08) {
                    streamer_sync_begin(&r->streamer);
                    tool_renderer_update_stream(&tb->u.tool.tr, ev->text);
                    if (ui->footer.type == FOOTER_GEN) live_footer_render(&ui->footer, &r->streamer);
                    streamer_sync_end(&r->streamer);
                    ui->t_last_tool_render = tn;
                }
            }
        } else {
            streamer_write_raw_tool(&r->streamer, ev->text2, ev->text2_len, ev->spec_src);
            if (ui->tty && ui->footer.type == FOOTER_GEN) live_footer_render(&ui->footer, &r->streamer);
        }
        break;
    }
    case CEV_TOOL_DONE: {
        if (!ui->in_gen_phase) break;
        ui->in_tool_call = 0;
        ui->t_last_tool_render = 0.0;
        chat_block *tb = chat_log_active_tool(log);
        if (ev->arg0 && tb) {
            tool_call_copy(&tb->u.tool.tc, &ev->call);
            tool_call_copy(&tb->u.tool.tr.tc, &ev->call);
            if (!r->streamer.raw && ui->tty) {
                streamer_sync_begin(&r->streamer);
                int tlines = tool_renderer_render(&tb->u.tool.tr);
                r->streamer.total_lines += tlines;
                r->streamer.conv_lines += tlines;
                for (int k = 0; k < tlines; k++) line_tracker_push(&r->lines, r->cols > 4 ? r->cols / 2 : 40);
                tb->u.tool.tr.rendered_lines = 0;
                if (ui->footer.type == FOOTER_GEN) live_footer_render(&ui->footer, &r->streamer);
                streamer_sync_end(&r->streamer);
            }
            ui->n_pending_tools++;
        } else {
            if (tb && !r->streamer.raw && ui->tty) tool_renderer_finish(&tb->u.tool.tr);
            if (tb && log->n_blocks > 0) chat_block_free(&log->blocks[--log->n_blocks]);
        }
        break;
    }
    case CEV_TOOL_PREFILL_BEGIN: {
        if (!ui->in_gen_phase) break;
        int matched = 0;
        for (int i = log->n_blocks - 1; i >= ui->turn_block0 && matched < ev->n_tools; i--) {
            if (log->blocks[i].type == BLK_TOOL && log->blocks[i].u.tool.in_flight) {
                int pi = ev->n_tools - 1 - matched;
                tool_call_copy(&log->blocks[i].u.tool.tc, &ev->tools[pi].call);
                tool_call_copy(&log->blocks[i].u.tool.tr.tc, &ev->tools[pi].call);
                free(log->blocks[i].u.tool.resp);
                log->blocks[i].u.tool.resp = ev->tools[pi].resp ? strdup(ev->tools[pi].resp) : NULL;
                log->blocks[i].u.tool.in_flight = 0;
                matched++;
            }
        }
        ui->n_pending_tools = 0;
        ui->footer.type = FOOTER_NONE;
        memset(&ui->footer.u.pp, 0, sizeof ui->footer.u.pp);
        if (ui->tool_pause_t0 <= 0.0) ui->tool_pause_t0 = streamer_now();
        if (ui->tty && !ui->raw) chat_renderer_redraw(ui->state, ui);
        else if (r->streamer.raw || !ui->tty) ui_emit_raw_tool_responses(ui, ev);
        break;
    }
    case CEV_TOOL_PREFILL_END:
        if (!ui->in_gen_phase) break;
        ui->ui_ctx_pos = ev->ctx_pos;
        if (ui->tool_pause_t0 > 0.0) {
            ui->footer.u.gen.t_start += (streamer_now() - ui->tool_pause_t0);
            ui->tool_pause_t0 = 0.0;
        }
        ui->footer.type = FOOTER_GEN;
        ui->footer.u.gen.on_cur_line = 0;
        ui->footer.u.gen.pp_toks = ev->arg1; ui->footer.u.gen.pp_speed = ev->fval0; ui->footer.u.gen.ctx_pos = ev->ctx_pos;
        r->streamer.t_start = ui->footer.u.gen.t_start;
        r->streamer.ctx = ui->footer.u.gen.max_ctx;
        streamer_on_tool_call_end(&r->streamer, ev->arg0, ev->arg1, ev->fval0);
        break;
    case CEV_MEMTREE_REWIND: {
        if (!ui->in_gen_phase) break;
        for (int i = log->n_blocks - 1; i >= ui->turn_block0; i--) {
            if (log->blocks[i].type == BLK_TOOL && log->blocks[i].u.tool.in_flight) {
                log->blocks[i].u.tool.in_flight = 0;
                if (!log->blocks[i].u.tool.resp) log->blocks[i].u.tool.resp = strdup("[rewound]");
                break;
            }
        }
        ui->n_pending_tools = 0;
        ui->footer.type = FOOTER_NONE;
        memset(&ui->footer.u.pp, 0, sizeof ui->footer.u.pp);
        if (ui->tool_pause_t0 <= 0.0) ui->tool_pause_t0 = streamer_now();
        if (ev->text && *ev->text) {
            log_add_notice(log, ev->text, 2);
            if (ui->tty && !ui->raw) {
                chat_renderer_redraw(ui->state, ui);
            } else {
                if (ui->tty) streamer_clear_footer(&r->streamer);
                ui_raw_account_and_emit(&r->streamer, ev->text, ev->text_len,
                                        ui->tty, ui->tty ? "\033[35m" : NULL, ui->tty ? "\033[0m" : NULL);
                ui_raw_account_and_emit(&r->streamer, "\n", 1, ui->tty, NULL, NULL);
                if (ev->text2 && ev->text2_len > 0) {
                    ui_raw_account_and_emit(&r->streamer, ev->text2, ev->text2_len,
                                            ui->tty, ui->tty ? "\033[35m" : NULL, ui->tty ? "\033[0m" : NULL);
                    ui_emit_raw_asst_continue(&r->streamer, ui->fmt, ui->think, ui->tty);
                }
                fflush(stdout);
            }
        }
        break;
    }
    case CEV_MEMTREE_MARKER: {
        if ((ui->raw || !ui->tty) && ev->text && ev->text_len > 0) {
            if (ui->tty && ui->footer.type == FOOTER_PP && ui->footer.u.pp.drawn) {
                streamer_clear_footer(&r->streamer);
                ui->footer.u.pp.drawn = 0;
            }
            ui_raw_account_and_emit(&r->streamer, ev->text, ev->text_len,
                                    ui->tty, ui->tty ? "\033[35m" : NULL, ui->tty ? "\033[0m" : NULL);
            if (ev->arg0) ui_emit_raw_asst_continue(&r->streamer, ui->fmt, ui->think, ui->tty);
            fflush(stdout);
        }
        break;
    }
    case CEV_WARMUP:
        if (ui->in_gen_phase && ui->warmup_pause_t0 <= 0.0) ui->warmup_pause_t0 = streamer_now();
        ui->footer.type = FOOTER_WARMUP;
        ui->footer.u.warmup.n_pieces = ev->n_pieces;
        if (ev->n_pieces > 0) memcpy(ui->footer.u.warmup.pieces, ev->pieces, (size_t)ev->n_pieces);
        ui->footer.u.warmup.done_bytes = ev->done_bytes;
        ui->footer.u.warmup.total_bytes = ev->total_bytes;
        ui->footer.u.warmup.drawn = 1;
        live_footer_render(&ui->footer, &r->streamer);
        if (ui->tty) fflush(stdout);
        break;
    case CEV_NOTICE: {
        if (ui->footer.type == FOOTER_WARMUP) {
            if (ui->tty && ui->footer.u.warmup.drawn) streamer_clear_footer(&r->streamer);
            ui->footer.u.warmup.drawn = 0;
            if (ui->in_gen_phase) {
                if (ui->warmup_pause_t0 > 0.0) {
                    ui->footer.u.gen.t_start += (streamer_now() - ui->warmup_pause_t0);
                    r->streamer.t_start = ui->footer.u.gen.t_start;
                    ui->warmup_pause_t0 = 0.0;
                }
                ui->footer.type = FOOTER_GEN;
            } else {
                ui->footer.type = FOOTER_NONE;
            }
        }
        if (ev->text && ev->text[0]) {
            log_add_notice(log, ev->text, ev->arg0);
            if (ui->tty) {
                if (!ui->in_gen_phase) {
                    if (ev->arg0) fprintf(stdout, "\r\033[2K\033[2m%s\033[0m\n\r\n\033[A\r", ev->text);
                    else          fprintf(stdout, "\r\033[2K%s\n\r\n\033[A\r", ev->text);
                    fflush(stdout);
                    line_tracker_add_text(&r->lines, ev->text, 0, r->cols);
                    r->conv_lines = line_tracker_phys_rows(&r->lines, r->cols);
                } else if (!ui->raw) {
                    chat_renderer_redraw(ui->state, ui);
                } else {
                    streamer_clear_footer(&r->streamer);
                    ui_raw_account_and_emit(&r->streamer, "\n", 1, 1, NULL, NULL);
                    ui_raw_account_and_emit(&r->streamer, ev->text, ev->text_len, 1,
                                            ev->arg0 ? "\033[2m" : NULL, ev->arg0 ? "\033[0m" : NULL);
                    ui_raw_account_and_emit(&r->streamer, "\n", 1, 1, NULL, NULL);
                    if (ui->footer.type == FOOTER_GEN) live_footer_render(&ui->footer, &r->streamer);
                    fflush(stdout);
                }
            }
        }
        break;
    }
    case CEV_TURN_DONE:
        ui->worker_done = 1;
        break;
    }
}
