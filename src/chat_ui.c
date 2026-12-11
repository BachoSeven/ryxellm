#define _GNU_SOURCE
#define _POSIX_C_SOURCE 200809L
#include "cli_opts.h"
#include "arch_profile.h"
#include "chat_fmt.h"
#include "engine.h"
#include "gen_stream.h"
#include "model.h"
#include "quant.h"
#include "sbuf.h"
#include "streamer.h"
#include "tok.h"
#include "tools.h"
#include "memtree.h"
#include "vendor/stb_ds.h"
#include "vision.h"
#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <readline/history.h>
#include <readline/readline.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <termios.h>
#include <time.h>
#include <unistd.h>

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}
#include "chat_ui.h"

typedef enum {
    BLK_USER,
    BLK_THINK,
    BLK_TOOL,
    BLK_TEXT,
    BLK_NOTICE,
    BLK_STATS,
    BLK_DIFF
} chat_block_type;

typedef struct {
    chat_block_type type;
    union {
        struct {
            char *text;
        } user;
        struct {
            char *text;
            uint8_t *src;
            int len;
            int cap;
            double duration;
        } think;
        struct {
            tool_call tc;
            char *resp;
            int in_flight;
            tool_renderer tr;
        } tool;
        struct {
            char *text;
            uint8_t *src;
            int len;
            int cap;
        } text;
        struct {
            char *text;
            int dim;
        } notice;
        struct {
            int pp_toks;
            double pp_speed;
            int gen_toks;
            double tg_speed;
            int spec_draft;
            int spec_accept;
            int mtp_draft;
            int mtp_accept;
            int ctx_pos;
            int max_ctx;
        } stats;
        struct {
            tools_vfs_diff_item *items;
            int n_items;
        } diff;
    } u;
} chat_block;

typedef struct {
    chat_block *blocks;
    int n_blocks;
    int cap_blocks;
    int *turn_starts;
    int n_turns;
    int cap_turns;
} chat_log;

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
    case BLK_NOTICE: free(b->u.notice.text); break;
    case BLK_STATS:  break;
    case BLK_DIFF:   tools_vfs_diff_items_free(b->u.diff.items, b->u.diff.n_items); break;
    }
    memset(b, 0, sizeof *b);
}

static void chat_log_clear(chat_log *log) {
    if (!log) return;
    for (int i = 0; i < log->n_blocks; i++) chat_block_free(&log->blocks[i]);
    log->n_blocks = 0;
    log->n_turns = 0;
}

static void chat_log_free(chat_log *log) {
    if (!log) return;
    chat_log_clear(log);
    free(log->blocks);
    free(log->turn_starts);
    memset(log, 0, sizeof *log);
}

static void chat_log_truncate(chat_log *log, int n_blocks) {
    if (!log || n_blocks < 0 || n_blocks >= log->n_blocks) return;
    for (int i = n_blocks; i < log->n_blocks; i++) chat_block_free(&log->blocks[i]);
    log->n_blocks = n_blocks;
}

static void chat_log_push_turn(chat_log *log, int start_idx) {
    if (!log) return;
    LFM_DA_RESERVE(log->turn_starts, log->cap_turns, log->n_turns + 1);
    if (log->n_turns < log->cap_turns) {
        log->turn_starts[log->n_turns++] = start_idx;
    }
}

static chat_block *chat_log_alloc_block(chat_log *log, chat_block_type type) {
    if (!log) return NULL;
    LFM_DA_RESERVE(log->blocks, log->cap_blocks, log->n_blocks + 1);
    if (log->n_blocks >= log->cap_blocks) return NULL;
    chat_block *b = &log->blocks[log->n_blocks++];
    memset(b, 0, sizeof *b);
    b->type = type;
    return b;
}

static void log_add_user(chat_log *log, const char *text) {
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

static void log_add_think(chat_log *log, const char *text, int len, double duration) {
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
    if (log->n_blocks > 0 && log->blocks[log->n_blocks - 1].type == BLK_TEXT) {
        chat_block *prev = &log->blocks[log->n_blocks - 1];
        if (prev->u.text.len + len + 1 > prev->u.text.cap) {
            int ncap = prev->u.text.cap ? prev->u.text.cap * 2 : 256;
            while (ncap < prev->u.text.len + len + 1) ncap *= 2;
            char *nb = realloc(prev->u.text.text, (size_t)ncap);
            if (!nb) return;
            prev->u.text.text = nb;
            if (prev->u.text.src) {
                uint8_t *ns = realloc(prev->u.text.src, (size_t)ncap);
                if (ns) prev->u.text.src = ns;
            }
            prev->u.text.cap = ncap;
        }
        if (!prev->u.text.src && need_src) {
            prev->u.text.src = malloc((size_t)prev->u.text.cap);
            if (prev->u.text.src && prev->u.text.len > 0) {
                memset(prev->u.text.src, SPEC_SRC_NONE, (size_t)prev->u.text.len);
            }
        }
        memcpy(prev->u.text.text + prev->u.text.len, text, (size_t)len);
        if (prev->u.text.src) {
            if (src_arr) memcpy(prev->u.text.src + prev->u.text.len, src_arr, (size_t)len);
            else memset(prev->u.text.src + prev->u.text.len, (uint8_t)fill_src, (size_t)len);
        }
        prev->u.text.len += len;
        prev->u.text.text[prev->u.text.len] = 0;
        return;
    }
    chat_block *b = chat_log_alloc_block(log, BLK_TEXT);
    if (!b) return;
    int cap = len + 64;
    b->u.text.text = malloc((size_t)cap);
    if (b->u.text.text) {
        memcpy(b->u.text.text, text, (size_t)len);
        b->u.text.text[len] = 0;
        b->u.text.len = len;
        b->u.text.cap = cap;
        if (need_src) {
            b->u.text.src = malloc((size_t)cap);
            if (b->u.text.src) {
                if (src_arr) memcpy(b->u.text.src, src_arr, (size_t)len);
                else memset(b->u.text.src, (uint8_t)fill_src, (size_t)len);
            }
        }
    }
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
        if ((*src_p)[i] == SPEC_SRC_NONE) {
            (*src_p)[i] = (uint8_t)src;
        }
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

static void log_add_notice(chat_log *log, const char *text, int dim) {
    if (!log || !text) return;
    chat_block *b = chat_log_alloc_block(log, BLK_NOTICE);
    if (b) {
        b->u.notice.text = strdup(text);
        b->u.notice.dim = dim;
    }
}

static void log_add_stats(chat_log *log, int pp_toks, double pp_speed, int gen_toks, double tg_speed,
                          int spec_draft, int spec_accept, int mtp_draft, int mtp_accept,
                          int ctx_pos, int max_ctx) {
    chat_block *b = chat_log_alloc_block(log, BLK_STATS);
    if (!b) return;
    b->u.stats.pp_toks = pp_toks;
    b->u.stats.pp_speed = pp_speed;
    b->u.stats.gen_toks = gen_toks;
    b->u.stats.tg_speed = tg_speed;
    b->u.stats.spec_draft = spec_draft;
    b->u.stats.spec_accept = spec_accept;
    b->u.stats.mtp_draft = mtp_draft;
    b->u.stats.mtp_accept = mtp_accept;
    b->u.stats.ctx_pos = ctx_pos;
    b->u.stats.max_ctx = max_ctx;
}

static void log_add_diff(chat_log *log, tools_vfs_diff_item *items, int n_items) {
    if (!log || !items || n_items <= 0) {
        tools_vfs_diff_items_free(items, n_items);
        return;
    }
    chat_block *b = chat_log_alloc_block(log, BLK_DIFF);
    if (!b) {
        tools_vfs_diff_items_free(items, n_items);
        return;
    }
    b->u.diff.items = items;
    b->u.diff.n_items = n_items;
}

static void chat_render_diff_block(FILE *out, int is_light, int cols,
                                   const tools_vfs_diff_item *items, int n_items,
                                   term_line_tracker *lt) {
    if (!out || !items || n_items <= 0) return;
    const size_t cap = 65536;
    char *dbuf = malloc(cap);
    if (!dbuf) return;
    size_t pos = 0;
    dbuf[0] = '\0';
    for (int i = 0; i < n_items && pos + 64 < cap; i++) {
        if (i > 0 && pos + 1 < cap) {
            dbuf[pos++] = '\n';
            dbuf[pos] = '\0';
        }
        int n = tools_format_diff_pretty(items[i].path,
                                         items[i].old_text ? items[i].old_text : "",
                                         items[i].new_text ? items[i].new_text : "",
                                         items[i].is_new,
                                         1, 2, is_light, 1, 0,
                                         dbuf + pos, cap - pos);
        if (n > 0) pos += (size_t)n;
    }
    if (pos + 64 >= cap && cap > 32) {
        snprintf(dbuf + cap - 32, 32, "\n... [diff truncated]\n");
        pos = strlen(dbuf);
    }
    if (pos > 0 && dbuf[pos - 1] == '\n') dbuf[--pos] = '\0';
    fprintf(out, "%s\n", dbuf);
    if (lt) line_tracker_add_text(lt, dbuf, 0, cols);
    free(dbuf);
}

typedef enum {
    FOOTER_NONE = 0,
    FOOTER_PP,
    FOOTER_GEN
} live_footer_type;

typedef struct {
    live_footer_type type;
    int stopping;
    struct {
        struct {
            int cur;
            int total;
            double t0;
            double est_tps;
            int ctx_pos;
            int max_ctx;
            int drawn;
            int chunk_off;
            int chunk_n;
            int cur_layer;
            int n_layers;
            double chunk_t0;
        } pp;
        struct {
            int pp_toks;
            double pp_speed;
            int gen;
            double t_start;
            int spec_draft;
            int spec_accept;
            int mtp_draft;
            int mtp_accept;
            int ctx_pos;
            int max_ctx;
            int on_cur_line;
        } gen;
    } u;
} live_footer;

static void live_footer_render(const live_footer *lf, chat_streamer *st) {
    if (!lf || !st || !st->tty || lf->type == FOOTER_NONE) return;
    st->stopping = lf->stopping;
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

typedef struct {
    display_mode mode;
    int is_light;
    int theme_override; /* -1 = auto, 0 = dark, 1 = light */
    int sync_output;
    int cols;
    int tty;
    int raw;
    int display_spec;
    int think;
    int has_tools;
    int memtree_mode;
    int memtree_max_ctx;
    int has_mtp_avail;
    int has_dspark_avail;
    int has_vision;
    int conv_lines;
    int scrolled_viewport;
    int extra_up;
    int show_mode_msg;
    int show_theme_msg;
    term_line_tracker lines;
    lfm_think_cfg think_cfg;
    int ngram, mtp, dspark;
    int ngram_n, ngram_draft;
    int mtp_draft;
    float mtp_p_min;
    const lfm_chat_fmt *fmt;
    chat_streamer st;
} chat_renderer;

typedef struct {
    chat_log log;
    chat_renderer r;
    int ngram, mtp, dspark;
    int ngram_n, ngram_draft;
    int mtp_draft;
    float mtp_p_min;
    int32_t *tok_hist;
    int tok_hist_len;
    int tok_hist_cap;
    const lfm_model *m;
    const lfm_engine *e;
    double pp_speed_scale;
    char active_ink_effort_val[16];
} chat_state;

static double chat_estimate_pp_tps(const chat_state *cs, int total_toks, int ctx_pos) {
    if (!cs || !cs->m) return 0.0;
    double base = lfm_estimate_pp_tps(cs->m, cs->e, total_toks, ctx_pos);
    double sc = cs->pp_speed_scale > 0.0 ? cs->pp_speed_scale : 1.0;
    return base * sc;
}

static void chat_update_pp_calibration(chat_state *cs, int toks, int ctx_pos, double dt) {
    if (!cs || !cs->m || toks < 4 || dt <= 0.002) return;
    double measured = (double)toks / dt;
    double pred = lfm_estimate_pp_tps(cs->m, cs->e, toks, ctx_pos);
    if (pred <= 0.0) return;
    double ratio = measured / pred;
    if (ratio < 0.05) ratio = 0.05;
    if (ratio > 20.0) ratio = 20.0;
    double w = (toks >= 64) ? 0.65 : ((double)toks / 100.0);
    if (w < 0.2) w = 0.2;
    if (cs->pp_speed_scale <= 0.0) cs->pp_speed_scale = 1.0;
    cs->pp_speed_scale = (1.0 - w) * cs->pp_speed_scale + w * ratio;
}

typedef struct {
    chat_state *cs;
    const lfm_chat_fmt *fmt;
    int tty, raw, think, ctx;
    live_footer lf;
    int in_gen_phase;
    int in_tool_call;
    int turn_block0;
    int n_pending_tools;
    int pp_toks;
    int pp_chunk_off, pp_chunk_n;
    double t0, t1;
    double tool_pause_t0;
    double t_last_tool_render;
    int ui_ctx_pos;
    int worker_done;
    int tok_lens[16];
    int tok_lens_head;
    int tok_lens_count;
} chat_ui_turn_state;

static int ui_get_pos(const void *p) { return p ? *(const int *)p : 0; }

static void chat_push_tokens(chat_state *cs, const int32_t *toks, int n) {
    if (!cs || !toks || n <= 0) return;
    LFM_DA_RESERVE(cs->tok_hist, cs->tok_hist_cap, cs->tok_hist_len + n);
    if (cs->tok_hist && cs->tok_hist_len + n <= cs->tok_hist_cap) {
        memcpy(cs->tok_hist + cs->tok_hist_len, toks, sizeof(int32_t) * (size_t)n);
        cs->tok_hist_len += n;
    }
}

static void chat_push_token(chat_state *cs, int32_t tok) {
    chat_push_tokens(cs, &tok, 1);
}

static chat_state *g_chat_ctx = NULL;

static void fmt_commas_long(long v, char *buf, size_t cap) {
    char raw[32];
    snprintf(raw, sizeof raw, "%ld", v);
    int len = (int)strlen(raw);
    int neg = (raw[0] == '-');
    int digits = neg ? len - 1 : len;
    int out = 0;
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
    if (vis <= max_cols) {
        snprintf(out, cap, "%s", s);
        return;
    }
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
        out[n++] = (char)0xe2; out[n++] = (char)0x80; out[n++] = (char)0xa6; /* … */
    }
    out[n] = 0;
}

static void card_print_row(int inner_w, const char *k1, const char *v1, const char *k2, const char *v2) {
    int left_w = inner_w / 2;
    int right_w = inner_w - left_w;
    int kv1_w = left_w - 12;
    int kv2_w = right_w - 10;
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

static void cmd_print_row(const char *sig, const char *desc, const char *shortcut) {
    int sig_w = utf8_visible_cols(sig, (int)strlen(sig));
    int sig_pad = 17 - sig_w;
    if (sig_pad < 2) sig_pad = 2;
    if (shortcut && *shortcut) {
        int dw = utf8_visible_cols(desc, (int)strlen(desc));
        int dpad = 47 - dw;
        if (dpad < 2) dpad = 2;
        fprintf(stdout, "  %s%*s%s%*s\033[2m%s\033[0m\n", sig, sig_pad, "", desc, dpad, "", shortcut);
    } else {
        fprintf(stdout, "  %s%*s%s\n", sig, sig_pad, "", desc);
    }
}

static void chat_print_startup_card(const lfm_model *m, const chat_renderer *r,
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

    const char *aname = lfm_arch_profile_for(m)->name;
    double gib = (double)lfm_model_weight_bytes(m) / (1024.0 * 1024.0 * 1024.0);
    char meta[48];
    snprintf(meta, sizeof meta, "(%s, %.1f GiB)", aname, gib);

    int max_name = inner_w - 16 - (int)strlen(meta);
    if (max_name < 10) max_name = 10;
    char short_stem[96];
    utf8_trunc_cols(stem, max_name, short_stem, sizeof short_stem);

    char hdr_plain[192];
    snprintf(hdr_plain, sizeof hdr_plain, "─ lfmolith · %s %s ", short_stem, meta);
    int hdr_cols = utf8_visible_cols(hdr_plain, (int)strlen(hdr_plain));
    fputs("\033[2m╭─\033[0m \033[1mlfmolith\033[0m · ", stdout);
    fprintf(stdout, "\033[1m%s\033[0m \033[2m%s ", short_stem, meta);
    for (int i = hdr_cols; i < inner_w; i++) fputs("─", stdout);
    fputs("╮\033[0m\n", stdout);

    char ctx_num[32], eng_buf[64], ctx_buf[48], samp_buf[64], pen_buf[64], sess_buf[64], disp_buf[64], th_buf[32];
    fmt_commas_long(ctx, ctx_num, sizeof ctx_num);
    snprintf(ctx_buf, sizeof ctx_buf, "%s tok", ctx_num);
    snprintf(samp_buf, sizeof samp_buf, "temp %g · top-p %g", temp, topp);
    snprintf(pen_buf, sizeof pen_buf, "top-k %d · rep %g", topk, repeat_penalty);
    lfm_think_format_short(&r->think_cfg, r->fmt ? r->fmt->style : LFM_CHAT_CHATML, th_buf, sizeof th_buf);
    char tools_buf[96] = "";
    if (r->has_tools) {
        int tp = 0;
        tp += snprintf(tools_buf + tp, sizeof tools_buf - (size_t)tp, " · tools: ");
        int first = 1;
        if (r->has_tools & LFM_TOOLS_READ)    { tp += snprintf(tools_buf + tp, sizeof tools_buf - (size_t)tp, "%sread", first ? "" : ","); first = 0; }
        if (r->has_tools & LFM_TOOLS_WRITE)   { tp += snprintf(tools_buf + tp, sizeof tools_buf - (size_t)tp, "%swrite", first ? "" : ","); first = 0; }
        if (r->has_tools & LFM_TOOLS_MEMTREE) {
            char max_buf[24] = "";
            if (r->memtree_max_ctx > 0) {
                if (r->memtree_max_ctx >= 1024 && (r->memtree_max_ctx % 1024) == 0) {
                    snprintf(max_buf, sizeof max_buf, "<=%dk", r->memtree_max_ctx / 1024);
                } else {
                    snprintf(max_buf, sizeof max_buf, "<=%d", r->memtree_max_ctx);
                }
            }
            if (r->memtree_mode != LFM_MEMTREE_MODE_NORMAL && max_buf[0]) {
                tp += snprintf(tools_buf + tp, sizeof tools_buf - (size_t)tp, "%smemtree(%s, %s)",
                               first ? "" : ",", memtree_mode_name((lfm_memtree_mode)r->memtree_mode), max_buf);
            } else if (r->memtree_mode != LFM_MEMTREE_MODE_NORMAL) {
                tp += snprintf(tools_buf + tp, sizeof tools_buf - (size_t)tp, "%smemtree(%s)",
                               first ? "" : ",", memtree_mode_name((lfm_memtree_mode)r->memtree_mode));
            } else if (max_buf[0]) {
                tp += snprintf(tools_buf + tp, sizeof tools_buf - (size_t)tp, "%smemtree(%s)",
                               first ? "" : ",", max_buf);
            } else {
                tp += snprintf(tools_buf + tp, sizeof tools_buf - (size_t)tp, "%smemtree", first ? "" : ",");
            }
            first = 0;
        }
    }
    snprintf(sess_buf, sizeof sess_buf, "think %s%s", th_buf, tools_buf);
    snprintf(disp_buf, sizeof disp_buf, "%s%s", display_mode_name(r->mode),
             r->has_vision ? " · vis" : "");

    char mtp_buf[64], ngram_buf[64];
    if (r->dspark) {
        snprintf(mtp_buf, sizeof mtp_buf, "on (k=%d)", r->mtp_draft);
    } else if (r->mtp) {
        snprintf(mtp_buf, sizeof mtp_buf, "on (k=%d, p_min=%g)", r->mtp_draft, r->mtp_p_min);
    } else {
        snprintf(mtp_buf, sizeof mtp_buf, "off");
    }
    if (r->ngram) {
        snprintf(ngram_buf, sizeof ngram_buf, "on (n=%d, d=%d)", r->ngram_n, r->ngram_draft);
    } else {
        snprintf(ngram_buf, sizeof ngram_buf, "off");
    }

    const char *kern = g_chat_ctx && g_chat_ctx->e ? lfm_engine_kernel(g_chat_ctx->e) : "cpu";
    int nthr = g_chat_ctx && g_chat_ctx->e ? lfm_engine_threads(g_chat_ctx->e) : 1;
    snprintf(eng_buf, sizeof eng_buf, "%s · %d thr", kern, nthr);

    card_print_row(inner_w, "Engine", eng_buf, "Context", ctx_buf);
    card_print_row(inner_w, "Sampling", samp_buf, "Penalty", pen_buf);
    card_print_row(inner_w, "Session", sess_buf, "Display", disp_buf);
    const char *spec_lbl = (r->dspark || (r->has_dspark_avail && !r->has_mtp_avail)) ? "DSpark" : "MTP";
    card_print_row(inner_w, spec_lbl, mtp_buf, "N-gram", ngram_buf);

    fputs("\033[2m╰", stdout);
    for (int i = 0; i < inner_w; i++) fputs("─", stdout);
    fputs("╯\033[0m\n", stdout);

    if (r->fmt && r->fmt->style == LFM_CHAT_INKLING2) {
        cmd_print_row("/think [level]", "Show/set effort (off|minimal|low|medium|high|xhigh|max)", NULL);
    } else {
        cmd_print_row("/think [val]", "Show/set max think tokens (off|on|N)", NULL);
    }
    cmd_print_row("/display [mode]", "Cycle or set view (compact|standard|full)", "[Ctrl-O]");
    if (r->has_dspark_avail) {
        cmd_print_row("/dspark [on|off]", "Toggle DSpark speculative decoding", NULL);
    }
    if (r->has_mtp_avail) {
        cmd_print_row("/mtp [on|off]", "Toggle Multi-Token Prediction speculation", NULL);
    }
    if (r->has_dspark_avail || r->has_mtp_avail) {
        cmd_print_row("/spec [on|off]", "Toggle all speculative decoding", NULL);
    }
    cmd_print_row("/ngram [on|off]", "Toggle prompt-lookup n-gram speculation", NULL);
    if (r->has_vision) {
        cmd_print_row("/image <arg>", "Stage image (path|clipboard|list|clear)", "[Ctrl-V]");
    }
    cmd_print_row("/raw", "Toggle raw token output", NULL);
    cmd_print_row("/undo", "Rewind last turn (exact KV + conv restore)", NULL);
    cmd_print_row("/reset", "Clear chat back to system prompt", NULL);
    if (r->has_tools & LFM_TOOLS_WRITE) {
        cmd_print_row("/approve · /ok", "Apply pending VFS writes to disk (/diff, /discard)", NULL);
    }
    if (r->has_tools & LFM_TOOLS_MEMTREE) {
        cmd_print_row("/tree", "Show conversation memory tree", NULL);
    }
    cmd_print_row("/help · /quit", "All commands · exit REPL", "[Ctrl-C]");
}

static void chat_streamer_write_src_runs(chat_streamer *st, const char *text, const uint8_t *src, int len) {
    if (!text || len <= 0) return;
    if (!src || !st->display_spec) {
        streamer_write(st, text, len);
        return;
    }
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
    st_r.lt = &r->lines;
    if (text) {
        chat_streamer_write_src_runs(&st_r, text, src, len);
    }
    streamer_finish(&st_r);
}

static void chat_emit_notice(chat_state *cs, const char *msg, int dim, int record_in_log) {
    if (!cs || !msg) return;
    if (record_in_log) log_add_notice(&cs->log, msg, dim);
    if (cs->r.tty) {
        if (dim) fprintf(stderr, "\033[2m%s\033[0m\n", msg);
        else fprintf(stderr, "%s\n", msg);
        line_tracker_add_text(&cs->r.lines, msg, 0, cs->r.cols);
        cs->r.conv_lines = line_tracker_phys_rows(&cs->r.lines, cs->r.cols);
    }
}

static chat_block *chat_log_active_tool(chat_log *log) {
    if (!log || log->n_blocks <= 0) return NULL;
    chat_block *tail = &log->blocks[log->n_blocks - 1];
    return (tail->type == BLK_TOOL && tail->u.tool.in_flight) ? tail : NULL;
}

static void chat_renderer_redraw(chat_state *cs, chat_ui_turn_state *ui) {
    if (!cs || !cs->r.tty) return;
    chat_renderer *r = &cs->r;
    if (r->raw || r->st.raw) return;

    int prev_cols = r->cols > 0 ? r->cols : 80;
    int cols = streamer_get_terminal_cols();
    if (cols < 10) cols = 80;
    r->cols = cols;
    int term_rows = streamer_get_terminal_rows();

    int active_rows = 0;
    int cur_line_extra = 0;
    if (ui && ui->in_gen_phase) {
        if (r->st.in_think && !r->st.raw) {
            active_rows = r->st.think_rendered_lines;
        } else if (ui->in_tool_call && !r->st.raw) {
            chat_block *ab = chat_log_active_tool(&cs->log);
            if (ab) active_rows = ab->u.tool.tr.rendered_lines;
        } else if (r->st.col > 0 && cols > 0) {
            cur_line_extra = (r->st.col - 1) / cols;
        }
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
    if (ui && ui->in_gen_phase && !r->st.in_think && !ui->in_tool_call &&
        cs->log.n_blocks > ui->turn_block0 &&
        cs->log.blocks[cs->log.n_blocks - 1].type == BLK_TEXT) {
        tail_text_idx = cs->log.n_blocks - 1;
    }

    term_sync_begin(stdout, r->sync_output);
    streamer_clear_for_redraw(stdout, phys_lines, r->scrolled_viewport);
    line_tracker_reset(&r->lines);

    /* 1. Render all blocks in the flat conversation log */
    chat_block *active_tool = (ui && ui->in_gen_phase && ui->in_tool_call && !r->st.raw)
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
        case BLK_THINK: {
            int tlen = b->u.think.text ? b->u.think.len : 0;
            streamer_render_think_block_ex_src(stdout, cols, r->is_light, r->mode,
                                               b->u.think.text,
                                               r->display_spec ? b->u.think.src : NULL,
                                               tlen, b->u.think.duration, &r->lines);
            break;
        }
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
                r->st.disp_mode = r->mode;
                r->st.cols = cols;
                r->st.is_light = r->is_light;
                b->u.tool.tr.st = &r->st;
                b->u.tool.tr.rendered_lines = 0;
                int tlines = tool_renderer_render(&b->u.tool.tr);
                if (b != active_tool) {
                    b->u.tool.tr.rendered_lines = 0;
                    for (int k = 0; k < tlines; k++) {
                        line_tracker_push(&r->lines, cols > 4 ? cols / 2 : 40);
                    }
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
                i > 0 && (cs->log.blocks[i - 1].type == BLK_THINK ||
                          cs->log.blocks[i - 1].type == BLK_TOOL)) {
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
            break;
        case BLK_STATS: {
            char sbuf[256];
            streamer_format_footer(sbuf, sizeof sbuf, b->u.stats.pp_toks, b->u.stats.pp_speed,
                                   b->u.stats.gen_toks, b->u.stats.tg_speed,
                                   b->u.stats.spec_accept, b->u.stats.spec_draft,
                                   b->u.stats.mtp_accept, b->u.stats.mtp_draft,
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

    /* 2. Transient Ctrl-O / /display / /theme banner when idle */
    if (!ui && r->show_mode_msg) {
        char mbuf[96];
        snprintf(mbuf, sizeof mbuf, "⚙ display mode changed to %s", display_mode_name(r->mode));
        fprintf(stdout, "\033[2m%s\033[0m\n", mbuf);
        line_tracker_push(&r->lines, utf8_visible_cols(mbuf, (int)strlen(mbuf)));
        r->show_mode_msg = 0;
    }
    if (!ui && r->show_theme_msg) {
        char tmbuf[96];
        snprintf(tmbuf, sizeof tmbuf, "⚙ theme: %s%s",
                 r->is_light ? "light" : "dark",
                 r->theme_override < 0 ? " (auto)" : "");
        fprintf(stdout, "\033[2m%s\033[0m\n", tmbuf);
        line_tracker_push(&r->lines, utf8_visible_cols(tmbuf, (int)strlen(tmbuf)));
        r->show_theme_msg = 0;
    }

    /* 3. Active live tail + live footer during a turn */
    if (ui && ui->in_gen_phase) {
        if (r->st.in_think && !r->st.raw) {
            r->st.disp_mode = r->mode;
            r->st.cols = cols;
            r->st.is_light = r->is_light;
            r->st.lt = &r->lines;
            r->st.conv_lines = line_tracker_phys_rows(&r->lines, cols);
            r->st.think_rendered_lines = 0;
            if (ui->lf.type == FOOTER_GEN) {
                r->st.pp_toks = ui->lf.u.gen.pp_toks;
                r->st.pp_speed = ui->lf.u.gen.pp_speed;
                r->st.gen = ui->lf.u.gen.gen;
                r->st.spec_draft = ui->lf.u.gen.spec_draft;
                r->st.spec_accept = ui->lf.u.gen.spec_accept;
                r->st.mtp_draft = ui->lf.u.gen.mtp_draft;
                r->st.mtp_accept = ui->lf.u.gen.mtp_accept;
            }
            streamer_render_think(&r->st);
        } else if (active_tool) {
            r->st.disp_mode = r->mode;
            r->st.cols = cols;
            r->st.is_light = r->is_light;
            r->st.lt = &r->lines;
            r->st.conv_lines = line_tracker_phys_rows(&r->lines, cols);
            live_footer_render(&ui->lf, &r->st);
        } else {
            if (r->st.think_buf) {
                free(r->st.think_buf);
                r->st.think_buf = NULL;
            }
            if (r->st.think_src) {
                free(r->st.think_src);
                r->st.think_src = NULL;
            }
            double pp_speed = (ui->t1 > ui->t0) ? (ui->pp_toks / (ui->t1 - ui->t0)) : 0.0;
            chat_streamer new_st;
            streamer_init_ex(&new_st, stdout, 1, 0, r->raw,
                             r->st.think_open ? r->st.think_open : (r->fmt ? r->fmt->think_open : NULL),
                             r->st.think_close ? r->st.think_close : (r->fmt ? r->fmt->think_close : NULL),
                             ui->pp_toks, pp_speed, ui->ctx,
                             ui_get_pos, &ui->ui_ctx_pos, ui->t1);
            new_st.disp_mode = r->mode;
            new_st.cols = cols;
            new_st.is_light = r->is_light;
            new_st.display_spec = r->display_spec;
            new_st.lt = &r->lines;
            new_st.conv_lines = line_tracker_phys_rows(&r->lines, cols);
            new_st.total_lines = 0;
            new_st.gen = (ui->lf.type == FOOTER_GEN) ? ui->lf.u.gen.gen : 0;
            new_st.spec_draft = r->st.spec_draft;
            new_st.spec_accept = r->st.spec_accept;
            new_st.mtp_draft = r->st.mtp_draft;
            new_st.mtp_accept = r->st.mtp_accept;
            new_st.on_think_finish_cb = r->st.on_think_finish_cb;
            new_st.on_think_finish_src_cb = r->st.on_think_finish_src_cb;
            new_st.think_finish_user = r->st.think_finish_user;
            fputs("\r\n\033[A\r", stdout);
            if (tail_text_idx >= 0 && cs->log.blocks[tail_text_idx].u.text.text) {
                chat_streamer_write_src_runs(&new_st, cs->log.blocks[tail_text_idx].u.text.text,
                                             cs->log.blocks[tail_text_idx].u.text.src,
                                             cs->log.blocks[tail_text_idx].u.text.len);
            }
            new_st.on_text_cb = r->st.on_text_cb;
            new_st.on_text_src_cb = r->st.on_text_src_cb;
            new_st.text_user = r->st.text_user;
            r->st = new_st;
            live_footer_render(&ui->lf, &r->st);
        }
    } else if (ui && ui->lf.type == FOOTER_PP && ui->lf.u.pp.drawn) {
        live_footer_render(&ui->lf, &r->st);
    }

    term_sync_end(stdout, r->sync_output);

    r->conv_lines = line_tracker_phys_rows(&r->lines, cols);
    int new_active = 0;
    if (ui && ui->in_gen_phase) {
        if (r->st.in_think && !r->st.raw) new_active = r->st.think_rendered_lines;
        else if (active_tool) new_active = active_tool->u.tool.tr.rendered_lines;
    }
    r->scrolled_viewport = (term_rows > 1 && (r->conv_lines + new_active) >= term_rows - 1) ? 1 : 0;
}

static int chat_check_auto_theme(chat_state *cs) {
    if (!cs || !cs->r.tty || cs->r.theme_override >= 0) return 0;
    int nl = streamer_refresh_light_theme();
    if (nl != cs->r.is_light) {
        cs->r.is_light = nl;
        cs->r.st.is_light = nl;
        return 1;
    }
    return 0;
}

static int on_ctrl_o(int count, int key) {
    (void)count; (void)key;
    if (g_chat_ctx) {
        int cols = streamer_get_terminal_cols();
        if (cols < 10) cols = 80;
        chat_check_auto_theme(g_chat_ctx);
        g_chat_ctx->r.mode = (g_chat_ctx->r.mode + 1) % DISPLAY_MODE_COUNT;
        g_chat_ctx->r.extra_up = (rl_line_buffer && cols > 0) ? (2 + rl_point) / cols : 0;
        g_chat_ctx->r.show_mode_msg = 1;
        chat_renderer_redraw(g_chat_ctx, NULL);
        rl_on_new_line();
        rl_redisplay();
    }
    return 0;
}

static int on_ctrl_v(int count, int key) {
    (void)count; (void)key;
    rl_replace_line("/image clipboard", 0);
    rl_point = rl_end;
    rl_redisplay();
    return rl_newline(1, '\n');
}

static void on_log_think_finish_src(void *user, const char *think_text, const uint8_t *think_src, int len, double duration) {
    chat_log *log = (chat_log *)user;
    if (log) log_add_think_src(log, think_text, think_src, len, duration);
}

static void on_log_text_src_append(void *user, const char *text, const uint8_t *src, int len) {
    chat_log *log = (chat_log *)user;
    if (log) log_add_text_src_arr(log, text, src, SPEC_SRC_NONE, len);
}

static int check_sigint(void) {
    if (g_stop) {
        rl_done = 1;
        return 0;
    }
    if (g_chat_ctx && g_chat_ctx->r.tty) {
        int cur_cols = streamer_get_terminal_cols();
        if (cur_cols >= 10 && cur_cols != g_chat_ctx->r.cols) {
            chat_check_auto_theme(g_chat_ctx);
            g_chat_ctx->r.extra_up = (rl_line_buffer && cur_cols > 0) ? (2 + rl_point) / cur_cols : 0;
            g_chat_ctx->r.show_mode_msg = 0;
            chat_renderer_redraw(g_chat_ctx, NULL);
            rl_on_new_line();
            rl_redisplay();
        }
    }
    return 0;
}

static struct termios g_orig_termios;
static int g_term_raw_active = 0;

static void chat_term_restore(void) {
    int *d = streamer_global_sync_depth();
    if (*d > 0) {
        *d = 0;
        if (g_chat_ctx && g_chat_ctx->r.sync_output) {
            fputs(SYNC_END_SEQ, stdout);
            fflush(stdout);
        }
    }
    if (g_term_raw_active) {
        tcsetattr(STDIN_FILENO, TCSANOW, &g_orig_termios);
        g_term_raw_active = 0;
    }
}

static void chat_term_enter_raw(void) {
    if (!isatty(STDIN_FILENO)) return;
    if (g_term_raw_active) return;
    if (tcgetattr(STDIN_FILENO, &g_orig_termios) == 0) {
        struct termios raw_t = g_orig_termios;
        raw_t.c_lflag &= ~(ICANON | ECHO | IEXTEN);
#if defined(VDISCARD) && defined(_POSIX_VDISABLE)
        raw_t.c_cc[VDISCARD] = _POSIX_VDISABLE;
#endif
        raw_t.c_cc[VMIN] = 0;
        raw_t.c_cc[VTIME] = 0;
        if (tcsetattr(STDIN_FILENO, TCSANOW, &raw_t) == 0) {
            g_term_raw_active = 1;
        }
    }
}

static int feed_text(lfm_session *s, const lfm_tok *tk, const char *str, float *lg, lfm_sampler *sp, chat_state *cs) {
    int cap = (int)strlen(str) + 16;
    int32_t *ids = malloc(sizeof(int32_t) * (size_t)cap);
    if (!ids) return -1;
    int n = lfm_tok_encode(tk, str, -1, 1, ids, cap);
    if (sp && n > 0) lfm_sampler_accept_many(sp, ids, n);
    if (cs && n > 0) chat_push_tokens(cs, ids, n);
    int rc = (n > 0) ? lfm_forward(s, ids, n, lg) : (n == 0 ? 0 : -1);
    free(ids);
    return rc;
}

static int append_encoded_text(const lfm_tok *tk, const char *str, int32_t **ids, int *len, int *cap) {
    if (!str || !*str) return 0;
    int need = (int)strlen(str) + 16;
    if (*len + need > *cap) {
        int ncap = *cap ? *cap * 2 : 512;
        while (ncap < *len + need) ncap *= 2;
        int32_t *nb = realloc(*ids, sizeof(int32_t) * (size_t)ncap);
        if (!nb) return -1;
        *ids = nb;
        *cap = ncap;
    }
    int n = lfm_tok_encode(tk, str, -1, 1, *ids + *len, *cap - *len);
    if (n < 0) return -1;
    *len += n;
    return n;
}

static void build_chatml_sys_ids(const lfm_tok *tk, const lfm_chat_fmt *fmt, const char *effort_val,
                                 int32_t bos, int has_tools, int tools_flags, int memtree_mode,
                                 const char *sys_prompt, int32_t **out_ids, int *out_n) {
    int32_t *sys_ids = NULL;
    int n_sys = 0, cap_sys = 0;
    if (bos >= 0) {
        cap_sys = 512;
        sys_ids = malloc(sizeof(int32_t) * (size_t)cap_sys);
        if (sys_ids) sys_ids[n_sys++] = bos;
    }
    if (fmt->think_sys_marker || has_tools || (sys_prompt && *sys_prompt)) {
        char sys_open[32];
        snprintf(sys_open, sizeof sys_open, fmt->turn_open_fmt, "system");
        append_encoded_text(tk, sys_open, &sys_ids, &n_sys, &cap_sys);
        if (fmt->style == LFM_CHAT_QWEN4) {
            append_encoded_text(tk, lfm_qwen4_effort_marker(effort_val), &sys_ids, &n_sys, &cap_sys);
            if (has_tools || (sys_prompt && *sys_prompt)) {
                append_encoded_text(tk, "\n\n", &sys_ids, &n_sys, &cap_sys);
            }
        } else if (fmt->think_sys_marker) {
            append_encoded_text(tk, fmt->think_sys_marker, &sys_ids, &n_sys, &cap_sys);
        }
        if (sys_prompt && *sys_prompt && fmt->style == LFM_CHAT_GEMMA4) {
            append_encoded_text(tk, sys_prompt, &sys_ids, &n_sys, &cap_sys);
        }
        if (has_tools) {
            append_encoded_text(tk, tools_schema_for_style(fmt->style, tools_flags), &sys_ids, &n_sys, &cap_sys);
            const char *path_guide = tools_file_path_guide(tools_flags);
            if (path_guide) {
                append_encoded_text(tk, "\n\n", &sys_ids, &n_sys, &cap_sys);
                append_encoded_text(tk, path_guide, &sys_ids, &n_sys, &cap_sys);
            }
            if (tools_flags & LFM_TOOLS_MEMTREE) {
                append_encoded_text(tk, "\n", &sys_ids, &n_sys, &cap_sys);
                append_encoded_text(tk, tools_memtree_sys_guide_for(memtree_mode), &sys_ids, &n_sys, &cap_sys);
            }
            if (fmt->style == LFM_CHAT_QWEN4) {
                if (sys_prompt && *sys_prompt) append_encoded_text(tk, "\n\n", &sys_ids, &n_sys, &cap_sys);
            } else if (fmt->style != LFM_CHAT_GEMMA4) {
                append_encoded_text(tk, "\n", &sys_ids, &n_sys, &cap_sys);
            }
        }
        if (sys_prompt && *sys_prompt && fmt->style != LFM_CHAT_GEMMA4) {
            append_encoded_text(tk, sys_prompt, &sys_ids, &n_sys, &cap_sys);
        }
        append_encoded_text(tk, fmt->turn_close, &sys_ids, &n_sys, &cap_sys);
    }
    *out_ids = sys_ids;
    *out_n = n_sys;
}

static void forward_ids_chunked(lfm_session *s, const int32_t *ids, int n) {
    if (!ids || n <= 0) return;
    int sb = lfm_session_batch(s);
    if (sb < 1) sb = 1;
    for (int off = 0; off < n; off += sb) {
        int cn = (n - off < sb) ? (n - off) : sb;
        lfm_forward(s, ids + off, cn, NULL);
    }
}

static void qwen4_rebuild_effort_kv(lfm_session *s, const lfm_tok *tk, const lfm_chat_fmt *fmt,
                                    chat_state *cs, lfm_sampler *sp, lfm_ckpt **base_ckpt,
                                    lfm_sampler *base_sp, int *base_hist_len,
                                    lfm_memtree *mt,
                                    const char *new_effort_val, int32_t bos,
                                    int has_tools, int tools_flags, int memtree_mode,
                                    const char *sys_prompt) {
    int tail_len = cs->tok_hist_len - *base_hist_len;
    int32_t *tail_toks = NULL;
    if (tail_len > 0 && cs->tok_hist) {
        tail_toks = malloc(sizeof(int32_t) * (size_t)tail_len);
        if (tail_toks) memcpy(tail_toks, cs->tok_hist + *base_hist_len, sizeof(int32_t) * (size_t)tail_len);
        else tail_len = 0;
    } else {
        tail_len = 0;
    }

    lfm_session_reset(s);
    lfm_sampler_reset(sp);
    cs->tok_hist_len = 0;

    int32_t *sys_ids = NULL;
    int n_sys = 0;
    build_chatml_sys_ids(tk, fmt, new_effort_val, bos, has_tools, tools_flags, memtree_mode, sys_prompt, &sys_ids, &n_sys);
    if (n_sys > 0 && sys_ids) {
        lfm_sampler_accept_many(sp, sys_ids, n_sys);
        chat_push_tokens(cs, sys_ids, n_sys);
        forward_ids_chunked(s, sys_ids, n_sys);
    }
    free(sys_ids);

    lfm_ckpt_free(*base_ckpt);
    *base_ckpt = lfm_ckpt_save(s);
    *base_sp = *sp;
    *base_hist_len = cs->tok_hist_len;

    if (tail_len > 0 && tail_toks) {
        lfm_sampler_accept_many(sp, tail_toks, tail_len);
        chat_push_tokens(cs, tail_toks, tail_len);
        forward_ids_chunked(s, tail_toks, tail_len);
    }
    free(tail_toks);
    if (mt) {
        memtree_invalidate_all_ckpts(mt);
        int cur = memtree_cur_node(mt);
        memtree_attach_ckpt(mt, cur, lfm_ckpt_save(s), sp, cs->tok_hist_len, lfm_session_pos(s), cur == 0 ? 1 : 0);
    }
}

typedef enum {
    CEV_PP_PROGRESS = 0,
    CEV_GEN_BEGIN,
    CEV_THINK_FORCE_CLOSE,
    CEV_TOKEN_TEXT,
    CEV_NGRAM_MATCH,
    CEV_STATS_TICK,
    CEV_TOOL_START,
    CEV_TOOL_STREAM,
    CEV_TOOL_DONE,
    CEV_TOOL_PREFILL_BEGIN,
    CEV_TOOL_PREFILL_END,
    CEV_MEMTREE_REWIND,
    CEV_MEMTREE_MARKER,
    CEV_TURN_DONE
} chat_ev_type;

typedef struct {
    tool_call tc;
    char *resp;
} chat_ev_tool_res;

typedef struct chat_ev_node {
    chat_ev_type type;
    int a, b, c;
    int spec_draft, spec_accept, mtp_draft, mtp_accept;
    int ctx_pos;
    int chunk_off, chunk_n, cur_layer, n_layers;
    double d0, d1, chunk_t0;
    char *text;
    int text_len;
    char *text2;
    int text2_len;
    tool_call tc;
    chat_ev_tool_res *tools;
    int n_tools;
    spec_src_t spec_src;
    struct chat_ev_node *next;
} chat_ev_node;

typedef struct {
    pthread_mutex_t mu;
    chat_ev_node *head, *tail;
    int wake_fd;
} chat_ev_q;

static char *dup_slice(const char *s, int len) {
    if (!s || len <= 0) return NULL;
    char *p = malloc((size_t)len + 1);
    if (p) {
        memcpy(p, s, (size_t)len);
        p[len] = 0;
    }
    return p;
}

static void chat_ev_node_free(chat_ev_node *n) {
    if (!n) return;
    free(n->text);
    free(n->text2);
    tool_call_free(&n->tc);
    if (n->tools) {
        for (int i = 0; i < n->n_tools; i++) {
            tool_call_free(&n->tools[i].tc);
            free(n->tools[i].resp);
        }
        free(n->tools);
    }
    free(n);
}

static void chat_ev_q_init(chat_ev_q *q, int wake_fd) {
    memset(q, 0, sizeof *q);
    pthread_mutex_init(&q->mu, NULL);
    q->wake_fd = wake_fd;
}

static void chat_ev_q_destroy(chat_ev_q *q) {
    pthread_mutex_lock(&q->mu);
    chat_ev_node *cur = q->head;
    q->head = q->tail = NULL;
    pthread_mutex_unlock(&q->mu);
    while (cur) {
        chat_ev_node *nxt = cur->next;
        chat_ev_node_free(cur);
        cur = nxt;
    }
    pthread_mutex_destroy(&q->mu);
}

static void chat_ev_q_push(chat_ev_q *q, chat_ev_node *n) {
    if (!q || !n) { chat_ev_node_free(n); return; }
    n->next = NULL;
    pthread_mutex_lock(&q->mu);
    if (q->tail) q->tail->next = n;
    else q->head = n;
    q->tail = n;
    pthread_mutex_unlock(&q->mu);
    if (q->wake_fd >= 0) {
        ssize_t r = write(q->wake_fd, "E", 1);
        (void)r;
    }
}

static chat_ev_node *chat_ev_q_pop_all(chat_ev_q *q) {
    if (!q) return NULL;
    pthread_mutex_lock(&q->mu);
    chat_ev_node *head = q->head;
    q->head = q->tail = NULL;
    pthread_mutex_unlock(&q->mu);
    return head;
}

static chat_ev_node *ev_alloc(chat_ev_type type) {
    chat_ev_node *n = calloc(1, sizeof *n);
    if (n) n->type = type;
    return n;
}

static void push_ev_pp_prog_ex(chat_ev_q *q, int cur, int total, int ctx_pos, double t0, double exact_cur,
                               int chunk_off, int chunk_n, int cur_layer, int n_layers, double chunk_t0) {
    if (!q) return;
    chat_ev_node *n = ev_alloc(CEV_PP_PROGRESS);
    if (!n) return;
    n->a = cur; n->b = total; n->ctx_pos = ctx_pos; n->d0 = t0; n->d1 = exact_cur;
    n->chunk_off = chunk_off; n->chunk_n = chunk_n;
    n->cur_layer = cur_layer; n->n_layers = n_layers;
    n->chunk_t0 = chunk_t0;
    chat_ev_q_push(q, n);
}

static void push_ev_pp_prog(chat_ev_q *q, int cur, int total, int ctx_pos, double t0) {
    push_ev_pp_prog_ex(q, cur, total, ctx_pos, t0, (double)cur, cur, 0, 0, 0, t0);
}

static void push_ev_pp_prog_chunk(chat_ev_q *q, int cur, int total, int ctx_pos, double t0,
                                  int chunk_off, int chunk_n, double chunk_t0) {
    push_ev_pp_prog_ex(q, cur, total, ctx_pos, t0, (double)cur, chunk_off, chunk_n, 0, 0, chunk_t0);
}

static void push_ev_gen_begin(chat_ev_q *q, int pp_toks, int ctx_pos, double t0, double t1) {
    chat_ev_node *n = ev_alloc(CEV_GEN_BEGIN);
    if (!n) return;
    n->a = pp_toks; n->ctx_pos = ctx_pos; n->d0 = t0; n->d1 = t1;
    chat_ev_q_push(q, n);
}

static void push_ev_simple(chat_ev_q *q, chat_ev_type type) {
    chat_ev_node *n = ev_alloc(type);
    if (n) chat_ev_q_push(q, n);
}

static void push_ev_tok_text(chat_ev_q *q, const char *txt, int len, int gen,
                               int in_tc, int n_pend,
                               int sd, int sa, int md, int ma, int ctx_pos,
                               spec_src_t spec_src) {
    chat_ev_node *n = ev_alloc(CEV_TOKEN_TEXT);
    if (!n) return;
    n->text = dup_slice(txt, len);
    n->text_len = n->text ? len : 0;
    n->a = gen; n->b = in_tc; n->c = n_pend;
    n->spec_draft = sd; n->spec_accept = sa;
    n->mtp_draft = md; n->mtp_accept = ma;
    n->ctx_pos = ctx_pos;
    n->spec_src = spec_src;
    chat_ev_q_push(q, n);
}

static void push_ev_stats(chat_ev_q *q, int gen, int sd, int sa, int md, int ma, int ctx_pos) {
    chat_ev_node *n = ev_alloc(CEV_STATS_TICK);
    if (!n) return;
    n->a = gen;
    n->spec_draft = sd; n->spec_accept = sa;
    n->mtp_draft = md; n->mtp_accept = ma;
    n->ctx_pos = ctx_pos;
    chat_ev_q_push(q, n);
}

static void push_ev_tool_start(chat_ev_q *q, const char *pre, int pre_len,
                                 const char *tc_buf, int tc_len,
                                 const char *delta, int delta_len, int gen) {
    chat_ev_node *n = ev_alloc(CEV_TOOL_START);
    if (!n) return;
    n->a = gen;
    n->text = dup_slice(tc_buf, tc_len);
    n->text_len = n->text ? tc_len : 0;
    /* Pack optional pre_text when present in pre_len; otherwise delta is sent in text2 */
    if (pre && pre_len > 0) {
        n->text2 = dup_slice(pre, pre_len);
        n->text2_len = n->text2 ? pre_len : 0;
        n->b = 1;
    } else if (delta && delta_len > 0) {
        n->text2 = dup_slice(delta, delta_len);
        n->text2_len = n->text2 ? delta_len : 0;
        n->b = 0;
    }
    chat_ev_q_push(q, n);
}

static void push_ev_tool_stream(chat_ev_q *q, const char *tc_buf, int tc_len,
                                  const char *delta, int delta_len, int gen,
                                  spec_src_t spec_src) {
    chat_ev_node *n = ev_alloc(CEV_TOOL_STREAM);
    if (!n) return;
    n->a = gen;
    n->text = dup_slice(tc_buf, tc_len);
    n->text_len = n->text ? tc_len : 0;
    n->text2 = dup_slice(delta, delta_len);
    n->text2_len = n->text2 ? delta_len : 0;
    n->spec_src = spec_src;
    chat_ev_q_push(q, n);
}

static void push_ev_ngram_match(chat_ev_q *q, int n_toks) {
    chat_ev_node *n = ev_alloc(CEV_NGRAM_MATCH);
    if (!n) return;
    n->a = n_toks;
    chat_ev_q_push(q, n);
}

static void push_ev_tool_done(chat_ev_q *q, int parsed, const tool_call *tc) {
    chat_ev_node *n = ev_alloc(CEV_TOOL_DONE);
    if (!n) return;
    n->a = parsed;
    if (tc) tool_call_copy(&n->tc, tc);
    chat_ev_q_push(q, n);
}

static void push_ev_tool_prefill_begin(chat_ev_q *q, int n_tools,
                                         const tool_call *tcs, char **resps, int has_mt) {
    chat_ev_node *n = ev_alloc(CEV_TOOL_PREFILL_BEGIN);
    if (!n) return;
    n->a = has_mt ? 1 : 0;
    n->n_tools = n_tools;
    if (n_tools > 0) {
        n->tools = calloc((size_t)n_tools, sizeof(chat_ev_tool_res));
        if (n->tools) {
            for (int i = 0; i < n_tools; i++) {
                tool_call_copy(&n->tools[i].tc, &tcs[i]);
                n->tools[i].resp = resps[i] ? strdup(resps[i]) : NULL;
            }
        }
    }
    chat_ev_q_push(q, n);
}

static void push_ev_tool_prefill_end(chat_ev_q *q, int think, int pp_toks, double pp_speed, int ctx_pos) {
    chat_ev_node *n = ev_alloc(CEV_TOOL_PREFILL_END);
    if (!n) return;
    n->a = think; n->b = pp_toks; n->d0 = pp_speed; n->ctx_pos = ctx_pos;
    chat_ev_q_push(q, n);
}

static void push_ev_memtree_rewind(chat_ev_q *q, const char *from_path, const char *to_path,
                                   const char *to_ckpt_name, const char *new_path,
                                   int saved_toks, int ctx_pos,
                                   const char *raw_turn, int raw_turn_len) {
    chat_ev_node *n = ev_alloc(CEV_MEMTREE_REWIND);
    if (!n) return;
    lfm_sbuf sb;
    lfm_sbuf_init(&sb);
    if (to_path && !strcmp(to_path, "0")) {
        lfm_sbuf_printf(&sb, "\xe2\x86\xba compact %s \xe2\x86\x92 0 (root)",
                        from_path ? from_path : "");
    } else {
        lfm_sbuf_printf(&sb, "\xe2\x86\xba rewind %s \xe2\x86\x92 %s",
                        from_path ? from_path : "", to_path ? to_path : "");
        if (to_ckpt_name && *to_ckpt_name) {
            lfm_sbuf_printf(&sb, " (%s)", to_ckpt_name);
        }
    }
    lfm_sbuf_printf(&sb, " \xc2\xb7 branch %s", new_path ? new_path : "");
    if (saved_toks > 0) {
        lfm_sbuf_printf(&sb, " (-%d tok saved)", saved_toks);
    }
    n->text = sb.data;
    n->text_len = (int)sb.len;
    n->text2 = dup_slice(raw_turn, raw_turn_len);
    n->text2_len = n->text2 ? raw_turn_len : 0;
    n->ctx_pos = ctx_pos;
    chat_ev_q_push(q, n);
}

static void push_ev_memtree_marker(chat_ev_q *q, const char *raw_turn, int len, int emit_asst) {
    chat_ev_node *n = ev_alloc(CEV_MEMTREE_MARKER);
    if (!n) return;
    n->text = dup_slice(raw_turn, len);
    n->text_len = n->text ? len : 0;
    n->a = emit_asst;
    chat_ev_q_push(q, n);
}

typedef enum {
    TURN_OUTCOME_OK = 0,
    TURN_OUTCOME_ABORTED_PREFILL,
    TURN_OUTCOME_ERR_PREFILL,
    TURN_OUTCOME_ABORTED_GEN,
    TURN_OUTCOME_ERR_TOOL_PREFILL
} turn_outcome_t;

static void push_ev_turn_done(chat_ev_q *q, turn_outcome_t outcome, int rc,
                              int pp_toks, int gen, int hit_eos, int ctx_pos,
                              double t0, double t1, double t2) {
    chat_ev_node *n = ev_alloc(CEV_TURN_DONE);
    if (!n) return;
    n->a = (int)outcome;
    n->b = rc;
    n->c = hit_eos;
    n->spec_draft = pp_toks;
    n->spec_accept = gen;
    n->ctx_pos = ctx_pos;
    n->d0 = t0; n->d1 = t1;
    /* store t2 cleanly in mtp_draft/mtp_accept? No, UI can also read wargs directly after join */
    (void)t2;
    chat_ev_q_push(q, n);
}

typedef struct {
    chat_ev_q *q;
    int off;
    int total;
    int chunk_n;
    double t0;
    double chunk_t0;
} layer_pp_ctx;

static void on_layer_pp_w(void *user, int cur_layer, int n_layers) {
    layer_pp_ctx *lp = (layer_pp_ctx *)user;
    if (!lp || !lp->q || n_layers <= 0) return;
    /* Report progress within the current chunk [off, off + chunk_n] */
    double exact = (double)lp->off + ((double)lp->chunk_n * (double)cur_layer) / (double)n_layers;
    int cur_i = (int)(exact + 0.5);
    if (cur_i > lp->total) cur_i = lp->total;
    push_ev_pp_prog_ex(lp->q, cur_i, lp->total, 0, lp->t0, exact,
                       lp->off, lp->chunk_n, cur_layer, n_layers, lp->chunk_t0);
}

static int feed_ids_progress_w(lfm_session *s, const int32_t *all_ids, int total_toks,
                               float *lg, lfm_sampler *sp, chat_state *cs,
                               const volatile sig_atomic_t *abort_flag, chat_ev_q *q, int emit_pp) {
    if (total_toks <= 0) {
        return 0;
    }

    if (sp) lfm_sampler_accept_many(sp, all_ids, total_toks);
    if (cs && total_toks > 0) chat_push_tokens(cs, all_ids, total_toks);

    int chunk_size = lfm_session_batch(s);
    int pos_start = lfm_session_pos(s);
    double t0 = streamer_now();

    if (emit_pp && total_toks > 0) {
        push_ev_pp_prog(q, 0, total_toks, pos_start, t0);
    }

    int rc = 0;
    for (int off = 0; off < total_toks; off += chunk_size) {
        if (abort_flag && *abort_flag) { rc = -3; break; }
        int cn = (total_toks - off < chunk_size) ? (total_toks - off) : chunk_size;
        float *cur_lg = (off + cn == total_toks) ? lg : NULL;
        double chunk_t0 = streamer_now();
        layer_pp_ctx lctx = { q, off, total_toks, cn, t0, chunk_t0 };
        if (emit_pp && cn > 1) {
            lfm_session_set_layer_cb(s, on_layer_pp_w, &lctx);
            push_ev_pp_prog_chunk(q, off, total_toks, pos_start + off, t0, off, cn, chunk_t0);
        }
        rc = lfm_forward(s, all_ids + off, cn, cur_lg);
        lfm_session_set_layer_cb(s, NULL, NULL);
        if (rc) break;
        if (emit_pp) {
            push_ev_pp_prog(q, off + cn, total_toks, lfm_session_pos(s), t0);
        }
    }
    if (rc == 0 && total_toks >= 4) {
        chat_update_pp_calibration(cs, total_toks, pos_start, streamer_now() - t0);
    }
    return rc;
}

static int feed_prompt_progress_w(lfm_session *s, const lfm_tok *tk, const char **texts, int n_texts,
                                  float *lg, lfm_sampler *sp, chat_state *cs,
                                  const volatile sig_atomic_t *abort_flag,
                                  chat_ev_q *q, int emit_pp) {
    int total_cap = 64;
    for (int i = 0; i < n_texts; i++) {
        if (texts[i]) total_cap += (int)strlen(texts[i]) + 16;
    }
    int32_t *all_ids = malloc(sizeof(int32_t) * (size_t)total_cap);
    if (!all_ids) return -1;

    int total_toks = 0;
    for (int i = 0; i < n_texts; i++) {
        if (!texts[i] || !*texts[i]) continue;
        int n = lfm_tok_encode(tk, texts[i], -1, 1, all_ids + total_toks, total_cap - total_toks);
        if (n > 0) total_toks += n;
    }

    int rc = feed_ids_progress_w(s, all_ids, total_toks, lg, sp, cs, abort_flag, q, emit_pp);
    free(all_ids);
    return rc;
}

typedef struct {
    chat_ev_q *q;
    lfm_session *s;
    double t0;
} vis_prog_ctx;

static void on_vis_progress_w(void *user, int step, int total) {
    vis_prog_ctx *vp = (vis_prog_ctx *)user;
    if (vp && vp->q) {
        push_ev_pp_prog(vp->q, step, total, lfm_session_pos(vp->s), vp->t0);
    }
}

static int chat_decode_tok(const lfm_tok *tk, const lfm_chat_fmt *fmt, int32_t tok, char *buf, size_t cap) {
    if (fmt && fmt->style == LFM_CHAT_INKLING2) {
        return lfm_tok_decode(tk, tok, 0, buf, (int)cap);
    }
    int bl = lfm_tok_decode(tk, tok, 1, buf, (int)cap);
    if (bl == 0 && fmt) {
        int rbl = lfm_tok_decode(tk, tok, 0, buf, (int)cap);
        if (rbl > 0) {
            if ((fmt->think_open && fmt->think_open[0] && strcmp(buf, fmt->think_open) == 0) ||
                (fmt->think_close && fmt->think_close[0] && strcmp(buf, fmt->think_close) == 0) ||
                (fmt->tool_open && fmt->tool_open[0] && strcmp(buf, fmt->tool_open) == 0) ||
                (fmt->tool_close && fmt->tool_close[0] && strcmp(buf, fmt->tool_close) == 0)) {
                return rbl;
            }
            if (cap > 0) buf[0] = '\0';
            return 0;
        }
    }
    return bl;
}

static int draft_hits_stop_or_tool(const lfm_tok *tk, int32_t tok, int has_tools,
                                   int in_tool_call, int32_t tc_start_tok,
                                   int32_t tc_end_tok, int32_t tc_yield_tok,
                                   const lfm_chat_fmt *fmt) {
    if (lfm_tok_is_eos(tk, tok)) return 1;
    if (!has_tools) return 0;
    if (in_tool_call) {
        if (tc_end_tok >= 0 && tok == tc_end_tok) return 1;
        if (tc_end_tok < 0 && fmt && fmt->tool_close && fmt->tool_close[0]) {
            char tbuf[128];
            int bl = chat_decode_tok(tk, fmt, tok, tbuf, sizeof tbuf);
            if (bl > 0) {
                tbuf[bl] = 0;
                if (strstr(tbuf, fmt->tool_close)) return 1;
            }
        }
        return 0;
    }
    if ((tc_start_tok >= 0 && tok == tc_start_tok) ||
        (tc_yield_tok >= 0 && tok == tc_yield_tok)) return 1;
    if (tc_start_tok < 0 && fmt && fmt->tool_open && fmt->tool_open[0]) {
        char tbuf[128];
        int bl = chat_decode_tok(tk, fmt, tok, tbuf, sizeof tbuf);
        if (bl > 0) {
            tbuf[bl] = 0;
            if (strstr(tbuf, fmt->tool_open) ||
                (fmt->tool_close && fmt->tool_close[0] && strstr(tbuf, fmt->tool_close))) {
                return 1;
            }
        }
    }
    return 0;
}

typedef struct {
    char path[1024];
    char label[256];
    int w, h, dw, dh, n_vis;
    int is_temp;
} staged_img_t;

static void clear_staged_images(staged_img_t *staged, int *n_staged) {
    for (int i = 0; i < *n_staged; i++) {
        if (staged[i].is_temp && staged[i].path[0]) unlink(staged[i].path);
    }
    *n_staged = 0;
}

static int term_show_image(const lfm_image *img, int term_cols) {
    if (!img || !img->rgb || img->width <= 0 || img->height <= 0) return 0;
    lfm_image thumb = { 0 };
    const lfm_image *src = img;
    const int max_w = 480, max_h = 320;
    if (img->width > max_w || img->height > max_h) {
        double sx = (double)max_w / (double)img->width;
        double sy = (double)max_h / (double)img->height;
        double sc = sx < sy ? sx : sy;
        int tw = (int)(img->width * sc + 0.5); if (tw < 1) tw = 1;
        int th = (int)(img->height * sc + 0.5); if (th < 1) th = 1;
        if (lfm_image_resize(img, tw, th, &thumb) == 0) src = &thumb;
    }

    int rows = 10;
    if (src->height < 96) rows = 6;
    if (term_cols > 4) {
        int est_cols = (int)((double)src->width / (double)src->height * rows * 2.0 + 0.5);
        if (est_cols > term_cols - 2) {
            rows = (int)((double)(term_cols - 2) * src->height / (2.0 * src->width));
            if (rows < 2) rows = 2;
        }
    }

    static const char b64t[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    size_t raw_len = (size_t)src->width * (size_t)src->height * 3;
    size_t b64_cap = ((raw_len + 2) / 3) * 4 + 4;
    char *b64 = malloc(b64_cap);
    if (!b64) { lfm_image_free(&thumb); return 0; }
    size_t b64_len = 0;
    for (size_t i = 0; i < raw_len; i += 3) {
        uint32_t v = ((uint32_t)src->rgb[i]) << 16;
        if (i + 1 < raw_len) v |= ((uint32_t)src->rgb[i + 1]) << 8;
        if (i + 2 < raw_len) v |= (uint32_t)src->rgb[i + 2];
        b64[b64_len++] = b64t[(v >> 18) & 63];
        b64[b64_len++] = b64t[(v >> 12) & 63];
        b64[b64_len++] = (i + 1 < raw_len) ? b64t[(v >> 6) & 63] : '=';
        b64[b64_len++] = (i + 2 < raw_len) ? b64t[v & 63] : '=';
    }

    const size_t chunk = 4096;
    for (size_t off = 0; off < b64_len; off += chunk) {
        size_t n = b64_len - off;
        if (n > chunk) n = chunk;
        int more = (off + n < b64_len) ? 1 : 0;
        if (off == 0) {
            fprintf(stderr, "\033_Ga=T,f=24,s=%d,v=%d,r=%d,q=2,m=%d;%.*s\033\\",
                    src->width, src->height, rows, more, (int)n, b64 + off);
        } else {
            fprintf(stderr, "\033_Gm=%d;%.*s\033\\", more, (int)n, b64 + off);
        }
    }
    fputc('\n', stderr);
    fflush(stderr);
    free(b64);
    lfm_image_free(&thumb);
    return rows;
}

static int stage_loaded_image(const lfm_vision *vis, const char *path, const char *label,
                              int is_temp, const lfm_image *im, staged_img_t *staged,
                              int *n_staged, char *msg, size_t cap) {
    staged_img_t *si = &staged[*n_staged];
    snprintf(si->path, sizeof si->path, "%s", path);
    snprintf(si->label, sizeof si->label, "%.255s", label);
    si->w = im->width; si->h = im->height;
    si->is_temp = is_temp;
    lfm_vision_target_size(vis, im->width, im->height, &si->dw, &si->dh, &si->n_vis);
    (*n_staged)++;
    snprintf(msg, cap, "[image: %s (%dx%d -> %dx%d -> %d tokens)]",
             si->label, si->w, si->h, si->dw, si->dh, si->n_vis);
    return 0;
}

static const char *expand_tilde_path(const char *path, char *buf, size_t cap) {
    if (!path || !buf || cap == 0) return path;
    if (path[0] == '~' && (path[1] == '/' || path[1] == '\0')) {
        const char *home = getenv("HOME");
        if (home && *home) {
            snprintf(buf, cap, "%s%s", home, path + 1);
            return buf;
        }
    }
    return path;
}

static int stage_image_file(const lfm_vision *vis, const char *path, staged_img_t *staged, int *n_staged,
                            char *msg, size_t cap, lfm_image *out_im) {
    if (!vis) {
        snprintf(msg, cap, "[this model does not support images (no mmproj loaded)]");
        return -1;
    }
    if (*n_staged >= 16) {
        snprintf(msg, cap, "[max 16 staged images reached; use /image clear]");
        return -1;
    }
    char exp[1024];
    const char *rpath = expand_tilde_path(path, exp, sizeof exp);
    lfm_image im = { 0 };
    if (lfm_image_load_file(rpath, &im) != 0) {
        snprintf(msg, cap, "[failed to load image '%s']", path);
        return -1;
    }
    const char *base = strrchr(rpath, '/');
    base = base ? base + 1 : rpath;
    stage_loaded_image(vis, rpath, base, 0, &im, staged, n_staged, msg, cap);
    if (out_im) *out_im = im;
    else lfm_image_free(&im);
    return 0;
}

static int stage_image_clipboard(const lfm_vision *vis, staged_img_t *staged, int *n_staged,
                                 char *msg, size_t cap, lfm_image *out_im) {
    if (!vis) {
        snprintf(msg, cap, "[this model does not support images (no mmproj loaded)]");
        return -1;
    }
    if (*n_staged >= 16) {
        snprintf(msg, cap, "[max 16 staged images reached; use /image clear]");
        return -1;
    }
    lfm_image im = { 0 };
    if (lfm_image_load_clipboard(&im, msg, cap) != 0) return -1;
    static int clip_seq = 0;
    char tpath[1024];
    snprintf(tpath, sizeof tpath, "/tmp/lfmolith-clip-%ld-%d.ppm", (long)getpid(), ++clip_seq);
    if (lfm_image_write_ppm(&im, tpath) != 0) {
        lfm_image_free(&im);
        snprintf(msg, cap, "[failed to stage clipboard image to '%s']", tpath);
        return -1;
    }
    stage_loaded_image(vis, tpath, "clipboard", 1, &im, staged, n_staged, msg, cap);
    if (out_im) *out_im = im;
    else lfm_image_free(&im);
    return 0;
}

lfm_chat_style model_chat_style(const lfm_model *m) {
    return lfm_arch_profile_for(m)->chat_style;
}

const char *chat_user_open(const lfm_chat_fmt *fmt) {
    if (fmt && fmt->style == LFM_CHAT_GEMMA4) return "<|turn>user\n";
    if (fmt && fmt->style == LFM_CHAT_INKLING2) return "<|message_user|><|content_text|>";
    return "<|im_start|>user\n";
}

const char *chat_asst_continue(const lfm_chat_fmt *fmt, int think) {
    if (fmt && fmt->style == LFM_CHAT_GEMMA4) {
        return think ? fmt->think_open : NULL;
    }
    if (fmt && fmt->style == LFM_CHAT_INKLING2) {
        return "<|message_model|>";
    }
    if (fmt && fmt->style == LFM_CHAT_QWEN35) {
        return think ? "<|im_start|>assistant\n<think>\n"
                     : "<|im_start|>assistant\n<think>\n\n</think>\n\n";
    }
    return think ? "<|im_start|>assistant\n<think>"
                 : "<|im_start|>assistant\n<think></think>";
}

const char *chat_user_to_asst_suffix(const lfm_chat_fmt *fmt, int think) {
    if (fmt && fmt->style == LFM_CHAT_GEMMA4) {
        return think ? "<turn|>\n<|turn>model\n"
                     : "<turn|>\n<|turn>model\n<|channel>thought\n<channel|>";
    }
    if (fmt && fmt->style == LFM_CHAT_INKLING2) {
        return "<|end_message|><|message_model|>";
    }
    if (fmt && fmt->style == LFM_CHAT_QWEN35) {
        return think ? "<|im_end|>\n<|im_start|>assistant\n<think>\n"
                     : "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
    }
    return think ? "<|im_end|>\n<|im_start|>assistant\n<think>"
                 : "<|im_end|>\n<|im_start|>assistant\n<think></think>";
}

static void think_tail_update(int *in_think, char *tail, int *tail_len,
                              const char *buf, int bl, const lfm_chat_fmt *fmt) {
    lfm_think_tail_state st = { *in_think, {0}, *tail_len };
    if (*tail_len > 0) memcpy(st.tail, tail, (size_t)*tail_len);
    lfm_think_tail_update(&st, buf, bl, fmt);
    *in_think = st.in_think;
    *tail_len = st.tail_len;
    if (st.tail_len > 0) memcpy(tail, st.tail, (size_t)st.tail_len + 1);
    else tail[0] = 0;
}

typedef struct {
    tool_call tc;
    char *raw_xml;
} worker_pending_call_t;

static void worker_finalize_tool_call(chat_ev_q *q, lfm_sbuf *tc_buf,
                                      worker_pending_call_t **pending,
                                      int *n_pending, int *in_tool_call) {
    *in_tool_call = 0;
    tool_call tc = { 0 };
    const char *tcd = tc_buf->data ? tc_buf->data : "";
    int parsed = tools_parse_call(tcd, &tc);
    if (!parsed && tools_parse_streaming(tcd, &tc) && tc.func_name && tc.func_name[0]) {
        parsed = 1;
    }
    if (parsed) {
        worker_pending_call_t p = { 0 };
        tool_call_copy(&p.tc, &tc);
        p.raw_xml = strdup(tcd);
        arrput(*pending, p);
        *n_pending = (int)arrlen(*pending);
    }
    push_ev_tool_done(q, parsed, &tc);
    tool_call_free(&tc);
    tc_buf->len = 0;
    if (tc_buf->data) tc_buf->data[0] = 0;
}

static const char *think_force_close_str(const lfm_chat_fmt *fmt) {
    if (fmt && fmt->style == LFM_CHAT_GEMMA4) return "<channel|>";
    if (fmt && fmt->style == LFM_CHAT_INKLING2) return "<|end_message|><|message_model|><|content_text|>";
    return "</think>\n";
}

static void think_utf8_tail_push(char *tail, int *tail_len, const char *buf, int bl) {
    if (bl <= 0) return;
    if (*tail_len == 0 && bl >= 8) {
        const char *s = buf + (bl - 4);
        int i = 0;
        while (i < 4 && ((unsigned char)s[i] & 0xC0) == 0x80) i++;
        int rem = 4 - i;
        memcpy(tail, s + i, (size_t)rem);
        *tail_len = lfm_utf8_complete(tail, rem) ? 0 : rem;
        return;
    }
    if (*tail_len + bl > 8) {
        int keep = bl >= 4 ? 4 : bl;
        memcpy(tail, buf + (bl - keep), (size_t)keep);
        *tail_len = keep;
    } else {
        memcpy(tail + *tail_len, buf, (size_t)bl);
        *tail_len += bl;
    }
    if (lfm_utf8_complete(tail, *tail_len)) *tail_len = 0;
}

typedef struct {
    const lfm_model *m;
    lfm_session *s;
    const lfm_tok *tk;
    lfm_vision *vis;
    lfm_sampler *sp;
    float *lg;
    float *spec_lg;
    float *conv_snaps;
    size_t conv_bytes;
    chat_state *cs;
    const lfm_chat_fmt *fmt;
    int ctx;
    int think;
    int think_budget;
    char ink_effort_update[96];
    char ink_effort_before[16];
    char ink_effort_target[16];
    int tty;
    int has_tools;
    int32_t tc_start_tok, tc_end_tok, tc_yield_tok;
    int ngram_on, mtp_on, dspark_on;
    int ngram, max_draft, max_mtp;
    float mtp_p_min;

    char *line;
    staged_img_t *staged_imgs;
    int *n_staged;
    lfm_ckpt *turn_ck;
    lfm_sampler pre_turn_sp;
    int pre_turn_hist_len;
    lfm_memtree *mt;
    int pre_turn_mt_node;
    int memtree_max_ctx;
    int forced_rewind_active;
    int deferred_user_prompt;

    const volatile sig_atomic_t *abort_flag;
    chat_ev_q *q;

    turn_outcome_t outcome;
    int err_rc;
    int pp_toks;
    int gen_toks;
    int hit_eos;
    double t0, t1, t2;
    int spec_draft, spec_accept, mtp_draft, mtp_accept;
    int final_ctx_pos;
} chat_turn_worker_args;

typedef struct {
    int await_content;
    lfm_sbuf hdr_buf;
} ink_hdr_state;

static void format_memtree_turn_only(const lfm_chat_fmt *fmt, const char *marker,
                                     int after_tool_resp, lfm_sbuf *out) {
    if (!fmt || !out) return;
    const char *mk = marker ? marker : "";
    if (fmt->style == LFM_CHAT_INKLING2) {
        lfm_sbuf_printf(out, "<|message_system|><|content_text|>%s<|end_message|>", mk);
    } else if (fmt->style == LFM_CHAT_GEMMA4) {
        if (after_tool_resp) lfm_sbuf_puts(out, "<turn|>\n");
        lfm_sbuf_printf(out, "<|turn>system\n%s<turn|>\n", mk);
    } else if (fmt->style == LFM_CHAT_QWEN4) {
        lfm_sbuf_printf(out, "<|im_start|>system\n%s<|im_end|>\n", mk);
    } else if (fmt->style == LFM_CHAT_QWEN35) {
        lfm_sbuf_printf(out, "<|im_start|>user\n%s\n<|im_end|>\n", mk);
    } else {
        lfm_sbuf_printf(out, "<|im_start|>system\n%s\n<|im_end|>\n", mk);
    }
}

static void format_memtree_turn_prefix(const lfm_chat_fmt *fmt, int think, const char *marker,
                                       int after_tool_resp, lfm_sbuf *out) {
    if (!fmt || !out) return;
    format_memtree_turn_only(fmt, marker, after_tool_resp, out);
    if (fmt->style == LFM_CHAT_GEMMA4) {
        lfm_sbuf_puts(out, "<|turn>model\n");
        if (!think) lfm_sbuf_puts(out, "<|channel>thought\n<channel|>");
    } else {
        const char *asst = chat_asst_continue(fmt, think);
        if (asst) lfm_sbuf_puts(out, asst);
    }
}

static void memtree_format_tool_summary(const tool_call *tc, char *out, size_t cap) {
    if (!out || cap == 0) return;
    out[0] = 0;
    if (!tc) return;
    size_t pos = 0;
    for (int i = 0; i < tc->n_params && pos + 8 < cap; i++) {
        const char *k = tc->params[i].name ? tc->params[i].name : "";
        const char *v = tc->params[i].value ? tc->params[i].value : "";
        size_t vlen = strlen(v);
        if (i > 0) {
            int n = snprintf(out + pos, cap - pos, ", ");
            if (n > 0) pos += (size_t)n < cap - pos ? (size_t)n : cap - pos - 1;
        }
        if (vlen > 48) {
            int n = snprintf(out + pos, cap - pos, "%s=\"%.45s...\"", k, v);
            if (n > 0) pos += (size_t)n < cap - pos ? (size_t)n : cap - pos - 1;
        } else {
            int n = snprintf(out + pos, cap - pos, "%s=\"%s\"", k, v);
            if (n > 0) pos += (size_t)n < cap - pos ? (size_t)n : cap - pos - 1;
        }
    }
}

static void memtree_record_tok_text(lfm_memtree *mt, const lfm_chat_fmt *fmt,
                                    const char *buf, int bl,
                                    int prev_in_think, int now_in_think) {
    if (!mt || !buf || bl <= 0) return;
    int cur = memtree_cur_node(mt);
    if (cur < 0) return;
    const char *tags[4] = {
        fmt ? fmt->think_open : NULL,
        fmt ? fmt->think_close : NULL,
        (fmt && fmt->style == LFM_CHAT_INKLING2) ? "<|content_thinking|>" : NULL,
        (fmt && fmt->style == LFM_CHAT_INKLING2) ? "<|content_text|>" : NULL
    };
    const char *p = buf;
    int rem = bl;
    while (rem > 0) {
        int matched = 0;
        for (int ti = 0; ti < 4; ti++) {
            if (!tags[ti] || !tags[ti][0]) continue;
            size_t tlen = strlen(tags[ti]);
            if ((size_t)rem >= tlen && memcmp(p, tags[ti], tlen) == 0) {
                p += tlen;
                rem -= (int)tlen;
                matched = 1;
                break;
            }
        }
        if (matched) continue;
        int chunk = rem;
        for (int ti = 0; ti < 4; ti++) {
            if (!tags[ti] || !tags[ti][0]) continue;
            size_t tlen = strlen(tags[ti]);
            for (int j = 1; j <= rem - (int)tlen; j++) {
                if (memcmp(p + j, tags[ti], tlen) == 0) {
                    if (j < chunk) chunk = j;
                    break;
                }
            }
        }
        if (now_in_think || (prev_in_think && !now_in_think && chunk < rem)) {
            memtree_append_think(mt, cur, p, (size_t)chunk);
        } else if (!now_in_think) {
            memtree_append_answer(mt, cur, p, (size_t)chunk);
        }
        p += chunk;
        rem -= chunk;
    }
}

/* Update thinking-tag state and emit non-tool token bytes to the UI event queue. */
static void worker_emit_raw_text(chat_turn_worker_args *w, const char *buf, int bl,
                                 int gen, int in_tool_call, int n_pending, int ctx_pos,
                                 int *w_in_think, char *think_tail, int *think_tail_len,
                                 int *think_toks, int *think_budget_wait,
                                 char *think_utf8_tail, int *think_utf8_tail_len,
                                 int *force_close_now, spec_src_t spec_src) {
    if (bl <= 0) return;
    int prev_in_think = *w_in_think;
    think_tail_update(w_in_think, think_tail, think_tail_len, buf, bl, w->fmt);
    if (!prev_in_think && *w_in_think) {
        *think_toks = 0;
        *think_budget_wait = 0;
        *think_utf8_tail_len = 0;
    } else if (prev_in_think && *w_in_think) {
        (*think_toks)++;
        think_utf8_tail_push(think_utf8_tail, think_utf8_tail_len, buf, bl);
    } else if (prev_in_think && !*w_in_think) {
        *think_toks = 0;
        *think_budget_wait = 0;
        *think_utf8_tail_len = 0;
    }
    if (w->mt && !in_tool_call) {
        memtree_record_tok_text(w->mt, w->fmt, buf, bl, prev_in_think, *w_in_think);
    }
    if (force_close_now && *w_in_think && w->think_budget >= 0 && *think_toks >= w->think_budget) {
        if (lfm_utf8_complete(think_utf8_tail, *think_utf8_tail_len) || *think_budget_wait >= 3) {
            *force_close_now = 1;
        } else {
            (*think_budget_wait)++;
        }
    }
    push_ev_tok_text(w->q, buf, bl, gen, in_tool_call, n_pending,
                     w->spec_draft, w->spec_accept, w->mtp_draft, w->mtp_accept,
                     ctx_pos, spec_src);
}

/* Buffer Inkling2 post-<|message_model|> header tokens so tool recipient names
 * (e.g. read before <|content_invoke_tool_json|>) never leak as text. */
static void worker_emit_text_tok(chat_turn_worker_args *w, const char *buf, int bl,
                                 int gen, int in_tool_call, int n_pending, int ctx_pos,
                                 int *w_in_think, char *think_tail, int *think_tail_len,
                                 int *think_toks, int *think_budget_wait,
                                 char *think_utf8_tail, int *think_utf8_tail_len,
                                 int *force_close_now, ink_hdr_state *ink, spec_src_t spec_src) {
    if (bl <= 0) return;
    if (w->fmt->style != LFM_CHAT_INKLING2 || !ink) {
        worker_emit_raw_text(w, buf, bl, gen, in_tool_call, n_pending, ctx_pos,
                             w_in_think, think_tail, think_tail_len,
                             think_toks, think_budget_wait,
                             think_utf8_tail, think_utf8_tail_len, force_close_now, spec_src);
        return;
    }
    if (ink->await_content) {
        lfm_sbuf_append(&ink->hdr_buf, buf, (size_t)bl);
        const char *h = ink->hdr_buf.data ? ink->hdr_buf.data : "";
        if (strstr(h, "<|content_thinking|>") != NULL ||
            strstr(h, "<|content_text|>") != NULL ||
            ink->hdr_buf.len >= 128 ||
            memchr(buf, ' ', (size_t)bl) != NULL ||
            memchr(buf, '\n', (size_t)bl) != NULL) {
            ink->await_content = 0;
            worker_emit_raw_text(w, h, (int)ink->hdr_buf.len, gen, in_tool_call, n_pending, ctx_pos,
                                 w_in_think, think_tail, think_tail_len,
                                 think_toks, think_budget_wait,
                                 think_utf8_tail, think_utf8_tail_len, force_close_now, spec_src);
            ink->hdr_buf.len = 0;
            if (ink->hdr_buf.data) ink->hdr_buf.data[0] = 0;
        }
        return;
    }
    const char *mm = strstr(buf, "<|message_model|>");
    if (mm != NULL) {
        int pre_len = (int)(mm + 17 - buf);
        worker_emit_raw_text(w, buf, pre_len, gen, in_tool_call, n_pending, ctx_pos,
                             w_in_think, think_tail, think_tail_len,
                             think_toks, think_budget_wait,
                             think_utf8_tail, think_utf8_tail_len, force_close_now, spec_src);
        if (!*w_in_think) {
            ink->await_content = 1;
            ink->hdr_buf.len = 0;
            if (ink->hdr_buf.data) ink->hdr_buf.data[0] = 0;
            int rest = bl - pre_len;
            if (rest > 0) {
                worker_emit_text_tok(w, buf + pre_len, rest, gen, in_tool_call, n_pending, ctx_pos,
                                     w_in_think, think_tail, think_tail_len,
                                     think_toks, think_budget_wait,
                                     think_utf8_tail, think_utf8_tail_len, force_close_now, ink, spec_src);
            }
        }
        return;
    }
    worker_emit_raw_text(w, buf, bl, gen, in_tool_call, n_pending, ctx_pos,
                         w_in_think, think_tail, think_tail_len,
                         think_toks, think_budget_wait,
                         think_utf8_tail, think_utf8_tail_len, force_close_now, spec_src);
}

static int worker_feed_user_prompt_and_open_asst(chat_turn_worker_args *w) {
    const char *uopen = chat_user_open(w->fmt);
    const char *asst_sfx = w->mt ? w->fmt->turn_close : chat_user_to_asst_suffix(w->fmt, w->think);
    float *tail_lg = w->mt ? NULL : w->lg;
    const int has_effort_msg = (w->ink_effort_update[0] != 0);
    int rc = 0;
    if (*w->n_staged > 0 && w->vis) {
        if (has_effort_msg) {
            rc = feed_text(w->s, w->tk, w->ink_effort_update, NULL, w->sp, w->cs);
        }
        if (rc == 0) rc = feed_text(w->s, w->tk, uopen, NULL, w->sp, w->cs);
        int32_t vs_tok = -1, ve_tok = -1;
        lfm_tok_encode(w->tk, "<|vision_start|>", 16, 1, &vs_tok, 1);
        lfm_tok_encode(w->tk, "<|vision_end|>", 14, 1, &ve_tok, 1);
        for (int ii = 0; ii < *w->n_staged && rc == 0; ii++) {
            if (*w->abort_flag) { rc = -3; break; }
            lfm_image im = { 0 };
            float *embd = NULL;
            int nv = 0;
            vis_prog_ctx vp = { w->tty ? w->q : NULL, w->s, streamer_now() };
            lfm_vision_set_progress(w->vis, w->tty ? on_vis_progress_w : NULL, &vp);
            if (lfm_image_load_file(w->staged_imgs[ii].path, &im) != 0) {
                rc = -1;
            } else {
                int vrc = lfm_vision_encode(w->vis, &im, &embd, &nv, NULL, NULL);
                if (vrc != 0) rc = (vrc == -3 || *w->abort_flag) ? -3 : -1;
            }
            lfm_vision_set_progress(w->vis, NULL, NULL);
            lfm_image_free(&im);
            if (rc != 0) { free(embd); break; }
            if (vs_tok >= 0) {
                lfm_sampler_accept(w->sp, vs_tok);
                chat_push_token(w->cs, vs_tok);
                rc = lfm_forward(w->s, &vs_tok, 1, NULL);
            }
            if (rc == 0 && nv > 0) {
                const int E = w->m->cfg.n_embd;
                const int chunk_size = lfm_session_batch(w->s);
                double t_ep = streamer_now();
                if (w->tty) push_ev_pp_prog(w->q, 0, nv, lfm_session_pos(w->s), t_ep);
                for (int off = 0; off < nv; off += chunk_size) {
                    if (*w->abort_flag) { rc = -3; break; }
                    int cn = (nv - off < chunk_size) ? (nv - off) : chunk_size;
                    rc = lfm_forward_embd(w->s, embd + (size_t)off * E, cn, NULL);
                    if (rc) break;
                    if (w->tty) push_ev_pp_prog(w->q, off + cn, nv, lfm_session_pos(w->s), t_ep);
                }
            }
            if (rc == 0 && ve_tok >= 0) {
                lfm_sampler_accept(w->sp, ve_tok);
                chat_push_token(w->cs, ve_tok);
                rc = lfm_forward(w->s, &ve_tok, 1, NULL);
            }
            free(embd);
        }
        if (rc == 0) {
            const char *tail_texts[2] = { w->line, asst_sfx };
            rc = feed_prompt_progress_w(w->s, w->tk, tail_texts, 2, tail_lg, w->sp, w->cs,
                                        w->abort_flag, w->q, w->tty);
        }
        clear_staged_images(w->staged_imgs, w->n_staged);
    } else if (has_effort_msg) {
        const char *p_texts[4] = { w->ink_effort_update, uopen, w->line, asst_sfx };
        rc = feed_prompt_progress_w(w->s, w->tk, p_texts, 4, tail_lg, w->sp, w->cs,
                                    w->abort_flag, w->q, w->tty);
    } else {
        const char *p_texts[3] = { uopen, w->line, asst_sfx };
        rc = feed_prompt_progress_w(w->s, w->tk, p_texts, 3, tail_lg, w->sp, w->cs,
                                    w->abort_flag, w->q, w->tty);
    }
    if (rc == 0 && w->mt) {
        int u = memtree_push_child(w->mt);
        if (u < 0) return -1;
        memtree_set_user(w->mt, u, w->line);
        memtree_attach_ckpt(w->mt, u, lfm_ckpt_save(w->s), w->sp,
                            w->cs->tok_hist_len, lfm_session_pos(w->s), 0);
        int a = memtree_push_child(w->mt);
        if (a < 0) return -1;
        char marker[256];
        memtree_format_marker(w->mt, a, NULL, NULL, marker, sizeof marker);
        lfm_sbuf pfx, raw_mt;
        lfm_sbuf_init(&pfx);
        lfm_sbuf_init(&raw_mt);
        format_memtree_turn_only(w->fmt, marker, 0, &raw_mt);
        format_memtree_turn_prefix(w->fmt, w->think, marker, 0, &pfx);
        if (raw_mt.len > 0) {
            push_ev_memtree_marker(w->q, raw_mt.data, (int)raw_mt.len, 0);
        }
        if (pfx.len > 0) {
            const char *seg = pfx.data;
            rc = feed_prompt_progress_w(w->s, w->tk, &seg, 1, w->lg, w->sp, w->cs,
                                        w->abort_flag, w->q, 0);
        }
        lfm_sbuf_free(&raw_mt);
        lfm_sbuf_free(&pfx);
    }
    return rc;
}

static int worker_prefill_forced_rewind(chat_turn_worker_args *w, int after_tool_resp, int *out_pp_toks) {
    char notice[512];
    memtree_format_forced_rewind_prompt(w->mt, lfm_session_pos(w->s), w->memtree_max_ctx,
                                        notice, sizeof notice);
    lfm_sbuf raw_mt, pfx;
    lfm_sbuf_init(&raw_mt);
    lfm_sbuf_init(&pfx);
    format_memtree_turn_only(w->fmt, notice, after_tool_resp, &raw_mt);
    format_memtree_turn_prefix(w->fmt, 0, notice, after_tool_resp, &pfx);
    lfm_sbuf_puts(&pfx, memtree_forced_rewind_call_prefix(w->fmt->style));
    if (raw_mt.len > 0) {
        push_ev_memtree_marker(w->q, raw_mt.data, (int)raw_mt.len, after_tool_resp);
    }
    int rc = 0;
    if (pfx.len > 0) {
        const char *seg = pfx.data;
        int pos0 = lfm_session_pos(w->s);
        rc = feed_prompt_progress_w(w->s, w->tk, &seg, 1, w->lg, w->sp, w->cs,
                                    w->abort_flag, w->q, 0);
        if (out_pp_toks) *out_pp_toks += lfm_session_pos(w->s) - pos0;
    }
    lfm_sbuf_free(&raw_mt);
    lfm_sbuf_free(&pfx);
    return rc;
}

static int worker_run_initial_prefill(chat_turn_worker_args *w) {
    if (w->mt) memtree_begin_user_turn(w->mt);
    if (w->mt && w->memtree_max_ctx > 0 &&
        lfm_session_pos(w->s) >= w->memtree_max_ctx &&
        memtree_cur_node(w->mt) > 0) {
        w->forced_rewind_active = 1;
        w->deferred_user_prompt = 1;
        return worker_prefill_forced_rewind(w, 0, NULL);
    }
    return worker_feed_user_prompt_and_open_asst(w);
}

static int tc_buf_has_close(const lfm_sbuf *tc_buf, const char *tool_close, size_t tok_len) {
    if (!tc_buf || !tc_buf->data || !tool_close || !tool_close[0]) return 0;
    size_t close_len = strlen(tool_close);
    if (tc_buf->len < close_len) return 0;
    size_t tail = tok_len + close_len;
    size_t start = (tc_buf->len > tail) ? (tc_buf->len - tail) : 0;
    return strstr(tc_buf->data + start, tool_close) != NULL;
}

/* Append token text to tc_buf, or reset tc_buf if the model emits a fresh tool_open mid-call. */
static void tc_buf_append_or_reset(lfm_sbuf *tc_buf, size_t *tc_raw_sent_len,
                                   const lfm_chat_fmt *fmt, int32_t tc_start_tok,
                                   int32_t tok, const char *buf, int bl) {
    if (fmt->tool_open && fmt->tool_open[0] &&
        ((tc_start_tok >= 0 && tok == tc_start_tok) || strstr(buf, fmt->tool_open) != NULL)) {
        const char *fresh = strstr(buf, fmt->tool_open);
        tc_buf->len = 0;
        if (tc_buf->data) tc_buf->data[0] = 0;
        *tc_raw_sent_len = 0;
        if (fresh) {
            size_t offset = (size_t)(fresh - buf);
            if (bl > (int)offset) {
                lfm_sbuf_append(tc_buf, fresh, (size_t)(bl - (int)offset));
            }
        } else {
            lfm_sbuf_puts(tc_buf, fmt->tool_open);
        }
    } else {
        lfm_sbuf_append(tc_buf, buf, (size_t)bl);
    }
}

static void *chat_worker_fn(void *arg) {
    chat_turn_worker_args *w = (chat_turn_worker_args *)arg;

    /* Ensure SIGINT is always delivered to the UI/main thread rather than this worker */
    sigset_t sigmask;
    sigemptyset(&sigmask);
    sigaddset(&sigmask, SIGINT);
    pthread_sigmask(SIG_BLOCK, &sigmask, NULL);

    lfm_session_set_abort(w->s, w->abort_flag);
    if (w->vis) lfm_vision_set_abort(w->vis, w->abort_flag);
    tools_set_abort(w->abort_flag);

    int pos0 = lfm_session_pos(w->s);
    w->t0 = now();
    int rc = worker_run_initial_prefill(w);
    if (!w->deferred_user_prompt || rc != 0) {
        free(w->line);
        w->line = NULL;
    }
    w->t1 = now();
    w->pp_toks = lfm_session_pos(w->s) - pos0;

    if (rc != 0) {
        int was_abort = (rc == -3 || *w->abort_flag);
        lfm_session_set_abort(w->s, NULL);
        if (w->vis) lfm_vision_set_abort(w->vis, NULL);
        tools_set_abort(NULL);
        lfm_ckpt_restore(w->s, w->turn_ck);
        lfm_ckpt_free(w->turn_ck);
        w->turn_ck = NULL;
        *w->sp = w->pre_turn_sp;
        w->cs->tok_hist_len = w->pre_turn_hist_len;
        w->outcome = was_abort ? TURN_OUTCOME_ABORTED_PREFILL : TURN_OUTCOME_ERR_PREFILL;
        w->err_rc = rc;
        w->final_ctx_pos = lfm_session_pos(w->s);
        push_ev_turn_done(w->q, w->outcome, rc, w->pp_toks, 0, 0, w->final_ctx_pos, w->t0, w->t1, w->t1);
        return NULL;
    }

    push_ev_gen_begin(w->q, w->pp_toks, lfm_session_pos(w->s), w->t0, w->t1);

    const int V = w->m->cfg.n_vocab;
    int gen = 0, hit_eos = 0;
    int in_tool_call = 0;
    worker_pending_call_t *pending = NULL;
    int n_pending = 0;
    lfm_sbuf tc_buf;
    lfm_sbuf_init(&tc_buf);
    lfm_sbuf_puts(&tc_buf, "");
    int w_in_think = (w->fmt->style == LFM_CHAT_GEMMA4 || w->fmt->style == LFM_CHAT_INKLING2) ? 0 : w->think;
    char think_tail[64] = { 0 };
    int think_tail_len = 0;
    int think_toks = 0;
    int think_budget_wait = 0;
    char think_utf8_tail[8] = { 0 };
    int think_utf8_tail_len = 0;
    int aborted_mid_tool = 0;
    int tool_prefill_err = 0;
    ink_hdr_state ink = { 0 };
    ink.await_content = (w->fmt->style == LFM_CHAT_INKLING2) ? 1 : 0;
    lfm_sbuf_init(&ink.hdr_buf);

    int have_next_tok = 0;
    int32_t next_tok = 0;
    double t_last_tc_stream = 0.0;
    size_t tc_raw_sent_len = 0;
    int forced_compact_done = 0;
    if (w->forced_rewind_active) {
        const char *fp = memtree_forced_rewind_call_prefix(w->fmt->style);
        in_tool_call = 1;
        w_in_think = 0;
        tc_buf.len = 0;
        if (tc_buf.data) tc_buf.data[0] = 0;
        lfm_sbuf_puts(&tc_buf, fp);
        tc_raw_sent_len = tc_buf.len;
        push_ev_tool_start(w->q, NULL, 0, tc_buf.data, (int)tc_buf.len, tc_buf.data, (int)tc_buf.len, 0);
        t_last_tc_stream = now();
        forced_compact_done = 1;
        w->forced_rewind_active = 0;
    }
    for (; !(*w->abort_flag); gen++) {
        int32_t tok = have_next_tok ? next_tok : lfm_sample(w->sp, w->lg, V);
        have_next_tok = 0;
        int is_eos = lfm_tok_is_eos(w->tk, tok);
        int is_tool_yield = (w->has_tools && n_pending > 0 && w->tc_yield_tok >= 0 && tok == w->tc_yield_tok);
        if ((is_eos || is_tool_yield) && !in_tool_call) {
            if (is_eos && w->tty && w_in_think) {
                char close_buf[32];
                snprintf(close_buf, sizeof close_buf, "%s\n", w->fmt->think_close);
                push_ev_simple(w->q, CEV_THINK_FORCE_CLOSE);
                w_in_think = 0;
                think_tail_len = 0;
                think_tail[0] = 0;
                if (feed_text(w->s, w->tk, close_buf, w->lg, w->sp, w->cs) != 0) {
                    if (*w->abort_flag) aborted_mid_tool = 1;
                    else { gen++; hit_eos = 1; }
                    break;
                }
                continue;
            }
            if (n_pending > 0) {
                lfm_ckpt *pre_tool_ck = lfm_ckpt_save(w->s);
                lfm_sampler pre_tool_sp = *w->sp;
                int pre_tool_hist_len = w->cs->tok_hist_len;
                char **pending_res = NULL;
                tool_call *pending_tcs = NULL;
                int trc = 0;

                /* Check for memtree rewind interception */
                int rw_idx = -1;
                int rw_valid = 0;
                int rw_target_idx = -1;
                char rw_err[512] = { 0 };
                const char *rw_note = "";
                if (w->mt) {
                    for (int pi = 0; pi < n_pending; pi++) {
                        if (pending[pi].tc.func_name && !strcmp(pending[pi].tc.func_name, "rewind")) {
                            rw_idx = pi;
                            break;
                        }
                    }
                    if (rw_idx >= 0) {
                        const char *rw_target = tool_get_param(&pending[rw_idx].tc, "target", "");
                        rw_note = tool_get_param(&pending[rw_idx].tc, "note", "");
                        int cur_node = memtree_cur_node(w->mt);
                        char sum_buf[192];
                        memtree_format_tool_summary(&pending[rw_idx].tc, sum_buf, sizeof sum_buf);
                        memtree_add_tool_call(w->mt, cur_node, "rewind", sum_buf);
                        if (memtree_validate_rewind(w->mt, rw_target, &rw_target_idx, rw_err, sizeof rw_err) == 0) {
                            rw_valid = 1;
                        }
                    }
                }

                if (w->mt && rw_valid) {
                    const lfm_memtree_node *tn = memtree_get_node(w->mt, rw_target_idx);
                    char to_path[64] = { 0 };
                    char to_ckpt_name[64] = { 0 };
                    if (tn) {
                        snprintf(to_path, sizeof to_path, "%s", tn->path_id);
                        if (tn->ckpt_name) snprintf(to_ckpt_name, sizeof to_ckpt_name, "%s", tn->ckpt_name);
                    }
                    lfm_ckpt *rw_ck = NULL;
                    lfm_sampler rw_sp;
                    int rw_hist_len = 0;
                    char from_path[64] = { 0 };
                    int total_pp_toks = 0;
                    int pos_before_rw = lfm_session_pos(w->s);
                    double t_pp_start = now();

                    if (memtree_apply_rewind(w->mt, rw_target_idx, rw_note,
                                             &rw_ck, &rw_sp, &rw_hist_len,
                                             from_path, sizeof from_path) != 0 ||
                        !rw_ck || lfm_ckpt_restore(w->s, rw_ck) != 0) {
                        trc = -1;
                    } else {
                        int saved_toks = pos_before_rw - lfm_session_pos(w->s);
                        if (saved_toks < 0) saved_toks = 0;
                        *w->sp = rw_sp;
                        w->cs->tok_hist_len = rw_hist_len;
                        int next_node = memtree_push_child(w->mt);
                        if (next_node < 0) {
                            trc = -1;
                        } else {
                            char rw_from[64] = { 0 };
                            char *rw_note_alloc = memtree_consume_rewind_info_alloc(w->mt, rw_from, sizeof rw_from);
                            char *marker = memtree_format_marker_alloc(w->mt, next_node, rw_from, rw_note_alloc);
                            const lfm_memtree_node *nn = memtree_get_node(w->mt, next_node);
                            const char *new_path = nn ? nn->path_id : "";
                            lfm_sbuf raw_mt;
                            lfm_sbuf_init(&raw_mt);
                            format_memtree_turn_only(w->fmt, marker ? marker : "", 0, &raw_mt);
                            push_ev_memtree_rewind(w->q, from_path, to_path, to_ckpt_name,
                                                   new_path, saved_toks, lfm_session_pos(w->s),
                                                   raw_mt.data, (int)raw_mt.len);
                            lfm_sbuf_free(&raw_mt);
                            lfm_sbuf pfx;
                            lfm_sbuf_init(&pfx);
                            if (w->deferred_user_prompt) {
                                format_memtree_turn_only(w->fmt, marker ? marker : "", 0, &pfx);
                            } else {
                                format_memtree_turn_prefix(w->fmt, w->think, marker ? marker : "", 0, &pfx);
                            }
                            free(marker);
                            free(rw_note_alloc);
                            if (pfx.len > 0) {
                                const char *seg = pfx.data;
                                int pos_pp0 = lfm_session_pos(w->s);
                                trc = feed_prompt_progress_w(w->s, w->tk, &seg, 1,
                                                             w->deferred_user_prompt ? NULL : w->lg,
                                                             w->sp, w->cs,
                                                             w->abort_flag, w->q, w->tty);
                                total_pp_toks += lfm_session_pos(w->s) - pos_pp0;
                            }
                            lfm_sbuf_free(&pfx);
                            if (trc == 0 && w->deferred_user_prompt) {
                                int pos_pp0 = lfm_session_pos(w->s);
                                trc = worker_feed_user_prompt_and_open_asst(w);
                                total_pp_toks += lfm_session_pos(w->s) - pos_pp0;
                                free(w->line);
                                w->line = NULL;
                                w->deferred_user_prompt = 0;
                            }
                        }
                    }

                    double t_pp_end = now();
                    double pp_dt = t_pp_end - t_pp_start;
                    double pp_speed = (pp_dt > 0.0) ? total_pp_toks / pp_dt : 0.0;

                    for (int pi = 0; pi < n_pending; pi++) {
                        tool_call_free(&pending[pi].tc);
                        free(pending[pi].raw_xml);
                        pending[pi].raw_xml = NULL;
                    }
                    arrsetlen(pending, 0);
                    n_pending = 0;

                    if (trc == -3 || *w->abort_flag) {
                        lfm_ckpt_restore(w->s, pre_tool_ck);
                        lfm_ckpt_free(pre_tool_ck);
                        *w->sp = pre_tool_sp;
                        w->cs->tok_hist_len = pre_tool_hist_len;
                        aborted_mid_tool = 1;
                        break;
                    }
                    lfm_ckpt_free(pre_tool_ck);
                    if (trc != 0) {
                        tool_prefill_err = trc;
                        break;
                    }

                    int resume_think = (w->think && w->think_budget != 0 &&
                                        w->fmt->style != LFM_CHAT_INKLING2 &&
                                        w->fmt->style != LFM_CHAT_GEMMA4) ? 1 : 0;
                    push_ev_tool_prefill_end(w->q, resume_think, total_pp_toks, pp_speed, lfm_session_pos(w->s));
                    w_in_think = resume_think;
                    think_tail_len = 0;
                    think_tail[0] = 0;
                    think_toks = 0;
                    think_budget_wait = 0;
                    think_utf8_tail_len = 0;
                    ink.await_content = (w->fmt->style == LFM_CHAT_INKLING2) ? 1 : 0;
                    ink.hdr_buf.len = 0;
                    if (ink.hdr_buf.data) ink.hdr_buf.data[0] = 0;
                    continue;
                }

                for (int pi = 0; pi < n_pending; pi++) {
                    tool_call tc_copy = { 0 };
                    tool_call_copy(&tc_copy, &pending[pi].tc);
                    arrput(pending_tcs, tc_copy);
                    if (*w->abort_flag) { arrput(pending_res, NULL); trc = -3; break; }
                    char *res_buf = malloc(65536);
                    arrput(pending_res, res_buf);
                    if (!res_buf) { trc = -1; break; }
                    if (w->mt && pi == rw_idx && !rw_valid) {
                        snprintf(res_buf, 65536, "%s", rw_err);
                    } else if (tools_execute(&pending[pi].tc, res_buf, 65536) < 0 && *w->abort_flag) {
                        trc = -3;
                        break;
                    }
                    if (*w->abort_flag) { trc = -3; break; }
                    if (w->mt) {
                        int cur_node = memtree_cur_node(w->mt);
                        if (pi != rw_idx) {
                            char sum_buf[192];
                            memtree_format_tool_summary(&pending[pi].tc, sum_buf, sizeof sum_buf);
                            memtree_add_tool_call(w->mt, cur_node, pending[pi].tc.func_name, sum_buf);
                        }
                        memtree_add_tool_result(w->mt, cur_node, pending[pi].tc.func_name, res_buf);
                    }
                }

                if (trc == 0) {
                    push_ev_tool_prefill_begin(w->q, n_pending, pending_tcs, pending_res, w->mt != NULL);
                }

                int total_pp_toks = 0;
                double t_pp_start = now();
                if (trc == 0) {
                    const char *asst_start = w->mt ? NULL : chat_asst_continue(w->fmt, w->think);
                    int pos_pp0 = lfm_session_pos(w->s);
                    if (w->fmt->style == LFM_CHAT_QWEN4) {
                        size_t cap = asst_start ? strlen(asst_start) + 1 : 1;
                        for (int pi = 0; pi < n_pending; pi++) cap += strlen(pending_res[pi]) + 64;
                        int32_t *ids = cap <= INT_MAX ? malloc(cap * sizeof(*ids)) : NULL;
                        int total = 0;
                        if (!ids) trc = -1;
                        for (int pi = 0; trc == 0 && pi < n_pending; pi++) {
                            int n = lfm_encode_qwen4_tool_result(w->tk, pending_res[pi], pi == 0,
                                                                ids + total, (int)cap - total);
                            if (n < 0) trc = -1;
                            else total += n;
                        }
                        if (trc == 0 && asst_start) {
                            int n = lfm_tok_encode(w->tk, asst_start, -1, 1, ids + total, (int)cap - total);
                            if (n < 0 || n > (int)cap - total) trc = -1;
                            else total += n;
                        }
                        if (trc == 0)
                            trc = feed_ids_progress_w(w->s, ids, total, w->mt ? NULL : w->lg,
                                                      w->sp, w->cs, w->abort_flag, w->q, w->tty);
                        free(ids);
                    } else {
                        lfm_sbuf tr_buf;
                        lfm_sbuf_init(&tr_buf);
                        for (int pi = 0; pi < n_pending; pi++)
                            lfm_format_tool_response(&tr_buf, w->fmt, pending[pi].tc.func_name,
                                                     pending_res[pi], pi, n_pending);
                        if (asst_start) lfm_sbuf_puts(&tr_buf, asst_start);
                        const char *seg = tr_buf.data;
                        trc = feed_prompt_progress_w(w->s, w->tk, &seg, 1, w->mt ? NULL : w->lg,
                                                     w->sp, w->cs, w->abort_flag, w->q, w->tty);
                        lfm_sbuf_free(&tr_buf);
                    }
                    total_pp_toks += lfm_session_pos(w->s) - pos_pp0;
                }
                int triggered_mid_rewind = 0;
                if (trc == 0 && w->mt) {
                    int cur_node = memtree_cur_node(w->mt);
                    const lfm_memtree_node *cn = memtree_get_node(w->mt, cur_node);
                    int is_pinned = (cn && cn->ckpt_name != NULL) ? 1 : 0;
                    memtree_attach_ckpt(w->mt, cur_node, lfm_ckpt_save(w->s), w->sp,
                                        w->cs->tok_hist_len, lfm_session_pos(w->s), is_pinned);
                    int next_node = memtree_push_child(w->mt);
                    if (next_node < 0) {
                        trc = -1;
                    } else if (w->memtree_max_ctx > 0 && !forced_compact_done &&
                               lfm_session_pos(w->s) >= w->memtree_max_ctx) {
                        forced_compact_done = 1;
                        triggered_mid_rewind = 1;
                        trc = worker_prefill_forced_rewind(w, 1, &total_pp_toks);
                    } else {
                        char marker[256];
                        memtree_format_marker(w->mt, next_node, NULL, NULL, marker, sizeof marker);
                        lfm_sbuf raw_mt;
                        lfm_sbuf_init(&raw_mt);
                        format_memtree_turn_only(w->fmt, marker, 1, &raw_mt);
                        if (raw_mt.len > 0) {
                            push_ev_memtree_marker(w->q, raw_mt.data, (int)raw_mt.len, 1);
                        }
                        lfm_sbuf_free(&raw_mt);
                        lfm_sbuf tr_buf;
                        lfm_sbuf_init(&tr_buf);
                        format_memtree_turn_prefix(w->fmt, w->think, marker, 1, &tr_buf);
                        if (tr_buf.len > 0) {
                            const char *seg = tr_buf.data;
                            int pos_pp0 = lfm_session_pos(w->s);
                            trc = feed_prompt_progress_w(w->s, w->tk, &seg, 1, w->lg, w->sp, w->cs,
                                                         w->abort_flag, w->q, 0);
                            total_pp_toks += lfm_session_pos(w->s) - pos_pp0;
                        }
                        lfm_sbuf_free(&tr_buf);
                    }
                }

                double t_pp_end = now();
                double pp_dt = t_pp_end - t_pp_start;
                double pp_speed = (pp_dt > 0.0) ? total_pp_toks / pp_dt : 0.0;

                for (int pi = 0; pi < (int)arrlen(pending_tcs); pi++) {
                    tool_call_free(&pending_tcs[pi]);
                }
                arrfree(pending_tcs);
                for (int pi = 0; pi < n_pending; pi++) {
                    tool_call_free(&pending[pi].tc);
                    free(pending[pi].raw_xml);
                    pending[pi].raw_xml = NULL;
                }
                for (int pi = 0; pi < (int)arrlen(pending_res); pi++) {
                    free(pending_res[pi]);
                }
                arrfree(pending_res);
                arrsetlen(pending, 0);
                n_pending = 0;

                if (trc == -3 || *w->abort_flag) {
                    lfm_ckpt_restore(w->s, pre_tool_ck);
                    lfm_ckpt_free(pre_tool_ck);
                    *w->sp = pre_tool_sp;
                    w->cs->tok_hist_len = pre_tool_hist_len;
                    aborted_mid_tool = 1;
                    break;
                }
                lfm_ckpt_free(pre_tool_ck);
                if (trc != 0) {
                    tool_prefill_err = trc;
                    break;
                }

                int resume_think = (!triggered_mid_rewind &&
                                    w->think && w->think_budget != 0 &&
                                    w->fmt->style != LFM_CHAT_INKLING2 &&
                                    w->fmt->style != LFM_CHAT_GEMMA4) ? 1 : 0;
                push_ev_tool_prefill_end(w->q, resume_think, total_pp_toks, pp_speed, lfm_session_pos(w->s));
                w_in_think = resume_think;
                think_tail_len = 0;
                think_tail[0] = 0;
                think_toks = 0;
                think_budget_wait = 0;
                think_utf8_tail_len = 0;
                ink.await_content = (!triggered_mid_rewind && w->fmt->style == LFM_CHAT_INKLING2) ? 1 : 0;
                ink.hdr_buf.len = 0;
                if (ink.hdr_buf.data) ink.hdr_buf.data[0] = 0;
                if (triggered_mid_rewind) {
                    const char *fp = memtree_forced_rewind_call_prefix(w->fmt->style);
                    in_tool_call = 1;
                    w_in_think = 0;
                    tc_buf.len = 0;
                    if (tc_buf.data) tc_buf.data[0] = 0;
                    lfm_sbuf_puts(&tc_buf, fp);
                    tc_raw_sent_len = tc_buf.len;
                    push_ev_tool_start(w->q, NULL, 0, tc_buf.data, (int)tc_buf.len, tc_buf.data, (int)tc_buf.len, gen);
                    t_last_tc_stream = now();
                }
                continue;
            }
            if (is_eos && ink.await_content && ink.hdr_buf.len > 0) {
                ink.await_content = 0;
                worker_emit_raw_text(w, ink.hdr_buf.data, (int)ink.hdr_buf.len, gen, in_tool_call, n_pending,
                                     lfm_session_pos(w->s), &w_in_think, think_tail, &think_tail_len,
                                     &think_toks, &think_budget_wait, think_utf8_tail, &think_utf8_tail_len,
                                     NULL, SPEC_SRC_NONE);
                ink.hdr_buf.len = 0;
                ink.hdr_buf.data[0] = 0;
            }
            gen++;
            hit_eos = 1;
            break;
        }

        char buf[256];
        int bl = chat_decode_tok(w->tk, w->fmt, tok, buf, sizeof buf);
        if (bl < 0) bl = 0;
        buf[bl] = 0;

        int just_started_tool = 0;
        if (w->has_tools && !in_tool_call) {
            const char *tc_in_buf = (w->fmt->tool_open && w->fmt->tool_open[0])
                                        ? strstr(buf, w->fmt->tool_open) : NULL;
            int is_tc_tok = (w->tc_start_tok >= 0 && tok == w->tc_start_tok) || tc_in_buf != NULL;
            if (is_tc_tok && w_in_think) {
                const char *th_close = (w->fmt->think_close && w->fmt->think_close[0])
                                           ? strstr(buf, w->fmt->think_close) : NULL;
                if (!(th_close && tc_in_buf && th_close < tc_in_buf)) {
                    is_tc_tok = 0;
                }
            }
            if (is_tc_tok) {
                in_tool_call = 1;
                just_started_tool = 1;
                tc_buf.len = 0;
                if (tc_buf.data) tc_buf.data[0] = 0;
                const char *pre_ptr = NULL;
                int pre_len = 0;
                if (tc_in_buf) {
                    size_t offset = (size_t)(tc_in_buf - buf);
                    if (offset > 0 && !ink.await_content) {
                        pre_ptr = buf;
                        pre_len = (int)offset;
                    }
                    if (bl > (int)offset) {
                        lfm_sbuf_append(&tc_buf, tc_in_buf, (size_t)(bl - (int)offset));
                    }
                } else {
                    lfm_sbuf_puts(&tc_buf, w->fmt->tool_open);
                }
                if (ink.await_content) {
                    ink.await_content = 0;
                    ink.hdr_buf.len = 0;
                    if (ink.hdr_buf.data) ink.hdr_buf.data[0] = 0;
                }
                w_in_think = 0;
                think_tail_len = 0;
                think_tail[0] = 0;
                push_ev_tool_start(w->q, pre_ptr, pre_len, tc_buf.data, (int)tc_buf.len, tc_buf.data, (int)tc_buf.len, gen);
                t_last_tc_stream = now();
                tc_raw_sent_len = tc_buf.len;
            }
        }

        int force_close_now = 0;
        if (in_tool_call) {
            if (!just_started_tool && !is_eos) {
                tc_buf_append_or_reset(&tc_buf, &tc_raw_sent_len, w->fmt, w->tc_start_tok, tok, buf, bl);
            }
            chat_push_token(w->cs, tok);

            int tool_ended = (is_eos || (w->tc_end_tok >= 0 && tok == w->tc_end_tok) ||
                              tc_buf_has_close(&tc_buf, w->fmt->tool_close, (size_t)bl));
            if (tool_ended || (!just_started_tool && !is_eos)) {
                double tn = now();
                if ((tool_ended && tc_buf.len > tc_raw_sent_len) ||
                    (!just_started_tool && !is_eos && (tool_ended || tn - t_last_tc_stream >= 0.05))) {
                    const char *delta_ptr = (tc_buf.data && tc_buf.len > tc_raw_sent_len)
                                            ? (tc_buf.data + tc_raw_sent_len) : NULL;
                    int delta_len = (tc_buf.len > tc_raw_sent_len)
                                    ? (int)(tc_buf.len - tc_raw_sent_len) : 0;
                    push_ev_tool_stream(w->q, tc_buf.data, (int)tc_buf.len,
                                        delta_ptr, delta_len, gen + 1, SPEC_SRC_NONE);
                    t_last_tc_stream = tn;
                    tc_raw_sent_len = tc_buf.len;
                }
            }
            if (tool_ended) {
                if (lfm_forward(w->s, &tok, 1, w->lg)) {
                    if (*w->abort_flag) aborted_mid_tool = 1;
                    break;
                }
                worker_finalize_tool_call(w->q, &tc_buf, &pending, &n_pending, &in_tool_call);
                continue;
            }
        } else {
            chat_push_token(w->cs, tok);
            worker_emit_text_tok(w, buf, bl, gen, in_tool_call, n_pending, lfm_session_pos(w->s),
                                 &w_in_think, think_tail, &think_tail_len,
                                 &think_toks, &think_budget_wait,
                                 think_utf8_tail, &think_utf8_tail_len,
                                 &force_close_now, &ink, SPEC_SRC_NONE);
        }

        if (force_close_now || (!w->ngram_on && !w->mtp_on && !(w->dspark_on && lfm_session_has_dspark(w->s))) || (!in_tool_call && n_pending > 0) || !w->spec_lg || !w->conv_snaps) {
            if (lfm_forward(w->s, &tok, 1, w->lg)) {
                if (in_tool_call && *w->abort_flag) aborted_mid_tool = 1;
                break;
            }
            if (force_close_now) {
                const char *tclose = think_force_close_str(w->fmt);
                push_ev_simple(w->q, CEV_THINK_FORCE_CLOSE);
                w_in_think = 0;
                think_toks = 0;
                think_budget_wait = 0;
                think_utf8_tail_len = 0;
                think_tail_len = 0;
                think_tail[0] = 0;
                if (feed_text(w->s, w->tk, tclose, w->lg, w->sp, w->cs) != 0) break;
            }
            continue;
        }

        int max_rem = w->ctx - 1 - lfm_session_pos(w->s);
        if (max_rem <= 0) {
            if (lfm_forward(w->s, &tok, 1, w->lg)) {
                if (in_tool_call && *w->abort_flag) aborted_mid_tool = 1;
                break;
            }
            continue;
        }

        int32_t drafts[16];
        int K = 0, used_mtp = 0;
        if (w->ngram_on) {
            K = lfm_prompt_lookup_draft(w->cs->tok_hist, w->cs->tok_hist_len, w->ngram, w->max_draft, drafts);
        }
        if (K <= 0 && w->dspark_on && lfm_session_has_dspark(w->s)) {
            int lim = w->max_mtp < max_rem ? w->max_mtp : max_rem;
            K = lfm_dspark_draft(w->s, tok, lim, drafts);
            if (K > 0) used_mtp = 1;
        }
        if (K <= 0 && w->mtp_on && lfm_session_has_mtp(w->s)) {
            int lim = w->max_mtp < max_rem ? w->max_mtp : max_rem;
            K = lfm_mtp_draft(w->s, tok, lim, w->mtp_p_min, drafts);
            if (K > 0) used_mtp = 1;
        }
        if (K > max_rem) K = max_rem;
        for (int k = 0; k < K; k++) {
            if (draft_hits_stop_or_tool(w->tk, drafts[k], w->has_tools, in_tool_call,
                                        w->tc_start_tok, w->tc_end_tok, w->tc_yield_tok, w->fmt)) {
                K = k;
                break;
            }
        }
        if (!in_tool_call && w_in_think && w->think_budget >= 0) {
            int rem = w->think_budget - think_toks - 1;
            if (rem <= 0) K = 0;
            else if (K > rem) K = rem;
        }
        if (K <= 0) {
            if (lfm_forward(w->s, &tok, 1, w->lg)) {
                if (in_tool_call && *w->abort_flag) aborted_mid_tool = 1;
                break;
            }
            continue;
        }

        int32_t batch[20];
        batch[0] = tok;
        for (int k = 0; k < K; k++) batch[k + 1] = drafts[k];
        int batch_n = K + 1;
        int pos_before = lfm_session_pos(w->s);

        if (lfm_forward_spec(w->s, batch, batch_n, w->spec_lg, w->conv_snaps)) {
            if (in_tool_call && *w->abort_flag) aborted_mid_tool = 1;
            break;
        }
        if (used_mtp) w->mtp_draft += K;
        else w->spec_draft += K;

        int accepted = 0, rolled_back = 0;
        for (int i = 0; i < K; i++) {
            float *cur_lg = w->spec_lg + (size_t)i * V;
            int32_t pred = lfm_sample(w->sp, cur_lg, V);
            if (pred == drafts[i]) {
                accepted++;
                if (used_mtp) w->mtp_accept++;
                else w->spec_accept++;
                gen++;
                chat_push_token(w->cs, pred);
                char dbuf[256];
                int dbl = chat_decode_tok(w->tk, w->fmt, pred, dbuf, sizeof dbuf);
                if (dbl < 0) dbl = 0;
                dbuf[dbl] = 0;
                spec_src_t tok_src = used_mtp ? SPEC_SRC_MTP : SPEC_SRC_NGRAM;
                if (in_tool_call) {
                    tc_buf_append_or_reset(&tc_buf, &tc_raw_sent_len, w->fmt, w->tc_start_tok, pred, dbuf, dbl);
                    int tool_ended_spec = (w->tc_end_tok >= 0 && pred == w->tc_end_tok) ||
                                          tc_buf_has_close(&tc_buf, w->fmt->tool_close, (size_t)dbl);
                    double tn = now();
                    if (tool_ended_spec || tn - t_last_tc_stream >= 0.05) {
                        const char *delta_ptr = (tc_buf.data && tc_buf.len > tc_raw_sent_len)
                                                ? (tc_buf.data + tc_raw_sent_len) : NULL;
                        int delta_len = (tc_buf.len > tc_raw_sent_len)
                                        ? (int)(tc_buf.len - tc_raw_sent_len) : 0;
                        push_ev_tool_stream(w->q, tc_buf.data, (int)tc_buf.len,
                                            delta_ptr, delta_len, gen + 1, tok_src);
                        t_last_tc_stream = tn;
                        tc_raw_sent_len = tc_buf.len;
                    }
                    if (tool_ended_spec) {
                        worker_finalize_tool_call(w->q, &tc_buf, &pending, &n_pending, &in_tool_call);
                        if (accepted < K) {
                            int last_idx = accepted;
                            lfm_session_rollback(w->s, pos_before + last_idx + 1,
                                                 w->conv_snaps + (size_t)last_idx * (w->conv_bytes / sizeof(float)));
                            lfm_mtp_on_accept(w->s, batch, last_idx + 1);
                            lfm_dspark_on_accept(w->s, last_idx + 1);
                            rolled_back = 1;
                            next_tok = lfm_sample(w->sp, w->spec_lg + (size_t)last_idx * V, V);
                            have_next_tok = 1;
                        }
                        break;
                    }
                } else {
                    if (accepted == 1 && !used_mtp) {
                        push_ev_ngram_match(w->q, w->ngram);
                    }
                    worker_emit_text_tok(w, dbuf, dbl, gen, in_tool_call, n_pending,
                                         pos_before + accepted + 1,
                                         &w_in_think, think_tail, &think_tail_len,
                                         &think_toks, &think_budget_wait,
                                         think_utf8_tail, &think_utf8_tail_len,
                                         NULL, &ink, tok_src);
                }
            } else {
                int last_idx = accepted;
                lfm_session_rollback(w->s, pos_before + last_idx + 1,
                                     w->conv_snaps + (size_t)last_idx * (w->conv_bytes / sizeof(float)));
                lfm_mtp_on_accept(w->s, batch, last_idx + 1);
                lfm_dspark_on_accept(w->s, last_idx + 1);
                rolled_back = 1;
                next_tok = pred;
                have_next_tok = 1;
                break;
            }
        }
        if (!rolled_back && accepted == K) {
            lfm_mtp_on_accept(w->s, batch, K + 1);
            lfm_dspark_on_accept(w->s, K + 1);
            next_tok = lfm_sample(w->sp, w->spec_lg + (size_t)K * V, V);
            have_next_tok = 1;
        }
        push_ev_stats(w->q, gen, w->spec_draft, w->spec_accept, w->mtp_draft, w->mtp_accept, lfm_session_pos(w->s));
    }

    lfm_sbuf_free(&ink.hdr_buf);
    for (int pi = 0; pi < n_pending; pi++) {
        tool_call_free(&pending[pi].tc);
        free(pending[pi].raw_xml);
    }

    lfm_session_set_abort(w->s, NULL);
    lfm_session_set_layer_cb(w->s, NULL, NULL);
    if (w->vis) lfm_vision_set_abort(w->vis, NULL);
    tools_set_abort(NULL);
    if (*w->abort_flag < 2) {
        feed_text(w->s, w->tk, w->fmt->turn_close, NULL, w->sp, w->cs);
    }
    if (w->mt && hit_eos && !aborted_mid_tool && tool_prefill_err == 0) {
        int cur = memtree_cur_node(w->mt);
        const lfm_memtree_node *cn = memtree_get_node(w->mt, cur);
        int is_pinned = (cn && cn->ckpt_name != NULL) ? 1 : 0;
        memtree_attach_ckpt(w->mt, cur, lfm_ckpt_save(w->s), w->sp,
                            w->cs->tok_hist_len, lfm_session_pos(w->s), is_pinned);
    }
    free(w->line);
    w->line = NULL;
    w->t2 = now();
    w->gen_toks = gen;
    w->hit_eos = hit_eos;
    w->final_ctx_pos = lfm_session_pos(w->s);

    if (tool_prefill_err != 0) w->outcome = TURN_OUTCOME_ERR_TOOL_PREFILL;
    else if (aborted_mid_tool || *w->abort_flag) w->outcome = TURN_OUTCOME_ABORTED_GEN;
    else w->outcome = TURN_OUTCOME_OK;

    push_ev_turn_done(w->q, w->outcome, tool_prefill_err, w->pp_toks, gen, hit_eos,
                      w->final_ctx_pos, w->t0, w->t1, w->t2);
    return NULL;
}

static void ui_raw_account_and_emit(chat_streamer *st, const char *s, int len,
                                    int tty, const char *sgr_prefix, const char *sgr_suffix) {
    if (!s || len <= 0) return;
    if (tty && sgr_prefix) fputs(sgr_prefix, stdout);
    for (int i = 0; i < len; i++) {
        unsigned char c = (unsigned char)s[i];
        if (c == '\n') {
            if (tty) {
                fputs("\033[0m\r\n\033[2K", stdout);
                if (sgr_prefix) fputs(sgr_prefix, stdout);
            } else {
                fputc('\n', stdout);
            }
            if (st) {
                if (st->lt) line_tracker_push(st->lt, st->col);
                st->total_lines++;
                st->conv_lines++;
                st->col = 0;
                st->at_line_start = 1;
            }
        } else {
            fputc(s[i], stdout);
            if (st) {
                if ((c & 0xc0) != 0x80) st->col++;
                st->at_line_start = 0;
            }
        }
    }
    if (tty && sgr_suffix) fputs(sgr_suffix, stdout);
}

static void ui_emit_raw_asst_continue(chat_streamer *st, const lfm_chat_fmt *fmt, int think, int tty) {
    if (!fmt) return;
    if (fmt->style == LFM_CHAT_GEMMA4) {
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
            if (pfx_len > 0) {
                ui_raw_account_and_emit(st, asst, pfx_len, tty, NULL, NULL);
            }
            ui_raw_account_and_emit(st, tp, (int)strlen(tp), tty, tty ? "\033[2m" : NULL, NULL);
            return;
        }
    }
    ui_raw_account_and_emit(st, asst, (int)strlen(asst), tty, NULL, NULL);
}

static void ui_emit_raw_tool_responses(chat_ui_turn_state *ui, const chat_ev_node *ev) {
    chat_renderer *r = &ui->cs->r;
    const lfm_chat_fmt *fmt = ui->fmt;
    if (ui->tty) streamer_clear_footer(&r->st);

    lfm_sbuf tr_buf;
    lfm_sbuf_init(&tr_buf);
    if (fmt->style == LFM_CHAT_INKLING2) {
        for (int pi = 0; pi < ev->n_tools; pi++) {
            lfm_sbuf_printf(&tr_buf, "<|message_tool|>%s<|content_text|>%s<|end_message|>",
                            ev->tools[pi].tc.func_name ? ev->tools[pi].tc.func_name : "",
                            ev->tools[pi].resp ? ev->tools[pi].resp : "");
        }
    } else {
        for (int pi = 0; pi < ev->n_tools; pi++) {
            lfm_format_tool_response(&tr_buf, fmt,
                                     ev->tools[pi].tc.func_name,
                                     ev->tools[pi].resp, pi, ev->n_tools);
        }
    }
    if (tr_buf.len > 0) {
        ui_raw_account_and_emit(&r->st, tr_buf.data, (int)tr_buf.len,
                                ui->tty, ui->tty ? "\033[2m" : NULL, ui->tty ? "\033[0m" : NULL);
    }
    lfm_sbuf_free(&tr_buf);

    if (!ev->a) {
        ui_emit_raw_asst_continue(&r->st, fmt, ui->think, ui->tty);
    }
    fflush(stdout);
}

static void ui_handle_event(chat_ui_turn_state *ui, const chat_ev_node *ev) {
    chat_renderer *r = &ui->cs->r;
    chat_log *log = &ui->cs->log;
    switch (ev->type) {
    case CEV_PP_PROGRESS:
        if (ev->ctx_pos > 0) ui->ui_ctx_pos = ev->ctx_pos;
        ui->pp_chunk_off = ev->chunk_off;
        ui->pp_chunk_n = ev->chunk_n;
        ui->lf.type = FOOTER_PP;
        ui->lf.u.pp.cur = ev->a;
        ui->lf.u.pp.total = ev->b;
        ui->lf.u.pp.t0 = ev->d0;
        ui->lf.u.pp.chunk_off = ev->chunk_off;
        ui->lf.u.pp.chunk_n = ev->chunk_n;
        ui->lf.u.pp.cur_layer = ev->cur_layer;
        ui->lf.u.pp.n_layers = ev->n_layers;
        ui->lf.u.pp.chunk_t0 = ev->chunk_t0;
        ui->lf.u.pp.est_tps = chat_estimate_pp_tps(ui->cs, ev->b, ui->ui_ctx_pos);
        ui->lf.u.pp.ctx_pos = ui->ui_ctx_pos;
        ui->lf.u.pp.max_ctx = ui->ctx;
        ui->lf.u.pp.drawn = 1;
        live_footer_render(&ui->lf, &r->st);
        break;
    case CEV_GEN_BEGIN: {
        ui->pp_toks = ev->a;
        ui->ui_ctx_pos = ev->ctx_pos;
        ui->t0 = ev->d0;
        ui->t1 = ev->d1;
        double pp_speed0 = (ui->t1 > ui->t0) ? (ui->pp_toks / (ui->t1 - ui->t0)) : 0.0;
        if (ui->tty && ui->lf.type == FOOTER_PP && ui->lf.u.pp.drawn) {
            streamer_clear_footer(&r->st);
        }
        int init_think = (ui->fmt->style == LFM_CHAT_GEMMA4 || ui->fmt->style == LFM_CHAT_INKLING2) ? 0 : ui->think;
        streamer_init_ex(&r->st, stdout, ui->tty, init_think, ui->raw,
                         ui->fmt->think_open, ui->fmt->think_close,
                         ui->pp_toks, pp_speed0, ui->ctx, ui_get_pos, &ui->ui_ctx_pos, ui->t1);
        r->st.disp_mode = r->mode;
        r->st.display_spec = r->display_spec;
        r->st.lt = &r->lines;
        r->st.conv_lines = r->conv_lines;
        r->st.on_think_finish_src_cb = on_log_think_finish_src;
        r->st.think_finish_user = log;
        if (ui->tty && !ui->raw) {
            r->st.on_text_src_cb = on_log_text_src_append;
            r->st.text_user = log;
        }
        ui->in_gen_phase = 1;
        ui->n_pending_tools = 0;
        ui->tok_lens_head = 0;
        ui->tok_lens_count = 0;
        ui->lf.type = FOOTER_GEN;
        memset(&ui->lf.u.gen, 0, sizeof ui->lf.u.gen);
        ui->lf.u.gen.pp_toks = ui->pp_toks;
        ui->lf.u.gen.pp_speed = pp_speed0;
        ui->lf.u.gen.t_start = ui->t1;
        ui->lf.u.gen.ctx_pos = ui->ui_ctx_pos;
        ui->lf.u.gen.max_ctx = ui->ctx;
        break;
    }
    case CEV_THINK_FORCE_CLOSE:
        if (ui->in_gen_phase) streamer_finish_think(&r->st);
        break;
    case CEV_TOKEN_TEXT:
        if (!ui->in_gen_phase) break;
        ui->ui_ctx_pos = ev->ctx_pos;
        ui->lf.type = FOOTER_GEN;
        ui->lf.u.gen.gen = ev->a + 1;
        ui->lf.u.gen.spec_draft = ev->spec_draft;
        ui->lf.u.gen.spec_accept = ev->spec_accept;
        ui->lf.u.gen.mtp_draft = ev->mtp_draft;
        ui->lf.u.gen.mtp_accept = ev->mtp_accept;
        ui->lf.u.gen.ctx_pos = ev->ctx_pos;
        r->st.gen = ev->a + 1;
        r->st.spec_draft = ev->spec_draft;
        r->st.spec_accept = ev->spec_accept;
        r->st.mtp_draft = ev->mtp_draft;
        r->st.mtp_accept = ev->mtp_accept;
        int prev_lines = r->st.total_lines;
        if (ui->tty) streamer_sync_begin(&r->st);
        chat_emit_token_text(&r->st, log, ev->text, ev->text_len, ev->b, ev->c, ev->spec_src);
        if (!ev->b && !(ui->n_pending_tools > 0 && is_all_whitespace(ev->text, ev->text_len))) {
            ui->lf.u.gen.on_cur_line = 0;
            if (ev->text_len > 0) {
                ui->tok_lens[ui->tok_lens_head] = ev->text_len;
                ui->tok_lens_head = (ui->tok_lens_head + 1) & 15;
                if (ui->tok_lens_count < 16) ui->tok_lens_count++;
            }
        }
        if (ui->tty) {
            double tn = now();
            if (ev->a == 0 || r->st.total_lines != prev_lines || tn - r->st.t_last_stat >= 0.08) {
                live_footer_render(&ui->lf, &r->st);
            }
            streamer_sync_end(&r->st);
        }
        break;
    case CEV_NGRAM_MATCH: {
        if (!ui->in_gen_phase) break;
        int n = ev->a < ui->tok_lens_count ? ev->a : ui->tok_lens_count;
        if (n > 16) n = 16;
        int match_bytes = 0;
        for (int k = 0; k < n; k++) {
            match_bytes += ui->tok_lens[(ui->tok_lens_head - 1 - k + 16) & 15];
        }
        if (match_bytes > 0) {
            if (r->st.in_think) {
                streamer_mark_recent_src(&r->st, match_bytes, SPEC_SRC_NGRAM_MATCH);
            } else {
                log_mark_recent_src(log, match_bytes, SPEC_SRC_NGRAM_MATCH);
                streamer_mark_recent_src(&r->st, match_bytes, SPEC_SRC_NGRAM_MATCH);
                if (ui->tty) live_footer_render(&ui->lf, &r->st);
            }
        }
        break;
    }
    case CEV_STATS_TICK:
        if (!ui->in_gen_phase) break;
        ui->ui_ctx_pos = ev->ctx_pos;
        if (ui->lf.type == FOOTER_GEN) {
            ui->lf.u.gen.gen = ev->a;
            ui->lf.u.gen.spec_draft = ev->spec_draft;
            ui->lf.u.gen.spec_accept = ev->spec_accept;
            ui->lf.u.gen.mtp_draft = ev->mtp_draft;
            ui->lf.u.gen.mtp_accept = ev->mtp_accept;
            ui->lf.u.gen.ctx_pos = ev->ctx_pos;
        }
        r->st.gen = ev->a;
        r->st.spec_draft = ev->spec_draft;
        r->st.spec_accept = ev->spec_accept;
        r->st.mtp_draft = ev->mtp_draft;
        r->st.mtp_accept = ev->mtp_accept;
        if (ui->tty && ui->lf.type == FOOTER_GEN) {
            double tn = now();
            if (tn - r->st.t_last_stat >= 0.08) {
                live_footer_render(&ui->lf, &r->st);
            }
        }
        break;
    case CEV_TOOL_START: {
        if (!ui->in_gen_phase) break;
        ui->in_tool_call = 1;
        r->st.gen = ev->a + 1;
        if (ui->lf.type == FOOTER_GEN) {
            ui->lf.u.gen.gen = ev->a + 1;
        }
        if (ev->b == 1 && ev->text2 && ev->text2_len > 0 && !r->st.in_think) {
            if (!(r->st.just_finished_think && is_all_whitespace(ev->text2, ev->text2_len))) {
                if (!r->st.on_text_cb && !r->st.on_text_src_cb) log_add_text(log, ev->text2, ev->text2_len);
                streamer_write(&r->st, ev->text2, ev->text2_len);
            }
        }
        if (r->st.in_think) {
            if (r->st.raw && ui->tty) streamer_clear_footer(&r->st);
            streamer_finish_think(&r->st);
        }
        streamer_on_tool_call_start(&r->st);
        chat_block *tb = log_add_tool(log, 1);
        if (!r->st.raw && ui->tty) {
            ui->lf.u.gen.on_cur_line = 1;
            if (tb) {
                streamer_sync_begin(&r->st);
                tool_renderer_init(&tb->u.tool.tr, &r->st);
                tb->u.tool.tr.in_flight = 1;
                if (ev->text && ev->text_len > 0) {
                    tool_renderer_update_stream(&tb->u.tool.tr, ev->text);
                }
                if (ui->lf.type == FOOTER_GEN) {
                    live_footer_render(&ui->lf, &r->st);
                }
                ui->t_last_tool_render = now();
                streamer_sync_end(&r->st);
            }
        } else {
            streamer_write_raw_tool(&r->st, ev->text, ev->text_len, SPEC_SRC_NONE);
            if (ui->tty && ui->lf.type == FOOTER_GEN) {
                live_footer_render(&ui->lf, &r->st);
            }
        }
        break;
    }
    case CEV_TOOL_STREAM: {
        if (!ui->in_gen_phase) break;
        if (ev->a > 0) {
            r->st.gen = ev->a;
            if (ui->lf.type == FOOTER_GEN) {
                ui->lf.u.gen.gen = ev->a;
            }
        }
        chat_block *tb = chat_log_active_tool(log);
        if (!r->st.raw && ui->tty) {
            if (tb && ev->text) {
                double tn = now();
                if (tn - ui->t_last_tool_render >= 0.08) {
                    streamer_sync_begin(&r->st);
                    tool_renderer_update_stream(&tb->u.tool.tr, ev->text);
                    if (ui->lf.type == FOOTER_GEN) {
                        live_footer_render(&ui->lf, &r->st);
                    }
                    streamer_sync_end(&r->st);
                    ui->t_last_tool_render = tn;
                }
            }
        } else {
            streamer_write_raw_tool(&r->st, ev->text2, ev->text2_len, ev->spec_src);
            if (ui->tty && ui->lf.type == FOOTER_GEN) {
                live_footer_render(&ui->lf, &r->st);
            }
        }
        break;
    }
    case CEV_TOOL_DONE: {
        if (!ui->in_gen_phase) break;
        ui->in_tool_call = 0;
        ui->t_last_tool_render = 0.0;
        chat_block *tb = chat_log_active_tool(log);
        if (ev->a && tb) {
            tool_call_copy(&tb->u.tool.tc, &ev->tc);
            tool_call_copy(&tb->u.tool.tr.tc, &ev->tc);
            if (!r->st.raw && ui->tty) {
                streamer_sync_begin(&r->st);
                int tlines = tool_renderer_render(&tb->u.tool.tr);
                r->st.total_lines += tlines;
                r->st.conv_lines += tlines;
                for (int k = 0; k < tlines; k++) {
                    line_tracker_push(&r->lines, r->cols > 4 ? r->cols / 2 : 40);
                }
                tb->u.tool.tr.rendered_lines = 0;
                if (ui->lf.type == FOOTER_GEN) {
                    live_footer_render(&ui->lf, &r->st);
                }
                streamer_sync_end(&r->st);
            }
            ui->n_pending_tools++;
        } else {
            if (tb && !r->st.raw && ui->tty) {
                tool_renderer_finish(&tb->u.tool.tr);
            }
            if (tb && log->n_blocks > 0) {
                chat_block_free(&log->blocks[--log->n_blocks]);
            }
        }
        break;
    }
    case CEV_TOOL_PREFILL_BEGIN: {
        if (!ui->in_gen_phase) break;
        int matched = 0;
        for (int i = log->n_blocks - 1; i >= ui->turn_block0 && matched < ev->n_tools; i--) {
            if (log->blocks[i].type == BLK_TOOL && log->blocks[i].u.tool.in_flight) {
                int pi = ev->n_tools - 1 - matched;
                tool_call_copy(&log->blocks[i].u.tool.tc, &ev->tools[pi].tc);
                tool_call_copy(&log->blocks[i].u.tool.tr.tc, &ev->tools[pi].tc);
                free(log->blocks[i].u.tool.resp);
                log->blocks[i].u.tool.resp = ev->tools[pi].resp ? strdup(ev->tools[pi].resp) : NULL;
                log->blocks[i].u.tool.in_flight = 0;
                matched++;
            }
        }
        ui->n_pending_tools = 0;
        ui->lf.type = FOOTER_NONE;
        memset(&ui->lf.u.pp, 0, sizeof ui->lf.u.pp);
        if (ui->tool_pause_t0 <= 0.0) ui->tool_pause_t0 = now();
        if (ui->tty && !ui->raw) {
            chat_renderer_redraw(ui->cs, ui);
        } else if (r->st.raw || !ui->tty) {
            ui_emit_raw_tool_responses(ui, ev);
        }
        break;
    }
    case CEV_TOOL_PREFILL_END:
        if (!ui->in_gen_phase) break;
        ui->ui_ctx_pos = ev->ctx_pos;
        if (ui->tool_pause_t0 > 0.0) {
            ui->lf.u.gen.t_start += (now() - ui->tool_pause_t0);
            ui->tool_pause_t0 = 0.0;
        }
        ui->lf.type = FOOTER_GEN;
        ui->lf.u.gen.on_cur_line = 0;
        ui->lf.u.gen.pp_toks = ev->b;
        ui->lf.u.gen.pp_speed = ev->d0;
        ui->lf.u.gen.ctx_pos = ev->ctx_pos;
        r->st.t_start = ui->lf.u.gen.t_start;
        r->st.ctx = ui->lf.u.gen.max_ctx;
        streamer_on_tool_call_end(&r->st, ev->a, ev->b, ev->d0);
        break;
    case CEV_MEMTREE_REWIND: {
        if (!ui->in_gen_phase) break;
        for (int i = log->n_blocks - 1; i >= ui->turn_block0; i--) {
            if (log->blocks[i].type == BLK_TOOL && log->blocks[i].u.tool.in_flight) {
                log->blocks[i].u.tool.in_flight = 0;
                if (!log->blocks[i].u.tool.resp) {
                    log->blocks[i].u.tool.resp = strdup("[rewound]");
                }
                break;
            }
        }
        ui->n_pending_tools = 0;
        ui->lf.type = FOOTER_NONE;
        memset(&ui->lf.u.pp, 0, sizeof ui->lf.u.pp);
        if (ui->tool_pause_t0 <= 0.0) ui->tool_pause_t0 = now();
        if (ev->text && *ev->text) {
            log_add_notice(log, ev->text, 2);
            if (ui->tty && !ui->raw) {
                chat_renderer_redraw(ui->cs, ui);
            } else {
                if (ui->tty) streamer_clear_footer(&r->st);
                ui_raw_account_and_emit(&r->st, ev->text, ev->text_len,
                                        ui->tty, ui->tty ? "\033[35m" : NULL, ui->tty ? "\033[0m" : NULL);
                ui_raw_account_and_emit(&r->st, "\n", 1, ui->tty, NULL, NULL);
                if (ev->text2 && ev->text2_len > 0) {
                    ui_raw_account_and_emit(&r->st, ev->text2, ev->text2_len,
                                            ui->tty, ui->tty ? "\033[35m" : NULL, ui->tty ? "\033[0m" : NULL);
                    ui_emit_raw_asst_continue(&r->st, ui->fmt, ui->think, ui->tty);
                }
                fflush(stdout);
            }
        }
        break;
    }
    case CEV_MEMTREE_MARKER: {
        if ((ui->raw || !ui->tty) && ev->text && ev->text_len > 0) {
            if (ui->tty && ui->lf.type == FOOTER_PP && ui->lf.u.pp.drawn) {
                streamer_clear_footer(&r->st);
                ui->lf.u.pp.drawn = 0;
            }
            ui_raw_account_and_emit(&r->st, ev->text, ev->text_len,
                                    ui->tty, ui->tty ? "\033[35m" : NULL, ui->tty ? "\033[0m" : NULL);
            if (ev->a) {
                ui_emit_raw_asst_continue(&r->st, ui->fmt, ui->think, ui->tty);
            }
            fflush(stdout);
        }
        break;
    }
    case CEV_TURN_DONE:
        ui->worker_done = 1;
        break;
    }
}

typedef struct {
    lfm_ckpt *ck;
    int tok_hist_len;
    int mt_node;
    char ink_effort_val[16];
} chat_ckpt_entry;

typedef struct {
    pthread_t thr;
    chat_turn_worker_args wargs;
    chat_ev_q evq;
    int ev_pipe[2];
    volatile sig_atomic_t abort_flag;
    int n_staged_copy;
    int turn_start_idx;
    int keep_turn;
} active_turn_t;

static void join_pending_turn(active_turn_t **pt, lfm_session *s, chat_state *cs,
                              int *n_staged, chat_ckpt_entry **history, int *n_hist,
                              int *cap_hist, int keep_turn) {
    if (!pt || !*pt) return;
    active_turn_t *t = *pt;
    t->abort_flag = 1;
    pthread_join(t->thr, NULL);
    lfm_session_set_abort(s, &g_stop);
    chat_ev_node *rem = chat_ev_q_pop_all(&t->evq);
    while (rem) {
        chat_ev_node *nxt = rem->next;
        chat_ev_node_free(rem);
        rem = nxt;
    }
    chat_ev_q_destroy(&t->evq);
    close(t->ev_pipe[0]);
    close(t->ev_pipe[1]);
    *n_staged = t->n_staged_copy;
    if (t->wargs.outcome != TURN_OUTCOME_ABORTED_PREFILL &&
        t->wargs.outcome != TURN_OUTCOME_ERR_PREFILL) {
        if (keep_turn && t->keep_turn) {
            chat_log_push_turn(&cs->log, t->turn_start_idx);
            if (t->wargs.ink_effort_target[0]) {
                snprintf(cs->active_ink_effort_val, sizeof cs->active_ink_effort_val,
                         "%s", t->wargs.ink_effort_target);
            }
            LFM_DA_RESERVE(*history, *cap_hist, *n_hist + 1);
            if (*n_hist < *cap_hist && *history) {
                (*history)[*n_hist].tok_hist_len = t->wargs.pre_turn_hist_len;
                (*history)[*n_hist].mt_node = t->wargs.pre_turn_mt_node;
                snprintf((*history)[*n_hist].ink_effort_val, sizeof (*history)[*n_hist].ink_effort_val,
                         "%s", t->wargs.ink_effort_before);
                (*history)[(*n_hist)++].ck = t->wargs.turn_ck;
            } else {
                lfm_ckpt_free(t->wargs.turn_ck);
            }
        } else {
            if (t->wargs.mt && t->wargs.pre_turn_mt_node >= 0) {
                memtree_truncate_after(t->wargs.mt, t->wargs.pre_turn_mt_node);
            }
            if (t->wargs.turn_ck) {
                lfm_ckpt_restore(s, t->wargs.turn_ck);
                *t->wargs.sp = t->wargs.pre_turn_sp;
                cs->tok_hist_len = t->wargs.pre_turn_hist_len;
                lfm_ckpt_free(t->wargs.turn_ck);
            }
        }
    } else {
        if (t->wargs.mt && t->wargs.pre_turn_mt_node >= 0) {
            memtree_truncate_after(t->wargs.mt, t->wargs.pre_turn_mt_node);
        }
        if (t->wargs.turn_ck) {
            lfm_ckpt_free(t->wargs.turn_ck);
        }
    }
    free(t);
    *pt = NULL;
}

void chat_load_bar_init(chat_load_bar *lb, const char *model_path, int enabled) {
    if (!lb) return;
    memset(lb, 0, sizeof *lb);
    lb->enabled = enabled ? 1 : 0;
    lb->last_pct = -1;
    lb->t0 = now();
    const char *base = model_path ? strrchr(model_path, '/') : NULL;
    const char *name = (base && base[1]) ? (base + 1) : (model_path ? model_path : "model");
    snprintf(lb->model_name, sizeof lb->model_name, "%s", name);
}

void chat_load_bar_update_ex(chat_load_bar *lb, double base_pct, double span_pct,
                             int cur_step, int total_steps, const char *label) {
    if (!lb || !lb->enabled) return;
    if (base_pct < 0.0) base_pct = 0.0;
    if (base_pct > 100.0) base_pct = 100.0;
    if (span_pct < 0.0) span_pct = 0.0;
    double step_frac = 0.0;
    if (total_steps > 0) {
        step_frac = (double)cur_step / (double)total_steps;
        if (step_frac < 0.0) step_frac = 0.0;
        if (step_frac > 1.0) step_frac = 1.0;
    }
    double cur_frac = (base_pct + span_pct * step_frac) / 100.0;
    if (cur_frac < 0.0) cur_frac = 0.0;
    if (cur_frac > 1.0) cur_frac = 1.0;
    if (cur_frac < lb->last_frac) cur_frac = lb->last_frac;

    int pct = (int)(cur_frac * 100.0 + 0.5);
    if (pct < 0) pct = 0;
    if (pct > 100) pct = 100;
    if (pct < lb->last_pct) pct = lb->last_pct;

    const char *lbl = (label && *label) ? label : "loading";
    double tn = now();
    int stage_changed = (strncmp(lb->last_label, lbl, 6) != 0);
    if (pct != 100 && !stage_changed && lb->t_last > 0.0 && (tn - lb->t_last) < 0.04) return;

    double elapsed = tn - lb->t0;
    char prefix[160];
    char suffix[160];
    snprintf(prefix, sizeof prefix, "[loading %s ", lb->model_name);
    snprintf(suffix, sizeof suffix, " %3d%%  %s  %.1fs]", pct, lbl, elapsed);
    int bar_width = 20;
    int term_cols = streamer_get_terminal_cols();
    if (term_cols > 0) {
        int prefix_cols = utf8_visible_cols(prefix, (int)strlen(prefix));
        int suf_cols = utf8_visible_cols(suffix, (int)strlen(suffix));
        int avail = term_cols - prefix_cols - suf_cols - 1;
        if (avail < bar_width) {
            bar_width = (avail > 0) ? avail : 0;
        }
    }
    char bar[128];
    if (bar_width <= 0) {
        bar[0] = 0;
    } else if (span_pct > 0.0 && total_steps > 0) {
        double active_end = base_pct + span_pct;
        if (active_end > 100.0) active_end = 100.0;
        int lv = (cur_step * 8) / total_steps;
        streamer_format_vbar(bar, sizeof bar, bar_width, base_pct / 100.0, active_end / 100.0, lv);
    } else {
        streamer_format_vbar_smooth(bar, sizeof bar, bar_width, cur_frac);
    }
    const char *bar_bg = streamer_vbar_bg(streamer_detect_light_theme());

    fprintf(stdout, "\r\033[2K\033[2m%s%s%s\033[49m%s\033[0m"
                    "\033]0;lfmolith chat [loading %d%%]\007",
            prefix, bar_bg, bar, suffix, pct);
    fflush(stdout);
    lb->last_pct = pct;
    lb->last_frac = cur_frac;
    lb->t_last = tn;
    snprintf(lb->last_label, sizeof lb->last_label, "%s", lbl);
}

void chat_load_bar_update(chat_load_bar *lb, int pct, const char *label) {
    chat_load_bar_update_ex(lb, (double)pct, 0.0, 0, 0, label);
}

void chat_load_bar_clear(chat_load_bar *lb) {
    if (!lb || !lb->enabled) return;
    fputs("\r\033[2K\033]0;lfmolith chat\007", stdout);
    fflush(stdout);
    lb->enabled = 0;
}

void chat_load_model_cb(void *user, const char *stage, size_t cur, size_t total) {
    chat_load_bar *lb = (chat_load_bar *)user;
    if (!lb || !lb->enabled || !stage) return;
    double frac = (total > 0) ? ((double)cur / (double)total) : 1.0;
    if (frac < 0.0) frac = 0.0;
    if (frac > 1.0) frac = 1.0;
    if (!strcmp(stage, "gguf")) {
        chat_load_bar_update_ex(lb, frac * 6.0, 0.0, 0, 0, "reading gguf");
    } else if (!strcmp(stage, "alloc")) {
        chat_load_bar_update_ex(lb, 6.0 + frac * 6.0, 0.0, 0, 0, "allocating slabs");
    } else if (!strcmp(stage, "repack")) {
        char lbl[64];
        if (total > 1) snprintf(lbl, sizeof lbl, "repacking weights %zu/%zu", cur, total);
        else           snprintf(lbl, sizeof lbl, "repacking weights");
        chat_load_bar_update_ex(lb, 12.0 + frac * 48.0, 0.0, 0, 0, lbl);
    } else if (!strcmp(stage, "vectors")) {
        chat_load_bar_update_ex(lb, 60.0 + frac * 4.0, 0.0, 0, 0, "copying vectors");
    }
}

typedef struct {
    chat_load_bar *lb;
    int prev_layer;
    int chunks_done;
    int n_chunks;
} chat_load_sys_state;

static void chat_load_sys_cb(void *user, int cur_layer, int n_layers) {
    chat_load_sys_state *st = (chat_load_sys_state *)user;
    if (!st || !st->lb || !st->lb->enabled || n_layers <= 0) return;
    if (cur_layer <= st->prev_layer && st->prev_layer > 0) st->chunks_done++;
    st->prev_layer = cur_layer;
    int n_chunks = (st->n_chunks > 0) ? st->n_chunks : 1;
    double span = 20.0 / (double)n_chunks;
    double base = 80.0 + (double)st->chunks_done * span;
    if (base > 100.0) base = 100.0;
    if (base + span > 100.0) span = 100.0 - base;
    char lbl[32];
    snprintf(lbl, sizeof lbl, "sys prompt %d/%d", cur_layer, n_layers);
    chat_load_bar_update_ex(st->lb, base, span, cur_layer, n_layers, lbl);
}

static void chat_sync_spec_windows(const lfm_model *m, const lfm_session *s, const opts *o,
                                   chat_state *cs, int *max_mtp_out, int *ngram_out,
                                   int *max_draft_out, int *max_verify_out) {
    int max_mtp = cs->dspark ? (o->dspark_draft > 0 ? o->dspark_draft : lfm_dspark_default_draft(s))
                             : (cs->mtp ? (o->mtp_draft > 0 ? o->mtp_draft : lfm_mtp_default_draft(m)) : 0);
    if (cs->dspark && cs->mtp) {
        int md = o->mtp_draft > 0 ? o->mtp_draft : lfm_mtp_default_draft(m);
        if (md > max_mtp) max_mtp = md;
    }
    if (max_mtp > 15) max_mtp = 15;
    int ngram = 0, max_draft = 0;
    lfm_resolve_spec_windows(max_mtp, o->ngram_n, o->ngram_draft, &ngram, &max_draft);
    int max_verify = max_draft > max_mtp ? max_draft : max_mtp;
    float pmin = o->mtp_p_min >= 0.0f ? o->mtp_p_min : lfm_mtp_auto_p_min(max_mtp);
    cs->r.ngram_n = ngram;
    cs->r.ngram_draft = max_draft;
    cs->r.mtp_draft = max_mtp;
    cs->r.mtp_p_min = pmin;
    *max_mtp_out = max_mtp;
    *ngram_out = ngram;
    *max_draft_out = max_draft;
    *max_verify_out = max_verify;
}

int cmd_chat(lfm_model *m, const opts *o, chat_load_bar *lb) {
    chat_load_bar_update(lb, 66, "tokenizer");
    lfm_tok *tk = lfm_tok_new(&m->gguf);
    if (!tk) {
        chat_load_bar_clear(lb);
        fprintf(stderr, "model has no BPE tokenizer in GGUF metadata\n");
        return 1;
    }
    int ctx, topk, penalty_last_n;
    float temp, topp, minp, repeat_penalty;
    opts_resolve_sampling(m, o, 0.1f, &ctx, &temp, &topk, &topp, &minp, &repeat_penalty, &penalty_last_n);
    int think = o->think;
    int raw = o->raw;
    const int V = m->cfg.n_vocab;

    chat_load_bar_update(lb, 70, "engine & gpu");
    lfm_engine *e = lfm_engine_new(m, o->threads, o->batch, o->pin);
    lfm_engine_set_fp16(e, o->fp16);
    lfm_engine_set_act_f16(e, o->act_f16);
    lfm_engine_set_act_f32(e, o->act_f32);
    lfm_engine_set_kv_f16(e, o->kv_f16);
    if (o->gpu >= 0) lfm_engine_set_gpu(e, o->gpu);
    lfm_engine_set_gpu_min_n(e, o->gpu_min_n);
    lfm_engine_set_gpu_head(e, o->gpu_head);
    chat_load_bar_update(lb, 75, "session cache");
    lfm_session *s = e ? lfm_session_new(e, ctx) : NULL;
    float *lg = malloc(sizeof(float) * (size_t)V);
    if (!s || !lg) {
        chat_load_bar_clear(lb);
        fprintf(stderr, "out of memory\n");
        return 1;
    }
    lfm_dspark_model *dspark_m = NULL;
    int dspark_on = o->dspark;
    if (dspark_on) chat_load_bar_update(lb, 77, "dspark drafter");
    if (init_dspark_for_session(m, s, o, &dspark_m, &dspark_on, o->dspark_explicit) < 0) {
        chat_load_bar_clear(lb);
        free(lg); lfm_session_free(s); lfm_engine_free(e); lfm_tok_free(tk);
        return 1;
    }
    int mtp_on = (!dspark_on || o->mtp_explicit) ? o->mtp : 0;
    if (mtp_on) chat_load_bar_update(lb, 78, "mtp head");
    if (init_mtp_for_session(m, s, o, &mtp_on, o->mtp_explicit) < 0) {
        chat_load_bar_clear(lb);
        lfm_dspark_free(dspark_m);
        free(lg); lfm_session_free(s); lfm_engine_free(e); lfm_tok_free(tk);
        return 1;
    }
    char mm_buf[1024] = { 0 };
    const char *mm_path = resolve_mmproj(o, mm_buf, sizeof mm_buf);
    if (mm_path) chat_load_bar_update(lb, 79, "vision encoder");
    lfm_vision *vis = mm_path ? lfm_vision_open(mm_path, o->threads) : NULL;
    if (mm_path && !vis && o->mmproj) {
        if (lb && lb->enabled) { fputs("\r\033[2K", stdout); fflush(stdout); }
        fprintf(stderr, "warning: failed to load mmproj '%s'\n", mm_path);
    }
    if (vis) lfm_vision_set_max_size(vis, o->image_max_size);
    g_chat_has_vision = (vis != NULL);
    staged_img_t staged_imgs[16];
    int n_staged = 0;
    for (int ii = 0; ii < o->n_images; ii++) {
        char imsg[256];
        if (stage_image_file(vis, o->images[ii], staged_imgs, &n_staged, imsg, sizeof imsg, NULL) != 0)
            fprintf(stderr, "%s\n", imsg);
    }
    lfm_sampler sp;
    lfm_sampler_init(&sp, temp, topk, topp, minp, repeat_penalty, penalty_last_n, o->seed);

    int tty = isatty(STDIN_FILENO);
    make_nonblock_pipe(g_sig_pipe);
    struct sigaction sa = { 0 }; sa.sa_handler = on_sigint; sigaction(SIGINT, &sa, NULL);
    lfm_session_set_abort(s, &g_stop);

    chat_state cs;
    memset(&cs, 0, sizeof cs);
    cs.m = m;
    cs.e = e;
    cs.pp_speed_scale = 1.0;
    cs.r.mode = DISPLAY_MODE_STANDARD;
    if (o->display) {
        display_mode_parse(o->display, &cs.r.mode);
    }
    cs.r.tty = tty;
    cs.r.raw = raw;
    cs.r.display_spec = o->display_spec;
    cs.r.think = think;
    cs.ngram = o->ngram;
    cs.mtp = mtp_on;
    cs.dspark = dspark_on;
    cs.r.ngram = cs.ngram;
    cs.r.mtp = cs.mtp;
    cs.r.dspark = cs.dspark;
    cs.r.is_light = streamer_detect_light_theme();
    cs.r.theme_override = -1;
    cs.r.sync_output = tty ? streamer_detect_sync_output() : 0;
    cs.r.cols = streamer_get_terminal_cols();
    g_chat_ctx = &cs;
    atexit(chat_term_restore);

    chat_ckpt_entry *history = NULL;
    int n_hist = 0, cap_hist = 0;

    int max_mtp = dspark_on ? (o->dspark_draft > 0 ? o->dspark_draft : lfm_dspark_default_draft(s))
                          : (mtp_on ? (o->mtp_draft > 0 ? o->mtp_draft : lfm_mtp_default_draft(m)) : 0);
    if (dspark_on && mtp_on) {
        int md = o->mtp_draft > 0 ? o->mtp_draft : lfm_mtp_default_draft(m);
        if (md > max_mtp) max_mtp = md;
    }
    if (max_mtp > 15) max_mtp = 15;
    int ngram = 0, max_draft = 0;
    lfm_resolve_spec_windows(max_mtp, o->ngram_n, o->ngram_draft, &ngram, &max_draft);
    int max_verify = max_draft > max_mtp ? max_draft : max_mtp;
    float mtp_p_min_val = o->mtp_p_min >= 0.0f ? o->mtp_p_min : lfm_mtp_auto_p_min(max_mtp);
    cs.r.ngram_n = ngram;
    cs.r.ngram_draft = max_draft;
    cs.r.mtp_draft = max_mtp;
    cs.r.mtp_p_min = mtp_p_min_val;
    size_t conv_bytes = 0;
    float *spec_lg = NULL;
    float *conv_snaps = NULL;
    int spec_alloc_slots = 0;
    if (cs.ngram || cs.mtp || cs.dspark) {
        ensure_spec_bufs(s, V, max_verify + 1, &spec_lg, &conv_snaps, &conv_bytes, &spec_alloc_slots);
    }

    lfm_chat_fmt fmt;
    tools_get_chat_fmt(model_chat_style(m), &fmt);
    cs.r.fmt = &fmt;

    int has_mtp_avail = model_has_mtp_available(m, o);
    int has_dspark_avail = model_has_dspark_available(m, o);
    int tools_flags = o->tools_flags;
    int has_tools = (tools_flags != 0);
    if (has_tools) tools_set_flags(tools_flags);
    lfm_memtree *mt = (tools_flags & LFM_TOOLS_MEMTREE) ? memtree_new() : NULL;
    if (mt) tools_set_memtree(mt);
    cs.r.has_tools = tools_flags;
    cs.r.memtree_mode = o->memtree_mode;
    cs.r.memtree_max_ctx = o->memtree_max_ctx;
    cs.r.has_mtp_avail = has_mtp_avail;
    cs.r.has_dspark_avail = has_dspark_avail;
    cs.r.has_vision = (vis != NULL);
    g_chat_has_mtp = has_mtp_avail;
    g_chat_has_dspark = has_dspark_avail;
    g_chat_has_effort = (fmt.style == LFM_CHAT_INKLING2) ? 1 : (fmt.style == LFM_CHAT_QWEN4) ? 2 : 0;

    lfm_think_cfg think_cfg;
    lfm_think_init(&think_cfg, fmt.style, o->think, o->think_effort, o->think_budget);
    think = think_cfg.enabled;
    cs.r.think = think;
    cs.r.think_cfg = think_cfg;
    if (tty && o->think_effort && *o->think_effort) {
        lfm_think_cfg check_tmp = think_cfg;
        char wmsg[192] = { 0 };
        if (lfm_think_parse_arg(&check_tmp, fmt.style, o->think_effort, wmsg, sizeof wmsg) != 0 && *wmsg) {
            if (lb && lb->enabled) { fputs("\r\033[2K", stdout); fflush(stdout); }
            fprintf(stderr, "note: %s\n", wmsg);
        }
    }

    int32_t bos = lfm_tok_add_bos(tk) ? lfm_tok_bos(tk) : -1;
    lfm_ckpt *pre_effort_ckpt = NULL;
    lfm_sampler pre_effort_sp = sp;
    int pre_effort_hist_len = 0;
    char base_effort_val[16] = { 0 };
    char active_qwen4_effort[16] = { 0 };

    if (fmt.style == LFM_CHAT_INKLING2) {
        int32_t *pre_ids = NULL;
        int n_pre = 0, cap_pre = 0;
        if (bos >= 0) {
            cap_pre = 512;
            pre_ids = malloc(sizeof(int32_t) * (size_t)cap_pre);
            if (pre_ids) pre_ids[n_pre++] = bos;
        }
        if (has_tools) {
            append_encoded_text(tk, "<|message_system|>tool_declare<|content_xml|>", &pre_ids, &n_pre, &cap_pre);
            append_encoded_text(tk, tools_schema_for_style(fmt.style, tools_flags), &pre_ids, &n_pre, &cap_pre);
            append_encoded_text(tk, "<|end_message|>", &pre_ids, &n_pre, &cap_pre);
            const char *path_guide = tools_file_path_guide(tools_flags);
            if (path_guide) {
                append_encoded_text(tk, "<|message_system|><|content_text|>", &pre_ids, &n_pre, &cap_pre);
                append_encoded_text(tk, path_guide, &pre_ids, &n_pre, &cap_pre);
                append_encoded_text(tk, "<|end_message|>", &pre_ids, &n_pre, &cap_pre);
            }
            if (tools_flags & LFM_TOOLS_MEMTREE) {
                append_encoded_text(tk, "<|message_system|><|content_text|>", &pre_ids, &n_pre, &cap_pre);
                append_encoded_text(tk, tools_memtree_sys_guide_for(o->memtree_mode), &pre_ids, &n_pre, &cap_pre);
                append_encoded_text(tk, "<|end_message|>", &pre_ids, &n_pre, &cap_pre);
            }
        }
        if (o->system && *o->system) {
            append_encoded_text(tk, "<|message_system|><|content_text|>", &pre_ids, &n_pre, &cap_pre);
            append_encoded_text(tk, o->system, &pre_ids, &n_pre, &cap_pre);
            append_encoded_text(tk, "<|end_message|>", &pre_ids, &n_pre, &cap_pre);
        }
        if (n_pre > 0 && pre_ids) {
            lfm_sampler_accept_many(&sp, pre_ids, n_pre);
            chat_push_tokens(&cs, pre_ids, n_pre);
            chat_load_bar_update(lb, 80, "sys prompt");
            int sb = lfm_session_batch(s);
            if (sb < 1) sb = 1;
            chat_load_sys_state sys_prog = { lb, 0, 0, (n_pre + sb - 1) / sb };
            lfm_session_set_layer_cb(s, chat_load_sys_cb, &sys_prog);
            lfm_forward(s, pre_ids, n_pre, NULL);
            lfm_session_set_layer_cb(s, NULL, NULL);
        }
        free(pre_ids);
        pre_effort_ckpt = lfm_ckpt_save(s);
        pre_effort_sp = sp;
        pre_effort_hist_len = cs.tok_hist_len;

        int32_t *eff_ids = NULL;
        int n_eff = 0, cap_eff = 0;
        append_encoded_text(tk, "<|message_system|><|content_text|>Thinking effort level: ", &eff_ids, &n_eff, &cap_eff);
        append_encoded_text(tk, think_cfg.effort_val, &eff_ids, &n_eff, &cap_eff);
        append_encoded_text(tk, "<|end_message|>", &eff_ids, &n_eff, &cap_eff);
        if (n_eff > 0 && eff_ids) {
            lfm_sampler_accept_many(&sp, eff_ids, n_eff);
            chat_push_tokens(&cs, eff_ids, n_eff);
            if (n_pre == 0) chat_load_bar_update(lb, 80, "sys prompt");
            chat_load_sys_state eff_prog = { lb, 0, 0, 1 };
            lfm_session_set_layer_cb(s, chat_load_sys_cb, &eff_prog);
            lfm_forward(s, eff_ids, n_eff, NULL);
            lfm_session_set_layer_cb(s, NULL, NULL);
        }
        free(eff_ids);
        snprintf(base_effort_val, sizeof base_effort_val, "%s", think_cfg.effort_val);
        snprintf(cs.active_ink_effort_val, sizeof cs.active_ink_effort_val, "%s", think_cfg.effort_val);
    } else {
        int32_t *sys_ids = NULL;
        int n_sys = 0;
        build_chatml_sys_ids(tk, &fmt, think_cfg.effort_val, bos, has_tools, tools_flags, o->memtree_mode, o->system, &sys_ids, &n_sys);
        if (n_sys > 0 && sys_ids) {
            lfm_sampler_accept_many(&sp, sys_ids, n_sys);
            chat_push_tokens(&cs, sys_ids, n_sys);
            chat_load_bar_update(lb, 80, "sys prompt");
            int sb = lfm_session_batch(s);
            if (sb < 1) sb = 1;
            chat_load_sys_state sys_prog = { lb, 0, 0, (n_sys + sb - 1) / sb };
            lfm_session_set_layer_cb(s, chat_load_sys_cb, &sys_prog);
            lfm_forward(s, sys_ids, n_sys, NULL);
            lfm_session_set_layer_cb(s, NULL, NULL);
        }
        free(sys_ids);
        if (fmt.style == LFM_CHAT_QWEN4) {
            snprintf(active_qwen4_effort, sizeof active_qwen4_effort, "%s", think_cfg.effort_val);
        }
    }
    lfm_ckpt *base_ckpt = lfm_ckpt_save(s);
    lfm_sampler base_sp = sp;
    int base_hist_len = cs.tok_hist_len;
    if (mt) {
        memtree_attach_ckpt(mt, 0, lfm_ckpt_save(s), &sp, cs.tok_hist_len, lfm_session_pos(s), 1);
    }

    chat_load_bar_update(lb, 100, "ready");
    chat_load_bar_clear(lb);

    if (tty) {
        chat_print_startup_card(m, &cs.r, o->model_path, ctx, temp, topp, topk, repeat_penalty, cs.r.cols);
        fflush(stdout);
        cs.r.conv_lines = line_tracker_phys_rows(&cs.r.lines, cs.r.cols);
    }

    int32_t tc_start_tok = -1, tc_end_tok = -1, tc_yield_tok = -1;
    if (has_tools) {
        if (lfm_tok_encode(tk, fmt.tool_open, (int)strlen(fmt.tool_open), 1, &tc_start_tok, 1) != 1) tc_start_tok = -1;
        if (lfm_tok_encode(tk, fmt.tool_close, (int)strlen(fmt.tool_close), 1, &tc_end_tok, 1) != 1) tc_end_tok = -1;
        if (fmt.tool_resp_yield &&
            lfm_tok_encode(tk, fmt.tool_resp_yield, (int)strlen(fmt.tool_resp_yield), 1, &tc_yield_tok, 1) != 1) {
            tc_yield_tok = -1;
        }
    }

    char hist_path[1024] = { 0 };
    const char *home = getenv("HOME");
    if (tty && home && *home) {
        snprintf(hist_path, sizeof hist_path, "%s/.lfmolith_history", home);
        read_history(hist_path);
    }
    if (tty) {
        rl_initialize();
        rl_variable_bind("bind-tty-special-chars", "off");
        rl_attempted_completion_function = chat_completion;
        rl_event_hook = check_sigint;
        rl_bind_key(15, on_ctrl_o); /* Ctrl-O (0x0F) cycles display mode */
        rl_bind_keyseq("\033[111;5u", on_ctrl_o); /* Kitty keyboard protocol Ctrl-O */
        if (vis) {
            rl_bind_key(22, on_ctrl_v); /* Ctrl-V (0x16) pastes image via /image clipboard */
            rl_bind_keyseq("\033[118;5u", on_ctrl_v); /* Kitty keyboard protocol Ctrl-V */
        }
    }

    active_turn_t *pending_turn = NULL;
    double last_aggressive_abort_t = 0.0;
    for (;;) {
        g_stop = 0;
        drain_pipe_fd(g_sig_pipe[0]);
        char *line = NULL;
        if (tty) {
            if (pending_turn == NULL && chat_check_auto_theme(&cs)) {
                chat_renderer_redraw(&cs, NULL);
            }
            if (n_staged > 0) {
                for (int ii = 0; ii < n_staged; ii++) {
                    fprintf(stderr, "\033[2m[image %d: %s (%dx%d -> %dx%d -> %d tokens)]\033[0m\n",
                            ii + 1, staged_imgs[ii].label, staged_imgs[ii].w, staged_imgs[ii].h,
                            staged_imgs[ii].dw, staged_imgs[ii].dh, staged_imgs[ii].n_vis);
                }
            }
            line = readline("\001\033[1;32m\002▶ \001\033[0m\002");
            if (g_stop || !line) {
                if (g_stop && (pending_turn != NULL ||
                               (last_aggressive_abort_t > 0.0 && now() - last_aggressive_abort_t < 2.0))) {
                    chat_term_restore();
                    free(line);
                    fputc('\n', stdout);
                    fflush(stdout);
                    _exit(130);
                }
                join_pending_turn(&pending_turn, s, &cs, &n_staged, &history, &n_hist, &cap_hist, 1);
                free(line);
                fputc('\n', stdout);
                break;
            }
        } else {
            size_t lcap = 0;
            ssize_t ll = getline(&line, &lcap, stdin);
            if (g_stop || ll < 0) {
                join_pending_turn(&pending_turn, s, &cs, &n_staged, &history, &n_hist, &cap_hist, 1);
                free(line);
                break;
            }
            while (ll > 0 && (line[ll - 1] == '\n' || line[ll - 1] == '\r')) line[--ll] = 0;
        }
        int term_cols = streamer_get_terminal_cols();
        if (term_cols < 10) term_cols = 80;
        cs.r.cols = term_cols;
        if (line[0] == 0) {
            if (tty) {
                line_tracker_push(&cs.r.lines, 2);
                cs.r.conv_lines = line_tracker_phys_rows(&cs.r.lines, term_cols);
            }
            free(line);
            continue;
        }
        if (tty) add_history(line);

        if (!strcmp(line, "/quit") || !strcmp(line, "/exit")) {
            join_pending_turn(&pending_turn, s, &cs, &n_staged, &history, &n_hist, &cap_hist, 0);
            free(line);
            break;
        }

        int lines_count_pre = cs.r.lines.count;
        int conv_lines_pre = cs.r.conv_lines;
        if (tty) {
            line_tracker_add_text(&cs.r.lines, line, 2, term_cols);
            cs.r.conv_lines = line_tracker_phys_rows(&cs.r.lines, term_cols);
        }

        if (!strcmp(line, "/display") || !strncmp(line, "/display ", 9)) {
            if (!strcmp(line, "/display") || !strcmp(line, "/display next") || !strcmp(line, "/display cycle")) {
                cs.r.mode = (cs.r.mode + 1) % DISPLAY_MODE_COUNT;
            } else {
                const char *arg = line + 9;
                while (*arg == ' ') arg++;
                if (!strcmp(arg, "compact")) cs.r.mode = DISPLAY_MODE_COMPACT;
                else if (!strcmp(arg, "standard")) cs.r.mode = DISPLAY_MODE_STANDARD;
                else if (!strcmp(arg, "full")) cs.r.mode = DISPLAY_MODE_FULL;
                else {
                    if (tty) {
                        char ebuf[160];
                        snprintf(ebuf, sizeof ebuf, "[unknown display mode '%s'; use compact, standard, or full]", arg);
                        chat_emit_notice(&cs, ebuf, 0, 1);
                    }
                    free(line);
                    continue;
                }
            }
            free(line);
            cs.r.show_mode_msg = 1;
            chat_renderer_redraw(&cs, NULL);
            continue;
        }
        if (!strcmp(line, "/theme") || !strncmp(line, "/theme ", 7)) {
            log_add_user(&cs.log, line);
            const char *arg = (!strcmp(line, "/theme")) ? "" : line + 7;
            while (*arg == ' ') arg++;
            if (!*arg) {
                int probed = streamer_refresh_light_theme();
                if (cs.r.theme_override < 0 && probed != cs.r.is_light) {
                    cs.r.is_light = probed;
                } else {
                    cs.r.is_light = !cs.r.is_light;
                    cs.r.theme_override = cs.r.is_light;
                }
            } else if (!strcmp(arg, "light")) {
                cs.r.theme_override = 1;
                cs.r.is_light = 1;
            } else if (!strcmp(arg, "dark")) {
                cs.r.theme_override = 0;
                cs.r.is_light = 0;
            } else if (!strcmp(arg, "auto")) {
                cs.r.theme_override = -1;
                cs.r.is_light = streamer_refresh_light_theme();
            } else {
                if (tty) {
                    char ebuf[160];
                    snprintf(ebuf, sizeof ebuf, "[unknown theme '%s'; use light, dark, or auto]", arg);
                    chat_emit_notice(&cs, ebuf, 0, 1);
                }
                free(line);
                continue;
            }
            cs.r.st.is_light = cs.r.is_light;
            free(line);
            cs.r.show_theme_msg = 1;
            chat_renderer_redraw(&cs, NULL);
            continue;
        }
        if (!strcmp(line, "/lines")) {
            free(line);
            if (tty) {
                char lbuf[96];
                snprintf(lbuf, sizeof lbuf, "[conversation lines: %d]", cs.r.conv_lines);
                chat_emit_notice(&cs, lbuf, 0, 1);
            }
            continue;
        }
        if (!strcmp(line, "/reset") || !strcmp(line, "/clear")) {
            join_pending_turn(&pending_turn, s, &cs, &n_staged, &history, &n_hist, &cap_hist, 0);
            free(line);
            int vfs_disc = tools_vfs_count();
            if (vfs_disc > 0) tools_vfs_discard();
            clear_staged_images(staged_imgs, &n_staged);
            while (n_hist > 0) lfm_ckpt_free(history[--n_hist].ck);
            chat_log_clear(&cs.log);
            if (fmt.style == LFM_CHAT_INKLING2 && pre_effort_ckpt &&
                strcmp(think_cfg.effort_val, base_effort_val) != 0) {
                cs.tok_hist_len = pre_effort_hist_len;
                lfm_ckpt_restore(s, pre_effort_ckpt);
                sp = pre_effort_sp;
                int32_t *eff_ids = NULL;
                int n_eff = 0, cap_eff = 0;
                append_encoded_text(tk, "<|message_system|><|content_text|>Thinking effort level: ", &eff_ids, &n_eff, &cap_eff);
                append_encoded_text(tk, think_cfg.effort_val, &eff_ids, &n_eff, &cap_eff);
                append_encoded_text(tk, "<|end_message|>", &eff_ids, &n_eff, &cap_eff);
                if (n_eff > 0 && eff_ids) {
                    lfm_sampler_accept_many(&sp, eff_ids, n_eff);
                    chat_push_tokens(&cs, eff_ids, n_eff);
                    lfm_forward(s, eff_ids, n_eff, NULL);
                }
                free(eff_ids);
                lfm_ckpt_free(base_ckpt);
                base_ckpt = lfm_ckpt_save(s);
                base_sp = sp;
                base_hist_len = cs.tok_hist_len;
                snprintf(base_effort_val, sizeof base_effort_val, "%s", think_cfg.effort_val);
            } else {
                cs.tok_hist_len = base_hist_len;
                lfm_ckpt_restore(s, base_ckpt);
                sp = base_sp;
            }
            if (fmt.style == LFM_CHAT_INKLING2) {
                snprintf(cs.active_ink_effort_val, sizeof cs.active_ink_effort_val, "%s", base_effort_val);
            }
            if (mt) {
                memtree_reset(mt);
                memtree_attach_ckpt(mt, 0, lfm_ckpt_save(s), &sp, cs.tok_hist_len, lfm_session_pos(s), 1);
            }
            if (tty) {
                cs.r.show_mode_msg = 0;
                chat_renderer_redraw(&cs, NULL);
                if (vfs_disc > 0) {
                    char dbuf[96];
                    snprintf(dbuf, sizeof dbuf, "[discarded %d pending write%s]", vfs_disc, vfs_disc == 1 ? "" : "s");
                    chat_emit_notice(&cs, dbuf, 1, 0);
                }
                char rbuf[96];
                snprintf(rbuf, sizeof rbuf, "[reset to pos %d]", lfm_session_pos(s));
                chat_emit_notice(&cs, rbuf, 0, 1);
            } else {
                cs.r.conv_lines = 0;
            }
            continue;
        }
        if (!strcmp(line, "/approve") || !strcmp(line, "/ok")) {
            log_add_user(&cs.log, line);
            free(line);
            int cnt = tools_vfs_count();
            if (cnt == 0) {
                if (tty) chat_emit_notice(&cs, "[no pending writes]", 1, 1);
            } else {
                char abuf[8192];
                int rc = tools_vfs_apply_pretty(tty, abuf, sizeof abuf);
                if (tty) {
                    size_t alen = strlen(abuf);
                    if (alen > 0 && abuf[alen - 1] == '\n') abuf[alen - 1] = '\0';
                    chat_emit_notice(&cs, abuf, 0, 1);
                    cs.r.conv_lines = line_tracker_phys_rows(&cs.r.lines, term_cols);
                }
                (void)rc;
            }
            continue;
        }
        if (!strcmp(line, "/diff")) {
            log_add_user(&cs.log, line);
            free(line);
            int cnt = tools_vfs_count();
            if (cnt == 0) {
                if (tty) chat_emit_notice(&cs, "[no pending writes]", 1, 1);
            } else if (tty) {
                tools_vfs_diff_item *items = NULL;
                int n_items = 0;
                if (tools_vfs_snapshot_diff(&items, &n_items) > 0 && items) {
                    chat_render_diff_block(stderr, cs.r.is_light, term_cols, items, n_items, &cs.r.lines);
                    log_add_diff(&cs.log, items, n_items);
                    cs.r.conv_lines = line_tracker_phys_rows(&cs.r.lines, term_cols);
                }
            }
            continue;
        }
        if (!strcmp(line, "/discard")) {
            log_add_user(&cs.log, line);
            free(line);
            int cnt = tools_vfs_count();
            if (cnt == 0) {
                if (tty) chat_emit_notice(&cs, "[no pending writes]", 1, 1);
            } else {
                tools_vfs_discard();
                if (tty) {
                    char dbuf[96];
                    snprintf(dbuf, sizeof dbuf, "\xe2\x9c\x95 discarded %d pending write%s", cnt, cnt == 1 ? "" : "s");
                    chat_emit_notice(&cs, dbuf, 1, 1);
                    cs.r.conv_lines = line_tracker_phys_rows(&cs.r.lines, term_cols);
                }
            }
            continue;
        }
        if (!strcmp(line, "/undo")) {
            join_pending_turn(&pending_turn, s, &cs, &n_staged, &history, &n_hist, &cap_hist, 1);
            free(line);
            if (n_hist > 0) {
                n_hist--;
                lfm_ckpt *ck = history[n_hist].ck;
                if (cs.log.n_turns > 0) {
                    chat_log_truncate(&cs.log, cs.log.turn_starts[--cs.log.n_turns]);
                }
                cs.tok_hist_len = history[n_hist].tok_hist_len;
                if (fmt.style == LFM_CHAT_INKLING2 && history[n_hist].ink_effort_val[0]) {
                    snprintf(cs.active_ink_effort_val, sizeof cs.active_ink_effort_val,
                             "%s", history[n_hist].ink_effort_val);
                }
                lfm_ckpt_restore(s, ck);
                lfm_ckpt_free(ck);
                lfm_sampler_reset(&sp);
                if (mt && history[n_hist].mt_node >= 0) {
                    memtree_undo_to_node(mt, history[n_hist].mt_node);
                }
                if (tty) {
                    cs.r.show_mode_msg = 0;
                    chat_renderer_redraw(&cs, NULL);
                    char ubuf[96];
                    snprintf(ubuf, sizeof ubuf, "[rewound to pos %d | lines %d]", lfm_session_pos(s), cs.r.conv_lines);
                    chat_emit_notice(&cs, ubuf, 0, 1);
                }
            } else if (tty) {
                chat_emit_notice(&cs, "[nothing to undo]", 0, 1);
            }
            continue;
        }
        if (!strcmp(line, "/think") || !strncmp(line, "/think ", 7)) {
            const char *arg = (!strcmp(line, "/think")) ? "" : line + 7;
            while (*arg == ' ') arg++;
            char tbuf[256] = { 0 };
            if (!*arg) {
                lfm_think_format_status(&think_cfg, fmt.style, tbuf, sizeof tbuf);
            } else {
                lfm_think_cfg next_cfg = think_cfg;
                if (lfm_think_parse_arg(&next_cfg, fmt.style, arg, tbuf, sizeof tbuf) == 0) {
                    think_cfg = next_cfg;
                    think = think_cfg.enabled;
                    cs.r.think = think;
                    cs.r.think_cfg = think_cfg;
                    if (fmt.style == LFM_CHAT_QWEN4 &&
                        strcmp(think_cfg.effort_val, active_qwen4_effort) != 0) {
                        join_pending_turn(&pending_turn, s, &cs, &n_staged, &history, &n_hist, &cap_hist, 1);
                        qwen4_rebuild_effort_kv(s, tk, &fmt, &cs, &sp, &base_ckpt, &base_sp, &base_hist_len,
                                                mt, think_cfg.effort_val, bos, has_tools, tools_flags, o->memtree_mode, o->system);
                        snprintf(active_qwen4_effort, sizeof active_qwen4_effort, "%s", think_cfg.effort_val);
                    }
                }
            }
            free(line);
            if (tty && *tbuf) {
                chat_emit_notice(&cs, tbuf, 0, 1);
            }
            continue;
        }
        if (!strcmp(line, "/raw")) {
            free(line);
            raw = !raw;
            cs.r.raw = raw;
            cs.r.st.raw = raw;
            if (tty) {
                char rbuf[64];
                snprintf(rbuf, sizeof rbuf, "[raw output %s]", raw ? "on" : "off");
                chat_emit_notice(&cs, rbuf, 0, 1);
            }
            continue;
        }
        if (!strncmp(line, "/raw ", 5)) {
            int val = parse_bool(line + 5);
            free(line);
            raw = val;
            cs.r.raw = raw;
            cs.r.st.raw = raw;
            if (tty) {
                char rbuf[64];
                snprintf(rbuf, sizeof rbuf, "[raw output %s]", raw ? "on" : "off");
                chat_emit_notice(&cs, rbuf, 0, 1);
            }
            continue;
        }
        if (!strcmp(line, "/spec") || !strncmp(line, "/spec ", 6)) {
            join_pending_turn(&pending_turn, s, &cs, &n_staged, &history, &n_hist, &cap_hist, 1);
            int val = !strcmp(line, "/spec") ? !(cs.ngram || cs.mtp || cs.dspark) : parse_bool(line + 6);
            free(line);
            cs.ngram = val;
            cs.r.ngram = val;
            if (val) {
                if (has_dspark_avail) {
                    int req = 1;
                    if (init_dspark_for_session(m, s, o, &dspark_m, &req, 0) >= 0) {
                        cs.dspark = req;
                        cs.r.dspark = req;
                    }
                }
                if (!cs.dspark && has_mtp_avail) {
                    int req = 1;
                    if (init_mtp_for_session(m, s, o, &req, 0) >= 0) {
                        cs.mtp = req;
                        cs.r.mtp = req;
                    }
                }
                chat_sync_spec_windows(m, s, o, &cs, &max_mtp, &ngram, &max_draft, &max_verify);
                ensure_spec_bufs(s, V, max_verify + 1, &spec_lg, &conv_snaps, &conv_bytes, &spec_alloc_slots);
            } else {
                cs.dspark = 0;
                cs.r.dspark = 0;
                if (cs.mtp) lfm_session_set_mtp(s, 0);
                cs.mtp = 0;
                cs.r.mtp = 0;
                chat_sync_spec_windows(m, s, o, &cs, &max_mtp, &ngram, &max_draft, &max_verify);
            }
            if (tty) {
                char sbuf[128];
                if (has_dspark_avail && (cs.dspark || !has_mtp_avail)) {
                    snprintf(sbuf, sizeof sbuf, "[speculative decoding: ngram %s, dspark %s]",
                             cs.ngram ? "on" : "off", cs.dspark ? "on" : "off");
                } else if (has_mtp_avail) {
                    snprintf(sbuf, sizeof sbuf, "[speculative decoding: ngram %s, mtp %s]",
                             cs.ngram ? "on" : "off", cs.mtp ? "on" : "off");
                } else {
                    snprintf(sbuf, sizeof sbuf, "[ngram speculative decoding %s]", cs.ngram ? "on" : "off");
                }
                chat_emit_notice(&cs, sbuf, 0, 1);
            }
            continue;
        }
        if (!strcmp(line, "/ngram") || !strncmp(line, "/ngram ", 7)) {
            join_pending_turn(&pending_turn, s, &cs, &n_staged, &history, &n_hist, &cap_hist, 1);
            int val = !strcmp(line, "/ngram") ? !cs.ngram : parse_bool(line + 7);
            free(line);
            cs.ngram = val;
            cs.r.ngram = val;
            if (cs.ngram)
                ensure_spec_bufs(s, V, max_verify + 1, &spec_lg, &conv_snaps, &conv_bytes, &spec_alloc_slots);
            if (tty) {
                char sbuf[64];
                snprintf(sbuf, sizeof sbuf, "[ngram speculative decoding %s]", cs.ngram ? "on" : "off");
                chat_emit_notice(&cs, sbuf, 0, 1);
            }
            continue;
        }
        if (!strcmp(line, "/mtp") || !strncmp(line, "/mtp ", 5)) {
            join_pending_turn(&pending_turn, s, &cs, &n_staged, &history, &n_hist, &cap_hist, 1);
            int val = !strcmp(line, "/mtp") ? !cs.mtp : parse_bool(line + 5);
            free(line);
            if (!has_mtp_avail) {
                if (tty) {
                    chat_emit_notice(&cs,
                        "[MTP is not available for this model (no embedded NextN or companion mtp-*.gguf)]",
                        0, 1);
                }
                continue;
            }
            if (val) {
                int req = 1;
                init_mtp_for_session(m, s, o, &req, 1);
                cs.mtp = req;
                cs.r.mtp = req;
                chat_sync_spec_windows(m, s, o, &cs, &max_mtp, &ngram, &max_draft, &max_verify);
                if (cs.mtp) {
                    ensure_spec_bufs(s, V, max_verify + 1, &spec_lg, &conv_snaps, &conv_bytes, &spec_alloc_slots);
                }
            } else {
                lfm_session_set_mtp(s, 0);
                cs.mtp = 0;
                cs.r.mtp = 0;
                chat_sync_spec_windows(m, s, o, &cs, &max_mtp, &ngram, &max_draft, &max_verify);
            }
            if (tty) {
                char sbuf[96];
                snprintf(sbuf, sizeof sbuf, "[MTP speculative decoding %s]", cs.mtp ? "on" : "off");
                chat_emit_notice(&cs, sbuf, 0, 1);
            }
            continue;
        }
        if (!strcmp(line, "/dspark") || !strncmp(line, "/dspark ", 8)) {
            join_pending_turn(&pending_turn, s, &cs, &n_staged, &history, &n_hist, &cap_hist, 1);
            int val = !strcmp(line, "/dspark") ? !cs.dspark : parse_bool(line + 8);
            free(line);
            if (!has_dspark_avail) {
                if (tty) {
                    chat_emit_notice(&cs,
                        "[DSpark is not available for this model (no companion dspark-*.gguf)]",
                        0, 1);
                }
                continue;
            }
            if (val) {
                int req = 1;
                if (init_dspark_for_session(m, s, o, &dspark_m, &req, 1) >= 0) {
                    cs.dspark = req;
                    cs.r.dspark = req;
                    chat_sync_spec_windows(m, s, o, &cs, &max_mtp, &ngram, &max_draft, &max_verify);
                    if (cs.dspark) {
                        ensure_spec_bufs(s, V, max_verify + 1, &spec_lg, &conv_snaps, &conv_bytes, &spec_alloc_slots);
                    }
                }
            } else {
                cs.dspark = 0;
                cs.r.dspark = 0;
                chat_sync_spec_windows(m, s, o, &cs, &max_mtp, &ngram, &max_draft, &max_verify);
            }
            if (tty) {
                char sbuf[96];
                snprintf(sbuf, sizeof sbuf, "[DSpark speculative decoding %s]", cs.dspark ? "on" : "off");
                chat_emit_notice(&cs, sbuf, 0, 1);
            }
            continue;
        }
        if (!strcmp(line, "/image") || !strncmp(line, "/image ", 7)) {
            join_pending_turn(&pending_turn, s, &cs, &n_staged, &history, &n_hist, &cap_hist, 1);
            const char *arg = (!strcmp(line, "/image")) ? "" : line + 7;
            while (*arg == ' ') arg++;
            char ibuf[1280] = { 0 };
            lfm_image preview = { 0 };
            int show_preview = 0;
            if (!*arg || !strcmp(arg, "list")) {
                if (!vis) {
                    snprintf(ibuf, sizeof ibuf, "[this model does not support images (no mmproj loaded)]");
                } else if (n_staged == 0) {
                    snprintf(ibuf, sizeof ibuf, "[no images staged; usage: /image <path|clipboard>]");
                } else {
                    snprintf(ibuf, sizeof ibuf, "[%d staged image(s); use /image clear to remove]", n_staged);
                }
            } else if (!strcmp(arg, "clear")) {
                clear_staged_images(staged_imgs, &n_staged);
                snprintf(ibuf, sizeof ibuf, "[staged images cleared]");
            } else if (!strcmp(arg, "clipboard")) {
                if (stage_image_clipboard(vis, staged_imgs, &n_staged, ibuf, sizeof ibuf, tty ? &preview : NULL) == 0)
                    show_preview = tty;
            } else {
                if (stage_image_file(vis, arg, staged_imgs, &n_staged, ibuf, sizeof ibuf, tty ? &preview : NULL) == 0)
                    show_preview = tty;
            }
            free(line);
            if (tty && *ibuf) {
                chat_emit_notice(&cs, ibuf, 0, 1);
                if (show_preview) {
                    int img_rows = term_show_image(&preview, term_cols);
                    for (int r = 0; r < img_rows; r++) line_tracker_push(&cs.r.lines, 1);
                }
                cs.r.conv_lines = line_tracker_phys_rows(&cs.r.lines, term_cols);
            }
            lfm_image_free(&preview);
            continue;
        }
        if (!strcmp(line, "/tree")) {
            free(line);
            if (!mt) {
                const char *msg = "[memtree not enabled; launch with --tools memtree]";
                if (tty) chat_emit_notice(&cs, msg, 1, 1);
                else { fprintf(stdout, "%s\n", msg); fflush(stdout); }
            } else {
                char *tbuf = malloc(16384);
                if (tbuf) {
                    memtree_render_tree_pretty(mt, tty, tbuf, 16384);
                    size_t tlen = strlen(tbuf);
                    if (tlen > 0 && tbuf[tlen - 1] == '\n') tbuf[tlen - 1] = '\0';
                    if (tty) {
                        chat_emit_notice(&cs, tbuf, 0, 1);
                    } else {
                        fprintf(stdout, "%s\n", tbuf);
                        fflush(stdout);
                    }
                    free(tbuf);
                }
            }
            continue;
        }
        if (!strcmp(line, "/help")) {
            free(line);
            if (tty) {
                char hmsg[1536];
                int hpos = 0;
                const char *think_help =
                    (fmt.style == LFM_CHAT_INKLING2)
                        ? "  /think [level]     Show/set effort (off|minimal|low|medium|high|xhigh|max|0%..100%)\n"
                    : (fmt.style == LFM_CHAT_QWEN4)
                        ? "  /think [level]     Show/set effort (off|low|high|xhigh|N)\n"
                        : "  /think [off|on|N]  Show/set max thinking token budget\n";
                hpos += snprintf(hmsg + hpos, sizeof hmsg - (size_t)hpos,
                    "REPL Commands:\n"
                    "  /reset, /clear     Clear conversation history back to system prompt\n"
                    "  /undo              Rewind last turn (exact conv + KV checkpoint restore)\n"
                    "  /display [mode]    Set/cycle display mode (compact, standard, full) [Ctrl-O]\n"
                    "  /theme [mode]      Set or toggle theme (light, dark, auto)\n"
                    "  /lines             Show line count of rendered conversation\n"
                    "%s", think_help);
                if (has_dspark_avail) {
                    hpos += snprintf(hmsg + hpos, sizeof hmsg - (size_t)hpos,
                        "  /dspark [on|off]   Toggle DSpark speculative decoding\n");
                }
                if (has_mtp_avail) {
                    hpos += snprintf(hmsg + hpos, sizeof hmsg - (size_t)hpos,
                        "  /mtp [on|off]      Toggle Multi-Token Prediction speculative decoding\n");
                }
                if (has_dspark_avail || has_mtp_avail) {
                    hpos += snprintf(hmsg + hpos, sizeof hmsg - (size_t)hpos,
                        "  /spec [on|off]     Toggle all speculative decoding (/dspark or /mtp, and /ngram)\n");
                }
                hpos += snprintf(hmsg + hpos, sizeof hmsg - (size_t)hpos,
                    "  /ngram [on|off]    Toggle prompt-lookup n-gram speculative decoding\n"
                    "  /raw [on|off]      Toggle raw tool calling / thinking output\n");
                if (tools_flags & LFM_TOOLS_WRITE) {
                    hpos += snprintf(hmsg + hpos, sizeof hmsg - (size_t)hpos,
                        "  /approve, /ok      Apply pending VFS writes to disk\n"
                        "  /diff              Preview pending VFS changes vs disk\n"
                        "  /discard           Discard pending VFS writes without modifying disk\n");
                }
                if (tools_flags & LFM_TOOLS_MEMTREE) {
                    hpos += snprintf(hmsg + hpos, sizeof hmsg - (size_t)hpos,
                        "  /tree              Show conversation memory tree\n");
                }
                if (vis) {
                    hpos += snprintf(hmsg + hpos, sizeof hmsg - (size_t)hpos,
                        "  /image <arg>       Stage image(s) (path|clipboard|list|clear) [Ctrl-V]\n");
                }
                snprintf(hmsg + hpos, sizeof hmsg - (size_t)hpos,
                    "  /help              Show REPL commands\n"
                    "  /exit, /quit       Exit REPL (Ctrl+C interrupts current generation)");
                chat_emit_notice(&cs, hmsg, 0, 1);
            }
            continue;
        }

        join_pending_turn(&pending_turn, s, &cs, &n_staged, &history, &n_hist, &cap_hist, 1);

        int turn_start_idx = cs.log.n_blocks;
        log_add_user(&cs.log, line);

        lfm_ckpt *turn_ck = lfm_ckpt_save(s);

        active_turn_t *turn = calloc(1, sizeof *turn);
        if (!turn) {
            free(line);
            chat_log_truncate(&cs.log, turn_start_idx);
            lfm_ckpt_free(turn_ck);
            fprintf(stderr, "out of memory\n");
            break;
        }
        turn->ev_pipe[0] = turn->ev_pipe[1] = -1;
        if (make_nonblock_pipe(turn->ev_pipe) != 0) {
            free(turn);
            free(line);
            chat_log_truncate(&cs.log, turn_start_idx);
            lfm_ckpt_free(turn_ck);
            fprintf(stderr, "error: pipe allocation failed\n");
            break;
        }
        chat_ev_q_init(&turn->evq, turn->ev_pipe[1]);
        turn->n_staged_copy = n_staged;
        turn->turn_start_idx = turn_start_idx;

        chat_ui_turn_state ui;
        memset(&ui, 0, sizeof ui);
        ui.cs = &cs;
        ui.fmt = &fmt;
        ui.tty = tty;
        ui.raw = raw;
        ui.think = think;
        ui.ctx = ctx;
        ui.turn_block0 = cs.log.n_blocks;
        ui.lf.type = FOOTER_PP;
        ui.ui_ctx_pos = lfm_session_pos(s);
        cs.r.st.out = stdout;
        cs.r.st.tty = tty;
        cs.r.st.raw = raw;
        cs.r.st.disp_mode = cs.r.mode;
        cs.r.st.cols = cs.r.cols;
        cs.r.st.is_light = cs.r.is_light;
        cs.r.st.sync_output = cs.r.sync_output;

        if (tty) { fputs("\r\n\033[A\r", stdout); fflush(stdout); }
        if (tty) chat_term_enter_raw();

        turn->wargs.m = m;
        turn->wargs.s = s;
        turn->wargs.tk = tk;
        turn->wargs.vis = vis;
        turn->wargs.sp = &sp;
        turn->wargs.lg = lg;
        turn->wargs.spec_lg = spec_lg;
        turn->wargs.conv_snaps = conv_snaps;
        turn->wargs.conv_bytes = conv_bytes;
        turn->wargs.cs = &cs;
        turn->wargs.fmt = &fmt;
        turn->wargs.ctx = ctx;
        turn->wargs.think = think;
        turn->wargs.think_budget = think_cfg.budget;
        turn->wargs.ink_effort_update[0] = 0;
        if (fmt.style == LFM_CHAT_INKLING2) {
            snprintf(turn->wargs.ink_effort_before, sizeof turn->wargs.ink_effort_before,
                     "%s", cs.active_ink_effort_val);
            snprintf(turn->wargs.ink_effort_target, sizeof turn->wargs.ink_effort_target,
                     "%s", think_cfg.effort_val);
            if (strcmp(think_cfg.effort_val, cs.active_ink_effort_val) != 0) {
                snprintf(turn->wargs.ink_effort_update, sizeof turn->wargs.ink_effort_update,
                         "<|message_system|><|content_text|>Thinking effort level: %s<|end_message|>",
                         think_cfg.effort_val);
            }
        } else {
            turn->wargs.ink_effort_before[0] = 0;
            turn->wargs.ink_effort_target[0] = 0;
        }
        turn->wargs.tty = tty;
        turn->wargs.has_tools = has_tools;
        turn->wargs.tc_start_tok = tc_start_tok;
        turn->wargs.tc_end_tok = tc_end_tok;
        turn->wargs.tc_yield_tok = tc_yield_tok;
        turn->wargs.ngram_on = cs.ngram;
        turn->wargs.mtp_on = cs.mtp;
        turn->wargs.dspark_on = cs.dspark;
        turn->wargs.ngram = ngram;
        turn->wargs.max_draft = max_draft;
        turn->wargs.max_mtp = max_mtp;
        turn->wargs.mtp_p_min = o->mtp_p_min >= 0.0f ? o->mtp_p_min : lfm_mtp_auto_p_min(max_mtp);
        turn->wargs.line = line;
        turn->wargs.staged_imgs = staged_imgs;
        turn->wargs.n_staged = &turn->n_staged_copy;
        turn->wargs.turn_ck = turn_ck;
        turn->wargs.memtree_max_ctx = o->memtree_max_ctx;
        turn->wargs.forced_rewind_active = 0;
        turn->wargs.deferred_user_prompt = 0;
        turn->wargs.pre_turn_sp = sp;
        turn->wargs.pre_turn_hist_len = cs.tok_hist_len;
        turn->wargs.mt = mt;
        turn->wargs.pre_turn_mt_node = mt ? memtree_cur_node(mt) : -1;
        turn->wargs.abort_flag = &turn->abort_flag;
        turn->wargs.q = &turn->evq;

        int thr_err = pthread_create(&turn->thr, NULL, chat_worker_fn, &turn->wargs);
        if (thr_err != 0) {
            if (tty) chat_term_restore();
            chat_ev_q_destroy(&turn->evq);
            close(turn->ev_pipe[0]); close(turn->ev_pipe[1]);
            free(turn);
            free(line);
            chat_log_truncate(&cs.log, turn_start_idx);
            lfm_ckpt_free(turn_ck);
            fprintf(stderr, "error: pthread_create failed (%d)\n", thr_err);
            break;
        }

        int abort_stage = 0;
        int ui_aggressive_abort = 0;
        int tty_in_closed = 0;
        while (!ui.worker_done) {
            struct pollfd pfds[3];
            int nfds = 0;
            int idx_ev = nfds++;
            pfds[idx_ev].fd = turn->ev_pipe[0];
            pfds[idx_ev].events = POLLIN;
            pfds[idx_ev].revents = 0;

            int idx_sig = -1;
            if (g_sig_pipe[0] >= 0) {
                idx_sig = nfds++;
                pfds[idx_sig].fd = g_sig_pipe[0];
                pfds[idx_sig].events = POLLIN;
                pfds[idx_sig].revents = 0;
            }
            int idx_in = -1;
            if (tty && !tty_in_closed) {
                idx_in = nfds++;
                pfds[idx_in].fd = STDIN_FILENO;
                pfds[idx_in].events = POLLIN;
                pfds[idx_in].revents = 0;
            }

            int prc = poll(pfds, (nfds_t)nfds, 50);
            if (prc < 0 && errno == EINTR) {
                /* Wait-free check of g_stop below handles SIGINT immediately */
            }

            int got_interrupt = (g_stop != 0);
            if (idx_sig >= 0 && (pfds[idx_sig].revents & POLLIN)) {
                drain_pipe_fd(g_sig_pipe[0]);
                got_interrupt = 1;
            }
            int n_toggle = 0;
            if (idx_in >= 0) {
                if (pfds[idx_in].revents & POLLIN) {
                    unsigned char buf[64];
                    ssize_t nr;
                    int got_any = 0;
                    while ((nr = read(STDIN_FILENO, buf, sizeof buf)) > 0) {
                        got_any = 1;
                        for (ssize_t bi = 0; bi < nr; bi++) {
                            if (buf[bi] == 3) { /* Ctrl-C byte */
                                got_interrupt = 1;
                                g_stop = 1;
                            } else if (buf[bi] == 15) { /* Ctrl-O byte */
                                n_toggle++;
                            } else if (buf[bi] == 27 && bi + 7 < nr && !memcmp(buf + bi, "\033[111;5u", 8)) {
                                n_toggle++;
                                bi += 7;
                            }
                        }
                    }
                    if (!got_any && nr == 0) tty_in_closed = 1;
                }
                if (pfds[idx_in].revents & (POLLERR | POLLHUP | POLLNVAL)) {
                    tty_in_closed = 1;
                }
            }

            if (got_interrupt) {
                g_stop = 0;
                drain_pipe_fd(g_sig_pipe[0]);
                if (abort_stage == 0) {
                    /* Stage 1: queue polite stop at next layer/token and show status in footer */
                    abort_stage = 1;
                    turn->abort_flag = 1;
                    ui.lf.stopping = 1;
                    cs.r.st.stopping = 1;
                    if (tty) {
                        live_footer_render(&ui.lf, &cs.r.st);
                        fflush(stdout);
                    }
                } else if (abort_stage == 1) {
                    /* Stage 2: aggressive abort; keep completed turn blocks, drop only active/last tool call */
                    abort_stage = 2;
                    turn->abort_flag = 2;
                    last_aggressive_abort_t = now();
                    ui_aggressive_abort = 1;
                    turn->keep_turn = ui.in_gen_phase ? 1 : 0;
                    if (tty) {
                        int active_extra = 0;
                        if (ui.in_gen_phase) {
                            if (cs.r.st.in_think && !cs.r.st.raw) {
                                active_extra = cs.r.st.think_rendered_lines;
                            } else if (ui.in_tool_call && !cs.r.st.raw) {
                                chat_block *ab = chat_log_active_tool(&cs.log);
                                if (ab) active_extra = ab->u.tool.tr.rendered_lines;
                            } else if (cs.r.st.col > 0 && cs.r.cols > 0) {
                                active_extra = (cs.r.st.col - 1) / cs.r.cols;
                            }
                        }
                        cs.r.extra_up += active_extra;
                        if (!ui.in_gen_phase) {
                            chat_log_truncate(&cs.log, turn_start_idx);
                        } else {
                            if (ui.in_tool_call || ui.lf.type == FOOTER_PP) {
                                for (int bi = cs.log.n_blocks - 1; bi >= turn_start_idx; bi--) {
                                    if (cs.log.blocks[bi].type == BLK_TOOL) {
                                        chat_log_truncate(&cs.log, bi);
                                        break;
                                    }
                                }
                            } else if (cs.r.st.in_think && cs.r.st.think_buf && cs.r.st.think_len > 0) {
                                log_add_think(&cs.log, cs.r.st.think_buf, cs.r.st.think_len, 0.0);
                            }
                            log_add_notice(&cs.log, "[aborted]", 0);
                        }
                        free(cs.r.st.think_buf);
                        cs.r.st.think_buf = NULL;
                        cs.r.st.in_think = 0;
                        cs.r.st.think_len = 0;
                        cs.r.st.think_cap = 0;
                        cs.r.st.think_rendered_lines = 0;
                        cs.r.st.stopping = 0;
                        chat_term_restore();
                        if (!raw) {
                            chat_renderer_redraw(&cs, NULL);
                        } else {
                            fputs("\n[aborted]\n", stdout);
                            fflush(stdout);
                        }
                    }
                    break;
                }
            }

            if (pfds[idx_ev].revents & (POLLIN | POLLHUP)) {
                drain_pipe_fd(turn->ev_pipe[0]);
                chat_ev_node *batch = chat_ev_q_pop_all(&turn->evq);
                while (batch) {
                    chat_ev_node *nxt = batch->next;
                    if (!raw && tty && batch->type == CEV_TOOL_STREAM) {
                        while (nxt && nxt->type == CEV_TOOL_STREAM) {
                            chat_ev_node_free(batch);
                            batch = nxt;
                            nxt = batch->next;
                        }
                    }
                    ui_handle_event(&ui, batch);
                    chat_ev_node_free(batch);
                    batch = nxt;
                }
            }

            if (tty) {
                int cur_cols = streamer_get_terminal_cols();
                int resized = (!raw && cur_cols >= 10 && cur_cols != cs.r.cols);
                if (!ui.in_gen_phase) {
                    if (n_toggle > 0) {
                        for (int k = 0; k < n_toggle; k++) cs.r.mode = (cs.r.mode + 1) % DISPLAY_MODE_COUNT;
                        cs.r.st.disp_mode = cs.r.mode;
                        if (!raw) {
                            chat_renderer_redraw(&cs, &ui);
                        } else {
                            live_footer_render(&ui.lf, &cs.r.st);
                        }
                    } else if (ui.lf.type == FOOTER_PP && ui.lf.u.pp.drawn) {
                        double tn = now();
                        if (tn - cs.r.st.t_last_stat >= 0.08) {
                            live_footer_render(&ui.lf, &cs.r.st);
                        }
                    }
                } else if (!raw && (n_toggle > 0 || resized)) {
                    for (int k = 0; k < n_toggle; k++) cs.r.mode = (cs.r.mode + 1) % DISPLAY_MODE_COUNT;
                    cs.r.st.disp_mode = cs.r.mode;
                    chat_renderer_redraw(&cs, &ui);
                } else if (ui.lf.type == FOOTER_PP && ui.lf.u.pp.drawn) {
                    double tn = now();
                    if (tn - cs.r.st.t_last_stat >= 0.08) {
                        live_footer_render(&ui.lf, &cs.r.st);
                    }
                } else if (ui.lf.type == FOOTER_GEN) {
                    double tn = now();
                    if (tn - cs.r.st.t_last_stat >= 0.08) {
                        live_footer_render(&ui.lf, &cs.r.st);
                    }
                }
            }
        }

        if (ui_aggressive_abort && tty) {
            if (tty) chat_term_restore();
            pending_turn = turn;
            if (tty) cs.r.conv_lines = line_tracker_phys_rows(&cs.r.lines, term_cols);
            continue;
        }
        pthread_join(turn->thr, NULL);
        lfm_session_set_abort(s, &g_stop);
        chat_ev_q_destroy(&turn->evq);
        close(turn->ev_pipe[0]);
        close(turn->ev_pipe[1]);
        n_staged = turn->n_staged_copy;
        chat_turn_worker_args wargs = turn->wargs;
        free(turn);
        if (tty) chat_term_restore();

        if (wargs.outcome == TURN_OUTCOME_ABORTED_PREFILL || wargs.outcome == TURN_OUTCOME_ERR_PREFILL) {
            if (mt && wargs.pre_turn_mt_node >= 0) {
                memtree_truncate_after(mt, wargs.pre_turn_mt_node);
            }
            if (tty) fputs("\0337\r\n\033[2K\0338", stdout);
            if (wargs.outcome == TURN_OUTCOME_ERR_PREFILL) {
                char ebuf[128];
                snprintf(ebuf, sizeof ebuf, "[context overflow or error (%d); use /reset or /undo]", wargs.err_rc);
                chat_emit_notice(&cs, ebuf, 0, tty);
                if (!tty) {
                    chat_log_truncate(&cs.log, turn_start_idx);
                    cs.r.lines.count = lines_count_pre;
                    cs.r.conv_lines = conv_lines_pre;
                }
            } else {
                if (tty) {
                    chat_emit_notice(&cs, "[interrupted]", 0, 1);
                    cs.r.conv_lines = line_tracker_phys_rows(&cs.r.lines, term_cols);
                } else {
                    chat_log_truncate(&cs.log, turn_start_idx);
                    cs.r.lines.count = lines_count_pre;
                    cs.r.conv_lines = conv_lines_pre;
                }
            }
            if (wargs.outcome == TURN_OUTCOME_ABORTED_PREFILL && g_stop && !tty) break;
            continue;
        }

        chat_log_push_turn(&cs.log, turn_start_idx);
        if (wargs.ink_effort_target[0]) {
            snprintf(cs.active_ink_effort_val, sizeof cs.active_ink_effort_val,
                     "%s", wargs.ink_effort_target);
        }
        LFM_DA_RESERVE(history, cap_hist, n_hist + 1);
        if (n_hist < cap_hist && history) {
            history[n_hist].tok_hist_len = wargs.pre_turn_hist_len;
            history[n_hist].mt_node = wargs.pre_turn_mt_node;
            snprintf(history[n_hist].ink_effort_val, sizeof history[n_hist].ink_effort_val,
                     "%s", wargs.ink_effort_before);
            history[n_hist++].ck = wargs.turn_ck;
        } else {
            lfm_ckpt_free(wargs.turn_ck);
        }

        if (ui.in_gen_phase) streamer_finish(&cs.r.st);
        if (wargs.outcome == TURN_OUTCOME_ERR_TOOL_PREFILL && tty) {
            fputs("\0337\r\n\033[2K\0338", stdout);
            chat_emit_notice(&cs, "[context overflow during tool response]", 0, 1);
        } else if (wargs.outcome == TURN_OUTCOME_ABORTED_GEN && tty) {
            chat_emit_notice(&cs, "[interrupted]", 0, 1);
        } else if (wargs.outcome == TURN_OUTCOME_OK && !wargs.hit_eos && tty) {
            char smsg[96];
            snprintf(smsg, sizeof smsg, "[stopped: context full (%d)]", ctx);
            chat_emit_notice(&cs, smsg, 0, 1);
        }

        if (ui.in_gen_phase) {
            int has_text = 0;
            for (int i = ui.turn_block0; i < cs.log.n_blocks; i++) {
                if (cs.log.blocks[i].type == BLK_TEXT && cs.log.blocks[i].u.text.len > 0) {
                    has_text = 1;
                    break;
                }
            }
            if (!has_text && cs.log.n_blocks > ui.turn_block0 &&
                cs.log.blocks[cs.log.n_blocks - 1].type == BLK_THINK) {
                chat_block *last_b = &cs.log.blocks[cs.log.n_blocks - 1];
                if (last_b->u.think.text && last_b->u.think.len > 0) {
                    char *txt = last_b->u.think.text;
                    int tlen = last_b->u.think.len;
                    int tcap = last_b->u.think.cap;
                    last_b->type = BLK_TEXT;
                    last_b->u.text.text = txt;
                    last_b->u.text.len = tlen;
                    last_b->u.text.cap = tcap;
                    if (tty && !raw) {
                        cs.r.show_mode_msg = 0;
                        chat_renderer_redraw(&cs, NULL);
                        cs.r.st.conv_lines = cs.r.conv_lines;
                    }
                }
            }
        }

        double t2 = wargs.t2;
        int stat_pp_toks = (ui.in_gen_phase && cs.r.st.pp_toks > 0) ? cs.r.st.pp_toks : wargs.pp_toks;
        double stat_pp_speed = (ui.in_gen_phase && cs.r.st.pp_toks > 0)
                                   ? cs.r.st.pp_speed
                                   : ((wargs.t1 > wargs.t0) ? (wargs.pp_toks / (wargs.t1 - wargs.t0)) : 0.0);
        int final_gen = wargs.gen_toks;
        double tg_spd = final_gen > 0 ? final_gen / (t2 - wargs.t1) : 0.0;
        if (tty && (ui.in_gen_phase || final_gen > 0)) {
            char sbuf[256];
            streamer_format_footer(sbuf, sizeof sbuf, stat_pp_toks, stat_pp_speed,
                                   final_gen, tg_spd,
                                   wargs.spec_accept, wargs.spec_draft,
                                   wargs.mtp_accept, wargs.mtp_draft,
                                   wargs.final_ctx_pos, ctx);
            fprintf(stdout, "\033[2m%s\033[0m\n", sbuf);
            fflush(stdout);
            line_tracker_push(&cs.r.lines, utf8_visible_cols(sbuf, (int)strlen(sbuf)));
            log_add_stats(&cs.log, stat_pp_toks, stat_pp_speed, final_gen, tg_spd,
                          wargs.spec_draft, wargs.spec_accept,
                          wargs.mtp_draft, wargs.mtp_accept,
                          wargs.final_ctx_pos, ctx);
        }
        if (tty && tools_vfs_count() > 0) {
            int pvc = tools_vfs_count();
            char pvbuf[160];
            snprintf(pvbuf, sizeof pvbuf, "[%d pending write%s — /approve (/ok) to apply, /diff, /discard]",
                     pvc, pvc == 1 ? "" : "s");
            chat_emit_notice(&cs, pvbuf, 1, 0);
        }
        cs.r.conv_lines = line_tracker_phys_rows(&cs.r.lines, cs.r.cols);
        int term_rows = streamer_get_terminal_rows();
        if (term_rows > 1 && cs.r.conv_lines >= term_rows - 1) {
            cs.r.scrolled_viewport = 1;
        }
        if (g_stop && !tty) break;
    }

    join_pending_turn(&pending_turn, s, &cs, &n_staged, &history, &n_hist, &cap_hist, 0);
    chat_log_free(&cs.log);
    line_tracker_free(&cs.r.lines);
    g_chat_ctx = NULL;
    if (g_sig_pipe[0] >= 0) { close(g_sig_pipe[0]); g_sig_pipe[0] = -1; }
    if (g_sig_pipe[1] >= 0) { close(g_sig_pipe[1]); g_sig_pipe[1] = -1; }

    if (hist_path[0]) {
        write_history(hist_path);
        history_truncate_file(hist_path, 1000);
    }
    while (n_hist > 0) lfm_ckpt_free(history[--n_hist].ck);
    free(history);
    if (mt) {
        tools_set_memtree(NULL);
        memtree_free(mt);
    }
    lfm_ckpt_free(pre_effort_ckpt);
    lfm_ckpt_free(base_ckpt);
    if (tty) fprintf(stderr, "\033]0;\007");
    clear_staged_images(staged_imgs, &n_staged);
    lfm_vision_close(vis);
    free(spec_lg); free(conv_snaps); free(cs.tok_hist);
    free(lg); lfm_tok_free(tk); lfm_session_free(s); lfm_dspark_free(dspark_m); lfm_engine_free(e);
    return 0;
}

