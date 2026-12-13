#include "ui_int.h"
#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

const char *display_mode_name(display_mode mode) {
    switch (mode) {
        case DISPLAY_MODE_STANDARD: return "standard";
        case DISPLAY_MODE_FULL:     return "full";
        case DISPLAY_MODE_COMPACT:  return "compact";
        default:                    return "standard";
    }
}

int display_mode_parse(const char *str, display_mode *out) {
    if (!str) return -1;
    if (!strcasecmp(str, "standard")) { if (out) *out = DISPLAY_MODE_STANDARD; return 0; }
    if (!strcasecmp(str, "full"))     { if (out) *out = DISPLAY_MODE_FULL; return 0; }
    if (!strcasecmp(str, "compact"))  { if (out) *out = DISPLAY_MODE_COMPACT; return 0; }
    return -1;
}

markdown_palette streamer_get_palette(int is_light, int is_dim) {
    static const markdown_palette pal_tbl[2][2] = {
        {
            { 0, "", HEADING_STYLE, HEADING_RESET, CODE_STYLE_DARK,  CODE_RESET, "\033[1m", "\033[22m", "\033[3m", "\033[23m" },
            { 0, "", HEADING_STYLE, HEADING_RESET, CODE_STYLE_LIGHT, CODE_RESET, "\033[1m", "\033[22m", "\033[3m", "\033[23m" },
        },
        {
            { 1, "\033[2m", "\033[2;1;38;2;230;230;230;48;2;45;75;130m", "\033[22;39;49;2m",
              "\033[2;48;2;40;44;52;38;2;190;190;190m", "\033[49;39;2m", "\033[1m", "\033[22;2m", "\033[3m", "\033[23;2m" },
            { 1, "\033[2m", "\033[2;1;38;2;230;230;230;48;2;45;75;130m", "\033[22;39;49;2m",
              "\033[2;48;2;230;230;230;38;2;60;60;60m", "\033[49;39;2m", "\033[1m", "\033[22;2m", "\033[3m", "\033[23;2m" },
        },
    };
    return pal_tbl[is_dim ? 1 : 0][is_light ? 1 : 0];
}

const char *streamer_spec_bg_ex(spec_src_t src, int is_light, int is_dim, int is_code) {
    static const char *const tbl[2][3][2][2] = {
        {
            { { "\033[48;2;96;58;18m", "\033[48;2;72;44;16m" },
              { "\033[48;2;255;205;145m", "\033[48;2;252;222;185m" } },
            { { "\033[48;2;26;58;32m", "\033[48;2;22;44;26m" },
              { "\033[48;2;222;246;224m", "\033[48;2;237;248;238m" } },
            { { "\033[48;2;64;52;20m", "\033[48;2;48;40;18m" },
              { "\033[48;2;255;240;185m", "\033[48;2;255;245;210m" } },
        },
        {
            { { "\033[48;2;70;54;38m", "\033[48;2;53;43;33m" },
              { "\033[48;2;246;223;198m", "\033[48;2;242;230;216m" } },
            { { "\033[48;2;36;55;45m", "\033[48;2;30;44;38m" },
              { "\033[48;2;228;241;229m", "\033[48;2;234;240;234m" } },
            { { "\033[48;2;51;47;39m", "\033[48;2;40;37;33m" },
              { "\033[48;2;246;241;230m", "\033[48;2;243;241;234m" } },
        }
    };
    if (src < SPEC_SRC_NGRAM || src > SPEC_SRC_NGRAM_MATCH) return "";
    return tbl[is_code ? 1 : 0][src - 1][is_light ? 1 : 0][is_dim ? 1 : 0];
}

const char *streamer_spec_bg(spec_src_t src, int is_light, int is_dim) {
    return streamer_spec_bg_ex(src, is_light, is_dim, 0);
}

static md_line_state md_snapshot_state(const chat_streamer *st) {
    md_line_state s = {
        st->is_bold, st->is_italic, st->in_inline_code, st->in_code_block,
        st->code_line_start, st->is_heading, st->at_line_start, st->col
    };
    return s;
}

void md_tail_reset(chat_streamer *st) {
    if (!st) return;
    st->md_tail[0].len = 0;
    st->md_tail[0].vis_rows = 0;
    st->md_tail[1].len = 0;
    st->md_tail[1].vis_rows = 0;
    st->md_tail[1].state = md_snapshot_state(st);
    st->md_cur_rows = 0;
}

void md_tail_free(chat_streamer *st) {
    if (!st) return;
    for (int i = 0; i < 2; i++) {
        free(st->md_tail[i].buf);
        free(st->md_tail[i].src);
        st->md_tail[i].buf = NULL;
        st->md_tail[i].src = NULL;
        st->md_tail[i].len = 0;
        st->md_tail[i].cap = 0;
        st->md_tail[i].vis_rows = 0;
    }
    st->md_cur_rows = 0;
}

static void md_tail_append(chat_streamer *st, const char *p, const uint8_t *src, int len) {
    if (!st || !p || len <= 0) return;
    md_tail_line *tl = &st->md_tail[1];
    if (tl->len + len > tl->cap) {
        int new_cap = tl->cap ? tl->cap : 256;
        while (new_cap < tl->len + len) new_cap *= 2;
        char *nb = (char *)realloc(tl->buf, (size_t)new_cap);
        uint8_t *ns = (uint8_t *)realloc(tl->src, (size_t)new_cap);
        if (!nb || !ns) {
            if (nb) tl->buf = nb;
            if (ns) tl->src = ns;
            return;
        }
        tl->buf = nb;
        tl->src = ns;
        tl->cap = new_cap;
    }
    memcpy(tl->buf + tl->len, p, (size_t)len);
    if (src) memcpy(tl->src + tl->len, src, (size_t)len);
    else memset(tl->src + tl->len, SPEC_SRC_NONE, (size_t)len);
    tl->len += len;
}

static void md_tail_rotate(chat_streamer *st) {
    st->md_tail[1].vis_rows = st->md_cur_rows;
    md_tail_line tmp = st->md_tail[0];
    st->md_tail[0] = st->md_tail[1];
    st->md_tail[1] = tmp;
    st->md_tail[1].len = 0;
    st->md_tail[1].vis_rows = 0;
    st->md_tail[1].state = md_snapshot_state(st);
    st->md_cur_rows = 0;
}

void md_tail_record_step(chat_streamer *st, const char *start, const uint8_t *src, int len) {
    if (!st->display_spec || !st->tty || st->raw || st->in_think || st->md_replay || len <= 0) return;
    md_tail_append(st, start, src, len);
    if (start[len - 1] == '\n') md_tail_rotate(st);
}

void md_emit_on_text(chat_streamer *st, const char *p, const uint8_t *src_p, int len) {
    if (len <= 0) return;
    if (st->on_text_src_cb) st->on_text_src_cb(st->text_user, p, src_p, len);
    else if (st->on_text_cb) st->on_text_cb(st->text_user, p, len);
}

void streamer_emit_raw_with_spec_bg(chat_streamer *st, const char *s, const uint8_t *src_p, int len, int is_dim) {
    if (len <= 0) return;
    if (!st->display_spec || !st->tty) {
        fwrite(s, 1, (size_t)len, st->out);
        return;
    }
    int i = 0;
    while (i < len) {
        if (s[i] == '\n') { fputc('\n', st->out); i++; continue; }
        spec_src_t cur = src_p ? (spec_src_t)src_p[i] : SPEC_SRC_NONE;
        int j = i + 1;
        while (j < len && s[j] != '\n' && (src_p ? (spec_src_t)src_p[j] : SPEC_SRC_NONE) == cur) j++;
        if (cur != SPEC_SRC_NONE) {
            fputs(streamer_spec_bg(cur, st->is_light, is_dim), st->out);
            fwrite(s + i, 1, (size_t)(j - i), st->out);
            fputs("\033[49m", st->out);
        } else {
            fwrite(s + i, 1, (size_t)(j - i), st->out);
        }
        i = j;
    }
}

void streamer_mark_recent_src(chat_streamer *st, int n_bytes, spec_src_t src) {
    if (!st || n_bytes <= 0) return;
    if (st->in_think) {
        if (!st->think_src || st->think_len <= 0) return;
        int start = st->think_len - n_bytes;
        if (start < 0) start = 0;
        for (int i = start; i < st->think_len; i++) {
            if (st->think_src[i] == SPEC_SRC_NONE) st->think_src[i] = (uint8_t)src;
        }
        return;
    }
    if (!st->display_spec || !st->tty || st->raw || st->md_replay) return;

    int rem = n_bytes, changed_cur = 0, changed_prev = 0;
    int len1 = st->md_tail[1].len;
    if (len1 > 0 && st->md_tail[1].src) {
        int take1 = (rem < len1) ? rem : len1;
        for (int i = len1 - take1; i < len1; i++) {
            if (st->md_tail[1].src[i] == SPEC_SRC_NONE) {
                st->md_tail[1].src[i] = (uint8_t)src;
                changed_cur = 1;
            }
        }
        rem -= take1;
    }
    if (rem > 0 && st->md_tail[0].len > 0 && st->md_tail[0].src) {
        int len0 = st->md_tail[0].len;
        int take0 = (rem < len0) ? rem : len0;
        for (int i = len0 - take0; i < len0; i++) {
            if (st->md_tail[0].src[i] == SPEC_SRC_NONE) {
                st->md_tail[0].src[i] = (uint8_t)src;
                changed_prev = 1;
            }
        }
    }
    if (!changed_cur && !changed_prev) return;

    int start_idx = changed_prev ? 0 : 1;
    int lines_up = (start_idx == 0) ? (st->md_tail[0].vis_rows + st->md_cur_rows) : st->md_cur_rows;
    int term_rows = streamer_get_terminal_rows();
    if (term_rows > 2 && lines_up >= term_rows - 2) {
        if (start_idx == 0) { start_idx = 1; lines_up = st->md_cur_rows; }
        if (lines_up >= term_rows - 2 || (start_idx == 1 && !changed_cur)) return;
    }

    streamer_sync_begin(st);
    if (lines_up > 0) fprintf(st->out, "\033[0m\033[%dA\r\033[J", lines_up);
    else fputs("\033[0m\r\033[J", st->out);

    chat_streamer rep;
    memset(&rep, 0, sizeof rep);
    rep.out = st->out;
    rep.tty = 1;
    rep.cols = st->cols;
    rep.is_light = st->is_light;
    rep.display_spec = 1;
    rep.md_replay = 1;
    rep.think_open = st->think_open;
    rep.think_close = st->think_close;

    const md_line_state *init_s = &st->md_tail[start_idx].state;
    rep.is_bold = init_s->in_bold;
    rep.is_italic = init_s->in_italic;
    rep.in_inline_code = init_s->in_inline_code;
    rep.in_code_block = init_s->in_code_block;
    rep.code_line_start = init_s->code_line_start;
    rep.is_heading = init_s->in_heading;
    rep.at_line_start = init_s->at_line_start;
    rep.col = init_s->col;

    streamer_reapply_styles(&rep);
    for (int idx = start_idx; idx <= 1; idx++) {
        const md_tail_line *tl = &st->md_tail[idx];
        int pos = 0;
        while (pos < tl->len) {
            uint8_t s = tl->src[pos];
            int run = 1;
            while (pos + run < tl->len && tl->src[pos + run] == s) run++;
            streamer_write_ex(&rep, tl->buf + pos, run, (spec_src_t)s);
            pos += run;
        }
    }

    st->col = rep.col;
    st->at_line_start = rep.at_line_start;
    streamer_draw_footer(st, st->gen);
    streamer_sync_end(st);
    fflush(st->out);
}

static void streamer_update_code_spec_bg(FILE *out, spec_src_t cs, spec_src_t *active_bg,
                                         int is_light, int is_dim, const char *code_style) {
    if (cs == *active_bg) return;
    if (cs != SPEC_SRC_NONE) fputs(streamer_spec_bg_ex(cs, is_light, is_dim, 1), out);
    else fputs(code_style, out);
    *active_bg = cs;
}

const char *streamer_code_style(const chat_streamer *st) {
    return (st && !st->is_light) ? CODE_STYLE_DARK : CODE_STYLE_LIGHT;
}

void streamer_reapply_styles(chat_streamer *st) {
    if (!st->tty) return;
    markdown_palette pal = streamer_get_palette(st->is_light, st->in_think);
    if (pal.base_style[0]) fputs(pal.base_style, st->out);
    if (st->is_heading) fputs(pal.heading_style, st->out);
    if (st->is_bold) fputs(pal.bold_style, st->out);
    if (st->is_italic || st->italic_caption) fputs(pal.italic_style, st->out);
    if (st->dim_literal) fputs("\033[2m", st->out);
    if (st->in_inline_code || st->in_code_block) fputs(pal.code_style, st->out);
}

void streamer_clear_footer(chat_streamer *st) {
    if (!st || !st->tty) return;
    streamer_sync_begin(st);
    fputs("\033[0m\r\n\033[2K", st->out);
    term_move_back_up(st->out, st->col, st->cols);
    fputs("\033[0m", st->out);
    streamer_reapply_styles(st);
    streamer_sync_end(st);
}

void streamer_newline(chat_streamer *st) {
    if (st->tty) {
        if (st->is_heading) {
            markdown_palette pal = streamer_get_palette(st->is_light, st->in_think);
            if (!st->raw) { fputc(' ', st->out); st->col++; }
            fputs(pal.heading_reset, st->out);
            st->is_heading = 0;
        }
        if (st->raw) fputs("\033[0m\r\n\033[2K", st->out);
        else fputs("\033[0m\r\n\033[2K\r\n\033[A\r", st->out);
        streamer_reapply_styles(st);
    } else {
        fputc('\n', st->out);
    }
    if (st->lt) line_tracker_push(st->lt, st->col);
    st->total_lines++;
    st->conv_lines++;
    if (st->display_spec && st->tty && !st->raw && !st->in_think && !st->md_replay) st->md_cur_rows++;
    st->col = 0;
    st->at_line_start = 1;
    st->is_heading = 0;
}

void streamer_draw_pp_progress_ex(chat_streamer *st, int cur, int total, double t0, int ctx_pos, int max_ctx,
                                  int chunk_off, int chunk_n, int cur_layer, int n_layers, double chunk_t0) {
    if (!st || !st->tty || total <= 0) return;
    if (st->pp_cb) {
        st->pp_cb(st->pp_user, cur, total, t0, ctx_pos, max_ctx);
        return;
    }
    double tn = streamer_now();
    double dt = tn - t0;
    if (dt < 0.0) dt = 0.0;
    double chunk_dt = (chunk_t0 > 0.0) ? (tn - chunk_t0) : dt;
    if (chunk_dt < 0.0) chunk_dt = 0.0;

    double measured_tps = (dt > 0.002 && cur > 0) ? (cur / dt) : 0.0;
    double prior_tps = st->pp_est_tps;
    double eff_tps = 0.0;
    if (cur > 0 && measured_tps > 0.0) {
        if (prior_tps > 0.0 && total > 0) {
            double w = (double)cur / (double)total;
            if (w < 0.0) w = 0.0;
            if (w > 1.0) w = 1.0;
            if (dt > 0.12 && w < 0.5) w = 0.5;
            eff_tps = (1.0 - w) * prior_tps + w * measured_tps;
        } else {
            eff_tps = measured_tps;
        }
    } else {
        eff_tps = prior_tps;
    }
    double speed = (cur > 0 && measured_tps > 0.0) ? measured_tps : eff_tps;

    int bar_cur = cur;
    if (bar_cur == 0 && dt > 0.0 && eff_tps > 0.0 && total > 1) {
        bar_cur = (int)(dt * eff_tps);
        if (bar_cur >= total) bar_cur = total - 1;
    }

    char time_part[64] = { 0 };
    if (eff_tps > 0.0 && total > 0) {
        int rem_toks = (total > cur) ? (total - cur) : 0;
        double rem_s = (double)rem_toks / eff_tps;
        double est_total_s = (cur > 0) ? (dt + rem_s) : ((double)total / eff_tps);
        if (est_total_s < dt) est_total_s = dt;
        snprintf(time_part, sizeof time_part, " %.1fs/~%.1fs", dt, est_total_s);
    }
    const char *stop_part = st->stopping ? " | stopping... (Ctrl+C to abort)" : "";
    char spd_part[32];
    if (cur > 0 && measured_tps > 0.0) snprintf(spd_part, sizeof spd_part, "%.1f", speed);
    else                               snprintf(spd_part, sizeof spd_part, "~%.1f", speed);

    int show_layer_detail = (chunk_dt >= 0.5 || dt >= 0.5) &&
                            (n_layers > 0 && cur_layer > 0 && chunk_n > 1);
    char tok_part[96];
    if (show_layer_detail) {
        snprintf(tok_part, sizeof tok_part, "%d (+ %d \xc3\x97 %d/%d) / %d",
                 chunk_off, chunk_n, cur_layer, n_layers, total);
    } else {
        snprintf(tok_part, sizeof tok_part, "%d/%d", cur, total);
    }

    char suffix[256];
    snprintf(suffix, sizeof suffix, "%s %s @ %s tok/s | ctx %d/%d%s]",
             time_part, tok_part, spd_part, ctx_pos, max_ctx, stop_part);

    int bar_width = term_clamp_bar_width(st->cols, "[pp ", suffix, 20);

    double solid_toks = 0.0, chunk_end_toks = 0.0;
    int active_lv = 0;
    if (cur_layer > 0 && n_layers > 0 && chunk_n > 0) {
        solid_toks = (double)chunk_off;
        chunk_end_toks = (double)chunk_off + (double)chunk_n;
        active_lv = (cur_layer * 8) / n_layers;
        if (active_lv < 0) active_lv = 0;
        if (active_lv > 8) active_lv = 8;
    } else {
        solid_toks = (double)bar_cur;
        chunk_end_toks = solid_toks;
    }
    if (solid_toks < 0.0) solid_toks = 0.0;
    if (solid_toks > (double)total) solid_toks = (double)total;
    if (chunk_end_toks < solid_toks) chunk_end_toks = solid_toks;
    if (chunk_end_toks > (double)total) chunk_end_toks = (double)total;

    double solid_frac = (total > 0) ? (solid_toks / (double)total) : 0.0;
    double active_end_frac = (total > 0) ? (chunk_end_toks / (double)total) : 0.0;

    const char *bar_bg = streamer_vbar_bg(st->is_light);
    char bar[256];
    streamer_format_vbar(bar, sizeof bar, bar_width, solid_frac, active_end_frac, active_lv);

    if (st->cols > 1) {
        int max_total = st->cols - 1;
        int cur_total = 4 + bar_width + utf8_visible_cols(suffix, (int)strlen(suffix));
        if (cur_total > max_total) {
            int max_suf = max_total - 4 - bar_width;
            if (max_suf < 0) max_suf = 0;
            int vis = 0, byte_i = 0, slen = (int)strlen(suffix);
            while (byte_i < slen) {
                int clen = utf8_char_len((unsigned char)suffix[byte_i]);
                if (byte_i + clen > slen || vis + 1 > max_suf) break;
                vis++;
                byte_i += clen;
            }
            suffix[byte_i] = '\0';
        }
    }

    streamer_sync_begin(st);
    fprintf(st->out, "\033[0m\r\n\033[2K\033[2m[pp %s%s\033[49m%s\033[0m", bar_bg, bar, suffix);
    term_move_back_up(st->out, st->col, st->cols);
    streamer_reapply_styles(st);
    fprintf(st->out, "\033]0;lfmolith chat [pp %d/%d%s | %s tok/s]\007", cur, total, time_part, spd_part);
    streamer_sync_end(st);
    st->t_last_stat = tn;
}

void streamer_draw_pp_progress(chat_streamer *st, int cur, int total, double t0, int ctx_pos, int max_ctx) {
    streamer_draw_pp_progress_ex(st, cur, total, t0, ctx_pos, max_ctx, cur, 0, 0, 0, t0);
}

void streamer_draw_footer_ex(chat_streamer *st, int gen, int on_cur_line) {
    if (!st->tty) return;
    st->gen = gen;
    if (st->in_think && !st->raw) {
        streamer_render_think(st);
        return;
    }
    double tn = streamer_now();
    double tps = (tn > st->t_start && gen > 0) ? gen / (tn - st->t_start) : 0.0;
    int pos = (st->get_pos_fn && st->session_ptr) ? st->get_pos_fn(st->session_ptr) : 0;
    char fbuf[320];
    streamer_format_footer(fbuf, sizeof fbuf, st->pp_toks, st->pp_speed, gen, tps,
                           st->spec_accept, st->spec_draft,
                           st->mtp_accept, st->mtp_draft, pos, st->ctx);
    if (st->stopping) {
        size_t flen = strlen(fbuf);
        if (flen > 0 && fbuf[flen - 1] == ']') {
            snprintf(fbuf + flen - 1, sizeof(fbuf) - (flen - 1), " | stopping... (Ctrl+C to abort)]");
        }
    }
    int flen = (int)strlen(fbuf);
    if (st->cols > 1 && flen > st->cols - 1) flen = st->cols - 1;
    streamer_sync_begin(st);
    if (on_cur_line) {
        fprintf(st->out, "\033[0m\r\033[2K\033[2m%.*s\033[0m\r", flen, fbuf);
        int c = term_effective_col(st->col, st->cols);
        if (c > 0) fprintf(st->out, "\033[%dC", c);
    } else {
        fprintf(st->out, "\033[0m\r\n\033[2K\033[2m%.*s\033[0m", flen, fbuf);
        term_move_back_up(st->out, st->col, st->cols);
    }
    streamer_reapply_styles(st);
    fprintf(st->out, "\033]0;%s [%.1f tok/s | ctx %d/%d]\007",
            st->title ? st->title : "lfmolith chat", tps, pos, st->ctx);
    streamer_sync_end(st);
    st->t_last_stat = tn;
}

void streamer_draw_footer(chat_streamer *st, int gen) {
    streamer_draw_footer_ex(st, gen, 0);
}

static int utf8_wrap_break(const char *p, int line_len, int max_w) {
    int i = 0, cols = 0, last_space = -1, last_space_cols = 0;
    while (i < line_len) {
        unsigned char c = (unsigned char)p[i];
        if (c == '\033') { i = utf8_skip_ansi_seq(p, i, line_len); continue; }
        int clen = utf8_char_len(c);
        if (i + clen > line_len) clen = line_len - i;
        int w = (c >= 0x20) ? 1 : 0;
        if (cols + w > max_w && i > 0) {
            if (cols == max_w && (c == ' ' || c == '\t')) return i;
            if (last_space > 0 && last_space_cols >= max_w / 2) return last_space;
            return i;
        }
        if (c == ' ' || c == '\t') { last_space = i; last_space_cols = cols; }
        cols += w;
        i += clen;
    }
    return line_len;
}

int streamer_wrap_rows(const char *text, int text_len, int max_w, think_text_row *rows, int max_rows, int *total_rows_out) {
    if (total_rows_out) *total_rows_out = 0;
    if (text_len <= 0 || max_w <= 0) return 0;
    int n = 0, total = 0;
    const char *p = text, *end = text + text_len;

    while (p < end) {
        const char *rp = p;
        int rlen = 0;
        if (*p == '\n') {
            p++;
        } else {
            const char *nl = memchr(p, '\n', (size_t)(end - p));
            int line_len = nl ? (int)(nl - p) : (int)(end - p);
            if (utf8_visible_cols(p, line_len) <= max_w) {
                rlen = line_len;
                p += line_len;
                if (p < end && *p == '\n') p++;
            } else {
                rlen = utf8_wrap_break(p, line_len, max_w);
                p += rlen;
                while (p < end && (*p == ' ' || *p == '\t')) p++;
            }
        }
        total++;
        if (n < max_rows) {
            rows[n].p = rp;
            rows[n].len = rlen;
            n++;
        } else {
            memmove(rows, rows + 1, sizeof(think_text_row) * (size_t)(max_rows - 1));
            rows[max_rows - 1].p = rp;
            rows[max_rows - 1].len = rlen;
        }
    }
    if (total_rows_out) *total_rows_out = total;
    return n;
}

void streamer_render_markdown_slice_src(FILE *out, const char *p, const uint8_t *src, int len,
                                        const markdown_palette *pal, int at_line_start, int is_light) {
    if (len <= 0) return;
    const char *orig_p = p, *end = p + len;
    int in_code = 0, in_bold = 0, in_italic = 0, in_heading = 0;
    spec_src_t active_bg = SPEC_SRC_NONE;

    if (at_line_start) {
        const char *sp = p;
        while (sp < end && (*sp == ' ' || *sp == '\t') && (sp - p) < 4) sp++;
        if (sp < end && *sp == '#') {
            const char *hp = sp;
            while (hp < end && *hp == '#') hp++;
            if (hp < end && *hp == ' ') {
                in_heading = 1;
                while (p < sp) fputc(*p++, out);
                fputs(pal->heading_style, out);
                fputc(' ', out);
                while (p <= hp) fputc(*p++, out);
            }
        } else if (sp < end && (*sp == '*' || *sp == '-') && sp + 1 < end && sp[1] == ' ') {
            while (p < sp) fputc(*p++, out);
            if (src) {
                spec_src_t bs = (spec_src_t)src[sp - orig_p];
                if (bs != SPEC_SRC_NONE) { fputs(streamer_spec_bg(bs, is_light, pal->is_dim), out); active_bg = bs; }
            }
            fputs("• ", out);
            p = sp + 2;
        }
    }

    while (p < end) {
        if (*p == '`' && !in_heading) {
            if (!in_code && active_bg != SPEC_SRC_NONE) fputs("\033[49m", out);
            active_bg = SPEC_SRC_NONE;
            p++;
            in_code = !in_code;
            fputs(in_code ? pal->code_style : pal->code_reset, out);
            continue;
        }
        if (in_code) {
            if (src) streamer_update_code_spec_bg(out, (spec_src_t)src[p - orig_p], &active_bg, is_light, pal->is_dim, pal->code_style);
            fputc(*p++, out);
            continue;
        }
        if (end - p >= 2 && p[0] == '*' && p[1] == '*') {
            p += 2;
            in_bold = !in_bold;
            fputs(in_bold ? pal->bold_style : pal->bold_reset, out);
            continue;
        }
        if (*p == '*' || (*p == '_' && !(p > orig_p && isalnum((unsigned char)*(p - 1)) && p + 1 < end && isalnum((unsigned char)*(p + 1))))) {
            p++;
            in_italic = !in_italic;
            fputs(in_italic ? pal->italic_style : pal->italic_reset, out);
            continue;
        }
        if (src && !in_heading) {
            spec_src_t cs = (spec_src_t)src[p - orig_p];
            if (cs != active_bg) {
                if (active_bg != SPEC_SRC_NONE) fputs("\033[49m", out);
                if (cs != SPEC_SRC_NONE) fputs(streamer_spec_bg(cs, is_light, pal->is_dim), out);
                active_bg = cs;
            }
        }
        fputc(*p++, out);
    }

    if (active_bg != SPEC_SRC_NONE) fputs("\033[49m", out);
    if (in_code) fputs(pal->code_reset, out);
    if (in_bold) fputs(pal->bold_reset, out);
    if (in_italic) fputs(pal->italic_reset, out);
    if (in_heading) { fputc(' ', out); fputs(pal->heading_reset, out); }
}

void streamer_render_markdown_slice(FILE *out, const char *p, int len, const markdown_palette *pal, int at_line_start) {
    streamer_render_markdown_slice_src(out, p, NULL, len, pal, at_line_start, 0);
}

void streamer_append_think_src(chat_streamer *st, const char *p, const uint8_t *src, int len) {
    if (len <= 0) return;
    if (st->think_len + len + 1 > st->think_cap) {
        int new_cap = st->think_cap ? st->think_cap : 1024;
        while (new_cap < st->think_len + len + 1) new_cap *= 2;
        char *nb = (char *)realloc(st->think_buf, (size_t)new_cap);
        if (!nb) return;
        st->think_buf = nb;
        uint8_t *ns = (uint8_t *)realloc(st->think_src, (size_t)new_cap);
        if (ns) st->think_src = ns;
        st->think_cap = new_cap;
    }
    memcpy(st->think_buf + st->think_len, p, (size_t)len);
    if (st->think_src) {
        if (src) memcpy(st->think_src + st->think_len, src, (size_t)len);
        else memset(st->think_src + st->think_len, (uint8_t)st->cur_spec_src, (size_t)len);
    }
    st->think_len += len;
    st->think_buf[st->think_len] = 0;
}

void streamer_append_think(chat_streamer *st, const char *p, int len) {
    streamer_append_think_src(st, p, NULL, len);
}

static void render_think_rows_src(FILE *out, const char *hg, const markdown_palette *pal,
                                  const think_text_row *rows, int n, int total_rows,
                                  term_line_tracker *lt, const char *tp, const uint8_t *tsrc, int is_light) {
    for (int i = 0; i < n; i++) {
        const uint8_t *rsrc = (tsrc && tp) ? (tsrc + (rows[i].p - tp)) : NULL;
        if (i == 0) {
            if (total_rows >= 5) {
                int skip = utf8_skip_chars(rows[0].p, rows[0].len, 3);
                fprintf(out, "\033[30m%s\033[0m\033[2m ...", hg);
                streamer_render_markdown_slice_src(out, rows[0].p + skip, rsrc ? rsrc + skip : NULL,
                                                   rows[0].len - skip, pal, 0, is_light);
                fputs("\033[0m\n", out);
                if (lt) line_tracker_push(lt, 5 + utf8_visible_cols(rows[0].p + skip, rows[0].len - skip));
            } else {
                fprintf(out, "\033[30m%s\033[0m\033[2m ", hg);
                streamer_render_markdown_slice_src(out, rows[i].p, rsrc, rows[i].len, pal, 1, is_light);
                fputs("\033[0m\n", out);
                if (lt) line_tracker_push(lt, 2 + utf8_visible_cols(rows[i].p, rows[i].len));
            }
        } else {
            fputs("\033[2m  ", out);
            streamer_render_markdown_slice_src(out, rows[i].p, rsrc, rows[i].len, pal, 1, is_light);
            fputs("\033[0m\n", out);
            if (lt) line_tracker_push(lt, 2 + utf8_visible_cols(rows[i].p, rows[i].len));
        }
    }
}

static void render_think_live_footer(chat_streamer *st, double tn) {
    double tps = (tn > st->t_start && st->gen > 0) ? st->gen / (tn - st->t_start) : 0.0;
    int pos = (st->get_pos_fn && st->session_ptr) ? st->get_pos_fn(st->session_ptr) : 0;
    char fbuf[320];
    streamer_format_footer(fbuf, sizeof fbuf, st->pp_toks, st->pp_speed, st->gen, tps,
                           st->spec_accept, st->spec_draft,
                           st->mtp_accept, st->mtp_draft, pos, st->ctx);
    if (st->stopping) {
        size_t flen = strlen(fbuf);
        if (flen > 0 && fbuf[flen - 1] == ']') {
            snprintf(fbuf + flen - 1, sizeof(fbuf) - (flen - 1), " | stopping... (Ctrl+C to abort)]");
        }
    }
    fprintf(st->out, "\033[2m%s\033[0m", fbuf);
    fprintf(st->out, "\033]0;%s [%.1f tok/s | ctx %d/%d]\007",
            st->title ? st->title : "lfmolith chat", tps, pos, st->ctx);
    streamer_sync_end(st);
    st->t_last_stat = tn;
}

static void streamer_trim_think_slice(const char *text, int text_len, const char **out_p, int *out_len) {
    if (!text || text_len <= 0) { *out_p = text; *out_len = 0; return; }
    const char *p = text, *end = text + text_len;
    while (p < end) {
        const char *q = p;
        while (q < end && (*q == ' ' || *q == '\t' || *q == '\r')) q++;
        if (q < end && *q == '\n') p = q + 1;
        else break;
    }
    while (end > p && (end[-1] == '\n' || end[-1] == '\r' || end[-1] == ' ' || end[-1] == '\t')) end--;
    *out_p = p;
    *out_len = (int)(end - p);
}

static int streamer_render_full_think_range(FILE *out, const char *text, const uint8_t *src, int text_len,
                                            int max_w, const markdown_palette *pal, const char *hg,
                                            term_line_tracker *lt, int is_light, int start_row) {
    if (text_len <= 0 || max_w <= 0) return 0;
    if (start_row < 0) start_row = 0;
    const char *icon = (hg && *hg) ? hg : "⧖";
    const char *p = text, *end = text + text_len;
    int line_idx = 0;

    while (p < end) {
        if (*p == '\n') {
            if (line_idx >= start_row) {
                if (line_idx == 0) fprintf(out, "\033[30m%s\033[0m\033[2m \033[0m\n", icon);
                else fputs("\033[2m  \033[0m\n", out);
            }
            if (lt) line_tracker_push(lt, 2);
            line_idx++;
            p++;
            continue;
        }
        const char *nl = memchr(p, '\n', (size_t)(end - p));
        int line_len = nl ? (int)(nl - p) : (int)(end - p);
        const uint8_t *lsrc = src ? (src + (p - text)) : NULL;
        int take = (utf8_visible_cols(p, line_len) <= max_w) ? line_len : utf8_wrap_break(p, line_len, max_w);
        if (line_idx >= start_row) {
            if (line_idx == 0) fprintf(out, "\033[30m%s\033[0m\033[2m ", icon);
            else fputs("\033[2m  ", out);
            streamer_render_markdown_slice_src(out, p, lsrc, take, pal, 1, is_light);
            fputs("\033[0m\n", out);
        }
        if (lt) line_tracker_push(lt, 2 + utf8_visible_cols(p, take));
        line_idx++;
        p += take;
        if (take == line_len) {
            if (p < end && *p == '\n') p++;
        } else {
            while (p < end && (*p == ' ' || *p == '\t')) p++;
        }
    }
    return line_idx;
}

void streamer_render_think(chat_streamer *st) {
    if (!st->tty || st->raw) return;
    int max_w = st->cols - 4;
    if (max_w < 10) max_w = 10;

    double tn = streamer_now();
    double frac = tn * 2.0 - (long long)(tn * 2.0);
    const char *hg = (frac < 0.5) ? "⧗" : "⧖";
    markdown_palette pal = streamer_get_palette(st->is_light, 1);

    const char *tp = NULL;
    int tlen = 0;
    streamer_trim_think_slice(st->think_buf, st->think_len, &tp, &tlen);
    const uint8_t *tsrc = (st->display_spec && st->think_src && tp) ? (st->think_src + (tp - st->think_buf)) : NULL;

    if (st->disp_mode == DISPLAY_MODE_FULL) {
        int start_row = (st->think_rendered_lines > 2) ? (st->think_rendered_lines - 2) : 0;
        streamer_sync_begin(st);
        streamer_clear_lines(st->out, st->think_rendered_lines - start_row, 0, 1);
        int n = streamer_render_full_think_range(st->out, tp, tsrc, tlen, max_w, &pal, hg, NULL, st->is_light, start_row);
        render_think_live_footer(st, tn);
        st->think_rendered_lines = n;
        return;
    }

    int max_rows = (st->disp_mode == DISPLAY_MODE_COMPACT) ? 1 : 4;
    think_text_row rows[4];
    int total_rows = 0;
    int n = streamer_wrap_rows(tp, tlen, max_w, rows, max_rows, &total_rows);

    streamer_sync_begin(st);
    streamer_clear_lines(st->out, st->think_rendered_lines, 0, 1);
    render_think_rows_src(st->out, hg, &pal, rows, n, total_rows, NULL, tp, tsrc, st->is_light);
    render_think_live_footer(st, tn);
    st->think_rendered_lines = n;
}

int streamer_render_full_think_ex_src(FILE *out, const char *text, const uint8_t *src, int text_len,
                                      int max_w, const markdown_palette *pal, const char *hg,
                                      term_line_tracker *lt, int is_light) {
    return streamer_render_full_think_range(out, text, src, text_len, max_w, pal, hg, lt, is_light, 0);
}

int streamer_render_full_think_ex(FILE *out, const char *text, int text_len, int max_w, const markdown_palette *pal, const char *hg, term_line_tracker *lt) {
    return streamer_render_full_think_ex_src(out, text, NULL, text_len, max_w, pal, hg, lt, 0);
}

int streamer_render_full_think(FILE *out, const char *text, int text_len, int max_w, const markdown_palette *pal, const char *hg) {
    return streamer_render_full_think_ex_src(out, text, NULL, text_len, max_w, pal, hg, NULL, 0);
}

int streamer_render_think_block_ex_src(FILE *out, int cols, int is_light, display_mode mode,
                                       const char *think_text, const uint8_t *think_src,
                                       int think_len, double duration, term_line_tracker *lt) {
    if (mode == DISPLAY_MODE_COMPACT) {
        char cbuf[96];
        snprintf(cbuf, sizeof(cbuf), "⧖ Thought for %.1fs", duration > 0.0 ? duration : 0.0);
        fprintf(out, "\033[30m%s\033[0m\n", cbuf);
        if (lt) line_tracker_push(lt, utf8_visible_cols(cbuf, (int)strlen(cbuf)));
        return 1;
    }
    markdown_palette pal = streamer_get_palette(is_light, 1);
    int max_w = cols - 4;
    if (max_w < 10) max_w = 10;
    const char *tp = NULL;
    int tlen = 0;
    streamer_trim_think_slice(think_text, think_len, &tp, &tlen);
    const uint8_t *tsrc = (think_src && tp) ? (think_src + (tp - think_text)) : NULL;
    if (mode == DISPLAY_MODE_FULL) {
        return streamer_render_full_think_ex_src(out, tp, tsrc, tlen, max_w, &pal, NULL, lt, is_light);
    }
    think_text_row rows[4];
    int total_rows = 0;
    int n = streamer_wrap_rows(tp, tlen, max_w, rows, 4, &total_rows);
    render_think_rows_src(out, "⧖", &pal, rows, n, total_rows, lt, tp, tsrc, is_light);
    return n;
}

int streamer_render_think_block_ex(FILE *out, int cols, int is_light, display_mode mode, const char *think_text, int think_len, double duration, term_line_tracker *lt) {
    return streamer_render_think_block_ex_src(out, cols, is_light, mode, think_text, NULL, think_len, duration, lt);
}

int streamer_render_think_block(FILE *out, int cols, int is_light, display_mode mode, const char *think_text, int think_len, double duration) {
    return streamer_render_think_block_ex(out, cols, is_light, mode, think_text, think_len, duration, NULL);
}

void streamer_finish_think_impl(chat_streamer *st, int flush_parser) {
    if (!st->in_think) return;
    if (flush_parser && st->parser.pending_len > 0) {
        const char *tclose = streamer_think_close(st);
        int close_len = (int)strlen(tclose);
        if (st->parser.pending_len >= close_len ||
            strncmp(st->parser.pending, tclose, (size_t)st->parser.pending_len) != 0) {
            streamer_append_think_src(st, st->parser.pending, st->parser.pending_src, st->parser.pending_len);
        }
        st->parser.pending_len = 0;
        st->parser.pending[0] = '\0';
    }
    st->n_pending = 0;
    double dur = streamer_now() - st->t_think_start;
    st->think_duration = dur;
    if (st->on_think_finish_src_cb) {
        st->on_think_finish_src_cb(st->think_finish_user, st->think_buf,
                                   st->display_spec ? st->think_src : NULL, st->think_len, dur);
    } else if (st->on_think_finish_cb) {
        st->on_think_finish_cb(st->think_finish_user, st->think_buf, st->think_len, dur);
    }
    if (!st->raw && st->tty) {
        streamer_sync_begin(st);
        int n = 0;
        if (st->disp_mode == DISPLAY_MODE_FULL) {
            int start_row = (st->think_rendered_lines > 2) ? (st->think_rendered_lines - 2) : 0;
            streamer_clear_lines(st->out, st->think_rendered_lines - start_row, 0, 1);
            markdown_palette pal = streamer_get_palette(st->is_light, 1);
            int max_w = st->cols - 4;
            if (max_w < 10) max_w = 10;
            const char *tp = NULL;
            int tlen = 0;
            streamer_trim_think_slice(st->think_buf, st->think_len, &tp, &tlen);
            const uint8_t *tsrc = (st->display_spec && st->think_src && tp) ? (st->think_src + (tp - st->think_buf)) : NULL;
            n = streamer_render_full_think_range(st->out, tp, tsrc, tlen, max_w, &pal, "⧖", st->lt, st->is_light, start_row);
        } else {
            streamer_clear_lines(st->out, st->think_rendered_lines, 0, 1);
            n = streamer_render_think_block_ex_src(st->out, st->cols, st->is_light, st->disp_mode,
                                                   st->think_buf, st->display_spec ? st->think_src : NULL,
                                                   st->think_len, dur, st->lt);
        }
        st->total_lines += n;
        st->conv_lines += n;
        st->think_rendered_lines = 0;
        st->think_len = 0;
        st->in_think = 0;
        st->col = 0;
        st->at_line_start = 1;
        st->just_finished_think = 1;
        st->n_post_think_ws = 0;
        md_tail_reset(st);
        fputs("\r\n\033[A\r", st->out);
        streamer_draw_footer(st, st->gen);
        streamer_sync_end(st);
    } else {
        const char *tclose = streamer_think_close(st);
        int tlen = (int)strlen(tclose);
        fputs(tclose, st->out);
        if (st->tty) fputs("\033[0m", st->out);
        fputc('\n', st->out);
        if (st->lt) line_tracker_push(st->lt, st->col + tlen);
        st->total_lines++;
        st->conv_lines++;
        st->think_rendered_lines = 0;
        st->think_len = 0;
        st->in_think = 0;
        st->col = 0;
        st->at_line_start = 1;
    }
}

void streamer_finish_think(chat_streamer *st) {
    streamer_finish_think_impl(st, 1);
}

void streamer_render_text_chunk(chat_streamer *st, const char *raw_buf, const uint8_t *raw_src, int raw_len) {
    while (raw_len > 0) {
        char combined[1024];
        uint8_t combined_src[1024];
        int len = 0;
        if (st->n_pending > 0) {
            memcpy(combined, st->pending, (size_t)st->n_pending);
            memcpy(combined_src, st->pending_src, (size_t)st->n_pending);
            len += st->n_pending;
            st->n_pending = 0;
        }
        int take = raw_len;
        if ((size_t)(len + take) >= sizeof(combined)) take = (int)sizeof(combined) - len - 1;
        memcpy(combined + len, raw_buf, (size_t)take);
        if (raw_src) memcpy(combined_src + len, raw_src, (size_t)take);
        else         memset(combined_src + len, 0, (size_t)take);
        len += take;
        combined[len] = 0;
        raw_buf += take;
        if (raw_src) raw_src += take;
        raw_len -= take;

        const char *p = combined, *end = combined + len;
        spec_src_t active_bg = SPEC_SRC_NONE;

        #define CLOSE_ACTIVE_BG() do { \
            if (active_bg != SPEC_SRC_NONE) { fputs("\033[49m", st->out); active_bg = SPEC_SRC_NONE; } \
        } while (0)
        #define STEP_DONE() do { \
            md_emit_on_text(st, plain_start, plain_src, (int)(p - plain_start)); \
            md_tail_record_step(st, plain_start, plain_src, (int)(p - plain_start)); \
        } while (0)

        while (p < end) {
            if (st->just_finished_think && !st->raw && st->tty) {
                while (p < end && (*p == '\n' || *p == '\r' || *p == ' ' || *p == '\t')) {
                    if (st->n_post_think_ws < (int)sizeof(st->post_think_ws)) {
                        st->post_think_ws[st->n_post_think_ws++] = *p++;
                    } else {
                        streamer_flush_post_think_ws(st);
                        break;
                    }
                }
                if (p >= end) break;
                streamer_flush_post_think_ws(st);
            }

            markdown_palette pal = streamer_get_palette(st->is_light, st->in_think);

            if (st->at_line_start && !st->in_code_block) {
                const char *sp = p;
                while (sp < end && (*sp == ' ' || *sp == '\t') && (sp - p) < 4) sp++;
                if (sp < end && *sp == '#') {
                    const char *hp = sp;
                    while (hp < end && *hp == '#') hp++;
                    if (hp == end && (end - sp) <= 6) {
                        while (p < end && st->n_pending < (int)sizeof(st->pending) - 1) {
                            st->pending_src[st->n_pending] = combined_src[p - combined];
                            st->pending[st->n_pending++] = *p++;
                        }
                        break;
                    }
                    if (hp < end && *hp == ' ') {
                        CLOSE_ACTIVE_BG();
                        if (st->raw) {
                            while (p < sp) { fputc(*p++, st->out); st->col++; }
                            st->is_heading = 1;
                            fputs(pal.heading_style, st->out);
                            int hlen = (int)((hp + 1) - p);
                            fwrite(p, 1, (size_t)hlen, st->out);
                            st->col += hlen;
                            st->at_line_start = 0;
                            p = hp + 1;
                            continue;
                        }
                        if (sp > p) md_tail_record_step(st, p, combined_src + (p - combined), (int)(sp - p));
                        p = sp;
                        st->is_heading = 1;
                        fputs(pal.heading_style, st->out);
                        fputc(' ', st->out);
                        st->col += 1;
                        st->at_line_start = 0;
                        continue;
                    }
                }
            }

            const char *plain_start = p;
            const uint8_t *plain_src = combined_src + (p - combined);

            if (st->dim_literal && *p != '\n') goto emit_character;

            if (st->preserve_math && !st->in_code_block && !st->in_inline_code && !st->in_think) {
                int escaped = st->math_escape;
                st->math_escape = (*p == '\\' && !escaped);
                if (*p == '$' && !escaped) {
                    if (p + 1 == end && !st->n_pending) {
                        st->pending_src[0] = combined_src[p - combined];
                        st->pending[0] = *p;
                        st->n_pending = 1;
                        break;
                    }
                    int delimiter = p[1] == '$' ? 2 : 1;
                    if (!st->math_delimiter || st->math_delimiter == delimiter)
                        st->math_delimiter = st->math_delimiter ? 0 : delimiter;
                    if (!st->raw && st->col + delimiter > st->cols - 2) streamer_newline(st);
                    fwrite(p, 1, (size_t)delimiter, st->out);
                    st->col += delimiter;
                    st->at_line_start = 0;
                    p += delimiter;
                    STEP_DONE();
                    continue;
                }
                if (*p == '\n' && st->math_delimiter == 1) st->math_delimiter = 0;
                if (st->math_delimiter && *p != '\n') goto emit_character;
            }

            if (p == end - 1 && (*p == '*' || *p == '_' || *p == '`')) {
                st->pending_src[st->n_pending] = combined_src[p - combined];
                st->pending[st->n_pending++] = *p++;
                break;
            }
            if (p == end - 2 && (*p == '`' && p[1] == '`')) {
                st->pending[0] = p[0]; st->pending[1] = p[1];
                st->pending_src[0] = combined_src[p - combined];
                st->pending_src[1] = combined_src[p - combined + 1];
                st->n_pending = 2;
                p += 2;
                break;
            }

            if (!st->in_code_block && !strncmp(p, "```", 3)) {
                const char *nl = memchr(p + 3, '\n', (size_t)(end - (p + 3)));
                if (!nl) {
                    while (p < end && st->n_pending < (int)sizeof(st->pending) - 1) {
                        st->pending_src[st->n_pending] = combined_src[p - combined];
                        st->pending[st->n_pending++] = *p++;
                    }
                    break;
                }
                CLOSE_ACTIVE_BG();
                if (st->raw) {
                    int fence_len = (int)(nl - p);
                    fputs(pal.code_style, st->out);
                    fputs("\033[2m", st->out);
                    for (int k = 0; k < fence_len; k++) {
                        if (st->display_spec) {
                            spec_src_t cs = (spec_src_t)combined_src[(p - combined) + k];
                            streamer_update_code_spec_bg(st->out, cs, &active_bg, st->is_light, st->in_think, pal.code_style);
                        }
                        fputc(p[k], st->out);
                        if ((p[k] & 0xc0) != 0x80) st->col++;
                    }
                    active_bg = SPEC_SRC_NONE;
                    fputs("\033[22m", st->out);
                    fputs(pal.code_reset, st->out);
                    streamer_newline(st);
                    p = nl + 1;
                    st->in_code_block = 1; st->code_line_start = 1; st->is_first_code_line = 0;
                    md_emit_on_text(st, plain_start, plain_src, (int)(p - plain_start));
                    continue;
                }
                int lang_len = (int)(nl - (p + 3));
                while (lang_len > 0 && isspace((unsigned char)p[3 + lang_len - 1])) lang_len--;
                if (lang_len >= (int)sizeof(st->code_lang)) lang_len = (int)sizeof(st->code_lang) - 1;
                memcpy(st->code_lang, p + 3, (size_t)lang_len);
                st->code_lang[lang_len] = 0;
                p = nl + 1;
                if (st->col > 0) streamer_newline(st);
                st->in_code_block = 1; st->code_line_start = 1; st->is_first_code_line = 0;
                if (st->code_lang[0]) {
                    fputs(pal.code_style, st->out);
                    fprintf(st->out, "\033[2m %s \033[22m", st->code_lang);
                    st->col = (int)strlen(st->code_lang) + 2;
                    fputs("\033[K", st->out);
                    fputs(pal.code_reset, st->out);
                    streamer_newline(st);
                    st->code_line_start = 1;
                }
                STEP_DONE();
                continue;
            }

            if (st->in_code_block && !strncmp(p, "```", 3)) {
                if (st->raw) {
                    const char *nl = memchr(p + 3, '\n', (size_t)(end - (p + 3)));
                    const char *fence_end = nl ? nl : end;
                    int fence_len = (int)(fence_end - p);
                    if (st->code_line_start) { fputs(pal.code_style, st->out); st->code_line_start = 0; }
                    fputs("\033[2m", st->out);
                    for (int k = 0; k < fence_len; k++) {
                        if (st->display_spec) {
                            spec_src_t cs = (spec_src_t)combined_src[(p - combined) + k];
                            streamer_update_code_spec_bg(st->out, cs, &active_bg, st->is_light, st->in_think, pal.code_style);
                        }
                        fputc(p[k], st->out);
                        if ((p[k] & 0xc0) != 0x80) st->col++;
                    }
                    active_bg = SPEC_SRC_NONE;
                    fputs("\033[22m", st->out);
                    fputs(pal.code_reset, st->out);
                    st->in_code_block = 0; st->code_line_start = 0; st->is_first_code_line = 0; st->code_lang[0] = 0;
                    p = fence_end;
                    if (nl) { p++; streamer_newline(st); }
                    else { st->at_line_start = 0; streamer_reapply_styles(st); }
                    md_emit_on_text(st, plain_start, plain_src, (int)(p - plain_start));
                    continue;
                }
                p += 3;
                while (p < end && *p != '\n') p++;
                if (p < end && *p == '\n') p++;
                if (st->col > 0) {
                    if (st->code_line_start || active_bg != SPEC_SRC_NONE) { fputs(pal.code_style, st->out); active_bg = SPEC_SRC_NONE; }
                    fputs("\033[K", st->out);
                    fputs(pal.code_reset, st->out);
                    streamer_newline(st);
                } else {
                    CLOSE_ACTIVE_BG();
                }
                st->in_code_block = 0; st->code_line_start = 0; st->is_first_code_line = 0; st->code_lang[0] = 0;
                STEP_DONE();
                continue;
            }

            if (*p == '`' && !st->in_code_block) {
                if (!st->in_inline_code) CLOSE_ACTIVE_BG();
                else active_bg = SPEC_SRC_NONE;
                st->in_inline_code = !st->in_inline_code;
                if (st->raw) {
                    if (st->in_inline_code) fputs(pal.code_style, st->out);
                    if (st->display_spec) {
                        streamer_update_code_spec_bg(st->out, (spec_src_t)combined_src[p - combined],
                                                     &active_bg, st->is_light, st->in_think, pal.code_style);
                    }
                    fputc('`', st->out);
                    st->col++; st->at_line_start = 0;
                    if (!st->in_inline_code) { active_bg = SPEC_SRC_NONE; fputs(pal.code_reset, st->out); streamer_reapply_styles(st); }
                    p++;
                    md_emit_on_text(st, plain_start, plain_src, (int)(p - plain_start));
                    continue;
                }
                p++;
                if (st->in_inline_code) fputs(pal.code_style, st->out);
                else { fputs(pal.code_reset, st->out); streamer_reapply_styles(st); }
                STEP_DONE();
                continue;
            }

            if (st->in_code_block || st->in_inline_code) {
                int is_blk = st->in_code_block;
                if (is_blk && st->code_line_start) {
                    fputs(pal.code_style, st->out);
                    if (!st->raw) st->col = 0;
                    st->code_line_start = 0;
                    active_bg = SPEC_SRC_NONE;
                }
                char c = *p++;
                if (c == '\n') {
                    if (is_blk && active_bg != SPEC_SRC_NONE) fputs(pal.code_style, st->out);
                    active_bg = SPEC_SRC_NONE;
                    if (is_blk && !st->raw) fputs("\033[K", st->out);
                    fputs(pal.code_reset, st->out);
                    streamer_newline(st);
                    if (is_blk) { st->code_line_start = 1; st->at_line_start = 1; }
                } else {
                    int wrap_lim = is_blk ? (st->cols - 1) : (st->cols - 2);
                    if (!st->raw && st->col >= wrap_lim) {
                        active_bg = SPEC_SRC_NONE;
                        if (is_blk) fputs("\033[K", st->out);
                        fputs(pal.code_reset, st->out);
                        streamer_newline(st);
                        fputs(pal.code_style, st->out);
                        if (is_blk) { st->col = 0; st->is_first_code_line = 0; }
                    }
                    spec_src_t cs = st->display_spec ? (spec_src_t)combined_src[(p - 1) - combined] : SPEC_SRC_NONE;
                    streamer_update_code_spec_bg(st->out, cs, &active_bg, st->is_light, st->in_think, pal.code_style);
                    fputc(c, st->out);
                    if ((c & 0xc0) != 0x80) st->col++;
                    st->at_line_start = 0;
                }
                STEP_DONE();
                continue;
            }

            int is_bold_tok = !strncmp(p, "**", 2);
            int is_ital_tok = !is_bold_tok &&
                !(st->raw && st->at_line_start && (end - p >= 2) && p[0] == '*' && p[1] == ' ') &&
                (*p == '*' || (*p == '_' && !(p > combined && isalnum((unsigned char)*(p - 1)) && p + 1 < end && isalnum((unsigned char)*(p + 1)))));
            if (!st->raw && st->at_line_start && (end - p >= 2) && p[0] == '*' && p[1] == ' ') {
                if (st->display_spec && !st->is_heading) {
                    spec_src_t cs = (spec_src_t)combined_src[p - combined];
                    if (cs != active_bg) {
                        CLOSE_ACTIVE_BG();
                        if (cs != SPEC_SRC_NONE) { fputs(streamer_spec_bg(cs, st->is_light, st->in_think), st->out); active_bg = cs; }
                    }
                }
                p += 2;
                fputs("  • ", st->out);
                st->col += 4;
                st->at_line_start = 0;
                STEP_DONE();
                continue;
            }
            if (is_bold_tok || is_ital_tok) {
                int tlen = is_bold_tok ? 2 : 1;
                int *flag = is_bold_tok ? &st->is_bold : &st->is_italic;
                const char *on_s = is_bold_tok ? pal.bold_style : pal.italic_style;
                const char *off_s = is_bold_tok ? pal.bold_reset : pal.italic_reset;
                *flag = !*flag;
                if (st->raw) {
                    if (*flag) fputs(on_s, st->out);
                    if (st->display_spec && !st->is_heading) {
                        streamer_emit_raw_with_spec_bg(st, p, combined_src + (p - combined), tlen, st->in_think);
                    } else {
                        fwrite(p, 1, (size_t)tlen, st->out);
                    }
                    st->col += tlen;
                    st->at_line_start = 0;
                    if (!*flag) {
                        if (is_bold_tok) CLOSE_ACTIVE_BG();
                        fputs(off_s, st->out);
                        if (is_bold_tok) streamer_reapply_styles(st);
                    }
                    p += tlen;
                    md_emit_on_text(st, plain_start, plain_src, (int)(p - plain_start));
                    continue;
                }
                p += tlen;
                if (*flag) fputs(on_s, st->out);
                else {
                    if (is_bold_tok) CLOSE_ACTIVE_BG();
                    fputs(off_s, st->out);
                    if (is_bold_tok) streamer_reapply_styles(st);
                }
                STEP_DONE();
                continue;
            }

            if (!st->raw && (*p == ' ' || *p == '\t')) {
                const char *w = p + 1;
                int wlen = 0;
                while (w < end && *w != ' ' && *w != '\t' && *w != '\n' && *w != '*' && *w != '`') {
                    if ((*w & 0xc0) != 0x80) wlen++;
                    w++;
                }
                if (st->col > 0 && st->col + 1 + wlen > st->cols - 2) {
                    CLOSE_ACTIVE_BG();
                    streamer_newline(st);
                    st->at_line_start = 0;
                    p++;
                    STEP_DONE();
                    continue;
                }
            }

            if (*p == '\n') {
                CLOSE_ACTIVE_BG();
                p++;
                if (st->is_heading) {
                    if (st->raw) fputs(pal.heading_reset, st->out);
                    else fputs(" " HEADING_RESET, st->out);
                    st->is_heading = 0;
                }
                streamer_newline(st);
                STEP_DONE();
                continue;
            }

            emit_character:
            if (st->display_spec && !st->is_heading) {
                spec_src_t cs = (spec_src_t)combined_src[p - combined];
                if (cs != active_bg) {
                    CLOSE_ACTIVE_BG();
                    if (cs != SPEC_SRC_NONE) { fputs(streamer_spec_bg(cs, st->is_light, st->in_think), st->out); active_bg = cs; }
                }
            } else {
                CLOSE_ACTIVE_BG();
            }
            char c = *p++;
            int wrapped = 0;
            if (st->raw && st->cols > 0 && st->col >= st->cols && ((unsigned char)c & 0xc0) != 0x80) {
                st->col = 0;
                wrapped = 1;
            }
            if (!st->raw && st->col >= st->cols - 2) {
                CLOSE_ACTIVE_BG();
                streamer_newline(st);
                st->at_line_start = 0;
            }
            fputc(c, st->out);
            if (wrapped && ((unsigned char)c & 0x80) == 0) fputs("\033[K", st->out);
            if ((c & 0xc0) != 0x80) st->col++;
            st->at_line_start = 0;
            STEP_DONE();
        }
        if (active_bg != SPEC_SRC_NONE) {
            if (st->in_code_block || st->in_inline_code) {
                markdown_palette end_pal = streamer_get_palette(st->is_light, st->in_think);
                fputs(end_pal.code_style, st->out);
            } else {
                fputs("\033[49m", st->out);
            }
            active_bg = SPEC_SRC_NONE;
        }
        #undef CLOSE_ACTIVE_BG
        #undef STEP_DONE
    }
}
