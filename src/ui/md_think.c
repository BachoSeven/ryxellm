#include "streamer_int.h"
#include <stdlib.h>
#include <string.h>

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
    double tps = 0.0;
    int pos = 0;
    char fbuf[320];
    int flen = streamer_build_live_footer(st, st->gen, tn, fbuf, sizeof fbuf, &tps, &pos);
    fprintf(st->out, "\033[2m%.*s\033[0m", flen, fbuf);
    fprintf(st->out, "\033]0;%s [%.1f tok/s | ctx %d/%d]\007",
            st->title ? st->title : "xellm chat", tps, pos, st->ctx);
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
            n = streamer_render_full_think_range(st->out, tp, tsrc, tlen, max_w, &pal, "⧖", st->lines, st->is_light, start_row);
        } else {
            streamer_clear_lines(st->out, st->think_rendered_lines, 0, 1);
            n = streamer_render_think_block_ex_src(st->out, st->cols, st->is_light, st->disp_mode,
                                                   st->think_buf, st->display_spec ? st->think_src : NULL,
                                                   st->think_len, dur, st->lines);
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
        if (st->lines) line_tracker_push(st->lines, st->col + tlen);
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
