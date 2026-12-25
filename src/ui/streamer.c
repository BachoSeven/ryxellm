#include "streamer_int.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

const char *streamer_think_open(const chat_streamer *st) {
    return (st && st->think_open) ? st->think_open : "<think>";
}

const char *streamer_think_close(const chat_streamer *st) {
    return (st && st->think_close) ? st->think_close : "</think>";
}

void streamer_set_think_tags(chat_streamer *st, const char *open_tag, const char *close_tag) {
    if (!st) return;
    st->think_open = open_tag;
    st->think_close = close_tag;
}

int streamer_total_lines(const chat_streamer *st) {
    return st ? st->total_lines : 0;
}

int streamer_conv_lines(const chat_streamer *st) {
    return st ? st->conv_lines : 0;
}

void streamer_update_cols(chat_streamer *st) {
    if (st->tty && st->out == stdout) st->cols = streamer_get_terminal_cols();
}

void streamer_sync_begin(chat_streamer *st) {
    if (!st || !st->tty) return;
    term_sync_begin(st->out, st->sync_output);
}

void streamer_sync_end(chat_streamer *st) {
    if (!st || !st->tty) return;
    term_sync_end(st->out, st->sync_output);
}

void streamer_init_ex(chat_streamer *st, FILE *out, int tty, int think, int raw,
                      const char *think_open, const char *think_close,
                      int pp_toks, double pp_speed, int ctx,
                      int (*get_pos_fn)(const void *), const void *session_ptr, double t_start) {
    memset(st, 0, sizeof *st);
    st->out = out ? out : stdout;
    st->tty = tty;
    st->raw = raw;
    st->think_open = think_open;
    st->think_close = think_close;
    st->is_light = streamer_detect_light_theme();
    st->sync_output = (tty && (st->out == stdout || st->out == stderr)) ? streamer_detect_sync_output() : 0;
    st->cols = streamer_get_terminal_cols();
    st->at_line_start = 1;
    st->pp_toks = pp_toks;
    st->pp_speed = pp_speed;
    st->ctx = ctx;
    st->get_pos_fn = get_pos_fn;
    st->session_ptr = session_ptr;
    st->t_start = t_start;
    if (tty) {
        if (think) {
            st->in_think = 1;
            st->t_think_start = streamer_now();
            if (raw) {
                const char *topen = streamer_think_open(st);
                fputs("\r\033[2K\033[2m", st->out);
                for (const char *q = topen; *q; q++) {
                    if (*q == '\n') {
                        if (st->lines) line_tracker_push(st->lines, st->col);
                        st->total_lines++;
                        st->conv_lines++;
                        fputs("\033[0m\r\n\033[2K\033[2m", st->out);
                        st->col = 0;
                        st->at_line_start = 1;
                    } else {
                        fputc(*q, st->out);
                        if (((unsigned char)*q & 0xc0) != 0x80) st->col++;
                        st->at_line_start = 0;
                    }
                }
                streamer_draw_footer(st, 0);
            } else {
                st->think_len = 0;
                st->think_rendered_lines = 0;
                streamer_render_think(st);
            }
        } else {
            fputs(raw ? "\r\033[2K" : "\r\n\033[A\r", st->out);
            streamer_draw_footer(st, 0);
        }
    }
    md_tail_reset(st);
}

void streamer_init(chat_streamer *st, FILE *out, int tty, int think, int raw, int pp_toks, double pp_speed,
                   int ctx, int (*get_pos_fn)(const void *), const void *session_ptr, double t_start) {
    streamer_init_ex(st, out, tty, think, raw, NULL, NULL,
                     pp_toks, pp_speed, ctx, get_pos_fn, session_ptr, t_start);
}

void streamer_flush_post_think_ws(chat_streamer *st) {
    if (!st->just_finished_think) return;
    st->just_finished_think = 0;
    if (!st->raw && st->total_lines > 0) {
        if (st->col > 0 || !st->at_line_start) streamer_newline(st);
        streamer_newline(st);
    }
    md_tail_reset(st);
    if (st->n_post_think_ws <= 0) return;
    int n = st->n_post_think_ws;
    st->n_post_think_ws = 0;
    char tmp[64];
    memcpy(tmp, st->post_think_ws, (size_t)n);
    int last_nl = -1;
    for (int i = 0; i < n; i++) {
        if (tmp[i] == '\n') last_nl = i;
    }
    if (last_nl < 0) return;
    char out_ws[64];
    int out_len = 0;
    for (int i = last_nl + 1; i < n; i++) {
        if (tmp[i] == ' ' || tmp[i] == '\t') out_ws[out_len++] = tmp[i];
    }
    if (out_len <= 0) return;
    if (st->on_text_cb) st->on_text_cb(st->text_user, out_ws, out_len);
    for (int i = 0; i < out_len; i++) {
        fputc(out_ws[i], st->out);
        st->col++;
        st->at_line_start = 0;
    }
    md_tail_record_step(st, out_ws, NULL, out_len);
}

static void streamer_flush_pending_text(chat_streamer *st) {
    if (st->parser.pending_len > 0 && !st->in_think) {
        xellm_stream_parser_flush(&st->parser);
    }
    if (st->n_pending <= 0) return;
    md_emit_on_text(st, st->pending, st->pending_src, st->n_pending);
    for (int i = 0; i < st->n_pending; i++) {
        char c = st->pending[i];
        if (c == '\n') streamer_newline(st);
        else {
            streamer_emit_raw_with_spec_bg(st, &c, &st->pending_src[i], 1, st->in_think);
            st->col++;
            st->at_line_start = 0;
        }
    }
    st->n_pending = 0;
}

void streamer_on_tool_call_start(chat_streamer *st) {
    st->just_finished_think = 0;
    st->n_post_think_ws = 0;
    memset(&st->raw_tool, 0, sizeof st->raw_tool);
    if (!st->tty) {
        if (st->in_think && !st->raw) streamer_finish_think(st);
        return;
    }
    streamer_sync_begin(st);
    if (st->in_think) {
        if (st->raw) {
            st->in_think = 0;
            fputs("\033[0m", st->out);
        } else {
            streamer_finish_think(st);
        }
    }
    streamer_flush_pending_text(st);
    if (!st->raw && (st->col > 0 || !st->at_line_start)) {
        streamer_newline(st);
        streamer_newline(st);
    }
    streamer_clear_footer(st);
    md_tail_reset(st);
    streamer_sync_end(st);
}

void streamer_on_tool_call_end(chat_streamer *st, int think, int pp_res_toks, double pp_speed) {
    st->pp_toks = pp_res_toks;
    st->pp_speed = pp_speed;
    if (st->raw) {
        st->in_think = think ? 1 : 0;
        st->think_len = 0;
        st->think_rendered_lines = 0;
        if (st->in_think) st->t_think_start = streamer_now();
        if (st->tty) {
            if (st->in_think) fputs("\033[2m", st->out);
            streamer_draw_footer(st, st->gen);
            fflush(st->out);
        }
        return;
    }
    if (st->tty) {
        if (think) {
            st->in_think = 1;
            st->t_think_start = streamer_now();
            st->think_len = 0;
            st->think_rendered_lines = 0;
            streamer_render_think(st);
        } else {
            fputs("\r\n\033[A\r", st->out);
            st->in_think = 0;
            st->think_len = 0;
            st->think_rendered_lines = 0;
            st->col = 0;
            st->at_line_start = 1;
            st->just_finished_think = 1;
            st->n_post_think_ws = 0;
            md_tail_reset(st);
            streamer_draw_footer(st, st->gen);
        }
        fflush(st->out);
    } else {
        st->in_think = think ? 1 : 0;
        st->think_len = 0;
        st->think_rendered_lines = 0;
        st->col = 0;
        st->at_line_start = 1;
    }
}

void streamer_finish(chat_streamer *st) {
    if (st->tty) {
        if (st->in_think) {
            if (st->raw) { st->in_think = 0; fputs("\033[0m", st->out); }
            else streamer_finish_think_impl(st, 0);
        }
        if (st->is_heading) {
            fputs(!st->raw ? " " HEADING_RESET : HEADING_RESET, st->out);
            st->is_heading = 0;
        }
        if (st->in_code_block) {
            if (!st->raw && st->col > 0) {
                if (st->code_line_start) fputs(streamer_code_style(st), st->out);
                while (st->col < st->cols) { fputc(' ', st->out); st->col++; }
                fputs(CODE_RESET, st->out);
                streamer_newline(st);
            } else if (st->raw) {
                fputs(CODE_RESET, st->out);
            }
            st->in_code_block = 0; st->code_line_start = 0; st->is_first_code_line = 0; st->code_lang[0] = 0;
        }
        streamer_flush_pending_text(st);
        if (st->raw) streamer_clear_footer(st);
        if (st->col > 0) {
            if (st->lines) line_tracker_push(st->lines, st->col);
            st->total_lines++;
            st->conv_lines++;
            st->col = 0;
            fputs("\033[0m\r\n\033[2K\033[J\r", st->out);
        } else {
            fputs("\033[0m\r\033[2K\033[J", st->out);
        }
        fprintf(stderr, "\033]0;%s\007", st->title ? st->title : "xellm chat");
        fflush(st->out);
    } else {
        if (st->col > 0 || st->at_line_start == 0) {
            if (st->lines) line_tracker_push(st->lines, st->col);
            st->total_lines++;
            st->conv_lines++;
        }
        if (!st->raw) fputc('\n', st->out);
    }
    free(st->think_buf); st->think_buf = NULL;
    free(st->think_src); st->think_src = NULL;
    st->think_len = 0;
    st->think_cap = 0;
    md_tail_free(st);
}

static void streamer_emit_raw_tag(chat_streamer *st, const char *tag, const uint8_t *src, int len) {
    if (!tag || len <= 0) return;
    if (st->display_spec && st->tty) streamer_emit_raw_with_spec_bg(st, tag, src, len, 1);
    else fwrite(tag, 1, (size_t)len, st->out);
}

static void streamer_advance_raw_col(chat_streamer *st, int n) {
    if (!st || n <= 0) return;
    if (st->tty && st->cols > 0) {
        int col = st->col;
        for (int i = 0; i < n; i++) {
            if (col >= st->cols) col = 0;
            col++;
        }
        st->col = col;
    } else {
        st->col += n;
    }
    st->at_line_start = 0;
}

static void streamer_parse_sink(void *ctx, const xellm_parse_event *ev) {
    chat_streamer *st = (chat_streamer *)ctx;
    switch (ev->kind) {
    case XELLM_PEV_THINK_START: {
        st->in_think = 1;
        st->just_finished_think = 0;
        st->n_post_think_ws = 0;
        st->t_think_start = streamer_now();
        if (st->raw || !st->tty) {
            if (st->tty) fputs("\033[2m", st->out);
            const char *nl = (const char *)memchr(ev->text, '\n', (size_t)ev->len);
            if (nl) {
                int pre_nl = (int)(nl - ev->text);
                streamer_emit_raw_tag(st, ev->text, ev->src, pre_nl);
                streamer_advance_raw_col(st, pre_nl);
                streamer_newline(st);
                int post_nl = ev->len - pre_nl - 1;
                if (post_nl > 0) {
                    streamer_emit_raw_tag(st, nl + 1, ev->src + pre_nl + 1, post_nl);
                    streamer_advance_raw_col(st, post_nl);
                }
            } else {
                streamer_emit_raw_tag(st, ev->text, ev->src, ev->len);
                streamer_advance_raw_col(st, ev->len);
            }
        } else {
            st->think_len = 0;
            st->think_rendered_lines = 0;
        }
        break;
    }
    case XELLM_PEV_THINK_TEXT:
        if (!st->raw && st->tty) streamer_append_think_src(st, ev->text, ev->src, ev->len);
        else streamer_render_text_chunk(st, ev->text, ev->src, ev->len);
        break;
    case XELLM_PEV_THINK_END:
        if (st->in_think) {
            if (st->raw || !st->tty) {
                streamer_emit_raw_tag(st, ev->text, ev->src, ev->len);
                if (st->tty) fputs("\033[0m", st->out);
                st->in_think = 0;
                streamer_newline(st);
            } else {
                streamer_finish_think_impl(st, 0);
                st->in_think = 0;
            }
        }
        break;
    case XELLM_PEV_TEXT:
        streamer_render_text_chunk(st, ev->text, ev->src, ev->len);
        break;
    case XELLM_PEV_TOOL_START:
    case XELLM_PEV_TOOL_TEXT:
    case XELLM_PEV_TOOL_END:
    case XELLM_PEV_RAW:
        break;
    }
}

void streamer_write_ex(chat_streamer *st, const char *raw_buf, int raw_len, spec_src_t src) {
    if (raw_len <= 0) return;
    st->cur_spec_src = src;
    if (!st->tty) {
        for (int i = 0; i < raw_len; i++) {
            if (raw_buf[i] == '\n') { st->total_lines++; st->conv_lines++; }
        }
        fwrite(raw_buf, 1, (size_t)raw_len, st->out);
        return;
    }
    if (!st->md_replay) streamer_update_cols(st);

    const char *topen = streamer_think_open(st);
    const char *tclose = streamer_think_close(st);
    st->parser.fmt.think_open = topen;
    st->parser.fmt.think_close = tclose;
    st->parser.parse_think = 1;
    st->parser.parse_tools = 0;
    st->parser.strip_inkling_tags = (!st->raw && !strcmp(topen, "<|content_thinking|>"));
    st->parser.hold_incomplete_utf8 = 1;
    st->parser.in_think = st->in_think;
    st->parser.sink = streamer_parse_sink;
    st->parser.sink_ctx = st;

    uint8_t src_buf[1024];
    int off = 0;
    while (off < raw_len) {
        int chunk = raw_len - off;
        if (chunk > (int)sizeof(src_buf)) chunk = (int)sizeof(src_buf);
        memset(src_buf, (uint8_t)src, (size_t)chunk);
        xellm_stream_parser_feed(&st->parser, raw_buf + off, src_buf, chunk);
        off += chunk;
    }
    if (st->in_think && !st->raw) streamer_render_think(st);
}

void streamer_write(chat_streamer *st, const char *raw_buf, int raw_len) {
    streamer_write_ex(st, raw_buf, raw_len, SPEC_SRC_NONE);
}

static const char *raw_tool_fg_for_state(const raw_tool_state *rt) {
    if (rt->in_tag) return rt->in_func_name ? "\033[1;36m" : "\033[36m";
    if (rt->in_param_val) return (rt->is_rewind_func && rt->is_note_param) ? "\033[35m" : "\033[32m";
    return "\033[39;22m";
}

void streamer_write_raw_tool(chat_streamer *st, const char *s, int len, spec_src_t src) {
    if (!st || !s || len <= 0) return;
    if (!st->tty) {
        for (int i = 0; i < len; i++) {
            unsigned char c = (unsigned char)s[i];
            if (c == '\n') {
                if (st->lines) line_tracker_push(st->lines, st->col);
                st->total_lines++; st->conv_lines++; st->col = 0; st->at_line_start = 1;
            } else {
                if ((c & 0xc0) != 0x80) st->col++;
                st->at_line_start = 0;
            }
        }
        fwrite(s, 1, (size_t)len, st->out);
        return;
    }

    streamer_update_cols(st);
    streamer_sync_begin(st);
    fputs("\033[0m\r\n\033[2K", st->out);
    term_move_back_up(st->out, st->col, st->cols);
    fputs("\033[0m", st->out);

    raw_tool_state *rt = &st->raw_tool;
    const char *cur_fg = NULL;
    int bg_on = 0;

    for (int i = 0; i < len; i++) {
        char ch = s[i];
        if (ch == '\n') {
            fputs("\033[0m\r\n\033[2K", st->out);
            if (st->lines) line_tracker_push(st->lines, st->col);
            st->total_lines++; st->conv_lines++; st->col = 0; st->at_line_start = 1;
            cur_fg = NULL; bg_on = 0;
            continue;
        }

        const char *want_fg = NULL;
        int close_tag_after = 0;
        if (!rt->in_tag) {
            if (ch == '<') {
                rt->in_tag = 1; rt->in_func_name = 0; rt->in_param_name = 0; rt->tag_len = 0;
                want_fg = "\033[36m";
            } else {
                want_fg = raw_tool_fg_for_state(rt);
            }
        } else {
            if (ch == '>') {
                want_fg = "\033[22;36m";
                close_tag_after = 1;
            } else if (ch == '=' && !rt->in_func_name && !rt->in_param_name) {
                want_fg = "\033[36m";
                if (rt->tag_len == 8 && memcmp(rt->tag_buf, "function", 8) == 0) {
                    rt->in_func_name = 1; rt->tag_len = 0;
                } else if (rt->tag_len == 9 && memcmp(rt->tag_buf, "parameter", 9) == 0) {
                    rt->in_param_name = 1; rt->tag_len = 0;
                } else if (rt->tag_len < (int)sizeof(rt->tag_buf) - 1) {
                    rt->tag_buf[rt->tag_len++] = ch;
                }
            } else {
                if (rt->tag_len < (int)sizeof(rt->tag_buf) - 1) rt->tag_buf[rt->tag_len++] = ch;
                want_fg = raw_tool_fg_for_state(rt);
            }
        }

        if (!cur_fg || strcmp(cur_fg, want_fg) != 0) {
            fputs(want_fg, st->out);
            cur_fg = want_fg;
        }
        if (st->display_spec && src != SPEC_SRC_NONE && !bg_on) {
            fputs(streamer_spec_bg(src, st->is_light, st->in_think), st->out);
            bg_on = 1;
        }
        int wrapped = 0;
        if (st->cols > 0 && st->col >= st->cols && ((unsigned char)ch & 0xc0) != 0x80) {
            st->col = 0; wrapped = 1;
        }
        fputc(ch, st->out);
        if (wrapped && ((unsigned char)ch & 0x80) == 0) fputs("\033[K", st->out);
        if (((unsigned char)ch & 0xc0) != 0x80) st->col++;
        st->at_line_start = 0;

        if (close_tag_after) {
            if (rt->in_func_name) {
                rt->is_rewind_func = (rt->tag_len == 6 && memcmp(rt->tag_buf, "rewind", 6) == 0);
            } else if (rt->in_param_name) {
                rt->is_note_param = (rt->tag_len == 4 && memcmp(rt->tag_buf, "note", 4) == 0);
                rt->in_param_val = 1;
            } else if (rt->tag_len >= 10 && memcmp(rt->tag_buf, "/parameter", 10) == 0) {
                rt->in_param_val = 0; rt->is_note_param = 0;
            } else if ((rt->tag_len >= 9 && memcmp(rt->tag_buf, "/function", 9) == 0) ||
                       (rt->tag_len >= 10 && memcmp(rt->tag_buf, "/tool_call", 10) == 0)) {
                rt->is_rewind_func = 0; rt->is_note_param = 0; rt->in_param_val = 0;
            }
            rt->in_tag = 0; rt->in_func_name = 0; rt->in_param_name = 0; rt->tag_len = 0;
        }
    }

    fputs("\033[0m", st->out);
    streamer_reapply_styles(st);
    streamer_sync_end(st);
}
