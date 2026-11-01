/* Minimal streaming markdown renderer and live status line for lfmolith chat */
#ifndef LFMX_STREAMER_H
#define LFMX_STREAMER_H

#define _GNU_SOURCE
#include "tools.h"
#include <ctype.h>
#include <poll.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <termios.h>
#include <time.h>
#include <unistd.h>

#define CODE_STYLE_LIGHT "\033[48;2;235;235;235;38;2;16;16;16m"
#define CODE_STYLE_DARK  "\033[48;2;48;52;60;38;2;235;235;235m"
#define CODE_RESET       "\033[49;39m"

#define HEADING_STYLE    "\033[1;38;2;255;255;255;48;2;30;100;210m"
#define HEADING_RESET    "\033[22;39;49m"

typedef struct {
    FILE *out;
    int tty;
    int raw;
    int cols;
    int col;
    int is_light;
    int in_think;
    int think_rendered_lines;
    char think_buf[8192];
    int think_len;
    void (*pp_cb)(void *user, int cur, int total, double t0, int ctx_pos, int max_ctx);
    void *pp_user;
    int in_code_block;
    int code_line_start;
    int is_first_code_line;
    char code_lang[32];
    int in_inline_code;
    int is_bold;
    int is_italic;
    int is_heading;
    int at_line_start;
    double t_last_stat;
    int pp_toks;
    double pp_speed;
    int ctx;
    double t_start;
    int gen;
    int (*get_pos_fn)(const void *);
    const void *session_ptr;
    char pending[32];
    int n_pending;
} chat_streamer;

static inline int streamer_get_terminal_cols(void) {
    struct winsize ws;
    if (ioctl(STDOUT_FILENO, TIOCGWINSZ, &ws) == 0 && ws.ws_col > 10) {
        return (int)ws.ws_col;
    }
    return 80;
}

static inline void streamer_update_cols(chat_streamer *st) {
    if (st->tty && st->out == stdout) {
        st->cols = streamer_get_terminal_cols();
    }
}

static inline int streamer_detect_light_theme(void) {
    static int cached = -1;
    if (cached != -1) return cached;

    /* Method 1: OSC 11 terminal background query */
    if (isatty(STDIN_FILENO) && isatty(STDOUT_FILENO)) {
        struct termios oldt, raw;
        if (tcgetattr(STDIN_FILENO, &oldt) == 0) {
            raw = oldt;
            raw.c_lflag &= ~(ICANON | ECHO);
            raw.c_cc[VMIN] = 0;
            raw.c_cc[VTIME] = 0;
            if (tcsetattr(STDIN_FILENO, TCSANOW, &raw) == 0) {
                ssize_t w = write(STDOUT_FILENO, "\033]11;?\033\\", 8);
                (void)w;

                char resp[64];
                int rlen = 0;
                struct pollfd pfd = { .fd = STDIN_FILENO, .events = POLLIN, .revents = 0 };
                while (rlen < (int)sizeof(resp) - 1) {
                    if (poll(&pfd, 1, 30) <= 0 || !(pfd.revents & POLLIN)) break;
                    ssize_t k = read(STDIN_FILENO, resp + rlen, (size_t)(sizeof(resp) - 1 - rlen));
                    if (k <= 0) break;
                    rlen += (int)k;
                    resp[rlen] = 0;
                    if (resp[rlen - 1] == '\\' || resp[rlen - 1] == '\a') break;
                }
                tcsetattr(STDIN_FILENO, TCSANOW, &oldt);

                if (rlen > 0) {
                    const char *rgb = strstr(resp, "rgb:");
                    if (rgb) {
                        unsigned int r = 0, g = 0, b = 0;
                        if (sscanf(rgb + 4, "%x/%x/%x", &r, &g, &b) == 3) {
                            if (r > 255 || g > 255 || b > 255) {
                                r >>= 8; g >>= 8; b >>= 8;
                            }
                            int lum = (int)(299 * r + 587 * g + 114 * b) / 1000;
                            cached = (lum >= 128);
                            return cached;
                        }
                    }
                }
            }
        }
    }

    /* Method 2: COLORFGBG environment variable */
    const char *cfg = getenv("COLORFGBG");
    if (cfg) {
        const char *semi = strrchr(cfg, ';');
        if (semi) {
            int bg = atoi(semi + 1);
            if (bg == 7 || bg == 15) { cached = 1; return cached; }
            if (bg >= 0 && bg <= 8)  { cached = 0; return cached; }
        }
    }

    /* Default fallback: light theme */
    cached = 1;
    return cached;
}

static inline const char *streamer_code_style(const chat_streamer *st) {
    return (st && !st->is_light) ? CODE_STYLE_DARK : CODE_STYLE_LIGHT;
}

static inline void streamer_reapply_styles(chat_streamer *st) {
    if (!st->tty) return;
    if (st->in_think) fputs("\033[2m", st->out);
    if (st->is_heading) fputs(HEADING_STYLE, st->out);
    if (st->is_bold) fputs("\033[1m", st->out);
    if (st->is_italic) fputs("\033[3m", st->out);
    if (st->in_inline_code || st->in_code_block) fputs(streamer_code_style(st), st->out);
}

static inline void streamer_newline(chat_streamer *st) {
    if (st->tty) {
        fputs("\033[0m\r\n\033[2K\r\n\033[A\r", st->out);
        streamer_reapply_styles(st);
    } else {
        fputc('\n', st->out);
    }
    st->col = 0;
    st->at_line_start = 1;
    st->is_heading = 0;
}

static inline double streamer_now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static inline void streamer_draw_pp_progress(chat_streamer *st, int cur, int total, double t0, int ctx_pos, int max_ctx) {
    if (!st || !st->tty) return;
    if (st->pp_cb) {
        st->pp_cb(st->pp_user, cur, total, t0, ctx_pos, max_ctx);
        return;
    }
    double tn = streamer_now();
    double dt = tn - t0;
    double speed = (dt > 0.0 && cur > 0) ? cur / dt : 0.0;

    /* 10-step progress bar */
    int bar_width = 10;
    int filled = (total > 0) ? (cur * bar_width) / total : 0;
    if (filled > bar_width) filled = bar_width;
    if (filled < 0) filled = 0;

    char bar[64];
    int bpos = 0;
    for (int i = 0; i < filled; i++) {
        bar[bpos++] = (char)0xe2;
        bar[bpos++] = (char)0x96;
        bar[bpos++] = (char)0x88; // █
    }
    for (int i = filled; i < bar_width; i++) {
        bar[bpos++] = (char)0xe2;
        bar[bpos++] = (char)0x96;
        bar[bpos++] = (char)0x91; // ░
    }
    bar[bpos] = 0;

    fprintf(st->out, "\0337\033[0m\r\n\033[2K\033[2m[pp [%s] %d/%d @ %.1f tok/s | ctx %d/%d]\033[0m\0338",
            bar, cur, total, speed, ctx_pos, max_ctx);
    streamer_reapply_styles(st);
    fprintf(stderr, "\033]0;lfmolith chat [pp %d/%d | %.1f tok/s]\007", cur, total, speed);
    fflush(st->out);
    st->t_last_stat = tn;
}

static inline void streamer_render_think(chat_streamer *st);

static inline void streamer_draw_footer(chat_streamer *st, int gen) {
    if (!st->tty) return;
    st->gen = gen;
    if (st->in_think && !st->raw) {
        streamer_render_think(st);
        return;
    }
    double tn = streamer_now();
    double tps = (tn > st->t_start && gen > 0) ? gen / (tn - st->t_start) : 0.0;
    int pos = (st->get_pos_fn && st->session_ptr) ? st->get_pos_fn(st->session_ptr) : 0;
    fprintf(st->out, "\0337\033[0m\r\n\033[2K\033[2m[pp %d @ %.1f tok/s | tg %d @ %.1f tok/s | ctx %d/%d]\033[0m\0338",
            st->pp_toks, st->pp_speed, gen, tps, pos, st->ctx);
    streamer_reapply_styles(st);
    fprintf(stderr, "\033]0;lfmolith chat [%.1f tok/s | ctx %d/%d]\007", tps, pos, st->ctx);
    fflush(st->out);
    st->t_last_stat = tn;
}

typedef struct {
    const char *p;
    int len;
} think_text_row;

static inline int streamer_wrap_rows(const char *text, int text_len, int max_w, think_text_row *rows, int max_rows) {
    if (text_len <= 0 || max_w <= 0) return 0;
    int n = 0;
    const char *p = text;
    const char *end = text + text_len;

    while (p < end) {
        if (*p == '\n') {
            if (n < max_rows) {
                rows[n].p = p;
                rows[n].len = 0;
                n++;
            } else {
                memmove(rows, rows + 1, sizeof(think_text_row) * (size_t)(max_rows - 1));
                rows[max_rows - 1].p = p;
                rows[max_rows - 1].len = 0;
            }
            p++;
            continue;
        }

        const char *nl = memchr(p, '\n', (size_t)(end - p));
        int line_len = nl ? (int)(nl - p) : (int)(end - p);

        if (line_len <= max_w) {
            if (n < max_rows) {
                rows[n].p = p;
                rows[n].len = line_len;
                n++;
            } else {
                memmove(rows, rows + 1, sizeof(think_text_row) * (size_t)(max_rows - 1));
                rows[max_rows - 1].p = p;
                rows[max_rows - 1].len = line_len;
            }
            p += line_len;
            if (p < end && *p == '\n') p++;
        } else {
            int break_at = max_w;
            for (int i = max_w; i >= max_w / 2; i--) {
                if (p[i] == ' ' || p[i] == '\t') {
                    break_at = i;
                    break;
                }
            }
            if (n < max_rows) {
                rows[n].p = p;
                rows[n].len = break_at;
                n++;
            } else {
                memmove(rows, rows + 1, sizeof(think_text_row) * (size_t)(max_rows - 1));
                rows[max_rows - 1].p = p;
                rows[max_rows - 1].len = break_at;
            }
            p += break_at;
            while (p < end && (*p == ' ' || *p == '\t')) p++;
        }
    }
    return n;
}

static inline void streamer_render_think(chat_streamer *st) {
    if (!st->tty || st->raw) return;
    int max_w = st->cols - 4;
    if (max_w < 10) max_w = 10;
    think_text_row rows[5];
    int n = streamer_wrap_rows(st->think_buf, st->think_len, max_w, rows, 5);

    if (st->think_rendered_lines > 0) {
        fprintf(st->out, "\033[%dA\r\033[J", st->think_rendered_lines);
    } else {
        fprintf(st->out, "\r\033[J");
    }
    double tn = streamer_now();
    double frac = tn - (long long)tn;
    const char *hg = (frac < 0.25) ? "⧗" : "⧖";

    for (int i = 0; i < n; i++) {
        if (i == 0) {
            fprintf(st->out, "\033[2m%s %.*s\033[0m\n", hg, rows[i].len, rows[i].p);
        } else {
            fprintf(st->out, "\033[2m  %.*s\033[0m\n", rows[i].len, rows[i].p);
        }
    }

    /* Render live footer on the line below the thinking lines without trailing \n */
    double tps = (tn > st->t_start && st->gen > 0) ? st->gen / (tn - st->t_start) : 0.0;
    int pos = (st->get_pos_fn && st->session_ptr) ? st->get_pos_fn(st->session_ptr) : 0;
    fprintf(st->out, "\033[2m[pp %d @ %.1f tok/s | tg %d @ %.1f tok/s | ctx %d/%d]\033[0m",
            st->pp_toks, st->pp_speed, st->gen, tps, pos, st->ctx);
    fprintf(stderr, "\033]0;lfmolith chat [%.1f tok/s | ctx %d/%d]\007", tps, pos, st->ctx);
    fflush(st->out);
    st->t_last_stat = tn;

    st->think_rendered_lines = n;
}

static inline void streamer_finish_think(chat_streamer *st) {
    if (st->in_think) {
        if (!st->raw && st->tty) {
            if (st->think_rendered_lines > 0) {
                fprintf(st->out, "\033[%dA\r\033[J", st->think_rendered_lines);
            } else {
                fprintf(st->out, "\r\033[J");
            }
            int max_w = st->cols - 4;
            if (max_w < 10) max_w = 10;
            think_text_row rows[5];
            int n = streamer_wrap_rows(st->think_buf, st->think_len, max_w, rows, 5);
            for (int i = 0; i < n; i++) {
                if (i == 0) {
                    fprintf(st->out, "\033[2m⧖ %.*s\033[0m\n", rows[i].len, rows[i].p);
                } else {
                    fprintf(st->out, "\033[2m  %.*s\033[0m\n", rows[i].len, rows[i].p);
                }
            }
            st->think_rendered_lines = 0;
            st->think_len = 0;
            st->in_think = 0;
            st->col = 0;
            st->at_line_start = 1;
            fputs("\r\n\033[A\r", st->out);
            fflush(st->out);
            streamer_draw_footer(st, st->gen);
        } else if (st->tty) {
            fputs("</think>\033[0m\n", st->out);
            st->in_think = 0;
            st->col = 0;
            st->at_line_start = 1;
        } else {
            fputs("</think>\n", st->out);
            st->in_think = 0;
            st->col = 0;
            st->at_line_start = 1;
        }
    }
}

typedef struct {
    chat_streamer *st;
    tool_call tc;
    char resp_preview[2048];
    char progress_line[128];
    int rendered_lines;
    int in_flight;
} tool_renderer;

static inline void tool_renderer_init(tool_renderer *tr, chat_streamer *st) {
    memset(tr, 0, sizeof *tr);
    tr->st = st;
    tr->in_flight = 1;
}

static inline const char *tool_param_val_color(const char *v) {
    if (!v || !*v) return "\033[32m";
    if (!strcmp(v, "true") || !strcmp(v, "false")) return "\033[35m";
    const char *p = v;
    if (*p == '-' || *p == '+') p++;
    int has_digit = 0;
    while (*p >= '0' && *p <= '9') { p++; has_digit = 1; }
    if (*p == '.' && has_digit) {
        p++;
        while (*p >= '0' && *p <= '9') p++;
    }
    if (has_digit && (*p == 0 || !strcmp(p, "..."))) return "\033[33m";
    return "\033[32m";
}

static inline void format_response_preview(const char *res, int max_w, char *out, size_t out_sz) {
    out[0] = 0;
    if (!res || !*res) {
        snprintf(out, out_sz, "  (empty response)\n");
        return;
    }

    const char *p = res;
    int n_lines = 0;
    while (*p) {
        const char *nl = strchr(p, '\n');
        n_lines++;
        if (!nl) break;
        p = nl + 1;
        if (*p == 0) break;
    }

    if (n_lines <= 8) {
        p = res;
        size_t off = 0;
        while (*p && off < out_sz - 1) {
            const char *nl = strchr(p, '\n');
            int len = nl ? (int)(nl - p) : (int)strlen(p);
            if (len > max_w) len = max_w;
            int w = snprintf(out + off, out_sz - off, "  %.*s\n", len, p);
            if (w < 0 || (size_t)w >= out_sz - off) break;
            off += (size_t)w;
            if (!nl) break;
            p = nl + 1;
            if (*p == 0) break;
        }
    } else {
        size_t off = 0;
        p = res;
        for (int i = 0; i < 4 && *p; i++) {
            const char *nl = strchr(p, '\n');
            int len = nl ? (int)(nl - p) : (int)strlen(p);
            if (len > max_w) len = max_w;
            int w = snprintf(out + off, out_sz - off, "  %.*s\n", len, p);
            if (w < 0 || (size_t)w >= out_sz - off) break;
            off += (size_t)w;
            if (!nl) break;
            p = nl + 1;
        }
        int omitted = n_lines - 8;
        int w = snprintf(out + off, out_sz - off, "  ... (%d lines omitted) ...\n", omitted > 0 ? omitted : 1);
        if (w > 0 && (size_t)w < out_sz - off) off += (size_t)w;

        const char *last4[4] = { NULL, NULL, NULL, NULL };
        int last4_len[4] = { 0, 0, 0, 0 };
        p = res;
        int cur = 0;
        while (*p) {
            const char *nl = strchr(p, '\n');
            int len = nl ? (int)(nl - p) : (int)strlen(p);
            for (int k = 0; k < 4; k++) {
                if (cur == n_lines - (4 - k)) {
                    last4[k] = p;
                    last4_len[k] = len;
                }
            }
            cur++;
            if (!nl) break;
            p = nl + 1;
            if (*p == 0) break;
        }
        for (int i = 0; i < 4; i++) {
            if (last4[i]) {
                int len = last4_len[i];
                if (len > max_w) len = max_w;
                w = snprintf(out + off, out_sz - off, "  %.*s\n", len, last4[i]);
                if (w > 0 && (size_t)w < out_sz - off) off += (size_t)w;
            }
        }
    }
}

static inline int tool_renderer_render(tool_renderer *tr) {
    if (!tr->st || !tr->st->tty || tr->st->raw) return 0;
    FILE *out = tr->st->out;
    int cols = tr->st->cols;
    int max_w = cols - 4;
    if (max_w < 10) max_w = 10;

    if (tr->rendered_lines > 0) {
        fprintf(out, "\033[%dA\r\033[J", tr->rendered_lines);
    }

    int lines = 0;

    /* Line 1: circle + tool name */
    const char *fn = tr->tc.func_name[0] ? tr->tc.func_name : "...";
    if (tr->in_flight) {
        fprintf(out, "\033[33m○\033[0m \033[1m%s\033[0m\n", fn);
    } else {
        fprintf(out, "\033[32m●\033[0m \033[1m%s\033[0m\n", fn);
    }
    lines++;

    /* Parameters */
    for (int i = 0; i < tr->tc.n_params; i++) {
        char val_buf[256];
        int vlen = (int)strlen(tr->tc.params[i].value);
        int avail = max_w - (int)strlen(tr->tc.params[i].name) - 1;
        if (avail < 5) avail = 5;
        if (avail >= (int)sizeof(val_buf)) avail = (int)sizeof(val_buf) - 1;
        if (vlen > avail) {
            int clip = avail - 3 > 0 ? avail - 3 : 1;
            snprintf(val_buf, sizeof(val_buf), "%.*s...", clip, tr->tc.params[i].value);
        } else {
            snprintf(val_buf, sizeof(val_buf), "%.*s", (int)sizeof(val_buf) - 1, tr->tc.params[i].value);
        }
        fprintf(out, "  \033[36m%s\033[0m %s%s\033[0m\n",
                tr->tc.params[i].name,
                tool_param_val_color(val_buf),
                val_buf);
        lines++;
    }

    /* Response preview lines (if any) */
    if (tr->resp_preview[0]) {
        const char *p = tr->resp_preview;
        while (*p) {
            const char *nl = strchr(p, '\n');
            int len = nl ? (int)(nl - p) : (int)strlen(p);
            fprintf(out, "%.*s\n", len, p);
            lines++;
            if (!nl) break;
            p = nl + 1;
            if (*p == 0) break;
        }
    }

    /* Progress line (if any) */
    if (tr->progress_line[0]) {
        fprintf(out, "  %s\n", tr->progress_line);
        lines++;
    }

    fflush(out);
    tr->rendered_lines = lines;
    return lines;
}

static inline void tool_renderer_update_stream(tool_renderer *tr, const char *tc_buf) {
    tools_parse_streaming(tc_buf, &tr->tc);
    tool_renderer_render(tr);
}

static inline void tool_renderer_set_response(tool_renderer *tr, const char *res) {
    int max_w = tr->st ? (tr->st->cols - 4) : 76;
    if (max_w < 10) max_w = 10;
    format_response_preview(res, max_w, tr->resp_preview, sizeof(tr->resp_preview));
    tool_renderer_render(tr);
}

static inline void tool_renderer_finish(tool_renderer *tr, int pp_toks, double pp_speed) {
    tr->in_flight = 0;
    snprintf(tr->progress_line, sizeof(tr->progress_line),
             "\033[2m[pp %d @ %.1f tok/s]\033[0m", pp_toks, pp_speed);
    tool_renderer_render(tr);
    tr->rendered_lines = 0; /* Finalize: do not erase in future renders */
}

static inline void tool_call_pp_callback(void *user, int cur, int total, double t0, int ctx_pos, int max_ctx) {
    (void)ctx_pos; (void)max_ctx;
    tool_renderer *tr = (tool_renderer *)user;
    if (!tr) return;
    double tn = streamer_now();
    double dt = tn - t0;
    double speed = (dt > 0.0 && cur > 0) ? cur / dt : 0.0;
    int bar_width = 10;
    int filled = (total > 0) ? (cur * bar_width) / total : 0;
    if (filled > bar_width) filled = bar_width;
    if (filled < 0) filled = 0;
    char bar[64];
    int bpos = 0;
    for (int i = 0; i < filled; i++) {
        bar[bpos++] = (char)0xe2; bar[bpos++] = (char)0x96; bar[bpos++] = (char)0x88;
    }
    for (int i = filled; i < bar_width; i++) {
        bar[bpos++] = (char)0xe2; bar[bpos++] = (char)0x96; bar[bpos++] = (char)0x91;
    }
    bar[bpos] = 0;
    snprintf(tr->progress_line, sizeof(tr->progress_line),
             "\033[2m[pp [%s] %d/%d @ %.1f tok/s]\033[0m", bar, cur, total, speed);
    tool_renderer_render(tr);
}

static inline void streamer_init(chat_streamer *st, FILE *out, int tty, int think, int raw, int pp_toks, double pp_speed,
                                 int ctx, int (*get_pos_fn)(const void *), const void *session_ptr, double t_start) {
    memset(st, 0, sizeof *st);
    st->out = out ? out : stdout;
    st->tty = tty;
    st->raw = raw;
    st->is_light = streamer_detect_light_theme();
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
            if (raw) {
                fputs("\r\n\033[A\r", st->out);
                fputs("\033[2m<think>", st->out);
                st->col = 7;
                st->at_line_start = 0;
                streamer_draw_footer(st, 0);
            } else {
                st->think_len = 0;
                st->think_rendered_lines = 0;
                streamer_render_think(st);
            }
        } else {
            fputs("\r\n\033[A\r", st->out);
            fflush(st->out);
            streamer_draw_footer(st, 0);
        }
    }
}

static inline void streamer_on_tool_call_start(chat_streamer *st) {
    if (!st->tty) return;
    fputs("\0337\033[0m\r\n\033[2K\0338\033[0m", st->out);
    fflush(st->out);
}

static inline void streamer_on_tool_call_end(chat_streamer *st, int think, int pp_res_toks, double pp_speed) {
    st->pp_toks = pp_res_toks;
    st->pp_speed = pp_speed;
    if (st->tty) {
        if (think) {
            st->in_think = 1;
            if (st->raw) {
                fputs("\r\n\033[A\r", st->out);
                fputs("\033[2m<think>", st->out);
                st->col = 7;
                st->at_line_start = 0;
                streamer_draw_footer(st, st->gen);
            } else {
                st->think_len = 0;
                st->think_rendered_lines = 0;
                streamer_render_think(st);
            }
        } else {
            fputs("\r\n\033[A\r", st->out);
            st->in_think = 0;
            st->col = 0;
            st->at_line_start = 1;
            streamer_draw_footer(st, st->gen);
        }
        fflush(st->out);
    }
}

static inline void streamer_finish(chat_streamer *st) {
    if (st->tty) {
        if (st->in_think) {
            streamer_finish_think(st);
        }
        if (st->is_heading) {
            fputs(" " HEADING_RESET, st->out);
            st->is_heading = 0;
        }
        if (st->in_code_block) {
            if (st->col > 0 || (st->is_first_code_line && st->code_lang[0])) {
                if (st->code_line_start) {
                    fputs(streamer_code_style(st), st->out);
                }
                if (st->is_first_code_line && st->code_lang[0]) {
                    int tag_len = (int)strlen(st->code_lang) + 2;
                    if (st->col + tag_len <= st->cols) {
                        while (st->col < st->cols - tag_len) {
                            fputc(' ', st->out);
                            st->col++;
                        }
                        fprintf(st->out, " %s ", st->code_lang);
                        st->col += tag_len;
                    }
                }
                while (st->col < st->cols) { fputc(' ', st->out); st->col++; }
                fputs(CODE_RESET, st->out);
                streamer_newline(st);
            }
            st->in_code_block = 0;
            st->code_line_start = 0;
            st->is_first_code_line = 0;
            st->code_lang[0] = 0;
        }
        if (st->n_pending > 0) {
            for (int i = 0; i < st->n_pending; i++) fputc(st->pending[i], st->out);
            st->n_pending = 0;
        }
        fputs("\033[0m\r\n\033[2K\r", st->out);
        fprintf(stderr, "\033]0;lfmolith chat\007");
        fflush(st->out);
    } else {
        fputc('\n', st->out);
    }
}

static inline void streamer_write(chat_streamer *st, const char *raw_buf, int raw_len) {
    if (raw_len <= 0) return;
    if (!st->tty) {
        fwrite(raw_buf, 1, (size_t)raw_len, st->out);
        return;
    }

    streamer_update_cols(st);

    char combined[1024];
    int len = 0;
    if (st->n_pending > 0) {
        memcpy(combined, st->pending, (size_t)st->n_pending);
        len += st->n_pending;
        st->n_pending = 0;
    }
    if ((size_t)(len + raw_len) >= sizeof(combined)) {
        raw_len = (int)sizeof(combined) - len - 1;
    }
    memcpy(combined + len, raw_buf, (size_t)raw_len);
    len += raw_len;
    combined[len] = 0;

    const char *p = combined;
    const char *end = combined + len;

    while (p < end) {
        /* Check for <think> and </think> tags */
        if (!st->in_think && (end - p >= 7) && !strncmp(p, "<think>", 7)) {
            p += 7;
            st->in_think = 1;
            if (st->raw || !st->tty) {
                fputs("\033[2m<think>", st->out);
                st->col += 7;
                st->at_line_start = 0;
            } else {
                st->think_len = 0;
                st->think_rendered_lines = 0;
            }
            continue;
        }
        if (st->in_think && (end - p >= 8) && !strncmp(p, "</think>", 8)) {
            p += 8;
            if (st->raw || !st->tty) {
                fputs("</think>\033[0m", st->out);
                streamer_newline(st);
            } else {
                streamer_finish_think(st);
            }
            st->in_think = 0;
            continue;
        }

        /* If inside thinking and !raw */
        if (st->in_think && !st->raw && st->tty) {
            const char *ct = strstr(p, "</think>");
            if (ct) {
                int pre = (int)(ct - p);
                if (pre > 0) {
                    if (st->think_len + pre < (int)sizeof(st->think_buf) - 1) {
                        memcpy(st->think_buf + st->think_len, p, (size_t)pre);
                        st->think_len += pre;
                        st->think_buf[st->think_len] = 0;
                    }
                }
                streamer_finish_think(st);
                p = ct + 8;
                continue;
            } else {
                int rem = (int)(end - p);
                int defer = 0;
                for (int d = 1; d <= 7 && d <= rem; d++) {
                    if (!strncmp(end - d, "</think>", (size_t)d)) {
                        defer = d;
                        break;
                    }
                }
                if (defer > 0) {
                    memcpy(st->pending, end - defer, (size_t)defer);
                    st->n_pending = defer;
                    rem -= defer;
                }
                if (rem > 0) {
                    if (st->think_len + rem < (int)sizeof(st->think_buf) - 1) {
                        memcpy(st->think_buf + st->think_len, p, (size_t)rem);
                        st->think_len += rem;
                        st->think_buf[st->think_len] = 0;
                    }
                    p += rem;
                    streamer_render_think(st);
                }
                break;
            }
        }

        /* Check for markdown heading at line start (allow up to 3 leading spaces) */
        if (st->at_line_start) {
            const char *sp = p;
            while (sp < end && (*sp == ' ' || *sp == '\t') && (sp - p) < 4) sp++;
            if (sp < end && *sp == '#') {
                const char *hp = sp;
                while (hp < end && *hp == '#') hp++;
                if (hp == end && (end - sp) <= 6) {
                    /* Incomplete heading prefix at end of chunk: defer to pending */
                    while (p < end && st->n_pending < (int)sizeof(st->pending) - 1) {
                        st->pending[st->n_pending++] = *p++;
                    }
                    break;
                }
                if (hp < end && *hp == ' ') {
                    p = sp;
                    st->is_heading = 1;
                    fputs(HEADING_STYLE " ", st->out);
                    st->col += 1;
                    st->at_line_start = 0;
                    continue;
                }
            }
        }

        /* Defer incomplete tokens at very end of chunk */
        if (p == end - 1 && (*p == '*' || *p == '_' || *p == '`' || *p == '<')) {
            st->pending[st->n_pending++] = *p;
            p++;
            break;
        }
        if (p == end - 2 && (*p == '<' || (*p == '`' && p[1] == '`'))) {
            st->pending[0] = p[0];
            st->pending[1] = p[1];
            st->n_pending = 2;
            p += 2;
            break;
        }

        /* Code block start: ``` */
        if (!st->in_code_block && !strncmp(p, "```", 3)) {
            const char *nl = memchr(p + 3, '\n', (size_t)(end - (p + 3)));
            if (!nl) {
                while (p < end && st->n_pending < (int)sizeof(st->pending) - 1) {
                    st->pending[st->n_pending++] = *p++;
                }
                break;
            }
            int lang_len = (int)(nl - (p + 3));
            while (lang_len > 0 && isspace((unsigned char)p[3 + lang_len - 1])) lang_len--;
            if (lang_len >= (int)sizeof(st->code_lang)) lang_len = (int)sizeof(st->code_lang) - 1;
            memcpy(st->code_lang, p + 3, (size_t)lang_len);
            st->code_lang[lang_len] = 0;
            p = nl + 1;

            if (st->col > 0) streamer_newline(st);

            st->in_code_block = 1;
            st->code_line_start = 1;
            st->is_first_code_line = 1;
            continue;
        }

        /* Code block end: ``` */
        if (st->in_code_block && !strncmp(p, "```", 3)) {
            p += 3;
            while (p < end && *p != '\n') p++;
            if (p < end && *p == '\n') p++;

            /* If there was a partially written line without newline */
            if (st->col > 0 || (st->is_first_code_line && st->code_lang[0])) {
                if (st->code_line_start) {
                    fputs(streamer_code_style(st), st->out);
                }
                if (st->is_first_code_line && st->code_lang[0]) {
                    int tag_len = (int)strlen(st->code_lang) + 2;
                    if (st->col + tag_len <= st->cols) {
                        while (st->col < st->cols - tag_len) {
                            fputc(' ', st->out);
                            st->col++;
                        }
                        fprintf(st->out, " %s ", st->code_lang);
                        st->col += tag_len;
                    }
                }
                while (st->col < st->cols) { fputc(' ', st->out); st->col++; }
                fputs(CODE_RESET, st->out);
                streamer_newline(st);
            }

            st->in_code_block = 0;
            st->code_line_start = 0;
            st->is_first_code_line = 0;
            st->code_lang[0] = 0;
            continue;
        }

        /* Inline code toggle: ` */
        if (*p == '`' && !st->in_code_block) {
            p++;
            st->in_inline_code = !st->in_inline_code;
            if (st->in_inline_code) {
                fputs(streamer_code_style(st), st->out);
            } else {
                fputs(CODE_RESET, st->out);
                streamer_reapply_styles(st);
            }
            continue;
        }

        /* Inside code block */
        if (st->in_code_block) {
            if (st->code_line_start) {
                fputs(streamer_code_style(st), st->out);
                st->col = 0;
                st->code_line_start = 0;
            }
            char c = *p++;
            if (c == '\n') {
                if (st->is_first_code_line && st->code_lang[0]) {
                    int tag_len = (int)strlen(st->code_lang) + 2;
                    if (st->col + tag_len <= st->cols) {
                        while (st->col < st->cols - tag_len) {
                            fputc(' ', st->out);
                            st->col++;
                        }
                        fprintf(st->out, " %s ", st->code_lang);
                        st->col += tag_len;
                    }
                    st->is_first_code_line = 0;
                }
                while (st->col < st->cols) {
                    fputc(' ', st->out);
                    st->col++;
                }
                fputs(CODE_RESET, st->out);
                streamer_newline(st);
                st->code_line_start = 1;
            } else {
                if (st->col >= st->cols - 1) {
                    while (st->col < st->cols) {
                        fputc(' ', st->out);
                        st->col++;
                    }
                    fputs(CODE_RESET, st->out);
                    streamer_newline(st);
                    fputs(streamer_code_style(st), st->out);
                    st->col = 0;
                    st->is_first_code_line = 0;
                }
                fputc(c, st->out);
                if ((c & 0xc0) != 0x80) st->col++;
            }
            continue;
        }

        /* Inside inline code */
        if (st->in_inline_code) {
            char c = *p++;
            if (c == '\n') {
                fputs(CODE_RESET, st->out);
                streamer_newline(st);
            } else {
                if (st->col >= st->cols - 2) {
                    fputs(CODE_RESET, st->out);
                    streamer_newline(st);
                    fputs(streamer_code_style(st), st->out);
                }
                fputc(c, st->out);
                if ((c & 0xc0) != 0x80) st->col++;
                st->at_line_start = 0;
            }
            continue;
        }

        /* Bold: ** */
        if (!strncmp(p, "**", 2)) {
            p += 2;
            st->is_bold = !st->is_bold;
            if (st->is_bold) fputs("\033[1m", st->out);
            else {
                fputs("\033[22m", st->out);
                streamer_reapply_styles(st);
            }
            continue;
        }

        /* Bullet at line start: * item */
        if (st->at_line_start && (end - p >= 2) && p[0] == '*' && p[1] == ' ') {
            p += 2;
            fputs("  • ", st->out);
            st->col += 4;
            st->at_line_start = 0;
            continue;
        }

        /* Italic: * or _ (avoid matching inside snake_case identifiers) */
        if (*p == '*' || (*p == '_' && !(p > combined && isalnum((unsigned char)*(p - 1)) && p + 1 < end && isalnum((unsigned char)*(p + 1))))) {
            p++;
            st->is_italic = !st->is_italic;
            if (st->is_italic) fputs("\033[3m", st->out);
            else fputs("\033[23m", st->out);
            continue;
        }

        /* Word soft-wrapping on whitespace */
        if (*p == ' ' || *p == '\t') {
            const char *w = p + 1;
            int wlen = 0;
            while (w < end && *w != ' ' && *w != '\t' && *w != '\n' && *w != '*' && *w != '`') {
                if ((*w & 0xc0) != 0x80) wlen++;
                w++;
            }
            if (st->col > 0 && st->col + 1 + wlen > st->cols - 2) {
                streamer_newline(st);
                p++;
                continue;
            }
        }

        /* Explicit newline */
        if (*p == '\n') {
            p++;
            if (st->is_heading) {
                fputs(" " HEADING_RESET, st->out);
                st->is_heading = 0;
            }
            streamer_newline(st);
            continue;
        }

        /* Character output */
        char c = *p++;
        if (st->col >= st->cols - 2) {
            streamer_newline(st);
        }
        fputc(c, st->out);
        if ((c & 0xc0) != 0x80) st->col++;
        st->at_line_start = 0;
    }
}

#endif
