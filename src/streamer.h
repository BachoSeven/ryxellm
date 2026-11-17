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

/* DEC Private Mode 2026: Synchronized Output (BSU / ESU) for flicker-free terminal updates */
#define SYNC_BEGIN_SEQ   "\033[?2026h"
#define SYNC_END_SEQ     "\033[?2026l"

/* Tracks the visible column width of each emitted \n-terminated line so that
 * physical terminal rows can be recomputed accurately after terminal width reflows. */
typedef struct {
    int *widths;
    int count;
    int cap;
} term_line_tracker;

static inline void line_tracker_reset(term_line_tracker *lt) {
    if (!lt) return;
    lt->count = 0;
}

static inline void line_tracker_free(term_line_tracker *lt) {
    if (!lt) return;
    free(lt->widths);
    lt->widths = NULL;
    lt->count = 0;
    lt->cap = 0;
}

static inline void line_tracker_push(term_line_tracker *lt, int width) {
    if (!lt) return;
    if (lt->count >= lt->cap) {
        int ncap = lt->cap ? lt->cap * 2 : 256;
        int *nw = (int *)realloc(lt->widths, sizeof(int) * (size_t)ncap);
        if (!nw) return;
        lt->widths = nw;
        lt->cap = ncap;
    }
    lt->widths[lt->count++] = width < 0 ? 0 : width;
}

static inline int line_tracker_phys_rows(const term_line_tracker *lt, int cols) {
    if (!lt || lt->count <= 0) return 0;
    if (cols <= 0) cols = 80;
    int rows = 0;
    for (int i = 0; i < lt->count; i++) {
        int w = lt->widths[i];
        rows += (w <= 0) ? 1 : ((w + cols - 1) / cols);
    }
    return rows;
}

typedef enum {
    DISPLAY_MODE_STANDARD = 0,
    DISPLAY_MODE_FULL,
    DISPLAY_MODE_COMPACT,
    DISPLAY_MODE_COUNT
} display_mode;

static inline const char *display_mode_name(display_mode mode) {
    switch (mode) {
        case DISPLAY_MODE_STANDARD: return "standard";
        case DISPLAY_MODE_FULL:     return "full";
        case DISPLAY_MODE_COMPACT:  return "compact";
        default:                    return "standard";
    }
}

static inline int display_mode_parse(const char *str, display_mode *out) {
    if (!str) return -1;
    if (!strcasecmp(str, "standard")) { if (out) *out = DISPLAY_MODE_STANDARD; return 0; }
    if (!strcasecmp(str, "full"))     { if (out) *out = DISPLAY_MODE_FULL; return 0; }
    if (!strcasecmp(str, "compact"))  { if (out) *out = DISPLAY_MODE_COMPACT; return 0; }
    return -1;
}

typedef struct {
    int is_dim;
    const char *base_style;     /* e.g. "\033[2m" for dim, "" for normal */
    const char *heading_style;  /* e.g. muted blue for dim, bright blue for normal */
    const char *heading_reset;
    const char *code_style;     /* e.g. dimmed code bg for dim, normal code bg for normal */
    const char *code_reset;
    const char *bold_style;     /* "\033[1m" */
    const char *bold_reset;     /* "\033[22;2m" for dim, "\033[22m" for normal */
    const char *italic_style;   /* "\033[3m" */
    const char *italic_reset;   /* "\033[23;2m" for dim, "\033[23m" for normal */
} markdown_palette;

static inline markdown_palette streamer_get_palette(int is_light, int is_dim) {
    markdown_palette pal;
    pal.is_dim = is_dim;
    if (is_dim) {
        pal.base_style    = "\033[2m";
        pal.heading_style = "\033[2;1;38;2;230;230;230;48;2;45;75;130m";
        pal.heading_reset = "\033[22;39;49;2m";
        pal.code_style    = is_light ? "\033[2;48;2;230;230;230;38;2;60;60;60m"
                                     : "\033[2;48;2;40;44;52;38;2;190;190;190m";
        pal.code_reset    = "\033[49;39;2m";
        pal.bold_style    = "\033[1m";
        pal.bold_reset    = "\033[22;2m";
        pal.italic_style  = "\033[3m";
        pal.italic_reset  = "\033[23;2m";
    } else {
        pal.base_style    = "";
        pal.heading_style = HEADING_STYLE;
        pal.heading_reset = HEADING_RESET;
        pal.code_style    = is_light ? CODE_STYLE_LIGHT : CODE_STYLE_DARK;
        pal.code_reset    = CODE_RESET;
        pal.bold_style    = "\033[1m";
        pal.bold_reset    = "\033[22m";
        pal.italic_style  = "\033[3m";
        pal.italic_reset  = "\033[23m";
    }
    return pal;
}

typedef struct {
    FILE *out;
    int tty;
    int raw;
    int cols;
    int col;
    int is_light;
    int in_think;
    int think_rendered_lines;
    char *think_buf;
    int think_len;
    int think_cap;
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
    int spec_draft;
    int spec_accept;
    int mtp_draft;
    int mtp_accept;
    int (*get_pos_fn)(const void *);
    const void *session_ptr;
    char pending[32];
    int n_pending;
    char post_think_ws[64];
    int n_post_think_ws;
    int just_finished_think;
    int total_lines; /* lines committed by this streamer */
    int conv_lines;  /* full conversation lines count */
    display_mode disp_mode;
    double t_think_start;
    double think_duration;
    void (*on_think_finish_cb)(void *user, const char *think_text, int len, double duration);
    void *think_finish_user;
    int sync_output; /* 1 if terminal supports DEC Mode 2026 synchronized output */
    term_line_tracker *lt; /* optional line-width tracker for reflow-compensated redraws */
    const char *think_open;  /* optional override (default "<think>") */
    const char *think_close; /* optional override (default "</think>") */
    void (*on_text_cb)(void *user, const char *text, int len);
    void *text_user;
} chat_streamer;

static inline const char *streamer_think_open(const chat_streamer *st) {
    return (st && st->think_open) ? st->think_open : "<think>";
}

static inline const char *streamer_think_close(const chat_streamer *st) {
    return (st && st->think_close) ? st->think_close : "</think>";
}

static inline void streamer_set_think_tags(chat_streamer *st, const char *open_tag, const char *close_tag) {
    if (!st) return;
    st->think_open = open_tag;
    st->think_close = close_tag;
}

static inline int streamer_total_lines(const chat_streamer *st) {
    return st ? st->total_lines : 0;
}

static inline int streamer_conv_lines(const chat_streamer *st) {
    return st ? st->conv_lines : 0;
}

static inline int streamer_get_terminal_cols(void) {
    struct winsize ws;
    if (ioctl(STDOUT_FILENO, TIOCGWINSZ, &ws) == 0 && ws.ws_col > 10) {
        return (int)ws.ws_col;
    }
    return 80;
}

static inline int streamer_get_terminal_rows(void) {
    struct winsize ws;
    if (ioctl(STDOUT_FILENO, TIOCGWINSZ, &ws) == 0 && ws.ws_row > 0) {
        return (int)ws.ws_row;
    }
    return 0;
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

static inline int streamer_detect_sync_output(void) {
    static int cached = -1;
    if (cached != -1) return cached;

    const char *env = getenv("LFM_SYNC_OUTPUT");
    if (env && *env) {
        if (!strcmp(env, "0") || !strcasecmp(env, "false") || !strcasecmp(env, "off") || !strcasecmp(env, "no")) {
            cached = 0;
            return cached;
        }
        if (!strcmp(env, "1") || !strcasecmp(env, "true") || !strcasecmp(env, "on") || !strcasecmp(env, "yes")) {
            cached = 1;
            return cached;
        }
    }

    const char *term = getenv("TERM");
    if (!term || !*term || !strcmp(term, "dumb")) {
        cached = 0;
        return cached;
    }

    /* Method 1: DECRQM query for DEC private mode 2026 (Synchronized Output)
     * followed by DA1 (\033[c) as an immediate terminator sentinel. */
    if (isatty(STDIN_FILENO) && isatty(STDOUT_FILENO)) {
        struct termios oldt, raw;
        if (tcgetattr(STDIN_FILENO, &oldt) == 0) {
            raw = oldt;
            raw.c_lflag &= ~(ICANON | ECHO);
            raw.c_cc[VMIN] = 0;
            raw.c_cc[VTIME] = 0;
            if (tcsetattr(STDIN_FILENO, TCSANOW, &raw) == 0) {
                ssize_t w = write(STDOUT_FILENO, "\033[?2026$p\033[c", 12);
                (void)w;

                char resp[128];
                int rlen = 0;
                struct pollfd pfd = { .fd = STDIN_FILENO, .events = POLLIN, .revents = 0 };
                while (rlen < (int)sizeof(resp) - 1) {
                    if (poll(&pfd, 1, 30) <= 0 || !(pfd.revents & POLLIN)) break;
                    ssize_t k = read(STDIN_FILENO, resp + rlen, (size_t)(sizeof(resp) - 1 - rlen));
                    if (k <= 0) break;
                    rlen += (int)k;
                    resp[rlen] = 0;
                    if (strchr(resp, 'c') != NULL) break;
                }
                tcsetattr(STDIN_FILENO, TCSANOW, &oldt);

                const char *rpm = strstr(resp, "\033[?2026;");
                if (rpm) {
                    int ps = atoi(rpm + 8);
                    /* DECRPM Ps: 1=set, 2=reset (supported), 3=permanently set */
                    cached = (ps == 1 || ps == 2 || ps == 3) ? 1 : 0;
                    return cached;
                }
            }
        }
    }

    /* Method 2: Environment heuristics for modern terminals supporting DEC mode 2026 */
    if (getenv("KITTY_WINDOW_ID") || getenv("GHOSTTY_RESOURCES_DIR") ||
        getenv("WEZTERM_EXECUTABLE") || getenv("ALACRITTY_LOG") ||
        getenv("ALACRITTY_SOCKET") || getenv("WT_SESSION") ||
        getenv("ITERM_SESSION_ID") || getenv("VTE_VERSION") ||
        getenv("KONSOLE_VERSION") || getenv("TMUX")) {
        cached = 1;
        return cached;
    }
    if (strstr(term, "kitty") || strstr(term, "ghostty") || strstr(term, "wezterm") ||
        strstr(term, "foot") || strstr(term, "alacritty") || strstr(term, "contour") ||
        strstr(term, "mintty") || strstr(term, "xterm-256color") ||
        strstr(term, "tmux") || strstr(term, "screen")) {
        cached = 1;
        return cached;
    }

    cached = 0;
    return cached;
}

static inline int *streamer_global_sync_depth(void) {
    static int depth = 0;
    return &depth;
}

static inline void term_sync_begin(FILE *out, int sync_enabled) {
    if (!out || !sync_enabled) return;
    int *d = streamer_global_sync_depth();
    if ((*d)++ == 0) {
        fputs(SYNC_BEGIN_SEQ, out);
    }
}

static inline void term_sync_end(FILE *out, int sync_enabled) {
    if (!out) return;
    int *d = streamer_global_sync_depth();
    if (!sync_enabled) {
        if (*d == 0) fflush(out);
        return;
    }
    if (*d > 0 && --(*d) == 0) {
        fputs(SYNC_END_SEQ, out);
        fflush(out);
    }
}

static inline void streamer_sync_begin(chat_streamer *st) {
    if (!st || !st->tty) return;
    term_sync_begin(st->out, st->sync_output);
}

static inline void streamer_sync_end(chat_streamer *st) {
    if (!st || !st->tty) return;
    term_sync_end(st->out, st->sync_output);
}

static inline void streamer_clear_lines(FILE *out, int lines_up, int clear_cur_line, int always_erase_below) {
    if (!out) return;
    if (clear_cur_line) {
        fputs("\r\033[2K", out);
    }
    if (lines_up > 0) {
        int up = lines_up;
        int fd = fileno(out);
        struct winsize ws;
        if (fd >= 0 && ioctl(fd, TIOCGWINSZ, &ws) == 0 && ws.ws_row > 0) {
            if (up >= ws.ws_row) up = ws.ws_row - 1;
        }
        if (up > 0) fprintf(out, "\033[%dA\r\033[J", up);
        else fputs("\r\033[J", out);
    } else if (always_erase_below) {
        fputs("\r\033[J", out);
    }
}

static inline void streamer_clear_for_redraw(FILE *out, int lines_up, int force_full_clear) {
    if (!out) return;
    int fd = fileno(out);
    struct winsize ws;
    int term_rows = 0;
    if (fd >= 0 && ioctl(fd, TIOCGWINSZ, &ws) == 0 && ws.ws_row > 0) {
        term_rows = (int)ws.ws_row;
    }
    if (force_full_clear || (term_rows > 1 && lines_up >= term_rows - 1)) {
        /* Conversation height reaches or exceeds viewport height (or scrolled into scrollback):
         * clear viewport + scrollback buffer and position cursor at top-left (1,1). */
        fputs("\033[H\033[2J\033[3J", out);
        return;
    }
    fputs("\r\033[2K", out);
    if (lines_up > 0) {
        fprintf(out, "\033[%dA\r\033[J", lines_up);
    } else {
        fputs("\r\033[J", out);
    }
}

static inline const char *streamer_code_style(const chat_streamer *st) {
    return (st && !st->is_light) ? CODE_STYLE_DARK : CODE_STYLE_LIGHT;
}

static inline void streamer_reapply_styles(chat_streamer *st) {
    if (!st->tty) return;
    markdown_palette pal = streamer_get_palette(st->is_light, st->in_think);
    if (pal.base_style[0]) fputs(pal.base_style, st->out);
    if (st->is_heading) fputs(pal.heading_style, st->out);
    if (st->is_bold) fputs(pal.bold_style, st->out);
    if (st->is_italic) fputs(pal.italic_style, st->out);
    if (st->in_inline_code || st->in_code_block) fputs(pal.code_style, st->out);
}

static inline void streamer_newline(chat_streamer *st) {
    if (st->tty) {
        if (st->is_heading) {
            markdown_palette pal = streamer_get_palette(st->is_light, st->in_think);
            fputc(' ', st->out);
            st->col++;
            fputs(pal.heading_reset, st->out);
            st->is_heading = 0;
        }
        fputs("\033[0m\r\n\033[2K\r\n\033[A\r", st->out);
        streamer_reapply_styles(st);
    } else {
        fputc('\n', st->out);
    }
    if (st->lt) line_tracker_push(st->lt, st->col);
    st->total_lines++;
    st->conv_lines++;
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

    streamer_sync_begin(st);
    fprintf(st->out, "\0337\033[0m\r\n\033[2K\033[2m[pp [%s] %d/%d @ %.1f tok/s | ctx %d/%d]\033[0m\0338",
            bar, cur, total, speed, ctx_pos, max_ctx);
    streamer_reapply_styles(st);
    fprintf(stderr, "\033]0;lfmolith chat [pp %d/%d | %.1f tok/s]\007", cur, total, speed);
    streamer_sync_end(st);
    st->t_last_stat = tn;
}

static inline void streamer_render_think(chat_streamer *st);

static inline void streamer_format_footer(char *buf, size_t cap, int pp_toks, double pp_speed,
                                          int gen, double tg_speed, int spec_accept, int spec_draft,
                                          int mtp_accept, int mtp_draft, int ctx_pos, int max_ctx) {
    char ngram_part[64] = { 0 };
    char mtp_part[64] = { 0 };
    if (spec_draft > 0) {
        double pct = (100.0 * spec_accept) / spec_draft;
        snprintf(ngram_part, sizeof ngram_part, " | ngram %d/%d (%.1f%%)", spec_accept, spec_draft, pct);
    }
    if (mtp_draft > 0) {
        double pct = (100.0 * mtp_accept) / mtp_draft;
        snprintf(mtp_part, sizeof mtp_part, " | mtp %d/%d (%.1f%%)", mtp_accept, mtp_draft, pct);
    }
    snprintf(buf, cap, "[pp %d @ %.1f tok/s | tg %d @ %.1f tok/s%s%s | ctx %d/%d]",
             pp_toks, pp_speed, gen, tg_speed, ngram_part, mtp_part, ctx_pos, max_ctx);
}

static inline void streamer_draw_footer_ex(chat_streamer *st, int gen, int on_cur_line) {
    if (!st->tty) return;
    st->gen = gen;
    if (st->in_think && !st->raw) {
        streamer_render_think(st);
        return;
    }
    double tn = streamer_now();
    double tps = (tn > st->t_start && gen > 0) ? gen / (tn - st->t_start) : 0.0;
    int pos = (st->get_pos_fn && st->session_ptr) ? st->get_pos_fn(st->session_ptr) : 0;
    char fbuf[256];
    streamer_format_footer(fbuf, sizeof fbuf, st->pp_toks, st->pp_speed, gen, tps,
                           st->spec_accept, st->spec_draft,
                           st->mtp_accept, st->mtp_draft, pos, st->ctx);
    streamer_sync_begin(st);
    fprintf(st->out, on_cur_line ? "\0337\033[0m\r\033[2K\033[2m%s\033[0m\0338"
                                 : "\0337\033[0m\r\n\033[2K\033[2m%s\033[0m\0338",
            fbuf);
    streamer_reapply_styles(st);
    fprintf(stderr, "\033]0;lfmolith chat [%.1f tok/s | ctx %d/%d]\007", tps, pos, st->ctx);
    streamer_sync_end(st);
    st->t_last_stat = tn;
}

static inline void streamer_draw_footer(chat_streamer *st, int gen) {
    streamer_draw_footer_ex(st, gen, 0);
}

typedef struct {
    const char *p;
    int len;
} think_text_row;

static inline int utf8_char_len(unsigned char c) {
    if ((c & 0x80) == 0) return 1;
    if ((c & 0xe0) == 0xc0) return 2;
    if ((c & 0xf0) == 0xe0) return 3;
    if ((c & 0xf8) == 0xf0) return 4;
    return 1;
}

static inline int utf8_skip_chars(const char *p, int len, int n_chars) {
    int off = 0;
    for (int i = 0; i < n_chars && off < len; i++) {
        int clen = utf8_char_len((unsigned char)p[off]);
        if (off + clen > len) {
            off = len;
            break;
        }
        off += clen;
    }
    return off;
}

static inline int utf8_visible_cols(const char *s, int len) {
    if (!s || len <= 0) return 0;
    int cols = 0;
    for (int i = 0; i < len; ) {
        unsigned char c = (unsigned char)s[i];
        if (c == '\033') {
            i++;
            if (i < len && s[i] == '[') {
                i++;
                while (i < len && ((unsigned char)s[i] < 0x40 || (unsigned char)s[i] > 0x7e)) i++;
                if (i < len) i++;
            } else if (i < len && s[i] == ']') {
                i++;
                while (i < len && s[i] != '\007') {
                    if (s[i] == '\033' && i + 1 < len && s[i + 1] == '\\') { i += 2; break; }
                    i++;
                }
                if (i < len && s[i] == '\007') i++;
            } else if (i < len) {
                i++;
            }
            continue;
        }
        int clen = utf8_char_len(c);
        if (c >= 0x20) cols++;
        i += clen;
    }
    return cols;
}

static inline int line_tracker_add_text(term_line_tracker *lt, const char *text, int first_prefix_cols, int cols) {
    if (!text) {
        line_tracker_push(lt, first_prefix_cols);
        return (first_prefix_cols <= 0 || cols <= 0) ? 1 : ((first_prefix_cols + cols - 1) / cols);
    }
    int total_rows = 0;
    const char *p = text;
    int first = 1;
    for (;;) {
        const char *nl = strchr(p, '\n');
        int len = nl ? (int)(nl - p) : (int)strlen(p);
        int w = (first ? first_prefix_cols : 0) + utf8_visible_cols(p, len);
        line_tracker_push(lt, w);
        total_rows += (w <= 0 || cols <= 0) ? 1 : ((w + cols - 1) / cols);
        first = 0;
        if (!nl) break;
        p = nl + 1;
    }
    return total_rows;
}

static inline int streamer_wrap_rows(const char *text, int text_len, int max_w, think_text_row *rows, int max_rows, int *total_rows_out) {
    if (total_rows_out) *total_rows_out = 0;
    if (text_len <= 0 || max_w <= 0) return 0;
    int n = 0;
    int total = 0;
    const char *p = text;
    const char *end = text + text_len;

    while (p < end) {
        if (*p == '\n') {
            total++;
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
            total++;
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
            total++;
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
    if (total_rows_out) *total_rows_out = total;
    return n;
}

static inline void streamer_render_markdown_slice(FILE *out, const char *p, int len, const markdown_palette *pal, int at_line_start) {
    if (len <= 0) return;
    const char *orig_p = p;
    const char *end = p + len;
    int in_code = 0;
    int in_bold = 0;
    int in_italic = 0;
    int in_heading = 0;

    /* Check for heading at line start (allow up to 3 leading spaces) */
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
            /* Bullet at start of line */
            while (p < sp) fputc(*p++, out);
            fputs("• ", out);
            p = sp + 2;
        }
    }

    while (p < end) {
        /* Inline code: ` */
        if (*p == '`' && !in_heading) {
            p++;
            in_code = !in_code;
            if (in_code) {
                fputs(pal->code_style, out);
            } else {
                fputs(pal->code_reset, out);
            }
            continue;
        }

        if (in_code) {
            fputc(*p++, out);
            continue;
        }

        /* Bold: ** */
        if (end - p >= 2 && p[0] == '*' && p[1] == '*') {
            p += 2;
            in_bold = !in_bold;
            if (in_bold) {
                fputs(pal->bold_style, out);
            } else {
                fputs(pal->bold_reset, out);
            }
            continue;
        }

        /* Italic: * or _ (avoid matching inside snake_case) */
        if (*p == '*' || (*p == '_' && !(p > orig_p && isalnum((unsigned char)*(p - 1)) && p + 1 < end && isalnum((unsigned char)*(p + 1))))) {
            p++;
            in_italic = !in_italic;
            if (in_italic) {
                fputs(pal->italic_style, out);
            } else {
                fputs(pal->italic_reset, out);
            }
            continue;
        }

        fputc(*p++, out);
    }

    if (in_code) fputs(pal->code_reset, out);
    if (in_bold) fputs(pal->bold_reset, out);
    if (in_italic) fputs(pal->italic_reset, out);
    if (in_heading) {
        fputc(' ', out);
        fputs(pal->heading_reset, out);
    }
}

static inline void streamer_append_think(chat_streamer *st, const char *p, int len) {
    if (!st || len <= 0) return;
    if (st->think_len + len + 1 > st->think_cap) {
        int new_cap = st->think_cap ? st->think_cap * 2 : 8192;
        while (new_cap < st->think_len + len + 1) {
            new_cap *= 2;
        }
        char *nb = (char *)realloc(st->think_buf, (size_t)new_cap);
        if (!nb) {
            /* Fallback if realloc fails: slide window preserving recent lines */
            int keep = (st->think_cap > 4096) ? 4096 : st->think_cap;
            if (st->think_buf && keep > 0 && st->think_len > keep) {
                int drop = st->think_len - keep;
                memmove(st->think_buf, st->think_buf + drop, (size_t)keep);
                st->think_len = keep;
                st->think_buf[st->think_len] = 0;
            }
            if (st->think_buf && st->think_len + len + 1 <= st->think_cap) {
                memcpy(st->think_buf + st->think_len, p, (size_t)len);
                st->think_len += len;
                st->think_buf[st->think_len] = 0;
            }
            return;
        }
        st->think_buf = nb;
        st->think_cap = new_cap;
    }
    memcpy(st->think_buf + st->think_len, p, (size_t)len);
    st->think_len += len;
    st->think_buf[st->think_len] = 0;
}

static inline int streamer_render_full_think(FILE *out, const char *text, int text_len, int max_w, const markdown_palette *pal, const char *hg);

static inline void streamer_render_think(chat_streamer *st) {
    if (!st->tty || st->raw) return;
    int max_w = st->cols - 4;
    if (max_w < 10) max_w = 10;

    double tn = streamer_now();
    double frac = tn * 2.0 - (long long)(tn * 2.0);
    const char *hg = (frac < 0.5) ? "⧗" : "⧖";
    markdown_palette pal = streamer_get_palette(st->is_light, 1);

    if (st->disp_mode == DISPLAY_MODE_FULL) {
        streamer_sync_begin(st);
        streamer_clear_lines(st->out, st->think_rendered_lines, 0, 1);
        int n = streamer_render_full_think(st->out, st->think_buf, st->think_len, max_w, &pal, hg);

        /* Render live footer on the line below the thinking lines without trailing \n */
        double tps = (tn > st->t_start && st->gen > 0) ? st->gen / (tn - st->t_start) : 0.0;
        int pos = (st->get_pos_fn && st->session_ptr) ? st->get_pos_fn(st->session_ptr) : 0;
        char fbuf[256];
        streamer_format_footer(fbuf, sizeof fbuf, st->pp_toks, st->pp_speed, st->gen, tps,
                               st->spec_accept, st->spec_draft,
                               st->mtp_accept, st->mtp_draft, pos, st->ctx);
        fprintf(st->out, "\033[2m%s\033[0m", fbuf);
        fprintf(stderr, "\033]0;lfmolith chat [%.1f tok/s | ctx %d/%d]\007", tps, pos, st->ctx);
        streamer_sync_end(st);
        st->t_last_stat = tn;

        st->think_rendered_lines = n;
        return;
    }

    int max_rows = (st->disp_mode == DISPLAY_MODE_COMPACT) ? 1 : 4;
    think_text_row rows[4];
    int total_rows = 0;
    int n = streamer_wrap_rows(st->think_buf, st->think_len, max_w, rows, max_rows, &total_rows);

    streamer_sync_begin(st);
    streamer_clear_lines(st->out, st->think_rendered_lines, 0, 1);

    for (int i = 0; i < n; i++) {
        if (i == 0) {
            if (total_rows >= 5) {
                int skip = utf8_skip_chars(rows[0].p, rows[0].len, 3);
                fprintf(st->out, "\033[30m%s\033[0m\033[2m ...", hg);
                streamer_render_markdown_slice(st->out, rows[0].p + skip, rows[0].len - skip, &pal, 0);
                fputs("\033[0m\n", st->out);
            } else {
                fprintf(st->out, "\033[30m%s\033[0m\033[2m ", hg);
                streamer_render_markdown_slice(st->out, rows[i].p, rows[i].len, &pal, 1);
                fputs("\033[0m\n", st->out);
            }
        } else {
            fputs("\033[2m  ", st->out);
            streamer_render_markdown_slice(st->out, rows[i].p, rows[i].len, &pal, 1);
            fputs("\033[0m\n", st->out);
        }
    }

    /* Render live footer on the line below the thinking lines without trailing \n */
    double tps = (tn > st->t_start && st->gen > 0) ? st->gen / (tn - st->t_start) : 0.0;
    int pos = (st->get_pos_fn && st->session_ptr) ? st->get_pos_fn(st->session_ptr) : 0;
    char fbuf[256];
    streamer_format_footer(fbuf, sizeof fbuf, st->pp_toks, st->pp_speed, st->gen, tps,
                           st->spec_accept, st->spec_draft,
                           st->mtp_accept, st->mtp_draft, pos, st->ctx);
    fprintf(st->out, "\033[2m%s\033[0m", fbuf);
    fprintf(stderr, "\033]0;lfmolith chat [%.1f tok/s | ctx %d/%d]\007", tps, pos, st->ctx);
    streamer_sync_end(st);
    st->t_last_stat = tn;

    st->think_rendered_lines = n;
}

static inline int streamer_render_full_think_ex(FILE *out, const char *text, int text_len, int max_w, const markdown_palette *pal, const char *hg, term_line_tracker *lt) {
    if (text_len <= 0 || max_w <= 0) return 0;
    const char *icon = (hg && *hg) ? hg : "⧖";
    const char *p = text;
    const char *end = text + text_len;
    int line_idx = 0;

    while (p < end) {
        if (*p == '\n') {
            if (line_idx == 0) fprintf(out, "\033[30m%s\033[0m\033[2m \033[0m\n", icon);
            else fputs("\033[2m  \033[0m\n", out);
            if (lt) line_tracker_push(lt, 2);
            line_idx++;
            p++;
            continue;
        }

        const char *nl = memchr(p, '\n', (size_t)(end - p));
        int line_len = nl ? (int)(nl - p) : (int)(end - p);

        if (line_len <= max_w) {
            if (line_idx == 0) fprintf(out, "\033[30m%s\033[0m\033[2m ", icon);
            else fputs("\033[2m  ", out);
            streamer_render_markdown_slice(out, p, line_len, pal, 1);
            fputs("\033[0m\n", out);
            if (lt) line_tracker_push(lt, 2 + utf8_visible_cols(p, line_len));
            line_idx++;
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
            if (line_idx == 0) fprintf(out, "\033[30m%s\033[0m\033[2m ", icon);
            else fputs("\033[2m  ", out);
            streamer_render_markdown_slice(out, p, break_at, pal, 1);
            fputs("\033[0m\n", out);
            if (lt) line_tracker_push(lt, 2 + utf8_visible_cols(p, break_at));
            line_idx++;
            p += break_at;
            while (p < end && (*p == ' ' || *p == '\t')) p++;
        }
    }
    return line_idx;
}

static inline int streamer_render_full_think(FILE *out, const char *text, int text_len, int max_w, const markdown_palette *pal, const char *hg) {
    return streamer_render_full_think_ex(out, text, text_len, max_w, pal, hg, NULL);
}

static inline int streamer_render_think_block_ex(FILE *out, int cols, int is_light, display_mode mode, const char *think_text, int think_len, double duration, term_line_tracker *lt) {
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
    if (mode == DISPLAY_MODE_FULL) {
        return streamer_render_full_think_ex(out, think_text, think_len, max_w, &pal, NULL, lt);
    }
    /* DISPLAY_MODE_STANDARD */
    think_text_row rows[4];
    int total_rows = 0;
    int n = streamer_wrap_rows(think_text, think_len, max_w, rows, 4, &total_rows);
    for (int i = 0; i < n; i++) {
        if (i == 0) {
            if (total_rows >= 5) {
                int skip = utf8_skip_chars(rows[0].p, rows[0].len, 3);
                fprintf(out, "\033[30m⧖\033[0m\033[2m ...");
                streamer_render_markdown_slice(out, rows[0].p + skip, rows[0].len - skip, &pal, 0);
                fputs("\033[0m\n", out);
                if (lt) line_tracker_push(lt, 5 + utf8_visible_cols(rows[0].p + skip, rows[0].len - skip));
            } else {
                fputs("\033[30m⧖\033[0m\033[2m ", out);
                streamer_render_markdown_slice(out, rows[i].p, rows[i].len, &pal, 1);
                fputs("\033[0m\n", out);
                if (lt) line_tracker_push(lt, 2 + utf8_visible_cols(rows[i].p, rows[i].len));
            }
        } else {
            fputs("\033[2m  ", out);
            streamer_render_markdown_slice(out, rows[i].p, rows[i].len, &pal, 1);
            fputs("\033[0m\n", out);
            if (lt) line_tracker_push(lt, 2 + utf8_visible_cols(rows[i].p, rows[i].len));
        }
    }
    return n;
}

static inline int streamer_render_think_block(FILE *out, int cols, int is_light, display_mode mode, const char *think_text, int think_len, double duration) {
    return streamer_render_think_block_ex(out, cols, is_light, mode, think_text, think_len, duration, NULL);
}

static inline void streamer_finish_think(chat_streamer *st) {
    if (st->in_think) {
        if (st->n_pending > 0) {
            const char *tclose = streamer_think_close(st);
            int close_len = (int)strlen(tclose);
            if (st->n_pending >= close_len || strncmp(st->pending, tclose, (size_t)st->n_pending) != 0) {
                streamer_append_think(st, st->pending, st->n_pending);
            }
            st->n_pending = 0;
        }
        double dur = streamer_now() - st->t_think_start;
        st->think_duration = dur;
        if (st->on_think_finish_cb) {
            st->on_think_finish_cb(st->think_finish_user, st->think_buf, st->think_len, dur);
        }
        if (!st->raw && st->tty) {
            streamer_sync_begin(st);
            streamer_clear_lines(st->out, st->think_rendered_lines, 0, 1);
            int n = streamer_render_think_block_ex(st->out, st->cols, st->is_light, st->disp_mode,
                                                  st->think_buf, st->think_len, dur, st->lt);
            st->total_lines += n;
            st->conv_lines += n;
            st->think_rendered_lines = 0;
            st->think_len = 0;
            st->in_think = 0;
            st->col = 0;
            st->at_line_start = 1;
            st->just_finished_think = 1;
            st->n_post_think_ws = 0;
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
}

typedef struct {
    chat_streamer *st;
    tool_call tc;
    char resp_preview[2048];
    const char *full_resp;
    char progress_line[128];
    int rendered_lines;
    int in_flight;
} tool_renderer;

static inline int tool_phys_rows(int vis_cols, int cols) {
    if (cols <= 0) cols = 80;
    return (vis_cols <= 0) ? 1 : ((vis_cols + cols - 1) / cols);
}

/* Copy UTF-8 text into dst as a single-line safe value (collapsing \r/\n/\t/ctrl to space)
 * truncated at max_chars UTF-8 codepoints (or truncated cleanly before buffer end). */
static inline void tool_sanitize_inline(const char *src, char *dst, size_t cap, int max_chars) {
    if (!dst || cap == 0) return;
    dst[0] = 0;
    if (!src || !*src) return;
    size_t out = 0;
    int chars = 0;
    int prev_ws = 0;
    int clipped = 0;
    const char *p = src;
    while (*p) {
        unsigned char c = (unsigned char)*p;
        if (c < 0x20 || c == 0x7f) {
            if (out > 0 && !prev_ws) {
                if (max_chars > 0 && chars >= max_chars) { clipped = 1; break; }
                if (out + 4 >= cap) { clipped = 1; break; }
                dst[out++] = ' ';
                chars++;
                prev_ws = 1;
            }
            p++;
            continue;
        }
        int clen = utf8_char_len(c);
        for (int k = 1; k < clen; k++) {
            if ((p[k] & 0xc0) != 0x80) { clen = k; break; }
        }
        if (max_chars > 0 && chars >= max_chars) { clipped = 1; break; }
        if (out + (size_t)clen + 4 >= cap) { clipped = 1; break; }
        for (int k = 0; k < clen; k++) dst[out++] = p[k];
        chars++;
        prev_ws = (c == ' ');
        p += clen;
    }
    while (out > 0 && dst[out - 1] == ' ') out--;
    if (clipped && out + 3 < cap) {
        if (max_chars > 3 && chars >= max_chars && out >= 3) {
            /* Back up up to 3 chars so "..."" fits cleanly within max_chars */
            for (int b = 0; b < 3 && out > 0; b++) {
                while (out > 0 && ((unsigned char)dst[out - 1] & 0xc0) == 0x80) out--;
                if (out > 0) out--;
            }
        }
        dst[out++] = '.'; dst[out++] = '.'; dst[out++] = '.';
    }
    dst[out] = 0;
}

static inline void render_compact_tool_line(FILE *out, const tool_call *tc, const char *res) {
    char fn_buf[96];
    tool_sanitize_inline((tc->func_name && tc->func_name[0]) ? tc->func_name : "tool", fn_buf, sizeof fn_buf, 64);
    const char *fn = fn_buf[0] ? fn_buf : "tool";
    fputs("\033[32m●\033[0m \033[1m", out);
    fputs(fn, out);
    fputs("\033[0m", out);

    if (!strcmp(fn, "read_file")) {
        char path_buf[512], s_buf[32], e_buf[32];
        tool_sanitize_inline(tool_get_param(tc, "path", ""), path_buf, sizeof path_buf, 0);
        const char *raw_start = tool_get_param(tc, "start_line", NULL);
        const char *raw_end = tool_get_param(tc, "end_line", NULL);
        tool_sanitize_inline(raw_start ? raw_start : "", s_buf, sizeof s_buf, 0);
        tool_sanitize_inline(raw_end ? raw_end : "", e_buf, sizeof e_buf, 0);
        if (path_buf[0]) {
            fprintf(out, " \033[36m%s\033[0m", path_buf);
        }
        int has_s = (s_buf[0] != 0);
        int has_e = (e_buf[0] != 0);
        if (has_s || has_e) {
            const char *s_disp = has_s ? s_buf : "1";
            if (has_e && !strcmp(e_buf, "-1") && !strcmp(s_disp, "1")) {
                /* Whole file: no range suffix needed */
            } else if (has_e && !strcmp(e_buf, "-1")) {
                fprintf(out, s_disp[0] == '-' ? "\033[34m:%s..EOF\033[0m" : "\033[34m:%s-EOF\033[0m", s_disp);
            } else if (has_e) {
                fprintf(out, (s_disp[0] == '-' || e_buf[0] == '-') ? "\033[34m:%s..%s\033[0m" : "\033[34m:%s-%s\033[0m", s_disp, e_buf);
            } else {
                fprintf(out, "\033[34m:%s+\033[0m", s_disp);
            }
        }
        int lcnt = 0;
        if (res) {
            for (const char *cp = res; *cp; cp++) if (*cp == '\n') lcnt++;
        }
        fprintf(out, " \033[2m(%d lines)\033[0m\n", lcnt);
    } else if (!strcmp(fn, "glob_files")) {
        char pat_buf[256], path_buf[512];
        tool_sanitize_inline(tool_get_param(tc, "pattern", "*"), pat_buf, sizeof pat_buf, 0);
        tool_sanitize_inline(tool_get_param(tc, "path", "."), path_buf, sizeof path_buf, 0);
        fprintf(out, " \033[32m\"%s\"\033[0m", pat_buf);
        if (path_buf[0] && strcmp(path_buf, ".")) {
            fprintf(out, " in \033[36m%s\033[0m", path_buf);
        }
        int cnt = 0;
        if (res) {
            const char *cp = res;
            while (*cp) {
                const char *nl = strchr(cp, '\n');
                if (nl != cp) cnt++;
                if (!nl) break;
                cp = nl + 1;
            }
        }
        fprintf(out, " \033[2m(%d files)\033[0m\n", cnt);
    } else if (!strcmp(fn, "grep_files")) {
        char pat_buf[256], path_buf[512];
        tool_sanitize_inline(tool_get_param(tc, "pattern", ""), pat_buf, sizeof pat_buf, 0);
        tool_sanitize_inline(tool_get_param(tc, "path", "."), path_buf, sizeof path_buf, 0);
        fprintf(out, " \033[32m\"%s\"\033[0m", pat_buf);
        if (path_buf[0] && strcmp(path_buf, ".")) {
            fprintf(out, " in \033[36m%s\033[0m", path_buf);
        }
        int cnt = 0;
        if (res) {
            const char *cp = res;
            while (*cp) {
                const char *nl = strchr(cp, '\n');
                if (nl != cp) cnt++;
                if (!nl) break;
                cp = nl + 1;
            }
        }
        fprintf(out, " \033[2m(%d matches)\033[0m\n", cnt);
    } else {
        for (int i = 0; i < tc->n_params && i < 2; i++) {
            char nb[64], vb[256];
            tool_sanitize_inline(tc->params[i].name, nb, sizeof nb, 48);
            tool_sanitize_inline(tc->params[i].value, vb, sizeof vb, 160);
            fprintf(out, " %s=%s", nb, vb);
        }
        size_t sz = res ? strlen(res) : 0;
        fprintf(out, " \033[2m(%zu bytes)\033[0m\n", sz);
    }
}

static inline void tool_renderer_init(tool_renderer *tr, chat_streamer *st) {
    memset(tr, 0, sizeof *tr);
    tr->st = st;
    tr->in_flight = 1;
}

static inline int tool_param_is_short(const char *fn, const char *param_name) {
    if (!param_name) return 1;
    if (fn && !strcmp(fn, "edit_file") && !strcmp(param_name, "content")) {
        return 0;
    }
    return 1;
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
    if (has_digit && (*p == 0 || !strcmp(p, "..."))) return "\033[34m";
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

    streamer_sync_begin(tr->st);
    streamer_clear_lines(out, tr->rendered_lines, tr->rendered_lines == 0 ? 1 : 0, 1);

    display_mode mode = tr->st ? tr->st->disp_mode : DISPLAY_MODE_STANDARD;

    if (mode == DISPLAY_MODE_COMPACT) {
        int lines = 0;
        char fn_buf[96];
        tool_sanitize_inline((tr->tc.func_name && tr->tc.func_name[0]) ? tr->tc.func_name : "...", fn_buf, sizeof fn_buf, 64);
        const char *fn = fn_buf[0] ? fn_buf : "...";
        if (tr->in_flight && !tr->full_resp) {
            int l1_cols = 2 + utf8_visible_cols(fn, (int)strlen(fn)) + 4;
            fprintf(out, "\033[33m○\033[0m \033[1m%s\033[0m", fn);
            const char *path = tool_get_param(&tr->tc, "path", NULL);
            const char *pat = tool_get_param(&tr->tc, "pattern", NULL);
            char val_buf[256];
            if (path && *path) {
                tool_sanitize_inline(path, val_buf, sizeof val_buf, max_w > 10 ? max_w - 8 : 10);
                fprintf(out, " \033[36m%s\033[0m", val_buf);
                l1_cols += 1 + utf8_visible_cols(val_buf, (int)strlen(val_buf));
            } else if (pat && *pat) {
                tool_sanitize_inline(pat, val_buf, sizeof val_buf, max_w > 12 ? max_w - 10 : 10);
                fprintf(out, " \033[32m\"%s\"\033[0m", val_buf);
                l1_cols += 3 + utf8_visible_cols(val_buf, (int)strlen(val_buf));
            }
            fputs(" ...\n", out);
            lines = tool_phys_rows(l1_cols, cols);
        } else {
            render_compact_tool_line(out, &tr->tc, tr->full_resp);
            lines = 1;
        }
        if (tr->progress_line[0]) {
            fprintf(out, "  %s\n", tr->progress_line);
            lines += tool_phys_rows(2 + utf8_visible_cols(tr->progress_line, (int)strlen(tr->progress_line)), cols);
        }
        streamer_sync_end(tr->st);
        tr->rendered_lines = lines;
        return lines;
    }

    int lines = 0;

    /* Line 1: circle + tool name + short parameters inline */
    char fn_buf[96];
    tool_sanitize_inline((tr->tc.func_name && tr->tc.func_name[0]) ? tr->tc.func_name : "...", fn_buf, sizeof fn_buf, 64);
    const char *fn = fn_buf[0] ? fn_buf : "...";
    int l1_cols = 2 + utf8_visible_cols(fn, (int)strlen(fn));
    if (tr->in_flight) {
        fprintf(out, "\033[33m○\033[0m \033[1m%s\033[0m", fn);
    } else {
        fprintf(out, "\033[32m●\033[0m \033[1m%s\033[0m", fn);
    }
    for (int i = 0; i < tr->tc.n_params; i++) {
        if (!tool_param_is_short(fn, tr->tc.params[i].name)) continue;
        char pname_buf[96], val_buf[256];
        tool_sanitize_inline(tr->tc.params[i].name, pname_buf, sizeof pname_buf, 64);
        int avail = max_w - (int)strlen(pname_buf) - 1;
        if (avail < 5) avail = 5;
        tool_sanitize_inline(tr->tc.params[i].value, val_buf, sizeof val_buf, avail);
        fprintf(out, " \033[36m%s\033[0m %s%s\033[0m",
                pname_buf,
                tool_param_val_color(val_buf),
                val_buf);
        l1_cols += 1 + utf8_visible_cols(pname_buf, (int)strlen(pname_buf))
                 + 1 + utf8_visible_cols(val_buf, (int)strlen(val_buf));
    }
    fputc('\n', out);
    lines += tool_phys_rows(l1_cols, cols);

    /* Non-short parameters (if any) */
    for (int i = 0; i < tr->tc.n_params; i++) {
        if (tool_param_is_short(fn, tr->tc.params[i].name)) continue;
        char pname_buf[96], val_buf[256];
        tool_sanitize_inline(tr->tc.params[i].name, pname_buf, sizeof pname_buf, 64);
        int avail = max_w - (int)strlen(pname_buf) - 1;
        if (avail < 5) avail = 5;
        tool_sanitize_inline(tr->tc.params[i].value, val_buf, sizeof val_buf, avail);
        fprintf(out, "  \033[36m%s\033[0m %s%s\033[0m\n",
                pname_buf,
                tool_param_val_color(val_buf),
                val_buf);
        int pcols = 2 + utf8_visible_cols(pname_buf, (int)strlen(pname_buf))
                  + 1 + utf8_visible_cols(val_buf, (int)strlen(val_buf));
        lines += tool_phys_rows(pcols, cols);
    }

    /* Response lines */
    if (mode == DISPLAY_MODE_FULL && tr->full_resp && tr->full_resp[0]) {
        const char *p = tr->full_resp;
        while (*p) {
            const char *nl = strchr(p, '\n');
            int len = nl ? (int)(nl - p) : (int)strlen(p);
            fprintf(out, "  %.*s\n", len, p);
            lines += tool_phys_rows(2 + utf8_visible_cols(p, len), cols);
            if (!nl) break;
            p = nl + 1;
            if (*p == 0) break;
        }
    } else if (tr->resp_preview[0]) {
        const char *p = tr->resp_preview;
        while (*p) {
            const char *nl = strchr(p, '\n');
            int len = nl ? (int)(nl - p) : (int)strlen(p);
            fprintf(out, "%.*s\n", len, p);
            lines += tool_phys_rows(utf8_visible_cols(p, len), cols);
            if (!nl) break;
            p = nl + 1;
            if (*p == 0) break;
        }
    }

    /* Progress line (if any) */
    if (tr->progress_line[0]) {
        fprintf(out, "  %s\n", tr->progress_line);
        lines += tool_phys_rows(2 + utf8_visible_cols(tr->progress_line, (int)strlen(tr->progress_line)), cols);
    }

    streamer_sync_end(tr->st);
    tr->rendered_lines = lines;
    return lines;
}

static inline void tool_renderer_update_stream(tool_renderer *tr, const char *tc_buf) {
    tools_parse_streaming(tc_buf, &tr->tc);
    tool_renderer_render(tr);
}

static inline void tool_renderer_set_response(tool_renderer *tr, const char *res) {
    tr->full_resp = res;
    int max_w = tr->st ? (tr->st->cols - 4) : 76;
    if (max_w < 10) max_w = 10;
    format_response_preview(res, max_w, tr->resp_preview, sizeof(tr->resp_preview));
    tool_renderer_render(tr);
}

static inline int streamer_render_tool_call_ex(FILE *out, int cols, display_mode mode, const tool_call *tc, const char *res, term_line_tracker *lt) {
    if (mode == DISPLAY_MODE_COMPACT) {
        render_compact_tool_line(out, tc, res);
        if (lt) line_tracker_push(lt, cols > 4 ? cols / 2 : 40);
        return 1;
    }
    int max_w = cols - 4;
    if (max_w < 10) max_w = 10;
    int lines = 0;
    char fn_buf[96];
    tool_sanitize_inline((tc->func_name && tc->func_name[0]) ? tc->func_name : "tool", fn_buf, sizeof fn_buf, 64);
    const char *fn = fn_buf[0] ? fn_buf : "tool";
    int l1_cols = 2 + utf8_visible_cols(fn, (int)strlen(fn));
    fprintf(out, "\033[32m●\033[0m \033[1m%s\033[0m", fn);
    for (int i = 0; i < tc->n_params; i++) {
        if (!tool_param_is_short(fn, tc->params[i].name)) continue;
        char pname_buf[96], val_buf[256];
        tool_sanitize_inline(tc->params[i].name, pname_buf, sizeof pname_buf, 64);
        int avail = max_w - (int)strlen(pname_buf) - 1;
        if (avail < 5) avail = 5;
        tool_sanitize_inline(tc->params[i].value, val_buf, sizeof val_buf, avail);
        fprintf(out, " \033[36m%s\033[0m %s%s\033[0m",
                pname_buf,
                tool_param_val_color(val_buf),
                val_buf);
        l1_cols += 1 + utf8_visible_cols(pname_buf, (int)strlen(pname_buf))
                 + 1 + utf8_visible_cols(val_buf, (int)strlen(val_buf));
    }
    fputc('\n', out);
    if (lt) line_tracker_push(lt, l1_cols);
    lines += tool_phys_rows(l1_cols, cols);

    for (int i = 0; i < tc->n_params; i++) {
        if (tool_param_is_short(fn, tc->params[i].name)) continue;
        char pname_buf[96], val_buf[256];
        tool_sanitize_inline(tc->params[i].name, pname_buf, sizeof pname_buf, 64);
        int avail = max_w - (int)strlen(pname_buf) - 1;
        if (avail < 5) avail = 5;
        tool_sanitize_inline(tc->params[i].value, val_buf, sizeof val_buf, avail);
        fprintf(out, "  \033[36m%s\033[0m %s%s\033[0m\n",
                pname_buf,
                tool_param_val_color(val_buf),
                val_buf);
        int pcols = 2 + utf8_visible_cols(pname_buf, (int)strlen(pname_buf))
                  + 1 + utf8_visible_cols(val_buf, (int)strlen(val_buf));
        if (lt) line_tracker_push(lt, pcols);
        lines += tool_phys_rows(pcols, cols);
    }
    if (mode == DISPLAY_MODE_FULL && res && res[0]) {
        const char *p = res;
        while (*p) {
            const char *nl = strchr(p, '\n');
            int len = nl ? (int)(nl - p) : (int)strlen(p);
            fprintf(out, "  %.*s\n", len, p);
            if (lt) line_tracker_push(lt, 2 + utf8_visible_cols(p, len));
            lines++;
            if (!nl) break;
            p = nl + 1;
            if (*p == 0) break;
        }
    } else {
        char preview[2048];
        format_response_preview(res, max_w, preview, sizeof(preview));
        const char *p = preview;
        while (*p) {
            const char *nl = strchr(p, '\n');
            int len = nl ? (int)(nl - p) : (int)strlen(p);
            fprintf(out, "%.*s\n", len, p);
            if (lt) line_tracker_push(lt, utf8_visible_cols(p, len));
            lines++;
            if (!nl) break;
            p = nl + 1;
            if (*p == 0) break;
        }
    }
    return lines;
}

static inline int streamer_render_tool_call(FILE *out, int cols, display_mode mode, const tool_call *tc, const char *res) {
    return streamer_render_tool_call_ex(out, cols, mode, tc, res, NULL);
}

static inline void tool_renderer_finish(tool_renderer *tr) {
    tr->in_flight = 0;
    tr->progress_line[0] = 0; /* Live pp progress is ephemeral: drop it once done */
    int lines = tool_renderer_render(tr);
    tr->rendered_lines = 0; /* Finalize: do not erase in future renders */
    if (tr->st) {
        tr->st->total_lines += lines;
        tr->st->conv_lines += lines;
        if (tr->st->lt) {
            for (int i = 0; i < lines; i++) {
                line_tracker_push(tr->st->lt, tr->st->cols > 4 ? tr->st->cols - 4 : 40);
            }
        }
    }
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
                fputs("\r\n\033[A\r\033[2m", st->out);
                fputs(topen, st->out);
                st->col = (int)strlen(topen);
                st->at_line_start = 0;
                streamer_draw_footer(st, 0);
            } else {
                st->think_len = 0;
                st->think_rendered_lines = 0;
                streamer_render_think(st);
            }
        } else {
            fputs("\r\n\033[A\r", st->out);
            streamer_draw_footer(st, 0);
        }
    }
}

static inline void streamer_flush_post_think_ws(chat_streamer *st) {
    if (!st->just_finished_think) return;
    st->just_finished_think = 0;
    if (st->n_post_think_ws <= 0) return;
    int n = st->n_post_think_ws;
    st->n_post_think_ws = 0;
    char tmp[64];
    memcpy(tmp, st->post_think_ws, (size_t)n);
    if (st->on_text_cb) st->on_text_cb(st->text_user, tmp, n);
    for (int i = 0; i < n; i++) {
        if (tmp[i] == '\n') streamer_newline(st);
        else if (tmp[i] != '\r') {
            fputc(tmp[i], st->out);
            st->col++;
            st->at_line_start = 0;
        }
    }
}

static inline void streamer_on_tool_call_start(chat_streamer *st) {
    st->just_finished_think = 0;
    st->n_post_think_ws = 0;
    if (!st->tty) {
        if (st->in_think) streamer_finish_think(st);
        return;
    }
    streamer_sync_begin(st);
    if (st->in_think) {
        streamer_finish_think(st);
    }
    if (st->n_pending > 0) {
        if (st->on_text_cb) st->on_text_cb(st->text_user, st->pending, st->n_pending);
        for (int i = 0; i < st->n_pending; i++) {
            char c = st->pending[i];
            if (c == '\n') streamer_newline(st);
            else {
                fputc(c, st->out);
                st->col++;
                st->at_line_start = 0;
            }
        }
        st->n_pending = 0;
    }
    if (st->col > 0 || !st->at_line_start) {
        streamer_newline(st);
    }
    fputs("\0337\033[0m\r\n\033[2K\0338\033[0m", st->out);
    streamer_sync_end(st);
}

static inline void streamer_on_tool_call_end(chat_streamer *st, int think, int pp_res_toks, double pp_speed) {
    st->pp_toks = pp_res_toks;
    st->pp_speed = pp_speed;
    if (st->tty) {
        if (think) {
            st->in_think = 1;
            st->t_think_start = streamer_now();
            if (st->raw) {
                const char *topen = streamer_think_open(st);
                fputs("\r\n\033[A\r\033[2m", st->out);
                fputs(topen, st->out);
                st->col = (int)strlen(topen);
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
            st->think_len = 0;
            st->think_rendered_lines = 0;
            st->col = 0;
            st->at_line_start = 1;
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
            if (st->on_text_cb) st->on_text_cb(st->text_user, st->pending, st->n_pending);
            for (int i = 0; i < st->n_pending; i++) {
                char c = st->pending[i];
                if (c == '\n') streamer_newline(st);
                else {
                    fputc(c, st->out);
                    st->col++;
                }
            }
            st->n_pending = 0;
        }
        if (st->col > 0) {
            if (st->lt) line_tracker_push(st->lt, st->col);
            st->total_lines++;
            st->conv_lines++;
            st->col = 0;
            fputs("\033[0m\r\n\033[2K\033[J\r", st->out);
        } else {
            fputs("\033[0m\r\033[2K\033[J", st->out);
        }
        fprintf(stderr, "\033]0;lfmolith chat\007");
        fflush(st->out);
    } else {
        if (st->col > 0 || st->at_line_start == 0) {
            if (st->lt) line_tracker_push(st->lt, st->col);
            st->total_lines++;
            st->conv_lines++;
        }
        fputc('\n', st->out);
    }
    if (st->think_buf) {
        free(st->think_buf);
        st->think_buf = NULL;
        st->think_len = 0;
        st->think_cap = 0;
    }
}

static inline void streamer_write(chat_streamer *st, const char *raw_buf, int raw_len) {
    if (raw_len <= 0) return;
    if (!st->tty) {
        for (int i = 0; i < raw_len; i++) {
            if (raw_buf[i] == '\n') {
                st->total_lines++;
                st->conv_lines++;
            }
        }
        fwrite(raw_buf, 1, (size_t)raw_len, st->out);
        return;
    }

    streamer_update_cols(st);

    while (raw_len > 0) {
        char combined[1024];
        int len = 0;
        if (st->n_pending > 0) {
            memcpy(combined, st->pending, (size_t)st->n_pending);
            len += st->n_pending;
            st->n_pending = 0;
        }
        int take = raw_len;
        if ((size_t)(len + take) >= sizeof(combined)) {
            take = (int)sizeof(combined) - len - 1;
        }
        memcpy(combined + len, raw_buf, (size_t)take);
        len += take;
        combined[len] = 0;
        raw_buf += take;
        raw_len -= take;

        const char *p = combined;
        const char *end = combined + len;

        const char *topen = streamer_think_open(st);
        const char *tclose = streamer_think_close(st);
        int open_len = (int)strlen(topen);
        int close_len = (int)strlen(tclose);

        while (p < end) {
            /* Check for think open and close tags */
            if (!st->in_think) {
                if ((end - p >= open_len) && !strncmp(p, topen, (size_t)open_len)) {
                    p += open_len;
                    st->in_think = 1;
                    st->t_think_start = streamer_now();
                    if (st->raw || !st->tty) {
                        fputs("\033[2m", st->out);
                        fputs(topen, st->out);
                        if (strchr(topen, '\n')) streamer_newline(st);
                        else {
                            st->col += open_len;
                            st->at_line_start = 0;
                        }
                    } else {
                        st->think_len = 0;
                        st->think_rendered_lines = 0;
                    }
                    continue;
                }
                if ((end - p < open_len) && !strncmp(p, topen, (size_t)(end - p))) {
                    int defer = (int)(end - p);
                    if (defer < (int)sizeof(st->pending)) {
                        memcpy(st->pending, p, (size_t)defer);
                        st->n_pending = defer;
                        p = end;
                        break;
                    }
                }
            }
            if ((end - p >= close_len) && !strncmp(p, tclose, (size_t)close_len)) {
                p += close_len;
                if (st->in_think) {
                    if (st->raw || !st->tty) {
                        fputs(tclose, st->out);
                        fputs("\033[0m", st->out);
                        streamer_newline(st);
                    } else {
                        streamer_finish_think(st);
                    }
                    st->in_think = 0;
                }
                continue;
            }
            if ((end - p < close_len) && !strncmp(p, tclose, (size_t)(end - p))) {
                int defer = (int)(end - p);
                if (defer < (int)sizeof(st->pending)) {
                    memcpy(st->pending, p, (size_t)defer);
                    st->n_pending = defer;
                    p = end;
                    break;
                }
            }

            /* If inside thinking and !raw */
            if (st->in_think && !st->raw && st->tty) {
                const char *ct = strstr(p, tclose);
                if (ct) {
                    int pre = (int)(ct - p);
                    if (pre > 0) {
                        streamer_append_think(st, p, pre);
                    }
                    streamer_finish_think(st);
                    p = ct + close_len;
                    continue;
                } else {
                    int rem = (int)(end - p);
                    int defer = 0;
                    for (int d = 1; d < close_len && d <= rem; d++) {
                        if (!strncmp(end - d, tclose, (size_t)d)) {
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
                        streamer_append_think(st, p, rem);
                        p += rem;
                        streamer_render_think(st);
                    }
                    break;
                }
            }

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

        /* Check for markdown heading at line start (allow up to 3 leading spaces) */
        if (st->at_line_start && !st->in_code_block) {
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
                    fputs(pal.heading_style, st->out);
                    fputc(' ', st->out);
                    st->col += 1;
                    st->at_line_start = 0;
                    continue;
                }
            }
        }

        /* Defer incomplete multibyte UTF-8 codepoints at very end of chunk */
        int utf8_trail = 0;
        for (int k = 1; k <= 3 && k <= (int)(end - p); k++) {
            unsigned char b = (unsigned char)*(end - k);
            if ((b & 0x80) == 0) break;
            if ((b & 0xc0) == 0xc0) {
                int expected = ((b & 0xe0) == 0xc0) ? 2 : (((b & 0xf0) == 0xe0) ? 3 : 4);
                if (k < expected) utf8_trail = k;
                break;
            }
        }
        if (utf8_trail > 0 && st->n_pending + utf8_trail < (int)sizeof(st->pending)) {
            memcpy(st->pending + st->n_pending, end - utf8_trail, (size_t)utf8_trail);
            st->n_pending += utf8_trail;
            end -= utf8_trail;
            if (p >= end) break;
        }

        const char *plain_start = p;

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
            if (st->on_text_cb && p > plain_start) st->on_text_cb(st->text_user, plain_start, (int)(p - plain_start));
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
                    fputs(pal.code_style, st->out);
                }
                if (st->is_first_code_line && st->code_lang[0]) {
                    int tag_len = (int)strlen(st->code_lang) + 2;
                    if (st->col + tag_len <= st->cols - 2) {
                        while (st->col < st->cols - tag_len - 2) {
                            fputc(' ', st->out);
                            st->col++;
                        }
                        fprintf(st->out, " %s ", st->code_lang);
                        st->col += tag_len;
                    }
                }
                fputs("\033[K", st->out);
                fputs(pal.code_reset, st->out);
                streamer_newline(st);
            }

            st->in_code_block = 0;
            st->code_line_start = 0;
            st->is_first_code_line = 0;
            st->code_lang[0] = 0;
            if (st->on_text_cb && p > plain_start) st->on_text_cb(st->text_user, plain_start, (int)(p - plain_start));
            continue;
        }

        /* Inline code toggle: ` */
        if (*p == '`' && !st->in_code_block) {
            p++;
            st->in_inline_code = !st->in_inline_code;
            if (st->in_inline_code) {
                fputs(pal.code_style, st->out);
            } else {
                fputs(pal.code_reset, st->out);
                streamer_reapply_styles(st);
            }
            if (st->on_text_cb && p > plain_start) st->on_text_cb(st->text_user, plain_start, (int)(p - plain_start));
            continue;
        }

        /* Inside code block */
        if (st->in_code_block) {
            if (st->code_line_start) {
                fputs(pal.code_style, st->out);
                st->col = 0;
                st->code_line_start = 0;
            }
            char c = *p++;
            if (c == '\n') {
                if (st->is_first_code_line && st->code_lang[0]) {
                    int tag_len = (int)strlen(st->code_lang) + 2;
                    if (st->col + tag_len <= st->cols - 2) {
                        while (st->col < st->cols - tag_len - 2) {
                            fputc(' ', st->out);
                            st->col++;
                        }
                        fprintf(st->out, " %s ", st->code_lang);
                        st->col += tag_len;
                    }
                    st->is_first_code_line = 0;
                }
                fputs("\033[K", st->out);
                fputs(pal.code_reset, st->out);
                streamer_newline(st);
                st->code_line_start = 1;
                st->at_line_start = 1;
            } else {
                if (st->col >= st->cols - 2) {
                    fputs("\033[K", st->out);
                    fputs(pal.code_reset, st->out);
                    streamer_newline(st);
                    fputs(pal.code_style, st->out);
                    st->col = 0;
                    st->is_first_code_line = 0;
                }
                fputc(c, st->out);
                if ((c & 0xc0) != 0x80) st->col++;
                st->at_line_start = 0;
            }
            if (st->on_text_cb && p > plain_start) st->on_text_cb(st->text_user, plain_start, (int)(p - plain_start));
            continue;
        }

        /* Inside inline code */
        if (st->in_inline_code) {
            char c = *p++;
            if (c == '\n') {
                fputs(pal.code_reset, st->out);
                streamer_newline(st);
            } else {
                if (st->col >= st->cols - 2) {
                    fputs(pal.code_reset, st->out);
                    streamer_newline(st);
                    fputs(pal.code_style, st->out);
                }
                fputc(c, st->out);
                if ((c & 0xc0) != 0x80) st->col++;
                st->at_line_start = 0;
            }
            if (st->on_text_cb && p > plain_start) st->on_text_cb(st->text_user, plain_start, (int)(p - plain_start));
            continue;
        }

        /* Bold: ** */
        if (!strncmp(p, "**", 2)) {
            p += 2;
            st->is_bold = !st->is_bold;
            if (st->is_bold) fputs(pal.bold_style, st->out);
            else {
                fputs(pal.bold_reset, st->out);
                streamer_reapply_styles(st);
            }
            if (st->on_text_cb && p > plain_start) st->on_text_cb(st->text_user, plain_start, (int)(p - plain_start));
            continue;
        }

        /* Bullet at line start: * item */
        if (st->at_line_start && (end - p >= 2) && p[0] == '*' && p[1] == ' ') {
            p += 2;
            fputs("  • ", st->out);
            st->col += 4;
            st->at_line_start = 0;
            if (st->on_text_cb && p > plain_start) st->on_text_cb(st->text_user, plain_start, (int)(p - plain_start));
            continue;
        }

        /* Italic: * or _ (avoid matching inside snake_case identifiers) */
        if (*p == '*' || (*p == '_' && !(p > combined && isalnum((unsigned char)*(p - 1)) && p + 1 < end && isalnum((unsigned char)*(p + 1))))) {
            p++;
            st->is_italic = !st->is_italic;
            if (st->is_italic) fputs(pal.italic_style, st->out);
            else fputs(pal.italic_reset, st->out);
            if (st->on_text_cb && p > plain_start) st->on_text_cb(st->text_user, plain_start, (int)(p - plain_start));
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
                st->at_line_start = 0;
                p++;
                if (st->on_text_cb && p > plain_start) st->on_text_cb(st->text_user, plain_start, (int)(p - plain_start));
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
            if (st->on_text_cb && p > plain_start) st->on_text_cb(st->text_user, plain_start, (int)(p - plain_start));
            continue;
        }

        /* Character output */
        char c = *p++;
        if (st->col >= st->cols - 2) {
            streamer_newline(st);
            st->at_line_start = 0;
        }
        fputc(c, st->out);
        if ((c & 0xc0) != 0x80) st->col++;
        st->at_line_start = 0;
        if (st->on_text_cb && p > plain_start) st->on_text_cb(st->text_user, plain_start, (int)(p - plain_start));
    }
    }
}

#endif
