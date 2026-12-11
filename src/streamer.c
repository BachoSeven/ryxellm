#include "streamer.h"

void line_tracker_reset(term_line_tracker *lt) {
    if (!lt) return;
    lt->count = 0;
}

void line_tracker_free(term_line_tracker *lt) {
    if (!lt) return;
    free(lt->widths);
    lt->widths = NULL;
    lt->count = 0;
    lt->cap = 0;
}

void line_tracker_push(term_line_tracker *lt, int width) {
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

int line_tracker_phys_rows(const term_line_tracker *lt, int cols) {
    if (!lt || lt->count <= 0) return 0;
    if (cols <= 0) cols = 80;
    int rows = 0;
    for (int i = 0; i < lt->count; i++) {
        int w = lt->widths[i];
        rows += (w <= 0) ? 1 : ((w + cols - 1) / cols);
    }
    return rows;
}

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

const char *streamer_spec_bg_ex(spec_src_t src, int is_light, int is_dim, int is_code) {
    if (is_code) {
        if (src == SPEC_SRC_NGRAM) {
            if (is_light) return is_dim ? "\033[48;2;242;230;216m" : "\033[48;2;246;223;198m";
            return is_dim ? "\033[48;2;53;43;33m" : "\033[48;2;70;54;38m";
        }
        if (src == SPEC_SRC_MTP) {
            if (is_light) return is_dim ? "\033[48;2;234;240;234m" : "\033[48;2;228;241;229m";
            return is_dim ? "\033[48;2;30;44;38m" : "\033[48;2;36;55;45m";
        }
        if (src == SPEC_SRC_NGRAM_MATCH) {
            if (is_light) return is_dim ? "\033[48;2;243;241;234m" : "\033[48;2;246;241;230m";
            return is_dim ? "\033[48;2;40;37;33m" : "\033[48;2;51;47;39m";
        }
        return "";
    }
    if (src == SPEC_SRC_NGRAM) {
        if (is_light) return is_dim ? "\033[48;2;252;222;185m" : "\033[48;2;255;205;145m";
        return is_dim ? "\033[48;2;72;44;16m" : "\033[48;2;96;58;18m";
    }
    if (src == SPEC_SRC_MTP) {
        if (is_light) return is_dim ? "\033[48;2;237;248;238m" : "\033[48;2;222;246;224m";
        return is_dim ? "\033[48;2;22;44;26m" : "\033[48;2;26;58;32m";
    }
    if (src == SPEC_SRC_NGRAM_MATCH) {
        if (is_light) return is_dim ? "\033[48;2;255;245;210m" : "\033[48;2;255;240;185m";
        return is_dim ? "\033[48;2;48;40;18m" : "\033[48;2;64;52;20m";
    }
    return "";
}

const char *streamer_spec_bg(spec_src_t src, int is_light, int is_dim) {
    return streamer_spec_bg_ex(src, is_light, is_dim, 0);
}

static md_line_state md_snapshot_state(const chat_streamer *st) {
    md_line_state s;
    s.in_bold = st->is_bold;
    s.in_italic = st->is_italic;
    s.in_inline_code = st->in_inline_code;
    s.in_code_block = st->in_code_block;
    s.code_line_start = st->code_line_start;
    s.in_heading = st->is_heading;
    s.at_line_start = st->at_line_start;
    s.col = st->col;
    return s;
}

static void md_tail_reset(chat_streamer *st) {
    if (!st) return;
    st->md_tail[0].len = 0;
    st->md_tail[0].vis_rows = 0;
    st->md_tail[1].len = 0;
    st->md_tail[1].vis_rows = 0;
    st->md_tail[1].state = md_snapshot_state(st);
    st->md_cur_rows = 0;
}

static void md_tail_free(chat_streamer *st) {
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

static inline void md_tail_record_step(chat_streamer *st, const char *start, const uint8_t *src, int len) {
    if (!st->display_spec || !st->tty || st->raw || st->in_think || st->md_replay || len <= 0) return;
    md_tail_append(st, start, src, len);
    if (start[len - 1] == '\n') md_tail_rotate(st);
}

void streamer_mark_recent_src(chat_streamer *st, int n_bytes, spec_src_t src) {
    if (!st || n_bytes <= 0) return;
    if (st->in_think) {
        if (!st->think_src || st->think_len <= 0) return;
        int start = st->think_len - n_bytes;
        if (start < 0) start = 0;
        for (int i = start; i < st->think_len; i++) {
            if (st->think_src[i] == SPEC_SRC_NONE) {
                st->think_src[i] = (uint8_t)src;
            }
        }
        return;
    }
    if (!st->display_spec || !st->tty || st->raw || st->md_replay) return;

    int rem = n_bytes;
    int changed_cur = 0;
    int changed_prev = 0;
    int len1 = st->md_tail[1].len;
    if (len1 > 0 && st->md_tail[1].src) {
        int take1 = (rem < len1) ? rem : len1;
        int start1 = len1 - take1;
        for (int i = start1; i < len1; i++) {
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
        int start0 = len0 - take0;
        for (int i = start0; i < len0; i++) {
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
        if (start_idx == 0) {
            start_idx = 1;
            lines_up = st->md_cur_rows;
        }
        if (lines_up >= term_rows - 2 || (start_idx == 1 && !changed_cur)) return;
    }

    streamer_sync_begin(st);
    if (lines_up > 0) {
        fprintf(st->out, "\033[0m\033[%dA\r\033[J", lines_up);
    } else {
        fputs("\033[0m\r\033[J", st->out);
    }

    chat_streamer rep;
    memset(&rep, 0, sizeof rep);
    rep.out = st->out;
    rep.tty = 1;
    rep.raw = 0;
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
            while (pos + run < tl->len && tl->src[pos + run] == s) {
                run++;
            }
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
    if (cs != SPEC_SRC_NONE) {
        fputs(streamer_spec_bg_ex(cs, is_light, is_dim, 1), out);
    } else {
        fputs(code_style, out);
    }
    *active_bg = cs;
}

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

int streamer_get_terminal_cols(void) {
    struct winsize ws;
    if (ioctl(STDOUT_FILENO, TIOCGWINSZ, &ws) == 0 && ws.ws_col > 10) {
        return (int)ws.ws_col;
    }
    return 80;
}

int streamer_get_terminal_rows(void) {
    struct winsize ws;
    if (ioctl(STDOUT_FILENO, TIOCGWINSZ, &ws) == 0 && ws.ws_row > 0) {
        return (int)ws.ws_row;
    }
    return 0;
}

void streamer_update_cols(chat_streamer *st) {
    if (st->tty && st->out == stdout) {
        st->cols = streamer_get_terminal_cols();
    }
}

static int g_light_theme_cached = -1;

static int probe_light_theme(void) {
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
                            return (lum >= 128);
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
            if (bg == 7 || bg == 15) return 1;
            if (bg >= 0 && bg <= 8)  return 0;
        }
    }

    /* Default fallback: light theme */
    return 1;
}

int streamer_detect_light_theme(void) {
    if (g_light_theme_cached != -1) return g_light_theme_cached;
    g_light_theme_cached = probe_light_theme();
    return g_light_theme_cached;
}

int streamer_refresh_light_theme(void) {
    g_light_theme_cached = probe_light_theme();
    return g_light_theme_cached;
}

int streamer_detect_sync_output(void) {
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

int *streamer_global_sync_depth(void) {
    static int depth = 0;
    return &depth;
}

void term_sync_begin(FILE *out, int sync_enabled) {
    if (!out || !sync_enabled) return;
    int *d = streamer_global_sync_depth();
    if ((*d)++ == 0) {
        fputs(SYNC_BEGIN_SEQ, out);
    }
}

void term_sync_end(FILE *out, int sync_enabled) {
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

void streamer_sync_begin(chat_streamer *st) {
    if (!st || !st->tty) return;
    term_sync_begin(st->out, st->sync_output);
}

void streamer_sync_end(chat_streamer *st) {
    if (!st || !st->tty) return;
    term_sync_end(st->out, st->sync_output);
}

void streamer_clear_lines(FILE *out, int lines_up, int clear_cur_line, int always_erase_below) {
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

void streamer_clear_for_redraw(FILE *out, int lines_up, int force_full_clear) {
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

static int streamer_effective_col(int col, int cols) {
    if (cols <= 0) return col > 0 ? col : 0;
    int c = col % cols;
    if (c == 0 && col > 0) c = cols - 1;
    return c;
}

static void streamer_move_back_up(FILE *out, int col, int cols) {
    int c = streamer_effective_col(col, cols);
    fputs("\033[A\r", out);
    if (c > 0) fprintf(out, "\033[%dC", c);
}

void streamer_clear_footer(chat_streamer *st) {
    if (!st || !st->tty) return;
    streamer_sync_begin(st);
    fputs("\033[0m\r\n\033[2K", st->out);
    streamer_move_back_up(st->out, st->col, st->cols);
    fputs("\033[0m", st->out);
    streamer_reapply_styles(st);
    streamer_sync_end(st);
}

void streamer_newline(chat_streamer *st) {
    if (st->tty) {
        if (st->is_heading) {
            markdown_palette pal = streamer_get_palette(st->is_light, st->in_think);
            if (!st->raw) {
                fputc(' ', st->out);
                st->col++;
            }
            fputs(pal.heading_reset, st->out);
            st->is_heading = 0;
        }
        if (st->raw) {
            fputs("\033[0m\r\n\033[2K", st->out);
        } else {
            fputs("\033[0m\r\n\033[2K\r\n\033[A\r", st->out);
        }
        streamer_reapply_styles(st);
    } else {
        fputc('\n', st->out);
    }
    if (st->lt) line_tracker_push(st->lt, st->col);
    st->total_lines++;
    st->conv_lines++;
    if (st->display_spec && st->tty && !st->raw && !st->in_think && !st->md_replay) {
        st->md_cur_rows++;
    }
    st->col = 0;
    st->at_line_start = 1;
    st->is_heading = 0;
}

double streamer_now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static void bar_append_glyph(char *bar, int *bpos, int cap, const char *glyph, int count) {
    size_t glen = strlen(glyph);
    for (int i = 0; i < count; i++) {
        if (*bpos + (int)glen >= cap) break;
        memcpy(bar + *bpos, glyph, glen);
        *bpos += (int)glen;
    }
}

const char *streamer_vbar_bg(int is_light) {
    return is_light ? "\033[48;5;254m" : "\033[48;5;236m";
}

void streamer_format_vbar(char *out, size_t cap, int bar_width, double solid_frac, double active_end_frac, int active_lv) {
    if (!out || cap == 0) return;
    if (bar_width <= 0) {
        out[0] = 0;
        return;
    }
    if (solid_frac < 0.0) solid_frac = 0.0;
    if (solid_frac > 1.0) solid_frac = 1.0;
    if (active_end_frac < solid_frac) active_end_frac = solid_frac;
    if (active_end_frac > 1.0) active_end_frac = 1.0;
    if (active_lv < 0) active_lv = 0;
    if (active_lv > 8) active_lv = 8;

    int solid_cols = (int)(solid_frac * (double)bar_width + 0.5);
    if (solid_cols > bar_width) solid_cols = bar_width;
    if (solid_cols < 0) solid_cols = 0;

    int total_cols = solid_cols;
    if (active_end_frac > solid_frac) {
        total_cols = (int)(active_end_frac * (double)bar_width + 0.5);
        if (total_cols <= solid_cols && solid_cols < bar_width) {
            total_cols = solid_cols + 1;
        }
        if (total_cols > bar_width) total_cols = bar_width;
        if (total_cols < solid_cols) total_cols = solid_cols;
    }
    int active_cols = total_cols - solid_cols;
    int rem_cols = bar_width - total_cols;

    static const char *const vbars[9] = {
        " ",
        "\xe2\x96\x81", /* ▁ */
        "\xe2\x96\x82", /* ▂ */
        "\xe2\x96\x83", /* ▃ */
        "\xe2\x96\x84", /* ▄ */
        "\xe2\x96\x85", /* ▅ */
        "\xe2\x96\x86", /* ▆ */
        "\xe2\x96\x87", /* ▇ */
        "\xe2\x96\x88", /* █ */
    };

    int bpos = 0;
    bar_append_glyph(out, &bpos, (int)cap, "\xe2\x96\x88", solid_cols); /* █ */
    bar_append_glyph(out, &bpos, (int)cap, vbars[active_lv], active_cols);
    bar_append_glyph(out, &bpos, (int)cap, " ", rem_cols);
    out[bpos] = 0;
}

void streamer_format_vbar_smooth(char *out, size_t cap, int bar_width, double frac) {
    if (!out || cap == 0) return;
    if (bar_width <= 0) {
        out[0] = 0;
        return;
    }
    if (frac < 0.0) frac = 0.0;
    if (frac > 1.0) frac = 1.0;

    double exact_cols = frac * (double)bar_width;
    int solid = (int)(exact_cols + 1e-9);
    if (solid > bar_width) solid = bar_width;
    if (solid < 0) solid = 0;
    double rem = exact_cols - (double)solid;
    if (rem < 0.0) rem = 0.0;
    int lv = (int)(rem * 8.0 + 1e-9);
    if (lv > 8) lv = 8;
    if (solid >= bar_width) lv = 0;

    double solid_frac = (double)solid / (double)bar_width;
    double active_end_frac = (lv > 0) ? ((double)(solid + 1) / (double)bar_width) : solid_frac;
    streamer_format_vbar(out, cap, bar_width, solid_frac, active_end_frac, lv);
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

    /* 20-step progress bar (2x wider than 10), safely clamped to terminal cols */
    int bar_width = 20;
    if (st->cols > 0) {
        int prefix_cols = 4; /* "[pp " */
        int suf_cols = utf8_visible_cols(suffix, (int)strlen(suffix));
        int avail = st->cols - prefix_cols - suf_cols - 1;
        if (avail < bar_width) {
            bar_width = (avail > 0) ? avail : 0;
        }
    }

    double solid_toks = 0.0;
    double chunk_end_toks = 0.0;
    int active_lv = 0;
    int has_active_chunk = (cur_layer > 0 && n_layers > 0 && chunk_n > 0);
    if (has_active_chunk) {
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
    fprintf(st->out, "\033[0m\r\n\033[2K\033[2m[pp %s%s\033[49m%s\033[0m",
            bar_bg, bar, suffix);
    streamer_move_back_up(st->out, st->col, st->cols);
    streamer_reapply_styles(st);
    fprintf(st->out, "\033]0;lfmolith chat [pp %d/%d%s | %s tok/s]\007", cur, total, time_part, spd_part);
    streamer_sync_end(st);
    st->t_last_stat = tn;
}

void streamer_draw_pp_progress(chat_streamer *st, int cur, int total, double t0, int ctx_pos, int max_ctx) {
    streamer_draw_pp_progress_ex(st, cur, total, t0, ctx_pos, max_ctx, cur, 0, 0, 0, t0);
}

void streamer_render_think(chat_streamer *st);

void streamer_format_footer(char *buf, size_t cap, int pp_toks, double pp_speed,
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
        int c = streamer_effective_col(st->col, st->cols);
        if (c > 0) fprintf(st->out, "\033[%dC", c);
    } else {
        fprintf(st->out, "\033[0m\r\n\033[2K\033[2m%.*s\033[0m", flen, fbuf);
        streamer_move_back_up(st->out, st->col, st->cols);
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

int utf8_char_len(unsigned char c) {
    if ((c & 0x80) == 0) return 1;
    if ((c & 0xe0) == 0xc0) return 2;
    if ((c & 0xf0) == 0xe0) return 3;
    if ((c & 0xf8) == 0xf0) return 4;
    return 1;
}

int utf8_skip_chars(const char *p, int len, int n_chars) {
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

int utf8_visible_cols(const char *s, int len) {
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

int line_tracker_add_text(term_line_tracker *lt, const char *text, int first_prefix_cols, int cols) {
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

/* Returns byte offset to wrap a newline-free line at <= max_w visible columns without splitting UTF-8 codepoints. */
static int utf8_wrap_break(const char *p, int line_len, int max_w) {
    int i = 0;
    int cols = 0;
    int last_space = -1;
    int last_space_cols = 0;
    while (i < line_len) {
        unsigned char c = (unsigned char)p[i];
        if (c == '\033') {
            int j = i + 1;
            if (j < line_len && p[j] == '[') {
                j++;
                while (j < line_len && ((unsigned char)p[j] < 0x40 || (unsigned char)p[j] > 0x7e)) j++;
                if (j < line_len) j++;
            } else if (j < line_len && p[j] == ']') {
                j++;
                while (j < line_len && p[j] != '\007') {
                    if (p[j] == '\033' && j + 1 < line_len && p[j + 1] == '\\') { j += 2; break; }
                    j++;
                }
                if (j < line_len && p[j] == '\007') j++;
            } else if (j < line_len) {
                j++;
            }
            i = j;
            continue;
        }
        int clen = utf8_char_len(c);
        if (i + clen > line_len) clen = line_len - i;
        int w = (c >= 0x20) ? 1 : 0;
        if (cols + w > max_w && i > 0) {
            if (cols == max_w && (c == ' ' || c == '\t')) return i;
            if (last_space > 0 && last_space_cols >= max_w / 2) return last_space;
            return i;
        }
        if (c == ' ' || c == '\t') {
            last_space = i;
            last_space_cols = cols;
        }
        cols += w;
        i += clen;
    }
    return line_len;
}

int streamer_wrap_rows(const char *text, int text_len, int max_w, think_text_row *rows, int max_rows, int *total_rows_out) {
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

        if (utf8_visible_cols(p, line_len) <= max_w) {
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
            int break_at = utf8_wrap_break(p, line_len, max_w);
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

void streamer_render_markdown_slice_src(FILE *out, const char *p, const uint8_t *src, int len,
                                        const markdown_palette *pal, int at_line_start, int is_light) {
    if (len <= 0) return;
    const char *orig_p = p;
    const char *end = p + len;
    int in_code = 0;
    int in_bold = 0;
    int in_italic = 0;
    int in_heading = 0;
    spec_src_t active_bg = SPEC_SRC_NONE;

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
            if (src) {
                spec_src_t bs = (spec_src_t)src[sp - orig_p];
                if (bs != SPEC_SRC_NONE) {
                    fputs(streamer_spec_bg(bs, is_light, pal->is_dim), out);
                    active_bg = bs;
                }
            }
            fputs("• ", out);
            p = sp + 2;
        }
    }

    while (p < end) {
        /* Inline code: ` */
        if (*p == '`' && !in_heading) {
            if (!in_code && active_bg != SPEC_SRC_NONE) {
                fputs("\033[49m", out);
            }
            active_bg = SPEC_SRC_NONE;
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
            if (src) {
                streamer_update_code_spec_bg(out, (spec_src_t)src[p - orig_p], &active_bg,
                                             is_light, pal->is_dim, pal->code_style);
            }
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
    if (in_heading) {
        fputc(' ', out);
        fputs(pal->heading_reset, out);
    }
}

void streamer_render_markdown_slice(FILE *out, const char *p, int len, const markdown_palette *pal, int at_line_start) {
    streamer_render_markdown_slice_src(out, p, NULL, len, pal, at_line_start, 0);
}

static void streamer_append_think_src(chat_streamer *st, const char *p, const uint8_t *src, int len) {
    if (!st || len <= 0) return;
    if (st->think_len + len + 1 > st->think_cap) {
        int new_cap = st->think_cap ? st->think_cap * 2 : 8192;
        while (new_cap < st->think_len + len + 1) {
            new_cap *= 2;
        }
        char *nb = (char *)realloc(st->think_buf, (size_t)new_cap);
        uint8_t *ns = (st->display_spec || st->think_src)
            ? (uint8_t *)realloc(st->think_src, (size_t)new_cap)
            : NULL;
        if (!nb || ((st->display_spec || st->think_src) && !ns)) {
            if (nb && nb != st->think_buf) st->think_buf = nb;
            if (ns && ns != st->think_src) st->think_src = ns;
            /* Fallback if realloc fails: slide window preserving recent lines */
            int keep = (st->think_cap > 4096) ? 4096 : st->think_cap;
            if (st->think_buf && keep > 0 && st->think_len > keep) {
                int drop = st->think_len - keep;
                memmove(st->think_buf, st->think_buf + drop, (size_t)keep);
                if (st->think_src) memmove(st->think_src, st->think_src + drop, (size_t)keep);
                st->think_len = keep;
                st->think_buf[st->think_len] = 0;
            }
            if (st->think_buf && st->think_len + len + 1 <= st->think_cap) {
                memcpy(st->think_buf + st->think_len, p, (size_t)len);
                if (st->think_src) {
                    if (src) memcpy(st->think_src + st->think_len, src, (size_t)len);
                    else memset(st->think_src + st->think_len, (uint8_t)st->cur_spec_src, (size_t)len);
                }
                st->think_len += len;
                st->think_buf[st->think_len] = 0;
            }
            return;
        }
        st->think_buf = nb;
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

int streamer_render_full_think(FILE *out, const char *text, int text_len, int max_w, const markdown_palette *pal, const char *hg);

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
    if (!text || text_len <= 0) {
        *out_p = text;
        *out_len = 0;
        return;
    }
    const char *p = text;
    const char *end = text + text_len;
    /* Trim leading blank lines (spaces/tabs/\r up to \n) */
    while (p < end) {
        const char *q = p;
        while (q < end && (*q == ' ' || *q == '\t' || *q == '\r')) q++;
        if (q < end && *q == '\n') {
            p = q + 1;
        } else {
            break;
        }
    }
    /* Trim trailing whitespace and newlines */
    while (end > p && (end[-1] == '\n' || end[-1] == '\r' || end[-1] == ' ' || end[-1] == '\t')) {
        end--;
    }
    *out_p = p;
    *out_len = (int)(end - p);
}

static int streamer_render_full_think_range(FILE *out, const char *text, const uint8_t *src, int text_len,
                                            int max_w, const markdown_palette *pal, const char *hg,
                                            term_line_tracker *lt, int is_light, int start_row);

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

static int streamer_render_full_think_range(FILE *out, const char *text, const uint8_t *src, int text_len,
                                            int max_w, const markdown_palette *pal, const char *hg,
                                            term_line_tracker *lt, int is_light, int start_row) {
    if (text_len <= 0 || max_w <= 0) return 0;
    if (start_row < 0) start_row = 0;
    const char *icon = (hg && *hg) ? hg : "⧖";
    const char *p = text;
    const char *end = text + text_len;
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

        if (utf8_visible_cols(p, line_len) <= max_w) {
            if (line_idx >= start_row) {
                if (line_idx == 0) fprintf(out, "\033[30m%s\033[0m\033[2m ", icon);
                else fputs("\033[2m  ", out);
                streamer_render_markdown_slice_src(out, p, lsrc, line_len, pal, 1, is_light);
                fputs("\033[0m\n", out);
            }
            if (lt) line_tracker_push(lt, 2 + utf8_visible_cols(p, line_len));
            line_idx++;
            p += line_len;
            if (p < end && *p == '\n') p++;
        } else {
            int break_at = utf8_wrap_break(p, line_len, max_w);
            if (line_idx >= start_row) {
                if (line_idx == 0) fprintf(out, "\033[30m%s\033[0m\033[2m ", icon);
                else fputs("\033[2m  ", out);
                streamer_render_markdown_slice_src(out, p, lsrc, break_at, pal, 1, is_light);
                fputs("\033[0m\n", out);
            }
            if (lt) line_tracker_push(lt, 2 + utf8_visible_cols(p, break_at));
            line_idx++;
            p += break_at;
            while (p < end && (*p == ' ' || *p == '\t')) p++;
        }
    }
    return line_idx;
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
    /* DISPLAY_MODE_STANDARD */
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

void streamer_finish_think(chat_streamer *st) {
    if (st->in_think) {
        if (st->n_pending > 0) {
            const char *tclose = streamer_think_close(st);
            int close_len = (int)strlen(tclose);
            if (st->n_pending >= close_len || strncmp(st->pending, tclose, (size_t)st->n_pending) != 0) {
                streamer_append_think_src(st, st->pending, st->pending_src, st->n_pending);
            }
            st->n_pending = 0;
        }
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
}

int tool_phys_rows(int vis_cols, int cols) {
    if (cols <= 0) cols = 80;
    return (vis_cols <= 0) ? 1 : ((vis_cols + cols - 1) / cols);
}

void tool_sanitize_inline(const char *src, char *dst, size_t cap, int max_chars) {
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

void render_compact_tool_line(FILE *out, const tool_call *tc, const char *res) {
    char fn_buf[96];
    tool_sanitize_inline((tc->func_name && tc->func_name[0]) ? tc->func_name : "tool", fn_buf, sizeof fn_buf, 64);
    const char *fn = fn_buf[0] ? fn_buf : "tool";
    fputs("\033[32m●\033[0m \033[1m", out);
    fputs(fn, out);
    fputs("\033[0m", out);

    if (!strcmp(fn, "read")) {
        char path_buf[512], s_buf[32], e_buf[32];
        tool_sanitize_inline(tool_get_param(tc, "path", ""), path_buf, sizeof path_buf, 0);
        const char *raw_start = tool_get_param(tc, "start_line", NULL);
        const char *raw_end = tool_get_param(tc, "end_line", NULL);
        tool_sanitize_inline(raw_start ? raw_start : "", s_buf, sizeof s_buf, 0);
        tool_sanitize_inline(raw_end ? raw_end : "", e_buf, sizeof e_buf, 0);
        if (path_buf[0]) {
            fprintf(out, " \033[36m%s\033[0m", path_buf);
        }
        const char *offset = tool_get_param(tc, "offset", NULL);
        const char *limit = tool_get_param(tc, "limit", NULL);
        if (offset || limit) {
            tool_sanitize_inline(offset ? offset : "1", s_buf, sizeof s_buf, 0);
            tool_sanitize_inline(limit ? limit : "", e_buf, sizeof e_buf, 0);
            fprintf(out, " \033[34moffset=%s\033[0m", s_buf);
            if (e_buf[0]) fprintf(out, " \033[34mlimit=%s\033[0m", e_buf);
            s_buf[0] = e_buf[0] = 0;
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
    } else if (!strcmp(fn, "write_file")) {
        char path_buf[512];
        tool_sanitize_inline(tool_get_param(tc, "path", ""), path_buf, sizeof path_buf, 0);
        if (path_buf[0]) {
            fprintf(out, " \033[36m%s\033[0m", path_buf);
        }
        const char *content = tool_get_param(tc, "content", NULL);
        int lcnt = 0;
        if (content) {
            for (const char *cp = content; *cp; cp++) if (*cp == '\n') lcnt++;
            if (*content && content[strlen(content) - 1] != '\n') lcnt++;
        }
        if (res && !strncmp(res, "error:", 6)) {
            fprintf(out, " \033[31m(error)\033[0m\n");
        } else {
            fprintf(out, " \033[2m(%d lines, buffered)\033[0m\n", lcnt);
        }
    } else if (!strcmp(fn, "edit")) {
        char path_buf[512], s_buf[32], e_buf[32];
        tool_sanitize_inline(tool_get_param(tc, "path", ""), path_buf, sizeof path_buf, 0);
        const char *raw_start = tool_get_param(tc, "start_line", NULL);
        const char *raw_end = tool_get_param(tc, "end_line", NULL);
        const char *old_t = tool_get_param(tc, "old_text", NULL);
        const char *new_t = tool_get_param(tc, "new_text", NULL);
        tool_sanitize_inline(raw_start ? raw_start : "", s_buf, sizeof s_buf, 0);
        tool_sanitize_inline(raw_end ? raw_end : "", e_buf, sizeof e_buf, 0);
        if (path_buf[0]) {
            fprintf(out, " \033[36m%s\033[0m", path_buf);
        }
        if (s_buf[0] && e_buf[0]) {
            fprintf(out, "\033[34m:%s-%s\033[0m", s_buf, e_buf);
        } else if (s_buf[0]) {
            fprintf(out, "\033[34m:%s+\033[0m", s_buf);
        }
        if (old_t || new_t) {
            int n_rem = 0, n_add = 0;
            if (old_t && *old_t) {
                for (const char *cp = old_t; *cp; cp++) if (*cp == '\n') n_rem++;
                if (old_t[strlen(old_t) - 1] != '\n') n_rem++;
            }
            if (new_t && *new_t) {
                for (const char *cp = new_t; *cp; cp++) if (*cp == '\n') n_add++;
                if (new_t[strlen(new_t) - 1] != '\n') n_add++;
            }
            fprintf(out, " \033[32m+%d\033[0m \033[31m-%d\033[0m", n_add, n_rem);
        }
        if (res && !strncmp(res, "error:", 6)) {
            fprintf(out, " \033[31m(error)\033[0m\n");
        } else {
            fprintf(out, " \033[2m(buffered)\033[0m\n");
        }
    } else if (!strcmp(fn, "rewind")) {
        char tgt_buf[128], note_buf[256];
        tool_sanitize_inline(tool_get_param(tc, "target", ""), tgt_buf, sizeof tgt_buf, 64);
        tool_sanitize_inline(tool_get_param(tc, "note", ""), note_buf, sizeof note_buf, 120);
        if (tgt_buf[0]) {
            fprintf(out, " \033[36m%s\033[0m", tgt_buf);
        }
        if (res && !strncmp(res, "error:", 6)) {
            fprintf(out, " \033[31m(error)\033[0m\n");
        } else if (note_buf[0]) {
            fprintf(out, " \033[35m%s\033[0m\n", note_buf);
        } else {
            fprintf(out, " \033[2m(rewound)\033[0m\n");
        }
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

static void tool_renderer_clear_orig(tool_renderer *tr) {
    if (!tr) return;
    free(tr->orig_path);
    free(tr->orig_buf);
    tr->orig_path = NULL;
    tr->orig_buf = NULL;
    tr->orig_loaded = 0;
}

void tool_renderer_init(tool_renderer *tr, chat_streamer *st) {
    memset(tr, 0, sizeof *tr);
    tr->st = st;
    tr->in_flight = 1;
}

void tool_renderer_reset(tool_renderer *tr) {
    if (!tr) return;
    tool_call_free(&tr->tc);
    tool_renderer_clear_orig(tr);
    tr->resp_preview[0] = 0;
    tr->full_resp = NULL;
    tr->progress_line[0] = 0;
    tr->rendered_lines = 0;
    tr->in_flight = 1;
}

void tool_renderer_free(tool_renderer *tr) {
    if (!tr) return;
    tool_call_free(&tr->tc);
    tool_renderer_clear_orig(tr);
    memset(tr, 0, sizeof *tr);
}

int tool_param_is_short(const char *fn, const char *param_name) {
    if (!param_name) return 1;
    if (fn && !strcmp(fn, "write_file") && !strcmp(param_name, "content")) {
        return 0;
    }
    if (fn && !strcmp(fn, "edit") &&
        (!strcmp(param_name, "content") || (!strcmp(param_name, "old_text") || !strcmp(param_name, "oldString")) || (!strcmp(param_name, "new_text") || !strcmp(param_name, "newString")))) {
        return 0;
    }
    if (fn && !strcmp(fn, "rewind") && !strcmp(param_name, "note")) {
        return 0;
    }
    return 1;
}

const char *tool_param_val_color(const char *v) {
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

void format_response_preview(const char *res, int max_w, char *out, size_t out_sz) {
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

static const char *tool_renderer_get_orig(tool_renderer *tr, const char *path, char **owned_out) {
    *owned_out = NULL;
    if (!path || !*path) return NULL;
    if (tr) {
        if (!tr->orig_loaded || !tr->orig_path || strcmp(tr->orig_path, path) != 0) {
            free(tr->orig_path);
            tr->orig_path = strdup(path);
            free(tr->orig_buf);
            tr->orig_buf = NULL;
            size_t orig_len = 0;
            if (tools_vfs_read_orig(path, &tr->orig_buf, &orig_len) != 0) {
                free(tr->orig_buf);
                tr->orig_buf = NULL;
            }
            tr->orig_loaded = 1;
        }
        return tr->orig_buf;
    }
    char *tmp = NULL;
    size_t orig_len = 0;
    if (tools_vfs_read_orig(path, &tmp, &orig_len) != 0) {
        free(tmp);
        return NULL;
    }
    *owned_out = tmp;
    return tmp;
}

static int render_tool_card_body(FILE *out, int cols, display_mode mode, int in_flight,
                                 int is_light, const char *fallback_fn, const tool_call *tc,
                                 const char *full_resp, const char *preview_str,
                                 const char *progress_line, term_line_tracker *lt,
                                 tool_renderer *tr) {
    int max_w = cols - 4;
    if (max_w < 10) max_w = 10;
    int lines = 0;

    char fn_buf[96];
    tool_sanitize_inline((tc->func_name && tc->func_name[0]) ? tc->func_name : fallback_fn,
                         fn_buf, sizeof fn_buf, 64);
    const char *fn = fn_buf[0] ? fn_buf : fallback_fn;

    int is_edit = !strcmp(fn, "edit");
    int is_write = !strcmp(fn, "write_file");
    int is_rewind = !strcmp(fn, "rewind");
    const char *edit_old = is_edit ? tool_get_param(tc, "old_text", NULL) : NULL;
    const char *edit_new = is_edit ? tool_get_param(tc, "new_text", NULL) : NULL;
    const char *write_content = is_write ? tool_get_param(tc, "content", NULL) : NULL;
    const char *rewind_note = is_rewind ? tool_get_param(tc, "note", NULL) : NULL;
    int has_live_diff = (is_edit && (edit_old != NULL || edit_new != NULL)) ||
                        (is_write && write_content != NULL);

    int l1_cols = 2 + utf8_visible_cols(fn, (int)strlen(fn));
    if (in_flight) fprintf(out, "\033[33m○\033[0m \033[1m%s\033[0m", fn);
    else           fprintf(out, "\033[32m●\033[0m \033[1m%s\033[0m", fn);

    for (int i = 0; i < tc->n_params; i++) {
        if (!tool_param_is_short(fn, tc->params[i].name)) continue;
        char pname_buf[96], val_buf[256];
        tool_sanitize_inline(tc->params[i].name, pname_buf, sizeof pname_buf, 64);
        int avail = max_w - (int)strlen(pname_buf) - 1;
        if (avail < 5) avail = 5;
        tool_sanitize_inline(tc->params[i].value, val_buf, sizeof val_buf, avail);
        fprintf(out, " \033[36m%s\033[0m %s%s\033[0m", pname_buf, tool_param_val_color(val_buf), val_buf);
        l1_cols += 1 + utf8_visible_cols(pname_buf, (int)strlen(pname_buf))
                 + 1 + utf8_visible_cols(val_buf, (int)strlen(val_buf));
    }
    fputc('\n', out);
    if (lt) line_tracker_push(lt, l1_cols);
    lines += tool_phys_rows(l1_cols, cols);

    for (int i = 0; i < tc->n_params; i++) {
        if (tool_param_is_short(fn, tc->params[i].name)) continue;
        if (has_live_diff &&
            ((!strcmp(tc->params[i].name, "old_text") || !strcmp(tc->params[i].name, "oldString")) ||
             (!strcmp(tc->params[i].name, "new_text") || !strcmp(tc->params[i].name, "newString")) ||
             !strcmp(tc->params[i].name, "content"))) {
            continue;
        }
        if (is_rewind && !strcmp(tc->params[i].name, "note")) {
            continue;
        }
        char pname_buf[96], val_buf[256];
        tool_sanitize_inline(tc->params[i].name, pname_buf, sizeof pname_buf, 64);
        int avail = max_w - (int)strlen(pname_buf) - 1;
        if (avail < 5) avail = 5;
        tool_sanitize_inline(tc->params[i].value, val_buf, sizeof val_buf, avail);
        fprintf(out, "  \033[36m%s\033[0m %s%s\033[0m\n", pname_buf, tool_param_val_color(val_buf), val_buf);
        int pcols = 2 + utf8_visible_cols(pname_buf, (int)strlen(pname_buf))
                  + 1 + utf8_visible_cols(val_buf, (int)strlen(val_buf));
        if (lt) line_tracker_push(lt, pcols);
        lines += tool_phys_rows(pcols, cols);
    }

    if (has_live_diff) {
        int ctx_lines = (mode == DISPLAY_MODE_COMPACT) ? 0 : 1;
        int max_diff_lines = (mode == DISPLAY_MODE_FULL) ? 0 : 14;
        char *diff_buf = malloc(16384);
        if (diff_buf) {
            diff_buf[0] = '\0';
            if (is_edit) {
                const char *s_line_str = tool_get_param(tc, "start_line", "1");
                int start_line = atoi(s_line_str);
                if (start_line <= 0) start_line = 1;
                const char *path = tool_get_param(tc, "path", NULL);
                const char *old_s = edit_old ? edit_old : "";
                const char *new_s = edit_new ? edit_new : "";
                if (in_flight && (!edit_new || !edit_new[0])) {
                    /* Streaming old_text only: render pure red '-' lines without partial file-match glitching */
                    tools_format_diff_pretty(NULL, old_s, "",
                                             0, start_line, 0, is_light, 1,
                                             max_diff_lines, diff_buf, 16384);
                } else {
                    char *owned_orig = NULL;
                    const char *orig_data = NULL;
                    int used_ctx = 0;
                    if (path && *path && *old_s &&
                        (orig_data = tool_renderer_get_orig(tr, path, &owned_orig)) != NULL) {
                        const char *match = strstr(orig_data, old_s);
                        if (match) {
                            size_t old_slen = strlen(old_s);
                            size_t new_slen = strlen(new_s);
                            const char *ctx_start = match;
                            while (ctx_start > orig_data && ctx_start[-1] != '\n') ctx_start--;
                            if (ctx_lines > 0 && ctx_start > orig_data) {
                                ctx_start--;
                                while (ctx_start > orig_data && ctx_start[-1] != '\n') ctx_start--;
                            }
                            const char *m_end = match + old_slen;
                            const char *ctx_end = m_end;
                            if (*ctx_end) {
                                if (m_end > match && m_end[-1] != '\n') {
                                    while (*ctx_end && *ctx_end != '\n') ctx_end++;
                                    if (*ctx_end == '\n') ctx_end++;
                                }
                                if (ctx_lines > 0 && *ctx_end) {
                                    while (*ctx_end && *ctx_end != '\n') ctx_end++;
                                    if (*ctx_end == '\n') ctx_end++;
                                }
                            }
                            int ctx_lno = 1;
                            for (const char *p = orig_data; p < ctx_start; p++) {
                                if (*p == '\n') ctx_lno++;
                            }
                            size_t pre_len = (size_t)(match - ctx_start);
                            size_t post_len = (size_t)(ctx_end - m_end);
                            size_t old_ctx_len = pre_len + old_slen + post_len;
                            size_t new_ctx_len = pre_len + new_slen + post_len;
                            char *old_ctx = malloc(old_ctx_len + 1);
                            char *new_ctx = malloc(new_ctx_len + 1);
                            if (old_ctx && new_ctx) {
                                memcpy(old_ctx, ctx_start, pre_len);
                                memcpy(old_ctx + pre_len, old_s, old_slen);
                                memcpy(old_ctx + pre_len + old_slen, m_end, post_len);
                                old_ctx[old_ctx_len] = '\0';

                                memcpy(new_ctx, ctx_start, pre_len);
                                memcpy(new_ctx + pre_len, new_s, new_slen);
                                memcpy(new_ctx + pre_len + new_slen, m_end, post_len);
                                new_ctx[new_ctx_len] = '\0';

                                tools_format_diff_pretty(NULL, old_ctx, new_ctx,
                                                         0, ctx_lno, ctx_lines, is_light, 1,
                                                         max_diff_lines, diff_buf, 16384);
                                used_ctx = 1;
                            }
                            free(old_ctx);
                            free(new_ctx);
                        }
                    }
                    free(owned_orig);
                    if (!used_ctx) {
                        tools_format_diff_pretty(NULL, old_s, new_s,
                                                 0, start_line, ctx_lines, is_light, 1,
                                                 max_diff_lines, diff_buf, 16384);
                    }
                }
            } else {
                const char *path = tool_get_param(tc, "path", NULL);
                char *owned_orig = NULL;
                const char *orig_data = tool_renderer_get_orig(tr, path, &owned_orig);
                int is_new = (orig_data == NULL) ? 1 : 0;
                tools_format_diff_pretty(NULL,
                                         orig_data ? orig_data : "",
                                         write_content ? write_content : "",
                                         is_new, 1, ctx_lines, is_light, 1,
                                         max_diff_lines, diff_buf, 16384);
                free(owned_orig);
            }
            const char *dp = diff_buf;
            while (*dp) {
                const char *nl = strchr(dp, '\n');
                int len = nl ? (int)(nl - dp) : (int)strlen(dp);
                fprintf(out, "%.*s\n", len, dp);
                int rcols = utf8_visible_cols(dp, len);
                if (lt) line_tracker_push(lt, rcols);
                lines += lt ? 1 : tool_phys_rows(rcols, cols);
                if (!nl) break;
                dp = nl + 1;
            }
            free(diff_buf);
        }
    }

    if (is_rewind && rewind_note && rewind_note[0]) {
        const char *np = rewind_note;
        while (*np) {
            const char *nl = strchr(np, '\n');
            int len = nl ? (int)(nl - np) : (int)strlen(np);
            fprintf(out, "  \033[35m%.*s\033[0m\n", len, np);
            int rcols = 2 + utf8_visible_cols(np, len);
            if (lt) line_tracker_push(lt, rcols);
            lines += lt ? 1 : tool_phys_rows(rcols, cols);
            if (!nl) break;
            np = nl + 1;
        }
    }

    int suppress_resp = is_rewind &&
                        ((full_resp && !strcmp(full_resp, "[rewound]")) ||
                         (preview_str && strstr(preview_str, "[rewound]")));
    const char *src = NULL;
    const char *prefix = "";
    int pfx_cols = 0;
    if (!suppress_resp) {
        if (mode == DISPLAY_MODE_FULL && full_resp && full_resp[0]) {
            src = full_resp;
            prefix = "  ";
            pfx_cols = 2;
        } else if (preview_str && preview_str[0]) {
            src = preview_str;
        }
    }
    if (src) {
        const char *p = src;
        while (*p) {
            const char *nl = strchr(p, '\n');
            int len = nl ? (int)(nl - p) : (int)strlen(p);
            fprintf(out, "%s%.*s\n", prefix, len, p);
            int rcols = pfx_cols + utf8_visible_cols(p, len);
            if (lt) line_tracker_push(lt, rcols);
            lines += lt ? 1 : tool_phys_rows(rcols, cols);
            if (!nl) break;
            p = nl + 1;
            if (*p == 0) break;
        }
    }

    if (progress_line && progress_line[0]) {
        fprintf(out, "  %s\n", progress_line);
        lines += tool_phys_rows(2 + utf8_visible_cols(progress_line, (int)strlen(progress_line)), cols);
    }
    return lines;
}

int tool_renderer_render(tool_renderer *tr) {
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
            const char *tgt = !strcmp(fn, "rewind") ? tool_get_param(&tr->tc, "target", NULL) : NULL;
            char val_buf[256];
            if (path && *path) {
                tool_sanitize_inline(path, val_buf, sizeof val_buf, max_w > 10 ? max_w - 8 : 10);
                fprintf(out, " \033[36m%s\033[0m", val_buf);
                l1_cols += 1 + utf8_visible_cols(val_buf, (int)strlen(val_buf));
            } else if (pat && *pat) {
                tool_sanitize_inline(pat, val_buf, sizeof val_buf, max_w > 12 ? max_w - 10 : 10);
                fprintf(out, " \033[32m\"%s\"\033[0m", val_buf);
                l1_cols += 3 + utf8_visible_cols(val_buf, (int)strlen(val_buf));
            } else if (tgt && *tgt) {
                tool_sanitize_inline(tgt, val_buf, sizeof val_buf, max_w > 10 ? max_w - 8 : 10);
                fprintf(out, " \033[36m%s\033[0m", val_buf);
                l1_cols += 1 + utf8_visible_cols(val_buf, (int)strlen(val_buf));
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

    int is_light = tr->st ? tr->st->is_light : streamer_detect_light_theme();
    int lines = render_tool_card_body(out, cols, mode, tr->in_flight, is_light, "...",
                                      &tr->tc, tr->full_resp, tr->resp_preview,
                                      tr->progress_line, NULL, tr);

    streamer_sync_end(tr->st);
    tr->rendered_lines = lines;
    return lines;
}

void tool_renderer_update_stream(tool_renderer *tr, const char *tc_buf) {
    tools_parse_streaming(tc_buf, &tr->tc);
    tool_renderer_render(tr);
}

void tool_renderer_set_response(tool_renderer *tr, const char *res) {
    tr->full_resp = res;
    int max_w = tr->st ? (tr->st->cols - 4) : 76;
    if (max_w < 10) max_w = 10;
    format_response_preview(res, max_w, tr->resp_preview, sizeof(tr->resp_preview));
    tool_renderer_render(tr);
}

int streamer_render_tool_call_themed(FILE *out, int cols, int is_light, display_mode mode, const tool_call *tc, const char *res, term_line_tracker *lt) {
    if (mode == DISPLAY_MODE_COMPACT) {
        render_compact_tool_line(out, tc, res);
        if (lt) line_tracker_push(lt, cols > 4 ? cols / 2 : 40);
        return 1;
    }
    int max_w = cols - 4;
    if (max_w < 10) max_w = 10;
    char preview[2048];
    preview[0] = 0;
    if (!(mode == DISPLAY_MODE_FULL && res && res[0])) {
        format_response_preview(res, max_w, preview, sizeof(preview));
    }
    return render_tool_card_body(out, cols, mode, 0, is_light,
                                 "tool", tc, res, preview, NULL, lt, NULL);
}

int streamer_render_tool_call_ex(FILE *out, int cols, display_mode mode, const tool_call *tc, const char *res, term_line_tracker *lt) {
    return streamer_render_tool_call_themed(out, cols, streamer_detect_light_theme(), mode, tc, res, lt);
}

int streamer_render_tool_call(FILE *out, int cols, display_mode mode, const tool_call *tc, const char *res) {
    return streamer_render_tool_call_ex(out, cols, mode, tc, res, NULL);
}

void tool_renderer_finish(tool_renderer *tr) {
    tr->in_flight = 0;
    tr->progress_line[0] = 0; /* Live pp progress is ephemeral: drop it once done */
    int lines = tool_renderer_render(tr);
    tr->rendered_lines = 0; /* Finalize: do not erase in future renders */
    tool_renderer_clear_orig(tr);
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

void tool_call_pp_callback(void *user, int cur, int total, double t0, int ctx_pos, int max_ctx) {
    (void)ctx_pos; (void)max_ctx;
    tool_renderer *tr = (tool_renderer *)user;
    if (!tr) return;
    double tn = streamer_now();
    double dt = tn - t0;
    double speed = (dt > 0.0 && cur > 0) ? cur / dt : 0.0;
    char suffix[64];
    snprintf(suffix, sizeof suffix, " %d/%d @ %.1f tok/s]", cur, total, speed);
    int bar_width = 20;
    if (tr->st && tr->st->cols > 0) {
        int prefix_cols = 6; /* "  [pp " */
        int suf_cols = (int)strlen(suffix);
        int avail = tr->st->cols - prefix_cols - suf_cols - 1;
        if (avail < bar_width) {
            bar_width = (avail > 0) ? avail : 0;
        }
    }
    double frac = (total > 0) ? ((double)cur / (double)total) : 0.0;
    const char *bar_bg = streamer_vbar_bg(tr->st && tr->st->is_light);
    char bar[128];
    streamer_format_vbar_smooth(bar, sizeof bar, bar_width, frac);
    snprintf(tr->progress_line, sizeof(tr->progress_line),
             "\033[2m[pp %s%s\033[49m%s\033[0m", bar_bg, bar, suffix);
    tool_renderer_render(tr);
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
                        if (st->lt) line_tracker_push(st->lt, st->col);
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
            if (raw) {
                fputs("\r\033[2K", st->out);
            } else {
                fputs("\r\n\033[A\r", st->out);
            }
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
        if (tmp[i] == ' ' || tmp[i] == '\t') {
            out_ws[out_len++] = tmp[i];
        }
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

static inline void emit_on_text(chat_streamer *st, const char *p, const uint8_t *src_p, int len) {
    if (len <= 0) return;
    if (st->on_text_src_cb) st->on_text_src_cb(st->text_user, p, src_p, len);
    else if (st->on_text_cb) st->on_text_cb(st->text_user, p, len);
}

static void streamer_emit_raw_with_spec_bg(chat_streamer *st, const char *s, const uint8_t *src_p, int len, int is_dim) {
    if (len <= 0) return;
    if (!st->display_spec || !st->tty) {
        fwrite(s, 1, (size_t)len, st->out);
        return;
    }
    int i = 0;
    while (i < len) {
        if (s[i] == '\n') {
            fputc('\n', st->out);
            i++;
            continue;
        }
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

static void streamer_flush_pending_text(chat_streamer *st) {
    if (st->n_pending <= 0) return;
    emit_on_text(st, st->pending, st->pending_src, st->n_pending);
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

/* Contract for --raw mode:
 * chat_ui emits the raw assistant prefix + think_open once before calling
 * streamer_on_tool_call_end; this function updates st->in_think, PP stats, and
 * refreshes the live footer without emitting a duplicate think_open or \r\n\033[A\r. */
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
            if (st->raw) {
                st->in_think = 0;
                fputs("\033[0m", st->out);
            } else {
                streamer_finish_think(st);
            }
        }
        if (st->is_heading) {
            if (!st->raw) fputs(" " HEADING_RESET, st->out);
            else fputs(HEADING_RESET, st->out);
            st->is_heading = 0;
        }
        if (st->in_code_block) {
            if (!st->raw && st->col > 0) {
                if (st->code_line_start) {
                    fputs(streamer_code_style(st), st->out);
                }
                while (st->col < st->cols) { fputc(' ', st->out); st->col++; }
                fputs(CODE_RESET, st->out);
                streamer_newline(st);
            } else if (st->raw) {
                fputs(CODE_RESET, st->out);
            }
            st->in_code_block = 0;
            st->code_line_start = 0;
            st->is_first_code_line = 0;
            st->code_lang[0] = 0;
        }
        streamer_flush_pending_text(st);
        if (st->raw) streamer_clear_footer(st);
        if (st->col > 0) {
            if (st->lt) line_tracker_push(st->lt, st->col);
            st->total_lines++;
            st->conv_lines++;
            st->col = 0;
            fputs("\033[0m\r\n\033[2K\033[J\r", st->out);
        } else {
            fputs("\033[0m\r\033[2K\033[J", st->out);
        }
        fprintf(stderr, "\033]0;%s\007", st->title ? st->title : "lfmolith chat");
        fflush(st->out);
    } else {
        if (st->col > 0 || st->at_line_start == 0) {
            if (st->lt) line_tracker_push(st->lt, st->col);
            st->total_lines++;
            st->conv_lines++;
        }
        if (!st->raw) fputc('\n', st->out);
    }
    if (st->think_buf) {
        free(st->think_buf);
        st->think_buf = NULL;
    }
    if (st->think_src) {
        free(st->think_src);
        st->think_src = NULL;
    }
    st->think_len = 0;
    st->think_cap = 0;
    md_tail_free(st);
}

void streamer_write_ex(chat_streamer *st, const char *raw_buf, int raw_len, spec_src_t src) {
    if (raw_len <= 0) return;
    st->cur_spec_src = src;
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

    if (!st->md_replay) streamer_update_cols(st);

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
        if ((size_t)(len + take) >= sizeof(combined)) {
            take = (int)sizeof(combined) - len - 1;
        }
        memcpy(combined + len, raw_buf, (size_t)take);
        memset(combined_src + len, (uint8_t)src, (size_t)take);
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
        spec_src_t active_bg = SPEC_SRC_NONE;

        #define CLOSE_ACTIVE_BG() do { \
            if (active_bg != SPEC_SRC_NONE) { \
                fputs("\033[49m", st->out); \
                active_bg = SPEC_SRC_NONE; \
            } \
        } while (0)

        while (p < end) {
            /* Check for think open and close tags */
            if (!st->in_think) {
                if ((end - p >= open_len) && !strncmp(p, topen, (size_t)open_len)) {
                    CLOSE_ACTIVE_BG();
                    const uint8_t *tag_src = combined_src + (p - combined);
                    p += open_len;
                    st->in_think = 1;
                    st->just_finished_think = 0;
                    st->n_post_think_ws = 0;
                    st->t_think_start = streamer_now();
                    if (st->raw || !st->tty) {
                        if (st->tty) fputs("\033[2m", st->out);
                        if (st->display_spec && st->tty) {
                            const char *nl = strchr(topen, '\n');
                            if (nl) {
                                int pre_nl = (int)(nl - topen);
                                streamer_emit_raw_with_spec_bg(st, topen, tag_src, pre_nl, 1);
                                streamer_newline(st);
                                if (open_len > pre_nl + 1) {
                                    streamer_emit_raw_with_spec_bg(st, nl + 1, tag_src + pre_nl + 1, open_len - pre_nl - 1, 1);
                                    st->col += open_len - pre_nl - 1;
                                    st->at_line_start = 0;
                                }
                            } else {
                                streamer_emit_raw_with_spec_bg(st, topen, tag_src, open_len, 1);
                                st->col += open_len;
                                st->at_line_start = 0;
                            }
                        } else {
                            const char *nl = strchr(topen, '\n');
                            if (nl) {
                                int pre_nl = (int)(nl - topen);
                                fwrite(topen, 1, (size_t)pre_nl, st->out);
                                st->col += pre_nl;
                                streamer_newline(st);
                                if (open_len > pre_nl + 1) {
                                    fputs(nl + 1, st->out);
                                    st->col += open_len - pre_nl - 1;
                                    st->at_line_start = 0;
                                }
                            } else {
                                fputs(topen, st->out);
                                st->col += open_len;
                                st->at_line_start = 0;
                            }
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
                        memcpy(st->pending_src, combined_src + (p - combined), (size_t)defer);
                        st->n_pending = defer;
                        p = end;
                        break;
                    }
                }
            }
            if ((end - p >= close_len) && !strncmp(p, tclose, (size_t)close_len)) {
                CLOSE_ACTIVE_BG();
                const uint8_t *tag_src = combined_src + (p - combined);
                p += close_len;
                if (st->in_think) {
                    if (st->raw || !st->tty) {
                        if (st->display_spec && st->tty) {
                            streamer_emit_raw_with_spec_bg(st, tclose, tag_src, close_len, 1);
                        } else {
                            fputs(tclose, st->out);
                        }
                        if (st->tty) fputs("\033[0m", st->out);
                        if (st->raw) {
                            st->col += close_len;
                            st->at_line_start = 0;
                        } else {
                            streamer_newline(st);
                        }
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
                    memcpy(st->pending_src, combined_src + (p - combined), (size_t)defer);
                    st->n_pending = defer;
                    p = end;
                    break;
                }
            }

            /* Strip Inkling-2 framing tags outside thinking (only in formatted mode) */
            if (!st->raw && !st->in_think && !strcmp(topen, "<|content_thinking|>")) {
                static const char *const ink_tags[4] = {
                    "<|message_model|>", "<|content_text|>", "<|end_message|>", "<|content_model_end_sampling|>"
                };
                int matched_ink = 0;
                for (int ti = 0; ti < 4; ti++) {
                    int tl = (int)strlen(ink_tags[ti]);
                    if ((end - p >= tl) && !strncmp(p, ink_tags[ti], (size_t)tl)) {
                        p += tl;
                        matched_ink = 1;
                        break;
                    }
                    if ((end - p < tl) && !strncmp(p, ink_tags[ti], (size_t)(end - p))) {
                        int defer = (int)(end - p);
                        if (defer < (int)sizeof(st->pending)) {
                            memcpy(st->pending, p, (size_t)defer);
                            memcpy(st->pending_src, combined_src + (p - combined), (size_t)defer);
                            st->n_pending = defer;
                            p = end;
                            matched_ink = 1;
                            break;
                        }
                    }
                }
                if (matched_ink) {
                    if (p == end) break;
                    continue;
                }
            }

            /* If inside thinking and !raw */
            if (st->in_think && !st->raw && st->tty) {
                CLOSE_ACTIVE_BG();
                const char *ct = strstr(p, tclose);
                if (ct) {
                    int pre = (int)(ct - p);
                    if (pre > 0) {
                        streamer_append_think_src(st, p, combined_src + (p - combined), pre);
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
                        memcpy(st->pending_src, combined_src + ((end - defer) - combined), (size_t)defer);
                        st->n_pending = defer;
                        rem -= defer;
                    }
                    if (rem > 0) {
                        streamer_append_think_src(st, p, combined_src + (p - combined), rem);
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
                        st->pending_src[st->n_pending] = combined_src[p - combined];
                        st->pending[st->n_pending++] = *p++;
                    }
                    break;
                }
                if (hp < end && *hp == ' ') {
                    CLOSE_ACTIVE_BG();
                    if (st->raw) {
                        while (p < sp) {
                            char ws = *p++;
                            fputc(ws, st->out);
                            st->col++;
                        }
                        st->is_heading = 1;
                        fputs(pal.heading_style, st->out);
                        int hlen = (int)((hp + 1) - p);
                        fwrite(p, 1, (size_t)hlen, st->out);
                        st->col += hlen;
                        st->at_line_start = 0;
                        p = hp + 1;
                        continue;
                    }
                    if (sp > p) {
                        md_tail_record_step(st, p, combined_src + (p - combined), (int)(sp - p));
                    }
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
            memcpy(st->pending_src + st->n_pending, combined_src + ((end - utf8_trail) - combined), (size_t)utf8_trail);
            st->n_pending += utf8_trail;
            end -= utf8_trail;
            if (p >= end) break;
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
                emit_on_text(st, plain_start, plain_src, (int)(p - plain_start));
                md_tail_record_step(st, plain_start, plain_src, (int)(p - plain_start));
                continue;
            }
            if (*p == '\n' && st->math_delimiter == 1) st->math_delimiter = 0;
            if (st->math_delimiter && *p != '\n') goto emit_character;
        }

        /* Defer incomplete tokens at very end of chunk */
        if (p == end - 1 && (*p == '*' || *p == '_' || *p == '`' || *p == '<')) {
            st->pending_src[st->n_pending] = combined_src[p - combined];
            st->pending[st->n_pending++] = *p;
            p++;
            break;
        }
        if (p == end - 2 && (*p == '<' || (*p == '`' && p[1] == '`'))) {
            st->pending[0] = p[0];
            st->pending[1] = p[1];
            st->pending_src[0] = combined_src[p - combined];
            st->pending_src[1] = combined_src[p - combined + 1];
            st->n_pending = 2;
            p += 2;
            break;
        }

        /* Code block start: ``` */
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
                if (st->display_spec) {
                    for (int k = 0; k < fence_len; k++) {
                        spec_src_t cs = (spec_src_t)combined_src[(p - combined) + k];
                        streamer_update_code_spec_bg(st->out, cs, &active_bg,
                                                     st->is_light, st->in_think, pal.code_style);
                        fputc(p[k], st->out);
                        if ((p[k] & 0xc0) != 0x80) st->col++;
                    }
                    active_bg = SPEC_SRC_NONE;
                } else {
                    fwrite(p, 1, (size_t)fence_len, st->out);
                    for (int k = 0; k < fence_len; k++) {
                        if ((p[k] & 0xc0) != 0x80) st->col++;
                    }
                }
                fputs("\033[22m", st->out);
                fputs(pal.code_reset, st->out);
                streamer_newline(st);
                p = nl + 1;
                st->in_code_block = 1;
                st->code_line_start = 1;
                st->is_first_code_line = 0;
                emit_on_text(st, plain_start, plain_src, (int)(p - plain_start));
                continue;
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
            st->is_first_code_line = 0;
            if (st->code_lang[0]) {
                fputs(pal.code_style, st->out);
                fprintf(st->out, "\033[2m %s \033[22m", st->code_lang);
                st->col = (int)strlen(st->code_lang) + 2;
                fputs("\033[K", st->out);
                fputs(pal.code_reset, st->out);
                streamer_newline(st);
                st->code_line_start = 1;
            }
            emit_on_text(st, plain_start, plain_src, (int)(p - plain_start));
            md_tail_record_step(st, plain_start, plain_src, (int)(p - plain_start));
            continue;
        }

        /* Code block end: ``` */
        if (st->in_code_block && !strncmp(p, "```", 3)) {
            if (st->raw) {
                const char *nl = memchr(p + 3, '\n', (size_t)(end - (p + 3)));
                int has_nl = (nl != NULL);
                const char *fence_end = has_nl ? nl : end;
                int fence_len = (int)(fence_end - p);
                if (st->code_line_start) {
                    fputs(pal.code_style, st->out);
                    st->code_line_start = 0;
                }
                fputs("\033[2m", st->out);
                if (st->display_spec) {
                    for (int k = 0; k < fence_len; k++) {
                        spec_src_t cs = (spec_src_t)combined_src[(p - combined) + k];
                        streamer_update_code_spec_bg(st->out, cs, &active_bg,
                                                     st->is_light, st->in_think, pal.code_style);
                        fputc(p[k], st->out);
                        if ((p[k] & 0xc0) != 0x80) st->col++;
                    }
                    active_bg = SPEC_SRC_NONE;
                } else {
                    fwrite(p, 1, (size_t)fence_len, st->out);
                    for (int k = 0; k < fence_len; k++) {
                        if ((p[k] & 0xc0) != 0x80) st->col++;
                    }
                }
                fputs("\033[22m", st->out);
                fputs(pal.code_reset, st->out);
                st->in_code_block = 0;
                st->code_line_start = 0;
                st->is_first_code_line = 0;
                st->code_lang[0] = 0;
                p = fence_end;
                if (has_nl) {
                    p++;
                    streamer_newline(st);
                } else {
                    st->at_line_start = 0;
                    streamer_reapply_styles(st);
                }
                emit_on_text(st, plain_start, plain_src, (int)(p - plain_start));
                continue;
            }
            p += 3;
            while (p < end && *p != '\n') p++;
            if (p < end && *p == '\n') p++;

            /* If there was a partially written line without newline */
            if (st->col > 0) {
                if (st->code_line_start || active_bg != SPEC_SRC_NONE) {
                    fputs(pal.code_style, st->out);
                    active_bg = SPEC_SRC_NONE;
                }
                fputs("\033[K", st->out);
                fputs(pal.code_reset, st->out);
                streamer_newline(st);
            } else {
                CLOSE_ACTIVE_BG();
            }

            st->in_code_block = 0;
            st->code_line_start = 0;
            st->is_first_code_line = 0;
            st->code_lang[0] = 0;
            emit_on_text(st, plain_start, plain_src, (int)(p - plain_start));
            md_tail_record_step(st, plain_start, plain_src, (int)(p - plain_start));
            continue;
        }

        /* Inline code toggle: ` */
        if (*p == '`' && !st->in_code_block) {
            if (!st->in_inline_code) {
                CLOSE_ACTIVE_BG();
            } else {
                active_bg = SPEC_SRC_NONE;
            }
            st->in_inline_code = !st->in_inline_code;
            if (st->raw) {
                if (st->in_inline_code) fputs(pal.code_style, st->out);
                if (st->display_spec) {
                    spec_src_t cs = (spec_src_t)combined_src[p - combined];
                    streamer_update_code_spec_bg(st->out, cs, &active_bg,
                                                 st->is_light, st->in_think, pal.code_style);
                }
                fputc('`', st->out);
                st->col++;
                st->at_line_start = 0;
                if (!st->in_inline_code) {
                    active_bg = SPEC_SRC_NONE;
                    fputs(pal.code_reset, st->out);
                    streamer_reapply_styles(st);
                }
                p++;
                emit_on_text(st, plain_start, plain_src, (int)(p - plain_start));
                continue;
            }
            p++;
            if (st->in_inline_code) {
                fputs(pal.code_style, st->out);
            } else {
                fputs(pal.code_reset, st->out);
                streamer_reapply_styles(st);
            }
            emit_on_text(st, plain_start, plain_src, (int)(p - plain_start));
            md_tail_record_step(st, plain_start, plain_src, (int)(p - plain_start));
            continue;
        }

        /* Inside code block */
        if (st->in_code_block) {
            if (st->code_line_start) {
                fputs(pal.code_style, st->out);
                if (!st->raw) st->col = 0;
                st->code_line_start = 0;
                active_bg = SPEC_SRC_NONE;
            }
            char c = *p;
            if (c == '\n') {
                p++;
                if (active_bg != SPEC_SRC_NONE) {
                    fputs(pal.code_style, st->out);
                    active_bg = SPEC_SRC_NONE;
                }
                if (!st->raw) fputs("\033[K", st->out);
                fputs(pal.code_reset, st->out);
                streamer_newline(st);
                st->code_line_start = 1;
                st->at_line_start = 1;
            } else {
                if (!st->raw && st->col >= st->cols - 1) {
                    if (active_bg != SPEC_SRC_NONE) {
                        fputs(pal.code_style, st->out);
                        active_bg = SPEC_SRC_NONE;
                    }
                    fputs("\033[K", st->out);
                    fputs(pal.code_reset, st->out);
                    streamer_newline(st);
                    fputs(pal.code_style, st->out);
                    st->col = 0;
                    st->is_first_code_line = 0;
                }
                spec_src_t cs = st->display_spec ? (spec_src_t)combined_src[p - combined] : SPEC_SRC_NONE;
                streamer_update_code_spec_bg(st->out, cs, &active_bg,
                                             st->is_light, st->in_think, pal.code_style);
                p++;
                fputc(c, st->out);
                if ((c & 0xc0) != 0x80) st->col++;
                st->at_line_start = 0;
            }
            emit_on_text(st, plain_start, plain_src, (int)(p - plain_start));
            md_tail_record_step(st, plain_start, plain_src, (int)(p - plain_start));
            continue;
        }

        /* Inside inline code */
        if (st->in_inline_code) {
            char c = *p;
            if (c == '\n') {
                p++;
                active_bg = SPEC_SRC_NONE;
                fputs(pal.code_reset, st->out);
                streamer_newline(st);
            } else {
                if (!st->raw && st->col >= st->cols - 2) {
                    active_bg = SPEC_SRC_NONE;
                    fputs(pal.code_reset, st->out);
                    streamer_newline(st);
                    fputs(pal.code_style, st->out);
                }
                spec_src_t cs = st->display_spec ? (spec_src_t)combined_src[p - combined] : SPEC_SRC_NONE;
                streamer_update_code_spec_bg(st->out, cs, &active_bg,
                                             st->is_light, st->in_think, pal.code_style);
                p++;
                fputc(c, st->out);
                if ((c & 0xc0) != 0x80) st->col++;
                st->at_line_start = 0;
            }
            emit_on_text(st, plain_start, plain_src, (int)(p - plain_start));
            md_tail_record_step(st, plain_start, plain_src, (int)(p - plain_start));
            continue;
        }

        /* Bold: ** */
        if (!strncmp(p, "**", 2)) {
            st->is_bold = !st->is_bold;
            if (st->raw) {
                if (st->is_bold) fputs(pal.bold_style, st->out);
                if (st->display_spec && !st->is_heading) {
                    streamer_emit_raw_with_spec_bg(st, "**", combined_src + (p - combined), 2, st->in_think);
                } else {
                    fwrite("**", 1, 2, st->out);
                }
                st->col += 2;
                st->at_line_start = 0;
                if (!st->is_bold) {
                    CLOSE_ACTIVE_BG();
                    fputs(pal.bold_reset, st->out);
                    streamer_reapply_styles(st);
                }
                p += 2;
                emit_on_text(st, plain_start, plain_src, (int)(p - plain_start));
                continue;
            }
            p += 2;
            if (st->is_bold) fputs(pal.bold_style, st->out);
            else {
                CLOSE_ACTIVE_BG();
                fputs(pal.bold_reset, st->out);
                streamer_reapply_styles(st);
            }
            emit_on_text(st, plain_start, plain_src, (int)(p - plain_start));
            md_tail_record_step(st, plain_start, plain_src, (int)(p - plain_start));
            continue;
        }

        /* Bullet at line start: * item */
        if (!st->raw && st->at_line_start && (end - p >= 2) && p[0] == '*' && p[1] == ' ') {
            if (st->display_spec && !st->is_heading) {
                spec_src_t cs = (spec_src_t)combined_src[p - combined];
                if (cs != active_bg) {
                    CLOSE_ACTIVE_BG();
                    if (cs != SPEC_SRC_NONE) {
                        fputs(streamer_spec_bg(cs, st->is_light, st->in_think), st->out);
                        active_bg = cs;
                    }
                }
            }
            p += 2;
            fputs("  • ", st->out);
            st->col += 4;
            st->at_line_start = 0;
            emit_on_text(st, plain_start, plain_src, (int)(p - plain_start));
            md_tail_record_step(st, plain_start, plain_src, (int)(p - plain_start));
            continue;
        }

        /* Italic: * or _ (avoid matching inside snake_case identifiers or raw '* item' bullets) */
        if (!(st->raw && st->at_line_start && (end - p >= 2) && p[0] == '*' && p[1] == ' ') &&
            (*p == '*' || (*p == '_' && !(p > combined && isalnum((unsigned char)*(p - 1)) && p + 1 < end && isalnum((unsigned char)*(p + 1)))))) {
            st->is_italic = !st->is_italic;
            if (st->raw) {
                char ic = *p;
                if (st->is_italic) fputs(pal.italic_style, st->out);
                if (st->display_spec && !st->is_heading) {
                    streamer_emit_raw_with_spec_bg(st, &ic, combined_src + (p - combined), 1, st->in_think);
                } else {
                    fputc(ic, st->out);
                }
                st->col++;
                st->at_line_start = 0;
                if (!st->is_italic) fputs(pal.italic_reset, st->out);
                p++;
                emit_on_text(st, plain_start, plain_src, (int)(p - plain_start));
                continue;
            }
            p++;
            if (st->is_italic) fputs(pal.italic_style, st->out);
            else fputs(pal.italic_reset, st->out);
            emit_on_text(st, plain_start, plain_src, (int)(p - plain_start));
            md_tail_record_step(st, plain_start, plain_src, (int)(p - plain_start));
            continue;
        }

        /* Word soft-wrapping on whitespace (disabled in --raw mode for 1-to-1 verbatim fidelity) */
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
                emit_on_text(st, plain_start, plain_src, (int)(p - plain_start));
                md_tail_record_step(st, plain_start, plain_src, (int)(p - plain_start));
                continue;
            }
        }

        /* Explicit newline */
        if (*p == '\n') {
            CLOSE_ACTIVE_BG();
            p++;
            if (st->is_heading) {
                if (st->raw) fputs(pal.heading_reset, st->out);
                else fputs(" " HEADING_RESET, st->out);
                st->is_heading = 0;
            }
            streamer_newline(st);
            emit_on_text(st, plain_start, plain_src, (int)(p - plain_start));
            md_tail_record_step(st, plain_start, plain_src, (int)(p - plain_start));
            continue;
        }

        emit_character:
        /* Character output */
        if (st->display_spec && !st->is_heading) {
            spec_src_t cs = (spec_src_t)combined_src[p - combined];
            if (cs != active_bg) {
                CLOSE_ACTIVE_BG();
                if (cs != SPEC_SRC_NONE) {
                    fputs(streamer_spec_bg(cs, st->is_light, st->in_think), st->out);
                    active_bg = cs;
                }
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
        emit_on_text(st, plain_start, plain_src, (int)(p - plain_start));
        md_tail_record_step(st, plain_start, plain_src, (int)(p - plain_start));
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
    }
}

void streamer_write(chat_streamer *st, const char *raw_buf, int raw_len) {
    streamer_write_ex(st, raw_buf, raw_len, SPEC_SRC_NONE);
}

static const char *raw_tool_fg_for_state(const raw_tool_state *rt) {
    if (rt->in_tag) {
        return rt->in_func_name ? "\033[1;36m" : "\033[36m";
    }
    if (rt->in_param_val) {
        return (rt->is_rewind_func && rt->is_note_param) ? "\033[35m" : "\033[32m";
    }
    return "\033[39;22m";
}

void streamer_write_raw_tool(chat_streamer *st, const char *s, int len, spec_src_t src) {
    if (!st || !s || len <= 0) return;
    if (!st->tty) {
        for (int i = 0; i < len; i++) {
            unsigned char c = (unsigned char)s[i];
            if (c == '\n') {
                if (st->lt) line_tracker_push(st->lt, st->col);
                st->total_lines++;
                st->conv_lines++;
                st->col = 0;
                st->at_line_start = 1;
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
    streamer_move_back_up(st->out, st->col, st->cols);
    fputs("\033[0m", st->out);

    raw_tool_state *rt = &st->raw_tool;
    const char *cur_fg = NULL;
    int bg_on = 0;

    for (int i = 0; i < len; i++) {
        char ch = s[i];
        if (ch == '\n') {
            fputs("\033[0m\r\n\033[2K", st->out);
            if (st->lt) line_tracker_push(st->lt, st->col);
            st->total_lines++;
            st->conv_lines++;
            st->col = 0;
            st->at_line_start = 1;
            cur_fg = NULL;
            bg_on = 0;
            continue;
        }

        const char *want_fg = NULL;
        int close_tag_after = 0;
        if (!rt->in_tag) {
            if (ch == '<') {
                rt->in_tag = 1;
                rt->in_func_name = 0;
                rt->in_param_name = 0;
                rt->tag_len = 0;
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
                    rt->in_func_name = 1;
                    rt->tag_len = 0;
                } else if (rt->tag_len == 9 && memcmp(rt->tag_buf, "parameter", 9) == 0) {
                    rt->in_param_name = 1;
                    rt->tag_len = 0;
                } else if (rt->tag_len < (int)sizeof(rt->tag_buf) - 1) {
                    rt->tag_buf[rt->tag_len++] = ch;
                }
            } else {
                if (rt->tag_len < (int)sizeof(rt->tag_buf) - 1) {
                    rt->tag_buf[rt->tag_len++] = ch;
                }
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
            st->col = 0;
            wrapped = 1;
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
                rt->in_param_val = 0;
                rt->is_note_param = 0;
            } else if ((rt->tag_len >= 9 && memcmp(rt->tag_buf, "/function", 9) == 0) ||
                       (rt->tag_len >= 10 && memcmp(rt->tag_buf, "/tool_call", 10) == 0)) {
                rt->is_rewind_func = 0;
                rt->is_note_param = 0;
                rt->in_param_val = 0;
            }
            rt->in_tag = 0;
            rt->in_func_name = 0;
            rt->in_param_name = 0;
            rt->tag_len = 0;
        }
    }

    fputs("\033[0m", st->out);
    streamer_reapply_styles(st);
    streamer_sync_end(st);
}

