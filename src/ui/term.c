#include "term.h"
#include "sbuf.h"
#include <poll.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/ioctl.h>
#include <termios.h>
#include <time.h>
#include <unistd.h>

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

static int g_light_theme_cached = -1;

static int tty_probe_seq(const char *seq, int seq_len, char *resp, size_t cap, char term_c, int alt_bel) {
    if (!isatty(STDIN_FILENO) || !isatty(STDOUT_FILENO) || cap < 2) return 0;
    struct termios oldt, raw;
    if (tcgetattr(STDIN_FILENO, &oldt) != 0) return 0;
    raw = oldt;
    raw.c_lflag &= ~(ICANON | ECHO);
    raw.c_cc[VMIN] = 0;
    raw.c_cc[VTIME] = 0;
    if (tcsetattr(STDIN_FILENO, TCSANOW, &raw) != 0) return 0;
    ssize_t w = write(STDOUT_FILENO, seq, (size_t)seq_len);
    (void)w;
    int rlen = 0;
    resp[0] = 0;
    struct pollfd pfd = { .fd = STDIN_FILENO, .events = POLLIN, .revents = 0 };
    while (rlen < (int)cap - 1) {
        if (poll(&pfd, 1, 30) <= 0 || !(pfd.revents & POLLIN)) break;
        ssize_t k = read(STDIN_FILENO, resp + rlen, cap - 1 - (size_t)rlen);
        if (k <= 0) break;
        rlen += (int)k;
        resp[rlen] = 0;
        if (strchr(resp, term_c) || (alt_bel && resp[rlen - 1] == '\a')) break;
    }
    tcsetattr(STDIN_FILENO, TCSANOW, &oldt);
    return rlen;
}

static int probe_light_theme(void) {
    char resp[64];
    if (tty_probe_seq("\033]11;?\033\\", 8, resp, sizeof resp, '\\', 1) > 0) {
        const char *rgb = strstr(resp, "rgb:");
        unsigned int r = 0, g = 0, b = 0;
        if (rgb && sscanf(rgb + 4, "%x/%x/%x", &r, &g, &b) == 3) {
            if (r > 255 || g > 255 || b > 255) { r >>= 8; g >>= 8; b >>= 8; }
            return ((int)(299 * r + 587 * g + 114 * b) / 1000 >= 128);
        }
    }
    const char *cfg = getenv("COLORFGBG");
    if (cfg) {
        const char *semi = strrchr(cfg, ';');
        if (semi) {
            int bg = atoi(semi + 1);
            if (bg == 7 || bg == 15) return 1;
            if (bg >= 0 && bg <= 8)  return 0;
        }
    }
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

    const char *env = getenv("XELLM_SYNC_OUTPUT");
    if (env && *env) {
        if (!strcmp(env, "0") || !strcasecmp(env, "false") || !strcasecmp(env, "off") || !strcasecmp(env, "no")) return (cached = 0);
        if (!strcmp(env, "1") || !strcasecmp(env, "true")  || !strcasecmp(env, "on")  || !strcasecmp(env, "yes")) return (cached = 1);
    }

    const char *term = getenv("TERM");
    if (!term || !*term || !strcmp(term, "dumb")) return (cached = 0);

    char resp[128];
    if (tty_probe_seq("\033[?2026$p\033[c", 12, resp, sizeof resp, 'c', 0) > 0) {
        const char *rpm = strstr(resp, "\033[?2026;");
        if (rpm) {
            int ps = atoi(rpm + 8);
            return (cached = (ps == 1 || ps == 2 || ps == 3) ? 1 : 0);
        }
    }

    static const char *const sync_envs[] = {
        "KITTY_WINDOW_ID", "GHOSTTY_RESOURCES_DIR", "WEZTERM_EXECUTABLE", "ALACRITTY_LOG",
        "ALACRITTY_SOCKET", "WT_SESSION", "ITERM_SESSION_ID", "VTE_VERSION", "KONSOLE_VERSION", "TMUX"
    };
    static const char *const sync_terms[] = {
        "kitty", "ghostty", "wezterm", "foot", "alacritty", "contour",
        "mintty", "xterm-256color", "tmux", "screen"
    };
    for (size_t i = 0; i < sizeof sync_envs / sizeof sync_envs[0]; i++) {
        if (getenv(sync_envs[i])) return (cached = 1);
    }
    for (size_t i = 0; i < sizeof sync_terms / sizeof sync_terms[0]; i++) {
        if (strstr(term, sync_terms[i])) return (cached = 1);
    }
    return (cached = 0);
}

int *streamer_global_sync_depth(void) {
    static int depth = 0;
    return &depth;
}

void term_sync_begin(FILE *out, int sync_enabled) {
    if (!out || !sync_enabled) return;
    int *d = streamer_global_sync_depth();
    if ((*d)++ == 0) fputs(SYNC_BEGIN_SEQ, out);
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

void streamer_clear_lines(FILE *out, int lines_up, int clear_cur_line, int always_erase_below) {
    if (!out) return;
    if (clear_cur_line) fputs("\r\033[2K", out);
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
        fputs("\033[H\033[2J\033[3J", out);
        return;
    }
    fputs("\r\033[2K", out);
    if (lines_up > 0) fprintf(out, "\033[%dA\r\033[J", lines_up);
    else fputs("\r\033[J", out);
}

int term_effective_col(int col, int cols) {
    if (cols <= 0) return col > 0 ? col : 0;
    int c = col % cols;
    if (c == 0 && col > 0) c = cols - 1;
    return c;
}

void term_move_back_up(FILE *out, int col, int cols) {
    int c = term_effective_col(col, cols);
    fputs("\033[A\r", out);
    if (c > 0) fprintf(out, "\033[%dC", c);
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
    if (bar_width <= 0) { out[0] = 0; return; }
    if (solid_frac < 0.0) solid_frac = 0.0;
    if (solid_frac > 1.0) solid_frac = 1.0;
    if (active_end_frac < solid_frac) active_end_frac = solid_frac;
    if (active_end_frac > 1.0) active_end_frac = 1.0;
    if (active_lv < 0) active_lv = 0;
    if (active_lv > 8) active_lv = 8;

    int solid_cols = (int)(solid_frac * (double)bar_width + 0.5);
    if (solid_cols > bar_width) solid_cols = bar_width;
    if (solid_cols < 0) solid_cols = 0;
    if (solid_frac < 1.0 - 1e-9 && solid_cols >= bar_width && bar_width > 0)
        solid_cols = bar_width - 1;

    int total_cols = solid_cols;
    if (active_end_frac > solid_frac) {
        int max_cols = (active_end_frac < 1.0 - 1e-9 && bar_width > 0) ? (bar_width - 1) : bar_width;
        total_cols = (int)(active_end_frac * (double)bar_width + 0.5);
        if (total_cols <= solid_cols && solid_cols < max_cols) total_cols = solid_cols + 1;
        if (total_cols > max_cols) total_cols = max_cols;
        if (total_cols < solid_cols) total_cols = solid_cols;
    }
    int active_cols = total_cols - solid_cols;
    int rem_cols = bar_width - total_cols;

    static const char *const vbars[9] = {
        " ",
        "\xe2\x96\x81", "\xe2\x96\x82", "\xe2\x96\x83", "\xe2\x96\x84",
        "\xe2\x96\x85", "\xe2\x96\x86", "\xe2\x96\x87", "\xe2\x96\x88",
    };

    int bpos = 0;
    bar_append_glyph(out, &bpos, (int)cap, "\xe2\x96\x88", solid_cols);
    bar_append_glyph(out, &bpos, (int)cap, vbars[active_lv], active_cols);
    bar_append_glyph(out, &bpos, (int)cap, " ", rem_cols);
    out[bpos] = 0;
}

void streamer_format_vbar_smooth(char *out, size_t cap, int bar_width, double frac) {
    if (!out || cap == 0) return;
    if (bar_width <= 0) { out[0] = 0; return; }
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

static void piece_bar_append(char *out, size_t *pos, size_t cap, const char *s) {
    size_t slen = strlen(s);
    if (*pos + slen >= cap) return;
    memcpy(out + *pos, s, slen);
    *pos += slen;
}

void streamer_format_piece_bar(char *out, size_t cap, int bar_width,
                               const uint8_t *pieces, int n_pieces, int use_ansi) {
    (void)use_ansi;
    if (!out || cap == 0) return;
    out[0] = '\0';
    if (bar_width <= 0) return;

    size_t pos = 0;
    for (int c = 0; c < bar_width; c++) {
        int val = 0;
        if (pieces && n_pieces > 0) {
            int p0 = (c * n_pieces) / bar_width;
            int p1 = ((c + 1) * n_pieces) / bar_width;
            if (p1 <= p0) p1 = p0 + 1;
            if (p1 > n_pieces) p1 = n_pieces;
            int sum = 0;
            for (int p = p0; p < p1; p++) sum += pieces[p];
            int cnt = p1 - p0;
            val = (cnt > 0) ? ((sum + cnt / 2) / cnt) : 0;
        }
        const char *glyph;
        if (val >= 100)     glyph = "\xe2\x96\x88"; /* █ (100% resident) */
        else if (val >= 66) glyph = "\xe2\x96\x93"; /* ▓ (66-99%)        */
        else if (val >= 33) glyph = "\xe2\x96\x92"; /* ▒ (33-65%)        */
        else if (val >= 15) glyph = "\xe2\x96\x91"; /* ░ (15-32%)        */
        else                glyph = " ";            /* empty (<15%)      */

        size_t need = strlen(glyph) + 1u;
        if (pos + need > cap) break;
        piece_bar_append(out, &pos, cap, glyph);
    }
    out[pos] = '\0';
}

int term_clamp_bar_width(int term_cols, const char *prefix, const char *suffix, int want_width) {
    int bar_width = want_width;
    if (term_cols > 0) {
        int prefix_cols = prefix ? utf8_visible_cols(prefix, (int)strlen(prefix)) : 0;
        int suf_cols = suffix ? utf8_visible_cols(suffix, (int)strlen(suffix)) : 0;
        int avail = term_cols - prefix_cols - suf_cols - 1;
        if (avail < bar_width) bar_width = (avail > 0) ? avail : 0;
    }
    return bar_width;
}

void streamer_format_footer(char *buf, size_t cap, int pp_toks, double pp_speed,
                            int gen, double tg_speed, int spec_accept, int spec_draft,
                            int mtp_accept, int mtp_draft, const char *spec_label,
                            int ctx_pos, int max_ctx) {
    char ngram_part[64] = { 0 };
    char mtp_part[64] = { 0 };
    if (spec_draft > 0) {
        double pct = (100.0 * spec_accept) / spec_draft;
        snprintf(ngram_part, sizeof ngram_part, " | ngram %d/%d (%.1f%%)", spec_accept, spec_draft, pct);
    }
    if (mtp_draft > 0) {
        const char *lbl = (spec_label && *spec_label) ? spec_label : "mtp";
        double pct = (100.0 * mtp_accept) / mtp_draft;
        snprintf(mtp_part, sizeof mtp_part, " | %s %d/%d (%.1f%%)", lbl, mtp_accept, mtp_draft, pct);
    }
    snprintf(buf, cap, "[pp %d @ %.1f tok/s | tg %d @ %.1f tok/s%s%s | ctx %d/%d]",
             pp_toks, pp_speed, gen, tg_speed, ngram_part, mtp_part, ctx_pos, max_ctx);
}

int utf8_char_len(unsigned char c) {
    return xellm_utf8_char_len(c);
}

int utf8_skip_chars(const char *p, int len, int n_chars) {
    int off = 0;
    for (int i = 0; i < n_chars && off < len; i++) {
        int clen = utf8_char_len((unsigned char)p[off]);
        if (off + clen > len) { off = len; break; }
        off += clen;
    }
    return off;
}

int utf8_skip_ansi_seq(const char *s, int i, int len) {
    int j = i + 1;
    if (j < len && s[j] == '[') {
        j++;
        while (j < len && ((unsigned char)s[j] < 0x40 || (unsigned char)s[j] > 0x7e)) j++;
        if (j < len) j++;
    } else if (j < len && s[j] == ']') {
        j++;
        while (j < len && s[j] != '\007') {
            if (s[j] == '\033' && j + 1 < len && s[j + 1] == '\\') { j += 2; break; }
            j++;
        }
        if (j < len && s[j] == '\007') j++;
    } else if (j < len) {
        j++;
    }
    return j;
}

int utf8_visible_cols(const char *s, int len) {
    if (!s || len <= 0) return 0;
    int cols = 0;
    for (int i = 0; i < len; ) {
        unsigned char c = (unsigned char)s[i];
        if (c == '\033') {
            i = utf8_skip_ansi_seq(s, i, len);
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

void chat_load_bar_init(chat_load_bar *lb, const char *model_path, FILE *out, const char *title, int enabled) {
    if (!lb) return;
    memset(lb, 0, sizeof *lb);
    lb->out = out;
    lb->title = title;
    lb->enabled = enabled ? 1 : 0;
    lb->last_pct = -1;
    lb->t0 = streamer_now();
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
    double tn = streamer_now();
    int stage_changed = (strncmp(lb->last_label, lbl, 12) != 0);
    if (pct != 100 && !stage_changed && lb->t_last > 0.0 && (tn - lb->t_last) < 0.04) return;

    double elapsed = tn - lb->t0;
    char prefix[160], suffix[160];
    snprintf(prefix, sizeof prefix, "[loading %s ", lb->model_name);
    snprintf(suffix, sizeof suffix, " %3d%%  %s  %.1fs]", pct, lbl, elapsed);
    struct winsize ws = {0};
    ioctl(fileno(lb->out), TIOCGWINSZ, &ws);
    int term_cols = ws.ws_col > 0 ? ws.ws_col : 80;
    int bar_width = term_clamp_bar_width(term_cols, prefix, suffix, 20);

    char bar[128];
    if (bar_width <= 0) {
        bar[0] = 0;
    } else if (span_pct > 0.0 && total_steps > 0 && (base_pct + span_pct * step_frac) / 100.0 >= lb->last_frac - 1e-9) {
        double active_end = base_pct + span_pct;
        if (active_end > 100.0) active_end = 100.0;
        int lv = (cur_step * 8) / total_steps;
        streamer_format_vbar(bar, sizeof bar, bar_width, base_pct / 100.0, active_end / 100.0, lv);
    } else {
        streamer_format_vbar_smooth(bar, sizeof bar, bar_width, cur_frac);
    }
    const char *bar_bg = streamer_vbar_bg(streamer_detect_light_theme());

    fprintf(lb->out, "\r\033[2K\033[2m%s%s%s\033[49m%s\033[0m"
                    "\033]0;%s [loading %d%%]\007",
            prefix, bar_bg, bar, suffix, lb->title, pct);
    fflush(lb->out);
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
    if (lb->last_pct >= 0) fprintf(lb->out, "\r\033[2K\033]0;%s\007", lb->title);
    fflush(lb->out);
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
    } else if (!strcmp(stage, "gpu weights")) {      /* comes after the model is open, while the engine is created */
        chat_load_bar_update_ex(lb, 70.0 + frac * 5.0, 0.0, 0, 0, "loading weights to the GPU");
    } else if (!strcmp(stage, "alloc")) {
        char lbl[64];
        if (total > 1) snprintf(lbl, sizeof lbl, "allocating slabs %zu/%zu", cur, total);
        else           snprintf(lbl, sizeof lbl, "allocating slabs");
        chat_load_bar_update_ex(lb, 6.0 + frac * 6.0, 0.0, 0, 0, lbl);
    } else if (!strcmp(stage, "repack")) {
        char lbl[64];
        if (total > 1) snprintf(lbl, sizeof lbl, "repacking weights %zu/%zu", cur, total);
        else           snprintf(lbl, sizeof lbl, "repacking weights");
        chat_load_bar_update_ex(lb, 12.0 + frac * 36.0, 0.0, 0, 0, lbl);
    } else if (!strcmp(stage, "alloc_exps")) {
        char lbl[64];
        if (total > 1) snprintf(lbl, sizeof lbl, "allocating experts %zu/%zu", cur, total);
        else           snprintf(lbl, sizeof lbl, "allocating experts");
        chat_load_bar_update_ex(lb, 48.0 + frac * 2.0, 0.0, 0, 0, lbl);
    } else if (!strcmp(stage, "repack_exps")) {
        char lbl[64];
        if (total > 1) snprintf(lbl, sizeof lbl, "repacking experts %zu/%zu", cur, total);
        else           snprintf(lbl, sizeof lbl, "repacking experts");
        chat_load_bar_update_ex(lb, 50.0 + frac * 12.0, 0.0, 0, 0, lbl);
    } else if (!strcmp(stage, "vectors")) {
        char lbl[64];
        if (total > 1) snprintf(lbl, sizeof lbl, "copying vectors %zu/%zu", cur, total);
        else           snprintf(lbl, sizeof lbl, "copying vectors");
        chat_load_bar_update_ex(lb, 62.0 + frac * 3.0, 0.0, 0, 0, lbl);
    }
}

const char *term_shorten_home(const char *path, char *buf, size_t cap) {
    if (!path || !buf || cap == 0) return path ? path : "";
    const char *home = getenv("HOME");
    if (home && home[0] == '/' && home[1] != '\0') {
        size_t hlen = strlen(home);
        while (hlen > 1 && home[hlen - 1] == '/') hlen--;
        if (!strncmp(path, home, hlen) && (path[hlen] == '\0' || path[hlen] == '/')) {
            snprintf(buf, cap, "~%s", path + hlen);
            return buf;
        }
    }
    snprintf(buf, cap, "%s", path);
    return buf;
}
