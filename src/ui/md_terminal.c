#include "streamer_int.h"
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
            { 0, "", HEADING_STYLE, HEADING_RESET, HEADING_CODE_DARK, CODE_STYLE_DARK,  CODE_RESET, "\033[1m", "\033[22m", "\033[3m", "\033[23m" },
            { 0, "", HEADING_STYLE, HEADING_RESET, HEADING_CODE_LIGHT, CODE_STYLE_LIGHT, CODE_RESET, "\033[1m", "\033[22m", "\033[3m", "\033[23m" },
        },
        {
            { 1, "\033[2m", "\033[2;1;38;2;230;230;230;48;2;45;75;130m", "\033[22;39;49;2m",
              "\033[2;1;48;2;60;82;122;38;2;220;220;220m",
              "\033[2;48;2;40;44;52;38;2;190;190;190m", "\033[49;39;2m", "\033[1m", "\033[22;2m", "\033[3m", "\033[23;2m" },
            { 1, "\033[2m", "\033[2;1;38;2;230;230;230;48;2;45;75;130m", "\033[22;39;49;2m",
              "\033[2;1;48;2;78;104;148;38;2;240;240;240m",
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
    if (st->in_inline_code || st->in_code_block)
        fputs(st->is_heading ? pal.heading_code_style : pal.code_style, st->out);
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
    if (st->lines) line_tracker_push(st->lines, st->col);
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
            double wt = dt / (dt + 0.25);
            if (wt > w) w = wt;
            if (w < 0.0) w = 0.0;
            if (w > 1.0) w = 1.0;
            eff_tps = 1.0 / ((1.0 - w) / prior_tps + w / measured_tps);
        } else {
            eff_tps = measured_tps;
        }
    } else {
        eff_tps = prior_tps;
    }
    double speed = (cur > 0 && measured_tps > 0.0) ? measured_tps : eff_tps;

    int bar_cur = cur;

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

    const int is_vis = (n_layers < 0);
    const char *tag = is_vis ? "[vis " : "[pp ";
    char suffix[256];
    if (is_vis) {
        snprintf(suffix, sizeof suffix, " %.1fs %d/%d]", dt, cur, total);
    } else {
        snprintf(suffix, sizeof suffix, "%s %s @ %s tok/s | ctx %d/%d%s]",
                 time_part, tok_part, spd_part, ctx_pos, max_ctx, stop_part);
    }

    int bar_width = term_clamp_bar_width(st->cols, tag, suffix, 30);

    double solid_toks = 0.0, chunk_end_toks = 0.0;
    int active_lv = 0;
    if (cur_layer > 0 && n_layers > 0 && chunk_n > 0) {
        solid_toks = (double)chunk_off;
        chunk_end_toks = (double)chunk_off + (double)chunk_n;
        active_lv = (cur_layer * 8) / n_layers;
        if (active_lv < 1) active_lv = 1;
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
    if (bar_width > 0 && active_end_frac > solid_frac && active_end_frac < 1.0 - 1e-9) {
        int sc = (int)(solid_frac * (double)bar_width + 0.5);
        int ec = (int)(active_end_frac * (double)bar_width + 0.5);
        if (sc >= bar_width) sc = bar_width - 1;
        if (ec >= bar_width) ec = bar_width - 1;
        if (ec <= sc) active_end_frac = solid_frac;
    }

    const char *bar_bg = streamer_vbar_bg(st->is_light);
    char bar[256];
    streamer_format_vbar(bar, sizeof bar, bar_width, solid_frac, active_end_frac, active_lv);

    if (st->cols > 1) {
        int tag_len = (int)strlen(tag);
        int max_total = st->cols - 1;
        int cur_total = tag_len + bar_width + utf8_visible_cols(suffix, (int)strlen(suffix));
        if (cur_total > max_total) {
            int max_suf = max_total - tag_len - bar_width;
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
    fprintf(st->out, "\033[0m\r\n\033[2K\033[2m%s%s%s\033[49m%s\033[0m", tag, bar_bg, bar, suffix);
    term_move_back_up(st->out, st->col, st->cols);
    streamer_reapply_styles(st);
    if (is_vis)
        fprintf(st->out, "\033]0;xellm chat [vis %d/%d %.1fs]\007", cur, total, dt);
    else
        fprintf(st->out, "\033]0;xellm chat [pp %d/%d%s | %s tok/s]\007", cur, total, time_part, spd_part);
    streamer_sync_end(st);
    st->t_last_stat = tn;
}

void streamer_draw_pp_progress(chat_streamer *st, int cur, int total, double t0, int ctx_pos, int max_ctx) {
    streamer_draw_pp_progress_ex(st, cur, total, t0, ctx_pos, max_ctx, cur, 0, 0, 0, t0);
}

int streamer_build_live_footer(const chat_streamer *st, int gen, double tn,
                                      char *fbuf, size_t fcap, double *out_tps, int *out_pos) {
    double tps = (tn > st->t_start && gen > 0) ? gen / (tn - st->t_start) : 0.0;
    int pos = (st->get_pos_fn && st->session_ptr) ? st->get_pos_fn(st->session_ptr) : 0;
    streamer_format_footer(fbuf, fcap, st->pp_toks, st->pp_speed, gen, tps,
                           st->spec_accept, st->spec_draft,
                           st->mtp_accept, st->mtp_draft,
                           st->dspark ? "dspark" : "mtp", pos, st->ctx);
    if (st->stopping) {
        size_t flen = strlen(fbuf);
        if (flen > 0 && fbuf[flen - 1] == ']') {
            snprintf(fbuf + flen - 1, fcap - (flen - 1), " | stopping... (Ctrl+C to abort)]");
        }
    }
    int flen = (int)strlen(fbuf);
    if (st->cols > 1 && flen > st->cols - 1) flen = st->cols - 1;
    if (out_tps) *out_tps = tps;
    if (out_pos) *out_pos = pos;
    return flen;
}

void streamer_draw_footer_ex(chat_streamer *st, int gen, int on_cur_line) {
    if (!st->tty) return;
    st->gen = gen;
    if (st->in_think && !st->raw) {
        streamer_render_think(st);
        return;
    }
    double tn = streamer_now(), tps = 0.0;
    int pos = 0;
    char fbuf[320];
    int flen = streamer_build_live_footer(st, gen, tn, fbuf, sizeof fbuf, &tps, &pos);
    streamer_sync_begin(st);
    if (on_cur_line) {
        fprintf(st->out, "\033[0m\r\033[2K\033[2m%.*s\033[0m\r", flen, fbuf);
        int c = term_effective_col(st->col, st->cols);
        if (c > 0) fprintf(st->out, "\033[%dC", c);
    } else {
        if (st->cols > 0 && st->col > 0 && (st->col % st->cols) == 0) {
            fputs("\033[0m\r\n\033[2K", st->out);
            st->col = 0;
            st->at_line_start = 1;
        }
        fprintf(st->out, "\033[0m\r\n\033[2K\033[2m%.*s\033[0m", flen, fbuf);
        term_move_back_up(st->out, st->col, st->cols);
    }
    streamer_reapply_styles(st);
    fprintf(st->out, "\033]0;%s [%.1f tok/s | ctx %d/%d]\007",
            st->title ? st->title : "xellm chat", tps, pos, st->ctx);
    streamer_sync_end(st);
    st->t_last_stat = tn;
}

void streamer_draw_footer(chat_streamer *st, int gen) {
    streamer_draw_footer_ex(st, gen, 0);
}

void streamer_draw_warmup_progress(chat_streamer *st, const uint8_t *pieces, int n_pieces,
                                   size_t done_bytes, size_t total_bytes, int on_cur_line) {
    if (!st || !st->tty) return;
    int pct = 100;
    if (total_bytes > 0) {
        if (done_bytes > total_bytes) done_bytes = total_bytes;
        pct = (int)(((unsigned __int128)done_bytes * 100u + total_bytes / 2u) / total_bytes);
        if (pct < 0) pct = 0;
        if (pct > 100) pct = 100;
    }

    char size_part[64];
    if (total_bytes >= (size_t)1ULL << 30) {
        double d_gib = (double)done_bytes / (1024.0 * 1024.0 * 1024.0);
        double t_gib = (double)total_bytes / (1024.0 * 1024.0 * 1024.0);
        snprintf(size_part, sizeof size_part, "%.1f/%.1f GiB", d_gib, t_gib);
    } else {
        double d_mib = (double)done_bytes / (1024.0 * 1024.0);
        double t_mib = (double)total_bytes / (1024.0 * 1024.0);
        snprintf(size_part, sizeof size_part, "%.1f/%.1f MiB", d_mib, t_mib);
    }

    const char *prefix = "warming weights ";
    char suffix[96];
    snprintf(suffix, sizeof suffix, " %d%% (%s)", pct, size_part);

    int term_cols = st->cols > 0 ? st->cols : streamer_get_terminal_cols();
    int bar_width = term_clamp_bar_width(term_cols, prefix, suffix, 32);

    const char *bar_bg = streamer_vbar_bg(st->is_light);
    char bar[512];
    bar[0] = '\0';
    if (bar_width > 0) {
        streamer_format_piece_bar(bar, sizeof bar, bar_width, pieces, n_pieces, 0);
    }

    streamer_sync_begin(st);
    if (on_cur_line) {
        if (bar_width > 0)
            fprintf(st->out, "\r\033[2K\033[2m%s%s%s\033[49m%s\033[0m", prefix, bar_bg, bar, suffix);
        else
            fprintf(st->out, "\r\033[2K\033[2mwarming weights %d%% (%s)\033[0m", pct, size_part);
        fflush(st->out);
    } else {
        if (bar_width > 0)
            fprintf(st->out, "\033[0m\r\n\033[2K\033[2m%s%s%s\033[49m%s\033[0m", prefix, bar_bg, bar, suffix);
        else
            fprintf(st->out, "\033[0m\r\n\033[2K\033[2mwarming weights %d%% (%s)\033[0m", pct, size_part);
        term_move_back_up(st->out, st->col, st->cols);
        streamer_reapply_styles(st);
    }
    streamer_sync_end(st);
    st->t_last_stat = streamer_now();
}
