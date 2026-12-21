#include "streamer_int.h"
#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
        if (*p == '`') {
            if (!in_code && active_bg != SPEC_SRC_NONE) fputs("\033[49m", out);
            active_bg = SPEC_SRC_NONE;
            p++;
            in_code = !in_code;
            if (in_code) fputs(in_heading ? pal->heading_code_style : pal->code_style, out);
            else if (in_heading) fputs(pal->heading_style, out);
            else fputs(pal->code_reset, out);
            continue;
        }
        if (in_code) {
            if (src && !in_heading)
                streamer_update_code_spec_bg(out, (spec_src_t)src[p - orig_p], &active_bg, is_light, pal->is_dim, pal->code_style);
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

typedef struct {
    chat_streamer   *st;
    const char      *combined;
    const char      *end;
    const uint8_t   *combined_src;
    const char      *p;
    spec_src_t       active_bg;
    markdown_palette pal;
} md_chunk_ctx;

static void md_close_active_bg(md_chunk_ctx *mc) {
    if (mc->active_bg != SPEC_SRC_NONE) {
        fputs("\033[49m", mc->st->out);
        mc->active_bg = SPEC_SRC_NONE;
    }
}

static void md_step_done(md_chunk_ctx *mc, const char *plain_start, const uint8_t *plain_src) {
    int n = (int)(mc->p - plain_start);
    md_emit_on_text(mc->st, plain_start, plain_src, n);
    md_tail_record_step(mc->st, plain_start, plain_src, n);
}

static void md_push_pending(md_chunk_ctx *mc) {
    chat_streamer *st = mc->st;
    while (mc->p < mc->end && st->n_pending < (int)sizeof(st->pending) - 1) {
        st->pending_src[st->n_pending] = mc->combined_src[mc->p - mc->combined];
        st->pending[st->n_pending++] = *mc->p++;
    }
}

/* Returns: 1 = handled (continue), -1 = need more bytes (break), 0 = not a heading. */
static int md_try_heading(md_chunk_ctx *mc) {
    chat_streamer *st = mc->st;
    if (!st->at_line_start || st->in_code_block) return 0;
    const char *sp = mc->p;
    while (sp < mc->end && (*sp == ' ' || *sp == '\t') && (sp - mc->p) < 4) sp++;
    if (sp >= mc->end || *sp != '#') return 0;
    const char *hp = sp;
    while (hp < mc->end && *hp == '#') hp++;
    if (hp == mc->end && (mc->end - sp) <= 6) { md_push_pending(mc); return -1; }
    if (hp >= mc->end || *hp != ' ') return 0;
    md_close_active_bg(mc);
    if (st->raw) {
        while (mc->p < sp) { fputc(*mc->p++, st->out); st->col++; }
        st->is_heading = 1;
        fputs(mc->pal.heading_style, st->out);
        int hlen = (int)((hp + 1) - mc->p);
        fwrite(mc->p, 1, (size_t)hlen, st->out);
        st->col += hlen;
        st->at_line_start = 0;
        mc->p = hp + 1;
        return 1;
    }
    if (sp > mc->p) md_tail_record_step(st, mc->p, mc->combined_src + (mc->p - mc->combined), (int)(sp - mc->p));
    mc->p = sp;
    st->is_heading = 1;
    fputs(mc->pal.heading_style, st->out);
    fputc(' ', st->out);
    st->col += 1;
    st->at_line_start = 0;
    return 1;
}

/* Returns: 1 = handled (continue), -1 = pending (break), 2 = emit literal, 0 = not math. */
static int md_try_math(md_chunk_ctx *mc, const char *plain_start, const uint8_t *plain_src) {
    chat_streamer *st = mc->st;
    if (!st->preserve_math || st->in_code_block || st->in_inline_code || st->in_think) return 0;
    int escaped = st->math_escape;
    st->math_escape = (*mc->p == '\\' && !escaped);
    if (*mc->p == '$' && !escaped) {
        if (mc->p + 1 == mc->end && !st->n_pending) {
            st->pending_src[0] = mc->combined_src[mc->p - mc->combined];
            st->pending[0] = *mc->p;
            st->n_pending = 1;
            return -1;
        }
        int delimiter = mc->p[1] == '$' ? 2 : 1;
        if (!st->math_delimiter || st->math_delimiter == delimiter)
            st->math_delimiter = st->math_delimiter ? 0 : delimiter;
        if (!st->raw && st->col + delimiter > st->cols - 2) streamer_newline(st);
        fwrite(mc->p, 1, (size_t)delimiter, st->out);
        st->col += delimiter;
        st->at_line_start = 0;
        mc->p += delimiter;
        md_step_done(mc, plain_start, plain_src);
        return 1;
    }
    if (*mc->p == '\n' && st->math_delimiter == 1) st->math_delimiter = 0;
    return (st->math_delimiter && *mc->p != '\n') ? 2 : 0;
}

static void md_emit_raw_fence(md_chunk_ctx *mc, int fence_len) {
    chat_streamer *st = mc->st;
    fputs("\033[2m", st->out);
    for (int k = 0; k < fence_len; k++) {
        if (st->display_spec) {
            spec_src_t cs = (spec_src_t)mc->combined_src[(mc->p - mc->combined) + k];
            streamer_update_code_spec_bg(st->out, cs, &mc->active_bg, st->is_light, st->in_think, mc->pal.code_style);
        }
        fputc(mc->p[k], st->out);
        if ((mc->p[k] & 0xc0) != 0x80) st->col++;
    }
    mc->active_bg = SPEC_SRC_NONE;
    fputs("\033[22m", st->out);
    fputs(mc->pal.code_reset, st->out);
}

/* Returns: 1 = handled (continue), -1 = pending (break), 0 = not a fence. */
static int md_try_code_fence(md_chunk_ctx *mc, const char *plain_start, const uint8_t *plain_src) {
    chat_streamer *st = mc->st;
    if (strncmp(mc->p, "```", 3) != 0) return 0;
    if (!st->in_code_block) {
        const char *nl = memchr(mc->p + 3, '\n', (size_t)(mc->end - (mc->p + 3)));
        if (!nl) { md_push_pending(mc); return -1; }
        md_close_active_bg(mc);
        if (st->raw) {
            fputs(mc->pal.code_style, st->out);
            md_emit_raw_fence(mc, (int)(nl - mc->p));
            streamer_newline(st);
            mc->p = nl + 1;
            st->in_code_block = 1; st->code_line_start = 1; st->is_first_code_line = 0;
            md_emit_on_text(st, plain_start, plain_src, (int)(mc->p - plain_start));
            return 1;
        }
        int lang_len = (int)(nl - (mc->p + 3));
        while (lang_len > 0 && isspace((unsigned char)mc->p[3 + lang_len - 1])) lang_len--;
        if (lang_len >= (int)sizeof(st->code_lang)) lang_len = (int)sizeof(st->code_lang) - 1;
        memcpy(st->code_lang, mc->p + 3, (size_t)lang_len);
        st->code_lang[lang_len] = 0;
        mc->p = nl + 1;
        if (st->col > 0) streamer_newline(st);
        st->in_code_block = 1; st->code_line_start = 1; st->is_first_code_line = 0;
        if (st->code_lang[0]) {
            fputs(mc->pal.code_style, st->out);
            fprintf(st->out, "\033[2m %s \033[22m", st->code_lang);
            st->col = (int)strlen(st->code_lang) + 2;
            fputs("\033[K", st->out);
            fputs(mc->pal.code_reset, st->out);
            streamer_newline(st);
            st->code_line_start = 1;
        }
        md_step_done(mc, plain_start, plain_src);
        return 1;
    }
    if (st->raw) {
        const char *nl = memchr(mc->p + 3, '\n', (size_t)(mc->end - (mc->p + 3)));
        const char *fence_end = nl ? nl : mc->end;
        if (st->code_line_start) { fputs(mc->pal.code_style, st->out); st->code_line_start = 0; }
        md_emit_raw_fence(mc, (int)(fence_end - mc->p));
        st->in_code_block = 0; st->code_line_start = 0; st->is_first_code_line = 0; st->code_lang[0] = 0;
        mc->p = fence_end;
        if (nl) { mc->p++; streamer_newline(st); }
        else { st->at_line_start = 0; streamer_reapply_styles(st); }
        md_emit_on_text(st, plain_start, plain_src, (int)(mc->p - plain_start));
        return 1;
    }
    mc->p += 3;
    while (mc->p < mc->end && *mc->p != '\n') mc->p++;
    if (mc->p < mc->end && *mc->p == '\n') mc->p++;
    if (st->col > 0) {
        if (st->code_line_start || mc->active_bg != SPEC_SRC_NONE) { fputs(mc->pal.code_style, st->out); mc->active_bg = SPEC_SRC_NONE; }
        fputs("\033[K", st->out);
        fputs(mc->pal.code_reset, st->out);
        streamer_newline(st);
    } else {
        md_close_active_bg(mc);
    }
    st->in_code_block = 0; st->code_line_start = 0; st->is_first_code_line = 0; st->code_lang[0] = 0;
    md_step_done(mc, plain_start, plain_src);
    return 1;
}

static void md_emit_code_char(md_chunk_ctx *mc, const char *plain_start, const uint8_t *plain_src) {
    chat_streamer *st = mc->st;
    int is_blk = st->in_code_block;
    if (is_blk && st->code_line_start) {
        fputs(mc->pal.code_style, st->out);
        if (!st->raw) st->col = 0;
        st->code_line_start = 0;
        mc->active_bg = SPEC_SRC_NONE;
    }
    char c = *mc->p++;
    if (c == '\n') {
        if (is_blk && mc->active_bg != SPEC_SRC_NONE) fputs(mc->pal.code_style, st->out);
        mc->active_bg = SPEC_SRC_NONE;
        if (is_blk && !st->raw) fputs("\033[K", st->out);
        fputs(mc->pal.code_reset, st->out);
        streamer_newline(st);
        if (is_blk) { st->code_line_start = 1; st->at_line_start = 1; }
    } else {
        int wrap_lim = is_blk ? (st->cols - 1) : (st->cols - 2);
        if (!st->raw && st->col >= wrap_lim) {
            mc->active_bg = SPEC_SRC_NONE;
            if (is_blk) fputs("\033[K", st->out);
            fputs(mc->pal.code_reset, st->out);
            streamer_newline(st);
            fputs(mc->pal.code_style, st->out);
            if (is_blk) { st->col = 0; st->is_first_code_line = 0; }
        }
        spec_src_t cs = st->display_spec ? (spec_src_t)mc->combined_src[(mc->p - 1) - mc->combined] : SPEC_SRC_NONE;
        streamer_update_code_spec_bg(st->out, cs, &mc->active_bg, st->is_light, st->in_think, mc->pal.code_style);
        fputc(c, st->out);
        if ((c & 0xc0) != 0x80) st->col++;
        st->at_line_start = 0;
    }
    md_step_done(mc, plain_start, plain_src);
}

static int md_try_inline_style(md_chunk_ctx *mc, const char *plain_start, const uint8_t *plain_src) {
    chat_streamer *st = mc->st;
    if (*mc->p == '`') {
        if (!st->in_inline_code) md_close_active_bg(mc);
        else mc->active_bg = SPEC_SRC_NONE;
        st->in_inline_code = !st->in_inline_code;
        const char *cstyle = st->is_heading ? mc->pal.heading_code_style : mc->pal.code_style;
        if (st->raw) {
            if (st->in_inline_code) fputs(cstyle, st->out);
            if (st->display_spec && !st->is_heading)
                streamer_update_code_spec_bg(st->out, (spec_src_t)mc->combined_src[mc->p - mc->combined],
                                             &mc->active_bg, st->is_light, st->in_think, cstyle);
            fputc('`', st->out);
            st->col++; st->at_line_start = 0;
            if (!st->in_inline_code) { mc->active_bg = SPEC_SRC_NONE; fputs(mc->pal.code_reset, st->out); streamer_reapply_styles(st); }
            mc->p++;
            md_emit_on_text(st, plain_start, plain_src, (int)(mc->p - plain_start));
            return 1;
        }
        mc->p++;
        if (st->in_inline_code) fputs(cstyle, st->out);
        else { fputs(mc->pal.code_reset, st->out); streamer_reapply_styles(st); }
        md_step_done(mc, plain_start, plain_src);
        return 1;
    }
    if (st->in_inline_code) return 0;

    int is_bold_tok = !strncmp(mc->p, "**", 2);
    int is_ital_tok = !is_bold_tok &&
        !(st->raw && st->at_line_start && (mc->end - mc->p >= 2) && mc->p[0] == '*' && mc->p[1] == ' ') &&
        (*mc->p == '*' || (*mc->p == '_' && !(mc->p > mc->combined && isalnum((unsigned char)*(mc->p - 1)) &&
                                              mc->p + 1 < mc->end && isalnum((unsigned char)*(mc->p + 1)))));
    if (!st->raw && st->at_line_start && (mc->end - mc->p >= 2) && mc->p[0] == '*' && mc->p[1] == ' ') {
        if (st->display_spec && !st->is_heading) {
            spec_src_t cs = (spec_src_t)mc->combined_src[mc->p - mc->combined];
            if (cs != mc->active_bg) {
                md_close_active_bg(mc);
                if (cs != SPEC_SRC_NONE) { fputs(streamer_spec_bg(cs, st->is_light, st->in_think), st->out); mc->active_bg = cs; }
            }
        }
        mc->p += 2;
        fputs("  • ", st->out);
        st->col += 4;
        st->at_line_start = 0;
        md_step_done(mc, plain_start, plain_src);
        return 1;
    }
    if (!is_bold_tok && !is_ital_tok) return 0;

    int tlen = is_bold_tok ? 2 : 1;
    int *flag = is_bold_tok ? &st->is_bold : &st->is_italic;
    const char *on_s = is_bold_tok ? mc->pal.bold_style : mc->pal.italic_style;
    const char *off_s = is_bold_tok ? mc->pal.bold_reset : mc->pal.italic_reset;
    *flag = !*flag;
    if (st->raw) {
        if (*flag) fputs(on_s, st->out);
        if (st->display_spec && !st->is_heading)
            streamer_emit_raw_with_spec_bg(st, mc->p, mc->combined_src + (mc->p - mc->combined), tlen, st->in_think);
        else
            fwrite(mc->p, 1, (size_t)tlen, st->out);
        st->col += tlen;
        st->at_line_start = 0;
        if (!*flag) {
            if (is_bold_tok) md_close_active_bg(mc);
            fputs(off_s, st->out);
            if (is_bold_tok) streamer_reapply_styles(st);
        }
        mc->p += tlen;
        md_emit_on_text(st, plain_start, plain_src, (int)(mc->p - plain_start));
        return 1;
    }
    mc->p += tlen;
    if (*flag) fputs(on_s, st->out);
    else {
        if (is_bold_tok) md_close_active_bg(mc);
        fputs(off_s, st->out);
        if (is_bold_tok) streamer_reapply_styles(st);
    }
    md_step_done(mc, plain_start, plain_src);
    return 1;
}

static void md_emit_plain_char(md_chunk_ctx *mc, const char *plain_start, const uint8_t *plain_src, int allow_wrap) {
    chat_streamer *st = mc->st;
    if (allow_wrap && !st->raw && (*mc->p == ' ' || *mc->p == '\t')) {
        const char *w = mc->p + 1;
        int wlen = 0;
        while (w < mc->end && *w != ' ' && *w != '\t' && *w != '\n' && *w != '*' && *w != '`') {
            if ((*w & 0xc0) != 0x80) wlen++;
            w++;
        }
        if (st->col > 0 && st->col + 1 + wlen > st->cols - 2) {
            md_close_active_bg(mc);
            streamer_newline(st);
            st->at_line_start = 0;
            mc->p++;
            md_step_done(mc, plain_start, plain_src);
            return;
        }
    }
    if (allow_wrap && *mc->p == '\n') {
        md_close_active_bg(mc);
        mc->p++;
        if (st->is_heading) {
            if (st->raw) fputs(mc->pal.heading_reset, st->out);
            else fputs(" " HEADING_RESET, st->out);
            st->is_heading = 0;
        }
        streamer_newline(st);
        md_step_done(mc, plain_start, plain_src);
        return;
    }
    if (st->display_spec && !st->is_heading) {
        spec_src_t cs = (spec_src_t)mc->combined_src[mc->p - mc->combined];
        if (cs != mc->active_bg) {
            md_close_active_bg(mc);
            if (cs != SPEC_SRC_NONE) { fputs(streamer_spec_bg(cs, st->is_light, st->in_think), st->out); mc->active_bg = cs; }
        }
    } else {
        md_close_active_bg(mc);
    }
    char c = *mc->p++;
    int wrapped = 0;
    if (st->raw && st->cols > 0 && st->col >= st->cols && ((unsigned char)c & 0xc0) != 0x80) {
        st->col = 0;
        wrapped = 1;
    }
    if (!st->raw && st->col >= st->cols - 2) {
        md_close_active_bg(mc);
        streamer_newline(st);
        st->at_line_start = 0;
    }
    fputc(c, st->out);
    if (wrapped && ((unsigned char)c & 0x80) == 0) fputs("\033[K", st->out);
    if ((c & 0xc0) != 0x80) st->col++;
    st->at_line_start = 0;
    md_step_done(mc, plain_start, plain_src);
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

        md_chunk_ctx mc = { st, combined, combined + len, combined_src, combined, SPEC_SRC_NONE, {0} };
        while (mc.p < mc.end) {
            if (st->just_finished_think && !st->raw && st->tty) {
                while (mc.p < mc.end && (*mc.p == '\n' || *mc.p == '\r' || *mc.p == ' ' || *mc.p == '\t')) {
                    if (st->n_post_think_ws < (int)sizeof(st->post_think_ws))
                        st->post_think_ws[st->n_post_think_ws++] = *mc.p++;
                    else { streamer_flush_post_think_ws(st); break; }
                }
                if (mc.p >= mc.end) break;
                streamer_flush_post_think_ws(st);
            }
            mc.pal = streamer_get_palette(st->is_light, st->in_think);
            int hrc = md_try_heading(&mc);
            if (hrc < 0) break;
            if (hrc > 0) continue;

            const char *plain_start = mc.p;
            const uint8_t *plain_src = combined_src + (mc.p - combined);
            if (st->dim_literal && *mc.p != '\n') { md_emit_plain_char(&mc, plain_start, plain_src, 0); continue; }

            int mrc = md_try_math(&mc, plain_start, plain_src);
            if (mrc < 0) break;
            if (mrc == 1) continue;
            if (mrc == 2) { md_emit_plain_char(&mc, plain_start, plain_src, 0); continue; }

            if ((mc.p == mc.end - 1 && (*mc.p == '*' || *mc.p == '_' || *mc.p == '`')) ||
                (mc.p == mc.end - 2 && mc.p[0] == '`' && mc.p[1] == '`')) {
                md_push_pending(&mc);
                break;
            }
            int frc = md_try_code_fence(&mc, plain_start, plain_src);
            if (frc < 0) break;
            if (frc > 0) continue;

            if (!st->in_code_block && md_try_inline_style(&mc, plain_start, plain_src)) continue;
            if (st->in_code_block || st->in_inline_code) { md_emit_code_char(&mc, plain_start, plain_src); continue; }
            md_emit_plain_char(&mc, plain_start, plain_src, 1);
        }
        if (mc.active_bg != SPEC_SRC_NONE) {
            if (st->in_code_block || st->in_inline_code) {
                markdown_palette end_pal = streamer_get_palette(st->is_light, st->in_think);
                fputs(end_pal.code_style, st->out);
            } else {
                fputs("\033[49m", st->out);
            }
        }
    }
}
