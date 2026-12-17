#include "streamer_int.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int tool_phys_rows(int vis_cols, int cols) {
    if (cols <= 0) cols = 80;
    return (vis_cols <= 0) ? 1 : ((vis_cols + cols - 1) / cols);
}

void tool_sanitize_inline(const char *src, char *dst, size_t cap, int max_chars) {
    if (!dst || cap == 0) return;
    dst[0] = 0;
    if (!src || !*src) return;
    size_t out = 0;
    int chars = 0, prev_ws = 0, clipped = 0;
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
            for (int b = 0; b < 3 && out > 0; b++) {
                while (out > 0 && ((unsigned char)dst[out - 1] & 0xc0) == 0x80) out--;
                if (out > 0) out--;
            }
        }
        dst[out++] = '.'; dst[out++] = '.'; dst[out++] = '.';
    }
    dst[out] = 0;
}

static int count_text_lines(const char *s, int trailing_partial) {
    if (!s || !*s) return 0;
    int n = 0;
    for (const char *p = s; *p; p++) if (*p == '\n') n++;
    if (trailing_partial && s[strlen(s) - 1] != '\n') n++;
    return n;
}

static int count_nonempty_lines(const char *s) {
    int n = 0;
    for (const char *p = s; p && *p; ) {
        const char *nl = strchr(p, '\n');
        if (nl != p) n++;
        if (!nl) break;
        p = nl + 1;
    }
    return n;
}

typedef enum {
    TOOL_R_READ = 0,
    TOOL_R_GLOB,
    TOOL_R_GREP,
    TOOL_R_WRITE,
    TOOL_R_EDIT,
    TOOL_R_REWIND,
    TOOL_R_DEFAULT
} tool_render_kind;

typedef struct {
    const char      *name;
    tool_render_kind kind;
    const char      *long_params[5];
    const char      *compact_in_flight_param;
    int              compact_quote_param;
} tool_render_spec;

static const tool_render_spec g_tool_render_tbl[] = {
    { "read",       TOOL_R_READ,    { NULL }, "path", 0 },
    { "glob_files", TOOL_R_GLOB,    { NULL }, "pattern", 1 },
    { "grep_files", TOOL_R_GREP,    { NULL }, "pattern", 1 },
    { "write_file", TOOL_R_WRITE,   { "content", NULL }, "path", 0 },
    { "edit",       TOOL_R_EDIT,    { "content", "old_text", "oldString", "new_text", "newString" }, "path", 0 },
    { "rewind",     TOOL_R_REWIND,  { "note", NULL }, "target", 0 },
    { NULL,         TOOL_R_DEFAULT, { NULL }, NULL, 0 },
};

static const tool_render_spec *tool_render_lookup(const char *fn) {
    size_t n = sizeof g_tool_render_tbl / sizeof g_tool_render_tbl[0];
    if (fn) {
        for (size_t i = 0; i < n - 1; i++) {
            if (!strcmp(fn, g_tool_render_tbl[i].name)) return &g_tool_render_tbl[i];
        }
    }
    return &g_tool_render_tbl[n - 1];
}

static void compact_emit_status(FILE *out, const char *res, const char *ok_fmt, int ok_val) {
    if (res && !strncmp(res, "error:", 6)) fputs(" \033[31m(error)\033[0m\n", out);
    else if (ok_val >= 0)                   fprintf(out, ok_fmt, ok_val);
    else                                    fputs(ok_fmt, out);
}

void render_compact_tool_line(FILE *out, const tool_call *tc, const char *res) {
    char fn_buf[96], path_buf[512], s_buf[32], e_buf[32];
    tool_sanitize_inline((tc->func_name && tc->func_name[0]) ? tc->func_name : "tool", fn_buf, sizeof fn_buf, 64);
    const char *fn = fn_buf[0] ? fn_buf : "tool";
    const tool_render_spec *spec = tool_render_lookup(fn);
    fprintf(out, "\033[32m●\033[0m \033[1m%s\033[0m", fn);

    char short_path[512];
    switch (spec->kind) {
    case TOOL_R_READ: {
        tool_sanitize_inline(tool_get_param(tc, "path", ""), path_buf, sizeof path_buf, 0);
        if (path_buf[0]) fprintf(out, " \033[36m%s\033[0m", term_shorten_home(path_buf, short_path, sizeof short_path));
        const char *offset = tool_get_param(tc, "offset", NULL);
        const char *limit = tool_get_param(tc, "limit", NULL);
        if (offset || limit) {
            tool_sanitize_inline(offset ? offset : "1", s_buf, sizeof s_buf, 0);
            tool_sanitize_inline(limit ? limit : "", e_buf, sizeof e_buf, 0);
            fprintf(out, " \033[34moffset=%s\033[0m", s_buf);
            if (e_buf[0]) fprintf(out, " \033[34mlimit=%s\033[0m", e_buf);
            s_buf[0] = e_buf[0] = 0;
        } else {
            const char *rs = tool_get_param(tc, "start_line", NULL), *re = tool_get_param(tc, "end_line", NULL);
            tool_sanitize_inline(rs ? rs : "", s_buf, sizeof s_buf, 0);
            tool_sanitize_inline(re ? re : "", e_buf, sizeof e_buf, 0);
        }
        if (s_buf[0] || e_buf[0]) {
            const char *sd = s_buf[0] ? s_buf : "1";
            if (e_buf[0] && !strcmp(e_buf, "-1") && !strcmp(sd, "1")) { /* whole file */ }
            else if (e_buf[0] && !strcmp(e_buf, "-1"))
                fprintf(out, sd[0] == '-' ? "\033[34m:%s..EOF\033[0m" : "\033[34m:%s-EOF\033[0m", sd);
            else if (e_buf[0])
                fprintf(out, (sd[0] == '-' || e_buf[0] == '-') ? "\033[34m:%s..%s\033[0m" : "\033[34m:%s-%s\033[0m", sd, e_buf);
            else
                fprintf(out, "\033[34m:%s+\033[0m", sd);
        }
        int lcnt = 0;
        if (res) for (const char *cp = res; *cp; cp++) if (*cp == '\n') lcnt++;
        fprintf(out, " \033[2m(%d lines)\033[0m\n", lcnt);
        break;
    }
    case TOOL_R_GLOB:
    case TOOL_R_GREP: {
        int is_glob = (spec->kind == TOOL_R_GLOB);
        char pat_buf[256];
        tool_sanitize_inline(tool_get_param(tc, "pattern", is_glob ? "*" : ""), pat_buf, sizeof pat_buf, 0);
        tool_sanitize_inline(tool_get_param(tc, "path", "."), path_buf, sizeof path_buf, 0);
        fprintf(out, " \033[32m\"%s\"\033[0m", pat_buf);
        if (path_buf[0] && strcmp(path_buf, ".")) fprintf(out, " in \033[36m%s\033[0m", term_shorten_home(path_buf, short_path, sizeof short_path));
        fprintf(out, " \033[2m(%d %s)\033[0m\n", count_nonempty_lines(res), is_glob ? "files" : "matches");
        break;
    }
    case TOOL_R_WRITE:
        tool_sanitize_inline(tool_get_param(tc, "path", ""), path_buf, sizeof path_buf, 0);
        if (path_buf[0]) fprintf(out, " \033[36m%s\033[0m", term_shorten_home(path_buf, short_path, sizeof short_path));
        compact_emit_status(out, res, " \033[2m(%d lines, buffered)\033[0m\n",
                            count_text_lines(tool_get_param(tc, "content", NULL), 1));
        break;
    case TOOL_R_EDIT: {
        tool_sanitize_inline(tool_get_param(tc, "path", ""), path_buf, sizeof path_buf, 0);
        const char *rs = tool_get_param(tc, "start_line", NULL), *re = tool_get_param(tc, "end_line", NULL);
        const char *old_t = tool_get_param(tc, "old_text", NULL), *new_t = tool_get_param(tc, "new_text", NULL);
        tool_sanitize_inline(rs ? rs : "", s_buf, sizeof s_buf, 0);
        tool_sanitize_inline(re ? re : "", e_buf, sizeof e_buf, 0);
        if (path_buf[0]) fprintf(out, " \033[36m%s\033[0m", term_shorten_home(path_buf, short_path, sizeof short_path));
        if (s_buf[0] && e_buf[0]) fprintf(out, "\033[34m:%s-%s\033[0m", s_buf, e_buf);
        else if (s_buf[0])        fprintf(out, "\033[34m:%s+\033[0m", s_buf);
        if (old_t || new_t) fprintf(out, " \033[32m+%d\033[0m \033[31m-%d\033[0m",
                                    count_text_lines(new_t, 1), count_text_lines(old_t, 1));
        compact_emit_status(out, res, " \033[2m(buffered)\033[0m\n", -1);
        break;
    }
    case TOOL_R_REWIND: {
        char tgt_buf[128], note_buf[256];
        tool_sanitize_inline(tool_get_param(tc, "target", ""), tgt_buf, sizeof tgt_buf, 64);
        tool_sanitize_inline(tool_get_param(tc, "note", ""), note_buf, sizeof note_buf, 120);
        if (tgt_buf[0]) fprintf(out, " \033[36m%s\033[0m", tgt_buf);
        if (res && !strncmp(res, "error:", 6)) fputs(" \033[31m(error)\033[0m\n", out);
        else if (note_buf[0]) fprintf(out, " \033[35m%s\033[0m\n", note_buf);
        else fputs(" \033[2m(rewound)\033[0m\n", out);
        break;
    }
    default:
        for (int i = 0; i < tc->n_params && i < 2; i++) {
            char nb[64], vb[256];
            tool_sanitize_inline(tc->params[i].name, nb, sizeof nb, 48);
            tool_sanitize_inline(tc->params[i].value, vb, sizeof vb, 160);
            fprintf(out, " %s=%s", nb, vb);
        }
        fprintf(out, " \033[2m(%zu bytes)\033[0m\n", res ? strlen(res) : 0);
        break;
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
    const tool_render_spec *spec = tool_render_lookup(fn);
    for (int i = 0; i < 5 && spec->long_params[i]; i++) {
        if (!strcmp(param_name, spec->long_params[i])) return 0;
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

static void append_preview_line(char *out, size_t out_sz, size_t *off, const char *p, int len, int max_w) {
    if (len > max_w) len = max_w;
    int w = snprintf(out + *off, out_sz - *off, "  %.*s\n", len, p);
    if (w > 0 && (size_t)w < out_sz - *off) *off += (size_t)w;
}

void format_response_preview(const char *res, int max_w, char *out, size_t out_sz) {
    out[0] = 0;
    if (!res || !*res) {
        snprintf(out, out_sz, "  (empty response)\n");
        return;
    }

    int n_lines = 0;
    for (const char *p = res; *p; ) {
        const char *nl = strchr(p, '\n');
        n_lines++;
        if (!nl || !nl[1]) break;
        p = nl + 1;
    }

    size_t off = 0;
    const char *p = res;
    int head = (n_lines <= 8) ? n_lines : 4;
    for (int i = 0; i < head && *p && off < out_sz - 1; i++) {
        const char *nl = strchr(p, '\n');
        append_preview_line(out, out_sz, &off, p, nl ? (int)(nl - p) : (int)strlen(p), max_w);
        if (!nl) break;
        p = nl + 1;
    }
    if (n_lines > 8) {
        int omitted = n_lines - 8;
        int w = snprintf(out + off, out_sz - off, "  ... (%d lines omitted) ...\n", omitted > 0 ? omitted : 1);
        if (w > 0 && (size_t)w < out_sz - off) off += (size_t)w;

        const char *last4[4] = { NULL };
        int last4_len[4] = { 0 };
        p = res;
        for (int cur = 0; *p; cur++) {
            const char *nl = strchr(p, '\n');
            int len = nl ? (int)(nl - p) : (int)strlen(p);
            int slot = cur - (n_lines - 4);
            if (slot >= 0 && slot < 4) { last4[slot] = p; last4_len[slot] = len; }
            if (!nl || !nl[1]) break;
            p = nl + 1;
        }
        for (int i = 0; i < 4; i++) {
            if (last4[i]) append_preview_line(out, out_sz, &off, last4[i], last4_len[i], max_w);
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

static int emit_tool_param(FILE *out, const char *name, const char *val, int max_w,
                           const char *lead, const char *trail) {
    char pname_buf[96], val_buf[256];
    tool_sanitize_inline(name, pname_buf, sizeof pname_buf, 64);
    int avail = max_w - (int)strlen(pname_buf) - 1;
    if (avail < 5) avail = 5;
    tool_sanitize_inline(val, val_buf, sizeof val_buf, avail);
    fprintf(out, "%s\033[36m%s\033[0m %s%s\033[0m%s", lead, pname_buf, tool_param_val_color(val_buf), val_buf, trail);
    return (int)strlen(lead) + utf8_visible_cols(pname_buf, (int)strlen(pname_buf))
         + 1 + utf8_visible_cols(val_buf, (int)strlen(val_buf));
}

static int emit_tracked_lines(FILE *out, const char *text, const char *prefix, int pfx_cols,
                              const char *style_open, const char *style_close,
                              int cols, term_line_tracker *lt, int skip_trailing_empty) {
    int lines = 0;
    const char *p = text;
    while (p && *p) {
        const char *nl = strchr(p, '\n');
        int len = nl ? (int)(nl - p) : (int)strlen(p);
        fprintf(out, "%s%s%.*s%s\n", prefix, style_open, len, p, style_close);
        int rcols = pfx_cols + utf8_visible_cols(p, len);
        if (lt) line_tracker_push(lt, rcols);
        lines += lt ? 1 : tool_phys_rows(rcols, cols);
        if (!nl) break;
        p = nl + 1;
        if (skip_trailing_empty && *p == 0) break;
    }
    return lines;
}

static void format_edit_live_diff(const tool_call *tc, tool_renderer *tr, int in_flight,
                                  const char *edit_old, const char *edit_new,
                                  int ctx_lines, int max_diff_lines, int is_light,
                                  char *diff_buf, size_t diff_cap) {
    const char *s_line_str = tool_get_param(tc, "start_line", "1");
    int start_line = atoi(s_line_str);
    if (start_line <= 0) start_line = 1;
    const char *path = tool_get_param(tc, "path", NULL);
    const char *old_s = edit_old ? edit_old : "";
    const char *new_s = edit_new ? edit_new : "";
    if (in_flight && (!edit_new || !edit_new[0])) {
        tools_format_diff_pretty(NULL, old_s, "", 0, start_line, 0, is_light, 1,
                                 max_diff_lines, diff_buf, diff_cap);
        return;
    }
    char *owned_orig = NULL;
    const char *orig_data = NULL;
    int used_ctx = 0;
    if (path && *path && *old_s &&
        (orig_data = tool_renderer_get_orig(tr, path, &owned_orig)) != NULL) {
        const char *match = strstr(orig_data, old_s);
        if (match) {
            size_t old_slen = strlen(old_s), new_slen = strlen(new_s);
            const char *ctx_start = match;
            while (ctx_start > orig_data && ctx_start[-1] != '\n') ctx_start--;
            if (ctx_lines > 0 && ctx_start > orig_data) {
                ctx_start--;
                while (ctx_start > orig_data && ctx_start[-1] != '\n') ctx_start--;
            }
            const char *m_end = match + old_slen, *ctx_end = m_end;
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
            for (const char *p = orig_data; p < ctx_start; p++) if (*p == '\n') ctx_lno++;
            size_t pre_len = (size_t)(match - ctx_start);
            size_t post_len = (size_t)(ctx_end - m_end);
            char *old_ctx = malloc(pre_len + old_slen + post_len + 1);
            char *new_ctx = malloc(pre_len + new_slen + post_len + 1);
            if (old_ctx && new_ctx) {
                memcpy(old_ctx, ctx_start, pre_len);
                memcpy(old_ctx + pre_len, old_s, old_slen);
                memcpy(old_ctx + pre_len + old_slen, m_end, post_len);
                old_ctx[pre_len + old_slen + post_len] = '\0';
                memcpy(new_ctx, ctx_start, pre_len);
                memcpy(new_ctx + pre_len, new_s, new_slen);
                memcpy(new_ctx + pre_len + new_slen, m_end, post_len);
                new_ctx[pre_len + new_slen + post_len] = '\0';
                tools_format_diff_pretty(NULL, old_ctx, new_ctx, 0, ctx_lno, ctx_lines,
                                         is_light, 1, max_diff_lines, diff_buf, diff_cap);
                used_ctx = 1;
            }
            free(old_ctx);
            free(new_ctx);
        }
    }
    free(owned_orig);
    if (!used_ctx) {
        tools_format_diff_pretty(NULL, old_s, new_s, 0, start_line, ctx_lines,
                                 is_light, 1, max_diff_lines, diff_buf, diff_cap);
    }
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
    const tool_render_spec *spec = tool_render_lookup(fn);

    const char *edit_old = (spec->kind == TOOL_R_EDIT) ? tool_get_param(tc, "old_text", NULL) : NULL;
    const char *edit_new = (spec->kind == TOOL_R_EDIT) ? tool_get_param(tc, "new_text", NULL) : NULL;
    const char *write_content = (spec->kind == TOOL_R_WRITE) ? tool_get_param(tc, "content", NULL) : NULL;
    const char *rewind_note = (spec->kind == TOOL_R_REWIND) ? tool_get_param(tc, "note", NULL) : NULL;
    int has_live_diff = (spec->kind == TOOL_R_EDIT && (edit_old != NULL || edit_new != NULL)) ||
                        (spec->kind == TOOL_R_WRITE && write_content != NULL);

    int l1_cols = 2 + utf8_visible_cols(fn, (int)strlen(fn));
    fprintf(out, "%s \033[1m%s\033[0m", in_flight ? "\033[33m○\033[0m" : "\033[32m●\033[0m", fn);

    for (int i = 0; i < tc->n_params; i++) {
        if (!tool_param_is_short(fn, tc->params[i].name)) continue;
        l1_cols += emit_tool_param(out, tc->params[i].name, tc->params[i].value, max_w, " ", "");
    }
    fputc('\n', out);
    if (lt) line_tracker_push(lt, l1_cols);
    lines += tool_phys_rows(l1_cols, cols);

    for (int i = 0; i < tc->n_params; i++) {
        if (tool_param_is_short(fn, tc->params[i].name)) continue;
        if (has_live_diff && strcmp(tc->params[i].name, "note") != 0) continue;
        if (spec->kind == TOOL_R_REWIND && !strcmp(tc->params[i].name, "note")) continue;
        int pcols = emit_tool_param(out, tc->params[i].name, tc->params[i].value, max_w, "  ", "\n");
        if (lt) line_tracker_push(lt, pcols);
        lines += tool_phys_rows(pcols, cols);
    }

    if (has_live_diff) {
        int ctx_lines = (mode == DISPLAY_MODE_COMPACT) ? 0 : 1;
        int max_diff_lines = (mode == DISPLAY_MODE_FULL) ? 0 : 14;
        char *diff_buf = malloc(16384);
        if (diff_buf) {
            diff_buf[0] = '\0';
            if (spec->kind == TOOL_R_EDIT) {
                format_edit_live_diff(tc, tr, in_flight, edit_old, edit_new,
                                      ctx_lines, max_diff_lines, is_light, diff_buf, 16384);
            } else {
                const char *path = tool_get_param(tc, "path", NULL);
                char *owned_orig = NULL;
                const char *orig_data = tool_renderer_get_orig(tr, path, &owned_orig);
                tools_format_diff_pretty(NULL, orig_data ? orig_data : "",
                                         write_content ? write_content : "",
                                         orig_data == NULL, 1, ctx_lines, is_light, 1,
                                         max_diff_lines, diff_buf, 16384);
                free(owned_orig);
            }
            lines += emit_tracked_lines(out, diff_buf, "", 0, "", "", cols, lt, 0);
            free(diff_buf);
        }
    }

    if (spec->kind == TOOL_R_REWIND && rewind_note && rewind_note[0]) {
        lines += emit_tracked_lines(out, rewind_note, "  ", 2, "\033[35m", "\033[0m", cols, lt, 0);
    }

    int suppress_resp = (spec->kind == TOOL_R_REWIND) &&
                        ((full_resp && !strcmp(full_resp, "[rewound]")) ||
                         (preview_str && strstr(preview_str, "[rewound]")));
    const char *src = NULL, *prefix = "";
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
    if (src) lines += emit_tracked_lines(out, src, prefix, pfx_cols, "", "", cols, lt, 1);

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
            const tool_render_spec *spec = tool_render_lookup(fn);
            const char *pnames[2] = { spec->compact_in_flight_param, "path" };
            for (int pi = 0; pi < 2; pi++) {
                const char *pv = pnames[pi] ? tool_get_param(&tr->tc, pnames[pi], NULL) : NULL;
                if (!pv || !*pv) continue;
                int quote = (pi == 0 && spec->compact_quote_param);
                char val_buf[256];
                tool_sanitize_inline(pv, val_buf, sizeof val_buf,
                                     quote ? (max_w > 12 ? max_w - 10 : 10) : (max_w > 10 ? max_w - 8 : 10));
                fprintf(out, quote ? " \033[32m\"%s\"\033[0m" : " \033[36m%s\033[0m", val_buf);
                l1_cols += (quote ? 3 : 1) + utf8_visible_cols(val_buf, (int)strlen(val_buf));
                break;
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
    tr->progress_line[0] = 0;
    int lines = tool_renderer_render(tr);
    tr->rendered_lines = 0;
    tool_renderer_clear_orig(tr);
    if (tr->st) {
        tr->st->total_lines += lines;
        tr->st->conv_lines += lines;
        if (tr->st->lines) {
            for (int i = 0; i < lines; i++) {
                line_tracker_push(tr->st->lines, tr->st->cols > 4 ? tr->st->cols - 4 : 40);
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
    int bar_width = term_clamp_bar_width(tr->st ? tr->st->cols : 0, "  [pp ", suffix, 20);
    double frac = (total > 0) ? ((double)cur / (double)total) : 0.0;
    const char *bar_bg = streamer_vbar_bg(tr->st && tr->st->is_light);
    char bar[128];
    streamer_format_vbar_smooth(bar, sizeof bar, bar_width, frac);
    snprintf(tr->progress_line, sizeof(tr->progress_line),
             "\033[2m[pp %s%s\033[49m%s\033[0m", bar_bg, bar, suffix);
    tool_renderer_render(tr);
}

void chat_render_diff_block(FILE *out, int is_light, int cols,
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
