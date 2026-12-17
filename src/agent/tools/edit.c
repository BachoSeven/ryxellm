#define _GNU_SOURCE
#include "tools_int.h"
#include <stdlib.h>
#include <string.h>
#include <strings.h>

static void line_byte_bounds(const char *data, size_t len, int sl, int el,
                             size_t *out_s, size_t *out_e) {
    size_t s = 0, e = len;
    int line = 1;
    size_t i = 0;
    while (i <= len) {
        if (line == sl) { s = i; break; }
        if (i == len) { s = len; break; }
        if (data[i] == '\n') line++;
        i++;
    }
    line = 1;
    i = 0;
    while (i < len) {
        if (data[i] == '\n') {
            if (line == el) { e = i + 1; break; }
            line++;
        }
        i++;
    }
    if (i == len) e = len;
    *out_s = s;
    *out_e = e;
}

int exec_edit_file(const xellm_tools_ctx *ctx, const tool_call *call, char *out, size_t cap) {
    (void)ctx;
    const char *path = tool_get_param(call, "path", "");
    if (!path || !*path) {
        snprintf(out, cap, "error: missing required parameter 'path'");
        return 1;
    }
    char norm[1024];
    if (workspace_path(path, norm, sizeof norm) != 0) {
        snprintf(out, cap, "error: path must be relative to the current directory and must not escape it or use symlinks");
        return 1;
    }
    const char *new_text = tool_get_param(call, "new_text", NULL);
    if (!new_text) {
        snprintf(out, cap, "error: missing required parameter 'newString'");
        return 1;
    }
    const char *old_text = tool_get_param(call, "old_text", NULL);
    const char *s_str = tool_get_param(call, "start_line", NULL);
    const char *e_str = tool_get_param(call, "end_line", NULL);
    const char *old_string = tool_get_param(call, "oldString", NULL);
    const char *new_string = tool_get_param(call, "newString", NULL);
    const int create = old_string && !*old_string;
    if ((old_string || new_string) && (!old_string || !new_string ||
        (!create && !strcmp(old_string, new_string)) || s_str || e_str)) {
        snprintf(out, cap, "error: use oldString and newString without a line range; the texts must differ for replacement");
        return 1;
    }
    const char *replace_all_value = tool_get_param(call, "replace_all", "false");
    int replace_all = !strcasecmp(replace_all_value, "true") || tools_parse_bool_param(replace_all_value);

    char *cur_data = NULL;
    size_t cur_len = 0;
    int existed = 0;
    xellm_vfs *vfs = tools_ctx_vfs(ctx);
    vfs_entry *existing = vfs_find(vfs, norm);
    if (create) {
        if (existing || !workspace_file_missing(norm)) {
            snprintf(out, cap, "error: empty oldString requires a missing file '%s'", norm);
            return 1;
        }
        if (vfs_set(vfs, norm, new_text, strlen(new_text), 0, 1) != 0) {
            snprintf(out, cap, "error: out of memory while updating '%s'", norm);
            return 1;
        }
        snprintf(out, cap, "ok: created '%s'", norm);
        return 0;
    }
    if (existing) {
        cur_len = existing->len;
        cur_data = malloc(cur_len + 1);
        if (!cur_data) {
            snprintf(out, cap, "error: out of memory");
            return 1;
        }
        if (cur_len > 0) memcpy(cur_data, existing->data, cur_len);
        cur_data[cur_len] = '\0';
        existed = existing->existed_on_disk;
    } else {
        if (vfs_read_disk_all(norm, &cur_data, &cur_len) != 0) {
            snprintf(out, cap, "error: cannot open file '%s'", norm);
            return 1;
        }
        if (tools_is_binary_buffer((const unsigned char *)cur_data, cur_len > 1024 ? 1024 : cur_len)) {
            free(cur_data);
            snprintf(out, cap, "error: '%s' appears to be a binary file", norm);
            return 1;
        }
        existed = 1;
    }

    int total_lines = vfs_count_buf_lines(cur_data, cur_len);
    size_t new_tlen = strlen(new_text);

    if (old_text && *old_text) {
        size_t old_len = strlen(old_text);
        size_t search_s = 0, search_e = cur_len;
        if ((s_str && *s_str) || (e_str && *e_str)) {
            int sl = (s_str && *s_str) ? atoi(s_str) : 1;
            int el = (e_str && *e_str) ? atoi(e_str) : total_lines;
            if (sl < 1 || el < sl || el > total_lines) {
                free(cur_data);
                snprintf(out, cap, "error: line range %d-%d out of bounds (file '%s' has %d lines)",
                         sl, el, norm, total_lines);
                return 1;
            }
            line_byte_bounds(cur_data, cur_len, sl, el, &search_s, &search_e);
        }

        int matches = 0;
        const char *p = cur_data + search_s, *end = cur_data + search_e;
        while (p + old_len <= end) {
            const char *hit = memmem(p, (size_t)(end - p), old_text, old_len);
            if (!hit) break;
            matches++;
            p = hit + old_len;
        }
        if (matches == 0) {
            free(cur_data);
            snprintf(out, cap, "error: oldString not found in '%s'", norm);
            return 1;
        }
        if (matches > 1 && !replace_all) {
            free(cur_data);
            snprintf(out, cap,
                     "error: oldString matched %d times in '%s'; pass replaceAll=true or provide more surrounding context",
                     matches, norm);
            return 1;
        }

        int rep_count = replace_all ? matches : 1;
        ssize_t delta = (ssize_t)new_tlen - (ssize_t)old_len;
        size_t out_len = (size_t)((ssize_t)cur_len + delta * rep_count);
        char *out_buf = malloc(out_len + 1);
        if (!out_buf) {
            free(cur_data);
            snprintf(out, cap, "error: out of memory");
            return 1;
        }

        size_t wpos = 0;
        if (search_s > 0) { memcpy(out_buf, cur_data, search_s); wpos += search_s; }
        p = cur_data + search_s;
        int done = 0;
        while (done < rep_count && p + old_len <= end) {
            const char *hit = memmem(p, (size_t)(end - p), old_text, old_len);
            if (!hit) break;
            size_t pre = (size_t)(hit - p);
            if (pre > 0) { memcpy(out_buf + wpos, p, pre); wpos += pre; }
            if (new_tlen > 0) { memcpy(out_buf + wpos, new_text, new_tlen); wpos += new_tlen; }
            p = hit + old_len;
            done++;
        }
        if (p < cur_data + cur_len) {
            size_t rem = (size_t)((cur_data + cur_len) - p);
            memcpy(out_buf + wpos, p, rem);
            wpos += rem;
        }
        out_buf[wpos] = '\0';

        if (vfs_set(vfs, norm, out_buf, wpos, existed, 0) != 0) {
            free(out_buf); free(cur_data);
            snprintf(out, cap, "error: out of memory while updating '%s'", norm);
            return 1;
        }
        int new_lines = vfs_count_buf_lines(out_buf, wpos);
        free(out_buf); free(cur_data);
        snprintf(out, cap, "ok: edited '%s' (%d replacement%s, %d lines)",
                 norm, rep_count, rep_count == 1 ? "" : "s", new_lines);
        return 0;
    }

    if (!(s_str && *s_str) || !(e_str && *e_str)) {
        free(cur_data);
        snprintf(out, cap, "error: edit requires 'old_text' or both 'start_line' and 'end_line'");
        return 1;
    }
    int sl = atoi(s_str), el = atoi(e_str);
    size_t rep_s = 0, rep_e = 0;
    int need_pre_nl = 0, need_post_nl = 0;
    if (sl == total_lines + 1 && el == total_lines + 1) {
        rep_s = cur_len;
        rep_e = cur_len;
        if (cur_len > 0 && cur_data[cur_len - 1] != '\n' && new_tlen > 0) need_pre_nl = 1;
        if (new_tlen > 0 && new_text[new_tlen - 1] != '\n') need_post_nl = 1;
    } else if (sl < 1 || el < sl || el > total_lines) {
        free(cur_data);
        snprintf(out, cap, "error: line range %d-%d out of bounds (file '%s' has %d lines)",
                 sl, el, norm, total_lines);
        return 1;
    } else {
        line_byte_bounds(cur_data, cur_len, sl, el, &rep_s, &rep_e);
        if (new_tlen > 0 && new_text[new_tlen - 1] != '\n' &&
            (rep_e < cur_len || (rep_e > rep_s && cur_data[rep_e - 1] == '\n'))) {
            need_post_nl = 1;
        }
    }

    size_t tail_len = cur_len - rep_e;
    size_t out_len = rep_s + (size_t)need_pre_nl + new_tlen + (size_t)need_post_nl + tail_len;
    char *out_buf = malloc(out_len + 1);
    if (!out_buf) {
        free(cur_data);
        snprintf(out, cap, "error: out of memory");
        return 1;
    }
    size_t wpos = 0;
    if (rep_s > 0) { memcpy(out_buf + wpos, cur_data, rep_s); wpos += rep_s; }
    if (need_pre_nl) out_buf[wpos++] = '\n';
    if (new_tlen > 0) { memcpy(out_buf + wpos, new_text, new_tlen); wpos += new_tlen; }
    if (need_post_nl) out_buf[wpos++] = '\n';
    if (tail_len > 0) { memcpy(out_buf + wpos, cur_data + rep_e, tail_len); wpos += tail_len; }
    out_buf[wpos] = '\0';

    if (vfs_set(vfs, norm, out_buf, wpos, existed, 0) != 0) {
        free(out_buf); free(cur_data);
        snprintf(out, cap, "error: out of memory while updating '%s'", norm);
        return 1;
    }
    int new_lines = vfs_count_buf_lines(out_buf, wpos);
    free(out_buf); free(cur_data);
    snprintf(out, cap, "ok: edited '%s' (lines %d-%d -> %d lines)", norm, sl, el, new_lines);
    return 0;
}
