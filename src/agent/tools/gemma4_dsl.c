#define _GNU_SOURCE
#include "tools_int.h"
#include "chat_fmt.h"
#include <ctype.h>
#include <stdio.h>
#include <string.h>

/* ---------- Gemma-4 DSL tool-call parser: call:fn{k:<|"|>v<|"|>,n:123} ---------- */

static void gemma4_trim_span(const char **s_io, const char **e_io) {
    const char *s = *s_io, *e = *e_io;
    while (s < e && (*s == ' ' || *s == '\t' || *s == '\r' || *s == '\n')) s++;
    while (e > s && (e[-1] == ' ' || e[-1] == '\t' || e[-1] == '\r' || e[-1] == '\n')) e--;
    *s_io = s;
    *e_io = e;
}

typedef struct {
    char  *buf;
    size_t len;
    size_t cap;
} gemma4_json_buf;

static void g4_putc(gemma4_json_buf *b, char c) {
    if (b->buf && b->len + 1 < b->cap) b->buf[b->len++] = c;
}

static void g4_puts(gemma4_json_buf *b, const char *s, size_t n) {
    if (!b->buf) return;
    size_t avail = (b->cap > b->len + 1) ? (b->cap - b->len - 1) : 0;
    size_t cp = n < avail ? n : avail;
    if (cp > 0) memcpy(b->buf + b->len, s, cp);
    b->len += cp;
}

static void g4_put_json_str(gemma4_json_buf *b, const char *s, size_t n) {
    g4_putc(b, '"');
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)s[i];
        if (c == '"') g4_puts(b, "\\\"", 2);
        else if (c == '\\') g4_puts(b, "\\\\", 2);
        else if (c == '\n') g4_puts(b, "\\n", 2);
        else if (c == '\r') g4_puts(b, "\\r", 2);
        else if (c == '\t') g4_puts(b, "\\t", 2);
        else if (c < 0x20) {
            char esc[8];
            int k = snprintf(esc, sizeof esc, "\\u%04x", c);
            if (k > 0) g4_puts(b, esc, (size_t)k);
        } else g4_putc(b, (char)c);
    }
    g4_putc(b, '"');
}

/* Scan end of one Gemma-4 value (handling <|"|>...<|"|> and nested {}/[]).
 * Sets *val_end to position right after the value (before ',' or '}'). */
static void gemma4_scan_value(const char *s, const char *end, const char **val_end,
                              int *is_g4_str) {
    *is_g4_str = 0;
    if ((size_t)(end - s) >= 5 && !memcmp(s, "<|\"|>", 5)) {
        *is_g4_str = 1;
        const char *q = s + 5;
        const char *close = memmem(q, (size_t)(end - q), "<|\"|>", 5);
        *val_end = close ? (close + 5) : end;
        return;
    }
    int depth = 0;
    const char *p = s;
    while (p < end) {
        if ((size_t)(end - p) >= 5 && !memcmp(p, "<|\"|>", 5)) {
            const char *close = memmem(p + 5, (size_t)(end - (p + 5)), "<|\"|>", 5);
            if (!close) { p = end; break; }
            p = close + 5;
            continue;
        }
        if (*p == '"') {
            p++;
            while (p < end) {
                if (*p == '\\' && p + 1 < end) { p += 2; continue; }
                if (*p == '"') { p++; break; }
                p++;
            }
            continue;
        }
        if (*p == '{' || *p == '[') depth++;
        else if (*p == '}' || *p == ']') {
            if (depth == 0) break;
            depth--;
            if (depth == 0) { p++; break; }
        } else if (*p == ',' && depth == 0) {
            break;
        }
        p++;
    }
    *val_end = p;
}

static const char *gemma4_scan_kv(const char *p, const char *lim,
                                  const char **ks_out, const char **ke_out,
                                  const char **vs_out, const char **ve_out,
                                  int *is_str_out) {
    while (p < lim && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n' || *p == ',')) p++;
    if (p >= lim) return NULL;
    const char *ks = p, *colon = NULL;
    while (p < lim) {
        if ((size_t)(lim - p) >= 5 && !memcmp(p, "<|\"|>", 5)) {
            const char *c2 = memmem(p + 5, (size_t)(lim - (p + 5)), "<|\"|>", 5);
            if (!c2) { p = lim; break; }
            p = c2 + 5;
            continue;
        }
        if (*p == ':') { colon = p; break; }
        p++;
    }
    if (!colon) return NULL;
    const char *ke = colon;
    gemma4_trim_span(&ks, &ke);
    if ((size_t)(ke - ks) >= 10 && !memcmp(ks, "<|\"|>", 5) && !memcmp(ke - 5, "<|\"|>", 5)) {
        ks += 5;
        ke -= 5;
    }
    const char *vs = colon + 1;
    while (vs < lim && (*vs == ' ' || *vs == '\t' || *vs == '\r' || *vs == '\n')) vs++;
    const char *ve = vs;
    gemma4_scan_value(vs, lim, &ve, is_str_out);
    *ks_out = ks;
    *ke_out = ke;
    *vs_out = vs;
    *ve_out = ve;
    return ve;
}

static void gemma4_emit_json_value(gemma4_json_buf *jb, const char *s, const char *end) {
    gemma4_trim_span(&s, &end);
    if (s >= end) { g4_puts(jb, "null", 4); return; }
    size_t len = (size_t)(end - s);
    if (len >= 10 && !memcmp(s, "<|\"|>", 5) && !memcmp(end - 5, "<|\"|>", 5)) {
        g4_put_json_str(jb, s + 5, len - 10);
        return;
    }
    if ((s[0] == '"' && end[-1] == '"') && len >= 2) {
        g4_put_json_str(jb, s + 1, len - 2);
        return;
    }
    if (s[0] == '{' && end[-1] == '}' && len >= 2) {
        g4_putc(jb, '{');
        const char *p = s + 1, *lim = end - 1;
        int first = 1;
        const char *ks, *ke, *vs, *ve;
        int is_str = 0;
        while ((p = gemma4_scan_kv(p, lim, &ks, &ke, &vs, &ve, &is_str)) != NULL) {
            if (!first) g4_putc(jb, ',');
            first = 0;
            g4_put_json_str(jb, ks, (size_t)(ke - ks));
            g4_putc(jb, ':');
            gemma4_emit_json_value(jb, vs, ve);
        }
        g4_putc(jb, '}');
        return;
    }
    if (s[0] == '[' && end[-1] == ']' && len >= 2) {
        g4_putc(jb, '[');
        const char *p = s + 1, *lim = end - 1;
        int first = 1;
        while (p < lim) {
            while (p < lim && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n' || *p == ',')) p++;
            if (p >= lim) break;
            const char *ve = p;
            int is_str = 0;
            gemma4_scan_value(p, lim, &ve, &is_str);
            if (!first) g4_putc(jb, ',');
            first = 0;
            gemma4_emit_json_value(jb, p, ve);
            p = ve;
        }
        g4_putc(jb, ']');
        return;
    }
    if ((len == 4 && !memcmp(s, "true", 4)) ||
        (len == 5 && !memcmp(s, "false", 5)) ||
        (len == 4 && !memcmp(s, "null", 4))) {
        g4_puts(jb, s, len);
        return;
    }
    int is_num = (len > 0);
    for (size_t i = 0; i < len && is_num; i++) {
        char c = s[i];
        if (!isdigit((unsigned char)c) && c != '-' && c != '+' && c != '.' && c != 'e' && c != 'E') is_num = 0;
    }
    if (is_num) g4_puts(jb, s, len);
    else g4_put_json_str(jb, s, len);
}

int gemma4_parse_dsl(const char *text, size_t len, int streaming,
                     tool_call *call, char *json_out, size_t json_cap) {
    if (call) tool_call_free(call);
    const char *start = text;
    const char *end = text + len;
    const char *tag = memmem(start, (size_t)(end - start), "<|tool_call>", 12);
    if (tag) {
        start = tag + 12;
        const char *close = memmem(start, (size_t)(end - start), "<tool_call|>", 12);
        if (!close && !streaming) return 0;
        if (close) end = close;
        else if (streaming && end > start) {
            const char * const g4_end_tags[] = { "<tool_call|>" };
            end = start + tools_clamp_partial_tag_span(start, (size_t)(end - start), g4_end_tags, 1);
        }
    }
    gemma4_trim_span(&start, &end);
    if ((size_t)(end - start) < 5 || memcmp(start, "call:", 5) != 0) return 0;
    const char *fn_start = start + 5;
    while (fn_start < end && (*fn_start == ' ' || *fn_start == '\t')) fn_start++;
    const char *brace = memchr(fn_start, '{', (size_t)(end - fn_start));
    const char *fn_end = brace ? brace : end;
    while (fn_end > fn_start && (fn_end[-1] == ' ' || fn_end[-1] == '\t' || fn_end[-1] == '\r' || fn_end[-1] == '\n')) fn_end--;
    size_t fn_len = (size_t)(fn_end - fn_start);
    if (fn_len == 0) return 0;
    if (call) {
        if (tool_call_set_func(call, fn_start, fn_len) != 0) return 0;
    }
    if (!brace) {
        if (json_out && json_cap > 2) snprintf(json_out, json_cap, "{}");
        return streaming ? 1 : 0;
    }
    const char *close_brace = NULL;
    if (end > brace && end[-1] == '}') close_brace = end - 1;
    if (!close_brace && !streaming) return 0;

    if (json_out && json_cap > 0) {
        gemma4_json_buf jb = { json_out, 0, json_cap };
        gemma4_emit_json_value(&jb, brace, close_brace ? close_brace + 1 : end);
        if (jb.len == 0) g4_puts(&jb, "{}", 2);
        if (jb.len < jb.cap) jb.buf[jb.len] = 0;
        else if (jb.cap > 0) jb.buf[jb.cap - 1] = 0;
    }
    if (!call) return 1;

    const char *p = brace + 1;
    const char *lim = close_brace ? close_brace : end;
    const char *ks, *ke, *vs, *ve;
    int is_str = 0;
    while ((p = gemma4_scan_kv(p, lim, &ks, &ke, &vs, &ve, &is_str)) != NULL) {
        size_t klen = (size_t)(ke - ks);
        if (klen > 0) {
            const char *raw_s = vs, *raw_e = ve;
            if (is_str && (size_t)(raw_e - raw_s) >= 5 && !memcmp(raw_s, "<|\"|>", 5)) {
                raw_s += 5;
                if ((size_t)(raw_e - raw_s) >= 5 && !memcmp(raw_e - 5, "<|\"|>", 5)) {
                    raw_e -= 5;
                } else if (streaming && raw_e > raw_s) {
                    const char * const g4_str_tags[] = { "<|\"|>", "<tool_call|>" };
                    raw_e = raw_s + tools_clamp_partial_tag_span(raw_s, (size_t)(raw_e - raw_s), g4_str_tags, 2);
                    gemma4_trim_span(&raw_s, &raw_e);
                }
            } else {
                gemma4_trim_span(&raw_s, &raw_e);
                if ((size_t)(raw_e - raw_s) >= 2 && raw_s[0] == '"' && raw_e[-1] == '"') {
                    raw_s++;
                    raw_e--;
                }
            }
            tool_call_add_param(call, ks, klen, raw_s, (size_t)(raw_e - raw_s));
        }
    }
    return call->func_name && call->func_name[0] != 0;
}

int tools_gemma4_call_to_json(const char *body, size_t body_len,
                              char *name_out, size_t name_cap,
                              char *json_out, size_t json_cap) {
    if (!body || body_len == 0) return 0;
    tool_call tc = { 0 };
    int rc = gemma4_parse_dsl(body, body_len, 0, &tc, json_out, json_cap);
    if (!rc) {
        tool_call_free(&tc);
        return 0;
    }
    if (name_out && name_cap > 0) {
        snprintf(name_out, name_cap, "%s", tc.func_name ? tc.func_name : "");
    }
    tool_call_free(&tc);
    return 1;
}
