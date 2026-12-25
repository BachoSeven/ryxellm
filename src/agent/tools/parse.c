#define _GNU_SOURCE
#include "tools_int.h"
#include <stdlib.h>
#include <string.h>

char *tools_dup_n(const char *s, size_t len) {
    char *p = malloc(len + 1);
    if (!p) return NULL;
    if (len > 0 && s) memcpy(p, s, len);
    p[len] = 0;
    return p;
}

void tool_call_free(tool_call *call) {
    if (!call) return;
    free(call->func_name);
    for (int i = 0; i < call->n_params; i++) {
        free(call->params[i].name);
        free(call->params[i].value);
    }
    free(call->params);
    memset(call, 0, sizeof *call);
}

int tool_call_set_func(tool_call *call, const char *name, size_t len) {
    if (!call) return -1;
    char *dup = tools_dup_n(name ? name : "", len);
    if (!dup) return -1;
    free(call->func_name);
    call->func_name = dup;
    return 0;
}

int tool_call_add_param(tool_call *call, const char *name, size_t name_len,
                        const char *val, size_t val_len) {
    if (!call) return -1;
    if (call->n_params >= call->cap_params) {
        int ncap = call->cap_params > 0 ? call->cap_params * 2 : 4;
        tool_param *np = realloc(call->params, (size_t)ncap * sizeof(tool_param));
        if (!np) return -1;
        call->params = np;
        call->cap_params = ncap;
    }
    char *dn = tools_dup_n(name ? name : "", name_len);
    char *dv = tools_dup_n(val ? val : "", val_len);
    if (!dn || !dv) {
        free(dn);
        free(dv);
        return -1;
    }
    call->params[call->n_params].name = dn;
    call->params[call->n_params].value = dv;
    call->n_params++;
    return 0;
}

int tool_call_copy(tool_call *dst, const tool_call *src) {
    if (!dst) return -1;
    if (dst == src) return 0;
    tool_call_free(dst);
    if (!src) return 0;
    if (src->func_name && tool_call_set_func(dst, src->func_name, strlen(src->func_name)) != 0) {
        tool_call_free(dst);
        return -1;
    }
    for (int i = 0; i < src->n_params; i++) {
        const char *pn = src->params[i].name ? src->params[i].name : "";
        const char *pv = src->params[i].value ? src->params[i].value : "";
        if (tool_call_add_param(dst, pn, strlen(pn), pv, strlen(pv)) != 0) {
            tool_call_free(dst);
            return -1;
        }
    }
    return 0;
}

static void trim_quotes(char *s) {
    size_t len = strlen(s);
    while (len > 0 && (s[len - 1] == ' ' || s[len - 1] == '\t' || s[len - 1] == '\r' || s[len - 1] == '\n'))
        s[--len] = 0;
    size_t start = 0;
    while (s[start] == ' ' || s[start] == '\t' || s[start] == '\r' || s[start] == '\n') start++;
    if (start > 0) {
        memmove(s, s + start, len - start + 1);
        len -= start;
    }
    if (len >= 2 && ((s[0] == '"' && s[len - 1] == '"') || (s[0] == '\'' && s[len - 1] == '\''))) {
        s[len - 1] = 0;
        memmove(s, s + 1, len - 1);
    }
}

static void normalize_xml_param(tool_param *param) {
    if (strcmp(param->name, "oldString") && strcmp(param->name, "newString")) {
        trim_quotes(param->value);
        return;
    }
    /* Qwen formats multiline parameter bodies with one framing newline. */
    char *value = param->value;
    if (*value == '\n') {
        size_t len = strlen(value);
        if (len > 1 && value[len - 1] == '\n') value[--len] = '\0';
        memmove(value, value + 1, len);
    }
}

size_t tools_clamp_partial_tag_span(const char *s, size_t len, const char * const *tags, int n_tags) {
    size_t best_cut = 0;
    for (int i = 0; i < n_tags; i++) {
        const char *tag = tags[i];
        size_t tlen = strlen(tag);
        size_t max_k = tlen - 1;
        if (max_k > len) max_k = len;
        for (size_t k = max_k; k >= 1; k--) {
            if (!memcmp(s + len - k, tag, k)) {
                if (k > best_cut) best_cut = k;
                break;
            }
        }
    }
    return len - best_cut;
}

static void trim_partial_tag_suffix(char *s, const char * const *tags, int n_tags) {
    if (!s || !*s) return;
    s[tools_clamp_partial_tag_span(s, strlen(s), tags, n_tags)] = 0;
}

/* ---------- Inkling2 JSON tool-call parser ---------- */

static const char *skip_ws(const char *p, const char *end) {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) p++;
    return p;
}

static const char *parse_json_str(const char *p, const char *end, char *out, size_t cap, size_t *len_out) {
    if (p >= end || *p != '"') return NULL;
    p++;
    size_t len = 0;
    while (p < end && *p != '"') {
        char c = *p++;
        if (c == '\\' && p < end) {
            char e = *p++;
            switch (e) {
            case 'n': c = '\n'; break;
            case 'r': c = '\r'; break;
            case 't': c = '\t'; break;
            case 'b': c = '\b'; break;
            case 'f': c = '\f'; break;
            default: c = e; break;
            }
        }
        if (out && len + 1 < cap) out[len] = c;
        len++;
    }
    if (out && cap > 0) out[len < cap ? len : cap - 1] = 0;
    if (len_out) *len_out = len < cap ? len : (cap > 0 ? cap - 1 : 0);
    if (p >= end || *p != '"') return NULL;
    return p + 1;
}

static const char *skip_json_val(const char *p, const char *end) {
    p = skip_ws(p, end);
    if (p >= end) return p;
    if (*p == '"') {
        p++;
        while (p < end && *p != '"') {
            if (*p == '\\' && p + 1 < end) p += 2;
            else p++;
        }
        return p < end ? p + 1 : end;
    }
    if (*p == '{' || *p == '[') {
        char open = *p, close = (open == '{') ? '}' : ']';
        int depth = 0, in_str = 0;
        while (p < end) {
            if (in_str) {
                if (*p == '\\' && p + 1 < end) p += 2;
                else { if (*p == '"') in_str = 0; p++; }
            } else {
                if (*p == '"') in_str = 1;
                else if (*p == open) depth++;
                else if (*p == close && --depth == 0) return p + 1;
                p++;
            }
        }
        return end;
    }
    while (p < end && *p != ',' && *p != '}' && *p != ']' && *p != ' ' && *p != '\t' && *p != '\r' && *p != '\n') p++;
    return p;
}

static int parse_inkling2_json(const char *text, int streaming, tool_call *call) {
    const char *tag = strstr(text, "<|content_invoke_tool_json|>");
    const char *p = tag ? tag + 28 : text;
    const char *end = p + strlen(p);
    if (tag) {
        const char *em = strstr(p, "<|end_message|>");
        if (em) end = em;
        else if (!streaming) return 0;
    }
    p = skip_ws(p, end);
    if (p >= end || *p != '{') return 0;
    p++;
    int has_close = 0;
    while (p < end) {
        p = skip_ws(p, end);
        if (p >= end) break;
        if (*p == '}') { has_close = 1; break; }
        if (*p == ',') { p++; continue; }
        char key[128]; size_t klen = 0;
        const char *np = parse_json_str(p, end, key, sizeof key, &klen);
        if (!np) break;
        p = skip_ws(np, end);
        if (p >= end || *p != ':') break;
        p = skip_ws(p + 1, end);
        if (p >= end) break;
        if (!strcmp(key, "name")) {
            char fn[256]; size_t flen = 0;
            const char *vp = parse_json_str(p, end, fn, sizeof fn, &flen);
            if (!vp) break;
            if (flen > 0) tool_call_set_func(call, fn, flen);
            p = vp;
        } else if ((!strcmp(key, "args") || !strcmp(key, "arguments")) && *p == '{') {
            p++;
            while (p < end) {
                p = skip_ws(p, end);
                if (p >= end) break;
                if (*p == '}') { p++; break; }
                if (*p == ',') { p++; continue; }
                char pk[128]; size_t pklen = 0;
                const char *kp = parse_json_str(p, end, pk, sizeof pk, &pklen);
                if (!kp) break;
                p = skip_ws(kp, end);
                if (p >= end || *p != ':') break;
                p = skip_ws(p + 1, end);
                if (p >= end) break;
                if (*p == '"') {
                    char *vbuf = malloc((size_t)(end - p) + 1);
                    if (!vbuf) break;
                    size_t vlen = 0;
                    const char *vp = parse_json_str(p, end, vbuf, (size_t)(end - p) + 1, &vlen);
                    if (vp || streaming) tool_call_add_param(call, pk, pklen, vbuf, vlen);
                    free(vbuf);
                    if (!vp) break;
                    p = vp;
                } else {
                    const char *vp = skip_json_val(p, end);
                    if (vp > p) tool_call_add_param(call, pk, pklen, p, (size_t)(vp - p));
                    p = vp;
                }
            }
        } else if (strcmp(key, "description") && strcmp(key, "id") &&
                   strcmp(key, "call_id") && strcmp(key, "type")) {
            /* Some Inkling-2 quants emit flat top-level parameters without an "args" wrapper */
            if (*p == '"') {
                char *vbuf = malloc((size_t)(end - p) + 1);
                if (!vbuf) break;
                size_t vlen = 0;
                const char *vp = parse_json_str(p, end, vbuf, (size_t)(end - p) + 1, &vlen);
                if (vp || streaming) tool_call_add_param(call, key, klen, vbuf, vlen);
                free(vbuf);
                if (!vp) break;
                p = vp;
            } else {
                const char *vp = skip_json_val(p, end);
                if (vp > p) tool_call_add_param(call, key, klen, p, (size_t)(vp - p));
                p = vp;
            }
        } else {
            p = skip_json_val(p, end);
        }
    }
    if (!call->func_name || !call->func_name[0]) return 0;
    return (streaming || has_close) ? 1 : 0;
}

/* ---------- XML <function=...><parameter=...> parser ---------- */

static void parse_xml_attr_name(const char *after_tag, const char *limit,
                                const char **name_out, size_t *len_out,
                                const char **gt_out) {
    const char *s = after_tag;
    while (*s == ' ' || *s == '\t') s++;
    if (!strncmp(s, "name", 4)) {
        s += 4;
        while (*s == ' ' || *s == '\t') s++;
    }
    if (*s == '=') s++;
    while (*s == ' ' || *s == '\t' || *s == '"' || *s == '\'') s++;
    const char *e = s;
    while (*e && *e != '>' && *e != ' ' && *e != '"' && *e != '\'' && *e != '\n') e++;
    *name_out = s;
    *len_out = (size_t)(e - s);
    const char *gt = strchr(e, '>');
    if (limit && gt && gt > limit) gt = NULL;
    *gt_out = gt;
}

int tools_parse_call(const char *text, tool_call *call) {
    tool_call_free(call);
    if (!text || !call) return 0;
    const char *ink = strstr(text, "<|content_invoke_tool_json|>");
    if (ink) return parse_inkling2_json(ink, 0, call);
    const char *g4 = strstr(text, "<|tool_call>");
    if (g4) return gemma4_parse_dsl(g4, strlen(g4), 0, call, NULL, 0);

    const char *tc_start = strstr(text, "<tool_call>");
    if (!tc_start) return 0;
    const char *tc_end = strstr(tc_start, "</tool_call>");
    if (!tc_end) return 0;

    const char *fn_tag = strstr(tc_start, "<function");
    if (!fn_tag || fn_tag > tc_end) return 0;
    const char *fn_start, *p;
    size_t fn_len;
    parse_xml_attr_name(fn_tag + 9, tc_end, &fn_start, &fn_len, &p);
    if (fn_len == 0 || !p) return 0;
    if (tool_call_set_func(call, fn_start, fn_len) != 0) return 0;

    const char *fn_close = strstr(fn_start, "</function>");
    int has_fn_close = (fn_close && fn_close <= tc_end);
    if (!has_fn_close) fn_close = tc_end;
    p++;

    while (p < tc_end) {
        const char *param_tag = strstr(p, "<parameter");
        if (!param_tag || param_tag > tc_end) break;
        const char *pname, *val_start;
        size_t pname_len;
        parse_xml_attr_name(param_tag + 10, tc_end, &pname, &pname_len, &val_start);
        if (!val_start) break;
        val_start++;
        const char *val_end = strstr(val_start, "</parameter>");
        int has_param_close = (val_end && val_end <= tc_end);
        if (!has_param_close) {
            const char *next_param = strstr(val_start, "<parameter");
            if (next_param && next_param <= tc_end) val_end = next_param;
            else if (has_fn_close && fn_close >= val_start) val_end = fn_close;
            else val_end = tc_end;
        }
        if (pname_len > 0 && tool_call_add_param(call, pname, pname_len, val_start, (size_t)(val_end - val_start)) == 0) {
            normalize_xml_param(&call->params[call->n_params - 1]);
        }
        p = has_param_close ? val_end + 12 : val_end;
    }
    if (!has_fn_close && call->n_params == 0) return 0;
    return 1;
}

int tools_parse_streaming(const char *text, tool_call *call) {
    tool_call_free(call);
    if (!text || !call) return 0;
    const char *ink = strstr(text, "<|content_invoke_tool_json|>");
    if (ink || (text[0] == '{' && strstr(text, "\"name\""))) {
        return parse_inkling2_json(ink ? ink : text, 1, call);
    }
    const char *g4 = strstr(text, "<|tool_call>");
    if (g4 || !strncmp(text, "call:", 5)) {
        const char *s = g4 ? g4 : text;
        return gemma4_parse_dsl(s, strlen(s), 1, call, NULL, 0);
    }
    const char *tc_start = strstr(text, "<tool_call>");
    if (!tc_start) tc_start = text;

    const char *fn_tag = strstr(tc_start, "<function");
    if (fn_tag) {
        const char *fn_start, *gt;
        size_t fn_len;
        parse_xml_attr_name(fn_tag + 9, NULL, &fn_start, &fn_len, &gt);
        if (fn_len > 0) tool_call_set_func(call, fn_start, fn_len);
    }

    const char *p = tc_start;
    while (*p) {
        const char *param_tag = strstr(p, "<parameter");
        if (!param_tag) break;
        const char *pname, *val_start;
        size_t pname_len;
        parse_xml_attr_name(param_tag + 10, NULL, &pname, &pname_len, &val_start);
        if (val_start) {
            val_start++;
            const char *val_end = strstr(val_start, "</parameter>");
            if (val_end) {
                if (pname_len > 0 && tool_call_add_param(call, pname, pname_len, val_start, (size_t)(val_end - val_start)) == 0) {
                    normalize_xml_param(&call->params[call->n_params - 1]);
                }
                p = val_end + 12;
                continue;
            }
            const char *tc_end = strstr(val_start, "</tool_call>");
            size_t val_len = tc_end ? (size_t)(tc_end - val_start) : strlen(val_start);
            if (pname_len > 0 && tool_call_add_param(call, pname, pname_len, val_start, val_len) == 0) {
                if (!tc_end) {
                    const char * const xml_tags[] = { "</parameter>", "</function>", "</tool_call>", "<parameter" };
                    trim_partial_tag_suffix(call->params[call->n_params - 1].value, xml_tags, 4);
                }
                normalize_xml_param(&call->params[call->n_params - 1]);
            }
            break;
        }
        if (pname_len > 0) tool_call_add_param(call, pname, pname_len, "", 0);
        break;
    }
    return call->func_name && call->func_name[0] != 0;
}

const char *tool_get_param(const tool_call *call, const char *param_name, const char *default_val) {
    if (!call || !param_name) return default_val;
    if (call->func_name && !strcmp(call->func_name, "edit")) {
        const char *canonical = !strcmp(param_name, "old_text") ? "oldString" :
                                !strcmp(param_name, "new_text") ? "newString" :
                                !strcmp(param_name, "replace_all") ? "replaceAll" : NULL;
        if (canonical) {
            const char *value = tool_get_param(call, canonical, NULL);
            if (value) return value;
        }
    }
    for (int i = 0; i < call->n_params; i++) {
        if (call->params[i].name && !strcmp(call->params[i].name, param_name)) {
            return call->params[i].value ? call->params[i].value : "";
        }
    }
    return default_val;
}
