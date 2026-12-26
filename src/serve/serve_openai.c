#define _GNU_SOURCE
#include "serve_openai.h"
#include "tools.h"
#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static json_val *j_parse(const char *src) {
    if (!src) return NULL;
    return json_parse(src, strlen(src));
}
static void jval_free(json_val *v) { free(v); }
static const json_val *j_get(const json_val *obj, const char *key) {
    if (!obj || obj->type != json_type_object || !key) return NULL;
    const struct json_object_s *o = (const struct json_object_s *)obj->payload;
    for (const struct json_object_element_s *e = o->start; e; e = e->next)
        if (strcmp(e->name->string, key) == 0) return e->value;
    return NULL;
}
static const char *j_str(const json_val *v, const char *def) {
    if (!v || v->type != json_type_string) return def;
    const struct json_string_s *s = (const struct json_string_s *)v->payload;
    return s && s->string ? s->string : def;
}
static size_t j_slen(const json_val *v) {
    if (!v || v->type != json_type_string) return 0;
    const struct json_string_s *s = (const struct json_string_s *)v->payload;
    return s ? s->string_size : 0;
}
static int j_arr_len(const json_val *arr) {
    if (!arr || arr->type != json_type_array) return 0;
    return (int)((const struct json_array_s *)arr->payload)->length;
}
static const json_val *j_arr_get(const json_val *arr, int idx) {
    if (!arr || arr->type != json_type_array || idx < 0) return NULL;
    const struct json_array_s *a = (const struct json_array_s *)arr->payload;
    int i = 0;
    for (const struct json_array_element_s *e = a->start; e; e = e->next, i++)
        if (i == idx) return e->value;
    return NULL;
}
/* ---------- message extraction, tool schemas & ChatML formatting ---------- */

int sbuf_append_jval(sbuf *b, const json_val *v) {
    if (!v || v->type == json_type_null) return sbuf_puts(b, "null");
    switch (v->type) {
        case json_type_true:
            return sbuf_puts(b, "true");
        case json_type_false:
            return sbuf_puts(b, "false");
        case json_type_number: {
            const struct json_number_s *n = (const struct json_number_s *)v->payload;
            return sbuf_append(b, n->number, n->number_size);
        }
        case json_type_string: {
            const struct json_string_s *s = (const struct json_string_s *)v->payload;
            return sbuf_append_json_str(b, s->string ? s->string : "", s->string_size);
        }
        case json_type_array: {
            const struct json_array_s *a = (const struct json_array_s *)v->payload;
            if (sbuf_puts(b, "[") != 0) return -1;
            int i = 0;
            for (const struct json_array_element_s *e = a->start; e; e = e->next, i++) {
                if (i > 0 && sbuf_puts(b, ",") != 0) return -1;
                if (sbuf_append_jval(b, e->value) != 0) return -1;
            }
            return sbuf_puts(b, "]");
        }
        case json_type_object: {
            const struct json_object_s *o = (const struct json_object_s *)v->payload;
            if (sbuf_puts(b, "{") != 0) return -1;
            int i = 0;
            for (const struct json_object_element_s *e = o->start; e; e = e->next, i++) {
                if (i > 0 && sbuf_puts(b, ",") != 0) return -1;
                if (sbuf_append_json_str(b, e->name->string, e->name->string_size) != 0) return -1;
                if (sbuf_puts(b, ":") != 0) return -1;
                if (sbuf_append_jval(b, e->value) != 0) return -1;
            }
            return sbuf_puts(b, "}");
        }
        default:
            return sbuf_puts(b, "null");
    }
}

static int sbuf_put_g4_str(sbuf *out, const char *s, size_t n) {
    if (sbuf_puts(out, "<|\"|>") != 0) return -1;
    if (s && n > 0 && sbuf_append(out, s, n) != 0) return -1;
    return sbuf_puts(out, "<|\"|>");
}

static int sbuf_put_upper(sbuf *out, const char *s) {
    for (const char *p = s; p && *p; p++) {
        char c = (char)toupper((unsigned char)*p);
        if (sbuf_append(out, &c, 1) != 0) return -1;
    }
    return 0;
}

static int append_gemma4_arg(sbuf *out, const json_val *v, int escape_keys) {
    if (!v || v->type == json_type_null) return sbuf_puts(out, "null");
    if (v->type == json_type_string) {
        const struct json_string_s *s = (const struct json_string_s *)v->payload;
        return sbuf_put_g4_str(out, s->string, s->string_size);
    }
    if (v->type == json_type_true) return sbuf_puts(out, "true");
    if (v->type == json_type_false) return sbuf_puts(out, "false");
    if (v->type == json_type_number) return sbuf_append_jval(out, v);
    if (v->type == json_type_array) {
        const struct json_array_s *a = (const struct json_array_s *)v->payload;
        if (sbuf_puts(out, "[") != 0) return -1;
        int i = 0;
        for (const struct json_array_element_s *e = a->start; e; e = e->next, i++) {
            if (i > 0 && sbuf_puts(out, ",") != 0) return -1;
            if (append_gemma4_arg(out, e->value, escape_keys) != 0) return -1;
        }
        return sbuf_puts(out, "]");
    }
    if (v->type == json_type_object) {
        const struct json_object_s *o = (const struct json_object_s *)v->payload;
        if (sbuf_puts(out, "{") != 0) return -1;
        int i = 0;
        for (const struct json_object_element_s *e = o->start; e; e = e->next, i++) {
            if (i > 0 && sbuf_puts(out, ",") != 0) return -1;
            const char *k = e->name->string ? e->name->string : "";
            size_t kl = e->name->string_size;
            if (escape_keys) { if (sbuf_put_g4_str(out, k, kl) != 0) return -1; }
            else { if (sbuf_append(out, k, kl) != 0) return -1; }
            if (sbuf_puts(out, ":") != 0) return -1;
            if (append_gemma4_arg(out, e->value, escape_keys) != 0) return -1;
        }
        return sbuf_puts(out, "}");
    }
    return 0;
}

static int append_gemma4_schema_obj(sbuf *out, const json_val *obj) {
    if (!obj || obj->type != json_type_object) return 0;
    const json_val *props = j_get(obj, "properties");
    const json_val *req = j_get(obj, "required");
    const char *ptype = j_str(j_get(obj, "type"), NULL);
    const char *desc = j_str(j_get(obj, "description"), NULL);
    int comma = 0;
    if (sbuf_puts(out, "{") != 0) return -1;
    if (desc) {
        if (sbuf_puts(out, "description:") != 0 || sbuf_put_g4_str(out, desc, strlen(desc)) != 0) return -1;
        comma = 1;
    }
    if (props && props->type == json_type_object) {
        const struct json_object_s *po = (const struct json_object_s *)props->payload;
        if (comma && sbuf_puts(out, ",") != 0) return -1;
        if (sbuf_puts(out, "properties:{") != 0) return -1;
        int i = 0;
        for (const struct json_object_element_s *e = po->start; e; e = e->next, i++) {
            if (i > 0 && sbuf_puts(out, ",") != 0) return -1;
            if (sbuf_append(out, e->name->string, e->name->string_size) != 0 || sbuf_puts(out, ":") != 0) return -1;
            if (append_gemma4_schema_obj(out, e->value) != 0) return -1;
        }
        if (sbuf_puts(out, "}") != 0) return -1;
        comma = 1;
    }
    if (req && req->type == json_type_array) {
        const struct json_array_s *ra = (const struct json_array_s *)req->payload;
        if (ra->length > 0) {
            if (comma && sbuf_puts(out, ",") != 0) return -1;
            if (sbuf_puts(out, "required:[") != 0) return -1;
            int i = 0;
            for (const struct json_array_element_s *e = ra->start; e; e = e->next, i++) {
                const char *rs = j_str(e->value, NULL);
                if (i > 0 && sbuf_puts(out, ",") != 0) return -1;
                if (rs && sbuf_put_g4_str(out, rs, strlen(rs)) != 0) return -1;
            }
            if (sbuf_puts(out, "]") != 0) return -1;
            comma = 1;
        }
    }
    if (ptype) {
        if (comma && sbuf_puts(out, ",") != 0) return -1;
        if (sbuf_puts(out, "type:<|\"|>") != 0 || sbuf_put_upper(out, ptype) != 0 || sbuf_puts(out, "<|\"|>") != 0) return -1;
    }
    return sbuf_puts(out, "}");
}

static int append_tools_schema(sbuf *out, const json_val *tools, xellm_chat_style style) {
    if (!tools || tools->type != json_type_array) return 0;
    const struct json_array_s *ta = (const struct json_array_s *)tools->payload;
    if (ta->length == 0) return 0;
    if (style == XELLM_CHAT_GEMMA4) {
        for (const struct json_array_element_s *e = ta->start; e; e = e->next) {
            const json_val *el = e->value;
            if (!el || el->type != json_type_object) continue;
            const json_val *fn = j_get(el, "function");
            if (!fn || fn->type != json_type_object) fn = el;
            const char *name = j_str(j_get(fn, "name"), NULL);
            const char *desc = j_str(j_get(fn, "description"), "");
            const json_val *params = j_get(fn, "parameters");
            if (!name || !*name) continue;
            if (sbuf_printf(out, "<|tool>declaration:%s{description:", name) != 0) return -1;
            if (sbuf_put_g4_str(out, desc, strlen(desc)) != 0) return -1;
            if (params && params->type == json_type_object) {
                if (sbuf_puts(out, ",parameters:") != 0 || append_gemma4_schema_obj(out, params) != 0) return -1;
            }
            if (sbuf_puts(out, "}<tool|>") != 0) return -1;
        }
        return 0;
    }
    if (style == XELLM_CHAT_QWEN35) {
        if (sbuf_puts(out, "# Tools\n\nYou have access to the following functions:\n\n") != 0) return -1;
    } else if (style == XELLM_CHAT_QWEN4) {
        if (sbuf_puts(out, "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n") != 0) return -1;
    }
    if (sbuf_puts(out, "<tools>\n") != 0) return -1;
    for (const struct json_array_element_s *e = ta->start; e; e = e->next) {
        const json_val *el = e->value;
        if (!el || el->type != json_type_object) continue;
        const json_val *fn = j_get(el, "function");
        if (!fn || fn->type != json_type_object) fn = el;
        if (sbuf_append_jval(out, fn) != 0) return -1;
        if (sbuf_puts(out, "\n") != 0) return -1;
    }
    if (style == XELLM_CHAT_QWEN35) {
        return sbuf_puts(out,
            "</tools>\n\n"
            "If you choose to call a function only reply in the following format with NO suffix:\n\n"
            "<tool_call>\n<function=example_function>\n<parameter=example_parameter>\nvalue\n"
            "</parameter>\n</function>\n</tool_call>\n\n"
            "<IMPORTANT>\nReminder:\n"
            "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n"
            "- Required parameters MUST be specified\n"
            "- You may provide optional extra parameters\n"
            "- You MUST NOT include any other text in the response if you call a function\n"
            "</IMPORTANT>\n");
    }
    if (style == XELLM_CHAT_QWEN4) {
        return sbuf_puts(out,
            "</tools>\n\n"
            "If you choose to call a function, use exactly this format:\n"
            "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n"
            "</parameter>\n</function>\n</tool_call>");
    }
    return sbuf_puts(out, "</tools>\n");
}

static int append_assistant_tool_calls(sbuf *out, const json_val *tool_calls, xellm_chat_style style) {
    if (!tool_calls || tool_calls->type != json_type_array) return 0;
    const struct json_array_s *ta = (const struct json_array_s *)tool_calls->payload;
    for (const struct json_array_element_s *te = ta->start; te; te = te->next) {
        const json_val *tc = te->value;
        if (!tc || tc->type != json_type_object) continue;
        const json_val *fn = j_get(tc, "function");
        const char *name = fn ? j_str(j_get(fn, "name"), NULL) : j_str(j_get(tc, "name"), NULL);
        if (!name || !*name) continue;
        const json_val *args_v = fn ? j_get(fn, "arguments") : j_get(tc, "arguments");
        json_val *parsed_args = NULL;
        const json_val *args_obj = NULL;
        if (args_v && args_v->type == json_type_string) {
            const struct json_string_s *as = (const struct json_string_s *)args_v->payload;
            if (as && as->string) {
                parsed_args = j_parse(as->string);
                if (parsed_args && parsed_args->type == json_type_object) args_obj = parsed_args;
            }
        } else if (args_v && args_v->type == json_type_object) {
            args_obj = args_v;
        }
        if (style == XELLM_CHAT_GEMMA4) {
            sbuf_printf(out, "<|tool_call>call:%s{", name);
            if (args_obj) {
                const struct json_object_s *ao = (const struct json_object_s *)args_obj->payload;
                int k = 0;
                for (const struct json_object_element_s *ae = ao->start; ae; ae = ae->next, k++) {
                    const char *pkey = ae->name->string;
                    const json_val *pval = ae->value;
                    if (!pkey || !pval) continue;
                    if (k > 0) sbuf_puts(out, ",");
                    sbuf_printf(out, "%s:", pkey);
                    append_gemma4_arg(out, pval, 1);
                }
            } else if (args_v && args_v->type == json_type_string) {
                const struct json_string_s *as_s = (const struct json_string_s *)args_v->payload;
                if (as_s && as_s->string) {
                    const char *as = as_s->string;
                    size_t al = as_s->string_size;
                    while (al > 0 && isspace((unsigned char)*as)) { as++; al--; }
                    while (al > 0 && isspace((unsigned char)as[al - 1])) al--;
                    if (al >= 2 && as[0] == '{' && as[al - 1] == '}') { as++; al -= 2; }
                    sbuf_append(out, as, al);
                }
            }
            sbuf_puts(out, "}<tool_call|>");
        } else {
            sbuf_printf(out, "<tool_call>\n<function=%s>\n", name);
            if (args_obj) {
                const struct json_object_s *ao = (const struct json_object_s *)args_obj->payload;
                for (const struct json_object_element_s *ae = ao->start; ae; ae = ae->next) {
                    const char *pkey = ae->name->string;
                    const json_val *pval = ae->value;
                    if (!pkey || !pval) continue;
                    sbuf_printf(out, "<parameter=%s>\n", pkey);
                    if (pval->type == json_type_string) {
                        const struct json_string_s *ps = (const struct json_string_s *)pval->payload;
                        if (ps && ps->string && ps->string_size > 0) sbuf_append(out, ps->string, ps->string_size);
                    } else {
                        sbuf_append_jval(out, pval);
                    }
                    sbuf_puts(out, "\n</parameter>\n");
                }
            }
            sbuf_puts(out, "</function>\n</tool_call>\n");
        }
        jval_free(parsed_args);
    }
    return 0;
}


static int append_message_content_ex(sbuf *out, const json_val *content, serve_images *imgs, xellm_chat_style style) {
    if (!content || content->type == json_type_null) return 0;
    if (content->type == json_type_string) {
        const struct json_string_s *s = (const struct json_string_s *)content->payload;
        return sbuf_append(out, s->string, s->string_size);
    }
    if (content->type == json_type_array) {
        const xellm_chat_img_fmt *img_fmt = xellm_get_chat_img_fmt(style);
        const struct json_array_s *a = (const struct json_array_s *)content->payload;
        for (const struct json_array_element_s *e = a->start; e; e = e->next) {
            const json_val *part = e->value;
            if (!part) continue;
            if (part->type == json_type_string) {
                const struct json_string_s *s = (const struct json_string_s *)part->payload;
                if (sbuf_append(out, s->string, s->string_size) != 0) return -1;
            } else if (part->type == json_type_object) {
                const char *ptype = j_str(j_get(part, "type"), "text");
                if (!strcmp(ptype, "text") || !strcmp(ptype, "input_text")) {
                    const json_val *txt = j_get(part, "text");
                    if (txt && txt->type == json_type_string) {
                        const struct json_string_s *s = (const struct json_string_s *)txt->payload;
                        if (sbuf_append(out, s->string, s->string_size) != 0) return -1;
                    }
                } else if (!strcmp(ptype, "image_url") || !strcmp(ptype, "input_image")) {
                    const json_val *iu = j_get(part, "image_url");
                    const char *url = NULL;
                    if (iu && iu->type == json_type_object) url = j_str(j_get(iu, "url"), NULL);
                    else if (iu && iu->type == json_type_string) url = j_str(iu, NULL);
                    if (url && imgs && imgs->n < 16) {
                        imgs->urls[imgs->n++] = url;
                        if (sbuf_printf(out, "%s%s%s", img_fmt->img_open, img_fmt->img_placeholder, img_fmt->img_close) != 0)
                            return -1;
                    }
                }
            }
        }
        return 0;
    }
    return 0;
}

static int append_message_content(sbuf *out, const json_val *content) {
    return append_message_content_ex(out, content, NULL, XELLM_CHAT_CHATML);
}

static const char *find_tool_name_for_msg(const json_val *messages, int tool_idx) {
    const json_val *tmsg = j_arr_get(messages, tool_idx);
    const char *explicit_name = j_str(j_get(tmsg, "name"), NULL);
    if (explicit_name && *explicit_name) return explicit_name;
    const char *tcid = j_str(j_get(tmsg, "tool_call_id"), NULL);
    for (int j = tool_idx - 1; j >= 0; j--) {
        const json_val *pm = j_arr_get(messages, j);
        if (!pm || pm->type != json_type_object) continue;
        const char *r = j_str(j_get(pm, "role"), "");
        if (!strcmp(r, "tool")) continue;
        if (!strcmp(r, "assistant")) {
            const json_val *tcs = j_get(pm, "tool_calls");
            if (tcs && tcs->type == json_type_array) {
                const struct json_array_s *ta = (const struct json_array_s *)tcs->payload;
                for (const struct json_array_element_s *te = ta->start; te; te = te->next) {
                    const json_val *tc = te->value;
                    const char *id = j_str(j_get(tc, "id"), NULL);
                    if (!tcid || (id && !strcmp(id, tcid))) {
                        const json_val *fn = j_get(tc, "function");
                        const char *nm = fn ? j_str(j_get(fn, "name"), NULL) : j_str(j_get(tc, "name"), NULL);
                        if (nm && *nm) return nm;
                    }
                }
            }
        }
        break;
    }
    return "unknown";
}

static int build_gemma4_prompt(const char *sys_prompt, const json_val *tools, const json_val *messages, int think,
                               sbuf *prompt_out, size_t *prefix_chars_out, serve_images *imgs,
                               int *gen_in_think_out) {
    int has_req_tools = (j_arr_len(tools) > 0);
    int n_msgs = j_arr_len(messages);
    int first_is_sys = 0;
    const json_val *m0 = j_arr_get(messages, 0);
    if (m0 && m0->type == json_type_object) {
        const char *r0 = j_str(j_get(m0, "role"), "");
        if (!strcmp(r0, "system") || !strcmp(r0, "developer")) first_is_sys = 1;
    }
    int start_idx = first_is_sys ? 1 : 0;
    int has_sys_text = (sys_prompt && *sys_prompt) || first_is_sys;
    if (think || has_req_tools || has_sys_text) {
        sbuf_puts(prompt_out, "<|turn>system\n");
        if (think) sbuf_puts(prompt_out, "<|think|>\n");
        if (first_is_sys) {
            if (append_message_content_ex(prompt_out, j_get(m0, "content"), imgs, XELLM_CHAT_GEMMA4) != 0) return -1;
        } else if (sys_prompt && *sys_prompt) {
            sbuf_puts(prompt_out, sys_prompt);
        }
        if (has_req_tools) append_tools_schema(prompt_out, tools, XELLM_CHAT_GEMMA4);
        sbuf_puts(prompt_out, "<turn|>\n");
        if (prefix_chars_out && start_idx == 1) *prefix_chars_out = prompt_out->len;
    }

    int last_user_idx = -1;
    for (int i = start_idx; i < n_msgs; i++) {
        const json_val *m = j_arr_get(messages, i);
        if (m && m->type == json_type_object && !strcmp(j_str(j_get(m, "role"), ""), "user")) last_user_idx = i;
    }

    const char *prev_role = "";
    const char *last_role = "";
    for (int i = start_idx; i < n_msgs; i++) {
        if (i == n_msgs - 1 && i > start_idx && prefix_chars_out) {
            *prefix_chars_out = prompt_out->len;
        }
        const json_val *msg = j_arr_get(messages, i);
        if (!msg || msg->type != json_type_object) return -1;
        const char *role = j_str(j_get(msg, "role"), "user");
        const json_val *next_msg = (i + 1 < n_msgs) ? j_arr_get(messages, i + 1) : NULL;
        const char *next_role = (next_msg && next_msg->type == json_type_object)
            ? j_str(j_get(next_msg, "role"), "user") : NULL;

        if (!strcmp(role, "tool")) {
            if (strcmp(prev_role, "assistant") != 0 && strcmp(prev_role, "tool") != 0) {
                sbuf_puts(prompt_out, "<|turn>model\n");
            }
            const char *tname = find_tool_name_for_msg(messages, i);
            sbuf tc_c;
            sbuf_init(&tc_c);
            sbuf_puts(&tc_c, "");
            append_message_content(&tc_c, j_get(msg, "content"));
            sbuf_printf(prompt_out, "<|tool_response>response:%s{value:", tname);
            sbuf_put_g4_str(prompt_out, tc_c.data, tc_c.len);
            sbuf_puts(prompt_out, "}<tool_response|>");
            sbuf_free(&tc_c);
            if (next_role && strcmp(next_role, "tool") != 0 && strcmp(next_role, "assistant") != 0) {
                sbuf_puts(prompt_out, "<turn|>\n");
            }
        } else if (!strcmp(role, "assistant")) {
            if (strcmp(prev_role, "assistant") != 0 && strcmp(prev_role, "tool") != 0) {
                sbuf_puts(prompt_out, "<|turn>model\n");
            }
            const json_val *reasoning = j_get(msg, "reasoning_content");
            if (!reasoning) reasoning = j_get(msg, "thinking");
            if (i > last_user_idx && reasoning && reasoning->type == json_type_string) {
                const struct json_string_s *rs = (const struct json_string_s *)reasoning->payload;
                if (rs && rs->string_size > 0) {
                    sbuf_puts(prompt_out, "<|channel>thought\n");
                    sbuf_append(prompt_out, rs->string, rs->string_size);
                    sbuf_puts(prompt_out, "\n<channel|>");
                }
            }
            if (append_message_content_ex(prompt_out, j_get(msg, "content"), imgs, XELLM_CHAT_GEMMA4) != 0) return -1;
            const json_val *tcs = j_get(msg, "tool_calls");
            int has_tcs = (j_arr_len(tcs) > 0);
            if (has_tcs) append_assistant_tool_calls(prompt_out, tcs, XELLM_CHAT_GEMMA4);
            if (!next_role || (strcmp(next_role, "tool") != 0 && strcmp(next_role, "assistant") != 0)) {
                sbuf_puts(prompt_out, "<turn|>\n");
            }
        } else {
            const char *g4_role = (!strcmp(role, "developer")) ? "system" : role;
            sbuf_printf(prompt_out, "<|turn>%s\n", g4_role);
            if (append_message_content_ex(prompt_out, j_get(msg, "content"), imgs, XELLM_CHAT_GEMMA4) != 0) return -1;
            sbuf_puts(prompt_out, "<turn|>\n");
        }
        prev_role = role;
        last_role = role;
    }

    if (!strcmp(last_role, "tool")) {
        if (think) sbuf_puts(prompt_out, "<|channel>thought\n");
        if (gen_in_think_out) *gen_in_think_out = think ? 1 : 0;
    } else {
        sbuf_puts(prompt_out, "<|turn>model\n");
        if (!think) sbuf_puts(prompt_out, "<|channel>thought\n<channel|>");
        if (gen_in_think_out) *gen_in_think_out = 0;
    }
    return 0;
}

static const char *req_reasoning_effort(const json_val *root) {
    if (!root) return NULL;
    const char *eff = j_str(j_get(root, "reasoning_effort"), NULL);
    if (eff && *eff) return eff;
    const json_val *r = j_get(root, "reasoning");
    if (r && r->type == json_type_object) {
        eff = j_str(j_get(r, "effort"), NULL);
        if (eff && *eff) return eff;
    }
    return NULL;
}

static int build_inkling2_prompt(const char *sys_prompt, const json_val *tools, const json_val *messages,
                                 const char *effort_val,
                                 sbuf *prompt_out, size_t *prefix_chars_out, serve_images *imgs,
                                 int *gen_in_think_out) {
    int n_msgs = j_arr_len(messages);
    if (n_msgs == 0) return -1;
    if (prefix_chars_out) *prefix_chars_out = 0;
    if (gen_in_think_out) *gen_in_think_out = 0;

    if (tools && tools->type == json_type_array) {
        const struct json_array_s *ta = (const struct json_array_s *)tools->payload;
        if (ta->length > 0) {
            sbuf_puts(prompt_out, "<|message_system|>tool_declare<|content_xml|>[");
            int first = 1;
            for (const struct json_array_element_s *e = ta->start; e; e = e->next) {
                const json_val *el = e->value;
                if (!el || el->type != json_type_object) continue;
                const json_val *fn = j_get(el, "function");
                if (!fn || fn->type != json_type_object) fn = el;
                const char *name = j_str(j_get(fn, "name"), NULL);
                if (!name || !*name) continue;
                const char *desc = j_str(j_get(fn, "description"), "");
                const json_val *params = j_get(fn, "parameters");
                const char *ttype = j_str(j_get(el, "type"), "function");
                if (!first) sbuf_puts(prompt_out, ",");
                first = 0;
                sbuf_puts(prompt_out, "{\"description\":");
                sbuf_append_json_str(prompt_out, desc, strlen(desc));
                sbuf_puts(prompt_out, ",\"name\":");
                sbuf_append_json_str(prompt_out, name, strlen(name));
                sbuf_puts(prompt_out, ",\"parameters\":");
                if (params && params->type == json_type_object) sbuf_append_jval(prompt_out, params);
                else sbuf_puts(prompt_out, "{}");
                sbuf_puts(prompt_out, ",\"type\":");
                sbuf_append_json_str(prompt_out, ttype, strlen(ttype));
                sbuf_puts(prompt_out, "}");
            }
            sbuf_puts(prompt_out, "]<|end_message|>");
        }
    }

    int effort_emitted = 0;
    int first_is_sys = 0;
    const json_val *m0 = j_arr_get(messages, 0);
    if (m0 && m0->type == json_type_object) {
        const char *r0 = j_str(j_get(m0, "role"), "");
        if (!strcmp(r0, "system") || !strcmp(r0, "developer")) first_is_sys = 1;
    }
    if (!first_is_sys && sys_prompt && *sys_prompt) {
        sbuf_puts(prompt_out, "<|message_system|><|content_text|>");
        sbuf_puts(prompt_out, sys_prompt);
        sbuf_puts(prompt_out, "<|end_message|>");
        if (prefix_chars_out) *prefix_chars_out = prompt_out->len;
    }

    for (int i = 0; i < n_msgs; i++) {
        if (i == n_msgs - 1 && i > 0 && prefix_chars_out) *prefix_chars_out = prompt_out->len;
        const json_val *msg = j_arr_get(messages, i);
        if (!msg || msg->type != json_type_object) return -1;
        const char *role = j_str(j_get(msg, "role"), "user");
        if (!strcmp(role, "developer")) role = "system";

        if (!effort_emitted && strcmp(role, "system") != 0) {
            sbuf_printf(prompt_out, "<|message_system|><|content_text|>Thinking effort level: %s<|end_message|>",
                        (effort_val && *effort_val) ? effort_val : "0");
            effort_emitted = 1;
        }

        if (!strcmp(role, "system")) {
            sbuf_puts(prompt_out, "<|message_system|><|content_text|>");
            if (append_message_content(prompt_out, j_get(msg, "content")) != 0) return -1;
            sbuf_puts(prompt_out, "<|end_message|>");
        } else if (!strcmp(role, "user")) {
            const json_val *content = j_get(msg, "content");
            if (content && content->type == json_type_array) {
                const xellm_chat_img_fmt *img_fmt = xellm_get_chat_img_fmt(XELLM_CHAT_INKLING2);
                const struct json_array_s *a = (const struct json_array_s *)content->payload;
                for (const struct json_array_element_s *e = a->start; e; e = e->next) {
                    const json_val *part = e->value;
                    if (!part) continue;
                    if (part->type == json_type_string) {
                        const struct json_string_s *s = (const struct json_string_s *)part->payload;
                        sbuf_puts(prompt_out, "<|message_user|><|content_text|>");
                        sbuf_append(prompt_out, s->string, s->string_size);
                        sbuf_puts(prompt_out, "<|end_message|>");
                    } else if (part->type == json_type_object) {
                        const char *ptype = j_str(j_get(part, "type"), "text");
                        if (!strcmp(ptype, "text") || !strcmp(ptype, "input_text")) {
                            const json_val *txt = j_get(part, "text");
                            if (txt && txt->type == json_type_string) {
                                const struct json_string_s *s = (const struct json_string_s *)txt->payload;
                                sbuf_puts(prompt_out, "<|message_user|><|content_text|>");
                                sbuf_append(prompt_out, s->string, s->string_size);
                                sbuf_puts(prompt_out, "<|end_message|>");
                            }
                        } else if (!strcmp(ptype, "image_url") || !strcmp(ptype, "input_image")) {
                            const json_val *iu = j_get(part, "image_url");
                            const char *url = NULL;
                            if (iu && iu->type == json_type_object) url = j_str(j_get(iu, "url"), NULL);
                            else if (iu && iu->type == json_type_string) url = j_str(iu, NULL);
                            if (url && imgs && imgs->n < 16) {
                                imgs->urls[imgs->n++] = url;
                                sbuf_printf(prompt_out, "<|message_user|>%s%s%s",
                                            img_fmt->img_open, img_fmt->img_placeholder, img_fmt->img_close);
                            }
                        }
                    }
                }
            } else {
                sbuf_puts(prompt_out, "<|message_user|><|content_text|>");
                if (append_message_content(prompt_out, content) != 0) return -1;
                sbuf_puts(prompt_out, "<|end_message|>");
            }
        } else if (!strcmp(role, "tool")) {
            const char *tname = j_str(j_get(msg, "name"), "");
            sbuf_printf(prompt_out, "<|message_tool|>%s<|content_text|>", tname);
            if (append_message_content(prompt_out, j_get(msg, "content")) != 0) return -1;
            sbuf_puts(prompt_out, "<|end_message|>");
        } else if (!strcmp(role, "assistant")) {
            const json_val *reasoning = j_get(msg, "reasoning_content");
            if (!reasoning) reasoning = j_get(msg, "thinking");
            if (reasoning && reasoning->type == json_type_string && j_slen(reasoning) > 0) {
                sbuf_puts(prompt_out, "<|message_model|><|content_thinking|>");
                sbuf_append(prompt_out, j_str(reasoning, ""), j_slen(reasoning));
                sbuf_puts(prompt_out, "<|end_message|>");
            }
            const json_val *tcs = j_get(msg, "tool_calls");
            int has_tcs = (j_arr_len(tcs) > 0);
            sbuf ac; sbuf_init(&ac); sbuf_puts(&ac, "");
            if (append_message_content(&ac, j_get(msg, "content")) != 0) { sbuf_free(&ac); return -1; }
            if (ac.len > 0 || (!has_tcs && (!reasoning || j_slen(reasoning) == 0))) {
                sbuf_puts(prompt_out, "<|message_model|><|content_text|>");
                sbuf_append(prompt_out, ac.data, ac.len);
                sbuf_puts(prompt_out, "<|end_message|>");
            }
            sbuf_free(&ac);
            if (has_tcs) {
                const struct json_array_s *ta = (const struct json_array_s *)tcs->payload;
                for (const struct json_array_element_s *te = ta->start; te; te = te->next) {
                    const json_val *tc = te->value;
                    if (!tc || tc->type != json_type_object) continue;
                    const json_val *fn = j_get(tc, "function");
                    const char *name = fn ? j_str(j_get(fn, "name"), NULL) : j_str(j_get(tc, "name"), NULL);
                    if (!name || !*name) continue;
                    const json_val *av = fn ? j_get(fn, "arguments") : j_get(tc, "arguments");
                    sbuf_printf(prompt_out, "<|message_model|>%s<|content_invoke_tool_json|>{\"name\":", name);
                    sbuf_append_json_str(prompt_out, name, strlen(name));
                    sbuf_puts(prompt_out, ",\"args\":");
                    if (av && av->type == json_type_object) sbuf_append_jval(prompt_out, av);
                    else if (av && av->type == json_type_string && j_str(av, NULL) && j_str(av, "")[0] == '{')
                        sbuf_append(prompt_out, j_str(av, ""), j_slen(av));
                    else sbuf_puts(prompt_out, "{}");
                    sbuf_puts(prompt_out, "}<|end_message|>");
                }
            }
            sbuf_puts(prompt_out, "<|content_model_end_sampling|>");
        }
    }
    if (!effort_emitted) {
        sbuf_printf(prompt_out, "<|message_system|><|content_text|>Thinking effort level: %s<|end_message|>",
                    (effort_val && *effort_val) ? effort_val : "0");
    }
    sbuf_puts(prompt_out, "<|message_model|>");
    return 0;
}

int build_chatml_prompt_ex(const char *sys_prompt, xellm_chat_style style, const json_val *root, const json_val *messages, int think,
                                  sbuf *prompt_out, size_t *prefix_chars_out, serve_images *imgs,
                                  int *gen_in_think_out) {
    int n_msgs = j_arr_len(messages);
    if (n_msgs == 0) return -1;
    if (prefix_chars_out) *prefix_chars_out = 0;

    xellm_think_cfg tcfg;
    xellm_think_init(&tcfg, style, think, req_reasoning_effort(root), -1);
    think = tcfg.enabled;

    const json_val *tools = root ? j_get(root, "tools") : NULL;
    if (style == XELLM_CHAT_GEMMA4) {
        return build_gemma4_prompt(sys_prompt, tools, messages, think, prompt_out, prefix_chars_out, imgs, gen_in_think_out);
    }
    if (style == XELLM_CHAT_INKLING2) {
        return build_inkling2_prompt(sys_prompt, tools, messages, tcfg.effort_val, prompt_out, prefix_chars_out, imgs, gen_in_think_out);
    }
    if (gen_in_think_out) *gen_in_think_out = think ? 1 : 0;

    int has_req_tools = (j_arr_len(tools) > 0);

    int first_is_sys = 0;
    const json_val *m0 = j_arr_get(messages, 0);
    if (m0 && m0->type == json_type_object) {
        const char *r0 = j_str(j_get(m0, "role"), "");
        if (!strcmp(r0, "system") || !strcmp(r0, "developer")) first_is_sys = 1;
    }

    if (style == XELLM_CHAT_QWEN4) {
        sbuf_puts(prompt_out, "<|im_start|>system\n");
        sbuf_puts(prompt_out, xellm_qwen4_effort_marker(tcfg.effort_val));
        if (has_req_tools) {
            sbuf_puts(prompt_out, "\n\n");
            append_tools_schema(prompt_out, tools, style);
        }
        if (!first_is_sys && sys_prompt && *sys_prompt) {
            sbuf_puts(prompt_out, "\n\n");
            sbuf_puts(prompt_out, sys_prompt);
        }
        sbuf_puts(prompt_out, "<|im_end|>\n");
        if (prefix_chars_out) *prefix_chars_out = prompt_out->len;
    } else if (!first_is_sys && ((sys_prompt && *sys_prompt) || has_req_tools)) {
        sbuf_puts(prompt_out, "<|im_start|>system\n");
        if (has_req_tools) {
            append_tools_schema(prompt_out, tools, style);
        }
        if (sys_prompt && *sys_prompt) {
            if (style == XELLM_CHAT_QWEN35 && has_req_tools) sbuf_puts(prompt_out, "\n");
            sbuf_puts(prompt_out, sys_prompt);
        }
        sbuf_puts(prompt_out, "<|im_end|>\n");
        if (prefix_chars_out) *prefix_chars_out = prompt_out->len;
    }

    int in_qwen_tool_group = 0;
    for (int i = 0; i < n_msgs; i++) {
        if (i == n_msgs - 1 && i > 0 && prefix_chars_out) {
            *prefix_chars_out = prompt_out->len;
        }
        const json_val *msg = j_arr_get(messages, i);
        if (!msg || msg->type != json_type_object) return -1;
        const char *role = j_str(j_get(msg, "role"), "user");
        if (!strcmp(role, "developer")) role = "system";

        if (style == XELLM_CHAT_QWEN35 && !strcmp(role, "tool")) {
            if (!in_qwen_tool_group) {
                sbuf_puts(prompt_out, "<|im_start|>user\n");
                in_qwen_tool_group = 1;
            } else {
                sbuf_puts(prompt_out, "\n");
            }
            sbuf tc_c;
            sbuf_init(&tc_c);
            sbuf_puts(&tc_c, "");
            append_message_content(&tc_c, j_get(msg, "content"));
            int already_wrapped = (tc_c.len >= 15 && tc_c.data && !strncmp(tc_c.data, "<tool_response>", 15));
            if (!already_wrapped) sbuf_puts(prompt_out, "<tool_response>\n");
            if (tc_c.len > 0) {
                sbuf_append(prompt_out, tc_c.data, tc_c.len);
                if (!already_wrapped && tc_c.data[tc_c.len - 1] != '\n') sbuf_puts(prompt_out, "\n");
            }
            if (!already_wrapped) sbuf_puts(prompt_out, "</tool_response>");
            sbuf_free(&tc_c);
            const char *next_role = NULL;
            const json_val *next_msg = (i + 1 < n_msgs) ? j_arr_get(messages, i + 1) : NULL;
            if (next_msg && next_msg->type == json_type_object) {
                next_role = j_str(j_get(next_msg, "role"), "user");
            }
            if (!next_role || strcmp(next_role, "tool") != 0) {
                sbuf_puts(prompt_out, "<|im_end|>\n");
                in_qwen_tool_group = 0;
            }
            continue;
        }

        sbuf_printf(prompt_out, "<|im_start|>%s\n", role);
        if (i == 0 && first_is_sys && has_req_tools && style != XELLM_CHAT_QWEN4) {
            sbuf sys_c;
            sbuf_init(&sys_c);
            sbuf_puts(&sys_c, "");
            append_message_content(&sys_c, j_get(msg, "content"));
            if (!strstr(sys_c.data, "<tools>")) {
                append_tools_schema(prompt_out, tools, style);
                if (style == XELLM_CHAT_QWEN35 && sys_c.len > 0) sbuf_puts(prompt_out, "\n");
            }
            if (sys_c.len > 0) sbuf_append(prompt_out, sys_c.data, sys_c.len);
            sbuf_free(&sys_c);
            sbuf_puts(prompt_out, "<|im_end|>\n");
            continue;
        }
        const json_val *reasoning = j_get(msg, "reasoning_content");
        if (!reasoning) reasoning = j_get(msg, "thinking");
        if (!strcmp(role, "assistant") && reasoning && reasoning->type == json_type_string && j_slen(reasoning) > 0) {
            const char *rs = j_str(reasoning, "");
            size_t rl = j_slen(reasoning);
            if (style == XELLM_CHAT_QWEN35) {
                sbuf_puts(prompt_out, "<think>\n");
                sbuf_append(prompt_out, rs, rl);
                sbuf_puts(prompt_out, "\n</think>\n\n");
            } else {
                sbuf_puts(prompt_out, "<think>");
                sbuf_append(prompt_out, rs, rl);
                sbuf_puts(prompt_out, "</think>");
            }
        }
        if (!strcmp(role, "tool")) {
            sbuf tc_c;
            sbuf_init(&tc_c);
            sbuf_puts(&tc_c, "");
            append_message_content(&tc_c, j_get(msg, "content"));
            if (style == XELLM_CHAT_QWEN4) {
                if (tc_c.len > 0) {
                    sbuf_append(prompt_out, tc_c.data, tc_c.len);
                    if (tc_c.data[tc_c.len - 1] != '\n') sbuf_puts(prompt_out, "\n");
                } else {
                    sbuf_puts(prompt_out, "\n");
                }
            } else {
                int already_wrapped = (tc_c.len >= 15 && tc_c.data && !strncmp(tc_c.data, "<tool_response>", 15));
                if (!already_wrapped) sbuf_puts(prompt_out, "<tool_response>\n");
                if (tc_c.len > 0) {
                    sbuf_append(prompt_out, tc_c.data, tc_c.len);
                    if (!already_wrapped && tc_c.data[tc_c.len - 1] != '\n') sbuf_puts(prompt_out, "\n");
                }
                if (!already_wrapped) sbuf_puts(prompt_out, "</tool_response>");
            }
            sbuf_free(&tc_c);
        } else {
            if (append_message_content_ex(prompt_out, j_get(msg, "content"), imgs, style) != 0) return -1;
            if (!strcmp(role, "assistant")) {
                append_assistant_tool_calls(prompt_out, j_get(msg, "tool_calls"), style);
            }
        }
        sbuf_puts(prompt_out, "<|im_end|>\n");
    }

    if (style == XELLM_CHAT_QWEN35) {
        sbuf_puts(prompt_out, think ? "<|im_start|>assistant\n<think>\n"
                                    : "<|im_start|>assistant\n<think>\n\n</think>\n\n");
    } else if (think) {
        sbuf_puts(prompt_out, "<|im_start|>assistant\n<think>");
    } else {
        sbuf_puts(prompt_out, "<|im_start|>assistant\n<think></think>");
    }
    return 0;
}

int build_chatml_prompt(const char *sys_prompt, xellm_chat_style style, const json_val *root, const json_val *messages, int think,
                               sbuf *prompt_out, size_t *prefix_chars_out) {
    return build_chatml_prompt_ex(sys_prompt, style, root, messages, think, prompt_out, prefix_chars_out, NULL, NULL);
}

/* ---------- <tool_call> output parser ---------- */


void parsed_tool_call_free(parsed_tool_call *tc) {
    if (!tc) return;
    sbuf_free(&tc->name);
    sbuf_free(&tc->arguments);
}

size_t prefix_hold_len(const char *buf, size_t len, const char *tag, size_t tag_len) {
    if (!buf || len == 0 || !tag || tag_len <= 1) return 0;
    size_t max_k = (tag_len - 1 < len) ? (tag_len - 1) : len;
    for (size_t k = max_k; k >= 1; k--) {
        if (memcmp(buf + len - k, tag, k) == 0) return k;
    }
    return 0;
}

static const char *lookup_param_type_in_schema_obj(const json_val *fn_obj, const char *param_name) {
    if (!fn_obj || fn_obj->type != json_type_object || !param_name) return NULL;
    const json_val *params = j_get(fn_obj, "parameters");
    if (!params || params->type != json_type_object) return NULL;
    const json_val *props = j_get(params, "properties");
    if (!props || props->type != json_type_object) return NULL;
    const json_val *prop = j_get(props, param_name);
    if (!prop || prop->type != json_type_object) return NULL;
    return j_str(j_get(prop, "type"), NULL);
}

void lookup_param_schema_type(const json_val *root, const char *sys_prompt,
                                     const char *func_name, const char *param_name,
                                     char *type_out, size_t type_cap) {
    type_out[0] = '\0';
    if (!func_name || !param_name || type_cap == 0) return;

    const json_val *tools = root ? j_get(root, "tools") : NULL;
    if (tools && tools->type == json_type_array) {
        const struct json_array_s *ta = (const struct json_array_s *)tools->payload;
        for (const struct json_array_element_s *te = ta->start; te; te = te->next) {
            const json_val *el = te->value;
            if (!el || el->type != json_type_object) continue;
            const json_val *fn = j_get(el, "function");
            if (!fn || fn->type != json_type_object) fn = el;
            const char *nm = j_str(j_get(fn, "name"), "");
            if (!strcmp(nm, func_name)) {
                const char *tp = lookup_param_type_in_schema_obj(fn, param_name);
                if (tp) snprintf(type_out, type_cap, "%s", tp);
                return;
            }
        }
    }

    /* Also check <tools>...</tools> embedded in system message or sys_prompt */
    const char *sources[2] = { sys_prompt, NULL };
    const json_val *msgs = root ? j_get(root, "messages") : NULL;
    if (j_arr_len(msgs) > 0) {
        const json_val *m0 = j_arr_get(msgs, 0);
        if (m0 && m0->type == json_type_object) {
            const json_val *c0 = j_get(m0, "content");
            if (c0 && c0->type == json_type_string) sources[1] = j_str(c0, NULL);
        }
    }
    for (int s = 0; s < 2; s++) {
        const char *src = sources[s];
        if (!src) continue;
        const char *ts = strstr(src, "<tools>");
        const char *te = ts ? strstr(ts, "</tools>") : NULL;
        if (!ts || !te) continue;
        const char *p = ts + 7;
        while (p < te) {
            while (p < te && (*p == '\n' || *p == '\r' || *p == ' ' || *p == '\t')) p++;
            if (p >= te) break;
            const char *nl = memchr(p, '\n', (size_t)(te - p));
            size_t llen = nl ? (size_t)(nl - p) : (size_t)(te - p);
            if (llen > 2 && *p == '{') {
                char *line = strndup(p, llen);
                if (line) {
                    json_val *obj = j_parse(line);
                    free(line);
                    if (obj && obj->type == json_type_object) {
                        const json_val *fn = j_get(obj, "function");
                        if (!fn || fn->type != json_type_object) fn = obj;
                        const char *nm = j_str(j_get(fn, "name"), "");
                        if (!strcmp(nm, func_name)) {
                            const char *tp = lookup_param_type_in_schema_obj(fn, param_name);
                            if (tp) snprintf(type_out, type_cap, "%s", tp);
                            jval_free(obj);
                            return;
                        }
                    }
                    jval_free(obj);
                }
            }
            p += llen + 1;
        }
    }
}

static void append_param_json_value(sbuf *args_out, const char *val, size_t val_len, const char *schema_type) {
    if (schema_type && !strcmp(schema_type, "string")) {
        sbuf_append_json_str(args_out, val, val_len);
        return;
    }

    const char *ts = val;
    const char *te = val + val_len;
    while (ts < te && (*ts == ' ' || *ts == '\t' || *ts == '\r' || *ts == '\n')) ts++;
    while (te > ts && (*(te - 1) == ' ' || *(te - 1) == '\t' || *(te - 1) == '\r' || *(te - 1) == '\n')) te--;
    size_t tlen = (size_t)(te - ts);

    if (tlen > 0) {
        int has_nl = (memchr(ts, '\n', tlen) != NULL);
        /* Avoid treating zero-padded strings like "0123" as numbers when schema_type is unknown */
        int leading_zero_num = (tlen > 1 && ts[0] == '0' && isdigit((unsigned char)ts[1]));
        if (!leading_zero_num && (!has_nl || *ts == '[' || *ts == '{')) {
            char *tmp = strndup(ts, tlen);
            if (tmp) {
                json_val *jv = j_parse(tmp);
                free(tmp);
                if (jv) {
                    int match = 0;
                    if (schema_type && *schema_type) {
                        if ((!strcmp(schema_type, "integer") || !strcmp(schema_type, "number")) && jv->type == json_type_number) match = 1;
                        else if (!strcmp(schema_type, "boolean") && (jv->type == json_type_true || jv->type == json_type_false)) match = 1;
                        else if (!strcmp(schema_type, "array") && jv->type == json_type_array) match = 1;
                        else if (!strcmp(schema_type, "object") && jv->type == json_type_object) match = 1;
                    } else {
                        if (jv->type == json_type_true || jv->type == json_type_false || jv->type == json_type_number || jv->type == json_type_array || jv->type == json_type_object) match = 1;
                    }
                    if (match) {
                        sbuf_append_jval(args_out, jv);
                        jval_free(jv);
                        return;
                    }
                    jval_free(jv);
                }
            }
        }
    }
    sbuf_append_json_str(args_out, val, val_len);
}

int parse_one_tool_call(const char *body, size_t body_len, const json_val *root,
                               const char *sys_prompt, uint64_t req_seq, int call_idx,
                               parsed_tool_call *out) {
    memset(out, 0, sizeof *out);
    snprintf(out->id, sizeof out->id, "call_%llu_%d", (unsigned long long)req_seq, call_idx);
    sbuf_init(&out->name);
    sbuf_init(&out->arguments);

    const char *s = body;
    const char *end = body + body_len;
    while (s < end && (*s == ' ' || *s == '\t' || *s == '\r' || *s == '\n')) s++;
    while (end > s && (*(end - 1) == ' ' || *(end - 1) == '\t' || *(end - 1) == '\r' || *(end - 1) == '\n')) end--;
    if (s >= end) return 0;

    /* Format 0: Gemma-4 DSL call:name{k:<|"|>v<|"|>} */
    if ((size_t)(end - s) >= 5 && (!memcmp(s, "call:", 5) || !memcmp(s, "<|tool_call>", 12))) {
        char gname[128] = { 0 };
        size_t gcap = (size_t)(end - s) * 2 + 256;
        char *gargs = calloc(1, gcap);
        if (gargs && tools_gemma4_call_to_json(s, (size_t)(end - s), gname, sizeof gname, gargs, gcap)) {
            sbuf_puts(&out->name, gname);
            sbuf_puts(&out->arguments, gargs[0] ? gargs : "{}");
            free(gargs);
            return 1;
        }
        free(gargs);
    }

    /* Format 1: JSON object inside <tool_call>{"name": "...", "arguments": ...}</tool_call> */
    if (*s == '{') {
        char *jtxt = strndup(s, (size_t)(end - s));
        if (jtxt) {
            json_val *jo = j_parse(jtxt);
            free(jtxt);
            if (jo && jo->type == json_type_object) {
                const json_val *fn = j_get(jo, "function");
                const char *nm = (fn && fn->type == json_type_object)
                    ? j_str(j_get(fn, "name"), NULL)
                    : j_str(j_get(jo, "name"), j_str(fn, NULL));
                if (nm && *nm) {
                    sbuf_puts(&out->name, nm);
                    const json_val *av = (fn && fn->type == json_type_object) ? j_get(fn, "arguments") : j_get(jo, "arguments");
                    if (!av) av = j_get(jo, "parameters");
                    if (!av) av = j_get(jo, "args");
                    if (av && av->type == json_type_string && j_str(av, NULL)) {
                        sbuf_append(&out->arguments, j_str(av, ""), j_slen(av));
                    } else if (av && av->type == json_type_object) {
                        sbuf_append_jval(&out->arguments, av);
                    } else {
                        sbuf_puts(&out->arguments, "{}");
                    }
                    jval_free(jo);
                    return 1;
                }
            }
            jval_free(jo);
        }
    }

    /* Format 2: XML-style <function=name> <parameter=key>val</parameter> </function> */
    sbuf wrapped;
    sbuf_init(&wrapped);
    sbuf_puts(&wrapped, "<tool_call>");
    sbuf_append(&wrapped, s, (size_t)(end - s));
    sbuf_puts(&wrapped, "</tool_call>");

    tool_call tc = { 0 };
    int ok = wrapped.data ? tools_parse_call(wrapped.data, &tc) : 0;
    sbuf_free(&wrapped);
    if (!ok || !tc.func_name || !tc.func_name[0]) {
        tool_call_free(&tc);
        return 0;
    }

    sbuf_puts(&out->name, tc.func_name);
    sbuf_puts(&out->arguments, "{");
    for (int i = 0; i < tc.n_params; i++) {
        if (i > 0) sbuf_puts(&out->arguments, ",");
        const char *k = tc.params[i].name ? tc.params[i].name : "";
        const char *v = tc.params[i].value ? tc.params[i].value : "";
        sbuf_puts_json_str(&out->arguments, k);
        sbuf_puts(&out->arguments, ":");
        char stype[64];
        lookup_param_schema_type(root, sys_prompt, out->name.data, k, stype, sizeof stype);
        append_param_json_value(&out->arguments, v, strlen(v), stype);
    }
    sbuf_puts(&out->arguments, "}");
    tool_call_free(&tc);
    return 1;
}
