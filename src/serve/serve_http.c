#include "serve_int.h"
#include "serve_openai.h"

volatile sig_atomic_t g_lfm_serve_stop = 0;

static void on_serve_sig(int sig) {
    (void)sig;
    g_lfm_serve_stop = 1;
}

double lfm_serve_now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}


void lfm_serve_cache_slot_clear(cached_prefix *cp) {
    if (!cp) return;
    lfm_ckpt_free(cp->ckpt);
    free(cp->ids);
    memset(cp, 0, sizeof *cp);
}

void lfm_serve_cache_slot_save(cached_prefix *cp, const lfm_session *s,
                            const int32_t *ids, int n_ids, const lfm_sampler *sp) {
    lfm_serve_cache_slot_clear(cp);
    if (!s || n_ids <= 0 || n_ids != lfm_session_pos(s)) return;
    lfm_ckpt *ck = lfm_ckpt_save(s);
    if (!ck) return;
    int32_t *copy = malloc(sizeof(int32_t) * (size_t)n_ids);
    if (!copy) { lfm_ckpt_free(ck); return; }
    memcpy(copy, ids, sizeof(int32_t) * (size_t)n_ids);
    cp->ckpt = ck;
    cp->ids = copy;
    cp->n_ids = n_ids;
    if (sp) cp->sp = *sp;
}

static void derive_model_id(const char *cfg_name, const char *path, char *out, size_t cap) {
    if (cfg_name && *cfg_name) {
        snprintf(out, cap, "%s", cfg_name);
        return;
    }
    if (!path || !*path) {
        snprintf(out, cap, "lfm3");
        return;
    }
    const char *base = strrchr(path, '/');
    base = base ? base + 1 : path;
    snprintf(out, cap, "%s", base);
    size_t len = strlen(out);
    if (len > 5 && !strcasecmp(out + len - 5, ".gguf")) {
        out[len - 5] = '\0';
    }
}

lfm_chat_style lfm_serve_chat_style(const lfm_server *srv) {
    return lfm_arch_profile_for(srv ? srv->model : NULL)->chat_style;
}

lfm_server *lfm_server_new(lfm_engine *e, const lfm_model *m, lfm_tok *tk, int ctx, const lfm_serve_cfg *cfg) {
    if (!e || !m || !tk || !cfg) return NULL;
    lfm_server *srv = calloc(1, sizeof(lfm_server));
    if (!srv) return NULL;
    srv->engine = e;
    srv->model = m;
    srv->tok = tk;
    srv->ctx = ctx > 0 ? ctx : m->cfg.n_ctx;
    srv->cfg = *cfg;
    derive_model_id(cfg->model_name, NULL, srv->model_id, sizeof srv->model_id);
    srv->session = lfm_session_new(e, srv->ctx);
    srv->logits = malloc(sizeof(float) * (size_t)m->cfg.n_vocab);
    if (cfg->mmproj_path && *cfg->mmproj_path) {
        srv->vision = lfm_vision_open(cfg->mmproj_path, lfm_engine_threads(e));
        if (srv->vision && cfg->image_max_size != 0) {
            lfm_vision_set_max_size(srv->vision, cfg->image_max_size);
        }
    }
    if (!srv->session || !srv->logits) {
        lfm_server_free(srv);
        return NULL;
    }
    if (cfg->kv_cache != 0) {
        uint64_t max_b = LFM_KV_CACHE_DEFAULT_MAX_BYTES;
        if (cfg->kv_cache_max && *cfg->kv_cache_max) {
            if (lfm_kv_cache_parse_size(cfg->kv_cache_max, &max_b) != 0) max_b = LFM_KV_CACHE_DEFAULT_MAX_BYTES;
        }
        if (max_b > 0) {
            srv->disk_cache = lfm_kv_cache_open(m, lfm_session_kv_fmt(srv->session), cfg->kv_cache_dir, max_b);
        }
    }
    lfm_chat_fmt fmt;
    tools_get_chat_fmt(lfm_serve_chat_style(srv), &fmt);
    srv->n_think_end = lfm_tok_encode(tk, fmt.think_close, (int)strlen(fmt.think_close), 1, srv->think_end_ids, 8);

    if ((cfg->dspark || (cfg->dspark_file && *cfg->dspark_file)) &&
        cfg->dspark_file && *cfg->dspark_file) {
        char derr[256] = { 0 };
        srv->dspark_model = lfm_dspark_load(cfg->dspark_file, derr, sizeof derr);
        if (!srv->dspark_model || lfm_session_attach_dspark(srv->session, srv->dspark_model) != 0) {
            if (cfg->dspark_explicit) {
                fprintf(stderr, "warning: DSpark load/attach failed (%s); disabling DSpark\n",
                        derr[0] ? derr : "incompatible model");
            }
            lfm_dspark_free(srv->dspark_model);
            srv->dspark_model = NULL;
        } else {
            int max_ds = cfg->dspark_draft > 0 ? cfg->dspark_draft : lfm_dspark_default_draft(srv->session);
            if (max_ds > 15) max_ds = 15;
            if (max_ds > 0) {
                size_t cb = lfm_session_conv_bytes(srv->session);
                srv->spec_logits = malloc(sizeof(float) * (size_t)m->cfg.n_vocab * (size_t)(max_ds + 1));
                srv->conv_snaps = malloc(cb > 0 ? cb * (size_t)(max_ds + 1) : 64);
                srv->conv_bytes = cb;
                if (srv->spec_logits && srv->conv_snaps) {
                    srv->dspark_on = 1;
                    srv->max_mtp = max_ds;
                } else {
                    free(srv->spec_logits); srv->spec_logits = NULL;
                    free(srv->conv_snaps); srv->conv_snaps = NULL;
                }
            }
        }
    }
    if ((!srv->dspark_on || cfg->mtp_explicit) && cfg->mtp) {
        if (m->mtp.kind == LFM_MTP_NONE) {
            if ((cfg->mtp_file && *cfg->mtp_file) ||
                (lfm_arch_profile_for(m)->has_embedded_nextn && m->cfg.nextn_layer >= 0)) {
                char err[256] = { 0 };
                if (lfm_model_load_mtp((lfm_model *)m, cfg->mtp_file, err, sizeof err) != 0) {
                    if (cfg->mtp_explicit)
                        fprintf(stderr, "warning: MTP load failed (%s); disabling MTP\n", err);
                }
            } else if (cfg->mtp_explicit) {
                fprintf(stderr, "warning: --mtp requested but no embedded NextN or companion mtp-*.gguf found; disabling MTP\n");
            }
        }
        if (m->mtp.kind != LFM_MTP_NONE) {
            lfm_session_set_mtp(srv->session, 1);
            if (lfm_session_has_mtp(srv->session)) {
                int max_mtp = cfg->mtp_draft > 0 ? cfg->mtp_draft : lfm_mtp_default_draft(m);
                if (max_mtp > 15) max_mtp = 15;
                if (max_mtp > 0) {
                    if (!srv->spec_logits || !srv->conv_snaps || max_mtp > srv->max_mtp) {
                        size_t cb = lfm_session_conv_bytes(srv->session);
                        float *nlg = realloc(srv->spec_logits, sizeof(float) * (size_t)m->cfg.n_vocab * (size_t)(max_mtp + 1));
                        float *ncs = realloc(srv->conv_snaps, cb > 0 ? cb * (size_t)(max_mtp + 1) : 64);
                        if (nlg && ncs) {
                            srv->spec_logits = nlg;
                            srv->conv_snaps = ncs;
                            srv->conv_bytes = cb;
                            srv->mtp_on = 1;
                            if (max_mtp > srv->max_mtp) srv->max_mtp = max_mtp;
                        }
                    } else {
                        srv->mtp_on = 1;
                    }
                }
            }
        }
    }
    return srv;
}

void lfm_server_free(lfm_server *srv) {
    if (!srv) return;
    for (int i = 0; i < MAX_CACHED_CKPTS; i++) {
        lfm_serve_cache_slot_clear(&srv->cache[i]);
    }
    lfm_kv_cache_close(srv->disk_cache);
    free(srv->spec_logits);
    free(srv->conv_snaps);
    free(srv->logits);
    lfm_vision_close(srv->vision);
    lfm_session_free(srv->session);
    lfm_dspark_free(srv->dspark_model);
    free(srv);
}

/* ---------- socket write helpers ---------- */

int lfm_serve_send_all(int fd, const void *buf, size_t len) {
    const char *p = (const char *)buf;
    size_t rem = len;
    while (rem > 0) {
        ssize_t n = send(fd, p, rem, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) return -1;
        p += n;
        rem -= (size_t)n;
    }
    return 0;
}

int lfm_serve_send_http_json(int fd, int status, const char *status_text, const char *body, size_t body_len) {
    sbuf hdr;
    sbuf_init(&hdr);
    sbuf_printf(&hdr,
        "HTTP/1.1 %d %s\r\n"
        "Content-Type: application/json; charset=utf-8\r\n"
        "Content-Length: %zu\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
        "Connection: close\r\n\r\n",
        status, status_text, body_len);
    int rc = lfm_serve_send_all(fd, hdr.data, hdr.len);
    sbuf_free(&hdr);
    if (rc == 0 && body && body_len > 0) {
        rc = lfm_serve_send_all(fd, body, body_len);
    }
    return rc;
}

int lfm_serve_send_http_error(int fd, int status, const char *status_text,
                           const char *err_type, const char *msg) {
    sbuf b;
    sbuf_init(&b);
    sbuf_puts(&b, "{\"error\":{\"message\":");
    sbuf_puts_json_str(&b, msg ? msg : status_text);
    sbuf_puts(&b, ",\"type\":");
    sbuf_puts_json_str(&b, err_type ? err_type : "invalid_request_error");
    sbuf_puts(&b, ",\"param\":null,\"code\":null}}\n");
    int rc = lfm_serve_send_http_json(fd, status, status_text, b.data, b.len);
    sbuf_free(&b);
    return rc;
}

int lfm_serve_send_sse_headers(int fd) {
    const char *hdr =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream; charset=utf-8\r\n"
        "Cache-Control: no-cache\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
        "Connection: close\r\n\r\n";
    return lfm_serve_send_all(fd, hdr, strlen(hdr));
}

/* ---------- UTF-8 & stop-sequence helpers ---------- */

/* Returns number of trailing bytes (0..3) that form an incomplete multi-byte UTF-8 sequence. */
size_t lfm_serve_utf8_incomplete_tail(const char *buf, size_t len) {
    if (len == 0) return 0;
    size_t max_back = len < 3 ? len : 3;
    for (size_t back = 1; back <= max_back; back++) {
        unsigned char c = (unsigned char)buf[len - back];
        if ((c & 0x80) == 0) return 0; /* ASCII */
        if ((c & 0xC0) == 0x80) continue; /* continuation byte */
        size_t need = 0;
        if ((c & 0xE0) == 0xC0) need = 2;
        else if ((c & 0xF0) == 0xE0) need = 3;
        else if ((c & 0xF8) == 0xF0) need = 4;
        else return 0;
        return (back < need) ? back : 0;
    }
    return 0;
}

void lfm_serve_parse_stop_list(const json_val *root, stop_list *sl) {
    memset(sl, 0, sizeof *sl);
    const json_val *st = j_get(root, "stop");
    if (!st) return;
    if (st->type == json_type_string) {
        const struct json_string_s *s = (const struct json_string_s *)st->payload;
        if (s && s->string && s->string_size > 0) {
            sl->seqs[0] = s->string;
            sl->lens[0] = s->string_size;
            sl->n = 1;
        }
    } else if (st->type == json_type_array) {
        const struct json_array_s *a = (const struct json_array_s *)st->payload;
        for (const struct json_array_element_s *e = a->start; e && sl->n < MAX_STOP_SEQS; e = e->next) {
            if (e->value && e->value->type == json_type_string) {
                const struct json_string_s *s = (const struct json_string_s *)e->value->payload;
                if (s && s->string && s->string_size > 0) {
                    sl->seqs[sl->n] = s->string;
                    sl->lens[sl->n] = s->string_size;
                    sl->n++;
                }
            }
        }
    }
}

/* Checks if `buf[0..len)` contains a full stop sequence or ends with a prefix of one.
 * If matched, sets *matched_pos to the start offset of the stop sequence and returns 1.
 * Otherwise sets *safe_len to the prefix of `buf` guaranteed not to be part of a stop sequence. */

int lfm_serve_send_chat_sse_chunk(int fd, const char *req_id, long created, const char *model_id,
                               const char *role, const char *reasoning, size_t reasoning_len,
                               const char *content, size_t content_len, const char *finish_reason) {
    sbuf b;
    sbuf_init(&b);
    sbuf_puts(&b, "data: {\"id\":");
    sbuf_puts_json_str(&b, req_id);
    sbuf_printf(&b, ",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":", created);
    sbuf_puts_json_str(&b, model_id);
    sbuf_puts(&b, ",\"choices\":[{\"index\":0,\"delta\":{");
    int need_comma = 0;
    if (role) {
        sbuf_puts(&b, "\"role\":");
        sbuf_puts_json_str(&b, role);
        need_comma = 1;
    }
    if (reasoning && reasoning_len > 0) {
        if (need_comma) sbuf_puts(&b, ",");
        sbuf_puts(&b, "\"reasoning_content\":");
        sbuf_append_json_str(&b, reasoning, reasoning_len);
        need_comma = 1;
    }
    if (content && content_len > 0) {
        if (need_comma) sbuf_puts(&b, ",");
        sbuf_puts(&b, "\"content\":");
        sbuf_append_json_str(&b, content, content_len);
        need_comma = 1;
    }
    sbuf_puts(&b, "},\"finish_reason\":");
    if (finish_reason) sbuf_puts_json_str(&b, finish_reason);
    else sbuf_puts(&b, "null");
    sbuf_puts(&b, "}]}\n\n");
    int rc = lfm_serve_send_all(fd, b.data, b.len);
    sbuf_free(&b);
    return rc;
}

static void append_escaped_json_slice(sbuf *out, const char *data, size_t len) {
    for (size_t i = 0; i < len; i++) {
        unsigned char c = (unsigned char)data[i];
        if (c == '"') sbuf_puts(out, "\\\"");
        else if (c == '\\') sbuf_puts(out, "\\\\");
        else if (c == '\n') sbuf_puts(out, "\\n");
        else if (c == '\r') sbuf_puts(out, "\\r");
        else if (c == '\t') sbuf_puts(out, "\\t");
        else if (c < 0x20) sbuf_printf(out, "\\u%04x", c);
        else sbuf_append(out, &c, 1);
    }
}

int lfm_serve_send_chat_tool_call_start_sse_chunk(int fd, const char *req_id, long created, const char *model_id,
                                               int tc_index, const char *id, const char *name, size_t name_len) {
    sbuf b;
    sbuf_init(&b);
    sbuf_puts(&b, "data: {\"id\":");
    sbuf_puts_json_str(&b, req_id);
    sbuf_printf(&b, ",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":", created);
    sbuf_puts_json_str(&b, model_id);
    sbuf_printf(&b, ",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":%d,\"id\":", tc_index);
    sbuf_puts_json_str(&b, id);
    sbuf_puts(&b, ",\"type\":\"function\",\"function\":{\"name\":");
    sbuf_append_json_str(&b, name ? name : "", name_len);
    sbuf_puts(&b, ",\"arguments\":\"\"}}]},\"finish_reason\":null}]}\n\n");
    int rc = lfm_serve_send_all(fd, b.data, b.len);
    sbuf_free(&b);
    return rc;
}

int lfm_serve_send_chat_tool_call_arg_delta_sse_chunk(int fd, const char *req_id, long created, const char *model_id,
                                                   int tc_index, const char *arg_delta, size_t delta_len) {
    if (!arg_delta || delta_len == 0) return 0;
    sbuf b;
    sbuf_init(&b);
    sbuf_puts(&b, "data: {\"id\":");
    sbuf_puts_json_str(&b, req_id);
    sbuf_printf(&b, ",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":", created);
    sbuf_puts_json_str(&b, model_id);
    sbuf_printf(&b, ",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":%d,\"function\":{\"arguments\":", tc_index);
    sbuf_append_json_str(&b, arg_delta, delta_len);
    sbuf_puts(&b, "}}]},\"finish_reason\":null}]}\n\n");
    int rc = lfm_serve_send_all(fd, b.data, b.len);
    sbuf_free(&b);
    return rc;
}

void lfm_serve_stream_tool_call_progress(lfm_server *srv, int fd, const char *req_id, long created,
                                      const json_val *root, uint64_t cur_seq, int n_tool_calls,
                                      const char *body, size_t body_len,
                                      tool_stream_state *st, int *client_closed) {
    if (*client_closed || !body || body_len == 0) return;

    if (st->id[0] == '\0') {
        snprintf(st->id, sizeof st->id, "call_%llu_%d", (unsigned long long)cur_seq, n_tool_calls);
    }

    if (st->format == 0) {
        size_t sp = 0;
        while (sp < body_len && isspace((unsigned char)body[sp])) sp++;
        if (sp < body_len) {
            if (body[sp] == '{') st->format = 1;
            else if (body[sp] == '<') st->format = 2;
        }
    }

    if (st->format == 2) {
        /* XML format: <function=name><parameter=key>val</parameter></function> */
        if (!st->announced) {
            const char *fn_tag = memmem(body, body_len, "<function", 9);
            if (fn_tag) {
                const char *gt = memchr(fn_tag + 9, '>', body_len - (size_t)(fn_tag + 9 - body));
                if (gt) {
                    const char *p = fn_tag + 9;
                    while (p < gt && (*p == ' ' || *p == '\t')) p++;
                    if ((size_t)(gt - p) >= 4 && !strncmp(p, "name", 4)) {
                        p += 4;
                        while (p < gt && (*p == ' ' || *p == '\t')) p++;
                    }
                    if (p < gt && *p == '=') p++;
                    while (p < gt && (*p == ' ' || *p == '\t' || *p == '"' || *p == '\'')) p++;
                    const char *fn_start = p;
                    while (p < gt && *p != ' ' && *p != '\t' && *p != '"' && *p != '\'' && *p != '\r' && *p != '\n') p++;
                    size_t fn_len = (size_t)(p - fn_start);
                    if (fn_len > 0) {
                        if (fn_len >= sizeof st->name) fn_len = sizeof st->name - 1;
                        memcpy(st->name, fn_start, fn_len);
                        st->name[fn_len] = '\0';
                        if (lfm_serve_send_chat_tool_call_start_sse_chunk(fd, req_id, created, srv->model_id,
                                                                n_tool_calls, st->id, st->name, fn_len) != 0) {
                            *client_closed = 1;
                            return;
                        }
                        st->announced = 1;
                        st->scan_off = (size_t)(gt + 1 - body);
                    }
                }
            }
        }

        if (st->announced) {
            while (!*client_closed) {
                if (!st->in_param) {
                    if (st->scan_off > body_len) break;
                    const char *cur_p = body + st->scan_off;
                    size_t rem = body_len - st->scan_off;
                    const char *ptag = memmem(cur_p, rem, "<parameter", 10);
                    const char *fn_close = memmem(cur_p, rem, "</function>", 11);
                    const char *tc_close = memmem(cur_p, rem, "</tool_call>", 12);

                    if (!ptag || (fn_close && fn_close < ptag) || (tc_close && tc_close < ptag)) {
                        if (fn_close || tc_close) {
                            if (!st->args_closed) {
                                if (!st->args_opened) {
                                    if (lfm_serve_send_chat_tool_call_arg_delta_sse_chunk(fd, req_id, created, srv->model_id,
                                                                                n_tool_calls, "{}", 2) != 0) {
                                        *client_closed = 1;
                                        return;
                                    }
                                    st->args_opened = 1;
                                } else {
                                    if (lfm_serve_send_chat_tool_call_arg_delta_sse_chunk(fd, req_id, created, srv->model_id,
                                                                                n_tool_calls, "}", 1) != 0) {
                                        *client_closed = 1;
                                        return;
                                    }
                                }
                                st->args_closed = 1;
                            }
                            const char *first_close = fn_close ? fn_close : tc_close;
                            if (tc_close && tc_close < first_close) first_close = tc_close;
                            st->scan_off = (size_t)(first_close - body) + (first_close == fn_close ? 11 : 12);
                            break;
                        }

                        size_t hold = prefix_hold_len(cur_p, rem, "<parameter", 10);
                        size_t hold2 = prefix_hold_len(cur_p, rem, "</", 2);
                        if (hold2 > hold) hold = hold2;
                        st->scan_off = body_len - hold;
                        break;
                    }

                    const char *kgt = memchr(ptag + 10, '>', body_len - (size_t)(ptag + 10 - body));
                    if (!kgt) {
                        st->scan_off = (size_t)(ptag - body);
                        break;
                    }

                    const char *kp = ptag + 10;
                    while (kp < kgt && (*kp == ' ' || *kp == '\t')) kp++;
                    if ((size_t)(kgt - kp) >= 4 && !strncmp(kp, "name", 4)) {
                        kp += 4;
                        while (kp < kgt && (*kp == ' ' || *kp == '\t')) kp++;
                    }
                    if (kp < kgt && *kp == '=') kp++;
                    while (kp < kgt && (*kp == ' ' || *kp == '\t' || *kp == '"' || *kp == '\'')) kp++;
                    const char *kstart = kp;
                    while (kp < kgt && *kp != ' ' && *kp != '\t' && *kp != '"' && *kp != '\'' && *kp != '\r' && *kp != '\n') kp++;
                    size_t klen = (size_t)(kp - kstart);

                    char pname[128];
                    if (klen >= sizeof pname) klen = sizeof pname - 1;
                    memcpy(pname, kstart, klen);
                    pname[klen] = '\0';

                    char schema_type[32] = { 0 };
                    lookup_param_schema_type(root, srv->cfg.system_prompt, st->name, pname, schema_type, sizeof schema_type);
                    if (schema_type[0] != '\0') {
                        st->param_type_decided = 1;
                        st->param_is_str = (!strcmp(schema_type, "integer") || !strcmp(schema_type, "number") ||
                                            !strcmp(schema_type, "boolean") || !strcmp(schema_type, "array") ||
                                            !strcmp(schema_type, "object")) ? 0 : 1;
                    } else {
                        st->param_type_decided = 0;
                        st->param_is_str = 1;
                    }

                    sbuf open_delta;
                    sbuf_init(&open_delta);
                    if (!st->args_opened) {
                        sbuf_puts(&open_delta, "{\"");
                        st->args_opened = 1;
                    } else {
                        sbuf_puts(&open_delta, ",\"");
                    }
                    sbuf_append(&open_delta, pname, klen);
                    if (st->param_type_decided) {
                        sbuf_puts(&open_delta, st->param_is_str ? "\":\"" : "\":");
                    } else {
                        sbuf_puts(&open_delta, "\":");
                    }
                    if (lfm_serve_send_chat_tool_call_arg_delta_sse_chunk(fd, req_id, created, srv->model_id,
                                                                n_tool_calls, open_delta.data, open_delta.len) != 0) {
                        *client_closed = 1;
                        sbuf_free(&open_delta);
                        return;
                    }
                    sbuf_free(&open_delta);

                    st->param_count++;
                    st->in_param = 1;
                    st->param_val_sent = 0;
                    st->scan_off = (size_t)(kgt + 1 - body);
                }

                if (st->in_param) {
                    if (st->scan_off > body_len) break;
                    const char *vstart = body + st->scan_off;
                    size_t rem = body_len - st->scan_off;
                    const char *pclose = memmem(vstart, rem, "</parameter>", 12);
                    const char *next_p = memmem(vstart, rem, "<parameter", 10);
                    const char *fn_c = memmem(vstart, rem, "</function>", 11);
                    const char *tc_c = memmem(vstart, rem, "</tool_call>", 12);

                    const char *term = pclose;
                    int hit_close_tag = 0;
                    if (pclose) {
                        hit_close_tag = 1;
                    } else if (next_p || fn_c || tc_c) {
                        term = next_p;
                        if (!term || (fn_c && fn_c < term)) term = fn_c;
                        if (!term || (tc_c && tc_c < term)) term = tc_c;
                    }

                    if (!st->param_type_decided) {
                        size_t ws = 0;
                        while (ws < rem && (vstart[ws] == ' ' || vstart[ws] == '\t' || vstart[ws] == '\r' || vstart[ws] == '\n')) ws++;
                        if (ws < rem && (!term || (vstart + ws) < term)) {
                            char c = vstart[ws];
                            if (isdigit((unsigned char)c) || c == '-' || c == '[' || c == '{' || c == 't' || c == 'f') {
                                st->param_is_str = 0;
                            } else {
                                st->param_is_str = 1;
                                if (lfm_serve_send_chat_tool_call_arg_delta_sse_chunk(fd, req_id, created, srv->model_id,
                                                                            n_tool_calls, "\"", 1) != 0) {
                                    *client_closed = 1;
                                    return;
                                }
                            }
                            st->param_type_decided = 1;
                        }
                    }

                    if (term) {
                        if (!st->param_type_decided) {
                            st->param_is_str = 1;
                            st->param_type_decided = 1;
                            if (lfm_serve_send_chat_tool_call_arg_delta_sse_chunk(fd, req_id, created, srv->model_id,
                                                                        n_tool_calls, "\"\"", 2) != 0) {
                                *client_closed = 1;
                                return;
                            }
                        } else {
                            size_t val_total = (size_t)(term - vstart);
                            if (val_total > st->param_val_sent) {
                                size_t emit_bytes = val_total - st->param_val_sent;
                                sbuf chunk_buf;
                                sbuf_init(&chunk_buf);
                                if (st->param_is_str) {
                                    append_escaped_json_slice(&chunk_buf, vstart + st->param_val_sent, emit_bytes);
                                } else {
                                    sbuf_append(&chunk_buf, vstart + st->param_val_sent, emit_bytes);
                                }
                                if (lfm_serve_send_chat_tool_call_arg_delta_sse_chunk(fd, req_id, created, srv->model_id,
                                                                            n_tool_calls, chunk_buf.data, chunk_buf.len) != 0) {
                                    *client_closed = 1;
                                    sbuf_free(&chunk_buf);
                                    return;
                                }
                                sbuf_free(&chunk_buf);
                                st->param_val_sent = val_total;
                            }
                            if (st->param_is_str) {
                                if (lfm_serve_send_chat_tool_call_arg_delta_sse_chunk(fd, req_id, created, srv->model_id,
                                                                            n_tool_calls, "\"", 1) != 0) {
                                    *client_closed = 1;
                                    return;
                                }
                            }
                        }
                        st->in_param = 0;
                        st->scan_off = (size_t)(term - body) + (hit_close_tag ? 12 : 0);
                    } else {
                        size_t hold = prefix_hold_len(vstart, rem, "</parameter>", 12);
                        size_t hold2 = prefix_hold_len(vstart, rem, "</", 2);
                        if (hold2 > hold) hold = hold2;
                        size_t safe_len = rem > hold ? rem - hold : 0;
                        if (safe_len > 0) {
                            size_t inc = lfm_serve_utf8_incomplete_tail(vstart, safe_len);
                            safe_len -= inc;
                        }
                        if (st->param_type_decided && safe_len > st->param_val_sent) {
                            size_t emit_bytes = safe_len - st->param_val_sent;
                            sbuf chunk_buf;
                            sbuf_init(&chunk_buf);
                            if (st->param_is_str) {
                                append_escaped_json_slice(&chunk_buf, vstart + st->param_val_sent, emit_bytes);
                            } else {
                                sbuf_append(&chunk_buf, vstart + st->param_val_sent, emit_bytes);
                            }
                            if (lfm_serve_send_chat_tool_call_arg_delta_sse_chunk(fd, req_id, created, srv->model_id,
                                                                        n_tool_calls, chunk_buf.data, chunk_buf.len) != 0) {
                                *client_closed = 1;
                                sbuf_free(&chunk_buf);
                                return;
                            }
                            sbuf_free(&chunk_buf);
                            st->param_val_sent = safe_len;
                        }
                        break;
                    }
                }
            }
        }
    } else if (st->format == 1) {
        /* JSON format */
        if (!st->announced) {
            const char *nm_pos = strstr(body, "\"name\"");
            if (nm_pos) {
                const char *colon = strchr(nm_pos + 6, ':');
                if (colon) {
                    const char *q1 = strchr(colon, '"');
                    if (q1) {
                        const char *q2 = strchr(q1 + 1, '"');
                        if (q2) {
                            size_t flen = (size_t)(q2 - (q1 + 1));
                            if (flen >= sizeof st->name) flen = sizeof st->name - 1;
                            memcpy(st->name, q1 + 1, flen);
                            st->name[flen] = '\0';
                            if (lfm_serve_send_chat_tool_call_start_sse_chunk(fd, req_id, created, srv->model_id,
                                                                    n_tool_calls, st->id, st->name, flen) != 0) {
                                *client_closed = 1;
                                return;
                            }
                            st->announced = 1;
                        }
                    }
                }
            }
        }

        if (st->announced) {
            const char *arg_pos = strstr(body, "\"arguments\"");
            if (!arg_pos) arg_pos = strstr(body, "\"parameters\"");
            if (arg_pos) {
                const char *colon = strchr(arg_pos + 11, ':');
                if (colon) {
                    const char *abeg = colon + 1;
                    while (*abeg == ' ' || *abeg == '\t' || *abeg == '\r' || *abeg == '\n') abeg++;
                    size_t a_start_off = (size_t)(abeg - body);
                    const char *tc_end = strstr(body, "</tool_call>");
                    if (tc_end) {
                        const char *aend = tc_end;
                        while (aend > abeg && (*(aend - 1) == ' ' || *(aend - 1) == '\t' || *(aend - 1) == '\r' || *(aend - 1) == '\n')) aend--;
                        if (aend > abeg && *(aend - 1) == '}') aend--;
                        while (aend > abeg && (*(aend - 1) == ' ' || *(aend - 1) == '\t' || *(aend - 1) == '\r' || *(aend - 1) == '\n')) aend--;
                        size_t total_avail = (size_t)(aend - abeg);
                        if (total_avail > st->param_val_sent) {
                            lfm_serve_send_chat_tool_call_arg_delta_sse_chunk(fd, req_id, created, srv->model_id,
                                                                    n_tool_calls, abeg + st->param_val_sent, total_avail - st->param_val_sent);
                            st->param_val_sent = total_avail;
                        }
                    } else {
                        size_t rem = body_len > a_start_off ? body_len - a_start_off : 0;
                        size_t hold = prefix_hold_len(abeg, rem, "</tool_call>", 12);
                        size_t safe = rem > hold ? rem - hold : 0;
                        if (safe > st->param_val_sent) {
                            lfm_serve_send_chat_tool_call_arg_delta_sse_chunk(fd, req_id, created, srv->model_id,
                                                                    n_tool_calls, abeg + st->param_val_sent, safe - st->param_val_sent);
                            st->param_val_sent = safe;
                        }
                    }
                }
            }
        }
    }
}

int lfm_serve_send_text_sse_chunk(int fd, const char *req_id, long created, const char *model_id,
                               const char *text, size_t text_len, const char *finish_reason) {
    sbuf b;
    sbuf_init(&b);
    sbuf_puts(&b, "data: {\"id\":");
    sbuf_puts_json_str(&b, req_id);
    sbuf_printf(&b, ",\"object\":\"text_completion\",\"created\":%ld,\"model\":", created);
    sbuf_puts_json_str(&b, model_id);
    sbuf_puts(&b, ",\"choices\":[{\"index\":0,\"text\":");
    sbuf_append_json_str(&b, text ? text : "", text_len);
    sbuf_puts(&b, ",\"finish_reason\":");
    if (finish_reason) sbuf_puts_json_str(&b, finish_reason);
    else sbuf_puts(&b, "null");
    sbuf_puts(&b, "}]}\n\n");
    int rc = lfm_serve_send_all(fd, b.data, b.len);
    sbuf_free(&b);
    return rc;
}

int lfm_serve_send_usage_sse_chunk(int fd, const char *req_id, long created, const char *model_id,
                                int is_chat, int prompt_tokens, int completion_tokens,
                                int cached_tokens, int reasoning_tokens,
                                double pp_tps, double tg_tps, double pp_dt, double tg_dt) {
    sbuf b;
    sbuf_init(&b);
    sbuf_puts(&b, "data: {\"id\":");
    sbuf_puts_json_str(&b, req_id);
    sbuf_printf(&b, ",\"object\":\"%s\",\"created\":%ld,\"model\":",
                is_chat ? "chat.completion.chunk" : "text_completion", created);
    sbuf_puts_json_str(&b, model_id);
    sbuf_printf(&b,
                ",\"choices\":[],\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d"
                ",\"prompt_tokens_details\":{\"cached_tokens\":%d}"
                ",\"completion_tokens_details\":{\"reasoning_tokens\":%d}}"
                ",\"timings\":{\"prompt_per_second\":%.2f,\"predicted_per_second\":%.2f"
                ",\"prompt_ms\":%.2f,\"predicted_ms\":%.2f}}\n\n",
                prompt_tokens, completion_tokens, prompt_tokens + completion_tokens,
                cached_tokens, reasoning_tokens,
                pp_tps, tg_tps, pp_dt * 1000.0, tg_dt * 1000.0);
    int rc = lfm_serve_send_all(fd, b.data, b.len);
    sbuf_free(&b);
    return rc;
}

/* ---------- endpoint handlers ---------- */

static int handle_models(lfm_server *srv, int fd) {
    long now_ts = (long)time(NULL);
    sbuf b;
    sbuf_init(&b);
    sbuf_puts(&b, "{\"object\":\"list\",\"data\":[{\"id\":");
    sbuf_puts_json_str(&b, srv->model_id);
    sbuf_printf(&b, ",\"object\":\"model\",\"created\":%ld,\"owned_by\":\"lfmolith\"}]}\n", now_ts);
    int rc = lfm_serve_send_http_json(fd, 200, "OK", b.data, b.len);
    sbuf_free(&b);
    return rc;
}

static int handle_health(lfm_server *srv, int fd) {
    sbuf b;
    sbuf_init(&b);
    sbuf_puts(&b, "{\"status\":\"ok\",\"model\":");
    sbuf_puts_json_str(&b, srv->model_id);
    sbuf_puts(&b, "}\n");
    int rc = lfm_serve_send_http_json(fd, 200, "OK", b.data, b.len);
    sbuf_free(&b);
    return rc;
}


static long parse_content_length(const char *hdr, size_t hdr_len) {
    const char *p = hdr;
    const char *end = hdr + hdr_len;
    while (p < end) {
        const char *nl = memchr(p, '\n', (size_t)(end - p));
        size_t line_len = nl ? (size_t)(nl - p) : (size_t)(end - p);
        if (line_len >= 15 && !strncasecmp(p, "Content-Length:", 15)) {
            return strtol(p + 15, NULL, 10);
        }
        if (!nl) break;
        p = nl + 1;
    }
    return 0;
}

static int handle_tokens_endpoint(lfm_server *srv, int fd, const char *path, const json_val *root) {
    const json_val *msgs = j_get(root, "messages");
    if (!msgs) {
        const json_val *inp = j_get(root, "input");
        const json_val *inp0 = j_arr_get(inp, 0);
        if (inp0 && inp0->type == json_type_object) {
            msgs = inp;
        }
    }

    sbuf text_buf;
    sbuf_init(&text_buf);
    int add_bos = lfm_tok_add_bos(srv->tok);
    const json_val *as = j_get(root, "add_special");
    if (!as) as = j_get(root, "add_bos");
    if (as) add_bos = j_bool(as, add_bos);

    int has_input = 0;
    if (j_arr_len(msgs) > 0) {
        if (build_chatml_prompt(srv->cfg.system_prompt, lfm_serve_chat_style(srv), root, msgs, srv->cfg.think, &text_buf, NULL) != 0) {
            sbuf_free(&text_buf);
            return lfm_serve_send_http_error(fd, 400, "Bad Request", "invalid_request_error",
                                   "Failed to build chat prompt from 'messages'");
        }
        has_input = 1;
    } else {
        const json_val *p = j_get(root, "prompt");
        if (!p) p = j_get(root, "content");
        if (!p) p = j_get(root, "input");
        if (!p) p = j_get(root, "text");

        if (p && p->type == json_type_string) {
            sbuf_append(&text_buf, j_str(p, ""), j_slen(p));
            has_input = 1;
        } else if (p && p->type == json_type_array) {
            has_input = 1;
            const struct json_array_s *pa = (const struct json_array_s *)p->payload;
            for (const struct json_array_element_s *pe = pa->start; pe; pe = pe->next) {
                const json_val *elem = pe->value;
                if (elem && elem->type == json_type_string) {
                    if (text_buf.len > 0) sbuf_puts(&text_buf, " ");
                    sbuf_append(&text_buf, j_str(elem, ""), j_slen(elem));
                }
            }
        }
    }

    if (!has_input) {
        sbuf_free(&text_buf);
        return lfm_serve_send_http_error(fd, 400, "Bad Request", "invalid_request_error",
                               "Missing or invalid 'input', 'messages', 'prompt', or 'content' in request body");
    }

    int32_t *ids = NULL;
    int n_toks = lfm_serve_tokenize_prompt(srv->tok, text_buf.data ? text_buf.data : "", text_buf.len, add_bos, &ids);
    sbuf_free(&text_buf);

    if (n_toks < 0) {
        return lfm_serve_send_http_error(fd, 500, "Internal Server Error", "server_error",
                               "Tokenization failed");
    }

    sbuf resp;
    sbuf_init(&resp);

    int is_responses_api = (!strcmp(path, "/v1/responses/input_tokens") || !strcmp(path, "/responses/input_tokens"));
    int is_tokenize_ep = (!strcmp(path, "/tokenize") || !strcmp(path, "/v1/tokenize"));

    if (is_responses_api) {
        sbuf_printf(&resp, "{\"object\":\"response.input_tokens\",\"input_tokens\":%d}\n", n_toks);
    } else if (is_tokenize_ep) {
        int with_pieces = j_bool(j_get(root, "with_pieces"), 0);
        sbuf_printf(&resp, "{\"tokens\":[");
        for (int i = 0; i < n_toks; i++) {
            if (i > 0) sbuf_puts(&resp, ",");
            sbuf_printf(&resp, "%d", (int)ids[i]);
        }
        sbuf_printf(&resp, "],\"count\":%d,\"max_model_len\":%d", n_toks, srv->ctx);
        if (with_pieces) {
            sbuf_puts(&resp, ",\"pieces\":[");
            for (int i = 0; i < n_toks; i++) {
                if (i > 0) sbuf_puts(&resp, ",");
                char piece[256];
                int pl = lfm_tok_decode(srv->tok, ids[i], 0, piece, sizeof piece);
                sbuf_append_json_str(&resp, pl > 0 ? piece : "", pl > 0 ? (size_t)pl : 0);
            }
            sbuf_puts(&resp, "]");
        }
        sbuf_puts(&resp, "}\n");
    } else {
        /* /count_tokens, /v1/count_tokens, /token_count, /v1/token_count */
        sbuf_printf(&resp,
                    "{\"count\":%d,\"input_tokens\":%d,\"prompt_tokens\":%d,\"max_context_length\":%d}\n",
                    n_toks, n_toks, n_toks, srv->ctx);
    }

    free(ids);

    if (srv->cfg.verbose) {
        fprintf(stderr, "[serve] POST %s 200 (%d tokens, ctx %d)\n", path, n_toks, srv->ctx);
    }

    int rc = lfm_serve_send_http_json(fd, 200, "OK", resp.data, resp.len);
    sbuf_free(&resp);
    return rc;
}

int lfm_server_handle_fd(lfm_server *srv, int client_fd) {
    if (!srv || client_fd < 0) return -1;

    sbuf req;
    sbuf_init(&req);
    size_t hdr_end = 0;
    char tmp[4096];

    while (hdr_end == 0) {
        ssize_t n = recv(client_fd, tmp, sizeof tmp, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            sbuf_free(&req);
            return -1;
        }
        if (n == 0) {
            sbuf_free(&req);
            return -1;
        }
        if (sbuf_append(&req, tmp, (size_t)n) != 0 || req.len > (16u << 20)) {
            sbuf_free(&req);
            return -1;
        }
        const char *sep = memmem(req.data, req.len, "\r\n\r\n", 4);
        if (sep) {
            hdr_end = (size_t)(sep - req.data) + 4;
        }
    }

    long content_len = parse_content_length(req.data, hdr_end);
    if (content_len < 0 || content_len > (16L << 20)) {
        sbuf_free(&req);
        return lfm_serve_send_http_error(client_fd, 413, "Payload Too Large", "invalid_request_error",
                               "Request body exceeds maximum size");
    }

    size_t total_need = hdr_end + (size_t)content_len;
    while (req.len < total_need) {
        ssize_t n = recv(client_fd, tmp, sizeof tmp, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            sbuf_free(&req);
            return -1;
        }
        if (n == 0) break;
        if (sbuf_append(&req, tmp, (size_t)n) != 0) {
            sbuf_free(&req);
            return -1;
        }
    }

    char method[16] = { 0 };
    char path[256] = { 0 };
    if (sscanf(req.data, "%15s %255s", method, path) != 2) {
        sbuf_free(&req);
        return lfm_serve_send_http_error(client_fd, 400, "Bad Request", "invalid_request_error",
                               "Malformed HTTP request line");
    }

    char *q = strchr(path, '?');
    if (q) *q = '\0';

    if (!strcmp(method, "OPTIONS")) {
        const char *resp =
            "HTTP/1.1 204 No Content\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
            "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
            "Content-Length: 0\r\n"
            "Connection: close\r\n\r\n";
        int rc = lfm_serve_send_all(client_fd, resp, strlen(resp));
        sbuf_free(&req);
        return rc;
    }

    if (!strcmp(method, "GET") && (!strcmp(path, "/health") || !strcmp(path, "/v1/health"))) {
        int rc = handle_health(srv, client_fd);
        sbuf_free(&req);
        return rc;
    }

    if (!strcmp(method, "GET") && (!strcmp(path, "/v1/models") || !strcmp(path, "/models"))) {
        int rc = handle_models(srv, client_fd);
        sbuf_free(&req);
        return rc;
    }

    int is_chat_ep = (!strcmp(path, "/v1/chat/completions") || !strcmp(path, "/chat/completions"));
    int is_cmpl_ep = (!strcmp(path, "/v1/completions") || !strcmp(path, "/completions"));
    int is_tokens_ep = (!strcmp(path, "/v1/responses/input_tokens") || !strcmp(path, "/responses/input_tokens") ||
                        !strcmp(path, "/v1/tokenize") || !strcmp(path, "/tokenize") ||
                        !strcmp(path, "/v1/count_tokens") || !strcmp(path, "/count_tokens") ||
                        !strcmp(path, "/v1/token_count") || !strcmp(path, "/token_count"));

    if (!strcmp(method, "POST") && (is_chat_ep || is_cmpl_ep || is_tokens_ep)) {
        const char *body = req.data + hdr_end;
        json_val *root = j_parse(body);
        if (!root || root->type != json_type_object) {
            jval_free(root);
            sbuf_free(&req);
            return lfm_serve_send_http_error(client_fd, 400, "Bad Request", "invalid_request_error",
                                   "Invalid JSON request body");
        }
        int rc = 0;
        if (is_tokens_ep) {
            rc = handle_tokens_endpoint(srv, client_fd, path, root);
        } else {
            rc = lfm_serve_handle_completions_common(srv, client_fd, root, is_chat_ep);
        }
        jval_free(root);
        sbuf_free(&req);
        return rc;
    }

    sbuf_free(&req);
    return lfm_serve_send_http_error(client_fd, 404, "Not Found", "invalid_request_error",
                           "Unknown endpoint (supported: GET /v1/models, POST /v1/chat/completions, POST /v1/completions, POST /v1/responses/input_tokens, POST /tokenize, POST /count_tokens, GET /health)");
}

/* ---------- main TCP accept loop ---------- */

int lfm_serve_run(lfm_engine *e, const lfm_model *m, lfm_tok *tk, int ctx, const lfm_serve_cfg *cfg) {
    lfm_server *srv = lfm_server_new(e, m, tk, ctx, cfg);
    if (!srv) {
        fprintf(stderr, "error: out of memory initializing server session\n");
        return 1;
    }

    const char *host = (cfg->host && *cfg->host) ? cfg->host : "127.0.0.1";
    int port = cfg->port > 0 ? cfg->port : 8080;

    char port_str[16];
    snprintf(port_str, sizeof port_str, "%d", port);

    struct addrinfo hints = { 0 }, *res = NULL;
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = AI_PASSIVE;

    if (getaddrinfo(host, port_str, &hints, &res) != 0 || !res) {
        fprintf(stderr, "error: could not resolve bind address '%s:%d'\n", host, port);
        lfm_server_free(srv);
        return 1;
    }

    int listen_fd = -1;
    for (struct addrinfo *ai = res; ai; ai = ai->ai_next) {
        listen_fd = socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
        if (listen_fd < 0) continue;
        int yes = 1;
        setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof yes);
        if (bind(listen_fd, ai->ai_addr, ai->ai_addrlen) == 0) break;
        close(listen_fd);
        listen_fd = -1;
    }
    freeaddrinfo(res);

    if (listen_fd < 0) {
        fprintf(stderr, "error: failed to bind to %s:%d (%s)\n", host, port, strerror(errno));
        lfm_server_free(srv);
        return 1;
    }

    if (listen(listen_fd, 16) != 0) {
        fprintf(stderr, "error: listen() failed on %s:%d (%s)\n", host, port, strerror(errno));
        close(listen_fd);
        lfm_server_free(srv);
        return 1;
    }

    struct sigaction sa = { 0 };
    sa.sa_handler = on_serve_sig;
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);
    signal(SIGPIPE, SIG_IGN);
    g_lfm_serve_stop = 0;

    fprintf(stderr,
            "lfmolith serve listening on http://%s:%d/v1 (model: %s, kernel: %s, %d threads, ctx: %d, think: %s%s%s)\n",
            host, port, srv->model_id, lfm_engine_kernel(e), lfm_engine_threads(e),
            srv->ctx, srv->cfg.think ? "on" : "off",
            srv->mtp_on ? ", mtp: on" : "",
            srv->cfg.verbose ? ", verbose: on" : "");

    while (!g_lfm_serve_stop) {
        struct sockaddr_storage ss;
        socklen_t slen = sizeof ss;
        int cfd = accept(listen_fd, (struct sockaddr *)&ss, &slen);
        if (cfd < 0) {
            if (errno == EINTR) continue;
            perror("accept");
            break;
        }
        int one = 1;
        setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
        lfm_server_handle_fd(srv, cfd);
        close(cfd);
    }

    fprintf(stderr, "\nlfmolith serve shutting down.\n");
    close(listen_fd);
    lfm_server_free(srv);
    return 0;
}
