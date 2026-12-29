#include "serve_int.h"
#include "serve_openai.h"
#include "vendor/picohttpparser.h"
#include <fcntl.h>

volatile sig_atomic_t g_xellm_serve_stop = 0;

static void on_serve_sig(int sig) {
    (void)sig;
    g_xellm_serve_stop = 1;
}

double xellm_serve_now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static void steer_queue_clear_locked(xellm_server *srv) {
    serve_steer_node *n = srv->steer_head;
    while (n) {
        serve_steer_node *next = n->next;
        free(n->text);
        free(n);
        n = next;
    }
    srv->steer_head = NULL;
    srv->steer_tail = NULL;
    srv->steer_count = 0;
}

static void undo_stack_clear(xellm_server *srv) {
    for (int i = 0; i < srv->n_undo_ckpts; i++) {
        xellm_ckpt_free(srv->undo_ckpts[i]);
        srv->undo_ckpts[i] = NULL;
    }
    srv->n_undo_ckpts = 0;
}

static void undo_stack_push(xellm_server *srv) {
    if (!srv->session) return;
    xellm_ckpt *ck = xellm_ckpt_save(srv->session);
    if (!ck) return;
    if (srv->n_undo_ckpts >= MAX_UNDO_CKPTS) {
        xellm_ckpt_free(srv->undo_ckpts[0]);
        memmove(&srv->undo_ckpts[0], &srv->undo_ckpts[1],
                sizeof(srv->undo_ckpts[0]) * (size_t)(MAX_UNDO_CKPTS - 1));
        srv->n_undo_ckpts = MAX_UNDO_CKPTS - 1;
    }
    srv->undo_ckpts[srv->n_undo_ckpts++] = ck;
}

void xellm_serve_cache_slot_clear(cached_prefix *cp) {
    if (!cp) return;
    xellm_ckpt_free(cp->ckpt);
    free(cp->ids);
    memset(cp, 0, sizeof *cp);
}

void xellm_serve_cache_slot_save(cached_prefix *cp, const xellm_session *s,
                            const int32_t *ids, int n_ids, const xellm_sampler *sp) {
    xellm_serve_cache_slot_clear(cp);
    if (!s || n_ids <= 0 || n_ids != xellm_session_pos(s)) return;
    xellm_ckpt *ck = xellm_ckpt_save(s);
    if (!ck) return;
    int32_t *copy = malloc(sizeof(int32_t) * (size_t)n_ids);
    if (!copy) { xellm_ckpt_free(ck); return; }
    memcpy(copy, ids, sizeof(int32_t) * (size_t)n_ids);
    cp->ckpt = ck;
    cp->ids = copy;
    cp->n_ids = n_ids;
    if (sp) cp->sp = *sp;
}

/* ---------- default engine backend vtable ---------- */

static void engine_backend_get_info(void *ctx, xellm_serve_backend_info *out) {
    xellm_server *srv = (xellm_server *)ctx;
    memset(out, 0, sizeof *out);
    if (!srv) return;
    out->kernel = srv->engine ? xellm_engine_kernel(srv->engine) : "unknown";
    out->threads = srv->engine ? xellm_engine_threads(srv->engine) : 0;
    out->gpu_active = srv->engine ? xellm_engine_gpu_active(srv->engine) : 0;
    out->ctx_max = srv->ctx;
    out->kv_pos = srv->session ? xellm_session_pos(srv->session) : 0;
    out->n_vocab = srv->model ? srv->model->cfg.n_vocab : 0;
    out->has_vision = srv->vision != NULL;
    out->has_mtp = srv->session ? xellm_session_has_mtp(srv->session) : 0;
    out->has_dspark = srv->session ? xellm_session_has_dspark(srv->session) : 0;
    out->undo_depth = srv->n_undo_ckpts;
    out->chat_style = srv->model ? (int)xellm_model_chat_style(srv->model) : 0;
    out->kv_state_bytes = srv->session ? xellm_session_state_bytes(srv->session) : 0;
    if (srv->model) {
        xellm_model_mem_breakdown(srv->model, &out->mem);
    }
}

static int engine_backend_reset(void *ctx) {
    xellm_server *srv = (xellm_server *)ctx;
    if (!srv || !srv->session) return -1;
    for (int i = 0; i < MAX_CACHED_CKPTS; i++) {
        xellm_serve_cache_slot_clear(&srv->cache[i]);
    }
    undo_stack_clear(srv);
    xellm_session_reset(srv->session);
    return 0;
}

static int engine_backend_undo(void *ctx, int *new_pos_out) {
    xellm_server *srv = (xellm_server *)ctx;
    if (!srv || !srv->session || srv->n_undo_ckpts <= 0) return -1;
    xellm_ckpt *ck = srv->undo_ckpts[--srv->n_undo_ckpts];
    srv->undo_ckpts[srv->n_undo_ckpts] = NULL;
    int rc = xellm_ckpt_restore(srv->session, ck);
    xellm_ckpt_free(ck);
    if (rc != 0) return -1;
    int new_pos = xellm_session_pos(srv->session);
    for (int i = 0; i < MAX_CACHED_CKPTS; i++) {
        if (srv->cache[i].n_ids > new_pos) {
            xellm_serve_cache_slot_clear(&srv->cache[i]);
        }
    }
    if (new_pos_out) *new_pos_out = new_pos;
    return 0;
}

static int engine_backend_tokenize(void *ctx, const char *text, size_t len, int add_bos, int32_t **out_ids) {
    xellm_server *srv = (xellm_server *)ctx;
    if (!srv || !srv->tok) return -1;
    int real_add_bos = (add_bos < 0) ? xellm_tok_add_bos(srv->tok) : add_bos;
    return xellm_serve_tokenize_prompt(srv->tok, text, len, real_add_bos, out_ids);
}

static int engine_backend_detokenize(void *ctx, int32_t id, char *buf, size_t cap) {
    xellm_server *srv = (xellm_server *)ctx;
    if (!srv || !srv->tok) return -1;
    return xellm_tok_decode(srv->tok, id, 0, buf, (int)cap);
}

static int engine_backend_complete(void *ctx, xellm_server *srv, int fd, const void *json_root,
                                   const xellm_serve_req_meta *meta, int is_chat) {
    (void)ctx;
    undo_stack_push(srv);
    xellm_session_set_abort(srv->session, &srv->abort_flag);
    int rc = xellm_serve_handle_completions_common(srv, fd, (const json_val *)json_root, meta, is_chat);
    xellm_session_set_abort(srv->session, NULL);
    return rc;
}

static const xellm_serve_backend g_engine_backend = {
    .get_info   = engine_backend_get_info,
    .reset      = engine_backend_reset,
    .undo       = engine_backend_undo,
    .tokenize   = engine_backend_tokenize,
    .detokenize = engine_backend_detokenize,
    .complete   = engine_backend_complete,
    .destroy    = NULL,
};

int xellm_server_ensure_spec_bufs(xellm_server *srv, int need_slots) {
    if (!srv || !srv->model || !srv->session || need_slots <= 0) return -1;
    if (srv->spec_logits && srv->conv_snaps && srv->spec_alloc_slots >= need_slots) return 0;
    const size_t V = (size_t)srv->model->cfg.n_vocab;
    const size_t cb = xellm_session_conv_bytes(srv->session);
    const size_t lg_sz = sizeof(float) * V * (size_t)need_slots;
    const size_t cs_sz = cb > 0 ? cb * (size_t)need_slots : 64;
    float *nlg = realloc(srv->spec_logits, lg_sz);
    if (!nlg) return -1;
    srv->spec_logits = nlg;
    float *ncs = realloc(srv->conv_snaps, cs_sz);
    if (!ncs) return -1;
    srv->conv_snaps = ncs;
    srv->conv_bytes = cb;
    srv->spec_alloc_slots = need_slots;
    return 0;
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

static void server_init_common(xellm_server *srv, int ctx, const xellm_serve_cfg *cfg) {
    srv->ctx = ctx;
    srv->cfg = *cfg;
    derive_model_id(cfg->model_name, NULL, srv->model_id, sizeof srv->model_id);
    snprintf(srv->session_id, sizeof srv->session_id, "default");
    srv->ngram_on = cfg->ngram ? 1 : 0;
    srv->display_spec = cfg->display_spec ? 1 : 0;
    if (!cfg->think) {
        srv->reasoning_budget = 0;
    } else if (cfg->reasoning_budget != 0) {
        srv->reasoning_budget = cfg->reasoning_budget;
    } else {
        srv->reasoning_budget = -1;
    }
    srv->stop_pipe[0] = -1;
    srv->stop_pipe[1] = -1;
    atomic_init(&srv->cancel_req, 0);
    srv->abort_flag = 0;
    pthread_mutex_init(&srv->mu, NULL);
    pthread_cond_init(&srv->job_cv, NULL);
    pthread_cond_init(&srv->ready_cv, NULL);
}

xellm_server *xellm_server_new_with_backend(const xellm_serve_backend *backend, void *backend_ctx,
                                            int ctx, const xellm_serve_cfg *cfg) {
    if (!backend || !cfg) return NULL;
    xellm_server *srv = calloc(1, sizeof(xellm_server));
    if (!srv) return NULL;
    server_init_common(srv, ctx > 0 ? ctx : 4096, cfg);
    srv->backend = backend;
    srv->backend_ctx = backend_ctx;
    srv->mtp_on = cfg->mtp ? 1 : 0;
    srv->dspark_on = cfg->dspark ? 1 : 0;
    if (srv->ngram_on) {
        int ng_n = 0, ng_draft = 0;
        xellm_resolve_spec_windows(srv->max_mtp, cfg->ngram_n, cfg->ngram_draft, &ng_n, &ng_draft);
        int max_verify = srv->max_mtp > ng_draft ? srv->max_mtp : ng_draft;
        if (xellm_server_ensure_spec_bufs(srv, max_verify + 1) != 0) {
            srv->ngram_on = 0;
        }
    }
    srv->spec_on = (srv->ngram_on || srv->mtp_on || srv->dspark_on) ? 1 : 0;
    return srv;
}

xellm_server *xellm_server_new(xellm_engine *e, const xellm_model *m, xellm_tok *tk, int ctx, const xellm_serve_cfg *cfg) {
    if (!e || !m || !tk || !cfg) return NULL;
    xellm_server *srv = calloc(1, sizeof(xellm_server));
    if (!srv) return NULL;
    server_init_common(srv, ctx > 0 ? ctx : m->cfg.n_ctx, cfg);
    srv->backend = &g_engine_backend;
    srv->backend_ctx = srv;
    srv->engine = e;
    srv->model = m;
    srv->tok = tk;
    srv->session = xellm_session_new(e, srv->ctx);
    srv->logits = malloc(sizeof(float) * (size_t)m->cfg.n_vocab);
    if (cfg->mmproj_path && *cfg->mmproj_path) {
        srv->vision = xellm_vision_open(cfg->mmproj_path, xellm_engine_threads(e));
        if (srv->vision && xellm_vision_proj_dim(srv->vision) != m->cfg.n_embd) {
            fprintf(stderr, "warning: mmproj '%s' projection dim %d != model n_embd %d; disabling vision\n",
                    cfg->mmproj_path, xellm_vision_proj_dim(srv->vision), m->cfg.n_embd);
            xellm_vision_close(srv->vision);
            srv->vision = NULL;
        }
        if (srv->vision && cfg->image_max_size != 0) {
            xellm_vision_set_max_size(srv->vision, cfg->image_max_size);
        }
    }
    if (!srv->session || !srv->logits) {
        xellm_server_free(srv);
        return NULL;
    }
    if (cfg->kv_cache != 0) {
        srv->disk_cache = xellm_kv_cache_open_configured(m, xellm_session_kv_fmt(srv->session),
            xellm_engine_kv_cache_flags(srv->engine), cfg->kv_cache_dir, cfg->kv_cache_max);
    }
    xellm_chat_fmt fmt;
    xellm_get_chat_fmt(xellm_model_chat_style(srv->model), &fmt);
    srv->n_think_end = xellm_tok_encode(tk, fmt.think_close, (int)strlen(fmt.think_close), 1, srv->think_end_ids, 8);

    if ((cfg->dspark || (cfg->dspark_file && *cfg->dspark_file)) &&
        cfg->dspark_file && *cfg->dspark_file) {
        char derr[256] = { 0 };
        srv->dspark_model = xellm_dspark_load(cfg->dspark_file, derr, sizeof derr);
        if (!srv->dspark_model || xellm_session_attach_dspark(srv->session, srv->dspark_model) != 0) {
            if (cfg->dspark_explicit) {
                fprintf(stderr, "warning: DSpark load/attach failed (%s); disabling DSpark\n",
                        derr[0] ? derr : "incompatible model");
            }
            xellm_dspark_free(srv->dspark_model);
            srv->dspark_model = NULL;
        } else {
            int max_ds = cfg->dspark_draft > 0 ? cfg->dspark_draft : xellm_dspark_default_draft(srv->session);
            if (max_ds > 15) max_ds = 15;
            if (max_ds > 0 && xellm_server_ensure_spec_bufs(srv, max_ds + 1) == 0) {
                srv->dspark_on = 1;
                srv->max_mtp = max_ds;
            }
        }
    }
    if ((!srv->dspark_on || cfg->mtp_explicit) && cfg->mtp) {
        if (m->mtp.kind == XELLM_MTP_NONE) {
            if ((cfg->mtp_file && *cfg->mtp_file) ||
                (xellm_arch_profile_for(m)->has_embedded_nextn && m->cfg.nextn_layer >= 0)) {
                char err[256] = { 0 };
                if (xellm_model_load_mtp((xellm_model *)m, cfg->mtp_file, err, sizeof err) != 0) {
                    if (cfg->mtp_explicit)
                        fprintf(stderr, "warning: MTP load failed (%s); disabling MTP\n", err);
                }
            } else if (cfg->mtp_explicit) {
                fprintf(stderr, "warning: --mtp requested but no embedded NextN or companion mtp-*.gguf found; disabling MTP\n");
            }
        }
        if (m->mtp.kind != XELLM_MTP_NONE) {
            xellm_session_set_mtp(srv->session, 1);
            if (xellm_session_has_mtp(srv->session)) {
                int max_mtp = cfg->mtp_draft > 0 ? cfg->mtp_draft : xellm_mtp_default_draft(m);
                if (max_mtp > 15) max_mtp = 15;
                if (max_mtp > 0 && xellm_server_ensure_spec_bufs(srv, max_mtp + 1) == 0) {
                    srv->mtp_on = 1;
                    if (max_mtp > srv->max_mtp) srv->max_mtp = max_mtp;
                }
            }
        }
    }
    if (srv->ngram_on) {
        int ng_n = 0, ng_draft = 0;
        xellm_resolve_spec_windows(srv->max_mtp, cfg->ngram_n, cfg->ngram_draft, &ng_n, &ng_draft);
        int max_verify = srv->max_mtp > ng_draft ? srv->max_mtp : ng_draft;
        if (xellm_server_ensure_spec_bufs(srv, max_verify + 1) != 0) {
            srv->ngram_on = 0;
        }
    }
    srv->spec_on = (srv->ngram_on || srv->mtp_on || srv->dspark_on) ? 1 : 0;
    if (cfg->mem_watch && m) {
        if (memw_init_model(&srv->mem_watch, m, 0) == 0) {
            srv->mem_watch.nthreads = xellm_engine_threads(e);
            srv->mem_watch_on = 1;
            memw_status mst;
            memw_result mr = memw_sample(&srv->mem_watch, &mst);
            if (mr == MEMW_EVICTED || mr == MEMW_LOW_HEADROOM) {
                fprintf(stderr, "[serve] weights evicted (%d%% resident) — re-warming…\n", mst.res_pct);
                memw_rewarm_stats ws;
                memw_rewarm(&srv->mem_watch, NULL, NULL, &ws);
                char sz[32];
                memw_format_size(ws.warmed_bytes, sz, sizeof sz);
                fprintf(stderr, "[serve] weights warmed: +%s in %.1fs (%d%% resident)\n",
                        sz, ws.elapsed_sec, ws.after.res_pct);
            }
        }
    }
    return srv;
}

void xellm_server_free(xellm_server *srv) {
    if (!srv) return;
    if (srv->mem_watch_on) {
        memw_free(&srv->mem_watch);
        srv->mem_watch_on = 0;
    }
    if (srv->backend && srv->backend->destroy) {
        srv->backend->destroy(srv->backend_ctx);
    }
    for (int i = 0; i < MAX_CACHED_CKPTS; i++) {
        xellm_serve_cache_slot_clear(&srv->cache[i]);
    }
    undo_stack_clear(srv);
    steer_queue_clear_locked(srv);
    if (srv->stop_pipe[0] >= 0) close(srv->stop_pipe[0]);
    if (srv->stop_pipe[1] >= 0) close(srv->stop_pipe[1]);
    pthread_cond_destroy(&srv->ready_cv);
    pthread_cond_destroy(&srv->job_cv);
    pthread_mutex_destroy(&srv->mu);
    xellm_kv_cache_close(srv->disk_cache);
    free(srv->spec_logits);
    free(srv->conv_snaps);
    free(srv->logits);
    xellm_vision_close(srv->vision);
    xellm_session_free(srv->session);
    xellm_dspark_free(srv->dspark_model);
    free(srv);
}

/* ---------- thread-safe server control & steering helpers ---------- */

int xellm_server_is_cancelled(const xellm_server *srv) {
    if (!srv) return 0;
    return atomic_load_explicit(&srv->cancel_req, memory_order_acquire) != 0;
}

int xellm_server_steer_pending(xellm_server *srv) {
    if (!srv) return 0;
    pthread_mutex_lock(&srv->mu);
    int n = srv->steer_count;
    pthread_mutex_unlock(&srv->mu);
    return n;
}

char *xellm_server_pop_steer(xellm_server *srv) {
    if (!srv) return NULL;
    pthread_mutex_lock(&srv->mu);
    serve_steer_node *n = srv->steer_head;
    if (!n) {
        pthread_mutex_unlock(&srv->mu);
        return NULL;
    }
    srv->steer_head = n->next;
    if (!srv->steer_head) srv->steer_tail = NULL;
    if (srv->steer_count > 0) srv->steer_count--;
    pthread_mutex_unlock(&srv->mu);
    char *text = n->text;
    free(n);
    return text;
}

void xellm_server_snapshot_cfg(xellm_server *srv, xellm_serve_cfg *out_cfg) {
    if (!srv || !out_cfg) return;
    pthread_mutex_lock(&srv->mu);
    *out_cfg = srv->cfg;
    out_cfg->ngram = srv->ngram_on;
    out_cfg->display_spec = srv->display_spec;
    out_cfg->reasoning_budget = srv->reasoning_budget;
    pthread_mutex_unlock(&srv->mu);
}

void xellm_server_request_stop(xellm_server *srv) {
    if (!srv) return;
    atomic_store_explicit(&srv->cancel_req, 1, memory_order_release);
    srv->abort_flag = 1;
    pthread_mutex_lock(&srv->mu);
    srv->worker_stop = 1;
    int wfd = srv->stop_pipe[1];
    pthread_cond_broadcast(&srv->job_cv);
    pthread_mutex_unlock(&srv->mu);
    if (wfd >= 0) {
        char b = 1;
        ssize_t r = write(wfd, &b, 1);
        (void)r;
    }
}

int xellm_server_wait_ready(xellm_server *srv, int timeout_ms) {
    if (!srv) return -1;
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    ts.tv_sec += timeout_ms / 1000;
    ts.tv_nsec += (long)(timeout_ms % 1000) * 1000000L;
    if (ts.tv_nsec >= 1000000000L) {
        ts.tv_sec += 1;
        ts.tv_nsec -= 1000000000L;
    }
    pthread_mutex_lock(&srv->mu);
    while (!srv->listening && !srv->worker_stop) {
        if (pthread_cond_timedwait(&srv->ready_cv, &srv->mu, &ts) == ETIMEDOUT) break;
    }
    int ok = srv->listening ? srv->bound_port : -1;
    pthread_mutex_unlock(&srv->mu);
    return ok;
}

int xellm_server_bound_port(const xellm_server *srv) {
    return srv ? srv->bound_port : 0;
}

/* ---------- socket write helpers ---------- */

int xellm_serve_send_all(int fd, const void *buf, size_t len) {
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

int xellm_serve_send_http_json(int fd, int status, const char *status_text, const char *body, size_t body_len) {
    sbuf hdr;
    sbuf_init(&hdr);
    sbuf_printf(&hdr,
        "HTTP/1.1 %d %s\r\n"
        "Content-Type: application/json; charset=utf-8\r\n"
        "Content-Length: %zu\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Methods: GET, POST, PATCH, OPTIONS\r\n"
        "Access-Control-Allow-Headers: Content-Type, Authorization, X-Xellm-Events, X-Xellm-Session\r\n"
        "Connection: close\r\n\r\n",
        status, status_text, body_len);
    int rc = xellm_serve_send_all(fd, hdr.data, hdr.len);
    sbuf_free(&hdr);
    if (rc == 0 && body && body_len > 0) {
        rc = xellm_serve_send_all(fd, body, body_len);
    }
    return rc;
}

int xellm_serve_send_http_error(int fd, int status, const char *status_text,
                           const char *err_type, const char *msg) {
    sbuf b;
    sbuf_init(&b);
    sbuf_puts(&b, "{\"error\":{\"message\":");
    sbuf_puts_json_str(&b, msg ? msg : status_text);
    sbuf_puts(&b, ",\"type\":");
    sbuf_puts_json_str(&b, err_type ? err_type : "invalid_request_error");
    sbuf_puts(&b, ",\"param\":null,\"code\":null}}\n");
    int rc = xellm_serve_send_http_json(fd, status, status_text, b.data, b.len);
    sbuf_free(&b);
    return rc;
}

int xellm_serve_send_sse_headers(int fd) {
    const char *hdr =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream; charset=utf-8\r\n"
        "Cache-Control: no-cache\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Methods: GET, POST, PATCH, OPTIONS\r\n"
        "Access-Control-Allow-Headers: Content-Type, Authorization, X-Xellm-Events, X-Xellm-Session\r\n"
        "Connection: close\r\n\r\n";
    return xellm_serve_send_all(fd, hdr, strlen(hdr));
}

/* ---------- UTF-8 & stop-sequence helpers ---------- */

/* Returns number of trailing bytes (0..3) that form an incomplete multi-byte UTF-8 sequence. */
void xellm_serve_parse_stop_list(const json_val *root, stop_list *sl) {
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

int xellm_serve_send_chat_sse_chunk_ex(int fd, const char *req_id, long created, const char *model_id,
                                  const char *role, const char *reasoning, size_t reasoning_len,
                                  const char *content, size_t content_len, const char *finish_reason,
                                  const char *xellm_spec) {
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
    if (xellm_spec && *xellm_spec) {
        if (need_comma) sbuf_puts(&b, ",");
        sbuf_puts(&b, "\"xellm_spec\":");
        sbuf_puts_json_str(&b, xellm_spec);
        need_comma = 1;
    }
    sbuf_puts(&b, "},\"finish_reason\":");
    if (finish_reason) sbuf_puts_json_str(&b, finish_reason);
    else sbuf_puts(&b, "null");
    sbuf_puts(&b, "}]}\n\n");
    int rc = xellm_serve_send_all(fd, b.data, b.len);
    sbuf_free(&b);
    return rc;
}

int xellm_serve_send_chat_sse_chunk(int fd, const char *req_id, long created, const char *model_id,
                               const char *role, const char *reasoning, size_t reasoning_len,
                               const char *content, size_t content_len, const char *finish_reason) {
    return xellm_serve_send_chat_sse_chunk_ex(fd, req_id, created, model_id,
                                              role, reasoning, reasoning_len,
                                              content, content_len, finish_reason, NULL);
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

int xellm_serve_send_chat_tool_call_start_sse_chunk(int fd, const char *req_id, long created, const char *model_id,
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
    int rc = xellm_serve_send_all(fd, b.data, b.len);
    sbuf_free(&b);
    return rc;
}

int xellm_serve_send_chat_tool_call_arg_delta_sse_chunk(int fd, const char *req_id, long created, const char *model_id,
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
    int rc = xellm_serve_send_all(fd, b.data, b.len);
    sbuf_free(&b);
    return rc;
}

void xellm_serve_stream_tool_call_progress(xellm_server *srv, int fd, const char *req_id, long created,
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
                        if (xellm_serve_send_chat_tool_call_start_sse_chunk(fd, req_id, created, srv->model_id,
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
                                    if (xellm_serve_send_chat_tool_call_arg_delta_sse_chunk(fd, req_id, created, srv->model_id,
                                                                                n_tool_calls, "{}", 2) != 0) {
                                        *client_closed = 1;
                                        return;
                                    }
                                    st->args_opened = 1;
                                } else {
                                    if (xellm_serve_send_chat_tool_call_arg_delta_sse_chunk(fd, req_id, created, srv->model_id,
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
                    if (xellm_serve_send_chat_tool_call_arg_delta_sse_chunk(fd, req_id, created, srv->model_id,
                                                                n_tool_calls, open_delta.data, open_delta.len) != 0) {
                        *client_closed = 1;
                        sbuf_free(&open_delta);
                        return;
                    }
                    sbuf_free(&open_delta);

                    st->param_count++;
                    st->in_param = 1;
                    st->param_lead_done = 0;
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

                    /* Strip single structural leading \n (or \r\n) after <parameter=...> */
                    if (!st->param_lead_done) {
                        if (rem == 0) break;
                        if (vstart[0] == '\r') {
                            if (rem == 1 && !term) break;
                            if (rem >= 2 && vstart[1] == '\n') {
                                st->scan_off += 2;
                                vstart += 2;
                                rem -= 2;
                            }
                        } else if (vstart[0] == '\n') {
                            st->scan_off += 1;
                            vstart += 1;
                            rem -= 1;
                        }
                        st->param_lead_done = 1;
                        if (term && term < vstart) term = vstart;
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
                                if (xellm_serve_send_chat_tool_call_arg_delta_sse_chunk(fd, req_id, created, srv->model_id,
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
                            if (xellm_serve_send_chat_tool_call_arg_delta_sse_chunk(fd, req_id, created, srv->model_id,
                                                                        n_tool_calls, "\"\"", 2) != 0) {
                                *client_closed = 1;
                                return;
                            }
                        } else {
                            size_t val_total = (size_t)(term - vstart);
                            /* Strip single structural trailing \n (or \r\n) before </parameter> */
                            if (val_total > st->param_val_sent && vstart[val_total - 1] == '\n') {
                                val_total--;
                                if (val_total > st->param_val_sent && vstart[val_total - 1] == '\r') val_total--;
                            }
                            if (val_total > st->param_val_sent) {
                                size_t emit_bytes = val_total - st->param_val_sent;
                                sbuf chunk_buf;
                                sbuf_init(&chunk_buf);
                                if (st->param_is_str) {
                                    append_escaped_json_slice(&chunk_buf, vstart + st->param_val_sent, emit_bytes);
                                } else {
                                    sbuf_append(&chunk_buf, vstart + st->param_val_sent, emit_bytes);
                                }
                                if (xellm_serve_send_chat_tool_call_arg_delta_sse_chunk(fd, req_id, created, srv->model_id,
                                                                            n_tool_calls, chunk_buf.data, chunk_buf.len) != 0) {
                                    *client_closed = 1;
                                    sbuf_free(&chunk_buf);
                                    return;
                                }
                                sbuf_free(&chunk_buf);
                                st->param_val_sent = val_total;
                            }
                            if (st->param_is_str) {
                                if (xellm_serve_send_chat_tool_call_arg_delta_sse_chunk(fd, req_id, created, srv->model_id,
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
                        /* Hold back one trailing \r\n / \n in case </parameter> follows immediately */
                        if (safe_len > 0 && vstart[safe_len - 1] == '\n') {
                            safe_len--;
                            if (safe_len > 0 && vstart[safe_len - 1] == '\r') safe_len--;
                        } else if (safe_len > 0 && vstart[safe_len - 1] == '\r') {
                            safe_len--;
                        }
                        if (safe_len > 0) {
                            size_t inc = xellm_utf8_incomplete_tail(vstart, safe_len);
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
                            if (xellm_serve_send_chat_tool_call_arg_delta_sse_chunk(fd, req_id, created, srv->model_id,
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
                            if (xellm_serve_send_chat_tool_call_start_sse_chunk(fd, req_id, created, srv->model_id,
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
                            xellm_serve_send_chat_tool_call_arg_delta_sse_chunk(fd, req_id, created, srv->model_id,
                                                                    n_tool_calls, abeg + st->param_val_sent, total_avail - st->param_val_sent);
                            st->param_val_sent = total_avail;
                        }
                    } else {
                        size_t rem = body_len > a_start_off ? body_len - a_start_off : 0;
                        size_t hold = prefix_hold_len(abeg, rem, "</tool_call>", 12);
                        size_t safe = rem > hold ? rem - hold : 0;
                        if (safe > st->param_val_sent) {
                            xellm_serve_send_chat_tool_call_arg_delta_sse_chunk(fd, req_id, created, srv->model_id,
                                                                    n_tool_calls, abeg + st->param_val_sent, safe - st->param_val_sent);
                            st->param_val_sent = safe;
                        }
                    }
                }
            }
        }
    }
}

int xellm_serve_send_text_sse_chunk_ex(int fd, const char *req_id, long created, const char *model_id,
                                  const char *text, size_t text_len, const char *finish_reason,
                                  const char *xellm_spec) {
    sbuf b;
    sbuf_init(&b);
    sbuf_puts(&b, "data: {\"id\":");
    sbuf_puts_json_str(&b, req_id);
    sbuf_printf(&b, ",\"object\":\"text_completion\",\"created\":%ld,\"model\":", created);
    sbuf_puts_json_str(&b, model_id);
    sbuf_puts(&b, ",\"choices\":[{\"index\":0,\"text\":");
    sbuf_append_json_str(&b, text ? text : "", text_len);
    if (xellm_spec && *xellm_spec) {
        sbuf_puts(&b, ",\"xellm_spec\":");
        sbuf_puts_json_str(&b, xellm_spec);
    }
    sbuf_puts(&b, ",\"finish_reason\":");
    if (finish_reason) sbuf_puts_json_str(&b, finish_reason);
    else sbuf_puts(&b, "null");
    sbuf_puts(&b, "}]}\n\n");
    int rc = xellm_serve_send_all(fd, b.data, b.len);
    sbuf_free(&b);
    return rc;
}

int xellm_serve_send_text_sse_chunk(int fd, const char *req_id, long created, const char *model_id,
                               const char *text, size_t text_len, const char *finish_reason) {
    return xellm_serve_send_text_sse_chunk_ex(fd, req_id, created, model_id,
                                              text, text_len, finish_reason, NULL);
}

int xellm_serve_send_progress_warmup(int fd, size_t done_mb, size_t total_mb) {
    sbuf b;
    sbuf_init(&b);
    sbuf_printf(&b,
                "event: xellm.progress\n"
                "data: {\"phase\":\"warmup\",\"done_mb\":%zu,\"total_mb\":%zu}\n\n",
                done_mb, total_mb);
    int rc = xellm_serve_send_all(fd, b.data, b.len);
    sbuf_free(&b);
    return rc;
}

int xellm_serve_send_progress_vis(int fd, int img_idx, int orig_w, int orig_h,
                                  int scaled_w, int scaled_h, int grid_w, int grid_h,
                                  int tokens, int layer, int layers, int elapsed_ms) {
    sbuf b;
    sbuf_init(&b);
    sbuf_printf(&b,
                "event: xellm.progress\n"
                "data: {\"phase\":\"vis\",\"image_index\":%d,\"orig_w\":%d,\"orig_h\":%d"
                ",\"scaled_w\":%d,\"scaled_h\":%d,\"grid_w\":%d,\"grid_h\":%d"
                ",\"tokens\":%d,\"layer\":%d,\"layers\":%d,\"elapsed_ms\":%d}\n\n",
                img_idx, orig_w, orig_h, scaled_w, scaled_h, grid_w, grid_h,
                tokens, layer, layers, elapsed_ms);
    int rc = xellm_serve_send_all(fd, b.data, b.len);
    sbuf_free(&b);
    return rc;
}

int xellm_serve_send_progress_pp(int fd, const char *reason, int done, int total,
                                 double tok_s, const xellm_serve_pp_img_info *img_info) {
    sbuf b;
    sbuf_init(&b);
    sbuf_puts(&b, "event: xellm.progress\ndata: {\"phase\":\"pp\",\"reason\":");
    sbuf_puts_json_str(&b, (reason && *reason) ? reason : "prompt");
    sbuf_printf(&b, ",\"done\":%d,\"total\":%d,\"tok_s\":%.1f", done, total, tok_s);
    if (img_info) {
        sbuf_printf(&b,
                    ",\"image\":{\"index\":%d,\"grid_w\":%d,\"grid_h\":%d"
                    ",\"tiles_done\":%d,\"tiles_total\":%d}",
                    img_info->index, img_info->grid_w, img_info->grid_h,
                    img_info->tiles_done, img_info->tiles_total);
    }
    sbuf_puts(&b, "}\n\n");
    int rc = xellm_serve_send_all(fd, b.data, b.len);
    sbuf_free(&b);
    return rc;
}

int xellm_serve_send_steered(int fd, const char *text, int tokens) {
    sbuf b;
    sbuf_init(&b);
    sbuf_puts(&b, "event: xellm.steered\ndata: {\"text\":");
    sbuf_puts_json_str(&b, text ? text : "");
    sbuf_printf(&b, ",\"tokens\":%d}\n\n", tokens);
    int rc = xellm_serve_send_all(fd, b.data, b.len);
    sbuf_free(&b);
    return rc;
}

int xellm_serve_send_stats(int fd, const xellm_serve_turn_stats *stats) {
    if (!stats) return -1;
    sbuf b;
    sbuf_init(&b);
    sbuf_printf(&b,
                "event: xellm.stats\n"
                "data: {\"pp_tok\":%d,\"pp_tps\":%.2f,\"tg_tok\":%d,\"tg_tps\":%.2f"
                ",\"ngram_acc\":%d,\"ngram_att\":%d,\"mtp_acc\":%d,\"mtp_att\":%d"
                ",\"dspark_acc\":%d,\"dspark_att\":%d,\"ctx_used\":%d,\"ctx_max\":%d}\n\n",
                stats->pp_tok, stats->pp_tps, stats->tg_tok, stats->tg_tps,
                stats->ngram_acc, stats->ngram_att, stats->mtp_acc, stats->mtp_att,
                stats->dspark_acc, stats->dspark_att, stats->ctx_used, stats->ctx_max);
    int rc = xellm_serve_send_all(fd, b.data, b.len);
    sbuf_free(&b);
    return rc;
}

int xellm_serve_send_usage_sse_chunk(int fd, const char *req_id, long created, const char *model_id,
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
    int rc = xellm_serve_send_all(fd, b.data, b.len);
    sbuf_free(&b);
    return rc;
}

/* ---------- endpoint handlers ---------- */

static int handle_models(xellm_server *srv, int fd) {
    long now_ts = (long)time(NULL);
    sbuf b;
    sbuf_init(&b);
    sbuf_puts(&b, "{\"object\":\"list\",\"data\":[{\"id\":");
    sbuf_puts_json_str(&b, srv->model_id);
    sbuf_printf(&b, ",\"object\":\"model\",\"created\":%ld,\"owned_by\":\"xellm\"}]}\n", now_ts);
    int rc = xellm_serve_send_http_json(fd, 200, "OK", b.data, b.len);
    sbuf_free(&b);
    return rc;
}

static int handle_health(xellm_server *srv, int fd) {
    pthread_mutex_lock(&srv->mu);
    int busy = srv->busy;
    pthread_mutex_unlock(&srv->mu);
    sbuf b;
    sbuf_init(&b);
    sbuf_puts(&b, "{\"status\":\"ok\",\"model\":");
    sbuf_puts_json_str(&b, srv->model_id);
    sbuf_printf(&b, ",\"busy\":%s}\n", busy ? "true" : "false");
    int rc = xellm_serve_send_http_json(fd, 200, "OK", b.data, b.len);
    sbuf_free(&b);
    return rc;
}

/* ---------- xellm session & live control endpoints ---------- */

static void serialize_session_json(xellm_server *srv, sbuf *b) {
    xellm_serve_backend_info info;
    memset(&info, 0, sizeof info);
    if (srv->backend && srv->backend->get_info) {
        srv->backend->get_info(srv->backend_ctx, &info);
    }

    pthread_mutex_lock(&srv->mu);
    char sid[64];
    snprintf(sid, sizeof sid, "%s", srv->session_id);
    int busy = srv->busy;
    int steer_q = srv->steer_count;
    int spec_on = srv->spec_on;
    int ngram_on = srv->ngram_on;
    int mtp_on = srv->cfg.mtp ? 1 : 0;
    int dspark_on = srv->cfg.dspark ? 1 : 0;
    int think_on = srv->cfg.think ? 1 : 0;
    int reasoning_budget = srv->reasoning_budget;
    int raw_on = srv->cfg.raw ? 1 : 0;
    int display_spec = srv->display_spec ? 1 : 0;
    xellm_serve_cfg scfg = srv->cfg;
    pthread_mutex_unlock(&srv->mu);

    const xellm_model_mem_stats *mem = &info.mem;

    sbuf_puts(b, "{\"session_id\":");
    sbuf_puts_json_str(b, sid);
    sbuf_printf(b, ",\"busy\":%s", busy ? "true" : "false");
    sbuf_printf(b, ",\"kv\":{\"pos\":%d,\"ctx\":%d,\"state_bytes\":%zu}",
                info.kv_pos, info.ctx_max > 0 ? info.ctx_max : srv->ctx, info.kv_state_bytes);
    sbuf_printf(b, ",\"undo_depth\":%d,\"steer_queued\":%d", info.undo_depth, steer_q);

    sbuf_puts(b, ",\"model\":{\"id\":");
    sbuf_puts_json_str(b, srv->model_id);
    sbuf_printf(b, ",\"vision\":%s,\"has_mtp\":%s,\"has_dspark\":%s}",
                info.has_vision ? "true" : "false",
                info.has_mtp ? "true" : "false",
                info.has_dspark ? "true" : "false");

    sbuf_puts(b, ",\"backend\":{\"kernel\":");
    sbuf_puts_json_str(b, info.kernel ? info.kernel : "unknown");
    sbuf_printf(b, ",\"threads\":%d,\"gpu\":%s}", info.threads, info.gpu_active ? "true" : "false");

    sbuf_printf(b,
        ",\"memory\":{\"ram_total_bytes\":%zu,\"ram_trunk_bytes\":%zu,\"ram_head_bytes\":%zu"
        ",\"ram_moe_bytes\":%zu,\"ram_mtp_bytes\":%zu"
        ",\"mmap_total_bytes\":%zu,\"mmap_embd_bytes\":%zu,\"mmap_ple_bytes\":%zu"
        ",\"mmap_moe_bytes\":%zu,\"mmap_other_bytes\":%zu"
        ",\"moe_total_bytes\":%zu,\"moe_active_bytes\":%zu,\"mmap_moe_active_bytes\":%zu"
        ",\"moe_n_expert\":%d,\"moe_n_active\":%d,\"gguf_weight_bytes\":%zu}",
        mem->ram_total_bytes, mem->ram_trunk_bytes, mem->ram_head_bytes,
        mem->ram_moe_bytes, mem->ram_mtp_bytes,
        mem->mmap_total_bytes, mem->mmap_embd_bytes, mem->mmap_ple_bytes,
        mem->mmap_moe_bytes, mem->mmap_other_bytes,
        mem->moe_total_bytes, mem->moe_active_bytes, mem->mmap_moe_active_bytes,
        mem->moe_n_expert, mem->moe_n_active, mem->gguf_weight_bytes);

    sbuf_printf(b,
        ",\"flags\":{\"spec\":%s,\"ngram\":%s,\"mtp\":%s,\"dspark\":%s"
        ",\"think\":%s,\"reasoning_budget\":%d,\"raw\":%s,\"display_spec\":%s}",
        spec_on ? "true" : "false",
        ngram_on ? "true" : "false",
        mtp_on ? "true" : "false",
        dspark_on ? "true" : "false",
        think_on ? "true" : "false",
        reasoning_budget,
        raw_on ? "true" : "false",
        display_spec ? "true" : "false");

    sbuf_printf(b,
        ",\"sampling\":{\"temperature\":%.4g,\"top_k\":%d,\"top_p\":%.4g,\"min_p\":%.4g"
        ",\"repeat_penalty\":%.4g,\"repeat_last_n\":%d,\"seed\":%llu,\"max_tokens\":%d}}\n",
        (double)scfg.temp, scfg.top_k, (double)scfg.top_p, (double)scfg.min_p,
        (double)scfg.repeat_penalty, scfg.penalty_last_n,
        (unsigned long long)scfg.seed, scfg.max_tokens);
}

static int handle_session_get(xellm_server *srv, int fd) {
    sbuf b;
    sbuf_init(&b);
    serialize_session_json(srv, &b);
    int rc = xellm_serve_send_http_json(fd, 200, "OK", b.data, b.len);
    sbuf_free(&b);
    return rc;
}

static int handle_session_post(xellm_server *srv, int fd, const char *body, size_t body_len) {
    char req_id[64] = { 0 };
    if (body && body_len > 0) {
        json_val *root = j_parse(body);
        if (!root || root->type != json_type_object) {
            jval_free(root);
            return xellm_serve_send_http_error(fd, 400, "Bad Request", "invalid_request_error",
                                               "Invalid JSON request body");
        }
        const json_val *sid_v = j_get(root, "session_id");
        if (!sid_v) sid_v = j_get(root, "id");
        const char *sid_s = j_str(sid_v, NULL);
        if (sid_s && *sid_s) {
            snprintf(req_id, sizeof req_id, "%s", sid_s);
        }
        jval_free(root);
    }

    pthread_mutex_lock(&srv->mu);
    if (srv->busy) {
        pthread_mutex_unlock(&srv->mu);
        return xellm_serve_send_http_error(fd, 409, "Conflict", "server_busy",
                                           "Cannot create or switch session while inference is active");
    }
    if (req_id[0] == '\0') {
        snprintf(req_id, sizeof req_id, "sess-%llu", (unsigned long long)(++srv->session_seq));
    }
    int changed = strcmp(srv->session_id, req_id) != 0;
    if (changed) {
        snprintf(srv->session_id, sizeof srv->session_id, "%s", req_id);
        steer_queue_clear_locked(srv);
    }
    pthread_mutex_unlock(&srv->mu);

    if (changed && srv->backend && srv->backend->reset) {
        srv->backend->reset(srv->backend_ctx);
    }
    return handle_session_get(srv, fd);
}

static void apply_sampling_patch(xellm_serve_cfg *cfg, const json_val *obj) {
    if (!obj || obj->type != json_type_object) return;
    const json_val *v;
    if ((v = j_get(obj, "temperature")) || (v = j_get(obj, "temp"))) {
        if (v->type == json_type_number) {
            float t = (float)j_num(v, cfg->temp);
            if (t < 0.0f) t = 0.0f;
            cfg->temp = t;
        }
    }
    if ((v = j_get(obj, "top_k")) && v->type == json_type_number) cfg->top_k = j_int(v, cfg->top_k);
    if ((v = j_get(obj, "top_p")) && v->type == json_type_number) cfg->top_p = (float)j_num(v, cfg->top_p);
    if ((v = j_get(obj, "min_p")) && v->type == json_type_number) cfg->min_p = (float)j_num(v, cfg->min_p);
    if ((v = j_get(obj, "repeat_penalty")) && v->type == json_type_number)
        cfg->repeat_penalty = (float)j_num(v, cfg->repeat_penalty);
    if ((v = j_get(obj, "repeat_last_n")) || (v = j_get(obj, "penalty_last_n"))) {
        if (v->type == json_type_number) cfg->penalty_last_n = j_int(v, cfg->penalty_last_n);
    }
    if ((v = j_get(obj, "seed")) && v->type == json_type_number) cfg->seed = (uint64_t)j_num(v, (double)cfg->seed);
    if ((v = j_get(obj, "max_tokens")) && v->type == json_type_number) cfg->max_tokens = j_int(v, cfg->max_tokens);
}

static int handle_session_patch(xellm_server *srv, int fd, const char *body) {
    json_val *root = j_parse(body);
    if (!root || root->type != json_type_object) {
        jval_free(root);
        return xellm_serve_send_http_error(fd, 400, "Bad Request", "invalid_request_error",
                                           "Invalid JSON request body");
    }

    pthread_mutex_lock(&srv->mu);
    const json_val *v;
    if ((v = j_get(root, "spec")) != NULL) {
        int b = j_bool(v, srv->spec_on);
        srv->spec_on = b;
        srv->ngram_on = b;
        srv->cfg.mtp = b;
        srv->cfg.dspark = b;
    }
    if ((v = j_get(root, "ngram")) != NULL) srv->ngram_on = j_bool(v, srv->ngram_on);
    if ((v = j_get(root, "mtp")) != NULL) srv->cfg.mtp = j_bool(v, srv->cfg.mtp);
    if ((v = j_get(root, "dspark")) != NULL) srv->cfg.dspark = j_bool(v, srv->cfg.dspark);
    srv->spec_on = (srv->ngram_on || srv->cfg.mtp || srv->cfg.dspark) ? 1 : 0;

    if ((v = j_get(root, "think")) != NULL) {
        int b = j_bool(v, srv->cfg.think);
        srv->cfg.think = b;
        if (!b) srv->reasoning_budget = 0;
        else if (srv->reasoning_budget == 0) srv->reasoning_budget = -1;
    }
    if ((v = j_get(root, "reasoning_budget")) != NULL && v->type == json_type_number) {
        int rb = j_int(v, srv->reasoning_budget);
        srv->reasoning_budget = rb;
        srv->cfg.think = (rb == 0) ? 0 : 1;
    }
    if ((v = j_get(root, "raw")) != NULL) srv->cfg.raw = j_bool(v, srv->cfg.raw);
    if ((v = j_get(root, "display_spec")) != NULL) srv->display_spec = j_bool(v, srv->display_spec);

    apply_sampling_patch(&srv->cfg, root);
    const json_val *samp = j_get(root, "sampling");
    if (samp) apply_sampling_patch(&srv->cfg, samp);
    pthread_mutex_unlock(&srv->mu);

    jval_free(root);
    return handle_session_get(srv, fd);
}

static int handle_session_undo(xellm_server *srv, int fd) {
    pthread_mutex_lock(&srv->mu);
    if (srv->busy) {
        pthread_mutex_unlock(&srv->mu);
        return xellm_serve_send_http_error(fd, 409, "Conflict", "server_busy",
                                           "Cannot undo while inference is active");
    }
    pthread_mutex_unlock(&srv->mu);

    int new_pos = 0;
    if (!srv->backend || !srv->backend->undo || srv->backend->undo(srv->backend_ctx, &new_pos) != 0) {
        return xellm_serve_send_http_error(fd, 400, "Bad Request", "invalid_request_error",
                                           "Nothing to undo");
    }
    xellm_serve_backend_info info;
    memset(&info, 0, sizeof info);
    if (srv->backend->get_info) srv->backend->get_info(srv->backend_ctx, &info);

    sbuf b;
    sbuf_init(&b);
    sbuf_printf(&b, "{\"status\":\"ok\",\"pos\":%d,\"undo_depth\":%d}\n", new_pos, info.undo_depth);
    int rc = xellm_serve_send_http_json(fd, 200, "OK", b.data, b.len);
    sbuf_free(&b);
    return rc;
}

static int handle_session_reset(xellm_server *srv, int fd) {
    pthread_mutex_lock(&srv->mu);
    if (srv->busy) {
        pthread_mutex_unlock(&srv->mu);
        return xellm_serve_send_http_error(fd, 409, "Conflict", "server_busy",
                                           "Cannot reset session while inference is active");
    }
    steer_queue_clear_locked(srv);
    char sid[64];
    snprintf(sid, sizeof sid, "%s", srv->session_id);
    pthread_mutex_unlock(&srv->mu);

    if (srv->backend && srv->backend->reset) {
        srv->backend->reset(srv->backend_ctx);
    }
    sbuf b;
    sbuf_init(&b);
    sbuf_puts(&b, "{\"status\":\"ok\",\"session_id\":");
    sbuf_puts_json_str(&b, sid);
    sbuf_puts(&b, ",\"pos\":0}\n");
    int rc = xellm_serve_send_http_json(fd, 200, "OK", b.data, b.len);
    sbuf_free(&b);
    return rc;
}

static int handle_cancel(xellm_server *srv, int fd) {
    atomic_store_explicit(&srv->cancel_req, 1, memory_order_release);
    srv->abort_flag = 1;
    pthread_mutex_lock(&srv->mu);
    int was_busy = srv->busy;
    pthread_mutex_unlock(&srv->mu);

    sbuf b;
    sbuf_init(&b);
    sbuf_printf(&b, "{\"status\":\"ok\",\"cancelled\":true,\"was_busy\":%s}\n",
                was_busy ? "true" : "false");
    int rc = xellm_serve_send_http_json(fd, 200, "OK", b.data, b.len);
    sbuf_free(&b);
    return rc;
}

static int handle_steer(xellm_server *srv, int fd, const char *body) {
    json_val *root = j_parse(body);
    if (!root || root->type != json_type_object) {
        jval_free(root);
        return xellm_serve_send_http_error(fd, 400, "Bad Request", "invalid_request_error",
                                           "Invalid JSON request body");
    }
    const json_val *tv = j_get(root, "text");
    const char *text = j_str(tv, NULL);
    size_t tlen = j_slen(tv);
    if (!text || tlen == 0) {
        jval_free(root);
        return xellm_serve_send_http_error(fd, 400, "Bad Request", "invalid_request_error",
                                           "Missing or empty 'text' field");
    }

    serve_steer_node *node = calloc(1, sizeof *node);
    char *copy = malloc(tlen + 1);
    if (!node || !copy) {
        free(node);
        free(copy);
        jval_free(root);
        return xellm_serve_send_http_error(fd, 500, "Internal Server Error", "server_error",
                                           "Out of memory");
    }
    memcpy(copy, text, tlen);
    copy[tlen] = '\0';
    node->text = copy;
    jval_free(root);

    pthread_mutex_lock(&srv->mu);
    if (srv->steer_tail) srv->steer_tail->next = node;
    else srv->steer_head = node;
    srv->steer_tail = node;
    srv->steer_count++;
    int queued = srv->steer_count;
    pthread_mutex_unlock(&srv->mu);

    sbuf b;
    sbuf_init(&b);
    sbuf_printf(&b, "{\"status\":\"accepted\",\"queued\":%d}\n", queued);
    int rc = xellm_serve_send_http_json(fd, 202, "Accepted", b.data, b.len);
    sbuf_free(&b);
    return rc;
}

static int handle_tokens_endpoint(xellm_server *srv, int fd, const char *path, const json_val *root) {
    if (!srv->backend || !srv->backend->tokenize) {
        return xellm_serve_send_http_error(fd, 501, "Not Implemented", "server_error",
                                           "Tokenizer not available on this backend");
    }

    const json_val *msgs = j_get(root, "messages");
    if (!msgs) {
        const json_val *inp = j_get(root, "input");
        const json_val *inp0 = j_arr_get(inp, 0);
        if (inp0 && inp0->type == json_type_object) {
            msgs = inp;
        }
    }

    xellm_serve_backend_info info;
    memset(&info, 0, sizeof info);
    if (srv->backend->get_info) srv->backend->get_info(srv->backend_ctx, &info);

    sbuf text_buf;
    sbuf_init(&text_buf);
    int add_bos = -1;
    const json_val *as = j_get(root, "add_special");
    if (!as) as = j_get(root, "add_bos");
    if (as) add_bos = j_bool(as, 1);

    int has_input = 0;
    if (j_arr_len(msgs) > 0) {
        if (build_chatml_prompt(srv->cfg.system_prompt, (xellm_chat_style)info.chat_style, root, msgs, srv->cfg.think, &text_buf, NULL) != 0) {
            sbuf_free(&text_buf);
            return xellm_serve_send_http_error(fd, 400, "Bad Request", "invalid_request_error",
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
        return xellm_serve_send_http_error(fd, 400, "Bad Request", "invalid_request_error",
                               "Missing or invalid 'input', 'messages', 'prompt', or 'content' in request body");
    }

    int32_t *ids = NULL;
    int n_toks = srv->backend->tokenize(srv->backend_ctx, text_buf.data ? text_buf.data : "", text_buf.len, add_bos, &ids);
    sbuf_free(&text_buf);

    if (n_toks < 0) {
        return xellm_serve_send_http_error(fd, 500, "Internal Server Error", "server_error",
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
                int pl = srv->backend->detokenize
                    ? srv->backend->detokenize(srv->backend_ctx, ids[i], piece, sizeof piece) : 0;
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

    int rc = xellm_serve_send_http_json(fd, 200, "OK", resp.data, resp.len);
    sbuf_free(&resp);
    return rc;
}

/* ---------- picohttpparser HTTP request reader & router ---------- */

static int hdr_name_eq(const struct phr_header *h, const char *name) {
    size_t nlen = strlen(name);
    return h->name_len == nlen && strncasecmp(h->name, name, nlen) == 0;
}

static int parse_hdr_bool(const char *v, size_t len) {
    while (len > 0 && (*v == ' ' || *v == '\t')) { v++; len--; }
    while (len > 0 && (v[len - 1] == ' ' || v[len - 1] == '\t')) len--;
    if (len == 1 && v[0] == '1') return 1;
    if (len == 4 && !strncasecmp(v, "true", 4)) return 1;
    if (len == 3 && !strncasecmp(v, "yes", 3)) return 1;
    if (len == 2 && !strncasecmp(v, "on", 2)) return 1;
    return 0;
}

static int serve_handle_fd_ex(xellm_server *srv, int client_fd, int async_worker, int *fd_handed_off) {
    if (fd_handed_off) *fd_handed_off = 0;
    if (!srv || client_fd < 0) return -1;

    sbuf req;
    sbuf_init(&req);
    char tmp[4096];

    const char *phr_method = NULL, *phr_path = NULL;
    size_t phr_method_len = 0, phr_path_len = 0;
    int minor_version = 1;
    struct phr_header headers[64];
    size_t num_headers = 0;
    size_t prev_len = 0;
    int pret = -2;

    while (pret == -2) {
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
        prev_len = req.len;
        if (sbuf_append(&req, tmp, (size_t)n) != 0 || req.len > (16u << 20)) {
            sbuf_free(&req);
            return -1;
        }
        num_headers = sizeof(headers) / sizeof(headers[0]);
        pret = phr_parse_request(req.data, req.len,
                                 &phr_method, &phr_method_len,
                                 &phr_path, &phr_path_len,
                                 &minor_version, headers, &num_headers, prev_len);
        if (pret == -1) {
            sbuf_free(&req);
            return xellm_serve_send_http_error(client_fd, 400, "Bad Request", "invalid_request_error",
                                               "Malformed HTTP request");
        }
    }

    size_t hdr_end = (size_t)pret;

    /* Copy method, path, and parsed headers before reading body (sbuf may realloc). */
    char method[16] = { 0 };
    char path[256] = { 0 };
    size_t mcopy = phr_method_len < sizeof(method) - 1 ? phr_method_len : sizeof(method) - 1;
    size_t pcopy = phr_path_len < sizeof(path) - 1 ? phr_path_len : sizeof(path) - 1;
    memcpy(method, phr_method, mcopy);
    memcpy(path, phr_path, pcopy);

    char *q = strchr(path, '?');
    if (q) *q = '\0';

    long content_len = 0;
    xellm_serve_req_meta meta;
    memset(&meta, 0, sizeof meta);

    for (size_t i = 0; i < num_headers; i++) {
        if (hdr_name_eq(&headers[i], "Content-Length")) {
            char clbuf[32] = { 0 };
            size_t cl = headers[i].value_len < sizeof(clbuf) - 1 ? headers[i].value_len : sizeof(clbuf) - 1;
            memcpy(clbuf, headers[i].value, cl);
            content_len = strtol(clbuf, NULL, 10);
        } else if (hdr_name_eq(&headers[i], "X-Xellm-Events")) {
            meta.xellm_events = parse_hdr_bool(headers[i].value, headers[i].value_len);
        } else if (hdr_name_eq(&headers[i], "X-Xellm-Session")) {
            size_t sl = headers[i].value_len < sizeof(meta.session_id) - 1 ? headers[i].value_len : sizeof(meta.session_id) - 1;
            memcpy(meta.session_id, headers[i].value, sl);
            meta.session_id[sl] = '\0';
        } else if (hdr_name_eq(&headers[i], "Authorization")) {
            size_t al = headers[i].value_len < sizeof(meta.authorization) - 1 ? headers[i].value_len : sizeof(meta.authorization) - 1;
            memcpy(meta.authorization, headers[i].value, al);
            meta.authorization[al] = '\0';
        }
    }

    if (content_len < 0 || content_len > (16L << 20)) {
        sbuf_free(&req);
        return xellm_serve_send_http_error(client_fd, 413, "Payload Too Large", "invalid_request_error",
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

    const char *body = req.data + hdr_end;
    size_t body_len = req.len >= hdr_end ? req.len - hdr_end : 0;

    if (!strcmp(method, "OPTIONS")) {
        const char *resp =
            "HTTP/1.1 204 No Content\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Access-Control-Allow-Methods: GET, POST, PATCH, OPTIONS\r\n"
            "Access-Control-Allow-Headers: Content-Type, Authorization, X-Xellm-Events, X-Xellm-Session\r\n"
            "Content-Length: 0\r\n"
            "Connection: close\r\n\r\n";
        int rc = xellm_serve_send_all(client_fd, resp, strlen(resp));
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

    /* xellm session & live control endpoints (always handled on control thread) */
    if (!strcmp(path, "/v1/xellm/session")) {
        int rc;
        if (!strcmp(method, "GET")) rc = handle_session_get(srv, client_fd);
        else if (!strcmp(method, "POST")) rc = handle_session_post(srv, client_fd, body, body_len);
        else if (!strcmp(method, "PATCH")) rc = handle_session_patch(srv, client_fd, body);
        else rc = xellm_serve_send_http_error(client_fd, 405, "Method Not Allowed", "invalid_request_error",
                                              "Supported methods: GET, POST, PATCH");
        fprintf(stderr, "[serve] %s %s\n", method, path);
        sbuf_free(&req);
        return rc;
    }
    if (!strcmp(method, "POST") && !strcmp(path, "/v1/xellm/session/undo")) {
        fprintf(stderr, "[serve] POST /v1/xellm/session/undo\n");
        int rc = handle_session_undo(srv, client_fd);
        sbuf_free(&req);
        return rc;
    }
    if (!strcmp(method, "POST") && !strcmp(path, "/v1/xellm/session/reset")) {
        fprintf(stderr, "[serve] POST /v1/xellm/session/reset\n");
        int rc = handle_session_reset(srv, client_fd);
        sbuf_free(&req);
        return rc;
    }
    if (!strcmp(method, "POST") && !strcmp(path, "/v1/xellm/cancel")) {
        fprintf(stderr, "[serve] POST /v1/xellm/cancel\n");
        int rc = handle_cancel(srv, client_fd);
        sbuf_free(&req);
        return rc;
    }
    if (!strcmp(method, "POST") && !strcmp(path, "/v1/xellm/steer")) {
        fprintf(stderr, "[serve] POST /v1/xellm/steer (%zu bytes)\n", body_len);
        int rc = handle_steer(srv, client_fd, body);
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
        json_val *root = j_parse(body);
        if (!root || root->type != json_type_object) {
            jval_free(root);
            sbuf_free(&req);
            return xellm_serve_send_http_error(client_fd, 400, "Bad Request", "invalid_request_error",
                                   "Invalid JSON request body");
        }
        if (is_tokens_ep) {
            int rc = handle_tokens_endpoint(srv, client_fd, path, root);
            jval_free(root);
            sbuf_free(&req);
            return rc;
        }

        if (!meta.xellm_events) {
            const json_val *ev_v = j_get(root, "xellm_events");
            if (ev_v) meta.xellm_events = j_bool(ev_v, 0);
        }
        if (meta.session_id[0] == '\0') {
            const char *sid_j = j_str(j_get(root, "xellm_session"), NULL);
            if (sid_j && *sid_j) snprintf(meta.session_id, sizeof meta.session_id, "%s", sid_j);
        }

        if (async_worker) {
            pthread_mutex_lock(&srv->mu);
            if (srv->busy || srv->job_pending) {
                pthread_mutex_unlock(&srv->mu);
                fprintf(stderr, "[serve] POST %s 429 (server busy)\n", path);
                jval_free(root);
                sbuf_free(&req);
                return xellm_serve_send_http_error(client_fd, 429, "Too Many Requests", "server_busy",
                                                   "Server is busy with an active inference request");
            }
            fprintf(stderr, "[serve] -> POST %s (stream=%d, events=%d%s%s)\n",
                    path, j_bool(j_get(root, "stream"), 0), meta.xellm_events,
                    meta.session_id[0] ? ", session=" : "", meta.session_id);
            srv->job_fd = client_fd;
            srv->job_root = root;
            srv->job_meta = meta;
            srv->job_is_chat = is_chat_ep;
            srv->job_pending = 1;
            pthread_cond_signal(&srv->job_cv);
            pthread_mutex_unlock(&srv->mu);
            if (fd_handed_off) *fd_handed_off = 1;
            sbuf_free(&req);
            return 0;
        }

        /* Synchronous single-fd mode (used by unit tests calling xellm_server_handle_fd). */
        pthread_mutex_lock(&srv->mu);
        srv->busy = 1;
        atomic_store_explicit(&srv->cancel_req, 0, memory_order_release);
        srv->abort_flag = 0;
        pthread_mutex_unlock(&srv->mu);

        int rc = (srv->backend && srv->backend->complete)
            ? srv->backend->complete(srv->backend_ctx, srv, client_fd, root, &meta, is_chat_ep)
            : xellm_serve_send_http_error(client_fd, 501, "Not Implemented", "server_error", "No completion backend");

        pthread_mutex_lock(&srv->mu);
        srv->busy = 0;
        pthread_mutex_unlock(&srv->mu);

        jval_free(root);
        sbuf_free(&req);
        return rc;
    }

    sbuf_free(&req);
    return xellm_serve_send_http_error(client_fd, 404, "Not Found", "invalid_request_error",
                           "Unknown endpoint");
}

int xellm_server_handle_fd(xellm_server *srv, int client_fd) {
    return serve_handle_fd_ex(srv, client_fd, 0, NULL);
}

/* ---------- inference worker thread ---------- */

static void *serve_worker_main(void *arg) {
    xellm_server *srv = (xellm_server *)arg;
    for (;;) {
        pthread_mutex_lock(&srv->mu);
        while (!srv->job_pending && !srv->worker_stop) {
            pthread_cond_wait(&srv->job_cv, &srv->mu);
        }
        if (srv->worker_stop && !srv->job_pending) {
            pthread_mutex_unlock(&srv->mu);
            break;
        }
        int fd = srv->job_fd;
        json_val *root = srv->job_root;
        xellm_serve_req_meta meta = srv->job_meta;
        int is_chat = srv->job_is_chat;
        srv->job_fd = -1;
        srv->job_root = NULL;
        srv->job_pending = 0;
        srv->busy = 1;
        atomic_store_explicit(&srv->cancel_req, 0, memory_order_release);
        srv->abort_flag = 0;
        pthread_mutex_unlock(&srv->mu);

        if (srv->backend && srv->backend->complete) {
            srv->backend->complete(srv->backend_ctx, srv, fd, root, &meta, is_chat);
        } else {
            xellm_serve_send_http_error(fd, 501, "Not Implemented", "server_error", "No completion backend");
        }
        close(fd);
        jval_free(root);

        pthread_mutex_lock(&srv->mu);
        srv->busy = 0;
        pthread_mutex_unlock(&srv->mu);
    }
    return NULL;
}

/* ---------- 2-thread TCP + Unix socket poll() loop ---------- */

static int open_tcp_listener(const char *host, int port, int *bound_port_out) {
    char port_str[16];
    snprintf(port_str, sizeof port_str, "%d", port);

    struct addrinfo hints = { 0 }, *res = NULL;
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = AI_PASSIVE;

    if (getaddrinfo(host, port_str, &hints, &res) != 0 || !res) {
        fprintf(stderr, "error: could not resolve bind address '%s:%d'\n", host, port);
        return -1;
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
        return -1;
    }
    if (listen(listen_fd, 32) != 0) {
        fprintf(stderr, "error: listen() failed on %s:%d (%s)\n", host, port, strerror(errno));
        close(listen_fd);
        return -1;
    }

    if (bound_port_out) {
        struct sockaddr_storage ss;
        socklen_t slen = sizeof ss;
        if (getsockname(listen_fd, (struct sockaddr *)&ss, &slen) == 0) {
            if (ss.ss_family == AF_INET) {
                *bound_port_out = ntohs(((struct sockaddr_in *)&ss)->sin_port);
            } else if (ss.ss_family == AF_INET6) {
                *bound_port_out = ntohs(((struct sockaddr_in6 *)&ss)->sin6_port);
            }
        }
    }
    return listen_fd;
}

static int open_unix_listener(const char *path) {
    if (!path || !*path) return -1;
    struct sockaddr_un un;
    memset(&un, 0, sizeof un);
    if (strlen(path) >= sizeof(un.sun_path)) {
        fprintf(stderr, "error: unix socket path too long: '%s'\n", path);
        return -1;
    }
    un.sun_family = AF_UNIX;
    snprintf(un.sun_path, sizeof un.sun_path, "%s", path);

    unlink(path);
    int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) {
        fprintf(stderr, "error: socket(AF_UNIX) failed (%s)\n", strerror(errno));
        return -1;
    }
    if (bind(fd, (struct sockaddr *)&un, sizeof un) != 0) {
        fprintf(stderr, "error: failed to bind unix socket '%s' (%s)\n", path, strerror(errno));
        close(fd);
        return -1;
    }
    if (listen(fd, 32) != 0) {
        fprintf(stderr, "error: listen() failed on unix socket '%s' (%s)\n", path, strerror(errno));
        close(fd);
        unlink(path);
        return -1;
    }
    return fd;
}

int xellm_serve_run_server(xellm_server *srv) {
    if (!srv) return 1;

    int tcp_fd = -1;
    int unix_fd = -1;
    int bound_port = 0;

    if (srv->cfg.port >= 0) {
        const char *host = (srv->cfg.host && *srv->cfg.host) ? srv->cfg.host : "127.0.0.1";
        tcp_fd = open_tcp_listener(host, srv->cfg.port, &bound_port);
        if (tcp_fd < 0) return 1;
    }
    if (srv->cfg.unix_socket && *srv->cfg.unix_socket) {
        unix_fd = open_unix_listener(srv->cfg.unix_socket);
        if (unix_fd < 0) {
            if (tcp_fd >= 0) close(tcp_fd);
            return 1;
        }
    }
    if (tcp_fd < 0 && unix_fd < 0) {
        fprintf(stderr, "error: no TCP or Unix socket listener configured\n");
        return 1;
    }

    if (pipe(srv->stop_pipe) == 0) {
        fcntl(srv->stop_pipe[0], F_SETFL, O_NONBLOCK);
        fcntl(srv->stop_pipe[1], F_SETFL, O_NONBLOCK);
    }

    pthread_mutex_lock(&srv->mu);
    srv->worker_stop = 0;
    srv->job_pending = 0;
    srv->busy = 0;
    srv->bound_port = bound_port;
    srv->listening = 1;
    pthread_cond_broadcast(&srv->ready_cv);
    pthread_mutex_unlock(&srv->mu);

    pthread_t worker_tid;
    if (pthread_create(&worker_tid, NULL, serve_worker_main, srv) != 0) {
        fprintf(stderr, "error: failed to start inference worker thread\n");
        if (tcp_fd >= 0) close(tcp_fd);
        if (unix_fd >= 0) {
            close(unix_fd);
            unlink(srv->cfg.unix_socket);
        }
        return 1;
    }
    srv->worker_started = 1;

    xellm_serve_backend_info info;
    memset(&info, 0, sizeof info);
    if (srv->backend && srv->backend->get_info) srv->backend->get_info(srv->backend_ctx, &info);

    if (tcp_fd >= 0) {
        const char *host = (srv->cfg.host && *srv->cfg.host) ? srv->cfg.host : "127.0.0.1";
        fprintf(stderr,
                "xellm serve listening on http://%s:%d/v1%s%s (model: %s, kernel: %s, %d threads, ctx: %d, think: %s%s%s%s%s)\n",
                host, bound_port,
                unix_fd >= 0 ? " + unix://" : "",
                unix_fd >= 0 ? srv->cfg.unix_socket : "",
                srv->model_id, info.kernel ? info.kernel : "unknown", info.threads,
                srv->ctx, srv->cfg.think ? "on" : "off",
                srv->ngram_on ? ", ngram: on" : "",
                srv->mtp_on ? ", mtp: on" : "",
                srv->dspark_on ? ", dspark: on" : "",
                srv->cfg.verbose ? ", verbose: on" : "");
    } else if (unix_fd >= 0) {
        fprintf(stderr,
                "xellm serve listening on unix://%s (model: %s, kernel: %s, %d threads, ctx: %d, think: %s%s%s%s)\n",
                srv->cfg.unix_socket, srv->model_id, info.kernel ? info.kernel : "unknown",
                info.threads, srv->ctx, srv->cfg.think ? "on" : "off",
                srv->ngram_on ? ", ngram: on" : "",
                srv->mtp_on ? ", mtp: on" : "",
                srv->dspark_on ? ", dspark: on" : "");
    }

    while (!g_xellm_serve_stop) {
        pthread_mutex_lock(&srv->mu);
        int stopping = srv->worker_stop;
        pthread_mutex_unlock(&srv->mu);
        if (stopping) break;

        struct pollfd pfds[3];
        int nfds = 0;
        int idx_stop = -1, idx_tcp = -1, idx_unix = -1;
        if (srv->stop_pipe[0] >= 0) {
            idx_stop = nfds;
            pfds[nfds].fd = srv->stop_pipe[0];
            pfds[nfds].events = POLLIN;
            pfds[nfds].revents = 0;
            nfds++;
        }
        if (tcp_fd >= 0) {
            idx_tcp = nfds;
            pfds[nfds].fd = tcp_fd;
            pfds[nfds].events = POLLIN;
            pfds[nfds].revents = 0;
            nfds++;
        }
        if (unix_fd >= 0) {
            idx_unix = nfds;
            pfds[nfds].fd = unix_fd;
            pfds[nfds].events = POLLIN;
            pfds[nfds].revents = 0;
            nfds++;
        }

        int prc = poll(pfds, (nfds_t)nfds, 250);
        if (prc < 0) {
            if (errno == EINTR) continue;
            perror("poll");
            break;
        }
        if (prc == 0) continue;

        if (idx_stop >= 0 && (pfds[idx_stop].revents & POLLIN)) {
            char drain[16];
            while (read(srv->stop_pipe[0], drain, sizeof drain) > 0) {}
            break;
        }

        if (idx_tcp >= 0 && (pfds[idx_tcp].revents & POLLIN)) {
            struct sockaddr_storage ss;
            socklen_t slen = sizeof ss;
            int cfd = accept(tcp_fd, (struct sockaddr *)&ss, &slen);
            if (cfd >= 0) {
                int one = 1;
                setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
                int handed_off = 0;
                serve_handle_fd_ex(srv, cfd, 1, &handed_off);
                if (!handed_off) close(cfd);
            }
        }

        if (idx_unix >= 0 && (pfds[idx_unix].revents & POLLIN)) {
            int cfd = accept(unix_fd, NULL, NULL);
            if (cfd >= 0) {
                int handed_off = 0;
                serve_handle_fd_ex(srv, cfd, 1, &handed_off);
                if (!handed_off) close(cfd);
            }
        }
    }

    atomic_store_explicit(&srv->cancel_req, 1, memory_order_release);
    srv->abort_flag = 1;
    pthread_mutex_lock(&srv->mu);
    srv->worker_stop = 1;
    srv->listening = 0;
    pthread_cond_broadcast(&srv->job_cv);
    pthread_mutex_unlock(&srv->mu);

    pthread_join(worker_tid, NULL);
    srv->worker_started = 0;

    if (tcp_fd >= 0) close(tcp_fd);
    if (unix_fd >= 0) {
        close(unix_fd);
        unlink(srv->cfg.unix_socket);
    }
    return 0;
}

int xellm_serve_run(xellm_engine *e, const xellm_model *m, xellm_tok *tk, int ctx, const xellm_serve_cfg *cfg) {
    xellm_serve_cfg run_cfg = *cfg;
    if (run_cfg.port == 0) run_cfg.port = 8080;
    xellm_server *srv = xellm_server_new(e, m, tk, ctx, &run_cfg);
    if (!srv) {
        fprintf(stderr, "error: out of memory initializing server session\n");
        return 1;
    }

    struct sigaction sa = { 0 };
    sa.sa_handler = on_serve_sig;
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);
    signal(SIGPIPE, SIG_IGN);
    g_xellm_serve_stop = 0;

    int rc = xellm_serve_run_server(srv);
    fprintf(stderr, "\nxellm serve shutting down.\n");
    xellm_server_free(srv);
    return rc;
}
