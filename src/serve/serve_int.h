#ifndef XELLM_SERVE_INT_H
#define XELLM_SERVE_INT_H

#define _GNU_SOURCE
#include "serve.h"
#include "kv_cache.h"
#include "mem_watch.h"
#include "model_spec.h"
#include "chat_fmt.h"
#include "gen_stream.h"
#include "sbuf.h"
#include "vendor/json.h"
#include "vision.h"
#include <arpa/inet.h>
#include <ctype.h>
#include <errno.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>


/* ---------- growable byte buffer (from sbuf.h) ---------- */

typedef xellm_sbuf sbuf;
#define sbuf_init            xellm_sbuf_init
#define sbuf_free            xellm_sbuf_free
#define sbuf_reserve         xellm_sbuf_reserve
#define sbuf_append          xellm_sbuf_append
#define sbuf_puts            xellm_sbuf_puts
#define sbuf_printf          xellm_sbuf_printf
#define sbuf_append_json_str xellm_sbuf_append_json_str
#define sbuf_puts_json_str   xellm_sbuf_puts_json_str


typedef struct json_value_s json_val;

static inline void jval_free(json_val *v) {
    free(v);
}

static inline json_val *j_parse(const char *src) {
    if (!src) return NULL;
    return json_parse(src, strlen(src));
}

static inline const json_val *j_get(const json_val *obj, const char *key) {
    if (!obj || obj->type != json_type_object || !key) return NULL;
    const struct json_object_s *o = (const struct json_object_s *)obj->payload;
    for (const struct json_object_element_s *e = o->start; e; e = e->next) {
        if (strcmp(e->name->string, key) == 0) return e->value;
    }
    return NULL;
}

static inline const char *j_str(const json_val *v, const char *def) {
    if (!v || v->type != json_type_string) return def;
    const struct json_string_s *s = (const struct json_string_s *)v->payload;
    return s && s->string ? s->string : def;
}

static inline size_t j_slen(const json_val *v) {
    if (!v || v->type != json_type_string) return 0;
    const struct json_string_s *s = (const struct json_string_s *)v->payload;
    return s ? s->string_size : 0;
}

static inline double j_num(const json_val *v, double def) {
    if (!v || v->type != json_type_number) return def;
    const struct json_number_s *n = (const struct json_number_s *)v->payload;
    return n && n->number ? strtod(n->number, NULL) : def;
}

static inline int j_int(const json_val *v, int def) {
    return (int)j_num(v, (double)def);
}

static inline int j_bool(const json_val *v, int def) {
    if (!v) return def;
    if (v->type == json_type_true) return 1;
    if (v->type == json_type_false) return 0;
    if (v->type == json_type_number) return j_num(v, 0.0) != 0.0;
    return def;
}

static inline int j_arr_len(const json_val *arr) {
    if (!arr || arr->type != json_type_array) return 0;
    return (int)((const struct json_array_s *)arr->payload)->length;
}

static inline const json_val *j_arr_get(const json_val *arr, int idx) {
    if (!arr || arr->type != json_type_array || idx < 0) return NULL;
    const struct json_array_s *a = (const struct json_array_s *)arr->payload;
    int i = 0;
    for (const struct json_array_element_s *e = a->start; e; e = e->next, i++) {
        if (i == idx) return e->value;
    }
    return NULL;
}


/* ---------- server state & prefix checkpoints ---------- */

#define MAX_CACHED_CKPTS 3
#define MAX_UNDO_CKPTS   16
#define MAX_STOP_SEQS    8

typedef struct {
    xellm_ckpt   *ckpt;
    int32_t    *ids;
    int         n_ids;
    xellm_sampler sp;
} cached_prefix;

typedef struct serve_steer_node {
    char *text;
    struct serve_steer_node *next;
} serve_steer_node;

struct xellm_server {
    /* Pluggable backend vtable */
    const xellm_serve_backend *backend;
    void                      *backend_ctx;

    /* Real engine state (NULL when running with a custom mock backend) */
    xellm_engine      *engine;
    const xellm_model *model;
    xellm_tok         *tok;
    xellm_vision      *vision;
    xellm_session     *session;
    float           *logits;
    int              ctx;
    xellm_serve_cfg    cfg;
    char             model_id[256];
    uint64_t         req_seq;
    int32_t          think_end_ids[8];
    int              n_think_end;
    cached_prefix    cache[MAX_CACHED_CKPTS];
    xellm_ckpt      *undo_ckpts[MAX_UNDO_CKPTS];
    int              n_undo_ckpts;
    xellm_kv_cache    *disk_cache;
    memw_state       mem_watch;
    int              mem_watch_on;
    int              mtp_on;
    int              dspark_on;
    xellm_dspark_model *dspark_model;
    int              max_mtp;
    int              spec_alloc_slots;
    float           *spec_logits;
    float           *conv_snaps;
    size_t           conv_bytes;

    /* Session & live control state (guarded by mu) */
    char             session_id[64];
    uint64_t         session_seq;
    int              spec_on;
    int              ngram_on;
    int              display_spec;
    int              reasoning_budget;

    /* Two-thread concurrency & steering queue */
    pthread_mutex_t      mu;
    pthread_cond_t       job_cv;
    pthread_cond_t       ready_cv;
    int                  worker_started;
    int                  worker_stop;
    int                  busy;
    int                  job_pending;
    int                  job_fd;
    json_val            *job_root;
    xellm_serve_req_meta job_meta;
    int                  job_is_chat;
    _Atomic int          cancel_req;
    volatile sig_atomic_t abort_flag;
    serve_steer_node    *steer_head;
    serve_steer_node    *steer_tail;
    int                  steer_count;
    int                  stop_pipe[2];
    int                  bound_port;
    int                  listening;
};


typedef struct {
    const char *seqs[MAX_STOP_SEQS];
    size_t      lens[MAX_STOP_SEQS];
    int         n;
} stop_list;


typedef struct {
    int announced;
    int format;
    int args_opened;
    int args_closed;
    int in_param;
    int param_lead_done;
    int param_is_str;
    int param_type_decided;
    int param_count;
    size_t param_val_sent;
    size_t scan_off;
    char id[64];
    char name[128];
} tool_stream_state;

extern volatile sig_atomic_t g_xellm_serve_stop;

double xellm_serve_now(void);
int  xellm_server_ensure_spec_bufs(xellm_server *srv, int need_slots);
void xellm_serve_cache_slot_clear(cached_prefix *cp);
void xellm_serve_cache_slot_save(cached_prefix *cp, const xellm_session *s, const int32_t *ids, int n_ids, const xellm_sampler *sp);
int  xellm_serve_send_all(int fd, const void *buf, size_t len);
int  xellm_serve_send_http_json(int fd, int status, const char *status_text, const char *body, size_t body_len);
int  xellm_serve_send_http_error(int fd, int status, const char *status_text, const char *err_type, const char *msg);
int  xellm_serve_send_sse_headers(int fd);
void xellm_serve_parse_stop_list(const json_val *root, stop_list *sl);
int  xellm_serve_send_chat_sse_chunk(int fd, const char *req_id, long created, const char *model_id,
                                   const char *role, const char *reasoning, size_t reasoning_len,
                                   const char *content, size_t content_len, const char *finish_reason);
int  xellm_serve_send_chat_sse_chunk_ex(int fd, const char *req_id, long created, const char *model_id,
                                      const char *role, const char *reasoning, size_t reasoning_len,
                                      const char *content, size_t content_len, const char *finish_reason,
                                      const char *xellm_spec);
int  xellm_serve_send_chat_tool_call_start_sse_chunk(int fd, const char *req_id, long created, const char *model_id,
                                                   int tc_index, const char *id, const char *name, size_t name_len);
int  xellm_serve_send_chat_tool_call_arg_delta_sse_chunk(int fd, const char *req_id, long created, const char *model_id,
                                                       int tc_index, const char *arg_delta, size_t delta_len);
void xellm_serve_stream_tool_call_progress(xellm_server *srv, int fd, const char *req_id, long created,
                                         const json_val *root, uint64_t cur_seq, int n_tool_calls,
                                         const char *body, size_t body_len,
                                         tool_stream_state *st, int *client_closed);
int  xellm_serve_send_text_sse_chunk(int fd, const char *req_id, long created, const char *model_id,
                                   const char *text, size_t text_len, const char *finish_reason);
int  xellm_serve_send_text_sse_chunk_ex(int fd, const char *req_id, long created, const char *model_id,
                                      const char *text, size_t text_len, const char *finish_reason,
                                      const char *xellm_spec);
int  xellm_serve_send_usage_sse_chunk(int fd, const char *req_id, long created, const char *model_id,
                                    int is_chat, int prompt_tokens, int completion_tokens,
                                    int cached_tokens, int reasoning_tokens,
                                    double pp_tps, double tg_tps, double pp_dt, double tg_dt);
int  xellm_serve_tokenize_prompt(const xellm_tok *tk, const char *text, size_t text_len, int add_bos, int32_t **out_ids);
int  xellm_serve_handle_completions_common(xellm_server *srv, int fd, const json_val *root,
                                           const xellm_serve_req_meta *meta, int is_chat);

#endif /* XELLM_SERVE_INT_H */
