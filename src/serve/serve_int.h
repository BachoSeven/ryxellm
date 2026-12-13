#ifndef LFM_SERVE_INT_H
#define LFM_SERVE_INT_H

#define _GNU_SOURCE
#include "serve.h"
#include "kv_cache.h"
#include "arch_profile.h"
#include "chat_fmt.h"
#include "gen_stream.h"
#include "sbuf.h"
#include "vendor/json.h"
#define STB_DS_IMPLEMENTATION
#include "vision.h"
#include <arpa/inet.h>
#include <ctype.h>
#include <errno.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <signal.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>


/* ---------- growable byte buffer (from sbuf.h) ---------- */

typedef lfm_sbuf sbuf;
#define sbuf_init            lfm_sbuf_init
#define sbuf_free            lfm_sbuf_free
#define sbuf_reserve         lfm_sbuf_reserve
#define sbuf_append          lfm_sbuf_append
#define sbuf_puts            lfm_sbuf_puts
#define sbuf_printf          lfm_sbuf_printf
#define sbuf_append_json_str lfm_sbuf_append_json_str
#define sbuf_puts_json_str   lfm_sbuf_puts_json_str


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
#define MAX_STOP_SEQS    8

typedef struct {
    lfm_ckpt   *ckpt;
    int32_t    *ids;
    int         n_ids;
    lfm_sampler sp;
} cached_prefix;

struct lfm_server {
    lfm_engine      *engine;
    const lfm_model *model;
    lfm_tok         *tok;
    lfm_vision      *vision;
    lfm_session     *session;
    float           *logits;
    int              ctx;
    lfm_serve_cfg    cfg;
    char             model_id[256];
    uint64_t         req_seq;
    int32_t          think_end_ids[8];
    int              n_think_end;
    cached_prefix    cache[MAX_CACHED_CKPTS];
    lfm_kv_cache    *disk_cache;
    int              mtp_on;
    int              dspark_on;
    lfm_dspark_model *dspark_model;
    int              max_mtp;
    float           *spec_logits;
    float           *conv_snaps;
    size_t           conv_bytes;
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
    int param_is_str;
    int param_type_decided;
    int param_count;
    size_t param_val_sent;
    size_t scan_off;
    char id[64];
    char name[128];
} tool_stream_state;

extern volatile sig_atomic_t g_lfm_serve_stop;

double lfm_serve_now(void);
lfm_chat_style lfm_serve_chat_style(const lfm_server *srv);
void lfm_serve_cache_slot_clear(cached_prefix *cp);
void lfm_serve_cache_slot_save(cached_prefix *cp, const lfm_session *s, const int32_t *ids, int n_ids, const lfm_sampler *sp);
int  lfm_serve_send_all(int fd, const void *buf, size_t len);
int  lfm_serve_send_http_json(int fd, int status, const char *status_text, const char *body, size_t body_len);
int  lfm_serve_send_http_error(int fd, int status, const char *status_text, const char *err_type, const char *msg);
int  lfm_serve_send_sse_headers(int fd);
size_t lfm_serve_utf8_incomplete_tail(const char *buf, size_t len);
void lfm_serve_parse_stop_list(const json_val *root, stop_list *sl);
int  lfm_serve_send_chat_sse_chunk(int fd, const char *req_id, long created, const char *model_id,
                                   const char *role, const char *reasoning, size_t reasoning_len,
                                   const char *content, size_t content_len, const char *finish_reason);
int  lfm_serve_send_chat_tool_call_start_sse_chunk(int fd, const char *req_id, long created, const char *model_id,
                                                   int tc_index, const char *id, const char *name, size_t name_len);
int  lfm_serve_send_chat_tool_call_arg_delta_sse_chunk(int fd, const char *req_id, long created, const char *model_id,
                                                       int tc_index, const char *arg_delta, size_t delta_len);
void lfm_serve_stream_tool_call_progress(lfm_server *srv, int fd, const char *req_id, long created,
                                         const json_val *root, uint64_t cur_seq, int n_tool_calls,
                                         const char *body, size_t body_len,
                                         tool_stream_state *st, int *client_closed);
int  lfm_serve_send_text_sse_chunk(int fd, const char *req_id, long created, const char *model_id,
                                   const char *text, size_t text_len, const char *finish_reason);
int  lfm_serve_send_usage_sse_chunk(int fd, const char *req_id, long created, const char *model_id,
                                    int is_chat, int prompt_tokens, int completion_tokens,
                                    int cached_tokens, int reasoning_tokens,
                                    double pp_tps, double tg_tps, double pp_dt, double tg_dt);
int  lfm_serve_tokenize_prompt(const lfm_tok *tk, const char *text, size_t text_len, int add_bos, int32_t **out_ids);
int  lfm_serve_handle_completions_common(lfm_server *srv, int fd, const json_val *root, int is_chat);

#endif /* LFM_SERVE_INT_H */
