/* Minimal OpenAI-compatible HTTP server for xellm. */
#ifndef XELLM_SERVE_H
#define XELLM_SERVE_H

#include "engine.h"
#include "tok.h"
#include <stddef.h>
#include <stdint.h>

typedef struct {
    const char *host;
    int         port;           /* 0 = ephemeral TCP port; <0 = disable TCP (unix_socket only) */
    const char *unix_socket;    /* optional Unix domain socket path */
    const char *model_name;
    const char *mmproj_path;
    int         image_max_size; /* 0 = default (512), >0 = max NxN, <0 = none */
    const char *system_prompt;
    int         think;
    int         reasoning_budget; /* -1 = unlimited, 0 = default/off, >0 = token budget */
    int         raw;
    int         verbose;        /* 1 = verbose conversation sizes, speeds & progress */
    int         max_tokens;     /* 0 = up to remaining context */
    float       temp;
    int         top_k;
    float       top_p;
    float       min_p;
    float       repeat_penalty;
    int         penalty_last_n;
    uint64_t    seed;
    int         ngram;
    int         ngram_n;
    int         ngram_draft;
    int         display_spec;
    int         mtp;
    int         mtp_explicit;
    int         mtp_draft;
    float       mtp_p_min;
    int         dspark;
    int         dspark_explicit;
    int         dspark_draft;
    int         profile;
    const char *mtp_file;
    const char *dspark_file;
    int         kv_cache;       /* -1/1 = enabled (default), 0 = disabled */
    const char *kv_cache_dir;
    const char *kv_cache_max;
    int         mem_watch;      /* 1 = monitor residency & auto-warm, 0 = disabled */
} xellm_serve_cfg;

typedef struct xellm_server xellm_server;

/* Parsed per-request headers passed from picohttpparser to endpoint handlers. */
typedef struct xellm_serve_req_meta {
    int  xellm_events;          /* 1 if X-Xellm-Events: 1/true header was present */
    char session_id[64];        /* X-Xellm-Session header value, or "" */
    char authorization[256];    /* Authorization header value, or "" */
} xellm_serve_req_meta;

/* Snapshot of backend metadata returned by GET /v1/xellm/session. */
typedef struct xellm_serve_backend_info {
    const char           *kernel;
    int                   threads;
    int                   gpu_active;
    int                   ctx_max;
    int                   kv_pos;
    int                   n_vocab;
    int                   has_vision;
    int                   has_mtp;
    int                   has_dspark;
    int                   undo_depth;
    int                   chat_style;
    size_t                kv_state_bytes;
    xellm_model_mem_stats mem;
} xellm_serve_backend_info;

/* Pluggable backend vtable so HTTP/session/concurrency/SSE can run against
 * either the real xellm_engine or a lightweight mock backend in tests. */
typedef struct xellm_serve_backend {
    void (*get_info)(void *ctx, xellm_serve_backend_info *out);
    int  (*reset)(void *ctx);
    int  (*undo)(void *ctx, int *new_pos_out);
    int  (*tokenize)(void *ctx, const char *text, size_t len, int add_bos, int32_t **out_ids);
    int  (*detokenize)(void *ctx, int32_t id, char *buf, size_t cap);
    int  (*complete)(void *ctx, xellm_server *srv, int fd, const void *json_root,
                     const xellm_serve_req_meta *meta, int is_chat);
    void (*destroy)(void *ctx);
} xellm_serve_backend;

xellm_server *xellm_server_new(xellm_engine *e, const xellm_model *m, xellm_tok *tk, int ctx, const xellm_serve_cfg *cfg);
xellm_server *xellm_server_new_with_backend(const xellm_serve_backend *backend, void *backend_ctx, int ctx, const xellm_serve_cfg *cfg);
void          xellm_server_free(xellm_server *srv);

/* Handle a single connected HTTP client file descriptor synchronously (used by unit tests). */
int           xellm_server_handle_fd(xellm_server *srv, int client_fd);

/* Run the 2-thread HTTP + inference server loop on an existing server instance. */
int           xellm_serve_run_server(xellm_server *srv);
/* Request graceful shutdown of a running xellm_serve_run_server() (thread-safe). */
void          xellm_server_request_stop(xellm_server *srv);
/* Wait until listeners are bound and return bound TCP port (or 0 if unix-only / not listening). */
int           xellm_server_wait_ready(xellm_server *srv, int timeout_ms);
int           xellm_server_bound_port(const xellm_server *srv);

/* Bind, listen, and serve HTTP requests until SIGINT/SIGTERM. */
int           xellm_serve_run(xellm_engine *e, const xellm_model *m, xellm_tok *tk, int ctx, const xellm_serve_cfg *cfg);

/* Thread-safe helpers for inference backends, serve-stream, and mock tests. */
int           xellm_server_is_cancelled(const xellm_server *srv);
int           xellm_server_steer_pending(xellm_server *srv);
char         *xellm_server_pop_steer(xellm_server *srv); /* caller frees */
void          xellm_server_snapshot_cfg(xellm_server *srv, xellm_serve_cfg *out_cfg);

/* Opt-in SSE telemetry helpers (emitted only when X-Xellm-Events: 1 / "xellm_events": true). */
typedef struct xellm_serve_pp_img_info {
    int index;
    int grid_w;
    int grid_h;
    int tiles_done;
    int tiles_total;
} xellm_serve_pp_img_info;

typedef struct xellm_serve_turn_stats {
    int    pp_tok;
    double pp_tps;
    int    tg_tok;
    double tg_tps;
    int    ngram_acc;
    int    ngram_att;
    int    mtp_acc;
    int    mtp_att;
    int    dspark_acc;
    int    dspark_att;
    int    ctx_used;
    int    ctx_max;
} xellm_serve_turn_stats;

int xellm_serve_send_progress_warmup(int fd, size_t done_mb, size_t total_mb);
int xellm_serve_send_progress_vis(int fd, int img_idx, int orig_w, int orig_h,
                                  int scaled_w, int scaled_h, int grid_w, int grid_h,
                                  int tokens, int layer, int layers, int elapsed_ms);
int xellm_serve_send_progress_pp(int fd, const char *reason, int done, int total,
                                 double tok_s, const xellm_serve_pp_img_info *img_info);
int xellm_serve_send_steered(int fd, const char *text, int tokens);
int xellm_serve_send_stats(int fd, const xellm_serve_turn_stats *stats);

#endif
