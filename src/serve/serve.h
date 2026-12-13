/* Minimal OpenAI-compatible HTTP server for lfmolith. */
#ifndef LFMX_SERVE_H
#define LFMX_SERVE_H

#include "engine.h"
#include "tok.h"
#include <stdint.h>

typedef struct {
    const char *host;
    int         port;
    const char *model_name;
    const char *mmproj_path;
    int         image_max_size; /* 0 = default (512), >0 = max NxN, <0 = none */
    const char *system_prompt;
    int         think;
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
} lfm_serve_cfg;

typedef struct lfm_server lfm_server;

lfm_server *lfm_server_new(lfm_engine *e, const lfm_model *m, lfm_tok *tk, int ctx, const lfm_serve_cfg *cfg);
void        lfm_server_free(lfm_server *srv);

/* Handle a single connected HTTP client file descriptor (used by serve loop and unit tests). */
int         lfm_server_handle_fd(lfm_server *srv, int client_fd);

/* Bind, listen, and serve HTTP requests until SIGINT/SIGTERM. */
int         lfm_serve_run(lfm_engine *e, const lfm_model *m, lfm_tok *tk, int ctx, const lfm_serve_cfg *cfg);

#endif
