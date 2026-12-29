#ifndef XELLM_CHAT_UI_H
#define XELLM_CHAT_UI_H

#include "dspark.h"
#include "engine.h"
#include "model.h"
#include "streamer.h"
#include <signal.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

typedef struct {
    int enabled;
    FILE *out;
    const char *title;
    double t0;
    double t_last;
    int last_pct;
    double last_frac;
    char model_name[128];
    char last_label[64];
} chat_load_bar;

typedef struct xellm_chat_cfg {
    int threads, think, think_budget, raw, display_spec;
    int ngram, ngram_n, ngram_draft;
    int mtp, mtp_explicit, mtp_draft;
    int dspark, dspark_explicit, dspark_draft;
    int tools_flags, memtree_mode, memtree_max_ctx;
    int kv_cache, mem_watch, image_max_size, n_images;
    uint64_t seed;
    float mtp_p_min;
    const char *model_path, *resume_model, *system, *display, *mmproj;
    const char *think_effort, *kv_cache_dir, *kv_cache_max;
    const char *images[16];
    int resume_vision, resume_argc;
    const char *const *resume_argv;

    void *host_ctx;
    volatile sig_atomic_t *stop_flag;
    int *sig_pipe;
    void (*on_sigint)(int);
    int (*make_nonblock_pipe)(int fds[2]);
    void (*drain_pipe_fd)(int fd);
    xellm_engine *(*create_engine)(const xellm_model *m, const void *host_ctx);
    void (*resolve_sampling)(const xellm_model *m, const void *host_ctx, float fallback_temp,
                             int *ctx_out, float *temp_out, int *topk_out,
                             float *topp_out, float *minp_out,
                             float *repeat_pen_out, int *penalty_last_n_out);
    const char *(*resolve_mmproj)(const void *host_ctx, char *buf, size_t cap);
    int (*has_mtp)(const xellm_model *m, const void *host_ctx);
    int (*init_mtp)(xellm_model *m, xellm_session *s, const void *host_ctx,
                    int *mtp_enabled, int warn_if_missing);
    int (*has_dspark)(const xellm_model *m, const void *host_ctx);
    int (*init_dspark)(xellm_model *m, xellm_session *s, const void *host_ctx,
                       xellm_dspark_model **dm_out, int *dspark_enabled, int warn_if_missing);
    int (*ensure_spec_bufs)(const xellm_session *s, int V, int need_slots,
                            float **spec_lg, float **conv_snaps,
                            size_t *conv_bytes, int *alloc_slots);
} xellm_chat_cfg;

void chat_load_bar_init(chat_load_bar *lb, const char *model_path, FILE *out, const char *title, int enabled);
void chat_load_bar_update_ex(chat_load_bar *lb, double base_pct, double span_pct,
                             int cur_step, int total_steps, const char *label);
void chat_load_bar_update(chat_load_bar *lb, int pct, const char *label);
void chat_load_bar_clear(chat_load_bar *lb);
void chat_load_model_cb(void *user, const char *stage, size_t cur, size_t total);

int cmd_chat(xellm_model *m, const xellm_chat_cfg *cfg, chat_load_bar *lb);
int cmd_debug_markdown_renderer(double tps, int theme_override);
int cmd_debug_tool_renderer(display_mode mode, double tps, int theme_override);
int cmd_debug_edits(display_mode mode, double tps, int theme_override);

#endif
