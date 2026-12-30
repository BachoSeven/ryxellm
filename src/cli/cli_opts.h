#ifndef XELLM_CLI_OPTS_H
#define XELLM_CLI_OPTS_H

#include "chat_fmt.h"
#include "engine.h"
#include "model.h"
#include <signal.h>
#include <stdint.h>
#include <stdlib.h>

typedef struct xellm_cli_opts {
    const char *model_path, *mmproj, *cpu_list, *moe_trace;
    const char *hf_repo, *hf_mmproj, *hf_draft, *hf_file, *hf_revision;
    const char *resume_model;
    int resume_argc;
    const char *const *resume_argv;
    int hf_offline, hf_vision, hf_dry_run, resume_vision;
    int threads, ctx, batch, pin, profile, repack_exps;
    int gpu, gpu_min_n, gpu_head, gpu_tg, fp16, act_f16, act_f32;
    int kv_f16, kv_tq4, kv_cache, mem_watch;
    const char *kv_cache_dir, *kv_cache_max;

    const char *prompt, *prompt_file, *prompts[64], *ids, *ids_file, *out_path;
    int n_prompts, n_predict, has_n, dump_tokens, all_pos, gen;
    int topk, has_temp, penalty_last_n;
    float temp, topp, minp, repeat_penalty;
    uint64_t seed;

    int ngram, ngram_n, ngram_draft, display_spec;
    int spec_chosen;                /* --spec, --mtp or their --no- forms were given */
    int mtp, mtp_explicit, mtp_draft, dspark, dspark_explicit, dspark_draft;
    float mtp_p_min;
    const char *mtp_file, *dspark_file;

    const char *system, *tools, *display, *think_effort, *images[16];
    int think, think_budget, raw, tools_flags, memtree_mode, memtree_max_ctx;
    int n_images, image_max_size, has_image_max_size, ocr_dir, ocr_output_md;
    const char *host, *unix_socket, *model_name;
    int port, verbose;

    const char *depth;
    int pp, tg, reps, max_pos, min_think, header;
} xellm_cli_opts;

extern volatile sig_atomic_t g_stop;
extern int g_sig_pipe[2];

struct xellm_chat_cfg;

void on_sigint(int s);
int make_nonblock_pipe(int fds[2]);
void drain_pipe_fd(int fd);
int cli_parse_ids(const char *s, int flexible, int32_t **out);
int parse_ids(const char *s, int32_t **out);
const char *resolve_dspark_file(const xellm_cli_opts *o, char *buf, size_t cap);
int model_has_embedded_nextn(const xellm_model *m);
const char *resolve_mtp_file(const xellm_model *m, const xellm_cli_opts *o, char *buf, size_t cap);
int model_has_mtp_available(const xellm_model *m, const xellm_cli_opts *o);
int init_mtp_for_session(xellm_model *m, xellm_session *s, const xellm_cli_opts *o, int *mtp_enabled, int warn_if_missing);
int model_has_dspark_available(const xellm_model *m, const xellm_cli_opts *o);
int init_dspark_for_session(xellm_model *m, xellm_session *s, const xellm_cli_opts *o,
                            xellm_dspark_model **dm_out, int *dspark_enabled, int warn_if_missing);
const char *resolve_mmproj(const xellm_cli_opts *o, char *buf, size_t cap);
int ensure_spec_bufs(const xellm_session *s, int V, int need_slots,
                     float **spec_lg, float **conv_snaps, size_t *conv_bytes, int *alloc_slots);
void opts_resolve_sampling(const xellm_model *m, const xellm_cli_opts *o, float fallback_temp,
                           int *ctx_out, float *temp_out, int *topk_out,
                           float *topp_out, float *minp_out,
                           float *repeat_pen_out, int *penalty_last_n_out);
xellm_engine *opts_create_engine(const xellm_model *m, const xellm_cli_opts *o);
void cli_build_chat_cfg(const xellm_cli_opts *o, struct xellm_chat_cfg *cfg);

enum {
    CMD_OCR       = 1u << 0,
    CMD_RUN       = 1u << 1,
    CMD_CHAT      = 1u << 2,
    CMD_SERVE     = 1u << 3,
    CMD_BENCH     = 1u << 4,
    CMD_LOGITS    = 1u << 5,
    CMD_DEBUG_TPS = 1u << 6,
    CMD_INFO      = 1u << 7,
    CMD_DOWNLOAD  = 1u << 8,
};

int is_help(const char *s);
void cli_print_help_options(FILE *f, unsigned cmd_mask);
/* Returns 1 for help, 0 for parsed options, and -1 on invalid arguments. */
int cli_parse_model_opts(unsigned cmd_mask, int argc, char **argv, xellm_cli_opts *o);
int cli_parse_double(const char *v, double *out);

#endif
