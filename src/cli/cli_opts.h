#ifndef XELLM_CLI_OPTS_H
#define XELLM_CLI_OPTS_H

#include "chat_fmt.h"
#include "engine.h"
#include "model.h"
#include <signal.h>
#include <stdint.h>
#include <stdlib.h>

typedef struct xellm_cli_opts {
    int threads, ctx, n_predict, has_n, max_pos, min_think, header, batch, pp, tg, reps, topk, pin, gpu, think, think_budget, raw, verbose, fp16, act_f16, act_f32, kv_f16, kv_tq4, kv_cache, profile, has_temp, penalty_last_n, n_prompts, port;
    int ngram, ngram_n, ngram_draft, mtp, mtp_explicit, mtp_draft, dspark, dspark_explicit, dspark_draft, display_spec, n_images, image_max_size, has_image_max_size, ocr_dir;
    int ocr_output_md;
    int dump_tokens, all_pos, gen, gpu_min_n, gpu_head, gpu_tg, repack_exps, tools_flags, memtree_mode, memtree_max_ctx;
    float temp, topp, minp, repeat_penalty, mtp_p_min; uint64_t seed;
    const char *ids, *ids_file, *prompt, *prompt_file, *out_path, *prompts[64], *system, *depth, *tools, *model_path, *display, *host, *model_name, *mmproj, *mtp_file, *dspark_file, *think_effort, *moe_trace, *cpu_list, *kv_cache_dir, *kv_cache_max, *images[16];
} xellm_cli_opts;

extern volatile sig_atomic_t g_stop;
extern int g_sig_pipe[2];

struct xellm_chat_cfg;

void on_sigint(int s);
int make_nonblock_pipe(int fds[2]);
void drain_pipe_fd(int fd);
int parse_bool(const char *v);
int parse_ids(const char *s, int32_t **out);
double median(double *a, int n);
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

void usage_main(FILE *f);
int  is_help(const char *s);
int  usage_cmd(const char *cmd, FILE *f);
int  parse_opts_from(int start_idx, int argc, char **argv, xellm_cli_opts *o);
int  parse_opts(int argc, char **argv, xellm_cli_opts *o);

#endif
