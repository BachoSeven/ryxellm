#ifndef LFM_CLI_OPTS_H
#define LFM_CLI_OPTS_H

#include "chat_fmt.h"
#include "engine.h"
#include "model.h"
#include <signal.h>
#include <stdint.h>
#include <stdlib.h>

#ifndef LFM_DA_RESERVE
#define LFM_DA_RESERVE(ptr, cap, need) do { \
    if ((need) > (cap)) { \
        int _ncap = (cap) ? (cap) * 2 : 16; \
        while (_ncap < (need)) _ncap *= 2; \
        void *_np = realloc((ptr), sizeof(*(ptr)) * (size_t)_ncap); \
        if (_np) { (ptr) = _np; (cap) = _ncap; } \
    } \
} while (0)
#endif

typedef struct lfm_cli_opts {
    int threads, ctx, n_predict, has_n, max_pos, min_think, header, batch, pp, tg, reps, topk, pin, gpu, think, think_budget, raw, verbose, fp16, act_f16, act_f32, kv_f16, kv_tq4, kv_cache, profile, has_temp, penalty_last_n, n_prompts, port;
    int ngram, ngram_n, ngram_draft, mtp, mtp_explicit, mtp_draft, dspark, dspark_explicit, dspark_draft, display_spec, n_images, image_max_size, has_image_max_size, ocr_dir;
    int ocr_output_md;
    int dump_tokens, all_pos, gen, gpu_min_n, gpu_head, gpu_tg, repack_exps, tools_flags, memtree_mode, memtree_max_ctx;
    float temp, topp, minp, repeat_penalty, mtp_p_min; uint64_t seed;
    const char *ids, *ids_file, *prompt, *prompt_file, *out_path, *prompts[64], *system, *depth, *tools, *model_path, *display, *host, *model_name, *mmproj, *mtp_file, *dspark_file, *think_effort, *moe_trace, *cpu_list, *kv_cache_dir, *kv_cache_max, *images[16];
} lfm_cli_opts;

extern volatile sig_atomic_t g_stop;
extern int g_sig_pipe[2];
extern int g_chat_has_vision;
extern int g_chat_has_mtp;
extern int g_chat_has_dspark;
extern int g_chat_has_effort;

void on_sigint(int s);
int make_nonblock_pipe(int fds[2]);
void drain_pipe_fd(int fd);
int parse_bool(const char *v);
int parse_ids(const char *s, int32_t **out);
double median(double *a, int n);
int model_has_mtp_available(const lfm_model *m, const lfm_cli_opts *o);
int init_mtp_for_session(lfm_model *m, lfm_session *s, const lfm_cli_opts *o, int *mtp_enabled, int warn_if_missing);
int model_has_dspark_available(const lfm_model *m, const lfm_cli_opts *o);
int init_dspark_for_session(lfm_model *m, lfm_session *s, const lfm_cli_opts *o,
                            lfm_dspark_model **dm_out, int *dspark_enabled, int warn_if_missing);
const char *resolve_mmproj(const lfm_cli_opts *o, char *buf, size_t cap);
int ensure_spec_bufs(const lfm_session *s, int V, int need_slots,
                     float **spec_lg, float **conv_snaps, size_t *conv_bytes, int *alloc_slots);
char **chat_completion(const char *text, int start, int end);
lfm_chat_style model_chat_style(const lfm_model *m);
const char *chat_user_open(const lfm_chat_fmt *fmt);
const char *chat_user_to_asst_suffix(const lfm_chat_fmt *fmt, int think);
const char *chat_asst_continue(const lfm_chat_fmt *fmt, int think);
void opts_resolve_sampling(const lfm_model *m, const lfm_cli_opts *o, float fallback_temp,
                           int *ctx_out, float *temp_out, int *topk_out,
                           float *topp_out, float *minp_out,
                           float *repeat_pen_out, int *penalty_last_n_out);
lfm_engine *opts_create_engine(const lfm_model *m, const lfm_cli_opts *o);

void usage_main(FILE *f);
int  is_help(const char *s);
int  usage_cmd(const char *cmd, FILE *f);
int  parse_opts_from(int start_idx, int argc, char **argv, lfm_cli_opts *o);
int  parse_opts(int argc, char **argv, lfm_cli_opts *o);

#endif
