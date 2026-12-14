/* Public engine API: CPU inference for the LFM3 text model. */
#ifndef LFMX_ENGINE_H
#define LFMX_ENGINE_H
#include "model.h"
#include "kv_tq4.h"
#include <signal.h>
#include <stdint.h>

typedef struct lfm_engine lfm_engine;
typedef struct lfm_session lfm_session;
typedef struct lfm_ckpt lfm_ckpt;

typedef struct lfm_engine_cfg {
    int nthreads;
    int max_batch;
    int pin;
    int fp16;
    int act_f16;
    int act_f32;
    int kv_f16;
    int kv_tq4;
    int gpu_mode;
    int gpu_min_n;
    int gpu_head;
    int gpu_tg;
    int profile;
    const char *cpu_list;
} lfm_engine_cfg;

/* max_batch: tokens per prefill chunk (<= 0 = dynamic power of 2 up to available memory). nthreads <= 0 -> online CPUs. */
lfm_engine_cfg lfm_engine_cfg_default(void);
lfm_engine    *lfm_engine_create(const lfm_model *m, const lfm_engine_cfg *cfg);
lfm_engine    *lfm_engine_new(const lfm_model *m, int nthreads, int max_batch, int pin);
lfm_engine    *lfm_engine_new_ex(const lfm_model *m, int nthreads, int max_batch, int pin, const char *cpu_list);
void        lfm_engine_free(lfm_engine *e);
const char *lfm_engine_kernel(const lfm_engine *e);
int         lfm_engine_threads(const lfm_engine *e);
int         lfm_engine_batch(const lfm_engine *e);
int         lfm_engine_max_batch(const lfm_engine *e);
void        lfm_engine_set_fp16(lfm_engine *e, int fp16);
void        lfm_engine_set_act_f16(lfm_engine *e, int act_f16);
void        lfm_engine_set_act_f32(lfm_engine *e, int act_f32);
uint32_t    lfm_engine_kv_cache_flags(const lfm_engine *e);
void        lfm_engine_set_kv_f16(lfm_engine *e, int kv_f16);
void        lfm_engine_set_kv_tq4(lfm_engine *e, int kv_tq4);
void        lfm_engine_set_gpu(lfm_engine *e, int mode);        /* -1=env/auto, 0=off, 1=auto, 2=force */
void        lfm_engine_set_gpu_min_n(lfm_engine *e, int n);     /* n<=0: env/default, otherwise minimum auto GPU batch */
void        lfm_engine_set_gpu_head(lfm_engine *e, int enable); /* opt-in GPU output head; default off */
void        lfm_engine_set_gpu_tg(lfm_engine *e, int enable);   /* opt-in GPU n=1 MoE GEMV; -1=env, 0=off, 1=on */
int         lfm_engine_gpu_active(const lfm_engine *e);
void        lfm_engine_set_profile(lfm_engine *e, int enable);
void        lfm_engine_reset_profile(lfm_engine *e);
void        lfm_engine_print_profile(const lfm_engine *e, FILE *out);

lfm_session *lfm_session_new(lfm_engine *e, int ctx);
void         lfm_session_free(lfm_session *s);
void         lfm_session_reset(lfm_session *s);
int          lfm_session_pos(const lfm_session *s);
int          lfm_session_ctx(const lfm_session *s);
int          lfm_session_batch(const lfm_session *s);
lfm_kv_fmt   lfm_session_kv_fmt(const lfm_session *s);
size_t       lfm_session_state_bytes(const lfm_session *s);   /* allocated KV + conv state */

/* Feeds n >= 1 tokens at the current position. If logits != NULL it receives n_vocab floats for the
 * last token. Returns 0, or negative: -1 bad argument/token id, -2 context overflow, -3 aborted.
 * On error the session is unchanged. */
void lfm_session_set_abort(lfm_session *s, const volatile sig_atomic_t *abort_flag);
void lfm_session_set_layer_cb(lfm_session *s, void (*cb)(void *user, int cur_layer, int n_layers), void *user);
void lfm_session_set_trace(lfm_session *s, int trace_pos,
                           void (*cb)(void *user, int layer, const char *tag, const float *vec, int len),
                           void *user);
typedef void (*lfm_moe_trace_fn)(void *user, int pos, int n_tok, int phys_layer, int eff_step,
                                 int n_expert, int k_used, const int32_t *ids, const float *weights);
void lfm_session_set_moe_trace(lfm_session *s, lfm_moe_trace_fn cb, void *user);
int  lfm_session_completed_layers(const lfm_session *s, int *n_layers_out);
double lfm_estimate_pp_tps(const lfm_model *m, const lfm_engine *e, int pp_toks, int depth);
int lfm_forward(lfm_session *s, const int32_t *tokens, int n, float *logits);

/* Feeds n >= 1 pre-computed embeddings [n x n_embd] at the current position. */
/* Prefill one image embedding grid in row-major order with Qwen3.5 rotary positions. */
int lfm_forward_qwen_image(lfm_session *s, const float *embd, int width, int height);
int lfm_forward_embd(lfm_session *s, const float *embd, int n, float *logits);

/* Speculative decoding support: computes logits for all n tokens if logits != NULL, and optionally
 * captures exact per-token conv state snapshots into conv_snaps [n * conv_bytes]. */
int    lfm_forward_spec(lfm_session *s, const int32_t *tokens, int n, float *logits, float *conv_snaps);
void   lfm_session_rollback(lfm_session *s, int target_pos, const float *saved_conv);
size_t lfm_session_conv_bytes(const lfm_session *s);
int    lfm_prompt_lookup_draft(const int32_t *tokens, int n, int ngram, int max_draft, int32_t *draft_out);

/* Multi-Token Prediction (MTP) speculative decoding: uses model->mtp (Qwen3.5 NextN or Gemma-4 Assistant). */
void   lfm_session_set_mtp(lfm_session *s, int enable);
int    lfm_session_has_mtp(const lfm_session *s);
int    lfm_mtp_default_draft(const lfm_model *m);
float  lfm_mtp_auto_p_min(int max_mtp);
int    lfm_mtp_draft(lfm_session *s, int32_t last_tok, int max_draft, float p_min, int32_t *draft_out);
void   lfm_mtp_on_accept(lfm_session *s, const int32_t *tokens, int n_accept);

/* DSpark (DFlash + Markov context head) speculative decoding. */
typedef struct lfm_dspark_model lfm_dspark_model;
lfm_dspark_model *lfm_dspark_load(const char *path, char *err, size_t errcap);
void              lfm_dspark_free(lfm_dspark_model *dm);
int               lfm_session_attach_dspark(lfm_session *s, const lfm_dspark_model *dm);
int               lfm_session_has_dspark(const lfm_session *s);
int               lfm_dspark_default_draft(const lfm_session *s);
int               lfm_dspark_draft(lfm_session *s, int32_t last_tok, int max_draft, int32_t *draft_out);
void              lfm_dspark_on_accept(lfm_session *s, int n_accept);

/* Speculative drafter auto-discovery and n-gram window resolution. */
int  lfm_find_spec_gguf(const char *model_path, const char *prefix, char *out, size_t cap);
void lfm_resolve_spec_windows(int spec_k, int opt_ngram_n, int opt_ngram_draft,
                              int *ngram_n_out, int *ngram_draft_out);

/* Exact rewind support. Conv layers are recurrent, so truncating KV alone is not enough: a
 * checkpoint holds their state (13 layers x 6 x 2048 floats ~ 640 KiB) plus a hash of the token
 * prefix. Restore fails (-1) if the session's current prefix no longer matches. */
lfm_ckpt *lfm_ckpt_save(const lfm_session *s);
int       lfm_ckpt_restore(lfm_session *s, const lfm_ckpt *c);
int       lfm_ckpt_pos(const lfm_ckpt *c);
size_t    lfm_ckpt_bytes(const lfm_ckpt *c);
void      lfm_ckpt_free(lfm_ckpt *c);

/* Benchmark helper: behave as if n tokens were already processed (deterministic pseudo-random KV). */
void lfm_session_fake_fill(lfm_session *s, int n, uint32_t seed);

/* Sampling */
#define LFM_SAMPLER_MAX_PREV 512

typedef struct {
    float temperature;
    int   top_k;
    float top_p;
    float min_p;
    float repeat_penalty;
    int   penalty_last_n;
    uint64_t rng;

    int32_t prev[LFM_SAMPLER_MAX_PREV];
    int n_prev;
    int prev_head;
} lfm_sampler;

void lfm_sampler_init(lfm_sampler *sp, float temperature, int top_k, float top_p, float min_p,
                      float repeat_penalty, int penalty_last_n, uint64_t seed);
void lfm_sampler_accept(lfm_sampler *sp, int32_t token);
void lfm_sampler_accept_many(lfm_sampler *sp, const int32_t *tokens, int n);
void lfm_sampler_reset(lfm_sampler *sp);
int  lfm_sample(lfm_sampler *sp, float *logits, int n_vocab);   /* temperature 0 => argmax */

#endif
