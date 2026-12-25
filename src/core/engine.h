/* Shared inference API for engines, sessions, generation and checkpoints. */
#ifndef XELLM_ENGINE_H
#define XELLM_ENGINE_H
#include "model.h"
#include "kv_tq4.h"
#include <signal.h>
#include <stdint.h>

typedef struct xellm_engine xellm_engine;
typedef struct xellm_session xellm_session;
typedef struct xellm_ckpt xellm_ckpt;

typedef struct xellm_engine_cfg {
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
} xellm_engine_cfg;

/* max_batch: tokens per prefill chunk (<= 0 = dynamic power of 2 up to available memory). nthreads <= 0 -> online CPUs. */
xellm_engine_cfg xellm_engine_cfg_default(void);
xellm_engine    *xellm_engine_create(const xellm_model *m, const xellm_engine_cfg *cfg);
xellm_engine    *xellm_engine_new(const xellm_model *m, int nthreads, int max_batch, int pin);
xellm_engine    *xellm_engine_new_ex(const xellm_model *m, int nthreads, int max_batch, int pin, const char *cpu_list);
void        xellm_engine_free(xellm_engine *e);
const char *xellm_engine_kernel(const xellm_engine *e);
int         xellm_engine_threads(const xellm_engine *e);
int         xellm_engine_batch(const xellm_engine *e);
int         xellm_engine_max_batch(const xellm_engine *e);
void        xellm_engine_set_fp16(xellm_engine *e, int fp16);
void        xellm_engine_set_act_f16(xellm_engine *e, int act_f16);
void        xellm_engine_set_act_f32(xellm_engine *e, int act_f32);
uint32_t    xellm_engine_kv_cache_flags(const xellm_engine *e);
void        xellm_engine_set_kv_f16(xellm_engine *e, int kv_f16);
void        xellm_engine_set_kv_tq4(xellm_engine *e, int kv_tq4);
void        xellm_engine_set_gpu(xellm_engine *e, int mode);        /* -1=env/auto, 0=off, 1=auto, 2=force */
void        xellm_engine_set_gpu_min_n(xellm_engine *e, int n);     /* n<=0: env/default, otherwise minimum auto GPU batch */
void        xellm_engine_set_gpu_head(xellm_engine *e, int enable); /* opt-in GPU output head; default off */
void        xellm_engine_set_gpu_tg(xellm_engine *e, int enable);   /* opt-in GPU n=1 MoE GEMV; -1=env, 0=off, 1=on */
int         xellm_engine_gpu_active(const xellm_engine *e);
void        xellm_engine_set_profile(xellm_engine *e, int enable);
void        xellm_engine_reset_profile(xellm_engine *e);
void        xellm_engine_print_profile(const xellm_engine *e, FILE *out);

xellm_session *xellm_session_new(xellm_engine *e, int ctx);
void         xellm_session_free(xellm_session *s);
void         xellm_session_reset(xellm_session *s);
int          xellm_session_pos(const xellm_session *s);
int          xellm_session_ctx(const xellm_session *s);
int          xellm_session_batch(const xellm_session *s);
int          xellm_session_ensure_batch(xellm_session *s, int need);
xellm_kv_fmt   xellm_session_kv_fmt(const xellm_session *s);
size_t       xellm_session_state_bytes(const xellm_session *s);   /* allocated KV + conv state */

/* Feeds n >= 1 tokens at the current position. If logits != NULL it receives n_vocab floats for the
 * last token. Returns 0, or negative: -1 bad argument/token id, -2 context overflow, -3 aborted.
 * On error the session is unchanged. */
void xellm_session_set_abort(xellm_session *s, const volatile sig_atomic_t *abort_flag);
void xellm_session_set_layer_cb(xellm_session *s, void (*cb)(void *user, int cur_layer, int n_layers), void *user);
void xellm_session_set_trace(xellm_session *s, int trace_pos,
                           void (*cb)(void *user, int layer, const char *tag, const float *vec, int len),
                           void *user);
typedef void (*xellm_moe_trace_fn)(void *user, int pos, int n_tok, int phys_layer, int eff_step,
                                 int n_expert, int k_used, const int32_t *ids, const float *weights);
void xellm_session_set_moe_trace(xellm_session *s, xellm_moe_trace_fn cb, void *user);
int  xellm_session_completed_layers(const xellm_session *s, int *n_layers_out);
double xellm_estimate_pp_tps(const xellm_model *m, const xellm_engine *e, int pp_toks, int depth);
int xellm_forward(xellm_session *s, const int32_t *tokens, int n, float *logits);

/* Feeds n >= 1 pre-computed embeddings [n x n_embd] at the current position. */
/* Prefill one image embedding grid in row-major order with Qwen3.5/Qwen4 M-RoPE positions. */
int xellm_forward_qwen_image(xellm_session *s, const float *embd, int width, int height);
/* Unified image embedding forward: uses M-RoPE grid span on Qwen3.5/Qwen4, flat embd elsewhere. */
int xellm_session_forward_image(xellm_session *s, const float *embd, int nv, int gw, int gh);
int xellm_forward_embd(xellm_session *s, const float *embd, int n, float *logits);

/* Speculative decoding support: computes logits for all n tokens if logits != NULL, and optionally
 * captures exact per-token conv state snapshots into conv_snaps [n * conv_bytes]. */
int    xellm_forward_spec(xellm_session *s, const int32_t *tokens, int n, float *logits, float *conv_snaps);
void   xellm_session_rollback(xellm_session *s, int target_pos, const float *saved_conv);
size_t xellm_session_conv_bytes(const xellm_session *s);
int    xellm_prompt_lookup_draft(const int32_t *tokens, int n, int ngram, int max_draft, int32_t *draft_out);

/* Multi-Token Prediction (MTP) speculative decoding: uses model->mtp (Qwen3.5 NextN or Gemma-4 Assistant). */
void   xellm_session_set_mtp(xellm_session *s, int enable);
int    xellm_session_has_mtp(const xellm_session *s);
int    xellm_mtp_default_draft(const xellm_model *m);
float  xellm_mtp_auto_p_min(int max_mtp);
int    xellm_mtp_draft(xellm_session *s, int32_t last_tok, int max_draft, float p_min, int32_t *draft_out);
void   xellm_mtp_on_accept(xellm_session *s, const int32_t *tokens, int n_accept);

/* DSpark (DFlash + Markov context head) speculative decoding. */
typedef struct xellm_dspark_model xellm_dspark_model;
xellm_dspark_model *xellm_dspark_load(const char *path, char *err, size_t errcap);
void              xellm_dspark_free(xellm_dspark_model *dm);
int               xellm_session_attach_dspark(xellm_session *s, const xellm_dspark_model *dm);
int               xellm_session_has_dspark(const xellm_session *s);
int               xellm_dspark_default_draft(const xellm_session *s);
int               xellm_dspark_draft(xellm_session *s, int32_t last_tok, int max_draft, int32_t *draft_out);
void              xellm_dspark_on_accept(xellm_session *s, int n_accept);

/* Speculative drafter auto-discovery and n-gram window resolution. */
int  xellm_find_spec_gguf(const char *model_path, const char *prefix, char *out, size_t cap);
void xellm_resolve_spec_windows(int spec_k, int opt_ngram_n, int opt_ngram_draft,
                              int *ngram_n_out, int *ngram_draft_out);

/* Rewind a matching token prefix. Checkpoints save recurrent state, sliding-window
 * rows and pending MTP data. Full-context KV rows stay in the session. */
xellm_ckpt *xellm_ckpt_save(const xellm_session *s);
int       xellm_ckpt_restore(xellm_session *s, const xellm_ckpt *c);
int       xellm_ckpt_pos(const xellm_ckpt *c);
size_t    xellm_ckpt_bytes(const xellm_ckpt *c);
void      xellm_ckpt_free(xellm_ckpt *c);

/* Benchmark helper: behave as if n tokens were already processed (deterministic pseudo-random KV). */
void xellm_session_fake_fill(xellm_session *s, int n, uint32_t seed);

/* Sampling */
#define XELLM_SAMPLER_MAX_PREV 512

typedef struct {
    float temperature;
    int   top_k;
    float top_p;
    float min_p;
    float repeat_penalty;
    int   penalty_last_n;
    uint64_t rng;

    int32_t prev[XELLM_SAMPLER_MAX_PREV];
    int n_prev;
    int prev_head;
} xellm_sampler;

void xellm_sampler_init(xellm_sampler *sp, float temperature, int top_k, float top_p, float min_p,
                      float repeat_penalty, int penalty_last_n, uint64_t seed);
void xellm_sampler_accept(xellm_sampler *sp, int32_t token);
void xellm_sampler_accept_many(xellm_sampler *sp, const int32_t *tokens, int n);
void xellm_sampler_reset(xellm_sampler *sp);
int  xellm_sample(xellm_sampler *sp, float *logits, int n_vocab);   /* temperature 0 => argmax */

#endif
