/* Inkling2 / Inkling2-Loop internal operators and forward hooks. */
#ifndef XELLM_MODELS_INKLING2_H
#define XELLM_MODELS_INKLING2_H

#include "engine_int.h"

void ops_ink_mix(xellm_fwd_ctx *f, const float *const *blocks, int n_blocks, const float *cur,
                 const float *query, int n_q, float *out);
void ops_ink_control(xellm_fwd_ctx *f, const float *cur, const float *msg, int ctrl, float *out,
                     float *gate_tmp, float *gf_tmp);
void ops_ink_convolve(xellm_fwd_ctx *f, float *cur, int C, const float *weight, const float *dynamic,
                      int n_heads, float *state, int sconv_stride, int ch_off);
void ops_ink_clip_tau(xellm_fwd_ctx *f, float *cur, int dim, int n_heads, const float *scale,
                      float threshold, int apply_tau);
void ops_ink_kv_store(xellm_fwd_ctx *f, const float *k, float *v);
void ops_ink_attn(xellm_fwd_ctx *f, const float *q, const float *r, const float *sinks, const float *gate,
                  float *out, float *table_tmp);
void ops_ink_moe_route(xellm_fwd_ctx *f, const float *x_norm, float *logits_tmp, int32_t *ids_tmp, float *weights_tmp);
void ops_ink_moe(xellm_fwd_ctx *f, const float *x_norm, float *out, float *logits_tmp, int32_t *ids_tmp,
                 float *weights_tmp, float *h_tmp, block_q8 *hq_tmp);

size_t xellm_ink_buf_per_tok(const xellm_config *c);
size_t xellm_ink_buf_per_tok_engine(const xellm_engine *e);
int    xellm_ink_sconv_stride(const xellm_config *c);
int    run_chunk_inkling2(xellm_fwd_ctx *f, const int32_t *tok, const float *embd, float *logits);

#endif
