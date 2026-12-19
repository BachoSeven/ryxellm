/* Qwen4exp internal operators, forward, and MTP hooks. */
#ifndef XELLM_MODELS_QWEN4_H
#define XELLM_MODELS_QWEN4_H

#include "engine_int.h"
#include <math.h>

static inline float q4_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

void ops_q4_hc_mix(xellm_fwd_ctx *f, const float *res_hc, const float *w_norm,
                   const qmat *w_di, const qmat *w_dn, const qmat *w_ij, const qmat *w_up,
                   float *mixed_out, float *inject_out, float *ws);
void ops_q4_hc_combine(xellm_fwd_ctx *f, float *res_hc, const float *block_out, const float *inject);
int  run_q4_hc_mix_gpu(xellm_fwd_ctx *f, const float *res_hc, const float *w_norm,
                       const qmat *w_di, const qmat *w_dn, const qmat *w_ij, const qmat *w_up,
                       float *mixed_out, void *ha_out, float *inject_out, float *ws);
void ops_q4_ple(xellm_fwd_ctx *f, const int32_t *tok, float *res_hc, float *ws);
int  run_q4_gdn_gpu(xellm_fwd_ctx *f, const float *cur, float *block_out);
int  run_q4_attn_dense_gpu(xellm_fwd_ctx *f, const float *cur, float *block_out, float *ws);
void ops_q4_qsa_update_kpool(xellm_fwd_ctx *f, int a, const float *idx_k);
void ops_q4_qsa_attention(xellm_fwd_ctx *f, const float *cur, const float *q, const float *gate,
                          float *out, float *ws);
void ops_q4_moe(xellm_fwd_ctx *f, const float *cur, float *out, float *ws);
int  ops_q4_moe_ex(xellm_fwd_ctx *f, const float *cur, float *out, float *ws, int ha_ready, int sync_out);
int  qwen4_moe_gpu(xellm_fwd_ctx *f, const float *cur, float *out, const int32_t *ids, const float *weights, int ha_ready);
int  qwen4_moe_gpu_tg(xellm_fwd_ctx *f, const float *cur, float *out, const int32_t *ids, const float *weights, int ha_ready);

size_t xellm_q4_buf_per_tok(const xellm_engine *e);
int    run_chunk_qwen4exp(xellm_fwd_ctx *f, const int32_t *tok, const float *embd, float *logits);
int    mtp_run_qwen4exp(xellm_session *s, const int32_t *tok, const float *h_prev, int n,
                        int pos0, float *logits, float *h_next_out);

#endif
