/* LFM3 text model: configuration derived from tensor shapes, weight binding. */
#ifndef LFMX_MODEL_H
#define LFMX_MODEL_H
#include <stdio.h>
#include "gguf.h"
#include "quant.h"

#define LFM_MAX_LAYERS 64
#define LFM_MAX_HEAD_DIM 512

typedef enum { L_CONV = 0, L_ATTN = 1 } lfm_kind;
typedef enum { LFM_ACT_SILU = 0, LFM_ACT_GELU_TANH = 1 } lfm_act;

typedef struct {
    int n_embd, n_vocab, n_ff, n_layer, n_ctx;
    int n_head, n_kv_head, head_dim;
    int conv_k;                       /* short-conv kernel size (7) */
    int n_rope_freqs;                 /* length of rope_freqs.weight (head_dim/2) */
    lfm_act ffn_act;                  /* gated FFN activation (LFM_ACT_SILU or LFM_ACT_GELU_TANH) */
    float attn_scale;                 /* attention QK scale (0 -> default 1/sqrt(head_dim)) */
    lfm_kind kind[LFM_MAX_LAYERS];
    int window[LFM_MAX_LAYERS];       /* attention layers: 0 = global, else sliding window length */
    float eps;                        /* RMSNorm epsilon           [ASSUMED unless metadata present] */
    float rope_base;                  /* RoPE base frequency       [ASSUMED unless metadata present] */
    float rope_base_swa;              /* RoPE base for SWA layers  [ASSUMED unless metadata present] */
    /* provenance of unverified values: 1 = read from GGUF metadata, 0 = default guess */
    int eps_from_meta, base_from_meta, base_swa_from_meta, window_from_meta, swa_pattern_from_meta, ctx_from_meta;
} lfm_config;

typedef struct { const void *w; const uint8_t *qs; const uint16_t *d; const uint32_t *fp16_b; int in, out, type; } qmat;

typedef struct {
    const float *attn_norm, *post_attn_norm, *ffn_norm, *post_ffn_norm;
    qmat ffn_gate, ffn_up, ffn_down;
    /* conv layers */
    qmat in_proj, out_proj; const float *conv, *conv_t;
    /* attention layers */
    qmat q, k, v, o, gate; const float *q_norm, *k_norm;
} lfm_layer;

typedef struct {
    lfm_config cfg;
    lfm_layer layer[LFM_MAX_LAYERS];
    const void *embd;                 /* tied input embedding / output head, Q6_K or Q8_0 */
    int embd_type;                    /* GT_Q6_K or GT_Q8_0 */
    const float *out_norm, *rope_freqs;
    gguf_file gguf;
    int owns_gguf;
    uint8_t *repack_qs;
    uint16_t *repack_d;
    void *repack_buf;
    size_t repack_bytes;
    int repack_is_gpu;
    uint32_t *fp16_b_buf;
    size_t fp16_b_bytes;
    int fp16_b_is_gpu;
    float *conv_buf;
    float *vec_buf;
    int vec_is_gpu;
} lfm_model;

/* Derive config from a tensor list and validate every expected tensor, shape and type.
 * Does not touch file contents. Returns 0 or fills err. */
int lfm_plan_from_tensors(const gguf_tensor *t, int n, lfm_config *cfg, char *err, size_t cap);
/* Optional metadata overrides (eps, rope base, window length). Which attention layers are
 * sliding-window vs global is NOT stored in tensor shapes; see model.c for the guess. */
void lfm_config_apply_metadata(lfm_config *cfg, const gguf_file *g);

int  lfm_model_open(lfm_model *m, const char *path, char *err, size_t cap);
void lfm_model_close(lfm_model *m);
void lfm_model_describe(const lfm_model *m, FILE *out);
size_t lfm_model_weight_bytes(const lfm_model *m);

#endif
