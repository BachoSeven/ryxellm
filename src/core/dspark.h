/* DSpark (DFlash + Markov context head) speculative drafter. */
#ifndef XELLM_DSPARK_H
#define XELLM_DSPARK_H
#include "gguf.h"
#include "model.h"
#include <stddef.h>
#include <stdint.h>

#define XELLM_DSPARK_MAX_LAYERS 16
#define XELLM_DSPARK_MAX_TAPS   16

typedef struct {
    int type;           /* GT_Q4_0, GT_Q8_0, GT_Q4_K, GT_Q6_K, GT_BF16, GT_F16, or GT_F32 */
    int in, out;
    const void *raw;    /* raw GGUF tensor data (used when un-repacked) */
    uint8_t *qs;        /* repacked 8-row quantized data */
    uint16_t *d;        /* repacked 8-row scales */
} dspark_mat;

typedef struct {
    const float *attn_norm;
    const float *attn_q_norm;
    const float *attn_k_norm;
    const float *ffn_norm;
    const float *ctx_mix;
    const float *ctx_norm;
    const float *attn_k_ctx_norm;

    dspark_mat wq, wk, wv, wo;
    dspark_mat wk_ctx, wv_ctx;
    dspark_mat ffn_gate, ffn_up, ffn_down;
} dspark_layer;

typedef struct xellm_dspark_model {
    gguf_file gf;
    int n_layer;
    int n_embd;
    int n_ff;
    int n_head;
    int n_kv_head;
    int head_dim;
    int rope_dim;
    int rope_is_neox;
    float rope_base;
    float eps;
    int swa_window;
    int is_swa[XELLM_DSPARK_MAX_LAYERS];
    float final_logit_softcap;
    int block_size;
    int n_target_layers;
    int target_layers[XELLM_DSPARK_MAX_TAPS];
    int sample_from_anchor;
    int has_confidence_head;
    int has_markov_context;
    int is_dflash_fc;              /* 1 = fc.weight + enc.output_norm (no per-layer wk_ctx/wv_ctx) */
    int32_t mask_token_id;         /* used when mask_embd == NULL */
    int n_vocab;
    int markov_rank;

    const float *token_embd_norm;
    const float *mask_embd;        /* [block_size - 1][n_embd] (optional if mask_token_id set) */
    const float *output_norm;
    dspark_mat   fc;               /* [n_target_layers * n_embd -> n_embd] (when is_dflash_fc) */
    const float *enc_output_norm;  /* [n_embd] (when is_dflash_fc) */
    const float *markov_ctx_mix;   /* [n_target_layers] */
    const float *markov_ctx_norm;  /* [n_embd] */
    const void  *joint_proj_w;     /* [3 * markov_rank][n_joint] BF16 or F32 */
    int          joint_proj_type;
    const float *joint_proj_b;     /* [3 * markov_rank] */
    const void  *markov_w1_w;      /* [n_vocab][markov_rank] BF16, F32, Q4_0, Q8_0, Q4_K, Q6_K */
    int          markov_w1_type;
    const void  *markov_w2_w;      /* [n_vocab][markov_rank] BF16, F32, Q4_0, Q8_0, Q4_K, Q6_K */
    int          markov_w2_type;
    const float *markov_w2_b;      /* [n_vocab] (optional) */
    const void  *conf_proj_w;      /* [n_embd + markov_rank] BF16 or F32 (optional) */
    int          conf_proj_type;
    const float *conf_proj_b;      /* [1] (optional) */
    float        conf_threshold;   /* early cutoff threshold (0 = disabled) */

    dspark_layer layers[XELLM_DSPARK_MAX_LAYERS];
} xellm_dspark_model;

typedef struct xellm_dspark_state {
    const xellm_dspark_model *model;
    int ctx;
    int pos;                                 /* number of committed target tokens ingested */
    int cap_l[XELLM_DSPARK_MAX_LAYERS];        /* KV capacity per layer (swa_window or ctx) */
    uint16_t *k_cache[XELLM_DSPARK_MAX_LAYERS]; /* [cap_l[l]][n_kv_head * head_dim] FP16 */
    uint16_t *v_cache[XELLM_DSPARK_MAX_LAYERS]; /* [cap_l[l]][n_kv_head * head_dim] FP16 */

    /* Ring buffer for Markov context f_rnn vectors (indexed by pos % ctx_rows) */
    int ctx_rows;
    float *ctx_embd;                    /* [ctx_rows][n_embd] */
    int32_t *ctx_pos;                   /* [ctx_rows] */

    /* Tap buffer for target hidden states during forward / forward_spec */
    float *tap_buf;                     /* [tap_cap * n_target_layers * n_embd] */
    int tap_cap;

    /* Scratch buffers for draft / ingest */
    double *inv_freq;                   /* [head_dim / 2] */
    float *act_x;                       /* [block_size * n_embd] */
    float *qkv_tmp;                     /* scratch for Q/K/V/FFN */
    size_t qkv_tmp_floats;
    block_q8 *act_q8;                   /* [block_size * max_nb] */
    size_t qa_blocks;
    uint16_t *blk_k;                    /* [block_size * n_kv_head * head_dim] FP16 */
    uint16_t *blk_v;                    /* [block_size * n_kv_head * head_dim] FP16 */
    float *base_logits;                 /* [(block_size - 1) * n_vocab_stride] */
    size_t base_logits_floats;
    float *markov_logits;               /* [n_vocab] */
    float *markov_state;                /* [markov_rank] */
    float *markov_joint_in;             /* [n_joint] */
    float *markov_joint_out;            /* [3 * markov_rank] */
} xellm_dspark_state;

xellm_dspark_model *xellm_dspark_load(const char *path, char *err, size_t errcap);
void              xellm_dspark_free(xellm_dspark_model *dm);

xellm_dspark_state *xellm_dspark_state_new(const xellm_dspark_model *dm, int ctx);
void              xellm_dspark_state_free(xellm_dspark_state *ds);
void              xellm_dspark_state_reset(xellm_dspark_state *ds);
void              xellm_dspark_state_rollback(xellm_dspark_state *ds, int target_pos);
int               xellm_dspark_ensure_tap(xellm_dspark_state *ds, int n_tok);

#endif
