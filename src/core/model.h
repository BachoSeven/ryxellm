/* Model configuration, tensor bindings and weight storage for supported GGUF architectures. */
#ifndef XELLM_MODEL_H
#define XELLM_MODEL_H
#include <stdio.h>
#include "gguf.h"
#include "quant.h"

#define XELLM_MAX_LAYERS 64
#define XELLM_MAX_HEAD_DIM 512
#define XELLM_MAX_PLE_NGRAM 8
#define XELLM_MAX_PLE_HEADS 32

typedef enum { L_CONV = 0, L_ATTN = 1, L_GDN = 2 } xellm_kind;
typedef enum { XELLM_ACT_SILU = 0, XELLM_ACT_GELU_TANH = 1, XELLM_ACT_SITU = 2 } xellm_act;
typedef enum { ARCH_LFM2 = 0, ARCH_GEMMA4 = 1, ARCH_QWEN35 = 2, ARCH_INKLING2 = 3, ARCH_INKLING2_LOOP = 4, ARCH_QWEN4EXP = 5 } xellm_arch;
typedef enum {
    XELLM_REPACK_EXPS_AUTO = 0,
    XELLM_REPACK_EXPS_OFF  = 1,
    XELLM_REPACK_EXPS_CORE = 2,
    XELLM_REPACK_EXPS_ALL  = 3
} xellm_repack_exps_mode;

typedef struct {
    xellm_arch arch;
    int n_embd, n_vocab, n_vocab_padded, n_ff, n_layer, n_phys_layer, n_ctx;
    int n_head, n_kv_head, head_dim;
    int head_dim_swa;                 /* SWA head_dim when different from global (0 -> head_dim) */
    int32_t mrope_sections[4];
    int rope_dim, rope_dim_swa;       /* rotary dims (0 -> layer head_dim) */
    int conv_k;                       /* short-conv kernel size (7) */
    int n_rope_freqs;                 /* length of rope_freqs.weight (head_dim/2) */
    xellm_act ffn_act;                  /* gated FFN activation (XELLM_ACT_SILU, XELLM_ACT_GELU_TANH, or XELLM_ACT_SITU) */
    float attn_scale;                 /* attention QK scale (0 -> default 1/sqrt(D)) */
    float embd_scale;                 /* token embedding multiplier (0 -> 1.0f) */
    float final_logit_softcap;        /* 0 -> disabled, >0 -> cap*tanh(x/cap) */
    int v_norm;                       /* 1 -> per-head RMSNorm without weights on V */
    int ssm_d_state, ssm_n_group, ssm_dt_rank, ssm_d_inner, ssm_conv_channels;
    int gdn_v_grouped, gdn_sigmoid_gate;
    int nextn_layer;                  /* -1 if none, else GGUF block index of NextN MTP layer */
    /* Qwen4exp HC / QSA / PLE / MoE parameters */
    int hc_count, hc_low_rank;
    int n_ff_shared;
    int indexer_n_head, indexer_head_dim, indexer_top_k, indexer_kpool;
    int ple_layer, ple_ngram_size, ple_heads_per_ngram, ple_n_heads, ple_conv_k, ple_dim;
    int32_t ple_eos_id, ple_image_id;
    uint64_t ple_multipliers[XELLM_MAX_PLE_NGRAM];
    uint32_t ple_head_offsets[XELLM_MAX_PLE_HEADS];
    uint32_t ple_head_vocab_sizes[XELLM_MAX_PLE_HEADS];
    /* Inkling2 / Inkling2-Loop parameters */
    int n_expert, n_expert_used, n_ff_exp;
    float expert_weights_scale;
    float situ_beta, situ_linear_beta;
    int attn_res_block_size;
    int n_rel, n_rel_extent, log_scale_floor;
    float qk_clip, rel_clip, log_scale_alpha;
    int loop_start, loop_end, loop_count, loop_gate_rank, loop_varying;
    xellm_kind kind[XELLM_MAX_LAYERS];
    int window[XELLM_MAX_LAYERS];       /* attention layers: 0 = global, else sliding window length */
    int kv_head[XELLM_MAX_LAYERS];      /* per-layer KV head count (0 -> n_kv_head) */
    int head_dim_l[XELLM_MAX_LAYERS];   /* per-layer head_dim (0 -> head_dim) */
    int q_gate[XELLM_MAX_LAYERS];       /* 1 -> attn_q has [H, 2*D] interleaved [Q, sigmoid-gate] */
    float eps;                        /* RMSNorm epsilon           [ASSUMED unless metadata present] */
    float rope_base;                  /* RoPE base frequency       [ASSUMED unless metadata present] */
    float rope_base_swa;              /* RoPE base for SWA layers  [ASSUMED unless metadata present] */
    /* provenance of unverified values: 1 = read from GGUF metadata, 0 = default guess */
    int eps_from_meta, base_from_meta, base_swa_from_meta, window_from_meta, swa_pattern_from_meta, ctx_from_meta;
    /* optional sampling defaults from GGUF general.sampling.* metadata */
    float def_temp, def_topp, def_minp, def_repeat_penalty;
    int   def_topk, def_penalty_last_n;
    int   has_def_temp, has_def_topk, has_def_topp, has_def_minp, has_def_repeat_penalty, has_def_penalty_last_n;
} xellm_config;

static inline int xellm_layer_kv_head(const xellm_config *c, int l) {
    return c->kv_head[l] > 0 ? c->kv_head[l] : c->n_kv_head;
}
static inline int xellm_layer_head_dim(const xellm_config *c, int l) {
    return c->head_dim_l[l] > 0 ? c->head_dim_l[l] : c->head_dim;
}
static inline int xellm_layer_phys(const xellm_config *c, int il) {
    int np = c->n_phys_layer > 0 ? c->n_phys_layer : c->n_layer;
    if (il < np || c->loop_end <= c->loop_start) return il;
    return c->loop_start + (il - np) % (c->loop_end - c->loop_start);
}

typedef struct {
    const float *attn_norm, *post_attn_norm, *ffn_norm, *post_ffn_norm;
    const float *out_scale;
    qmat ffn_gate, ffn_up, ffn_down;
    /* conv / GDN layers */
    qmat in_proj, out_proj; const float *conv, *conv_t;
    const float *ssm_alpha, *ssm_beta, *ssm_dt, *ssm_a, *ssm_norm;
    /* attention layers */
    qmat q, k, v, o, gate; const float *q_norm, *k_norm;
    /* inkling2 / inkling2_loop */
    qmat sink_proj, attn_rel, k_conv_proj, v_conv_proj;
    const float *q_clip, *rel_bias, *rel_clip;
    const float *k_conv, *v_conv, *attn_post_conv, *ffn_post_conv;
    const float *q_inp_norm, *k_inp_norm, *v_inp_norm;
    const float *attn_res_query, *ffn_res_query;
    const float *ffn_gate_inp, *exp_probs_b;
    qexps ffn_gate_up_exps, ffn_down_exps;
    const float *loop_msg_query;
    const float *loop_ctrl_down[4], *loop_ctrl_gain[4], *loop_ctrl_forget[4];
    /* qwen4exp */
    const float *hc_attn_norm, *hc_ffn_norm;
    qmat hc_attn_down_inject, hc_attn_down, hc_attn_inject, hc_attn_up;
    qmat hc_ffn_down_inject, hc_ffn_down, hc_ffn_inject, hc_ffn_up;
    qmat attn_qkv_gate, ssm_beta_alpha;
    qmat index_q_proj, index_k_proj;
    const float *index_q_norm, *index_k_norm;
    qmat ple_key, ple_val;
    const float *ple_norm_key, *ple_norm_query, *ple_norm_conv;
    float *ple_conv;
    qexps ffn_gate_exps, ffn_up_exps;
    const float *ffn_gate_inp_shexp;
    qmat ffn_gate_shexp, ffn_up_shexp, ffn_down_shexp;
} xellm_layer;

typedef enum {
    XELLM_MTP_NONE = 0,
    XELLM_MTP_QWEN35_NEXTN = 1,
    XELLM_MTP_GEMMA4_AST   = 2,
    XELLM_MTP_QWEN4EXP_NEXTN = 3
} xellm_mtp_kind;

#define XELLM_MTP_MAX_LAYERS 8

typedef struct {
    xellm_mtp_kind kind;
    int    n_layers;         /* 1 for Qwen3.5 NextN, 4 for Gemma-4 Assistant */
    int    predict_layers;   /* GGUF nextn_predict_layers */
    int    n_embd, n_embd_out, n_ff, n_head;
    int    kv_head[XELLM_MTP_MAX_LAYERS];
    int    head_dim[XELLM_MTP_MAX_LAYERS];
    int    window[XELLM_MTP_MAX_LAYERS];
    int    rope_dim[XELLM_MTP_MAX_LAYERS];
    float  rope_base[XELLM_MTP_MAX_LAYERS];
    float  eps, embd_scale;
    float  attn_scale[XELLM_MTP_MAX_LAYERS];
    int    q_gate[XELLM_MTP_MAX_LAYERS];
    xellm_act ffn_act;

    /* Qwen3.5 & Qwen4exp NextN */
    const float *enorm, *hnorm, *shared_head_norm;
    qmat   eh_proj;
    const float *hc_head_norm;
    qmat   hc_head_down, hc_head_up;

    /* Gemma-4 Assistant */
    qmat   pre_proj, post_proj;
    const float *out_norm, *rope_freqs;
    const void *output_w;
    int    output_type;
    qmat   output_qm;

    xellm_layer layer[XELLM_MTP_MAX_LAYERS];
    gguf_file gguf;
    int    owns_gguf;
    void  *repack_slab;
    size_t repack_bytes;
    int    repack_is_gpu;
} xellm_mtp;

typedef struct {
    xellm_config cfg;
    xellm_layer layer[XELLM_MAX_LAYERS];
    const void *embd;                 /* input embedding: Q4_0, Q6_K, or Q8_0 */
    int embd_type;                    /* GT_Q4_0, GT_Q6_K, or GT_Q8_0 */
    const void *output_w;             /* untied output head, or == embd when tied */
    int output_type;
    qmat output_qm;
    const float *out_norm, *rope_freqs;
    const float *tok_embd_norm, *output_res_query;
    const float *hc_head_norm;
    qmat hc_head_down, hc_head_up;
    const void *ple_tok_embd;
    int ple_tok_embd_type;
    int64_t ple_tok_embd_rows;
    float *ple_conv_buf;
    gguf_file gguf;
    int owns_gguf;
    void *repack_slabs[18];
    size_t repack_slab_bytes[18];
    int repack_slab_gpu[18];
    int n_repack_slabs;
    size_t repack_bytes;
    size_t output_repack_bytes;
    int repack_is_gpu;
    void *exp_rp_slabs[32];
    size_t exp_rp_slab_bytes[32];
    int exp_rp_slab_gpu[32];
    int n_exp_rp_slabs;
    size_t exp_rp_bytes;
    int exp_rp_is_gpu;
    int repack_exps_mode;
    int amd_only;                     /* 1 = the weights stay in the GGUF for the AMD backend; no layer is bound */
    void (*load_progress)(void *user, const char *stage, size_t cur, size_t total);   /* amd_only: weights load with the engine */
    void *load_progress_user;
    uint32_t *fp16_b_buf;
    size_t fp16_b_bytes;
    int fp16_b_is_gpu;
    float *conv_buf;
    size_t conv_bytes;
    int conv_is_gpu;
    float *vec_buf;
    size_t vec_bytes;
    float *gdn_gate_buf[XELLM_MAX_LAYERS][2];
    size_t gdn_gate_bytes;
    size_t ple_conv_bytes;
    int vec_is_gpu;
    const int8_t *embd_had_sign;
    int had_block;
    int8_t *had_sign_data;
    int had_sign_is_gpu;
    xellm_mtp mtp;
} xellm_model;

/* Derive config from a tensor list and validate every expected tensor, shape and type.
 * Does not touch file contents. Returns 0 or fills err. */
int xellm_plan_from_tensors(const gguf_tensor *t, int n, xellm_config *cfg, char *err, size_t cap);
/* Config of a file that only the AMD backend can run; the backend itself checks the tensors. */
int xellm_plan_amd_only(const gguf_file *g, xellm_config *cfg, char *err, size_t cap);
/* Optional metadata overrides (eps, rope base, window length). Which attention layers are
 * sliding-window vs global is NOT stored in tensor shapes; see model.c for the guess. */
void xellm_config_apply_metadata(xellm_config *cfg, const gguf_file *g);

typedef void (*xellm_load_progress_fn)(void *user, const char *stage, size_t cur, size_t total);

void xellm_hadamard(float *x, int n, int block, const int8_t *sign, int inverse);

int  xellm_model_open(xellm_model *m, const char *path, char *err, size_t cap);
int  xellm_model_open_ex(xellm_model *m, const char *path, char *err, size_t cap,
                       xellm_load_progress_fn progress_cb, void *progress_user);
int  xellm_model_open_ex2(xellm_model *m, const char *path, char *err, size_t cap,
                        xellm_load_progress_fn progress_cb, void *progress_user,
                        int repack_exps);
int  xellm_model_load_mtp(xellm_model *m, const char *mtp_path, char *err, size_t cap);
void xellm_model_close(xellm_model *m);
void xellm_model_describe(const xellm_model *m, FILE *out);
typedef struct xellm_model_mem_stats {
    size_t ram_trunk_bytes;       /* repacked trunk layers + fp16_b + vec/conv/gdn_gate/ple_conv */
    size_t ram_head_bytes;        /* repacked output head (output_qm + hc_head) */
    size_t ram_moe_bytes;         /* repacked MoE expert slabs (exp_rp_bytes) */
    size_t ram_mtp_bytes;         /* repacked MTP weights (mtp.repack_bytes) */
    size_t mmap_embd_bytes;       /* token_embd.weight kept mmap'd on disk */
    size_t mmap_ple_bytes;        /* per_layer_token_embd.weight kept mmap'd on disk */
    size_t mmap_moe_bytes;        /* un-repacked MoE experts kept mmap'd on disk */
    size_t mmap_other_bytes;      /* other un-repacked mmap'd tensors (e.g. untied un-repacked head) */
    size_t moe_total_bytes;       /* total MoE expert bytes (repacked + mmap) */
    size_t moe_active_bytes;      /* per-token active MoE expert bytes (moe_total * n_active / n_exp) */
    size_t mmap_moe_active_bytes; /* per-token active slice of mmap_moe_bytes */
    int    moe_n_expert;          /* cfg.n_expert (0 for dense models) */
    int    moe_n_active;          /* cfg.n_expert_used (0 for dense models) */
    size_t ram_total_bytes;       /* sum of ram_* */
    size_t mmap_total_bytes;      /* sum of mmap_* */
    size_t gguf_weight_bytes;     /* raw GGUF tensor bytes on disk */
} xellm_model_mem_stats;

void xellm_model_mem_breakdown(const xellm_model *m, xellm_model_mem_stats *out);
size_t xellm_model_weight_bytes(const xellm_model *m);
size_t xellm_mem_available_bytes(void);

#endif
