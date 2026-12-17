#ifndef XELLM_ENGINE_INT_H
#define XELLM_ENGINE_INT_H
#include "engine.h"
#include "gpu.h"
#include "pool.h"

struct xellm_engine {
    const xellm_model *model;
    pool *pool;
    xellm_gpu *gpu;
    int n_threads, max_batch, B_auto, B_cap; /* threads, active batch, auto dynamic flag, max power-of-2 batch */
    size_t hq_row;
    int mtp_fused_ffn;         /* experimental CPU assistant fusion, opt-in */
    int gpu_mode, gpu_min_n;   /* 0=off, 1=auto (>=gpu_min_n), 2=force */
    int gpu_head;             /* opt-in GPU output head */
    int gpu_tg;               /* opt-in GPU n=1 MoE GEMV */
    int gpu_f16_ok;           /* single-init from XELLM_GPU_F16 & model types */
    int gpu_events;           /* single-init from XELLM_GPU_EVENTS */
    int qwen4_shared_fusion;  /* single-init from XELLM_QWEN4_SHARED_FUSION */
    int qwen4_head_timing;    /* single-init from XELLM_QWEN4_HEAD_TIMING */
    int gdn_gpu;              /* single-init from XELLM_GDN_GPU */
    dot_q4_fn dot;
    dot4_q4_fn dot4;
    dot2x4_q4_fn dot2x4;
    dot2xN_q4_fn dot2xN;
    dot8_q4_fn dot8;
    dot16_q4_fn dot16;
    dot8x4_q4_fn dot8x4;
    gemm8_q4_fn gemm8;
    gemm16_q4_fn gemm16;
    const char *kernel;
    char kernel_desc[32];
    int maxk, maxout, qstride; /* qstride = blocks per token row in qa */
    int fp16;                  /* 1 = unquantized f32 activations (precision oracle) */
    int act_f16;               /* 1 = GPU XMX FP16 activations with on-the-fly quantized weight dequant */
    int act_f32;               /* 1 = GPU XMX F32 (split-FP16) activations with on-the-fly quantized weight dequant */
    int kv_f16, kv_f16_set;    /* 1 = FP16 attention KV cache (default, matching llama.cpp) */
    int kv_tq4;                /* 1 = TurboQuant 4-bit attention KV cache (--kv-tq4) */
    int x_is_gpu, qa_is_gpu, fa_is_gpu, b_is_gpu[4];
    float *act_x;              /* [max_batch][E] residual stream */
    block_q8 *act_q8;          /* [max_batch][qstride] quantized activations */
    float *act_f32_buf;        /* [max_batch][maxk] unquantized activations (for --fp16) */
    float *had;                /* [max(max_batch,16)][maxk] transformed inputs, preserving act_f32_buf/hlast */
    int had_is_gpu;
    void *act_f16_buf;         /* [max_batch][maxk] FP16 activations for GPU systolic DPAS */
    int ha_is_gpu;
    void *act_f16_buf_b;       /* [max_batch][maxk] FP16 activations for fused Gate+Up output */
    int hb_is_gpu;
    float *scratch_b[4];       /* [max_batch][maxout] scratch */
    double *inv_freq;          /* [head_dim/2]: global layers: base^(-2j/D) / rope_freqs[j] */
    double *inv_freq_swa;      /* [head_dim/2]: SWA layers: base_swa^(-2j/D) */
    float *inv_freq_f32;       /* GPU USM float copy */
    float *inv_freq_swa_f32;   /* GPU USM float copy */
    int inv_freq_is_gpu;
    float *hlast;              /* [E] final normed hidden */
    void *head_q8;             /* [E/256] block_q8K or [E/32] block_q8 quantized for head */
    int hlast_is_gpu, hq_is_gpu;
    float *head_logits;        /* lazy USM scratch for speculative GPU output head */
    size_t head_logits_cap;    /* floats */
    int head_logits_is_gpu;
    float *tmp;                /* [nt][E] row dequant scratch for the head */
    float *ink_buf;            /* Inkling2 / Inkling2-Loop per-chunk scratch */
    size_t ink_buf_bytes;
    int ink_is_gpu;
    void *moe_stage;           /* <= 256 MiB USM host staging buffer for hybrid MoE */
    size_t moe_stage_bytes;
    int moe_stage_is_gpu;
    float *gdn_verify;
    int gdn_verify_is_gpu;
    size_t gdn_verify_bytes;
    xellm_session *gdn_verify_owner;
    float *gdn_log;
    int gdn_log_cap;
    float *q4_buf;             /* Qwen4exp scratch */
    size_t q4_buf_bytes;
    int q4_buf_is_gpu;
    struct {
        double prep, gemm;
        unsigned long long weight_bytes;
        int calls, matrices, in, out;
    } ffn_prof[2][17]; /* target Bonsai gate/up or down; exact batch sizes 1..16 */
    int prof_on;
    struct { double assistant, assistant_head, verify, verify_head; double draft_wall, verify_wall, rollback_wall, accept_wall, forward_wall, qwen_total, qwen_head, selection, replay, commit; double dspark_ingest, dspark_backbone, dspark_head, dspark_markov; int dspark_rounds; int replay_calls, replay_tokens; int qwen_batch[17]; int drafts, draft_tokens, accepts, accepted_tokens; int verify_batch[17]; } mtp_prof;
    struct {
        double embed, norm_q, mm_conv, conv, mm_attn, qk_prep, attn_swa, attn_glob, mm_ffn, silu_q, postnorm, head;
        int calls, toks;
    } prof[2];                 /* [0] = tg (n == 1), [1] = pp (n > 1) */
    struct {
        double hc, ple, gdn, qsa, moe_route, moe_exps, shexp, head;
        int calls, toks;
    } q4_prof[2];              /* Qwen4exp: [0] = tg (n == 1), [1] = pp (n > 1) */
    struct {
        double repack, act_pack, gpu_moe;
        int calls, n_batches, n_exps;
    } ink_moe_prof;
};

#define XELLM_KV_CHUNK 256
#define XELLM_KV_MIN_CHUNK 64

struct xellm_session {
    xellm_engine *engine;
    int image_start, image_width, image_height;
    int ctx, cap, pos;         /* ctx = max allowed context, cap = currently allocated global capacity */
    int kv_eb;                 /* bytes per KV element: 2 (FP16), 4 (FP32), or 1 (TQ4) */
    xellm_kv_fmt kv_fmt;         /* active attention KV cache format */
    int n_conv, n_gdn, n_attn, conv_is_gpu, gdn_is_gpu;
    int gdn_verify_pending, gdn_verify_pos0, gdn_verify_n;
    float *conv;               /* [n_conv][(K-1)*E] */
    float *conv_snaps_gpu;     /* lazy USM staging for GPU speculative conv snapshots */
    size_t conv_snaps_gpu_bytes;
    int conv_snaps_gpu_is_gpu;
    float *gdn;                /* [n_gdn][Hv * S * S] */
    float *gdn_conv;           /* [n_gdn][(K-1) * C] */
    void **k_cache, **v_cache; /* per attention layer: [cap_a[a]][KV*D] (uint16_t or float) */
    int *kc_is_gpu, *vc_is_gpu;/* USM tracking per attention layer */
    int *cap_a, *win_a;        /* per attention layer: ring/global slot capacity & window size */
    size_t *kvd_a;             /* per attention layer: KV * D elements per slot */
    size_t *kv_row_bytes_a;    /* per attention layer: bytes per slot in k_cache / v_cache */
    int *conv_idx, *gdn_idx, *attn_idx; /* layer -> index in conv[] / gdn[] / k_cache[] */
    float *attn_part;          /* Flash-Decoding scratch: [max_chunks * H * (D + 2)] */
    int max_chunks;
    uint64_t *prefix_hash;     /* prefix hashes, cap+1 */
    const volatile sig_atomic_t *abort_flag;
    void (*layer_cb)(void *user, int cur_layer, int n_layers);
    void *layer_cb_user;
    int trace_pos;
    void (*trace_cb)(void *user, int layer, const char *tag, const float *vec, int len);
    void *trace_user;
    xellm_moe_trace_fn moe_trace_cb;
    void *moe_trace_user;
    /* Speculative MTP runtime state */
    int mtp_on;
    int mtp_cap, mtp_pos, mtp_kv_eb;
    int mtp_has_pending;
    int mtp_trunk_swa_l, mtp_trunk_glob_l;
    double mtp_inv_freq[XELLM_MAX_HEAD_DIM / 2];
    double mtp_inv_freq_swa[XELLM_MAX_HEAD_DIM / 2];
    int32_t mtp_draft0_tok;    /* tokens[0] cached at mtp_draft0_pos in NextN KV, or -1 */
    int mtp_draft0_pos;
    void *mtp_kc, *mtp_vc;
    int mtp_kc_is_gpu, mtp_vc_is_gpu;
    float *mtp_idx_k_raw, *mtp_idx_k_pool;
    float *mtp_pending_h;      /* [E_trunk] hidden state awaiting next token */
    float *mtp_h_buf;          /* [mtp_h_cap][E_trunk] trunk hidden states for PP/spec capture */
    int mtp_h_cap;             /* allocated token capacity of mtp_h_buf */
    int mtp_h_n;               /* number of valid vectors currently in mtp_h_buf */
    int32_t *mtp_pend_toks;    /* [mtp_pend_cap] buffered accepted tokens awaiting draft[0] */
    float *mtp_pend_h;         /* [mtp_pend_cap * E_trunk] buffered hidden states */
    int mtp_pend_n, mtp_pend_cap;
    float *mtp_logits;         /* [n_vocab] reusable draft logits buffer */
    /* Speculative DSpark runtime state */
    struct xellm_dspark_state *dspark;
    int dspark_tap_pos0;       /* pos0 of the most recent tapped chunk/verify */
    int dspark_tap_n;          /* number of tapped tokens in dspark->tap_buf */
    /* Qwen4exp runtime state */
    int32_t *tok_hist;         /* [cap] token history for PLE n-gram hashing */
    float *ple_conv;           /* [(ple_conv_k-1)*ple_ngram_size * hc*E] */
    float **idx_k_raw;         /* [n_attn][cap_a[a] * indexer_head_dim] */
    float **idx_k_pool;        /* [n_attn][(cap_a[a]/kpool + 1) * indexer_head_dim] */
    int *idx_k_raw_is_gpu;     /* [n_attn] */
    int *idx_k_pool_is_gpu;    /* [n_attn] */
};

struct xellm_ckpt {
    int pos, kv_eb;
    xellm_kv_fmt kv_fmt;
    int image_start, image_width, image_height;
    uint64_t hash;
    size_t conv_bytes, gdn_bytes, swa_bytes, ple_conv_bytes;
    int mtp_pos, mtp_has_pending;
    size_t mtp_h_bytes;
    uint8_t data[];
};

/* one forward chunk (<= max_batch tokens) */
typedef struct xellm_fwd_ctx {
    xellm_engine *engine; xellm_session *session; const xellm_model *model; const xellm_config *cfg;
    int n_tok, pos0;
    const xellm_layer *layer_w; int layer;
    /* generic job parameters */
    const float *src; int ld_src; const float *weights; float *dst; int ld_dst; int k_dim, qstride;
    const float *src2;
    float scale;
    int all_logits;
    float *conv_snaps;
    size_t conv_bytes;
    const float *gdn_in_state;
    float *gdn_verify;
    float *gdn_log;
    int gdn_log_t0, gdn_log_cap;
    /* MTP overrides (NULL / 0 for normal trunk forward) */
    const void *kc_override, *vc_override;
    int kv_override_fmt_set;
    xellm_kv_fmt kv_override_fmt;
    int kv_cap_override;
    int kv_limit, kv_readonly;
    const double *ifreq_override;
    const void *head_w;
    const qmat *head_qm;
    int head_type;
    const float *head_norm;
    int no_had;                /* 1 when active layer weights (e.g. NextN) have had_block == 0 */
    int ha_ready, ha_ld;       /* 1 when e->ha holds FP16 activations of width ha_ld */
    float *mtp_h_out;          /* optional [n][hc*E] output of res_hc for Qwen4exp NextN */
    float *idx_k_raw_override, *idx_k_pool_override;
    /* DSpark hidden-state tapping (NULL when inactive) */
    float *dspark_tap;
    const int *dspark_target_layers;
    int dspark_n_taps;
} xellm_fwd_ctx;

int xellm_dspark_ingest_hidden(xellm_session *s, const float *feats, int n_tok, int pos0);

static inline int fw_had_block(const xellm_fwd_ctx *f) {
    return (f->model && !f->no_had) ? f->model->had_block : 0;
}

void ops_run_tokens(xellm_fwd_ctx *f, void (*fn)(xellm_fwd_ctx *, int));
void ops_embed_to(const xellm_model *m, const int32_t *tok, int n, float scale, float *dst, int ld);
void ops_embed_raw_to(const xellm_model *m, const int32_t *tok, int n, float scale, float *dst, int ld);
void ops_rmsnorm(const float *x, const float *w, float *y, int n, float eps);
void ops_embed(xellm_fwd_ctx *f, const int32_t *tok);
void ops_norm_quant(xellm_fwd_ctx *f, const float *src, int ld, const float *w);          /* qa <- q8(rmsnorm(src)) */
void ops_quant(xellm_fwd_ctx *f, const float *src, int ld, int k);                       /* qa <- q8(src) */
void ops_postnorm_res_scale(xellm_fwd_ctx *f, const float *src, int ld, const float *w, float scale);
void ops_postnorm_res(xellm_fwd_ctx *f, const float *src, int ld, const float *w);       /* x += rmsnorm(src)*w */
void ops_mm(xellm_fwd_ctx *f, const mm_task *t, int nt);
int ops_ffn_gate_up_quant(xellm_fwd_ctx *f, const qmat *gate, const qmat *up, xellm_act act, block_q8 *out);
void ops_conv(xellm_fwd_ctx *f, const float *in, float *out);                            /* in: [n][3E], out: [n][E] */
void ops_split_q_gate(xellm_fwd_ctx *f, const float *src, float *dst, int ld_dst);
void ops_gdn_project(const float *xn, const float *aw, const float *bw, int E, int n,
                     float dt, float a, float *dec, float *bet, int stride, int batched);
void ops_gdn_prep_from_norm(xellm_fwd_ctx *f, const float *xn, int xn_stride, float *dec, float *bet);
void ops_gdn_prep_alpha_beta(xellm_fwd_ctx *f, float *dec, float *bet);
void ops_gdn_conv_silu_qk(xellm_fwd_ctx *f, float *qkv, float *conv_state);
void ops_gdn_step(xellm_fwd_ctx *f, const float *qkv, const float *dec, const float *bet, float *state, float *out);
void ops_gdn_norm_gate(xellm_fwd_ctx *f, const float *o, const float *z, float *dst);
void ops_qk_prep(xellm_fwd_ctx *f, float *q, float *k, const float *v);                  /* norm+rope, write cache */
void ops_attention(xellm_fwd_ctx *f, const float *q, const float *gate, float *out);
void ops_attention_ex(xellm_fwd_ctx *f, const float *q, const float *gate, int ld_gate, float *out);
void ops_act_mul_quant(xellm_fwd_ctx *f, const float *g, const float *u, int ld, xellm_act act);
void ops_silu_mul_quant(xellm_fwd_ctx *f, const float *g, const float *u, int ld);
void ops_head(xellm_fwd_ctx *f, float *logits);                                          /* last token of chunk */

/* Inkling2 / Inkling2-Loop operators */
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

/* Qwen4exp operators */
void ops_gdn_prep_beta_alpha_proj(xellm_fwd_ctx *f, const float *ba, float *dec, float *bet);
void ops_q4_hc_mix(xellm_fwd_ctx *f, const float *res_hc, const float *w_norm,
                   const qmat *w_di, const qmat *w_dn, const qmat *w_ij, const qmat *w_up,
                   float *mixed_out, float *inject_out, float *ws);
void ops_q4_hc_combine(xellm_fwd_ctx *f, float *res_hc, const float *block_out, const float *inject);
int  run_q4_hc_mix_gpu(xellm_fwd_ctx *f, const float *res_hc, const float *w_norm,
                       const qmat *w_di, const qmat *w_dn, const qmat *w_ij, const qmat *w_up,
                       float *mixed_out, void *ha_out, float *inject_out, float *ws);
void ops_q4_ple(xellm_fwd_ctx *f, const int32_t *tok, float *res_hc, float *ws);
int run_q4_gdn_gpu(xellm_fwd_ctx *f, const float *cur, float *block_out);
int run_q4_attn_dense_gpu(xellm_fwd_ctx *f, const float *cur, float *block_out, float *ws);
void ops_q4_qsa_update_kpool(xellm_fwd_ctx *f, int a, const float *idx_k);
void ops_q4_qsa_attention(xellm_fwd_ctx *f, const float *cur, const float *q, const float *gate,
                          float *out, float *ws);
void ops_q4_moe(xellm_fwd_ctx *f, const float *cur, float *out, float *ws);
int  ops_q4_moe_ex(xellm_fwd_ctx *f, const float *cur, float *out, float *ws, int ha_ready, int sync_out);
int  qwen4_moe_gpu(xellm_fwd_ctx *f, const float *cur, float *out, const int32_t *ids, const float *weights, int ha_ready);
int  qwen4_moe_gpu_tg(xellm_fwd_ctx *f, const float *cur, float *out, const int32_t *ids, const float *weights, int ha_ready);

#define FNV_BASIS 0xcbf29ce484222325ull
#define FNV_PRIME 0x100000001b3ull
#define XELLM_MAXK  32768

void   xellm_engine_ensure_batch(xellm_engine *e, int need);

size_t xellm_ink_buf_per_tok(const xellm_config *c);
int    xellm_ink_sconv_stride(const xellm_config *c);
size_t xellm_q4_buf_per_tok(const xellm_engine *e);
int        xellm_engine_want_kv_eb(const xellm_engine *e);
xellm_kv_fmt xellm_engine_want_kv_fmt(const xellm_engine *e);
size_t     xellm_session_kv_row_bytes(const xellm_session *s, int attn_idx, xellm_kv_fmt fmt);
int    xellm_session_reserve(xellm_session *s, int need);
void   xellm_gdn_verify_commit(xellm_session *s);
int    xellm_gdn_verify_ensure(xellm_session *s, int n);
size_t xellm_conv_state_bytes(const xellm_session *s);
size_t xellm_gdn_conv_bytes(const xellm_session *s);
size_t xellm_gdn_mat_bytes(const xellm_session *s);
size_t xellm_ple_conv_bytes(const xellm_session *s);

#endif
