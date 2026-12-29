/* AMD iGPU backend for Hadamard-folded ternary Qwen3.5 models (Ternary Bonsai): plain C interface.
 * The whole backend is src/amd/amd.hip.cpp. It reads the weights in place from the mapped GGUF. */
#ifndef XELLM_AMD_H
#define XELLM_AMD_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct { const void *w; int in, out; } amd_mat;
typedef struct {
    int attn;                                   /* 1 = softmax attention, 0 = gated delta net */
    const float *norm, *ffn_norm;
    amd_mat gate, up, down;
    amd_mat qkv, z, out;                        /* gated delta net */
    const float *alpha, *beta, *dt, *a, *onorm, *conv;
    amd_mat q, k, v, o;                         /* attention */
    const float *qnorm, *knorm;
} amd_layer;

#define AMD_MAX_LAYERS 65
typedef struct {
    int n_embd, n_ff, n_vocab, n_layer, n_head, n_kv_head, head_dim, rope_dim;
    int k_heads, v_heads, d_state, conv_k, had_block;
    float rope_base, eps;
    const void *embd;                           /* PTQ1_0 rows, Hadamard-latent */
    amd_mat head;
    const float *out_norm;
    int mtp;                                    /* 1 = layer[n_layer] is a Q4_0 draft layer without Hadamard folding */
    amd_mat mtp_proj; const float *mtp_enorm, *mtp_hnorm, *mtp_norm;
    amd_layer layer[AMD_MAX_LAYERS];
    const int8_t *sign_embd, *sign_inner, *sign_ff;   /* +1/-1 for widths n_embd, v_heads*d_state, n_ff */
    const void *map; size_t map_len;            /* mapping that holds every weight pointer above */
} amd_model;

typedef struct amd_engine amd_engine;
typedef struct amd_state amd_state;

/* Returns NULL and fills err when the model or the machine is not supported. */
amd_engine *amd_open(const amd_model *m, int max_batch, char *err, size_t cap);
void        amd_close(amd_engine *e);
int         amd_max_batch(const amd_engine *e);

amd_state  *amd_state_new(amd_engine *e, int ctx);
void        amd_state_free(amd_state *s);
void        amd_state_reset(amd_state *s);
int         amd_state_pos(const amd_state *s);

/* Feeds n tokens (any count) and computes the logits of the last n_logits. They are copied to logits, or, with
 * logits == NULL and at most 16 rows, stay in the engine (amd_logits) until the next call.
 * After a pass of at most AMD_MAX_PEND tokens, amd_rollback can take back up to amd_undoable() tokens
 * (speculative decoding). Both return 0, or -1 on failure. */
#define AMD_MAX_PEND 8
int amd_forward(amd_engine *e, amd_state *s, const int32_t *tok, int n, float *logits, int n_logits);
const float *amd_logits(const amd_engine *e);
int amd_undoable(const amd_state *s);
int amd_rollback(amd_state *s, int pos);

/* Drafts up to k tokens that may follow `next`, the token that was just chosen and will be fed next. Only the
 * first `vocab` tokens are considered (0 = all). Stops early when the draft's probability falls below p_min. */
int amd_draft(amd_engine *e, amd_state *s, int32_t next, int k, int vocab, float p_min, int32_t *out, float *prob);

#ifdef __cplusplus
}
#endif
#endif
