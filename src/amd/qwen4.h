/* AMD iGPU backend for Qwen4-35B-A3B with ternary, 5-, 27- and 81-level weights (T-Qwen4): plain C interface.
 * The backend is src/amd/qwen4.hip.cpp (and amd_common.hip.h). It reads the weights in place from the mapped GGUF. */
#ifndef XELLM_AMD_QWEN4_H
#define XELLM_AMD_QWEN4_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

enum { Q4_Q8_0 = 8, Q4_P5_1 = 64, Q4_U27_1 = 66, Q4_T3_2 = 67, Q4_U81_1 = 68 };     /* GGUF type numbers */
typedef struct { const void *w; int in, out, type; } q4_mat;                       /* out = rows (for experts: of one expert) */
typedef struct { const float *norm; q4_mat down_inject, up; } q4_mixer;             /* mixer of the residual streams */
#define Q4_EXPERTS 256
typedef struct {
    int attn;                                   /* 1 = softmax attention, 0 = gated delta net */
    q4_mixer mix[2];                            /* before the token mixer, before the experts */
    q4_mat qkvz, beta_alpha, out;               /* gated delta net */
    const float *dt, *a, *onorm, *conv;
    q4_mat q, k, v, o, idx_q, idx_k;            /* attention, and the indexer that picks blocks of the cache */
    const float *qnorm, *knorm, *idx_qnorm, *idx_knorm;
    const void *router; int router_f16;         /* [256][2048] */
    const float *shared_gate;
    q4_mat gate[Q4_EXPERTS + 1], up[Q4_EXPERTS + 1], down[Q4_EXPERTS + 1];      /* the last one is the shared expert */
} q4_layer;

#define Q4_MAX_LAYERS 41
typedef struct {
    int n_vocab, n_layer; float rope_base, eps;
    q4_mat embd, head_hi, head_lo; const int32_t *head_row;     /* row of each token in [hi | lo] */
    q4_mixer head_mix;                                          /* .down_inject has no inject rows */
    int ple_layer, eos; q4_mat ple_key, ple_value; const float *ple_norm_key, *ple_norm_query, *ple_norm_conv; const uint16_t *ple_conv;   /* BF16 [8192][4] */
    uint64_t ple_mult[3]; int64_t ple_vocab[16], ple_offset[16]; int table_fd; uint64_t table_off;      /* IQ4_NL rows of 128, read with pread */
    int mtp; q4_mat mtp_proj; const float *mtp_enorm, *mtp_hnorm; q4_mixer mtp_mix;      /* draft layer: layer[n_layer]; its weights are not folded */
    q4_layer layer[Q4_MAX_LAYERS];
    const int8_t *sign256, *sign512, *sign2048, *sign4096;
    const void *map; size_t map_len; int map_fd;                /* mapping that holds every pointer above, and its file (or -1) */
} q4_model;

typedef struct q4_engine q4_engine;
typedef struct q4_state q4_state;
/* pin = 1: the whole file is mapped for the GPU. pin = 0: every layer is copied when it is needed (slow; for tests with
 * little free memory). pin = -1: weights are copied when first used, as many as fit with 2 GB of memory left free. */
q4_engine *q4_open(const q4_model *m, int max_batch, int pin, char *err, size_t cap);
/* With pin = -1: loads what fits now; returns the share of the experts. progress (may be NULL) gets the count of experts. */
double     q4_preload(q4_engine *e, void (*progress)(void *arg, size_t done, size_t total), void *arg);
void       q4_close(q4_engine *e);
/* ctx = most tokens; the memory for them grows with the text. draft = 1: also runs the draft layer (q4_draft). */
q4_state  *q4_state_new(q4_engine *e, int ctx, int draft);
void       q4_state_free(q4_state *s);
void       q4_state_reset(q4_state *s);
int        q4_state_pos(const q4_state *s);
/* Feeds n tokens and computes the logits of the last n_logits into logits; with logits = NULL, for up to 8 of them,
 * they stay in the engine (q4_logits, [n_logits][n_vocab]) until the next call. 0, or -1 on failure. */
int        q4_forward(q4_engine *e, q4_state *s, const int32_t *tok, int n, float *logits, int n_logits);
const float *q4_logits(const q4_engine *e);
/* Guesses up to k tokens after next (the token that will be fed next). Stops before a guess with a probability under
 * p_min. Returns the number of guesses; prob may be NULL. */
int        q4_draft(q4_engine *e, q4_state *s, int32_t next, int k, float p_min, int32_t *out, float *prob);
/* Takes back tokens so that pos remain. Only the last q4_undoable() tokens can be taken back. 0, or -1. */
int        q4_undoable(const q4_state *s);
int        q4_rollback(q4_state *s, int pos);
/* Saves the state so that it can return here from any later position, as long as no token before it is replaced.
 * The copy takes q4_save_bytes() (about 62 MB); the attention caches stay in the state. 0, or -1. */
size_t     q4_save_bytes(q4_state *s);
int        q4_save(q4_state *s, void *to);
int        q4_restore(q4_state *s, const void *from);
size_t     q4_state_bytes(const q4_state *s);
/* Call before allocating memory elsewhere: with pin = -1, gives up idle experts until bytes fit and 2 GB stay free. */
void       q4_reserve(q4_engine *e, size_t bytes);
/* Experts read from disk after the preload, the seconds that took, and the seconds spent on n-gram table rows. */
void       q4_reads(const q4_engine *e, long *experts, double *expert_s, double *ngram_s);

/* How often each expert was chosen: copies the counts to hits, or takes them from there (set, before q4_preload, which
 * then loads the most used ones first). Returns how many counts there are; hits may be NULL. */
int        q4_usage(q4_engine *e, uint32_t *hits, int set);

/* The engine as a shared library (built by the Makefile, loaded by backend.c): the only symbol it needs is q4_get_api. */
#define Q4_API_VERSION 1
typedef struct {
    int version;
    q4_engine *(*open)(const q4_model *m, int max_batch, int pin, char *err, size_t cap);
    double (*preload)(q4_engine *e, void (*progress)(void *arg, size_t done, size_t total), void *arg);
    void (*close)(q4_engine *e);
    q4_state *(*state_new)(q4_engine *e, int ctx, int draft);
    void (*state_free)(q4_state *s);
    void (*state_reset)(q4_state *s);
    int (*forward)(q4_engine *e, q4_state *s, const int32_t *tok, int n, float *logits, int n_logits);
    int (*draft)(q4_engine *e, q4_state *s, int32_t next, int k, float p_min, int32_t *out, float *prob);
    int (*rollback)(q4_state *s, int pos);
    size_t (*save_bytes)(q4_state *s);
    int (*save)(q4_state *s, void *to);
    int (*restore)(q4_state *s, const void *from);
    size_t (*state_bytes)(const q4_state *s);
    void (*reserve)(q4_engine *e, size_t bytes);
    void (*reads)(const q4_engine *e, long *experts, double *expert_s, double *ngram_s);
    int (*usage)(q4_engine *e, uint32_t *hits, int set);
} q4_api;
const q4_api *q4_get_api(void);

#ifdef __cplusplus
}
#endif
#endif
