/* AMD iGPU backend as the core sees it. The HIP engine itself is a shared library (libxellm_amd.so next to the
 * program, or $XELLM_AMD_LIB) that is loaded when a model needs it, so xellm neither links nor requires ROCm. */
#ifndef XELLM_AMD_BACKEND_H
#define XELLM_AMD_BACKEND_H
#include "gguf.h"
#include <stddef.h>
#include <stdint.h>

typedef struct xellm_amd_engine xellm_amd_engine;
typedef struct xellm_amd_session xellm_amd_session;

/* 1 if only this backend can run the file: Qwen4 with T-Qwen4 weights (ternary, 5-, 27- and 81-level formats) */
int xellm_amd_only(const gguf_file *g);

/* Checks the file and loads the weights: all of them, or as many experts as fit with 2 GB of memory left free.
 * g must stay open. Returns NULL and fills err on failure. */
xellm_amd_engine *xellm_amd_open(const gguf_file *g, int max_batch, void (*progress)(void *arg, size_t done, size_t total),
                                 void *arg, char *err, size_t cap);
void xellm_amd_close(xellm_amd_engine *e);

xellm_amd_session *xellm_amd_session_new(xellm_amd_engine *e, int ctx);
void   xellm_amd_session_free(xellm_amd_session *s);
void   xellm_amd_session_reset(xellm_amd_session *s);
size_t xellm_amd_session_bytes(const xellm_amd_session *s);
/* Feeds n tokens and writes the logits of the last n_logits, [n_logits][n_vocab]. 0, or -1 on failure. */
int xellm_amd_forward(xellm_amd_session *s, const int32_t *tok, int n, float *logits, int n_logits);
/* Guesses up to k tokens that follow next, the token that will be fed next. Returns their number. */
int xellm_amd_draft(xellm_amd_session *s, int32_t next, int k, float p_min, int32_t *out);
/* Returns to an earlier position. The last 8 tokens can be taken back directly; further back the state is rebuilt from
 * the closest mark before pos (or from nothing) by reading the tokens in between again. 0, or -1 on failure. */
int xellm_amd_rewind(xellm_amd_session *s, int pos);
/* Saves the state at the current position, so that a later rewind to it or past it is fast. Four marks are kept: the
 * earliest and the latest three. */
void xellm_amd_mark(xellm_amd_session *s);

#endif
