/* GPT-2 byte-level BPE tokenizer with lfm2/llama3 pre-tokenization and special-token splitting. */
#ifndef XELLM_TOK_H
#define XELLM_TOK_H
#include "gguf.h"
#include <stddef.h>
#include <stdint.h>

typedef struct xellm_tok xellm_tok;

/* Loads tokenizer metadata (tokens, merges, token_type, bos/eos) from g.
 * Returns NULL if the GGUF has no BPE vocabulary. */
xellm_tok *xellm_tok_new(const gguf_file *g);
void     xellm_tok_free(xellm_tok *t);

int32_t xellm_tok_bos(const xellm_tok *t);
int32_t xellm_tok_eos(const xellm_tok *t);
int32_t xellm_tok_im_start(const xellm_tok *t);
int32_t xellm_tok_im_end(const xellm_tok *t);
int32_t xellm_tok_eot(const xellm_tok *t);
int     xellm_tok_add_bos(const xellm_tok *t);
int     xellm_tok_is_eos(const xellm_tok *t, int32_t id);
int     xellm_tok_is_special(const xellm_tok *t, int32_t id);

/* Encodes UTF-8 text (length len, or <0 for strlen) into out[0..cap).
 * If parse_special != 0, control/special tokens like <|im_start|> or <think> are matched literally.
 * Returns total tokens produced (if > cap, only cap are written), or -1 on error. */
int xellm_tok_encode(const xellm_tok *t, const char *text, int len, int parse_special, int32_t *out, int cap);

/* Decodes a single token id into raw UTF-8 bytes in out[0..cap) (NUL-terminated if cap > 0).
 * If skip_special != 0, control tokens (token_type == 3) produce 0 bytes.
 * Returns number of bytes decoded (excluding NUL), or -1 on invalid id. */
int xellm_tok_decode(const xellm_tok *t, int32_t id, int skip_special, char *out, int cap);

#endif
