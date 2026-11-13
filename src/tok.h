/* GPT-2 byte-level BPE tokenizer with lfm2/llama3 pre-tokenization and special-token splitting. */
#ifndef LFMX_TOK_H
#define LFMX_TOK_H
#include "gguf.h"
#include <stddef.h>
#include <stdint.h>

typedef struct lfm_tok lfm_tok;

/* Loads tokenizer metadata (tokens, merges, token_type, bos/eos) from g.
 * Returns NULL if the GGUF has no BPE vocabulary. */
lfm_tok *lfm_tok_new(const gguf_file *g);
void     lfm_tok_free(lfm_tok *t);

int32_t lfm_tok_bos(const lfm_tok *t);
int32_t lfm_tok_eos(const lfm_tok *t);
int32_t lfm_tok_im_start(const lfm_tok *t);
int32_t lfm_tok_im_end(const lfm_tok *t);
int32_t lfm_tok_eot(const lfm_tok *t);
int     lfm_tok_add_bos(const lfm_tok *t);
int     lfm_tok_is_eos(const lfm_tok *t, int32_t id);
int     lfm_tok_is_special(const lfm_tok *t, int32_t id);

/* Encodes UTF-8 text (length len, or <0 for strlen) into out[0..cap).
 * If parse_special != 0, control/special tokens like <|im_start|> or <think> are matched literally.
 * Returns total tokens produced (if > cap, only cap are written), or -1 on error. */
int lfm_tok_encode(const lfm_tok *t, const char *text, int len, int parse_special, int32_t *out, int cap);

/* Decodes a single token id into raw UTF-8 bytes in out[0..cap) (NUL-terminated if cap > 0).
 * If skip_special != 0, control tokens (token_type == 3) produce 0 bytes.
 * Returns number of bytes decoded (excluding NUL), or -1 on invalid id. */
int lfm_tok_decode(const lfm_tok *t, int32_t id, int skip_special, char *out, int cap);

#endif
