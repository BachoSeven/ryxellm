/* Synthetic GGUF writer: random weights with the exact LFM3-1.7B-QAD-Q4_0 tensor layout
 * (names, shapes, types). For tests and benchmarks only; output quality is meaningless. */
#ifndef XELLM_SYNTH_H
#define XELLM_SYNTH_H
#include <stddef.h>
#include <stdint.h>

typedef struct {
    int n_embd, n_ff, n_vocab, n_layer, n_head, n_kv_head, head_dim, conv_k;
    uint32_t seed;
    float emb_std;       /* approx std of dequantized embedding values */
    int with_metadata;   /* write eps / rope base / sliding window keys */
} synth_spec;

synth_spec synth_spec_lfm3_1p7b(void);   /* 24 layers, 2048/7680, vocab 128000 */
synth_spec synth_spec_tiny(void);        /* 6 layers, 256/512, vocab 512: fast tests */
/* attention layers are 2,4,6,... (as in the real model), all others are conv layers */
int synth_is_attn(int layer);
int synth_write(const char *path, const synth_spec *sp, char *err, size_t cap);
int synth_write_inkling2(const char *path, uint32_t seed, int looped, char *err, size_t cap);
int synth_write_qwen4exp(const char *path, uint32_t seed, int indexer_top_k, char *err, size_t cap);
#endif
