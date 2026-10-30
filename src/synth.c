#include "synth.h"
#include "gguf.h"
#include "quant.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

synth_spec synth_spec_lfm3_1p7b(void) {
    synth_spec s = { 2048, 7680, 128000, 24, 16, 4, 128, 7, 1, 0.05f, 1 };
    return s;
}
synth_spec synth_spec_tiny(void) {
    synth_spec s = { 256, 512, 512, 6, 4, 2, 64, 7, 1, 0.05f, 1 };
    return s;
}
int synth_is_attn(int l) { return l >= 2 && l % 2 == 0; }

typedef struct { char name[96]; int type; int64_t ne0, ne1; uint64_t off; size_t bytes; } td_t;

static uint64_t rng_next(uint64_t *s) {
    uint64_t x = *s; x ^= x >> 12; x ^= x << 25; x ^= x >> 27; *s = x;
    return x * 0x2545F4914F6CDD1Dull;
}
static float rng_unit(uint64_t *s) { return (float)(rng_next(s) >> 40) / 16777216.0f - 0.5f; } /* [-0.5,0.5) */

static void w32(FILE *f, uint32_t v) { fwrite(&v, 4, 1, f); }
static void w64(FILE *f, uint64_t v) { fwrite(&v, 8, 1, f); }
static void wstr(FILE *f, const char *s) { w64(f, strlen(s)); fwrite(s, 1, strlen(s), f); }
static void pad_to(FILE *f, uint64_t align) {
    long p = ftell(f); static const char z[64] = { 0 };
    while ((uint64_t)p % align) { size_t k = align - (uint64_t)p % align; if (k > sizeof z) k = sizeof z; fwrite(z, 1, k, f); p += (long)k; }
}

/* writes one tensor's data: random blocks with sane magnitudes */
static void write_data(FILE *f, const td_t *t, uint64_t *rng, const synth_spec *sp) {
    const int64_t in = t->ne0, rows = t->ne1 ? t->ne1 : 1;
    if (t->type == GT_F32) {
        int is_norm = strstr(t->name, "norm") != NULL, is_rope = strstr(t->name, "rope_freqs") != NULL;
        float *v = malloc(sizeof(float) * (size_t)in);
        for (int64_t r = 0; r < rows; r++) {
            for (int64_t i = 0; i < in; i++)
                v[i] = is_rope ? 1.0f : is_norm ? 1.0f + 0.04f * rng_unit(rng) : rng_unit(rng) * 0.7f;
            fwrite(v, sizeof(float), (size_t)in, f);
        }
        free(v);
    } else if (t->type == GT_Q4_0) {
        const int nb = (int)(in / QK);
        block_q4_0 *b = malloc(sizeof(block_q4_0) * (size_t)nb);
        const float d = 1.0f / (4.6f * sqrtf((float)in));       /* weight std ~ 1/sqrt(in) */
        for (int64_t r = 0; r < rows; r++) {
            for (int i = 0; i < nb; i++) {
                b[i].d = lf_f32_to_f16(d * (0.75f + 0.5f * (rng_unit(rng) + 0.5f)));
                for (int j = 0; j < 16; j += 8) { uint64_t x = rng_next(rng); memcpy(&b[i].qs[j], &x, 8); }
            }
            fwrite(b, sizeof(block_q4_0), (size_t)nb, f);
        }
        free(b);
    } else if (t->type == GT_Q6_K) {
        const int nb = (int)(in / 256);
        block_q6_K *b = malloc(sizeof(block_q6_K) * (size_t)nb);
        const float d = sp->emb_std / 92.0f;                     /* std(q-32)~18.5, std(sc)~5 */
        for (int64_t r = 0; r < rows; r++) {
            for (int i = 0; i < nb; i++) {
                for (int j = 0; j < 128; j += 8) { uint64_t x = rng_next(rng); memcpy(&b[i].ql[j], &x, 8); }
                for (int j = 0; j < 64; j += 8) { uint64_t x = rng_next(rng); memcpy(&b[i].qh[j], &x, 8); }
                for (int j = 0; j < 16; j++) b[i].sc[j] = (int8_t)((int)(rng_next(rng) % 17) - 8);
                b[i].d = lf_f32_to_f16(d);
            }
            fwrite(b, sizeof(block_q6_K), (size_t)nb, f);
        }
        free(b);
    }
}

int synth_write(const char *path, const synth_spec *sp, char *err, size_t cap) {
    const int E = sp->n_embd, FF = sp->n_ff, H = sp->n_head, KV = sp->n_kv_head, D = sp->head_dim, K = sp->conv_k;
    const int maxt = 16 * sp->n_layer + 8;
    td_t *T = calloc((size_t)maxt, sizeof *T); int n = 0;
#define ADD(fmt, l, ty, a, b) do { snprintf(T[n].name, sizeof T[n].name, fmt, l); T[n].type = (ty); T[n].ne0 = (a); T[n].ne1 = (b); n++; } while (0)
#define ADDN(nm, ty, a, b) do { snprintf(T[n].name, sizeof T[n].name, "%s", nm); T[n].type = (ty); T[n].ne0 = (a); T[n].ne1 = (b); n++; } while (0)
    ADDN("token_embd.weight", GT_Q6_K, E, sp->n_vocab);
    for (int l = 0; l < sp->n_layer; l++) {
        char nm[96];
#define LT(suffix, ty, a, b) do { snprintf(nm, sizeof nm, "blk.%d." suffix, l); ADDN(nm, ty, a, b); } while (0)
        if (synth_is_attn(l)) {
            LT("attn_gate.weight", GT_Q4_0, E, H);
            LT("attn_k.weight", GT_Q4_0, E, (int64_t)KV * D);
            LT("attn_k_norm.weight", GT_F32, D, 0);
        }
        LT("attn_norm.weight", GT_F32, E, 0);
        if (synth_is_attn(l)) {
            LT("attn_q.weight", GT_Q4_0, E, (int64_t)H * D);
            LT("attn_q_norm.weight", GT_F32, D, 0);
            LT("attn_v.weight", GT_Q4_0, E, (int64_t)KV * D);
        }
        LT("ffn_down.weight", GT_Q4_0, FF, E);
        LT("ffn_gate.weight", GT_Q4_0, E, FF);
        LT("ffn_norm.weight", GT_F32, E, 0);
        LT("ffn_up.weight", GT_Q4_0, E, FF);
        LT("post_attention_norm.weight", GT_F32, E, 0);
        LT("post_ffw_norm.weight", GT_F32, E, 0);
        if (synth_is_attn(l)) LT("attn_output.weight", GT_Q4_0, (int64_t)H * D, E);
        else {
            LT("shortconv.conv.weight", GT_F32, K, E);
            LT("shortconv.in_proj.weight", GT_Q4_0, E, 3 * (int64_t)E);
            LT("shortconv.out_proj.weight", GT_Q4_0, E, E);
        }
    }
    ADDN("rope_freqs.weight", GT_F32, D / 2, 0);
    ADDN("output_norm.weight", GT_F32, E, 0);

    uint64_t off = 0;
    for (int i = 0; i < n; i++) {
        T[i].bytes = gguf_row_bytes(T[i].type, T[i].ne0) * (size_t)(T[i].ne1 ? T[i].ne1 : 1);
        T[i].off = off; off += (T[i].bytes + 31) / 32 * 32;
    }
    FILE *f = fopen(path, "wb");
    if (!f) { snprintf(err, cap, "cannot create %s", path); free(T); return 1; }
    fwrite("GGUF", 1, 4, f); w32(f, 3); w64(f, (uint64_t)n);
    int nkv = sp->with_metadata ? 5 : 2;
    w64(f, (uint64_t)nkv);
    wstr(f, "general.architecture"); w32(f, GV_STR); wstr(f, "lfm3");
    wstr(f, "tokenizer.ggml.tokens"); w32(f, GV_ARR); w32(f, GV_STR); w64(f, 100);
    for (int i = 0; i < 100; i++) { char t[16]; snprintf(t, sizeof t, "tok%d", i); wstr(f, t); }
    if (sp->with_metadata) {
        wstr(f, "lfm3.attention.layer_norm_rms_epsilon"); w32(f, GV_F32); { float v = 1e-5f; fwrite(&v, 4, 1, f); }
        wstr(f, "lfm3.rope.freq_base"); w32(f, GV_F32); { float v = 1000000.0f; fwrite(&v, 4, 1, f); }
        wstr(f, "lfm3.attention.sliding_window"); w32(f, GV_U32); w32(f, 256);
    }
    for (int i = 0; i < n; i++) {
        wstr(f, T[i].name);
        int nd = T[i].ne1 ? 2 : 1;
        w32(f, (uint32_t)nd); w64(f, (uint64_t)T[i].ne0);
        if (nd == 2) w64(f, (uint64_t)T[i].ne1);
        w32(f, (uint32_t)T[i].type); w64(f, T[i].off);
    }
    pad_to(f, 32);
    uint64_t rng = 0x1234567ull * (sp->seed | 1) + 88172645463325252ull;
    for (int i = 0; i < n; i++) {
        write_data(f, &T[i], &rng, sp);
        pad_to(f, 32);
    }
    int bad = ferror(f); if (fclose(f)) bad = 1;
    free(T);
    if (bad) { snprintf(err, cap, "write error"); return 1; }
    return 0;
}
