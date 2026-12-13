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

typedef struct { char name[96]; int type; int64_t ne0, ne1, ne2; uint64_t off; size_t bytes; } synth_tensor_desc;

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
static void write_data(FILE *f, const synth_tensor_desc *t, uint64_t *rng, float emb_std) {
    const int64_t in = t->ne0, rows = (t->ne1 ? t->ne1 : 1) * (t->ne2 ? t->ne2 : 1);
    if (t->type == GT_F32) {
        int is_norm = strstr(t->name, "norm") != NULL || strstr(t->name, "clip") != NULL;
        int is_rope = strstr(t->name, "rope_freqs") != NULL;
        int is_ssma = strcmp(t->name + strlen(t->name) - (strlen(t->name) >= 5 ? 5 : 0), "ssm_a") == 0;
        float *v = malloc(sizeof(float) * (size_t)in);
        for (int64_t r = 0; r < rows; r++) {
            for (int64_t i = 0; i < in; i++)
                v[i] = is_rope ? 1.0f : is_norm ? 1.0f + 0.04f * rng_unit(rng) :
                       is_ssma ? (-0.2f - 0.5f * (rng_unit(rng) + 0.5f)) : rng_unit(rng) * 0.7f;
            fwrite(v, sizeof(float), (size_t)in, f);
        }
        free(v);
    } else if (t->type == GT_F16 || t->type == GT_BF16) {
        uint16_t *v = malloc(sizeof(uint16_t) * (size_t)in);
        const float scale = t->type == GT_F16 ? 0.3f : 1.0f / sqrtf((float)in);
        for (int64_t r = 0; r < rows; r++) {
            for (int64_t i = 0; i < in; i++) {
                float val = rng_unit(rng) * scale;
                if (t->type == GT_F16) {
                    v[i] = lf_f32_to_f16(val);
                } else {
                    uint32_t u; memcpy(&u, &val, 4);
                    v[i] = (uint16_t)(u >> 16);
                }
            }
            fwrite(v, sizeof(uint16_t), (size_t)in, f);
        }
        free(v);
    } else if (t->type == GT_Q4_K || t->type == GT_Q5_K || t->type == GT_IQ4_XS) {
        const size_t rb = gguf_row_bytes(t->type, in);
        uint8_t *row = malloc(rb);
        const uint16_t d16 = lf_f32_to_f16(1.0f / (32.0f * sqrtf((float)in)));
        for (int64_t r = 0; r < rows; r++) {
            for (size_t b = 0; b + 8 <= rb; b += 8) { uint64_t x = rng_next(rng); memcpy(row + b, &x, 8); }
            for (size_t b = (rb & ~7u); b < rb; b++) row[b] = (uint8_t)rng_next(rng);
            const size_t bsz = t->type == GT_Q4_K ? sizeof(block_q4_K) : t->type == GT_Q5_K ? sizeof(block_q5_K) : sizeof(block_iq4_xs);
            for (size_t off = 0; off + bsz <= rb; off += bsz) {
                memcpy(row + off, &d16, 2);
                if (t->type != GT_IQ4_XS) { uint16_t dmin = 0; memcpy(row + off + 2, &dmin, 2); }
            }
            fwrite(row, 1, rb, f);
        }
        free(row);
    } else if (t->type == GT_Q4_0 || t->type == GT_IQ4_NL) {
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
    } else if (t->type == GT_Q8_0) {
        const int nb = (int)(in / QK);
        block_q8_0 *b = malloc(sizeof(block_q8_0) * (size_t)nb);
        const float d = 1.0f / (64.0f * sqrtf((float)in));
        for (int64_t r = 0; r < rows; r++) {
            for (int i = 0; i < nb; i++) {
                b[i].d = lf_f32_to_f16(d * (0.75f + 0.5f * (rng_unit(rng) + 0.5f)));
                for (int j = 0; j < QK; j++) b[i].qs[j] = (int8_t)((int)(rng_next(rng) % 127) - 63);
            }
            fwrite(b, sizeof(block_q8_0), (size_t)nb, f);
        }
        free(b);
    } else if (t->type == GT_Q6_K) {
        const int nb = (int)(in / 256);
        block_q6_K *b = malloc(sizeof(block_q6_K) * (size_t)nb);
        const float d = emb_std / 92.0f;                     /* std(q-32)~18.5, std(sc)~5 */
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
    synth_tensor_desc *T = calloc((size_t)maxt, sizeof *T); int n = 0;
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
        write_data(f, &T[i], &rng, sp->emb_std);
        pad_to(f, 32);
    }
    int bad = ferror(f); if (fclose(f)) bad = 1;
    free(T);
    if (bad) { snprintf(err, cap, "write error"); return 1; }
    return 0;
}

int synth_write_inkling2(const char *path, uint32_t seed, int looped, char *err, size_t cap) {
    const int E = 128, V_pad = 64, V_unpad = 60, n_phys = 6;
    const int H = 4, KV = 2, D = 128, K = 4, n_rel = 8, n_ext = 16, n_swa = 8;
    const int n_exp = 8, n_exp_used = 2, n_ff_exp = 128, blk_sz = 2;
    const int loop_start = 2, loop_end = 4, loop_count = 3, gate_rank = 16;
    const int n_slot = looped ? (n_phys + (loop_count - 1) * (loop_end - loop_start)) : n_phys;
    const char *arch = looped ? "inkling2_loop" : "inkling2";

    const int maxt = 40 * n_phys + 16;
    synth_tensor_desc *T = calloc((size_t)maxt, sizeof *T);
    int n = 0;
#define IADDN(nm, ty, a, b, c) do { snprintf(T[n].name, sizeof T[n].name, "%s", nm); T[n].type = (ty); T[n].ne0 = (a); T[n].ne1 = (b); T[n].ne2 = (c); n++; } while (0)
    IADDN("token_embd.weight", GT_Q8_0, E, V_pad, 0);
    IADDN("token_embd_norm.weight", GT_F32, E, 0, 0);
    IADDN("output.weight", GT_Q8_0, E, V_pad, 0);
    IADDN("output_norm.weight", GT_F32, E, 0, 0);
    IADDN("output_res_query.weight", GT_F32, E, 0, 0);

    for (int l = 0; l < n_phys; l++) {
        char nm[96];
        int is_swa = (l % 2 == 0);
        int ext = is_swa ? n_swa : n_ext;
        int exps_ty = (l % 2 == 0) ? GT_IQ4_NL : GT_Q8_0;
#define ILT(suffix, ty, a, b, c) do { snprintf(nm, sizeof nm, "blk.%d." suffix, l); IADDN(nm, ty, a, b, c); } while (0)
        ILT("attn_q.weight", GT_Q8_0, E, H * D, 0);
        ILT("attn_k.weight", GT_Q8_0, E, KV * D, 0);
        ILT("attn_v.weight", GT_Q8_0, E, KV * D, 0);
        ILT("attn_output.weight", GT_Q8_0, H * D, E, 0);
        ILT("attn_gate.weight", GT_Q8_0, E, H * D, 0);
        ILT("attn_q_clip.weight", GT_F32, D, H, 0);
        ILT("attn_sink_proj.weight", GT_Q8_0, E, H, 0);
        ILT("attn_rel.weight", GT_Q8_0, E, n_rel * H, 0);
        ILT("attn_rel_bias.weight", GT_F32, n_rel, ext, 0);
        ILT("attn_rel_clip.weight", GT_F32, n_rel, H, 0);
        ILT("attn_k_conv.weight", GT_F32, K, KV * D, 0);
        ILT("attn_v_conv.weight", GT_F32, K, KV * D, 0);
        ILT("attn_post_conv.weight", GT_F32, K, E, 0);
        ILT("ffn_post_conv.weight", GT_F32, K, E, 0);
        if (is_swa) {
            ILT("attn_norm.weight", GT_F32, E, 0, 0);
        } else {
            ILT("attn_q_inp_norm.weight", GT_F32, E, 0, 0);
            ILT("attn_k_inp_norm.weight", GT_F32, E, 0, 0);
            ILT("attn_v_inp_norm.weight", GT_F32, E, 0, 0);
            ILT("attn_k_conv_proj.weight", GT_Q8_0, E, K * KV, 0);
            ILT("attn_v_conv_proj.weight", GT_Q8_0, E, K * KV, 0);
        }
        if (l > 0) ILT("attn_res_query.weight", GT_F32, E, is_swa ? 0 : 3, 0);
        ILT("ffn_res_query.weight", GT_F32, E, 0, 0);
        ILT("ffn_norm.weight", GT_F32, E, 0, 0);
        ILT("ffn_gate_inp.weight", GT_F32, E, n_exp, 0);
        ILT("exp_probs_b.bias", GT_F32, n_exp, 0, 0);
        ILT("ffn_gate_up_exps.weight", exps_ty, E, 2 * n_ff_exp, n_exp);
        ILT("ffn_down_exps.weight", exps_ty, n_ff_exp, E, n_exp);
        if (looped && l >= loop_start && l < loop_end) {
            ILT("loop_msg_query.weight", GT_F32, E, 4, 0);
            ILT("loop_q_ctrl_down.weight", GT_F32, 2 * E, gate_rank, 0);
            ILT("loop_q_ctrl_gain.weight", GT_F32, gate_rank, E, 0);
            ILT("loop_q_ctrl_forget.weight", GT_F32, gate_rank, E, 0);
            ILT("loop_k_ctrl_down.weight", GT_F32, 2 * E, gate_rank, 0);
            ILT("loop_k_ctrl_gain.weight", GT_F32, gate_rank, E, 0);
            ILT("loop_k_ctrl_forget.weight", GT_F32, gate_rank, E, 0);
            ILT("loop_v_ctrl_down.weight", GT_F32, 2 * E, gate_rank, 0);
            ILT("loop_v_ctrl_gain.weight", GT_F32, gate_rank, E, 0);
            ILT("loop_v_ctrl_forget.weight", GT_F32, gate_rank, E, 0);
            ILT("loop_ffn_ctrl_down.weight", GT_F32, 2 * E, gate_rank, 0);
            ILT("loop_ffn_ctrl_gain.weight", GT_F32, gate_rank, E, 0);
            ILT("loop_ffn_ctrl_forget.weight", GT_F32, gate_rank, E, 0);
        }
#undef ILT
    }
#undef IADDN

    uint64_t off = 0;
    for (int i = 0; i < n; i++) {
        T[i].bytes = gguf_row_bytes(T[i].type, T[i].ne0) *
                     (size_t)(T[i].ne1 ? T[i].ne1 : 1) *
                     (size_t)(T[i].ne2 ? T[i].ne2 : 1);
        T[i].off = off; off += (T[i].bytes + 31) / 32 * 32;
    }

    FILE *f = fopen(path, "wb");
    if (!f) { snprintf(err, cap, "cannot create %s", path); free(T); return 1; }
    fwrite("GGUF", 1, 4, f); w32(f, 3); w64(f, (uint64_t)n);
    int nkv = looped ? 30 : 26;
    w64(f, (uint64_t)nkv);

    char key[160];
#define KV_U32(k, val) do { snprintf(key, sizeof key, "%s.%s", arch, k); wstr(f, key); w32(f, GV_U32); w32(f, (uint32_t)(val)); } while (0)
#define KV_F32(k, val) do { snprintf(key, sizeof key, "%s.%s", arch, k); wstr(f, key); w32(f, GV_F32); { float _v = (val); fwrite(&_v, 4, 1, f); } } while (0)
    wstr(f, "general.architecture"); w32(f, GV_STR); wstr(f, arch);
    wstr(f, "tokenizer.ggml.tokens"); w32(f, GV_ARR); w32(f, GV_STR); w64(f, V_unpad);
    for (int i = 0; i < V_unpad; i++) { char t[16]; snprintf(t, sizeof t, "t%d", i); wstr(f, t); }
    KV_U32("context_length", 128);
    KV_U32("vocab_size", V_pad);
    KV_U32("vocab_size_unpadded", V_unpad);
    KV_F32("attention.layer_norm_rms_epsilon", 1e-6f);
    KV_F32("final_logit_softcapping", 30.0f);
    KV_U32("attention.head_count", H);
    KV_U32("attention.key_length", D);
    KV_U32("attention.sliding_window", n_swa);
    snprintf(key, sizeof key, "%s.attention.sliding_window_pattern", arch);
    wstr(f, key); w32(f, GV_ARR); w32(f, GV_I32); w64(f, n_slot);
    for (int i = 0; i < n_slot; i++) { int p = i < n_phys ? i : loop_start + (i - n_phys) % (loop_end - loop_start); w32(f, (uint32_t)(p % 2 == 0)); }
    snprintf(key, sizeof key, "%s.attention.head_count_kv", arch);
    wstr(f, key); w32(f, GV_ARR); w32(f, GV_I32); w64(f, n_slot);
    for (int i = 0; i < n_slot; i++) w32(f, KV);
    KV_U32("expert_count", n_exp);
    KV_U32("expert_used_count", n_exp_used);
    KV_U32("expert_feed_forward_length", n_ff_exp);
    KV_F32("expert_weights_scale", 2.0f);
    KV_F32("activation.situ_beta", 4.0f);
    KV_F32("activation.situ_linear_beta", 25.0f);
    KV_U32("attn_res.block_size", blk_sz);
    KV_U32("shortconv.l_cache", K);
    KV_U32("attention.relative_length", n_rel);
    KV_U32("attention.relative_extent", n_ext);
    KV_F32("attention.qk_clip", 25.0f);
    KV_F32("attention.relative_clip", 25.0f);
    KV_U32("attention.log_scale_floor", 4);
    KV_F32("attention.log_scale_alpha", 0.1f);
    if (looped) {
        KV_U32("loop.start", loop_start);
        KV_U32("loop.end", loop_end);
        KV_U32("loop.count", loop_count);
        KV_U32("loop.gate_rank", gate_rank);
    }
#undef KV_U32
#undef KV_F32

    for (int i = 0; i < n; i++) {
        wstr(f, T[i].name);
        int nd = T[i].ne2 ? 3 : (T[i].ne1 ? 2 : 1);
        w32(f, (uint32_t)nd); w64(f, (uint64_t)T[i].ne0);
        if (nd >= 2) w64(f, (uint64_t)T[i].ne1);
        if (nd >= 3) w64(f, (uint64_t)T[i].ne2);
        w32(f, (uint32_t)T[i].type); w64(f, T[i].off);
    }
    pad_to(f, 32);
    uint64_t rng = 0x1234567ull * (seed | 1) + 88172645463325252ull;
    for (int i = 0; i < n; i++) {
        write_data(f, &T[i], &rng, 0.05f);
        pad_to(f, 32);
    }
    int bad = ferror(f); if (fclose(f)) bad = 1;
    free(T);
    if (bad) { snprintf(err, cap, "write error"); return 1; }
    return 0;
}

int synth_write_qwen4exp(const char *path, uint32_t seed, int indexer_top_k, char *err, size_t cap) {
    const int E = 256, V = 512, n_layer = 4, H = 4, KV = 2, D = 64, K = 4;
    const int hc = 4, hc_dim = hc * E, hc_lr = 64;
    const int n_exp = 16, n_exp_used = 4, n_ff_exp = 256, n_ff_sh = 256;
    const int ssm_s = 64, ssm_ng = 2, ssm_dt = 4, ssm_di = 256, ssm_cc = 2 * ssm_ng * ssm_s + ssm_di;
    const int idx_h = 2, idx_d = 64, kpool = 4, top_k = indexer_top_k > 0 ? indexer_top_k : 2048;
    const int ple_layer = 1, ple_ng = 3, ple_hpg = 4, ple_nh = 8, ple_ck = 4, ple_dim = 64, ple_in = ple_nh * ple_dim;
    const int ple_rows = ple_nh * 16;

    const int maxt = 32 * (n_layer + 1) + 24;
    synth_tensor_desc *T = calloc((size_t)maxt, sizeof *T);
    int n = 0;
#define QADD(nm, ty, a, b, c) do { snprintf(T[n].name, sizeof T[n].name, "%s", nm); T[n].type = (ty); T[n].ne0 = (a); T[n].ne1 = (b); T[n].ne2 = (c); n++; } while (0)
    QADD("token_embd.weight", GT_Q5_K, E, V, 0);
    QADD("output.weight", GT_Q6_K, E, V, 0);
    QADD("output_hc_norm.weight", GT_F32, hc_dim, 0, 0);
    QADD("output_hc_down.weight", GT_Q8_0, hc_dim, hc_lr, 0);
    QADD("output_hc_up.weight", GT_Q8_0, hc_lr, hc_dim, 0);
    QADD("per_layer_token_embd.weight", GT_IQ4_NL, ple_dim, ple_rows, 0);

    for (int l = 0; l <= n_layer; l++) {
        char nm[96];
#define QLT(suffix, ty, a, b, c) do { snprintf(nm, sizeof nm, "blk.%d." suffix, l); QADD(nm, ty, a, b, c); } while (0)
        QLT("hc_attn_norm.weight", GT_F32, hc_dim, 0, 0);
        QLT("hc_attn_down_inject.weight", GT_Q8_0, hc_dim, hc_lr + hc, 0);
        QLT("hc_attn_up.weight", GT_Q8_0, hc_lr, hc_dim, 0);
        QLT("hc_ffn_norm.weight", GT_F32, hc_dim, 0, 0);
        QLT("hc_ffn_down_inject.weight", GT_Q8_0, hc_dim, hc_lr + hc, 0);
        QLT("hc_ffn_up.weight", GT_Q8_0, hc_lr, hc_dim, 0);
        if (l < 3) {
            QLT("attn_qkv_gate.weight", GT_Q5_K, E, ssm_cc + ssm_di, 0);
            QLT("ssm_beta_alpha.weight", GT_Q8_0, E, 2 * ssm_dt, 0);
            QLT("ssm_conv1d.weight", GT_F32, K, ssm_cc, 0);
            QLT("ssm_dt.bias", GT_F32, ssm_dt, 0, 0);
            QLT("ssm_a", GT_F32, ssm_dt, 0, 0);
            QLT("ssm_norm.weight", GT_F32, ssm_s, 0, 0);
            QLT("ssm_out.weight", GT_Q8_0, ssm_di, E, 0);
        } else {
            QLT("attn_q.weight", GT_Q8_0, E, 2 * H * D, 0);
            QLT("attn_k.weight", GT_Q8_0, E, KV * D, 0);
            QLT("attn_v.weight", GT_Q8_0, E, KV * D, 0);
            QLT("attn_output.weight", GT_Q8_0, H * D, E, 0);
            QLT("attn_q_norm.weight", GT_F32, D, 0, 0);
            QLT("attn_k_norm.weight", GT_F32, D, 0, 0);
            QLT("indexer.q_proj.weight", GT_BF16, E, idx_h * idx_d, 0);
            QLT("indexer.k_proj.weight", GT_BF16, E, idx_d, 0);
            QLT("indexer.q_norm.weight", GT_F32, idx_d, 0, 0);
            QLT("indexer.k_norm.weight", GT_F32, idx_d, 0, 0);
        }
        if (l == ple_layer) {
            QLT("ple_key.weight", GT_BF16, ple_in, hc_dim, 0);
            QLT("ple_value.weight", GT_Q8_0, ple_in, E, 0);
            QLT("ple_norm_key.weight", GT_F32, hc_dim, 0, 0);
            QLT("ple_norm_query.weight", GT_F32, hc_dim, 0, 0);
            QLT("ple_norm_conv.weight", GT_F32, hc_dim, 0, 0);
            QLT("ple_conv1d.weight", GT_F16, ple_ck, hc_dim, 0);
        }
        QLT("ffn_gate_inp.weight", GT_F32, E, n_exp, 0);
        QLT("ffn_gate_exps.weight", GT_IQ4_XS, E, n_ff_exp, n_exp);
        QLT("ffn_up_exps.weight", GT_IQ4_XS, E, n_ff_exp, n_exp);
        QLT("ffn_down_exps.weight", GT_Q4_K, n_ff_exp, E, n_exp);
        QLT("ffn_gate_inp_shexp.weight", GT_F32, E, 0, 0);
        QLT("ffn_gate_shexp.weight", GT_Q8_0, E, n_ff_sh, 0);
        QLT("ffn_up_shexp.weight", GT_Q8_0, E, n_ff_sh, 0);
        QLT("ffn_down_shexp.weight", GT_Q8_0, n_ff_sh, E, 0);
        if (l == n_layer) {
            QLT("nextn.enorm.weight", GT_F32, E, 0, 0);
            QLT("nextn.hnorm.weight", GT_F32, hc_dim, 0, 0);
            QLT("nextn.eh_proj.weight", GT_Q8_0, 2 * E, E, 0);
            QLT("nextn.hc_head_norm.weight", GT_F32, hc_dim, 0, 0);
            QLT("nextn.hc_head_down.weight", GT_Q8_0, hc_dim, hc_lr, 0);
            QLT("nextn.hc_head_up.weight", GT_Q8_0, hc_lr, hc_dim, 0);
        }
#undef QLT
    }
#undef QADD

    uint64_t off = 0;
    for (int i = 0; i < n; i++) {
        T[i].bytes = gguf_row_bytes(T[i].type, T[i].ne0) *
                     (size_t)(T[i].ne1 ? T[i].ne1 : 1) *
                     (size_t)(T[i].ne2 ? T[i].ne2 : 1);
        T[i].off = off; off += (T[i].bytes + 31) / 32 * 32;
    }

    FILE *f = fopen(path, "wb");
    if (!f) { snprintf(err, cap, "cannot create %s", path); free(T); return 1; }
    fwrite("GGUF", 1, 4, f); w32(f, 3); w64(f, (uint64_t)n);
    w64(f, 32);

    const char *arch = "qwen4exp";
    char key[160];
#define KV_U32(k, val) do { snprintf(key, sizeof key, "%s.%s", arch, k); wstr(f, key); w32(f, GV_U32); w32(f, (uint32_t)(val)); } while (0)
#define KV_F32(k, val) do { snprintf(key, sizeof key, "%s.%s", arch, k); wstr(f, key); w32(f, GV_F32); { float _v = (val); fwrite(&_v, 4, 1, f); } } while (0)
    wstr(f, "general.architecture"); w32(f, GV_STR); wstr(f, arch);
    wstr(f, "tokenizer.ggml.tokens"); w32(f, GV_ARR); w32(f, GV_STR); w64(f, V);
    for (int i = 0; i < V; i++) { char t[16]; snprintf(t, sizeof t, "t%d", i); wstr(f, t); }
    KV_U32("context_length", 128);
    KV_F32("attention.layer_norm_rms_epsilon", 1e-6f);
    KV_F32("rope.freq_base", 10000000.0f);
    KV_U32("rope.dimension_count", 64);
    KV_U32("expert_count", n_exp);
    KV_U32("expert_used_count", n_exp_used);
    KV_U32("expert_feed_forward_length", n_ff_exp);
    KV_U32("expert_shared_feed_forward_length", n_ff_sh);
    KV_U32("hyper_connection.count", hc);
    KV_U32("hyper_connection.low_rank", hc_lr);
    KV_U32("attention.indexer.head_count", idx_h);
    KV_U32("attention.indexer.key_length", idx_d);
    KV_U32("attention.indexer.top_k", top_k);
    snprintf(key, sizeof key, "%s.attention.compress_ratios", arch);
    wstr(f, key); w32(f, GV_ARR); w32(f, GV_I32); w64(f, n_layer);
    for (int l = 0; l < n_layer; l++) { int32_t cr = (l == 3) ? kpool : 0; fwrite(&cr, 4, 1, f); }
    snprintf(key, sizeof key, "%s.ple.layers", arch);
    wstr(f, key); w32(f, GV_ARR); w32(f, GV_U32); w64(f, 1); w32(f, (uint32_t)ple_layer);
    KV_U32("ple.ngram_size", ple_ng);
    KV_U32("ple.heads_per_ngram", ple_hpg);
    KV_U32("ple.conv_kernel", ple_ck);
    KV_U32("ple.eos_token_id", 510);
    KV_U32("ple.image_token_id", 511);
    KV_U32("embedding_length_per_layer_input", ple_dim);
    snprintf(key, sizeof key, "%s.ple.layer_multipliers", arch);
    wstr(f, key); w32(f, GV_ARR); w32(f, GV_U64); w64(f, ple_ng);
    w64(f, 23703573157769ull); w64(f, 20109073645365ull); w64(f, 8052911324071ull);
    snprintf(key, sizeof key, "%s.ple.head_offsets", arch);
    wstr(f, key); w32(f, GV_ARR); w32(f, GV_U64); w64(f, ple_nh);
    for (int h = 0; h < ple_nh; h++) w64(f, (uint64_t)h * 16);
    snprintf(key, sizeof key, "%s.ple.head_vocab_sizes", arch);
    wstr(f, key); w32(f, GV_ARR); w32(f, GV_U64); w64(f, ple_nh);
    for (int h = 0; h < ple_nh; h++) w64(f, 16);
    KV_U32("ssm.conv_kernel", K);
    KV_U32("ssm.state_size", ssm_s);
    KV_U32("ssm.group_count", ssm_ng);
    KV_U32("ssm.time_step_rank", ssm_dt);
    KV_U32("ssm.inner_size", ssm_di);
    KV_U32("nextn_predict_layers", 1);
#undef KV_U32
#undef KV_F32

    for (int i = 0; i < n; i++) {
        wstr(f, T[i].name);
        int nd = T[i].ne2 ? 3 : (T[i].ne1 ? 2 : 1);
        w32(f, (uint32_t)nd); w64(f, (uint64_t)T[i].ne0);
        if (nd >= 2) w64(f, (uint64_t)T[i].ne1);
        if (nd >= 3) w64(f, (uint64_t)T[i].ne2);
        w32(f, (uint32_t)T[i].type); w64(f, T[i].off);
    }
    pad_to(f, 32);
    uint64_t rng = 0x987654321ull * (seed | 1) + 88172645463325252ull;
    for (int i = 0; i < n; i++) {
        write_data(f, &T[i], &rng, 0.05f);
        pad_to(f, 32);
    }
    int bad = ferror(f); if (fclose(f)) bad = 1;
    free(T);
    if (bad) { snprintf(err, cap, "write error"); return 1; }
    return 0;
}
