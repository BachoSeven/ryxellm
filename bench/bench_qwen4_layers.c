/* Micro-benchmark for realistic Qwen4-35B-A3B-UD-IQ4_XS layer components:
 *   E=2048, hc=4 (hc_dim=8192), low_rank=256, n_exp=256 top-8 ff_exp=512,
 *   ff_shared=512, IQ4_XS gate/up + Q4_K down, PLE (16x128), QSA (4x128, top-2048).
 * Reports median of 7 runs as % of measured ceilings (74.79 GB/s CPU BW, 4.89 TFLOPS GPU XMX). */
#define _GNU_SOURCE
#include "../src/engine.h"
#include "../src/engine_int.h"
#include "../src/gpu.h"
#include "../src/model.h"
#include "../src/quant.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define CPU_BW_CEIL_GBS 74.79
#define GPU_XMX_CEIL_TF 4.89
#define N_RUNS          7

static double now_sec(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da > db) - (da < db);
}

static double median_of(double *v, int n) {
    qsort(v, (size_t)n, sizeof(double), cmp_double);
    return v[n / 2];
}

static void fill_f32(float *p, size_t n, uint32_t seed) {
    uint64_t s = seed | 1;
    for (size_t i = 0; i < n; i++) {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        p[i] = ((int32_t)(s >> 40) - (1 << 23)) * 1e-8f;
    }
}

static void make_repacked_q8(qmat *qm, int in, int out, uint32_t seed) {
    const int nb = in / QK;
    const size_t raw_b = (size_t)out * (size_t)nb * sizeof(block_q8_0);
    const size_t ng = (size_t)((out + 7) / 8);
    const size_t qs_b = ng * (size_t)nb * 256u;
    const size_t d_b  = ng * (size_t)nb * 8u * sizeof(uint16_t);
    block_q8_0 *raw = aligned_alloc(64, raw_b);
    memset(raw, 0x05, raw_b);
    for (int r = 0; r < out; r++) {
        for (int b = 0; b < nb; b++) {
            raw[(size_t)r * nb + b].d = lf_f32_to_f16(0.02f);
            raw[(size_t)r * nb + b].qs[0] = (int8_t)((r + b + seed) & 7);
        }
    }
    int is_gpu = 0;
    uint8_t *qs = lfm_gpu_alloc_host(qs_b, 4096, &is_gpu);
    uint16_t *d = lfm_gpu_alloc_host(d_b, 4096, &is_gpu);
    repack_q8_0(raw, nb, out, qs, d);
    free(raw);
    *qm = (qmat){ qs, qs, d, NULL, in, out, GT_Q8_0, NULL, 0 };
}

static void free_repacked(qmat *qm, int is_gpu) {
    lfm_gpu_free_host((void *)qm->qs, is_gpu);
    lfm_gpu_free_host((void *)qm->d, is_gpu);
    memset(qm, 0, sizeof *qm);
}

int main(void) {
    const int E = 2048, hc = 4, hc_dim = hc * E, hc_lr = 256;
    const int H = 16, KV = 2, D = 256, kvd = KV * D;
    const int n_exp = 256, K = 8, FF = 512, FF_sh = 512;
    const int idx_h = 4, idx_d = 128, kpool = 4, top_k = 2048;
    const int ple_ng = 3, ple_hpg = 8, ple_nh = 16, ple_dim = 128, ple_ck = 4;
    const int ple_in = ple_nh * ple_dim;
    const int ple_rows = ple_nh * 64;
    const int ctx_len = 4096;

    lfm_model *m = calloc(1, sizeof *m);
    lfm_config *c = &m->cfg;
    c->arch = ARCH_QWEN4EXP;
    c->n_layer = 1;
    c->n_embd = E;
    c->n_ff = FF_sh;
    c->n_vocab = 256;
    c->n_ctx = ctx_len + 64;
    c->n_head = H;
    c->n_kv_head = KV;
    c->head_dim = D;
    c->rope_dim = 64;
    c->rope_base = 10000000.0f;
    c->eps = 1e-6f;
    c->kind[0] = L_ATTN;
    c->q_gate[0] = 1;
    c->kv_head[0] = KV;
    c->head_dim_l[0] = D;
    c->hc_count = hc;
    c->hc_low_rank = hc_lr;
    c->n_expert = n_exp;
    c->n_expert_used = K;
    c->n_ff_exp = FF;
    c->n_ff_shared = FF_sh;
    c->indexer_n_head = idx_h;
    c->indexer_head_dim = idx_d;
    c->indexer_top_k = top_k;
    c->indexer_kpool = kpool;
    c->ple_layer = 0;
    c->ple_ngram_size = ple_ng;
    c->ple_heads_per_ngram = ple_hpg;
    c->ple_n_heads = ple_nh;
    c->ple_dim = ple_dim;
    c->ple_conv_k = ple_ck;
    c->ple_eos_id = 2;
    c->ple_image_id = 3;
    c->ple_multipliers[0] = 23703573157769ULL;
    c->ple_multipliers[1] = 20109073645365ULL;
    c->ple_multipliers[2] = 8052911324071ULL;
    for (int h = 0; h < ple_nh; h++) {
        c->ple_head_offsets[h] = (uint32_t)h * 64u;
        c->ple_head_vocab_sizes[h] = 64u;
    }

    int is_gpu = lfm_gpu_available();
    lfm_layer *L = &m->layer[0];

    float *hc_norm = aligned_alloc(64, (size_t)hc_dim * sizeof(float));
    float *ple_norm = aligned_alloc(64, (size_t)hc_dim * sizeof(float));
    float *ple_conv = aligned_alloc(64, (size_t)hc_dim * ple_ck * sizeof(float));
    float *idx_norm = aligned_alloc(64, (size_t)idx_d * sizeof(float));
    float *gate_inp = aligned_alloc(64, (size_t)n_exp * E * sizeof(float));
    float *shexp_inp = aligned_alloc(64, (size_t)E * sizeof(float));
    fill_f32(hc_norm, hc_dim, 1);
    fill_f32(ple_norm, hc_dim, 2);
    fill_f32(ple_conv, (size_t)hc_dim * ple_ck, 3);
    fill_f32(idx_norm, idx_d, 4);
    fill_f32(gate_inp, (size_t)n_exp * E, 5);
    fill_f32(shexp_inp, E, 6);
    for (int i = 0; i < hc_dim; i++) hc_norm[i] = 1.0f;
    for (int i = 0; i < hc_dim; i++) ple_norm[i] = 1.0f;
    for (int i = 0; i < idx_d; i++) idx_norm[i] = 1.0f;

    L->hc_attn_norm = hc_norm;
    L->hc_ffn_norm = hc_norm;
    L->ple_norm_key = ple_norm;
    L->ple_norm_query = ple_norm;
    L->ple_norm_conv = ple_norm;
    L->ple_conv = ple_conv;
    L->index_q_norm = idx_norm;
    L->index_k_norm = idx_norm;
    L->ffn_gate_inp = gate_inp;
    L->ffn_gate_inp_shexp = shexp_inp;

    make_repacked_q8(&L->hc_attn_down_inject, hc_dim, hc_lr + hc, 10);
    make_repacked_q8(&L->hc_attn_up, hc_lr, hc_dim, 11);
    make_repacked_q8(&L->ple_key, ple_in, hc_dim, 12);
    make_repacked_q8(&L->ple_val, ple_in, E, 13);
    make_repacked_q8(&L->index_q_proj, E, idx_h * idx_d, 14);
    make_repacked_q8(&L->index_k_proj, E, idx_d, 15);
    make_repacked_q8(&L->ffn_gate_shexp, E, FF_sh, 16);
    make_repacked_q8(&L->ffn_up_shexp, E, FF_sh, 17);
    make_repacked_q8(&L->ffn_down_shexp, FF_sh, E, 18);

    size_t ple_eb = (size_t)ple_rows * gguf_row_bytes(GT_IQ4_NL, ple_dim);
    void *ple_tok = aligned_alloc(64, ple_eb);
    memset(ple_tok, 0x22, ple_eb);
    m->ple_tok_embd = ple_tok;
    m->ple_tok_embd_type = GT_IQ4_NL;

    size_t gu_eb = (size_t)FF * gguf_row_bytes(GT_IQ4_XS, E);
    size_t dn_eb = (size_t)E  * gguf_row_bytes(GT_Q4_K, FF);
    uint8_t *ge_w = aligned_alloc(64, (size_t)n_exp * gu_eb);
    uint8_t *ue_w = aligned_alloc(64, (size_t)n_exp * gu_eb);
    uint8_t *de_w = aligned_alloc(64, (size_t)n_exp * dn_eb);
    memset(ge_w, 0x11, (size_t)n_exp * gu_eb);
    memset(ue_w, 0x12, (size_t)n_exp * gu_eb);
    memset(de_w, 0x13, (size_t)n_exp * dn_eb);
    L->ffn_gate_exps = (qexps){ .w = ge_w, .n_exp = n_exp, .in = E,  .out = FF, .type = GT_IQ4_XS, .expert_bytes = gu_eb };
    L->ffn_up_exps   = (qexps){ .w = ue_w, .n_exp = n_exp, .in = E,  .out = FF, .type = GT_IQ4_XS, .expert_bytes = gu_eb };
    L->ffn_down_exps = (qexps){ .w = de_w, .n_exp = n_exp, .in = FF, .out = E,  .type = GT_Q4_K,   .expert_bytes = dn_eb };

    lfm_engine *e = lfm_engine_new(m, 0, 512, 0);
    if (!e) { fprintf(stderr, "engine_new failed\n"); return 1; }
    lfm_session *s = lfm_session_new(e, ctx_len + 64);
    if (!s) { fprintf(stderr, "session_new failed\n"); return 1; }

    /* Allocate q4_buf (USM when GPU available) */
    const int max_n = 512;
    size_t ws_bytes = (size_t)max_n * (size_t)(2 * hc_dim + hc_lr + hc + ple_in + 4 * hc_dim + E + n_exp + K * 2 + 2 * FF_sh + E) * sizeof(float)
                    + (size_t)(ctx_len + max_n + 64) * 3 * sizeof(float) + (size_t)FF * sizeof(float) + 4096;
    int q4_is_gpu = 0;
    float *q4_buf = lfm_gpu_alloc_host((size_t)max_n * (hc_dim + E + E + hc) * sizeof(float) + ws_bytes, 4096, &q4_is_gpu);
    e->q4_buf = q4_buf;
    e->q4_buf_bytes = (size_t)max_n * (hc_dim + E + E + hc) * sizeof(float) + ws_bytes;
    e->q4_buf_is_gpu = q4_is_gpu;

    float *res_hc    = q4_buf;
    float *cur       = res_hc + (size_t)max_n * hc_dim;
    float *block_out = cur + (size_t)max_n * E;
    float *inject    = block_out + (size_t)max_n * E;
    float *ws        = inject + (size_t)max_n * hc;
    fill_f32(res_hc, (size_t)max_n * hc_dim, 99);
    fill_f32(cur, (size_t)max_n * E, 100);
    fill_f32(block_out, (size_t)max_n * E, 101);
    fill_f32(inject, (size_t)max_n * hc, 102);

    /* Populate session caches for QSA test at pos0=ctx_len-max_n */
    s->kv_eb = 2;
    s->cap_a[0] = ctx_len + 64;
    s->kvd_a[0] = kvd;
    s->kc[0] = aligned_alloc(64, (size_t)s->cap_a[0] * kvd * 2);
    s->vc[0] = aligned_alloc(64, (size_t)s->cap_a[0] * kvd * 2);
    memset(s->kc[0], 0x3C, (size_t)s->cap_a[0] * kvd * 2);
    memset(s->vc[0], 0x3C, (size_t)s->cap_a[0] * kvd * 2);
    s->idx_k_raw[0] = aligned_alloc(64, (size_t)s->cap_a[0] * idx_d * sizeof(float));
    s->idx_k_pool[0] = aligned_alloc(64, (size_t)(s->cap_a[0] / kpool + 2) * idx_d * sizeof(float));
    fill_f32(s->idx_k_raw[0], (size_t)s->cap_a[0] * idx_d, 200);
    fill_f32(s->idx_k_pool[0], (size_t)(s->cap_a[0] / kpool + 2) * idx_d, 201);
    s->tok_hist = calloc((size_t)(ctx_len + 64), sizeof(int32_t));
    s->ple_conv = calloc((size_t)(ple_ck - 1) * ple_ng * hc_dim, sizeof(float));
    int32_t *toks = malloc((size_t)max_n * sizeof(int32_t));
    for (int i = 0; i < max_n; i++) toks[i] = (i * 7 + 5) % 256;
    for (int i = 0; i < ctx_len + 64; i++) s->tok_hist[i] = i % 256;

    printf("Qwen4-35B-A3B Layer Micro-Benchmarks (median of %d runs)\n", N_RUNS);
    printf("Ceilings: CPU BW = %.2f GB/s | GPU XMX = %.2f TFLOPS\n\n", CPU_BW_CEIL_GBS, GPU_XMX_CEIL_TF);

    fw_t f = { 0 };
    f.e = e; f.s = s; f.m = m; f.c = c; f.L = L; f.layer = 0;

    /* 1. HC mix + combine (B=1, B=64 CPU) */
    lfm_engine_set_gpu(e, 0);
    for (int bi = 0; bi < 2; bi++) {
        int B = (bi == 0) ? 1 : 64;
        f.n = B;
        double ts[N_RUNS];
        ops_q4_hc_mix(&f, res_hc, L->hc_attn_norm, &L->hc_attn_down_inject, NULL, NULL, &L->hc_attn_up, cur, inject, ws);
        ops_q4_hc_combine(&f, res_hc, block_out, inject);
        for (int r = 0; r < N_RUNS; r++) {
            double t0 = now_sec();
            ops_q4_hc_mix(&f, res_hc, L->hc_attn_norm, &L->hc_attn_down_inject, NULL, NULL, &L->hc_attn_up, cur, inject, ws);
            ops_q4_hc_combine(&f, res_hc, block_out, inject);
            ts[r] = now_sec() - t0;
        }
        double med = median_of(ts, N_RUNS);
        double w_bytes = (double)(hc_dim * (hc_lr + hc) + hc_lr * hc_dim); /* ~4.3 MB */
        printf("  HC mix+combine    B=%-3d CPU : %7.3f ms  (%6.2f GB/s, %5.1f%% CPU BW)\n",
               B, med * 1e3, (w_bytes / med) / 1e9, ((w_bytes / med) / 1e9) / CPU_BW_CEIL_GBS * 100.0);
    }

    /* 2. PLE hash + gather + dilated-conv (B=1, B=64 CPU) */
    for (int bi = 0; bi < 2; bi++) {
        int B = (bi == 0) ? 1 : 64;
        f.n = B; f.pos0 = 16;
        double ts[N_RUNS];
        ops_q4_ple(&f, toks, res_hc, ws);
        for (int r = 0; r < N_RUNS; r++) {
            double t0 = now_sec();
            ops_q4_ple(&f, toks, res_hc, ws);
            ts[r] = now_sec() - t0;
        }
        double med = median_of(ts, N_RUNS);
        double w_bytes = (double)(ple_in * hc_dim + ple_in * E); /* ~21 MB */
        printf("  PLE hash+conv     B=%-3d CPU : %7.3f ms  (%6.2f GB/s, %5.1f%% CPU BW)\n",
               B, med * 1e3, (w_bytes / med) / 1e9, ((w_bytes / med) / 1e9) / CPU_BW_CEIL_GBS * 100.0);
    }

    /* 3. QSA indexer + sparse attn (B=1, B=64 CPU, ctx=4096 -> top-2048) */
    float *q_buf = aligned_alloc(64, (size_t)64 * H * D * sizeof(float));
    float *g_buf = aligned_alloc(64, (size_t)64 * 2 * H * D * sizeof(float));
    float *o_buf = aligned_alloc(64, (size_t)64 * H * D * sizeof(float));
    fill_f32(q_buf, (size_t)64 * H * D, 300);
    fill_f32(g_buf, (size_t)64 * 2 * H * D, 301);
    for (int bi = 0; bi < 2; bi++) {
        int B = (bi == 0) ? 1 : 64;
        f.n = B; f.pos0 = ctx_len - B;
        double ts[N_RUNS];
        ops_q4_qsa_attention(&f, cur, q_buf, g_buf, o_buf, ws);
        for (int r = 0; r < N_RUNS; r++) {
            double t0 = now_sec();
            ops_q4_qsa_attention(&f, cur, q_buf, g_buf, o_buf, ws);
            ts[r] = now_sec() - t0;
        }
        double med = median_of(ts, N_RUNS);
        /* Bytes: idx_q/k weights (~1.3 MB) + KV cache read (B * 2048 * 2 * kvd * 2 bytes) */
        double bytes = (double)B * top_k * 2.0 * kvd * 2.0 + (double)(E * (idx_h * idx_d + idx_d));
        printf("  QSA idx+sparse    B=%-3d CPU : %7.3f ms  (%6.2f GB/s, %5.1f%% CPU BW)\n",
               B, med * 1e3, (bytes / med) / 1e9, ((bytes / med) / 1e9) / CPU_BW_CEIL_GBS * 100.0);
    }

    /* 4. 1 MoE layer (IQ4_XS gate/up + Q4_K down + Q8_0 shexp) */
    {
        f.n = 1;
        lfm_engine_set_gpu(e, 0);
        double ts[N_RUNS];
        ops_q4_moe(&f, cur, block_out, ws);
        for (int r = 0; r < N_RUNS; r++) {
            double t0 = now_sec();
            ops_q4_moe(&f, cur, block_out, ws);
            ts[r] = now_sec() - t0;
        }
        double med = median_of(ts, N_RUNS);
        double w_bytes = (double)K * (2.0 * gu_eb + dn_eb) + 3.0 * (double)E * FF_sh;
        printf("  MoE 256E top-8    B=1   CPU : %7.3f ms  (%6.2f GB/s, %5.1f%% CPU BW)\n",
               med * 1e3, (w_bytes / med) / 1e9, ((w_bytes / med) / 1e9) / CPU_BW_CEIL_GBS * 100.0);
    }

    if (is_gpu) {
        lfm_engine_set_gpu(e, 2);
        lfm_engine_set_gpu_min_n(e, 1);
        int bs[2] = { 64, 512 };
        for (int bi = 0; bi < 2; bi++) {
            int B = bs[bi];
            f.n = B;
            double ts[N_RUNS];
            ops_q4_moe(&f, cur, block_out, ws);
            for (int r = 0; r < N_RUNS; r++) {
                double t0 = now_sec();
                ops_q4_moe(&f, cur, block_out, ws);
                ts[r] = now_sec() - t0;
            }
            double med = median_of(ts, N_RUNS);
            double flops = 2.0 * (double)B * ((double)K * 3.0 * E * FF + 3.0 * E * FF_sh);
            double tf = (flops / med) / 1e12;
            printf("  MoE 256E top-8    B=%-3d GPU : %7.3f ms  (%6.2f TFLOPS, %5.1f%% GPU XMX)\n",
                   B, med * 1e3, tf, tf / GPU_XMX_CEIL_TF * 100.0);
        }
    }

    free(q_buf); free(g_buf); free(o_buf); free(toks);
    free(s->kc[0]); free(s->vc[0]); free(s->idx_k_raw[0]); free(s->idx_k_pool[0]);
    s->kc[0] = NULL; s->vc[0] = NULL; s->idx_k_raw[0] = NULL; s->idx_k_pool[0] = NULL;
    lfm_session_free(s);
    lfm_engine_free(e);
    free_repacked(&L->hc_attn_down_inject, is_gpu);
    free_repacked(&L->hc_attn_up, is_gpu);
    free_repacked(&L->ple_key, is_gpu);
    free_repacked(&L->ple_val, is_gpu);
    free_repacked(&L->index_q_proj, is_gpu);
    free_repacked(&L->index_k_proj, is_gpu);
    free_repacked(&L->ffn_gate_shexp, is_gpu);
    free_repacked(&L->ffn_up_shexp, is_gpu);
    free_repacked(&L->ffn_down_shexp, is_gpu);
    free(hc_norm); free(ple_norm); free(ple_conv); free(idx_norm); free(gate_inp); free(shexp_inp);
    free(ple_tok); free(ge_w); free(ue_w); free(de_w);
    free(m);
    return 0;
}
