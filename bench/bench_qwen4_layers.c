/* Micro-benchmark for realistic Qwen4-35B-A3B-UD-IQ4_XS layer components:
 *   E=2048, hc=4 (hc_dim=8192), low_rank=256, n_exp=256 top-8 ff_exp=512,
 *   ff_shared=512, IQ4_XS gate/up + Q4_K down, PLE (16x128), QSA (4x128, top-2048).
 * Reports median of 7 runs as % of measured ceilings (74.79 GB/s CPU BW, 4.89 TFLOPS GPU XMX). */
#define _GNU_SOURCE
#include "engine.h"
#include "engine_int.h"
#include "gpu.h"
#include "model.h"
#include "quant.h"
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
    uint8_t *qs = xellm_gpu_alloc_host(qs_b, 4096, &is_gpu);
    uint16_t *d = xellm_gpu_alloc_host(d_b, 4096, &is_gpu);
    repack_q8_0(raw, nb, out, qs, d);
    free(raw);
    *qm = (qmat){ qs, qs, d, NULL, in, out, GT_Q8_0, NULL, 0 };
}

static void free_repacked(qmat *qm, int is_gpu) {
    xellm_gpu_free_host((void *)qm->qs, is_gpu);
    xellm_gpu_free_host((void *)qm->d, is_gpu);
    memset(qm, 0, sizeof *qm);
}

int main(void) {
    const int E = 2048, hc = 4, hc_dim = hc * E, hc_lr = 256;
    const int H = 16, KV = 2, D = 256, kvd = KV * D;
    const int ssm_s = 128, ssm_ng = 16, ssm_dt = 32, ssm_di = 4096, ssm_cc = 2 * ssm_ng * ssm_s + ssm_di, ssm_ck = 4;
    const int n_exp = 256, K = 8, FF = 512, FF_sh = 512;
    const int idx_h = 4, idx_d = 128, kpool = 4, top_k = 2048;
    const int ple_ng = 3, ple_hpg = 8, ple_nh = 16, ple_dim = 128, ple_ck = 4;
    const int ple_in = ple_nh * ple_dim;
    const int ple_rows = ple_nh * 64;
    const int ctx_len = 4096;

    xellm_model *m = calloc(1, sizeof *m);
    xellm_config *c = &m->cfg;
    c->arch = ARCH_QWEN4EXP;
    c->n_layer = 2;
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
    c->kind[1] = L_GDN;
    c->q_gate[0] = 1;
    c->kv_head[0] = KV;
    c->head_dim_l[0] = D;
    c->ssm_d_state = ssm_s;
    c->ssm_n_group = ssm_ng;
    c->ssm_dt_rank = ssm_dt;
    c->ssm_d_inner = ssm_di;
    c->ssm_conv_channels = ssm_cc;
    c->conv_k = ssm_ck;
    c->gdn_sigmoid_gate = 1;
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

    int is_gpu = xellm_gpu_available();
    m->repack_is_gpu = is_gpu;
    xellm_layer *L = &m->layer[0];
    xellm_layer *Lg = &m->layer[1];

    int hc_w_gpu = 0;
    float *hc_norm = xellm_gpu_alloc_host((size_t)hc_dim * sizeof(float), 4096, &hc_w_gpu);
    float *ple_norm = aligned_alloc(64, (size_t)hc_dim * sizeof(float));
    float *ple_conv = aligned_alloc(64, (size_t)hc_dim * ple_ck * sizeof(float));
    float *idx_norm = aligned_alloc(64, (size_t)idx_d * sizeof(float));
    float *gate_inp = aligned_alloc(64, (size_t)n_exp * E * sizeof(float));
    float *shexp_inp = xellm_gpu_alloc_host((size_t)E * sizeof(float), 4096, &hc_w_gpu);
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

    /* QSA dense projections (layer 0) */
    make_repacked_q8(&L->q, E, 2 * H * D, 19);
    make_repacked_q8(&L->k, E, kvd, 20);
    make_repacked_q8(&L->v, E, kvd, 21);
    make_repacked_q8(&L->o, H * D, E, 22);
    int qn_gpu = 0;
    float *qk_norm = xellm_gpu_alloc_host((size_t)D * sizeof(float), 4096, &qn_gpu);
    for (int i = 0; i < D; i++) qk_norm[i] = 1.0f;
    L->q_norm = qk_norm;
    L->k_norm = qk_norm;

    /* GDN projections & state params (layer 1) */
    make_repacked_q8(&Lg->attn_qkv_gate, E, ssm_cc + ssm_di, 23);
    make_repacked_q8(&Lg->ssm_beta_alpha, E, 2 * ssm_dt, 24);
    make_repacked_q8(&Lg->out_proj, ssm_di, E, 25);
    int gdn_w_gpu = 0;
    float *gdn_conv_t = xellm_gpu_alloc_host((size_t)ssm_ck * ssm_cc * sizeof(float), 4096, &gdn_w_gpu);
    float *gdn_dt     = xellm_gpu_alloc_host((size_t)ssm_dt * sizeof(float), 4096, &gdn_w_gpu);
    float *gdn_a      = xellm_gpu_alloc_host((size_t)ssm_dt * sizeof(float), 4096, &gdn_w_gpu);
    float *gdn_norm   = xellm_gpu_alloc_host((size_t)ssm_s * sizeof(float), 4096, &gdn_w_gpu);
    fill_f32(gdn_conv_t, (size_t)ssm_ck * ssm_cc, 26);
    fill_f32(gdn_dt, ssm_dt, 27);
    for (int i = 0; i < ssm_dt; i++) gdn_a[i] = -0.5f;
    for (int i = 0; i < ssm_s; i++) gdn_norm[i] = 1.0f;
    Lg->conv_t = gdn_conv_t;
    Lg->ssm_dt = gdn_dt;
    Lg->ssm_a = gdn_a;
    Lg->ssm_norm = gdn_norm;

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

    xellm_engine *e = xellm_engine_new(m, 0, 512, 0);
    if (!e) { fprintf(stderr, "engine_new failed\n"); return 1; }
    xellm_session *s = xellm_session_new(e, ctx_len + 64);
    if (!s) { fprintf(stderr, "session_new failed\n"); return 1; }

    /* Allocate q4_buf (USM when GPU available) */
    const int max_n = 512;
    size_t ws_bytes = (size_t)max_n * (size_t)(2 * hc_dim + hc_lr + hc + ple_in + 4 * hc_dim + E + n_exp + K * 2 + 2 * FF_sh + E) * sizeof(float)
                    + (size_t)(ctx_len + max_n + 64) * 3 * sizeof(float) + (size_t)FF * sizeof(float) + 4096;
    int q4_is_gpu = 0;
    float *q4_buf = xellm_gpu_alloc_host((size_t)max_n * (hc_dim + E + E + hc) * sizeof(float) + ws_bytes, 4096, &q4_is_gpu);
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
    int kc_gpu = 0, vc_gpu = 0;
    s->k_cache[0] = xellm_gpu_alloc_host((size_t)s->cap_a[0] * kvd * 2, 4096, &kc_gpu);
    s->v_cache[0] = xellm_gpu_alloc_host((size_t)s->cap_a[0] * kvd * 2, 4096, &vc_gpu);
    if (s->kc_is_gpu) s->kc_is_gpu[0] = kc_gpu;
    if (s->vc_is_gpu) s->vc_is_gpu[0] = vc_gpu;
    memset(s->k_cache[0], 0x3C, (size_t)s->cap_a[0] * kvd * 2);
    memset(s->v_cache[0], 0x3C, (size_t)s->cap_a[0] * kvd * 2);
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

    xellm_fwd_ctx f = { 0 };
    f.engine = e; f.session = s; f.model = m; f.cfg = c; f.layer_w = L; f.layer = 0;

    /* 1. HC mix + combine (B=1, B=64, B=512 CPU vs GPU) */
    xellm_engine_set_gpu(e, 0);
    {
        int bs[3] = { 1, 64, 512 };
        for (int bi = 0; bi < 3; bi++) {
            int B = bs[bi];
            f.n_tok = B;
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
    }
    if (is_gpu) {
        xellm_engine_set_gpu(e, 2);
        xellm_engine_set_gpu_min_n(e, 1);
        xellm_engine_set_act_f16(e, 1);
        int bs[2] = { 64, 512 };
        for (int bi = 0; bi < 2; bi++) {
            int B = bs[bi];
            f.n_tok = B;
            double ts[N_RUNS];
            for (int r = 0; r < N_RUNS + 1; r++) {
                double t0 = now_sec();
                int rc = run_q4_hc_mix_gpu(&f, res_hc, L->hc_attn_norm, &L->hc_attn_down_inject, NULL, NULL, &L->hc_attn_up, cur, e->act_f16_buf, inject, ws);
                if (rc == 0) rc = xellm_gpu_q4_hc_combine(e->gpu, res_hc, block_out, inject, B, E, hc);
                if (rc == 0) rc = xellm_gpu_sync(e->gpu);
                if (rc != 0 && r == 0) fprintf(stderr, "hc_mix_gpu rc=%d\n", rc);
                double dt = now_sec() - t0;
                if (r > 0) ts[r - 1] = dt;
            }
            double med = median_of(ts, N_RUNS);
            printf("  HC mix+combine    B=%-3d GPU : %7.3f ms\n", B, med * 1e3);
        }
        xellm_engine_set_gpu(e, 0);
    }

    /* 2. PLE hash + gather + dilated-conv (B=1, B=64 CPU) */
    for (int bi = 0; bi < 2; bi++) {
        int B = (bi == 0) ? 1 : 64;
        f.n_tok = B; f.pos0 = 16;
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
        f.n_tok = B; f.pos0 = ctx_len - B;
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
        f.n_tok = 1;
        xellm_engine_set_gpu(e, 0);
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
        xellm_engine_set_gpu(e, 2);
        xellm_engine_set_gpu_min_n(e, 1);
        xellm_engine_set_act_f16(e, 1);
        int bs[2] = { 64, 512 };
        for (int bi = 0; bi < 2; bi++) {
            int B = bs[bi];
            f.n_tok = B;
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

    /* 5. GDN layer (B=64/512 CPU vs GPU) */
    {
        int bs[2] = { 64, 512 };
        for (int mode = 0; mode < (is_gpu ? 2 : 1); mode++) {
            xellm_engine_set_gpu(e, mode ? 2 : 0);
            if (mode) { xellm_engine_set_gpu_min_n(e, 1); xellm_engine_set_act_f16(e, 1); }
            for (int bi = 0; bi < 2; bi++) {
                int B = bs[bi];
                f.n_tok = B; f.pos0 = 0; f.layer = 1; f.layer_w = Lg;
                double ts[N_RUNS];
                for (int r = 0; r < N_RUNS + 1; r++) {
                    double t0 = now_sec();
                    if (mode && s->gdn_is_gpu) {
                        int rc = run_q4_gdn_gpu(&f, cur, block_out);
                        if (rc != 0 && r == 0) fprintf(stderr, "run_q4_gdn_gpu rc=%d\n", rc);
                    } else {
                        ops_quant(&f, cur, E, E);
                        mm_task t1[] = { { &Lg->attn_qkv_gate, e->scratch_b[0], ssm_cc + ssm_di } };
                        ops_mm(&f, t1, 1);
                        for (int t = 0; t < B; t++) {
                            memcpy(e->scratch_b[1] + (size_t)t * ssm_di, e->scratch_b[0] + (size_t)t * (ssm_cc + ssm_di) + ssm_cc, (size_t)ssm_di * sizeof(float));
                            if (t > 0) memmove(e->scratch_b[0] + (size_t)t * ssm_cc, e->scratch_b[0] + (size_t)t * (ssm_cc + ssm_di), (size_t)ssm_cc * sizeof(float));
                        }
                        float *dec = e->scratch_b[3], *bet = dec + (size_t)B * ssm_dt, *ba = bet + (size_t)B * ssm_dt;
                        mm_task tba[] = { { &Lg->ssm_beta_alpha, ba, 2 * ssm_dt } };
                        ops_mm(&f, tba, 1);
                        ops_gdn_prep_beta_alpha_proj(&f, ba, dec, bet);
                        ops_gdn_conv_silu_qk(&f, e->scratch_b[0], s->gdn_conv);
                        ops_gdn_step(&f, e->scratch_b[0], dec, bet, s->gdn, e->scratch_b[2]);
                        ops_gdn_norm_gate(&f, e->scratch_b[2], e->scratch_b[1], e->scratch_b[0]);
                        ops_quant(&f, e->scratch_b[0], ssm_di, ssm_di);
                        mm_task t2[] = { { &Lg->out_proj, block_out, E } };
                        ops_mm(&f, t2, 1);
                    }
                    double dt = now_sec() - t0;
                    if (r > 0) ts[r - 1] = dt;
                }
                double med = median_of(ts, N_RUNS);
                printf("  GDN (1 layer)     B=%-3d %s : %7.3f ms\n", B, mode ? "GPU" : "CPU", med * 1e3);
            }
        }
    }

    /* 6. QSA dense layer (pos0=0, B=64/512 CPU vs GPU) */
    {
        int bs[2] = { 64, 512 };
        for (int mode = 0; mode < (is_gpu ? 2 : 1); mode++) {
            xellm_engine_set_gpu(e, mode ? 2 : 0);
            if (mode) { xellm_engine_set_gpu_min_n(e, 1); xellm_engine_set_act_f16(e, 1); }
            for (int bi = 0; bi < 2; bi++) {
                int B = bs[bi];
                f.n_tok = B; f.pos0 = 0; f.layer = 0; f.layer_w = L;
                double ts[N_RUNS];
                for (int r = 0; r < N_RUNS + 1; r++) {
                    double t0 = now_sec();
                    if (mode && s->kc_is_gpu && s->kc_is_gpu[0]) {
                        int rc = run_q4_attn_dense_gpu(&f, cur, block_out, ws);
                        if (rc != 0 && r == 0) fprintf(stderr, "run_q4_attn_dense_gpu rc=%d\n", rc);
                    } else {
                        ops_quant(&f, cur, E, E);
                        mm_task t1[3] = { { &L->q, e->scratch_b[0], 2 * H * D }, { &L->k, e->scratch_b[1], kvd }, { &L->v, e->scratch_b[2], kvd } };
                        ops_mm(&f, t1, 3);
                        ops_split_q_gate(&f, e->scratch_b[0], e->scratch_b[3], H * D);
                        ops_qk_prep(&f, e->scratch_b[3], e->scratch_b[1], e->scratch_b[2]);
                        ops_q4_qsa_attention(&f, cur, e->scratch_b[3], e->scratch_b[0], e->scratch_b[2], ws);
                        ops_quant(&f, e->scratch_b[2], H * D, H * D);
                        mm_task t2[] = { { &L->o, block_out, E } };
                        ops_mm(&f, t2, 1);
                    }
                    double dt = now_sec() - t0;
                    if (r > 0) ts[r - 1] = dt;
                }
                double med = median_of(ts, N_RUNS);
                printf("  QSA dense (1L)    B=%-3d %s : %7.3f ms\n", B, mode ? "GPU" : "CPU", med * 1e3);
            }
        }
    }

    /* 7. Shared expert FFN (shexp, B=64/512 CPU vs GPU) */
    {
        int bs[2] = { 64, 512 };
        for (int mode = 0; mode < (is_gpu ? 2 : 1); mode++) {
            xellm_engine_set_gpu(e, mode ? 2 : 0);
            if (mode) { xellm_engine_set_gpu_min_n(e, 1); xellm_engine_set_act_f16(e, 1); }
            for (int bi = 0; bi < 2; bi++) {
                int B = bs[bi];
                f.n_tok = B; f.pos0 = 0; f.layer = 0; f.layer_w = L;
                float *sh_g   = ws;
                float *sh_u   = sh_g + (size_t)B * FF_sh;
                float *sh_out = sh_u + (size_t)B * FF_sh;
                double ts[N_RUNS];
                for (int r = 0; r < N_RUNS + 1; r++) {
                    double t0 = now_sec();
                    if (mode) {
                        int rc = run_q4_shexp_gpu(&f, cur, block_out, sh_g, sh_u, sh_out, 0, 1);
                        if (rc != 0 && r == 0) fprintf(stderr, "run_q4_shexp_gpu rc=%d\n", rc);
                    } else {
                        ops_quant(&f, cur, E, E);
                        mm_task ts1[] = { { &L->ffn_gate_shexp, sh_g, FF_sh }, { &L->ffn_up_shexp, sh_u, FF_sh } };
                        ops_mm(&f, ts1, 2);
                        ops_act_mul_quant(&f, sh_g, sh_u, FF_sh, XELLM_ACT_SILU);
                        mm_task ts2[] = { { &L->ffn_down_shexp, sh_out, E } };
                        ops_mm(&f, ts2, 1);
                        for (int t = 0; t < B; t++) {
                            const float *xp = cur + (size_t)t * E;
                            const float *sp = sh_out + (size_t)t * E;
                            float *op = block_out + (size_t)t * E;
                            float sum = 0.0f;
                            for (int i = 0; i < E; i++) sum += L->ffn_gate_inp_shexp[i] * xp[i];
                            float sg = 1.0f / (1.0f + expf(-sum));
                            for (int i = 0; i < E; i++) op[i] += sg * sp[i];
                        }
                    }
                    double dt = now_sec() - t0;
                    if (r > 0) ts[r - 1] = dt;
                }
                double med = median_of(ts, N_RUNS);
                printf("  shexp (1L)        B=%-3d %s : %7.3f ms\n", B, mode ? "GPU" : "CPU", med * 1e3);
            }
        }
    }

    free(q_buf); free(g_buf); free(o_buf); free(toks);
    xellm_gpu_free_host(s->k_cache[0], kc_gpu);
    xellm_gpu_free_host(s->v_cache[0], vc_gpu);
    free(s->idx_k_raw[0]); free(s->idx_k_pool[0]);
    s->k_cache[0] = NULL; s->v_cache[0] = NULL; s->idx_k_raw[0] = NULL; s->idx_k_pool[0] = NULL;
    xellm_session_free(s);
    xellm_engine_free(e);
    free_repacked(&L->hc_attn_down_inject, is_gpu);
    free_repacked(&L->hc_attn_up, is_gpu);
    free_repacked(&L->ple_key, is_gpu);
    free_repacked(&L->ple_val, is_gpu);
    free_repacked(&L->index_q_proj, is_gpu);
    free_repacked(&L->index_k_proj, is_gpu);
    free_repacked(&L->ffn_gate_shexp, is_gpu);
    free_repacked(&L->ffn_up_shexp, is_gpu);
    free_repacked(&L->ffn_down_shexp, is_gpu);
    free_repacked(&L->q, is_gpu);
    free_repacked(&L->k, is_gpu);
    free_repacked(&L->v, is_gpu);
    free_repacked(&L->o, is_gpu);
    free_repacked(&Lg->attn_qkv_gate, is_gpu);
    free_repacked(&Lg->ssm_beta_alpha, is_gpu);
    free_repacked(&Lg->out_proj, is_gpu);
    xellm_gpu_free_host(qk_norm, qn_gpu);
    xellm_gpu_free_host(gdn_conv_t, gdn_w_gpu);
    xellm_gpu_free_host(gdn_dt, gdn_w_gpu);
    xellm_gpu_free_host(gdn_a, gdn_w_gpu);
    xellm_gpu_free_host(gdn_norm, gdn_w_gpu);
    xellm_gpu_free_host(hc_norm, hc_w_gpu);
    free(ple_norm); free(ple_conv); free(idx_norm); free(gate_inp);
    xellm_gpu_free_host(shexp_inp, hc_w_gpu);
    free(ple_tok); free(ge_w); free(ue_w); free(de_w);
    free(m);
    return 0;
}
