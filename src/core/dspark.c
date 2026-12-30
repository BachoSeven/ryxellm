/* DSpark (DFlash + Markov context head) speculative drafter. */
#define _GNU_SOURCE
#include "dspark.h"
#include "engine_int.h"
#include "ops_mm_dispatch.h"
#include <ctype.h>
#include <dirent.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <time.h>
#include <unistd.h>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

static inline double dsp_now(void) {
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9;
}

static inline int imin_d(int a, int b) { return a < b ? a : b; }
static inline int imax_d(int a, int b) { return a > b ? a : b; }

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline float hsum256_d(__m256 v) {
#if defined(__AVX2__)
    __m128 l = _mm256_castps256_ps128(v), h = _mm256_extractf128_ps(v, 1);
    l = _mm_add_ps(l, h);
    l = _mm_add_ps(l, _mm_movehl_ps(l, l));
    l = _mm_add_ss(l, _mm_shuffle_ps(l, l, 1));
    return _mm_cvtss_f32(l);
#else
    (void)v;
    return 0.0f;
#endif
}

static void dspark_rmsnorm(const float *x, const float *w, float *y, int n, float eps) {
    float ss = 0.0f;
#if defined(__AVX2__)
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        __m256 v0 = _mm256_loadu_ps(x + i);
        __m256 v1 = _mm256_loadu_ps(x + i + 8);
        a0 = _mm256_fmadd_ps(v0, v0, a0);
        a1 = _mm256_fmadd_ps(v1, v1, a1);
    }
    a0 = _mm256_add_ps(a0, a1);
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_loadu_ps(x + i);
        a0 = _mm256_fmadd_ps(v, v, a0);
    }
    ss = hsum256_d(a0);
    for (; i < n; i++) ss = fmaf(x[i], x[i], ss);
#else
    for (int i = 0; i < n; i++) ss = fmaf(x[i], x[i], ss);
#endif
    float s = 1.0f / sqrtf(ss / (float)n + eps);
    int j = 0;
#if defined(__AVX2__)
    __m256 vs = _mm256_set1_ps(s);
    if (w) {
        for (; j + 8 <= n; j += 8) {
            __m256 vx = _mm256_loadu_ps(x + j);
            __m256 vw = _mm256_loadu_ps(w + j);
            _mm256_storeu_ps(y + j, _mm256_mul_ps(_mm256_mul_ps(vx, vs), vw));
        }
    } else {
        for (; j + 8 <= n; j += 8) {
            __m256 vx = _mm256_loadu_ps(x + j);
            _mm256_storeu_ps(y + j, _mm256_mul_ps(vx, vs));
        }
    }
#endif
    for (; j < n; j++) y[j] = x[j] * s * (w ? w[j] : 1.0f);
}

static void dspark_rope_neox(float *vec, int n_heads, int head_dim, int rope_dim,
                             int pos, const double *inv_freq) {
    int half = rope_dim / 2;
    for (int h = 0; h < n_heads; h++) {
        float *vh = vec + (size_t)h * head_dim;
        for (int j = 0; j < half; j++) {
            double ang = (double)pos * inv_freq[j];
            float cs = (float)cos(ang), sn = (float)sin(ang);
            float x0 = vh[j], x1 = vh[j + half];
            vh[j]        = x0 * cs - x1 * sn;
            vh[j + half] = x0 * sn + x1 * cs;
        }
    }
}

static void dspark_rope_norm(float *vec, int n_heads, int head_dim, int rope_dim,
                             int pos, const double *inv_freq) {
    int half = rope_dim / 2;
    for (int h = 0; h < n_heads; h++) {
        float *vh = vec + (size_t)h * head_dim;
        for (int j = 0; j < half; j++) {
            double ang = (double)pos * inv_freq[j];
            float cs = (float)cos(ang), sn = (float)sin(ang);
            float x0 = vh[2 * j], x1 = vh[2 * j + 1];
            vh[2 * j]     = x0 * cs - x1 * sn;
            vh[2 * j + 1] = x0 * sn + x1 * cs;
        }
    }
}

static void dspark_rope(float *vec, int n_heads, int head_dim, int rope_dim,
                        int pos, const double *inv_freq, int is_neox) {
    if (is_neox) dspark_rope_neox(vec, n_heads, head_dim, rope_dim, pos, inv_freq);
    else         dspark_rope_norm(vec, n_heads, head_dim, rope_dim, pos, inv_freq);
}

/* ---------- GGUF loading ---------- */

static int dspark_is_repacked_type(int type) {
    return type == GT_Q4_0 || type == GT_Q8_0 || type == GT_Q4_K || type == GT_Q6_K;
}

static int dspark_is_markov_type(int type) {
    return type == GT_BF16 || type == GT_F32 ||
           type == GT_Q4_0 || type == GT_Q8_0 || type == GT_Q4_K || type == GT_Q6_K;
}

static int dspark_is_shape(const gguf_tensor *t, int64_t ne0, int64_t ne1) {
    return t && t->ne[0] == ne0 && t->ne[1] == ne1 && t->ne[2] == 1 && t->ne[3] == 1;
}

static int load_dspark_mat(const gguf_file *g, const char *name, int in, int out,
                           dspark_mat *m, char *err, size_t errcap) {
    const gguf_tensor *t = gguf_find_tensor(g, name);
    if (!dspark_is_shape(t, in, out)) {
        snprintf(err, errcap, "dspark: missing or bad shape for %s (want %dx%d)", name, in, out);
        return -1;
    }
    m->in = in;
    m->out = out;
    m->type = t->type;
    m->raw = t->data;
    m->qs = NULL;
    m->d = NULL;
    if (dspark_is_repacked_type(t->type)) {
        int align = (t->type == GT_Q4_K || t->type == GT_Q6_K) ? 256 : QK;
        if ((in % align) != 0) {
            snprintf(err, errcap, "dspark: tensor %s type %d in=%d not divisible by %d", name, t->type, in, align);
            return -1;
        }
        int nb = in / QK;
        size_t groups = (size_t)(out + 7) / 8;
        size_t qs_step = 0, d_step = 0;
        mm_repack_steps(t->type, nb, &qs_step, &d_step);
        m->qs = malloc(groups * qs_step);
        m->d  = d_step > 0 ? malloc(groups * d_step * sizeof(uint16_t)) : NULL;
        if (!m->qs || (d_step > 0 && !m->d)) {
            free(m->qs); free(m->d); m->qs = NULL; m->d = NULL;
            snprintf(err, errcap, "dspark: OOM repacking %s", name);
            return -1;
        }
        switch (t->type) {
        case GT_Q4_0: repack_q4_0((const block_q4_0 *)t->data, nb, out, m->qs, m->d); break;
        case GT_Q8_0: repack_q8_0((const block_q8_0 *)t->data, nb, out, m->qs, m->d); break;
        case GT_Q4_K: repack_q4_K((const block_q4_K *)t->data, nb, out, m->qs, m->d); break;
        case GT_Q6_K: repack_q6_K((const block_q6_K *)t->data, nb, out, m->qs, m->d); break;
        default: break;
        }
    } else if (t->type != GT_F32 && t->type != GT_F16 && t->type != GT_BF16) {
        snprintf(err, errcap, "dspark: unsupported tensor type %d for %s", t->type, name);
        return -1;
    }
    return 0;
}

static const float *load_dspark_f32(const gguf_file *g, const char *name, int64_t ne0, int64_t ne1,
                                    int optional, char *err, size_t errcap) {
    const gguf_tensor *t = gguf_find_tensor(g, name);
    if (!t) {
        if (optional) return NULL;
        snprintf(err, errcap, "dspark: missing tensor %s", name);
        return NULL;
    }
    if (t->type != GT_F32 || !dspark_is_shape(t, ne0, ne1)) {
        snprintf(err, errcap, "dspark: bad shape/type for %s", name);
        return NULL;
    }
    return (const float *)t->data;
}

xellm_dspark_model *xellm_dspark_load(const char *path, char *err, size_t errcap) {
    char local_err[256];
    if (!err || errcap == 0) { err = local_err; errcap = sizeof(local_err); }
    err[0] = '\0';
    if (!path) { snprintf(err, errcap, "dspark: NULL path"); return NULL; }

    xellm_dspark_model *dm = calloc(1, sizeof(*dm));
    if (!dm) { snprintf(err, errcap, "dspark: OOM"); return NULL; }

    if (gguf_open(&dm->gf, path, err, errcap) != 0) {
        free(dm);
        return NULL;
    }
    const gguf_file *g = &dm->gf;

    char arch[64] = "";
    if (!gguf_get_str(g, "general.architecture", arch, sizeof(arch)) || strcmp(arch, "dflash") != 0) {
        snprintf(err, errcap, "dspark: expected general.architecture='dflash', got '%s'", arch);
        goto fail;
    }

    uint32_t u = 0;
    float fv = 0.0f;
    int bv = 0;
    if (!gguf_get_u32(g, "dflash.block_count", &u) || u == 0 || u > XELLM_DSPARK_MAX_LAYERS) {
        snprintf(err, errcap, "dspark: invalid dflash.block_count");
        goto fail;
    }
    dm->n_layer = (int)u;

    if (!gguf_get_u32(g, "dflash.embedding_length", &u) || u == 0) {
        snprintf(err, errcap, "dspark: missing dflash.embedding_length");
        goto fail;
    }
    dm->n_embd = (int)u;

    if (!gguf_get_u32(g, "dflash.feed_forward_length", &u) || u == 0) {
        snprintf(err, errcap, "dspark: missing dflash.feed_forward_length");
        goto fail;
    }
    dm->n_ff = (int)u;

    if (!gguf_get_u32(g, "dflash.attention.head_count", &u) || u == 0) {
        snprintf(err, errcap, "dspark: missing dflash.attention.head_count");
        goto fail;
    }
    dm->n_head = (int)u;

    if (!gguf_get_u32(g, "dflash.attention.head_count_kv", &u) || u == 0) {
        snprintf(err, errcap, "dspark: missing dflash.attention.head_count_kv");
        goto fail;
    }
    dm->n_kv_head = (int)u;

    if (!gguf_get_u32(g, "dflash.attention.key_length", &u) || u == 0) {
        dm->head_dim = dm->n_embd / dm->n_head;
    } else {
        dm->head_dim = (int)u;
    }
    if (dm->head_dim > XELLM_MAX_HEAD_DIM) {
        snprintf(err, errcap, "dspark: head_dim %d > %d", dm->head_dim, XELLM_MAX_HEAD_DIM);
        goto fail;
    }

    dm->rope_dim = gguf_get_u32(g, "dflash.rope.dimension_count", &u) ? (int)u : dm->head_dim;
    dm->rope_base = gguf_get_f32(g, "dflash.rope.freq_base", &fv) ? fv : 1000000.0f;
    dm->eps = gguf_get_f32(g, "dflash.attention.layer_norm_rms_epsilon", &fv) ? fv : 1e-6f;
    dm->swa_window = gguf_get_u32(g, "dflash.attention.sliding_window", &u) ? (int)u : 0;
    dm->final_logit_softcap = gguf_get_f32(g, "dflash.final_logit_softcapping", &fv) ? fv : 0.0f;

    if (!gguf_get_u32(g, "dflash.block_size", &u) || u < 2) {
        snprintf(err, errcap, "dspark: missing or invalid dflash.block_size");
        goto fail;
    }
    dm->block_size = (int)u;

    dm->sample_from_anchor = gguf_get_bool(g, "dflash.sample_from_anchor", &bv) ? bv : 1;
    dm->has_confidence_head = gguf_get_bool(g, "dflash.has_confidence_head", &bv) ? bv : 0;
    dm->has_markov_context = gguf_get_bool(g, "dflash.has_markov_context", &bv) ? bv : 0;
    dm->is_dflash_fc = (gguf_find_tensor(g, "fc.weight") != NULL &&
                        gguf_find_tensor(g, "enc.output_norm.weight") != NULL) ? 1 : 0;
    {
        int is_neox = 1;
        char rtype[32] = "";
        if (gguf_get_bool(g, "dflash.rope.is_neox", &bv)) {
            is_neox = bv ? 1 : 0;
        } else if (gguf_get_str(g, "dflash.rope.type", rtype, sizeof(rtype))) {
            if (strcasecmp(rtype, "norm") == 0 || strcasecmp(rtype, "interleaved") == 0)
                is_neox = 0;
            else if (strcasecmp(rtype, "neox") == 0)
                is_neox = 1;
        } else if (gguf_get_u32(g, "dflash.rope.type", &u)) {
            if (u == 0) is_neox = 0;
            else if (u == 2) is_neox = 1;
        }
        dm->rope_is_neox = is_neox;
    }
    if (gguf_get_u32(g, "tokenizer.ggml.mask_token_id", &u))
        dm->mask_token_id = (int32_t)u;
    else
        dm->mask_token_id = -1;

    int32_t swa_pat[XELLM_DSPARK_MAX_LAYERS] = { 0 };
    int n_swa_pat = gguf_get_i32_arr(g, "dflash.attention.sliding_window_pattern", swa_pat, XELLM_DSPARK_MAX_LAYERS);
    for (int l = 0; l < dm->n_layer; l++) {
        if (dm->swa_window > 0 && n_swa_pat > 0)
            dm->is_swa[l] = swa_pat[l % n_swa_pat] ? 1 : 0;
        else
            dm->is_swa[l] = (dm->swa_window > 0) ? 1 : 0;
    }

    int32_t tl[XELLM_DSPARK_MAX_TAPS] = { 0 };
    int n_tl = gguf_get_i32_arr(g, "dflash.target_layers", tl, XELLM_DSPARK_MAX_TAPS);
    if (n_tl <= 0 || n_tl > XELLM_DSPARK_MAX_TAPS) {
        snprintf(err, errcap, "dspark: invalid dflash.target_layers (count=%d)", n_tl);
        goto fail;
    }
    dm->n_target_layers = n_tl;
    for (int i = 0; i < n_tl; i++) dm->target_layers[i] = tl[i];

    /* Determine n_vocab and markov_rank from markov_w1.weight */
    const gguf_tensor *tw1 = gguf_find_tensor(g, "markov_w1.weight");
    const gguf_tensor *tw2 = gguf_find_tensor(g, "markov_w2.weight");
    if (!tw1 || !tw2 || tw1->ne[2] != 1 || tw1->ne[3] != 1 ||
        tw2->ne[2] != 1 || tw2->ne[3] != 1 || tw1->ne[1] <= 1) {
        snprintf(err, errcap, "dspark: missing markov_w1.weight / markov_w2.weight");
        goto fail;
    }
    if (!dspark_is_markov_type(tw1->type) || !dspark_is_markov_type(tw2->type)) {
        snprintf(err, errcap, "dspark: unsupported markov_w1/w2 tensor type (%d, %d)", tw1->type, tw2->type);
        goto fail;
    }
    if (tw1->ne[0] != tw2->ne[0] || tw1->ne[1] != tw2->ne[1]) {
        snprintf(err, errcap, "dspark: markov_w1/w2 shape mismatch");
        goto fail;
    }
    dm->markov_rank = (int)tw1->ne[0];
    dm->n_vocab = (int)tw1->ne[1];
    dm->markov_w1_w = tw1->data;
    dm->markov_w1_type = tw1->type;
    dm->markov_w2_w = tw2->data;
    dm->markov_w2_type = tw2->type;
    dm->markov_w2_b = load_dspark_f32(g, "markov_w2.bias", dm->n_vocab, 1, 1, err, errcap);
    if (err[0]) goto fail;

    const int E = dm->n_embd, FF = dm->n_ff;
    const int HD = dm->n_head * dm->head_dim;
    const int KVD = dm->n_kv_head * dm->head_dim;
    const int R = dm->markov_rank;

    dm->token_embd_norm = load_dspark_f32(g, "token_embd_norm.weight", E, 1, 1, err, errcap);
    if (err[0]) goto fail;
    dm->mask_embd = load_dspark_f32(g, "mask_embd.weight", E, dm->block_size - 1, 1, err, errcap);
    if (err[0]) goto fail;
    if (!dm->mask_embd && dm->mask_token_id < 0) {
        snprintf(err, errcap, "dspark: missing mask_embd.weight and tokenizer.ggml.mask_token_id");
        goto fail;
    }
    dm->output_norm = load_dspark_f32(g, "output_norm.weight", E, 1, 0, err, errcap);
    if (!dm->output_norm) goto fail;

    if (dm->is_dflash_fc) {
        if (load_dspark_mat(g, "fc.weight", n_tl * E, E, &dm->fc, err, errcap) != 0) goto fail;
        dm->enc_output_norm = load_dspark_f32(g, "enc.output_norm.weight", E, 1, 0, err, errcap);
        if (!dm->enc_output_norm) goto fail;
    }

    if (dm->has_markov_context) {
        dm->markov_ctx_mix = load_dspark_f32(g, "markov_ctx_mix.weight", n_tl, 1, 0, err, errcap);
        if (!dm->markov_ctx_mix) goto fail;
        dm->markov_ctx_norm = load_dspark_f32(g, "markov_ctx_norm.weight", E, 1, 0, err, errcap);
        if (!dm->markov_ctx_norm) goto fail;

        const gguf_tensor *tjp = gguf_find_tensor(g, "joint_proj.weight");
        int n_joint = 2 * E + 2 * R;
        if (!dspark_is_shape(tjp, n_joint, 3 * R) ||
            (tjp->type != GT_BF16 && tjp->type != GT_F32)) {
            snprintf(err, errcap, "dspark: missing or bad joint_proj.weight");
            goto fail;
        }
        dm->joint_proj_w = tjp->data;
        dm->joint_proj_type = tjp->type;
        dm->joint_proj_b = load_dspark_f32(g, "joint_proj.bias", 3 * R, 1, 0, err, errcap);
        if (!dm->joint_proj_b) goto fail;
    }

    const gguf_tensor *tcp = gguf_find_tensor(g, "conf_proj.weight");
    if (dspark_is_shape(tcp, E + R, 1) &&
        (tcp->type == GT_BF16 || tcp->type == GT_F32)) {
        dm->conf_proj_w = tcp->data;
        dm->conf_proj_type = tcp->type;
        dm->conf_proj_b = load_dspark_f32(g, "conf_proj.bias", 1, 1, 1, err, errcap);
        err[0] = '\0';
    }
    dm->conf_threshold = 0.0f;
    if (dm->conf_proj_w) {
        const char *ce = getenv("XELLM_DSPARK_CONF");
        dm->conf_threshold = (ce && ce[0]) ? (float)atof(ce) : 0.45f;
    }

    for (int l = 0; l < dm->n_layer; l++) {
        dspark_layer *L = &dm->layers[l];
        char nm[96];

        snprintf(nm, sizeof(nm), "blk.%d.attn_norm.weight", l);
        L->attn_norm = load_dspark_f32(g, nm, E, 1, 0, err, errcap);
        if (!L->attn_norm) goto fail;

        snprintf(nm, sizeof(nm), "blk.%d.attn_q_norm.weight", l);
        L->attn_q_norm = load_dspark_f32(g, nm, dm->head_dim, 1, 0, err, errcap);
        if (!L->attn_q_norm) goto fail;

        snprintf(nm, sizeof(nm), "blk.%d.attn_k_norm.weight", l);
        L->attn_k_norm = load_dspark_f32(g, nm, dm->head_dim, 1, 0, err, errcap);
        if (!L->attn_k_norm) goto fail;

        snprintf(nm, sizeof(nm), "blk.%d.ffn_norm.weight", l);
        L->ffn_norm = load_dspark_f32(g, nm, E, 1, 0, err, errcap);
        if (!L->ffn_norm) goto fail;

        if (!dm->is_dflash_fc) {
            snprintf(nm, sizeof(nm), "blk.%d.ctx_mix.weight", l);
            L->ctx_mix = load_dspark_f32(g, nm, n_tl, 1, 0, err, errcap);
            if (!L->ctx_mix) goto fail;

            snprintf(nm, sizeof(nm), "blk.%d.ctx_norm.weight", l);
            L->ctx_norm = load_dspark_f32(g, nm, E, 1, 0, err, errcap);
            if (!L->ctx_norm) goto fail;

            snprintf(nm, sizeof(nm), "blk.%d.attn_k_ctx_norm.weight", l);
            L->attn_k_ctx_norm = load_dspark_f32(g, nm, dm->head_dim, 1, 0, err, errcap);
            if (!L->attn_k_ctx_norm) goto fail;
        }

        snprintf(nm, sizeof(nm), "blk.%d.attn_q.weight", l);
        if (load_dspark_mat(g, nm, E, HD, &L->wq, err, errcap) != 0) goto fail;
        snprintf(nm, sizeof(nm), "blk.%d.attn_k.weight", l);
        if (load_dspark_mat(g, nm, E, KVD, &L->wk, err, errcap) != 0) goto fail;
        snprintf(nm, sizeof(nm), "blk.%d.attn_v.weight", l);
        if (load_dspark_mat(g, nm, E, KVD, &L->wv, err, errcap) != 0) goto fail;
        snprintf(nm, sizeof(nm), "blk.%d.attn_output.weight", l);
        if (load_dspark_mat(g, nm, HD, E, &L->wo, err, errcap) != 0) goto fail;

        if (!dm->is_dflash_fc) {
            snprintf(nm, sizeof(nm), "blk.%d.attn_k_ctx.weight", l);
            if (load_dspark_mat(g, nm, E, KVD, &L->wk_ctx, err, errcap) != 0) goto fail;
            snprintf(nm, sizeof(nm), "blk.%d.attn_v_ctx.weight", l);
            if (load_dspark_mat(g, nm, E, KVD, &L->wv_ctx, err, errcap) != 0) goto fail;
        }

        snprintf(nm, sizeof(nm), "blk.%d.ffn_gate.weight", l);
        if (load_dspark_mat(g, nm, E, FF, &L->ffn_gate, err, errcap) != 0) goto fail;
        snprintf(nm, sizeof(nm), "blk.%d.ffn_up.weight", l);
        if (load_dspark_mat(g, nm, E, FF, &L->ffn_up, err, errcap) != 0) goto fail;
        snprintf(nm, sizeof(nm), "blk.%d.ffn_down.weight", l);
        if (load_dspark_mat(g, nm, FF, E, &L->ffn_down, err, errcap) != 0) goto fail;
    }

    return dm;

fail:
    xellm_dspark_free(dm);
    return NULL;
}

static void free_dspark_mat(dspark_mat *m) {
    free(m->qs);
    free(m->d);
    m->qs = NULL;
    m->d = NULL;
}

void xellm_dspark_free(xellm_dspark_model *dm) {
    if (!dm) return;
    free_dspark_mat(&dm->fc);
    for (int l = 0; l < dm->n_layer; l++) {
        dspark_layer *L = &dm->layers[l];
        free_dspark_mat(&L->wq);
        free_dspark_mat(&L->wk);
        free_dspark_mat(&L->wv);
        free_dspark_mat(&L->wo);
        free_dspark_mat(&L->wk_ctx);
        free_dspark_mat(&L->wv_ctx);
        free_dspark_mat(&L->ffn_gate);
        free_dspark_mat(&L->ffn_up);
        free_dspark_mat(&L->ffn_down);
    }
    gguf_close(&dm->gf);
    free(dm);
}

/* ---------- Per-session state ---------- */

xellm_dspark_state *xellm_dspark_state_new(const xellm_dspark_model *dm, int ctx) {
    if (!dm || ctx <= 0) return NULL;
    xellm_dspark_state *ds = calloc(1, sizeof(*ds));
    if (!ds) return NULL;
    ds->model = dm;
    ds->ctx = ctx;
    ds->pos = 0;

    const int E = dm->n_embd, FF = dm->n_ff, B = dm->block_size;
    const int HD = dm->n_head * dm->head_dim;
    const int KVD = dm->n_kv_head * dm->head_dim;

    for (int l = 0; l < dm->n_layer; l++) {
        int cap = dm->is_swa[l] && dm->swa_window > 0 ? imin_d(ctx, dm->swa_window) : ctx;
        ds->cap_l[l] = cap;
        ds->k_cache[l] = calloc((size_t)cap * KVD, sizeof(uint16_t));
        ds->v_cache[l] = calloc((size_t)cap * KVD, sizeof(uint16_t));
        if (!ds->k_cache[l] || !ds->v_cache[l]) goto fail;
    }

    ds->ctx_rows = B + 1;
    ds->ctx_embd = calloc((size_t)ds->ctx_rows * E, sizeof(float));
    ds->ctx_pos  = malloc((size_t)ds->ctx_rows * sizeof(int32_t));
    if (!ds->ctx_embd || !ds->ctx_pos) goto fail;
    for (int i = 0; i < ds->ctx_rows; i++) ds->ctx_pos[i] = -1;

    ds->inv_freq = malloc((size_t)(dm->head_dim / 2) * sizeof(double));
    if (!ds->inv_freq) goto fail;
    for (int j = 0; j < dm->rope_dim / 2; j++)
        ds->inv_freq[j] = pow((double)dm->rope_base, -2.0 * j / (double)dm->rope_dim);
    for (int j = dm->rope_dim / 2; j < dm->head_dim / 2; j++)
        ds->inv_freq[j] = 0.0;

    ds->act_x = malloc((size_t)B * E * sizeof(float));
    int max_w = imax_d(E, imax_d(FF, HD));
    if (dm->is_dflash_fc) max_w = imax_d(max_w, dm->n_target_layers * E);
    ds->qkv_tmp_floats = (size_t)B * (size_t)(HD + 2 * KVD + 2 * FF + 2 * E);
    ds->qkv_tmp = malloc(ds->qkv_tmp_floats * sizeof(float));
    int max_nb = (max_w + QK - 1) / QK;
    ds->qa_blocks = (size_t)B * max_nb;
    ds->act_q8 = malloc(ds->qa_blocks * sizeof(block_q8));
    ds->blk_k = malloc((size_t)B * KVD * sizeof(uint16_t));
    ds->blk_v = malloc((size_t)B * KVD * sizeof(uint16_t));
    ds->markov_logits = malloc((size_t)dm->n_vocab * sizeof(float));
    ds->markov_state = calloc((size_t)dm->markov_rank, sizeof(float));
    ds->markov_joint_in = malloc((size_t)(2 * E + 2 * dm->markov_rank) * sizeof(float));
    ds->markov_joint_out = malloc((size_t)(3 * dm->markov_rank) * sizeof(float));

    if (!ds->act_x || !ds->qkv_tmp || !ds->act_q8 || !ds->blk_k || !ds->blk_v ||
        !ds->markov_logits || !ds->markov_state || !ds->markov_joint_in || !ds->markov_joint_out)
        goto fail;

    return ds;

fail:
    xellm_dspark_state_free(ds);
    return NULL;
}

void xellm_dspark_state_free(xellm_dspark_state *ds) {
    if (!ds) return;
    for (int l = 0; l < XELLM_DSPARK_MAX_LAYERS; l++) {
        free(ds->k_cache[l]);
        free(ds->v_cache[l]);
    }
    free(ds->ctx_embd);
    free(ds->ctx_pos);
    free(ds->tap_buf);
    free(ds->inv_freq);
    free(ds->act_x);
    free(ds->qkv_tmp);
    free(ds->act_q8);
    free(ds->blk_k);
    free(ds->blk_v);
    free(ds->base_logits);
    free(ds->markov_logits);
    free(ds->markov_state);
    free(ds->markov_joint_in);
    free(ds->markov_joint_out);
    free(ds);
}

void xellm_dspark_state_reset(xellm_dspark_state *ds) {
    if (!ds) return;
    ds->pos = 0;
    for (int i = 0; i < ds->ctx_rows; i++) ds->ctx_pos[i] = -1;
}

void xellm_dspark_state_rollback(xellm_dspark_state *ds, int target_pos) {
    if (!ds) return;
    if (target_pos < 0) target_pos = 0;
    if (target_pos < ds->pos) ds->pos = target_pos;
    for (int i = 0; i < ds->ctx_rows; i++) {
        if (ds->ctx_pos[i] >= target_pos) ds->ctx_pos[i] = -1;
    }
}

int xellm_dspark_ensure_tap(xellm_dspark_state *ds, int n_tok) {
    if (!ds || n_tok <= 0) return 0;
    if (n_tok <= ds->tap_cap) return 0;
    int ncap = n_tok < 16 ? 16 : n_tok;
    size_t sz = (size_t)ncap * ds->model->n_target_layers * ds->model->n_embd * sizeof(float);
    float *nb = realloc(ds->tap_buf, sz);
    if (!nb) return -1;
    ds->tap_buf = nb;
    ds->tap_cap = ncap;
    return 0;
}

/* ---------- Parallel matmul helpers ---------- */

typedef struct {
    const xellm_engine *engine;
    const dspark_mat *mat;
    const block_q8 *act_q8;
    const float *act_f32;
    int n_tok, ld_a;
    float *out;
    int ld_y;
} dspark_mm_job;

static void dsp_mm_job(void *arg, int tid, int nth) {
    const dspark_mm_job *j = arg;
    const dspark_mat *m = j->mat;
    const int out = m->out, in = m->in, n = j->n_tok;

    if (dspark_is_repacked_type(m->type)) {
        int nb = in / QK;
        int ng = (out + 7) / 8;
        int lo_g = (ng * tid) / nth;
        int hi_g = (ng * (tid + 1)) / nth;
        size_t g_qs_b = 0, g_d_b = 0;
        mm_repack_steps(m->type, nb, &g_qs_b, &g_d_b);
        int g = lo_g;
        for (; g + 2 <= hi_g && (g + 2) * 8 <= out; g += 2) {
            mm_gemm16(j->engine, m->type, nb,
                      m->qs + (size_t)g * g_qs_b, m->d + (size_t)g * g_d_b,
                      m->qs + (size_t)(g + 1) * g_qs_b, m->d + (size_t)(g + 1) * g_d_b,
                      j->act_q8, j->ld_a, n, j->out + g * 8, j->ld_y);
        }
        for (; g < hi_g; g++) {
            int nout = imin_d(8, out - g * 8);
            mm_gemm8(j->engine, m->type, nb,
                     m->qs + (size_t)g * g_qs_b, m->d + (size_t)g * g_d_b,
                     j->act_q8, j->ld_a, n, j->out + g * 8, j->ld_y, 0, nout);
        }
    } else {
        int lo = (out * tid) / nth;
        int hi = (out * (tid + 1)) / nth;
        for (int r = lo; r < hi; r++) {
            for (int t = 0; t < n; t++) {
                const float *at = j->act_f32 + (size_t)t * j->ld_a;
                float val = 0.0f;
                if (m->type == GT_BF16)
                    val = dot_bf16_f32(in, (const uint16_t *)m->raw + (size_t)r * in, at);
                else if (m->type == GT_F16)
                    val = dot_f16_f32(in, (const uint16_t *)m->raw + (size_t)r * in, at);
                else
                    val = dot_f32((const float *)m->raw + (size_t)r * in, at, in);
                j->out[(size_t)t * j->ld_y + r] = val;
            }
        }
    }
}

static void dspark_mm(const xellm_engine *e, const dspark_mat *m, const float *fa, block_q8 *qa,
                      int n, float *y, int ld_y) {
    int nb = (m->in + QK - 1) / QK;
    int ld_a = m->in;
    if (dspark_is_repacked_type(m->type)) {
        for (int t = 0; t < n; t++)
            quantize_q8(fa + (size_t)t * m->in, qa + (size_t)t * nb, m->in);
        ld_a = nb;
    }
    dspark_mm_job j = { e, m, qa, fa, n, ld_a, y, ld_y };
    pool_run(e->pool, dsp_mm_job, &j);
}

/* ---------- Target hidden-state ingestion ---------- */

static void dspark_mix_feats(const float *feats, const float *mix, const float *norm_w,
                             int n_taps, int E, float eps, float *out) {
    memset(out, 0, (size_t)E * sizeof(float));
    for (int k = 0; k < n_taps; k++) {
        float w = mix[k];
        const float *fk = feats + (size_t)k * E;
        int i = 0;
#if defined(__AVX2__)
        __m256 vw = _mm256_set1_ps(w);
        for (; i + 8 <= E; i += 8) {
            __m256 vo = _mm256_loadu_ps(out + i);
            __m256 vf = _mm256_loadu_ps(fk + i);
            _mm256_storeu_ps(out + i, _mm256_fmadd_ps(vw, vf, vo));
        }
#endif
        for (; i < E; i++) out[i] = fmaf(w, fk[i], out[i]);
    }
    dspark_rmsnorm(out, norm_w, out, E, eps);
}

int xellm_dspark_ingest_hidden(xellm_session *s, const float *feats, int n_tok, int pos0) {
    if (!s || !s->dspark || !feats || n_tok <= 0) return -1;
    double t0 = s->engine->prof_on ? dsp_now() : 0.0;
    xellm_dspark_state *ds = s->dspark;
    const xellm_dspark_model *dm = ds->model;
    const xellm_engine *e = s->engine;
    const int E = dm->n_embd, n_taps = dm->n_target_layers;
    const int KV = dm->n_kv_head, D = dm->head_dim, KVD = KV * D;

    if (dm->has_markov_context) {
        for (int t = 0; t < n_tok; t++) {
            int pos = pos0 + t;
            int slot = pos % ds->ctx_rows;
            const float *ft = feats + (size_t)t * n_taps * E;
            dspark_mix_feats(ft, dm->markov_ctx_mix, dm->markov_ctx_norm, n_taps, E, dm->eps,
                             ds->ctx_embd + (size_t)slot * E);
            ds->ctx_pos[slot] = pos;
        }
    }

    int chunk_max = dm->block_size;
    float *cur_buf = ds->act_x;
    float *k_buf = ds->qkv_tmp;
    float *v_buf = k_buf + (size_t)chunk_max * KVD;

    for (int off = 0; off < n_tok; off += chunk_max) {
        int cn = imin_d(chunk_max, n_tok - off);
        if (dm->is_dflash_fc) {
            const float *ft = feats + (size_t)off * n_taps * E;
            dspark_mm(e, &dm->fc, ft, ds->act_q8, cn, cur_buf, E);
            for (int t = 0; t < cn; t++)
                dspark_rmsnorm(cur_buf + (size_t)t * E, dm->enc_output_norm,
                               cur_buf + (size_t)t * E, E, dm->eps);
        }
        for (int l = 0; l < dm->n_layer; l++) {
            const dspark_layer *L = &dm->layers[l];
            if (!dm->is_dflash_fc) {
                for (int t = 0; t < cn; t++) {
                    const float *ft = feats + (size_t)(off + t) * n_taps * E;
                    dspark_mix_feats(ft, L->ctx_mix, L->ctx_norm, n_taps, E, dm->eps,
                                     cur_buf + (size_t)t * E);
                }
                dspark_mm(e, &L->wk_ctx, cur_buf, ds->act_q8, cn, k_buf, KVD);
                dspark_mm(e, &L->wv_ctx, cur_buf, ds->act_q8, cn, v_buf, KVD);
            } else {
                dspark_mm(e, &L->wk, cur_buf, ds->act_q8, cn, k_buf, KVD);
                dspark_mm(e, &L->wv, cur_buf, ds->act_q8, cn, v_buf, KVD);
            }

            const float *kn = dm->is_dflash_fc ? L->attn_k_norm : L->attn_k_ctx_norm;
            int cap = ds->cap_l[l];
            for (int t = 0; t < cn; t++) {
                int pos = pos0 + off + t;
                int slot = pos % cap;
                float *kt = k_buf + (size_t)t * KVD;
                const float *vt = v_buf + (size_t)t * KVD;
                for (int h = 0; h < KV; h++)
                    dspark_rmsnorm(kt + (size_t)h * D, kn, kt + (size_t)h * D, D, dm->eps);
                dspark_rope(kt, KV, D, dm->rope_dim, pos, ds->inv_freq, dm->rope_is_neox);

                uint16_t *kd = ds->k_cache[l] + (size_t)slot * KVD;
                uint16_t *vd = ds->v_cache[l] + (size_t)slot * KVD;
                for (int i = 0; i < KVD; i++) {
                    kd[i] = lf_f32_to_f16(kt[i]);
                    vd[i] = lf_f32_to_f16(vt[i]);
                }
            }
        }
    }

    ds->pos = pos0 + n_tok;
    if (s->engine->prof_on) s->engine->mtp_prof.dspark_ingest += dsp_now() - t0;
    return 0;
}

/* ---------- Joint attention (context KV + bidirectional block KV) ---------- */

typedef struct {
    const xellm_dspark_state *state;
    int layer, pos0, n_tok;
    const float *query;
    float *out;
} dspark_attn_job;

static inline void dsp_attn_accum(float *acc, const uint16_t *vh, int D, float w_old, float w_new) {
    int d = 0;
#if defined(__AVX2__) && defined(__F16C__)
    __m256 vwo = _mm256_set1_ps(w_old);
    __m256 vwn = _mm256_set1_ps(w_new);
    for (; d + 8 <= D; d += 8) {
        __m256 va = _mm256_loadu_ps(acc + d);
        __m256 vv = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(vh + d)));
        va = _mm256_fmadd_ps(vwn, vv, _mm256_mul_ps(va, vwo));
        _mm256_storeu_ps(acc + d, va);
    }
#endif
    for (; d < D; d++)
        acc[d] = acc[d] * w_old + w_new * lf_f16_to_f32(vh[d]);
}

static void dsp_attn_job(void *arg, int tid, int nth) {
    const dspark_attn_job *j = arg;
    const xellm_dspark_state *ds = j->state;
    const xellm_dspark_model *dm = ds->model;
    const int H = dm->n_head, KV = dm->n_kv_head, D = dm->head_dim;
    const int gqa = H / KV;
    const int HD = H * D, KVD = KV * D;
    const int B = j->n_tok, pos0 = j->pos0, l = j->layer;
    const float scale = 1.0f / sqrtf((float)D);

    int k_beg = 0;
    if (dm->is_swa[l] && dm->swa_window > 0 && pos0 - (dm->swa_window - 1) > 0)
        k_beg = pos0 - (dm->swa_window - 1);
    const int k_end = pos0;
    const int cap = ds->cap_l[l];
    const uint16_t *kc = ds->k_cache[l], *vc = ds->v_cache[l];
    const uint16_t *bk = ds->blk_k, *bv = ds->blk_v;

    int total = B * H;
    int lo = (total * tid) / nth;
    int hi = (total * (tid + 1)) / nth;

    for (int idx = lo; idx < hi; idx++) {
        int t = idx / H;
        int h = idx % H;
        int kv_h = h / gqa;
        const float *qh = j->query + (size_t)t * HD + (size_t)h * D;
        float *oh = j->out + (size_t)t * HD + (size_t)h * D;

        float acc[XELLM_MAX_HEAD_DIM];
        for (int d = 0; d < D; d++) acc[d] = 0.0f;
        float m_max = -INFINITY, l_sum = 0.0f;

        /* 1. Cached context KV [k_beg .. k_end - 1] */
        for (int kp = k_beg; kp < k_end; kp++) {
            int slot = kp % cap;
            const uint16_t *kh = kc + (size_t)slot * KVD + (size_t)kv_h * D;
            const uint16_t *vh = vc + (size_t)slot * KVD + (size_t)kv_h * D;
            float s = dot_f16_f32(D, kh, qh) * scale;
            float m_new = s > m_max ? s : m_max;
            float w_old = l_sum > 0.0f ? expf(m_max - m_new) : 0.0f;
            float w_new = expf(s - m_new);
            l_sum = l_sum * w_old + w_new;
            m_max = m_new;
            dsp_attn_accum(acc, vh, D, w_old, w_new);
        }

        /* 2. Bidirectional block KV [0 .. B - 1] */
        for (int kb = 0; kb < B; kb++) {
            const uint16_t *kh = bk + (size_t)kb * KVD + (size_t)kv_h * D;
            const uint16_t *vh = bv + (size_t)kb * KVD + (size_t)kv_h * D;
            float s = dot_f16_f32(D, kh, qh) * scale;
            float m_new = s > m_max ? s : m_max;
            float w_old = l_sum > 0.0f ? expf(m_max - m_new) : 0.0f;
            float w_new = expf(s - m_new);
            l_sum = l_sum * w_old + w_new;
            m_max = m_new;
            dsp_attn_accum(acc, vh, D, w_old, w_new);
        }

        float inv = l_sum > 0.0f ? 1.0f / l_sum : 0.0f;
        for (int d = 0; d < D; d++) oh[d] = acc[d] * inv;
    }
}

/* ---------- Target LM head matmul (no extra rmsnorm, no softcap) ---------- */

typedef struct {
    const xellm_model *model;
    const xellm_engine *engine;
    const float *input;
    const block_q8 *input_q8;
    const block_q8K *input_q8k;
    int n_tok, n_embd, n_vocab, stride_y;
    float *out;
} dspark_head_job;

static void dsp_head_job(void *arg, int tid, int nth) {
    const dspark_head_job *j = arg;
    const xellm_model *m = j->model;
    const xellm_engine *e = j->engine;
    const qmat *qm = &m->output_qm;
    const int E = j->n_embd, V = j->n_vocab, n = j->n_tok;
    const int etype = m->output_w ? m->output_type : m->embd_type;
    const void *w_raw = m->output_w ? m->output_w : m->embd;
    const int nb = E / QK, nbk = E / 256;

    if (qm->qs && qm->d && !qm->had_block && !e->fp16 && qm->in == E && qm->out >= V &&
        ((etype == GT_Q4_0 && e->gemm16 && e->gemm8) ||
         etype == GT_Q8_0 || etype == GT_Q6_K || etype == GT_Q4_K ||
         etype == GT_Q5_K || etype == GT_Q4_1 || etype == GT_IQ4_NL ||
         etype == GT_NVFP4 || etype == GT_PTQ1_0)) {
        int ng = (V + 7) / 8;
        int lo_g = (ng * tid) / nth, hi_g = (ng * (tid + 1)) / nth;
        size_t g_qs_b = 0, g_d_b = 0;
        mm_repack_steps(etype, nb, &g_qs_b, &g_d_b);
        int g = lo_g;
        for (; g + 2 <= hi_g && (g + 2) * 8 <= V; g += 2) {
            mm_gemm16(e, etype, nb,
                      qm->qs + (size_t)g * g_qs_b, qm->d + (size_t)g * g_d_b,
                      qm->qs + (size_t)(g + 1) * g_qs_b, qm->d + (size_t)(g + 1) * g_d_b,
                      j->input_q8, nb, n, j->out + g * 8, j->stride_y);
        }
        for (; g < hi_g; g++) {
            int nout = imin_d(8, V - g * 8);
            mm_gemm8(e, etype, nb,
                     qm->qs + (size_t)g * g_qs_b, qm->d + (size_t)g * g_d_b,
                     j->input_q8, nb, n, j->out + g * 8, j->stride_y, 0, nout);
        }
        return;
    }

    int lo = (V * tid) / nth, hi = (V * (tid + 1)) / nth;
    if (etype == GT_F32 || e->fp16) {
        for (int r = lo; r < hi; r++) {
            for (int t = 0; t < n; t++) {
                float val = 0.0f;
                if (etype == GT_F32)
                    val = dot_f32((const float *)w_raw + (size_t)r * E, j->input + (size_t)t * E, E);
                else if (etype == GT_Q4_0)
                    val = dot_q4_0_f32(nb, (const block_q4_0 *)w_raw + (size_t)r * nb, j->input + (size_t)t * E);
                else if (etype == GT_Q8_0)
                    val = dot_q8_0_f32(nb, (const block_q8_0 *)w_raw + (size_t)r * nb, j->input + (size_t)t * E);
                else if (etype == GT_IQ4_NL)
                    val = dot_iq4_nl_f32(nb, (const block_iq4_nl *)w_raw + (size_t)r * nb, j->input + (size_t)t * E);
                j->out[(size_t)t * j->stride_y + r] = val;
            }
        }
    } else if (etype == GT_Q4_0) {
        for (int r = lo; r < hi; r++) {
            const block_q4_0 *wr = (const block_q4_0 *)w_raw + (size_t)r * nb;
            for (int t = 0; t < n; t++)
                j->out[(size_t)t * j->stride_y + r] = e->dot(nb, wr, j->input_q8 + (size_t)t * nb);
        }
    } else if (etype == GT_Q8_0) {
        for (int r = lo; r < hi; r++) {
            const block_q8_0 *wr = (const block_q8_0 *)w_raw + (size_t)r * nb;
            for (int t = 0; t < n; t++)
                j->out[(size_t)t * j->stride_y + r] = dot_q8_0_q8(nb, wr, j->input_q8 + (size_t)t * nb);
        }
    } else if (etype == GT_IQ4_NL) {
        for (int r = lo; r < hi; r++) {
            const block_iq4_nl *wr = (const block_iq4_nl *)w_raw + (size_t)r * nb;
            for (int t = 0; t < n; t++)
                j->out[(size_t)t * j->stride_y + r] = dot_iq4_nl_q8(nb, wr, j->input_q8 + (size_t)t * nb);
        }
    } else if (etype == GT_Q6_K) {
        for (int r = lo; r < hi; r++) {
            const block_q6_K *wr = (const block_q6_K *)w_raw + (size_t)r * nbk;
            for (int t = 0; t < n; t++)
                j->out[(size_t)t * j->stride_y + r] = dot_q6_K_q8K(nbk, wr, j->input_q8k + (size_t)t * nbk);
        }
    }
}

static int dspark_gpu_head_enabled(const xellm_engine *e) {
    static int init = 0, val = 1;
    if (!init) {
        const char *env = getenv("XELLM_DSPARK_HEAD_GPU");
        if (env && env[0] == '0') val = 0;
        init = 1;
    }
    return val && xellm_engine_gpu_active(e);
}

static const float *dspark_target_head(xellm_session *s, const float *hidden, int n_tok, int V_out, float *y) {
    xellm_engine *e = s->engine;
    const xellm_model *m = e->model;
    const int E = m->cfg.n_embd, nb = E / QK, nbk = E / 256;
    const int etype = m->output_w ? m->output_type : m->embd_type;
    const qmat *qm = &m->output_qm;

    if (dspark_gpu_head_enabled(e) && e->act_f16 && !e->fp16 && !qm->had_block &&
        e->ha_is_gpu && m->repack_is_gpu && qm->qs && qm->d &&
        qm->in == E && qm->out >= V_out &&
        n_tok <= e->max_batch && E <= e->maxk &&
        (etype == GT_Q4_0 || etype == GT_Q4_1 || etype == GT_Q5_K ||
         etype == GT_Q6_K || etype == GT_Q8_0 || etype == GT_IQ4_NL ||
         etype == GT_NVFP4 || etype == GT_PTQ1_0)) {
        const size_t count = (size_t)n_tok * qm->out;
        if (count <= SIZE_MAX / sizeof(float) && count > e->head_logits_cap) {
            int is_gpu = 0;
            float *buf = xellm_gpu_alloc_host(count * sizeof(float), 4096, &is_gpu);
            if (buf && is_gpu) {
                xellm_gpu_free_host(e->head_logits, e->head_logits_is_gpu);
                e->head_logits = buf; e->head_logits_is_gpu = is_gpu;
                e->head_logits_cap = count;
            } else {
                xellm_gpu_free_host(buf, is_gpu);
            }
        }
        if (count <= e->head_logits_cap) {
            uint16_t *ha = (uint16_t *)e->act_f16_buf;
            const size_t n_elem = (size_t)n_tok * E;
            for (size_t i = 0; i < n_elem; i++) ha[i] = lf_f32_to_f16(hidden[i]);
            mm_task task = { qm, e->head_logits, qm->out };
            if (xellm_gpu_mm_q_f16_async(e->gpu, &task, 1, e->act_f16_buf, E, n_tok) == 0 &&
                xellm_gpu_sync(e->gpu) == 0) {
                if (V_out == qm->out) {
                    return e->head_logits;
                }
                for (int t = 0; t < n_tok; t++)
                    memcpy(y + (size_t)t * V_out, e->head_logits + (size_t)t * qm->out, (size_t)V_out * sizeof(float));
                return y;
            }
        }
    }

    block_q8 *xq = NULL;
    block_q8K *xk = NULL;
    const int use_qm = (qm->qs && qm->d && !qm->had_block && !e->fp16 && qm->in == E && qm->out >= V_out &&
                        ((etype == GT_Q4_0 && e->gemm16 && e->gemm8) ||
                         etype == GT_Q8_0 || etype == GT_Q6_K || etype == GT_Q4_K ||
                         etype == GT_Q5_K || etype == GT_Q4_1 || etype == GT_IQ4_NL ||
                         etype == GT_NVFP4 || etype == GT_PTQ1_0));
    if (!e->fp16 && etype != GT_F32) {
        if (etype == GT_Q6_K && !use_qm) {
            xk = (block_q8K *)e->head_q8; /* Note: e->head_q8 is 1 token, allocate or use ds->qa if fits */
            if ((size_t)n_tok * nbk * sizeof(block_q8K) <= s->dspark->qa_blocks * sizeof(block_q8))
                xk = (block_q8K *)s->dspark->act_q8;
            else
                xk = malloc((size_t)n_tok * nbk * sizeof(block_q8K));
            for (int t = 0; t < n_tok; t++) quantize_q8K(hidden + (size_t)t * E, xk + (size_t)t * nbk, E);
        } else {
            xq = s->dspark->act_q8;
            for (int t = 0; t < n_tok; t++) quantize_q8(hidden + (size_t)t * E, xq + (size_t)t * nb, E);
        }
    }
    dspark_head_job j = { m, e, hidden, xq, xk, n_tok, E, V_out, V_out, y };
    pool_run(e->pool, dsp_head_job, &j);
    if (xk && xk != (block_q8K *)e->head_q8 && xk != (block_q8K *)s->dspark->act_q8) free(xk);
    return y;
}

/* ---------- BF16/F32/Quantized Markov head kernels ---------- */

typedef struct {
    const xellm_engine *engine;
    const void *weights;
    int type;
    const float *in;
    const block_q8 *in_q8;
    const block_q8K *in_q8k;
    const float *bias;
    const float *base;
    float *out;
    int in_dim, out_dim;
    float softcap;
} dspark_bf16_job;

static void dsp_bf16_job(void *arg, int tid, int nth) {
    const dspark_bf16_job *j = arg;
    int lo = (j->out_dim * tid) / nth;
    int hi = (j->out_dim * (tid + 1)) / nth;
    const int K = j->in_dim;
    const int nb = K / QK, nbk = K / 256;
    const float sc = j->softcap, inv_sc = sc > 0.0f ? 1.0f / sc : 0.0f;

    for (int r = lo; r < hi; r++) {
        float val = 0.0f;
        switch (j->type) {
        case GT_BF16:
            val = dot_bf16_f32(K, (const uint16_t *)j->weights + (size_t)r * K, j->in);
            break;
        case GT_F32:
            val = dot_f32((const float *)j->weights + (size_t)r * K, j->in, K);
            break;
        case GT_Q4_0:
            val = j->engine->dot(nb, (const block_q4_0 *)j->weights + (size_t)r * nb, j->in_q8);
            break;
        case GT_Q8_0:
            val = dot_q8_0_q8(nb, (const block_q8_0 *)j->weights + (size_t)r * nb, j->in_q8);
            break;
        case GT_Q4_K:
            val = dot_q4_K_q8(nb, (const block_q4_K *)j->weights + (size_t)r * nbk, j->in_q8);
            break;
        case GT_Q6_K:
            val = dot_q6_K_q8K(nbk, (const block_q6_K *)j->weights + (size_t)r * nbk, j->in_q8k);
            break;
        default:
            break;
        }
        if (j->bias) val += j->bias[r];
        if (j->base) val += j->base[r];
        if (sc > 0.0f) val = sc * tanhf(val * inv_sc);
        j->out[r] = val;
    }
}

static void dspark_markov_row_dequant(int type, const void *w, int row, int R, float *out) {
    switch (type) {
    case GT_BF16: {
        const uint16_t *src = (const uint16_t *)w + (size_t)row * R;
        for (int r = 0; r < R; r++) out[r] = bf16_to_f32(src[r]);
        break;
    }
    case GT_F32:
        memcpy(out, (const float *)w + (size_t)row * R, (size_t)R * sizeof(float));
        break;
    case GT_Q4_0:
        dequant_row_q4_0((const block_q4_0 *)w + (size_t)row * (R / QK), out, R);
        break;
    case GT_Q8_0:
        dequant_row_q8_0((const block_q8_0 *)w + (size_t)row * (R / QK), out, R);
        break;
    case GT_Q4_K:
        dequant_row_q4_K((const block_q4_K *)w + (size_t)row * (R / 256), out, R);
        break;
    case GT_Q6_K:
        dequant_row_q6_K((const block_q6_K *)w + (size_t)row * (R / 256), out, R);
        break;
    default:
        memset(out, 0, (size_t)R * sizeof(float));
        break;
    }
}

/* ---------- DSpark draft forward ---------- */

int xellm_dspark_draft(xellm_session *s, int32_t last_tok, int max_draft, int32_t *draft_out) {
    if (!s || !s->dspark || !draft_out || max_draft <= 0) return 0;
    xellm_dspark_state *ds = s->dspark;
    const xellm_dspark_model *dm = ds->model;
    const xellm_engine *e = s->engine;
    const xellm_model *m = e->model;
    pool *p = e->pool;

    if (ds->pos != s->pos || s->pos <= 0) return 0;
    if (last_tok < 0 || last_tok >= m->cfg.n_vocab) return 0;

    const int E = dm->n_embd, FF = dm->n_ff;
    const int H = dm->n_head, KV = dm->n_kv_head, D = dm->head_dim;
    const int HD = H * D, KVD = KV * D;
    const int pos0 = s->pos;

    const float *f_rnn = NULL;
    if (dm->has_markov_context) {
        int slot = (pos0 - 1) % ds->ctx_rows;
        if (ds->ctx_pos[slot] != pos0 - 1) return 0;
        f_rnn = ds->ctx_embd + (size_t)slot * E;
    }

    int n_draft = imin_d(max_draft, dm->block_size - 1);
    if (n_draft <= 0) return 0;
    const int B = n_draft + 1;

    const int pr = s->engine->prof_on;
    double t0 = pr ? dsp_now() : 0.0;

    /* 1. Build block input [anchor, mask_1 .. mask_{B-1}] */
    float escale = m->cfg.embd_scale != 0.0f ? m->cfg.embd_scale : 1.0f;
    ops_embed_raw_to(m, &last_tok, 1, escale, ds->act_x, E);
    if (dm->token_embd_norm)
        dspark_rmsnorm(ds->act_x, dm->token_embd_norm, ds->act_x, E, dm->eps);
    if (dm->mask_embd) {
        for (int i = 1; i < B; i++)
            memcpy(ds->act_x + (size_t)i * E, dm->mask_embd + (size_t)(i - 1) * E, (size_t)E * sizeof(float));
    } else {
        int32_t mid = dm->mask_token_id;
        ops_embed_raw_to(m, &mid, 1, escale, ds->act_x + E, E);
        if (dm->token_embd_norm)
            dspark_rmsnorm(ds->act_x + E, dm->token_embd_norm, ds->act_x + E, E, dm->eps);
        for (int i = 2; i < B; i++)
            memcpy(ds->act_x + (size_t)i * E, ds->act_x + E, (size_t)E * sizeof(float));
    }

    float *norm_buf = ds->qkv_tmp;
    float *q_buf    = norm_buf + (size_t)B * E;
    float *k_buf    = q_buf    + (size_t)B * HD;
    float *v_buf    = k_buf    + (size_t)B * KVD;
    float *ao_buf   = v_buf    + (size_t)B * KVD;
    float *ffn_g    = q_buf;
    float *ffn_u    = ffn_g    + (size_t)B * FF;

    /* 2. Run DFlash backbone */
    for (int l = 0; l < dm->n_layer; l++) {
        const dspark_layer *L = &dm->layers[l];
        for (int t = 0; t < B; t++)
            dspark_rmsnorm(ds->act_x + (size_t)t * E, L->attn_norm, norm_buf + (size_t)t * E, E, dm->eps);

        dspark_mm(e, &L->wq, norm_buf, ds->act_q8, B, q_buf, HD);
        dspark_mm(e, &L->wk, norm_buf, ds->act_q8, B, k_buf, KVD);
        dspark_mm(e, &L->wv, norm_buf, ds->act_q8, B, v_buf, KVD);

        for (int t = 0; t < B; t++) {
            float *qt = q_buf + (size_t)t * HD;
            float *kt = k_buf + (size_t)t * KVD;
            const float *vt = v_buf + (size_t)t * KVD;
            for (int h = 0; h < H; h++)
                dspark_rmsnorm(qt + (size_t)h * D, L->attn_q_norm, qt + (size_t)h * D, D, dm->eps);
            for (int h = 0; h < KV; h++)
                dspark_rmsnorm(kt + (size_t)h * D, L->attn_k_norm, kt + (size_t)h * D, D, dm->eps);
            dspark_rope(qt, H,  D, dm->rope_dim, pos0 + t, ds->inv_freq, dm->rope_is_neox);
            dspark_rope(kt, KV, D, dm->rope_dim, pos0 + t, ds->inv_freq, dm->rope_is_neox);

            uint16_t *bk = ds->blk_k + (size_t)t * KVD;
            uint16_t *bv = ds->blk_v + (size_t)t * KVD;
            for (int i = 0; i < KVD; i++) {
                bk[i] = lf_f32_to_f16(kt[i]);
                bv[i] = lf_f32_to_f16(vt[i]);
            }
        }

        dspark_attn_job aj = { ds, l, pos0, B, q_buf, ao_buf };
        pool_run(p, dsp_attn_job, &aj);

        dspark_mm(e, &L->wo, ao_buf, ds->act_q8, B, norm_buf, E);
        for (int i = 0; i < B * E; i++) ds->act_x[i] += norm_buf[i];

        for (int t = 0; t < B; t++)
            dspark_rmsnorm(ds->act_x + (size_t)t * E, L->ffn_norm, norm_buf + (size_t)t * E, E, dm->eps);

        dspark_mm(e, &L->ffn_gate, norm_buf, ds->act_q8, B, ffn_g, FF);
        dspark_mm(e, &L->ffn_up,   norm_buf, ds->act_q8, B, ffn_u, FF);
        for (int i = 0; i < B * FF; i++) {
            float g = ffn_g[i];
            ffn_g[i] = (g / (1.0f + expf(-g))) * ffn_u[i];
        }
        dspark_mm(e, &L->ffn_down, ffn_g, ds->act_q8, B, norm_buf, E);
        for (int i = 0; i < B * E; i++) ds->act_x[i] += norm_buf[i];
    }

    const int head_off = dm->sample_from_anchor ? 0 : 1;
    for (int t = head_off; t < head_off + n_draft; t++)
        dspark_rmsnorm(ds->act_x + (size_t)t * E, dm->output_norm, ds->act_x + (size_t)t * E, E, dm->eps);

    double t1 = pr ? dsp_now() : 0.0;
    if (pr) s->engine->mtp_prof.dspark_backbone += t1 - t0;

    /* 3. Batched target LM head on draft positions */
    int V_eff = imin_d(dm->n_vocab, m->cfg.n_vocab);
    size_t need_logits = (size_t)n_draft * V_eff;
    if (need_logits > ds->base_logits_floats) {
        float *nb = realloc(ds->base_logits, need_logits * sizeof(float));
        if (!nb) return 0;
        ds->base_logits = nb;
        ds->base_logits_floats = need_logits;
    }
    const float *base_logits = dspark_target_head(s, ds->act_x + (size_t)head_off * E, n_draft, V_eff, ds->base_logits);

    double t2 = pr ? dsp_now() : 0.0;
    if (pr) s->engine->mtp_prof.dspark_head += t2 - t1;

    /* 4. Sequential Markov context RNN / bigram head over i = 0..n_draft-1 */
    const int R = dm->markov_rank;
    memset(ds->markov_state, 0, (size_t)R * sizeof(float));
    int32_t prev = last_tok;
    int drafted = 0;

    for (int i = 0; i < n_draft; i++) {
        float *w1_prev = ds->markov_joint_in + R;
        dspark_markov_row_dequant(dm->markov_w1_type, dm->markov_w1_w, prev, R, w1_prev);

        if (i > 0 && dm->conf_proj_w && dm->conf_threshold > 0.0f) {
            const float *hi = ds->act_x + (size_t)(head_off + i) * E;
            float clog = dm->conf_proj_b ? dm->conf_proj_b[0] : 0.0f;
            if (dm->conf_proj_type == GT_BF16) {
                const uint16_t *cw = (const uint16_t *)dm->conf_proj_w;
                clog += dot_bf16_f32(E, cw, hi) + dot_bf16_f32(R, cw + E, w1_prev);
            } else {
                const float *cw = (const float *)dm->conf_proj_w;
                clog += dot_f32(cw, hi, E) + dot_f32(cw + E, w1_prev, R);
            }
            float conf = 1.0f / (1.0f + expf(-clog));
            if (conf < dm->conf_threshold) break;
        }

        const float *w2_in = w1_prev;
        if (dm->has_markov_context) {
            memcpy(ds->markov_joint_in, ds->markov_state, (size_t)R * sizeof(float));
            memcpy(ds->markov_joint_in + 2 * R, ds->act_x + (size_t)(head_off + i) * E, (size_t)E * sizeof(float));
            memcpy(ds->markov_joint_in + 2 * R + E, f_rnn, (size_t)E * sizeof(float));

            dspark_bf16_job jj = {
                e, dm->joint_proj_w, dm->joint_proj_type,
                ds->markov_joint_in, NULL, NULL, dm->joint_proj_b, NULL,
                ds->markov_joint_out, 2 * R + 2 * E, 3 * R, 0.0f
            };
            pool_run(p, dsp_bf16_job, &jj);

            float *markov = ds->markov_joint_out + 2 * R;
            for (int r = 0; r < R; r++) {
                float g = 1.0f / (1.0f + expf(-ds->markov_joint_out[r]));
                float c = tanhf(ds->markov_joint_out[R + r]);
                ds->markov_state[r] = c + g * (ds->markov_state[r] - c);
                markov[r] = tanhf(markov[r]);
            }
            w2_in = markov;
        }

        block_q8 *mq8 = NULL;
        block_q8K *mq8k = NULL;
        if (dm->markov_w2_type == GT_Q4_0 || dm->markov_w2_type == GT_Q8_0 || dm->markov_w2_type == GT_Q4_K) {
            mq8 = ds->act_q8;
            quantize_q8(w2_in, mq8, R);
        } else if (dm->markov_w2_type == GT_Q6_K) {
            mq8k = (block_q8K *)ds->act_q8;
            quantize_q8K(w2_in, mq8k, R);
        }

        dspark_bf16_job w2j = {
            e, dm->markov_w2_w, dm->markov_w2_type,
            w2_in, mq8, mq8k, dm->markov_w2_b, base_logits + (size_t)i * V_eff,
            ds->markov_logits, R, V_eff, dm->final_logit_softcap
        };
        pool_run(p, dsp_bf16_job, &w2j);

        int best = 0;
        float best_v = ds->markov_logits[0];
        for (int v = 1; v < V_eff; v++) {
            if (ds->markov_logits[v] > best_v) {
                best_v = ds->markov_logits[v];
                best = v;
            }
        }
        prev = best;
        draft_out[i] = prev;
        drafted = i + 1;
    }

    if (pr) {
        s->engine->mtp_prof.dspark_markov += dsp_now() - t2;
        s->engine->mtp_prof.dspark_rounds++;
    }
    return drafted;
}

static int has_ci_q8(const char *s, size_t len) {
    for (size_t i = 0; i + 1 < len; i++) {
        if ((s[i] == 'q' || s[i] == 'Q') && s[i + 1] == '8') return 1;
    }
    return 0;
}

int xellm_find_spec_gguf(const char *model_path, const char *prefix, char *out, size_t cap) {
    if (!model_path || !*model_path || !prefix || !*prefix || !out || cap == 0) return -1;
    const char *sl = strrchr(model_path, '/');
    char dir[1024];
    if (sl) {
        size_t dlen = (size_t)(sl - model_path);
        if (dlen == 0) {
            strcpy(dir, "/");
        } else {
            if (dlen >= sizeof dir) return -1;
            memcpy(dir, model_path, dlen);
            dir[dlen] = '\0';
        }
    } else {
        strcpy(dir, ".");
    }
    DIR *d = opendir(dir);
    if (!d) return -1;

    const char *mbase = sl ? sl + 1 : model_path;
    size_t mlen = strlen(mbase);
    size_t mstem_len = mlen;
    if (mlen > 5 && strcasecmp(mbase + mlen - 5, ".gguf") == 0) {
        mstem_len = mlen - 5;
    }
    size_t plen = strlen(prefix);

    struct dirent *de;
    char best[512] = { 0 };
    int best_score = -1;
    while ((de = readdir(d)) != NULL) {
        size_t nl = strlen(de->d_name);
        if (nl <= plen + 5) continue;
        if (strncasecmp(de->d_name, prefix, plen) != 0) continue;
        if (strcasecmp(de->d_name + nl - 5, ".gguf") != 0) continue;

        char cand[1536];
        int cn = (strcmp(dir, "/") == 0)
            ? snprintf(cand, sizeof cand, "/%s", de->d_name)
            : snprintf(cand, sizeof cand, "%s/%s", dir, de->d_name);
        if (cn < 0 || (size_t)cn >= sizeof cand) continue;
        if (access(cand, R_OK) != 0) continue;

        const char *cstem = de->d_name + plen;
        size_t clen = nl - plen - 5;
        size_t common = 0;
        while (common < clen && common < mstem_len &&
               tolower((unsigned char)cstem[common]) == tolower((unsigned char)mbase[common])) {
            common++;
        }
        if (common < 3) common = 0;

        int score = (int)common * 10 + (has_ci_q8(cstem, clen) ? 4 : 0);
        if (score > best_score || (score == best_score && strcmp(de->d_name, best) < 0)) {
            best_score = score;
            snprintf(best, sizeof best, "%s", de->d_name);
        }
    }
    closedir(d);
    if (best_score < 0) return -1;
    int wn = (strcmp(dir, "/") == 0)
        ? snprintf(out, cap, "/%s", best)
        : snprintf(out, cap, "%s/%s", dir, best);
    if (wn < 0 || (size_t)wn >= cap) return -1;
    return 0;
}

int xellm_session_attach_dspark(xellm_session *s, const xellm_dspark_model *dm) {
    if (!s || !s->engine || !s->engine->model) return -1;
    xellm_dspark_state_free(s->dspark);
    s->dspark = NULL;
    s->dspark_tap_pos0 = 0;
    s->dspark_tap_n = 0;
    if (!dm) return 0;
    if (s->amd) return -1;
    const xellm_config *c = &s->engine->model->cfg;
    if (dm->n_embd != c->n_embd) return -1;
    for (int k = 0; k < dm->n_target_layers; k++) {
        if (dm->target_layers[k] < 0 || dm->target_layers[k] > c->n_layer) return -1;
    }
    s->dspark = xellm_dspark_state_new(dm, s->ctx);
    return s->dspark ? 0 : -1;
}

int xellm_session_has_dspark(const xellm_session *s) {
    return (s && s->dspark) ? 1 : 0;
}

int xellm_dspark_default_draft(const xellm_session *s) {
    if (!s || !s->dspark || !s->dspark->model) return 0;
    const xellm_dspark_model *dm = s->dspark->model;
    int d = dm->block_size - 1;
    if (dm->conf_proj_w) return d > 8 ? 8 : d;
    return d > 3 ? 3 : d;
}

void xellm_dspark_on_accept(xellm_session *s, int n_accept) {
    if (!s || !s->dspark || s->dspark_tap_n <= 0 || n_accept <= 0) return;
    int keep = n_accept < s->dspark_tap_n ? n_accept : s->dspark_tap_n;
    xellm_dspark_ingest_hidden(s, s->dspark->tap_buf, keep, s->dspark_tap_pos0);
    s->dspark_tap_n = 0;
}
