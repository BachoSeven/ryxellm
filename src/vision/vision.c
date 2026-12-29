#define _POSIX_C_SOURCE 200809L
#include "vision.h"
#include "vision_int.h"
#include <strings.h>
#include <dirent.h>
#include <math.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int bind_vis_mat(const gguf_file *gf, const char *name, int in, int out, vis_mat *m) {
    const gguf_tensor *t = gguf_find_tensor(gf, name);
    if (!t || t->n_dims != 2 || (int)t->ne[0] != in || (int)t->ne[1] != out)
        return -1;
    if (t->type != GT_Q4_0 && t->type != GT_Q8_0 && t->type != GT_F16 &&
        t->type != GT_BF16 && t->type != GT_F32)
        return -1;
    if ((t->type == GT_Q4_0 || t->type == GT_Q8_0) && (in % QK) != 0)
        return -1;
    m->w = t->data; m->in = in; m->out = out; m->type = (int)t->type;
    return 0;
}

static inline float vis_bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, sizeof f);
    return f;
}

static const float *bind_f32_vec(const gguf_file *gf, const char *name, int len) {
    const gguf_tensor *t = gguf_find_tensor(gf, name);
    if (!t || t->type != GT_F32 || t->n_dims != 1 || (int)t->ne[0] != len) return NULL;
    return (const float *)t->data;
}

static int kv_i32(const gguf_file *gf, const char *k, int def) {
    uint32_t u;
    return gguf_get_u32(gf, k, &u) && u <= INT_MAX ? (int)u : def;
}

static float kv_f32(const gguf_file *gf, const char *k, float def) {
    float f;
    return gguf_get_f32(gf, k, &f) ? f : def;
}


static xellm_vision *vision_open(const char *mmproj_path, int nthreads, int expect_arch,
                                 void (*load_cb)(void *user, int step, int total), void *load_user) {
    if (!mmproj_path) return NULL;
    xellm_vision *v = calloc(1, sizeof *v);
    if (!v) return NULL;
    char err[256] = { 0 };
    if (gguf_open(&v->gguf, mmproj_path, err, sizeof err) != 0) {
        free(v); return NULL;
    }
    v->gguf_open = 1;
    const gguf_file *gf = &v->gguf;
    char projector[64];
    int has_proj = gguf_get_str(gf, "clip.projector_type", projector, sizeof projector) ||
                   gguf_get_str(gf, "clip.vision.projector_type", projector, sizeof projector);
    if (has_proj && !strcmp(projector, "qwen3vl_merger"))
        v->arch = VIS_ARCH_QWEN3VL;
    else if (has_proj && !strcmp(projector, "gemma4uv"))
        v->arch = VIS_ARCH_GEMMA4;
    else if (has_proj && !strcmp(projector, "inkling2v"))
        v->arch = VIS_ARCH_INKLING2;
    else
        v->arch = VIS_ARCH_LFM3;
    if (expect_arch >= 0 && (int)v->arch != expect_arch) { xellm_vision_close(v); return NULL; }
    const int is_qwen = (v->arch == VIS_ARCH_QWEN3VL);
    const int is_gemma4 = (v->arch == VIS_ARCH_GEMMA4);
    const int is_inkling2 = (v->arch == VIS_ARCH_INKLING2);
    v->patch_size = kv_i32(gf, "clip.vision.patch_size", is_inkling2 ? 20 : 16);
    v->merge_size = kv_i32(gf, "clip.vision.spatial_merge_size", is_gemma4 ? 3 : 2);
    v->image_size = kv_i32(gf, "clip.vision.image_size", is_inkling2 ? 640 : 0);
    v->n_embd     = kv_i32(gf, "clip.vision.embedding_length", 1024);
    v->n_ff       = kv_i32(gf, "clip.vision.feed_forward_length", is_gemma4 ? 0 : (is_inkling2 ? 4096 : 2560));
    v->n_layer    = kv_i32(gf, "clip.vision.block_count", is_gemma4 ? 0 : (is_inkling2 ? 23 : 14));
    v->n_head     = kv_i32(gf, "clip.vision.attention.head_count", is_gemma4 ? 1 : 16);
    v->n_kv_head  = (is_qwen || is_inkling2) ? v->n_head : kv_i32(gf, "clip.vision.attention.head_count_kv", is_gemma4 ? 1 : 8);
    v->proj_dim   = kv_i32(gf, "clip.vision.projection_dim", is_gemma4 ? v->n_embd : 2048);
    v->min_pixels = kv_i32(gf, "clip.vision.image_min_pixels", 65536);
    v->max_pixels = kv_i32(gf, "clip.vision.image_max_pixels", 16777216);
    v->max_dim    = is_inkling2 ? v->image_size : 512;
    v->eps        = kv_f32(gf, "clip.vision.attention.layer_norm_epsilon", is_gemma4 ? 1e-6f : 1e-5f);
    const gguf_kv *ksilu = gguf_find_kv(gf, "clip.use_silu");
    v->use_silu   = (ksilu && ksilu->type == GV_BOOL) ? (int)(ksilu->val[0] != 0) : (is_inkling2 ? 0 : 1);

    for (int i = 0; i < 3; i++) {
        v->mean[i] = is_gemma4 ? 0.0f : 0.5f;
        v->std[i]  = is_gemma4 ? 1.0f : 0.5f;
    }
    const gguf_kv *kmean = gguf_find_kv(gf, "clip.vision.image_mean");
    if (kmean && kmean->type == GV_ARR && kmean->arr_type == GV_F32 && kmean->arr_n == 3)
        memcpy(v->mean, kmean->val, 3 * sizeof(float));
    const gguf_kv *kstd = gguf_find_kv(gf, "clip.vision.image_std");
    if (kstd && kstd->type == GV_ARR && kstd->arr_type == GV_F32 && kstd->arr_n == 3)
        memcpy(v->std, kstd->val, 3 * sizeof(float));

    if (is_gemma4) {
        const int model_ps = v->patch_size * v->merge_size;
        const int pdim = 3 * model_ps * model_ps;
        if (v->patch_size <= 0 || v->merge_size <= 0 || model_ps > 64 ||
            v->n_embd <= 0 || v->proj_dim <= 0 || v->n_layer != 0) {
            xellm_vision_close(v); return NULL;
        }
        v->g4_norm1_w = bind_f32_vec(gf, "v.patch_norm.1.weight", pdim);
        v->g4_norm1_b = bind_f32_vec(gf, "v.patch_norm.1.bias", pdim);
        v->g4_norm2_w = bind_f32_vec(gf, "v.patch_norm.2.weight", v->n_embd);
        v->g4_norm2_b = bind_f32_vec(gf, "v.patch_norm.2.bias", v->n_embd);
        v->g4_norm3_w = bind_f32_vec(gf, "v.patch_norm.3.weight", v->n_embd);
        v->g4_norm3_b = bind_f32_vec(gf, "v.patch_norm.3.bias", v->n_embd);
        v->patch_bias = bind_f32_vec(gf, "v.patch_embd.bias", v->n_embd);
        const gguf_tensor *pos = gguf_find_tensor(gf, "v.position_embd.weight");
        if (!v->g4_norm1_w || !v->g4_norm1_b || !v->g4_norm2_w || !v->g4_norm2_b ||
            !v->g4_norm3_w || !v->g4_norm3_b || !v->patch_bias ||
            !pos || pos->type != GT_F32 || pos->n_dims != 3 ||
            (int)pos->ne[0] != v->n_embd || pos->ne[1] <= 0 || pos->ne[1] > INT_MAX ||
            pos->ne[2] != 2 ||
            bind_vis_mat(gf, "v.patch_embd.weight", pdim, v->n_embd, &v->g4_patch_embd) ||
            bind_vis_mat(gf, "mm.input_projection.weight", v->n_embd, v->proj_dim, &v->g4_proj)) {
            xellm_vision_close(v); return NULL;
        }
        v->positions = (const float *)pos->data;
        v->g4_pos_len = (int)pos->ne[1];
        int nt = nthreads <= 0 ? pool_default_threads() : nthreads;
        v->pool = pool_create(nt, 0);
        if (!v->pool) { xellm_vision_close(v); return NULL; }
        return v;
    }

    if (v->n_head <= 0 || v->n_embd % v->n_head != 0 || v->n_layer <= 0 || v->patch_size <= 0 || v->patch_size > 32 ||
        v->merge_size <= 0 || v->merge_size > 4 || (is_qwen && v->merge_size != 2)) {
        xellm_vision_close(v); return NULL;
    }
    v->head_dim = v->n_embd / v->n_head;
    if (v->head_dim < 1 || v->head_dim > 128 || v->n_ff <= 0 ||
        v->n_kv_head <= 0 || v->n_head % v->n_kv_head ||
        v->min_pixels <= 0 || v->max_pixels < v->min_pixels) {
        xellm_vision_close(v); return NULL;
    }

    /* Dual patch embedding [16, 16, 3, E] */
    const gguf_tensor *pe0 = gguf_find_tensor(gf, "v.patch_embd.weight");
    const gguf_tensor *pe1 = gguf_find_tensor(gf, "v.patch_embd.weight.1");
    if (!pe0 || (pe0->type != GT_F16 && pe0->type != GT_BF16 && ((!is_qwen && !is_inkling2) || pe0->type != GT_F32)) || pe0->n_dims != 4 ||
        (int)pe0->ne[0] != v->patch_size || (int)pe0->ne[1] != v->patch_size ||
        (int)pe0->ne[2] != 3 || (int)pe0->ne[3] != v->n_embd) {
        xellm_vision_close(v); return NULL;
    }
    size_t pdim = (size_t)3 * v->patch_size * v->patch_size;
    size_t pe_elems = (size_t)v->n_embd * pdim;
    v->patch_w = malloc(pe_elems * sizeof(float));
    if (!v->patch_w) { xellm_vision_close(v); return NULL; }
    const int dual = pe1 && pe1->type == pe0->type && pe1->n_dims == pe0->n_dims &&
                     !memcmp(pe1->ne, pe0->ne, 4 * sizeof pe0->ne[0]) && pe1->nbytes == pe0->nbytes;
    if (is_qwen && !dual) { xellm_vision_close(v); return NULL; }
    for (size_t i = 0; i < pe_elems; i++) {
        if (pe0->type == GT_F32)
            v->patch_w[i] = ((const float *)pe0->data)[i] + (dual ? ((const float *)pe1->data)[i] : 0.0f);
        else if (pe0->type == GT_BF16)
            v->patch_w[i] = vis_bf16_to_f32(((const uint16_t *)pe0->data)[i]) +
                           (dual ? vis_bf16_to_f32(((const uint16_t *)pe1->data)[i]) : 0.0f);
        else
            v->patch_w[i] = lf_f16_to_f32(((const uint16_t *)pe0->data)[i]) +
                           (dual ? lf_f16_to_f32(((const uint16_t *)pe1->data)[i]) : 0.0f);
    }

    if (is_inkling2) {
        const gguf_tensor *pos = gguf_find_tensor(gf, "v.position_embd.weight");
        v->class_embd     = bind_f32_vec(gf, "v.class_embd", v->n_embd);
        v->class_pos_embd = bind_f32_vec(gf, "v.class_position_embd.weight", v->n_embd);
        v->pre_ln_w       = bind_f32_vec(gf, "v.pre_ln.weight", v->n_embd);
        v->pre_ln_b       = bind_f32_vec(gf, "v.pre_ln.bias", v->n_embd);
        if (!v->class_embd || !v->class_pos_embd || !v->pre_ln_w || !v->pre_ln_b ||
            !pos || pos->type != GT_F32 || pos->n_dims != 2 ||
            (int)pos->ne[0] != v->n_embd || pos->ne[1] <= 0 || pos->ne[1] > INT_MAX) {
            xellm_vision_close(v); return NULL;
        }
        v->position_side = (int)sqrt((double)pos->ne[1]);
        if ((int64_t)v->position_side * v->position_side != pos->ne[1]) {
            xellm_vision_close(v); return NULL;
        }
        v->positions = pos->data;
    } else if (is_qwen) {
        const gguf_tensor *pos = gguf_find_tensor(gf, "v.position_embd.weight");
        v->patch_bias = bind_f32_vec(gf, "v.patch_embd.bias", v->n_embd);
        if (!v->patch_bias || !pos || pos->type != GT_F32 || pos->n_dims != 2 ||
            pos->ne[0] != v->n_embd || pos->ne[1] <= 0 || pos->ne[1] > INT_MAX ||
            v->head_dim % 4) { xellm_vision_close(v); return NULL; }
        v->position_side = (int)sqrt((double)pos->ne[1]);
        if ((int64_t)v->position_side * v->position_side != pos->ne[1]) {
            xellm_vision_close(v); return NULL;
        }
        v->positions = pos->data;
    } else {
        v->embd_norm = bind_f32_vec(gf, "v.embedding_norm.weight", v->n_embd);
        if (!v->embd_norm) { xellm_vision_close(v); return NULL; }
    }

    v->layers = calloc((size_t)v->n_layer, sizeof(vis_layer));
    if (!v->layers) { xellm_vision_close(v); return NULL; }

    const int E = v->n_embd, FF = v->n_ff, KVD = v->n_kv_head * v->head_dim;
    for (int l = 0; l < v->n_layer; l++) {
        vis_layer *L = &v->layers[l];
        char nm[96];
        snprintf(nm, sizeof nm, "v.blk.%d.ln1.weight", l);
        L->ln1 = bind_f32_vec(gf, nm, E);
        snprintf(nm, sizeof nm, "v.blk.%d.ln2.weight", l);
        L->ln2 = bind_f32_vec(gf, nm, E);
        if (!L->ln1 || !L->ln2) { xellm_vision_close(v); return NULL; }

        if (is_inkling2) {
            const char *weights[] = { "attn_q", "attn_k", "attn_v", "attn_out", "ffn_up", "ffn_down" };
            vis_mat *matrices[] = { &L->wq, &L->wk, &L->wv, &L->wo, &L->ffn_up, &L->ffn_down };
            const int in[]  = { E, E, E, E, E, FF };
            const int out[] = { E, E, E, E, FF, E };
            const float **biases[] = { &L->q_b, &L->k_b, &L->v_b, &L->o_b, &L->up_b, &L->down_b };
            for (int i = 0; i < 6; i++) {
                snprintf(nm, sizeof nm, "v.blk.%d.%s.weight", l, weights[i]);
                if (bind_vis_mat(gf, nm, in[i], out[i], matrices[i])) {
                    xellm_vision_close(v); return NULL;
                }
                snprintf(nm, sizeof nm, "v.blk.%d.%s.bias", l, weights[i]);
                *biases[i] = bind_f32_vec(gf, nm, out[i]);
                if (!*biases[i]) { xellm_vision_close(v); return NULL; }
            }
            snprintf(nm, sizeof nm, "v.blk.%d.ln1.bias", l);
            L->ln1_b = bind_f32_vec(gf, nm, E);
            snprintf(nm, sizeof nm, "v.blk.%d.ln2.bias", l);
            L->ln2_b = bind_f32_vec(gf, nm, E);
            snprintf(nm, sizeof nm, "v.blk.%d.ls1.weight", l);
            L->ls1 = bind_f32_vec(gf, nm, E);
            snprintf(nm, sizeof nm, "v.blk.%d.ls2.weight", l);
            L->ls2 = bind_f32_vec(gf, nm, E);
            if (!L->ln1_b || !L->ln2_b || !L->ls1 || !L->ls2) {
                xellm_vision_close(v); return NULL;
            }
            continue;
        }

        if (is_qwen) {
            const char *weights[] = { "attn_qkv", "attn_out", "ffn_up", "ffn_down" };
            vis_mat *matrices[] = { &L->wq, &L->wo, &L->ffn_up, &L->ffn_down };
            const int in[] = { E, E, E, FF }, out[] = { 3 * E, E, FF, E };
            const float **biases[] = { &L->qkv_b, &L->o_b, &L->up_b, &L->down_b };
            for (int i = 0; i < 4; i++) {
                snprintf(nm, sizeof nm, "v.blk.%d.%s.weight", l, weights[i]);
                if (bind_vis_mat(gf, nm, in[i], out[i], matrices[i])) {
                    xellm_vision_close(v); return NULL;
                }
                snprintf(nm, sizeof nm, "v.blk.%d.%s.bias", l, weights[i]);
                *biases[i] = bind_f32_vec(gf, nm, out[i]);
                if (!*biases[i]) { xellm_vision_close(v); return NULL; }
            }
            snprintf(nm, sizeof nm, "v.blk.%d.ln1.bias", l);
            L->ln1_b = bind_f32_vec(gf, nm, E);
            snprintf(nm, sizeof nm, "v.blk.%d.ln2.bias", l);
            L->ln2_b = bind_f32_vec(gf, nm, E);
            if (!L->ln1_b || !L->ln2_b) { xellm_vision_close(v); return NULL; }
            continue;
        }

        snprintf(nm, sizeof nm, "v.blk.%d.conv2d_in_proj.weight", l);
        if (gguf_find_tensor(gf, nm)) {
            L->is_conv = 1;
            if (bind_vis_mat(gf, nm, E, 3 * E, &L->conv_in)) { xellm_vision_close(v); return NULL; }
            snprintf(nm, sizeof nm, "v.blk.%d.conv2d_out_proj.weight", l);
            if (bind_vis_mat(gf, nm, E, E, &L->conv_out)) { xellm_vision_close(v); return NULL; }
            snprintf(nm, sizeof nm, "v.blk.%d.conv2d_spatial.weight", l);
            const gguf_tensor *cs = gguf_find_tensor(gf, nm);
            if (!cs || cs->type != GT_F32 || cs->n_dims != 4 ||
                cs->ne[0] != 3 || cs->ne[1] != 3 || cs->ne[2] != 1 || (int)cs->ne[3] != E) {
                xellm_vision_close(v); return NULL;
            }
            L->conv_spatial = (const float *)cs->data;
        } else {
            L->is_conv = 0;
            snprintf(nm, sizeof nm, "v.blk.%d.attn_q.weight", l);
            if (bind_vis_mat(gf, nm, E, E, &L->wq)) { xellm_vision_close(v); return NULL; }
            snprintf(nm, sizeof nm, "v.blk.%d.attn_k.weight", l);
            if (bind_vis_mat(gf, nm, E, KVD, &L->wk)) { xellm_vision_close(v); return NULL; }
            snprintf(nm, sizeof nm, "v.blk.%d.attn_v.weight", l);
            if (bind_vis_mat(gf, nm, E, KVD, &L->wv)) { xellm_vision_close(v); return NULL; }
            snprintf(nm, sizeof nm, "v.blk.%d.attn_out.weight", l);
            if (bind_vis_mat(gf, nm, E, E, &L->wo)) { xellm_vision_close(v); return NULL; }
            snprintf(nm, sizeof nm, "v.blk.%d.attn_q_norm.weight", l);
            L->q_norm = bind_f32_vec(gf, nm, v->head_dim);
            snprintf(nm, sizeof nm, "v.blk.%d.attn_k_norm.weight", l);
            L->k_norm = bind_f32_vec(gf, nm, v->head_dim);
            if (!L->q_norm || !L->k_norm) { xellm_vision_close(v); return NULL; }
        }
        snprintf(nm, sizeof nm, "v.blk.%d.ffn_gate.weight", l);
        if (bind_vis_mat(gf, nm, E, FF, &L->ffn_gate)) { xellm_vision_close(v); return NULL; }
        snprintf(nm, sizeof nm, "v.blk.%d.ffn_up.weight", l);
        if (bind_vis_mat(gf, nm, E, FF, &L->ffn_up)) { xellm_vision_close(v); return NULL; }
        snprintf(nm, sizeof nm, "v.blk.%d.ffn_down.weight", l);
        if (bind_vis_mat(gf, nm, FF, E, &L->ffn_down)) { xellm_vision_close(v); return NULL; }
    }

    int merged_dim = E * v->merge_size * v->merge_size;
    if (is_inkling2) {
        if (bind_vis_mat(gf, "mm.1.weight", merged_dim, merged_dim, &v->mm0) ||
            bind_vis_mat(gf, "mm.2.weight", merged_dim, v->proj_dim, &v->mm2)) {
            xellm_vision_close(v); return NULL;
        }
    } else {
        v->mm_in_norm_w = bind_f32_vec(gf, is_qwen ? "v.post_ln.weight" : "mm.input_norm.weight", E);
        v->mm_in_norm_b = bind_f32_vec(gf, is_qwen ? "v.post_ln.bias" : "mm.input_norm.bias", E);
        if (!v->mm_in_norm_w || !v->mm_in_norm_b ||
            bind_vis_mat(gf, "mm.0.weight", merged_dim, merged_dim, &v->mm0) ||
            bind_vis_mat(gf, "mm.2.weight", merged_dim, v->proj_dim, &v->mm2)) {
            xellm_vision_close(v); return NULL;
        }
        v->mm0_b = bind_f32_vec(gf, "mm.0.bias", merged_dim);
        v->mm2_b = bind_f32_vec(gf, "mm.2.bias", v->proj_dim);
        if (!v->mm0_b || !v->mm2_b) { xellm_vision_close(v); return NULL; }
    }

    int nt = nthreads <= 0 ? pool_default_threads() : nthreads;
    v->pool = pool_create(nt, 0);
    if (!v->pool) { xellm_vision_close(v); return NULL; }
    v->prog_cb = load_cb;
    v->prog_user = load_user;
    xellm_vision_gpu_init(v);
    v->prog_cb = NULL;
    v->prog_user = NULL;
    return v;
}

void xellm_vision_close(xellm_vision *v) {
    if (!v) return;
    xellm_vision_gpu_free(v);
    if (v->pool) pool_destroy(v->pool);
    free(v->layers);
    free(v->patch_w);
    if (v->gguf_open) gguf_close(&v->gguf);
    free(v);
}


void xellm_vision_set_max_size(xellm_vision *v, int max_dim) {
    if (v) v->max_dim = max_dim;
}

void xellm_vision_set_progress(xellm_vision *v, void (*cb)(void *user, int step, int total), void *user) {
    if (!v) return;
    v->prog_cb = cb;
    v->prog_user = user;
}

void xellm_vision_set_abort(xellm_vision *v, const volatile sig_atomic_t *abort_flag) {
    if (v) v->abort_flag = abort_flag;
}

xellm_vision *xellm_vision_open(const char *mmproj_path, int nthreads) {
    return vision_open(mmproj_path, nthreads, -1, NULL, NULL);
}

xellm_vision *xellm_vision_open_ex(const char *mmproj_path, int nthreads,
                                   void (*load_cb)(void *user, int step, int total), void *load_user) {
    return vision_open(mmproj_path, nthreads, -1, load_cb, load_user);
}

xellm_vision *xellm_vision_open_qwen(const char *mmproj_path, int nthreads) {
    return vision_open(mmproj_path, nthreads, VIS_ARCH_QWEN3VL, NULL, NULL);
}

xellm_vision *xellm_vision_open_qwen_ex(const char *mmproj_path, int nthreads,
                                        void (*load_cb)(void *user, int step, int total), void *load_user) {
    return vision_open(mmproj_path, nthreads, VIS_ARCH_QWEN3VL, load_cb, load_user);
}

int xellm_vision_uses_mrope(const xellm_vision *v) {
    return v && v->arch == VIS_ARCH_QWEN3VL;
}

int xellm_vision_proj_dim(const xellm_vision *v) { return v ? v->proj_dim : 0; }

static int is_quant_subdir_name(const char *name) {
    if (!name || !*name || !strcmp(name, ".") || !strcmp(name, "..")) return 0;
    if (!strncasecmp(name, "UD-", 3) || !strncasecmp(name, "BF16", 4) ||
        !strncasecmp(name, "F16", 3) || !strncasecmp(name, "F32", 3) ||
        !strncasecmp(name, "FP16", 4) || !strncasecmp(name, "FP8", 3) ||
        !strncasecmp(name, "TQ", 2))
        return 1;
    if ((name[0] == 'Q' || name[0] == 'q') && name[1] >= '0' && name[1] <= '9') return 1;
    if ((name[0] == 'I' || name[0] == 'i') && (name[1] == 'Q' || name[1] == 'q') &&
        name[2] >= '0' && name[2] <= '9')
        return 1;
    return 0;
}

static int has_substr_ci(const char *hay, const char *needle) {
    size_t nlen = strlen(needle);
    for (const char *p = hay; *p; p++) {
        if (!strncasecmp(p, needle, nlen)) return 1;
    }
    return 0;
}

static int find_mmproj_in_dir(const char *dir, const char *mbase, char *out, size_t cap) {
    DIR *d = opendir(dir);
    if (!d) return -1;
    struct dirent *de;
    char best[512] = { 0 };
    int best_score = -1;
    while ((de = readdir(d)) != NULL) {
        const char *projector = strstr(de->d_name, ".mmproj");
        if (!strncmp(de->d_name, "mmproj", 6) || projector) {
            size_t nl = strlen(de->d_name);
            if (nl > 5 && strcmp(de->d_name + nl - 5, ".gguf") == 0) {
                int score = 0;
                if (projector && !strncmp(de->d_name, mbase, (size_t)(projector - de->d_name)))
                    score += 16;
                if (has_substr_ci(de->d_name, "Q8")) score += 3;
                else if (has_substr_ci(de->d_name, "F16")) score += 2;
                else if (has_substr_ci(de->d_name, "BF16")) score += 1;
                /* Prefer mmproj sharing the model family prefix (e.g. LFM3-VL-2B) */
                const char *dash = strchr(mbase, '-');
                if (dash) {
                    size_t plen = (size_t)(dash - mbase);
                    if (plen >= 3 && nl >= 7 + plen && strncmp(de->d_name + 7, mbase, plen) == 0)
                        score += 4;
                }
                if (score > best_score || (score == best_score && strcmp(de->d_name, best) < 0)) {
                    best_score = score;
                    snprintf(best, sizeof best, "%s", de->d_name);
                }
            }
        }
    }
    closedir(d);
    if (best_score < 0) return -1;
    int n = snprintf(out, cap, "%s/%s", dir, best);
    return n >= 0 && (size_t)n < cap ? 0 : -1;
}

int xellm_vision_find_mmproj(const char *model_path, char *out, size_t cap) {
    if (!model_path || !out || cap == 0) return -1;
    const char *sl = strrchr(model_path, '/');
    char dir[1024];
    if (sl) {
        size_t dlen = (size_t)(sl - model_path);
        if (dlen == 0) dlen = 1;
        if (dlen >= sizeof dir) return -1;
        memcpy(dir, model_path, dlen);
        dir[dlen] = '\0';
    } else {
        strcpy(dir, ".");
    }
    const char *mbase = sl ? sl + 1 : model_path;
    if (find_mmproj_in_dir(dir, mbase, out, cap) == 0) return 0;

    /* HuggingFace repos often place split shards in a quant subdir (e.g. .../UD-IQ4_XS/shard-00001.gguf)
     * while mmproj-*.gguf lives in the parent snapshot directory. */
    const char *psl = strrchr(dir, '/');
    if (psl && psl > dir && is_quant_subdir_name(psl + 1)) {
        char parent[1024];
        size_t plen = (size_t)(psl - dir);
        if (plen < sizeof parent) {
            memcpy(parent, dir, plen);
            parent[plen] = '\0';
            if (find_mmproj_in_dir(parent, mbase, out, cap) == 0) return 0;
        }
    }
    return -1;
}
