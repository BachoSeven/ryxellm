#include "check.h"
#include "vision.h"
#include "engine.h"
#include "model.h"
#include "synth.h"
#include "gpu.h"
#include "gguf.h"
#include "quant.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    char name[96];
    int type;
    int n_dims;
    int64_t ne[4];
    uint8_t *data;
    size_t nbytes;
    size_t offset;
} mm_ten_t;

typedef struct {
    mm_ten_t *t;
    int n, cap;
    uint32_t seed;
} mm_builder_t;

static float mm_randf(uint32_t *s, float scale) {
    *s = *s * 1664525u + 1013904223u;
    int32_t v = (int32_t)((*s >> 16) & 0x7fff) - 16384;
    return ((float)v / 16384.0f) * scale;
}

static void mm_add_tensor(mm_builder_t *b, const char *name, int type, int nd,
                          int64_t d0, int64_t d1, int64_t d2, int64_t d3,
                          float scale, float bias_val) {
    if (b->n == b->cap) {
        b->cap = b->cap ? b->cap * 2 : 64;
        b->t = realloc(b->t, (size_t)b->cap * sizeof(mm_ten_t));
    }
    mm_ten_t *t = &b->t[b->n++];
    memset(t, 0, sizeof *t);
    snprintf(t->name, sizeof t->name, "%s", name);
    t->type = type;
    t->n_dims = nd;
    t->ne[0] = d0; t->ne[1] = d1; t->ne[2] = d2; t->ne[3] = d3;
    size_t elems = (size_t)d0 * (nd > 1 ? (size_t)d1 : 1) * (nd > 2 ? (size_t)d2 : 1) * (nd > 3 ? (size_t)d3 : 1);
    if (type == GT_Q4_0) {
        size_t nb = elems / QK;
        t->nbytes = nb * sizeof(block_q4_0);
        t->data = calloc(1, t->nbytes);
        block_q4_0 *blk = (block_q4_0 *)(void *)t->data;
        for (size_t bi = 0; bi < nb; bi++) {
            float v[QK], amax = 0.0f;
            for (int j = 0; j < QK; j++) {
                v[j] = bias_val + mm_randf(&b->seed, scale);
                float av = fabsf(v[j]);
                if (av > amax) amax = av;
            }
            float d = amax / 7.0f;
            float inv = d > 0.0f ? 1.0f / d : 0.0f;
            blk[bi].d = lf_f32_to_f16(d);
            for (int j = 0; j < QK / 2; j++) {
                int q0 = (int)lroundf(v[j] * inv);
                int q1 = (int)lroundf(v[j + QK / 2] * inv);
                if (q0 < -8) q0 = -8;
                if (q0 > 7) q0 = 7;
                if (q1 < -8) q1 = -8;
                if (q1 > 7) q1 = 7;
                blk[bi].qs[j] = (uint8_t)((q0 + 8) | ((q1 + 8) << 4));
            }
        }
    } else if (type == GT_F16) {
        t->nbytes = elems * sizeof(uint16_t);
        t->data = malloc(t->nbytes);
        uint16_t *p = (uint16_t *)(void *)t->data;
        for (size_t i = 0; i < elems; i++)
            p[i] = lf_f32_to_f16(bias_val + mm_randf(&b->seed, scale));
    } else if (type == GT_BF16) {
        t->nbytes = elems * sizeof(uint16_t);
        t->data = malloc(t->nbytes);
        uint16_t *p = (uint16_t *)(void *)t->data;
        for (size_t i = 0; i < elems; i++) {
            float fv = bias_val + mm_randf(&b->seed, scale);
            uint32_t u;
            memcpy(&u, &fv, sizeof u);
            p[i] = (uint16_t)(u >> 16);
        }
    } else {
        t->nbytes = elems * sizeof(float);
        t->data = malloc(t->nbytes);
        float *p = (float *)(void *)t->data;
        for (size_t i = 0; i < elems; i++)
            p[i] = bias_val + mm_randf(&b->seed, scale);
    }
}

static void wf_u32(FILE *f, uint32_t v) { fwrite(&v, 4, 1, f); }
static void wf_i32(FILE *f, int32_t v)  { fwrite(&v, 4, 1, f); }
static void wf_u64(FILE *f, uint64_t v) { fwrite(&v, 8, 1, f); }
static void wf_str(FILE *f, const char *s) {
    uint64_t l = strlen(s);
    wf_u64(f, l);
    fwrite(s, 1, l, f);
}
static void wf_kv_str(FILE *f, const char *k, const char *v) {
    wf_str(f, k); wf_u32(f, GV_STR); wf_str(f, v);
}
static void wf_kv_i32(FILE *f, const char *k, int32_t v) {
    wf_str(f, k); wf_u32(f, GV_I32); wf_i32(f, v);
}
static void wf_kv_bool(FILE *f, const char *k, uint8_t v) {
    wf_str(f, k); wf_u32(f, GV_BOOL); fwrite(&v, 1, 1, f);
}

typedef struct { int calls, first_step, last_step, last_total, non_mono; } vis_prog_rec;

static void on_vis_prog_rec(void *user, int step, int total) {
    vis_prog_rec *r = (vis_prog_rec *)user;
    if (r->calls == 0) r->first_step = step;
    else if (step < r->last_step || total != r->last_total) r->non_mono = 1;
    r->last_step = step;
    r->last_total = total;
    r->calls++;
}

static int write_synth_inkling2(const char *path, int mat_type) {
    const int E = 64, FF = 128, H = 4, ps = 16, ms = 2, img_sz = 128;
    const int grid = img_sz / ps, pos_n = grid * grid, merged = E * ms * ms, pd = 64;
    const int n_layer = 2;
    mm_builder_t b = { .seed = 13579u };

    mm_add_tensor(&b, "v.class_embd",                 GT_F32, 1, E, 1, 1, 1, 0.1f, 0.0f);
    mm_add_tensor(&b, "v.class_position_embd.weight", GT_F32, 1, E, 1, 1, 1, 0.05f, 0.0f);
    mm_add_tensor(&b, "v.patch_embd.weight",          GT_F32, 4, ps, ps, 3, E, 0.02f, 0.0f);
    mm_add_tensor(&b, "v.position_embd.weight",       GT_F32, 2, E, pos_n, 1, 1, 0.05f, 0.0f);
    mm_add_tensor(&b, "v.pre_ln.weight",              GT_F32, 1, E, 1, 1, 1, 0.1f, 1.0f);
    mm_add_tensor(&b, "v.pre_ln.bias",                GT_F32, 1, E, 1, 1, 1, 0.05f, 0.0f);

    for (int l = 0; l < n_layer; l++) {
        char nm[96];
        snprintf(nm, sizeof nm, "v.blk.%d.ln1.weight", l);      mm_add_tensor(&b, nm, GT_F32, 1, E, 1, 1, 1, 0.1f, 1.0f);
        snprintf(nm, sizeof nm, "v.blk.%d.ln1.bias", l);        mm_add_tensor(&b, nm, GT_F32, 1, E, 1, 1, 1, 0.05f, 0.0f);
        snprintf(nm, sizeof nm, "v.blk.%d.ln2.weight", l);      mm_add_tensor(&b, nm, GT_F32, 1, E, 1, 1, 1, 0.1f, 1.0f);
        snprintf(nm, sizeof nm, "v.blk.%d.ln2.bias", l);        mm_add_tensor(&b, nm, GT_F32, 1, E, 1, 1, 1, 0.05f, 0.0f);
        snprintf(nm, sizeof nm, "v.blk.%d.ls1.weight", l);      mm_add_tensor(&b, nm, GT_F32, 1, E, 1, 1, 1, 0.05f, 0.1f);
        snprintf(nm, sizeof nm, "v.blk.%d.ls2.weight", l);      mm_add_tensor(&b, nm, GT_F32, 1, E, 1, 1, 1, 0.05f, 0.1f);
        snprintf(nm, sizeof nm, "v.blk.%d.attn_q.weight", l);   mm_add_tensor(&b, nm, mat_type, 2, E, E, 1, 1, 0.08f, 0.0f);
        snprintf(nm, sizeof nm, "v.blk.%d.attn_q.bias", l);     mm_add_tensor(&b, nm, GT_F32, 1, E, 1, 1, 1, 0.05f, 0.0f);
        snprintf(nm, sizeof nm, "v.blk.%d.attn_k.weight", l);   mm_add_tensor(&b, nm, mat_type, 2, E, E, 1, 1, 0.08f, 0.0f);
        snprintf(nm, sizeof nm, "v.blk.%d.attn_k.bias", l);     mm_add_tensor(&b, nm, GT_F32, 1, E, 1, 1, 1, 0.05f, 0.0f);
        snprintf(nm, sizeof nm, "v.blk.%d.attn_v.weight", l);   mm_add_tensor(&b, nm, mat_type, 2, E, E, 1, 1, 0.08f, 0.0f);
        snprintf(nm, sizeof nm, "v.blk.%d.attn_v.bias", l);     mm_add_tensor(&b, nm, GT_F32, 1, E, 1, 1, 1, 0.05f, 0.0f);
        snprintf(nm, sizeof nm, "v.blk.%d.attn_out.weight", l); mm_add_tensor(&b, nm, mat_type, 2, E, E, 1, 1, 0.08f, 0.0f);
        snprintf(nm, sizeof nm, "v.blk.%d.attn_out.bias", l);   mm_add_tensor(&b, nm, GT_F32, 1, E, 1, 1, 1, 0.05f, 0.0f);
        snprintf(nm, sizeof nm, "v.blk.%d.ffn_up.weight", l);   mm_add_tensor(&b, nm, mat_type, 2, E, FF, 1, 1, 0.08f, 0.0f);
        snprintf(nm, sizeof nm, "v.blk.%d.ffn_up.bias", l);     mm_add_tensor(&b, nm, GT_F32, 1, FF, 1, 1, 1, 0.05f, 0.0f);
        snprintf(nm, sizeof nm, "v.blk.%d.ffn_down.weight", l); mm_add_tensor(&b, nm, mat_type, 2, FF, E, 1, 1, 0.08f, 0.0f);
        snprintf(nm, sizeof nm, "v.blk.%d.ffn_down.bias", l);   mm_add_tensor(&b, nm, GT_F32, 1, E, 1, 1, 1, 0.05f, 0.0f);
    }

    mm_add_tensor(&b, "mm.1.weight", mat_type, 2, merged, merged, 1, 1, 0.05f, 0.0f);
    mm_add_tensor(&b, "mm.2.weight", mat_type, 2, merged, pd, 1, 1, 0.05f, 0.0f);

    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    fwrite("GGUF", 1, 4, f);
    wf_u32(f, 3);
    wf_u64(f, (uint64_t)b.n);
    wf_u64(f, 9);

    wf_kv_str(f, "clip.vision.projector_type", "inkling2v");
    wf_kv_i32(f, "clip.vision.image_size", img_sz);
    wf_kv_i32(f, "clip.vision.patch_size", ps);
    wf_kv_i32(f, "clip.vision.spatial_merge_size", ms);
    wf_kv_i32(f, "clip.vision.embedding_length", E);
    wf_kv_i32(f, "clip.vision.feed_forward_length", FF);
    wf_kv_i32(f, "clip.vision.block_count", n_layer);
    wf_kv_i32(f, "clip.vision.attention.head_count", H);
    wf_kv_i32(f, "clip.vision.projection_dim", pd);

    size_t off = 0;
    for (int i = 0; i < b.n; i++) {
        b.t[i].offset = off;
        off = (off + b.t[i].nbytes + 31u) & ~(size_t)31u;
        wf_str(f, b.t[i].name);
        wf_u32(f, (uint32_t)b.t[i].n_dims);
        for (int d = 0; d < b.t[i].n_dims; d++) wf_u64(f, (uint64_t)b.t[i].ne[d]);
        wf_u32(f, (uint32_t)b.t[i].type);
        wf_u64(f, b.t[i].offset);
    }
    long cur = ftell(f);
    size_t pad = (32u - ((size_t)cur & 31u)) & 31u;
    for (size_t i = 0; i < pad; i++) fputc(0, f);
    for (int i = 0; i < b.n; i++) {
        fwrite(b.t[i].data, 1, b.t[i].nbytes, f);
        size_t tpad = (32u - (b.t[i].nbytes & 31u)) & 31u;
        for (size_t j = 0; j < tpad; j++) fputc(0, f);
        free(b.t[i].data);
    }
    free(b.t);
    fclose(f);
    return 0;
}

static int write_synth_gemma4uv(const char *path, int proj_type) {
    const int ps = 16, mps = 48, pdim = 3 * mps * mps, E = 32, pd = 32, pos_len = 16;
    mm_builder_t b = { .seed = 24680u };

    mm_add_tensor(&b, "v.patch_norm.1.weight", GT_F32, 1, pdim, 1, 1, 1, 0.1f, 1.0f);
    mm_add_tensor(&b, "v.patch_norm.1.bias",   GT_F32, 1, pdim, 1, 1, 1, 0.05f, 0.0f);
    mm_add_tensor(&b, "v.patch_embd.weight",   GT_F32, 2, pdim, E, 1, 1, 0.02f, 0.0f);
    mm_add_tensor(&b, "v.patch_embd.bias",     GT_F32, 1, E, 1, 1, 1, 0.05f, 0.0f);
    mm_add_tensor(&b, "v.patch_norm.2.weight", GT_F32, 1, E, 1, 1, 1, 0.1f, 1.0f);
    mm_add_tensor(&b, "v.patch_norm.2.bias",   GT_F32, 1, E, 1, 1, 1, 0.05f, 0.0f);
    mm_add_tensor(&b, "v.position_embd.weight",GT_F32, 3, E, pos_len, 2, 1, 0.1f, 0.0f);
    mm_add_tensor(&b, "v.patch_norm.3.weight", GT_F32, 1, E, 1, 1, 1, 0.1f, 1.0f);
    mm_add_tensor(&b, "v.patch_norm.3.bias",   GT_F32, 1, E, 1, 1, 1, 0.05f, 0.0f);
    mm_add_tensor(&b, "mm.input_projection.weight", proj_type, 2, E, pd, 1, 1, 0.1f, 0.0f);

    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    fwrite("GGUF", 1, 4, f);
    wf_u32(f, 3);
    wf_u64(f, (uint64_t)b.n);
    wf_u64(f, 7);

    wf_kv_str(f, "clip.vision.projector_type", "gemma4uv");
    wf_kv_i32(f, "clip.vision.patch_size", ps);
    wf_kv_i32(f, "clip.vision.embedding_length", E);
    wf_kv_i32(f, "clip.vision.projection_dim", pd);
    wf_kv_i32(f, "clip.vision.block_count", 0);
    wf_kv_i32(f, "clip.vision.attention.head_count", 1);
    wf_kv_i32(f, "clip.vision.feed_forward_length", 0);

    size_t off = 0;
    for (int i = 0; i < b.n; i++) {
        b.t[i].offset = off;
        off = (off + b.t[i].nbytes + 31u) & ~(size_t)31u;
        wf_str(f, b.t[i].name);
        wf_u32(f, (uint32_t)b.t[i].n_dims);
        for (int d = 0; d < b.t[i].n_dims; d++) wf_u64(f, (uint64_t)b.t[i].ne[d]);
        wf_u32(f, (uint32_t)b.t[i].type);
        wf_u64(f, b.t[i].offset);
    }
    long cur = ftell(f);
    size_t pad = (32u - ((size_t)cur & 31u)) & 31u;
    for (size_t i = 0; i < pad; i++) fputc(0, f);
    for (int i = 0; i < b.n; i++) {
        fwrite(b.t[i].data, 1, b.t[i].nbytes, f);
        size_t tpad = (32u - (b.t[i].nbytes & 31u)) & 31u;
        for (size_t j = 0; j < tpad; j++) fputc(0, f);
        free(b.t[i].data);
    }
    free(b.t);
    fclose(f);
    return 0;
}

static int write_synth_mmproj(const char *path, int qwen, int mat_type) {
    const int E = 64, FF = 128, H = 4, KV = qwen ? 4 : 2, D = 16;
    const int n_layer = qwen ? 1 : 2, ps = 16, ms = 2, merged = E * ms * ms, pd = 64;
    mm_builder_t b = { .seed = qwen ? 12345u : (mat_type == GT_Q4_0 ? 54321u : 67890u) };

    mm_add_tensor(&b, "v.patch_embd.weight", GT_F16, 4, ps, ps, 3, E, 0.05f, 0.0f);
    if (qwen) {
        mm_add_tensor(&b, "v.patch_embd.weight.1", GT_F16, 4, ps, ps, 3, E, 0.05f, 0.0f);
        mm_add_tensor(&b, "v.patch_embd.bias", GT_F32, 1, E, 1, 1, 1, 0.05f, 0.0f);
        mm_add_tensor(&b, "v.position_embd.weight", GT_F32, 2, E, 16, 1, 1, 0.05f, 0.0f);
    } else {
        mm_add_tensor(&b, "v.embedding_norm.weight", GT_F32, 1, E, 1, 1, 1, 0.1f, 1.0f);
    }

    for (int l = 0; l < n_layer; l++) {
        char nm[96];
        snprintf(nm, sizeof nm, "v.blk.%d.ln1.weight", l); mm_add_tensor(&b, nm, GT_F32, 1, E, 1, 1, 1, 0.1f, 1.0f);
        snprintf(nm, sizeof nm, "v.blk.%d.ln2.weight", l); mm_add_tensor(&b, nm, GT_F32, 1, E, 1, 1, 1, 0.1f, 1.0f);
        if (qwen) {
            snprintf(nm, sizeof nm, "v.blk.%d.ln1.bias", l); mm_add_tensor(&b, nm, GT_F32, 1, E, 1, 1, 1, 0.05f, 0.0f);
            snprintf(nm, sizeof nm, "v.blk.%d.ln2.bias", l); mm_add_tensor(&b, nm, GT_F32, 1, E, 1, 1, 1, 0.05f, 0.0f);
            snprintf(nm, sizeof nm, "v.blk.%d.attn_qkv.weight", l); mm_add_tensor(&b, nm, mat_type, 2, E, 3 * E, 1, 1, 0.08f, 0.0f);
            snprintf(nm, sizeof nm, "v.blk.%d.attn_qkv.bias", l);   mm_add_tensor(&b, nm, GT_F32, 1, 3 * E, 1, 1, 1, 0.05f, 0.0f);
            snprintf(nm, sizeof nm, "v.blk.%d.attn_out.weight", l); mm_add_tensor(&b, nm, mat_type, 2, E, E, 1, 1, 0.08f, 0.0f);
            snprintf(nm, sizeof nm, "v.blk.%d.attn_out.bias", l);   mm_add_tensor(&b, nm, GT_F32, 1, E, 1, 1, 1, 0.05f, 0.0f);
            snprintf(nm, sizeof nm, "v.blk.%d.ffn_up.weight", l);   mm_add_tensor(&b, nm, mat_type, 2, E, FF, 1, 1, 0.08f, 0.0f);
            snprintf(nm, sizeof nm, "v.blk.%d.ffn_up.bias", l);     mm_add_tensor(&b, nm, GT_F32, 1, FF, 1, 1, 1, 0.05f, 0.0f);
            snprintf(nm, sizeof nm, "v.blk.%d.ffn_down.weight", l); mm_add_tensor(&b, nm, mat_type, 2, FF, E, 1, 1, 0.08f, 0.0f);
            snprintf(nm, sizeof nm, "v.blk.%d.ffn_down.bias", l);   mm_add_tensor(&b, nm, GT_F32, 1, E, 1, 1, 1, 0.05f, 0.0f);
        } else {
            if (l == 0) {
                snprintf(nm, sizeof nm, "v.blk.%d.conv2d_in_proj.weight", l);  mm_add_tensor(&b, nm, mat_type, 2, E, 3 * E, 1, 1, 0.08f, 0.0f);
                snprintf(nm, sizeof nm, "v.blk.%d.conv2d_out_proj.weight", l); mm_add_tensor(&b, nm, mat_type, 2, E, E, 1, 1, 0.08f, 0.0f);
                snprintf(nm, sizeof nm, "v.blk.%d.conv2d_spatial.weight", l);  mm_add_tensor(&b, nm, GT_F32, 4, 3, 3, 1, E, 0.08f, 0.0f);
            } else {
                snprintf(nm, sizeof nm, "v.blk.%d.attn_q.weight", l);      mm_add_tensor(&b, nm, mat_type, 2, E, E, 1, 1, 0.08f, 0.0f);
                snprintf(nm, sizeof nm, "v.blk.%d.attn_k.weight", l);      mm_add_tensor(&b, nm, mat_type, 2, E, KV * D, 1, 1, 0.08f, 0.0f);
                snprintf(nm, sizeof nm, "v.blk.%d.attn_v.weight", l);      mm_add_tensor(&b, nm, mat_type, 2, E, KV * D, 1, 1, 0.08f, 0.0f);
                snprintf(nm, sizeof nm, "v.blk.%d.attn_out.weight", l);    mm_add_tensor(&b, nm, mat_type, 2, E, E, 1, 1, 0.08f, 0.0f);
                snprintf(nm, sizeof nm, "v.blk.%d.attn_q_norm.weight", l); mm_add_tensor(&b, nm, GT_F32, 1, D, 1, 1, 1, 0.1f, 1.0f);
                snprintf(nm, sizeof nm, "v.blk.%d.attn_k_norm.weight", l); mm_add_tensor(&b, nm, GT_F32, 1, D, 1, 1, 1, 0.1f, 1.0f);
            }
            snprintf(nm, sizeof nm, "v.blk.%d.ffn_gate.weight", l); mm_add_tensor(&b, nm, mat_type, 2, E, FF, 1, 1, 0.08f, 0.0f);
            snprintf(nm, sizeof nm, "v.blk.%d.ffn_up.weight", l);   mm_add_tensor(&b, nm, mat_type, 2, E, FF, 1, 1, 0.08f, 0.0f);
            snprintf(nm, sizeof nm, "v.blk.%d.ffn_down.weight", l); mm_add_tensor(&b, nm, mat_type, 2, FF, E, 1, 1, 0.08f, 0.0f);
        }
    }

    mm_add_tensor(&b, qwen ? "v.post_ln.weight" : "mm.input_norm.weight", GT_F32, 1, E, 1, 1, 1, 0.1f, 1.0f);
    mm_add_tensor(&b, qwen ? "v.post_ln.bias"   : "mm.input_norm.bias",   GT_F32, 1, E, 1, 1, 1, 0.05f, 0.0f);
    mm_add_tensor(&b, "mm.0.weight", mat_type, 2, merged, merged, 1, 1, 0.05f, 0.0f);
    mm_add_tensor(&b, "mm.0.bias",   GT_F32, 1, merged, 1, 1, 1, 0.05f, 0.0f);
    mm_add_tensor(&b, "mm.2.weight", mat_type, 2, merged, pd, 1, 1, 0.05f, 0.0f);
    mm_add_tensor(&b, "mm.2.bias",   GT_F32, 1, pd, 1, 1, 1, 0.05f, 0.0f);

    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    fwrite("GGUF", 1, 4, f);
    wf_u32(f, 3);
    wf_u64(f, (uint64_t)b.n);
    wf_u64(f, 12);

    wf_kv_str(f, mat_type == GT_Q4_0 ? "clip.vision.projector_type" : "clip.projector_type",
              qwen ? "qwen3vl_merger" : "lfm3vl");
    wf_kv_i32(f, "clip.vision.patch_size", ps);
    wf_kv_i32(f, "clip.vision.spatial_merge_size", ms);
    wf_kv_i32(f, "clip.vision.embedding_length", E);
    wf_kv_i32(f, "clip.vision.feed_forward_length", FF);
    wf_kv_i32(f, "clip.vision.block_count", n_layer);
    wf_kv_i32(f, "clip.vision.attention.head_count", H);
    wf_kv_i32(f, "clip.vision.attention.head_count_kv", KV);
    wf_kv_i32(f, "clip.vision.projection_dim", pd);
    wf_kv_i32(f, "clip.vision.image_min_pixels", 65536);
    wf_kv_i32(f, "clip.vision.image_max_pixels", 16777216);
    wf_kv_bool(f, "clip.use_silu", qwen ? 0 : 1);

    size_t off = 0;
    for (int i = 0; i < b.n; i++) {
        b.t[i].offset = off;
        off = (off + b.t[i].nbytes + 31u) & ~(size_t)31u;
        wf_str(f, b.t[i].name);
        wf_u32(f, (uint32_t)b.t[i].n_dims);
        for (int d = 0; d < b.t[i].n_dims; d++) wf_u64(f, (uint64_t)b.t[i].ne[d]);
        wf_u32(f, (uint32_t)b.t[i].type);
        wf_u64(f, b.t[i].offset);
    }
    long cur = ftell(f);
    size_t pad = (32u - ((size_t)cur & 31u)) & 31u;
    for (size_t i = 0; i < pad; i++) fputc(0, f);
    for (int i = 0; i < b.n; i++) {
        fwrite(b.t[i].data, 1, b.t[i].nbytes, f);
        size_t tpad = (32u - (b.t[i].nbytes & 31u)) & 31u;
        for (size_t j = 0; j < tpad; j++) fputc(0, f);
        free(b.t[i].data);
    }
    free(b.t);
    fclose(f);
    return 0;
}

int main(void) {
    /* 1. PPM P6 / PGM P5 / Base64 data URL decoding */
    {
        uint8_t ppm[16 + 2 * 2 * 3];
        memcpy(ppm, "P6\n2 2\n255\n", 11);
        for (int i = 0; i < 12; i++) ppm[11 + i] = (uint8_t)(i * 20);
        xellm_image im = { 0 };
        CHECK(xellm_image_load_mem(ppm, 11 + 12, &im) == 0);
        CHECK(im.width == 2 && im.height == 2);
        CHECK(im.rgb[0] == 0 && im.rgb[11] == 220);
        xellm_image_free(&im);

        uint8_t pgm[16 + 4];
        memcpy(pgm, "P5\n2 2\n255\n", 11);
        pgm[11] = 10; pgm[12] = 20; pgm[13] = 30; pgm[14] = 40;
        CHECK(xellm_image_load_mem(pgm, 15, &im) == 0);
        CHECK(im.width == 2 && im.height == 2);
        CHECK(im.rgb[0] == 10 && im.rgb[1] == 10 && im.rgb[2] == 10 && im.rgb[9] == 40);
        xellm_image_free(&im);

        /* "P6\n1 1\n255\n\x01\x02\x03" -> base64 "UDYKMSAxCjI1NQoBAgM=" */
        CHECK(xellm_image_load_data_url("data:image/x-portable-pixmap;base64,UDYKMSAxCjI1NQoBAgM=", &im) == 0);
        CHECK(im.width == 1 && im.height == 1);
        CHECK(im.rgb[0] == 1 && im.rgb[1] == 2 && im.rgb[2] == 3);
        xellm_image_free(&im);
    }

    /* 2. Dynamic resolution & 32-px alignment */
    {
        int dw = 0, dh = 0, nv = 0;
        xellm_vision_target_size(NULL, 512, 512, &dw, &dh, &nv);
        CHECK(dw == 512 && dh == 512 && nv == 256);

        xellm_vision_target_size(NULL, 64, 64, &dw, &dh, &nv);
        CHECK(dw == 256 && dh == 256 && nv == 64); /* upscaled to min_pixels = 65536 */

        xellm_vision_target_size(NULL, 1000, 500, &dw, &dh, &nv);
        CHECK((dw % 32) == 0 && (dh % 32) == 0 && nv == (dw / 32) * (dh / 32));
    }

    /* 3. xellm_forward_embd parity with xellm_forward + checkpoint rewind */
    {
        const char *spath = "build/test-vision-synth.gguf";
        synth_spec sp = synth_spec_tiny();
        xellm_model m; char err[128] = { 0 };
        CHECK(synth_write(spath, &sp, err, sizeof err) == 0);
        CHECK(xellm_model_open(&m, spath, err, sizeof err) == 0);
        xellm_engine *e = xellm_engine_new(&m, 2, 32, 0);
        xellm_engine_set_gpu(e, 0);
        xellm_session *s1 = xellm_session_new(e, 64);
        xellm_session *s2 = xellm_session_new(e, 64);
        const int E = m.cfg.n_embd, V = m.cfg.n_vocab;
        float *lg1 = malloc((size_t)V * sizeof(float));
        float *lg2 = malloc((size_t)V * sizeof(float));
        int32_t toks[4] = { 1, 5, 10, 20 };

        CHECK(xellm_forward(s1, toks, 4, lg1) == 0);

        float *embd = malloc(2 * (size_t)E * sizeof(float));
        for (int i = 0; i < 2; i++)
            dequant_row_q6_K((const block_q6_K *)m.embd + (size_t)toks[1 + i] * (E / 256), embd + (size_t)i * E, E);

        CHECK(xellm_forward(s2, toks, 1, NULL) == 0);
        xellm_ckpt *ck = xellm_ckpt_save(s2);
        CHECK(ck != NULL);
        CHECK(xellm_forward_embd(s2, embd, 2, NULL) == 0);
        CHECK(xellm_forward(s2, toks + 3, 1, lg2) == 0);

        float max_diff = 0.0f;
        for (int i = 0; i < V; i++) {
            float d = fabsf(lg1[i] - lg2[i]);
            if (d > max_diff) max_diff = d;
        }
        CHECK_MSG(max_diff < 1e-3f, "max_diff=%g", max_diff);

        /* Verify checkpoint restore across multimodal forward */
        CHECK(xellm_ckpt_restore(s2, ck) == 0);
        CHECK(xellm_session_pos(s2) == 1);
        xellm_ckpt_free(ck);

        free(embd); free(lg1); free(lg2);
        xellm_session_free(s1); xellm_session_free(s2);
        xellm_engine_free(e); xellm_model_close(&m);
        remove(spath);
    }

    /* 4. Real mmproj GGUF smoke test if present */
    {
        char mm_path[1024] = { 0 };
        if (xellm_vision_find_mmproj("models/liquidai-lfm3-vl-2b-gguf/LFM3-VL-2B-QAD-Q4_0.gguf", mm_path, sizeof mm_path) == 0) {
            xellm_vision *vis = xellm_vision_open(mm_path, 4);
            CHECK(vis != NULL);
            if (vis) {
                CHECK(xellm_vision_proj_dim(vis) == 2048);
                xellm_image im = { .width = 128, .height = 128, .rgb = calloc(128 * 128 * 3, 1) };
                for (int i = 0; i < 128 * 128 * 3; i++) im.rgb[i] = (uint8_t)(i & 255);
                float *embd = NULL; int nv = 0, gw = 0, gh = 0;
                CHECK(xellm_vision_encode(vis, &im, &embd, &nv, &gw, &gh) == 0);
                CHECK(nv == 64 && gw == 8 && gh == 8 && embd != NULL);
                double sum_sq = 0.0;
                for (int i = 0; i < nv * 2048; i++) {
                    CHECK(isfinite(embd[i]));
                    sum_sq += (double)embd[i] * embd[i];
                }
                CHECK(sum_sq > 1.0);
                free(embd); free(im.rgb);
                xellm_vision_close(vis);
            }
        }
    }

    /* 1x1 red RGB PNG decoded via stb_image */
    {
        static const uint8_t png1x1[] = {
            0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a,
            0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44, 0x52,
            0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01,
            0x08, 0x02, 0x00, 0x00, 0x00, 0x90, 0x77, 0x53, 0xde,
            0x00, 0x00, 0x00, 0x0c, 0x49, 0x44, 0x41, 0x54,
            0x08, 0xd7, 0x63, 0xf8, 0xcf, 0xc0, 0x00, 0x00,
            0x03, 0x01, 0x01, 0x00, 0x18, 0xdd, 0x8d, 0xb0,
            0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e, 0x44,
            0xae, 0x42, 0x60, 0x82
        };
        xellm_image pim = { 0 };
        CHECK(xellm_image_load_mem(png1x1, sizeof png1x1, &pim) == 0);
        CHECK(pim.width == 1 && pim.height == 1 && pim.rgb != NULL);
        CHECK(pim.rgb[0] == 255 && pim.rgb[1] == 0 && pim.rgb[2] == 0);
        xellm_image_free(&pim);
    }

    /* Pillow RGB bicubic fixtures for two-pass and single-axis resizing. */
    {
        static const uint8_t down[] = {
            77, 111, 152, 141, 105, 149, 122, 162, 131, 110, 147, 98,
            161, 136, 137, 133, 113, 121, 120, 113, 141, 101, 144, 124,
            93, 127, 98, 148, 112, 93, 129, 169, 140, 126, 163, 114,
        };
        static const uint8_t vertical[] = {
            23, 60, 105, 142, 179, 216, 139, 45, 90, 127, 164, 201,
            124, 161, 67, 112, 149, 186, 109, 146, 33, 142, 179, 152,
            189, 78, 115, 88, 164, 137, 174, 63, 100, 73, 110, 186,
            159, 196, 85, 58, 95, 152, 91, 128, 51, 88, 125, 162,
            207, 113, 36, 73, 110, 147, 192, 229, 135, 58, 95, 132,
            177, 214, 101,
        };
        uint8_t pixels[7 * 5 * 3];
        for (size_t i = 0; i < sizeof pixels; i++)
            pixels[i] = (uint8_t)(i * 37 + i / 7 * 19);
        const xellm_image src = { .width = 7, .height = 5, .rgb = pixels };
        xellm_image resized = {0};
        CHECK(xellm_image_resize_bicubic(&src, 4, 3, &resized) == 0);
        CHECK(resized.rgb && resized.width == 4 && resized.height == 3 &&
              !memcmp(resized.rgb, down, sizeof down));
        xellm_image_free(&resized);
        CHECK(xellm_image_resize_bicubic(&src, 7, 3, &resized) == 0);
        CHECK(resized.rgb && resized.width == 7 && resized.height == 3 &&
              !memcmp(resized.rgb, vertical, sizeof vertical));
        xellm_image_free(&resized);
    }

    /* 5. Synthetic CPU Q4_0 encode test + GPU vs CPU parity tests */
    {
        xellm_image im = { .width = 256, .height = 256, .rgb = malloc(256 * 256 * 3) };
        CHECK(im.rgb != NULL);
        for (int y = 0; y < 256; y++) {
            for (int x = 0; x < 256; x++) {
                size_t idx = ((size_t)y * 256 + (size_t)x) * 3;
                im.rgb[idx + 0] = (uint8_t)x;
                im.rgb[idx + 1] = (uint8_t)y;
                im.rgb[idx + 2] = (uint8_t)(((x ^ y) * 3) & 255);
            }
        }
        /* Always verify Q4_0 CPU load & encode (including clip.vision.projector_type fallback) */
        {
            const char *q4path = "build/test-vis-lfm-q4.gguf";
            CHECK(write_synth_mmproj(q4path, 0, GT_Q4_0) == 0);
            setenv("XELLM_VISION_GPU", "0", 1);
            xellm_vision *vc = xellm_vision_open(q4path, 2);
            CHECK(vc != NULL);
            if (vc) {
                xellm_vision_set_max_size(vc, 256);
                float *ec = NULL; int nvc = 0, gwc = 0, ghc = 0;
                CHECK(xellm_vision_encode(vc, &im, &ec, &nvc, &gwc, &ghc) == 0);
                CHECK(nvc == 64 && gwc == 8 && ghc == 8 && ec != NULL);
                double sum_sq = 0.0;
                for (int i = 0; i < nvc * 64; i++) {
                    CHECK(isfinite(ec[i]));
                    sum_sq += (double)ec[i] * ec[i];
                }
                CHECK(sum_sq > 1e-6);
                free(ec);
                xellm_vision_close(vc);
            }
            unsetenv("XELLM_VISION_GPU");
            remove(q4path);
        }
        if (xellm_gpu_available()) {
            const struct { const char *name; const char *path; int qwen; int mat_type; } cases[] = {
                { "lfm",       "build/test-vis-lfm.gguf",       0, GT_F16  },
                { "lfm-q4",    "build/test-vis-lfm-q4.gguf",    0, GT_Q4_0 },
                { "qwen",      "build/test-vis-qwen.gguf",      1, GT_F16  },
                { "qwen-bf16", "build/test-vis-qwen-bf16.gguf", 1, GT_BF16 },
            };
            for (int ci = 0; ci < 4; ci++) {
                const int qwen = cases[ci].qwen;
                const char *mpath = cases[ci].path;
                CHECK(write_synth_mmproj(mpath, qwen, cases[ci].mat_type) == 0);

                setenv("XELLM_VISION_GPU", "0", 1);
                xellm_vision *vc = xellm_vision_open(mpath, 2);
                CHECK(vc != NULL);
                CHECK(xellm_vision_uses_mrope(vc) == qwen);
                xellm_vision_set_max_size(vc, 256);
                float *ec = NULL; int nvc = 0, gwc = 0, ghc = 0;
                CHECK(xellm_vision_encode(vc, &im, &ec, &nvc, &gwc, &ghc) == 0);
                xellm_vision_close(vc);

                setenv("XELLM_VISION_GPU", "1", 1);
                xellm_vision *vg = xellm_vision_open(mpath, 2);
                CHECK(vg != NULL);
                CHECK(xellm_vision_uses_mrope(vg) == qwen);
                xellm_vision_set_max_size(vg, 256);
                float *eg = NULL; int nvg = 0, gwg = 0, ghg = 0;
                CHECK(xellm_vision_encode(vg, &im, &eg, &nvg, &gwg, &ghg) == 0);
                xellm_vision_close(vg);

                CHECK(nvc == 64 && nvg == 64 && gwc == 8 && ghc == 8 && gwg == 8 && ghg == 8);
                double dot = 0.0, nc = 0.0, ng = 0.0, ds = 0.0, md = 0.0;
                for (int i = 0; i < nvc * 64; i++) {
                    CHECK(isfinite(ec[i]) && isfinite(eg[i]));
                    double a = ec[i], b = eg[i], d = fabs(a - b);
                    if (d > md) md = d;
                    dot += a * b; nc += a * a; ng += b * b; ds += (a - b) * (a - b);
                }
                double cosine = dot / sqrt(nc * ng);
                double rel_rms = sqrt(ds / nc);
                printf("  vis GPU vs CPU (%s): cosine=%.6f rel_rms=%.6f max_diff=%.6f\n",
                       cases[ci].name, cosine, rel_rms, md);
                CHECK_MSG(cosine > 0.9999 && rel_rms < 0.01 && md < 0.01,
                          "%s cosine=%g rel_rms=%g max_diff=%g", cases[ci].name, cosine, rel_rms, md);

                free(ec); free(eg);
                remove(mpath);
            }
            unsetenv("XELLM_VISION_GPU");
        }
        free(im.rgb);
    }

    /* 6. Gemma-4 unified encoder-free vision (gemma4uv) synthetic test */
    {
        const char *g4path = "build/test-vis-gemma4uv.gguf";
        CHECK(write_synth_gemma4uv(g4path, GT_BF16) == 0);
        xellm_vision *v = xellm_vision_open(g4path, 2);
        CHECK(v != NULL);
        if (v) {
            CHECK(xellm_vision_proj_dim(v) == 32);
            CHECK(xellm_vision_uses_mrope(v) == 0);
            int dw = 0, dh = 0, nv = 0;
            xellm_vision_target_size(v, 256, 256, &dw, &dh, &nv);
            CHECK((dw % 48) == 0 && (dh % 48) == 0 && nv == (dw / 48) * (dh / 48));
            xellm_image im = { .width = 240, .height = 192, .rgb = malloc(240 * 192 * 3) };
            CHECK(im.rgb != NULL);
            for (int y = 0; y < 192; y++)
                for (int x = 0; x < 240; x++) {
                    size_t idx = ((size_t)y * 240 + (size_t)x) * 3;
                    im.rgb[idx + 0] = (uint8_t)x;
                    im.rgb[idx + 1] = (uint8_t)y;
                    im.rgb[idx + 2] = (uint8_t)((x + y) & 255);
                }
            float *embd = NULL; int gw = 0, gh = 0;
            CHECK(xellm_vision_encode(v, &im, &embd, &nv, &gw, &gh) == 0);
            CHECK(gw == 6 && gh == 5 && nv == 30 && embd != NULL);
            double sum_sq = 0.0;
            for (int i = 0; i < nv * 32; i++) {
                CHECK(isfinite(embd[i]));
                sum_sq += (double)embd[i] * embd[i];
            }
            CHECK(sum_sq > 1e-4);
            free(embd); free(im.rgb);
            xellm_vision_close(v);
        }
        remove(g4path);
    }

    /* 7. Inkling-2 (inkling2v) synthetic CPU vs GPU parity test */
    {
        const char *ipath = "build/test-vis-inkling2.gguf";
        CHECK(write_synth_inkling2(ipath, GT_BF16) == 0);
        xellm_image im = { .width = 128, .height = 128, .rgb = malloc(128 * 128 * 3) };
        CHECK(im.rgb != NULL);
        for (int y = 0; y < 128; y++)
            for (int x = 0; x < 128; x++) {
                size_t idx = ((size_t)y * 128 + (size_t)x) * 3;
                im.rgb[idx + 0] = (uint8_t)(x * 2);
                im.rgb[idx + 1] = (uint8_t)(y * 2);
                im.rgb[idx + 2] = (uint8_t)(((x ^ y) * 4) & 255);
            }
        setenv("XELLM_VISION_GPU", "0", 1);
        xellm_vision *vc = xellm_vision_open(ipath, 2);
        CHECK(vc != NULL);
        float *ec = NULL; int nvc = 0, gwc = 0, ghc = 0;
        if (vc) {
            CHECK(xellm_vision_proj_dim(vc) == 64);
            vis_prog_rec pr = { 0 };
            xellm_vision_set_progress(vc, on_vis_prog_rec, &pr);
            CHECK(xellm_vision_encode(vc, &im, &ec, &nvc, &gwc, &ghc) == 0);
            xellm_vision_set_progress(vc, NULL, NULL);
            CHECK_MSG(pr.calls >= 3 && pr.first_step == 0 && pr.non_mono == 0 &&
                      pr.last_total > 0 && pr.last_step == pr.last_total,
                      "cpu vis prog: calls=%d first=%d last=%d/%d non_mono=%d",
                      pr.calls, pr.first_step, pr.last_step, pr.last_total, pr.non_mono);
            CHECK(nvc == 16 && gwc == 4 && ghc == 4 && ec != NULL);
            double sum_sq = 0.0;
            for (int i = 0; i < nvc * 64; i++) {
                CHECK(isfinite(ec[i]));
                sum_sq += (double)ec[i] * ec[i];
            }
            CHECK(sum_sq > 1e-6);
            xellm_vision_close(vc);
        }
        if (xellm_gpu_available() && ec) {
            setenv("XELLM_VISION_GPU", "1", 1);
            xellm_vision *vg = xellm_vision_open(ipath, 2);
            CHECK(vg != NULL);
            float *eg = NULL; int nvg = 0, gwg = 0, ghg = 0;
            if (vg) {
                vis_prog_rec prg = { 0 };
                xellm_vision_set_progress(vg, on_vis_prog_rec, &prg);
                CHECK(xellm_vision_encode(vg, &im, &eg, &nvg, &gwg, &ghg) == 0);
                xellm_vision_set_progress(vg, NULL, NULL);
                CHECK_MSG(prg.calls >= 3 && prg.first_step == 0 && prg.non_mono == 0 &&
                          prg.last_total > 0 && prg.last_step == prg.last_total,
                          "gpu vis prog: calls=%d first=%d last=%d/%d non_mono=%d",
                          prg.calls, prg.first_step, prg.last_step, prg.last_total, prg.non_mono);
                CHECK(nvg == nvc && gwg == gwc && ghg == ghc);
                double dot = 0.0, nc = 0.0, ng = 0.0, ds = 0.0, md = 0.0;
                for (int i = 0; i < nvc * 64; i++) {
                    CHECK(isfinite(eg[i]));
                    double a = ec[i], b = eg[i], d = fabs(a - b);
                    if (d > md) md = d;
                    dot += a * b; nc += a * a; ng += b * b; ds += (a - b) * (a - b);
                }
                double cosine = dot / sqrt(nc * ng);
                double rel_rms = sqrt(ds / nc);
                printf("  vis GPU vs CPU (inkling2-bf16): cosine=%.6f rel_rms=%.6f max_diff=%.6f\n",
                       cosine, rel_rms, md);
                CHECK_MSG(cosine > 0.9999 && rel_rms < 0.01 && md < 0.01,
                          "inkling2 cosine=%g rel_rms=%g max_diff=%g", cosine, rel_rms, md);
                free(eg);
                xellm_vision_close(vg);
            }
        }
        unsetenv("XELLM_VISION_GPU");
        free(ec); free(im.rgb);
        remove(ipath);
    }

    DONE("test_vision");
}
