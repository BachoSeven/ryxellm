#include "vision_int.h"
#include "model.h"
#include <stdatomic.h>
#include <strings.h>

static size_t align64(size_t n) { return (n + 63u) & ~(size_t)63u; }

static int vis_gpu_env_mode(void) {
    const char *s = getenv("XELLM_VISION_GPU");
    if (s && *s) {
        if (!strcmp(s, "0") || !strcasecmp(s, "off") || !strcasecmp(s, "false") || !strcasecmp(s, "no")) return 0;
        if (!strcmp(s, "1") || !strcasecmp(s, "on") || !strcasecmp(s, "true") || !strcasecmp(s, "force")) return 2;
    }
    return xellm_gpu_env_mode() > 0 ? 1 : 0;
}

static void vis_stage_weights(xellm_arena *wa, vis_mat **mats, int nm) {
    for (int i = 0; i < nm; i++) {
        vis_mat *m = mats[i];
        if (wa->base) {
            memset(&m->qm, 0, sizeof m->qm);
            m->qm.w = m->w; m->qm.in = m->in; m->qm.out = m->out; m->qm.type = m->type;
        }
        if (m->type == GT_Q4_0) {
            size_t ng = (size_t)((m->out + 7) / 8), nb = (size_t)(m->in / QK);
            uint8_t  *qs = XELLM_ARENA_ALLOC_ALIGN(wa, ng * nb * 128u, uint8_t, 64);
            uint16_t *d  = XELLM_ARENA_ALLOC_ALIGN(wa, ng * nb * 8u, uint16_t, 64);
            if (wa->base) { m->qm.qs = qs; m->qm.d = d; }
        } else if (m->type == GT_Q8_0) {
            size_t ng = (size_t)((m->out + 7) / 8), nb = (size_t)(m->in / QK);
            uint8_t  *qs = XELLM_ARENA_ALLOC_ALIGN(wa, ng * nb * 256u, uint8_t, 64);
            uint16_t *d  = XELLM_ARENA_ALLOC_ALIGN(wa, ng * nb * 8u, uint16_t, 64);
            if (wa->base) { m->qm.qs = qs; m->qm.d = d; }
        } else {
            size_t n_b32 = (size_t)(((m->out + 127) / 128) * 4);
            size_t k_blocks = (size_t)(m->in / 16);
            uint32_t *fp16_b = XELLM_ARENA_ALLOC_ALIGN(wa, n_b32 * k_blocks * 256u, uint32_t, 64);
            if (wa->base) m->qm.fp16_b = fp16_b;
        }
    }
}

static void vis_stage_vecs(xellm_arena *va, xellm_vision *v) {
    const int E = v->n_embd, FF = v->n_ff, D = v->head_dim;
    const int merged_dim = E * v->merge_size * v->merge_size;
#define VEC(ptr, len) do { \
    if (ptr) { \
        float *_dst = XELLM_ARENA_ALLOC_ALIGN(va, (len), float, 64); \
        if (_dst) { memcpy(_dst, (ptr), (size_t)(len) * sizeof(float)); (ptr) = _dst; } \
    } \
} while (0)
    for (int l = 0; l < v->n_layer; l++) {
        vis_layer *L = &v->layers[l];
        VEC(L->ln1, E); VEC(L->ln2, E);
        VEC(L->ln1_b, E); VEC(L->ln2_b, E);
        VEC(L->qkv_b, 3 * E); VEC(L->q_b, E); VEC(L->k_b, E); VEC(L->v_b, E);
        VEC(L->o_b, E); VEC(L->up_b, FF); VEC(L->down_b, E);
        VEC(L->ls1, E); VEC(L->ls2, E);
        VEC(L->q_norm, D); VEC(L->k_norm, D);
        VEC(L->conv_spatial, 9 * E);
    }
    VEC(v->mm_in_norm_w, E); VEC(v->mm_in_norm_b, E);
    VEC(v->mm0_b, merged_dim); VEC(v->mm2_b, v->proj_dim);
#undef VEC
}

static void repack_vis_f16_b(const vis_mat *m, uint32_t *dst_base) {
    const int K = m->in, rows = m->out;
    const int k_blocks = K / 16;
    const size_t n_b32 = (size_t)(((rows + 127) / 128) * 4);
    const size_t b_block_stride = (size_t)k_blocks * 256u;
    memset(dst_base, 0, n_b32 * b_block_stride * sizeof(uint32_t));
    for (int r = 0; r < rows; r++) {
        int b32 = r / 32;
        int sub_g = (r % 32) / 8;
        int lane = r % 8;
        uint32_t *dst = dst_base + (size_t)b32 * b_block_stride + sub_g * 64 + lane;
        if (m->type == GT_F16) {
            const uint16_t *src = (const uint16_t *)m->w + (size_t)r * K;
            for (int kb = 0; kb < k_blocks; kb++) {
                uint32_t *d = dst + (size_t)kb * 256u;
                const uint16_t *s = src + (size_t)kb * 16u;
                for (int i = 0; i < 8; i++)
                    d[i * 8] = (uint32_t)s[2 * i] | ((uint32_t)s[2 * i + 1] << 16);
            }
        } else if (m->type == GT_BF16) {
            const uint16_t *src = (const uint16_t *)m->w + (size_t)r * K;
            for (int kb = 0; kb < k_blocks; kb++) {
                uint32_t *d = dst + (size_t)kb * 256u;
                const uint16_t *s = src + (size_t)kb * 16u;
                for (int i = 0; i < 8; i++) {
                    uint32_t u0 = (uint32_t)s[2 * i] << 16;
                    uint32_t u1 = (uint32_t)s[2 * i + 1] << 16;
                    float f0, f1;
                    memcpy(&f0, &u0, sizeof f0);
                    memcpy(&f1, &u1, sizeof f1);
                    uint16_t h0 = lf_f32_to_f16(f0);
                    uint16_t h1 = lf_f32_to_f16(f1);
                    d[i * 8] = (uint32_t)h0 | ((uint32_t)h1 << 16);
                }
            }
        } else {
            const float *src = (const float *)m->w + (size_t)r * K;
            for (int kb = 0; kb < k_blocks; kb++) {
                uint32_t *d = dst + (size_t)kb * 256u;
                const float *s = src + (size_t)kb * 16u;
                for (int i = 0; i < 8; i++) {
                    uint16_t h0 = lf_f32_to_f16(s[2 * i]);
                    uint16_t h1 = lf_f32_to_f16(s[2 * i + 1]);
                    d[i * 8] = (uint32_t)h0 | ((uint32_t)h1 << 16);
                }
            }
        }
    }
}

typedef struct {
    vis_mat **mats;
    int n_mats;
    pool *pool;
    atomic_int done;
    void (*prog_cb)(void *user, int step, int total);
    void *prog_user;
} vis_repack_job;

static void vis_repack_worker(void *arg, int tid, int nt) {
    (void)nt;
    vis_repack_job *j = arg;
    int lo, hi;
    while (pool_next(j->pool, j->n_mats, 1, &lo, &hi)) {
        for (int i = lo; i < hi; i++) {
            vis_mat *m = j->mats[i];
            if (m->type == GT_Q4_0) {
                repack_q4_0((const block_q4_0 *)m->w, m->in / QK, m->out,
                            (uint8_t *)(void *)m->qm.qs, (uint16_t *)(void *)m->qm.d);
            } else if (m->type == GT_Q8_0) {
                repack_q8_0((const block_q8_0 *)m->w, m->in / QK, m->out,
                            (uint8_t *)(void *)m->qm.qs, (uint16_t *)(void *)m->qm.d);
            } else {
                repack_vis_f16_b(m, (uint32_t *)(void *)m->qm.fp16_b);
            }
            int d = atomic_fetch_add(&j->done, 1) + 1;
            if (tid == 0 && j->prog_cb) j->prog_cb(j->prog_user, d, j->n_mats);
        }
    }
}

void xellm_vision_gpu_free(xellm_vision *v) {
    if (!v) return;
    xellm_gpu_free_host(v->g_x, v->g_x_is_gpu);       v->g_x = NULL;   v->g_x_bytes = 0;
    xellm_gpu_free_host(v->g_ha, v->g_ha_is_gpu);     v->g_ha = NULL;  v->g_ha_bytes = 0;
    xellm_gpu_free_host(v->g_b0, v->g_b0_is_gpu);     v->g_b0 = NULL;  v->g_b0_bytes = 0;
    xellm_gpu_free_host(v->g_b1, v->g_b1_is_gpu);     v->g_b1 = NULL;  v->g_b1_bytes = 0;
    xellm_gpu_free_host(v->g_b2, v->g_b2_is_gpu);     v->g_b2 = NULL;  v->g_b2_bytes = 0;
    xellm_gpu_free_host(v->g_b3, v->g_b3_is_gpu);     v->g_b3 = NULL;  v->g_b3_bytes = 0;
    xellm_gpu_free_host(v->g_out, v->g_out_is_gpu);   v->g_out = NULL; v->g_out_bytes = 0;
    xellm_gpu_free_host(v->gpu_w_buf, v->gpu_w_is_gpu);     v->gpu_w_buf = NULL;
    xellm_gpu_free_host(v->gpu_vec_buf, v->gpu_vec_is_gpu); v->gpu_vec_buf = NULL;
    if (v->gpu) { xellm_gpu_free(v->gpu); v->gpu = NULL; }
}

void xellm_vision_gpu_init(xellm_vision *v) {
    int mode = vis_gpu_env_mode();
    if (mode <= 0 || !xellm_gpu_available()) return;
    if (v->head_dim <= 0 || v->head_dim > 128 || (v->head_dim % 4) != 0) return;

    int max_mats = v->n_layer * 7 + 2;
    vis_mat **mats = malloc((size_t)max_mats * sizeof(vis_mat *));
    if (!mats) return;
    int nm = 0;
#define ADD_MAT(mp) do { \
    vis_mat *_m = (mp); \
    if (_m && _m->w) { \
        const int in_align = (_m->type == GT_Q4_0 || _m->type == GT_Q8_0) ? 64 : 16; \
        if ((_m->in % in_align) != 0 || (_m->out % 8) != 0) { free(mats); return; } \
        mats[nm++] = _m; \
    } \
} while (0)
    for (int l = 0; l < v->n_layer; l++) {
        vis_layer *L = &v->layers[l];
        if (v->arch == VIS_ARCH_INKLING2) {
            ADD_MAT(&L->wq); ADD_MAT(&L->wk); ADD_MAT(&L->wv); ADD_MAT(&L->wo);
            ADD_MAT(&L->ffn_up); ADD_MAT(&L->ffn_down);
        } else if (v->arch == VIS_ARCH_QWEN3VL) {
            ADD_MAT(&L->wq); ADD_MAT(&L->wo); ADD_MAT(&L->ffn_up); ADD_MAT(&L->ffn_down);
        } else if (L->is_conv) {
            ADD_MAT(&L->conv_in); ADD_MAT(&L->conv_out);
            ADD_MAT(&L->ffn_gate); ADD_MAT(&L->ffn_up); ADD_MAT(&L->ffn_down);
        } else {
            ADD_MAT(&L->wq); ADD_MAT(&L->wk); ADD_MAT(&L->wv); ADD_MAT(&L->wo);
            ADD_MAT(&L->ffn_gate); ADD_MAT(&L->ffn_up); ADD_MAT(&L->ffn_down);
        }
    }
    ADD_MAT(&v->mm0);
    ADD_MAT(&v->mm2);
#undef ADD_MAT

    xellm_arena wa = xellm_arena_init(NULL, 0);
    vis_stage_weights(&wa, mats, nm);
    size_t w_bytes = xellm_arena_size(&wa);

    xellm_arena va = xellm_arena_init(NULL, 0);
    vis_stage_vecs(&va, v);
    size_t vec_bytes = xellm_arena_size(&va);

    xellm_gpu *g = xellm_gpu_new();
    if (!g) { free(mats); return; }
    int w_is_gpu = 0, vec_is_gpu = 0;
    uint8_t *w_buf = xellm_gpu_alloc_host(w_bytes ? w_bytes : 64, 4096, &w_is_gpu);
    uint8_t *vec_buf = xellm_gpu_alloc_host(vec_bytes ? vec_bytes : 64, 4096, &vec_is_gpu);
    if (!w_buf || !w_is_gpu || !vec_buf || !vec_is_gpu) {
        xellm_gpu_free_host(w_buf, w_is_gpu);
        xellm_gpu_free_host(vec_buf, vec_is_gpu);
        xellm_gpu_free(g);
        free(mats);
        return;
    }

    wa = xellm_arena_init(w_buf, w_bytes);
    vis_stage_weights(&wa, mats, nm);

    vis_repack_job rj = { mats, nm, v->pool, 0, v->prog_cb, v->prog_user };
    if (v->prog_cb) v->prog_cb(v->prog_user, 0, nm);
    pool_run(v->pool, vis_repack_worker, &rj);
    if (v->prog_cb) v->prog_cb(v->prog_user, nm, nm);
    free(mats);

    va = xellm_arena_init(vec_buf, vec_bytes);
    vis_stage_vecs(&va, v);

    v->gpu = g;
    v->gpu_force = (mode == 2);
    v->gpu_w_buf = w_buf;     v->gpu_w_is_gpu = w_is_gpu;
    v->gpu_vec_buf = vec_buf; v->gpu_vec_is_gpu = vec_is_gpu;
}

static int ensure_usm(void **ptr, int *is_gpu, size_t *cap, size_t need) {
    if (need <= *cap && *ptr && *is_gpu) return 0;
    xellm_gpu_free_host(*ptr, *is_gpu);
    *ptr = NULL; *is_gpu = 0; *cap = 0;
    size_t alloc_sz = align64(need < 64 ? 64 : need);
    int ig = 0;
    void *p = xellm_gpu_alloc_host(alloc_sz, 4096, &ig);
    if (!p || !ig) { xellm_gpu_free_host(p, ig); return -1; }
    *ptr = p; *is_gpu = ig; *cap = alloc_sz;
    return 0;
}

static int vis_gpu_mm_tasks(xellm_vision *v, const mm_task *tasks, int nt, const void *ha, int ld_ha, int n_tok) {
    if (tasks[0].m->type == GT_Q4_0 || tasks[0].m->type == GT_Q8_0)
        return xellm_gpu_mm_q_f16_async(v->gpu, tasks, nt, ha, ld_ha, n_tok);
    return xellm_gpu_mm_f16_async(v->gpu, tasks, nt, ha, ld_ha, n_tok);
}

static int vis_gpu_mm1(xellm_vision *v, const vis_mat *m, const void *ha, int ld_ha, int n_tok, float *dst, int ld_dst) {
    mm_task t = { &m->qm, dst, ld_dst };
    return vis_gpu_mm_tasks(v, &t, 1, ha, ld_ha, n_tok);
}

typedef struct {
    void (*cb)(void *user, int step, int total);
    void *user;
} vis_progress_wrap;

static void vis_gpu_prog_cb(void *u, int cur_layer, int n_layers) {
    vis_progress_wrap *pw = u;
    if (pw && pw->cb) pw->cb(pw->user, cur_layer + 1, n_layers + 2);
}


int xellm_vision_encode_gpu(xellm_vision *v, const float *rgb, int dw, int wp, int hp, int n_vis, float *out) {
    const int is_ink = (v->arch == VIS_ARCH_INKLING2);
    const int np = wp * hp;
    const int seq = np + (is_ink ? 1 : 0);
    const int E = v->n_embd, FF = v->n_ff, KVD = v->n_kv_head * v->head_dim;
    const int merged_dim = E * v->merge_size * v->merge_size;
    const int max_in = FF > E ? FF : E;
    size_t ha_elems = (size_t)seq * (size_t)max_in;
    if ((size_t)n_vis * (size_t)merged_dim > ha_elems) ha_elems = (size_t)n_vis * (size_t)merged_dim;
    size_t b0_elems = (size_t)seq * (size_t)(3 * E > FF ? 3 * E : FF);
    if ((size_t)n_vis * (size_t)merged_dim > b0_elems) b0_elems = (size_t)n_vis * (size_t)merged_dim;

    if (ensure_usm((void **)&v->g_x,   &v->g_x_is_gpu,   &v->g_x_bytes,   (size_t)seq * E * sizeof(float)) ||
        ensure_usm(&v->g_ha,           &v->g_ha_is_gpu,  &v->g_ha_bytes,  ha_elems * sizeof(uint16_t)) ||
        ensure_usm((void **)&v->g_b0,  &v->g_b0_is_gpu,  &v->g_b0_bytes,  b0_elems * sizeof(float)) ||
        ensure_usm((void **)&v->g_b1,  &v->g_b1_is_gpu,  &v->g_b1_bytes,  (size_t)seq * (FF > E ? FF : E) * sizeof(float)) ||
        ensure_usm((void **)&v->g_b2,  &v->g_b2_is_gpu,  &v->g_b2_bytes,  (size_t)seq * E * sizeof(float)) ||
        ensure_usm((void **)&v->g_b3,  &v->g_b3_is_gpu,  &v->g_b3_bytes,  (size_t)seq * KVD * sizeof(float)) ||
        ensure_usm((void **)&v->g_out, &v->g_out_is_gpu, &v->g_out_bytes, (size_t)n_vis * v->proj_dim * sizeof(float)))
        return -1;

    const int prog_total = v->n_layer + 2;
    if (v->prog_cb) v->prog_cb(v->prog_user, 0, prog_total);

    xellm_vis_patch_embd(v, rgb, dw, wp, hp, v->g_x);
    if (v->prog_cb) v->prog_cb(v->prog_user, 1, prog_total);

    xellm_gpu *g = v->gpu;
    xellm_gpu_events_reset(g, v->n_layer);
    const float attn_scale = 1.0f / sqrtf((float)v->head_dim);

    for (int l = 0; l < v->n_layer; l++) {
        if (v->abort_flag && *v->abort_flag) {
            (void)xellm_gpu_sync(g);
            return -3;
        }
        const vis_layer *L = &v->layers[l];
        if (is_ink) {
            if (xellm_gpu_vis_layernorm_f16(g, v->g_x, L->ln1, L->ln1_b, v->g_ha, seq, E, v->eps)) goto gpu_fail;
            mm_task tqkv[3] = {
                { &L->wq.qm, v->g_b0, E },
                { &L->wk.qm, v->g_b1, E },
                { &L->wv.qm, v->g_b3, E }
            };
            if (vis_gpu_mm_tasks(v, tqkv, 3, v->g_ha, E, seq)) goto gpu_fail;
            if (xellm_gpu_vis_add_bias_f32(g, v->g_b0, L->q_b, seq, E)) goto gpu_fail;
            if (xellm_gpu_vis_add_bias_f32(g, v->g_b1, L->k_b, seq, E)) goto gpu_fail;
            if (xellm_gpu_vis_add_bias_f32(g, v->g_b3, L->v_b, seq, E)) goto gpu_fail;
            if (xellm_gpu_vis_attn_bidir_f16(g, v->g_b0, v->g_b1, v->g_b3, v->g_ha,
                                              seq, v->n_head, v->n_kv_head, v->head_dim, attn_scale))
                goto gpu_fail;
            if (vis_gpu_mm1(v, &L->wo, v->g_ha, E, seq, v->g_b2, E)) goto gpu_fail;
            if (xellm_gpu_vis_bias_ls_add_res(g, v->g_x, v->g_b2, L->o_b, L->ls1, seq, E)) goto gpu_fail;

            if (xellm_gpu_vis_layernorm_f16(g, v->g_x, L->ln2, L->ln2_b, v->g_ha, seq, E, v->eps)) goto gpu_fail;
            if (vis_gpu_mm1(v, &L->ffn_up, v->g_ha, E, seq, v->g_b0, FF)) goto gpu_fail;
            if (xellm_gpu_vis_bias_gelu_f16(g, v->g_b0, L->up_b, v->g_ha, seq, FF, 1)) goto gpu_fail;
            if (vis_gpu_mm1(v, &L->ffn_down, v->g_ha, FF, seq, v->g_b2, E)) goto gpu_fail;
            if (xellm_gpu_vis_bias_ls_add_res(g, v->g_x, v->g_b2, L->down_b, L->ls2, seq, E)) goto gpu_fail;
        } else if (v->arch == VIS_ARCH_QWEN3VL) {
            if (xellm_gpu_vis_layernorm_f16(g, v->g_x, L->ln1, L->ln1_b, v->g_ha, np, E, v->eps)) goto gpu_fail;
            if (vis_gpu_mm1(v, &L->wq, v->g_ha, E, np, v->g_b0, 3 * E)) goto gpu_fail;
            if (xellm_gpu_vis_qkv_prep_rope(g, v->g_b0, L->qkv_b, v->g_b1, v->g_b2, v->g_b3,
                                          NULL, NULL, np, wp, v->n_head, v->n_kv_head, v->head_dim, v->eps, 1))
                goto gpu_fail;
            if (xellm_gpu_vis_attn_bidir_f16(g, v->g_b1, v->g_b2, v->g_b3, v->g_ha,
                                           np, v->n_head, v->n_kv_head, v->head_dim, attn_scale))
                goto gpu_fail;
            if (vis_gpu_mm1(v, &L->wo, v->g_ha, E, np, v->g_b2, E)) goto gpu_fail;
            if (xellm_gpu_vis_bias_add_res(g, v->g_x, v->g_b2, L->o_b, np, E)) goto gpu_fail;

            if (xellm_gpu_vis_layernorm_f16(g, v->g_x, L->ln2, L->ln2_b, v->g_ha, np, E, v->eps)) goto gpu_fail;
            if (vis_gpu_mm1(v, &L->ffn_up, v->g_ha, E, np, v->g_b0, FF)) goto gpu_fail;
            if (xellm_gpu_vis_bias_gelu_f16(g, v->g_b0, L->up_b, v->g_ha, np, FF, 0)) goto gpu_fail;
            if (vis_gpu_mm1(v, &L->ffn_down, v->g_ha, FF, np, v->g_b2, E)) goto gpu_fail;
            if (xellm_gpu_vis_bias_add_res(g, v->g_x, v->g_b2, L->down_b, np, E)) goto gpu_fail;
        } else {
            if (xellm_gpu_rmsnorm_f16(g, v->g_x, E, L->ln1, v->g_ha, E, np, E, v->eps)) goto gpu_fail;
            if (L->is_conv) {
                if (vis_gpu_mm1(v, &L->conv_in, v->g_ha, E, np, v->g_b0, 3 * E)) goto gpu_fail;
                if (xellm_gpu_vis_conv2d_spatial_f16(g, v->g_b0, L->conv_spatial, v->g_ha, hp, wp, E)) goto gpu_fail;
                if (vis_gpu_mm1(v, &L->conv_out, v->g_ha, E, np, v->g_b2, E)) goto gpu_fail;
            } else {
                mm_task tqkv[3] = {
                    { &L->wq.qm, v->g_b0, E },
                    { &L->wk.qm, v->g_b1, KVD },
                    { &L->wv.qm, v->g_b3, KVD }
                };
                if (vis_gpu_mm_tasks(v, tqkv, 3, v->g_ha, E, np)) goto gpu_fail;
                if (xellm_gpu_vis_qkv_prep_rope(g, NULL, NULL, v->g_b0, v->g_b1, v->g_b3,
                                              L->q_norm, L->k_norm, np, wp, v->n_head, v->n_kv_head,
                                              v->head_dim, v->eps, 0))
                    goto gpu_fail;
                if (xellm_gpu_vis_attn_bidir_f16(g, v->g_b0, v->g_b1, v->g_b3, v->g_ha,
                                               np, v->n_head, v->n_kv_head, v->head_dim, attn_scale))
                    goto gpu_fail;
                if (vis_gpu_mm1(v, &L->wo, v->g_ha, E, np, v->g_b2, E)) goto gpu_fail;
            }
            if (xellm_gpu_vis_bias_add_res(g, v->g_x, v->g_b2, NULL, np, E)) goto gpu_fail;

            if (xellm_gpu_rmsnorm_f16(g, v->g_x, E, L->ln2, v->g_ha, E, np, E, v->eps)) goto gpu_fail;
            void *ffn_in_f16 = v->g_ha;
            int fused_ok = 0;
            if ((L->ffn_gate.type == GT_Q4_0 || L->ffn_gate.type == GT_Q8_0) &&
                L->ffn_gate.type == L->ffn_up.type && xellm_gpu_gu_2d_enabled(g) && np >= 16) {
                if (xellm_gpu_mm_q4_f16_gate_up_act_async(g, &L->ffn_gate.qm, &L->ffn_up.qm,
                                                        v->g_ha, E, (void *)v->g_b0, FF, np, XELLM_ACT_SILU) == 0) {
                    ffn_in_f16 = (void *)v->g_b0;
                    fused_ok = 1;
                }
            } else if (L->ffn_gate.qm.fp16_b && L->ffn_up.qm.fp16_b && (FF % 64) == 0) {
                if (xellm_gpu_gemm_gate_up_act_f16_async(g, v->g_ha, E, L->ffn_gate.qm.fp16_b, L->ffn_up.qm.fp16_b,
                                                       (void *)v->g_b0, FF, np, E, FF, XELLM_ACT_SILU) == 0) {
                    ffn_in_f16 = (void *)v->g_b0;
                    fused_ok = 1;
                }
            }
            if (!fused_ok) {
                mm_task tgu[2] = { { &L->ffn_gate.qm, v->g_b0, FF }, { &L->ffn_up.qm, v->g_b1, FF } };
                if (vis_gpu_mm_tasks(v, tgu, 2, v->g_ha, E, np)) goto gpu_fail;
                if (xellm_gpu_silu_mul_f16(g, v->g_b0, FF, v->g_b1, FF, v->g_ha, FF, np, FF)) goto gpu_fail;
            }
            if (vis_gpu_mm1(v, &L->ffn_down, ffn_in_f16, FF, np, v->g_b2, E)) goto gpu_fail;
            if (xellm_gpu_vis_bias_add_res(g, v->g_x, v->g_b2, NULL, np, E)) goto gpu_fail;
        }
        xellm_gpu_signal_layer(g, l);
    }

    /* Projector: optional input LayerNorm + ms x ms merge -> mm0 + GELU(erf) -> mm2 (+ optional bias) */
    if (xellm_gpu_vis_merge_norm_f16(g, is_ink ? (v->g_x + E) : v->g_x, v->mm_in_norm_w, v->mm_in_norm_b, v->g_ha,
                                   hp, wp, E, v->merge_size, v->arch == VIS_ARCH_QWEN3VL ? v->eps : 1e-6f))
        goto gpu_fail;
    if (vis_gpu_mm1(v, &v->mm0, v->g_ha, merged_dim, n_vis, v->g_b0, merged_dim)) goto gpu_fail;
    if (xellm_gpu_vis_bias_gelu_f16(g, v->g_b0, v->mm0_b, v->g_ha, n_vis, merged_dim, 1)) goto gpu_fail;
    if (vis_gpu_mm1(v, &v->mm2, v->g_ha, merged_dim, n_vis, v->g_out, v->proj_dim)) goto gpu_fail;
    if (v->mm2_b && xellm_gpu_vis_add_bias_f32(g, v->g_out, v->mm2_b, n_vis, v->proj_dim)) goto gpu_fail;

    vis_progress_wrap pw = { v->prog_cb, v->prog_user };
    int rc = xellm_gpu_sync_cb(g, v->prog_cb ? vis_gpu_prog_cb : NULL, &pw, v->abort_flag);
    if (rc == -2) return -3;
    if (rc != 0) return -1;
    memcpy(out, v->g_out, (size_t)n_vis * (size_t)v->proj_dim * sizeof(float));
    if (v->prog_cb) v->prog_cb(v->prog_user, prog_total, prog_total);
    return 0;

gpu_fail:
    (void)xellm_gpu_sync(g);
    return -1;
}

